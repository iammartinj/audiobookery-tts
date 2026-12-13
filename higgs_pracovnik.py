# -*- coding: utf-8 -*-
"""Generující proces pro Higgs Audio v3.

Běží ve vlastním prostředí .venv-higgs: model chce transformers 5.5+, kdežto
Chatterbox je zamčený na starší verzi. S aplikací si povídá přes stdin/stdout,
na řádek jeden JSON, za zprávou "audio" následují syrové vzorky float32.

Původní smyčka modelu jede na RTX 2080 Ti 0,5x rychlostí řeči, protože karta
čeká na Python (107 ms na krok, vytížení 40 %). Tady má KV cache pevnou
velikost, celý krok včetně výběru tokenů je nahraný jako CUDA graf a bloky se
generují po několika naráz: 3,8x až 4,4x rychlost řeči.
"""
import collections
import gc
import json
import os
import queue
import subprocess
import sys
import threading
import time
import traceback

REPO = "multimodalart/higgs-audio-v3-tts-4b-transformers"
REVIZE = "30f01593ee6a12efa586c92455afe4b76e45095d"
REPO_KODEK = "bosonai/higgs-audio-v2-tokenizer"
REVIZE_KODEK = "815a03f1b57dcb5ae918db415f22cd0c8a6f0f54"
REPO_PREPIS = "openai/whisper-large-v3-turbo"

BOC, EOC = 1024, 1025         # začátek a konec řady uvnitř slovníku kodeku
SNIMKU_ZA_S = 25
VZORKU_NA_SNIMEK = 960
TOP_K = 50
MAX_REFERENCE_S = 20.0        # delší nahrávka jen ubírá paměť
# Rezerva nad vahami: dekodér zvuku a pracovní paměť jednoho kroku
REZERVA_GB = 1.0
KONTROLA_S = 30.0
TEP_S = 5.0                   # jak často dát aplikaci vědět, že generování běží
CEKANI_NA_PAMET = 3           # kolikrát s jediným blokem počkat, než to proces vzdá


def zpozdi(kody):
    """[T, N] -> [T + N - 1, N], řada c posunutá o c kroků."""
    import torch
    t, n = kody.shape
    ven = torch.full((t + n - 1, n), EOC, dtype=torch.long)
    for c in range(n):
        ven[:c, c] = BOC
        ven[c:c + t, c] = kody[:, c]
    return ven


def narovnej(kody):
    """Opak zpozdi(). Nedogenerovaný konec se zahodí."""
    import torch
    t, n = kody.shape
    t -= n - 1
    if t <= 0:
        return kody[:0]
    return torch.stack([kody[c:c + t, c] for c in range(n)], dim=1)


class Radek:
    """Jeden rozpracovaný blok a jeho automat zpožděných řad."""

    def __init__(self, uloha: dict, prompt: int, max_snimku: int, rad: int):
        import torch
        self.uloha, self.prompt, self.max_snimku, self.rad = uloha, prompt, max_snimku, rad
        self.kody, self.rozjezd, self.dojezd = [], 0, None
        self.uriznuto = False
        self.nahoda = torch.Generator().manual_seed(int(uloha.get("seed") or 0))

    def prijmi(self, kody) -> bool:
        """Zpracuje kódy jednoho kroku. Vrací True, když je blok hotový."""
        if self.rozjezd < self.rad:
            kody[self.rozjezd + 1:] = BOC
            self.rozjezd += 1
        elif self.dojezd is not None:
            self.dojezd -= 1
            if self.dojezd <= 0:
                return True
        elif int(kody[0]) == EOC:
            self.dojezd = self.rad - 2
        self.kody.append(kody)
        if len(self.kody) >= self.max_snimku:
            self.uriznuto = True
            return True
        return False

    @property
    def pozice(self) -> int:
        return self.prompt + len(self.kody) - 1


def _otoc(x):
    import torch
    a, b = x.chunk(2, -1)
    return torch.cat((-b, a), -1)


class Generator:
    """Model s pevnou KV cache pro 'davka' bloků naráz."""

    def __init__(self, model, delka: int, davka: int):
        import torch
        self.m, self.delka, self.davka = model, delka, davka
        self.rad, self.slovnik = model.num_codebooks, model.codebook_vocab_size
        c = model.config.get_text_config()
        self.hlav, self.kv_hlav = c.num_attention_heads, c.num_key_value_heads
        self.sirka = getattr(c, "head_dim", None) or c.hidden_size // self.hlav
        vaha = model.audio_embedding.weight
        dev, typ = vaha.device, vaha.dtype
        self.dev = dev
        self.k = [torch.zeros(davka, self.kv_hlav, delka, self.sirka, device=dev, dtype=typ)
                  for _ in model.model.layers]
        self.v = [torch.zeros_like(x) for x in self.k]
        self.osa = torch.arange(delka, device=dev)[None]
        cos, sin = model.model.rotary_emb(torch.zeros(1, device=dev, dtype=typ), self.osa)
        self.cos, self.sin = cos[0].to(typ), sin[0].to(typ)
        self.radky = torch.arange(davka, device=dev)
        # Vstupy kroku. Graf si pamatuje adresy, takže se do nich jen kopíruje.
        self.kody = torch.zeros(davka, self.rad, dtype=torch.long, device=dev)
        self.pozice = torch.zeros(davka, dtype=torch.long, device=dev)
        self.teplota = torch.ones(davka, 1, 1, device=dev)
        self.sum = torch.zeros(davka, self.rad, TOP_K, device=dev)
        with torch.no_grad():
            for _ in range(2):
                self._krok()
            torch.cuda.synchronize()
            self.graf = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graf):
                self.vystup = self._krok()

    def _vrstvy(self, h, cos, sin, maska, uloz):
        import torch.nn.functional as F
        n, s, _ = h.shape
        nasobek = self.hlav // self.kv_hlav
        for i, vrstva in enumerate(self.m.model.layers):
            a, x = vrstva.self_attn, vrstva.input_layernorm(h)
            q = a.q_norm(a.q_proj(x).view(n, s, self.hlav, self.sirka)).transpose(1, 2)
            k = a.k_norm(a.k_proj(x).view(n, s, self.kv_hlav, self.sirka)).transpose(1, 2)
            v = a.v_proj(x).view(n, s, self.kv_hlav, self.sirka).transpose(1, 2)
            q, k = q * cos + _otoc(q) * sin, k * cos + _otoc(k) * sin
            k, v = uloz(i, k, v)
            o = F.scaled_dot_product_attention(q, k.repeat_interleave(nasobek, 1),
                                               v.repeat_interleave(nasobek, 1), attn_mask=maska)
            h = h + a.o_proj(o.transpose(1, 2).reshape(n, s, -1))
            h = h + vrstva.mlp(vrstva.post_attention_layernorm(h))
        logity = self.m.audio_head(self.m.model.norm(h)[:, -1]).float()
        return logity.view(n, self.rad, self.slovnik)

    @staticmethod
    def _vyber(logity, teplota, nahodny_sum):
        """Výběr z 50 nejlepších. Šum přichází zvenku, takže blok se stejným
        seedem nezávisí na tom, co se generuje vedle něj."""
        hodnoty, poradi = logity.topk(TOP_K, -1)
        return poradi.gather(-1, (hodnoty / teplota + nahodny_sum).argmax(-1, keepdim=True))[..., 0]

    def _krok(self):
        def uloz(i, k, v):
            self.k[i][self.radky, :, self.pozice] = k[:, :, 0]
            self.v[i][self.radky, :, self.pozice] = v[:, :, 0]
            return self.k[i], self.v[i]

        maska = (self.osa <= self.pozice[:, None])[:, None, None]
        logity = self._vrstvy(self.m.audio_embedding(self.kody)[:, None],
                              self.cos[self.pozice][:, None, None],
                              self.sin[self.pozice][:, None, None], maska, uloz)
        return self._vyber(logity, self.teplota, self.sum)

    def _nahodny_sum(self, radek):
        import torch
        u = torch.rand(self.rad, TOP_K, generator=radek.nahoda).clamp_(1e-9, 1 - 1e-7)
        return -torch.log(-torch.log(u))

    def zacni(self, b: int, radek, vlozeni) -> bool:
        """Přečte zadání bloku do řádku b a vybere první kódy."""
        import torch
        s = vlozeni.shape[1]

        def uloz(i, k, v):
            self.k[i][b, :, :s], self.v[i][b, :, :s] = k[0], v[0]
            return k, v

        maska = torch.ones(s, s, dtype=torch.bool, device=self.dev).tril()[None, None]
        logity = self._vrstvy(vlozeni, self.cos[:s], self.sin[:s], maska, uloz)
        teplota = max(0.05, float(radek.uloha.get("teplota") or 0.8))
        self.teplota[b] = teplota
        kody = self._vyber(logity, teplota, self._nahodny_sum(radek)[None].to(self.dev))
        return radek.prijmi(kody[0].cpu())

    def krok(self, radky):
        """Jeden krok všech rozpracovaných bloků. Vrací kódy [davka, rad]."""
        import torch
        kody = torch.zeros(self.davka, self.rad, dtype=torch.long)
        pozice = torch.zeros(self.davka, dtype=torch.long)
        hluk = torch.zeros(self.davka, self.rad, TOP_K)
        for b, radek in enumerate(radky):
            if radek is not None:
                kody[b], pozice[b], hluk[b] = radek.kody[-1], radek.pozice, self._nahodny_sum(radek)
        self.kody.copy_(kody)
        self.pozice.copy_(pozice)
        self.sum.copy_(hluk)
        self.graf.replay()
        return self.vystup.cpu()


class Hlas:
    """Model, kodek a zakódovaná nahrávka hlasu."""

    def __init__(self, nastaveni: dict, log):
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        self.prepis = nastaveni.get("prepis") or self._prepis(nastaveni)
        log("model", "")
        self.tok = AutoTokenizer.from_pretrained(REPO, revision=REVIZE)
        self.m = AutoModelForCausalLM.from_pretrained(
            REPO, revision=REVIZE, trust_remote_code=True, dtype=torch.float16).eval()
        # Tabulka textových tokenů má 0,8 GB a čte se jen na začátku bloku.
        # V paměti karty za ni je jeden až dva bloky navíc.
        textova = self.m.model.embed_tokens
        self.m.to("cuda")
        self.m.model.embed_tokens = textova.to("cpu").float()
        torch.cuda.empty_cache()
        self.kodek = AutoModel.from_pretrained(REPO_KODEK, revision=REVIZE_KODEK,
                                               dtype=torch.float32).to("cuda").eval()
        self.ref = zpozdi(self._zakoduj(nastaveni["hlas"]))
        z = self.tok.get_added_vocab()
        ids = lambda t: self.tok.encode(t, add_special_tokens=False)
        self.pred = ([z["<|tts|>"], z["<|ref_text|>"]] + ids(self.prepis)
                     + [z["<|ref_audio|>"]] if self.prepis else [z["<|tts|>"], z["<|ref_audio|>"]])
        self.po, self.konec = z["<|text|>"], z["<|audio|>"]

    @staticmethod
    def _nacti(cesta, sr):
        import soundfile as sf
        import torch
        import torchaudio
        vzorky, puvodni = sf.read(cesta, dtype="float32", always_2d=True)
        mono = torch.from_numpy(vzorky).mean(1)[:int(MAX_REFERENCE_S * puvodni)]
        return torchaudio.functional.resample(mono, puvodni, sr)

    def _prepis(self, nastaveni) -> str:
        """Přepíše nahrávku hlasu Whisperem. S přepisem ji Higgs napodobí věrněji."""
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        procesor = WhisperProcessor.from_pretrained(REPO_PREPIS)
        model = WhisperForConditionalGeneration.from_pretrained(
            REPO_PREPIS, dtype=torch.float16).to("cuda").eval()
        vstup = procesor(self._nacti(nastaveni["hlas"], 16000).numpy(), sampling_rate=16000,
                         return_tensors="pt")
        with torch.inference_mode():
            ids = model.generate(vstup.input_features.to("cuda", torch.float16),
                                 language=nastaveni.get("jazyk") or None, task="transcribe")
        del model
        torch.cuda.empty_cache()
        return procesor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    def _zakoduj(self, cesta):
        import torch
        with torch.no_grad():
            kody = self.kodek.encode(self._nacti(cesta, 24000)[None, None].to("cuda")).audio_codes
        return kody[0].transpose(0, 1).long().cpu()

    def vlozeni(self, text: str):
        """Text bloku -> vektory celého zadání [1, S, D]."""
        import torch
        konec = [self.po] + self.tok.encode(text, add_special_tokens=False) + [self.konec]
        texty = self.m.model.embed_tokens
        vaha = self.m.audio_embedding.weight
        na_kartu = lambda ids: texty(torch.tensor(ids)).to(vaha.device, vaha.dtype)
        with torch.no_grad():
            return torch.cat([na_kartu(self.pred), self.m.audio_embedding(self.ref.to(vaha.device)),
                              na_kartu(konec)])[None]

    def zvuk(self, radek):
        import torch
        kody = narovnej(torch.stack(radek.kody))
        if not len(kody):
            return kody.float().numpy().reshape(-1)
        kody = torch.where(kody >= BOC, torch.zeros_like(kody), kody)
        with torch.no_grad():
            zvuk = self.kodek.decode(kody.t()[None].to("cuda")).audio_values
        return zvuk.reshape(-1).float().cpu().numpy()


def max_snimku(znaku: int) -> int:
    """Strop délky bloku. Čte se kolem 11 znaků za sekundu, tohle je dost pod tím."""
    return int((znaku / 6.0 + 5.0) * SNIMKU_ZA_S)


def vyber_davku(volno: int, na_blok: int, strop: int) -> int:
    """Kolik bloků naráz se vejde. Nad čtyři už rychlost skoro neroste."""
    vejde = int((volno - REZERVA_GB * 1024 ** 3) // na_blok)
    return max(1, min(strop, vejde))


def oddel_roury():
    """Vrátí (vstup, výstup) protokolu a standardní proudy nechá knihovnám.

    Na stdout si knihovny občas něco vypíšou a rozbily by protokol. Na stdin
    se při importu torch ptají jejich DLL, a když na něm zrovna visí čtecí
    vlákno, Windows obě strany zablokují navždy.
    """
    vstup, vystup = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
    nic = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nic, 0)
    os.close(nic)
    os.dup2(2, 1)
    return vstup, vystup


def main():
    vstup, ven = oddel_roury()
    zamek = threading.Lock()

    def posli(zprava: dict, data: bytes = b""):
        with zamek:
            ven.write(json.dumps(zprava).encode("ascii") + b"\n" + data)
            ven.flush()

    ulohy = queue.Queue()

    def cti():
        for radka in vstup:
            ulohy.put(json.loads(radka))
        ulohy.put(None)                # aplikace skončila

    nastaveni = json.loads(vstup.readline())
    threading.Thread(target=cti, daemon=True).start()
    try:
        bezet(nastaveni, ulohy, posli)
    except Exception as chyba:
        traceback.print_exc()
        posli({"typ": "chyba", "text": "{}: {}".format(type(chyba).__name__, chyba)})


def bezet(nastaveni: dict, ulohy, posli):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA")
    hlas = Hlas(nastaveni, lambda krok, text: posli({"typ": "krok", "krok": krok, "text": text}))

    znaku = int(nastaveni.get("max_znaku") or 200)
    delka = len(hlas.pred) + len(hlas.ref) + znaku + 16 + max_snimku(znaku)
    delka = (delka + 63) // 64 * 64
    c = hlas.m.config.get_text_config()
    sirka = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    na_blok = c.num_hidden_layers * 2 * c.num_key_value_heads * sirka * delka * 2
    strop = int(nastaveni.get("davka") or 4)
    zacatek = min(strop, int(nastaveni.get("zacatek") or strop))
    beh = Beh(hlas, Karta(), lambda davka: Generator(hlas.m, delka, davka), na_blok, delka, strop,
              ulohy, posli)
    beh.postav(zacatek)
    posli({"typ": "pripraven", "sr": 24000, "davka": beh.davka, "prepis": hlas.prepis,
           "vram": torch.cuda.memory_reserved() / 1024 ** 3})
    beh.bezi()


class Karta:
    """Paměť karty. Zvlášť, ať jde plánování bloků testovat bez ní."""

    def __init__(self):
        import torch
        self._cuda = torch.cuda
        self._karta = "GPU-{}".format(torch.cuda.get_device_properties(0).uuid)
        self.Dosla = torch.cuda.OutOfMemoryError

    def volno(self) -> int:
        """Volné bajty. Nejdřív vrátí, co si PyTorch jen odkládá.

        mem_get_info() na Windows ostatní programy nevidí celé: hlásilo 9 GB,
        když na kartě zbýval jeden. Ptáme se proto ovladače.
        """
        gc.collect()
        self._cuda.empty_cache()
        beh = subprocess.run(["nvidia-smi", "-i", self._karta, "--query-gpu=memory.free",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if beh.returncode == 0 and beh.stdout.strip().isdigit():
            return int(beh.stdout) * 1024 ** 2
        return self._cuda.mem_get_info()[0]


class Beh:
    """Skládá bloky do dávky a mění její velikost podle volné paměti karty.

    Přeplněnou kartu odsud řešit nejde. Windows začnou paměť přesouvat do RAM
    a jediný krok pak trvá minuty, proto to hlídá aplikace (Proces._hlidej).
    """

    def __init__(self, hlas, karta, vyrob, na_blok: int, delka: int, strop: int, ulohy, posli,
                 hodiny=time.monotonic, cekej=time.sleep):
        self.hlas, self.karta, self.vyrob = hlas, karta, vyrob
        self.na_blok, self.delka, self.strop = na_blok, delka, strop
        self.ulohy, self.posli, self.hodiny, self.cekej = ulohy, posli, hodiny, cekej
        self.generator, self.radky, self.drzi = None, [], 0
        self.vraceno = collections.deque()     # bloky, o které připravil nedostatek paměti
        self.roste = False                     # čeká, až doběhnou rozdělané bloky
        self._minule, self._kontrola, self._bez_pameti, self._tep = False, hodiny(), 0, hodiny()

    @property
    def davka(self) -> int:
        return len(self.radky)

    def postav(self, strop: int):
        self.generator = None
        volno = self.karta.volno()
        davka = vyber_davku(volno, self.na_blok, strop)
        while self.generator is None:
            try:
                self.generator = self.vyrob(davka)
            except self.karta.Dosla:
                if davka == 1:
                    raise
            if self.generator is None:
                davka -= 1
                volno = self.karta.volno()
        # Nahraný krok si bere i pracovní paměť. Bez ní by dávka rostla, jen když
        # je volného místa víc, než je potřeba. Zbytek rozdílu dělají cizí programy.
        cache = davka * self.na_blok
        self.drzi = min(max(cache, volno - self.karta.volno()), cache + int(0.4 * 1024 ** 3))
        self.radky = [None] * davka
        self._kontrola = self.hodiny()

    def bezi(self):
        while True:
            self._hlidej()
            dosla = False
            try:
                if not self._napln():
                    return
                self._posun()
            except self.karta.Dosla:
                dosla = True
            # Až tady: uvnitř except by paměť držel zásobník té výjimky
            if dosla:
                self._uber()

    def _napln(self) -> bool:
        for b in range(self.davka):
            while self.radky[b] is None and not self.roste:
                if self.vraceno:
                    uloha = self.vraceno.popleft()
                else:
                    try:
                        uloha = self.ulohy.get(block=all(r is None for r in self.radky))
                    except queue.Empty:
                        break
                if uloha is None:
                    return False       # zavřená roura: rozdělané bloky už nikdo nechce
                try:
                    self.radky[b] = self._zacni(b, uloha)
                except self.karta.Dosla:
                    self.vraceno.appendleft(uloha)
                    raise
        return True

    def _zacni(self, b: int, uloha: dict):
        import torch
        vlozeni = self.hlas.vlozeni(uloha["text"])
        snimku = min(max_snimku(len(uloha["text"])), self.delka - vlozeni.shape[1])
        if snimku <= self.generator.rad:
            self.posli({"typ": "vada", "id": uloha["id"], "text": "dlouhy text"})
            return None
        radek = Radek(uloha, vlozeni.shape[1], snimku, self.generator.rad)
        with torch.no_grad():
            self.generator.zacni(b, radek, vlozeni)
        return radek

    def _posun(self):
        import torch
        if all(r is None for r in self.radky):
            return
        with torch.no_grad():
            kody = self.generator.krok(self.radky)
        if self.hodiny() - self._tep >= TEP_S:
            self._tep = self.hodiny()
            self.posli({"typ": "tep"})
        for b, radek in enumerate(self.radky):
            if radek is not None and radek.prijmi(kody[b].clone()):
                zvuk = self.hlas.zvuk(radek)
                self.radky[b] = None
                self._bez_pameti = 0
                self.posli({"typ": "audio", "id": radek.uloha["id"], "vzorku": len(zvuk),
                            "uriznuto": radek.uriznuto}, zvuk.astype("<f4").tobytes())

    def _uber(self):
        """Ubere z dávky a rozdělané bloky začne znovu."""
        self.vraceno.extendleft(r.uloha for r in reversed(self.radky) if r is not None)
        self.roste = False
        davka = self.davka
        if davka == 1:
            self._bez_pameti += 1
            if self._bez_pameti > CEKANI_NA_PAMET:
                raise RuntimeError("OutOfMemoryError")
            self.cekej(10.0)
        self.radky = []
        self.postav(max(1, davka - 1))
        self._ohlas(davka)

    def _hlidej(self):
        if self.roste:
            if all(r is None for r in self.radky):
                self.roste, davka = False, self.davka
                self.postav(self.strop)
                self._ohlas(davka)
                if self.davka <= davka:        # nevyšlo to, nezastavovat kvůli tomu každou minutu
                    self._kontrola += 600.0
            return
        if self.hodiny() - self._kontrola < KONTROLA_S:
            return
        self._kontrola = self.hodiny()
        volno = self.karta.volno()
        vic = vyber_davku(volno + self.drzi, self.na_blok, self.strop) > self.davka
        # Až napodruhé za sebou, ať se dávka nemění kvůli chvilkovému výkyvu
        self.roste, self._minule = vic and self._minule, vic and not self._minule

    def _ohlas(self, puvodni: int):
        if self.davka != puvodni:
            self.posli({"typ": "davka", "davka": self.davka, "vic": self.davka > puvodni})


if __name__ == "__main__":
    main()
