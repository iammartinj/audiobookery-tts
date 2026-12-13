# -*- coding: utf-8 -*-
"""Higgs Audio v3 ze strany aplikace: prostředí, proces a souběžné bloky.

Samotný model běží v higgs_pracovnik.py pod jiným Pythonem. Tady není torch
ani transformers - aplikace si kvůli Higgsu nesmí sama vzít paměť karty,
na 11 GB by pak nezbylo na model.
"""
import contextlib
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from higgs_pracovnik import REPO, REPO_KODEK
from preklady import T

SLOZKA = Path(__file__).resolve().parent
PROSTREDI = SLOZKA / ".venv-higgs"
# Novější transformers mění rozhraní cache i načítání vah, proto přesná verze
BALICKY = ["transformers==5.27.1"]
VELIKOST_GB = 9.5
DAVKA = 4
MAX_PADU = 3
ZADRHNUTI_S = 45.0             # tak dlouho mlčí jen proces na přeplněné kartě
CEKANI_PO_PADU_S = 5.0         # paměť karty se po pádu uvolní až za chvíli
NECINNOST_S = 180.0            # po zkoušce hlasu proces drží 9 GB paměti karty
UVEDENI = "Built with Higgs Audio v3 licensed from Boson AI USA, Inc."


def mozny() -> bool:
    """Má tenhle počítač kartu NVIDIA? Jen podle ovladače, nic se neimportuje."""
    return sys.platform != "darwin" and shutil.which("nvidia-smi") is not None


def python_prostredi() -> Path:
    return PROSTREDI / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def prostredi_hotove() -> bool:
    return (PROSTREDI / "hotovo.txt").exists() and python_prostredi().exists() \
        and (PROSTREDI / "hotovo.txt").read_text(encoding="utf-8").split() == BALICKY


def vahy_stazene(cache: Path) -> bool:
    hub = Path(cache) / "hub"
    return all(any((hub / ("models--" + r.replace("/", "--"))).glob("snapshots/*/*.safetensors"))
               for r in (REPO, REPO_KODEK))


def priprav_prostredi(log):
    """Založí .venv-higgs. PyTorch si půjčuje z prostředí aplikace.

    Cestu k němu nese soubor .pth, takže se několik GB nestahuje podruhé.
    Balíčky v .venv-higgs mají přednost.
    """
    if prostredi_hotove():
        return
    import sysconfig

    log(T("log_higgs_prostredi"))
    if PROSTREDI.exists():
        shutil.rmtree(PROSTREDI)
    _spust([sys.executable, "-m", "venv", str(PROSTREDI)], log)
    kam = next(d for vzor in ("Lib/site-packages", "lib/python*/site-packages") for d in PROSTREDI.glob(vzor))
    (kam / "audiobookery.pth").write_text(_cesta_do_pth(sysconfig.get_path("purelib"), kam) + "\n",
                                          encoding="utf-8")
    _spust([str(python_prostredi()), "-m", "pip", "install", "--disable-pip-version-check", *BALICKY], log)
    (PROSTREDI / "hotovo.txt").write_text("\n".join(BALICKY), encoding="utf-8")


_BEZ_OKNA = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _cesta_do_pth(cil, odkud) -> str:
    """Relativně, ať prostředí přežije přesunutí složky s aplikací."""
    try:
        return os.path.relpath(cil, odkud)
    except ValueError:                     # jiný disk
        return str(cil)


def _spust(prikaz, log):
    # Bez UTF-8 by Python 3.11 četl .pth v kódování systému a cesta s háčky by nevyšla
    beh = subprocess.run(prikaz, capture_output=True, text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "PYTHONUTF8": "1"}, creationflags=_BEZ_OKNA)
    if beh.returncode:
        raise RuntimeError(T("err_higgs_prostredi", (beh.stderr or beh.stdout or "").strip()[-600:]))


def cesta_prepisu(hlas: str, slozka: Path) -> Path:
    """Přepis nahrávky hlasu. Jde ručně opravit, jméno se váže na obsah nahrávky."""
    znak = hashlib.sha256(Path(hlas).read_bytes()).hexdigest()[:10]
    return Path(slozka) / "{}-{}.txt".format(Path(hlas).stem, znak)


def klic_procesu(p: dict, max_znaku: int) -> tuple:
    hlas = p["referencni_wav"]
    return (str(hlas), Path(hlas).stat().st_mtime_ns, (p.get("jazyk_textu") or "").split("|")[0],
            int(max_znaku))


ZADRHNUTI = "zadrhnuti"


class Proces:
    """Běžící higgs_pracovnik.py. generuj() smí volat víc vláken naráz."""

    def __init__(self, klic: tuple, cache: Path, prepisy: Path, log, prikaz=None, zacatek: int = DAVKA):
        self.klic, self.log = klic, log
        self._zadani = klic, cache, prepisy, log, prikaz
        self.sr, self.davka, self.chyba = 24000, 1, None
        self.drzet = False                  # převod běží nebo stojí na pauze
        self._cekaji, self._cislo = {}, 0
        self._zamek = threading.Lock()
        self._zapis = threading.Lock()
        self._pripraven = threading.Event()
        self._naposledy = self._tep = time.time()
        self._varovano = False
        self._posledni_radky = []
        hlas, _cas, jazyk, max_znaku = klic
        self._soubor_prepisu = cesta_prepisu(hlas, prepisy)
        prepis = self._soubor_prepisu.read_text(encoding="utf-8").strip() \
            if self._soubor_prepisu.exists() else ""
        prostredi = {**os.environ, "HF_HOME": str(cache), "HUGGINGFACE_HUB_CACHE": str(Path(cache) / "hub"),
                     "PYTHONUTF8": "1", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"}
        self.proces = subprocess.Popen(
            prikaz or [str(python_prostredi()), str(SLOZKA / "higgs_pracovnik.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=prostredi, cwd=str(SLOZKA), creationflags=_BEZ_OKNA)
        for cil in (self._cti, self._cti_chyby, self._hlidej):
            threading.Thread(target=cil, daemon=True).start()
        self._posli({"hlas": str(hlas), "prepis": prepis, "jazyk": jazyk,
                     "max_znaku": max_znaku, "davka": DAVKA, "zacatek": zacatek})

    def znovu(self) -> "Proces":
        """Náhrada za spadlý. Po zadrhnutí začne s menší dávkou, narůst může zase sama."""
        return Proces(*self._zadani, zacatek=max(1, self.davka - 1) if self.chyba == ZADRHNUTI else DAVKA)

    # ------------------------------------------------------------------
    def zije(self) -> bool:
        return self.proces.poll() is None and self.chyba is None

    def pockej(self):
        """Počká na načtení modelu. Stahování vah může trvat, strop tu proto není."""
        self._pripraven.wait()
        if self.chyba:
            raise RuntimeError(self._popis_chyby())

    def _popis_chyby(self) -> str:
        if "OutOfMemory" in self.chyba:
            return T("err_higgs_pamet")
        if self.chyba == ZADRHNUTI:
            return T("err_higgs_zadrhnuti")
        if self.chyba == "RuntimeError: CUDA":
            return T("err_higgs_cuda")
        return T("err_higgs", self.chyba)

    def _posli(self, zprava: dict):
        with self._zapis:
            self.proces.stdin.write(json.dumps(zprava).encode("ascii") + b"\n")
            self.proces.stdin.flush()

    def generuj(self, text: str, seed: int, teplota: float):
        """Vrátí (vzorky float32, uříznuto na stropu délky)."""
        self.pockej()
        odpoved = queue.Queue()
        with self._zamek:
            if self.chyba:
                raise RuntimeError(self._popis_chyby())
            self._cislo += 1
            cislo = self._cislo
            if not self._cekaji:
                self._tep = time.time()        # dosud neměl co dělat, mlčet směl
            self._cekaji[cislo] = odpoved
        self._posli({"id": cislo, "text": text, "seed": seed, "teplota": teplota})
        vysledek = odpoved.get()
        self._naposledy = time.time()
        if isinstance(vysledek, Exception):
            raise vysledek
        return vysledek

    def _cti(self):
        import numpy as np

        roura = self.proces.stdout
        while True:
            radka = roura.readline()
            if not radka:
                break
            z = json.loads(radka)
            self._tep, self._varovano = time.time(), False
            if z["typ"] == "audio":
                vzorky = np.frombuffer(roura.read(z["vzorku"] * 4), dtype="<f4").copy()
                self._odevzdej(z["id"], (vzorky, bool(z.get("uriznuto"))))
            elif z["typ"] == "vada":
                self._odevzdej(z["id"], RuntimeError(z["text"]))
            elif z["typ"] == "krok":
                self.log(T("log_higgs_nacitam"))
            elif z["typ"] == "pripraven":
                self.sr, self.davka = int(z["sr"]), int(z["davka"])
                if z.get("prepis") and not self._soubor_prepisu.exists():
                    self._soubor_prepisu.parent.mkdir(parents=True, exist_ok=True)
                    self._soubor_prepisu.write_text(z["prepis"] + "\n", encoding="utf-8")
                    self.log(T("log_higgs_prepis", self._soubor_prepisu))
                self.log(T("log_higgs_pripraven", self.davka, z.get("vram", 0.0)))
                self._naposledy = time.time()
                self._pripraven.set()
            elif z["typ"] == "davka":
                self.davka = int(z["davka"])
                self.log(T("log_higgs_vic" if z["vic"] else "log_higgs_min", self.davka))
            elif z["typ"] == "chyba":
                self.chyba = z["text"]
        self.proces.wait()
        roura.close()
        # Nikdo nesmí zůstat viset na bloku, který už nepřijde
        with self._zamek:
            chyby = [r for r in self._posledni_radky if "Error" in r]
            self.chyba = self.chyba or (chyby[-1] if chyby else "exit {}".format(self.proces.returncode))
            cekaji, self._cekaji = self._cekaji, {}
        for odpoved in cekaji.values():
            odpoved.put(RuntimeError(self._popis_chyby()))
        self._pripraven.set()
        with self._zapis, contextlib.suppress(OSError):
            self.proces.stdin.close()

    def _cti_chyby(self):
        with self.proces.stderr as roura:
            for radka in roura:
                text = radka.decode("utf-8", "replace").strip()
                if text and "it/s]" not in text:   # ukazatel průběhu není chyba
                    self._posledni_radky = (self._posledni_radky + [text[-300:]])[-20:]

    def _odevzdej(self, cislo, vysledek):
        with self._zamek:
            odpoved = self._cekaji.pop(cislo, None)
        if odpoved is not None:
            odpoved.put(vysledek)

    def _hlidej(self):
        while self.proces.poll() is None:
            time.sleep(1.0)
            if self._pripraven.is_set() and self._cekaji and time.time() - self._tep > ZADRHNUTI_S:
                if self.davka > 1:
                    self.chyba = ZADRHNUTI
                    self.proces.kill()
                elif not self._varovano:       # ubrat už nejde, pomůže jen uvolnit kartu
                    self._varovano = True
                    self.log(T("log_higgs_pomalu"))
            if (self._pripraven.is_set() and not self.drzet and not self._cekaji
                    and time.time() - self._naposledy > NECINNOST_S):
                self.ukonci()

    def ukonci(self):
        if self.proces.poll() is None:
            self.proces.kill()
            self.proces.wait()


class KonecProcesu(BaseException):
    """Proces modelu skončil, opakovat ani dělit blok nemá smysl.

    Není to Exception schválně: generování bloku chytá všechny a pokus by
    opakovalo. Po zastavení převodu to sypalo do logu desítky falešných chyb.
    """


class Engine:
    """Totéž rozhraní jako TtsEngine, ale jen pro jeden blok.

    Seed si nese sama: nastav_seed() sahá na torch v procesu aplikace, kdežto
    tady se vzorkuje jinde a několik bloků naráz.
    """
    model_klic = "higgs"
    model = None

    def __init__(self, proces: Proces, seed: int = 0):
        self.proces, self.sr = proces, proces.sr
        self._seed = int(seed) or int.from_bytes(os.urandom(4), "little") >> 1
        self._pokus = 0
        self.uriznuto = False

    def generuj(self, text, referencni_wav, exaggeration, cfg_weight, temperature, min_p=0.05):
        seed = (self._seed + 1000003 * self._pokus) % (2 ** 31)
        self._pokus += 1
        vzorky, self.uriznuto = self.proces.generuj(text, seed, float(temperature))
        return vzorky


class _EnginePoolu(Engine):
    """Když proces spadne, počká na nový a tentýž pokus zopakuje."""

    def __init__(self, pool, seed: int):
        super().__init__(pool.proces, seed)
        self._pool, self._padu = pool, 0

    def generuj(self, *a, **k):
        while True:
            pokus = self._pokus
            try:
                return super().generuj(*a, **k)
            except (RuntimeError, OSError, ValueError) as zachycena:
                if not isinstance(zachycena, RuntimeError):       # zavřená roura, proces končí
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        self.proces.proces.wait(5)
                if self.proces.zije():
                    raise
                chyba = str(zachycena)
            self._padu += 1
            if self._padu > MAX_PADU:          # blok, na kterém proces padá pokaždé
                raise KonecProcesu(chyba)
            self.proces, self._pokus = self._pool.obnov(self.proces, chyba), pokus


class Pool:
    """Stejné rozhraní jako Pool v audiobookery.py, bloky ale sdílejí jeden model.

    Každý blok má vlastní vlákno, které čeká na zvuk a kontroluje ho. Do dávky
    je skládá až pracovník na kartě. Vláken je víc než bloků v dávce, ať má
    karta připravený další, zatímco se hotový kontroluje.
    """

    def __init__(self, proces: Proces, generuj_blok, log, pri_obnove=lambda proces: None):
        self.proces, self.log = proces, log
        self._pri_obnove, self._obnova, self._vzdano = pri_obnove, threading.Lock(), False
        self._generuj_blok = generuj_blok
        self.sr, self.chyba = proces.sr, None
        self._ulohy, self._vysledky = queue.Queue(), queue.Queue()
        self._buffer, self._dalsi = {}, 1
        self._konec = threading.Event()
        proces.drzet = True
        self.procesy = [threading.Thread(target=self._vlakno, daemon=True)
                        for _ in range(DAVKA + 2)]       # dávka může během převodu narůst
        for vlakno in self.procesy:
            vlakno.start()

    def _vlakno(self):
        while not self._konec.is_set():
            uloha = self._ulohy.get()
            if uloha is None:
                return
            index, blok, celkem, p = uloha
            engine = _EnginePoolu(self, int(p["seed"]) + index if p.get("seed") else 0)
            try:
                vysledek = self._generuj_blok(engine, blok, p, index, celkem, self.log)
            except KonecProcesu as chyba:
                # Jinak by se zbytek knihy tvářil jako bloky, které nevyšly
                vysledek = RuntimeError(str(chyba))
            except Exception as chyba:
                vysledek = chyba
            self._vysledky.put((index, vysledek))

    def obnov(self, mrtvy: Proces, chyba: str) -> Proces:
        """Nový proces za spadlý. Volá ho každé vlákno, spustí ho jen první z nich."""
        with self._obnova:
            if self.proces is not mrtvy and self.proces.zije():
                return self.proces
            for pokus in range(1, MAX_PADU + 1):
                if self._vzdano or self._konec.is_set():
                    break
                self.log(T("log_higgs_obnova", chyba, pokus, MAX_PADU))
                if self._konec.wait(CEKANI_PO_PADU_S * pokus):
                    break
                novy = self.proces.znovu()
                novy.drzet, self.proces = True, novy
                self._pri_obnove(novy)
                if self._konec.is_set():       # ukonci() mohlo zabít ještě ten starý
                    novy.ukonci()
                try:
                    novy.pockej()
                    return novy
                except RuntimeError as dalsi:
                    chyba = str(dalsi)
            self._vzdano = True
            raise KonecProcesu(chyba)

    def posli(self, index: int, blok: str, celkem: int, p: dict):
        self._ulohy.put((index, blok, celkem, p))

    def vezmi(self, timeout: float = 900.0):
        konec = time.time() + timeout
        while self._dalsi not in self._buffer:
            try:
                index, vysledek = self._vysledky.get(timeout=max(0.1, konec - time.time()))
            except queue.Empty:
                return None
            if isinstance(vysledek, Exception):
                self.chyba = str(vysledek)
                return None
            self._buffer[index] = vysledek
        return self._dalsi, self._buffer.pop(self._dalsi)

    def potvrd(self):
        self._dalsi += 1

    def ukonci(self):
        """Pustí i paměť karty, po převodu ji nikdo nepotřebuje."""
        self._konec.set()
        for _ in self.procesy:
            self._ulohy.put(None)
        self.proces.drzet = False
        self.proces.ukonci()
