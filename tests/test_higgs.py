# -*- coding: utf-8 -*-
"""Higgs: protokol s oddělenými procesy, dávkování a to, co má jinak než Chatterbox.

Model se nenačítá. Proces nahrazuje krátký skript, který mluví stejným
protokolem a místo řeči vrací zvuk úměrný délce textu.
"""
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audiobookery as ab  # noqa: E402
import higgs_klient as hk  # noqa: E402
import higgs_pracovnik as hp  # noqa: E402

P = {"model": "higgs", "referencni_wav": "", "exaggeration": 0.5, "cfg_weight": 0.5,
     "temperature": 0.8, "pauza_ms": 250, "seed": 7, "jazyk_textu": "cs|x"}

# Odpovídá pozpátku po dvojicích, ať se ověří, že se zvuk nespáruje podle pořadí
PRACOVNIK = textwrap.dedent('''
    import json, struct, sys
    ven = sys.stdout.buffer
    def posli(z, data=b""):
        ven.write(json.dumps(z).encode() + b"\\n" + data); ven.flush()
    nastaveni = json.loads(sys.stdin.buffer.readline())
    if nastaveni["jazyk"] == "xx":
        posli({"typ": "chyba", "text": "OutOfMemoryError: test"}); sys.exit(0)
    posli({"typ": "pripraven", "sr": 24000, "davka": 2, "prepis": "Nahraný text.", "vram": 9.0})
    cekaji = []
    for radka in sys.stdin.buffer:
        u = json.loads(radka)
        if "PAD" in u["text"]:
            sys.exit(3)
        cekaji.append(u)
        if len(cekaji) < 2 and "SAM" not in u["text"]:
            continue
        for u in reversed(cekaji):
            n = len(u["text"]) * 2000
            posli({"typ": "audio", "id": u["id"], "vzorku": n, "uriznuto": "DLOUHY" in u["text"]},
                  struct.pack("<f", 0.1 + len(u["text"]) / 1000.0) * n)
        cekaji = []
''')


class SProcesem(unittest.TestCase):
    def setUp(self):
        slozka = tempfile.TemporaryDirectory()
        self.addCleanup(slozka.cleanup)
        self.slozka = Path(slozka.name)
        self.hlas = self.slozka / "hlas.wav"
        self.hlas.write_bytes(b"nahravka")
        self.skript = self.slozka / "pracovnik.py"
        self.skript.write_text(PRACOVNIK, encoding="utf-8")
        self.zpravy = []

    def proces(self, jazyk="cs"):
        p = hk.Proces((str(self.hlas), 1, jazyk, 200), self.slozka, self.slozka / "prepisy",
                      self.zpravy.append, prikaz=[sys.executable, str(self.skript)])
        self.addCleanup(p.ukonci)
        return p


class Protokol(SProcesem):
    def test_prepis_nahravky_se_ulozi(self):
        p = self.proces()
        p.pockej()
        self.assertEqual(p.davka, 2)
        soubor = hk.cesta_prepisu(str(self.hlas), self.slozka / "prepisy")
        self.assertEqual(soubor.read_text(encoding="utf-8").strip(), "Nahraný text.")

    def test_pool_vrati_bloky_v_poradi(self):
        pool = hk.Pool(self.proces_pripraveny(), ab.generuj_blok, self.zpravy.append)
        self.addCleanup(pool.ukonci)
        texty = ["a" * n for n in (9, 3, 7, 5, 8, 4)]
        for i, t in enumerate(texty, 1):
            pool.posli(i, t, len(texty), P)
        for i, t in enumerate(texty, 1):
            index, (vzorky, vynechano) = pool.vezmi(30)
            self.assertEqual((index, len(vzorky), vynechano), (i, len(t) * 2000, []))
            pool.potvrd()

    def proces_pripraveny(self):
        p = self.proces()
        p.pockej()
        return p

    def test_pad_procesu_prevod_zastavi(self):
        """Když proces spadne, nesmí se zbytek knihy tvářit jako vynechané bloky."""
        pool = hk.Pool(self.proces_pripraveny(), ab.generuj_blok, self.zpravy.append)
        self.addCleanup(pool.ukonci)
        pool.posli(1, "PAD", 2, P)
        pool.posli(2, "dalsi", 2, P)
        self.assertIsNone(pool.vezmi(30))
        self.assertTrue(pool.chyba)

    def test_zastaveni_nesype_chyby_do_logu(self):
        """Zabitý proces nejde opakovat ani dělit, log po zastavení má zůstat čistý."""
        pool = hk.Pool(self.proces_pripraveny(), ab.generuj_blok, self.zpravy.append)
        pool.posli(1, "První věta, která čeká na dvojici. Druhá věta téhož bloku.", 1, P)
        time.sleep(0.5)
        self.zpravy.clear()
        pool.ukonci()
        for vlakno in pool.procesy:
            vlakno.join(10)
            self.assertFalse(vlakno.is_alive())
        self.assertEqual(self.zpravy, [])

    def test_malo_pameti_rekne_co_s_tim(self):
        with self.assertRaises(RuntimeError) as zachyceno:
            self.proces(jazyk="xx").pockej()
        self.assertEqual(str(zachyceno.exception), ab.T("err_higgs_pamet"))


class FalesnyHiggs:
    model_klic, sr = "higgs", 24000

    def __init__(self, uriznute=0, ticho=0):
        self.uriznute, self.ticho, self.texty, self.uriznuto = uriznute, ticho, [], False

    def generuj(self, text, *argumenty):
        self.texty.append(text)
        self.uriznuto = len(self.texty) <= self.uriznute
        rec = np.full(self.sr * 2, 0.1, dtype="float32")
        if len(self.texty) <= self.ticho:
            return np.concatenate([rec, np.zeros(self.sr * 5, dtype="float32"), rec])
        return rec


class Kontroly(unittest.TestCase):
    def jednou(self, engine, text="Za třetí..."):
        return ab._generuj_jednou(engine, text, P, 1, 1, lambda z: None)

    def test_text_jde_do_modelu_beze_zmeny(self):
        e = FalesnyHiggs()
        self.jednou(e)
        self.assertEqual(e.texty, ["Za třetí..."])

    def test_pomale_cteni_neni_vada(self):
        e = FalesnyHiggs()
        self.assertEqual(self.jednou(e, "Cotta")[1], "")
        self.assertEqual(len(e.texty), 1)

    def test_uriznuty_blok_a_dlouhe_ticho_se_zkusi_znovu(self):
        for e in (FalesnyHiggs(uriznute=1), FalesnyHiggs(ticho=1)):
            self.assertEqual(self.jednou(e)[1], "")
            self.assertEqual(len(e.texty), 2)

    def test_filtry_chatterboxu_se_nepouziji(self):
        with mock.patch.object(ab, "orizni_okraje") as orez, \
                mock.patch.object(ab, "odstran_lupance") as lupance:
            self.jednou(FalesnyHiggs())
        orez.assert_not_called()
        lupance.assert_not_called()


class Nastaveni(unittest.TestCase):
    def test_slovnicky_se_nesdili(self):
        text = "Ten tichý básník je dacan."
        self.assertNotEqual(ab.uprav_vyslovnost(text, "cs")[0], text)
        self.assertEqual(ab.uprav_vyslovnost(text, "cs", ab.HIGGS), (text, 0, 0))

    def test_otisk_starych_knih_se_nezmenil(self):
        bez = {"jazyk_textu": "cs|x", "temperature": 0.8}
        otisk = lambda p: ab.otisk_hlasu(Path("neni.epub"), p, ["abc"])
        self.assertEqual(otisk(bez), otisk({**bez, "model": "chatterbox"}))
        self.assertNotEqual(otisk(bez), otisk({**bez, "model": "higgs"}))

    def test_zmena_modelu_blokuje_navazani(self):
        data = {"verze": 2, "otisk_hlasu": "a", "parametry": {"temperature": 0.8}}
        zadani = {"otisk_hlasu": "b", "otisk_verze_1": "", "opravy": {},
                  "ulozitelne": {"temperature": 0.8, "model": "higgs"}}
        self.assertEqual(ab.posud_navazani(data, zadani), (False, ["model"]))

    def test_seed_pokusu_je_zopakovatelny(self):
        class Proces:
            sr = 24000
            seedy = []

            def generuj(self, text, seed, teplota):
                self.seedy.append(seed)
                return np.zeros(10, dtype="float32"), False

        for _ in range(2):
            e = hk.Engine(Proces(), 42)
            e.generuj("a", "", 0, 0, 0.8)
            e.generuj("a", "", 0, 0, 0.8)
        self.assertEqual(Proces.seedy[:2], Proces.seedy[2:])
        self.assertNotEqual(Proces.seedy[0], Proces.seedy[1])


class Automat(unittest.TestCase):
    """Zpoždění řad a ukončení bloku v pracovníkovi."""

    def test_zpozdeni_tam_a_zpet(self):
        import torch
        kody = torch.arange(24).view(6, 4)
        self.assertTrue(torch.equal(hp.narovnej(hp.zpozdi(kody)), kody))

    def test_blok_skonci_po_dobehu_rad(self):
        import torch
        puvodni = torch.arange(24).view(6, 4)
        radek = hp.Radek({"id": 1, "seed": 1}, 10, 100, 4)
        hotovo = [radek.prijmi(k.clone()) for k in hp.zpozdi(puvodni)]
        # Rozjezd si začátky řad doplní sám a poslední krok už nic nepřidá
        self.assertTrue(hotovo[-1])
        self.assertFalse(any(hotovo[:-1]))
        self.assertFalse(radek.uriznuto)
        self.assertTrue(torch.equal(hp.narovnej(torch.stack(radek.kody))[:5], puvodni[:5]))

    def test_strop_delky(self):
        import torch
        radek = hp.Radek({"id": 1}, 10, 6, 4)
        for i in range(6):
            konec = radek.prijmi(torch.zeros(4, dtype=torch.long))
        self.assertTrue(konec and radek.uriznuto)

    def test_davka_podle_pameti(self):
        gb = 1024 ** 3
        self.assertEqual(hp.vyber_davku(int(4 * gb), gb // 5, 4), 4)
        self.assertEqual(hp.vyber_davku(int(1.45 * gb), gb // 5, 4), 2)
        self.assertEqual(hp.vyber_davku(0, gb // 5, 4), 1)


class TestRoury(unittest.TestCase):
    def test_import_torch_nezamrzne_pri_cekani_na_vstup(self):
        # Čtení stdin ve vlákně během importu torch na Windows zablokovalo obě strany
        kod = ("import sys, threading, time; sys.path.insert(0, {!r}); import higgs_pracovnik as hp; "
               "vstup, ven = hp.oddel_roury(); vstup.readline(); "
               "threading.Thread(target=vstup.read, daemon=True).start(); time.sleep(0.3); "
               "import torch; print('smeti'); ven.write(b'ok'); ven.flush(); "
               "import os; os._exit(0)").format(str(Path(hp.__file__).parent))
        with subprocess.Popen([sys.executable, "-c", kod], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as p:
            p.stdin.write(b"{}\n")
            p.stdin.flush()
            try:
                p.wait(60)
            finally:
                p.kill()
            self.assertEqual(p.stdout.read(), b"ok")



class TestProstredi(unittest.TestCase):
    def test_slozka_s_hacky(self):
        """Prostředí najde balíčky aplikace i v cestě s diakritikou a po přesunutí."""
        with tempfile.TemporaryDirectory() as t:
            koren = Path(t) / "Áďa čistá instalace"
            balicky = koren / ".venv" / "site-packages"
            balicky.mkdir(parents=True)
            (balicky / "pujceny_balicek.py").write_text("X = 'ok'\n", encoding="utf-8")
            skutecne = subprocess.run
            spustene = []

            def spust(prikaz, **k):
                if "pip" in prikaz:        # nic nestahovat, jen ověřit import
                    prikaz = [prikaz[0], "-c", "import pujceny_balicek"]
                spustene.append(prikaz)
                return skutecne(prikaz, **k)

            with mock.patch.object(hk, "PROSTREDI", koren / ".venv-higgs"), \
                    mock.patch("sysconfig.get_path", return_value=str(balicky)), \
                    mock.patch.object(hk.subprocess, "run", side_effect=spust):
                hk.priprav_prostredi(lambda z: None)
                self.assertTrue(hk.prostredi_hotove())
                self.assertEqual(len(spustene), 2)
            nova = koren.with_name("přesunutá")
            koren.rename(nova)
            python = nova / ".venv-higgs" / hk.python_prostredi().relative_to(hk.PROSTREDI)
            skutecne([str(python), "-c", "import pujceny_balicek"], check=True,
                     env={**hk.os.environ, "PYTHONUTF8": "1"})


if __name__ == "__main__":
    unittest.main()
