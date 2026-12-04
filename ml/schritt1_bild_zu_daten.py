"""
Schritt 1 (Ziel von M.):  QR-Bild (heil oder beschaedigt)  ->  ein neuronales Netz  ->  17 Nutzbytes

Das Netz bekommt NUR das Bild (100x100 Graustufen-Pixel). Es weiss nichts von
Finder-Mustern, Maske, Zickzack oder Reed-Solomon. All das muss es aus den
Beispielen selbst lernen. Ausgabe: 136 Bits = 17 Bytes.

Vergleich ("klassisch"): Modulmitten ablesen -> Maske weg -> Zickzack lesen ->
Reed-Solomon-Korrektur -> Bytes.

Aufruf:  python schritt1_bild_zu_daten.py [--schritte 4000] [--train 60000]
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import qr_werkzeuge as w

torch.set_num_threads(4)
NUTZBITS = w.NUTZBYTES * 8   # 136


def erzeuge_daten(n, seed, anteil_heil=0.2, stufe=2):
    """Bilder als uint8 speichern (spart Speicher). Ein Teil bleibt unbeschaedigt."""
    rng = np.random.default_rng(seed)
    bilder = np.empty((n, w.BILD, w.BILD), np.uint8)
    bits = np.empty((n, NUTZBITS), np.uint8)
    for i in range(n):
        r, d = w.zufalls_qr(rng)
        b = w.rendere(r)
        if rng.random() > anteil_heil:
            b = w.beschaedige_bild(b, rng, stufe)
        bilder[i] = np.round(b * 255)
        bits[i] = np.unpackbits(np.frombuffer(d, np.uint8))
    return bilder, bits


class BildZuDaten(nn.Module):
    """
    Teil 1 "Augen" (Faltungsnetz/CNN): erkennt aus Pixeln, welches Modul hell oder dunkel ist.
      100x100 Pixel -> 50x50 -> 25x25 Merkmalskarte (25 = 21 Module + Ruhezone)
    Teil 2 "Kopf" (voll verbundene Schichten): verknuepft alle Module miteinander und
      lernt dabei Maske, Zickzack-Reihenfolge und (hoffentlich) etwas Fehlerkorrektur.
    """

    def __init__(self):
        super().__init__()

        def cbr(ein, aus, k=3, s=1):
            return nn.Sequential(nn.Conv2d(ein, aus, k, s, k // 2), nn.BatchNorm2d(aus), nn.ReLU())

        self.augen = nn.Sequential(
            cbr(1, 16, 5, 2),        # 50x50
            cbr(16, 32),
            cbr(32, 64, 3, 2),       # 25x25
            cbr(64, 64),
            cbr(64, 64),
            nn.Conv2d(64, 4, 1),     # 4 Merkmale je Modulposition
        )
        self.kopf = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4 * 25 * 25, 1024), nn.ReLU(),
            nn.Linear(1024, 1024), nn.ReLU(),
            nn.Linear(1024, NUTZBITS),
        )

    def forward(self, x):
        return self.kopf(self.augen(x))


class BildZuDatenV2(BildZuDaten):
    """Wie BildZuDaten, aber mit staerkeren "Augen": erweiterte Faltungen (dilation)
    sehen grosse Teile des Codes auf einmal. Das hilft bei Perspektive und Schatten."""

    def __init__(self, k=48):
        super().__init__()

        def cbr(ein, aus, kern=3, s=1, d=1):
            return nn.Sequential(nn.Conv2d(ein, aus, kern, s, d * (kern // 2), dilation=d),
                                 nn.BatchNorm2d(aus), nn.ReLU())

        self.augen = nn.Sequential(
            cbr(1, 32, 5, 2), cbr(32, 32), cbr(32, k, 3, 2),
            cbr(k, k), cbr(k, k, d=2), cbr(k, k, d=4), cbr(k, k, d=8), cbr(k, k),
            nn.Conv2d(k, 4, 1),
        )


def lade_modell(pfad):
    """Erkennt anhand der gespeicherten Gewichte, ob V1 oder V2."""
    zustand = torch.load(pfad)
    modell = BildZuDatenV2() if "augen.7.0.weight" in zustand else BildZuDaten()
    modell.load_state_dict(zustand)
    return modell.eval()


def klassisch(bilder, bits):
    """Klassischer Weg ohne KI, mit Reed-Solomon."""
    ok_roh = ok_rs = 0
    bitfehler = 0
    for b, ziel in zip(bilder, bits):
        raster = w.bild_zu_raster_naiv(b.astype(np.float32) / 255)
        cw = w.bits_zu_codewoerter(w.raster_zu_bits(raster))
        roh = np.unpackbits(np.frombuffer(w.codewoerter_zu_nutzdaten(cw), np.uint8))
        ok_roh += np.array_equal(roh, ziel)
        korr = w.rs_korrigiere(cw)
        aus = roh if korr is None else np.unpackbits(np.frombuffer(w.codewoerter_zu_nutzdaten(korr), np.uint8))
        ok_rs += np.array_equal(aus, ziel)
        bitfehler += (aus != ziel).sum()
    n = len(bits)
    return ok_roh / n, ok_rs / n, bitfehler / (n * NUTZBITS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--schritte", type=int, default=4000)
    p.add_argument("--train", type=int, default=60000)
    p.add_argument("--test", type=int, default=2000)
    p.add_argument("--stufe", type=int, default=2, help="1 = einfache Schaeden, 2 = mit Perspektive usw.")
    p.add_argument("--v2", action="store_true", help="staerkere Augen (BildZuDatenV2)")
    p.add_argument("--frisch", action="store_true",
                   help="alle 500 Schritte 5%% des Datensatzes durch neue Beispiele ersetzen (weniger Auswendiglernen)")
    a = p.parse_args()

    t0 = time.time()
    xb, yb = erzeuge_daten(a.train, 1, stufe=a.stufe)
    tb, ty = erzeuge_daten(a.test, 999, stufe=a.stufe)
    heil_b, heil_y = erzeuge_daten(500, 7, anteil_heil=1.0)
    print(f"Daten erzeugt in {time.time()-t0:.0f}s", flush=True)

    modell = BildZuDatenV2() if a.v2 else BildZuDaten()
    praefix = "v2_" if a.v2 else ""
    print("Parameter:", sum(p.numel() for p in modell.parameters()), flush=True)
    opt = torch.optim.AdamW(modell.parameters(), 2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.schritte)
    X, Y = torch.from_numpy(xb), torch.from_numpy(yb).float()
    rng = np.random.default_rng(0)

    def bild_tensor(u8):
        return (u8.float() / 255 - 0.5).unsqueeze(1)

    t0 = time.time()
    for s in range(1, a.schritte + 1):
        idx = torch.from_numpy(rng.integers(0, a.train, 64))
        logits = modell(bild_tensor(X[idx]))
        loss = F.binary_cross_entropy_with_logits(logits, Y[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if a.frisch and s % 500 == 0:
            n_neu = a.train // 20
            neu_b, neu_y = erzeuge_daten(n_neu, 10_000 + s, stufe=a.stufe)
            ziel = torch.from_numpy(rng.choice(a.train, n_neu, replace=False))
            X[ziel] = torch.from_numpy(neu_b); Y[ziel] = torch.from_numpy(neu_y).float()
        if s % 250 == 0:
            print(f"Schritt {s:5d}  Verlust {loss.item():.4f}  ({time.time()-t0:.0f}s)", flush=True)

    modell.eval()

    def netz(bilder, ziel):
        with torch.no_grad():
            v = torch.cat([modell(bild_tensor(torch.from_numpy(bilder[i:i + 256])))
                           for i in range(0, len(bilder), 256)])
        v = (v > 0).numpy().astype(np.uint8)
        return (v == ziel).all(1).mean(), (v != ziel).mean()

    print("\nErgebnis auf neuen, nie gesehenen QR-Codes:")
    for name, b, y in (("Testmix (80% beschaedigt)", tb, ty), ("nur unbeschaedigte", heil_b, heil_y)):
        roh, rs, bf_k = klassisch(b, y)
        ok_n, bf_n = netz(b, y)
        print(f"--- {name}")
        print(f"  klassisch ohne Reed-Solomon : {roh*100:5.1f} % alle 17 Bytes richtig")
        print(f"  klassisch mit Reed-Solomon  : {rs*100:5.1f} % alle 17 Bytes richtig  (Bitfehler {bf_k*100:.2f} %)")
        print(f"  neuronales Netz             : {ok_n*100:5.1f} % alle 17 Bytes richtig  (Bitfehler {bf_n*100:.2f} %)")
    torch.save(modell.state_dict(), f"schritt1_modell_{praefix}stufe{a.stufe}.pt")


if __name__ == "__main__":
    main()
