"""
Schritt 2: Hybrid = Netz liest, Reed-Solomon korrigiert.

Das Netz ("Modul-Leser") bekommt das Bild und sagt fuer jedes der 21x21 Module,
wie sicher es schwarz ist (weicher Wert). Danach kommt die klassische Kette:
Maske weg -> Zickzack -> 26 Codewoerter -> Reed-Solomon mit Ausfaellen
(die unsichersten Bytes werden als Ausfall markiert).

Idee: Das Netz ist gut im Ablesen (Geometrie, Schatten, Unschaerfe),
Reed-Solomon ist beweisbar optimal im Korrigieren. Jeder macht, was er am besten kann.

Aufruf:  python schritt2_hybrid.py [--stufe 2] [--schritte 6000] [--train 100000]
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import qr_werkzeuge as w

torch.set_num_threads(4)


def erzeuge_daten(n, seed, stufe=2, anteil_heil=0.2):
    rng = np.random.default_rng(seed)
    bilder = np.empty((n, w.BILD, w.BILD), np.uint8)
    raster = np.empty((n, w.GROESSE, w.GROESSE), np.uint8)
    for i in range(n):
        r, _ = w.zufalls_qr(rng)
        b = w.rendere(r)
        if rng.random() > anteil_heil:
            b = w.beschaedige_bild(b, rng, stufe)
        bilder[i] = np.round(b * 255)
        raster[i] = r
    return bilder, raster


class ModulLeser(nn.Module):
    """Bild (100x100) -> 21x21 Werte. Groesser als 0 = eher schwarz."""

    def __init__(self, k=48):
        super().__init__()

        def cbr(ein, aus, kern=3, s=1, d=1):
            return nn.Sequential(nn.Conv2d(ein, aus, kern, s, d * (kern // 2), dilation=d),
                                 nn.BatchNorm2d(aus), nn.ReLU())

        self.netz = nn.Sequential(
            cbr(1, 32, 5, 2),          # 50x50
            cbr(32, 32),
            cbr(32, k, 3, 2),          # 25x25: eine Zelle je Modul (inkl. Ruhezone)
            cbr(k, k), cbr(k, k, d=2), cbr(k, k, d=4), cbr(k, k, d=8),  # Blick auf den ganzen Code
            cbr(k, k),
            nn.Conv2d(k, 1, 1),
        )

    def forward(self, x):
        return self.netz(x)[:, 0, w.RAND:-w.RAND, w.RAND:-w.RAND]   # Ruhezone abschneiden -> 21x21


def bild_tensor(u8):
    return (torch.as_tensor(u8).float() / 255 - 0.5).unsqueeze(1)


def hybrid_dekodieren(weich: np.ndarray) -> np.ndarray | None:
    """weich: 21x21 Netz-Ausgabe -> korrigierte 26 Codewoerter oder None."""
    hart = (weich > 0).astype(np.uint8)
    cw = w.bits_zu_codewoerter(w.raster_zu_bits(hart))
    sicherheit = np.abs(weich)[w.ZZ_Y, w.ZZ_X].reshape(w.ALLE_CW, 8).min(1)
    return w.rs_mit_ausfaellen(cw, sicherheit)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stufe", type=int, default=2)
    p.add_argument("--schritte", type=int, default=6000)
    p.add_argument("--train", type=int, default=100000)
    a = p.parse_args()

    t0 = time.time()
    xb, yr = erzeuge_daten(a.train, 11, a.stufe)
    print(f"Daten erzeugt in {time.time()-t0:.0f}s", flush=True)
    modell = ModulLeser()
    print("Parameter:", sum(p.numel() for p in modell.parameters()), flush=True)
    opt = torch.optim.AdamW(modell.parameters(), 2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.schritte)
    X, Y = torch.from_numpy(xb), torch.from_numpy(yr).float()
    rng = np.random.default_rng(0)
    t0 = time.time()
    for s in range(1, a.schritte + 1):
        idx = torch.from_numpy(rng.integers(0, a.train, 64))
        logits = modell(bild_tensor(X[idx]))
        loss = F.binary_cross_entropy_with_logits(logits, Y[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if s % 250 == 0:
            with torch.no_grad():
                fehler = ((logits > 0).float() != Y[idx]).float().mean().item()
            print(f"Schritt {s:5d}  Verlust {loss.item():.4f}  Modulfehler {fehler*100:.2f}%  ({time.time()-t0:.0f}s)", flush=True)
    torch.save(modell.state_dict(), f"schritt2_modulleser_stufe{a.stufe}.pt")
    print("gespeichert. Auswertung: python vergleich.py <end-to-end-modell> --hybrid "
          f"schritt2_modulleser_stufe{a.stufe}.pt --stufe {a.stufe}")


if __name__ == "__main__":
    main()
