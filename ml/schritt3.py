"""
Runde 3: zufaellige Maske, beliebige Version/Stufe, Chase-Dekoder.

Trainieren:
  python schritt3.py trainiere --version 1 --stufe L --art hybrid
  python schritt3.py trainiere --version 1 --stufe L --art e2e
  python schritt3.py trainiere --version 3 --stufe Q --art hybrid
  python schritt3.py trainiere --version 3 --stufe Q --art e2e
Vergleichen (nimmt die Modelle von oben):
  python schritt3.py vergleiche --version 3 --stufe Q

Arten:
  hybrid : Netz liest nur die Module (weiche Werte). Format, Maske, Zickzack, Entschachteln und
           Reed-Solomon macht danach die klassische Kette.
  e2e    : Bild -> Netz -> Nutzbytes. Das Netz muss auch Maske (jetzt zufaellig!), Zickzack
           und Blockverschachtelung selbst lernen.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import qr_werkzeuge as w
from qr_allgemein import QrTyp

torch.set_num_threads(4)
# Grafikkarte (CUDA) benutzen, wenn vorhanden, sonst CPU
GERAET = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ Daten

def erzeuge_daten(typ: QrTyp, n: int, seed: int, stufe: int = 2, anteil_heil: float = 0.2,
                  mit_geometrie: bool = False):
    rng = np.random.default_rng(seed)
    seite = (typ.groesse + 2 * w.RAND) * w.PX
    bilder = np.empty((n, seite, seite), np.uint8)
    raster = np.empty((n, typ.groesse, typ.groesse), np.uint8)
    nutz, H_alle = [], []
    for i in range(n):
        r, d, _ = typ.zufall(rng)
        b = w.rendere(r)
        H = np.eye(3)
        if rng.random() > anteil_heil:
            b, H = w.beschaedige_bild(b, rng, stufe, mit_geometrie=True)
        bilder[i] = np.round(b * 255)
        raster[i] = r
        nutz.append(d)
        H_alle.append(H)
    if mit_geometrie:
        return bilder, raster, nutz, H_alle
    return bilder, raster, nutz


def bild_tensor(u8):
    return (torch.as_tensor(u8).float() / 255 - 0.5).unsqueeze(1)


# ----------------------------------------------------------------- Netze

def cbr(ein, aus, kern=3, s=1, d=1):
    return nn.Sequential(nn.Conv2d(ein, aus, kern, s, d * (kern // 2), dilation=d),
                         nn.BatchNorm2d(aus), nn.ReLU())


def augen(k, aus):
    """Faltungsnetz: Bild -> eine Zelle je Modul (Pixel/4), mit weitem Blick (dilation)."""
    return nn.Sequential(
        cbr(1, 32, 5, 2), cbr(32, 32), cbr(32, k, 3, 2),
        cbr(k, k), cbr(k, k, d=2), cbr(k, k, d=4), cbr(k, k, d=8), cbr(k, k),
        nn.Conv2d(k, aus, 1),
    )


class ModulLeser(nn.Module):
    def __init__(self, typ: QrTyp, k=48):
        super().__init__()
        self.netz = augen(k, 1)

    def forward(self, x):
        return self.netz(x)[:, 0, w.RAND:-w.RAND, w.RAND:-w.RAND]


class BildZuDaten(nn.Module):
    def __init__(self, typ: QrTyp, k=48):
        super().__init__()
        zellen = typ.groesse + 2 * w.RAND
        self.augen = augen(k, 4)
        self.kopf = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4 * zellen * zellen, 1024), nn.ReLU(),
            nn.Linear(1024, 1024), nn.ReLU(),
            nn.Linear(1024, typ.nutzbytes * 8),
        )

    def forward(self, x):
        return self.kopf(self.augen(x))


def dateiname(typ, art):
    return f"schritt3_{art}_v{typ.version}{typ.stufe}.pt"


# ---------------------------------------------------------------- Training

def trainiere(a):
    typ = QrTyp(a.version, a.stufe)
    print(typ, "| Geraet:", GERAET, flush=True)
    t0 = time.time()
    xb, yr, nutz = erzeuge_daten(typ, a.train, 1)
    print(f"Daten erzeugt in {time.time()-t0:.0f}s", flush=True)
    X = torch.from_numpy(xb)
    if a.art == "hybrid":
        modell = ModulLeser(typ)
        Y = torch.from_numpy(yr).float()
    else:
        modell = BildZuDaten(typ)
        Y = torch.from_numpy(np.stack([np.unpackbits(np.frombuffer(d, np.uint8)) for d in nutz])).float()
    print("Parameter:", sum(p.numel() for p in modell.parameters()), flush=True)
    modell = modell.to(GERAET)
    lr = 2e-3 * (a.batch / 64) ** 0.5          # groessere Stapel vertragen eine etwas hoehere Lernrate
    opt = torch.optim.AdamW(modell.parameters(), lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=a.schritte)
    rng = np.random.default_rng(0)
    t0 = time.time()
    for s in range(1, a.schritte + 1):
        idx = torch.from_numpy(rng.integers(0, a.train, a.batch))
        ziel_y = Y[idx].to(GERAET, non_blocking=True)
        logits = modell(bild_tensor(X[idx]).to(GERAET, non_blocking=True))
        loss = F.binary_cross_entropy_with_logits(logits, ziel_y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if a.art == "e2e" and s % 500 == 0:          # frische Daten gegen Auswendiglernen
            n_neu = int(a.train * a.frisch)
            nb, _, nn_ = erzeuge_daten(typ, n_neu, 10_000 + s)
            ziel = torch.from_numpy(rng.choice(a.train, n_neu, replace=False))
            X[ziel] = torch.from_numpy(nb)
            Y[ziel] = torch.from_numpy(np.stack([np.unpackbits(np.frombuffer(d, np.uint8)) for d in nn_])).float()
        if s % 250 == 0:
            fehler = ((logits > 0).float() != ziel_y).float().mean().item()
            print(f"Schritt {s:5d}  Verlust {loss.item():.4f}  Bitfehler {fehler*100:.2f}%  ({time.time()-t0:.0f}s)", flush=True)
        if s % 5000 == 0:                            # Zwischenstand sichern (z. B. falls Colab abbricht)
            torch.save(modell.state_dict(), dateiname(typ, a.art))
    torch.save(modell.state_dict(), dateiname(typ, a.art))
    print("gespeichert:", dateiname(typ, a.art))


# ---------------------------------------------------------------- Vergleich

def vergleiche(a):
    typ = QrTyp(a.version, a.stufe)
    print(typ)
    bilder, raster, nutz, Hs = erzeuge_daten(typ, a.n, 424242, anteil_heil=0.0, mit_geometrie=True)
    X = bild_tensor(torch.from_numpy(bilder))

    def netz_ausgabe(modell):
        modell.to(GERAET).eval()
        with torch.no_grad():
            return torch.cat([modell(X[i:i + 128].to(GERAET)).cpu() for i in range(0, a.n, 128)]).numpy()

    leser = ModulLeser(typ); leser.load_state_dict(torch.load(dateiname(typ, "hybrid"), map_location="cpu"))
    e2e = BildZuDaten(typ); e2e.load_state_dict(torch.load(dateiname(typ, "e2e"), map_location="cpu"))
    weich_netz = netz_ausgabe(leser)
    bits_e2e = (netz_ausgabe(e2e) > 0).astype(np.uint8)

    spalten = ["K rs", "K ausf.", "K chase", "H rs", "H ausf.", "H chase", "E2E"]
    ergebnis = np.zeros((a.n, len(spalten)), bool)
    kaputt = np.zeros(a.n, int)
    t0 = time.time()
    for i in range(a.n):
        orakel = w.orakel_lesen(bilder[i].astype(np.float32) / 255, Hs[i], typ.groesse)
        maske = typ.lies_format(np.sign(raster[i].astype(np.float32) * 2 - 1))[1]   # nur fuer die Statistik
        cw_o, _ = typ.codewoerter(orakel, maske)
        cw_w, _ = typ.codewoerter(raster[i].astype(np.float32) * 2 - 1, maske)
        kaputt[i] = int((cw_o != cw_w).sum())
        for j, v in enumerate(("rs", "ausfall", "chase")):
            ergebnis[i, j] = typ.dekodiere(orakel, v) == nutz[i]
            ergebnis[i, 3 + j] = typ.dekodiere(weich_netz[i], v) == nutz[i]
        ergebnis[i, 6] = np.packbits(bits_e2e[i]).tobytes() == nutz[i]
        if i % 500 == 499:
            print(f"  {i+1}/{a.n} ausgewertet ({time.time()-t0:.0f}s)", flush=True)

    grenze = typ.ecc_je_block // 2 * typ.n_bloecke
    print(f"\nK = klassischer Orakel-Leser (Geometrie geschenkt), H = Hybrid (Netz liest), E2E = Bild -> Netz -> Bytes")
    print(f"Spalten: Anteil mit ALLEN {typ.nutzbytes} Nutzbytes korrekt. Maske zufaellig (0-7).")
    print(f"RS garantiert je Block bis {typ.ecc_je_block // 2} kaputte Codewoerter "
          f"({typ.n_bloecke} Block/Bloecke, zusammen hoechstens {grenze}).\n")
    print(f"{'kaputte CW':>10} {'Anzahl':>7} " + " ".join(f"{s:>8}" for s in spalten))
    oben = typ.alle_cw
    stufen = sorted({0, 1, 2, 3, grenze // 2, grenze, grenze + 1, grenze + 3, 2 * grenze, oben + 1})
    for lo, hi in zip(stufen[:-1], stufen[1:]):
        idx = (kaputt >= lo) & (kaputt < hi)
        if idx.sum() == 0:
            continue
        name = f"{lo}" if hi == lo + 1 else f"{lo}-{hi-1}"
        print(f"{name:>10} {idx.sum():7d} " + " ".join(f"{v*100:7.1f}%" for v in ergebnis[idx].mean(0)))
    print(f"{'gesamt':>10} {a.n:7d} " + " ".join(f"{v*100:7.1f}%" for v in ergebnis.mean(0)))
    nur_netz = ergebnis[:, 5] & ~ergebnis[:, 2]
    nur_klass = ergebnis[:, 2] & ~ergebnis[:, 5]
    print(f"\nHybrid+Chase richtig, Orakel+Chase falsch: {nur_netz.sum()}   umgekehrt: {nur_klass.sum()}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="befehl", required=True)
    t = sub.add_parser("trainiere")
    t.add_argument("--version", type=int, default=1)
    t.add_argument("--stufe", default="L")
    t.add_argument("--art", choices=["hybrid", "e2e"], required=True)
    t.add_argument("--schritte", type=int, default=6000)
    t.add_argument("--train", type=int, default=80000)
    t.add_argument("--batch", type=int, default=64, help="Beispiele pro Schritt (GPU: 256)")
    t.add_argument("--frisch", type=float, default=0.05,
                   help="Anteil des Datensatzes, der alle 500 Schritte erneuert wird (nur e2e)")
    v = sub.add_parser("vergleiche")
    v.add_argument("--version", type=int, default=1)
    v.add_argument("--stufe", default="L")
    v.add_argument("--n", type=int, default=2000)
    a = p.parse_args()
    trainiere(a) if a.befehl == "trainiere" else vergleiche(a)


if __name__ == "__main__":
    main()
