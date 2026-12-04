"""
Experiment 2 (Idee von M.): Kann ein Modell die Fehlerkorrektur selbst lernen?

Ein kleiner Transformer (dieselbe Bauart wie ein LLM, nur winzig) bekommt die
26 Codewoerter eines beschaedigten QR-Codes als 26 "Tokens" (je 8 Bit) und soll
die 26 richtigen Codewoerter ausgeben. Die Schaeden entstehen auf dem Raster
(gekippte Module, Flecken) und landen ueber die Zickzack-Anordnung in den Bytes.

Wichtig: Die Nutzdaten sind Zufall. Das Modell kann also nichts auswendig lernen,
sondern muss die Regeln von Reed-Solomon (Rechnen in GF(256)) selbst herausfinden.

Vergleich, aufgeschluesselt nach Anzahl kaputter Codewoerter:
  - nichts tun, klassisches Reed-Solomon, Transformer, Transformer + Reed-Solomon

Aufruf:  python exp2_fec_transformer.py [--schritte 6000]
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import qr_werkzeuge as w

torch.set_num_threads(4)


def saubere_raster(n, seed):
    rng = np.random.default_rng(seed)
    return np.stack([w.zufalls_qr(rng)[0] for _ in range(n)])


def beschaedigter_stapel(raster, rng, max_kipp):
    kaputt = np.stack([w.beschaedige_raster(r, rng, max_kipp) for r in raster])
    x = w.raster_zu_bits(kaputt).reshape(-1, w.ALLE_CW, 8)
    y = w.raster_zu_bits(raster).reshape(-1, w.ALLE_CW, 8)
    return x, y


class FecTransformer(nn.Module):
    def __init__(self, d=128, schichten=6, koepfe=8):
        super().__init__()
        self.ein = nn.Linear(8, d)                       # 8 Bits -> Token-Vektor
        self.pos = nn.Parameter(torch.randn(w.ALLE_CW, d) * 0.02)  # Position 0..25
        schicht = nn.TransformerEncoderLayer(d, koepfe, 4 * d, dropout=0.0,
                                             batch_first=True, norm_first=True)
        self.kern = nn.TransformerEncoder(schicht, schichten)
        self.aus = nn.Linear(d, 8)                       # Token-Vektor -> 8 Bit-Logits

    def forward(self, bits):                             # bits: (B, 26, 8)
        h = self.ein(bits.float() * 2 - 1) + self.pos
        return self.aus(self.kern(h))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--schritte", type=int, default=6000)
    p.add_argument("--train", type=int, default=60000)
    p.add_argument("--test", type=int, default=3000)
    p.add_argument("--max_kipp", type=int, default=6)
    a = p.parse_args()

    t0 = time.time()
    train = saubere_raster(a.train, 1)
    test = saubere_raster(a.test, 999)
    print(f"Daten erzeugt in {time.time()-t0:.0f}s", flush=True)

    modell = FecTransformer()
    print("Parameter:", sum(p.numel() for p in modell.parameters()))
    opt = torch.optim.AdamW(modell.parameters(), 1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.schritte)
    rng = np.random.default_rng(0)
    t0 = time.time()
    for s in range(1, a.schritte + 1):
        x, y = beschaedigter_stapel(train[rng.integers(0, a.train, 128)], rng, a.max_kipp)
        logits = modell(torch.from_numpy(x))
        loss = F.binary_cross_entropy_with_logits(logits, torch.from_numpy(y).float())
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if s % 250 == 0:
            print(f"Schritt {s:5d}  Verlust {loss.item():.4f}  ({time.time()-t0:.0f}s)", flush=True)

    # ---- bitgenaue Auswertung
    modell.eval()
    rng = np.random.default_rng(12345)
    x, y = beschaedigter_stapel(test, rng, a.max_kipp)
    with torch.no_grad():
        vb = (modell(torch.from_numpy(x)) > 0).numpy().astype(np.uint8)
    cw_x = np.packbits(x, axis=-1)[..., 0]
    cw_y = np.packbits(y, axis=-1)[..., 0]
    cw_m = np.packbits(vb, axis=-1)[..., 0]
    kaputt = (cw_x != cw_y).sum(1)

    def richtig(cw):
        return cw is not None and np.array_equal(cw, ref)

    zeilen = {}
    for i in range(len(test)):
        ref = cw_y[i]
        k = min(int(kaputt[i]), 7)
        z = zeilen.setdefault(k, np.zeros(5))
        z += [1, richtig(cw_x[i]), richtig(w.rs_korrigiere(cw_x[i])),
              richtig(cw_m[i]), richtig(w.rs_korrigiere(cw_m[i]))]
    print("\nAnteil komplett richtiger Codes (alle 26 Codewoerter korrekt):")
    print(f"{'kaputte CW':>10} {'Anzahl':>7} {'ohne':>7} {'Reed-S.':>8} {'Transf.':>8} {'Tr.+RS':>8}")
    gesamt = np.zeros(5)
    for k in sorted(zeilen):
        z = zeilen[k]; gesamt += z
        name = f"{k}" if k < 7 else "7+"
        print(f"{name:>10} {int(z[0]):7d} " + " ".join(f"{v/z[0]*100:7.1f}%" for v in z[1:]))
    print(f"{'gesamt':>10} {int(gesamt[0]):7d} " + " ".join(f"{v/gesamt[0]*100:7.1f}%" for v in gesamt[1:]))
    bitfehler_vorher = (x != y).mean() * 100
    bitfehler_nachher = (vb != y).mean() * 100
    print(f"\nBitfehler in den 208 Datenbits: vorher {bitfehler_vorher:.2f}%, nach Transformer {bitfehler_nachher:.2f}%")
    torch.save(modell.state_dict(), "zusatz_transformer.pt")


if __name__ == "__main__":
    main()
