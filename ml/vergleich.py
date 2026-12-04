"""
Kernfrage von M.: Ist die Reed-Solomon-Fehlerkorrektur optimal, und korrigiert das
neuronale Netz Faelle, die die klassische Fehlerkorrektur NICHT schafft?

Alle Verfahren bekommen exakt dieselben beschaedigten Testbilder (neue Zufallsdaten).

Klassische Gegner (absichtlich stark gemacht):
  K1  Orakel-Leser + Reed-Solomon      : Geometrie ist PERFEKT bekannt (das Netz muss sie
                                          selbst finden!), harte 0/1-Entscheidung je Modul.
  K2  Orakel-Leser + RS mit Ausfaellen : wie K1, nutzt aber die Grauwert-Sicherheit und
                                          markiert unsichere Bytes als Ausfall (Erasure).
Netz:
  NN  Bild -> Netz -> 17 Bytes          : sieht nur Pixel.
  HY  Hybrid (optional, --hybrid)       : Netz liest Module (ohne Geometrie-Geschenk),
                                          danach Reed-Solomon mit Ausfaellen.

Aufgeschluesselt nach "Schadensgrad" = Anzahl falsch gelesener Codewoerter beim Orakel-Leser.
Reed-Solomon (1-L, 7 Pruefbytes) garantiert Korrektur bis 3 kaputte Codewoerter.

Aufruf:  python vergleich.py schritt1_modell_stufe2.pt [--stufe 2] [--n 3000]
"""
import argparse

import numpy as np
import torch

import qr_werkzeuge as w
from schritt1_bild_zu_daten import lade_modell

torch.set_num_threads(4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modell", help="End-to-End-Modell aus schritt1")
    p.add_argument("--hybrid", help="Modul-Leser aus schritt2 (optional)")
    p.add_argument("--stufe", type=int, default=2)
    p.add_argument("--n", type=int, default=3000)
    a = p.parse_args()

    rng = np.random.default_rng(424242)
    bilder, zeilen, beispiele = [], [], []
    for i in range(a.n):
        r, d = w.zufalls_qr(rng)
        b, H = w.beschaedige_bild(w.rendere(r), rng, a.stufe, mit_geometrie=True)
        bilder.append(b)
        weich = w.orakel_lesen(b, H)
        hart = (weich > 0).astype(np.uint8)
        cw = w.bits_zu_codewoerter(w.raster_zu_bits(hart))
        cw_wahr = w.bits_zu_codewoerter(w.raster_zu_bits(r))
        k = int((cw != cw_wahr).sum())
        # Sicherheit je Byte = unsicherstes seiner 8 Bits
        sich_bits = np.abs(weich)[w.ZZ_Y, w.ZZ_X].reshape(w.ALLE_CW, 8).min(1)
        k1 = w.rs_korrigiere(cw)
        k2 = w.rs_mit_ausfaellen(cw, sich_bits)
        zeilen.append([k,
                       k1 is not None and w.codewoerter_zu_nutzdaten(k1) == d,
                       k2 is not None and w.codewoerter_zu_nutzdaten(k2) == d,
                       d])

    modell = lade_modell(a.modell)
    X = torch.from_numpy((np.round(np.stack(bilder) * 255) / 255 - 0.5).astype(np.float32)).unsqueeze(1)
    with torch.no_grad():
        v = torch.cat([modell(X[i:i + 256]) for i in range(0, a.n, 256)])
    v = (v > 0).numpy().astype(np.uint8)
    nn_ok = [np.packbits(v[i]).tobytes() == zeilen[i][3] for i in range(a.n)]

    hy_ok = [False] * a.n
    if a.hybrid:
        from schritt2_hybrid import ModulLeser, hybrid_dekodieren
        leser = ModulLeser()
        leser.load_state_dict(torch.load(a.hybrid))
        leser.eval()
        with torch.no_grad():
            weich = torch.cat([leser(X[i:i + 256]) for i in range(0, a.n, 256)]).numpy()
        for i in range(a.n):
            korr = hybrid_dekodieren(weich[i])
            hy_ok[i] = korr is not None and w.codewoerter_zu_nutzdaten(korr) == zeilen[i][3]

    print(f"Testbilder: {a.n}, Schadensstufe {a.stufe}")
    print(f"{'kaputte CW':>10} {'Anzahl':>7} {'K1 RS':>8} {'K2 RS+Ausf.':>12} {'Netz':>8} {'Hybrid':>8}   {'nur Netz':>9} {'nur klass.':>10} {'nur Hybr.':>10}")
    gruppen = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 7), (8, 12), (13, 26)]
    for lo, hi in gruppen:
        idx = [i for i, z in enumerate(zeilen) if lo <= z[0] <= hi]
        if not idx:
            continue
        k1 = np.mean([zeilen[i][1] for i in idx]); k2 = np.mean([zeilen[i][2] for i in idx])
        nn = np.mean([nn_ok[i] for i in idx])
        hy = np.mean([hy_ok[i] for i in idx])
        nur_hy = sum(hy_ok[i] and not (zeilen[i][1] or zeilen[i][2]) for i in idx)
        nur_nn = sum(nn_ok[i] and not (zeilen[i][1] or zeilen[i][2]) for i in idx)
        nur_kl = sum((zeilen[i][1] or zeilen[i][2]) and not nn_ok[i] for i in idx)
        name = f"{lo}" if lo == hi else f"{lo}-{hi}"
        print(f"{name:>10} {len(idx):7d} {k1*100:7.1f}% {k2*100:11.1f}% {nn*100:7.1f}% {hy*100:7.1f}%   {nur_nn:9d} {nur_kl:10d} {nur_hy:10d}")
    k1 = np.mean([z[1] for z in zeilen]); k2 = np.mean([z[2] for z in zeilen]); nn = np.mean(nn_ok)
    print(f"{'gesamt':>10} {a.n:7d} {k1*100:7.1f}% {k2*100:11.1f}% {nn*100:7.1f}% {np.mean(hy_ok)*100:7.1f}%")
    print("\n'nur Netz'  = Netz richtig, beide klassischen Verfahren falsch")
    print("'nur klass.' = mindestens ein klassisches Verfahren richtig, Netz falsch")
    print("'nur Hybr.'  = Hybrid richtig, beide klassischen Orakel-Verfahren falsch")


if __name__ == "__main__":
    main()
