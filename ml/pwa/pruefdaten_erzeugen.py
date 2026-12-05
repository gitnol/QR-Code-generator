"""
Erzeugt Pruefdaten fuer test/qr.test.mjs: weiche Modulwerte mit Schaeden und das,
was die Python-Kette (qr_allgemein.py) daraus macht. Der JavaScript-Test prueft,
dass app/js/qr.js zum selben Ergebnis kommt.

Aufruf (im Ordner ml/): python pwa/pruefdaten_erzeugen.py
"""
import json
import os
import sys

import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HIER, ".."))
from qr_allgemein import QrTyp  # noqa: E402


def main(n=150):
    rng = np.random.default_rng(7)
    faelle = []
    for version, stufe in ((1, "L"), (3, "Q")):
        typ = QrTyp(version, stufe)
        for _ in range(n):
            r, d, m = typ.zufall(rng)
            weich = (r.astype(np.float32) * 2 - 1) * rng.uniform(0.5, 3, r.shape)
            weich += rng.normal(0, rng.uniform(0.2, 1.4), r.shape)           # Rauschen
            k = int(rng.integers(0, typ.alle_cw // 3))                        # zusaetzlich Module kippen
            idx = rng.choice(len(typ.zz_y), k, replace=False)
            weich[typ.zz_y[idx], typ.zz_x[idx]] *= -rng.uniform(0.1, 1.5, k)
            weich = weich.astype(np.float32)
            erg = {v: typ.dekodiere(weich, v) for v in ("roh", "rs", "ausfall", "chase")}
            faelle.append({"typ": f"v{version}{stufe}", "weich": [round(float(x), 5) for x in weich.ravel()],
                           "wahr": d.hex(), **{v: (e.hex() if e is not None else None) for v, e in erg.items()}})
    with open(os.path.join(HIER, "test", "pruefdaten.json"), "w") as f:
        json.dump(faelle, f, separators=(",", ":"))
    print(len(faelle), "Faelle")


if __name__ == "__main__":
    main()
