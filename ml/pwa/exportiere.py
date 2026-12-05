"""
Bringt die trainierten Hybrid-Netze (Runde 3) in den Browser.

Fuer jeden Typ (1-L, 3-Q) entstehen in app/modelle/:
  v1L.onnx  das Netz im Austauschformat ONNX (laeuft mit onnxruntime-web im Handy-Browser)
  v1L.json  alle Tabellen der klassischen Kette (Zickzack, Masken, Bloecke, Formatbits),
            erzeugt aus ml/qr_allgemein.py, damit JavaScript exakt dasselbe rechnet wie Python

Aufruf (im Ordner ml/, wo die .pt-Dateien von schritt3.py liegen):
  python pwa/exportiere.py
"""
import json
import os
import sys

import numpy as np
import torch

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HIER, ".."))
import qr_werkzeuge as w            # noqa: E402
from qr_allgemein import QrTyp      # noqa: E402
from schritt3 import ModulLeser, dateiname  # noqa: E402

ZIEL = os.path.join(HIER, "app", "modelle")


def tabellen(typ: QrTyp) -> dict:
    n = typ.groesse
    return {
        "name": f"{typ.version}-{typ.stufe}",
        "version": typ.version, "stufe": typ.stufe, "groesse": n,
        "rand": w.RAND, "px": w.PX, "bild": (n + 2 * w.RAND) * w.PX,
        "alle_cw": typ.alle_cw, "ecc_je_block": typ.ecc_je_block,
        "block_daten": typ.block_daten, "nutzbytes": typ.nutzbytes, "laengenbits": typ.laengenbits,
        "verschachtelung": [list(map(int, v)) for v in typ.verschachtelung],
        "zz": (typ.zz_y * n + typ.zz_x).tolist(),
        "masken": [m.ravel().astype(int).tolist() for m in typ.maskenmuster],
        "format_pos": [[int(y), int(x)] for y, x in typ.format_pos[0] + typ.format_pos[1]],
        "format_tabelle": [[e, m, int(b)] for (e, m), b in typ.format_tabelle.items()],
    }


def main():
    os.makedirs(ZIEL, exist_ok=True)
    for version, stufe in ((1, "L"), (3, "Q")):
        typ = QrTyp(version, stufe)
        name = f"v{version}{stufe}"
        with open(os.path.join(ZIEL, name + ".json"), "w") as f:
            json.dump(tabellen(typ), f, separators=(",", ":"))
        pt = dateiname(typ, "hybrid")
        if not os.path.exists(pt):
            print(f"{pt} fehlt - erst trainieren: python schritt3.py trainiere --version {version} "
                  f"--stufe {stufe} --art hybrid")
            continue
        modell = ModulLeser(typ)
        modell.load_state_dict(torch.load(pt, map_location="cpu"))
        modell.eval()
        seite = (typ.groesse + 2 * w.RAND) * w.PX
        beispiel = torch.zeros(1, 1, seite, seite)
        onnx_pfad = os.path.join(ZIEL, name + ".onnx")
        torch.onnx.export(modell, beispiel, onnx_pfad, input_names=["bild"], output_names=["module"],
                          opset_version=17, dynamo=False)

        # Selbsttest: liefert ONNX dasselbe wie PyTorch?
        import onnxruntime as ort
        rng = np.random.default_rng(0)
        x = torch.from_numpy(rng.uniform(-0.5, 0.5, (1, 1, seite, seite)).astype(np.float32))
        with torch.no_grad():
            a = modell(x).numpy()
        b = ort.InferenceSession(onnx_pfad).run(None, {"bild": x.numpy()})[0]
        print(f"{name}: {os.path.getsize(onnx_pfad)/1024:.0f} KB, Eingabe {seite}x{seite}, "
              f"Ausgabe {typ.groesse}x{typ.groesse}, max. Abweichung ONNX/PyTorch {np.abs(a-b).max():.2e}")


if __name__ == "__main__":
    main()
