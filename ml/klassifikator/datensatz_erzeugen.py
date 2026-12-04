"""
Schritt 1: Datensatz erzeugen.

Erzeugt QR-Code-Bilder mit dem qrcodegen.py aus diesem Repository und
speichert zu jedem Bild die "richtige Antwort" (das Label):
  - ecc  = Fehlerkorrekturstufe  (0=L, 1=M, 2=Q, 3=H)
  - mask = Maskenmuster          (0 bis 7)

Aufruf (aus dem Repo-Hauptordner):
    python ml/klassifikator/datensatz_erzeugen.py --anzahl 8000 --ziel ml/klassifikator/daten
"""
import argparse
import csv
import os
import random
import string
import sys

import numpy as np
from PIL import Image

# qrcodegen.py liegt im Ordner python/ des Repos -> zum Suchpfad hinzufügen
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from qrcodegen import QrCode, QrSegment  # noqa: E402

ECC_STUFEN = [QrCode.Ecc.LOW, QrCode.Ecc.MEDIUM, QrCode.Ecc.QUARTILE, QrCode.Ecc.HIGH]
ECC_NAMEN = ["L", "M", "Q", "H"]

# ANNAHME: Wir nutzen immer QR-Version 2 (25x25 Module). Dann sind alle Bilder
# gleich groß und das Netz muss nicht mit unterschiedlichen Größen umgehen.
# Version 2 fasst bei Stufe H höchstens 14 Byte -> Texte bis 14 Zeichen.
QR_VERSION = 2
MAX_TEXTLAENGE = 14
PIXEL_PRO_MODUL = 2   # jedes QR-"Kästchen" wird 2x2 Pixel groß
RAND_MODULE = 4       # weißer Rand ("quiet zone") in Modulen


def zufallstext(rng: random.Random) -> str:
    laenge = rng.randint(1, MAX_TEXTLAENGE)
    return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(laenge))


def qr_als_bild(qr: QrCode, rng: random.Random, verrauschen: bool) -> np.ndarray:
    """Wandelt den QR-Code in ein Graustufenbild (Werte 0..255) um."""
    n = qr.get_size()
    gesamt = n + 2 * RAND_MODULE
    gitter = np.ones((gesamt, gesamt), dtype=np.float32)  # 1 = weiß
    for y in range(n):
        for x in range(n):
            if qr.get_module(x, y):
                gitter[y + RAND_MODULE, x + RAND_MODULE] = 0.0  # 0 = schwarz
    bild = np.kron(gitter, np.ones((PIXEL_PRO_MODUL, PIXEL_PRO_MODUL), dtype=np.float32))

    if verrauschen:
        # ANNAHME: Leichte Störungen machen die Aufgabe etwas realistischer
        # (wie ein schlechter Scan): Kontrast ändern, Rauschen, kleine Verschiebung.
        hell = rng.uniform(0.75, 1.0)
        dunkel = rng.uniform(0.0, 0.25)
        bild = dunkel + bild * (hell - dunkel)
        bild = bild + np.random.default_rng(rng.randrange(2**32)).normal(0, 0.08, bild.shape)
        dx, dy = rng.randint(-2, 2), rng.randint(-2, 2)
        bild = np.roll(bild, (dy, dx), axis=(0, 1))
        bild = np.clip(bild, 0.0, 1.0)

    return (bild * 255).astype(np.uint8)


def main() -> None:
    p = argparse.ArgumentParser(description="QR-Code-Datensatz erzeugen")
    p.add_argument("--anzahl", type=int, default=8000, help="Anzahl Bilder")
    p.add_argument("--ziel", default=os.path.join(os.path.dirname(__file__), "daten"))
    p.add_argument("--seed", type=int, default=42, help="Startwert für den Zufall (reproduzierbar)")
    p.add_argument("--ohne-rauschen", action="store_true", help="saubere Bilder ohne Störungen")
    args = p.parse_args()

    rng = random.Random(args.seed)
    bilder_ordner = os.path.join(args.ziel, "bilder")
    os.makedirs(bilder_ordner, exist_ok=True)

    with open(os.path.join(args.ziel, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["datei", "text", "ecc", "ecc_name", "mask"])
        for i in range(args.anzahl):
            # Labels gleichmäßig zufällig wählen -> jede Klasse kommt etwa gleich oft vor
            ecc_index = rng.randrange(4)
            mask = rng.randrange(8)
            text = zufallstext(rng)
            segs = QrSegment.make_segments(text)
            # boostecl=False: sonst würde die Bibliothek die Stufe eigenmächtig erhöhen
            # und das Label wäre falsch. mask=...: wir erzwingen das gewünschte Muster.
            qr = QrCode.encode_segments(segs, ECC_STUFEN[ecc_index],
                                        minversion=QR_VERSION, maxversion=QR_VERSION,
                                        mask=mask, boostecl=False)
            assert qr.get_mask() == mask and qr.get_error_correction_level() is ECC_STUFEN[ecc_index]

            datei = f"qr_{i:05d}.png"
            Image.fromarray(qr_als_bild(qr, rng, not args.ohne_rauschen), mode="L").save(
                os.path.join(bilder_ordner, datei))
            w.writerow([datei, text, ecc_index, ECC_NAMEN[ecc_index], mask])

    print(f"{args.anzahl} Bilder gespeichert in {args.ziel}")


if __name__ == "__main__":
    main()
