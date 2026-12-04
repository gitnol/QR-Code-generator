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
from PIL import Image, ImageFilter

# qrcodegen.py liegt im Ordner python/ des Repos -> zum Suchpfad hinzufügen
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from qrcodegen import QrCode, QrSegment  # noqa: E402

ECC_STUFEN = [QrCode.Ecc.LOW, QrCode.Ecc.MEDIUM, QrCode.Ecc.QUARTILE, QrCode.Ecc.HIGH]
ECC_NAMEN = ["L", "M", "Q", "H"]

# Standard: immer QR-Version 2 (25x25 Module), dann sind alle Bilder gleich groß.
# Mit --min-version/--max-version lassen sich auch größere Versionen mischen;
# die Bilder werden dann mit --bildgroesse auf eine feste Größe skaliert.
PIXEL_PRO_MODUL = 2   # jedes QR-"Kästchen" wird 2x2 Pixel groß
RAND_MODULE = 4       # weißer Rand ("quiet zone") in Modulen


def max_bytes(version: int, ecc) -> int:
    """Wie viele Zeichen passen ungefähr in diese Version/Stufe? (Byte-Modus)"""
    # Nutzdaten-Codewörter minus ca. 3 Byte für Modus- und Längenangabe
    return QrCode._get_num_data_codewords(version, ecc) - 3


def zufallstext(rng: random.Random, max_laenge: int) -> str:
    laenge = rng.randint(1, max_laenge)
    return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(laenge))


def qr_als_bild(qr: QrCode, rng: random.Random, stoerung: str, bildgroesse: int,
                anpassung: str = "auffuellen") -> np.ndarray:
    """Wandelt den QR-Code in ein Graustufenbild (Werte 0..255) um."""
    n = qr.get_size()
    gesamt = n + 2 * RAND_MODULE
    gitter = np.ones((gesamt, gesamt), dtype=np.float32)  # 1 = weiß
    for y in range(n):
        for x in range(n):
            if qr.get_module(x, y):
                gitter[y + RAND_MODULE, x + RAND_MODULE] = 0.0  # 0 = schwarz
    bild = np.kron(gitter, np.ones((PIXEL_PRO_MODUL, PIXEL_PRO_MODUL), dtype=np.float32))

    # Auf feste Bildgröße bringen (nötig, wenn Versionen unterschiedlich groß sind)
    if bildgroesse and bild.shape[0] != bildgroesse:
        if anpassung == "skalieren":
            # Ganzen Code auf N x N strecken/stauchen -> Module sind je nach Version
            # unterschiedlich groß und die Formatbits liegen an wechselnden Stellen.
            pil = Image.fromarray((bild * 255).astype(np.uint8))
            bild = np.asarray(pil.resize((bildgroesse, bildgroesse), Image.BILINEAR), dtype=np.float32) / 255.0
        else:
            # "auffuellen": Code oben links auf eine weiße Fläche legen. Module bleiben
            # 2 Pixel groß und die Formatbits am oberen linken Eck liegen immer gleich.
            if bild.shape[0] > bildgroesse:
                raise ValueError(f"Bild ({bild.shape[0]} px) ist größer als --bildgroesse {bildgroesse}")
            flaeche = np.ones((bildgroesse, bildgroesse), dtype=np.float32)
            flaeche[:bild.shape[0], :bild.shape[1]] = bild
            bild = flaeche

    if stoerung == "stark":
        # Deutlich schlechterer "Scan": leichte Drehung und Unschärfe vorab
        pil = Image.fromarray((bild * 255).astype(np.uint8))
        pil = pil.rotate(rng.uniform(-5, 5), resample=Image.BILINEAR, fillcolor=255)
        pil = pil.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
        bild = np.asarray(pil, dtype=np.float32) / 255.0

    if stoerung in ("leicht", "stark"):
        # Leichte Störungen machen die Aufgabe etwas realistischer
        # (wie ein schlechter Scan): Kontrast ändern, Rauschen, kleine Verschiebung.
        staerke = 1 if stoerung == "leicht" else 2
        hell = rng.uniform(1.0 - 0.25 * staerke, 1.0)
        dunkel = rng.uniform(0.0, 0.25 * staerke)
        bild = dunkel + bild * (hell - dunkel)
        bild = bild + np.random.default_rng(rng.randrange(2**32)).normal(0, 0.08 * staerke, bild.shape)
        dx, dy = rng.randint(-2 * staerke, 2 * staerke), rng.randint(-2 * staerke, 2 * staerke)
        bild = np.roll(bild, (dy, dx), axis=(0, 1))
        bild = np.clip(bild, 0.0, 1.0)

    return (bild * 255).astype(np.uint8)


def main() -> None:
    p = argparse.ArgumentParser(description="QR-Code-Datensatz erzeugen")
    p.add_argument("--anzahl", type=int, default=8000, help="Anzahl Bilder")
    p.add_argument("--ziel", default=os.path.join(os.path.dirname(__file__), "daten"))
    p.add_argument("--seed", type=int, default=42, help="Startwert für den Zufall (reproduzierbar)")
    p.add_argument("--stoerung", choices=["keine", "leicht", "stark"], default="leicht",
                   help="wie stark die Bilder verschmutzt werden")
    p.add_argument("--min-version", type=int, default=2, help="kleinste QR-Version (1..40)")
    p.add_argument("--max-version", type=int, default=2, help="größte QR-Version (1..40)")
    p.add_argument("--bildgroesse", type=int, default=0,
                   help="alle Bilder auf N x N Pixel bringen (0 = Originalgröße)")
    p.add_argument("--anpassung", choices=["auffuellen", "skalieren"], default="auffuellen",
                   help="wie die feste Bildgröße erreicht wird (siehe README, Runde 2)")
    args = p.parse_args()
    if args.min_version != args.max_version and not args.bildgroesse:
        p.error("Bei gemischten Versionen bitte --bildgroesse angeben, z. B. 130")

    rng = random.Random(args.seed)
    bilder_ordner = os.path.join(args.ziel, "bilder")
    os.makedirs(bilder_ordner, exist_ok=True)

    with open(os.path.join(args.ziel, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["datei", "text", "version", "ecc", "ecc_name", "mask"])
        for i in range(args.anzahl):
            # Labels gleichmäßig zufällig wählen -> jede Klasse kommt etwa gleich oft vor
            ecc_index = rng.randrange(4)
            mask = rng.randrange(8)
            # (nur würfeln, wenn es mehrere Versionen gibt -> Runde-1-Daten bleiben reproduzierbar)
            version = (rng.randint(args.min_version, args.max_version)
                       if args.min_version != args.max_version else args.min_version)
            text = zufallstext(rng, max_bytes(version, ECC_STUFEN[ecc_index]))
            segs = QrSegment.make_segments(text)
            # boostecl=False: sonst würde die Bibliothek die Stufe eigenmächtig erhöhen
            # und das Label wäre falsch. mask=...: wir erzwingen das gewünschte Muster.
            qr = QrCode.encode_segments(segs, ECC_STUFEN[ecc_index],
                                        minversion=version, maxversion=version,
                                        mask=mask, boostecl=False)
            assert qr.get_mask() == mask and qr.get_error_correction_level() is ECC_STUFEN[ecc_index]

            datei = f"qr_{i:05d}.png"
            Image.fromarray(qr_als_bild(qr, rng, args.stoerung, args.bildgroesse, args.anpassung)).save(
                os.path.join(bilder_ordner, datei))
            w.writerow([datei, text, version, ecc_index, ECC_NAMEN[ecc_index], mask])

    print(f"{args.anzahl} Bilder gespeichert in {args.ziel}")


if __name__ == "__main__":
    main()
