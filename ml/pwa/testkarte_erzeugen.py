"""
Erzeugt die Testkarte zum Ausdrucken (app/testkarte.html) und die Liste der richtigen
Inhalte (app/js/wahrheit.js), gegen die die App jede Lesung prueft.

Je Typ (1-L und 3-Q) sechs Codes mit eigenem Zufallsinhalt:
  heil, grauer Fleck, schwarzer Strich, weisser Aufkleber, verblasst, grosser grauer Fleck.
Die Schaeden liegen nie auf den drei grossen Eckquadraten, damit zxing die Ecken findet.

Inhalt: zufaellige druckbare ASCII-Zeichen (! bis ~). Fuer das Hybrid-Netz ist das egal
(es liest nur Module, kennt keinen Text), aber so kann der BarcodeDetector des Handys
seinen Text ohne Umwege mit der Wahrheit verglichen werden.

Aufruf: python pwa/testkarte_erzeugen.py
"""
import json
import os
import sys

import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HIER, ".."))
from qr_allgemein import QrTyp  # noqa: E402

MODUL_MM = 1.5        # Kantenlaenge eines Moduls im Druck (3 Spalten passen so auf A4)
RUHE = 4              # Ruhezone in Modulen (QR-Norm)

# Schaeden in Modul-Koordinaten des Codes (x, y), relativ zur Groesse n
SCHAEDEN = [
    ("heil", "unbeschädigt", None),
    ("fleck", "grauer Fleck", ("kreis", 0.62, 0.62, 0.08, "#808080")),
    ("strich", "schwarzer Strich", ("linie", (0.35, 0.95), (0.98, 0.45), 0.9, "#000")),
    ("aufkleber", "weißer Aufkleber", ("rechteck", 0.60, 0.42, 0.22, 0.16, "#fff")),
    ("blass", "verblasst (wenig Kontrast)", ("blass",)),
    ("fleck_gross", "großer grauer Fleck", ("kreis", 0.66, 0.66, 0.17, "#808080")),
]


def betroffene_module(n, schaden):
    """Welche Module beruehrt der Schaden? (fuer die Angabe 'bis zu x Codewoerter')"""
    yy, xx = np.mgrid[0:n, 0:n] + 0.5
    art = schaden[0]
    if art == "kreis":
        _, cx, cy, r, _ = schaden
        return (xx - cx * n) ** 2 + (yy - cy * n) ** 2 <= (r * n + 0.7) ** 2
    if art == "linie":
        _, (x0, y0), (x1, y1), dicke, _ = schaden
        p0, p1 = np.array([x0, y0]) * n, np.array([x1, y1]) * n
        d = p1 - p0
        t = np.clip(((xx - p0[0]) * d[0] + (yy - p0[1]) * d[1]) / (d @ d), 0, 1)
        ab = np.hypot(xx - (p0[0] + t * d[0]), yy - (p0[1] + t * d[1]))
        return ab <= dicke / 2 + 0.7
    if art == "rechteck":
        _, x, y, b, h, _ = schaden
        return (xx > x * n - .5) & (xx < (x + b) * n + .5) & (yy > y * n - .5) & (yy < (y + h) * n + .5)
    return np.zeros((n, n), bool)


def svg(raster, schaden):
    n = raster.shape[0]
    g = n + 2 * RUHE
    blass = schaden is not None and schaden[0] == "blass"
    schwarz = "#8a8a8a" if blass else "#000"
    weiss = "#cfcfcf" if blass else "#fff"
    teile = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {g} {g}" '
             f'width="{g * MODUL_MM}mm" height="{g * MODUL_MM}mm" shape-rendering="crispEdges">',
             f'<rect width="{g}" height="{g}" fill="#fff"/>']
    if blass:
        teile.append(f'<rect x="{RUHE}" y="{RUHE}" width="{n}" height="{n}" fill="{weiss}"/>')
    pfad = "".join(f"M{x + RUHE} {y + RUHE}h1v1h-1z" for y in range(n) for x in range(n) if raster[y, x])
    teile.append(f'<path d="{pfad}" fill="{schwarz}"/>')
    if schaden and schaden[0] == "kreis":
        _, cx, cy, r, farbe = schaden
        teile.append(f'<circle cx="{RUHE + cx * n:.2f}" cy="{RUHE + cy * n:.2f}" r="{r * n:.2f}" fill="{farbe}" shape-rendering="auto"/>')
    if schaden and schaden[0] == "linie":
        _, (x0, y0), (x1, y1), dicke, farbe = schaden
        teile.append(f'<line x1="{RUHE + x0 * n:.2f}" y1="{RUHE + y0 * n:.2f}" x2="{RUHE + x1 * n:.2f}" '
                     f'y2="{RUHE + y1 * n:.2f}" stroke="{farbe}" stroke-width="{dicke}" stroke-linecap="round" shape-rendering="auto"/>')
    if schaden and schaden[0] == "rechteck":
        _, x, y, b, h, farbe = schaden
        teile.append(f'<rect x="{RUHE + x * n:.2f}" y="{RUHE + y * n:.2f}" width="{b * n:.2f}" '
                     f'height="{h * n:.2f}" fill="{farbe}" stroke="#ddd" stroke-width="0.1"/>')
    teile.append("</svg>")
    return "".join(teile)


def main():
    rng = np.random.default_rng(20261205)
    karten, wahrheit = [], []
    for version, stufe in ((1, "L"), (3, "Q")):
        typ = QrTyp(version, stufe)
        n = typ.groesse
        # welches Modul gehoert zu welchem Codewort (Gesamtstrom)?
        cw_von = -np.ones((n, n), int)
        cw_von[typ.zz_y, typ.zz_x] = np.arange(len(typ.zz_y)) // 8
        for nr, (kurz, titel, schaden) in enumerate(SCHAEDEN, 1):
            text = bytes(rng.integers(0x21, 0x7F, typ.nutzbytes, dtype=np.uint8)).decode("ascii")
            maske = int(rng.integers(0, 8))
            raster = typ.erzeuge(text.encode("ascii"), maske)
            code_id = f"{version}{stufe}-{nr:02d}"
            betroffen = betroffene_module(n, schaden) if schaden else np.zeros((n, n), bool)
            cws = sorted({int(c) for c in cw_von[betroffen] if c >= 0})
            bloecke = typ.verschachtelung
            je_block = [sum(1 for c in cws if bloecke[c][0] == b) for b in range(typ.n_bloecke)]
            wahrheit.append({"id": code_id, "typ": f"{version}-{stufe}", "titel": titel, "text": text,
                             "maske": maske, "codewoerter_beruehrt": je_block})
            grenze = typ.ecc_je_block // 2
            if schaden and schaden[0] != "blass":
                info = (f"berührt bis zu {' + '.join(map(str, je_block))} Codewörter "
                        f"(RS schafft {grenze} je Block)")
            else:
                info = f"RS schafft {grenze} kaputte Codewörter je Block"
            karten.append(f'<figure><div class="code">{svg(raster, schaden)}</div>'
                          f'<figcaption><b>{code_id}</b> · {titel}<br><small>{info}</small></figcaption></figure>')

    html = f"""<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>QR-Netz-Test – Testkarte</title>
<style>
body{{font-family:system-ui,sans-serif;margin:12mm;color:#111;background:#fff}}
h1{{font-size:16pt;margin:0 0 2mm}} p{{font-size:9.5pt;max-width:170mm;line-height:1.4;margin:0 0 4mm}}
.raster{{display:grid;grid-template-columns:repeat(3,auto);gap:6mm 8mm;justify-content:start}}
figure{{margin:0;break-inside:avoid}} figcaption{{font-size:8.5pt;margin-top:1mm;max-width:75mm}}
small{{color:#555}} .code svg{{display:block}}
@media print{{body{{margin:8mm}} .nicht-drucken{{display:none}}}}
</style></head><body>
<h1>QR-Netz-Test – Testkarte</h1>
<p>Je sechs Codes der Typen 1-L und 3-Q mit zufälligem Inhalt. Beim Drucken auf <b>100 %</b> (nicht „an Seite anpassen“)
stellen, damit ein Modul {MODUL_MM:g} mm groß ist. Die Schäden sind absichtlich: Sie liegen nie auf den drei großen
Eckquadraten, damit der Code noch gefunden wird. „Berührt bis zu“ zählt jedes Codewort, das der Schaden auch nur streift;
wie viele davon wirklich falsch gelesen werden, hängt von Licht und Kamera ab.</p>
<p class="nicht-drucken"><a href="./">zurück zur App</a></p>
<div class="raster">{''.join(karten)}</div>
</body></html>
"""
    with open(os.path.join(HIER, "app", "testkarte.html"), "w", encoding="utf-8") as f:
        f.write(html)
    with open(os.path.join(HIER, "app", "js", "wahrheit.js"), "w", encoding="utf-8") as f:
        f.write("/* Erzeugt von testkarte_erzeugen.py - nicht von Hand aendern. */\n")
        f.write("export const WAHRHEIT = " + json.dumps(wahrheit, ensure_ascii=False, indent=1) + ";\n")
    print(f"{len(wahrheit)} Codes geschrieben")


if __name__ == "__main__":
    main()
