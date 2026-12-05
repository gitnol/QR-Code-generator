# Lernpfad: QR-Code → Neuronales Netz → Daten

Dieser Ordner enthält alles, was im ersten Durchlauf gebaut wurde. Die Reihenfolge unten
führt dich vom Verstehen über das Ausprobieren bis zur Kernfrage. Rechne mit 2–3 Stunden,
davon etwa 1 Stunde Wartezeit für das Training.

```
qr-fec-netz/
├── LERNPFAD.md                  ← du bist hier
├── python/qrcodegen.py          ← der QR-Generator aus dem Repo (unverändert)
└── ml/
    ├── README.md                ← Erklärung, Theorie, Ergebnisse, Liste abgedeckt/nicht abgedeckt
    ├── beispiele_schaeden.png   ← so sehen die Trainingsbilder aus (oben Stufe 1, unten Stufe 2)
    ├── qr_werkzeuge.py          ← alles OHNE KI: erzeugen, lesen, beschädigen, Reed-Solomon
    ├── schritt1_bild_zu_daten.py← das neuronale Netz + Training
    ├── vergleich.py             ← Netz gegen klassische Fehlerkorrektur
    ├── auswertung.py            ← Hilfsfunktionen für Kennzahlen
    ├── schritt2_hybrid.py       ← Hybrid: Netz liest Module, Reed-Solomon korrigiert
    ├── qr_allgemein.py          ← Runde 3: jede Version, Masken 0–7, Blöcke, Chase-Dekoder
    ├── schritt3.py              ← Runde 3: Training und Vergleich für jede Version
    ├── zusatz_fec_transformer.py← Zusatz: lernt ein Transformer Reed-Solomon?
    └── log_*.txt, vergleich_*.txt ← Ausgaben meiner Läufe zum Nachlesen
```

---

## Schritt 0 – Vorbereitung (10 Min.)

Python 3.10 oder neuer. In einem Terminal im Ordner `qr-fec-netz/ml`:

```bash
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1     Linux/macOS:  source .venv/bin/activate
pip install torch numpy opencv-python-headless reedsolo
```

## Schritt 1 – Das Ziel verstehen (15 Min.)

**Lesen:** `ml/README.md`, Abschnitte 2 und 3 (wie ein QR-Code Daten speichert, was ein Netz ist).
**Ansehen:** `ml/beispiele_schaeden.png`

Frage an dich: Welche Teile eines QR-Codes tragen Daten, welche nicht?

## Schritt 2 – QR-Codes ohne KI verstehen (30 Min.)

**Lesen:** `ml/qr_werkzeuge.py` von oben nach unten. Achte auf:

| Funktion | Was sie tut |
|---|---|
| `erzeuge_qr` | 17 Bytes → 21×21-Raster aus 0 und 1 |
| `_funktionsmuster` | welche 233 Module keine Daten tragen |
| `_zickzack` | in welcher Reihenfolge die 208 Datenbits liegen (ab unten rechts) |
| `raster_zu_bits` | Maske entfernen und Bits in Zickzack-Reihenfolge lesen |
| `rs_korrigiere` | klassische Reed-Solomon-Korrektur |
| `beschaedige_bild` | künstliche Schäden: Drehung, Perspektive, Rauschen … |
| `orakel_lesen` | der klassische „Gegner“ mit perfekt bekannter Geometrie |

**Ausführen:**

```bash
python qr_werkzeuge.py
```

**Was passiert:** Ein QR-Code wird erzeugt und im Terminal gezeichnet. Danach wird er rückwärts
gelesen und es wird geprüft, ob exakt die Eingabedaten herauskommen. Zum Schluss werden 3 Bytes
absichtlich kaputt gemacht und Reed-Solomon repariert sie. „Selbsttest ok“ heißt: alles stimmt.

**Selbst probieren:** Ändere im Selbsttest `kaputt[[0, 5, 20]]` auf 4 Positionen,
z. B. `kaputt[[0, 5, 20, 22]]`. Jetzt meldet das Skript, dass Reed-Solomon nicht mehr reparieren kann. Das ist die Grenze von 3 Fehlern.

## Schritt 3 – Das neuronale Netz (20 Min. lesen, 15–30 Min. Training)

**Lesen:** `ml/schritt1_bild_zu_daten.py`. Die wichtigsten Stellen:

- `erzeuge_daten`: baut Trainingsbeispiele (Bild + richtige Antwort). 20 % bleiben unbeschädigt.
- `class BildZuDaten`: das Netz. „Augen“ (Faltungsschichten) + „Kopf“ (voll verbundene Schichten).
- Die Schleife `for s in range(...)` in `main`: das eigentliche Lernen. Pro Schritt
  64 Bilder rein → Antwort → Verlust berechnen → `loss.backward()` (Fehler zurückrechnen) →
  `opt.step()` (Gewichte nachstellen).

**Ausführen**, erst ein Mini-Lauf (1 Minute), um zu sehen, dass alles läuft:

```bash
python schritt1_bild_zu_daten.py --stufe 1 --schritte 300 --train 5000 --test 500
```

Dann der echte Lauf (ca. 15 Min. auf 4 CPU-Kernen, mit Grafikkarte viel schneller):

```bash
python schritt1_bild_zu_daten.py --stufe 1 --schritte 6000 --train 60000
```

**Was passiert:** Alle 250 Schritte steht der **Verlust** da. Er sollte von ca. 0,69 (reines Raten)
fallen. Am Ende kommt eine Tabelle: wie oft alle 17 Bytes richtig sind, klassisch gegen Netz.
Das Modell wird als `schritt1_modell_stufe1.pt` gespeichert.

**Vergleich mit meinem Lauf:** `ml/log_stufe1.txt`

## Schritt 4 – Die Kernfrage: Netz gegen Reed-Solomon (15 Min.)

**Lesen:** Kopfkommentar von `ml/vergleich.py` und README Abschnitt 5 (Theorie).

**Ausführen:**

```bash
python vergleich.py schritt1_modell_stufe1.pt --stufe 1
```

**Was passiert:** 3000 neue beschädigte Bilder gehen durch drei Verfahren. Die Tabelle zeigt pro
„Anzahl kaputter Codewörter“, wer richtig liegt. Spannend sind die Zeilen ab 4 und die Spalte
**„nur Netz“**: Dort hat das Netz Fälle gelöst, an denen Reed-Solomon gescheitert ist.

**Vergleich mit meinem Lauf:** `ml/vergleich_stufe1.txt`

## Schritt 5 – Schwerer machen (optional, ca. 30 Min. Training)

```bash
python schritt1_bild_zu_daten.py --stufe 2 --schritte 10000 --train 150000
python vergleich.py schritt1_modell_stufe2.pt --stufe 2
```

Stufe 2 bringt Perspektive, Schatten, Verwackeln und JPEG dazu. Das kleine Netz tut sich hier
noch schwer (siehe `ml/vergleich_stufe2.txt`).

## Schritt 6 – Selbst experimentieren

Ideen, jeweils nur eine Sache ändern und wieder vergleichen:

- In `schritt1_bild_zu_daten.py`: `--schritte` verdoppeln. Wird das Netz besser?
- Im Netz `nn.Linear(..., 1024)` auf 2048 erhöhen (mehr „Hirn“).
- In `qr_werkzeuge.py` → `beschaedige_bild`: eine Störung abschalten und schauen, welche das Netz am meisten stört.
- `python zusatz_fec_transformer.py`: Kann ein Transformer allein die Fehlerkorrektur lernen?

## Schritt 7 – Hybrid: Netz liest, Reed-Solomon korrigiert (ca. 20 Min.)

**Lesen:** `ml/schritt2_hybrid.py`. Der Modul-Leser hat nur 130 000 Parameter und gibt
21 × 21 Werte aus statt 136 Bits. Die Funktion `hybrid_dekodieren` übergibt dann an Reed-Solomon.

```bash
python schritt2_hybrid.py --stufe 2
python vergleich.py schritt1_modell_stufe2.pt --hybrid schritt2_modulleser_stufe2.pt --stufe 2
```

**Was passiert:** Die neue Spalte „Hybrid“ ist in fast allen Zeilen weit vorn, auch jenseits von
3 kaputten Codewörtern. Die Erklärung steht im README unter „Runde 2“: Das Netz liest besser ab,
Reed-Solomon korrigiert optimal.

**Merksatz:** Ein Netz muss nicht alles lernen. Wo es eine beweisbar optimale Formel gibt, nimmt
man die Formel und lässt das Netz den Teil machen, für den es keine Formel gibt (Ablesen aus
unsauberen Bildern).

## Schritt 8 – Zufällige Maske, größere Version, Chase (Runde 3)

**Lesen:** `ml/qr_allgemein.py`. Achte auf `QrTyp` (rechnet Größe, Blöcke und Verschachtelung aus),
`lies_format` (findet Stufe und Maske), `entschachteln` und `rs_block` mit dem Chase-Verfahren.

```bash
python qr_allgemein.py
```

**Was passiert:** Für die Versionen 1-L, 3-Q, 5-Q und 7-M wird angezeigt, wie viele Blöcke es gibt.
Dann werden je 20 Codes mit zufälliger Maske erzeugt, kaputt gemacht und wieder gelesen.

Training und Vergleich für Version 3-Q (zusammen ca. 1,5 Stunden auf 4 CPU-Kernen):

```bash
python schritt3.py trainiere --version 3 --stufe Q --art hybrid
python schritt3.py trainiere --version 3 --stufe Q --art e2e --schritte 10000
python schritt3.py vergleiche --version 3 --stufe Q
```

**Vergleich mit meinem Lauf:** `ml/vergleich3_v3Q.txt`. Achte auf die Spalten „K chase“ und „H chase“.

## Begriffe zum Nachschlagen

| Begriff | kurz erklärt |
|---|---|
| Modul | ein Kästchen im QR-Code |
| Codewort | 8 Bits = 1 Byte im QR-Code |
| Reed-Solomon (RS) | Fehlerkorrektur: 7 Prüfbytes reparieren bis 3 unbekannte kaputte Bytes |
| Ausfall / Erasure | ein Byte, von dem man weiß, dass es kaputt ist; kostet nur halb so viel Korrekturkraft |
| Verlust (Loss) | Zahl, wie falsch das Netz liegt; Training macht sie kleiner |
| Gewichte | die einstellbaren Zahlen im Netz |
| Faltung (Conv) | kleiner Filter, der übers Bild wandert und Muster erkennt |
| Epoche / Schritt | ein Schritt = ein Stapel Beispiele (hier 64) |
| Überanpassung | Netz ist auf Trainingsdaten gut, auf neuen schlechter |
| Hybrid | Netz für das Ablesen, klassische Formel für die Fehlerkorrektur |
| Formatinformation | 15 Bits nahe den Ecken: verraten Fehlerkorrekturstufe und Maske |
| Block / Verschachtelung | große Codes teilen die Bytes auf mehrere RS-Blöcke auf und mischen sie, damit ein Fleck nicht einen Block allein trifft |
| Soft-Decision / Chase | Fehlerkorrektur, die auch weiß, wie sicher jedes Bit gelesen wurde |
| Erweiterte Faltung (dilation) | Filter mit Lücken: sieht einen größeren Bildausschnitt bei gleich vielen Gewichten |
