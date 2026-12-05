# QR-Code → Neuronales Netz → Daten

Lernprojekt: Ein neuronales Netz bekommt nur das **Bild** eines QR-Codes (heil oder beschädigt)
und soll direkt die **Nutzdaten** (17 Bytes) ausgeben. Es lernt alles selbst: wo die Module sind,
die Maske, die Zickzack-Reihenfolge und so viel Fehlerkorrektur, wie es eben schafft.

Die Kernfrage dahinter: **Ist die Reed-Solomon-Fehlerkorrektur optimal, oder schafft ein Netz
Fälle, die die klassische Korrektur nicht schafft?**

---

## 1. Schnellstart

```bash
pip install torch numpy opencv-python-headless reedsolo
cd ml
python qr_werkzeuge.py                                   # Selbsttest, zeigt einen QR-Code im Terminal
python schritt1_bild_zu_daten.py --stufe 2 --schritte 10000 --train 150000   # Training, ca. 30 Min. auf 4 CPU-Kernen
python vergleich.py schritt1_modell_stufe2.pt --stufe 2  # Netz gegen Reed-Solomon
python zusatz_fec_transformer.py                         # Zusatz: lernt ein Transformer Reed-Solomon?
python schritt2_hybrid.py --stufe 2                      # Hybrid: Netz liest Module (ca. 15 Min.)
python vergleich.py schritt1_modell_stufe2.pt --hybrid schritt2_modulleser_stufe2.pt --stufe 2
python schritt1_bild_zu_daten.py --stufe 2 --v2 --frisch --schritte 12000 --train 100000   # besseres End-to-End-Netz
# Runde 3: zufaellige Maske, Version 3-Q mit 2 Bloecken, Chase-Dekoder
python qr_allgemein.py                                   # Selbsttest fuer Versionen 1, 3, 5, 7
python schritt3.py trainiere --version 3 --stufe Q --art hybrid
python schritt3.py trainiere --version 3 --stufe Q --art e2e --schritte 10000
python schritt3.py vergleiche --version 3 --stufe Q
```

| Datei | Inhalt |
|---|---|
| `qr_werkzeuge.py` | QR erzeugen (über `../python/qrcodegen.py`), Zickzack, Maske, Codewörter, Schäden, Reed-Solomon. Kein ML. |
| `schritt1_bild_zu_daten.py` | Das Netz und sein Training: Bild → 136 Bits |
| `vergleich.py` | Bitgenauer Vergleich Netz gegen klassische Fehlerkorrektur, nach Schadensgrad |
| `auswertung.py` | Kennzahlen für Raster-Vorhersagen (wird vom Zusatz genutzt) |
| `zusatz_fec_transformer.py` | Zusatzexperiment: nur die Fehlerkorrektur lernen (Codewörter rein, Codewörter raus) |
| `schritt2_hybrid.py` | Hybrid: Netz liest nur die Module, Reed-Solomon korrigiert |
| `qr_allgemein.py` | Runde 3: beliebige Version/Stufe, Formatbits, Masken 0–7, Blockverschachtelung, Chase-Dekoder |
| `schritt3.py` | Runde 3: Hybrid und End-to-End für beliebige Versionen trainieren und vergleichen (nutzt eine GPU automatisch) |
| `GPU_ANLEITUNG.md`, `gpu_colab.ipynb` | Training auf der Grafikkarte: Google Colab oder eigener Rechner |
| `log_*.txt`, `vergleich_*.txt` | Ausgaben der Trainingsläufe und Vergleiche |

---

## 2. Wie ein QR-Code Daten speichert (Version 1, Stufe L)

Ein QR-Code der Version 1 hat 21 × 21 = 441 Module (Kästchen).

1. **Funktionsmuster (233 Module)** – tragen keine Daten: die drei großen Ecken (Finder),
   die gestrichelten Timing-Linien, die Formatinfo (Fehlerkorrekturstufe + Maskennummer).
2. **Datenbereich (208 Module = 26 Bytes)**, aufgeteilt in
   - **19 Datencodewörter**: 4 Bit Modus („Bytes“) + 8 Bit Länge (17) + 17 × 8 Bit Nutzdaten + Auffüllung
   - **7 Fehlerkorrektur-Codewörter** (Reed-Solomon), aus den 19 Datenbytes berechnet
3. **Zickzack**: Die 208 Bits werden ab **unten rechts** in Doppelspalten nach oben, dann
   nach unten usw. eingetragen. Die senkrechte Timing-Linie (Spalte 6) wird übersprungen.
4. **Maske**: Zum Schluss wird ein Muster per XOR drübergelegt (hier Maske 0: Schachbrett),
   damit keine großen einfarbigen Flächen entstehen. Die Maske ist nur für Scanner da.
5. **Blöcke/Verschachtelung**: Bei Version 1 gibt es nur einen Block. Ab größeren Versionen
   werden mehrere Blöcke byteweise verschachtelt, damit ein Fleck nicht einen Block allein trifft.

`qr_werkzeuge.py` geht den Weg rückwärts: Raster → Maske entfernen → Zickzack lesen → 26 Codewörter
→ Reed-Solomon → 17 Bytes. Der Selbsttest prüft, dass das exakt die Eingabedaten ergibt.

---

## 3. Was ist das neuronale Netz? (für Einsteiger)

Ein neuronales Netz ist eine sehr große Formel mit vielen einstellbaren Zahlen („Gewichten“,
hier ca. 3,8 Millionen). Training heißt:

1. Wir erzeugen einen QR-Code mit **zufälligen** 17 Bytes und kennen daher die richtige Antwort.
2. Wir verschmutzen das Bild künstlich.
3. Das Netz rät 136 Bits. Für jedes Bit gibt es eine Wahrscheinlichkeit „ist eine 1“.
4. Der **Verlust** misst, wie falsch das war. Ein Optimierer (AdamW) dreht alle Gewichte ein
   kleines Stück in die Richtung, die den Verlust verkleinert.
5. Das wiederholen wir einige tausend Mal mit je 64 Beispielen.

Das Netz hat zwei Teile:

- **„Augen“ (Faltungsnetz, CNN):** Kleine 3×3-Filter wandern übers Bild und erkennen Kanten,
  helle/dunkle Flecken und Module. Aus 100 × 100 Pixeln wird eine 25 × 25-Karte (21 Module + Rand).
- **„Kopf“ (voll verbundene Schichten):** Jede Modulposition ist mit jeder anderen verbunden.
  Hier muss das Netz Maske, Zickzack und Fehlerkorrektur lernen.

Weil die Daten zufällig sind, kann das Netz nichts auswendig lernen. Jede Antwort muss es
wirklich aus dem Bild ablesen und notfalls rekonstruieren. Geprüft wird immer auf **neuen**
QR-Codes, die es nie gesehen hat.

---

## 4. Ergebnisse

Erster Lauf auf CPU (4 Kerne, je 16–26 Minuten). Alle Zahlen auf neuen QR-Codes mit neuen Zufallsdaten.
„Richtig“ heißt: **alle 17 Bytes bitgenau korrekt**.

**Unbeschädigte Codes:** Das Netz liest 99,4–99,6 % komplett richtig. Es hat also Maske,
Zickzack und Codewort-Aufbau allein aus Beispielen gelernt.

**Beschädigte Codes** (`vergleich_stufe1.txt`, `vergleich_stufe2.txt`, je 3000 Bilder):

| | K1 Orakel + RS | K2 Orakel + RS mit Ausfällen | Netz |
|---|--:|--:|--:|
| Stufe 1 (ohne Perspektive) | 79,8 % | 85,5 % | 28,7 % |
| Stufe 2 (mit Perspektive, Schatten, JPEG …) | 46,1 % | 51,7 % | 4,5 % |

Aufgeschlüsselt nach Schaden (Stufe 1, Auszug):

| kaputte Codewörter (Orakel-Leser) | K1 | K2 | Netz | nur Netz richtig |
|--:|--:|--:|--:|--:|
| 0–3 | 100 % | 100 % | 15–41 % | 0 |
| 4 | 0 % | 80 % | 14 % | 4 |
| 5 | 0 % | 25 % | 10 % | 5 |
| 6–7 | 0 % | 5 % | 11 % | 13 |
| 8–12 | 0 % | 0 % | 6 % | 11 |

**Was das bedeutet:**

- Insgesamt ist die klassische Kette **deutlich besser**. Das Netz liest zwar die meisten Bits richtig
  (Bitfehler 1,6 % bzw. 4,7 %), aber 136 Bits *alle* richtig zu haben ist schwer. Die klassische Kette
  hat dafür Reed-Solomon als „Sicherheitsnetz“, und sie bekommt die Geometrie geschenkt.
- **Jenseits der RS-Grenze** (ab 4 kaputten Codewörtern) gibt es aber Fälle, in denen **nur das Netz**
  richtig liegt (Stufe 1: 34 von 3000, Stufe 2: 28 von 3000). Das widerspricht der Theorie nicht:
  In diesen Bildern war die Information noch im Bild, nur der Orakel-Leser hat sie falsch abgelesen
  (z. B. bei Schatten oder starker Unschärfe). Das Netz liest dort besser ab, es „zaubert“ keine
  verlorene Information herbei.
- Stufe 2 ist für dieses kleine Netz noch zu schwer (der Verlust sinkt am Ende noch). Mehr Training
  und ein besserer Aufbau würden helfen, siehe nächste Schritte.

### Runde 2: Hybrid, Transformer-Zusatz, besseres End-to-End-Netz

**a) Hybrid: Netz liest, Reed-Solomon korrigiert** (`schritt2_hybrid.py`, `vergleich_stufe2_hybrid.txt`)

Das Netz sagt nur noch für jedes Modul „wie sicher schwarz“. Den Rest macht die klassische Kette,
Reed-Solomon mit Ausfällen eingeschlossen. Das Netz bekommt **keine** Geometrie geschenkt.

| Stufe 2, 3000 Bilder | richtig |
|---|--:|
| K1 Orakel-Leser + RS | 46,1 % |
| K2 Orakel-Leser + RS mit Ausfällen | 51,7 % |
| End-to-End-Netz (Runde 1) | 4,5 % |
| **Hybrid** | **82,9 %** |

Woher kommt der Gewinn? Aufgeteilt (1500 Bilder):

| Hybrid-Kette | richtig |
|---|--:|
| nur Netz-Leser, ohne Fehlerkorrektur | 42 % |
| + Reed-Solomon (harte Bits) | 75 % |
| + Reed-Solomon mit Ausfällen (weiche Werte) | 83 % |

Der Netz-Leser liest also **deutlich besser ab** als der klassische Leser (vor allem bei Schatten
und Perspektive). Trotzdem verdoppelt Reed-Solomon danach noch die Trefferquote. Netz und
Fehlerkorrektur ergänzen sich, keiner ersetzt den anderen.

**b) Lernt ein Transformer Reed-Solomon allein?** (`zusatz_fec_transformer.py`, `log_zusatz.txt`)

Eingabe: die 26 gelesenen Codewörter (mit Fehlern), Ausgabe: die 26 richtigen. 1,2 Mio. Parameter,
6000 Schritte.

| kaputte Codewörter | RS | Transformer | Transformer + RS |
|--:|--:|--:|--:|
| 0 | 100 % | 99,9 % | 100 % |
| 1 | 100 % | 5,4 % | 100 % |
| 2–3 | 100 % | 0–0,7 % | 100 % |
| 4 | 0 % | 0 % | **22 %** |
| 5 | 0 % | 0 % | 4,7 % |

- Die eigentliche Reed-Solomon-Rechnung (Arithmetik in GF(256)) hat der Transformer **nicht** gelernt.
  Er kopiert fast nur. Das deckt sich mit der Forschung: algebraische Codes sind für Netze sehr schwer.
- Aber: Er hat gelernt, dass die ersten 12 Bits **immer gleich** sind (Modus „Bytes“ = `0100` und
  Länge 17). Ist eins dieser Bits kaputt, repariert er es. Dadurch hat RS danach ein kaputtes Byte
  weniger, und Fälle mit 4 kaputten Bytes werden lösbar.
- Das ist kein Trick gegen die Theorie: Feste, bekannte Bits sind zusätzliche Information, die ein
  klassischer Dekoder genauso nutzen könnte. Ein Netz findet solche Regelmäßigkeiten von selbst.

**c) Besseres End-to-End-Netz** (`--v2 --frisch`, `log_stufe2_v2.txt`, `vergleich_stufe2_v2.txt`)

Zwei Änderungen: stärkere „Augen“ (erweiterte Faltungen wie beim Modul-Leser) und alle 500
Schritte werden 5 % der Trainingsbeispiele durch neue ersetzt, damit das Netz weniger auswendig lernt.
12 000 Schritte, ca. 35 Minuten.

| Stufe 2, 3000 Bilder | richtig |
|---|--:|
| End-to-End Runde 1 | 4,5 % |
| **End-to-End Runde 2** | **43,6 %** |
| K2 Orakel-Leser + RS mit Ausfällen | 51,7 % |
| Hybrid | 82,9 % |
| unbeschädigte Codes, End-to-End Runde 2 | 100 % |

- Das End-to-End-Netz ist fast 10-mal besser geworden und liegt jetzt nahe am klassischen Leser,
  **obwohl** dieser die Geometrie geschenkt bekommt.
- Bei 6 und mehr kaputten Codewörtern (Orakel-Leser) schafft es oft noch 18–52 %, wo das klassische
  Verfahren 0–5 % schafft. Auch hier gilt: Das Netz liest besser ab, es überlistet RS nicht.
- Der Hybrid bleibt klar vorn. Für Zuverlässigkeit ist „Netz liest, RS korrigiert“ derzeit der beste Weg.

### Runde 3: zufällige Maske, größere Version, Chase-Dekoder

Neu (`qr_allgemein.py`, `schritt3.py`):

- **Zufällige Maske (0–7):** Der klassische Weg liest jetzt die **Formatinformation** (15 Bits, zweimal
  im Code) und wählt die passende der 32 gültigen Kombinationen aus Stufe und Maske.
- **Beliebige Version und Stufe**, getestet mit **Version 3-Q**: 29 × 29 Module, 32 Nutzbytes,
  **2 Reed-Solomon-Blöcke** mit je 17 Daten- und 18 Prüfbytes, byteweise **verschachtelt**.
  Jeder Block kann bis zu 9 kaputte Bytes reparieren.
- **Chase-Dekoder (Soft-Decision):** Statt nur eine Antwort zu versuchen, erzeugt er viele Kandidaten
  (unsichere Bytes als Ausfall, unsicherste Einzelbits umgedreht) und nimmt den, der am besten zu den
  Grauwerten passt.

Ergebnisse, Stufe-2-Schäden, je 2000 neue Codes mit zufälliger Maske (`vergleich3_v1L.txt`,
`vergleich3_v3Q.txt`), Anteil mit **allen** Nutzbytes korrekt:

| Verfahren | 1-L (17 Bytes) | 3-Q (32 Bytes, 2 Blöcke) |
|---|--:|--:|
| Orakel-Leser + RS | 47,5 % | 60,1 % |
| Orakel-Leser + RS mit Ausfällen | 53,2 % | 65,8 % |
| Orakel-Leser + **Chase** | 58,0 % | 67,9 % |
| Hybrid + RS | 68,1 % | 71,5 % |
| Hybrid + RS mit Ausfällen | 76,3 % | 83,5 % |
| **Hybrid + Chase** | **80,6 %** | **84,1 %** |
| End-to-End | 35,0 % | 0,4 % |

Was man daraus lernt:

- **Die zufällige Maske ist kein Problem.** Der Hybrid liest die Formatbits mit, und auch das
  End-to-End-Netz lernt bei Version 1 alle 8 Masken (35 % statt 44 % mit fester Maske).
- **Weiche Information hilft immer.** Mit Chase steigt der klassische Leser von 47,5 auf 58 %, der
  Hybrid von 68 auf 81 %. Das ist genau der Teil, den die Theorie verspricht: Wer weiß, *wie sicher*
  ein Bit ist, kann mehr korrigieren als die harte Grenze „3 Fehler je 7 Prüfbytes“.
- **Bei Version 3-Q** profitiert der klassische Leser stark von der höheren Stufe Q (mehr Prüfbytes).
  Bis 18 kaputte Codewörter schafft Chase 100 %, danach bricht er ein. Der Hybrid liest besser ab und
  hält über 80 % bis etwa 35 kaputte Codewörter (gemessen am Orakel-Leser).
- **End-to-End skaliert hier nicht.** Bei Version 3-Q muss das Netz 256 Bits auf einmal richtig
  haben, dazu Maske, Zickzack und die Verschachtelung zweier Blöcke lernen. Nach 10 000 Schritten
  liegt es noch bei 5–9 % Bitfehlern, und dann ist fast nie *alles* richtig. Mit GPU und viel längerem
  Training würde das besser, aber der Hybrid zeigt, dass es diesen Umweg gar nicht braucht.

**Nächste Schritte (Vorschlag):**

1. End-to-End auf einer GPU: vorbereitet in `GPU_ANLEITUNG.md` und `gpu_colab.ipynb` (Colab oder eigener Rechner).
2. Größere Versionen (5-Q mit 4 Blöcken, 7-M) mit dem Hybrid, der sich gut übertragen lässt.
3. Ein stärkerer Soft-Decision-Dekoder (Koetter-Vardy) als nächster klassischer Gegner.
4. Text statt Zufallsbytes als getrenntes Experiment: Wie viel bringt Sprach-Vorwissen?

**Warum Zufallsbytes und kein Text?** Text (ASCII) hat Bit 7 fast immer = 0 und eine schiefe
Buchstabenverteilung. Ein Netz würde das als Vorwissen nutzen und Fehler „erraten“, was Reed-Solomon
nicht kann. Der Vergleich wäre dann unfair. Ein Text-Experiment wäre ein getrenntes Zusatzexperiment.

---

## 5. Theorie: Ist Reed-Solomon optimal?

- Reed-Solomon ist ein **MDS-Code** („maximum distance separable“): Mit 7 Prüfbytes
  unterscheiden sich zwei gültige Codes in mindestens 8 Bytes. Mehr geht mit 7 Prüfbytes
  mathematisch nicht. In diesem Sinn ist RS **optimal**.
- Daraus folgt die klassische Grenze: **2 × Fehler + Ausfälle ≤ 7**. Das heißt bis zu 3 unbekannte
  kaputte Bytes, oder bis zu 7 Bytes, von denen man *weiß*, dass sie kaputt sind (Ausfall/Erasure).
- Diese Grenze gilt für einen Leser, der **harte** 0/1-Entscheidungen trifft. Wer zusätzlich
  weiß, *wie sicher* jedes Modul gelesen wurde (Grauwert), kann manchmal mehr: Er markiert die
  unsichersten Bytes als Ausfall. Das macht unser klassischer Gegner K2.
- Ein Netz hat genau diese weiche Information automatisch, denn es sieht ja die Grauwerte. Außerdem
  sieht es das ganze Bild und kann z. B. Unschärfe „zurückrechnen“. Ein Vorteil des Netzes ist also
  **kein Wunder, sondern bessere Nutzung der Information im Bild**.
- Was kein Verfahren kann: Sind mehr als 7 Bytes wirklich zerstört (die Information ist weg),
  ist bei Zufallsdaten keine Rekonstruktion möglich, auch für ein Netz nicht.

---

## 6. Optische Störungen: abgedeckt / nicht abgedeckt

| Störung | Stufe 1 | Stufe 2 |
|---|:-:|:-:|
| Drehung (±6°), Verschiebung, Größe (±5 %) | ✅ | ✅ |
| Gauß-Unschärfe (Fokus) | ✅ | ✅ |
| Rauschen (Sensor) | ✅ | ✅ |
| schwacher Kontrast, zu hell/zu dunkel | ✅ | ✅ |
| Flecken / Verdeckung (0–2 Rechtecke) | ✅ | ✅ |
| Perspektive: gekippt, ungleiche Kanten, schiefe Winkel | – | ✅ |
| Schatten / Lichtverlauf | – | ✅ |
| Bewegungsunschärfe (verwackelt) | – | ✅ |
| JPEG-Artefakte | – | ✅ |

**Noch nicht abgedeckt:**
gewölbte Flächen (Flasche, Dose) · Linsenverzerrung (Weitwinkel) · Spiegelungen/Glanz ·
invertierte Codes (hell auf dunkel) · gespiegelte Codes · Farbe/farbige Codes · Moiré beim Abfilmen
von Bildschirmen · Druckfehler (Module zu dick/dünn, Tintenverlauf) · fehlende oder zu kleine
Ruhezone · Logo in der Mitte · mehrere Codes in einem Bild · Code nur teilweise im Bild ·
starke Drehungen (90°, 180°) · sehr kleine Codes (weniger als 4 Pixel pro Modul) · gemischte
Versionen in einem Modell (jedes Modell kennt genau eine Version) · Versionen ab 7 (Versionsinfo) nur
im Selbsttest, nicht trainiert.

Seit Runde 3 abgedeckt: zufällige Masken 0–7, Version 3-Q mit 2 verschachtelten Blöcken.

---

## 7. Annahmen

- Runde 1–2: nur **Version 1, Stufe L, Maske 0**, 17 Zufallsbytes im Byte-Modus.
  Runde 3: zufällige Maske, Version 1-L und 3-Q. Immer Byte-Modus mit voller Länge.
- Bilder sind synthetisch (gerendert und künstlich verschmutzt), keine Handyfotos.
- Der klassische Gegner bekommt die **wahre Geometrie** geschenkt (Orakel). Das ist absichtlich
  großzügig, damit das Netz nicht nur gegen einen schwachen Leser gewinnt.
- „Schadensgrad“ in `vergleich.py` = Anzahl Codewörter, die der Orakel-Leser falsch liest. Das
  misst den Schaden *für diesen Leser*, nicht den physikalischen Informationsverlust.
- Training auf CPU, kleine Netze, kurze Läufe. Größere Netze/mehr Daten bringen vermutlich mehr.
