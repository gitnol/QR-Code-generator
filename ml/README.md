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
```

| Datei | Inhalt |
|---|---|
| `qr_werkzeuge.py` | QR erzeugen (über `../python/qrcodegen.py`), Zickzack, Maske, Codewörter, Schäden, Reed-Solomon. Kein ML. |
| `schritt1_bild_zu_daten.py` | Das Netz und sein Training: Bild → 136 Bits |
| `vergleich.py` | Bitgenauer Vergleich Netz gegen klassische Fehlerkorrektur, nach Schadensgrad |
| `auswertung.py` | Kennzahlen für Raster-Vorhersagen (wird vom Zusatz genutzt) |
| `zusatz_fec_transformer.py` | Zusatzexperiment: nur die Fehlerkorrektur lernen (Codewörter rein, Codewörter raus) |
| `log_stufe1.txt`, `log_stufe2.txt` | Ausgaben der Trainingsläufe |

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

**Nächste Schritte (Vorschlag):**

1. **Hybrid:** Netz liest nur das Raster (weiche Werte je Modul), danach klassisches Reed-Solomon
   mit Ausfällen. Das verbindet das bessere Ablesen des Netzes mit der optimalen Fehlerkorrektur.
2. Länger trainieren, frische Daten in jedem Schritt statt fester Datensatz, idealerweise auf GPU.
3. Zusatzexperiment `zusatz_fec_transformer.py` laufen lassen: Lernt ein Transformer Reed-Solomon
   ganz ohne Bild?
4. Zufällige Maske statt Maske 0.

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
starke Drehungen (90°, 180°) · sehr kleine Codes (weniger als 4 Pixel pro Modul) · andere Versionen
als 1 · andere Masken als 0 · andere Fehlerkorrekturstufen als L.

---

## 7. Annahmen dieser ersten Version

- Nur **Version 1, Stufe L, Maske 0**, 17 Zufallsbytes im Byte-Modus. Damit kennt das Netz
  Maske und Formatinfo implizit. Der nächste Schritt wäre eine zufällige Maske.
- Bilder sind synthetisch (gerendert und künstlich verschmutzt), keine Handyfotos.
- Der klassische Gegner bekommt die **wahre Geometrie** geschenkt (Orakel). Das ist absichtlich
  großzügig, damit das Netz nicht nur gegen einen schwachen Leser gewinnt.
- „Schadensgrad“ in `vergleich.py` = Anzahl Codewörter, die der Orakel-Leser falsch liest. Das
  misst den Schaden *für diesen Leser*, nicht den physikalischen Informationsverlust.
- Training auf CPU, kleine Netze, kurze Läufe. Größere Netze/mehr Daten bringen vermutlich mehr.
