# QR-Codes klassifizieren mit einem kleinen CNN (Lernprojekt)

Dieser Ordner (`ml/klassifikator/`) ist ein Einstieg ins maschinelle Lernen. Wir lassen ein neuronales Netz lernen, an einem **QR-Code-Bild** zu erkennen,

- welche **Fehlerkorrekturstufe** (L, M, Q oder H) er hat, oder
- welches **Maskenmuster** (0 bis 7) verwendet wurde.

Die QR-Codes erzeugen wir selbst mit `python/qrcodegen.py` aus diesem Repository. Dadurch kennen wir zu jedem Bild die richtige Antwort und müssen nichts von Hand beschriften.

![Beispielbilder](beispiele.png)

*Die ersten acht Bilder des Datensatzes. Labels von links: L/0, L/3, Q/1, Q/5, Q/5, M/7, H/4, H/2.*

## Schnellstart

```bash
pip install -r ml/klassifikator/requirements.txt
python ml/klassifikator/datensatz_erzeugen.py --anzahl 8000     # ca. 15 Sekunden
python ml/klassifikator/cnn_trainieren.py --ziel ecc            # ca. 2 Minuten auf einer CPU
python ml/klassifikator/cnn_trainieren.py --ziel mask
```

Eine Grafikkarte ist nicht nötig.

Mit gemischten QR-Versionen 1 bis 10 (Runde 2, siehe unten):

```bash
python ml/klassifikator/datensatz_erzeugen.py --anzahl 12000 --min-version 1 --max-version 10 --bildgroesse 130 --ziel ml/klassifikator/daten_v1-10
python ml/klassifikator/cnn_trainieren.py --ziel ecc --daten ml/klassifikator/daten_v1-10   # ca. 9 Minuten
```

---

## Die Schritte im Überblick

### 1. Der Datensatz (`datensatz_erzeugen.py`)

Ein **Datensatz** ist eine Sammlung von Beispielen. Jedes Beispiel besteht aus einer **Eingabe** (hier ein Bild) und einem **Label** (die richtige Antwort, z. B. „H“).

Das Skript macht für jedes Bild Folgendes:

1. Es würfelt eine Fehlerkorrekturstufe (0–3) und ein Maskenmuster (0–7).
2. Es erzeugt einen zufälligen Text, der in die gewählte QR-Version passt.
3. Es ruft `QrCode.encode_segments(...)` mit genau diesen Einstellungen auf.
   - `boostecl=False` ist wichtig: Sonst erhöht die Bibliothek die Stufe selbst, wenn noch Platz ist, und unser Label wäre falsch.
   - `mask=...` erzwingt das gewünschte Maskenmuster, statt es automatisch wählen zu lassen.
4. Es malt den QR-Code als Graustufenbild mit 66 × 66 Pixeln und speichert ihn als PNG.
5. Es schreibt Dateiname und Labels in `labels.csv`.

Weil die Labels gleichmäßig zufällig gewürfelt werden, kommt jede Klasse etwa gleich oft vor. Man nennt das einen **ausgewogenen** Datensatz. Das ist wichtig, weil ein Netz sonst einfach immer die häufigste Klasse raten könnte.

Die Bilder bekommen absichtlich leichte **Störungen** (Rauschen, schwankender Kontrast, Verschiebung um bis zu 2 Pixel), damit sie etwas mehr wie ein echter Scan aussehen. Mit `--stoerung keine` bekommt man saubere Bilder, mit `--stoerung stark` deutlich schlechtere.

### 2. Der Split: Training, Validierung, Test

Die 8.000 Bilder werden zufällig in drei Teile geteilt:

| Teil | Anteil | Wofür |
|---|---|---|
| Training | 70 % (5.600) | Daraus lernt das Netz. |
| Validierung | 15 % (1.200) | Damit prüfen wir nach jeder Epoche, wie gut das Netz bei **unbekannten** Bildern ist, und merken uns die beste Version. |
| Test | 15 % (1.200) | Wird erst **ganz am Ende einmal** benutzt. Das ist die ehrliche Abschlussnote. |

Warum drei Teile? Ein Netz kann Trainingsbilder auswendig lernen (**Overfitting**). Dann ist es auf den Trainingsdaten super, auf neuen Bildern aber schlecht. Nur Bilder, die es nie gesehen hat, zeigen, ob es wirklich etwas *verstanden* hat. Den Testteil fassen wir bis zum Schluss nicht an, damit wir uns nicht unbewusst Einstellungen aussuchen, die nur zufällig zum Testteil passen.

### 3. Das Modell: ein kleines CNN

Ein **CNN** (Convolutional Neural Network) ist auf Bilder spezialisiert. Unseres hat zwei Teile:

- **Merkmals-Extraktor:** drei Faltungsschichten (`Conv2d`). Jede schiebt kleine 3 × 3-Filter über das Bild und sucht nach lokalen Mustern wie Kanten, Ecken oder Punktfolgen. Nach jeder Schicht halbiert `MaxPool2d` die Bildgröße (66 → 33 → 16 → 8), sodass spätere Schichten größere Zusammenhänge sehen.
- **Entscheider:** zwei vollständig verbundene Schichten (`LazyLinear` und `Linear`) machen aus den gefundenen Merkmalen am Ende **einen Wert pro Klasse**. Die Klasse mit dem höchsten Wert ist die Vorhersage.

`ReLU` ist eine einfache Aktivierungsfunktion (negative Werte werden zu 0). `BatchNorm` verschiebt und streckt die Zwischenwerte jeder Schicht so, dass sie um 0 herum liegen. Warum das hier lebenswichtig ist, steht in Runde 2. `LazyLinear` stellt beim ersten Bild selbst fest, wie viele Werte hereinkommen, deshalb funktioniert dasselbe Netz für 66- und 130-Pixel-Bilder. `Dropout` schaltet beim Training zufällig 30 % der Neuronen ab, damit sich das Netz nicht auf einzelne Neuronen verlässt. Das hilft gegen Overfitting.

Das Netz hat bei 66-Pixel-Bildern etwa 550.000 lernbare Zahlen (bei 130 Pixeln etwa 2,1 Millionen) (**Parameter** oder **Gewichte**). Am Anfang sind sie zufällig.

### 4. Die Trainingsschleife

Training heißt: Die Gewichte so lange ein kleines Stück verändern, bis die Vorhersagen stimmen. In `cnn_trainieren.py` sieht das so aus:

```python
for xb, yb in train_loader:                    # immer 64 Bilder auf einmal (ein "Batch")
    optimierer.zero_grad()                     # alte Gradienten löschen
    ausgabe = modell(xb)                       # Vorwärts: Vorhersage berechnen
    verlust = verlustfunktion(ausgabe, yb)     # Wie falsch war das?
    verlust.backward()                         # Rückwärts: Gradienten berechnen
    optimierer.step()                          # Gewichte ein Stück anpassen
```

- Der **Verlust** (Loss) ist eine Zahl, die sagt, wie falsch die Vorhersage war. Wir verwenden `CrossEntropyLoss`, den Standard für Klassifikation.
- `backward()` berechnet für jedes Gewicht, in welche Richtung man es drehen muss, damit der Verlust kleiner wird (**Gradient**). Das nennt man **Backpropagation**.
- Der **Optimierer** (`Adam`) macht den eigentlichen Schritt. Die **Lernrate** (0,001) bestimmt, wie groß er ist.
- Ein Durchlauf durch alle Trainingsbilder heißt **Epoche**. Wir trainieren 15 Epochen.

### 5. Die Genauigkeit

**Genauigkeit** (Accuracy) = richtig vorhergesagte Bilder ÷ alle Bilder.

Zum Vergleich gibt das Skript die **Zufallsrate** aus: Wer bei 4 Klassen blind rät, liegt in 25 % der Fälle richtig, bei 8 Klassen in 12,5 %. Alles darüber hat das Netz wirklich gelernt.

Die **Verwechslungsmatrix** zeigt, welche Klassen miteinander verwechselt werden. Die Zeile ist die richtige Klasse, die Spalte die Vorhersage. Perfekt wäre eine Matrix, die nur auf der Diagonalen Zahlen hat.

---

## Ergebnisse der ersten Version

*(Diese Zahlen stammen aus Runde 1, noch ohne BatchNorm. Die aktuellen Zahlen stehen in Runde 2.)*

Gemessen mit 8.000 Bildern, Seed 42, auf einer CPU mit 4 Kernen:

| Ziel | Zufallsrate | Test-Genauigkeit | Dauer |
|---|---|---|---|
| Fehlerkorrekturstufe (L/M/Q/H) | 25 % | **99,8 %** | ca. 1,5 Min. |
| Maskenmuster (0–7) | 12,5 % | **99,2 %** | ca. 1,5 Min. |

Typischer Verlauf bei der Fehlerkorrekturstufe: In Epoche 1 rät das Netz noch (26 %), ab Epoche 3 hat es „den Trick“ gefunden (74 %), ab Epoche 5 liegt es bei 98 %.

### Warum ist das so einfach?

Ein QR-Code verrät seine Fehlerkorrekturstufe und sein Maskenmuster selbst: Direkt neben den drei großen Eck-Quadraten stehen 15 **Formatbits**, und genau darin sind diese beiden Angaben gespeichert (siehe `_draw_format_bits` in `qrcodegen.py`). Das Netz muss also nur lernen, an welchen Stellen es hinschauen muss. Es muss nicht verstehen, wie Fehlerkorrektur funktioniert.

Das ist eine wichtige Lektion fürs maschinelle Lernen: **Ein Netz findet immer den einfachsten Weg zur richtigen Antwort.** Eine hohe Genauigkeit sagt nicht, *wie* es zu der Antwort kommt.

## Runde 2: Größere QR-Versionen (1 bis 10 gemischt)

Jetzt bekommt jedes Bild zufällig eine Version zwischen 1 (21 × 21 Module) und 10 (57 × 57 Module). Die Texte sind so lang, dass sie die jeweilige Version gut füllen. Maske und Stufe werden wie bisher gewürfelt.

![Beispiele mit Versionen 1 bis 10](beispiele_versionen.png)

*Von links: Version 5, 6, 1, 9, 1, 8.*

Problem: Die Bilder sind jetzt unterschiedlich groß, ein Netz will aber immer gleich große Eingaben. Dafür gibt es zwei Wege (`--anpassung`):

- **auffuellen** (Standard): Der Code wird oben links auf eine weiße Fläche mit 130 × 130 Pixeln gelegt. Jedes Modul bleibt 2 Pixel groß, und die Formatbits am linken oberen Eck liegen immer an derselben Stelle.
- **skalieren**: Der ganze Code wird auf 128 × 128 Pixel gestreckt oder gestaucht. Je nach Version ist ein Modul dann 2 bis 4,4 Pixel groß, und die Formatbits wandern.

### Die Fehlersuche (die eigentliche Lektion dieser Runde)

Der erste Versuch ging komplett schief. Egal ob skaliert oder aufgefüllt, mit oder ohne BatchNorm in den Faltungsschichten, mit kleinerer Lernrate oder kleinerem Bildausschnitt: Das Netz blieb nach der ersten Epoche bei 25 % (ECC) bzw. 13 % (Maske) stehen und sagte **für jedes Bild dieselbe Klasse** voraus. Die Logs liegen in `logs/versuch*.txt`.

Ein Blick ins Innere zeigte die Ursache. Ich habe gezählt, wie viele der 128 Neuronen im Entscheider überhaupt noch etwas anderes als 0 ausgeben:

| Trainingsschritt | 0 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|
| aktive Neuronen (von 128) | 62 | 20 | 12 | 2 | 2 |

Das nennt man **sterbende ReLUs** (*dying ReLU*): Wenn die Eingabe eines ReLU-Neurons bei allen Bildern negativ wird, gibt es immer 0 aus. Dann bekommt es auch keinen Gradienten mehr und kann sich nie wieder erholen. Sind fast alle tot, kann das Netz nur noch den Durchschnitt raten. Bei den kleinen Bildern aus Runde 1 ging es knapp gut, bei den großen Bildern kippte es jedes Mal.

Die Lösung war eine einzige Zeile: `BatchNorm1d(128)` direkt vor der ReLU im Entscheider. Sie hält die Werte um 0 herum, sodass immer ein Teil der Neuronen positiv bleibt. Danach waren nach 80 Schritten alle 128 Neuronen aktiv, und das Training lief sofort los.

**Merke:** Wenn die Genauigkeit genau auf der Zufallsrate festklebt und der Verlust bei ln(Klassenzahl) steht (1,386 bei 4 Klassen, 2,079 bei 8), sagt das Netz konstant dasselbe. Dann lohnt ein Blick in die Zwischenschichten statt an der Lernrate zu drehen.

### Ergebnisse Runde 2 (mit BatchNorm im Entscheider)

| Datensatz | Ziel | Zufallsrate | Test-Genauigkeit | Dauer (CPU, 4 Kerne) |
|---|---|---|---|---|
| Version 2, 8.000 Bilder, 66 px | ECC | 25 % | **100,0 %** | 2 Min. |
| Version 2, 8.000 Bilder, 66 px | Maske | 12,5 % | **99,9 %** | 2 Min. |
| Versionen 1–10, 12.000 Bilder, aufgefüllt 130 px | ECC | 25 % | **100,0 %** | 9 Min. |
| Versionen 1–10, 12.000 Bilder, aufgefüllt 130 px | Maske | 12,5 % | **99,6 %** | 9 Min. |
| Versionen 1–10, 12.000 Bilder, skaliert 128 px | ECC | 25 % | **95,9 %** | 11 Min. |

Auffällig: Beim **Skalieren** erreicht das Netz auf den Trainingsbildern 100 %, auf der Validierung aber nur etwa 93 %. Diese Lücke ist **Overfitting**. Weil die Formatbits je nach Version woanders liegen und unterschiedlich groß sind, ist die Aufgabe schwerer und das Netz lernt teilweise einzelne Bilder auswendig, statt die Regel zu finden. Beim **Auffüllen** liegen die Formatbits immer gleich, und das Problem verschwindet. Echte QR-Scanner machen übrigens genau das Gleiche: Sie suchen zuerst die drei Eck-Quadrate und richten den Code daran aus, bevor sie irgendetwas auslesen.

Die Logs aller Läufe liegen in `logs/final_*.txt`.

## Ideen zum Weiterexperimentieren

- **Formatbits verstecken:** Die Bereiche mit den Formatbits im Bild weiß übermalen. Dann muss das Netz die Maske am Muster der Datenmodule erkennen. Das ist viel schwerer.
- **Weniger Daten:** `--anzahl 500` und beobachten, wie Training- und Validierungsgenauigkeit auseinanderlaufen (Overfitting).
- **Stärkere Störungen:** mehr Rauschen, Drehungen, Unschärfe.
- **Skalieren verbessern:** Mehr Daten oder Augmentierung, um die Lücke beim skalierten Datensatz zu schließen.
- **Lernrate verändern:** `--lernrate 0.1` (zu groß, lernt nichts) oder `--lernrate 0.00001` (zu klein, sehr langsam).

## Getroffene Annahmen

Diese Punkte habe ich für die erste Version selbst festgelegt. Sie lassen sich leicht ändern:

1. Standard ist **QR-Version 2** (25 × 25 Module). In Runde 2 Versionen 1 bis 10, aufgefüllt auf 130 × 130 Pixel.
2. Zufällige Texte aus Buchstaben und Ziffern, 1 Zeichen bis zur Kapazität der Version (geschätzt als Nutzdaten-Codewörter minus 3).
3. 2 Pixel pro Modul, 4 Module weißer Rand, bei Version 2 also 66 × 66 Pixel.
4. Leichte Störungen sind standardmäßig an.
5. Split 70 / 15 / 15, 15 Epochen, Batchgröße 64, Lernrate 0,001.
