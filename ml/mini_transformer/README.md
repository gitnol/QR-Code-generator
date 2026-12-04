# Mini-Transformer: QR-Version und Kodiermodus vorhersagen

Ein Lernprojekt als Einstieg in LLMs. Wir bauen ein winziges Sprachmodell nach dem
gleichen Bauplan wie GPT und Co. (einen **Transformer**) und trainieren es auf eine
überschaubare Aufgabe:

> Gegeben ein Text: Welchen **Kodiermodus** (NUMERIC, ALPHANUMERIC, BYTE) und welche
> **QR-Version** (Größe 1 bis 10) wählt die Bibliothek `python/qrcodegen.py`?

Die richtige Antwort kennt die Bibliothek. Das Modell bekommt nur Beispiele zu sehen
und muss die Regeln selbst herausfinden. Genau so lernen auch große Sprachmodelle:
aus Beispielen, nicht aus Regeln.

## Schnellstart

```
pip install torch
cd ml/mini_transformer
python daten.py              # zeigt ein paar Beispiele mit Labels
python trainieren.py --schnell   # Probelauf, ca. 20 Sekunden
python trainieren.py             # voller Lauf, ca. 10 Minuten auf 4 CPU-Kernen
```

| Datei | Inhalt |
|---|---|
| `daten.py` | erzeugt Zufallstexte und holt die Labels aus `qrcodegen.py` |
| `modell.py` | Tokenizer, Self-Attention, Transformer-Block, Gesamtmodell |
| `trainieren.py` | Trainingsschleife, Auswertung, Beispielvorhersagen |

---

## 1. Die Aufgabe und warum sie gut zum Lernen passt

Ein QR-Code speichert Text auf drei sparsame Arten:

* **NUMERIC**: nur Ziffern `0-9`, etwa 3,3 Bit pro Zeichen
* **ALPHANUMERIC**: Ziffern, Großbuchstaben, Leerzeichen und `$%*+-./:`, 5,5 Bit pro Zeichen
* **BYTE**: alles andere, als UTF-8. Ein `a` braucht 8 Bit, ein `ä` 16 Bit, ein `€` 24 Bit

Danach sucht die Bibliothek die kleinste **Version** (Version 1 = 21×21 Kästchen,
jede weitere Version +4), in die die Bits passen.

Das Modell muss also zwei Dinge lernen:

1. **Modus**: Gibt es irgendwo im Text ein einziges „verbotenes“ Zeichen?
   Ein kleines `a` in hundert Ziffern macht aus NUMERIC sofort BYTE.
   Das Modell muss also *den ganzen Text* überblicken.
2. **Version**: Wie viele Bits ergibt das? Dazu muss es *zählen* und das Ergebnis
   mit dem Modus kombinieren.

Beides sind genau die Fähigkeiten, die Attention gut kann (überall hinschauen) bzw.
erst lernen muss (zählen).

## 2. Tokenisierung: aus Text werden Zahlen

Ein neuronales Netz rechnet nur mit Zahlen. Der **Tokenizer** übersetzt Text in eine
Liste von Nummern, die **Token-IDs**.

Wir nehmen die einfachste Variante: **ein Zeichen = ein Token** (zeichenbasiert).

```
Text:      "Hi!"
Tokens:    <CLS>  H    i    !   <PAD> <PAD> ...
IDs:         2   46   21   65     0     0   ...
```

Drei Sonder-Tokens:

* `<CLS>` steht immer vorne. Sein Platz sammelt im Lauf des Modells die
  „Zusammenfassung“ des ganzen Textes. Aus ihm lesen wir am Ende die Antwort ab.
* `<PAD>` füllt kurze Texte auf, damit alle gleich lang sind (121 Positionen).
  Das Modell wird angewiesen, `<PAD>` zu ignorieren.
* `<UNK>` steht für Zeichen, die der Tokenizer nicht kennt.

**Vergleich zu echten LLMs:** GPT & Co. nutzen *Subwort-Tokenizer* (z. B. BPE).
Häufige Wortteile wie „ung“ oder „ der“ bekommen eine eigene Nummer. Das macht
Texte kürzer, ist aber schwerer zu durchschauen. Für unsere Aufgabe ist
zeichenbasiert ideal, weil der Modus von *einzelnen Zeichen* abhängt.

## 3. Embeddings: aus Nummern werden Bedeutungen

Die ID 46 sagt noch nichts. Ein **Embedding** ist eine Tabelle, in der jede ID
einen Vektor aus 64 Zahlen bekommt:

```
ID 46 ("H")  ->  [ 0.12, -0.80, 0.33, ... ]   (64 Zahlen)
```

Am Anfang sind diese Zahlen zufällig. Beim Training werden sie so verschoben, dass
ähnliche Zeichen ähnliche Vektoren bekommen. Nach dem Training liegen z. B. alle
Ziffern nah beieinander, alle Großbuchstaben in einer anderen Ecke und die
Umlaute wieder woanders. Niemand hat das programmiert, es ergibt sich aus der Aufgabe.

Dazu kommt ein **Positions-Embedding**: Position 0, 1, 2, ... bekommt ebenfalls einen
gelernten Vektor. Beide werden addiert. So weiß das Modell *was* an einer Stelle
steht und *wo*. Ohne Position wäre „AB“ dasselbe wie „BA“.

In `modell.py`:

```python
x = self.token_embedding(ids) + self.positions_embedding(positionen)
```

## 4. Attention: jedes Token schaut sich die anderen an

Das ist das Herz des Transformers. Für jedes Token werden aus seinem Vektor drei
neue Vektoren berechnet:

* **Query** (Frage): „Wonach suche ich?“
* **Key** (Schlüssel): „Was biete ich an?“
* **Value** (Wert): „Was gebe ich weiter, wenn man mich auswählt?“

Dann passiert in vier Schritten (siehe `MultiHeadSelfAttention` in `modell.py`):

1. **Passt das?** Jede Query wird mit jedem Key verglichen (Skalarprodukt).
   Hohe Zahl = gute Übereinstimmung.
2. **Maske:** Auf `<PAD>` darf niemand schauen, die Punkte werden auf −∞ gesetzt.
3. **Softmax:** Die Punkte werden zu Gewichten zwischen 0 und 1, die sich zu 1
   addieren. Das ist die „Aufmerksamkeit“.
4. **Mischen:** Jedes Token bekommt den gewichteten Mittelwert der Values.

Anschaulich für unsere Aufgabe: Das `<CLS>`-Token kann eine Query lernen, die
„Suche Kleinbuchstaben oder Sonderzeichen!“ bedeutet. Steht irgendwo ein `a`,
bekommt es viel Gewicht, und die Information „BYTE“ landet bei `<CLS>`.

**Mehrere Köpfe (Multi-Head):** Wir rechnen das viermal parallel mit kleineren
Vektoren. Ein Kopf kann so nach Kleinbuchstaben suchen, ein anderer nach dem
Textende (für die Länge), ein dritter nach Umlauten.

**Ein Transformer-Block** = Attention + ein kleines normales Netz (Feed-Forward),
jeweils mit **Residual-Verbindung** (`x = x + ...`, das Alte bleibt erhalten,
Neues kommt dazu) und **LayerNorm** (hält die Zahlen in einem vernünftigen Bereich).
Wir stapeln drei solche Blöcke.

## 5. Ausgabe und Training

Am Ende nehmen wir nur den Vektor an Position 0 (`<CLS>`) und schicken ihn in zwei
kleine lineare Schichten („Köpfe“):

* Modus-Kopf: 3 Zahlen, eine pro Modus
* Versions-Kopf: 10 Zahlen, eine pro Version

Die größte Zahl ist die Vorhersage. Beim Training misst die **Cross-Entropy**, wie
falsch die Vorhersage war. Die beiden Fehler werden addiert, und der Optimierer
(**AdamW**) dreht alle 165.000 Parameter ein kleines Stück in die Richtung, die den
Fehler verringert. Das wiederholt sich für tausende kleine Stapel (Batches) von je
64 Beispielen.

Getestet wird mit Texten, die das Modell **nie gesehen** hat (anderer Zufalls-Seed).
Nur so sieht man, ob es die Regel gelernt oder nur auswendig gelernt hat.

## 6. Ergebnis der ersten Version

Voller Lauf: 40.000 Trainingstexte, 4.000 ungesehene Testtexte, 165.645 Parameter,
CPU mit 4 Kernen, ohne Grafikkarte.

| Epoche | Modus richtig | Version richtig | Version höchstens 1 daneben | Zeit |
|---|---|---|---|---|
| 1 | 74,9 % | 60,3 % | 94,2 % | 1 Min. |
| 3 | 99,2 % | 88,0 % | 99,7 % | 3 Min. |
| 10 | 99,9 % | 97,5 % | 100 % | 9 Min. |
| 30 | 99,9 % | 98,6 % | 100 % | 28 Min. |

Was man daraus lernt:

* **Den Modus lernt das Modell schnell und fast perfekt.** „Gibt es irgendwo ein
  verbotenes Zeichen?“ ist genau die Art Frage, für die Attention gemacht ist.
* **Die Version ist schwerer.** Dafür muss das Modell zählen, und bei BYTE auch noch
  wissen, dass ein `ä` zwei Bytes und ein `€` drei Bytes kostet. Fehler passieren fast
  nur direkt an einer Kapazitätsgrenze, deshalb ist „höchstens 1 daneben“ bei 100 %.
* **Überanpassung (Overfitting):** Ab etwa Epoche 20 ist der Trainingsfehler fast 0,
  der Testwert steigt aber kaum noch. Das Modell lernt dann eher Einzelfälle
  auswendig. Deshalb ist der Standard jetzt 10 Epochen (`--epochen 30` für mehr).
  Die Tabelle stammt aus einem 30-Epochen-Lauf. Weil die Lernrate über die Laufzeit
  geplant wird, sieht ein reiner 10-Epochen-Lauf leicht anders aus (nicht nachgemessen).

Beispiele nach 30 Epochen (links Vorhersage, rechts Wahrheit laut `qrcodegen.py`):

```
NUMERIC      V1 | NUMERIC      V1   '12345'
ALPHANUMERIC V1 | ALPHANUMERIC V1   'HALLO WELT'
BYTE         V1 | BYTE         V1   'Hallo Welt'
BYTE         V3 | BYTE         V3   'https://www.example.com/?id=42'
BYTE         V1 | BYTE         V2   'Größe: 10 €'        <- knapp daneben (15 Bytes, V1 fasst 14)
NUMERIC      V3 | NUMERIC      V3   '000...0' (100 Nullen)
ALPHANUMERIC V5 | ALPHANUMERIC V5   'AAA...A' (100 mal A)
BYTE         V8 | BYTE         V8   'äää...ä' (70 mal ä = 140 Bytes)
```

## 7. Getroffene Annahmen (bitte prüfen)

* **Fehlerkorrekturstufe fest auf M.** Die Version hängt auch von der Stufe ab.
  Erweiterung: die Stufe als zusätzliches Token vorne mitgeben.
* **Höchstens 120 Zeichen**, dadurch kommen nur Versionen 1 bis 8 vor (der Kopf
  hat Platz für 10). Längere Texte bräuchten mehr Positionen.
* **Zeichensatz:** druckbares ASCII plus `äöüÄÖÜß€`. Andere Zeichen werden `<UNK>`,
  und dann kann das Modell nicht wissen, wie viele UTF-8-Bytes sie brauchen.
* **Zufallstexte statt echter Daten:** Ziffernfolgen, Großbuchstaben, Wortsalat,
  wahllose Zeichen. Echte Eingaben (URLs, vCards, WLAN-Codes) sehen anders aus.
* **Nur ein Segment:** `qrcodegen.make_segments` wählt einen Modus für den ganzen
  Text, gemischte Segmente kommen nicht vor. Genau das bildet das Modell nach.
* **Kanji- und ECI-Modus** werden von `make_segments` nicht automatisch gewählt und
  sind deshalb nicht dabei.

## 8. Ideen zum Weiterspielen

* `n_bloecke`, `d_model` oder die Anzahl Beispiele ändern und beobachten,
  wie sich die Genauigkeit verändert.
* Attention-Gewichte anschauen: `modell.bloecke[0].attention.letzte_gewichte`
  nach einer Vorhersage. Auf welche Zeichen schaut `<CLS>`?
* Die Embeddings der Zeichen mit PCA auf 2D projizieren und zeichnen.
* Statt Klassifikation ein echtes **Sprachmodell** bauen: das nächste Zeichen
  vorhersagen (wie GPT). Das ist der nächste logische Schritt.
