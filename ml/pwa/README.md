# QR-Netz-Test – das Hybrid-Netz am Handy ausprobieren

Bisher hat das Netz aus Runde 3 (`ml/schritt3.py`, Art `hybrid`) nur **simulierte** Bilder gesehen.
Diese kleine Web-App (PWA) bringt es auf das Handy: Kamera an, QR-Code davor halten. Dann sieht man,
ob das Netz echte Fotos lesen kann und ob es dabei besser oder schlechter ist als die Leser,
die schon im Handy stecken.

Zunächst gedacht für **Android (Pixel) mit Chrome**. Auf anderen Geräten fehlt eventuell der eingebaute
BarcodeDetector. Die App läuft dann trotzdem, nur eine Vergleichsspalte bleibt leer.

## Inhaltsverzeichnis

1. [Was passiert mit einem Kamerabild?](#1-was-passiert-mit-einem-kamerabild)
2. [Ordnerinhalt](#2-ordnerinhalt)
3. [Ausprobieren](#3-ausprobieren)
4. [Die Anzeige verstehen](#4-die-anzeige-verstehen)
5. [Was man erwarten sollte](#5-was-man-erwarten-sollte)
6. [Was aus scanliste übernommen wurde](#6-was-aus-scanliste-übernommen-wurde)
7. [Neu erzeugen (Netz, Tabellen, Testkarte)](#7-neu-erzeugen-netz-tabellen-testkarte)
8. [Tests](#8-tests)
9. [Grenzen und nächste Schritte](#9-grenzen-und-nächste-schritte)

## 1. Was passiert mit einem Kamerabild?

```
Kamerabild ──► zxing findet die 4 Ecken ──► entzerren ──► Netz liest jedes Modul ──► Reed-Solomon + Chase ──► Inhalt
                (auch wenn er den Code      (gerade, 4 px    ("wie sicher ist das     (klassische Fehler-
                 selbst nicht lesen kann)    pro Modul)        Modul schwarz?")          korrektur, in JS)
```

1. **Ecken finden.** Das macht zxing, ein klassischer Codeleser. Er hat eine Option `returnErrors`:
   Damit meldet er die vier Ecken auch dann, wenn der Inhalt kaputt ist. Genau diese Codes wollen wir ja testen.
   Außerdem meldet er Version und Stufe, also welches der beiden Netze passt.
2. **Entzerren** (`js/entzerren.js`). Das Netz hat im Training immer einen fast geraden Code gesehen,
   mit 4 Pixeln pro Modul und 2 Modulen weißem Rand. Eine *Homographie* ist eine 3×3-Matrix, die ein
   Quadrat auf ein beliebiges Viereck abbildet. Mit ihr rechnen wir das schräge Foto genau in dieses Format um.
   Danach wird der Kontrast gestreckt, damit schwaches Licht nicht stört.
3. **Netz** (`js/netz.js`). Das trainierte PyTorch-Netz wurde ins Austauschformat **ONNX** exportiert
   und läuft im Browser mit **onnxruntime-web**. Es gibt für jedes Modul einen „weichen“ Wert aus:
   Ein großer positiver Wert heißt „sicher schwarz“, ein großer negativer Wert „sicher weiß“, und ein Wert nahe 0 heißt „weiß nicht“.
4. **Klassische Kette** (`js/qr.js`, `js/rs.js`). Sie ist die gleiche wie in `ml/qr_allgemein.py`: Formatinfo lesen
   (Maske), Maske entfernen, im Zickzack lesen, Blöcke entschachteln, dann Reed-Solomon. Mit **Chase**
   werden die unsichersten Bits zusätzlich umgedreht und der Kandidat gewählt, der am besten zu den
   weichen Werten passt.

Auf **dasselbe Bild** laufen zum Vergleich auch zxing selbst und der **BarcodeDetector** von Chrome.

### Zwei Sicherungen gegen Falschlesungen (neu gegenüber Runde 3)

In der Python-Simulation stand der richtige Inhalt immer daneben. Ein falsch „reparierter“ Code wurde dort
einfach als Fehlschlag gezählt. Im echten Leben gibt es diese Kontrolle nicht. Ein Leser, der Unsinn ausgibt,
ist schlimmer als einer, der „weiß nicht“ sagt. Deshalb gibt es in der App zwei Sicherungen:

1. **Reserve.** Chase probiert unter anderem, die unsichersten Bytes als *Ausfall* zu markieren. Wenn man so viele
   Ausfälle markiert, wie es ECC-Bytes gibt, findet Reed-Solomon **immer** ein gültiges Codewort, nur leider
   oft das falsche. Die App lässt deshalb 2 ECC-Bytes ungenutzt. Jedes ungenutzte Byte macht eine
   Falschlesung etwa 256-mal unwahrscheinlicher.
2. **Plausibilität.** Wie jeder echte QR-Leser prüft die App den Aufbau: Byte-Modus, passende Länge,
   Abschluss-Nullen und Füllbytes.

Gemessen an 300 stark beschädigten Codes aus der Simulation (`test/qr.test.mjs`): Ohne die Sicherungen
gab es 83 richtige und 217 falsche Ergebnisse. Mit ihnen sind es weiterhin 83 richtige und nur noch 2 falsche.

## 2. Ordnerinhalt

```
ml/pwa/
  README.md                diese Datei
  exportiere.py            .pt -> app/modelle/*.onnx + Tabellen (*.json) für JavaScript
  testkarte_erzeugen.py    -> app/testkarte.html (zum Drucken) + app/js/wahrheit.js (richtige Inhalte)
  pruefdaten_erzeugen.py   -> test/pruefdaten.json (Python-Ergebnisse, gegen die JS geprüft wird)
  test/qr.test.mjs         prüft: JavaScript-Kette rechnet wie die Python-Kette
  app/                     das ist die eigentliche Web-App, nur diesen Ordner auf den Server legen
    index.html, css/, manifest.webmanifest, sw.js, icon.*
    testkarte.html         12 Testcodes zum Ausdrucken
    js/main.js             Oberfläche, Kamera-Schleife, Trefferzähler
    js/leser.js            die drei Leser auf demselben Bild
    js/entzerren.js        Homographie + Kontrast
    js/netz.js             ONNX-Netz im Browser
    js/qr.js, js/rs.js     Format, Maske, Zickzack, Reed-Solomon, Chase
    js/kamera.js           aus scanliste übernommen
    js/wahrheit.js         erzeugt: richtige Inhalte der Testkarte
    modelle/               v1L.onnx/.json, v3Q.onnx/.json
    vendor/zxing-wasm/     aus scanliste übernommen (MIT-Lizenz)
```

## 3. Ausprobieren

Die Kamera funktioniert im Browser nur über **HTTPS** (oder `localhost`). Es gibt zwei einfache Wege.

**A) Auf eigenem Webspace (z. B. All-Inkl, wie scanliste):** Den Inhalt von `app/` in einen Unterordner oder
auf eine Subdomain hochladen. Die Datei `.wasm` braucht den MIME-Type `application/wasm` (Apache kennt ihn
meist schon, sonst die Zeile `AddType application/wasm .wasm` in eine `.htaccess`).

**B) GitHub Pages:** In den Repo-Einstellungen Pages einschalten, dann ist die App unter
`https://<name>.github.io/QR-Code-generator/ml/pwa/app/` erreichbar.

Am Handy:

1. Die Testkarte ausdrucken (`testkarte.html`, Link in der App). Beim Drucken **100 %** einstellen.
2. App in Chrome öffnen und warten, bis oben „bereit“ steht. Beim ersten Mal werden etwa 12 MB
   onnxruntime geladen. Danach liegt es im Speicher, und die App funktioniert auch offline.
3. *Kamera starten* und Zugriff erlauben. Einen Code der Testkarte formatfüllend ins Bild halten.
4. Oben sieht man live, was jeder Leser liest. Für Statistik auf **Messen (10 Bilder)** tippen.
   Gezählt werden die nächsten 10 Bilder, in denen ein Code gefunden wurde.
5. Wenn kein Leser den Code lesen kann, weiß die App nicht, welcher es ist. Dann im Feld
   „Code vor der Kamera“ den Code auswählen.

Ohne Kamera geht es auch: *Foto laden* wertet ein Foto aus und zählt es sofort.

## 4. Die Anzeige verstehen

| Feld | Bedeutung |
|---|---|
| **Netz + Chase** | unser Hybrid, so wie in Runde 3 am stärksten |
| **Netz + nur RS** | dieselben Netz-Ausgaben, aber nur hart geschwellt und normales Reed-Solomon. Daran sieht man, wie viel die „weichen“ Werte bringen |
| **zxing** | klassischer Leser (WebAssembly) |
| **BarcodeDetector** | eingebauter Leser von Chrome/Android |
| ✓ grün / ✗ rot | richtig / **falsch** gelesen. Falsch ist schlimmer als „nichts“, weil ein Programm dem Ergebnis dann vertraut |
| „Netz sieht“ | das entzerrte Bild, genau so, wie es ins Netz geht |
| „Netz liest“ | ein Pixel pro Modul: schwarz/weiß = sicher, grau = unsicher |

Der Rahmen um den Code ist grün, wenn das Netz ihn gelesen hat, und gelb, wenn der Code nur gefunden wurde.
Der Trefferzähler bleibt im Handy gespeichert, bis man ihn zurücksetzt.

## 5. Was man erwarten sollte

Ehrlich gesagt: **Bei echten Fotos wird das Netz zunächst schlechter sein als in der Simulation.**
Das Training kannte nur unsere selbst erfundenen Störungen (`beschaedige_bild` in `ml/qr_werkzeuge.py`).
Eine echte Kamera bringt Dinge mit, die dort fehlen: Schärfen-Filter des Handys, Farbrauschen, Moiré,
Spiegelungen und Papierstruktur. Zudem ist die Entzerrung nur so gut wie die Ecken von zxing.

Gerade das ist der Erkenntnisgewinn: Die Messung zeigt, **wo die Simulation von der Wirklichkeit abweicht**.
Deshalb kann die App die entzerrten Bilder sammeln (*Messbilder herunterladen*, eine JSON-Datei mit
jedem Bild und dem richtigen Code). Damit kann man das Netz später mit echten Fotos nachtrainieren
(Stichwort *Fine-Tuning*).

Spannend sind vor allem die Codes 02 bis 06 der Testkarte. Bei „grauer Fleck“ weiß das Netz, dass es
unsicher ist, und Chase kann diese Stellen gezielt reparieren. Bei „schwarzer Strich“ oder „weißer
Aufkleber“ ist das Modul eindeutig, aber falsch. Da hilft Unsicherheit nicht, nur die Reed-Solomon-Reserve.

### Erste Probe am Computer (simulierte Handyfotos, noch keine echte Kamera)

Jeder Code der Testkarte wurde dreimal als „Foto“ simuliert, mit schräger Perspektive, Unschärfe, Lichtverlauf,
Rauschen und JPEG. Danach wurde er in der App über *Foto laden* ausgewertet (Chromium am PC, deshalb ohne BarcodeDetector).
Gezählt wurde richtig gelesen von 3:

| Code | Netz + Chase | Netz + RS | zxing |
|---|---|---|---|
| 1L-01 unbeschädigt | 3 | 3 | 3 |
| 1L-02 grauer Fleck | 3 | 2 | 2 |
| 1L-03 schwarzer Strich | 0 | 0 | 0 |
| 1L-04 weißer Aufkleber | 3 | 3 | 3 |
| 1L-05 verblasst | 3 | 3 | 2 |
| 1L-06 großer grauer Fleck | 1 (+1 **falsch**) | 0 | 0 |
| 3Q-01 unbeschädigt | 3 | 3 | 3 |
| 3Q-02 grauer Fleck | 3 | 3 | 3 |
| 3Q-03 schwarzer Strich | 3 | 3 | 3 |
| 3Q-04 weißer Aufkleber | 2 | 1 | 3 |
| 3Q-05 verblasst | 3 | 3 | 3 |
| 3Q-06 großer grauer Fleck | 0 | 0 | 3 |
| **zusammen** | **27 von 36** | 24 | 28 |

Was das zeigt: Bei 1-L ist das Netz mit Chase etwas besser als zxing (13 zu 10). Bei 3-Q ist zxing klar besser (18 zu 14).
Beim großen grauen Fleck auf 3-Q scheitert das Netz jedes Mal. Es markiert den ganzen Fleck als „unsicher“
(grau im Bild „Netz liest“), und das sind mehr Ausfälle, als die Reserve erlaubt. zxing entscheidet stattdessen
hart schwarz oder weiß und liegt dabei oft zufällig richtig. Schon das simulierte Foto weicht also vom Training ab.
Am echten Handy wird es spannend, ob sich das bestätigt.

## 6. Was aus scanliste übernommen wurde

| Aus scanliste | Hier |
|---|---|
| `js/camera.js` (Rückkamera, Autofokus, Licht) | `js/kamera.js`, gekürzt |
| `vendor/zxing-wasm/` (Leser für iPhone) | unverändert, hier zusätzlich als Eckenfinder |
| `js/decoder/native.js` (BarcodeDetector) | als Vergleichsleser in `js/leser.js` |
| `manifest.webmanifest`, `sw.js`, Icons | vereinfacht |
| Idee der Testkarte | `testkarte_erzeugen.py` |

scanliste selbst wurde nicht verändert.

## 7. Neu erzeugen (Netz, Tabellen, Testkarte)

Die trainierten Gewichte (`.pt`) liegen nicht im Repo, nur die exportierten `.onnx`-Dateien.
Nach einem neuen Training (im Ordner `ml/`):

```bash
python schritt3.py trainiere --version 1 --stufe L --art hybrid    # ca. 15 Min. auf 4 CPU-Kernen
python schritt3.py trainiere --version 3 --stufe Q --art hybrid    # ca. 35 Min.
python pwa/exportiere.py            # -> pwa/app/modelle/  (prüft auch: ONNX rechnet wie PyTorch)
python pwa/testkarte_erzeugen.py    # nur wenn die Testkarte geändert werden soll
```

Nach jeder Änderung an `app/` in `sw.js` die Zahl in `CACHE` erhöhen, sonst zeigt das Handy die alte Fassung.
Zusätzlich gebraucht: `pip install onnx onnxruntime`.

## 8. Tests

```bash
python pwa/pruefdaten_erzeugen.py   # 300 beschädigte Codes, Ergebnis der Python-Kette
node --test pwa/test/*.test.mjs     # JavaScript muss überall dort richtig liegen, wo Python richtig liegt
```

Ein Unterschied ist Absicht: Die Python-Bibliothek `reedsolo` „korrigiert“ manchmal auch dort, wo Reed-Solomon
nichts mehr garantiert (2 × Fehler + Ausfälle > ECC-Bytes). Das Ergebnis ist dann fast immer falsch.
`rs.js` lehnt solche Fälle ab.

## 9. Grenzen und nächste Schritte

- **Eckquadrate kaputt:** Dann findet zxing keine Ecken, und das Netz bekommt kein Bild. Abhilfe wäre ein eigener
  Eckenfinder (OpenCV.js oder ein zweites kleines Netz).
- **Nur 1-L und 3-Q**, nur Byte-Modus mit voller Länge, also genau die Codes der Testkarte.
  Normale QR-Codes aus dem Alltag (URLs) liest das Netz deshalb falsch oder gar nicht.
- **onnxruntime kommt von jsDelivr** (feste Version 1.31.1). Zum Selbsthosten die Dateien `ort.wasm.min.mjs`,
  `ort-wasm-simd-threaded.mjs` und `ort-wasm-simd-threaded.wasm` aus dem npm-Paket nach `app/vendor/` legen und
  `ORT_URL` in `js/netz.js` ändern.
- Nächster Lernschritt: mit den gesammelten Messbildern nachtrainieren und vorher/nachher vergleichen.
