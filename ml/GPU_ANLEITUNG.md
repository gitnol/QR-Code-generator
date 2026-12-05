# End-to-End-Netz auf der Grafikkarte trainieren

Auf der CPU kam das End-to-End-Netz bei Version 3-Q nur auf 0,4 % (siehe README, Runde 3).
Der Grund ist nicht das Verfahren, sondern zu wenig Training. Eine Grafikkarte (GPU) rechnet
dafür etwa 20- bis 50-mal schneller.

Zwei Wege, beide nutzen dasselbe Skript `schritt3.py`. Es erkennt die GPU automatisch.

---

## Weg A: Google Colab (kostenlos, nichts installieren)

1. Öffne <https://colab.research.google.com> und melde dich mit einem Google-Konto an.
2. **Datei → Notebook öffnen → GitHub**, dort `gitnol/QR-Code-generator` eingeben und
   `ml/gpu_colab.ipynb` wählen.
3. **Laufzeit → Laufzeittyp ändern → T4-GPU** und speichern.
4. Die Zellen der Reihe nach mit ▶ ausführen. Jede Zelle erklärt, was passiert.

Hinweise:
- Die kostenlose GPU ist begrenzt (meist einige Stunden am Tag). Bricht die Verbindung ab, liegt
  alle 5000 Schritte ein Zwischenstand vor.
- Lass den Browser-Tab offen. Nach etwa 90 Minuten ohne Aktivität trennt Colab.

---

## Weg B: Eigener Windows-Rechner mit Nvidia-Grafikkarte

Voraussetzung: Nvidia-Karte mit mindestens 4 GB Speicher und ein aktueller Nvidia-Treiber.

In PowerShell:

```powershell
nvidia-smi
```

Zeigt das deine Karte an, passt der Treiber. Dann:

```powershell
cd C:\Pfad\zu\QR-Code-generator\ml
python -m venv .venv
.venv\Scripts\Activate.ps1
```

PyTorch **mit CUDA** installieren: Auf <https://pytorch.org/get-started/locally/> „Stable“, „Windows“,
„Pip“, „Python“ und die höchste angebotene CUDA-Version wählen und den angezeigten Befehl kopieren.
Er sieht ungefähr so aus:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install numpy opencv-python-headless reedsolo
```

Prüfen, ob PyTorch die Karte sieht (muss `True` ausgeben):

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

Training und Vergleich (dieselben Befehle wie im Colab-Notebook):

```powershell
python schritt3.py trainiere --version 3 --stufe Q --art e2e --schritte 60000 --batch 256 --train 150000 --frisch 0.1
python schritt3.py trainiere --version 3 --stufe Q --art hybrid --schritte 8000 --batch 256
python schritt3.py vergleiche --version 3 --stufe Q | Tee-Object vergleich3_v3Q_gpu.txt
```

Der erste Befehl zeigt oben `Geraet: cuda`. Steht dort `cpu`, wurde PyTorch ohne CUDA installiert.

---

## Was die Einstellungen bedeuten

| Einstellung | Bedeutung |
|---|---|
| `--schritte 60000` | 6-mal so viele Lernschritte wie auf der CPU |
| `--batch 256` | 256 Bilder pro Schritt statt 64. Die GPU rechnet sie gleichzeitig. |
| `--train 150000` | Größe des Datensatzes im Speicher |
| `--frisch 0.1` | Alle 500 Schritte werden 10 % der Bilder durch neue ersetzt, damit das Netz nichts auswendig lernt |

Schick mir danach `vergleich3_v3Q_gpu.txt`, dann trage ich das Ergebnis ins README ein.
