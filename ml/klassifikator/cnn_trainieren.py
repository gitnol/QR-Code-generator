"""
Schritt 2: Ein kleines CNN (Convolutional Neural Network) trainieren.

Das Netz bekommt ein QR-Bild und soll vorhersagen:
  --ziel ecc   -> Fehlerkorrekturstufe L/M/Q/H (4 Klassen)
  --ziel mask  -> Maskenmuster 0..7            (8 Klassen)

Aufruf (aus dem Repo-Hauptordner):
    python ml/klassifikator/cnn_trainieren.py --ziel ecc
    python ml/klassifikator/cnn_trainieren.py --ziel mask
"""
import argparse
import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# 1) Daten laden
# ---------------------------------------------------------------------------
def daten_laden(ordner: str, ziel: str):
    bilder, labels = [], []
    with open(os.path.join(ordner, "labels.csv"), encoding="utf-8") as f:
        for zeile in csv.DictReader(f):
            bild = np.array(Image.open(os.path.join(ordner, "bilder", zeile["datei"])), dtype=np.float32)
            bilder.append(bild / 255.0)        # Pixelwerte von 0..255 auf 0..1 bringen
            labels.append(int(zeile[ziel]))
    x = torch.tensor(np.stack(bilder)).unsqueeze(1)  # Form: (Anzahl, 1 Kanal, Höhe, Breite)
    y = torch.tensor(labels, dtype=torch.long)
    return x, y


# ---------------------------------------------------------------------------
# 2) Aufteilen in Training / Validierung / Test
# ---------------------------------------------------------------------------
def aufteilen(x, y, seed: int):
    # ANNAHME: 70 % Training, 15 % Validierung, 15 % Test
    idx = list(range(len(y)))
    random.Random(seed).shuffle(idx)
    n_train = int(0.70 * len(idx))
    n_val = int(0.15 * len(idx))
    teile = idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]
    return [TensorDataset(x[t], y[t]) for t in teile]


# ---------------------------------------------------------------------------
# 3) Das Modell
# ---------------------------------------------------------------------------
class KleinesCNN(nn.Module):
    def __init__(self, anzahl_klassen: int):
        super().__init__()
        # "Merkmals-Extraktor": Faltungsschichten finden lokale Muster (Kanten, Ecken, Punktmuster)
        self.merkmale = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 66 -> 33
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 33 -> 16
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16 -> 8
        )
        # "Entscheider": vollständig verbundene Schichten machen daraus eine Klasse
        self.klassifikator = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128), nn.ReLU(),
            nn.Dropout(0.3),                  # gegen Auswendiglernen (Overfitting)
            nn.Linear(128, anzahl_klassen),   # ein Ausgabewert ("Logit") pro Klasse
        )

    def forward(self, x):
        return self.klassifikator(self.merkmale(x))


# ---------------------------------------------------------------------------
# 4) Genauigkeit messen
# ---------------------------------------------------------------------------
@torch.no_grad()  # beim Auswerten wird nichts gelernt -> keine Gradienten nötig
def auswerten(modell, loader, anzahl_klassen):
    modell.eval()
    richtig, gesamt = 0, 0
    verwechslung = torch.zeros(anzahl_klassen, anzahl_klassen, dtype=torch.long)
    for x, y in loader:
        vorhersage = modell(x).argmax(dim=1)   # Klasse mit dem höchsten Wert
        richtig += (vorhersage == y).sum().item()
        gesamt += len(y)
        for wahr, vorh in zip(y, vorhersage):
            verwechslung[wahr, vorh] += 1
    return richtig / gesamt, verwechslung


def main() -> None:
    p = argparse.ArgumentParser(description="Kleines CNN auf QR-Bildern trainieren")
    p.add_argument("--ziel", choices=["ecc", "mask"], default="ecc")
    p.add_argument("--daten", default=os.path.join(os.path.dirname(__file__), "daten"))
    p.add_argument("--epochen", type=int, default=15)
    p.add_argument("--lernrate", type=float, default=1e-3)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    klassennamen = ["L", "M", "Q", "H"] if args.ziel == "ecc" else [str(i) for i in range(8)]
    anzahl_klassen = len(klassennamen)

    x, y = daten_laden(args.daten, args.ziel)
    train_ds, val_ds, test_ds = aufteilen(x, y, args.seed)
    print(f"Bilder: {len(y)}  (Training {len(train_ds)}, Validierung {len(val_ds)}, Test {len(test_ds)})")
    print(f"Bildgröße: {tuple(x.shape[2:])}, Ziel: {args.ziel}, Klassen: {klassennamen}")
    print(f"Zufallsrate (Raten): {1 / anzahl_klassen:.1%}")

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256)
    test_loader = DataLoader(test_ds, batch_size=256)

    modell = KleinesCNN(anzahl_klassen)
    print(f"Lernbare Parameter: {sum(p.numel() for p in modell.parameters()):,}")
    verlustfunktion = nn.CrossEntropyLoss()            # misst, wie falsch die Vorhersage ist
    optimierer = torch.optim.Adam(modell.parameters(), lr=args.lernrate)

    bester_val, bester_zustand = -1.0, None
    for epoche in range(1, args.epochen + 1):
        # ---- Trainingsschleife: einmal durch alle Trainingsbilder = 1 Epoche ----
        modell.train()
        summe_verlust = 0.0
        for xb, yb in train_loader:
            optimierer.zero_grad()                     # alte Gradienten löschen
            ausgabe = modell(xb)                       # Vorwärts: Vorhersage berechnen
            verlust = verlustfunktion(ausgabe, yb)     # Fehler messen
            verlust.backward()                         # Rückwärts: Gradienten berechnen
            optimierer.step()                          # Gewichte ein kleines Stück anpassen
            summe_verlust += verlust.item() * len(yb)

        train_gen, _ = auswerten(modell, train_loader, anzahl_klassen)
        val_gen, _ = auswerten(modell, val_loader, anzahl_klassen)
        print(f"Epoche {epoche:2d}: Verlust {summe_verlust / len(train_ds):.4f}  "
              f"Train-Genauigkeit {train_gen:6.1%}  Val-Genauigkeit {val_gen:6.1%}")
        if val_gen > bester_val:   # bestes Modell nach Validierung merken
            bester_val = val_gen
            bester_zustand = {k: v.clone() for k, v in modell.state_dict().items()}

    # ---- Abschluss: bestes Modell EINMAL auf dem Testset prüfen ----
    modell.load_state_dict(bester_zustand)
    test_gen, verwechslung = auswerten(modell, test_loader, anzahl_klassen)
    print(f"\nTest-Genauigkeit (bestes Modell): {test_gen:.1%}")
    print("Verwechslungsmatrix (Zeile = richtig, Spalte = vorhergesagt):")
    print("      " + " ".join(f"{n:>5}" for n in klassennamen))
    for i, n in enumerate(klassennamen):
        print(f"{n:>5} " + " ".join(f"{v:5d}" for v in verwechslung[i].tolist()))

    pfad = os.path.join(os.path.dirname(__file__), f"modell_{args.ziel}.pt")
    torch.save(modell.state_dict(), pfad)
    print(f"Modell gespeichert: {pfad}")


if __name__ == "__main__":
    main()
