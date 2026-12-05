"""
Schritt 3: Training und Auswertung.

Aufruf (aus dem Ordner ml/mini_transformer):
    python trainieren.py                 # trainiert und speichert modell.pt
    python trainieren.py --schnell       # kleiner Probelauf in ca. 1 Minute
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from daten import MODUS_NAMEN, erzeuge_datensatz, label_fuer
from modell import MiniQrTransformer, ZeichenTokenizer


def als_tensoren(daten, tok: ZeichenTokenizer):
    texte, modi, versionen = zip(*daten)
    return tok.kodiere_stapel(list(texte)), torch.tensor(modi), torch.tensor(versionen)


@torch.no_grad()
def genauigkeit(modell, ids, modi, versionen) -> tuple[float, float, float]:
    modell.eval()
    m_log, v_log = modell(ids)
    m_ok = m_log.argmax(-1) == modi
    v_ok = v_log.argmax(-1) == versionen
    # "Daneben um 1" ist bei Versionen oft knapp an einer Kapazitätsgrenze
    v_nah = (v_log.argmax(-1) - versionen).abs() <= 1
    modell.train()
    return m_ok.float().mean().item(), v_ok.float().mean().item(), v_nah.float().mean().item()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--schnell", action="store_true")
    p.add_argument("--epochen", type=int, default=10)
    args = p.parse_args()

    torch.manual_seed(0)
    n_train, n_test = (4000, 1000) if args.schnell else (40000, 4000)
    epochen = 3 if args.schnell else args.epochen

    print(f"Erzeuge {n_train + n_test} Beispiele mit qrcodegen.py ...")
    tok = ZeichenTokenizer()
    train = als_tensoren(erzeuge_datensatz(n_train, seed=1), tok)
    test = als_tensoren(erzeuge_datensatz(n_test, seed=2), tok)  # anderer Seed = ungesehene Texte

    modell = MiniQrTransformer(tok.vokabular_groesse, tok.max_laenge)
    print(f"Modell hat {sum(p.numel() for p in modell.parameters()):,} Parameter".replace(",", "."))
    optimierer = torch.optim.AdamW(modell.parameters(), lr=1e-3, weight_decay=0.01)
    schritte_gesamt = epochen * (n_train // 64)
    planer = torch.optim.lr_scheduler.OneCycleLR(optimierer, max_lr=1e-3, total_steps=schritte_gesamt)

    start = time.time()
    for epoche in range(1, epochen + 1):
        reihenfolge = torch.randperm(n_train)
        for i in range(0, n_train - 63, 64):
            idx = reihenfolge[i:i + 64]
            m_log, v_log = modell(train[0][idx])
            # Zwei Aufgaben, ein gemeinsamer Fehlerwert
            verlust = F.cross_entropy(m_log, train[1][idx]) + F.cross_entropy(v_log, train[2][idx])
            optimierer.zero_grad()
            verlust.backward()
            optimierer.step()
            planer.step()
        m, v, vn = genauigkeit(modell, *test)
        print(f"Epoche {epoche:2d}  Verlust {verlust.item():.3f}  "
              f"Test: Modus {m:6.1%}  Version {v:6.1%}  Version ±1 {vn:6.1%}  ({time.time() - start:.0f}s)")

    torch.save(modell.state_dict(), "modell.pt")
    print("Gespeichert: modell.pt")

    print("\nEin paar Beispiele (Vorhersage | richtig laut qrcodegen):")
    beispiele = ["12345", "HALLO WELT", "Hallo Welt", "https://www.example.com/?id=42",
                 "Größe: 10 €", "0" * 100, "A" * 100, "ä" * 70]
    modell.eval()
    with torch.no_grad():
        m_log, v_log = modell(tok.kodiere_stapel(beispiele))
    for text, m, v in zip(beispiele, m_log.argmax(-1), v_log.argmax(-1)):
        rm, rv = label_fuer(text)
        print(f"  {MODUS_NAMEN[m]:<12} V{v + 1:<2} | {MODUS_NAMEN[rm]:<12} V{rv:<2}  {text[:40]!r}")


if __name__ == "__main__":
    main()
