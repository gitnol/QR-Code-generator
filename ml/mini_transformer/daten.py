"""
Schritt 1: Trainingsdaten erzeugen.

Wir brauchen Paare aus (Eingabetext, richtige Antwort). Die richtige Antwort
("Label") rechnen wir nicht selbst aus, sondern fragen die echte Bibliothek
python/qrcodegen.py. Das Modell soll also lernen, das Verhalten von
qrcodegen nachzuahmen, ohne den Code zu kennen.

Labels pro Text:
  - modus:   0 = NUMERIC, 1 = ALPHANUMERIC, 2 = BYTE
  - version: 1 .. MAX_VERSION  (gespeichert als 0 .. MAX_VERSION-1)

ANNAHMEN (bewusst vereinfacht, siehe ml/mini_transformer/README.md):
  - Fehlerkorrektur fest auf Stufe M (ECC_M).
  - Texte haben 1 .. MAX_ZEICHEN Zeichen, dadurch reichen Versionen 1 .. MAX_VERSION.
  - Nur Zeichen aus ZEICHENSATZ (ASCII plus deutsche Umlaute und Euro-Zeichen).
"""
from __future__ import annotations

import os
import random
import string
import sys

# qrcodegen.py liegt im Ordner "python" des Repositories (zwei Ebenen höher)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python"))
from qrcodegen import QrCode, QrSegment  # noqa: E402

MAX_ZEICHEN = 120
MAX_VERSION = 10
ECC = QrCode.Ecc.MEDIUM

MODUS_NAMEN = ["NUMERIC", "ALPHANUMERIC", "BYTE"]

# Zeichensatz, den unser Tokenizer kennt
ZEICHENSATZ = string.printable.replace("\x0b", "").replace("\x0c", "") + "äöüÄÖÜß€"

ALNUM_ZEICHEN = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"
WOERTER = ["haus", "Auto", "QR", "Code", "über", "Straße", "Größe", "Preis", "10 €",
           "https://", "www.", ".de", "/", "?id=", "Hallo", "Welt", "Mail", "@", "TEL:",
           "Müller", "öffnen", "ÄRGER", "Test", "123", "-", " ", "\n"]


def label_fuer(text: str) -> tuple[int, int]:
    """Fragt qrcodegen.py nach Modus und kleinster passender Version."""
    segmente = QrSegment.make_segments(text)
    modus_obj = segmente[0].get_mode()
    modus = [QrSegment.Mode.NUMERIC, QrSegment.Mode.ALPHANUMERIC, QrSegment.Mode.BYTE].index(modus_obj)
    # mask=0 spart Rechenzeit: die Maske hat keinen Einfluss auf die Version
    qr = QrCode.encode_segments(segmente, ECC, mask=0)
    return modus, qr.get_version()


def _zufaellige_laenge() -> int:
    # Gleichmäßig über die Länge verteilt, damit alle Versionen vorkommen
    return random.randint(1, MAX_ZEICHEN)


def zufallstext() -> str:
    """Erzeugt einen Text aus einer von mehreren Sorten, damit alle Modi oft vorkommen."""
    n = _zufaellige_laenge()
    sorte = random.random()
    if sorte < 0.25:  # nur Ziffern -> NUMERIC
        return "".join(random.choices(string.digits, k=n))
    if sorte < 0.50:  # Großbuchstaben & Co -> ALPHANUMERIC
        return "".join(random.choices(ALNUM_ZEICHEN, k=n))
    if sorte < 0.65:  # fast alphanumerisch, aber ein "Störzeichen" -> BYTE
        zeichen = random.choices(ALNUM_ZEICHEN, k=n)
        zeichen[random.randrange(n)] = random.choice("abcxyzäöü€!?#")
        return "".join(zeichen)
    if sorte < 0.75:  # fast nur Ziffern, aber ein Buchstabe -> ALPHANUMERIC oder BYTE
        zeichen = random.choices(string.digits, k=n)
        zeichen[random.randrange(n)] = random.choice("ABZ a-.ä")
        return "".join(zeichen)
    # Wortsalat oder beliebige Zeichen -> meist BYTE
    if random.random() < 0.5:
        text = ""
        while len(text) < n:
            text += random.choice(WOERTER)
        return text[:n]
    return "".join(random.choices(ZEICHENSATZ, k=n))


def erzeuge_datensatz(anzahl: int, seed: int = 0) -> list[tuple[str, int, int]]:
    random.seed(seed)
    daten = []
    for _ in range(anzahl):
        text = zufallstext()
        modus, version = label_fuer(text)
        assert version <= MAX_VERSION, (text, version)
        daten.append((text, modus, version - 1))
    return daten


if __name__ == "__main__":
    for text, modus, version in erzeuge_datensatz(8, seed=42):
        print(f"{MODUS_NAMEN[modus]:<13} V{version + 1:<3} {text!r}")
