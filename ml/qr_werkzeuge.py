"""
Werkzeuge rund um QR-Codes der Version 1 (21x21 Module) fuer die ML-Experimente.

Alles hier ist "klassischer" Code ohne KI:
  - QR-Codes mit Zufallsdaten erzeugen (ueber python/qrcodegen.py)
  - die Zickzack-Reihenfolge der Datenmodule berechnen
  - aus einem Raster die 26 Codewoerter (19 Daten + 7 Fehlerkorrektur) zuruecklesen
  - Schaeden simulieren (Module kippen, Flecken, Rauschen, Unschaerfe, Drehung)
  - klassische Reed-Solomon-Korrektur als Vergleich

ANNAHMEN (bewusst einfach gehalten, siehe README):
  - nur Version 1, Fehlerkorrekturstufe L (7 ECC-Codewoerter, korrigiert bis zu 3 kaputte Bytes)
  - feste Maske 0, damit die Maske nicht zusaetzlich gelernt werden muss
  - Nutzdaten: 17 zufaellige Bytes im Byte-Modus (passt genau in Version 1-L)
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from qrcodegen import QrCode, QrSegment  # noqa: E402

GROESSE = 21          # Module pro Seite bei Version 1
NUTZBYTES = 17        # Zufallsbytes pro QR-Code
DATEN_CW = 19         # Datencodewoerter bei 1-L
ECC_CW = 7            # Fehlerkorrektur-Codewoerter bei 1-L
ALLE_CW = DATEN_CW + ECC_CW   # 26 Codewoerter = 208 Bits
MASKE = 0


# ---------------------------------------------------------------- Erzeugen

def erzeuge_qr(nutzdaten: bytes) -> np.ndarray:
    """Erzeugt einen QR-Code und gibt ihn als 21x21-Array zurueck (1 = schwarz)."""
    seg = QrSegment.make_bytes(nutzdaten)
    qr = QrCode.encode_segments([seg], QrCode.Ecc.LOW, minversion=1, maxversion=1,
                                mask=MASKE, boostecl=False)
    return np.array([[qr.get_module(x, y) for x in range(GROESSE)] for y in range(GROESSE)],
                    dtype=np.uint8)


def zufalls_qr(rng: np.random.Generator) -> tuple[np.ndarray, bytes]:
    daten = rng.integers(0, 256, NUTZBYTES, dtype=np.uint8).tobytes()
    return erzeuge_qr(daten), daten


# ------------------------------------------------- Funktionsmuster & Zickzack

def _funktionsmuster() -> np.ndarray:
    """True fuer Module, die KEINE Daten tragen (Finder, Timing, Formatinfo ...)."""
    qr = object.__new__(QrCode)
    qr._version, qr._size, qr._errcorlvl = 1, GROESSE, QrCode.Ecc.LOW
    qr._modules = [[False] * GROESSE for _ in range(GROESSE)]
    qr._isfunction = [[False] * GROESSE for _ in range(GROESSE)]
    qr._draw_function_patterns()
    return np.array(qr._isfunction, dtype=bool)


FUNKTION = _funktionsmuster()


def _zickzack() -> list[tuple[int, int]]:
    """Reihenfolge, in der die Bits ins Raster geschrieben werden.
    Start unten rechts, je zwei Spalten breit, abwechselnd nach oben und unten
    (gleiche Logik wie QrCode._draw_codewords)."""
    pos = []
    for rechts in range(GROESSE - 1, 0, -2):
        if rechts <= 6:
            rechts -= 1        # Spalte 6 ist die senkrechte Timing-Linie
        for vert in range(GROESSE):
            for j in range(2):
                x = rechts - j
                hoch = (rechts + 1) & 2 == 0
                y = (GROESSE - 1 - vert) if hoch else vert
                if not FUNKTION[y, x]:
                    pos.append((y, x))
    return pos


ZICKZACK = _zickzack()                    # 208 Daten-Positionen (bei V1 keine Restbits)
assert len(ZICKZACK) == ALLE_CW * 8
ZZ_Y = np.array([p[0] for p in ZICKZACK])
ZZ_X = np.array([p[1] for p in ZICKZACK])

_yy, _xx = np.mgrid[0:GROESSE, 0:GROESSE]
MASKENMUSTER = ((_xx + _yy) % 2 == 0) & ~FUNKTION    # Maske 0


def raster_zu_bits(raster: np.ndarray) -> np.ndarray:
    """Liest die 208 Datenbits in Zickzack-Reihenfolge und entfernt die Maske.
    Funktioniert auch fuer einen Stapel (..., 21, 21)."""
    entmaskt = np.logical_xor(raster.astype(bool), MASKENMUSTER)
    return entmaskt[..., ZZ_Y, ZZ_X].astype(np.uint8)


def bits_zu_codewoerter(bits: np.ndarray) -> np.ndarray:
    return np.packbits(bits.reshape(*bits.shape[:-1], ALLE_CW, 8), axis=-1)[..., 0]


def codewoerter_zu_nutzdaten(cw: np.ndarray) -> bytes:
    """Datencodewoerter -> Nutzbytes (4 Bit Modus + 8 Bit Laenge ueberspringen)."""
    bits = np.unpackbits(np.asarray(cw[:DATEN_CW], dtype=np.uint8))
    return np.packbits(bits[12:12 + 8 * NUTZBYTES]).tobytes()


# ----------------------------------------------------------- Reed-Solomon

def rs_korrigiere(cw: np.ndarray, ausfaelle: list[int] | None = None) -> np.ndarray | None:
    """Klassische Reed-Solomon-Korrektur. Gibt korrigierte Codewoerter oder None zurueck."""
    import reedsolo
    rs = reedsolo.RSCodec(ECC_CW)  # Standardparameter passen zu QR (0x11d, Generator 2, fcr 0)
    try:
        dec, voll, _ = rs.decode(bytearray(cw.tolist()), erase_pos=ausfaelle or None)
        return np.frombuffer(bytes(voll), dtype=np.uint8)
    except reedsolo.ReedSolomonError:
        return None


# ------------------------------------------------------ Schaeden (Raster)

def beschaedige_raster(raster: np.ndarray, rng: np.random.Generator,
                       max_kipp: int = 12) -> np.ndarray:
    """Schaeden auf Modulebene: einzelne Module kippen und/oder ein rechteckiger Fleck."""
    r = raster.copy()
    art = rng.integers(0, 3)
    if art in (0, 2):                         # verstreut gekippte Module
        k = rng.integers(0, max_kipp + 1)
        idx = rng.choice(GROESSE * GROESSE, size=k, replace=False)
        r.flat[idx] ^= 1
    if art in (1, 2):                         # Fleck (z.B. Aufkleber, Kratzer)
        h, w = rng.integers(2, 6, size=2)
        y, x = rng.integers(0, GROESSE - h + 1), rng.integers(0, GROESSE - w + 1)
        r[y:y + h, x:x + w] = rng.integers(0, 2)   # komplett weiss oder schwarz
    return r


# ------------------------------------------------------- Schaeden (Bild)

PX = 4            # Pixel pro Modul
RAND = 2          # Ruhezone in Modulen
BILD = (GROESSE + 2 * RAND) * PX   # 100 x 100 Pixel


def rendere(raster: np.ndarray) -> np.ndarray:
    """Raster -> Graustufenbild (1.0 = weiss, 0.0 = schwarz)."""
    gross = np.kron(1 - raster, np.ones((PX, PX))).astype(np.float32)
    return np.pad(gross, RAND * PX, constant_values=1.0)


def beschaedige_bild(bild: np.ndarray, rng: np.random.Generator, stufe: int = 2,
                     mit_geometrie: bool = False):
    """Bildschaeden. Stufe 1: Drehung, Verschiebung, Groesse, Unschaerfe, Flecken,
    Kontrast/Helligkeit, Rauschen. Stufe 2 zusaetzlich: Perspektive (gekippt),
    ungleichmaessiges Licht/Schatten, Bewegungsunschaerfe, JPEG-Artefakte."""
    import cv2
    b = bild.copy()
    BILD = b.shape[0]          # funktioniert fuer jede Bildgroesse (auch groessere Versionen)
    # --- Geometrie: Drehung + Groesse + Verschiebung, ab Stufe 2 als Perspektive
    winkel = np.deg2rad(rng.uniform(-6, 6))
    skala = rng.uniform(0.95, 1.05)
    m = BILD / 2
    ecken = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32) * (BILD / 2)
    rot = np.array([[np.cos(winkel), -np.sin(winkel)], [np.sin(winkel), np.cos(winkel)]])
    ziel = ecken @ rot.T * skala + m + rng.uniform(-2, 2, size=2)
    if stufe >= 2:   # jede Ecke einzeln verschieben -> Trapez, ungleiche Kanten, schiefe Winkel
        ziel = ziel + rng.uniform(-6, 6, size=(4, 2))
    H = cv2.getPerspectiveTransform((ecken + m).astype(np.float32), ziel.astype(np.float32))
    b = cv2.warpPerspective(b, H, (BILD, BILD), borderValue=1.0)
    # --- Unschaerfe
    sigma = rng.uniform(0, 1.6)
    if sigma > 0.3:
        b = cv2.GaussianBlur(b, (0, 0), sigma)
    if stufe >= 2 and rng.random() < 0.3:      # Bewegungsunschaerfe (verwackelt)
        laenge = int(rng.integers(3, 8))
        kern = np.zeros((laenge, laenge), np.float32)
        kern[laenge // 2, :] = 1 / laenge
        kern = cv2.warpAffine(kern, cv2.getRotationMatrix2D((laenge / 2 - .5, laenge / 2 - .5),
                                                            rng.uniform(0, 180), 1), (laenge, laenge))
        b = cv2.filter2D(b, -1, kern / max(kern.sum(), 1e-6))
    # --- Flecken / Verdeckung
    for _ in range(rng.integers(0, 3)):
        h, w_ = rng.integers(4, 18, size=2)
        y, x = rng.integers(0, BILD - h), rng.integers(0, BILD - w_)
        b[y:y + h, x:x + w_] = rng.uniform(0, 1)
    # --- Licht
    kontrast = rng.uniform(0.5, 1.0)
    b = 0.5 + (b - 0.5) * kontrast + rng.uniform(-0.15, 0.15)
    if stufe >= 2 and rng.random() < 0.5:      # Schatten / Lichtverlauf quer ueber den Code
        yy, xx = np.mgrid[0:BILD, 0:BILD] / BILD - 0.5
        richtung = rng.uniform(0, 2 * np.pi)
        verlauf = np.cos(richtung) * xx + np.sin(richtung) * yy
        b = b - rng.uniform(0.1, 0.4) * (verlauf > rng.uniform(-0.3, 0.3)) * 1.0 \
              - rng.uniform(0, 0.3) * verlauf
    b = b + rng.normal(0, rng.uniform(0, 0.25), b.shape)
    b = np.clip(b, 0, 1).astype(np.float32)
    if stufe >= 2 and rng.random() < 0.4:      # JPEG-Kompression
        ok, enc = cv2.imencode(".jpg", (b * 255).astype(np.uint8),
                               [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(10, 50))])
        b = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    return (b, H) if mit_geometrie else b


def orakel_lesen(bild: np.ndarray, H: np.ndarray, GROESSE: int = GROESSE) -> np.ndarray:
    """Klassischer Leser mit PERFEKT bekannter Geometrie (staerkste faire Vergleichsbasis):
    rechnet die Modulmitten mit der wahren Verzerrung H ins Bild um und liest dort den Grauwert.
    Gibt "weiche" Werte zurueck: >0 eher schwarz, <0 eher weiss, Betrag = Sicherheit."""
    import cv2
    c = (RAND * PX + PX * (np.arange(GROESSE) + 0.5)).astype(np.float32)
    gx, gy = np.meshgrid(c, c)
    pts = np.stack([gx.ravel(), gy.ravel()], 1)[None].astype(np.float32)
    ziel = cv2.perspectiveTransform(pts, H)[0]
    mx = ziel[:, 0].reshape(GROESSE, GROESSE).astype(np.float32)
    my = ziel[:, 1].reshape(GROESSE, GROESSE).astype(np.float32)
    glatt = cv2.GaussianBlur(bild, (0, 0), 1.0)     # etwas mitteln gegen Rauschen
    werte = cv2.remap(glatt, mx, my, cv2.INTER_LINEAR, borderValue=1.0)
    # Schwelle nach Otsu: trennt die Grauwerte bestmoeglich in zwei Gruppen
    u8 = np.clip(werte * 255, 0, 255).astype(np.uint8).reshape(1, -1)
    schwelle, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (schwelle / 255 - werte).astype(np.float32)


def rs_mit_ausfaellen(cw: np.ndarray, sicherheit: np.ndarray) -> np.ndarray | None:
    """Reed-Solomon mit "weicher" Zusatzinfo: markiert die e unsichersten Bytes als
    Ausfall (Erasure) und probiert e = 0..7. Ein Ausfall kostet nur halb so viel
    Korrekturkraft wie ein unbekannter Fehler (2*Fehler + Ausfaelle <= 7)."""
    reihenfolge = np.argsort(sicherheit)
    for e in range(ECC_CW + 1):
        korr = rs_korrigiere(cw, sorted(reihenfolge[:e].tolist()))
        if korr is not None:
            return korr
    return None


def bild_zu_raster_naiv(bild: np.ndarray) -> np.ndarray:
    """Ohne KI: Mitte jeder Modulzelle ablesen und bei 0.5 schwellen."""
    c = RAND * PX + PX // 2
    mitte = bild[c:c + GROESSE * PX:PX, c:c + GROESSE * PX:PX]
    return (mitte < 0.5).astype(np.uint8)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    raster, daten = zufalls_qr(rng)
    cw = bits_zu_codewoerter(raster_zu_bits(raster))
    assert codewoerter_zu_nutzdaten(cw) == daten, "Rueckweg Raster -> Daten stimmt nicht"
    kaputt = cw.copy(); kaputt[[0, 5, 20]] ^= 0x5A
    repariert = rs_korrigiere(kaputt)
    if repariert is None:
        print("Reed-Solomon kann das NICHT mehr reparieren (zu viele kaputte Bytes).")
    else:
        print("Reed-Solomon hat repariert:", "richtig" if bytes(repariert) == bytes(cw) else "FALSCH (Fehlkorrektur)")
    for zeile in raster:
        print("".join("##" if v else "  " for v in zeile))
    print("Selbsttest ok:", daten.hex())
