"""
Runde 3: QR-Werkzeuge fuer BELIEBIGE Version und Fehlerkorrekturstufe, mit ZUFAELLIGER Maske.

Gegenueber qr_werkzeuge.py (nur Version 1-L, Maske 0) kommt hinzu:
  - Formatinformation lesen (15 Bits, zweimal im Code): verraet Stufe und Maske
  - 8 Masken statt einer
  - mehrere Reed-Solomon-Bloecke, die byteweise verschachtelt (interleaved) sind
  - Chase-Dekoder: Reed-Solomon mit "weicher" Information (Soft-Decision)

Alles ohne KI. Die Netze in schritt3_*.py bauen darauf auf.
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np
import reedsolo

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
from qrcodegen import QrCode, QrSegment  # noqa: E402

STUFEN = {"L": QrCode.Ecc.LOW, "M": QrCode.Ecc.MEDIUM, "Q": QrCode.Ecc.QUARTILE, "H": QrCode.Ecc.HIGH}

MASKEN = [
    lambda x, y: (x + y) % 2 == 0,
    lambda x, y: y % 2 == 0,
    lambda x, y: x % 3 == 0,
    lambda x, y: (x + y) % 3 == 0,
    lambda x, y: (x // 3 + y // 2) % 2 == 0,
    lambda x, y: x * y % 2 + x * y % 3 == 0,
    lambda x, y: (x * y % 2 + x * y % 3) % 2 == 0,
    lambda x, y: ((x + y) % 2 + x * y % 3) % 2 == 0,
]


def _formatbits(ecl: QrCode.Ecc, maske: int) -> int:
    """Gleiche Rechnung wie QrCode._draw_format_bits: 5 Datenbits + 10 BCH-Pruefbits."""
    daten = ecl.formatbits << 3 | maske
    rest = daten
    for _ in range(10):
        rest = (rest << 1) ^ ((rest >> 9) * 0x537)
    return (daten << 10 | rest) ^ 0x5412


class QrTyp:
    """Alles, was man ueber den Aufbau einer Version + Stufe wissen muss."""

    def __init__(self, version: int, stufe: str):
        self.version, self.stufe = version, stufe
        self.ecl = STUFEN[stufe]
        self.groesse = n = version * 4 + 17

        # Funktionsmuster (Finder, Timing, Ausrichtung, Format, Versionsinfo)
        qr = object.__new__(QrCode)
        qr._version, qr._size, qr._errcorlvl = version, n, self.ecl
        qr._modules = [[False] * n for _ in range(n)]
        qr._isfunction = [[False] * n for _ in range(n)]
        qr._draw_function_patterns()
        self.funktion = np.array(qr._isfunction, dtype=bool)

        # Bloecke
        o = self.ecl.ordinal
        self.n_bloecke = QrCode._NUM_ERROR_CORRECTION_BLOCKS[o][version]
        self.ecc_je_block = QrCode._ECC_CODEWORDS_PER_BLOCK[o][version]
        self.alle_cw = QrCode._get_num_raw_data_modules(version) // 8
        self.daten_cw = QrCode._get_num_data_codewords(version, self.ecl)
        n_kurz = self.n_bloecke - self.alle_cw % self.n_bloecke
        kurz = self.alle_cw // self.n_bloecke
        self.block_daten = [kurz - self.ecc_je_block + (0 if i < n_kurz else 1) for i in range(self.n_bloecke)]
        # Verschachtelung: welche Stelle im Gesamtstrom gehoert zu welchem Block/Index?
        self.verschachtelung = []          # Liste von (block, index_im_block)
        luecke = kurz - self.ecc_je_block     # kurze Bloecke haben hier ein Fuellbyte, das nicht gesendet wird
        for i in range(kurz + 1):
            for j in range(self.n_bloecke):
                if i == luecke and j < n_kurz:
                    continue
                # im kurzen Block verschiebt das fehlende Fuellbyte die ECC-Bytes um 1
                idx = i - 1 if (j < n_kurz and i > luecke) else i
                self.verschachtelung.append((j, idx))
        assert len(self.verschachtelung) == self.alle_cw

        # Nutzbytes, die im Byte-Modus passen (4 Bit Modus + 8 oder 16 Bit Laenge)
        laengenbits = 8 if version <= 9 else 16
        self.nutzbytes = (self.daten_cw * 8 - 4 - laengenbits) // 8
        self.laengenbits = laengenbits

        # Zickzack (mit Restbits am Ende, die keine Daten tragen)
        pos = []
        for rechts in range(n - 1, 0, -2):
            if rechts <= 6:
                rechts -= 1
            for vert in range(n):
                for j in range(2):
                    x = rechts - j
                    y = (n - 1 - vert) if ((rechts + 1) & 2 == 0) else vert
                    if not self.funktion[y, x]:
                        pos.append((y, x))
        pos = pos[: self.alle_cw * 8]
        self.zz_y = np.array([p[0] for p in pos])
        self.zz_x = np.array([p[1] for p in pos])

        yy, xx = np.mgrid[0:n, 0:n]
        self.maskenmuster = np.stack([MASKEN[m](xx, yy) & ~self.funktion for m in range(8)])

        # Positionen der Formatbits (zwei Kopien), als (y, x)
        f1 = [(i, 8) for i in range(6)] + [(7, 8), (8, 8), (8, 7)] + [(8, 14 - i) for i in range(9, 15)]
        f2 = [(8, n - 1 - i) for i in range(8)] + [(n - 15 + i, 8) for i in range(8, 15)]
        self.format_pos = (f1, f2)
        self.format_tabelle = {(e, m): _formatbits(STUFEN[e], m) for e in STUFEN for m in range(8)}

    def __repr__(self):
        return (f"Version {self.version}-{self.stufe}: {self.groesse}x{self.groesse} Module, "
                f"{self.n_bloecke} Block/Bloecke, Daten {self.block_daten} + je {self.ecc_je_block} ECC, "
                f"{self.nutzbytes} Nutzbytes")

    # ------------------------------------------------------------ erzeugen
    def erzeuge(self, daten: bytes, maske: int) -> np.ndarray:
        seg = QrSegment.make_bytes(daten)
        qr = QrCode.encode_segments([seg], self.ecl, self.version, self.version, maske, boostecl=False)
        n = self.groesse
        return np.array([[qr.get_module(x, y) for x in range(n)] for y in range(n)], dtype=np.uint8)

    def zufall(self, rng) -> tuple[np.ndarray, bytes, int]:
        daten = rng.integers(0, 256, self.nutzbytes, dtype=np.uint8).tobytes()
        maske = int(rng.integers(0, 8))
        return self.erzeuge(daten, maske), daten, maske

    # -------------------------------------------------------------- lesen
    def lies_format(self, weich: np.ndarray) -> tuple[str, int]:
        """Weiche Werte (>0 = dunkel) -> (Stufe, Maske). Waehlt die der 32 gueltigen
        Formatkombinationen, die am besten zu BEIDEN Kopien passt (Soft-Decision)."""
        werte = np.array([weich[y, x] for y, x in self.format_pos[0] + self.format_pos[1]])
        bester, punkte = None, -1e9
        for (e, m), bits in self.format_tabelle.items():
            vz = np.array([1 if (bits >> i) & 1 else -1 for i in range(15)] * 2)
            p = float((vz * werte).sum())
            if p > punkte:
                bester, punkte = (e, m), p
        return bester

    def codewoerter(self, weich: np.ndarray, maske: int) -> tuple[np.ndarray, np.ndarray]:
        """Maske weg, Zickzack lesen. Gibt Codewoerter und weiche Bitwerte (je Codewort 8) zurueck."""
        w = weich * np.where(self.maskenmuster[maske], -1, 1)      # Maske = Vorzeichen umdrehen
        bits_weich = w[self.zz_y, self.zz_x].reshape(self.alle_cw, 8)
        cw = np.packbits((bits_weich > 0).astype(np.uint8), axis=1)[:, 0]
        return cw, bits_weich

    def entschachteln(self, werte):
        """Gesamtstrom -> Liste pro Block (funktioniert fuer Codewoerter und weiche Bits)."""
        bloecke = [[None] * (self.block_daten[j] + self.ecc_je_block) for j in range(self.n_bloecke)]
        for k, (j, i) in enumerate(self.verschachtelung):
            bloecke[j][i] = werte[k]
        return [np.array(b) for b in bloecke]

    def nutzdaten(self, daten_cw: np.ndarray) -> bytes:
        bits = np.unpackbits(np.asarray(daten_cw, dtype=np.uint8))
        start = 4 + self.laengenbits
        return np.packbits(bits[start:start + 8 * self.nutzbytes]).tobytes()

    def dekodiere(self, weich: np.ndarray, verfahren: str = "chase", maske: int | None = None):
        """Kompletter klassischer Weg ab weichen Modulwerten. verfahren: 'roh', 'rs', 'ausfall', 'chase'.
        Gibt die Nutzbytes oder None zurueck."""
        if maske is None:
            _, maske = self.lies_format(weich)
        cw, bw = self.codewoerter(weich, maske)
        daten = []
        for b_cw, b_bw, nd in zip(self.entschachteln(cw), self.entschachteln(bw), self.block_daten):
            if verfahren == "roh":
                korr = b_cw
            else:
                korr = rs_block(b_cw, b_bw, self.ecc_je_block, verfahren)
                if korr is None:
                    return None
            daten.extend(korr[:nd].tolist())
        return self.nutzdaten(np.array(daten, np.uint8))


# ---------------------------------------------------------- Reed-Solomon

_codecs: dict[int, reedsolo.RSCodec] = {}


def _rs(ecc: int, cw: np.ndarray, ausfaelle=None):
    rs = _codecs.setdefault(ecc, reedsolo.RSCodec(ecc))
    try:
        _, voll, _ = rs.decode(bytearray(cw.tolist()), erase_pos=ausfaelle or None)
        return np.frombuffer(bytes(voll), dtype=np.uint8)
    except reedsolo.ReedSolomonError:
        return None


def rs_block(cw: np.ndarray, bits_weich: np.ndarray, ecc: int, verfahren: str,
             chase_bits: int = 8) -> np.ndarray | None:
    """Ein Block. 'rs' = nur harte Bits, 'ausfall' = unsicherste Bytes als Ausfall,
    'chase' = viele Kandidaten erzeugen und den waehlen, der am besten zu den weichen
    Werten passt (Chase-II-Verfahren, eine einfache Form der Soft-Decision-Dekodierung)."""
    if verfahren == "rs":
        return _rs(ecc, cw)
    sicherheit = np.abs(bits_weich).min(1)
    reihenfolge = np.argsort(sicherheit)
    if verfahren == "ausfall":
        for e in range(ecc + 1):
            k = _rs(ecc, cw, sorted(reihenfolge[:e].tolist()))
            if k is not None:
                return k
        return None

    # --- Chase: Kandidaten sammeln
    kandidaten = []
    for e in range(ecc + 1):                       # a) Ausfaelle 0..ecc
        k = _rs(ecc, cw, sorted(reihenfolge[:e].tolist()))
        if k is not None:
            kandidaten.append(k)
    flach = np.abs(bits_weich).ravel()
    unsicher = np.argsort(flach)[:chase_bits]      # b) die unsichersten Einzelbits umdrehen
    hart = np.unpackbits(cw)
    for anzahl in range(1, chase_bits + 1):
        for kombi in itertools.combinations(unsicher, anzahl):
            h = hart.copy()
            h[list(kombi)] ^= 1
            k = _rs(ecc, np.packbits(h))
            if k is not None:
                kandidaten.append(k)
    if not kandidaten:
        return None
    # Den Kandidaten waehlen, der den weichen Werten am wenigsten widerspricht
    vz = np.where(bits_weich.ravel() > 0, 1, -1)
    def kosten(k):
        kb = np.unpackbits(k) * 2 - 1
        return float((np.abs(bits_weich.ravel()) * (kb != vz)).sum())
    return min(kandidaten, key=kosten)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for v, s in ((1, "L"), (3, "Q"), (5, "Q"), (7, "M")):
        t = QrTyp(v, s)
        print(t)
        for _ in range(20):
            r, d, m = t.zufall(rng)
            weich = r.astype(np.float32) * 2 - 1
            assert t.lies_format(weich) == (s, m), "Formatinfo falsch gelesen"
            assert t.dekodiere(weich, "roh") == d, "Rueckweg ohne Korrektur falsch"
            kaputt = weich.copy()
            for _ in range(t.ecc_je_block // 2):                  # einige Datenmodule kippen
                i = rng.integers(len(t.zz_y))
                kaputt[t.zz_y[i], t.zz_x[i]] *= -1
            assert t.dekodiere(kaputt, "rs") == d, "RS-Korrektur falsch"
    print("Selbsttest ok")
