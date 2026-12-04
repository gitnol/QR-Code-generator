"""Bitgenaue Auswertung: vergleicht vorhergesagte Raster mit den echten."""
import numpy as np
import qr_werkzeuge as w


def bewerte(vorhersage: np.ndarray, wahr: np.ndarray, nutzdaten: list[bytes]) -> dict:
    """vorhersage, wahr: (N, 21, 21) mit 0/1. Gibt Kennzahlen zurueck."""
    n = len(wahr)
    modul_fehler = (vorhersage != wahr).reshape(n, -1).sum(1)
    cw_v = w.bits_zu_codewoerter(w.raster_zu_bits(vorhersage))
    cw_w = w.bits_zu_codewoerter(w.raster_zu_bits(wahr))
    cw_fehler = (cw_v != cw_w).sum(1)
    roh_ok = 0
    rs_ok = 0
    for i in range(n):
        if w.codewoerter_zu_nutzdaten(cw_v[i]) == nutzdaten[i]:
            roh_ok += 1
        korr = w.rs_korrigiere(cw_v[i])
        if korr is not None and w.codewoerter_zu_nutzdaten(korr) == nutzdaten[i]:
            rs_ok += 1
    return {
        "Modulfehler pro Code (Mittel, von 441)": float(modul_fehler.mean()),
        "Codes ganz ohne Modulfehler": float((modul_fehler == 0).mean()),
        "Kaputte Codewoerter pro Code (Mittel, von 26)": float(cw_fehler.mean()),
        "Nutzdaten exakt OHNE Reed-Solomon": roh_ok / n,
        "Nutzdaten exakt MIT Reed-Solomon": rs_ok / n,
    }


def drucke(titel: str, kennzahlen: dict) -> None:
    print(f"--- {titel}")
    for k, v in kennzahlen.items():
        print(f"  {k:48s} {v*100:6.1f} %" if v <= 1 and "Mittel" not in k else f"  {k:48s} {v:6.2f}")
