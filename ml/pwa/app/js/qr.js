/* Klassische QR-Kette ab "weichen" Modulwerten (>0 = eher dunkel, Betrag = Sicherheit).
 * JavaScript-Gegenstueck zu QrTyp.dekodiere() in ml/qr_allgemein.py.
 * Die Tabellen (Zickzack, Masken, Verschachtelung ...) kommen aus modelle/<typ>.json,
 * das exportiere.py direkt aus dem Python-Code erzeugt. So koennen beide Seiten nicht auseinanderlaufen. */
import { rsDekodiere } from "./rs.js";

/** Formatinformation (Stufe + Maske) per Soft-Decision: die der 32 gueltigen Kombinationen,
 *  die am besten zu beiden Kopien passt. */
export function liesFormat(typ, weich) {
  const n = typ.groesse;
  const werte = typ.format_pos.map(([y, x]) => weich[y * n + x]);
  let best = null, punkte = -Infinity;
  for (const [stufe, maske, bits] of typ.format_tabelle) {
    let p = 0;
    for (let k = 0; k < 30; k++) p += (((bits >> (k % 15)) & 1) ? 1 : -1) * werte[k];
    if (p > punkte) { punkte = p; best = { stufe, maske, punkte }; }
  }
  return best;
}

/** Maske entfernen und im Zickzack lesen: harte Codewoerter + 8 weiche Bits je Codewort. */
export function codewoerter(typ, weich, maske) {
  const n = typ.groesse, m = typ.masken[maske];
  const cw = new Uint8Array(typ.alle_cw);
  const bw = new Float32Array(typ.alle_cw * 8);
  for (let k = 0; k < typ.alle_cw * 8; k++) {
    const i = typ.zz[k];                       // Index y*n+x
    const v = m[i] ? -weich[i] : weich[i];     // Maske = Vorzeichen umdrehen
    bw[k] = v;
    if (v > 0) cw[k >> 3] |= 0x80 >> (k & 7);
  }
  return { cw, bw };
}

function entschachteln(typ, werte, proElement = 1) {
  const bloecke = typ.block_daten.map((d) => new Array((d + typ.ecc_je_block) * proElement));
  typ.verschachtelung.forEach(([j, i], k) => {
    for (let e = 0; e < proElement; e++) bloecke[j][i * proElement + e] = werte[k * proElement + e];
  });
  return bloecke;
}

function packeBits(bits) {
  const out = new Array(bits.length >> 3).fill(0);
  bits.forEach((b, k) => { if (b) out[k >> 3] |= 0x80 >> (k & 7); });
  return out;
}

/** Ein Block: 'rs' nur harte Bits, 'ausfall' unsicherste Bytes als Ausfall, 'chase' Chase-II.
 *  reserve: so viele ECC-Bytes bleiben bei den Ausfall-Versuchen ungenutzt. Mit genau ecc Ausfaellen
 *  findet Reed-Solomon IMMER irgendein gueltiges Codewort, auch ein falsches. Jedes ungenutzte
 *  ECC-Byte macht so eine Falschlesung rund 256-mal unwahrscheinlicher. Python (Runde 3) nutzte reserve = 0. */
export function rsBlock(cw, bw, ecc, verfahren, chaseBits = 8, reserve = 0) {
  if (verfahren === "rs") return rsDekodiere(cw, ecc);
  const nByte = cw.length;
  const sicherheit = Array.from({ length: nByte }, (_, b) => {
    let s = Infinity;
    for (let e = 0; e < 8; e++) s = Math.min(s, Math.abs(bw[b * 8 + e]));
    return s;
  });
  const reihenfolge = [...sicherheit.keys()].sort((a, b) => sicherheit[a] - sicherheit[b]);
  const kandidaten = [];
  for (let e = 0; e <= ecc - reserve; e++) {
    const k = rsDekodiere(cw, ecc, reihenfolge.slice(0, e).sort((a, b) => a - b));
    if (k) {
      if (verfahren === "ausfall") return k;
      kandidaten.push(k);
    }
  }
  if (verfahren === "ausfall") return null;
  // Chase: die unsichersten Einzelbits in allen Kombinationen umdrehen
  const alle = [...bw.keys()].sort((a, b) => Math.abs(bw[a]) - Math.abs(bw[b])).slice(0, chaseBits);
  const hart = Array.from(bw, (v) => (v > 0 ? 1 : 0));
  for (let maske = 1; maske < 1 << alle.length; maske++) {
    const h = hart.slice();
    alle.forEach((pos, j) => { if (maske & (1 << j)) h[pos] ^= 1; });
    const k = rsDekodiere(packeBits(h), ecc);
    if (k) kandidaten.push(k);
  }
  if (!kandidaten.length) return null;
  // Kandidat mit den geringsten "Kosten": Summe der Sicherheit aller Bits, denen er widerspricht
  let best = null, bestK = Infinity;
  for (const k of kandidaten) {
    let kosten = 0;
    for (let b = 0; b < k.length * 8; b++) {
      const bit = (k[b >> 3] >> (7 - (b & 7))) & 1;
      if ((bit === 1) !== (bw[b] > 0)) kosten += Math.abs(bw[b]);
    }
    if (kosten < bestK) { bestK = kosten; best = k; }
  }
  return best;
}

/**
 * Kompletter klassischer Weg: weiche Modulwerte -> Nutzbytes.
 * @param {object} typ        Tabelle aus modelle/<typ>.json
 * @param {Float32Array} weich groesse*groesse Werte, zeilenweise
 * @param {boolean} pruefen    Aufbau pruefen (Modus, Laenge, Abschluss), siehe istPlausibel()
 * @param {number} reserve     ungenutzte ECC-Bytes bei Ausfall-Versuchen, siehe rsBlock()
 * @returns {{bytes: Uint8Array|null, format: object, korrigiert: number, unplausibel?: boolean}}
 */
export function dekodiere(typ, weich, verfahren = "chase", pruefen = true, reserve = 2) {
  const format = liesFormat(typ, weich);
  const { cw, bw } = codewoerter(typ, weich, format.maske);
  const bCw = entschachteln(typ, cw), bBw = entschachteln(typ, bw, 8);
  const daten = [];
  let korrigiert = 0;
  for (let j = 0; j < bCw.length; j++) {
    const k = verfahren === "roh" ? bCw[j] : rsBlock(bCw[j], bBw[j], typ.ecc_je_block, verfahren, 8, reserve);
    if (!k) return { bytes: null, format, korrigiert };
    for (let i = 0; i < k.length; i++) if (k[i] !== bCw[j][i]) korrigiert++;
    daten.push(...k.slice(0, typ.block_daten[j]));
  }
  if (pruefen && !istPlausibel(typ, daten)) return { bytes: null, format, korrigiert, unplausibel: true };
  // Nutzbytes: 4 Bit Modus + Laengenfeld ueberspringen
  const start = 4 + typ.laengenbits;
  const out = new Uint8Array(typ.nutzbytes);
  for (let b = 0; b < typ.nutzbytes * 8; b++) {
    const q = start + b;
    if ((daten[q >> 3] >> (7 - (q & 7))) & 1) out[b >> 3] |= 0x80 >> (b & 7);
  }
  return { bytes: out, format, korrigiert };
}

/** Liest die Bits ab Position q (hoechstes Bit zuerst) als Zahl. */
function bitsAb(daten, q, anzahl) {
  let v = 0;
  for (let i = 0; i < anzahl; i++) v = (v << 1) | ((daten[(q + i) >> 3] >> (7 - ((q + i) & 7))) & 1);
  return v;
}

/**
 * Plausibilitaet wie in jedem echten QR-Leser: Modus muss "Byte" (0100) sein, die Laenge muss
 * stimmen, danach folgen Abschluss-Nullen und die Fuellbytes 0xEC/0x11.
 * Das faengt Falschlesungen ab, bei denen Reed-Solomon die Kopf- oder Endbytes "falsch repariert" hat.
 * Die Python-Simulation brauchte das nicht, weil sie direkt mit dem richtigen Inhalt verglich.
 */
export function istPlausibel(typ, daten) {
  if (bitsAb(daten, 0, 4) !== 0b0100) return false;
  if (bitsAb(daten, 4, typ.laengenbits) !== typ.nutzbytes) return false;
  let q = 4 + typ.laengenbits + 8 * typ.nutzbytes;
  const ende = daten.length * 8;
  const abschluss = Math.min(4, ende - q);
  if (abschluss > 0 && bitsAb(daten, q, abschluss) !== 0) return false;
  q += abschluss;
  if (q % 8) { if (bitsAb(daten, q, 8 - (q % 8)) !== 0) return false; q += 8 - (q % 8); }
  for (let i = 0; q < ende; i++, q += 8) if (daten[q >> 3] !== (i % 2 ? 0x11 : 0xec)) return false;
  return true;
}
