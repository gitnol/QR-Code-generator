/* Perspektivisch entzerren: aus dem schraegen Kamerabild genau das Bild machen,
 * das das Netz im Training gesehen hat (gerader Code, 4 Pixel pro Modul, 2 Module Rand).
 * Rein rechnerisch, ohne Bibliothek: eine Homographie (3x3-Matrix) bildet Quadrat -> Viereck ab. */

/** Homographie, die die Einheitsquadrat-Ecken (0,0),(1,0),(1,1),(0,1) auf die vier Punkte abbildet. */
function quadratZuViereck(p) {
  const [a, b, c, d] = p;               // oben links, oben rechts, unten rechts, unten links
  const sx = a.x - b.x + c.x - d.x, sy = a.y - b.y + c.y - d.y;
  let g = 0, h = 0;
  if (Math.abs(sx) > 1e-9 || Math.abs(sy) > 1e-9) {
    const dx1 = b.x - c.x, dy1 = b.y - c.y, dx2 = d.x - c.x, dy2 = d.y - c.y;
    const det = dx1 * dy2 - dx2 * dy1;
    g = (sx * dy2 - dx2 * sy) / det;
    h = (dx1 * sy - sx * dy1) / det;
  }
  return [b.x - a.x + g * b.x, d.x - a.x + h * d.x, a.x,
          b.y - a.y + g * b.y, d.y - a.y + h * d.y, a.y,
          g, h, 1];
}

/**
 * @param {Uint8Array|Uint8ClampedArray} grau  Graustufenbild (0..255), zeilenweise
 * @param {number} breite
 * @param {number} hoehe
 * @param {{x:number,y:number}[]} ecken  Aussenecken des Codes: oben links, oben rechts, unten rechts, unten links
 * @param {{groesse:number, rand:number, px:number, bild:number}} typ
 * @returns {Uint8Array} bild*bild Pixel (0 = schwarz, 255 = weiss), Kontrast gestreckt
 */
export function entzerre(grau, breite, hoehe, ecken, typ) {
  const S = typ.bild, n = typ.groesse, R = typ.rand, P = typ.px;
  const H = quadratZuViereck(ecken);
  const UNTER = 3;                                  // 3x3 Stichproben je Zielpixel gegen Treppchen
  const roh = new Float32Array(S * S);
  const lies = (x, y) => {                          // bilinear, ausserhalb = weiss
    if (x < 0 || y < 0 || x >= breite - 1 || y >= hoehe - 1) return 255;
    const x0 = x | 0, y0 = y | 0, fx = x - x0, fy = y - y0, i = y0 * breite + x0;
    return (grau[i] * (1 - fx) + grau[i + 1] * fx) * (1 - fy) + (grau[i + breite] * (1 - fx) + grau[i + breite + 1] * fx) * fy;
  };
  for (let v = 0; v < S; v++) {
    for (let u = 0; u < S; u++) {
      let summe = 0;
      for (let sv = 0; sv < UNTER; sv++) {
        for (let su = 0; su < UNTER; su++) {
          // Zielpixel -> Modulkoordinate -> Anteil am Code (0..1) -> Kamerabild
          const mx = ((u + (su + 0.5) / UNTER) / P - R) / n;
          const my = ((v + (sv + 0.5) / UNTER) / P - R) / n;
          const w = H[6] * mx + H[7] * my + 1;
          summe += lies((H[0] * mx + H[1] * my + H[2]) / w, (H[3] * mx + H[4] * my + H[5]) / w);
        }
      }
      roh[v * S + u] = summe / (UNTER * UNTER);
    }
  }
  // Kontrast strecken: 2 % dunkelste -> schwarz, 2 % hellste -> weiss (nur innerhalb des Codes gemessen)
  const innen = [];
  for (let v = R * P; v < S - R * P; v++) for (let u = R * P; u < S - R * P; u++) innen.push(roh[v * S + u]);
  innen.sort((a, b) => a - b);
  const lo = innen[Math.floor(innen.length * 0.02)], hi = innen[Math.floor(innen.length * 0.98)];
  const spanne = Math.max(hi - lo, 1);
  const out = new Uint8Array(S * S);
  for (let i = 0; i < S * S; i++) out[i] = Math.max(0, Math.min(255, Math.round(((roh[i] - lo) / spanne) * 255)));
  return out;
}

/** Graustufen aus RGBA (gleiche Gewichte wie OpenCV) */
export function zuGrau(rgba, anzahl) {
  const g = new Uint8Array(anzahl);
  for (let i = 0; i < anzahl; i++) g[i] = (rgba[4 * i] * 299 + rgba[4 * i + 1] * 587 + rgba[4 * i + 2] * 114) / 1000;
  return g;
}
