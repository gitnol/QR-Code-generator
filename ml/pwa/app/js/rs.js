/* Reed-Solomon-Dekoder fuer QR-Codes (GF(256), Polynom 0x11d, Generator 2, erste Nullstelle 0).
 * Gleiche Rechnung wie die Python-Bibliothek reedsolo, die ml/qr_allgemein.py benutzt.
 * Kann Fehler (Stelle unbekannt) und Ausfaelle (Stelle bekannt) gleichzeitig korrigieren,
 * solange 2 * Fehler + Ausfaelle <= Anzahl ECC-Bytes.
 * Polynome sind Arrays, hoechster Grad zuerst. */

const EXP = new Uint8Array(512);
const LOG = new Uint8Array(256);
(() => {
  let x = 1;
  for (let i = 0; i < 255; i++) {
    EXP[i] = x; LOG[x] = i;
    x <<= 1;
    if (x & 0x100) x ^= 0x11d;
  }
  for (let i = 255; i < 512; i++) EXP[i] = EXP[i - 255];
})();

const mul = (a, b) => (a === 0 || b === 0 ? 0 : EXP[LOG[a] + LOG[b]]);
const div = (a, b) => (a === 0 ? 0 : EXP[(LOG[a] + 255 - LOG[b]) % 255]);
const pow = (x, p) => EXP[(((LOG[x] * p) % 255) + 255) % 255];
const inv = (x) => EXP[255 - LOG[x]];

function polyScale(p, s) { return p.map((c) => mul(c, s)); }
function polyAdd(p, q) {
  const r = new Array(Math.max(p.length, q.length)).fill(0);
  for (let i = 0; i < p.length; i++) r[i + r.length - p.length] = p[i];
  for (let i = 0; i < q.length; i++) r[i + r.length - q.length] ^= q[i];
  return r;
}
function polyMul(p, q) {
  const r = new Array(p.length + q.length - 1).fill(0);
  for (let j = 0; j < q.length; j++) for (let i = 0; i < p.length; i++) r[i + j] ^= mul(p[i], q[j]);
  return r;
}
function polyEval(p, x) {
  let y = p[0];
  for (let i = 1; i < p.length; i++) y = mul(y, x) ^ p[i];
  return y;
}
function polyRest(dividend, divisor) {
  const out = dividend.slice();
  for (let i = 0; i < dividend.length - (divisor.length - 1); i++) {
    const c = out[i];
    if (c !== 0) for (let j = 1; j < divisor.length; j++) if (divisor[j] !== 0) out[i + j] ^= mul(divisor[j], c);
  }
  return out.slice(out.length - (divisor.length - 1));
}

function syndrome(msg, nsym) {
  const s = [0];                       // fuehrende 0 wie im Vorbild (vereinfacht die Indizes)
  for (let i = 0; i < nsym; i++) s.push(polyEval(msg, pow(2, i)));
  return s;
}

function korrigiereStellen(msg, synd, pos) {
  const coefPos = pos.map((p) => msg.length - 1 - p);
  let loc = [1];
  for (const i of coefPos) loc = polyMul(loc, polyAdd([1], [pow(2, i), 0]));
  const nsymLoc = loc.length - 1;
  const rest = polyRest(polyMul(synd.slice().reverse(), loc), [1, ...new Array(nsymLoc + 1).fill(0)]);
  const evalPoly = rest.slice().reverse();
  const X = coefPos.map((c) => pow(2, c));
  const out = msg.slice();
  for (let i = 0; i < X.length; i++) {
    const xiInv = inv(X[i]);
    let ableitung = 1;
    for (let j = 0; j < X.length; j++) if (j !== i) ableitung = mul(ableitung, 1 ^ mul(xiInv, X[j]));
    if (ableitung === 0) return null;
    const y = mul(X[i], polyEval(evalPoly.slice().reverse(), xiInv));
    out[pos[i]] ^= div(y, ableitung);
  }
  return out;
}

function fehlerOrter(fsynd, nsym, nAusfall) {
  let loc = [1], alt = [1];
  for (let i = 0; i < nsym - nAusfall; i++) {
    let delta = fsynd[i];
    for (let j = 1; j < loc.length; j++) delta ^= mul(loc[loc.length - 1 - j], fsynd[i - j]);
    alt = [...alt, 0];
    if (delta !== 0) {
      if (alt.length > loc.length) {
        const neu = polyScale(alt, delta);
        alt = polyScale(loc, inv(delta));
        loc = neu;
      }
      loc = polyAdd(loc, polyScale(alt, delta));
    }
  }
  while (loc.length && loc[0] === 0) loc.shift();
  return loc;
}

/**
 * @param {ArrayLike<number>} cw  empfangene Codewoerter eines Blocks (Daten + ECC)
 * @param {number} nsym           Anzahl ECC-Bytes
 * @param {number[]} ausfaelle    bekannte unsichere Stellen (Index im Block)
 * @returns {number[]|null}       korrigierter Block oder null
 */
export function rsDekodiere(cw, nsym, ausfaelle = []) {
  let msg = Array.from(cw);
  if (ausfaelle.length > nsym) return null;
  for (const p of ausfaelle) msg[p] = 0;
  let synd = syndrome(msg, nsym);
  if (synd.every((v) => v === 0)) return msg;
  // Forney-Syndrome: Ausfaelle aus den Syndromen herausrechnen
  const fsynd = synd.slice(1);
  for (const p of ausfaelle) {
    const x = pow(2, msg.length - 1 - p);
    for (let j = 0; j < fsynd.length - 1; j++) fsynd[j] = mul(fsynd[j], x) ^ fsynd[j + 1];
  }
  const loc = fehlerOrter(fsynd, nsym, ausfaelle.length);
  const nFehler = loc.length - 1;
  if (nFehler * 2 + ausfaelle.length > nsym) return null;
  const rueck = loc.slice().reverse();
  const fehler = [];
  for (let i = 0; i < msg.length; i++) if (polyEval(rueck, pow(2, i)) === 0) fehler.push(msg.length - 1 - i);
  if (fehler.length !== nFehler) return null;
  const out = korrigiereStellen(msg, synd, [...ausfaelle, ...fehler]);
  if (!out) return null;
  if (syndrome(out, nsym).some((v) => v !== 0)) return null;
  return out;
}
