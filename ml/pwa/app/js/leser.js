/* Die drei Leser, die auf DASSELBE Bild losgelassen werden:
 *   zxing   : klassischer Leser (WebAssembly, aus scanliste). Liefert ausserdem die vier Ecken,
 *             auch wenn er den Code selbst nicht lesen kann (returnErrors).
 *   nativ   : BarcodeDetector, der eingebaute Leser von Chrome auf Android
 *   netz    : unser Hybrid: Ecken von zxing -> entzerren -> Netz liest Module -> Reed-Solomon + Chase */
import { entzerre, zuGrau } from "./entzerren.js";
import { lies, tabelle, TYPEN } from "./netz.js";
import { dekodiere } from "./qr.js";

const VENDOR = new URL("../vendor/zxing-wasm/reader/", import.meta.url);
let zx = null, nativ = null;

export async function ladeLeser() {
  zx = await import(new URL("index.js", VENDOR).href);
  await zx.prepareZXingModule({ overrides: { locateFile: (p) => new URL(p, VENDOR).href }, fireImmediately: true });
  if ("BarcodeDetector" in window) {
    try {
      const f = await window.BarcodeDetector.getSupportedFormats();
      if (f.includes("qr_code")) nativ = new window.BarcodeDetector({ formats: ["qr_code"] });
    } catch { nativ = null; }
  }
  return { nativ: !!nativ };
}

const latin1 = (bytes) => String.fromCharCode(...bytes);

/**
 * Wertet ein Bild aus.
 * @param {ImageData} img
 * @param {HTMLCanvasElement|ImageBitmap} quelle  dasselbe Bild fuer den BarcodeDetector
 */
export async function werteAus(img, quelle) {
  const ergebnis = { zxing: null, nativ: undefined, netz: null, netzHart: null, ecken: null, typ: null,
                     netzBild: null, netzWeich: null, ms: {} };
  let t = performance.now();
  const treffer = await zx.readBarcodes(img, { formats: ["QRCode"], tryHarder: true, returnErrors: true, maxNumberOfSymbols: 4 });
  ergebnis.ms.zxing = performance.now() - t;
  // bevorzugt: ein Treffer, dessen Version wir kennen (1 oder 3); gelesene vor ungelesenen
  const kandidaten = treffer.filter((r) => r.format === "QRCode" && r.position);
  kandidaten.sort((a, b) => (b.isValid - a.isValid));
  const gelesen = kandidaten.find((r) => r.isValid);
  ergebnis.zxing = gelesen ? gelesen.text : null;

  if (nativ) {
    t = performance.now();
    try {
      const n = await nativ.detect(quelle);
      ergebnis.nativ = n.length ? n[0].rawValue : null;
    } catch { ergebnis.nativ = null; }
    ergebnis.ms.nativ = performance.now() - t;
  }

  const k = kandidaten.find((r) => TYPEN.includes(`${r.version}-${r.ecLevel}`)) ||
            kandidaten.find((r) => ["1", "3"].includes(r.version)) || kandidaten[0];
  if (!k) return ergebnis;
  const p = k.position;
  ergebnis.ecken = [p.topLeft, p.topRight, p.bottomRight, p.bottomLeft];
  // Typ: aus der von zxing erkannten Version; sonst beide Netze probieren
  const vorschlag = TYPEN.filter((x) => x.startsWith(String(k.version) + "-"));
  const probieren = vorschlag.length ? vorschlag : TYPEN;
  t = performance.now();
  const grau = zuGrau(img.data, img.width * img.height);
  for (const typ of probieren) {
    const tab = tabelle(typ);
    const bild = entzerre(grau, img.width, img.height, ergebnis.ecken, tab);
    const weich = await lies(typ, bild);
    const chase = dekodiere(tab, weich, "chase");
    const hart = dekodiere(tab, weich, "rs");
    if (!ergebnis.typ || chase.bytes) {
      Object.assign(ergebnis, { typ, netzBild: bild, netzWeich: weich, format: chase.format,
        netz: chase.bytes ? latin1(chase.bytes) : null, netzHart: hart.bytes ? latin1(hart.bytes) : null,
        korrigiert: chase.korrigiert });
    }
    if (chase.bytes) break;
  }
  ergebnis.ms.netz = performance.now() - t;
  return ergebnis;
}
