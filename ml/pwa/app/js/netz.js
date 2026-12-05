/* Das trainierte Netz im Browser ausfuehren (onnxruntime-web, nur WebAssembly/CPU).
 * Eingabe: entzerrtes Graubild (Uint8, bild x bild). Ausgabe: weiche Modulwerte (>0 = dunkel). */
const ORT_VERSION = "1.31.1";
const ORT_URL = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

let ort = null;
const sitzungen = new Map();
const tabellen = new Map();

export const TYPEN = ["1-L", "3-Q"];
const dateiname = (typ) => "v" + typ.replace("-", "");

export async function ladeNetze() {
  ort = await import(ORT_URL + "ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = ORT_URL;
  ort.env.wasm.numThreads = 1;        // mehrere Threads braeuchten besondere Server-Header
  for (const t of TYPEN) {
    const basis = new URL(`../modelle/${dateiname(t)}`, import.meta.url).href;
    const [tab, sitzung] = await Promise.all([
      fetch(basis + ".json").then((r) => r.json()),
      ort.InferenceSession.create(basis + ".onnx", { executionProviders: ["wasm"] }),
    ]);
    tabellen.set(t, tab);
    sitzungen.set(t, sitzung);
  }
  return TYPEN;
}

export const tabelle = (typ) => tabellen.get(typ);

/** @returns {Promise<Float32Array>} groesse*groesse weiche Werte */
export async function lies(typ, bild) {
  const tab = tabellen.get(typ), S = tab.bild;
  const x = new Float32Array(S * S);
  for (let i = 0; i < x.length; i++) x[i] = bild[i] / 255 - 0.5;     // wie bild_tensor() in schritt3.py
  const aus = await sitzungen.get(typ).run({ bild: new ort.Tensor("float32", x, [1, 1, S, S]) });
  return aus.module.data;
}
