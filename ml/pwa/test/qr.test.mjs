// Prueft app/js/qr.js gegen die Python-Kette. Aufruf: node --test ml/pwa/test/*.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { dekodiere } from "../app/js/qr.js";

const hier = new URL(".", import.meta.url);
const faelle = JSON.parse(fs.readFileSync(new URL("pruefdaten.json", hier)));
const typen = {
  v1L: JSON.parse(fs.readFileSync(new URL("../app/modelle/v1L.json", hier))),
  v3Q: JSON.parse(fs.readFileSync(new URL("../app/modelle/v3Q.json", hier))),
};
const hex = (b) => (b ? Buffer.from(b).toString("hex") : null);

for (const verfahren of ["roh", "rs", "ausfall", "chase"]) {
  test(`JavaScript liest wie Python (${verfahren})`, () => {
    let gleich = 0, jsBesser = 0, pyBesser = 0;
    for (const f of faelle) {
      const js = hex(dekodiere(typen[f.typ], Float32Array.from(f.weich), verfahren, false, 0).bytes);
      if (js === f[verfahren]) gleich++;
      else if (js === f.wahr) jsBesser++;
      else if (f[verfahren] === f.wahr) pyBesser++;
    }
    console.log(`${verfahren}: gleich ${gleich}/${faelle.length}, nur JS richtig ${jsBesser}, nur Python richtig ${pyBesser}`);
    // Abweichungen gibt es nur, wenn BEIDE falsch liegen: reedsolo "korrigiert" manchmal ueber die
    // Garantie hinaus (2*Fehler + Ausfaelle > ECC), rs.js lehnt das ab und probiert weiter (siehe rs.js).
    // Wo Python richtig liest, muss JavaScript auch richtig lesen.
    assert.equal(pyBesser, 0);
    assert.ok(gleich >= faelle.length * 0.85);
  });
}

test("Reserve + Plausibilitaet: kaum noch Falschlesungen, wenig Verlust an richtigen", () => {
  let richtigVorher = 0, richtigNachher = 0, falschVorher = 0, falschNachher = 0;
  for (const f of faelle) {
    const w = Float32Array.from(f.weich);
    const ohne = hex(dekodiere(typen[f.typ], w, "chase", false, 0).bytes);
    const mit = hex(dekodiere(typen[f.typ], w, "chase", true, 2).bytes);
    if (ohne === f.wahr) richtigVorher++;
    if (mit === f.wahr) richtigNachher++;
    if (ohne && ohne !== f.wahr) falschVorher++;
    if (mit && mit !== f.wahr) falschNachher++;
  }
  console.log(`Chase wie Python: ${richtigVorher} richtig, ${falschVorher} falsch | App-Einstellung: ${richtigNachher} richtig, ${falschNachher} falsch`);
  assert.ok(falschNachher <= falschVorher / 10);
  assert.ok(richtigNachher >= richtigVorher * 0.9);
});
