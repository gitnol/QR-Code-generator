/* Oberflaeche: Kamera-Schleife, Anzeige, Trefferzaehler. */
import { kamera } from "./kamera.js";
import { ladeLeser, werteAus } from "./leser.js";
import { ladeNetze, tabelle } from "./netz.js";
import { WAHRHEIT } from "./wahrheit.js";

const $ = (id) => document.getElementById(id);
const video = $("video"), overlay = $("overlay");
const arbeit = document.createElement("canvas");
const ctx = arbeit.getContext("2d", { willReadFrequently: true });
const MAX_SEITE = 1280;          // groessere Kamerabilder werden verkleinert (Tempo)
const SPEICHER = "qr-netz-test-zaehler";

let laeuft = false, messRest = 0, sammlung = [];
let zaehler = JSON.parse(localStorage.getItem(SPEICHER) || "{}");

function status(t) { $("status").textContent = t; }

// ------------------------------------------------------------------ Start
async function init() {
  for (const w of WAHRHEIT) $("code-wahl").add(new Option(`${w.id} · ${w.titel}`, w.id));
  zeigeTabelle();
  try {
    status("lädt zxing …");
    const { nativ } = await ladeLeser();
    if (!nativ) $("r-nativ").textContent = "nicht verfügbar";
    status("lädt Netze …");
    await ladeNetze();
    status("bereit");
    $("start").disabled = false;
    $("messen").disabled = false;
  } catch (e) {
    status("Fehler: " + e.message);
    console.error(e);
  }
  if ("serviceWorker" in navigator && location.protocol === "https:") navigator.serviceWorker.register("sw.js");
}

// ------------------------------------------------------------------ Kamera
$("start").addEventListener("click", async () => {
  if (laeuft) { laeuft = false; kamera.stop(); $("start").textContent = "Kamera starten"; return; }
  try {
    const st = await kamera.start(video);
    laeuft = true;
    $("start").textContent = "Kamera stoppen";
    $("kein-bild").hidden = true;
    $("licht").hidden = !kamera.hatLicht();
    status(`Kamera ${st.width}×${st.height}`);
    schleife();
  } catch (e) { status("Kamera: " + e.message); }
});

let lichtAn = false;
$("licht").addEventListener("click", async () => {
  lichtAn = !lichtAn;
  await kamera.licht(lichtAn);
  $("licht").classList.toggle("an", lichtAn);
});

async function schleife() {
  if (!laeuft) return;
  if (video.readyState >= 2) {
    const s = Math.min(1, MAX_SEITE / Math.max(video.videoWidth, video.videoHeight));
    arbeit.width = Math.round(video.videoWidth * s);
    arbeit.height = Math.round(video.videoHeight * s);
    ctx.drawImage(video, 0, 0, arbeit.width, arbeit.height);
    await verarbeite(false);
  }
  setTimeout(schleife, 30);
}

// ------------------------------------------------------------------ Foto
$("foto").addEventListener("change", async (ev) => {
  const datei = ev.target.files[0];
  if (!datei) return;
  const bmp = await createImageBitmap(datei);
  const s = Math.min(1, MAX_SEITE / Math.max(bmp.width, bmp.height));
  arbeit.width = Math.round(bmp.width * s);
  arbeit.height = Math.round(bmp.height * s);
  ctx.drawImage(bmp, 0, 0, arbeit.width, arbeit.height);
  $("kein-bild").hidden = true;
  overlay.width = arbeit.width; overlay.height = arbeit.height;
  overlay.getContext("2d").drawImage(arbeit, 0, 0);
  await verarbeite(true);
  ev.target.value = "";
});

// ------------------------------------------------------------------ Auswerten
function wahrheitZu(e) {
  const wahl = $("code-wahl").value;
  if (wahl) return WAHRHEIT.find((w) => w.id === wahl);
  const texte = [e.netz, e.netzHart, e.zxing, e.nativ].filter(Boolean);
  return WAHRHEIT.find((w) => texte.includes(w.text)) || null;
}

function urteil(wert, wahr) {
  if (wert === undefined) return "aus";
  if (wert === null) return "nichts";
  if (!wahr) return "?";
  return wert === wahr.text ? "richtig" : "falsch";
}

function zeigeLeser(id, wert, u) {
  const el = $(id);
  el.className = u === "richtig" ? "richtig" : u === "falsch" ? "falsch" : "";
  el.textContent = wert === undefined ? "nicht verfügbar" : wert === null ? "–" : (u === "richtig" ? "✓ " : u === "falsch" ? "✗ " : "") + wert;
}

async function verarbeite(istFoto) {
  const img = ctx.getImageData(0, 0, arbeit.width, arbeit.height);
  const e = await werteAus(img, arbeit);
  const wahr = wahrheitZu(e);
  const u = { netz: urteil(e.netz, wahr), hart: urteil(e.netzHart, wahr), zxing: urteil(e.zxing, wahr), nativ: urteil(e.nativ, wahr) };
  zeigeLeser("r-netz", e.netz, u.netz);
  zeigeLeser("r-hart", e.netzHart, u.hart);
  zeigeLeser("r-zxing", e.zxing, u.zxing);
  zeigeLeser("r-nativ", e.nativ, u.nativ);
  zeichneOverlay(e, istFoto);
  zeichneNetz(e);
  const ms = Object.entries(e.ms).map(([k, v]) => `${k} ${Math.round(v)} ms`).join(" · ");
  $("detail").textContent = e.ecken
    ? `Code ${wahr ? wahr.id + " " : ""}erkannt als ${e.typ}, Maske ${e.format?.maske}, ${e.netz ? `Chase hat ${e.korrigiert} Bytes korrigiert` : "Netz konnte nicht lesen"} · ${ms}`
    : `kein QR-Code gefunden · ${ms}`;

  const zaehlen = istFoto || (messRest > 0 && e.ecken);
  if (!zaehlen) return;
  if (!wahr) { $("mess-status").textContent = "Kein Leser hat den Code erkannt: bitte oben auswählen, welcher Code es ist."; return; }
  const z = (zaehler[wahr.id] ||= { versuche: 0, netz: [0, 0], hart: [0, 0], zxing: [0, 0], nativ: [0, 0] });
  z.versuche++;
  for (const k of ["netz", "hart", "zxing", "nativ"]) {
    if (u[k] === "richtig") z[k][0]++;
    if (u[k] === "falsch") z[k][1]++;
  }
  localStorage.setItem(SPEICHER, JSON.stringify(zaehler));
  if (e.netzBild) sammlung.push({ id: wahr.id, typ: e.typ, ecken: e.ecken, urteil: u, bild: btoa(String.fromCharCode(...e.netzBild)) });
  if (!istFoto) messRest--;
  $("mess-status").textContent = istFoto ? `Foto gezählt (${wahr.id})` : messRest ? `misst … noch ${messRest}` : `fertig (${wahr.id})`;
  zeigeTabelle();
}

$("messen").addEventListener("click", () => {
  if (!laeuft) { $("mess-status").textContent = "Erst die Kamera starten (oder ein Foto laden, das zählt sofort)."; return; }
  messRest = 10;
  $("mess-status").textContent = "misst … (zählt nur Bilder, in denen ein Code gefunden wurde)";
});

// ------------------------------------------------------------------ Zeichnen
function zeichneOverlay(e, istFoto) {
  const c = overlay.getContext("2d");
  if (!istFoto) { overlay.width = arbeit.width; overlay.height = arbeit.height; c.clearRect(0, 0, overlay.width, overlay.height); }
  if (!e.ecken) return;
  c.lineWidth = Math.max(3, arbeit.width / 250);
  c.strokeStyle = e.netz ? "#3fb950" : "#f0b400";
  c.beginPath();
  e.ecken.forEach((p, i) => (i ? c.lineTo(p.x, p.y) : c.moveTo(p.x, p.y)));
  c.closePath(); c.stroke();
}

function zeichneNetz(e) {
  if (!e.netzBild) return;
  const tab = tabelle(e.typ);
  const S = tab.bild, n = tab.groesse;
  const a = $("c-sieht"); a.width = S; a.height = S;
  const ia = a.getContext("2d").createImageData(S, S);
  e.netzBild.forEach((v, i) => { ia.data.set([v, v, v, 255], i * 4); });
  a.getContext("2d").putImageData(ia, 0, 0);
  const b = $("c-liest"); b.width = n; b.height = n;
  const ib = b.getContext("2d").createImageData(n, n);
  e.netzWeich.forEach((v, i) => {
    const p = 1 / (1 + Math.exp(-v));                 // Wahrscheinlichkeit "dunkel"
    const g = Math.round(255 * (1 - p));
    ib.data.set([g, g, g, 255], i * 4);
  });
  b.getContext("2d").putImageData(ib, 0, 0);
}

function zeigeTabelle() {
  const tb = document.querySelector("#tabelle tbody");
  tb.innerHTML = "";
  const zelle = (z, k) => `${z[k][0]}/${z.versuche}${z[k][1] ? ` <b class="falsch">(${z[k][1]})</b>` : ""}`;
  for (const w of WAHRHEIT) {
    const z = zaehler[w.id];
    if (!z) continue;
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${w.id} ${w.titel}</td><td>${z.versuche}</td><td>${zelle(z, "netz")}</td><td>${zelle(z, "hart")}</td><td>${zelle(z, "zxing")}</td><td>${zelle(z, "nativ")}</td>`;
    tb.append(tr);
  }
}

$("zuruecksetzen").addEventListener("click", () => {
  zaehler = {}; sammlung = [];
  localStorage.removeItem(SPEICHER);
  zeigeTabelle();
});

$("herunterladen").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify({ erstellt: new Date().toISOString(), messungen: sammlung })], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `qr-netz-messbilder-${Date.now()}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
});

init();
