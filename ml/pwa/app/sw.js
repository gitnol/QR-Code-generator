/* Service Worker (Muster aus scanliste, vereinfacht): eigene Dateien offline vorhalten.
 * Bei jeder Aenderung an der App CACHE hochzaehlen, sonst sieht das Handy die alte Fassung. */
const CACHE = "qr-netz-test-1";
const DATEIEN = [
  "./", "./index.html", "./testkarte.html", "./manifest.webmanifest", "./icon.svg", "./icon-180.png", "./css/app.css",
  "./js/main.js", "./js/kamera.js", "./js/leser.js", "./js/entzerren.js", "./js/netz.js", "./js/qr.js", "./js/rs.js", "./js/wahrheit.js",
  "./modelle/v1L.onnx", "./modelle/v1L.json", "./modelle/v3Q.onnx", "./modelle/v3Q.json",
  "./vendor/zxing-wasm/share.js", "./vendor/zxing-wasm/reader/index.js", "./vendor/zxing-wasm/reader/zxing_reader.wasm",
];

self.addEventListener("install", (e) => e.waitUntil(caches.open(CACHE).then((c) => c.addAll(DATEIEN))));
self.addEventListener("activate", (e) => e.waitUntil(
  caches.keys().then((k) => Promise.all(k.filter((x) => x !== CACHE).map((x) => caches.delete(x)))).then(() => self.clients.claim())));
self.addEventListener("fetch", (e) => {
  if (e.request.method !== "GET") return;
  const url = new URL(e.request.url);
  if (url.origin === self.location.origin) {
    e.respondWith(caches.match(e.request, { ignoreSearch: true }).then((t) => t || fetch(e.request)));
  } else if (url.hostname === "cdn.jsdelivr.net") {       // onnxruntime-web: nach dem ersten Laden auch offline
    e.respondWith(caches.open(CACHE).then(async (c) => {
      const t = await c.match(e.request);
      if (t) return t;
      const r = await fetch(e.request);
      if (r.ok) c.put(e.request, r.clone());
      return r;
    }));
  }
});
