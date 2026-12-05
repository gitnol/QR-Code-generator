/* Kamera: uebernommen aus scanliste (js/camera.js), gekuerzt. */
export const kamera = {
  stream: null,
  track: null,
  caps: {},

  async start(video) {
    this.stop();
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 }, height: { ideal: 1080 } },
      audio: false,
    });
    video.srcObject = this.stream;
    await video.play();
    this.track = this.stream.getVideoTracks()[0];
    try { this.caps = this.track.getCapabilities ? this.track.getCapabilities() : {}; } catch { this.caps = {}; }
    try {
      if (Array.isArray(this.caps.focusMode) && this.caps.focusMode.includes("continuous")) {
        await this.track.applyConstraints({ advanced: [{ focusMode: "continuous" }] });
      }
    } catch { /* nicht jedes Geraet kann das */ }
    return this.track.getSettings ? this.track.getSettings() : {};
  },

  stop() {
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    this.stream = null; this.track = null; this.caps = {};
  },

  hatLicht() { return !!this.caps.torch; },
  async licht(an) { if (this.track) await this.track.applyConstraints({ advanced: [{ torch: an }] }); },
};
