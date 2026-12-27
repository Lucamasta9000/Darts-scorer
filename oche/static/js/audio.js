const STORAGE_KEY = "oche-sound";

export function isSoundEnabled() {
  try {
    return localStorage.getItem(STORAGE_KEY) === "on";
  } catch (_err) {
    return false;
  }
}

export function setSoundEnabled(enabled) {
  try {
    localStorage.setItem(STORAGE_KEY, enabled ? "on" : "off");
  } catch (_err) {
    // Ignore storage errors in private mode
  }
}

let audioCtx = null;

function ensureCtx() {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return null;
  if (!audioCtx) audioCtx = new Ctx();
  if (audioCtx.state === "suspended") {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}

function tone(freq, duration, delay = 0, type = "sine", gainPeak = 0.08) {
  const ctx = ensureCtx();
  if (!ctx) return;
  const now = ctx.currentTime + delay;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freq, now);
  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.exponentialRampToValueAtTime(gainPeak, now + 0.015);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start(now);
  osc.stop(now + duration + 0.02);
}

export function playCue(kind) {
  if (!isSoundEnabled()) return;
  if (kind === "dart") {
    tone(520, 0.07, 0, "triangle", 0.06);
  } else if (kind === "bust") {
    tone(220, 0.16, 0, "sawtooth", 0.045);
    tone(165, 0.22, 0.11, "sawtooth", 0.04);
  } else if (kind === "180") {
    tone(523.25, 0.14, 0, "triangle", 0.07);
    tone(659.25, 0.14, 0.09, "triangle", 0.07);
    tone(783.99, 0.26, 0.18, "triangle", 0.08);
  } else if (kind === "win") {
    tone(523.25, 0.16, 0, "sine", 0.08);
    tone(659.25, 0.16, 0.11, "sine", 0.08);
    tone(783.99, 0.18, 0.22, "sine", 0.08);
    tone(1046.5, 0.36, 0.34, "sine", 0.09);
  }
}
