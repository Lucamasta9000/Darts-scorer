import { getJSON, postJSON } from "./api.js";
import {
  bindSwitch,
  initSeg,
  initThemeToggle,
  isSwitchOn,
  setSwitch,
  showToast,
} from "./ui.js";

const HANDLE_LABELS = ["Top · D20", "Right · D6", "Bottom · D3", "Left · D11"];
const DOUBLE_OUTER_R = 170.0;
const RADII_MM = [170.0, 162.0, 107.0, 99.0, 15.9, 6.35];
const TARGETS_MM = [
  [0, DOUBLE_OUTER_R],
  [DOUBLE_OUTER_R, 0],
  [0, -DOUBLE_OUTER_R],
  [-DOUBLE_OUTER_R, 0],
];

let pointsPx = [];
let imgW = 0;
let imgH = 0;
let draggingIdx = null;
let pendingCal = null;

function updateStaleBanner(stale, notice) {
  const banner = document.getElementById("cal-stale-banner");
  const text = document.getElementById("cal-stale-banner-text");
  if (!banner || !text) return;
  const show = Boolean(stale || notice);
  banner.classList.toggle("is-hidden", !show);
  if (show) {
    text.textContent = notice || "Calibration needs updating for the current camera or resolution.";
  }
}

function applyPendingCalibration() {
  if (!imgW || !imgH) return;
  if (!pendingCal) {
    if (pointsPx.length !== 4) {
      pointsPx = defaultHandlesForSize(imgW, imgH);
    }
    syncHandles();
    return;
  }

  const { points, calW, calH, stale, notice } = pendingCal;
  pendingCal = null;
  let effectiveNotice = notice || "";

  if (points && points.length === 4 && calW > 0 && calH > 0) {
    const calAR = calW / calH;
    const imgAR = imgW / imgH;
    if (stale || Math.abs(calAR - imgAR) > 0.05) {
      pointsPx = defaultHandlesForSize(imgW, imgH);
      if (!effectiveNotice) {
        effectiveNotice = "Camera or aspect ratio changed. Please reposition handles and save calibration.";
      }
      updateStaleBanner(true, effectiveNotice);
    } else {
      const sx = imgW / calW;
      const sy = imgH / calH;
      pointsPx = points.map(([x, y]) => ({ x: x * sx, y: y * sy }));
      updateStaleBanner(stale, effectiveNotice);
    }
  } else {
    pointsPx = defaultHandlesForSize(imgW, imgH);
    updateStaleBanner(stale, effectiveNotice);
  }
  syncHandles();
}

// Solve 8x8 linear system for exact 3x3 homography (board mm -> image px)
function solveLinear8(A, b) {
  const n = 8;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col += 1) {
    let pivot = col;
    for (let r = col + 1; r < n; r += 1) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-10) return null;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const div = M[col][col];
    for (let c = col; c <= n; c += 1) M[col][c] /= div;
    for (let r = 0; r < n; r += 1) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let c = col; c <= n; c += 1) M[r][c] -= factor * M[col][c];
    }
  }
  return M.map((row) => row[n]);
}

function computeHomographyMmToPx(ptsPx) {
  const A = [];
  const b = [];
  for (let i = 0; i < 4; i += 1) {
    const [x, y] = TARGETS_MM[i];
    const [u, v] = [ptsPx[i].x, ptsPx[i].y];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }
  const h = solveLinear8(A, b);
  return h ? [...h, 1.0] : null;
}

function project(H, x, y) {
  const denom = H[6] * x + H[7] * y + H[8];
  if (Math.abs(denom) < 1e-8) return null;
  return [(H[0] * x + H[1] * y + H[2]) / denom, (H[3] * x + H[4] * y + H[5]) / denom];
}

function renderWireframe() {
  const svg = document.getElementById("cal-wireframe-svg");
  if (!svg || !imgW || !imgH) return;
  svg.setAttribute("viewBox", `0 0 ${imgW} ${imgH}`);
  if (pointsPx.length < 4) {
    svg.innerHTML = "";
    return;
  }
  const H = computeHomographyMmToPx(pointsPx);
  if (!H) {
    svg.innerHTML = "";
    return;
  }
  let html = "";
  RADII_MM.forEach((r, idx) => {
    const pts = [];
    for (let i = 0; i < 72; i += 1) {
      const a = (2 * Math.PI * i) / 72;
      const p = project(H, r * Math.sin(a), r * Math.cos(a));
      if (p) pts.push(`${p[0].toFixed(1)},${p[1].toFixed(1)}`);
    }
    const stroke = idx === 0 ? "#30D158" : "#0A84FF";
    const width = idx === 0 ? 2.2 : 1.2;
    html += `<polygon points="${pts.join(" ")}" fill="none" stroke="${stroke}" stroke-width="${width}" opacity="0.9"/>`;
  });
  for (let i = 0; i < 20; i += 1) {
    const a = ((i * 18 - 9) * Math.PI) / 180;
    const p0 = project(H, 15.9 * Math.sin(a), 15.9 * Math.cos(a));
    const p1 = project(H, DOUBLE_OUTER_R * Math.sin(a), DOUBLE_OUTER_R * Math.cos(a));
    if (p0 && p1) {
      html += `<line x1="${p0[0].toFixed(1)}" y1="${p0[1].toFixed(1)}" x2="${p1[0].toFixed(1)}" y2="${p1[1].toFixed(1)}" stroke="#FFFFFF" stroke-width="0.9" opacity="0.55"/>`;
    }
  }
  svg.innerHTML = html;
}

function updateLoupe(px, py) {
  const img = document.getElementById("cal-snapshot");
  const loupe = document.getElementById("cal-loupe");
  const canvas = document.getElementById("cal-loupe-canvas");
  const readout = document.getElementById("cal-loupe-coords");
  if (!img || !img.naturalWidth || !img.naturalHeight || !loupe || !canvas) return;

  loupe.classList.add("show");
  loupe.classList.toggle("flip-left", px > imgW * 0.55 && py > imgH * 0.55);
  loupe.classList.toggle("flip-top", py > imgH * 0.68 && px > imgW * 0.5);

  const ctx = canvas.getContext("2d");
  const size = canvas.width;
  const cropRadius = 24;
  const cropSize = cropRadius * 2;
  const sw = Math.min(cropSize, img.naturalWidth);
  const sh = Math.min(cropSize, img.naturalHeight);
  const sx = Math.max(0, Math.min(img.naturalWidth - sw, px - sw / 2));
  const sy = Math.max(0, Math.min(img.naturalHeight - sh, py - sh / 2));

  ctx.clearRect(0, 0, size, size);
  ctx.fillStyle = "#141618";
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, size, size);

  // Reticle follows the actual handle position inside the clamped crop window
  const rx = ((px - sx) / sw) * size;
  const ry = ((py - sy) / sh) * size;
  ctx.strokeStyle = "rgba(255,255,255,0.85)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(rx, 0);
  ctx.lineTo(rx, size);
  ctx.moveTo(0, ry);
  ctx.lineTo(size, ry);
  ctx.stroke();

  if (readout) readout.textContent = `${Math.round(px)}, ${Math.round(py)}`;
}

function hideLoupe() {
  const loupe = document.getElementById("cal-loupe");
  if (loupe) loupe.classList.remove("show");
}

function syncHandles() {
  const layer = document.getElementById("cal-handles-layer");
  const saveBtn = document.getElementById("cal-save-btn");
  if (!layer || !imgW || !imgH) return;

  layer.innerHTML = "";
  pointsPx.forEach((pt, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "cal-handle";
    btn.style.left = `${(pt.x / imgW) * 100}%`;
    btn.style.top = `${(pt.y / imgH) * 100}%`;
    btn.setAttribute("aria-label", `${HANDLE_LABELS[idx]} calibration handle`);
    const tag = document.createElement("span");
    tag.textContent = HANDLE_LABELS[idx];
    btn.appendChild(tag);

    const endDrag = () => {
      draggingIdx = null;
      hideLoupe();
    };

    btn.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      e.stopPropagation();
      draggingIdx = idx;
      btn.setPointerCapture(e.pointerId);
      updateLoupe(pointsPx[idx].x, pointsPx[idx].y);
    });
    btn.addEventListener("pointermove", (e) => {
      if (draggingIdx !== idx) return;
      const img = document.getElementById("cal-snapshot");
      const rect = img.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) return;
      const x = Math.max(0, Math.min(imgW, ((e.clientX - rect.left) / rect.width) * imgW));
      const y = Math.max(0, Math.min(imgH, ((e.clientY - rect.top) / rect.height) * imgH));
      pointsPx[idx] = { x, y };
      btn.style.left = `${(x / imgW) * 100}%`;
      btn.style.top = `${(y / imgH) * 100}%`;
      renderWireframe();
      updateLoupe(x, y);
    });
    btn.addEventListener("pointerup", endDrag);
    btn.addEventListener("pointercancel", endDrag);
    btn.addEventListener("lostpointercapture", endDrag);
    btn.addEventListener("blur", hideLoupe);

    btn.addEventListener("keydown", (e) => {
      const step = e.shiftKey ? 5 : 1;
      if (e.key === "ArrowLeft") pointsPx[idx].x = Math.max(0, pointsPx[idx].x - step);
      else if (e.key === "ArrowRight") pointsPx[idx].x = Math.min(imgW, pointsPx[idx].x + step);
      else if (e.key === "ArrowUp") pointsPx[idx].y = Math.max(0, pointsPx[idx].y - step);
      else if (e.key === "ArrowDown") pointsPx[idx].y = Math.min(imgH, pointsPx[idx].y + step);
      else return;
      e.preventDefault();
      btn.style.left = `${(pointsPx[idx].x / imgW) * 100}%`;
      btn.style.top = `${(pointsPx[idx].y / imgH) * 100}%`;
      renderWireframe();
      updateLoupe(pointsPx[idx].x, pointsPx[idx].y);
    });

    layer.appendChild(btn);
  });

  if (saveBtn) saveBtn.disabled = !(pointsPx.length === 4 && imgW > 0 && imgH > 0);
  renderWireframe();
}

function defaultHandlesForSize(w, h) {
  const r = Math.min(w, h) * 0.354;
  return [
    { x: w / 2, y: h / 2 - r },
    { x: w / 2 + r, y: h / 2 },
    { x: w / 2, y: h / 2 + r },
    { x: w / 2 - r, y: h / 2 },
  ];
}

function refreshSnapshot() {
  const img = document.getElementById("cal-snapshot");
  if (!img) return;
  img.src = `/snapshot.jpg?t=${Date.now()}`;
}

async function scanCameras(activeHint = null) {
  try {
    const data = await getJSON("/api/cameras");
    const sel = document.getElementById("cam-select");
    if (!sel) return;
    sel.innerHTML = "";
    data.cameras.forEach((cam) => {
      const opt = document.createElement("option");
      opt.value = String(cam.index);
      opt.textContent = cam.active ? `${cam.name} (Active)` : cam.name;
      if (cam.active || (activeHint !== null && cam.index === activeHint)) {
        opt.selected = true;
      }
      sel.appendChild(opt);
    });
  } catch (err) {
    showToast(err.message || "Could not scan cameras");
  }
}

async function loadInitialStateAndSettings() {
  try {
    const [st, cfg] = await Promise.all([getJSON("/api/state"), getJSON("/api/settings")]);
    const s = cfg.settings;
    const resSel = document.getElementById("res-select");
    if (resSel) {
      const val = `${s.frame_width}x${s.frame_height}`;
      if (!Array.from(resSel.options).some((o) => o.value === val)) {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = `${s.frame_width} x ${s.frame_height}`;
        resSel.appendChild(opt);
      }
      resSel.value = val;
    }
    setSwitch(document.getElementById("sw-color-diff"), s.use_color_diff);
    setSwitch(document.getElementById("sw-exposure-norm"), s.use_exposure_norm);
    setSwitch(document.getElementById("sw-roi-mask"), s.use_roi_mask);
    setSwitch(document.getElementById("sw-pca-tip"), s.use_pca_tip);
    setSwitch(document.getElementById("sw-shadow-filter"), s.use_shadow_filter);

    const rngT = document.getElementById("rng-threshold");
    const valT = document.getElementById("val-threshold");
    if (rngT && valT) { rngT.value = String(s.motion_threshold); valT.textContent = String(s.motion_threshold); }

    const rngS = document.getElementById("rng-settle");
    const valS = document.getElementById("val-settle");
    if (rngS && valS) { rngS.value = String(s.settle_ms); valS.textContent = String(s.settle_ms); }

    pendingCal = {
      points: st.calibration_points_px || null,
      calW: st.calibrated_width || 0,
      calH: st.calibrated_height || 0,
      stale: Boolean(st.calibration_stale),
      notice: st.calibration_notice || "",
    };
    updateStaleBanner(pendingCal.stale, pendingCal.notice);
    if (imgW > 0 && imgH > 0) {
      applyPendingCalibration();
    }

    await scanCameras(s.camera_index);
  } catch (err) {
    showToast(err.message || "Could not load settings");
  }
}

function handleSnapshotLoaded() {
  const img = document.getElementById("cal-snapshot");
  const placeholder = document.getElementById("cal-placeholder");
  if (!img || !img.naturalWidth || !img.naturalHeight) return;
  imgW = img.naturalWidth;
  imgH = img.naturalHeight;
  if (placeholder) placeholder.classList.add("is-hidden");
  applyPendingCalibration();
}

function initPage() {
  initThemeToggle();
  initSeg("nav-seg");

  ["sw-color-diff", "sw-exposure-norm", "sw-roi-mask", "sw-pca-tip", "sw-shadow-filter"].forEach((id) => {
    bindSwitch(document.getElementById(id));
  });

  const rngT = document.getElementById("rng-threshold");
  const valT = document.getElementById("val-threshold");
  if (rngT && valT) rngT.addEventListener("input", () => { valT.textContent = rngT.value; });

  const rngS = document.getElementById("rng-settle");
  const valS = document.getElementById("val-settle");
  if (rngS && valS) rngS.addEventListener("input", () => { valS.textContent = rngS.value; });

  const img = document.getElementById("cal-snapshot");
  const placeholder = document.getElementById("cal-placeholder");
  img.addEventListener("load", handleSnapshotLoaded);
  img.addEventListener("error", () => {
    imgW = 0;
    imgH = 0;
    pointsPx = [];
    hideLoupe();
    const layer = document.getElementById("cal-handles-layer");
    const svg = document.getElementById("cal-wireframe-svg");
    if (layer) layer.innerHTML = "";
    if (svg) svg.innerHTML = "";
    placeholder.classList.remove("is-hidden");
    document.getElementById("cal-save-btn").disabled = true;
  });
  if (img.complete && img.naturalWidth > 0) {
    handleSnapshotLoaded();
  }

  // Allow clicking empty image spots to place points sequentially when reset
  img.addEventListener("click", (e) => {
    if (!img.naturalWidth || pointsPx.length >= 4) return;
    const rect = img.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;
    const x = Math.max(0, Math.min(imgW, ((e.clientX - rect.left) / rect.width) * imgW));
    const y = Math.max(0, Math.min(imgH, ((e.clientY - rect.top) / rect.height) * imgH));
    pointsPx.push({ x, y });
    syncHandles();
  });

  document.getElementById("cal-reset-btn").addEventListener("click", () => {
    if (!imgW || !imgH) return;
    pointsPx = [];
    syncHandles();
    showToast("Click Top (D20), Right (D6), Bottom (D3), Left (D11)");
  });
  document.getElementById("cal-refresh-btn").addEventListener("click", refreshSnapshot);
  document.getElementById("cal-retry-cam-btn").addEventListener("click", async () => {
    try {
      const res = await postJSON("/api/camera/retry");
      if (res.ok) { showToast("Camera connected"); refreshSnapshot(); }
      else showToast(res.error || "Camera unavailable");
    } catch (err) {
      showToast(err.message);
    }
  });

  document.getElementById("cal-save-btn").addEventListener("click", async () => {
    if (pointsPx.length !== 4 || !imgW || !imgH) {
      showToast("Place all 4 handles on the board first");
      return;
    }
    try {
      const res = await postJSON("/api/calibrate", { points: pointsPx, width: imgW, height: imgH });
      const st = res && res.state;
      updateStaleBanner(Boolean(st && st.calibration_stale), (st && st.calibration_notice) || "");
      showToast("Calibration saved");
    } catch (err) {
      showToast(err.message || "Invalid calibration points");
    }
  });

  document.getElementById("scan-cams-btn").addEventListener("click", async () => {
    await scanCameras();
    showToast("Camera list updated");
  });

  document.getElementById("switch-cam-btn").addEventListener("click", async () => {
    const idx = Number(document.getElementById("cam-select").value);
    try {
      const res = await postJSON("/api/camera", { index: idx });
      if (res.ok) {
        const st = res.state || {};
        pendingCal = {
          points: st.calibration_points_px || null,
          calW: st.calibrated_width || 0,
          calH: st.calibrated_height || 0,
          stale: Boolean(st.calibration_stale),
          notice: st.calibration_notice || "",
        };
        pointsPx = [];
        updateStaleBanner(pendingCal.stale, pendingCal.notice);
        showToast(st.calibration_notice ? `Camera switched — ${st.calibration_notice}` : "Camera switched");
        window.setTimeout(refreshSnapshot, 300);
      } else {
        showToast(res.error || "Could not open selected camera");
      }
    } catch (err) {
      showToast(err.message);
    }
  });

  document.getElementById("apply-settings-btn").addEventListener("click", async () => {
    const [fw, fh] = document.getElementById("res-select").value.split("x").map(Number);
    try {
      const res = await postJSON("/api/settings", {
        frame_width: fw,
        frame_height: fh,
        motion_threshold: Number(document.getElementById("rng-threshold").value),
        settle_ms: Number(document.getElementById("rng-settle").value),
        use_color_diff: isSwitchOn(document.getElementById("sw-color-diff")),
        use_exposure_norm: isSwitchOn(document.getElementById("sw-exposure-norm")),
        use_roi_mask: isSwitchOn(document.getElementById("sw-roi-mask")),
        use_pca_tip: isSwitchOn(document.getElementById("sw-pca-tip")),
        use_shadow_filter: isSwitchOn(document.getElementById("sw-shadow-filter")),
      });
      const st = res.state || {};
      pendingCal = {
        points: st.calibration_points_px || null,
        calW: st.calibrated_width || 0,
        calH: st.calibrated_height || 0,
        stale: Boolean(st.calibration_stale),
        notice: st.calibration_notice || "",
      };
      pointsPx = [];
      updateStaleBanner(pendingCal.stale, pendingCal.notice);
      const notice = st.calibration_notice;
      showToast(notice ? `Settings applied — ${notice}` : "Settings applied");
      window.setTimeout(refreshSnapshot, 250);
    } catch (err) {
      showToast(err.message || "Could not apply settings");
    }
  });

  loadInitialStateAndSettings();
}

initPage();
