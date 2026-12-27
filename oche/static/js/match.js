import { createLiveConnection, getJSON, postJSON } from "./api.js";
import { isSoundEnabled, playCue, setSoundEnabled } from "./audio.js";
import {
  bindSheetClosers,
  bindSwitch,
  closeSheet,
  escapeHtml,
  initSeg,
  initThemeToggle,
  isSwitchOn,
  openSheet,
  setSegActive,
  setSwitch,
  showToast,
  syncSeg,
} from "./ui.js";

const BLANK_GIF = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==";
const SOUND_OFF_SVG =
  '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/>';
const SOUND_ON_SVG =
  '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/>';

const state = {
  app: null,
  viewMode: window.location.hash === "#tv" ? "tv" : "match",
  mult: 1,
  modalMult: 1,
  newGameScore: 501,
  editingDartId: null,
  snapReady: false,
  wireframeOn: false,
  maskOn: false,
  keypadOpen: true,
  mobileCamOpen: false,
  inFlight: false,
  dartQueue: [],
  dartFlushing: false,
  lastHistoryKey: "",
  prevDartCount: 0,
  prevStatus: null,
  prevScores: [],
  activeFeedUrl: "",
};

const isNarrow = () => window.matchMedia("(max-width: 940px)").matches;

async function flushDartQueue() {
  if (state.dartFlushing || state.inFlight) return;
  if (!state.dartQueue.length) return;
  state.dartFlushing = true;
  state.inFlight = true;
  try {
    while (state.dartQueue.length) {
      const payload = state.dartQueue.shift();
      try {
        const res = await postJSON("/api/manual_dart", payload);
        if (res && res.state) {
          applyState(res.state);
        }
      } catch (err) {
        state.dartQueue.length = 0;
        showToast(err.message || "Action failed");
        break;
      }
    }
  } finally {
    state.inFlight = false;
    state.dartFlushing = false;
  }
}

function enqueueManualDart(payload) {
  if (state.dartQueue.length >= 3) return;
  state.dartQueue.push(payload);
  setMult(1);
  flushDartQueue();
}

async function runAction(fn, { quiet = false } = {}) {
  if (state.inFlight) return;
  state.inFlight = true;
  try {
    const res = await fn();
    if (res && res.state) {
      applyState(res.state);
    }
    return res;
  } catch (err) {
    if (!quiet) showToast(err.message || "Action failed");
  } finally {
    state.inFlight = false;
    if (state.dartQueue.length) {
      flushDartQueue();
    }
  }
}

// Single MJPEG stream per tab; detach whenever hidden, in TV mode, collapsed on phone, or offline.
function syncVideoFeed() {
  const img = document.getElementById("live-feed");
  const placeholder = document.getElementById("cam-placeholder");
  const placeholderText = document.getElementById("cam-placeholder-text");
  if (!img || !placeholder) return;

  const camConnected = Boolean(state.app && state.app.camera_connected);
  const camError = state.app && state.app.camera_error;
  const shouldShowPlaceholder = !camConnected;
  placeholder.classList.toggle("is-hidden", !shouldShowPlaceholder);
  if (shouldShowPlaceholder && placeholderText) {
    placeholderText.textContent = camError || "Camera offline. Manual scoring is active.";
  }

  const feedVisible =
    state.viewMode === "match" &&
    Boolean(state.app && state.app.game) &&
    camConnected &&
    !document.hidden &&
    (!isNarrow() || state.mobileCamOpen);

  if (!feedVisible) {
    if (state.activeFeedUrl !== "") {
      img.src = BLANK_GIF;
      state.activeFeedUrl = "";
    }
    return;
  }

  const targetUrl = `/video_feed?wireframe=${state.wireframeOn ? 1 : 0}&mask=${state.maskOn ? 1 : 0}`;
  if (state.activeFeedUrl !== targetUrl) {
    img.src = targetUrl;
    state.activeFeedUrl = targetUrl;
  }
}

function setMult(m) {
  state.mult = m;
  setSegActive("mult-seg", (b) => Number(b.dataset.mult) === m);
}

function setModalMult(m) {
  state.modalMult = m;
  setSegActive("modal-mult-seg", (b) => Number(b.dataset.mult) === m);
}

function formatCode(num, mult) {
  if (mult === 2) return `D${num}`;
  if (mult === 3) return `T${num}`;
  return String(num);
}

function buildKeypads() {
  const mainGrid = document.getElementById("num-grid");
  const modalGrid = document.getElementById("modal-num-grid");
  if (mainGrid) {
    mainGrid.innerHTML = Array.from({ length: 20 }, (_, i) => {
      const n = i + 1;
      return `<button type="button" class="key-btn" data-num="${n}">${n}</button>`;
    }).join("");
    mainGrid.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-num]");
      if (!btn) return;
      const n = Number(btn.dataset.num);
      const label = formatCode(n, state.mult);
      const points = n * state.mult;
      runAction(() => postJSON("/api/manual_dart", { label, points })).then((res) => {
        if (res) setMult(1);
      });
    });
  }

  document.querySelectorAll("[data-special-label]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const label = btn.dataset.specialLabel;
      runAction(() => postJSON("/api/manual_dart", { label })).then((res) => {
        if (res) setMult(1);
      });
    });
  });

  if (modalGrid) {
    modalGrid.innerHTML = Array.from({ length: 20 }, (_, i) => {
      const n = i + 1;
      return `<button type="button" class="key-btn" data-modal-num="${n}">${n}</button>`;
    }).join("");
    modalGrid.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-modal-num]");
      if (!btn || state.editingDartId === null) return;
      const n = Number(btn.dataset.modalNum);
      const label = formatCode(n, state.modalMult);
      const points = n * state.modalMult;
      runAction(() => postJSON("/api/correct_dart", { id: state.editingDartId, label, points })).then((res) => {
        if (res) {
          closeSheet("correct-sheet");
          showToast(`Updated to ${label}`);
        }
      });
    });
  }

  document.querySelectorAll("[data-modal-special]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.editingDartId === null) return;
      const label = btn.dataset.modalSpecial;
      runAction(() => postJSON("/api/correct_dart", { id: state.editingDartId, label })).then((res) => {
        if (res) {
          closeSheet("correct-sheet");
          showToast(`Updated to ${label === "BULL" ? "Bull" : label === "MISS" ? "Miss" : label}`);
        }
      });
    });
  });
}

function renderPlayerInputs(names) {
  const wrap = document.getElementById("player-inputs");
  if (!wrap) return;
  const list = names && names.length ? names : ["Player 1", "Player 2"];
  wrap.innerHTML = "";
  list.slice(0, 8).forEach((name, idx) => addPlayerInputRow(wrap, name, idx));
}

function addPlayerInputRow(wrap, value = "", idx = null) {
  const count = wrap.children.length;
  if (count >= 8) {
    showToast("Maximum of 8 players");
    return;
  }
  const n = idx !== null ? idx + 1 : count + 1;
  const row = document.createElement("div");
  row.className = "player-input-row";
  const input = document.createElement("input");
  input.type = "text";
  input.className = "field-input p-name-input";
  input.maxLength = 40;
  input.placeholder = `Player ${n}`;
  input.value = value || `Player ${n}`;

  const removeBtn = document.createElement("button");
  removeBtn.type = "button";
  removeBtn.className = "btn ghost sm";
  removeBtn.textContent = "Remove";
  removeBtn.addEventListener("click", () => {
    if (wrap.children.length <= 1) {
      showToast("At least one player is required");
      return;
    }
    row.remove();
  });

  row.appendChild(input);
  row.appendChild(removeBtn);
  wrap.appendChild(row);
}

function openNewGame() {
  const current = state.app && state.app.game;
  const names = current ? current.players.map((p) => p.name) : ["Player 1", "Player 2"];
  renderPlayerInputs(names);
  state.newGameScore = current ? ( [301, 501, 701].includes(current.start_score) ? current.start_score : 501 ) : 501;
  setSegActive("ng-score-seg", (b) => Number(b.dataset.score) === state.newGameScore);
  setSwitch(document.getElementById("ng-double-out"), current ? current.double_out : true);
  openSheet("new-game-sheet");
}

function displayCode(code) {
  if (code === "BULL") return "Bull";
  if (code === "MISS") return "Miss";
  return code;
}

function openCorrectSheet(dart) {
  if (!dart || dart.id === null || dart.id === undefined) return;
  state.editingDartId = dart.id;
  state.snapReady = false;
  document.getElementById("correct-title").textContent = `Edit ${displayCode(dart.code)}`;
  setModalMult(1);

  const snapTabBtn = document.querySelector('#correct-seg button[data-tab="snap"]');
  if (snapTabBtn) {
    snapTabBtn.disabled = !dart.has_snapshot;
  }

  const img = document.getElementById("correct-img");
  const snapTab = dart.has_snapshot ? "snap" : "manual";
  if (dart.has_snapshot && img) {
    img.src = `/api/dart_image/${dart.id}?t=${Date.now()}`;
  } else if (img) {
    img.src = BLANK_GIF;
  }
  switchCorrectTab(snapTab);
  openSheet("correct-sheet");
}

function switchCorrectTab(tab) {
  const snapTabBtn = document.querySelector('#correct-seg button[data-tab="snap"]');
  const targetTab = tab === "snap" && snapTabBtn && snapTabBtn.disabled ? "manual" : tab;
  setSegActive("correct-seg", (b) => b.dataset.tab === targetTab);
  document.getElementById("correct-snap-pane").classList.toggle("is-hidden", targetTab !== "snap");
  document.getElementById("correct-manual-pane").classList.toggle("is-hidden", targetTab !== "manual");
  requestAnimationFrame(() => syncSeg(document.getElementById("modal-mult-seg")));
}

function renderTurnTiles(container, game, { interactive = false, animateNewIdx = -1 } = {}) {
  const darts = game.current_turn_darts || [];
  let html = "";
  for (let i = 0; i < 3; i += 1) {
    const d = darts[i];
    if (d) {
      const enter = i === animateNewIdx ? " dart-enter" : "";
      if (interactive) {
        html += `<button type="button" class="dart-tile filled${enter}" data-dart-idx="${i}">
          <span class="dart-code">${escapeHtml(displayCode(d.code))}</span>
          <span class="dart-pts">${d.points}</span>
        </button>`;
      } else {
        html += `<div class="dart-tile filled" style="height:86px; background:var(--surface-2); border-color:transparent; color:var(--ink);">
          <span class="dart-code" style="font-size:26px;">${escapeHtml(displayCode(d.code))}</span>
          <span class="dart-pts">${d.points}</span>
        </div>`;
      }
    } else {
      const style = interactive ? "" : ' style="height:86px;"';
      html += `<div class="dart-tile empty"${style}><span>${i + 1}</span></div>`;
    }
  }
  const status = game.turn_status;
  const sumCls = status === "bust" ? " bust" : status === "win" ? " win" : "";
  const sumVal = status === "bust" ? "Bust" : game.current_turn_total;
  html += `<div class="visit-sum"><span class="visit-sum-label">Visit</span><span class="visit-sum-val${sumCls}">${escapeHtml(sumVal)}</span></div>`;
  container.innerHTML = html;

  if (interactive) {
    container.querySelectorAll("button[data-dart-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.dartIdx);
        openCorrectSheet(darts[idx]);
      });
    });
  }
}

function applyState(data) {
  state.app = data;
  const g = data.game;

  // Banners
  const calBanner = document.getElementById("cal-banner");
  const calBannerText = document.getElementById("cal-banner-text");
  const needsCal = !data.calibrated || data.calibration_stale || Boolean(data.calibration_notice);
  if (calBanner && calBannerText) {
    calBanner.classList.toggle("is-hidden", !needsCal || !data.camera_connected);
    if (data.calibration_stale || data.calibration_notice) {
      calBannerText.textContent = data.calibration_notice || "Board calibration needs updating.";
    } else {
      calBannerText.textContent = "Board calibration is needed for automatic camera scoring.";
    }
  }

  const camBanner = document.getElementById("cam-banner");
  const camBannerText = document.getElementById("cam-banner-text");
  if (camBanner && camBannerText) {
    const showCamErr = Boolean(data.camera_error) || !data.camera_connected;
    camBanner.classList.toggle("is-hidden", !showCamErr);
    camBannerText.textContent = data.camera_error || "No camera detected. Manual entry works as usual.";
  }

  // Format pill
  const formatPill = document.getElementById("format-pill");
  if (formatPill) {
    if (g) {
      formatPill.textContent = `${g.start_score} ${g.double_out ? "Double out" : "Straight out"}`;
      formatPill.classList.remove("is-hidden");
    } else {
      formatPill.classList.add("is-hidden");
    }
  }

  // Demo throw button visibility
  const demoBtn = document.getElementById("demo-throw-btn");
  if (demoBtn) {
    demoBtn.classList.toggle("is-hidden", !data.demo_mode);
  }

  // Pause dock button
  const pauseBtn = document.getElementById("pause-btn");
  if (pauseBtn) {
    pauseBtn.textContent = data.user_paused ? "Resume" : "Pause";
    pauseBtn.classList.toggle("on", Boolean(data.user_paused));
  }

  // Camera status pill
  const camDot = document.getElementById("cam-status-dot");
  const camText = document.getElementById("cam-status-text");
  const detState = data.detector_state || "IDLE";
  if (camDot && camText) {
    camDot.className = "dot";
    if (!data.camera_connected) {
      camDot.classList.add("red");
      camText.textContent = "Offline";
    } else if (g && g.finished) {
      camText.textContent = "Complete";
    } else if (g && g.turn_status === "bust") {
      camDot.classList.add("red");
      camText.textContent = "Pull darts";
    } else if (g && (g.turn_status === "review" || g.turn_status === "win")) {
      camDot.classList.add("amber");
      camText.textContent = g.turn_status === "win" ? "Confirm win" : "Pull darts";
    } else if (detState === "PAUSED") {
      camDot.classList.add("amber");
      camText.textContent = "Paused";
    } else if (detState === "SETTLING") {
      camDot.classList.add("amber");
      camText.textContent = "Reading";
    } else if (detState === "RESYNCING") {
      camDot.classList.add("amber");
      camText.textContent = "Syncing";
    } else {
      camText.textContent = "Watching";
    }
  }

  // Empty state vs Match/TV
  const emptyEl = document.getElementById("empty-state");
  const matchEl = document.getElementById("match-view");
  const tvEl = document.getElementById("tv-view");
  if (!g) {
    emptyEl.classList.remove("is-hidden");
    matchEl.classList.add("is-hidden");
    tvEl.classList.add("is-hidden");
    syncVideoFeed();
    return;
  }

  emptyEl.classList.add("is-hidden");
  matchEl.classList.toggle("is-hidden", state.viewMode !== "match");
  tvEl.classList.toggle("is-hidden", state.viewMode !== "tv");

  // Audio & animation cues on state transitions
  const newDartCount = g.current_turn_darts.length;
  let animateNewIdx = -1;
  if (state.prevStatus !== null) {
    if (g.turn_status === "bust" && state.prevStatus !== "bust") {
      playCue("bust");
      const card = document.getElementById("score-card");
      card.classList.remove("shake");
      void card.offsetWidth;
      card.classList.add("shake");
    } else if (g.turn_status === "win" && state.prevStatus !== "win" && state.prevStatus !== "finished") {
      playCue("win");
    } else if (g.turn_status === "review" && g.current_turn_total === 180 && state.prevStatus !== "review") {
      playCue("180");
    } else if (newDartCount > state.prevDartCount) {
      playCue("dart");
      animateNewIdx = newDartCount - 1;
    }
  }

  // Scoreboard Grid (1..8 players) — only update the active view to save Pi/mobile CPU
  const pCount = g.players.length;
  const isTv = state.viewMode === "tv";
  if (!isTv) {
    const pGrid = document.getElementById("players-grid");
    pGrid.className = `scores-grid${pCount === 1 ? " solo" : ""}${pCount > 2 ? " many" : ""}`;
    pGrid.innerHTML = g.players
      .map((p, idx) => {
        const isActive = idx === g.current_player_idx && !g.finished;
        const isBust = isActive && g.turn_status === "bust";
        const pill = p.won
          ? '<span class="state-pill">Winner</span>'
          : isActive
            ? `<span class="state-pill${isBust ? " bust" : ""}">${isBust ? "Bust" : g.turn_status === "win" ? "Checkout" : "Throwing"}</span>`
            : "";
        const changed = state.prevScores[idx] !== undefined && state.prevScores[idx] !== p.display_score;
        return `<div class="player-col${isActive ? " active" : ""}${isBust ? " bust-state" : ""}">
          <div class="player-top">
            <span class="player-name">${escapeHtml(p.name)}</span>
            ${pill}
          </div>
          <div class="score-num${changed ? " pop" : ""}">${p.display_score}</div>
          <div class="player-meta">
            <span>${Number(p.average).toFixed(1)} avg</span>
            <span>${p.darts_thrown} darts</span>
            <span>${p.best_visit} best</span>
          </div>
        </div>`;
      })
      .join("");
  } else {
    const tvGrid = document.getElementById("tv-scores-grid");
    tvGrid.className = `tv-scores${pCount === 1 ? " solo" : ""}`;
    tvGrid.innerHTML = g.players
      .map((p, idx) => {
        const isActive = idx === g.current_player_idx && !g.finished;
        const isBust = isActive && g.turn_status === "bust";
        const pill = p.won
          ? '<span class="state-pill" style="font-size:14px; padding:5px 14px;">Winner</span>'
          : isActive
            ? `<span class="state-pill${isBust ? " bust" : ""}" style="font-size:14px; padding:5px 14px;">${isBust ? "Bust" : g.turn_status === "win" ? "Checkout" : "Throwing"}</span>`
            : "";
        return `<div class="tv-card${isActive ? " active" : ""}">
          <div class="tv-card-top">
            <span class="tv-name">${escapeHtml(p.name)}</span>
            ${pill}
          </div>
          <div class="tv-num">${p.display_score}</div>
          <div class="tv-stats">
            <span>${Number(p.average).toFixed(1)} avg</span>
            <span>${p.darts_thrown} darts</span>
            <span>${p.best_visit} best</span>
          </div>
        </div>`;
      })
      .join("");
  }

  // Checkout Row
  const coCollapse = document.getElementById("checkout-collapse");
  const coCaption = document.getElementById("checkout-caption");
  const coChips = document.getElementById("checkout-chips");
  const tvCoLabel = document.getElementById("tv-checkout-label");
  const tvCoChips = document.getElementById("tv-checkout-chips");

  if (!g.finished && g.checkout && g.checkout.length) {
    if (!isTv) {
      coCollapse.classList.remove("collapsed");
      coCaption.textContent = g.checkout_next_turn ? "Next visit checkout" : "Checkout";
      coChips.innerHTML = g.checkout.map((c) => `<span class="chip">${escapeHtml(displayCode(c))}</span>`).join("");
    } else {
      tvCoLabel.textContent = g.checkout_next_turn ? "Next visit checkout" : "Checkout";
      tvCoChips.innerHTML = g.checkout.map((c) => `<span class="tv-chip">${escapeHtml(displayCode(c))}</span>`).join("");
    }
  } else {
    if (!isTv) {
      coCollapse.classList.add("collapsed");
    } else {
      tvCoLabel.textContent = g.finished ? "Match complete" : "Remaining";
      tvCoChips.innerHTML = `<span style="font-size:20px; color:var(--ink-2); font-weight:500;">${
        g.finished ? escapeHtml(`${g.winner} won`) : "No finish available"
      }</span>`;
    }
  }

  // Winner Panel vs Active Turn Controls
  if (!isTv) {
    const winnerPanel = document.getElementById("winner-panel");
    const turnControls = document.getElementById("active-turn-controls");
    if (g.finished) {
      winnerPanel.classList.remove("is-hidden");
      turnControls.classList.add("is-hidden");
      document.getElementById("winner-title").textContent = `${g.winner} wins`;
      const wp = g.players[g.winner_idx] || g.players[0];
      document.getElementById("winner-sub").textContent = `${Number(wp.average).toFixed(1)} avg in ${wp.darts_thrown} darts`;
    } else {
      winnerPanel.classList.add("is-hidden");
      turnControls.classList.remove("is-hidden");

      renderTurnTiles(document.getElementById("turn-grid"), g, { interactive: true, animateNewIdx });
      const note = document.getElementById("turn-note");
      const nextBtn = document.getElementById("next-turn-btn");
      const undoBtn = document.getElementById("undo-btn");

      note.className = "turn-note";
      nextBtn.className = "btn primary lg";
      undoBtn.disabled = !g.can_undo;

      const activePlayer = g.players[g.current_player_idx];
      if (g.turn_status === "bust") {
        note.classList.add("bust");
        note.textContent = `Score stays at ${activePlayer.score}. Tap any dart to fix it, or confirm bust.`;
        nextBtn.className = "btn danger lg";
        nextBtn.textContent = "Confirm bust";
      } else if (g.turn_status === "win") {
        note.classList.add("win");
        const last = g.current_turn_darts[g.current_turn_darts.length - 1];
        note.textContent = `${activePlayer.name} finished on ${last ? displayCode(last.code) : "checkout"}. Tap any dart to edit, or confirm win.`;
        nextBtn.textContent = "Confirm win";
      } else if (g.turn_status === "review") {
        note.textContent = "Pull darts to advance, or tap any dart to edit.";
        nextBtn.textContent = "Next turn";
      } else {
        note.textContent = "";
        nextBtn.textContent = "Next turn";
      }
    }

    // Recent visits (memoized so unchanged visit history skips innerHTML rebuild)
    const histKey = JSON.stringify(g.recent_visits || []);
    if (histKey !== state.lastHistoryKey) {
      state.lastHistoryKey = histKey;
      const histEl = document.getElementById("history-list");
      if (!g.recent_visits || !g.recent_visits.length) {
        histEl.innerHTML = '<div class="visit-row" style="grid-template-columns:1fr; color:var(--ink-2);">No completed visits yet.</div>';
      } else {
        histEl.innerHTML = g.recent_visits
          .map((v) => {
            const dartsHtml = v.skipped
              ? "<span>Skipped</span>"
              : v.darts.map((c) => `<span>${escapeHtml(displayCode(c))}</span>`).join("");
            const scoreCls = v.busted ? " bust" : v.won ? " win" : "";
            const scoreLabel = v.busted ? "Bust" : v.won ? `${v.total} win` : String(v.total);
            return `<div class="visit-row">
              <span class="visit-who">${escapeHtml(v.name)}</span>
              <span class="visit-darts">${dartsHtml}</span>
              <span class="visit-score${scoreCls}">${escapeHtml(scoreLabel)}</span>
            </div>`;
          })
          .join("");
      }
    }
  } else {
    // TV bottom visit
    const tvVisitLabel = document.getElementById("tv-visit-label");
    if (tvVisitLabel) {
      const active = g.players[g.current_player_idx];
      tvVisitLabel.textContent = g.finished ? `${g.winner} finished the leg` : `${active.name}'s visit`;
    }
    renderTurnTiles(document.getElementById("tv-turn-grid"), g, { interactive: false });
  }

  state.prevDartCount = newDartCount;
  state.prevStatus = g.finished ? "finished" : g.turn_status;
  state.prevScores = g.players.map((p) => p.display_score);
  requestAnimationFrame(() => {
    syncSeg(document.getElementById("mult-seg"));
    syncSeg(document.getElementById("nav-seg"));
  });
  syncVideoFeed();
}

function setViewMode(mode) {
  state.viewMode = mode === "tv" ? "tv" : "match";
  window.history.replaceState(null, "", state.viewMode === "tv" ? "#tv" : window.location.pathname);
  setSegActive("nav-seg", (b) => b.dataset.mode === state.viewMode);
  if (state.app) applyState(state.app);
  else syncVideoFeed();
}

function initPage() {
  initThemeToggle();
  bindSheetClosers();
  buildKeypads();

  // Sound toggle
  const soundBtn = document.getElementById("sound-toggle");
  const soundIcon = document.getElementById("sound-icon");
  const syncSoundUI = () => {
    const on = isSoundEnabled();
    if (soundIcon) soundIcon.innerHTML = on ? SOUND_ON_SVG : SOUND_OFF_SVG;
    if (soundBtn) soundBtn.setAttribute("aria-label", on ? "Mute sound effects" : "Enable sound effects");
  };
  syncSoundUI();
  soundBtn.addEventListener("click", () => {
    const next = !isSoundEnabled();
    setSoundEnabled(next);
    syncSoundUI();
    showToast(next ? "Sound on" : "Sound off");
  });

  // Nav seg
  initSeg("nav-seg", (btn) => {
    if (btn.dataset.mode) setViewMode(btn.dataset.mode);
  });
  setSegActive("nav-seg", (b) => b.dataset.mode === state.viewMode);

  initSeg("mult-seg", (btn) => { state.mult = Number(btn.dataset.mult); });
  initSeg("modal-mult-seg", (btn) => { state.modalMult = Number(btn.dataset.mult); });
  initSeg("correct-seg", (btn) => switchCorrectTab(btn.dataset.tab));
  initSeg("ng-score-seg", (btn) => { state.newGameScore = Number(btn.dataset.score); });
  bindSwitch(document.getElementById("ng-double-out"));

  // Buttons
  document.getElementById("new-game-open").addEventListener("click", openNewGame);
  document.getElementById("empty-new-game").addEventListener("click", openNewGame);
  document.getElementById("winner-new-game-btn").addEventListener("click", openNewGame);
  document.getElementById("add-player-btn").addEventListener("click", () => {
    addPlayerInputRow(document.getElementById("player-inputs"));
  });

  document.getElementById("start-game-btn").addEventListener("click", () => {
    const players = Array.from(document.querySelectorAll(".p-name-input"))
      .map((i) => i.value.trim())
      .filter(Boolean);
    if (!players.length) {
      showToast("Enter at least one player name");
      return;
    }
    const double_out = isSwitchOn(document.getElementById("ng-double-out"));
    runAction(() => postJSON("/api/new_game", { players, start_score: state.newGameScore, double_out })).then((res) => {
      if (res) {
        closeSheet("new-game-sheet");
        showToast("Match started");
      }
    });
  });

  document.getElementById("rematch-btn").addEventListener("click", () => {
    const g = state.app && state.app.game;
    if (!g) return;
    const players = g.players.map((p) => p.name);
    runAction(() => postJSON("/api/new_game", { players, start_score: g.start_score, double_out: g.double_out })).then((res) => {
      if (res) showToast("Rematch started");
    });
  });

  document.getElementById("next-turn-btn").addEventListener("click", () => {
    runAction(() => postJSON("/api/commit_turn"));
  });
  document.getElementById("undo-btn").addEventListener("click", () => {
    runAction(() => postJSON("/api/undo"));
  });
  document.getElementById("winner-undo-btn").addEventListener("click", () => {
    runAction(() => postJSON("/api/undo"));
  });

  document.getElementById("keypad-toggle").addEventListener("click", () => {
    state.keypadOpen = !state.keypadOpen;
    document.getElementById("keypad-collapse").classList.toggle("collapsed", !state.keypadOpen);
    document.getElementById("keypad-toggle").textContent = state.keypadOpen ? "Hide keypad" : "Show keypad";
    requestAnimationFrame(() => syncSeg(document.getElementById("mult-seg")));
  });

  document.getElementById("mobile-cam-toggle").addEventListener("click", () => {
    state.mobileCamOpen = !state.mobileCamOpen;
    document.getElementById("camera-collapse").classList.toggle("open", state.mobileCamOpen);
    document.getElementById("mobile-cam-toggle").textContent = state.mobileCamOpen ? "Hide camera" : "Show camera";
    syncVideoFeed();
  });

  document.getElementById("wireframe-btn").addEventListener("click", (e) => {
    state.wireframeOn = !state.wireframeOn;
    e.currentTarget.classList.toggle("on", state.wireframeOn);
    syncVideoFeed();
  });
  document.getElementById("mask-btn").addEventListener("click", (e) => {
    state.maskOn = !state.maskOn;
    e.currentTarget.classList.toggle("on", state.maskOn);
    syncVideoFeed();
  });
  document.getElementById("pause-btn").addEventListener("click", () => {
    runAction(() => postJSON("/api/pause"));
  });
  document.getElementById("resync-btn").addEventListener("click", () => {
    runAction(() => postJSON("/api/reset_board")).then((res) => {
      if (res) showToast("Baseline resynced");
    });
  });
  document.getElementById("demo-throw-btn").addEventListener("click", () => {
    runAction(() => postJSON("/api/demo/throw", {}));
  });

  const retryCam = () => {
    runAction(() => postJSON("/api/camera/retry")).then((res) => {
      if (res && res.ok) showToast("Camera connected");
      else if (res && res.error) showToast(res.error);
    });
  };
  document.getElementById("retry-cam-btn").addEventListener("click", retryCam);
  document.getElementById("placeholder-retry-btn").addEventListener("click", retryCam);

  // Snapshot tap correction (guarded against BLANK_GIF / incomplete load / zero rect)
  const correctImg = document.getElementById("correct-img");
  correctImg.addEventListener("load", () => {
    state.snapReady = Boolean(
      correctImg.naturalWidth > 1 &&
        correctImg.naturalHeight > 1 &&
        correctImg.src !== BLANK_GIF
    );
  });
  correctImg.addEventListener("error", () => {
    state.snapReady = false;
  });
  correctImg.addEventListener("click", (e) => {
    if (state.editingDartId === null) return;
    const img = e.currentTarget;
    if (!state.snapReady || !img.naturalWidth || !img.naturalHeight) {
      showToast("Snapshot is still loading");
      return;
    }
    const rect = img.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;
    const px = ((e.clientX - rect.left) / rect.width) * img.naturalWidth;
    const py = ((e.clientY - rect.top) / rect.height) * img.naturalHeight;
    runAction(() => postJSON("/api/correct_dart", { id: state.editingDartId, px, py })).then((res) => {
      if (res) {
        closeSheet("correct-sheet");
        showToast("Dart updated");
      }
    });
  });

  document.getElementById("delete-dart-btn").addEventListener("click", () => {
    if (state.editingDartId === null) return;
    runAction(() => postJSON("/api/delete_dart", { id: state.editingDartId })).then((res) => {
      if (res) {
        closeSheet("correct-sheet");
        showToast("Dart deleted");
      }
    });
  });

  // Safe keyboard shortcuts (ignore modifier keys, repeat, text inputs, open sheets)
  document.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
    if (document.querySelector(".sheet-backdrop.open")) return;
    const tag = e.target && e.target.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (e.target && e.target.isContentEditable)) {
      return;
    }
    if (!state.app || !state.app.game || state.app.game.finished || state.viewMode !== "match") return;
    if (e.key === "d" || e.key === "D") setMult(state.mult === 2 ? 1 : 2);
    else if (e.key === "t" || e.key === "T") setMult(state.mult === 3 ? 1 : 3);
    else if (e.key === "Backspace") {
      e.preventDefault();
      runAction(() => postJSON("/api/undo"));
    }
  });

  window.addEventListener("hashchange", () => {
    setViewMode(window.location.hash === "#tv" ? "tv" : "match");
  });
  document.addEventListener("visibilitychange", syncVideoFeed);
  window.addEventListener("resize", syncVideoFeed);

  // Hydrate immediately so initial empty/match UI paints without waiting for SSE handshake.
  getJSON("/api/state")
    .then((data) => {
      if (!state.app) applyState(data);
    })
    .catch(() => {});

  // Live SSE with automatic polling fallback
  createLiveConnection({
    onState: applyState,
    onConnectionChange: (online) => {
      document.getElementById("offline-banner").classList.toggle("is-hidden", online);
    },
  });
}

initPage();
