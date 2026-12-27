# Oche Darts Scorer Redesign & Hardening — Design Specification

Date: 2026-12-27
Branch: `feat/oche-redesign`

## 1. Intent and Why

Oche started as a single 932-line Python prototype (`Darts_scorer.py`) targeting a Raspberry Pi with a USB webcam. It proved the core idea — camera-assisted X01 scoring controllable from any phone or laptop on the local network — but suffered from three major gaps:

1. **Correctness & Reliability Bugs:** Immediately advancing on dart 3/bust prevented correcting or undoing critical throws; snapshots leaked indefinitely in RAM despite README claims; `correct_dart()` corrupted double-out scoring and never moved the crosshair; `DartDetector` raced across threads and lacked bounce-out/ROI/exposure handling; calibration accepted degenerate matrices that bricked `/video_feed`; player names/labels had stored XSS.
2. **Cross-Platform Friction:** Opening cameras at import time with default OpenCV backends broke or hung on Windows 10/11, docs referenced missing `requirements.txt` and wrong filenames (`dart_scorer.py` vs `Darts_scorer.py`), no LAN URL printed on startup, and file I/O lacked UTF-8/atomic write safety.
3. **Dated, Cluttered UI & Weak Detection:** The user rejected the initial olive/brass mockup as generic and asked for a modern, streamlined Apple-inspired design with smooth spring animations, an easily accessible Light/Dark mode switch, and noticeably stronger camera dart detection.

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Split the monolith into a focused `oche/` Python package while keeping `python Darts_scorer.py` / `python3 Darts_scorer.py` working alongside `python -m oche`.
- Keep runtime dependencies strictly to `flask`, `numpy`, and `opencv-python-headless` (stdlib for everything else) so installs work via system packages (`apt`, `pacman`, `dnf`) or `pip` on Windows 10/11 and all Linux distros.
- Redesign the web app around a clean Apple-inspired Light/Dark aesthetic with frosted glass chrome, smooth spring animations, sliding segmented controls, and a one-tap Light/Dark toggle on every page.
- Support dual-use play: Match workspace (desktop/tablet + native responsive phone layout with collapsible camera drawer) and Big-Screen TV mode, synced in real time via SSE with polling fallback.
- Implement single-leg X01 (`301`/`501`/`701`, `1..8` players, optional WDF/PDC double-out where leaving `1` busts immediately) with an editable turn-review state machine, exhaustive dart-count-aware checkouts, pure stat derivation (`avg`, `darts`, `best`), multi-turn undo, and disk persistence across restarts.
- Upgrade camera detection to v2: per-channel exposure normalization, RGB color differencing, expanded `1.35×` board ROI mask, dual-baseline bounce-out/removal rejection, edge/texture-aware soft-shadow filtering, wall-clock multi-frame settled averaging, PCA axis & taper-profile tip estimation with `<1.6` elongation centroid fallback, `RESYNCING` guard, half-res motion loop, and shared MJPEG encoder cache.
- Support manual play without any camera attached, `--demo` synthetic dartboard mode, and `--debug` verbose detection logging (never Flask `debug=True`).

### Non-Goals
- Multi-camera triangulation / stereo depth estimation.
- Machine-learning / neural-network dart detection models (keeps Raspberry Pi 3 CPU/RAM budget viable with zero extra dependencies).
- Extra game modes (Cricket, Around the Clock) or multi-leg/set tournaments in this pass.
- Cloud sync, user accounts, or external internet assets (LAN-only, offline-ready).

### Anti-Goals
- Introducing Node/Vite build steps or third-party WebSocket/async libraries unavailable in system repos.
- Enabling Flask `debug=True` / Werkzeug interactive debugger on `0.0.0.0`.
- Exhausting browser HTTP/1.1's 6-connection-per-origin limit with hidden MJPEG streams.
- Re-introducing "AI slop" visual tropes (muddy olive/brass gradients, tracked ALL-CAPS eyebrow labels, middle-dot meta strings, spaced em-dash buttons, monospace label spam, nested card soup).

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
| --- | --- | --- | --- |
| **1. Modular `oche/` package + Flask app factory + stdlib SSE + Turn-Review state machine** | Splits backend into focused modules (`config`, `board`, `checkout`, `game`, `camera`, `detector`, `events`, `server`, `net`, `__main__`) plus zero-build Jinja templates and Vanilla ES-module JS/CSS. `create_app()` avoids import-time camera access. | More files than a flat split; holds 1 lightweight SSE stream per tab (bounded & coalesced). | **Selected** — instant cross-device sync, zero extra dependencies beyond `flask`/`numpy`/`opencv-python-headless`, easy TDD with `DemoCamera`. |
| **2. Minimal flat split + versioned polling only** | Fewer files and ETag polling every ~500ms instead of SSE. | 300–600ms lag between phone controller and TV display; constant polling overhead on Pi 3. | Rejected. |
| **3. Single-page shell + WebSockets (`flask-sock`)** | Combines `/` and `/calibrate` into one SPA over WebSockets. | Adds `flask-sock` (absent from Debian/Pi OS `apt` repos) and complicates direct `/calibrate` navigation. | Rejected. |

## 4. Architecture & Module Layout

```
Darts-scorer/
  Darts_scorer.py            # Thin launcher: OS-aware dependency check -> oche.__main__.main()
  requirements.txt           # flask, numpy, opencv-python-headless
  pyproject.toml             # PEP 621 metadata + oche console script
  WINDOWS_SETUP.md           # Windows 10/11 setup, Firewall & IP lookup guide
  README.md / QUICKSTART.md / ARCH_SETUP_INSTRUCTIONS.md
  oche/
    __init__.py
    __main__.py              # CLI flags, werkzeug make_server, clean SIGINT/SIGTERM/atexit teardown
    config.py                # Schema v2 AppConfig, v1 migration, UTF-8 atomic writes with Windows retry
    board.py                 # DartBoard homography, strict convexity/cond validation, AR-aware rescale, ROI & wireframe
    checkout.py              # Exhaustive (remaining, darts_left, double_out) solver over 62 legal dart targets
    game.py                  # Structural Dart, sequential prefix eval, turn-review SM, pure stats, multi-turn undo, persistence
    camera.py                # OpenCVCamera (DSHOW->MSMF->ANY / V4L2->ANY, MJPG, BUFFERSIZE=1), DemoCamera, camera scanner
    detector.py              # Camera Detection v2 pipeline, dual baselines, thread-safe lock discipline
    events.py                # StateBroadcaster (bounded coalescing SSE queues + shutdown) & SnapshotStore (current + 1 prev turn)
    net.py                   # Offline-safe RFC1918 LAN IP discovery & startup banner
    server.py                # Flask create_app(), shared MJPEG encoder cache, REST/SSE API
    templates/               # base.html, index.html, calibrate.html
    static/
      css/                   # tokens.css, layout.css, components.css
      js/                    # api.js, audio.js, ui.js, match.js, calibrate.js
  tests/                     # Full pytest TDD suite (no hardware required)
```

## 5. Core Subsystem Specifications

### 5.1 Configuration & Persistence (`oche/config.py`, `oche/game.py`)
- Schema version `2` with explicit `encoding="utf-8"` on every read/write.
- Atomic writes write a unique temp file in the target directory, flush + `os.fsync()`, and retry `os.replace()` up to 3× with 20ms backoff to tolerate Windows antivirus/indexer `PermissionError` locks.
- Corrupt JSON or wrong root types are quarantined to `<file>.corrupt.bak` and safely replaced by defaults without crashing startup.
- v1 `config.json` files lacking `schema_version` migrate cleanly, preserving valid `3×3` finite invertible `homography` and backfilling `calibrated_width`/`calibrated_height` from `frame_width`/`frame_height`.

### 5.2 Resolution-Aware Calibration & Board Geometry (`oche/board.py`)
- Standard WDF dimensions (mm): `BULL_INNER_R=6.35`, `BULL_OUTER_R=15.9`, `TRIPLE_INNER_R=99.0`, `TRIPLE_OUTER_R=107.0`, `DOUBLE_INNER_R=162.0`, `DOUBLE_OUTER_R=170.0`.
- Calibration validates 4 finite, in-bounds pixel points (`Top · D20`, `Right · D6`, `Bottom · D3`, `Left · D11`) with minimum pairwise spacing `> 20px`, strict convexity (`cv2.isContourConvex`), clockwise winding in image coordinates (positive shoelace area `> 2%` of frame), `abs(det(H)) > 1e-9`, and `cond(H) < 1e6`.
- Stores `calibration_points_px`, `calibrated_width`, `calibrated_height`, and `calibrated_camera_index`.
- When frame dimensions or camera change:
  - Same camera + aspect ratio within `2%`: rescale pixel points, recompute `H`, mark `calibration_notice="Resolution changed — verify wireframe"`.
  - Aspect-ratio change (e.g., `4:3 ↔ 16:9`, where webcams crop the sensor) or camera switch: mark `calibration_stale=True` and prompt recalibration.
- Caches `_h_inv`, vectorized `mm_to_pixels_batch()` ring/spoke wireframe geometry, and the `1.35×` detection ROI mask (eliminating 1,800 matrix inversions/sec per MJPEG viewer).
- `score_at_mm()` handles `NaN`/`Inf` safely (returns `MISS`) and uses `((angle % 360) + 9) % 360` to prevent negative-angle boundary errors.

### 5.3 X01 Turn-Review Engine & Exhaustive Checkouts (`oche/game.py`, `oche/checkout.py`)
- Canonical `Dart(segment, multiplier, points, code, ...)` structure where inner bull is `(segment=25, multiplier=2, points=50, code="BULL")`, outer bull is `(25, 1, 25, "25")`, and miss is `(0, 0, 0, "MISS")`. Double-out checks `dart.multiplier == 2`.
- `evaluate_current_turn()` evaluates `current_turn_darts` sequentially from index `0`. If dart `i` causes a bust (`rem < 0`, or double-out `rem == 1`, or double-out `rem == 0` with `multiplier != 2`) or a win (`rem == 0` and valid out), trailing darts after index `i` are ignored/truncated on edit so editing dart 1/2 never triggers false checks against dart 3.
- Turn statuses:
  - `"throwing"`: `< 3` darts and no bust/win — camera active (`should_pause_camera() == False`).
  - `"review"`: `3` darts, legal — camera paused while player pulls darts.
  - `"bust"`: immediate bust (including leaving `1` in double-out) — camera paused, editable until **Confirm bust**.
  - `"win"`: legal finish — camera paused, editable until **Confirm win**; confirming sets `finished=True` and records the winning visit in history without triggering bust UI.
- Individual darts can be edited (via snapshot pixel or manual score override) or deleted directly. Editing a bust/win back to `"throwing"` automatically unpauses the camera.
- Multi-turn undo pops committed `TurnRecord` items (including empty skipped turns and confirmed wins, reopening the leg to `"win"` review state). All player stats (`score`, `darts_thrown`, `scored_points`, `average`, `best_visit`) are purely derived from `start_score` + `committed_turns` so undo is exact.
- `SnapshotStore` keeps snapshots for the active turn plus the 1 most recently committed turn (allowing snapshot edits after undoing an accidental turn advance while keeping RAM bounded flat over unlimited turns).
- `oche/checkout.py` exhaustively solves `(remaining, darts_left, double_out)` for all `1..180`, `1..3` darts, both double-out and straight-out, preferring clean finishes (e.g., `D20`/`D16`/`D18`/`D12`/`D8`, valid 2-dart bull outs `101/104/107/110`, `170 -> T20 T20 BULL`).

### 5.4 Camera Detection v2 Pipeline (`oche/camera.py`, `oche/detector.py`)
1. **Capture Layer:** Windows probes `CAP_DSHOW -> CAP_MSMF -> CAP_ANY`; Linux probes `CAP_V4L2 -> CAP_ANY` and reads `/sys/class/video4linux/video*/name` skipping ISP/codec nodes (`bcm2835`, `rpi-hevc`, `pispbe`). Sets `MJPG` best-effort before resolution on HD modes, sets `CAP_PROP_BUFFERSIZE=1`, and reads a warm-up frame to learn actual dimensions. Camera scanning never re-opens the currently active index.
2. **Half-Res Motion Trigger:** Compares half-res grayscale frames (`frame[::2, ::2]`) with dual trigger: enters `SETTLING` on either inter-frame motion OR periodic baseline-ROI divergence (`diff_pixels > min_dart_area * 1.5`) so single-frame/low-FPS/demo darts are never missed.
3. **Wall-Clock Settle & Multi-Frame Averaging:** Waits `settle_ms` (default `280ms`, `min_frames=3`) of low motion, then averages the last settled frames to cancel compression/sensor noise.
4. **Exposure Normalization & Color Differencing:** Computes trimmed per-channel `(B, G, R)` gain (`base / max(curr, 1.0)`) over the stable 85% of pixels inside the ROI (clamped to `[0.7, 1.4]`), then combines max-channel RGB absdiff with luminance absdiff.
5. **Expanded ROI & Soft-Shadow Rejection:** Extracts contours inside `1.35× DOUBLE_OUTER_R` (preserving double-ring dart flights overhanging the number ring) with area bounds scaled to calibrated `board_area_px`. Rejects regions as soft shadows only when all three hold: mild proportional darkening (`0.55 <= Y_curr / Y_base <= 0.95` and low chroma shift), low internal edge sharpness, and high local texture correlation with baseline.
6. **Dual-Baseline Removal Rejection:** Maintains both `empty_board_baseline` and `current_baseline`. If a contour in `settled` is closer to `empty_board_baseline` than `current_baseline` is, it represents a bounce-out/fall-out/pull — updates `current_baseline = settled` without scoring a phantom dart.
7. **PCA Axis & Taper Tip Estimation:** Runs on the isolated single-contour mask (not global mask). Computes eigenvalue ratio `elongation = sqrt(λ1 / max(λ2, 1e-6))`. If `< 1.6` (circular/straight-on hit), returns contour centroid; otherwise compares cross-section widths at `15–30%` vs `70–85%` along the principal axis and selects the narrower endpoint as the sisal tip.
8. **`RESYNCING` Guard:** `request_resync()` waits briefly for low motion (`~250ms`, max `2.5s` safety timeout) before locking `empty_board_baseline` so hands exiting the frame aren't baked into the baseline.
9. **Thread Safety:** `cap.release()` happens strictly inside the capture thread on shutdown; `on_dart_detected` and `on_status_change` execute strictly outside `detector._lock`; disk `fsync` and `broadcaster.publish()` execute strictly outside `state_lock`.

### 5.5 Streaming, HTTP/1.1 Safety & CLI (`oche/events.py`, `oche/server.py`, `oche/__main__.py`)
- Shared MJPEG encoder cache encodes once per frame per active overlay mode (`wireframe`, `mask`) only while viewer count `> 0`, capped at ~15 fps (`5 fps` when vision mask overlay is active). Returns `503` when no camera is attached so dead clients don't stall threads.
- Clients mount at most **1** live `/video_feed` `<img>` per tab and detach it to a 1×1 transparent GIF when TV mode is active, the mobile camera drawer is collapsed, on `/calibrate`, or when `document.hidden`.
- `/api/events` streams SSE with `Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`, monotonic `seq`, bounded coalescing subscriber queues (`maxsize=16`), 15s keepalives, max 16 clients, and `shutdown_event` wake-up.
- `--debug` only activates verbose detection logging and diagnostic JSON metrics; Flask `debug=True` is never enabled.
- `oche/__main__.py` uses `werkzeug.serving.make_server(..., threaded=True)` with `SIGINT`/`SIGTERM`/`atexit` handler ordering: set `shutdown_event` -> wake SSE broadcaster -> stop detector -> shut down HTTP server.

## 6. Visual Design System (Apple-Inspired Light & Dark)

- **Light (default):** `#F5F5F7` canvas, `#FFFFFF` primary surface, `#EFEFF4` inset/control surface, `rgba(255,255,255,0.78)` frosted glass, `#1D1D1F` / `#6E6E73` ink, `#1B873F` emerald (active/primary/checkout), `#D93829` crimson (bust/double-bull/triple), `#0071E3` system blue (calibration handles/focus/settings CTA), `#C97A00` amber (paused/review dot).
- **Dark:** `#000000` canvas, `#1C1C1E` surface, `#2C2C2E` inset surface, `rgba(28,28,30,0.78)` frosted glass, `#F5F5F7` / `#98989D` ink, `#30D158` green, `#FF453A` red, `#0A84FF` blue, `#FF9F0A` amber.
- **Typography:** System sans (`-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", "Segoe UI", Roboto, sans-serif`) with `font-variant-numeric: tabular-nums` for scores and stats; zero external font blocking. Monospace reserved exclusively for calibration loupe pixel coordinates.
- **Motion:** `--ease-apple: cubic-bezier(0.22, 1, 0.36, 1)`, `--ease-spring: cubic-bezier(0.34, 1.56, 0.64, 1)`, animated sliding segmented control thumbs (`ResizeObserver`-synced), CSS Grid `0fr/1fr` collapsible rows, score pulse, dart pop-in, bust shake, spring sheet presentation, and `@media (prefers-reduced-motion: reduce)`.
- **Writing & Restraint:** Sentence case, active-voice buttons (`Next turn`, `Confirm bust`, `Confirm win`, `Save calibration`, `Apply settings`), zero ALL-CAPS eyebrows, zero middle-dot chains, zero spaced em-dashes, zero decorative arrows, zero inline `onclick`, strict HTML escaping.

## 7. Bug Audit Resolution Matrix

All 23 existing bugs in `Darts_scorer.py`/docs and all Part B/C redesign conflicts are resolved across Tasks 1–10:
- XSS (`#1`, `C3`): escaped rendering / `textContent` across `oche/static/js/`.
- Snapshot RAM leak (`#2`): `SnapshotStore` retains current + 1 previous turn only.
- Unpaused detector / uneditable dart 3, bust, win (`#3`, `#4`, `C1`): explicit turn-review SM + `should_pause_camera()` sync + `finished` state.
- `correct_dart()` rules & crosshair (`#5`, `#6`): structural `Dart`, sequential prefix eval, crosshair update in `SnapshotStore`, `Delete dart`, immediate WDF `rem == 1` bust.
- Thread races & `cap.release()` segfault (`#7`): capture-thread-owned release, strict lock hierarchy, no I/O or callbacks under locks.
- Degenerate homography & `NaN` crashes (`#8`, `#15`): strict quad validation, `cond(H) < 1e6`, `naturalWidth === 0` UI guard, `NaN`/`Inf` safe scoring.
- Fast-dart miss, resolution scaling, single-contour/shadow/PCA flaws (`#9`, `#10`, `#11`, `B1`, `B2`): Detection v2 + AR-aware calibration.
- MJPEG CPU churn (`#12`): cached `H_inv`, vectorized wireframe, shared encoder cache.
- Input validation & atomic config (`#13`): strict API validation returning 400 JSON, UTF-8 atomic writes with retry.
- Calibration UX & docs (`#14`, `#19`, `#21`, `#22`, `#23`): spider-wire handle labels, real-time JS homography + `<canvas>` loupe + `pointercancel` + 44px handles + Arrow-key nudge, camera UI, Jinja templates, fixed filenames/Arch/Windows docs.
- Import-time camera open, font blocking, polling overlap, duplicate names (`#16`, `#17`, `#18`, `#20`, `C2`–`C12`): `create_app()`, offline system fonts, SSE + coalesced fallback, winner-by-index, anti-FOUC inline `<head>` script, `ResizeObserver` thumbs, `-webkit-backdrop-filter`, modifier-safe keyboard shortcuts.
