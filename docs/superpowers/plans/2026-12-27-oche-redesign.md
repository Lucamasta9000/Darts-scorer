# Oche Darts Scorer Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Completely redesign Oche into a modern, streamlined, cross-platform (Windows 10/11 + Linux) darts scorer with Apple-inspired Light/Dark UI, Camera Detection v2, modular `oche/` architecture, and zero known bugs from the audit.

**Architecture:** Thin backwards-compatible `Darts_scorer.py` launcher delegating to the `oche/` package (`config`, `board`, `checkout`, `game`, `camera`, `detector`, `events`, `net`, `server`, `__main__`), serving zero-build Flask Jinja templates and modular Vanilla CSS/ES-module JS synced via stdlib SSE with polling fallback and shared MJPEG frame caching.

**Tech Stack:** Python 3.12 (compatible with 3.10+), Flask, NumPy, OpenCV (`opencv-python-headless`), Werkzeug `make_server`, Vanilla HTML/CSS/ES modules, Web Audio API, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-27-oche-redesign-design.md`

## Global Constraints
- Work strictly on branch `feat/oche-redesign` (never commit to `main`).
- Runtime dependencies strictly limited to `flask`, `numpy`, and `opencv-python-headless` (`pytest` dev-only).
- `python Darts_scorer.py` and `python -m oche` both launch the app; v1 `config.json` files migrate cleanly.
- All file I/O uses `encoding="utf-8"` and atomic write with retry on Windows `PermissionError`.
- `--debug` ONLY enables verbose detection logs/metrics — never Flask `debug=True`.
- Strict lock hierarchy: never call `on_dart_detected` while holding `detector._lock`; never run disk `fsync` or `broadcaster.publish()` while holding `state_lock`.
- Apple-inspired Light/Dark UI with zero AI-slop tells, anti-FOUC inline `<head>` theme init, `-webkit-backdrop-filter`, `ResizeObserver` on every `.seg`, `prefers-reduced-motion`, zero inline `onclick`, strict XSS escaping, and max 1 active MJPEG stream per tab detached when hidden/TV/collapsed.

## Review Focus
1. **4:3 ↔ 16:9 calibration crop:** Changing resolution across different aspect ratios must invalidate calibration (never silently rescale cropped FOV), while same-AR switches rescale accurately and warn to verify wireframe.
2. **Bounce-outs & dart removal:** Removing or knocking out a dart must update `current_baseline` without registering a phantom throw for the next player.
3. **Editing bust/win darts with trailing darts:** Editing Dart 1/2 into a bust or winning double must evaluate sequentially from index 0 (ignoring/truncating trailing darts) and automatically sync `detector.paused`.
4. **Windows/Linux clean shutdown with live SSE + MJPEG:** Pressing `Ctrl+C` must exit promptly without hanging in `queue.get()` or segfaulting in `cap.release()` while a capture thread reads.
5. **Confirming a win must never turn into a Bust:** Committing a legal finish transitions into `finished=True` with winner summary, disabled keypad, and full undo support to reopen the leg.

---

### Task 1: Packaging & Atomic Config
**Files:** `requirements.txt`, `pyproject.toml`, `oche/__init__.py`, `oche/config.py`, `tests/test_config.py`
**Interfaces:** `SCHEMA_VERSION`, `atomic_write_json`, `load_json_safe`, `AppConfig`, `load_config`, `save_config`
- [ ] Step 1: Write failing tests in `tests/test_config.py`.
- [ ] Step 2: Run `.venv/bin/pytest tests/test_config.py -v` and confirm RED.
- [ ] Step 3: Implement packaging metadata and `oche/config.py`.
- [ ] Step 4: Run `.venv/bin/pytest tests/test_config.py -v` and confirm GREEN.
- [ ] Step 5: Commit Task 1.

### Task 2: Board Geometry & Resolution-Aware Calibration
**Files:** `oche/board.py`, `tests/test_board.py`
**Interfaces:** WDF constants, `CalibrationError`, `ScoreResult`, `DartBoard`
- [ ] Step 1: Write failing tests in `tests/test_board.py` (including 4:3↔16:9 crop invalidation and NaN/angle edge cases).
- [ ] Step 2: Run `.venv/bin/pytest tests/test_board.py -v` and confirm RED.
- [ ] Step 3: Implement `oche/board.py`.
- [ ] Step 4: Run `.venv/bin/pytest tests/test_board.py -v` and confirm GREEN.
- [ ] Step 5: Commit Task 2.

### Task 3: Exhaustive Dart-Count-Aware Checkout Engine
**Files:** `oche/checkout.py`, `tests/test_checkout.py`
**Interfaces:** `suggest_checkout(remaining, darts_left=3, double_out=True)`, `code_to_points(code)`
- [ ] Step 1: Write failing tests including exhaustive property test for `1..180` × `1..3` × `{True, False}`.
- [ ] Step 2: Run `.venv/bin/pytest tests/test_checkout.py -v` and confirm RED.
- [ ] Step 3: Implement `oche/checkout.py`.
- [ ] Step 4: Run `.venv/bin/pytest tests/test_checkout.py -v` and confirm GREEN.
- [ ] Step 5: Commit Task 3.

### Task 4: X01 Turn-Review Game Engine, Multi-Turn Undo & Persistence
**Files:** `oche/game.py`, `tests/test_game.py`
**Interfaces:** `Dart`, `TurnRecord`, `parse_dart_input`, `Game`, `save_game`, `load_game`
- [ ] Step 1: Write failing tests covering sequential prefix eval, bust/win recovery, confirm-win finished state, delete dart, multi-turn undo, `1..8` players, duplicate names, and persistence.
- [ ] Step 2: Run `.venv/bin/pytest tests/test_game.py -v` and confirm RED.
- [ ] Step 3: Implement `oche/game.py`.
- [ ] Step 4: Run `.venv/bin/pytest tests/test_game.py -v` and confirm GREEN.
- [ ] Step 5: Commit Task 4.

### Task 5: SSE Broadcaster & Bounded Snapshot Store
**Files:** `oche/events.py`, `tests/test_events.py`
**Interfaces:** `StateBroadcaster`, `DartSnapshot`, `SnapshotStore`
- [ ] Step 1: Write failing tests for coalescing queues, client caps, shutdown wake-up, and current+1-previous-turn snapshot pruning.
- [ ] Step 2: Run `.venv/bin/pytest tests/test_events.py -v` and confirm RED.
- [ ] Step 3: Implement `oche/events.py`.
- [ ] Step 4: Run `.venv/bin/pytest tests/test_events.py -v` and confirm GREEN.
- [ ] Step 5: Commit Task 5.

### Task 6: Cross-Platform Camera Layer & `DemoCamera`
**Files:** `oche/camera.py`, `tests/test_camera.py`
**Interfaces:** `OpenCVCamera`, `DemoCamera`, `backend_candidates_for_platform`, `scan_cameras`
- [ ] Step 1: Write failing tests in `tests/test_camera.py`.
- [ ] Step 2: Run `.venv/bin/pytest tests/test_camera.py -v` and confirm RED.
- [ ] Step 3: Implement `oche/camera.py`.
- [ ] Step 4: Run `.venv/bin/pytest tests/test_camera.py -v` and confirm GREEN.
- [ ] Step 5: Commit Task 6.

### Task 7: Camera Detection v2
**Files:** `oche/detector.py`, `tests/test_detector.py`
**Interfaces:** `normalize_exposure_roi`, `compute_color_diff_mask`, `is_dart_removal`, `estimate_dart_tip`, `DartDetector`
- [ ] Step 1: Write failing CV tests covering isoluminant color diff, exposure/AWB normalization, ROI mask, shadow rejection vs black dart, PCA tip + circular elongation guard, bounce-out rejection, single-frame demo trigger, and pause/resume.
- [ ] Step 2: Run `.venv/bin/pytest tests/test_detector.py -v` and confirm RED.
- [ ] Step 3: Implement `oche/detector.py`.
- [ ] Step 4: Run `.venv/bin/pytest tests/test_detector.py -v` and confirm GREEN.
- [ ] Step 5: Commit Task 7.

### Task 8: Flask App Factory, Shared MJPEG Cache & REST/SSE API
**Files:** `oche/server.py`, `tests/test_server.py`
**Interfaces:** `AppContext`, `create_app`, all REST/SSE/MJPEG routes
- [ ] Step 1: Write failing API/integration tests covering lifecycle, malformed JSON, calibration validation, pixel correction crosshair sync, snapshot pruning, SSE shutdown, demo throw, 503 when no camera, and settings updates.
- [ ] Step 2: Run `.venv/bin/pytest tests/test_server.py -v` and confirm RED.
- [ ] Step 3: Implement `oche/server.py`.
- [ ] Step 4: Run `.venv/bin/pytest tests/test_server.py -v` and confirm GREEN.
- [ ] Step 5: Commit Task 8.

### Task 9: Apple-Inspired Light/Dark Modular Web Frontend
**Files:** `oche/templates/*.html`, `oche/static/css/*.css`, `oche/static/js/*.js`, `tests/test_frontend_routes.py`
- [ ] Step 1: Write failing frontend route/asset/hygiene tests.
- [ ] Step 2: Run `.venv/bin/pytest tests/test_frontend_routes.py -v` and confirm RED.
- [ ] Step 3: Implement templates, CSS design system, and ES modules.
- [ ] Step 4: Run `.venv/bin/pytest tests/test_frontend_routes.py -v` and confirm GREEN.
- [ ] Step 5: Commit Task 9.

### Task 10: Cross-Platform Networking, CLI, Thin Launcher & Docs
**Files:** `oche/net.py`, `oche/__main__.py`, `Darts_scorer.py`, `README.md`, `QUICKSTART.md`, `ARCH_SETUP_INSTRUCTIONS.md`, `WINDOWS_SETUP.md`, `tests/test_cli_and_net.py`
- [ ] Step 1: Write failing tests for LAN IP filtering, startup banner, CLI args, OS-aware missing dependency tips, and `Darts_scorer.py --help`.
- [ ] Step 2: Run `.venv/bin/pytest tests/test_cli_and_net.py -v` and confirm RED.
- [ ] Step 3: Implement networking, CLI, thin launcher, and docs.
- [ ] Step 4: Run `.venv/bin/pytest tests/test_cli_and_net.py -v` and confirm GREEN.
- [ ] Step 5: Commit Task 10.

### Task 11: Full Verification, Live Browser UI Check & Whole-Branch Review
- [ ] Step 1: Run full `.venv/bin/pytest -v` suite.
- [ ] Step 2: Launch `--demo` server on port `5055` with `/tmp/oche-verify/`, run live browser verification across Light/Dark, Match, TV, Mobile 390px, and `/calibrate`, then shut down and clean `/tmp/oche-verify`.
- [ ] Step 3: Dispatch fresh whole-branch reviewer on `git diff main..HEAD` and fix any Critical/Important findings via TDD.
- [ ] Step 4: Confirm clean `git status` and report results.
