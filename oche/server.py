"""Flask application factory, shared MJPEG encoder cache, SSE events, and REST API."""

from __future__ import annotations

import json
import math
import queue
import random
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request
from werkzeug.exceptions import BadRequest

from oche.board import (
    DETECTION_ROI_SCALE,
    DOUBLE_OUTER_R,
    CalibrationError,
    DartBoard,
)
from oche.camera import CameraSource, DemoCamera, OpenCVCamera, scan_cameras
from oche.config import AppConfig, load_config, save_config
from oche.detector import DartDetector
from oche.events import SnapshotStore, StateBroadcaster
from oche.game import Game, load_game, parse_dart_input, save_game

_MAX_MJPEG_VIEWERS = 8
_DEMO_TARGETS_MM = (
    (0.0, 103.0),     # T20
    (0.0, 132.0),     # 20
    (0.0, 0.0),       # BULL
    (11.0, 0.0),      # 25
    (-32.0, -98.0),   # T19
    (98.0, 32.0),     # T10 / T15 neighborhood
    (0.0, 166.0),     # D20
    (-112.0, -122.0), # D16 neighborhood
    (75.0, -75.0),    # 17 / 2 neighborhood
)


class FrameEncoderCache:
    """Encodes each overlay variant once per frame interval across all MJPEG viewers."""

    def __init__(self, ctx: "AppContext") -> None:
        self._ctx = ctx
        self._lock = threading.Lock()
        self._cache: dict[tuple[bool, bool], tuple[float, tuple[Any, ...], bytes]] = {}
        self._viewers = 0

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def enter_viewer(self) -> bool:
        with self._lock:
            if self._viewers >= _MAX_MJPEG_VIEWERS:
                return False
            self._viewers += 1
            return True

    def leave_viewer(self) -> None:
        with self._lock:
            self._viewers = max(0, self._viewers - 1)

    def _collect_markers(self, w: int, h: int) -> tuple[tuple[int, int, bool], ...]:
        with self._ctx.state_lock:
            game = self._ctx.game
            if game is None or game.finished:
                return ()
            markers: list[tuple[int, int, bool]] = []
            darts = game.current_turn_darts
            last_idx = len(darts) - 1
            for i, d in enumerate(darts):
                if d.px is not None and d.py is not None:
                    px, py = d.px, d.py
                    if d.snap_w and d.snap_h and (d.snap_w != w or d.snap_h != h):
                        px = px * (w / d.snap_w)
                        py = py * (h / d.snap_h)
                    markers.append((int(round(px)), int(round(py)), i == last_idx))
            return tuple(markers)

    def get_jpeg(self, wireframe: bool, mask_mode: bool) -> bytes | None:
        if not self._ctx.detector.is_running:
            return None

        key = (bool(wireframe), bool(mask_mode))
        min_interval = 0.25 if mask_mode else 0.10  # ~4 fps mask, ~10 fps live
        now = time.monotonic()

        frame, frame_seq = self._ctx.detector.get_frame_with_seq()
        if frame is None:
            return None

        h, w = frame.shape[:2]
        markers = self._collect_markers(w, h)
        cal_ver = self._ctx.board.geometry_version if (wireframe or mask_mode) else 0
        mask_ver = self._ctx.detector.mask_seq if mask_mode else 0
        sig: tuple[Any, ...] = (frame_seq, cal_ver, mask_ver, markers)

        with self._lock:
            cached = self._cache.get(key)
            if cached is not None and (cached[1] == sig or (now - cached[0]) < min_interval):
                return cached[2]

        overlay = frame.copy()
        if mask_mode:
            self._draw_vision_mask(overlay)
        if wireframe:
            self._draw_wireframe(overlay)
        self._draw_dart_markers(overlay, markers)

        ok, buf = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 72])
        if not ok:
            return None
        jpg = buf.tobytes()
        with self._lock:
            self._cache[key] = (now, sig, jpg)
        return jpg

    def _draw_wireframe(self, overlay: np.ndarray) -> None:
        with self._ctx.state_lock:
            is_cal = self._ctx.board.is_calibrated
            wf = self._ctx.board.wireframe_geometry() if is_cal else None
        if not wf:
            return
        for idx, ring in enumerate(wf["rings"]):
            pts = ring.reshape(-1, 1, 2)
            color = (88, 209, 48) if idx == 0 else (255, 132, 10)
            thickness = 2 if idx == 0 else 1
            cv2.polylines(overlay, [pts], True, color, thickness, cv2.LINE_AA)
        for p0, p1 in wf["spokes"]:
            cv2.line(overlay, p0, p1, (220, 200, 110), 1, cv2.LINE_AA)

    def _draw_vision_mask(self, overlay: np.ndarray) -> None:
        h, w = overlay.shape[:2]
        with self._ctx.state_lock:
            is_cal = self._ctx.board.is_calibrated
            roi = self._ctx.board.detection_roi_mask(h, w, DETECTION_ROI_SCALE) if is_cal else None
            roi_contours = (
                self._ctx.board.detection_roi_contours(h, w, DETECTION_ROI_SCALE) if is_cal else None
            )
        if roi is not None:
            outside = roi == 0
            overlay[outside] = ((overlay[outside].astype(np.uint16) * 90) >> 8).astype(np.uint8)
            if roi_contours:
                cv2.drawContours(overlay, roi_contours, -1, (88, 209, 48), 2, cv2.LINE_AA)

        dbg = self._ctx.detector.get_vision_debug_info()
        last_mask = dbg.get("last_mask")
        if last_mask is not None and last_mask.shape == (h, w):
            fg = last_mask > 0
            if np.any(fg):
                fg_px = overlay[fg].astype(np.uint16)
                tint = np.array([88, 209, 48], dtype=np.uint16)
                overlay[fg] = ((fg_px * 115 + tint * 141) >> 8).astype(np.uint8)
        tip = dbg.get("last_tip")
        tail = dbg.get("last_tail")
        if tip and tail:
            p_tip = (int(round(tip[0])), int(round(tip[1])))
            p_tail = (int(round(tail[0])), int(round(tail[1])))
            cv2.line(overlay, p_tail, p_tip, (255, 132, 10), 2, cv2.LINE_AA)
            cv2.circle(overlay, p_tip, 6, (255, 132, 10), -1, cv2.LINE_AA)
            cv2.circle(overlay, p_tip, 7, (255, 255, 255), 1, cv2.LINE_AA)

    @staticmethod
    def _draw_dart_markers(overlay: np.ndarray, markers: tuple[tuple[int, int, bool], ...]) -> None:
        for px, py, is_latest in markers:
            p = (px, py)
            color = (88, 209, 48) if is_latest else (58, 69, 255)
            cv2.circle(overlay, p, 11, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(overlay, p, 9, color, 2, cv2.LINE_AA)
            cv2.circle(overlay, p, 3, color, -1, cv2.LINE_AA)


class AppContext:
    """Shared state container with explicit lock hierarchy."""

    def __init__(
        self,
        *,
        config_path: Path,
        state_path: Path,
        demo_mode: bool = False,
        debug_detection: bool = False,
    ) -> None:
        self.config_path = Path(config_path)
        self.state_path = Path(state_path)
        self.demo_mode = bool(demo_mode)
        self.debug_detection = bool(debug_detection)

        self.state_lock = threading.Lock()
        self.camera_lock = threading.Lock()
        self._game_save_lock = threading.Lock()
        self._config_save_lock = threading.Lock()
        self._game_rev = 0
        self._persisted_game_rev = 0
        self._config_rev = 0
        self._persisted_config_rev = 0
        self.shutdown_event = threading.Event()
        self.broadcaster = StateBroadcaster(shutdown_event=self.shutdown_event)
        self.snapshots = SnapshotStore()

        self.config: AppConfig = load_config(self.config_path)
        self.board = DartBoard()
        self.board.load_from_config(self.config)

        self.game: Game | None = load_game(self.state_path)
        self.next_dart_id = self._compute_next_dart_id(self.game)
        self.user_paused = False
        self.demo_camera: DemoCamera | None = None

        self.detector = DartDetector(
            board=self.board,
            motion_threshold=self.config.motion_threshold,
            settle_ms=self.config.settle_ms,
            settle_frames=self.config.settle_frames,
            use_color_diff=self.config.use_color_diff,
            use_exposure_norm=self.config.use_exposure_norm,
            use_roi_mask=self.config.use_roi_mask,
            use_pca_tip=self.config.use_pca_tip,
            use_shadow_filter=self.config.use_shadow_filter,
            debug_detection=self.debug_detection,
        )
        self.detector.on_dart_detected = self.on_dart_detected
        self.detector.on_status_change = self._on_detector_status
        self.detector.on_geometry_change = self._on_geometry_change
        self.encoder_cache = FrameEncoderCache(self)

        # Ensure initial camera pause matches persisted game state.
        self.sync_detector_pause()

    def _snapshot_game_locked(self) -> tuple[Game, int]:
        self._game_rev += 1
        return Game.from_dict(self.game.to_dict()), self._game_rev

    def _save_game_rev(self, game_copy: Game, rev: int) -> None:
        with self._game_save_lock:
            if rev < self._persisted_game_rev:
                return
            save_game(game_copy, self.state_path)
            self._persisted_game_rev = rev

    def _snapshot_config_locked(self) -> tuple[AppConfig, int]:
        self._config_rev += 1
        return AppConfig.from_dict(self.config.to_dict()), self._config_rev

    def _save_config_rev(self, cfg_copy: AppConfig, rev: int) -> None:
        with self._config_save_lock:
            if rev < self._persisted_config_rev:
                return
            save_config(cfg_copy, self.config_path)
            self._persisted_config_rev = rev

    @staticmethod
    def _compute_next_dart_id(game: Game | None) -> int:
        if game is None:
            return 1
        max_id = 0
        for turn in game.committed_turns:
            for d in turn.darts:
                if d.dart_id and d.dart_id > max_id:
                    max_id = d.dart_id
        for d in game.current_turn_darts:
            if d.dart_id and d.dart_id > max_id:
                max_id = d.dart_id
        return max_id + 1

    def _on_detector_status(self, _state: str, _error: str | None) -> None:
        if not self.shutdown_event.is_set():
            self.broadcaster.publish("state", self.build_state_payload())

    def _on_geometry_change(self, frame_w: int, frame_h: int, cam_index: int) -> None:
        changed = False
        cfg_copy: AppConfig | None = None
        cfg_rev = 0
        with self.state_lock:
            res = self.board.handle_frame_geometry_change(frame_w, frame_h, cam_index)
            if res in ("rescaled", "invalidated", "restored"):
                self._copy_board_into_config_locked()
                cfg_copy, cfg_rev = self._snapshot_config_locked()
                changed = True
        if changed and cfg_copy is not None:
            self._save_config_rev(cfg_copy, cfg_rev)
            self.broadcaster.publish("state", self.build_state_payload())

    def _copy_board_into_config_locked(self) -> None:
        for k, v in self.board.to_config_fields().items():
            setattr(self.config, k, v)

    def sync_detector_pause(self) -> None:
        with self.state_lock:
            game_pause = self.game.should_pause_camera() if self.game is not None else False
            should_pause = self.user_paused or game_pause
        self.detector.set_paused(should_pause)

    def start_camera(self, camera_override: CameraSource | None = None, *, is_demo: bool | None = None) -> str | None:
        with self.camera_lock:
            self.encoder_cache.clear()
            use_demo = self.demo_mode if is_demo is None else bool(is_demo)
            source: CameraSource
            if camera_override is not None:
                source = camera_override
                if isinstance(camera_override, DemoCamera):
                    self.demo_camera = camera_override
                    use_demo = True
            elif use_demo or self.config.camera_index == -1:
                use_demo = True
                demo_cam = DemoCamera(width=self.config.frame_width, height=self.config.frame_height)
                self.demo_camera = demo_cam
                source = demo_cam
            else:
                self.demo_camera = None
                source = OpenCVCamera(
                    index=self.config.camera_index,
                    width=self.config.frame_width,
                    height=self.config.frame_height,
                )

            try:
                self.detector.start(source)
            except RuntimeError as exc:
                self.detector.stop()
                self.encoder_cache.clear()
                self.detector.set_error(str(exc))
                return str(exc)

            self.demo_mode = use_demo
            if isinstance(source, DemoCamera):
                cfg_copy: AppConfig | None = None
                cfg_rev = 0
                with self.state_lock:
                    needs_cal = not self.board.is_calibrated
                    if needs_cal:
                        w, h = source.actual_size()
                        self.board.calibrate(
                            source.default_calibration_points(),
                            frame_size=(w, h),
                            camera_index=-1,
                        )
                        self._copy_board_into_config_locked()
                        cfg_copy, cfg_rev = self._snapshot_config_locked()
                if cfg_copy is not None:
                    self._save_config_rev(cfg_copy, cfg_rev)

            self.detector.request_resync(immediate=isinstance(source, DemoCamera))
            self.sync_detector_pause()
            return None

    def on_dart_detected(self, px: float, py: float, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        jpg = buf.tobytes() if ok else None
        fh, fw = int(frame.shape[0]), int(frame.shape[1])

        game_copy: Game | None = None
        game_rev = 0
        should_publish = False

        with self.state_lock:
            if (
                self.game is None
                or self.game.finished
                or not self.board.is_calibrated
                or self.board.calibration_stale
                or self.game.should_pause_camera()
            ):
                return
            score = self.board.score_at_pixel(px, py)
            dart_id = self.next_dart_id
            self.next_dart_id += 1
            dart = parse_dart_input(
                segment=score.segment,
                multiplier=score.multiplier,
                manual=False,
                dart_id=dart_id,
                px=px,
                py=py,
                snap_w=fw,
                snap_h=fh,
            )
            self.game.add_dart(dart)
            if jpg is not None:
                self.snapshots.put(dart_id, jpg, fw, fh, px, py)
            game_copy, game_rev = self._snapshot_game_locked()
            should_publish = True

        if game_copy is not None:
            self._save_game_rev(game_copy, game_rev)
        self.sync_detector_pause()
        if should_publish:
            self.broadcaster.publish("state", self.build_state_payload())

    def _wireframe_payload(self) -> dict[str, Any]:
        with self.state_lock:
            return self.board.wireframe_json()

    def settings_dict(self) -> dict[str, Any]:
        with self.state_lock:
            return {
                "camera_index": self.config.camera_index,
                "frame_width": self.config.frame_width,
                "frame_height": self.config.frame_height,
                "motion_threshold": self.config.motion_threshold,
                "settle_ms": self.config.settle_ms,
                "settle_frames": self.config.settle_frames,
                "use_color_diff": self.config.use_color_diff,
                "use_exposure_norm": self.config.use_exposure_norm,
                "use_roi_mask": self.config.use_roi_mask,
                "use_pca_tip": self.config.use_pca_tip,
                "use_shadow_filter": self.config.use_shadow_filter,
                "wireframe_overlay": self.config.wireframe_overlay,
            }

    def build_state_payload(self) -> dict[str, Any]:
        with self.state_lock:
            g = self.game.state(has_snapshot_fn=self.snapshots.has) if self.game else None
            calibrated = self.board.is_calibrated
            stale = self.board.calibration_stale
            notice = self.board.calibration_notice
            cal_points = self.board.calibration_points_px
            cal_w = self.board.calibrated_width
            cal_h = self.board.calibrated_height
            user_paused = self.user_paused
            wf_on = self.config.wireframe_overlay
            demo_mode = self.demo_mode

        diag = self.detector.diagnostics()
        return {
            "game": g,
            "calibrated": calibrated,
            "calibration_stale": stale,
            "calibration_notice": notice,
            "calibration_points_px": cal_points,
            "calibrated_width": cal_w,
            "calibrated_height": cal_h,
            "wireframe": self._wireframe_payload(),
            "wireframe_overlay": wf_on,
            "camera_error": diag["camera_error"],
            "camera_connected": self.detector.is_running,
            "detector_state": diag["state"],
            "user_paused": user_paused,
            "demo_mode": demo_mode,
            "diagnostics": diag if self.debug_detection else None,
        }

    def shutdown(self) -> None:
        self.broadcaster.shutdown()
        self.detector.stop()
        self.encoder_cache.clear()


def _parse_json_object() -> tuple[dict[str, Any] | None, Any]:
    if not request.data or not request.data.strip():
        return {}, None
    try:
        data = request.get_json(force=True, silent=False)
    except (BadRequest, ValueError):
        return None, (jsonify({"error": "Invalid JSON body."}), 400)
    if not isinstance(data, dict):
        return None, (jsonify({"error": "JSON body must be an object."}), 400)
    return data, None


def create_app(
    *,
    config_path: Path | str | None = None,
    state_path: Path | str | None = None,
    demo: bool = False,
    debug_detection: bool = False,
    start_camera: bool = True,
    camera_override: CameraSource | None = None,
) -> Flask:
    base_dir = Path(__file__).resolve().parent.parent
    cfg_path = Path(config_path) if config_path is not None else base_dir / "config.json"
    st_path = Path(state_path) if state_path is not None else base_dir / "game_state.json"

    app = Flask(
        __name__,
        template_folder=str(Path(__file__).resolve().parent / "templates"),
        static_folder=str(Path(__file__).resolve().parent / "static"),
    )
    app.config["JSON_SORT_KEYS"] = False

    ctx = AppContext(
        config_path=cfg_path,
        state_path=st_path,
        demo_mode=demo,
        debug_detection=debug_detection,
    )
    app.extensions["oche"] = ctx

    if start_camera or camera_override is not None:
        ctx.start_camera(camera_override=camera_override, is_demo=demo if camera_override is None else None)

    @app.errorhandler(404)
    def _not_found(_err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Endpoint not found."}), 404
        return "Not found", 404

    @app.errorhandler(405)
    def _method_not_allowed(_err):
        return jsonify({"error": "Method not allowed."}), 405

    @app.route("/")
    def index():
        return render_template("index.html", demo_mode=ctx.demo_mode)

    @app.route("/calibrate")
    def calibrate_page():
        return render_template("calibrate.html", demo_mode=ctx.demo_mode)

    @app.route("/favicon.ico")
    def favicon():
        return Response(status=204)

    @app.route("/video_feed")
    def video_feed():
        if not ctx.detector.is_running:
            return jsonify({"error": "No camera available."}), 503
        if not ctx.encoder_cache.enter_viewer():
            return jsonify({"error": "Too many active video viewers."}), 429

        wireframe = request.args.get("wireframe", "0") == "1"
        mask_mode = request.args.get("mask", "0") == "1"
        interval = 0.25 if mask_mode else 0.10

        def generate():
            try:
                while not ctx.shutdown_event.is_set() and ctx.detector.is_running:
                    jpg = ctx.encoder_cache.get_jpeg(wireframe, mask_mode)
                    if jpg is not None:
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            b"Cache-Control: no-cache\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
                    if ctx.shutdown_event.wait(interval):
                        break
            finally:
                ctx.encoder_cache.leave_viewer()

        return Response(
            generate(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate", "X-Accel-Buffering": "no"},
        )

    @app.route("/snapshot.jpg")
    def snapshot():
        frame = ctx.detector.get_frame()
        if frame is None:
            return jsonify({"error": "No camera frame available."}), 503
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            return jsonify({"error": "Could not encode camera snapshot."}), 500
        return Response(
            buf.tobytes(),
            mimetype="image/jpeg",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @app.route("/api/dart_image/<int:dart_id>")
    def dart_image(dart_id: int):
        snap = ctx.snapshots.get(dart_id)
        if snap is None:
            return jsonify({"error": "Snapshot not available."}), 404
        return Response(
            snap.jpeg,
            mimetype="image/jpeg",
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @app.route("/api/events")
    def api_events():
        sub = ctx.broadcaster.subscribe()
        if sub is None:
            return jsonify({"error": "Too many live clients connected."}), 503

        def stream():
            try:
                initial = ctx.build_state_payload()
                seq = ctx.broadcaster.seq
                yield f"id: {seq}\nevent: state\ndata: {json.dumps(initial)}\n\n"
                while not ctx.shutdown_event.is_set():
                    try:
                        msg = sub.get(timeout=15.0)
                    except queue.Empty:
                        yield ": keepalive\n\n"
                        continue
                    if msg is None:
                        break
                    yield f"id: {msg['seq']}\nevent: {msg['type']}\ndata: {json.dumps(msg['payload'])}\n\n"
            finally:
                ctx.broadcaster.unsubscribe(sub)

        return Response(
            stream(),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.route("/api/state")
    def api_state():
        return jsonify(ctx.build_state_payload())

    @app.route("/api/new_game", methods=["POST"])
    def api_new_game():
        data, err = _parse_json_object()
        if err:
            return err
        players = data.get("players", ["Player 1"])
        if not isinstance(players, list):
            return jsonify({"error": "'players' must be a list of names."}), 400
        try:
            raw_start = data.get("start_score", 501)
            if isinstance(raw_start, bool) or (isinstance(raw_start, float) and not math.isfinite(raw_start)):
                raise ValueError("start_score must be a finite integer.")
            start_score = int(raw_start)
            double_out = bool(data.get("double_out", False))
            new_game = Game(players, start_score=start_score, double_out=double_out)
        except (TypeError, ValueError, OverflowError) as exc:
            return jsonify({"error": str(exc)}), 400

        with ctx.state_lock:
            ctx.game = new_game
            ctx.next_dart_id = 1
            ctx.user_paused = False
            ctx.snapshots.clear()
            game_copy, game_rev = ctx._snapshot_game_locked()
        ctx._save_game_rev(game_copy, game_rev)
        if ctx.demo_camera is not None:
            ctx.demo_camera.clear_darts()
        ctx.detector.request_resync(immediate=ctx.demo_mode)
        ctx.sync_detector_pause()
        payload = ctx.build_state_payload()
        ctx.broadcaster.publish("state", payload)
        return jsonify({"ok": True, "state": payload})

    @app.route("/api/manual_dart", methods=["POST"])
    def api_manual_dart():
        data, err = _parse_json_object()
        if err:
            return err
        try:
            dart = parse_dart_input(
                points=data.get("points"),
                label=data.get("label") or data.get("code"),
                segment=data.get("segment"),
                multiplier=data.get("multiplier"),
                manual=True,
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        with ctx.state_lock:
            if ctx.game is None:
                return jsonify({"error": "No game in progress."}), 400
            dart.dart_id = ctx.next_dart_id
            ctx.next_dart_id += 1
            try:
                ctx.game.add_dart(dart)
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400
            game_copy, game_rev = ctx._snapshot_game_locked()

        ctx._save_game_rev(game_copy, game_rev)
        ctx.sync_detector_pause()
        payload = ctx.build_state_payload()
        ctx.broadcaster.publish("state", payload)
        return jsonify({"ok": True, "state": payload})

    @app.route("/api/correct_dart", methods=["POST"])
    def api_correct_dart():
        data, err = _parse_json_object()
        if err:
            return err
        raw_id = data.get("id")
        if raw_id is None or isinstance(raw_id, bool):
            return jsonify({"error": "Provide a valid integer dart 'id'."}), 400
        try:
            if isinstance(raw_id, float) and not math.isfinite(raw_id):
                raise ValueError("id must be finite.")
            dart_id = int(raw_id)
        except (TypeError, ValueError, OverflowError):
            return jsonify({"error": "Provide a valid integer dart 'id'."}), 400

        new_px: float | None = None
        new_py: float | None = None
        new_snap_w: int | None = None
        new_snap_h: int | None = None

        if "px" in data and "py" in data:
            try:
                raw_px, raw_py = data["px"], data["py"]
                if isinstance(raw_px, bool) or isinstance(raw_py, bool):
                    raise ValueError("Coordinates must be numeric.")
                new_px = float(raw_px)
                new_py = float(raw_py)
                if not (math.isfinite(new_px) and math.isfinite(new_py)):
                    raise ValueError("Coordinates must be finite.")
            except (TypeError, ValueError, OverflowError) as exc:
                return jsonify({"error": str(exc)}), 400

            with ctx.state_lock:
                if not ctx.board.is_calibrated:
                    return jsonify({"error": "Board is not calibrated yet."}), 400
                if ctx.board.calibration_stale:
                    return jsonify({"error": "Calibration is stale — recalibrate before tapping a snapshot."}), 400
                snap = ctx.snapshots.get(dart_id)
                map_x, map_y = new_px, new_py
                if snap is not None:
                    new_snap_w, new_snap_h = snap.width, snap.height
                    if ctx.board.calibrated_width and ctx.board.calibrated_height:
                        if snap.width != ctx.board.calibrated_width or snap.height != ctx.board.calibrated_height:
                            map_x = new_px * (ctx.board.calibrated_width / snap.width)
                            map_y = new_py * (ctx.board.calibrated_height / snap.height)
                score = ctx.board.score_at_pixel(map_x, map_y)
            new_dart = parse_dart_input(
                segment=score.segment,
                multiplier=score.multiplier,
                manual=False,
                px=new_px,
                py=new_py,
                snap_w=new_snap_w,
                snap_h=new_snap_h,
            )
        else:
            try:
                new_dart = parse_dart_input(
                    points=data.get("points"),
                    label=data.get("label") or data.get("code"),
                    segment=data.get("segment"),
                    multiplier=data.get("multiplier"),
                    manual=True,
                )
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400

        with ctx.state_lock:
            if ctx.game is None:
                return jsonify({"error": "No game in progress."}), 400
            if not ctx.game.correct_dart(dart_id, new_dart):
                return jsonify({"error": "That dart can no longer be edited."}), 400
            for trunc_id in ctx.game.last_truncated_dart_ids:
                ctx.snapshots.remove(trunc_id)
            if new_px is not None and new_py is not None:
                ctx.snapshots.update_point(dart_id, new_px, new_py)
            game_copy, game_rev = ctx._snapshot_game_locked()

        ctx._save_game_rev(game_copy, game_rev)
        ctx.sync_detector_pause()
        payload = ctx.build_state_payload()
        ctx.broadcaster.publish("state", payload)
        return jsonify({"ok": True, "state": payload})

    @app.route("/api/delete_dart", methods=["POST"])
    def api_delete_dart():
        data, err = _parse_json_object()
        if err:
            return err
        raw_id = data.get("id")
        if raw_id is None or isinstance(raw_id, bool):
            return jsonify({"error": "Provide a valid integer dart 'id'."}), 400
        try:
            if isinstance(raw_id, float) and not math.isfinite(raw_id):
                raise ValueError("id must be finite.")
            dart_id = int(raw_id)
        except (TypeError, ValueError, OverflowError):
            return jsonify({"error": "Provide a valid integer dart 'id'."}), 400

        with ctx.state_lock:
            if ctx.game is None:
                return jsonify({"error": "No game in progress."}), 400
            if not ctx.game.delete_dart(dart_id):
                return jsonify({"error": "That dart could not be found in the current visit."}), 400
            ctx.snapshots.remove(dart_id)
            game_copy, game_rev = ctx._snapshot_game_locked()

        ctx._save_game_rev(game_copy, game_rev)
        ctx.sync_detector_pause()
        payload = ctx.build_state_payload()
        ctx.broadcaster.publish("state", payload)
        return jsonify({"ok": True, "state": payload})

    @app.route("/api/undo", methods=["POST"])
    def api_undo():
        with ctx.state_lock:
            if ctx.game is None:
                return jsonify({"error": "No game in progress."}), 400
            result = ctx.game.undo()
            if result["removed_dart_id"] is not None:
                ctx.snapshots.remove(result["removed_dart_id"])
            game_copy, game_rev = ctx._snapshot_game_locked()
        ctx._save_game_rev(game_copy, game_rev)
        ctx.sync_detector_pause()
        payload = ctx.build_state_payload()
        ctx.broadcaster.publish("state", payload)
        return jsonify({"ok": result["ok"], "kind": result["kind"], "state": payload})

    @app.route("/api/commit_turn", methods=["POST"])
    @app.route("/api/end_turn", methods=["POST"])
    def api_commit_turn():
        with ctx.state_lock:
            if ctx.game is None:
                return jsonify({"error": "No game in progress."}), 400
            try:
                record, dart_ids = ctx.game.commit_turn()
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400
            ctx.snapshots.on_turn_committed(dart_ids)
            game_copy, game_rev = ctx._snapshot_game_locked()
        ctx._save_game_rev(game_copy, game_rev)
        if ctx.demo_camera is not None:
            ctx.demo_camera.clear_darts()
        if not game_copy.finished:
            ctx.detector.request_resync(immediate=ctx.demo_mode)
        ctx.sync_detector_pause()
        payload = ctx.build_state_payload()
        ctx.broadcaster.publish("state", payload)
        return jsonify({"ok": True, "busted": record.busted, "won": record.won, "state": payload})

    @app.route("/api/reset_board", methods=["POST"])
    def api_reset_board():
        if ctx.demo_camera is not None:
            ctx.demo_camera.clear_darts()
        ctx.detector.request_resync(immediate=ctx.demo_mode)
        payload = ctx.build_state_payload()
        ctx.broadcaster.publish("state", payload)
        return jsonify({"ok": True, "state": payload})

    @app.route("/api/pause", methods=["POST"])
    def api_pause():
        data, err = _parse_json_object()
        if err:
            return err
        with ctx.state_lock:
            if "paused" in data:
                ctx.user_paused = bool(data["paused"])
            else:
                ctx.user_paused = not ctx.user_paused
        ctx.sync_detector_pause()
        payload = ctx.build_state_payload()
        ctx.broadcaster.publish("state", payload)
        return jsonify({"ok": True, "user_paused": payload["user_paused"], "state": payload})

    @app.route("/api/calibrate", methods=["POST"])
    def api_calibrate():
        data, err = _parse_json_object()
        if err:
            return err
        raw_points = data.get("points")
        if not isinstance(raw_points, list) or len(raw_points) != 4:
            return jsonify({"error": "Provide exactly 4 points: Top, Right, Bottom, Left."}), 400
        try:
            pts = []
            for p in raw_points:
                rx, ry = p["x"], p["y"]
                if isinstance(rx, bool) or isinstance(ry, bool):
                    raise ValueError("Coordinates cannot be booleans.")
                fx, fy = float(rx), float(ry)
                if not (math.isfinite(fx) and math.isfinite(fy)):
                    raise ValueError("Coordinates must be finite.")
                pts.append((fx, fy))
        except (KeyError, TypeError, ValueError, OverflowError):
            return jsonify({"error": "Each point must have finite numeric 'x' and 'y' values."}), 400

        frame = ctx.detector.get_frame()
        if frame is not None:
            frame_size = (int(frame.shape[1]), int(frame.shape[0]))
        elif "width" in data and "height" in data:
            try:
                rw, rh = data["width"], data["height"]
                if isinstance(rw, bool) or isinstance(rh, bool):
                    raise ValueError("Invalid dimensions.")
                if (isinstance(rw, float) and not math.isfinite(rw)) or (
                    isinstance(rh, float) and not math.isfinite(rh)
                ):
                    raise ValueError("Invalid dimensions.")
                fw, fh = int(rw), int(rh)
                if fw <= 0 or fh <= 0:
                    raise ValueError("Dimensions must be positive.")
                frame_size = (fw, fh)
            except (TypeError, ValueError, OverflowError):
                return jsonify({"error": "Invalid frame width/height."}), 400
        else:
            frame_size = (ctx.config.frame_width, ctx.config.frame_height)

        active_cam = ctx.detector.active_camera
        with ctx.state_lock:
            cam_idx = active_cam.index if active_cam is not None else ctx.config.camera_index
            try:
                ctx.board.calibrate(pts, frame_size=frame_size, camera_index=cam_idx)
            except CalibrationError as exc:
                return jsonify({"error": str(exc)}), 400
            ctx._copy_board_into_config_locked()
            cfg_copy, cfg_rev = ctx._snapshot_config_locked()

        ctx._save_config_rev(cfg_copy, cfg_rev)
        ctx.detector.request_resync(immediate=ctx.demo_mode)
        payload = ctx.build_state_payload()
        ctx.broadcaster.publish("state", payload)
        return jsonify({"ok": True, "state": payload})

    @app.route("/api/cameras")
    def api_cameras():
        active_cam = ctx.detector.active_camera
        active_idx = active_cam.index if active_cam is not None else None
        active_name = active_cam.name if active_cam is not None else None
        cams = scan_cameras(active_index=active_idx, active_name=active_name)
        return jsonify({"cameras": cams, "active_index": active_idx})

    @app.route("/api/camera", methods=["POST"])
    def api_camera():
        data, err = _parse_json_object()
        if err:
            return err
        raw_idx = data.get("index")
        if raw_idx is None or isinstance(raw_idx, bool):
            return jsonify({"error": "Missing integer 'index'."}), 400
        try:
            if isinstance(raw_idx, float) and not math.isfinite(raw_idx):
                raise ValueError("index must be finite.")
            idx = int(raw_idx)
        except (TypeError, ValueError, OverflowError):
            return jsonify({"error": "Camera 'index' must be an integer."}), 400
        if idx < -1 or idx > 64:
            return jsonify({"error": "Camera 'index' out of range."}), 400

        with ctx.state_lock:
            ctx.config.camera_index = idx
            cfg_copy, cfg_rev = ctx._snapshot_config_locked()
        ctx._save_config_rev(cfg_copy, cfg_rev)

        cam_err = ctx.start_camera(is_demo=(idx == -1))
        payload = ctx.build_state_payload()
        ctx.broadcaster.publish("state", payload)
        return jsonify({"ok": cam_err is None, "error": cam_err, "state": payload})

    @app.route("/api/camera/retry", methods=["POST"])
    def api_camera_retry():
        cam_err = ctx.start_camera()
        payload = ctx.build_state_payload()
        ctx.broadcaster.publish("state", payload)
        return jsonify({"ok": cam_err is None, "error": cam_err, "state": payload})

    @app.route("/api/settings", methods=["GET", "POST"])
    def api_settings():
        if request.method == "GET":
            return jsonify({"settings": ctx.settings_dict()})

        data, err = _parse_json_object()
        if err:
            return err

        int_keys = (
            "frame_width",
            "frame_height",
            "motion_threshold",
            "settle_ms",
            "settle_frames",
        )
        bool_keys = (
            "use_color_diff",
            "use_exposure_norm",
            "use_roi_mask",
            "use_pca_tip",
            "use_shadow_filter",
            "wireframe_overlay",
        )
        validated: dict[str, Any] = {}
        for key in int_keys:
            if key in data:
                raw_val = data[key]
                if isinstance(raw_val, bool):
                    return jsonify({"error": f"'{key}' must be an integer."}), 400
                try:
                    if isinstance(raw_val, float) and not math.isfinite(raw_val):
                        raise ValueError("not finite")
                    validated[key] = int(raw_val)
                except (TypeError, ValueError, OverflowError):
                    return jsonify({"error": f"'{key}' must be a finite integer."}), 400
        for key in bool_keys:
            if key in data:
                raw_val = data[key]
                if not isinstance(raw_val, bool):
                    return jsonify({"error": f"'{key}' must be a boolean."}), 400
                validated[key] = raw_val

        res_changed = False
        active_cam = ctx.detector.active_camera
        with ctx.state_lock:
            merged = ctx.config.to_dict()
            merged.update(validated)
            new_cfg = AppConfig.from_dict(merged)
            res_changed = (
                new_cfg.frame_width != ctx.config.frame_width
                or new_cfg.frame_height != ctx.config.frame_height
            )
            ctx.config = new_cfg
            if res_changed:
                cam_idx = active_cam.index if active_cam is not None else new_cfg.camera_index
                ctx.board.handle_frame_geometry_change(
                    new_cfg.frame_width,
                    new_cfg.frame_height,
                    cam_idx,
                )
                ctx._copy_board_into_config_locked()
            cfg_copy, cfg_rev = ctx._snapshot_config_locked()

        ctx.detector.update_settings(
            motion_threshold=cfg_copy.motion_threshold,
            settle_ms=cfg_copy.settle_ms,
            settle_frames=cfg_copy.settle_frames,
            use_color_diff=cfg_copy.use_color_diff,
            use_exposure_norm=cfg_copy.use_exposure_norm,
            use_roi_mask=cfg_copy.use_roi_mask,
            use_pca_tip=cfg_copy.use_pca_tip,
            use_shadow_filter=cfg_copy.use_shadow_filter,
        )
        ctx._save_config_rev(cfg_copy, cfg_rev)

        if res_changed and ctx.detector.is_running:
            ctx.start_camera()

        payload = ctx.build_state_payload()
        ctx.broadcaster.publish("state", payload)
        return jsonify({"ok": True, "settings": ctx.settings_dict(), "state": payload})

    @app.route("/api/demo/throw", methods=["POST"])
    def api_demo_throw():
        if ctx.demo_camera is None:
            return jsonify({"error": "Demo camera is not active."}), 400
        data, err = _parse_json_object()
        if err:
            return err
        with ctx.state_lock:
            if ctx.game is None:
                return jsonify({"error": "Start a game before throwing demo darts."}), 400
            if ctx.game.should_pause_camera():
                return jsonify({"error": "Turn paused — pull darts or edit a slot first."}), 400
            if "px" in data and "py" in data:
                try:
                    raw_px, raw_py = data["px"], data["py"]
                    if isinstance(raw_px, bool) or isinstance(raw_py, bool):
                        raise ValueError("Coordinates must be numeric.")
                    px, py = float(raw_px), float(raw_py)
                    if not (math.isfinite(px) and math.isfinite(py)):
                        raise ValueError("Coordinates must be finite.")
                except (TypeError, ValueError, OverflowError) as exc:
                    return jsonify({"error": str(exc)}), 400
            elif ctx.board.is_calibrated:
                tx_mm, ty_mm = random.choice(_DEMO_TARGETS_MM)
                px, py = ctx.board.mm_to_pixel(tx_mm, ty_mm)
            else:
                w, h = ctx.demo_camera.actual_size()
                px, py = w / 2.0, h / 2.0 - 60.0
        # Ensure any immediately preceding clear/new-game resync locks the empty board first.
        deadline = time.monotonic() + 0.5
        while ctx.detector.state == "RESYNCING" and time.monotonic() < deadline:
            time.sleep(0.01)

        angle = random.uniform(-65.0, -15.0)
        palette = [(235, 132, 10), (58, 69, 255), (88, 209, 48)]
        ctx.demo_camera.inject_dart(px, py, angle_deg=angle, flight_color_bgr=random.choice(palette))
        return jsonify({"ok": True, "px": px, "py": py})

    return app
