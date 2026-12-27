import threading
import time
from pathlib import Path

import cv2
import numpy as np

from oche.board import DartBoard
from oche.camera import DemoCamera
from oche.config import AppConfig, load_config, save_config
from oche.detector import DartDetector, is_dart_removal
from oche.events import SnapshotStore, StateBroadcaster
from oche.server import create_app


def _valid_points():
    return [
        {"x": 320, "y": 70},
        {"x": 490, "y": 240},
        {"x": 320, "y": 410},
        {"x": 150, "y": 240},
    ]


def test_config_preserves_demo_camera_index_minus_one(tmp_path: Path):
    path = tmp_path / "config.json"
    cfg = AppConfig(camera_index=-1, calibrated_camera_index=-1, homography=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    save_config(cfg, path)
    loaded = load_config(path)
    assert loaded.camera_index == -1
    assert loaded.calibrated_camera_index == -1


def test_calibrate_in_demo_mode_records_active_camera_index_minus_one(tmp_path: Path):
    app = create_app(
        config_path=tmp_path / "config.json",
        state_path=tmp_path / "game_state.json",
        demo=True,
        start_camera=True,
    )
    ctx = app.extensions["oche"]
    try:
        client = app.test_client()
        res = client.post("/api/calibrate", json={"points": _valid_points(), "width": 640, "height": 480})
        assert res.status_code == 200
        assert ctx.board.calibrated_camera_index == -1
        saved = load_config(tmp_path / "config.json")
        assert saved.calibrated_camera_index == -1
    finally:
        ctx.shutdown()


def test_demo_settings_ar_change_keeps_calibration_stale_flag(tmp_path: Path):
    app = create_app(
        config_path=tmp_path / "config.json",
        state_path=tmp_path / "game_state.json",
        demo=True,
        start_camera=True,
    )
    ctx = app.extensions["oche"]
    try:
        client = app.test_client()
        res = client.post("/api/settings", json={"frame_width": 1280, "frame_height": 720})
        assert res.status_code == 200
        assert res.get_json()["state"]["calibration_stale"] is True
        assert ctx.board.calibration_stale is True
    finally:
        ctx.shutdown()


def test_correct_dart_truncation_evicts_orphaned_snapshots_and_commit_prunes_all(tmp_path: Path):
    app = create_app(
        config_path=tmp_path / "config.json",
        state_path=tmp_path / "game_state.json",
        start_camera=False,
    )
    ctx = app.extensions["oche"]
    client = app.test_client()
    client.post("/api/calibrate", json={"points": _valid_points(), "width": 640, "height": 480})
    client.post("/api/new_game", json={"players": ["Luca"], "start_score": 40, "double_out": True})

    cam = DemoCamera(640, 480)
    _, frame = cam.read()
    ctx.on_dart_detected(320.0, 108.0, frame)  # id=1 (single 20 -> 20 left)
    ctx.on_dart_detected(288.0, 112.0, frame)  # id=2 (single 5 -> 15 left)
    assert ctx.snapshots.has(1) and ctx.snapshots.has(2)

    # Edit dart 1 to D20 (win) -> truncates dart 2 and MUST evict snapshot id=2
    res = client.post("/api/correct_dart", json={"id": 1, "label": "D20"})
    assert res.status_code == 200
    assert ctx.snapshots.has(2) is False

    # Also verify SnapshotStore.on_turn_committed evicts any orphaned ID not in keep_ids
    store = SnapshotStore()
    store.put(99, b"orphan", 640, 480, 0, 0)
    store.put(1, b"keep", 640, 480, 0, 0)
    store.on_turn_committed([1])
    assert store.has(99) is False
    assert store.has(1) is True


def test_is_dart_removal_handles_exposure_drift_between_empty_and_settled():
    cam = DemoCamera(640, 480)
    _, empty = cam.read()
    cam.inject_dart(320.0, 137.0, angle_deg=-35.0)
    _, with_dart = cam.read()
    diff = cv2.absdiff(with_dart, empty).max(axis=2)
    mask = (diff > 20).astype(np.uint8) * 255

    # Simulate +28 global brightness jump on bounce-out frame
    drifted_empty = np.clip(empty.astype(np.int16) + 28, 0, 255).astype(np.uint8)
    assert is_dart_removal(drifted_empty, with_dart, empty, mask, use_exposure_norm=True) is True


def test_detector_ignores_frames_when_calibration_is_stale():
    cam = DemoCamera(640, 480)
    board = DartBoard()
    board.calibrate(cam.default_calibration_points(), frame_size=(640, 480), camera_index=-1)
    board.handle_frame_geometry_change(1280, 720, -1)
    assert board.calibration_stale is True

    events = []
    det = DartDetector(board=board, motion_threshold=20, settle_ms=100, settle_frames=2)
    det.on_dart_detected = lambda px, py, frame: events.append((px, py))
    det.start(cam)
    try:
        time.sleep(0.1)
        cam.inject_dart(320.0, 137.0)
        time.sleep(0.35)
        assert events == []
    finally:
        det.stop()


def test_detector_per_run_stop_event_stops_old_thread_after_restart():
    stop_seen = []

    class SlowCam:
        index = 9
        name = "Slow"

        def __init__(self, tag):
            self.tag = tag
            self.released = threading.Event()

        def open(self):
            pass

        def read(self):
            time.sleep(0.05)
            return False, None

        def actual_size(self):
            return (640, 480)

        def close(self):
            stop_seen.append(self.tag)
            self.released.set()

    det = DartDetector()
    c1 = SlowCam("cam1")
    c2 = SlowCam("cam2")
    det.start(c1)
    det.start(c2)
    assert c1.released.wait(timeout=2.0)
    det.stop()
    assert c2.released.wait(timeout=2.0)
    assert "cam1" in stop_seen and "cam2" in stop_seen


def test_broadcaster_publish_noop_after_shutdown_and_favicon_exists(tmp_path: Path):
    ev = threading.Event()
    b = StateBroadcaster(shutdown_event=ev, max_clients=2, queue_size=1)
    q = b.subscribe()
    b.shutdown()
    assert b.publish("state", {"v": 99}) == 0
    assert q.get(timeout=1.0) is None

    app = create_app(
        config_path=tmp_path / "config.json",
        state_path=tmp_path / "game_state.json",
        start_camera=False,
    )
    client = app.test_client()
    html = client.get("/").get_data(as_text=True)
    assert 'rel="icon"' in html
    assert client.post("/api/new_game", json={"players": ["A"], "start_score": float("inf")}).status_code == 400
    assert client.get("/api/state").status_code == 200


def test_demo_throw_rejects_non_finite_coordinates(tmp_path: Path):
    app = create_app(
        config_path=tmp_path / "config.json",
        state_path=tmp_path / "game_state.json",
        demo=True,
        start_camera=True,
    )
    ctx = app.extensions["oche"]
    try:
        client = app.test_client()
        client.post("/api/new_game", json={"players": ["A"], "start_score": 501})
        assert client.post("/api/demo/throw", json={"px": "bad", "py": 10}).status_code == 400
        assert client.post("/api/demo/throw", json={"px": float("nan"), "py": 10}).status_code == 400
    finally:
        ctx.shutdown()


def test_geometry_change_roundtrip_restores_calibration_stale():
    board = DartBoard()
    pts = [[320, 70], [490, 240], [320, 410], [150, 240]]
    board.calibrate(pts, frame_size=(640, 480), camera_index=0)
    assert board.handle_frame_geometry_change(1280, 720, 0) == "invalidated"
    assert board.calibration_stale is True
    assert board.handle_frame_geometry_change(640, 480, 0) == "restored"
    assert board.calibration_stale is False
    assert board.calibration_notice is None


def test_frame_encoder_cache_stopped_returns_none_and_reuses_unchanged_jpeg(tmp_path: Path):
    app = create_app(
        config_path=tmp_path / "config.json",
        state_path=tmp_path / "game_state.json",
        demo=True,
        start_camera=True,
    )
    ctx = app.extensions["oche"]
    try:
        deadline = time.monotonic() + 2.0
        while (
            (ctx.detector.get_frame() is None or ctx.detector._current_baseline_bgr is None or ctx.detector.state != "IDLE")
            and time.monotonic() < deadline
        ):
            time.sleep(0.02)
        jpg1 = ctx.encoder_cache.get_jpeg(wireframe=True, mask_mode=False)
        assert jpg1 is not None and len(jpg1) > 100
        # Wait past min_interval (0.10s) with no new frame_seq -> exact same cached bytes object!
        time.sleep(0.12)
        jpg2 = ctx.encoder_cache.get_jpeg(wireframe=True, mask_mode=False)
        assert jpg2 is jpg1
        ctx.detector.stop()
        assert ctx.encoder_cache.get_jpeg(wireframe=True, mask_mode=False) is None
    finally:
        ctx.shutdown()


def test_color_aware_idle_trigger_catches_isoluminant_colored_dart():
    # Base green (Y ≈ 75) and isoluminant blue dart (Y ≈ 75)
    base = np.full((240, 240, 3), (0, 128, 0), dtype=np.uint8)
    dart = base.copy()
    cv2.line(dart, (90, 100), (150, 100), (255, 77, 0), 8)

    det = DartDetector(motion_threshold=22, settle_ms=100, settle_frames=2, use_color_diff=True)
    half_base = det._to_half_gray(base)
    half_dart = det._to_half_gray(dart)
    with det._lock:
        det._empty_baseline_bgr = base.copy()
        det._set_current_baseline_locked(base, half_base)
        det._recent_half_gray.append(half_base)
        triggered = False
        t = 1.0
        for _ in range(4):
            det._step_locked(dart, half_dart, t)
            t += 0.05
            if det._state == "SETTLING":
                triggered = True
                break
        assert triggered is True


def test_settled_buffer_updates_maxlen_dynamically_capped_at_5():
    det = DartDetector(settle_frames=3)
    assert det._settled_buffer.maxlen == 3
    det.update_settings(settle_frames=5)
    assert det._settled_buffer.maxlen == 5
    det.update_settings(settle_frames=12)
    assert det._settled_buffer.maxlen == 5
    det.update_settings(settle_frames=2)
    assert det._settled_buffer.maxlen == 2


def test_api_settings_rejects_invalid_field_types_with_400(tmp_path: Path):
    app = create_app(
        config_path=tmp_path / "config.json",
        state_path=tmp_path / "game_state.json",
        start_camera=False,
    )
    client = app.test_client()
    assert client.post("/api/settings", json={"motion_threshold": "fast"}).status_code == 400
    assert client.post("/api/settings", json={"use_color_diff": "yes"}).status_code == 400
    assert client.post("/api/settings", json={"settle_ms": True}).status_code == 400
    assert client.post("/api/settings", json={"motion_threshold": float("nan")}).status_code == 400
    # Valid out-of-range int still clamps cleanly
    ok = client.post("/api/settings", json={"motion_threshold": 999})
    assert ok.status_code == 200
    assert ok.get_json()["settings"]["motion_threshold"] == 80


def test_is_rfc1918_exact_ranges():
    from oche.net import _is_rfc1918

    assert _is_rfc1918("10.0.0.1") is True
    assert _is_rfc1918("172.16.5.4") is True
    assert _is_rfc1918("192.168.1.42") is True
    assert _is_rfc1918("100.64.0.1") is False  # CGNAT
    assert _is_rfc1918("192.0.2.1") is False   # TEST-NET-1
    assert _is_rfc1918("127.0.0.1") is False
    assert _is_rfc1918("not-an-ip") is False


def test_save_game_rev_skips_stale_revision(tmp_path: Path):
    from oche.game import Game, load_game

    app = create_app(
        config_path=tmp_path / "config.json",
        state_path=tmp_path / "game_state.json",
        start_camera=False,
    )
    ctx = app.extensions["oche"]
    g_old = Game(["Old"], start_score=301)
    g_new = Game(["New"], start_score=501)
    ctx._save_game_rev(g_new, rev=2)
    ctx._save_game_rev(g_old, rev=1)
    loaded = load_game(tmp_path / "game_state.json")
    assert loaded is not None
    assert loaded.player_names == ["New"]
    assert loaded.start_score == 501

