import json
import time
from pathlib import Path

from oche.camera import DemoCamera
from oche.server import create_app


def _make_app(tmp_path: Path, **kwargs):
    return create_app(
        config_path=tmp_path / "config.json",
        state_path=tmp_path / "game_state.json",
        start_camera=kwargs.pop("start_camera", False),
        **kwargs,
    )


def _valid_points():
    return [
        {"x": 320, "y": 70},
        {"x": 490, "y": 240},
        {"x": 320, "y": 410},
        {"x": 150, "y": 240},
    ]


def test_create_app_with_start_camera_false_has_no_hardware_side_effects(tmp_path: Path):
    app = _make_app(tmp_path, start_camera=False)
    client = app.test_client()
    res = client.get("/api/state")
    assert res.status_code == 200
    data = res.get_json()
    assert data["game"] is None
    assert data["calibrated"] is False
    assert data["demo_mode"] is False


def test_full_game_lifecycle_api_manual_correct_delete_commit_undo_and_win(tmp_path: Path):
    app = _make_app(tmp_path)
    client = app.test_client()

    res = client.post(
        "/api/new_game",
        json={"players": ["Luca", "Sam"], "start_score": 40, "double_out": True},
    )
    assert res.status_code == 200

    assert client.post("/api/manual_dart", json={"label": "20", "points": 20}).status_code == 200
    assert client.post("/api/manual_dart", json={"label": "10", "points": 10}).status_code == 200
    st = client.get("/api/state").get_json()["game"]
    d1_id = st["current_turn_darts"][0]["id"]
    assert d1_id is not None

    # Correct dart 1 from 20 to D10 -> still 30 total, 10 left
    assert client.post("/api/correct_dart", json={"id": d1_id, "label": "D10"}).status_code == 200
    # Delete dart 2 (10) -> 20 total, 20 left
    d2_id = client.get("/api/state").get_json()["game"]["current_turn_darts"][1]["id"]
    assert client.post("/api/delete_dart", json={"id": d2_id}).status_code == 200
    # Finish on D10 -> win review
    assert client.post("/api/manual_dart", json={"label": "D10"}).status_code == 200
    st_win_review = client.get("/api/state").get_json()["game"]
    assert st_win_review["turn_status"] == "win"
    assert st_win_review["finished"] is False

    # Confirm win -> finished, NOT bust
    assert client.post("/api/commit_turn").status_code == 200
    st_fin = client.get("/api/state").get_json()["game"]
    assert st_fin["finished"] is True
    assert st_fin["turn_status"] == "finished"
    assert st_fin["winner"] == "Luca"

    # Undo reopens leg
    assert client.post("/api/undo").status_code == 200
    assert client.get("/api/state").get_json()["game"]["finished"] is False


def test_malformed_json_and_invalid_inputs_return_400_json_never_500(tmp_path: Path):
    app = _make_app(tmp_path)
    client = app.test_client()

    r1 = client.post("/api/new_game", data="{bad json", content_type="application/json")
    assert r1.status_code == 400 and "error" in r1.get_json()

    r2 = client.post("/api/new_game", json={"players": ["A"], "start_score": -100})
    assert r2.status_code == 400

    assert client.post("/api/new_game", json={"players": ["A"], "start_score": 501}).status_code == 200
    r3 = client.post("/api/manual_dart", json={"label": "T25", "points": 75})
    assert r3.status_code == 400
    r4 = client.post("/api/manual_dart", json={"label": "20", "points": 999})
    assert r4.status_code == 400
    r5 = client.post("/api/calibrate", json={"points": [{"x": 1, "y": 1}]})
    assert r5.status_code == 400
    r6 = client.post("/api/correct_dart", json={"id": "nope", "label": "20"})
    assert r6.status_code == 400


def test_calibrate_endpoint_validates_points_saves_config_and_rejects_bowtie(tmp_path: Path):
    app = _make_app(tmp_path)
    client = app.test_client()

    bowtie = [
        {"x": 320, "y": 70},
        {"x": 490, "y": 240},
        {"x": 150, "y": 240},
        {"x": 320, "y": 410},
    ]
    assert client.post("/api/calibrate", json={"points": bowtie}).status_code == 400

    ok_res = client.post("/api/calibrate", json={"points": _valid_points(), "width": 640, "height": 480})
    assert ok_res.status_code == 200
    assert (tmp_path / "config.json").exists()
    st = client.get("/api/state").get_json()
    assert st["calibrated"] is True
    assert st["wireframe"]["rings"]


def test_correct_dart_via_pixel_updates_score_and_snapshot_coordinates(tmp_path: Path):
    app = _make_app(tmp_path)
    ctx = app.extensions["oche"]
    client = app.test_client()
    client.post("/api/calibrate", json={"points": _valid_points(), "width": 640, "height": 480})
    client.post("/api/new_game", json={"players": ["Luca"], "start_score": 501})

    # Simulate camera dart callback creating snapshot
    cam = DemoCamera(640, 480)
    _, frame = cam.read()
    ctx.on_dart_detected(320.0, 240.0, frame)  # BULL = 50
    st = client.get("/api/state").get_json()["game"]
    d = st["current_turn_darts"][0]
    assert d["code"] == "BULL"
    assert d["has_snapshot"] is True
    assert client.get(f"/api/dart_image/{d['id']}").status_code == 200

    # Correct pixel to T20 (320, 137)
    res = client.post("/api/correct_dart", json={"id": d["id"], "px": 320.0, "py": 137.0})
    assert res.status_code == 200
    d_after = client.get("/api/state").get_json()["game"]["current_turn_darts"][0]
    assert d_after["code"] == "T20"
    assert d_after["px"] == 320.0 and d_after["py"] == 137.0
    snap = ctx.snapshots.get(d["id"])
    assert snap is not None and snap.px == 320.0 and snap.py == 137.0


def test_turn_commit_prunes_old_snapshots_after_one_previous_turn_and_syncs_detector_pause(tmp_path: Path):
    app = _make_app(tmp_path)
    ctx = app.extensions["oche"]
    client = app.test_client()
    client.post("/api/calibrate", json={"points": _valid_points(), "width": 640, "height": 480})
    client.post("/api/new_game", json={"players": ["Luca", "Sam"], "start_score": 501})

    cam = DemoCamera(640, 480)
    _, frame = cam.read()
    ctx.on_dart_detected(320.0, 240.0, frame)
    ctx.on_dart_detected(320.0, 137.0, frame)
    ctx.on_dart_detected(320.0, 137.0, frame)
    assert ctx.detector.state == "PAUSED"  # auto-paused on dart 3 review!
    turn1_id = client.get("/api/state").get_json()["game"]["current_turn_darts"][0]["id"]

    # Commit turn 1 -> turn 1 snapshots still retained for 1-step undo, detector unpaused!
    client.post("/api/commit_turn")
    assert ctx.snapshots.has(turn1_id) is True
    assert ctx.detector.state != "PAUSED"

    # Throw & commit turn 2 -> turn 1 snapshot pruned!
    ctx.on_dart_detected(320.0, 240.0, frame)
    turn2_id = client.get("/api/state").get_json()["game"]["current_turn_darts"][0]["id"]
    client.post("/api/commit_turn")
    assert ctx.snapshots.has(turn1_id) is False
    assert ctx.snapshots.has(turn2_id) is True


def test_sse_events_endpoint_sends_initial_state_and_terminates_cleanly_on_shutdown(tmp_path: Path):
    app = _make_app(tmp_path)
    ctx = app.extensions["oche"]
    client = app.test_client()

    res = client.get("/api/events", buffered=False)
    assert res.status_code == 200
    assert "text/event-stream" in res.mimetype
    first_chunk = next(res.response).decode("utf-8")
    assert "event: state" in first_chunk
    assert '"calibrated": false' in first_chunk

    ctx.broadcaster.shutdown()
    rest = b"".join(res.response)
    res.close()
    assert rest == b"" or b"keepalive" in rest or b"event:" in rest


def test_demo_camera_throw_end_to_end_scores_dart_and_creates_snapshot(tmp_path: Path):
    app = _make_app(tmp_path, demo=True, start_camera=True)
    ctx = app.extensions["oche"]
    client = app.test_client()
    try:
        client.post("/api/new_game", json={"players": ["Luca"], "start_score": 501})
        assert client.get("/snapshot.jpg").status_code == 200
        res = client.post("/api/demo/throw", json={"px": 320.0, "py": 137.0})
        assert res.status_code == 200

        deadline = time.monotonic() + 3.0
        scored = []
        while time.monotonic() < deadline:
            g = client.get("/api/state").get_json()["game"]
            scored = g["current_turn_darts"]
            if scored:
                break
            time.sleep(0.05)

        assert len(scored) == 1
        assert scored[0]["code"] in ("T20", "20")
        assert scored[0]["has_snapshot"] is True
    finally:
        ctx.shutdown()


def test_video_feed_returns_503_when_no_camera_attached(tmp_path: Path):
    app = _make_app(tmp_path, start_camera=False)
    client = app.test_client()
    res = client.get("/video_feed")
    assert res.status_code == 503


def test_settings_endpoint_updates_detection_v2_flags_and_handles_resolution_change(tmp_path: Path):
    app = _make_app(tmp_path)
    ctx = app.extensions["oche"]
    client = app.test_client()
    client.post("/api/calibrate", json={"points": _valid_points(), "width": 640, "height": 480})

    res = client.post(
        "/api/settings",
        json={
            "motion_threshold": 35,
            "settle_ms": 400,
            "settle_frames": 5,
            "use_color_diff": True,
            "use_exposure_norm": False,
            "use_roi_mask": True,
            "use_pca_tip": True,
            "use_shadow_filter": False,
            "wireframe_overlay": True,
            "frame_width": 1280,
            "frame_height": 720,
        },
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["settings"]["motion_threshold"] == 35
    assert data["settings"]["use_exposure_norm"] is False
    assert data["settings"]["use_shadow_filter"] is False
    assert ctx.detector.motion_threshold == 35
    assert ctx.detector.settle_ms == 400
    assert ctx.board.calibration_stale is True  # 640x480 -> 1280x720 AR change!
