import json
import os
from pathlib import Path

import pytest

from oche.config import (
    SCHEMA_VERSION,
    AppConfig,
    atomic_write_json,
    load_config,
    save_config,
)


def test_load_missing_config_returns_defaults(tmp_path: Path):
    cfg = load_config(tmp_path / "config.json")
    assert cfg.schema_version == SCHEMA_VERSION
    assert cfg.camera_index == 0
    assert cfg.frame_width == 640
    assert cfg.frame_height == 480
    assert cfg.homography is None
    assert cfg.calibration_stale is False
    assert cfg.use_color_diff is True
    assert cfg.use_exposure_norm is True
    assert cfg.use_roi_mask is True
    assert cfg.use_pca_tip is True
    assert cfg.use_shadow_filter is True


def test_save_and_reload_roundtrip_utf8(tmp_path: Path):
    path = tmp_path / "config.json"
    cfg = AppConfig(
        camera_index=2,
        frame_width=1280,
        frame_height=720,
        homography=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        calibration_points_px=[[640.0, 60.0], [920.0, 360.0], [640.0, 660.0], [360.0, 360.0]],
        calibrated_width=1280,
        calibrated_height=720,
        calibrated_camera_index=2,
        calibration_notice="Verify — wireframe cafés",
        motion_threshold=32,
        settle_ms=350,
        settle_frames=5,
        use_shadow_filter=False,
        wireframe_overlay=True,
    )
    save_config(cfg, path)
    raw = path.read_text(encoding="utf-8")
    assert "Verify — wireframe cafés" in json.loads(raw)["calibration_notice"]

    reloaded = load_config(path)
    assert reloaded == cfg


def test_migrates_v1_config_preserving_valid_homography_and_setting_calibrated_size(tmp_path: Path):
    path = tmp_path / "config.json"
    v1 = {
        "homography": [[1.0, 0.0, -320.0], [0.0, -1.0, 240.0], [0.0, 0.0, 1.0]],
        "camera_index": 1,
        "frame_width": 800,
        "frame_height": 600,
    }
    path.write_text(json.dumps(v1), encoding="utf-8")

    cfg = load_config(path)
    assert cfg.schema_version == SCHEMA_VERSION
    assert cfg.camera_index == 1
    assert cfg.frame_width == 800
    assert cfg.frame_height == 600
    assert cfg.homography == v1["homography"]
    assert cfg.calibrated_width == 800
    assert cfg.calibrated_height == 600
    assert cfg.calibrated_camera_index == 1


def test_quarantines_corrupt_json_to_bak_and_returns_defaults(tmp_path: Path):
    path = tmp_path / "config.json"
    path.write_text("{not valid json", encoding="utf-8")

    cfg = load_config(path)
    assert cfg.camera_index == 0
    assert cfg.homography is None
    assert not path.exists()
    bak = tmp_path / "config.json.corrupt.bak"
    assert bak.exists()
    assert bak.read_text(encoding="utf-8") == "{not valid json"


def test_ignores_invalid_homography_shape_or_non_dict_root(tmp_path: Path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    cfg = load_config(path)
    assert cfg.homography is None
    assert (tmp_path / "config.json.corrupt.bak").exists()

    bad_h = {
        "homography": [[1.0, 2.0], [3.0, 4.0]],
        "camera_index": 0,
        "frame_width": 640,
        "frame_height": 480,
    }
    path.write_text(json.dumps(bad_h), encoding="utf-8")
    cfg2 = load_config(path)
    assert cfg2.homography is None
    assert cfg2.calibrated_width is None

    nan_h = {
        "homography": [[1.0, 0.0, float("nan")], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }
    path.write_text(json.dumps(nan_h), encoding="utf-8")
    cfg3 = load_config(path)
    assert cfg3.homography is None


def test_clamps_out_of_range_detection_settings(tmp_path: Path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "camera_index": -5,
                "frame_width": 100,
                "frame_height": 99999,
                "motion_threshold": 500,
                "settle_ms": 10,
                "settle_frames": 99,
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.camera_index == 0
    assert cfg.frame_width == 320
    assert cfg.frame_height == 2160
    assert cfg.motion_threshold == 80
    assert cfg.settle_ms == 100
    assert cfg.settle_frames == 20


def test_atomic_write_retries_on_windows_permission_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = tmp_path / "config.json"
    attempts = {"count": 0}
    real_replace = os.replace

    def flaky_replace(src, dst):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise PermissionError("locked by antivirus")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    atomic_write_json(path, {"ok": True})
    assert attempts["count"] == 3
    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True}
    assert list(tmp_path.glob("*.tmp")) == []
