"""Atomic UTF-8 JSON persistence and schema v2 configuration management."""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 2
_IO_LOCKS: dict[str, threading.Lock] = {}
_IO_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _IO_LOCKS_GUARD:
        lock = _IO_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _IO_LOCKS[key] = lock
        return lock


def _quarantine(path: Path) -> None:
    bak = path.with_name(path.name + ".corrupt.bak")
    for attempt in range(3):
        try:
            os.replace(path, bak)
            return
        except PermissionError:
            if attempt == 2:
                return
            time.sleep(0.02)
        except OSError:
            return


def atomic_write_json(path: Path | str, payload: dict[str, Any]) -> None:
    """Atomically write JSON with UTF-8 encoding, fsync, and Windows retry."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, ensure_ascii=False)
    lock = _lock_for(target)
    with lock:
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target.parent,
                prefix=target.name + ".",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(data)
                tmp.flush()
                os.fsync(tmp.fileno())

            for attempt in range(3):
                try:
                    os.replace(tmp_path, target)
                    tmp_path = None
                    return
                except PermissionError:
                    if attempt == 2:
                        raise
                    time.sleep(0.02)
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass


def load_json_safe(path: Path | str) -> dict[str, Any] | None:
    """Load a JSON object; quarantine corrupt or non-object files to .corrupt.bak."""
    target = Path(path)
    if not target.exists():
        return None
    lock = _lock_for(target)
    with lock:
        try:
            raw = target.read_text(encoding="utf-8")
            parsed = json.loads(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            _quarantine(target)
            return None
        if not isinstance(parsed, dict):
            _quarantine(target)
            return None
        return parsed


def _clamp_int(value: Any, default: int, lo: int, hi: int) -> int:
    try:
        if isinstance(value, bool):
            return default
        num = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, num))


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    return default


def _valid_homography(value: Any) -> list[list[float]] | None:
    if not isinstance(value, list) or len(value) != 3:
        return None
    matrix: list[list[float]] = []
    for row in value:
        if not isinstance(row, list) or len(row) != 3:
            return None
        parsed_row: list[float] = []
        for item in row:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                return None
            fval = float(item)
            if not math.isfinite(fval):
                return None
            parsed_row.append(fval)
        matrix.append(parsed_row)
    return matrix


def _valid_points(value: Any) -> list[list[float]] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    pts: list[list[float]] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None
        x, y = item[0], item[1]
        if (
            isinstance(x, bool)
            or isinstance(y, bool)
            or not isinstance(x, (int, float))
            or not isinstance(y, (int, float))
        ):
            return None
        fx, fy = float(x), float(y)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            return None
        pts.append([fx, fy])
    return pts


def _optional_pos_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = int(value)
    except (TypeError, ValueError):
        return None
    return num if num > 0 else None


def _optional_camera_index(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        num = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return num if -1 <= num <= 64 else None


@dataclass
class AppConfig:
    schema_version: int = SCHEMA_VERSION
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    homography: list[list[float]] | None = None
    calibration_points_px: list[list[float]] | None = None
    calibrated_width: int | None = None
    calibrated_height: int | None = None
    calibrated_camera_index: int | None = None
    calibration_stale: bool = False
    calibration_notice: str | None = None
    motion_threshold: int = 25
    settle_ms: int = 280
    settle_frames: int = 3
    use_color_diff: bool = True
    use_exposure_norm: bool = True
    use_roi_mask: bool = True
    use_pca_tip: bool = True
    use_shadow_filter: bool = True
    wireframe_overlay: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppConfig":
        raw_cam = data.get("camera_index")
        parsed_cam = _optional_camera_index(raw_cam)
        if parsed_cam is not None:
            camera_index = parsed_cam
        else:
            camera_index = 64 if (isinstance(raw_cam, int) and not isinstance(raw_cam, bool) and raw_cam > 64) else 0
        frame_width = _clamp_int(data.get("frame_width"), 640, 320, 3840)
        frame_height = _clamp_int(data.get("frame_height"), 480, 240, 2160)
        homography = _valid_homography(data.get("homography"))
        cal_points = _valid_points(data.get("calibration_points_px"))

        raw_version = data.get("schema_version")
        is_v1 = raw_version is None or raw_version == 1

        if homography is None:
            cal_width = None
            cal_height = None
            cal_cam = None
            cal_points = None
        elif is_v1:
            cal_width = _optional_pos_int(data.get("calibrated_width")) or frame_width
            cal_height = _optional_pos_int(data.get("calibrated_height")) or frame_height
            cal_cam = _optional_camera_index(data.get("calibrated_camera_index"))
            if cal_cam is None:
                cal_cam = camera_index
        else:
            cal_width = _optional_pos_int(data.get("calibrated_width"))
            cal_height = _optional_pos_int(data.get("calibrated_height"))
            cal_cam = _optional_camera_index(data.get("calibrated_camera_index"))

        notice_raw = data.get("calibration_notice")
        notice = notice_raw if isinstance(notice_raw, str) and notice_raw else None

        return cls(
            schema_version=SCHEMA_VERSION,
            camera_index=camera_index,
            frame_width=frame_width,
            frame_height=frame_height,
            homography=homography,
            calibration_points_px=cal_points,
            calibrated_width=cal_width,
            calibrated_height=cal_height,
            calibrated_camera_index=cal_cam,
            calibration_stale=_as_bool(data.get("calibration_stale"), False) if homography is not None else False,
            calibration_notice=notice if homography is not None else None,
            motion_threshold=_clamp_int(data.get("motion_threshold"), 25, 10, 80),
            settle_ms=_clamp_int(data.get("settle_ms"), 280, 100, 1500),
            settle_frames=_clamp_int(data.get("settle_frames"), 3, 2, 20),
            use_color_diff=_as_bool(data.get("use_color_diff"), True),
            use_exposure_norm=_as_bool(data.get("use_exposure_norm"), True),
            use_roi_mask=_as_bool(data.get("use_roi_mask"), True),
            use_pca_tip=_as_bool(data.get("use_pca_tip"), True),
            use_shadow_filter=_as_bool(data.get("use_shadow_filter"), True),
            wireframe_overlay=_as_bool(data.get("wireframe_overlay"), False),
        )


def load_config(path: Path | str) -> AppConfig:
    data = load_json_safe(path)
    if data is None:
        return AppConfig()
    return AppConfig.from_dict(data)


def save_config(cfg: AppConfig, path: Path | str) -> None:
    cfg.schema_version = SCHEMA_VERSION
    atomic_write_json(path, cfg.to_dict())
