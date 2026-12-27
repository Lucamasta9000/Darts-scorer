import cv2
import numpy as np

from oche.camera import (
    DemoCamera,
    backend_candidates_for_platform,
    is_linux_isp_node,
    scan_cameras,
)


def test_backend_candidates_windows_prefers_dshow_before_msmf_and_any():
    cands = backend_candidates_for_platform("win32")
    names = [name for name, _ in cands]
    assert names == ["DSHOW", "MSMF", "ANY"]


def test_backend_candidates_linux_prefers_v4l2_before_any():
    cands = backend_candidates_for_platform("linux")
    names = [name for name, _ in cands]
    assert names == ["V4L2", "ANY"]


def test_linux_isp_node_filter_skips_pi_codec_devices():
    assert is_linux_isp_node("bcm2835-isp") is True
    assert is_linux_isp_node("rpi-hevc-dec") is True
    assert is_linux_isp_node("pispbe") is True
    assert is_linux_isp_node("USB HD Webcam: USB HD Webcam") is False


def test_demo_camera_renders_board_and_injects_and_clears_tapered_dart():
    cam = DemoCamera(width=640, height=480)
    assert cam.actual_size() == (640, 480)
    pts = cam.default_calibration_points()
    assert len(pts) == 4

    ok1, f_empty = cam.read()
    assert ok1 is True
    assert f_empty.shape == (480, 640, 3)

    cam.inject_dart(320.0, 137.0, angle_deg=-35.0)
    ok2, f_dart = cam.read()
    assert ok2 is True
    diff = cv2.absdiff(f_empty, f_dart)
    changed_px = int(np.count_nonzero(diff.max(axis=2) > 20))
    assert 120 < changed_px < 4000

    cam.clear_darts()
    ok3, f_cleared = cam.read()
    assert ok3 is True
    assert int(np.count_nonzero(cv2.absdiff(f_empty, f_cleared))) == 0
    cam.close()


def test_scan_cameras_preserves_active_camera_without_reopening_and_includes_demo(monkeypatch):
    opened = []

    class FakeCap:
        def __init__(self, idx, backend):
            opened.append(idx)
            self._open = False

        def isOpened(self):
            return self._open

        def read(self):
            return False, None

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    cams = scan_cameras(active_index=1, active_name="Active Cam", max_indices=3, platform_name="win32")
    assert 1 not in opened  # never re-opened active index!
    indices = [c["index"] for c in cams]
    assert 1 in indices
    assert -1 in indices  # Demo mode entry
    active = next(c for c in cams if c["index"] == 1)
    assert active["active"] is True
    assert active["name"] == "Active Cam"
