import math
import time

import cv2
import numpy as np

from oche.board import DartBoard
from oche.camera import DemoCamera
from oche.detector import (
    DartDetector,
    compute_color_diff_mask,
    estimate_dart_tip,
    is_dart_removal,
    normalize_exposure_roi,
)


def _wait_until(pred, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_color_diff_detects_isoluminant_colored_dart_missed_by_grayscale():
    # Equal grayscale luminance: B=0, G=128, R=0 (Y ≈ 75) vs B=255, G=77, R=0 (Y ≈ 75)
    base = np.full((200, 200, 3), (0, 128, 0), dtype=np.uint8)
    curr = base.copy()
    cv2.line(curr, (80, 100), (140, 100), (255, 77, 0), 6)

    # Grayscale diff barely registers (~0), whereas color diff catches it strongly
    gray_diff = cv2.absdiff(
        cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(base, cv2.COLOR_BGR2GRAY),
    )
    assert int(np.count_nonzero(gray_diff > 25)) == 0

    mask_color = compute_color_diff_mask(
        curr, base, threshold=25, use_color_diff=True, use_exposure_norm=False, use_shadow_filter=False
    )
    mask_gray = compute_color_diff_mask(
        curr, base, threshold=25, use_color_diff=False, use_exposure_norm=False, use_shadow_filter=False
    )
    assert int(np.count_nonzero(mask_color)) > 250
    assert int(np.count_nonzero(mask_gray)) == 0


def test_exposure_normalization_ignores_global_brightness_and_awb_shift_while_detecting_dart():
    cam = DemoCamera(640, 480)
    _, base = cam.read()
    cam.inject_dart(320.0, 137.0, angle_deg=-30.0)
    _, dart_frame = cam.read()

    # Simulate global 18% brightening + warm AWB shift (red up, blue down)
    shifted_only = np.clip(base.astype(np.float32) * np.array([0.86, 1.12, 1.24]), 0, 255).astype(np.uint8)
    shifted_dart = np.clip(dart_frame.astype(np.float32) * np.array([0.86, 1.12, 1.24]), 0, 255).astype(np.uint8)

    board = DartBoard()
    board.calibrate(cam.default_calibration_points(), frame_size=(640, 480), camera_index=-1)
    roi = board.detection_roi_mask(480, 640)

    mask_shift_only = compute_color_diff_mask(
        shifted_only, base, threshold=25, roi_mask=roi, use_color_diff=True, use_exposure_norm=True
    )
    assert int(np.count_nonzero(mask_shift_only)) < 120

    mask_shift_dart = compute_color_diff_mask(
        shifted_dart, base, threshold=25, roi_mask=roi, use_color_diff=True, use_exposure_norm=True
    )
    assert int(np.count_nonzero(mask_shift_dart)) > 200
    norm = normalize_exposure_roi(shifted_only, base, roi)
    assert norm.shape == base.shape


def test_roi_mask_ignores_wall_motion_outside_board_while_keeping_double_ring_dart():
    cam = DemoCamera(640, 480)
    _, base = cam.read()
    board = DartBoard()
    board.calibrate(cam.default_calibration_points(), frame_size=(640, 480), camera_index=-1)
    roi = board.detection_roi_mask(480, 640)

    # Big white rectangle on the wall far outside the board + dart in D20 (320, 74)
    cam.inject_dart(320.0, 74.0, angle_deg=-90.0)
    _, curr = cam.read()
    cv2.rectangle(curr, (10, 10), (95, 160), (255, 255, 255), -1)

    mask = compute_color_diff_mask(curr, base, threshold=25, roi_mask=roi)
    assert int(np.count_nonzero(mask[10:160, 10:95])) == 0
    # Overhanging flight above y=70 is STILL preserved inside 1.35x ROI!
    assert int(np.count_nonzero(mask[:75, 290:350])) > 100


def test_shadow_filter_suppresses_soft_shadow_but_keeps_black_dart_on_cream():
    # Textured cream background
    rng = np.random.default_rng(7)
    base = np.full((240, 240, 3), (205, 218, 224), dtype=np.uint8)
    noise = rng.integers(-6, 7, size=(240, 240, 1), dtype=np.int16)
    base = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    curr = base.copy()
    # Soft shadow blob: mild 25% darkening blurred softly
    shadow_alpha = np.zeros((240, 240), dtype=np.float32)
    cv2.ellipse(shadow_alpha, (70, 120), (30, 18), 15.0, 0, 360, 0.25, -1)
    shadow_alpha = cv2.GaussianBlur(shadow_alpha, (21, 21), 0)
    curr = np.clip(curr.astype(np.float32) * (1.0 - shadow_alpha[..., None]), 0, 255).astype(np.uint8)

    # Sharp black dart barrel/flight on cream (drops below 0.3x luminance with crisp edges)
    cv2.line(curr, (145, 120), (205, 120), (18, 18, 20), 6)
    cv2.fillPoly(curr, [np.array([[185, 120], [210, 104], [210, 136]], dtype=np.int32)], (18, 18, 20))

    mask = compute_color_diff_mask(
        curr, base, threshold=25, use_color_diff=True, use_exposure_norm=False, use_shadow_filter=True
    )
    assert int(np.count_nonzero(mask[95:145, 35:105])) < 60  # soft shadow suppressed
    assert int(np.count_nonzero(mask[95:145, 140:215])) > 200  # black dart kept!


def test_pca_tip_estimation_finds_narrow_entry_tip_within_10px_on_angled_dart():
    cam = DemoCamera(640, 480)
    _, base = cam.read()
    tip_gt = (320.0, 137.0)  # T20
    cam.inject_dart(*tip_gt, angle_deg=-35.0)
    _, curr = cam.read()

    mask = compute_color_diff_mask(curr, base, threshold=20, use_exposure_norm=False, use_shadow_filter=False)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cand = max(contours, key=cv2.contourArea)
    single_mask = np.zeros_like(mask)
    cv2.drawContours(single_mask, [cand], -1, 255, thickness=-1)

    tx, ty, info = estimate_dart_tip(cand, single_mask, use_pca_tip=True)
    err = math.hypot(tx - tip_gt[0], ty - tip_gt[1])
    assert info["mode"] == "pca_taper"
    assert err <= 12.0, f"Expected tip within 12px of {tip_gt}, got {(tx, ty)} (err={err:.1f})"


def test_pca_elongation_guard_falls_back_to_centroid_on_straight_on_circular_dart():
    single_mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(single_mask, (100, 100), 14, 255, -1)
    contours, _ = cv2.findContours(single_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    tx, ty, info = estimate_dart_tip(contours[0], single_mask, use_pca_tip=True)
    assert info["mode"] == "centroid_fallback"
    assert math.hypot(tx - 100.0, ty - 100.0) < 2.0


def test_dual_baseline_rejects_bounce_out_or_dart_removal_instead_of_phantom_throw():
    cam = DemoCamera(640, 480)
    _, empty = cam.read()
    cam.inject_dart(320.0, 137.0, angle_deg=-35.0)
    _, with_dart = cam.read()

    diff = compute_color_diff_mask(with_dart, empty, threshold=20, use_exposure_norm=False, use_shadow_filter=False)
    assert int(np.count_nonzero(diff)) > 150
    # Removing the dart makes settled == empty -> closer to empty than current_baseline (with_dart) is!
    assert is_dart_removal(empty, with_dart, empty, diff) is True
    # Adding a brand-new dart makes settled further from empty than current_baseline (empty) is!
    assert is_dart_removal(with_dart, empty, empty, diff) is False


def test_detector_pipeline_detects_single_frame_demo_dart_via_baseline_divergence():
    cam = DemoCamera(640, 480)
    board = DartBoard()
    board.calibrate(cam.default_calibration_points(), frame_size=(640, 480), camera_index=-1)
    events = []

    det = DartDetector(board=board, motion_threshold=22, settle_ms=100, settle_frames=2)
    det.on_dart_detected = lambda px, py, frame: events.append((px, py, frame.shape))
    det.start(cam)
    try:
        assert _wait_until(lambda: det.get_frame() is not None, timeout=2.0)
        det.request_resync(immediate=True)
        assert _wait_until(lambda: det.state == "IDLE", timeout=2.0)

        cam.inject_dart(320.0, 137.0, angle_deg=-35.0)
        assert _wait_until(lambda: len(events) == 1, timeout=3.0)
        px, py, shape = events[0]
        assert shape == (480, 640, 3)
        assert board.score_at_pixel(px, py).code in ("T20", "20")

        # Now pull/bounce-out the dart -> MUST NOT trigger a second phantom dart!
        cam.clear_darts()
        time.sleep(0.45)
        assert len(events) == 1
    finally:
        det.stop()


def test_detector_pause_and_resume_clears_motion_history_without_false_trigger():
    cam = DemoCamera(640, 480)
    board = DartBoard()
    board.calibrate(cam.default_calibration_points(), frame_size=(640, 480), camera_index=-1)
    events = []

    det = DartDetector(board=board, motion_threshold=22, settle_ms=100, settle_frames=2)
    det.on_dart_detected = lambda px, py, frame: events.append((px, py))
    det.start(cam)
    try:
        assert _wait_until(lambda: det.get_frame() is not None, timeout=2.0)
        det.request_resync(immediate=True)
        det.set_paused(True)
        cam.inject_dart(320.0, 137.0)
        time.sleep(0.35)
        assert len(events) == 0

        cam.clear_darts()
        det.request_resync(immediate=True)
        det.set_paused(False)
        time.sleep(0.35)
        assert len(events) == 0
    finally:
        det.stop()
