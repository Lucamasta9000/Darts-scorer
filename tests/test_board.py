import math

import numpy as np
import pytest

from oche.board import (
    DETECTION_ROI_SCALE,
    DOUBLE_INNER_R,
    DOUBLE_OUTER_R,
    TRIPLE_INNER_R,
    TRIPLE_OUTER_R,
    CalibrationError,
    DartBoard,
    ScoreResult,
)
from oche.config import AppConfig

VALID_QUAD_640 = [(320.0, 70.0), (490.0, 240.0), (320.0, 410.0), (150.0, 240.0)]


def test_score_at_mm_bull_outer_bull_miss_and_all_cardinals():
    board = DartBoard()
    assert board.score_at_mm(0.0, 0.0) == ScoreResult(50, "BULL", 25, 2)
    assert board.score_at_mm(10.0, 0.0) == ScoreResult(25, "25", 25, 1)
    assert board.score_at_mm(0.0, 175.0) == ScoreResult(0, "MISS", 0, 0)
    assert board.score_at_mm(0.0, (TRIPLE_INNER_R + TRIPLE_OUTER_R) / 2) == ScoreResult(60, "T20", 20, 3)
    assert board.score_at_mm(0.0, (DOUBLE_INNER_R + DOUBLE_OUTER_R) / 2) == ScoreResult(40, "D20", 20, 2)
    assert board.score_at_mm(120.0, 0.0) == ScoreResult(6, "6", 6, 1)
    assert board.score_at_mm(0.0, -120.0) == ScoreResult(3, "3", 3, 1)
    assert board.score_at_mm(-120.0, 0.0) == ScoreResult(11, "11", 11, 1)


def test_score_at_mm_handles_nan_inf_and_negative_zero_angle_boundary():
    board = DartBoard()
    assert board.score_at_mm(float("nan"), 10.0) == ScoreResult(0, "MISS", 0, 0)
    assert board.score_at_mm(10.0, float("inf")) == ScoreResult(0, "MISS", 0, 0)
    res = board.score_at_mm(-1e-17, 103.0)
    assert res == ScoreResult(60, "T20", 20, 3)
    # Near exact 351..360 wrap boundary (should still be 20, never IndexError)
    angle = math.radians(-8.999999999)
    res2 = board.score_at_mm(120.0 * math.sin(angle), 120.0 * math.cos(angle))
    assert res2.segment == 20


def test_calibrate_rejects_duplicate_collinear_bowtie_counterclockwise_and_tiny_points():
    board = DartBoard()
    # Wrong count
    with pytest.raises(CalibrationError):
        board.calibrate(VALID_QUAD_640[:3])
    # Duplicate
    with pytest.raises(CalibrationError):
        board.calibrate([(320, 70), (320, 70), (320, 410), (150, 240)])
    # Collinear
    with pytest.raises(CalibrationError):
        board.calibrate([(100, 100), (200, 100), (300, 100), (400, 100)])
    # Bowtie / self-intersecting (swap Bottom and Left)
    with pytest.raises(CalibrationError):
        board.calibrate([(320, 70), (490, 240), (150, 240), (320, 410)])
    # Counter-clockwise (swap Right and Left)
    with pytest.raises(CalibrationError):
        board.calibrate([(320, 70), (150, 240), (320, 410), (490, 240)])
    # Tiny quad (< 2% of 640x480 frame area)
    with pytest.raises(CalibrationError):
        board.calibrate([(320, 220), (345, 240), (320, 260), (295, 240)], frame_size=(640, 480))
    # Out of bounds
    with pytest.raises(CalibrationError):
        board.calibrate([(320, -10), (490, 240), (320, 410), (150, 240)], frame_size=(640, 480))
    # Non-finite
    with pytest.raises(CalibrationError):
        board.calibrate([(float("nan"), 70), (490, 240), (320, 410), (150, 240)])


def test_calibrate_valid_quad_roundtrips_mm_and_pixel_and_caches_wireframe():
    board = DartBoard()
    board.calibrate(VALID_QUAD_640, frame_size=(640, 480), camera_index=0)
    assert board.is_calibrated is True
    assert board.calibration_stale is False

    x_mm, y_mm = board.pixel_to_mm(320.0, 240.0)
    assert abs(x_mm) < 1e-3 and abs(y_mm) < 1e-3

    px, py = board.mm_to_pixel(0.0, DOUBLE_OUTER_R)
    assert abs(px - 320.0) < 0.5 and abs(py - 70.0) < 0.5

    pts = board.mm_to_pixels_batch(np.array([[0.0, 0.0], [DOUBLE_OUTER_R, 0.0]], dtype=np.float32))
    assert pts.shape == (2, 2)
    assert np.allclose(pts[0], [320.0, 240.0], atol=0.5)
    assert np.allclose(pts[1], [490.0, 240.0], atol=0.5)

    wf1 = board.wireframe_geometry()
    wf2 = board.wireframe_geometry()
    assert wf1 is wf2  # cached object reused
    assert len(wf1["rings"]) == 6
    assert len(wf1["spokes"]) == 20
    assert abs(board.board_radius_px() - 170.0) < 0.5


def test_resolution_change_same_aspect_ratio_rescales_homography_accurately():
    board = DartBoard()
    board.calibrate(VALID_QUAD_640, frame_size=(640, 480), camera_index=0)

    status = board.handle_frame_geometry_change(800, 600, 0)
    assert status == "rescaled"
    assert board.calibration_stale is False
    assert board.calibration_notice is not None
    assert board.score_at_pixel(400.0, 300.0) == ScoreResult(50, "BULL", 25, 2)
    assert board.score_at_pixel(400.0, 87.5 + 4.0) == ScoreResult(40, "D20", 20, 2)


def test_resolution_change_different_aspect_ratio_marks_calibration_stale():
    board = DartBoard()
    board.calibrate(VALID_QUAD_640, frame_size=(640, 480), camera_index=0)

    status = board.handle_frame_geometry_change(1280, 720, 0)
    assert status == "invalidated"
    assert board.calibration_stale is True
    assert board.calibration_notice is not None


def test_camera_index_change_marks_calibration_stale():
    board = DartBoard()
    board.calibrate(VALID_QUAD_640, frame_size=(640, 480), camera_index=0)

    status = board.handle_frame_geometry_change(640, 480, 1)
    assert status == "invalidated"
    assert board.calibration_stale is True


def test_detection_roi_mask_covers_double_overhang_and_excludes_far_corners():
    board = DartBoard()
    board.calibrate(VALID_QUAD_640, frame_size=(640, 480), camera_index=0)

    mask = board.detection_roi_mask(480, 640, scale=DETECTION_ROI_SCALE)
    assert mask.shape == (480, 640)
    assert mask[240, 320] == 255  # bullseye inside ROI
    # Overhang 200mm above bull (y = 240 - 200 = 40) is inside 1.35 * 170 = 229.5mm ROI
    assert mask[40, 320] == 255
    # Far top-left corner outside ROI
    assert mask[5, 5] == 0
    assert board.is_tip_in_scoring_neighborhood(320.0, 40.0) is True
    assert board.is_tip_in_scoring_neighborhood(5.0, 5.0) is False


def test_load_from_config_ignores_singular_homography():
    board = DartBoard()
    cfg = AppConfig(
        homography=[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        calibrated_width=640,
        calibrated_height=480,
    )
    board.load_from_config(cfg)
    assert board.is_calibrated is False
