"""WDF dartboard geometry, strict homography calibration, and resolution handling."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np

from oche.config import AppConfig

BULL_INNER_R = 6.35
BULL_OUTER_R = 15.9
TRIPLE_INNER_R = 99.0
TRIPLE_OUTER_R = 107.0
DOUBLE_INNER_R = 162.0
DOUBLE_OUTER_R = 170.0
DETECTION_ROI_SCALE = 1.35
TIP_ACCEPT_SCALE = 1.22

SEGMENTS: tuple[int, ...] = (
    20, 1, 18, 4, 13, 6, 10, 15, 2, 17,
    3, 19, 7, 16, 8, 11, 14, 9, 12, 5,
)

CALIBRATION_TARGETS_MM: tuple[tuple[float, float], ...] = (
    (0.0, DOUBLE_OUTER_R),    # Top (outer double 20 wire)
    (DOUBLE_OUTER_R, 0.0),    # Right (outer double 6 wire)
    (0.0, -DOUBLE_OUTER_R),   # Bottom (outer double 3 wire)
    (-DOUBLE_OUTER_R, 0.0),   # Left (outer double 11 wire)
)


class CalibrationError(ValueError):
    """Raised when calibration points or homography matrices are invalid."""


@dataclass(frozen=True)
class ScoreResult:
    points: int
    code: str
    segment: int
    multiplier: int


def _signed_area(points: list[tuple[float, float]]) -> float:
    # In image coords (x right, y down), Top->Right->Bottom->Left is clockwise
    # and yields positive shoelace sum.
    total = 0.0
    n = len(points)
    for i in range(n):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % n]
        total += x0 * y1 - x1 * y0
    return 0.5 * total


def _is_matrix_usable(h: np.ndarray) -> bool:
    if h.shape != (3, 3) or not np.all(np.isfinite(h)):
        return False
    det = float(np.linalg.det(h))
    if abs(det) <= 1e-9:
        return False
    cond = float(np.linalg.cond(h))
    return math.isfinite(cond) and cond < 1e6


def _validate_quad(
    pixel_points: Sequence[Sequence[float]],
    frame_size: tuple[int, int] | None = None,
) -> list[tuple[float, float]]:
    if len(pixel_points) != 4:
        raise CalibrationError("Provide exactly 4 points: Top, Right, Bottom, Left.")

    pts: list[tuple[float, float]] = []
    for raw in pixel_points:
        if len(raw) != 2:
            raise CalibrationError("Each calibration point must have x and y coordinates.")
        x, y = float(raw[0]), float(raw[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise CalibrationError("Calibration coordinates must be finite numbers.")
        if frame_size is not None:
            fw, fh = frame_size
            if x < 0.0 or x > float(fw) or y < 0.0 or y > float(fh):
                raise CalibrationError("Calibration points must lie inside the camera frame.")
        pts.append((x, y))

    for i in range(4):
        for j in range(i + 1, 4):
            dist = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
            if dist <= 20.0:
                raise CalibrationError("Calibration points must be spaced more than 20 pixels apart.")

    crosses: list[float] = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        p2 = pts[(i + 2) % 4]
        ux, uy = p1[0] - p0[0], p1[1] - p0[1]
        vx, vy = p2[0] - p1[0], p2[1] - p1[1]
        crosses.append(ux * vy - uy * vx)

    if any(c <= 0.0 for c in crosses):
        raise CalibrationError(
            "Points must form a convex clockwise quad in order: Top, Right, Bottom, Left."
        )

    contour = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(contour):
        raise CalibrationError("Calibration points must form a convex quadrilateral.")

    area = _signed_area(pts)
    min_area = 400.0
    if frame_size is not None:
        fw, fh = frame_size
        min_area = max(min_area, 0.02 * float(fw) * float(fh))
    if area <= min_area:
        raise CalibrationError("Calibration area is too small; place points on the outer double wire.")

    return pts


class DartBoard:
    """Holds validated homography state and maps between pixel and dartboard coordinates."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.homography: np.ndarray | None = None
        self._h_inv: np.ndarray | None = None
        self.calibration_points_px: list[list[float]] | None = None
        self.calibrated_width: int | None = None
        self.calibrated_height: int | None = None
        self.calibrated_camera_index: int | None = None
        self.calibration_stale: bool = False
        self.calibration_notice: str | None = None
        self._wireframe_cache: dict[int, dict[str, Any]] = {}
        self._wireframe_json_cache: dict[int, dict[str, Any]] = {}
        self._roi_cache: dict[tuple[int, int, float], np.ndarray] = {}
        self._roi_contours_cache: dict[tuple[int, int, float], list[np.ndarray]] = {}
        self._radius_px_cache: float | None = None
        self._geometry_version: int = 0

    @property
    def is_calibrated(self) -> bool:
        with self._lock:
            return self.homography is not None and self._h_inv is not None

    @property
    def geometry_version(self) -> int:
        with self._lock:
            return self._geometry_version

    def _invalidate_caches(self) -> None:
        self._wireframe_cache.clear()
        self._wireframe_json_cache.clear()
        self._roi_cache.clear()
        self._roi_contours_cache.clear()
        self._radius_px_cache = None
        self._geometry_version += 1

    def _set_homography(self, h: np.ndarray) -> None:
        h64 = np.asarray(h, dtype=np.float64)
        if not _is_matrix_usable(h64):
            raise CalibrationError("Calibration matrix is singular or poorly conditioned.")
        h_inv = np.linalg.inv(h64)
        if not np.all(np.isfinite(h_inv)):
            raise CalibrationError("Inverse calibration matrix is not finite.")
        self.homography = h64
        self._h_inv = h_inv
        self._invalidate_caches()

    def clear_calibration(self, notice: str | None = None) -> None:
        with self._lock:
            self.homography = None
            self._h_inv = None
            self.calibration_points_px = None
            self.calibrated_width = None
            self.calibrated_height = None
            self.calibrated_camera_index = None
            self.calibration_stale = False
            self.calibration_notice = notice
            self._invalidate_caches()

    def load_from_config(self, cfg: AppConfig) -> None:
        with self._lock:
            if cfg.homography is None:
                self.clear_calibration()
                return
            try:
                self._set_homography(np.array(cfg.homography, dtype=np.float64))
            except CalibrationError:
                self.clear_calibration(notice="Saved calibration was invalid. Please recalibrate.")
                return
            self.calibration_points_px = (
                [[float(p[0]), float(p[1])] for p in cfg.calibration_points_px]
                if cfg.calibration_points_px is not None
                else None
            )
            self.calibrated_width = cfg.calibrated_width
            self.calibrated_height = cfg.calibrated_height
            self.calibrated_camera_index = cfg.calibrated_camera_index
            self.calibration_stale = bool(cfg.calibration_stale)
            self.calibration_notice = cfg.calibration_notice

    def to_config_fields(self) -> dict[str, Any]:
        with self._lock:
            return {
                "homography": self.homography.tolist() if self.homography is not None else None,
                "calibration_points_px": (
                    [[float(p[0]), float(p[1])] for p in self.calibration_points_px]
                    if self.calibration_points_px is not None
                    else None
                ),
                "calibrated_width": self.calibrated_width,
                "calibrated_height": self.calibrated_height,
                "calibrated_camera_index": self.calibrated_camera_index,
                "calibration_stale": self.calibration_stale,
                "calibration_notice": self.calibration_notice,
            }

    def calibrate(
        self,
        pixel_points: Sequence[Sequence[float]],
        frame_size: tuple[int, int] | None = None,
        camera_index: int | None = None,
    ) -> None:
        pts = _validate_quad(pixel_points, frame_size=frame_size)
        src = np.array(pts, dtype=np.float32)
        dst = np.array(CALIBRATION_TARGETS_MM, dtype=np.float32)
        try:
            h = cv2.getPerspectiveTransform(src, dst)
        except cv2.error as exc:
            raise CalibrationError(f"Could not compute perspective transform: {exc}") from exc

        with self._lock:
            self._set_homography(h)
            self.calibration_points_px = [[float(x), float(y)] for x, y in pts]
            if frame_size is not None:
                self.calibrated_width = int(frame_size[0])
                self.calibrated_height = int(frame_size[1])
            self.calibrated_camera_index = int(camera_index) if camera_index is not None else None
            self.calibration_stale = False
            self.calibration_notice = None

    def handle_frame_geometry_change(
        self,
        frame_w: int,
        frame_h: int,
        camera_index: int | None = None,
    ) -> str:
        """React to camera switch or resolution change.

        Returns one of: "uncalibrated", "unchanged", "rescaled", "invalidated", "restored".
        """
        with self._lock:
            if not self.is_calibrated:
                return "uncalibrated"

            if (
                camera_index is not None
                and self.calibrated_camera_index is not None
                and int(camera_index) != int(self.calibrated_camera_index)
            ):
                self.calibration_stale = True
                self.calibration_notice = "Camera changed. Please recalibrate the board."
                return "invalidated"

            if not self.calibrated_width or not self.calibrated_height:
                self.calibrated_width = int(frame_w)
                self.calibrated_height = int(frame_h)
                return "unchanged"

            if int(frame_w) == int(self.calibrated_width) and int(frame_h) == int(self.calibrated_height):
                if self.calibration_stale:
                    self.calibration_stale = False
                    self.calibration_notice = None
                    self._geometry_version += 1
                    return "restored"
                return "unchanged"

            old_ar = float(self.calibrated_width) / float(self.calibrated_height)
            new_ar = float(frame_w) / float(frame_h)
            if abs(new_ar - old_ar) / old_ar > 0.02:
                self.calibration_stale = True
                self.calibration_notice = (
                    f"Aspect ratio changed ({self.calibrated_width}x{self.calibrated_height} "
                    f"to {frame_w}x{frame_h}). Please recalibrate."
                )
                return "invalidated"

            sx = float(frame_w) / float(self.calibrated_width)
            sy = float(frame_h) / float(self.calibrated_height)
            try:
                if self.calibration_points_px is not None:
                    new_pts = [[p[0] * sx, p[1] * sy] for p in self.calibration_points_px]
                    src = np.array(new_pts, dtype=np.float32)
                    dst = np.array(CALIBRATION_TARGETS_MM, dtype=np.float32)
                    h_new = cv2.getPerspectiveTransform(src, dst)
                    self._set_homography(h_new)
                    self.calibration_points_px = new_pts
                else:
                    scale_inv = np.array([[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0], [0.0, 0.0, 1.0]])
                    self._set_homography(self.homography @ scale_inv)
            except (CalibrationError, cv2.error):
                self.calibration_stale = True
                self.calibration_notice = "Could not rescale calibration for new resolution. Please recalibrate."
                return "invalidated"

            self.calibrated_width = int(frame_w)
            self.calibrated_height = int(frame_h)
            self.calibration_stale = False
            self.calibration_notice = "Resolution changed — verify wireframe alignment."
            return "rescaled"

    def pixel_to_mm(self, px: float, py: float) -> tuple[float, float]:
        with self._lock:
            if not self.is_calibrated or self.homography is None:
                raise CalibrationError("Board is not calibrated yet.")
            h = self.homography.astype(np.float32)
        pt = np.array([[[float(px), float(py)]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, h)
        return float(out[0][0][0]), float(out[0][0][1])

    def mm_to_pixel(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        with self._lock:
            if not self.is_calibrated or self._h_inv is None:
                raise CalibrationError("Board is not calibrated yet.")
            h_inv = self._h_inv.astype(np.float32)
        pt = np.array([[[float(x_mm), float(y_mm)]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, h_inv)
        return float(out[0][0][0]), float(out[0][0][1])

    def mm_to_pixels_batch(self, points_mm: np.ndarray) -> np.ndarray:
        with self._lock:
            if not self.is_calibrated or self._h_inv is None:
                raise CalibrationError("Board is not calibrated yet.")
            h_inv = self._h_inv.astype(np.float32)
        arr = np.asarray(points_mm, dtype=np.float32).reshape(-1, 1, 2)
        out = cv2.perspectiveTransform(arr, h_inv)
        return out.reshape(-1, 2)

    def score_at_mm(self, x: float, y: float) -> ScoreResult:
        if not (math.isfinite(x) and math.isfinite(y)):
            return ScoreResult(0, "MISS", 0, 0)
        r = math.hypot(x, y)
        if not math.isfinite(r) or r > DOUBLE_OUTER_R:
            return ScoreResult(0, "MISS", 0, 0)
        if r <= BULL_INNER_R:
            return ScoreResult(50, "BULL", 25, 2)
        if r <= BULL_OUTER_R:
            return ScoreResult(25, "25", 25, 1)

        angle = math.degrees(math.atan2(x, y)) % 360.0
        index = int(((angle + 9.0) % 360.0) // 18.0) % len(SEGMENTS)
        number = SEGMENTS[index]

        if TRIPLE_INNER_R <= r <= TRIPLE_OUTER_R:
            return ScoreResult(number * 3, f"T{number}", number, 3)
        if DOUBLE_INNER_R <= r <= DOUBLE_OUTER_R:
            return ScoreResult(number * 2, f"D{number}", number, 2)
        return ScoreResult(number, str(number), number, 1)

    def score_at_pixel(self, px: float, py: float) -> ScoreResult:
        x, y = self.pixel_to_mm(px, py)
        return self.score_at_mm(x, y)

    def board_radius_px(self) -> float:
        with self._lock:
            if not self.is_calibrated:
                return 170.0
            if self._radius_px_cache is not None:
                return self._radius_px_cache
            center = self.mm_to_pixel(0.0, 0.0)
            cardinals_mm = np.array(CALIBRATION_TARGETS_MM, dtype=np.float32)
            cardinals_px = self.mm_to_pixels_batch(cardinals_mm)
            dists = [math.hypot(float(p[0]) - center[0], float(p[1]) - center[1]) for p in cardinals_px]
            valid = [d for d in dists if math.isfinite(d) and d > 0.0]
            radius = float(sum(valid) / len(valid)) if valid else 170.0
            self._radius_px_cache = radius
            return radius

    def wireframe_geometry(self, n: int = 72) -> dict[str, Any]:
        n_int = max(12, int(n))
        with self._lock:
            if not self.is_calibrated:
                return {"rings": [], "spokes": []}
            cached = self._wireframe_cache.get(n_int)
            if cached is not None:
                return cached

            angles = np.linspace(0.0, 2.0 * math.pi, n_int, endpoint=False, dtype=np.float32)
            sin_a = np.sin(angles)
            cos_a = np.cos(angles)
            radii = (
                DOUBLE_OUTER_R,
                DOUBLE_INNER_R,
                TRIPLE_OUTER_R,
                TRIPLE_INNER_R,
                BULL_OUTER_R,
                BULL_INNER_R,
            )
            rings: list[np.ndarray] = []
            for r in radii:
                pts_mm = np.column_stack([r * sin_a, r * cos_a])
                pts_px = self.mm_to_pixels_batch(pts_mm)
                pts_safe = np.clip(np.nan_to_num(pts_px, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)
                rings.append(np.round(pts_safe).astype(np.int32))

            spokes: list[tuple[tuple[int, int], tuple[int, int]]] = []
            spoke_angles = np.deg2rad(np.arange(20, dtype=np.float32) * 18.0 - 9.0)
            inner_mm = np.column_stack([BULL_OUTER_R * np.sin(spoke_angles), BULL_OUTER_R * np.cos(spoke_angles)])
            outer_mm = np.column_stack([DOUBLE_OUTER_R * np.sin(spoke_angles), DOUBLE_OUTER_R * np.cos(spoke_angles)])
            inner_px = np.round(np.clip(np.nan_to_num(self.mm_to_pixels_batch(inner_mm)), -1e6, 1e6)).astype(np.int32)
            outer_px = np.round(np.clip(np.nan_to_num(self.mm_to_pixels_batch(outer_mm)), -1e6, 1e6)).astype(np.int32)
            for p0, p1 in zip(inner_px, outer_px):
                spokes.append(((int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1]))))

            result = {"rings": rings, "spokes": spokes}
            self._wireframe_cache[n_int] = result
            return result

    def wireframe_json(self, n: int = 72) -> dict[str, Any]:
        n_int = max(12, int(n))
        with self._lock:
            if not self.is_calibrated:
                return {"rings": [], "spokes": []}
            cached = self._wireframe_json_cache.get(n_int)
            if cached is not None:
                return cached
            wf = self.wireframe_geometry(n_int)
            payload = {
                "rings": [[[int(p[0]), int(p[1])] for p in r] for r in wf["rings"]],
                "spokes": [[[p0[0], p0[1]], [p1[0], p1[1]]] for p0, p1 in wf["spokes"]],
            }
            self._wireframe_json_cache[n_int] = payload
            return payload

    def detection_roi_mask(
        self,
        frame_h: int,
        frame_w: int,
        scale: float = DETECTION_ROI_SCALE,
    ) -> np.ndarray:
        key = (int(frame_h), int(frame_w), round(float(scale), 3))
        with self._lock:
            cached = self._roi_cache.get(key)
            if cached is not None:
                return cached

            mask = np.zeros((int(frame_h), int(frame_w)), dtype=np.uint8)
            if not self.is_calibrated:
                mask.fill(255)
                return mask

            r = DOUBLE_OUTER_R * float(scale)
            angles = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False, dtype=np.float32)
            pts_mm = np.column_stack([r * np.sin(angles), r * np.cos(angles)])
            pts_px = self.mm_to_pixels_batch(pts_mm)
            if not np.all(np.isfinite(pts_px)):
                mask.fill(255)
                return mask

            pts_safe = np.clip(pts_px, -1e6, 1e6)
            poly = np.round(pts_safe).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [poly], 255)
            self._roi_cache[key] = mask
            return mask

    def detection_roi_contours(
        self,
        frame_h: int,
        frame_w: int,
        scale: float = DETECTION_ROI_SCALE,
    ) -> list[np.ndarray]:
        key = (int(frame_h), int(frame_w), round(float(scale), 3))
        with self._lock:
            cached = self._roi_contours_cache.get(key)
            if cached is not None:
                return cached
            mask = self.detection_roi_mask(frame_h, frame_w, scale)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours_list = list(contours)
            self._roi_contours_cache[key] = contours_list
            return contours_list

    def is_tip_in_scoring_neighborhood(self, px: float, py: float) -> bool:
        try:
            x, y = self.pixel_to_mm(px, py)
        except CalibrationError:
            return False
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        return math.hypot(x, y) <= DOUBLE_OUTER_R * TIP_ACCEPT_SCALE
