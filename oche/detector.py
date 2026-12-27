"""Camera Detection v2: exposure-normalized RGB diff, ROI, dual baselines, and PCA tip."""

from __future__ import annotations

import collections
import logging
import math
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from oche.board import DETECTION_ROI_SCALE, DartBoard
from oche.camera import CameraSource

log = logging.getLogger("oche.detector")


def normalize_exposure_roi(
    frame_bgr: np.ndarray,
    baseline_bgr: np.ndarray,
    roi_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Scale each BGR channel using a robust trimmed median gain over stable ROI pixels."""
    if frame_bgr.shape != baseline_bgr.shape:
        return frame_bgr

    step = 2 if (frame_bgr.shape[0] >= 240 and frame_bgr.shape[1] >= 240) else 1
    f_sub = frame_bgr[::step, ::step]
    b_sub = baseline_bgr[::step, ::step]
    diff_max = cv2.absdiff(f_sub, b_sub).max(axis=2)

    if roi_mask is not None and roi_mask.shape == frame_bgr.shape[:2]:
        valid = roi_mask[::step, ::step] > 0
    else:
        valid = np.ones(diff_max.shape, dtype=bool)

    min_valid = 50 if step == 2 else 200
    min_stable = 25 if step == 2 else 100
    min_usable = 15 if step == 2 else 60

    valid_diffs = diff_max[valid]
    if valid_diffs.size < min_valid:
        return frame_bgr

    # Exclude the top 15% highest-diff pixels so a newly landed dart does not skew gain.
    cutoff = float(np.percentile(valid_diffs, 85))
    stable = valid & (diff_max <= cutoff)
    if int(np.count_nonzero(stable)) < min_stable:
        stable = valid

    ramp = np.arange(256, dtype=np.float32)
    lut = np.empty((1, 256, 3), dtype=np.uint8)
    changed = False
    for ch in range(3):
        curr_vals = f_sub[:, :, ch][stable].astype(np.float32)
        base_vals = b_sub[:, :, ch][stable].astype(np.float32)
        # Ignore clipped/black pixels to avoid wild ratio spikes.
        usable = (curr_vals > 12.0) & (base_vals > 12.0) & (curr_vals < 245.0) & (base_vals < 245.0)
        if int(np.count_nonzero(usable)) < min_usable:
            lut[0, :, ch] = ramp.astype(np.uint8)
            continue
        ratios = base_vals[usable] / curr_vals[usable]
        gain = float(np.median(ratios))
        gain = max(0.7, min(1.4, gain))
        if abs(gain - 1.0) > 0.004:
            changed = True
        lut[0, :, ch] = np.clip(ramp * gain, 0.0, 255.0).astype(np.uint8)

    if not changed:
        return frame_bgr
    return cv2.LUT(frame_bgr, lut)


def _shadow_mask(curr_bgr: np.ndarray, base_bgr: np.ndarray) -> np.ndarray:
    """Return boolean mask of pixels consistent with a soft cast shadow."""
    curr_f = curr_bgr.astype(np.float32)
    base_f = base_bgr.astype(np.float32)
    y_curr = 0.114 * curr_f[:, :, 0] + 0.587 * curr_f[:, :, 1] + 0.299 * curr_f[:, :, 2]
    y_base = 0.114 * base_f[:, :, 0] + 0.587 * base_f[:, :, 1] + 0.299 * base_f[:, :, 2]

    ratio = y_curr / np.maximum(y_base, 1.0)
    mild_darkening = (ratio >= 0.55) & (ratio <= 0.96)

    # Deviation from uniform brightness scaling (low => preserves underlying chromaticity).
    predicted = base_f * ratio[:, :, None]
    chroma_err = np.max(np.abs(curr_f - predicted), axis=2)
    low_chroma_shift = chroma_err < 16.0

    # Soft shadows add negligible sharp edge energy compared to a solid dart barrel/flight.
    gx_c = cv2.Sobel(y_curr, cv2.CV_32F, 1, 0, ksize=3)
    gy_c = cv2.Sobel(y_curr, cv2.CV_32F, 0, 1, ksize=3)
    gx_b = cv2.Sobel(y_base, cv2.CV_32F, 1, 0, ksize=3)
    gy_b = cv2.Sobel(y_base, cv2.CV_32F, 0, 1, ksize=3)
    grad_delta = np.abs(np.hypot(gx_c, gy_c) - np.hypot(gx_b, gy_b)) / 8.0
    soft_edge = grad_delta < 14.0

    return mild_darkening & low_chroma_shift & soft_edge


def compute_color_diff_mask(
    settled_bgr: np.ndarray,
    baseline_bgr: np.ndarray,
    threshold: int = 25,
    roi_mask: np.ndarray | None = None,
    use_color_diff: bool = True,
    use_exposure_norm: bool = True,
    use_shadow_filter: bool = True,
    board_radius_px: float = 170.0,
) -> np.ndarray:
    """Compute a cleaned binary foreground mask between settled and baseline frames."""
    curr = normalize_exposure_roi(settled_bgr, baseline_bgr, roi_mask) if use_exposure_norm else settled_bgr

    if use_color_diff:
        curr_blur = cv2.GaussianBlur(curr, (5, 5), 0)
        base_blur = cv2.GaussianBlur(baseline_bgr, (5, 5), 0)
        diff = cv2.absdiff(curr_blur, base_blur).max(axis=2)
    else:
        g_curr = cv2.GaussianBlur(cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        g_base = cv2.GaussianBlur(cv2.cvtColor(baseline_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        diff = cv2.absdiff(g_curr, g_base)

    _, mask = cv2.threshold(diff, max(1, int(threshold)), 255, cv2.THRESH_BINARY)
    if roi_mask is not None and roi_mask.shape == mask.shape:
        mask = cv2.bitwise_and(mask, roi_mask)
    if not np.any(mask):
        return mask

    if use_shadow_filter:
        bx, by, bw, bh = cv2.boundingRect(mask)
        if bw > 0 and bh > 0:
            mh, mw = mask.shape
            x0 = max(0, bx - 2)
            y0 = max(0, by - 2)
            x1 = min(mw, bx + bw + 2)
            y1 = min(mh, by + bh + 2)
            is_shadow = _shadow_mask(curr[y0:y1, x0:x1], baseline_bgr[y0:y1, x0:x1])
            mask_roi = mask[y0:y1, x0:x1]
            mask_roi[is_shadow] = 0
            if not np.any(mask):
                return mask

    scale = max(0.5, float(board_radius_px) / 170.0)
    close_k = max(3, int(round(7 * scale)) | 1)
    open_k = max(3, int(round(3 * scale)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))

    if roi_mask is not None and roi_mask.shape == mask.shape:
        mask = cv2.bitwise_and(mask, roi_mask)

    return mask


def is_dart_removal(
    settled_bgr: np.ndarray,
    current_baseline_bgr: np.ndarray,
    empty_baseline_bgr: np.ndarray,
    contour_mask: np.ndarray,
    *,
    use_exposure_norm: bool = True,
    roi_mask: np.ndarray | None = None,
) -> bool:
    """Return True if the changed region returned closer to the empty board baseline."""
    region = contour_mask > 0
    if int(np.count_nonzero(region)) < 10:
        return False
    settled = (
        normalize_exposure_roi(settled_bgr, empty_baseline_bgr, roi_mask)
        if use_exposure_norm
        else settled_bgr
    )
    current = (
        normalize_exposure_roi(current_baseline_bgr, empty_baseline_bgr, roi_mask)
        if use_exposure_norm
        else current_baseline_bgr
    )
    dist_settled = float(cv2.absdiff(settled, empty_baseline_bgr).max(axis=2)[region].mean())
    dist_current = float(cv2.absdiff(current, empty_baseline_bgr).max(axis=2)[region].mean())
    return dist_current > 6.0 and dist_settled < dist_current * 0.72


def estimate_dart_tip(
    contour: np.ndarray,
    single_contour_mask: np.ndarray,
    use_pca_tip: bool = True,
) -> tuple[float, float, dict[str, Any]]:
    """Estimate dart entry tip using PCA axis and taper-profile analysis."""
    ys, xs = np.nonzero(single_contour_mask > 0)
    if xs.size == 0:
        m = cv2.moments(contour)
        if m["m00"] > 0:
            cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        else:
            x, y, w, h = cv2.boundingRect(contour)
            cx, cy = x + w / 2.0, y + h / 2.0
        return float(cx), float(cy), {"mode": "centroid_fallback", "elongation": 1.0}

    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    mean = pts.mean(axis=0)
    if not use_pca_tip or pts.shape[0] < 5:
        return float(mean[0]), float(mean[1]), {"mode": "centroid_fallback", "elongation": 1.0}

    centered = pts - mean
    cov = np.cov(centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    lam_small = max(float(eigvals[0]), 1e-6)
    lam_large = max(float(eigvals[1]), lam_small)
    elongation = math.sqrt(lam_large / lam_small)

    if elongation < 1.6:
        return float(mean[0]), float(mean[1]), {
            "mode": "centroid_fallback",
            "elongation": round(elongation, 2),
        }

    u = eigvecs[:, 1]
    v = eigvecs[:, 0]
    proj_u = centered @ u
    proj_v = centered @ v
    u_min = float(proj_u.min())
    u_max = float(proj_u.max())
    span = max(u_max - u_min, 1e-6)
    t = (proj_u - u_min) / span

    # Compare width/density across the two ends (excluding extreme 5% tip wisps).
    low_band = (t >= 0.05) & (t <= 0.28)
    high_band = (t >= 0.72) & (t <= 0.95)
    low_width = float(np.std(proj_v[low_band])) if int(np.count_nonzero(low_band)) >= 3 else float("inf")
    high_width = float(np.std(proj_v[high_band])) if int(np.count_nonzero(high_band)) >= 3 else float("inf")

    if low_width <= high_width:
        tip_cap = pts[t <= 0.06]
        tail_cap = pts[t >= 0.92]
    else:
        tip_cap = pts[t >= 0.94]
        tail_cap = pts[t <= 0.08]

    tip_pt = tip_cap.mean(axis=0) if tip_cap.shape[0] > 0 else mean
    tail_pt = tail_cap.mean(axis=0) if tail_cap.shape[0] > 0 else mean
    return float(tip_pt[0]), float(tip_pt[1]), {
        "mode": "pca_taper",
        "elongation": round(elongation, 2),
        "tail": [float(tail_pt[0]), float(tail_pt[1])],
        "tip": [float(tip_pt[0]), float(tip_pt[1])],
    }


class DartDetector:
    """Background capture thread running Camera Detection v2 with strict lock discipline."""

    def __init__(
        self,
        board: DartBoard | None = None,
        *,
        motion_threshold: int = 25,
        settle_ms: int = 280,
        settle_frames: int = 3,
        use_color_diff: bool = True,
        use_exposure_norm: bool = True,
        use_roi_mask: bool = True,
        use_pca_tip: bool = True,
        use_shadow_filter: bool = True,
        debug_detection: bool = False,
        detect_fps: float = 16.0,
    ) -> None:
        self._board = board
        self.motion_threshold = int(motion_threshold)
        self.settle_ms = int(settle_ms)
        self.settle_frames = max(2, int(settle_frames))
        self.use_color_diff = bool(use_color_diff)
        self.use_exposure_norm = bool(use_exposure_norm)
        self.use_roi_mask = bool(use_roi_mask)
        self.use_pca_tip = bool(use_pca_tip)
        self.use_shadow_filter = bool(use_shadow_filter)
        self.debug_detection = bool(debug_detection)
        self._min_detect_interval = (1.0 / float(detect_fps)) if detect_fps > 0 else 0.0

        self.on_dart_detected: Callable[[float, float, np.ndarray], None] | None = None
        self.on_status_change: Callable[[str, str | None], None] | None = None
        self.on_geometry_change: Callable[[int, int, int], None] | None = None

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._camera: CameraSource | None = None

        self._latest_frame: np.ndarray | None = None
        self._frame_seq: int = 0
        self._mask_seq: int = 0
        self._empty_baseline_bgr: np.ndarray | None = None
        self._current_baseline_bgr: np.ndarray | None = None
        self._current_baseline_half: np.ndarray | None = None
        self._current_baseline_quarter: np.ndarray | None = None
        self._recent_half_gray: collections.deque[np.ndarray] = collections.deque(maxlen=2)
        self._settled_buffer: collections.deque[np.ndarray] = collections.deque(maxlen=self._buffer_maxlen())

        self._state: str = "IDLE"
        self._paused: bool = False
        self._camera_error: str | None = None
        self._still_count: int = 0
        self._still_since: float | None = None
        self._resync_requested: bool = False
        self._resync_immediate: bool = False
        self._resync_started_at: float | None = None
        self._frame_counter: int = 0

        self._debug_info: dict[str, Any] = {
            "last_mask": None,
            "last_tip": None,
            "last_tail": None,
            "last_mode": None,
            "last_area": 0.0,
            "last_event": "waiting",
            "last_reject_reason": None,
            "fps": 0.0,
        }
        self._fps_t0 = time.monotonic()
        self._fps_count = 0

    def _buffer_maxlen(self) -> int:
        return min(max(2, self.settle_frames), 5)

    @property
    def state(self) -> str:
        with self._lock:
            return "PAUSED" if self._paused else self._state

    @property
    def camera_error(self) -> str | None:
        with self._lock:
            return self._camera_error

    @property
    def mask_seq(self) -> int:
        with self._lock:
            return self._mask_seq

    @property
    def is_running(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    @property
    def active_camera(self) -> CameraSource | None:
        with self._lock:
            return self._camera

    def set_board(self, board: DartBoard | None) -> None:
        with self._lock:
            self._board = board

    def update_settings(
        self,
        *,
        motion_threshold: int | None = None,
        settle_ms: int | None = None,
        settle_frames: int | None = None,
        use_color_diff: bool | None = None,
        use_exposure_norm: bool | None = None,
        use_roi_mask: bool | None = None,
        use_pca_tip: bool | None = None,
        use_shadow_filter: bool | None = None,
    ) -> None:
        with self._lock:
            if motion_threshold is not None:
                self.motion_threshold = max(10, min(80, int(motion_threshold)))
            if settle_ms is not None:
                self.settle_ms = max(100, min(1500, int(settle_ms)))
            if settle_frames is not None:
                self.settle_frames = max(2, min(20, int(settle_frames)))
                new_maxlen = self._buffer_maxlen()
                if self._settled_buffer.maxlen != new_maxlen:
                    self._settled_buffer = collections.deque(self._settled_buffer, maxlen=new_maxlen)
            if use_color_diff is not None:
                self.use_color_diff = bool(use_color_diff)
            if use_exposure_norm is not None:
                self.use_exposure_norm = bool(use_exposure_norm)
            if use_roi_mask is not None:
                self.use_roi_mask = bool(use_roi_mask)
            if use_pca_tip is not None:
                self.use_pca_tip = bool(use_pca_tip)
            if use_shadow_filter is not None:
                self.use_shadow_filter = bool(use_shadow_filter)

    def set_paused(self, paused: bool) -> None:
        notify: tuple[str, str | None] | None = None
        with self._lock:
            new_val = bool(paused)
            if new_val != self._paused:
                self._paused = new_val
                self._recent_half_gray.clear()
                self._settled_buffer.clear()
                self._still_count = 0
                self._still_since = None
                if not new_val and self._state == "SETTLING":
                    self._state = "IDLE"
                notify = ("PAUSED" if self._paused else self._state, self._camera_error)
        if notify and self.on_status_change:
            self.on_status_change(*notify)

    def request_resync(self, immediate: bool = False) -> None:
        with self._lock:
            if immediate and not self.is_running and self._latest_frame is not None:
                frame = self._latest_frame.copy()
                half = self._to_half_gray(frame)
                self._empty_baseline_bgr = frame
                self._current_baseline_bgr = frame.copy()
                self._current_baseline_half = half
                self._current_baseline_quarter = frame[::4, ::4].copy()
                self._recent_half_gray.clear()
                self._settled_buffer.clear()
                self._state = "IDLE"
                self._still_count = 0
                self._still_since = None
                self._resync_requested = False
                self._resync_immediate = False
                self._resync_started_at = None
                self._debug_info["last_event"] = "baseline_resynced"
                return
            self._resync_requested = True
            self._resync_immediate = bool(immediate)
            self._resync_started_at = time.monotonic()
            self._state = "RESYNCING"
            self._still_count = 0
            self._still_since = None
            self._settled_buffer.clear()

    def get_frame(self) -> np.ndarray | None:
        with self._lock:
            return None if self._latest_frame is None else self._latest_frame.copy()

    def get_frame_with_seq(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            return frame, self._frame_seq

    def get_vision_debug_info(self) -> dict[str, Any]:
        with self._lock:
            mask = self._debug_info["last_mask"]
            return {
                "last_mask": mask.copy() if mask is not None else None,
                "last_tip": self._debug_info["last_tip"],
                "last_tail": self._debug_info["last_tail"],
                "last_mode": self._debug_info["last_mode"],
                "last_area": self._debug_info["last_area"],
                "last_event": self._debug_info["last_event"],
                "last_reject_reason": self._debug_info["last_reject_reason"],
                "fps": self._debug_info["fps"],
            }

    def diagnostics(self) -> dict[str, Any]:
        with self._lock:
            return {
                "state": "PAUSED" if self._paused else self._state,
                "paused": self._paused,
                "camera_error": self._camera_error,
                "fps": round(self._debug_info["fps"], 1),
                "last_event": self._debug_info["last_event"],
                "last_reject_reason": self._debug_info["last_reject_reason"],
                "last_mode": self._debug_info["last_mode"],
                "last_area": round(self._debug_info["last_area"], 1),
            }

    def start(self, camera_source: CameraSource) -> None:
        self.stop()
        camera_source.open()
        w, h = camera_source.actual_size()
        stop_event = threading.Event()
        with self._lock:
            self._camera = camera_source
            self._camera_error = None
            self._stop_event = stop_event
            self._latest_frame = None
            self._frame_seq += 1
            self._empty_baseline_bgr = None
            self._current_baseline_bgr = None
            self._current_baseline_half = None
            self._current_baseline_quarter = None
            self._recent_half_gray.clear()
            self._settled_buffer.clear()
            self._state = "IDLE"
            self._still_count = 0
            self._still_since = None
            self._resync_requested = False
            self._frame_counter = 0

        if self.on_geometry_change and w > 0 and h > 0:
            self.on_geometry_change(w, h, camera_source.index)

        thread = threading.Thread(
            target=self._run,
            args=(camera_source, stop_event),
            name="oche-detector",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        if self.on_status_change:
            self.on_status_change(self.state, None)

    def stop(self) -> None:
        with self._lock:
            stop_event = self._stop_event
        stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        if self._thread is thread:
            self._thread = None
        with self._lock:
            if self._stop_event is stop_event:
                self._camera = None
                self._latest_frame = None
                self._frame_seq += 1

    def set_error(self, message: str | None) -> None:
        with self._lock:
            self._camera_error = message
        if self.on_status_change:
            self.on_status_change(self.state, message)

    @staticmethod
    def _to_half_gray(frame_bgr: np.ndarray) -> np.ndarray:
        half = frame_bgr[::2, ::2]
        gray = cv2.cvtColor(half, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def _set_current_baseline_locked(self, frame_bgr: np.ndarray, half_gray: np.ndarray) -> None:
        self._current_baseline_bgr = frame_bgr.copy()
        self._current_baseline_half = half_gray
        self._current_baseline_quarter = frame_bgr[::4, ::4].copy()

    def _run(self, camera: CameraSource, stop_event: threading.Event) -> None:
        consecutive_failures = 0
        last_detect_t = 0.0
        last_cam_version: int | None = None
        has_version = hasattr(camera, "frame_version")
        try:
            while not stop_event.is_set():
                if has_version:
                    cam_ver = camera.frame_version
                    with self._lock:
                        skip_static = (
                            last_cam_version is not None
                            and cam_ver == last_cam_version
                            and self._latest_frame is not None
                            and self._current_baseline_bgr is not None
                            and self._state == "IDLE"
                        )
                    if skip_static:
                        if stop_event.wait(0.05):
                            break
                        continue

                ok, frame = camera.read()
                if not ok or frame is None:
                    consecutive_failures += 1
                    if consecutive_failures == 40:
                        with self._lock:
                            self._latest_frame = None
                            self._frame_seq += 1
                            self._camera_error = "Camera stream interrupted. Check connection and click Retry."
                            notify_err: tuple[str, str | None] = (
                                "PAUSED" if self._paused else self._state,
                                self._camera_error,
                            )
                        if self.on_status_change:
                            self.on_status_change(*notify_err)
                    if stop_event.wait(0.05):
                        break
                    continue

                recovered_notify: tuple[str, str | None] | None = None
                if consecutive_failures >= 40:
                    with self._lock:
                        self._camera_error = None
                        recovered_notify = ("PAUSED" if self._paused else self._state, None)
                consecutive_failures = 0
                version_changed = False
                if has_version:
                    new_ver = camera.frame_version
                    version_changed = last_cam_version is not None and new_ver != last_cam_version
                    last_cam_version = new_ver

                now = time.monotonic()
                need_detect = False
                with self._lock:
                    self._latest_frame = frame
                    self._frame_seq += 1
                    self._fps_count += 1
                    elapsed = now - self._fps_t0
                    if elapsed >= 1.0:
                        self._debug_info["fps"] = self._fps_count / elapsed
                        self._fps_t0 = now
                        self._fps_count = 0

                    board = self._board
                    baseline_missing = (
                        self._current_baseline_bgr is None
                        or self._current_baseline_bgr.shape != frame.shape
                    )
                    if baseline_missing or self._state == "RESYNCING":
                        need_detect = True
                    elif (
                        not self._paused
                        and (board is None or (board.is_calibrated and not board.calibration_stale))
                        and (
                            version_changed
                            or self._state != "IDLE"
                            or (now - last_detect_t) >= self._min_detect_interval
                        )
                    ):
                        need_detect = True
                        if version_changed and self._state == "IDLE":
                            # Ensure the periodic baseline divergence check fires immediately on the new static frame.
                            self._frame_counter = 2

                if recovered_notify and self.on_status_change:
                    self.on_status_change(*recovered_notify)

                callback_payload: tuple[float, float, np.ndarray] | None = None
                status_notify: tuple[str, str | None] | None = None

                if need_detect:
                    half_gray = self._to_half_gray(frame)
                    last_detect_t = now
                    with self._lock:
                        # Reset baselines cleanly if frame resolution changed underneath us.
                        if (
                            self._current_baseline_bgr is None
                            or self._current_baseline_bgr.shape != frame.shape
                        ):
                            self._empty_baseline_bgr = frame.copy()
                            self._set_current_baseline_locked(frame, half_gray)
                            self._recent_half_gray.clear()
                            self._settled_buffer.clear()
                            self._state = "IDLE"
                            self._still_count = 0
                            self._still_since = None
                        else:
                            callback_payload, status_notify = self._step_locked(frame, half_gray, now)

                if status_notify and self.on_status_change:
                    self.on_status_change(*status_notify)
                if callback_payload and self.on_dart_detected:
                    px, py, snap_frame = callback_payload
                    self.on_dart_detected(px, py, snap_frame)

                # Yield gently on synthetic/fast feeds so we don't spin 100% CPU.
                if camera.index == -1:
                    stop_event.wait(0.045)
        finally:
            # Capture thread strictly owns camera.close() to prevent OpenCV C++ races.
            try:
                camera.close()
            except Exception:
                pass

    def _area_bounds_px(self, board: DartBoard | None, frame_shape: tuple[int, ...]) -> tuple[float, float, float]:
        radius = board.board_radius_px() if (board is not None and board.is_calibrated) else min(frame_shape[0], frame_shape[1]) * 0.35
        board_area = math.pi * (radius ** 2)
        min_area = max(35.0, board_area * 0.0007)
        max_area = max(2500.0, board_area * 0.20)
        return radius, min_area, max_area

    def _step_locked(
        self,
        frame: np.ndarray,
        half_gray: np.ndarray,
        now: float,
    ) -> tuple[tuple[float, float, np.ndarray] | None, tuple[str, str | None] | None]:
        prev_half = self._recent_half_gray[-1] if self._recent_half_gray else half_gray
        self._recent_half_gray.append(half_gray)

        h_scale = (half_gray.shape[0] * half_gray.shape[1]) / float(320 * 240)
        motion_start_px = max(120, int(round(360 * h_scale)))
        motion_idle_px = max(30, int(round(90 * h_scale)))

        inter_diff = cv2.absdiff(half_gray, prev_half)
        moving_px = int(np.count_nonzero(inter_diff > max(10, self.motion_threshold - 4)))

        prev_state = self._state

        if self._state == "RESYNCING":
            elapsed = now - (self._resync_started_at or now)
            if moving_px < motion_idle_px:
                self._still_count += 1
                if self._still_since is None:
                    self._still_since = now
            else:
                self._still_count = 0
                self._still_since = None

            still_ms = (now - self._still_since) * 1000.0 if self._still_since is not None else 0.0
            if self._resync_immediate or (still_ms >= 250.0 and self._still_count >= 2) or elapsed >= 2.5:
                self._empty_baseline_bgr = frame.copy()
                self._set_current_baseline_locked(frame, half_gray)
                self._settled_buffer.clear()
                self._resync_requested = False
                self._resync_immediate = False
                self._resync_started_at = None
                self._state = "IDLE"
                self._still_count = 0
                self._still_since = None
                self._debug_info["last_event"] = "baseline_resynced"
                return None, ("PAUSED" if self._paused else self._state, self._camera_error)
            return None, None

        if self._paused:
            return None, None

        board = self._board
        if board is not None and (not board.is_calibrated or board.calibration_stale):
            return None, None

        if self._state == "IDLE":
            self._frame_counter += 1
            triggered = moving_px > motion_start_px
            # Periodic baseline-ROI divergence trigger catches single-frame/low-FPS/demo darts.
            if not triggered and (self._frame_counter % 3 == 0):
                _, min_area, _ = self._area_bounds_px(board, frame.shape)
                if self.use_color_diff and self._current_baseline_quarter is not None:
                    q_curr = frame[::4, ::4]
                    if q_curr.shape == self._current_baseline_quarter.shape:
                        base_diff = cv2.absdiff(q_curr, self._current_baseline_quarter).max(axis=2)
                        if board is not None and board.is_calibrated and self.use_roi_mask:
                            roi_full = board.detection_roi_mask(frame.shape[0], frame.shape[1], DETECTION_ROI_SCALE)
                            roi_q = roi_full[::4, ::4]
                            base_diff = cv2.bitwise_and(base_diff, roi_q)
                        diverged = int(np.count_nonzero(base_diff > self.motion_threshold))
                        if diverged > max(8, int(round((min_area / 16.0) * 1.4))):
                            triggered = True
                elif self._current_baseline_half is not None:
                    base_diff = cv2.absdiff(half_gray, self._current_baseline_half)
                    if board is not None and board.is_calibrated and self.use_roi_mask:
                        roi_full = board.detection_roi_mask(frame.shape[0], frame.shape[1], DETECTION_ROI_SCALE)
                        roi_half = roi_full[::2, ::2]
                        base_diff = cv2.bitwise_and(base_diff, roi_half)
                    diverged = int(np.count_nonzero(base_diff > self.motion_threshold))
                    if diverged > max(20, int(round((min_area / 4.0) * 1.4))):
                        triggered = True

            if triggered:
                self._state = "SETTLING"
                self._still_count = 0
                self._still_since = None
                self._settled_buffer.clear()
                if moving_px < motion_idle_px:
                    self._still_count = 1
                    self._still_since = now
                    self._settled_buffer.append(frame.copy())
                return None, (self._state, self._camera_error) if prev_state != self._state else None
            return None, None

        if self._state == "SETTLING":
            if moving_px < motion_idle_px:
                self._still_count += 1
                if self._still_since is None:
                    self._still_since = now
                self._settled_buffer.append(frame.copy())
                still_ms = (now - self._still_since) * 1000.0
                if still_ms >= self.settle_ms and self._still_count >= self.settle_frames:
                    payload = self._evaluate_settled_locked(half_gray)
                    self._state = "IDLE"
                    self._still_count = 0
                    self._still_since = None
                    self._settled_buffer.clear()
                    return payload, (self._state, self._camera_error)
            else:
                self._still_count = 0
                self._still_since = None
                self._settled_buffer.clear()

        return None, None

    def _evaluate_settled_locked(self, half_gray: np.ndarray) -> tuple[float, float, np.ndarray] | None:
        if not self._settled_buffer or self._current_baseline_bgr is None:
            return None

        # Multi-frame averaging in uint16 cancels webcam noise without float32 stack RAM spikes.
        n = len(self._settled_buffer)
        if n == 1:
            settled_bgr = self._settled_buffer[-1]
        else:
            acc = np.zeros_like(self._settled_buffer[0], dtype=np.uint16)
            for f in self._settled_buffer:
                acc += f
            settled_bgr = ((acc + (n // 2)) // n).astype(np.uint8)

        board = self._board
        radius, min_area, max_area = self._area_bounds_px(board, settled_bgr.shape)
        roi_mask = None
        if board is not None and board.is_calibrated and self.use_roi_mask:
            roi_mask = board.detection_roi_mask(settled_bgr.shape[0], settled_bgr.shape[1], DETECTION_ROI_SCALE)

        mask = compute_color_diff_mask(
            settled_bgr,
            self._current_baseline_bgr,
            threshold=self.motion_threshold,
            roi_mask=roi_mask,
            use_color_diff=self.use_color_diff,
            use_exposure_norm=self.use_exposure_norm,
            use_shadow_filter=self.use_shadow_filter,
            board_radius_px=radius,
        )
        self._debug_info["last_mask"] = mask
        self._mask_seq += 1

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            # Quietly absorb small lighting drift.
            self._set_current_baseline_locked(settled_bgr, half_gray)
            self._debug_info["last_event"] = "drift_absorbed"
            self._debug_info["last_reject_reason"] = "no_contours"
            return None

        candidate = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(candidate))
        self._debug_info["last_area"] = area

        if area < min_area:
            self._set_current_baseline_locked(settled_bgr, half_gray)
            self._debug_info["last_event"] = "rejected"
            self._debug_info["last_reject_reason"] = f"area_too_small ({area:.0f} < {min_area:.0f})"
            if self.debug_detection:
                log.info("Rejected contour: %s", self._debug_info["last_reject_reason"])
            return None

        if area > max_area:
            self._set_current_baseline_locked(settled_bgr, half_gray)
            self._debug_info["last_event"] = "rejected"
            self._debug_info["last_reject_reason"] = f"area_too_large ({area:.0f} > {max_area:.0f})"
            if self.debug_detection:
                log.info("Rejected contour: %s", self._debug_info["last_reject_reason"])
            return None

        # Isolate candidate + nearby fragments (handles shaft-split overlapping darts).
        single_mask = np.zeros_like(mask)
        cv2.drawContours(single_mask, [candidate], -1, 255, thickness=-1)
        x, y, w, h = cv2.boundingRect(candidate)
        pad = max(8, int(round(radius * 0.06)))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)
        for c in contours:
            if c is candidate:
                continue
            cx, cy, cw, ch = cv2.boundingRect(c)
            if cx >= x0 and cy >= y0 and cx + cw <= x1 and cy + ch <= y1 and cv2.contourArea(c) >= 12.0:
                cv2.drawContours(single_mask, [c], -1, 255, thickness=-1)

        if self._empty_baseline_bgr is not None and is_dart_removal(
            settled_bgr,
            self._current_baseline_bgr,
            self._empty_baseline_bgr,
            single_mask,
            use_exposure_norm=self.use_exposure_norm,
            roi_mask=roi_mask,
        ):
            self._set_current_baseline_locked(settled_bgr, half_gray)
            self._debug_info["last_event"] = "dart_removed"
            self._debug_info["last_reject_reason"] = "closer_to_empty_baseline"
            if self.debug_detection:
                log.info("Ignored dart removal/bounce-out (area=%.0f)", area)
            return None

        tip_x, tip_y, info = estimate_dart_tip(candidate, single_mask, use_pca_tip=self.use_pca_tip)
        self._debug_info["last_tip"] = [tip_x, tip_y]
        self._debug_info["last_tail"] = info.get("tail")
        self._debug_info["last_mode"] = info.get("mode")
        self._mask_seq += 1

        # Update baseline regardless so the same dart is never double-counted.
        self._set_current_baseline_locked(settled_bgr, half_gray)

        if board is not None and board.is_calibrated and not board.is_tip_in_scoring_neighborhood(tip_x, tip_y):
            self._debug_info["last_event"] = "rejected"
            self._debug_info["last_reject_reason"] = "tip_outside_board_neighborhood"
            if self.debug_detection:
                log.info("Rejected tip outside scoring neighborhood: (%.1f, %.1f)", tip_x, tip_y)
            return None

        self._debug_info["last_event"] = "dart_detected"
        self._debug_info["last_reject_reason"] = None
        if self.debug_detection:
            log.info(
                "Detected dart at (%.1f, %.1f) area=%.0f mode=%s elongation=%s",
                tip_x,
                tip_y,
                area,
                info.get("mode"),
                info.get("elongation"),
            )
        return (tip_x, tip_y, settled_bgr.copy())
