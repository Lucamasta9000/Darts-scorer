"""Cross-platform OpenCV camera capture, safe device scanning, and DemoCamera."""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from oche.board import (
    BULL_INNER_R,
    BULL_OUTER_R,
    DOUBLE_INNER_R,
    DOUBLE_OUTER_R,
    SEGMENTS,
    TRIPLE_INNER_R,
    TRIPLE_OUTER_R,
)

try:
    if hasattr(cv2, "utils") and hasattr(cv2.utils, "logging"):
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

try:
    cv2.setNumThreads(min(2, os.cpu_count() or 2))
except Exception:
    pass

_LINUX_SKIP_TOKENS = ("bcm2835", "rpi-hevc", "pispbe", "unicam", "codec", "isp")


class CameraSource(Protocol):
    name: str
    index: int

    def open(self) -> None: ...
    def read(self) -> tuple[bool, np.ndarray | None]: ...
    def actual_size(self) -> tuple[int, int]: ...
    def close(self) -> None: ...


def backend_candidates_for_platform(platform_name: str | None = None) -> list[tuple[str, int]]:
    plat = (platform_name or sys.platform).lower()
    if plat.startswith("win"):
        return [
            ("DSHOW", getattr(cv2, "CAP_DSHOW", 700)),
            ("MSMF", getattr(cv2, "CAP_MSMF", 1400)),
            ("ANY", getattr(cv2, "CAP_ANY", 0)),
        ]
    if plat.startswith("linux"):
        return [
            ("V4L2", getattr(cv2, "CAP_V4L2", 200)),
            ("ANY", getattr(cv2, "CAP_ANY", 0)),
        ]
    return [("ANY", getattr(cv2, "CAP_ANY", 0))]


def is_linux_isp_node(name: str) -> bool:
    low = (name or "").lower()
    return any(tok in low for tok in _LINUX_SKIP_TOKENS)


class OpenCVCamera:
    """Thread-owned OpenCV VideoCapture wrapper with OS-appropriate backend fallback."""

    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        platform_name: str | None = None,
    ) -> None:
        self.index = int(index)
        self.requested_width = int(width)
        self.requested_height = int(height)
        self.platform_name = platform_name or sys.platform
        self.backend_name = "NONE"
        self.name = f"Camera {self.index}"
        self._cap: cv2.VideoCapture | None = None
        self._width = self.requested_width
        self._height = self.requested_height

    def open(self) -> None:
        errors: list[str] = []
        for backend_name, backend_id in backend_candidates_for_platform(self.platform_name):
            cap = cv2.VideoCapture(self.index, backend_id)
            if not cap.isOpened():
                cap.release()
                errors.append(f"{backend_name}: failed to open")
                continue

            # Request MJPG before setting HD resolution to avoid USB 2.0 YUYV bottleneck.
            if self.requested_width >= 800:
                try:
                    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                    cap.set(cv2.CAP_PROP_FOURCC, fourcc)
                except Exception:
                    pass
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.requested_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.requested_height)
            try:
                cap.set(cv2.CAP_PROP_FPS, 15)
            except Exception:
                pass
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

            # Short warm-up grab verifies valid frame delivery and actual camera dimensions.
            frame = None
            for _ in range(5):
                ok, f = cap.read()
                if ok and f is not None and f.ndim == 3 and f.shape[2] == 3:
                    frame = f
                    break
                time.sleep(0.03)

            if frame is None:
                cap.release()
                errors.append(f"{backend_name}: no frames received")
                continue

            self._cap = cap
            self.backend_name = backend_name
            self._height, self._width = int(frame.shape[0]), int(frame.shape[1])
            self.name = f"Camera {self.index} ({backend_name})"
            return

        detail = "; ".join(errors) if errors else "no backend available"
        raise RuntimeError(
            f"Could not open camera index {self.index} ({detail}). "
            "Check that it is plugged in and not used by another app."
        )

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._cap is None:
            return False, None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None
        if frame.ndim == 3:
            self._height, self._width = int(frame.shape[0]), int(frame.shape[1])
        return True, frame

    def actual_size(self) -> tuple[int, int]:
        return (self._width, self._height)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class DemoCamera:
    """Synthetic dartboard camera for hardware-free testing, demos, and UI previews."""

    def __init__(self, width: int = 640, height: int = 480) -> None:
        self.index = -1
        self.name = "Demo board (virtual)"
        self._width = int(width)
        self._height = int(height)
        self._lock = threading.Lock()
        self._darts: list[tuple[float, float, float, tuple[int, int, int]]] = []
        self._base_frame = self._render_base_board()
        self._cached_frame: np.ndarray = self._base_frame.copy()
        self._version: int = 0
        self._open = True

    @property
    def frame_version(self) -> int:
        with self._lock:
            return self._version

    @property
    def _scale(self) -> float:
        return min(self._width, self._height) * (170.0 / 480.0) / DOUBLE_OUTER_R

    @property
    def _cx(self) -> float:
        return self._width / 2.0

    @property
    def _cy(self) -> float:
        return self._height / 2.0

    def default_calibration_points(self) -> list[list[float]]:
        r_px = DOUBLE_OUTER_R * self._scale
        return [
            [self._cx, self._cy - r_px],          # Top (D20)
            [self._cx + r_px, self._cy],          # Right (D6)
            [self._cx, self._cy + r_px],          # Bottom (D3)
            [self._cx - r_px, self._cy],          # Left (D11)
        ]

    def _render_base_board(self) -> np.ndarray:
        h, w = self._height, self._width
        cx, cy = int(round(self._cx)), int(round(self._cy))
        s = self._scale

        canvas = np.full((h, w, 3), (44, 42, 40), dtype=np.uint8)
        # Soft radial wall vignette
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        vig = np.clip(1.0 - (dist / (max(w, h) * 0.72)) * 0.48, 0.45, 1.0)
        canvas = np.clip(canvas.astype(np.float32) * vig[..., None], 0, 255).astype(np.uint8)

        # Surround ring
        cv2.circle(canvas, (cx, cy), int(round(220 * s)), (26, 26, 28), -1, cv2.LINE_AA)

        # Segment rings drawn outside-in
        rings = [
            (DOUBLE_OUTER_R, (43, 56, 201), (66, 122, 30)),  # BGR: crimson, green
            (DOUBLE_INNER_R, (28, 29, 31), (223, 232, 236)), # BGR: black, cream
            (TRIPLE_OUTER_R, (43, 56, 201), (66, 122, 30)),
            (TRIPLE_INNER_R, (28, 29, 31), (223, 232, 236)),
        ]
        for r_mm, color_even, color_odd in rings:
            r_px = max(1, int(round(r_mm * s)))
            for i in range(20):
                a0 = -99.0 + i * 18.0
                a1 = a0 + 18.0
                color = color_even if i % 2 == 0 else color_odd
                cv2.ellipse(canvas, (cx, cy), (r_px, r_px), 0.0, a0, a1, color, -1, cv2.LINE_AA)

        # Outer & inner bull
        cv2.circle(canvas, (cx, cy), max(1, int(round(BULL_OUTER_R * s))), (66, 122, 30), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), max(1, int(round(BULL_INNER_R * s))), (43, 56, 201), -1, cv2.LINE_AA)

        # Subtle steel spider wires
        wire = (182, 184, 186)
        for r_mm in (DOUBLE_OUTER_R, DOUBLE_INNER_R, TRIPLE_OUTER_R, TRIPLE_INNER_R, BULL_OUTER_R, BULL_INNER_R):
            cv2.circle(canvas, (cx, cy), max(1, int(round(r_mm * s))), wire, 1, cv2.LINE_AA)
        for i in range(20):
            ang = math.radians(-99.0 + i * 18.0)
            p0 = (int(round(cx + BULL_OUTER_R * s * math.cos(ang))), int(round(cy + BULL_OUTER_R * s * math.sin(ang))))
            p1 = (int(round(cx + DOUBLE_OUTER_R * s * math.cos(ang))), int(round(cy + DOUBLE_OUTER_R * s * math.sin(ang))))
            cv2.line(canvas, p0, p1, wire, 1, cv2.LINE_AA)

        # Segment numbers around the black surround
        num_r = 194.0 * s
        font_scale = max(0.35, min(0.75, 0.48 * s))
        for i, num in enumerate(SEGMENTS):
            ang = math.radians(-90.0 + i * 18.0)
            tx = cx + num_r * math.cos(ang)
            ty = cy + num_r * math.sin(ang)
            text = str(num)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            cv2.putText(
                canvas,
                text,
                (int(round(tx - tw / 2)), int(round(ty + th / 2))),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (236, 236, 240),
                1,
                cv2.LINE_AA,
            )

        return canvas

    def _draw_dart(
        self,
        frame: np.ndarray,
        tip_x: float,
        tip_y: float,
        angle_deg: float,
        flight_color_bgr: tuple[int, int, int],
    ) -> None:
        s = self._scale
        rad = math.radians(angle_deg)
        ux, uy = math.cos(rad), math.sin(rad)
        nx, ny = -uy, ux

        def pt(along: float, across: float) -> tuple[int, int]:
            return (
                int(round(tip_x + (ux * along + nx * across) * s)),
                int(round(tip_y + (uy * along + ny * across) * s)),
            )

        # Thin steel point + barrel
        cv2.line(frame, pt(0, 0), pt(14, 0), (145, 148, 152), max(1, int(round(1.5 * s))), cv2.LINE_AA)
        barrel = np.array([pt(12, -2.5), pt(34, -4.0), pt(34, 4.0), pt(12, 2.5)], dtype=np.int32)
        cv2.fillPoly(frame, [barrel], (205, 198, 185), cv2.LINE_AA)
        # Shaft
        cv2.line(frame, pt(34, 0), pt(54, 0), (38, 42, 48), max(2, int(round(3.0 * s))), cv2.LINE_AA)
        # Broad colored flight at tail end so taper points cleanly toward (tip_x, tip_y)
        flight = np.array(
            [pt(48, 0), pt(64, -14), pt(80, -11), pt(76, 0), pt(80, 11), pt(64, 14)],
            dtype=np.int32,
        )
        cv2.fillPoly(frame, [flight], flight_color_bgr, cv2.LINE_AA)
        cv2.polylines(frame, [flight], True, (240, 240, 245), 1, cv2.LINE_AA)

    def _rebuild_cached_frame_locked(self) -> None:
        frame = self._base_frame.copy()
        for tip_x, tip_y, ang, color in self._darts:
            self._draw_dart(frame, tip_x, tip_y, ang, color)
        self._cached_frame = frame
        self._version += 1

    def inject_dart(
        self,
        px: float,
        py: float,
        angle_deg: float = -35.0,
        flight_color_bgr: tuple[int, int, int] = (235, 132, 10),
    ) -> None:
        with self._lock:
            self._darts.append((float(px), float(py), float(angle_deg), flight_color_bgr))
            self._rebuild_cached_frame_locked()

    def clear_darts(self) -> None:
        with self._lock:
            self._darts.clear()
            self._rebuild_cached_frame_locked()

    def open(self) -> None:
        self._open = True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._open:
            return False, None
        with self._lock:
            return True, self._cached_frame.copy()

    def actual_size(self) -> tuple[int, int]:
        return (self._width, self._height)

    def close(self) -> None:
        self._open = False


def _linux_device_name(idx: int) -> str | None:
    name_path = Path(f"/sys/class/video4linux/video{idx}/name")
    if not name_path.exists():
        return None
    try:
        return name_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def scan_cameras(
    active_index: int | None = None,
    active_name: str | None = None,
    max_indices: int = 6,
    platform_name: str | None = None,
) -> list[dict]:
    """Enumerate cameras safely without re-opening the active exclusive-lock device."""
    plat = (platform_name or sys.platform).lower()
    # Probe using the fastest backend first (CAP_DSHOW on Windows avoids 15s MSMF stalls).
    probe_backend = backend_candidates_for_platform(plat)[0][1]
    results: list[dict] = []

    for idx in range(max(0, int(max_indices))):
        if active_index is not None and idx == int(active_index):
            results.append(
                {
                    "index": idx,
                    "name": active_name or f"Camera {idx} (Active)",
                    "active": True,
                    "available": True,
                }
            )
            continue

        linux_name: str | None = None
        if plat.startswith("linux"):
            linux_name = _linux_device_name(idx)
            if linux_name is not None and is_linux_isp_node(linux_name):
                continue

        cap = cv2.VideoCapture(idx, probe_backend)
        try:
            if not cap.isOpened():
                continue
            ok, frame = cap.read()
            if not ok or frame is None or frame.ndim != 3 or frame.shape[2] != 3:
                continue
            results.append(
                {
                    "index": idx,
                    "name": linux_name or f"Camera {idx}",
                    "active": False,
                    "available": True,
                }
            )
        finally:
            cap.release()

    results.append(
        {
            "index": -1,
            "name": "Demo board (virtual)",
            "active": active_index == -1,
            "available": True,
        }
    )
    return results
