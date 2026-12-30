"""Fast screen capture and visual feature extraction engine."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import mss
import numpy as np


@dataclass
class ScreenFrame:
    """Represents a captured screen frame with metadata."""

    image_bgr: np.ndarray
    width: int
    height: int
    monitor_left: int = 0
    monitor_top: int = 0


class VisionEngine:
    """High-speed screen capture, perceptual hashing, and template matching."""

    def __init__(
        self,
        monitor_index: int = 1,
        resize_max_width: int = 1280,
        jpeg_quality: int = 75,
    ) -> None:
        self.monitor_index = monitor_index
        self.resize_max_width = resize_max_width
        self.jpeg_quality = jpeg_quality
        self._sct: Optional[mss.mss] = None

    def _get_sct(self) -> mss.mss:
        if self._sct is None:
            self._sct = mss.mss()
        return self._sct

    def capture(self) -> ScreenFrame:
        """Capture the target monitor in BGR format."""
        sct = self._get_sct()
        monitors = sct.monitors
        idx = self.monitor_index if self.monitor_index < len(monitors) else 1
        mon = monitors[idx]
        raw = sct.grab(mon)
        img_bgra = np.array(raw, dtype=np.uint8)
        img_bgr = cv2.cvtColor(img_bgra, cv2.COLOR_BGRA2BGR)
        return ScreenFrame(
            image_bgr=img_bgr,
            width=mon["width"],
            height=mon["height"],
            monitor_left=mon["left"],
            monitor_top=mon["top"],
        )

    def resize_for_ai(self, image_bgr: np.ndarray) -> np.ndarray:
        """Downscale image while preserving aspect ratio for fast VLM/UI transfer."""
        h, w = image_bgr.shape[:2]
        if w <= self.resize_max_width:
            return image_bgr
        scale = self.resize_max_width / float(w)
        new_h = max(1, int(h * scale))
        return cv2.resize(image_bgr, (self.resize_max_width, new_h), interpolation=cv2.INTER_AREA)

    def encode_jpeg_base64(self, image_bgr: np.ndarray) -> str:
        """Encode BGR image to base64 JPEG string."""
        resized = self.resize_for_ai(image_bgr)
        ok, buf = cv2.imencode(
            ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        )
        if not ok:
            raise RuntimeError("Failed to encode frame as JPEG.")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    @staticmethod
    def compute_signature(image_bgr: np.ndarray, grid_size: Tuple[int, int] = (32, 18)) -> np.ndarray:
        """Compute a compact normalized visual signature vector for fast similarity matching."""
        small = cv2.resize(image_bgr, grid_size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        vec = gray.flatten()
        norm = np.linalg.norm(vec)
        if norm > 1e-6:
            vec /= norm
        return vec

    @staticmethod
    def cosine_similarity(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        """Return cosine similarity in [0.0, 1.0] between two normalized signatures."""
        if sig_a.shape != sig_b.shape:
            return 0.0
        sim = float(np.dot(sig_a, sig_b))
        return max(0.0, min(1.0, sim))

    @staticmethod
    def frame_diff_ratio(frame_a_bgr: np.ndarray, frame_b_bgr: np.ndarray, threshold: int = 20) -> float:
        """Compute fraction of pixels that changed significantly between two frames."""
        if frame_a_bgr.shape != frame_b_bgr.shape:
            return 1.0
        small_a = cv2.resize(frame_a_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        small_b = cv2.resize(frame_b_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        diff = cv2.absdiff(small_a, small_b)
        gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        changed = int(np.sum(gray_diff > threshold))
        return changed / float(gray_diff.size)

    @staticmethod
    def find_template(
        screen_bgr: np.ndarray,
        template_bgr: np.ndarray,
        threshold: float = 0.85,
    ) -> Optional[Tuple[float, float, float]]:
        """Find template in screen. Returns normalized (cx, cy, confidence) or None."""
        sh, sw = screen_bgr.shape[:2]
        th, tw = template_bgr.shape[:2]
        if th > sh or tw > sw:
            return None
        res = cv2.matchTemplate(screen_bgr, template_bgr, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < threshold:
            return None
        cx = (max_loc[0] + tw / 2.0) / float(sw)
        cy = (max_loc[1] + th / 2.0) / float(sh)
        return (cx, cy, float(max_val))
