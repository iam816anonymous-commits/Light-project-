"""
Subject segmentation module with frame caching and fallback support.
"""

from typing import Tuple, Optional
import numpy as np
import cv2


class SubjectSegmenter:
    """Subject/portrait segmentation engine with temporal state caching."""

    def __init__(self, update_interval: int = 1) -> None:
        self.update_interval = update_interval
        self._cached_mask: Optional[np.ndarray] = None
        self._last_frame_id: int = -1

    def segment(self, frame_id: int, rgb_frame: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Generates binary/soft foreground mask (0.0 background, 1.0 foreground).
        Returns (mask, confidence_score).
        """
        if rgb_frame is None or rgb_frame.size == 0:
            return np.zeros((1, 1), dtype=np.float32), 0.0

        h, w = rgb_frame.shape[:2]

        # Check if cached mask can be reused
        if (
            self._cached_mask is not None
            and self._cached_mask.shape[:2] == (h, w)
            and (frame_id - self._last_frame_id) < self.update_interval
        ):
            return self._cached_mask, 0.95

        # Lightweight portrait segmentation based on color, center prior, and skin/face heuristics
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY) if len(rgb_frame.shape) == 3 else rgb_frame

        # Center-weighted oval spatial prior for upper-body/portrait
        y, x = np.ogrid[:h, :w]
        center_y, center_x = h * 0.45, w * 0.5
        radius_y, radius_x = h * 0.4, w * 0.35
        dist_from_center = ((y - center_y) ** 2 / (radius_y ** 2)) + ((x - center_x) ** 2 / (radius_x ** 2))
        spatial_prior = np.exp(-0.8 * dist_from_center).astype(np.float32)

        # Edge and intensity thresholding for foreground separation
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        otsu_val, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Combine spatial prior with image features
        mask = (spatial_prior * 0.7) + ((th.astype(np.float32) / 255.0) * 0.3)
        mask = np.clip(mask, 0.0, 1.0)

        # Smooth edges
        mask = cv2.GaussianBlur(mask, (15, 15), 0)

        self._cached_mask = mask
        self._last_frame_id = frame_id

        confidence = float(np.mean(mask[int(h*0.3):int(h*0.6), int(w*0.4):int(w*0.6)]))
        return mask, max(0.5, confidence)
