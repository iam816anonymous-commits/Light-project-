"""
Failure detection and graceful fallback engine.
"""

from typing import Tuple, Optional
import numpy as np
import cv2


class FailureDetector:
    """Monitors perception confidence and temporal frame residuals to prevent visual artifacts on tracking loss."""

    def __init__(self, confidence_threshold: float = 0.4, residual_threshold: float = 40.0) -> None:
        self.confidence_threshold = confidence_threshold
        self.residual_threshold = residual_threshold
        self._prev_gray: Optional[np.ndarray] = None
        self.active_mode: str = "AI RELIGHT"  # "AI RELIGHT" or "FAST FALLBACK"

    def evaluate_quality(
        self,
        rgb_frame: np.ndarray,
        subject_mask: Optional[np.ndarray],
        confidence_score: float
    ) -> Tuple[bool, float]:
        """
        Evaluates frame confidence and stability.
        Returns (is_valid, blending_weight).
        blending_weight = 1.0 for full AI relighting, lower values for fallback.
        """
        if confidence_score < self.confidence_threshold:
            # Low confidence -> fallback
            self.active_mode = "FAST FALLBACK"
            return False, max(0.1, confidence_score)

        if subject_mask is None or np.sum(subject_mask) < 10.0:
            self.active_mode = "FAST FALLBACK"
            return False, 0.0

        # Calculate frame-to-frame residual motion
        gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY) if len(rgb_frame.shape) == 3 else rgb_frame

        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            diff = cv2.absdiff(gray, self._prev_gray)
            mean_residual = float(np.mean(diff))

            if mean_residual > self.residual_threshold:
                # Sudden drastic frame change / cut -> scale down blending weight
                weight = float(np.clip(1.0 - ((mean_residual - self.residual_threshold) / 50.0), 0.2, 1.0))
                self._prev_gray = gray
                self.active_mode = "FAST FALLBACK" if weight < 0.8 else "AI RELIGHT"
                return True, weight

        self._prev_gray = gray
        self.active_mode = "AI RELIGHT"
        return True, 1.0

    def apply_fallback_blend(
        self,
        original_frame: np.ndarray,
        relit_frame: np.ndarray,
        fallback_weight: float
    ) -> np.ndarray:
        """
        Gracefully blends relit frame back towards original frame based on confidence weight.
        """
        if fallback_weight >= 0.99:
            return relit_frame

        fallback_weight = float(np.clip(fallback_weight, 0.0, 1.0))
        blended = (relit_frame.astype(np.float32) * fallback_weight) + (original_frame.astype(np.float32) * (1.0 - fallback_weight))
        return np.clip(blended, 0.0, 255.0).astype(np.uint8)
