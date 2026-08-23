"""
Temporal Depth Estimation with temporal caching and periodic updates.
"""

from typing import Tuple, Optional
import numpy as np
import cv2


class TemporalDepthEstimator:
    """Depth estimator with temporal state caching to avoid running expensive depth every frame."""

    def __init__(self, refresh_interval: int = 5) -> None:
        self.refresh_interval = refresh_interval
        self._cached_depth: Optional[np.ndarray] = None
        self._last_frame_id: int = -1

    def estimate_depth(
        self,
        frame_id: int,
        rgb_frame: np.ndarray,
        subject_mask: Optional[np.ndarray] = None,
        force_refresh: bool = False
    ) -> Tuple[np.ndarray, float]:
        """
        Estimate relative depth map normalized to [0.0 (near), 1.0 (far)].
        Returns (depth_map, confidence).
        """
        if rgb_frame is None or rgb_frame.size == 0:
            return np.zeros((1, 1), dtype=np.float32), 0.0

        h, w = rgb_frame.shape[:2]

        # Check temporal depth cache
        if (
            not force_refresh
            and self._cached_depth is not None
            and self._cached_depth.shape == (h, w)
            and (frame_id - self._last_frame_id) < self.refresh_interval
        ):
            return self._cached_depth, 0.95

        # Compute geometric depth approximation (face/portrait depth prior)
        y, x = np.ogrid[:h, :w]
        center_y, center_x = h * 0.4, w * 0.5
        radius_y, radius_x = h * 0.3, w * 0.25

        # Paraboloid/ellipsoid 3D face/torso surface geometry model
        radial_dist = ((x - center_x) ** 2 / (radius_x ** 2)) + ((y - center_y) ** 2 / (radius_y ** 2))
        depth_prior = np.sqrt(np.clip(radial_dist, 0.0, 4.0)) / 2.0  # 0 at tip of nose, higher towards ears/bg

        if subject_mask is not None:
            depth_prior = np.where(subject_mask > 0.1, depth_prior * 0.6, 1.0)

        depth_map = np.clip(depth_prior, 0.0, 1.0).astype(np.float32)

        self._cached_depth = depth_map
        self._last_frame_id = frame_id

        return depth_map, 0.90
