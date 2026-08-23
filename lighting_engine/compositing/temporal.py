"""
Temporal Stabilizer for frame-to-frame flicker reduction and identity preservation.
"""

from typing import Optional
import numpy as np
import cv2


class TemporalStabilizer:
    """
    Applies exponential moving average temporal smoothing and motion-guided temporal residual updates
    to prevent frame flickering and shadow jumping.
    """

    def __init__(self, alpha: float = 0.85) -> None:
        """
        alpha: Weight for current frame (0.85 current, 0.15 previous smoothed state).
        """
        self.alpha = alpha
        self._prev_relit_frame: Optional[np.ndarray] = None

    def stabilize(self, current_relit_frame: np.ndarray, motion_flow: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Applies temporal stabilization to current relit frame.
        """
        if current_relit_frame is None:
            return np.zeros((1, 1, 3), dtype=np.uint8)

        if self._prev_relit_frame is None or self._prev_relit_frame.shape != current_relit_frame.shape:
            self._prev_relit_frame = current_relit_frame.copy()
            return current_relit_frame

        curr_float = current_relit_frame.astype(np.float32)
        prev_float = self._prev_relit_frame.astype(np.float32)

        if motion_flow is not None and motion_flow.shape[:2] == current_relit_frame.shape[:2]:
            # Warp previous frame according to optical flow field
            h, w = current_relit_frame.shape[:2]
            flow_x, flow_y = motion_flow[..., 0], motion_flow[..., 1]
            grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
            map_x = (grid_x + flow_x).astype(np.float32)
            map_y = (grid_y + flow_y).astype(np.float32)
            prev_float = cv2.remap(prev_float, map_x, map_y, interpolation=cv2.INTER_LINEAR)

        # Smooth current frame with previous frame
        stabilized = (curr_float * self.alpha) + (prev_float * (1.0 - self.alpha))
        stabilized_uint8 = np.clip(stabilized, 0.0, 255.0).astype(np.uint8)

        self._prev_relit_frame = stabilized_uint8
        return stabilized_uint8

    def reset(self) -> None:
        self._prev_relit_frame = None
