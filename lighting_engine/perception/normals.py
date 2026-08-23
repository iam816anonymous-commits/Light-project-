"""
Surface Normal estimator derived from depth geometry and gradient fields.
"""

from typing import Tuple
import numpy as np
import cv2


class NormalEstimator:
    """Computes 3D unit surface normal vectors (Nx, Ny, Nz) from depth map."""

    def estimate_normals(self, depth_map: np.ndarray) -> np.ndarray:
        """
        Calculates normalized surface normals (H, W, 3).
        Nx: left-right normal (-1 left, +1 right)
        Ny: top-bottom normal (-1 top, +1 bottom)
        Nz: camera-facing normal (+1 pointing towards camera)
        """
        if depth_map is None or depth_map.size == 0:
            return np.zeros((1, 1, 3), dtype=np.float32)

        # Calculate spatial gradients
        dz_dx = cv2.Sobel(depth_map, cv2.CV_32F, 1, 0, ksize=3)
        dz_dy = cv2.Sobel(depth_map, cv2.CV_32F, 0, 1, ksize=3)

        # Scale factor for gradient impact on normal tilt
        gradient_scale = 5.0
        nx = -dz_dx * gradient_scale
        ny = -dz_dy * gradient_scale
        nz = np.ones_like(depth_map, dtype=np.float32)

        normals = np.stack([nx, ny, nz], axis=-1)

        # Vector length normalization
        norm = np.linalg.norm(normals, axis=-1, keepdims=True)
        norm[norm == 0] = 1.0
        normals = normals / norm

        return normals.astype(np.float32)
