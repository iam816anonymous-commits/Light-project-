"""
Physics-informed shading calculation (Lambertian diffuse, Blinn-Phong specular, Rim light, Distance attenuation).
"""

from typing import List, Tuple, Dict
import numpy as np
from lighting_engine.core.light import VirtualLight


class PhysicsShadingEngine:
    """Calculates realistic lighting irradiance maps based on surface geometry and 3D lights."""

    def __init__(self) -> None:
        self._grid_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

    def _get_grid(self, h: int, w: int) -> Tuple[np.ndarray, np.ndarray]:
        if (h, w) not in self._grid_cache:
            grid_y, grid_x = np.ogrid[0:h, 0:w]
            pos_x = ((grid_x / (w / 2.0)) - 1.0).astype(np.float32)
            pos_y = (1.0 - (grid_y / (h / 2.0))).astype(np.float32)
            self._grid_cache[(h, w)] = (pos_x, pos_y)
        return self._grid_cache[(h, w)]

    def compute_irradiance(
        self,
        normals: np.ndarray,
        depth_map: np.ndarray,
        lights: List[VirtualLight],
        frame_shape: Tuple[int, int]
    ) -> np.ndarray:
        """
        Computes 3-channel RGB irradiance map (H, W, 3) in float32 [0, np.inf].
        """
        h, w = frame_shape
        if normals is None or normals.shape[:2] != (h, w):
            return np.ones((h, w, 3), dtype=np.float32)

        pos_x, pos_y = self._get_grid(h, w)
        pos_z = depth_map if depth_map is not None else np.zeros((h, w), dtype=np.float32)

        nx = normals[..., 0]
        ny = normals[..., 1]
        nz = normals[..., 2]

        total_irradiance = np.zeros((h, w, 3), dtype=np.float32)

        for light in lights:
            if not light.enabled:
                continue

            lx, ly, lz = light.position
            lr, lg, lb = light.color

            # Vector from surface pixel to 3D light
            dir_x = lx - pos_x
            dir_y = ly - pos_y
            dir_z = lz - pos_z

            # Distance and normalized light direction L
            dist_sq = (dir_x * dir_x) + (dir_y * dir_y) + (dir_z * dir_z) + 0.01
            dist = np.sqrt(dist_sq)

            L_x = dir_x / dist
            L_y = dir_y / dist
            L_z = dir_z / dist

            # Smooth distance attenuation with base ambient illumination
            radius = max(0.5, light.radius)
            attenuation = 0.5 + (0.5 / (1.0 + (dist_sq / (radius * radius * 4.0))))

            # 1. Diffuse Shading: N · L
            N_dot_L = (nx * L_x) + (ny * L_y) + (nz * L_z)
            diffuse = np.maximum(0.1, N_dot_L)

            # 2. Specular Highlights
            H_z = L_z + 1.0
            H_norm = np.sqrt((L_x * L_x) + (L_y * L_y) + (H_z * H_z)) + 1e-5

            H_x = L_x / H_norm
            H_y = L_y / H_norm
            H_z = H_z / H_norm

            N_dot_H = (nx * H_x) + (ny * H_y) + (nz * H_z)
            specular = np.power(np.maximum(0.0, N_dot_H), 16.0) * 0.2

            # 3. Rim Lighting
            rim = np.maximum(0.0, 1.0 - nz) ** 2
            rim_factor = np.where(L_z < 0, rim * 1.2, 0.0)

            intensity_atten = (diffuse + specular + rim_factor) * (attenuation * light.intensity)

            total_irradiance[..., 0] += intensity_atten * lr
            total_irradiance[..., 1] += intensity_atten * lg
            total_irradiance[..., 2] += intensity_atten * lb

        return total_irradiance.astype(np.float32)
