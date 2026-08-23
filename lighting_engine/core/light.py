"""
3D Virtual Light representation and Lighting Engine manager.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Any, Tuple, Optional
import numpy as np


class LightType(str, Enum):
    POINT = "point"
    AREA = "area"
    SPOT = "spot"
    DIRECTIONAL = "directional"
    HDR_ENVIRONMENT = "hdr_environment"


@dataclass
class VirtualLight:
    id: str
    type: LightType = LightType.POINT
    position: Tuple[float, float, float] = (0.0, 1.0, 1.5)  # X (left-right), Y (up-down), Z (depth)
    color: Tuple[float, float, float] = (1.0, 1.0, 1.0)      # RGB floats [0.0, 1.0]
    intensity: float = 1.0
    radius: float = 0.5                                       # Softness / Area size
    enabled: bool = True

    def set_position(self, x: float, y: float, z: float) -> None:
        self.position = (float(x), float(y), float(z))

    def set_color(self, r: float, g: float, b: float) -> None:
        self.color = (float(r), float(g), float(b))

    def set_intensity(self, intensity: float) -> None:
        self.intensity = max(0.0, float(intensity))

    def set_radius(self, radius: float) -> None:
        self.radius = max(0.01, float(radius))

    def to_livelight_params(self, frame_width: int = 1280, frame_height: int = 720) -> Dict[str, float]:
        """Convert 3D light coordinates to LiveLight conceptual parameters (light_u, light_v, light_z_rel, etc.)."""
        x, y, z = self.position
        r, g, b = self.color

        # Normalize u, v to [0, 1] relative to viewport center
        light_u = 0.5 + (x / 2.0)
        light_v = 0.5 - (y / 2.0)
        light_z_rel = z

        return {
            "light_u": float(np.clip(light_u, 0.0, 1.0)),
            "light_v": float(np.clip(light_v, 0.0, 1.0)),
            "light_z_rel": float(light_z_rel),
            "light_intensity": self.intensity,
            "light_r": r,
            "light_g": g,
            "light_b": b,
            "light_radius": self.radius
        }


class LightingEngine:
    """Manager for multiple virtual 3D lights in the scene (Key, Fill, Rim)."""

    def __init__(self) -> None:
        self.lights: Dict[str, VirtualLight] = {}
        # Setup default Key light
        self.add_light(VirtualLight(id="key_light", type=LightType.POINT, position=(-0.5, 0.5, 1.0), intensity=1.0))

    def add_light(self, light: VirtualLight) -> None:
        self.lights[light.id] = light

    def get_light(self, light_id: str) -> Optional[VirtualLight]:
        return self.lights.get(light_id)

    def remove_light(self, light_id: str) -> bool:
        if light_id in self.lights:
            del self.lights[light_id]
            return True
        return False

    def setup_three_point_lighting(self) -> None:
        """Helper to set up classic 3-point lighting setup (Key, Fill, Rim)."""
        self.lights.clear()
        self.add_light(VirtualLight(id="key_light", type=LightType.AREA, position=(-0.6, 0.6, 1.2), color=(1.0, 0.95, 0.9), intensity=1.2, radius=0.6))
        self.add_light(VirtualLight(id="fill_light", type=LightType.AREA, position=(0.6, 0.3, 1.5), color=(0.9, 0.95, 1.0), intensity=0.4, radius=0.8))
        self.add_light(VirtualLight(id="rim_light", type=LightType.POINT, position=(0.0, 0.8, -1.0), color=(1.0, 1.0, 1.0), intensity=1.5, radius=0.3))

    def get_active_lights(self) -> List[VirtualLight]:
        return [light for light in self.lights.values() if light.enabled]

    def to_dict(self) -> Dict[str, Any]:
        return {
            light_id: {
                "id": light.id,
                "type": light.type.value,
                "position": light.position,
                "color": light.color,
                "intensity": light.intensity,
                "radius": light.radius,
                "enabled": light.enabled
            }
            for light_id, light in self.lights.items()
        }
