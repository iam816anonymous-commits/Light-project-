"""
Abstract base class for relighting backends.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np
from lighting_engine.core.scene_state import SceneState
from lighting_engine.core.light import VirtualLight


class RelightingBackend(ABC):
    """Abstract interface for pluggable AI relighting backends."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.is_initialized: bool = False
        self.metrics: Dict[str, Any] = {
            "backend": name,
            "inference_ms": 0.0,
            "fps": 0.0,
            "vram_mb": 0.0,
            "gpu_utilization_pct": 0.0
        }

    @abstractmethod
    def initialize(self) -> bool:
        """Initialize models, CUDA contexts, or execution weights."""
        pass

    @abstractmethod
    def prepare_scene(self, scene_state: SceneState) -> None:
        """Cache geometry, depth, or scene representations prior to inference."""
        pass

    @abstractmethod
    def set_light(self, lights: List[VirtualLight]) -> None:
        """Update 3D virtual light parameters."""
        pass

    @abstractmethod
    def process_frame(self, scene_state: SceneState) -> np.ndarray:
        """
        Process current frame and return relit RGB frame (H, W, 3) uint8.
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset internal temporal states and feature caches."""
        pass

    def get_metrics(self) -> Dict[str, Any]:
        """Return current performance and resource metrics."""
        return self.metrics.copy()
