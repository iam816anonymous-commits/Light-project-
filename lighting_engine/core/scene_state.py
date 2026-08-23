"""
SceneState abstraction representing frame perception, geometry, reflectance, and temporal context.
"""

from dataclasses import dataclass, field
import time
from typing import Dict, Any, Optional
import numpy as np


@dataclass
class CameraMetadata:
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    camera_id: int = 0
    focal_length: Optional[float] = None


@dataclass
class SceneState:
    frame_id: int = 0
    timestamp: float = field(default_factory=time.time)
    rgb_frame: Optional[np.ndarray] = None
    subject_mask: Optional[np.ndarray] = None
    depth: Optional[np.ndarray] = None
    normals: Optional[np.ndarray] = None
    albedo: Optional[np.ndarray] = None
    face_landmarks: Optional[np.ndarray] = None
    body_landmarks: Optional[np.ndarray] = None
    motion: Optional[np.ndarray] = None
    camera_metadata: CameraMetadata = field(default_factory=CameraMetadata)
    previous_relit_frame: Optional[np.ndarray] = None
    light_state: Dict[str, Any] = field(default_factory=dict)
    confidence_score: float = 1.0

    def update_frame(
        self,
        frame_id: int,
        rgb_frame: np.ndarray,
        timestamp: Optional[float] = None
    ) -> None:
        """Update scene state with a new incoming frame."""
        self.frame_id = frame_id
        self.rgb_frame = rgb_frame
        self.timestamp = timestamp if timestamp is not None else time.time()

    def update_perception(
        self,
        subject_mask: Optional[np.ndarray] = None,
        depth: Optional[np.ndarray] = None,
        normals: Optional[np.ndarray] = None,
        albedo: Optional[np.ndarray] = None,
        face_landmarks: Optional[np.ndarray] = None,
        body_landmarks: Optional[np.ndarray] = None,
        confidence_score: Optional[float] = None
    ) -> None:
        """Update expensive perception outputs."""
        if subject_mask is not None:
            self.subject_mask = subject_mask
        if depth is not None:
            self.depth = depth
        if normals is not None:
            self.normals = normals
        if albedo is not None:
            self.albedo = albedo
        if face_landmarks is not None:
            self.face_landmarks = face_landmarks
        if body_landmarks is not None:
            self.body_landmarks = body_landmarks
        if confidence_score is not None:
            self.confidence_score = confidence_score

    def get_roi_bounding_box(self, padding_percent: float = 0.15) -> Optional[tuple[int, int, int, int]]:
        """Calculate subject bounding box (ymin, xmin, ymax, xmax) for ROI processing."""
        if self.subject_mask is None or self.rgb_frame is None:
            return None

        nonzero = np.argwhere(self.subject_mask > 0.1)
        if len(nonzero) == 0:
            h, w = self.rgb_frame.shape[:2]
            return 0, 0, h, w

        ymin, xmin = nonzero.min(axis=0)[:2]
        ymax, xmax = nonzero.max(axis=0)[:2]

        h, w = self.rgb_frame.shape[:2]
        pad_h = int((ymax - ymin) * padding_percent)
        pad_w = int((xmax - xmin) * padding_percent)

        ymin = max(0, ymin - pad_h)
        xmin = max(0, xmin - pad_w)
        ymax = min(h, ymax + pad_h)
        xmax = min(w, xmax + pad_w)

        return int(ymin), int(xmin), int(ymax), int(xmax)
