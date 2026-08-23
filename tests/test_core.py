"""
Unit tests for core data structures (SceneState, VirtualLight, LightingEngine).
"""

import numpy as np
import pytest
from lighting_engine.core.scene_state import SceneState, CameraMetadata
from lighting_engine.core.light import VirtualLight, LightType, LightingEngine


def test_scene_state_initialization_and_update():
    scene = SceneState()
    assert scene.frame_id == 0
    assert scene.confidence_score == 1.0

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    scene.update_frame(frame_id=1, rgb_frame=frame, timestamp=100.0)
    assert scene.frame_id == 1
    assert scene.timestamp == 100.0

    mask = np.zeros((720, 1280), dtype=np.float32)
    mask[200:500, 300:700] = 1.0
    scene.update_perception(subject_mask=mask, confidence_score=0.95)

    assert scene.confidence_score == 0.95
    roi = scene.get_roi_bounding_box(padding_percent=0.1)
    assert roi is not None
    ymin, xmin, ymax, xmax = roi
    assert ymin < 200 and xmin < 300
    assert ymax > 500 and xmax > 700


def test_virtual_light_and_livelight_conversion():
    light = VirtualLight(
        id="main_light",
        type=LightType.POINT,
        position=(-0.5, 0.5, 1.2),
        color=(1.0, 0.8, 0.6),
        intensity=1.5,
        radius=0.4
    )

    params = light.to_livelight_params()
    assert "light_u" in params
    assert "light_v" in params
    assert "light_z_rel" in params
    assert params["light_intensity"] == 1.5
    assert params["light_r"] == 1.0
    assert params["light_g"] == 0.8
    assert params["light_b"] == 0.6


def test_lighting_engine_three_point():
    engine = LightingEngine()
    assert len(engine.lights) == 1
    assert "key_light" in engine.lights

    engine.setup_three_point_lighting()
    assert len(engine.lights) == 3
    assert "key_light" in engine.lights
    assert "fill_light" in engine.lights
    assert "rim_light" in engine.lights

    active = engine.get_active_lights()
    assert len(active) == 3

    dict_repr = engine.to_dict()
    assert "key_light" in dict_repr
    assert dict_repr["key_light"]["type"] == "area"
