"""
Unit tests for pluggable relighting backends (LiveLight, PortraitRelighting, FastRelighter).
"""

import numpy as np
import pytest
from lighting_engine.core.scene_state import SceneState
from lighting_engine.core.light import VirtualLight, LightType
from lighting_engine.backends.livelight import LiveLightBackend
from lighting_engine.backends.portrait_relighting import PortraitRelightingBackend
from lighting_engine.backends.fast_relighter import FastRelightBackend


def create_test_scene():
    scene = SceneState()
    rgb = np.ones((100, 100, 3), dtype=np.uint8) * 128
    mask = np.ones((100, 100), dtype=np.float32)
    depth = np.zeros((100, 100), dtype=np.float32)
    normals = np.zeros((100, 100, 3), dtype=np.float32)
    normals[..., 2] = 1.0

    scene.update_frame(frame_id=1, rgb_frame=rgb)
    scene.update_perception(subject_mask=mask, depth=depth, normals=normals)
    return scene


def test_livelight_backend():
    backend = LiveLightBackend(num_planes=3)
    assert backend.initialize() is True
    assert backend.name == "LiveLight"

    scene = create_test_scene()
    lights = [VirtualLight(id="l1", position=(0.0, 0.0, 1.0), intensity=1.2)]
    backend.set_light(lights)

    output = backend.process_frame(scene)
    assert output.shape == (100, 100, 3)
    assert output.dtype == np.uint8
    metrics = backend.get_metrics()
    assert metrics["inference_ms"] >= 0.0


def test_portrait_relighting_backend():
    backend = PortraitRelightingBackend()
    assert backend.initialize() is True
    assert backend.name == "PortraitRelighting"

    scene = create_test_scene()
    lights = [VirtualLight(id="l1", position=(0.5, 0.5, 1.0), intensity=1.0)]
    backend.set_light(lights)

    output = backend.process_frame(scene)
    assert output.shape == (100, 100, 3)
    assert output.dtype == np.uint8


def test_fast_relighter_backend():
    backend = FastRelightBackend()
    assert backend.initialize() is True
    assert backend.name == "FastRelighter"

    scene = create_test_scene()
    lights = [VirtualLight(id="l1", position=(-0.5, 0.0, 1.0), intensity=1.0)]
    backend.set_light(lights)

    output = backend.process_frame(scene)
    assert output.shape == (100, 100, 3)
    assert output.dtype == np.uint8
    metrics = backend.get_metrics()
    assert metrics["inference_ms"] < 50.0  # Must be fast (<50ms)
