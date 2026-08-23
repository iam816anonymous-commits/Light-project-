"""
Unit tests for perception modules (segmenter, depth estimator, normal estimator, shading, and fallback detector).
"""

import numpy as np
import pytest
from lighting_engine.perception.segmenter import SubjectSegmenter
from lighting_engine.perception.depth import TemporalDepthEstimator
from lighting_engine.perception.normals import NormalEstimator
from lighting_engine.perception.shading import PhysicsShadingEngine
from lighting_engine.perception.fallback import FailureDetector
from lighting_engine.core.light import VirtualLight, LightType


def test_subject_segmenter_and_caching():
    segmenter = SubjectSegmenter(update_interval=3)
    frame = np.ones((100, 100, 3), dtype=np.uint8) * 128

    mask1, conf1 = segmenter.segment(frame_id=1, rgb_frame=frame)
    assert mask1.shape == (100, 100)
    assert conf1 > 0.0

    # Frame 2 should reuse cache
    mask2, conf2 = segmenter.segment(frame_id=2, rgb_frame=frame)
    assert np.array_equal(mask1, mask2)


def test_depth_and_normal_estimation():
    depth_estimator = TemporalDepthEstimator(refresh_interval=2)
    normal_estimator = NormalEstimator()

    frame = np.ones((100, 100, 3), dtype=np.uint8) * 200
    mask = np.ones((100, 100), dtype=np.float32)

    depth_map, conf = depth_estimator.estimate_depth(frame_id=1, rgb_frame=frame, subject_mask=mask)
    assert depth_map.shape == (100, 100)
    assert 0.0 <= np.min(depth_map) <= np.max(depth_map) <= 1.0

    normals = normal_estimator.estimate_normals(depth_map)
    assert normals.shape == (100, 100, 3)
    norm_lens = np.linalg.norm(normals, axis=-1)
    assert np.allclose(norm_lens, 1.0, atol=1e-3)


def test_physics_shading_engine():
    shading_engine = PhysicsShadingEngine()
    normals = np.zeros((100, 100, 3), dtype=np.float32)
    normals[..., 2] = 1.0  # Pointing straight at camera

    depth = np.zeros((100, 100), dtype=np.float32)
    lights = [
        VirtualLight(id="left_light", position=(-1.0, 0.0, 1.0), color=(1.0, 0.0, 0.0), intensity=1.0),
        VirtualLight(id="right_light", position=(1.0, 0.0, 1.0), color=(0.0, 0.0, 1.0), intensity=1.0)
    ]

    irradiance = shading_engine.compute_irradiance(normals, depth, lights, (100, 100))
    assert irradiance.shape == (100, 100, 3)
    # Check left side has more red, right side has more blue
    assert irradiance[50, 10, 0] > irradiance[50, 90, 0]  # Red dominant on left
    assert irradiance[50, 90, 2] > irradiance[50, 10, 2]  # Blue dominant on right


def test_failure_detector_and_fallback():
    detector = FailureDetector(confidence_threshold=0.5)
    frame = np.ones((100, 100, 3), dtype=np.uint8) * 100
    relit = np.ones((100, 100, 3), dtype=np.uint8) * 200
    mask = np.ones((100, 100), dtype=np.float32)

    is_valid, weight = detector.evaluate_quality(frame, mask, confidence_score=0.9)
    assert is_valid is True
    assert weight == 1.0
    assert detector.active_mode == "AI RELIGHT"

    # Test low confidence triggers FAST FALLBACK
    is_valid_low, weight_low = detector.evaluate_quality(frame, mask, confidence_score=0.2)
    assert is_valid_low is False
    assert detector.active_mode == "FAST FALLBACK"

    blended = detector.apply_fallback_blend(frame, relit, fallback_weight=0.5)
    assert blended[0, 0, 0] == 150  # Midpoint between 100 and 200
