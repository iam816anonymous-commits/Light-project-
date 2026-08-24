"""
Unit and integration tests for compositing, ROI processing, temporal stabilization, and AsyncPipeline with adaptive modes.
"""

import time
import numpy as np
import pytest
from lighting_engine.compositing.roi_processor import ROIProcessor
from lighting_engine.compositing.temporal import TemporalStabilizer
from lighting_engine.core.pipeline import AsyncPipeline, AdaptivePerformanceController


def test_roi_processor():
    processor = ROIProcessor(target_roi_size=256)
    full_frame = np.ones((720, 1280, 3), dtype=np.uint8) * 100
    bbox = (100, 200, 500, 800)

    def dummy_relight(crop: np.ndarray) -> np.ndarray:
        return np.clip(crop.astype(np.float32) * 1.5, 0, 255).astype(np.uint8)

    relit_full = processor.process_roi(full_frame, bbox, dummy_relight)
    assert relit_full.shape == (720, 1280, 3)
    assert np.array_equal(relit_full[10, 10], [100, 100, 100])
    assert relit_full[300, 500, 0] > 100


def test_temporal_stabilizer():
    stabilizer = TemporalStabilizer(alpha=0.8)
    frame1 = np.ones((100, 100, 3), dtype=np.uint8) * 100
    frame2 = np.ones((100, 100, 3), dtype=np.uint8) * 200

    out1 = stabilizer.stabilize(frame1)
    assert np.array_equal(out1, frame1)

    out2 = stabilizer.stabilize(frame2)
    assert 170 <= out2[0, 0, 0] <= 190


def test_adaptive_performance_controller():
    controller = AdaptivePerformanceController(mode="BALANCED", hysteresis_cooldown_frames=2)

    # High latency should trigger PERFORMANCE mode
    mode1 = controller.update_mode(70.0)
    assert mode1 == "PERFORMANCE"

    # Cooldown should prevent instant toggle back
    mode2 = controller.update_mode(10.0)
    assert mode2 == "PERFORMANCE"
    mode3 = controller.update_mode(10.0)
    assert mode3 == "PERFORMANCE"

    # After cooldown, low latency transitions to BALANCED
    mode4 = controller.update_mode(10.0)
    assert mode4 == "BALANCED"


def test_async_pipeline_sync_and_async():
    pipeline = AsyncPipeline(backend_name="FastRelighter", performance_mode="BALANCED")
    frame = np.ones((720, 1280, 3), dtype=np.uint8) * 128

    out_frame = pipeline.process_single_frame(frame_id=1, rgb_frame=frame)
    assert out_frame.shape == (720, 1280, 3)
    assert pipeline.pipeline_metrics["total_latency_ms"] < 500.0

    assert pipeline.set_backend("LiveLight") is True
    assert pipeline.active_backend_name == "LiveLight"

    out_livelight = pipeline.process_single_frame(frame_id=2, rgb_frame=frame)
    assert out_livelight.shape == (720, 1280, 3)

    pipeline.start_async_worker()
    pipeline.in_queue.put(frame)
    async_out = pipeline.out_queue.get(timeout=2.0)
    assert async_out.shape == (720, 1280, 3)
    pipeline.stop_async_worker()
