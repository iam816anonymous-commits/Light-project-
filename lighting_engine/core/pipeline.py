"""
Asynchronous Video & Relighting Pipeline with Frame Scheduling, Bounded Queues, and Adaptive Performance Modes.
"""

import time
import queue
import threading
from typing import Optional, Dict, Any, List
import numpy as np
import cv2

from lighting_engine.core.scene_state import SceneState
from lighting_engine.core.light import LightingEngine, VirtualLight
from lighting_engine.perception.segmenter import SubjectSegmenter
from lighting_engine.perception.depth import TemporalDepthEstimator
from lighting_engine.perception.normals import NormalEstimator
from lighting_engine.perception.fallback import FailureDetector
from lighting_engine.backends.base import RelightingBackend
from lighting_engine.backends.fast_relighter import FastRelightBackend
from lighting_engine.backends.livelight import LiveLightBackend
from lighting_engine.backends.portrait_relighting import PortraitRelightingBackend
from lighting_engine.compositing.roi_processor import ROIProcessor
from lighting_engine.compositing.temporal import TemporalStabilizer


class AdaptivePerformanceController:
    """
    Performance Controller switching between QUALITY, BALANCED, and PERFORMANCE modes with hysteresis.
    """

    def __init__(self, mode: str = "BALANCED", hysteresis_cooldown_frames: int = 30) -> None:
        self.mode = mode
        self.cooldown_counter = 0
        self.hysteresis_cooldown_frames = hysteresis_cooldown_frames

    def update_mode(self, current_latency_ms: float) -> str:
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            return self.mode

        if current_latency_ms > 45.0 and self.mode == "QUALITY":
            self.mode = "BALANCED"
            self.cooldown_counter = self.hysteresis_cooldown_frames
        elif current_latency_ms > 65.0 and self.mode == "BALANCED":
            self.mode = "PERFORMANCE"
            self.cooldown_counter = self.hysteresis_cooldown_frames
        elif current_latency_ms < 25.0 and self.mode == "PERFORMANCE":
            self.mode = "BALANCED"
            self.cooldown_counter = self.hysteresis_cooldown_frames
        elif current_latency_ms < 15.0 and self.mode == "BALANCED":
            self.mode = "QUALITY"
            self.cooldown_counter = self.hysteresis_cooldown_frames

        return self.mode


class AsyncPipeline:
    """
    Real-Time AI Virtual Lighting Pipeline with async capture/processing queues and frame scheduling.
    """

    def __init__(self, backend_name: str = "FastRelighter", performance_mode: str = "BALANCED", max_queue_size: int = 2) -> None:
        self.lighting_engine = LightingEngine()
        self.perf_controller = AdaptivePerformanceController(mode=performance_mode)

        # Performance settings based on mode
        self._apply_performance_mode(performance_mode)

        # Modules
        self.segmenter = SubjectSegmenter(update_interval=2)
        self.depth_estimator = TemporalDepthEstimator(refresh_interval=self.depth_refresh_interval)
        self.normal_estimator = NormalEstimator()
        self.failure_detector = FailureDetector()
        self.roi_processor = ROIProcessor(target_roi_size=self.target_roi_size)
        self.temporal_stabilizer = TemporalStabilizer()

        # Pluggable Backends
        self.backends: Dict[str, RelightingBackend] = {
            "FastRelighter": FastRelightBackend(),
            "LiveLight": LiveLightBackend(),
            "PortraitRelighting": PortraitRelightingBackend()
        }
        self.active_backend_name = backend_name
        self.active_backend = self.backends[backend_name]
        self.active_backend.initialize()

        # Pipeline state & bounded threading queues
        self.is_running = False
        self.scene_state = SceneState()
        self.mode: str = "relit"  # "original" or "relit"

        self.in_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)  # Bounded to prevent latency growth
        self.out_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)

        self._worker_thread: Optional[threading.Thread] = None

        # Metrics
        self.pipeline_metrics: Dict[str, float] = {
            "fps": 0.0,
            "total_latency_ms": 0.0,
            "perception_ms": 0.0,
            "relighting_ms": 0.0,
            "compositing_ms": 0.0,
            "performance_mode": performance_mode
        }

    def _apply_performance_mode(self, mode: str) -> None:
        if mode == "QUALITY":
            self.depth_refresh_interval = 1
            self.target_roi_size = 768
        elif mode == "PERFORMANCE":
            self.depth_refresh_interval = 10
            self.target_roi_size = 256
        else:  # BALANCED
            self.depth_refresh_interval = 5
            self.target_roi_size = 512

    def set_backend(self, backend_name: str) -> bool:
        if backend_name in self.backends:
            self.active_backend_name = backend_name
            self.active_backend = self.backends[backend_name]
            if not self.active_backend.is_initialized:
                self.active_backend.initialize()
            return True
        return False

    def process_single_frame(self, frame_id: int, rgb_frame: np.ndarray) -> np.ndarray:
        """Process a single frame synchronously through the pipeline."""
        t0 = time.perf_counter()

        if rgb_frame is None:
            return np.zeros((720, 1280, 3), dtype=np.uint8)

        # 1. Camera Capture & Frame State Update
        self.scene_state.update_frame(frame_id=frame_id, rgb_frame=rgb_frame)

        if self.mode == "original":
            return rgb_frame

        # 2. Perception Stage (Scheduled)
        t_per_start = time.perf_counter()

        mask, seg_conf = self.segmenter.segment(frame_id, rgb_frame)
        depth_map, depth_conf = self.depth_estimator.estimate_depth(
            frame_id, rgb_frame, subject_mask=mask, force_refresh=(frame_id % self.depth_refresh_interval == 0)
        )
        normals = self.normal_estimator.estimate_normals(depth_map)

        self.scene_state.update_perception(
            subject_mask=mask,
            depth=depth_map,
            normals=normals,
            confidence_score=min(seg_conf, depth_conf)
        )
        t_per_ms = (time.perf_counter() - t_per_start) * 1000.0

        # 3. Virtual Light Engine Update
        active_lights = self.lighting_engine.get_active_lights()
        self.active_backend.set_light(active_lights)

        # 4. Failure Detection
        is_valid, fallback_weight = self.failure_detector.evaluate_quality(
            rgb_frame, mask, self.scene_state.confidence_score
        )

        # 5. ROI Relighting & Backend Processing
        t_rel_start = time.perf_counter()
        bbox = self.scene_state.get_roi_bounding_box()

        def relight_sub_crop(crop_rgb: np.ndarray) -> np.ndarray:
            sub_scene = SceneState()
            sub_scene.update_frame(frame_id, crop_rgb)
            h_c, w_c = crop_rgb.shape[:2]
            sub_mask = cv2.resize(mask, (w_c, h_c), interpolation=cv2.INTER_NEAREST)
            sub_depth = cv2.resize(depth_map, (w_c, h_c), interpolation=cv2.INTER_NEAREST)
            sub_normals = cv2.resize(normals, (w_c, h_c), interpolation=cv2.INTER_NEAREST)
            sub_scene.update_perception(subject_mask=sub_mask, depth=sub_depth, normals=sub_normals)
            return self.active_backend.process_frame(sub_scene)

        self.roi_processor.target_roi_size = self.target_roi_size
        relit_frame = self.roi_processor.process_roi(rgb_frame, bbox, relight_sub_crop)
        t_rel_ms = (time.perf_counter() - t_rel_start) * 1000.0

        # 6. Fallback Blending if confidence is low
        relit_frame = self.failure_detector.apply_fallback_blend(rgb_frame, relit_frame, fallback_weight)

        # 7. Temporal Stabilization
        t_comp_start = time.perf_counter()
        output_frame = self.temporal_stabilizer.stabilize(relit_frame)
        t_comp_ms = (time.perf_counter() - t_comp_start) * 1000.0

        total_latency_ms = (time.perf_counter() - t0) * 1000.0

        # Adapt performance mode based on latency
        new_mode = self.perf_controller.update_mode(total_latency_ms)
        self._apply_performance_mode(new_mode)

        self.pipeline_metrics["perception_ms"] = t_per_ms
        self.pipeline_metrics["relighting_ms"] = t_rel_ms
        self.pipeline_metrics["compositing_ms"] = t_comp_ms
        self.pipeline_metrics["total_latency_ms"] = total_latency_ms
        self.pipeline_metrics["fps"] = 1000.0 / max(0.1, total_latency_ms)
        self.pipeline_metrics["performance_mode"] = new_mode

        return output_frame

    def start_async_worker(self) -> None:
        """Start async thread pipeline with bounded queue frame dropping."""
        self.is_running = True

        def _worker():
            frame_count = 0
            while self.is_running:
                try:
                    rgb_frame = self.in_queue.get(timeout=0.05)
                    frame_count += 1

                    # Drop stale frames if queue has newer frames waiting
                    while not self.in_queue.empty():
                        try:
                            rgb_frame = self.in_queue.get_nowait()
                            self.in_queue.task_done()
                            frame_count += 1
                        except queue.Empty:
                            break

                    out_frame = self.process_single_frame(frame_count, rgb_frame)
                    if not self.out_queue.full():
                        self.out_queue.put(out_frame)
                    self.in_queue.task_done()
                except queue.Empty:
                    continue

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def stop_async_worker(self) -> None:
        self.is_running = False
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=1.0)
            self._worker_thread = None
