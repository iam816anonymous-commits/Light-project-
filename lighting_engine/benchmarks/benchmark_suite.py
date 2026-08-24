"""
Benchmark Suite Engine for latency, throughput, hardware diagnostics, and P50/P95/P99 profiling across backends.
"""

import time
import json
import csv
import os
import platform
import sys
from typing import Dict, Any, List, Tuple, Optional
import numpy as np

from lighting_engine.core.pipeline import AsyncPipeline
from lighting_engine.core.light import VirtualLight


def get_system_diagnostics() -> Dict[str, Any]:
    """Retrieves OS, CPU, RAM, CUDA, GPU, PyTorch, and hardware acceleration diagnostic metadata."""
    cuda_available = False
    gpu_name = "CPU Sandbox Baseline (No CUDA GPU detected)"
    vram_mb = 0.0
    cuda_version = "N/A"
    pytorch_version = "N/A"
    fp16_supported = False
    tensorrt_available = False

    try:
        import torch
        pytorch_version = torch.__version__
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
            vram_bytes = torch.cuda.get_device_properties(0).total_memory
            vram_mb = round(vram_bytes / (1024 * 1024), 2)
            cuda_version = torch.version.cuda
            fp16_supported = torch.cuda.is_bf16_supported() or torch.cuda.get_device_capability()[0] >= 7
    except Exception:
        pass

    try:
        import tensorrt
        tensorrt_available = True
    except Exception:
        pass

    return {
        "os": f"{platform.system()} {platform.release()}",
        "python": sys.version.split()[0],
        "processor": platform.processor() or "x86_64",
        "pytorch_version": pytorch_version,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "vram_mb": vram_mb,
        "cuda_version": cuda_version,
        "fp16_supported": fp16_supported,
        "tensorrt_available": tensorrt_available
    }


class BenchmarkSuite:
    """Profiles backends with configurable warmup, steady-state P50/P95/P99 latency, and hardware diagnostics."""

    def __init__(self, output_dir: str = "benchmark_reports") -> None:
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def run_benchmark(
        self,
        backends: List[str] = ["FastRelighter", "LiveLight", "PortraitRelighting"],
        warmup_frames: int = 10,
        steady_frames: int = 30,
        resolution: Tuple[int, int] = (720, 1280),
        benchmark_mode: str = "Mode A: Synthetic Replay"
    ) -> Dict[str, Any]:
        """
        Executes benchmark across specified backends with warmup and steady-state sampling.
        """
        system_info = get_system_diagnostics()
        results = []
        h, w = resolution
        dummy_frame = np.ones((h, w, 3), dtype=np.uint8) * 128

        for backend_name in backends:
            pipeline = AsyncPipeline(backend_name=backend_name)

            # 1. Perform Warmup Runs (not included in steady-state latency)
            t_warmup_start = time.perf_counter()
            for f in range(warmup_frames):
                pipeline.process_single_frame(f, dummy_frame)
            warmup_ms = (time.perf_counter() - t_warmup_start) * 1000.0

            # 2. Steady-State Frame Sampling
            latencies = []
            perception_times = []
            relighting_times = []
            compositing_times = []

            for f in range(steady_frames):
                t0 = time.perf_counter()
                pipeline.process_single_frame(f + warmup_frames, dummy_frame)
                elapsed = (time.perf_counter() - t0) * 1000.0

                latencies.append(elapsed)
                perception_times.append(pipeline.pipeline_metrics["perception_ms"])
                relighting_times.append(pipeline.pipeline_metrics["relighting_ms"])
                compositing_times.append(pipeline.pipeline_metrics["compositing_ms"])

            # 3. Interactive Light Update Latency Measurement
            t_light_start = time.perf_counter()
            key_light = pipeline.lighting_engine.get_light("key_light")
            if key_light:
                key_light.set_position(0.8, -0.4, 1.2)
            pipeline.process_single_frame(warmup_frames + steady_frames + 1, dummy_frame)
            light_update_response_ms = (time.perf_counter() - t_light_start) * 1000.0

            avg_total = float(np.mean(latencies))
            p50_total = float(np.percentile(latencies, 50))
            p95_total = float(np.percentile(latencies, 95))
            p99_total = float(np.percentile(latencies, 99))
            fps = float(1000.0 / avg_total) if avg_total > 0 else 0.0

            precision_label = "FP16" if system_info.get("fp16_supported", False) else "FP32"
            vram_usage_mb = system_info.get("vram_mb", 0.0)

            backend_result = {
                "backend": backend_name,
                "benchmark_mode": benchmark_mode,
                "resolution": f"{w}x{h}",
                "precision": precision_label,
                "warmup_frames": warmup_frames,
                "steady_frames": steady_frames,
                "warmup_total_ms": round(warmup_ms, 2),
                "fps": round(fps, 2),
                "avg_latency_ms": round(avg_total, 2),
                "p50_latency_ms": round(p50_total, 2),
                "p95_latency_ms": round(p95_total, 2),
                "p99_latency_ms": round(p99_total, 2),
                "perception_ms": round(float(np.mean(perception_times)), 2),
                "relighting_ms": round(float(np.mean(relighting_times)), 2),
                "compositing_ms": round(float(np.mean(compositing_times)), 2),
                "vram_usage_mb": vram_usage_mb,
                "light_update_response_ms": round(light_update_response_ms, 2)
            }
            results.append(backend_result)

        report = {
            "timestamp": time.time(),
            "system_info": system_info,
            "benchmarks": results
        }

        self._export_reports(report)
        return report

    def _export_reports(self, report: Dict[str, Any]) -> None:
        json_path = os.path.join(self.output_dir, "benchmark_summary.json")
        csv_path = os.path.join(self.output_dir, "benchmark_summary.csv")

        with open(json_path, "w") as f:
            json.dump(report, f, indent=2)

        if report["benchmarks"]:
            keys = report["benchmarks"][0].keys()
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows(report["benchmarks"])
