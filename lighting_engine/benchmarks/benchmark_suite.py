"""
Benchmark Suite Engine for latency, throughput, and hardware profiling across backends.
"""

import time
import json
import csv
import os
from typing import Dict, Any, List
import numpy as np

from lighting_engine.core.pipeline import AsyncPipeline


class BenchmarkSuite:
    """Profiles backends and generates CSV/JSON reports."""

    def __init__(self, output_dir: str = "benchmark_reports") -> None:
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def run_benchmark(
        self,
        backends: List[str] = ["FastRelighter", "LiveLight", "PortraitRelighting"],
        num_frames: int = 30,
        resolution: tuple[int, int] = (720, 1280)
    ) -> Dict[str, Any]:
        """
        Executes benchmark across specified backends and frame counts.
        """
        results = []
        h, w = resolution
        dummy_frame = np.ones((h, w, 3), dtype=np.uint8) * 128

        for backend_name in backends:
            pipeline = AsyncPipeline(backend_name=backend_name)

            # Warmup runs
            for f in range(3):
                pipeline.process_single_frame(f, dummy_frame)

            latencies = []
            perception_times = []
            relighting_times = []
            compositing_times = []

            for f in range(num_frames):
                t0 = time.perf_counter()
                pipeline.process_single_frame(f + 3, dummy_frame)
                elapsed = (time.perf_counter() - t0) * 1000.0

                latencies.append(elapsed)
                perception_times.append(pipeline.pipeline_metrics["perception_ms"])
                relighting_times.append(pipeline.pipeline_metrics["relighting_ms"])
                compositing_times.append(pipeline.pipeline_metrics["compositing_ms"])

            avg_total = float(np.mean(latencies))
            p95_total = float(np.percentile(latencies, 95))
            fps = float(1000.0 / avg_total) if avg_total > 0 else 0.0

            backend_result = {
                "backend": backend_name,
                "resolution": f"{w}x{h}",
                "num_frames": num_frames,
                "fps": round(fps, 2),
                "avg_latency_ms": round(avg_total, 2),
                "p95_latency_ms": round(p95_total, 2),
                "perception_ms": round(float(np.mean(perception_times)), 2),
                "relighting_ms": round(float(np.mean(relighting_times)), 2),
                "compositing_ms": round(float(np.mean(compositing_times)), 2)
            }
            results.append(backend_result)

        report = {
            "timestamp": time.time(),
            "benchmarks": results
        }

        # Export JSON and CSV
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
