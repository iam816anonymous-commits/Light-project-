"""
GPU Benchmark CLI command (`python -m benchmarks.gpu_benchmark`).
Runs steady-state P50/P95/P99 latency, FPS, and VRAM profiling across backends.
"""

import json
from lighting_engine.benchmarks.benchmark_suite import BenchmarkSuite


def main() -> None:
    print("=" * 60)
    print("AI VIRTUAL LIGHTING ENGINE - GPU / PIPELINE BENCHMARK")
    print("=" * 60)

    suite = BenchmarkSuite()
    report = suite.run_benchmark(
        backends=["FastRelighter", "LiveLight", "PortraitRelighting"],
        warmup_frames=10,
        steady_frames=30,
        resolution=(720, 1280),
        benchmark_mode="Mode A: Synthetic Replay"
    )

    print(json.dumps(report, indent=2))
    print("=" * 60)
    print(f"Benchmark summary exported to '{suite.output_dir}/benchmark_summary.json' and 'benchmark_summary.csv'")


if __name__ == "__main__":
    main()
