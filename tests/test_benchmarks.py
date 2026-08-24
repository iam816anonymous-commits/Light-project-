"""
Unit tests for benchmark suite and quality evaluation engine.
"""

import os
import json
import pytest
from lighting_engine.benchmarks.benchmark_suite import BenchmarkSuite, get_system_diagnostics
from lighting_engine.benchmarks.quality_tests import QualityTestSuite, QUALITY_TEST_SCENARIOS, LIGHT_DIRECTIONS


def test_system_diagnostics():
    sys_info = get_system_diagnostics()
    assert "os" in sys_info
    assert "pytorch_version" in sys_info
    assert "cuda_available" in sys_info
    assert "gpu_name" in sys_info


def test_benchmark_suite_execution(tmp_path):
    output_dir = str(tmp_path / "benchmarks")
    suite = BenchmarkSuite(output_dir=output_dir)

    report = suite.run_benchmark(
        backends=["FastRelighter"],
        warmup_frames=2,
        steady_frames=3,
        resolution=(360, 640)
    )

    assert "system_info" in report
    assert "benchmarks" in report
    assert len(report["benchmarks"]) == 1
    res = report["benchmarks"][0]
    assert res["backend"] == "FastRelighter"
    assert res["warmup_frames"] == 2
    assert res["steady_frames"] == 3
    assert "p50_latency_ms" in res
    assert "p95_latency_ms" in res
    assert "p99_latency_ms" in res
    assert "light_update_response_ms" in res

    # Verify JSON and CSV files created
    assert os.path.exists(os.path.join(output_dir, "benchmark_summary.json"))
    assert os.path.exists(os.path.join(output_dir, "benchmark_summary.csv"))


def test_quality_test_suite_execution():
    quality_suite = QualityTestSuite()
    results = quality_suite.run_quality_eval(backend_name="FastRelighter")

    assert results["backend"] == "FastRelighter"
    assert results["total_scenarios_tested"] == 14
    assert len(results["results"]) == 14

    scenario1 = QUALITY_TEST_SCENARIOS[0]
    assert scenario1 in results["results"]
    for dir_name in LIGHT_DIRECTIONS.keys():
        assert dir_name in results["results"][scenario1]
        dir_res = results["results"][scenario1][dir_name]
        assert "mean_residual_change" in dir_res
        assert "directional_response_pass" in dir_res


def test_gpu_availability_graceful_skip():
    import torch
    sys_info = get_system_diagnostics()
    if not torch.cuda.is_available():
        assert sys_info["cuda_available"] is False
        assert "CPU" in sys_info["gpu_name"] or "No CUDA GPU" in sys_info["gpu_name"]
    else:
        assert sys_info["cuda_available"] is True


def test_interactive_light_response_metric(tmp_path):
    output_dir = str(tmp_path / "light_response_test")
    suite = BenchmarkSuite(output_dir=output_dir)
    report = suite.run_benchmark(
        backends=["FastRelighter"],
        warmup_frames=1,
        steady_frames=2,
        resolution=(240, 320)
    )
    bench = report["benchmarks"][0]
    assert "light_update_response_ms" in bench
    assert isinstance(bench["light_update_response_ms"], float)
    assert bench["light_update_response_ms"] > 0.0
