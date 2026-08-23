"""
Unit tests for benchmark suite and quality evaluation engine.
"""

import os
import json
import pytest
from lighting_engine.benchmarks.benchmark_suite import BenchmarkSuite
from lighting_engine.benchmarks.quality_tests import QualityTestSuite, QUALITY_TEST_SCENARIOS, LIGHT_DIRECTIONS


def test_benchmark_suite_execution(tmp_path):
    output_dir = str(tmp_path / "benchmarks")
    suite = BenchmarkSuite(output_dir=output_dir)

    report = suite.run_benchmark(
        backends=["FastRelighter"],
        num_frames=3,
        resolution=(360, 640)
    )

    assert "benchmarks" in report
    assert len(report["benchmarks"]) == 1
    res = report["benchmarks"][0]
    assert res["backend"] == "FastRelighter"
    assert res["num_frames"] == 3
    assert res["fps"] > 0.0

    # Verify JSON and CSV files created
    assert os.path.exists(os.path.join(output_dir, "benchmark_summary.json"))
    assert os.path.exists(os.path.join(output_dir, "benchmark_summary.csv"))


def test_quality_test_suite_execution():
    quality_suite = QualityTestSuite()
    results = quality_suite.run_quality_eval(backend_name="FastRelighter")

    assert results["backend"] == "FastRelighter"
    assert results["total_scenarios_tested"] == 14
    assert len(results["results"]) == 14

    # Check first scenario results
    scenario1 = QUALITY_TEST_SCENARIOS[0]
    assert scenario1 in results["results"]
    for dir_name in LIGHT_DIRECTIONS.keys():
        assert dir_name in results["results"][scenario1]
        dir_res = results["results"][scenario1][dir_name]
        assert "mean_residual_change" in dir_res
        assert "directional_response_pass" in dir_res
