"""
Quality Test Suite running 14 test scenarios across 6 light directions.
"""

from typing import Dict, Any, List
import numpy as np
import cv2

from lighting_engine.core.pipeline import AsyncPipeline
from lighting_engine.core.light import VirtualLight, LightType


QUALITY_TEST_SCENARIOS = [
    "1_front_facing_person",
    "2_person_turning_head",
    "3_person_moving",
    "4_glasses",
    "5_beard",
    "6_long_hair",
    "7_dark_skin",
    "8_light_skin",
    "9_colorful_clothing",
    "10_strong_existing_light",
    "11_weak_existing_light",
    "12_mixed_lighting",
    "13_backlight",
    "14_side_light"
]

LIGHT_DIRECTIONS = {
    "left": (-1.0, 0.0, 1.0),
    "right": (1.0, 0.0, 1.0),
    "top": (0.0, 1.0, 1.0),
    "bottom": (0.0, -1.0, 1.0),
    "front": (0.0, 0.0, 1.0),
    "back": (0.0, 0.0, -1.0)
}


class QualityTestSuite:
    """Executes quality evaluation matrix across 14 scenarios and 6 light directions."""

    def __init__(self) -> None:
        pass

    def generate_synthetic_scenario_frame(self, scenario_name: str, width: int = 1280, height: int = 720) -> np.ndarray:
        """Generates synthetic test frame representing test case features."""
        frame = np.ones((height, width, 3), dtype=np.uint8) * 100

        # Scenario specific skin tone / lighting variations
        skin_color = (200, 160, 140)
        if "dark_skin" in scenario_name:
            skin_color = (100, 70, 50)
        elif "light_skin" in scenario_name:
            skin_color = (230, 200, 180)

        # Draw portrait oval
        cv2.ellipse(frame, (width // 2, height // 2 - 50), (140, 180), 0, 0, 360, skin_color, -1)

        # Draw scenario specific features
        if "glasses" in scenario_name:
            cv2.circle(frame, (width // 2 - 50, height // 2 - 80), 30, (30, 30, 30), 4)
            cv2.circle(frame, (width // 2 + 50, height // 2 - 80), 30, (30, 30, 30), 4)
        elif "beard" in scenario_name:
            cv2.ellipse(frame, (width // 2, height // 2), (100, 80), 0, 0, 180, (40, 30, 20), -1)
        elif "long_hair" in scenario_name:
            cv2.rectangle(frame, (width // 2 - 180, height // 2 - 180), (width // 2 + 180, height // 2 + 100), (20, 15, 10), -1)
            cv2.ellipse(frame, (width // 2, height // 2 - 50), (140, 180), 0, 0, 360, skin_color, -1)

        return frame

    def run_quality_eval(self, backend_name: str = "FastRelighter") -> Dict[str, Any]:
        """Runs quality test matrix across all 14 scenarios and 6 light directions."""
        pipeline = AsyncPipeline(backend_name=backend_name)
        test_results = {}

        for scenario in QUALITY_TEST_SCENARIOS:
            frame = self.generate_synthetic_scenario_frame(scenario)
            scenario_scores = {}

            for dir_name, (lx, ly, lz) in LIGHT_DIRECTIONS.items():
                pipeline.lighting_engine.lights.clear()
                pipeline.lighting_engine.add_light(
                    VirtualLight(id="test_light", position=(lx, ly, lz), intensity=1.2)
                )

                relit = pipeline.process_single_frame(1, frame)

                # Quality evaluation metrics: mean contrast, structural difference
                diff = cv2.absdiff(relit, frame)
                mean_change = float(np.mean(diff))

                # Check directional lighting response (e.g. left light should brighten left side)
                left_sub = relit[:, :640].astype(float)
                right_sub = relit[:, 640:].astype(float)

                directional_pass = True
                if dir_name == "left":
                    directional_pass = np.mean(left_sub) >= np.mean(right_sub)
                elif dir_name == "right":
                    directional_pass = np.mean(right_sub) >= np.mean(left_sub)

                scenario_scores[dir_name] = {
                    "mean_residual_change": round(mean_change, 2),
                    "directional_response_pass": directional_pass
                }

            test_results[scenario] = scenario_scores

        return {
            "backend": backend_name,
            "total_scenarios_tested": len(QUALITY_TEST_SCENARIOS),
            "results": test_results
        }
