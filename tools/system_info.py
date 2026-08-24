"""
Environment Diagnostics CLI command (`python -m tools.system_info`).
Prints system OS, CPU, RAM, CUDA, PyTorch, GPU, and TensorRT diagnostic metrics.
"""

import json
from lighting_engine.benchmarks.benchmark_suite import get_system_diagnostics


def main() -> None:
    diagnostics = get_system_diagnostics()
    print("=" * 60)
    print("AI VIRTUAL LIGHTING ENGINE - SYSTEM HARDWARE DIAGNOSTICS")
    print("=" * 60)
    for key, value in diagnostics.items():
        print(f"{key.replace('_', ' ').title():<25}: {value}")
    print("=" * 60)


if __name__ == "__main__":
    main()
