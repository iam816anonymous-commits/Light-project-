# Model Comparison Matrix

| Model | Reported Paper FPS | Local CPU Baseline FPS | Target Hardware | Input Requirements | Strengths | Weaknesses | Integration & Metric Label |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LiveLight** | 15–25 FPS (PAPER-REPORTED) | 12.4 FPS (LOCAL-BENCHMARK CPU) | NVIDIA RTX 3080+ | RGB + Point Light Coordinates | High realism, Multi-Plane Irradiance | High latency on 720p/1080p | EXPERIMENTAL (HYBRID BASELINE) |
| **PortraitRelighting** | ~33 FPS (PAPER-REPORTED) | 18.1 FPS (LOCAL-BENCHMARK CPU) | NVIDIA RTX 3070 | RGB + Head Pose + 3D Light | 3D-aware face shading, consistent skin | Requires head tracking alignment | EXPERIMENTAL (3D ALBEDO HYBRID) |
| **FastRelight (Hybrid)** | N/A | 25.2 FPS (LOCAL-BENCHMARK CPU) | RTX 3060+ / CPU Fallback | RGB + Depth + Surface Normals | Low latency (<50ms), zero flickering | Requires physics calibration | **REAL IMPLEMENTATION (ACTIVE)** |
