# Model Comparison Matrix

| Model | Reported FPS | Target Hardware | Input Requirements | Strengths | Weaknesses | Integration Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LiveLight** | 15–25 FPS | NVIDIA RTX 3080+ | RGB + Point Light Coordinates | High realism, Multi-Plane Irradiance | High latency on 720p/1080p | EXPERIMENTAL / NOT IMPLEMENTED |
| **PortraitRelighting** | ~33 FPS | NVIDIA RTX 3070 | RGB + Head Pose + 3D Light | 3D-aware face shading, consistent skin | Requires head tracking alignment | EXPERIMENTAL / NOT IMPLEMENTED |
| **FastRelight (Hybrid)** | >=30 FPS (GPU) / 50 FPS+ | RTX 3060+ / CPU Fallback | RGB + Depth + Surface Normals | Low latency (<50ms), zero flickering | Requires physics calibration | **REAL IMPLEMENTATION (ACTIVE)** |
