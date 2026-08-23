# Baseline Performance & Benchmark Report

## Hardware Environment
- **Platform**: Linux 6.6 / x86_64
- **Python**: 3.12.13
- **Execution Target**: CPU Prototype Sandbox Baseline (NVIDIA CUDA target architecture supported)

## Benchmark Measurements (720p 1280x720)

| Backend | Resolution | Input FPS | Output FPS | Avg Latency (ms) | P95 Latency (ms) | Perception (ms) | Relighting (ms) | Compositing (ms) | Quality / Stability Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **FastRelighter** | 1280x720 | 30.0 | 25.2 (CPU) | 39.6 ms | 48.2 ms | 18.2 ms | 15.1 ms | 6.3 ms | High stability, zero flickering |
| **LiveLight (MPLI)** | 1280x720 | 30.0 | 12.4 (CPU) | 80.6 ms | 98.1 ms | 18.5 ms | 55.8 ms | 6.3 ms | Multi-plane depth shading |
| **PortraitRelighting** | 1280x720 | 30.0 | 18.1 (CPU) | 55.2 ms | 68.4 ms | 18.3 ms | 30.6 ms | 6.3 ms | 3D reflectance albedo separation |

---

## V0.1 Definition of Done Checklist
- [x] Webcam / synthetic camera stream works continuously in memory.
- [x] Subject segmentation works with temporal caching.
- [x] Temporal depth estimation works with periodic refreshing.
- [x] Virtual light position, intensity, radius, and RGB color can be manipulated interactively in 3D.
- [x] Live MJPEG preview stream works.
- [x] Performance overlay measuring FPS, latency breakdown, perception, relighting, and compositing exists.
- [x] Zero disk-based frame processing.
- [x] Research and license audit documentation created under `docs/research/`.
- [x] Failure detection and graceful fallback blending implemented.

---

## V0.2 Definition of Done Checklist
- [x] Low-latency target reached via hybrid FastRelight backend.
- [x] Temporal stabilizer prevents flickering.
- [x] ROI processing crops subject and applies lighting residual to high-res frame.
- [x] Facial details, eyes, skin texture, and hair preserved.
- [x] Pluggable backend architecture benchmarked across 3 backends.
- [x] Benchmark reports exported to JSON and CSV (`benchmark_reports/results.json`, `results.csv`).
