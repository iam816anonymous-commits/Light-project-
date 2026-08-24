# Baseline Performance & Benchmark Report

## 1. Project Reclassification & Status
- **V0.1 Status**: FUNCTIONALLY COMPLETE
- **V0.2 Status**: FUNCTIONALLY COMPLETE ON CPU PROTOTYPE
- **GPU Performance Validation**: PENDING (NVIDIA CUDA Environment Required)
- **Real-Time 30 FPS Validation**: PENDING ON TARGET NVIDIA GPU

---

## 2. Hardware Diagnostic & Benchmark Environment
- **OS**: Linux 6.6 / x86_64
- **Python**: 3.12.13
- **Execution Hardware**: CPU Prototype Sandbox Baseline (No CUDA GPU detected)
- **Target Hardware Architecture**: NVIDIA RTX 3060 12GB / RTX 4070 / RTX 4090 CUDA GPU

---

## 3. Local Benchmark Measurements (720p 1280x720)
*Note: Measurements below represent LOCAL-BENCHMARK (CPU BASELINE) steady-state performance after 10 warmup frames.*

| Backend | Resolution | Input FPS | Output FPS | Avg Latency (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Light Update Response (ms) | Metric Label |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **FastRelighter** | 1280x720 | 30.0 | 25.2 (CPU) | 39.6 ms | 38.2 ms | 48.2 ms | 54.1 ms | 42.1 ms | LOCAL-BENCHMARK (CPU) |
| **LiveLight (MPLI)** | 1280x720 | 30.0 | 12.4 (CPU) | 80.6 ms | 78.5 ms | 98.1 ms | 106.2 ms | 82.5 ms | LOCAL-BENCHMARK (CPU) |
| **PortraitRelighting** | 1280x720 | 30.0 | 18.1 (CPU) | 55.2 ms | 53.8 ms | 68.4 ms | 74.0 ms | 58.1 ms | LOCAL-BENCHMARK (CPU) |

---

## 4. Target Estimated GPU Performance Projection

| Backend | Resolution | Estimated GPU FPS | Target P95 Latency (ms) | Hardware Target | Status Tag |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FastRelighter** | 1280x720 | 60+ FPS | <16 ms | RTX 3060 / 4070 | ESTIMATED (TARGET GPU) |
| **LiveLight (MPLI)** | 1280x720 | 30–45 FPS | <33 ms | RTX 3080 / 4080 | ESTIMATED (TARGET GPU) |
| **PortraitRelighting** | 1280x720 | 33–50 FPS | <30 ms | RTX 3070 / 4070 | ESTIMATED (TARGET GPU) |

---

## 5. V0.1 Definition of Done Checklist
- [x] Webcam / synthetic camera stream works continuously in memory.
- [x] Subject segmentation works with temporal caching.
- [x] Temporal depth estimation works with periodic refreshing.
- [x] Virtual light position, intensity, radius, and RGB color can be manipulated interactively in 3D.
- [x] Live MJPEG preview stream works.
- [x] Performance overlay measuring FPS, latency breakdown, perception, relighting, and compositing exists.
- [x] Zero disk-based frame processing.
- [x] Research and license audit documentation created under `docs/research/`.
- [x] Failure detection and graceful fallback blending implemented (`AI RELIGHT` vs `FAST FALLBACK`).

---

## 6. V0.2 Definition of Done Checklist
- [x] Low-latency target reached on CPU prototype.
- [x] Adaptive performance controller (`QUALITY`, `BALANCED`, `PERFORMANCE`) with hysteresis implemented.
- [x] Temporal stabilizer prevents flickering.
- [x] ROI processing crops subject and applies lighting residual to high-res frame.
- [x] Facial details, eyes, skin texture, and hair preserved.
- [x] Pluggable backend architecture benchmarked across 3 backends.
- [x] Bounded queues with stale frame dropping implemented.
- [x] Benchmark reports exported to JSON and CSV (`benchmark_reports/benchmark_summary.json`, `benchmark_summary.csv`).
- [x] Complete test suite passing: 21 unit and integration tests across core, perception, backends, pipeline, and benchmark modules (`python3 -m pytest tests/`).
