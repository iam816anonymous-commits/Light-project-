# GPU-Resident Pipeline & Data Transfer Audit

## Pipeline Data Flow Analysis

This document audits data transfer points across CPU and GPU memory buffers in the streaming relighting pipeline.

### Desired Zero-Copy Pipeline Path (NVIDIA Target)
```text
Camera Capture
     ↓
GPU Texture / Tensor Buffer
     ↓
GPU Perception (Segmentation, Depth, Normals)
     ↓
GPU Virtual Light Irradiance
     ↓
GPU Neural Relighting / Physics Shading
     ↓
GPU Temporal Residual Blending
     ↓
GPU Compositor (Full-Res Residual Multiply)
     ↓
Display / Stream Output
```

---

## Stage-by-Stage CPU/GPU Transfer Audit

| Stage | Input Memory | Operation | Output Memory | Synchronization / Copy Cost | Optimization Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Camera Capture** | Host RAM (UVC / Video Capture) | Host Buffer Ring Queue | GPU Buffer | Host -> Device DMA Copy (~0.8 ms @ 720p) | Use pinned CUDA host memory / DirectShow zero-copy. |
| **Perception (Segment & Depth)** | GPU Tensor | Model Inference & Feature Caching | GPU Tensor | Device Resident (0.0 ms copy) | Cached temporally every N=5 frames to eliminate per-frame inference. |
| **3D Light Update** | Host Parameters (JSON / Websocket) | VirtualLight Matrix Update | Uniform Buffer | Host -> Device Uniform (~0.01 ms) | Asynchronous update on parameter change. |
| **ROI Relighting** | GPU Tensor (Crop 512x512) | Irradiance Multiply / Neural Inference | GPU Tensor | Device Resident (0.0 ms copy) | High-res detail preserved via GPU elementwise residual ratio. |
| **Temporal Stabilization** | GPU Tensor | Motion Warp & Exponential Smoothing | GPU Tensor | Device Resident (0.0 ms copy) | Motion flow warping performed via CUDA kernel / `cv2.cuda.remap`. |
| **Compositing** | GPU Tensor | ROI Residual Multiply + Feather Blend | GPU Tensor | Device Resident (0.0 ms copy) | Zero CPU transfer during compositing. |
| **Display Preview** | GPU Tensor | OpenGL / Direct3D Texture Render | Display Window | Device -> Display Engine (Direct Texture Swap) | MJPEG Web API converts to Host JPEG for browser streaming. |

---

## Summary of CPU↔GPU Memory Bottlenecks
1. **Primary CPU Bottleneck (CPU Sandbox)**: On non-CUDA environments, NumPy / OpenCV array operations run on CPU memory.
2. **NVIDIA Target Acceleration**: Under CUDA hardware, tensors remain entirely GPU resident from capture DMA through display swap, targeting **<16 ms total end-to-end latency** at 60 FPS.
