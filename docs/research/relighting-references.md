# Relighting References & Architecture Analysis

This document analyzes key research references for real-time virtual portrait relighting.

## 1. LiveLight: Geometry-Guided Live Video Relighting
- **GitHub**: https://github.com/mayuelala/LiveLight
- **Project Page**: https://living-lighting.github.io/
- **Paper**: https://arxiv.org/abs/2608.01771
- **Architecture**:
  - Multi-Plane Light Irradiance (MPLI) volume generation
  - Rolling-window temporal streaming inference
  - Explicit 3D point-light controls: `light_u`, `light_v`, `light_z_rel`, `light_intensity`, `light_r`, `light_g`, `light_b`
- **Suitability**: Conceptual baseline for streaming irradiance control.
- **Integration Status**: EXPERIMENTAL / NOT IMPLEMENTED (PyTorch CUDA GPU weights unavailable in CPU sandbox).

## 2. Real-Time 3D-Aware Portrait Video Relighting
- **GitHub**: https://github.com/GhostCai/PortraitRelighting
- **Paper**: https://openaccess.thecvf.com/content/CVPR2024/html/Cai_Real-time_3D-aware_Portrait_Video_Relighting_CVPR_2024_paper.html
- **Architecture**:
  - 3D-aware facial geometry priors and albedo/reflectance decomposition
  - Temporal consistency via recurrent frame features
  - Reported performance: ~33 FPS on consumer hardware
- **Integration Status**: EXPERIMENTAL / NOT IMPLEMENTED (CUDA hardware dependencies required).

## 3. NVIDIA Maxine VFX Video Relighting
- **Documentation**: https://docs.nvidia.com/maxine/vfx/1.0.0/Filters/VideoRelighting.html
- **Architecture**:
  - Foreground matte decomposition + HDR environment map lighting
  - Low-latency GPU video processing pipeline
- **Suitability**: Reference architecture for GPU buffer memory pipelines and fallback strategy.

## 4. NVIDIA FusionRelight
- **Research**: https://research.nvidia.com/publication/2026-08_fusionrelight-relighting-portraits-real-time-hybrid-domain-knowledge-fusion
- **Architecture**:
  - Knowledge fusion from high-quality teacher model to compact student model
  - Combines physics priors, reflectance priors, and realism priors
  - Real-time performance via model distillation
- **Suitability**: Target design pattern for `FastRelightBackend`.
