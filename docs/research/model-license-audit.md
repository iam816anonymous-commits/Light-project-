# Model & Research License Audit

| Model / Repository | Paper URL | Code License | Pretrained Weight License | Commercial Use Allowed | Compliance / Integration Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **LiveLight** | https://arxiv.org/abs/2608.01771 | MIT | Non-Commercial / Research Only | No | Referenced conceptually; custom hybrid engine used for production. |
| **PortraitRelighting** | https://openaccess.thecvf.com/content/CVPR2024/html/Cai_Real-time_3D-aware_Portrait_Video_Relighting_CVPR_2024_paper.html | Apache 2.0 | CC-BY-NC 4.0 | No | Evaluated as performance benchmark reference. |
| **NVIDIA Maxine** | https://docs.nvidia.com/maxine/vfx/index.html | NVIDIA SDK License | Proprietary | Yes (with NVIDIA hardware & SDK terms) | Optional runtime backend for NVIDIA GPUs. |
| **Video Depth Anything** | https://arxiv.org/abs/2501.12375 | Apache 2.0 | CC-BY-NC 4.0 | No | Evaluated for temporal depth feature caching. |
| **FlashDepth** | https://openaccess.thecvf.com/content/ICCV2025/papers/Chou_FlashDepth_Real-time_Streaming_Video_Depth_Estimation_at_2K_Resolution_ICCV_2025_paper.pdf | MIT | MIT | Yes | Suitable for open-source integration. |

## License Compliance Findings
1. Research model weights (LiveLight, PortraitRelighting, Video Depth Anything) carry non-commercial research clauses.
2. Production real-time system relies on clean-room hybrid physics + compact distilled student model architecture (`FastRelightBackend`) to remain royalty-free and license-compliant.
