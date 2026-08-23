# Temporal Video Depth Estimation Comparison

| Model | Resolution | Latency per Frame | Temporal State | Accuracy | Suitability for Real-Time |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Video Depth Anything** | 512x512 | 45ms | Optical Flow Recurrent | High | Requires frame caching (N=5) |
| **Online Video Depth Anything** | 512x512 | 28ms | Causal Memory | High | Good for live streaming |
| **FlashDepth** | 2K | 12ms | Streaming Patch Caching | Very High | Excellent for 720p/1080p |
| **Temporal Geometry Prior** | 512x512 | <2ms | Ellipsoid Face/Torso Prior | Medium (Robust) | **ACTIVE FALLBACK BASELINE** |
