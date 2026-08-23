# Performance Optimization Strategy

To achieve the primary target of **>=30 FPS** and **<50 ms end-to-end latency** at 720p resolution, the engine implements the following optimization hierarchy:

1. **GPU-Resident Buffer Memory Pipeline**:
   - Camera -> In-Memory Ring Buffer -> GPU Tensor -> Composite -> Display.
   - Zero disk I/O, no unnecessary PNG/JPEG encoding.

2. **Frame Scheduling & Perception Caching**:
   - **Every Frame**: Tracking, virtual light position update, shading, temporal stabilization.
   - **Periodic (N=5)**: Heavy depth estimation and foreground segmentation refresh.
   - **On Change**: MPLI light volume recomputation.

3. **ROI Processing**:
   - AI relighting operates strictly on downsampled subject ROI crop (512x512).
   - High-resolution details (eyes, eyelashes, skin pores, hair) are preserved by applying lighting residual ratio back onto full 720p original frame.

4. **FP16 & TensorRT Execution Path**:
   - Model weights distilled into compact FP16 student network.
