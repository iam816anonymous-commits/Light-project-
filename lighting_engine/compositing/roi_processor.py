"""
ROI Processor: Crops subject region, runs relighting at target ROI resolution (512-768),
and composites lighting residual onto original high-res frame preserving facial details, eyes, hair, and texture.
"""

from typing import Tuple, Optional, Callable
import numpy as np
import cv2


class ROIProcessor:
    """
    Region Of Interest (ROI) Processor preserving original high-resolution details.
    """

    def __init__(self, target_roi_size: int = 512) -> None:
        self.target_roi_size = target_roi_size

    def process_roi(
        self,
        full_res_frame: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]],
        relight_fn: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """
        Crops subject ROI, runs relighting at target resolution, computes lighting residual,
        and seamlessly blends residual back into full-res camera frame.
        """
        if full_res_frame is None:
            return np.zeros((720, 1280, 3), dtype=np.uint8)

        h, w = full_res_frame.shape[:2]

        if bbox is None:
            bbox = (0, 0, h, w)

        ymin, xmin, ymax, xmax = bbox
        crop_h, crop_w = ymax - ymin, xmax - xmin

        if crop_h <= 10 or crop_w <= 10:
            return full_res_frame

        # Extract full-res crop
        roi_crop = full_res_frame[ymin:ymax, xmin:xmax]

        # Downscale crop to target processing resolution (e.g. 512x512)
        roi_scaled = cv2.resize(roi_crop, (self.target_roi_size, self.target_roi_size), interpolation=cv2.INTER_LINEAR)

        # Run relighting on downscaled ROI
        roi_relit_scaled = relight_fn(roi_scaled)

        # Compute lighting residual ratio: relit / original
        orig_float = np.maximum(1.0, roi_scaled.astype(np.float32))
        relit_float = roi_relit_scaled.astype(np.float32)
        lighting_residual_scaled = relit_float / orig_float

        # Upscale lighting residual back to full-res crop dimensions
        lighting_residual_full = cv2.resize(
            lighting_residual_scaled,
            (crop_w, crop_h),
            interpolation=cv2.INTER_CUBIC
        )

        # Create smooth feathered transition mask at crop borders
        feather_mask = np.ones((crop_h, crop_w), dtype=np.float32)
        pad = int(min(crop_h, crop_w) * 0.05)
        if pad > 0:
            feather_mask[:pad, :] *= np.linspace(0.0, 1.0, pad)[:, None]
            feather_mask[-pad:, :] *= np.linspace(1.0, 0.0, pad)[:, None]
            feather_mask[:, :pad] *= np.linspace(0.0, 1.0, pad)[None, :]
            feather_mask[:, -pad:] *= np.linspace(1.0, 0.0, pad)[None, :]
        feather_mask = feather_mask[..., None]

        # Apply lighting residual to high-resolution original image
        full_res_roi_float = roi_crop.astype(np.float32)
        relit_high_res = np.clip(full_res_roi_float * lighting_residual_full, 0.0, 255.0)

        # Blend feathered ROI back into output frame
        blended_roi = (relit_high_res * feather_mask) + (full_res_roi_float * (1.0 - feather_mask))

        output_frame = full_res_frame.copy()
        output_frame[ymin:ymax, xmin:xmax] = np.clip(blended_roi, 0.0, 255.0).astype(np.uint8)

        return output_frame
