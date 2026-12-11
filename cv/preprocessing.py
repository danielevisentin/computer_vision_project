"""
CV step 1 - Pre-processing.

Colour space conversion (BGR -> CIE L*a*b*), reduction of the image and bilateral
filtering: the representations of the image used by the other steps.
"""

import cv2
import numpy as np

from lib.config import (BILATERAL_D, BILATERAL_SIGMA_COLOR, BILATERAL_SIGMA_SPACE, CHROMA_GAIN,
                        PROC_MAX_SIDE, REF_RESOLUTION, DetectionError)


# Prepares filtered brightness, chroma, and Lab representations for the CV pipeline.
def preprocess_image(image):
    """
    Prepares the representations of the image used by the pipeline:
      - 'filtered': L channel (CIE Lab) reduced to PROC_MAX_SIDE and smoothed with a
        bilateral filter -> used to locate the panel;
      - 'chroma': colour saturation (a*b*), also bilateral-filtered -> separates wood
        from grey/white backgrounds even when the brightness is similar;
      - 'lab': 8-bit Lab image at full resolution -> used for the precise edge search
        (all three channels, so an edge visible only as a colour change is not lost).
    """
    if image is None or image.size == 0:
        raise DetectionError("Empty or invalid image.")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    h, w = image.shape[:2]
    scale = min(1.0, PROC_MAX_SIDE / max(h, w))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
        if scale < 1.0 else image

    lab_small = cv2.cvtColor(small, cv2.COLOR_BGR2Lab)
    l_channel = np.ascontiguousarray(lab_small[:, :, 0])
    filtered = cv2.bilateralFilter(l_channel, BILATERAL_D,
                                   BILATERAL_SIGMA_COLOR, BILATERAL_SIGMA_SPACE)
    a = lab_small[:, :, 1].astype(np.float32) - 128.0
    b = lab_small[:, :, 2].astype(np.float32) - 128.0
    chroma = np.clip(np.hypot(a, b) * CHROMA_GAIN, 0, 255).astype(np.uint8)
    chroma = cv2.bilateralFilter(chroma, BILATERAL_D, BILATERAL_SIGMA_COLOR, BILATERAL_SIGMA_SPACE)

    lab_full = cv2.cvtColor(image, cv2.COLOR_BGR2Lab)
    return {"filtered": filtered, "chroma": chroma, "scale": scale, "lab": lab_full,
            "small": small, "l_channel": l_channel,
            "res_factor": max(1.0, max(h, w) / REF_RESOLUTION)}


# Downscales an image so that its longest side does not exceed the requested size.
def resize_max(img, side):
    """Downscale so that the longest side is at most 'side'. Returns (image, scale)."""
    h, w = img.shape[:2]
    k = min(1.0, side / max(h, w))
    if k < 1.0:
        return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), k
    return img, 1.0
