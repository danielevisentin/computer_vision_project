"""
CV step 6 - Measurement of one image: corners of the panel -> millimetres through
the calibration homography.

Only the 4 corner POINTS are transformed (cv2.perspectiveTransform), not the
whole image, so that the measurement is not affected by the warp interpolation.
"""

import math

import cv2
import numpy as np

from cv.calibration import corners_to_mm, fit_to_calibration
from cv.lens_distortion import undistort_image
from cv.panel_detection import detect_corners
from cv.preprocessing import resize_max
from lib.terminal import set_activity


def panel_color_lab(image, corners, shrink=0.15):
    """Mean colour (CIE L*a*b*) of the inside of the panel, away from the edges."""
    c = corners.mean(axis=0)
    inner = c + (corners - c) * (1.0 - shrink)
    small, k = resize_max(image, 800)
    mask = np.zeros(small.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(inner * k).astype(np.int32)], 255)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2Lab).astype(np.float64)[mask > 0]
    if len(lab) == 0:
        return [0.0, 0.0, 0.0]
    m = lab.mean(axis=0)
    return [float(m[0] * 100.0 / 255.0), float(m[1] - 128.0), float(m[2] - 128.0)]


def measure(original, calib, name="", seed=None, collect_steps=False):
    """
    Measures the panel in one image (BGR) with the given calibration.
    Returns (result, details): result holds the dimensions in mm; details holds
    what is needed to print and draw it (undistorted image, corners, debug data).
    """
    eff_mm_per_px = calib.get("mm_per_px", 0.0) * calib.get("image_size", [original.shape[1]])[0] \
        / original.shape[1]

    # 1. same resolution as the calibration, lens distortion removed
    raw = fit_to_calibration(original, calib, name)
    image = undistort_image(raw, calib.get("lens_distortion"))

    # 2. the 4 corners of the panel, in pixels
    set_activity(f"{name}: detecting the panel")
    steps = {} if collect_steps else None
    corners, debug = detect_corners(image, seed, steps)

    # 3. corners in mm -> sides, diagonals, squareness, tilt
    pts_mm, dims_mm = corners_to_mm(corners, calib)
    diag_diff = abs(dims_mm["diag_tl_br"] - dims_mm["diag_tr_bl"])     # 0 = perfect rectangle
    # tilt on the machine plane (in mm, perspective already removed): mean of top and bottom sides
    angles = [math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
              for a, b in ((pts_mm[0], pts_mm[1]), (pts_mm[3], pts_mm[2]))]
    rotation_deg = float(np.mean(angles))

    result = {
        "rotation_deg": rotation_deg,
        "color_lab": panel_color_lab(image, corners),
        "eff_mm_per_px": float(eff_mm_per_px),
        "rms_max_px": float(max(debug["rms"].values())),
        "width_mm": float(dims_mm["width"]),
        "height_mm": float(dims_mm["height"]),
        "sides_mm": {k: float(dims_mm[k]) for k in ("top", "bottom", "left", "right")},
        "diagonal_difference_mm": float(diag_diff),
        "corners_px": corners.tolist(),
    }
    details = {"raw": raw, "image": image, "corners": corners, "debug": debug, "steps": steps,
               "dims_mm": dims_mm}
    return result, details
