"""
CV pipeline - from an input image to the 4 ordered corners of the panel.

Orchestrates, in sequence, the modules of the cv package:
  preprocessing.py -> panel_localization.py -> edge_search.py -> lines_and_corners.py
"""

import math

import cv2
import numpy as np

from cv.edge_search import coarse_pass, fine_pass, wood_whitening
from cv.lines_and_corners import (
    fit_line_ransac,
    lines_to_corners,
    refine_corners_subpix,
    validate_quad,
)
from cv.panel_localization import detect_edges, locate_panel
from cv.preprocessing import preprocess_image
from lib.config import RANSAC_TOL_PX, SIDES, DetectionError


def _detect_from_seed(lab, seed_pt, rf, diag, steps=None):
    """
    Run the two-stage ray search (coarse pass + fine pass) starting from a
    single candidate interior seed point.

    Args:
        lab: Full-resolution 3D uint8 Lab image.
        seed_pt: Candidate tuple (sx, sy, radius) in full-resolution pixels.
        rf: Resolution scaling factor relative to REF_RESOLUTION.
        diag: Image diagonal length in pixels.
        steps: Optional dict populated with intermediate debug data.

    Returns:
        Tuple (corners, lines, fine_pts, inlier_masks, rms).
    """
    tol = RANSAC_TOL_PX * rf

    # 1. Estimate wood colour statistics inside the safe seed circle
    whiten, wood_mean = wood_whitening(lab, seed_pt, rf)
    wood_w = whiten @ wood_mean                     # mean wood colour in whitened space

    # 2. Coarse pass: cast initial rays from the seed and fit 4 rough side lines
    coarse_pts = coarse_pass(lab, seed_pt, rf, whiten, wood_w)
    coarse_lines = {s: fit_line_ransac(coarse_pts[s], 2.0 * tol, s)[0] for s in SIDES}
    coarse_corners = lines_to_corners(coarse_lines)

    if steps is not None:
        steps.update({
            "whiten": whiten,
            "wood_mean": wood_mean,
            "coarse_points": coarse_pts,
            "coarse_corners": coarse_corners,
        })

    # Reject immediately if the coarse quadrilateral is geometrically invalid
    validate_quad(coarse_corners, lab.shape)

    # 3. Fine pass: cast dense perpendicular rays in a narrow window around each coarse side
    fine_pts = fine_pass(lab, coarse_corners, rf, diag, whiten, wood_w)
    lines, inlier_masks, rms = {}, {}, {}
    for s in SIDES:
        lines[s], inlier_masks[s], rms[s] = fit_line_ransac(fine_pts[s], tol, s)

    return lines_to_corners(lines), lines, fine_pts, inlier_masks, rms


def detect_corners(image, seed=None, steps=None):
    """
    Detect the 4 ordered corners [TL, TR, BR, BL] of the wooden panel in an image.

    Pipeline steps:
      1. Convert to CIE Lab and bilateral-filter a downscaled copy (preprocessing);
      2. Adaptive Canny + morphological closing + Distance Transform to find
         candidate interior seed points (panel_localization);
      3. For each candidate seed (largest first):
           a. Coarse ray pass + RANSAC/Huber line fit -> rough corners;
           b. Fine perpendicular ray pass at full resolution -> precise lines;
           c. Quadrilateral geometric validation;
      4. Guarded sub-pixel corner refinement via cv2.cornerSubPix.

    Args:
        image: Input BGR image (or grayscale, converted automatically).
        seed: Optional manual (x, y) seed point in original image pixels.
        steps: Optional dict populated with intermediate outputs for --save-steps.

    Returns:
        Tuple (corners, debug) where 'corners' is a (4, 2) float64 array
        ordered as [TL, TR, BR, BL], and 'debug' is a dict with fit diagnostics.

    Raises:
        DetectionError: If no candidate seed produces a valid panel quadrilateral.
    """
    prep = preprocess_image(image)
    lab, rf = prep["lab"], prep["res_factor"]
    h, w = image.shape[:2]
    diag = math.hypot(w, h)

    if steps is not None:
        steps.update({
            "small": prep["small"],
            "l_channel": prep["l_channel"],
            "filtered": prep["filtered"],
            "scale": prep["scale"],
        })

    # Find contours and candidate interior points
    edges = detect_edges(prep["filtered"], steps, prep["chroma"])
    if steps is not None:
        steps["edges"] = edges

    candidates = locate_panel(edges, prep["scale"], seed, steps)
    if steps is not None:
        steps["candidates"] = candidates

    # Try candidate seeds in descending order of free-circle radius
    errors = []
    for seed_pt in candidates:
        try:
            corners, lines, fine_pts, inlier_masks, rms = _detect_from_seed(
                lab, seed_pt, rf, diag, steps
            )
            validate_quad(corners, image.shape)
            break
        except DetectionError as e:
            errors.append(f"seed ({seed_pt[0]:.0f}, {seed_pt[1]:.0f}): {e}")
    else:
        detail = "\n    ".join(errors)
        raise DetectionError(
            f"Panel not found ({len(errors)} candidate areas tried, "
            f"no valid rectangle).\n    " + detail +
            "\n  Hint: give a point inside the panel with --seed X,Y."
        )

    # Final guarded sub-pixel corner refinement on slightly smoothed lightness
    gray = cv2.GaussianBlur(np.ascontiguousarray(lab[:, :, 0]), (0, 0), 1.0)
    if steps is not None:
        steps["corners_lines"] = corners.copy()
    corners, subpix_report = refine_corners_subpix(gray, corners)

    debug = {
        "edges": edges,
        "seed": seed_pt,
        "lines": lines,
        "edge_points": fine_pts,
        "inliers": inlier_masks,
        "rms": rms,
        "subpix": subpix_report,
    }
    return corners, debug