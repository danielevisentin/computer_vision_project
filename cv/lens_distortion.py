"""
CV step 0 - Lens distortion (estimated once, at calibration time).

Lenses (especially smartphone ones) bend straight lines: on the panel saw the
rails appeared curved by ~10 px. The homography describes only perspective, not
curvature, so the error grows moving away from the calibration area. The radial
distortion (k1, k2) is estimated with the "plumb-line" method: the values that
make the rails and posts of the machine straight again are searched.
"""

import math

import cv2
import numpy as np

from lib.config import (PLUMB_CANNY, PLUMB_MAX_BOW_RATIO, PLUMB_MIN_IMPROVEMENT, PLUMB_MIN_LEN_RATIO,
                        PLUMB_MIN_LINES)
from lib.terminal import echo


# Builds a nominal camera intrinsic matrix normalized around the image center.
def _camera_matrix(width, height):
    f = float(max(width, height))   # nominal focal length: only used to normalise k1, k2
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


# Corrects 2D point coordinates using the supplied radial distortion coefficients.
def _undistort_pts(pts, k, width, height):
    K = _camera_matrix(width, height)
    dist = np.array([k[0], k[1], 0.0, 0.0, 0.0])
    src = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 20, 1e-6)
    if hasattr(cv2, "undistortPointsIter"):
        out = cv2.undistortPointsIter(src, K, dist, None, K, crit)
    else:
        out = cv2.undistortPoints(src, K, dist, P=K)
    return out.reshape(-1, 2)


# Finds long contour chains that can serve as approximately straight calibration edges.
def _straight_edge_chains(image):
    """Long, almost straight edge chains (horizontal rails and vertical posts)."""
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (0, 0), 1.5)
    edges = cv2.Canny(gray, *PLUMB_CANNY)
    h, w = gray.shape
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    chains = []
    for c in contours:
        pts = c.reshape(-1, 2).astype(np.float64)
        ext = pts.max(axis=0) - pts.min(axis=0)
        length = ext.max()
        if length < PLUMB_MIN_LEN_RATIO * min(w, h):
            continue
        if min(ext) > PLUMB_MAX_BOW_RATIO * length + 5:   # not an almost straight line
            continue
        pts = np.unique(pts, axis=0)
        chains.append(pts[::max(1, len(pts) // 400)])
    return chains


# Measures the RMS deviation of corrected edge points from their best-fit lines.
def _straightness_rms(chains, k, width, height, per_chain=False):
    """RMS distance (px) of the corrected points from their own best-fit lines."""
    sq, n, each = 0.0, 0, []
    for pts in chains:
        q = _undistort_pts(pts, k, width, height)
        q = q - q.mean(axis=0)
        ev = np.linalg.eigvalsh(q.T @ q / len(q))[0]
        sq += ev * len(q)
        n += len(q)
        each.append(math.sqrt(max(ev, 0.0)))
    rms = math.sqrt(sq / n)
    return (rms, np.array(each)) if per_chain else rms


# Searches coarse and fine ranges for the radial coefficients that maximize straightness.
def _search_k(chains, width, height):
    """Coarse grid search on k1, then fine search on (k1, k2)."""
    best = min(((_straightness_rms(chains, (k1, 0.0), width, height), k1, 0.0)
                for k1 in np.linspace(-0.4, 0.4, 41)))
    for span1, span2 in ((0.03, 0.3), (0.006, 0.06)):
        _, k1c, k2c = best
        for k1 in np.linspace(k1c - span1, k1c + span1, 9):
            for k2 in np.linspace(k2c - span2, k2c + span2, 9):
                c = _straightness_rms(chains, (k1, k2), width, height)
                if c < best[0]:
                    best = (c, k1, k2)
    return best


# Creates a default calibration result with distortion disabled.
def no_distortion(width, height):
    return {"k1": 0.0, "k2": 0.0, "width": width, "height": height,
            "rms_before_px": None, "rms_after_px": None, "lines": 0}


# Estimates radial distortion coefficients from straight machine edges and returns calibration data.
def estimate_lens_distortion(image, steps=None):
    """
    Estimates (k1, k2) from the straight lines of the machine. Returns a dict ready
    for the JSON file. If there are too few lines, or the correction does not improve
    straightness appreciably, no distortion is returned.
    """
    h, w = image.shape[:2]
    result = no_distortion(w, h)
    chains = _straight_edge_chains(image)
    if len(chains) < PLUMB_MIN_LINES:
        echo(f"[INFO] Not enough straight lines ({len(chains)}) to estimate the lens distortion: "
             f"correction disabled.")
        return result

    rms0 = _straightness_rms(chains, (0.0, 0.0), w, h)
    best = _search_k(chains, w, h)
    # second pass without the worst chains (edges that are not really straight)
    _, each = _straightness_rms(chains, best[1:], w, h, per_chain=True)
    keep = each <= np.percentile(each, 80)
    if keep.sum() >= PLUMB_MIN_LINES:
        chains = [c for c, k in zip(chains, keep) if k]
        rms0 = _straightness_rms(chains, (0.0, 0.0), w, h)
        best = _search_k(chains, w, h)

    rms1, k1, k2 = best
    if steps is not None:
        steps["plumb_chains"] = chains
    result.update({"rms_before_px": rms0, "rms_after_px": rms1, "lines": len(chains)})
    if rms1 > (1.0 - PLUMB_MIN_IMPROVEMENT) * rms0:
        echo(f"[INFO] Negligible lens distortion (straightness {rms0:.2f} -> {rms1:.2f} px): "
             f"no correction.")
        return result
    result.update({"k1": float(k1), "k2": float(k2)})
    return result


# Applies the calibrated radial distortion correction to an image.
def undistort_image(image, distortion):
    """Applies the distortion correction stored in the calibration."""
    if not distortion or (distortion.get("k1", 0.0) == 0.0 and distortion.get("k2", 0.0) == 0.0):
        return image
    h, w = image.shape[:2]
    K = _camera_matrix(w, h)
    dist = np.array([distortion["k1"], distortion["k2"], 0.0, 0.0, 0.0])
    return cv2.undistort(image, K, dist)
