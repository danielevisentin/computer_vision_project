"""
Plane geometry helpers used by calibration and measurement:
quadrilateral dimensions, homographies, and 2D rigid poses.
"""

import math

import numpy as np


def compute_dimensions(pts):
    """
    Compute side lengths, average width/height, and diagonals from 4 ordered
    corners [TL, TR, BR, BL] (in the same unit as pts: pixels or mm).

    Args:
        pts: Sequence or (4, 2) array of corner coordinates [TL, TR, BR, BL].

    Returns:
        Dict containing width, height, individual side lengths, and diagonals.
    """
    tl, tr, br, bl = [np.asarray(p, dtype=np.float64) for p in pts]
    top = np.linalg.norm(tr - tl)
    bottom = np.linalg.norm(br - bl)
    left = np.linalg.norm(bl - tl)
    right = np.linalg.norm(br - tr)
    return {
        "width": (top + bottom) / 2.0,
        "height": (left + right) / 2.0,
        "top": top,
        "bottom": bottom,
        "left": left,
        "right": right,
        "diag_tl_br": np.linalg.norm(br - tl),
        "diag_tr_bl": np.linalg.norm(bl - tr),
    }


def rect(w, h):
    """Return the 4 ordered corners [TL, TR, BR, BL] of an axis-aligned w x h rectangle."""
    return np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])


def apply_h(H, pts):
    """Apply a 3x3 homography matrix H to an (N, 2) array of 2D points."""
    p = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def pose(theta, tx, ty):
    """Build a 3x3 2D rigid transformation matrix from rotation angle (rad) and translation."""
    c, s_ = math.cos(theta), math.sin(theta)
    return np.array([[c, -s_, tx], [s_, c, ty], [0.0, 0.0, 1.0]])


def rigid_fit(src, dst):
    """
    Compute the least-squares 2D rigid transformation (rotation + translation,
    Kabsch algorithm) that maps 2D points 'src' onto 'dst'.

    Returns:
        Tuple (theta, tx, ty) in radians and input coordinate units.
    """
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    u, _, vt = np.linalg.svd((src - ms).T @ (dst - md))
    r = (u @ vt).T
    # Ensure a proper rotation (det = +1) without reflection
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = (u @ vt).T
    theta = math.atan2(r[1, 0], r[0, 0])
    t = md - r @ ms
    return theta, t[0], t[1]