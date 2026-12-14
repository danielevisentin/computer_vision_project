"""
CV step 4 - From edge points to the 4 corners.

  - fit_line_ransac:       robust line fit (RANSAC + cv2.fitLine with Huber estimator)
  - lines_to_corners:      intersection of the 4 lines, corners ordered TL, TR, BR, BL
  - validate_quad:         rejects shapes that cannot be the panel
  - refine_corners_subpix: cv2.cornerSubPix refinement (guarded)
"""

import math

import cv2
import numpy as np

from lib.config import (
    BORDER_TOLERANCE_PX,
    CORNER_LABELS,
    MAX_SIDE_ANGLE_DEG,
    MIN_AREA_RATIO,
    MIN_INLIER_RATIO,
    MIN_POINTS_PER_SIDE,
    RANSAC_ITERS,
    SIDES,
    SUBPIX_CRITERIA,
    SUBPIX_MAX_SHIFT_PX,
    SUBPIX_WIN,
    USE_RANSAC,
    USE_SUBPIX,
    DetectionError,
)


def fit_line_ransac(points, tol, side):
    """
    Fit a normalized 2D line ax + by + c = 0 (a² + b² = 1) to a set of edge
    points. Uses RANSAC to reject outliers (chips, labels, shadows) followed
    by cv2.fitLine with the Huber M-estimator on the inlier set.

    Args:
        points: Sequence of (x, y) edge coordinates.
        tol: Maximum perpendicular distance in pixels for a point to be an inlier.
        side: Side name ("top", "right", "bottom", "left") for error messages.

    Returns:
        Tuple ((a, b, c), inlier_mask, rms_px).

    Raises:
        DetectionError: If too few points or too few aligned inliers exist.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < MIN_POINTS_PER_SIDE:
        raise DetectionError(
            f"Side {side}: only {n} edge points found (minimum {MIN_POINTS_PER_SIDE})."
        )

    rng = np.random.default_rng(0)
    best = None
    for _ in range(RANSAC_ITERS if USE_RANSAC else 0):
        i, j = rng.choice(n, 2, replace=False)
        d = pts[j] - pts[i]
        norm = np.hypot(*d)
        if norm < 1e-6:
            continue
        a, b = d[1] / norm, -d[0] / norm
        c = -(a * pts[i, 0] + b * pts[i, 1])
        inl = np.abs(pts @ np.array([a, b]) + c) <= tol
        if best is None or inl.sum() > best.sum():
            best = inl

    if not USE_RANSAC:
        # RANSAC disabled: treat all detected edge points as inliers
        best = np.ones(n, dtype=bool)

    if best is None or best.sum() < max(MIN_POINTS_PER_SIDE, MIN_INLIER_RATIO * n):
        raise DetectionError(
            f"Side {side}: the edge points are not aligned "
            f"({0 if best is None else int(best.sum())}/{n} inliers). Unreliable edge."
        )

    # Final orthogonal regression on inliers using Huber weights
    inliers = pts[best].astype(np.float32)
    dist_type = cv2.DIST_HUBER if USE_RANSAC else cv2.DIST_L2
    vx, vy, x0, y0 = cv2.fitLine(inliers, dist_type, 0, 0.01, 0.01).flatten()
    a, b = float(vy), float(-vx)
    c = float(vx * y0 - vy * x0)

    res = pts @ np.array([a, b]) + c
    mask = np.abs(res) <= tol
    rms = float(np.sqrt(np.mean(res[mask] ** 2)))
    return (a, b, c), mask, rms


def line_intersection(line1, line2):
    """
    Compute the algebraic intersection of a1*x + b1*y + c1 = 0 and
    a2*x + b2*y + c2 = 0 via Cramer's rule.

    Returns:
        Tuple (x, y), or None if the lines are nearly parallel.
    """
    a1, b1, c1 = line1
    a2, b2, c2 = line2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-6:
        return None
    return ((b1 * c2 - b2 * c1) / det, (a2 * c1 - a1 * c2) / det)


def order_points(pts):
    """
    Order 4 corner points clockwise starting from Top-Left:
    [Top-Left, Top-Right, Bottom-Right, Bottom-Left].
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def lines_to_corners(lines):
    """
    Intersect the 4 fitted side lines to obtain the 4 ordered panel corners.

    Args:
        lines: Dict mapping side names ("top", "right", "bottom", "left") to
            (a, b, c) line tuples.

    Returns:
        (4, 2) float64 array ordered as [TL, TR, BR, BL].
    """
    pairs = [("top", "left"), ("top", "right"), ("bottom", "right"), ("bottom", "left")]
    out = []
    for l1, l2 in pairs:
        p = line_intersection(lines[l1], lines[l2])
        if p is None:
            raise DetectionError(f"Lines {l1} and {l2} are parallel: no intersection.")
        out.append(p)
    return order_points(out)


def validate_quad(corners, image_shape):
    """
    Perform geometric sanity checks on the candidate quadrilateral:
      - All 4 corners must lie within the image frame (up to BORDER_TOLERANCE_PX);
      - The quadrilateral must be strictly convex;
      - Each side must be within MAX_SIDE_ANGLE_DEG of horizontal/vertical;
      - Total area must exceed MIN_AREA_RATIO of the full image area.
    """
    h, w = image_shape[:2]
    t = BORDER_TOLERANCE_PX
    for label, (x, y) in zip(CORNER_LABELS, corners):
        if not (-t <= x <= w - 1 + t and -t <= y <= h - 1 + t):
            raise DetectionError(
                f"Corner {label} ({x:.1f}, {y:.1f}) is outside the image: "
                f"the panel is not fully in the frame."
            )

    contour = corners.astype(np.float32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(contour):
        raise DetectionError("The detected quadrilateral is not convex: unreliable detection.")

    for i, side in enumerate(SIDES):
        p0, p1 = corners[i], corners[(i + 1) % 4]
        ang = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0])) % 90.0
        dev = min(ang, 90.0 - ang)
        if dev > MAX_SIDE_ANGLE_DEG:
            raise DetectionError(
                f"Side {side} tilted by {dev:.1f} degrees: beyond the limit of "
                f"{MAX_SIDE_ANGLE_DEG} degrees."
            )

    area = abs(cv2.contourArea(contour))
    if area < MIN_AREA_RATIO * w * h:
        raise DetectionError(f"Panel area too small ({area:.0f} px²).")


def refine_corners_subpix(gray, corners):
    """
    Optionally refine each corner using cv2.cornerSubPix. Because real panel
    corners often sit near dark machine rails or clamps that can pull the
    local gradient peak away, any shift larger than SUBPIX_MAX_SHIFT_PX is
    rejected in favour of the algebraic line intersection.

    Returns:
        Tuple (refined_corners, report_strings).
    """
    if not USE_SUBPIX:
        return corners.copy(), ["cornerSubPix disabled"] * len(corners)

    h, w = gray.shape[:2]
    margin = max(SUBPIX_WIN) + 1
    refined = corners.copy()
    report = []

    for i, (x, y) in enumerate(corners):
        if not (margin <= x < w - margin and margin <= y < h - margin):
            report.append("image border (line intersection)")
            continue
        p = np.array([[[x, y]]], dtype=np.float32)
        p_ref = cv2.cornerSubPix(gray, p.copy(), SUBPIX_WIN, (-1, -1), SUBPIX_CRITERIA)
        shift = float(np.linalg.norm(p_ref - p))
        if shift <= SUBPIX_MAX_SHIFT_PX:
            refined[i] = p_ref.reshape(2)
            report.append(f"cornerSubPix, shift {shift:.2f} px")
        else:
            report.append(f"line intersection (cornerSubPix rejected: {shift:.1f} px)")
    return refined, report