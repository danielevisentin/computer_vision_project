"""
Unit and integration tests for plane geometry helpers and the end-to-end
computer vision corner detection pipeline on a synthetic panel image.
"""

import cv2
import numpy as np

from cv.geometry import apply_h, compute_dimensions, rect
from cv.lines_and_corners import line_intersection, order_points
from cv.panel_detection import detect_corners


def test_line_intersection():
    """Verify algebraic intersection of perpendicular lines and parallel rejection."""
    # x - 2 = 0 and y - 3 = 0  ->  (2, 3)
    assert np.allclose(line_intersection((1, 0, -2), (0, 1, -3)), (2, 3))
    # Parallel lines (same normal vector) must return None
    assert line_intersection((1, 0, 0), (1, 0, -5)) is None


def test_order_points_any_input_order():
    """Ensure order_points always sorts corners as [TL, TR, BR, BL] regardless of input order."""
    tl, tr, br, bl = (10, 20), (110, 25), (105, 90), (8, 85)
    rng = np.random.default_rng(0)
    for _ in range(5):
        pts = np.array([tl, tr, br, bl])[rng.permutation(4)]
        assert np.allclose(order_points(pts), [tl, tr, br, bl])


def test_compute_dimensions_of_a_rectangle():
    """Check width, height, and diagonal equality on an axis-aligned rectangle."""
    d = compute_dimensions(rect(300.0, 200.0))
    assert np.isclose(d["width"], 300) and np.isclose(d["height"], 200)
    assert np.isclose(d["diag_tl_br"], d["diag_tr_bl"])


def test_apply_h_identity():
    """Verify that applying a 3x3 identity homography leaves 2D points unchanged."""
    pts = np.array([[1.0, 2.0], [30.0, 40.0]])
    assert np.allclose(apply_h(np.eye(3), pts), pts)


def synthetic_panel_image(x, y, w, h, size=(900, 1400), seed=0):
    """
    Generate a synthetic test image: noisy grey background with a wood-coloured
    rectangular panel containing simulated horizontal wood grain lines.
    """
    rng = np.random.default_rng(seed)
    # Create uniform grey background with sensor noise
    img = np.full((size[0], size[1], 3), (95, 100, 105), np.uint8)
    img = cv2.add(img, rng.integers(0, 14, img.shape, dtype=np.uint8))

    # Draw wood-coloured panel with subtle horizontal grain streaks
    panel = np.full((h, w, 3), (110, 165, 215), np.uint8)
    for k in range(0, h, 7):
        c = int(rng.integers(-10, 10))
        cv2.line(panel, (0, k), (w, k + int(rng.integers(-3, 3))), (110 + c, 165 + c, 215 + c), 2)

    img[y:y + h, x:x + w] = panel
    return cv2.GaussianBlur(img, (3, 3), 0)


def test_detect_corners_on_a_synthetic_panel():
    """
    Run the full detect_corners pipeline on a synthetic panel and verify:
      - all 4 detected corners match ground truth within 1.5 pixels;
      - at least 60 fine edge points are found on each of the 4 sides.
    """
    x, y, w, h = 420, 250, 520, 330
    corners, debug = detect_corners(synthetic_panel_image(x, y, w, h))
    truth = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)

    assert np.abs(corners - truth).max() < 1.5
    assert all(len(debug["edge_points"][s]) >= 60 for s in ("top", "right", "bottom", "left"))