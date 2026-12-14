"""
CV step 2 - Localisation of the panel.

Applies adaptive Canny edge detection (combining lightness and colour edges) and
morphological closing, then computes the Distance Transform of the edge-free
area to find safe candidate seed points inside the panel.
"""

import math

import cv2
import numpy as np

from lib.config import (
    CANNY_SIGMA,
    CHROMA_CANNY,
    MAX_SEED_CANDIDATES,
    MIN_SEED_RADIUS_RATIO,
    MORPH_KERNEL_SIZE,
    USE_CHROMA_EDGES,
    DetectionError,
)


def detect_edges(filtered, steps=None, chroma=None):
    """
    Detect panel boundaries using adaptive Canny thresholds on the lightness
    channel, optionally merged with colour (chroma) edges, followed by a
    morphological closing to bridge small gaps along the contour.

    Args:
        filtered: 2D uint8 array (bilateral-filtered L* channel from preprocessing).
        steps: Optional dict populated with intermediate results for --save-steps.
        chroma: Optional 2D uint8 array (bilateral-filtered chroma channel).

    Returns:
        2D uint8 binary edge map (255 = edge, 0 = background/interior).
    """
    # Compute adaptive Canny thresholds around the median lightness value
    median = float(np.median(filtered))
    lower = int(max(0, (1.0 - CANNY_SIGMA) * median))
    upper = int(min(255, (1.0 + CANNY_SIGMA) * median))
    upper = max(upper, lower + 1)

    # Cap on the upper threshold: never exceed half of the strongest gradients.
    # On very bright images with soft contrast, the median rule alone would set
    # thresholds too high and miss the panel edges; when strong edges exist
    # (e.g. dark machine rails), this cap has no effect.
    gx = cv2.Sobel(filtered, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(filtered, cv2.CV_32F, 0, 1)
    cap = 0.5 * float(np.percentile(np.abs(gx) + np.abs(gy), 99.9))
    if upper > cap:
        upper = int(max(cap, 10))
        lower = upper // 2

    # Primary edge map from lightness transitions
    edges = cv2.Canny(filtered, lower, upper)

    # Merge colour edges so wood panels with the same brightness as the
    # background are still separated by their hue/saturation difference
    if chroma is not None and USE_CHROMA_EDGES:
        edges = cv2.bitwise_or(edges, cv2.Canny(chroma, *CHROMA_CANNY))

    # Store intermediate debugging info when --save-steps is enabled
    if steps is not None:
        steps["canny"] = edges
        steps["canny_thresholds"] = (lower, upper)

    # Close small breaks along the panel edges with a rectangular kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KERNEL_SIZE)
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)


def locate_panel(edges, scale, seed=None, steps=None):
    """
    Find candidate interior points (x, y, radius) for the panel, expressed in
    full-resolution original image pixels and ordered from most to least promising.

    The panel saw table contains rails, clamps, and posts that generate dense
    edges everywhere, whereas the wooden panel is a large uniform region.
    The Distance Transform of the inverted edge map assigns to each pixel its
    Euclidean distance to the nearest edge; its local maxima correspond to the
    centres of the largest edge-free inscribed circles.

    Args:
        edges: 2D uint8 binary edge map returned by detect_edges().
        scale: Downscaling factor returned by preprocess_image() (<= 1.0).
        seed: Optional manual (x, y) tuple in original image pixels (--seed).
        steps: Optional dict populated with intermediate results for --save-steps.

    Returns:
        List of (cx, cy, radius) tuples in original image pixel coordinates.

    Raises:
        DetectionError: If no uniform region large enough to be a panel is found,
            or if a manually provided seed lies outside the image bounds.
    """
    # Invert edges so free regions are non-zero (255) and edges are 0
    free = 255 - edges
    free[[0, -1], :] = 0          # treat image borders as edges
    free[:, [0, -1]] = 0

    # Euclidean distance (L2, 5x5 mask) from every free pixel to the nearest edge
    dist = cv2.distanceTransform(free, cv2.DIST_L2, 5)
    if steps is not None:
        steps["distance"] = dist

    # Minimum inscribed circle radius required for a region to be considered
    min_r = MIN_SEED_RADIUS_RATIO * min(edges.shape[:2])

    # Manual override mode (--seed X,Y): validate bounds and return that point only
    if seed is not None:
        ix, iy = int(round(seed[0] * scale)), int(round(seed[1] * scale))
        if not (0 <= ix < dist.shape[1] and 0 <= iy < dist.shape[0]):
            raise DetectionError(f"The point --seed {seed} is outside the image.")
        radius = max(float(dist[iy, ix]), min_r)
        return [(float(seed[0]), float(seed[1]), radius / scale)]

    candidates = []

    def add(ix, iy, r):
        # Accept candidate only if large enough and outside already-selected circles
        if r >= min_r and all(math.hypot(ix - cx, iy - cy) > cr for cx, cy, cr in candidates):
            candidates.append((float(ix), float(iy), float(r)))

    # 1) Priority candidates: one point per connected edge-free region
    #    (pick the deepest interior pixel of each enclosed area, largest first)
    _, labels = cv2.connectedComponents((free > 0).astype(np.uint8), connectivity=4)
    flat_l, flat_d = labels.ravel(), dist.ravel()
    order = np.lexsort((-flat_d, flat_l))
    first = np.r_[True, flat_l[order][1:] != flat_l[order][:-1]]
    best = [(flat_d[i], i) for i in order[first] if flat_l[i] != 0]
    for r, i in sorted(best, reverse=True)[:MAX_SEED_CANDIDATES]:
        iy, ix = divmod(int(i), dist.shape[1])
        add(ix, iy, r)

    # 2) Secondary candidates: remaining global maxima of the distance map
    #    (covers panels whose perimeter has a gap and is not fully enclosed)
    work = dist.copy()
    for _ in range(MAX_SEED_CANDIDATES):
        iy, ix = np.unravel_index(int(np.argmax(work)), work.shape)
        r = float(work[iy, ix])
        if r < min_r:
            break
        add(ix, iy, r)
        # Suppress the discovered circle so the next iteration finds a distinct peak
        cv2.circle(work, (int(ix), int(iy)), int(max(r, 1)), 0, -1)

    # Truncate to max allowed candidates and rescale coordinates back to full resolution
    candidates = candidates[:MAX_SEED_CANDIDATES]
    candidates = [(cx / scale, cy / scale, cr / scale) for cx, cy, cr in candidates]

    if not candidates:
        raise DetectionError(
            "No uniform surface large enough to be the panel. "
            "Give a point inside the panel with --seed X,Y."
        )
    return candidates