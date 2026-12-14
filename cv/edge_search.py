"""
CV step 3 - Edge search along rays, at full resolution.

From a point inside the panel, rays are cast towards each side. Along each ray
the colour profile is analysed (after a "whitening" with the covariance of the
wood colour) to find the first point where the colour stops being wood: that
point is located with sub-pixel precision.
  - coarse_pass: fan of rays from the centre -> first estimate of the 4 sides
  - fine_pass:   rays perpendicular to each coarse side, in a narrow window
The edge points are then fitted with lines in lines_and_corners.py.
"""

import cv2
import numpy as np

from lib.config import (
    COARSE_RAYS,
    FINE_RAYS,
    FINE_SPAN,
    FINE_WINDOW_RATIO,
    OUTWARD,
    RAY_HALF_BAND,
    RAY_SIGMA,
    SIDES,
    STEP_ABS_MIN,
    STEP_NOISE_K,
    STEP_WINDOW,
    USE_WHITENING,
    USE_WOOD_EXIT_TEST,
    WHITEN_REG,
    WOOD_EXIT_MIN,
)


def wood_whitening(lab, seed_pt, rf):
    """
    Estimate the colour covariance of the wood inside a safe patch around the
    seed point, returning the whitening matrix Σ^(-1/2) in CIE L*a*b* space
    and the mean wood colour vector.

    Args:
        lab: 3D uint8 full-resolution image in OpenCV CIE Lab format.
        seed_pt: Tuple (sx, sy, radius) in full-resolution pixels.
        rf: Resolution scaling factor relative to REF_RESOLUTION.

    Returns:
        Tuple (whiten_matrix, mean_wood_color) where whiten_matrix has shape
        (3, 3) and mean_wood_color has shape (3,).
    """
    sx, sy, r = seed_pt
    h, w = lab.shape[:2]

    # Sample a square patch strictly inside the edge-free seed circle
    rr = max(5, int(0.5 * r))
    x0, x1 = max(0, int(sx) - rr), min(w, int(sx) + rr)
    y0, y1 = max(0, int(sy) - rr), min(h, int(sy) + rr)

    # Convert OpenCV 8-bit Lab to standard CIE L*a*b* units
    patch = lab[y0:y1, x0:x1].astype(np.float64)
    patch[..., 0] *= 100.0 / 255.0
    patch[..., 1:] -= 128.0

    # Smooth high-frequency sensor noise before estimating covariance
    patch = cv2.GaussianBlur(patch, (0, 0), 2.0 * rf)
    every = max(1, int(rr / 100))
    samples = patch[::every, ::every].reshape(-1, 3)

    if not USE_WHITENING:
        # Whitening disabled: fall back to standard Euclidean CIE ΔE distance
        return np.eye(3), samples.mean(axis=0)

    # Regularised covariance inverse square root (ZCA whitening)
    cov = np.cov(samples.T) + WHITEN_REG * np.eye(3)
    evals, evecs = np.linalg.eigh(cov)
    return evecs @ np.diag(evals ** -0.5) @ evecs.T, samples.mean(axis=0)


def _ray_profiles(lab, start, direction, length, rf, whiten):
    """
    Sample the Lab image along a ray, averaging across a narrow band
    perpendicular to the ray direction (parallel to the edge) to suppress
    noise without blurring the transition.

    Colours are whitened with the wood covariance (Mahalanobis distance):
    wood grain varies primarily along a single axis in colour space and is
    attenuated, whereas the wood-to-background transition is amplified.

    Returns:
        Tuple (step, grad, win, prof) in whitened colour units.
    """
    d = np.asarray(direction, dtype=np.float64)
    d /= np.linalg.norm(d)
    u = np.array([-d[1], d[0]])                     # unit vector perpendicular to ray
    hb = max(1, int(round(RAY_HALF_BAND * rf)))

    # Build 2D sampling grid (length x band_width) and interpolate bilinearly
    t = np.arange(length, dtype=np.float64)[:, None]
    o = np.arange(-hb, hb + 1, dtype=np.float64)[None, :]
    map_x = (start[0] + d[0] * t + u[0] * o).astype(np.float32)
    map_y = (start[1] + d[1] * t + u[1] * o).astype(np.float32)
    samples = cv2.remap(
        lab, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype(np.float64)

    # Average across the perpendicular band and apply CIE Lab + whitening transform
    prof = samples.mean(axis=1)
    prof[:, 0] *= 100.0 / 255.0
    prof[:, 1:] -= 128.0
    prof = prof @ whiten.T

    # Step response via O(n) cumulative sums: compares mean colour of 'win'
    # pixels before vs 'win' pixels after each sample index
    n = len(prof)
    win = window_px(rf)
    csum = np.vstack([np.zeros((1, 3)), np.cumsum(prof, axis=0)])
    step = np.zeros(n)
    idx = np.arange(win, n - win)
    before = (csum[idx] - csum[idx - win]) / win
    after = (csum[idx + win] - csum[idx]) / win
    step[idx] = np.linalg.norm(after - before, axis=1)

    # Fine local gradient: Gaussian smoothing followed by central differences
    sigma = RAY_SIGMA * rf
    kernel = cv2.getGaussianKernel(2 * int(3 * sigma) + 1, sigma).ravel()
    pad = len(kernel) // 2
    smooth = np.stack(
        [np.convolve(np.pad(prof[:, c], pad, mode="edge"), kernel, "valid") for c in range(3)],
        axis=1,
    )
    k = max(1, int(round(rf)))
    grad = np.zeros(n)
    grad[k:-k] = np.linalg.norm(smooth[2 * k:] - smooth[:-2 * k], axis=1) / 2.0
    return step, grad, win, prof


def window_px(rf):
    """Return the width in pixels of the step-response sliding window."""
    return max(2, int(round(STEP_WINDOW * rf)))


def _max_ray_length(start, direction, shape):
    """Compute the maximum integer ray length before exiting the image bounds."""
    h, w = shape[:2]
    limits = []
    for p, d, size in ((start[0], direction[0], w), (start[1], direction[1], h)):
        if d > 1e-9:
            limits.append((size - 1 - p) / d)
        elif d < -1e-9:
            limits.append(-p / d)
    return int(max(0, min(limits))) if limits else 0


def _leaves_wood(prof, i, win, wood_w):
    """
    Verify that around index 'i' the profile genuinely exits the wood colour
    distribution rather than crossing an internal wood grain band.
    """
    inside = prof[max(0, i - win):max(1, i - 1)].mean(axis=0)
    outside = prof[i + 2:i + 2 + win]
    if len(outside) == 0:
        return False
    d_in = np.linalg.norm(inside - wood_w)
    d_out = np.linalg.norm(outside.mean(axis=0) - wood_w)
    return d_out >= WOOD_EXIT_MIN and d_out >= 2.0 * d_in


def find_edge_on_ray(lab, start, direction, rf, ref_len, search_from, search_to, whiten, wood_w=None):
    """
    Locate the first significant panel boundary along a single ray:
      1. Estimate inner wood noise on [0, ref_len] and set an adaptive threshold;
      2. Pick the FIRST threshold crossing (ignoring rails/shadows farther out);
      3. Confirm with _leaves_wood() that the colour beyond is no longer wood;
      4. Refine the peak of the fine gradient with parabolic interpolation for
         sub-pixel accuracy.

    Returns:
        Tuple (x, y) in full-resolution pixels, or None if no valid edge is found.
    """
    length = _max_ray_length(start, direction, lab.shape)
    search_to = min(search_to, length - 2)
    if search_to <= search_from + 3:
        return None

    step, grad, win, prof = _ray_profiles(
        lab, start, direction, search_to + 2 * window_px(rf) + 3, rf, whiten
    )
    search_to = min(search_to, len(step) - win - 2)
    search_from = max(search_from, win + 1)
    if search_to <= search_from + 3:
        return None

    # Adaptive step threshold based on internal wood texture noise
    ref = step[win:max(win + 3, int(ref_len) - win)]
    noise = float(np.percentile(ref, 90)) if len(ref) else 0.0
    thr = max(STEP_ABS_MIN, STEP_NOISE_K * noise)

    # Walk outward until the first valid wood-exit step is found
    pos = search_from
    while True:
        above = np.nonzero(step[pos:search_to] > thr)[0]
        if len(above) == 0:
            return None
        i = pos + int(above[0])
        while i + 1 < search_to and step[i + 1] >= step[i]:
            i += 1
        if wood_w is None or not USE_WOOD_EXIT_TEST or _leaves_wood(prof, i, win, wood_w):
            break
        pos = i + max(1, win // 2)
        if pos >= search_to - 1:
            return None

    # Sub-pixel localization via 3-point parabolic fit on the fine gradient peak
    lo, hi = max(1, i - win // 2), min(len(grad) - 2, i + win // 2)
    j = lo + int(np.argmax(grad[lo:hi + 1]))
    j = min(max(j, 1), len(grad) - 2)
    g0, g1, g2 = grad[j - 1], grad[j], grad[j + 1]
    den = g0 - 2.0 * g1 + g2
    delta = 0.5 * (g0 - g2) / den if abs(den) > 1e-12 else 0.0
    t = j + float(np.clip(delta, -0.5, 0.5))
    return (start[0] + direction[0] * t, start[1] + direction[1] * t)


def coarse_pass(lab, seed, rf, whiten, wood_w=None):
    """
    First pass: cast parallel fans of rays from inside the edge-free seed circle
    towards the four cardinal directions to obtain an initial edge point cloud.
    """
    sx, sy, r = seed
    offsets = np.linspace(-0.7 * r, 0.7 * r, COARSE_RAYS)
    points = {}
    for side in SIDES:
        d = OUTWARD[side]
        pts = []
        for off in offsets:
            start = (sx + off * abs(d[1]), sy + off * abs(d[0]))
            p = find_edge_on_ray(
                lab,
                start,
                d,
                rf,
                ref_len=0.3 * r,
                search_from=int(0.1 * r),
                search_to=10 ** 7,
                whiten=whiten,
                wood_w=wood_w,
            )
            if p is not None:
                pts.append(p)
        points[side] = pts
    return points


def fine_pass(lab, corners, rf, diag, whiten, wood_w=None):
    """
    Second pass: cast dense rays strictly perpendicular to each coarse side
    across 90% of its span (excluding corners), searching only within a tight
    window around the coarse edge estimate.
    """
    tl, tr, br, bl = corners
    side_pts = {"top": (tl, tr), "right": (tr, br), "bottom": (br, bl), "left": (bl, tl)}
    opposite = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}
    window = max(8.0 * rf, FINE_WINDOW_RATIO * diag)

    points = {}
    for side in SIDES:
        p0, p1 = side_pts[side]
        q0, q1 = side_pts[opposite[side]]
        along = p1 - p0
        normal = np.array([along[1], -along[0]]) / np.linalg.norm(along)
        if np.dot(normal, np.array(OUTWARD[side])) < 0:
            normal = -normal

        # Start each ray 25% of the panel width inside the coarse edge
        span = abs(np.dot((q0 + q1) / 2.0 - (p0 + p1) / 2.0, normal))
        depth = 0.25 * span
        pts = []
        for t in np.linspace(FINE_SPAN[0], FINE_SPAN[1], FINE_RAYS):
            on_edge = p0 + t * along
            start = on_edge - depth * normal
            p = find_edge_on_ray(
                lab,
                start,
                normal,
                rf,
                ref_len=max(5.0, depth - window),
                search_from=int(max(3, depth - window)),
                search_to=int(depth + window),
                whiten=whiten,
                wood_w=wood_w,
            )
            if p is not None:
                pts.append(p)
        points[side] = pts
    return points