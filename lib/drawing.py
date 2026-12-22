"""
Everything that draws: result images, debug images of each pipeline step,
video timeline, mosaics. Depends only on lib/config.py and lib/files.py.
"""

import math
import os

import cv2
import numpy as np

from lib.config import (BILATERAL_D, BILATERAL_SIGMA_COLOR, CORNER_LABELS, REF_RESOLUTION, SIDES)
from lib.files import save_image

FONT = cv2.FONT_HERSHEY_SIMPLEX


# -----------------------------------------------------------------------------
# Basic drawing helpers
# -----------------------------------------------------------------------------

def font_params(image):
    scale = max(image.shape[:2]) / 1000.0
    return 0.7 * scale, max(1, int(round(2 * scale)))


def put_label(img, text, org, font_scale, thickness, fg=(255, 255, 255), bg=(0, 0, 0)):
    """Text on a filled box, readable on any background."""
    (tw, th), base = cv2.getTextSize(text, FONT, font_scale, thickness)
    x, y = int(org[0]), int(org[1])
    pad = max(3, thickness * 2)
    cv2.rectangle(img, (x - pad, y - th - pad), (x + tw + pad, y + base + pad), bg, -1)
    cv2.putText(img, text, (x, y), FONT, font_scale, fg, thickness, cv2.LINE_AA)


def captioned(img, text):
    """Adds a band on top of the image with a description."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    fs, th = font_params(img)
    fs *= 0.8
    (tw, tht), base = cv2.getTextSize(text, FONT, fs, th)
    if tw > img.shape[1] - 20:                       # text too long: shrink it
        fs *= (img.shape[1] - 20) / tw
        th = max(1, int(round(th * (img.shape[1] - 20) / tw)))
        (tw, tht), base = cv2.getTextSize(text, FONT, fs, th)
    band = np.zeros((tht + base + 4 * th + 10, img.shape[1], 3), np.uint8)
    cv2.putText(band, text, (10, tht + 2 * th + 4), FONT, fs, (255, 255, 255), th, cv2.LINE_AA)
    return np.vstack([band, img])


def _norm_u8(img, vmax=None):
    img = img.astype(np.float64)
    vmax = vmax if vmax is not None else max(img.max(), 1e-9)
    return np.clip(255.0 * img / vmax, 0, 255).astype(np.uint8)


def _line_endpoints(line, w, h):
    """End points of the line ax+by+c=0 on the image border (to draw it across the image)."""
    a, b, c = line
    if abs(b) >= abs(a):
        return (0, int(round(-c / b))), (w - 1, int(round(-(a * (w - 1) + c) / b)))
    return (int(round(-c / a)), 0), (int(round(-(b * (h - 1) + c) / a)), h - 1)


def _tile_grid(tiles, cols, tile_w):
    """Arranges images of equal width in a grid (white padding)."""
    h = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.full((h - t.shape[0], tile_w, 3), 255, np.uint8)]) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


# -----------------------------------------------------------------------------
# Result images
# -----------------------------------------------------------------------------

def draw_on_original(image, corners, dims_mm=None, debug=None, title=None):
    """
    Outline, corners and dimensions drawn on the (perspective) image. With 'debug'
    also the free circle used as seed and the edge points (green = inliers,
    red = rejected by RANSAC).
    """
    out = image.copy()
    fs, th = font_params(image)

    if debug is not None:
        sx, sy, r = debug["seed"]
        cv2.circle(out, (int(sx), int(sy)), int(r), (255, 128, 0), th, cv2.LINE_AA)
        cv2.drawMarker(out, (int(sx), int(sy)), (255, 128, 0), cv2.MARKER_CROSS, 6 * th, th)
        for side, pts in debug["edge_points"].items():
            mask = debug["inliers"][side]
            for (x, y), ok in zip(pts, mask):
                cv2.circle(out, (int(round(x)), int(round(y))), max(2, 2 * th),
                           (0, 200, 0) if ok else (0, 0, 255), -1, cv2.LINE_AA)

    shift = 4                                   # sub-pixel drawing (4 fractional bits)
    pts_fixed = np.round(corners * (1 << shift)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [pts_fixed], True, (0, 255, 0), th + 1, cv2.LINE_AA, shift)
    radius = max(4, 3 * th)
    for label, (x, y) in zip(CORNER_LABELS, corners):
        center = (int(round(x * (1 << shift))), int(round(y * (1 << shift))))
        cv2.circle(out, center, radius << shift, (0, 0, 255), -1, cv2.LINE_AA, shift)
        put_label(out, f"{label} ({x:.1f}, {y:.1f})", (x + radius + 4, y - radius - 4),
                  fs * 0.7, max(1, th - 1))

    cx, cy = corners.mean(axis=0)
    if dims_mm is not None:
        text = f"W = {dims_mm['width']:.1f} mm   H = {dims_mm['height']:.1f} mm"
        (tw, _), _ = cv2.getTextSize(text, FONT, fs * 1.4, th + 1)
        put_label(out, text, (cx - tw / 2, cy), fs * 1.4, th + 1, fg=(0, 255, 255))
    if title:
        put_label(out, title, (15, 15 + 30 * fs), fs, th)
    return out


def rectify(image, homography, max_side=1920):
    """
    Top-down view: the calibration homography applied to the whole image, with
    a translation/scale so that the whole frame fits. Returns (image, T) where T
    maps original pixels to pixels of the rectified image.
    """
    h, w = image.shape[:2]
    frame = np.float64([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]).reshape(-1, 1, 2)
    wf = cv2.perspectiveTransform(frame, homography).reshape(-1, 2)
    (x0, y0), (x1, y1) = wf.min(axis=0), wf.max(axis=0)
    k = min(1.0, max_side / max(x1 - x0, y1 - y0))
    T = np.array([[k, 0, -x0 * k], [0, k, -y0 * k], [0, 0, 1.0]]) @ homography
    size = (int(math.ceil((x1 - x0) * k)) + 1, int(math.ceil((y1 - y0) * k)) + 1)
    return cv2.warpPerspective(image, T, size, flags=cv2.INTER_LINEAR), T


def draw_rectified_result(image, homography, corners, dims_mm, title):
    """
    Final result image, with the perspective removed: outline of the piece, the
    length of each side next to it, and width x height in the middle.
    """
    out, T = rectify(image, homography)
    rc = cv2.perspectiveTransform(corners.reshape(-1, 1, 2).astype(np.float64), T).reshape(-1, 2)
    fs, th = font_params(out)

    shift = 4
    cv2.polylines(out, [np.round(rc * (1 << shift)).astype(np.int32).reshape(-1, 1, 2)], True,
                  (0, 255, 0), th + 1, cv2.LINE_AA, shift)
    radius = max(4, 3 * th)
    for x, y in rc:
        cv2.circle(out, (int(round(x)), int(round(y))), radius, (0, 0, 255), -1, cv2.LINE_AA)

    # length of each side, written outside the piece next to the middle of the side
    center = rc.mean(axis=0)
    sides = {"top": (rc[0], rc[1]), "right": (rc[1], rc[2]), "bottom": (rc[2], rc[3]),
             "left": (rc[3], rc[0])}
    sfs, sth = fs * 0.8, max(1, th)
    pad = max(3, sth * 2)
    bottom_label_y = rc[:, 1].max()
    for side, (p0, p1) in sides.items():
        text = f"{dims_mm[side]:.1f} mm"
        (tw, tht), _ = cv2.getTextSize(text, FONT, sfs, sth)
        mid = (p0 + p1) / 2.0
        d = mid - center
        d = d / (np.linalg.norm(d) + 1e-9)
        # left/right labels are moved sideways by their whole half-width, top/bottom by their height
        offset = (tw / 2 + 2 * pad + radius) if side in ("left", "right") else (tht + 2 * pad + radius)
        pos = mid + d * offset
        put_label(out, text, (pos[0] - tw / 2, pos[1] + tht / 2), sfs, sth, fg=(255, 255, 255))
        if side == "bottom":
            bottom_label_y = pos[1] + tht / 2 + pad

    # width x height: inside the piece if it fits, otherwise below the bottom label
    text = f"W = {dims_mm['width']:.1f} mm   H = {dims_mm['height']:.1f} mm"
    mfs, mth = fs * 1.4, th + 1
    (tw, tht), _ = cv2.getTextSize(text, FONT, mfs, mth)
    inner_w = min(np.linalg.norm(rc[1] - rc[0]), np.linalg.norm(rc[2] - rc[3]))
    if tw + 4 * pad < inner_w:
        org = (center[0] - tw / 2, center[1] + tht / 2)
    else:
        org = (center[0] - tw / 2, bottom_label_y + tht + 3 * pad)
    org = (min(max(org[0], pad), out.shape[1] - tw - pad), min(org[1], out.shape[0] - pad))
    put_label(out, text, org, mfs, mth, fg=(0, 255, 255))
    put_label(out, f"{title} (rectified view)", (15, 15 + 30 * fs), fs, th)
    return out


# -----------------------------------------------------------------------------
# Debug images of every pipeline step (only with --save-steps)
# -----------------------------------------------------------------------------

def _corner_zooms(image, corners_lines, corners_final, lines, rf, size=320):
    """2x2 zoom on the 4 corners: lines, intersection (blue) and final corner (red)."""
    h, w = image.shape[:2]
    half = int(40 * rf)
    tiles = []
    for label, p_int, p_fin in zip(CORNER_LABELS, corners_lines, corners_final):
        cx, cy = int(round(p_int[0])), int(round(p_int[1]))
        x0, y0 = cx - half, cy - half
        canvas = np.zeros((2 * half, 2 * half, 3), np.uint8)
        sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x0 + 2 * half), min(h, y0 + 2 * half)
        if sx1 > sx0 and sy1 > sy0:
            canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image[sy0:sy1, sx0:sx1]
        k = size / (2 * half)
        tile = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_CUBIC)
        for line in lines.values():
            a, b, c = line
            pts = []
            for t in (-2 * half, 2 * half):           # two points of the line near the corner
                px, py = p_int[0] + t * b, p_int[1] - t * a
                pts.append((int(round((px - x0) * k)), int(round((py - y0) * k))))
            cv2.line(tile, pts[0], pts[1], (0, 255, 255), 1, cv2.LINE_AA)
        q = lambda p: (int(round((p[0] - x0) * k)), int(round((p[1] - y0) * k)))
        cv2.drawMarker(tile, q(p_int), (255, 0, 0), cv2.MARKER_CROSS, 24, 2)
        cv2.circle(tile, q(p_fin), 5, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(tile, label, (8, 28), FONT, 0.9, (255, 255, 255), 3)
        cv2.putText(tile, label, (8, 28), FONT, 0.9, (0, 0, 0), 1)
        tiles.append(tile)
    return np.vstack([np.hstack(tiles[:2]), np.hstack([tiles[3], tiles[2]])])


def save_intermediates(out_dir, raw, image, steps, corners, debug, distortion,
                       homography=None, result=None):
    """
    Saves in out_dir one image per pipeline step, numbered in execution order,
    each with an explanatory caption.
    """
    os.makedirs(out_dir, exist_ok=True)
    h, w = image.shape[:2]
    fs, th = font_params(image)
    rf = max(1.0, max(h, w) / REF_RESOLUTION)
    scale = steps["scale"]

    def put(name, img, caption):
        save_image(os.path.join(out_dir, name), captioned(img, caption))

    put("01_original.jpg", raw, "1. Original image")

    # --- lens distortion
    if distortion and (distortion.get("k1") or distortion.get("k2")):
        if "plumb_chains" in steps:
            vis = raw.copy()
            rng = np.random.default_rng(1)
            for chain in steps["plumb_chains"]:
                col = tuple(int(v) for v in rng.integers(60, 255, 3))
                for x, y in chain:
                    cv2.circle(vis, (int(x), int(y)), max(2, th), col, -1)
            put("02_straight_lines_for_distortion.jpg", vis,
                f"2. Straight lines of the machine used to estimate the lens distortion "
                f"({len(steps['plumb_chains'])} lines)")
        put("03_distortion_corrected.jpg", image,
            f"3. Lens distortion corrected (k1={distortion['k1']:+.4f}, k2={distortion['k2']:+.4f})")
        g0 = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        put("04_distortion_comparison.jpg", cv2.merge([g1, g1, g0]),
            "4. Before (red) / after (cyan) the correction: coloured edges show the shift")

    # --- localisation (reduced image)
    put("05_L_channel.jpg", steps["l_channel"], "5. L channel (lightness) of CIE Lab, reduced image")
    put("06_bilateral_filter.jpg", steps["filtered"],
        f"6. Bilateral filter (d={BILATERAL_D}, sigma={BILATERAL_SIGMA_COLOR}): "
        f"texture flattened, edges preserved")
    lo, hi = steps["canny_thresholds"]
    put("07_canny.jpg", steps["canny"],
        f"7. Canny: lightness with median-based thresholds ({lo}, {hi}) + colour (chroma) edges")
    put("08_canny_closing.jpg", steps["edges"], "8. 5x5 morphological closing: broken edges joined")

    dist = steps["distance"]
    vis = cv2.applyColorMap(_norm_u8(dist), cv2.COLORMAP_JET)
    for i, (cx, cy, r) in enumerate(steps["candidates"]):
        chosen = np.allclose((cx, cy), debug["seed"][:2])
        cv2.circle(vis, (int(cx * scale), int(cy * scale)), int(r * scale),
                   (255, 255, 255) if chosen else (128, 128, 128), 3 if chosen else 1, cv2.LINE_AA)
        cv2.putText(vis, str(i + 1), (int(cx * scale) - 6, int(cy * scale) + 6),
                    FONT, 0.6, (255, 255, 255), 2)
    put("09_distance_transform.jpg", vis,
        "9. Distance Transform: distance to the nearest edge. White circle = free area chosen as panel")

    if "whiten" in steps:
        small_lab = cv2.cvtColor(steps["small"], cv2.COLOR_BGR2Lab).astype(np.float64)
        small_lab[..., 0] *= 100.0 / 255.0
        small_lab[..., 1:] -= 128.0
        d = np.linalg.norm((small_lab - steps["wood_mean"]) @ steps["whiten"].T, axis=2)
        put("10_distance_from_wood_colour.jpg", cv2.applyColorMap(_norm_u8(d, 30.0), cv2.COLORMAP_INFERNO),
            "10. Distance (Mahalanobis) from the wood colour: dark = like the panel, bright = different")

    # --- coarse pass
    colors = {"top": (255, 128, 0), "right": (0, 200, 255), "bottom": (255, 0, 255), "left": (0, 255, 128)}
    vis = image.copy()
    sx, sy, r = debug["seed"]
    cv2.circle(vis, (int(sx), int(sy)), int(r), (255, 255, 255), th, cv2.LINE_AA)
    for side, pts in steps.get("coarse_points", {}).items():
        for x, y in pts:
            start = (int(x), int(sy)) if side in ("top", "bottom") else (int(sx), int(y))
            cv2.line(vis, start, (int(x), int(y)), colors[side], 1, cv2.LINE_AA)
            cv2.circle(vis, (int(x), int(y)), max(3, 2 * th), colors[side], -1, cv2.LINE_AA)
    if "coarse_corners" in steps:
        cv2.polylines(vis, [np.round(steps["coarse_corners"]).astype(np.int32)], True,
                      (255, 255, 255), th, cv2.LINE_AA)
    put("11_coarse_pass.jpg", vis,
        "11. Coarse pass: rays from the centre, first significant colour change on each side")

    # --- fine pass
    vis = image.copy()
    for line in debug["lines"].values():
        p0, p1 = _line_endpoints(line, w, h)
        cv2.line(vis, p0, p1, (0, 255, 255), max(1, th // 2), cv2.LINE_AA)
    for side, pts in debug["edge_points"].items():
        for (x, y), ok in zip(pts, debug["inliers"][side]):
            cv2.circle(vis, (int(round(x)), int(round(y))), max(3, 2 * th),
                       (0, 200, 0) if ok else (0, 0, 255), -1, cv2.LINE_AA)
    rms = ", ".join(f"{s} {debug['rms'][s]:.2f}" for s in SIDES)
    put("12_fine_pass_and_lines.jpg", vis,
        f"12. Fine pass: sub-pixel edge points (green accepted, red rejected) and RANSAC lines. "
        f"RMS px: {rms}")

    put("13_corners_zoomed.jpg",
        _corner_zooms(image, steps["corners_lines"], corners, debug["lines"], rf),
        "13. Corners: line intersection (blue cross), final corner (red dot)")
    put("14_detection_on_original.jpg", draw_on_original(image, corners),
        "14. Detected panel on the image (with perspective)")
    if result is not None:
        put("15_result_rectified.jpg", result, "15. Final result, rectified view")


# -----------------------------------------------------------------------------
# Piece summary
# -----------------------------------------------------------------------------

def piece_sheet(piece, tile_w=480):
    """Mosaic of all the measurements of a piece: green border if used, red if excluded."""
    tiles = []
    for x in piece["members"]:
        img = cv2.imread(x["image"]) if x.get("image") else None
        if img is None:
            continue
        tile = cv2.resize(img, (tile_w, int(img.shape[0] * tile_w / img.shape[1])),
                          interpolation=cv2.INTER_AREA)
        used = x["status"] == "used"
        cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, tile.shape[0] - 1),
                      (0, 200, 0) if used else (0, 0, 255), 6)
        tiles.append(captioned(tile, f"{x['label']}: {x['a']:.1f} x {x['b']:.1f} mm"
                                     + ("" if used else "  EXCLUDED")))
    return _tile_grid(tiles, 4, tile_w) if tiles else None