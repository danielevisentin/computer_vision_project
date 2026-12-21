"""
CV step 5 - Calibration: from photos of a sample panel of known size to the
homography that converts image pixels into millimetres on the machine plane.

1. The lens distortion is estimated from the straight lines of the machine
   (lens_distortion.py).
2. The 4 corners of the sample are detected in every image (panel_detection.py).
3. The real dimensions are assigned to the right sides automatically (the longer
   side in the image gets the longer dimension).
4. One image: homography from the 4 corners. Several images (same sample in
   different positions): a single homography estimated on all positions
   (fit_multi_view, Levenberg-Marquardt).

This file only computes: printing the summary (lib/terminal.py), saving the JSON
(lib/files.py) and drawing (lib/drawing.py) are done by main.py.
"""

import json
import math
import os
from datetime import datetime

import cv2
import numpy as np

from cv.geometry import apply_h, compute_dimensions, pose, rect, rigid_fit
from cv.lens_distortion import estimate_lens_distortion, no_distortion, undistort_image
from cv.panel_detection import detect_corners
from lib.config import CALIBRATION_FILE, LENS_CORRECTION, SIDES, DetectionError
from lib.terminal import echo, step


# -----------------------------------------------------------------------------
# Calibration file
# -----------------------------------------------------------------------------

def load_calibration(path=CALIBRATION_FILE):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Calibration file '{path}' not found. Run the calibration first.")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for key in ("homography", "px_per_mm"):
        if key not in data:
            raise ValueError(f"Corrupted calibration file: key '{key}' missing.")
    return data


_SIZE_NOTICES = set()


def fit_to_calibration(image, calib, name=""):
    """
    Brings the image to the resolution of the calibration.
    - Same resolution: no change.
    - Same aspect ratio (e.g. calibration from a screenshot of the video): the image
      is rescaled, with a notice about the effective precision.
    - Different aspect ratio (different framing): error, the calibration is not valid.
    """
    h, w = image.shape[:2]
    cw, ch = calib.get("image_size", [w, h])
    if (w, h) == (cw, ch):
        return image
    if abs((w / h) / (cw / ch) - 1.0) > 0.01:
        raise ValueError(
            f"{name}: resolution {w}x{h} with a different aspect ratio from the calibration "
            f"({cw}x{ch}). Calibrate with photos or videos of the same camera and framing.")
    key = (w, h, cw, ch)
    if key not in _SIZE_NOTICES:
        _SIZE_NOTICES.add(key)
        eff = calib.get("mm_per_px", 0) * cw / w
        echo(f"[NOTICE] Images at {w}x{h} px, calibration at {cw}x{ch} px: rescaling them to the "
             f"calibration resolution. The precision remains that of the original image "
             f"(~{eff:.1f} mm per pixel). For the best precision calibrate and measure at the "
             f"same resolution, as high as possible.")
    interp = cv2.INTER_CUBIC if cw > w else cv2.INTER_AREA
    return cv2.resize(image, (cw, ch), interpolation=interp)


# -----------------------------------------------------------------------------
# Multi-position calibration
# -----------------------------------------------------------------------------
# With a single panel the homography is fixed by its 4 corners only: away from
# them it is extrapolated and small errors grow. Photographing the same sample in
# several positions (also rotated by 90 degrees), a single plane -> image
# homography G is estimated together with the pose (rotation + translation) of
# the sample in each photo, minimising the reprojection error of all corners
# (Levenberg-Marquardt).

def fit_multi_view(corner_sets, w_mm, h_mm, iters=100):
    """
    corner_sets: list of (4, 2) arrays [TL, TR, BR, BL] in pixels (lens distortion
    already corrected). The first view defines the reference frame.
    Returns (G: mm -> px, rms per view in px).
    """
    locals_ = []
    for c in corner_sets:
        d = compute_dimensions(c)
        same = (d["width"] >= d["height"]) == (w_mm >= h_mm)
        locals_.append(rect(w_mm, h_mm) if same else rect(h_mm, w_mm))

    G0 = cv2.getPerspectiveTransform(locals_[0].astype(np.float32),
                                     corner_sets[0].astype(np.float32)).astype(np.float64)
    G0_inv = np.linalg.inv(G0)
    poses0 = [rigid_fit(loc, apply_h(G0_inv, c)) for loc, c in zip(locals_[1:], corner_sets[1:])]
    x = np.concatenate([np.zeros(8), np.array(poses0, dtype=np.float64).ravel()])

    def unpack(v):
        D = np.append(v[:8], 0.0).reshape(3, 3)
        G = G0 @ (np.eye(3) + D)
        return G, v[8:].reshape(-1, 3)

    def residuals(v):
        G, poses = unpack(v)
        res = [apply_h(G, locals_[0]) - corner_sets[0]]
        for loc, c, (th, tx, ty) in zip(locals_[1:], corner_sets[1:], poses):
            res.append(apply_h(G @ pose(th, tx, ty), loc) - c)
        return np.concatenate(res).ravel()

    lam = 1e-3
    r = residuals(x)
    cost = r @ r
    for _ in range(iters):
        J = np.empty((len(r), len(x)))
        for j in range(len(x)):
            h = 1e-7 * max(1.0, abs(x[j]))
            xp = x.copy()
            xp[j] += h
            J[:, j] = (residuals(xp) - r) / h
        A = J.T @ J
        g = J.T @ r
        improved = False
        for _ in range(10):
            delta = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            xn = x + delta
            rn = residuals(xn)
            if rn @ rn < cost:
                x, r, cost = xn, rn, rn @ rn
                lam = max(lam / 10.0, 1e-12)
                improved = True
                break
            lam *= 10.0
        if not improved or np.linalg.norm(delta) < 1e-12:
            break

    G, _ = unpack(x)
    per_view = np.sqrt((r.reshape(-1, 4, 2) ** 2).sum(axis=2).mean(axis=1))
    return G, per_view


# -----------------------------------------------------------------------------
# Calibration
# -----------------------------------------------------------------------------

def calibrate(raws, real_width_mm, real_height_mm, image_paths=None, seed=None, lens_correction=True):
    """
    raws: list of images (BGR) of the same sample in one or more positions, all at the
    same resolution. image_paths: their file names (only stored in the result).
    Returns (calibration data, details), where details holds what is needed to print
    and draw the result: undistorted images, corners, debug data, pipeline steps.
    """
    if real_width_mm <= 0 or real_height_mm <= 0:
        raise ValueError("The real dimensions of the sample must be positive.")
    paths = list(image_paths) if image_paths else [f"view_{i + 1}" for i in range(len(raws))]
    h0, w0 = raws[0].shape[:2]
    for p, im in zip(paths[1:], raws[1:]):
        if im.shape[:2] != (h0, w0):
            raise ValueError(f"{p}: resolution different from the first calibration image.")

    # 1. lens distortion, from the straight lines of the machine in the first image
    distortion = no_distortion(w0, h0)
    all_steps = [{} for _ in paths]
    if lens_correction and LENS_CORRECTION:
        with step("Estimating the lens distortion from the straight lines of the machine") as st:
            distortion = estimate_lens_distortion(raws[0], all_steps[0])
            st["result"] = (f"k1={distortion['k1']:+.4f}, k2={distortion['k2']:+.4f} "
                            f"({distortion['lines']} lines)" if distortion["k1"] or distortion["k2"]
                            else "no correction needed")

    # 2. corners of the sample in every image
    images, corner_sets, debugs = [], [], []
    for i, (p, raw, sts) in enumerate(zip(paths, raws, all_steps), 1):
        with step(f"[{i}/{len(paths)}] {os.path.basename(p)}: searching the sample") as st:
            img = undistort_image(raw, distortion)
            try:
                c, dbg = detect_corners(img, seed if i == 1 else None, sts)
            except DetectionError as e:
                raise DetectionError(f"{os.path.basename(p)}: {e}")
            pts = "/".join(str(len(dbg["edge_points"][sd])) for sd in SIDES)
            st["result"] = f"found (edge points per side: {pts})"
        images.append(img)
        corner_sets.append(c)
        debugs.append(dbg)
    image, corners = images[0], corner_sets[0]
    dims_px = compute_dimensions(corners)

    # 3. orientation: if the sample was described rotated by 90 degrees, swap the values
    ratio_px = dims_px["width"] / dims_px["height"]
    mismatch_as_given = abs(math.log(ratio_px * real_height_mm / real_width_mm))
    mismatch_swapped = abs(math.log(ratio_px * real_width_mm / real_height_mm))
    if mismatch_swapped < mismatch_as_given:
        echo(f"[CORRECTION] In the image the horizontal side is the "
             f"{'longer' if ratio_px > 1 else 'shorter'} one: using width = {real_height_mm:g} mm "
             f"and height = {real_width_mm:g} mm (the longer side in the photo gets the longer "
             f"dimension).")
        real_width_mm, real_height_mm = real_height_mm, real_width_mm

    # 4. homography pixels -> mm (scaled by px_per_mm to keep the rectified image sharp)
    px_per_mm = (dims_px["width"] / real_width_mm + dims_px["height"] / real_height_mm) / 2.0
    scale = np.diag([px_per_mm, px_per_mm, 1.0])
    view_rms = None
    if len(corner_sets) == 1:
        dst = np.float32(rect(real_width_mm, real_height_mm) * px_per_mm)
        homography = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    else:
        with step(f"Multi-position calibration: optimisation over {len(corner_sets)} views") as st:
            G, view_rms = fit_multi_view(corner_sets, real_width_mm, real_height_mm)
            st["result"] = f"mean error {float(np.mean(view_rms)):.2f} px"
        homography = scale @ np.linalg.inv(G)
        homography /= homography[2, 2]

    data = {
        "version": 3,
        "created": datetime.now().isoformat(timespec="seconds"),
        "calibration_images": [os.path.abspath(p) for p in paths],
        "image_size": [int(image.shape[1]), int(image.shape[0])],
        "reference_mm": {"width": float(real_width_mm), "height": float(real_height_mm)},
        "reference_corners_px": corners.tolist(),
        "lens_distortion": distortion,
        "homography": homography.tolist(),
        "px_per_mm": float(px_per_mm),
        "mm_per_px": float(1.0 / px_per_mm),
        "views_rms_px": None if view_rms is None else [float(v) for v in view_rms],
    }
    details = {"paths": paths, "raws": raws, "images": images, "corners": corner_sets,
               "debugs": debugs, "steps": all_steps, "dims_px": dims_px,
               "views_mm": [corners_to_mm(c, data) for c in corner_sets]}
    return data, details


def homography_of(calib):
    """The pixels -> (mm * px_per_mm) homography of a calibration, as a 3x3 array."""
    return np.array(calib["homography"], dtype=np.float64)


def corners_to_mm(corners, calib):
    """Corners in pixels -> (corners in mm, dimensions in mm), through the calibration homography."""
    homography = homography_of(calib)
    pts_mm = cv2.perspectiveTransform(np.asarray(corners).reshape(-1, 1, 2).astype(np.float64),
                                      homography).reshape(-1, 2) / float(calib["px_per_mm"])
    return pts_mm, compute_dimensions(pts_mm)
