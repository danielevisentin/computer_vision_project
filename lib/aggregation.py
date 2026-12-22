"""
Piece summary: merging the measurements of the same piece.

In the videos the same piece is shown in several positions and therefore
measured several times. The measurements are grouped by piece and combined:
  1. unreliable measurements are excluded: panel tilted by more than
     AGG_MAX_ROTATION_DEG (on the panel saw a resting panel has a horizontal
     bottom edge: if it is tilted it is still held by hand and does not lie on
     the calibrated plane);
  2. measurements with compatible dimensions are grouped, regardless of the
     orientation (long side x short side), and with similar colour;
  3. in each group the outliers (farther from the median than AGG_OUTLIER_K
     robust deviations) are rejected; mean, standard deviation and 95%
     uncertainty of the mean are computed;
  4. detections that appear only once in a video are listed separately as
     probable false detections (e.g. a person taken for a panel).
"""

import math
import os

import numpy as np

from lib.config import (AGG_MAX_DELTA_E, AGG_MAX_ROTATION_DEG, AGG_MIN_MEASURES, AGG_MIN_SIGMA_MM,
                       AGG_OUTLIER_K, AGG_TOL_MM, AGG_TOL_REL)
from lib.files import fmt_num, save_image, write_csv
from lib.terminal import echo, log
from lib.drawing import captioned, piece_sheet

STATUS_USED = "used"


def _delta_e(c1, c2):
    return float(np.linalg.norm(np.asarray(c1) - np.asarray(c2)))


def _cluster_measures(recs):
    """Groups the measurements: assignment to the closest compatible group, then reassignment."""
    def compatible(r, g):
        ta = max(AGG_TOL_MM, AGG_TOL_REL * g["a"])
        tb = max(AGG_TOL_MM, AGG_TOL_REL * g["b"])
        return (abs(r["a"] - g["a"]) <= ta and abs(r["b"] - g["b"]) <= tb
                and _delta_e(r["color_lab"], g["color"]) <= AGG_MAX_DELTA_E)

    def dist(r, g):
        return abs(r["a"] - g["a"]) + abs(r["b"] - g["b"])

    def center(members):
        return {"a": float(np.median([m["a"] for m in members])),
                "b": float(np.median([m["b"] for m in members])),
                "color": np.median([m["color_lab"] for m in members], axis=0)}

    groups = []
    for r in recs:                                   # first pass: in acquisition order
        cand = [g for g in groups if compatible(r, g)]
        if cand:
            g = min(cand, key=lambda g: dist(r, g))
            g["members"].append(r)
            g.update(center(g["members"]))
        else:
            groups.append({"members": [r], **center([r])})
    for _ in range(3):                               # reassignment to the final centres
        centers = [dict(g) for g in groups]
        new = [[] for _ in groups]
        for r in recs:
            cand = [i for i, g in enumerate(centers) if compatible(r, g)]
            i = min(cand, key=lambda i: dist(r, centers[i])) if cand else \
                min(range(len(centers)), key=lambda i: dist(r, centers[i]))
            new[i].append(r)
        groups = [{"members": m, **center(m)} for m in new if m]
    return groups


def _inliers(values):
    """Outlier rejection with median and MAD (median absolute deviation)."""
    v = np.asarray(values, dtype=np.float64)
    med = np.median(v)
    sigma = max(1.4826 * np.median(np.abs(v - med)), AGG_MIN_SIGMA_MM)
    return np.abs(v - med) <= AGG_OUTLIER_K * sigma


def summarize_pieces(records):
    """
    records: successful measurements, each with width_mm, height_mm, rotation_deg,
    color_lab, eff_mm_per_px, label, source, is_video, image (result image).
    Returns (pieces, isolated). Adds 'piece' and 'status' to every record.
    """
    usable = []
    for r in records:
        r["a"], r["b"] = max(r["width_mm"], r["height_mm"]), min(r["width_mm"], r["height_mm"])
        if abs(r["rotation_deg"]) > AGG_MAX_ROTATION_DEG:
            r["status"] = (f"excluded: panel tilted by {abs(r['rotation_deg']):.0f} degrees "
                           f"(held by hand?)")
            r["piece"] = ""
        else:
            usable.append(r)

    pieces, isolated = [], []
    for g in _cluster_measures(usable):
        m = g["members"]
        keep = _inliers([x["a"] for x in m]) & _inliers([x["b"] for x in m])
        used = [x for x, k in zip(m, keep) if k]
        for x, k in zip(m, keep):
            if not k:
                x["status"] = "excluded: outlier compared with the other measurements of the piece"
        if len(used) < AGG_MIN_MEASURES and all(x["is_video"] for x in m):
            for x in m:
                x["status"], x["piece"] = "excluded: isolated detection (probable false detection)", ""
            isolated.append(g)
            continue
        a = np.array([x["a"] for x in used])
        b = np.array([x["b"] for x in used])
        n = len(used)
        res_floor = 0.5 * float(np.median([x["eff_mm_per_px"] for x in used]))   # half a pixel
        piece = {"members": m, "used": used, "n": n,
                 "a": float(a.mean()), "b": float(b.mean()),
                 "sd_a": float(a.std(ddof=1)) if n > 1 else None,
                 "sd_b": float(b.std(ddof=1)) if n > 1 else None}
        # 95% uncertainty of the mean (2 sigma / sqrt(n)), never below half a pixel
        piece["u_a"] = max(2 * piece["sd_a"] / math.sqrt(n), res_floor) if n > 1 else None
        piece["u_b"] = max(2 * piece["sd_b"] / math.sqrt(n), res_floor) if n > 1 else None
        piece["status"] = "OK" if n >= AGG_MIN_MEASURES else "single measurement: uncertainty not available"
        pieces.append(piece)

    # numbering in order of first appearance
    pieces.sort(key=lambda p: min(records.index(x) for x in p["members"]))
    for i, p in enumerate(pieces, 1):
        p["id"] = f"P{i:02d}"
        for x in p["members"]:
            x["piece"] = p["id"]
            x.setdefault("status", STATUS_USED)
    return pieces, isolated


def _round_mm(value):
    """Nearest millimetre (halves rounded up)."""
    return int(math.floor(value + 0.5))


def _round_up_mm(value):
    """Uncertainty rounded UP to the millimetre (at least 1 mm), never understated."""
    return max(1, int(math.ceil(value - 1e-9)))


def write_piece_summary(records, out_dir):
    """
    Prints the piece summary and writes:
      output/pieces.csv     one row per piece, with decimals and statistics
      output/pieces_mm.csv  one row per piece, rounded to the millimetre
      output/pieces/<id>.jpg mosaic of the measurements of each piece
    """
    pieces, isolated = summarize_pieces(records)
    sheets_dir = os.path.join(out_dir, "pieces")
    os.makedirs(sheets_dir, exist_ok=True)

    echo()
    log(f"PIECE SUMMARY ({len(pieces)} distinct pieces from {len(records)} measurements)")
    echo(f"  {'piece':<6} {'long side (mm)':>20} {'short side (mm)':>20} {'meas.':>9}  status")
    fmt_u = lambda v, u: f"{v:7.1f} ± {u:4.1f}" if u is not None else f"{v:7.1f}       "
    for p in pieces:
        echo(f"  {p['id']:<6} {fmt_u(p['a'], p['u_a']):>20} {fmt_u(p['b'], p['u_b']):>20} "
             f"{p['n']:>4}/{len(p['members']):<4}  {p['status']}")
    echo("  (± = 95% uncertainty of the mean: 2 x standard deviation / square root of the "
         "number of measurements)")
    if isolated:
        echo("  Isolated detections excluded (probable false detections): "
             + ", ".join(x["label"] for g in isolated for x in g["members"]))
    tilted = [r for r in records if r["status"].startswith("excluded: panel tilted")]
    if tilted:
        echo("  Measurements excluded because the panel was tilted (held by hand?): "
             + ", ".join(r["label"] for r in tilted))

    # ---- detailed file
    opt = lambda v: fmt_num(v) if v is not None else ""
    write_csv(os.path.join(out_dir, "pieces.csv"),
              ["piece", "long_side_mm", "uncertainty_long_mm", "std_dev_long_mm",
               "short_side_mm", "uncertainty_short_mm", "std_dev_short_mm",
               "measurements_used", "measurements_total", "status", "sources"],
              [[p["id"], fmt_num(p["a"]), opt(p["u_a"]), opt(p["sd_a"]),
                fmt_num(p["b"]), opt(p["u_b"]), opt(p["sd_b"]),
                p["n"], len(p["members"]), p["status"],
                ", ".join(sorted({x["source"] for x in p["members"]}))] for p in pieces])

    # ---- file rounded to the millimetre
    echo()
    log("FINAL RESULTS (1 mm resolution)")
    echo(f"  {'piece':<6} {'long x short (mm)':>20} {'uncertainty (mm)':>18}")
    rows = []
    for p in pieces:
        a, b = _round_mm(p["a"]), _round_mm(p["b"])
        ua = _round_up_mm(p["u_a"]) if p["u_a"] is not None else None
        ub = _round_up_mm(p["u_b"]) if p["u_b"] is not None else None
        unc = f"± {ua} x ± {ub}" if ua is not None else "not available"
        echo(f"  {p['id']:<6} {f'{a} x {b}':>20} {unc:>18}")
        rows.append([p["id"], a, b, "" if ua is None else ua, "" if ub is None else ub,
                     p["n"], p["status"]])
    write_csv(os.path.join(out_dir, "pieces_mm.csv"),
              ["piece", "long_side_mm", "short_side_mm", "uncertainty_long_mm",
               "uncertainty_short_mm", "measurements_used", "status"], rows)

    for p in pieces:
        sheet = piece_sheet(p)
        if sheet is not None:
            save_image(os.path.join(sheets_dir, f"{p['id']}.jpg"),
                       captioned(sheet, f"{p['id']}: {p['a']:.1f} x {p['b']:.1f} mm "
                                        f"({p['n']} measurements used out of {len(p['members'])})"))
    return pieces, isolated
