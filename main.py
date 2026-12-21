#!/usr/bin/env python3
"""
Sfrido - dimensional measurement of rectangular wooden panels on a panel saw,
with classical computer vision (no deep learning).

    python main.py [folder] [--no-lens-correction] [--output-dir DIR]

The folder contains:
  calibration_<dim1>_<dim2>.<ext>   photo(s) of a sample panel of known size (mm)
  pieces_to_measure/                photos of the panels to measure

Workflow (each step is a call to a library):
  1. INPUT        lib/files.py              find the calibration and the files to measure
  2. CALIBRATION  cv/calibration.py         lens distortion + homography pixels -> mm
  3. MEASUREMENT  cv/measurement.py         4 corners of the panel -> width and height in mm
  4. OUTPUT       lib/files.py              measurements.csv in <folder>/output

The computer vision algorithms are in cv/, one file per algorithm:
  preprocessing -> lens_distortion -> panel_localization -> edge_search -> lines_and_corners
  (put together by panel_detection.py), then calibration and measurement.
"""

import argparse
import os
import sys

from cv import calibration, measurement
from lib import files, terminal
from lib.config import (CALIB_NAME, CALIBRATION_FILE, MAX_CALIB_VIEWS, OUTPUT_DIR_NAME,
                        PIECES_DIR_NAME, DetectionError)
from lib.terminal import echo, log, step

MEASUREMENTS_HEADER = ["file", "width_mm", "height_mm", "top_side_mm", "bottom_side_mm",
                       "left_side_mm", "right_side_mm", "diagonal_difference_mm", "video_segment_s",
                       "result"]


# -----------------------------------------------------------------------------
# Command line
# -----------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Measures wooden panels on a panel saw: calibrates with "
                    "calibration_<dim1>_<dim2>.jpg, measures every photo in the sub-folder "
                    f"'{PIECES_DIR_NAME}' (any name) and writes the results in 'output'.")
    parser.add_argument("folder", nargs="?", default=None,
                        help="Folder with the photos (default: current folder, otherwise the "
                             "folder of this script).")
    parser.add_argument("--no-lens-correction", action="store_true",
                        help="Do not estimate/correct the lens distortion.")
    parser.add_argument("--output-dir", default=None,
                        help="Where to write the results (default: <folder>/output).")
    return parser.parse_args(argv)


def default_folder():
    """Current folder if it contains a calibration photo, otherwise the folder of this script."""
    cwd = os.getcwd()
    for name in os.listdir(cwd):
        if CALIB_NAME.match(os.path.splitext(name)[0]):
            return cwd
    return os.path.dirname(os.path.abspath(__file__))


# -----------------------------------------------------------------------------
# Inputs: a photo is one image (videos are not supported yet)
# -----------------------------------------------------------------------------

def images_from_file(path):
    """Returns a list of (label, image path, video segment) for one input file."""
    name = os.path.basename(path)
    if files.is_video(path):
        raise ValueError("video not supported yet (photos only)")
    return [(name, path, "")]


# -----------------------------------------------------------------------------
# The whole program on one folder
# -----------------------------------------------------------------------------

def process_folder(folder, lens_correction=True, output_dir=None):
    """Calibrates, measures every file and writes measurements.csv.
    Returns the number of files that could not be measured."""
    folder = os.path.abspath(folder)
    out_dir = os.path.abspath(output_dir) if output_dir else os.path.join(folder, OUTPUT_DIR_NAME)
    os.makedirs(out_dir, exist_ok=True)

    # ---- 1. INPUT
    calib_files, (d1, d2), pieces, pieces_dir, ignored = files.find_images(folder)
    log("START")
    echo(f"Folder        : {folder}")
    echo(f"Calibration   : {', '.join(os.path.basename(p) for p in calib_files)}  "
         f"(sample {d1:g} x {d2:g} mm)")
    echo(f"To measure    : {len(pieces)} file(s) in {os.path.basename(pieces_dir)}/")
    if ignored:
        echo(f"Ignored       : {', '.join(ignored)}  (not photos or videos)")
    echo()

    # ---- 2. CALIBRATION
    log("CALIBRATION")
    calib_sources = []
    for p in calib_files:
        try:
            calib_sources += [img for _, img, _ in images_from_file(p)]
        except ValueError as e:
            raise ValueError(f"{os.path.basename(p)}: {e}")
    if MAX_CALIB_VIEWS:
        calib_sources = calib_sources[:MAX_CALIB_VIEWS]
    with step(f"Loading {len(calib_sources)} calibration image(s)") as st:
        raws = [files.load_image(p) for p in calib_sources]
        st["result"] = f"{raws[0].shape[1]}x{raws[0].shape[0]} px"
    calib, calib_details = calibration.calibrate(raws, d1, d2, image_paths=calib_sources,
                                                 lens_correction=lens_correction)
    calib_path = os.path.join(out_dir, CALIBRATION_FILE)
    files.save_calibration(calib, calib_path)
    terminal.print_calibration(calib, calib_details, calib_path)

    # ---- 3. MEASUREMENT of every photo
    echo()
    log(f"MEASUREMENTS ({len(pieces)} file(s))")
    rows, n_ok, failures = [], 0, 0
    for k, path in enumerate(pieces, 1):
        name = os.path.basename(path)
        tag = f"[{k}/{len(pieces)}]"
        try:
            jobs = images_from_file(path)
        except ValueError as e:
            msg = str(e).splitlines()[0]
            echo(f"  {name:<24} ERROR: {msg}")
            rows.append([name] + [""] * 8 + [f"ERROR: {msg}"])
            failures += 1
            continue

        for label, img_path, video_note in jobs:
            try:
                with step(f"{tag} {label}: detection and measurement", 1):
                    res = measure_file(img_path, calib)
                sd = res["sides_mm"]
                echo(f"  {label:<24} W = {res['width_mm']:8.1f} mm   H = {res['height_mm']:8.1f} mm   "
                     f"(out of square {res['diagonal_difference_mm']:.1f} mm)")
                rows.append([label, files.fmt_num(res["width_mm"]), files.fmt_num(res["height_mm"]),
                             files.fmt_num(sd["top"]), files.fmt_num(sd["bottom"]),
                             files.fmt_num(sd["left"]), files.fmt_num(sd["right"]),
                             files.fmt_num(res["diagonal_difference_mm"]), video_note, "OK"])
                n_ok += 1
            except (DetectionError, ValueError, FileNotFoundError) as e:
                msg = str(e).splitlines()[0]
                echo(f"  {label:<24} ERROR: {msg}")
                rows.append([label] + [""] * 7 + [video_note, f"ERROR: {msg}"])
                failures += 1

    # ---- 4. OUTPUT
    files.write_csv(os.path.join(out_dir, "measurements.csv"), MEASUREMENTS_HEADER, rows)
    echo()
    log(f"END. Successful measurements: {n_ok}, errors: {failures}. Results in: {out_dir}")
    return failures


def measure_file(img_path, calib):
    """Loads one image and measures it."""
    name = os.path.basename(img_path)
    image = files.load_image(img_path)
    res, _ = measurement.measure(image, calib, name)
    return res


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

def run(args):
    folder = args.folder or default_folder()
    if not os.path.isdir(folder):
        echo(f"[ERROR] Folder not found: {folder}")
        return 2
    failures = process_folder(folder, lens_correction=not args.no_lens_correction,
                              output_dir=args.output_dir)
    return 1 if failures else 0


def main(argv=None):
    args = parse_args(argv)
    terminal.start_heartbeat()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
