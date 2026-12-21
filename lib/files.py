"""
Files: finding the input photos and videos, reading and writing images, CSV and
JSON files.

Expected content of the input folder:
  calibration_<dim1>_<dim2>.<ext>   photo or video of the sample, its size in mm in the
                                    name (any order; decimals with '.' or ','). Several
                                    photos of the sample in different positions can be
                                    given: calibration_470_695_a.jpg, ..._b.jpg, ...
  pieces_to_measure/                photos and videos to measure, with ANY name
"""
import json
import os
import re
import cv2

from lib.config import (CALIB_NAME, CSV_DECIMAL, CSV_SEPARATOR, IMAGE_EXTS, INPUT_SCALE,
                        PIECES_DIR_NAME, SKIP_PIECE_VIDEOS, VIDEO_EXTS)
from lib.terminal import echo

# -----------------------------------------------------------------------------
# Images, CSV
# -----------------------------------------------------------------------------

def load_image(image_path):
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode the image: {image_path}")
    if INPUT_SCALE != 1.0:               # resolution study: same scene, fewer pixels
        image = cv2.resize(image, None, fx=INPUT_SCALE, fy=INPUT_SCALE, interpolation=cv2.INTER_AREA)
    return image


def save_image(path, image):
    ext = os.path.splitext(path)[1].lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in (".jpg", ".jpeg") else []
    if not cv2.imwrite(path, image, params):
        echo(f"[ERROR] Cannot save the image to: {path}")


def fmt_num(value, decimals=1):
    """Number formatted for the CSV files (decimal separator from the configuration)."""
    return f"{value:.{decimals}f}".replace(".", CSV_DECIMAL)


def write_csv(path, header, rows):
    """CSV with BOM (Excel reads accented characters correctly) and the configured separator."""
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        for row in [header] + rows:
            f.write(CSV_SEPARATOR.join(str(c) for c in row) + "\n")

# -----------------------------------------------------------------------------
# Finding the input files
# -----------------------------------------------------------------------------

def _to_float(text):
    return float(text.replace(",", "."))


def _natural_key(name):
    """Natural order: 'photo2' before 'photo10'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def is_video(path):
    return os.path.splitext(path)[1].lower() in VIDEO_EXTS


def find_pieces_dir(folder):
    """Path of the pieces sub-folder (name compared case-insensitively), or None."""
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        if os.path.isdir(path) and name.lower() == PIECES_DIR_NAME.lower():
            return path
    return None


def find_images(folder):
    """
    Returns (calibration files, (dim1, dim2), files to measure, pieces folder, ignored files).
    - Calibration: files calibration_<dim1>_<dim2>.<ext> in the main folder.
    - Pieces: ALL photos and videos in the sub-folder PIECES_DIR_NAME, with any name.
      Hidden files, other file types and sub-folders are ignored.
    """
    calib, dims = [], set()
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        stem, ext = os.path.splitext(name)
        if not os.path.isfile(path) or ext.lower() not in IMAGE_EXTS + VIDEO_EXTS:
            continue
        m = CALIB_NAME.match(stem)
        if m:
            calib.append(path)
            dims.add((_to_float(m.group(1)), _to_float(m.group(2))))

    if not calib:
        raise FileNotFoundError(
            f"No calibration photo in '{folder}'. Its name must be like "
            f"calibration_470_695.jpg (size of the sample in mm).")
    if len(dims) > 1:
        raise ValueError("The calibration photos give different sizes: " +
                         ", ".join(f"{a:g}x{b:g}" for a, b in sorted(dims)) +
                         ". Use a single sample.")

    pieces_dir = find_pieces_dir(folder)
    if pieces_dir is None:
        raise FileNotFoundError(
            f"Folder '{PIECES_DIR_NAME}' not found in '{folder}'. Create it and put in it "
            f"the photos or videos to measure (with any name).")

    pieces, ignored = [], []
    for name in sorted(os.listdir(pieces_dir), key=_natural_key):
        path = os.path.join(pieces_dir, name)
        if name.startswith(".") or not os.path.isfile(path):
            continue                                   # hidden files (.DS_Store) and sub-folders
        ext = os.path.splitext(name)[1].lower()
        if ext in VIDEO_EXTS and SKIP_PIECE_VIDEOS:
            ignored.append(name + " (video skipped)")
        elif ext in IMAGE_EXTS + VIDEO_EXTS:
            pieces.append(path)
        else:
            ignored.append(name)
    if not pieces:
        raise FileNotFoundError(f"The folder '{pieces_dir}' contains no photos or videos to measure.")

    # the results are named after the file name without extension: it must be unique
    stems = [os.path.splitext(os.path.basename(p))[0].lower() for p in calib + pieces]
    dup = sorted({x for x in stems if stems.count(x) > 1})
    if dup:
        raise ValueError(f"Repeated names with different extensions (e.g. photo and video): "
                         f"{', '.join(dup)}. Rename the files.")
    return calib, dims.pop(), pieces, pieces_dir, ignored


# -----------------------------------------------------------------------------
# Results
# -----------------------------------------------------------------------------

def save_calibration(calib, path):
    """Saves the calibration parameters (see cv.calibration.calibrate) to a JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2)