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
import cv2

from lib.config import CSV_DECIMAL, CSV_SEPARATOR, INPUT_SCALE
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
# Results
# -----------------------------------------------------------------------------

def save_calibration(calib, path):
    """Saves the calibration parameters (see cv.calibration.calibrate) to a JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2)