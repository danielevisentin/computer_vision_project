
import re

# -----------------------------------------------------------------------------
# Files and folders
# -----------------------------------------------------------------------------
CALIBRATION_FILE = "calibration_data.json"
OUTPUT_DIR_NAME = "output"
INTERMEDIATE_DIR_NAME = "intermediate"     # created only with --save-steps
PIECES_DIR_NAME = "pieces_to_measure"      # sub-folder with the photos/videos to measure (any name)
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv")

# Calibration image name: calibration_<dim1>_<dim2>.<ext> (sample size in mm, any order).
# The Italian prefix "calibrazione_" is also accepted.
_NUM = r"(\d+(?:[.,]\d+)?)"
CALIB_NAME = re.compile(rf"^(?:calibration|calibrazione)[ _-]+{_NUM}[ _x-]+{_NUM}(?:[ _-].*)?$",
                        re.IGNORECASE)

# CSV format: ';' separator and ',' decimal separator, so that the files open
# directly in Excel with European regional settings.
CSV_SEPARATOR = ";"
CSV_DECIMAL = ","


INPUT_SCALE = 1.0                 # downscale every loaded image (simulates a lower-resolution camera)

# -----------------------------------------------------------------------------
# Terminal progress
# -----------------------------------------------------------------------------
HEARTBEAT_S = 10.0        # "still working on ..." message after this many seconds of silence

# -----------------------------------------------------------------------------
# Error raised by the computer vision algorithms
# -----------------------------------------------------------------------------
class DetectionError(Exception):
    """Raised when the pipeline cannot find the panel in an image."""

