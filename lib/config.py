"""
All tunable parameters of the program, in one place.

Lengths marked "@ REF" are expressed in pixels at REF_RESOLUTION and are
scaled automatically to the actual image resolution.
"""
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

USE_CHROMA_EDGES = True           # add colour (chroma) edges to the lightness edges
INPUT_SCALE = 1.0                 # downscale every loaded image (simulates a lower-resolution camera)

# -----------------------------------------------------------------------------
# Terminal progress
# -----------------------------------------------------------------------------
HEARTBEAT_S = 10.0        # "still working on ..." message after this many seconds of silence

# -----------------------------------------------------------------------------
# Panel localisation (done on a reduced copy of the image)
# -----------------------------------------------------------------------------
PROC_MAX_SIDE = 1600              # max side of the working image used for localisation
BILATERAL_D = 9
BILATERAL_SIGMA_COLOR = 75
BILATERAL_SIGMA_SPACE = 75
CANNY_SIGMA = 0.33                # Canny thresholds = median * (1 ± sigma)
MORPH_KERNEL_SIZE = (5, 5)
CHROMA_GAIN = 3.0                 # gain applied to chroma (a*b*) for colour edges
CHROMA_CANNY = (20, 40)           # Canny thresholds on the amplified chroma (~7-13 CIE chroma units)
MIN_SEED_RADIUS_RATIO = 0.03      # min radius of the edge-free area (fraction of the short side)
MAX_SEED_CANDIDATES = 8           # edge-free areas tried as panel interior, largest first                 # gain applied to chroma (a*b*) for colour edges

# -----------------------------------------------------------------------------
# Edge search along rays (done at full resolution)
# -----------------------------------------------------------------------------
REF_RESOLUTION = 3000             # reference resolution used to scale the parameters

# -----------------------------------------------------------------------------
# Lens distortion (estimated from the straight lines of the machine, plumb-line method)
# -----------------------------------------------------------------------------
LENS_CORRECTION = True
PLUMB_CANNY = (40, 100)
PLUMB_MIN_LEN_RATIO = 0.25        # min length of the lines used (fraction of the short side)
PLUMB_MAX_BOW_RATIO = 0.03        # max deviation from a straight line (fraction of the length)
PLUMB_MIN_LINES = 6
PLUMB_MIN_IMPROVEMENT = 0.05      # below 5% improvement the distortion is considered negligible


# -----------------------------------------------------------------------------
# Error raised by the computer vision algorithms
# -----------------------------------------------------------------------------
class DetectionError(Exception):
    """Raised when the pipeline cannot find the panel in an image."""

