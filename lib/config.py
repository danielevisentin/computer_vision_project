"""
All tunable parameters of the program, in one place.

Lengths marked "@ REF" are expressed in pixels at REF_RESOLUTION and are
scaled automatically to the actual image resolution.
"""

import re

import cv2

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

# -----------------------------------------------------------------------------
# Component switches and run options (each one can be switched off to see what it contributes)
# -----------------------------------------------------------------------------
USE_WHITENING = True              # colour whitening with the wood covariance (else plain ΔE)
USE_WOOD_EXIT_TEST = True         # an edge must lead out of the wood colour (rejects grain)
USE_CHROMA_EDGES = True           # add colour (chroma) edges to the lightness edges
USE_RANSAC = True                 # RANSAC inlier selection (else plain least squares on all points)
USE_SUBPIX = True                 # cv2.cornerSubPix refinement of the corners
MAX_CALIB_VIEWS = 0               # use only the first N calibration views (0 = all)
SKIP_PIECE_VIDEOS = False         # ignore the videos in pieces_to_measure (photos only)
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
MAX_SEED_CANDIDATES = 8           # edge-free areas tried as panel interior, largest first

# -----------------------------------------------------------------------------
# Edge search along rays (done at full resolution)
# -----------------------------------------------------------------------------
REF_RESOLUTION = 3000             # reference resolution used to scale the parameters
RAY_HALF_BAND = 3                 # half-width of the band averaged along the edge (px @ REF)
RAY_SIGMA = 1.5                   # Gaussian smoothing along the ray (px @ REF)
STEP_WINDOW = 10                  # window of the step response (px @ REF)
STEP_ABS_MIN = 3.0                # minimum step, in whitened units (~ standard deviations of the wood)
STEP_NOISE_K = 2.5                # threshold = max(STEP_ABS_MIN, K * noise inside the panel)
WHITEN_REG = 0.25                 # regularisation of the colour covariance (ΔE²)
WOOD_EXIT_MIN = 5.0               # an edge is valid only if beyond it the colour is no longer wood:
                                  # whitened distance from the wood colour at least this (and twice
                                  # the inner one). Wood grain does not pass this test.
COARSE_RAYS = 31                  # rays per side, coarse pass
FINE_RAYS = 80                    # rays per side, fine pass
FINE_SPAN = (0.05, 0.95)          # sampled portion of each side (corners excluded)
FINE_WINDOW_RATIO = 0.01          # search half-window around the coarse edge (fraction of diagonal)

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
# Robust line fitting
# -----------------------------------------------------------------------------
RANSAC_ITERS = 300
RANSAC_TOL_PX = 2.0               # inlier tolerance (px @ REF)
MIN_INLIER_RATIO = 0.5
MIN_POINTS_PER_SIDE = 8

# -----------------------------------------------------------------------------
# Sub-pixel corner refinement
# -----------------------------------------------------------------------------
SUBPIX_WIN = (5, 5)
SUBPIX_MAX_SHIFT_PX = 1.0         # beyond this shift the line intersection is kept
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)

# -----------------------------------------------------------------------------
# Quadrilateral validation
# -----------------------------------------------------------------------------
MAX_SIDE_ANGLE_DEG = 15.0         # max allowed rotation of the sides
MIN_AREA_RATIO = 0.005
BORDER_TOLERANCE_PX = 2.0

CORNER_LABELS = ["TL", "TR", "BR", "BL"]
SIDES = ["top", "right", "bottom", "left"]
# Outward direction of each side
OUTWARD = {"top": (0.0, -1.0), "right": (1.0, 0.0), "bottom": (0.0, 1.0), "left": (-1.0, 0.0)}


# -----------------------------------------------------------------------------
# Piece summary: merging the measurements of the same piece
# -----------------------------------------------------------------------------
AGG_MAX_ROTATION_DEG = 8.0     # beyond this the panel is probably held by hand: measurement excluded
AGG_TOL_MM = 8.0               # two measurements belong to the same piece if each side differs less
AGG_TOL_REL = 0.015            #   than max(AGG_TOL_MM, AGG_TOL_REL * side)
AGG_MAX_DELTA_E = 20.0         # and the mean colour differs less than this (CIE76 ΔE)
AGG_OUTLIER_K = 3.0            # outlier rejection: beyond K robust deviations from the median
AGG_MIN_SIGMA_MM = 1.0         # minimum robust deviation used for outlier rejection
AGG_MIN_MEASURES = 2           # below: isolated detection (when it comes from a video)

# -----------------------------------------------------------------------------
# Error raised by the computer vision algorithms
# -----------------------------------------------------------------------------
class DetectionError(Exception):
    """Raised when the pipeline cannot find the panel in an image."""