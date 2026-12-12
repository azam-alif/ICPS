"""Configuration constants for pcm-qar."""

from typing import Dict, Tuple

# Global seed
SEED = 42

# Image loading & preprocessing
BORDER_CROP_FRACTION = 0.02
MIN_IMAGE_DIM = 64
IMAGE_EXTENSIONS: Tuple[str, ...] = (".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg")

# Sharpness analysis parameters
LAPLACIAN_TARGET_SCALE = 512
SPECTRAL_CUTOFF_NYQUIST = 0.25
SPECTRAL_SLOPE_BAND = (0.05, 0.45)
EDGE_GRADIENT_PERCENTILE = 92.0
EDGE_PROFILE_RADIUS = 7
RELATIVE_SHARPNESS_SIGMA = 1.5

# Noise analysis parameters
NOISE_PATCH_SIZE = 16
NOISE_FLAT_PERCENTILE = 20.0

# Exposure analysis parameters
CLIPPING_LOW_THRESH = 0.005
CLIPPING_HIGH_THRESH = 0.995

# Fixed metric order and directions ("H" = higher is better, "L" = lower is better)
METRIC_NAMES: Tuple[str, ...] = (
    "laplacian_variance",
    "spectral_energy",
    "spectral_slope",
    "edge_width",
    "snr_db",
    "clipping_fraction",
    "dynamic_range",
    "mean_brightness",
    "rms_contrast",
)

DIRECTIONS: Dict[str, str] = {
    "laplacian_variance": "H",
    "spectral_energy": "H",
    "spectral_slope": "H",
    "edge_width": "L",
    "snr_db": "H",
    "clipping_fraction": "L",
    "dynamic_range": "H",
    "mean_brightness": "H",
    "rms_contrast": "H",
}

# Scoring & calibration defaults
DEFAULT_THRESHOLD = 7.0
RATING_MAX = 10.0
RIDGE_LAMBDA = 0.01
MIN_CALIBRATION_IMAGES = 9
RECOMMENDED_CALIBRATION_IMAGES = 10

# DeBCR restoration constants
PATCH_SIZE = 128
DEBCR_WEIGHTS_URL = (
    "https://zenodo.org/api/records/15575890/files/LM_CARE_S.mediterranea_DeBCR.zip/content"
)
DEBCR_WEIGHTS_SHA256 = (
    "22ad85546a8b35d549fbce1e7c2cae65ebd684ba65d358fcefdfea3587351c78"
)
