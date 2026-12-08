"""Configuration parameters for microscopy image quality assessment.

All tunable parameters (anchors, weights, thresholds, analysis constants)
live in this file. Calibration modifies only this file.
"""

# Global seed for reproducible random operations
SEED = 42

# Preprocessing parameters
BORDER_CROP_FRACTION = 0.02  # Border fraction cropped (removes edge artifacts)
MIN_IMAGE_DIM = 64           # Minimum width and height allowed

# Sharpness analysis parameters
LAPLACIAN_TARGET_SCALE = 512       # Longest dimension for scale-invariant Laplacian
SPECTRAL_CUTOFF_NYQUIST = 0.25     # High-frequency cutoff as fraction of Nyquist
SPECTRAL_SLOPE_BAND = (0.05, 0.45) # Radial frequency band [f_min, f_max] for slope fitting
EDGE_GRADIENT_PERCENTILE = 92.0    # Top percentile of gradient magnitude for edges
EDGE_PROFILE_RADIUS = 7            # Profile half-width in pixels (total 2r+1)
RELATIVE_SHARPNESS_SIGMA = 1.5     # Re-blur Gaussian sigma for diagnostic metric

# Noise analysis parameters
NOISE_PATCH_SIZE = 16              # Patch size for local noise estimation
NOISE_FLAT_PERCENTILE = 20.0       # Bottom percentile of gradient for flat regions

# Exposure analysis parameters
CLIPPING_LOW_THRESH = 0.005        # Intensities <= this are black clipped
CLIPPING_HIGH_THRESH = 0.995       # Intensities >= this are white clipped

# Design-default weights (version 1 prior, must sum to 1.0)
DEFAULT_WEIGHTS = {
    'laplacian_variance': 0.1,
    'spectral_energy': 0.15,
    'spectral_slope': 0.05,
    'edge_width': 0.15,
    'snr_db': 0.25,
    'clipping_fraction': 0.1,
    'dynamic_range': 0.1,
    'mean_brightness': 0.05,
    'rms_contrast': 0.05,
}

# ---------------------------------------------------------------------------
# Aggregation weights for the weighted geometric mean
#   Q = 10 * prod_i max(s_i, GEOMETRIC_EPSILON) ^ w_i   (see quality/scoring.py)
# Weights are non-negative and sum to 1.0.
#
# DEFAULT_WEIGHTS:  design-default (version 1 prior), kept as the
#                   regularization center for calibration.
# WEIGHTS:          optimized coefficients, re-calibrated against the human
#                   ratings in ratings.csv (images 1.bmp-10.bmp) with
#                   calibrate.py. See CALIBRATION_REPORT.md for the full
#                   calibration record (method, loss, errors, limitations).
#                   ratings.csv is used ONLY during calibration; normal
#                   scoring reads only these weights.
# ---------------------------------------------------------------------------
# Calibrated weights optimized 2026-12-08 against ratings.csv
# (constrained ridge-regularized fit on the probability simplex,
#  lambda = 5.0 selected by leave-one-out cross-validation).
# Training:  MSE = 1.1133, RMSE = 1.0551, MAE = 0.8325, Spearman rho = +0.90
# LOO-CV:    MSE = 1.4398, RMSE = 1.2000, MAE = 0.9402, Spearman rho = +0.24
# Nested LOO-CV: MSE = 2.2188, RMSE = 1.4896, MAE = 1.2148
# Original (pre-calibration) coefficients are listed below for comparison.
WEIGHTS = {
    'laplacian_variance': 0.07811857702118186,
    'spectral_energy': 0.15348636273346478,
    'spectral_slope': 0.07103103799187437,
    'edge_width': 0.1949467461360225,
    'snr_db': 0.2233032834478914,
    'clipping_fraction': 0.1288450496134122,
    'dynamic_range': 0.07015230771015205,
    'mean_brightness': 0.04503169588485762,
    'rms_contrast': 0.03508493946114333,
}

# Original coefficients shipped with the implementation (pre-calibration).
# Retained for reference and comparison (sum to 1.0).
ORIGINAL_WEIGHTS = {
    'laplacian_variance': 0.10974210605078066,
    'spectral_energy': 0.15713074275452685,
    'spectral_slope': 0.07467451489000848,
    'edge_width': 0.05003242380406045,
    'snr_db': 0.24053474335312022,
    'clipping_fraction': 0.13248865166857882,
    'dynamic_range': 0.10974210605078066,
    'mean_brightness': 0.050980196538135396,
    'rms_contrast': 0.0746745148900085,
}

# Design-default anchors (version 1 prior; kept for the regularization center).
DEFAULT_ANCHORS = {
    'laplacian_variance': {
      'bad': 0.0005,
      'good': 0.015,
      'direction': 'higher_is_better',
  },
    'spectral_energy': {
      'bad': 0.005,
      'good': 0.08,
      'direction': 'higher_is_better',
  },
    'spectral_slope': {
      'bad': -4.2,
      'good': -2.2,
      'direction': 'higher_is_better',
  },
    'edge_width': {
      'bad': 5.5,
      'good': 1.8,
      'direction': 'lower_is_better',
  },
    'snr_db': {
      'bad': 12.0,
      'good': 32.0,
      'direction': 'higher_is_better',
  },
    'clipping_fraction': {
      'bad': 0.05,
      'good': 0.001,
      'direction': 'lower_is_better',
  },
    'dynamic_range': {
      'bad': 0.2,
      'good': 0.7,
      'direction': 'higher_is_better',
  },
    'mean_brightness': {
      'target': 0.5,
      'half_width': 0.35,
      'direction': 'two_sided',
  },
    'rms_contrast': {
      'bad': 0.04,
      'good': 0.18,
      'direction': 'higher_is_better',
  },
}

# Calibrated anchors (Phase 4, fitted to ratings.csv).
# Sub-score mapping s_i in [0, 1]:
#   higher_is_better: s = clip((m - a) / (b - a), 0, 1)
#   lower_is_better:  s = clip((a - m) / (a - b), 0, 1)
#   two_sided:        s = clip(1 - |m - target| / half_width, 0, 1)
CALIBRATED_ANCHORS = {
    'laplacian_variance': {
      'bad': 0.0008,
      'good': 0.028169964305031284,
      'direction': 'higher_is_better',
  },
    'spectral_energy': {
      'bad': 0.005,
      'good': 0.008055077545515398,
      'direction': 'higher_is_better',
  },
    'spectral_slope': {
      'bad': -5.314319255224632,
      'good': -4.0517178138042995,
      'direction': 'higher_is_better',
  },
    'edge_width': {
      'bad': 9.5,
      'good': 7.463526285850797,
      'direction': 'lower_is_better',
  },
    'snr_db': {
      'bad': 10.615646907902825,
      'good': 41.181305944247526,
      'direction': 'higher_is_better',
  },
    'clipping_fraction': {
      'bad': 0.05,
      'good': 0.01982608161189927,
      'direction': 'lower_is_better',
  },
    'dynamic_range': {
      'bad': 0.12338211384261169,
      'good': 0.34954734720584163,
      'direction': 'higher_is_better',
  },
    'mean_brightness': {
      'target': 0.2720662466374117,
      'half_width': 0.6035826118054033,
      'direction': 'two_sided',
  },
    'rms_contrast': {
      'bad': 0.019057356591437816,
      'good': 0.06,
      'direction': 'higher_is_better',
  },
}
ANCHORS = dict(CALIBRATED_ANCHORS)

# Critical failure thresholds
CRITICAL_CLIPPING_FRACTION = 0.15  # Cap if more than this fraction clipped
CRITICAL_SNR_DB = 6.0             # Cap if SNR below this value (dB)
CRITICAL_SCORE_CAP = 3.9

# Verdict boundaries
VERDICT_GOOD = 7.0
VERDICT_BORDERLINE = 4.0

# Aggregation mode: "arithmetic" (10 * sum_i w_i s_i)
#                or "geometric"  (10 * prod_i max(s_i, eps) ** w_i)
# Quality is a conjunction of conditions: one bad property should pull the
# whole score down, which motivates the geometric option.
AGGREGATION = 'geometric'
GEOMETRIC_EPSILON = 0.05

# Calibration hyper-parameters (Phase 4, experiments/calibrate.py)
CALIB_LAMBDA_ORDER = 50.0
CALIB_LAMBDA_MONO = 5.0
CALIB_LAMBDA_REG = 1.0
CALIB_LAMBDA_MAX = 10.0
CALIB_MAX_EVALS = 3000
CALIB_ANCHOR_MARGIN_FRAC = 0.25
CALIB_N_CANDIDATES = 13
CALIB_N_RESTARTS = 4

# Degradation severity grid (Phase 5 validation). Level 0 = original image.
# Gaussian blur sigma in pixels; aberration amplitude in waves; sensor noise
# standard deviation as a fraction of full range; exposure severity in [0, 1]
# (overexposure gain/offset or underexposure attenuation are derived from it).
SEVERITY_LEVELS = [0, 1, 2, 3, 4, 5]
GAUSSIAN_BLUR_SIGMA_GRID = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
ABERRATION_WAVES_GRID = [0.0, 0.05, 0.15, 0.35, 0.65, 1.0]
SENSOR_NOISE_SIGMA_GRID = [0.0, 0.01, 0.03, 0.07, 0.15, 0.25]
EXPOSURE_SEVERITY_GRID = [0.0, 0.1, 0.25, 0.45, 0.7, 1.0]
EXPOSURE_MAX_CLIP_TARGET = 0.9
