"""Exposure, contrast, and histogram metrics for microscopy image quality assessment."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from pcm_qar import config


def clipping_fraction(
    image: np.ndarray,
    low_thresh: float = config.CLIPPING_LOW_THRESH,
    high_thresh: float = config.CLIPPING_HIGH_THRESH,
) -> Dict[str, float]:
    """Compute fraction of under-exposed (black) and over-exposed (white) clipped pixels."""
    image = np.asarray(image, dtype=np.float64)
    total_pixels = image.size
    if total_pixels == 0:
        return {"total": 0.0, "underexposed": 0.0, "overexposed": 0.0}

    under = np.count_nonzero(image <= low_thresh)
    over = np.count_nonzero(image >= high_thresh)

    frac_under = float(under / total_pixels)
    frac_over = float(over / total_pixels)
    frac_total = float((under + over) / total_pixels)

    return {
        "total": frac_total,
        "underexposed": frac_under,
        "overexposed": frac_over,
    }


def dynamic_range(image: np.ndarray) -> float:
    """Compute effective dynamic range as the span between the 1st and 99th percentiles."""
    image = np.asarray(image, dtype=np.float64)
    p01 = float(np.percentile(image, 1.0))
    p99 = float(np.percentile(image, 99.0))
    return float(max(0.0, p99 - p01))


def rms_contrast(image: np.ndarray) -> float:
    """Compute root-mean-square (RMS) contrast."""
    image = np.asarray(image, dtype=np.float64)
    return float(np.std(image))


def mean_brightness(image: np.ndarray) -> float:
    """Compute mean image luminance in [0.0, 1.0]."""
    image = np.asarray(image, dtype=np.float64)
    return float(np.mean(image))


def compute_all_exposure_metrics(image: np.ndarray) -> Dict[str, Any]:
    """Compute all exposure, contrast, and histogram metrics."""
    clips = clipping_fraction(image)
    return {
        "clipping_fraction": clips["total"],
        "clipping_under": clips["underexposed"],
        "clipping_over": clips["overexposed"],
        "dynamic_range": dynamic_range(image),
        "rms_contrast": rms_contrast(image),
        "mean_brightness": mean_brightness(image),
    }
