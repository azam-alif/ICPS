"""Scoring module: min-max normalisation and weighted linear quality score."""

from __future__ import annotations

from typing import Mapping, Union

import numpy as np

from pcm_qar.weights import Calibration


def normalise(
    features: Union[Mapping[str, float], np.ndarray],
    calibration: Calibration,
) -> np.ndarray:
    """Normalise raw features to [0, 1] using calibration min/max and directions.

    - Higher-is-better ("H"): (x - min) / (max - min)
    - Lower-is-better ("L"):  1 - (x - min) / (max - min)
    - Constant metric (max == min): 0.5
    - Result is clipped to [0.0, 1.0].
    """
    if isinstance(features, Mapping):
        vec = np.array(
            [float(features[name]) for name in calibration.metric_names],
            dtype=np.float64,
        )
    else:
        vec = np.asarray(features, dtype=np.float64)
        if vec.shape != (len(calibration.metric_names),):
            raise ValueError(
                f"Expected feature vector of shape ({len(calibration.metric_names)},), "
                f"got {vec.shape}."
            )

    out = np.empty(len(calibration.metric_names), dtype=np.float64)
    for i, (val, lo, hi, direction) in enumerate(
        zip(vec, calibration.mins, calibration.maxs, calibration.directions)
    ):
        span = hi - lo
        if span <= 0.0:
            out[i] = 0.5
        else:
            norm_val = (val - lo) / span
            if direction == "L":
                norm_val = 1.0 - norm_val
            out[i] = float(np.clip(norm_val, 0.0, 1.0))
    return out


def score(
    features: Union[Mapping[str, float], np.ndarray],
    calibration: Calibration,
) -> float:
    """Compute quality score Q = rating_max * (w . f) in [0, rating_max]."""
    f = normalise(features, calibration)
    w = np.asarray(calibration.weights, dtype=np.float64)
    q = float(calibration.rating_max * np.dot(w, f))
    return float(np.clip(q, 0.0, calibration.rating_max))
