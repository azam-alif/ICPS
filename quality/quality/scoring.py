"""Scoring system and empirical quality formula.

Computes sub-scores s_i in [0, 1] from raw metrics via monotone anchor ramps,
combines them via weighted summation into a final score Q in [0, 10],
applies critical-failure gating, determines the categorical verdict,
and identifies the limiting factor and weakest property group.

Strictly NumPy and standard library only.
"""

from typing import Dict, Any, Tuple
import numpy as np

import config
from quality.sharpness import compute_all_sharpness_metrics, relative_sharpness as compute_relative_sharpness_metric
from quality.noise import compute_all_noise_metrics
from quality.exposure import compute_all_exposure_metrics


def compute_subscore(metric_name: str, raw_value: float, anchors: Dict[str, Any] | None = None) -> float:
    """Map a raw metric value to a normalized sub-score in [0.0, 1.0].

    Uses a clipped linear ramp with bad anchor 'a' and good anchor 'b':
    - Higher is better:
        s = clip((m - a) / (b - a), 0, 1)
    - Lower is better:
        s = clip((a - m) / (a - b), 0, 1)
    - Two-sided target:
        s = clip(1 - |m - target| / half_width, 0, 1)
    """
    if anchors is None:
        anchors = config.ANCHORS

    anchor = anchors.get(metric_name)
    if anchor is None:
        return 0.5

    direction = anchor.get("direction", "higher_is_better")

    if direction == "higher_is_better":
        a = anchor["bad"]
        b = anchor["good"]
        if b == a:
            return 1.0 if raw_value >= b else 0.0
        s = (raw_value - a) / (b - a)
        return float(np.clip(s, 0.0, 1.0))

    elif direction == "lower_is_better":
        a = anchor["bad"]   # higher bad value
        b = anchor["good"]  # lower good value
        if a == b:
            return 1.0 if raw_value <= b else 0.0
        s = (a - raw_value) / (a - b)
        return float(np.clip(s, 0.0, 1.0))

    elif direction == "two_sided":
        target = anchor["target"]
        half_width = anchor["half_width"]
        if half_width <= 0.0:
            return 1.0 if raw_value == target else 0.0
        s = 1.0 - abs(raw_value - target) / half_width
        return float(np.clip(s, 0.0, 1.0))

    return 0.5


def evaluate_image_quality(
    image: np.ndarray,
    weights: Dict[str, float] | None = None,
    anchors: Dict[str, Any] | None = None,
    aggregation: str | None = None,
    eps_floor: float | None = None,
) -> Dict[str, Any]:
    """Compute all raw metrics, sub-scores, final score, verdict, and limiting factor.

    Aggregation modes:
    - "arithmetic":
        Q_raw = 10 * sum_i (w_i * s_i)
    - "geometric":
        Q_raw = 10 * prod_i (max(s_i, eps) ** w_i)
        Reason: Quality is a conjunction of conditions (an image must be sharp,
        properly exposed, and low-noise simultaneously). One bad property should
        be able to pull down the entire composite score.

    If critical failure triggered (severe clipping or SNR):
        Q = min(Q_raw, CRITICAL_SCORE_CAP)
    """
    if weights is None:
        weights = config.WEIGHTS
    if anchors is None:
        anchors = config.ANCHORS
    if aggregation is None:
        aggregation = getattr(config, "AGGREGATION", "geometric")
    if eps_floor is None:
        eps_floor = getattr(config, "GEOMETRIC_EPSILON", 0.05)

    # 1. Compute raw physical and spectral metrics
    sharp_raw = compute_all_sharpness_metrics(image)
    noise_raw = compute_all_noise_metrics(image)
    expo_raw = compute_all_exposure_metrics(image)
    rel_sharp = compute_relative_sharpness_metric(image)

    raw_metrics = {
        "laplacian_variance": sharp_raw["laplacian_variance"],
        "spectral_energy": sharp_raw["spectral_energy"],
        "spectral_slope": sharp_raw["spectral_slope"],
        "edge_width": sharp_raw["edge_width"],
        "snr_db": noise_raw["snr_db"],
        "clipping_fraction": expo_raw["clipping_fraction"],
        "dynamic_range": expo_raw["dynamic_range"],
        "mean_brightness": expo_raw["mean_brightness"],
        "rms_contrast": expo_raw["rms_contrast"],
    }

    # Additional diagnostic metadata
    auxiliary_metrics = {
        "relative_sharpness": rel_sharp["relative_sharpness"],
        "relative_drop_laplacian": rel_sharp["laplacian_drop_ratio"],
        "relative_drop_spectral": rel_sharp["spectral_drop_ratio"],
        "noise_sigma": noise_raw["sigma"],
        "immerkaer_sigma": noise_raw["immerkaer_sigma"],
        "flat_region_sigma": noise_raw["flat_region_sigma"],
        "signal_level": noise_raw["signal_level"],
        "clipping_under": expo_raw["clipping_under"],
        "clipping_over": expo_raw["clipping_over"],
    }

    # 2. Map raw metrics to sub-scores s_i in [0, 1]
    subscores = {k: compute_subscore(k, v, anchors) for k, v in raw_metrics.items()}

    # Group associations
    groups = {
        "sharpness": ["laplacian_variance", "spectral_energy", "spectral_slope", "edge_width"],
        "noise": ["snr_db"],
        "exposure": ["clipping_fraction", "dynamic_range", "mean_brightness", "rms_contrast"],
    }

    # 3. Calculate aggregation and shortfalls
    total_weight = sum(weights.values())
    w_norm = {k: v / total_weight for k, v in weights.items()}

    # Weighted shortfalls quantify how much each metric detracts from perfection
    weighted_shortfalls = {k: w_norm[k] * (1.0 - subscores[k]) for k in raw_metrics}

    if aggregation == "geometric":
        # Weighted geometric mean: Q = 10 * prod_i (max(s_i, eps) ** w_i)
        log_q = sum(w_norm[k] * np.log(max(subscores[k], eps_floor)) for k in raw_metrics)
        raw_score = 10.0 * float(np.exp(log_q))
        weighted_contributions = {k: w_norm[k] * max(subscores[k], eps_floor) for k in raw_metrics}
    else:
        # Weighted arithmetic mean: Q = 10 * sum_i (w_i * s_i)
        weighted_contributions = {k: w_norm[k] * subscores[k] for k in raw_metrics}
        raw_score = 10.0 * sum(weighted_contributions.values())

    # Group sub-scores and shortfalls
    group_scores = {}
    group_shortfalls = {}
    for g_name, g_keys in groups.items():
        g_w = sum(w_norm[k] for k in g_keys)
        if g_w > 0:
            if aggregation == "geometric":
                g_log = sum((w_norm[k] / g_w) * np.log(max(subscores[k], eps_floor)) for k in g_keys)
                group_scores[g_name] = float(np.exp(g_log))
            else:
                group_scores[g_name] = sum(weighted_contributions[k] for k in g_keys) / g_w
            group_shortfalls[g_name] = sum(weighted_shortfalls[k] for k in g_keys)
        else:
            group_scores[g_name] = 1.0
            group_shortfalls[g_name] = 0.0

    # 4. Critical failure check
    critical_failure_reasons = []
    if raw_metrics["clipping_fraction"] > config.CRITICAL_CLIPPING_FRACTION:
        critical_failure_reasons.append(
            f"Excessive clipping: {raw_metrics['clipping_fraction']:.2%} > {config.CRITICAL_CLIPPING_FRACTION:.2%}"
        )
    if raw_metrics["snr_db"] < config.CRITICAL_SNR_DB:
        critical_failure_reasons.append(
            f"Critically low SNR: {raw_metrics['snr_db']:.2f} dB < {config.CRITICAL_SNR_DB:.2f} dB"
        )

    is_critical_failure = len(critical_failure_reasons) > 0
    if is_critical_failure:
        final_score = min(raw_score, config.CRITICAL_SCORE_CAP)
    else:
        final_score = raw_score

    # 5. Verdict
    if final_score >= config.VERDICT_GOOD:
        verdict = "Good"
    elif final_score >= config.VERDICT_BORDERLINE:
        verdict = "Borderline"
    else:
        verdict = "Bad"

    # 6. Limiting factor (maximum weighted shortfall)
    limiting_metric = max(weighted_shortfalls, key=weighted_shortfalls.get)
    limiting_group = max(group_shortfalls, key=group_shortfalls.get)

    return {
        "final_score": float(np.round(final_score, 3)),
        "raw_score_uncapped": float(np.round(raw_score, 3)),
        "aggregation": aggregation,
        "verdict": verdict,
        "is_critical_failure": is_critical_failure,
        "critical_reasons": critical_failure_reasons,
        "limiting_metric": limiting_metric,
        "limiting_group": limiting_group,
        "raw_metrics": raw_metrics,
        "subscores": subscores,
        "weights": w_norm,
        "weighted_shortfalls": weighted_shortfalls,
        "group_scores": group_scores,
        "group_shortfalls": group_shortfalls,
        "auxiliary_metrics": auxiliary_metrics,
    }
