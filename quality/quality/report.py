"""Terminal reporting and JSON serialization for microscopy image quality assessment.
"""

import json
from typing import Dict, Any


def format_terminal_report(results: Dict[str, Any], metadata: Dict[str, Any] | None = None) -> str:
    """Produce a formatted ASCII table report for display in the terminal."""
    lines = []
    lines.append("=" * 78)
    lines.append("           MICROSCOPY IMAGE QUALITY ASSESSMENT REPORT")
    lines.append("=" * 78)

    if metadata:
        img_info = (
            f"Image: {metadata.get('path', 'unknown')} | "
            f"Size: {metadata.get('width', '?')}x{metadata.get('height', '?')} | "
            f"Mode: {metadata.get('original_mode', '?')} ({metadata.get('bit_depth', '?')}-bit)"
        )
        lines.append(img_info)
        lines.append("-" * 78)

    # Table header
    lines.append(
        f"{'Metric':<22} | {'Raw Value':>12} | {'Sub-score':>10} | {'Weight':>8} | {'Shortfall':>10}"
    )
    lines.append("-" * 78)

    raws = results["raw_metrics"]
    subs = results["subscores"]
    weights = results["weights"]
    shortfalls = results["weighted_shortfalls"]

    metric_display_names = {
        "laplacian_variance": "Laplacian Var",
        "spectral_energy": "Spectral Energy",
        "spectral_slope": "Spectral Slope",
        "edge_width": "Edge Width (px)",
        "snr_db": "SNR (dB)",
        "clipping_fraction": "Clipping Frac",
        "dynamic_range": "Dynamic Range",
        "mean_brightness": "Mean Brightness",
        "rms_contrast": "RMS Contrast",
    }

    # Groupings
    groups = [
        ("Sharpness Group", ["laplacian_variance", "spectral_energy", "spectral_slope", "edge_width"]),
        ("Noise Group", ["snr_db"]),
        ("Exposure & Contrast", ["clipping_fraction", "dynamic_range", "mean_brightness", "rms_contrast"]),
    ]

    for group_title, m_keys in groups:
        lines.append(f"[{group_title}]")
        for k in m_keys:
            raw_val = raws[k]
            # Format raw value
            if abs(raw_val) < 0.01:
                raw_str = f"{raw_val:12.5f}"
            elif abs(raw_val) >= 100:
                raw_str = f"{raw_val:12.1f}"
            else:
                raw_str = f"{raw_val:12.3f}"

            sub_str = f"{subs[k]:10.2f}"
            w_str = f"{weights[k]:8.2f}"
            short_str = f"{shortfalls[k]:10.3f}"
            disp_name = metric_display_names.get(k, k)

            lines.append(f"  {disp_name:<20} | {raw_str} | {sub_str} | {w_str} | {short_str}")

    lines.append("-" * 78)

    # Summary
    score = results["final_score"]
    verdict = results["verdict"]
    limiting_m = metric_display_names.get(results["limiting_metric"], results["limiting_metric"])
    limiting_g = results["limiting_group"].capitalize()

    agg_mode = results.get("aggregation", "default").capitalize()
    lines.append(f"AGGREGATION MODE    : {agg_mode}")
    lines.append(f"FINAL QUALITY SCORE : {score:5.2f} / 10.00")
    lines.append(f"VERDICT             : {verdict.upper()}")
    lines.append(f"LIMITING FACTOR     : {limiting_m} (Group: {limiting_g})")

    rel_sharp = results.get("auxiliary_metrics", {}).get("relative_sharpness")
    if rel_sharp is not None:
        lines.append(f"RELATIVE SHARPNESS  : {rel_sharp:5.2f} (Self-calibrated re-blur differential, diagnostic extra)")

    if results["is_critical_failure"]:
        lines.append("CRITICAL FAILURE    : YES (Score capped at 3.9)")
        for r in results["critical_reasons"]:
            lines.append(f"  - {r}")

    lines.append("=" * 78)
    return "\n".join(lines)


def format_json_report(results: Dict[str, Any], metadata: Dict[str, Any] | None = None) -> str:
    """Serialize full quality results and metadata into formatted JSON."""
    combined = {
        "metadata": metadata or {},
        "quality_assessment": results,
    }
    return json.dumps(combined, indent=2)
