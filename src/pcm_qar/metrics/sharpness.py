"""Sharpness metrics for microscopy image quality assessment."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from pcm_qar import config
from pcm_qar.metrics.mathutils import (
    convolve2d,
    downsample_block_average,
    laplacian_kernel,
    sobel_kernels,
)


def laplacian_variance(
    image: np.ndarray, target_scale: int = config.LAPLACIAN_TARGET_SCALE
) -> float:
    """Compute normalized Laplacian variance independent of image size."""
    image = np.asarray(image, dtype=np.float64)
    h, w = image.shape
    max_dim = max(h, w)

    if max_dim > target_scale:
        factor = max(1, int(round(max_dim / target_scale)))
        if factor > 1:
            scaled = downsample_block_average(image, factor)
        else:
            scaled = image
    else:
        scaled = image

    k_lap = laplacian_kernel()
    lap = convolve2d(scaled, k_lap, mode="reflect")

    var_lap = float(np.var(lap))
    mean_val = float(np.mean(scaled))
    eps = 1e-10

    norm_var = var_lap / (mean_val ** 2 + eps)
    return float(norm_var)


def _hann_window_2d(h: int, w: int) -> np.ndarray:
    """Generate a separable 2D Hann window."""
    wy = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(h) / max(1, h - 1)))
    wx = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(w) / max(1, w - 1)))
    return np.outer(wy, wx)


def spectral_energy_fraction(
    image: np.ndarray,
    cutoff_nyquist: float = config.SPECTRAL_CUTOFF_NYQUIST,
) -> float:
    """Compute the high-frequency energy fraction of the 2D power spectrum."""
    image = np.asarray(image, dtype=np.float64)
    h, w = image.shape
    mean_val = np.mean(image)
    win = _hann_window_2d(h, w)
    windowed = (image - mean_val) * win

    fft_shifted = np.fft.fftshift(np.fft.fft2(windowed))
    power = np.abs(fft_shifted) ** 2

    cy, cx = h // 2, w // 2
    y_coords = (np.arange(h) - cy) / (h / 2.0)
    x_coords = (np.arange(w) - cx) / (w / 2.0)
    yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")
    radius = np.sqrt(yy ** 2 + xx ** 2)

    non_dc_mask = radius > 1e-5
    total_power = np.sum(power[non_dc_mask])
    if total_power <= 0.0:
        return 0.0

    high_freq_mask = non_dc_mask & (radius >= cutoff_nyquist)
    high_freq_power = np.sum(power[high_freq_mask])

    return float(high_freq_power / total_power)


def spectral_slope(
    image: np.ndarray,
    band: Tuple[float, float] = config.SPECTRAL_SLOPE_BAND,
    num_bins: int = 50,
) -> float:
    """Estimate the decay slope of the radially averaged log-power spectrum."""
    image = np.asarray(image, dtype=np.float64)
    h, w = image.shape
    win = _hann_window_2d(h, w)
    windowed = (image - np.mean(image)) * win

    fft_shifted = np.fft.fftshift(np.fft.fft2(windowed))
    power = np.abs(fft_shifted) ** 2

    cy, cx = h // 2, w // 2
    y_coords = (np.arange(h) - cy) / (h / 2.0)
    x_coords = (np.arange(w) - cx) / (w / 2.0)
    yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")
    radius = np.sqrt(yy ** 2 + xx ** 2)

    f_min, f_max = band
    bins = np.linspace(f_min, f_max, num_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    radial_power = []
    valid_radii = []

    for i in range(num_bins):
        mask = (radius >= bins[i]) & (radius < bins[i + 1])
        if np.any(mask):
            mean_p = float(np.mean(power[mask]))
            if mean_p > 1e-15:
                radial_power.append(mean_p)
                valid_radii.append(bin_centers[i])

    if len(radial_power) < 5:
        return -3.0

    log_freq = np.log(np.array(valid_radii))
    log_p = np.log(np.array(radial_power))

    slope, _ = np.polyfit(log_freq, log_p, deg=1)
    return float(slope)


def _bilinear_interpolate_numpy(
    image: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
) -> np.ndarray:
    """Sample an image at continuous coordinates (y, x) using bilinear interpolation."""
    h, w = image.shape
    x = np.clip(x, 0.0, w - 1.001)
    y = np.clip(y, 0.0, h - 1.001)

    x0 = np.floor(x).astype(np.intp)
    x1 = np.minimum(x0 + 1, w - 1)
    y0 = np.floor(y).astype(np.intp)
    y1 = np.minimum(y0 + 1, h - 1)

    dx = x - x0
    dy = y - y0

    val = (
        (1.0 - dy) * (1.0 - dx) * image[y0, x0]
        + (1.0 - dy) * dx * image[y0, x1]
        + dy * (1.0 - dx) * image[y1, x0]
        + dy * dx * image[y1, x1]
    )
    return val


def edge_width(
    image: np.ndarray,
    percentile: float = config.EDGE_GRADIENT_PERCENTILE,
    radius: int = config.EDGE_PROFILE_RADIUS,
    max_samples: int = 250,
) -> float:
    """Measure edge width as the median 10-90% intensity rise distance across strong edges."""
    image = np.asarray(image, dtype=np.float64)
    h, w = image.shape

    kx, ky = sobel_kernels()
    gx = convolve2d(image, kx, mode="reflect")
    gy = convolve2d(image, ky, mode="reflect")
    g_mag = np.sqrt(gx ** 2 + gy ** 2)

    margin = radius + 2
    if h <= 2 * margin or w <= 2 * margin:
        return 4.0

    inner_mask = np.zeros_like(g_mag, dtype=bool)
    inner_mask[margin : h - margin, margin : w - margin] = True

    thresh = np.percentile(g_mag[inner_mask], percentile)
    edge_y, edge_x = np.nonzero((g_mag >= thresh) & inner_mask)

    if len(edge_y) == 0:
        return 6.0

    if len(edge_y) > max_samples:
        step = max(1, len(edge_y) // max_samples)
        edge_y = edge_y[::step][:max_samples]
        edge_x = edge_x[::step][:max_samples]

    num_samples = len(edge_y)
    nx = gx[edge_y, edge_x]
    ny = gy[edge_y, edge_x]
    mag = np.sqrt(nx ** 2 + ny ** 2) + 1e-12
    nx /= mag
    ny /= mag

    s_steps = np.linspace(-radius, radius, num=2 * radius * 5 + 1)
    widths: List[float] = []

    for i in range(num_samples):
        px = edge_x[i] + s_steps * nx[i]
        py = edge_y[i] + s_steps * ny[i]
        prof = _bilinear_interpolate_numpy(image, py, px)

        if prof[-1] < prof[0]:
            prof = prof[::-1]

        p_min = float(np.min(prof))
        p_max = float(np.max(prof))
        contrast = p_max - p_min
        if contrast < 0.04:
            continue

        t10 = p_min + 0.10 * contrast
        t90 = p_min + 0.90 * contrast

        prof_mono = np.maximum.accumulate(prof)

        if prof_mono[-1] <= t10 or prof_mono[0] >= t90:
            continue

        s10 = float(np.interp(t10, prof_mono, s_steps))
        s90 = float(np.interp(t90, prof_mono, s_steps))

        width = s90 - s10
        if 0.5 <= width <= 2.0 * radius:
            widths.append(width)

    if len(widths) < 5:
        return 4.0

    return float(np.median(widths))


def compute_all_sharpness_metrics(image: np.ndarray) -> dict[str, float]:
    """Compute all four raw sharpness metrics for an image."""
    return {
        "laplacian_variance": laplacian_variance(image),
        "spectral_energy": spectral_energy_fraction(image),
        "spectral_slope": spectral_slope(image),
        "edge_width": edge_width(image),
    }
