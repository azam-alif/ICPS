"""Sharpness metrics for microscopy image quality assessment.

Implements four complementary physical and spectral sharpness metrics:
1. Normalized Laplacian variance (scale-invariant spatial second-derivative energy)
2. High-frequency spectral energy fraction (2D FFT power above Nyquist cutoff)
3. Radial power spectrum slope (decay rate of log-power vs log-frequency)
4. Edge 10-90% rise distance (spatial profile width along gradient normal)

Strictly NumPy only; no SciPy or OpenCV.
"""

from typing import Tuple, List
import numpy as np

import config
from quality.mathutils import (
    convolve2d,
    downsample_block_average,
    laplacian_kernel,
    sobel_kernels,
)


def laplacian_variance(image: np.ndarray, target_scale: int = config.LAPLACIAN_TARGET_SCALE) -> float:
    """Compute normalized Laplacian variance independent of image size.

    The image is downsampled by integer block averaging to a canonical scale
    (target_scale) to ensure scale-invariance across different camera resolutions.
    The variance is normalized by the squared mean intensity to ensure invariance
    to overall illumination level.

    Equation:
        L = convolve2d(I_down, K_laplacian)
        var_L = (1 / N) * sum((L - mean(L))^2)
        score_lap = var_L / (mean(I_down)^2 + eps)
    """
    image = np.asarray(image, dtype=np.float64)
    h, w = image.shape
    max_dim = max(h, w)

    # Downsample by integer block averaging to canonical analysis scale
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

    # Illumination-normalized variance: Var(L) / (Mean(I)^2)
    norm_var = var_lap / (mean_val ** 2 + eps)
    return float(norm_var)


def _hann_window_2d(h: int, w: int) -> np.ndarray:
    """Generate a separable 2D Hann window.

    Equation:
        w_y[n] = 0.5 * (1 - cos(2*pi*n / (H - 1)))
        w_x[m] = 0.5 * (1 - cos(2*pi*m / (W - 1)))
        W[n, m] = w_y[n] * w_x[m]
    """
    wy = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(h) / max(1, h - 1)))
    wx = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(w) / max(1, w - 1)))
    return np.outer(wy, wx)


def spectral_energy_fraction(
    image: np.ndarray,
    cutoff_nyquist: float = config.SPECTRAL_CUTOFF_NYQUIST,
) -> float:
    """Compute the high-frequency energy fraction of the 2D power spectrum.

    A 2D Hann window suppresses boundary discontinuity leakage. The 2D power
    spectrum is computed via FFT. The fraction of energy above the normalized
    Nyquist cutoff radius is returned, excluding the zero-frequency DC component.

    Equation:
        I_win = (I - mean(I)) * W_hann
        P(u, v) = |FFT2(I_win)|^2
        r(u, v) = sqrt((u / (H/2))^2 + (v / (W/2))^2)
        fraction = sum_{r >= cutoff} P(u, v) / sum_{r > 0} P(u, v)
    """
    image = np.asarray(image, dtype=np.float64)
    h, w = image.shape
    mean_val = np.mean(image)
    win = _hann_window_2d(h, w)
    windowed = (image - mean_val) * win

    # 2D FFT shifted so DC is at the center
    fft_shifted = np.fft.fftshift(np.fft.fft2(windowed))
    power = np.abs(fft_shifted) ** 2

    # Radial normalized frequency grid relative to Nyquist (H/2, W/2)
    cy, cx = h // 2, w // 2
    y_coords = (np.arange(h) - cy) / (h / 2.0)
    x_coords = (np.arange(w) - cx) / (w / 2.0)
    yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")
    radius = np.sqrt(yy ** 2 + xx ** 2)

    # Exclude DC component (radius > 0)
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
    """Estimate the decay slope of the radially averaged log-power spectrum.

    Natural images follow power-law spectral decay P(f) ~ f^gamma.
    Blur attenuates high frequencies, steepening the negative slope gamma.

    Equation:
        P_radial(f_k) = mean_{f in [f_k, f_k + df]} P(u, v)
        log(P_radial) = gamma * log(f) + c  (fit via linear regression over band)
    """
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
        return -3.0  # Fallback default slope

    log_freq = np.log(np.array(valid_radii))
    log_p = np.log(np.array(radial_power))

    # Linear regression fit: log_p = slope * log_freq + intercept
    slope, _ = np.polyfit(log_freq, log_p, deg=1)
    return float(slope)


def _bilinear_interpolate_numpy(
    image: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
) -> np.ndarray:
    """Sample an image at continuous coordinates (y, x) using bilinear interpolation.

    Equation:
        I(y, x) = (1-dy)(1-dx)*I[y0, x0] + (1-dy)*dx*I[y0, x1]
                + dy*(1-dx)*I[y1, x0] + dy*dx*I[y1, x1]
    """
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
    """Measure edge width as the median 10-90% intensity rise distance across strong edges.

    Identifies edge pixels in the top gradient percentile. Along each gradient normal,
    samples 1D intensity profiles via bilinear interpolation. Measures the physical
    distance between the 10% and 90% threshold crossings. Robust median avoids halo bias.

    Equation:
        rise_distance = s(I = I_10 + 0.90*(I_90 - I_10)) - s(I = I_10 + 0.10*(I_90 - I_10))
        edge_width = median(rise_distances)
    """
    image = np.asarray(image, dtype=np.float64)
    h, w = image.shape

    kx, ky = sobel_kernels()
    gx = convolve2d(image, kx, mode="reflect")
    gy = convolve2d(image, ky, mode="reflect")
    g_mag = np.sqrt(gx ** 2 + gy ** 2)

    # Exclude boundary margins where profile sampling would exceed image bounds
    margin = radius + 2
    if h <= 2 * margin or w <= 2 * margin:
        return 4.0

    inner_mask = np.zeros_like(g_mag, dtype=bool)
    inner_mask[margin : h - margin, margin : w - margin] = True

    thresh = np.percentile(g_mag[inner_mask], percentile)
    edge_y, edge_x = np.nonzero((g_mag >= thresh) & inner_mask)

    if len(edge_y) == 0:
        return 6.0

    # Subsample edge points deterministically for performance and uniformity
    if len(edge_y) > max_samples:
        step = max(1, len(edge_y) // max_samples)
        edge_y = edge_y[::step][:max_samples]
        edge_x = edge_x[::step][:max_samples]

    num_samples = len(edge_y)
    # Unit normal vector along gradient direction
    nx = gx[edge_y, edge_x]
    ny = gy[edge_y, edge_x]
    mag = np.sqrt(nx ** 2 + ny ** 2) + 1e-12
    nx /= mag
    ny /= mag

    # 1D evaluation coordinates along profile normal
    s_steps = np.linspace(-radius, radius, num=2 * radius * 5 + 1)
    widths: List[float] = []

    for i in range(num_samples):
        px = edge_x[i] + s_steps * nx[i]
        py = edge_y[i] + s_steps * ny[i]
        prof = _bilinear_interpolate_numpy(image, py, px)

        # Ensure profile increases from left (s < 0) to right (s > 0)
        if prof[-1] < prof[0]:
            prof = prof[::-1]

        p_min = float(np.min(prof))
        p_max = float(np.max(prof))
        contrast = p_max - p_min
        if contrast < 0.04:
            continue  # Insufficient contrast for reliable rise measurement

        t10 = p_min + 0.10 * contrast
        t90 = p_min + 0.90 * contrast

        # Monotonize profile cumulatively for unambiguous crossing interpolation
        # Using cumulative maximum to ensure monotonic traversal
        prof_mono = np.maximum.accumulate(prof)

        # Interpolate spatial position s corresponding to t10 and t90
        if prof_mono[-1] <= t10 or prof_mono[0] >= t90:
            continue

        s10 = float(np.interp(t10, prof_mono, s_steps))
        s90 = float(np.interp(t90, prof_mono, s_steps))

        width = s90 - s10
        if 0.5 <= width <= 2.0 * radius:
            widths.append(width)

    if len(widths) < 5:
        return 4.0  # Fallback median width

    return float(np.median(widths))


def relative_sharpness(
    image: np.ndarray,
    reblur_sigma: float = config.RELATIVE_SHARPNESS_SIGMA,
) -> dict[str, float]:
    """Compute relative sharpness via differential re-blur degradation.

    Measures the fractional drop in high-frequency energy when the image is
    perturbed by a known calibrated Gaussian PSF (reblur_sigma).
    Sharp images contain high-frequency structures that drop significantly under re-blur,
    while already blurred images undergo minimal relative change.

    Equation:
        M_orig = laplacian_variance(I)
        M_blur = laplacian_variance(Gaussian_blur(I, sigma))
        R_drop = clip(1.0 - M_blur / (M_orig + eps), 0.0, 1.0)
    """
    from quality.mathutils import gaussian_blur

    image = np.asarray(image, dtype=np.float64)
    eps = 1e-12

    # Laplacian drop
    m_lap_orig = laplacian_variance(image)
    reblurred = gaussian_blur(image, sigma=reblur_sigma)
    m_lap_blur = laplacian_variance(reblurred)
    r_drop_lap = float(np.clip(1.0 - m_lap_blur / (m_lap_orig + eps), 0.0, 1.0))

    # Spectral energy drop
    m_spec_orig = spectral_energy_fraction(image)
    m_spec_blur = spectral_energy_fraction(reblurred)
    r_drop_spec = float(np.clip(1.0 - m_spec_blur / (m_spec_orig + eps), 0.0, 1.0))

    return {
        "relative_sharpness": r_drop_lap,
        "laplacian_drop_ratio": r_drop_lap,
        "spectral_drop_ratio": r_drop_spec,
        "reblur_sigma": reblur_sigma,
    }


def compute_all_sharpness_metrics(image: np.ndarray) -> dict[str, float]:
    """Compute all four raw sharpness metrics for an image."""
    return {
        "laplacian_variance": laplacian_variance(image),
        "spectral_energy": spectral_energy_fraction(image),
        "spectral_slope": spectral_slope(image),
        "edge_width": edge_width(image),
    }
