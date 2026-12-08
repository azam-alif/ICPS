"""Noise estimation metrics for microscopy images.

Implements:
1. Immerkaer fast noise variance estimation (CVIU 1996)
2. Robust patch-based flat-region high-pass residual estimation
3. Signal-to-Noise Ratio (SNR in dB) based on 5th-95th percentile dynamic range

Strictly NumPy only; no SciPy.
"""

from typing import Tuple, Dict, Any
import numpy as np

import config
from quality.mathutils import convolve2d, immerkaer_kernel, sobel_kernels, gaussian_blur


def immerkaer_sigma(image: np.ndarray) -> float:
    """Estimate noise standard deviation sigma using Immerkaer's 3x3 filter.

    Reference:
        J. Immerkaer, "Fast Noise Variance Estimation",
        Computer Vision and Image Understanding, Vol. 64, No. 2, 1996, pp. 300-302.

    Equation:
        K = [[ 1, -2,  1],
             [-2,  4, -2],
             [ 1, -2,  1]]
        sigma = sqrt(pi / 2) / (6 * (W - 2) * (H - 2)) * sum_{x=1}^{W-2} sum_{y=1}^{H-2} |(I * K)[y, x]|
    """
    image = np.asarray(image, dtype=np.float64)
    h, w = image.shape
    if h < 5 or w < 5:
        return 0.0

    k_imm = immerkaer_kernel()
    # Convolve with valid interior only
    conv = convolve2d(image, k_imm, mode="reflect")
    # Take interior points to match theoretical boundary conditions
    conv_interior = conv[1 : h - 1, 1 : w - 1]

    factor = np.sqrt(np.pi / 2.0) / (6.0 * (w - 2) * (h - 2))
    sigma = factor * np.sum(np.abs(conv_interior))
    return float(max(1e-7, sigma))


def flat_region_sigma(
    image: np.ndarray,
    patch_size: int = config.NOISE_PATCH_SIZE,
    flat_percentile: float = config.NOISE_FLAT_PERCENTILE,
) -> float:
    """Estimate noise standard deviation inside the flattest background patches.

    Divides the image into non-overlapping patches. Evaluates mean gradient magnitude
    in each patch to identify the bottom flat_percentile (flat background regions).
    In these flat patches, the standard deviation of high-pass residuals
    (I - Gaussian_blur(I, sigma=1.0)) isolates sensor noise from specimen structure.

    Equation:
        R_patch = I_patch - G_blur(I_patch, sigma=1.0)
        sigma_patch = 1.4826 * median(|R_patch - median(R_patch)|)  (MAD estimator)
        sigma = median(sigma_patch for patch in flat_patches)
    """
    image = np.asarray(image, dtype=np.float64)
    h, w = image.shape

    kx, ky = sobel_kernels()
    gx = convolve2d(image, kx, mode="reflect")
    gy = convolve2d(image, ky, mode="reflect")
    g_mag = np.sqrt(gx ** 2 + gy ** 2)

    # High-pass residual: subtract low-frequency structural illumination
    low_pass = gaussian_blur(image, sigma=1.0)
    residual = image - low_pass

    n_patches_y = h // patch_size
    n_patches_x = w // patch_size

    if n_patches_y < 2 or n_patches_x < 2:
        # Fallback to global MAD of high-pass residual
        mad = np.median(np.abs(residual - np.median(residual)))
        return float(max(1e-7, 1.4826 * mad))

    patch_grads = []
    patch_sigmas = []

    for iy in range(n_patches_y):
        y0 = iy * patch_size
        y1 = y0 + patch_size
        for ix in range(n_patches_x):
            x0 = ix * patch_size
            x1 = x0 + patch_size

            p_grad = np.mean(g_mag[y0:y1, x0:x1])
            p_res = residual[y0:y1, x0:x1]

            # Median Absolute Deviation (MAD) of the patch residual
            med = np.median(p_res)
            mad = np.median(np.abs(p_res - med))
            # 1.4826 is normal consistency factor for MAD
            p_sigma = 1.4826 * mad

            patch_grads.append(p_grad)
            patch_sigmas.append(p_sigma)

    patch_grads = np.array(patch_grads)
    patch_sigmas = np.array(patch_sigmas)

    thresh = np.percentile(patch_grads, flat_percentile)
    flat_mask = patch_grads <= thresh

    if not np.any(flat_mask):
        flat_sigmas = patch_sigmas
    else:
        flat_sigmas = patch_sigmas[flat_mask]

    return float(max(1e-7, np.median(flat_sigmas)))


def estimate_noise_sigma(image: np.ndarray) -> Tuple[float, float, float]:
    """Estimate noise standard deviation using both Immerkaer and flat-patch methods.

    Rule:
        Returns (selected_sigma, immerkaer_sigma, flat_region_sigma).
        The selected sigma is min(immerkaer_sigma, flat_region_sigma).
        Rationale: In dense textured or edge-rich microscopy fields, global kernels
        pick up edge leakage, whereas flat background patches isolate pure sensor noise.
        Taking the smaller trustworthy value prevents edge structures from penalizing
        the noise score.
    """
    imm = immerkaer_sigma(image)
    flat = flat_region_sigma(image)
    selected = min(imm, flat)
    return float(selected), float(imm), float(flat)


def signal_to_noise_ratio(
    image: np.ndarray,
    sigma: float | None = None,
) -> Tuple[float, float]:
    """Compute Signal-to-Noise Ratio (SNR in dB) from 5th-95th percentile dynamic range.

    The signal level is defined as the intensity span between the 5th and 95th percentiles:
        Signal = p95(I) - p05(I)
    This robust percentile span avoids distortion by isolated hot/dead pixels or dust.

    Equation:
        SNR_dB = 20 * log10(Signal / sigma)
    """
    image = np.asarray(image, dtype=np.float64)
    if sigma is None:
        sigma, _, _ = estimate_noise_sigma(image)

    p05 = float(np.percentile(image, 5.0))
    p95 = float(np.percentile(image, 95.0))
    signal = max(1e-4, p95 - p05)

    sigma = max(1e-7, sigma)
    snr_db = 20.0 * np.log10(signal / sigma)
    return float(snr_db), float(signal)


def compute_all_noise_metrics(image: np.ndarray) -> Dict[str, Any]:
    """Compute comprehensive noise metrics for the image."""
    selected_sigma, imm_sigma, flat_sigma = estimate_noise_sigma(image)
    snr_db, signal_level = signal_to_noise_ratio(image, sigma=selected_sigma)
    return {
        "sigma": selected_sigma,
        "immerkaer_sigma": imm_sigma,
        "flat_region_sigma": flat_sigma,
        "signal_level": signal_level,
        "snr_db": snr_db,
    }
