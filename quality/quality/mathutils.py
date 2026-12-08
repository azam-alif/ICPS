"""Mathematical and signal-processing utilities implemented strictly with NumPy.

Rules:
- No scipy, no OpenCV, no scikit-image.
- Operations: 2D convolution, Gaussian blur via FFT, integer block downsampling,
  gradient operators, Immerkaer noise kernel, and Spearman rank correlation.
"""

import numpy as np


def convolve2d(image: np.ndarray, kernel: np.ndarray, mode: str = "reflect") -> np.ndarray:
    """Convolve a 2D image with a 2D kernel using spatial reflection padding.

    Equation:
        (I * K)[y, x] = sum_{i, j} K[i, j] * I_padded[y + i, x + j]
    where kernel indices are centered around (kh // 2, kw // 2).
    """
    image = np.asarray(image, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    kh, kw = kernel.shape
    pad_h = kh // 2
    pad_w = kw // 2

    # Pad image to handle boundary conditions
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode=mode)
    h, w = image.shape
    out = np.zeros((h, w), dtype=np.float64)

    # Fast vectorized accumulation over kernel footprint
    for i in range(kh):
        for j in range(kw):
            weight = kernel[i, j]
            if weight != 0.0:
                out += weight * padded[i : i + h, j : j + w]

    return out


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Apply 2D Gaussian blur via multiplication in the FFT domain.

    Equation:
        H(u, v) = exp(-2 * pi^2 * sigma^2 * ((u / H)^2 + (v / W)^2))
        I_blurred = Re(IFFT2(FFT2(I) * H))
    Since H(0, 0) = 1.0, the DC component and mean intensity are strictly conserved.
    """
    image = np.asarray(image, dtype=np.float64)
    if sigma <= 0.0:
        return image.copy()

    h, w = image.shape
    freq_y = np.fft.fftfreq(h)
    freq_x = np.fft.fftfreq(w)
    fy, fx = np.meshgrid(freq_y, freq_x, indexing="ij")

    # Gaussian transfer function: H(u, v) = exp(-2 * pi^2 * sigma^2 * (fy^2 + fx^2))
    h_uv = np.exp(-2.0 * (np.pi ** 2) * (sigma ** 2) * (fy ** 2 + fx ** 2))

    fft_img = np.fft.fft2(image)
    filtered = np.fft.ifft2(fft_img * h_uv).real
    return filtered


def downsample_block_average(image: np.ndarray, factor: int) -> np.ndarray:
    """Downsample a 2D image by integer block averaging.

    Equation:
        I_down[y, x] = (1 / factor^2) * sum_{i=0}^{factor-1} sum_{j=0}^{factor-1} I[y*factor + i, x*factor + j]
    """
    if factor <= 1:
        return image.copy()

    h, w = image.shape
    h_eff = (h // factor) * factor
    w_eff = (w // factor) * factor

    trimmed = image[:h_eff, :w_eff]
    reshaped = trimmed.reshape(h_eff // factor, factor, w_eff // factor, factor)
    return reshaped.mean(axis=(1, 3))


def compute_ranks(x: np.ndarray) -> np.ndarray:
    """Compute fractional ranks of a 1D array (average ranks for ties).

    Equation:
        rank(x_i) = mean rank of all values equal to x_i in sorted order (1-indexed)
    """
    x = np.asarray(x).ravel()
    n = len(x)
    if n == 0:
        return np.array([], dtype=np.float64)

    sorter = np.argsort(x, kind="mergesort")
    inv = np.empty(n, dtype=np.intp)
    inv[sorter] = np.arange(n)

    # Find tie groups in sorted array
    sorted_x = x[sorter]
    obs = np.r_[True, sorted_x[1:] != sorted_x[:-1]]
    dense = np.cumsum(obs)
    # Count occurrences
    count = np.bincount(dense)
    # Cumulative counts for start of each group (1-indexed rank)
    cum_count = np.cumsum(count)
    # Average rank for each unique value
    # Formula: start_rank + (count - 1) / 2
    avg_rank = (cum_count - count + 1 + cum_count) / 2.0
    # Map back to original indices
    ranks = avg_rank[dense][inv]
    return ranks


def spearman_rank_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation between two 1D sequences.

    Equation:
        rho = cov(rank(x), rank(y)) / (std(rank(x)) * std(rank(y)))
    """
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    if len(x) != len(y) or len(x) < 2:
        return 0.0

    rx = compute_ranks(x)
    ry = compute_ranks(y)

    rx_diff = rx - np.mean(rx)
    ry_diff = ry - np.mean(ry)

    norm_x = np.sqrt(np.sum(rx_diff ** 2))
    norm_y = np.sqrt(np.sum(ry_diff ** 2))

    if norm_x == 0.0 or norm_y == 0.0:
        return 0.0

    rho = np.sum(rx_diff * ry_diff) / (norm_x * norm_y)
    return float(np.clip(rho, -1.0, 1.0))


def laplacian_kernel() -> np.ndarray:
    """Return standard 3x3 discrete 4-neighbor Laplacian kernel.

    Equation:
        K_lap = [[ 0,  1,  0],
                 [ 1, -4,  1],
                 [ 0,  1,  0]]
    """
    return np.array([[0.0, 1.0, 0.0],
                     [1.0, -4.0, 1.0],
                     [0.0, 1.0, 0.0]], dtype=np.float64)


def sobel_kernels() -> tuple[np.ndarray, np.ndarray]:
    """Return 3x3 Sobel kernels for horizontal and vertical gradients.

    Equation:
        K_x = [[-1, 0, 1],
               [-2, 0, 2],
               [-1, 0, 1]] / 8.0
        K_y = [[-1, -2, -1],
               [ 0,  0,  0],
               [ 1,  2,  1]] / 8.0
    """
    kx = np.array([[-1.0, 0.0, 1.0],
                   [-2.0, 0.0, 2.0],
                   [-1.0, 0.0, 1.0]], dtype=np.float64) / 8.0
    ky = np.array([[-1.0, -2.0, -1.0],
                   [ 0.0,  0.0,  0.0],
                   [ 1.0,  2.0,  1.0]], dtype=np.float64) / 8.0
    return kx, ky


def immerkaer_kernel() -> np.ndarray:
    """Return Immerkaer's 3x3 noise estimation kernel.

    Reference:
        J. Immerkaer, "Fast Noise Variance Estimation",
        Computer Vision and Image Understanding, Vol. 64, No. 2, 1996.
    Equation:
        K_imm = [[ 1, -2,  1],
                 [-2,  4, -2],
                 [ 1, -2,  1]]
    """
    return np.array([[ 1.0, -2.0,  1.0],
                     [-2.0,  4.0, -2.0],
                     [ 1.0, -2.0,  1.0]], dtype=np.float64)
