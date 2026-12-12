"""Prepare images for DeBCR inference: grayscale conversion, reflection padding, tiling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union

import numpy as np

from pcm_qar import config
from pcm_qar.loader import read_grayscale_float


@dataclass
class PreparedImage:
    """Prepared patches and geometry needed to stitch DeBCR output back."""

    patches: np.ndarray  # float32, shape (rows * cols, patch_size, patch_size)
    padded_shape: Tuple[int, int]  # (padded_h, padded_w)
    original_shape: Tuple[int, int]  # (orig_h, orig_w)
    grid: Tuple[int, int]  # (rows, cols)
    bit_depth: int


def pad_and_tile(
    gray: np.ndarray,
    patch_size: int = config.PATCH_SIZE,
    bit_depth: int = 8,
) -> PreparedImage:
    """Reflection-pad a 2D [0, 1] array to a multiple of patch_size and tile row-major."""
    arr = np.asarray(gray, dtype=np.float32)
    orig_h, orig_w = arr.shape

    rows = max(1, int(math.ceil(orig_h / patch_size)))
    cols = max(1, int(math.ceil(orig_w / patch_size)))
    pad_h = rows * patch_size - orig_h
    pad_w = cols * patch_size - orig_w

    if pad_h > 0 or pad_w > 0:
        padded = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="reflect")
    else:
        padded = arr

    padded_h, padded_w = padded.shape
    patches = np.empty((rows * cols, patch_size, patch_size), dtype=np.float32)
    idx = 0
    for r in range(rows):
        y0 = r * patch_size
        for c in range(cols):
            x0 = c * patch_size
            patches[idx] = padded[y0 : y0 + patch_size, x0 : x0 + patch_size]
            idx += 1

    return PreparedImage(
        patches=patches,
        padded_shape=(padded_h, padded_w),
        original_shape=(orig_h, orig_w),
        grid=(rows, cols),
        bit_depth=bit_depth,
    )


def prepare_image(
    path: Union[str, Path], patch_size: int = config.PATCH_SIZE
) -> PreparedImage:
    """Load an image and prepare DeBCR input patches."""
    gray, meta = read_grayscale_float(path)
    return pad_and_tile(gray, patch_size=patch_size, bit_depth=int(meta["bit_depth"]))
