"""Postprocess DeBCR output: stitch patches, crop to original size, save PNG."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import numpy as np
from PIL import Image

from pcm_qar import config


def stitch_and_crop(
    patches: np.ndarray,
    grid: Tuple[int, int],
    original_shape: Tuple[int, int],
    patch_size: int = config.PATCH_SIZE,
) -> np.ndarray:
    """Stitch non-overlapping row-major patches and crop to original_shape."""
    rows, cols = grid
    expected = rows * cols
    if patches.shape != (expected, patch_size, patch_size):
        raise ValueError(
            f"Expected patches shape ({expected}, {patch_size}, {patch_size}), "
            f"got {patches.shape}."
        )

    padded_h = rows * patch_size
    padded_w = cols * patch_size
    canvas = np.empty((padded_h, padded_w), dtype=patches.dtype)

    idx = 0
    for r in range(rows):
        y0 = r * patch_size
        for c in range(cols):
            x0 = c * patch_size
            canvas[y0 : y0 + patch_size, x0 : x0 + patch_size] = patches[idx]
            idx += 1

    orig_h, orig_w = original_shape
    return canvas[:orig_h, :orig_w]


def save_restored_png(
    image: np.ndarray,
    out_path: Union[str, Path],
    bit_depth: int = 8,
) -> Path:
    """Clip to [0, 1] and linearly scale to 8-bit or 16-bit PNG without contrast stretching."""
    clipped = np.clip(np.asarray(image, dtype=np.float64), 0.0, 1.0)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if bit_depth == 16:
        arr16 = np.round(clipped * 65535.0).astype(np.uint16)
        Image.fromarray(arr16, mode="I;16").save(target, format="PNG")
    else:
        arr8 = np.round(clipped * 255.0).astype(np.uint8)
        Image.fromarray(arr8, mode="L").save(target, format="PNG")

    return target
