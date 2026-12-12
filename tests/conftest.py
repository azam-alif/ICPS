"""Shared pytest fixtures and synthetic image helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
from PIL import Image


def make_synthetic_image(
    path: Path,
    size: Tuple[int, int] = (128, 128),
    seed: int = 0,
    blur_passes: int = 0,
    noise_std: float = 0.02,
    brightness: float = 0.5,
    contrast: float = 0.2,
    bit_depth: int = 8,
    rgb: bool = False,
) -> Path:
    """Create a synthetic microscopy-like image with controllable quality."""
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h),
        np.linspace(-1.0, 1.0, w),
        indexing="ij",
    )
    # Create cell-like circular/ring structures with sharp edges
    r1 = np.sqrt((yy - 0.2) ** 2 + (xx + 0.15) ** 2)
    r2 = np.sqrt((yy + 0.25) ** 2 + (xx - 0.25) ** 2)
    pattern = (
        np.exp(-((r1 - 0.35) ** 2) / 0.01)
        - 0.6 * np.exp(-(r1 ** 2) / 0.03)
        + 0.8 * np.exp(-((r2 - 0.25) ** 2) / 0.008)
    )
    # Optional simple box blur passes to vary sharpness
    for _ in range(blur_passes):
        padded = np.pad(pattern, 1, mode="reflect")
        pattern = (
            padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
            + padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:]
            + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
        ) / 9.0

    # Normalise pattern to zero mean, unit-ish range, then apply contrast/brightness/noise
    p_std = np.std(pattern)
    if p_std > 0:
        pattern = (pattern - np.mean(pattern)) / p_std * contrast
    arr = brightness + pattern + rng.normal(0.0, noise_std, size=(h, w))
    arr = np.clip(arr, 0.0, 1.0)

    path.parent.mkdir(parents=True, exist_ok=True)
    if bit_depth == 16:
        data = np.round(arr * 65535.0).astype(np.uint16)
        img = Image.fromarray(data, mode="I;16")
    elif rgb:
        data = np.round(arr * 255.0).astype(np.uint8)
        rgb_arr = np.stack([data, data, data], axis=-1)
        img = Image.fromarray(rgb_arr, mode="RGB")
    else:
        data = np.round(arr * 255.0).astype(np.uint8)
        img = Image.fromarray(data, mode="L")

    img.save(path)
    return path


@pytest.fixture
def synthetic_image(tmp_path: Path) -> Path:
    """Return a single 128x128 synthetic PNG image."""
    return make_synthetic_image(tmp_path / "sample.png", size=(128, 128), seed=42)
