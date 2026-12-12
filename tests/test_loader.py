"""Tests for pcm_qar.loader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pcm_qar.loader import crop_border, load_image
from tests.conftest import make_synthetic_image


@pytest.mark.parametrize("ext", [".bmp", ".png", ".tif", ".tiff", ".jpg"])
def test_load_formats_8bit(tmp_path: Path, ext: str) -> None:
    p = make_synthetic_image(tmp_path / f"img{ext}", size=(96, 120), seed=1)
    arr, meta = load_image(p)
    assert arr.shape == (96, 120)
    assert arr.dtype == np.float64
    assert 0.0 <= arr.min() <= arr.max() <= 1.0
    assert meta["bit_depth"] == 8


def test_load_16bit_tiff(tmp_path: Path) -> None:
    p = make_synthetic_image(tmp_path / "img16.tif", size=(80, 100), bit_depth=16, seed=2)
    arr, meta = load_image(p)
    assert arr.shape == (80, 100)
    assert meta["bit_depth"] == 16
    assert 0.0 <= arr.min() <= arr.max() <= 1.0


def test_load_rgb_converts_luminance(tmp_path: Path) -> None:
    rgb = np.zeros((70, 70, 3), dtype=np.uint8)
    rgb[:, :, 0] = 100
    rgb[:, :, 1] = 150
    rgb[:, :, 2] = 50
    p = tmp_path / "rgb.png"
    Image.fromarray(rgb, mode="RGB").save(p)

    arr, meta = load_image(p)
    expected = (0.299 * 100 + 0.587 * 150 + 0.114 * 50) / 255.0
    assert meta["is_color"] is True
    assert np.allclose(arr, expected, atol=1e-6)


def test_multipage_tiff_uses_first_page(tmp_path: Path) -> None:
    page0 = Image.fromarray(np.full((80, 80), 50, dtype=np.uint8), mode="L")
    page1 = Image.fromarray(np.full((80, 80), 200, dtype=np.uint8), mode="L")
    p = tmp_path / "multi.tif"
    page0.save(p, save_all=True, append_images=[page1])

    arr, _ = load_image(p)
    assert np.allclose(arr, 50.0 / 255.0, atol=1e-6)


def test_load_undersized_raises(tmp_path: Path) -> None:
    p = make_synthetic_image(tmp_path / "tiny.png", size=(32, 32))
    with pytest.raises(ValueError, match="smaller than required minimum"):
        load_image(p)


def test_load_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.png")


def test_crop_border_reduces_size() -> None:
    img = np.ones((100, 200), dtype=np.float64)
    cropped = crop_border(img, frac=0.05)
    assert cropped.shape == (90, 180)
