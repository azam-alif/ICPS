"""Tests for pcm_qar.restore (pad/stitch round trip and slow DeBCR inference)."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pcm_qar import config
from pcm_qar.restore import restore_image
from pcm_qar.restore.postprocess import save_restored_png, stitch_and_crop
from pcm_qar.restore.prepare import pad_and_tile
from pcm_qar.restore.runner import RestoreError, resolve_weights_dir
from pcm_qar.scoring import score
from pcm_qar.sorting import run_sort
from pcm_qar.features import extract_features
from pcm_qar.weights import Calibration
from tests.conftest import make_synthetic_image


def _restore_available() -> bool:
    if importlib.util.find_spec("debcr") is None:
        return False
    try:
        resolve_weights_dir()
    except RestoreError:
        return False
    return True


@pytest.mark.parametrize(
    "shape,exp_pad,exp_grid",
    [
        ((100, 100), (128, 128), (1, 1)),
        ((128, 128), (128, 128), (1, 1)),
        ((300, 517), (384, 640), (3, 5)),
        ((1024, 1360), (1024, 1408), (8, 11)),
    ],
)
def test_prepare_and_stitch_round_trip(
    shape: tuple[int, int], exp_pad: tuple[int, int], exp_grid: tuple[int, int]
) -> None:
    rng = np.random.default_rng(7)
    arr = rng.random(shape, dtype=np.float64).astype(np.float32)
    prep = pad_and_tile(arr)
    assert prep.original_shape == shape
    assert prep.padded_shape == exp_pad
    assert prep.grid == exp_grid

    restored = stitch_and_crop(prep.patches, prep.grid, prep.original_shape)
    assert restored.shape == shape
    assert np.array_equal(restored, arr)


def test_save_restored_png_8bit_and_16bit(tmp_path: Path) -> None:
    arr = np.linspace(0.0, 1.0, 128 * 128, dtype=np.float32).reshape(128, 128)
    p8 = save_restored_png(arr, tmp_path / "out8.png", bit_depth=8)
    p16 = save_restored_png(arr, tmp_path / "out16.png", bit_depth=16)

    with Image.open(p8) as im8:
        assert im8.mode == "L"
        assert im8.size == (128, 128)
    with Image.open(p16) as im16:
        assert im16.mode.startswith("I")
        assert im16.size == (128, 128)


@pytest.mark.slow
def test_real_restore_128x128(tmp_path: Path) -> None:
    if not _restore_available():
        pytest.skip("debcr or weights not installed")

    src = make_synthetic_image(tmp_path / "crop.png", size=(128, 128), seed=5, noise_std=0.05)
    out = tmp_path / "restored.png"
    res = restore_image(src, out)
    assert res.exists()
    with Image.open(res) as im:
        assert im.size == (128, 128)


@pytest.mark.slow
def test_end_to_end_sort_with_restoration(tmp_path: Path) -> None:
    if not _restore_available():
        pytest.skip("debcr or weights not installed")

    sess = tmp_path / "session"
    sess.mkdir()
    img_good = make_synthetic_image(
        sess / "good_one.png", size=(128, 128), seed=1, blur_passes=0, noise_std=0.0, contrast=0.3
    )
    make_synthetic_image(
        sess / "bad_one.png", size=(100, 110), seed=1, blur_passes=8, noise_std=0.0, contrast=0.05
    )

    feats = extract_features(img_good)
    val = feats["laplacian_variance"]
    mins = [0.0] * 9
    maxs = [max(1.0, abs(v) + 1.0) for v in feats.values()]
    maxs[0] = val * 2.0 if val > 0 else 1.0
    cal = Calibration(
        metric_names=list(config.METRIC_NAMES),
        weights=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        mins=mins,
        maxs=maxs,
        directions=[config.DIRECTIONS[m] for m in config.METRIC_NAMES],
        n_images=10,
    )
    w_path = tmp_path / "weights.json"
    cal.save(w_path)
    threshold = score(feats, cal)

    summary = run_sort(sess, weights_path=w_path, threshold=threshold, restore=True, progress_cb=None)
    assert summary.good == 1
    assert summary.bad == 1
    assert summary.restored == 1
    assert summary.errors == 0
    assert (summary.out_dir / "restored" / "bad_one.png").exists()
    with Image.open(summary.out_dir / "restored" / "bad_one.png") as im:
        assert im.size == (110, 100)  # (width, height) matches original (100, 110)

    with summary.scores_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    bad_row = [r for r in rows if r["image"] == "bad_one.png"][0]
    assert bad_row["restored_file"] == "bad_one.png"
    assert bad_row["status"] == "ok"
