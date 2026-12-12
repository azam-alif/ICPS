"""Tests for pcm_qar.calibrate."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from pcm_qar.calibrate import fit_simplex_weights, run_calibration
from pcm_qar.weights import CalibrationError
from tests.conftest import make_synthetic_image


def _create_dataset(
    base_dir: Path,
    names: list[str],
    ratings: list[float],
    extra_images: int = 0,
    header: tuple[str, str] = ("image", "rating"),
) -> tuple[Path, Path]:
    img_dir = base_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    csv_path = base_dir / "ratings.csv"

    for idx, name in enumerate(names):
        make_synthetic_image(
            img_dir / name,
            size=(96, 96),
            seed=100 + idx,
            blur_passes=idx % 4,
            noise_std=0.01 + 0.03 * (idx % 3),
            brightness=0.35 + 0.05 * (idx % 5),
        )
    for idx in range(extra_images):
        make_synthetic_image(img_dir / f"unrated_{idx}.png", size=(96, 96), seed=900 + idx)

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([header[0], header[1], "notes"])
        for idx, (name, r) in enumerate(zip(names, ratings)):
            writer.writerow([name, r, f"row {idx}"])

    return img_dir, csv_path


@pytest.mark.parametrize("n", [9, 12])
def test_calibration_arbitrary_n_and_names(tmp_path: Path, n: int) -> None:
    names = [f"cell_sample_{i:02d}_alpha.png" for i in range(n)]
    ratings = [round(1.0 + 8.5 * i / (n - 1), 2) for i in range(n)]
    img_dir, csv_path = _create_dataset(
        tmp_path,
        names,
        ratings,
        extra_images=2,
        header=("Image", "RATING"),
    )
    out_path = tmp_path / "weights.json"
    report = run_calibration(img_dir, csv_path, out_path=out_path)

    assert report.n_used == n
    assert report.skipped == []
    assert out_path.exists()
    w = np.array(report.calibration.weights)
    assert np.all(w >= 0.0)
    assert abs(w.sum() - 1.0) <= 1e-6


def test_calibration_skips_missing_image(tmp_path: Path) -> None:
    names = [f"img_{i}.png" for i in range(10)]
    ratings = [float(i) for i in range(10)]
    img_dir, csv_path = _create_dataset(tmp_path, names, ratings)
    (img_dir / "img_0.png").unlink()

    report = run_calibration(img_dir, csv_path, out_path=tmp_path / "w.json")
    assert report.n_used == 9
    assert len(report.skipped) == 1
    assert report.skipped[0][0] == "img_0.png"


def test_calibration_too_few_images_fails(tmp_path: Path) -> None:
    names = [f"img_{i}.png" for i in range(8)]
    ratings = [float(i) for i in range(8)]
    img_dir, csv_path = _create_dataset(tmp_path, names, ratings)

    with pytest.raises(CalibrationError, match="at least 9"):
        run_calibration(img_dir, csv_path, out_path=tmp_path / "w.json")


def test_calibration_identical_ratings_fails(tmp_path: Path) -> None:
    names = [f"img_{i}.png" for i in range(9)]
    ratings = [5.0] * 9
    img_dir, csv_path = _create_dataset(tmp_path, names, ratings)

    with pytest.raises(CalibrationError, match="identical"):
        run_calibration(img_dir, csv_path, out_path=tmp_path / "w.json")


def test_calibration_out_of_range_rating_fails(tmp_path: Path) -> None:
    names = [f"img_{i}.png" for i in range(9)]
    ratings = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 11.5]
    img_dir, csv_path = _create_dataset(tmp_path, names, ratings)

    with pytest.raises(CalibrationError, match="outside"):
        run_calibration(img_dir, csv_path, out_path=tmp_path / "w.json")


def test_calibration_narrow_spread_warns(tmp_path: Path) -> None:
    names = [f"img_{i}.png" for i in range(9)]
    ratings = [5.0 + 0.2 * i for i in range(9)]  # spread = 1.6 < 3.0
    img_dir, csv_path = _create_dataset(tmp_path, names, ratings)

    report = run_calibration(img_dir, csv_path, out_path=tmp_path / "w.json")
    assert any("spread" in w.lower() for w in report.warnings)


def test_fit_recovers_known_weights_noise_free() -> None:
    rng = np.random.default_rng(7)
    F = rng.uniform(0.0, 1.0, size=(80, 9))
    true_w = np.array([0.4, 0.25, 0.15, 0.1, 0.05, 0.05, 0.0, 0.0, 0.0])
    r = 10.0 * (F @ true_w)
    w_hat = fit_simplex_weights(F, r, ridge_lambda=0.0, max_iter=20000, tol=1e-13)
    assert np.allclose(w_hat, true_w, atol=1e-4)


def test_calibration_100_images_with_extras(tmp_path: Path) -> None:
    n = 100
    names = [f"img_{i:03d}.png" for i in range(n)]
    ratings = [round(1.0 + 9.0 * (i % 10) / 9.0, 2) for i in range(n)]
    img_dir, csv_path = _create_dataset(tmp_path, names, ratings, extra_images=5)
    report = run_calibration(img_dir, csv_path, out_path=tmp_path / "w100.json")
    assert report.n_used == 100
    assert abs(sum(report.calibration.weights) - 1.0) <= 1e-6
