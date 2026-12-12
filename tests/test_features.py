"""Tests for pcm_qar.features."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from pcm_qar import config
from pcm_qar.features import ImageReadError, extract_features, features_vector
from tests.conftest import make_synthetic_image


def test_extract_features_order_and_finite(synthetic_image: Path) -> None:
    feats = extract_features(synthetic_image)
    assert list(feats.keys()) == list(config.METRIC_NAMES)
    assert all(isinstance(v, float) and math.isfinite(v) for v in feats.values())

    vec = features_vector(feats)
    assert vec.shape == (9,)
    assert all(math.isfinite(x) for x in vec)


def test_extract_features_corrupt_raises(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ImageReadError):
        extract_features(bad)


def test_extract_features_undersized_raises(tmp_path: Path) -> None:
    tiny = make_synthetic_image(tmp_path / "tiny.png", size=(40, 40))
    with pytest.raises(ImageReadError):
        extract_features(tiny)
