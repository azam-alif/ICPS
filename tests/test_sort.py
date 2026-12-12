"""Tests for pcm_qar.sorting and `pcm-qar sort` CLI."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import pytest

from pcm_qar import config
from pcm_qar.cli import main
from pcm_qar.features import extract_features
from pcm_qar.scoring import score
from pcm_qar.sorting import SortError, _unique_path, run_sort
from pcm_qar.weights import Calibration
from tests.conftest import make_synthetic_image


def _make_weights(tmp_path: Path, sample_img: Path) -> tuple[Path, float]:
    """Create a weights.json calibrated so sample_img gets an exact known score."""
    feats = extract_features(sample_img)
    # Put all weight on laplacian_variance; set min=0, max=2*val so f[0]=0.5 -> score=5.0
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
    exact_score = score(feats, cal)
    return w_path, exact_score


def test_sort_threshold_edge_and_originals_untouched(tmp_path: Path) -> None:
    sess = tmp_path / "session"
    sess.mkdir()
    img_a = make_synthetic_image(sess / "a.png", size=(96, 96), seed=10, blur_passes=0)
    img_b = make_synthetic_image(sess / "b.png", size=(96, 96), seed=10, blur_passes=5)

    w_path, score_a = _make_weights(tmp_path, img_a)
    hash_a = hashlib.sha256(img_a.read_bytes()).hexdigest()
    hash_b = hashlib.sha256(img_b.read_bytes()).hexdigest()

    # Score exactly equal to threshold -> goes to good/
    summary = run_sort(
        sess,
        weights_path=w_path,
        threshold=score_a,
        restore=False,
        progress_cb=None,
    )
    assert summary.good == 1
    assert summary.bad == 1
    assert (summary.out_dir / "good" / "a.png").exists()
    assert (summary.out_dir / "bad" / "b.png").exists()
    assert hashlib.sha256(img_a.read_bytes()).hexdigest() == hash_a
    assert hashlib.sha256(img_b.read_bytes()).hexdigest() == hash_b


def test_sort_clash_names(tmp_path: Path) -> None:
    d = tmp_path / "good"
    d.mkdir()
    (d / "cell.png").write_bytes(b"1")
    p2 = _unique_path(d, "cell.png")
    assert p2.name == "cell_2.png"
    p2.write_bytes(b"2")
    p3 = _unique_path(d, "cell.png")
    assert p3.name == "cell_3.png"


def test_sort_corrupt_file_continues(tmp_path: Path) -> None:
    sess = tmp_path / "session"
    sess.mkdir()
    ok_img = make_synthetic_image(sess / "ok.png", size=(96, 96), seed=1)
    (sess / "bad_file.png").write_bytes(b"corrupt")
    (sess / "readme.txt").write_text("ignore")
    (sess / ".hidden.png").write_bytes(b"ignore")

    w_path, score_ok = _make_weights(tmp_path, ok_img)
    summary = run_sort(
        sess, weights_path=w_path, threshold=score_ok, restore=False, progress_cb=None
    )
    assert summary.total == 2
    assert summary.errors == 1
    assert summary.good == 1

    with summary.scores_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    err_row = [r for r in rows if r["image"] == "bad_file.png"][0]
    assert err_row["status"].startswith("error:")


def test_sort_empty_folder_clear_message(tmp_path: Path) -> None:
    sess = tmp_path / "empty_session"
    sess.mkdir()
    img = make_synthetic_image(tmp_path / "ref.png", size=(96, 96), seed=1)
    w_path, _ = _make_weights(tmp_path, img)

    with pytest.raises(SortError, match="No supported image files"):
        run_sort(sess, weights_path=w_path, threshold=5.0, restore=False, progress_cb=None)


def test_sort_refuses_out_inside_session_and_nonempty_out(tmp_path: Path) -> None:
    sess = tmp_path / "session"
    sess.mkdir()
    img = make_synthetic_image(sess / "a.png", size=(96, 96), seed=1)
    w_path, _ = _make_weights(tmp_path, img)

    with pytest.raises(SortError, match="inside the session directory"):
        run_sort(
            sess,
            weights_path=w_path,
            threshold=5.0,
            out_dir=sess / "out",
            restore=False,
            progress_cb=None,
        )

    non_empty = tmp_path / "existing"
    non_empty.mkdir()
    (non_empty / "keep.txt").write_text("hi")
    with pytest.raises(SortError, match="not empty"):
        run_sort(
            sess,
            weights_path=w_path,
            threshold=5.0,
            out_dir=non_empty,
            restore=False,
            progress_cb=None,
        )


def test_cli_sort_missing_weights_exit_2(tmp_path: Path, capsys) -> None:
    sess = tmp_path / "session"
    sess.mkdir()
    rc = main(
        ["sort", str(sess), "--weights", str(tmp_path / "missing.json"), "--no-restore"]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "pcm-qar calibrate" in err


def test_sort_spaces_non_ascii_undersized_and_readonly(tmp_path: Path, monkeypatch) -> None:
    sess = tmp_path / "my session αβ"
    sess.mkdir()
    ok_img = make_synthetic_image(sess / "cell sample αβγ 01.png", size=(64, 64), seed=3)
    make_synthetic_image(sess / "too small.png", size=(32, 32), seed=4)

    w_path, score_ok = _make_weights(tmp_path, ok_img)
    out_empty = tmp_path / "empty_out"
    out_empty.mkdir()

    # Read-only session folder and different working directory
    sess.chmod(0o555)
    monkeypatch.chdir(tmp_path)
    try:
        summary = run_sort(
            sess,
            weights_path=w_path,
            threshold=score_ok,
            out_dir=out_empty,
            restore=False,
            progress_cb=None,
        )
    finally:
        sess.chmod(0o755)

    assert summary.total == 2
    assert summary.good == 1
    assert summary.errors == 1
    assert (out_empty / "good" / "cell sample αβγ 01.png").exists()
