"""Environment setup (download/verify DeBCR weights) and diagnostic check."""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from pcm_qar import config
from pcm_qar.features import extract_features
from pcm_qar.restore.runner import (
    RestoreError,
    get_weights_root,
    load_model,
    predict_patches,
    resolve_weights_dir,
)
from pcm_qar.scoring import score
from pcm_qar.weights import Calibration

WEIGHTS_ZIP_NAME = "LM_CARE_S.mediterranea_DeBCR.zip"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_setup(home_override: Optional[Path] = None) -> Path:
    """Download and verify the trained DeBCR weights into <home>/weights/."""
    weights_root = get_weights_root(home_override)
    weights_root.mkdir(parents=True, exist_ok=True)
    zip_dest = weights_root / WEIGHTS_ZIP_NAME

    if zip_dest.is_file() and _sha256_file(zip_dest) == config.DEBCR_WEIGHTS_SHA256:
        try:
            ckpt_dir = resolve_weights_dir(home_override)
            print(f"DeBCR weights already present and verified: {ckpt_dir}")
            return ckpt_dir
        except RestoreError:
            # Zip is good, just re-extract
            with zipfile.ZipFile(zip_dest, "r") as zf:
                zf.extractall(weights_root)
            ckpt_dir = resolve_weights_dir(home_override)
            print(f"DeBCR weights extracted and verified: {ckpt_dir}")
            return ckpt_dir

    print(f"Downloading DeBCR weights from {config.DEBCR_WEIGHTS_URL} ...")
    with tempfile.TemporaryDirectory() as td:
        tmp_zip = Path(td) / WEIGHTS_ZIP_NAME

        def _reporthook(block_num: int, block_size: int, total_size: int) -> None:
            if total_size > 0:
                downloaded = min(total_size, block_num * block_size)
                pct = 100.0 * downloaded / total_size
                print(f"\r  {pct:5.1f}% ({downloaded}/{total_size} bytes)", end="", flush=True)

        try:
            urllib.request.urlretrieve(config.DEBCR_WEIGHTS_URL, tmp_zip, reporthook=_reporthook)
        except Exception as exc:
            print()
            raise RestoreError(f"Failed to download DeBCR weights: {exc}") from exc
        print()

        digest = _sha256_file(tmp_zip)
        if digest != config.DEBCR_WEIGHTS_SHA256:
            raise RestoreError(
                f"Downloaded weights checksum mismatch: expected "
                f"{config.DEBCR_WEIGHTS_SHA256}, got {digest}."
            )

        shutil.copy2(tmp_zip, zip_dest)
        with zipfile.ZipFile(zip_dest, "r") as zf:
            zf.extractall(weights_root)

    ckpt_dir = resolve_weights_dir(home_override)
    print(f"DeBCR weights verified (sha256 OK) and saved to: {ckpt_dir}")
    return ckpt_dir


@dataclass
class CheckRow:
    """Single row of `pcm-qar check` diagnostic output."""

    component: str
    status: str  # "OK", "FAIL", "SKIPPED"
    detail: str
    fix: str = ""


def _pkg_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def run_check(home_override: Optional[Path] = None) -> Tuple[List[CheckRow], bool]:
    """Run environment diagnostics and tiny end-to-end self-tests."""
    rows: List[CheckRow] = []

    py_ver = platform.python_version()
    py_ok = (3, 9) <= sys.version_info[:2] < (3, 11)
    rows.append(
        CheckRow(
            "Python",
            "OK" if py_ok else "FAIL",
            py_ver,
            "" if py_ok else "Use Python 3.9 or 3.10 for TensorFlow 2.11 compatibility.",
        )
    )

    rows.append(CheckRow("numpy", "OK", np.__version__))

    pil_ver = _pkg_version("Pillow") or _pkg_version("pillow") or "unknown"
    rows.append(CheckRow("Pillow", "OK", pil_ver))

    # Self-test scoring on a generated image
    try:
        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "selftest.png"
            rng = np.random.default_rng(0)
            arr = np.clip(0.5 + 0.15 * rng.normal(size=(96, 96)), 0.0, 1.0)
            Image.fromarray(np.round(arr * 255).astype(np.uint8), mode="L").save(img_path)
            feats = extract_features(img_path)
            cal = Calibration(
                metric_names=list(config.METRIC_NAMES),
                weights=[1.0 / 9.0] * 9,
                mins=[v - 1.0 for v in feats.values()],
                maxs=[v + 1.0 for v in feats.values()],
                directions=[config.DIRECTIONS[m] for m in config.METRIC_NAMES],
                n_images=10,
            )
            q = score(feats, cal)
            assert 0.0 <= q <= 10.0
        rows.append(CheckRow("Scoring self-test", "OK", f"score={q:.2f}/10"))
    except Exception as exc:
        rows.append(
            CheckRow("Scoring self-test", "FAIL", str(exc), "Check numpy/Pillow installation.")
        )

    # Optional restore checks
    tf_ver = _pkg_version("tensorflow-cpu") or _pkg_version("tensorflow")
    debcr_ver = _pkg_version("debcr")
    restore_installed = tf_ver is not None and debcr_ver is not None

    if not restore_installed:
        rows.append(
            CheckRow(
                "TensorFlow",
                "SKIPPED",
                "not installed",
                'Optional: install with `pip install ".[restore]"`',
            )
        )
        rows.append(
            CheckRow(
                "debcr",
                "SKIPPED",
                "not installed",
                'Optional: install with `pip install ".[restore]"`',
            )
        )
        rows.append(CheckRow("DeBCR weights", "SKIPPED", "restore extra not installed"))
        rows.append(CheckRow("Restore self-test", "SKIPPED", "restore extra not installed"))
    else:
        rows.append(CheckRow("TensorFlow", "OK", tf_ver or ""))
        rows.append(CheckRow("debcr", "OK", debcr_ver or ""))

        weights_ok = False
        try:
            w_dir = resolve_weights_dir(home_override)
            rows.append(CheckRow("DeBCR weights", "OK", str(w_dir)))
            weights_ok = True
        except RestoreError as exc:
            rows.append(
                CheckRow(
                    "DeBCR weights",
                    "FAIL",
                    "missing",
                    "Run `pcm-qar setup` to download trained weights.",
                )
            )

        if weights_ok:
            try:
                os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
                model = load_model(home_override)
                test_patch = np.full((1, config.PATCH_SIZE, config.PATCH_SIZE), 0.5, dtype=np.float32)
                pred = predict_patches(test_patch, model=model, home_override=home_override)
                assert pred.shape == (1, config.PATCH_SIZE, config.PATCH_SIZE)
                rows.append(CheckRow("Restore self-test", "OK", f"output {pred.shape}"))
            except Exception as exc:
                rows.append(
                    CheckRow(
                        "Restore self-test",
                        "FAIL",
                        str(exc),
                        "Verify TensorFlow and DeBCR weights.",
                    )
                )
        else:
            rows.append(
                CheckRow(
                    "Restore self-test",
                    "FAIL",
                    "skipped (weights missing)",
                    "Run `pcm-qar setup` first.",
                )
            )

    all_ok = all(r.status in ("OK", "SKIPPED") for r in rows)
    return rows, all_ok
