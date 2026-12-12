"""Session sorting: score images, copy to good/bad, and optionally restore bad images."""

from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

from pcm_qar import config
from pcm_qar.features import ImageReadError, extract_features
from pcm_qar.scoring import score
from pcm_qar.weights import Calibration


class SortError(ValueError):
    """Raised when a sort session cannot be started (invalid dirs, empty, etc.)."""


@dataclass
class SortSummary:
    """Summary of a completed sort run."""

    out_dir: Path
    scores_csv: Path
    total: int
    good: int
    bad: int
    restored: int
    errors: int


def _default_out_dir(session_dir: Path) -> Path:
    """Generate a unique <YYYY-MM-DD_HH-MM-SS>_sorted folder next to session_dir."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    base_name = f"{stamp}_sorted"
    parent = session_dir.parent
    candidate = parent / base_name
    idx = 2
    while candidate.exists():
        candidate = parent / f"{base_name}_{idx}"
        idx += 1
    return candidate


def _unique_path(directory: Path, filename: str) -> Path:
    """Return a non-colliding path inside directory, adding _2, _3 on clash."""
    target = directory / filename
    if not target.exists():
        return target
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    idx = 2
    while True:
        candidate = directory / f"{stem}_{idx}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def _validate_dirs(session_dir: Path, out_dir: Optional[Path]) -> Path:
    """Validate session_dir and resolve/validate out_dir."""
    if not session_dir.is_dir():
        raise SortError(f"Session directory not found: {session_dir}")

    session_resolved = session_dir.resolve()

    if out_dir is None:
        resolved_out = _default_out_dir(session_resolved)
    else:
        resolved_out = out_dir
        if resolved_out.exists():
            if not resolved_out.is_dir():
                raise SortError(
                    f"Output path '{resolved_out}' exists and is not a directory."
                )
            if any(resolved_out.iterdir()):
                raise SortError(
                    f"Output directory '{resolved_out}' already exists and is not empty. "
                    "Please choose another name with --out."
                )

    out_check = resolved_out.resolve()
    if out_check == session_resolved or session_resolved in out_check.parents:
        raise SortError(
            f"Output directory '{resolved_out}' cannot be inside the session directory "
            f"'{session_dir}'."
        )

    return resolved_out


def _scan_images(session_dir: Path) -> List[Path]:
    """Scan session_dir non-recursively for visible supported image files."""
    exts = {e.lower() for e in config.IMAGE_EXTENSIONS}
    images: List[Path] = []
    for entry in sorted(session_dir.iterdir(), key=lambda p: p.name):
        if entry.name.startswith("."):
            continue
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in exts:
            continue
        images.append(entry)
    return images


def run_sort(
    session_dir: Union[str, Path],
    weights_path: Union[str, Path] = Path("weights.json"),
    threshold: float = config.DEFAULT_THRESHOLD,
    out_dir: Optional[Union[str, Path]] = None,
    restore: bool = True,
    progress_cb: Optional[Callable[[str], None]] = print,
) -> SortSummary:
    """Score all images in session_dir and sort into good/, bad/, and restored/."""
    sess_path = Path(session_dir)
    out_path_arg = Path(out_dir) if out_dir is not None else None

    cal = Calibration.load(Path(weights_path))
    target_out = _validate_dirs(sess_path, out_path_arg)
    images = _scan_images(sess_path)
    if not images:
        raise SortError(f"No supported image files found in '{sess_path}'.")

    restore_fn = None
    if restore:
        from pcm_qar.restore.runner import ensure_restore_ready
        from pcm_qar.restore import restore_image_with_model

        model = ensure_restore_ready()
        restore_fn = lambda src, dst: restore_image_with_model(src, dst, model=model)

    good_dir = target_out / "good"
    bad_dir = target_out / "bad"
    restored_dir = target_out / "restored"

    good_dir.mkdir(parents=True, exist_ok=True)
    bad_dir.mkdir(parents=True, exist_ok=True)
    if restore:
        restored_dir.mkdir(parents=True, exist_ok=True)

    scores_csv = target_out / "scores.csv"
    rows: List[Tuple[str, str, str, str, str]] = []
    n_good = 0
    n_bad = 0
    n_restored = 0
    n_errors = 0
    total = len(images)

    for idx, img_path in enumerate(images, start=1):
        try:
            feats = extract_features(img_path)
            q = score(feats, cal)
        except (ImageReadError, Exception) as exc:
            n_errors += 1
            reason = str(exc).replace("\n", " ")
            rows.append((img_path.name, "", "", "", f"error: {reason}"))
            if progress_cb:
                progress_cb(f"[{idx}/{total}] {img_path.name}: ERROR ({reason})")
            continue

        if q >= threshold:
            dest_file = _unique_path(good_dir, img_path.name)
            shutil.copy2(img_path, dest_file)
            n_good += 1
            rows.append((img_path.name, f"{q:.4f}", "good", "", "ok"))
            if progress_cb:
                progress_cb(f"[{idx}/{total}] {img_path.name}: {q:.2f}/10 -> good")
        else:
            dest_file = _unique_path(bad_dir, img_path.name)
            shutil.copy2(img_path, dest_file)
            n_bad += 1
            restored_name = ""
            status = "ok"
            if restore and restore_fn is not None:
                cand_name = f"{img_path.stem}.png"
                if (restored_dir / cand_name).exists():
                    ext_tag = img_path.suffix.lstrip(".").lower() or "img"
                    cand_name = f"{img_path.stem}_{ext_tag}.png"
                restored_dest = _unique_path(restored_dir, cand_name)
                try:
                    restore_fn(img_path, restored_dest)
                    restored_name = restored_dest.name
                    n_restored += 1
                except Exception as exc:
                    reason = str(exc).replace("\n", " ")
                    status = f"restore-failed: {reason}"
            rows.append((img_path.name, f"{q:.4f}", "bad", restored_name, status))
            if progress_cb:
                extra = f" -> restored/{restored_name}" if restored_name else ""
                if status.startswith("restore-failed"):
                    extra = f" ({status})"
                progress_cb(f"[{idx}/{total}] {img_path.name}: {q:.2f}/10 -> bad{extra}")

    with scores_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "score", "destination", "restored_file", "status"])
        writer.writerows(rows)

    if progress_cb:
        progress_cb(
            f"Summary: total={total}, good={n_good}, bad={n_bad}, "
            f"restored={n_restored}, errors={n_errors}. Output: {target_out}"
        )

    return SortSummary(
        out_dir=target_out,
        scores_csv=scores_csv,
        total=total,
        good=n_good,
        bad=n_bad,
        restored=n_restored,
        errors=n_errors,
    )
