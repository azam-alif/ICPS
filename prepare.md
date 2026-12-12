# prepare.md — build plan for pcm-qar (agent instructions)

PROGRESS: 21 of 26 steps done. NEXT STEP: 22

You are working inside the `pcm-qar` repository (the current directory is the repo root).
Follow this file step by step. This file is the only memory between agents.

## Rules (read every time you start or resume)

1. Resume protocol: read the PROGRESS line above, then quickly re-run the "Check" of the last ticked step. If it fails, redo that step. Then continue with NEXT STEP.
2. Do one step at a time. When its Check passes, change its `[ ]` to `[x]` and update the PROGRESS line (done count and NEXT STEP). Do this before starting the next step.
3. Never run `git add`, `git commit`, `git push`, `git stash`, `git tag` or any command that changes history or the index. The owner will make the single commit and push. Read-only git commands (`status`, `log`, `ls-files`, `diff`) are fine. The only allowed edits to git internals are the submodule-leftover removals described in step 3.
4. Keep the repository clean at all times. No scratch files, notes, logs, outputs or caches left in the repo. Use the system temp directory (`tempfile`, `/tmp`) for scratch work and delete it when done. Create virtual environments OUTSIDE the repo (for example `~/.cache/pcm-qar-venv`).
5. Do not change the numerical behaviour of the 9 metric functions (sharpness, noise, exposure). Move them, fix imports, nothing else.
6. Do not modify DeBCR output. No blending, no overlap tiling, no sharpening, no contrast stretching. Only stitch patches, crop to the original size, and convert to an image file.
7. Dependencies: base install needs only `numpy` and `Pillow`. The official DeBCR package from PyPI, `debcr[tf-cpu]`, pinned to an exact version, is the only dependency of the optional extra `restore` (it brings TensorFlow-CPU). Do not add any other dependency without recording the reason in `developer.md` section "Decisions".
8. If two reasonable choices exist, choose the simpler one and add one line to `developer.md` section "Decisions".
9. If you are truly blocked (for example the DeBCR weights cannot be obtained), stop, write the problem under "BLOCKERS" at the bottom of this file, and halt. Do not invent URLs, checksums or version numbers; find them by testing.
10. Use `pathlib` everywhere. No absolute paths like `/home/...` anywhere in the repo.
11. `README.md` and `developer.md` already exist in the repo root, written by the owner's assistant. Treat them as the target design. Steps 24 and 25 make them match reality.

## Target design (summary)

- pip-installable package `pcm-qar` (import name `pcm_qar`), `src/` layout, command `pcm-qar`.
- Score: `Q = 10 * (w . f)` where `f` is the vector of 9 metrics, min-max normalised to [0, 1] (direction-aware), `w >= 0`, `sum(w) = 1`, fitted to the user's ratings by constrained, regularised least squares.
- Commands: `setup`, `check`, `score`, `calibrate`, `sort`.
- `calibrate <images_dir> <ratings.csv>` works for ANY number N >= 9 of rated images (no hard-coded 10, no hard-coded file names). Writes `weights.json`.
- `sort <session_dir> --threshold T`: score >= T goes to `good/`; score < T goes to `bad/` and is also restored with DeBCR into `restored/`.
- Everything portable: no machine-specific paths, pinned versions. DeBCR is NOT a git submodule any more: the official package (https://github.com/DeBCR/DeBCR, PyPI `debcr`, MIT) is a pinned dependency of the `restore` extra, and `pcm-qar setup` only downloads the trained model weights once into a user data folder. A plain `pip install ".[restore]"` works from any clone and no `--recurse-submodules` is needed.
- Every `sort` run writes to a NEW folder named `<YYYY-MM-DD_HH-MM-SS>_sorted` next to the session folder.

Final repository layout (must match `developer.md`):

```
pcm-qar/
  pyproject.toml  README.md  developer.md  LICENSE  .gitignore
  examples/demo/images/*.bmp  examples/demo/ratings.csv
  src/pcm_qar/
    __init__.py  __main__.py  cli.py  config.py  loader.py  features.py
    scoring.py  weights.py  calibrate.py  sorting.py  environment.py
    metrics/__init__.py  sharpness.py  noise.py  exposure.py  mathutils.py
    restore/__init__.py  prepare.py  runner.py  postprocess.py
  tests/
    conftest.py  test_loader.py  test_features.py  test_scoring.py
    test_calibrate.py  test_sort.py  test_restore.py
```

## Steps

### Phase A — Understand and prepare

- [x] **Step 1 — Workspace and inventory.**
  Create a venv outside the repo and activate it. The old submodule `debcr-reconstruction` (an older DeBCR repository, `leeroyhannover/DeBCR`) is being replaced by the official DeBCR package. Do NOT initialise the submodule and do not use its scripts. Read the old code in `quality/` (metrics, `config.py`, `calibrate.py`) and the old `run_debcr.sh` only to learn what the old pipeline did.
  Check: `git status --short` shows nothing except the files the owner added (`prepare.md`, `developer.md`, `LICENSE`, modified `README.md`).

- [x] **Step 2 — Study the official DeBCR package and record findings.**
  The restoration engine is the official DeBCR package: https://github.com/DeBCR/DeBCR, on PyPI as `debcr` (MIT license; `pip install 'debcr[tf-cpu]'` gives the CPU version with TensorFlow-CPU 2.11; Python 3.9 is recommended). Do NOT use the old `leeroyhannover/DeBCR` scripts. In your venv (Python 3.9; if unavailable try 3.10) install `debcr[tf-cpu]`, then read the installed package source, the repo README and docs, and the notebooks `notebooks/debcr_predict.ipynb` and `notebooks/debcr_preproc.ipynb`.
  Find out and write into `developer.md` section "DeBCR integration" (replace the `{{...}}` placeholders there): (a) the exact version to pin and the Python and numpy versions it works with; (b) the Python API to load a trained model and predict on one image or on tiles; (c) what preprocessing the library expects or provides (value range, normalisation, patch size and order) and whether its own helpers can replace custom code in `prepare.py` and `postprocess.py`; (d) output shape, dtype and value range; (e) where the trained 2D denoising model weights come from (the README has a section on example data and trained model weights, it may point to Zenodo), the direct download URL, file size and a sha256 that you compute, and which weights suit phase-contrast images and why; (f) CPU-only run: verify with `CUDA_VISIBLE_DEVICES=""` and record the time per image; (g) how TensorFlow log noise is silenced. Run one real prediction on a small test array in a temp dir.
  Decide `requires-python` for pcm-qar from (a) (expected: 3.9 and 3.10 only, because TensorFlow 2.11 does not run on newer Python) and record decisions in "Decisions".
  Check: `developer.md` "DeBCR integration" has no `{{` left and states the exact version, API calls, shapes, weights URL, hash and CPU timing you verified.

- [x] **Step 3 — Package skeleton.**
  Create `pyproject.toml` (build backend setuptools, `src/` layout, name `pcm-qar`, version `0.1.0`, `requires-python` from step 2, dependencies `numpy` and `Pillow` pinned to exact tested versions, optional extra `restore` = `debcr[tf-cpu]` pinned to an exact version (from step 2), optional extra `dev` with `pytest`, script `pcm-qar = pcm_qar.cli:main`). Create the empty package folders and `__init__.py` files from the layout, `__main__.py` (calls `cli.main`), and a proper `.gitignore` (`__pycache__/`, `*.pyc`, `*.egg-info/`, `build/`, `dist/`, `.pytest_cache/`, `.venv/`, `/weights.json`, `*_sorted/`). Remove the old submodule leftovers: delete `.gitmodules`, the empty `debcr-reconstruction/` folder, the `submodule.debcr-reconstruction` section in `.git/config` (`git config --remove-section submodule.debcr-reconstruction`, ignore if absent) and the folder `.git/modules/debcr-reconstruction` if present. Do not use `git rm`. `git status` will then show `deleted: debcr-reconstruction`, which is expected. Set the license field to MIT in `pyproject.toml` (the `LICENSE` file already exists; never edit it).
  Check: `pip install -e .` succeeds and `python -c "import pcm_qar"` works.

### Phase B — Scoring

- [x] **Step 4 — Image loading.**
  Move `quality/quality/io.py` to `src/pcm_qar/loader.py` (`load_image`, `crop_border`). Remove the `import config`; take constants from `pcm_qar.config`. Supported: bmp, png, tif/tiff, jpg; 8-bit and 16-bit; grayscale and RGB; multi-page tif uses the first page.
  Check: loading each demo image returns a 2D float array in [0, 1].

- [x] **Step 5 — Metrics.**
  Move `sharpness.py`, `noise.py`, `exposure.py`, `mathutils.py` into `src/pcm_qar/metrics/`. Fix imports only. Delete diagnostics that are not one of the 9 metrics from the public path if unused (keep `relative_sharpness` only if something still needs it).
  Check: on the image `quality/images/1.bmp`, the 9 raw metric values equal the values computed by the OLD code (write a one-off comparison in a temp dir, then delete it).

- [x] **Step 6 — Config.**
  Write `src/pcm_qar/config.py`: constants only. Include the analysis constants from the old `config.py` (border crop, Laplacian scale, spectral cutoff, slope band, edge percentile and radius, noise patch size and percentile, clipping thresholds), `METRIC_NAMES` (order fixed: laplacian_variance, spectral_energy, spectral_slope, edge_width, snr_db, clipping_fraction, dynamic_range, mean_brightness, rms_contrast), `DIRECTIONS` (H for all except edge_width and clipping_fraction which are L; this follows the poster), `DEFAULT_THRESHOLD = 7.0`, `RATING_MAX = 10.0`, `RIDGE_LAMBDA = 0.01`, `MIN_CALIBRATION_IMAGES = 9`, `RECOMMENDED_CALIBRATION_IMAGES = 10`, `IMAGE_EXTENSIONS`, `PATCH_SIZE = 128`, `DEBCR_WEIGHTS_URL` and `DEBCR_WEIGHTS_SHA256` (from step 2). Remove all old calibration, anchor, geometric-mean and critical-cap constants.
  Check: `python -c "import pcm_qar.config"` works; no `/home` strings in the file.

- [x] **Step 7 — Feature extraction.**
  `features.py`: `extract_features(path) -> dict[str, float]` (load, crop, run the three metric groups, return the 9 values in `METRIC_NAMES` order) and `features_vector(...)`. Replace NaN and inf with safe finite values (document the rule in `developer.md`). Raise a clear `ImageReadError` for unreadable files.
  Check: returns 9 finite floats for every demo image.

- [x] **Step 8 — Weights file and scoring.**
  `weights.py`: dataclass `Calibration` with `metric_names, weights, mins, maxs, directions, n_images, rating_max, ridge_lambda, train_rmse, train_mae, train_spearman, package_version`; `save(path)`, `load(path)` with strict validation (9 metrics, weights >= 0, sum to 1 within 1e-6, mins < maxs or flagged constant, schema version field). `scoring.py`: `normalise(features, calibration)` (min-max, flip for L, clip to [0, 1]; constant metric gives 0.5) and `score(features, calibration) = 10 * dot(w, f)`, in [0, 10]. See `developer.md` for the exact JSON schema.
  Check: round-trip save/load equality; a hand-made calibration gives the expected score for a hand-made feature vector.

- [x] **Step 9 — Calibration.**
  `calibrate.py`: `run_calibration(images_dir, ratings_csv, out_path)`. Rules: CSV needs columns `image` and `rating` (extra columns ignored, header case-insensitive); images matched by file name relative to `images_dir`; any N; ratings must be within [0, rating_max]; skip and report missing or unreadable images; stop with a clear message if fewer than 9 usable images remain (suggest 10 or more) or if all ratings are identical; warn if the rating spread is under 3 points (tell the user to rate a wider range). Compute per-metric min and max over usable images, build F (N x 9), fit `w` minimising `(1/N) * sum_j (10 * F_j . w - r_j)^2 + lambda * ||w - 1/9||^2` subject to `w >= 0, sum(w) = 1` by projected gradient descent onto the simplex using step `1/L` (no SciPy), with enough iterations to converge (tolerance recorded). Report train RMSE, MAE and Spearman. Write `weights.json`. Never mutate package files.
  Check: with N = 9, 10, 37 and 120 synthetic rows the fit runs and weights satisfy the constraints.

- [x] **Step 10 — Unit tests for scoring and calibration.**
  `tests/conftest.py` (helper to make synthetic images in `tmp_path`), `test_loader.py`, `test_features.py`, `test_scoring.py`, `test_calibrate.py` covering: any N, name matching independent of file names, missing image skipped, too few images, identical ratings, out-of-range rating, constant metric, weight constraints, recovery of known weights from noise-free synthetic data.
  Check: `pytest -q tests -m "not slow"` passes.

### Phase C — Commands for scoring and calibration

- [x] **Step 11 — CLI: `score` and `calibrate`.**
  `cli.py` with `argparse` (no extra dependency), `main(argv=None)` returning an exit code. `pcm-qar score IMAGE [--weights weights.json]` prints `Image: ... Quality Score: x.xx/10`. `pcm-qar calibrate IMAGES_DIR RATINGS_CSV [--out weights.json]` prints a short report (images used, skipped, weights table, train error) and where `weights.json` was saved. Errors print a one-line human message and exit code 2 (no Python tracebacks for expected problems). Add `--version`.
  Check: `pcm-qar calibrate` and `pcm-qar score` run on temp data.

- [x] **Step 12 — Demo data.**
  Move the 10 images from `quality/images/` to `examples/demo/images/` (keep names 1.bmp ... 10.bmp) and `quality/ratings.csv` to `examples/demo/ratings.csv`. Use plain `mv` (`git mv` would stage the change, which is not allowed). Run `pcm-qar calibrate examples/demo/images examples/demo/ratings.csv --out <temp>/weights.json` and `pcm-qar score` on each image (weights in temp). Keep the numbers for step 25. Delete the temp `weights.json`.
  Check: calibration succeeds on the demo set; no `weights.json` inside the repo.

### Phase D — Sorting

- [x] **Step 13 — Sorting without restoration.**
  `sorting.py`: `run_sort(session_dir, weights_path, threshold, out_dir=None, restore=True)`. Default `out_dir` = a NEW folder next to the session folder named `<YYYY-MM-DD_HH-MM-SS>_sorted` (local time when the run starts; if it already exists append `_2`, `_3`, ...). A run never overwrites an earlier run. If `--out` is given and that folder exists and is not empty, exit 2 and ask for another name. Create `good/` and `bad/` (and `restored/` when restore is on). Scan the session folder non-recursively, ignore non-image files and hidden files, process in sorted order. Score each image; `score >= threshold` goes to `good/`, otherwise to `bad/`. COPY files (never move or modify originals), keep original file names; on a name clash add a numeric suffix. Write `scores.csv` with columns `image,score,destination,restored_file,status`. One failing image is logged in `scores.csv` as `status=error: <reason>` and processing continues. Print a progress line per image and a final summary (counts of good, bad, restored, errors). Refuse to run if the output folder is inside the session folder.
  Check: works on a temp session of 20 synthetic images including one corrupt file and one `.txt` file.

- [x] **Step 14 — CLI `sort` (scoring part) and tests.**
  Add `pcm-qar sort SESSION_DIR --threshold 7 [--weights weights.json] [--out DIR] [--no-restore]`. If `weights.json` is missing, exit 2 with: run `pcm-qar calibrate` first. `tests/test_sort.py` covers threshold edge (score exactly equal goes to good), clash names, corrupt file, empty folder (clear message), originals untouched.
  Check: `pytest -q tests -m "not slow"` passes.

### Phase E — Restoration with DeBCR (output kept exactly as the model produces it)

- [x] **Step 15 — `restore/prepare.py`.**
  Load any supported image, convert to 2D float grayscale with the same conversion as `loader.py` (use the original 16-bit depth when present), pad by reflection to a size that is a multiple of 128 in both dimensions (images smaller than 128 are padded up to 128; never resize or crop), and return the padded array plus the original shape and the patch grid (rows, cols). Produce the DeBCR input exactly as step 2 found it must be; if the `debcr` library has its own preprocessing helper that gives the same result, use it.
  Check: sizes 100x100, 128x128, 300x517, 1024x1360 all give correct pad and grid.

- [x] **Step 16 — `restore/runner.py`.**
  Run DeBCR inference in-process with the `debcr` Python API as verified in step 2. Import `debcr` and TensorFlow lazily (inside functions) so that scoring and sorting work without the `restore` extra. Load the model once per `sort` run and reuse it for all images. Use the CPU unless a GPU is visible; silence TensorFlow log noise. `<home>` is the env var `PCM_QAR_HOME`, else the platform user-data folder (Linux `~/.local/share/pcm-qar`, macOS `~/Library/Application Support/pcm-qar`, Windows `%LOCALAPPDATA%\pcm-qar`). Weights are looked up in env var `PCM_QAR_WEIGHTS_DIR`, else `<home>/weights/` (where `setup` puts them). Nothing may depend on where the pcm-qar repo or package is located. Raise a clear error if the weights are missing (tell the user to run `pcm-qar setup`). Temporary files go to a `tempfile.TemporaryDirectory` that is removed even on failure.
  Check: restores one prepared demo image and returns an array of the padded shape.

- [x] **Step 17 — `restore/postprocess.py`.**
  Stitch patches back (same row-major order DeBCR uses, verify with a test using a known pattern), crop to the original size, convert to an image file. No blending, no contrast stretching. Conversion: clip to the model's value range and scale linearly to 8-bit PNG (or keep 16-bit if the input was 16-bit); document the exact rule in `developer.md`.
  Check: stitch then crop of a synthetic known array reproduces it exactly for several sizes.

- [x] **Step 18 — Restoration inside `sort`.**
  For each image sent to `bad/`, run prepare, runner, postprocess and save `restored/<stem>.png`; if two inputs share a stem, use `<stem>_<ext>.png`. Fill `restored_file` and `status` in `scores.csv`. A restoration failure does not stop the session: the image stays in `bad/`, status says `restore-failed: <reason>`. Before processing, if restoration is on but TensorFlow or the weights are missing, exit 2 immediately with the fix (`pip install ".[restore]"`, `pcm-qar setup`, or use `--no-restore`).
  Check: on a temp session with demo images, `bad/` images have matching files in `restored/`.

- [x] **Step 19 — `setup` and `check` commands.**
  `environment.py`: `pcm-qar setup` downloads only the trained DeBCR weights (`DEBCR_WEIGHTS_URL`) into `<home>/weights/` (use `urllib`, show progress, verify `DEBCR_WEIGHTS_SHA256`, never overwrite a good existing download, support `--home DIR` and the env var `PCM_QAR_HOME`). It installs no packages. Running it twice is safe. `pcm-qar check` prints a table: Python version, numpy, Pillow, TensorFlow, `debcr` version, weights, and a tiny end-to-end self-test (score a generated image; restore a generated 128x128 image) with OK or FAIL and the fix for each FAIL. Exit code 0 only if all required parts are OK (restore parts are optional only when TensorFlow is not installed, shown as SKIPPED).
  Check: `pcm-qar check` on this machine prints OK for everything.

- [x] **Step 20 — End-to-end and restore tests.**
  `tests/test_restore.py` (mark `slow`; skipped automatically if TensorFlow or weights are missing): prepare and postprocess round trip, and one real restoration on a 128x128 crop. Add an end-to-end test of `sort` with restoration on a tiny session. Register the `slow` marker in `pyproject.toml`.
  Check: `pytest -q tests` passes (including slow tests on this machine).

### Phase F — Robustness and portability

- [x] **Step 21 — Robustness pass.**
  Verify and fix with tests: 8-bit and 16-bit images, grayscale and RGB, png/tif/bmp/jpg, image sizes 64x64 up to 4000x4000, not multiple of 128, very small image (below the minimum used by the metrics gives a clear per-image error, not a crash), file names with spaces and non-ASCII characters, session folder with 600 files (time it; print progress), read-only session folder, output folder that already exists, Windows-style path handling through `pathlib`, running from any working directory, `calibrate` with 100 rated images and with extra unrated images in the folder.
  Check: all the above covered by tests or one documented manual run (record the timing numbers in `developer.md` section "Performance").

- [ ] **Step 22 — Version pinning and clean-install proof.**
  Pin exact versions in `pyproject.toml` for numpy, Pillow, and the `restore` extra (TensorFlow and whatever DeBCR needs), based on what you actually tested. Create a brand-new venv outside the repo, run `pip install -e ".[restore,dev]"`, `pcm-qar setup`, `pcm-qar check`, `pytest -q tests`. Record Python versions tested in `developer.md`. Also prove the install does not depend on the checkout: copy the repo to a temp folder, run a NON-editable `pip install ".[restore]"` from the copy in another fresh venv, delete the copy, then from a different working directory run `pcm-qar setup`, `pcm-qar check`, `pcm-qar calibrate` and `pcm-qar sort` on a copy of the demo data.
  Check: all four commands succeed in the fresh venv.

### Phase G — Cleanup, documents, final

- [ ] **Step 23 — Remove the old code.**
  Delete `quality/` (all of it, including `CALIBRATION_REPORT.*`, `calibration_results.json`, old `config.py`, `calibrate.py`, `final_validation.py`, `quality_score.py`) and `run_debcr.sh`. Make sure nothing else refers to them.
  Check: `grep -r "quality/" --include="*.py" --include="*.md" --include="*.toml" .` returns nothing relevant; tests still pass.

- [ ] **Step 24 — Make `developer.md` match reality.**
  Every file and folder listed in `developer.md` exists, and every file in the repo (except caches) is listed. Fill every `{{...}}` placeholder. Update libraries and versions, CLI options, JSON schema, algorithms, the "Decisions" log and the "Performance" numbers. Remove statements that turned out false.
  Check: a script in a temp dir lists repo files and diffs them with the tree in `developer.md`; no difference; no `{{` left.

- [ ] **Step 25 — Make `README.md` match reality.**
  Run every command written in `README.md` literally, in a fresh clone-like state. The one command you cannot test is `pip install "pcm-qar[restore] @ git+https://github.com/azam-alif/pcm-qar"` (it works only after the owner pushes); check its syntax and leave it as written. Replace placeholders `{{PYTHON_VERSIONS}}`, `{{CALIBRATE_OUTPUT}}`, `{{SORT_OUTPUT}}`, `{{DEMO_SCORES_TABLE}}` and `{{DEBCR_WEIGHTS_NOTE}}` and `{{GPU_NOTE}}` with real values and real printed output from this machine. Fix any command, option name or message that differs from the program.
  Check: `grep -n "{{" README.md developer.md` returns nothing; commands in README run without error.

- [ ] **Step 26 — Final cleanup and self-delete.**
  Delete `__pycache__`, `.pytest_cache`, `*.egg-info`, `build/`, `dist/`, any `*_sorted` folder, any `weights.json` inside the repo, and temp venvs you created (the DeBCR download in the user data folder is outside the repo and may stay). Run `git status --short` and confirm only the intended changes appear (new files including `LICENSE`, deleted `quality/`, `run_debcr.sh`, `.gitmodules` and `debcr-reconstruction`, edited `README.md`, `.gitignore`); confirm `git log` has no new commits by you. Last action of all: delete `prepare.md` itself.
  Check: `ls` shows no `prepare.md`; `git status --short` shows no stray files; nothing was committed.

## BLOCKERS

(none yet)
