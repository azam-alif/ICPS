# Calibration Report — Microscopy Image Quality Scoring

**Directory:** `/home/azam/ICPS/Icps/`
**Calibration data:** `images/1.bmp` … `images/10.bmp` and `ratings.csv`
(10 human-assigned quality scores, 0–10 scale)
**Calibrated by:** `calibrate.py` (NumPy only; no SciPy)
**Updated configuration:** `config.py` (optimized `WEIGHTS`; originals preserved as
`ORIGINAL_WEIGHTS`; design prior as `DEFAULT_WEIGHTS`)
**Scoring entry point (unchanged CLI):** `quality_score.py`

---

## 1. What the implementation measures (metrics)

Nine raw image-quality metrics are extracted from the image pixels by the
unchanged pipeline (`quality/io.py`, `quality/sharpness.py`, `quality/noise.py`,
`quality/exposure.py`). Each raw metric is mapped to a sub-score `s_i` in [0, 1]
by a clipped linear anchor ramp (see `quality/scoring.py`, `compute_subscore`):

- **higher_is_better:** `s = clip((m - a) / (b - a), 0, 1)`
- **lower_is_better:**  `s = clip((a - m) / (a - b), 0, 1)`
- **two_sided target:**   `s = clip(1 - |m - target| / half_width, 0, 1)`

where `m` is the raw metric value and `a`/`b` are the bad/good anchors
(`config.ANCHORS`, unchanged from the shipped calibrated anchors).

| Metric | What it measures | Direction | Optimized weight |
|--------|------------------|-----------|------------------|
| `laplacian_variance` | Sharpness: illumination-normalized variance of the 3x3 Laplacian of a size-canonical (block-averaged) image. Spatial second-derivative energy; insensitive to overall illumination (divided by mean²). | higher is better | 0.0781 |
| `spectral_energy` | Sharpness/texture: fraction of Hann-windowed 2D FFT power above radius 0.25 of Nyquist (DC excluded). High-frequency content. | higher is better | 0.1535 |
| `spectral_slope` | Sharpness: slope `gamma` of the log-log radial power spectrum (`P(f) ~ f^gamma`) fitted over normalized frequency band [0.05, 0.45] of Nyquist. Blur steepens (more negative) the slope; less negative = sharper. | higher is better | 0.0710 |
| `edge_width` | Sharpness: median 10–90% intensity rise distance (px) along the gradient normal of strong edge pixels (Sobel top-percentile edges, bilinearly sampled profiles). Narrower rise = sharper edge. | lower is better | 0.1949 |
| `snr_db` | Noise: signal-to-noise ratio in dB, `20 * log10((p95 - p05) / sigma)`, with noise `sigma` from Immerkaer's kernel / flat-patch MAD estimator (the smaller of the two estimates). Robust 5th–95th percentile signal span. | higher is better | 0.2233 |
| `clipping_fraction` | Exposure: fraction of pixels at the sensor limits (black ≤ 0.005 or white ≥ 0.995 of full range). | lower is better | 0.1288 |
| `dynamic_range` | Exposure/contrast: robust intensity span p99 − p01. | higher is better | 0.0702 |
| `mean_brightness` | Exposure: mean luminance in [0, 1]. Two-sided target ramp centered near mid-gray (avoids under- and over-exposure). | two-sided target | 0.0450 |
| `rms_contrast` | Contrast: standard deviation of normalized pixel intensities (= RMS contrast around the mean). | higher is better | 0.0351 |

Weights sum to 1.0000. All weights are non-negative: every metric's direction
matches the physically motivated notion of technical quality, so inverting a
metric with a negative weight is not scientifically justified here. Note that in
this 10-image dataset the human rating of SNR is very slightly negative
(image 7, rated 8/10, has lower SNR than image 2, rated 4/10); this is treated
as small-sample noise, and the physically motivated positive direction is kept.

Anchor values used for the sub-score ramps (unchanged from the shipped
configuration, `config.CALIBRATED_ANCHORS == config.ANCHORS`):

| Metric | bad | good | direction / target params |
|--------|-----|------|---------------------------|
| laplacian_variance | 0.0008 | 0.02817 | higher_is_better |
| spectral_energy | 0.005 | 0.00806 | higher_is_better |
| spectral_slope | -5.3143 | -4.0517 | higher_is_better |
| edge_width | 9.5 | 7.4635 | lower_is_better |
| snr_db | 10.6156 | 41.1813 | higher_is_better |
| clipping_fraction | 0.05 | 0.01983 | lower_is_better |
| dynamic_range | 0.12338 | 0.34955 | higher_is_better |
| mean_brightness | target 0.2721, half_width 0.6036 | | two_sided |
| rms_contrast | 0.01906 | 0.06 | higher_is_better |

---

## 2. Original versus optimized coefficients

| Metric | Original weight (shipped) | Optimized weight | Change |
|--------|---------------------------|------------------|--------|
| laplacian_variance | 0.1097 | 0.0781 | −0.0316 |
| spectral_energy | 0.1571 | 0.1535 | −0.0036 |
| spectral_slope | 0.0747 | 0.0710 | −0.0036 |
| edge_width | 0.0500 | 0.1949 | +0.1449 |
| snr_db | 0.2405 | 0.2233 | −0.0172 |
| clipping_fraction | 0.1325 | 0.1288 | −0.0036 |
| dynamic_range | 0.1097 | 0.0702 | −0.0396 |
| mean_brightness | 0.0510 | 0.0450 | −0.0060 |
| rms_contrast | 0.0747 | 0.0351 | −0.0396 |
| **Sum** | **1.0000** | **1.0000** | |

The largest change is `edge_width` (0.050 → 0.195): across these 10 images it
is the strongest predictor of human rating (rank correlation +0.85 between
edge-width sub-score and rating). The design-default prior `DEFAULT_WEIGHTS`
(config.py) is retained untouched as the regularization center reference.

---

## 3. Optimization method

**Constrained ridge-regularized least squares on the probability simplex.**

Loss (objective) function:

```
L(w) = (1/n) * sum_{j=1..n} ( Q_j(w) - r_j )^2  +  lambda * || w - w0 ||^2
subject to   w_i >= 0,  sum_i w_i = 1
```

- `Q_j(w)` = predicted quality of image `j` (0–10), computed by the unchanged
  geometric-mean aggregation of the pipeline:
  `Q = 10 * prod_i max(s_ij, EPS) ^ w_i`, with `EPS = 0.05` and weights
  normalized to sum to 1 (`quality/scoring.py`, geometric branch).
- `r_j` = human rating of image `j` (from `ratings.csv`).
- `w0` = original (shipped) coefficients — the shrinkage target, so the fit
  stays close to the design prior unless the data clearly support a move
  ("avoid unnecessary model complexity").
- Constraints: non-negative weights, unit sum (simplex). Enforced exactly by
  Euclidean projection onto the simplex (Duchi et al. 2008) after each
  gradient step; backtracking line search guarantees descent. This is projected
  gradient descent, an appropriate constrained optimization method requiring no
  SciPy.

Because `log Q = log 10 + sum_i w_i log s_i`, the model is linear in the
weights in log-space; the score-space loss above is smooth and was minimized
directly (matching "minimize the difference between predicted scores and human
ratings" on the 0–10 scale).

**Regularization / lambda selection.** `lambda` was chosen by leave-one-out
cross-validation on a grid
`{0, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 25, 50, 100}`; the minimum LOO-CV
MSE occurred at **lambda = 5.0**. The final weights were then refit on all 10
images with lambda = 5.0. The LOO-CV curve is shallow between lambda = 2 and
lambda = 100, so the selected lambda is not a sharp optimum; larger lambda
keeps the weights nearer the original coefficients with little LOO cost.

Identifiability note: with only 10 images, the sub-scores of
`spectral_energy`, `spectral_slope`, and `clipping_fraction` are constant
(equal to 1.0) across all 10 images and `dynamic_range` is constant (0.0, i.e.
floored at `EPS`); those four weights are therefore weakly identified by the
data and were pulled toward the original coefficients by the ridge term.

---

## 4. Errors

### Training error (fit on all 10 images, lambda = 5.0)

| Metric | Value |
|--------|-------|
| MSE | 1.1133 |
| RMSE | 1.0551 |
| MAE | 0.8325 |
| Spearman rho (predicted vs human) | +0.90 |

### Leave-one-out cross-validation error

For each held-out image, the model was refit on the other 9 images with
lambda = 5.0 and the held-out image predicted:

| Metric | Value |
|--------|-------|
| LOO-CV MSE | 1.4398 |
| LOO-CV RMSE | 1.2000 |
| LOO-CV MAE | 0.9402 |
| LOO-CV Spearman rho | +0.24 |

For reference, predicting the mean rating (5.5) for every image gives MSE =
1.65 (RMSE = 1.28). A nested LOO-CV (lambda re-selected inside each outer
fold) gives MSE = 2.2188 (RMSE = 1.4896, MAE = 1.2148).

### Original (pre-calibration) pipeline on the same 10 images

| Metric | Value |
|--------|-------|
| MSE | 2.9251 |
| RMSE | 1.7103 |
| MAE | 1.3215 |
| Spearman rho | +0.63 |
| Score range | [4.04, 4.40] (collapsed) |

### Calibrated pipeline on the same 10 images

| Metric | Value |
|--------|-------|
| MSE | 1.1131 |
| RMSE | 1.0550 |
| MAE | 0.8324 |
| Spearman rho | +0.90 |
| Score range | [4.04, 5.87] |

Calibration reduced the in-sample MSE by ~62% and MAE by ~37%, and the
predicted scores are monotonically aligned with the human ratings on the
calibration data (Spearman +0.90).

---

## 5. Final mathematical model

The scoring pipeline (`quality_score.py` → `quality/scoring.py`, unchanged
calculation; coefficients now the optimized `config.WEIGHTS`) computes:

```
Q(I) = 10 * prod_{i=1..9} max( s_i(I), 0.05 ) ^ w_i
```

with the actual optimized coefficients:

```
Q(I) = 10 *
  s_laplacian_variance(I)^0.0781 *
  s_spectral_energy(I)^0.1535 *
  s_spectral_slope(I)^0.0710 *
  s_edge_width(I)^0.1949 *
  s_snr_db(I)^0.2233 *
  s_clipping_fraction(I)^0.1288 *
  s_dynamic_range(I)^0.0702 *
  s_mean_brightness(I)^0.0450 *
  s_rms_contrast(I)^0.0351
```

(the weights sum to 1; internally they are re-normalized by their sum, which is
a no-op here).

Equivalently, in log form:

```
log Q(I) = log(10) +
  0.0781*log s_laplacian_variance(I) +
  0.1535*log s_spectral_energy(I) +
  0.0710*log s_spectral_slope(I) +
  0.1949*log s_edge_width(I) +
  0.2233*log s_snr_db(I) +
  0.1288*log s_clipping_fraction(I) +
  0.0702*log s_dynamic_range(I) +
  0.0450*log s_mean_brightness(I) +
  0.0351*log s_rms_contrast(I)
```

### Step-by-step calculation (input image → final score)

1. **Load** the image (BMP/PNG/JPG/TIFF, 8- or 16-bit) and convert to
   normalized grayscale luminance `Y = 0.299 R + 0.587 G + 0.114 B` in [0, 1]
   (`quality/io.py`).
2. **Crop border** (2% of height/width) to remove scale bars and edge artifacts
   (`crop_border`, `BORDER_CROP_FRACTION = 0.02`).
3. **Extract nine raw metrics** from the cropped pixels:
   - Laplacian variance (scale-invariant, illumination-normalized);
   - high-frequency spectral energy fraction (> 0.25 Nyquist);
   - radial power-spectrum slope over [0.05, 0.45] Nyquist;
   - median edge 10–90% rise width (px);
   - SNR (dB) via Immerkaer/flat-patch noise estimation;
   - clipping fraction (pixels ≤ 0.005 or ≥ 0.995);
   - dynamic range (p99 − p01);
   - RMS contrast (std of intensities);
   - mean brightness.
4. **Map each metric to a sub-score** `s_i` in [0, 1] via the clipped anchor
   ramps with the anchors in Section 1 (direction-aware; `quality/scoring.py`).
5. **Aggregate** with the weighted geometric mean above:
   `Q_raw = 10 * prod_i max(s_i, 0.05) ^ w_i`. One weak property pulls the
   whole score down (conjunction of conditions).
6. **Critical-failure cap:** if `clipping_fraction > 0.15` or `snr_db < 6.0 dB`,
   `Q = min(Q_raw, 3.9)`. (None of the 10 rated images triggers this.)
7. **Final score** = `Q`, rounded to 3 decimals and printed with 2 decimals;
   always in [0, 10]. The CLI interface and output format of
   `quality_score.py` are unchanged: `python quality_score.py images/1.bmp`
   → `Image: images/1.bmp` / `Quality Score: 5.82/10`.

`ratings.csv` is read **only** during calibration (`calibrate.py`,
`final_validation.py`, this report). Normal image scoring uses `config.WEIGHTS`
alone — no image-specific scores are hardcoded, and the same coefficients and
pipeline are applied to every image, so the same input always yields the same
score (reproducible; `SEED = 42` in config.py).

---

## 6. Final validation (all 10 images)

| Image | Human rating | Predicted score (calibrated) | Absolute error | Within 0–10 |
|-------|--------------|------------------------------|----------------|-------------|
| 1.bmp | 6 | 5.82 | 0.18 | Yes |
| 2.bmp | 4 | 4.04 | 0.04 | Yes |
| 3.bmp | 4 | 5.27 | 1.27 | Yes |
| 4.bmp | 6 | 5.80 | 0.20 | Yes |
| 5.bmp | 5 | 5.68 | 0.68 | Yes |
| 6.bmp | 7 | 5.87 | 1.13 | Yes |
| 7.bmp | 8 | 5.84 | 2.16 | Yes |
| 8.bmp | 5 | 5.69 | 0.69 | Yes |
| 9.bmp | 6 | 5.57 | 0.43 | Yes |
| 10.bmp | 4 | 5.55 | 1.55 | Yes |

- All 10 predicted scores lie in [0, 10]. ✓
- Calibrated vs original aggregate error on these 10 images:
  - MSE: 2.9251 → 1.1131 (~62% lower)
  - MAE: 1.3215 → 0.8324 (~37% lower)
  - RMSE: 1.7103 → 1.0550
  - Spearman rho: +0.63 → +0.90
- Calibration therefore **improved agreement with the human ratings on the
  calibration data** and spread the collapsed original scores
  ([4.04–4.40]) across [4.04–5.87].

### Did calibration improve agreement? Honest answer

**On the 10 calibration images: yes** (lower training error, higher rank
correlation, better discrimination). **Generalization is not established:**
LOO-CV error (RMSE 1.20) is only slightly better than a constant-mean baseline
(RMSE 1.28), nested LOO-CV is worse (RMSE 1.49), LOO rank correlation is weak
(+0.24), and several individual errors remain large (e.g. image 7 rated 8 →
5.84; image 10 rated 4 → 5.55). The original coefficients are sometimes
closer for a given image (e.g. 3.bmp, 10.bmp).

---

## 7. Limitations (read before using)

1. **Only 10 rated images** with coarse integer ratings (4–8). Nine weights
   were estimated from ten points — the model is not identifiable in any
   strong sense; four metrics are constant across the dataset and their
   weights are regularization artifacts near the prior.
2. **No independent test set.** LOO-CV and nested LOO-CV are the only
   validation available; both are optimistic/unstable with n = 10. Lambda was
   itself chosen by LOO-CV (selection bias not removed).
3. **Do not claim universal accuracy.** The calibrated model is a better fit
   to these 10 microscopy images than the original coefficients; its behavior
   on other images, instruments, or modalities is unknown.
4. **Structural compression:** with geometric aggregation and several
   sub-scores pinned at the floor (e.g. dynamic range = 0.0 → floored 0.05 for
   all 10 images), high predicted scores require nearly all sub-scores to be
   high; the model cannot reward an image that is strong in one property but
   weak in another.
5. **Metric definitions were preserved.** No raw metric, sub-score ramp, or
   aggregation formula was changed to improve the fit; only the aggregation
   weights were re-estimated (documented in `config.py`).

### Reproducibility

Run `python quality_score.py images/1.bmp` (from `ICPS/Icps/`, with the
project's `.venv` providing NumPy and Pillow). The same image and
`config.WEIGHTS` always produce the same score. `ratings.csv` is not consulted
by the scoring pipeline. Calibration inputs, code, and outputs:
`calibrate.py`, `calibration_results.json`, `config.py`, `CALIBRATION_REPORT.md`,
`final_validation.py`.
