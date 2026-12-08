# Microscopy Image Quality Score (standalone)

Minimal, standalone implementation of the microscopy image quality assessment
pipeline. Given one microscopy image, it prints a quality score on a 0-10
scale:

```
python quality_score.py images/1.bmp
Image: images/1.bmp
Quality Score: 6.95/10
```

## What the program does

It assesses the *technical* quality of a light-microscopy image from its pixels
alone — no reference image, no training data, no neural network. The pipeline:

1. Loads the image (BMP, PNG, JPG, TIFF; 8-bit and 16-bit) and converts it to
   normalized grayscale luminance (`Y = 0.299 R + 0.587 G + 0.114 B`) in [0, 1].
2. Crops a 2% border to remove scale bars and edge artifacts.
3. Computes nine raw physical/spectral metrics:
   - Sharpness: Laplacian variance, spectral energy fraction, spectral slope,
     edge 10–90% rise width
   - Noise: SNR (dB) from Immerkaer/flat-patch noise estimation
   - Exposure/contrast: clipping fraction, dynamic range, RMS contrast,
     mean brightness
4. Maps each metric to a sub-score in [0, 1] through calibrated anchor ramps.
5. Combines sub-scores with calibrated weights using a weighted geometric mean
   (quality is a conjunction: one weak property pulls the total down).
6. Applies the critical-failure cap (severe clipping or SNR < 6 dB caps the
   score at 3.9) and returns the final score rounded to 3 decimals (printed
   with 2 decimals).

The calibration (weights and anchors) is preserved exactly from the source
project in `config.py`.

## Files in this directory

| File | Responsibility |
|------|----------------|
| `quality_score.py` | Command-line entry point: loads one image, runs the pipeline, prints `Image:` and `Quality Score:`; handles invalid paths and unsupported formats. |
| `config.py` | All tunable parameters: calibrated weights, anchors, critical-failure thresholds, verdict boundaries, aggregation mode. |
| `quality/__init__.py` | Package marker for the `quality` package. |
| `quality/io.py` | Image loading, luminance conversion, border cropping, dimension validation (Pillow + NumPy). |
| `quality/mathutils.py` | Pure-NumPy signal utilities: 2D convolution, FFT Gaussian blur, block downsampling, kernels (Laplacian, Sobel, Immerkaer). |
| `quality/sharpness.py` | Sharpness metrics: Laplacian variance, spectral energy, spectral slope, edge width, relative sharpness. |
| `quality/noise.py` | Noise metrics: Immerkaer sigma, flat-region noise, percentile SNR (dB). |
| `quality/exposure.py` | Exposure metrics: clipping fraction, dynamic range, RMS contrast, mean brightness. |
| `quality/scoring.py` | Anchor-ramp sub-scores, weighted geometric/arithmetic aggregation, critical cap, verdict, limiting factor. |
| `quality/report.py` | Detailed terminal table and JSON report formatter (importable; not used by the minimal CLI output). |
| `README.md` | This documentation. |

Intentionally *not* included: experiments, figures, paper, validation results,
calibration logs, test suite, simulation code, and `ratings.csv` (the human
ratings in this directory are independent reference data and are never used by
the scoring algorithm).

## Required Python packages

- numpy (≥1.24)
- Pillow (≥9.5)

No SciPy, OpenCV, or scikit-image is required. Use the existing Python
environment that already has these packages; do not create a new environment.

## How to run

On one image (run from this directory, `ICPS/Icps/`):

```bash
python quality_score.py images/1.bmp
```

Example output:

```
Image: images/1.bmp
Quality Score: 6.95/10
```

If your default Python lacks numpy/Pillow, use the existing environment that
has them, e.g.:

```bash
/home/azam/microscopy-image-quality/.venv/bin/python quality_score.py images/1.bmp
```

On multiple images (shell loop):

```bash
for f in images/*.bmp; do
    python quality_score.py "$f"
done
```

Or, to collect scores into a file:

```bash
for f in images/*.bmp; do
    python quality_score.py "$f" >> scores.txt
done
```

## Interpreting the quality score

- Range: 0 to 10 (higher is better).
- Verdict boundaries: ≥ 7.0 = Good, 4.0–6.99 = Borderline, < 4.0 = Bad.
- If an image has extreme clipping (>15% of pixels) or SNR below 6 dB, the
  score is capped at 3.9 (critical failure).
- The score measures physical signal integrity (sharpness, noise, exposure),
  not whether the field shows the biology of interest.

## Troubleshooting

| Problem | Likely cause | Fix |
|---------|--------------|-----|
| `ModuleNotFoundError: No module named 'numpy'` (or PIL) | Default Python lacks required packages | Run with an environment that has numpy and Pillow, e.g. the source project's `.venv/bin/python` |
| `Error: Image file not found: ...` | Path is wrong or file missing | Check the path; run from `ICPS/Icps/` or use an absolute path |
| `Error loading image '...': cannot identify image file` | Unsupported or corrupt format | Only jpg/png/bmp/tif are supported; verify the file is a valid image |
| `Error: Image dimensions (...) are smaller than required minimum (64x64)` | Image too small | Provide an image with both dimensions ≥ 64 pixels |
| Non-zero exit code | Invalid arguments or load failure | Usage: `python quality_score.py <image_path>` (exactly one argument) |

The human ratings in `ratings.csv` are independent reference data and are not
input to the scoring algorithm; scores produced here are computed purely from
the image pixels.