# pcm-qar — Phase-Contrast Microscopy Quality Assessment and Restoration

Phase-contrast microscopy image quality assessment and restoration using reference-free metrics and DeBCR.

Run the **DeBCR** (Denoising, Deblurring, and optical Deconvolution) model
**offline without a GPU** on a single phase-contrast microscopy image, and measure
the **quality score** of any image using reference-free metrics.

This repository contains:

| Directory / file | Purpose |
|---|---|
| `run_debcr.sh` | End-to-end CPU pipeline: prepare → preprocess → DeBCR inference → postprocess |
| `quality/` | Standalone reference-free microscopy image quality scorer (0–10 score, no neural network) |
| `debcr-reconstruction/` | DeBCR source submodule (https://github.com/leeroyhannover/DeBCR) |

---

## 0. Clone this directory

```bash
git clone --recurse-submodules https://github.com/azam-alif/ICPS.git pcm-qar
cd pcm-qar
```

> The `--recurse-submodules` flag clones the DeBCR submodule into
> `debcr-reconstruction/`. If you already cloned without it, run:
> ```bash
> git submodule update --init --recursive
> ```

---

## Prerequisites

The pipeline in `run_debcr.sh` is hard-wired to the following paths on this
machine (edit the script if you run it elsewhere):

| Item | Path |
|---|---|
| Python interpreter (micromamba env `debcr`, CPU TensorFlow) | `/home/azam/micromamba/envs/debcr/bin/python` |
| Image preparation script | `/home/azam/test/prepare_debcr_image.py` |
| DeBCR preprocessing | `/home/azam/test/DeBCR/preproc_DeBCR.py` |
| DeBCR inference (tester) | `/home/azam/test/DeBCR/tester_DeBCR.py` |
| DeBCR weights (2D denoising) | `/home/azam/test/DeBCR/weights/2D_denoising/` |
| Postprocessing script | `/home/azam/Downloads/debcr_postprocess.py` |

Required Python packages in the `debcr` environment: **numpy**, **Pillow**,
and **TensorFlow (CPU)**. No GPU or CUDA is needed.

Make the script executable once:

```bash
chmod +x run_debcr.sh
```

---

## Part A — Get a quality score for any image

The `quality/` directory is a standalone, reference-free microscope image
quality scorer. It returns a score on a 0–10 scale from the image pixels alone
(sharpness, noise, exposure/contrast — no reference image, no training data,
no neural network). See `quality/README.md` for the full internals.

### Run on one image

From this repository root (`pcm-qar/`):

```bash
python quality/quality_score.py quality/images/1.bmp
```

Example output:

```
Image: quality/images/1.bmp
Quality Score: 6.95/10
```

If your default Python lacks numpy/Pillow, use the environment that has them:

```bash
/home/azam/micromamba/envs/debcr/bin/python quality/quality_score.py quality/images/1.bmp
```

### Run on many images (shell loop)

```bash
for f in quality/images/*.bmp; do
    python quality/quality_score.py "$f"
done
```

### Collect scores into a file

```bash
for f in quality/images/*.bmp; do
    python quality/quality_score.py "$f" >> scores.txt
done
```

### Interpreting the score

- Range: **0 to 10** (higher is better).
- Verdicts: **≥ 7.0 = Good**, **4.0–6.99 = Borderline**, **< 4.0 = Bad**.
- Critical failure cap: extreme clipping (>15% of pixels) or SNR below 6 dB
  caps the score at **3.9**.
- The score measures physical signal integrity (sharpness, noise, exposure),
  not whether the image shows the biology of interest.

---

## Part B — Enhance / restore an image using DeBCR (offline, CPU)

`run_debcr.sh` runs a 4-stage DeBCR **2D denoising** pipeline on one image and
writes a restored PNG, a diagnostics PNG, and a JSON report.

### Basic usage

```bash
./run_debcr.sh /path/to/your/image.tif
```

### With a custom output directory

```bash
./run_debcr.sh /path/to/your/image.tif /home/azam/test/my_output
```

If omitted, the output base defaults to
`/home/azam/test/debcr_<IMAGE_STEM>`, where `<IMAGE_STEM>` is the input file
name without its extension.

### What the script does (4 stages)

| Stage | Script | What happens |
|---|---|---|
| **[1/4] Preparing image** | `prepare_debcr_image.py` | Converts the input image to a DeBCR-compatible TIFF (`<stem>_debcr_compatible.tif`) in the `input/` folder. |
| **[2/4] Preprocessing** | `DeBCR/preproc_DeBCR.py` | Splits the TIFF into patches and normalizes them into an `.npz` file (`<stem>_debcr_compatible.npz`) in the `preproc/` folder. |
| **[3/4] Running DeBCR inference** | `DeBCR/tester_DeBCR.py` | Runs the 2D denoising model (CPU) on the preprocessed patches and writes `results.npz` to the `results/` folder. |
| **[4/4] Postprocessing** | `debcr_postprocess.py` | Stitches patches back to full size, restores original dimensions, and writes the restored image, diagnostics, and report to the `postprocessed/` folder. |

The patch grid (rows × cols) is computed automatically from the prepared TIFF
size (patch size = 128 px): `rows = height // 128`, `cols = width // 128`.

### Output directory structure

Given input `image.tif` and default output base:

```
/home/azam/test/debcr_image/
├── input/
│   └── image_debcr_compatible.tif
├── preproc/
│   └── image_debcr_compatible.npz
├── results/
│   └── results.npz
└── postprocessed/
    ├── image_23_restored.png      # restored (enhanced) image
    ├── image_23_diagnostics.png   # diagnostic figure
    └── report.json                # metrics report in JSON
```

Use **`postprocessed/image_23_restored.png`** as the enhanced/restored image.

### Example

```bash
# Clone once
git clone --recurse-submodules https://github.com/azam-alif/ICPS.git pcm-qar
cd pcm-qar
chmod +x run_debcr.sh

# 1) Score the original image
python quality/quality_score.py my_image.tif

# 2) Enhance/restore with DeBCR (CPU, no GPU)
./run_debcr.sh my_image.tif

# 3) Score the restored image to compare
python quality/quality_score.py /home/azam/test/debcr_my_image/postprocessed/image_23_restored.png
```

---

## Troubleshooting

| Problem | Likely cause | Fix |
|---|---|---|
| `Error: Image file not found: ...` | Wrong path or missing file | Check the image path; use an absolute path |
| `ModuleNotFoundError: No module named 'numpy'` / `PIL` | Wrong Python interpreter | Run with `/home/azam/micromamba/envs/debcr/bin/python` |
| Script fails at DeBCR inference | Weights missing or path wrong | Verify `/home/azam/test/DeBCR/weights/2D_denoising/` exists |
| Output images look wrong / size mismatch | Original dimensions not restored | Confirm the postprocess step received `--original-height` / `--original-width` (handled automatically by the script) |
| Non-zero exit code | Invalid arguments | Usage: `./run_debcr.sh <image_path> [output_base_dir]` |

---

## Notes

- `run_debcr.sh` is configured for **CPU-only, offline** execution (no GPU,
  no CUDA). It uses the `debcr` micromamba environment at
  `/home/azam/micromamba/envs/debcr/bin/python`.
- Several paths in the script are absolute and point to `/home/azam/...`. If
  you copy this setup to another machine, edit `run_debcr.sh` and update
  `PYTHON`, the DeBCR script paths, the weights path, and the postprocess
  script path to match your system.
- DeBCR model details (network, training, weights, example datasets) are in
  `debcr-reconstruction/README.md` (the DeBCR submodule).
- Quality scoring details are in `quality/README.md`.

## Related documents

- `quality/README.md` — complete quality scorer usage guideline
- `debcr-reconstruction/README.md` — upstream DeBCR documentation