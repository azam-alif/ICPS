# pcm-qar

**Phase-contrast microscopy quality assessment and restoration.**

After an imaging session you may have 500–600 images. Checking them one by one is slow. `pcm-qar` does it for you:

1. You rate about 10 of your own images (a number from 0 to 10) in a CSV file.
2. `pcm-qar` learns what *you* call a good image (this is called **calibration**).
3. For every new session, it scores each image from 0 to 10 and sorts the images into folders:

| Folder | What goes in |
|---|---|
| `good/` | images with score **at or above** your threshold (for example 7) |
| `bad/` | images with score **below** your threshold |
| `restored/` | the `bad/` images after restoration with the DeBCR neural network |

Your original images are never changed or moved. They are only copied.

---

## 1. What you need

- Python {{PYTHON_VERSIONS}}
- Git
- An internet connection for the first setup (the DeBCR model is downloaded once)
- About 3 GB of free disk space if you want the restoration step (TensorFlow and the DeBCR model)
- {{GPU_NOTE}}

Windows, Linux and macOS are supported.

## 2. Install

```bash
git clone https://github.com/azam-alif/pcm-qar
cd pcm-qar

python -m venv .venv                 # optional but recommended
source .venv/bin/activate            # Windows: .venv\Scripts\activate

pip install ".[restore]"             # scoring + restoration
pcm-qar setup                        # downloads the trained DeBCR model (once)
pcm-qar check                        # confirms that everything works
```

You can also install straight from GitHub without cloning:

```bash
pip install "pcm-qar[restore] @ git+https://github.com/azam-alif/pcm-qar"
pcm-qar setup
```

If you only want scoring and sorting, without restoration, install with `pip install .` and add `--no-restore` when you sort.

`pcm-qar check` prints OK or FAIL for each part and tells you how to fix every FAIL.

{{DEBCR_WEIGHTS_NOTE}}

## 3. Quick start with the demo images

The repository includes 10 demo images with ratings, so you can try everything at once.

```bash
pcm-qar calibrate examples/demo/images examples/demo/ratings.csv
```

Example output:

```
{{CALIBRATE_OUTPUT}}
```

This creates `weights.json`. Now score one image:

```bash
pcm-qar score examples/demo/images/1.bmp
```

Scores of the demo images after this calibration:

{{DEMO_SCORES_TABLE}}

## 4. Use it on your own data

### Step A — Rate your images (once)

Pick **10 or more** images from your own microscope. Put them in one folder, for example `my_rated_images/`.

Create a CSV file, for example `my_ratings.csv`, with two columns named `image` and `rating`:

```csv
image,rating
img_001.tif,9
img_002.tif,2
img_003.tif,6
```

- `image` is the file name inside the folder.
- `rating` is your own score from 0 (worst) to 10 (best).
- **Use the whole range.** Include some very bad images (1–3), some middle images and some excellent ones (9–10). The program learns by comparing your images, so if all your ratings are between 5 and 6 it has little to learn from.
- 10 images is enough. More (for example 30 or 100) is allowed and makes the result more reliable. File names can be anything, and the folder may contain extra images that are not in the CSV (they are ignored).
- At least 9 rated images are required.

### Step B — Calibrate (once per microscope setup)

```bash
pcm-qar calibrate my_rated_images/ my_ratings.csv
```

This writes `weights.json` in the current folder. Use `--out other_name.json` to save it somewhere else.

Calibrate again if you change the microscope, the objective, the specimen type or the camera settings, because the meaning of "good" can change with them.

### Step C — Sort a new session

```bash
pcm-qar sort my_session/ --threshold 7
```

Example output:

```
{{SORT_OUTPUT}}
```

The results appear in a new folder next to your session folder. Its name is the date and time of the run, for example `2026-12-12_14-30-05_sorted/`. Every run makes a new folder, so earlier results are never overwritten:

```
2026-12-12_14-30-05_sorted/
  good/        images with score >= 7
  bad/         images with score < 7
  restored/    restored version of every image in bad/ (PNG, same name)
  scores.csv   every image, its score, where it went, and any problem
```

Options:

| Option | Meaning |
|---|---|
| `--threshold 7` | your cut-off score; default is 7 |
| `--weights path/to/weights.json` | use a different calibration file (default: `weights.json` in the current folder) |
| `--out folder` | choose the output folder yourself (it must not already contain files) |
| `--no-restore` | only sort into `good/` and `bad/`; skip DeBCR |

One damaged or unreadable image never stops the run. It is listed in `scores.csv` with the reason, and all other images are still processed.

### Other commands

| Command | What it does |
|---|---|
| `pcm-qar score IMAGE` | prints the score of a single image |
| `pcm-qar check` | checks the installation |
| `pcm-qar setup` | downloads the restoration model weights |
| `pcm-qar --help` | lists everything |

## 5. How the score works (short version)

For every image, 9 physical measurements are made:

- **Sharpness:** Laplacian variance, spectral energy, spectral slope, edge width
- **Noise:** signal-to-noise ratio
- **Exposure and contrast:** clipping fraction, dynamic range, mean brightness, RMS contrast

Each measurement is scaled between 0 and 1 using the lowest and highest values seen in your rated images (so that "0" is the worst of your images and "1" is the best). The 9 numbers are then combined with weights, and the weights are the part learned from your ratings:

```
Q = 10 × (w1·f1 + w2·f2 + ... + w9·f9)
```

If you picture the 9 scaled measurements as a 9-dimensional vector **f** and the weights as a vector **w**, the score is simply `10 × (w · f)`. The weights are never negative and add up to 1, so the score always stays between 0 and 10.

Because the scaling comes from your rated images, the score tells you "how close is this image to the best and worst of *my* examples". A score is therefore comparable only with images made under similar conditions.

The restoration uses **DeBCR** (a physics-informed neural network). It works on 128 × 128 pixel tiles, so faint tile edges can sometimes be visible in `restored/`. The program keeps the network output exactly as it is.

## 6. Troubleshooting

| Message or problem | What to do |
|---|---|
| `need at least 9 rated images` | add more rated images to the CSV |
| `all ratings are identical` | rate a wider range of images |
| `weights file not found` | run `pcm-qar calibrate` first, or pass `--weights` |
| `TensorFlow is not installed` | `pip install -e ".[restore]"`, or use `--no-restore` |
| `DeBCR weights not found` | run `pcm-qar setup` |
| `pcm-qar setup` cannot download | check your internet connection and run it again; it is safe to repeat |
| An image shows `error` in `scores.csv` | the file is damaged or in an unsupported format; supported: bmp, png, tif/tiff, jpg, 8-bit and 16-bit, grayscale or colour |
| `pcm-qar: command not found` | activate your virtual environment, or use `python -m pcm_qar` |
| Almost everything lands in `bad/` | your threshold may be too high for your own ratings; check `scores.csv` and your rated images, or lower `--threshold` |

If something still fails, run `pcm-qar check` and read its output first.

## 7. For developers

See [developer.md](developer.md) for the code structure, libraries, file-by-file description and how to run the tests.

## 8. Credits

- Poster and method: A. Azam, M. A. S. Mahodi, M. E. Hoque, Department of Physics, Shahjalal University of Science and Technology, Sylhet, Bangladesh.
- Restoration network: DeBCR, R. Li et al., *Communications Engineering* 5(1), 25 (2026), installed as the `debcr` Python package (https://github.com/DeBCR/DeBCR, MIT license); its trained model is downloaded by `pcm-qar setup`. Please cite it if you use the restoration results.

## 9. License

MIT License, see the file [LICENSE](LICENSE). You are free to use, copy, modify and share this software.
