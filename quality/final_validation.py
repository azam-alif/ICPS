"""Final validation: run the calibrated scoring pipeline on images 1-10,
compare with human ratings in ratings.csv, and compare against the
original (pre-calibration) coefficients.

ratings.csv is read here only for validation/reporting; it is NOT used
by the scoring pipeline (config.WEIGHTS alone drives the scores).
"""
import csv
import os
import sys

import numpy as np

Icps = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, Icps)
os.chdir(Icps)

import config  # noqa: E402
from quality.io import load_image, crop_border  # noqa: E402
from quality.scoring import evaluate_image_quality  # noqa: E402


def load_ratings(path):
    ratings = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            ratings[row["image"]] = float(row["rating"])
    return ratings


ratings = load_ratings(os.path.join(Icps, "ratings.csv"))
image_names = [f"{i}.bmp" for i in range(1, 11)]


def score_image(name, weights):
    path = os.path.join(Icps, "images", name)
    raw_img, _ = load_image(path)
    img = crop_border(raw_img)
    res = evaluate_image_quality(
        img,
        weights=weights,
        anchors=config.ANCHORS,
        aggregation=config.AGGREGATION,
        eps_floor=config.GEOMETRIC_EPSILON,
    )
    return res["final_score"], res


print("Final validation of calibrated scoring pipeline")
print("=" * 62)
print(f"{'Image':8} {'Human':>6} {'Predicted':>10} {'AbsErr':>8}  {'0-10 OK':>8}")
print("-" * 62)

rows = []
all_ok = True
for name in image_names:
    score, _ = score_image(name, config.WEIGHTS)
    human = ratings[name]
    err = abs(score - human)
    ok = 0.0 <= score <= 10.0
    all_ok = all_ok and ok
    rows.append((name, human, score, err, ok))
    print(f"{name:8} {human:6.0f} {score:10.2f} {err:8.2f}  {str(ok):>8}")

preds = np.array([x[2] for x in rows])
humans = np.array([x[1] for x in rows])
errs = np.array([x[3] for x in rows])

# Spearman rank correlation (no SciPy dependency)
def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    def ranks(a):
        order = np.argsort(a, kind="mergesort")
        out = np.empty(a.size, float)
        sa = a[order]
        i = 0
        while i < a.size:
            j = i
            while j + 1 < a.size and sa[j + 1] == sa[i]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out
    rx, ry = ranks(x), ranks(y)
    rx -= rx.mean(); ry -= ry.mean()
    d = np.sqrt((rx**2).sum() * (ry**2).sum())
    return float((rx * ry).sum() / d) if d > 0 else 0.0


print("-" * 62)
mse = float(np.mean(errs ** 2)); mae = float(np.mean(errs))
rmse = float(np.sqrt(mse))
print(f"All scores within 0-10: {all_ok}")
print(f"Calibrated:   MSE={mse:.4f} RMSE={rmse:.4f} MAE={mae:.4f} "
      f"Spearman rho={spearman(preds, humans):+.4f}")
print(f"Score range:  [{preds.min():.2f}, {preds.max():.2f}]")

# Original (pre-calibration) coefficients for comparison
orig_preds = np.array([score_image(n, config.ORIGINAL_WEIGHTS)[0] for n in image_names])
orig_errs = np.abs(orig_preds - humans)
orig_mse = float(np.mean(orig_errs ** 2)); orig_mae = float(np.mean(orig_errs))
print(f"Original:     MSE={orig_mse:.4f} RMSE={float(np.sqrt(orig_mse)):.4f} MAE={orig_mae:.4f} "
      f"Spearman rho={spearman(orig_preds, humans):+.4f}")
print(f"Score range:  [{orig_preds.min():.2f}, {orig_preds.max():.2f}]")
print(f"\nImprovement (train): MSE {orig_mse:.4f} -> {mse:.4f} "
      f"({100*(orig_mse-mse)/orig_mse:+.1f}%), "
      f"MAE {orig_mae:.4f} -> {mae:.4f}")

print("\nPer-image comparison (calibrated vs original):")
print(f"{'Image':8} {'Human':>6} {'Calibrated':>11} {'Original':>9} {'|Cal-H|':>8} {'|Orig-H|':>9}")
for name, human, score, err, _ in rows:
    o = score_image(name, config.ORIGINAL_WEIGHTS)[0]
    print(f"{name:8} {human:6.0f} {score:11.2f} {o:9.2f} {err:8.2f} {abs(o-human):9.2f}")
