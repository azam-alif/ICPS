"""Calibrate quality-score weights against human ratings (ratings.csv).

Uses images/1.bmp .. images/10.bmp and ratings.csv only. The raw metric
calculations, sub-score ramp mapping, and geometric aggregation are taken
verbatim from the existing pipeline (quality/ package + config.py) and are
NOT modified. Only the aggregation weights are re-estimated.

Optimization problem (constrained, regularized):

    min_w  (1/n) * sum_j ( Q_j(w) - r_j )^2  +  lambda * || w - w0 ||^2
    s.t.   w_i >= 0,  sum_i w_i = 1

where
    Q_j(w) = 10 * prod_i max(s_ij, eps)^w_i        (geometric mean, 0-10)
    s_ij   = sub-score of metric i for image j      (fixed ramp mapping)
    w0     = original coefficients (config.WEIGHTS)
    r_j    = human rating of image j

Because log Q_j(w) = log 10 + sum_i w_i log s_ij, the model is linear in the
weights in log-space; the score-space loss above is smooth and minimized with
projected gradient descent (Euclidean projection onto the probability simplex,
Duchi et al. 2008) with backtracking line search -- a constrained optimization
method requiring no SciPy.

lambda is selected by leave-one-out cross-validation on a grid; the final
weights are refit on all 10 images. Training error and LOO-CV error are
reported separately. With only 10 rated images this is a small-sample
calibration: see CALIBRATION_REPORT.md for limitations.

Run:
    .venv/bin/python calibrate.py
"""

import csv
import json
import os
import sys

import numpy as np

Icps = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, Icps)
os.chdir(Icps)

import config  # noqa: E402  (path inserted above)
from quality.io import load_image, crop_border
from quality.scoring import evaluate_image_quality  # noqa: E402

RATINGS_CSV = os.path.join(Icps, "ratings.csv")
IMAGE_DIR = os.path.join(Icps, "images")
N_IMAGES = 10
EPS = float(getattr(config, "GEOMETRIC_EPSILON", 0.05))
SEED = int(getattr(config, "SEED", 42))


# ---------------------------------------------------------------------------
# 1. Human ratings
# ---------------------------------------------------------------------------
def load_ratings(path):
    ratings = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            ratings[row["image"]] = float(row["rating"])
    return ratings


ratings = load_ratings(RATINGS_CSV)
image_names = [f"{i}.bmp" for i in range(1, N_IMAGES + 1)]
for name in image_names:
    if name not in ratings:
        raise SystemExit(f"Missing rating for {name}")
r = np.array([ratings[name] for name in image_names], dtype=np.float64)  # 0-10 scale


# ---------------------------------------------------------------------------
# 2. Precompute sub-scores s_ij (metric calculations are unchanged)
# ---------------------------------------------------------------------------
def subscores_for_image(name):
    path = os.path.join(IMAGE_DIR, name)
    raw_img, _ = load_image(path)
    img = crop_border(raw_img)
    res = evaluate_image_quality(
        img,
        weights=config.WEIGHTS,  # weights irrelevant for subscores; anchors fixed
        anchors=config.ANCHORS,
        aggregation="geometric",
        eps_floor=EPS,
    )
    return res["subscores"]


metric_names = list(config.WEIGHTS.keys())
S = np.zeros((N_IMAGES, len(metric_names)), dtype=np.float64)  # s_ij
for j, name in enumerate(image_names):
    subs = subscores_for_image(name)
    for i, m in enumerate(metric_names):
        S[j, i] = subs[m]

# Log of floored sub-scores: log Q_j = log 10 + sum_i w_i * L_ij
L = np.log(np.maximum(S, EPS))  # (n, m), all finite since EPS > 0


# ---------------------------------------------------------------------------
# 3. Model prediction (exactly mirrors quality/scoring.py geometric branch)
# ---------------------------------------------------------------------------
def predict_rows(w, L_sub):
    """Q_j(w) = 10 * prod_i max(s_ij, EPS)^w_i for the rows given by L_sub.

    Mirrors the geometric branch of quality/scoring.py:
        Q_raw = 10 * prod_i max(s_i, EPS) ^ w_norm_i,  w_norm = w / sum(w).
    """
    w = np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    return 10.0 * np.exp(L_sub @ w)


def predict(w):
    return predict_rows(w, L)


def mse_loss(q, y):
    return float(np.mean((q - y) ** 2))


def objective(w, L_sub, y, lam, w0):
    q = predict_rows(w, L_sub)
    return mse_loss(q, y) + lam * float(np.sum((w - w0) ** 2))


def grad_objective(w, L_sub, y, lam, w0):
    q = predict_rows(w, L_sub)
    n = L_sub.shape[0]
    # dQ_j/dw_k = Q_j * L_kj
    dq_dw = q[:, None] * L_sub  # (n, m)
    grad = (2.0 / n) * ((q - y)[:, None] * dq_dw).sum(axis=0)
    grad = grad + 2.0 * lam * (w - w0)
    return grad


# ---------------------------------------------------------------------------
# 4. Constrained optimization: projected gradient onto the simplex
# ---------------------------------------------------------------------------
def project_simplex(v):
    """Euclidean projection of v onto {w >= 0, sum w = 1} (Duchi et al. 2008)."""
    v = np.asarray(v, dtype=np.float64)
    m = v.size
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, m + 1) > (css - 1.0))[0]
    if rho.size == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = (css[rho] - 1.0) / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def fit_weights(L_sub, y, lam, w0, restarts=4, max_iter=3000, tol=1e-13):
    rng = np.random.default_rng(SEED)
    starts = [w0.copy(), np.full_like(w0, 1.0 / w0.size)] + [
        rng.dirichlet(np.ones(w0.size)) for _ in range(restarts - 2)
    ]
    best_w, best_obj = None, np.inf
    for w_init in starts:
        w = project_simplex(np.asarray(w_init, dtype=np.float64))
        obj = objective(w, L_sub, y, lam, w0)
        step = 1e-3
        for it in range(max_iter):
            g = grad_objective(w, L_sub, y, lam, w0)
            w_new = project_simplex(w - step * g)
            obj_new = objective(w_new, L_sub, y, lam, w0)
            while obj_new > obj + 1e-14 and step > 1e-13:
                step *= 0.5
                w_new = project_simplex(w - step * g)
                obj_new = objective(w_new, L_sub, y, lam, w0)
            if obj_new > obj + 1e-15:
                break
            if abs(obj_new - obj) < tol:
                w, obj = w_new, obj_new
                break
            w, step, obj = w_new, min(step * 1.5, 2e-2), obj_new
        if obj < best_obj:
            best_obj, best_w = obj, w
    return best_w, best_obj


# ---------------------------------------------------------------------------
# 5. lambda selection by leave-one-out cross-validation
# ---------------------------------------------------------------------------
def loo_mse_for_lam(lam, w0):
    errors = []
    for hold in range(N_IMAGES):
        mask = np.arange(N_IMAGES) != hold
        w_lo, _ = fit_weights(L[mask], r[mask], lam, w0)
        # Prediction for the held-out image only (same formula as predict)
        w_n = w_lo / w_lo.sum()
        q_held = 10.0 * np.exp(L[hold] @ w_n)
        errors.append((q_held - r[hold]) ** 2)
    return float(np.mean(errors))


def fit_all(L_sub, y, lam, w0):
    w, _ = fit_weights(L_sub, y, lam, w0)
    return w / w.sum()


w0 = np.array([config.WEIGHTS[m] for m in metric_names], dtype=np.float64)
assert abs(w0.sum() - 1.0) < 1e-9

lam_grid = [0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0]
loo_results = []
for lam in lam_grid:
    loo_mse = loo_mse_for_lam(lam, w0)
    loo_results.append((lam, loo_mse))
    print(f"lambda={lam:<8} LOO-CV MSE={loo_mse:.4f}")

lam_star = min(loo_results, key=lambda t: t[1])[0]
print(f"\nSelected lambda (min LOO-CV MSE): {lam_star}")

w_opt, _ = fit_weights(L, r, lam_star, w0)
w_opt = w_opt / w_opt.sum()
q_train = predict(w_opt)
train_mse = mse_loss(q_train, r)
train_mae = float(np.mean(np.abs(q_train - r)))
train_rmse = float(np.sqrt(train_mse))

# LOO-CV error at selected lambda (fixed lambda, refit on 9 for each held-out)
loo_errors = []
for hold in range(N_IMAGES):
    mask = np.arange(N_IMAGES) != hold
    w_lo = fit_all(L[mask], r[mask], lam_star, w0)
    w_n = w_lo / w_lo.sum()
    q_held = 10.0 * np.exp(L[hold] @ w_n)
    loo_errors.append((q_held, r[hold]))
loo_q = np.array([e[0] for e in loo_errors])
loo_y = np.array([e[1] for e in loo_errors])
loo_mse = mse_loss(loo_q, loo_y)
loo_mae = float(np.mean(np.abs(loo_q - loo_y)))
loo_rmse = float(np.sqrt(loo_mse))

# Nested LOO-CV (lambda re-selected inside each outer fold) - honest small-n estimate
nested_errors = []
for hold in range(N_IMAGES):
    mask = np.arange(N_IMAGES) != hold
    best_lam_inner, best_inner_loo = None, np.inf
    for lam in lam_grid:
        # inner LOO on the 9 training images
        inner_errs = []
        for inner_hold in range(N_IMAGES):
            if not mask[inner_hold]:
                continue
            mask2 = mask.copy()
            mask2[inner_hold] = False
            w_in = fit_all(L[mask2], r[mask2], lam, w0)
            w_n = w_in / w_in.sum()
            q_ih = 10.0 * np.exp(L[inner_hold] @ w_n)
            inner_errs.append((q_ih - r[inner_hold]) ** 2)
        inner_loo = float(np.mean(inner_errs))
        if inner_loo < best_inner_loo:
            best_inner_loo, best_lam_inner = inner_loo, lam
    w_out = fit_all(L[mask], r[mask], best_lam_inner, w0)
    w_n = w_out / w_out.sum()
    q_held = 10.0 * np.exp(L[hold] @ w_n)
    nested_errors.append((q_held, r[hold], best_lam_inner))
nested_q = np.array([e[0] for e in nested_errors])
nested_mse = mse_loss(nested_q, loo_y)
nested_mae = float(np.mean(np.abs(nested_q - loo_y)))


# ---------------------------------------------------------------------------
# 6. Rank-order (monotonicity) check
# ---------------------------------------------------------------------------
def spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    def ranks(a):
        order = np.argsort(a, kind="mergesort")
        out = np.empty(a.size, dtype=np.float64)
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
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2))
    return float(np.sum(rx * ry) / denom) if denom > 0 else 0.0


rho_train = spearman(q_train, r)
rho_loo = spearman(loo_q, loo_y)


# ---------------------------------------------------------------------------
# 7. Results
# ---------------------------------------------------------------------------
results = {
    "metric_names": metric_names,
    "original_weights": {m: float(w0[i]) for i, m in enumerate(metric_names)},
    "optimized_weights": {m: float(w_opt[i]) for i, m in enumerate(metric_names)},
    "lambda": float(lam_star),
    "lambda_grid": loo_results,
    "n_images": N_IMAGES,
    "train_mse": train_mse,
    "train_rmse": train_rmse,
    "train_mae": train_mae,
    "loo_cv_mse": loo_mse,
    "loo_cv_rmse": loo_rmse,
    "loo_cv_mae": loo_mae,
    "nested_loo_cv_mse": nested_mse,
    "nested_loo_cv_mae": nested_mae,
    "spearman_train": rho_train,
    "spearman_loo": rho_loo,
    "images": [],
}
for j, name in enumerate(image_names):
    results["images"].append({
        "image": name,
        "rating": float(r[j]),
        "predicted_train": float(q_train[j]),
        "abs_error_train": float(abs(q_train[j] - r[j])),
        "predicted_loo": float(loo_q[j]),
        "abs_error_loo": float(abs(loo_q[j] - r[j])),
    })

# Sanity: replicate final scores through the actual pipeline entry point
for j, name in enumerate(image_names):
    path = os.path.join(IMAGE_DIR, name)
    raw_img, _ = load_image(path)
    img = crop_border(raw_img)
    res = evaluate_image_quality(img, weights=dict(results["optimized_weights"]),
                                 anchors=config.ANCHORS, aggregation="geometric",
                                 eps_floor=EPS)
    results["images"][j]["predicted_pipeline"] = float(res["final_score"])
    max_diff = abs(res["final_score"] - q_train[j])
    if max_diff > 1e-6:
        print(f"WARNING: pipeline vs formula mismatch for {name}: {max_diff}")

out_path = os.path.join(Icps, "calibration_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)

np.set_printoptions(precision=6, suppress=True)
print("\n=== CALIBRATION RESULTS ===")
print(f"lambda = {lam_star}")
print(f"Training:  MSE={train_mse:.4f} RMSE={train_rmse:.4f} MAE={train_mae:.4f} Spearman(rho)={rho_train:+.4f}")
print(f"LOO-CV:    MSE={loo_mse:.4f} RMSE={loo_rmse:.4f} MAE={loo_mae:.4f} Spearman(rho)={rho_loo:+.4f}")
print(f"Nested LOO-CV: MSE={nested_mse:.4f} RMSE={float(np.sqrt(nested_mse)):.4f} MAE={nested_mae:.4f}")
print(f"\nOriginal vs optimized weights:")
for i, m in enumerate(metric_names):
    print(f"  {m:20} {w0[i]:.6f}  ->  {w_opt[i]:.6f}")
print(f"\nWeights sum: {w_opt.sum():.10f}")
print(f"\nPer image (rating / train pred / LOO pred / abs err train):")
for row in results["images"]:
    print(f"  {row['image']:7} {row['rating']:4.0f} / {row['predicted_train']:6.3f} / {row['predicted_loo']:6.3f} / {row['abs_error_train']:.3f}")
print(f"\nResults saved to {out_path}")
