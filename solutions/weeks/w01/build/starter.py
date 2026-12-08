"""Week 1 build (reference solution): least squares three ways + PCA on California Housing.

    python solutions/weeks/w01/build/starter.py --out /tmp/w01-out
    python weeks/w01/build/evaluate.py --out /tmp/w01-out

Handout: weeks/w01/build/BUILD.md. This file mirrors weeks/w01/build/starter.py
with every TODO filled in, plus the experiments the handout asks you to log.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 42  # the split must match evaluate.py


def load_split():
    """California Housing (20,640 x 8), 80/20 split with random_state=42.

    The first call downloads the data (well under 1 MB) into ~/scikit_learn_data
    (or $SCIKIT_LEARN_DATA) and caches it.
    """
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split

    data = fetch_california_housing()
    X_tr, X_te, y_tr, y_te = train_test_split(
        data.data, data.target, test_size=0.2, random_state=SEED
    )
    return X_tr, X_te, y_tr, y_te, list(data.feature_names)


def standardize(X_train: np.ndarray, X_test: np.ndarray):
    """z-score both splits with the TRAINING statistics, one per column."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)                  # axis=0: per-feature (debug drill D2)
    return (X_train - mean) / std, (X_test - mean) / std, mean, std


def design(Z: np.ndarray) -> np.ndarray:
    """Prepend the intercept column: A = [1, Z]."""
    return np.column_stack([np.ones(len(Z)), Z])


def loss(A: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
    """Mean squared error f(theta) = (1/n) ||A theta - y||^2."""
    r = A @ theta - y
    return float(r @ r) / len(y)


def grad(A: np.ndarray, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Gradient of the MSE: (2/n) A^T (A theta - y)  (notes.md §5.1)."""
    return (2.0 / len(y)) * (A.T @ (A @ theta - y))


def hessian(A: np.ndarray) -> np.ndarray:
    """Hessian of the MSE: (2/n) A^T A, constant because f is quadratic."""
    return (2.0 / A.shape[0]) * (A.T @ A)


def fit_closed_form(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Way 1: least squares by an SVD-based solver (LAPACK gelsd). Never inv(A^T A)."""
    return np.linalg.lstsq(A, y, rcond=None)[0]


def fit_gd(A: np.ndarray, y: np.ndarray, lr: float | None = None, tol: float = 1e-10,
           max_iter: int = 100_000):
    """Way 2: full-batch gradient descent with step 1/L until ||grad|| <= tol."""
    eig = np.linalg.eigvalsh(hessian(A))       # ascending; L = largest, mu = smallest
    L, mu = float(eig[-1]), float(eig[0])
    lr = 1.0 / L if lr is None else lr
    theta = np.zeros(A.shape[1])
    losses, gnorms = [], []
    for it in range(max_iter):
        g = grad(A, y, theta)
        gn = float(np.linalg.norm(g))
        losses.append(loss(A, y, theta))
        gnorms.append(gn)
        if gn <= tol or not np.isfinite(gn):
            break
        theta = theta - lr * g
    return theta, {"iterations": it, "lr": lr, "L": L, "mu": mu, "kappa": L / mu,
                   "losses": losses, "grad_norms": gnorms}


def fit_newton(A: np.ndarray, y: np.ndarray, theta0: np.ndarray, steps: int = 2):
    """Way 3: Newton's method, theta <- theta - H^{-1} grad, via a Cholesky solve."""
    from scipy.linalg import cho_factor, cho_solve

    H = cho_factor(hessian(A))                  # H is SPD: factor once, reuse each step
    theta = theta0.astype(float).copy()
    gnorms = [float(np.linalg.norm(grad(A, y, theta)))]
    for _ in range(steps):
        theta = theta - cho_solve(H, grad(A, y, theta))
        gnorms.append(float(np.linalg.norm(grad(A, y, theta))))
    return theta, {"grad_norms": gnorms}        # gnorms[1] ~ 1e-13: done in one step


def pca_svd(Z: np.ndarray, k: int):
    """PCA by the SVD of the centered data (weeks/w01 Exercise 8)."""
    Zc = Z - Z.mean(axis=0)
    _, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    idx = np.argmax(np.abs(Vt), axis=1)
    Vt = Vt * np.sign(Vt[np.arange(len(Vt)), idx])[:, None]   # sklearn's sign rule
    var = S**2 / (len(Z) - 1)
    return Vt[:k], var[:k] / var.sum(), Zc @ Vt[:k].T


def plot_pca(ratio: np.ndarray, scores: np.ndarray, y: np.ndarray, path: Path) -> None:
    """Scree plot (left) and PC1-PC2 scatter coloured by median house value (right)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    blues = LinearSegmentedColormap.from_list(
        "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    for ax in (ax1, ax2):
        ax.tick_params(colors=ink2, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.grid(True, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)

    k = np.arange(1, len(ratio) + 1)
    ax1.bar(k, ratio, width=0.6, color="#257de0", label="per component")
    ax1.plot(k, np.cumsum(ratio), color="#f47230", linewidth=2, marker="o", markersize=5,
             label="cumulative")
    ax1.annotate(f"{np.cumsum(ratio)[1]:.0%} after 2", (2, np.cumsum(ratio)[1]),
                 textcoords="offset points", xytext=(8, -14), color=ink, fontsize=9)
    ax1.set_xticks(k)
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel("principal component", color=ink, fontsize=10)
    ax1.set_ylabel("fraction of total variance", color=ink, fontsize=10)
    ax1.set_title("Explained variance (standardized features)", color=ink, fontsize=11, loc="left")
    ax1.legend(frameon=False, fontsize=9, labelcolor=ink, loc="center right")

    order = np.argsort(y)                       # draw expensive districts last, on top
    sc = ax2.scatter(scores[order, 0], scores[order, 1], c=y[order], cmap=blues, s=4,
                     linewidths=0, alpha=0.8, rasterized=True)
    # A few districts with extreme room/occupancy averages sit 20-50 units out and would
    # squash the bulk into a corner: zoom to the central 99% and say how many are clipped.
    lo, hi = np.percentile(scores[:, :2], [0.5, 99.5], axis=0)
    pad = 0.05 * (hi - lo)
    ax2.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax2.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    outside = int(np.sum(np.any((scores[:, :2] < lo - pad) | (scores[:, :2] > hi + pad), axis=1)))
    cb = fig.colorbar(sc, ax=ax2, pad=0.02)
    cb.set_label("median house value ($100k)", color=ink, fontsize=9)
    cb.ax.tick_params(colors=ink2, labelsize=8)
    cb.outline.set_visible(False)
    ax2.set_xlabel(f"PC1 score   ({outside} outlying districts lie outside this view)", color=ink, fontsize=10)
    ax2.set_ylabel("PC2 score", color=ink, fontsize=10)
    ax2.set_title("Training districts on PC1 and PC2 (central 99%)", color=ink, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def experiments(X_tr, A_tr, y_tr, log: dict) -> None:
    """The handout's experiment log: conditioning, raw-feature GD and a learning-rate sweep."""
    A_raw = design(X_tr)
    log["cond"] = {"A_std": float(np.linalg.cond(A_tr)), "AtA_std": float(np.linalg.cond(A_tr.T @ A_tr)),
                   "A_raw": float(np.linalg.cond(A_raw)), "AtA_raw": float(np.linalg.cond(A_raw.T @ A_raw))}
    best = fit_closed_form(A_raw, y_tr)
    t0 = time.perf_counter()
    theta_raw, info_raw = fit_gd(A_raw, y_tr, max_iter=20_000)
    log["gd_raw_features"] = {"iterations": info_raw["iterations"], "kappa": info_raw["kappa"],
                              "final_grad_norm": info_raw["grad_norms"][-1],
                              "max_abs_coef_error": float(np.abs(theta_raw - best).max()),
                              "seconds": time.perf_counter() - t0}
    _, info = fit_gd(A_tr, y_tr)
    L, mu = info["L"], info["mu"]
    sweep = {}
    for name, lr in {"0.5/L": 0.5 / L, "1/L": 1 / L, "2/(L+mu)": 2 / (L + mu),
                     "1.9/L": 1.9 / L, "2.1/L": 2.1 / L}.items():
        _, inf = fit_gd(A_tr, y_tr, lr=lr, max_iter=5_000)
        g = inf["grad_norms"][-1]
        sweep[name] = {"iterations": inf["iterations"],
                       "final_grad_norm": g if np.isfinite(g) else "diverged"}
    log["lr_sweep"] = sweep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "out", help="output folder")
    ap.add_argument("--k", type=int, default=8, help="number of principal components to save")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    X_tr, X_te, y_tr, y_te, names = load_split()
    Z_tr, Z_te, _, _ = standardize(X_tr, X_te)
    A_tr, A_te = design(Z_tr), design(Z_te)
    log: dict = {"features": names, "n_train": len(y_tr), "n_test": len(y_te)}

    t0 = time.perf_counter()
    th_cf = fit_closed_form(A_tr, y_tr)
    log["closed_form_seconds"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    th_gd, info = fit_gd(A_tr, y_tr)
    log["gd"] = {k: v for k, v in info.items() if k not in ("losses", "grad_norms")}
    log["gd"]["seconds"] = time.perf_counter() - t0
    log["gd"]["losses_every_50"] = info["losses"][::50]

    th_nt, ninfo = fit_newton(A_tr, y_tr, theta0=np.zeros(A_tr.shape[1]), steps=2)
    log["newton_grad_norms"] = ninfo["grad_norms"]

    preds = {name: A_te @ th for name, th in (("normal", th_cf), ("gd", th_gd), ("newton", th_nt))}
    log["test_rmse"] = {k: float(np.sqrt(np.mean((p - y_te) ** 2))) for k, p in preds.items()}
    np.savez(args.out / "predictions.npz", y_test=y_te, **preds)

    comps, ratio, scores = pca_svd(Z_tr, args.k)
    np.savez(args.out / "pca.npz", components=comps, explained_variance_ratio=ratio)
    plot_pca(ratio, scores, y_tr, args.out / "pca.png")

    experiments(X_tr, A_tr, y_tr, log)
    (args.out / "log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps({k: log[k] for k in ("test_rmse", "newton_grad_norms", "cond")}, indent=2))
    print("gd:", {k: log["gd"][k] for k in ("iterations", "kappa", "seconds")})
    print("gd on raw features:", log["gd_raw_features"])
    print("lr sweep:", log["lr_sweep"])
    print(f"wrote {args.out}/predictions.npz, pca.npz, pca.png, log.json")


if __name__ == "__main__":
    main()
