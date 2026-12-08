"""Week 1 build: least squares three ways + PCA on California Housing.

    python weeks/w01/build/starter.py            # writes weeks/w01/build/out/
    python weeks/w01/build/evaluate.py           # PASS/FAIL against the target

Fill in every TODO (each raises NotImplementedError until you do). Data loading,
the split, main() and saving are done for you; don't change the split or the
output file names, because evaluate.py relies on them. Handout: weeks/w01/build/BUILD.md.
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
    """z-score both splits with the TRAINING statistics, one mean and one std per column.

    Returns (Z_train, Z_test, mean, std). Never compute statistics on the test set.
    """
    raise NotImplementedError("TODO: standardize")


def design(Z: np.ndarray) -> np.ndarray:
    """Prepend the intercept column: A = [1, Z]."""
    return np.column_stack([np.ones(len(Z)), Z])


def loss(A: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
    """Mean squared error f(theta) = (1/n) ||A theta - y||^2."""
    r = A @ theta - y
    return float(r @ r) / len(y)


def grad(A: np.ndarray, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Gradient of the MSE above, shape (d+1,). Derive it first (notes.md §5.1)."""
    raise NotImplementedError("TODO: grad")


def hessian(A: np.ndarray) -> np.ndarray:
    """Hessian of the MSE, shape (d+1, d+1). Why doesn't it depend on theta?"""
    raise NotImplementedError("TODO: hessian")


def fit_closed_form(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Way 1: the least-squares solution from a factorization (np.linalg.lstsq or QR).

    Not np.linalg.inv(A.T @ A). Explain why in your write-up.
    """
    raise NotImplementedError("TODO: fit_closed_form")


def fit_gd(A: np.ndarray, y: np.ndarray, lr: float | None = None, tol: float = 1e-10,
           max_iter: int = 100_000):
    """Way 2: full-batch gradient descent from theta = 0 until ||grad|| <= tol.

    Default step size 1/L, where L is the largest eigenvalue of the Hessian.
    Returns (theta, info) where info is a dict with at least
    "iterations", "lr", "L", "mu" (smallest Hessian eigenvalue), "kappa" = L / mu,
    "losses" and "grad_norms" (one entry per iteration). Stop early if the
    gradient becomes non-finite (that is divergence: record it, don't crash).
    """
    raise NotImplementedError("TODO: fit_gd")


def fit_newton(A: np.ndarray, y: np.ndarray, theta0: np.ndarray, steps: int = 2):
    """Way 3: Newton's method, theta <- theta - H^{-1} grad(theta), for `steps` steps.

    Solve with the Hessian (Cholesky: scipy.linalg.cho_factor / cho_solve); never invert it.
    Returns (theta, {"grad_norms": [||grad|| before step 1, after step 1, after step 2, ...]}).
    """
    raise NotImplementedError("TODO: fit_newton")


def pca_svd(Z: np.ndarray, k: int):
    """PCA by the SVD of the centered data (you wrote this as Exercise 8).

    Returns (components (k, d), explained_variance_ratio (k,), scores (n, k)).
    """
    raise NotImplementedError("TODO: pca_svd")


def plot_pca(ratio: np.ndarray, scores: np.ndarray, y: np.ndarray, path: Path) -> None:
    """Save a figure to `path` with two panels.

    Left: explained-variance ratio per component, plus the cumulative curve.
    Right: PC1 vs PC2 scores of the training districts, coloured by y with a
    single-hue (light to dark) colormap and a labelled colorbar. Use matplotlib
    with the "Agg" backend. Check the axis range: a few outliers can hide the bulk.
    """
    raise NotImplementedError("TODO: plot_pca")


def experiments(X_tr, A_tr, y_tr, log: dict) -> None:
    """The experiment log the handout asks for. Add your results to `log`.

    TODO (see BUILD.md, "Experiments"):
      1. cond(A) and cond(A^T A) for the standardized and the raw design matrices.
      2. Gradient descent on the RAW features (design(X_tr)) for 20,000 iterations:
         iterations, kappa, final gradient norm, max |theta - lstsq theta|, seconds.
      3. A learning-rate sweep on the standardized problem: 0.5/L, 1/L, 2/(L+mu),
         1.9/L and 2.1/L, max 5,000 iterations: iterations to tol, or "diverged".
    """
    raise NotImplementedError("TODO: experiments")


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

    try:
        experiments(X_tr, A_tr, y_tr, log)
    except NotImplementedError:
        print("experiments() is still a TODO: evaluate.py can run, but the rubric needs the log")
    (args.out / "log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps({k: log[k] for k in ("test_rmse", "newton_grad_norms")}, indent=2))
    print(f"wrote {args.out}/predictions.npz, pca.npz, pca.png, log.json")


if __name__ == "__main__":
    main()
