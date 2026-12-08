"""Grade the Week 1 build: least squares three ways + PCA on California Housing.

    python weeks/w01/build/evaluate.py                 # reads weeks/w01/build/out/
    python weeks/w01/build/evaluate.py --out DIR       # reads DIR/

It reads what starter.py writes:
    predictions.npz   y_test, normal, gd, newton    each (4128,), test-set predictions
    pca.npz           components (k, 8), explained_variance_ratio (k,), k >= 2
    pca.png           your PCA figure
and recomputes the reference with scikit-learn on the same split. It downloads
California Housing on first use (cached in ~/scikit_learn_data).

Target (BUILD.md): for every method, max |prediction - sklearn prediction| <= 1e-6
on the test set; every principal direction within 1e-6 of sklearn's (up to sign) and
explained-variance ratios within 1e-6; the figure exists. Exit code 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 42      # must match starter.py
TOL = 1e-6     # the build target
METHODS = ("normal", "gd", "newton")


def reference():
    """sklearn's answers on the same 80/20 split and the same standardization."""
    from sklearn.datasets import fetch_california_housing
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split

    data = fetch_california_housing()
    X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, test_size=0.2, random_state=SEED)
    pred = LinearRegression().fit(X_tr, y_tr).predict(X_te)
    Z_tr = (X_tr - X_tr.mean(axis=0)) / X_tr.std(axis=0)
    pca = PCA(svd_solver="full").fit(Z_tr)
    return y_te, pred, pca.components_, pca.explained_variance_ratio_


def grade(out: Path) -> bool:
    rows, ok = [], True

    def check(name: str, value: float, passed: bool, note: str = "") -> None:
        nonlocal ok
        ok &= bool(passed)
        rows.append((name, value, "PASS" if passed else "FAIL", note))

    pred_file, pca_file, fig = out / "predictions.npz", out / "pca.npz", out / "pca.png"
    missing = [p.name for p in (pred_file, pca_file) if not p.exists()]
    if missing:
        print(f"FAIL: missing {', '.join(missing)} in {out}. Run starter.py first.")
        return False

    y_te, ref_pred, ref_comp, ref_ratio = reference()
    P = np.load(pred_file)
    if "y_test" not in P or P["y_test"].shape != y_te.shape or not np.array_equal(P["y_test"], y_te):
        print("FAIL: your y_test differs from the reference split. "
              "Use train_test_split(..., test_size=0.2, random_state=42) on the raw data.")
        return False

    rmse_ref = float(np.sqrt(np.mean((ref_pred - y_te) ** 2)))
    for m in METHODS:
        if m not in P:
            check(f"{m}: max |pred - sklearn|", float("nan"), False, "missing from predictions.npz")
            continue
        p = np.asarray(P[m], dtype=np.float64).reshape(-1)
        if p.shape != y_te.shape or not np.all(np.isfinite(p)):
            check(f"{m}: max |pred - sklearn|", float("nan"), False, f"shape {p.shape} or non-finite values")
            continue
        err = float(np.abs(p - ref_pred).max())
        rmse = float(np.sqrt(np.mean((p - y_te) ** 2)))
        check(f"{m}: max |pred - sklearn|", err, err <= TOL, f"test RMSE {rmse:.4f} (sklearn {rmse_ref:.4f})")

    Q = np.load(pca_file)
    comp = np.asarray(Q.get("components", np.empty((0, 8))), dtype=np.float64)
    ratio = np.asarray(Q.get("explained_variance_ratio", np.empty(0)), dtype=np.float64).reshape(-1)
    k = comp.shape[0] if comp.ndim == 2 else 0
    if k < 2 or comp.shape[1] != ref_comp.shape[1] or ratio.shape != (k,):
        check("pca: shapes", float("nan"), False,
              f"need components (k, 8) and explained_variance_ratio (k,) with k >= 2; got {comp.shape}, {ratio.shape}")
    else:
        unit = comp / np.linalg.norm(comp, axis=1, keepdims=True)
        cos = np.abs(np.sum(unit * ref_comp[:k], axis=1))     # sign of a singular vector is arbitrary
        dir_err = float(np.max(1.0 - cos))
        check(f"pca: max (1 - |cos|) over {k} components", dir_err, dir_err <= TOL,
              "PCA on the z-scored TRAINING features")
        r_err = float(np.abs(ratio - ref_ratio[:k]).max())
        check("pca: max |ratio - sklearn|", r_err, r_err <= TOL,
              f"PC1+PC2 explain {ref_ratio[:2].sum():.1%}")

    fig_ok = fig.exists() and fig.stat().st_size > 1000
    check("pca.png present", float(fig.stat().st_size) if fig.exists() else 0.0, fig_ok, "bytes")

    width = max(len(r[0]) for r in rows)
    for name, value, status, note in rows:
        print(f"{status}  {name:<{width}}  {value:>10.3g}  {note}")
    print(f"\nbuild target: {'PASS' if ok else 'FAIL'} (tolerance {TOL:g})")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "out", help="folder written by starter.py")
    args = ap.parse_args(argv)
    return 0 if grade(args.out) else 1


if __name__ == "__main__":
    sys.exit(main())
