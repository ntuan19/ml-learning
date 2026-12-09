"""Grade the Week 3 build: House Prices end to end with cross-validation and boosting.

    python weeks/w03/build/evaluate.py                         # grades weeks/w03/build/starter.py
    python weeks/w03/build/evaluate.py --module my_model.py    # grades another file with the same API
    python weeks/w03/build/evaluate.py --out DIR               # where starter.py wrote its outputs

It imports your module and uses four of its functions: add_features(X),
select_training_rows(X, y_log), make_model() and nothing else of yours for the
score. It loads the data itself and runs its own 5-fold cross-validation
(KFold, shuffle=True, random_state=42) on all 1,460 training houses, so the
number can't be inflated by a leaky loop. Your model is fit on log(SalePrice).

Checks (BUILD.md):
    add_features is row-wise and leaves its input unchanged
    CV RMSE of log(SalePrice) <= TARGET, over every one of the 1,460 houses
    results.json from starter.py lists at least 5 models with finite CV RMSE
    submission.csv has Kaggle's format (only checked if data/test.csv exists)
Exit code 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 42          # must match starter.py
N_FOLDS = 5
TARGET = 0.125     # CV RMSE on log(SalePrice); see BUILD.md, "How the target was set"


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("w03_build_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    return mod


def load_train(data_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    if (data_dir / "train.csv").exists():
        df = pd.read_csv(data_dir / "train.csv", na_values=["NA", ""], keep_default_na=False)
    else:
        from sklearn.datasets import fetch_openml

        df = fetch_openml(data_id=42165, as_frame=True).frame
    df = df.sort_values("Id").reset_index(drop=True)
    if len(df) != 1460:
        raise SystemExit(f"FAIL: expected the 1,460 Kaggle training houses, found {len(df)} rows")
    return df.drop(columns=["Id", "SalePrice"]), np.log(df["SalePrice"].to_numpy(dtype=float))


def frames_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    try:
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_dtype=False)
        return True
    except AssertionError:
        return False


def cv_rmse(mod, X: pd.DataFrame, y_log: np.ndarray) -> tuple[float, int]:
    from sklearn.model_selection import KFold

    pred, dropped = np.full(len(y_log), np.nan), 0
    for tr, te in KFold(N_FOLDS, shuffle=True, random_state=SEED).split(X):
        X_tr, y_tr = X.iloc[tr], y_log[tr]
        keep = np.asarray(mod.select_training_rows(X_tr, y_tr.copy()), dtype=bool).reshape(-1)
        if keep.shape != (len(tr),):
            raise SystemExit(f"FAIL: select_training_rows must return {len(tr)} booleans, got shape {keep.shape}")
        dropped += int((~keep).sum())
        model = mod.make_model().fit(X_tr[keep], y_tr[keep])
        pred[te] = np.asarray(model.predict(X.iloc[te]), dtype=float).reshape(-1)
    if not np.all(np.isfinite(pred)):
        return float("nan"), dropped
    return float(np.sqrt(np.mean((pred - y_log) ** 2))), dropped


def grade(module: Path, out: Path) -> bool:
    rows, ok = [], True

    def check(name: str, value: float, status: str, note: str = "") -> None:
        nonlocal ok
        ok &= status != "FAIL"
        rows.append((name, value, status, note))

    mod = load_module(module)
    import sklearn.ensemble  # noqa: F401  (load the OpenMP runtime so the limit below applies)
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=2)   # 1,460 rows: two threads are faster and steadier than twelve
    data_dir = module.parent / "data"
    X_raw, y_log = load_train(data_dir)

    snapshot = X_raw.copy()
    X = mod.add_features(X_raw)
    head = mod.add_features(X_raw.iloc[:300].copy())
    unchanged = frames_equal(X_raw, snapshot)
    rowwise = isinstance(X, pd.DataFrame) and len(X) == len(X_raw) and frames_equal(head, X.iloc[:300])
    check("add_features: row-wise, input unchanged", float(rowwise and unchanged),
          "PASS" if rowwise and unchanged else "FAIL",
          "" if rowwise and unchanged else
          ("it modified its input X" if not unchanged else
           "add_features(X[:300]) != add_features(X)[:300]: it uses statistics across rows"))

    score, dropped = cv_rmse(mod, X, y_log)
    passed = math.isfinite(score) and score <= TARGET
    check(f"CV RMSE of log(SalePrice) <= {TARGET}", score, "PASS" if passed else "FAIL",
          f"5-fold, all 1,460 houses scored; {dropped / N_FOLDS:.1f} training rows dropped per fold "
          f"(median baseline 0.4004)")

    res_file = out / "results.json"
    try:
        models = json.loads(res_file.read_text())["models"]
        finite = [k for k, v in models.items() if math.isfinite(float(v["cv_rmse"]))]
        res_ok = len(finite) >= 5
        check("results.json: model ladder", float(len(finite)), "PASS" if res_ok else "FAIL",
              "models with a finite CV RMSE (need >= 5)")
    except (OSError, KeyError, ValueError, TypeError) as e:
        check("results.json: model ladder", float("nan"), "FAIL", f"run starter.py first ({type(e).__name__}: {e})")

    if (data_dir / "test.csv").exists():
        sub_file = out / "submission.csv"
        try:
            sub = pd.read_csv(sub_file)
            good = (list(sub.columns) == ["Id", "SalePrice"] and len(sub) == 1459
                    and sub["Id"].tolist() == list(range(1461, 2920))
                    and bool(np.all(np.isfinite(sub["SalePrice"]))) and bool((sub["SalePrice"] > 0).all())
                    and 5e4 <= float(sub["SalePrice"].median()) <= 5e5)
            check("submission.csv: Kaggle format", float(len(sub)), "PASS" if good else "FAIL",
                  "need columns Id,SalePrice; Ids 1461-2919 in order; prices in dollars, not logs")
        except (OSError, ValueError) as e:
            check("submission.csv: Kaggle format", float("nan"), "FAIL", f"{type(e).__name__}: {e}")
    else:
        check("submission.csv: Kaggle format", float("nan"), "SKIP", "no data/test.csv (optional, see BUILD.md)")

    width = max(len(r[0]) for r in rows)
    for name, value, status, note in rows:
        print(f"{status}  {name:<{width}}  {value:>8.4f}  {note}")
    print(f"\nbuild target: {'PASS' if ok else 'FAIL'} (CV RMSE target {TARGET})")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--module", type=Path, default=HERE / "starter.py", help="your build file")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="folder written by starter.py")
    args = ap.parse_args(argv)
    return 0 if grade(args.module.resolve(), args.out) else 1


if __name__ == "__main__":
    sys.exit(main())
