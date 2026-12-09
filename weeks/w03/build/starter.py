"""Week 3 build: House Prices (Ames, Iowa) end to end, with cross-validation and boosting.

    python weeks/w03/build/starter.py            # runs the model ladder, writes weeks/w03/build/out/
    python weeks/w03/build/evaluate.py           # re-runs YOUR make_model() in 5-fold CV: PASS/FAIL

Fill in every TODO (each raises NotImplementedError until you do). Data loading,
the cross-validation loop, the error analysis, main() and saving are done for you.
Don't change load_train(), oof_predict() or the output file names: evaluate.py
relies on them. Handout: weeks/w03/build/BUILD.md.

The metric is Kaggle's: RMSE between log(predicted price) and log(true price).
Every model here is fit on y = log(SalePrice) and predicts log prices.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor  # noqa: F401
from sklearn.impute import SimpleImputer  # noqa: F401
from sklearn.linear_model import Lasso, Ridge, RidgeCV  # noqa: F401
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler  # noqa: F401

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"       # optional: put Kaggle's train.csv and test.csv here
SEED = 42                  # the CV split must match evaluate.py
N_FOLDS = 5
# Kaggle's CSVs write missing values as "NA". Keep pandas from also reading the
# real category "None" (MasVnrType) as missing, so CSV and OpenML data agree.
CSV_NA = {"na_values": ["NA", ""], "keep_default_na": False}


# ---------------------------------------------------------------------------
# Data (done for you)
# ---------------------------------------------------------------------------
def load_train() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """The 1,460 training houses: (X, y, ids).

    X: (1460, 79) DataFrame, every column except Id and SalePrice (strings for the
    43 categorical columns, numbers for the rest, NaN where missing).
    y: SalePrice in dollars. ids: the Kaggle Id, 1..1460.
    Reads data/train.csv if you downloaded it from Kaggle; otherwise fetches the
    identical table from OpenML (data_id 42165, about 0.5 MB, cached in
    ~/scikit_learn_data or $SCIKIT_LEARN_DATA).
    """
    if (DATA / "train.csv").exists():
        df = pd.read_csv(DATA / "train.csv", **CSV_NA)
    else:
        from sklearn.datasets import fetch_openml

        df = fetch_openml(data_id=42165, as_frame=True).frame
    df = df.sort_values("Id").reset_index(drop=True)
    y = df["SalePrice"].astype(float)
    return df.drop(columns=["Id", "SalePrice"]), y, df["Id"]


def load_test() -> tuple[pd.DataFrame, pd.Series] | None:
    """Kaggle's 1,459 test houses (Ids 1461-2919) if data/test.csv exists, else None."""
    if not (DATA / "test.csv").exists():
        return None
    df = pd.read_csv(DATA / "test.csv", **CSV_NA).sort_values("Id").reset_index(drop=True)
    return df.drop(columns=["Id"]), df["Id"]


def rmse(pred_log: np.ndarray, y_log: np.ndarray) -> float:
    """Kaggle's metric when both arguments are log prices."""
    return float(np.sqrt(np.mean((np.asarray(pred_log) - np.asarray(y_log)) ** 2)))


def oof_predict(make, X: pd.DataFrame, y_log: np.ndarray, select_rows=None) -> np.ndarray:
    """Out-of-fold predictions from 5-fold CV (KFold, shuffle=True, random_state=42).

    make: a function returning a fresh, unfitted estimator.
    select_rows(X_train, y_train) -> boolean mask: which TRAINING rows to fit on.
    It never touches the held-out fold: every one of the 1,460 houses is predicted
    and scored exactly once, by a model that never saw it.
    """
    y_log = np.asarray(y_log, dtype=float)
    pred = np.full(len(y_log), np.nan)
    for tr, te in KFold(N_FOLDS, shuffle=True, random_state=SEED).split(X):
        X_tr, y_tr = X.iloc[tr], y_log[tr]
        if select_rows is not None:
            keep = np.asarray(select_rows(X_tr, y_tr), dtype=bool)
            X_tr, y_tr = X_tr[keep], y_tr[keep]
        pred[te] = make().fit(X_tr, y_tr).predict(X.iloc[te])
    return pred


def make_baseline():
    """Predict the median log price for every house: the score to beat."""
    return DummyRegressor(strategy="median")


# ---------------------------------------------------------------------------
# TODO 1: features (row-wise only)
# ---------------------------------------------------------------------------
# The Ames data dictionary's quality scale, for the ...Qual and ...Cond columns.
QUALITY = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Return a NEW DataFrame with engineered columns added (X itself unchanged).

    Row-wise only: each output row may depend on that input row alone. No means,
    medians, counts or encodings computed across rows here; anything learned from
    data belongs in the model pipeline, where cross-validation refits it on each
    training fold. evaluate.py checks this.
    Ideas to try (then keep only what the ablation says helps): MSSubClass as a
    category, quality scales as numbers, total square footage, total bathrooms,
    age at sale, a quality x size interaction.
    """
    raise NotImplementedError("TODO: add_features")


# ---------------------------------------------------------------------------
# TODO 2: which training rows to fit on
# ---------------------------------------------------------------------------
def select_training_rows(X: pd.DataFrame, y_log: np.ndarray) -> np.ndarray:
    """Boolean mask over the TRAINING fold, shape (len(X),): True = fit on this row.

    Called only on training folds; held-out houses are always scored, so this
    can't hide hard cases from the metric. Returning all True is allowed. Read
    BUILD.md (experiment 3) before you drop anything, and justify each rule.
    """
    raise NotImplementedError("TODO: select_training_rows")


# ---------------------------------------------------------------------------
# TODO 3-6: the model ladder
# ---------------------------------------------------------------------------
# Column selectors that work on any DataFrame, before or after add_features.
_numeric = make_column_selector(dtype_include="number")
_categorical = make_column_selector(dtype_exclude="number")


def make_linear():
    """A regularized linear model in ONE Pipeline: impute, transform, encode, scale, fit.

    Numeric columns: impute, log-transform the skewed ones, standardize.
    Categorical columns: treat NaN as its own level ("no pool"), one-hot encode
    with handle_unknown set so unseen test levels don't crash. Ridge or Lasso;
    choose alpha by CV and log what you tried.
    """
    raise NotImplementedError("TODO: make_linear")


def make_forest():
    """A RandomForestRegressor pipeline (trees need no scaling; ordinal-encode categories)."""
    raise NotImplementedError("TODO: make_forest")


def make_boosting():
    """HistGradientBoostingRegressor with native categorical support and missing values.

    Hint: categorical_features="from_dtype" needs pandas "category" columns, and
    the string columns here are not that yet. Tune learning_rate x max_iter,
    max_leaf_nodes, min_samples_leaf and l2_regularization (notes §9).
    """
    raise NotImplementedError("TODO: make_boosting")


def make_model():
    """The model evaluate.py grades, built fresh and unfitted on every call.

    Anything goes as long as it is one sklearn estimator fit on log prices: your
    best single model, a VotingRegressor or a StackingRegressor of the ladder.
    """
    raise NotImplementedError("TODO: make_model")


# ---------------------------------------------------------------------------
# main (done for you)
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "out")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=2)   # HGB on 1,460 rows is slower with many threads

    X_raw, y, ids = load_train()
    y_log = np.log(y.to_numpy())
    X = add_features(X_raw)
    ladder = {
        "median baseline": (make_baseline, X, None),
        "linear": (make_linear, X, select_training_rows),
        "random forest": (make_forest, X, select_training_rows),
        "boosting": (make_boosting, X, select_training_rows),
        "final (make_model)": (make_model, X, select_training_rows),
        "ablation: final, raw features": (make_model, X_raw, select_training_rows),
        "ablation: final, all rows": (make_model, X, None),
    }
    results, oof = {}, {}
    for name, (make, data, rows) in ladder.items():
        t = time.time()
        oof[name] = oof_predict(make, data, y_log, rows)
        results[name] = {"cv_rmse": rmse(oof[name], y_log), "seconds": round(time.time() - t, 1)}
        print(f"{name:32s} CV RMSE {results[name]['cv_rmse']:.4f}  ({results[name]['seconds']} s)", flush=True)

    final = oof["final (make_model)"]
    err = final - y_log
    worst = X_raw.assign(Id=ids, SalePrice=y, predicted=np.exp(final).round(), log_error=err)
    worst = worst.reindex(worst["log_error"].abs().sort_values(ascending=False).index).head(20)
    cols = ["Id", "SalePrice", "predicted", "log_error", "GrLivArea", "OverallQual",
            "Neighborhood", "SaleCondition", "YearBuilt"]
    worst[cols].to_csv(args.out / "worst20.csv", index=False)
    pd.DataFrame({"Id": ids, "y_log": y_log, "oof_log": final}).to_csv(args.out / "oof.csv", index=False)
    (args.out / "results.json").write_text(json.dumps({"models": results}, indent=2))

    test = load_test()
    if test is not None:
        X_test, test_ids = test
        keep = select_training_rows(X, y_log)
        model = make_model().fit(X[keep], y_log[keep])
        pred = np.exp(model.predict(add_features(X_test)))
        pd.DataFrame({"Id": test_ids, "SalePrice": pred}).to_csv(args.out / "submission.csv", index=False)
        print(f"wrote {args.out / 'submission.csv'}")
    print(f"wrote {args.out}/results.json, oof.csv, worst20.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
