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
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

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
QUALITY = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}
QUALITY_COLS = ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
                "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Return a NEW DataFrame with engineered columns added (X itself unchanged).

    Row-wise only: each output row may depend on that input row alone. No means,
    medians, counts or encodings computed across rows here; anything learned from
    data belongs in the model pipeline, where cross-validation refits it on each
    training fold. evaluate.py checks this.
    """
    X = X.copy()
    # MSSubClass is a dwelling-type code (20, 30, ... 190), not a quantity.
    X["MSSubClass"] = X["MSSubClass"].astype(str)
    # Quality scales are ordered: Ex > Gd > TA > Fa > Po. NaN means "no such
    # thing" (no basement, no pool), which is worse than Po, so it maps to 0.
    for c in QUALITY_COLS:
        X[c + "_num"] = X[c].map(QUALITY).astype(float).fillna(0.0)
    X["TotalSF"] = X["TotalBsmtSF"].fillna(0) + X["1stFlrSF"] + X["2ndFlrSF"]
    X["TotalBath"] = (X["FullBath"] + 0.5 * X["HalfBath"]
                      + X["BsmtFullBath"].fillna(0) + 0.5 * X["BsmtHalfBath"].fillna(0))
    X["Age"] = X["YrSold"] - X["YearBuilt"]
    X["RemodAge"] = X["YrSold"] - X["YearRemodAdd"]
    X["PorchSF"] = X[["OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch", "WoodDeckSF"]].sum(axis=1)
    X["QualSF"] = X["OverallQual"] * X["TotalSF"]   # quality matters more in a bigger house
    return X


# ---------------------------------------------------------------------------
# TODO 2: which training rows to fit on
# ---------------------------------------------------------------------------
def select_training_rows(X: pd.DataFrame, y_log: np.ndarray) -> np.ndarray:
    """Boolean mask over the TRAINING fold: True = fit on this row.

    Called only on training folds; held-out houses are always scored.
    """
    # The dataset's author (De Cock 2011) flags the few houses over 4,000 sq ft:
    # two are partial sales of huge new houses at low prices. They pull a linear
    # fit far off for everyone else. Drop the huge-and-cheap ones from training.
    huge_and_cheap = (X["GrLivArea"].to_numpy() > 4000) & (np.asarray(y_log) < np.log(300_000))
    return ~huge_and_cheap


# ---------------------------------------------------------------------------
# TODO 3-6: the model ladder
# ---------------------------------------------------------------------------
_numeric = make_column_selector(dtype_include="number")
_categorical = make_column_selector(dtype_exclude="number")


def _signed_log1p(Z):
    # Areas and counts are right-skewed; a linear model fits their logs better.
    Z = np.asarray(Z, dtype=float)
    return np.sign(Z) * np.log1p(np.abs(Z))


def make_linear():
    """A regularized linear model in one Pipeline: impute, transform, encode, fit."""
    numeric = make_pipeline(SimpleImputer(strategy="median"),
                            FunctionTransformer(_signed_log1p), StandardScaler())
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="None"),   # NaN = "no alley", "no pool" ...
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5),
    )
    pre = ColumnTransformer([("num", numeric, _numeric), ("cat", categorical, _categorical)])
    # alpha was picked by CV on a small grid (5e-4 beat 1e-3 and RidgeCV).
    return make_pipeline(pre, Lasso(alpha=5e-4, max_iter=50_000))


def make_forest():
    """A random forest: trees need no scaling, so ordinal-encode the categories."""
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), _numeric),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-2), _categorical),
    ])
    return make_pipeline(pre, RandomForestRegressor(n_estimators=300, max_features=0.33,
                                                    n_jobs=2, random_state=0))


def _strings_to_category(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category")
    return X


def make_boosting():
    """Histogram gradient boosting with native categorical splits and missing values."""
    return make_pipeline(
        FunctionTransformer(_strings_to_category),
        HistGradientBoostingRegressor(
            categorical_features="from_dtype",
            learning_rate=0.05, max_iter=800,         # small steps, many trees (shrinkage)
            max_leaf_nodes=15, min_samples_leaf=10,   # small trees: each one is a weak learner
            l2_regularization=1.0,                    # lambda in the XGBoost leaf weight -G/(H+lambda)
            early_stopping=False, random_state=0,
        ),
    )


def make_model():
    """The model evaluate.py grades: the average of the linear model and boosting.

    Their errors are only partly correlated (one is smooth in log-area, the other
    piecewise constant with interactions), so the average beats both.
    """
    return VotingRegressor([("linear", make_linear()), ("boosting", make_boosting())])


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
