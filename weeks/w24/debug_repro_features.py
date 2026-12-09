"""Debug drill D2: two training runs from the same commit disagree.

Setting: a small training job builds a feature matrix from a raw table, fits a
ridge regression in closed form and writes a model artifact (weights, bias and
a fingerprint). A separate scoring job, in another process, loads the artifact
and calls `predict` on new rows.

Symptom: two training runs from the same commit, the same data and the same
seed write different fingerprints, so the model registry treats them as two
different models. Worse, the scoring job's predictions for a row sometimes
disagree with the training job's predictions for the same row, by a lot, and
which runs disagree changes from run to run. Each run on its own looks healthy
(training R^2 about 0.97). Find the one silent bug and fix it. Run
`python weeks/w24/debug_repro_features.py` a few times to see it.
"""
import hashlib
import json

import numpy as np

NON_FEATURES = {"customer_id", "label"}


def make_table(n=500, seed=0):
    """A raw table as a dict of columns, the way it comes out of a warehouse query."""
    rng = np.random.default_rng(seed)
    table = {
        "customer_id": np.arange(n),
        "tenure": rng.gamma(2.0, 12.0, n),
        "monthly_spend": rng.lognormal(4.0, 0.5, n),
        "support_calls": rng.poisson(2.0, n).astype(float),
        "plan_price": rng.choice([9.0, 19.0, 49.0], n),
        "region_code": rng.integers(0, 5, n).astype(float),
        "age": rng.uniform(18, 80, n),
    }
    table["label"] = (0.3 * table["tenure"] + 0.05 * table["monthly_spend"] - 2.0 * table["support_calls"]
                      + 0.1 * table["plan_price"] + 0.02 * table["age"] + rng.normal(0, 1.0, n))
    return table


def feature_columns(table):
    """Every column that is not an id or the label."""
    return list(set(table) - NON_FEATURES)


def build_features(table):
    cols = feature_columns(table)
    return np.column_stack([np.asarray(table[c], dtype=float) for c in cols]), cols


def train(table, alpha=1.0):
    """Closed-form ridge on centered features; returns the artifact as a JSON-able dict."""
    X, _ = build_features(table)
    y = np.asarray(table["label"], dtype=float)
    mu = X.mean(axis=0)
    Xc = X - mu
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - y.mean()))
    b = float(y.mean() - mu @ w)
    payload = {"weights": np.round(w, 10).tolist(), "bias": round(b, 10)}
    payload["fingerprint"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return payload


def predict(artifact, table):
    X, _ = build_features(table)
    return X @ np.asarray(artifact["weights"]) + artifact["bias"]


def r2(y, yhat):
    return float(1.0 - np.sum((y - yhat) ** 2) / np.sum((y - np.mean(y)) ** 2))


if __name__ == "__main__":
    table = make_table()
    model = train(table)
    print(f"fingerprint {model['fingerprint']}   training R^2 {r2(table['label'], predict(model, table)):.3f}")
    print("feature order:", feature_columns(table))
