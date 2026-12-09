"""Debug drill D2, fixed: a feature order that does not depend on the process.

The bug: `feature_columns` returned list(set(...)). The iteration order of a set
of strings depends on string hashing, which Python salts per process
(PYTHONHASHSEED), so every process built its feature matrix with the columns in
a different order. Each training run was internally consistent (hence the good
R^2), but its weights only made sense in that run's column order: the scoring
process multiplied them by columns in another order, and the fingerprints of
identical models differed. Never derive an order from a set or a dict built from
one; keep the table's order (or sort), and store the column names in the
artifact so the scorer can check them (ML Test Score, infrastructure test 1:
training is reproducible).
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
    return [c for c in table if c not in NON_FEATURES]       # FIX: the table's order, every process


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
