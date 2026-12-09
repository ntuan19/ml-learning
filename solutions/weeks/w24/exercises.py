"""Week 24 exercises: MLOps (reproducible splits, data contracts, drift, monitoring, release gates).

Reference solutions. Each function follows the docstring contract in
weeks/w24/exercises.py exactly; the comments mark the lines that matter.
"""
from __future__ import annotations

import hashlib
from statistics import NormalDist
from typing import Iterable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Exercise 1: deterministic, group-aware train/test split
# ---------------------------------------------------------------------------
def stable_split(keys: Iterable, test_frac: float = 0.2, salt: str = "v1") -> np.ndarray:
    """True means "test". Contract: weeks/w24/exercises.py."""
    out = []
    for key in keys:
        # sha256 gives the same bits in every process and on every machine; Python's
        # built-in hash() of a str is salted per process (PYTHONHASHSEED).
        digest = hashlib.sha256(f"{salt}:{key}".encode("utf-8")).digest()
        u = int.from_bytes(digest[:8], "big") / 2.0**64      # uniform on [0, 1)
        out.append(u < test_frac)                            # nested: test(0.1) is a subset of test(0.2)
    return np.asarray(out, dtype=bool)


# ---------------------------------------------------------------------------
# Exercise 2: validate a batch against a data contract
# ---------------------------------------------------------------------------
def validate_batch(df: pd.DataFrame, schema: dict) -> list[tuple[str, str]]:
    """Sorted list of (column, check) violations."""
    problems: set[tuple[str, str]] = set()
    for col in df.columns:
        if col not in schema:
            problems.add((col, "unexpected"))
    for col, spec in schema.items():
        if col not in df.columns:
            problems.add((col, "missing"))
            continue
        s = df[col]
        null_frac = float(s.isna().mean()) if len(s) else 0.0
        if null_frac > spec.get("max_null_frac", 0.0):     # strictly greater: the limit itself is allowed
            problems.add((col, "nulls"))
        values = s.dropna()                                 # every other check ignores nulls
        if "min_unique" in spec and values.nunique() < spec["min_unique"]:
            problems.add((col, "unique"))
        if spec["kind"] == "numeric":
            # bool is a numeric dtype to pandas, but a True/False column is not a measurement
            if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
                problems.add((col, "dtype"))
                continue                                    # range checks are meaningless now
            if "min" in spec and len(values) and values.min() < spec["min"]:
                problems.add((col, "min"))
            if "max" in spec and len(values) and values.max() > spec["max"]:
                problems.add((col, "max"))
        elif spec["kind"] == "categorical":
            if "allowed" in spec and not values.isin(list(spec["allowed"])).all():
                problems.add((col, "allowed"))
        else:
            raise ValueError(f"unknown kind {spec['kind']!r} for column {col!r}")
    return sorted(problems)


# ---------------------------------------------------------------------------
# Exercise 3: population stability index
# ---------------------------------------------------------------------------
def psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10, eps: float = 1e-4) -> float:
    """PSI = sum_b (q_b - p_b) ln(q_b / p_b) over reference-quantile bins with open ends."""
    reference = np.asarray(reference, dtype=float).ravel()
    current = np.asarray(current, dtype=float).ravel()
    # Interior edges only: the outer bins are (-inf, e_1) and [e_last, +inf), so a value
    # beyond the reference range still lands in a bin instead of being dropped.
    edges = np.unique(np.quantile(reference, np.arange(1, n_bins) / n_bins))
    n_out = len(edges) + 1
    p = np.bincount(np.searchsorted(edges, reference, side="right"), minlength=n_out) / len(reference)
    q = np.bincount(np.searchsorted(edges, current, side="right"), minlength=n_out) / len(current)
    p, q = np.maximum(p, eps), np.maximum(q, eps)            # floor empty bins, no renormalizing
    return float(np.sum((q - p) * np.log(q / p)))


# ---------------------------------------------------------------------------
# Exercise 4: two-sample Kolmogorov-Smirnov test
# ---------------------------------------------------------------------------
def ks_2samp(x: np.ndarray, y: np.ndarray, n_terms: int = 100) -> tuple[float, float]:
    """(D, p) with p = Q_KS(sqrt(m n / (m + n)) D), the Kolmogorov limit."""
    x = np.sort(np.asarray(x, dtype=float).ravel())
    y = np.sort(np.asarray(y, dtype=float).ravel())
    m, n = len(x), len(y)
    grid = np.concatenate([x, y])
    # Both ECDFs at every pooled point; side="right" counts values <= t, so ties are right.
    fx = np.searchsorted(x, grid, side="right") / m
    fy = np.searchsorted(y, grid, side="right") / n
    d = float(np.max(np.abs(fx - fy)))
    lam = np.sqrt(m * n / (m + n)) * d                       # effective sample size m n / (m + n)
    if lam < 0.2:                                            # Q(0.2) = 1 - 5e-13
        return d, 1.0
    k = np.arange(1, n_terms + 1)
    p = 2.0 * np.sum((-1.0) ** (k - 1) * np.exp(-2.0 * k**2 * lam**2))
    return d, float(np.clip(p, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Exercise 5: two-sided tabular CUSUM
# ---------------------------------------------------------------------------
def cusum(x: np.ndarray, target: float, k: float, h: float) -> tuple[int, np.ndarray, np.ndarray]:
    """(first alarm index or -1, S_plus, S_minus)."""
    x = np.asarray(x, dtype=float).ravel()
    s_pos, s_neg = np.zeros_like(x), np.zeros_like(x)
    hi = lo = 0.0
    alarm = -1
    for t, xt in enumerate(x):
        hi = max(0.0, hi + (xt - target) - k)                # clamp at 0: good news does not bank credit
        lo = max(0.0, lo - (xt - target) - k)
        s_pos[t], s_neg[t] = hi, lo
        if alarm < 0 and (hi > h or lo > h):
            alarm = t
    return alarm, s_pos, s_neg


# ---------------------------------------------------------------------------
# Exercise 6: confidence-based performance estimation (no labels needed)
# ---------------------------------------------------------------------------
def cbpe_accuracy(proba: np.ndarray) -> tuple[float, float]:
    """Expected accuracy of argmax predictions, and its standard deviation, if calibrated."""
    P = np.asarray(proba, dtype=float)
    if P.ndim == 1:
        P = np.stack([1.0 - P, P], axis=1)
    c = P.max(axis=1)                    # P(argmax prediction is correct) for a calibrated model
    n = len(c)
    mean = float(c.mean())
    std = float(np.sqrt(np.sum(c * (1.0 - c))) / n)          # Poisson-binomial variance, divided by n^2
    return mean, std


# ---------------------------------------------------------------------------
# Exercise 7: point-in-time correct feature join
# ---------------------------------------------------------------------------
def point_in_time_join(
    events: pd.DataFrame, features: pd.DataFrame, key: str, ts: str, ttl: pd.Timedelta
) -> pd.DataFrame:
    """For each event, the newest feature row with the same key, strictly older, within ttl."""
    feat_cols = [c for c in features.columns if c not in (key, ts)]
    ev = events.assign(_row=np.arange(len(events)))          # remember the caller's order
    ft = features.rename(columns={ts: "feature_ts"})
    merged = pd.merge_asof(
        ev.sort_values(ts), ft.sort_values("feature_ts"),
        left_on=ts, right_on="feature_ts", by=key,
        direction="backward",            # never look into the future
        allow_exact_matches=False,       # a feature stamped at the event time may already contain the label
        tolerance=ttl,                   # stale features are as bad as missing ones
    )
    merged = merged.sort_values("_row")
    merged.index = events.index          # restore the caller's order and index
    return merged[list(events.columns) + feat_cols + ["feature_ts"]]


# ---------------------------------------------------------------------------
# Exercise 8: kernel two-sample test (MMD) for multivariate drift
# ---------------------------------------------------------------------------
def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    d = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2.0 * A @ B.T
    return np.maximum(d, 0.0)


def median_heuristic(X: np.ndarray, Y: np.ndarray) -> float:
    """Median Euclidean distance over distinct pairs of the pooled sample."""
    Z = np.vstack([np.asarray(X, dtype=float), np.asarray(Y, dtype=float)])
    iu = np.triu_indices(len(Z), k=1)
    return float(np.median(np.sqrt(_sq_dists(Z, Z)[iu])))


def mmd2_unbiased(X: np.ndarray, Y: np.ndarray, bandwidth: float | None = None) -> float:
    """Unbiased MMD^2 (Gretton et al. 2012, Lemma 6, eq. 3) with an RBF kernel."""
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    sigma = median_heuristic(X, Y) if bandwidth is None else float(bandwidth)
    g = 1.0 / (2.0 * sigma**2)
    Kxx, Kyy, Kxy = np.exp(-g * _sq_dists(X, X)), np.exp(-g * _sq_dists(Y, Y)), np.exp(-g * _sq_dists(X, Y))
    m, n = len(X), len(Y)
    # Drop the diagonal k(x_i, x_i) = 1: keeping it gives the biased V-statistic.
    t_xx = (Kxx.sum() - np.trace(Kxx)) / (m * (m - 1))
    t_yy = (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1))
    return float(t_xx + t_yy - 2.0 * Kxy.mean())


def mmd_permutation_test(
    X: np.ndarray, Y: np.ndarray, n_perm: int = 200, bandwidth: float | None = None, seed: int = 0
) -> tuple[float, float]:
    """(mmd2, p) with p = (1 + #{permuted mmd2 >= observed}) / (1 + n_perm)."""
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    sigma = median_heuristic(X, Y) if bandwidth is None else float(bandwidth)
    Z = np.vstack([X, Y])
    K = np.exp(-_sq_dists(Z, Z) / (2.0 * sigma**2))          # one kernel matrix, reused by every permutation
    m, n = len(X), len(Y)

    def stat(ix: np.ndarray, iy: np.ndarray) -> float:
        kxx, kyy, kxy = K[np.ix_(ix, ix)], K[np.ix_(iy, iy)], K[np.ix_(ix, iy)]
        return ((kxx.sum() - np.trace(kxx)) / (m * (m - 1))
                + (kyy.sum() - np.trace(kyy)) / (n * (n - 1)) - 2.0 * kxy.mean())

    idx = np.arange(m + n)
    observed = stat(idx[:m], idx[m:])
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        perm = rng.permutation(m + n)
        hits += stat(perm[:m], perm[m:]) >= observed
    return float(observed), (1.0 + hits) / (1.0 + n_perm)    # +1: the observed split is one of the permutations


# ---------------------------------------------------------------------------
# Exercise 9: black-box shift estimation under label shift
# ---------------------------------------------------------------------------
def bbse(
    y_src: np.ndarray, yhat_src: np.ndarray, yhat_tgt: np.ndarray, n_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    """(w, q): importance weights q(y)/p(y) and the estimated target label distribution q."""
    y_src, yhat_src, yhat_tgt = (np.asarray(a, dtype=int).ravel() for a in (y_src, yhat_src, yhat_tgt))
    n = len(y_src)
    C = np.zeros((n_classes, n_classes))
    np.add.at(C, (yhat_src, y_src), 1.0 / n)                  # C[i, j] = P_src(yhat = i, y = j): the JOINT
    mu = np.bincount(yhat_tgt, minlength=n_classes) / len(yhat_tgt)    # q(yhat = i)
    p_src = np.bincount(y_src, minlength=n_classes) / n
    w, *_ = np.linalg.lstsq(C, mu, rcond=None)                # mu = C w  (Lipton et al. 2018, section 4)
    w = np.maximum(w, 0.0)                                    # a ratio of probabilities cannot be negative
    q = w * p_src
    q = q / q.sum()
    w = np.divide(q, p_src, out=np.zeros_like(q), where=p_src > 0)    # consistent with the normalized q
    return w, q


# ---------------------------------------------------------------------------
# Exercise 10: a release gate: paired non-inferiority plus slice checks
# ---------------------------------------------------------------------------
def promotion_gate(
    champ_correct: np.ndarray,
    chal_correct: np.ndarray,
    slices: np.ndarray | None = None,
    margin: float = 0.01,
    slice_margin: float = 0.05,
    min_slice_size: int = 30,
    alpha: float = 0.05,
) -> dict:
    """Promote the challenger iff it is non-inferior overall and no large slice regresses."""
    a = np.asarray(champ_correct, dtype=float).ravel()
    b = np.asarray(chal_correct, dtype=float).ravel()
    d = b - a                                                 # PAIRED: one difference per example
    n = len(d)
    diff = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))                    # covariance between a and b cancels here
    lcb = diff - NormalDist().inv_cdf(1.0 - alpha) * se       # ONE-sided: we only care about "worse"
    failing = []
    if slices is not None:
        slices = np.asarray(slices)
        for s in np.unique(slices):
            mask = slices == s
            if mask.sum() >= min_slice_size and d[mask].mean() < -slice_margin:
                failing.append(s.item() if hasattr(s, "item") else s)
    return {
        "promote": bool(lcb > -margin and not failing),
        "diff": diff,
        "se": se,
        "lcb": float(lcb),
        "failing_slices": sorted(failing),
    }
