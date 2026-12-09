"""Week 24 exercises: MLOps (reproducible splits, data contracts, drift, monitoring, release gates).

Implement each function, then grade yourself:

    pytest weeks/w24 -q                  # all tests (exercises + debug drills)
    pytest weeks/w24 -k psi              # one exercise
    python check.py weeks/w24            # the gate

Rules: NumPy, SciPy, pandas and the standard library only. Read the docstring
first: it states shapes, dtypes, the source equation and the constraints. The
exercises get harder as the numbers go up. Exercises 3, 4, 8 and 2 are the
building blocks of the drift monitor in the capstone (build/BUILD.md), and
Exercise 10 is its release gate.
Lecture notes: weeks/w24/notes.md. Paper guide: papers/ml-tech-debt.md.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Exercise 1: deterministic, group-aware train/test split
# ---------------------------------------------------------------------------
def stable_split(keys: Iterable, test_frac: float = 0.2, salt: str = "v1") -> np.ndarray:
    """Assign each key to train or test from a hash of the key, not from a random draw.

    For every key, let digest = sha256(f"{salt}:{key}".encode("utf-8")).digest() and
    u = int.from_bytes(digest[:8], "big") / 2**64, a number in [0, 1). The key is in
    the test set exactly when u < test_frac.

    Args:
        keys: an iterable of n keys (user ids, document ids, ...); str(key) is hashed,
            so equal keys always land on the same side (no group leakage).
        test_frac: fraction of keys that go to test, in [0, 1].
        salt: changing it reshuffles the whole assignment; keep it fixed for a dataset's life.
    Returns:
        (n,) bool array, True = test.
    Properties you get for free (the tests check them): the same answer in every
    process and on every machine; adding new keys never moves old ones; the test set
    at 0.1 is a subset of the test set at 0.2.
    Constraints: hashlib only. Python's built-in hash() is salted per process.
    Notes: notes.md §2.
    """
    raise NotImplementedError("Exercise 1: stable_split")


# ---------------------------------------------------------------------------
# Exercise 2: validate a batch against a data contract
# ---------------------------------------------------------------------------
def validate_batch(df: pd.DataFrame, schema: dict) -> list[tuple[str, str]]:
    """Check a batch of rows against a data contract and list every violation.

    schema maps column name -> spec dict with keys:
        "kind": "numeric" or "categorical"            (required)
        "min", "max": inclusive bounds (numeric only)  (optional)
        "allowed": collection of allowed values (categorical only) (optional)
        "max_null_frac": largest allowed fraction of nulls, default 0.0
        "min_unique": smallest allowed number of distinct non-null values (optional)

    Report (column, check) for each violated check, where check is one of:
        "missing"    a schema column is absent from df
        "unexpected" a df column is not in the schema
        "nulls"      null fraction > max_null_frac (equal is allowed)
        "dtype"      kind "numeric" but the column is not a numeric dtype, or is bool;
                     when this fires, skip "min"/"max" for that column
        "min"/"max"  some non-null value is below min / above max
        "allowed"    some non-null value is not in "allowed"
        "unique"     fewer than min_unique distinct non-null values
    Nulls (None, NaN, NaT) count only toward "nulls"; every other check ignores them.

    Returns:
        sorted list of (column, check) tuples, each at most once; [] for a clean batch.
    Raises:
        ValueError for an unknown "kind".
    Notes: notes.md §3 (data contracts). Paper: papers/ml-tech-debt.md (§3 and §8).
    """
    raise NotImplementedError("Exercise 2: validate_batch")


# ---------------------------------------------------------------------------
# Exercise 3: population stability index
# ---------------------------------------------------------------------------
def psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index of a numeric feature, binned on reference quantiles.

    PSI = sum_b (q_b - p_b) * ln(q_b / p_b)

    Bins: interior edges e = np.unique(np.quantile(reference, [1, ..., n_bins-1] / n_bins))
    (NumPy's default "linear" quantile method). With e_1 < ... < e_K the bins are
    (-inf, e_1), [e_1, e_2), ..., [e_K, +inf): K + 1 bins with OPEN outer ends, so a value
    outside the reference range is counted in an outer bin, never dropped
    (np.searchsorted(e, x, side="right") gives the bin index).
    p_b, q_b: the fraction of reference / current values in bin b, then floored at eps
    with np.maximum (no renormalization afterwards).

    Args:
        reference: (n,) float, the training-time sample. current: (m,) float.
    Returns:
        PSI as a float >= 0. It is exactly 0 when current == reference.
    Notes: notes.md §5.1 (PSI is the symmetrized KL divergence). Rule of thumb used in
    industry: < 0.1 stable, 0.1-0.25 watch, > 0.25 act. The notes show why that rule
    ignores sample size.
    """
    raise NotImplementedError("Exercise 3: psi")


# ---------------------------------------------------------------------------
# Exercise 4: two-sample Kolmogorov-Smirnov test
# ---------------------------------------------------------------------------
def ks_2samp(x: np.ndarray, y: np.ndarray, n_terms: int = 100) -> tuple[float, float]:
    """Two-sample KS statistic and its asymptotic two-sided p-value.

    D = max_t |F_x(t) - F_y(t)| over the pooled sample points, with empirical CDFs
    F(t) = #{values <= t} / size (ties matter: count values equal to t).
    p = Q(lam) with lam = sqrt(m n / (m + n)) * D and the Kolmogorov tail
        Q(lam) = 2 * sum_{k=1}^{n_terms} (-1)^(k-1) exp(-2 k^2 lam^2),
    clipped to [0, 1]. For lam < 0.2 return p = 1.0 (Q(0.2) = 1 - 5e-13 and the series
    converges slowly there).

    Args:
        x: (m,) float. y: (n,) float. Sizes may differ.
    Returns:
        (D, p) as floats. D matches scipy.stats.ks_2samp(x, y).statistic; p matches
        scipy.stats.kstwobign.sf(lam). (scipy's own method="asymp" uses a finite-n
        distribution instead, so its p differs slightly.)
    Constraints: vectorized (sort plus np.searchsorted), no Python loop over the data.
    Notes: notes.md §5.2.
    """
    raise NotImplementedError("Exercise 4: ks_2samp")


# ---------------------------------------------------------------------------
# Exercise 5: two-sided tabular CUSUM
# ---------------------------------------------------------------------------
def cusum(x: np.ndarray, target: float, k: float, h: float) -> tuple[int, np.ndarray, np.ndarray]:
    """Two-sided tabular CUSUM (Page 1954; NIST e-Handbook §6.3.2.3) on a metric stream.

    S+_t = max(0, S+_{t-1} + (x_t - target) - k)
    S-_t = max(0, S-_{t-1} - (x_t - target) - k),    S+_{-1} = S-_{-1} = 0.

    Args:
        x: (T,) float stream, for example an hourly error rate or a drift score.
        target: the in-control mean. k: the allowance (slack), usually half the shift
            you want to detect. h: the decision interval.
    Returns:
        (alarm, s_pos, s_neg): alarm is the first index t with S+_t > h or S-_t > h
        (strictly greater), or -1 if there is none; s_pos and s_neg are (T,) float
        arrays of the statistics. Keep updating after an alarm (no reset).
    Notes: notes.md §6 (the derivation from the log-likelihood ratio, and the average run length).
    """
    raise NotImplementedError("Exercise 5: cusum")


# ---------------------------------------------------------------------------
# Exercise 6: confidence-based performance estimation (no labels needed)
# ---------------------------------------------------------------------------
def cbpe_accuracy(proba: np.ndarray) -> tuple[float, float]:
    """Estimate today's accuracy from predicted probabilities alone (NannyML's CBPE idea).

    If the model is calibrated, its argmax prediction on row i is correct with
    probability c_i = max_j P[i, j], independently across rows. So the number correct
    is a sum of independent Bernoulli(c_i) (a Poisson-binomial), and
        E[accuracy]   = (1/n) sum_i c_i
        Std[accuracy] = sqrt(sum_i c_i (1 - c_i)) / n.

    Args:
        proba: (n, k) float rows that sum to 1, or (n,) float = P(class 1) for a binary model.
    Returns:
        (expected_accuracy, std) as floats.
    Notes: notes.md §7.1. Only valid while the model stays calibrated on the new data:
    the notes show when that assumption fails.
    """
    raise NotImplementedError("Exercise 6: cbpe_accuracy")


# ---------------------------------------------------------------------------
# Exercise 7: point-in-time correct feature join
# ---------------------------------------------------------------------------
def point_in_time_join(
    events: pd.DataFrame, features: pd.DataFrame, key: str, ts: str, ttl: pd.Timedelta
) -> pd.DataFrame:
    """Attach to every event the feature values that were known just before it happened.

    For each row of events, take the feature row with the same `key` whose timestamp
    `ts` is STRICTLY earlier than the event's `ts` and is the newest such row, provided
    event_ts - feature_ts <= ttl. Otherwise the feature values are missing (NaN, NaT).

    Args:
        events: DataFrame with columns key, ts (datetime64) and any others (e.g. the label).
            Any order, any index.
        features: DataFrame with columns key, ts (datetime64) and feature columns whose
            names do not clash with the event columns. Any order.
        ttl: the largest allowed feature age (inclusive).
    Returns:
        DataFrame with the same index and row order as events. Columns: the event columns
        (unchanged), then the feature columns in features' order, then "feature_ts" (the
        timestamp of the feature row used, NaT if none).
    Hint: pandas.merge_asof (read its allow_exact_matches and tolerance arguments), or a
    groupby plus np.searchsorted.
    Notes: notes.md §3.2 (why "strictly earlier" and why a TTL).
    """
    raise NotImplementedError("Exercise 7: point_in_time_join")


# ---------------------------------------------------------------------------
# Exercise 8: kernel two-sample test (MMD) for multivariate drift
# ---------------------------------------------------------------------------
def mmd2_unbiased(X: np.ndarray, Y: np.ndarray, bandwidth: float | None = None) -> float:
    """Unbiased squared maximum mean discrepancy (Gretton et al. 2012, Lemma 6, eq. 3).

    MMD^2_u = 1/(m(m-1)) sum_{i != j} k(x_i, x_j) + 1/(n(n-1)) sum_{i != j} k(y_i, y_j)
              - 2/(mn) sum_{i, j} k(x_i, y_j),
    with the RBF kernel k(a, b) = exp(-||a - b||^2 / (2 sigma^2)).

    Args:
        X: (m, d) float, m >= 2. Y: (n, d) float, n >= 2.
        bandwidth: sigma. If None, use the median heuristic: the median Euclidean distance
            ||z_i - z_j|| over all pairs i < j of the pooled sample Z = [X; Y].
    Returns:
        MMD^2_u as a float. It can be negative: it is unbiased, so under p = q it averages 0.
    Constraints: vectorized (one squared-distance matrix per block, no Python loops).
    Paper: Gretton, Borgwardt, Rasch, Schoelkopf and Smola, JMLR 13 (2012). Notes: notes.md §5.3.
    """
    raise NotImplementedError("Exercise 8: mmd2_unbiased")


def mmd_permutation_test(
    X: np.ndarray, Y: np.ndarray, n_perm: int = 200, bandwidth: float | None = None, seed: int = 0
) -> tuple[float, float]:
    """Permutation test of p = q with the MMD^2_u statistic.

    Fix sigma once from the pooled sample (median heuristic if bandwidth is None). Then
    with rng = np.random.default_rng(seed), repeat n_perm times: perm = rng.permutation(m + n),
    treat the first m pooled rows as X and the rest as Y, recompute MMD^2_u.

    Returns:
        (mmd2_observed, p) with p = (1 + #{permuted >= observed}) / (1 + n_perm), so
        1/(1 + n_perm) <= p <= 1. Never 0.
    Constraints: build the pooled kernel matrix once and index into it per permutation.
    Notes: notes.md §5.3 (why the +1).
    """
    raise NotImplementedError("Exercise 8: mmd_permutation_test")


# ---------------------------------------------------------------------------
# Exercise 9: black-box shift estimation under label shift
# ---------------------------------------------------------------------------
def bbse(
    y_src: np.ndarray, yhat_src: np.ndarray, yhat_tgt: np.ndarray, n_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the new label distribution from a fixed classifier's predictions (BBSE).

    Under label shift (p(x|y) stays fixed, p(y) changes to q(y)), Lipton, Wang and Smola
    (ICML 2018, §4, eq. 1) show  q(yhat = i) = sum_j P_src(yhat = i, y = j) * w_j  with
    w_j = q(y = j) / p(y = j). In matrix form mu = C w, where
        C[i, j] = (1/n_src) #{source rows with yhat = i and y = j}   (the JOINT, not P(yhat|y))
        mu[i]   = fraction of target rows with yhat = i.
    Solve C w = mu with np.linalg.lstsq, clip w at 0, set q = w * p_src normalized to
    sum to 1 (p_src = the source label frequencies), then return w = q / p_src
    (0 where p_src = 0), so that sum_j w_j p_src_j = 1.

    Args:
        y_src, yhat_src: (n_src,) int labels and predictions on held-out SOURCE data.
        yhat_tgt: (n_tgt,) int predictions on unlabeled TARGET data.
        n_classes: number of classes K; labels are 0..K-1.
    Returns:
        (w, q): (K,) float importance weights and (K,) float target label distribution.
    Paper: arXiv 1802.03916. Notes: notes.md §7.2.
    """
    raise NotImplementedError("Exercise 9: bbse")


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
    """Decide whether a challenger model may replace the champion.

    Both models are scored on the SAME n examples (0/1 correct, or any per-example score).
    d_i = chal_i - champ_i (paired), diff = mean(d), se = std(d, ddof=1) / sqrt(n),
    lcb = diff - z_{1-alpha} * se: a ONE-sided lower confidence bound
    (z from statistics.NormalDist().inv_cdf or scipy.stats.norm.ppf).
    Non-inferior means lcb > -margin.
    A slice fails when it has at least min_slice_size examples and mean(d over the slice)
    < -slice_margin. Slices with fewer examples are ignored.
    promote = non-inferior and no slice fails.

    Args:
        champ_correct, chal_correct: (n,) float or bool.
        slices: (n,) labels (str or int) or None.
    Returns:
        dict with keys "promote" (bool), "diff", "se", "lcb" (floats) and
        "failing_slices" (sorted list of slice labels).
    Notes: notes.md §8 (why paired, why one-sided, and how big n must be).
    Week 22 built the paired standard error; this exercise turns it into a decision.
    """
    raise NotImplementedError("Exercise 10: promotion_gate")
