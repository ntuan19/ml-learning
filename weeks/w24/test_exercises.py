"""Tests for Week 24: run `pytest weeks/w24 -q`, or one exercise with `-k <name>`.

References used: hashlib, SciPy (ks_2samp, kstwobign), pandas, brute-force loops,
Monte Carlo simulation of the assumptions each estimator relies on, and small
cases you can check by hand. Every test fails against the blank stubs and the
buggy debug files; see `python check.py --verify weeks/w24`.
"""
import hashlib
import os
import subprocess
import sys
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest
import scipy.stats as st

from mlgrade import load, source_path

ex = load(__file__)
dbg_skew = load(__file__, "debug_serving_skew")
dbg_repro = load(__file__, "debug_repro_features")


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Exercise 1: stable_split
# ---------------------------------------------------------------------------
def _ref_u(key, salt="v1"):
    d = hashlib.sha256(f"{salt}:{key}".encode("utf-8")).digest()
    return int.from_bytes(d[:8], "big") / 2.0**64


def test_stable_split_matches_the_sha256_rule():
    keys = [f"user-{i}" for i in range(200)] + [17, 3.5, "é"]
    got = ex.stable_split(keys, test_frac=0.3)
    ref = np.array([_ref_u(k) < 0.3 for k in keys])
    assert isinstance(got, np.ndarray) and got.dtype == bool and got.shape == (len(keys),)
    assert np.array_equal(got, ref), "u = int.from_bytes(sha256(f'{salt}:{key}')[:8], 'big') / 2**64; test iff u < test_frac"


def test_stable_split_fraction_is_close_to_test_frac():
    got = ex.stable_split(range(20_000), test_frac=0.2)
    assert abs(got.mean() - 0.2) < 4 * np.sqrt(0.2 * 0.8 / 20_000)


def test_stable_split_keeps_groups_together_and_old_keys_fixed():
    keys = [f"u{i % 37}" for i in range(500)]           # 37 users, many rows each
    got = ex.stable_split(keys)
    for u in set(keys):
        side = got[[k == u for k in keys]]
        assert side.all() or not side.any(), f"rows of {u} were split across train and test (group leakage)"
    more = ex.stable_split(keys + [f"new{i}" for i in range(300)])
    assert np.array_equal(more[:500], got), "adding new keys must not move old ones (a random split would)"


def test_stable_split_is_nested_in_test_frac_and_salt_reshuffles():
    keys = list(range(5000))
    small, big = ex.stable_split(keys, 0.1), ex.stable_split(keys, 0.2)
    assert not np.any(small & ~big), "every key in the 10% test set must be in the 20% test set"
    other = ex.stable_split(keys, 0.2, salt="v2")
    agree = np.mean(other == big)
    assert 0.64 < agree < 0.72, f"agreement {agree:.3f}: a new salt should look independent (0.2^2 + 0.8^2 = 0.68)"


# ---------------------------------------------------------------------------
# Exercise 2: validate_batch
# ---------------------------------------------------------------------------
SCHEMA = {
    "age": {"kind": "numeric", "min": 18, "max": 120},
    "spend": {"kind": "numeric", "min": 0.0, "max_null_frac": 0.25},
    "plan": {"kind": "categorical", "allowed": {"free", "pro", "team"}, "min_unique": 2},
}


def _clean_df():
    return pd.DataFrame({"age": [25, 40, 61, 33], "spend": [10.0, np.nan, 3.5, 0.0],
                         "plan": ["free", "pro", "team", "pro"]})


def test_validate_batch_clean_batch_has_no_violations():
    assert ex.validate_batch(_clean_df(), SCHEMA) == [], "1 null of 4 is 25%, exactly max_null_frac: allowed"


def test_validate_batch_reports_each_violation_once_and_sorted():
    df = _clean_df()
    df.loc[0, "age"] = 12
    df.loc[1, "age"] = 130
    df.loc[2, "plan"] = "enterprise"
    df["extra"] = 1
    got = ex.validate_batch(df, SCHEMA)
    assert got == [("age", "max"), ("age", "min"), ("extra", "unexpected"), ("plan", "allowed")]


def test_validate_batch_missing_column_and_null_fraction():
    df = _clean_df().drop(columns=["plan"])
    df.loc[0, "spend"] = np.nan                         # now 2 of 4 null > 25%
    assert ex.validate_batch(df, SCHEMA) == [("plan", "missing"), ("spend", "nulls")]


def test_validate_batch_nulls_do_not_trip_range_or_allowed_checks():
    df = pd.DataFrame({"age": [30.0, np.nan], "spend": [1.0, 2.0], "plan": [None, "free"]})
    got = ex.validate_batch(df, SCHEMA)
    assert ("age", "min") not in got and ("plan", "allowed") not in got, "NaN < 18 is False; None is not a plan"
    assert got == [("age", "nulls"), ("plan", "nulls"), ("plan", "unique")]


def test_validate_batch_dtype_check_catches_strings_and_bools():
    df = _clean_df()
    df["age"] = ["25", "40", "61", "33"]                # numbers that arrived as text
    df["spend"] = [True, False, True, True]
    got = ex.validate_batch(df, SCHEMA)
    assert got == [("age", "dtype"), ("spend", "dtype")], "a dtype failure also skips that column's min/max"


def test_validate_batch_bounds_are_inclusive():
    df = _clean_df()
    df["age"] = [18, 120, 61, 33]                       # exactly min and exactly max
    assert ex.validate_batch(df, SCHEMA) == [], "min and max are inclusive: 18 and 120 are valid ages"


def test_validate_batch_dtype_failure_still_counts_nulls():
    df = _clean_df()
    df["age"] = ["25", None, "61", "33"]                # text, with one null (age allows none)
    assert ex.validate_batch(df, SCHEMA) == [("age", "dtype"), ("age", "nulls")], \
        "a dtype failure skips only min/max: the null check still runs"


def test_validate_batch_unknown_kind_raises():
    with pytest.raises(ValueError):
        ex.validate_batch(_clean_df(), {**SCHEMA, "age": {"kind": "number"}})


# ---------------------------------------------------------------------------
# Exercise 3: psi
# ---------------------------------------------------------------------------
def _ref_psi(r, c, n_bins=10, eps=1e-4):
    r, c = np.asarray(r, float), np.asarray(c, float)
    e = np.unique(np.quantile(r, np.arange(1, n_bins) / n_bins))
    def frac(x):
        out = []
        for b in range(len(e) + 1):
            lo = -np.inf if b == 0 else e[b - 1]
            hi = np.inf if b == len(e) else e[b]
            out.append(np.mean((x >= lo) & (x < hi)))
        return np.maximum(np.array(out), eps)
    p, q = frac(r), frac(c)
    return float(np.sum((q - p) * np.log(q / p)))


def test_psi_hand_example():
    got = ex.psi(np.arange(10), [0] * 6 + [9] * 4, n_bins=2)
    want = 0.1 * np.log(1.2) + 0.1 * np.log(1.25)       # p = (.5, .5), q = (.6, .4)
    assert np.isclose(got, want, atol=1e-12), f"{got} vs {want}"


def test_psi_is_zero_on_identical_samples():
    x = _rng(1).normal(size=1000)
    assert abs(ex.psi(x, x)) < 1e-12


def test_psi_matches_reference_on_random_and_tied_data():
    rng = _rng(2)
    for r, c, nb in [
        (rng.normal(size=3000), rng.normal(0.3, 1.2, size=800), 10),
        (rng.exponential(size=2000), rng.exponential(1.5, size=2000), 20),
        (rng.integers(0, 4, 1000).astype(float), rng.integers(0, 5, 700).astype(float), 10),  # ties: few unique edges
    ]:
        assert np.isclose(ex.psi(r, c, n_bins=nb), _ref_psi(r, c, nb), atol=1e-10), \
            "bin on reference quantiles (np.unique of the interior edges), not on equal-width bins"


def test_psi_counts_values_outside_the_reference_range():
    r = np.arange(100.0)
    got = ex.psi(r, np.full(50, 1000.0))
    want = 9 * (1e-4 - 0.1) * np.log(1e-4 / 0.1) + 0.9 * np.log(10)    # all mass in the open top bin
    assert np.isclose(got, want, rtol=1e-9), f"PSI {got:.3f} vs {want:.3f}: values above the reference max must count"
    assert ex.psi(r, np.full(50, 1e6)) == pytest.approx(got), "further out cannot look less drifted"


# ---------------------------------------------------------------------------
# Exercise 4: ks_2samp
# ---------------------------------------------------------------------------
def test_ks_statistic_matches_scipy_with_unequal_sizes():
    rng = _rng(3)
    x, y = rng.normal(size=300), rng.normal(0.2, 1.0, size=170)
    d, _ = ex.ks_2samp(x, y)
    assert np.isclose(d, st.ks_2samp(x, y).statistic, atol=1e-12)


def test_ks_statistic_handles_ties():
    rng = _rng(4)
    x, y = rng.integers(0, 6, 400).astype(float), rng.integers(0, 7, 250).astype(float)
    d, _ = ex.ks_2samp(x, y)
    assert np.isclose(d, st.ks_2samp(x, y).statistic, atol=1e-12), \
        "with ties, compare the ECDFs after each whole tied block (#values <= t), not one sorted element at a time"


def test_ks_pvalue_is_the_kolmogorov_limit_at_effective_n():
    rng = _rng(5)
    for m, n, shift in [(500, 200, 0.15), (1000, 1000, 0.1), (80, 3000, 0.4)]:
        x, y = rng.normal(size=m), rng.normal(shift, 1.0, size=n)
        d, p = ex.ks_2samp(x, y)
        lam = np.sqrt(m * n / (m + n)) * d
        assert np.isclose(p, st.kstwobign.sf(lam), atol=1e-10), "lam = sqrt(m n / (m + n)) D; Q = 2 sum (-1)^(k-1) e^(-2k^2 lam^2)"


def test_ks_identical_samples_and_symmetry():
    x = _rng(6).normal(size=200)
    assert ex.ks_2samp(x, x) == (0.0, 1.0)
    y = _rng(7).normal(0.5, 1.0, size=150)
    assert np.allclose(ex.ks_2samp(x, y), ex.ks_2samp(y, x), atol=1e-12)


def test_ks_large_n_flags_a_shift_nobody_cares_about():
    rng = _rng(8)
    x, y = rng.normal(size=200_000), rng.normal(0.02, 1.0, size=200_000)   # a 0.02 sigma shift
    d, p = ex.ks_2samp(x, y)
    assert d < 0.02 and p < 1e-3, "at n = 200k a tiny, harmless shift is 'highly significant' (notes §5.2)"


# ---------------------------------------------------------------------------
# Exercise 5: cusum
# ---------------------------------------------------------------------------
def test_cusum_hand_example_upward():
    alarm, sp, sn = ex.cusum([0, 0, 2, 2, 2], target=0.0, k=0.5, h=2.0)
    assert np.allclose(sp, [0, 0, 1.5, 3.0, 4.5]) and np.allclose(sn, 0)
    assert alarm == 3, "first t with S+ > h (strictly): S+ = 3.0 at t = 3"


def test_cusum_detects_a_downward_shift_with_s_minus():
    alarm, sp, sn = ex.cusum([10, 9, 8, 8, 8], target=10.0, k=0.5, h=3.0)
    assert np.allclose(sn, [0, 0.5, 2.0, 3.5, 5.0]) and np.allclose(sp, 0)
    assert alarm == 3


def test_cusum_clamps_at_zero_so_good_news_is_not_banked():
    x = [-5.0] * 10 + [1.0] * 6
    alarm, sp, sn = ex.cusum(x, target=0.0, k=0.5, h=10.0)
    assert np.allclose(sp, [0] * 10 + [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]), \
        "S+ restarts from 0 after the low values; without the clamp it would stay far below 0"
    assert sn[0] == pytest.approx(4.5) and alarm == 2


def test_cusum_no_alarm_returns_minus_one_and_strict_threshold():
    alarm, _, _ = ex.cusum([0.5, 1.0, 1.0], target=0.0, k=0.5, h=1.0)
    assert alarm == -1, "S+ = (0, 0.5, 1.0): equal to h is not an alarm"


def test_cusum_in_control_run_length_matches_the_tables():
    rng = _rng(9)
    runs = []
    for _ in range(300):
        alarm, _, _ = ex.cusum(rng.normal(size=2000), target=0.0, k=0.5, h=4.0)
        runs.append(alarm + 1 if alarm >= 0 else 2000)
    arl = np.mean(runs)
    assert 135 < arl < 215, f"ARL0 {arl:.0f}: NIST gives 336 per side for k = 0.5, h = 4, so about 168 two-sided"


# ---------------------------------------------------------------------------
# Exercise 6: cbpe_accuracy
# ---------------------------------------------------------------------------
def test_cbpe_hand_example():
    mean, std = ex.cbpe_accuracy(np.array([[0.9, 0.1], [0.4, 0.6], [0.5, 0.5]]))
    assert np.isclose(mean, 2 / 3) and np.isclose(std, np.sqrt(0.09 + 0.24 + 0.25) / 3), \
        "c = max prob = (.9, .6, .5); std = sqrt(sum c(1-c)) / n, not sqrt(p(1-p)/n)"


def test_cbpe_binary_vector_equals_two_columns():
    p = _rng(10).uniform(size=50)
    assert np.allclose(ex.cbpe_accuracy(p), ex.cbpe_accuracy(np.column_stack([1 - p, p])))


def test_cbpe_matches_simulation_of_a_calibrated_model():
    rng = _rng(11)
    logits = rng.normal(0, 2.0, size=(300, 4))
    P = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    pred = P.argmax(1)
    accs = []
    for _ in range(3000):                               # labels drawn from the model's own probabilities
        u = rng.uniform(size=(300, 1))
        y = (u > np.cumsum(P, axis=1)).sum(1)
        accs.append(np.mean(y == pred))
    mean, std = ex.cbpe_accuracy(P)
    assert abs(mean - np.mean(accs)) < 0.003 and abs(std / np.std(accs) - 1) < 0.08


# ---------------------------------------------------------------------------
# Exercise 7: point_in_time_join
# ---------------------------------------------------------------------------
def _ts(*days):
    return pd.to_datetime([f"2026-01-{d:02d}" for d in days])


def _brute_pit(events, features, key, ts, ttl):
    rows = []
    fcols = [c for c in features.columns if c not in (key, ts)]
    for _, e in events.iterrows():
        f = features[(features[key] == e[key]) & (features[ts] < e[ts]) & (e[ts] - features[ts] <= ttl)]
        if len(f):
            best = f.sort_values(ts).iloc[-1]
            rows.append([best[c] for c in fcols] + [best[ts]])
        else:
            rows.append([np.nan] * len(fcols) + [pd.NaT])
    return pd.DataFrame(rows, columns=fcols + ["feature_ts"], index=events.index)


def test_pit_join_hand_example_strict_and_ttl():
    ev = pd.DataFrame({"user": ["a", "a", "b", "c"], "ts": _ts(3, 10, 5, 5), "label": [1, 0, 1, 0]},
                      index=[10, 11, 12, 13])
    ft = pd.DataFrame({"user": ["a", "a", "a", "b"], "ts": _ts(1, 3, 8, 2), "f": [1.0, 2.0, 3.0, 4.0]})
    out = ex.point_in_time_join(ev, ft, "user", "ts", pd.Timedelta(days=2))
    assert list(out.columns) == ["user", "ts", "label", "f", "feature_ts"]
    assert list(out.index) == [10, 11, 12, 13]
    assert out["f"].iloc[0] == 1.0, "the row stamped at the event time (f = 2.0) must be excluded: strictly earlier"
    assert out["f"].iloc[1] == 3.0
    assert np.isnan(out["f"].iloc[2]), "b's feature is 3 days old, older than the 2-day TTL"
    assert np.isnan(out["f"].iloc[3]) and pd.isna(out["feature_ts"].iloc[3])
    out3 = ex.point_in_time_join(ev, ft, "user", "ts", pd.Timedelta(days=3))
    assert out3["f"].iloc[2] == 4.0, "the TTL is inclusive: 3 days old is allowed at ttl = 3 days"


def test_pit_join_matches_brute_force_on_shuffled_data():
    rng = _rng(12)
    n_ev, n_ft = 120, 200
    ev = pd.DataFrame({"k": rng.integers(0, 6, n_ev),
                       "t": pd.Timestamp("2026-03-01") + pd.to_timedelta(rng.integers(0, 600, n_ev), unit="h"),
                       "y": rng.integers(0, 2, n_ev)}, index=rng.permutation(1000)[:n_ev])
    ft = pd.DataFrame({"k": rng.integers(0, 6, n_ft),
                       "t": pd.Timestamp("2026-03-01") + pd.to_timedelta(rng.integers(0, 600, n_ft), unit="h"),
                       "f1": rng.normal(size=n_ft), "f2": rng.integers(0, 100, n_ft).astype(float)})
    ttl = pd.Timedelta(hours=72)
    out = ex.point_in_time_join(ev, ft, "k", "t", ttl)
    ref = _brute_pit(ev, ft, "k", "t", ttl)
    assert out.index.equals(ev.index), "keep the caller's index and row order"
    pd.testing.assert_frame_equal(out[list(ev.columns)], ev)
    for c in ["f1", "f2"]:
        assert np.allclose(out[c].to_numpy(float), ref[c].to_numpy(float), equal_nan=True), c
    used = out["feature_ts"].notna()
    assert (out.loc[used, "feature_ts"] < out.loc[used, "t"]).all(), "a feature from the future leaks the label"


# ---------------------------------------------------------------------------
# Exercise 8: mmd2_unbiased and mmd_permutation_test
# ---------------------------------------------------------------------------
def _loop_mmd2(X, Y, s):
    k = lambda a, b: np.exp(-np.sum((a - b) ** 2) / (2 * s * s))
    m, n = len(X), len(Y)
    xx = sum(k(X[i], X[j]) for i in range(m) for j in range(m) if i != j) / (m * (m - 1))
    yy = sum(k(Y[i], Y[j]) for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    xy = sum(k(X[i], Y[j]) for i in range(m) for j in range(n)) / (m * n)
    return xx + yy - 2 * xy


def test_mmd2_matches_the_loop_formula():
    rng = _rng(13)
    X, Y = rng.normal(size=(12, 3)), rng.normal(0.5, 1.0, size=(9, 3))
    assert np.isclose(ex.mmd2_unbiased(X, Y, bandwidth=1.3), _loop_mmd2(X, Y, 1.3), atol=1e-12)


def test_mmd2_default_bandwidth_is_the_median_heuristic():
    rng = _rng(14)
    X, Y = rng.normal(size=(15, 2)), rng.normal(size=(10, 2)) * 2
    Z = np.vstack([X, Y])
    med = np.median([np.linalg.norm(Z[i] - Z[j]) for i in range(25) for j in range(i + 1, 25)])
    assert np.isclose(ex.mmd2_unbiased(X, Y), _loop_mmd2(X, Y, med), atol=1e-12)


def test_mmd2_is_unbiased_under_the_null():
    rng = _rng(15)
    vals = np.array([ex.mmd2_unbiased(rng.normal(size=(20, 2)), rng.normal(size=(20, 2)), bandwidth=1.0)
                     for _ in range(400)])
    se = vals.std(ddof=1) / np.sqrt(len(vals))
    assert abs(vals.mean()) < 4 * se, \
        f"mean {vals.mean():.4f} +/- {se:.4f}: keeping k(x_i, x_i) = 1 on the diagonal biases MMD^2 upward"
    assert (vals < 0).mean() > 0.3, "an unbiased estimate of 0 must often be negative"


def test_mmd_permutation_test_statistic_and_recipe():
    rng = _rng(22)
    X, Y = rng.normal(size=(10, 2)), rng.normal(0.3, 1.0, size=(8, 2))
    Z = np.vstack([X, Y])
    med = np.median([np.linalg.norm(Z[i] - Z[j]) for i in range(18) for j in range(i + 1, 18)])
    mmd2, p = ex.mmd_permutation_test(X, Y, n_perm=40, seed=5)
    assert np.isclose(mmd2, _loop_mmd2(X, Y, med), atol=1e-12), \
        "the observed statistic is the unbiased MMD^2 at the median-heuristic bandwidth"
    assert np.isclose(ex.mmd_permutation_test(X, Y, n_perm=5, bandwidth=0.7)[0], _loop_mmd2(X, Y, 0.7), atol=1e-12)
    perm_rng = np.random.default_rng(5)
    stats_ = [_loop_mmd2(Z[q[:10]], Z[q[10:]], med) for q in (perm_rng.permutation(18) for _ in range(40))]
    want = (1 + sum(s >= mmd2 - 1e-12 for s in stats_)) / 41
    assert p == pytest.approx(want), "rng = default_rng(seed); each perm = rng.permutation(m + n); first m rows are X"


def test_mmd_permutation_test_detects_a_correlation_change_that_ks_misses():
    rng = _rng(16)
    X = rng.normal(size=(150, 2))
    Y = rng.multivariate_normal([0, 0], [[1, 0.9], [0.9, 1]], size=150)   # same N(0,1) marginals
    assert min(st.ks_2samp(X[:, j], Y[:, j]).pvalue for j in range(2)) > 0.01
    mmd2, p = ex.mmd_permutation_test(X, Y, n_perm=200, seed=0)
    assert mmd2 > 0 and p <= 0.01, f"p = {p}: MMD sees the joint distribution, per-feature tests cannot"


def test_mmd_permutation_test_pvalue_range_and_null_calibration():
    rng = _rng(17)
    ps = []
    for i in range(25):
        X, Y = rng.normal(size=(25, 2)), rng.normal(size=(25, 2))
        _, p = ex.mmd_permutation_test(X, Y, n_perm=99, seed=i)
        assert 0.01 - 1e-12 <= p <= 1.0, "p = (1 + hits) / (1 + n_perm) is at least 1/(1 + n_perm), never 0"
        ps.append(p)
    assert 0.3 < np.mean(ps) < 0.7 and np.mean(np.array(ps) <= 0.05) <= 0.2, "under p = q the p-values are about uniform"
    X, Y = rng.normal(size=(30, 2)), rng.normal(3.0, 1.0, size=(30, 2))
    assert ex.mmd_permutation_test(X, Y, n_perm=99, seed=0)[1] == pytest.approx(0.01), \
        "a huge shift beats every permutation: p = 1/(1 + n_perm)"


# ---------------------------------------------------------------------------
# Exercise 9: bbse
# ---------------------------------------------------------------------------
def _sample_classifier(y, conf, rng):
    """yhat ~ conf[:, y] (conf[i, j] = P(yhat = i | y = j))."""
    cum = np.cumsum(conf[:, y], axis=0)
    return (rng.uniform(size=len(y)) > cum).sum(0)


CONF = np.array([[0.80, 0.15, 0.10],
                 [0.15, 0.70, 0.20],
                 [0.05, 0.15, 0.70]])


def test_bbse_exact_on_population_counts():
    # Source: 300 rows per class with exactly CONF's counts; target predictions built from q = (.6, .3, .1).
    y, yhat = [], []
    for j in range(3):
        for i in range(3):
            c = int(round(CONF[i, j] * 300))
            y += [j] * c
            yhat += [i] * c
    q = np.array([0.6, 0.3, 0.1])
    mu = CONF @ q                                       # q(yhat = i)
    yhat_tgt = np.repeat(np.arange(3), np.round(mu * 2000).astype(int))
    w, q_hat = ex.bbse(np.array(y), np.array(yhat), yhat_tgt, 3)
    assert np.allclose(q_hat, q, atol=1e-9) and np.allclose(w, q / (1 / 3), atol=1e-8), \
        "use the JOINT confusion C[i, j] = P(yhat = i, y = j): then mu = C w"


def test_bbse_recovers_label_shift_far_better_than_counting_predictions():
    rng = _rng(18)
    y_src = rng.choice(3, size=20_000, p=[1 / 3, 1 / 3, 1 / 3])
    yhat_src = _sample_classifier(y_src, CONF, rng)
    q = np.array([0.6, 0.3, 0.1])
    y_tgt = rng.choice(3, size=20_000, p=q)
    yhat_tgt = _sample_classifier(y_tgt, CONF, rng)
    w, q_hat = ex.bbse(y_src, yhat_src, yhat_tgt, 3)
    naive = np.bincount(yhat_tgt, minlength=3) / len(yhat_tgt)
    assert np.abs(q_hat - q).max() < 0.02, f"q_hat {np.round(q_hat, 3)} vs q {q}"
    assert np.abs(naive - q).max() > 0.05, "sanity: the histogram of predictions is biased toward the confusions"
    assert np.allclose(w, q_hat / (np.bincount(y_src, minlength=3) / len(y_src)))


def test_bbse_weights_are_consistent_and_nonnegative():
    rng = _rng(19)
    y_src = rng.choice(4, size=3000, p=[0.4, 0.3, 0.2, 0.1])
    yhat_src = np.where(rng.uniform(size=3000) < 0.7, y_src, rng.integers(0, 4, 3000))
    yhat_tgt = rng.choice(4, size=500, p=[0.7, 0.3, 0.0, 0.0])   # two classes vanished
    w, q = ex.bbse(y_src, yhat_src, yhat_tgt, 4)
    p_src = np.bincount(y_src, minlength=4) / 3000
    assert np.all(w >= 0) and np.all(q >= 0) and np.isclose(q.sum(), 1.0)
    assert np.isclose(np.sum(w * p_src), 1.0), "w must reweight the source to a distribution: sum w p = 1"


def test_bbse_no_shift_gives_unit_weights():
    rng = _rng(20)
    y = rng.choice(3, size=30_000, p=[0.5, 0.3, 0.2])
    yhat_src = _sample_classifier(y, CONF, rng)
    y2 = rng.choice(3, size=30_000, p=[0.5, 0.3, 0.2])
    w, _ = ex.bbse(y, yhat_src, _sample_classifier(y2, CONF, rng), 3)
    assert np.allclose(w, 1.0, atol=0.06)


# ---------------------------------------------------------------------------
# Exercise 10: promotion_gate
# ---------------------------------------------------------------------------
def _paired(n, wins, losses, base_correct, seed=0):
    """champ/chal 0-1 vectors: chal wins `wins`, loses `losses`, ties elsewhere; champ has base_correct right."""
    champ = np.zeros(n)
    champ[:base_correct] = 1
    chal = champ.copy()
    wrong = np.flatnonzero(champ == 0)
    right = np.flatnonzero(champ == 1)
    chal[wrong[:wins]] = 1
    chal[right[:losses]] = 0
    perm = _rng(seed).permutation(n)
    return champ[perm], chal[perm]


def test_promotion_gate_numbers_match_the_paired_formulas():
    champ, chal = _paired(1000, wins=40, losses=25, base_correct=800)
    out = ex.promotion_gate(champ, chal)
    d = chal - champ
    se = d.std(ddof=1) / np.sqrt(1000)
    assert np.isclose(out["diff"], 0.015) and np.isclose(out["se"], se)
    assert np.isclose(out["lcb"], 0.015 - NormalDist().inv_cdf(0.95) * se)
    assert out["promote"] is True and out["failing_slices"] == []


def test_promotion_gate_is_one_sided():
    champ, chal = _paired(1000, wins=15, losses=15, base_correct=800)   # diff 0, se 0.00548
    out = ex.promotion_gate(champ, chal, margin=0.01)
    assert out["lcb"] > -0.01 and out["promote"], \
        "z = 1.645 (one-sided) gives lcb = -0.0090; the two-sided 1.96 would give -0.0107 and wrongly block"


def test_promotion_gate_uses_the_paired_standard_error():
    champ, chal = _paired(1000, wins=12, losses=12, base_correct=800)
    out = ex.promotion_gate(champ, chal, margin=0.01)
    unpaired = np.sqrt(2 * 0.8 * 0.2 / 1000)
    assert out["se"] < unpaired / 3 and out["promote"], \
        "the models agree on 976 of 1000 examples: an unpaired se (0.018) would block this release"


def test_promotion_gate_blocks_a_real_regression_and_respects_margin():
    champ, chal = _paired(1000, wins=10, losses=40, base_correct=800)   # 3 points worse
    assert ex.promotion_gate(champ, chal)["promote"] is False
    champ, chal = _paired(2000, wins=40, losses=50, base_correct=1600)  # diff -0.005
    assert ex.promotion_gate(champ, chal, margin=0.02)["promote"] is True
    assert ex.promotion_gate(champ, chal, margin=0.001)["promote"] is False


def test_promotion_gate_slices():
    rng = _rng(21)
    n = 600
    champ = (rng.uniform(size=n) < 0.8).astype(float)
    chal = champ.copy()
    slices = np.array(["web"] * 400 + ["ios"] * 160 + ["tiny"] * 40)
    flip_up = np.flatnonzero((champ == 0) & (slices == "web"))[:40]
    chal[flip_up] = 1                                   # +10 points on web
    flip_down = np.flatnonzero((champ == 1) & (slices == "ios"))[:16]
    chal[flip_down] = 0                                 # -10 points on ios
    tiny_down = np.flatnonzero((champ == 1) & (slices == "tiny"))[:10]
    chal[tiny_down] = 0                                 # -25 points, but only 40 rows
    out = ex.promotion_gate(champ, chal, slices=slices, min_slice_size=50)
    assert out["failing_slices"] == ["ios"], "tiny has < min_slice_size rows and is ignored"
    assert out["promote"] is False, "an overall win does not excuse a 10-point regression on ios"
    assert ex.promotion_gate(champ, chal, slices=slices, min_slice_size=30)["failing_slices"] == ["ios", "tiny"]


def test_promotion_gate_slice_boundaries():
    champ = np.ones(400)
    chal = champ.copy()
    slices = np.array(["a"] * 330 + ["b"] * 30 + ["c"] * 40)
    chal[330:333] = 0                                   # b: exactly 30 rows, mean d = -0.10
    chal[360:362] = 0                                   # c: mean d = -2/40 = -0.05 exactly
    out = ex.promotion_gate(champ, chal, slices=slices, min_slice_size=30, slice_margin=0.05)
    assert out["failing_slices"] == ["b"], \
        "a slice of exactly min_slice_size rows is checked (>=); mean d equal to -slice_margin passes (strict <)"


# ---------------------------------------------------------------------------
# Debug drill D1: debug_serving_skew.py
# ---------------------------------------------------------------------------
def _fit_skew():
    X, y = dbg_skew.make_data()
    return dbg_skew.ChurnModel().fit(X[:3000], y[:3000]), X[3000:], y[3000:]


def test_debug_serving_skew_score_does_not_depend_on_the_batch():
    model, X_te, _ = _fit_skew()
    full = model.score(X_te[:64])
    one_by_one = np.concatenate([model.score(X_te[i:i + 1]) for i in range(64)])
    assert np.all(np.isfinite(one_by_one)), "a single-row request must get a real score"
    assert np.allclose(full, one_by_one, atol=1e-12), "a row's score must not depend on its batch-mates"


def test_debug_serving_skew_segment_batches_keep_their_signal():
    model, X_te, _ = _fit_skew()
    hi = X_te[X_te[:, 1] > np.quantile(X_te[:, 1], 0.8)]
    lo = X_te[X_te[:, 1] < np.quantile(X_te[:, 1], 0.2)]
    assert model.score(hi).mean() - model.score(lo).mean() > 0.2, \
        "high spenders churn more; re-centering each batch on itself erases that"


def test_debug_serving_skew_uses_training_statistics():
    model, X_te, _ = _fit_skew()
    X, _ = dbg_skew.make_data()
    Z = (X_te[:5] - X[:3000].mean(0)) / X[:3000].std(0)
    assert np.allclose(model.score(X_te[:5]), dbg_skew.sigmoid(Z @ model.w + model.b), atol=1e-12)


# ---------------------------------------------------------------------------
# Debug drill D2: debug_repro_features.py
# ---------------------------------------------------------------------------
_PROBE = r"""
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("d2", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
t = m.make_table()
art = m.train(t)
print(json.dumps({"cols": m.feature_columns(t), "fp": art["fingerprint"],
                  "pred": [float(v) for v in m.predict(art, t)[:5]]}))
"""


def _run_in_fresh_process(hash_seed: int) -> dict:
    import json
    path = str(source_path(__file__, "debug_repro_features"))
    env = {**os.environ, "PYTHONHASHSEED": str(hash_seed), "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, "-c", _PROBE, path], env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_debug_repro_same_fingerprint_in_every_process():
    runs = [_run_in_fresh_process(s) for s in range(5)]
    assert len({tuple(r["cols"]) for r in runs}) == 1, "the feature order changed between processes"
    assert len({r["fp"] for r in runs}) == 1, "same commit, data and seed must give the same model fingerprint"


def test_debug_repro_scoring_process_agrees_with_training_process():
    table = dbg_repro.make_table()
    artifact = dbg_repro.train(table)
    in_process = dbg_repro.predict(artifact, table)[:5]
    for s in (11, 12, 13):
        other = _run_in_fresh_process(s)
        assert other["fp"] == artifact["fingerprint"], "a scoring job in another process must see the same model"
        assert np.allclose(other["pred"], in_process, atol=1e-8)
