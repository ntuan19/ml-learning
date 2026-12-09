"""Tests for Week 22: run `pytest weeks/w22 -q`, or one exercise with `-k <name>`.

References used: scikit-learn's cohen_kappa_score, SciPy's sem, ttest_1samp and
minimize, exact rational arithmetic (fractions, math.comb), brute-force
enumeration, Monte Carlo coverage checks, and small cases you can check by hand.
Every test fails against the blank stubs and the buggy debug files; see
`python check.py --verify weeks/w22`.
"""
import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import optimize, special, stats
from sklearn.metrics import cohen_kappa_score

from mlgrade import load

ex = load(__file__)
dbg_judge = load(__file__, "debug_judge_harness")
dbg_boot = load(__file__, "debug_paired_bootstrap")


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Exercise 1: normalize_answer, em_f1
# ---------------------------------------------------------------------------
def test_normalize_answer_squad_rules():
    assert ex.normalize_answer("The  Eiffel Tower!") == "eiffel tower"
    assert ex.normalize_answer("Theory of an apple.") == "theory of apple", "remove whole-word articles only"
    assert ex.normalize_answer("Rock 'n' roll") == "rock n roll"
    assert ex.normalize_answer("  A\tB.C.  ") == "bc", "lower-case, drop punctuation, then articles, then squeeze spaces"
    assert ex.normalize_answer("9 a.m.") == "9 am", "punctuation goes BEFORE articles, so 'a.m.' becomes 'am', not 'm'"


def test_em_f1_hand_cases():
    em, f1 = ex.em_f1("The cat sat.", ["cat sat"])
    assert (em, f1) == (1.0, 1.0)
    em, f1 = ex.em_f1("cat", ["the cat sat"])
    assert em == 0.0 and math.isclose(f1, 2 / 3), "precision 1, recall 1/2 -> F1 = 2/3"


def test_em_f1_counts_tokens_as_a_multiset():
    _, f1 = ex.em_f1("x x y", ["x y"])
    assert math.isclose(f1, 0.8), f"got {f1}: overlap is 2 of 3 predicted tokens (Counter &), not a set overlap"
    _, f1 = ex.em_f1("x x", ["x x y"])
    assert math.isclose(f1, 0.8), "both x's match: precision 1, recall 2/3 (a set overlap would count one)"


def test_em_f1_maximizes_over_gold_answers():
    assert ex.em_f1("eiffel tower", ["tower of london", "the Eiffel Tower"]) == (1.0, 1.0), \
        "take the max over ALL gold answers, not the first"
    em, f1 = ex.em_f1("blue sky", ["blue", "light blue sky"])
    assert em == 0.0 and math.isclose(f1, 0.8), "F1 is 2/3 against 'blue' and 0.8 against 'light blue sky'"
    assert ex.em_f1("eiffel tower", ["tower eiffel", "Eiffel Tower"]) == (1.0, 1.0), \
        "EM takes its own max: both golds have F1 = 1, but only the second is an exact match"


def test_em_f1_empty_answers():
    assert ex.em_f1("The", [""]) == (1.0, 1.0), "both normalize to empty: SQuAD 2.0 counts that as a match"
    assert ex.em_f1("", ["cat"]) == (0.0, 0.0)
    with pytest.raises(ValueError):
        ex.em_f1("cat", [])


# ---------------------------------------------------------------------------
# Exercise 2: mc_predict
# ---------------------------------------------------------------------------
def test_mc_predict_length_normalization_flips_the_answer():
    out = ex.mc_predict(np.array([-3.0, -6.0]), ["yes", "absolutely not"])
    assert out["acc"] == 0, "raw log-likelihood favors the short choice"
    assert out["acc_norm"] == 1, "-3/3 < -6/14: per character the long choice wins"
    assert "acc_mutual_info" not in out
    assert all(type(v) is int for v in out.values()), "return plain Python ints"


def test_mc_predict_bytes_differ_from_characters():
    choices = ["東京", "Tokyo"]   # 2 characters / 6 UTF-8 bytes, and 5 / 5
    out = ex.mc_predict(np.array([-2.4, -3.0]), choices)
    assert out["acc"] == 0
    assert out["acc_norm"] == 1, "per character: -1.2 vs -0.6"
    assert out["acc_bytes"] == 0, "per byte: -0.4 vs -0.6; use len(c.encode('utf-8'))"


def test_mc_predict_normalizes_without_the_delimiter():
    out = ex.mc_predict(np.array([-1.2, -3.0]), ["a", "bcd"])
    assert out["acc"] == 0
    assert out["acc_norm"] == 1, "-1.2/1 < -3.0/3; dividing by len(' ' + choice) gives -0.6 > -0.75 and flips it"
    assert out["acc_bytes"] == 1, "bytes of the choice itself, without the target delimiter"


def test_mc_predict_mutual_info_ties_and_validation():
    out = ex.mc_predict(np.array([-5.0, -4.0]), ["a", "b"], lls_uncond=np.array([-9.0, -4.5]))
    assert out["acc"] == 1 and out["acc_mutual_info"] == 0, "PMI = log p(y|x) - log p(y) = [4.0, 0.5]"
    tie = ex.mc_predict(np.array([-1.0, -1.0, -1.0]), ["x", "y", "z"])
    assert tie["acc"] == 0 and tie["acc_norm"] == 0, "ties go to the lowest index (np.argmax)"
    with pytest.raises(ValueError):
        ex.mc_predict(np.array([-1.0, -2.0]), ["only one"])


# ---------------------------------------------------------------------------
# Exercise 3: pass_at_k
# ---------------------------------------------------------------------------
def test_pass_at_k_matches_subset_enumeration():
    n = 7
    for c in range(n + 1):
        samples = [1] * c + [0] * (n - c)
        for k in range(1, n + 1):
            subsets = list(itertools.combinations(samples, k))
            brute = sum(any(s) for s in subsets) / len(subsets)
            got = float(ex.pass_at_k(n, c, k))
            assert math.isclose(got, brute, rel_tol=1e-12, abs_tol=1e-12), f"n={n}, c={c}, k={k}"


def test_pass_at_k_large_n_is_exact_without_overflow():
    n, c, k = 2000, 13, 500
    exact = 1 - Fraction(math.comb(n - c, k), math.comb(n, k))
    got = float(ex.pass_at_k(n, c, k))
    assert math.isfinite(got) and math.isclose(got, float(exact), rel_tol=1e-9), \
        "C(2000, 500) is about 1e487 and overflows a float: work in log space (gammaln) or with a running product"
    assert float(ex.pass_at_k(200, 0, 50)) == 0.0
    assert float(ex.pass_at_k(200, 151, 50)) == 1.0, "n - c < k: every k-subset contains a correct sample"


def test_pass_at_k_vectorized_shapes():
    out = ex.pass_at_k(np.array([10, 20, 30]), np.array([0, 5, 30]), 5)
    ref = [0.0, 1 - math.comb(15, 5) / math.comb(20, 5), 1.0]
    assert out.shape == (3,) and out.dtype == np.float64
    assert np.allclose(out, ref, rtol=1e-12)
    assert np.asarray(ex.pass_at_k(10, 3, 2)).shape == (), "scalar inputs give a 0-d array"
    grid = ex.pass_at_k(np.array([[10], [20]]), np.array([1, 2, 3]), 4)
    assert grid.shape == (2, 3), "n and c broadcast against each other"


def test_pass_at_k_is_not_the_biased_formula():
    got = float(ex.pass_at_k(10, 3, 5))
    assert math.isclose(got, 1 - 21 / 252, rel_tol=1e-12), \
        f"got {got:.4f}; 1 - (1 - c/n)^k = 0.832 samples WITH replacement and is biased"


def test_pass_at_k_validates_arguments():
    for args in [(5, 2, 6), (5, 2, 0), (5, 6, 2), (5, -1, 2)]:
        with pytest.raises(ValueError):
            ex.pass_at_k(*args)


# ---------------------------------------------------------------------------
# Exercise 4: clustered_se
# ---------------------------------------------------------------------------
def test_clustered_se_without_clusters_is_the_clt_formula():
    s = _rng(1).random(37)
    mean, se = ex.clustered_se(s)
    assert math.isclose(mean, s.mean()) and math.isclose(se, stats.sem(s), rel_tol=1e-12), \
        "eq. 1 uses the sample variance with n - 1"
    b = (_rng(2).random(400) < 0.3).astype(float)
    _, se_b = ex.clustered_se(b)
    assert math.isclose(se_b, math.sqrt(b.mean() * (1 - b.mean()) / 399), rel_tol=1e-12)


def test_clustered_se_singleton_clusters_change_nothing():
    s = _rng(3).random(25)
    assert math.isclose(ex.clustered_se(s, np.arange(25))[1], ex.clustered_se(s)[1], rel_tol=1e-12)


def test_clustered_se_matches_the_triple_sum():
    rng = _rng(4)
    s = rng.random(30)
    clusters = np.array(list("abcde"))[rng.integers(0, 5, size=30)]
    m, n = s.mean(), s.size
    cross = sum((s[i] - m) * (s[j] - m) for i in range(n) for j in range(n)
                if i != j and clusters[i] == clusters[j])
    ref = math.sqrt(np.var(s, ddof=1) / n + cross / n**2)
    assert math.isclose(ex.clustered_se(s, clusters)[1], ref, rel_tol=1e-12), "eq. 4 term by term"


def test_clustered_se_correlated_clusters_inflate_the_error():
    rng = _rng(5)
    s = np.repeat(rng.random(50), 10)            # 50 passages x 10 questions with identical scores
    clusters = np.repeat(np.arange(50), 10)
    _, naive = ex.clustered_se(s)
    _, clustered = ex.clustered_se(s, clusters)
    assert clustered > 2.8 * naive, f"ratio {clustered / naive:.2f}: perfectly correlated clusters of 10 act like ~50 questions"
    with pytest.raises(ValueError):
        ex.clustered_se(np.array([1.0]))


def test_clustered_se_gives_honest_coverage():
    rng = _rng(6)
    covered_c = covered_n = 0
    sims, C, m = 300, 40, 8
    for _ in range(sims):
        difficulty = rng.random(C)                                   # each passage has its own difficulty
        s = (rng.random((C, m)) < difficulty[:, None]).astype(float).ravel()
        clusters = np.repeat(np.arange(C), m)
        mean, se_c = ex.clustered_se(s, clusters)
        _, se_n = ex.clustered_se(s)
        covered_c += abs(mean - 0.5) <= 1.96 * se_c
        covered_n += abs(mean - 0.5) <= 1.96 * se_n
    assert covered_c / sims >= 0.88, f"clustered 95% CI covered the truth only {covered_c / sims:.0%} of the time"
    assert covered_n / sims < 0.80, "sanity: the naive interval should under-cover on clustered data"


# ---------------------------------------------------------------------------
# Exercise 5: paired_diff
# ---------------------------------------------------------------------------
def _correlated_scores(n=300, seed=7):
    rng = _rng(seed)
    x = rng.random(n)                                               # shared question difficulty
    a = (rng.random(n) < x).astype(float)
    b = (rng.random(n) < np.clip(x + 0.05, 0, 1)).astype(float)
    return a, b


def test_paired_diff_formulas():
    a, b = _correlated_scores()
    out = ex.paired_diff(a, b)
    d, n = b - a, a.size
    z, zb = stats.norm.ppf(0.975), stats.norm.ppf(0.8)
    se_p = d.std(ddof=1) / math.sqrt(n)
    assert math.isclose(out["diff"], d.mean())
    assert math.isclose(out["se_paired"], se_p, rel_tol=1e-12), "eq. 7"
    assert math.isclose(out["se_unpaired"], math.hypot(stats.sem(a), stats.sem(b)), rel_tol=1e-12)
    assert math.isclose(out["corr"], np.corrcoef(a, b)[0, 1], rel_tol=1e-10)
    assert math.isclose(out["ci_low"], d.mean() - z * se_p, rel_tol=1e-12)
    assert math.isclose(out["ci_high"], d.mean() + z * se_p, rel_tol=1e-12)
    assert math.isclose(out["z"], d.mean() / se_p, rel_tol=1e-12)
    assert math.isclose(out["mde"], (z + zb) * se_p, rel_tol=1e-12), "eq. 10: (z_{alpha/2} + z_beta) * SE"


def test_paired_diff_se_uses_the_correlation():
    a, b = _correlated_scores()
    out = ex.paired_diff(a, b)
    se_a, se_b = stats.sem(a), stats.sem(b)
    relation = math.sqrt(se_a**2 + se_b**2 - 2 * se_a * se_b * out["corr"])
    assert math.isclose(out["se_paired"], relation, rel_tol=1e-10), "SE_paired^2 = SE_A^2 + SE_B^2 - 2 SE_A SE_B Corr"
    assert out["se_paired"] < 0.85 * out["se_unpaired"], "positively correlated models: pairing must shrink the SE"


def test_paired_diff_clustered_is_eq8():
    a, b = _correlated_scores(seed=8)
    clusters = np.repeat(np.arange(60), 5)
    out = ex.paired_diff(a, b, clusters=clusters)
    d = (b - a) - (b - a).mean()
    ref = math.sqrt(sum(d[clusters == c].sum() ** 2 for c in range(60))) / a.size
    assert math.isclose(out["se_paired"], ref, rel_tol=1e-12), "eq. 8: (1/n) sqrt(sum_c (sum_i d_ic)^2)"
    single = ex.paired_diff(a, b, clusters=np.arange(a.size))["se_paired"]
    assert math.isclose(single, math.sqrt((d @ d)) / a.size, rel_tol=1e-12), "eq. 8 divides by n, not n - 1"


def test_paired_diff_mde_reproduces_millers_example():
    n = 969                                   # Miller (2024), section 5: omega^2 = 1/9, delta = 0.03
    d = _rng(9).normal(size=n)
    d = (d - d.mean()) / d.std(ddof=1) / 3.0  # sample variance exactly 1/9
    out = ex.paired_diff(np.zeros(n), d)
    assert abs(out["mde"] - 0.03) < 1e-4, f"mde = {out['mde']:.5f}; 969 questions detect 3 points at 80% power"
    with pytest.raises(ValueError):
        ex.paired_diff(np.zeros(3), np.zeros(4))


# ---------------------------------------------------------------------------
# Exercise 6: cohens_kappa
# ---------------------------------------------------------------------------
def test_cohens_kappa_hand_example():
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert math.isclose(ex.cohens_kappa(a, b), 0.4), "p_o = 0.7, p_e = 0.5*0.6 + 0.5*0.4 = 0.5, kappa = 0.4"


@pytest.mark.parametrize("weights", [None, "linear", "quadratic"])
def test_cohens_kappa_matches_sklearn(weights):
    rng = _rng(10)
    a = rng.integers(0, 4, size=300)
    b = np.where(rng.random(300) < 0.6, a, rng.integers(0, 4, size=300))
    got = ex.cohens_kappa(a.tolist(), b.tolist(), weights=weights)
    assert math.isclose(got, cohen_kappa_score(a, b, weights=weights), rel_tol=1e-12)


def test_cohens_kappa_label_order_and_dropped_items():
    rng = _rng(11)
    a = rng.choice(["lo", "mid", "hi", "junk"], size=200).tolist()
    b = rng.choice(["lo", "mid", "hi"], size=200).tolist()
    labels = ["lo", "mid", "hi", "unused"]
    for w in (None, "quadratic"):
        got = ex.cohens_kappa(a, b, labels=labels, weights=w)
        assert math.isclose(got, cohen_kappa_score(a, b, labels=labels, weights=w), rel_tol=1e-12), \
            "weighted kappa follows the given label order; items outside `labels` are dropped"


def test_cohens_kappa_extremes_and_undefined():
    assert math.isclose(ex.cohens_kappa([0, 1, 2, 1], [0, 1, 2, 1]), 1.0)
    assert ex.cohens_kappa([0, 1, 0, 1], [1, 0, 1, 0]) < 0, "systematic disagreement is below chance"
    assert math.isnan(ex.cohens_kappa(["x", "x", "x"], ["x", "x", "x"])), "p_e = 1: kappa is undefined (nan)"
    with pytest.raises(ValueError):
        ex.cohens_kappa([0, 1], [0])
    with pytest.raises(ValueError):
        ex.cohens_kappa([0, 1], [0, 1], weights="cubic")


# ---------------------------------------------------------------------------
# Exercise 7: swap_aggregate
# ---------------------------------------------------------------------------
def test_swap_aggregate_truth_table():
    v_ab = ["A", "B", "C", "A", "B", "A", "C", "B", "C", "A"]
    v_ba = ["B", "A", "C", "A", "B", "C", "A", "C", "B", "oops"]
    out = ex.swap_aggregate(v_ab, v_ba)
    assert list(out["winner"]) == ["model_a", "model_b", "tie", "tie", "tie", "tie", "tie", "tie", "tie", "error"], \
        "a model wins only if preferred in BOTH orders; in the second call 'B' means model_a"
    assert math.isclose(out["consistency"], 0.3), "(A,B), (B,A), (C,C)"
    assert math.isclose(out["biased_first"], 0.3), "(A,A), (A,C), (C,A)"
    assert math.isclose(out["biased_second"], 0.3), "(B,B), (B,C), (C,B)"
    assert math.isclose(out["error"], 0.1)


def test_swap_aggregate_always_first_judge_is_never_consistent():
    out = ex.swap_aggregate(["A"] * 20, ["A"] * 20)
    assert out["consistency"] == 0.0 and out["biased_first"] == 1.0, \
        "a judge that always picks the first answer contradicts itself on every swap"
    assert set(out["winner"]) == {"tie"}


def test_swap_aggregate_reproduces_a_table2_row():
    # 80 items laid out like GPT-4's default-prompt row of Table 2: 65% / 30% / 5% / 0%
    v_ab = ["A"] * 26 + ["B"] * 26 + ["A"] * 24 + ["B"] * 4
    v_ba = ["B"] * 26 + ["A"] * 26 + ["A"] * 24 + ["B"] * 4
    out = ex.swap_aggregate(v_ab, v_ba)
    got = (out["consistency"], out["biased_first"], out["biased_second"], out["error"])
    assert np.allclose(got, (0.65, 0.30, 0.05, 0.0))
    assert math.isclose(sum(got), 1.0)
    assert (out["winner"] == "model_a").sum() == 26 and (out["winner"] == "model_b").sum() == 26


# ---------------------------------------------------------------------------
# Exercise 8: corrected_pass_rate
# ---------------------------------------------------------------------------
def _judge_sample(rng, truth, tpr, tnr):
    return np.where(truth == 1, rng.random(truth.size) < tpr, rng.random(truth.size) > tnr).astype(int)


def test_corrected_pass_rate_point_estimate_by_hand():
    y = np.array([1] * 10 + [0] * 10)
    p = np.array([1] * 8 + [0] * 2 + [0] * 9 + [1] * 1)          # TPR 0.8, TNR 0.9
    u = np.array([1] * 62 + [0] * 38)                             # p_obs 0.62
    theta, lo, hi = ex.corrected_pass_rate(y, p, u, n_boot=500)
    assert math.isclose(theta, (0.62 + 0.9 - 1) / (0.8 + 0.9 - 1), rel_tol=1e-12), "theta = 0.52 / 0.7"
    assert 0.0 <= lo <= theta <= hi <= 1.0


def test_corrected_pass_rate_clips_and_validates():
    y = np.array([1] * 10 + [0] * 10)
    p = np.array([1] * 8 + [0] * 2 + [0] * 9 + [1] * 1)
    assert ex.corrected_pass_rate(y, p, np.ones(50, int), n_boot=200)[0] == 1.0, "clip to [0, 1]"
    assert ex.corrected_pass_rate(y, p, np.zeros(50, int), n_boot=200)[0] == 0.0
    with pytest.raises(ValueError):
        ex.corrected_pass_rate(y, 1 - p, np.ones(50, int))         # TPR + TNR = 0.3 <= 1
    with pytest.raises(ValueError):
        ex.corrected_pass_rate(np.ones(20, int), p, np.ones(50, int))


def test_corrected_pass_rate_removes_the_judge_bias():
    rng = _rng(12)
    theta_true, tpr, tnr = 0.7, 0.85, 0.75
    est, raw = [], []
    for s in range(200):
        y = (rng.random(300) < 0.5).astype(int)
        p = _judge_sample(rng, y, tpr, tnr)
        u = _judge_sample(rng, (rng.random(2000) < theta_true).astype(int), tpr, tnr)
        est.append(ex.corrected_pass_rate(y, p, u, n_boot=20, seed=s)[0])
        raw.append(u.mean())
    assert abs(np.mean(raw) - 0.67) < 0.01, "sanity: the raw rate is biased (0.85*0.7 + 0.25*0.3 = 0.67)"
    assert abs(np.mean(est) - theta_true) < 0.01, f"mean estimate {np.mean(est):.3f}; Rogan-Gladen is unbiased here"


def test_corrected_pass_rate_ci_includes_unlabeled_noise():
    rng = _rng(13)
    theta_true, tpr, tnr = 0.7, 0.9, 0.85
    covered, sims = 0, 150
    for s in range(sims):
        y = (rng.random(1000) < 0.5).astype(int)                   # many labels ...
        p = _judge_sample(rng, y, tpr, tnr)
        u = _judge_sample(rng, (rng.random(100) < theta_true).astype(int), tpr, tnr)   # ... few new traces
        _, lo, hi = ex.corrected_pass_rate(y, p, u, n_boot=300, seed=s)
        covered += lo <= theta_true <= hi
    assert covered / sims >= 0.85, (
        f"95% CI covered only {covered / sims:.0%}: resample the unlabeled verdicts too, "
        "not just the labeled set (labeled-only resampling covers about 30% here)"
    )


@pytest.mark.parametrize("n_labeled, m_unlabeled, seed", [(200, 5000, 31), (2000, 100, 32)])
def test_corrected_pass_rate_ci_width_matches_the_delta_method(n_labeled, m_unlabeled, seed):
    rng = _rng(seed)
    y = (rng.random(n_labeled) < 0.5).astype(int)
    p = _judge_sample(rng, y, 0.85, 0.8)
    u = _judge_sample(rng, (rng.random(m_unlabeled) < 0.6).astype(int), 0.85, 0.8)
    tpr, tnr, p_obs = p[y == 1].mean(), 1 - p[y == 0].mean(), u.mean()
    J = tpr + tnr - 1
    theta = (p_obs + tnr - 1) / J
    var = (p_obs * (1 - p_obs) / (m_unlabeled * J**2)                          # unlabeled verdicts
           + (theta / J) ** 2 * tpr * (1 - tpr) / (y == 1).sum()               # labeled positives
           + ((1 - theta) / J) ** 2 * tnr * (1 - tnr) / (y == 0).sum())        # labeled negatives
    _, lo, hi = ex.corrected_pass_rate(y, p, u)
    ratio = (hi - lo) / 2 / (1.96 * math.sqrt(var))
    assert 0.85 < ratio < 1.18, (
        f"half-width is {ratio:.2f} x the delta-method value: resample BOTH sets, and keep each label "
        "with its own prediction (few labels: the labeled set dominates; few new traces: the unlabeled set does)"
    )


def test_corrected_pass_rate_skips_degenerate_draws():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0])                         # 2 labeled passes: ~10% of draws have none
    p = np.array([1, 1, 0, 0, 0, 0, 0, 1])
    u = (_rng(24).random(200) < 0.5).astype(int)
    _, lo, hi = ex.corrected_pass_rate(y, p, u, n_boot=1000)
    assert np.isfinite(lo) and np.isfinite(hi) and 0.0 <= lo <= hi <= 1.0, \
        f"got [{lo}, {hi}]: drop bootstrap draws with no positives, no negatives or TPR + TNR <= 1"


def test_corrected_pass_rate_is_seeded():
    rng = _rng(14)
    y = (rng.random(80) < 0.5).astype(int)
    p = _judge_sample(rng, y, 0.9, 0.8)
    u = _judge_sample(rng, (rng.random(150) < 0.6).astype(int), 0.9, 0.8)
    assert ex.corrected_pass_rate(y, p, u, seed=3) == ex.corrected_pass_rate(y, p, u, seed=3)
    _, lo, hi = ex.corrected_pass_rate(y, p, u, alpha=0.5)
    _, lo2, hi2 = ex.corrected_pass_rate(y, p, u, alpha=0.05)
    assert lo2 < lo < hi < hi2, "a 95% interval must contain the 50% interval"


# ---------------------------------------------------------------------------
# Exercise 9: bradley_terry
# ---------------------------------------------------------------------------
def _battles(n_models=5, N=3000, seed=15, true=None, tie_rate=0.1):
    rng = _rng(seed)
    if true is None:
        true = np.array([1200.0, 1100.0, 1000.0, 950.0, 750.0])[:n_models]
    a = rng.integers(0, n_models, size=N)
    b = (a + rng.integers(1, n_models, size=N)) % n_models
    p = 1 / (1 + 10 ** ((true[b] - true[a]) / 400))
    u = rng.random(N)
    y = np.where(u < tie_rate, 0.5, (rng.random(N) < p).astype(float))   # random ties (they pull ratings together)
    return a, b, y, true


def test_bradley_terry_two_models_by_hand():
    r = ex.bradley_terry(np.zeros(4, int), np.ones(4, int), np.array([1.0, 1.0, 1.0, 0.0]), 2)
    assert math.isclose(r[0] - r[1], 400 * math.log10(3), rel_tol=1e-9), "3 wins in 4: P = 3/4 -> 400 log10(3) = 190.8"
    assert math.isclose(r.mean(), 1000.0, abs_tol=1e-9)
    r = ex.bradley_terry(np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0]), np.array([1.0, 0.5, 0.5, 1.0]), 2)
    assert abs(r[0] - r[1]) < 1e-6, "ties count as half a win for each side"


def test_bradley_terry_score_equations_hold_at_the_optimum():
    a, b, y, _ = _battles()
    r = ex.bradley_terry(a, b, y, 5)
    p = 1 / (1 + 10 ** ((r[b] - r[a]) / 400))
    for m in range(5):
        observed = y[a == m].sum() + (1 - y[b == m]).sum()
        expected = p[a == m].sum() + (1 - p[b == m]).sum()
        assert math.isclose(observed, expected, rel_tol=1e-8), f"model {m}: expected wins must equal observed wins"


def test_bradley_terry_matches_a_generic_optimizer():
    a, b, y, _ = _battles(N=800, seed=16)

    def nll(t):                                 # theta_0 fixed at 0 (gauge)
        th = np.r_[0.0, t]
        x = th[a] - th[b]
        return -np.sum(y * -np.logaddexp(0, -x) + (1 - y) * -np.logaddexp(0, x))

    res = optimize.minimize(nll, np.zeros(4), method="BFGS", options={"gtol": 1e-10})
    ref = np.r_[0.0, res.x] * 400 / math.log(10)
    r = ex.bradley_terry(a, b, y, 5)
    assert np.allclose(r - r.mean(), ref - ref.mean(), atol=1e-3), "MLE ratings (Elo points) differ from BFGS"


def test_bradley_terry_recovers_truth_and_ignores_order_and_sides():
    a, b, y, true = _battles(N=20000, seed=17, tie_rate=0.0)
    r = ex.bradley_terry(a, b, y, 5)
    assert np.max(np.abs((r - r.mean()) - (true - true.mean()))) < 20, "20,000 battles pin ratings to ~10 Elo points"
    perm = _rng(18).permutation(a.size)
    assert np.allclose(ex.bradley_terry(a[perm], b[perm], y[perm], 5), r, atol=1e-8), \
        "the MLE is order-free (online Elo updates are not)"
    assert np.allclose(ex.bradley_terry(b, a, 1 - y, 5), r, atol=1e-8), "swapping sides with y -> 1 - y changes nothing"


def test_bradley_terry_respects_scale_base_and_init():
    a, b, y, _ = _battles(N=1000, seed=19)
    r = ex.bradley_terry(a, b, y, 5)
    nat = ex.bradley_terry(a, b, y, 5, scale=1.0, base=math.e, init=0.0)
    assert math.isclose(nat.mean(), 0.0, abs_tol=1e-9)
    assert np.allclose((r - 1000) * math.log(10) / 400, nat, atol=1e-8), "ratings = init + scale / ln(base) * theta"


# ---------------------------------------------------------------------------
# Exercise 10: sharded_contamination_test
# ---------------------------------------------------------------------------
def _toy_models(n, seed):
    """Examples are ints 0..n-1 in canonical order. Both toy LMs give each example a
    base log-prob; the clean one adds random pair affinities unrelated to the canonical
    order, the contaminated one rewards each canonical successor (memorized order)."""
    rng = _rng(seed)
    base = rng.normal(-50, 5, size=n)
    affinity = rng.normal(0, 1, size=(n, n))

    def clean(seq):
        seq = np.asarray(seq)
        return float(base[seq].sum() + affinity[seq[:-1], seq[1:]].sum())

    def contaminated(seq):
        seq = np.asarray(seq)
        return clean(seq) + 0.5 * float(np.sum(seq[1:] == seq[:-1] + 1))

    return list(range(n)), clean, contaminated


def test_sharded_contamination_test_detects_a_memorized_order():
    examples, _, contaminated = _toy_models(400, seed=20)
    p, s = ex.sharded_contamination_test(examples, contaminated, n_shards=20, n_perms=10, seed=0)
    assert s.shape == (20,) and s.dtype == np.float64
    assert p < 1e-6, f"p = {p:.2e}: the memorized order earns about +9 log-prob per shard"


def test_sharded_contamination_test_is_calibrated_under_the_null():
    ps = []
    for seed in range(120):
        examples, clean, _ = _toy_models(120, seed=1000 + seed)
        ps.append(ex.sharded_contamination_test(examples, clean, n_shards=10, n_perms=5, seed=seed)[0])
    ps = np.array(ps)
    assert 0.38 < ps.mean() < 0.62, f"mean p = {ps.mean():.2f}: under H0 p is ~Uniform(0, 1)"
    assert (ps < 0.05).mean() < 0.12, "false-positive rate at alpha = 0.05 must stay near 5%"


def test_sharded_contamination_test_layout_and_within_shard_permutations():
    calls = []

    def spy(seq):
        calls.append(list(seq))
        return float(np.sum(np.asarray(seq) * np.arange(len(seq))))

    examples = list(range(23))
    ex.sharded_contamination_test(examples, spy, n_shards=4, n_perms=3, seed=0)
    assert len(calls) == 4 * (1 + 3), "one canonical call plus n_perms shuffled calls per shard"
    canonical = [c for c in calls if c == sorted(c)]
    assert [len(c) for c in canonical] == [6, 6, 6, 5], "23 = 6+6+6+5: the first n mod r shards get the extra example"
    starts = [c[0] for c in canonical]
    assert starts == [0, 6, 12, 18], "shards are contiguous slices in canonical order"
    for c in calls:
        assert sorted(c) in canonical, "every permutation must stay inside one shard"


def test_sharded_contamination_test_statistic_and_pvalue():
    groups = {}

    def spy(seq):
        val = float(np.sum(np.asarray(seq) * np.arange(len(seq)) ** 1.5))
        groups.setdefault(tuple(sorted(seq)), []).append((list(seq) == sorted(seq), val))
        return val

    p, s = ex.sharded_contamination_test(list(range(60)), spy, n_shards=6, n_perms=8, seed=1)
    ref_s = []
    for key in sorted(groups):
        vals = groups[key]
        canon = [v for is_c, v in vals if is_c][0]
        shuffled = [v for is_c, v in vals if not is_c]
        ref_s.append(canon - np.mean(shuffled))
    assert np.allclose(s, ref_s), "s_i = log p(canonical shard) - mean log p(shuffled shard)"
    ref_p = stats.ttest_1samp(s, 0.0, alternative="greater").pvalue
    assert math.isclose(p, ref_p, rel_tol=1e-10), "one-sided one-sample t-test on the s_i"


def test_sharded_contamination_test_validates_arguments():
    examples, clean, _ = _toy_models(10, seed=21)
    for kw in [dict(n_shards=1, n_perms=5), dict(n_shards=6, n_perms=5), dict(n_shards=2, n_perms=0)]:
        with pytest.raises(ValueError):
            ex.sharded_contamination_test(examples, clean, **kw)


# ---------------------------------------------------------------------------
# Debug drill D1: debug_judge_harness.py
# ---------------------------------------------------------------------------
def test_run_judge_returns_verdicts_in_item_order():
    import time
    rng = _rng(22)
    items = [{"id": i, "latency": float(rng.random()) * 0.01} for i in range(40)]

    def judge(item):
        time.sleep(item["latency"])
        return item["id"]

    got = dbg_judge.run_judge(items, judge, workers=8)
    assert got == list(range(40)), "verdicts[i] must belong to items[i], whatever order the calls finish in"


def test_agreement_report_on_the_demo():
    items, labels, judge = dbg_judge.make_demo()
    out = dbg_judge.agreement_report(items, labels, judge)
    truth = [it["truth"] ^ int(it["flip"]) for it in items]
    assert math.isclose(out["kappa"], dbg_judge.binary_kappa(labels, truth)), "kappa of the aligned verdicts"
    assert out["kappa"] > 0.6


# ---------------------------------------------------------------------------
# Debug drill D2: debug_paired_bootstrap.py
# ---------------------------------------------------------------------------
def test_bootstrap_ci_matches_the_paired_standard_error():
    a, b = dbg_boot.make_demo()
    diff, lo, hi = dbg_boot.bootstrap_diff_ci(a, b)
    se = np.std(b - a, ddof=1) / math.sqrt(a.size)
    half = (hi - lo) / 2
    assert abs(half / (1.96 * se) - 1) < 0.15, f"half-width {half:.4f} vs 1.96 * paired SE {1.96 * se:.4f}"
    assert lo > 0, "B wins 35 of 50 disagreements: the improvement is significant"


def test_bootstrap_ci_of_identical_models_is_zero_width():
    a = (_rng(23).random(200) < 0.5).astype(float)
    diff, lo, hi = dbg_boot.bootstrap_diff_ci(a, a.copy())
    assert diff == 0.0 and lo == 0.0 and hi == 0.0, "the same model against itself differs on no question"
