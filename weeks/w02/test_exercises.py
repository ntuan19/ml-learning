"""Tests for Week 2: run `pytest weeks/w02 -q`, or one exercise with `-k <name>`.

References used: SciPy (scipy.special.logsumexp, scipy.stats.ttest_ind,
false_discovery_control, multivariate_normal, bootstrap), scikit-learn
(LinearDiscriminantAnalysis, MultinomialNB, LogisticRegression), PyTorch autograd in
float64, simulations with fixed seeds, and small cases you can check by hand. Every test
fails against the blank stubs and the buggy debug files; see
`python check.py --verify weeks/w02`.
"""
import warnings

import numpy as np
import pytest
import torch
from scipy import stats
from scipy.special import expit, logsumexp
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB as SkMultinomialNB

from mlgrade import load

ex = load(__file__)
dbg_ab = load(__file__, "debug_ab_peeking")
dbg_se = load(__file__, "debug_logreg_stderr")


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _correlated_logistic(n=400, rho=0.9, w=(-0.5, 0.8, -0.4, 0.6), seed=0):
    """Design [1, x1, x2, x3] with corr(x1, x2) = rho, and Bernoulli labels from w."""
    rng = _rng(seed)
    x1 = rng.standard_normal(n)
    x2 = rho * x1 + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    X = np.column_stack([np.ones(n), x1, x2, rng.standard_normal(n)])
    y = (rng.random(n) < expit(X @ np.asarray(w))).astype(float)
    return X, y


def _torch_hessian_se(X, y, w, lam=0.0):
    """sqrt(diag(H^{-1})) with H the autograd Hessian of the summed logistic NLL (+ lam/2 ||w||^2) at w."""
    Xt, yt = torch.tensor(X), torch.tensor(y)
    f = lambda v: torch.nn.functional.binary_cross_entropy_with_logits(Xt @ v, yt, reduction="sum") + 0.5 * lam * v @ v
    H = torch.autograd.functional.hessian(f, torch.tensor(w)).numpy()
    return np.sqrt(np.diag(np.linalg.inv(H)))


# ---------------------------------------------------------------------------
# Exercise 1: log_sum_exp
# ---------------------------------------------------------------------------
def test_log_sum_exp_matches_scipy_on_every_axis():
    a = _rng(1).normal(size=(4, 5, 3)) * 3
    assert isinstance(ex.log_sum_exp(a), float), "axis=None must return a Python float"
    assert np.isclose(ex.log_sum_exp(a), logsumexp(a), rtol=1e-13)
    for axis in (0, 1, 2, -1):
        out = ex.log_sum_exp(a, axis=axis)
        assert out.shape == np.sum(a, axis=axis).shape
        assert np.allclose(out, logsumexp(a, axis=axis), rtol=1e-13, atol=0)
    kd = ex.log_sum_exp(a, axis=1, keepdims=True)
    assert kd.shape == (4, 1, 3), "keepdims=True keeps the reduced axis with size 1"
    assert np.allclose(kd, logsumexp(a, axis=1, keepdims=True), rtol=1e-13)


def test_log_sum_exp_is_stable_at_extreme_logits():
    big = ex.log_sum_exp(np.array([1000.0, 1000.0]))
    small = ex.log_sum_exp(np.array([-1000.0, -1000.0, -1000.0]))
    assert np.isfinite(big) and np.isclose(big, 1000.0 + np.log(2), rtol=1e-14), (
        "exp(1000) overflows: subtract the max before exponentiating"
    )
    assert np.isfinite(small) and np.isclose(small, -1000.0 + np.log(3), rtol=1e-14), (
        "exp(-1000) underflows to 0 and log(0) = -inf: subtract the max"
    )
    rows = np.array([[0.0, -800.0], [-745.0, -746.0]])
    assert np.allclose(ex.log_sum_exp(rows, axis=1), logsumexp(rows, axis=1), rtol=1e-14)


def test_log_sum_exp_handles_minus_infinity_without_nan():
    a = np.array([[-np.inf, -np.inf], [-np.inf, 0.0], [np.log(0.25), np.log(0.75)]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no RuntimeWarning allowed
        out = ex.log_sum_exp(a, axis=1)
    assert out[0] == -np.inf, "an all -inf row is log(0) = -inf, not nan"
    assert np.isclose(out[1], 0.0) and np.isclose(out[2], 0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# Exercise 2: welch_t_test
# ---------------------------------------------------------------------------
def test_welch_hand_example():
    t, df, p = ex.welch_t_test(np.array([1.0, 2, 3, 4]), np.array([2.0, 4, 6, 8, 10]))
    # s_a^2/n_a = (5/3)/4, s_b^2/n_b = 10/5: t = -3.5 / sqrt(29/12), df from Welch-Satterthwaite
    assert np.isclose(t, -3.5 / np.sqrt(29 / 12), rtol=1e-12)
    assert np.isclose(df, (29 / 12) ** 2 / ((5 / 12) ** 2 / 3 + 4 / 4), rtol=1e-12), (
        "df is the Welch-Satterthwaite value 5.52, not n_a + n_b - 2 = 7"
    )
    assert np.isclose(p, 0.06913359319239232, rtol=1e-9), "p = 2 * t.sf(|t|, df) with Student's t"
    assert all(isinstance(v, float) for v in (t, df, p))


def test_welch_matches_scipy_with_unequal_variances_and_sizes():
    rng = _rng(2)
    a, b = rng.normal(0.0, 1.0, size=12), rng.normal(0.8, 4.0, size=40)
    t, df, p = ex.welch_t_test(a, b)
    ref = stats.ttest_ind(a, b, equal_var=False)
    student = stats.ttest_ind(a, b, equal_var=True)
    assert np.isclose(t, ref.statistic, rtol=1e-12), "use ddof=1 variances and do not pool them"
    assert np.isclose(df, ref.df, rtol=1e-12)
    assert np.isclose(p, ref.pvalue, rtol=1e-10)
    assert not np.isclose(p, student.pvalue, rtol=1e-2), "that is Student's pooled test, not Welch's"


def test_welch_one_sided_alternatives():
    rng = _rng(3)
    a, b = rng.normal(0.5, 1.0, size=15), rng.normal(0.0, 2.0, size=9)
    _, _, pg = ex.welch_t_test(a, b, alternative="greater")
    _, _, pl = ex.welch_t_test(a, b, alternative="less")
    assert np.isclose(pg, stats.ttest_ind(a, b, equal_var=False, alternative="greater").pvalue, rtol=1e-10)
    assert np.isclose(pl, stats.ttest_ind(a, b, equal_var=False, alternative="less").pvalue, rtol=1e-10)
    assert np.isclose(pg + pl, 1.0), "the two one-sided p-values add up to 1"
    with pytest.raises(ValueError):
        ex.welch_t_test(a, b, alternative="bigger")


def test_welch_is_antisymmetric_in_the_two_samples():
    rng = _rng(31)
    a, b = rng.normal(0, 1, size=8), rng.normal(1, 3, size=20)
    t1, df1, p1 = ex.welch_t_test(a, b)
    t2, df2, p2 = ex.welch_t_test(b, a)
    assert np.isclose(t1, -t2) and np.isclose(df1, df2) and np.isclose(p1, p2), (
        "swapping the samples flips the sign of t and changes nothing else"
    )


# ---------------------------------------------------------------------------
# Exercise 3: benjamini_hochberg
# ---------------------------------------------------------------------------
def test_bh_hand_example_in_original_order():
    reject, adj = ex.benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.005]), q=0.05)
    assert np.allclose(adj, [0.02, 0.04, 0.04, 0.02]), (
        "adjusted p-values must come back in the input order, not sorted order"
    )
    assert reject.dtype == bool and reject.tolist() == [True, True, True, True]


def test_bh_is_step_up_not_step_down():
    # p_(2) = 0.03 > 2(0.05)/4 fails, but p_(4) = 0.04 <= 4(0.05)/4 passes, so BH rejects all four.
    reject, adj = ex.benjamini_hochberg(np.array([0.03, 0.001, 0.035, 0.04]), q=0.05)
    assert reject.all(), "BH finds the LARGEST k with p_(k) <= kq/m; it does not stop at the first failure"
    assert np.allclose(adj, [0.04, 0.004, 0.04, 0.04])


def test_bh_rejects_on_the_boundary():
    # Dyadic numbers, so p_(k) = kq/m holds exactly in float64: each p-value sits on its threshold.
    reject, adj = ex.benjamini_hochberg(np.array([0.1875, 0.0625, 0.25, 0.125]), q=0.25)
    assert np.allclose(adj, 0.25) and reject.all(), "BH rejects when p_(k) <= kq/m, i.e. adjusted <= q (not <)"
    reject, _ = ex.benjamini_hochberg(np.array([0.25, 0.0625, 0.1875, 0.5]), q=0.25)
    assert reject.tolist() == [False, True, False, False], "only p = 0.0625 = 1 * 0.25 / 4 meets its threshold"


def test_bh_adjusted_matches_scipy_and_is_monotone():
    rng = _rng(4)
    p = np.concatenate([rng.uniform(size=150), rng.beta(0.3, 8.0, size=50)])
    rng.shuffle(p)
    reject, adj = ex.benjamini_hochberg(p, q=0.1)
    assert np.allclose(adj, stats.false_discovery_control(p, method="bh"), rtol=1e-12, atol=0)
    assert np.all(adj >= p) and np.all(adj <= 1.0), "adjusted p-values lie in [p, 1]"
    order = np.argsort(p)
    assert np.all(np.diff(adj[order]) >= 0), "adjusted p-values must be monotone in p (take the running min)"
    assert np.array_equal(reject, adj <= 0.1)


def test_bh_controls_fdr_and_beats_bonferroni():
    rng = _rng(5)
    m, m1, q = 400, 80, 0.1
    fdp, power_bh, power_bonf = [], [], []
    for _ in range(40):
        z = rng.standard_normal(m)
        z[:m1] += 3.0                                   # the first m1 hypotheses are real effects
        p = stats.norm.sf(z)
        reject, _ = ex.benjamini_hochberg(p, q=q)
        fdp.append(reject[m1:].sum() / max(reject.sum(), 1))
        power_bh.append(reject[:m1].mean())
        power_bonf.append((p[:m1] <= q / m).mean())
    assert np.mean(fdp) <= q * (m - m1) / m + 0.03, f"mean false discovery proportion {np.mean(fdp):.3f} > q m0/m"
    assert np.mean(power_bh) > np.mean(power_bonf) + 0.2, "BH should find far more true effects than Bonferroni"


# ---------------------------------------------------------------------------
# Exercise 4: sample_size_per_arm
# ---------------------------------------------------------------------------
def test_sample_size_hand_values():
    assert ex.sample_size_per_arm(0.10, 0.12) == 3841, "10% -> 12% at alpha = 0.05, power = 0.8"
    assert ex.sample_size_per_arm(0.12, 0.10) == 3841, "the formula is symmetric in p0 and p1"
    assert ex.sample_size_per_arm(0.10, 0.11) == 14751
    assert ex.sample_size_per_arm(0.10, 0.12, alpha=0.01, power=0.9) == 7281
    assert isinstance(ex.sample_size_per_arm(0.5, 0.55), int)
    assert ex.sample_size_per_arm(0.5, 0.55) == 1565
    assert ex.sample_size_per_arm(0.05, 0.07) == 2213, "2212.2 users is not enough: round UP (ceil)"
    assert ex.sample_size_per_arm(0.02, 0.03) == 3826


def test_sample_size_rejects_invalid_rates():
    for p0, p1 in [(0.1, 0.1), (0.0, 0.1), (0.1, 1.0), (-0.2, 0.3)]:
        with pytest.raises(ValueError):
            ex.sample_size_per_arm(p0, p1)


def test_sample_size_delivers_the_power_in_simulation():
    rng = _rng(6)
    p0, p1 = 0.10, 0.12
    n = ex.sample_size_per_arm(p0, p1)

    def simulated_power(n_arm, n_exp=40_000):
        a, b = rng.binomial(n_arm, p0, n_exp), rng.binomial(n_arm, p1, n_exp)
        pool = (a + b) / (2 * n_arm)
        z = (b - a) / n_arm / np.sqrt(pool * (1 - pool) * 2 / n_arm)
        return np.mean(np.abs(z) > stats.norm.ppf(0.975))

    assert 0.79 <= simulated_power(n) <= 0.82, "n per arm should give 80% power for 10% -> 12%"
    assert simulated_power(int(0.75 * n)) < 0.72, "with 25% fewer users the power must drop well below 0.8"


# ---------------------------------------------------------------------------
# Exercise 5: mvn_logpdf
# ---------------------------------------------------------------------------
def test_mvn_logpdf_matches_scipy():
    rng = _rng(7)
    d = 6
    A = rng.normal(size=(d, d))
    cov = A @ A.T + 0.5 * np.eye(d)
    mean = rng.normal(size=d)
    X = rng.normal(size=(20, d)) * 2
    out = ex.mvn_logpdf(X, mean, cov)
    assert out.shape == (20,)
    assert np.allclose(out, stats.multivariate_normal(mean, cov).logpdf(X), rtol=1e-12, atol=1e-12)
    single = ex.mvn_logpdf(X[0], mean, cov)
    assert isinstance(single, float) and np.isclose(single, out[0], rtol=1e-14)


def test_mvn_logpdf_survives_determinant_underflow():
    rng = _rng(8)
    d = 400
    B = rng.normal(size=(d, 5))
    cov = 0.01 * np.eye(d) + 0.001 * B @ B.T
    with np.errstate(under="ignore"):
        assert np.linalg.det(cov) == 0.0, "setup: det(cov) underflows to 0 in float64"
    X = rng.normal(size=(5, d)) * 0.1
    out = ex.mvn_logpdf(X, np.zeros(d), cov)
    assert np.all(np.isfinite(out)), "use 2 sum(log diag L), never log(det(cov))"
    assert np.allclose(out, stats.multivariate_normal(np.zeros(d), cov).logpdf(X), rtol=1e-10)


def test_mvn_logpdf_rejects_non_pd_covariance():
    cov = np.array([[1.0, 2.0], [2.0, 1.0]])                 # eigenvalues 3 and -1
    with pytest.raises(np.linalg.LinAlgError):
        ex.mvn_logpdf(np.zeros((1, 2)), np.zeros(2), cov)


def test_mvn_gaussian_shell_in_high_dimensions():
    # Domingos: in high dimensions the mass of a Gaussian sits in a shell, far from the mean.
    rng = _rng(9)
    d = 1000
    X = rng.standard_normal((200, d))
    lp = ex.mvn_logpdf(X, np.zeros(d), np.eye(d))
    at_mean = ex.mvn_logpdf(np.zeros(d), np.zeros(d), np.eye(d))
    assert np.allclose(lp, at_mean - 0.5 * np.sum(X**2, axis=1), rtol=1e-12)
    assert np.isclose(np.mean(at_mean - lp), d / 2, rtol=0.02), "typical points are d/2 nats below the mode"
    assert np.all(lp < at_mean - 400), "no sample comes anywhere near the density at the mean"


# ---------------------------------------------------------------------------
# Exercise 6: gda_fit
# ---------------------------------------------------------------------------
def _gda_data(n=300, seed=10):
    rng = _rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    S = np.array([[1.0, 0.6, 0.0], [0.6, 2.0, 0.3], [0.0, 0.3, 0.5]])
    X = rng.multivariate_normal(np.zeros(3), S, size=n) + np.where(y[:, None] == 1, [1.0, -0.5, 0.3], 0.0)
    return X, y


def test_gda_parameters_by_hand():
    X = np.array([[0.0, 1.0], [2.0, 0.0], [1.0, 3.0], [3.0, 2.0], [2.0, 4.0]])
    y = np.array([0, 0, 1, 1, 1])
    g = ex.gda_fit(X, y)
    mu0, mu1 = np.array([1.0, 0.5]), np.array([2.0, 3.0])
    S = sum(np.outer(x - (mu1 if c else mu0), x - (mu1 if c else mu0)) for x, c in zip(X, y)) / 5
    assert np.isclose(g["phi"], 0.6)
    assert np.allclose(g["mu0"], mu0) and np.allclose(g["mu1"], mu1)
    assert np.allclose(g["Sigma"], S, rtol=1e-12), "the MLE divides by n = 5, not n - 2"


def test_gda_matches_sklearn_lda():
    X, y = _gda_data()
    g = ex.gda_fit(X, y)
    lda = LinearDiscriminantAnalysis(solver="lsqr", store_covariance=True).fit(X, y)
    assert np.allclose(g["Sigma"], lda.covariance_, rtol=1e-10, atol=1e-12), (
        "shared covariance: sum of within-class scatter divided by n"
    )
    assert np.allclose(g["theta"], lda.coef_[0], rtol=1e-9)
    assert np.isclose(g["theta0"], lda.intercept_[0], rtol=1e-9), "theta0 needs the log prior odds"


def test_gda_logistic_form_is_bayes_rule():
    X, y = _gda_data(seed=11)
    g = ex.gda_fit(X, y)
    p1 = g["phi"] * stats.multivariate_normal(g["mu1"], g["Sigma"]).pdf(X)
    p0 = (1 - g["phi"]) * stats.multivariate_normal(g["mu0"], g["Sigma"]).pdf(X)
    assert np.allclose(expit(X @ g["theta"] + g["theta0"]), p1 / (p0 + p1), rtol=1e-10), (
        "sigmoid(theta.x + theta0) must equal the Bayes posterior p(y=1|x)"
    )


def test_gda_agrees_with_logistic_regression_when_the_model_is_right():
    X, y = _gda_data(n=60_000, seed=12)
    g = ex.gda_fit(X, y)
    lr = LogisticRegression(C=np.inf, solver="newton-cholesky", tol=1e-10).fit(X, y)
    assert np.allclose(g["theta"], lr.coef_[0], atol=0.05), "both estimate the same posterior when x|y is Gaussian"
    assert np.isclose(g["theta0"], lr.intercept_[0], atol=0.05)


# ---------------------------------------------------------------------------
# Exercise 7: MultinomialNB
# ---------------------------------------------------------------------------
def test_multinomial_nb_hand_example():
    X = np.array([[2, 1, 0], [1, 0, 0], [0, 1, 3]])
    y = np.array([0, 0, 1])
    m = ex.MultinomialNB(alpha=1.0).fit(X, y)
    assert np.allclose(np.exp(m.class_log_prior_), [2 / 3, 1 / 3])
    # class 0 counts [3, 1, 0] + 1 = [4, 2, 1] over 4 + 3 words; class 1 [0, 1, 3] + 1 = [1, 2, 4] / 7
    assert np.allclose(np.exp(m.feature_log_prob_), [[4 / 7, 2 / 7, 1 / 7], [1 / 7, 2 / 7, 4 / 7]]), (
        "normalize by the class's total word count plus alpha * V, not by its number of documents"
    )


def test_multinomial_nb_matches_sklearn():
    rng = _rng(13)
    X = rng.poisson(2.0, size=(80, 15))
    y = rng.choice(np.array([3, 7, 9]), size=80)
    for alpha in (1.0, 0.1):
        m = ex.MultinomialNB(alpha=alpha).fit(X, y)
        ref = SkMultinomialNB(alpha=alpha).fit(X, y)
        assert np.allclose(m.feature_log_prob_, ref.feature_log_prob_, rtol=1e-12)
        assert np.allclose(m.class_log_prior_, ref.class_log_prior_, rtol=1e-12)
        assert np.allclose(m.predict_log_proba(X), ref.predict_log_proba(X), rtol=1e-10, atol=1e-12)
        assert np.array_equal(m.predict(X), ref.predict(X)), "predict returns the original labels"
        assert np.array_equal(m.classes_, [3, 7, 9])


def test_multinomial_nb_long_documents_stay_finite():
    rng = _rng(14)
    X = rng.poisson(1.0, size=(30, 50))
    y = np.arange(30) % 2
    m = ex.MultinomialNB().fit(X, y)
    long_docs = X * 400                                        # about 20,000 words each
    lp = m.predict_log_proba(long_docs)
    assert np.all(np.isfinite(lp) | (lp == -np.inf)) and not np.isnan(lp).any(), (
        "exp() of the joint log-likelihood underflows; normalize with log_sum_exp"
    )
    assert np.allclose(logsumexp(lp, axis=1), 0.0), "each row of predict_log_proba must log-sum to 0"
    ref = SkMultinomialNB().fit(X, y)
    assert np.array_equal(m.predict(long_docs), ref.predict(long_docs))


def test_multinomial_nb_alpha_must_be_positive():
    with pytest.raises(ValueError):
        ex.MultinomialNB(alpha=0.0)
    m = ex.MultinomialNB(alpha=1.0).fit(np.array([[3, 0], [0, 2]]), np.array([0, 1]))
    assert np.all(np.isfinite(m.feature_log_prob_)), "smoothing keeps unseen words finite"


# ---------------------------------------------------------------------------
# Exercise 8: logistic_nll
# ---------------------------------------------------------------------------
def test_logistic_nll_matches_torch_autograd():
    rng = _rng(15)
    X = rng.normal(size=(40, 5))
    y = (rng.random(40) < 0.4).astype(float)
    w = rng.normal(size=5)
    lam = 0.7
    loss, grad, hess = ex.logistic_nll(w, X, y, lam)

    def f(v):
        z = torch.tensor(X) @ v
        return torch.nn.functional.binary_cross_entropy_with_logits(z, torch.tensor(y), reduction="sum") + 0.5 * lam * v @ v

    wt = torch.tensor(w, requires_grad=True)
    ref = f(wt)
    ref.backward()
    assert isinstance(loss, float) and np.isclose(loss, ref.item(), rtol=1e-12), "SUM over examples + (lam/2)||w||^2"
    assert np.allclose(grad, wt.grad.numpy(), rtol=1e-12, atol=1e-12)
    H = torch.autograd.functional.hessian(f, torch.tensor(w)).numpy()
    assert hess.shape == (5, 5) and np.allclose(hess, H, rtol=1e-10, atol=1e-12)


def test_logistic_nll_gradient_passes_a_central_difference_check():
    rng = _rng(32)
    X = rng.normal(size=(30, 4))
    y = (rng.random(30) < 0.5).astype(float)
    w = rng.normal(size=4)
    _, grad, hess = ex.logistic_nll(w, X, y, lam=0.3)
    eps = 1e-6
    E = np.eye(4) * eps
    num_g = np.array([(ex.logistic_nll(w + e, X, y, 0.3)[0] - ex.logistic_nll(w - e, X, y, 0.3)[0]) / (2 * eps) for e in E])
    num_h = np.array([(ex.logistic_nll(w + e, X, y, 0.3)[1] - ex.logistic_nll(w - e, X, y, 0.3)[1]) / (2 * eps) for e in E])
    assert np.allclose(grad, num_g, rtol=1e-6, atol=1e-6), "gradient disagrees with the loss (Week 1, Exercise 2)"
    assert np.allclose(hess, num_h, rtol=1e-6, atol=1e-6), "Hessian disagrees with the gradient"
    assert np.all(np.linalg.eigvalsh(hess) > 0), "with lam > 0 the Hessian is positive definite"


def test_logistic_nll_is_a_sum_not_a_mean():
    rng = _rng(16)
    X = rng.normal(size=(25, 3))
    y = (rng.random(25) < 0.5).astype(float)
    w = rng.normal(size=3)
    l1, g1, h1 = ex.logistic_nll(w, X, y)
    l2, g2, h2 = ex.logistic_nll(w, np.vstack([X, X]), np.concatenate([y, y]))
    assert np.isclose(l2, 2 * l1) and np.allclose(g2, 2 * g1) and np.allclose(h2, 2 * h1), (
        "doubling the data must double the loss, gradient and Hessian (the Fisher information)"
    )


def test_logistic_nll_is_stable_at_large_logits():
    X = np.array([[800.0], [-800.0], [800.0]])
    y = np.array([0.0, 0.0, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loss, grad, hess = ex.logistic_nll(np.array([1.0]), X, y)
    assert np.isclose(loss, 800.0, rtol=1e-14), "log(1 + e^800) = 800: use np.logaddexp(0, z)"
    assert np.allclose(grad, [800.0]) and np.allclose(hess, [[0.0]], atol=1e-300)


# ---------------------------------------------------------------------------
# Exercise 9: fit_logistic_newton
# ---------------------------------------------------------------------------
def test_newton_matches_sklearn_unpenalized_and_ridge():
    X, y = _correlated_logistic(n=500, rho=0.5, seed=17)
    w, se, it = ex.fit_logistic_newton(X, y)
    ref = LogisticRegression(C=np.inf, fit_intercept=False, solver="newton-cholesky", tol=1e-12, max_iter=1000).fit(X, y)
    assert np.allclose(w, ref.coef_[0], atol=1e-8)
    w3, _, _ = ex.fit_logistic_newton(X, y, lam=3.0)
    ref3 = LogisticRegression(C=1 / 3.0, fit_intercept=False, solver="newton-cholesky", tol=1e-12, max_iter=1000).fit(X, y)
    assert np.allclose(w3, ref3.coef_[0], atol=1e-8), "sklearn's C is 1/lam on the summed loss"


def test_newton_converges_quadratically():
    X, y = _correlated_logistic(n=500, rho=0.3, seed=18)
    _, _, it = ex.fit_logistic_newton(X, y, tol=1e-10)
    assert isinstance(it, int) and 3 <= it <= 10, f"Newton should need a handful of steps, took {it}"
    with pytest.raises(RuntimeError):
        ex.fit_logistic_newton(X, y, max_iter=1)
    # n_iter counts the Newton steps taken, with the gradient checked at the NEW w after each step:
    ex.fit_logistic_newton(X, y, tol=1e-10, max_iter=it)          # `it` steps are enough ...
    with pytest.raises(RuntimeError):
        ex.fit_logistic_newton(X, y, tol=1e-10, max_iter=it - 1)  # ... and it - 1 are not


def test_newton_ridge_standard_errors_use_the_penalized_hessian():
    X, y = _correlated_logistic(n=150, rho=0.9, seed=36)
    w, se, _ = ex.fit_logistic_newton(X, y, lam=5.0)
    assert np.allclose(se, _torch_hessian_se(X, y, w, lam=5.0), rtol=1e-8), (
        "with lam > 0, se = sqrt(diag(H^-1)) with H = X^T S X + lam I, the Hessian of the loss you minimized"
    )


def test_newton_standard_errors_are_diag_of_inverse_hessian():
    X, y = _correlated_logistic(n=400, rho=0.95, seed=19)
    w, se, _ = ex.fit_logistic_newton(X, y)
    ref = _torch_hessian_se(X, y, w)
    assert np.allclose(se, ref, rtol=1e-8), (
        "se = sqrt(diag(H^-1)) for the SUMMED loss; 1/sqrt(diag(H)) ignores the correlation"
    )


def test_newton_standard_errors_shrink_like_one_over_sqrt_n():
    X, y = _correlated_logistic(n=500, rho=0.5, seed=33)
    X4, y4 = _correlated_logistic(n=2000, rho=0.5, seed=34)
    _, se, _ = ex.fit_logistic_newton(X, y)
    _, se4, _ = ex.fit_logistic_newton(X4, y4)
    assert np.all((se / se4 > 1.7) & (se / se4 < 2.3)), (
        f"4x the data should halve the standard errors; ratio {np.round(se / se4, 2)}"
    )


def test_newton_wald_intervals_cover_95_percent():
    rng = _rng(20)
    w_true = np.array([-0.3, 0.7, -0.5])
    covered = []
    for _ in range(300):
        X = np.column_stack([np.ones(300), rng.standard_normal((300, 2)) @ np.array([[1.0, 0.8], [0.0, 0.6]])])
        y = (rng.random(300) < expit(X @ w_true)).astype(float)
        w, se, _ = ex.fit_logistic_newton(X, y)
        covered.append(np.abs(w - w_true) <= 1.96 * se)
    cov = np.mean(covered, axis=0)
    assert np.all((cov >= 0.92) & (cov <= 0.98)), f"coverage {cov} should be about 0.95 per coefficient"


def test_newton_refuses_separable_data():
    rng = _rng(21)
    X = np.column_stack([np.ones(40), rng.normal(size=(40, 2))])
    y = (X[:, 1] > 0).astype(float)                           # perfectly separated by x1
    with pytest.raises(RuntimeError):
        ex.fit_logistic_newton(X, y)
    w, se, it = ex.fit_logistic_newton(X, y, lam=1.0)
    assert np.all(np.isfinite(w)) and np.all(se < 10) and it <= 15, "with lam > 0 the minimizer exists"


# ---------------------------------------------------------------------------
# Exercise 10: bootstrap_ci
# ---------------------------------------------------------------------------
def test_bootstrap_percentile_matches_scipy_exactly():
    x = _rng(22).exponential(size=40)
    lo, hi = ex.bootstrap_ci(x, np.mean, n_boot=5000, method="percentile", seed=7)
    ref = stats.bootstrap((x,), np.mean, n_resamples=5000, method="percentile",
                          rng=np.random.default_rng(7), vectorized=True).confidence_interval
    assert isinstance(lo, float) and isinstance(hi, float)
    assert np.isclose(lo, ref.low, rtol=1e-12) and np.isclose(hi, ref.high, rtol=1e-12), (
        "draw idx = rng.integers(0, n, size=(n_boot, n)) once, exactly as the docstring says"
    )


def test_bootstrap_bca_matches_scipy_exactly():
    x = _rng(23).lognormal(sigma=1.0, size=35)
    lo, hi = ex.bootstrap_ci(x, np.mean, n_boot=4000, level=0.9, method="bca", seed=3)
    ref = stats.bootstrap((x,), np.mean, n_resamples=4000, confidence_level=0.9, method="BCa",
                          rng=np.random.default_rng(3), vectorized=True).confidence_interval
    assert np.isclose(lo, ref.low, rtol=1e-12) and np.isclose(hi, ref.high, rtol=1e-12)
    plo, phi = ex.bootstrap_ci(x, np.mean, n_boot=4000, level=0.9, method="percentile", seed=3)
    assert hi > phi and lo > plo, "for right-skewed data BCa shifts the interval to the right"


def test_bootstrap_bca_counts_ties_as_half():
    x = _rng(24).poisson(1.0, size=15).astype(float)          # counts: 13% of replicates tie theta_hat
    lo, hi = ex.bootstrap_ci(x, np.mean, n_boot=3000, method="bca", seed=5)
    ref = stats.bootstrap((x,), np.mean, n_resamples=3000, method="BCa",
                          rng=np.random.default_rng(5), vectorized=True).confidence_interval
    assert np.isclose(lo, ref.low) and np.isclose(hi, ref.high), (
        "z0 counts ties with theta_hat as half: (#{<} + #{<=}) / (2 n_boot)"
    )
    mlo, mhi = ex.bootstrap_ci(x, np.median, n_boot=500, method="percentile", seed=5)
    assert mlo <= np.median(x) <= mhi, "any vectorized statistic with an axis argument must work"


def test_bootstrap_is_seeded_and_widens_with_level():
    x = _rng(35).normal(size=50)
    a = ex.bootstrap_ci(x, np.mean, n_boot=2000, level=0.9, seed=11)
    b = ex.bootstrap_ci(x, np.mean, n_boot=2000, level=0.9, seed=11)
    c = ex.bootstrap_ci(x, np.mean, n_boot=2000, level=0.99, seed=11)
    assert a == b, "the same seed must give the same interval"
    assert c[0] < a[0] < a[1] < c[1], "a 99% interval contains the 90% interval"
    se = x.std(ddof=1) / np.sqrt(50)
    assert np.isclose(a[1] - a[0], 2 * 1.645 * se, rtol=0.15), "for the mean, about +-1.645 standard errors"


def test_bootstrap_rejects_unknown_method():
    with pytest.raises(ValueError):
        ex.bootstrap_ci(np.arange(10.0), np.mean, n_boot=100, method="basic")


# ---------------------------------------------------------------------------
# Debug drill D1: debug_ab_peeking.py
# ---------------------------------------------------------------------------
def test_d1_pocock_boundary_matches_published_constants():
    # Pocock (1977) constants for alpha = 0.05, two-sided: K = 2: 2.178, K = 5: 2.413.
    assert abs(dbg_ab.pocock_boundary(2, n_sim=100_000) - 2.178) < 0.03
    assert abs(dbg_ab.pocock_boundary(5, n_sim=100_000) - 2.413) < 0.03, (
        "Z_k must be the running sum standardized to variance 1"
    )


def test_d1_aa_false_positive_rate_is_alpha():
    c = dbg_ab.pocock_boundary(5, n_sim=100_000)
    fpr = dbg_ab.sequential_ab(0.10, 0.10, 2000, 5, c, 20_000, seed=2).mean()
    assert 0.04 <= fpr <= 0.06, f"A/A tests declare a winner {fpr:.1%} of the time; the design says 5%"


def test_d1_honest_boundary_costs_power():
    # The price of looking five times at alpha = 5% overall: less power than one fixed-horizon test.
    c = dbg_ab.pocock_boundary(5, n_sim=100_000)
    power = dbg_ab.sequential_ab(0.10, 0.11, 2000, 5, c, 20_000, seed=3).mean()
    assert 0.50 <= power <= 0.58, f"power {power:.3f}: a boundary that is too low buys power with false positives"


# ---------------------------------------------------------------------------
# Debug drill D2: debug_logreg_stderr.py
# ---------------------------------------------------------------------------
def test_d2_wald_se_matches_inverse_hessian():
    X, y = _correlated_logistic(n=500, rho=0.95, seed=25)
    w = dbg_se.fit_newton(X, y)
    assert np.allclose(dbg_se.wald_se(X, w), _torch_hessian_se(X, y, w), rtol=1e-6)


def test_d2_coverage_is_95_percent_for_every_coefficient():
    cov, W, SE = dbg_se.coverage(n_rep=300, n=400, seed=1)
    assert np.all((cov >= 0.92) & (cov <= 0.98)), f"coverage {np.round(cov, 3)} should be about 0.95"
    ratio = SE.mean(axis=0) / W.std(axis=0)
    assert np.all((ratio > 0.85) & (ratio < 1.15)), f"SE / sd of estimates = {np.round(ratio, 2)}, should be about 1"
