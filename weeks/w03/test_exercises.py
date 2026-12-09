"""Tests for Week 3: run `pytest weeks/w03 -q`, or one exercise with `-k <name>`.

References used: scikit-learn (roc_auc_score, TargetEncoder, DecisionTreeRegressor,
KMeans, rbf_kernel, KernelRidge, GaussianMixture, GradientBoostingRegressor, SVC),
NumPy least squares, brute-force enumeration, Monte Carlo, and small cases you
can check by hand. Every test fails against the blank stubs and the buggy debug
files; see `python check.py --verify weeks/w03`.
"""
import time

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel as sk_rbf
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import PredefinedSplit
from sklearn.preprocessing import TargetEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor

from mlgrade import load

ex = load(__file__)
dbg_cv = load(__file__, "debug_cv_leakage")
dbg_boost = load(__file__, "debug_boosting")


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Exercise 1: roc_auc
# ---------------------------------------------------------------------------
def test_roc_auc_hand_example():
    auc = ex.roc_auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1]))
    assert isinstance(auc, float)
    assert auc == pytest.approx(0.75), "3 of the 4 (positive, negative) pairs are ordered correctly"


def test_roc_auc_ties_count_one_half():
    assert ex.roc_auc(np.ones(6), np.array([0, 1, 0, 1, 1, 0])) == pytest.approx(0.5), \
        "all scores tied: every pair counts 1/2"
    assert ex.roc_auc(np.array([1.0, 1.0, 2.0]), np.array([0, 1, 1])) == pytest.approx(0.75), \
        "one tied pair (1/2) and one correct pair (1): use average ranks for ties"


def test_roc_auc_matches_sklearn_with_many_ties():
    rng = _rng(1)
    y = rng.integers(0, 2, size=2000)
    s = np.round(y * 0.7 + rng.normal(size=2000), 1)     # rounding creates many ties
    assert ex.roc_auc(s, y) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_roc_auc_depends_only_on_the_ranking():
    rng = _rng(2)
    y = rng.integers(0, 2, size=500)
    s = y + rng.normal(size=500)
    a = ex.roc_auc(s, y)
    assert ex.roc_auc(np.exp(3 * s), y) == pytest.approx(a, abs=1e-12), "monotone transforms keep the AUC"
    assert ex.roc_auc(-s, y) == pytest.approx(1 - a, abs=1e-12), "reversing the scores gives 1 - AUC"
    assert ex.roc_auc(s, y.astype(bool)) == pytest.approx(a, abs=1e-12), "bool labels work too"


def test_roc_auc_needs_both_classes():
    with pytest.raises(ValueError):
        ex.roc_auc(np.array([0.2, 0.9]), np.array([1, 1]))


# ---------------------------------------------------------------------------
# Exercise 2: oof_target_encode
# ---------------------------------------------------------------------------
def _te_data(seed=0, n=300):
    rng = _rng(seed)
    cats = rng.integers(0, 12, size=n)
    y = 0.5 * cats + rng.normal(size=n)
    folds = rng.permutation(np.arange(n) % 5)
    return cats, y, folds


@pytest.mark.parametrize("smooth", [0.0, 3.0, 20.0])
def test_target_encode_matches_sklearn(smooth):
    cats, y, folds = _te_data()
    ref = TargetEncoder(target_type="continuous", smooth=smooth, cv=PredefinedSplit(folds))
    ref = ref.fit_transform(cats.reshape(-1, 1), y).ravel()
    assert np.allclose(ex.oof_target_encode(cats, y, folds, smooth=smooth), ref, atol=1e-10), \
        "enc = (n_c * mean_c + m * mu) / (n_c + m), with n_c, mean_c, mu all from the OTHER folds"


def test_target_encode_never_uses_a_rows_own_target():
    cats, y, folds = _te_data(1)
    enc = ex.oof_target_encode(cats, y, folds, smooth=5.0)
    i = 17
    y2 = y.copy()
    y2[i] += 1000.0
    enc2 = ex.oof_target_encode(cats, y2, folds, smooth=5.0)
    same_fold = folds == folds[i]
    assert np.allclose(enc2[same_fold], enc[same_fold]), "a row's fold must be encoded without its own targets"
    assert not np.allclose(enc2[~same_fold], enc[~same_fold]), "the other folds must use row i's target"


def test_target_encode_unseen_category_and_limits():
    cats = np.array(["a", "a", "b", "b", "c", "a", "b", "z"])
    y = np.array([1.0, 3.0, 10.0, 12.0, 5.0, 2.0, 11.0, 100.0])
    folds = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    enc = ex.oof_target_encode(cats, y, folds, smooth=0.0)
    assert enc[0] == pytest.approx(2.0) and enc[2] == pytest.approx(11.0), \
        "smooth = 0: the plain category mean in the other folds (strings work too)"
    assert enc[4] == pytest.approx(np.mean(y[:4])) and enc[7] == pytest.approx(np.mean(y[:4])), \
        "a category absent from the other folds gets their overall mean"
    big = ex.oof_target_encode(cats, y, folds, smooth=1e12)
    assert np.allclose(big[:4], np.mean(y[4:])) and np.allclose(big[4:], np.mean(y[:4])), \
        "huge smoothing shrinks every encoding to the other folds' mean"


# ---------------------------------------------------------------------------
# Exercise 3: ridge_bias_variance
# ---------------------------------------------------------------------------
def _bv_problem(seed=0, n=30, d=4, m=5):
    rng = _rng(seed)
    X = rng.normal(size=(n, d))
    X0 = rng.normal(size=(m, d))
    f = lambda Z: Z @ np.array([1.0, -2.0, 0.5, 0.0]) + 0.8 * np.sin(2 * Z[:, 0])   # not linear
    return X, f(X), X0, f(X0)


def test_bias_variance_matches_monte_carlo():
    X, fX, X0, f0 = _bv_problem()
    sigma, lam = 0.7, 3.0
    b2, var = ex.ridge_bias_variance(X, fX, X0, f0, sigma, lam)
    assert b2.shape == var.shape == (5,)
    rng = _rng(5)
    T = 20000
    Y = fX + sigma * rng.normal(size=(T, len(fX)))                        # T noisy training sets
    W = np.linalg.solve(X.T @ X + lam * np.eye(4), X.T @ Y.T)              # (d, T) ridge fits
    P = X0 @ W                                                             # (m, T) predictions
    assert np.allclose(var, P.var(axis=1), rtol=0.05), "variance = sigma^2 * ||row of S||^2"
    assert np.allclose(b2, (P.mean(axis=1) - f0) ** 2, rtol=0.05, atol=2e-4), "bias = E[prediction] - f(x0)"
    y0 = f0[:, None] + sigma * rng.normal(size=P.shape)                    # fresh test labels
    mse = ((y0 - P) ** 2).mean(axis=1)
    assert np.allclose(mse, b2 + var + sigma ** 2, rtol=0.05), "expected test MSE = bias^2 + variance + noise"


def test_bias_variance_ols_on_a_linear_truth():
    rng = _rng(3)
    X, X0 = rng.normal(size=(25, 3)), rng.normal(size=(4, 3))
    w = np.array([2.0, -1.0, 0.3])
    b2, var = ex.ridge_bias_variance(X, X @ w, X0, X0 @ w, sigma=0.5, lam=0.0)
    assert np.allclose(b2, 0.0, atol=1e-20), "least squares is unbiased when the truth is linear"
    expected = 0.25 * np.einsum("ij,ij->i", X0 @ np.linalg.inv(X.T @ X), X0)
    assert np.allclose(var, expected, rtol=1e-10), "OLS variance is sigma^2 x0^T (X^T X)^{-1} x0"


def test_bias_variance_tradeoff_in_lambda():
    rng = _rng(4)
    X, X0 = rng.normal(size=(40, 3)), rng.normal(size=(6, 3))
    w = np.array([1.0, 1.0, -1.0])
    lams = np.logspace(-2, 3, 12)
    out = [ex.ridge_bias_variance(X, X @ w, X0, X0 @ w, 1.0, lam) for lam in lams]
    var = np.array([v.sum() for _, v in out])
    b2 = np.array([b.sum() for b, _ in out])
    assert np.all(np.diff(var) < 0), "more shrinkage, less variance"
    assert np.all(np.diff(b2) > 0), "more shrinkage, more bias (the truth is linear here)"


# ---------------------------------------------------------------------------
# Exercise 4: best_split_sse
# ---------------------------------------------------------------------------
def _sse(v):
    return float(((v - v.mean()) ** 2).sum()) if v.size else 0.0


def _brute_split(x, y, min_leaf=1):
    xs = np.unique(x)
    best = (float("nan"), 0.0)
    for t in (xs[:-1] + xs[1:]) / 2:
        L, R = y[x <= t], y[x > t]
        if L.size < min_leaf or R.size < min_leaf:
            continue
        g = _sse(y) - _sse(L) - _sse(R)
        if g > best[1] + 1e-9 * max(1.0, abs(best[1])):
            best = (float(t), g)
    return best


def test_split_hand_example():
    t, g = ex.best_split_sse(np.array([3.0, 1.0, 4.0, 2.0]), np.array([10.0, 0.0, 10.0, 0.0]))
    assert t == pytest.approx(2.5) and g == pytest.approx(100.0), "x <= 2.5 separates the 0s from the 10s"


def test_split_matches_brute_force_and_sklearn():
    rng = _rng(6)
    x = rng.integers(0, 40, size=300).astype(float)                       # many duplicate x values
    y = np.where(x > 23, 2.0, 0.0) + rng.normal(size=300)
    for leaf in (1, 30):
        t, g = ex.best_split_sse(x, y, min_samples_leaf=leaf)
        tb, gb = _brute_split(x, y, leaf)
        assert t == pytest.approx(tb) and g == pytest.approx(gb, rel=1e-9), f"min_samples_leaf={leaf}"
        tree = DecisionTreeRegressor(max_depth=1, min_samples_leaf=leaf).fit(x[:, None], y).tree_
        assert t == pytest.approx(tree.threshold[0]), "same threshold as scikit-learn (a midpoint)"
        drop = tree.impurity[0] * 300 - tree.impurity[1] * tree.n_node_samples[1] - tree.impurity[2] * tree.n_node_samples[2]
        assert g == pytest.approx(drop, rel=1e-8)


def test_split_respects_min_samples_leaf_and_edge_cases():
    x = np.arange(10.0)
    y = np.r_[100.0, np.zeros(9)]
    t, g = ex.best_split_sse(x, y, min_samples_leaf=3)
    assert t == pytest.approx(2.5), "the best split peels off x=0 alone, but leaves need 3 points"
    t, g = ex.best_split_sse(np.ones(5), np.arange(5.0))
    assert np.isnan(t) and g == 0.0, "a constant feature has no split"


def test_split_ties_take_the_smallest_threshold():
    t, g = ex.best_split_sse(np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.0, 10.0, 0.0, 10.0]))
    assert t == pytest.approx(1.5) and g == pytest.approx(100 / 3), \
        "x <= 1.5 and x <= 3.5 gain exactly the same 100/3: keep the first (smallest) threshold"


def test_split_is_stable_for_large_targets():
    rng = _rng(7)
    x = rng.uniform(size=400)
    y = 1e8 + np.where(x > 0.37, 1.0, 0.0) + 0.2 * rng.normal(size=400)
    t, g = ex.best_split_sse(x, y)
    tb, gb = _brute_split(x, y)
    assert t == pytest.approx(tb) and g == pytest.approx(gb, rel=1e-6), \
        "center y first: sum(y)^2/n ~ 1e19 here, and float64 cancellation destroys a gain of ~100"


def test_split_is_vectorized():
    rng = _rng(8)
    x, y = rng.normal(size=50_000), rng.normal(size=50_000)
    start = time.perf_counter()
    ex.best_split_sse(x, y)
    assert time.perf_counter() - start < 1.0, "sort once and use cumulative sums: O(n log n)"


# ---------------------------------------------------------------------------
# Exercise 5: kmeans_pp_init, lloyd
# ---------------------------------------------------------------------------
def test_kmeans_pp_samples_proportional_to_squared_distance():
    X = np.array([[0.0], [1.0], [3.0], [10.0]])
    trials = 3000
    rng = _rng(9)
    counts = np.zeros((4, 4))
    for _ in range(trials):
        i, j = ex.kmeans_pp_init(X, 2, rng)
        counts[i, j] += 1
    D2 = (X - X.T) ** 2
    exact = D2 / D2.sum(axis=1, keepdims=True) / 4.0                       # P(first = i) P(second = j | i)
    assert np.abs(counts / trials - exact).max() < 0.03, \
        "first center uniform, next one with probability D(x)^2 / sum D^2 (not D, not uniform)"


def test_kmeans_pp_spreads_over_separated_blobs():
    rng = _rng(10)
    X = np.concatenate([c + rng.normal(size=(50, 2)) for c in ([0, 0], [100, 0], [0, 100])])
    hits = 0
    for _ in range(200):
        idx = ex.kmeans_pp_init(X, 3, rng)
        assert idx.shape == (3,) and len(set(idx.tolist())) == 3, "k distinct row indices"
        hits += len(set((idx // 50).tolist())) == 3
    assert hits >= 195, "D^2 sampling puts one seed in each far-apart blob almost always"


def test_lloyd_matches_sklearn():
    rng = _rng(11)
    X = np.concatenate([c + rng.normal(size=(60, 3)) for c in ([0, 0, 0], [4, 0, 0], [0, 4, 1], [3, 3, 3])])
    C0 = X[[0, 70, 130, 200]] + 0.5
    C, labels, inertia = ex.lloyd(X, C0)
    km = KMeans(n_clusters=4, init=C0, n_init=1, algorithm="lloyd", tol=0.0, max_iter=300).fit(X)
    assert np.allclose(C, km.cluster_centers_, atol=1e-10)
    assert np.array_equal(labels, km.labels_)
    assert inertia[-1] == pytest.approx(km.inertia_, rel=1e-10), "the last inertia uses the final centers"


def test_lloyd_inertia_never_increases_and_input_is_kept():
    rng = _rng(12)
    X = rng.normal(size=(300, 2)) * [3.0, 1.0]
    C0 = X[:6].copy()
    C0_copy = C0.copy()
    _, _, inertia = ex.lloyd(X, C0)
    assert len(inertia) >= 3
    assert np.all(np.diff(inertia) <= 1e-9), "each assignment and each mean update can only lower the inertia"
    assert np.array_equal(C0, C0_copy), "don't modify the starting centers in place"


def test_lloyd_empty_cluster_keeps_its_center():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [5.0, 5.0], [5.0, 6.0]])
    C0 = np.array([[0.0, 0.5], [5.0, 5.5], [100.0, 100.0]])
    C, labels, _ = ex.lloyd(X, C0)
    assert np.all(np.isfinite(C)), "the mean of an empty cluster is 0/0"
    assert np.allclose(C[2], [100.0, 100.0]) and np.array_equal(labels, [0, 0, 1, 1])


def test_lloyd_ties_go_to_the_lowest_index():
    X = np.array([[0.0], [2.0], [10.0], [12.0]])
    C0 = np.array([[1.0], [1.0], [11.0]])                    # two identical starting centers
    C, labels, inertia = ex.lloyd(X, C0)
    assert np.array_equal(labels, [0, 0, 2, 2]), \
        "x=0 and x=2 are equally close to centers 0 and 1: ties go to the lowest index (np.argmin)"
    assert np.allclose(C, [[1.0], [1.0], [11.0]]) and inertia[-1] == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# Exercise 6: rbf_kernel, kernel_ridge_loo
# ---------------------------------------------------------------------------
def test_rbf_kernel_matches_sklearn_and_is_a_kernel():
    rng = _rng(13)
    X, Z = rng.normal(size=(30, 4)) * 10, rng.normal(size=(20, 4)) * 10
    assert np.allclose(ex.rbf_kernel(X, Z, 0.01), sk_rbf(X, Z, gamma=0.01), atol=1e-12)
    K = ex.rbf_kernel(X, X, 0.01)
    assert np.allclose(np.diag(K), 1.0, atol=1e-12) and np.allclose(K, K.T, atol=1e-14)
    assert K.max() <= 1.0, "clip the tiny negative squared distances that rounding creates"
    assert np.linalg.eigvalsh(K).min() > -1e-10, "an RBF kernel matrix is positive semidefinite"


def _krr_data(seed=14, n=40):
    rng = _rng(seed)
    x = np.sort(rng.uniform(size=n))
    y = 6 * np.sin(np.pi * x) * np.cos(4 * np.pi * x ** 2) + rng.normal(size=n)   # the UW CSE 446 HW3 f*
    return x[:, None], y


def test_kernel_ridge_alpha_matches_sklearn():
    X, y = _krr_data()
    K = sk_rbf(X, X, gamma=20.0)
    for lam in (1e-3, 0.1, 10.0):
        alpha, _ = ex.kernel_ridge_loo(K, y, lam)
        ref = KernelRidge(alpha=lam, kernel="precomputed").fit(K, y).dual_coef_
        assert np.allclose(alpha, ref, rtol=1e-6, atol=1e-8), f"alpha = (K + lam I)^-1 y at lam={lam}"


def test_kernel_ridge_loo_shortcut_is_exact():
    X, y = _krr_data(15, n=35)
    K = sk_rbf(X, X, gamma=20.0)
    for lam in (1e-2, 0.3, 5.0):
        _, loo = ex.kernel_ridge_loo(K, y, lam)
        brute = np.empty_like(y)
        for i in range(len(y)):
            keep = np.arange(len(y)) != i
            a = np.linalg.solve(K[np.ix_(keep, keep)] + lam * np.eye(len(y) - 1), y[keep])
            brute[i] = y[i] - K[i, keep] @ a
        assert np.allclose(loo, brute, rtol=1e-6, atol=1e-8), \
            f"LOO residual = (y_i - yhat_i) / (1 - H_ii), exactly, at lam={lam}"


def test_kernel_ridge_loo_selects_an_interior_lambda():
    X, y = _krr_data(16, n=60)
    K = sk_rbf(X, X, gamma=1.0 / np.median((X - X.T) ** 2))    # the median heuristic from HW3
    lams = np.logspace(-8, 2, 21)
    loo = [np.mean(ex.kernel_ridge_loo(K, y, lam)[1] ** 2) for lam in lams]
    best = int(np.argmin(loo))
    assert 0 < best < len(lams) - 1, "LOO error is U-shaped in lambda: too small overfits, too big underfits"
    assert loo[0] > 1.1 * loo[best] and loo[-1] > 1.5 * loo[best]


# ---------------------------------------------------------------------------
# Exercise 7: gmm_em
# ---------------------------------------------------------------------------
def _gmm_data(seed=17):
    rng = _rng(seed)
    A = rng.multivariate_normal([0, 0], [[1.0, 0.6], [0.6, 1.0]], size=150)
    B = rng.multivariate_normal([3, 1], [[0.5, -0.2], [-0.2, 0.8]], size=100)
    C = rng.multivariate_normal([0, 4], [[1.5, 0.0], [0.0, 0.3]], size=50)
    return np.concatenate([A, B, C])


def _gmm_init():
    return (np.array([0.4, 0.3, 0.3]), np.array([[0.5, 0.5], [2.0, 0.0], [0.0, 3.0]]),
            np.stack([np.eye(2)] * 3))


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_gmm_matches_sklearn():
    X = _gmm_data()
    w0, m0, S0 = _gmm_init()
    out = ex.gmm_em(X, w0, m0, S0, n_iter=8, reg_covar=1e-6)
    ref = GaussianMixture(3, covariance_type="full", weights_init=w0, means_init=m0,
                          precisions_init=np.linalg.inv(S0), max_iter=8, tol=0.0, reg_covar=1e-6).fit(X)
    assert np.allclose(out["weights"], ref.weights_, atol=1e-8)
    assert np.allclose(out["means"], ref.means_, atol=1e-8)
    assert np.allclose(out["covs"], ref.covariances_, atol=1e-8), "Sigma_k uses the NEW mu_k, plus reg_covar I"
    assert len(out["log_likelihood"]) == 8
    assert out["log_likelihood"][-1] == pytest.approx(ref.lower_bound_, abs=1e-8), \
        "entry t is the mean log-likelihood in E-step t (before M-step t)"


def test_gmm_log_likelihood_never_decreases():
    X = _gmm_data(18)
    ll = ex.gmm_em(X, *_gmm_init(), n_iter=30)["log_likelihood"]
    assert np.all(np.diff(ll) >= -1e-10), "EM never lowers the likelihood (Jensen's inequality)"
    assert ll[-1] > ll[0] + 0.3


def test_gmm_is_stable_far_from_the_data():
    X = _rng(19).normal(size=(200, 2)) * 0.01
    w0 = np.array([0.5, 0.5])
    m0 = np.array([[10.0, 10.0], [-10.0, -10.0]])
    out = ex.gmm_em(X, w0, m0, np.stack([np.eye(2) * 1e-4] * 2), n_iter=3)
    assert np.all(np.isfinite(out["log_likelihood"])), \
        "N(x) = exp(-1e6) underflows to 0 for both components: normalize in log space (logsumexp)"
    assert np.all(np.isfinite(out["means"])) and np.isfinite(out["covs"]).all()


def test_gmm_one_component_is_the_gaussian_mle():
    X = _gmm_data(20)
    out = ex.gmm_em(X, np.array([1.0]), np.zeros((1, 2)), np.eye(2)[None], n_iter=1, reg_covar=0.0)
    assert np.allclose(out["means"][0], X.mean(axis=0))
    assert np.allclose(out["covs"][0], np.cov(X.T, bias=True)), "the MLE covariance divides by n, not n-1"
    assert out["weights"] == pytest.approx([1.0])


# ---------------------------------------------------------------------------
# Exercise 8: relu_features, min_norm_fit, double_descent_curve
# ---------------------------------------------------------------------------
def test_relu_features_hand_example():
    X = np.array([[1.0, 2.0], [-1.0, 0.5]])
    V = np.array([[1.0, 0.0], [0.0, -1.0], [1.0, 1.0]])
    assert np.allclose(ex.relu_features(X, V), [[1.0, 0.0, 3.0], [0.0, 0.0, 0.0]])


def test_min_norm_fit_interpolates_with_the_smallest_norm():
    rng = _rng(21)
    Phi, y = rng.normal(size=(20, 60)), rng.normal(size=20)
    a = ex.min_norm_fit(Phi, y)
    assert np.allclose(Phi @ a, y, atol=1e-10), "N > n: the fit interpolates the training data"
    _, _, Vt = np.linalg.svd(Phi)
    null = Vt[20:]                                         # basis of the null space of Phi
    assert np.abs(null @ a).max() < 1e-10, "min-norm: no component in the null space (a = Phi^T c)"
    z = null.T @ rng.normal(size=40)
    assert np.linalg.norm(a) < np.linalg.norm(a + z), "every other interpolant is longer"


def test_min_norm_fit_is_least_squares_when_underparameterized():
    rng = _rng(22)
    Phi, y = rng.normal(size=(50, 8)), rng.normal(size=50)
    assert np.allclose(ex.min_norm_fit(Phi, y), np.linalg.solve(Phi.T @ Phi, Phi.T @ y), atol=1e-10)


def _dd_data(seed=23, n=100, d=8):
    rng = _rng(seed)
    w = rng.normal(size=d)
    def make(m):
        X = rng.normal(size=(m, d)) / np.sqrt(d)
        return X, np.tanh(2 * X @ w) + 0.1 * rng.normal(size=m)
    return make(n), make(2000)


NS = [10, 30, 60, 90, 100, 110, 150, 300, 1000, 3000]


def test_double_descent_curve_follows_the_recipe():
    (Xtr, ytr), (Xte, yte) = _dd_data()
    mse, norm = ex.double_descent_curve(Xtr, ytr, Xte, yte, NS, _rng(0))
    V = _rng(0).normal(size=(max(NS), Xtr.shape[1]))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    for k in (0, 4, 9):
        N = NS[k]
        a = np.linalg.pinv(np.maximum(Xtr @ V[:N].T, 0)) @ ytr
        assert mse[k] == pytest.approx(np.mean((np.maximum(Xte @ V[:N].T, 0) @ a - yte) ** 2), rel=1e-6)
        assert norm[k] == pytest.approx(np.linalg.norm(a), rel=1e-6)


def test_double_descent_peaks_at_the_interpolation_threshold():
    (Xtr, ytr), (Xte, yte) = _dd_data()
    mse, norm = ex.double_descent_curve(Xtr, ytr, Xte, yte, NS, _rng(0))
    at_n = NS.index(len(ytr))
    assert int(np.argmax(mse)) == at_n, "test error peaks where N = n (Belkin et al. Fig. 2)"
    assert int(np.argmax(norm)) == at_n, "so does ||a||: interpolating with N = n features needs huge weights"
    assert mse[-1] < mse[at_n] / 10, "far past the threshold the error comes back down"
    assert mse[-1] < min(mse[:at_n]), "and beats the best under-parameterized model here"


# ---------------------------------------------------------------------------
# Exercise 9: xgb_best_split, TinyXGB
# ---------------------------------------------------------------------------
def _eq7(gl, hl, gr, hr, lam, gamma):
    return 0.5 * (gl ** 2 / (hl + lam) + gr ** 2 / (hr + lam) - (gl + gr) ** 2 / (hl + hr + lam)) - gamma


def _brute_xgb(X, g, h, lam, gamma, mcw):
    best = None
    for j in range(X.shape[1]):
        x = X[:, j]
        miss = np.isnan(x)
        vals = np.unique(x[~miss])
        for dl in (False, True):
            for t in (vals[:-1] + vals[1:]) / 2:
                left = np.where(miss, dl, x <= t)
                gl, hl, gr, hr = g[left].sum(), h[left].sum(), g[~left].sum(), h[~left].sum()
                if hl < mcw or hr < mcw:
                    continue
                gain = _eq7(gl, hl, gr, hr, lam, gamma)
                if gain > 0 and (best is None or gain > best[2] + 1e-12):
                    best = (j, t, gain, dl)
    return best


def test_xgb_gain_hand_example():
    s = ex.xgb_best_split(np.array([[1.0], [2.0], [3.0], [4.0]]), np.array([-1.0, -1.0, 1.0, 1.0]),
                          np.ones(4), lam=1.0, gamma=0.0, min_child_weight=0.0)
    assert s["feature"] == 0 and s["threshold"] == pytest.approx(2.5)
    assert s["gain"] == pytest.approx(0.5 * (4 / 3 + 4 / 3 - 0.0)), "eq. 7: G_L=-2, H_L=2, G_R=2, H_R=2, lambda=1"
    assert s["default_left"] is False, \
        "no NaN in this feature, so both directions tie: keep the first one scanned, NaN-right"


def test_xgb_split_matches_brute_force_with_missing_values():
    rng = _rng(24)
    X = np.round(rng.normal(size=(120, 4)), 1)
    X[rng.uniform(size=X.shape) < 0.2] = np.nan
    p = rng.uniform(0.05, 0.95, size=120)
    y = (rng.uniform(size=120) < p).astype(float)
    g, h = p - y, p * (1 - p)                                   # logistic-loss gradients
    for lam, gamma, mcw in [(1.0, 0.0, 1.0), (0.1, 0.05, 2.0), (5.0, 0.0, 0.5)]:
        s = ex.xgb_best_split(X, g, h, lam, gamma, mcw)
        j, t, gain, dl = _brute_xgb(X, g, h, lam, gamma, mcw)
        assert (s["feature"], s["default_left"]) == (j, dl), "Algorithm 3: try NaN rows on both sides"
        assert s["threshold"] == pytest.approx(t) and s["gain"] == pytest.approx(gain, rel=1e-9)


def test_xgb_split_learns_where_missing_values_go():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, np.nan, np.nan, np.nan])
    g = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])     # NaN rows look like the right group
    s = ex.xgb_best_split(x[:, None], g, np.ones(9), lam=1.0, min_child_weight=0.0)
    assert s["threshold"] == pytest.approx(3.5) and s["default_left"] is False
    s = ex.xgb_best_split(x[:, None], -g * np.r_[np.ones(6), -np.ones(3)], np.ones(9), lam=1.0,
                          min_child_weight=0.0)
    assert s["threshold"] == pytest.approx(3.5) and s["default_left"] is True, \
        "now the NaN rows look like the left group"


def test_xgb_split_gamma_and_min_child_weight():
    rng = _rng(25)
    X, g, h = rng.normal(size=(60, 3)), rng.normal(size=60), rng.uniform(0.1, 0.3, size=60)
    s0 = ex.xgb_best_split(X, g, h, lam=1.0, gamma=0.0, min_child_weight=0.0)
    s1 = ex.xgb_best_split(X, g, h, lam=1.0, gamma=0.25 * s0["gain"], min_child_weight=0.0)
    assert s1["gain"] == pytest.approx(0.75 * s0["gain"]), "gamma is subtracted from every split's gain"
    assert ex.xgb_best_split(X, g, h, lam=1.0, gamma=1.01 * s0["gain"], min_child_weight=0.0) is None, \
        "no split beats gamma: prune (return None)"
    x = np.arange(20.0)[:, None]
    g1, h1 = np.r_[10.0, np.zeros(19)], np.full(20, 0.125)  # unconstrained, the best split isolates row 0
    assert ex.xgb_best_split(x, g1, h1, lam=1.0, min_child_weight=0.0)["threshold"] == pytest.approx(0.5)
    s2 = ex.xgb_best_split(x, g1, h1, lam=1.0, min_child_weight=1.0)
    assert s2["threshold"] == pytest.approx(7.5), \
        "both children need hessian sum >= min_child_weight: at least 8 rows of h = 0.125 on each side"


def test_tinyxgb_squared_loss_without_lambda_is_sklearn_gradient_boosting():
    rng = _rng(26)
    X = rng.uniform(-2, 2, size=(200, 3))
    y = np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.1 * rng.normal(size=200)
    model = ex.TinyXGB(n_rounds=15, eta=0.2, lam=0.0, gamma=0.0, max_depth=2, min_child_weight=0.0,
                       loss="squared").fit(X, y)
    ref = GradientBoostingRegressor(n_estimators=15, learning_rate=0.2, max_depth=2, random_state=0).fit(X, y)
    X_new = rng.uniform(-2, 2, size=(50, 3))
    assert np.allclose(model.predict_margin(X_new), ref.predict(X_new), atol=1e-8), \
        "with h = 1 and lambda = 0, eq. 7 is half the SSE reduction and eq. 5 is the mean residual"
    assert len(model.train_loss_) == 16
    assert model.train_loss_[0] == pytest.approx(np.var(y), rel=1e-12), \
        "train_loss_[0] is mean (y - yhat)^2 at the base margin mean(y), i.e. Var(y) (no factor 1/2)"
    assert model.train_loss_[-1] == pytest.approx(np.mean((y - model.predict_margin(X)) ** 2), rel=1e-10)


def test_tinyxgb_passes_gamma_and_min_child_weight_to_the_splitter():
    x = np.arange(20.0)[:, None]
    y = np.r_[10.0, np.zeros(19)]                           # one big residual at x = 0
    free = ex.TinyXGB(n_rounds=1, eta=1.0, lam=0.0, max_depth=1, min_child_weight=0.0, loss="squared").fit(x, y)
    assert free.trees_[0]["threshold"] == pytest.approx(0.5), "unconstrained, the root isolates x = 0"
    mcw = ex.TinyXGB(n_rounds=1, eta=1.0, lam=0.0, max_depth=1, min_child_weight=5.0, loss="squared").fit(x, y)
    assert mcw.trees_[0]["threshold"] == pytest.approx(4.5), \
        "min_child_weight=5 with h = 1: each child needs 5 rows, so the best valid split is x <= 4.5"
    rng = _rng(33)
    X = rng.normal(size=(200, 2))
    yl = (X[:, 0] > 0).astype(float)
    pruned = ex.TinyXGB(n_rounds=3, eta=0.3, lam=1.0, gamma=1e6, max_depth=3).fit(X, yl)
    assert all("leaf" in t for t in pruned.trees_), "gamma = 1e6 beats every gain: each tree is a single leaf"
    assert "feature" in ex.TinyXGB(n_rounds=1, eta=0.3, lam=1.0, gamma=0.0, max_depth=3).fit(X, yl).trees_[0]


def test_tinyxgb_logistic_loss_is_computed_stably():
    rng = _rng(27)
    X = rng.normal(size=(300, 2))
    y = (X[:, 0] + 0.5 * X[:, 1] + 0.3 * rng.normal(size=300) > 0.3).astype(float)
    model = ex.TinyXGB(n_rounds=1, eta=60.0, lam=1.0, max_depth=2).fit(X, y)   # margins reach about +-100
    m = model.predict_margin(X)
    assert np.abs(m).max() > 40, "test setup: sigmoid(m) rounds to exactly 1.0 for the largest margins here"
    assert np.all(np.isfinite(model.train_loss_)), \
        "log(1 - sigmoid(m)) is log(0) for large m: use log(1 + e^m) - y m via np.logaddexp"
    assert model.train_loss_[-1] == pytest.approx(np.mean(np.logaddexp(0.0, m) - y * m), rel=1e-10)


def test_tinyxgb_logistic_leaf_weights_and_loss():
    rng = _rng(27)
    X = rng.normal(size=(300, 2))
    y = (X[:, 0] + 0.5 * X[:, 1] + 0.3 * rng.normal(size=300) > 0.3).astype(float)
    stump = ex.TinyXGB(n_rounds=1, eta=1.0, lam=2.0, max_depth=1).fit(X, y)
    p0 = y.mean()
    assert stump.base_margin_ == pytest.approx(np.log(p0 / (1 - p0))), "start from the log-odds of the mean"
    tree = stump.trees_[0]
    left = X[:, tree["feature"]] <= tree["threshold"]
    g, h = p0 - y, np.full(300, p0 * (1 - p0))
    for side, rows in (("left", left), ("right", ~left)):
        w = -g[rows].sum() / (h[rows].sum() + 2.0)
        assert tree[side]["leaf"] == pytest.approx(w, rel=1e-10), \
            "leaf weight w* = -G / (H + lambda) (eq. 5), with g = p - y and h = p (1 - p)"
    model = ex.TinyXGB(n_rounds=25, eta=0.3, lam=1.0, max_depth=3).fit(X, y)
    loss = np.array(model.train_loss_)
    assert np.all(np.diff(loss) < 0), "each Newton-boosting round lowers the training log loss"
    assert np.mean((model.predict_margin(X) > 0) == y) > 0.95


@pytest.mark.parametrize("nan_side", ["left", "right"])
def test_tinyxgb_sends_missing_values_the_learned_way(nan_side):
    rng = _rng(28)
    y = np.r_[np.zeros(150), np.ones(150), np.ones(100)]
    x1 = np.r_[rng.uniform(0, 1, 150), rng.uniform(2, 3, 150), np.full(100, np.nan)]
    if nan_side == "left":                                  # class 1 has small x1, so NaN rows belong left
        x1[:300] = 3.0 - x1[:300]
    X = np.column_stack([rng.normal(size=400), x1])         # feature 0 is noise
    model = ex.TinyXGB(n_rounds=5, eta=0.5, max_depth=1).fit(X, y)
    root = model.trees_[0]
    assert root["feature"] == 1 and root["default_left"] is (nan_side == "left")
    assert np.mean((model.predict_margin(X) > 0) == y) == 1.0, \
        "NaN rows must follow default_left at predict time too"


# ---------------------------------------------------------------------------
# Exercise 10: svm_smo
# ---------------------------------------------------------------------------
def _svm_data(seed=29, n=80):
    rng = _rng(seed)
    X = rng.normal(size=(n, 2))
    y = np.where(X[:, 0] ** 2 + X[:, 1] ** 2 + 0.3 * rng.normal(size=n) > 1.2, 1.0, -1.0)
    return X, y


def test_smo_satisfies_the_constraints_and_kkt():
    X, y = _svm_data()
    K, C = sk_rbf(X, X, gamma=0.5), 2.0
    alpha, b = ex.svm_smo(K, y, C=C, tol=1e-6)
    assert alpha.shape == (80,) and isinstance(b, float)
    assert alpha.min() >= -1e-12 and alpha.max() <= C + 1e-12, "box constraint 0 <= alpha <= C"
    assert abs(alpha @ y) < 1e-8, "equality constraint sum alpha_i y_i = 0"
    m = y * (K @ (alpha * y) + b)                            # functional margins y_i f(x_i)
    at0, atC = alpha < 1e-8, alpha > C - 1e-8
    free = ~at0 & ~atC
    assert free.any()
    assert np.all(m[at0] >= 1 - 1e-4), "KKT: alpha_i = 0 => y_i f(x_i) >= 1"
    assert np.all(np.abs(m[free] - 1) <= 1e-4), "KKT: 0 < alpha_i < C => y_i f(x_i) = 1"
    assert np.all(m[atC] <= 1 + 1e-4), "KKT: alpha_i = C => y_i f(x_i) <= 1"


def test_smo_matches_sklearn_svc():
    X, y = _svm_data(30, n=100)
    Xt = _rng(31).normal(size=(40, 2))
    K, Kt = sk_rbf(X, X, gamma=0.7), sk_rbf(Xt, X, gamma=0.7)
    alpha, b = ex.svm_smo(K, y, C=1.5, tol=1e-8)
    ref = SVC(kernel="precomputed", C=1.5, tol=1e-8).fit(K, y)
    assert np.allclose(Kt @ (alpha * y) + b, ref.decision_function(Kt), atol=1e-4), \
        "same decision function f(x) = sum alpha_i y_i K(x_i, x) + b"
    assert set(np.flatnonzero(alpha > 1e-6)) == set(ref.support_), "same support vectors"


def test_smo_hard_margin_linear():
    rng = _rng(32)
    X = np.concatenate([rng.normal(size=(30, 2)) + [2.5, 2.5], rng.normal(size=(30, 2)) - [2.5, 2.5]])
    y = np.r_[np.ones(30), -np.ones(30)]
    alpha, b = ex.svm_smo(X @ X.T, y, C=1e4, tol=1e-8)
    w = (alpha * y) @ X
    ref = SVC(kernel="linear", C=1e4, tol=1e-8).fit(X, y)
    assert np.allclose(w, ref.coef_[0], atol=1e-4) and b == pytest.approx(ref.intercept_[0], abs=1e-4)
    sv = alpha > 1e-6
    assert np.allclose(y[sv] * (X[sv] @ w + b), 1.0, atol=1e-5), "support vectors sit exactly on the margin"


# ---------------------------------------------------------------------------
# Debug drill D1: debug_cv_leakage
# ---------------------------------------------------------------------------
def test_leakage_random_labels_score_near_chance():
    accs = [dbg_cv.cv_accuracy(*dbg_cv.make_data(s)) for s in range(4)]
    assert 0.38 <= np.mean(accs) <= 0.62, \
        f"CV accuracy on coin-flip labels must be about 0.5, got {np.round(accs, 2)}: something saw the test folds"


def test_leakage_fix_keeps_feature_selection():
    noise = [dbg_cv.cv_accuracy(*dbg_cv.make_data(s, n=120), k=10) for s in range(4, 7)]
    assert 0.35 <= np.mean(noise) <= 0.65, f"coin-flip labels with k=10 must also score about 0.5, got {np.round(noise, 2)}"
    accs = [dbg_cv.cv_accuracy(*dbg_cv.make_data(s, n=120, signal=True), k=10) for s in range(3)]
    assert np.mean(accs) >= 0.78, \
        "with 2 informative features out of 2,000 you still need the selection step, inside each fold"


# ---------------------------------------------------------------------------
# Debug drill D2: debug_boosting
# ---------------------------------------------------------------------------
def test_boosting_training_loss_never_increases():
    X, y = dbg_boost.make_data()
    mse = dbg_boost.Boost(n_estimators=60).fit(X, y).train_mse_
    assert np.all(np.diff(mse) <= 1e-12), "with a fresh residual every round the training MSE can't go up"
    assert mse[-1] < 0.1 * np.var(y)


def test_boosting_matches_sklearn_staged_predictions():
    X, y = dbg_boost.make_data(200, seed=1)
    model = dbg_boost.Boost(n_estimators=30, learning_rate=0.1, max_depth=2).fit(X, y)
    ref = GradientBoostingRegressor(n_estimators=30, learning_rate=0.1, max_depth=2, random_state=0).fit(X, y)
    mine, theirs = np.array(list(model.staged_predict(X))), np.array(list(ref.staged_predict(X)))
    assert np.allclose(mine, theirs, atol=1e-8), "each tree must fit y - F at the CURRENT F"
