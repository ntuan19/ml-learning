"""Week 2 exercises: probability, statistics, maximum likelihood.

Implement each function, then grade yourself:

    pytest weeks/w02 -q                 # all tests (exercises + debug drills)
    pytest weeks/w02 -k bh_             # one exercise
    python check.py weeks/w02           # the gate

Rules: NumPy and SciPy only (PyTorch and scikit-learn appear in the tests as references,
not here). Read the docstring first: it states shapes, dtypes, the source equation and the
constraints. The exercises get harder as the numbers go up; 9 and 10 are the hard ones.
Lecture notes: weeks/w02/notes.md. Paper guide: papers/domingos-useful-things.md.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats  # noqa: F401  (scipy.stats.t for Exercise 2)
from scipy.linalg import cho_factor, cho_solve, solve_triangular  # noqa: F401  (Exercises 5, 6, 9)
from scipy.special import expit, ndtr, ndtri  # noqa: F401  (sigmoid, Phi and Phi^{-1})


# ---------------------------------------------------------------------------
# Exercise 1: stable log-sum-exp
# ---------------------------------------------------------------------------
def log_sum_exp(a: np.ndarray, axis: int | None = None, keepdims: bool = False) -> np.ndarray | float:
    """log(sum(exp(a))) along `axis`, without overflow or underflow.

    Args:
        a: float64 array of any shape. Entries may be -inf (log of a zero probability).
        axis: axis to reduce, or None for all entries.
        keepdims: keep the reduced axis with size 1, as np.sum does.
    Returns:
        A Python float when axis is None and keepdims is False, otherwise an array shaped
        like np.sum(a, axis=axis, keepdims=keepdims).
    Constraints:
        Shift by the maximum m: log sum exp(a) = m + log sum exp(a - m). A slice whose
        entries are all -inf must give -inf, with no nan and no RuntimeWarning.
        Don't call scipy.special.logsumexp (the tests compare against it).
    Notes: notes.md §6.3 (why every probabilistic model computes in log space).
    """
    raise NotImplementedError("Exercise 1: log_sum_exp")


# ---------------------------------------------------------------------------
# Exercise 2: Welch's t-test
# ---------------------------------------------------------------------------
def welch_t_test(a: np.ndarray, b: np.ndarray, alternative: str = "two-sided") -> tuple[float, float, float]:
    """Welch's unequal-variance t-test of H0: mean(a) = mean(b).

    Args:
        a: (n_a,) float64 sample, n_a >= 2.
        b: (n_b,) float64 sample, n_b >= 2.
        alternative: "two-sided", "greater" (H1: mean(a) > mean(b)) or "less".
    Returns:
        (t, df, p) as Python floats. t = (mean_a - mean_b) / sqrt(s_a^2/n_a + s_b^2/n_b)
        with the unbiased variances (ddof=1); df is the Welch-Satterthwaite degrees of
        freedom; p comes from Student's t with df degrees of freedom (scipy.stats.t).
    Raises:
        ValueError for any other `alternative`.
    Constraints:
        Don't pool the variances (that is Student's test, wrong when the variances differ),
        and don't call scipy.stats.ttest_ind (the tests compare against it).
    Notes: notes.md §7.2.
    """
    raise NotImplementedError("Exercise 2: welch_t_test")


# ---------------------------------------------------------------------------
# Exercise 3: Benjamini-Hochberg
# ---------------------------------------------------------------------------
def benjamini_hochberg(pvals: np.ndarray, q: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg step-up procedure: rejections and adjusted p-values.

    Sort the m p-values, p_(1) <= ... <= p_(m). Let k* be the LARGEST k with
    p_(k) <= k q / m; reject the k* smallest. Equivalently, the adjusted p-value of
    rank k is min over j >= k of min(1, p_(j) m / j), and you reject when it is <= q.

    Args:
        pvals: (m,) float64 p-values in [0, 1], in any order.
        q: target false discovery rate.
    Returns:
        (reject, adjusted): a (m,) bool array and a (m,) float64 array, both in the
        ORIGINAL order of `pvals`. adjusted is >= pvals, <= 1 and monotone in pvals.
    Constraints:
        Vectorized (np.argsort, np.minimum.accumulate); no Python loop over hypotheses.
        Don't call scipy.stats.false_discovery_control (the tests compare against it).
    Paper: papers/domingos-useful-things.md (multiple testing). Notes: notes.md §7.5.
    """
    raise NotImplementedError("Exercise 3: benjamini_hochberg")


# ---------------------------------------------------------------------------
# Exercise 4: sample size for a two-proportion A/B test
# ---------------------------------------------------------------------------
def sample_size_per_arm(p0: float, p1: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users per arm for a two-sided two-proportion z-test (normal approximation).

    With pbar = (p0 + p1) / 2,

        n = ceil( (z_{1-alpha/2} sqrt(2 pbar (1 - pbar)) + z_{power} sqrt(p0 q0 + p1 q1))^2
                  / (p1 - p0)^2 ),   q = 1 - p,

    where z_u = Phi^{-1}(u). The first term is the spread of the difference under H0
    (pooled rate), the second its spread under H1 (notes.md §7.4 derives it).

    Args:
        p0: baseline conversion rate, 0 < p0 < 1.
        p1: rate you want to detect, 0 < p1 < 1, p1 != p0.
        alpha: two-sided significance level.
        power: probability of rejecting H0 when the true rates are (p0, p1).
    Returns:
        n per arm as a Python int.
    Raises:
        ValueError if a rate is outside (0, 1) or p0 == p1.
    Notes: notes.md §7.4. Build part B checks your n by simulation.
    """
    raise NotImplementedError("Exercise 4: sample_size_per_arm")


# ---------------------------------------------------------------------------
# Exercise 5: multivariate normal log-density via Cholesky
# ---------------------------------------------------------------------------
def mvn_logpdf(X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray | float:
    """log N(x; mean, cov) for each row of X, via the Cholesky factor of cov.

        log N(x; mu, S) = -1/2 [ d log(2 pi) + log det S + (x - mu)^T S^{-1} (x - mu) ]

    Args:
        X: (n, d) float64 points, or a single (d,) point.
        mean: (d,) float64.
        cov: (d, d) symmetric positive-definite float64.
    Returns:
        (n,) float64 log-densities, or a Python float for a single (d,) point.
    Raises:
        np.linalg.LinAlgError if cov is not positive definite (np.linalg.cholesky does this).
    Constraints:
        Factor S = L L^T once. Get log det S = 2 sum(log diag L) and the Mahalanobis term
        from a triangular solve z = L^{-1}(x - mu). Never call det() or inv(): at d = 400,
        det(S) underflows to 0.0 in float64 while log det S is a perfectly ordinary number.
    Paper: papers/domingos-useful-things.md (the Gaussian "shell"). Notes: notes.md §2.
    """
    raise NotImplementedError("Exercise 5: mvn_logpdf")


# ---------------------------------------------------------------------------
# Exercise 6: Gaussian discriminant analysis (CS229 notes section 4.1)
# ---------------------------------------------------------------------------
def gda_fit(X: np.ndarray, y: np.ndarray) -> dict:
    """Maximum-likelihood GDA with a shared covariance, plus its logistic form.

    Model: y ~ Bernoulli(phi), x | y=k ~ N(mu_k, Sigma) with ONE Sigma for both classes.
    The MLE (CS229 notes §4.1.2) is phi = mean(y), mu_k = mean of the x with y = k, and
    Sigma = (1/n) sum_i (x_i - mu_{y_i})(x_i - mu_{y_i})^T. The posterior is then exactly
    logistic: p(y=1 | x) = sigmoid(theta . x + theta0) with

        theta  = Sigma^{-1} (mu1 - mu0)
        theta0 = -1/2 (mu1^T Sigma^{-1} mu1 - mu0^T Sigma^{-1} mu0) + log(phi / (1 - phi)).

    Args:
        X: (n, d) float64 features.
        y: (n,) labels in {0, 1}, both classes present.
    Returns:
        dict with "phi" (float), "mu0" (d,), "mu1" (d,), "Sigma" (d, d), "theta" (d,)
        and "theta0" (float).
    Constraints:
        Divide by n (the MLE), not n - 2 (the unbiased estimate). Use a Cholesky solve
        (scipy.linalg.cho_factor / cho_solve) for Sigma^{-1} v, never inv(Sigma).
    Notes: notes.md §6.1 derives theta and theta0.
    """
    raise NotImplementedError("Exercise 6: gda_fit")


# ---------------------------------------------------------------------------
# Exercise 7: multinomial naive Bayes with Laplace (Dirichlet MAP) smoothing
# ---------------------------------------------------------------------------
class MultinomialNB:
    """Multinomial-event-model naive Bayes for count features (CS229 notes §4.2.2).

    fit(X, y) with X an (n, V) array of nonnegative counts (word counts) estimates
        class_log_prior_[k]     = log( n_k / n )                       (n_k documents in class k)
        feature_log_prob_[k, j] = log( (N_kj + alpha) / (N_k + alpha V) )
    where N_kj is the total count of word j over the class-k documents and N_k = sum_j N_kj.
    alpha = 1 is Laplace smoothing: the MAP estimate under a Dirichlet(alpha + 1) prior,
    or the posterior mean under Dirichlet(alpha) (notes.md §4.2).

    Attributes after fit:
        classes_: (K,) sorted unique labels (any type np.unique accepts).
        class_log_prior_: (K,) float64.
        feature_log_prob_: (K, V) float64; each row is a log-distribution over the V words.
    Methods:
        predict_log_proba(X) -> (n, K) float64 log p(y = k | x); each row log-sums to 0.
        predict(X) -> (n,) labels from classes_.
    Constraints:
        __init__ raises ValueError unless alpha > 0. Compute the joint log-likelihood
        X @ feature_log_prob_.T + class_log_prior_ and normalize it with your log_sum_exp:
        for a 5,000-word document every exp() underflows to 0.0.
    Notes: notes.md §6.2. Code reading: sklearn/naive_bayes.py.
    """

    def __init__(self, alpha: float = 1.0):
        raise NotImplementedError("Exercise 7: MultinomialNB.__init__")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultinomialNB":
        raise NotImplementedError("Exercise 7: MultinomialNB.fit")

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Exercise 7: MultinomialNB.predict_log_proba")

    def predict(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Exercise 7: MultinomialNB.predict")


# ---------------------------------------------------------------------------
# Exercise 8: logistic regression negative log-likelihood, gradient, Hessian
# ---------------------------------------------------------------------------
def logistic_nll(
    w: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float = 0.0
) -> tuple[float, np.ndarray, np.ndarray]:
    """Summed logistic NLL with an L2 penalty, its gradient and its Hessian.

    With z = X w and sigma the sigmoid,

        L(w)    = sum_i [ log(1 + exp(z_i)) - y_i z_i ] + (lam / 2) ||w||^2
        grad    = X^T (sigma(z) - y) + lam w
        Hessian = X^T diag(sigma(z)(1 - sigma(z))) X + lam I

    This is the SUM over examples, not the mean, so that the Hessian at the MLE is the
    observed Fisher information and its inverse is the covariance of w (Exercise 9).

    Args:
        w: (d,) float64. X: (n, d) float64 (include a column of ones for an intercept).
        y: (n,) float64 labels in {0, 1}. lam: L2 strength (the intercept is penalized too).
    Returns:
        (loss, grad, hess): a Python float, a (d,) array and a (d, d) array.
    Constraints:
        Finite at |z| = 800: use np.logaddexp(0, z) for log(1 + e^z) and
        scipy.special.expit for the sigmoid. Never take log(sigmoid(z)).
    Notes: notes.md §5.2 derives all three.
    """
    raise NotImplementedError("Exercise 8: logistic_nll")


# ---------------------------------------------------------------------------
# Exercise 9: Newton's method (IRLS) with Wald standard errors
# ---------------------------------------------------------------------------
def fit_logistic_newton(
    X: np.ndarray, y: np.ndarray, lam: float = 0.0, tol: float = 1e-10, max_iter: int = 50
) -> tuple[np.ndarray, np.ndarray, int]:
    """Logistic regression by Newton's method from w = 0, with standard errors.

    Iterate w <- w - H^{-1} g with (loss, g, H) = logistic_nll(w, X, y, lam), solving
    H step = g by Cholesky, until max|g| <= tol at the new w. Then report the Wald standard
    errors se_j = sqrt( [H^{-1}]_{jj} ), with H the Hessian of the SUMMED loss at the
    solution (for lam = 0, the observed Fisher information). w_j +- 1.96 se_j is the 95%
    Wald interval of the build.

    Args:
        X: (n, d) float64 design (a column of ones for an intercept). y: (n,) in {0, 1}.
        lam: L2 strength, as in logistic_nll. tol: gradient tolerance. max_iter: step cap.
    Returns:
        (w, se, n_iter): two (d,) float64 arrays and the number of Newton steps taken.
    Raises:
        RuntimeError if max|g| > tol after max_iter steps, or if the Hessian stops being
        positive definite, or if lam == 0 and the data are perfectly separated (every fitted
        probability within 1e-6 of its 0/1 label). Then no MLE exists: the gradient still
        goes to zero, but only because w runs off to infinity.
    Constraints:
        The diagonal of the inverse, not the inverse of the diagonal: 1 / sqrt(diag(H))
        ignores correlation between features and gives standard errors that are too small.
    Notes: notes.md §3.3 (Fisher information) and §5.3 (Newton = IRLS).
    """
    raise NotImplementedError("Exercise 9: fit_logistic_newton")


# ---------------------------------------------------------------------------
# Exercise 10: bootstrap confidence intervals, percentile and BCa (Efron 1979; 1987)
# ---------------------------------------------------------------------------
def bootstrap_ci(
    x: np.ndarray,
    statistic: Callable[..., np.ndarray],
    n_boot: int = 10_000,
    level: float = 0.95,
    method: str = "percentile",
    seed: int = 0,
) -> tuple[float, float]:
    """Nonparametric bootstrap confidence interval for statistic(x).

    Draw ALL resamples at once, in exactly this way (the tests rely on it):
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))       # row b is resample b
        theta_b = statistic(x[idx], axis=-1)              # (n_boot,) replicates
    With a = (1 - level) / 2, the interval is np.quantile(theta_b, [q_lo, q_hi]) where
      - "percentile": q_lo = a, q_hi = 1 - a.
      - "bca" (bias-corrected and accelerated, Efron 1987):
            z0 = Phi^{-1}( (#{theta_b < theta_hat} + #{theta_b <= theta_hat}) / (2 n_boot) )
                 (ties count half), theta_hat = statistic(x, axis=-1);
            acc = sum(d^3) / (6 (sum(d^2))^{3/2}), d_i = mean(theta_jack) - theta_jack_i,
                 theta_jack_i = the statistic with point i left out (the jackknife);
            q = Phi( z0 + (z0 + z) / (1 - acc (z0 + z)) ) for z = Phi^{-1}(a) and Phi^{-1}(1 - a).

    Args:
        x: (n,) float64 sample.
        statistic: vectorized function like np.mean or np.median that accepts `axis=-1`.
        n_boot: number of resamples. level: confidence level. method: "percentile" or "bca".
        seed: seed for np.random.default_rng.
    Returns:
        (lo, hi) as Python floats.
    Raises:
        ValueError for any other method.
    Constraints:
        No Python loop over the n_boot resamples. Don't call scipy.stats.bootstrap (the tests
        compare against it; it draws its resamples exactly as above).
    Paper: Efron (1979), skim card in the README. Notes: notes.md §8.
    """
    raise NotImplementedError("Exercise 10: bootstrap_ci")
