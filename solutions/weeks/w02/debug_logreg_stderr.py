"""Debug drill D2: Wald confidence intervals for logistic regression.

Setting: a churn model with an intercept and three features. Two of the features are
strongly correlated (think tenure in months and lifetime spend). The code fits the MLE
by Newton's method, takes standard errors from the Hessian of the log-likelihood, and
checks itself by simulation: draw many datasets from known coefficients, fit each one,
and count how often the 95% interval w_j +- 1.96 se_j contains the true w_j.

Symptom: the fitted coefficients agree with scikit-learn's unpenalized fit to 1e-8, and
the intercept and the third feature get their 95% coverage. But the intervals of the two
correlated features contain the truth less than half the time, and the reported
standard errors are about a third of the spread of the estimates across simulations.
Nothing crashes and there are no warnings. Find the one silent bug and fix it.
Run `python weeks/w02/debug_logreg_stderr.py` to see it.
"""
import numpy as np
from scipy.special import expit


def fit_newton(X: np.ndarray, y: np.ndarray, n_iter: int = 25) -> np.ndarray:
    """Unpenalized logistic-regression MLE by Newton's method from w = 0."""
    w = np.zeros(X.shape[1])
    for _ in range(n_iter):
        p = expit(X @ w)
        grad = X.T @ (p - y)
        H = X.T @ (X * (p * (1 - p))[:, None])
        w -= np.linalg.solve(H, grad)
    return w


def wald_se(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Standard errors sqrt(diag(Cov)) with Cov = H^{-1}, H = X^T diag(p(1 - p)) X."""
    p = expit(X @ w)
    H = X.T @ (X * (p * (1 - p))[:, None])
    # The diagonal of the inverse, not the inverse of the diagonal. 1 / diag(H) is the variance
    # you would get if every other coefficient were known; correlated features share
    # information, so their true variance [H^{-1}]_jj is larger (roughly 1 / (1 - rho^2) times).
    cov = np.linalg.solve(H, np.eye(H.shape[0]))
    return np.sqrt(np.diag(cov))


def make_data(n: int, w_true: np.ndarray, rho: float, rng: np.random.Generator):
    """Design [1, x1, x2, x3] with corr(x1, x2) = rho and x3 independent; Bernoulli labels."""
    x1 = rng.standard_normal(n)
    x2 = rho * x1 + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    X = np.column_stack([np.ones(n), x1, x2, x3])
    y = (rng.random(n) < expit(X @ w_true)).astype(float)
    return X, y


def coverage(n_rep: int = 400, n: int = 500, rho: float = 0.95, seed: int = 0):
    """Per-coefficient coverage of the 95% Wald interval, plus the estimates and the SEs."""
    rng = np.random.default_rng(seed)
    w_true = np.array([-0.5, 0.8, -0.4, 0.6])
    W, SE = [], []
    for _ in range(n_rep):
        X, y = make_data(n, w_true, rho, rng)
        w = fit_newton(X, y)
        W.append(w)
        SE.append(wald_se(X, w))
    W, SE = np.array(W), np.array(SE)
    covered = np.abs(W - w_true) <= 1.96 * SE
    return covered.mean(axis=0), W, SE


if __name__ == "__main__":
    cov, W, SE = coverage()
    print("coverage of the 95% intervals:", np.round(cov, 3), "(each should be about 0.95)")
    print("sd of the estimates:          ", np.round(W.std(axis=0), 3))
    print("mean reported standard error: ", np.round(SE.mean(axis=0), 3))
