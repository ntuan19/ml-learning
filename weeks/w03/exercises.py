"""Week 3 exercises: classical ML.

Implement each function, then grade yourself:

    pytest weeks/w03 -q              # all tests (exercises + debug drills)
    pytest weeks/w03 -k xgb          # one exercise
    python check.py weeks/w03        # the gate

Rules: NumPy and SciPy only (scikit-learn appears in the tests as a reference,
not here). Read the docstring first: it states shapes, dtypes, the source
equation and the constraints. The exercises get harder as the numbers go up.
Lecture notes: weeks/w03/notes.md. Paper guides: papers/xgboost.md,
papers/double-descent.md.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular  # noqa: F401  (Exercise 7)
from scipy.special import logsumexp  # noqa: F401  (Exercise 7)
from scipy.stats import rankdata  # noqa: F401  (Exercise 1)


# ---------------------------------------------------------------------------
# Exercise 1: ROC AUC from ranks
# ---------------------------------------------------------------------------
def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve, computed as the Mann-Whitney U statistic.

    AUC = P(score of a random positive > score of a random negative)
          + 0.5 * P(the two scores are tied).
    Args:
        scores: (n,) float, higher = more likely positive.
        labels: (n,) of 0/1 or bool, with at least one of each.
    Returns:
        Python float in [0, 1].
    Constraints:
        O(n log n): rank the scores once (average ranks for ties, as
        scipy.stats.rankdata does) and use
        U = (sum of the positives' ranks) - n_pos (n_pos + 1) / 2,  AUC = U / (n_pos n_neg).
        No n_pos x n_neg comparison matrix. Raise ValueError if a class is missing.
    Notes: notes.md §8.
    """
    raise NotImplementedError("Exercise 1: roc_auc")


# ---------------------------------------------------------------------------
# Exercise 2: out-of-fold target encoding
# ---------------------------------------------------------------------------
def oof_target_encode(categories: np.ndarray, y: np.ndarray, folds: np.ndarray,
                      smooth: float = 10.0) -> np.ndarray:
    """Encode a categorical column by the smoothed mean target, out of fold.

    For a row in fold k, use only the rows NOT in fold k ("the training part"):
        enc = (n_c * mean_c + smooth * mu) / (n_c + smooth)
    where n_c and mean_c are the count and mean target of the row's category in
    the training part, and mu is the mean target of the whole training part.
    A category absent from the training part gets mu. (This is the m-estimate
    that sklearn.preprocessing.TargetEncoder uses for a continuous target.)
    Args:
        categories: (n,) array of hashable labels (ints or strings).
        y: (n,) float target.
        folds: (n,) int fold id of each row, values 0..K-1, K >= 2.
        smooth: m >= 0. With m = 0 it is the plain per-category mean.
    Returns:
        (n,) float64. A row's own target never affects its own encoding.
    Constraints:
        Loop over folds, not rows; per-category sums with np.unique(...,
        return_inverse=True) and np.bincount.
    Notes: notes.md §8 (leakage).
    """
    raise NotImplementedError("Exercise 2: oof_target_encode")


# ---------------------------------------------------------------------------
# Exercise 3: the bias-variance decomposition of ridge regression, exactly
# ---------------------------------------------------------------------------
def ridge_bias_variance(X: np.ndarray, f_train: np.ndarray, X0: np.ndarray, f0: np.ndarray,
                        sigma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Squared bias and variance of ridge predictions at test points, in closed form.

    Fixed design: training inputs X, labels y = f_train + eps with eps ~ N(0, sigma^2 I).
    Ridge without intercept: w = (X^T X + lam I)^{-1} X^T y, prediction at x0 is x0 . w.
    Over the noise in y:
        bias(x0)^2 = (E[x0 . w] - f(x0))^2,   var(x0) = Var[x0 . w],
    and the expected squared error against a fresh label at x0 is bias^2 + var + sigma^2.
    Args:
        X: (n, d) float64. f_train: (n,) true f at the rows of X.
        X0: (m, d) test inputs. f0: (m,) true f at X0.
        sigma: noise std >= 0. lam: ridge penalty >= 0 (lam = 0 needs full column rank).
    Returns:
        (bias_sq, var), each (m,) float64.
    Constraints:
        Closed form, no simulation: write the prediction as S y with the (m, n)
        smoother S = X0 (X^T X + lam I)^{-1} X^T (np.linalg.solve, not inv).
    Notes: notes.md §2.
    """
    raise NotImplementedError("Exercise 3: ridge_bias_variance")


# ---------------------------------------------------------------------------
# Exercise 4: the best regression-tree split in O(n log n)
# ---------------------------------------------------------------------------
def best_split_sse(x: np.ndarray, y: np.ndarray, min_samples_leaf: int = 1) -> tuple[float, float]:
    """The CART split of one feature that most reduces the sum of squared errors.

    A split at threshold t sends x <= t left and x > t right. Its gain is
        SSE(parent) - SSE(left) - SSE(right),  SSE(S) = sum_{i in S} (y_i - mean_S)^2.
    Candidate thresholds are midpoints between consecutive DISTINCT sorted x values
    (as scikit-learn does), and each side needs >= min_samples_leaf points.
    Args:
        x: (n,) float feature. y: (n,) float target.
    Returns:
        (threshold, gain). On ties, the smallest threshold. (nan, 0.0) if no valid split.
    Constraints:
        O(n log n): sort once; then cumulative sums of y give every left/right
        SSE at once, because SSE(S) = sum y^2 - (sum y)^2 / |S| and the sum y^2
        terms cancel in the gain. No Python loop over split positions. The gain
        doesn't change if you shift y, so center y first: with y ~ 1e8 the
        uncentered sums lose every digit of the gain to cancellation.
    Notes: notes.md §5.
    """
    raise NotImplementedError("Exercise 4: best_split_sse")


# ---------------------------------------------------------------------------
# Exercise 5: k-means++ seeding and Lloyd's algorithm
# ---------------------------------------------------------------------------
def kmeans_pp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ seeding (Arthur and Vassilvitskii 2007): indices of k starting centers.

    The first center is a uniformly random row. Each next center is row i with
    probability D(i)^2 / sum_j D(j)^2, where D(i) is the distance from row i to
    the nearest center chosen so far.
    Args:
        X: (n, d) float64. k: 1 <= k <= n (assume at least k distinct rows).
        rng: draw with rng.integers and rng.choice(n, p=...) only.
    Returns:
        (k,) int64 array of distinct row indices, in the order chosen.
    Notes: notes.md §6.
    """
    raise NotImplementedError("Exercise 5: kmeans_pp_init")


def lloyd(X: np.ndarray, centers: np.ndarray, max_iter: int = 300
          ) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Lloyd's algorithm for k-means, from the given starting centers.

    Repeat: assign every row to its nearest center (ties: the lowest index), then
    move each center to the mean of its rows. Stop when no assignment changes or
    after max_iter assignment steps. A cluster that ends up empty keeps its center.
    Args:
        X: (n, d) float64. centers: (k, d) float64 starting centers (not modified).
    Returns:
        (centers, labels, inertia): final (k, d) centers, (n,) int labels from
        the last assignment, and the inertia sum_i ||x_i - c_{label_i}||^2
        measured after every assignment step (the centers used for that step).
    Constraints:
        Vectorized distances ||x||^2 - 2 x.c + ||c||^2 (no Python loop over rows);
        np.add.at or a one-hot matrix product for the means.
    Notes: notes.md §6.
    """
    raise NotImplementedError("Exercise 5: lloyd")


# ---------------------------------------------------------------------------
# Exercise 6: kernel ridge regression and its leave-one-out shortcut
# ---------------------------------------------------------------------------
def rbf_kernel(X: np.ndarray, Z: np.ndarray, gamma: float) -> np.ndarray:
    """Gaussian (RBF) kernel matrix K[i, j] = exp(-gamma ||X_i - Z_j||^2).

    Args: X (n, d), Z (m, d) float64, gamma > 0.
    Returns: (n, m) float64.
    Constraints: no Python loops; use ||x||^2 + ||z||^2 - 2 x.z and clip tiny
    negative distances (from rounding) to 0.
    Notes: notes.md §3.
    """
    raise NotImplementedError("Exercise 6: rbf_kernel")


def kernel_ridge_loo(K: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Fit kernel ridge regression and return its exact leave-one-out residuals.

    Model f(x) = sum_j alpha_j k(x_j, x), fit by minimizing
    ||y - K alpha||^2 + lam alpha^T K alpha, so alpha = (K + lam I)^{-1} y.
    Training predictions are H y with the hat matrix H = K (K + lam I)^{-1}, and
    the leave-one-out residual of point i (refit without it, predict it) is
        y_i - f^{(-i)}(x_i) = (y_i - (H y)_i) / (1 - H_ii)
    with no refitting.
    Args:
        K: (n, n) symmetric positive semidefinite kernel matrix. y: (n,). lam > 0.
    Returns:
        (alpha, loo_residuals), each (n,) float64.
    Constraints:
        One eigendecomposition K = U diag(s) U^T (np.linalg.eigh), which gives
        alpha, H y and diag(H) for any lam; no n refits and no explicit inverse.
    Notes: notes.md §3.
    """
    raise NotImplementedError("Exercise 6: kernel_ridge_loo")


# ---------------------------------------------------------------------------
# Exercise 7: Gaussian mixture by EM, in log space
# ---------------------------------------------------------------------------
def gmm_em(X: np.ndarray, weights: np.ndarray, means: np.ndarray, covs: np.ndarray,
           n_iter: int = 20, reg_covar: float = 1e-6) -> dict:
    """Fit a full-covariance Gaussian mixture by EM from the given starting point.

    Each iteration is one E-step then one M-step:
        E: log r_ik = log pi_k + log N(x_i | mu_k, Sigma_k) - logsumexp_k(same)
        M: N_k = sum_i r_ik, pi_k = N_k / n, mu_k = sum_i r_ik x_i / N_k,
           Sigma_k = sum_i r_ik (x_i - mu_k)(x_i - mu_k)^T / N_k + reg_covar I
    (CS229 main notes §11.1; Bishop PRML §9.2.2).
    Args:
        X: (n, d). weights: (K,) summing to 1. means: (K, d). covs: (K, d, d) SPD.
        n_iter: number of E+M iterations (no early stopping).
    Returns:
        dict with "weights" (K,), "means" (K, d), "covs" (K, d, d) after the last
        M-step, and "log_likelihood": list of n_iter floats, the MEAN per-sample
        log-likelihood (1/n) sum_i log sum_k pi_k N(x_i | mu_k, Sigma_k) computed in
        each E-step (so entry t uses the parameters before M-step t). It never
        decreases.
    Constraints:
        Work in log space: log N via a Cholesky factor (log det = 2 sum log diag L),
        responsibilities via logsumexp. It must stay finite when every point is
        1,000 standard deviations from every mean, where exp(log N) underflows to 0.
    Notes: notes.md §7. You wrote log_sum_exp and mvn_logpdf in Week 2.
    """
    raise NotImplementedError("Exercise 7: gmm_em")


# ---------------------------------------------------------------------------
# Exercise 8: double descent with random ReLU features
# ---------------------------------------------------------------------------
def relu_features(X: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Random ReLU features phi_k(x) = max(<v_k, x>, 0) (Belkin et al. 2019, §2 and App. C.2).

    Args: X (n, d), V (N, d). Returns: (n, N) float64.
    """
    raise NotImplementedError("Exercise 8: relu_features")


def min_norm_fit(Phi: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares with the minimum-norm tie-break: a = pinv(Phi) y.

    If N <= n (and Phi has full column rank) this is the ordinary least-squares
    fit. If N > n it is the interpolant Phi a = y with the smallest ||a||_2,
    which is what gradient descent from a = 0 converges to.
    Args: Phi (n, N), y (n,). Returns: (N,) float64.
    Constraints: one SVD (np.linalg.lstsq or pinv); never the normal equations,
    which are singular when N > n.
    """
    raise NotImplementedError("Exercise 8: min_norm_fit")


def double_descent_curve(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray,
                         n_features: list[int], rng: np.random.Generator
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Test MSE and coefficient norm of min-norm random-ReLU regression as N grows.

    Draw ONE matrix V = rng.normal(size=(max(n_features), d)) and scale each row to
    unit length (so v_k is uniform on the sphere), then for each N in n_features
    use the first N rows: Phi = relu_features(X_tr, V[:N]), a = min_norm_fit(Phi, y_tr).
    Returns:
        (test_mse, coef_norm), each (len(n_features),) float64, where test_mse is
        mean((relu_features(X_te, V[:N]) @ a - y_te)^2) and coef_norm is ||a||_2.
        Expect a peak at N = n = len(y_tr), the interpolation threshold.
    Paper: papers/double-descent.md
    """
    raise NotImplementedError("Exercise 8: double_descent_curve")


# ---------------------------------------------------------------------------
# Exercise 9: XGBoost split finding (Algorithms 1 and 3) and second-order boosting
# ---------------------------------------------------------------------------
def xgb_best_split(X: np.ndarray, g: np.ndarray, h: np.ndarray, lam: float = 1.0,
                   gamma: float = 0.0, min_child_weight: float = 1.0) -> dict | None:
    """Exact greedy split with a learned default direction for missing values.

    Gain of sending instance sets I_L, I_R to two children (Chen and Guestrin
    2016, eq. 7), with G = sum of g and H = sum of h over a set:
        gain = 1/2 [G_L^2/(H_L+lam) + G_R^2/(H_R+lam) - (G_L+G_R)^2/(H_L+H_R+lam)] - gamma
    For every feature, sort the non-missing values and scan the thresholds
    between consecutive distinct values (Algorithm 1). Rows where the feature is
    NaN go all left or all right: try both and keep the better (Algorithm 3).
    A candidate is valid only if H_L >= min_child_weight and H_R >= min_child_weight.
    Args:
        X: (n, d) float64, may contain NaN. g, h: (n,) gradients and hessians (h > 0).
    Returns:
        None if no valid candidate has gain > 0. Otherwise a dict with
        "feature" (int), "threshold" (float, midpoint; non-missing x <= threshold
        goes left), "gain" (float, eq. 7 including -gamma) and "default_left"
        (bool, where the NaN rows go). Ties keep the first candidate found
        scanning features in order, NaN-right before NaN-left, and thresholds
        from small to large (so default_left=False when a feature has no NaN).
    Constraints:
        Per feature, one sort and cumulative sums (no Python loop over thresholds).
    Paper: papers/xgboost.md
    """
    raise NotImplementedError("Exercise 9: xgb_best_split")


class TinyXGB:
    """Second-order gradient tree boosting (Chen and Guestrin 2016, §2), from scratch.

    Each round t computes g_i = dl/dyhat and h_i = d^2l/dyhat^2 at the current
    margins, grows one tree with xgb_best_split (depth <= max_depth, a node
    becomes a leaf when no split has positive gain), sets every leaf to the
    optimal weight w* = -G/(H + lam) (eq. 5) and adds eta * tree(x) (shrinkage, §2.3).
        loss="squared":  l = 1/2 (y - yhat)^2, g = yhat - y, h = 1; base margin = mean(y)
        loss="logistic": y in {0, 1}, p = sigmoid(yhat), g = p - y, h = p (1 - p);
                         base margin = log(ybar / (1 - ybar))
    Attributes after fit:
        base_margin_ (float), trees_ (list of nested dicts, see below) and
        train_loss_ (list of n_rounds + 1 floats: the mean training loss before
        round 1 and after every round; mean (y - yhat)^2 for "squared" (no 1/2), mean
        log loss for "logistic", computed stably as log(1 + e^yhat) - y yhat with
        np.logaddexp, because sigmoid(yhat) rounds to exactly 1.0 once yhat > 37).
    A tree is {"leaf": w} or {"feature": j, "threshold": t, "default_left": b,
    "left": subtree, "right": subtree}; NaN values follow default_left.
    Add private helper methods as you like (gradients, growing a tree, predicting one tree).
    Paper: papers/xgboost.md
    """

    def __init__(self, n_rounds: int = 50, eta: float = 0.3, lam: float = 1.0, gamma: float = 0.0,
                 max_depth: int = 3, min_child_weight: float = 1.0, loss: str = "logistic"):
        self.n_rounds, self.eta, self.lam, self.gamma = n_rounds, eta, lam, gamma
        self.max_depth, self.min_child_weight, self.loss = max_depth, min_child_weight, loss

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TinyXGB":
        """X: (n, d) float64 (NaN allowed). y: (n,) float (0/1 for logistic). Returns self."""
        raise NotImplementedError("Exercise 9: TinyXGB.fit")

    def predict_margin(self, X: np.ndarray) -> np.ndarray:
        """(n,) float64: base_margin_ + eta * sum of tree outputs (log-odds for logistic)."""
        raise NotImplementedError("Exercise 9: TinyXGB.predict_margin")


# ---------------------------------------------------------------------------
# Exercise 10: the soft-margin SVM dual by SMO
# ---------------------------------------------------------------------------
def svm_smo(K: np.ndarray, y: np.ndarray, C: float = 1.0, tol: float = 1e-6,
            max_iter: int = 100_000) -> tuple[np.ndarray, float]:
    """Solve the soft-margin SVM dual with sequential minimal optimization (SMO).

    Dual (CS229 main notes §6.6-6.8):
        max_alpha  sum_i alpha_i - 1/2 sum_ij alpha_i alpha_j y_i y_j K_ij
        s.t.       0 <= alpha_i <= C,  sum_i alpha_i y_i = 0.
    SMO changes two multipliers at a time, keeping sum alpha_i y_i = 0, and solves
    that 2-variable problem in closed form (then clips it to the box). Pick the
    pair by "maximal violation" (Keerthi et al. 2001; LIBSVM's first-order rule):
    with f_t = sum_s alpha_s y_s K_st (no intercept) and the gradient
    grad_t = y_t f_t - 1 of the minimization form, i maximizes
    -y_t grad_t over {t: alpha_t < C, y_t = +1} U {t: alpha_t > 0, y_t = -1}, j minimizes
    it over {t: alpha_t < C, y_t = -1} U {t: alpha_t > 0, y_t = +1}; stop when
    max - min < tol (the KKT conditions hold to tol).
    Decision function: f(x) = sum_i alpha_i y_i K(x_i, x) + b, with b the average
    of y_t - sum_i alpha_i y_i K_it over free vectors (0 < alpha_t < C).
    Args:
        K: (n, n) kernel matrix (PSD). y: (n,) labels in {-1, +1}. C > 0.
    Returns:
        (alpha, b): (n,) float64 multipliers and the float intercept.
    Notes: notes.md §4.
    """
    raise NotImplementedError("Exercise 10: svm_smo")
