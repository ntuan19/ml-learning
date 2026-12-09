"""Week 3 exercises: classical ML. Reference solutions.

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
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from scipy.stats import rankdata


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
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    pos = np.asarray(labels).reshape(-1).astype(bool)
    n_pos = int(pos.sum())
    n_neg = pos.size - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("roc_auc needs at least one positive and one negative")
    ranks = rankdata(scores)                     # 1-based, ties get the average rank
    u = ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0  # pairs (pos, neg) with pos ranked above
    return float(u / (n_pos * n_neg))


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
    _, codes = np.unique(np.asarray(categories), return_inverse=True)
    codes = codes.reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    folds = np.asarray(folds).reshape(-1)
    n_cat = codes.max() + 1
    out = np.empty_like(y)
    for k in np.unique(folds):
        held, train = folds == k, folds != k
        cnt = np.bincount(codes[train], minlength=n_cat).astype(np.float64)
        tot = np.bincount(codes[train], weights=y[train], minlength=n_cat)
        mu = y[train].mean()
        c = codes[held]
        denom = cnt[c] + smooth
        with np.errstate(invalid="ignore", divide="ignore"):
            enc = (tot[c] + smooth * mu) / denom          # n_c * mean_c = sum of the targets
        out[held] = np.where(denom > 0, enc, mu)          # unseen category with smooth = 0
    return out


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
    X, X0 = np.asarray(X, dtype=np.float64), np.asarray(X0, dtype=np.float64)
    d = X.shape[1]
    A = X.T @ X + lam * np.eye(d)
    S = np.linalg.solve(A, X0.T).T @ X.T          # (m, n): prediction = S @ y (A is symmetric)
    bias_sq = (S @ np.asarray(f_train, dtype=np.float64) - np.asarray(f0, dtype=np.float64)) ** 2
    var = sigma ** 2 * np.sum(S * S, axis=1)      # Var[S y] = sigma^2 * row norms of S, squared
    return bias_sq, var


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
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = x.size
    order = np.argsort(x, kind="stable")
    xs = x[order]
    ys = y[order] - y.mean()                       # shift-invariant gain; centering avoids cancellation
    c1 = np.cumsum(ys)
    n_left = np.arange(1, n)                       # candidate i: left = the first i sorted points
    s_left = c1[:-1]
    s_right = c1[-1] - s_left
    n_right = n - n_left
    # gain = SSE(parent) - SSE(L) - SSE(R) = s_L^2/n_L + s_R^2/n_R - s^2/n  (sum of y^2 cancels)
    gain = s_left ** 2 / n_left + s_right ** 2 / n_right - c1[-1] ** 2 / n
    valid = (xs[1:] > xs[:-1]) & (n_left >= min_samples_leaf) & (n_right >= min_samples_leaf)
    if not valid.any():
        return float("nan"), 0.0
    gain = np.where(valid, gain, -np.inf)
    i = int(np.argmax(gain))                       # first maximum = smallest threshold
    return float((xs[i] + xs[i + 1]) / 2.0), float(max(gain[i], 0.0))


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
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    idx = [int(rng.integers(n))]
    d2 = np.sum((X - X[idx[0]]) ** 2, axis=1)
    for _ in range(1, k):
        nxt = int(rng.choice(n, p=d2 / d2.sum()))   # D^2 sampling; chosen rows have D = 0
        idx.append(nxt)
        d2 = np.minimum(d2, np.sum((X - X[nxt]) ** 2, axis=1))
    return np.array(idx, dtype=np.int64)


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
    X = np.asarray(X, dtype=np.float64)
    C = np.array(centers, dtype=np.float64, copy=True)
    k = C.shape[0]
    labels = np.full(X.shape[0], -1)
    inertia: list[float] = []
    x2 = np.sum(X * X, axis=1)
    for _ in range(max_iter):
        d2 = np.maximum(x2[:, None] - 2.0 * X @ C.T + np.sum(C * C, axis=1)[None, :], 0.0)
        new = np.argmin(d2, axis=1)                  # argmin returns the first minimum
        inertia.append(float(d2[np.arange(X.shape[0]), new].sum()))
        if np.array_equal(new, labels):
            break
        labels = new
        counts = np.bincount(labels, minlength=k)
        sums = np.zeros_like(C)
        np.add.at(sums, labels, X)
        full = counts > 0                             # empty clusters keep their old center
        C[full] = sums[full] / counts[full, None]
    return C, labels, inertia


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
    X, Z = np.asarray(X, dtype=np.float64), np.asarray(Z, dtype=np.float64)
    d2 = np.sum(X * X, axis=1)[:, None] + np.sum(Z * Z, axis=1)[None, :] - 2.0 * X @ Z.T
    return np.exp(-gamma * np.maximum(d2, 0.0))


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
    K = np.asarray(K, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    s, U = np.linalg.eigh(K)
    s = np.maximum(s, 0.0)                         # clip rounding noise in a PSD matrix
    Uty = U.T @ y
    alpha = U @ (Uty / (s + lam))
    shrink = s / (s + lam)                         # H = U diag(s / (s + lam)) U^T
    fitted = U @ (shrink * Uty)
    h_diag = np.einsum("ij,j,ij->i", U, shrink, U)
    return alpha, (y - fitted) / (1.0 - h_diag)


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
    X = np.asarray(X, dtype=np.float64)
    w = np.array(weights, dtype=np.float64, copy=True)
    mu = np.array(means, dtype=np.float64, copy=True)
    S = np.array(covs, dtype=np.float64, copy=True)
    n, d = X.shape
    K = w.shape[0]
    ll_hist: list[float] = []
    for _ in range(n_iter):
        # E-step: log pi_k + log N(x_i | mu_k, Sigma_k), shape (n, K)
        log_p = np.empty((n, K))
        for k in range(K):
            L = np.linalg.cholesky(S[k])
            z = solve_triangular(L, (X - mu[k]).T, lower=True)    # L z = x - mu, so ||z||^2 = Mahalanobis^2
            log_det = 2.0 * np.sum(np.log(np.diag(L)))
            log_p[:, k] = np.log(w[k]) - 0.5 * (d * np.log(2 * np.pi) + log_det + np.sum(z * z, axis=0))
        log_norm = logsumexp(log_p, axis=1)                        # log p(x_i), stable
        ll_hist.append(float(log_norm.mean()))
        r = np.exp(log_p - log_norm[:, None])                      # responsibilities, rows sum to 1
        # M-step
        Nk = r.sum(axis=0)
        w = Nk / n
        mu = (r.T @ X) / Nk[:, None]
        for k in range(K):
            D = X - mu[k]
            S[k] = (r[:, k, None] * D).T @ D / Nk[k] + reg_covar * np.eye(d)
    return {"weights": w, "means": mu, "covs": S, "log_likelihood": ll_hist}


# ---------------------------------------------------------------------------
# Exercise 8: double descent with random ReLU features
# ---------------------------------------------------------------------------
def relu_features(X: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Random ReLU features phi_k(x) = max(<v_k, x>, 0) (Belkin et al. 2019, §2 and App. C.2).

    Args: X (n, d), V (N, d). Returns: (n, N) float64.
    """
    return np.maximum(np.asarray(X, dtype=np.float64) @ np.asarray(V, dtype=np.float64).T, 0.0)


def min_norm_fit(Phi: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares with the minimum-norm tie-break: a = pinv(Phi) y.

    If N <= n (and Phi has full column rank) this is the ordinary least-squares
    fit. If N > n it is the interpolant Phi a = y with the smallest ||a||_2,
    which is what gradient descent from a = 0 converges to.
    Args: Phi (n, N), y (n,). Returns: (N,) float64.
    Constraints: one SVD (np.linalg.lstsq or pinv); never the normal equations,
    which are singular when N > n.
    """
    a, *_ = np.linalg.lstsq(np.asarray(Phi, dtype=np.float64), np.asarray(y, dtype=np.float64), rcond=None)
    return a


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
    d = np.asarray(X_tr).shape[1]
    V = rng.normal(size=(max(n_features), d))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    mse, norm = [], []
    for N in n_features:
        a = min_norm_fit(relu_features(X_tr, V[:N]), y_tr)
        mse.append(float(np.mean((relu_features(X_te, V[:N]) @ a - y_te) ** 2)))
        norm.append(float(np.linalg.norm(a)))
    return np.array(mse), np.array(norm)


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
    X = np.asarray(X, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64).reshape(-1)
    h = np.asarray(h, dtype=np.float64).reshape(-1)
    G, H = g.sum(), h.sum()
    parent = G * G / (H + lam)
    best = None
    for j in range(X.shape[1]):
        x = X[:, j]
        present = ~np.isnan(x)
        order = np.argsort(x[present], kind="stable")
        xs = x[present][order]
        if xs.size < 2:
            continue
        GL = np.cumsum(g[present][order])[:-1]      # left = the first i present rows, i = 1..m-1
        HL = np.cumsum(h[present][order])[:-1]
        G_miss, H_miss = G - g[present].sum(), H - h[present].sum()
        distinct = xs[1:] > xs[:-1]
        for default_left in (False, True):          # Algorithm 3: NaN rows right, then left
            gl = GL + G_miss if default_left else GL
            hl = HL + H_miss if default_left else HL
            gr, hr = G - gl, H - hl
            gain = 0.5 * (gl * gl / (hl + lam) + gr * gr / (hr + lam) - parent) - gamma
            ok = distinct & (hl >= min_child_weight) & (hr >= min_child_weight)
            if not ok.any():
                continue
            gain = np.where(ok, gain, -np.inf)
            i = int(np.argmax(gain))
            if gain[i] > 0 and (best is None or gain[i] > best["gain"]):   # strict: keeps tie order
                best = {"feature": j, "threshold": float((xs[i] + xs[i + 1]) / 2.0),
                        "gain": float(gain[i]), "default_left": default_left}
    return best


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
    Paper: papers/xgboost.md
    """

    def __init__(self, n_rounds: int = 50, eta: float = 0.3, lam: float = 1.0, gamma: float = 0.0,
                 max_depth: int = 3, min_child_weight: float = 1.0, loss: str = "logistic"):
        self.n_rounds, self.eta, self.lam, self.gamma = n_rounds, eta, lam, gamma
        self.max_depth, self.min_child_weight, self.loss = max_depth, min_child_weight, loss

    def _grad_hess(self, y, margin):
        if self.loss == "squared":
            return margin - y, np.ones_like(y)
        p = 1.0 / (1.0 + np.exp(-margin))
        return p - y, p * (1.0 - p)

    def _mean_loss(self, y, margin) -> float:
        if self.loss == "squared":
            return float(np.mean((y - margin) ** 2))
        # log(1 + e^m) - y m, computed stably
        return float(np.mean(np.logaddexp(0.0, margin) - y * margin))

    def _grow(self, X, g, h, depth):
        if depth < self.max_depth:
            s = xgb_best_split(X, g, h, self.lam, self.gamma, self.min_child_weight)
            if s is not None:
                x = X[:, s["feature"]]
                left = np.where(np.isnan(x), s["default_left"], x <= s["threshold"])
                return {"feature": s["feature"], "threshold": s["threshold"], "default_left": s["default_left"],
                        "left": self._grow(X[left], g[left], h[left], depth + 1),
                        "right": self._grow(X[~left], g[~left], h[~left], depth + 1)}
        return {"leaf": float(-g.sum() / (h.sum() + self.lam))}     # eq. 5

    @staticmethod
    def _tree_predict(tree, X):
        if "leaf" in tree:
            return np.full(X.shape[0], tree["leaf"])
        x = X[:, tree["feature"]]
        left = np.where(np.isnan(x), tree["default_left"], x <= tree["threshold"])
        out = np.empty(X.shape[0])
        out[left] = TinyXGB._tree_predict(tree["left"], X[left])
        out[~left] = TinyXGB._tree_predict(tree["right"], X[~left])
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TinyXGB":
        """X: (n, d) float64 (NaN allowed). y: (n,) float (0/1 for logistic). Returns self."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if self.loss == "squared":
            self.base_margin_ = float(y.mean())
        else:
            ybar = float(np.clip(y.mean(), 1e-12, 1 - 1e-12))
            self.base_margin_ = float(np.log(ybar / (1.0 - ybar)))
        margin = np.full(y.shape, self.base_margin_)
        self.trees_, self.train_loss_ = [], [self._mean_loss(y, margin)]
        for _ in range(self.n_rounds):
            g, h = self._grad_hess(y, margin)        # recomputed at the CURRENT margins every round
            tree = self._grow(X, g, h, 0)
            self.trees_.append(tree)
            margin = margin + self.eta * self._tree_predict(tree, X)
            self.train_loss_.append(self._mean_loss(y, margin))
        return self

    def predict_margin(self, X: np.ndarray) -> np.ndarray:
        """(n,) float64: base_margin_ + eta * sum of tree outputs (log-odds for logistic)."""
        X = np.asarray(X, dtype=np.float64)
        out = np.full(X.shape[0], self.base_margin_)
        for tree in self.trees_:
            out += self.eta * self._tree_predict(tree, X)
        return out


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
    K = np.asarray(K, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = y.size
    Q = (y[:, None] * y[None, :]) * K
    alpha = np.zeros(n)
    grad = -np.ones(n)                       # gradient of 1/2 a^T Q a - 1^T a at a = 0
    eps = 1e-12
    for _ in range(max_iter):
        score = -y * grad
        up = ((alpha < C - eps) & (y > 0)) | ((alpha > eps) & (y < 0))
        low = ((alpha < C - eps) & (y < 0)) | ((alpha > eps) & (y > 0))
        i = int(np.argmax(np.where(up, score, -np.inf)))
        j = int(np.argmin(np.where(low, score, np.inf)))
        if score[i] - score[j] < tol:        # maximal KKT violation below tolerance: done
            break
        # Move along y_i d_i + y_j d_j = 0: d_i = y_i t, d_j = -y_j t, t > 0 increases the dual.
        curv = max(K[i, i] + K[j, j] - 2.0 * K[i, j], 1e-12)
        t = (score[i] - score[j]) / curv
        # box: 0 <= alpha_i + y_i t <= C and 0 <= alpha_j - y_j t <= C
        t_max_i = C - alpha[i] if y[i] > 0 else alpha[i]
        t_max_j = alpha[j] if y[j] > 0 else C - alpha[j]
        t = min(t, t_max_i, t_max_j)
        di, dj = y[i] * t, -y[j] * t
        alpha[i] += di
        alpha[j] += dj
        grad += Q[:, i] * di + Q[:, j] * dj
    alpha = np.clip(alpha, 0.0, C)
    f_no_b = K @ (alpha * y)
    free = (alpha > 1e-8) & (alpha < C - 1e-8)
    if free.any():
        b = float(np.mean(y[free] - f_no_b[free]))
    else:                                    # no free vector: midpoint of the feasible interval
        score = -y * grad
        up = ((alpha < C - eps) & (y > 0)) | ((alpha > eps) & (y < 0))
        low = ((alpha < C - eps) & (y < 0)) | ((alpha > eps) & (y > 0))
        b = float((score[up].max() + score[low].min()) / 2.0)
    return alpha, b
