"""Exam 1, Part B: reference solutions (Weeks 1-5).

This is the answer key for exams/e1/exam.py. Every function keeps the stub's docstring and
adds a solution with the key lines commented. Grade a sitting with

    ML_SOLUTIONS=1 python -m pytest exams/e1 -q      # this file: every test passes
    python exams/e1/test_exam.py                      # your file: the weighted Part B score
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
import torch
from scipy.linalg import solve_triangular
from scipy.special import logsumexp


# ---------------------------------------------------------------------------
# Problem B1 (16 points): Gaussian-process regression, stably
# ---------------------------------------------------------------------------
def gp_posterior(
    X: np.ndarray,
    y: np.ndarray,
    X_star: np.ndarray,
    lengthscale: float,
    signal_var: float,
    noise_var: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Gaussian-process regression with a squared-exponential kernel (Rasmussen & Williams, Alg. 2.1).

    Prior f ~ GP(0, k) with k(x, z) = signal_var * exp(-||x - z||^2 / (2 * lengthscale^2)).
    Observations y = f(X) + noise, noise ~ N(0, noise_var * I). With K = k(X, X),
    K_s = k(X, X_star) (shape (n, m)) and A = K + noise_var * I:

        mean = K_s^T A^{-1} y                          posterior mean of f(X_star)
        var  = signal_var - diag(K_s^T A^{-1} K_s)     posterior variance of f(X_star), no noise
        lml  = log N(y; 0, A) = -1/2 y^T A^{-1} y - 1/2 log det A - (n/2) log(2 pi)

    The mean is kernel ridge regression (Week 3) with lam = noise_var, and lml is Week 2's
    multivariate normal log-density.

    Args:
        X: (n, d) float64 training inputs. Rows may repeat.
        y: (n,) float64 targets.
        X_star: (m, d) float64 test inputs.
        lengthscale, signal_var, noise_var: floats, all > 0.
    Returns:
        (mean, var, lml): a (m,) float64 array, a (m,) float64 array with every entry in
        [0, signal_var], and a Python float.
    Raises:
        ValueError unless all three hyperparameters are > 0.
    Constraints:
        Factor A = L L^T once (np.linalg.cholesky) and use triangular solves
        (scipy.linalg.solve_triangular); log det A = 2 * sum(log(diag(L))). Never call inv or
        det. Pairwise squared distances as ||x||^2 + ||z||^2 - 2 x.z, with tiny negatives
        clipped to 0, and no Python loops. Clip var at 0 (rounding can make it -1e-17).
    """
    if not (lengthscale > 0 and signal_var > 0 and noise_var > 0):
        raise ValueError("lengthscale, signal_var and noise_var must all be > 0")
    X, X_star, y = np.asarray(X, float), np.asarray(X_star, float), np.asarray(y, float)

    def kernel(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
        sq = (P * P).sum(1)[:, None] + (Q * Q).sum(1)[None, :] - 2.0 * P @ Q.T
        return signal_var * np.exp(-np.maximum(sq, 0.0) / (2.0 * lengthscale**2))

    n = X.shape[0]
    A = kernel(X, X)
    A[np.diag_indices(n)] += noise_var                    # A = K + noise_var I: SPD even with repeated rows
    L = np.linalg.cholesky(A)                              # the only O(n^3) step
    alpha = solve_triangular(L.T, solve_triangular(L, y, lower=True), lower=False)   # A^{-1} y
    K_s = kernel(X, X_star)                                # (n, m)
    mean = K_s.T @ alpha
    V = solve_triangular(L, K_s, lower=True)               # L^{-1} K_s, so V^T V = K_s^T A^{-1} K_s
    var = np.maximum(signal_var - (V * V).sum(axis=0), 0.0)
    lml = -0.5 * y @ alpha - np.log(np.diag(L)).sum() - 0.5 * n * math.log(2.0 * math.pi)
    return mean, var, float(lml)


# ---------------------------------------------------------------------------
# Problem B2 (18 points): the sharpness of a loss, from Hessian-vector products
# ---------------------------------------------------------------------------
def hessian_top_eigenpair(
    loss_fn: Callable[[], torch.Tensor],
    params: Sequence[torch.Tensor],
    n_iter: int = 1000,
    tol: float = 1e-10,
    seed: int = 0,
) -> tuple[float, list[torch.Tensor]]:
    """Largest-magnitude Hessian eigenvalue of a loss by power iteration on Hessian-vector products.

    This is the "sharpness" lambda_max that caps gradient descent's stable step size at
    2 / lambda_max (Week 1, section 6.2). The product H v is the gradient of <grad L, v>
    (Pearlmutter 1994): compute g = torch.autograd.grad(loss, params, create_graph=True) once,
    then each product as torch.autograd.grad(g, params, grad_outputs=v, retain_graph=True).
    One product costs about two backward passes, and the (P, P) Hessian is never formed.

    Power iteration (Week 1, Exercise 7) over all parameter tensors jointly:
        v_0: gen = torch.Generator().manual_seed(seed); for each p in params, in order,
             torch.randn(p.shape, generator=gen, dtype=p.dtype); then scale the whole list to
             unit norm (the norm over all tensors together).
        for t = 0, 1, ..., n_iter - 1:
             w = H v_t,  lam = <v_t, w>  (the Rayleigh quotient);
             stop if ||w - lam v_t|| <= tol * |lam|; otherwise v_{t+1} = w / ||w||.

    Args:
        loss_fn: callable with no arguments that returns a scalar tensor computed from params.
            Call it exactly once.
        params: list of tensors with requires_grad=True, any shapes, each used by the loss.
            The Hessian is taken with respect to all of them jointly.
        n_iter: maximum number of Hessian-vector products.
        tol: relative residual at which to stop.
        seed: seed of the start vector.
    Returns:
        (lam, vecs): lam is a Python float, the eigenvalue of largest |lambda| WITH its sign
        (a saddle with eigenvalues -5 and 3 gives -5.0). vecs is a list of detached tensors
        shaped like params, jointly of unit norm, with H vecs ~ lam vecs (they are the v_t
        whose Rayleigh quotient is lam).
        If the Hessian is zero, return (0.0, [v_0 tensors]). That includes a loss that is
        linear in params: then g does not require grad, and autograd cannot differentiate it
        a second time.
    Constraints:
        Never form the Hessian (no torch.autograd.functional.hessian, no loop over its
        columns) and no finite differences. Don't modify params, and leave every p.grad as it
        was (use torch.autograd.grad, not .backward()).
    """
    params = list(params)
    gen = torch.Generator().manual_seed(seed)
    v = [torch.randn(p.shape, generator=gen, dtype=p.dtype) for p in params]
    norm = torch.sqrt(sum((vi * vi).sum() for vi in v))
    v = [vi / norm for vi in v]

    loss = loss_fn()
    g = torch.autograd.grad(loss, params, create_graph=True)   # keep the graph of the gradient itself
    if not any(gi.requires_grad for gi in g):                   # gradient is constant: H = 0
        return 0.0, v

    lam = 0.0
    for t in range(n_iter):
        # Hv = d<g, v>/dparams: a vector-Jacobian product of the gradient (forward-over-reverse
        # is the other option). retain_graph keeps g's graph alive for the next product.
        Hv = torch.autograd.grad(g, params, grad_outputs=v, retain_graph=True, allow_unused=True)
        Hv = [torch.zeros_like(p) if h is None else h.detach() for h, p in zip(Hv, params)]
        lam = float(sum((a * b).sum() for a, b in zip(v, Hv)))
        w_norm = float(torch.sqrt(sum((h * h).sum() for h in Hv)))
        if w_norm == 0.0:
            return 0.0, v
        resid = float(torch.sqrt(sum(((h - lam * a) ** 2).sum() for h, a in zip(Hv, v))))
        if resid <= tol * abs(lam) or t == n_iter - 1:   # out of budget: keep the v_t that lam belongs to
            break
        v = [h / w_norm for h in Hv]          # a negative lam flips v each step; the residual is still 0
    return lam, v


# ---------------------------------------------------------------------------
# Problem B3 (20 points): MAP-EM for a mixture of Bernoullis
# ---------------------------------------------------------------------------
def bernoulli_mixture_em(
    X: np.ndarray,
    weights: np.ndarray,
    probs: np.ndarray,
    n_iter: int = 50,
    alpha: float = 1.0,
) -> dict:
    """MAP-EM for a mixture of K multivariate Bernoullis (binarized images, sets of words).

    Model: z ~ Categorical(weights); given z = k, the d binary features are independent with
    x_j ~ Bernoulli(probs[k, j]). Prior: every probs[k, j] ~ Beta(alpha + 1, alpha + 1), so the
    M-step is Week 2's Beta-Bernoulli MAP with soft counts (alpha = 1 is Laplace smoothing).
    The weights get no prior: their M-step is the MLE.

    Write pi = weights and mu = probs. Each iteration is one E-step, then one M-step:
        E:  a_ik = log pi_k + sum_j [ x_ij log mu_kj + (1 - x_ij) log(1 - mu_kj) ]
            log r_ik = a_ik - logsumexp_k(a_ik)
        M:  N_k = sum_i r_ik,   pi_k = N_k / n,
            mu_kj = (sum_i r_ik x_ij + alpha) / (N_k + 2 alpha)
    The objective, which EM never decreases (Week 3, section 7.2, plus the log prior), is
    computed in every E-step from the parameters before that iteration's M-step:
        J = (1/n) [ sum_i logsumexp_k(a_ik) + alpha * sum_kj (log mu_kj + log(1 - mu_kj)) ]

    Args:
        X: (n, d) array of 0/1 values (bool, int or float).
        weights: (K,) positive, summing to 1.
        probs: (K, d) with every entry strictly between 0 and 1.
        n_iter: number of E+M iterations (no early stopping).
        alpha: prior strength, > 0.
    Returns:
        dict with "weights" (K,) and "probs" (K, d), float64, after the last M-step, and
        "objective": a list of n_iter Python floats (entry t is J at the parameters before
        M-step t). It never decreases.
    Raises:
        ValueError if alpha <= 0.
    Constraints:
        Log space throughout: at d = 2,000, every p(x_i | z = k) underflows to 0.0 in float64.
        Compute a with two matrix products, X @ log(mu).T and (1 - X) @ log1p(-mu).T, and use
        scipy.special.logsumexp. No Python loops over samples, features or components. Don't
        modify the inputs.
    """
    if not alpha > 0:
        raise ValueError("alpha must be > 0 (alpha = 0 lets mu hit 0 or 1, and 0 * log 0 = nan)")
    X = np.asarray(X, dtype=float)
    pi, mu = np.array(weights, dtype=float), np.array(probs, dtype=float)   # copies
    n = X.shape[0]
    objective = []
    for _ in range(n_iter):
        log_mu, log_1m = np.log(mu), np.log1p(-mu)
        with np.errstate(divide="ignore"):
            log_pi = np.log(pi)                           # a component can die: pi_k = 0 -> -inf, harmless
        a = X @ log_mu.T + (1.0 - X) @ log_1m.T + log_pi  # (n, K) log joint, never exponentiated
        lse = logsumexp(a, axis=1)                        # (n,) log p(x_i)
        log_prior = alpha * (log_mu.sum() + log_1m.sum()) # Beta(alpha + 1, alpha + 1), up to a constant
        objective.append(float((lse.sum() + log_prior) / n))
        r = np.exp(a - lse[:, None])                      # responsibilities; rows sum to 1
        N_k = r.sum(axis=0)
        pi = N_k / n
        mu = (r.T @ X + alpha) / (N_k[:, None] + 2.0 * alpha)   # soft-count MAP: never exactly 0 or 1
    return {"weights": pi, "probs": mu, "objective": objective}


# ---------------------------------------------------------------------------
# Problem B4 (22 points): temperature scaling by safeguarded Newton
# ---------------------------------------------------------------------------
def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature scaling (Guo et al. 2017): the T > 0 that minimizes the NLL of softmax(logits / T).

    It is the standard post-hoc fix for an overconfident network. Work with the inverse
    temperature b = 1/T. The mean negative log-likelihood
        l(b)   = (1/n) sum_i [ logsumexp_k(b z_ik) - b z_{i, y_i} ]
    is convex in b, with
        l'(b)  = (1/n) sum_i ( E_{p_i}[z_i] - z_{i, y_i} ),
        l''(b) = (1/n) sum_i Var_{p_i}[z_i] >= 0,        p_i = softmax(b z_i),
    where E_p[z] = sum_k p_k z_k and Var_p[z] = sum_k p_k (z_k - E_p[z])^2 (Week 2: the
    derivatives of a log-partition function are a mean and a variance). Return T = 1 / b*,
    where l'(b*) = 0.

    A finite b* > 0 exists exactly when l'(0) < 0 < l'(infinity), with
        l'(0)        = mean_i( mean_k z_ik - z_{i, y_i} )      (p uniform),
        l'(infinity) = mean_i( max_k z_ik - z_{i, y_i} ).
    Raise ValueError when l'(0) >= 0 (the logits are no better than uniform, so the best T is
    infinite or negative), and when no example has a wrong-class logit strictly greater than
    its true-class logit (then l'(infinity) = 0, and the NLL keeps falling as T -> 0).

    Suggested algorithm, safeguarded Newton. Plain Newton from b = 1 fails on badly scaled
    logits: where the softmax saturates, l'' is tiny and the step jumps to b <= 0. So keep a
    bracket [lo, hi] with l'(lo) < 0 < l'(hi): start from lo = 0 and hi = 1, and double hi
    until l'(hi) > 0. At each iterate b, shrink the bracket with the sign of l'(b), then take
    the Newton step b - l'(b) / l''(b); if it lands outside the bracket, bisect instead. Stop
    when l'(b) == 0 or the step is smaller than 1e-15 * b.

    Args:
        logits: (n, K) float64 of any scale (entries up to 1e4 in size), K >= 2.
        labels: (n,) int class indices in [0, K).
    Returns:
        T as a Python float, with relative error below 1e-9.
    Raises:
        ValueError in the two cases above.
    Constraints:
        Stable for |z| up to 1e4: subtract each row's max before exp. Vectorized over
        examples and classes; the only Python loop is over iterations. Don't use
        scipy.optimize (the tests use it as the reference).
    """
    z = np.asarray(logits, dtype=float)
    y = np.asarray(labels)
    n = z.shape[0]
    z_true = z[np.arange(n), y]

    def dl(b: float) -> tuple[float, float]:
        """l'(b) and l''(b)."""
        s = b * z
        s -= s.max(axis=1, keepdims=True)                 # stable softmax
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        mean_z = (p * z).sum(axis=1)
        var_z = (p * (z - mean_z[:, None]) ** 2).sum(axis=1)   # centered: no cancellation
        return float((mean_z - z_true).mean()), float(var_z.mean())

    if (z.mean(axis=1) - z_true).mean() >= 0:             # l'(0) >= 0
        raise ValueError("logits are no better than uniform: no finite positive temperature")
    wrong = z.copy()
    wrong[np.arange(n), y] = -np.inf
    if not np.any(wrong.max(axis=1) > z_true):            # l'(inf) = 0
        raise ValueError("no example is misranked: the NLL falls forever as T -> 0")

    lo, hi = 0.0, 1.0
    while dl(hi)[0] <= 0:                                 # l' is increasing, and l'(inf) > 0
        lo, hi = hi, 2.0 * hi
    b = hi
    for _ in range(200):
        g, h = dl(b)
        if g == 0.0:
            break
        if g < 0:                                         # the root is to the right of b
            lo = b
        else:
            hi = b
        b_new = b - g / h if h > 0 else -1.0              # Newton step (h = 0 forces bisection)
        if not lo < b_new < hi:                           # the safeguard: Newton left the bracket
            b_new = 0.5 * (lo + hi)
        done = abs(b_new - b) <= 1e-15 * b
        b = b_new
        if done:
            break
    return 1.0 / b


# ---------------------------------------------------------------------------
# Problem B5 (24 points): fused linear + cross-entropy in bounded memory
# ---------------------------------------------------------------------------
def linear_cross_entropy(
    h: np.ndarray,
    W: np.ndarray,
    targets: np.ndarray,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    chunk_size: int = 1024,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fused LM head + cross-entropy, forward and backward, without materializing the logits.

    logits = h @ W.T, shape (N, V), is often the largest tensor in LLM training: 16k tokens
    times a 128k vocabulary is 8 GB in float32. Process the rows in chunks of at most
    chunk_size, so the extra memory is O(chunk_size * V), and compute the gradients in the
    same pass. (PyTorch's F.linear_cross_entropy does the same thing.)

    For every kept row i (targets[i] != ignore_index), with z_i = W h_i, p_i = softmax(z_i) and
    q_i = (1 - eps) * onehot(targets[i]) + eps / V  (eps = label_smoothing, PyTorch's convention):
        loss    = (1 / N_kept) * sum_i ( -sum_c q_ic log p_ic )
        dL/dz_i = (p_i - q_i) / N_kept,   and 0 on ignored rows
        grad_h  = (dL/dz) @ W,   grad_W = (dL/dz)^T @ h              (Week 1, section 5.3)
    N_kept counts the kept rows of the WHOLE batch, not of one chunk.

    Args:
        h: (N, D) float64 hidden states.
        W: (V, D) float64 output embedding (the layout of nn.Linear(D, V, bias=False).weight).
        targets: (N,) int64 class indices in [0, V), or ignore_index for padding.
        ignore_index: rows with this target add nothing to the loss or the gradients.
        label_smoothing: eps in [0, 1).
        chunk_size: the most rows processed at once, >= 1.
    Returns:
        (loss, grad_h, grad_W): a Python float and float64 arrays of shapes (N, D) and (V, D),
        equal to F.cross_entropy(h @ W.T, targets, ignore_index=ignore_index,
        label_smoothing=label_smoothing) and its autograd gradients. If every row is ignored,
        return (0.0, zeros, zeros); PyTorch returns nan.
    Constraints:
        Never allocate an (N, V) array. The test measures peak memory with tracemalloc: for
        N = 4,096, V = 2,048, D = 16 and chunk_size = 128 it must stay under a quarter of the
        size of the full logits. Stable for logits up to 1e4 (subtract each row's max). NumPy
        only, no torch. Loop over chunks, never over rows.
    """
    h, W = np.asarray(h, dtype=float), np.asarray(W, dtype=float)
    targets = np.asarray(targets)
    N, V = h.shape[0], W.shape[0]
    eps = float(label_smoothing)
    keep = targets != ignore_index
    n_kept = int(keep.sum())                              # the WHOLE batch's count
    grad_h, grad_W = np.zeros_like(h), np.zeros_like(W)
    if n_kept == 0:
        return 0.0, grad_h, grad_W

    total = 0.0
    for start in range(0, N, chunk_size):
        stop = min(start + chunk_size, N)
        kc = keep[start:stop]
        if not kc.any():
            continue
        hc, tc = h[start:stop][kc], targets[start:stop][kc]   # kept rows only: padding targets never index
        rows = np.arange(len(tc))
        z = hc @ W.T                                      # (c, V): the only big buffer
        z -= z.max(axis=1, keepdims=True)                 # stable: max logit is now 0
        lse = np.log(np.exp(z).sum(axis=1))               # (c,)
        log_p_true = z[rows, tc] - lse
        mean_log_p = z.mean(axis=1) - lse                 # (1/V) sum_c log p_c, for the eps / V part of q
        total -= ((1.0 - eps) * log_p_true + eps * mean_log_p).sum()
        z -= lse[:, None]
        np.exp(z, out=z)                                  # z now holds p, in place
        z -= eps / V                                      # p - q ...
        z[rows, tc] -= 1.0 - eps
        z /= n_kept                                       # ... / N_kept: dL/dz for this chunk
        grad_h[start + np.flatnonzero(kc)] = z @ W        # (c, D)
        grad_W += z.T @ hc                                # (V, D), summed over chunks
    return total / n_kept, grad_h, grad_W
