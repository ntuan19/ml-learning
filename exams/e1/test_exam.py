"""Exam 1, Part B grader: run `python exams/e1/test_exam.py` for your weighted score.

    python exams/e1/test_exam.py                 # score table, out of 100 (pass mark 80)
    python -m pytest exams/e1 -q                 # the raw test results
    python -m pytest exams/e1 -q -k b3           # one problem

Don't read this file during the exam: it contains reference implementations. Points per
problem (a problem's score is its points times the share of its tests that pass):

    B1 gp_posterior            16 points   (Weeks 1, 2, 3)
    B2 hessian_top_eigenpair   18 points   (Weeks 1, 4, 5)
    B3 bernoulli_mixture_em    20 points   (Weeks 2, 3)
    B4 fit_temperature         22 points   (Weeks 2, 4, 5)
    B5 linear_cross_entropy    24 points   (Weeks 1, 4, 5)

References: scikit-learn's GaussianProcessRegressor, scipy.stats.multivariate_normal,
torch.autograd.functional.hessian and numpy.linalg.eigvalsh, scipy.optimize.brentq,
F.cross_entropy with autograd, loop-based reference computations, and properties (EM's
monotonicity, BatchNorm's scale invariance, temperature equivariance, bounded memory).
Every test fails against the blank stubs; see `python check.py --verify exams/e1`.
CPU only; the whole file runs in a few seconds.
"""
import math
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from scipy.optimize import brentq
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for `python exams/e1/test_exam.py`
from mlgrade import load  # noqa: E402

ex = load(__file__, "exam")

POINTS = {"b1": 16, "b2": 18, "b3": 20, "b4": 22, "b5": 24}


def _close(a, b, rtol=1e-10, atol=1e-12):
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=rtol, atol=atol)


# ===========================================================================
# B1 gp_posterior (16 points)
# ===========================================================================
def _sklearn_gp(X, y, Xs, ell, s2, n2):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel

    gpr = GaussianProcessRegressor(ConstantKernel(s2, "fixed") * RBF(ell, "fixed"), alpha=n2,
                                   optimizer=None, normalize_y=False).fit(X, y)
    mean, std = gpr.predict(Xs, return_std=True)
    return mean, std**2, gpr.log_marginal_likelihood_value_


def test_b1_matches_sklearn_gaussian_process():
    rng = np.random.default_rng(10)
    X = rng.uniform(-3, 3, size=(30, 2))
    y = np.sin(X[:, 0]) * np.cos(X[:, 1]) + 0.1 * rng.normal(size=30)
    Xs = rng.uniform(-4, 4, size=(17, 2))
    mean, var, lml = ex.gp_posterior(X, y, Xs, lengthscale=0.8, signal_var=1.7, noise_var=0.05)
    m_ref, v_ref, lml_ref = _sklearn_gp(X, y, Xs, 0.8, 1.7, 0.05)
    assert mean.shape == var.shape == (17,) and isinstance(lml, float)
    assert _close(mean, m_ref, 1e-9, 1e-11), "posterior mean differs from sklearn's GP (kernel: s2 exp(-d^2 / (2 l^2)))"
    assert _close(var, v_ref, 1e-9, 1e-11), "posterior variance of f differs from sklearn's (no noise term in var)"
    assert math.isclose(lml, lml_ref, rel_tol=1e-10), "log marginal likelihood differs from sklearn's"


def test_b1_mean_is_kernel_ridge_and_lml_is_gaussian_log_density():
    rng = np.random.default_rng(11)
    X, Xs = rng.normal(size=(25, 3)), rng.normal(size=(9, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + 0.3 * rng.normal(size=25)
    ell, s2, n2 = 1.9, 0.6, 0.2
    sq = lambda P, Q: ((P[:, None, :] - Q[None, :, :]) ** 2).sum(-1)     # slow and obviously right
    K, Ks = s2 * np.exp(-sq(X, X) / (2 * ell**2)), s2 * np.exp(-sq(X, Xs) / (2 * ell**2))
    mean, var, lml = ex.gp_posterior(X, y, Xs, ell, s2, n2)
    assert _close(mean, Ks.T @ np.linalg.solve(K + n2 * np.eye(25), y), 1e-9), \
        "the GP mean is kernel ridge regression with lam = noise_var"
    assert _close(var, s2 - np.einsum("ij,ij->j", Ks, np.linalg.solve(K + n2 * np.eye(25), Ks)), 1e-8, 1e-11)
    ref = stats.multivariate_normal(np.zeros(25), K + n2 * np.eye(25)).logpdf(y)
    assert math.isclose(lml, ref, rel_tol=1e-10), "lml must be log N(y; 0, K + noise_var I)"


def test_b1_variance_is_bounded_and_reverts_far_from_data():
    rng = np.random.default_rng(12)
    X = rng.uniform(-1, 1, size=(20, 1))
    y = np.cos(3 * X[:, 0])
    s2, n2 = 2.0, 1e-3
    far = np.array([[50.0]])
    mean, var, _ = ex.gp_posterior(X, y, np.vstack([X, far]), lengthscale=0.4, signal_var=s2, noise_var=n2)
    assert np.all(var >= 0) and np.all(var <= s2), "posterior variance lies in [0, signal_var]"
    assert np.all(var[:-1] <= n2), "at a training input the posterior variance is below the noise variance"
    assert abs(mean[-1]) < 1e-12 and math.isclose(var[-1], s2, rel_tol=1e-12), \
        "far from the data the posterior reverts to the prior: mean 0, variance signal_var"


def test_b1_repeated_inputs_tiny_noise_stays_finite():
    x = np.repeat(np.linspace(0, 1, 30), 2)[:, None]          # every input twice: K is singular
    y = np.sin(4 * x[:, 0]) + np.repeat([0.01, -0.01], 30)
    Xs = np.linspace(-0.2, 1.2, 11)[:, None]
    mean, var, lml = ex.gp_posterior(x, y, Xs, lengthscale=0.3, signal_var=1.0, noise_var=1e-8)
    m_ref, v_ref, lml_ref = _sklearn_gp(x, y, Xs, 0.3, 1.0, 1e-8)
    assert np.isfinite(lml) and np.all(np.isfinite(mean)) and np.all(var >= 0), \
        "det(A) underflows to 0 here; use log det A = 2 sum log diag L"
    assert math.isclose(lml, lml_ref, rel_tol=1e-6), "lml differs from sklearn's (Cholesky) value"
    assert _close(mean, m_ref, 1e-6, 1e-8)


def test_b1_clips_rounding_negatives_in_the_variance():
    X, Xs = np.linspace(0, 3, 7)[:, None], np.linspace(0, 3, 61)[:, None]
    y = np.sin(3 * X[:, 0])
    mean, var, lml = ex.gp_posterior(X, y, Xs, lengthscale=0.2, signal_var=3.0, noise_var=1e-16)
    assert np.all(np.isfinite(mean)) and np.isfinite(lml)
    assert np.all(var >= 0) and np.all(var <= 3.0), \
        "at the training inputs the true variance is ~1e-16; rounding makes it negative unless you clip at 0"
    assert np.all(var[::10] < 1e-12), "the variance at a training input is about noise_var"


def test_b1_rejects_nonpositive_hyperparameters():
    X, y = np.array([[0.0], [10.0], [20.0]]), np.array([1.0, -1.0, 0.5])   # K is nearly I: nothing else fails
    for bad in [dict(lengthscale=-1.0, signal_var=1.0, noise_var=0.1),
                dict(lengthscale=0.0, signal_var=1.0, noise_var=0.1),
                dict(lengthscale=1.0, signal_var=-0.5, noise_var=1.0),
                dict(lengthscale=1.0, signal_var=1.0, noise_var=0.0)]:
        with pytest.raises(ValueError):
            ex.gp_posterior(X, y, X, **bad)


# ===========================================================================
# B2 hessian_top_eigenpair (18 points)
# ===========================================================================
def _spd_with_spectrum(eigs, seed):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(len(eigs), len(eigs))))
    return Q @ np.diag(eigs) @ Q.T


def _quadratic_loss(A):
    """L = 1/2 theta^T A theta with theta = (W.flatten(), b): two tensors of different shapes."""
    At = torch.tensor(A)
    W = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    b = torch.randn(2, dtype=torch.float64, requires_grad=True)

    def loss_fn():
        theta = torch.cat([W.reshape(-1), b])
        return 0.5 * theta @ At @ theta
    return loss_fn, [W, b]


def _flat(ts):
    return torch.cat([t.reshape(-1) for t in ts])


def test_b2_quadratic_over_two_tensors():
    A = _spd_with_spectrum([10.0, 4.0, 3.0, 2.5, 2.0, 1.0, 0.5, 0.1], seed=20)
    loss_fn, params = _quadratic_loss(A)
    lam, vecs = ex.hessian_top_eigenpair(loss_fn, params)
    assert isinstance(lam, float) and math.isclose(lam, 10.0, rel_tol=1e-8), "top eigenvalue of A is 10"
    assert [v.shape for v in vecs] == [p.shape for p in params], "one vector piece per parameter, same shapes"
    v = _flat(vecs).numpy()
    assert math.isclose(np.linalg.norm(v), 1.0, rel_tol=1e-10), "the eigenvector has unit norm over all tensors"
    top = np.linalg.eigh(A)[1][:, -1]
    assert abs(v @ top) > 1 - 1e-8, "the vector must align with A's top eigenvector"
    assert np.allclose(A @ v, lam * v, atol=1e-7), "H v = lam v"


def test_b2_keeps_the_sign_of_a_dominant_negative_eigenvalue():
    A = _spd_with_spectrum([-5.0, 3.0, 2.0, 1.0, 0.5, -0.5, 0.2, 0.1], seed=21)
    loss_fn, params = _quadratic_loss(A)
    lam, vecs = ex.hessian_top_eigenpair(loss_fn, params)
    assert math.isclose(lam, -5.0, rel_tol=1e-8), \
        "return the largest-|lambda| eigenvalue with its sign (the Rayleigh quotient), not ||Hv||"


def _mlp_problem(seed=22):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(16, 3, generator=g, dtype=torch.float64)
    t = torch.randint(0, 2, (16,), generator=g)
    shapes = [(4, 3), (4,), (2, 4), (2,)]
    params = [torch.randn(s, generator=g, dtype=torch.float64).requires_grad_(True) for s in shapes]

    def loss_of(W1, b1, W2, b2):
        return F.cross_entropy(torch.tanh(X @ W1.T + b1) @ W2.T + b2, t)
    return loss_of, params, shapes


def test_b2_matches_the_full_hessian_of_a_small_mlp():
    loss_of, params, shapes = _mlp_problem()
    lam, vecs = ex.hessian_top_eigenpair(lambda: loss_of(*params), params)
    sizes = [math.prod(s) for s in shapes]

    def flat_loss(theta):
        parts = torch.split(theta, sizes)
        return loss_of(*[p.reshape(s) for p, s in zip(parts, shapes)])
    H = torch.autograd.functional.hessian(flat_loss, _flat([p.detach() for p in params])).numpy()
    evals = np.linalg.eigvalsh(H)
    ref = evals[np.argmax(np.abs(evals))]
    assert math.isclose(lam, ref, rel_tol=1e-7), "eigenvalue differs from the full Hessian's"
    v = _flat(vecs).numpy()
    assert np.allclose(H @ v, lam * v, atol=1e-7)


def test_b2_batchnorm_makes_sharpness_fall_like_one_over_scale_squared():
    torch.manual_seed(47)
    x = torch.randn(8, 2, 5, 5, dtype=torch.float64)
    t = torch.randint(0, 3, (8,))
    bn = nn.BatchNorm2d(3, eps=1e-12).double()                 # training mode: batch statistics
    head = nn.Linear(27, 3).double()
    w0 = torch.randn(3, 2, 3, 3, dtype=torch.float64)

    def loss_of(w):                                            # conv (no bias) -> BN -> tanh -> linear -> CE
        return F.cross_entropy(head(torch.tanh(bn(F.conv2d(x, w))).flatten(1)), t)

    lams = []
    for scale in (1.0, 2.0):
        w = (scale * w0).requires_grad_(True)
        lams.append(ex.hessian_top_eigenpair(lambda: loss_of(w), [w])[0])
    H = torch.autograd.functional.hessian(lambda wf: loss_of(wf.reshape(w0.shape)), w0.reshape(-1)).numpy()
    evals = np.linalg.eigvalsh(H)
    assert math.isclose(lams[0], evals[np.argmax(np.abs(evals))], rel_tol=1e-6), "wrong eigenvalue at scale 1"
    assert math.isclose(lams[1], lams[0] / 4, rel_tol=1e-6), \
        "BN makes L(aW) = L(W), so H(aW) = H(W) / a^2: doubling the weights quarters the sharpness"


def test_b2_follows_the_specified_iteration_when_not_converged():
    A = _spd_with_spectrum([10.0, 9.5, 4.0, 3.0, 2.0, 1.0, 0.5, 0.1], seed=25)   # slow: ratio 0.95
    for n_iter in (1, 40):
        loss_fn, params = _quadratic_loss(A)
        lam, vecs = ex.hessian_top_eigenpair(loss_fn, params, n_iter=n_iter, seed=3)
        gen = torch.Generator().manual_seed(3)
        v = _flat([torch.randn(p.shape, generator=gen, dtype=p.dtype) for p in params]).numpy()
        v = v / np.linalg.norm(v)
        for t in range(n_iter):                                # the docstring's loop, by hand
            w = A @ v
            lam_ref = v @ w
            if t < n_iter - 1:
                v = w / np.linalg.norm(w)
        assert math.isclose(lam, lam_ref, rel_tol=1e-10), \
            f"n_iter={n_iter}: lam must be the Rayleigh quotient of v_t after exactly n_iter products"
        assert np.allclose(_flat(vecs).numpy(), v, atol=1e-10), \
            f"n_iter={n_iter}: return the v_t whose Rayleigh quotient is lam, not v_(t+1)"


def test_b2_zero_hessian_and_no_side_effects():
    a = torch.randn(3, 4, dtype=torch.float64)
    p = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    q = torch.randn(5, dtype=torch.float64, requires_grad=True)
    before = (p.detach().clone(), q.detach().clone())
    lam, vecs = ex.hessian_top_eigenpair(lambda: (a * p).sum() + 2.0 * q.sum(), [p, q], seed=7)
    gen = torch.Generator().manual_seed(7)
    v0 = [torch.randn(p.shape, generator=gen, dtype=p.dtype), torch.randn(q.shape, generator=gen, dtype=q.dtype)]
    v0n = _flat(v0).norm()
    assert lam == 0.0, "a loss linear in params has a zero Hessian"
    assert torch.allclose(_flat(vecs), _flat(v0) / v0n), "return the normalized start vector v_0"
    A = _spd_with_spectrum([3.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01], seed=24)
    loss_fn, params = _quadratic_loss(A)
    saved = [t.detach().clone() for t in params]
    ex.hessian_top_eigenpair(loss_fn, params)
    assert all(torch.equal(t, s) for t, s in zip(params, saved)) and torch.equal(p, before[0]) and torch.equal(q, before[1])
    assert all(t.grad is None for t in params + [p, q]), "use torch.autograd.grad: leave .grad untouched"


# ===========================================================================
# B3 bernoulli_mixture_em (20 points)
# ===========================================================================
def _bmm_reference(X, pi, mu, n_iter, alpha):
    """Vectorized reference, the same equations as the docstring."""
    X, pi, mu = X.astype(float), pi.astype(float), mu.astype(float)
    obj = []
    for _ in range(n_iter):
        with np.errstate(divide="ignore"):
            a = np.log(pi) + X @ np.log(mu).T + (1 - X) @ np.log(1 - mu).T
        lse = logsumexp(a, axis=1)
        obj.append((lse.sum() + alpha * (np.log(mu).sum() + np.log(1 - mu).sum())) / len(X))
        r = np.exp(a - lse[:, None])
        Nk = r.sum(0)
        pi, mu = Nk / len(X), (r.T @ X + alpha) / (Nk[:, None] + 2 * alpha)
    return pi, mu, obj


def _bmm_data(n, d, K, seed):
    rng = np.random.default_rng(seed)
    X = rng.random((n, d)) < rng.uniform(0.2, 0.8, size=d)
    return X, np.full(K, 1.0 / K), rng.uniform(0.25, 0.75, size=(K, d))


def test_b3_one_iteration_by_hand():
    X = np.array([[1, 0, 1], [1, 1, 1], [0, 0, 1], [0, 1, 0]])
    pi, mu, alpha = np.array([0.6, 0.4]), np.array([[0.7, 0.2, 0.9], [0.3, 0.6, 0.4]]), 0.5
    # loop-based E-step, with scipy's Bernoulli log-pmf
    a = np.array([[math.log(pi[k]) + stats.bernoulli.logpmf(X[i], mu[k]).sum() for k in range(2)] for i in range(4)])
    r = np.exp(a - logsumexp(a, axis=1, keepdims=True))
    J0 = (logsumexp(a, axis=1).sum() + alpha * sum(math.log(m) + math.log(1 - m) for m in mu.ravel())) / 4
    mu1 = np.array([[(sum(r[i, k] * X[i, j] for i in range(4)) + alpha) / (r[:, k].sum() + 2 * alpha)
                     for j in range(3)] for k in range(2)])
    out = ex.bernoulli_mixture_em(X, pi, mu, n_iter=1, alpha=alpha)
    assert isinstance(out["objective"], list) and len(out["objective"]) == 1
    assert math.isclose(out["objective"][0], J0, rel_tol=1e-12), "objective = (log-likelihood + log prior) / n, before the M-step"
    assert _close(out["weights"], r.mean(0)), "pi_k = N_k / n"
    assert _close(out["probs"], mu1), "mu_kj = (soft count + alpha) / (N_k + 2 alpha)"


def test_b3_matches_reference_and_never_decreases():
    X, pi, mu = _bmm_data(200, 30, 3, seed=30)
    out = ex.bernoulli_mixture_em(X, pi, mu, n_iter=25, alpha=1.0)
    pi_r, mu_r, obj_r = _bmm_reference(X, pi, mu, 25, 1.0)
    assert len(out["objective"]) == 25 and np.all(np.diff(out["objective"]) >= -1e-12), \
        "MAP-EM never decreases log-likelihood + log prior"
    assert _close(out["objective"], obj_r, 1e-10) and _close(out["weights"], pi_r, 1e-9) and _close(out["probs"], mu_r, 1e-9)


def test_b3_high_dimension_needs_log_space():
    X, pi, mu = _bmm_data(100, 2000, 3, seed=31)
    out = ex.bernoulli_mixture_em(X.astype(np.int64), pi, mu, n_iter=5, alpha=2.0)
    pi_r, mu_r, obj_r = _bmm_reference(X, pi, mu, 5, 2.0)
    assert np.all(np.isfinite(out["probs"])) and np.all(np.isfinite(out["objective"])), \
        "p(x | z) is about 2^-2000 = 0.0 in float64: stay in log space"
    assert _close(out["objective"], obj_r, 1e-10) and _close(out["probs"], mu_r, 1e-9) and _close(out["weights"], pi_r, 1e-9)


def test_b3_recovers_two_prototypes():
    rng = np.random.default_rng(32)
    protos = rng.random((2, 60)) < 0.5
    z = rng.integers(0, 2, size=400)
    X = protos[z] ^ (rng.random((400, 60)) < 0.1)             # 10% of the bits flipped
    out = ex.bernoulli_mixture_em(X, np.array([0.5, 0.5]), rng.uniform(0.3, 0.7, size=(2, 60)), n_iter=30)
    mu = out["probs"]
    a = X @ np.log(mu).T + (~X) @ np.log1p(-mu).T + np.log(out["weights"])
    agree = np.mean(a.argmax(1) == z)
    assert max(agree, 1 - agree) >= 0.98, "the two clusters should be recovered (up to a relabeling)"
    perm = [0, 1] if agree >= 0.5 else [1, 0]
    target = np.where(protos, 0.9, 0.1)[perm]
    assert np.abs(mu - target).max() < 0.15, "each mu_k should be near its prototype's 0.9 / 0.1 rates"


def test_b3_rejects_alpha_zero_and_leaves_inputs_alone():
    X, pi, mu = _bmm_data(50, 8, 2, seed=33)
    copies = (X.copy(), pi.copy(), mu.copy())
    ex.bernoulli_mixture_em(X, pi, mu, n_iter=3, alpha=1.0)
    assert np.array_equal(X, copies[0]) and np.array_equal(pi, copies[1]) and np.array_equal(mu, copies[2]), \
        "don't modify weights or probs in place"
    with pytest.raises(ValueError):
        ex.bernoulli_mixture_em(X, pi, mu, n_iter=3, alpha=0.0)


# ===========================================================================
# B4 fit_temperature (22 points)
# ===========================================================================
def _dl(z, y):
    zy = z[np.arange(len(y)), y]

    def f(b):
        s = b * z
        s -= s.max(1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(1, keepdims=True)
        return float(((p * z).sum(1) - zy).mean())
    return f


def _ref_temperature(z, y):
    f = _dl(z, y)
    hi = 1.0
    while f(hi) <= 0:
        hi *= 2
    return 1.0 / brentq(f, 0.0, hi, xtol=1e-300, rtol=1e-15, maxiter=500)


def _sample_labels(z, T, rng):
    s = z / T
    p = np.exp(s - s.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return (p.cumsum(1) > rng.random((len(z), 1))).argmax(1)


def test_b4_matches_reference_root():
    rng = np.random.default_rng(40)
    z = 4.0 * rng.normal(size=(500, 5))
    y = _sample_labels(z, 1.7, rng)
    T = ex.fit_temperature(z, y)
    assert isinstance(T, float) and math.isclose(T, _ref_temperature(z, y), rel_tol=1e-9)
    assert abs(_dl(z, y)(1.0 / T)) < 1e-10, "l'(1/T) must be 0 at the answer"


@pytest.mark.parametrize("T0", [2.5, 0.5])
def test_b4_recovers_the_true_temperature(T0):
    rng = np.random.default_rng(41)
    z = 3.0 * rng.normal(size=(20_000, 10))
    y = _sample_labels(z, T0, rng)                      # labels drawn from softmax(z / T0)
    T = ex.fit_temperature(z, y)
    assert abs(T / T0 - 1) < 0.03, f"20,000 labels from softmax(z / {T0}) should give T within 3% of {T0}"


def test_b4_scale_and_shift_equivariance_on_huge_logits():
    rng = np.random.default_rng(42)
    z = 3.0 * rng.normal(size=(400, 8))
    y = _sample_labels(z, 2.0, rng)
    T = ex.fit_temperature(z, y)
    with np.errstate(over="raise", invalid="raise"):
        T_big = ex.fit_temperature(1000.0 * z, y)            # |z| up to ~1e4: softmax saturates at b = 1
        T_small = ex.fit_temperature(1e-3 * z, y)
        T_shift = ex.fit_temperature(z + rng.uniform(-1e4, 1e4, size=(400, 1)), y)
    assert math.isclose(T_big, 1000.0 * T, rel_tol=1e-9), \
        "T(c z) = c T(z); plain Newton from b = 1 jumps to b < 0 here (keep a bracket)"
    assert math.isclose(T_small, 1e-3 * T, rel_tol=1e-9)
    assert math.isclose(T_shift, T, rel_tol=1e-9), "adding a constant to a row of logits changes nothing"


def test_b4_raises_only_when_no_finite_temperature_exists():
    rng = np.random.default_rng(43)
    z = rng.normal(size=(50, 4))
    y_correct = z.argmax(1)
    with pytest.raises(ValueError):                         # all correct: NLL -> 0 as T -> 0
        ex.fit_temperature(z, y_correct)
    tied, i = z.copy(), int(np.flatnonzero(y_correct > 0)[0])
    tied[i, 0] = tied[i, y_correct[i]]                      # an exact tie (argmax now says class 0), nothing misranked
    with pytest.raises(ValueError):
        ex.fit_temperature(tied, y_correct)
    with pytest.raises(ValueError):                         # labels = argmin: worse than uniform
        ex.fit_temperature(z, z.argmin(1))
    with pytest.raises(ValueError):                         # l'(0) = 0 exactly, one row misranked: b* = 0
        ex.fit_temperature(np.array([[1.0, 0.0], [1.0, 0.0]]), np.array([0, 1]))
    with pytest.raises(ValueError):                         # constant rows: l'(0) = 0
        ex.fit_temperature(np.ones((10, 3)), np.zeros(10, dtype=int))
    y_one_wrong = y_correct.copy()
    y_one_wrong[0] = z[0].argmin()                          # a single misranked example: finite T
    T = ex.fit_temperature(z, y_one_wrong)
    assert 0 < T < 1 and math.isclose(T, _ref_temperature(z, y_one_wrong), rel_tol=1e-9)


# ===========================================================================
# B5 linear_cross_entropy (24 points)
# ===========================================================================
def _torch_lce(h, W, t, ignore_index=-100, eps=0.0):
    ht, Wt = torch.tensor(h, requires_grad=True), torch.tensor(W, requires_grad=True)
    loss = F.cross_entropy(ht @ Wt.T, torch.tensor(t), ignore_index=ignore_index, label_smoothing=eps)
    loss.backward()
    return loss.item(), ht.grad.numpy(), Wt.grad.numpy()


def _lce_data(N, V, D, seed, pad=0.2, scale=0.5):
    rng = np.random.default_rng(seed)
    h, W = rng.normal(size=(N, D)), scale * rng.normal(size=(V, D))
    t = rng.integers(0, V, size=N)
    t[rng.random(N) < pad] = -100
    return h, W, t


def test_b5_matches_torch_forward_and_backward():
    h, W, t = _lce_data(50, 37, 8, seed=50)
    loss, gh, gW = ex.linear_cross_entropy(h, W, t, label_smoothing=0.1, chunk_size=7)
    ref = _torch_lce(h, W, t, eps=0.1)
    assert isinstance(loss, float) and math.isclose(loss, ref[0], rel_tol=1e-12), \
        "loss differs from F.cross_entropy(h @ W.T, t, label_smoothing=0.1)"
    assert gh.shape == h.shape and gW.shape == W.shape
    assert _close(gh, ref[1], 1e-10, 1e-14), "grad_h = (p - q) / N_kept @ W, and 0 on ignored rows"
    assert _close(gW, ref[2], 1e-10, 1e-14), "grad_W = ((p - q) / N_kept)^T @ h, summed over chunks"


def test_b5_chunking_is_invisible_with_uneven_padding():
    h, W, t = _lce_data(41, 23, 6, seed=51, pad=0.3)
    t[:10] = -100                                            # the first chunks are pure padding
    ref = _torch_lce(h, W, t, eps=0.05)
    for chunk in (1, 4, 10, 64):
        loss, gh, gW = ex.linear_cross_entropy(h, W, t, label_smoothing=0.05, chunk_size=chunk)
        assert math.isclose(loss, ref[0], rel_tol=1e-12), f"chunk_size={chunk}: divide by the batch's N_kept, not the chunk's"
        assert _close(gh, ref[1], 1e-10, 1e-14) and _close(gW, ref[2], 1e-10, 1e-14), f"chunk_size={chunk}"


def test_b5_peak_memory_stays_far_below_the_logits():
    N, V, D = 4096, 2048, 16
    h, W, t = _lce_data(N, V, D, seed=52)
    tracemalloc.start()
    try:
        loss, gh, gW = ex.linear_cross_entropy(h, W, t, label_smoothing=0.1, chunk_size=128)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    full = N * V * 8
    assert peak < 0.25 * full, f"peak {peak / 2**20:.1f} MB; the full logits would be {full / 2**20:.0f} MB"
    ref = _torch_lce(h, W, t, eps=0.1)
    assert math.isclose(loss, ref[0], rel_tol=1e-11) and _close(gW, ref[2], 1e-9, 1e-14)


def test_b5_stable_for_huge_logits():
    h, W, t = _lce_data(30, 11, 4, seed=53, scale=2000.0)  # logits of size ~1e4
    with np.errstate(over="raise", invalid="raise"):
        loss, gh, gW = ex.linear_cross_entropy(h, W, t, label_smoothing=0.2, chunk_size=8)
    ref = _torch_lce(h, W, t, eps=0.2)
    assert np.isfinite(loss) and math.isclose(loss, ref[0], rel_tol=1e-12), "subtract each row's max logit"
    assert _close(gh, ref[1], 1e-10, 1e-9) and _close(gW, ref[2], 1e-10, 1e-9)


def test_b5_custom_ignore_index_and_all_ignored():
    h, W, t = _lce_data(20, 9, 5, seed=54, pad=0.0)
    t[::3] = 4                                              # ignore_index = 4 is also a real class id
    loss, gh, gW = ex.linear_cross_entropy(h, W, t, ignore_index=4, chunk_size=6)
    ref = _torch_lce(h, W, t, ignore_index=4)
    assert math.isclose(loss, ref[0], rel_tol=1e-12) and _close(gh, ref[1], 1e-10, 1e-14), \
        "use the ignore_index argument, not a hard-coded -100"
    loss, gh, gW = ex.linear_cross_entropy(h, W, np.full(20, -100), chunk_size=6)
    assert loss == 0.0 and not gh.any() and not gW.any(), "all rows ignored: (0.0, zeros, zeros)"


# ===========================================================================
# Weighted score: python exams/e1/test_exam.py
# ===========================================================================
if __name__ == "__main__":
    tally = {k: [0, 0] for k in POINTS}

    class _Tally:
        def pytest_runtest_logreport(self, report):
            key = report.nodeid.split("::")[-1].split("_")[1]           # test_b3_... -> b3
            if key in tally and (report.when == "call" or (report.when == "setup" and report.outcome != "passed")):
                tally[key][1] += 1                                     # one count per test
                tally[key][0] += report.outcome == "passed"

    pytest.main([__file__, "-q", "-p", "no:cacheprovider"], plugins=[_Tally()])
    total = 0.0
    print(f"\n{'problem':<8} {'tests':>7} {'points':>8}")
    for key, pts in POINTS.items():
        passed, ran = tally[key]
        score = pts * passed / ran if ran else 0.0
        total += score
        print(f"{key.upper():<8} {passed:>3}/{ran:<3} {score:>5.1f}/{pts}")
    print(f"Part B: {total:.1f}/100  {'PASS' if total >= 80 else 'FAIL'} (pass mark 80)")
