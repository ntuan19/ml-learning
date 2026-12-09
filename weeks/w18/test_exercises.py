"""Tests for Week 18: run `pytest weeks/w18 -q`, or one exercise with `-k <name>`.

References used: closed-form Gaussian results (Bayes' rule for the DDPM posterior, the
marginal path of Gaussian data under the straight-line flow), PyTorch autograd, SciPy's
`linear_sum_assignment` and `sqrtm`, brute force over permutations, finite differences
for the continuity equation, and small cases you can check by hand. Every test fails
against the blank stubs and the buggy debug files; see `python check.py --verify weeks/w18`.
"""
import itertools
import math

import numpy as np
import pytest
import scipy.linalg
import torch

from mlgrade import load

ex = load(__file__)
dbg_ddpm = load(__file__, "debug_ddpm_sampler")
dbg_cfm = load(__file__, "debug_cfm_batch")

D64 = torch.float64


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# Gaussian data N(mu, s^2) under the straight-line path x_t = (1 - t) x0 + t x1:
# x_t ~ N(t mu, v_t) with v_t = t^2 s^2 + (1 - t)^2, so velocity and score are closed form.
MU, S = 1.5, 0.5


def _v(t):
    return t**2 * S**2 + (1 - t) ** 2


def _u_gauss(x, t):
    t = t.reshape(-1, *([1] * (x.ndim - 1)))
    return MU + (t * S**2 - (1 - t)) * (x - t * MU) / _v(t)


def _score_gauss(x, t):
    t = t.reshape(-1, *([1] * (x.ndim - 1)))
    return -(x - t * MU) / _v(t)


# ---------------------------------------------------------------------------
# Exercise 1: ddpm_schedule
# ---------------------------------------------------------------------------
def test_ddpm_schedule_shapes_and_dtype():
    out = ex.ddpm_schedule(1000)
    assert len(out) == 4, "return (betas, alphas, alpha_bars, posterior_var)"
    for name, v in zip(["betas", "alphas", "alpha_bars", "posterior_var"], out):
        assert v.shape == (1000,), f"{name} must have shape (T,)"
        assert v.dtype == D64, f"{name} must be float64: alpha_bar is a product of 1000 numbers"


def test_ddpm_schedule_linear_betas():
    betas, alphas, _, _ = ex.ddpm_schedule(1000, 1e-4, 0.02)
    assert math.isclose(betas[0].item(), 1e-4) and math.isclose(betas[-1].item(), 0.02), "beta_1 = 1e-4, beta_T = 0.02"
    assert torch.allclose(betas.diff(), torch.full((999,), (0.02 - 1e-4) / 999, dtype=D64)), "betas are linearly spaced"
    assert torch.allclose(alphas, 1 - betas), "alpha_t = 1 - beta_t"


def test_ddpm_schedule_alpha_bars_values():
    betas, _, abar, _ = ex.ddpm_schedule(1000)
    ref = np.cumprod(1 - np.linspace(1e-4, 0.02, 1000))
    assert np.allclose(abar.numpy(), ref, rtol=1e-12), "alpha_bar_t = prod_{s<=t} (1 - beta_s)"
    assert math.isclose(abar[0].item(), 1 - 1e-4), "alpha_bar_1 = alpha_1: index 0 holds step t = 1"
    assert 4.0e-5 < abar[-1].item() < 4.1e-5, "alpha_bar_T is about 4.04e-5: x_T is almost pure noise"


def test_ddpm_schedule_small_hand_case():
    betas, alphas, abar, pvar = ex.ddpm_schedule(3, 0.1, 0.3)
    assert torch.allclose(betas, torch.tensor([0.1, 0.2, 0.3], dtype=D64))
    assert torch.allclose(abar, torch.tensor([0.9, 0.72, 0.504], dtype=D64)), "0.9, 0.9*0.8, 0.9*0.8*0.7"
    # beta_tilde_2 = (1 - 0.9) / (1 - 0.72) * 0.2 = 1/14 ; beta_tilde_3 = 0.28 / 0.496 * 0.3
    assert torch.allclose(pvar, torch.tensor([0.0, 0.2 * 0.1 / 0.28, 0.3 * 0.28 / 0.496], dtype=D64)), \
        "posterior_var = (1 - abar_{t-1}) / (1 - abar_t) * beta_t with abar_0 = 1"


def test_ddpm_schedule_posterior_var_properties():
    betas, _, _, pvar = ex.ddpm_schedule(1000)
    assert pvar[0].item() == 0.0, "beta_tilde_1 = 0: at t = 1 the posterior is a point mass at x_0"
    assert bool((pvar[1:] > 0).all()) and bool((pvar <= betas).all()), "0 < beta_tilde_t <= beta_t for t > 1"


# ---------------------------------------------------------------------------
# Exercise 2: q_sample
# ---------------------------------------------------------------------------
def test_q_sample_matches_formula_per_example():
    _, _, abar, _ = ex.ddpm_schedule(1000)
    x0 = torch.randn(5, 3, 4, 4, generator=_gen(1))
    noise = torch.randn(5, 3, 4, 4, generator=_gen(2))
    t = torch.tensor([1, 10, 250, 999, 1000])
    out = ex.q_sample(x0, t, noise, abar)
    for i in range(5):
        a = abar[t[i] - 1].item()
        ref = math.sqrt(a) * x0[i] + math.sqrt(1 - a) * noise[i]
        assert torch.allclose(out[i], ref, atol=1e-6), f"example {i} (t = {t[i].item()}) must use its own alpha_bar_t"


def test_q_sample_first_step_index():
    _, _, abar, _ = ex.ddpm_schedule(1000)
    x0, noise = torch.ones(2, 3, dtype=D64), torch.ones(2, 3, dtype=D64)
    out = ex.q_sample(x0, torch.tensor([1, 1]), noise, abar)
    ref = math.sqrt(1 - 1e-4) + math.sqrt(1e-4)
    assert torch.allclose(out, torch.full_like(out, ref)), "t = 1 reads alpha_bar at index 0 (off-by-one?)"


def test_q_sample_shape_and_dtype():
    _, _, abar, _ = ex.ddpm_schedule(1000)
    x0 = torch.randn(4, 3, 8, 8)
    out = ex.q_sample(x0, torch.tensor([5, 50, 500, 900]), torch.randn_like(x0), abar)
    assert out.shape == x0.shape and out.dtype == torch.float32, "keep x0's shape and dtype (float32 here)"


def test_q_sample_moments():
    _, _, abar, _ = ex.ddpm_schedule(1000)
    n = 200_000
    x0 = torch.full((n,), 2.0, dtype=D64)
    t = torch.full((n,), 300)
    out = ex.q_sample(x0, t, torch.randn(n, generator=_gen(3), dtype=D64), abar)
    a = abar[299].item()
    assert abs(out.mean().item() - 2 * math.sqrt(a)) < 0.01, "mean of q(x_t | x_0) is sqrt(abar_t) x_0"
    assert abs(out.var().item() - (1 - a)) < 0.01, "variance of q(x_t | x_0) is 1 - abar_t"


def test_q_sample_variance_preserving():
    _, _, abar, _ = ex.ddpm_schedule(1000)
    n = 200_000
    x0 = torch.randn(n, generator=_gen(4), dtype=D64)
    out = ex.q_sample(x0, torch.full((n,), 600), torch.randn(n, generator=_gen(5), dtype=D64), abar)
    assert abs(out.var().item() - 1.0) < 0.02, "unit-variance data stay unit variance: abar + (1 - abar) = 1"


# ---------------------------------------------------------------------------
# Exercise 3: q_posterior
# ---------------------------------------------------------------------------
def _bayes_posterior(x0, xt, t, betas, abar):
    """Bayes' rule with prior q(x_{t-1}|x_0) and likelihood q(x_t|x_{t-1}); t >= 2, scalars."""
    b, a, ap = betas[t - 1].item(), 1 - betas[t - 1].item(), abar[t - 2].item()
    prec = 1 / (1 - ap) + a / b
    mean = (math.sqrt(ap) * x0 / (1 - ap) + math.sqrt(a) * xt / b) / prec
    return mean, 1 / prec


def test_q_posterior_matches_bayes_rule():
    betas, _, abar, _ = ex.ddpm_schedule(1000)
    x0 = torch.tensor([[0.3, -1.0], [2.0, 0.5], [-0.7, 1.2]], dtype=D64)
    xt = torch.tensor([[1.1, 0.2], [-0.4, 0.9], [0.0, -2.0]], dtype=D64)
    t = torch.tensor([2, 37, 800])
    mean, var = ex.q_posterior(x0, xt, t, betas, abar)
    for i in range(3):
        for j in range(2):
            m, v = _bayes_posterior(x0[i, j].item(), xt[i, j].item(), t[i].item(), betas, abar)
            assert math.isclose(mean[i, j].item(), m, rel_tol=1e-9, abs_tol=1e-12), f"mean wrong at t = {t[i].item()} (eq. 7)"
            assert math.isclose(var[i, 0].item(), v, rel_tol=1e-9), f"variance wrong at t = {t[i].item()} (eq. 7)"


def test_q_posterior_t1_is_point_mass():
    betas, _, abar, _ = ex.ddpm_schedule(1000)
    x0, xt = torch.randn(3, 4, dtype=D64), torch.randn(3, 4, dtype=D64)
    mean, var = ex.q_posterior(x0, xt, torch.tensor([1, 1, 1]), betas, abar)
    assert torch.allclose(mean, x0) and torch.all(var == 0), "with abar_0 = 1 the posterior at t = 1 is x_0 exactly"


def test_q_posterior_variance_shape_and_values():
    betas, _, abar, pvar = ex.ddpm_schedule(1000)
    x0 = torch.randn(4, 3, 5, 5)
    t = torch.tensor([3, 30, 300, 1000])
    mean, var = ex.q_posterior(x0, torch.randn_like(x0), t, betas, abar)
    assert mean.shape == x0.shape and mean.dtype == torch.float32, "mean keeps x0's shape and dtype"
    assert var.shape == (4, 1, 1, 1), "variance is (B, 1, ..., 1) so it broadcasts against the mean"
    assert torch.allclose(var.flatten().double(), pvar[t - 1], rtol=1e-6), "variance must equal beta_tilde_t"


def test_q_posterior_mean_is_unbiased_for_x_t_minus_1():
    # E[x_{t-1} | x_t, x_0] averaged over x_t equals E[x_{t-1} | x_0] = sqrt(abar_{t-1}) x_0.
    betas, _, abar, _ = ex.ddpm_schedule(1000)
    n, t = 200_000, 100
    g = _gen(6)
    x0 = torch.full((n,), 1.0, dtype=D64)
    x_prev = math.sqrt(abar[t - 2].item()) * x0 + math.sqrt(1 - abar[t - 2].item()) * torch.randn(n, generator=g, dtype=D64)
    xt = math.sqrt(1 - betas[t - 1].item()) * x_prev + math.sqrt(betas[t - 1].item()) * torch.randn(n, generator=g, dtype=D64)
    mean, var = ex.q_posterior(x0, xt, torch.full((n,), t), betas, abar)
    assert abs(mean.mean().item() - math.sqrt(abar[t - 2].item())) < 2e-3, "posterior mean averages to sqrt(abar_{t-1}) x_0"
    resid = (x_prev - mean).var().item()
    assert abs(resid / var[0].item() - 1) < 0.02, "residual variance of x_{t-1} around the mean is beta_tilde_t"


# ---------------------------------------------------------------------------
# Exercise 4: convert_prediction
# ---------------------------------------------------------------------------
def _path_example(alpha, sigma, dalpha, dsigma, seed=0):
    g = _gen(seed)
    x0 = torch.randn(4, 3, 2, 2, generator=g, dtype=D64)
    eps = torch.randn(4, 3, 2, 2, generator=g, dtype=D64)
    xt = alpha * x0 + sigma * eps
    truth = {"eps": eps, "x0": x0, "v": dalpha * x0 + dsigma * eps, "score": -eps / sigma}
    return xt, truth


@pytest.mark.parametrize("kind", ["eps", "x0", "v", "score"])
def test_convert_prediction_recovers_all_four(kind):
    a, s, da, ds = 0.8, 0.6, -0.9, 1.2                     # a generic (non-linear) Gaussian path
    xt, truth = _path_example(a, s, da, ds)
    out = ex.convert_prediction(truth[kind], kind, xt, a, s, da, ds)
    for k in ["eps", "x0", "v", "score"]:
        assert torch.allclose(out[k], truth[k], atol=1e-10), f"from {kind!r}: {k!r} is wrong"


def test_convert_prediction_linear_path_identity():
    t = 0.3
    xt, truth = _path_example(t, 1 - t, 1.0, -1.0, seed=1)
    out = ex.convert_prediction(truth["v"], "v", xt, t, 1 - t, 1.0, -1.0)
    assert torch.allclose(out["x0"], xt + (1 - t) * truth["v"], atol=1e-10), "linear path: x0 = x_t + (1 - t) v"
    assert torch.allclose(out["eps"], xt - t * truth["v"], atol=1e-10), "linear path: eps = x_t - t v"


def test_convert_prediction_tensor_coefficients_broadcast():
    t = torch.tensor([0.1, 0.4, 0.7, 0.95], dtype=D64).view(4, 1, 1, 1)
    a, s = torch.cos(0.5 * math.pi * (1 - t)), torch.sin(0.5 * math.pi * (1 - t))   # a trigonometric path
    da, ds = 0.5 * math.pi * s, -0.5 * math.pi * a
    xt, truth = _path_example(a, s, da, ds, seed=2)
    out = ex.convert_prediction(truth["eps"], "eps", xt, a, s, da, ds)
    assert torch.allclose(out["v"], truth["v"], atol=1e-10), "per-example (B,1,1,1) coefficients must broadcast"


def test_convert_prediction_unknown_kind():
    with pytest.raises(ValueError):
        ex.convert_prediction(torch.zeros(1), "noise", torch.zeros(1), 0.5, 0.5, 1.0, -1.0)


# ---------------------------------------------------------------------------
# Exercise 5: cfm_path
# ---------------------------------------------------------------------------
def test_cfm_path_endpoints():
    x0, x1 = torch.randn(3, 2, 4, 4, generator=_gen(1)), torch.randn(3, 2, 4, 4, generator=_gen(2))
    xt, _ = ex.cfm_path(x0, x1, torch.zeros(3))
    assert torch.allclose(xt, x0), "t = 0 is noise"
    xt, _ = ex.cfm_path(x0, x1, torch.ones(3))
    assert torch.allclose(xt, x1), "t = 1 is data when sigma_min = 0"
    xt, _ = ex.cfm_path(x0, x1, torch.ones(3), sigma_min=0.1)
    assert torch.allclose(xt, x1 + 0.1 * x0, atol=1e-6), "t = 1 with sigma_min: x1 + sigma_min x0 (eq. 22)"


def test_cfm_path_target_is_time_derivative():
    x0, x1 = torch.randn(4, 5, dtype=D64), torch.randn(4, 5, dtype=D64)
    t = torch.tensor([0.1, 0.35, 0.6, 0.9], dtype=D64, requires_grad=True)
    xt, ut = ex.cfm_path(x0, x1, t, sigma_min=0.05)
    dxdt = torch.stack([torch.autograd.grad(xt[:, j].sum(), t, retain_graph=True)[0] for j in range(5)], dim=1)
    assert torch.allclose(dxdt, ut.detach(), atol=1e-10), "u_t must be d/dt psi_t(x0)"


def test_cfm_path_matches_eq21_field():
    x0, x1 = torch.randn(6, 3, dtype=D64), torch.randn(6, 3, dtype=D64)
    t = torch.linspace(0.0, 0.95, 6, dtype=D64)
    sm = 0.02
    xt, ut = ex.cfm_path(x0, x1, t, sigma_min=sm)
    ref = (x1 - (1 - sm) * xt) / (1 - (1 - sm) * t[:, None])
    assert torch.allclose(ut, ref, atol=1e-10), "u_t(x | x1) = (x1 - (1 - sigma_min) x) / (1 - (1 - sigma_min) t) at x = x_t"


def test_cfm_path_per_example_times_and_dtype():
    x0, x1 = torch.zeros(2, 3, 4, 4), torch.ones(2, 3, 4, 4)
    xt, ut = ex.cfm_path(x0, x1, torch.tensor([0.25, 0.75]))
    assert xt.dtype == torch.float32 and ut.shape == x1.shape
    assert torch.allclose(xt[0], torch.full((3, 4, 4), 0.25)) and torch.allclose(xt[1], torch.full((3, 4, 4), 0.75)), \
        "each example uses its own t, broadcast over channels and pixels"
    assert torch.allclose(ut, torch.ones_like(ut)), "u = x1 - x0 for sigma_min = 0"
    xt, ut = ex.cfm_path(x0, x1, torch.tensor([0.25, 0.75], dtype=D64))
    assert xt.dtype == torch.float32 and ut.dtype == torch.float32, \
        "float64 times must not promote float32 images to float64: cast t to x1's dtype"


# ---------------------------------------------------------------------------
# Exercise 6: ode_solve
# ---------------------------------------------------------------------------
def _decay_field(x, t):
    return -x * (1 + t).reshape(-1, *([1] * (x.ndim - 1)))   # x(t) = x0 exp(-(t + t^2/2))


def _solve_error(method, n):
    x0 = torch.ones(2, 1, dtype=D64)
    x1, _ = ex.ode_solve(_decay_field, x0, n, method)
    return (x1 - math.exp(-1.5)).abs().max().item()


@pytest.mark.parametrize("method,order", [("euler", 1), ("midpoint", 2), ("heun", 2), ("rk4", 4)])
def test_ode_solve_convergence_order(method, order):
    ratio = _solve_error(method, 20) / _solve_error(method, 40)
    assert abs(math.log2(ratio) - order) < 0.25, f"{method}: halving h should cut the error by 2^{order}, got {ratio:.2f}"


def test_ode_solve_nfe_counts():
    x0 = torch.zeros(3, 2)
    for method, per_step in [("euler", 1), ("midpoint", 2), ("heun", 2), ("rk4", 4)]:
        _, nfe = ex.ode_solve(lambda x, t: torch.ones_like(x), x0, 7, method)
        assert nfe == 7 * per_step, f"{method} uses {per_step} evaluations per step"


def test_ode_solve_call_times():
    calls = {}
    for method in ["euler", "midpoint", "heun"]:
        seen = []

        def v(x, t):
            assert t.shape == (x.shape[0],) and t.dtype == x.dtype, "call v with t of shape (B,) in x's dtype"
            seen.append(round(t[0].item(), 6))
            return torch.zeros_like(x)

        ex.ode_solve(v, torch.zeros(3, 2, dtype=D64), 4, method)
        calls[method] = seen
    assert calls["euler"] == [0.0, 0.25, 0.5, 0.75], "Euler evaluates at the left end of each step"
    assert calls["midpoint"][:2] == [0.0, 0.125], "midpoint evaluates at t and t + h/2"
    assert calls["heun"][:2] == [0.0, 0.25], "Heun evaluates at t and t + h"


def test_ode_solve_backward_inverts_forward():
    x0 = torch.randn(5, 2, dtype=D64)
    x1, _ = ex.ode_solve(_decay_field, x0, 50, "rk4")
    back, _ = ex.ode_solve(_decay_field, x1, 50, "rk4", t0=1.0, t1=0.0)
    assert torch.allclose(back, x0, atol=1e-8), "integrating from t = 1 back to 0 must recover x0 (h < 0)"


def test_ode_solve_euler_on_straight_flow_is_exact():
    # The CFM velocity of a single pair is constant (x1 - x0): one Euler step lands on x1.
    x0, x1 = torch.randn(4, 3), torch.randn(4, 3)
    out, nfe = ex.ode_solve(lambda x, t: x1 - x0, x0, 1, "euler")
    assert nfe == 1 and torch.allclose(out, x1, atol=1e-6), "straight paths need a single Euler step"


def test_ode_solve_unknown_method():
    with pytest.raises(ValueError):
        ex.ode_solve(lambda x, t: x, torch.zeros(1, 1), 2, "leapfrog")


# ---------------------------------------------------------------------------
# Exercise 7: sde_sample
# ---------------------------------------------------------------------------
def _sde_moments(sigma, n_steps=200, n=20_000, seed=0):
    g = _gen(seed)
    x0 = torch.randn(n, 1, generator=g, dtype=D64)
    x = ex.sde_sample(_u_gauss, _score_gauss, x0, n_steps, sigma, generator=g)
    return x.mean().item(), x.std().item()


def test_sde_sample_zero_noise_is_euler():
    x0 = torch.randn(64, 1, dtype=D64)
    a = ex.sde_sample(_u_gauss, _score_gauss, x0, 30, 0.0, generator=_gen(1))
    b, _ = ex.ode_solve(_u_gauss, x0, 30, "euler")
    assert torch.allclose(a, b, atol=1e-12), "sigma = 0 must reduce to Euler on dX = u dt"


@pytest.mark.parametrize("sigma", [0.5, 1.0])
def test_sde_sample_keeps_marginals(sigma):
    mean, std = _sde_moments(sigma)
    assert abs(mean - MU) < 0.03, f"sigma = {sigma}: samples must have mean {MU}, got {mean:.3f}"
    assert abs(std - S) < 0.03, f"sigma = {sigma}: samples must have std {S}, got {std:.3f} (check sigma^2/2 and sqrt(h))"


def test_sde_sample_time_dependent_sigma():
    seen = []

    def sigma(t):
        seen.append(t)
        return 2.0 * (1.0 - t)

    mean, std = _sde_moments(sigma)
    assert len(seen) == 200 and seen[0] == 0.0, "sigma(t) is called once per step, starting at t = 0"
    assert abs(mean - MU) < 0.03 and abs(std - S) < 0.03, f"sigma_t = 2(1 - t): got mean {mean:.3f}, std {std:.3f}"


def test_sde_sample_uses_generator():
    a = _sde_moments(1.0, n_steps=20, n=100, seed=7)
    b = _sde_moments(1.0, n_steps=20, n=100, seed=7)
    c = _sde_moments(1.0, n_steps=20, n=100, seed=8)
    assert a == b and a != c, "draw the Brownian increments from `generator` so runs are reproducible"


def test_sde_sample_pure_noise_is_brownian_motion():
    # With u = score = 0 the SDE is dX = sigma_t dW, so X_1 has variance sum_k sigma(t_k)^2 h on the grid t_k = k h.
    seen = []

    def zero(x, t):
        assert t.shape == (x.shape[0],) and t.dtype == x.dtype, "call u and score with t of shape (B,) in x's dtype"
        seen.append(round(t[0].item(), 12))
        return torch.zeros_like(x)

    x0 = torch.zeros(40_000, 1, dtype=D64)
    x = ex.sde_sample(zero, zero, x0, 4, 1.5, generator=_gen(11))
    assert sorted(set(seen)) == [0.0, 0.25, 0.5, 0.75], "u and score are evaluated at the left ends t_k = k h"
    assert abs(x.var().item() / 2.25 - 1) < 0.03, "each of the 4 steps, the last one included, adds variance sigma^2 h"
    x = ex.sde_sample(zero, zero, x0, 4, lambda t: t, generator=_gen(12))
    assert abs(x.var().item() / (14 / 64) - 1) < 0.03, "sigma_t = t, read at t_k = k h: Var = sum_k (k h)^2 h = 14/64"


# ---------------------------------------------------------------------------
# Exercise 8: minibatch_ot_pairs
# ---------------------------------------------------------------------------
def test_minibatch_ot_pairs_is_permutation():
    perm = ex.minibatch_ot_pairs(torch.randn(16, 3, 2, 2), torch.randn(16, 3, 2, 2))
    assert perm.dtype == torch.int64 and perm.shape == (16,)
    assert torch.equal(torch.sort(perm).values, torch.arange(16)), "each noise sample is used exactly once"


def test_minibatch_ot_pairs_matches_brute_force():
    g = _gen(3)
    for trial in range(3):
        x0, x1 = torch.randn(6, 2, generator=g), torch.randn(6, 2, generator=g) * 2 + 1
        perm = ex.minibatch_ot_pairs(x0, x1)
        cost = ((x0[perm] - x1) ** 2).sum().item()
        best = min(((x0[list(p)] - x1) ** 2).sum().item() for p in itertools.permutations(range(6)))
        assert math.isclose(cost, best, rel_tol=1e-6), f"trial {trial}: cost {cost:.4f} is not the optimum {best:.4f}"


def test_minibatch_ot_pairs_1d_is_monotone():
    x0, x1 = torch.randn(50, 1, generator=_gen(4)), torch.randn(50, 1, generator=_gen(5))
    perm = ex.minibatch_ot_pairs(x0, x1)
    order = torch.argsort(x1[:, 0])
    assert bool((x0[perm][order, 0].diff() >= 0).all()), "in 1D the optimal pairing matches sorted noise to sorted data"


def test_minibatch_ot_pairs_beats_identity():
    x0, x1 = torch.randn(64, 8, generator=_gen(6)), torch.randn(64, 8, generator=_gen(7))
    perm = ex.minibatch_ot_pairs(x0, x1)
    assert ((x0[perm] - x1) ** 2).sum() < 0.8 * ((x0 - x1) ** 2).sum(), "OT pairs are much closer than random pairs"


# ---------------------------------------------------------------------------
# Exercise 9: marginal_velocity
# ---------------------------------------------------------------------------
def _naive_marginal(x, t, data, sm):
    s = 1 - (1 - sm) * t
    out = []
    for xi in x:
        w = torch.exp(-((xi - t * data) ** 2).sum(-1) / (2 * s**2))
        w = w / w.sum()
        cond = (data - (1 - sm) * xi) / s
        out.append((w[:, None] * cond).sum(0))
    return torch.stack(out)


def test_marginal_velocity_single_point_is_conditional():
    x1 = torch.tensor([[2.0, -1.0]], dtype=D64)
    x = torch.randn(5, 2, dtype=D64)
    out = ex.marginal_velocity(x, 0.4, x1, sigma_min=0.01)
    ref = (x1 - 0.99 * x) / (1 - 0.99 * 0.4)
    assert torch.allclose(out, ref, atol=1e-10), "with one data point the marginal field is the conditional one (eq. 21)"


def test_marginal_velocity_matches_naive_reference():
    g = _gen(8)
    data = torch.randn(7, 3, generator=g, dtype=D64)
    x = torch.randn(9, 3, generator=g, dtype=D64)
    for t in [0.0, 0.3, 0.8]:
        out = ex.marginal_velocity(x, t, data, sigma_min=0.0)
        assert torch.allclose(out, _naive_marginal(x, t, data, 0.0), atol=1e-10), f"wrong at t = {t} (eq. 8 weights?)"


def test_marginal_velocity_per_example_times():
    data = torch.randn(4, 2, dtype=D64)
    x = torch.randn(3, 2, dtype=D64)
    t = torch.tensor([0.1, 0.5, 0.9], dtype=D64)
    out = ex.marginal_velocity(x, t, data)
    for i in range(3):
        ref = ex.marginal_velocity(x[i : i + 1], t[i].item(), data)
        assert torch.allclose(out[i : i + 1], ref, atol=1e-12), "a (B,) tensor of times means one time per row"


def test_marginal_velocity_continuity_equation():
    # d/dt p_t + d/dx (p_t u_t) = 0 for p_t = mean_i N(x; t x1_i, s_t^2), checked by central differences.
    data = torch.tensor([[-1.0], [0.5], [2.0]], dtype=D64)
    sm = 0.1
    x = torch.linspace(-3, 3, 13, dtype=D64)[:, None]

    def p(x, t):
        s = 1 - (1 - sm) * t
        return torch.exp(-((x - t * data.T) ** 2) / (2 * s**2)).mean(1, keepdim=True) / (s * math.sqrt(2 * math.pi))

    t, h = 0.6, 1e-4
    dpdt = (p(x, t + h) - p(x, t - h)) / (2 * h)
    flux = lambda xx: p(xx, t) * ex.marginal_velocity(xx, t, data, sigma_min=sm)
    dflux = (flux(x + h) - flux(x - h)) / (2 * h)
    assert torch.allclose(dpdt + dflux, torch.zeros_like(x), atol=1e-6), "the marginal field must satisfy the continuity equation"


def test_marginal_velocity_flow_reproduces_data():
    data = torch.tensor([[-2.0, 0.0], [2.0, 1.0], [0.0, -2.0]], dtype=D64)
    x0 = torch.randn(200, 2, generator=_gen(9), dtype=D64)
    x1, _ = ex.ode_solve(lambda x, t: ex.marginal_velocity(x, t, data), x0, 200, "midpoint")
    dist = torch.cdist(x1, data).min(1).values
    assert dist.max().item() < 0.05, "integrating the exact marginal field lands every sample on a training point"


def test_marginal_velocity_stable_near_t1_and_far_away():
    data = torch.tensor([[0.0, 0.0], [3.0, 3.0]], dtype=torch.float32)
    x = torch.tensor([[60.0, -40.0], [2.9, 3.1], [0.01, -0.01]], dtype=torch.float32)
    out = ex.marginal_velocity(x, 1 - 1e-6, data)
    assert torch.isfinite(out).all(), "use logits and a max-subtracted softmax: raw exp underflows to 0/0"
    assert out.dtype == torch.float32
    out = ex.marginal_velocity(x, 0.999, data)
    ref = (data[[1, 1, 0]] - x) / 0.001
    assert torch.allclose(out, ref, rtol=1e-3), "near t = 1 each point is pulled to its nearest scaled data point"


# ---------------------------------------------------------------------------
# Exercise 10: frechet_distance
# ---------------------------------------------------------------------------
def _random_cov(d, seed, n=None):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n or 3 * d, d))
    return np.cov(a, rowvar=False)


def test_frechet_distance_zero_for_identical():
    mu, cov = np.arange(8.0), _random_cov(8, 0)
    assert abs(ex.frechet_distance(mu, cov, mu, cov)) < 1e-8, "identical Gaussians are at distance 0"


def test_frechet_distance_matches_scipy_sqrtm():
    rng = np.random.default_rng(1)
    mu1, mu2 = rng.normal(size=10), rng.normal(size=10)
    s1, s2 = _random_cov(10, 2), _random_cov(10, 3) * 2.0
    ref = ((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(scipy.linalg.sqrtm(s1 @ s2).real)
    out = ex.frechet_distance(mu1, s1, mu2, s2)
    assert isinstance(out, float), "return a Python float"
    assert math.isclose(out, ref, rel_tol=1e-8), "d^2 = |mu1 - mu2|^2 + tr S1 + tr S2 - 2 tr (S1 S2)^1/2"


def test_frechet_distance_diagonal_closed_form():
    a, b = np.array([1.0, 4.0, 9.0, 0.25]), np.array([4.0, 1.0, 9.0, 1.0])
    mu1, mu2 = np.zeros(4), np.array([1.0, 0.0, 2.0, 0.0])
    ref = 5.0 + ((np.sqrt(a) - np.sqrt(b)) ** 2).sum()
    assert math.isclose(ex.frechet_distance(mu1, np.diag(a), mu2, np.diag(b)), ref, rel_tol=1e-12), \
        "for commuting (diagonal) covariances: |mu1 - mu2|^2 + sum (sqrt a - sqrt b)^2"


def test_frechet_distance_one_dimensional():
    out = ex.frechet_distance(np.array([1.0]), np.array([[4.0]]), np.array([3.0]), np.array([[0.25]]))
    assert math.isclose(out, 4.0 + (2.0 - 0.5) ** 2), "1D: (mu1 - mu2)^2 + (s1 - s2)^2"


def test_frechet_distance_singular_covariances():
    # 20 samples in 64 dimensions: rank-19 covariances, as with too few FID samples.
    s1, s2 = _random_cov(64, 4, n=20), _random_cov(64, 5, n=20)
    mu = np.zeros(64)
    out = ex.frechet_distance(mu, s1, mu, s2)
    assert isinstance(out, float) and math.isfinite(out) and out > 0, "singular covariances must give a finite, real distance"
    # Rounding in the ~45 zero eigenvalues leaves an error of a few 1e-6 even in float64.
    assert abs(ex.frechet_distance(mu, s1, mu, s1)) < 1e-4, "identical singular covariances are at distance 0"


_SQRTM = scipy.linalg.sqrtm


def test_frechet_distance_singular_exact_without_sqrtm(monkeypatch):
    # For S1 = A A^T and S2 = B B^T, tr (S1^1/2 S2 S1^1/2)^1/2 is the sum of the singular values of A^T B.
    def refuse(*args, **kwargs):
        raise AssertionError("don't take sqrtm of the non-symmetric S1 S2: use eigh on the symmetric S1^1/2 S2 S1^1/2")

    monkeypatch.setattr(scipy.linalg, "sqrtm", refuse)
    for name in dir(ex):                                   # also catch `from scipy.linalg import sqrtm`
        if getattr(ex, name) is _SQRTM:
            monkeypatch.setattr(ex, name, refuse)
    rng = np.random.default_rng(10)
    A, B = rng.normal(size=(64, 19)) / np.sqrt(19), rng.normal(size=(64, 12)) / np.sqrt(12)
    s1, s2 = A @ A.T, B @ B.T                                # rank 19 and rank 12 in 64 dimensions
    mu1, mu2 = rng.normal(size=64), rng.normal(size=64)
    ref = ((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.linalg.svd(A.T @ B, compute_uv=False).sum()
    out = ex.frechet_distance(mu1, s1, mu2, s2)
    assert isinstance(out, float) and abs(out - ref) < 1e-4, f"singular covariances: got {out:.6f}, exact {ref:.6f}"


def test_frechet_distance_symmetric():
    s1, s2 = _random_cov(12, 6), _random_cov(12, 7, n=15)
    mu1, mu2 = np.ones(12), np.zeros(12)
    assert math.isclose(ex.frechet_distance(mu1, s1, mu2, s2), ex.frechet_distance(mu2, s2, mu1, s1), rel_tol=1e-9)


# ---------------------------------------------------------------------------
# Debug drill: debug_ddpm_sampler
# ---------------------------------------------------------------------------
def test_debug_ddpm_sampler_matches_data_distribution():
    betas, abar = dbg_ddpm.make_schedule()
    x = dbg_ddpm.ddpm_sample(dbg_ddpm.gaussian_eps_oracle(MU, S, abar), (4000, 2), betas, _gen(0))
    assert abs(x.mean().item() - MU) < 0.03, "samples must have the data mean"
    assert abs(x.std().item() - S) < 0.03, f"samples must have the data std {S}, got {x.std().item():.3f}"


def test_debug_ddpm_sampler_step_noise_variance():
    # One reverse step from a fixed x_t: the spread of x_{t-1} must be sigma_t^2 = beta_t.
    betas = torch.full((2,), 0.2, dtype=D64)
    x = dbg_ddpm.ddpm_sample(lambda x, t: torch.zeros_like(x), (50_000,), betas, _gen(1))
    # x_2 ~ N(0, 1); step 2 adds noise with variance beta_2; step 1 is deterministic.
    expected = (1 / 0.8) * (1 / 0.8 + 0.2)              # var after both 1/sqrt(alpha) rescalings
    assert abs(x.var().item() / expected - 1) < 0.02, "reverse-step noise std must be sqrt(beta_t)"


# ---------------------------------------------------------------------------
# Debug drill: debug_cfm_batch
# ---------------------------------------------------------------------------
def test_debug_cfm_batch_target_matches_path():
    x1 = torch.randn(64, 3, 4, 4)
    xt, t, target = dbg_cfm.cfm_batch(x1, _gen(2))
    tb = t.view(-1, 1, 1, 1)
    assert torch.allclose(xt + (1 - tb) * target, x1, atol=1e-5), \
        "following the target velocity from x_t for the remaining time 1 - t must land on x1"


def test_debug_cfm_batch_samples_find_both_modes():
    model, _ = dbg_cfm.train(steps=1500)
    x = dbg_cfm.sample(model)
    near = ((x.abs() - 2).abs() < 0.6).float().mean().item()
    assert near > 0.8, f"only {near:.2f} of samples are near a mode: the model learned a blurred field"
