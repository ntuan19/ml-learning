"""Tests for Week H2: run `pytest weeks/h2 -q`, or one exercise with `-k <name>`.

References used: PyTorch autograd and torch.func in float64 (jvp, vjp, hessian,
jacobian, linalg.solve), the worked example in Table 2 of Baydin et al. (2018),
closed-form derivatives, and brute force on small cases. Every test fails
against the blank stubs and the buggy debug files; see
`python check.py --verify weeks/h2`.
"""
import math

import numpy as np
import pytest
import torch

from mlgrade import load

ex = load(__file__)
dbg_graph = load(__file__, "debug_sgd_graph")
dbg_nan = load(__file__, "debug_pairwise_nan")

F64 = torch.float64   # every reference runs in double precision


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _torch_derivs(fn, x0: float, order: int) -> list[float]:
    """[f(x0), f'(x0), ..., f^(order)(x0)] by nesting torch.autograd.grad."""
    x = torch.tensor(x0, dtype=F64, requires_grad=True)
    y = fn(x)
    out = [float(y.detach())]
    for _ in range(order):
        (y,) = torch.autograd.grad(y, x, create_graph=True)
        out.append(float(y.detach()))
    return out


# ---------------------------------------------------------------------------
# Exercise 1: Dual numbers
# ---------------------------------------------------------------------------
def test_dual_reproduces_survey_table2():
    # y = ln(x1) + x1 x2 - sin(x2) at (2, 5); Table 2 seeds x1' = 1, Table 3 gives dy/dx2 = 1.716
    f = lambda a, b: a.log() + a * b - b.sin()
    y = f(ex.Dual(2.0, 1.0), ex.Dual(5.0, 0.0))
    assert isinstance(y, ex.Dual)
    assert abs(y.primal - (math.log(2) + 10 - math.sin(5))) < 1e-12 and abs(y.primal - 11.652) < 1e-3
    assert abs(y.tangent - 5.5) < 1e-12, "dy/dx1 = 1/x1 + x2 = 5.5 (Table 2)"
    y2 = f(ex.Dual(2.0, 0.0), ex.Dual(5.0, 1.0))
    assert abs(y2.tangent - (2 - math.cos(5))) < 1e-12, "dy/dx2 = x1 - cos(x2) = 1.716 (Table 3)"


def test_dual_reflected_operators():
    # a plain number on the left: 1 - 3 / x + 2 ** x - x / 4, and 5 * x + 1
    y, dy = ex.derivative(lambda x: 1 - 3 / x + 2 ** x - x / 4, 2.0)
    assert abs(y - (1 - 1.5 + 4 - 0.5)) < 1e-12
    assert abs(dy - (3 / 4 + 4 * math.log(2) - 0.25)) < 1e-12, "check __rsub__, __rtruediv__ and __rpow__"
    y, dy = ex.derivative(lambda x: 5 * x + 1 - (-x), 3.0)
    assert (y, dy) == (19.0, 6.0)
    assert isinstance(y, float) and isinstance(dy, float)
    y, dy = ex.derivative(lambda x: 3, 1.0)                     # f ignores x and returns a plain int
    assert (y, dy) == (3.0, 0.0) and isinstance(y, float) and isinstance(dy, float), \
        "a constant function has derivative 0.0; return floats, not the int f returned"


def test_dual_power_rules():
    y, dy = ex.derivative(lambda x: x ** x, 2.0)
    assert abs(y - 4) < 1e-12 and abs(dy - 4 * (math.log(2) + 1)) < 1e-12, "d/dx x^x = x^x (ln x + 1)"
    y, dy = ex.derivative(lambda x: x ** 3, -2.0)
    assert (y, dy) == (-8.0, 12.0), "Dual ** number must not go through log: negative bases are fine"
    y, dy = ex.derivative(lambda x: x ** 0.5 + x ** 0, 4.0)
    assert abs(y - 3) < 1e-12 and abs(dy - 0.25) < 1e-12


def test_dual_logistic_map_matches_closed_form():
    # survey Figure 2: l_{n+1} = 4 l_n (1 - l_n), l_1 = x, f(x) = l_4
    def l4(x):
        v = x
        for _ in range(3):
            v = 4 * v * (1 - v)
        return v

    closed = lambda x: 64 * x * (1 - x) * (1 - 2 * x) ** 2 * (1 - 8 * x + 8 * x ** 2) ** 2
    for x0 in (0.1, 0.37, 0.8):
        y, dy = ex.derivative(l4, x0)
        ref = _torch_derivs(closed, x0, 1)
        assert abs(y - ref[0]) < 1e-12 and abs(dy - ref[1]) < 1e-9, f"logistic map derivative at {x0}"


def test_dual_differentiates_through_control_flow():
    def newton_sqrt(a):                    # 30 Newton steps: differentiating the algorithm
        y = a
        for _ in range(30):
            y = 0.5 * (y + a / y)
        return y

    y, dy = ex.derivative(newton_sqrt, 2.0)
    assert abs(y - math.sqrt(2)) < 1e-14 and abs(dy - 0.5 / math.sqrt(2)) < 1e-12
    piecewise = lambda x: x * x if x > 1 else -x
    assert ex.derivative(piecewise, 2.0) == (4.0, 4.0)
    assert ex.derivative(piecewise, 0.5) == (-0.5, -1.0), "comparisons must compare primals"

    def halve_until_small(x):
        while x >= 0.1:
            x = x * 0.5
        return x

    y, dy = ex.derivative(halve_until_small, 3.0)   # 3 -> 1.5 -> ... -> 0.09375 after 5 halvings
    assert abs(y - 0.09375) < 1e-15 and abs(dy - 1 / 32) < 1e-15


def test_dual_elementary_functions_vs_torch():
    f = lambda x: x.sqrt().tanh() * x.log().cos() + x.sin().exp() / x - x.cos()
    for x0 in (0.4, 1.3, 2.9):
        y, dy = ex.derivative(f, x0)
        ref = _torch_derivs(lambda t: torch.tanh(torch.sqrt(t)) * torch.cos(torch.log(t))
                            + torch.exp(torch.sin(t)) / t - torch.cos(t), x0, 1)
        assert abs(y - ref[0]) < 1e-12 and abs(dy - ref[1]) < 1e-12, f"exp/log/sin/cos/tanh/sqrt at {x0}"


# ---------------------------------------------------------------------------
# Exercise 2: fast_gradcheck
# ---------------------------------------------------------------------------
def _tanh_layer(seed=0):
    A = _rng(seed).normal(size=(4, 5))
    f = lambda x: np.tanh(A @ x)
    vjp = lambda x, u: A.T @ ((1 - np.tanh(A @ x) ** 2) * u)
    return A, f, vjp


def test_gradcheck_accepts_a_correct_vjp():
    _, f, vjp = _tanh_layer()
    x = _rng(1).normal(size=5)
    err = ex.fast_gradcheck(f, vjp, x)
    assert isinstance(err, float) and err < 1e-7, "a correct VJP must pass the dot-product test"


def test_gradcheck_rejects_untransposed_vjp():
    A = _rng(2).normal(size=(6, 6))
    x = _rng(3).normal(size=6)
    assert ex.fast_gradcheck(lambda z: A @ z, lambda z, u: A.T @ u, x) < 1e-8
    err = ex.fast_gradcheck(lambda z: A @ z, lambda z, u: A @ u, x)
    assert err > 0.1, "returning J u instead of J^T u must be caught (A is not symmetric)"


def test_gradcheck_rejects_one_wrong_entry():
    _, f, vjp = _tanh_layer()
    x = _rng(1).normal(size=5)

    def bad_vjp(z, u):
        g = vjp(z, u).copy()
        g[3] *= 2.0
        return g

    assert ex.fast_gradcheck(f, bad_vjp, x) > 1e-2, "one wrong gradient entry must show up"


def test_gradcheck_uses_central_differences():
    # f = sum(x^3): central differences are exact up to eps^2, forward ones are off by O(eps)
    x = _rng(4).normal(size=5)
    err = ex.fast_gradcheck(lambda z: np.sum(z ** 3), lambda z, u: 3 * z ** 2 * u, x, eps=1e-3)
    assert err < 1e-4, "use (f(x + eps v) - f(x - eps v)) / (2 eps), not a one-sided difference"


def test_gradcheck_call_budget_and_leaves_x_alone():
    calls = {"f": 0, "vjp": 0}
    _, f0, vjp0 = _tanh_layer()

    def f(z):
        calls["f"] += 1
        return f0(z)

    def vjp(z, u):
        calls["vjp"] += 1
        return vjp0(z, u)

    x = _rng(5).normal(size=5)
    x_copy = x.copy()
    ex.fast_gradcheck(f, vjp, x, n_probes=3)
    assert calls == {"f": 6, "vjp": 3}, f"expected 2 f-calls per probe and 1 vjp-call per probe, got {calls}"
    assert np.array_equal(x, x_copy), "x must not be perturbed in place"


def test_gradcheck_reports_the_worst_relative_probe():
    # The VJP is negated on the third probe only: that probe's relative mismatch is exactly
    # |n - (-n)| / |n| = 2. The worst over probes is 2 (a mean would give 0.5), at any scale of f.
    _, f, vjp = _tanh_layer()
    x = _rng(8).normal(size=5)
    for scale in (1.0, 1e-8, 1e6):
        calls = {"n": 0}

        def flaky_vjp(z, u):
            calls["n"] += 1
            g = scale * vjp(z, u)
            return -g if calls["n"] == 3 else g

        err = ex.fast_gradcheck(lambda z: scale * f(z), flaky_vjp, x, n_probes=4)
        assert abs(err - 2.0) < 1e-6, \
            f"scale {scale:g}: return the worst relative mismatch over the probes (expected 2.0, got {err:.6g})"


def test_gradcheck_matrix_shaped_inputs():
    B = _rng(6).normal(size=(4, 2))
    X = _rng(7).normal(size=(3, 4))
    f = lambda Z: ((Z @ B).sum(axis=1)) ** 2                      # (3, 4) -> (3,)
    good = lambda Z, u: (2 * (Z @ B).sum(axis=1) * u)[:, None] * B.sum(axis=1)[None, :]
    bad = lambda Z, u: ((Z @ B).sum(axis=1) * u)[:, None] * B.sum(axis=1)[None, :]   # lost the 2
    assert ex.fast_gradcheck(f, good, X) < 1e-7
    assert ex.fast_gradcheck(f, bad, X) > 0.1


# ---------------------------------------------------------------------------
# Exercise 3: jacobian_accumulation_cost
# ---------------------------------------------------------------------------
def _all_orders(shapes):
    """Every parenthesization of a product of matrices with these shapes: yields (cost, shape)."""
    if len(shapes) == 1:
        yield 0, shapes[0]
        return
    for s in range(1, len(shapes)):
        for cl, (a, b) in _all_orders(shapes[:s]):
            for cr, (b2, c) in _all_orders(shapes[s:]):
                assert b == b2
                yield cl + cr + a * b * c, (a, c)


def _brute_force_optimal(dims):
    shapes = [(dims[k], dims[k - 1]) for k in range(len(dims) - 1, 0, -1)]   # J_L, ..., J_1
    return min(c for c, _ in _all_orders(shapes))


def test_cost_loss_shaped_chain_by_hand():
    # R^1000 -> R^100 -> R^10 -> R^1, like a network ending in a scalar loss
    c = ex.jacobian_accumulation_cost([1000, 100, 10, 1])
    assert c == {"forward": 100 * 1000 * 10 + 10 * 1000 * 1, "reverse": 1 * 10 * 100 + 1 * 100 * 1000,
                 "optimal": 101_000}, "reverse mode wins by 10x when the output is a scalar"


def test_cost_mirror_swaps_forward_and_reverse():
    for seed in range(5):
        d = [int(v) for v in _rng(seed).integers(1, 60, size=6)]
        a, b = ex.jacobian_accumulation_cost(d), ex.jacobian_accumulation_cost(d[::-1])
        assert a["forward"] == b["reverse"] and a["reverse"] == b["forward"] and a["optimal"] == b["optimal"]


def test_cost_optimal_matches_brute_force():
    for seed in range(8):
        d = [int(v) for v in _rng(10 + seed).integers(1, 40, size=int(_rng(seed).integers(3, 8)))]
        c = ex.jacobian_accumulation_cost(d)
        assert c["optimal"] == _brute_force_optimal(d), f"dims {d}"
        assert c["optimal"] <= min(c["forward"], c["reverse"])


def test_cost_hourglass_beats_both_modes():
    # R^10 -> R^1000 -> R^1 -> R^1000 -> R^10: multiply each half first, then the two small blocks
    c = ex.jacobian_accumulation_cost([10, 1000, 1, 1000, 10])
    assert c["forward"] == c["reverse"] == 120_000
    assert c["optimal"] == 20_100, "(J4 J3)(J2 J1) costs 10,000 + 10,000 + 100"


def test_cost_single_map_and_bad_input():
    assert ex.jacobian_accumulation_cost([5, 7]) == {"forward": 0, "reverse": 0, "optimal": 0}
    with pytest.raises(ValueError):
        ex.jacobian_accumulation_cost([5])


# ---------------------------------------------------------------------------
# Exercise 4: needle_jvp
# ---------------------------------------------------------------------------
JVP_CASES = [
    # id, op, input shapes, attrs, torch reference, inputs must be positive
    ("add", "add", [(3, 4), (3, 4)], {}, lambda a, b: a + b, False),
    ("mul", "mul", [(3, 4), (3, 4)], {}, lambda a, b: a * b, False),
    ("div", "div", [(3, 4), (3, 4)], {}, lambda a, b: a / b, True),
    ("add_scalar", "add_scalar", [(3, 4)], {"scalar": 2.5}, lambda a: a + 2.5, False),
    ("mul_scalar", "mul_scalar", [(3, 4)], {"scalar": -1.5}, lambda a: a * -1.5, False),
    ("div_scalar", "div_scalar", [(3, 4)], {"scalar": 4.0}, lambda a: a / 4.0, False),
    ("power_scalar_3", "power_scalar", [(3, 4)], {"scalar": 3}, lambda a: a ** 3, False),
    ("power_scalar_neg_half", "power_scalar", [(3, 4)], {"scalar": -0.5}, lambda a: a ** -0.5, True),
    ("negate", "negate", [(3, 4)], {}, lambda a: -a, False),
    ("log", "log", [(3, 4)], {}, torch.log, True),
    ("exp", "exp", [(3, 4)], {}, torch.exp, False),
    ("relu", "relu", [(3, 4)], {}, torch.relu, False),
    ("matmul_2d", "matmul", [(3, 4), (4, 5)], {}, lambda a, b: a @ b, False),
    ("matmul_batched", "matmul", [(2, 3, 4), (4, 5)], {}, lambda a, b: a @ b, False),
    ("summation_all", "summation", [(2, 3, 4)], {"axes": None}, lambda a: a.sum(), False),
    ("summation_int", "summation", [(2, 3, 4)], {"axes": 1}, lambda a: a.sum(dim=1), False),
    ("summation_tuple", "summation", [(2, 3, 4)], {"axes": (0, 2)}, lambda a: a.sum(dim=(0, 2)), False),
    ("broadcast_to", "broadcast_to", [(3, 1)], {"shape": (2, 3, 4)}, lambda a: a.broadcast_to((2, 3, 4)), False),
    ("reshape", "reshape", [(2, 3, 4)], {"shape": (6, 4)}, lambda a: a.reshape(6, 4), False),
    ("transpose_default", "transpose", [(2, 3, 4)], {"axes": None}, lambda a: a.transpose(-1, -2), False),
    ("transpose_pair", "transpose", [(2, 3, 4)], {"axes": (0, 2)}, lambda a: a.transpose(0, 2), False),
]


@pytest.mark.parametrize("op,shapes,attrs,ref,positive", [c[1:] for c in JVP_CASES], ids=[c[0] for c in JVP_CASES])
def test_jvp_matches_torch_func(op, shapes, attrs, ref, positive):
    rng = _rng(20)
    prim = [rng.uniform(0.5, 2.0, size=s) if positive else rng.normal(size=s) for s in shapes]
    tang = [rng.normal(size=s) for s in shapes]
    out, tout = ex.needle_jvp(op, tuple(prim), tuple(tang), **attrs)
    r_out, r_tan = torch.func.jvp(ref, tuple(torch.tensor(p) for p in prim), tuple(torch.tensor(t) for t in tang))
    assert np.shape(out) == tuple(r_out.shape) and np.shape(tout) == tuple(r_tan.shape), f"{op}: wrong shape"
    assert np.allclose(out, r_out.numpy(), rtol=1e-12, atol=1e-12), f"{op}: wrong output"
    assert np.allclose(tout, r_tan.numpy(), rtol=1e-10, atol=1e-12), f"{op}: wrong tangent"


def test_jvp_is_linear_in_the_tangent():
    rng = _rng(21)
    a, b = rng.normal(size=(2, 3, 4)), rng.normal(size=(4, 5))
    t1, t2 = (rng.normal(size=(2, 3, 4)), rng.normal(size=(4, 5))), (rng.normal(size=(2, 3, 4)), rng.normal(size=(4, 5)))
    _, j1 = ex.needle_jvp("matmul", (a, b), t1)
    _, j2 = ex.needle_jvp("matmul", (a, b), t2)
    _, j12 = ex.needle_jvp("matmul", (a, b), (t1[0] + 3 * t2[0], t1[1] + 3 * t2[1]))
    assert np.allclose(j12, j1 + 3 * j2, atol=1e-12), "a JVP is linear in the tangent"


def test_jvp_transpose_follows_needle_not_numpy():
    x = _rng(22).normal(size=(2, 3, 4))
    out, tout = ex.needle_jvp("transpose", (x,), (x,), axes=None)
    assert out.shape == (2, 4, 3) and np.array_equal(out, np.swapaxes(x, 1, 2)), \
        "needle's transpose with axes=None swaps the last two axes (np.transpose would reverse all three)"


def test_jvp_unknown_op_raises():
    with pytest.raises(ValueError):
        ex.needle_jvp("conv", (np.ones(3),), (np.ones(3),))


# ---------------------------------------------------------------------------
# Exercise 5: hvp and top_hessian_eigenvalue
# ---------------------------------------------------------------------------
def _smooth_f(seed=0):
    W = torch.tensor(_rng(seed).normal(size=(4, 6)))
    return lambda x: torch.sin(x).sum() * (x ** 2).sum() + torch.logsumexp(W @ x, 0)


def test_hvp_matches_the_full_hessian():
    f = _smooth_f()
    x, v = torch.tensor(_rng(30).normal(size=6)), torch.tensor(_rng(31).normal(size=6))
    H = torch.autograd.functional.hessian(f, x)
    hv = ex.hvp(f, x, v)
    assert hv.shape == x.shape and torch.allclose(hv, H @ v, rtol=1e-10, atol=1e-10)


def test_hvp_matrix_shaped_input_and_linear_functions():
    X, V = torch.tensor(_rng(32).normal(size=(3, 4))), torch.tensor(_rng(33).normal(size=(3, 4)))
    f = lambda Z: (torch.tanh(Z) ** 2).sum()
    H = torch.autograd.functional.hessian(f, X).reshape(12, 12)
    assert torch.allclose(ex.hvp(f, X, V).reshape(-1), H @ V.reshape(-1), rtol=1e-10, atol=1e-10)
    c = torch.tensor(_rng(34).normal(size=(3, 4)))
    hv = ex.hvp(lambda Z: (c * Z).sum(), X, V)
    assert torch.equal(hv, torch.zeros_like(X)), "a linear function has H = 0: return zeros, don't crash"


def test_hvp_leaves_no_trace():
    f = _smooth_f()
    x = torch.tensor(_rng(35).normal(size=6))
    hv = ex.hvp(f, x, torch.ones(6, dtype=F64))
    assert not x.requires_grad and x.grad is None, "don't flip requires_grad on the caller's tensor"
    assert not hv.requires_grad and hv.grad_fn is None, "return a detached result"
    x2 = x.clone().requires_grad_(True)
    ex.hvp(f, x2, torch.ones(6, dtype=F64))
    assert x2.grad is None, "use torch.autograd.grad, not .backward(): x.grad must stay None"


def test_hvp_never_forms_the_hessian(monkeypatch):
    f = _smooth_f(2)
    x, v = torch.tensor(_rng(38).normal(size=6)), torch.tensor(_rng(39).normal(size=6))
    ref = torch.autograd.functional.hessian(f, x) @ v

    def forbidden(*args, **kwargs):
        raise AssertionError("hvp must not build H or a Jacobian: differentiate <grad f(x), v> instead")

    for mod, name in [(torch.autograd.functional, "hessian"), (torch.autograd.functional, "jacobian"),
                      (torch.func, "hessian"), (torch.func, "jacrev"), (torch.func, "jacfwd")]:
        monkeypatch.setattr(mod, name, forbidden)
    assert torch.allclose(ex.hvp(f, x, v), ref, rtol=1e-10, atol=1e-10)


def test_top_eigenvalue_keeps_the_sign():
    Q, _ = np.linalg.qr(_rng(36).normal(size=(5, 5)))
    eigs = np.array([-5.0, 3.0, 1.0, 0.5, -0.2])
    A = torch.tensor((Q * eigs) @ Q.T)
    f = lambda x: 0.5 * x @ A @ x
    lam, v = ex.top_hessian_eigenvalue(f, torch.zeros(5, dtype=F64), iters=200)
    assert abs(lam - (-5.0)) < 1e-8, "report the Rayleigh quotient v^T H v, not ||H v||: the top eigenvalue is -5"
    assert abs(float(v.norm()) - 1) < 1e-8
    assert abs(float(v @ torch.tensor(Q[:, 0]))) > 0.9999, "v should be the eigenvector of -5"


def test_top_eigenvalue_vs_eigvalsh():
    f = _smooth_f(1)
    x = torch.tensor(_rng(37).normal(size=6))
    ev = torch.linalg.eigvalsh(torch.autograd.functional.hessian(f, x))
    ref = float(ev[ev.abs().argmax()])
    lam, _ = ex.top_hessian_eigenvalue(f, x, iters=500)
    assert abs(lam - ref) < 1e-6 * abs(ref), f"expected {ref}, got {lam}"


def test_top_eigenvalue_is_seeded():
    # After 2 iterations v still depends on the start, so it shows whether the start was seeded.
    f = _smooth_f(1)
    x = torch.tensor(_rng(37).normal(size=6))
    _, v1 = ex.top_hessian_eigenvalue(f, x, iters=2, seed=3)
    _, v2 = ex.top_hessian_eigenvalue(f, x, iters=2, seed=3)
    _, v3 = ex.top_hessian_eigenvalue(f, x, iters=2, seed=4)
    assert torch.equal(v1, v2), "draw the start from torch.Generator().manual_seed(seed): same seed, same result"
    assert not torch.allclose(v1, v3), "a different seed must give a different start"


# ---------------------------------------------------------------------------
# Exercise 6: ggn_vp
# ---------------------------------------------------------------------------
def _mlp_problem(seed=0, n=5, d=3, h=4, c=3):
    rng = _rng(seed)
    X = torch.tensor(rng.normal(size=(n, d)))
    y = torch.tensor(rng.integers(0, c, size=n))
    split = d * h

    def net(w):
        return torch.tanh(X @ w[:split].reshape(d, h)) @ w[split:].reshape(h, c)

    loss = lambda z: torch.nn.functional.cross_entropy(z, y)
    w = torch.tensor(rng.normal(size=d * h + h * c))
    return net, loss, w


def test_ggn_matches_explicit_jacobians():
    net, loss, w = _mlp_problem()
    v = torch.tensor(_rng(40).normal(size=w.shape))
    z = net(w)
    J = torch.autograd.functional.jacobian(net, w).reshape(z.numel(), -1)
    HL = torch.autograd.functional.hessian(loss, z).reshape(z.numel(), z.numel())
    gv = ex.ggn_vp(net, loss, w, v)
    assert gv.shape == w.shape and torch.allclose(gv, J.T @ HL @ J @ v, rtol=1e-10, atol=1e-12)


def test_ggn_is_psd_where_the_hessian_is_not():
    net, loss, w = _mlp_problem(seed=1)
    H = torch.autograd.functional.hessian(lambda p: loss(net(p)), w)
    evals, evecs = torch.linalg.eigh(H)
    assert evals[0] < -1e-3, "test setup: this Hessian has negative curvature"
    v = evecs[:, 0]
    assert float(v @ ex.ggn_vp(net, loss, w, v)) >= -1e-12, \
        "G = J^T H_L J is PSD for a convex loss: v^T G v >= 0 even along negative-curvature directions"
    for seed in range(5):
        u = torch.tensor(_rng(41 + seed).normal(size=w.shape))
        assert float(u @ ex.ggn_vp(net, loss, w, u)) >= -1e-12


def test_ggn_equals_hessian_for_a_linear_model():
    net0, loss, w = _mlp_problem(seed=2)
    X = torch.tensor(_rng(42).normal(size=(5, 8)))
    net = lambda p: X @ p[:24].reshape(8, 3)                     # linear in the parameters
    p = torch.tensor(_rng(43).normal(size=24))
    v = torch.tensor(_rng(44).normal(size=24))
    H = torch.autograd.functional.hessian(lambda q: loss(net(q)), p)
    assert torch.allclose(ex.ggn_vp(net, loss, p, v), H @ v, rtol=1e-10, atol=1e-12)


def test_ggn_leaves_no_trace():
    net, loss, w = _mlp_problem(seed=3)
    w = w.clone().requires_grad_(True)
    gv = ex.ggn_vp(net, loss, w, torch.ones_like(w))
    assert w.grad is None and not gv.requires_grad


# ---------------------------------------------------------------------------
# Exercise 7: solve_vjp
# ---------------------------------------------------------------------------
def _torch_solve_grads(A, b, gx):
    At, bt = torch.tensor(A, requires_grad=True), torch.tensor(b, requires_grad=True)
    x = torch.linalg.solve(At, bt)
    x.backward(torch.tensor(gx))
    return x.detach().numpy(), At.grad.numpy(), bt.grad.numpy()


def test_solve_vjp_batched_vs_torch():
    rng = _rng(50)
    A = rng.normal(size=(2, 3, 5, 5)) + 3 * np.eye(5)
    b, gx = rng.normal(size=(2, 3, 5, 2)), rng.normal(size=(2, 3, 5, 2))
    x, gA, gb = _torch_solve_grads(A, b, gx)
    my_gA, my_gb = ex.solve_vjp(A, x, gx)
    assert my_gA.shape == A.shape and my_gb.shape == b.shape
    assert np.allclose(my_gb, gb, rtol=1e-10, atol=1e-12), "grad_b = A^{-T} grad_x: transpose A"
    assert np.allclose(my_gA, gA, rtol=1e-10, atol=1e-12), "grad_A = -grad_b x^T, with the solution x"


def test_solve_vjp_single_system():
    rng = _rng(51)
    A = rng.normal(size=(4, 4))
    b, gx = rng.normal(size=(4, 1)), rng.normal(size=(4, 1))
    x, gA, gb = _torch_solve_grads(A, b, gx)
    my_gA, my_gb = ex.solve_vjp(A, x, gx)
    assert np.allclose(my_gA, gA, rtol=1e-10, atol=1e-12) and np.allclose(my_gb, gb, rtol=1e-10, atol=1e-12)


def test_solve_vjp_never_inverts(monkeypatch):
    # cond(A) = 1e9, and grad_x = A^T y lies along A's large singular directions, so the true
    # grad_b = y is small. A backward-stable solve then has a relative residual near 1e-16; any
    # explicit inverse (np.linalg.inv, or solve(A^T, I) @ grad_x) leaves about 1e-10 or worse.
    rng = _rng(52)
    U, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    V, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    A = (U * np.logspace(0, -9, 8)) @ V.T
    gx = A.T @ rng.normal(size=(8, 3))
    x = rng.normal(size=(8, 3))                                # any saved solution; only grad_A uses it

    def forbidden(*args, **kwargs):
        raise AssertionError("solve_vjp must not form an inverse: solve with A^T instead")

    calls = {"solve": 0}
    real_solve = np.linalg.solve

    def counting_solve(*args, **kwargs):
        calls["solve"] += 1
        return real_solve(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "inv", forbidden)
    monkeypatch.setattr(np.linalg, "pinv", forbidden)
    monkeypatch.setattr(np.linalg, "solve", counting_solve)
    my_gA, my_gb = ex.solve_vjp(A, x, gx)
    assert calls["solve"] <= 1, f"one solve with A^T; reuse the saved x instead of solving again ({calls['solve']} solves)"
    res = np.linalg.norm(A.T @ my_gb - gx) / (np.linalg.norm(A) * np.linalg.norm(my_gb))
    assert res < 1e-14, f"A^T grad_b should reproduce grad_x to working precision (relative residual {res:.1e})"
    assert np.allclose(my_gA, -my_gb @ x.T, rtol=1e-12, atol=0)


# ---------------------------------------------------------------------------
# Exercise 8: Taylor mode
# ---------------------------------------------------------------------------
def test_taylor_exp_and_polynomial():
    d = ex.taylor_derivatives(lambda x: x.exp(), 0.3, 6)
    assert d.shape == (7,) and np.allclose(d, math.exp(0.3), rtol=1e-13), "every derivative of e^x is e^x"
    d = ex.taylor_derivatives(lambda x: x * x * x - 2 * x + 1, 1.5, 5)
    assert np.allclose(d, [1.5 ** 3 - 3 + 1, 3 * 1.5 ** 2 - 2, 9.0, 6.0, 0.0, 0.0], atol=1e-12)


def test_taylor_division_and_log_closed_forms():
    k = np.arange(8)
    fact = np.array([math.factorial(i) for i in k], dtype=float)
    d = ex.taylor_derivatives(lambda x: 1 / x, 2.0, 7)
    assert np.allclose(d, (-1.0) ** k * fact / 2.0 ** (k + 1), rtol=1e-12), "d^k/dx^k 1/x = (-1)^k k! / x^(k+1)"
    d = ex.taylor_derivatives(lambda x: x.log(), 2.0, 7)
    ref = np.r_[math.log(2), [(-1.0) ** (i - 1) * math.factorial(i - 1) / 2.0 ** i for i in range(1, 8)]]
    assert np.allclose(d, ref, rtol=1e-12), "d^k/dx^k log x = (-1)^(k-1) (k-1)! / x^k"


def test_taylor_sin_cos_cycle():
    d = ex.taylor_derivatives(lambda x: x.sin(), 0.4, 10)
    s, c = math.sin(0.4), math.cos(0.4)
    assert np.allclose(d, [[s, c, -s, -c][i % 4] for i in range(11)], rtol=1e-11)
    d = ex.taylor_derivatives(lambda x: (2 * x).cos(), 0.4, 6)
    assert np.allclose(d, [2.0 ** i * math.cos(0.8 + i * math.pi / 2) for i in range(7)], rtol=1e-11)


def test_taylor_composite_vs_nested_autograd():
    f = lambda x: x.sin() * x.exp() / (1 + x * x) + x.log() - (2 * x).cos() - 3 / x
    ft = lambda t: torch.sin(t) * torch.exp(t) / (1 + t * t) + torch.log(t) - torch.cos(2 * t) - 3 / t
    d = ex.taylor_derivatives(f, 0.7, 5)
    assert np.allclose(d, _torch_derivs(ft, 0.7, 5), rtol=1e-9, atol=1e-9)


def test_taylor_order_zero_and_constants():
    d = ex.taylor_derivatives(lambda x: x.exp() * 2 - 1, 0.0, 0)
    assert d.shape == (1,) and abs(d[0] - 1.0) < 1e-15
    j = ex.Jet([1.0, 2.0, 3.0])
    assert np.allclose((j - 1).c, [0, 2, 3]) and np.allclose((1 - j).c, [0, -2, -3])
    assert np.allclose((2 / j).c, (ex.Jet([2.0, 0, 0]) / j).c)


# ---------------------------------------------------------------------------
# Exercise 9: implicit_fixed_point_grad
# ---------------------------------------------------------------------------
def _contraction(n, norm, seed):
    W = _rng(seed).normal(size=(n, n))
    return W * (norm / np.linalg.norm(W, 2))


def test_implicit_linear_fixed_point_closed_form():
    n = 6
    W = _contraction(n, 0.6, 60)
    b, c = _rng(61).normal(size=n), _rng(62).normal(size=n)
    z = np.linalg.solve(np.eye(n) - W, b)
    u = np.linalg.solve((np.eye(n) - W).T, c)                  # the adjoint: (I - W)^T u = c
    gW, gb = ex.implicit_fixed_point_grad(lambda z, W, b: W @ z + b, torch.tensor(z),
                                          (torch.tensor(W), torch.tensor(b)), torch.tensor(c))
    assert np.allclose(gb.numpy(), u, rtol=1e-8, atol=1e-10), "grad_b = (I - J_z)^{-T} grad_z"
    assert np.allclose(gW.numpy(), np.outer(u, z), rtol=1e-8, atol=1e-10), "grad_W = u z*^T"


def test_implicit_matches_unrolled_tanh_layer():
    n, m = 5, 3
    W = torch.tensor(_contraction(n, 0.5, 63))
    U, b = torch.tensor(_rng(64).normal(size=(n, m))), torch.tensor(_rng(65).normal(size=n))
    xin, c = torch.tensor(_rng(66).normal(size=m)), torch.tensor(_rng(67).normal(size=n))
    f = lambda z, W, U, b: torch.tanh(W @ z + U @ xin + b)
    ps = [p.clone().requires_grad_(True) for p in (W, U, b)]
    z = torch.zeros(n, dtype=F64)
    for _ in range(200):                                       # unroll: autograd through every step
        z = f(z, *ps)
    (z * c).sum().backward()
    ref = [p.grad.clone() for p in ps]
    grads = ex.implicit_fixed_point_grad(f, z.detach(), (W, U, b), c)
    for g, r, name in zip(grads, ref, ("W", "U", "b")):
        assert g.shape == r.shape and torch.allclose(g, r, rtol=1e-8, atol=1e-10), f"grad {name} differs from unrolling"


def test_implicit_raises_when_the_adjoint_diverges():
    n = 4
    W = _contraction(n, 1.0, 68) + 1.5 * np.eye(n)             # spectral radius > 1
    b, c = _rng(69).normal(size=n), _rng(70).normal(size=n)
    z = np.linalg.solve(np.eye(n) - W, b)                      # a fixed point, but not an attracting one
    with pytest.raises(RuntimeError) as info:
        ex.implicit_fixed_point_grad(lambda z, W, b: W @ z + b, torch.tensor(z),
                                     (torch.tensor(W), torch.tensor(b)), torch.tensor(c), max_iter=300)
    assert not isinstance(info.value, NotImplementedError), "not implemented yet"


def test_implicit_is_matrix_free_and_evaluates_f_once(monkeypatch):
    n = 5
    W = _contraction(n, 0.7, 73)
    b, c = _rng(74).normal(size=n), _rng(75).normal(size=n)
    z = np.linalg.solve(np.eye(n) - W, b)
    u = np.linalg.solve((np.eye(n) - W).T, c)
    calls = {"f": 0}

    def f(z, W, b):
        calls["f"] += 1
        return W @ z + b

    def forbidden(*args, **kwargs):
        raise AssertionError("never form J_z: iterate u = grad_z + J_z^T u with vector-Jacobian products")

    for mod, name in [(torch.autograd.functional, "jacobian"), (torch.func, "jacrev"), (torch.func, "jacfwd")]:
        monkeypatch.setattr(mod, name, forbidden)
    _, gb = ex.implicit_fixed_point_grad(f, torch.tensor(z), (torch.tensor(W), torch.tensor(b)), torch.tensor(c))
    assert np.allclose(gb.numpy(), u, rtol=1e-8, atol=1e-10)
    assert calls["f"] <= 2, f"evaluate f once and reuse its graph (retain_graph=True); f ran {calls['f']} times"


def test_implicit_leaves_inputs_alone():
    n = 4
    W = torch.tensor(_contraction(n, 0.4, 71)).requires_grad_(True)
    b = torch.tensor(_rng(72).normal(size=n)).requires_grad_(True)
    z = torch.linalg.solve(torch.eye(n, dtype=F64) - W.detach(), b.detach())
    z0 = z.clone()
    gW, gb = ex.implicit_fixed_point_grad(lambda z, W, b: W @ z + b, z, (W, b), torch.ones(n, dtype=F64))
    assert W.grad is None and b.grad is None, "use torch.autograd.grad, not .backward()"
    assert torch.equal(z, z0) and not gW.requires_grad and not gb.requires_grad


# ---------------------------------------------------------------------------
# Debug drill D1: debug_sgd_graph
# ---------------------------------------------------------------------------
def _regression_data():
    rng = _rng(80)
    X = rng.normal(size=(64, 5))
    return X, np.sin(X @ rng.normal(size=5))


def test_sgd_graph_weights_are_leaves_after_each_step():
    X, y = _regression_data()
    params, losses, _ = dbg_graph.train(X, y, steps=4)
    assert all(dbg_graph.count_nodes(p) == 1 for p in params), \
        "updated weights must be fresh leaves: SGD must not build graph"


def test_sgd_graph_backward_work_does_not_grow():
    X, y = _regression_data()
    sizes = [dbg_graph.count_nodes(dbg_graph.train(X, y, steps=s)[2]) for s in (2, 6, 12)]
    assert sizes[0] == sizes[1] == sizes[2], f"the loss graph should have the same size at every step, got {sizes}"


# ---------------------------------------------------------------------------
# Debug drill D2: debug_pairwise_nan
# ---------------------------------------------------------------------------
def _safe_repulsion_grad(x):
    """Reference gradient: the distance's gradient (x_i - x_j)/d_ij on pairs with d_ij > 0, 0 elsewhere."""
    xt = x.clone().requires_grad_(True)
    sq = (xt[:, None, :] - xt[None, :, :]).pow(2).sum(-1)
    pos = sq > 0
    d = torch.where(pos, torch.where(pos, sq, torch.ones_like(sq)).sqrt(), torch.zeros_like(sq))
    off = ~torch.eye(len(x), dtype=torch.bool)
    torch.exp(-d)[off].mean().backward()
    return xt.grad


def test_pairwise_gradient_is_finite_and_correct():
    torch.manual_seed(0)
    x = torch.randn(6, 3, dtype=F64).requires_grad_(True)
    dbg_nan.repulsion_loss(x).backward()
    assert torch.isfinite(x.grad).all(), "the zero diagonal must not poison the gradient with NaN"
    assert torch.allclose(x.grad, _safe_repulsion_grad(x.detach()), atol=1e-12)


def test_pairwise_gradient_with_duplicate_points():
    torch.manual_seed(1)
    x = torch.randn(5, 3, dtype=F64)
    x[3] = x[1]                                                # two points exactly on top of each other
    xg = x.clone().requires_grad_(True)
    dbg_nan.repulsion_loss(xg).backward()
    assert torch.isfinite(xg.grad).all()
    assert torch.allclose(xg.grad, _safe_repulsion_grad(x), atol=1e-12)


def test_pairwise_training_makes_progress():
    torch.manual_seed(2)
    x, losses = dbg_nan.train(torch.randn(12, 4, dtype=F64), steps=15)
    assert torch.isfinite(x).all() and all(math.isfinite(v) for v in losses)
    assert losses[-1] < losses[0] and max(losses) < 0.5, "pushing points apart must lower the energy"
