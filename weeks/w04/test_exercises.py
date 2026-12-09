"""Tests for Week 4: run `pytest weeks/w04 -q`, or one exercise with `-k <name>`.

References used: PyTorch built-ins and autograd in float64 (F.gelu, softmax,
F.cross_entropy, nn.Embedding, torch.nn.init), closed-form values from the
Glorot and He papers, and small cases you can check by hand. Every test fails
against the blank stubs and the buggy debug files; see
`python check.py --verify weeks/w04`.
"""
import math
import sys
import tracemalloc

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mlgrade import load

ex = load(__file__)
dbg_ag = load(__file__, "debug_autograd")
dbg_init = load(__file__, "debug_deep_init")


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _close(a, b, tol=1e-10):
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=tol, atol=tol)


# ---------------------------------------------------------------------------
# Exercise 1: gelu
# ---------------------------------------------------------------------------
def _torch_gelu(x, approximate):
    xt = torch.tensor(x, requires_grad=True)
    y = F.gelu(xt, approximate=approximate)
    y.backward(torch.ones_like(y))
    return y.detach().numpy(), xt.grad.numpy()


@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_gelu_matches_torch_value_and_derivative(approximate):
    x = np.concatenate([np.linspace(-8.0, 8.0, 401), 3.0 * _rng(1).normal(size=100)])
    y, dy = ex.gelu(x, approximate=approximate)
    y_ref, dy_ref = _torch_gelu(x, approximate)
    assert y.shape == dy.shape == x.shape and y.dtype == np.float64
    assert _close(y, y_ref, 1e-12), f"GELU({approximate}) values differ from F.gelu"
    assert _close(dy, dy_ref, 1e-12), f"GELU({approximate}) derivative differs from autograd"


def test_gelu_hand_values_and_forms_differ():
    y, dy = ex.gelu(np.array([0.0, 1.0]))
    phi1 = 0.5 * (1.0 + math.erf(1.0 / math.sqrt(2.0)))
    pdf1 = math.exp(-0.5) / math.sqrt(2.0 * math.pi)
    assert _close(y, [0.0, phi1], 1e-14), "GELU(1) = Phi(1) = 0.8413..."
    assert _close(dy, [0.5, phi1 + pdf1], 1e-14), "GELU'(0) = 1/2 and GELU'(1) = Phi(1) + phi(1)"
    x = np.linspace(-3, 3, 61)
    gap = np.abs(ex.gelu(x, "none")[0] - ex.gelu(x, "tanh")[0]).max()
    assert 1e-5 < gap < 1e-3, "the tanh form approximates the exact one to about 1e-4, not exactly"
    with pytest.raises(ValueError):
        ex.gelu(x, approximate="fast")


def test_gelu_is_finite_for_huge_inputs():
    x = np.array([-1e4, -50.0, 50.0, 1e4])
    for approximate in ("none", "tanh"):
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            y, dy = ex.gelu(x, approximate=approximate)
        assert np.all(np.isfinite(y)) and np.all(np.isfinite(dy))
        assert _close(y, [0.0, 0.0, 50.0, 1e4], 1e-12), "GELU(x) -> 0 for x << 0 and -> x for x >> 0"
        assert _close(dy, [0.0, 0.0, 1.0, 1.0], 1e-12), "GELU'(x) -> 0 and -> 1 at the tails"


# ---------------------------------------------------------------------------
# Exercise 2: softmax_backward
# ---------------------------------------------------------------------------
def test_softmax_backward_matches_torch_batched():
    rng = _rng(2)
    z, g = 3.0 * rng.normal(size=(3, 5, 7)), rng.normal(size=(3, 5, 7))
    zt = torch.tensor(z, requires_grad=True)
    st = torch.softmax(zt, dim=-1)
    st.backward(torch.tensor(g))
    out = ex.softmax_backward(st.detach().numpy(), g)
    assert out.shape == z.shape
    assert _close(out, zt.grad.numpy(), 1e-12), "grad_z must equal J^T grad_s row by row (last axis)"


def test_softmax_backward_hand_example():
    out = ex.softmax_backward(np.array([0.2, 0.3, 0.5]), np.array([1.0, 0.0, 0.0]))
    assert _close(out, [0.16, -0.06, -0.10], 1e-12), "s * (g - <g, s>) = [0.2*0.8, 0.3*-0.2, 0.5*-0.2]"


def test_softmax_backward_respects_shift_invariance():
    rng = _rng(3)
    s = np.exp(rng.normal(size=(6, 9)))
    s /= s.sum(axis=1, keepdims=True)
    out = ex.softmax_backward(s, rng.normal(size=(6, 9)))
    assert np.allclose(out.sum(axis=1), 0.0, atol=1e-12), "softmax(z + c) = softmax(z), so grad_z sums to 0"
    flat = ex.softmax_backward(s, np.full((6, 9), 2.5))
    assert np.allclose(flat, 0.0, atol=1e-12), "a constant upstream gradient must give zero grad_z"


def test_softmax_backward_never_builds_the_jacobian():
    rng = _rng(4)
    s = np.exp(rng.normal(size=(4, 4096)))
    s /= s.sum(axis=1, keepdims=True)
    g = rng.normal(size=(4, 4096))
    tracemalloc.start()
    ex.softmax_backward(s, g)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 2_000_000, f"peak {peak / 1e6:.1f} MB: a 4096 x 4096 Jacobian is 134 MB; use s * (g - <g, s>)"


# ---------------------------------------------------------------------------
# Exercise 3: cross_entropy
# ---------------------------------------------------------------------------
def _torch_ce(logits, targets, ignore_index=-100, label_smoothing=0.0):
    C = logits.shape[-1]
    z = torch.tensor(logits.reshape(-1, C), requires_grad=True)
    loss = F.cross_entropy(z, torch.tensor(targets.reshape(-1)), ignore_index=ignore_index,
                           label_smoothing=label_smoothing)
    loss.backward()
    return loss.item(), z.grad.numpy().reshape(logits.shape)


def _lm_batch(seed, B=2, T=5, C=11, scale=2.0):
    rng = _rng(seed)
    return scale * rng.normal(size=(B, T, C)), rng.integers(0, C, size=(B, T))


def test_cross_entropy_matches_torch():
    logits, targets = _lm_batch(5)
    loss, grad = ex.cross_entropy(logits, targets)
    loss_ref, grad_ref = _torch_ce(logits, targets)
    assert isinstance(loss, float)
    assert grad.shape == logits.shape
    assert abs(loss - loss_ref) < 1e-12 and _close(grad, grad_ref, 1e-12)


def test_cross_entropy_padding_and_label_smoothing_match_torch():
    logits, targets = _lm_batch(6, B=3, T=6, C=7)
    targets[0, 4:] = -100
    targets[2, 1:] = -100
    loss, grad = ex.cross_entropy(logits, targets, label_smoothing=0.1)
    loss_ref, grad_ref = _torch_ce(logits, targets, label_smoothing=0.1)
    assert abs(loss - loss_ref) < 1e-12, "mean over the NON-ignored positions; q = (1-eps) onehot + eps/C"
    assert _close(grad, grad_ref, 1e-12), "gradient is (p - q) / N_kept on kept rows"
    assert np.all(grad[targets == -100] == 0.0), "ignored positions get exactly zero gradient"


def test_cross_entropy_custom_ignore_index():
    logits, targets = _lm_batch(7, B=2, T=8, C=5)
    targets[:, :3] = 0                      # token 0 is the padding id here
    loss, grad = ex.cross_entropy(logits, targets, ignore_index=0)
    loss_ref, grad_ref = _torch_ce(logits, targets, ignore_index=0)
    assert abs(loss - loss_ref) < 1e-12 and _close(grad, grad_ref, 1e-12)


def test_cross_entropy_hand_example():
    loss, grad = ex.cross_entropy(np.zeros((1, 4)), np.array([2]))
    assert abs(loss - math.log(4)) < 1e-12, "uniform logits over 4 classes: loss = ln 4"
    assert _close(grad, [[0.25, 0.25, -0.75, 0.25]], 1e-12), "p - onehot"
    loss, grad = ex.cross_entropy(np.zeros((1, 4)), np.array([2]), label_smoothing=0.2)
    assert abs(loss - math.log(4)) < 1e-12, "-sum q log(1/4) = ln 4 for any q"
    assert _close(grad, [[0.2, 0.2, -0.6, 0.2]], 1e-12), "q = 0.8 onehot + 0.05: p - q = [.2, .2, -.6, .2]"


def test_cross_entropy_is_stable_for_huge_logits():
    logits, targets = _lm_batch(8, scale=1e4)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        loss, grad = ex.cross_entropy(logits, targets, label_smoothing=0.1)
    loss_ref, grad_ref = _torch_ce(logits, targets, label_smoothing=0.1)
    assert np.isfinite(loss) and np.all(np.isfinite(grad)), "subtract the row max before exp"
    assert abs(loss - loss_ref) / loss_ref < 1e-12 and _close(grad, grad_ref, 1e-12)


def test_cross_entropy_all_ignored_returns_zero():
    logits = _rng(9).normal(size=(2, 3, 4))
    loss, grad = ex.cross_entropy(logits, np.full((2, 3), -100))
    assert loss == 0.0 and isinstance(loss, float), "no kept positions: define the loss as 0.0, not nan"
    assert grad.shape == logits.shape and np.all(grad == 0.0)


def test_cross_entropy_gradient_rows_sum_to_zero():
    logits, targets = _lm_batch(10, B=4, T=3, C=6)
    targets[1] = -100
    _, grad = ex.cross_entropy(logits, targets, label_smoothing=0.3)
    assert np.allclose(grad.sum(axis=-1), 0.0, atol=1e-15), "p and q are both distributions"
    kept = (targets != -100).sum()
    assert np.all(np.abs(grad[targets != -100]) <= 1.0 / kept + 1e-15), "every entry of (p - q)/N is at most 1/N"


# ---------------------------------------------------------------------------
# Exercise 4: embedding_backward
# ---------------------------------------------------------------------------
def _torch_embedding_grad(ids, g, V, padding_idx=None):
    emb = torch.nn.Embedding(V, g.shape[-1], padding_idx=padding_idx).double()
    emb(torch.tensor(ids)).backward(torch.tensor(g))
    return emb.weight.grad.numpy()


def test_embedding_backward_matches_torch():
    rng = _rng(11)
    ids, g = rng.integers(0, 10, size=(4, 6)), rng.normal(size=(4, 6, 5))
    dW = ex.embedding_backward(ids, g, 10)
    assert dW.shape == (10, 5)
    assert _close(dW, _torch_embedding_grad(ids, g, 10), 1e-12)


def test_embedding_backward_sums_repeated_ids():
    g = np.arange(12, dtype=float).reshape(4, 3)
    dW = ex.embedding_backward(np.array([1, 1, 1, 3]), g, 5)
    assert _close(dW[1], g[:3].sum(axis=0), 1e-12), (
        "row 1 must be the SUM of its three uses; dW[ids] += g keeps only the last one")
    assert _close(dW[3], g[3], 1e-12)


def test_embedding_backward_padding_idx_matches_torch():
    rng = _rng(12)
    ids, g = rng.integers(0, 6, size=(3, 7)), rng.normal(size=(3, 7, 4))
    ids[:, -2:] = 0
    dW = ex.embedding_backward(ids, g, 6, padding_idx=0)
    assert np.all(dW[0] == 0.0), "the padding row gets no gradient"
    assert _close(dW, _torch_embedding_grad(ids, g, 6, padding_idx=0), 1e-12)


def test_embedding_backward_unused_rows_and_dtype():
    g = _rng(13).normal(size=(2, 3, 4)).astype(np.float32)
    dW = ex.embedding_backward(np.array([[0, 2, 2], [5, 0, 2]]), g, 8)
    assert dW.dtype == np.float32 and dW.shape == (8, 4)
    assert np.all(dW[[1, 3, 4, 6, 7]] == 0.0), "rows that never appear are zero"


# ---------------------------------------------------------------------------
# Exercise 5: Value
# ---------------------------------------------------------------------------
def test_value_composite_expression_matches_torch():
    V = ex.Value
    a, b = V(1.5), V(-0.7)
    c = a * b + a**2 - b / a
    d = (c.tanh() + (a - b).exp().log() * 0.5).relu()
    e = d * d + 3 / (1 + a.exp()) - (-b) ** 3 + (a**0.5) / 2
    e.backward()
    at = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(-0.7, dtype=torch.float64, requires_grad=True)
    ct = at * bt + at**2 - bt / at
    dt = torch.relu(torch.tanh(ct) + torch.log(torch.exp(at - bt)) * 0.5)
    et = dt * dt + 3 / (1 + torch.exp(at)) - (-bt) ** 3 + at**0.5 / 2
    et.backward()
    assert abs(e.data - et.item()) < 1e-12, "forward value"
    assert abs(a.grad - at.grad.item()) < 1e-12 and abs(b.grad - bt.grad.item()) < 1e-12


def test_value_reused_node_accumulates():
    a = ex.Value(3.0)
    (a * a + a).backward()
    assert abs(a.grad - 7.0) < 1e-12, "d(a^2 + a)/da = 2a + 1 = 7: each use must ADD to a.grad"


def test_value_shared_nodes_need_topological_order():
    a = ex.Value(2.0)
    b = a * a
    c = b * a
    e = (c + b) * b                        # e = a^5 + a^4
    e.backward()
    assert abs(e.data - 48.0) < 1e-12
    assert abs(a.grad - 112.0) < 1e-12, "de/da = 5a^4 + 4a^3 = 112; a node's grad is complete only after ALL its users ran"
    assert abs(b.grad - 24.0) < 1e-12, "de/db through its three uses: (c + b) + b + b * a = 12 + 4 + 8 = 24"


def test_value_deep_chain_does_not_recurse():
    x = ex.Value(1.0)
    y = x
    for _ in range(10_000):
        y = y * 0.9999
    saved = sys.getrecursionlimit()
    sys.setrecursionlimit(1000)             # Python's default, whatever the module set at import
    try:
        y.backward()                        # a recursive topological sort raises RecursionError here
        assert sys.getrecursionlimit() == 1000, "use an explicit stack, not sys.setrecursionlimit"
    finally:
        sys.setrecursionlimit(saved)
    assert abs(x.grad - 0.9999**10_000) < 1e-12


def test_value_relu_and_tanh_local_derivatives():
    for x0, grad in [(-1.0, 0.0), (0.0, 0.0), (2.0, 1.0)]:
        v = ex.Value(x0)
        v.relu().backward()
        assert v.grad == grad, f"relu'({x0}) must be {grad} (PyTorch uses 0 at exactly 0)"
    v = ex.Value(0.8)
    t = v.tanh()
    t.backward()
    assert abs(t.data - math.tanh(0.8)) < 1e-15 and abs(v.grad - (1 - math.tanh(0.8) ** 2)) < 1e-15


def test_value_plain_numbers_on_either_side():
    cases = [
        (lambda v: 2 * v, 4.0, 2.0), (lambda v: v * 2, 4.0, 2.0),
        (lambda v: 1 + v, 3.0, 1.0), (lambda v: v + 1, 3.0, 1.0),
        (lambda v: 1 - v, -1.0, -1.0), (lambda v: v - 1, 1.0, 1.0),
        (lambda v: 3 / v, 1.5, -0.75), (lambda v: v / 4, 0.5, 0.25),
        (lambda v: -v, -2.0, -1.0), (lambda v: v**3, 8.0, 12.0),
        (lambda v: v**-1.5, 2.0**-1.5, -1.5 * 2.0**-2.5), (lambda v: v.log(), math.log(2), 0.5),
    ]
    for i, (f, value, grad) in enumerate(cases):
        v = ex.Value(2.0)
        out = f(v)
        out.backward()
        assert abs(out.data - value) < 1e-12 and abs(v.grad - grad) < 1e-12, f"case {i} at v = 2"
    v = ex.Value(-2.0)
    out = v**3
    out.backward()
    assert out.data == -8.0 and abs(v.grad - 12.0) < 1e-12, (
        "(-2)^3 = -8 with derivative 3 * 4 = 12: use p * x^(p-1), not exp(p log x), which fails for x < 0")


def test_value_grads_accumulate_across_backward_calls_and_skip_unused_leaves():
    a, b = ex.Value(2.0), ex.Value(5.0)
    (a * 3).backward()
    (a * a).backward()
    assert abs(a.grad - 7.0) < 1e-12, "3 + 2a = 7: leaf grads accumulate across backward() calls, like PyTorch"
    assert b.grad == 0.0, "a leaf that is not in the graph keeps grad 0"


def test_value_second_backward_ignores_stale_intermediate_grads():
    a, b = ex.Value(2.0), ex.Value(5.0)
    c = a * b
    c.backward()
    (c * 2).backward()                     # PyTorch (retain_graph=True): a.grad = 5 + 10, b.grad = 2 + 4
    assert abs(a.grad - 15.0) < 1e-12 and abs(b.grad - 6.0) < 1e-12, (
        "c kept its grad of 1 from the first backward(); reset non-leaf grads to 0 at the start of each call")
    x = ex.Value(3.0)
    y = x * x
    z = y * y                              # z = x^4: two sweeps give 2 * 4x^3 = 216
    z.backward()
    z.backward()
    assert abs(x.grad - 216.0) < 1e-9, f"two backward() calls on x^4 at 3 must give 216, got {x.grad}"


# ---------------------------------------------------------------------------
# Exercise 6: fan_in_fan_out and init_weights
# ---------------------------------------------------------------------------
def test_fan_in_fan_out_matches_torch():
    for shape in [(256, 784), (10, 1), (64, 3, 3, 3), (8, 4, 5), (16, 8, 3, 3, 3)]:
        ref = torch.nn.init._calculate_fan_in_and_fan_out(torch.empty(shape))
        assert tuple(ex.fan_in_fan_out(shape)) == ref, f"shape {shape}"


def test_fan_in_fan_out_rejects_vectors():
    with pytest.raises(ValueError):
        ex.fan_in_fan_out((5,))


def _rel(a, b):
    return abs(a / b - 1.0)


SHAPE = (128, 512)            # (out, in): n_in = 512, n_out = 128


def test_init_he_normal_uses_the_right_fan():
    w_in = ex.init_weights(SHAPE, "he_normal", _rng(20))
    w_out = ex.init_weights(SHAPE, "he_normal", _rng(21), mode="fan_out")
    assert w_in.shape == SHAPE and w_in.dtype == np.float64
    assert _rel(w_in.std(), math.sqrt(2 / 512)) < 0.02, "He fan_in: std = sqrt(2 / n_in), n_in = shape[1]"
    assert _rel(w_out.std(), math.sqrt(2 / 128)) < 0.02, "He fan_out: std = sqrt(2 / n_out), n_out = shape[0]"
    assert abs(w_in.mean()) < 0.002


def test_init_he_leaky_relu_slope_matches_torch_gain():
    gain = torch.nn.init.calculate_gain("leaky_relu", 0.5)
    for scheme in ("he_normal", "he_uniform"):
        w = ex.init_weights(SHAPE, scheme, _rng(22), a=0.5)
        assert _rel(w.std(), gain / math.sqrt(512)) < 0.02, f"{scheme}, He eq. 15: (1/2)(1 + a^2) n Var[w] = 1"
        w = ex.init_weights(SHAPE, scheme, _rng(22), a=0.5, mode="fan_out")
        assert _rel(w.std(), gain / math.sqrt(128)) < 0.02, f"{scheme}, eq. 15 with the fan-out (mode='fan_out')"


def test_init_uniform_schemes_hit_their_bounds():
    for scheme, bound in [("glorot_uniform", math.sqrt(6 / (512 + 128))),
                          ("he_uniform", math.sqrt(3) * math.sqrt(2 / 512)),
                          ("pytorch_default", 1 / math.sqrt(512))]:
        w = ex.init_weights(SHAPE, scheme, _rng(23))
        assert np.abs(w).max() <= bound and np.abs(w).max() > 0.99 * bound, f"{scheme}: U(-b, b) with b = {bound:.4f}"
        assert _rel(w.std(), bound / math.sqrt(3)) < 0.02, f"{scheme}: Var U(-b, b) = b^2 / 3"


def test_init_normal_schemes_have_the_paper_variance():
    g = ex.init_weights(SHAPE, "glorot_normal", _rng(24))
    lc = ex.init_weights(SHAPE, "lecun_normal", _rng(25))
    assert _rel(g.std(), math.sqrt(2 / (512 + 128))) < 0.02, "Glorot eq. 12: Var = 2 / (n_in + n_out)"
    assert _rel(lc.std(), math.sqrt(1 / 512)) < 0.02, "LeCun: Var = 1 / n_in"


def test_init_pytorch_default_matches_nn_linear():
    torch.manual_seed(0)
    lin = torch.nn.Linear(512, 128)                     # weight shape (128, 512), like SHAPE
    ours = ex.init_weights(SHAPE, "pytorch_default", _rng(26))
    assert _rel(ours.std(), lin.weight.detach().double().std().item()) < 0.03
    he = ex.init_weights(SHAPE, "he_normal", _rng(27))
    assert _rel(ours.var() / he.var(), 1 / 6) < 0.05, "kaiming_uniform_(a=sqrt(5)) gives 1/6 of He's variance"


def test_init_conv_kernel_counts_the_receptive_field():
    w = ex.init_weights((64, 32, 3, 3), "he_normal", _rng(28))
    assert w.shape == (64, 32, 3, 3)
    assert _rel(w.std(), math.sqrt(2 / (32 * 9))) < 0.03, "conv fan_in = in_channels * k * k = 288"
    bound = math.sqrt(6 / (32 * 9 + 64 * 9))
    g = ex.init_weights((64, 32, 3, 3), "glorot_uniform", _rng(32))
    assert np.abs(g).max() <= bound and _rel(g.std(), bound / math.sqrt(3)) < 0.03, (
        "Glorot on a conv uses the same fans: 288 in, 64 * 9 = 576 out")


SCHEMES = ["glorot_uniform", "glorot_normal", "he_normal", "he_uniform", "lecun_normal", "pytorch_default"]


def test_init_is_deterministic_and_rejects_unknown_schemes():
    for scheme in SCHEMES:
        a = ex.init_weights((20, 30), scheme, _rng(29))
        b = ex.init_weights((20, 30), scheme, _rng(29))
        c = ex.init_weights((20, 30), scheme, _rng(30))
        assert np.array_equal(a, b) and not np.array_equal(a, c), f"{scheme}: draw from the rng you are given"
    with pytest.raises(ValueError):
        ex.init_weights((20, 30), "orthogonal_plus", _rng(31))


# ---------------------------------------------------------------------------
# Exercise 7: signal_propagation
# ---------------------------------------------------------------------------
_TORCH_ACT = {"relu": torch.relu, "tanh": torch.tanh, "linear": lambda t: t}


def _torch_mlp(x, weights, grad_out, activation):
    xt = torch.tensor(x, requires_grad=True)
    Ws = [torch.tensor(W, requires_grad=True) for W in weights]
    h, ys = xt, []
    for l, W in enumerate(Ws):
        y = h @ W
        y.retain_grad()
        ys.append(y)
        h = _TORCH_ACT[activation](y) if l < len(Ws) - 1 else y
    (ys[-1] * torch.tensor(grad_out)).sum().backward()
    return {
        "y_var": np.array([y.detach().var(unbiased=False).item() for y in ys]),
        "grad_y_var": np.array([y.grad.var(unbiased=False).item() for y in ys]),
        "grad_W": [W.grad.numpy() for W in Ws],
        "grad_x": xt.grad.numpy(),
    }


def _small_mlp(seed, sizes=(8, 12, 10, 9, 5), B=16):
    rng = _rng(seed)
    weights = [rng.normal(size=(m, n)) / math.sqrt(m) for m, n in zip(sizes[:-1], sizes[1:])]
    return rng.normal(size=(B, sizes[0])), weights, rng.normal(size=(B, sizes[-1]))


@pytest.mark.parametrize("activation", ["relu", "tanh", "linear"])
def test_signal_propagation_matches_torch(activation):
    x, weights, g = _small_mlp(40)
    out = ex.signal_propagation(x, weights, g, activation=activation)
    ref = _torch_mlp(x, weights, g, activation)
    assert len(out["grad_W"]) == len(weights)
    for l, (gw, gr) in enumerate(zip(out["grad_W"], ref["grad_W"])):
        assert gw.shape == weights[l].shape and _close(gw, gr, 1e-12), f"grad_W[{l}]"
    assert _close(out["grad_x"], ref["grad_x"], 1e-12), "grad_x"
    assert _close(out["y_var"], ref["y_var"], 1e-12), "y_var: population variance of each pre-activation"
    assert _close(out["grad_y_var"], ref["grad_y_var"], 1e-12), "grad_y_var: variance of dLoss/dy_l"


def _deep(width, L, std, seed=41, B=512):
    rng = _rng(seed)
    weights = [rng.normal(0.0, std, size=(width, width)) for _ in range(L)]
    return rng.normal(size=(B, width)), weights, rng.normal(size=(B, width))


def test_signal_he_init_keeps_relu_variance_flat():
    x, weights, g = _deep(256, 20, math.sqrt(2 / 256))
    out = ex.signal_propagation(x, weights, g)
    fwd, bwd = out["y_var"][-1] / out["y_var"][0], out["grad_y_var"][0] / out["grad_y_var"][-1]
    assert 0.25 < fwd < 4, f"He eq. 10: forward variance ratio over 20 layers was {fwd:.3g}"
    assert 0.25 < bwd < 4, f"He eq. 14: backward variance ratio over 20 layers was {bwd:.3g}"


def test_signal_lecun_init_halves_relu_variance_per_layer():
    x, weights, g = _deep(256, 10, math.sqrt(1 / 256))
    out = ex.signal_propagation(x, weights, g)
    ratio = out["y_var"] / out["y_var"][0]
    expected = 0.5 ** np.arange(10)
    assert np.all(np.abs(np.log2(ratio / expected)) < 1.0), (
        "Var[y_l] = n Var[w] (1/2) Var[y_{l-1}]: with Var[w] = 1/n each ReLU layer halves it")


# ---------------------------------------------------------------------------
# Exercise 8: checkpointed_backward
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("activation", ["relu", "tanh", "linear"])
def test_checkpointed_matches_torch_with_uneven_segments(activation):
    x, weights, g = _small_mlp(50, sizes=(6, 9, 8, 7, 9, 8, 6, 5))    # L = 7, k = 3: segments 3, 3, 1
    gW, gx = ex.checkpointed_backward(x, weights, g, every=3, activation=activation)
    ref = _torch_mlp(x, weights, g, activation)
    for l in range(7):
        assert _close(gW[l], ref["grad_W"][l], 1e-12), f"grad_W[{l}] (segment boundaries are at layers 3 and 6)"
    assert _close(gx, ref["grad_x"], 1e-12)


def test_checkpointed_edge_segment_lengths():
    x, weights, g = _small_mlp(51, sizes=(6, 9, 8, 7, 9, 8, 6, 5))
    ref = _torch_mlp(x, weights, g, "relu")
    for every in (1, 2, 7, 10):
        gW, gx = ex.checkpointed_backward(x, weights, g, every=every)
        assert all(_close(a, b, 1e-12) for a, b in zip(gW, ref["grad_W"])), f"every = {every}"
        assert _close(gx, ref["grad_x"], 1e-12), f"every = {every}"


def _plain_backprop(x, weights, grad_out):
    """Store every activation, then backprop (ReLU): the O(L)-memory baseline."""
    hs, ys = [x], []
    for l, W in enumerate(weights):
        ys.append(hs[-1] @ W)
        if l < len(weights) - 1:
            hs.append(np.maximum(ys[-1], 0.0))
    g, grad_W = grad_out, [None] * len(weights)
    for l in range(len(weights) - 1, -1, -1):
        grad_W[l] = hs[l].T @ g
        g = g @ weights[l].T
        if l > 0:
            g = g * (ys[l - 1] > 0)
    return grad_W, g


def _peak(fn, *args, **kw):
    tracemalloc.start()
    out = fn(*args, **kw)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return out, peak


def test_checkpointed_peak_memory_is_sublinear():
    rng = _rng(52)
    width, L = 128, 32
    weights = [rng.normal(0.0, math.sqrt(2 / width), size=(width, width)) for _ in range(L)]
    x, g = rng.normal(size=(1024, width)), rng.normal(size=(1024, width))
    (gW_ref, gx_ref), naive = _peak(_plain_backprop, x, weights, g)
    (gW, gx), ckpt = _peak(ex.checkpointed_backward, x, weights, g, every=4)
    assert _close(gx, gx_ref, 1e-9) and _close(gW[0], gW_ref[0], 1e-9)
    assert ckpt < 0.4 * naive, (
        f"peak {ckpt / 1e6:.1f} MB vs {naive / 1e6:.1f} MB for plain backprop (k = 4 should reach about 26%): "
        "keep only the L/k checkpoints and one recomputed segment alive")


# ---------------------------------------------------------------------------
# Debug drill D1: debug_autograd.py
# ---------------------------------------------------------------------------
def test_debug_autograd_square_of_a_node():
    a = dbg_ag.Value(3.0)
    (a * a).backward()
    assert a.grad == 6.0, "d(a*a)/da = 2a = 6: both operands are the same node"


def test_debug_autograd_mlp_grads_match_torch():
    layers = dbg_ag.make_mlp()
    loss = dbg_ag.loss_fn(layers)
    loss.backward()
    tl = [(torch.tensor([[w.data for w in ws] for ws, _ in layer], dtype=torch.float64, requires_grad=True),
           torch.tensor([b.data for _, b in layer], dtype=torch.float64, requires_grad=True)) for layer in layers]
    total = 0.0
    for x, y in zip(dbg_ag.XS, dbg_ag.YS):
        h = torch.tensor(x, dtype=torch.float64)
        for W, b in tl:
            h = torch.tanh(W @ h + b)
        total = total + (h[0] - y) ** 2
    total.backward()
    assert abs(loss.data - total.item()) < 1e-12
    for li, (layer, (W, b)) in enumerate(zip(layers, tl)):
        ours = np.array([[w.grad for w in ws] for ws, _ in layer])
        assert _close(ours, W.grad.numpy(), 1e-10), f"layer {li} weight gradients differ from PyTorch"
        assert _close([bb.grad for _, bb in layer], b.grad.numpy(), 1e-10), f"layer {li} bias gradients"


def test_debug_autograd_training_reaches_the_pytorch_loss():
    _, losses = dbg_ag.train()
    assert losses[-1] <= 0.012, f"loss after 60 steps was {losses[-1]:.4f}; the same model in PyTorch reaches 0.0103"


# ---------------------------------------------------------------------------
# Debug drill D2: debug_deep_init.py
# ---------------------------------------------------------------------------
def test_debug_deep_init_weight_scale_is_he():
    for (W, _), fan_in in zip(dbg_init.init_params(), dbg_init.SIZES[:-1]):
        assert _rel(W.std(), math.sqrt(2 / fan_in)) < 0.05, f"layer with fan_in {fan_in}: He std is sqrt(2/fan_in)"


def test_debug_deep_init_preactivations_keep_their_scale():
    X, _ = dbg_init.make_data()
    _, cache = dbg_init.forward(dbg_init.init_params(), X)
    stds = [y.std() for _, y in cache]
    assert 0.25 < stds[-1] / stds[0] < 4, f"pre-activation std went {stds[0]:.3g} -> {stds[-1]:.3g} over 7 layers"


def test_debug_deep_init_trains():
    _, losses, acc = dbg_init.train()
    assert losses[-1] < 0.3 * math.log(4) and acc >= 0.9, f"final loss {losses[-1]:.4f}, accuracy {acc:.2f}"
