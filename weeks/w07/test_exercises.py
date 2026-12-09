"""Tests for Week 7: run `pytest weeks/w07 -q`, or one exercise with `-k <name>`.

References used: F.scaled_dot_product_attention, nn.MultiheadAttention,
F.cross_entropy(label_smoothing=...), torch.autograd, exhaustive search, and small
cases you can check by hand. Everything runs in float64 on the CPU unless a test
says otherwise. Every test fails against the blank stubs and the buggy debug files;
see `python check.py --verify weeks/w07`.
"""
import itertools
import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from mlgrade import load

ex = load(__file__)
dbg_lm = load(__file__, "debug_causal_lm")
dbg_kv = load(__file__, "debug_kv_generate")

D = torch.float64


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _randn(*shape, seed: int = 0, scale: float = 1.0) -> torch.Tensor:
    return torch.randn(*shape, generator=_gen(seed), dtype=D) * scale


def _causal(L: int, S: int | None = None) -> torch.Tensor:
    """Top-left aligned causal mask, True = may attend."""
    S = L if S is None else S
    return torch.ones(L, S, dtype=torch.bool).tril()


def _ramp_qk(L: int, gap: float, sign: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """q_i = (30, 0, 0) and k_j = (sign * gap * (j + 1), 0, 0), so with the default scale 1/sqrt(3)
    the score of key j is sign * 17.3 * gap * (j + 1): it grows (or falls) by ~1.7e3 per key at gap 100.
    With sign = +1 every future key out-scores every visible one; with sign = -1 every score is hugely negative."""
    q = torch.zeros(L, 3, dtype=D)
    q[:, 0] = 30.0
    k = torch.zeros(L, 3, dtype=D)
    k[:, 0] = sign * gap * torch.arange(1, L + 1, dtype=D)
    return q, k


class _OpCounter(TorchFunctionMode):
    """Counts torch calls. Vectorized code makes the same number of calls at every input size;
    a Python loop over a dimension makes the count grow with that dimension."""

    def __init__(self):
        super().__init__()
        self.n = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.n += 1
        return func(*args, **(kwargs or {}))


def _count_ops(fn, *args, **kwargs) -> int:
    with _OpCounter() as counter:
        fn(*args, **kwargs)
    return counter.n


# ---------------------------------------------------------------------------
# Exercise 1: noam_lr
# ---------------------------------------------------------------------------
def test_noam_lr_peaks_at_warmup():
    lr = ex.noam_lr(4000, 512)
    assert isinstance(lr, float)
    assert math.isclose(lr, 512**-0.5 * 4000**-0.5, rel_tol=1e-12), "peak = d^-0.5 * warmup^-0.5 (about 7.0e-4)"
    steps = np.arange(1, 20001)
    assert int(np.argmax(ex.noam_lr(steps, 512))) == 3999, "the maximum is at step == warmup_steps"


def test_noam_lr_linear_warmup_then_inverse_sqrt_decay():
    d, w = 256, 1000
    for s in (1, 10, 500):
        assert math.isclose(ex.noam_lr(s, d, w), s * d**-0.5 * w**-1.5, rel_tol=1e-12), "warmup is linear in step"
    assert math.isclose(ex.noam_lr(9000, d, w), d**-0.5 * 9000**-0.5, rel_tol=1e-12)
    assert math.isclose(ex.noam_lr(4 * w, d, w) / ex.noam_lr(w, d, w), 0.5, rel_tol=1e-12), (
        "after warmup, 4x the steps must halve the rate (inverse square root)"
    )


def test_noam_lr_vectorized_and_factor():
    steps = np.array([[1, 2, 3], [4000, 8000, 16000]])
    lr = ex.noam_lr(steps, 512, factor=2.0)
    assert isinstance(lr, np.ndarray) and lr.shape == (2, 3) and lr.dtype == np.float64
    assert np.allclose(lr, [[2.0 * ex.noam_lr(int(s), 512) for s in row] for row in steps], rtol=1e-12)


def test_noam_lr_rejects_step_zero():
    with pytest.raises(ValueError):
        ex.noam_lr(0, 512)
    with pytest.raises(ValueError):
        ex.noam_lr(np.array([0, 1, 2]), 512)


# ---------------------------------------------------------------------------
# Exercise 2: sinusoidal_positions
# ---------------------------------------------------------------------------
def test_sinusoidal_hand_values():
    pe = ex.sinusoidal_positions(3, 8, dtype=D)
    assert torch.allclose(pe[0], torch.tensor([0.0, 1, 0, 1, 0, 1, 0, 1], dtype=D)), "pos 0: sin 0 = 0, cos 0 = 1"
    assert math.isclose(pe[1, 0].item(), math.sin(1.0), abs_tol=1e-12)
    assert math.isclose(pe[1, 1].item(), math.cos(1.0), abs_tol=1e-12), "column 1 is the cosine of column 0's angle"
    w1 = 10000 ** (-2 / 8)
    assert math.isclose(pe[2, 2].item(), math.sin(2 * w1), abs_tol=1e-12), "column 2i uses 1/10000^(2i/d)"
    assert math.isclose(pe[2, 3].item(), math.cos(2 * w1), abs_tol=1e-12)


def test_sinusoidal_matches_loop_reference():
    n, d = 50, 16
    ref = torch.zeros(n, d, dtype=D)
    for pos in range(n):
        for i in range(d // 2):
            ref[pos, 2 * i] = math.sin(pos / 10000 ** (2 * i / d))
            ref[pos, 2 * i + 1] = math.cos(pos / 10000 ** (2 * i / d))
    pe = ex.sinusoidal_positions(n, d, dtype=D)
    assert pe.shape == (n, d)
    assert torch.allclose(pe, ref, atol=1e-12), "interleave: sin in even columns, cos in odd columns"


def test_sinusoidal_offset_is_one_fixed_rotation():
    pe = ex.sinusoidal_positions(200, 8, base=10.0, dtype=D)          # small base: every frequency turns
    k = 7
    M1 = torch.linalg.lstsq(pe[0:60], pe[k : 60 + k]).solution                 # PE[p + k] = PE[p] @ M
    M2 = torch.linalg.lstsq(pe[120:180], pe[120 + k : 180 + k]).solution
    assert torch.allclose(pe[0:60] @ M1, pe[k : 60 + k], atol=1e-9), "PE[p+k] must be a linear map of PE[p]"
    assert torch.allclose(M1, M2, atol=1e-7), "the map must not depend on p (section 3.5's claim)"
    assert torch.allclose(M1.T @ M1, torch.eye(8, dtype=D), atol=1e-7), "and it is a rotation (orthogonal)"


def test_sinusoidal_dot_product_depends_only_on_offset():
    d = 32
    pe = ex.sinusoidal_positions(300, d, dtype=D)
    omega = 10000 ** (-torch.arange(0, d, 2, dtype=D) / d)
    for k in (1, 5, 40):
        expected = torch.cos(k * omega).sum()
        dots = (pe[:200] * pe[k : 200 + k]).sum(-1)
        assert torch.allclose(dots, expected.expand(200), atol=1e-9), "PE[p] . PE[p+k] = sum_i cos(k w_i)"


def test_sinusoidal_dtype_and_odd_width():
    pe = ex.sinusoidal_positions(10, 6)
    assert pe.dtype == torch.float32 and pe.shape == (10, 6)
    with pytest.raises(ValueError):
        ex.sinusoidal_positions(10, 7)


# ---------------------------------------------------------------------------
# Exercise 3: scaled_dot_product_attention
# ---------------------------------------------------------------------------
def test_sdpa_hand_example():
    q = torch.tensor([[1.0, 0.0]], dtype=D)
    k = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=D)
    v = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=D)
    out, w = ex.scaled_dot_product_attention(q, k, v)
    a = math.exp(1 / math.sqrt(2)) / (math.exp(1 / math.sqrt(2)) + 1)   # softmax([1/sqrt 2, 0])[0] = 0.6698
    assert torch.allclose(w, torch.tensor([[a, 1 - a]], dtype=D), atol=1e-12), "scores are q.k / sqrt(d)"
    assert torch.allclose(out, torch.tensor([[a * 1 + (1 - a) * 3, a * 2 + (1 - a) * 4]], dtype=D), atol=1e-12)


def _random_mask(shape, seed):
    m = torch.rand(shape, generator=_gen(seed)) < 0.6
    m[..., 0] = True                                                      # every row keeps one key
    return m


@pytest.mark.parametrize("kind", ["none", "causal", "broadcast"])
def test_sdpa_matches_torch(kind):
    B, H, L, S, d, dv = 2, 3, 5, 7, 4, 6
    q, k, v = _randn(B, H, L, d, seed=1), _randn(B, H, S, d, seed=2), _randn(B, H, S, dv, seed=3)
    mask = {"none": None, "causal": _causal(L, S), "broadcast": _random_mask((B, 1, L, S), 4)}[kind]
    out, w = ex.scaled_dot_product_attention(q, k, v, mask=mask)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert out.shape == (B, H, L, dv) and w.shape == (B, H, L, S)
    assert torch.allclose(out, ref, atol=1e-12), f"mismatch with F.scaled_dot_product_attention (mask: {kind})"


def test_sdpa_weights_are_distributions_with_zeros_on_masked_keys():
    q, k, v = _randn(2, 6, 3, seed=5), _randn(2, 8, 3, seed=6), _randn(2, 8, 2, seed=7)
    mask = _random_mask((2, 6, 8), 8)
    _, w = ex.scaled_dot_product_attention(q, k, v, mask=mask)
    assert torch.all(w >= 0) and torch.allclose(w.sum(-1), torch.ones(2, 6, dtype=D), atol=1e-12)
    assert torch.all(w[~mask] == 0), "masked keys must get exactly zero weight"


def test_sdpa_fully_masked_row_gives_zeros_and_finite_grads():
    q = _randn(4, 3, seed=9).requires_grad_()
    k, v = _randn(5, 3, seed=10).requires_grad_(), _randn(5, 2, seed=11).requires_grad_()
    mask = torch.ones(4, 5, dtype=torch.bool)
    mask[2] = False                                                       # query 2 may attend to nothing
    out, w = ex.scaled_dot_product_attention(q, k, v, mask=mask)
    assert torch.all(torch.isfinite(out)), "a fully masked row must not produce nan"
    assert torch.all(out[2] == 0) and torch.all(w[2] == 0), "a row with no allowed key returns zeros"
    out.sum().backward()
    for t in (q, k, v):
        assert torch.all(torch.isfinite(t.grad)), "the backward pass must be nan-free too"


def test_sdpa_stable_for_huge_scores():
    q, k, v = _randn(3, 4, seed=12, scale=500.0), _randn(6, 4, seed=13, scale=500.0), _randn(6, 2, seed=14)
    out, w = ex.scaled_dot_product_attention(q, k, v)
    assert torch.all(torch.isfinite(out)), "scores of ~1e5: subtract the row max before exp"
    assert torch.allclose(out, torch.softmax(q @ k.T / 2.0, -1) @ v, atol=1e-10)


def test_sdpa_custom_scale():
    q, k, v = _randn(2, 3, 4, seed=15), _randn(2, 5, 4, seed=16), _randn(2, 5, 3, seed=17)
    out, _ = ex.scaled_dot_product_attention(q, k, v, scale=1.0)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, scale=1.0), atol=1e-12)


def test_sdpa_stable_when_masked_keys_have_the_largest_scores():
    L = 6
    q, k = _ramp_qk(L, gap=100.0)                                         # future keys score highest
    v = _randn(L, 2, seed=18)
    out, w = ex.scaled_dot_product_attention(q, k, v, mask=_causal(L))
    assert torch.all(torch.isfinite(out)), "nan: take the row max over ALLOWED scores, after masking"
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, attn_mask=_causal(L)), atol=1e-10), (
        "every future key out-scores the visible ones by ~1.7e3: a row max that includes masked "
        "scores underflows exp() to 0 for every allowed key"
    )
    assert torch.allclose(w.sum(-1), torch.ones(L, dtype=D), atol=1e-12)
    qn, kn = _ramp_qk(L, gap=100.0, sign=-1.0)                            # every score <= -1.7e3
    out_n, _ = ex.scaled_dot_product_attention(qn, kn, v)
    assert torch.allclose(out_n, F.scaled_dot_product_attention(qn, kn, v), atol=1e-10), (
        "all-negative scores: shift by the true row max, not by max(0, row max)"
    )


# ---------------------------------------------------------------------------
# Exercise 4: label_smoothed_cross_entropy
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("eps", [0.0, 0.1, 0.3])
@pytest.mark.parametrize("shape", [(12,), (3, 5)])
def test_label_smoothing_matches_torch(eps, shape):
    V = 11
    logits = _randn(*shape, V, seed=20, scale=2.0)
    targets = torch.randint(V, shape, generator=_gen(21))
    loss = ex.label_smoothed_cross_entropy(logits, targets, epsilon=eps)
    ref = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1), label_smoothing=eps)
    assert loss.dim() == 0
    assert torch.allclose(loss, ref, atol=1e-12), f"mismatch with F.cross_entropy(label_smoothing={eps})"


def test_label_smoothing_ignores_padding():
    V = 7
    logits = _randn(2, 6, V, seed=22)
    targets = torch.randint(V, (2, 6), generator=_gen(23))
    targets[0, 4:] = -100
    targets[1, 2:] = -100                                                # 6 real tokens out of 12
    loss = ex.label_smoothed_cross_entropy(logits, targets, epsilon=0.1)
    ref = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1), label_smoothing=0.1, ignore_index=-100)
    assert torch.allclose(loss, ref, atol=1e-12), "average over the real tokens only (divide by 6, not 12)"
    noisy = logits.clone()
    noisy[targets == -100] = 1e4 * _randn(6, V, seed=24)
    assert torch.allclose(ex.label_smoothed_cross_entropy(noisy, targets, epsilon=0.1), ref, atol=1e-12), (
        "logits at padded positions must not change the loss"
    )
    pad0 = targets.masked_fill(targets == -100, 0)
    assert torch.allclose(ex.label_smoothed_cross_entropy(logits, pad0.masked_fill(targets == -100, 3),
                                                          epsilon=0.1, ignore_index=3),
                          F.cross_entropy(logits.reshape(-1, V), pad0.masked_fill(targets == -100, 3).reshape(-1),
                                          label_smoothing=0.1, ignore_index=3), atol=1e-12), (
        "respect the ignore_index argument"
    )


def test_label_smoothing_stable_for_huge_logits():
    logits = _randn(4, 9, seed=25, scale=1e4)
    targets = torch.tensor([0, 3, 5, 8])
    loss = ex.label_smoothed_cross_entropy(logits, targets, epsilon=0.1)
    assert torch.isfinite(loss), "use logsumexp: exp(1e4) overflows"
    assert torch.allclose(loss, F.cross_entropy(logits, targets, label_smoothing=0.1), rtol=1e-12)


def test_label_smoothing_minimum_is_entropy_of_smoothed_target():
    V, eps = 5, 0.1
    targets = torch.tensor([0, 2, 4])
    q = torch.full((3, V), eps / V, dtype=D)
    q[torch.arange(3), targets] += 1 - eps                                # the smoothed target distribution
    logits = q.log().clone().requires_grad_()
    loss = ex.label_smoothed_cross_entropy(logits, targets, epsilon=eps)
    entropy = -(q * q.log()).sum(-1).mean()
    assert torch.allclose(loss, entropy, atol=1e-12), "at p = q the loss equals the entropy H(q) (notes 9.1)"
    loss.backward()
    assert logits.grad.abs().max() < 1e-12, "the gradient softmax(z) - q vanishes at p = q"


# ---------------------------------------------------------------------------
# Exercise 5: additive_attention (Bahdanau)
# ---------------------------------------------------------------------------
def _bahdanau_params(n=4, dh=6, na=5, seed=30):
    return _randn(na, n, seed=seed), _randn(na, dh, seed=seed + 1), _randn(na, seed=seed + 2)


def _bahdanau_loop(s_prev, h, W_a, U_a, v_a, src_mask=None):
    B, Ty, _ = s_prev.shape
    Tx = h.shape[1]
    ctx, alpha = torch.zeros(B, Ty, h.shape[2], dtype=D), torch.zeros(B, Ty, Tx, dtype=D)
    for b in range(B):
        for i in range(Ty):
            e = torch.stack([v_a @ torch.tanh(W_a @ s_prev[b, i] + U_a @ h[b, j]) for j in range(Tx)])
            if src_mask is not None:
                e = e.masked_fill(~src_mask[b], float("-inf"))
            a = torch.softmax(e, 0)
            alpha[b, i], ctx[b, i] = a, a @ h[b]
    return ctx, alpha


def test_additive_attention_single_step_matches_loop():
    W_a, U_a, v_a = _bahdanau_params()
    s, h = _randn(3, 4, seed=33), _randn(3, 7, 6, seed=34)
    ctx, alpha = ex.additive_attention(s, h, W_a, U_a, v_a)
    rc, ra = _bahdanau_loop(s[:, None], h, W_a, U_a, v_a)
    assert ctx.shape == (3, 6) and alpha.shape == (3, 7)
    assert torch.allclose(alpha, ra[:, 0], atol=1e-12) and torch.allclose(ctx, rc[:, 0], atol=1e-12)


def test_additive_attention_all_decoder_steps_at_once():
    W_a, U_a, v_a = _bahdanau_params()
    s, h = _randn(2, 5, 4, seed=35), _randn(2, 7, 6, seed=36)
    ctx, alpha = ex.additive_attention(s, h, W_a, U_a, v_a)
    rc, ra = _bahdanau_loop(s, h, W_a, U_a, v_a)
    assert ctx.shape == (2, 5, 6) and alpha.shape == (2, 5, 7), "(B, Ty, n) states give (B, Ty, dh) contexts"
    assert torch.allclose(alpha, ra, atol=1e-12) and torch.allclose(ctx, rc, atol=1e-12)


def test_additive_attention_padding():
    W_a, U_a, v_a = _bahdanau_params()
    s, h = _randn(2, 3, 4, seed=37), _randn(2, 7, 6, seed=38)
    mask = torch.ones(2, 7, dtype=torch.bool)
    mask[0, 4:] = False                                                   # sentence 0 has 4 real tokens
    ctx, alpha = ex.additive_attention(s, h, W_a, U_a, v_a, src_mask=mask)
    assert torch.all(alpha[0, :, 4:] == 0), "padding gets zero attention"
    assert torch.allclose(alpha.sum(-1), torch.ones(2, 3, dtype=D), atol=1e-12)
    alone_ctx, alone_alpha = ex.additive_attention(s[:1], h[:1, :4], W_a, U_a, v_a)
    assert torch.allclose(ctx[0], alone_ctx[0], atol=1e-12), "a padded sentence must match the same sentence unpadded"
    h2 = h.clone()
    h2[0, 4:] = 1e3
    assert torch.allclose(ex.additive_attention(s, h2, W_a, U_a, v_a, src_mask=mask)[0], ctx, atol=1e-12)


def test_additive_attention_hand_example():
    W_a = torch.zeros(2, 1, dtype=D)
    U_a, v_a = torch.eye(2, dtype=D), torch.tensor([1.0, 0.0], dtype=D)   # e_j = tanh(h_j[0])
    h = torch.tensor([[[0.0, 1.0], [10.0, 3.0]]], dtype=D)
    ctx, alpha = ex.additive_attention(torch.zeros(1, 1, dtype=D), h, W_a, U_a, v_a)
    a = 1 / (1 + math.e ** math.tanh(10.0))                               # softmax([tanh 0, tanh 10])[0]
    assert torch.allclose(alpha, torch.tensor([[a, 1 - a]], dtype=D), atol=1e-12)
    assert torch.allclose(ctx, torch.tensor([[10 * (1 - a), a + 3 * (1 - a)]], dtype=D), atol=1e-12)


def test_additive_attention_gradcheck():
    W_a, U_a, v_a = (t.requires_grad_() for t in _bahdanau_params(n=3, dh=4, na=2, seed=40))
    s, h = _randn(2, 3, seed=43).requires_grad_(), _randn(2, 4, 4, seed=44).requires_grad_()
    fn = lambda *a: ex.additive_attention(*a)[0]
    assert torch.autograd.gradcheck(fn, (s, h, W_a, U_a, v_a)), "the context must be differentiable everywhere"


def test_additive_attention_has_no_python_loops():
    W_a, U_a, v_a = _bahdanau_params()
    small = (_randn(1, 2, 4, seed=45), _randn(1, 3, 6, seed=46))         # (B, Ty, n), (B, Tx, dh)
    big = (_randn(3, 7, 4, seed=47), _randn(3, 11, 6, seed=48))
    mask = torch.ones(3, 11, dtype=torch.bool)
    mask[1, 6:] = False
    n_small = _count_ops(ex.additive_attention, *small, W_a, U_a, v_a, src_mask=torch.ones(1, 3, dtype=torch.bool))
    n_big = _count_ops(ex.additive_attention, *big, W_a, U_a, v_a, src_mask=mask)
    assert n_small == n_big, (
        f"{n_small} torch calls for (B, Ty, Tx) = (1, 2, 3) but {n_big} for (3, 7, 11): vectorize over "
        "B, Ty and Tx, and compute U_a h once for all decoder steps"
    )


# ---------------------------------------------------------------------------
# Exercise 6: multi_head_attention
# ---------------------------------------------------------------------------
def _torch_mha(E, H, seed):
    torch.manual_seed(seed)
    mha = nn.MultiheadAttention(E, H, batch_first=True, dtype=D).eval()
    with torch.no_grad():
        mha.in_proj_bias.normal_()
        mha.out_proj.bias.normal_()
    p = (mha.in_proj_weight, mha.in_proj_bias, mha.out_proj.weight, mha.out_proj.bias)
    return mha, tuple(t.detach() for t in p)


def test_mha_matches_torch_causal_self_attention_with_padding():
    E, H, B, L = 12, 3, 2, 6
    mha, params = _torch_mha(E, H, 50)
    x = _randn(B, L, E, seed=51)
    kpm = torch.ones(B, L, dtype=torch.bool)
    kpm[1, 4:] = False                                                    # sequence 1 is padded after 4 tokens
    out, w = ex.multi_head_attention(x, x, x, H, *params, attn_mask=_causal(L), key_padding_mask=kpm)
    ref, ref_w = mha(x, x, x, attn_mask=~_causal(L), key_padding_mask=~kpm)   # torch: True = blocked
    assert out.shape == (B, L, E) and w.shape == (B, L, L)
    assert torch.allclose(out, ref, atol=1e-10), (
        "mismatch with nn.MultiheadAttention: padding masks KEYS (columns), never queries (rows)"
    )
    assert torch.allclose(w, ref_w, atol=1e-12), "return the weights averaged over heads"


def test_mha_matches_torch_cross_attention():
    E, H, B, Lq, Lk = 8, 2, 3, 4, 9
    mha, params = _torch_mha(E, H, 52)
    q, kv = _randn(B, Lq, E, seed=53), _randn(B, Lk, E, seed=54)
    kpm = torch.ones(B, Lk, dtype=torch.bool)
    kpm[0, 5:] = False
    out, w = ex.multi_head_attention(q, kv, kv, H, *params, key_padding_mask=kpm)
    ref, ref_w = mha(q, kv, kv, key_padding_mask=~kpm)
    assert out.shape == (B, Lq, E) and w.shape == (B, Lq, Lk)
    assert torch.allclose(out, ref, atol=1e-10) and torch.allclose(w, ref_w, atol=1e-12)


def test_mha_heads_are_independent_blocks():
    E, H = 8, 4
    _, (Wi, bi, Wo, bo) = _torch_mha(E, H, 55)
    x = _randn(1, 5, E, seed=56)
    out, _ = ex.multi_head_attention(x, x, x, H, Wi, bi, Wo, bo)
    q, k, v = (x @ W.T + b for W, b in zip(Wi.chunk(3), bi.chunk(3)))
    dh, heads = E // H, []
    for i in range(H):                                                    # head i uses columns i*dh:(i+1)*dh
        sl = slice(i * dh, (i + 1) * dh)
        heads.append(torch.softmax(q[..., sl] @ k[..., sl].transpose(-2, -1) / math.sqrt(dh), -1) @ v[..., sl])
    ref = torch.cat(heads, -1) @ Wo.T + bo
    assert torch.allclose(out, ref, atol=1e-12), "scale by 1/sqrt(E/h), the head width, not 1/sqrt(E)"


def test_mha_rejects_indivisible_heads():
    _, params = _torch_mha(8, 2, 57)
    x = _randn(1, 3, 8, seed=58)
    with pytest.raises(ValueError):
        ex.multi_head_attention(x, x, x, 3, *params)


def test_mha_has_no_loop_over_heads():
    E, B, L = 12, 2, 5
    x = _randn(B, L, E, seed=59)
    params = (_randn(3 * E, E, seed=60), _randn(3 * E, seed=61), _randn(E, E, seed=62), _randn(E, seed=63))
    kpm = torch.ones(B, L, dtype=torch.bool)
    kpm[0, 3:] = False
    counts = {H: _count_ops(ex.multi_head_attention, x, x, x, H, *params, attn_mask=_causal(L), key_padding_mask=kpm)
              for H in (1, 2, 6)}
    assert len(set(counts.values())) == 1, (
        f"torch calls per number of heads: {counts}. The count grows with h, so you loop over heads; "
        "move the heads into a batch dimension with view/transpose instead"
    )


# ---------------------------------------------------------------------------
# Exercise 7: KVCache
# ---------------------------------------------------------------------------
def _qkv(n, seed=60, B=2, H=3, d=4, dv=5):
    return _randn(B, H, n, d, seed=seed), _randn(B, H, n, d, seed=seed + 1), _randn(B, H, n, dv, seed=seed + 2)


def _run_chunks(chunks, seed=60):
    q, k, v = _qkv(sum(chunks), seed)
    cache, outs, start = ex.KVCache(), [], 0
    for m in chunks:
        sl = slice(start, start + m)
        outs.append(cache.attend(q[..., sl, :], k[..., sl, :], v[..., sl, :]))
        start += m
    full = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return torch.cat(outs, dim=-2), full, cache


def test_kv_cache_token_by_token_matches_full_causal_attention():
    out, full, _ = _run_chunks([1] * 9)
    assert torch.allclose(out, full, atol=1e-12), "decoding one token at a time must equal full causal attention"


def test_kv_cache_chunked_prefill_matches_full_causal_attention():
    out, full, _ = _run_chunks([5, 1, 3, 1, 6])
    assert torch.allclose(out, full, atol=1e-12), (
        "a chunk of m tokens after n cached ones needs the bottom-right causal mask (j <= n + i)"
    )


def test_kv_cache_chunk_after_prefix_is_not_top_left_causal():
    q, k, v = _qkv(7, seed=63)
    cache = ex.KVCache()
    cache.attend(q[..., :4, :], k[..., :4, :], v[..., :4, :])
    out = cache.attend(q[..., 4:, :], k[..., 4:, :], v[..., 4:, :])
    full = F.scaled_dot_product_attention(q, k, v, is_causal=True)[..., 4:, :]
    wrong = F.scaled_dot_product_attention(q[..., 4:, :], k, v, is_causal=True)   # top-left alignment
    assert not torch.allclose(wrong, full), "sanity: the top-left mask really is wrong here"
    assert torch.allclose(out, full, atol=1e-12), "rows 4..6 of the full causal attention"


def test_kv_cache_len_and_shapes():
    out, _, cache = _run_chunks([3, 1, 2])
    assert len(cache) == 6, "the cache holds every position seen so far"
    assert out.shape == (2, 3, 6, 5)
    assert cache.k.shape == (2, 3, 6, 4) and cache.v.shape == (2, 3, 6, 5)


# ---------------------------------------------------------------------------
# Exercise 8: beam_search
# ---------------------------------------------------------------------------
def _table_model(V=4, seed=70, eos_bias=0.0):
    """Next-token log-probs that depend on the last token and the prefix length."""
    g = _gen(seed)
    by_last = torch.randn(V + 1, V, generator=g, dtype=D)                 # row V is bos
    by_len = torch.randn(10, V, generator=g, dtype=D)

    def fn(prefixes):
        logits = by_last[prefixes[:, -1]] + by_len[prefixes.shape[1] - 1]
        logits[:, 0] += eos_bias                                         # token 0 is eos
        return torch.log_softmax(logits, -1)
    return fn


def _brute_force(fn, bos, eos, V, max_len, alpha):
    best, best_score = None, -math.inf
    for n in range(1, max_len + 1):
        for seq in itertools.product(range(V), repeat=n):
            if eos in seq[:-1] or (n < max_len and seq[-1] != eos):
                continue                                                  # only complete hypotheses
            prefix, lp = [bos], 0.0
            for tok in seq:
                lp += fn(torch.tensor([prefix]))[0, tok].item()
                prefix.append(tok)
            score = lp / ((5 + n) / 6) ** alpha
            if score > best_score:
                best, best_score = list(seq), score
    return best, best_score


@pytest.mark.parametrize("alpha", [0.0, 0.6])
def test_beam_search_wide_beam_is_exhaustive(alpha):
    V, max_len, bos = 3, 4, 3
    fn = _table_model(V, seed=71)
    seq, score = ex.beam_search(fn, bos=bos, eos=0, beam_size=V**max_len, max_len=max_len, alpha=alpha)
    ref, ref_score = _brute_force(fn, bos, 0, V, max_len, alpha)
    assert seq == ref, f"with beam_size >= V^max_len the search is exhaustive: expected {ref}, got {seq}"
    assert math.isclose(score, ref_score, rel_tol=1e-9), "score = sum of log-probs / ((5 + len) / 6) ** alpha"


def test_beam_size_one_is_greedy():
    V, bos = 5, 5
    fn = _table_model(V, seed=72)
    prefix = [bos]
    for _ in range(6):
        tok = int(fn(torch.tensor([prefix]))[0].argmax())
        prefix.append(tok)
        if tok == 0:
            break
    seq, _ = ex.beam_search(fn, bos=bos, eos=0, beam_size=1, max_len=6)
    assert seq == prefix[1:], "beam_size = 1 must reduce to greedy decoding"


def _crafted(table):
    def fn(prefixes):
        return torch.log(torch.tensor([table[tuple(p[1:].tolist())] for p in prefixes], dtype=D))
    return fn


def test_beam_search_finds_what_greedy_misses():
    # tokens: 0 = eos, 1 = A, 2 = B; bos = 3
    table = {(): [1e-9, 0.55, 0.45], (1,): [0.2, 0.45, 0.35], (2,): [0.9, 0.05, 0.05]}
    fn = _crafted(table)
    greedy, _ = ex.beam_search(fn, bos=3, eos=0, beam_size=1, max_len=2)
    beam, score = ex.beam_search(fn, bos=3, eos=0, beam_size=2, max_len=2)
    assert greedy == [1, 1], "greedy takes A (0.55), then A again, and runs out of length"
    assert beam == [2, 0], "beam 2 keeps B alive and finds B eos with p = 0.45 * 0.9 = 0.405"
    assert math.isclose(score, math.log(0.405), rel_tol=1e-9)


def test_beam_search_length_penalty_changes_the_winner():
    table = {(): [0.5, 0.5, 1e-9], (1,): [0.9, 0.05, 0.05], (1, 1): [1.0, 1e-9, 1e-9],
             (1, 2): [1.0, 1e-9, 1e-9]}
    fn = _crafted(table)
    short, s0 = ex.beam_search(fn, bos=3, eos=0, beam_size=2, max_len=3, alpha=0.0)
    long, s1 = ex.beam_search(fn, bos=3, eos=0, beam_size=2, max_len=3, alpha=1.0)
    assert short == [0] and math.isclose(s0, math.log(0.5), rel_tol=1e-9), "alpha = 0: log 0.5 > log 0.45"
    assert long == [1, 0], "alpha = 1 divides by (5 + n) / 6: log(0.45) / (7/6) > log(0.5) / 1"
    assert math.isclose(s1, math.log(0.45) / (7 / 6), rel_tol=1e-9)


def test_beam_search_batches_calls_and_never_extends_finished():
    fn = _table_model(4, seed=73, eos_bias=1.0)
    calls = []

    def spy(prefixes):
        calls.append(prefixes.shape)
        assert not (prefixes[:, 1:] == 0).any(), "a hypothesis that emitted eos was extended"
        return fn(prefixes)
    ex.beam_search(spy, bos=4, eos=0, beam_size=3, max_len=5)
    assert 1 <= len(calls) <= 5, f"call the model once per step with all live beams stacked, got {len(calls)} calls"
    assert all(n <= 3 for n, _ in calls) and calls[0][0] == 1


def test_beam_search_returns_unfinished_hypothesis_at_max_len():
    fn = _table_model(4, seed=74, eos_bias=-50.0)                         # eos is (almost) impossible
    seq, score = ex.beam_search(fn, bos=4, eos=0, beam_size=2, max_len=3)
    assert len(seq) == 3 and 0 not in seq, "after max_len steps, live hypotheses count as finished"
    assert score < 0


# ---------------------------------------------------------------------------
# Exercise 9: attention_backward
# ---------------------------------------------------------------------------
def _autograd_attention(q, k, v, dout, scale=None, causal=False):
    q, k, v = (t.clone().requires_grad_() for t in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
    out.backward(dout)
    return q.grad, k.grad, v.grad


@pytest.mark.parametrize("causal,L,S", [(False, 5, 8), (True, 6, 6)])
def test_attention_backward_matches_autograd(causal, L, S):
    q, k, v = _randn(2, 3, L, 4, seed=80), _randn(2, 3, S, 4, seed=81), _randn(2, 3, S, 5, seed=82)
    dout = _randn(2, 3, L, 5, seed=83)
    got = ex.attention_backward(q, k, v, dout, causal=causal)
    ref = _autograd_attention(q, k, v, dout, causal=causal)
    for name, g, r in zip(("dq", "dk", "dv"), got, ref):
        assert g.shape == r.shape, f"{name} must have the shape of its input"
        assert torch.allclose(g, r, atol=1e-10), f"{name} disagrees with autograd (causal={causal})"


def test_attention_backward_custom_scale():
    q, k, v, dout = _randn(4, 3, seed=84), _randn(6, 3, seed=85), _randn(6, 2, seed=86), _randn(4, 2, seed=87)
    got = ex.attention_backward(q, k, v, dout, scale=0.3)
    ref = _autograd_attention(q, k, v, dout, scale=0.3)
    assert all(torch.allclose(g, r, atol=1e-10) for g, r in zip(got, ref)), "the scale enters dq and dk"


def test_attention_backward_dk_sums_to_zero():
    q, k, v, dout = _randn(5, 4, seed=88), _randn(7, 4, seed=89), _randn(7, 3, seed=90), _randn(5, 3, seed=91)
    _, dk, _ = ex.attention_backward(q, k, v, dout)
    assert torch.allclose(dk.sum(0), torch.zeros(4, dtype=D), atol=1e-12), (
        "adding the same vector to every key changes nothing, so sum_j dK_j = 0; "
        "if this fails you forgot the - D_i term of the softmax backward"
    )


def test_attention_backward_single_key():
    q, k, v, dout = _randn(3, 4, seed=92), _randn(1, 4, seed=93), _randn(1, 2, seed=94), _randn(3, 2, seed=95)
    dq, dk, dv = ex.attention_backward(q, k, v, dout)
    assert torch.allclose(dq, torch.zeros_like(dq), atol=1e-14), "one key: the weights are constant (all 1)"
    assert torch.allclose(dv, dout.sum(0, keepdim=True), atol=1e-14)


def test_attention_backward_causal_keys_ignore_earlier_queries():
    L = 6
    q, k, v = _randn(L, 4, seed=96), _randn(L, 4, seed=97), _randn(L, 3, seed=98)
    dout = _randn(L, 3, seed=99)
    dout[3:] = 0                                                          # only queries 0..2 carry gradient
    _, dk, dv = ex.attention_backward(q, k, v, dout, causal=True)
    assert torch.all(dk[3:] == 0) and torch.all(dv[3:] == 0), "key j is only seen by queries i >= j"


def test_attention_backward_stable_for_huge_scores():
    q, k = _randn(4, 4, seed=150, scale=30.0), _randn(6, 4, seed=151, scale=30.0)   # scores of ~1e3
    v, dout = _randn(6, 3, seed=152), _randn(4, 3, seed=153)
    got = ex.attention_backward(q, k, v, dout)
    ref = _autograd_attention(q, k, v, dout)
    for name, g, r in zip(("dq", "dk", "dv"), got, ref):
        assert torch.all(torch.isfinite(g)), f"{name} has nan or inf: subtract the row max before exp"
        assert torch.allclose(g, r, atol=1e-8), f"{name} disagrees with autograd for scores of ~1e3"
    L = 6
    qc, kc = _ramp_qk(L, gap=100.0)                                       # future keys score highest
    vc, dc = _randn(L, 3, seed=154), _randn(L, 3, seed=155)
    got = ex.attention_backward(qc, kc, vc, dc, causal=True)
    ref = _autograd_attention(qc, kc, vc, dc, causal=True)
    for name, g, r in zip(("dq", "dk", "dv"), got, ref):
        assert torch.allclose(g, r, atol=1e-8), (
            f"{name}: causal, with the future keys scoring highest: mask first, then take the row max"
        )


# ---------------------------------------------------------------------------
# Exercise 10: flash_attention_forward
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("block_k", [1, 7, 64])
@pytest.mark.parametrize("causal", [False, True])
def test_flash_attention_matches_reference(block_k, causal):
    q, k, v = _randn(2, 3, 20, 8, seed=100), _randn(2, 3, 20, 8, seed=101), _randn(2, 3, 20, 5, seed=102)
    out, lse = ex.flash_attention_forward(q, k, v, block_k=block_k, causal=causal)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    assert out.shape == (2, 3, 20, 5) and lse.shape == (2, 3, 20)
    assert torch.allclose(out, ref, atol=1e-12), f"block_k={block_k}, causal={causal}"


def test_flash_attention_logsumexp():
    q, k, v = _randn(4, 9, 6, seed=103), _randn(4, 13, 6, seed=104), _randn(4, 13, 2, seed=105)
    _, lse = ex.flash_attention_forward(q, k, v, block_k=4)
    ref = torch.logsumexp(q @ k.transpose(-2, -1) / math.sqrt(6), dim=-1)
    assert torch.allclose(lse, ref, atol=1e-12), "lse = m + log(l) over the scaled scores"
    _, lse_c = ex.flash_attention_forward(q[:, :9], k[:, :9], v[:, :9], block_k=4, causal=True)
    s = (q @ k[:, :9].transpose(-2, -1) / math.sqrt(6)).masked_fill(~_causal(9), float("-inf"))
    assert torch.allclose(lse_c, torch.logsumexp(s, -1), atol=1e-12), "causal lse covers allowed keys only"


def test_flash_attention_ragged_last_block_and_rectangular():
    q, k, v = _randn(3, 11, 4, seed=106), _randn(3, 37, 4, seed=107), _randn(3, 37, 6, seed=108)
    out, _ = ex.flash_attention_forward(q, k, v, block_k=8, scale=0.7)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, scale=0.7), atol=1e-12), (
        "37 keys in blocks of 8 leaves a last block of 5"
    )


def test_flash_attention_stable_for_huge_scores():
    q, k, v = _randn(6, 4, seed=109, scale=300.0), _randn(10, 4, seed=110, scale=300.0), _randn(10, 3, seed=111)
    out, lse = ex.flash_attention_forward(q, k, v, block_k=3)
    assert torch.all(torch.isfinite(out)) and torch.all(torch.isfinite(lse)), "rescale with exp(m_old - m_new)"
    assert torch.allclose(out, torch.softmax(q @ k.T / 2.0, -1) @ v, atol=1e-10)


def test_flash_attention_stable_for_extreme_score_layouts():
    L = 8
    v = _randn(L, 3, seed=118)
    q, k = _ramp_qk(L, gap=100.0)                                         # future keys score highest
    out, lse = ex.flash_attention_forward(q, k, v, block_k=3, causal=True)
    s = (q @ k.T / math.sqrt(3)).masked_fill(~_causal(L), float("-inf"))
    assert torch.all(torch.isfinite(out)), "nan: mask the tile BEFORE taking its max"
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-10)
    assert torch.allclose(lse, torch.logsumexp(s, -1), rtol=1e-12)
    qn, kn = _ramp_qk(L, gap=100.0, sign=-1.0)                            # every score <= -1.7e3
    out_n, lse_n = ex.flash_attention_forward(qn, kn, v, block_k=3)
    assert torch.all(torch.isfinite(out_n)), "nan: start the running max at -inf, not at 0"
    assert torch.allclose(out_n, F.scaled_dot_product_attention(qn, kn, v), atol=1e-10)
    assert torch.allclose(lse_n, torch.logsumexp(qn @ kn.T / math.sqrt(3), -1), rtol=1e-12)


def test_flash_attention_causal_needs_square():
    q, k, v = _randn(4, 3, seed=112), _randn(6, 3, seed=113), _randn(6, 3, seed=114)
    with pytest.raises(ValueError):
        ex.flash_attention_forward(q, k, v, causal=True)


class _ShapeSpy(TorchFunctionMode):
    """Records the shape of every tensor that a torch function returns."""

    def __init__(self):
        super().__init__()
        self.shapes = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(t, torch.Tensor):
                self.shapes.append(tuple(t.shape))
        return out


def test_flash_attention_never_builds_the_full_score_matrix():
    L, S = 16, 40
    q, k, v = _randn(2, L, 5, seed=115), _randn(2, S, 5, seed=116), _randn(2, S, 3, seed=117)
    with _ShapeSpy() as spy:
        out, _ = ex.flash_attention_forward(q, k, v, block_k=8)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v), atol=1e-12)
    full = [s for s in spy.shapes if len(s) >= 2 and s[-2:] in ((L, S), (S, L))]
    assert not full, f"found a tensor of shape {full[0]}: work one (L, block_k) tile at a time"
    biggest = max(math.prod(s) for s in spy.shapes)
    assert biggest < 2 * L * S, (
        f"a tensor with {biggest} elements: at least the full (B, L, S) score matrix ({2 * L * S}), "
        "however it is shaped; the largest tile is (B, L, block_k)"
    )


def test_flash_attention_loops_over_key_blocks_only():
    S, bk = 24, 8
    k, v = _randn(2, S, 4, seed=119), _randn(2, S, 3, seed=120)
    counts = {L: _count_ops(ex.flash_attention_forward, _randn(2, L, 4, seed=121), k, v, block_k=bk)
              for L in (1, 4, 16)}
    assert len(set(counts.values())) == 1, (
        f"torch calls per number of queries: {counts}. Process every query of a tile at once; "
        "only the key blocks may be a Python loop"
    )


# ---------------------------------------------------------------------------
# Debug drill D1: debug_causal_lm.py
# ---------------------------------------------------------------------------
def test_debug_causal_lm_does_not_see_the_future():
    torch.manual_seed(0)
    model = dbg_lm.TinyCausalLM().eval()
    x = torch.randint(32, (2, 16), generator=_gen(120))
    y = x.clone()
    y[:, 9:] = torch.randint(32, (2, 7), generator=_gen(121))            # change only the future
    with torch.no_grad():
        a, b = model(x), model(y)
    assert torch.allclose(a[:, :9], b[:, :9], atol=1e-6), "logits at t < 9 changed when tokens >= 9 changed"


def test_debug_causal_lm_matches_causal_reference():
    torch.manual_seed(0)
    model = dbg_lm.TinyCausalLM().eval()
    idx = torch.randint(32, (2, 10), generator=_gen(122))
    with torch.no_grad():
        B, T = idx.shape
        x = model.tok(idx) + model.pos(torch.arange(T))
        q, k, v = model.qkv(x).split(x.size(-1), dim=-1)
        q, k, v = (t.view(B, T, model.n_head, -1).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, -1)
        ref = model.head(x + model.proj(y))
        assert torch.allclose(model(idx), ref, atol=1e-5)


def test_debug_causal_lm_cannot_beat_the_entropy_floor():
    losses = dbg_lm.train_on_random_tokens(steps=120)
    tail = sum(losses[-20:]) / 20
    assert tail > math.log(32) - 0.15, (
        f"loss {tail:.2f} below ln 32 = 3.47 on i.i.d. random tokens: the model is reading its targets"
    )


# ---------------------------------------------------------------------------
# Debug drill D2: debug_kv_generate.py
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("prompt_len", [1, 5, 12])
def test_debug_kv_cached_generation_matches_uncached(prompt_len):
    model = dbg_kv.TinyGPT().eval()
    prompt = torch.randint(50, (2, prompt_len), generator=_gen(130 + prompt_len))
    a = dbg_kv.generate_nocache(model, prompt, 15)
    b = dbg_kv.generate_cached(model, prompt, 15)
    assert torch.equal(a, b), f"cached greedy decoding drifted: {a[0, prompt_len:].tolist()} vs {b[0, prompt_len:].tolist()}"


def test_debug_kv_decode_step_logits_match_full_forward():
    model = dbg_kv.TinyGPT().eval()
    seq = torch.randint(50, (1, 9), generator=_gen(140))
    with torch.no_grad():
        full, _ = model(seq)
        _, past = model(seq[:, :6])
        for t in range(6, 9):
            step, past = model(seq[:, t : t + 1], past)
            assert torch.allclose(step[:, 0], full[:, t], atol=1e-5), f"decode step at position {t} disagrees"
