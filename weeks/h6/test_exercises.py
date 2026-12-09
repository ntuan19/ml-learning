"""Tests for Week H6. Run: pytest weeks/h6 -q

CPU tests check the NumPy exercises against dense PyTorch and SciPy references.
The three @pytest.mark.gpu tests at the bottom check your Triton build
(build/starter.py) and run only on a CUDA machine.
"""
import itertools
import math
import tracemalloc
import warnings

import numpy as np
import pytest
import scipy.linalg
import torch
import torch.nn.functional as F

from mlgrade import load

ex = load(__file__)
dbg_load = load(__file__, "debug_masked_load")
dbg_lse = load(__file__, "debug_lse_backward")

f32 = np.float32


def _rng(seed=0):
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Dense references (they materialize the full score matrix; fine for tiny inputs)
# ---------------------------------------------------------------------------
def _mask(nq, nk, causal, window_left):
    i = np.arange(nq)[:, None]
    j = np.arange(nk)[None, :]
    off = nk - nq
    m = np.ones((nq, nk), dtype=bool)
    if causal:
        m &= j <= i + off
    if window_left is not None:
        m &= j >= i + off - window_left
    return m


def _torch_ref(q, k, v, causal=False, window_left=None, do=None):
    """o, lse (and dq, dk, dv if do is given) from autograd in float64."""
    hq, nq, d = q.shape
    hkv, nk, _ = k.shape
    g = hq // hkv
    Q, K, V = (torch.tensor(t, dtype=torch.float64, requires_grad=True) for t in (q, k, v))
    s = Q @ K.repeat_interleave(g, 0).transpose(1, 2) / math.sqrt(d)
    M = torch.tensor(_mask(nq, nk, causal, window_left))
    s = s.masked_fill(~M, float("-inf"))
    lse = torch.logsumexp(s, -1)
    p = torch.exp(s - torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))[..., None])
    p = torch.where(M, p, torch.zeros_like(p))
    o = p @ V.repeat_interleave(g, 0)
    out = [o.detach().numpy(), lse.detach().numpy()]
    if do is not None:
        o.backward(torch.tensor(do))
        out += [Q.grad.numpy(), K.grad.numpy(), V.grad.numpy()]
    return out


def _qkv(hq, hkv, nq, nk, d, seed=0, scale=1.0):
    r = _rng(seed)
    q = r.normal(size=(hq, nq, d)) * scale
    k = r.normal(size=(hkv, nk, d)) * scale
    v = r.normal(size=(hkv, nk, d))
    do = r.normal(size=(hq, nq, d))
    return q, k, v, do


def _expected_tiles(nq, nk, causal, window_left, bq, bk):
    m = _mask(nq, nk, causal, window_left)
    tiles = masked = 0
    for r0 in range(0, nq, bq):
        for c0 in range(0, nk, bk):
            t = m[r0:r0 + bq, c0:c0 + bk]
            if t.any():
                tiles += 1
                masked += int(not t.all())
    return tiles, masked


class Recorder:
    """A matmul hook that records operand shapes (and can inspect operands)."""

    def __init__(self, inspect=None):
        self.shapes = []
        self.inspect = inspect

    def __call__(self, a, b):
        self.shapes.append((a.shape, b.shape))
        if self.inspect is not None:
            self.inspect(a, b)
        return np.matmul(a, b)

    def flops(self):
        return sum(2 * a[0] * a[1] * b[1] for a, b in self.shapes)


# ---------------------------------------------------------------------------
# Exercise 1: attention_flops
# ---------------------------------------------------------------------------
def test_attention_flops_fa2_benchmark_setting():
    # FA2 section 4.1: hidden 2048, head dim 64 (32 heads), batch 8 at seqlen 2048.
    f = ex.attention_flops(8, 32, 2048, 2048, 64)
    assert f == 4 * 8 * 32 * 2048 * 2048 * 64, "forward = 2 matmuls x 2 FLOPs per multiply-add"
    assert ex.attention_flops(8, 32, 2048, 2048, 64, causal=True) == f / 2, "causal halves the count"


def test_attention_flops_backward_modes():
    f = ex.attention_flops(2, 4, 512, 512, 128)
    assert ex.attention_flops(2, 4, 512, 512, 128, mode="bwd") == 2.5 * f, \
        "backward: 5 matmuls (recompute S, dV, dP, dQ, dK) against the forward's 2"
    assert ex.attention_flops(2, 4, 512, 512, 128, mode="fwd_bwd", causal=True) == 3.5 * f / 2


def test_attention_flops_rectangular():
    assert ex.attention_flops(1, 1, 3, 5, 7) == 4 * 3 * 5 * 7, "use seqlen_q * seqlen_k, not seqlen_q ** 2"
    assert isinstance(ex.attention_flops(1, 1, 3, 5, 7), float)


# ---------------------------------------------------------------------------
# Exercise 2: fast_p
# ---------------------------------------------------------------------------
def test_fast_p_zero_is_correctness_rate():
    correct = [True, False, True, True, False]
    t_ref = [1.0, 1.0, 2.0, 3.0, 1.0]
    t_k = [5.0, 0.1, 9.0, 0.3, 0.2]
    assert ex.fast_p(correct, t_ref, t_k, 0.0) == pytest.approx(0.6), "fast_0 counts every correct kernel"


def test_fast_p_strict_and_needs_correctness():
    correct = [True, True, False, True]
    t_ref = [1.0, 2.0, 1.0, 1.0]
    t_k = [1.0, 1.0, 0.1, 0.5]          # speedups 1, 2, 10, 2
    assert ex.fast_p(correct, t_ref, t_k, 1.0) == pytest.approx(0.5), \
        "speedup = t_ref / t_kernel, strictly greater than p, and only for correct kernels"
    assert ex.fast_p(correct, t_ref, t_k, 2.0) == 0.0, "2x is not *more than* 2x"


def test_fast_p_failed_kernels_are_quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(all="raise"):
            v = ex.fast_p(np.array([False, True, True]), np.array([1.0, 1.0, 1.0]),
                          np.array([np.nan, 0.5, 0.0]), 1.0)
    assert v == pytest.approx(2 / 3) and isinstance(v, float)


# ---------------------------------------------------------------------------
# Exercise 3: grouped launch order
# ---------------------------------------------------------------------------
def test_blocks_loaded_matches_triton_tutorial():
    # Tutorial: a 9x9 tile grid, computing 9 output tiles. Row-major loads 90 blocks, grouped 54.
    assert ex.blocks_loaded(range(9), 9, 9, 9, 1) == 90
    assert ex.blocks_loaded(range(9), 9, 9, 9, 3) == 54


def test_grouped_order_small_case():
    pm, pn = ex.grouped_pid_to_tile(np.arange(12), 4, 3, 2)
    assert list(zip(pm.tolist(), pn.tolist())) == [
        (0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2),
        (2, 0), (3, 0), (2, 1), (3, 1), (2, 2), (3, 2)], "walk down the group's rows, then step right"
    pm, pn = ex.grouped_pid_to_tile(np.arange(12), 4, 3, 1)
    assert np.array_equal(pm, np.arange(12) // 3) and np.array_equal(pn, np.arange(12) % 3), \
        "group size 1 is row-major"


def test_grouped_order_short_last_group_is_a_bijection():
    for m, n, g in [(5, 3, 2), (10, 7, 4), (7, 7, 8)]:
        pm, pn = ex.grouped_pid_to_tile(np.arange(m * n), m, n, g)
        assert pm.max() < m and pn.max() < n, "the last group can be short: min(num_pid_m - first_pid_m, G)"
        assert len(set(zip(pm.tolist(), pn.tolist()))) == m * n, "every tile exactly once"
    pm, pn = ex.grouped_pid_to_tile(np.arange(12, 15), 5, 3, 2)
    assert pm.tolist() == [4, 4, 4] and pn.tolist() == [0, 1, 2]


def test_grouped_pid_scalar_input():
    pm, pn = ex.grouped_pid_to_tile(7, 4, 3, 2)
    assert int(pm) == 3 and int(pn) == 0


# ---------------------------------------------------------------------------
# Exercise 4: scheduling causal work tiles
# ---------------------------------------------------------------------------
def test_causal_tile_costs():
    c = ex.causal_tile_costs(3, 2)
    assert np.array_equal(c, [1, 2, 3, 1, 2, 3]), "head-major, query block i visits i + 1 key blocks"
    assert np.issubdtype(np.asarray(c).dtype, np.integer)


def test_list_schedule_small_cases():
    mk, worker = ex.list_schedule([1, 1, 1, 1, 4], 2)
    assert mk == 6, "in order: the long job comes last and runs alone"
    assert ex.list_schedule([1, 1, 1, 1, 4], 2, "lpt")[0] == 4, "longest first"
    assert ex.list_schedule([3, 3, 2, 2, 2], 2, "lpt")[0] == 7, "Graham's example: LPT gives 7, optimum is 6"
    loads = np.bincount(worker, weights=[1, 1, 1, 1, 4], minlength=2)
    assert loads.max() == mk and worker.shape == (5,)
    with pytest.raises(ValueError):
        ex.list_schedule([1, 2], 2, "random")


def test_lpt_within_grahams_bound():
    r = _rng(4)
    for _ in range(6):
        costs = r.integers(1, 20, size=7)
        m = 3
        opt = min(np.bincount(a, weights=costs, minlength=m).max()
                  for a in map(np.array, itertools.product(range(m), repeat=7)))
        lpt = ex.list_schedule(costs, m, "lpt")[0]
        assert opt <= lpt <= (4 / 3 - 1 / (3 * m)) * opt + 1e-9, "LPT is within 4/3 - 1/(3m) of optimal"


def test_lpt_on_causal_attention_tiles():
    # seqlen 8192 with 128-row blocks (64 query blocks), 16 heads, 132 SMs (H100 SXM).
    c = ex.causal_tile_costs(64, 16)
    naive = ex.list_schedule(c, 132)[0]
    lpt = ex.list_schedule(c, 132, "lpt")[0]
    lower = max(c.sum() / 132, c.max())
    assert (naive, lpt) == (292, 253), "greedy list scheduling, earliest-free worker first"
    assert lpt <= 1.01 * lower, "LPT is within 1% of the lower bound here"


# ---------------------------------------------------------------------------
# Exercise 5: exp2 by polynomial
# ---------------------------------------------------------------------------
def _poly_rel_err(c):
    f = np.linspace(0, 1, 200001, endpoint=False)
    return np.abs(np.polyval(np.asarray(c)[::-1], f) / np.exp2(f) - 1)


def test_fit_exp2_poly_shape_and_p0():
    for deg in (2, 3, 5):
        c = ex.fit_exp2_poly(deg)
        assert c.shape == (deg + 1,) and c[0] == 1.0, "p_0 = 1 exactly, lowest power first"


def test_fit_exp2_poly_is_minimax():
    # FA4 Table 2 reports a max relative error of 8.77e-5 for degree 3 and 3.05e-6 for degree 4.
    e3 = _poly_rel_err(ex.fit_exp2_poly(3))
    e4 = _poly_rel_err(ex.fit_exp2_poly(4))
    assert e3.max() < 9.0e-5, f"degree 3 max rel err {e3.max():.2e}: least squares gives about 1.6e-4"
    assert e4.max() < 3.2e-6, f"degree 4 max rel err {e4.max():.2e}"


def test_exp2_poly_accuracy_float32():
    x = np.linspace(-100, 10, 400001).astype(f32)
    ref = np.exp2(x.astype(np.float64))
    for deg, tol in [(3, 9.5e-5), (5, 2.5e-7)]:
        y = ex.exp2_poly(x, ex.fit_exp2_poly(deg))
        assert y.dtype == np.float32 and y.shape == x.shape
        err = np.abs(y / ref - 1).max()
        assert err < tol, f"degree {deg}: max rel err {err:.2e} (floor, not round, for the integer part)"


def test_exp2_poly_integer_powers_are_exact():
    n = np.arange(-126, 128).astype(f32)
    y = ex.exp2_poly(n, ex.fit_exp2_poly(3))
    assert np.array_equal(y, np.exp2(n.astype(np.float64)).astype(f32)), \
        "2^n must come out exact: p(0) = 1 and the exponent is added to the bits"


def test_exp2_poly_masked_scores_give_zero():
    c = ex.fit_exp2_poly(3)
    x = np.array([[-np.inf, -1000.0], [-127.0, 0.0]], dtype=f32)
    with np.errstate(all="raise"):
        y = ex.exp2_poly(x, c)
    assert y.shape == (2, 2) and np.array_equal(y, np.array([[0, 0], [0, 1]], f32)), \
        "clamp to -127 first: -inf must give exactly 0, never NaN or a garbage bit pattern"


# ---------------------------------------------------------------------------
# Exercise 6: fast Walsh-Hadamard transform
# ---------------------------------------------------------------------------
def test_fwht_matches_scipy_hadamard():
    r = _rng(6)
    for d in (1, 2, 8, 64):
        x = r.normal(size=(3, 5, d))
        h = scipy.linalg.hadamard(d) / math.sqrt(d)
        assert np.allclose(ex.fwht(x), x @ h, atol=1e-12), f"d={d}: Sylvester order, normalized by sqrt(d)"


def test_fwht_orthogonal_involution_and_no_mutation():
    x = _rng(7).normal(size=(4, 128))
    x0 = x.copy()
    y = ex.fwht(x)
    assert np.array_equal(x, x0), "don't modify the input in place"
    assert np.allclose(np.linalg.norm(y, axis=1), np.linalg.norm(x, axis=1)), "H/sqrt(d) is orthogonal"
    assert np.allclose(ex.fwht(y), x, atol=1e-12), "H/sqrt(d) is its own inverse"
    with pytest.raises(ValueError):
        ex.fwht(np.ones((2, 12)))


def test_fwht_never_builds_the_matrix():
    x = _rng(8).normal(size=(4, 4096))
    tracemalloc.start()
    ex.fwht(x)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 3_000_000, f"peak {peak / 1e6:.1f} MB: a 4096 x 4096 matrix would be 134 MB"


def test_incoherent_rotate_keeps_qk_and_spreads_outliers():
    r = _rng(9)
    d = 64
    signs = r.choice([-1.0, 1.0], d)
    q, k = r.normal(size=(10, d)), r.normal(size=(12, d))
    qr, kr = ex.incoherent_rotate(q, signs), ex.incoherent_rotate(k, signs)
    assert np.allclose(qr @ kr.T, q @ k.T, atol=1e-12), "M M^T = I, so Q K^T is unchanged"
    spike = np.zeros(d)
    spike[5] = 100.0
    rot = ex.incoherent_rotate(spike, signs)
    assert np.allclose(np.abs(rot), 100 / math.sqrt(d)), "a single outlier is spread evenly"
    assert not np.allclose(ex.incoherent_rotate(q, signs), ex.fwht(q)), "apply the random signs"


# ---------------------------------------------------------------------------
# Exercise 7: E4M3 and block quantization
# ---------------------------------------------------------------------------
def test_round_to_e4m3_matches_torch():
    r = _rng(10)
    x = r.normal(size=20000) * r.choice([1e-3, 1e-2, 1, 10, 100], 20000)
    special = [0.0, 2.0 ** -10, 3 * 2.0 ** -10, 1.0625, 1.1875, 2.0 ** -6, 0.015, 464.0, 470.0, -460.0, 448.0]
    x = np.concatenate([x, special]).astype(f32)
    ref = torch.tensor(x).to(torch.float8_e4m3fn).double().numpy()
    y = ex.round_to_e4m3(x)
    bad = np.flatnonzero(y != ref)
    assert bad.size == 0, f"mismatch at {x[bad[:5]]}: got {y[bad[:5]]}, want {ref[bad[:5]]}"
    assert y.dtype == np.float64


def test_round_to_e4m3_ties_and_saturation():
    y = ex.round_to_e4m3(np.array([1.0625, 1.1875, -2.0 ** -10, 3 * 2.0 ** -10, 1e6, -1e6]))
    assert np.array_equal(y, [1.0, 1.25, 0.0, 2.0 ** -8, 448.0, -448.0]), \
        "ties go to the even mantissa, subnormals have spacing 2^-9, overflow saturates at 448"


def test_quantize_dequantize_per_tensor():
    x = _rng(11).normal(size=(64, 16)) * 3
    y = ex.quantize_dequantize(x)
    i = np.unravel_index(np.abs(x).argmax(), x.shape)
    assert y[i] == pytest.approx(x[i], rel=1e-12), "the absmax maps exactly to +-448"
    g = y * ex.E4M3_MAX / np.abs(x).max()
    assert np.allclose(ex.round_to_e4m3(g), g, rtol=1e-12, atol=0), \
        "scale = amax / 448 (448 is the e4m3fn max; 240 is the max of the fnuz variant)"
    big = np.abs(x) > np.abs(x).max() / 32
    assert np.all(np.abs(y - x)[big] <= np.abs(x)[big] / 16 + 1e-12), "3 mantissa bits: rel err <= 2^-4"


def test_block_quantization_rescues_small_blocks():
    x = _rng(12).normal(size=(128, 32))
    x[:64] *= 1e-5
    rel = lambda y: np.linalg.norm(y[:64] - x[:64]) / np.linalg.norm(x[:64])  # noqa: E731
    per_tensor = rel(ex.quantize_dequantize(x))
    per_block = rel(ex.quantize_dequantize(x, 64))
    assert per_tensor > 0.3, "with one scale, the small block falls into the subnormals"
    assert per_block < 0.04, "one scale per block keeps 3 bits of precision for each block"


def test_quantize_dequantize_zero_and_short_blocks():
    x = np.zeros((100, 8))
    x[96:] = _rng(13).normal(size=(4, 8))
    with np.errstate(all="raise"):
        y = ex.quantize_dequantize(x, 32)
    assert np.array_equal(y[:96], x[:96]), "an all-zero block stays zero (scale 1, no 0/0)"
    assert np.allclose(y[96:], x[96:], rtol=1 / 16, atol=0), "the last block has only 4 rows"


# ---------------------------------------------------------------------------
# Exercise 8: FP8 attention accuracy (FA3 section 4.3)
# ---------------------------------------------------------------------------
def _attn(q, k, v):
    s = q @ k.T / math.sqrt(q.shape[1])
    p = np.exp(s - s.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True) @ v


def test_fp8_attention_close_on_plain_inputs():
    r = _rng(14)
    q, k, v = (r.normal(size=(64, 32)) for _ in range(3))
    ref = _attn(q, k, v)
    signs = r.choice([-1.0, 1.0], 32)
    for kw in [{}, {"block_rows": 16}, {"block_rows": 16, "signs": signs}]:
        o = ex.fp8_attention(q, k, v, **kw)
        assert o.shape == (64, 32)
        err = np.sqrt(np.mean((o - ref) ** 2))
        assert 1e-4 < err < 1e-2, f"{kw}: rmse {err:.1e}: quantize all of Q, K, V, rotate only Q and K"


def test_fp8_attention_quantizes_v():
    v = _rng(15).normal(size=(40, 16))
    o = ex.fp8_attention(np.zeros((5, 16)), np.zeros((40, 16)), v)   # all scores 0: uniform attention
    assert np.allclose(o, ex.quantize_dequantize(v).mean(0), atol=1e-12), "V goes through FP8 too"


def test_fp8_attention_uses_block_rows():
    r = _rng(16)
    q, k, v = (r.normal(size=(64, 16)) for _ in range(3))
    v[:16] *= 50.0                                   # one loud block: per-tensor scaling crushes the rest
    signs = r.choice([-1.0, 1.0], 16)
    qq, kk = (ex.quantize_dequantize(ex.incoherent_rotate(t, signs), 16) for t in (q, k))
    want = _attn(qq, kk, ex.quantize_dequantize(v, 16))
    assert np.allclose(ex.fp8_attention(q, k, v, 16, signs), want, atol=1e-12), \
        "rotate Q and K, then quantize Q, K, V with one scale per block of block_rows rows"
    assert not np.allclose(ex.fp8_attention(q, k, v, 16), ex.fp8_attention(q, k, v), atol=1e-6), \
        "block_rows must change the scales"


def test_fp8_attention_incoherent_processing_helps_with_outliers():
    # FA3 section 4.3 inputs: N(0, 1) plus N(0, 100) on 0.1% of entries.
    errs = {"tensor": [], "hadamard": []}
    for seed in range(4):
        r = _rng(100 + seed)
        q, k, v = (r.normal(size=(512, 128)) + r.normal(scale=10, size=(512, 128)) * (r.random((512, 128)) < 1e-3)
                   for _ in range(3))
        ref = _attn(q, k, v)
        signs = r.choice([-1.0, 1.0], 128)
        errs["tensor"].append(np.sqrt(np.mean((ex.fp8_attention(q, k, v) - ref) ** 2)))
        errs["hadamard"].append(np.sqrt(np.mean((ex.fp8_attention(q, k, v, 64, signs) - ref) ** 2)))
    t, h = np.mean(errs["tensor"]), np.mean(errs["hadamard"])
    assert h < 0.85 * t, f"rmse per-tensor {t:.2e}, block + Hadamard {h:.2e}"


# ---------------------------------------------------------------------------
# Exercise 9: flash_forward
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cfg", [
    dict(hq=2, hkv=2, nq=64, nk=64, d=8, causal=False, w=None, bq=16, bk=16),
    dict(hq=4, hkv=2, nq=70, nk=70, d=8, causal=True, w=None, bq=16, bk=16),
    dict(hq=2, hkv=1, nq=37, nk=90, d=8, causal=True, w=20, bq=16, bk=32),
    dict(hq=4, hkv=1, nq=45, nk=45, d=16, causal=False, w=10, bq=8, bk=16),
])
def test_flash_forward_matches_dense(cfg):
    q, k, v, _ = _qkv(cfg["hq"], cfg["hkv"], cfg["nq"], cfg["nk"], cfg["d"])
    o, lse, _ = ex.flash_forward(q, k, v, cfg["causal"], cfg["w"], cfg["bq"], cfg["bk"])
    o_ref, lse_ref = _torch_ref(q, k, v, cfg["causal"], cfg["w"])
    assert o.shape == o_ref.shape and lse.shape == lse_ref.shape
    assert np.allclose(o, o_ref, atol=1e-10), "check GQA (h // group), bottom-right causal and the window"
    assert np.allclose(lse, lse_ref, atol=1e-10), "lse in natural log: (m + log2 l) * ln 2"


def test_flash_forward_matches_sdpa_causal():
    q, k, v, _ = _qkv(3, 3, 50, 50, 16, seed=1)
    o, _, _ = ex.flash_forward(q, k, v, causal=True, block_q=16, block_k=8)
    ref = F.scaled_dot_product_attention(*(torch.tensor(t) for t in (q, k, v)), is_causal=True).numpy()
    assert np.allclose(o, ref, atol=1e-10)


def test_flash_forward_empty_rows():
    q, k, v, _ = _qkv(1, 1, 50, 30, 4, seed=2)       # Nq > Nk: the first 20 queries see nothing
    with np.errstate(all="raise"):
        o, lse, _ = ex.flash_forward(q, k, v, causal=True, block_q=16, block_k=8)
    assert np.all(o[0, :20] == 0) and np.all(np.isneginf(lse[0, :20])), "empty rows: o = 0, lse = -inf"
    o_ref, _ = _torch_ref(q, k, v, causal=True)
    assert np.allclose(o, o_ref, atol=1e-10)


@pytest.mark.parametrize("nq,nk,causal,w,bq,bk", [
    (128, 128, True, None, 32, 32), (100, 160, True, None, 16, 32), (96, 96, True, 20, 16, 16),
    (64, 64, False, None, 32, 32),
])
def test_flash_forward_skips_masked_tiles(nq, nk, causal, w, bq, bk):
    q, k, v, _ = _qkv(1, 1, nq, nk, 8, seed=3)
    _, _, stats = ex.flash_forward(q, k, v, causal, w, bq, bk)
    tiles, masked = _expected_tiles(nq, nk, causal, w, bq, bk)
    assert stats["tiles"] == tiles, f"visit only tiles with a visible entry ({tiles}), got {stats['tiles']}"
    assert stats["masked_tiles"] == masked, "mask only the tiles the mask cuts through"


def test_flash_forward_matmul_hook_tiles_and_flops():
    q, k, v, _ = _qkv(4, 2, 100, 100, 8, seed=4)
    rec = Recorder()
    _, _, stats = ex.flash_forward(q, k, v, block_q=32, block_k=16, matmul=rec)
    assert len(rec.shapes) == 2 * stats["tiles"], "two tile products per tile: S = Q K^T and P V"
    assert all(max(a) <= 32 and max(b) <= 32 for a, b in rec.shapes), "never multiply full-length operands"
    assert rec.flops() == ex.attention_flops(1, 4, 100, 100, 8), "the counted FLOPs equal the convention"


def test_flash_forward_lazy_rescaling_is_exact():
    q, k, v, _ = _qkv(2, 2, 256, 256, 16, seed=5, scale=1.5)
    seen = []

    def watch(a, b):
        if b.shape[1] == 16 and a.shape[1] == 32:   # the P @ V product: (bq, bk) @ (bk, d)
            seen.append(a.max())

    o0, l0, s0 = ex.flash_forward(q, k, v, True, block_q=16, block_k=32)
    o8, l8, s8 = ex.flash_forward(q, k, v, True, block_q=16, block_k=32, rescale_threshold=8.0,
                                  matmul=Recorder(watch))
    assert np.allclose(o8, o0, atol=1e-12) and np.allclose(l8, l0, atol=1e-12), \
        "a stale max changes nothing once you divide by l"
    assert s8["rescales"] * 3 < s0["rescales"], f"threshold 8 should skip most rescales: {s8} vs {s0}"
    assert max(seen) <= 2.0 ** 8 * (1 + 1e-12), "with a stale max, P is bounded by 2^threshold"
    assert max(seen) > 1.0, "keep the old max when the new one is within the threshold"


def test_flash_forward_no_overflow_on_large_scores():
    q, k, v, _ = _qkv(1, 1, 40, 40, 8, seed=6, scale=30.0)
    with np.errstate(over="raise", invalid="raise"):
        o, _, _ = ex.flash_forward(q, k, v, block_q=16, block_k=16)
    o_ref, _ = _torch_ref(q, k, v)
    assert np.allclose(o, o_ref, atol=1e-9), "subtract the running max before exp2"


# ---------------------------------------------------------------------------
# Exercise 10: flash_backward
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cfg", [
    dict(hq=2, hkv=2, nq=64, nk=64, d=8, causal=False, w=None, bq=16, bk=16),
    dict(hq=4, hkv=2, nq=70, nk=70, d=8, causal=True, w=None, bq=16, bk=32),
    dict(hq=6, hkv=2, nq=37, nk=90, d=8, causal=True, w=20, bq=16, bk=16),
    dict(hq=4, hkv=1, nq=45, nk=45, d=16, causal=False, w=10, bq=8, bk=16),
])
def test_flash_backward_matches_autograd(cfg):
    q, k, v, do = _qkv(cfg["hq"], cfg["hkv"], cfg["nq"], cfg["nk"], cfg["d"], seed=7)
    o, lse, _ = ex.flash_forward(q, k, v, cfg["causal"], cfg["w"], cfg["bq"], cfg["bk"])
    dq, dk, dv = ex.flash_backward(q, k, v, o, do, lse, cfg["causal"], cfg["w"], cfg["bq"], cfg["bk"])
    _, _, dq_r, dk_r, dv_r = _torch_ref(q, k, v, cfg["causal"], cfg["w"], do)
    assert dk.shape == k.shape and dv.shape == v.shape, "dK, dV have the K/V head count (sum over the group)"
    assert np.allclose(dv, dv_r, atol=1e-10), "dV = P^T dO"
    assert np.allclose(dk, dk_r, atol=1e-10), "dK = dS^T Q / sqrt(d), dS = P * (dP - D)"
    assert np.allclose(dq, dq_r, atol=1e-10), "dQ = dS K / sqrt(d)"


def test_flash_backward_uses_saved_lse():
    q, k, v, do = _qkv(1, 1, 48, 48, 8, seed=8)
    o, lse, _ = ex.flash_forward(q, k, v, block_q=16, block_k=16)
    _, _, dv = ex.flash_backward(q, k, v, o, do, lse, block_q=16, block_k=16)
    _, _, dv2 = ex.flash_backward(q, k, v, o, do, lse + math.log(2), block_q=16, block_k=16)
    assert np.allclose(dv2, dv / 2, atol=1e-12), "rebuild P as exp(S - L) from the saved L, don't renormalize"


def test_flash_backward_matmul_count_and_shapes():
    q, k, v, do = _qkv(4, 2, 100, 100, 8, seed=9)
    o, lse, stats = ex.flash_forward(q, k, v, True, block_q=32, block_k=16)
    rec = Recorder()
    ex.flash_backward(q, k, v, o, do, lse, True, block_q=32, block_k=16, matmul=rec)
    assert len(rec.shapes) == 7 * stats["tiles"], "4 products per tile in the dK/dV pass, 3 in the dQ pass"
    assert all(max(a) <= 32 and max(b) <= 32 for a, b in rec.shapes), "tile products only"
    q, k, v, do = _qkv(2, 2, 64, 64, 8)
    o, lse, _ = ex.flash_forward(q, k, v)
    rec2 = Recorder()
    ex.flash_backward(q, k, v, o, do, lse, matmul=rec2)
    assert rec2.flops() == 1.4 * ex.attention_flops(1, 2, 64, 64, 8, mode="bwd"), \
        "no atomics costs 7 matmuls instead of 5: S and dP are computed twice"


def test_flash_backward_empty_rows_are_zero():
    q, k, v, do = _qkv(2, 1, 50, 30, 4, seed=10)
    o, lse, _ = ex.flash_forward(q, k, v, causal=True, block_q=16, block_k=8)
    with np.errstate(all="raise"):
        dq, dk, dv = ex.flash_backward(q, k, v, o, do, lse, causal=True, block_q=16, block_k=8)
    assert np.all(dq[:, :20] == 0), "rows with no visible key get zero gradient, not NaN"
    _, _, dq_r, dk_r, dv_r = _torch_ref(q, k, v, causal=True, do=do)
    assert np.allclose(dq, dq_r, atol=1e-10) and np.allclose(dk, dk_r, atol=1e-10) and np.allclose(dv, dv_r, atol=1e-10)


def test_flash_kernels_never_materialize_scores():
    n, d = 1024, 8
    q, k, v, do = _qkv(1, 1, n, n, d, seed=11)
    tracemalloc.start()
    o, lse, _ = ex.flash_forward(q, k, v, True, block_q=64, block_k=64)
    _, peak_f = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    ex.flash_backward(q, k, v, o, do, lse, True, block_q=64, block_k=64)
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_f < 2_000_000 and peak_b < 2_000_000, \
        f"peaks {peak_f / 1e6:.2f} / {peak_b / 1e6:.2f} MB: one {n} x {n} float64 array is 8.4 MB"


# ---------------------------------------------------------------------------
# Debug drills
# ---------------------------------------------------------------------------
def _softmax_ref(q, k, v, causal):
    q, k, v = (t.astype(np.float64) for t in (q, k, v))
    s = q @ k.T / math.sqrt(q.shape[1])
    if causal:
        s = np.where(np.tril(np.ones(s.shape, bool)), s, -np.inf)
    lse = np.log(np.exp(s - s.max(1, keepdims=True)).sum(1)) + s.max(1)
    return np.exp(s - lse[:, None]) @ v, lse


def test_debug_masked_load_ragged_lengths():
    r = _rng(20)
    for n in (37, 64, 100, 130):
        for causal in (False, True):
            q, k, v = (r.normal(size=(n, 16)).astype(f32) for _ in range(3))
            o, _ = dbg_load.attention_forward(q, k, v, causal)
            ref, _ = _softmax_ref(q, k, v, causal)
            assert np.allclose(o, ref, atol=1e-5), \
                f"N={n}, causal={causal}: what score does a padded key get after a masked load?"


def test_debug_masked_load_lse():
    r = _rng(21)
    q, k, v = (r.normal(size=(100, 16)).astype(f32) for _ in range(3))
    _, lse = dbg_load.attention_forward(q, k, v, False)
    _, lse_ref = _softmax_ref(q, k, v, False)
    assert np.allclose(lse, lse_ref, atol=1e-5), "padded keys must not add exp(0 - m) to the row sum"


def test_debug_lse_backward_gradcheck():
    torch.manual_seed(0)
    q, k, v = (torch.randn(40, 8, dtype=torch.float64, requires_grad=True) for _ in range(3))
    assert torch.autograd.gradcheck(lambda a, b, c: dbg_lse.TiledAttention.apply(a, b, c, 16), (q, k, v),
                                    raise_exception=False), "what statistic does the backward need to rebuild P?"


def test_debug_lse_backward_matches_sdpa():
    torch.manual_seed(1)
    q, k, v, do = (torch.randn(50, 16, dtype=torch.float64) for _ in range(4))
    grads = []
    for fn in (lambda a, b, c: dbg_lse.TiledAttention.apply(a, b, c, 16),
               lambda a, b, c: F.scaled_dot_product_attention(a[None], b[None], c[None])[0]):
        a, b, c = (t.clone().requires_grad_() for t in (q, k, v))
        fn(a, b, c).backward(do)
        grads.append((a.grad, b.grad, c.grad))
    for name, g, r in zip("qkv", grads[0], grads[1]):
        assert torch.allclose(g, r, atol=1e-10), f"d{name}: P = exp(S - L) needs L = m + log(l)"


# ---------------------------------------------------------------------------
# GPU: the Triton build (build/starter.py). Runs only where CUDA is available.
# ---------------------------------------------------------------------------
def _build():
    return load(__file__, "build/starter")


@pytest.mark.gpu
@pytest.mark.parametrize("h,hkv,n,d,causal", [(4, 4, 256, 64, False), (4, 2, 300, 64, True),
                                              (2, 1, 129, 128, True), (3, 3, 77, 32, False)])
def test_build_triton_matches_reference(h, hkv, n, d, causal):
    b = _build()
    torch.manual_seed(0)
    q = torch.randn(2, h, n, d, device="cuda", dtype=torch.float16)
    k = torch.randn(2, hkv, n, d, device="cuda", dtype=torch.float16)
    v = torch.randn(2, hkv, n, d, device="cuda", dtype=torch.float16)
    do = torch.randn(2, h, n, d, device="cuda", dtype=torch.float16)
    ref = b._grads(b.reference, q.float(), k.float(), v.float(), do.float(), causal)
    pt = b._grads(b.reference, q, k, v, do, causal)
    ours = b._grads(b.flash_attention, q, k, v, do, causal)
    for name, r, p, o, factor in zip(["out", "dq", "dk", "dv"], ref, pt, ours, [2, 3, 3, 3]):
        err, err_pt = (o.float() - r).abs().max().item(), (p.float() - r).abs().max().item()
        assert err <= factor * err_pt + 1e-6, f"{name}: error {err:.2e} vs PyTorch fp16 {err_pt:.2e}"


@pytest.mark.gpu
@pytest.mark.parametrize("causal", [False, True])
def test_build_triton_cs336_interface(causal):
    b = _build()
    torch.manual_seed(0)
    q, k, v = (torch.randn(4, 128, 64, device="cuda", requires_grad=True) for _ in range(3))
    o = b.FlashAttentionTriton.apply(q, k, v, causal)
    saved = [t for t in o.grad_fn.saved_tensors if t.shape == (4, 128)]
    assert len(saved) == 1, "save exactly one (batch, n_queries) tensor: the logsumexp"
    s = q @ k.transpose(1, 2) / 8
    if causal:
        s = s.masked_fill(torch.ones(128, 128, device="cuda", dtype=torch.bool).triu(1), float("-inf"))
    torch.testing.assert_close(saved[0], torch.logsumexp(s, -1), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(o, torch.softmax(s, -1) @ v, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
def test_build_triton_backward_is_deterministic():
    b = _build()
    torch.manual_seed(0)
    q, k, v, do = (torch.randn(2, 8, 1000, 64, device="cuda", dtype=torch.bfloat16) for _ in range(4))
    g1 = b._grads(b.flash_attention, q, k, v, do, True)
    g2 = b._grads(b.flash_attention, q, k, v, do, True)
    assert all(torch.equal(x, y) for x, y in zip(g1[1:], g2[1:])), "no atomics: bitwise equal gradients"
