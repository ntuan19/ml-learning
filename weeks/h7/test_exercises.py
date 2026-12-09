"""Tests for Week H7. Run: pytest weeks/h7 -q

CPU tests check the systolic-array simulators, the TPU v1 arithmetic and the
low-precision models against NumPy, PyTorch and hand-computed values. Tests
marked `neuron` run the build's NKI kernel on the NKI CPU simulator; they are
skipped unless the Neuron packages are installed (Linux x86_64, see README).
"""
import math

import numpy as np
import pytest
import torch

from mlgrade import load

ex = load(__file__)
dbg_shift = load(__file__, "debug_systolic_shift")
dbg_accum = load(__file__, "debug_bf16_accum")
bld = load(__file__, "build/starter")


def wavefront_counts(M, K, N):
    """Number of (m, k, n) with m + k + n = t, for each t: the ideal WS activity."""
    out = np.zeros(M + K + N - 2, dtype=np.int64)
    for m in range(M):
        for k in range(K):
            for n in range(N):
                out[m + k + n] += 1
    return out


def bf16_ref(x):
    return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(torch.bfloat16).to(torch.float32).numpy()


# ---------------------------------------------------------------------------
# Exercise 1: skew / unskew
# ---------------------------------------------------------------------------
def test_skew_staircase_by_hand():
    X = np.arange(1, 7).reshape(2, 3)          # [[1,2,3],[4,5,6]]
    S = ex.skew(X)
    expected = np.array([[1, 0, 0],
                         [4, 2, 0],
                         [0, 5, 3],
                         [0, 0, 6]])
    assert S.shape == (4, 3), "skew of (M, K) must have shape (M + K - 1, K)"
    assert np.array_equal(S, expected), "column k must start k cycles late: S[t, k] = X[t - k, k]"
    assert S.dtype == X.dtype, "skew must keep the dtype of X"


def test_skew_pads_with_zeros():
    rng = np.random.default_rng(1)
    X = rng.integers(1, 9, (5, 4))
    S = ex.skew(X)
    t, k = np.indices(S.shape)
    outside = (t - k < 0) | (t - k >= 5)
    assert np.all(S[outside] == 0), "entries outside the staircase must be zero padding"
    assert np.all(S[~outside] != 0), "every element of X must appear once in the stream"


@pytest.mark.parametrize("shape", [(5, 3), (1, 4), (4, 1), (6, 6)])
def test_unskew_inverts_skew(shape):
    X = np.random.default_rng(2).standard_normal(shape)
    assert np.array_equal(ex.unskew(ex.skew(X)), X), "unskew(skew(X)) must return X exactly"


# ---------------------------------------------------------------------------
# Exercise 2: weight-stationary systolic array
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("M,K,N", [(4, 3, 5), (7, 2, 6), (1, 5, 3), (6, 6, 1), (3, 8, 8)])
def test_ws_matches_matmul_exactly_on_integers(M, K, N):
    rng = np.random.default_rng(M * 100 + K * 10 + N)
    X = rng.integers(-9, 10, (M, K))
    W = rng.integers(-9, 10, (K, N))
    Y, _, _ = ex.ws_systolic_matmul(X, W)
    assert Y.shape == (M, N)
    assert np.array_equal(Y, X @ W), "WS array must reproduce X @ W exactly on integers (check the skew and the shift order)"


def test_ws_floats_and_degenerate_shapes():
    rng = np.random.default_rng(3)
    for M, K, N in [(1, 1, 1), (2, 1, 1), (1, 1, 4), (9, 4, 7)]:
        X, W = rng.standard_normal((M, K)), rng.standard_normal((K, N))
        Y, cycles, _ = ex.ws_systolic_matmul(X, W)
        np.testing.assert_allclose(Y, X @ W, rtol=1e-12, atol=1e-12)
        assert cycles == M + K + N - 2


@pytest.mark.parametrize("M,K,N", [(4, 3, 5), (10, 4, 2), (1, 7, 7)])
def test_ws_cycle_count_is_fill_stream_drain(M, K, N):
    _, cycles, active = ex.ws_systolic_matmul(np.ones((M, K)), np.ones((K, N)))
    assert cycles == M + K + N - 2, "cycles = (K - 1) fill + M stream + (N - 1) drain"
    assert len(active) == cycles


@pytest.mark.parametrize("M,K,N", [(4, 3, 5), (6, 2, 3), (2, 5, 4)])
def test_ws_activity_is_a_diagonal_wavefront(M, K, N):
    _, _, active = ex.ws_systolic_matmul(np.ones((M, K)), np.ones((K, N)))
    assert int(np.sum(active)) == M * K * N, "every MAC happens exactly once"
    assert np.array_equal(np.asarray(active), wavefront_counts(M, K, N)), (
        "PE (k, n) works on row m at cycle m + k + n: active[t] counts the (m, k, n) with m + k + n = t")


def test_ws_activity_counts_real_zeros_too():
    rng = np.random.default_rng(13)
    M, K, N = 5, 4, 6
    X = rng.integers(-2, 3, (M, K)) * (rng.random((M, K)) < 0.5)   # many genuine zeros in X
    W = rng.integers(-2, 3, (K, N)) * (rng.random((K, N)) < 0.5)   # and in W
    Y, _, active = ex.ws_systolic_matmul(X, W)
    assert np.array_equal(Y, X @ W)
    assert np.array_equal(np.asarray(active), wavefront_counts(M, K, N)), (
        "active counts PEs holding a real element of X, even when that element or its weight is 0: "
        "track validity separately from the value")


# ---------------------------------------------------------------------------
# Exercise 3: output-stationary systolic array
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("M,K,N", [(3, 4, 5), (5, 1, 2), (1, 6, 1), (4, 4, 4)])
def test_os_matches_matmul(M, K, N):
    rng = np.random.default_rng(10 + M + K + N)
    A = rng.integers(-9, 10, (M, K))
    B = rng.integers(-9, 10, (K, N))
    C, cycles, done = ex.os_systolic_matmul(A, B)
    assert np.array_equal(C, A @ B), "OS array must reproduce A @ B exactly on integers"
    assert cycles == M + N + K - 2


def test_os_finish_times():
    M, K, N = 3, 4, 5
    _, cycles, done = ex.os_systolic_matmul(np.ones((M, K)), np.ones((K, N)))
    i, j = np.indices((M, N))
    assert np.array_equal(np.asarray(done), i + j + K - 1), "PE (i, j) adds its last product at cycle i + j + K - 1"
    assert int(np.max(done)) == cycles - 1


# ---------------------------------------------------------------------------
# Exercise 4: TPU v1 layer timing
# ---------------------------------------------------------------------------
def test_mxu_reproduces_the_600x600_example():
    T256, t256, _ = ex.mxu_layer_time(600, 600, batch=96, array=256)
    T512, t512, _ = ex.mxu_layer_time(600, 600, batch=96, array=512)
    assert T256 == 9 and T512 == 4, "600 x 600 pads to 3 x 3 tiles of 256 and 2 x 2 tiles of 512"
    assert 17e-6 <= t256 <= 19e-6, f"paper: about 18 us on 256 x 256, got {t256 * 1e6:.2f} us"
    assert 31e-6 <= t512 <= 33.5e-6, f"paper: about 32 us on 512 x 512, got {t512 * 1e6:.2f} us"
    assert t512 > 1.7 * t256, "the bigger array is slower: it loads 4x the bytes per tile"


def test_mxu_exact_timeline():
    # Tiny numbers you can check by hand: L = 4/8 s, S = 3 s, D = 2 s, T = 4.
    T, sec, util = ex.mxu_layer_time(4, 4, batch=3, array=2, weight_bw=8.0, clock_hz=1.0)
    assert T == 4
    assert sec == pytest.approx(0.5 + 3 * max(0.5, 3.0) + 3.0 + 2.0), "total = L + (T-1) max(L, S) + S + D"
    assert util == pytest.approx(3 * 4 * 4 / (2 * 2 * 1.0 * sec))


def test_mxu_padding_and_bytes():
    T, _, _ = ex.mxu_layer_time(257, 256, batch=8)
    assert T == 2, "a partial tile still costs a whole tile"
    _, t1, _ = ex.mxu_layer_time(2048, 2048, batch=8, bytes_per_weight=1)
    _, t2, _ = ex.mxu_layer_time(2048, 2048, batch=8, bytes_per_weight=2)
    assert t2 / t1 == pytest.approx(2.0, rel=0.02), "a weight-bound layer takes twice as long with 2-byte weights"


def test_mxu_large_batch_is_compute_bound():
    _, sec, util = ex.mxu_layer_time(256, 256, batch=1_000_000)
    assert sec == pytest.approx(1_000_000 / 700e6, rel=5e-3), "streaming dominates; load and drain are a few microseconds"
    assert util > 0.99


# ---------------------------------------------------------------------------
# Exercise 5: int8 quantization
# ---------------------------------------------------------------------------
def test_quantize_per_tensor_range_and_error():
    x = np.random.default_rng(4).standard_normal((64, 32)).astype(np.float32)
    q, scale = ex.quantize_int8(x)
    assert q.dtype == np.int8 and q.shape == x.shape
    assert np.ndim(scale) == 0 or np.size(scale) == 1
    assert float(scale) == pytest.approx(np.abs(x).max() / 127, rel=1e-6), "scale = max|x| / 127"
    assert np.abs(q.astype(int)).max() == 127, "the largest |x| must map to +-127"
    assert np.abs(q * scale - x).max() <= float(scale) / 2 + 1e-7, "round-to-nearest error is at most scale / 2"


def test_quantize_rounds_half_to_even():
    x = np.array([0.5, 1.5, 2.5, -2.5, 127.0], dtype=np.float32)   # scale is exactly 1
    q, scale = ex.quantize_int8(x)
    assert float(scale) == 1.0
    assert q.tolist() == [0, 2, 2, -2, 127], "use round-half-to-even (np.rint), not floor(x + 0.5)"


def test_quantize_per_channel_beats_per_tensor_on_an_outlier_column():
    rng = np.random.default_rng(5)
    W = rng.standard_normal((128, 16)).astype(np.float32) * 0.02
    W[:, 3] *= 100.0                                               # one outlier output channel
    qt, st = ex.quantize_int8(W)
    qc, sc = ex.quantize_int8(W, axis=0)
    assert np.shape(sc) == (1, 16), "axis=0 keeps dims: one scale per column"
    np.testing.assert_allclose(np.ravel(sc), np.abs(W).max(axis=0) / 127, rtol=1e-6)
    err_t = np.abs(qt * st - W)[:, [c for c in range(16) if c != 3]].mean()
    err_c = np.abs(qc * sc - W)[:, [c for c in range(16) if c != 3]].mean()
    assert err_c < err_t / 20, "per-channel scales protect the small channels from the outlier"


def test_quantize_zero_tensor():
    q, scale = ex.quantize_int8(np.zeros((3, 4), dtype=np.float32))
    assert np.all(q == 0) and float(np.max(scale)) == 1.0, "max|x| = 0 must give scale 1, not a division by zero"


# ---------------------------------------------------------------------------
# Exercise 6: integer accumulation
# ---------------------------------------------------------------------------
def test_int8_gemm_matches_exact_product():
    rng = np.random.default_rng(6)
    xq = rng.integers(-128, 128, (8, 300)).astype(np.int8)
    wq = rng.integers(-128, 128, (300, 5)).astype(np.int8)
    out = ex.int8_gemm(xq, wq)
    assert np.asarray(out).dtype == np.int64
    assert np.array_equal(out, xq.astype(np.int64) @ wq.astype(np.int64)), "int8 products must be summed exactly (no int8 overflow)"


def test_int8_gemm_wraps_like_twos_complement():
    k_safe = 131071
    x = np.full((1, k_safe), -128, dtype=np.int8)
    w = np.full((k_safe, 1), -128, dtype=np.int8)
    assert ex.int8_gemm(x, w)[0, 0] == k_safe * 16384, "131071 products of 16384 still fit in int32"
    x = np.full((1, k_safe + 1), -128, dtype=np.int8)
    w = np.full((k_safe + 1, 1), -128, dtype=np.int8)
    assert ex.int8_gemm(x, w)[0, 0] == -2**31, "2**31 wraps to -2**31 in a 32-bit accumulator"
    x16 = np.full((1, 4), 100, dtype=np.int8)
    w16 = np.full((4, 1), 100, dtype=np.int8)
    assert ex.int8_gemm(x16, w16, acc_bits=16)[0, 0] == 40000 - 65536, "40000 wraps to -25536 in 16 bits"


def test_int8_gemm_wide_accumulator_does_not_wrap_at_32_bits():
    k = 131072
    x = np.full((1, k), -128, dtype=np.int8)
    w = np.full((k, 1), -128, dtype=np.int8)
    assert ex.int8_gemm(x, w, acc_bits=40)[0, 0] == 2**31, (
        "a 40-bit accumulator holds 2**31: sum the products exactly (int64) before wrapping, not in int32")


def test_max_safe_k():
    assert ex.max_safe_k(32) == 131071, "(2**31 - 1) // (128 * 128): the largest product is (-128) * (-128)"
    assert ex.max_safe_k(16) == 1, "a 16-bit accumulator holds one int8 product, so TPU v1 uses 32 bits"
    assert ex.max_safe_k(24) == 511
    assert ex.max_safe_k(32, signed=False) == (2**32 - 1) // (255 * 255)
    assert ex.max_safe_k(16, a_bits=4, w_bits=4) == 32767 // 64
    assert ex.max_safe_k(32, a_bits=8, w_bits=4) == (2**31 - 1) // (128 * 8), "operand widths can differ"


# ---------------------------------------------------------------------------
# Exercise 7: bfloat16 rounding
# ---------------------------------------------------------------------------
def test_bf16_matches_torch_on_random_values():
    rng = np.random.default_rng(7)
    x = (rng.standard_normal(200_000) * np.exp(rng.uniform(-80, 80, 200_000))).astype(np.float32)
    out = ex.round_to_bf16(x)
    assert out.dtype == np.float32 and out.shape == x.shape
    assert np.array_equal(out, bf16_ref(x), equal_nan=True), "must equal torch's float32 -> bfloat16 rounding"
    assert np.all((out.view(np.uint32) & 0xFFFF) == 0), "the low 16 bits must be zero"


def test_bf16_ties_go_to_even():
    one = 1.0
    x = np.array([one + 2**-8, one + 3 * 2**-8, -(one + 2**-8), 256.0 + 1.0, 256.0 + 3.0], dtype=np.float32)
    out = ex.round_to_bf16(x)
    assert out.tolist() == [1.0, 1.0 + 2**-6, -1.0, 256.0, 260.0], (
        "halfway cases round to the neighbour with an even last bit (not up, not toward zero)")


def test_bf16_keeps_every_nan():
    bits = np.array([0x7F800001, 0xFF800001, 0x7F807FFF, 0x7FC00000], dtype=np.uint32)
    out = ex.round_to_bf16(bits.view(np.float32))
    assert np.all(np.isnan(out)), "a NaN whose payload sits in the low 16 bits must not round to inf"


def test_bf16_special_values():
    x = np.array([np.inf, -np.inf, np.nan, 0.0, -0.0, 1e-40, 3.4e38, -3.4e38, 3.38e38], dtype=np.float32)
    out = ex.round_to_bf16(x)
    ref = bf16_ref(x)
    assert np.array_equal(out, ref, equal_nan=True)
    assert np.isnan(out[2]), "NaN must stay NaN"
    assert np.signbit(out[4]), "-0.0 must keep its sign"
    assert np.isinf(out[6]) and np.isinf(out[7]), "values past the largest bfloat16 round to inf"


# ---------------------------------------------------------------------------
# Exercise 8: bf16 vs fp32 accumulation
# ---------------------------------------------------------------------------
def test_bf16_running_sum_of_ones_stalls_at_256():
    a, b = np.ones((1, 4096)), np.ones((4096, 1))
    assert ex.matmul_lowp(a, b, "bf16")[0, 0] == 256.0, "256 + 1 rounds back to 256 in bfloat16 (8 significant bits)"
    assert ex.matmul_lowp(a, b, "fp32")[0, 0] == 4096.0


def test_fp32_accumulation_matches_float64_of_bf16_inputs():
    rng = np.random.default_rng(8)
    A, B = rng.standard_normal((6, 512)), rng.standard_normal((512, 5))
    out = ex.matmul_lowp(A, B, "fp32")
    assert out.dtype == np.float32
    ref = bf16_ref(A).astype(np.float64) @ bf16_ref(B).astype(np.float64)
    scale = np.abs(bf16_ref(A)).astype(np.float64) @ np.abs(bf16_ref(B)).astype(np.float64)
    assert np.all(np.abs(out - ref) <= 512 * 2**-24 * scale), "fp32 accumulation error is bounded by K * u32 * sum|products|"
    raw = A @ B
    assert np.abs(out - raw).max() > 1e-3, "the inputs must be rounded to bf16 first"


def test_fp32_running_sum_is_sequential_float32():
    a = np.array([[1.0, 2.0**-24, 2.0**-24]])
    b = np.ones((3, 1))
    assert ex.matmul_lowp(a, b, "fp32")[0, 0] == 1.0, (
        "in float32, 1 + 2**-24 rounds back to 1 (a tie, to even), twice; a float64 sum would give 1 + 2**-23")


def test_bf16_accumulation_matches_a_torch_loop():
    rng = np.random.default_rng(9)
    A, B = rng.uniform(0, 1, (3, 64)), rng.uniform(0, 1, (64, 4))
    At = torch.from_numpy(A.astype(np.float32)).to(torch.bfloat16).float()
    Bt = torch.from_numpy(B.astype(np.float32)).to(torch.bfloat16).float()
    s = torch.zeros(3, 4, dtype=torch.bfloat16)
    for k in range(64):
        s = (s.float() + torch.outer(At[:, k], Bt[k, :])).to(torch.bfloat16)
    np.testing.assert_array_equal(ex.matmul_lowp(A, B, "bf16"), s.float().numpy())


def test_bf16_accumulation_error_grows():
    rng = np.random.default_rng(10)
    A, B = rng.uniform(0, 1, (4, 1024)), rng.uniform(0, 1, (1024, 4))
    ref = bf16_ref(A).astype(np.float64) @ bf16_ref(B).astype(np.float64)
    e32 = np.abs(ex.matmul_lowp(A, B, "fp32") - ref).max() / ref.max()
    e16 = np.abs(ex.matmul_lowp(A, B, "bf16") - ref).max() / ref.max()
    assert e16 > 100 * e32, "a bf16 running sum loses far more than an fp32 one"
    with pytest.raises(ValueError):
        ex.matmul_lowp(A, B, "fp16")


# ---------------------------------------------------------------------------
# Exercise 9: the NKI tiled matmul, in NumPy
# ---------------------------------------------------------------------------
def test_nki_tiled_matmul_semantics_fp32_out():
    rng = np.random.default_rng(11)
    lhsT, rhs = rng.standard_normal((384, 256)), rng.standard_normal((384, 1024))
    out, calls = ex.nki_tiled_matmul(lhsT, rhs, out_dtype="fp32")
    assert out.shape == (256, 1024), "result is (M, N) = lhsT.T @ rhs"
    ref = bf16_ref(lhsT).astype(np.float64).T @ bf16_ref(rhs).astype(np.float64)
    assert np.abs(out - ref).max() <= 1e-4 * np.abs(ref).max(), "PSUM accumulates in fp32: error must stay at fp32 level"
    assert calls == (256 // 128) * (1024 // 512) * (384 // 128)


def test_nki_tiled_matmul_bf16_out_is_one_rounding():
    rng = np.random.default_rng(12)
    lhsT, rhs = rng.standard_normal((256, 128)), rng.standard_normal((256, 512))
    out, _ = ex.nki_tiled_matmul(lhsT, rhs)
    full, _ = ex.nki_tiled_matmul(lhsT, rhs, out_dtype="fp32")
    assert np.all((out.view(np.uint32) & 0xFFFF) == 0), "bf16 output values must be bf16-representable"
    np.testing.assert_array_equal(out, bf16_ref(full), "cast once, at the copy-out from PSUM")


def test_nki_tiled_matmul_respects_hardware_limits():
    a, b = np.ones((256, 256)), np.ones((256, 1024))            # every dim divisible by the bad tile
    for kwargs in ({"tile_n": 1024}, {"tile_k": 256}, {"tile_m": 256}):
        with pytest.raises(ValueError):                          # limits: 512 moving, 128 partitions, 128 stationary
            ex.nki_tiled_matmul(a, b, **kwargs)
    with pytest.raises(ValueError):
        ex.nki_tiled_matmul(np.ones((200, 128)), np.ones((200, 512)))      # K not a multiple of 128
    with pytest.raises(ValueError):
        ex.nki_tiled_matmul(np.ones((256, 128)), np.ones((128, 512)))      # K mismatch
    with pytest.raises(ValueError):
        ex.nki_tiled_matmul(np.ones((128, 200)), np.ones((128, 512)))      # M not a multiple of 128
    with pytest.raises(ValueError):
        ex.nki_tiled_matmul(np.ones((128, 128)), np.ones((128, 700)))      # N not a multiple of 512
    out, calls = ex.nki_tiled_matmul(np.ones((256, 128)), np.ones((256, 512)), tile_k=64, tile_n=256)
    assert calls == 1 * 2 * 4 and np.all(out == 256.0)


# ---------------------------------------------------------------------------
# Exercise 10: Tensor Engine cycle model
# ---------------------------------------------------------------------------
def test_te_single_tile():
    cycles, util = ex.tensor_engine_cycles(128, 128, 512)
    assert cycles == 32 + 512, "one fast LS (128 / 4) and one MM of 512 columns"
    assert util == pytest.approx(128 * 128 * 512 / (16384 * 544))
    assert ex.tensor_engine_cycles(128, 128, 512, dtype="fp32")[0] == 4 * 544, "fp32 matmuls cost 4x"


def test_te_small_moving_dim_hits_the_64_cycle_floor():
    cycles, util = ex.tensor_engine_cycles(128, 128, 32)
    assert cycles == 32 + 64, "an MM never costs less than 64 cycles"
    assert util == pytest.approx(1 / 3)


def test_te_gemv_wants_the_weights_stationary():
    lhs, _ = ex.tensor_engine_cycles(1, 4096, 4096, stationary="lhs")
    rhs, _ = ex.tensor_engine_cycles(1, 4096, 4096, stationary="rhs")
    rhs_serial, _ = ex.tensor_engine_cycles(1, 4096, 4096, stationary="rhs", background_ls=False)
    assert lhs == 1 + 32 * 8 * 512, "vector stationary: 32 K tiles x 8 moving tiles of 512 columns"
    assert rhs == 32 + 1024 * 64, "weights stationary: 1024 LS of 32 cycles hidden behind 64-cycle MMs"
    assert rhs_serial == 1024 * (32 + 64)
    assert rhs < lhs / 1.9


def test_te_partial_tiles():
    bg, _ = ex.tensor_engine_cycles(300, 300, 300)
    serial, _ = ex.tensor_engine_cycles(300, 300, 300, background_ls=False)
    assert bg == 32 + 9 * 300, "3 x 3 stationary tiles (128, 128, 44), each meeting one 300-wide moving tile"
    assert serial == (6 * 32 + 3 * 11) + 9 * 300
    assert isinstance(bg, int)


# ---------------------------------------------------------------------------
# Debug drill D1: the systolic shift
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("M,K,N", [(6, 4, 5), (3, 2, 7), (2, 3, 3)])
def test_shift_debug_matches_matmul(M, K, N):
    rng = np.random.default_rng(M + K + N)
    X, W = rng.standard_normal((M, K)), rng.standard_normal((K, N))
    Y, cycles = dbg_shift.systolic_matmul(X, W)
    np.testing.assert_allclose(Y, X @ W, atol=1e-12, err_msg="every output column must match, not just the first two")
    assert cycles == M + K + N - 2


# ---------------------------------------------------------------------------
# Debug drill D2: bf16 accumulation across K blocks
# ---------------------------------------------------------------------------
def test_accum_debug_large_k_is_one_rounding():
    g = torch.Generator().manual_seed(0)
    a = torch.rand(8192, 128, generator=g).to(torch.bfloat16)
    b = torch.rand(8192, 512, generator=g).to(torch.bfloat16)
    out = dbg_accum.blocked_matmul(a, b)
    assert out.dtype == torch.bfloat16
    ref = a.double().T @ b.double()
    rel = ((out.double() - ref).abs() / ref.abs()).max().item()
    assert rel <= 2**-8 * 1.001, f"only the final cast to bf16 may round (<= 2**-8 = 0.39%), got {rel:.3%}"


def test_accum_debug_four_blocks_is_one_rounding():
    g = torch.Generator().manual_seed(1)
    a = torch.rand(1024, 128, generator=g).to(torch.bfloat16)
    b = torch.rand(1024, 512, generator=g).to(torch.bfloat16)
    out = dbg_accum.blocked_matmul(a, b, block_k=256).double()
    ref = a.double().T @ b.double()
    assert ((out - ref).abs() / ref.abs()).max().item() <= 2**-8 * 1.001


# ---------------------------------------------------------------------------
# Build Part B on the NKI CPU simulator (Linux x86_64 with nki and neuronx-cc)
# ---------------------------------------------------------------------------
@pytest.mark.neuron
def test_nki_dense_relu_matches_reference():
    pytest.importorskip("nki")
    r = bld.run_nki_dense_relu(K=256, M=512, N=256, seed=0)
    assert r["allclose"], f"kernel differs from relu(w.T @ xT + b): max |err| {r['max_abs_err']:.3e}"
    assert 0.2 < r["frac_zero"] < 0.8, "test inputs should exercise both sides of the ReLU"


@pytest.mark.neuron
def test_nki_dense_relu_bias_is_per_output_feature():
    nki = pytest.importorskip("nki")
    K, M, N = 128, 512, 256
    xT = np.zeros((K, M), dtype=np.float32)
    w = np.zeros((K, N), dtype=np.float32)
    b = np.linspace(-1, 1, N, dtype=np.float32).reshape(N, 1)
    out = np.asarray(nki.simulate(bld.make_dense_relu_kernel())(xT, w, b))
    assert out.shape == (N, M), "the kernel returns yT: features on the partition axis"
    np.testing.assert_allclose(out, np.maximum(b, 0) * np.ones((1, M)), atol=1e-6,
                               err_msg="with zero inputs every row of yT must equal relu(bias) for that feature")


@pytest.mark.neuron
def test_nki_dense_relu_rejects_untileable_shapes():
    nki = pytest.importorskip("nki")
    kern = bld.make_dense_relu_kernel()
    with pytest.raises(Exception):
        nki.simulate(kern)(np.ones((200, 512), np.float32), np.ones((200, 128), np.float32), np.ones((128, 1), np.float32))
