"""Tests for hardware week H1: run `pytest weeks/h1 -q`, or one exercise with `-k <name>`.

References used: closed-form counts you can check by hand, the worked numbers in
drills.md and the Scaling Book (ch. 1), NVIDIA's own wave-quantization example
(A100, 108 SMs), the H100 limits in NVIDIA's Hopper tuning guide, NumPy's matmul,
and brute-force searches. Every test fails against the blank stubs and the buggy
debug files; see `python check.py --verify weeks/h1`.
"""
import math
import signal
from contextlib import contextmanager

import numpy as np
import pytest

from mlgrade import load

ex = load(__file__)
dbg_sync = load(__file__, "debug_bench_sync")
dbg_plan = load(__file__, "debug_decode_planner")

H100_PEAK, H100_BW = 989e12, 3.35e12      # dense bf16 FLOP/s, HBM bytes/s (drills.md)
V5E_PEAK, V5E_BW = 1.97e14, 8.2e11        # TPU v5e (Scaling Book ch. 1)


# ---------------------------------------------------------------------------
# Exercise 1: matmul_cost
# ---------------------------------------------------------------------------
def test_matmul_cost_square_bf16_is_drill_1():
    c = ex.matmul_cost(4096, 4096, 4096)
    assert c["flops"] == 2 * 4096**3, "a matmul does 2*M*K*N FLOPs (multiply AND add)"
    assert c["bytes"] == 3 * 2 * 4096**2, "read A, read B, write C: 3 * N^2 elements of 2 bytes"
    assert math.isclose(c["intensity"], 4096 / 3, rel_tol=1e-12), "drills.md #1: AI = N/3 for bf16"


def test_matmul_cost_counts_each_operand_with_its_own_dtype():
    c = ex.matmul_cost(16, 4096, 8192, a_bytes=2, b_bytes=1, out_bytes=4)
    assert c["bytes"] == 2 * 16 * 4096 + 1 * 4096 * 8192 + 4 * 16 * 8192, (
        "A uses a_bytes, B uses b_bytes, C uses out_bytes"
    )


def test_matmul_cost_decode_shape_intensity_is_about_the_batch():
    for b in (1, 4, 16, 64):
        ai = ex.matmul_cost(b, 8192, 8192)["intensity"]
        assert b * 0.95 < ai <= b, f"batch {b}: bf16 intensity ~ B when B << D (got {ai:.2f})"
    ai8 = ex.matmul_cost(16, 8192, 8192, b_bytes=1)["intensity"]
    assert 1.9 * 16 < ai8 <= 2 * 16, "int8 weights halve the dominant traffic: intensity ~ 2B"


def test_matmul_cost_is_not_symmetric_in_the_inner_dimension():
    a = ex.matmul_cost(1, 1, 1000)
    assert a["flops"] == 2000 and a["bytes"] == 2 * (1 + 1000 + 1000)


# ---------------------------------------------------------------------------
# Exercise 2: roofline_time
# ---------------------------------------------------------------------------
def test_roofline_time_big_matmul_is_compute_bound_on_h100():
    c = ex.matmul_cost(4096, 4096, 4096)
    r = ex.roofline_time(c["flops"], c["bytes"], H100_PEAK, H100_BW)
    assert r["bound"] == "compute"
    assert math.isclose(r["t_compute"], c["flops"] / H100_PEAK, rel_tol=1e-12)
    assert math.isclose(r["t_lower"], r["t_compute"], rel_tol=1e-12), "lower bound is the max of the two"
    assert math.isclose(r["attainable"], H100_PEAK, rel_tol=1e-12), "above the ridge you hit the flat roof"


def test_roofline_time_elementwise_add_is_memory_bound():
    n = 2**26
    r = ex.roofline_time(n, 3 * 2 * n, H100_PEAK, H100_BW)
    assert r["bound"] == "memory"
    assert math.isclose(r["attainable"], r["intensity"] * H100_BW, rel_tol=1e-12), "slanted roof: AI * BW"
    assert math.isclose(r["t_lower"], 3 * 2 * n / H100_BW, rel_tol=1e-12)


def test_roofline_time_ridge_and_bounds():
    r = ex.roofline_time(1e12, 1e10, 1e14, 1e12)
    assert math.isclose(r["ridge"], 100.0), "ridge = peak / bandwidth in FLOP/byte (not bandwidth / peak)"
    assert math.isclose(r["t_upper"], r["t_compute"] + r["t_memory"]), "upper bound: no overlap, so a sum"
    assert r["t_lower"] <= r["t_upper"] <= 2 * r["t_lower"] * (1 + 1e-12), "the sum is at most twice the max"


def test_roofline_time_opteron_x4_ridge_from_the_paper():
    r = ex.roofline_time(1e9, 1e9, 74e9, 16.6e9)          # Table 1: 74 GFlop/s peak, 16.6 GB/s Stream
    assert math.isclose(r["ridge"], 74 / 16.6), "Williams et al. 2009 §3: the X4's ridge point is about 4.4"
    spmv = ex.roofline_time(0.25 * 1e9, 1e9, 74e9, 16.6e9)  # SpMV at operational intensity 0.25
    assert spmv["bound"] == "memory" and math.isclose(spmv["attainable"], 0.25 * 16.6e9)


def test_roofline_time_exactly_at_the_ridge_both_roofs_agree():
    r = ex.roofline_time(2e12, 2e10, 1e14, 1e12)       # intensity 100 = ridge
    assert math.isclose(r["t_compute"], r["t_memory"])
    assert math.isclose(r["attainable"], 1e14)
    assert r["bound"] == "compute", "at the ridge, report compute (t_compute >= t_memory)"


# ---------------------------------------------------------------------------
# Exercise 3: bytes_in_flight, warps_to_saturate
# ---------------------------------------------------------------------------
def test_bytes_in_flight_is_bandwidth_times_latency():
    assert math.isclose(ex.bytes_in_flight(3.35e12, 600e-9), 2.01e6, rel_tol=1e-12)
    assert math.isclose(ex.bytes_in_flight(100e9, 100e-9), 1e4, rel_tol=1e-12)


def test_warps_to_saturate_h100_one_load_per_thread():
    # Assume a 600 ns loaded latency: 2.01 MB in flight over 132 SMs = 15.2 KB per SM;
    # one 16-byte load per thread = 512 B per warp.
    w = ex.warps_to_saturate(3.35e12, 600e-9, 132, 32 * 16)
    assert isinstance(w, (int, np.integer)) and w == 30, f"ceil(15,227 / 512) = 30, got {w}"


def test_warps_to_saturate_ilp_divides_the_warps_needed():
    one = ex.warps_to_saturate(3.35e12, 600e-9, 132, 512)
    four = ex.warps_to_saturate(3.35e12, 600e-9, 132, 4 * 512)
    assert four == 8 and four < one, "four independent loads per thread need a quarter of the warps"


def test_warps_to_saturate_rounds_up_but_not_through_float_noise():
    # 840 cycles at 1.5 GHz is 560 ns; 1.6 TB/s x 560 ns = 896,000 bytes = exactly 1,750 warps of 512 bytes,
    # but the floating-point quotient is 1750.0000000000002, which a bare math.ceil rounds up to 1751.
    w = ex.warps_to_saturate(1.6e12, 840 / 1.5e9, 1, 512)
    assert w == 1750, f"an exact multiple must not round up through float noise (got {w})"
    assert ex.warps_to_saturate(1e12, 1e-6, 1, 0.99e5) == 11, "a fraction of a warp still needs a whole warp"


# ---------------------------------------------------------------------------
# Exercise 4: critical_batch
# ---------------------------------------------------------------------------
@contextmanager
def _time_limit(seconds, what):
    """Fail (instead of hanging) if a search loop never terminates. Unix only; a no-op elsewhere."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def _alarm(signum, frame):
        raise AssertionError(f"{what} ran for {seconds} s: does your search stop when no batch is ever compute-bound?")

    old = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _critical_batch(*args, **kwargs):
    with _time_limit(5, "critical_batch"):
        return ex.critical_batch(*args, **kwargs)


def _is_compute_bound(b, peak, bw, d_in, d_out, w, a):
    return 2 * b * d_in * d_out / peak >= (w * d_in * d_out + a * b * (d_in + d_out)) / bw


@pytest.mark.parametrize("peak,bw,limit", [(V5E_PEAK, V5E_BW, 241), (H100_PEAK, H100_BW, 296)])
def test_critical_batch_large_layers_match_the_scaling_book(peak, bw, limit):
    b = _critical_batch(peak, bw, 2**20, 2**20)
    assert b == limit, f"for huge D, F the threshold is ceil(peak / bw) = {limit} tokens (got {b})"


def test_critical_batch_is_exact_for_finite_layers():
    for d_in, d_out in [(8192, 8192), (4096, 14336), (4096, 4096), (2048, 512)]:
        b = _critical_batch(H100_PEAK, H100_BW, d_in, d_out)
        assert _is_compute_bound(b, H100_PEAK, H100_BW, d_in, d_out, 2, 2), f"B = {b} must be compute-bound"
        assert b == 1 or not _is_compute_bound(b - 1, H100_PEAK, H100_BW, d_in, d_out, 2, 2), (
            f"B = {b} must be the SMALLEST compute-bound batch; the approximation peak/bw ignores activations"
        )
    assert _critical_batch(H100_PEAK, H100_BW, 4096, 4096) > 296, "activation traffic raises the threshold"


def test_critical_batch_counts_an_exact_tie_as_compute_bound():
    # Powers of two make the boundary exact: peak / bw = 1024 and D = F = 4096 give
    # t_compute == t_memory at B = 2048 exactly (B* = D r / (D - 2r) with r = 1024).
    b = _critical_batch(2.0**50, 2.0**40, 4096, 4096)
    assert b == 2048, f"at B = 2048 the two times are equal, which counts as compute-bound (>=), got {b}"
    assert isinstance(b, (int, np.integer)), "a batch size is an int (math.inf only when none exists)"


def test_critical_batch_int8_weights_halve_it():
    b = _critical_batch(V5E_PEAK, V5E_BW, 2**20, 2**20, w_bytes=1, a_bytes=2)
    assert b == 121, "Scaling Book: int8 weights with bf16 activations are compute-bound for B > 120"


def test_critical_batch_small_layers_are_never_compute_bound():
    b = _critical_batch(H100_PEAK, H100_BW, 256, 256)
    assert b == math.inf, "a 256x256 layer moves more activation bytes than it can hide behind math"


# ---------------------------------------------------------------------------
# Exercise 5: kv_bytes_per_token, decode_step
# ---------------------------------------------------------------------------
def test_kv_bytes_per_token_llama3_8b_is_drill_3():
    kv = ex.kv_bytes_per_token(32, 8, 128, 2)
    assert kv == 131072, "2 (K and V) x 32 layers x 8 KV heads x 128 x 2 bytes = 128 KiB"
    assert kv * 8192 == 2**30, "an 8K-token sequence holds 1 GiB of KV cache"


def test_decode_step_batch_1_is_drill_2():
    r = ex.decode_step(8e9, 1, 0, 0, H100_PEAK, H100_BW)
    assert r["bound"] == "memory"
    assert math.isclose(r["t_step"], 16e9 / H100_BW, rel_tol=1e-12), "16 GB of bf16 weights per token"
    assert math.isclose(r["tokens_per_s"], 209.375, rel_tol=1e-9)
    r4 = ex.decode_step(8e9, 1, 0, 0, H100_PEAK, H100_BW, weight_bytes=0.5)
    assert math.isclose(r4["tokens_per_s"], 837.5, rel_tol=1e-9), "int4 weights: 4x fewer bytes, 4x the speed"


def test_decode_step_weights_are_shared_by_the_batch():
    r1 = ex.decode_step(8e9, 1, 0, 0, H100_PEAK, H100_BW)
    r64 = ex.decode_step(8e9, 64, 0, 0, H100_PEAK, H100_BW)
    assert math.isclose(r64["t_step"], r1["t_step"], rel_tol=1e-12), "no KV: batch 64 costs the same step time"
    assert math.isclose(r64["tokens_per_s"], 64 * r1["tokens_per_s"], rel_tol=1e-12)
    assert r64["flops"] == 64 * r1["flops"]


def test_decode_step_kv_cache_caps_throughput_at_long_context():
    kv = ex.kv_bytes_per_token(32, 8, 128, 2)
    r = ex.decode_step(8e9, 512, 8192, kv, H100_PEAK, H100_BW)
    assert r["bound"] == "memory"
    assert math.isclose(r["bytes"], 16e9 + 512 * 8192 * kv, rel_tol=1e-12)
    ceiling = H100_BW / (8192 * kv)       # tokens/s when the KV reads dominate
    assert 0.9 * ceiling < r["tokens_per_s"] < ceiling, "at 8K context, more batch buys little"


def test_decode_step_tie_counts_as_compute():
    # 2^33 parameters at batch 1024 on peak / bw = 1024: both times are exactly 2^-6 s.
    r = ex.decode_step(2.0**33, 1024, 0, 0, 2.0**50, 2.0**40)
    assert r["bound"] == "compute", "equal compute and memory times count as compute, as in Exercise 2"
    assert math.isclose(r["t_step"], 2.0**-6, rel_tol=1e-12)


def test_decode_step_becomes_compute_bound_at_large_batch_without_kv():
    small = ex.decode_step(8e9, 200, 0, 0, H100_PEAK, H100_BW)
    big = ex.decode_step(8e9, 400, 0, 0, H100_PEAK, H100_BW)
    assert small["bound"] == "memory" and big["bound"] == "compute", "the crossover is near B = 295"
    assert math.isclose(big["t_step"], big["flops"] / H100_PEAK, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# Exercise 6: wave_quantization
# ---------------------------------------------------------------------------
def test_wave_quantization_nvidia_example_full_wave():
    w = ex.wave_quantization(2304, 1536, 256, 128, num_sms=108)
    assert w["tiles"] == 108 and w["waves"] == 1, "9 x 12 tiles: exactly one wave on an A100"
    assert math.isclose(w["efficiency"], 1.0)


def test_wave_quantization_nvidia_example_tail_wave_halves_throughput():
    w = ex.wave_quantization(2304, 1544, 256, 128, num_sms=108)
    assert w["tiles"] == 117 and w["waves"] == 2, "N = 1544 needs a 13th tile column: a 9-tile tail wave"
    assert math.isclose(w["wave_efficiency"], 117 / 216)
    assert math.isclose(w["tile_efficiency"], 2304 * 1544 / (117 * 256 * 128))
    assert 0.45 < w["efficiency"] < 0.55, "NVIDIA: GFLOPS roughly halve from N = 1536 to 1544"


def test_wave_quantization_h100_small_matmul_leaves_sms_idle():
    w = ex.wave_quantization(1024, 1024, 128, 128, num_sms=132)
    assert w["tiles"] == 64 and w["waves"] == 1
    assert math.isclose(w["wave_efficiency"], 64 / 132), "64 blocks on 132 SMs: half the chip idles"


def test_wave_quantization_blocks_per_sm_widen_the_wave():
    one = ex.wave_quantization(4096, 4096, 128, 128, num_sms=132)
    two = ex.wave_quantization(4096, 4096, 128, 128, num_sms=132, blocks_per_sm=2)
    assert one["waves"] == 8 and two["waves"] == 4
    assert math.isclose(one["wave_efficiency"], 1024 / 1056) and math.isclose(two["wave_efficiency"], 1024 / 1056)


# ---------------------------------------------------------------------------
# Exercise 7: occupancy
# ---------------------------------------------------------------------------
def test_occupancy_registers_limit_is_drill_12():
    o = ex.occupancy(128, 128, 0)
    assert o["active_warps"] == 16 and math.isclose(o["occupancy"], 0.25), "65,536 / (128 x 32) = 16 warps"
    assert o["limiter"] == "registers" and o["blocks_per_sm"] == 4


def test_occupancy_full_when_nothing_binds():
    o = ex.occupancy(256, 32, 0)
    assert o["blocks_per_sm"] == 8 and math.isclose(o["occupancy"], 1.0) and o["limiter"] == "warps"


def test_occupancy_register_allocation_granularity():
    o = ex.occupancy(256, 33, 0)
    assert o["blocks_per_sm"] == 6 and math.isclose(o["occupancy"], 0.75), (
        "33 regs x 32 threads = 1,056 rounds up to 1,280 per warp: 12 warps per 16K-register quarter, "
        "48 warps per SM, so 6 blocks of 8 warps"
    )


V100_SM = dict(max_warps=64, max_blocks=32, smem_per_sm=96 * 1024, max_smem_per_block=96 * 1024,
               smem_reserved_per_block=0)


def test_occupancy_matches_nvidia_best_practices_example():
    # CUDA C++ Best Practices Guide, section 11.1.1: compute capability 7.0, 37 registers per thread.
    small = ex.occupancy(128, 37, 0, limits=V100_SM)
    assert small["blocks_per_sm"] == 12 and math.isclose(small["occupancy"], 0.75)
    big = ex.occupancy(320, 37, 0, limits=V100_SM)
    assert big["blocks_per_sm"] == 4 and math.isclose(big["occupancy"], 40 / 64) and big["limiter"] == "registers", (
        f"NVIDIA: only four 320-thread blocks fit (63%), got {big['blocks_per_sm']}: registers come from "
        "each sub-partition's quarter of the file, so 4 x floor(16,384 / 1,280) = 48 warps, not 51"
    )


def test_occupancy_shared_memory_with_the_1kb_reservation():
    assert ex.occupancy(256, 32, 48 * 1024)["blocks_per_sm"] == 4
    o = ex.occupancy(256, 32, 57 * 1024)
    assert o["blocks_per_sm"] == 3 and o["limiter"] == "shared_memory", (
        "57 KB + 1 KB reserved = 58 KB per block: floor(228 / 58) = 3, not 4"
    )
    o = ex.occupancy(256, 32, 28 * 1024)
    assert o["blocks_per_sm"] == 7 and o["limiter"] == "shared_memory", (
        "the 1 KB is reserved per BLOCK: floor(228 / 29) = 7; reserving it once per SM gives floor(227 / 28) = 8"
    )


def test_occupancy_block_limit_and_partial_warps():
    o = ex.occupancy(32, 16, 0)
    assert o["blocks_per_sm"] == 32 and o["limiter"] == "blocks" and math.isclose(o["occupancy"], 0.5)
    o2 = ex.occupancy(100, 32, 0)
    assert o2["active_warps"] == o2["blocks_per_sm"] * 4, "100 threads occupy 4 warps (rounded up)"


def test_occupancy_rejects_impossible_launches():
    for args in [(2048, 32, 0), (256, 256, 0), (256, 32, 228 * 1024)]:
        with pytest.raises(ValueError):
            ex.occupancy(*args)


def test_occupancy_other_gpu_limits():
    a10 = dict(max_warps=48, max_blocks=16, smem_per_sm=100 * 1024, max_smem_per_block=99 * 1024)
    o = ex.occupancy(256, 32, 0, limits=a10)
    assert o["blocks_per_sm"] == 6 and math.isclose(o["occupancy"], 1.0), "compute capability 8.6: 48 warps per SM"


# ---------------------------------------------------------------------------
# Exercise 8: fused_traffic
# ---------------------------------------------------------------------------
def test_fused_traffic_cos_cos_is_horace_he():
    n = 4 * 2**20
    r = ex.fused_traffic([("y", ["x"]), ("z", ["y"])], {"x": n, "y": n, "z": n}, ["z"])
    assert r["unfused"] == 4 * n, "two kernels: read x, write y, read y, write z"
    assert r["fused"] == 2 * n and math.isclose(r["speedup_bound"], 2.0)


def test_fused_traffic_tensor_read_twice():
    n = 1000.0
    ops = [("x2", ["x", "x"]), ("y", ["x2", "x"])]            # x*x, then (x*x)*x
    r = ex.fused_traffic(ops, {"x": n, "x2": n, "y": n}, ["y"])
    assert r["unfused"] == 5 * n, (
        "kernel 1 (x * x) reads x once and writes x2; kernel 2 reads x2 and x again and writes y: "
        "a tensor is read once per KERNEL that uses it, however many operands point at it"
    )
    assert r["fused"] == 2 * n, "a fused kernel reads each graph input once"


def test_fused_traffic_bias_gelu_residual():
    n, b = 8 * 1024 * 4096 * 2.0, 4096 * 2.0                   # activations and a bias vector, bf16
    ops = [("h", ["x", "bias"]), ("g", ["h"]), ("y", ["g", "res"])]
    sizes = {"x": n, "bias": b, "h": n, "g": n, "res": n, "y": n}
    r = ex.fused_traffic(ops, sizes, ["y"])
    assert r["unfused"] == (n + b + n) + (n + n) + (n + n + n)
    assert r["fused"] == n + b + n + n, "read x, bias and res once; write y once"


def test_fused_traffic_writes_every_requested_output():
    n = 10.0
    ops = [("h", ["x"]), ("y", ["h"])]
    r = ex.fused_traffic(ops, {"x": n, "h": n, "y": n}, ["y", "h"])
    assert r["fused"] == 3 * n, "keeping h for the backward pass costs one extra write"


def test_fused_traffic_rejects_out_of_order_graphs():
    with pytest.raises(ValueError):
        ex.fused_traffic([("y", ["h"]), ("h", ["x"])], {"x": 1, "h": 1, "y": 1}, ["y"])


def test_fused_traffic_rejects_an_output_outside_the_graph():
    with pytest.raises(ValueError):
        ex.fused_traffic([("h", ["x"]), ("y", ["h"])], {"x": 1, "h": 1, "y": 1, "z": 1}, ["z"])


# ---------------------------------------------------------------------------
# Exercise 9: tiled_matmul
# ---------------------------------------------------------------------------
def _traffic(M, K, N, tm, tn, item):
    return item * (M * K * math.ceil(N / tn) + K * N * math.ceil(M / tm) + M * N)


def test_tiled_matmul_matches_numpy():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(70, 50)), rng.normal(size=(50, 90))
    C, _ = ex.tiled_matmul(A, B, 16, 32, 8)
    assert C.shape == (70, 90) and C.dtype == A.dtype
    assert np.allclose(C, A @ B, atol=1e-10), "ragged edge tiles must be handled"


def test_tiled_matmul_counts_the_traffic_formula():
    rng = np.random.default_rng(1)
    for (M, K, N), (tm, tn, tk) in [((64, 64, 64), (16, 16, 16)), ((70, 50, 90), (16, 32, 8)), ((33, 7, 5), (4, 4, 3))]:
        A = rng.normal(size=(M, K)).astype(np.float32)
        B = rng.normal(size=(K, N)).astype(np.float32)
        C, nbytes = ex.tiled_matmul(A, B, tm, tn, tk)
        assert C.dtype == np.float32, "float32 in, float32 out: don't let the accumulator default to float64"
        assert nbytes == _traffic(M, K, N, tm, tn, 4), (
            f"A is re-read once per tile column and B once per tile row; C is written once ({M}x{K}x{N})"
        )


def test_tiled_matmul_intensity_grows_with_the_tile():
    rng = np.random.default_rng(2)
    A, B = rng.normal(size=(128, 128)), rng.normal(size=(128, 128))
    ai = []
    for t in (8, 16, 32, 64):
        _, nbytes = ex.tiled_matmul(A, B, t, t, t)
        ai.append(2 * 128**3 / nbytes)
    assert all(b > 1.7 * a for a, b in zip(ai, ai[1:])), f"doubling the tile ~doubles intensity: {ai}"
    assert abs(ai[1] - 16 / 8 / (1 + 16 / (2 * 128))) < 1e-12, "AI = T / item / (1 + T / 2N) for square tiles"


def test_tiled_matmul_tile_k_does_not_change_traffic():
    rng = np.random.default_rng(3)
    A, B = rng.normal(size=(64, 64)), rng.normal(size=(64, 64))
    assert ex.tiled_matmul(A, B, 16, 16, 4)[1] == ex.tiled_matmul(A, B, 16, 16, 64)[1]


def test_tiled_matmul_checks_fast_memory():
    A = np.ones((64, 64), dtype=np.float32)
    ex.tiled_matmul(A, A, 32, 32, 32, fast_mem_bytes=3 * 32 * 32 * 4)       # exactly fits
    with pytest.raises(ValueError):
        ex.tiled_matmul(A, A, 32, 32, 32, fast_mem_bytes=3 * 32 * 32 * 4 - 1)
    with pytest.raises(ValueError):
        ex.tiled_matmul(np.ones((8, 4)), np.ones((8, 8)), 4, 4, 4)            # K = 4 vs 8: would silently drop B's rows


# ---------------------------------------------------------------------------
# Exercise 10: roofline_predict, fit_roofline
# ---------------------------------------------------------------------------
def _synthetic(peak, bw, t0, noise=0.0, seed=0, max_mm=2048, max_add=2**26):
    rng = np.random.default_rng(seed)
    mm = [n for n in (64, 128, 256, 512, 1024, 2048) if n <= max_mm]
    adds = [2**k for k in range(10, 27, 2) if 2**k <= max_add]
    F = np.array([2.0 * n**3 for n in mm] + [float(n) for n in adds])
    B = np.array([3.0 * 4 * n * n for n in mm] + [3.0 * 4 * n for n in adds])
    T = (t0 + np.maximum(F / peak, B / bw)) * np.exp(noise * rng.normal(size=F.size))
    return F, B, T


def test_roofline_predict_vectorized():
    p = ex.roofline_predict([1e12, 1e6], [1e6, 1e12], 1e12, 1e11, 1e-5)
    assert isinstance(p, np.ndarray) and p.shape == (2,)
    assert np.allclose(p, [1.0 + 1e-5, 10.0 + 1e-5], rtol=1e-12, atol=0)


def test_roofline_predict_takes_the_max_not_the_sum():
    p = ex.roofline_predict(np.array([2e12, 1e12]), np.array([1e11, 1e11]), 2e12, 1e11)
    assert np.allclose(p, [1.0, 1.0], rtol=1e-12), "perfect overlap: time = max(compute, memory), not their sum"
    p0 = ex.roofline_predict(1e12, 5e10, 1e12, 1e11, overhead=3e-3)
    assert np.ndim(p0) == 0 and math.isclose(float(p0), 1.003, rel_tol=1e-12), "a scalar in, a 0-d array out"


def test_fit_roofline_recovers_noiseless_parameters():
    F, B, T = _synthetic(10e12, 200e9, 20e-6)
    r = ex.fit_roofline(F, B, T)
    assert math.isclose(r["peak"], 10e12, rel_tol=1e-3)
    assert math.isclose(r["bandwidth"], 200e9, rel_tol=1e-3)
    assert math.isclose(r["overhead"], 20e-6, rel_tol=1e-2)


def test_fit_roofline_beats_the_envelope_when_overhead_is_large():
    F, B, T = _synthetic(1e12, 100e9, 300e-6, max_mm=512, max_add=2**22)
    r = ex.fit_roofline(F, B, T)
    assert math.isclose(r["peak"], 1e12, rel_tol=0.01), (
        f"peak {r['peak']:.3g}: max(F/T) = {np.max(F / T):.3g} ignores the 300 us overhead; fit all three"
    )
    assert math.isclose(r["bandwidth"], 100e9, rel_tol=0.01)
    assert math.isclose(r["overhead"], 300e-6, rel_tol=0.02)


def test_fit_roofline_is_robust_to_noise():
    for seed in range(3):
        F, B, T = _synthetic(65e12, 320e9, 8e-6, noise=0.02, seed=seed)
        r = ex.fit_roofline(list(F), list(B), list(T))
        assert abs(r["peak"] / 65e12 - 1) < 0.05 and abs(r["bandwidth"] / 320e9 - 1) < 0.05
        assert all(isinstance(r[k], float) for k in ("peak", "bandwidth", "overhead"))


def test_fit_roofline_predictions_track_the_data():
    F, B, T = _synthetic(2e12, 50e9, 50e-6, noise=0.03, seed=7)
    r = ex.fit_roofline(F, B, T)
    pred = ex.roofline_predict(F, B, r["peak"], r["bandwidth"], r["overhead"])
    assert np.median(np.abs(np.log2(T / pred))) < 0.05, "a good fit predicts every regime within a few percent"


# ---------------------------------------------------------------------------
# Debug drill D1: debug_bench_sync (a fake asynchronous device)
# ---------------------------------------------------------------------------
class FakeGPU:
    """Kernels queue up and run one after another; launching one costs the host 5 us."""

    def __init__(self, launch_cost=5e-6):
        self.now = 0.0
        self.busy_until = 0.0
        self.launch_cost = launch_cost

    def clock(self):
        return self.now

    def kernel(self, seconds):
        def fn():
            self.now += self.launch_cost
            self.busy_until = max(self.busy_until, self.now) + seconds
        return fn

    def sync(self):
        self.now = max(self.now, self.busy_until)


def test_debug_bench_sync_measures_kernel_time_not_launch_time():
    gpu = FakeGPU()
    t = dbg_sync.benchmark(gpu.kernel(1e-3), gpu.sync, warmup=2, reps=20, clock=gpu.clock)
    assert abs(t - 1e-3) / 1e-3 < 0.01, (
        f"measured {t * 1e6:.1f} us for a 1,000 us kernel: the clock stopped while kernels were still queued"
    )


def test_debug_bench_sync_scales_with_work():
    gpu = FakeGPU()
    small = dbg_sync.benchmark(gpu.kernel(1e-4), gpu.sync, reps=10, clock=gpu.clock)
    big = dbg_sync.benchmark(gpu.kernel(8e-3), gpu.sync, reps=10, clock=gpu.clock)
    assert 70 < big / small < 90, f"80x the work must take ~80x the time, got {big / small:.1f}x"


def test_debug_bench_sync_never_beats_the_peak():
    gpu = FakeGPU()
    flops, peak = 2 * 4096**3, 989e12
    t = dbg_sync.benchmark(gpu.kernel(flops / peak), gpu.sync, reps=50, clock=gpu.clock)
    assert dbg_sync.achieved_tflops(flops, t) <= peak / 1e12 * 1.001, "a benchmark above peak is a timing bug"


# ---------------------------------------------------------------------------
# Debug drill D2: debug_decode_planner
# ---------------------------------------------------------------------------
def test_debug_planner_batching_amortizes_the_weights():
    m, chip = dbg_plan.LLAMA3_8B, dbg_plan.H100
    t1, t64 = dbg_plan.step_time(m, chip, 1, 2048), dbg_plan.step_time(m, chip, 64, 2048)
    assert t64 < 3 * t1, f"batch 64 step {t64 * 1e3:.1f} ms vs batch 1 {t1 * 1e3:.1f} ms: weights are read once per step"
    assert 64 / t64 > 20 / t1, "aggregate tokens/s must grow with the batch"


def test_debug_planner_step_time_matches_the_roofline():
    m, chip = dbg_plan.LLAMA3_8B, dbg_plan.H100
    expected = (m.n_params * 2 + 64 * 2048 * 131072) / chip.bandwidth
    assert math.isclose(dbg_plan.step_time(m, chip, 64, 2048), expected, rel_tol=1e-9)


def test_debug_planner_latency_slo_binds_below_the_memory_cap():
    p = dbg_plan.plan(dbg_plan.LLAMA3_8B, dbg_plan.H100, 2048, 0.020, 100_000)
    assert p["batch"] == 189, (
        f"batch {p['batch']}: at a 20 ms SLO the step (16.06 GB of weights + B x 268 MB of KV) / 3.35 TB/s "
        "allows B = 189, below the memory cap of 238"
    )


def test_debug_planner_plan_is_memory_capacity_limited():
    p = dbg_plan.plan(dbg_plan.LLAMA3_8B, dbg_plan.H100, 2048, 0.050, 100_000)
    assert p["batch"] == dbg_plan.max_batch_by_memory(dbg_plan.LLAMA3_8B, dbg_plan.H100, 2048) == 238
    assert p["chips"] <= 12, f"{p['chips']} chips: a correct roofline needs about 11 H100s for 100k tokens/s"
