"""Tests for Week H5: run `pytest weeks/h5 -q`, or one exercise with `-k <name>`.

References: the numbers in Boehm's SGEMM worklog, the PTX ISA fragment tables, the
CuTe layout docs, ThunderKittens Appendix C, torch's bfloat16 and float8_e4m3fn
casts, the OCP MX v1.0 rules, NumPy matmul, and small cases you can check by hand.
Every test fails against the blank stubs and the buggy debug files; see
`python check.py --verify weeks/h5`.
"""
import math

import numpy as np
import pytest
import torch

from mlgrade import load

ex = load(__file__)
dbg_ktail = load(__file__, "debug_ktail")
dbg_raster = load(__file__, "debug_raster")


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


# ---------------------------------------------------------------- Exercise 1
@pytest.mark.parametrize("cfg, gmem, smem, threads", [
    (dict(BM=32, BN=32, BK=32), 1 / 16, 2.0, 1024),          # Boehm kernel 3
    (dict(BM=64, BN=64, BK=8, TM=8), 1 / 32, 9 / 8, 512),     # kernel 4
    (dict(BM=128, BN=128, BK=8, TM=8, TN=8), 1 / 64, 1 / 4, 256),  # kernel 5
])
def test_blocktile_traffic_matches_boehm(cfg, gmem, smem, threads):
    K = 4096
    r = ex.blocktile_traffic(4096, 4096, K, **cfg)
    assert r["gmem_per_result"] == pytest.approx(gmem * K), "GMEM loads per result are K * (1/BM + 1/BN)"
    assert r["smem_per_result"] == pytest.approx(smem * K), "SMEM loads per result are K * (1/TM + 1/TN)"
    assert r["threads"] == threads, "threads = (BM / TM) * (BN / TN)"


def test_blocktile_traffic_bytes_and_intensity():
    r = ex.blocktile_traffic(4096, 4096, 4096, 128, 256, 64, TM=8, TN=16, bytes_per_elem=2)
    assert r["smem_bytes"] == (128 * 64 + 64 * 256) * 2, "one A slab plus one B slab, in bytes"
    assert r["accumulators"] == 128
    assert r["gmem_read_bytes"] == pytest.approx(4096 ** 3 * (1 / 128 + 1 / 256) * 2)
    # 2*BM*BN / ((BM + BN) * bytes): 85.3 FLOP/B for a 128 x 256 bf16 tile (notes §1)
    assert r["intensity"] == pytest.approx(2 * 128 * 256 / (384 * 2)), "count 2*M*N*K FLOPs per byte read"


def test_blocktile_traffic_rejects_bad_tiles():
    with pytest.raises(ValueError):
        ex.blocktile_traffic(100, 128, 128, 64, 64, 8)     # BM does not divide M
    with pytest.raises(ValueError):
        ex.blocktile_traffic(128, 128, 128, 64, 64, 8, TM=3)
    with pytest.raises(ValueError):
        ex.blocktile_traffic(128, 128, 0, 64, 64, 8)


# ---------------------------------------------------------------- Exercise 2
def test_warp_sectors_coalesced_and_strided():
    lanes = np.arange(32)
    r = ex.warp_sectors(lanes * 4)
    assert (r["sectors"], r["lines"]) == (4, 1) and r["efficiency"] == pytest.approx(1.0)
    r = ex.warp_sectors(lanes * 4 * 4096)                      # a column of a row-major fp32 matrix
    assert (r["sectors"], r["lines"]) == (32, 32), "each lane in its own sector"
    assert r["efficiency"] == pytest.approx(4 / 32)
    r = ex.warp_sectors(lanes * 4 + 4)                         # shifted by one float
    assert (r["sectors"], r["lines"]) == (5, 2), "a misaligned warp spills into a fifth sector"


def test_warp_sectors_counts_access_width_and_broadcast():
    lanes = np.arange(32)
    r = ex.warp_sectors(lanes * 16, access_bytes=16)           # float4 loads
    assert (r["sectors"], r["lines"]) == (16, 4) and r["efficiency"] == pytest.approx(1.0)
    r = ex.warp_sectors(lanes * 32, access_bytes=16)           # every other 16 B
    assert r["sectors"] == 32 and r["efficiency"] == pytest.approx(0.5), "count all access_bytes of each lane"
    r = ex.warp_sectors(np.zeros(32, int))                      # broadcast
    assert r["sectors"] == 1 and r["efficiency"] == pytest.approx(4 / 32)
    act = lanes < 8
    r = ex.warp_sectors(lanes * 4, active=act)
    assert r["sectors"] == 1, "inactive lanes issue nothing"
    with pytest.raises(ValueError):
        ex.warp_sectors(lanes * 16 + 4, access_bytes=16)       # misaligned float4


# ---------------------------------------------------------------- Exercise 3
def test_swizzle_known_values():
    off = np.array([0, 16, 128, 144, 256, 384, 1024 + 128, 896 + 112])
    np.testing.assert_array_equal(ex.swizzle(off, 0), off)
    np.testing.assert_array_equal(ex.swizzle(off, 128), [0, 16, 144, 128, 288, 432, 1168, 896],
                                  err_msg="128B: chunk ^= (row % 8), row = offset >> 7")
    np.testing.assert_array_equal(ex.swizzle(off, 64), [0, 16, 144, 128, 288, 432, 1168, 960],
                                  err_msg="64B: chunk ^= (row % 4)")
    np.testing.assert_array_equal(ex.swizzle(off, 32), [0, 16, 144, 128, 256, 400, 1168, 992],
                                  err_msg="32B: chunk ^= (row % 2)")


@pytest.mark.parametrize("mode", [32, 64, 128])
def test_swizzle_is_a_chunk_preserving_involution(mode):
    off = np.arange(4 * 1024)
    s = ex.swizzle(off, mode)
    np.testing.assert_array_equal(np.sort(s), off, err_msg="a swizzle must be a permutation")
    np.testing.assert_array_equal(ex.swizzle(s, mode), off, err_msg="XOR swizzles undo themselves")
    np.testing.assert_array_equal(s % 16, off % 16, err_msg="16-byte vectors must stay intact")
    np.testing.assert_array_equal(s // (mode * 8), off // (mode * 8),
                                  err_msg="the pattern repeats every mode * 8 bytes")
    with pytest.raises(ValueError):
        ex.swizzle(off, 48)


# ---------------------------------------------------------------- Exercise 4
def _ldmatrix_x4_addrs(chunk_pair: int = 0) -> np.ndarray:
    """Byte offsets ldmatrix.x4 reads for a 16 x 16 bf16 block of a 16 x 64 bf16 tile
    stored with 128-byte rows: lane l gives row (l % 8) + 8 * ((l // 8) % 2) and
    16-byte chunk 2 * chunk_pair + l // 16."""
    lane = np.arange(32)
    row = lane % 8 + 8 * ((lane // 8) % 2)
    chunk = 2 * chunk_pair + lane // 16
    return row * 128 + chunk * 16


def test_smem_wavefronts_32bit_cases():
    lanes = np.arange(32)
    assert ex.smem_wavefronts(lanes * 4) == 1, "consecutive words: conflict-free"
    assert ex.smem_wavefronts(lanes * 32 * 4) == 32, "a column of a 32 x 32 fp32 tile: 32-way"
    assert ex.smem_wavefronts(lanes * 33 * 4) == 1, "padding the row to 33 words removes the conflict"
    assert ex.smem_wavefronts(np.zeros(32, int)) == 1, "same word for every lane is a broadcast"
    assert ex.smem_wavefronts((lanes % 2) * 128) == 2, "two distinct words in bank 0: 2-way"


def test_smem_wavefronts_wide_accesses_use_phases():
    lanes = np.arange(32)
    assert ex.smem_wavefronts(lanes * 8, access_bytes=8) == 2, "64-bit: two half-warp phases"
    assert ex.smem_wavefronts(lanes * 16, access_bytes=16) == 4, "128-bit: four quarter-warp phases"
    addrs = _ldmatrix_x4_addrs()
    assert ex.smem_wavefronts(addrs, 16) == 32, (
        "unswizzled ldmatrix on 128-byte rows: 8-way in each of 4 phases (TK Fig. 4)")
    lane = np.arange(32)
    quarters = (lane % 8) * 128 + (lane // 8) * 16              # matrix q = chunk q, rows 0-7
    assert ex.smem_wavefronts(quarters, 16) == 32, (
        "128-bit accesses run in quarter-warp phases: lanes 0-7 and 8-15 never share a phase")


@pytest.mark.parametrize("mode, expected", [(0, 32), (32, 16), (64, 8), (128, 4)])
def test_swizzle_removes_ldmatrix_conflicts(mode, expected):
    for pair in range(4):
        addrs = ex.swizzle(_ldmatrix_x4_addrs(pair), mode) if mode else _ldmatrix_x4_addrs(pair)
        assert ex.smem_wavefronts(addrs, 16) == expected, (
            f"{mode}B swizzle: expected {expected // 4}-way per phase (TK App. C: 8, 4, 2, 1)")


# ---------------------------------------------------------------- Exercise 5
def test_cute_offsets_docs_example():
    off = ex.cute_offsets((3, (2, 3)), (3, (12, 1)))
    np.testing.assert_array_equal(off, [0, 3, 6, 12, 15, 18, 1, 4, 7, 13, 16, 19, 2, 5, 8, 14, 17, 20],
                                  err_msg="1-D coordinates are colexicographic: the first mode is fastest")
    assert off[16] == 17
    np.testing.assert_array_equal(ex.cute_offsets((2, 4), (4, 1)), [0, 4, 1, 5, 2, 6, 3, 7])
    np.testing.assert_array_equal(ex.cute_offsets(8, 2), np.arange(0, 16, 2))
    with pytest.raises(ValueError):
        ex.cute_offsets((2, (2, 2)), (1, 2))


def test_coalesce_rules():
    assert ex.coalesce((2, (1, 6)), (1, (6, 2))) == ((12,), (1,)), "CuTe docs: (2,(1,6)):(1,(6,2)) -> 12:1"
    assert ex.coalesce((4, (3, 6)), (1, (4, 12))) == ((72,), (1,))
    assert ex.coalesce((2, 4), (4, 1)) == ((2, 4), (4, 1)), "row-major modes cannot merge"
    assert ex.coalesce((1, 1), (5, 7)) == ((1,), (0,))
    assert ex.coalesce((8, 1, 4), (1, 99, 8)) == ((32,), (1,)), "size-1 modes are dropped before merging"
    assert ex.coalesce((2, 3), (5, 10)) == ((6,), (5,)), "merge when d1 == s0 * d0, also for d0 != 1"
    assert ex.coalesce((2, 2), (3, 2)) == ((2, 2), (3, 2)), "d1 == s0 alone is not enough to merge"


def test_coalesce_preserves_the_function():
    rng = _rng(1)
    for _ in range(40):
        n = int(rng.integers(1, 5))
        shape = tuple(int(x) for x in rng.integers(1, 4, size=n))
        stride = []
        acc = 1
        for s in shape:                              # mix of mergeable and unmergeable strides
            stride.append(acc if rng.random() < 0.6 else int(rng.integers(0, 40)))
            acc = stride[-1] * s if stride[-1] else s
        s2, d2 = ex.coalesce(shape, tuple(stride))
        np.testing.assert_array_equal(ex.cute_offsets(s2, d2), ex.cute_offsets(shape, tuple(stride)),
                                      err_msg=f"coalesce changed the layout {shape}:{tuple(stride)}")
        assert math.prod(s2) == math.prod(shape)


# ---------------------------------------------------------------- Exercise 6
def _ref_coords():
    lane = np.arange(32)[:, None]
    g, t = lane // 4, lane % 4
    i8, i4 = np.arange(8)[None], np.arange(4)[None]
    a = np.stack(np.broadcast_arrays(np.where((i8 % 4) < 2, g, g + 8), 2 * t + (i8 & 1) + 8 * (i8 >= 4)), -1)
    b = np.stack(np.broadcast_arrays(2 * t + (i4 & 1) + 8 * (i4 >= 2), g + 0 * i4), -1)
    c = np.stack(np.broadcast_arrays(np.where(i4 < 2, g, g + 8), 2 * t + (i4 & 1)), -1)
    return a, b, c


def test_mma_coords_against_ptx_table():
    a, b, c = ex.mma_m16n8k16_coords("a"), ex.mma_m16n8k16_coords("b"), ex.mma_m16n8k16_coords("c")
    assert a.shape == (32, 8, 2) and b.shape == (32, 4, 2) and c.shape == (32, 4, 2)
    np.testing.assert_array_equal(a[0], [[0, 0], [0, 1], [8, 0], [8, 1], [0, 8], [0, 9], [8, 8], [8, 9]])
    np.testing.assert_array_equal(a[5], [[1, 2], [1, 3], [9, 2], [9, 3], [1, 10], [1, 11], [9, 10], [9, 11]])
    np.testing.assert_array_equal(b[5], [[2, 1], [3, 1], [10, 1], [11, 1]], err_msg="B is indexed (k, n)")
    np.testing.assert_array_equal(c[31], [[7, 6], [7, 7], [15, 6], [15, 7]])
    ra, rb, rc = _ref_coords()
    np.testing.assert_array_equal(a, ra)
    np.testing.assert_array_equal(b, rb)
    np.testing.assert_array_equal(c, rc)


def test_mma_coords_cover_each_matrix_once():
    for op, shape in (("a", (16, 16)), ("b", (16, 8)), ("c", (16, 8))):
        co = ex.mma_m16n8k16_coords(op).reshape(-1, 2)
        flat = co[:, 0] * shape[1] + co[:, 1]
        np.testing.assert_array_equal(np.sort(flat), np.arange(shape[0] * shape[1]),
                                      err_msg=f"operand {op}: every element held by exactly one lane")
    with pytest.raises(ValueError):
        ex.mma_m16n8k16_coords("d")


def test_warp_mma_emulation_matches_matmul():
    rng = _rng(2)
    A = rng.standard_normal((16, 16)).astype(np.float32)
    B = rng.standard_normal((16, 8)).astype(np.float32)
    C = rng.standard_normal((16, 8)).astype(np.float32)
    ra, rb, rc = _ref_coords()
    d = ex.warp_mma_m16n8k16(A[ra[..., 0], ra[..., 1]], B[rb[..., 0], rb[..., 1]], C[rc[..., 0], rc[..., 1]])
    Ab = torch.from_numpy(A).bfloat16().double().numpy()
    Bb = torch.from_numpy(B).bfloat16().double().numpy()
    D = (Ab @ Bb + C).astype(np.float32)
    assert d.shape == (32, 4) and d.dtype == np.float32
    np.testing.assert_allclose(d, D[rc[..., 0], rc[..., 1]], rtol=1e-6, atol=1e-6,
                               err_msg="round A and B to bf16, then D = A @ B + C, returned in C's lane layout")


# ---------------------------------------------------------------- Exercise 7
def test_round_to_bf16_matches_torch():
    rng = _rng(3)
    x = np.concatenate([rng.standard_normal(20000) * 10.0 ** rng.integers(-30, 30, 20000),
                        rng.uniform(-1e-38, 1e-38, 2000)]).astype(np.float32)   # include subnormals
    ref = torch.from_numpy(x).to(torch.bfloat16).float().numpy()
    out = ex.round_to_bf16(x)
    assert out.dtype == np.float32 and out.shape == x.shape
    np.testing.assert_array_equal(out, ref, err_msg="round to nearest, ties to even")


def test_round_to_bf16_ties_and_specials():
    x = np.array([1 + 2 ** -8, 1 + 3 * 2 ** -8, -(1 + 2 ** -8), 3.4028235e38, -3.4028235e38,
                  np.inf, -np.inf, 0.0, -0.0], dtype=np.float32)
    out = ex.round_to_bf16(x)
    np.testing.assert_array_equal(out[:3], np.array([1.0, 1 + 2 ** -6, -1.0], np.float32),
                                  err_msg="ties go to the even neighbour, not up")
    assert np.isposinf(out[3]) and np.isneginf(out[4]), "overflow rounds to inf"
    assert np.isposinf(out[5]) and np.isneginf(out[6])
    assert np.signbit(out[8]) and out[8] == 0
    nans = np.array([0x7FFFFFFF, 0xFFFFFFFF, 0x7F800001, 0x7FC00000], dtype=np.uint32).view(np.float32)
    assert np.isnan(ex.round_to_bf16(nans)).all(), "NaN payloads must not round into inf or a number"
    m = ex.round_to_bf16(np.full((3, 4), 1.5, np.float32))
    assert m.shape == (3, 4)


# ---------------------------------------------------------------- Exercise 8
def test_pipeline_schedule_hand_case():
    r = ex.pipeline_schedule(4, load_time=2.0, compute_time=1.0, stages=2)
    np.testing.assert_allclose(r["load_start"], [0, 0, 3, 4])
    np.testing.assert_allclose(r["compute_start"], [2, 3, 5, 6])
    np.testing.assert_allclose(r["compute_end"], [3, 4, 6, 7],
                               err_msg="a slot is free only once the tile that used it has been consumed")


@pytest.mark.parametrize("L, C, S", [(2.0, 1.0, 1), (2.0, 1.0, 2), (2.0, 1.0, 3), (2.0, 1.0, 4),
                                     (5.0, 1.0, 3), (0.5, 1.0, 2), (3.0, 1.0, 4)])
def test_pipeline_period_matches_simulation(L, C, S):
    f = ex.pipeline_schedule(400, L, C, S)["compute_end"]
    sim = (f[-1] - f[-1 - 12 * S]) / (12 * S)
    assert ex.steady_state_period(L, C, S) == pytest.approx(sim, rel=1e-9)
    if S == 1:
        np.testing.assert_allclose(np.diff(f), L + C, err_msg="one stage serializes load and compute")


def test_pipeline_schedule_rejects_bad_args():
    with pytest.raises(ValueError):
        ex.pipeline_schedule(4, 1.0, 1.0, 0)
    with pytest.raises(ValueError):
        ex.pipeline_schedule(4, 1.0, 0.0, 2)


# ---------------------------------------------------------------- Exercise 9
def _ref_mx(x, block=32):
    xb = x.reshape(*x.shape[:-1], -1, block).astype(np.float64)
    amax = np.abs(xb).max(-1)
    e = np.array([math.floor(math.log2(a)) - 8 if a > 0 else -127 for a in amax.ravel()]).reshape(amax.shape)
    e = np.clip(e, -127, 127)
    p = np.clip(xb / 2.0 ** e[..., None], -448, 448)
    p = torch.from_numpy(p.astype(np.float32)).to(torch.float8_e4m3fn).float().numpy()
    return e, p.reshape(x.shape)


def test_mx_quantize_matches_ocp_rule():
    rng = _rng(4)
    x = (rng.standard_normal((6, 128)) * np.exp2(rng.integers(-20, 20, (6, 1)))).astype(np.float32)
    x[0, :32] = 0.0
    x[1, 5] = 1000.0
    s, p = ex.mx_quantize(x)
    rs, rp = _ref_mx(x)
    assert s.shape == (6, 4) and p.shape == x.shape
    np.testing.assert_array_equal(s, rs, err_msg="shared_exp = floor(log2(amax)) - 8, -127 for a zero block")
    np.testing.assert_array_equal(p, rp, err_msg="P = V / 2**shared_exp rounded to E4M3")
    assert np.abs(p).max() <= 448.0
    tiny = np.full((1, 32), 2.0 ** -123, np.float32)    # floor(log2) - 8 = -131: E8M0 clips to -127
    s, p = ex.mx_quantize(tiny)
    assert s[0, 0] == -127 and p[0, 0] == 16.0, "the shared exponent is clipped to the E8M0 range [-127, 127]"


def test_mx_quantize_edges_and_roundtrip():
    x = np.zeros((1, 32), np.float32)
    x[0, 0] = 511.0                      # floor(log2) = 8: scale 2**0, 511 clamps to 448
    x[0, 1] = 1.0
    s, p = ex.mx_quantize(x)
    assert s[0, 0] == 0 and p[0, 0] == 448.0, "values past the E4M3 range clamp to 448"
    rng = _rng(5)
    y = rng.standard_normal((3, 64)).astype(np.float32)
    s, p = ex.mx_quantize(y)
    back = ex.mx_dequantize(s, p)
    assert back.dtype == np.float32
    rel = np.abs(back - y) / np.abs(y).max()
    assert rel.max() < 2 ** -4 * 2, "E4M3 keeps 3 fraction bits: error under one ulp of the block max"
    with pytest.raises(ValueError):
        ex.mx_quantize(np.ones((2, 33), np.float32))


def test_mx_beats_per_tensor_scaling_with_outliers():
    rng = _rng(6)
    A = rng.standard_normal((64, 256)).astype(np.float32)
    A[:, 7] *= 1e5                      # one huge outlier channel (E4M3 alone spans 2**17.8)
    s, p = ex.mx_quantize(A)
    mx_err = np.linalg.norm(ex.mx_dequantize(s, p) - A) / np.linalg.norm(A)
    clean = np.ones(256, bool); clean[:32] = False   # the 7 blocks without the outlier channel
    mx_clean = np.linalg.norm((ex.mx_dequantize(s, p) - A)[:, clean]) / np.linalg.norm(A[:, clean])
    scale = np.abs(A).max() / 448.0       # per-tensor FP8 scaling
    pt = torch.from_numpy(A / scale).to(torch.float8_e4m3fn).float().numpy() * scale
    pt_clean = np.linalg.norm((pt - A)[:, clean]) / np.linalg.norm(A[:, clean])
    assert mx_err < 0.06 and mx_clean < 0.04
    assert pt_clean > 5 * mx_clean, "per-block scales protect the ordinary values from the outlier"


def test_mx_matmul():
    rng = _rng(7)
    A = rng.standard_normal((16, 128)).astype(np.float32)
    B = rng.standard_normal((128, 24)).astype(np.float32)
    C = ex.mx_matmul(A, B)
    assert C.shape == (16, 24) and C.dtype == np.float32
    sa, pa = _ref_mx(A)
    sb, pb = _ref_mx(B.T)
    deq = lambda s, p: (p.reshape(*p.shape[:-1], -1, 32) * 2.0 ** s[..., None]).reshape(p.shape)  # noqa: E731
    ref = deq(sa, pa).astype(np.float64) @ deq(sb, pb).astype(np.float64).T
    np.testing.assert_allclose(C, ref, rtol=1e-5, atol=1e-4,
                               err_msg="blocks run along K for both A's rows and B's columns")
    assert np.linalg.norm(C - A @ B) / np.linalg.norm(A @ B) < 0.06


# ---------------------------------------------------------------- Exercise 10
def _check_partition(part, n_tiles, iters, n_workers):
    assert len(part) == n_workers
    cover = np.zeros((n_tiles, iters), int)
    lengths = []
    prev_end = 0
    for segs in part:
        lengths.append(sum(k1 - k0 for _, k0, k1 in segs))
        for tile, k0, k1 in segs:
            assert 0 <= k0 < k1 <= iters, "a segment stays inside one tile"
            assert tile * iters + k0 == prev_end, "each worker's range is contiguous and follows the last"
            prev_end = tile * iters + k1
            cover[tile, k0:k1] += 1
    assert (cover == 1).all(), "every (tile, k) iteration is done exactly once"
    assert max(lengths) - min(lengths) <= 1, "work is balanced to one iteration"
    assert lengths == sorted(lengths, reverse=True), "the first workers take the remainder"


def test_stream_k_hand_case():
    part = ex.stream_k_partition(3, 4, 2)
    assert part == [[(0, 0, 4), (1, 0, 2)], [(1, 2, 4), (2, 0, 4)]]
    assert ex.fixup_tiles(part) == 1


@pytest.mark.parametrize("n_tiles, iters, n_workers", [(133, 64, 132), (512, 64, 132), (264, 16, 132),
                                                       (5, 7, 3), (2, 3, 10)])
def test_stream_k_partition_properties(n_tiles, iters, n_workers):
    part = ex.stream_k_partition(n_tiles, iters, n_workers)
    _check_partition(part, n_tiles, iters, n_workers)


def test_stream_k_fixups_and_waves():
    assert ex.fixup_tiles(ex.stream_k_partition(264, 16, 132)) == 0, "2 whole tiles each: nothing to fix up"
    assert ex.fixup_tiles(ex.stream_k_partition(133, 64, 132)) == 63, "boundaries 65w for w = 1..63 split a tile"
    assert ex.fixup_tiles(ex.stream_k_partition(2, 3, 10)) == 2, "count tiles, not the pieces they are cut into"
    assert ex.wave_efficiency(133, 132) == pytest.approx(133 / 264), "133 tiles on 132 SMs need two waves"
    assert ex.wave_efficiency(512, 132) == pytest.approx(512 / 528)
    assert ex.wave_efficiency(132, 132) == pytest.approx(1.0)


# ---------------------------------------------------------------- Debug drill D1
@pytest.mark.parametrize("M, N, K", [(130, 70, 1000), (64, 64, 24), (100, 33, 47), (64, 128, 96 + 1)])
def test_debug_ktail_matches_numpy(M, N, K):
    rng = _rng(8)
    A = rng.standard_normal((M, K)).astype(np.float32)
    B = rng.standard_normal((K, N)).astype(np.float32)
    C = dbg_ktail.tiled_matmul(A, B)
    ref = A.astype(np.float64) @ B.astype(np.float64)
    assert np.linalg.norm(C - ref) / np.linalg.norm(ref) < 1e-5, (
        "wrong when K % BK != 0: what is in the shared-memory slab past column kw?")


def test_debug_ktail_independent_of_stale_memory():
    rng = _rng(9)
    A = rng.standard_normal((64, 24)).astype(np.float32)     # K < BK: one partial slab
    B = rng.standard_normal((24, 64)).astype(np.float32)
    c1 = dbg_ktail.tiled_matmul(A, B, seed=1)
    c2 = dbg_ktail.tiled_matmul(A, B, seed=2)
    np.testing.assert_allclose(c1, c2, err_msg="the result must not depend on what shared memory held before")


# ---------------------------------------------------------------- Debug drill D2
@pytest.mark.parametrize("nm, nn, g", [(20, 6, 8), (7, 5, 3), (12, 4, 8), (3, 9, 8), (5, 2, 4)])
def test_debug_raster_order_is_a_permutation(nm, nn, g):
    order = dbg_raster.tile_order(nm, nn, g)
    assert sorted(order) == [(m, n) for m in range(nm) for n in range(nn)], (
        "every tile exactly once: check the height of the last group of rows")


def test_debug_raster_keeps_grouped_order():
    order = dbg_raster.tile_order(8, 8, 4)
    assert order[:6] == [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1)], "walk down GROUP_M rows, then across"
    first = order[:16]
    touched = len({m for m, _ in first}) + len({n for _, n in first})
    assert touched <= 8, "the first GROUP_M**2 programs must share A and B tiles (4 row- + 4 column-blocks)"
    assert dbg_raster.tile_order(10, 3, 4)[24:] == [(8, 0), (9, 0), (8, 1), (9, 1), (8, 2), (9, 2)]


def test_debug_raster_matmul():
    rng = _rng(10)
    A = rng.standard_normal((1280, 16))
    B = rng.standard_normal((16, 200))
    np.testing.assert_allclose(dbg_raster.grouped_matmul(A, B), A @ B, atol=1e-10,
                               err_msg="blocks of zeros: some tiles were never computed")
