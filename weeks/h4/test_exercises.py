"""Tests for Week H4: run `pytest weeks/h4 -q`, or one exercise with `-k <name>`.

References used: hand-computed launch and bank layouts, slow thread-by-thread loops that
spell out each kernel literally (they are the ground truth for the bit-exact tests),
NumPy float64 sums and products, torch.softmax, and the machine code from Jia et al.
(2018), Table 1.1. Exercise 10's tests are marked gpu: they run only where CUDA is
available. Every other test fails against the blank stubs and the buggy debug files;
see `python check.py --verify weeks/h4`.
"""
import math

import numpy as np
import pytest
import torch

from mlgrade import load

ex = load(__file__)
dbg_launch = load(__file__, "debug_launch_2d")
dbg_warp = load(__file__, "debug_warp_sync_reduce")

f32 = np.float32


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _wide_f32(size, seed=0):
    """float32 values spread over ~6 orders of magnitude, so the order of additions shows in the bits."""
    r = _rng(seed)
    return (r.normal(size=size) * 10.0 ** r.uniform(-3, 3, size=size)).astype(f32)


# ---------------------------------------------------------------------------
# Exercise 1: cdiv, thread_map
# ---------------------------------------------------------------------------
def test_cdiv_small_and_huge():
    assert [ex.cdiv(a, 32) for a in (0, 1, 31, 32, 33, 64, 65)] == [0, 1, 1, 1, 2, 2, 3]
    assert ex.cdiv(10**17 + 1, 1) == 10**17 + 1, "math.ceil(a / b) rounds through a float: use integer arithmetic"
    assert ex.cdiv(2**60 + 1, 2**30) == 2**30 + 1
    assert isinstance(ex.cdiv(65, 32), int)


def test_thread_map_grid_and_exact_coverage():
    m = ex.thread_map((100, 300), (16, 16))
    assert tuple(m["grid"]) == (19, 7), "grid.x covers the 300 columns, grid.y the 100 rows"
    assert m["row"].shape == (7, 19, 16, 16), "arrays are indexed [blockIdx.y, blockIdx.x, threadIdx.y, threadIdx.x]"
    covered = np.sort(m["offset"][m["in_bounds"]])
    assert np.array_equal(covered, np.arange(100 * 300)), "every element must be owned by exactly one thread"
    assert int((~m["in_bounds"]).sum()) == 19 * 7 * 256 - 30000
    assert np.all(m["offset"][~m["in_bounds"]] == -1)


def test_thread_map_offset_is_row_major():
    m = ex.thread_map((5, 7), (4, 2))
    ok = m["in_bounds"]
    assert np.array_equal(m["offset"][ok], (m["row"] * 7 + m["col"])[ok]), "row-major storage: offset = row * cols + col"
    assert m["offset"][0, 1, 0, 0] == 4 and m["offset"][1, 0, 1, 3] == 3 * 7 + 3, \
        "blockIdx.x = 1 starts at column 4 of row 0; blockIdx.y = 1, threadIdx = (3, 1) is row 3, column 3"


def test_thread_map_x_walks_along_rows():
    m = ex.thread_map((40, 70), (32, 8))
    by, bx, ty, tx = np.meshgrid(np.arange(5), np.arange(3), np.arange(8), np.arange(32), indexing="ij")
    assert np.array_equal(m["col"], bx * 32 + tx), "col = blockIdx.x * blockDim.x + threadIdx.x"
    assert np.array_equal(m["row"], by * 8 + ty)
    assert np.array_equal(m["lane"], tx) and np.array_equal(m["warp"], ty), \
        "with 32-wide blocks each warp is one row of the block: 32 consecutive columns, a coalesced access"


def test_thread_map_warp_composition_depends_on_block_shape():
    m = ex.thread_map((64, 64), (16, 16))
    ty, tx = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    assert np.array_equal(m["warp"][0, 0], ty // 2), "a 16-wide block packs two rows into each warp"
    assert np.array_equal(m["lane"][0, 0], tx + 16 * (ty % 2)), "tid = threadIdx.x + blockDim.x * threadIdx.y"
    m = ex.thread_map((64, 64), (8, 32))
    ty, tx = np.meshgrid(np.arange(32), np.arange(8), indexing="ij")
    assert np.array_equal(m["warp"][1, 3], ty // 4) and np.array_equal(m["lane"][1, 3], tx + 8 * (ty % 4))


def test_thread_map_block_ids_and_limits():
    m = ex.thread_map((100, 300), (16, 16))
    gx = m["grid"][0]
    assert m["block"][2, 5, 0, 0] == 5 + gx * 2, "block id = blockIdx.x + gridDim.x * blockIdx.y"
    assert len(np.unique(m["block"])) == 19 * 7
    with pytest.raises(ValueError):
        ex.thread_map((10, 10), (64, 32))  # 2048 threads per block
    with pytest.raises(ValueError):
        ex.thread_map((10, 10), (0, 8))


# ---------------------------------------------------------------------------
# Exercise 2: bank_conflicts
# ---------------------------------------------------------------------------
def test_bank_conflicts_strided_access():
    lane = np.arange(32)
    got = [ex.bank_conflicts(lane * s) for s in (1, 2, 4, 8, 16, 32, 3, 33)]
    assert got == [1, 2, 4, 8, 16, 32, 1, 1], "stride s hits gcd(s, 32) distinct words per bank"


def test_bank_conflicts_broadcast_counts_distinct_words():
    assert ex.bank_conflicts(np.full(32, 7)) == 1, "32 lanes reading ONE word is a broadcast, not a conflict"
    assert ex.bank_conflicts(np.tile(np.arange(16), 2)) == 1, "two lanes per word: still one wavefront"
    w = np.arange(32)
    w[1] = 32  # bank 0 now holds two distinct words
    assert ex.bank_conflicts(w) == 2


def test_bank_conflicts_active_mask():
    w = 2 * np.arange(32)
    assert ex.bank_conflicts(w) == 2
    assert ex.bank_conflicts(w, active=np.arange(32) < 16) == 1, "inactive lanes make no access"
    assert ex.bank_conflicts(w, active=np.zeros(32, bool)) == 0


def test_bank_conflicts_tile_columns_padding_and_batches():
    i = np.arange(32)
    col_read = i[None, :] * 32 + np.arange(32)[:, None]  # row c = warp reading column c of a 32x32 tile
    out = ex.bank_conflicts(col_read)
    assert out.shape == (32,) and np.all(out == 32), "reading a column of an unpadded 32x32 tile is 32-way"
    assert np.all(ex.bank_conflicts(i[None, :] * 33 + np.arange(32)[:, None]) == 1), "padding to 33 fixes it"
    batch = np.broadcast_to(i, (2, 3, 32)) * np.array([1, 2, 32])[None, :, None]
    assert ex.bank_conflicts(batch).shape == (2, 3)
    assert ex.bank_conflicts(np.arange(32), n_banks=16) == 2


# ---------------------------------------------------------------------------
# Exercise 3: warp_divergence, reduction_schedule
# ---------------------------------------------------------------------------
def test_warp_divergence_counts():
    tid = np.arange(128)
    assert ex.warp_divergence(tid < 40) == (2, 1)
    assert ex.warp_divergence(tid % 2 == 0) == (4, 4), "an even/odd split diverges in every warp"
    assert ex.warp_divergence((tid // 32) % 2 == 0) == (2, 0), "branching on the warp index never diverges"
    assert ex.warp_divergence(np.zeros(128, bool)) == (0, 0)


def test_reduction_schedule_256_matches_hand_count():
    tot = {}
    for scheme in ("interleaved", "strided", "sequential"):
        st = ex.reduction_schedule(256, scheme)
        tot[scheme] = (sum(s["active_warps"] for s in st), sum(s["divergent_warps"] for s in st),
                       [s["bank_conflict"] for s in st], [s["stride"] for s in st])
    assert tot["interleaved"][:2] == (47, 47), "reduce0: the modulo test keeps all 8 warps busy and divergent for 5 steps"
    assert tot["strided"][:2] == (12, 5) and tot["sequential"][:2] == (12, 5)
    assert tot["strided"][2] == [2, 4, 8, 8, 8, 4, 2, 1], "reduce1's index 2*s*tid makes stride-2s bank conflicts"
    assert tot["interleaved"][2] == [1] * 8 and tot["sequential"][2] == [1] * 8
    assert tot["interleaved"][3] == [1, 2, 4, 8, 16, 32, 64, 128]
    assert tot["sequential"][3] == [128, 64, 32, 16, 8, 4, 2, 1], "sequential addressing halves the stride"


@pytest.mark.parametrize("block", [32, 64, 512])
def test_reduction_schedule_adds_block_minus_one(block):
    for scheme in ("interleaved", "strided", "sequential"):
        st = ex.reduction_schedule(block, scheme)
        assert len(st) == int(math.log2(block))
        assert sum(s["active_threads"] for s in st) == block - 1, "a tree over B values does B - 1 additions"


def test_reduction_schedule_rejects_bad_input():
    with pytest.raises(ValueError):
        ex.reduction_schedule(256, "bitonic")
    with pytest.raises(ValueError):
        ex.reduction_schedule(48, "sequential")


# ---------------------------------------------------------------------------
# Exercise 4: shuffles
# ---------------------------------------------------------------------------
def test_shfl_down_keeps_upper_lanes():
    v = np.arange(32)
    assert ex.shfl_down(v, 3).tolist() == list(range(3, 32)) + [29, 30, 31], "no wrap-around: the top lanes keep their value"
    seg = list(range(3, 16)) + [13, 14, 15]
    assert ex.shfl_down(v, 3, width=16).tolist() == seg + [s + 16 for s in seg], "width 16: two independent halves"
    assert ex.shfl_down(np.stack([v, 2 * v]), 1).shape == (2, 32)


def test_shfl_xor_butterfly():
    v = np.arange(32)
    assert ex.shfl_xor(v, 1).tolist() == [i ^ 1 for i in range(32)]
    assert ex.shfl_xor(v, 16).tolist() == list(range(16, 32)) + list(range(16))
    with pytest.raises(ValueError):
        ex.shfl_xor(v, 8, width=8)


def test_warp_reduce_sum_is_the_shuffle_tree_bitwise():
    v = _wide_f32((64, 32), seed=1)
    ref = v.copy()
    for off in (16, 8, 4, 2, 1):
        ref = ref[:, :off] + ref[:, off:2 * off]  # lane i += lane i + off, for the lanes that feed lane 0
    out = ex.warp_reduce_sum(v)
    assert out.dtype == np.float32 and out.shape == (64,)
    assert np.array_equal(out, ref[:, 0]), "add in the shuffle order 16, 8, 4, 2, 1 (np.sum adds in another order)"


def test_warp_allreduce_every_lane_agrees():
    v = _wide_f32((16, 32), seed=2)
    s = ex.warp_allreduce(v, "sum")
    assert s.shape == (16, 32) and s.dtype == np.float32
    assert np.array_equal(s, np.repeat(s[:, :1], 32, axis=1)), "the xor butterfly leaves the same bits in every lane"
    assert np.allclose(s[:, 0], v.astype(np.float64).sum(1), rtol=1e-5, atol=1e-3)
    assert np.array_equal(ex.warp_allreduce(v, "max"), np.repeat(v.max(1, keepdims=True), 32, axis=1))


def test_warp_allreduce_is_the_butterfly_bitwise():
    v = _wide_f32((64, 32), seed=12)
    ref, lane = v.copy(), np.arange(32)
    for mask in (16, 8, 4, 2, 1):
        ref = ref + ref[:, lane ^ mask]  # lane i adds lane i ^ mask, all lanes at once
    out = ex.warp_allreduce(v, "sum")
    assert out.dtype == np.float32 and np.array_equal(out, ref), \
        "add in the butterfly order 16, 8, 4, 2, 1 in float32 (np.sum or a running sum adds in another order)"


# ---------------------------------------------------------------------------
# Exercise 5: block_reduce_sum
# ---------------------------------------------------------------------------
def _reduce4_reference(x, B):
    """cuda-samples reduce4, thread by thread, in float32: the ground truth for bit-exact checks."""
    vals = [f32(v) for v in np.asarray(x, f32)]
    launches = 0
    while len(vals) > 1:
        n, out = len(vals), []
        for b in range(-(-n // (2 * B))):
            sd = []
            for t in range(B):
                i = b * 2 * B + t
                sd.append(f32((vals[i] if i < n else f32(0)) + (vals[i + B] if i + B < n else f32(0))))
            s = B // 2
            while s > 32:
                for t in range(s):
                    sd[t] = f32(sd[t] + sd[t + s])
                s //= 2
            lane = [f32(sd[t] + sd[t + 32]) if B >= 64 else sd[t] for t in range(32)]
            for off in (16, 8, 4, 2, 1):
                lane = [f32(lane[t] + lane[t + off]) if t + off < 32 else lane[t] for t in range(32)]
            out.append(lane[0])
        vals, launches = out, launches + 1
    return (vals[0] if vals else f32(0)), launches


def test_block_reduce_sum_is_accurate():
    x = _rng(3).normal(size=100_000).astype(f32)
    total, _ = ex.block_reduce_sum(x, 256)
    assert isinstance(total, np.float32), "the kernel accumulates and returns float32"
    assert abs(float(total) - x.astype(np.float64).sum()) < 1e-6 * np.abs(x).sum()


def test_block_reduce_sum_launch_counts():
    cases = {(10**6, 256): 3, (512, 256): 1, (513, 256): 2, (1, 256): 0, (64, 32): 1, (65, 32): 2, (4096, 1024): 2}
    for (n, B), launches in cases.items():
        assert ex.block_reduce_sum(np.ones(n, f32), B) == (n, launches), f"n={n}, block={B}: each block reduces 2*B inputs"
    assert ex.block_reduce_sum(np.zeros(0, f32), 256) == (0.0, 0)


@pytest.mark.parametrize("B", [32, 64, 128])
def test_block_reduce_sum_bitwise_kernel_order(B):
    x = _wide_f32(3000, seed=B)
    before = x.copy()
    total, launches = ex.block_reduce_sum(x, B)
    ref, ref_launches = _reduce4_reference(x, B)
    assert launches == ref_launches
    assert total.tobytes() == f32(ref).tobytes(), "same additions in the same order as reduce4, in float32"
    assert np.array_equal(x, before), "don't modify the input"


def test_block_reduce_sum_order_matters_on_cancellation():
    x = np.array([1e8, 1.0, -1e8, 1.0], f32)  # float32 sequential sum gives 1.0, pairwise (a+b)+(c+d) gives 0.0
    for B in (32, 256):
        assert ex.block_reduce_sum(x, B)[0] == 2.0, "the tree pairs 1e8 with -1e8 and 1 with 1"
    with pytest.raises(ValueError):
        ex.block_reduce_sum(x, 48)


# ---------------------------------------------------------------------------
# Exercise 6: tiled_matmul_sim
# ---------------------------------------------------------------------------
def _sequential_f32_matmul(A, B):
    A, B = np.asarray(A, f32), np.asarray(B, f32)
    acc = np.zeros((A.shape[0], B.shape[1]), f32)
    for k in range(A.shape[1]):
        acc = acc + A[:, k:k + 1] * B[k:k + 1, :]
    return acc


def test_tiled_matmul_odd_shapes_and_tiles():
    r = _rng(4)
    A, B = r.normal(size=(37, 50)), r.normal(size=(50, 29))
    for tile in (1, 7, 16, 64):
        C = ex.tiled_matmul_sim(A, B, tile)
        assert C.shape == (37, 29) and C.dtype == np.float32
        assert np.allclose(C, A @ B, atol=1e-4), f"tile={tile}: check the boundary guards (load 0.0 out of range)"


def test_tiled_matmul_bitwise_independent_of_tile():
    r = _rng(5)
    A, B = _wide_f32((33, 70), 6), _wide_f32((70, 19), 7)
    ref = _sequential_f32_matmul(A, B)
    for tile in (2, 4, 8, 16, 32):
        assert np.array_equal(ex.tiled_matmul_sim(A, B, tile), ref), \
            "accumulate one k at a time in float32; a per-tile As @ Bs changes the rounding"
    A2 = r.normal(size=(3, 4)).astype(f32)
    keep = A2.copy()
    ex.tiled_matmul_sim(A2, A2.T, 2)
    assert np.array_equal(A2, keep)
    with pytest.raises(ValueError):
        ex.tiled_matmul_sim(np.ones((3, 4)), np.ones((5, 2)), 2)


# ---------------------------------------------------------------------------
# Exercise 7: transpose_tiled_sim
# ---------------------------------------------------------------------------
def _transpose_stats_bruteforce(R, C, T, pad, method):
    """Walk every warp lane by lane and count sectors and per-bank distinct words."""
    load = store = 0
    sconf = lconf = 0
    for byi in range(-(-R // T)):
        for bxi in range(-(-C // T)):
            for w in range(T * T // 32):
                ld, st, sw, lw = set(), set(), {}, {}
                for tid in range(32 * w, 32 * w + 32):
                    tx, ty = tid % T, tid // T
                    r, c = byi * T + ty, bxi * T + tx
                    if r < R and c < C:
                        ld.add((r * C + c) * 4 // 32)
                        if method == "naive":
                            st.add((c * R + r) * 4 // 32)
                        else:
                            word = ty * (T + pad) + tx
                            sw.setdefault(word % 32, set()).add(word)
                    orow, ocol = bxi * T + ty, byi * T + tx
                    if method == "smem" and orow < C and ocol < R:
                        st.add((orow * R + ocol) * 4 // 32)
                        word = tx * (T + pad) + ty
                        lw.setdefault(word % 32, set()).add(word)
                load, store = load + len(ld), store + len(st)
                sconf = max([sconf] + [len(v) for v in sw.values()])
                lconf = max([lconf] + [len(v) for v in lw.values()])
    return {"load_sectors": load, "store_sectors": store, "smem_store_conflict": sconf, "smem_load_conflict": lconf}


def test_transpose_sim_values_on_odd_shapes():
    for shape in [(50, 70), (5, 3), (33, 1)]:
        X = _rng(8).normal(size=shape).astype(f32)
        for tile in (8, 16, 32):
            for method in ("smem", "naive"):
                Y, _ = ex.transpose_tiled_sim(X, tile, pad=1, method=method)
                assert Y.shape == shape[::-1] and Y.dtype == np.float32
                assert np.array_equal(Y, X.T), f"{shape}, tile {tile}, {method}: check the swapped block indices and guards"


def test_transpose_sim_stats_64x64_tile32():
    X = np.zeros((64, 64), f32)
    _, s0 = ex.transpose_tiled_sim(X, 32, 0, "smem")
    _, s1 = ex.transpose_tiled_sim(X, 32, 1, "smem")
    _, sn = ex.transpose_tiled_sim(X, 32, 0, "naive")
    assert (s0["load_sectors"], s0["store_sectors"]) == (512, 512), "128 warps x 128 bytes = 4 sectors each, both ways"
    assert sn["store_sectors"] == 4096, "naive stores: every lane writes a different row, one sector per lane"
    assert (s0["smem_store_conflict"], s0["smem_load_conflict"]) == (1, 32), "reading a column of tile[32][32] is 32-way"
    assert (s1["smem_store_conflict"], s1["smem_load_conflict"]) == (1, 1), "tile[32][33] puts each column in 32 banks"
    assert (sn["smem_store_conflict"], sn["smem_load_conflict"]) == (0, 0)


def test_transpose_sim_stats_match_bruteforce():
    for R, C in [(50, 70), (20, 12)]:  # (20, 12) with tile 32 is one partial block: only guarded lanes count
        X = np.zeros((R, C), f32)
        for tile in (8, 16, 32):
            for pad in (0, 1):
                for method in ("smem", "naive"):
                    _, stats = ex.transpose_tiled_sim(X, tile, pad, method)
                    ref = _transpose_stats_bruteforce(R, C, tile, pad, method)
                    if method == "naive":
                        ref.update(smem_store_conflict=0, smem_load_conflict=0)
                    assert stats == ref, f"{(R, C)}, tile {tile}, pad {pad}, {method}: inactive lanes make no access"
    _, s = ex.transpose_tiled_sim(np.zeros((64, 64), f32), 16, 1)
    assert s["smem_load_conflict"] == 2, "with 16-wide tiles a warp spans two rows, so pad 1 still leaves a 2-way conflict"


# ---------------------------------------------------------------------------
# Exercise 8: register_bank_conflicts (Jia et al. 2018)
# ---------------------------------------------------------------------------
TABLE_1_1_NVCC = "\n".join([
    "FFMA R16, R12, R80, R16;", "FFMA R17, R80.reuse, R13, R17;", "FFMA R18, R80.reuse, R14, R18;", "FFMA R19, R80, R15, R19;",
    "FFMA R20, R80.reuse, R8, R20;", "FFMA R21, R80.reuse, R9, R21;", "FFMA R22, R80.reuse, R10, R22;", "FFMA R23, R80, R11, R23;",
    "FFMA R24, R12, R81.reuse, R24;", "FFMA R25, R13, R81, R25;", "FFMA R26, R14, R81.reuse, R26;", "FFMA R27, R15, R81.reuse, R27;",
    "FFMA R28, R8, R81.reuse, R28;", "FFMA R29, R9, R81.reuse, R29;", "FFMA R30, R10, R81.reuse, R30;", "FFMA R31, R11, R81, R31;",
    "FFMA R32, R12, R82.reuse, R32;", "FFMA R33, R13, R82.reuse, R33;", "FFMA R34, R14, R82.reuse, R34;", "FFMA R35, R15, R82.reuse, R35;",
    "FFMA R36, R8, R82.reuse, R36;", "FFMA R37, R9, R82, R37;", "FFMA R38, R10, R82.reuse, R38;", "FFMA R39, R11, R82, R39;",
    "FFMA R40, R12, R83.reuse, R40;", "FFMA R41, R13, R83.reuse, R41;", "FFMA R42, R14, R83.reuse, R42;", "FFMA R43, R15, R83, R43;",
    "FFMA R44, R8, R83.reuse, R44;", "FFMA R45, R9, R83.reuse, R45;", "FFMA R46, R10, R83.reuse, R46;", "FFMA R47, R11, R83, R47;",
    "FFMA R48, R12, R4.reuse, R48;", "FFMA R49, R13, R4, R49;", "FFMA R50, R14, R4.reuse, R50;", "FFMA R51, R15, R4.reuse, R51;",
    "FFMA R52, R8, R4.reuse, R52;", "FFMA R53, R9, R4.reuse, R53;", "FFMA R54, R10, R4.reuse, R54;", "FFMA R55, R11, R4, R55;",
    "FFMA R56, R12, R5.reuse, R56;", "FFMA R57, R13, R5.reuse, R57;", "FFMA R58, R14, R5.reuse, R58;", "FFMA R59, R15, R5.reuse, R59;",
    "FFMA R60, R8, R5.reuse, R60;", "FFMA R61, R9, R5, R61;", "FFMA R62, R10, R5.reuse, R62;", "FFMA R63, R11, R5, R63;",
    "FFMA R64, R12, R6.reuse, R64;", "FFMA R65, R13, R6.reuse, R65;", "FFMA R66, R14, R6.reuse, R66;", "FFMA R67, R15, R6, R67;",
    "FFMA R68, R8, R6.reuse, R68;", "FFMA R69, R9, R6.reuse, R69;", "FFMA R70, R10, R6.reuse, R70;", "FFMA R71, R11, R6, R71;",
    "FFMA R72, R12, R7.reuse, R72;", "FFMA R73, R13, R7, R73;", "FFMA R74, R14, R7.reuse, R74;", "FFMA R75, R15, R7.reuse, R75;",
    "FFMA R76, R8, R7.reuse, R76;", "FFMA R77, R9, R7.reuse, R77;", "FFMA R78, R10, R7.reuse, R78;", "FFMA R79, R11, R7, R79;",
])
TABLE_1_1_IMPROVED = "\n".join([
    "FFMA R17, R12.reuse, R80.reuse, R17;", "FFMA R16, R12, R81.reuse, R16;", "FFMA R25, R13.reuse, R80.reuse, R25;", "FFMA R24, R13, R81.reuse, R24;",
    "FFMA R33, R14.reuse, R80.reuse, R33;", "FFMA R32, R14, R81.reuse, R32;", "FFMA R41, R15.reuse, R80.reuse, R41;", "FFMA R40, R15, R81.reuse, R40;",
    "FFMA R49, R8.reuse, R80.reuse, R49;", "FFMA R48, R8, R81.reuse, R48;", "FFMA R57, R9.reuse, R80.reuse, R57;", "FFMA R56, R9, R81.reuse, R56;",
    "FFMA R65, R10.reuse, R80.reuse, R65;", "FFMA R64, R10.reuse, R81.reuse, R64;", "FFMA R73, R11.reuse, R80, R73;", "FFMA R72, R11.reuse, R81, R72;",
    "FFMA R75, R11.reuse, R82.reuse, R75;", "FFMA R74, R11, R83.reuse, R74;", "FFMA R67, R10.reuse, R82.reuse, R67;", "FFMA R66, R10, R83.reuse, R66;",
    "FFMA R59, R9.reuse, R82.reuse, R59;", "FFMA R58, R9, R83.reuse, R58;", "FFMA R51, R8.reuse, R82.reuse, R51;", "FFMA R50, R8, R83.reuse, R50;",
    "FFMA R43, R15.reuse, R82.reuse, R43;", "FFMA R42, R15, R83.reuse, R42;", "FFMA R35, R14.reuse, R82.reuse, R35;", "FFMA R34, R14, R83.reuse, R34;",
    "FFMA R27, R13.reuse, R82.reuse, R27;", "FFMA R26, R13.reuse, R83.reuse, R26;", "FFMA R19, R12.reuse, R82, R19;", "FFMA R18, R12.reuse, R83, R18;",
    "FFMA R21, R12.reuse, R4.reuse, R21;", "FFMA R20, R12, R5.reuse, R20;", "FFMA R29, R13.reuse, R4.reuse, R29;", "FFMA R28, R13, R5.reuse, R28;",
    "FFMA R37, R14.reuse, R4.reuse, R37;", "FFMA R36, R14, R5.reuse, R36;", "FFMA R45, R15.reuse, R4.reuse, R45;", "FFMA R44, R15, R5.reuse, R44;",
    "FFMA R53, R8.reuse, R4.reuse, R53;", "FFMA R52, R8, R5.reuse, R52;", "FFMA R61, R9.reuse, R4.reuse, R61;", "FFMA R60, R9, R5.reuse, R60;",
    "FFMA R69, R10.reuse, R4.reuse, R69;", "FFMA R68, R10.reuse, R5.reuse, R68;", "FFMA R77, R11.reuse, R4, R77;", "FFMA R76, R11.reuse, R5, R76;",
    "FFMA R79, R11.reuse, R6.reuse, R79;", "FFMA R78, R11, R7.reuse, R78;", "FFMA R71, R10.reuse, R6.reuse, R71;", "FFMA R70, R10, R7.reuse, R70;",
    "FFMA R63, R9.reuse, R6.reuse, R63;", "FFMA R62, R9, R7.reuse, R62;", "FFMA R55, R8.reuse, R6.reuse, R55;", "FFMA R54, R8, R7.reuse, R54;",
    "FFMA R47, R15.reuse, R6.reuse, R47;", "FFMA R46, R15, R7.reuse, R46;", "FFMA R39, R14.reuse, R6.reuse, R39;", "FFMA R38, R14, R7.reuse, R38;",
    "FFMA R31, R13.reuse, R6.reuse, R31;", "FFMA R30, R13.reuse, R7.reuse, R30;", "FFMA R23, R12.reuse, R6, R23;", "FFMA R22, R12.reuse, R7, R22;",
])


def test_register_banks_paper_examples():
    for ins in ("FFMA R16, R12, R80, R16;", "FFMA R25, R13, R81, R25;", "FFMA R31, R11, R81, R31;", "FFMA R43, R15, R83, R43;"):
        assert ex.register_bank_conflicts(ins) == [1], f"{ins}: all three sources share one Volta bank"
    sweep = "\n".join(f"FFMA R6, R97, R99, R{rx};" for rx in range(110, 121))
    assert ex.register_bank_conflicts(sweep) == [rx % 2 for rx in range(110, 121)], "Figure 3.8: odd RX conflicts"


def test_register_banks_volta_vs_pascal():
    assert ex.register_bank_conflicts("FFMA R0, R1, R5, R2;", "volta") == [0], "Volta banks serve 2 registers per cycle"
    assert ex.register_bank_conflicts("FFMA R0, R1, R5, R2;", "pascal") == [1], "R1 and R5 share Pascal bank 1"
    assert ex.register_bank_conflicts("FFMA R0, R1, R5, R9;", "pascal") == [2], "three reads from one 32-bit bank"
    assert ex.register_bank_conflicts("FFMA R0, R1, R5, R9;", "volta") == [1]
    assert ex.register_bank_conflicts("FFMA R0, R2, R2, R4;") == [0], "a register used twice is read once"
    assert ex.register_bank_conflicts("FFMA R1, R3, RZ, 0x3f800000;\nFADD R0, R2, R4;\n\nMOV R2, c[0x0][0x160];") == [0, 0, 0]
    with pytest.raises(ValueError):
        ex.register_bank_conflicts("FFMA R0, R1, R5, R9;", "kepler")


def test_register_banks_reuse_cache_rules():
    hit = "FFMA R16, R12.reuse, R80, R16;\nFFMA R18, R12, R80, R18;"
    assert ex.register_bank_conflicts(hit) == [1, 0], "R12 comes from slot 0's reuse cache, so only R80 and R18 are read"
    other_slot = "FFMA R16, R12.reuse, R80, R16;\nFFMA R18, R80, R12, R18;"
    assert ex.register_bank_conflicts(other_slot) == [1, 1], "the cache is per operand slot"
    expired = "FFMA R16, R12.reuse, R80, R16;\nFFMA R18, R12, R80, R18;\nFFMA R20, R12, R80, R20;"
    assert ex.register_bank_conflicts(expired) == [1, 0, 1], "an entry is saved only by a .reuse flag on the previous instruction"


def test_register_banks_table_1_1():
    nvcc, ours = TABLE_1_1_NVCC, TABLE_1_1_IMPROVED
    assert len(ex.register_bank_conflicts(nvcc)) == 64
    assert sum(ex.register_bank_conflicts(ours)) == 0, "the paper's rewrite has no conflicts on Volta"
    assert sum(ex.register_bank_conflicts(ours.replace(".reuse", ""))) == 0, "on Volta the register mapping alone removes them"
    with_reuse, without = sum(ex.register_bank_conflicts(nvcc)), sum(ex.register_bank_conflicts(nvcc.replace(".reuse", "")))
    assert 0 < with_reuse < without, "NVCC's code conflicts, and its reuse flags hide some of the conflicts"
    assert sum(ex.register_bank_conflicts(ours, "pascal")) > 0, "a Volta-tuned mapping still conflicts on 4 x 32-bit banks"


# ---------------------------------------------------------------------------
# Exercise 9: softmax_merge, softmax_rows_sim
# ---------------------------------------------------------------------------
def _state(xs):
    xs = np.asarray(xs, np.float64)
    m = xs.max()
    return m, np.exp(xs - m).sum()


def test_softmax_merge_identity_and_empty():
    with np.errstate(all="raise"):
        m, d = ex.softmax_merge(f32(1.5), f32(2.25), f32(-np.inf), f32(0))
        assert float(m) == 1.5 and float(d) == 2.25, "the empty state (-inf, 0) is the identity"
        assert np.asarray(m).dtype == np.float32 and np.asarray(d).dtype == np.float32, "the state stays float32"
        m, d = ex.softmax_merge(f32(-np.inf), f32(0), f32(-np.inf), f32(0))
        assert float(m) == -np.inf and float(d) == 0.0, "two empty states merge to empty, without NaN"
        m, d = ex.softmax_merge(np.array([0.0, -np.inf], f32), np.array([1, 0], f32), f32(3), f32(1))
        assert np.allclose(d, [np.exp(-3) + 1, 1]) and np.array_equal(m, [3, 3])


def test_softmax_merge_is_the_union():
    r = _rng(9)
    a, b, c = r.normal(size=5) * 4, r.normal(size=7) * 4 + 3, r.normal(size=3) * 4 - 2
    (ma, da), (mb, db), (mc, dc) = _state(a), _state(b), _state(c)
    m_ab, d_ab = ex.softmax_merge(f32(ma), f32(da), f32(mb), f32(db))
    m1, d1 = ex.softmax_merge(m_ab, d_ab, f32(mc), f32(dc))
    m_bc, d_bc = ex.softmax_merge(f32(mb), f32(db), f32(mc), f32(dc))
    m2, d2 = ex.softmax_merge(f32(ma), f32(da), m_bc, d_bc)
    mu, du = _state(np.concatenate([a, b, c]))
    assert np.isclose(float(m1), mu) and np.isclose(float(d1), du, rtol=1e-6), "merge(merge(a, b), c) is the state of a u b u c"
    assert np.isclose(float(m2), mu) and np.isclose(float(d2), du, rtol=1e-6), "and the merge is associative"


@pytest.mark.parametrize("shape,block", [((6, 300), 128), ((6, 300), 32), ((3, 1000), 256), ((4, 5), 128)])
def test_softmax_rows_sim_matches_torch(shape, block):
    x = (_rng(10).normal(size=shape) * 5).astype(f32)
    y = ex.softmax_rows_sim(x, block)
    ref = torch.softmax(torch.tensor(x, dtype=torch.float64), dim=1).numpy()
    assert y.dtype == np.float32 and y.shape == shape
    assert np.allclose(y, ref, atol=1e-6, rtol=1e-5), "threads with no element must stay empty, not add exp(0)"


def test_softmax_rows_sim_stable_and_masked():
    x = np.array([[1000, -1000, 999, 0, -np.inf], [-np.inf, -5, -np.inf, -np.inf, -np.inf],
                  [-1000, -999, -1001, -np.inf, -1000]], f32)
    with np.errstate(over="raise", invalid="raise"):
        y = ex.softmax_rows_sim(x, 4)
    e = 1 / (1 + np.exp(-1.0))
    assert np.allclose(y[0], [e, 0, 1 - e, 0, 0], atol=1e-7), "subtract the running max: exp(1000) overflows"
    assert y[0, 4] == 0.0 and np.array_equal(y[1], [0, 1, 0, 0, 0]), "masked logits get exactly zero"
    ref = torch.softmax(torch.tensor(x[2], dtype=torch.float64), 0).numpy()
    assert np.allclose(y[2], ref, atol=1e-6), "start each thread from the empty state (-inf, 0), not from m = 0"


# ---------------------------------------------------------------------------
# Exercise 10 (GPU): transpose_cuda, softmax_cuda
# ---------------------------------------------------------------------------
@pytest.mark.gpu
def test_transpose_cuda_matches_torch():
    for shape in [(1000, 777), (1, 5), (33, 31), (4096, 64)]:
        x = torch.randn(shape, device="cuda")
        y = ex.transpose_cuda(x)
        assert y.shape == shape[::-1] and y.is_contiguous()
        assert torch.equal(y, x.t()), f"{shape}: check the guards on the edge tiles"


@pytest.mark.gpu
def test_softmax_cuda_matches_torch():
    for shape in [(64, 1000), (3, 5), (2, 4097)]:
        x = torch.randn(shape, device="cuda") * 5
        assert torch.allclose(ex.softmax_cuda(x), torch.softmax(x, 1), atol=1e-6, rtol=1e-5), f"{shape}"
    x = torch.tensor([[1000.0, -1000.0, 999.0, float("-inf")]], device="cuda")
    y = ex.softmax_cuda(x)
    assert torch.isfinite(y).all() and y[0, 3] == 0 and torch.allclose(y, torch.softmax(x, 1), atol=1e-6)


# ---------------------------------------------------------------------------
# Debug drills
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(40, 100), (100, 40)])
def test_debug_launch_2d_non_square(shape):
    r = _rng(11)
    x = r.normal(size=shape).astype(f32) + 1.0
    bias = r.normal(size=shape[1]).astype(f32)
    assert np.array_equal(dbg_launch.bias_relu(x, bias), np.maximum(x + bias, 0)), \
        "every element must be written: compare the grid with what the kernel maps x and y to"


def test_debug_launch_2d_config():
    grid, block = dbg_launch.launch_config(40, 100)
    assert block == (32, 8) and tuple(grid) == (4, 5), "grid = (cdiv(cols, 32), cdiv(rows, 8))"


@pytest.mark.parametrize("order", ["forward", "reverse"])
@pytest.mark.parametrize("block_dim", [64, 128, 256])
def test_debug_warp_sync_reduce(order, block_dim):
    x = _rng(block_dim).integers(0, 10, size=2 * block_dim).astype(float)
    assert dbg_warp.block_sum(x, block_dim, order) == x.sum(), \
        "lanes of a warp are not in lockstep: separate every read from the write that depends on it"
