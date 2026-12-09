"""Tests for Week H3: run `pytest weeks/h3 -q`, or one exercise with `-k <name>`.

References used: NumPy views and as_strided, torch.Tensor.view and conv2d,
np.var in float64, the transaction counts in NVIDIA's CUDA C++ Best Practices
Guide (§10.2.1), the rules of PyTorch's CUDACachingAllocator, and small cases
you can check by hand. Every test fails against the blank stubs and the buggy
debug files; see `python check.py --verify weeks/h3`.
"""
import itertools
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mlgrade import load

ex = load(__file__)
dbg_view = load(__file__, "debug_strided_view")
dbg_eval = load(__file__, "debug_module_eval")

MiB = 1024 * 1024
BUF = 4096  # storage elements behind every test view


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _storage() -> np.ndarray:
    """Storage whose value at index i is i, so a view's values ARE its offsets."""
    return np.arange(BUF, dtype=np.int64)


def _meta(v: np.ndarray, base: np.ndarray):
    """(shape, element strides, element offset) of a NumPy view of `base`."""
    off = (v.__array_interface__["data"][0] - base.__array_interface__["data"][0]) // base.itemsize
    return v.shape, tuple(s // base.itemsize for s in v.strides), off


def _materialize(shape, strides, offset) -> np.ndarray:
    """Independent reference for Exercise 1: read the view straight out of storage."""
    base = _storage()
    return np.lib.stride_tricks.as_strided(
        base[offset:], shape=shape, strides=[s * base.itemsize for s in strides]
    ).copy()


def _views():
    """A zoo of genuine NumPy views of one storage: permuted, sliced, reversed, broadcast."""
    base = _storage()
    a = base[:720].reshape(6, 10, 12)
    return base, [
        a,
        a.transpose(2, 0, 1),
        a[1:5, ::-2, 3:11:3],
        a[::-1, 2:9, ::-1].transpose(1, 2, 0),
        base[100:160].reshape(5, 12)[:, None, :],
        np.broadcast_to(base[10:22], (4, 12)),
        a[:, 4],
        base[7:7 + 30].reshape(3, 10).T[::3],
    ]


# ---------------------------------------------------------------------------
# Exercise 1: strided_offsets
# ---------------------------------------------------------------------------
def test_strided_offsets_hand_examples():
    got = ex.strided_offsets((2, 3), (3, 1), 0)
    assert np.array_equal(got, [[0, 1, 2], [3, 4, 5]]), "row-major (2, 3) has strides (3, 1)"
    got = ex.strided_offsets((3, 2), (1, 3), 0)
    assert np.array_equal(got, [[0, 3], [1, 4], [2, 5]]), "the transpose swaps strides, not data"
    got = ex.strided_offsets((2, 2), (4, 1), 5)
    assert np.array_equal(got, [[5, 6], [9, 10]]), "the offset is added to every element"


def test_strided_offsets_matches_numpy_views():
    base, views = _views()
    for v in views:
        shape, strides, off = _meta(v, base)
        got = ex.strided_offsets(shape, strides, off)
        assert got.shape == shape, f"output must have the view's shape {shape}"
        assert np.array_equal(got, v), f"offsets wrong for strides {strides}, offset {off}"


def test_strided_offsets_negative_and_zero_strides():
    got = ex.strided_offsets((3, 4), (-4, 0), 8)
    assert np.array_equal(got, [[8] * 4, [4] * 4, [0] * 4]), "stride 0 repeats, a negative stride walks back"


def test_strided_offsets_dtype_and_edge_shapes():
    got = ex.strided_offsets((), (), 7)
    assert got.shape == () and int(got) == 7, "a 0-d view has one element, at the offset"
    got = ex.strided_offsets((3, 0, 2), (0, 2, 1), 4)
    assert got.shape == (3, 0, 2) and got.size == 0, "zero-size shapes give an empty array of that shape"
    got = ex.strided_offsets((4, 5), (5, 1), 0)
    assert got.dtype == np.int64, "offsets must be int64 (big tensors overflow int32)"
    with pytest.raises(ValueError):
        ex.strided_offsets((2, 3), (1,), 0)


def test_strided_offsets_large_view_is_vectorized():
    shape, strides = (64, 48, 40), (1, 64 * 40, 64)  # a permuted 122,880-element view
    got = ex.strided_offsets(shape, strides, 3)
    ref = 3 + np.arange(64)[:, None, None] + 2560 * np.arange(48)[None, :, None] + 64 * np.arange(40)[None, None, :]
    assert np.array_equal(got, ref)


# ---------------------------------------------------------------------------
# Exercise 2: index_view
# ---------------------------------------------------------------------------
def _check_index(v, base, index):
    shape, strides, off = _meta(v, base)
    try:
        ref = v[(index if isinstance(index, tuple) else (index,)) + (Ellipsis,)]  # 0-d view, not a scalar
    except IndexError:
        with pytest.raises(IndexError):
            ex.index_view(shape, strides, off, index)
        return
    assert ref.base is not None, "test bug: reference must be a view"
    got_shape, got_strides, got_off = ex.index_view(shape, strides, off, index)
    assert tuple(got_shape) == ref.shape, f"index {index!r} on shape {shape}: shape {got_shape} != {ref.shape}"
    assert len(got_strides) == len(got_shape)
    if ref.size:
        assert np.array_equal(_materialize(got_shape, got_strides, got_off), ref), (
            f"index {index!r} on strides {strides}: the view addresses the wrong elements"
        )


def test_index_view_integers_drop_axes():
    shape, strides, off = ex.index_view((4, 5, 6), (30, 6, 1), 0, (2, -1))
    assert tuple(shape) == (6,), "two ints remove two axes"
    assert tuple(strides) == (1,)
    assert off == 2 * 30 + 4 * 6, "-1 means the last index along the axis"
    for bad in [(4,), (0, -6), (0, 0, 6, 0)]:
        with pytest.raises(IndexError):
            ex.index_view((4, 5, 6), (30, 6, 1), 0, bad)


def test_index_view_slices_with_steps_match_numpy():
    base, views = _views()
    idxs = [
        slice(1, 4), (slice(None), slice(None, None, 2)), slice(None, None, -1),
        (slice(4, 0, -2), slice(1, None, 3)), (slice(-3, None), 0), (1, slice(None, None, -3)),
        (slice(10, 20),), (slice(None), slice(5, 2)),
    ]
    for v in views:
        for idx in idxs:
            _check_index(v, base, idx)


def test_index_view_newaxis_and_partial_index():
    base, views = _views()
    for v in views:
        for idx in [None, (None, 0), (slice(1, None), None), (0, None, slice(None, None, -1)), 1]:
            _check_index(v, base, idx)
    shape, strides, _ = ex.index_view((3, 4), (4, 1), 0, (None, slice(None), None))
    assert tuple(shape) == (1, 3, 1, 4) and strides[0] == 0 and strides[2] == 0, "None adds a stride-0 axis"


def test_index_view_random_indices_match_numpy():
    base, views = _views()
    rng = _rng(3)
    for v in views:
        for _ in range(40):
            idx = []
            for n in v.shape:
                r = rng.random()
                if r < 0.25:
                    idx.append(int(rng.integers(-n, n)))
                elif r < 0.35:
                    idx.append(None)
                else:
                    a, b = (int(t) for t in rng.integers(-n - 2, n + 3, size=2))
                    idx.append(slice(a, b, int(rng.choice([-3, -2, -1, 1, 2, 3]))))
            idx = tuple(idx[: rng.integers(1, len(idx) + 1)])
            _check_index(v, base, idx)


def test_index_view_composes():
    base, views = _views()
    v = views[1]
    meta = _meta(v, base)
    for idx in [(slice(None, None, -1),), (slice(1, 9, 2), 2), (None, slice(None), 3)]:
        meta = ex.index_view(*meta, idx)
        v = v[idx]
    assert tuple(meta[0]) == v.shape
    assert np.array_equal(_materialize(*meta), v), "a view of a view is just new metadata"


# ---------------------------------------------------------------------------
# Exercise 3: view_strides
# ---------------------------------------------------------------------------
def _ordered_factorizations(n, max_len=4):
    out = set()

    def rec(rem, acc):
        if len(acc) <= max_len and rem == 1 and acc:
            out.add(tuple(acc))
        if len(acc) == max_len:
            return
        for f in range(2, rem + 1):
            if rem % f == 0:
                rec(rem // f, acc + [f])

    rec(n, [])
    return sorted(out)


def _torch_cases():
    base = torch.arange(4096)
    a = base[:720].reshape(6, 10, 12)
    return [
        a,
        a.permute(2, 0, 1),
        a[:, 2:8],
        a[:, :, ::2],
        a.permute(1, 0, 2)[1:9],
        base[:60].reshape(5, 12).t(),
        base[:24].reshape(2, 1, 3, 4).expand(2, 5, 3, 4),
        base[:30].reshape(1, 5, 6).expand(4, 5, 6).permute(1, 0, 2),
        base[:48].reshape(4, 12)[:, None, :],
    ]


def _check_view(t, new_shape):
    try:
        ref = t.view(new_shape)
    except RuntimeError:
        ref = None
    got = ex.view_strides(tuple(t.shape), tuple(t.stride()), tuple(new_shape))
    if ref is None:
        assert got is None, f"{tuple(t.shape)} strides {t.stride()} -> {new_shape}: torch needs a copy here"
        return
    assert got is not None, f"{tuple(t.shape)} strides {t.stride()} -> {new_shape}: torch can view this"
    assert len(got) == len(new_shape)
    for g, r, n in zip(got, ref.stride(), new_shape):
        if n != 1:
            assert g == r, f"{tuple(t.shape)} strides {t.stride()} -> {new_shape}: strides {got} != {ref.stride()}"
    assert np.array_equal(
        _materialize(tuple(new_shape), got, t.storage_offset()), ref.numpy()
    ), "the view must address the same elements in the same order"


def test_view_strides_contiguous_reshapes_always_view():
    t = torch.arange(120).reshape(2, 3, 4, 5)
    for shp in [(120,), (6, 20), (2, 60), (4, 30), (5, 4, 3, 2), (1, 120, 1)]:
        got = ex.view_strides((2, 3, 4, 5), (60, 20, 5, 1), shp)
        assert got is not None, f"a contiguous tensor can take any shape: {shp}"
        _check_view(t, shp)


def test_view_strides_transpose_cannot_flatten():
    assert ex.view_strides((3, 4), (1, 3), (12,)) is None, "flattening a transpose needs a copy"
    got = ex.view_strides((3, 4), (1, 3), (3, 2, 2))
    assert got == (1, 6, 3), "splitting a dim of a transpose is still a view"
    assert ex.view_strides((3, 4), (1, 3), (4, 3)) is None, "this is not the transpose's reshape"


def test_view_strides_sliced_and_expanded():
    assert ex.view_strides((6, 8), (10, 1), (48,)) is None, "row padding breaks contiguity"
    assert ex.view_strides((6, 8), (10, 1), (6, 2, 4)) == (10, 4, 1)
    assert ex.view_strides((4, 3), (0, 1), (2, 2, 3)) == (0, 0, 1), "an expanded dim splits into stride-0 dims"
    assert ex.view_strides((4, 3), (0, 1), (12,)) is None


def test_view_strides_size_one_dims_do_not_break_chunks():
    t = torch.arange(24).reshape(2, 3, 4)[:, None].permute(0, 1, 3, 2)  # (2, 1, 4, 3)
    _check_view(t, (2, 4, 3))
    _check_view(t, (1, 2, 1, 4, 3))
    t = torch.arange(24).reshape(2, 1, 12)
    t = t.as_strided((2, 1, 12), (12, 7, 1))  # a size-1 dim with a junk stride
    _check_view(t, (24,))
    _check_view(t, (4, 6))


def test_view_strides_agrees_with_torch_view_everywhere():
    rng = _rng(5)
    for t in _torch_cases():
        cands = _ordered_factorizations(t.numel())
        picks = rng.choice(len(cands), size=min(30, len(cands)), replace=False)
        for i in picks:
            shp = list(cands[i])
            if rng.random() < 0.3:
                shp.insert(int(rng.integers(0, len(shp) + 1)), 1)
            _check_view(t, tuple(shp))


def test_view_strides_edge_cases():
    with pytest.raises(ValueError):
        ex.view_strides((3, 4), (4, 1), (5, 2))
    assert ex.view_strides((), (), (1, 1)) == (1, 1), "a 0-d tensor views as any all-ones shape"
    got = ex.view_strides((0, 5), (5, 1), (5, 0, 3))
    assert got is not None and len(got) == 3, "an empty tensor can always be viewed"


# ---------------------------------------------------------------------------
# Exercise 4: tiled_matmul and matmul_traffic
# ---------------------------------------------------------------------------
def test_tiled_matmul_correct_on_ragged_shapes():
    rng = _rng(7)
    for (M, K, N), (tm, tn, tk) in [((10, 5, 7), (4, 3, 2)), ((16, 16, 16), (8, 8, 8)),
                                    ((33, 17, 9), (8, 4, 5)), ((5, 3, 2), (8, 8, 8))]:
        A, B = rng.normal(size=(M, K)), rng.normal(size=(K, N))
        C, _ = ex.tiled_matmul(A, B, tm, tn, tk)
        assert C.shape == (M, N)
        assert np.allclose(C, A @ B, atol=1e-10), f"wrong product for {(M, K, N)} with tiles {(tm, tn, tk)}"


def test_tiled_matmul_counts_loads():
    rng = _rng(8)
    A, B = rng.normal(size=(10, 5)), rng.normal(size=(5, 7))
    _, loads = ex.tiled_matmul(A, B, 4, 3, 2)
    assert loads == 10 * 5 * 3 + 5 * 7 * 3, "A is re-read once per column tile (3), B once per row tile (3)"
    _, loads1 = ex.tiled_matmul(A, B, 1, 1, 1)
    assert loads1 == 2 * 10 * 7 * 5, "untiled: every multiply-add reads one A and one B element"


def test_tiled_matmul_loads_do_not_depend_on_tk():
    rng = _rng(9)
    A, B = rng.normal(size=(12, 20)), rng.normal(size=(20, 9))
    counts = {ex.tiled_matmul(A, B, 4, 4, tk)[1] for tk in (1, 3, 7, 20, 64)}
    assert len(counts) == 1, "tk changes how reads are chunked, not how many there are"


def test_matmul_traffic_matches_tiled_matmul():
    rng = _rng(10)
    for (M, K, N), (tm, tn) in [((10, 5, 7), (4, 3)), ((33, 17, 9), (8, 4)), ((64, 32, 48), (16, 16))]:
        _, loads = ex.tiled_matmul(rng.normal(size=(M, K)), rng.normal(size=(K, N)), tm, tn, 5)
        t = ex.matmul_traffic(M, N, K, tm, tn, itemsize=8)
        assert t["loads_bytes"] == 8 * loads, "closed form must equal the counted loads (ceil, not floor)"
        assert t["stores_bytes"] == 8 * M * N and t["flops"] == 2 * M * N * K


def test_matmul_traffic_intensity_numbers():
    t = ex.matmul_traffic(1024, 1024, 1024, 64, 64, itemsize=4)
    assert abs(t["intensity"] - 2 * 1024**3 / (4 * (2 * 1024**2 * 16) + 4 * 1024**2)) < 1e-9
    assert 15.4 < t["intensity"] < 15.6, "64 x 64 float32 tiles give about 15.5 FLOP/byte"
    t1 = ex.matmul_traffic(1024, 1024, 1024, 1, 1, itemsize=4)
    assert t1["intensity"] < 0.26, "untiled matmul is about 0.25 FLOP/byte: hopelessly memory bound"
    t_full = ex.matmul_traffic(1024, 1024, 1024, 1024, 1024, itemsize=4)
    assert abs(t_full["intensity"] - 2 * 1024**3 / (4 * 3 * 1024**2)) < 1e-9, "one tile = read A and B once"


def test_matmul_traffic_ragged_tiles_use_ceil():
    t = ex.matmul_traffic(100, 100, 100, 64, 64, itemsize=4)
    assert t["loads_bytes"] == 4 * (100 * 100 * 2 + 100 * 100 * 2), "100 rows need 2 tiles of 64"


# ---------------------------------------------------------------------------
# Exercise 5: merge_moments and blocked_mean_var
# ---------------------------------------------------------------------------
def test_merge_moments_hand_example():
    n, mean, m2 = ex.merge_moments((2, 1.0, 0.0), (2, 3.0, 0.0))
    assert n == 4 and math.isclose(mean, 2.0)
    assert math.isclose(m2, 4.0), "{1,1,3,3} has M2 = 4: the between-group term delta^2 n_a n_b / n"


def test_merge_moments_unequal_counts():
    n, mean, m2 = ex.merge_moments((1, 0.0, 0.0), (3, 4.0, 0.0))
    assert n == 4 and math.isclose(mean, 3.0), "the mean is count-weighted, not the average of means"
    assert math.isclose(m2, 12.0)


def test_merge_moments_matches_direct_computation_per_feature():
    rng = _rng(11)
    a, b = rng.normal(2.0, 3.0, size=(7, 5)), rng.normal(-1.0, 0.5, size=(13, 5))

    def stats(x):
        mu = x.mean(axis=0)
        return x.shape[0], mu, ((x - mu) ** 2).sum(axis=0)

    n, mean, m2 = ex.merge_moments(stats(a), stats(b))
    _, mu_ref, m2_ref = stats(np.vstack([a, b]))
    assert n == 20 and np.allclose(mean, mu_ref, atol=1e-12) and np.allclose(m2, m2_ref, atol=1e-10)


def test_merge_moments_with_empty_group():
    b = (5, np.array([1.0, 2.0]), np.array([3.0, 4.0]))
    n, mean, m2 = ex.merge_moments((0, np.zeros(2), np.zeros(2)), b)
    assert n == 5 and np.allclose(mean, b[1]) and np.allclose(m2, b[2])
    n, mean, m2 = ex.merge_moments(b, (0, np.zeros(2), np.zeros(2)))
    assert n == 5 and np.allclose(mean, b[1]) and np.allclose(m2, b[2])


def test_blocked_mean_var_survives_large_mean():
    x = (1e4 + _rng(12).normal(size=(10_000, 3))).astype(np.float32)
    naive = (x * x).mean(axis=0) - x.mean(axis=0) ** 2  # the float32 one-pass formula
    ref = np.var(x.astype(np.float64), axis=0)
    assert np.abs(naive - ref).max() > 0.1, "test bug: the naive formula should fail here"
    mean, var = ex.blocked_mean_var(x, block=256)
    assert mean.shape == (3,) and var.shape == (3,)
    assert np.allclose(mean, x.astype(np.float64).mean(axis=0), rtol=1e-9)
    assert np.allclose(var, ref, rtol=1e-6), "use per-block two-pass stats and Chan's merge, not E[x^2] - E[x]^2"


def test_blocked_mean_var_two_pass_even_in_float64():
    x = 1e8 + _rng(18).normal(size=(4096, 2))  # float64, |mean| / std = 1e8
    ref = np.var(x, axis=0)
    onepass = (x * x).mean(axis=0) - x.mean(axis=0) ** 2
    assert np.abs(onepass - ref).max() > 0.1, "test bug: one-pass in float64 should fail here"
    _, var = ex.blocked_mean_var(x, block=256)
    assert np.allclose(var, ref, rtol=1e-6), (
        "each block needs the two-pass M2 = sum((x - mean)^2); sum(x^2) - n mean^2 cancels even in float64"
    )


def test_blocked_mean_var_trend_needs_between_block_term():
    x = np.arange(1000, dtype=np.float64)[:, None] * np.array([[1.0, -0.5]])  # a trend: blocks differ in mean
    mean, var = ex.blocked_mean_var(x, block=64)
    assert np.allclose(var, np.var(x, axis=0), rtol=1e-9), "averaging within-block variances misses the trend"
    assert np.allclose(mean, x.mean(axis=0))


def test_blocked_mean_var_biased_and_block_independent():
    x = _rng(13).normal(size=(37, 4))
    results = [ex.blocked_mean_var(x, b) for b in (1, 5, 8, 37, 100)]
    for mean, var in results:
        assert np.allclose(var, x.var(axis=0), rtol=1e-10), "BatchNorm uses the biased variance (divide by N)"
        assert np.allclose(mean, x.mean(axis=0), rtol=1e-10)


# ---------------------------------------------------------------------------
# Exercise 6: warp_transactions and compact_kernel_transactions
# ---------------------------------------------------------------------------
def test_warp_transactions_best_practices_examples():
    addr = 4 * np.arange(32)
    assert ex.warp_transactions(addr) == 4, "32 adjacent floats = 128 bytes = four 32-byte transactions"
    assert ex.warp_transactions(addr + 4) == 5, "misaligned by one float: five segments"
    assert ex.warp_transactions(addr[::-1].copy()) == 4, "permuting threads within the segments changes nothing"
    assert ex.warp_transactions(addr, segment=128) == 1


def test_warp_transactions_strided():
    assert ex.warp_transactions(8 * np.arange(32)) == 8, "stride 2 floats: half of every segment is wasted"
    assert ex.warp_transactions(128 * np.arange(32)) == 32, "stride 32 floats: one transaction per thread"
    assert ex.warp_transactions(np.zeros(32, dtype=np.int64)) == 1, "a broadcast read is one transaction"


def test_warp_transactions_counts_each_warp_separately():
    addr = 4 * np.arange(40)
    assert ex.warp_transactions(addr) == 4 + 1, "40 threads = a full warp (4) plus a partial warp of 8 floats (1)"
    same = np.zeros(64, dtype=np.int64)
    assert ex.warp_transactions(same) == 2, "two warps reading one address still issue one transaction each"
    assert ex.warp_transactions(4 * np.arange(64), warp=16) == 8
    assert ex.warp_transactions(np.array([], dtype=np.int64)) == 0


def test_compact_kernel_contiguous_and_transposed():
    assert ex.compact_kernel_transactions((64, 64), (64, 1)) == (512, 512)
    assert ex.compact_kernel_transactions((64, 64), (1, 64)) == (4096, 512), (
        "reading a transpose: each warp's 32 reads are 256 bytes apart"
    )


def test_compact_kernel_offsets_and_broadcast():
    reads, writes = ex.compact_kernel_transactions((8, 32), (40, 1), offset=1)
    assert writes == 32 and reads == 8 * 5, "each misaligned row of 32 floats spans 5 segments"
    reads, writes = ex.compact_kernel_transactions((4, 64), (0, 1))
    assert (reads, writes) == (32, 32)
    reads, _ = ex.compact_kernel_transactions((128,), (2,), itemsize=2, segment=32)
    assert reads == 16, "half floats at stride 2: 4 bytes per thread"


# ---------------------------------------------------------------------------
# Exercise 7: im2col_view and conv2d_im2col
# ---------------------------------------------------------------------------
def test_im2col_view_is_a_view_with_the_right_windows():
    x = _rng(14).normal(size=(2, 6, 7, 3))
    v = ex.im2col_view(x, 3, 2, stride=1)
    assert v.shape == (2, 4, 6, 3, 2, 3)
    assert np.shares_memory(v, x), "im2col_view must not copy: build it with as_strided"
    for n, i, j, p, q, c in [(0, 0, 0, 0, 0, 0), (1, 3, 5, 2, 1, 2), (0, 2, 1, 1, 0, 1)]:
        assert v[n, i, j, p, q, c] == x[n, i + p, j + q, c]


def test_im2col_view_stride_and_noncontiguous_input():
    x = _rng(15).normal(size=(2, 3, 9, 8)).transpose(0, 2, 3, 1)  # NHWC view of an NCHW array
    v = ex.im2col_view(x, 3, 3, stride=2)
    assert v.shape == (2, 4, 3, 3, 3, 3)
    ref = np.stack([np.stack([x[:, 2 * i:2 * i + 3, 2 * j:2 * j + 3, :] for j in range(3)], 1) for i in range(4)], 1)
    assert np.array_equal(v, ref), "use x.strides (in bytes), whatever they are"


def _torch_conv(x, w, stride, padding):
    out = F.conv2d(torch.from_numpy(x).permute(0, 3, 1, 2), torch.from_numpy(w).permute(3, 2, 0, 1),
                   stride=stride, padding=padding)
    return out.permute(0, 2, 3, 1).numpy()


@pytest.mark.parametrize("k,stride,padding", [(3, 1, 0), (3, 1, 1), (5, 2, 2), (2, 2, 0), (1, 1, 0)])
def test_conv2d_im2col_matches_torch(k, stride, padding):
    rng = _rng(16)
    x, w = rng.normal(size=(2, 9, 8, 3)), rng.normal(size=(k, k, 3, 4))
    got = ex.conv2d_im2col(x, w, stride=stride, padding=padding)
    ref = _torch_conv(x, w, stride, padding)
    assert got.shape == ref.shape, f"output shape {got.shape} != {ref.shape}"
    assert np.allclose(got, ref, atol=1e-10), "cross-correlation (no kernel flip), NHWC in, NHWC out"


def test_conv2d_im2col_rectangular_kernel():
    rng = _rng(17)
    x, w = rng.normal(size=(1, 7, 6, 2)), rng.normal(size=(3, 1, 2, 5))
    assert np.allclose(ex.conv2d_im2col(x, w, padding=1), _torch_conv(x, w, 1, 1), atol=1e-10)


# ---------------------------------------------------------------------------
# Exercise 8: CachingAllocator
# ---------------------------------------------------------------------------
def test_allocator_rounds_and_packs_small_requests():
    a = ex.CachingAllocator()
    b1, b2 = a.malloc(1), a.malloc(513)
    assert (b1.size, b2.size) == (512, 1024), "round up to a multiple of 512, at least 512"
    assert a.allocated_bytes == 1536
    assert a.reserved_bytes == 2 * MiB and a.num_device_mallocs == 1, "small requests share one 2 MiB segment"
    assert b2.addr == b1.addr + 512, "the allocation takes the low end of the block it splits"


def test_allocator_reuses_freed_blocks():
    a = ex.CachingAllocator()
    x = a.malloc(1000)
    addr = x.addr
    a.free(x)
    assert a.allocated_bytes == 0 and a.reserved_bytes == 2 * MiB, "free caches; it does not release"
    y = a.malloc(1000)
    assert y.addr == addr and a.num_device_mallocs == 1, "the next request of that size reuses the cached block"


def test_allocator_fills_a_small_segment_exactly():
    a = ex.CachingAllocator()
    blocks = [a.malloc(512 * 1024) for _ in range(4)]
    assert a.num_device_mallocs == 1, "four 512 KiB blocks fit in one 2 MiB segment"
    assert [b.addr - blocks[0].addr for b in blocks] == [0, 512 * 1024, 1024 * 1024, 1536 * 1024]
    a.malloc(512)
    assert a.num_device_mallocs == 2


def test_allocator_mid_size_request_gets_a_20mib_segment():
    a = ex.CachingAllocator()
    x = a.malloc(3 * MiB)
    assert a.reserved_bytes == 20 * MiB, "requests in (1 MiB, 10 MiB) allocate a 20 MiB segment"
    assert x.size == 3 * MiB and a.allocated_bytes == 3 * MiB, "the 17 MiB remainder is split off"
    y = a.malloc(5 * MiB)
    assert a.num_device_mallocs == 1 and y.addr == x.addr + 3 * MiB, "the next large request reuses the remainder"
    z = a.malloc(800 * 1024)
    assert a.num_device_mallocs == 2 and z.addr >= x.addr + 20 * MiB, "small and large pools never mix"


def test_allocator_large_request_rounds_to_2mib_without_split():
    a = ex.CachingAllocator()
    x = a.malloc(11 * MiB)
    assert a.reserved_bytes == 12 * MiB, ">= 10 MiB: round the segment up to a multiple of 2 MiB"
    assert x.size == 12 * MiB and a.allocated_bytes == 12 * MiB, (
        "a 1 MiB remainder is not > 1 MiB, so the large pool does not split it"
    )


def test_allocator_size_class_boundaries_use_the_rounded_size():
    a = ex.CachingAllocator()
    x, y = a.malloc(1 * MiB), a.malloc(1 * MiB)
    assert a.reserved_bytes == 2 * MiB and a.num_device_mallocs == 1, (
        "exactly 1 MiB is still small (<= SMALL_SIZE): two fill one 2 MiB segment"
    )
    a.malloc(1 * MiB + 1)  # rounds to 1 MiB + 512: large
    assert a.reserved_bytes == 22 * MiB, "just over 1 MiB goes to the large pool and a 20 MiB segment"
    b = ex.CachingAllocator()
    b.malloc(10 * MiB - 100)  # rounds up to exactly 10 MiB, which is not < MIN_LARGE_ALLOC
    assert b.reserved_bytes == 10 * MiB, "round first, then pick the segment size: 10 MiB gets its own 10 MiB"
    b.malloc(10 * MiB - 513)  # rounds to 10 MiB - 512: still < 10 MiB
    assert b.reserved_bytes == 30 * MiB, "just under 10 MiB gets a 20 MiB segment"


def test_allocator_releases_cache_only_when_over_capacity():
    a = ex.CachingAllocator(capacity=100 * MiB)
    s = a.malloc(512)
    a.free(s)
    a.malloc(20 * MiB)
    assert a.num_device_frees == 0 and a.reserved_bytes == 22 * MiB, (
        "under capacity, a miss must not empty the cache (every device free can synchronize)"
    )
    assert a.malloc(512).addr == s.addr, "and the cached small segment is still reused"


def test_allocator_merges_neighbours_and_empty_cache_releases():
    a = ex.CachingAllocator()
    x, y, z = a.malloc(3 * MiB), a.malloc(3 * MiB), a.malloc(3 * MiB)
    a.free(y)
    a.free(x)
    a.empty_cache()
    assert a.reserved_bytes == 20 * MiB and a.num_device_frees == 0, "a segment with a live block stays"
    a.free(z)
    a.empty_cache()
    assert a.reserved_bytes == 0 and a.num_device_frees == 1, "all blocks merged back into one segment"
    assert a.allocated_bytes == 0


def test_allocator_merge_makes_room_for_a_bigger_block():
    a = ex.CachingAllocator()
    x, y, z = a.malloc(4 * MiB), a.malloc(4 * MiB), a.malloc(4 * MiB)
    a.free(x)
    a.free(y)
    w = a.malloc(7 * MiB)
    assert w.addr == x.addr and a.num_device_mallocs == 1, "x and y merged into one 8 MiB free block"


def test_allocator_streams_are_isolated():
    a = ex.CachingAllocator()
    x = a.malloc(4096, stream=0)
    a.free(x)
    y = a.malloc(4096, stream=1)
    assert a.num_device_mallocs == 2 and y.stream == 1, "a block freed on stream 0 is not reused on stream 1"
    a.free(y)
    assert a.malloc(4096, stream=0).addr == x.addr


def test_allocator_best_fit():
    a = ex.CachingAllocator()
    big = a.malloc(8192)
    a.malloc(512)  # spacer, so the two holes cannot merge
    small = a.malloc(4096)
    a.malloc(512)
    a.free(big)
    a.free(small)
    assert a.malloc(3000).addr == small.addr, "best fit: the smallest free block that fits, not the first"
    assert a.malloc(6000).addr == big.addr, "the 1 KiB left of the 4 KiB hole is too small; the 8 KiB hole fits"


def test_allocator_best_fit_tie_goes_to_lower_address():
    a = ex.CachingAllocator()
    p = a.malloc(4096)
    a.malloc(512)
    q = a.malloc(4096)
    a.malloc(512)
    a.free(q)
    a.free(p)
    assert a.malloc(4096).addr == p.addr, "equal sizes: take the lower address"


def test_allocator_double_free_raises():
    a = ex.CachingAllocator()
    x = a.malloc(100)
    a.free(x)
    with pytest.raises(ValueError):
        a.free(x)
    with pytest.raises(ValueError):
        a.malloc(0)


def test_allocator_oom_releases_cache_then_retries():
    a = ex.CachingAllocator(capacity=21 * MiB)
    s = a.malloc(512)
    a.free(s)  # a cached, fully free 2 MiB small segment
    x = a.malloc(20 * MiB)
    assert a.num_device_frees == 1 and a.reserved_bytes == 20 * MiB, (
        "over capacity: release cached segments, then retry"
    )
    with pytest.raises(MemoryError):
        a.malloc(2 * MiB)
    assert a.allocated_bytes == 20 * MiB and x.allocated


def test_allocator_oom_when_cache_is_fragmented():
    a = ex.CachingAllocator(capacity=21 * MiB)
    keep = a.malloc(3 * MiB)  # pins the 20 MiB segment; 17 MiB of it is cached but split
    with pytest.raises(MemoryError):
        a.malloc(18 * MiB)
    assert a.reserved_bytes == 20 * MiB and keep.allocated, "a split segment cannot be released"
    assert a.malloc(17 * MiB).addr == keep.addr + 3 * MiB, "but its free remainder still serves a fit"


def test_allocator_steady_state_training_loop():
    a = ex.CachingAllocator()
    sizes = [4 * MiB, 1000, 300 * 1024, 12 * MiB, 7 * MiB, 2048]
    counts = []
    for _ in range(5):
        live = [a.malloc(s) for s in sizes]
        for b in reversed(live):
            a.free(b)
        counts.append(a.num_device_mallocs)
    assert counts[0] == 3, "iteration 1: one small segment and two 20 MiB segments"
    assert counts == [3] * 5, "after warm-up a training step needs no device malloc at all"
    assert a.reserved_bytes == 42 * MiB and a.allocated_bytes == 0


# ---------------------------------------------------------------------------
# Debug drill D1: debug_strided_view.py
# ---------------------------------------------------------------------------
def _xy():
    xn = np.arange(20, dtype=np.float32).reshape(5, 4)
    yn = np.arange(20, dtype=np.float32).reshape(5, 4) * 10 + 1
    return xn, yn, dbg_view.StridedArray.from_numpy(xn), dbg_view.StridedArray.from_numpy(yn)


def test_debug_strided_view_row_slices():
    xn, yn, x, y = _xy()
    assert np.array_equal((x[2:4] + y[2:4]).numpy(), xn[2:4] + yn[2:4]), "x[2:4] + y[2:4] must use rows 2-3"
    assert np.array_equal((x[1:3] * y[3:5]).numpy(), xn[1:3] * yn[3:5])


def test_debug_strided_view_reductions_and_int_index():
    xn, yn, x, y = _xy()
    assert x[3].sum() == xn[3].sum(), "x[3] is a compact-strided view at offset 12"
    assert x[1:4, 1:3].sum() == xn[1:4, 1:3].sum()
    assert (x[4] + y[0]).numpy().tolist() == (xn[4] + yn[0]).tolist()


def test_debug_strided_view_existing_paths_still_work():
    xn, yn, x, y = _xy()
    assert np.array_equal((x[:, 1:3] + y[:, 1:3]).numpy(), xn[:, 1:3] + yn[:, 1:3])
    assert np.array_equal((x.permute((1, 0)) + y.permute((1, 0))).numpy(), (xn + yn).T)
    assert np.array_equal((x[0:2] + y[2:4]).numpy(), xn[0:2] + yn[2:4])


# ---------------------------------------------------------------------------
# Debug drill D2: debug_module_eval.py
# ---------------------------------------------------------------------------
def _eval_data():
    return np.random.default_rng(1).normal(1.0, 2.0, size=(300, 8)).astype(np.float32)


def test_debug_module_eval_reaches_every_layer():
    model = dbg_eval.make_model()
    model.eval()
    flags = [m.training for m in model.modules]
    assert not any(flags), f"eval() must reach the layers inside Sequential; training flags: {flags}"
    model.train()
    assert all(m.training for m in model.modules), "and train() must switch them back"


def test_debug_module_eval_batch_size_does_not_change_predictions():
    X = _eval_data()
    model = dbg_eval.make_model()
    p100 = dbg_eval.predict(model, X, 100)
    p1 = dbg_eval.predict(model, X, 1)
    assert np.array_equal(p100, p1), "in eval mode, an image's prediction cannot depend on its batch"
    assert np.unique(p1).size > 1, "batch size 1 must not collapse to one class"


def test_debug_module_eval_is_deterministic_and_matches_running_stats():
    X = _eval_data()
    model = dbg_eval.make_model()
    p_a, p_b = dbg_eval.predict(model, X, 64), dbg_eval.predict(model, X, 64)
    assert np.array_equal(p_a, p_b), "two eval passes over the same data must agree (dropout off)"
    lin1, bn, _, _, lin2 = model.modules
    h = np.maximum(bn.weight * (X @ lin1.weight + lin1.bias - bn.running_mean)
                   / np.sqrt(bn.running_var + bn.eps) + bn.bias, 0)
    assert np.array_equal((h @ lin2.weight + lin2.bias).argmax(axis=1), p_a), "eval BN uses the running statistics"
