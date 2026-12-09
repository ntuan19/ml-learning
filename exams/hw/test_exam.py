"""Hardware exam (HW), Part B grader: run `python exams/hw/test_exam.py` for your weighted score.

    python exams/hw/test_exam.py                 # score table, out of 100 (pass mark 80)
    python -m pytest exams/hw -q                 # the raw test results
    python -m pytest exams/hw -q -k b3           # one problem

Don't read this file during the exam: it contains reference implementations. Points per
problem (a problem's score is its points times the mean, over its test functions, of the share
of each function's cases that pass; an unparametrized test is one case):

    B1 view_load_sectors                            16 points   (Weeks H3, H4)
    B2 lru_tile_misses                              18 points   (Weeks H1, H5, H6)
    B3 split_kv_decode, decode_attention_backward   24 points   (Weeks H2, H4, H6)
    B4 hierarchical_allreduce                       22 points   (Week H8)
    B5 best_decode_plan                             20 points   (Weeks H1, H8)

References: brute-force loop implementations written independently of the solutions,
torch softmax attention with autograd, an OrderedDict LRU, closed forms from the notes
(min(4s, 32) sectors, the alpha-beta two-level all-reduce, Week H8's 371 and 561 sequences)
and properties (order invariance, bitwise-identical ranks, conservation, monotonicity).
Every test fails against the blank stubs; see `python check.py --verify exams/hw`.
CPU only; the whole file runs in a few seconds.
"""
import itertools
import math
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for `python exams/hw/test_exam.py`
from mlgrade import load  # noqa: E402

ex = load(__file__, "exam")

POINTS = {"b1": 16, "b2": 18, "b3": 24, "b4": 22, "b5": 20}


# ===========================================================================
# B1 view_load_sectors (16 points)
# ===========================================================================
def _sectors_ref(shape, strides, offset=0, itemsize=4, base=0, warp=32, sector=32):
    """Slow and obviously right: walk the elements one by one."""
    per_warp, addrs = {}, {}
    for t, idx in enumerate(itertools.product(*[range(n) for n in shape])):
        a = base + itemsize * (offset + sum(i * s for i, s in zip(idx, strides)))
        w = t // warp
        per_warp.setdefault(w, set()).update(range(a // sector, (a + itemsize - 1) // sector + 1))
        addrs.setdefault(w, set()).add(a)
    sectors = sum(len(v) for v in per_warp.values())
    req = sum(itemsize * len(v) for v in addrs.values())
    return {"warps": len(per_warp), "sectors": sectors,
            "worst_warp": max((len(v) for v in per_warp.values()), default=0),
            "requested_bytes": req, "efficiency": req / (sector * sectors) if sectors else 1.0}


def _same(out, ref):
    assert {k: out[k] for k in ("warps", "sectors", "worst_warp", "requested_bytes")} == \
        {k: ref[k] for k in ("warps", "sectors", "worst_warp", "requested_bytes")}, (out, ref)
    assert math.isclose(out["efficiency"], ref["efficiency"], rel_tol=1e-12)


def test_b1_contiguous_and_transposed_matrix():
    out = ex.view_load_sectors((32, 32), (32, 1))
    assert out["sectors"] == 128 and out["worst_warp"] == 4 and out["warps"] == 32, "a row per warp: 4 sectors"
    assert out["efficiency"] == 1.0
    tr = ex.view_load_sectors((32, 32), (1, 32))
    assert tr["sectors"] == 1024 and tr["worst_warp"] == 32, "a transposed view puts every lane in its own sector"
    assert math.isclose(tr["efficiency"], 0.125)


@pytest.mark.parametrize("s", [1, 2, 3, 5, 7, 8, 9, 33])
def test_b1_stride_formula(s):
    out = ex.view_load_sectors((32,), (s,))
    assert out["sectors"] == min(4 * s, 32), "a stride-s warp touches min(4s, 32) sectors"
    assert math.isclose(out["efficiency"], 1 / min(s, 8))


def test_b1_matches_bruteforce_on_strided_views():
    # the A4 view: x (4, 6, 8) float32, x.permute(2, 0, 1)[::2, 1:, ::3]
    _same(ex.view_load_sectors((4, 3, 2), (2, 48, 24), offset=48), _sectors_ref((4, 3, 2), (2, 48, 24), 48))
    rng = np.random.default_rng(0)
    for _ in range(12):
        nd = int(rng.integers(1, 4))
        shape = tuple(int(n) for n in rng.integers(1, 9, size=nd))
        strides = tuple(int(s) for s in rng.integers(-9, 17, size=nd))
        offset = sum(max(0, -s) * (n - 1) for n, s in zip(shape, strides)) + int(rng.integers(0, 5))
        itemsize = int(rng.choice([1, 2, 4, 8, 16]))
        base = int(rng.integers(0, 40))
        warp = int(rng.choice([8, 32]))
        args = (shape, strides, offset, itemsize, base, warp)
        _same(ex.view_load_sectors(*args), _sectors_ref(*args))


def test_b1_broadcast_misaligned_and_wide_elements():
    bc = ex.view_load_sectors((64,), (0,))
    assert bc["sectors"] == 2 and bc["requested_bytes"] == 8, "a broadcast element is one sector and 4 bytes per warp"
    assert math.isclose(bc["efficiency"], 4 / 32)
    assert ex.view_load_sectors((32,), (1,), base_addr=4)["sectors"] == 5, "128 bytes from byte 4 touch 5 sectors"
    f4 = ex.view_load_sectors((32,), (1,), itemsize=16)
    assert f4["sectors"] == 16 and f4["efficiency"] == 1.0, "float4 loads: 512 contiguous bytes"
    assert ex.view_load_sectors((32,), (1,), itemsize=16, base_addr=8)["sectors"] == 17
    flip = ex.view_load_sectors((32, 32), (-32, -1), offset=1023)
    assert flip["sectors"] == 128, "a flipped view costs what the forward one does"


def test_b1_edge_cases_and_errors():
    empty = ex.view_load_sectors((0, 5), (5, 1))
    assert empty == {"warps": 0, "sectors": 0, "worst_warp": 0, "requested_bytes": 0, "efficiency": 1.0}
    scalar = ex.view_load_sectors((), (), offset=3)
    assert scalar["warps"] == 1 and scalar["sectors"] == 1
    partial = ex.view_load_sectors((40,), (1,))
    assert partial["warps"] == 2 and partial["sectors"] == 5, "the partial last warp still costs its own sector"
    for bad in [dict(shape=(3,), strides=(1, 1)), dict(shape=(4,), strides=(-1,)),
                dict(shape=(4,), strides=(1,), itemsize=0)]:
        with pytest.raises(ValueError):
            ex.view_load_sectors(**bad)


# ===========================================================================
# B2 lru_tile_misses (18 points)
# ===========================================================================
def _order_ref(m, n, order, g):
    if order == "row":
        return [(pm, pn) for pm in range(m) for pn in range(n)]
    out = []
    for start in range(0, m, g):                                # a group of rows, column by column
        rows = range(start, min(start + g, m))
        out += [(pm, pn) for pn in range(n) for pm in rows]
    return out


def _lru_ref(m, n, k, cap, order="row", g=8):
    cache, misses = OrderedDict(), 0
    for pm, pn in _order_ref(m, n, order, g):
        for kk in range(k):
            for key in (("A", pm, kk), ("B", kk, pn)):
                if key in cache:
                    cache.move_to_end(key)
                else:
                    misses += 1
                    if cap:
                        cache[key] = 1
                        if len(cache) > cap:
                            cache.popitem(last=False)
    return misses


def test_b2_by_hand():
    out = ex.lru_tile_misses(2, 2, 1, capacity=2)
    assert out["order"] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert out["misses"] == 6 and out["accesses"] == 8 and math.isclose(out["hit_rate"], 0.25)


def test_b2_matches_reference_lru():
    rng = np.random.default_rng(1)
    for _ in range(25):
        m, n, k = (int(x) for x in rng.integers(1, 9, size=3))
        cap = int(rng.integers(0, 3 * (m + n) * k // 2 + 2))
        order, g = str(rng.choice(["row", "grouped"])), int(rng.integers(1, 6))
        out = ex.lru_tile_misses(m, n, k, cap, order=order, group_size_m=g)
        assert out["misses"] == _lru_ref(m, n, k, cap, order, g), (m, n, k, cap, order, g)
        assert out["order"] == _order_ref(m, n, order, g), "grouped order: pid_m fastest inside a group"


def test_b2_cache_size_extremes():
    m, n, k = 5, 7, 3
    big = ex.lru_tile_misses(m, n, k, capacity=10**6, order="grouped", group_size_m=2)
    assert big["misses"] == (m + n) * k, "an unbounded cache misses each block once"
    zero = ex.lru_tile_misses(m, n, k, capacity=0)
    assert zero["misses"] == zero["accesses"] == 2 * m * n * k and zero["hit_rate"] == 0.0


def test_b2_grouping_wins_when_the_cache_is_small():
    row = ex.lru_tile_misses(8, 8, 4, capacity=24, order="row")["misses"]
    grp = ex.lru_tile_misses(8, 8, 4, capacity=24, order="grouped", group_size_m=4)["misses"]
    assert grp < row / 2, "a grouped order reuses B blocks before they fall out of a small cache"
    one = ex.lru_tile_misses(6, 4, 2, capacity=5, order="grouped", group_size_m=1)
    assert one["order"] == _order_ref(6, 4, "row", 1), "group_size_m = 1 is row-major order"
    short = ex.lru_tile_misses(5, 3, 2, capacity=7, order="grouped", group_size_m=4)
    assert sorted(short["order"]) == sorted(itertools.product(range(5), range(3))), "the short last group"


def test_b2_rejects_bad_arguments():
    for kw in [dict(capacity=-1), dict(order="col"), dict(group_size_m=0)]:
        args = dict(num_pid_m=2, num_pid_n=2, num_k=2, capacity=4) | kw
        with pytest.raises(ValueError):
            ex.lru_tile_misses(**args)


# ===========================================================================
# B3 split_kv_decode + decode_attention_backward (24 points)
# ===========================================================================
def _attn_data(B=2, H=3, N=13, d=8, dv=5, seed=0, dtype=np.float64, mask_rate=0.3, scale_qk=1.0):
    rng = np.random.default_rng(seed)
    q = (scale_qk * rng.normal(size=(B, H, d))).astype(dtype)
    k = (scale_qk * rng.normal(size=(B, H, N, d))).astype(dtype)
    v = rng.normal(size=(B, H, N, dv)).astype(dtype)
    mask = rng.random((B, N)) > mask_rate
    mask[:, 0] = True
    return q, k, v, mask


def _torch_attn(q, k, v, mask, scale=None):
    q, k, v = (torch.tensor(np.asarray(t, dtype=np.float64), requires_grad=True) for t in (q, k, v))
    scale = 1 / math.sqrt(q.shape[-1]) if scale is None else scale
    s = scale * torch.einsum("bhd,bhnd->bhn", q, k)
    s = s.masked_fill(~torch.tensor(mask)[:, None, :], -torch.inf)
    o = torch.einsum("bhn,bhne->bhe", torch.softmax(s, -1), v)
    return o, torch.logsumexp(s, -1), (q, k, v)


def test_b3_forward_matches_softmax_attention():
    q, k, v, mask = _attn_data()
    o_ref, lse_ref, _ = _torch_attn(q, k, v, mask)
    o, lse = ex.split_kv_decode(q, k, v, n_splits=4, mask=mask)
    assert o.shape == (2, 3, 5) and lse.shape == (2, 3) and o.dtype == np.float64
    assert np.allclose(o, o_ref.detach().numpy(), atol=1e-12), "o differs from softmax(s) @ v"
    assert np.allclose(lse, lse_ref.detach().numpy(), atol=1e-12), "lse must be logsumexp of the valid scores"
    o2, _ = ex.split_kv_decode(q, k, v, n_splits=1, mask=mask, scale=0.3)
    assert np.allclose(o2, _torch_attn(q, k, v, mask, 0.3)[0].detach().numpy(), atol=1e-12), "custom scale"


def test_b3_any_split_gives_the_same_answer():
    q, k, v, mask = _attn_data(N=11, seed=3, dtype=np.float32)
    outs = [ex.split_kv_decode(q, k, v, n_splits=s, mask=mask) for s in (1, 2, 5, 11, 16)]
    assert all(o.dtype == np.float32 and lse.dtype == np.float32 for o, lse in outs)
    for o, lse in outs[1:]:
        assert np.allclose(o, outs[0][0], atol=1e-6) and np.allclose(lse, outs[0][1], atol=1e-5), \
            "the merge must be exact: the split count (even > N, with empty chunks) can't change o"


def test_b3_huge_scores_and_fully_masked_rows():
    q, k, v, mask = _attn_data(N=9, seed=4, scale_qk=60.0)        # scores of order 1e4
    mask[1] = False                                                # sequence 1 sees no key at all
    mask[0, :5] = False                                            # chunk 0 of sequence 0 is empty
    o, lse = ex.split_kv_decode(q, k, v, n_splits=3, mask=mask)
    assert not np.isnan(o).any() and not np.isnan(lse).any(), "never exponentiate an unshifted score"
    assert np.all(o[1] == 0) and np.all(np.isneginf(lse[1])), "no valid key: o = 0 and lse = -inf"
    o_ref, lse_ref, _ = _torch_attn(q[:1], k[:1], v[:1], mask[:1])
    assert np.allclose(o[:1], o_ref.detach().numpy(), atol=1e-9) and np.allclose(lse[:1], lse_ref.detach().numpy())
    with pytest.raises(ValueError):
        ex.split_kv_decode(q, k, v, n_splits=0)


def test_b3_backward_matches_autograd():
    q, k, v, mask = _attn_data(N=10, seed=5)
    o, lse = ex.split_kv_decode(q, k, v, n_splits=3, mask=mask)
    do = np.random.default_rng(6).normal(size=o.shape)
    dq, dk, dv = ex.decode_attention_backward(q, k, v, o, lse, do, mask=mask)
    o_t, _, (qt, kt, vt) = _torch_attn(q, k, v, mask)
    (o_t * torch.tensor(do)).sum().backward()
    for name, mine, ref in (("dq", dq, qt.grad), ("dk", dk, kt.grad), ("dv", dv, vt.grad)):
        assert mine.shape == ref.shape, name
        assert np.allclose(mine, ref.numpy(), atol=1e-10), f"{name} differs from autograd"


def test_b3_backward_properties():
    q, k, v, mask = _attn_data(N=8, seed=7, dtype=np.float32)
    mask[1] = False
    o, lse = ex.split_kv_decode(q, k, v, n_splits=2, mask=mask)
    do = np.random.default_rng(8).normal(size=o.shape).astype(np.float32)
    dq, dk, dv = ex.decode_attention_backward(q, k, v, o, lse, do, mask=mask)
    assert dq.dtype == np.float32 and not any(np.isnan(g).any() for g in (dq, dk, dv))
    assert np.all(dq[1] == 0) and np.all(dk[1] == 0) and np.all(dv[1] == 0), "a row with no keys gets no gradient"
    masked = ~mask[0]
    assert np.all(dk[0][:, masked] == 0) and np.all(dv[0][:, masked] == 0), "masked keys get no gradient"
    assert np.allclose(dv[0].sum(axis=1), do[0], atol=1e-5), "sum_j dV_j = dO because the weights sum to 1"
    assert np.allclose(dk[0].sum(axis=1), 0, atol=1e-5), "sum_j dS_j = 0, so the dK sum vanishes"


# ===========================================================================
# B4 hierarchical_allreduce (22 points)
# ===========================================================================
def _chunk_lens(n, parts):
    return [len(c) for c in np.array_split(np.arange(n), parts)]


def _bytes_ref(n, p, g, item):
    """Independent count: in a ring RS a rank sends every piece except piece (i+1); in an AG
    every piece except piece (i+2) (its owned piece is forwarded, the last one received is not)."""
    N, c = p // g, _chunk_lens(n, g)
    intra, inter = np.zeros(p, dtype=np.int64), np.zeros(p, dtype=np.int64)
    for r in range(p):
        node, j = divmod(r, g)
        if g > 1:
            intra[r] = item * (2 * n - c[(j + 1) % g] - c[(j + 2) % g])
        if N > 1:
            Lc = c[(j + 1) % g]
            sub = _chunk_lens(Lc, N)
            inter[r] = item * (2 * Lc - sub[(node + 1) % N] - sub[(node + 2) % N])
    return intra, inter


def test_b4_integer_sums_are_exact_and_identical_on_every_rank():
    rng = np.random.default_rng(10)
    bufs = [rng.integers(-1000, 1000, size=37) for _ in range(8)]
    copies = [b.copy() for b in bufs]
    outs, stats = ex.hierarchical_allreduce(bufs, gpus_per_node=4)
    total = np.stack(bufs).sum(0)
    assert len(outs) == 8 and all(o.dtype == bufs[0].dtype for o in outs)
    assert all(np.array_equal(o, total) for o in outs), "every rank must end with the full sum"
    assert all(np.array_equal(a, b) for a, b in zip(bufs, copies)), "inputs must not be modified"
    assert all(o is not b for o, b in zip(outs, bufs))


def test_b4_float_ranks_agree_bitwise():
    rng = np.random.default_rng(11)
    bufs = [(rng.normal(size=50) * 10.0 ** rng.integers(-3, 4)).astype(np.float32) for _ in range(12)]
    outs, _ = ex.hierarchical_allreduce(bufs, gpus_per_node=3)
    assert outs[0].dtype == np.float32
    assert np.allclose(outs[0], np.stack(bufs).astype(np.float64).sum(0), rtol=1e-5, atol=1e-3)
    assert all(np.array_equal(o, outs[0]) for o in outs), \
        "an all-reduce must give bitwise-identical results on every rank (all-gather copies, never re-adds)"


@pytest.mark.parametrize("n,p,g", [(256, 16, 4), (37, 8, 4), (10, 6, 2), (5, 8, 4), (21, 4, 1), (19, 4, 4)])
def test_b4_bytes_sent_per_rank(n, p, g):
    bufs = [np.ones(n, dtype=np.float64) * r for r in range(p)]
    outs, stats = ex.hierarchical_allreduce(bufs, gpus_per_node=g)
    intra, inter = _bytes_ref(n, p, g, 8)
    assert np.array_equal(stats["bytes_intra"], intra), "intra-node bytes per rank"
    assert np.array_equal(stats["bytes_inter"], inter), "inter-node bytes per rank"
    assert np.allclose(outs[-1], sum(range(p)))
    if n % p == 0:
        assert np.all(intra == 2 * (g - 1) / g * n * 8) and np.all(inter == 2 * (p // g - 1) / (p // g) * n / g * 8), \
            "divisible sizes: the notes' 2(g-1)/g n and 2(N-1)/N n/g"


def test_b4_time_matches_the_alpha_beta_formula():
    n, p, g = 4096, 16, 4
    N, item = p // g, 4
    a1, b1, a2, b2 = 2e-6, 1 / 450e9, 8e-6, 1 / 50e9
    bufs = [np.zeros(n, dtype=np.float32) for _ in range(p)]
    _, st = ex.hierarchical_allreduce(bufs, g, a1, b1, a2, b2)
    nb = n * item
    ref = 2 * ((g - 1) * a1 + (g - 1) / g * nb * b1) + 2 * (N - 1) * a2 + 2 * (N - 1) / N * nb / g * b2
    assert math.isclose(st["time"], ref, rel_tol=1e-12), "notes §2: two-level all-reduce time"
    # uneven: every step pays for the largest message of the step
    n, p, g = 10, 6, 2
    _, st = ex.hierarchical_allreduce([np.zeros(n) for _ in range(p)], g, a1, b1, a2, b2)
    c = max(_chunk_lens(n, g)) * 8
    sub = max(max(_chunk_lens(L, p // g)) for L in _chunk_lens(n, g)) * 8
    ref = 2 * (g - 1) * (a1 + c * b1) + 2 * (p // g - 1) * (a2 + sub * b2)
    assert math.isclose(st["time"], ref, rel_tol=1e-12)
    _, one = ex.hierarchical_allreduce([np.zeros(3)], 1, a1, b1, a2, b2)
    assert one["time"] == 0.0, "one rank: nothing to send"


def test_b4_rejects_bad_layouts():
    with pytest.raises(ValueError):
        ex.hierarchical_allreduce([np.zeros(4)] * 6, gpus_per_node=4)
    with pytest.raises(ValueError):
        ex.hierarchical_allreduce([np.zeros(4), np.zeros(5)], gpus_per_node=1)
    with pytest.raises(ValueError):
        ex.hierarchical_allreduce([], gpus_per_node=1)


# ===========================================================================
# B5 best_decode_plan (20 points)
# ===========================================================================
LLAMA70 = dict(params=70.6e9, n_layers=80, d_model=8192, n_kv_heads=8, head_dim=128, weight_bytes=2, kv_bytes=2)
H100 = dict(hbm_bytes=80e9, hbm_bw=3.35e12, flops=989e12, link_bw=450e9, ar_alpha=5e-6)


def _plan_ref(model, chip, n_chips, context, slo, tps=None):
    """Linear scan over every batch: slow and obviously right."""
    if tps is None:
        tps = [t for t in (1, 2, 4, 8, 16, 32, 64) if t <= n_chips and n_chips % t == 0]
    best = None
    for tp in tps:
        w = model["params"] * model["weight_bytes"] / tp
        kvt = 2 * model["n_layers"] * max(1, -(-model["n_kv_heads"] // tp)) * model["head_dim"] * model["kv_bytes"]
        bmem = int((chip["hbm_bytes"] - w) // (context * kvt)) if chip["hbm_bytes"] > w else 0
        for b in range(bmem, 0, -1):
            tm = (w + b * context * kvt) / chip["hbm_bw"]
            tc = 2 * model["params"] * b / (tp * chip["flops"])
            com = 0 if tp == 1 else 2 * model["n_layers"] * (chip["ar_alpha"] + 2 * (tp - 1) / tp * b * model["d_model"] * 2 / chip["link_bw"])
            t = max(tm, tc) + com
            if t <= slo:
                tps_ = (n_chips // tp) * b / t
                if best is None or tps_ > best[4] * (1 + 1e-12):
                    best = (tp, n_chips // tp, b, t, tps_)
                break
    return best


def _check(out, ref):
    assert (out is None) == (ref is None)
    if ref is not None:
        assert (out["tp"], out["replicas"], out["batch"]) == ref[:3], (out, ref)
        assert math.isclose(out["step_s"], ref[3], rel_tol=1e-12) and math.isclose(out["tokens_per_s"], ref[4], rel_tol=1e-12)


def test_b5_week_h8_numbers():
    big = ex.best_decode_plan(LLAMA70, H100, 8, 4096, slo_s=1.0, tp_options=[8])
    assert big["batch"] == 371 and big["replicas"] == 1, "Week H8: 371 sequences of 4K fit at TP=8"
    one = ex.best_decode_plan(LLAMA70, H100, 8, 4096, slo_s=6.14e-3, tp_options=[8])
    assert one["batch"] == 1 and round(one["step_s"] * 1e3, 2) == 6.13, "5.32 ms of HBM + 0.81 ms of all-reduce"
    trn = dict(H100, hbm_bytes=96 * 2**30)
    rep = ex.best_decode_plan(LLAMA70, trn, 16, 4096, slo_s=1.0, tp_options=[16])
    assert rep["batch"] == 561 and rep["kv_replication"] == 2.0, "TP=16 replicates the 8 KV heads twice"


def test_b5_matches_reference_search():
    rng = np.random.default_rng(12)
    for _ in range(10):
        model = dict(params=float(rng.uniform(1e9, 4e10)), n_layers=int(rng.integers(16, 64)),
                     d_model=int(rng.choice([2048, 4096, 8192])), n_kv_heads=int(rng.choice([1, 4, 8])),
                     head_dim=128, weight_bytes=int(rng.choice([1, 2])), kv_bytes=int(rng.choice([1, 2])))
        n_chips = int(rng.choice([1, 2, 4, 6, 8]))
        context = int(rng.choice([2048, 8192, 32768]))
        slo = float(rng.uniform(5e-3, 60e-3))
        _check(ex.best_decode_plan(model, H100, n_chips, context, slo), _plan_ref(model, H100, n_chips, context, slo))


def test_b5_tight_slo_and_infeasible_cases():
    assert ex.best_decode_plan(LLAMA70, H100, 8, 4096, slo_s=1e-3) is None, "no layout decodes 70B in 1 ms"
    assert ex.best_decode_plan(LLAMA70, H100, 1, 4096, slo_s=1.0) is None, "141 GB of weights don't fit one chip"
    out = ex.best_decode_plan(LLAMA70, H100, 8, 4096, slo_s=20e-3)
    _check(out, _plan_ref(LLAMA70, H100, 8, 4096, 20e-3))
    odd = ex.best_decode_plan(LLAMA70, H100, 12, 4096, slo_s=30e-3)
    assert odd["tp"] == 4 and odd == ex.best_decode_plan(LLAMA70, H100, 12, 4096, 30e-3, tp_options=[1, 2, 4]), \
        "default candidates are the powers of two that divide n_chips"
    with pytest.raises(ValueError):
        ex.best_decode_plan(LLAMA70, H100, 8, 4096, slo_s=1.0, tp_options=[16])


def test_b5_kv_heads_round_up_and_ties_go_to_the_smaller_tp():
    model = dict(LLAMA70, params=8e9, n_layers=32, d_model=4096)
    for tps in ([3], [6]):                                         # 8 KV heads over 3 or 6 chips
        out = ex.best_decode_plan(model, H100, 6, 8192, slo_s=50e-3, tp_options=tps)
        _check(out, _plan_ref(model, H100, 6, 8192, 50e-3, tps))   # ceil(8/3) = 3, ceil(8/6) = 2 heads
        assert out["kv_replication"] == 1.0, "max(1, tp / n_kv_heads): no replication below 8 chips"
    # compute-bound and free communication: every tp gives n_chips * flops / (2 * params) tokens/s
    flat = dict(H100, hbm_bw=1e30, flops=1e12, link_bw=1e30, ar_alpha=0.0)
    small = dict(model, params=1e9, n_layers=16)
    for tps in ([2, 1], [1, 2], [4, 2, 1]):
        out = ex.best_decode_plan(small, flat, 4, 1024, slo_s=1e9, tp_options=tps)
        assert out["tp"] == 1, "a tie (within a relative 1e-12) goes to the smaller tp"


def test_b5_default_candidates_skip_non_divisors():
    huge = dict(LLAMA70, params=300e9, n_layers=96)                 # 600 GB of weights: only tp = 8 fits
    assert ex.best_decode_plan(huge, H100, 8, 4096, slo_s=1.0)["tp"] == 8
    assert ex.best_decode_plan(huge, H100, 12, 4096, slo_s=1.0) is None, \
        "8 does not divide 12, so tp = 8 is not a default candidate on 12 chips"


def _with_deadline(fn, seconds):
    """Run fn() in a daemon thread so a linear scan over ~1e9 batches fails the test
    instead of hanging the grader."""
    box = {}

    def run():
        try:
            box["out"] = fn()
        except BaseException as e:                                  # re-raised below
            box["err"] = e

    th = threading.Thread(target=run, daemon=True)
    t0 = time.perf_counter()
    th.start()
    th.join(seconds)
    assert not th.is_alive(), \
        f"no answer within {seconds} s: b_mem is ~2.5e9 here, search by bisection, not one batch at a time"
    if "err" in box:
        raise box["err"]
    return box["out"], time.perf_counter() - t0


def test_b5_huge_batches_need_bisection():
    tiny = dict(params=1e7, n_layers=2, d_model=256, n_kv_heads=1, head_dim=8, weight_bytes=2, kv_bytes=1)
    lim, _ = _with_deadline(lambda: ex.best_decode_plan(tiny, H100, 1, 1, slo_s=1e-3), 2.0)
    out, dt = _with_deadline(lambda: ex.best_decode_plan(tiny, H100, 1, 1, slo_s=100.0), 2.0)
    assert dt < 1.0, "b_mem is ~2.5e9 here: search by bisection, not one batch at a time"
    w = 2e7
    assert out["batch"] == int((80e9 - w) // 32), "with a loose SLO the batch is the memory limit"
    b = lim["batch"]
    step = lambda b: max((w + 32 * b) / 3.35e12, 2e7 * b / 989e12)
    assert step(b) <= 1e-3 < step(b + 1), "the largest batch that meets the SLO"


# ===========================================================================
# Weighted score: python exams/hw/test_exam.py
# ===========================================================================
if __name__ == "__main__":
    # Each test function counts once; a parametrized test counts the share of its cases
    # that pass, so a problem's score is its points times the mean over its test functions.
    cases = {}                                                         # test name -> [passed, ran]

    class _Tally:
        def pytest_runtest_logreport(self, report):
            name = report.nodeid.split("::")[-1].split("[")[0]         # test_b1_stride_formula[3] -> test_b1_stride_formula
            if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
                c = cases.setdefault(name, [0, 0])
                c[1] += 1
                c[0] += report.outcome == "passed"

    pytest.main([__file__, "-q", "-p", "no:cacheprovider"], plugins=[_Tally()])
    total = 0.0
    print(f"\n{'problem':<8} {'tests':>7} {'points':>8}")
    for key, pts in POINTS.items():
        shares = [p / r for name, (p, r) in cases.items() if name.split("_")[1] == key]   # test_b3_... -> b3
        score = pts * sum(shares) / len(shares) if shares else 0.0
        total += score
        print(f"{key.upper():<8} {sum(shares):>5.2f}/{len(shares):<3} {score:>5.1f}/{pts}")
    print(f"Part B: {total:.1f}/100  {'PASS' if total >= 80 else 'FAIL'} (pass mark 80)")
