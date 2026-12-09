"""Tests for Week H8: run `pytest weeks/h8 -q`, or one exercise with `-k <name>`.

References used: closed-form alpha-beta costs worked by hand, the formulas of
Korthikanti et al. 2022 Table 2, PyTorch's own cross_entropy / kl_div /
autograd in float64, dense matrix products, and a replay of your ring log.
Exercises 9 and 10 run one thread per rank with an in-process all-reduce, so
nothing opens a socket. Every test fails against the blank stubs and the
buggy debug files; see `python check.py --verify weeks/h8`.
"""
import math
import threading

import pytest
import torch
import torch.nn.functional as F

from mlgrade import load

ex = load(__file__)
dbg_attn = load(__file__, "debug_tp_attention")
dbg_sparse = load(__file__, "debug_sparse_finetune")


# ---------------------------------------------------------------------------
# An in-process tensor-parallel group: one thread per rank
# ---------------------------------------------------------------------------
class ThreadGroup:
    """Runs fn(rank, all_reduce) on `world` threads; all_reduce(t, op="sum"|"max")
    blocks until every rank has called it, then returns the reduced tensor.
    Records, per rank, the number of calls and of elements sent."""

    def __init__(self, world: int):
        self.world = world
        self.barrier = threading.Barrier(world, timeout=20)
        self.slots = [None] * world
        self.calls = [0] * world
        self.elems = [0] * world

    def _all_reduce_for(self, rank):
        def all_reduce(t, op="sum"):
            assert op in ("sum", "max"), f"unknown op {op!r}"
            self.calls[rank] += 1
            self.elems[rank] += t.numel()
            self.slots[rank] = (t.detach().clone(), op)
            self.barrier.wait()
            ops = {o for _, o in self.slots}
            assert len(ops) == 1, "ranks called all_reduce with different ops in the same call"
            stacked = torch.stack([x for x, _ in self.slots])
            out = stacked.sum(0) if op == "sum" else stacked.max(0).values
            self.barrier.wait()
            return out
        return all_reduce

    def run(self, fn):
        results, errors = [None] * self.world, []

        def target(r):
            try:
                results[r] = fn(r, self._all_reduce_for(r))
            except BaseException as e:  # surface errors from worker threads
                errors.append(e)
                self.barrier.abort()

        threads = [threading.Thread(target=target, args=(r,)) for r in range(self.world)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        return results


def _g(seed=0):
    return torch.Generator().manual_seed(seed)


# ---------------------------------------------------------------------------
# Exercise 1: allreduce_time, hierarchical_allreduce_time
# ---------------------------------------------------------------------------
def test_allreduce_time_ring_bandwidth_term_hand_example():
    # 1 GB over 8 chips at 450 GB/s per direction: 2 * 7/8 * 1e9 / 450e9 = 3.889 ms
    t = ex.allreduce_time(1e9, 8, 0.0, 1 / 450e9, "ring")
    assert math.isclose(t, 2 * 7 / 8 * 1e9 / 450e9, rel_tol=1e-12), "ring moves 2(p-1)/p * n bytes per rank"
    assert math.isclose(t * 1e3, 3.889, rel_tol=1e-3)


def test_allreduce_time_latency_terms_per_algorithm():
    a = 1e-5
    assert math.isclose(ex.allreduce_time(1e6, 8, a, 0.0, "ring"), 14 * a), "ring: 2(p-1) messages"
    assert math.isclose(ex.allreduce_time(1e6, 8, a, 0.0, "rhd"), 6 * a), "halving-doubling: 2 log2 p messages"
    assert math.isclose(ex.allreduce_time(1e6, 8, a, 0.0, "doubling"), 3 * a), "doubling: log2 p messages"


def test_allreduce_time_bandwidth_terms_per_algorithm():
    n, b = 1e8, 1e-10
    ring = ex.allreduce_time(n, 8, 0.0, b, "ring")
    rhd = ex.allreduce_time(n, 8, 0.0, b, "rhd")
    dbl = ex.allreduce_time(n, 8, 0.0, b, "doubling")
    assert math.isclose(ring, 1.75 * n * b) and math.isclose(rhd, ring), "ring and rhd are bandwidth-optimal"
    assert math.isclose(dbl, 3 * n * b), "doubling sends the whole buffer log2 p times"


def test_allreduce_time_edge_cases_and_crossover():
    for algo in ("ring", "rhd", "doubling"):
        assert ex.allreduce_time(1e9, 1, 1e-5, 1e-9, algo) == 0.0, "one rank has nothing to do"
    assert ex.allreduce_time(1e6, 6, 1e-5, 1e-9, "ring") > 0  # ring works for any p
    with pytest.raises(ValueError):
        ex.allreduce_time(1e6, 6, 1e-5, 1e-9, "rhd")
    with pytest.raises(ValueError):  # recursive doubling pairs r with r XOR 2^k: also needs a power of two
        ex.allreduce_time(1e6, 6, 1e-5, 1e-9, "doubling")
    with pytest.raises(ValueError):
        ex.allreduce_time(1e6, 0, 1e-5, 1e-9, "ring")
    with pytest.raises(ValueError):
        ex.allreduce_time(1e6, 8, 1e-5, 1e-9, "butterfly")
    a, b = 5e-6, 1 / 50e9
    small = {k: ex.allreduce_time(1e3, 64, a, b, k) for k in ("ring", "doubling")}
    big = {k: ex.allreduce_time(1e9, 64, a, b, k) for k in ("ring", "doubling")}
    assert small["doubling"] < small["ring"], "small messages: fewest steps wins"
    assert big["ring"] < big["doubling"], "large messages: bandwidth-optimal wins"


def test_hierarchical_allreduce_reduces_to_flat_ring_and_hand_example():
    intra, inter = (2e-6, 1 / 450e9), (8e-6, 1 / 50e9)
    n = 3e8
    one_node = ex.hierarchical_allreduce_time(n, 1, 8, intra, inter)
    assert math.isclose(one_node, ex.allreduce_time(n, 8, *intra)), "one node: just a ring inside it"
    one_gpu = ex.hierarchical_allreduce_time(n, 16, 1, intra, inter)
    assert math.isclose(one_gpu, ex.allreduce_time(n, 16, *inter)), "one GPU per node: a ring across nodes"
    t = ex.hierarchical_allreduce_time(1e9, 16, 8, (0.0, 1 / 450e9), (0.0, 1 / 50e9))
    want = 2 * (7 / 8 * 1e9 / 450e9) + 2 * 15 / 16 * (1e9 / 8) / 50e9
    assert math.isclose(t, want, rel_tol=1e-12), "inter-node stage reduces only n/g bytes per GPU"


# ---------------------------------------------------------------------------
# Exercise 2: fusion_buckets, fused_allreduce_time
# ---------------------------------------------------------------------------
def test_fusion_buckets_hand_example_and_exact_fit():
    assert ex.fusion_buckets([3, 3, 3, 5, 1], 6) == [[0, 1], [2], [3, 4]]
    assert ex.fusion_buckets([2, 2, 2], 6) == [[0, 1, 2]], "a bucket may fill the buffer exactly"
    assert ex.fusion_buckets([], 64) == []


def test_fusion_buckets_keeps_ready_order_and_isolates_large_tensors():
    assert ex.fusion_buckets([1, 10, 1, 1], 4) == [[0], [1], [2, 3]], "never reorder; big tensors go alone"
    assert ex.fusion_buckets([5, 5, 5], 0) == [[0], [1], [2]], "a zero buffer disables fusion"
    sizes = [7, 1, 9, 2, 2, 30, 4]
    flat = [i for b in ex.fusion_buckets(sizes, 12) for i in b]
    assert flat == list(range(len(sizes))), "buckets must cover every tensor once, in order"


def test_fusion_buckets_split_on_dtype_change():
    got = ex.fusion_buckets([1, 1, 1, 1], 100, dtypes=["f32", "f32", "f16", "f32"])
    assert got == [[0, 1], [2], [3]], "a fusion buffer holds one dtype (Horovod section 7, step 1)"


def test_fused_allreduce_time_counts_one_latency_per_bucket():
    sizes = [1000] * 100
    p, a, b = 8, 1e-5, 1e-9
    unfused = ex.fused_allreduce_time(sizes, 0, p, a, b)
    fused = ex.fused_allreduce_time(sizes, 10_000, p, a, b)
    bw = 2 * (p - 1) / p * sum(sizes) * b
    assert math.isclose(unfused, 100 * 2 * (p - 1) * a + bw), "unfused: one ring per tensor"
    assert math.isclose(fused, 10 * 2 * (p - 1) * a + bw), "fused: one ring per bucket, same bytes"
    assert fused < unfused / 5


# ---------------------------------------------------------------------------
# Exercise 3: activation_memory_per_layer
# ---------------------------------------------------------------------------
GPT3 = dict(s=2048, b=1, h=12288, a=96)  # GPT-3 175B shapes (Korthikanti et al. 2022, Table 3)


def test_activation_memory_no_parallelism_is_eq1():
    s, b, h, a = 2048, 1, 12288, 96
    want = s * b * h * (34 + 5 * a * s / h)
    assert math.isclose(ex.activation_memory_per_layer(**GPT3), want), "eq. (1): sbh(34 + 5as/h)"
    assert math.isclose(want / 2**30, 2.6719, rel_tol=1e-4)


def test_activation_memory_tensor_parallel_without_sp_keeps_10sbh():
    s, b, h, a, t = 2048, 1, 12288, 96, 8
    got = ex.activation_memory_per_layer(**GPT3, t=t)
    want = s * b * h * (10 + 24 / t + 5 * a * s / (h * t))
    assert math.isclose(got, want), "TP alone leaves layer norms, dropouts and inputs (10sbh) replicated"


def test_activation_memory_sequence_parallel_and_selective():
    s, b, h, a, t = 2048, 1, 12288, 96, 8
    sbh = s * b * h
    sp = ex.activation_memory_per_layer(**GPT3, t=t, sp=True)
    assert math.isclose(sp, sbh / t * (34 + 5 * a * s / h)), "TP + SP divides eq. (1) by t"
    sel = ex.activation_memory_per_layer(**GPT3, t=t, recompute="selective")
    assert math.isclose(sel, sbh * (10 + 24 / t)), "selective recompute drops the 5as/h attention term"
    both = ex.activation_memory_per_layer(**GPT3, t=t, sp=True, recompute="selective")
    assert math.isclose(both, sbh * 34 / t)
    full = ex.activation_memory_per_layer(**GPT3, t=t, sp=True, recompute="full")
    assert math.isclose(full, 2 * sbh), "full recompute stores only the 2sbh layer input"
    with pytest.raises(ValueError):
        ex.activation_memory_per_layer(**GPT3, recompute="some")


# ---------------------------------------------------------------------------
# Exercise 4: distillation_loss
# ---------------------------------------------------------------------------
def _kd_reference(s, t, y, T, alpha):
    kl = F.kl_div(F.log_softmax(s / T, -1), F.log_softmax(t / T, -1), log_target=True, reduction="batchmean")
    return alpha * T * T * kl + (1 - alpha) * F.cross_entropy(s, y)


def test_distillation_loss_matches_reference():
    g = _g(1)
    s, t = torch.randn(16, 10, generator=g, dtype=torch.float64), torch.randn(16, 10, generator=g, dtype=torch.float64)
    y = torch.randint(0, 10, (16,), generator=g)
    for T, alpha in ((1.0, 0.5), (4.0, 0.9), (2.0, 1.0)):
        got = ex.distillation_loss(s, t, y, T=T, alpha=alpha)
        assert got.dim() == 0
        assert torch.allclose(got, _kd_reference(s, t, y, T, alpha), atol=1e-10), \
            "alpha * T^2 * KL(teacher || student) at temperature T, batch mean"


def test_distillation_hard_term_uses_temperature_one():
    g = _g(2)
    s, t = torch.randn(8, 5, generator=g, dtype=torch.float64), torch.randn(8, 5, generator=g, dtype=torch.float64)
    y = torch.randint(0, 5, (8,), generator=g)
    got = ex.distillation_loss(s, t, y, T=5.0, alpha=0.0)
    assert torch.allclose(got, F.cross_entropy(s, y), atol=1e-12), "the label term is plain cross-entropy at T = 1"


def test_distillation_kl_direction_is_teacher_first():
    s = torch.tensor([[4.0, 0.0, 0.0]], dtype=torch.float64)
    t = torch.tensor([[0.0, 2.0, 2.0]], dtype=torch.float64)
    y = torch.tensor([0])
    got = ex.distillation_loss(s, t, y, T=1.0, alpha=1.0)
    pt, ps = F.softmax(t, -1), F.softmax(s, -1)
    fwd = (pt * (pt.log() - ps.log())).sum()
    rev = (ps * (ps.log() - pt.log())).sum()
    assert not torch.isclose(fwd, rev)
    assert torch.isclose(got, fwd, atol=1e-10), "use KL(p_teacher || p_student), not the reverse"


def test_distillation_t_squared_keeps_gradient_scale():
    g = _g(3)
    s0 = torch.randn(32, 20, generator=g, dtype=torch.float64)
    t = torch.randn(32, 20, generator=g, dtype=torch.float64)
    y = torch.randint(0, 20, (32,), generator=g)
    norms = []
    for T in (8.0, 16.0):
        s = s0.clone().requires_grad_()
        ex.distillation_loss(s, t, y, T=T, alpha=1.0).backward()
        norms.append(s.grad.norm().item())
    assert abs(norms[0] / norms[1] - 1) < 0.05, "soft-target gradients scale as 1/T^2; multiply by T^2"


def test_distillation_teacher_gets_no_gradient_and_zero_at_match():
    g = _g(4)
    t = torch.randn(4, 6, generator=g, dtype=torch.float64, requires_grad=True)
    s = t.detach().clone().requires_grad_()
    y = torch.randint(0, 6, (4,), generator=g)
    loss = ex.distillation_loss(s, t, y, T=3.0, alpha=1.0)
    loss.backward()
    assert abs(loss.item()) < 1e-12 and s.grad.abs().max() < 1e-12, "identical logits: zero loss and gradient"
    s2 = torch.randn(4, 6, generator=g, dtype=torch.float64, requires_grad=True)
    t2 = torch.randn(4, 6, generator=g, dtype=torch.float64, requires_grad=True)
    ex.distillation_loss(s2, t2, y, T=3.0, alpha=0.7).backward()
    assert s2.grad is not None and s2.grad.abs().max() > 0
    assert t2.grad is None or t2.grad.abs().max() == 0, "the teacher is a fixed target: detach it"


def test_distillation_stable_for_huge_logits():
    g = _g(5)
    s = 1e4 * torch.randn(4, 8, generator=g)
    t = 1e4 * torch.randn(4, 8, generator=g)
    y = torch.randint(0, 8, (4,), generator=g)
    got = ex.distillation_loss(s, t, y, T=2.0, alpha=0.5)
    assert torch.isfinite(got), "use log_softmax, not log(softmax)"
    assert torch.allclose(got.double(), _kd_reference(s.double(), t.double(), y, 2.0, 0.5), rtol=1e-4)


# ---------------------------------------------------------------------------
# Exercise 5: nm_prune_mask, compress_nm, nm_sparse_linear
# ---------------------------------------------------------------------------
def test_nm_prune_mask_keeps_the_n_largest_per_group():
    W = torch.randn(6, 16, generator=_g(6))
    mask = ex.nm_prune_mask(W)
    assert mask.dtype == torch.bool and mask.shape == W.shape
    groups = mask.reshape(6, 4, 4)
    assert (groups.sum(-1) == 2).all(), "exactly 2 of every 4"
    mags = W.abs().reshape(6, 4, 4)
    kept_min = torch.where(groups, mags, torch.inf).min(-1).values
    dropped_max = torch.where(groups, -torch.inf, mags).max(-1).values
    assert (kept_min > dropped_max).all(), "keep the largest magnitudes in each group"


def test_nm_prune_mask_groups_along_the_input_dimension():
    W = torch.tensor([[1.0, 2.0, 3.0, 4.0, -8.0, 7.0, 0.5, 0.1]])
    want = torch.tensor([[False, False, True, True, True, True, False, False]])
    assert torch.equal(ex.nm_prune_mask(W), want), "groups are consecutive entries along the last dim"
    W2 = torch.randn(8, 12, generator=_g(7))
    assert (ex.nm_prune_mask(W2).reshape(8, 3, 4).sum(-1) == 2).all()
    with pytest.raises(ValueError):
        ex.nm_prune_mask(torch.randn(4, 6))


def test_nm_prune_mask_uses_scores_and_other_patterns():
    W = torch.randn(4, 8, generator=_g(8))
    act_norm = torch.tensor([10.0, 0.1, 0.1, 10.0, 0.1, 10.0, 10.0, 0.1])
    scores = W.abs() * act_norm  # Wanda-style |W| * ||x||
    mask = ex.nm_prune_mask(W, scores=scores)
    assert torch.equal(mask, ex.nm_prune_mask(scores)), "rank by the scores when given"
    m48 = ex.nm_prune_mask(W, n=4, m=8)
    assert (m48.sum(-1) == 4).all(), "4:8 keeps 4 of every 8"


def test_compress_nm_matches_the_paper_example():
    W = torch.tensor([[1.0, 0.0, 0.0, 2.0, 0.0, 3.0, 4.0, 0.0]])
    vals, idx = ex.compress_nm(W)
    assert vals.shape == (1, 4) and idx.shape == (1, 4)
    assert torch.equal(vals, torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
    assert idx.dtype == torch.int8, "2-bit positions fit in int8"
    assert idx.tolist() == [[0, 3, 1, 2]], "metadata is the position inside each group, ascending"


def test_compress_nm_roundtrip_and_sparse_groups():
    W = torch.randn(8, 16, generator=_g(9))
    W[0, :4] = torch.tensor([0.0, 0.0, 0.0, 5.0])  # more zeros than needed
    vals, idx = ex.compress_nm(W)
    assert vals.shape == (8, 8)
    pos = idx.long().reshape(8, 4, 2)
    assert (pos[..., 0] < pos[..., 1]).all(), "positions are distinct and ascending in every group"
    dense = torch.zeros(8, 4, 4).scatter(-1, pos, vals.reshape(8, 4, 2)).reshape(8, 16)
    assert torch.equal(dense, W * ex.nm_prune_mask(W)), "decompressing gives the 2:4-pruned weight"


def test_nm_sparse_linear_matches_dense_product():
    W = torch.randn(12, 32, generator=_g(10), dtype=torch.float64)
    x = torch.randn(5, 32, generator=_g(11), dtype=torch.float64)
    vals, idx = ex.compress_nm(W)
    y = ex.nm_sparse_linear(x, vals, idx)
    assert y.shape == (5, 12)
    assert torch.allclose(y, x @ (W * ex.nm_prune_mask(W)).T, atol=1e-12)
    v48, i48 = ex.compress_nm(W, n=4, m=8)
    assert torch.allclose(ex.nm_sparse_linear(x, v48, i48, n=4, m=8),
                          x @ (W * ex.nm_prune_mask(W, n=4, m=8)).T, atol=1e-12)


# ---------------------------------------------------------------------------
# Exercise 6: tp_decode_step
# ---------------------------------------------------------------------------
LLAMA70 = dict(n_layers=80, d_model=8192, n_heads=64, n_kv_heads=8, head_dim=128, params=70.6e9)
H100 = dict(hbm_bytes=80e9, hbm_bw=3.35e12, flops=989e12, link_bw=450e9)


def test_tp_decode_weights_and_kv_sharding():
    r8 = ex.tp_decode_step(LLAMA70, H100, tp=8, batch=1, context=4096, ar_latency=5e-6)
    assert math.isclose(r8["weight_bytes_per_chip"], 70.6e9 * 2 / 8)
    assert r8["kv_bytes_per_token_per_chip"] == 2 * 80 * 1 * 128 * 2, "8 KV heads over 8 chips: 1 per chip"
    r4 = ex.tp_decode_step(LLAMA70, H100, tp=4, batch=3, context=1000, ar_latency=5e-6)
    assert r4["kv_bytes_per_token_per_chip"] == 2 * 80 * 2 * 128 * 2
    assert r4["kv_bytes_per_chip"] == 3 * 1000 * 2 * 80 * 2 * 128 * 2


def test_tp_decode_kv_is_replicated_beyond_kv_heads():
    trn2 = dict(hbm_bytes=96 * 2**30, hbm_bw=2.9e12, flops=667e12, link_bw=640e9)
    r16 = ex.tp_decode_step(LLAMA70, trn2, tp=16, batch=1, context=4096, ar_latency=1e-5)
    r8 = ex.tp_decode_step(LLAMA70, trn2, tp=8, batch=1, context=4096, ar_latency=1e-5)
    assert r16["kv_bytes_per_token_per_chip"] == r8["kv_bytes_per_token_per_chip"] == 40960, \
        "past n_kv_heads each chip still holds one whole KV head"
    with pytest.raises(ValueError):
        ex.tp_decode_step(LLAMA70, trn2, tp=3, batch=1, context=4096, ar_latency=1e-5)
    with pytest.raises(ValueError):
        ex.tp_decode_step(dict(LLAMA70, n_kv_heads=6, n_heads=48), trn2, tp=4, batch=1, context=8, ar_latency=0)


def test_tp_decode_capacity_and_fits():
    r = ex.tp_decode_step(LLAMA70, H100, tp=8, batch=372, context=4096, ar_latency=5e-6)
    per_seq = 4096 * 40960
    assert r["max_batch"] == int((80e9 - 70.6e9 * 2 / 8) // per_seq) == 371
    assert not r["fits"], "372 sequences need more HBM than is left after the weights"
    assert ex.tp_decode_step(LLAMA70, H100, tp=8, batch=371, context=4096, ar_latency=5e-6)["fits"]
    exact = dict(H100, hbm_bytes=70.6e9 * 2 / 8 + 371 * per_seq)  # HBM filled to the byte
    r_exact = ex.tp_decode_step(LLAMA70, exact, tp=8, batch=371, context=4096, ar_latency=5e-6)
    assert r_exact["fits"] and r_exact["max_batch"] == 371, "fits means weights + KV <= HBM, boundary included"
    r1 =ex.tp_decode_step(LLAMA70, H100, tp=1, batch=1, context=4096, ar_latency=5e-6)
    assert r1["max_batch"] == 0 and not r1["fits"], "141 GB of weights do not fit in 80 GB"


def test_tp_decode_step_time_terms():
    r = ex.tp_decode_step(LLAMA70, H100, tp=8, batch=1, context=4096, ar_latency=5e-6)
    t_mem = (70.6e9 * 2 / 8 + 4096 * 40960) / 3.35e12
    assert math.isclose(r["t_mem"], t_mem, rel_tol=1e-12)
    t_ar = 5e-6 + 2 * 7 / 8 * (8192 * 2) / 450e9
    assert math.isclose(r["t_comm"], 2 * 80 * t_ar, rel_tol=1e-12), "two all-reduces per layer"
    assert math.isclose(r["step_time"], max(r["t_mem"], r["t_comp"]) + r["t_comm"], rel_tol=1e-12)
    assert math.isclose(r["tokens_per_s_per_chip"], 1 / r["step_time"] / 8, rel_tol=1e-12)
    r1 = ex.tp_decode_step(LLAMA70, dict(H100, hbm_bytes=200e9), tp=1, batch=1, context=8, ar_latency=5e-6)
    assert r1["t_comm"] == 0.0, "no all-reduce on one chip"


def test_tp_decode_counts_attention_flops():
    slow = dict(H100, flops=1e12)  # make compute the binding roof
    r = ex.tp_decode_step(LLAMA70, slow, tp=8, batch=64, context=32768, ar_latency=0.0)
    flops = 64 * (2 * 70.6e9 + 4 * 80 * 32768 * 64 * 128) / 8
    assert math.isclose(r["t_comp"], flops / 1e12, rel_tol=1e-12), "QK^T and AV add 4 * L * ctx * d FLOPs per token"
    assert math.isclose(r["step_time"], r["t_comp"] + r["t_comm"], rel_tol=1e-12), "compute-bound: max picks t_comp"


# ---------------------------------------------------------------------------
# Exercise 7: ring_allreduce_sim
# ---------------------------------------------------------------------------
def _replay(bufs, log):
    data = [b.clone().reshape(-1) for b in bufs]
    p = len(bufs)
    for step in log:
        chunks = [list(torch.tensor_split(d, p)) for d in data]
        payload = [chunks[src][c].clone() for src, _, c, _ in step]
        for (src, dst, c, op), x in zip(step, payload):
            if op == "reduce":
                chunks[dst][c] += x
            elif op == "copy":
                chunks[dst][c].copy_(x)
            else:
                raise AssertionError(f"unknown op {op!r}")
    return data


@pytest.mark.parametrize("p,n", [(2, 8), (4, 16), (5, 23), (8, 64)])
def test_ring_allreduce_sim_sums_on_every_rank(p, n):
    bufs = [torch.randint(-100, 100, (n,), generator=_g(p * 100 + r), dtype=torch.int64) for r in range(p)]
    keep = [b.clone() for b in bufs]
    outs, _ = ex.ring_allreduce_sim(bufs)
    want = torch.stack(bufs).sum(0)
    assert len(outs) == p
    for o in outs:
        assert torch.equal(o, want), "every rank must end with the full sum"
    assert all(torch.equal(a, b) for a, b in zip(bufs, keep)), "do not modify the inputs"


def test_ring_allreduce_sim_log_is_a_neighbor_ring_with_2p_minus_2_steps():
    p, n = 6, 30
    bufs = [torch.randn(n, generator=_g(r), dtype=torch.float64) for r in range(p)]
    _, log = ex.ring_allreduce_sim(bufs)
    assert len(log) == 2 * (p - 1), "p-1 reduce-scatter steps + p-1 all-gather steps"
    for step in log:
        assert sorted(m[0] for m in step) == list(range(p)), "every rank sends once per step"
        assert all(dst == (src + 1) % p for src, dst, _, _ in step), "only to the right neighbor"
    assert all(m[3] == "reduce" for s in log[: p - 1] for m in s)
    assert all(m[3] == "copy" for s in log[p - 1:] for m in s)


def test_ring_allreduce_sim_log_replays_to_the_result_and_is_bandwidth_optimal():
    p, n = 4, 1000
    bufs = [torch.randint(-9, 9, (n,), generator=_g(40 + r), dtype=torch.int64) for r in range(p)]
    outs, log = ex.ring_allreduce_sim(bufs)
    for o, r in zip(outs, _replay(bufs, log)):
        assert torch.equal(o, r), "the log must describe the algorithm you ran"
    for rank in range(p):
        sent = sum(math.ceil(n / p) if c < n % p or n % p == 0 else n // p
                   for step in log for src, _, c, _ in step if src == rank)
        assert sent == 2 * (p - 1) * n // p, "each rank sends 2(p-1)/p * n elements"


def test_ring_allreduce_sim_uneven_chunks_shapes_and_p1():
    p = 3
    bufs = [torch.randn(2, 5, generator=_g(50 + r), dtype=torch.float64) for r in range(p)]  # 10 = 4+3+3
    outs, log = ex.ring_allreduce_sim(bufs)
    assert all(o.shape == (2, 5) and o.dtype == torch.float64 for o in outs)
    assert all(torch.allclose(o, sum(bufs), atol=1e-12) for o in outs)
    assert all(torch.equal(o, r.reshape(2, 5)) for o, r in zip(outs, _replay(bufs, log)))
    one, empty = ex.ring_allreduce_sim([bufs[0]])
    assert torch.equal(one[0], bufs[0]) and empty == [] and one[0] is not bufs[0]


# ---------------------------------------------------------------------------
# Exercise 8: pipeline_schedule, simulate_pipeline
# ---------------------------------------------------------------------------
def test_pipeline_schedule_gpipe_and_1f1b_orders():
    g = ex.pipeline_schedule(2, 3, "gpipe")
    assert g == [[("F", 0), ("F", 1), ("F", 2), ("B", 0), ("B", 1), ("B", 2)]] * 2
    f = ex.pipeline_schedule(3, 4, "1f1b")
    assert f[0] == [("F", 0), ("F", 1), ("F", 2), ("B", 0), ("F", 3), ("B", 1), ("B", 2), ("B", 3)]
    assert f[1] == [("F", 0), ("F", 1), ("B", 0), ("F", 2), ("B", 1), ("F", 3), ("B", 2), ("B", 3)]
    assert f[2] == [("F", 0), ("B", 0), ("F", 1), ("B", 1), ("F", 2), ("B", 2), ("F", 3), ("B", 3)], \
        "the last stage alternates from the start: warm-up is p - s - 1"
    assert ex.pipeline_schedule(4, 2, "1f1b")[0][:2] == [("F", 0), ("F", 1)], "warm-up is capped at m"


@pytest.mark.parametrize("p,m", [(2, 4), (4, 8), (4, 3), (8, 16)])
def test_simulate_pipeline_uniform_bubble(p, m):
    for kind in ("gpipe", "1f1b"):
        r = ex.simulate_pipeline(ex.pipeline_schedule(p, m, kind), 1.0, 2.0)
        assert math.isclose(r["makespan"], (m + p - 1) * 3.0), f"{kind}: (m + p - 1)(t_f + t_b)"
        assert math.isclose(r["bubble"], (p - 1) / m), "bubble fraction (p - 1) / m"


def test_simulate_pipeline_peak_activations():
    p, m = 4, 8
    g = ex.simulate_pipeline(ex.pipeline_schedule(p, m, "gpipe"), 1.0, 2.0)
    f = ex.simulate_pipeline(ex.pipeline_schedule(p, m, "1f1b"), 1.0, 2.0)
    assert g["peak_in_flight"] == [m] * p, "GPipe stashes every microbatch"
    assert f["peak_in_flight"] == [4, 3, 2, 1], "1F1B: stage s holds p - s microbatches"
    small = ex.simulate_pipeline(ex.pipeline_schedule(4, 2, "1f1b"), 1.0, 1.0)
    assert small["peak_in_flight"] == [2, 2, 2, 1]


def test_simulate_pipeline_hand_case_with_uneven_stages():
    r = ex.simulate_pipeline(ex.pipeline_schedule(2, 2, "gpipe"), [1.0, 2.0], [2.0, 4.0])
    assert math.isclose(r["makespan"], 15.0)
    assert math.isclose(r["bubble"], 0.25), "ideal = the busiest stage's work, 12"
    tl1 = r["timeline"][1]
    assert [(k, j, s, e) for k, j, s, e in tl1] == [("F", 0, 1.0, 3.0), ("F", 1, 3.0, 5.0),
                                                    ("B", 0, 5.0, 9.0), ("B", 1, 9.0, 13.0)]
    r2 = ex.simulate_pipeline(ex.pipeline_schedule(2, 2, "1f1b"), [1.0, 2.0], [2.0, 4.0])
    assert math.isclose(r2["makespan"], 15.0)


def test_simulate_pipeline_rejects_deadlock_and_bad_schedules():
    # stage 1 waits for F1, which stage 0 runs only after B0, which stage 1 runs only after F1
    dead = [[("F", 0), ("B", 0), ("F", 1), ("B", 1)], [("F", 1), ("F", 0), ("B", 0), ("B", 1)]]
    with pytest.raises(ValueError):
        ex.simulate_pipeline(dead, 1.0, 1.0)
    with pytest.raises(ValueError):
        ex.simulate_pipeline([[("F", 0), ("B", 0), ("B", 0)]], 1.0, 1.0)
    with pytest.raises(ValueError):  # a backward cannot run before its own forward
        ex.simulate_pipeline([[("F", 0), ("B", 0)], [("B", 0), ("F", 0)]], 1.0, 1.0)


# ---------------------------------------------------------------------------
# Exercise 9: shard_mlp, tp_mlp_forward, tp_mlp_backward
# ---------------------------------------------------------------------------
def _mlp_problem(h=8, f=32, seed=12):
    g = _g(seed)
    d = dict(dtype=torch.float64)
    return (torch.randn(3, 5, h, generator=g, **d), torch.randn(h, f, generator=g, **d) / h**0.5,
            torch.randn(f, generator=g, **d), torch.randn(f, h, generator=g, **d) / f**0.5,
            torch.randn(h, generator=g, **d))


def test_shard_mlp_column_then_row_split():
    x, A, a, B, b = _mlp_problem()
    A1, a1, B1 = ex.shard_mlp(A, a, B, rank=1, tp=4)
    assert A1.shape == (8, 8) and a1.shape == (8,) and B1.shape == (8, 8)
    assert torch.equal(A1, A[:, 8:16]), "A is split by columns (Megatron eq. 3)"
    assert torch.equal(B1, B[8:16, :]), "B is split by rows"
    assert torch.equal(a1, a[8:16])
    A1.zero_(), a1.zero_(), B1.zero_()
    assert A[:, 8:16].abs().sum() > 0 and a[8:16].abs().sum() > 0 and B[8:16].abs().sum() > 0, \
        "return copies: a rank's shard must not alias the full weight"
    with pytest.raises(ValueError):
        ex.shard_mlp(A, a, B, rank=0, tp=5)


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_tp_mlp_forward_matches_dense_with_one_all_reduce(tp):
    x, A, a, B, b = _mlp_problem()
    dense = F.gelu(x @ A + a) @ B + b
    grp = ThreadGroup(tp)
    outs = grp.run(lambda r, ar: ex.tp_mlp_forward(x, *ex.shard_mlp(A, a, B, r, tp), b, ar))
    for y in outs:
        assert torch.allclose(y, dense, atol=1e-12), "partial products summed once, bias added once"
    assert grp.calls == [1] * tp, "forward needs exactly one all-reduce (g)"
    assert grp.elems == [x.numel()] * tp


@pytest.mark.parametrize("tp", [2, 4])
def test_tp_mlp_backward_matches_autograd(tp):
    x, A, a, B, b = _mlp_problem(seed=13)
    dy = torch.randn(3, 5, 8, generator=_g(14), dtype=torch.float64)
    xs, As, as_, Bs, bs = (t.clone().requires_grad_() for t in (x, A, a, B, b))
    (F.gelu(xs @ As + as_) @ Bs + bs).backward(dy)
    grp = ThreadGroup(tp)
    res = grp.run(lambda r, ar: ex.tp_mlp_backward(dy, x, *ex.shard_mlp(A, a, B, r, tp), ar))
    k = 32 // tp
    for r, (dx, dA, da, dB, db) in enumerate(res):
        sl = slice(r * k, (r + 1) * k)
        assert torch.allclose(dx, xs.grad, atol=1e-12), "dx needs the all-reduce of f's backward"
        assert torch.allclose(dA, As.grad[:, sl], atol=1e-12), "dA_i: x^T (dz_i), with the exact GeLU derivative"
        assert torch.allclose(da, as_.grad[sl], atol=1e-12)
        assert torch.allclose(dB, Bs.grad[sl], atol=1e-12)
        assert torch.allclose(db, bs.grad, atol=1e-12)
    assert grp.calls == [1] * tp, "backward needs exactly one all-reduce (f's conjugate)"


# ---------------------------------------------------------------------------
# Exercise 10: vocab_parallel_cross_entropy
# ---------------------------------------------------------------------------
def _vocab_run(logits, targets, tp):
    v_local = logits.shape[1] // tp
    shards = [logits[:, r * v_local:(r + 1) * v_local].clone() for r in range(tp)]
    keep = [s.clone() for s in shards]
    grp = ThreadGroup(tp)
    res = grp.run(lambda r, ar: ex.vocab_parallel_cross_entropy(shards[r], targets, r * v_local, ar))
    assert all(torch.equal(s, k) for s, k in zip(shards, keep)), "do not modify the logits in place"
    return res, grp


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_vocab_parallel_ce_matches_cross_entropy(tp):
    N, V = 12, 32
    logits = 3 * torch.randn(N, V, generator=_g(20))
    targets = torch.tensor([0, 7, 8, 15, 16, 23, 24, 31, 3, 12, 20, 29])  # includes shard edges
    res, _ = _vocab_run(logits, targets, tp)
    want = F.cross_entropy(logits.double(), targets, reduction="none").float()
    for loss, _ in res:
        assert loss.dtype == torch.float32 and loss.shape == (N,)
        assert torch.allclose(loss, want, atol=1e-5), "loss = log(sum of exp over ALL shards) - target logit"


def test_vocab_parallel_ce_gradient_is_local_softmax_minus_onehot():
    N, V, tp = 6, 24, 3
    logits = torch.randn(N, V, generator=_g(21), dtype=torch.float64)
    targets = torch.tensor([0, 7, 8, 15, 16, 23])
    res, _ = _vocab_run(logits.float(), targets, tp)
    lg = logits.clone().requires_grad_()
    F.cross_entropy(lg, targets, reduction="sum").backward()
    for r, (_, grad) in enumerate(res):
        assert grad.shape == (N, 8) and grad.dtype == torch.float32
        assert torch.allclose(grad.double(), lg.grad[:, r * 8:(r + 1) * 8], atol=1e-6), \
            "subtract 1 only where this rank owns the target"


def test_vocab_parallel_ce_communicates_three_numbers_per_token():
    N, V, tp = 10, 40, 4
    logits = torch.randn(N, V, generator=_g(22))
    targets = torch.randint(0, V, (N,), generator=_g(23))
    _, grp = _vocab_run(logits, targets, tp)
    assert grp.calls == [3] * tp, "one max, one target-logit sum, one exp-sum"
    assert grp.elems == [3 * N] * tp, "communicate O(N), never the (N, V) logits"


def test_vocab_parallel_ce_stable_and_low_precision():
    N, V, tp = 8, 32, 2
    logits = 1e4 * torch.randn(N, V, generator=_g(24))
    targets = torch.randint(0, V, (N,), generator=_g(25))
    res, _ = _vocab_run(logits, targets, tp)
    want = F.cross_entropy(logits.double(), targets, reduction="none")
    for loss, grad in res:
        assert torch.isfinite(loss).all() and torch.isfinite(grad).all(), "subtract the GLOBAL max first"
        assert torch.allclose(loss.double(), want, rtol=1e-5, atol=1e-2)
    bf = torch.randn(N, V, generator=_g(26)).to(torch.bfloat16)
    res, _ = _vocab_run(bf, targets, tp)
    want = F.cross_entropy(bf.float(), targets, reduction="none")
    assert res[0][0].dtype == torch.float32 and torch.allclose(res[0][0], want, atol=1e-5), "compute in float32"


# ---------------------------------------------------------------------------
# Debug drill D1: debug_tp_attention
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("tp", [2, 4])
def test_debug_tp_attention_matches_dense(tp):
    x, w_qkv, w_o = dbg_attn.make_weights()
    ref = dbg_attn.attention(x, w_qkv, w_o, n_heads=8)
    got = dbg_attn.tp_attention(x, w_qkv, w_o, 8, tp)
    assert torch.allclose(got, ref, atol=1e-10), "each rank must get the Q, K and V columns of its own heads"


def test_debug_tp_attention_shards_take_matching_heads():
    h, tp = 16, 2
    w = torch.arange(h * 3 * h, dtype=torch.float64).reshape(h, 3 * h)
    s1 = dbg_attn.shard_qkv(w, 1, tp)
    want = torch.cat([w[:, 8:16], w[:, 24:32], w[:, 40:48]], dim=1)
    assert torch.equal(s1, want), "rank 1 of 2 gets the second half of Q, of K and of V"


# ---------------------------------------------------------------------------
# Debug drill D2: debug_sparse_finetune
# ---------------------------------------------------------------------------
def test_debug_sparse_finetune_stays_sparse():
    r = dbg_sparse.run()
    assert r["sparsity_pruned"] == 0.5
    assert r["sparsity_finetuned"] >= 0.5, "pruned weights must stay exactly zero through fine-tuning"
    params = dict(r["model"].named_parameters())
    for name, mask in r["masks"].items():
        assert (params[name].detach()[~mask] == 0).all(), f"{name}: pruned weights regrew"


def test_debug_sparse_finetune_recovers_loss_while_sparse():
    r = dbg_sparse.run()
    assert r["loss_finetuned"] < 0.5 * r["loss_pruned"], "fine-tuning must still recover most of the loss"
    assert r["sparsity_finetuned"] >= 0.5, "...with the network still 50% sparse"
    X, y, _ = dbg_sparse.make_problem()
    with torch.no_grad():
        loss = F.mse_loss(r["model"](X), y).item()
    assert math.isclose(loss, r["loss_finetuned"], rel_tol=1e-6), \
        "the reported loss must be the returned sparse model's: keep the mask during fine-tuning, not only after it"
