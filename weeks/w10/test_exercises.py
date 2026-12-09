"""Tests for Week 10: run `pytest weeks/w10 -q`, or one exercise with `-k <name>`.

References: PyTorch's scaled_dot_product_attention and autograd (float64),
torch.logsumexp, torch.optim.AdamW, the numbers printed in the ZeRO paper, and
small cases you can check by hand. torch.utils.flop_counter checks that causal
tile skipping really skips the work. The distributed exercises run on `SPMD`
below, an in-process stand-in for torch.distributed with one thread per rank
that also records every collective. One test runs Exercise 10 on two real gloo
processes. Triton tests are marked `gpu` and skip without CUDA. Every test
fails against the blank stubs and the buggy debug files; see
`python check.py --verify weeks/w10`.
"""
from __future__ import annotations

import copy
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import textwrap
import threading
from contextlib import contextmanager
from dataclasses import dataclass

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from torch.utils.flop_counter import FlopCounterMode

import mlgrade
from mlgrade import load

ex = load(__file__)
dbg_flash = load(__file__, "debug_flash_causal")
dbg_ddp = load(__file__, "debug_ddp_grads")

NEG_INF = float("-inf")


# ---------------------------------------------------------------------------
# Test helpers: an in-process torch.distributed, reference attention, a memory probe
# ---------------------------------------------------------------------------
@dataclass
class Call:
    op: str
    numel: int  # elements of the FULL buffer (reduce-scatter input, all-gather output)
    phase: str | None


class _Work:
    """Handle for an async collective: the result lands in the tensor at wait()."""

    def __init__(self, apply):
        self._apply = apply

    def wait(self, timeout=None):
        if self._apply is not None:
            self._apply()
            self._apply = None
        return True

    def is_completed(self):
        return self._apply is None


class SPMD:
    """A stand-in for torch.distributed: `world` threads in one process, one per rank.

    Collectives meet at a barrier, check that every rank issued the same call
    with the same shape, and sum in rank order, so all ranks get bitwise-equal
    results. Async calls return a handle whose wait() writes the result.
    `calls[rank]` records (op, numel, phase) for every collective.
    """

    ReduceOp = torch.distributed.ReduceOp

    def __init__(self, world: int, timeout: float = 20.0):
        self.world = world
        self.timeout = timeout
        self._barrier = threading.Barrier(world, timeout=timeout)
        self._slots: list = [None] * world
        self._tls = threading.local()
        self.calls: list[list[Call]] = [[] for _ in range(world)]

    # identity -------------------------------------------------------------
    def get_rank(self, group=None) -> int:
        return self._tls.rank

    def get_world_size(self, group=None) -> int:
        return self.world

    def is_initialized(self) -> bool:
        return True

    def is_available(self) -> bool:
        return True

    @contextmanager
    def phase(self, name: str):
        old = getattr(self._tls, "phase", None)
        self._tls.phase = name
        try:
            yield
        finally:
            self._tls.phase = old

    def ops(self, rank: int = 0) -> list[str]:
        return [c.op for c in self.calls[rank]]

    # plumbing -------------------------------------------------------------
    def _exchange(self, op: str, tensor: torch.Tensor, full_numel: int):
        r = self.get_rank()
        self.calls[r].append(Call(op, full_numel, getattr(self._tls, "phase", None)))
        self._slots[r] = (op, tuple(tensor.shape), tensor.detach().clone())
        self._barrier.wait()
        got = list(self._slots)
        self._barrier.wait()
        sigs = [(g[0], g[1]) for g in got]
        if len(set(sigs)) != 1:
            raise RuntimeError(f"collective mismatch across ranks: {sigs}. Every rank must issue the "
                               "same collectives, in the same order, with the same shapes.")
        return [g[2] for g in got]

    @staticmethod
    def _sum(ts):
        total = ts[0].clone()
        for t in ts[1:]:
            total += t
        return total

    @staticmethod
    def _done(apply, async_op):
        def run():
            with torch.no_grad():
                apply()
        if async_op:
            return _Work(run)
        run()
        return None

    def _reduce(self, ts, op):
        total = self._sum(ts)
        if op == self.ReduceOp.AVG:
            return total / self.world
        if op != self.ReduceOp.SUM:
            raise NotImplementedError(f"this test stand-in supports SUM and AVG, not {op}")
        return total

    # collectives ----------------------------------------------------------
    def all_reduce(self, tensor, op=ReduceOp.SUM, group=None, async_op=False):
        total = self._reduce(self._exchange("all_reduce", tensor, tensor.numel()), op)
        return self._done(lambda: tensor.copy_(total), async_op)

    def broadcast(self, tensor, src=0, group=None, async_op=False):
        value = self._exchange("broadcast", tensor, tensor.numel())[src]
        return self._done(lambda: tensor.copy_(value), async_op)

    def reduce_scatter_tensor(self, output, input, op=ReduceOp.SUM, group=None, async_op=False):
        if input.numel() != self.world * output.numel():
            raise ValueError(f"reduce_scatter_tensor: input has {input.numel()} elements, "
                             f"expected world_size * output = {self.world * output.numel()}")
        total = self._reduce(self._exchange("reduce_scatter_tensor", input, input.numel()), op).reshape(-1)
        n, r = output.numel(), self.get_rank()
        return self._done(lambda: output.copy_(total[r * n:(r + 1) * n].view_as(output)), async_op)

    def all_gather_into_tensor(self, output_tensor, input_tensor, group=None, async_op=False):
        if output_tensor.numel() != self.world * input_tensor.numel():
            raise ValueError("all_gather_into_tensor: output must hold world_size * input elements")
        parts = self._exchange("all_gather_into_tensor", input_tensor, output_tensor.numel())
        full = torch.cat([p.reshape(-1) for p in parts])
        return self._done(lambda: output_tensor.copy_(full.view_as(output_tensor)), async_op)

    def barrier(self, group=None, async_op=False):
        self._exchange("barrier", torch.zeros(1), 0)

    # driver ---------------------------------------------------------------
    def run(self, fn):
        """Run fn(rank) on `world` threads; return the list of results, re-raising the first error."""
        results, errors = [None] * self.world, [None] * self.world

        def target(r):
            self._tls.rank = r
            try:
                results[r] = fn(r)
            except BaseException as e:  # noqa: BLE001  (re-raised below, in the main thread)
                errors[r] = e
                self._barrier.abort()  # wake the other ranks instead of hanging

        threads = [threading.Thread(target=target, args=(r,), daemon=True) for r in range(self.world)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(self.timeout + 10)
        if any(t.is_alive() for t in threads):
            raise TimeoutError("a rank is stuck: does every rank call the same collectives?")
        real = [e for e in errors if e is not None and not isinstance(e, threading.BrokenBarrierError)]
        if real:
            raise real[0]
        if any(e is not None for e in errors):
            raise next(e for e in errors if e is not None)
        return results


def spmd(monkeypatch, module, world: int) -> SPMD:
    shim = SPMD(world)
    monkeypatch.setattr(module, "dist", shim)
    return shim


def _causal_mask(nq: int, nk: int) -> torch.Tensor:
    """Bottom-right aligned: query i may see keys j <= i + (nk - nq). True = keep."""
    return torch.ones(nq, nk, dtype=torch.bool).tril(diagonal=nk - nq)


def _scores(q, k, causal, scale=None):
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
    s = q @ k.transpose(-1, -2) * scale
    if causal:
        s = s.masked_fill(~_causal_mask(q.shape[-2], k.shape[-2]), NEG_INF)
    return s


def _ref_attention(q, k, v, causal=False, scale=None):
    """(o, lse) in float64 from SDPA with an explicit mask, and logsumexp of the scores."""
    q64, k64, v64 = q.double(), k.double(), v.double()
    mask = _causal_mask(q.shape[-2], k.shape[-2]) if causal else None
    o = F.scaled_dot_product_attention(q64, k64, v64, attn_mask=mask, scale=scale)
    return o, torch.logsumexp(_scores(q64, k64, causal, scale), dim=-1)


def _qkv(shape_q, nk, dv=None, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    *lead, nq, d = shape_q
    q = torch.randn(*lead, nq, d, generator=g, dtype=dtype)
    k = torch.randn(*lead, nk, d, generator=g, dtype=dtype)
    v = torch.randn(*lead, nk, dv or d, generator=g, dtype=dtype)
    return q, k, v


def _matmul_flops(fn) -> int:
    """FLOPs of the matmuls (mm, bmm, einsum, ...) that fn() runs, from torch's own flop counter."""
    with FlopCounterMode(display=False) as counter:
        fn()
    return counter.get_total_flops()


class MaxNumel(TorchFunctionMode):
    """Records the largest tensor any torch op creates inside the `with` block."""

    def __init__(self):
        super().__init__()
        self.max = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        stack = [out]
        while stack:
            o = stack.pop()
            if isinstance(o, torch.Tensor):
                self.max = max(self.max, o.numel())
            elif isinstance(o, (list, tuple)):
                stack.extend(o)
        return out


# ---------------------------------------------------------------------------
# Exercise 1: benchmark
# ---------------------------------------------------------------------------
class FakeDevice:
    """A GPU-like clock. A launch costs `launch` s of host time; kernels run later,
    in order, and only sync() waits for them. timer() reads the host clock."""

    def __init__(self, durations, launch=1e-4):
        self.durations, self.launch = list(durations), launch
        self.now = self.busy_until = 0.0
        self.calls = 0

    def fn(self):
        d = self.durations[min(self.calls, len(self.durations) - 1)]
        self.calls += 1
        self.now += self.launch
        self.busy_until = max(self.busy_until, self.now) + d

    def sync(self):
        self.now = max(self.now, self.busy_until)

    def timer(self):
        return self.now


def test_benchmark_waits_for_the_kernels_it_times():
    dev = FakeDevice([0.01])
    r = ex.benchmark(dev.fn, warmup=0, iters=4, sync=dev.sync, timer=dev.timer)
    assert len(r["times"]) == 4
    assert r["times"] == pytest.approx([0.0101] * 4, abs=1e-12), (
        "each time must include the kernel (0.01 s), not just the launch (1e-4 s): sync() after fn()")


def test_benchmark_excludes_and_drains_warmup():
    dev = FakeDevice([2.0, 1.0, 0.01])  # the first two calls are slow (think: compilation)
    r = ex.benchmark(dev.fn, warmup=2, iters=5, sync=dev.sync, timer=dev.timer)
    assert dev.calls == 7, "fn must be called warmup + iters times"
    assert r["times"] == pytest.approx([0.0101] * 5, abs=1e-12), (
        "warm-up work still queued must be drained by a sync() BEFORE the clock starts")
    assert r["mean"] == pytest.approx(0.0101, abs=1e-12)


def test_benchmark_statistics_use_sample_std():
    durs = [0.01, 0.03, 0.02, 0.07]
    dev = FakeDevice([0.0] + durs, launch=0.0)
    r = ex.benchmark(dev.fn, warmup=1, iters=4, sync=dev.sync, timer=dev.timer)
    assert r["mean"] == pytest.approx(statistics.fmean(durs))
    assert r["median"] == pytest.approx(statistics.median(durs))
    assert r["std"] == pytest.approx(statistics.stdev(durs)), "std divides by n - 1 (sample std)"
    one = ex.benchmark(FakeDevice([0.5]).fn, warmup=0, iters=1, sync=lambda: None, timer=lambda: 0.0)
    assert one["std"] == 0.0


def test_benchmark_validates_and_runs_with_defaults():
    with pytest.raises(ValueError):
        ex.benchmark(lambda: None, iters=0)
    r = ex.benchmark(lambda: sum(range(1000)), warmup=1, iters=3)  # default sync and timer on CPU
    assert set(r) >= {"mean", "std", "median", "times"} and len(r["times"]) == 3
    assert all(t >= 0 for t in r["times"])


# ---------------------------------------------------------------------------
# Exercise 2: zero_accounting
# ---------------------------------------------------------------------------
PSI_7B5 = 7.5e9


def test_zero_accounting_matches_figure_1():
    # ZeRO Fig. 1: Psi = 7.5B, N = 64, K = 12 -> 120, 31.4, 16.6, 1.9 GB per GPU.
    got = [ex.zero_accounting(PSI_7B5, 64, s)["total"] / 1e9 for s in range(4)]
    assert got == pytest.approx([120.0, 31.40625, 16.640625, 1.875]), got


@pytest.mark.parametrize("n, row", [(4, (52.5, 41.3, 30.0)), (16, (35.6, 21.6, 7.5)), (64, (31.4, 16.6, 1.88)),
                                    (256, (30.4, 15.4, 0.47)), (1024, (30.1, 15.1, 0.12))])
def test_zero_accounting_matches_table_1(n, row):
    for stage, paper in zip((1, 2, 3), row):
        gb = ex.zero_accounting(PSI_7B5, n, stage)["total"] / 1e9
        digits = len(str(paper).split(".")[1])
        assert abs(gb - paper) <= 0.5 * 10 ** -digits + 1e-9, f"N={n}, stage {stage}: {gb:.3f} GB vs paper {paper}"


def test_zero_accounting_components_and_k():
    r = ex.zero_accounting(1000, 10, 2)
    assert (r["params"], r["grads"], r["optimizer"]) == pytest.approx((2000, 200, 1200)), (
        "stage 2 shards grads and optimizer state, not parameters")
    assert ex.zero_accounting(1000, 1, 0, k=16)["total"] == pytest.approx(20_000)
    with pytest.raises(ValueError):
        ex.zero_accounting(1000, 4, 4)


def test_zero_accounting_communication():
    psi = 1e9
    for n in (1, 2, 8, 64):
        ring = (n - 1) / n * psi
        for stage in (0, 1, 2):
            assert ex.zero_accounting(psi, n, stage)["comm_elements"] == pytest.approx(2 * ring), (
                "stages 0-2 send one reduce-scatter + one all-gather: 2 (N-1)/N Psi")
        assert ex.zero_accounting(psi, n, 3)["comm_elements"] == pytest.approx(3 * ring), (
            "stage 3 adds a second parameter all-gather: 3 (N-1)/N Psi, 1.5x DP")


# ---------------------------------------------------------------------------
# Exercise 3: ring_collective_time
# ---------------------------------------------------------------------------
def _busbw(op, nbytes, n, t):
    factor = 2 * (n - 1) / n if op == "all_reduce" else (n - 1) / n
    return nbytes / t * factor


def test_ring_time_hand_example():
    # 4 GB over 4 ranks at 100 GB/s: 6 steps of 1 GB each = 0.06 s.
    assert ex.ring_collective_time("all_reduce", 4e9, 4, 1e11) == pytest.approx(0.06)
    assert ex.ring_collective_time("reduce_scatter", 4e9, 4, 1e11) == pytest.approx(0.03)
    assert ex.ring_collective_time("all_gather", 4e9, 4, 1e11) == pytest.approx(0.03)
    assert ex.ring_collective_time("all_reduce", 4e9, 1, 1e11) == 0.0, "one rank has nothing to send"


@pytest.mark.parametrize("op", ["all_reduce", "reduce_scatter", "all_gather"])
@pytest.mark.parametrize("n", [2, 3, 8, 64])
def test_ring_time_busbw_equals_link_bandwidth(op, n):
    t = ex.ring_collective_time(op, 3e8, n, 2.5e10)
    assert _busbw(op, 3e8, n, t) == pytest.approx(2.5e10), (
        "with no latency, nccl-tests' busbw of the modelled time must equal the link bandwidth")


def test_ring_time_latency_counts_steps():
    alpha = 5e-6
    for n in (2, 8):
        assert ex.ring_collective_time("all_reduce", 0.0, n, 1e11, latency=alpha) == pytest.approx(2 * (n - 1) * alpha)
        assert ex.ring_collective_time("all_gather", 0.0, n, 1e11, latency=alpha) == pytest.approx((n - 1) * alpha)
    ar = ex.ring_collective_time("all_reduce", 1e6, 8, 1e10, latency=alpha)
    rs = ex.ring_collective_time("reduce_scatter", 1e6, 8, 1e10, latency=alpha)
    ag = ex.ring_collective_time("all_gather", 1e6, 8, 1e10, latency=alpha)
    assert ar == pytest.approx(rs + ag), "an all-reduce is a reduce-scatter followed by an all-gather"
    with pytest.raises(ValueError):
        ex.ring_collective_time("all_to_all", 1e6, 8, 1e10)


# ---------------------------------------------------------------------------
# Exercise 4: online_logsumexp
# ---------------------------------------------------------------------------
def _blocks(x, sizes):
    out, s = [], 0
    for b in sizes:
        out.append(x[..., s:s + b])
        s += b
    assert s == x.shape[-1]
    return out


def test_online_logsumexp_matches_torch_on_ragged_blocks():
    x = torch.randn(3, 4, 23, dtype=torch.float64)
    got = ex.online_logsumexp(iter(_blocks(x, [5, 1, 9, 8])))
    assert got.shape == (3, 4) and got.dtype == torch.float64
    assert torch.allclose(got, torch.logsumexp(x, -1), atol=1e-12)


def test_online_logsumexp_single_pass_over_a_reused_buffer():
    x = torch.randn(5, 64, dtype=torch.float64)

    def stream():  # a data loader that refills ONE buffer: earlier blocks are overwritten
        buf = torch.empty(5, 16, dtype=torch.float64)
        for s in range(0, 64, 16):
            buf.copy_(x[:, s:s + 16])
            yield buf

    got = ex.online_logsumexp(stream())
    assert torch.allclose(got, torch.logsumexp(x, -1), atol=1e-12), (
        "fold each block into (m, l) before reading the next: the source reuses its buffer")


def test_online_logsumexp_is_stable_in_float32():
    x = torch.randn(4, 40) * 3 + 1e4
    x[1] -= 2e4
    got = ex.online_logsumexp(iter(_blocks(x, [10, 10, 20])))
    ref = torch.logsumexp(x.double(), -1)
    assert torch.isfinite(got).all(), "subtract the running max before exp: exp(1e4) overflows"
    assert torch.allclose(got.double(), ref, rtol=1e-6), (got, ref)
    assert got.dtype == torch.float32


def test_online_logsumexp_handles_neg_inf():
    x = torch.randn(3, 12, dtype=torch.float64)
    x[0, :6] = NEG_INF  # row 0: the first block is all -inf
    x[1, :] = NEG_INF  # row 1: everything masked
    got = ex.online_logsumexp(iter(_blocks(x, [6, 6])))
    assert not torch.isnan(got).any(), "-inf - (-inf) = NaN: guard the running max"
    assert got[1] == NEG_INF
    assert torch.allclose(got[[0, 2]], torch.logsumexp(x[[0, 2]], -1), atol=1e-12)
    with pytest.raises(ValueError):
        ex.online_logsumexp(iter([]))


# ---------------------------------------------------------------------------
# Exercise 5: merge_attention_states
# ---------------------------------------------------------------------------
def _attn_lse(q, k, v):
    s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    return torch.softmax(s, -1) @ v, torch.logsumexp(s, -1)


def test_merge_states_equals_attention_over_all_keys():
    q, k, v = _qkv((2, 3, 5, 8), 20)
    o_a, l_a = _attn_lse(q, k[..., :7, :], v[..., :7, :])
    o_b, l_b = _attn_lse(q, k[..., 7:, :], v[..., 7:, :])
    o, lse = ex.merge_attention_states(o_a, l_a, o_b, l_b)
    o_ref, lse_ref = _attn_lse(q, k, v)
    assert o.shape == o_ref.shape and lse.shape == lse_ref.shape
    assert torch.allclose(o, o_ref, atol=1e-12) and torch.allclose(lse, lse_ref, atol=1e-12)


def test_merge_states_is_associative_and_commutative():
    q, k, v = _qkv((4, 6), 30, dv=3)
    parts = [_attn_lse(q, k[s:e], v[s:e]) for s, e in [(0, 4), (4, 19), (19, 30)]]
    left = ex.merge_attention_states(*ex.merge_attention_states(*parts[0], *parts[1]), *parts[2])
    right = ex.merge_attention_states(*parts[0], *ex.merge_attention_states(*parts[1], *parts[2]))
    swapped = ex.merge_attention_states(*parts[2], *ex.merge_attention_states(*parts[1], *parts[0]))
    o_ref, lse_ref = _attn_lse(q, k, v)
    for o, lse in (left, right, swapped):
        assert torch.allclose(o, o_ref, atol=1e-12) and torch.allclose(lse, lse_ref, atol=1e-12)


def test_merge_states_ignores_empty_splits_even_if_nan():
    q, k, v = _qkv((2, 4, 8), 10)
    o_a, l_a = _attn_lse(q, k, v)
    o_b = torch.full_like(o_a, float("nan"))  # what 0/0 leaves in a fully masked split
    l_b = torch.full_like(l_a, NEG_INF)
    o, lse = ex.merge_attention_states(o_a, l_a, o_b, l_b)
    assert not torch.isnan(o).any(), "an empty split (lse = -inf) must contribute nothing, even if its o is NaN"
    assert torch.allclose(o, o_a) and torch.equal(lse, l_a)
    o2, lse2 = ex.merge_attention_states(o_b, l_b, o_b.clone(), l_b.clone())
    assert torch.equal(o2, torch.zeros_like(o2)) and torch.isneginf(lse2).all(), "two empty splits: o = 0, lse = -inf"


def test_merge_states_is_stable_in_float32():
    o_a, o_b = torch.ones(3, 4), 3 * torch.ones(3, 4)
    l_a = torch.full((3,), 1e4)
    l_b = l_a - math.log(3.0)  # B carries a third of A's weight
    o, lse = ex.merge_attention_states(o_a, l_a, o_b, l_b)
    assert torch.isfinite(o).all() and torch.isfinite(lse).all(), "never exp(lse) directly: exp(1e4) = inf"
    assert torch.allclose(o, torch.full((3, 4), 1.5), atol=3e-3), "weights 3/4 and 1/4: 0.75 * 1 + 0.25 * 3 = 1.5"
    assert torch.allclose(lse.double(), torch.full((3,), 1e4 + math.log(4 / 3), dtype=torch.float64), rtol=1e-6)
    assert o.dtype == torch.float32


# ---------------------------------------------------------------------------
# Exercise 6: softmax_triton (GPU)
# ---------------------------------------------------------------------------
def test_softmax_triton_rejects_cpu_tensors():
    with pytest.raises(ValueError):
        ex.softmax_triton(torch.randn(4, 8))


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(4, 1), (3, 7), (8, 1000), (5, 5000), (2, 3, 300)])
def test_softmax_triton_matches_torch(shape):
    x = torch.randn(*shape, device="cuda")
    assert torch.allclose(ex.softmax_triton(x), torch.softmax(x, -1), atol=1e-6, rtol=1e-5)


@pytest.mark.gpu
def test_softmax_triton_extreme_masked_and_low_precision():
    x = torch.randn(6, 3000, device="cuda") * 50 + 1e4
    x[0, ::3] = NEG_INF
    x[1, :2500] = NEG_INF  # the first two 1024-wide chunks are fully masked
    y = ex.softmax_triton(x)
    assert torch.isfinite(y).all() and torch.allclose(y, torch.softmax(x, -1), atol=1e-6)
    for dt, tol in ((torch.float16, 2e-3), (torch.bfloat16, 1e-2)):
        xl = torch.randn(4, 2049, device="cuda").to(dt)
        yl = ex.softmax_triton(xl)
        assert yl.dtype == dt
        assert torch.allclose(yl.float(), torch.softmax(xl.float(), -1), atol=tol)
    xt = torch.randn(300, 7, device="cuda").t()  # non-contiguous rows
    assert torch.allclose(ex.softmax_triton(xt), torch.softmax(xt, -1), atol=1e-6)


# ---------------------------------------------------------------------------
# Exercise 7: flash_attention_forward
# ---------------------------------------------------------------------------
def test_flash_forward_matches_sdpa_ragged_noncausal():
    q, k, v = _qkv((2, 3, 37, 8), 53, dv=5)
    o, lse, _ = ex.flash_attention_forward(q, k, v)
    o_ref, lse_ref = _ref_attention(q, k, v)
    assert o.shape == (2, 3, 37, 5) and lse.shape == (2, 3, 37)
    assert torch.allclose(o, o_ref, atol=1e-12), "the output differs from SDPA (ragged last tiles?)"
    assert torch.allclose(lse, lse_ref, atol=1e-12), "lse must be m + log(l) per query row"


@pytest.mark.parametrize("nq, nk", [(40, 40), (5, 40), (33, 50)])
def test_flash_forward_causal_is_bottom_right_aligned(nq, nk):
    q, k, v = _qkv((2, nq, 8), nk)
    o, lse, _ = ex.flash_attention_forward(q, k, v, causal=True)
    o_ref, lse_ref = _ref_attention(q, k, v, causal=True)
    assert torch.allclose(o, o_ref, atol=1e-12), (
        f"Nq={nq}, Nk={nk}: query i sits at absolute position i + Nk - Nq; compare GLOBAL positions in each tile")
    assert torch.allclose(lse, lse_ref, atol=1e-12)


def test_flash_forward_causal_rejects_more_queries_than_keys():
    with pytest.raises(ValueError):
        ex.flash_attention_forward(*_qkv((41, 8), 40), causal=True)


def test_flash_forward_skips_masked_tiles():
    q, k, v = _qkv((64, 8), 64, dtype=torch.float32)
    assert ex.flash_attention_forward(q, k, v, block_q=16, block_k=16)[2] == 16
    assert ex.flash_attention_forward(q, k, v, causal=True, block_q=16, block_k=16)[2] == 10, (
        "causal with T = 4 tiles per side visits T(T+1)/2 = 10 tiles")
    q16 = q[:16]  # one query tile at the END of the sequence needs every key tile
    assert ex.flash_attention_forward(q16, k, v, causal=True, block_q=16, block_k=16)[2] == 4
    assert ex.flash_attention_forward(q[:40], k[:40], v[:40], causal=True, block_q=16, block_k=8)[2] == 11, (
        "query tiles [0,16), [16,32), [32,40) need 2, 4 and 5 key tiles of 8")


def test_flash_forward_block_sizes_and_scale():
    q, k, v = _qkv((3, 29, 16), 29)
    ref = _ref_attention(q, k, v, causal=True)[0]
    for bq, bk in ((8, 32), (64, 64), (7, 5)):
        assert torch.allclose(ex.flash_attention_forward(q, k, v, True, bq, bk)[0], ref, atol=1e-12), (bq, bk)
    o, lse, _ = ex.flash_attention_forward(q, k, v, scale=0.3)
    o_ref, lse_ref = _ref_attention(q, k, v, scale=0.3)
    assert torch.allclose(o, o_ref, atol=1e-12) and torch.allclose(lse, lse_ref, atol=1e-12)


def test_flash_forward_is_stable_and_keeps_dtype():
    q, k, v = _qkv((2, 48, 8), 48, dtype=torch.float32)
    q = q * 60  # logits in the hundreds: exp overflows float32 without the running max
    o, lse, _ = ex.flash_attention_forward(q, k, v, causal=True)
    o_ref, lse_ref = _ref_attention(q, k, v, causal=True)
    assert o.dtype == torch.float32 and torch.isfinite(o).all()
    assert torch.allclose(o.double(), o_ref, atol=1e-4) and torch.allclose(lse.double(), lse_ref, rtol=1e-5)


def test_flash_forward_never_materializes_the_score_matrix():
    q, k, v = _qkv((1, 256, 8), 256, dtype=torch.float32)
    for causal in (False, True):
        with MaxNumel() as probe:
            ex.flash_attention_forward(q, k, v, causal=causal)
        assert probe.max <= 4 * q.numel(), (
            f"causal={causal}: a {probe.max}-element tensor appeared; an Nq x Nk score or mask is 65536 here")


def test_flash_forward_causal_really_skips_tiles():
    # tiles_visited is self-reported: count the matmul FLOPs that actually ran.
    q, k, v = _qkv((2, 64, 8), 64, dtype=torch.float32)
    full = _matmul_flops(lambda: ex.flash_attention_forward(q, k, v, block_q=16, block_k=16))
    causal = _matmul_flops(lambda: ex.flash_attention_forward(q, k, v, causal=True, block_q=16, block_k=16))
    assert full >= 4 * 2 * 64 * 64 * 8, "compute each tile's Q K^T and P V with matmuls (@): 4 N^2 d FLOPs per head"
    assert causal <= 0.7 * full, (
        f"causal ran {causal / full:.0%} of the non-causal FLOPs; skipping the 6 masked tiles of 16 gives 62.5%")


def test_flash_forward_bf16_accumulates_in_float32():
    q, k, v = (t.to(torch.bfloat16) for t in _qkv((2, 3, 96, 16), 96, dtype=torch.float32, seed=1))
    o, lse, _ = ex.flash_attention_forward(q, k, v, causal=True)
    o_ref, lse_ref = _ref_attention(q, k, v, causal=True)
    assert o.dtype == torch.bfloat16 and lse.dtype == torch.float32, "o in the input dtype, lse in float32"
    assert torch.allclose(o.double(), o_ref, rtol=2**-7, atol=1e-4), (
        "a bf16 output should be within one bf16 rounding (2^-8 relative) of exact attention: "
        "keep m, l and the accumulator in float32, and round only the final o")
    assert torch.allclose(lse.double(), lse_ref, atol=1e-4), "lse must be computed in float32, not bf16"


# ---------------------------------------------------------------------------
# Exercise 8: flash_attention_backward
# ---------------------------------------------------------------------------
def _ref_grads(q, k, v, do, causal):
    q64, k64, v64 = (t.detach().double().requires_grad_() for t in (q, k, v))
    p = torch.softmax(_scores(q64, k64, causal), -1)
    o = p @ v64
    o.backward(do.double())
    return o.detach(), torch.logsumexp(_scores(q64, k64, causal), -1).detach(), q64.grad, k64.grad, v64.grad


@pytest.mark.parametrize("shape_q, nk, dv, causal", [((2, 3, 37, 8), 53, 5, False), ((2, 40, 8), 40, 8, True),
                                                     ((5, 8), 40, 8, True), ((2, 33, 16), 50, 4, True)])
def test_flash_backward_matches_autograd(shape_q, nk, dv, causal):
    q, k, v = _qkv(shape_q, nk, dv=dv)
    do = torch.randn(*shape_q[:-1], dv, dtype=torch.float64)
    o, lse, gq, gk, gv = _ref_grads(q, k, v, do, causal)
    dq, dk, dv_ = ex.flash_attention_backward(q, k, v, o, lse, do, causal=causal)
    assert dq.shape == q.shape and dk.shape == k.shape and dv_.shape == v.shape
    assert torch.allclose(dv_, gv, atol=1e-10), "dV = P^T dO, with P recomputed from the saved lse"
    assert torch.allclose(dq, gq, atol=1e-10), "dQ = dS K * scale with dS = P * (dP - D), D = rowsum(dO * O)"
    assert torch.allclose(dk, gk, atol=1e-10), "dK = dS^T Q * scale"


def test_flash_backward_block_sizes_scale_and_float32():
    q, k, v = _qkv((2, 27, 8), 27, dtype=torch.float32)
    do = torch.randn(2, 27, 8)
    o, lse, gq, gk, gv = _ref_grads(q, k, v, do, True)
    for bq, bk in ((8, 32), (5, 7)):
        dq, dk, dv = ex.flash_attention_backward(q, k, v, o.float(), lse.float(), do, True, bq, bk)
        assert dq.dtype == torch.float32
        for got, ref in ((dq, gq), (dk, gk), (dv, gv)):
            assert torch.allclose(got.double(), ref, atol=1e-5), (bq, bk)
    q64, k64, v64 = (t.double().requires_grad_() for t in (q, k, v))
    s = q64 @ k64.transpose(-1, -2) * 0.3
    (torch.softmax(s, -1) @ v64).backward(do.double())
    o2 = (torch.softmax(s, -1) @ v64).detach()
    grads = ex.flash_attention_backward(q.double(), k.double(), v.double(), o2, torch.logsumexp(s, -1).detach(),
                                        do.double(), scale=0.3)
    for got, ref in zip(grads, (q64.grad, k64.grad, v64.grad)):
        assert torch.allclose(got, ref, atol=1e-10), "the custom scale must appear in dQ and dK"


def test_flash_backward_never_materializes_the_score_matrix():
    q, k, v = _qkv((1, 256, 8), 256, dtype=torch.float32)
    do = torch.randn(1, 256, 8)
    for causal in (False, True):
        o, lse = (t.float() for t in _ref_grads(q, k, v, do, causal)[:2])
        with MaxNumel() as probe:
            ex.flash_attention_backward(q, k, v, o, lse, do, causal=causal)
        assert probe.max <= 4 * q.numel(), f"causal={causal}: a {probe.max}-element tensor appeared"


def test_flash_backward_causal_skips_masked_tiles():
    # A fully masked tile gives P = 0 and contributes nothing, so skipping it is invisible in the
    # gradients. It is visible in the work done: count the matmul FLOPs.
    q, k, v = _qkv((2, 64, 8), 64, dtype=torch.float32)
    do = torch.randn(2, 64, 8)
    work = {}
    for causal in (False, True):
        o, lse = (t.float() for t in _ref_grads(q, k, v, do, causal)[:2])
        work[causal] = _matmul_flops(lambda: ex.flash_attention_backward(q, k, v, o, lse, do, causal=causal))
    assert work[False] >= 4 * 2 * 64 * 64 * 8, "compute the tile products with matmuls (@)"
    assert work[True] <= 0.7 * work[False], (
        f"causal backward ran {work[True] / work[False]:.0%} of the non-causal FLOPs; skipping masked tiles gives 62.5%")


def test_flash_backward_bf16_accumulates_in_float32():
    q, k, v = (t.to(torch.bfloat16) for t in _qkv((2, 3, 96, 16), 96, dtype=torch.float32, seed=2))
    do = torch.randn(2, 3, 96, 16, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    o, lse, gq, gk, gv = _ref_grads(q, k, v, do, True)
    grads = ex.flash_attention_backward(q, k, v, o.to(torch.bfloat16), lse.float(), do, causal=True)
    for name, got, ref in zip(("dq", "dk", "dv"), grads, (gq, gk, gv)):
        assert got.dtype == torch.bfloat16, f"{name} must come back in the input dtype"
        err = ((got.double() - ref).abs().max() / ref.abs().max()).item()
        assert err < 1e-2, (f"{name}: max error is {err:.3f} of its scale (bf16 rounding alone gives about 0.004): "
                            "accumulate D, P, dS and the gradient sums in float32")


# ---------------------------------------------------------------------------
# Exercise 9: BucketedDDP
# ---------------------------------------------------------------------------
class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2, self.fc3 = nn.Linear(4, 8), nn.Linear(8, 8), nn.Linear(8, 2)

    def forward(self, x):
        return self.fc3(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))


def _mlps(world):
    models = []
    for r in range(world):
        torch.manual_seed(100 + r)  # different inits on purpose: DDP must broadcast rank 0's
        models.append(_MLP().double())
    return models


def _data(n=12, seed=7):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 4, generator=g, dtype=torch.float64), torch.randn(n, 2, generator=g, dtype=torch.float64)


CAP_400B = 400 / 2**20  # bucket cap in MB that holds 400 bytes (float64 sizes below)


def _ddp_train(shim, models, x, y, steps, cap=CAP_400B, freeze=()):
    world = shim.world
    n = len(x) // world

    def rank_fn(r):
        model = models[r]
        for name, p in model.named_parameters():
            if name.split(".")[0] in freeze:
                p.requires_grad_(False)
        ddp = ex.BucketedDDP(model, bucket_size_mb=cap)
        opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
        for _ in range(steps):
            opt.zero_grad()
            with shim.phase("backward"):
                F.mse_loss(ddp(x[r * n:(r + 1) * n]), y[r * n:(r + 1) * n]).backward()
            with shim.phase("finish"):
                ddp.finish_gradient_synchronization()
            opt.step()
        return ddp, {k: t.detach().clone() for k, t in model.state_dict().items()}

    return shim.run(rank_fn)


def _reference_sgd(model, x, y, steps, freeze=()):
    for name, p in model.named_parameters():
        if name.split(".")[0] in freeze:
            p.requires_grad_(False)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    for _ in range(steps):
        opt.zero_grad()
        F.mse_loss(model(x), y).backward()
        opt.step()
    return model.state_dict()


def test_bucketed_ddp_matches_single_process_sgd(monkeypatch):
    shim = spmd(monkeypatch, ex, 3)
    models = _mlps(3)
    ref = _reference_sgd(copy.deepcopy(models[0]), *_data(), steps=3)
    out = _ddp_train(shim, models, *_data(), steps=3)
    for r, (_, state) in enumerate(out):
        for name, t in state.items():
            assert torch.allclose(t, ref[name], atol=1e-12), (
                f"rank {r} {name}: after 3 steps DDP must equal one process on the whole batch "
                "(broadcast rank 0's weights; average, don't sum)")
            assert torch.equal(t, out[0][1][name]), "replicas must stay bitwise identical"


def test_bucketed_ddp_bucket_layout(monkeypatch):
    shim = spmd(monkeypatch, ex, 2)
    out = _ddp_train(shim, _mlps(2), *_data(), steps=0)
    # float64 sizes, reversed: fc3.bias 16 B, fc3.weight 128, fc2.bias 64, fc2.weight 512, fc1.bias 64, fc1.weight 256
    assert out[0][0].buckets == [["fc3.bias", "fc3.weight", "fc2.bias"], ["fc2.weight"], ["fc1.bias", "fc1.weight"]], (
        "reverse order, greedy fill up to the cap, and an oversize parameter alone in its bucket")
    names = ["fc3.bias", "fc3.weight", "fc2.bias", "fc2.weight", "fc1.bias", "fc1.weight"]
    tiny = _ddp_train(spmd(monkeypatch, ex, 2), _mlps(2), *_data(), steps=0, cap=1e-9)[0][0].buckets
    huge = _ddp_train(spmd(monkeypatch, ex, 2), _mlps(2), *_data(), steps=0, cap=25.0)[0][0].buckets
    assert tiny == [[n] for n in names] and huge == [names]
    exact = _ddp_train(spmd(monkeypatch, ex, 2), _mlps(2), *_data(), steps=0, cap=208 / 2**20)[0][0].buckets
    assert exact == [["fc3.bias", "fc3.weight", "fc2.bias"], ["fc2.weight"], ["fc1.bias"], ["fc1.weight"]], (
        "16 + 128 + 64 = 208 bytes fits a 208-byte cap exactly: only going PAST the cap starts a new bucket")


def test_bucketed_ddp_one_all_reduce_per_bucket_during_backward(monkeypatch):
    shim = spmd(monkeypatch, ex, 2)
    _ddp_train(shim, _mlps(2), *_data(), steps=2)
    for r in range(2):
        ars = [c for c in shim.calls[r] if c.op == "all_reduce"]
        assert [c.numel for c in ars] == [26, 64, 40] * 2, (
            "one flat all-reduce per bucket per step (26, 64 and 40 elements), not one per parameter")
        assert all(c.phase == "backward" for c in ars), (
            "launch each bucket from the gradient hooks, during backward, so it overlaps the remaining compute")
        assert {c.op for c in shim.calls[r] if c.phase is None} == {"broadcast"}, "broadcast the weights at init"


def test_bucketed_ddp_skips_frozen_parameters(monkeypatch):
    shim = spmd(monkeypatch, ex, 2)
    models = _mlps(2)
    ref = _reference_sgd(copy.deepcopy(models[0]), *_data(), steps=2, freeze=("fc1",))
    out = _ddp_train(shim, models, *_data(), steps=2, freeze=("fc1",))
    assert out[0][0].buckets == [["fc3.bias", "fc3.weight", "fc2.bias"], ["fc2.weight"]]
    assert sum(c.numel for c in shim.calls[0] if c.op == "all_reduce") == 2 * (26 + 64)
    assert models[0].fc1.weight.grad is None
    for name, t in out[1][1].items():
        assert torch.allclose(t, ref[name], atol=1e-12), name


# ---------------------------------------------------------------------------
# Exercise 10: ZeroOneAdamW
# ---------------------------------------------------------------------------
def _small_model():
    torch.manual_seed(3)
    return nn.Sequential(nn.Linear(5, 3), nn.Tanh(), nn.Linear(3, 2)).double()  # 26 parameters


def _zero_train(shim, x, y, steps=3, lr=1e-2, wd=0.1, eps=1e-8):
    world, base = shim.world, _small_model()
    models = [copy.deepcopy(base) for _ in range(world)]
    n = len(x) // world

    def rank_fn(r):
        opt = ex.ZeroOneAdamW(models[r].parameters(), lr=lr, weight_decay=wd, eps=eps)
        for _ in range(steps):
            opt.zero_grad()
            F.mse_loss(models[r](x[r * n:(r + 1) * n]), y[r * n:(r + 1) * n]).backward()
            opt.step()
        return opt.state_numel(), [p.detach().clone() for p in models[r].parameters()]

    return shim.run(rank_fn)


def _reference_adamw(x, y, steps=3, lr=1e-2, wd=0.1, eps=1e-8):
    model = _small_model()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, eps=eps)
    for _ in range(steps):
        opt.zero_grad()
        F.mse_loss(model(x), y).backward()
        opt.step()
    return [p.detach() for p in model.parameters()]


def _zdata(n=12):
    g = torch.Generator().manual_seed(11)
    return torch.randn(n, 5, generator=g, dtype=torch.float64), torch.randn(n, 2, generator=g, dtype=torch.float64)


@pytest.mark.parametrize("world", [1, 2, 3, 4])
def test_zero1_matches_full_batch_adamw(monkeypatch, world):
    x, y = _zdata()
    out = _zero_train(spmd(monkeypatch, ex, world), x, y)
    ref = _reference_adamw(x, y)
    for r, (_, params) in enumerate(out):
        for got, want in zip(params, ref):
            assert torch.allclose(got, want, atol=1e-12), (
                f"world {world}, rank {r}: sharded AdamW must equal AdamW on the full batch "
                "(26 parameters: odd world sizes need padding)")
    for r in range(1, world):
        for a, b in zip(out[r][1], out[0][1]):
            assert torch.equal(a, b), "all ranks must end bitwise equal (they all-gather the same shards)"


def test_zero1_averages_rather_than_sums(monkeypatch):
    # Adam hides a gradient that is world x too big (m / sqrt(v) cancels the scale), unless eps is
    # comparable to |g|. With eps = 1 the update depends on the scale, so a missing "/ world" shows.
    x, y = _zdata()
    out = _zero_train(spmd(monkeypatch, ex, 3), x, y, eps=1.0)
    for got, want in zip(out[0][1], _reference_adamw(x, y, eps=1.0)):
        assert torch.allclose(got, want, atol=1e-12), "divide the reduce-scattered gradient by the world size"


def test_zero1_one_reduce_scatter_and_one_all_gather_per_step(monkeypatch):
    shim = spmd(monkeypatch, ex, 3)
    _zero_train(shim, *_zdata(), steps=2)
    for r in range(3):
        assert shim.ops(r) == ["reduce_scatter_tensor", "all_gather_into_tensor"] * 2, (
            f"rank {r} issued {shim.ops(r)}: ZeRO-1 needs exactly one reduce-scatter and one all-gather per step")
        assert [c.numel for c in shim.calls[r]] == [27] * 4, (
            "both collectives move the padded flat buffer: 3 * ceil(26 / 3) = 27 elements, like one all-reduce")


def test_zero1_state_is_sharded(monkeypatch):
    for world, expect in ((1, 52), (3, 18), (4, 14)):
        out = _zero_train(spmd(monkeypatch, ex, world), *_zdata(), steps=1)
        assert [s for s, _ in out] == [expect] * world, (
            f"world {world}: each rank keeps exp_avg and exp_avg_sq for its shard only, 2 * ceil(26 / world)")


def test_zero1_skips_frozen_parameters(monkeypatch):
    shim = spmd(monkeypatch, ex, 2)
    model = _small_model()
    model[0].weight.requires_grad_(False)  # 15 frozen, 11 trainable -> shard 6, padded 12

    def rank_fn(r):
        m = copy.deepcopy(model)
        opt = ex.ZeroOneAdamW(m.parameters())
        F.mse_loss(m(torch.ones(2, 5, dtype=torch.float64)), torch.zeros(2, 2, dtype=torch.float64)).backward()
        opt.step()
        return opt.state_numel(), m[0].weight.detach().clone()

    out = shim.run(rank_fn)
    assert [s for s, _ in out] == [12, 12] and [c.numel for c in shim.calls[0]] == [12, 12]
    assert torch.equal(out[0][1], model[0].weight), "frozen parameters must not change"


_GLOO_WORKER = textwrap.dedent('''
    import datetime, importlib.util, json, sys
    import torch, torch.distributed as dist, torch.nn as nn
    path, rank, world, port, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
    spec = importlib.util.spec_from_file_location("w10_exercises", path)
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=30))
    try:
        torch.manual_seed(3)
        model = nn.Sequential(nn.Linear(5, 3), nn.Tanh(), nn.Linear(3, 2)).double()
        g = torch.Generator().manual_seed(11)
        x = torch.randn(12, 5, generator=g, dtype=torch.float64)
        y = torch.randn(12, 2, generator=g, dtype=torch.float64)
        opt = ex.ZeroOneAdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
        n = len(x) // world
        for _ in range(3):
            opt.zero_grad()
            nn.functional.mse_loss(model(x[rank * n:(rank + 1) * n]), y[rank * n:(rank + 1) * n]).backward()
            opt.step()
        with open(out, "w") as f:
            json.dump({"params": [p.detach().reshape(-1).tolist() for p in model.parameters()],
                       "state_numel": opt.state_numel()}, f)
    finally:
        dist.destroy_process_group()
''')


def test_zero1_on_two_real_gloo_processes(tmp_path):
    script = tmp_path / "worker.py"
    script.write_text(_GLOO_WORKER)
    env = dict(os.environ, GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo")
    src = str(mlgrade.source_path(__file__))
    for _attempt in range(3):  # retry only if another process grabbed the port between release and bind
        with socket.socket() as s:  # a free port on loopback; released before the workers bind it
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        procs = [subprocess.Popen([sys.executable, str(script), src, str(r), "2", str(port), str(tmp_path / f"r{r}.json")],
                                  env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for r in range(2)]
        errs = []
        try:
            for p in procs:
                _, err = p.communicate(timeout=120)
                errs.append(err)
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
        if all(p.returncode == 0 for p in procs) or not any("address already in use" in e.lower() for e in errs):
            break
    assert all(p.returncode == 0 for p in procs), "a gloo worker failed:\n" + "\n".join(e[-1500:] for e in errs)
    ref = _reference_adamw(*_zdata())
    for r in range(2):
        got = json.loads((tmp_path / f"r{r}.json").read_text())
        assert got["state_numel"] == 26, "2 ranks: each holds 2 * 13 state elements"
        for g, want in zip(got["params"], ref):
            assert torch.allclose(torch.tensor(g, dtype=torch.float64), want.reshape(-1), atol=1e-12), (
                f"rank {r}: real torch.distributed (gloo) result differs from full-batch AdamW")


# ---------------------------------------------------------------------------
# Debug drill D1: debug_flash_causal
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n", [17, 40, 64])
def test_debug_flash_causal_matches_sdpa(n):
    torch.manual_seed(n)
    q, k, v = (torch.randn(2, 3, n, 16) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    got = dbg_flash.causal_flash_forward(q, k, v)
    assert torch.allclose(got, ref, atol=1e-5), (
        f"rows past the first tile are wrong (max error {(got - ref).abs().max():.2e}): what does the mask compare?")


def test_debug_flash_causal_later_rows_see_earlier_tiles():
    q, k = torch.zeros(1, 1, 32, 4), torch.zeros(1, 1, 32, 4)  # uniform attention over the allowed keys
    j = torch.arange(32.0)
    v = (j**2).view(1, 1, 32, 1).expand(1, 1, 32, 4).contiguous()
    o = dbg_flash.causal_flash_forward(q, k, v)
    # query i averages j^2 over keys 0..i: i (2i + 1) / 6
    assert torch.allclose(o[0, 0, :, 0], j * (2 * j + 1) / 6, atol=1e-3), (
        "query 17 must average j^2 over keys 0..17 (output 99.17): which keys does it actually see?")


# ---------------------------------------------------------------------------
# Debug drill D2: debug_ddp_grads
# ---------------------------------------------------------------------------
def _full_batch_grads(x, y):
    model = dbg_ddp.make_model()
    F.mse_loss(model(x), y).backward()
    return [p.grad.clone() for p in model.parameters()]


@pytest.mark.parametrize("world", [2, 4])
def test_debug_ddp_grads_sync_gives_global_mean_gradient(monkeypatch, world):
    shim = spmd(monkeypatch, dbg_ddp, world)
    x, y = dbg_ddp.make_problem()
    ref = _full_batch_grads(x, y)
    n = len(x) // world

    models = [dbg_ddp.make_model() for _ in range(world)]  # built here: torch's RNG is not thread-local

    def step(r):
        F.mse_loss(models[r](x[r * n:(r + 1) * n]), y[r * n:(r + 1) * n]).backward()
        dbg_ddp.sync_gradients(models[r])
        return [p.grad.clone() for p in models[r].parameters()]

    for grads in shim.run(step):
        for g, want in zip(grads, ref):
            assert torch.allclose(g, want, atol=1e-6), (
                f"after the sync, grads are {(g.norm() / want.norm()).item():.2f}x the global-batch gradient")


def test_debug_ddp_grads_norm_does_not_depend_on_world_size(monkeypatch):
    x, y = dbg_ddp.make_problem()
    norms = {}
    for world in (1, 4):
        shim = spmd(monkeypatch, dbg_ddp, world)
        models = [dbg_ddp.make_model() for _ in range(world)]
        opts = [torch.optim.SGD(m.parameters(), lr=0.1) for m in models]
        n = len(x) // world
        res = shim.run(lambda r: dbg_ddp.train_step(models[r], opts[r], x[r * n:(r + 1) * n], y[r * n:(r + 1) * n]))
        norms[world] = res[0][1]
    assert norms[4] == pytest.approx(norms[1], rel=1e-5), (
        f"grad norm {norms[1]:.3f} on 1 rank but {norms[4]:.3f} on 4: the sync must AVERAGE")
