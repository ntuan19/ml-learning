"""Week H6 build: FlashAttention-2 forward and backward in Triton (reference solution).

Shapes: q is (B, H, N, D) or (B, N, D); k and v are (B, Hkv, N, D) or (B, N, D),
with H a multiple of Hkv (grouped-query attention). Self-attention only
(queries and keys have the same length N), so the causal mask is j <= i.
D must be 16, 32, 64 or 128. N can be anything.

The backward pass is the deterministic two-kernel design: one kernel owns dK
and dV (key blocks outside, query blocks inside, summing over the query heads
of its group), one owns dQ (query blocks outside). No atomics.

Usage (on a CUDA GPU, Ampere or newer for bf16):
    python starter.py --check              # correctness against PyTorch (flash-attn error rule)
    python starter.py --bench              # speed vs SDPA's flash backend, memory, determinism
    python starter.py --check --bench --out results.json
    python ../evaluate.py results.json     # PASS / FAIL per target
"""
from __future__ import annotations

import argparse
import json
import math

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453


# ---------------------------------------------------------------------------
# Forward
# ---------------------------------------------------------------------------
@triton.jit
def _attn_fwd_inner(acc, l_i, m_i, q, k_base, v_base, stride_kn, stride_vn,
                    offs_m, offs_n, offs_d, N, qk_scale, lo, hi,
                    BLOCK_N: tl.constexpr, MASKED: tl.constexpr, CAUSAL: tl.constexpr):
    """Online softmax over key blocks [lo, hi). Scores are in log2 units."""
    for start_n in range(lo, hi, BLOCK_N):
        cols = start_n + offs_n
        if MASKED:
            k = tl.load(k_base + cols[:, None] * stride_kn + offs_d[None, :],
                        mask=(cols < N)[:, None], other=0.0)
            v = tl.load(v_base + cols[:, None] * stride_vn + offs_d[None, :],
                        mask=(cols < N)[:, None], other=0.0)
        else:
            k = tl.load(k_base + cols[:, None] * stride_kn + offs_d[None, :])
            v = tl.load(v_base + cols[:, None] * stride_vn + offs_d[None, :])
        s = tl.dot(q, tl.trans(k)) * qk_scale
        if MASKED:
            # Padded keys must get -inf, not the 0 that the masked load put there.
            valid = (cols < N)[None, :]
            if CAUSAL:
                valid = valid & (offs_m[:, None] >= cols[None, :])
            s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2(m_i - m_new)            # rescale what we have so far
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v.dtype), v, acc)          # O stays unnormalized (FA2)
        m_i = m_new
    return acc, l_i, m_i


@triton.jit
def _attn_fwd(Q, K, V, O, L,
              stride_qb, stride_qh, stride_qn,
              stride_kb, stride_kh, stride_kn,
              stride_vb, stride_vh, stride_vn,
              stride_ob, stride_oh, stride_on,
              stride_lb, stride_lh,
              H, GROUP, N, qk_scale,
              HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
              CAUSAL: tl.constexpr):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = (off_bh // H).to(tl.int64)                # int64: B*H*N*D can pass 2^31
    off_h = off_bh % H
    off_hk = off_h // GROUP                           # GQA: the K/V head this query head reads
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < N

    q = tl.load(Q + off_b * stride_qb + off_h * stride_qh + offs_m[:, None] * stride_qn + offs_d[None, :],
                mask=m_mask[:, None], other=0.0)
    k_base = K + off_b * stride_kb + off_hk * stride_kh
    v_base = V + off_b * stride_vb + off_hk * stride_vh

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)

    if CAUSAL:
        # Stage 1: key blocks strictly left of the diagonal block, no mask needed.
        acc, l_i, m_i = _attn_fwd_inner(acc, l_i, m_i, q, k_base, v_base, stride_kn, stride_vn,
                                        offs_m, offs_n, offs_d, N, qk_scale, 0, start_m * BLOCK_M,
                                        BLOCK_N, False, CAUSAL)
        # Stage 2: the diagonal block, masked (causal and bounds).
        acc, l_i, m_i = _attn_fwd_inner(acc, l_i, m_i, q, k_base, v_base, stride_kn, stride_vn,
                                        offs_m, offs_n, offs_d, N, qk_scale, start_m * BLOCK_M,
                                        (start_m + 1) * BLOCK_M, BLOCK_N, True, CAUSAL)
    else:
        n_full = (N // BLOCK_N) * BLOCK_N
        acc, l_i, m_i = _attn_fwd_inner(acc, l_i, m_i, q, k_base, v_base, stride_kn, stride_vn,
                                        offs_m, offs_n, offs_d, N, qk_scale, 0, n_full,
                                        BLOCK_N, False, CAUSAL)
        acc, l_i, m_i = _attn_fwd_inner(acc, l_i, m_i, q, k_base, v_base, stride_kn, stride_vn,
                                        offs_m, offs_n, offs_d, N, qk_scale, n_full, N,
                                        BLOCK_N, True, CAUSAL)

    acc = acc / l_i[:, None]                          # normalize once (FA2)
    lse = (m_i + tl.math.log2(l_i)) * 0.6931471805599453   # natural-log logsumexp
    tl.store(O + off_b * stride_ob + off_h * stride_oh + offs_m[:, None] * stride_on + offs_d[None, :],
             acc.to(O.dtype.element_ty), mask=m_mask[:, None])
    tl.store(L + off_b * stride_lb + off_h * stride_lh + offs_m, lse, mask=m_mask)


# ---------------------------------------------------------------------------
# Backward
# ---------------------------------------------------------------------------
@triton.jit
def _bwd_preprocess(O, DO, Delta,
                    stride_ob, stride_oh, stride_on,
                    stride_db, stride_dh, stride_dn,
                    stride_lb, stride_lh,
                    H, N, HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr):
    """Delta_i = rowsum(dO_i * O_i), the D of FA2 section 2.3.2."""
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = (off_bh // H).to(tl.int64)
    off_h = off_bh % H
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < N
    o = tl.load(O + off_b * stride_ob + off_h * stride_oh + offs_m[:, None] * stride_on + offs_d[None, :],
                mask=m_mask[:, None], other=0.0).to(tl.float32)
    do = tl.load(DO + off_b * stride_db + off_h * stride_dh + offs_m[:, None] * stride_dn + offs_d[None, :],
                 mask=m_mask[:, None], other=0.0).to(tl.float32)
    tl.store(Delta + off_b * stride_lb + off_h * stride_lh + offs_m, tl.sum(o * do, 1), mask=m_mask)


@triton.jit
def _bwd_dkdv(Q, K, V, DO, L, Delta, DK, DV,
              stride_qb, stride_qh, stride_qn,
              stride_kb, stride_kh, stride_kn,
              stride_lb, stride_lh,
              HKV, GROUP, N, sm_scale,
              HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
              CAUSAL: tl.constexpr):
    """One program per (key block, K/V head): it alone writes dK and dV for its rows.

    q, do, o, dq share strides (stride_q*); k, v, dk, dv share strides (stride_k*).
    Works with transposed tiles: S^T = K Q^T, so dV += P^T dO is a plain dot.
    """
    start_n = tl.program_id(0)
    off_bhk = tl.program_id(1)
    off_b = (off_bhk // HKV).to(tl.int64)
    off_hk = off_bhk % HKV
    offs_n = start_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m0 = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    n_mask = offs_n < N
    kv_off = off_b * stride_kb + off_hk * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :]
    k = tl.load(K + kv_off, mask=n_mask[:, None], other=0.0)
    v = tl.load(V + kv_off, mask=n_mask[:, None], other=0.0)
    dk = tl.zeros([BLOCK_N, HEAD_DIM], tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    # Causal: query rows above this key block see none of it, so start at the diagonal.
    if CAUSAL:
        lo = start_n * BLOCK_N                        # a multiple of BLOCK_M (BLOCK_N % BLOCK_M == 0)
    else:
        lo = 0
    for g in range(0, GROUP):                         # GQA: every query head that shares this K/V head
        off_h = off_hk * GROUP + g
        q_base = off_b * stride_qb + off_h * stride_qh
        l_base = off_b * stride_lb + off_h * stride_lh
        for start_m in range(lo, N, BLOCK_M):
            offs_m = start_m + offs_m0
            m_mask = offs_m < N
            q_off = q_base + offs_m[:, None] * stride_qn + offs_d[None, :]
            q = tl.load(Q + q_off, mask=m_mask[:, None], other=0.0)
            do = tl.load(DO + q_off, mask=m_mask[:, None], other=0.0)
            lse = tl.load(L + l_base + offs_m, mask=m_mask, other=0.0)
            di = tl.load(Delta + l_base + offs_m, mask=m_mask, other=0.0)
            s_t = tl.dot(k, tl.trans(q)) * qk_scale                       # (BLOCK_N, BLOCK_M)
            p_t = tl.math.exp2(s_t - lse[None, :] * 1.4426950408889634)   # P^T from L alone
            valid = n_mask[:, None] & m_mask[None, :]
            if CAUSAL:
                valid = valid & (offs_m[None, :] >= offs_n[:, None])
            p_t = tl.where(valid, p_t, 0.0)
            dv += tl.dot(p_t.to(do.dtype), do)                            # dV += P^T dO
            dp_t = tl.dot(v, tl.trans(do))                                # dP^T = V dO^T
            ds_t = p_t * (dp_t - di[None, :])                             # dS = P * (dP - D)
            dk += tl.dot(ds_t.to(q.dtype), q)                             # dK += dS^T Q
    dk *= sm_scale
    tl.store(DK + kv_off, dk.to(DK.dtype.element_ty), mask=n_mask[:, None])
    tl.store(DV + kv_off, dv.to(DV.dtype.element_ty), mask=n_mask[:, None])


@triton.jit
def _bwd_dq(Q, K, V, DO, L, Delta, DQ,
            stride_qb, stride_qh, stride_qn,
            stride_kb, stride_kh, stride_kn,
            stride_lb, stride_lh,
            H, GROUP, N, sm_scale,
            HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
            CAUSAL: tl.constexpr):
    """One program per (query block, query head): it alone writes dQ for its rows."""
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = (off_bh // H).to(tl.int64)
    off_h = off_bh % H
    off_hk = off_h // GROUP
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n0 = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < N
    q_off = off_b * stride_qb + off_h * stride_qh + offs_m[:, None] * stride_qn + offs_d[None, :]
    q = tl.load(Q + q_off, mask=m_mask[:, None], other=0.0)
    do = tl.load(DO + q_off, mask=m_mask[:, None], other=0.0)
    l_off = off_b * stride_lb + off_h * stride_lh + offs_m
    lse = tl.load(L + l_off, mask=m_mask, other=0.0)
    di = tl.load(Delta + l_off, mask=m_mask, other=0.0)
    kv_base = off_b * stride_kb + off_hk * stride_kh
    dq = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    qk_scale = sm_scale * 1.4426950408889634
    if CAUSAL:
        hi = (start_m + 1) * BLOCK_M                  # keys right of the diagonal are never seen
    else:
        hi = N
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + offs_n0
        n_mask = offs_n < N
        kv_off = kv_base + offs_n[:, None] * stride_kn + offs_d[None, :]
        k = tl.load(K + kv_off, mask=n_mask[:, None], other=0.0)
        v = tl.load(V + kv_off, mask=n_mask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        p = tl.math.exp2(s - lse[:, None] * 1.4426950408889634)
        valid = m_mask[:, None] & n_mask[None, :]
        if CAUSAL:
            valid = valid & (offs_m[:, None] >= offs_n[None, :])
        p = tl.where(valid, p, 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - di[:, None])
        dq += tl.dot(ds.to(k.dtype), k)                                   # dQ += dS K
    dq *= sm_scale
    tl.store(DQ + q_off, dq.to(DQ.dtype.element_ty), mask=m_mask[:, None])


# ---------------------------------------------------------------------------
# Python side
# ---------------------------------------------------------------------------
def _dims(t):
    """(B, H, N, D) and (stride_b, stride_h, stride_n) for a 3-D or 4-D tensor."""
    assert t.stride(-1) == 1, "the last dimension must be contiguous"
    if t.dim() == 3:
        return (t.shape[0], 1, t.shape[1], t.shape[2]), (t.stride(0), 0, t.stride(1))
    return tuple(t.shape), (t.stride(0), t.stride(1), t.stride(2))


def _lse_strides(lse):
    return (lse.stride(0), 0) if lse.dim() == 2 else (lse.stride(0), lse.stride(1))


def _fwd_config(dtype, d):
    # fp32 tiles are twice as large in shared memory, so use smaller ones.
    if dtype == torch.float32:
        return dict(BLOCK_M=64, BLOCK_N=32, num_warps=4, num_stages=2)
    if d <= 64:
        return dict(BLOCK_M=128, BLOCK_N=64, num_warps=4, num_stages=3)
    return dict(BLOCK_M=128, BLOCK_N=32, num_warps=8, num_stages=2)


BWD = dict(BLOCK_M1=32, BLOCK_N1=64, BLOCK_M2=64, BLOCK_N2=32, num_warps=4, num_stages=2)


class FlashAttentionTriton(torch.autograd.Function):
    """apply(q, k, v, is_causal=False) -> o. Saves exactly one logsumexp tensor."""

    @staticmethod
    def forward(ctx, q, k, v, is_causal=False):
        q, k, v = (t.contiguous() for t in (q, k, v))   # so o, do, dq share q's strides, dk, dv share k's
        (b, h, n, d), sq = _dims(q)
        (_, hkv, nk, _), sk = _dims(k)
        _, sv = _dims(v)
        assert n == nk, "self-attention only: queries and keys must have the same length"
        assert h % hkv == 0 and d in (16, 32, 64, 128)
        o = torch.empty_like(q)
        lse = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)   # (B, N) or (B, H, N)
        _, so = _dims(o)
        cfg = _fwd_config(q.dtype, d)
        grid = (triton.cdiv(n, cfg["BLOCK_M"]), b * h)
        _attn_fwd[grid](q, k, v, o, lse, *sq, *sk, *sv, *so, *_lse_strides(lse),
                        h, h // hkv, n, LOG2E / math.sqrt(d),
                        HEAD_DIM=d, BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"], CAUSAL=is_causal,
                        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.is_causal = is_causal
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        do = do.contiguous()
        (b, h, n, d), sq = _dims(q)
        (_, hkv, _, _), sk = _dims(k)
        assert q.stride() == o.stride() == do.stride() and k.stride() == v.stride()
        sl = _lse_strides(lse)
        delta = torch.empty_like(lse)
        pre = 64
        _bwd_preprocess[(triton.cdiv(n, pre), b * h)](o, do, delta, *sq, *sq, *sl, h, n,
                                                      HEAD_DIM=d, BLOCK_M=pre)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        c = BWD
        _bwd_dkdv[(triton.cdiv(n, c["BLOCK_N1"]), b * hkv)](
            q, k, v, do, lse, delta, dk, dv, *sq, *sk, *sl, hkv, h // hkv, n, 1.0 / math.sqrt(d),
            HEAD_DIM=d, BLOCK_M=c["BLOCK_M1"], BLOCK_N=c["BLOCK_N1"], CAUSAL=ctx.is_causal,
            num_warps=c["num_warps"], num_stages=c["num_stages"])
        _bwd_dq[(triton.cdiv(n, c["BLOCK_M2"]), b * h)](
            q, k, v, do, lse, delta, dq, *sq, *sk, *sl, h, h // hkv, n, 1.0 / math.sqrt(d),
            HEAD_DIM=d, BLOCK_M=c["BLOCK_M2"], BLOCK_N=c["BLOCK_N2"], CAUSAL=ctx.is_causal,
            num_warps=c["num_warps"], num_stages=c["num_stages"])
        return dq, dk, dv, None


def flash_attention(q, k, v, is_causal=False):
    return FlashAttentionTriton.apply(q, k, v, is_causal)


# ---------------------------------------------------------------------------
# Harness (complete in the starter too): correctness, speed, memory, determinism
# ---------------------------------------------------------------------------
def reference(q, k, v, is_causal):
    """Plain PyTorch attention in the dtype of its inputs (materializes N x N)."""
    g = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(g, dim=1)
    v = v.repeat_interleave(g, dim=1)
    s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    if is_causal:
        n = q.shape[-2]
        s = s.masked_fill(torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1), float("-inf"))
    return torch.softmax(s.float(), dim=-1).to(q.dtype) @ v


def _grads(fn, q, k, v, do, causal):
    q, k, v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    out = fn(q, k, v, causal)
    out.backward(do)
    return out.detach(), q.grad, k.grad, v.grad


CHECK_CONFIGS = [  # (B, H, Hkv, N, D, causal)
    (2, 8, 8, 1024, 64, False), (2, 8, 8, 1024, 64, True), (2, 8, 2, 1000, 64, True),
    (1, 4, 1, 777, 128, False), (1, 4, 4, 2048, 128, True), (3, 6, 3, 333, 32, True),
]


def check(dtype=torch.bfloat16):
    """flash-attn's rule: our error vs an fp32 reference may be at most 2x (output)
    or 3x (gradients) the error of plain PyTorch run in the same low precision."""
    rows = []
    for b, h, hkv, n, d, causal in CHECK_CONFIGS:
        torch.manual_seed(0)
        q = torch.randn(b, h, n, d, device="cuda", dtype=dtype)
        k = torch.randn(b, hkv, n, d, device="cuda", dtype=dtype)
        v = torch.randn(b, hkv, n, d, device="cuda", dtype=dtype)
        do = torch.randn(b, h, n, d, device="cuda", dtype=dtype)
        ref = _grads(reference, q.float(), k.float(), v.float(), do.float(), causal)
        pt = _grads(reference, q, k, v, do, causal)
        ours = _grads(flash_attention, q, k, v, do, causal)
        row = {"config": [b, h, hkv, n, d, causal]}
        for name, r, p, o in zip(["out", "dq", "dk", "dv"], ref, pt, ours):
            row[name] = [(o.float() - r).abs().max().item(), (p.float() - r).abs().max().item()]
        rows.append(row)
        print(row)
    return {"dtype": str(dtype).replace("torch.", ""), "rows": rows}


def _time_ms(fn, warmup=10, reps=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps


def bench(b=4, h=16, n=4096, d=64, dtype=torch.bfloat16):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    import torch.nn.functional as F

    torch.manual_seed(0)
    q, k, v, do = (torch.randn(b, h, n, d, device="cuda", dtype=dtype) for _ in range(4))
    qg, kg, vg = (t.clone().requires_grad_() for t in (q, k, v))

    def sdpa(q_, k_, v_):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(q_, k_, v_, is_causal=True)

    def fb(fn):
        def run():
            out = fn(qg, kg, vg)
            out.backward(do)
            qg.grad = kg.grad = vg.grad = None
        return run

    res = {
        "shape": [b, h, n, d], "dtype": str(dtype).replace("torch.", ""), "causal": True,
        "gpu": torch.cuda.get_device_name(),
        "fwd_ms": _time_ms(lambda: flash_attention(q, k, v, True)),
        "sdpa_fwd_ms": _time_ms(lambda: sdpa(q, k, v)),
        "fwdbwd_ms": _time_ms(fb(lambda a, b_, c: flash_attention(a, b_, c, True))),
        "sdpa_fwdbwd_ms": _time_ms(fb(sdpa)),
    }

    # Memory at long context: q, k, v, do exist first; count only what attention adds.
    n_long = 16384
    q, k, v, do = (torch.randn(1, h, n_long, d, device="cuda", dtype=dtype) for _ in range(4))
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    flash_attention(q, k, v, True).backward(do)
    torch.cuda.synchronize()
    res["memory"] = {"n": n_long, "peak_extra_bytes": torch.cuda.max_memory_allocated() - base,
                     "q_bytes": q.numel() * q.element_size()}

    # Determinism: two backward passes must agree bit for bit.
    torch.manual_seed(1)
    q, k, v, do = (torch.randn(2, 8, 2048, 64, device="cuda", dtype=dtype) for _ in range(4))
    g1 = _grads(flash_attention, q, k, v, do, True)
    g2 = _grads(flash_attention, q, k, v, do, True)
    res["deterministic"] = all(torch.equal(a, b_) for a, b_ in zip(g1[1:], g2[1:]))
    print(res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()
    out = {}
    if args.check:
        out["check"] = check()
    if args.bench:
        out["bench"] = bench()
    if out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
