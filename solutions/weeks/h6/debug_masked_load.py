"""Tiled attention forward, written the way a Triton kernel loads its tiles (fixed).

Symptom: the causal output always matches a plain softmax reference to 1e-6.
The non-causal output matches only when the sequence length is a multiple of
64; for N = 100 it is off by up to about 0.1, and the logsumexp comes out too
large. Nothing crashes and nothing is NaN.

The bug: masked_load pads the last key block with zeros (Triton's
`other=0.0`), and a zero key gives a score of 0, not -inf. Those padded keys
then take softmax weight. The causal mask happened to hide them, because a
padded key's index is past every real query's index. Fix: mask the scores of
padded keys to -inf.
"""
import math

import numpy as np

BLOCK_M = 64
BLOCK_N = 64
LOG2E = 1.4426950408889634


def masked_load(x, start, size, other=0.0):
    """Like tl.load(ptr + offs, mask=offs < n, other=other): rows past the end read `other`."""
    n, d = x.shape
    offs = start + np.arange(size)
    valid = offs < n
    out = np.full((size, d), other, dtype=x.dtype)
    out[valid] = x[offs[valid]]
    return out, offs, valid


def attention_forward(q, k, v, causal=False):
    """q, k, v: (N, d) float32. Returns o (N, d) and the natural-log lse (N,)."""
    n, d = q.shape
    qk_scale = LOG2E / math.sqrt(d)
    o = np.zeros((n, d), np.float32)
    lse = np.zeros(n, np.float32)
    for start_m in range(0, n, BLOCK_M):
        qb, offs_m, valid_m = masked_load(q, start_m, BLOCK_M)
        m_i = np.full(BLOCK_M, -np.inf, np.float32)
        l_i = np.zeros(BLOCK_M, np.float32)
        acc = np.zeros((BLOCK_M, d), np.float32)
        hi = min(n, start_m + BLOCK_M) if causal else n
        for start_n in range(0, hi, BLOCK_N):
            kb, offs_n, valid_n = masked_load(k, start_n, BLOCK_N)
            vb, _, _ = masked_load(v, start_n, BLOCK_N)
            s = (qb @ kb.T) * qk_scale
            s = np.where(valid_n[None, :], s, -np.inf)       # FIX: padded keys get -inf, not 0
            if causal:
                s = np.where(offs_m[:, None] >= offs_n[None, :], s, -np.inf)
            m_new = np.maximum(m_i, s.max(axis=1))
            alpha = np.exp2(m_i - m_new)
            p = np.exp2(s - m_new[:, None])
            l_i = l_i * alpha + p.sum(axis=1)
            acc = acc * alpha[:, None] + p @ vb
            m_i = m_new
        rows = offs_m[valid_m]
        o[rows] = (acc / l_i[:, None])[valid_m]
        lse[rows] = ((m_i + np.log2(l_i)) / LOG2E)[valid_m]
    return o, lse
