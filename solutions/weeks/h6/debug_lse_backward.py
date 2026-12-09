"""Attention as a torch.autograd.Function with a tiled forward and backward (fixed).

Symptom: the forward matches F.scaled_dot_product_attention to 1e-10, but
torch.autograd.gradcheck fails. Every gradient is wrong, and dV is too large:
each query row's contribution to dV is multiplied by a different factor
(greater than 1). Changing the block size or the dtype does not help.

The bug: the forward saved the running row max m for the backward instead of
the logsumexp L = m + log(l). exp(S - m) is the *unnormalized* softmax, off by
the row sum l. FlashAttention-2 saves the single statistic L precisely so that
the backward can rebuild the normalized P with one exp.
"""
import math

import torch


class TiledAttention(torch.autograd.Function):
    """apply(q, k, v, block) with q, k, v of shape (N, d)."""

    @staticmethod
    def forward(ctx, q, k, v, block=16):
        n, d = q.shape
        scale = 1.0 / math.sqrt(d)
        m = torch.full((n,), -math.inf, dtype=q.dtype)
        l = torch.zeros(n, dtype=q.dtype)
        acc = torch.zeros_like(q)
        for c0 in range(0, n, block):                    # online softmax over key blocks
            s = q @ k[c0:c0 + block].T * scale
            m_new = torch.maximum(m, s.amax(dim=1))
            alpha = torch.exp(m - m_new)
            p = torch.exp(s - m_new[:, None])
            l = l * alpha + p.sum(dim=1)
            acc = acc * alpha[:, None] + p @ v[c0:c0 + block]
            m = m_new
        o = acc / l[:, None]
        lse = m + torch.log(l)                           # FIX: save L, not the row max m
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.block = block
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        n, d = q.shape
        scale = 1.0 / math.sqrt(d)
        delta = (do * o).sum(dim=1)                      # D = rowsum(dO * O)
        dq = torch.zeros_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)
        for c0 in range(0, n, ctx.block):
            kb, vb = k[c0:c0 + ctx.block], v[c0:c0 + ctx.block]
            p = torch.exp(q @ kb.T * scale - lse[:, None])   # recompute P from L
            dv[c0:c0 + ctx.block] = p.T @ do
            dp = do @ vb.T
            ds = p * (dp - delta[:, None])
            dq += ds @ kb * scale
            dk[c0:c0 + ctx.block] = ds.T @ q * scale
        return dq, dk, dv, None
