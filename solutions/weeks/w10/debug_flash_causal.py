"""Debug drill D1 (fixed): a tiled causal attention forward pass (FlashAttention style).

Setting: causal self-attention (Nq = Nk = N) computed tile by tile, keeping a
running row max and row sum per query, as in FlashAttention. Key tiles that
lie entirely to the right of the diagonal are skipped. The check is PyTorch's
scaled_dot_product_attention with is_causal=True.

Symptom: for N <= 16 (a single tile) it matches SDPA to 1e-6. At N = 40 the
first 16 query rows still match exactly, but later rows are off by order 1,
and the same happens at N = 100. The outputs are finite and look like ordinary
attention outputs; nothing is NaN and nothing raises. Find the one silent bug and fix it.
Run `python weeks/w10/debug_flash_causal.py`.

The bug: the causal mask compared TILE-LOCAL indices, arange(qe - qs) against
arange(ke - ks). That is right only on diagonal tiles, where qs == ks. On a
tile below the diagonal (ks < qs) every key comes before every query, so
nothing should be masked, but the local comparison still masked the upper
triangle. Query 16, for example, lost keys 1-15. With one tile (N <= 16)
every tile is a diagonal tile, which is why short tests passed. Fix: compare
global positions, qs + i against ks + j. When Nq != Nk, flash-attn 2.1 and
later also shift the query positions by Nk - Nq (bottom-right alignment).
"""
import math

import torch
import torch.nn.functional as F

BLOCK = 16


def causal_flash_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
    """q, k, v: (batch, heads, N, d) float32. Returns causal attention, (batch, heads, N, d)."""
    n, d = q.shape[-2], q.shape[-1]
    scale = 1.0 / math.sqrt(d)
    o = torch.empty_like(q)
    for qs in range(0, n, block):
        qe = min(qs + block, n)
        qi = q[..., qs:qe, :]
        m = torch.full(qi.shape[:-1], float("-inf"))
        l = torch.zeros(qi.shape[:-1])
        acc = torch.zeros_like(qi)
        for ks in range(0, qe, block):  # tiles right of the diagonal are fully masked: skip them
            ke = min(ks + block, n)
            s = qi @ k[..., ks:ke, :].transpose(-1, -2) * scale
            rows = torch.arange(qs, qe).unsqueeze(-1)  # FIX: global query positions
            cols = torch.arange(ks, ke).unsqueeze(0)  # FIX: global key positions
            s = s.masked_fill(cols > rows, float("-inf"))  # a key may not come after its query
            m_new = torch.maximum(m, s.amax(dim=-1))
            p = torch.exp(s - m_new.unsqueeze(-1))
            alpha = torch.exp(m - m_new)
            l = alpha * l + p.sum(dim=-1)
            acc = alpha.unsqueeze(-1) * acc + p @ v[..., ks:ke, :]
            m = m_new
        o[..., qs:qe, :] = acc / l.unsqueeze(-1)
    return o


if __name__ == "__main__":
    torch.manual_seed(0)
    for n in (8, 16, 40, 100):
        q, k, v = (torch.randn(2, 3, n, 16) for _ in range(3))
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        err = (causal_flash_forward(q, k, v) - ref).abs().amax(dim=(0, 1, 3))
        print(f"N = {n:3d}: max error {err.max():.2e}, rows 0-15 {err[:16].max():.2e}")
