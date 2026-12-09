"""Debug drill D1 (fixed): tensor-parallel causal self-attention, heads split across ranks.

The bug: `shard_qkv` cut the fused [Q | K | V] weight into tp contiguous
column blocks. At tp=2, rank 0 got all of Q plus the first half of K, and
rank 1 the rest of K plus all of V, so each rank's "q, k, v" were not the
queries, keys and values of its own heads. A model trained from scratch
still learns (the layout is just a different parameterization, used the same
way every step), which is why it hides until you load dense weights. The fix
takes the rank's heads from each of Q, K and V separately and concatenates
them in the same [Q | K | V] order.
"""
import torch
import torch.nn.functional as F


def attention(x, w_qkv, w_o, n_heads):
    """Causal multi-head attention. x: (b, s, h); w_qkv: (h, 3 * n_heads * d); w_o: (n_heads * d, h)."""
    b, s, _ = x.shape
    q, k, v = (x @ w_qkv).chunk(3, dim=-1)

    def heads(t):  # (b, s, n_heads * d) -> (b, n_heads, s, d)
        return t.view(b, s, n_heads, -1).transpose(1, 2)

    o = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), is_causal=True)
    return o.transpose(1, 2).reshape(b, s, -1) @ w_o


def shard_qkv(w_qkv, rank, tp):
    """This rank's columns of the fused QKV weight, shape (h, 3h / tp)."""
    # FIX: split Q, K and V by heads separately, then re-fuse as [Q_r | K_r | V_r].
    parts = w_qkv.chunk(3, dim=1)
    width = parts[0].shape[1] // tp
    return torch.cat([w[:, rank * width:(rank + 1) * width] for w in parts], dim=1)


def shard_out(w_o, rank, tp):
    """This rank's rows of the output projection, shape (h / tp, h)."""
    rows = w_o.shape[0] // tp
    return w_o[rank * rows:(rank + 1) * rows]


def tp_attention(x, w_qkv, w_o, n_heads, tp):
    """Simulate tp ranks in one process: per-rank attention, then the all-reduce."""
    partials = [
        attention(x, shard_qkv(w_qkv, r, tp), shard_out(w_o, r, tp), n_heads // tp)
        for r in range(tp)
    ]
    return torch.stack(partials).sum(0)  # g: all-reduce of the partial outputs


def make_weights(h=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    w_qkv = torch.randn(h, 3 * h, generator=g, dtype=torch.float64) / h**0.5
    w_o = torch.randn(h, h, generator=g, dtype=torch.float64) / h**0.5
    x = torch.randn(2, 10, h, generator=g, dtype=torch.float64)
    return x, w_qkv, w_o


if __name__ == "__main__":
    x, w_qkv, w_o = make_weights()
    ref = attention(x, w_qkv, w_o, n_heads=8)
    for tp in (1, 2, 4):
        err = (tp_attention(x, w_qkv, w_o, 8, tp) - ref).abs().max().item()
        print(f"tp={tp}: max |tp - dense| = {err:.2e}")
