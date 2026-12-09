"""Debug drill D1: tensor-parallel causal self-attention, heads split across ranks.

Setting: the dense block computes q, k, v = x @ w_qkv with one fused weight of
shape (h, 3h), laid out [Q | K | V] with each block head-major, then
attention, then the output projection w_o (h, h). With tensor parallelism of
degree tp, every rank owns n_heads / tp heads: its columns of w_qkv and the
matching rows of w_o. Each rank computes a partial output, and the partial
outputs are summed (the all-reduce that Megatron-LM calls g).

Symptom: at tp=1 `tp_attention` matches the dense `attention` to 1e-6. At tp=2
or tp=4 it differs by O(1). A model trained from scratch at tp=2 learns fine
and its loss curve looks normal; only loading the weights of a tp=1 run into a
tp=2 job gives garbage. Find the one silent bug and fix it.
Run `python weeks/h8/debug_tp_attention.py` to see it.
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
    width = w_qkv.shape[1] // tp
    return w_qkv[:, rank * width:(rank + 1) * width]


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
