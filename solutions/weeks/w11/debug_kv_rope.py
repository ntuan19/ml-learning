"""Debug drill (fixed): KV-cache generation with RoPE.

Symptom: greedy generation with the KV cache disagrees with re-running the full sequence at
every step. The prefill logits match and the first generated token is always right; after
that the cached path drifts, and its perplexity on held-out text is clearly worse. No error,
no NaN. Find the bug, fix it, then run `pytest weeks/w11 -k kv_rope`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def rotate(x, pos, base=10000.0):
    """Half-split RoPE. x: (B, H, T, hd); pos: (T,) absolute positions of those T tokens."""
    h = x.shape[-1] // 2
    ang = pos[:, None].float() * base ** (-torch.arange(h, dtype=torch.float32) / h)
    cos, sin = ang.cos(), ang.sin()
    return torch.cat((x[..., :h] * cos - x[..., h:] * sin, x[..., :h] * sin + x[..., h:] * cos), -1)


class TinyLM(nn.Module):
    """One attention layer with RoPE and a KV cache; enough to show the bug."""

    def __init__(self, vocab=64, d=32, n_heads=4):
        super().__init__()
        self.h, self.hd = n_heads, d // n_heads
        self.emb = nn.Embedding(vocab, d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids, cache=None):
        """ids: (B, T) new tokens; cache: None or (k, v) of the earlier tokens. Returns (logits, cache)."""
        B, T = ids.shape
        x = self.emb(ids)
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        past = 0 if cache is None else cache[0].shape[2]
        pos = past + torch.arange(T)          # FIX: new tokens sit after the cached ones
        q, k = rotate(q, pos), rotate(k, pos)
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        # each new query sees every cached key and the new keys up to itself
        mask = torch.ones(T, past + T, dtype=torch.bool).tril(past)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(B, T, -1)
        return self.head(x + self.out(y)), (k, v)


@torch.no_grad()
def generate(model, prompt, n_new):
    """Greedy decoding with the KV cache. prompt: (B, T0) -> (B, T0 + n_new) token ids."""
    logits, cache = model(prompt)
    ids = prompt
    for _ in range(n_new):
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], 1)
        logits, cache = model(nxt, cache)
    return ids
