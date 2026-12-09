"""Debug drill D2: greedy generation with a KV cache (fixed version).

Setting: a small GPT with learned position embeddings. `generate_nocache`
reruns the whole prefix at every step (slow, obviously correct);
`generate_cached` runs the prompt once, keeps every layer's keys and values,
and then feeds only the newest token (fast: this is how every LLM server decodes).

Symptom: the two generators disagree. The first generated token always matches;
from about the second token on they drift apart, whatever the prompt length. No
error, no warning, shapes all fine. Find the one silent bug and fix it. Run
`python weeks/w07/debug_kv_generate.py` to see it.

THE FIX: with a cache, the new token sits at absolute position past_len, not 0.
The position ids must be arange(past_len, past_len + T); the buggy version used
arange(T), so every decoded token was embedded as if it were the first token.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x, past=None):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.n_head, -1).transpose(1, 2) for t in (q, k, v))  # (B, h, T, d)
        if past is not None:                                               # prepend cached keys/values
            k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        n = k.size(2) - T                                                  # positions already cached
        att = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))            # (B, h, T, n + T)
        allowed = torch.arange(n + T)[None, :] <= n + torch.arange(T)[:, None]
        att = F.softmax(att.masked_fill(~allowed, float("-inf")), dim=-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.ln2(x)), (k, v)


class TinyGPT(nn.Module):
    def __init__(self, vocab_size=50, d_model=32, n_head=4, n_layer=2, block_size=64, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx, past=None):
        """idx (B, T); past: one (k, v) pair per layer or None. Returns (logits (B, T, V), new past)."""
        T = idx.size(1)
        past_len = 0 if past is None else past[0][0].size(2)
        pos = torch.arange(past_len, past_len + T)                         # FIX: offset by the cache length
        x = self.tok(idx) + self.pos(pos)
        new_past = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, None if past is None else past[i])
            new_past.append(kv)
        return self.head(self.ln_f(x)), new_past


@torch.no_grad()
def generate_nocache(model, prompt, n_new):
    idx = prompt
    for _ in range(n_new):
        idx = torch.cat([idx, model(idx)[0][:, -1:].argmax(-1)], dim=1)
    return idx


@torch.no_grad()
def generate_cached(model, prompt, n_new):
    logits, past = model(prompt)                                           # prefill: the whole prompt once
    idx = prompt
    for _ in range(n_new):
        nxt = logits[:, -1:].argmax(-1)                                    # (B, 1)
        idx = torch.cat([idx, nxt], dim=1)
        logits, past = model(nxt, past)                                    # decode: one token
    return idx


if __name__ == "__main__":
    model, prompt = TinyGPT().eval(), torch.randint(50, (1, 12), generator=torch.Generator().manual_seed(1))
    a, b = generate_nocache(model, prompt, 20), generate_cached(model, prompt, 20)
    print("no cache:", a[0, 12:].tolist(), "\ncached:  ", b[0, 12:].tolist(), "\nmatch:", torch.equal(a, b))
