"""Debug drill D1: a one-layer causal language model (fixed version).

Setting: a tiny GPT-style model (token + position embeddings, one causal
self-attention layer, an LM head) trained to predict the next token.

Symptom: trained on i.i.d. uniformly random tokens, where no model can beat
ln(32) = 3.47 nats per token, the training loss falls below 1.0 within a few
hundred steps. Nothing crashes, the shapes are right and the code looks like
every GPT you have read. Find the one silent bug and fix it. Run
`python weeks/w07/debug_causal_lm.py` to see it.

THE FIX: `masked_fill` returns a new tensor; the result was thrown away, so the
causal mask was never applied and position t could read token t + 1, its own
target. Assign it (or use the in-place `masked_fill_`).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 32, d_model: int = 64, n_head: int = 4, block_size: int = 32):
        super().__init__()
        self.n_head = n_head
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(block_size, d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.head = nn.Linear(d_model, vocab_size)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))     # (B, T, C)
        q, k, v = self.qkv(x).split(x.size(-1), dim=-1)
        q, k, v = (t.view(B, T, self.n_head, -1).transpose(1, 2) for t in (q, k, v))  # (B, h, T, d)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))             # (B, h, T, T)
        att = att.masked_fill(self.mask[:T, :T] == 0, float("-inf"))        # FIX: assign the result
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).reshape(B, T, -1)
        return self.head(x + self.proj(y))                                  # (B, T, vocab)


def train_on_random_tokens(steps: int = 300, vocab_size: int = 32, seed: int = 0) -> list[float]:
    """Next-token training on fresh i.i.d. uniform tokens; the best possible loss is ln(vocab_size)."""
    torch.manual_seed(seed)
    model = TinyCausalLM(vocab_size=vocab_size)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(steps):
        seq = torch.randint(vocab_size, (16, 33))
        x, y = seq[:, :-1], seq[:, 1:]                                      # targets = inputs shifted by one
        loss = F.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


if __name__ == "__main__":
    losses = train_on_random_tokens()
    print(f"final training loss {sum(losses[-20:]) / 20:.3f}   (floor: ln 32 = {math.log(32):.3f})")
