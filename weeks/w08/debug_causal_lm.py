"""Debug drill D2: a tiny pre-norm causal language model.

Setting: a 2-layer GPT-style decoder. Its LayerNorm is written by hand (the
kind of thing people do to export a model to a runtime without fused kernels),
and attention calls F.scaled_dot_product_attention with is_causal=True.

Symptom: changing only the last token of a sequence changes the logits at every
earlier position, so a prefix scored alone gets different logits than the same
prefix inside a longer sequence. Trained on uniformly random tokens, where no
causal model can beat ln(50) = 3.91 nats, it reaches a validation loss of
0.34-0.40 (2 layers, d_model 64, 64 rows of 16 tokens per step, AdamW at
lr 3e-3 for 1,500 steps, three seeds; the fixed model stays at 3.91). The attention mask is correct
(is_causal=True is right there), and the hand-written LayerNorm matches
torch.nn.LayerNorm on a (batch, d_model) input. Nothing crashes. Find the one
silent bug and fix it.
Run `python weeks/w08/debug_causal_lm.py` to see it.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    """LayerNorm over the feature dimension, with a learned gain and bias."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.ln_1 = LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln_2 = LayerNorm(d_model)
        self.fc = nn.Linear(d_model, 4 * d_model)
        self.fc_out = nn.Linear(4 * d_model, d_model)

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.ln_1(x))
        return x + self.fc_out(F.gelu(self.fc(self.ln_2(x))))


class TinyLM(nn.Module):
    def __init__(self, vocab_size: int = 50, context_length: int = 16, d_model: int = 32,
                 n_layer: int = 2, n_head: int = 4):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(context_length, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_head) for _ in range(n_layer))
        self.ln_f = LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """(B, T) token ids -> (B, T, vocab_size) next-token logits."""
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


def make_model(seed: int = 0) -> TinyLM:
    torch.manual_seed(seed)
    return TinyLM().eval()


if __name__ == "__main__":
    model = make_model()
    ids = torch.randint(0, 50, (1, 12), generator=torch.Generator().manual_seed(1))
    edited = ids.clone()
    edited[0, -1] = (edited[0, -1] + 1) % 50
    with torch.no_grad():
        change = (model(ids) - model(edited))[0, :-1].abs().max().item()
    print(f"max change in logits at positions 0..10 after editing token 11: {change:.2e}  (expected 0)")
    ln = LayerNorm(32)
    x2d = torch.randn(4, 32)
    print("LayerNorm == torch on (batch, d_model):", torch.allclose(ln(x2d), F.layer_norm(x2d, (32,)), atol=1e-5))
