"""Debug drill (fixed): a vectorized top-k MoE layer.

Symptom: going from top_k=1 to top_k=2 barely helps, and the layer's output disagrees with a
slow per-token reference by about one expert's contribution on most tokens. Shapes are right,
gradients flow, nothing crashes. Find the bug, fix it, then run `pytest weeks/w11 -k moe_combine`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TopKMoE(nn.Module):
    def __init__(self, d=16, n_experts=4, d_expert=32, top_k=2):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(d, n_experts, bias=False)
        self.w_in = nn.Parameter(torch.randn(n_experts, d, d_expert) / d ** 0.5)
        self.w_out = nn.Parameter(torch.randn(n_experts, d_expert, d) / d_expert ** 0.5)

    def forward(self, x):
        """x: (N, d) -> (N, d): the gate-weighted sum of the token's top_k experts."""
        probs = self.router(x).softmax(-1)
        gate, idx = probs.topk(self.top_k, dim=-1)                          # (N, k)
        gate = gate / gate.sum(-1, keepdim=True)
        token = torch.arange(x.shape[0]).repeat_interleave(self.top_k)      # (N*k,) token of each slot
        expert = idx.reshape(-1)                                            # (N*k,) expert of each slot
        # run every (token, expert) slot at once with batched matmuls
        h = F.gelu(torch.bmm(x[token, None, :], self.w_in[expert]))          # (N*k, 1, d_expert)
        y = torch.bmm(h, self.w_out[expert]).squeeze(1)                      # (N*k, d)
        out = torch.zeros_like(x)
        # FIX: each token appears top_k times in `token`; index_add_ sums the duplicates, while
        # out[token] += ... writes each index once and silently keeps only one of the slots
        out.index_add_(0, token, y * gate.reshape(-1, 1))
        return out
