"""Week 11 exercises: scaling-law math and modern transformer components.

Ten exercises in rising difficulty. Accounting first (what a model costs), then the Chinchilla
math, then the architecture pieces of a 2026 LLM: RoPE, grouped-query attention with QK-norm,
DeepSeek-V3 routing, a sparse MoE layer, the Approach 3 fit and multi-head latent attention.

Replace each `raise NotImplementedError` with your code, then run
    python -m pytest weeks/w11 -q            # all exercises
    python -m pytest weeks/w11 -q -k rope    # one exercise
Notes: weeks/w11/notes.md. Paper guides: papers/chinchilla.md, papers/roformer-rope.md,
papers/deepseek-v3.md.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


# ---------------------------------------------------------------------------
# Exercise 1: parameter and KV-cache accounting
# ---------------------------------------------------------------------------
def _cfg(cfg: dict) -> dict:
    """Provided helper: cfg with every optional key filled in by its default."""
    c = dict(n_kv_heads=cfg["n_heads"], head_dim=cfg["d_model"] // cfg["n_heads"], ffn="swiglu",
             norm="rmsnorm", qk_norm=False, tie_embeddings=False, n_experts=0, n_shared_experts=0, top_k=0)
    c.update(cfg)
    c.setdefault("d_expert", c.get("d_ff"))
    return c


def param_counts(cfg: dict) -> tuple[int, int]:
    """Count (total, active) parameters of a bias-free pre-norm decoder-only transformer.

    Args:
        cfg: dict with vocab_size, d_model, n_layers, n_heads and optionally
            n_kv_heads (default n_heads), head_dim (default d_model // n_heads),
            d_ff (dense FFN width), ffn ("swiglu" = 3 matrices, "gelu" = 2),
            norm ("rmsnorm" = weight only, "layernorm" = weight and bias),
            qk_norm (bool: an RMSNorm weight of size head_dim on q and on k, per layer),
            tie_embeddings (bool), n_experts (routed experts, 0 = dense),
            n_shared_experts, top_k, d_expert (expert FFN width, default d_ff).
    Returns:
        (total, active): active counts what one token's forward pass touches. Dense: equal to
        total. MoE layers: router + top_k routed experts + every shared expert. Embedding and
        LM-head matrices are counted in full in both numbers (the usual convention).
    """
    raise NotImplementedError("Exercise 1: param_counts")


def kv_cache_bytes(n_layers: int, seq_len: int, batch: int = 1, *, n_kv_heads: int | None = None,
                   head_dim: int | None = None, latent_dim: int | None = None, rope_dim: int | None = None,
                   bytes_per_elem: int = 2) -> int:
    """Bytes of KV cache for `batch` sequences of `seq_len` tokens.

    Standard / GQA attention caches K and V for every KV head: 2 * n_kv_heads * head_dim
    elements per token per layer. MLA (pass latent_dim and rope_dim instead) caches only the
    compressed latent c_KV and the shared RoPE key k_R: latent_dim + rope_dim per token per layer
    (DeepSeek-V3 eqs. 1 and 3).
    """
    raise NotImplementedError("Exercise 1: kv_cache_bytes")


# ---------------------------------------------------------------------------
# Exercise 2: forward FLOPs
# ---------------------------------------------------------------------------
def forward_flops(cfg: dict, seq_len: int) -> dict:
    """Matrix-multiply FLOPs of one forward pass over one sequence of seq_len tokens.

    Count 2 FLOPs per multiply-accumulate (Chinchilla App. F convention). Components:
        attn_proj   : Wq, Wk, Wv, Wo in every layer
        attn_scores : Q K^T and softmax(.) V in every layer, over the full T x T square
                      (no saving from the causal mask; this is what kernels and FLOP counters do)
        ffn         : dense FFN, or for MoE layers the router + top_k routed + shared experts
        lm_head     : the output projection to the vocabulary
        total       : the sum
    Embedding lookups, norms, softmax and activations are not matmuls and are left out.
    cfg uses the same keys as param_counts. Training costs about 3x the forward pass.
    """
    raise NotImplementedError("Exercise 2: forward_flops")


# ---------------------------------------------------------------------------
# Exercise 3: the Chinchilla closed form
# ---------------------------------------------------------------------------
def chinchilla_optimal(C: float, E: float, A: float, B: float, alpha: float, beta: float) -> tuple[float, float]:
    """Minimize L(N, D) = E + A / N^alpha + B / D^beta subject to C = 6 N D (Chinchilla eq. 4).

    Returns:
        (N_opt, D_opt) with N_opt = G (C/6)^a, D_opt = G^-1 (C/6)^b,
        G = (alpha A / (beta B))^(1 / (alpha + beta)), a = beta / (alpha + beta), b = alpha / (alpha + beta).
    """
    raise NotImplementedError("Exercise 3: chinchilla_optimal")


# ---------------------------------------------------------------------------
# Exercise 4: rotary position embeddings
# ---------------------------------------------------------------------------
def rope(x: torch.Tensor, positions: torch.Tensor, base: float = 10000.0, interleaved: bool = True) -> torch.Tensor:
    """Apply rotary position embeddings (RoFormer, Su et al. 2021, eq. 34).

    Args:
        x: (..., seq, head_dim), head_dim even (for attention: (batch, heads, seq, head_dim)).
        positions: (seq,) integer positions (for a KV-cache decode step: cache_len + arange(new)).
        base: theta_i = base^(-2i / head_dim) for pair i = 0 .. head_dim/2 - 1.
        interleaved: True rotates pairs (x[2i], x[2i+1]) as in eq. 34 (Meta Llama, DeepSeek).
            False rotates pairs (x[i], x[i + head_dim/2]) (the "rotate_half" layout of HF/GPT-NeoX).
    Returns:
        Same shape and dtype as x. Compute the angles and the rotation in float32
        (float64 if x is float64), then cast back. No Python loops.
    Paper: papers/roformer-rope.md
    """
    raise NotImplementedError("Exercise 4: rope")


def rope_permutation(head_dim: int) -> torch.Tensor:
    """Index permutation p with rope(x[..., p], pos, interleaved=False) == rope(x, pos)[..., p].

    Converting a checkpoint between the two layouts permutes the rows of each head's slice of
    Wq and Wk by p. Since q.k is unchanged when both vectors are permuted the same way,
    attention scores are identical.
    """
    raise NotImplementedError("Exercise 4: rope_permutation")


# ---------------------------------------------------------------------------
# Exercise 5: grouped-query attention with a KV cache and QK-norm
# ---------------------------------------------------------------------------
def gqa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool = True,
                  qk_norm: bool = False, eps: float = 1e-6) -> torch.Tensor:
    """Grouped-query attention (Ainslie et al. 2023).

    Args:
        q: (B, Hq, Tq, hd); k, v: (B, Hkv, Tk, hd) with Hq % Hkv == 0 and Tq <= Tk.
           Query head h uses KV head h // (Hq // Hkv) (consecutive query heads share a KV head).
           Query i sits at absolute position Tk - Tq + i: the first Tk - Tq keys are a KV cache.
        causal: mask keys at positions after the query's position.
        qk_norm: RMS-normalize q and k over head_dim (no learned weight) before the dot product.
    Returns:
        (B, Hq, Tq, hd), softmax(q k^T / sqrt(hd)) v. Do not copy K or V per query head
        (no repeat_interleave or expand + reshape); group the queries instead.
    """
    raise NotImplementedError("Exercise 5: gqa_attention")


# ---------------------------------------------------------------------------
# Exercise 6: Approach 2 (IsoFLOP profiles)
# ---------------------------------------------------------------------------
def isoflop_minimum(n_params, losses) -> tuple[float, float]:
    """Fit loss = a (ln N)^2 + b ln N + c to one IsoFLOP profile and return its vertex.

    Args:
        n_params: (k,) model sizes trained with the same FLOP budget, k >= 3.
        losses: (k,) their final losses.
    Returns:
        (N_opt, loss_opt) at the parabola's vertex.
    Raises:
        ValueError if the parabola is not convex (a <= 0) or its vertex lies outside the
        sampled range of ln N (an extrapolated minimum is not a measurement).
    """
    raise NotImplementedError("Exercise 6: isoflop_minimum")


def power_law_fit(x, y) -> tuple[float, float]:
    """Least squares in log-log space: y = k x^p. Returns (k, p)."""
    raise NotImplementedError("Exercise 6: power_law_fit")


# ---------------------------------------------------------------------------
# Exercise 7: DeepSeek-V3 routing and auxiliary-loss-free balancing
# ---------------------------------------------------------------------------
def deepseek_route(logits: torch.Tensor, bias: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek-V3 router (eqs. 13-16).

    Args:
        logits: (N, E) router logits u_t . e_i.  bias: (E,) the balancing bias b_i.
    Returns:
        idx: (N, top_k) long, the experts with the largest s_i + b_i, where s = sigmoid(logits).
        gates: (N, top_k), s at idx normalized to sum to 1 per token. The bias only selects:
            it must not change gate values and receives no gradient.
    """
    raise NotImplementedError("Exercise 7: deepseek_route")


def update_router_bias(bias: torch.Tensor, counts: torch.Tensor, gamma: float) -> torch.Tensor:
    """Aux-loss-free balancing step (DeepSeek-V3 §2.1.2): b_i -= gamma if expert i is overloaded
    (count above the mean), b_i += gamma if underloaded, unchanged if exactly at the mean.
    Returns a new tensor."""
    raise NotImplementedError("Exercise 7: update_router_bias")


def sequence_balance_loss(logits: torch.Tensor, idx: torch.Tensor, alpha: float) -> torch.Tensor:
    """Complementary sequence-wise balance loss (DeepSeek-V3 eqs. 17-20) for one sequence.

    Args:
        logits: (T, E) router logits of the T tokens of one sequence.
        idx: (T, K) the selected experts.  alpha: the loss weight.
    Returns:
        alpha * sum_i f_i P_i with f_i = E / (K T) * #{t : i in idx_t} (no gradient) and
        P_i = mean_t s'_{i,t}, s' = s / s.sum(-1) the affinities normalized over all experts.
    """
    raise NotImplementedError("Exercise 7: sequence_balance_loss")


# ---------------------------------------------------------------------------
# Exercise 8: a sparse MoE layer
# ---------------------------------------------------------------------------
def moe_forward(x: torch.Tensor, router_w: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor,
                bias: torch.Tensor, top_k: int) -> torch.Tensor:
    """Routed-expert MoE layer: y_t = sum_k gate_{t,k} * SwiGLU_{idx_{t,k}}(x_t).

    Args:
        x: (..., d).  router_w: (E, d) so logits = x @ router_w.T.
        w1, w3: (E, d_e, d) and w2: (E, d, d_e) (nn.Linear layout): expert e computes
            F.linear(F.silu(F.linear(x, w1[e])) * F.linear(x, w3[e]), w2[e]).
        bias: (E,) routing bias; route with deepseek_route.
    Returns:
        Same shape as x. Run each expert once on the tokens routed to it (a loop over the E
        experts is fine; no loop over tokens), and accumulate with index_add_.
    """
    raise NotImplementedError("Exercise 8: moe_forward")


# ---------------------------------------------------------------------------
# Exercise 9: Approach 3 (fit the parametric loss)
# ---------------------------------------------------------------------------
def fit_parametric_loss(N, D, L, delta: float = 1e-3) -> dict:
    """Fit L(N, D) = E + A / N^alpha + B / D^beta as in Chinchilla §3.3 (eqs. 2-3).

    Minimize sum_i Huber_delta( LSE(a - alpha ln N_i, b - beta ln D_i, e) - ln L_i ) over
    (a, b, e, alpha, beta) with A = e^a, B = e^b, E = e^e, using L-BFGS from a grid of starting
    points and keeping the best (the objective has many local minima). A few dozen starts are
    enough here; keep the fit under a second so the tests stay fast.

    Args:
        N, D, L: (n,) parameters, tokens and final losses of n training runs.
        delta: Huber threshold on the log-loss residual (Chinchilla uses 1e-3).
    Returns:
        dict with keys "E", "A", "B", "alpha", "beta" (floats).
    """
    raise NotImplementedError("Exercise 9: fit_parametric_loss")


# ---------------------------------------------------------------------------
# Exercise 10: multi-head latent attention (MLA)
# ---------------------------------------------------------------------------
def mla_attention(h: torch.Tensor, p: dict, *, absorb: bool = False, base: float = 10000.0) -> torch.Tensor:
    """Causal multi-head latent attention (DeepSeek-V2 §2.1, DeepSeek-V3 eqs. 1-11), without
    query compression and without the norms on the latents.

    Args:
        h: (B, T, d) hidden states at positions 0 .. T-1.
        p: weights in nn.Linear layout (out_features, in_features):
            w_dkv (r, d)        c = h W_dkv^T, the cached latent                     (eq. 1)
            w_uk  (H*dn, r)     k_C = c W_uk^T, per-head content keys               (eq. 2)
            w_uv  (H*dv, r)     v_C = c W_uv^T, per-head values                     (eq. 5)
            w_kr  (dr, d)       k_R = RoPE(h W_kr^T), one RoPE key shared by heads  (eq. 3)
            w_qc  (H*dn, d)     q_C, per-head content queries
            w_qr  (H*dr, d)     q_R = RoPE(.), per-head RoPE queries
            w_o   (d, H*dv)     output projection                                   (eq. 11)
          H is p["n_heads"]. RoPE is rope(..., interleaved=True) from Exercise 4.
        absorb: False builds k_C and v_C for every token (training form). True never builds
            them: fold W_uk into the query and W_uv into the output, and attend directly over
            c (the inference form). Both must return the same result.
    Returns:
        (B, T, d). Scores are (q_C . k_C + q_R . k_R) / sqrt(dn + dr) (eq. 10).
    """
    raise NotImplementedError("Exercise 10: mla_attention")
