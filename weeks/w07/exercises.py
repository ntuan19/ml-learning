"""Week 7 exercises: attention and Transformers.

Implement each function, then grade yourself:

    pytest weeks/w07 -q                          # all tests (exercises + debug drills)
    pytest weeks/w07 -k flash_attention          # one exercise
    python check.py weeks/w07                    # the gate

Rules: PyTorch and NumPy only. Do NOT call F.scaled_dot_product_attention,
nn.MultiheadAttention, F.cross_entropy or torch.autograd in your solutions:
the tests use them as references. Read the docstring first: it states shapes,
dtypes, the source equation and the constraints. Masks follow ONE convention
in this file: a boolean mask is True where attention is ALLOWED (the convention
of F.scaled_dot_product_attention; nn.MultiheadAttention uses the opposite).
The exercises get harder as the numbers go up.
Lecture notes: weeks/w07/notes.md. Paper guides: papers/transformer.md,
papers/bahdanau-attention.md.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Exercise 1: the Transformer learning-rate schedule (Vaswani et al. 2017, eq. 3)
# ---------------------------------------------------------------------------
def noam_lr(step, d_model: int, warmup_steps: int = 4000, factor: float = 1.0):
    """lrate = factor * d_model^-0.5 * min(step^-0.5, step * warmup_steps^-1.5)   (eq. 3)

    Args:
        step: int >= 1, or an np.ndarray of ints >= 1 (any shape).
        d_model: model width (512 in the base model).
        warmup_steps: steps of linear warmup (4000 in the paper).
        factor: overall multiplier (1.0 in the paper).
    Returns:
        float for an int step, float64 np.ndarray of the same shape for an array.
    Raises:
        ValueError if any step < 1 (step^-0.5 is undefined at 0).
    Paper: papers/transformer.md (section 5.3).
    """
    raise NotImplementedError("Exercise 1: noam_lr")


# ---------------------------------------------------------------------------
# Exercise 2: sinusoidal positional encodings (section 3.5)
# ---------------------------------------------------------------------------
def sinusoidal_positions(
    n_pos: int, d_model: int, base: float = 10000.0, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """PE[pos, 2i] = sin(pos / base^(2i/d_model)),  PE[pos, 2i+1] = cos(pos / base^(2i/d_model)).

    Args:
        n_pos: number of positions, pos = 0, 1, ..., n_pos - 1.
        d_model: even embedding width.
        base: 10000 in the paper.
        dtype: dtype of the result (compute in float64, then cast).
    Returns:
        (n_pos, d_model) tensor. Sines in even columns, cosines in odd columns
        (interleaved, as in the paper; not [all sines | all cosines]).
    Raises:
        ValueError if d_model is odd.
    Paper: papers/transformer.md (section 3.5). Notes: notes.md section 5 proves that
    PE[pos + k] is a fixed rotation of PE[pos] for every pos.
    """
    raise NotImplementedError("Exercise 2: sinusoidal_positions")


# ---------------------------------------------------------------------------
# Exercise 3: scaled dot-product attention with masks (section 3.2.1, eq. 1)
# ---------------------------------------------------------------------------
def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """softmax(q k^T * scale, masked) v, with a softmax you write yourself.

    Args:
        q: (..., Lq, d) queries.  k: (..., Lk, d) keys.  v: (..., Lk, dv) values.
            Leading (batch, head) dims broadcast as in torch.matmul.
        mask: optional bool tensor broadcastable to (..., Lq, Lk); True = may attend.
        scale: multiplies the scores; default 1 / sqrt(d).
    Returns:
        (out, weights): out (..., Lq, dv); weights (..., Lq, Lk), each row a
        probability distribution with exactly 0 on masked keys.
    Constraints:
        - Numerically stable: subtract the row max before exp (scores of 1e4 must work).
          Take that max over the ALLOWED scores only: a masked key may hold the largest score.
        - A query row with NO allowed key returns zeros for both its weights and its
          output, with no nan in the forward or the backward pass
          (F.scaled_dot_product_attention returns nan there).
        - No F.scaled_dot_product_attention, no torch.softmax.
    Paper: papers/transformer.md (eq. 1). Notes: notes.md sections 2-3.
    """
    raise NotImplementedError("Exercise 3: scaled_dot_product_attention")


# ---------------------------------------------------------------------------
# Exercise 4: label-smoothed cross-entropy with padding (section 5.4)
# ---------------------------------------------------------------------------
def label_smoothed_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor, epsilon: float = 0.1, ignore_index: int = -100
) -> torch.Tensor:
    """Mean cross-entropy against the smoothed target q = (1 - eps) * onehot(y) + eps / V.

    Equivalently loss_t = (1 - eps) * (-log p_y) + eps * mean_k(-log p_k): the PyTorch
    convention, where the uniform part also covers the true class.

    Args:
        logits: (..., V) float, any leading shape (for example (B, T, V)).
        targets: (...) int64 class ids, the same leading shape; positions equal to
            ignore_index (padding) contribute nothing.
        epsilon: smoothing mass, 0.1 in the paper. epsilon = 0 is plain cross-entropy.
        ignore_index: target value that marks padding.
    Returns:
        0-dim tensor: the sum over non-ignored positions divided by their count.
        At least one position is not ignored.
    Constraints:
        log-softmax via logsumexp (stable for logits of 1e4); no F.cross_entropy,
        no F.log_softmax. Logits at ignored positions must not affect the result,
        even if they are huge.
    Paper: papers/transformer.md (section 5.4). Notes: notes.md section 9.1.
    """
    raise NotImplementedError("Exercise 4: label_smoothed_cross_entropy")


# ---------------------------------------------------------------------------
# Exercise 5: Bahdanau additive attention (Bahdanau et al. 2014, eqs. 5-6, App. A.1.2)
# ---------------------------------------------------------------------------
def additive_attention(
    s_prev: torch.Tensor,
    h: torch.Tensor,
    W_a: torch.Tensor,
    U_a: torch.Tensor,
    v_a: torch.Tensor,
    src_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """e_ij = v_a^T tanh(W_a s_{i-1} + U_a h_j),  alpha_ij = softmax_j(e_ij),  c_i = sum_j alpha_ij h_j.

    Args:
        s_prev: decoder states s_{i-1}: (B, n) for one decoder step, or (B, Ty, n)
            for all Ty steps at once (teacher forcing).
        h: (B, Tx, dh) encoder annotations h_j (dh = 2n for the paper's BiRNN).
        W_a: (n_a, n).  U_a: (n_a, dh).  v_a: (n_a,).
        src_mask: optional (B, Tx) bool, True for real source tokens, False for padding.
            Every sentence has at least one real token.
    Returns:
        (context, alpha): context (B, dh) or (B, Ty, dh); alpha (B, Tx) or (B, Ty, Tx),
        zero on padding, rows summing to 1.
    Constraints:
        No Python loops over B, Ty or Tx. Compute U_a h_j once for all decoder steps
        (the paper's precomputation trick, App. A.1.2).
    Paper: papers/bahdanau-attention.md. Notes: notes.md section 1.
    """
    raise NotImplementedError("Exercise 5: additive_attention")


# ---------------------------------------------------------------------------
# Exercise 6: multi-head attention with packed projections (section 3.2.2)
# ---------------------------------------------------------------------------
def multi_head_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    num_heads: int,
    in_proj_weight: torch.Tensor,
    in_proj_bias: torch.Tensor,
    out_proj_weight: torch.Tensor,
    out_proj_bias: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    key_padding_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O with head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V).

    The parameters use the layout of torch.nn.MultiheadAttention, so you can check
    yourself against it: in_proj_weight = [W_q; W_k; W_v] stacked by rows, and a
    projection is x @ W.T + b.

    Args:
        query: (B, Lq, E).  key, value: (B, Lk, E).  E % num_heads == 0.
        in_proj_weight: (3E, E).  in_proj_bias: (3E,).
        out_proj_weight: (E, E).  out_proj_bias: (E,).
        attn_mask: optional (Lq, Lk) bool, True = may attend (for example a causal mask).
        key_padding_mask: optional (B, Lk) bool, True = real key, False = padding.
    Returns:
        (out, weights): out (B, Lq, E); weights (B, Lq, Lk), the attention weights
        averaged over the heads (nn.MultiheadAttention's default).
    Raises:
        ValueError if E is not divisible by num_heads.
    Constraints:
        Split heads with view/transpose (B, Lq, E) -> (B, h, Lq, E/h); no loop over heads.
        Reuse your scaled_dot_product_attention.
    Paper: papers/transformer.md (section 3.2.2). Notes: notes.md section 4.
    """
    raise NotImplementedError("Exercise 6: multi_head_attention")


# ---------------------------------------------------------------------------
# Exercise 7: a KV cache for chunked prefill and decoding
# ---------------------------------------------------------------------------
class KVCache:
    """Keys and values of every position seen so far, for one attention layer.

    Usage: cache = KVCache(); out = cache.attend(q, k, v) for the prompt (prefill),
    then out = cache.attend(q1, k1, v1) for each new token (decode). Chunks of any
    length m >= 1 are allowed at any time (chunked prefill).
    """

    def __init__(self) -> None:
        self.k: torch.Tensor | None = None   # (..., n, d) once filled
        self.v: torch.Tensor | None = None   # (..., n, dv)

    def __len__(self) -> int:
        """Number of cached positions n (0 for a new cache)."""
        raise NotImplementedError("Exercise 7: KVCache.__len__")

    def attend(self, q: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor) -> torch.Tensor:
        """Append m new positions, then causal attention for the m new queries.

        Args:
            q, k_new: (..., m, d); v_new: (..., m, dv), the projections of the m new tokens,
                which sit at absolute positions n, ..., n + m - 1 (n = len(self) before the call).
        Returns:
            (..., m, dv): new query i (absolute position n + i) attends to every cached key
            and to new keys 0..i, i.e. to absolute positions 0..n + i. The result must equal
            rows n..n+m-1 of full causal attention over all n + m positions.
        Watch out: is_causal=True in F.scaled_dot_product_attention aligns the mask to the
        TOP-LEFT corner, which is wrong when m < n + m. You need the bottom-right alignment.
        Notes: notes.md section 9.3.
        """
        raise NotImplementedError("Exercise 7: KVCache.attend")


# ---------------------------------------------------------------------------
# Exercise 8: beam search with the GNMT length penalty (section 6.1)
# ---------------------------------------------------------------------------
def beam_search(
    log_prob_fn: Callable[[torch.Tensor], torch.Tensor],
    bos: int,
    eos: int,
    beam_size: int,
    max_len: int,
    alpha: float = 0.0,
) -> tuple[list[int], float]:
    """Beam search for argmax_y log p(y | x) / lp(y), lp(y) = ((5 + |y|) / 6) ** alpha.

    Args:
        log_prob_fn: maps prefixes (n, t) int64, each starting with bos, to next-token
            log-probabilities (n, V) (rows may contain -inf). bos may lie outside 0..V-1.
        bos, eos: token ids. beam_size >= 1. max_len >= 1: the most tokens to generate.
        alpha: length-penalty exponent (Wu et al. 2016); the Transformer paper used 0.6.
    Returns:
        (tokens, score): the best hypothesis WITHOUT bos (ending in eos if it finished)
        and its score = (sum of its token log-probs) / lp(len(tokens)).
    Algorithm (follow it exactly; the tests check these semantics):
        live = [[bos]] with log-prob 0. Repeat at most max_len times:
          1. Call log_prob_fn ONCE with every live prefix stacked into one (n_live, t) tensor.
          2. Candidates = every live prefix extended by every token, scored by cumulative
             log-prob (no length penalty here). Keep the top beam_size candidates.
          3. Kept candidates that end in eos move to `finished` and are never extended;
             the others become the new live beams. Stop early if none are live.
        After the loop, live hypotheses that never reached eos also count as finished.
        Return the finished hypothesis with the highest length-penalized score.
    Notes: notes.md section 9.2.
    """
    raise NotImplementedError("Exercise 8: beam_search")


# ---------------------------------------------------------------------------
# Exercise 9: the backward pass of attention, by hand
# ---------------------------------------------------------------------------
def attention_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    scale: float | None = None,
    causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradients of O = softmax(scale * Q K^T [+ causal mask]) V given dO = dL/dO.

    Args:
        q: (..., L, d).  k: (..., S, d).  v: (..., S, dv).  dout: (..., L, dv).
        scale: default 1 / sqrt(d).
        causal: mask key j > query i; requires L == S.
    Returns:
        (dq, dk, dv) with the shapes of q, k, v. With P the attention weights:
            dV = P^T dO,   dP = dO V^T,   dS = P * (dP - D),  D_i = sum_j dO_ij O_ij,
            dQ = scale * dS K,   dK = scale * dS^T Q.
    Constraints:
        No torch.autograd (the tests compare with it). Recompute P from q and k, as
        FlashAttention's backward does, with a stable softmax: scores of 1e3 must work,
        including causal rows whose masked keys score highest. Derivation: notes.md section 7.
    """
    raise NotImplementedError("Exercise 9: attention_backward")


# ---------------------------------------------------------------------------
# Exercise 10: FlashAttention's forward pass: tiles and the online softmax
# ---------------------------------------------------------------------------
def flash_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_k: int = 64,
    causal: bool = False,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact attention computed one block of keys at a time with the online softmax.

    Args:
        q: (..., L, d).  k: (..., S, d).  v: (..., S, dv).
        block_k: keys per tile (the last tile may be shorter).
        causal: mask key j > query i; requires L == S.
        scale: default 1 / sqrt(d).
    Returns:
        (out, lse): out (..., L, dv) equal to softmax(scale * q k^T) v; lse (..., L), the
        log-sum-exp of each query's scaled (masked) scores, which the backward pass needs.
    Constraints:
        Loop over key blocks only. Never build the full (..., L, S) score matrix: the
        largest score tensor you create is (..., L, block_k). Keep a running row max m,
        a running denominator l and an unnormalized output acc; rescale l and acc by
        exp(m_old - m_new) whenever the max grows. Stable for scores of 1e4, for rows whose
        scores are all hugely negative (start m at -inf, not 0), and for causal tiles whose
        masked keys score highest (mask before taking the tile max).
    Derivation: notes.md section 8 (Dao et al. 2022, Algorithm 1).
    """
    raise NotImplementedError("Exercise 10: flash_attention_forward")
