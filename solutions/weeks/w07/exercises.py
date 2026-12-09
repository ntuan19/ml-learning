"""Week 7 exercises: attention and Transformers (reference solutions).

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
    s = np.asarray(step, dtype=np.float64)
    if np.any(s < 1):
        raise ValueError("step must be >= 1")
    lr = factor * d_model**-0.5 * np.minimum(s**-0.5, s * warmup_steps**-1.5)
    return float(lr) if np.ndim(step) == 0 else lr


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
    if d_model % 2:
        raise ValueError("d_model must be even")
    pos = torch.arange(n_pos, dtype=torch.float64)[:, None]                  # (n_pos, 1)
    omega = base ** (-torch.arange(0, d_model, 2, dtype=torch.float64) / d_model)  # (d/2,) = 1/base^(2i/d)
    angle = pos * omega                                                       # (n_pos, d/2)
    pe = torch.empty(n_pos, d_model, dtype=torch.float64)
    pe[:, 0::2] = torch.sin(angle)                                            # even columns
    pe[:, 1::2] = torch.cos(angle)                                            # odd columns
    return pe.to(dtype)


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
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    s = (q @ k.transpose(-2, -1)) * scale                                    # (..., Lq, Lk)
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    # Softmax is invariant to the shift, so the max can be detached; replace the
    # -inf max of a fully masked row by 0 so that exp(-inf - 0) = 0, not nan.
    m = s.amax(dim=-1, keepdim=True).detach()
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    p = torch.exp(s - m)
    denom = p.sum(dim=-1, keepdim=True)
    w = p / torch.where(denom > 0, denom, torch.ones_like(denom))           # 0 / 1 = 0 for empty rows
    return w @ v, w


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
    logp = logits - torch.logsumexp(logits, dim=-1, keepdim=True)            # (..., V)
    keep = targets != ignore_index
    safe_t = torch.where(keep, targets, torch.zeros_like(targets))
    nll = -logp.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)                  # -log p_y
    smooth = -logp.mean(dim=-1)                                               # cross-entropy with uniform
    per_tok = (1.0 - epsilon) * nll + epsilon * smooth
    per_tok = torch.where(keep, per_tok, torch.zeros_like(per_tok))           # where, not *, so nan can't leak
    return per_tok.sum() / keep.sum()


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
    single = s_prev.dim() == 2
    if single:
        s_prev = s_prev[:, None, :]                                           # (B, 1, n)
    Uh = h @ U_a.T                                                            # (B, Tx, n_a), once
    Ws = s_prev @ W_a.T                                                       # (B, Ty, n_a)
    e = torch.tanh(Ws[:, :, None, :] + Uh[:, None, :, :]) @ v_a               # (B, Ty, Tx)
    if src_mask is not None:
        e = e.masked_fill(~src_mask[:, None, :], float("-inf"))
    e = e - e.amax(dim=-1, keepdim=True).detach()
    alpha = torch.exp(e)
    alpha = alpha / alpha.sum(dim=-1, keepdim=True)
    context = alpha @ h                                                       # (B, Ty, dh)
    if single:
        return context[:, 0], alpha[:, 0]
    return context, alpha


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
    B, Lq, E = query.shape
    Lk = key.shape[1]
    if E % num_heads:
        raise ValueError(f"embed dim {E} is not divisible by num_heads {num_heads}")
    dh = E // num_heads
    W_q, W_k, W_v = in_proj_weight.chunk(3, dim=0)
    b_q, b_k, b_v = in_proj_bias.chunk(3, dim=0)

    def heads(x: torch.Tensor, W: torch.Tensor, b: torch.Tensor, L: int) -> torch.Tensor:
        return (x @ W.T + b).view(B, L, num_heads, dh).transpose(1, 2)        # (B, h, L, dh)

    q, k, v = heads(query, W_q, b_q, Lq), heads(key, W_k, b_k, Lk), heads(value, W_v, b_v, Lk)
    mask = None
    if attn_mask is not None:
        mask = attn_mask[None, None]                                          # (1, 1, Lq, Lk)
    if key_padding_mask is not None:
        kpm = key_padding_mask[:, None, None, :]                              # (B, 1, 1, Lk): masks KEYS
        mask = kpm if mask is None else mask & kpm
    y, w = scaled_dot_product_attention(q, k, v, mask=mask)                   # (B, h, Lq, dh), (B, h, Lq, Lk)
    y = y.transpose(1, 2).reshape(B, Lq, E)                                   # concatenate heads
    return y @ out_proj_weight.T + out_proj_bias, w.mean(dim=1)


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
        return 0 if self.k is None else self.k.shape[-2]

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
        n = len(self)
        self.k = k_new if self.k is None else torch.cat([self.k, k_new], dim=-2)
        self.v = v_new if self.v is None else torch.cat([self.v, v_new], dim=-2)
        m, total = q.shape[-2], n + q.shape[-2]
        i = torch.arange(m, device=q.device)[:, None]                         # new query index
        j = torch.arange(total, device=q.device)[None, :]                     # absolute key position
        out, _ = scaled_dot_product_attention(q, self.k, self.v, mask=j <= n + i)  # bottom-right causal
        return out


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
    def lp(n: int) -> float:
        return ((5.0 + n) / 6.0) ** alpha

    live: list[tuple[list[int], float]] = [([bos], 0.0)]
    finished: list[tuple[list[int], float]] = []
    for _ in range(max_len):
        prefixes = torch.tensor([seq for seq, _ in live], dtype=torch.long)
        logp = log_prob_fn(prefixes)                                          # (n_live, V), one call
        totals = torch.tensor([s for _, s in live], dtype=torch.float64)[:, None] + logp.double()
        V = totals.shape[1]
        k = min(beam_size, totals.numel())
        top = torch.topk(totals.flatten(), k)                                 # best cumulative log-probs
        live_next = []
        for score, flat in zip(top.values.tolist(), top.indices.tolist()):
            if score == float("-inf"):
                continue
            beam, tok = divmod(flat, V)
            hyp = (live[beam][0] + [tok], score)
            (finished if tok == eos else live_next).append(hyp)
        live = live_next
        if not live:
            break
    finished += live                                                          # hit max_len without eos
    best_seq, best_lp = max(finished, key=lambda h: h[1] / lp(len(h[0]) - 1))
    return best_seq[1:], best_lp / lp(len(best_seq) - 1)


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
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    s = (q @ k.transpose(-2, -1)) * scale                                    # (..., L, S)
    if causal:
        L, S = s.shape[-2:]
        if L != S:
            raise ValueError("causal attention_backward needs L == S")
        s = s.masked_fill(torch.ones(L, S, dtype=torch.bool, device=s.device).triu(1), float("-inf"))
    p = torch.exp(s - s.amax(dim=-1, keepdim=True))
    p = p / p.sum(dim=-1, keepdim=True)                                       # P
    o = p @ v                                                                 # O
    dv = p.transpose(-2, -1) @ dout                                           # P^T dO
    dp = dout @ v.transpose(-2, -1)                                           # dO V^T
    D = (dout * o).sum(dim=-1, keepdim=True)                                  # rowsum(dP * P) = rowsum(dO * O)
    ds = p * (dp - D)                                                         # softmax VJP, row by row
    dq = scale * ds @ k
    dk = scale * ds.transpose(-2, -1) @ q
    return dq, dk, dv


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
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    L, S = q.shape[-2], k.shape[-2]
    if causal and L != S:
        raise ValueError("causal flash_attention_forward needs L == S")
    lead = q.shape[:-2]
    m = torch.full((*lead, L, 1), float("-inf"), dtype=q.dtype, device=q.device)  # running max
    l = torch.zeros((*lead, L, 1), dtype=q.dtype, device=q.device)               # running sum of exp
    acc = torch.zeros((*lead, L, v.shape[-1]), dtype=q.dtype, device=q.device)   # unnormalized output
    rows = torch.arange(L, device=q.device)[:, None]
    for j0 in range(0, S, block_k):
        kb, vb = k[..., j0 : j0 + block_k, :], v[..., j0 : j0 + block_k, :]
        s = (q @ kb.transpose(-2, -1)) * scale                               # (..., L, Bk): one tile
        if causal:
            cols = torch.arange(j0, j0 + kb.shape[-2], device=q.device)[None, :]
            s = s.masked_fill(cols > rows, float("-inf"))
        m_new = torch.maximum(m, s.amax(dim=-1, keepdim=True))
        safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
        p = torch.exp(s - safe)                                               # tile probabilities, unnormalized
        corr = torch.exp(m - safe)                                            # rescales the old statistics
        l = l * corr + p.sum(dim=-1, keepdim=True)
        acc = acc * corr + p @ vb
        m = m_new
    out = acc / l
    lse = (m + torch.log(l)).squeeze(-1)
    return out, lse
