"""Exam 4 (final), Part B: coding (Weeks 18-24, cumulative). 85 minutes, closed notes. Instructions: exams/e4/exam.md.

Implement the five functions below from scratch, in this file. Each docstring is the full
specification: shapes, dtypes, the equations, edge cases and constraints. Grade yourself with

    python exams/e4/test_exam.py           # weighted score out of 100; pass mark 80
    python -m pytest exams/e4 -q -k b3     # the tests of one problem

Rules: NumPy, SciPy and PyTorch only, as imported below, plus the standard library. You may
use Python's help() on library functions. No notes, no web, no AI assistants, and don't open
test_exam.py (it contains reference implementations).

    B1 crossmodal_recall          14 points   Weeks 19, 20
    B2 ddim_sample                18 points   Weeks 2, 18
    B3 retrieval_release_gate     20 points   Weeks 20, 22, 24
    B4 gptq_quantize              22 points   Weeks 1, 23
    B5 paged_prefill_attention    26 points   Weeks 7, 10, 11, 23
"""
from __future__ import annotations

import math  # noqa: F401
from statistics import NormalDist  # noqa: F401  (B3)
from typing import Callable, Sequence

import numpy as np  # noqa: F401
import torch
import torch.nn.functional as F  # noqa: F401


# ---------------------------------------------------------------------------
# Problem B1 (14 points): image-text retrieval recall@K, both directions
# ---------------------------------------------------------------------------
def crossmodal_recall(
    image_emb: torch.Tensor,
    text_emb: torch.Tensor,
    text_to_image: torch.Tensor,
    ks: Sequence[int] = (1, 5, 10),
) -> dict:
    """Recall@K for image->text and text->image retrieval (the COCO / Flickr30k protocol).

    Every image has one or more captions; caption j belongs to image g(j) = text_to_image[j].
    Similarities are cosines, computed in float64:

        S[i, j] = normalize(image_emb[i]) . normalize(text_emb[j])

    with F.normalize(..., dim=1, eps=1e-12) (a zero row stays zero). Ranks start at 1, and
    ties count AGAINST the query (pessimistic), so degenerate embeddings can't score well:

        t2i rank of caption j = 1 + #{images i != g(j) : S[i, j] >= S[g(j), j]}
        i2t rank of image i   = 1 + #{captions j with g(j) != i : S[i, j] >= best_i},
                                best_i = max over the captions j' of image i of S[i, j']

    (image->text counts a hit as soon as ANY of the image's captions is retrieved).
    recall@k is the fraction of queries with rank <= k.

    Args:
        image_emb: (N_img, D) float tensor, not normalized.
        text_emb: (N_txt, D) float tensor, not normalized.
        text_to_image: (N_txt,) int64 tensor of image indices.
        ks: the cutoffs, each >= 1.
    Returns:
        dict with keys
          "i2t": {k: float recall@k for k in ks}, "t2i": {k: float recall@k for k in ks},
          "i2t_ranks": (N_img,) int64 tensor, "t2i_ranks": (N_txt,) int64 tensor.
    Raises:
        ValueError if some image has no caption, an index in text_to_image is outside
        [0, N_img), or some k < 1.
    Constraints: vectorized, no Python loop over images or captions.
    """
    raise NotImplementedError("Problem B1: crossmodal_recall")


# ---------------------------------------------------------------------------
# Problem B2 (18 points): the DDIM sampler, deterministic to ancestral
# ---------------------------------------------------------------------------
def ddim_sample(
    eps_model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x_T: torch.Tensor,
    alphas_bar: torch.Tensor,
    timesteps: Sequence[int],
    eta: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generalized DDIM sampling from a noise-prediction model (Song, Meng & Ermon 2021, eq. 12).

    alphas_bar is the DDPM table abar with alphas_bar[0] = 1 (clean data) and alphas_bar[t]
    for t = 1..T, so x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps. `timesteps` is a strictly
    decreasing subsequence of 1..T (for example [1000, 800, 600, 400, 200]); the sampler
    walks it and finishes at t = 0. For each consecutive pair (t, s), with s = 0 after the
    last entry, and a = abar_t, a_s = abar_s:

        e      = eps_model(x, torch.full((B,), t, dtype=torch.long))      # B = x.shape[0]
        x0_hat = (x - sqrt(1 - a) e) / sqrt(a)
        sigma  = eta * sqrt((1 - a_s) / (1 - a)) * sqrt(1 - a / a_s)
        x      = sqrt(a_s) x0_hat + sqrt(1 - a_s - sigma^2) e + sigma z

    with z = torch.randn(x.shape, generator=generator, dtype=x.dtype) drawn only on steps
    where sigma > 0, in step order (no draw at all when sigma == 0, so eta = 0 consumes no
    randomness). eta = 0 is the deterministic DDIM sampler (an ODE solver); eta = 1 over every
    step T, T-1, ..., 1 is exactly DDPM ancestral sampling with variance beta-tilde_t. The
    last step has a_s = 1, so it returns x0_hat.

    Args:
        eps_model: callable (x, t) -> tensor shaped like x; t is a (B,) int64 tensor.
        x_T: (B, ...) float tensor, the starting noise.
        alphas_bar: (T + 1,) float64 tensor, decreasing, alphas_bar[0] == 1.
        timesteps: non-empty, strictly decreasing ints, each in [1, T].
        eta: in [0, 1].
        generator: a torch.Generator for the noise (may be None when eta == 0).
    Returns:
        x_0, shaped like x_T and in x_T's dtype.
    Raises:
        ValueError if timesteps is empty, not strictly decreasing or outside [1, T], or eta
        is outside [0, 1].
    Notes: Week 18 notes §2-§3 (the posterior and the four parameterizations).
    """
    raise NotImplementedError("Problem B2: ddim_sample")


# ---------------------------------------------------------------------------
# Problem B3 (20 points): ship the new retriever? nDCG, a paired bootstrap, a gate
# ---------------------------------------------------------------------------
def retrieval_release_gate(
    qrels: Sequence[dict],
    run_champ: Sequence[Sequence[str]],
    run_chal: Sequence[Sequence[str]],
    k: int = 10,
    alpha: float = 0.05,
    margin: float = 0.0,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Compare a challenger retriever with the champion on the same queries, and gate the release.

    Query q has graded judgments qrels[q] = {doc_id: grade} (grades are non-negative ints;
    unjudged documents have grade 0) and two ranked runs, best first. Per query:

      1. Deduplicate each run, keeping the first occurrence of every doc_id, then keep its
         first k documents (a run may be shorter than k).
      2. nDCG@k with linear gain (the trec_eval / BEIR definition):
             DCG  = sum_{i=1..k} grade(doc at rank i) / log2(i + 1)
             IDCG = the same sum over the query's grades sorted in decreasing order
             nDCG = DCG / IDCG
      3. Queries with IDCG == 0 (no document with grade > 0) are dropped from everything.

    With d_q = nDCG_chal(q) - nDCG_champ(q) over the n kept queries (PAIRED by query):
        diff       = mean(d)
        se         = std(d, ddof=1) / sqrt(n)
        lcb_normal = diff - z_{1-alpha} * se          (one-sided; z from statistics.NormalDist)
        lcb_boot   = the alpha-quantile (np.quantile, default method) of the bootstrap means
                     boot = d[idx].mean(axis=1), with
                     idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
        promote    = lcb_boot > -margin               (non-inferiority; margin = 0: superiority)

    Args:
        qrels: length-m list of dicts. run_champ, run_chal: length-m lists of ranked doc ids.
        k >= 1; alpha in (0, 1); margin >= 0; n_boot >= 1.
    Returns:
        dict with "ndcg_champ" and "ndcg_chal" ((n,) float64 arrays over the kept queries, in
        input order), "n" (int), "diff", "se", "lcb_normal", "lcb_boot" (floats) and
        "promote" (bool).
    Raises:
        ValueError if the three lists differ in length, k < 1, or fewer than 2 queries are kept.
    Constraints: the bootstrap is vectorized (no Python loop over the n_boot draws).
    Notes: Week 20 notes §6, Week 22 notes §4.3, Week 24 notes §8.
    """
    raise NotImplementedError("Problem B3: retrieval_release_gate")


# ---------------------------------------------------------------------------
# Problem B4 (22 points): GPTQ, rounding with error feedback
# ---------------------------------------------------------------------------
def gptq_quantize(
    W: torch.Tensor,
    X: torch.Tensor,
    n_bits: int = 4,
    damp: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a linear layer's weight with GPTQ (Frantar et al. 2023, Algorithm 1, one block).

    The layer computes X @ W.T. GPTQ quantizes W one input column at a time and spreads each
    column's rounding error over the columns not yet quantized, so that ||X W^T - X W_hat^T||
    stays small. Do everything in float64:

      1. Grid: symmetric, per output row, from the ORIGINAL W: qmax = 2^(n_bits-1) - 1,
         scale[r] = max(max_c |W[r, c]|, 1e-8) / qmax, and
         quant(w)[r] = clamp(torch.round(w[r] / scale[r]), -qmax, qmax)   (codes)
      2. H = X^T X (in, in). Dead inputs: where H[j, j] == 0, set H[j, j] = 1 and W[:, j] = 0.
         Then add damp * mean(diag(H)) to every diagonal entry.
      3. U = the UPPER Cholesky factor of H^{-1} (U^T U = H^{-1}).
      4. For j = 0, 1, ..., in - 1 (W is the working copy, updated in place):
             codes[:, j] = quant(W[:, j])
             e = (W[:, j] - codes[:, j] * scale) / U[j, j]
             W[:, j+1:] -= outer(e, U[j, j+1:])

    Args:
        W: (out, in) float tensor. X: (n, in) float tensor of calibration inputs.
        n_bits: 2..8. damp: >= 0, relative dampening (GPTQ's percdamp).
    Returns:
        (codes, scale): codes is an (out, in) int8 tensor in [-qmax, qmax]; scale is an (out,)
        float32 tensor; the quantized weight is codes * scale[:, None].
    Constraints: never modify the caller's W or X; no loop over output rows.
    Notes: Week 23 notes §5.1 (the integer grid); Week 1 (Cholesky, never invert by hand).
    """
    raise NotImplementedError("Problem B4: gptq_quantize")


# ---------------------------------------------------------------------------
# Problem B5 (26 points): chunked-prefill attention through a block table
# ---------------------------------------------------------------------------
def paged_prefill_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    start_pos: int,
    scale: float | None = None,
) -> torch.Tensor:
    """Attention for a chunk of C new tokens of ONE sequence, reading K/V from a paged cache.

    The chunk's queries sit at absolute positions start_pos, ..., start_pos + C - 1. The K/V
    of positions 0 .. ctx - 1, ctx = start_pos + C (the chunk's own tokens included), are
    already in the cache: logical position p lives in physical block block_table[p // bs]
    at slot p % bs, with bs = k_cache.shape[1]. Query i attends to keys 0 .. start_pos + i
    (the bottom-right causal mask of a cached prefix). Grouped-query attention: query head h
    reads KV head h // (n_heads // n_kv_heads).

        out[i, h] = sum_p softmax_p(scale * q[i, h] . K[p, kv(h)]) V[p, kv(h)],  p <= start_pos + i

    Compute it FlashAttention-style: loop over the sequence's KV blocks in logical order and
    keep a running max, normalizer and accumulator per (query, head) (the online softmax), so
    you never gather the whole context into one tensor. Accumulate in float32 (float64 when
    q is float64) and return q's dtype.

    Args:
        q: (C, n_heads, head_dim), C >= 1.
        k_cache, v_cache: (num_blocks, bs, n_kv_heads, head_dim), the shared pool. Slots
            that hold no position of this sequence (other sequences' blocks, the tail of the
            last block) contain garbage, possibly nan or inf: it must never reach the output.
        block_table: (max_blocks,) int64; entries past ceil(ctx / bs) may be -1 (padding).
        start_pos: >= 0, the number of tokens already cached before the chunk.
        scale: the softmax scale; None means 1 / sqrt(head_dim).
    Returns:
        (C, n_heads, head_dim) tensor in q's dtype.
    Raises:
        ValueError if n_heads % n_kv_heads != 0, or block_table has fewer than ceil(ctx / bs)
        entries or a negative entry among those.
    Constraints: one pass over the blocks with an online softmax; no Python loop over queries
        or heads; no full (ctx, ...) gather of K or V.
    Notes: Week 7 notes §3 (which corner of the mask), Week 10 notes §3.2-§3.3 (online
        softmax, tiling), Week 11 notes §6.1 (GQA), Week 23 notes §4.2 (block tables).
    """
    raise NotImplementedError("Problem B5: paged_prefill_attention")
