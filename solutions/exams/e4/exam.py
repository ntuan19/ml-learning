"""Exam 4 (final), Part B: reference solutions (the answer key). Instructions: exams/e4/exam.md.

These are the graded reference implementations of the five problems in exams/e4/exam.py,
with the key lines commented. Check them with

    ML_SOLUTIONS=1 python -m pytest exams/e4 -q      # all pass
    python check.py --verify exams/e4                 # solutions pass, stubs fail

The constraint checks that the tests can't see are in solutions/exams/e4/answers.md.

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
    n_img, n_txt = image_emb.shape[0], text_emb.shape[0]
    g = text_to_image.long()
    if any(int(k) < 1 for k in ks):
        raise ValueError("every k must be >= 1")
    if g.numel() and (g.min() < 0 or g.max() >= n_img):
        raise ValueError("text_to_image index out of range")
    if torch.bincount(g, minlength=n_img).min() == 0:
        raise ValueError("every image needs at least one caption")
    S = F.normalize(image_emb.double(), dim=1, eps=1e-12) @ F.normalize(text_emb.double(), dim=1, eps=1e-12).T
    cols = torch.arange(n_txt)
    true = S[g, cols]                                                   # (N_txt,) score of the right image
    t2i = (S >= true[None, :]).sum(0)                                   # counts the right image itself: = 1 + negatives
    pos = g[None, :] == torch.arange(n_img)[:, None]                    # (N_img, N_txt) caption j belongs to image i
    best = S.masked_fill(~pos, float("-inf")).amax(1)                   # the image's best caption
    i2t = 1 + ((S >= best[:, None]) & ~pos).sum(1)                      # only NEGATIVE captions push the rank down
    return {
        "i2t": {k: float((i2t <= k).double().mean()) for k in ks},
        "t2i": {k: float((t2i <= k).double().mean()) for k in ks},
        "i2t_ranks": i2t.long(),
        "t2i_ranks": t2i.long(),
    }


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
    T = alphas_bar.shape[0] - 1
    ts = [int(t) for t in timesteps]
    if not ts or any(t < 1 or t > T for t in ts) or any(a <= b for a, b in zip(ts, ts[1:])):
        raise ValueError("timesteps must be a non-empty, strictly decreasing subsequence of 1..T")
    if not 0.0 <= eta <= 1.0:
        raise ValueError("eta must be in [0, 1]")
    ab = alphas_bar.double()
    x = x_T
    for t, s in zip(ts, ts[1:] + [0]):
        a, a_s = float(ab[t]), float(ab[s])
        e = eps_model(x, torch.full((x.shape[0],), t, dtype=torch.long))
        x0_hat = (x - math.sqrt(1 - a) * e) / math.sqrt(a)                       # the x0 parameterization
        sigma = eta * math.sqrt((1 - a_s) / (1 - a)) * math.sqrt(1 - a / a_s)    # eta = 1: sqrt(beta-tilde)
        x = math.sqrt(a_s) * x0_hat + math.sqrt(max(1 - a_s - sigma**2, 0.0)) * e  # "direction pointing to x_t"
        if sigma > 0:
            x = x + sigma * torch.randn(x.shape, generator=generator, dtype=x.dtype)
    return x.to(x_T.dtype)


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
    if not (len(qrels) == len(run_champ) == len(run_chal)):
        raise ValueError("qrels and both runs must have one entry per query")
    if k < 1:
        raise ValueError("k must be >= 1")

    def ndcg(qrel: dict, run: Sequence[str]) -> float:
        top = list(dict.fromkeys(run))[:k]                                # dedupe, keep first occurrence
        dcg = sum(qrel.get(doc, 0) / math.log2(i + 2) for i, doc in enumerate(top))
        ideal = sorted((g for g in qrel.values() if g > 0), reverse=True)[:k]
        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
        return dcg / idcg if idcg > 0 else float("nan")

    champ = np.array([ndcg(q, r) for q, r in zip(qrels, run_champ)], dtype=float)
    chal = np.array([ndcg(q, r) for q, r in zip(qrels, run_chal)], dtype=float)
    keep = ~np.isnan(champ)                                               # IDCG == 0 for both runs alike
    champ, chal = champ[keep], chal[keep]
    n = int(keep.sum())
    if n < 2:
        raise ValueError("need at least 2 queries with a relevant document")
    d = chal - champ                                                      # paired: one difference per query
    diff, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(n))
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))    # resample QUERIES, pairs intact
    lcb_boot = float(np.quantile(d[idx].mean(axis=1), alpha))
    lcb_normal = diff - NormalDist().inv_cdf(1 - alpha) * se              # one-sided: only "worse" blocks
    return {"ndcg_champ": champ, "ndcg_chal": chal, "n": n, "diff": diff, "se": se,
            "lcb_normal": lcb_normal, "lcb_boot": lcb_boot, "promote": bool(lcb_boot > -margin)}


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
    W = W.detach().double().clone()                                       # never touch the caller's tensor
    X = X.detach().double()
    qmax = 2 ** (n_bits - 1) - 1
    scale = W.abs().amax(1).clamp_min(1e-8) / qmax                        # from the ORIGINAL weights
    H = X.T @ X
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0                                                   # a dead input carries no signal...
    W[:, dead] = 0.0                                                      # ...so its weight is irrelevant
    H += damp * torch.diag(H).mean() * torch.eye(H.shape[0], dtype=H.dtype)
    Hinv = torch.cholesky_inverse(torch.linalg.cholesky(H))
    U = torch.linalg.cholesky(Hinv, upper=True)                           # rows of U drive the updates
    codes = torch.empty_like(W)
    for j in range(W.shape[1]):
        c = torch.clamp(torch.round(W[:, j] / scale), -qmax, qmax)
        codes[:, j] = c
        e = (W[:, j] - c * scale) / U[j, j]                               # OBS error, scaled by [H^-1]_jj^(1/2)
        W[:, j + 1:] -= torch.outer(e, U[j, j + 1:])                      # compensate in the remaining columns
    return codes.to(torch.int8), scale.float()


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
    C, H, Dh = q.shape
    bs, Hkv = k_cache.shape[1], k_cache.shape[2]
    if H % Hkv:
        raise ValueError("n_heads must be a multiple of n_kv_heads")
    ctx = start_pos + C
    n_blocks = -(-ctx // bs)
    table = block_table.long()
    if table.numel() < n_blocks or (table[:n_blocks] < 0).any():
        raise ValueError("block_table does not cover the context")
    group = H // Hkv
    acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    scale = 1.0 / math.sqrt(Dh) if scale is None else scale
    qh = q.to(acc_dtype).transpose(0, 1) * scale                          # (H, C, Dh), scale folded into q
    qpos = start_pos + torch.arange(C)
    m = torch.full((H, C), float("-inf"), dtype=acc_dtype)                # running max
    l = torch.zeros((H, C), dtype=acc_dtype)                              # running normalizer
    acc = torch.zeros((H, C, Dh), dtype=acc_dtype)                        # running numerator
    for b in range(n_blocks):
        lo = b * bs
        n = min(bs, ctx - lo)                                             # only the slots that hold positions
        phys = int(table[b])
        kb = k_cache[phys, :n].to(acc_dtype).repeat_interleave(group, dim=1).transpose(0, 1)  # (H, n, Dh)
        vb = v_cache[phys, :n].to(acc_dtype).repeat_interleave(group, dim=1).transpose(0, 1)
        s = qh @ kb.transpose(1, 2)                                       # (H, C, n)
        causal = (lo + torch.arange(n))[None, :] <= qpos[:, None]         # bottom-right corner
        s = s.masked_fill(~causal, float("-inf"))
        m_new = torch.maximum(m, s.amax(-1))                              # finite after block 0 (key 0 is always visible)
        p = torch.exp(s - m_new[..., None])
        corr = torch.exp(m - m_new)                                       # exp(-inf) = 0 on the first block
        l = l * corr + p.sum(-1)
        acc = acc * corr[..., None] + p @ vb
        m = m_new
    return (acc / l[..., None]).transpose(0, 1).to(q.dtype)
