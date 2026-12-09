"""Exam 2, Part B: coding (Weeks 6-12). 85 minutes, closed notes. Instructions: exams/e2/exam.md.

Implement the five functions below from scratch, in this file. Each docstring is the full
specification: shapes, dtypes, the equations, edge cases and constraints. Grade yourself with

    python exams/e2/test_exam.py           # weighted score out of 100; pass mark 80
    python -m pytest exams/e2 -q -k b4     # the tests of one problem

Rules: NumPy and PyTorch only, as imported below (hashlib is for the provided helper). You may
use Python's help() on library functions. No notes, no web, no AI assistants, and don't open
test_exam.py (it contains reference implementations) or anything under solutions/.

    B1 sgns_sgd_step       14 points   Weeks 6, 11
    B2 dsir_select         18 points   Weeks 6, 12
    B3 unigram_lattice     20 points   Weeks 6, 8
    B4 flash_decode        22 points   Weeks 7, 10, 11
    B5 zero1_adamw_step    26 points   Weeks 9, 10
"""
from __future__ import annotations

import hashlib
import math  # noqa: F401
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F  # noqa: F401


# ---------------------------------------------------------------------------
# Problem B1 (14 points): one SGD step of skip-gram with negative sampling
# ---------------------------------------------------------------------------
def sgns_sgd_step(
    V_in: torch.Tensor,
    U_out: torch.Tensor,
    centers: torch.Tensor,
    contexts: torch.Tensor,
    negatives: torch.Tensor,
    lr: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """One SGD step of skip-gram with negative sampling, with hand-derived gradients (Week 6 §2.2).

    For row b of the batch, with v = V_in[centers[b]], u_o = U_out[contexts[b]] and
    u_i = U_out[negatives[b, i]], the loss is

        J_b = -log sigma(u_o . v) - sum_{i=1..k} log sigma(-u_i . v)

    and the batch loss is the mean J = (1/B) sum_b J_b. Return the tables after one SGD step on J:
    V_new = V_in - lr * dJ/dV_in and U_new = U_out - lr * dJ/dU_out.

    Args:
        V_in: (n_words, d) float32 or float64, the input (center) vectors.
        U_out: (n_words, d), same dtype, the output (context) vectors.
        centers, contexts: (B,) int64 word ids, B >= 1.
        negatives: (B, k) int64 word ids, k >= 0.
        lr: the learning rate.
    Returns:
        (V_new, U_new, loss): two new tensors with the shapes and dtype of the inputs (V_in and
        U_out are not modified), and loss = J before the step, as a Python float.
    Rules:
        - Ids may repeat anywhere: the same center in several rows, the same word twice among one
          row's negatives, a negative equal to its row's context. Every occurrence contributes its
          own gradient term and the terms add up. Use the negatives exactly as given.
        - Stable for scores u . v of +-200 in float32: the loss and the update stay finite.
        - Closed-form gradients only: no autograd (no .backward(), no torch.autograd), and no
          Python loop over the batch.
    """
    raise NotImplementedError("Problem B1: sgns_sgd_step")


# ---------------------------------------------------------------------------
# Problem B2 (18 points): data selection by importance resampling (DSIR)
# ---------------------------------------------------------------------------
def feature_buckets(text: str, n_buckets: int) -> np.ndarray:
    """Provided (not an exercise): hashed word unigram and bigram ids of `text`, as int64.

    Words are text.lower().split(); a bigram is two neighboring words joined by one space. Each
    feature string is hashed with blake2b (8-byte digest, read little-endian) modulo n_buckets,
    so the ids are the same in every process (Python's hash() is salted; Week 12 D2). A text with
    w words has w + max(w - 1, 0) features, repeats kept, unigrams first.
    """
    words = text.lower().split()
    feats = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
    return np.array(
        [int.from_bytes(hashlib.blake2b(f.encode("utf-8"), digest_size=8).digest(), "little") % n_buckets
         for f in feats],
        dtype=np.int64,
    )


def dsir_select(
    raw_docs: Sequence[str],
    target_docs: Sequence[str],
    k: int,
    n_buckets: int = 4096,
    alpha: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Select k raw documents that look like the target, by importance resampling (DSIR).

    DSIR (Xie et al. 2023) estimates the density ratio p_target / p_raw of Week 12 §4.1 with two
    bag-of-hashed-n-gram models instead of a classifier, then resamples the raw pool by it:

     1. Featurize every document with feature_buckets(doc, n_buckets) (provided above).
     2. Fit each set's feature distribution with add-alpha smoothing:
            p_t(j) = (c_t(j) + alpha) / (sum_j' c_t(j') + alpha * n_buckets)    over target_docs
            p_r(j) = (c_r(j) + alpha) / (sum_j' c_r(j') + alpha * n_buckets)    over raw_docs
        where c(j) counts feature j over all documents of the set.
     3. The log importance weight of raw document x, with n_x(j) the count of feature j in x, is
            log_w(x) = sum_j n_x(j) * (log p_t(j) - log p_r(j)).
     4. Sample k raw documents without replacement with probability proportional to w, by the
        Gumbel top-k trick: g = np.random.default_rng(seed).gumbel(size=len(raw_docs)), and keep
        the k largest keys log_w + g.

    Args:
        raw_docs: the pool to select from (n >= 0 strings; a document may be empty).
        target_docs: examples of the target distribution (at least one string).
        k: how many to select, 0 <= k <= len(raw_docs).
        n_buckets, alpha: hashing size and smoothing (alpha > 0).
        seed: seeds the Gumbel noise as in step 4.
    Returns:
        (log_w, idx): log_w a (len(raw_docs),) float64 array; idx a (k,) int64 array of raw
        indices sorted by decreasing key log_w + g (ties: smaller index first).
    Raises:
        ValueError if k < 0, k > len(raw_docs) or target_docs is empty.
    Constraints: vectorize over buckets (np.bincount or np.add.at); a loop over documents is fine.
    An empty raw document has log_w = 0.
    """
    raise NotImplementedError("Problem B2: dsir_select")


# ---------------------------------------------------------------------------
# Problem B3 (20 points): the unigram tokenizer's lattice
# ---------------------------------------------------------------------------
def unigram_lattice(text: str, logp: dict[str, float], n_samples: int = 0, seed: int = 0) -> dict:
    """Marginal likelihood, Viterbi score and exact posterior samples under a unigram LM tokenizer.

    A segmentation x = (x_1, ..., x_M) of `text` into pieces of `logp` has log P(x) = sum_i
    logp[x_i] (Kudo 2018, eq. 6; Week 8 §7.2). Over the set S(text) of all segmentations:

        log_z   = log sum_{x in S} P(x)       (the forward algorithm, in log space)
        viterbi = max_{x in S} log P(x)

    Samples come from the posterior P(x | text) = P(x) / Z by forward filtering, backward sampling.
    With a(0) = 0 and a(j) = logsumexp over pieces text[i:j] of a(i) + logp[text[i:j]], start at
    j = len(text); the candidates are the pieces text[i:j] in logp that end at j and whose prefix
    text[:i] has a segmentation (a(i) > -inf), in order of increasing start i. Choose one with
    probability exp(a(i) + logp[text[i:j]] - a(j)); emit it, set j = i, and repeat until j = 0.
    (Emitted pieces come out last-first: reverse them.)

    RNG protocol, so that results are reproducible: rng = np.random.default_rng(seed). For each
    sample in turn and each backward step in turn, draw u = rng.random() and choose the first
    candidate whose cumulative probability (in the order above) is greater than u. If rounding
    leaves u at or above the last cumulative value, choose the last candidate.

    Args:
        text: a non-empty string.
        logp: piece -> log-probability. Pieces are non-empty strings and values finite floats;
            they need not sum to one.
        n_samples: number of posterior samples (>= 0).
        seed: seeds the RNG protocol above.
    Returns:
        A dict with
            "log_z": float, "viterbi": float,
            "bpc_marginal": -log_z / (ln 2 * len(text)), bits per character (Week 6 §5.1),
            "bpc_viterbi": -viterbi / (ln 2 * len(text)),
            "samples": a list of n_samples lists of pieces; each list concatenates to text.
    Raises:
        ValueError if text is empty or has no segmentation into pieces of logp.
    Constraints: O(len(text) * longest piece) work for log_z and viterbi; never enumerate the
    segmentations; exact for texts of thousands of characters (probabilities near 1e-3000).
    """
    raise NotImplementedError("Problem B3: unigram_lattice")


# ---------------------------------------------------------------------------
# Problem B4 (22 points): split-KV decoding with grouped-query attention
# ---------------------------------------------------------------------------
def flash_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_lens: torch.Tensor,
    n_splits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One decoding step of grouped-query attention over a KV cache, computed split-KV style.

    Sequence b has cache_lens[b] valid cached positions 0 .. cache_lens[b] - 1 (the new token's
    own key and value are already in the cache). Query head h reads KV head h // (H // H_kv), the
    mapping of repeat_interleave (Week 11 §6.1). With scale = 1 / sqrt(d), for each (b, h):

        s_j = scale * q[b, h] . k_cache[b, h // (H // H_kv), j]          for the valid j
        out[b, h] = sum_j softmax(s)_j * v_cache[b, h // (H // H_kv), j],   lse[b, h] = logsumexp_j s_j

    Compute it the way Flash-Decoding does (Week 10 §3.4): cut the positions 0 .. S_max - 1 into
    n_splits contiguous chunks of ceil(S_max / n_splits) positions each (the last chunks may be
    shorter, or empty). For each chunk compute a partial result (out_c, lse_c) over its valid
    positions only, and merge the partial results with the log-sum-exp rule.

    Args:
        q: (B, H, d) float32 or float64, one new query per sequence and head.
        k_cache: (B, H_kv, S_max, d) and v_cache: (B, H_kv, S_max, d_v), the dtype of q. Entries at
            positions >= cache_lens[b] are garbage and may be nan or inf.
        cache_lens: (B,) int64 with 0 <= cache_lens[b] <= S_max.
        n_splits: int >= 1; it may exceed S_max.
    Returns:
        (out, lse): out (B, H, d_v) and lse (B, H), both in q's dtype. A sequence with no valid
        position gets out = 0 and lse = -inf, never nan.
    Raises:
        ValueError if H is not a multiple of H_kv, or n_splits < 1.
    Constraints:
        - The loop over chunks is the only Python loop: none over B, H or positions.
        - Never expand K or V to H heads (no repeat_interleave, repeat or expand of the cache):
          view the queries as (B, H_kv, H // H_kv, d) instead.
        - Exact for scores up to 1e4 in magnitude.
    """
    raise NotImplementedError("Problem B4: flash_decode")


# ---------------------------------------------------------------------------
# Problem B5 (26 points): ZeRO-1 AdamW with token-weighted gradients
# ---------------------------------------------------------------------------
def zero1_adamw_step(
    params: list[torch.Tensor],
    rank_grads: list[list[torch.Tensor]],
    rank_tokens: list[int],
    states: list[dict] | None,
    *,
    lr: float,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    weight_decay: float = 0.1,
    max_norm: float = 1.0,
) -> tuple[list[torch.Tensor], list[dict], float]:
    """One data-parallel AdamW step with ZeRO stage 1 (sharded optimizer state), simulated in one process.

    n = len(rank_grads) ranks hold identical copies of `params`. rank_grads[r][i] is rank r's
    gradient of the SUM of its token losses with respect to params[i], over rank_tokens[r] valid
    tokens. The step must equal one AdamW step of single-process training on all n ranks' tokens:

     1. The gradient is the token-weighted mean (Week 9 §4.2):
            g = (sum_r rank_grads[r]) / (sum_r rank_tokens[r]).
     2. Flat layout (Week 10 §6.3): concatenate params[i].reshape(-1) in order (P elements in all)
        and zero-pad to n * s elements, s = ceil(P / n). Rank r owns flat slice [r*s, (r+1)*s).
     3. Reduce-scatter: rank r receives slice r of the summed flat gradients, divided by the total
        token count.
     4. Global-norm clipping as torch.nn.utils.clip_grad_norm_ (Week 9 §4.1): total_norm is the
        square root of the sum over ranks of ||shard_r||^2, and every shard is multiplied by
        min(1, max_norm / (total_norm + 1e-6)).
     5. AdamW on each shard, exactly as torch.optim.AdamW with its default flags: t = step + 1,
            theta <- theta * (1 - lr * weight_decay)
            m <- b1 * m + (1 - b1) * g ;  v <- b2 * v + (1 - b2) * g^2
            theta <- theta - lr / (1 - b1^t) * m / (sqrt(v) / sqrt(1 - b2^t) + eps)
     6. All-gather: concatenate the updated shards, drop the padding, and reshape into tensors
        shaped like params.

    Args:
        params: list of float tensors of any shapes, all one dtype. Not modified.
        rank_grads: n lists; rank_grads[r][i] has the shape of params[i]. Not modified.
        rank_tokens: n non-negative ints.
        states: the per-rank optimizer states returned by the previous call, or None for the first
            step (zero moments, step 0).
        lr, betas, eps, weight_decay, max_norm: as in torch.optim.AdamW and clip_grad_norm_;
            max_norm may be math.inf.
    Returns:
        (new_params, new_states, total_norm): new_params a list of new tensors shaped like params;
        new_states a list of n dicts {"step": int, "exp_avg": (s,) tensor, "exp_avg_sq": (s,)
        tensor}, each holding only its rank's shard; total_norm the global gradient norm before
        clipping, as a Python float.
    Raises:
        ValueError if sum(rank_tokens) == 0.
    Constraints: no torch.optim, no clip_grad_norm_; the per-rank work only touches its own
    s-element shard (a loop over ranks is fine).
    """
    raise NotImplementedError("Problem B5: zero1_adamw_step")
