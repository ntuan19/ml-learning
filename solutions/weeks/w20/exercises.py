"""Week 20 exercises (reference solutions): prompting, embeddings, RAG.

Implement each function, then grade yourself:

    pytest weeks/w20 -q                 # all tests (exercises + debug drills)
    pytest weeks/w20 -k bm25            # one exercise
    python check.py weeks/w20           # the gate

Rules: NumPy, SciPy and PyTorch only. Where a docstring says "no Python loops"
(Exercises 4, 5, 8 and 9), vectorize: the tests count the Python lines your function
runs on a small and a large input. Read the docstring first: it states shapes, dtypes,
the source equation and the constraints. The exercises get harder as the numbers go up.
Lecture notes: weeks/w20/notes.md. Paper guides: papers/rag.md, papers/colbert.md.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Exercise 1: fixed-size chunking with overlap
# ---------------------------------------------------------------------------
def chunk_spans(n_tokens: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Split a document of n_tokens tokens into overlapping windows of `size` tokens.

    Args:
        n_tokens: document length, >= 0.
        size: window length, >= 1.
        overlap: tokens shared by consecutive windows, 0 <= overlap < size.
    Returns:
        A list of half-open spans [(start, end), ...] in increasing order of start:
          * n_tokens == 0: [].
          * n_tokens <= size: [(0, n_tokens)].
          * otherwise windows start at 0, stride, 2*stride, ... (stride = size - overlap)
            for every start with start + size < n_tokens, followed by one final window
            (n_tokens - size, n_tokens). Every window has exactly `size` tokens, the
            last one ends at n_tokens, and no window is a sub-span of the one before it.
    Raises:
        ValueError if size < 1, overlap < 0 or overlap >= size.
    Notes: notes.md §2 (chunking).
    """
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError(f"need size >= 1 and 0 <= overlap < size, got size={size}, overlap={overlap}")
    if n_tokens <= 0:
        return []
    if n_tokens <= size:
        return [(0, n_tokens)]
    stride = size - overlap
    spans = [(s, s + size) for s in range(0, n_tokens - size, stride)]  # every start with s + size < n
    spans.append((n_tokens - size, n_tokens))  # shift the last window back so it is full-length
    return spans


# ---------------------------------------------------------------------------
# Exercise 2: IR metrics with BEIR / trec_eval conventions
# ---------------------------------------------------------------------------
def _check_unique(ranked: Sequence[str]) -> None:
    if len(set(ranked)) != len(ranked):
        raise ValueError("ranked list contains duplicate ids: deduplicate before scoring")


def recall_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    """Recall@k = |relevant ∩ top-k| / |relevant| for one query.

    Args:
        ranked: document ids, best first, no duplicates.
        qrels: {doc_id: relevance grade}; grades > 0 count as relevant.
        k: cutoff, >= 1.
    Returns:
        float in [0, 1]. A query with no relevant documents scores 0.0.
    Raises:
        ValueError on duplicate ids in `ranked` (they would inflate the score).
    Notes: notes.md §6.
    """
    _check_unique(ranked)
    relevant = {d for d, g in qrels.items() if g > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)  # divide by |rel|, not by k


def mrr_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    """Reciprocal rank of the first relevant document within the top k (0.0 if none).

    Ranks start at 1. Same arguments and duplicate rule as recall_at_k.
    """
    _check_unique(ranked)
    for rank, d in enumerate(ranked[:k], start=1):
        if qrels.get(d, 0) > 0:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    """nDCG@k with linear gain, the trec_eval / BEIR definition.

    DCG@k = sum_{i=1..k} rel_i / log2(i + 1), where rel_i is the grade of the document
    at rank i (0 if unjudged). IDCG@k is the DCG of the ideal ranking built from ALL
    judged grades in qrels (not only the retrieved ones). Returns DCG@k / IDCG@k, or
    0.0 when the query has no relevant documents. Same duplicate rule as recall_at_k.
    """
    _check_unique(ranked)
    gains = np.array([qrels.get(d, 0) for d in ranked[:k]], dtype=np.float64)
    gains = np.maximum(gains, 0.0)
    disc = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))  # ranks 1..k -> log2(2..k+1)
    dcg = float(gains @ disc[: len(gains)])
    ideal = np.sort(np.array([g for g in qrels.values() if g > 0], dtype=np.float64))[::-1][:k]
    if ideal.size == 0:
        return 0.0
    idcg = float(ideal @ disc[: len(ideal)])  # ideal ranking from all judged documents
    return dcg / idcg


# ---------------------------------------------------------------------------
# Exercise 3: reciprocal rank fusion
# ---------------------------------------------------------------------------
def rrf_fuse(
    rankings: Sequence[Sequence[str]],
    k: float = 60.0,
    weights: Sequence[float] | None = None,
    depth: int | None = None,
) -> tuple[list[str], np.ndarray]:
    """Reciprocal rank fusion (Cormack, Clarke and Buettcher, SIGIR 2009).

        RRF(d) = sum_r  w_r / (k + rank_r(d)),   rank_r(d) = 1 for the top document,

    summed over the input rankings that contain d (a ranking that misses d adds 0).

    Args:
        rankings: R ranked lists of ids, each without duplicates.
        k: smoothing constant, >= 0 (60 in the paper).
        weights: R non-negative weights (default all 1).
        depth: if given, only the first `depth` ids of each ranking take part.
    Returns:
        (ids, scores): every id that appears in any (truncated) ranking, sorted by
        score descending, ties broken by id ascending; scores is a float64 array
        aligned with ids.
    Notes: notes.md §5.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("need one weight per ranking")
    scores: dict[str, float] = {}
    for w, ranking in zip(weights, rankings):
        for rank, d in enumerate(ranking[:depth], start=1):  # ranks start at 1
            scores[d] = scores.get(d, 0.0) + w / (k + rank)
    ids = sorted(scores, key=lambda d: (-scores[d], d))
    return ids, np.array([scores[d] for d in ids], dtype=np.float64)


# ---------------------------------------------------------------------------
# Exercise 4: BM25 as a sparse matrix
# ---------------------------------------------------------------------------
def bm25_weights(tf: sp.spmatrix, k1: float = 0.9, b: float = 0.4) -> sp.csr_matrix:
    """Okapi BM25 term weights, so that scoring a batch of queries is one sparse matmul.

    For document d and term t with term frequency f = tf[d, t] > 0:

        W[d, t] = idf(t) * f * (k1 + 1) / (f + k1 * (1 - b + b * |d| / avgdl))
        idf(t)  = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))        (Lucene's variant, always > 0)

    where N is the number of documents, df(t) the number of documents containing t,
    |d| = sum_t tf[d, t] the document length and avgdl the mean document length.
    Then the BM25 score of every document for queries with term counts Qc (n_q, V) is
    Qc @ W.T: a query term that appears twice counts twice.

    Args:
        tf: (N, V) sparse matrix of non-negative term counts (any scipy sparse format).
        k1: term-frequency saturation, >= 0. b: length normalization in [0, 1].
    Returns:
        W: (N, V) float64 csr_matrix with the same sparsity pattern as tf.
    Constraints: no Python loops over documents or terms.
    Notes: notes.md §3 (derivation of the saturation and length terms).
    """
    tf = sp.csr_matrix(tf, dtype=np.float64)
    tf.eliminate_zeros()
    n_docs = tf.shape[0]
    dl = np.asarray(tf.sum(axis=1)).ravel()                    # |d|
    avgdl = dl.mean() if n_docs else 1.0
    df = np.bincount(tf.indices, minlength=tf.shape[1])         # documents containing each term
    idf = np.log1p((n_docs - df + 0.5) / (df + 0.5))
    rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))     # row index of every stored entry
    f = tf.data
    norm = k1 * (1.0 - b + b * dl[rows] / avgdl)                # length-normalized k1, per entry
    data = idf[tf.indices] * f * (k1 + 1.0) / (f + norm)
    return sp.csr_matrix((data, tf.indices.copy(), tf.indptr.copy()), shape=tf.shape)


# ---------------------------------------------------------------------------
# Exercise 5: dense retrieval over chunks, aggregated to documents (MaxP)
# ---------------------------------------------------------------------------
def dense_retrieve_maxp(
    q_emb: np.ndarray, chunk_emb: np.ndarray, chunk_doc: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Top-k documents by cosine similarity, where a document scores its best chunk.

    Args:
        q_emb: (n_q, dim) float query embeddings (any norm).
        chunk_emb: (n_chunks, dim) float chunk embeddings (any norm, none zero).
        chunk_doc: (n_chunks,) int document index of each chunk, values in 0..n_docs-1
            where n_docs = chunk_doc.max() + 1. Every document has at least one chunk.
        k: number of documents to return per query.
    Returns:
        (doc_idx, scores): (n_q, min(k, n_docs)) int64 and float64. Row i lists distinct
        documents, best first, ties broken by the lower document index. A document's
        score is max over its chunks of cos(q_i, chunk).
    Constraints: no Python loop over documents or chunks (a loop over queries is not
        needed either: use np.maximum.at or a sort).
    Notes: notes.md §4.
    """
    q = q_emb / np.linalg.norm(q_emb, axis=1, keepdims=True)    # cosine = dot of unit vectors
    c = chunk_emb / np.linalg.norm(chunk_emb, axis=1, keepdims=True)
    sims = q @ c.T                                              # (n_q, n_chunks)
    n_docs = int(chunk_doc.max()) + 1
    doc_scores = np.full((q.shape[0], n_docs), -np.inf)
    np.maximum.at(doc_scores, (slice(None), chunk_doc), sims)   # MaxP: best chunk per document
    k = min(k, n_docs)
    # lexsort sorts by the last key first: score descending, then document index ascending
    order = np.lexsort((np.broadcast_to(np.arange(n_docs), doc_scores.shape), -doc_scores), axis=1)[:, :k]
    return order.astype(np.int64), np.take_along_axis(doc_scores, order, axis=1)


# ---------------------------------------------------------------------------
# Exercise 6: InfoNCE with in-batch and hard negatives (DPR eq. 2)
# ---------------------------------------------------------------------------
def info_nce_loss(
    q: torch.Tensor,
    d_pos: torch.Tensor,
    d_neg: torch.Tensor | None = None,
    temperature: float = 0.05,
) -> torch.Tensor:
    """Contrastive loss with in-batch negatives (Karpukhin et al. 2020, eq. 2; van den Oord et al. 2018).

    Query i's candidates are every positive in the batch (column i is its own) plus every
    hard negative in the batch, shared across queries as in DPR §3.2. With cosine
    similarity s(a, b) and temperature tau:

        loss_i = -log  exp(s(q_i, p_i)/tau) / sum_{c in candidates} exp(s(q_i, c)/tau)

    Args:
        q: (B, dim) query embeddings. d_pos: (B, dim) positives, d_pos[i] pairs with q[i].
        d_neg: optional (B, n_neg, dim) hard negatives, n_neg >= 1.
        temperature: tau > 0 (0.05 = sentence-transformers' scale 20).
    Returns:
        Scalar tensor: the mean of loss_i over the batch, differentiable in all inputs.
    Constraints: numerically stable for tau = 0.01 (use cross_entropy / logsumexp).
    Notes: notes.md §4.2.
    """
    qn = F.normalize(q, dim=-1)
    cands = d_pos if d_neg is None else torch.cat([d_pos, d_neg.reshape(-1, d_neg.shape[-1])], dim=0)
    logits = qn @ F.normalize(cands, dim=-1).T / temperature   # (B, B + B*n_neg), divide by tau
    labels = torch.arange(q.shape[0], device=q.device)          # positive of query i sits in column i
    return F.cross_entropy(logits, labels)                       # log-softmax over candidates (dim=1)


# ---------------------------------------------------------------------------
# Exercise 7: contextual calibration of a few-shot prompt (Zhao et al. 2021)
# ---------------------------------------------------------------------------
def contextual_calibration(
    label_probs: np.ndarray, cf_probs: np.ndarray, mode: str = "diag"
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrate an in-context classifier with content-free inputs (Calibrate Before Use, §5).

    Each row of label_probs holds the LM's probabilities of the C label words for one
    test input; rows of cf_probs are the same for content-free inputs such as "N/A",
    "[MASK]" and "" placed in the same prompt. Steps:
      1. Renormalize every row (of both arrays) to sum to 1 over the C labels: p_hat.
      2. p_cf = the mean of the renormalized content-free rows (it sums to 1).
      3. mode="diag": W = diag(p_cf)^-1, b = 0  (the paper's choice for classification).
         mode="bias": W = I,             b = -p_cf (footnote 7).
      4. scores = W p_hat + b for every test row; prediction = argmax.
    So with mode="diag" the content-free input itself scores the same for every label.

    Args:
        label_probs: (n, C) non-negative, rows with a positive sum.
        cf_probs: (m, C) or (C,) non-negative, m >= 1 content-free inputs.
        mode: "diag" or "bias".
    Returns:
        (scores, pred): (n, C) float64 calibrated scores and (n,) int64 predictions.
    Notes: notes.md §1 (prompting) and §1.2.
    """
    p = np.asarray(label_probs, dtype=np.float64)
    p = p / p.sum(axis=1, keepdims=True)                        # renormalize over the label words
    cf = np.atleast_2d(np.asarray(cf_probs, dtype=np.float64))
    p_cf = (cf / cf.sum(axis=1, keepdims=True)).mean(axis=0)    # average several content-free inputs
    if mode == "diag":
        scores = p / p_cf                                       # W = diag(p_cf)^-1, b = 0
    elif mode == "bias":
        scores = p - p_cf                                       # W = I, b = -p_cf
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return scores, scores.argmax(axis=1).astype(np.int64)


# ---------------------------------------------------------------------------
# Exercise 8: binary embeddings, Hamming search and float rescoring
# ---------------------------------------------------------------------------
def sign_bits(X: np.ndarray, R: np.ndarray | None = None) -> np.ndarray:
    """Pack the signs of X (or of the random projections X @ R) into bits.

    Args:
        X: (n, dim) float.
        R: optional (dim, n_bits) projection (random-hyperplane LSH, Charikar 2002).
            Without R, the bits are the signs of the coordinates themselves (binary
            quantization) and n_bits = dim.
    Returns:
        (n, ceil(n_bits / 8)) uint8: bit j of row i is 1 iff (X @ R)[i, j] > 0, packed
        big-endian as np.packbits does (padding bits are 0).
    Notes: notes.md §4.4 (why a bit differs with probability angle / pi).
    """
    Z = X if R is None else X @ R
    return np.packbits(Z > 0, axis=1)


def hamming_distances(a_bits: np.ndarray, b_bits: np.ndarray) -> np.ndarray:
    """All-pairs Hamming distances between packed bit codes.

    Args:
        a_bits: (n_a, n_bytes) uint8. b_bits: (n_b, n_bytes) uint8.
    Returns:
        (n_a, n_b) int64 counts of differing bits.
    Constraints: no Python loops; popcount the XOR (np.bitwise_count, or a 256-entry
        lookup table) instead of unpacking to one byte per bit.
    """
    x = np.bitwise_xor(a_bits[:, None, :], b_bits[None, :, :])  # (n_a, n_b, n_bytes)
    return np.bitwise_count(x).sum(axis=-1, dtype=np.int64)     # popcount per byte, then sum


def binary_search_rescore(
    q_emb: np.ndarray, doc_bits: np.ndarray, doc_emb: np.ndarray, k: int, rescore_multiplier: int = 4
) -> np.ndarray:
    """Two-stage search: Hamming shortlist from binary codes, then exact float rescoring.

    Stage 1 binarizes the queries with sign_bits (no projection), takes for each query
    the r = min(n_docs, k * rescore_multiplier) documents with the smallest Hamming
    distance (ties: lower document index first). Stage 2 rescores only those r
    documents by the dot product q . doc_emb (the full-precision vectors, fetched from
    slower storage in a real system) and keeps the best k.

    Args:
        q_emb: (n_q, dim) float. doc_bits: (n_docs, dim/8) uint8 from sign_bits(doc_emb).
        doc_emb: (n_docs, dim) float. k <= n_docs. rescore_multiplier >= 1.
    Returns:
        (n_q, k) int64 document indices, best first by dot product (ties: lower index).
    """
    dist = hamming_distances(sign_bits(q_emb), doc_bits)        # (n_q, n_docs)
    n_docs = dist.shape[1]
    r = min(n_docs, k * rescore_multiplier)
    idx = np.broadcast_to(np.arange(n_docs), dist.shape)
    short = np.lexsort((idx, dist), axis=1)[:, :r]              # stage 1: smallest distance, then index
    exact = np.einsum("qd,qrd->qr", q_emb, doc_emb[short])      # stage 2: float dot on r candidates
    order = np.lexsort((short, -exact), axis=1)[:, :k]
    return np.take_along_axis(short, order, axis=1).astype(np.int64)


# ---------------------------------------------------------------------------
# Exercise 9: ColBERT late interaction (Khattab and Zaharia 2020, eq. 3)
# ---------------------------------------------------------------------------
def colbert_maxsim(
    Q: torch.Tensor, q_mask: torch.Tensor, D: torch.Tensor, d_mask: torch.Tensor
) -> torch.Tensor:
    """Late-interaction relevance S_{q,d} = sum_i max_j  E_q[i] . E_d[j]   (ColBERT eq. 3).

    Args:
        Q: (n_q, Lq, dim) query token embeddings (already L2-normalized by the encoder).
        q_mask: (n_q, Lq) bool, True for real query tokens. ColBERT's [mask] augmentation
            tokens are real tokens here (True); only padding is False.
        D: (n_d, Ld, dim) document token embeddings.
        d_mask: (n_d, Ld) bool, True for real document tokens; every document has >= 1.
    Returns:
        (n_q, n_d) float scores. Padded document tokens never win a max, whatever their
        values; padded query tokens add nothing. Differentiable in Q and D.
    Constraints: no Python loops (one einsum, a masked max and a masked sum).
    Notes: papers/colbert.md and notes.md §4.3.
    """
    sim = torch.einsum("aid,bjd->abij", Q, D)                    # (n_q, n_d, Lq, Ld) token dots
    sim = sim.masked_fill(~d_mask[None, :, None, :], float("-inf"))  # padding never wins the max
    best = sim.max(dim=-1).values                                # MaxSim per query token
    best = best.masked_fill(~q_mask[:, None, :], 0.0)            # padded query tokens add nothing
    return best.sum(dim=-1)


# ---------------------------------------------------------------------------
# Exercise 10: the RAG marginal likelihoods (Lewis et al. 2020, §2.1)
# ---------------------------------------------------------------------------
def rag_nll(
    doc_logits: torch.Tensor,
    token_logprobs: torch.Tensor,
    token_mask: torch.Tensor,
    mode: str = "sequence",
) -> torch.Tensor:
    """Negative marginal log-likelihood of RAG-Sequence or RAG-Token over the top-K documents.

    The retriever gives p_eta(z|x) = softmax(doc_logits) over the K retrieved documents.
    token_logprobs[b, z, i] = log p_theta(y_i | x, z, y_<i) for the gold token y_i.

        RAG-Sequence:  p(y|x) = sum_z p_eta(z|x) prod_i p_theta(y_i | x, z, y_<i)
        RAG-Token:     p(y|x) = prod_i sum_z p_eta(z|x) p_theta(y_i | x, z, y_<i)

    Only positions with token_mask True count (padding is excluded; its log-probs may
    be any finite number).

    Args:
        doc_logits: (B, K) float retrieval scores (unnormalized).
        token_logprobs: (B, K, T) float log-probabilities, <= 0.
        token_mask: (B, T) bool.
        mode: "sequence" or "token".
    Returns:
        (B,) float NLL = -log p(y|x), differentiable in doc_logits and token_logprobs.
    Constraints: work in log space with logsumexp; T = 500 tokens at log-prob -3 each
        must not underflow (exp(-1500) is 0 in float64).
    Notes: notes.md §7 (derivation and the retriever gradient); papers/rag.md.
    """
    log_prior = torch.log_softmax(doc_logits, dim=-1)                 # (B, K), top-K renormalized
    lp = token_logprobs * token_mask[:, None, :].to(token_logprobs.dtype)  # zero out padding
    if mode == "sequence":
        seq = lp.sum(dim=-1)                                          # log prod_i p(y_i|x,z,y<i)
        return -torch.logsumexp(log_prior + seq, dim=-1)              # marginalize z once
    if mode == "token":
        per_tok = torch.logsumexp(log_prior[:, :, None] + token_logprobs, dim=1)  # (B, T)
        per_tok = per_tok * token_mask.to(per_tok.dtype)              # marginalize z per token
        return -per_tok.sum(dim=-1)
    raise ValueError(f"unknown mode {mode!r}")
