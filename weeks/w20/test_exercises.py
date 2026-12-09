"""Tests for Week 20: run `pytest weeks/w20 -q`, or one exercise with `-k <name>`.

References used: loop implementations written straight from each paper's formula,
scikit-learn's ndcg_score, PyTorch's cross_entropy and autograd (float64), np.unpackbits,
closed-form values and small cases you can check by hand. Every test fails against the
blank stubs and the buggy debug files; see `python check.py --verify weeks/w20`.
"""
import math
import sys

import numpy as np
import pytest
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.metrics import ndcg_score

from mlgrade import load

ex = load(__file__)
dbg_pool = load(__file__, "debug_mean_pool")
dbg_fuse = load(__file__, "debug_hybrid_fusion")


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Exercise 1: chunk_spans
# ---------------------------------------------------------------------------
def test_chunk_spans_hand_examples():
    assert ex.chunk_spans(10, 4, 2) == [(0, 4), (2, 6), (4, 8), (6, 10)]
    assert ex.chunk_spans(11, 4, 2) == [(0, 4), (2, 6), (4, 8), (6, 10), (7, 11)], (
        "the last window is shifted back to (n - size, n), so every window has `size` tokens"
    )
    assert ex.chunk_spans(3, 4, 1) == [(0, 3)], "a document shorter than one window is one chunk"
    assert ex.chunk_spans(0, 4, 1) == []


@pytest.mark.parametrize("n,size,overlap", [(100, 16, 4), (17, 16, 4), (16, 16, 0), (257, 32, 31), (1000, 128, 32)])
def test_chunk_spans_cover_every_token_with_full_windows(n, size, overlap):
    spans = ex.chunk_spans(n, size, overlap)
    stride = size - overlap
    assert spans[0][0] == 0 and spans[-1][1] == n
    assert all(e - s == min(size, n) for s, e in spans), "every window must be full length"
    starts = [s for s, _ in spans]
    assert starts == sorted(set(starts)), "starts must strictly increase (no duplicate or contained windows)"
    assert all(e1 - s2 >= overlap for (_, e1), (s2, _) in zip(spans, spans[1:])), "consecutive windows share >= overlap tokens"
    covered = np.zeros(n, bool)
    for s, e in spans:
        covered[s:e] = True
    assert covered.all(), "every token must be in some chunk (a dropped tail is a classic bug)"
    expected = 1 if n <= size else math.ceil((n - size) / stride) + 1
    assert len(spans) == expected, f"expected {expected} windows, got {len(spans)}"


def test_chunk_spans_rejects_bad_arguments():
    for args in [(10, 4, 4), (10, 4, 5), (10, 0, 0), (10, 4, -1)]:
        with pytest.raises(ValueError):
            ex.chunk_spans(*args)


# ---------------------------------------------------------------------------
# Exercise 2: recall_at_k, mrr_at_k, ndcg_at_k
# ---------------------------------------------------------------------------
RANKED = ["d3", "d1", "d7", "d2", "d9"]
QRELS = {"d1": 1, "d2": 2, "d5": 1}


def test_ir_metrics_hand_example():
    assert ex.recall_at_k(RANKED, QRELS, 3) == pytest.approx(1 / 3)
    assert ex.recall_at_k(RANKED, QRELS, 5) == pytest.approx(2 / 3), "d5 is relevant but never retrieved"
    assert ex.mrr_at_k(RANKED, QRELS, 5) == pytest.approx(0.5)
    assert ex.mrr_at_k(RANKED, QRELS, 1) == 0.0, "the first relevant document is at rank 2 > k"
    # DCG = 1/log2(3) + 2/log2(5); IDCG uses ALL judged grades [2, 1, 1], including unretrieved d5.
    assert ex.ndcg_at_k(RANKED, QRELS, 5) == pytest.approx(0.47662611018851303, abs=1e-12)


def test_recall_divides_by_relevant_count_not_k():
    qrels = {"a": 1, "b": 1, "c": 1}
    assert ex.recall_at_k(["a", "x", "y"], qrels, 1) == pytest.approx(1 / 3), "precision@1 would be 1.0"
    assert ex.recall_at_k(["a", "b", "c", "x"], qrels, 10) == 1.0


def test_ndcg_matches_sklearn_with_graded_labels():
    rng = _rng(1)
    for trial in range(20):
        n_docs = 30
        grades = rng.integers(0, 4, n_docs) * (rng.random(n_docs) < 0.3)
        if grades.sum() == 0:
            grades[0] = 2
        ids = [f"d{i}" for i in range(n_docs)]
        qrels = {d: int(g) for d, g in zip(ids, grades) if g > 0}
        perm = rng.permutation(n_docs)[:20]                       # a 20-document ranking; some relevant docs missing
        ranked = [ids[i] for i in perm]
        score = np.full(n_docs, -1e9)
        score[perm] = -np.arange(len(perm))                       # earlier rank = higher score
        for k in (1, 5, 10):
            ref = ndcg_score(grades[None, :], score[None, :], k=k)
            got = ex.ndcg_at_k(ranked, qrels, k)
            assert got == pytest.approx(ref, abs=1e-12), (
                f"trial {trial} k={k}: {got} vs sklearn {ref}. Gain is the grade (linear), discount "
                "1/log2(rank + 1), IDCG from all judged grades"
            )


def test_ir_metrics_ignore_zero_grades_and_empty_qrels():
    qrels = {"a": 0, "b": 1}
    assert ex.recall_at_k(["a", "b"], qrels, 1) == 0.0, "grade 0 means judged NOT relevant"
    assert ex.mrr_at_k(["a", "b"], qrels, 2) == pytest.approx(0.5)
    assert ex.ndcg_at_k(["a", "b"], qrels, 2) == pytest.approx(1 / math.log2(3))
    for f in (ex.recall_at_k, ex.mrr_at_k, ex.ndcg_at_k):
        assert f(["a", "b"], {}, 5) == 0.0 and f(["a", "b"], {"a": 0}, 5) == 0.0


def test_ir_metrics_reject_duplicate_ids():
    for f in (ex.recall_at_k, ex.mrr_at_k, ex.ndcg_at_k):
        with pytest.raises(ValueError):
            f(["d1", "d1", "d2"], QRELS, 3)                       # chunk-level hits not deduplicated to docs


# ---------------------------------------------------------------------------
# Exercise 3: rrf_fuse
# ---------------------------------------------------------------------------
def test_rrf_hand_example():
    ids, scores = ex.rrf_fuse([["a", "b", "c"], ["b", "c", "d"]], k=60)
    assert ids == ["b", "c", "a", "d"]
    assert np.allclose(scores, [1 / 62 + 1 / 61, 1 / 63 + 1 / 62, 1 / 61, 1 / 63], rtol=0, atol=1e-15), (
        "RRF(d) = sum 1 / (k + rank) with rank 1 for the top document"
    )
    assert isinstance(scores, np.ndarray) and scores.dtype == np.float64


def test_rrf_ranks_start_at_one():
    ids, scores = ex.rrf_fuse([["a", "b"]], k=0)
    assert ids == ["a", "b"] and np.allclose(scores, [1.0, 0.5]), "with k = 0 the top document scores 1/1"


def test_rrf_weights_depth_and_ties():
    ids, scores = ex.rrf_fuse([["a", "b"], ["b", "a"]], k=60, weights=[2.0, 0.0])
    assert ids == ["a", "b"] and np.allclose(scores, [2 / 61, 2 / 62])
    ids, _ = ex.rrf_fuse([["y", "x"], ["x", "y"]], k=60)
    assert ids == ["x", "y"], "equal scores: break ties by id ascending, not by first appearance"
    ids, scores = ex.rrf_fuse([["d", "e", "f"], ["a", "b", "c"]], k=10, depth=1)
    assert ids == ["a", "d"] and np.allclose(scores, [1 / 11, 1 / 11]), "depth truncates every input ranking"


def test_rrf_ignores_score_scale_and_rewards_agreement():
    rng = _rng(2)
    docs = [f"d{i}" for i in range(50)]
    r1 = [docs[i] for i in rng.permutation(50)]
    r2 = [docs[i] for i in rng.permutation(50)]
    ids, scores = ex.rrf_fuse([r1, r2])
    assert sorted(ids) == sorted(docs) and np.all(np.diff(scores) <= 0)
    both_top = set(r1[:10]) & set(r2[:10])
    for d in both_top:
        assert ids.index(d) < 20, "a document near the top of both lists must rank near the top of the fusion"


# ---------------------------------------------------------------------------
# Exercise 4: bm25_weights
# ---------------------------------------------------------------------------
def _bm25_loop(tf_dense: np.ndarray, k1: float, b: float) -> np.ndarray:
    """Straight from the formula, one entry at a time."""
    N, V = tf_dense.shape
    dl = tf_dense.sum(1)
    avgdl = dl.mean()
    W = np.zeros_like(tf_dense, dtype=np.float64)
    for t in range(V):
        df = int((tf_dense[:, t] > 0).sum())
        idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
        for d in range(N):
            f = tf_dense[d, t]
            if f > 0:
                W[d, t] = idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl[d] / avgdl))
    return W


def _random_tf(seed=3, n_docs=40, vocab=60):
    rng = _rng(seed)
    dense = rng.poisson(0.6, (n_docs, vocab)) * (rng.random((n_docs, vocab)) < 0.4)
    dense *= rng.integers(1, 4, (n_docs, 1))                     # documents of very different lengths
    dense[:, 0] = rng.integers(1, 3, n_docs)                     # a term that occurs in every document
    return dense.astype(np.float64)


def test_bm25_hand_example():
    tf = sp.csr_matrix(np.array([[2, 0, 1], [0, 1, 0], [1, 1, 1]], dtype=float))
    W = ex.bm25_weights(tf, k1=0.9, b=0.4)
    assert sp.issparse(W) and W.format == "csr" and W.dtype == np.float64
    # idf = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = ln 1.6; avgdl = 7/3
    assert W[0, 0] == pytest.approx(0.5947714813480764, abs=1e-12)
    assert W[1, 1] == pytest.approx(0.5270698371811369, abs=1e-12)
    assert W[2, 2] == pytest.approx(0.4458664956468105, abs=1e-12)
    assert W.nnz == tf.nnz, "W must keep tf's sparsity pattern"


@pytest.mark.parametrize("k1,b", [(0.9, 0.4), (1.2, 0.75), (2.0, 1.0), (1.5, 0.0)])
def test_bm25_matches_loop_reference(k1, b):
    tf = _random_tf()
    W = ex.bm25_weights(sp.coo_matrix(tf), k1=k1, b=b)        # any sparse input format
    assert np.allclose(W.toarray(), _bm25_loop(tf, k1, b), rtol=0, atol=1e-12), (
        "check df (number of documents containing t, not total occurrences), avgdl and the length term"
    )


def test_bm25_idf_positive_and_tf_saturates():
    tf = _random_tf()
    W = ex.bm25_weights(sp.csr_matrix(tf), k1=0.9, b=0.4).toarray()
    assert (W[:, 0] > 0).all(), "Lucene's idf ln(1 + ...) stays positive even for a term in every document"
    N = tf.shape[0]
    df = (tf > 0).sum(0)
    idf = np.log1p((N - df + 0.5) / (df + 0.5))
    assert (W <= idf * (0.9 + 1) + 1e-12).all(), "a term's weight is bounded by idf * (k1 + 1)"
    W0 = ex.bm25_weights(sp.csr_matrix(tf), k1=0.0, b=0.4).toarray()
    assert np.allclose(W0[tf > 0], np.broadcast_to(idf, tf.shape)[tf > 0]), "k1 = 0 makes term frequency binary"


def test_bm25_length_normalization_direction():
    tf = np.zeros((3, 4))
    tf[0, :2] = [1, 4]          # short document (length 5) containing term 0 once
    tf[1, :2] = [1, 49]         # long document (length 50) containing term 0 once
    tf[2, 2:] = [3, 3]
    W = ex.bm25_weights(sp.csr_matrix(tf), k1=1.2, b=0.75).toarray()
    assert W[0, 0] > W[1, 0], "with b > 0 the same term count in a longer document is worth less"
    Wb0 = ex.bm25_weights(sp.csr_matrix(tf), k1=1.2, b=0.0).toarray()
    assert Wb0[0, 0] == pytest.approx(Wb0[1, 0]), "b = 0 switches length normalization off"


def test_bm25_scoring_is_a_sparse_matmul():
    tf = _random_tf()
    W = ex.bm25_weights(sp.csr_matrix(tf))
    Qc = sp.csr_matrix(np.array([[0, 1, 1, 0] + [0] * 56, [0, 2, 0, 1] + [0] * 56], dtype=float))
    S = (Qc @ W.T).toarray()
    ref = _bm25_loop(tf, 0.9, 0.4)
    assert np.allclose(S[0], ref[:, 1] + ref[:, 2]) and np.allclose(S[1], 2 * ref[:, 1] + ref[:, 3])


# ---------------------------------------------------------------------------
# Exercise 5: dense_retrieve_maxp
# ---------------------------------------------------------------------------
def _maxp_loop(q, c, chunk_doc, k):
    n_docs = chunk_doc.max() + 1
    out_i, out_s = [], []
    for qi in q:
        best = np.full(n_docs, -np.inf)
        for ch, d in zip(c, chunk_doc):
            s = qi @ ch / (np.linalg.norm(qi) * np.linalg.norm(ch))
            best[d] = max(best[d], s)
        order = sorted(range(n_docs), key=lambda d: (-best[d], d))[:k]
        out_i.append(order)
        out_s.append(best[order])
    return np.array(out_i), np.array(out_s)


def test_dense_retrieve_maxp_matches_loop_reference():
    rng = _rng(4)
    q = rng.normal(size=(6, 16))
    c = rng.normal(size=(90, 16)) * rng.uniform(0.2, 5.0, (90, 1))   # chunk norms vary a lot
    chunk_doc = np.concatenate([np.arange(25), rng.integers(0, 25, 65)])
    idx, scores = ex.dense_retrieve_maxp(q, c, chunk_doc, k=7)
    ref_i, ref_s = _maxp_loop(q, c, chunk_doc, 7)
    assert idx.shape == (6, 7) and scores.shape == (6, 7)
    assert np.array_equal(idx, ref_i), "rank documents by cosine (normalize both sides) of their best chunk"
    assert np.allclose(scores, ref_s, atol=1e-12)


def test_dense_retrieve_maxp_uses_best_chunk_not_mean():
    q = np.array([[1.0, 0.0]])
    c = np.array([[1.0, 0.0], [-1.0, 0.1], [-1.0, -0.1],   # doc 0: one perfect chunk, two bad ones
                  [0.7, 0.7], [0.7, 0.7]])                  # doc 1: two decent chunks
    idx, scores = ex.dense_retrieve_maxp(q, c, np.array([0, 0, 0, 1, 1]), k=2)
    assert idx.tolist() == [[0, 1]], "MaxP: a document scores its BEST chunk"
    assert scores[0, 0] == pytest.approx(1.0)


def test_dense_retrieve_maxp_ties_and_k_larger_than_corpus():
    c = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    idx, _ = ex.dense_retrieve_maxp(np.array([[0.0, 2.0]]), c, np.array([3, 0, 1, 2]), k=10)
    assert idx.shape == (1, 4), "k is capped at the number of documents"
    assert idx[0, :2].tolist() == [1, 3], "documents 1 and 3 tie (identical chunks): lower index first"
    assert len(set(idx[0].tolist())) == 4, "each document appears once"


def test_dense_retrieve_maxp_negative_scores_and_many_ties():
    # Every chunk of every document points away from the query: the best chunk is still negative.
    q = np.array([[1.0, 0.0]])
    c = np.array([[-1.0, 0.2], [-1.0, -0.5],                  # doc 0: best cosine -0.894
                  [-0.2, 1.0],                                # doc 1: -0.196
                  [-1.0, 0.0]])                               # doc 2: -1
    idx, scores = ex.dense_retrieve_maxp(q, c, np.array([0, 0, 1, 2]), k=3)
    assert idx.tolist() == [[1, 0, 2]], "a document's score is the max of its (negative) chunk cosines, not 0"
    assert np.allclose(scores, [[-0.2 / math.sqrt(1.04), -1 / math.sqrt(1.25), -1.0]], atol=1e-12), (
        "start the per-document max at -inf: starting at 0 turns every all-negative document into a 0"
    )
    # 40 documents with one-hot chunks: documents d and d' tie exactly when d % 4 == d' % 4.
    chunk_doc = np.arange(40)
    idx, _ = ex.dense_retrieve_maxp(np.array([[3.0, 1.0, 2.0, 0.5]]), np.eye(4)[chunk_doc % 4], chunk_doc, k=40)
    ref = sorted(range(40), key=lambda d: (-[3.0, 1.0, 2.0, 0.5][d % 4], d))
    assert idx[0].tolist() == ref, (
        "ties must go to the lower document index: np.argsort's default sort is not stable beyond 16 items"
    )


# ---------------------------------------------------------------------------
# Exercise 6: info_nce_loss
# ---------------------------------------------------------------------------
def _info_nce_ref(q, p, n, tau):
    qn = q / q.norm(dim=-1, keepdim=True)
    cands = p if n is None else torch.cat([p, n.reshape(-1, n.shape[-1])])
    cn = cands / cands.norm(dim=-1, keepdim=True)
    logits = qn @ cn.T / tau
    logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    return -logp[torch.arange(len(q)), torch.arange(len(q))].mean()


def test_info_nce_matches_reference_in_batch_only():
    g = torch.Generator().manual_seed(0)
    q, p = torch.randn(8, 16, generator=g, dtype=torch.float64), torch.randn(8, 16, generator=g, dtype=torch.float64)
    for tau in (1.0, 0.05):
        got = ex.info_nce_loss(q, p, temperature=tau)
        assert got.shape == () and torch.allclose(got, _info_nce_ref(q, p, None, tau), atol=1e-10), (
            f"tau={tau}: logits are cos(q_i, d_j) / tau, labels arange(B), softmax over candidates (dim 1)"
        )


def test_info_nce_hard_negatives_are_shared_across_the_batch():
    g = torch.Generator().manual_seed(1)
    q, p = torch.randn(6, 12, generator=g, dtype=torch.float64), torch.randn(6, 12, generator=g, dtype=torch.float64)
    n = torch.randn(6, 3, 12, generator=g, dtype=torch.float64)
    got = ex.info_nce_loss(q, p, n, temperature=0.1)
    assert torch.allclose(got, _info_nce_ref(q, p, n, 0.1), atol=1e-10), (
        "every hard negative in the batch is a candidate for every query (DPR §3.2)"
    )
    assert got > ex.info_nce_loss(q, p, temperature=0.1), "more negatives can only raise the loss"


def test_info_nce_closed_form_and_scale_invariance():
    B, tau = 5, 0.2
    E = torch.eye(B, dtype=torch.float64)
    expected = math.log(1 + (B - 1) * math.exp(-1 / tau))     # orthonormal pairs: logits = I / tau
    assert ex.info_nce_loss(E, E, temperature=tau).item() == pytest.approx(expected, rel=1e-10)
    g = torch.Generator().manual_seed(2)
    q, p = torch.randn(7, 9, generator=g, dtype=torch.float64), torch.randn(7, 9, generator=g, dtype=torch.float64)
    scale = torch.linspace(0.1, 10, 7, dtype=torch.float64)[:, None]
    assert torch.allclose(ex.info_nce_loss(q * scale, p, temperature=0.1), ex.info_nce_loss(q, p, temperature=0.1)), (
        "cosine similarity ignores vector norms"
    )


def test_info_nce_stable_and_differentiable():
    g = torch.Generator().manual_seed(3)
    q = torch.randn(64, 32, generator=g)
    p = q + 0.01 * torch.randn(64, 32, generator=g)
    loss = ex.info_nce_loss(q, p, temperature=0.01)
    assert torch.isfinite(loss), "use cross_entropy or logsumexp: exp(1 / 0.01) overflows float32"
    q64 = torch.randn(4, 6, generator=g, dtype=torch.float64, requires_grad=True)
    p64 = torch.randn(4, 6, generator=g, dtype=torch.float64, requires_grad=True)
    n64 = torch.randn(4, 2, 6, generator=g, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b, c: ex.info_nce_loss(a, b, c, temperature=0.3), (q64, p64, n64))


# ---------------------------------------------------------------------------
# Exercise 7: contextual_calibration
# ---------------------------------------------------------------------------
def test_contextual_calibration_flips_a_biased_prediction():
    # The paper's example: with the N/A input the prompt scores 61.8% Positive.
    scores, pred = ex.contextual_calibration(np.array([[0.6, 0.4]]), np.array([0.618, 0.382]))
    assert np.allclose(scores, [[0.6 / 0.618, 0.4 / 0.382]])
    assert pred.tolist() == [1], "60% Positive is BELOW the prompt's 61.8% prior, so calibration predicts Negative"
    assert pred.dtype == np.int64 and scores.dtype == np.float64


def test_contextual_calibration_content_free_input_becomes_uniform():
    rng = _rng(5)
    cf = rng.dirichlet(np.ones(4), size=3)
    scores, _ = ex.contextual_calibration(cf.mean(0, keepdims=True), cf)
    assert np.allclose(scores, 1.0), "W = diag(p_cf)^-1 maps the averaged content-free input to equal scores"


def test_contextual_calibration_renormalizes_and_bias_mode():
    raw = np.array([[0.06, 0.04], [0.002, 0.018]])          # label-word probabilities need not sum to 1
    cf_raw = np.array([[0.35, 0.15], [0.03, 0.07]])          # two content-free inputs, also unnormalized
    p = raw / raw.sum(1, keepdims=True)
    cf = cf_raw / cf_raw.sum(1, keepdims=True)
    p_cf = cf.mean(0)                                         # = (0.5, 0.5)
    s_diag, _ = ex.contextual_calibration(raw, cf_raw)
    assert np.allclose(s_diag, p / p_cf), "renormalize every row over the label words, then average the cf rows"
    s_bias, pred = ex.contextual_calibration(raw, cf_raw, mode="bias")
    assert np.allclose(s_bias, p - p_cf) and pred.tolist() == [0, 1]


def test_contextual_calibration_recovers_accuracy_of_a_biased_prompt():
    rng = _rng(6)
    n, C = 400, 3
    y = rng.integers(0, C, n)
    true_p = rng.dirichlet(np.ones(C) * 0.5, n)
    true_p[np.arange(n), y] += 1.0
    true_p /= true_p.sum(1, keepdims=True)
    bias = np.array([4.0, 1.0, 0.5])                          # the prompt favors label 0
    observed = true_p * bias
    cf = bias / bias.sum()                                    # a content-free input reveals the bias
    before = (observed.argmax(1) == y).mean()
    _, pred = ex.contextual_calibration(observed, cf)
    after = (pred == y).mean()
    assert before < 0.7 and after > 0.95, f"accuracy {before:.2f} -> {after:.2f}; dividing by p_cf removes the bias"


# ---------------------------------------------------------------------------
# Exercise 8: sign_bits, hamming_distances, binary_search_rescore
# ---------------------------------------------------------------------------
def test_sign_bits_packing():
    X = np.array([[0.5, -1.0, 2.0, 0.0, -0.1, 3.0, 1.0, -2.0, 0.7, -0.7]])
    bits = ex.sign_bits(X)
    assert bits.dtype == np.uint8 and bits.shape == (1, 2), "10 bits pack into 2 bytes"
    assert bits.tolist() == [[0b10100110, 0b10000000]], "bit = 1 iff value > 0 (0.0 gives 0), big-endian"
    R = _rng(7).normal(size=(10, 24))
    assert np.array_equal(ex.sign_bits(X, R), np.packbits(X @ R > 0, axis=1))


def test_hamming_distances_match_unpacked_reference():
    rng = _rng(8)
    a = rng.integers(0, 256, (5, 12), dtype=np.uint8)
    b = rng.integers(0, 256, (7, 12), dtype=np.uint8)
    got = ex.hamming_distances(a, b)
    ref = (np.unpackbits(a, axis=1)[:, None, :] != np.unpackbits(b, axis=1)[None, :, :]).sum(-1)
    assert got.shape == (5, 7) and got.dtype == np.int64 and np.array_equal(got, ref)


def test_random_hyperplane_bits_estimate_the_angle():
    rng = _rng(9)
    n_bits, dim = 8192, 32
    R = rng.normal(size=(dim, n_bits))
    x = rng.normal(size=dim)
    u = rng.normal(size=dim)
    u -= (u @ x) / (x @ x) * x                               # orthogonal to x
    thetas = np.array([0.1, 0.5, 1.0, 2.0, 3.0])
    Y = np.stack([math.cos(t) * x / np.linalg.norm(x) + math.sin(t) * u / np.linalg.norm(u) for t in thetas])
    frac = ex.hamming_distances(ex.sign_bits(x[None], R), ex.sign_bits(Y, R))[0] / n_bits
    assert np.allclose(frac, thetas / np.pi, atol=0.02), (
        f"P[bit differs] = theta / pi for random hyperplanes (Charikar 2002); got {frac}"
    )


def test_binary_search_rescore_matches_reference():
    rng = _rng(10)
    centers = rng.normal(size=(20, 64))
    docs = centers[rng.integers(0, 20, 300)] + 0.6 * rng.normal(size=(300, 64))
    queries = centers[rng.integers(0, 20, 8)] + 0.6 * rng.normal(size=(8, 64))
    bits = ex.sign_bits(docs)
    exact = np.argsort(-(queries @ docs.T), axis=1, kind="stable")[:, :10]
    full = ex.binary_search_rescore(queries, bits, docs, k=10, rescore_multiplier=30)
    assert full.shape == (8, 10) and full.dtype == np.int64
    assert np.array_equal(full, exact), "when the shortlist is the whole corpus, rescoring must be exact"
    # stage-1 shortlist of r = 20 by Hamming distance (ties: lower index), then dot-product order
    ham = (np.unpackbits(np.packbits(queries > 0, axis=1), axis=1)[:, None, :]
           != np.unpackbits(bits, axis=1)[None, :, :]).sum(-1)
    for i in range(8):
        short = sorted(range(300), key=lambda d: (ham[i, d], d))[:20]
        ref = sorted(short, key=lambda d: (-(queries[i] @ docs[d]), d))[:10]
        got = ex.binary_search_rescore(queries[i:i + 1], bits, docs, k=10, rescore_multiplier=2)[0]
        assert got.tolist() == ref, "shortlist k * multiplier by Hamming distance, then rerank by float dot product"


# ---------------------------------------------------------------------------
# Exercise 9: colbert_maxsim
# ---------------------------------------------------------------------------
def _maxsim_loop(Q, qm, D, dm):
    out = torch.zeros(Q.shape[0], D.shape[0], dtype=Q.dtype)
    for a in range(Q.shape[0]):
        for b in range(D.shape[0]):
            s = 0.0
            for i in range(Q.shape[1]):
                if qm[a, i]:
                    s += max(float(Q[a, i] @ D[b, j]) for j in range(D.shape[1]) if dm[b, j])
            out[a, b] = s
    return out


def _colbert_inputs(seed=0, n_q=3, n_d=4, Lq=5, Ld=7, dim=8):
    g = torch.Generator().manual_seed(seed)
    Q = F.normalize(torch.randn(n_q, Lq, dim, generator=g, dtype=torch.float64), dim=-1)
    D = F.normalize(torch.randn(n_d, Ld, dim, generator=g, dtype=torch.float64), dim=-1)
    qm = torch.ones(n_q, Lq, dtype=torch.bool)
    qm[0, 3:] = False
    dm = torch.rand(n_d, Ld, generator=g) < 0.7
    dm[:, 0] = True
    return Q, qm, D, dm


def test_colbert_maxsim_matches_loop_reference():
    Q, qm, D, dm = _colbert_inputs()
    got = ex.colbert_maxsim(Q, qm, D, dm)
    assert got.shape == (3, 4)
    assert torch.allclose(got, _maxsim_loop(Q, qm, D, dm), atol=1e-12), (
        "sum over real query tokens of the max over real document tokens (eq. 3)"
    )


def test_colbert_maxsim_padding_never_matters():
    Q, qm, D, dm = _colbert_inputs(1)
    base = ex.colbert_maxsim(Q, qm, D, dm)
    D_pad = D.clone()
    D_pad[~dm] = 100.0                                         # garbage in padded document slots
    Q_pad = Q.clone()
    Q_pad[~qm] = 100.0
    assert torch.allclose(ex.colbert_maxsim(Q_pad, qm, D_pad, dm), base), (
        "padded document tokens must never win the max (mask with -inf), padded query tokens add 0"
    )


def test_colbert_maxsim_reduces_to_dot_product_and_routes_gradient_to_argmax():
    g = torch.Generator().manual_seed(2)
    a, b = torch.randn(2, 1, 6, generator=g, dtype=torch.float64), torch.randn(3, 1, 6, generator=g, dtype=torch.float64)
    one = torch.ones
    assert torch.allclose(ex.colbert_maxsim(a, one(2, 1, dtype=torch.bool), b, one(3, 1, dtype=torch.bool)),
                          a[:, 0] @ b[:, 0].T), "one token each: MaxSim is the dot product"
    Q, qm, D, dm = _colbert_inputs(3, n_q=1, n_d=1, Lq=4, Ld=6)
    D.requires_grad_(True)
    ex.colbert_maxsim(Q, qm, D, dm).sum().backward()
    sims = torch.einsum("id,jd->ij", Q[0], D[0].detach()).masked_fill(~dm[0][None, :], -float("inf"))
    winners = set(sims.argmax(dim=1)[qm[0]].tolist())
    has_grad = set(torch.nonzero(D.grad[0].abs().sum(-1) > 0).flatten().tolist())
    assert has_grad == winners, "only the document tokens that win a max receive gradient"


# ---------------------------------------------------------------------------
# Exercise 10: rag_nll
# ---------------------------------------------------------------------------
def _rag_naive(doc_logits, lp, mask, mode):
    prior = torch.softmax(doc_logits, -1)
    p_tok = torch.exp(lp) * mask[:, None, :] + (~mask[:, None, :]).double()  # padding contributes factor 1
    if mode == "sequence":
        return -torch.log((prior * p_tok.prod(-1)).sum(-1))
    per = (prior[:, :, None] * torch.exp(lp)).sum(1)
    per = torch.where(mask, per, torch.ones_like(per))
    return -torch.log(per).sum(-1)


def _rag_inputs(seed=0, B=3, K=4, T=6):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(B, K, generator=g, dtype=torch.float64) * 2
    lp = torch.log_softmax(torch.randn(B, K, T, 9, generator=g, dtype=torch.float64), -1)[..., 0]
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[1, 4:] = False
    mask[2, 2:] = False
    return logits, lp, mask


@pytest.mark.parametrize("mode", ["sequence", "token"])
def test_rag_nll_matches_naive_probability_space(mode):
    logits, lp, mask = _rag_inputs()
    got = ex.rag_nll(logits, lp, mask, mode)
    assert got.shape == (3,)
    assert torch.allclose(got, _rag_naive(logits, lp, mask, mode), atol=1e-10), (
        f"RAG-{mode}: check where the sum over documents sits relative to the product over tokens"
    )


def test_rag_nll_hand_examples_neither_mode_dominates():
    logits = torch.zeros(2, 2, dtype=torch.float64)                       # uniform prior over 2 documents
    lp = torch.log(torch.tensor([[[0.9, 0.1], [0.1, 0.9]],                 # each document knows one token
                                 [[0.9, 0.9], [0.1, 0.1]]], dtype=torch.float64))  # one document knows both
    mask = torch.ones(2, 2, dtype=torch.bool)
    seq, tok = ex.rag_nll(logits, lp, mask, "sequence"), ex.rag_nll(logits, lp, mask, "token")
    assert torch.allclose(seq, torch.tensor([-math.log(0.09), -math.log(0.41)], dtype=torch.float64))
    assert torch.allclose(tok, torch.tensor([-math.log(0.25), -math.log(0.25)], dtype=torch.float64))


def test_rag_nll_long_sequences_do_not_underflow():
    T = 500
    lp = torch.full((1, 2, T), -3.0, dtype=torch.float64)
    lp[0, 1] = -3.01
    logits = torch.log(torch.tensor([[0.3, 0.7]], dtype=torch.float64))
    mask = torch.ones(1, T, dtype=torch.bool)
    seq = ex.rag_nll(logits, lp, mask, "sequence")
    expected = 1500.0 - math.log(0.3 + 0.7 * math.exp(-5.0))
    assert torch.isfinite(seq).all() and seq.item() == pytest.approx(expected, rel=1e-12), (
        "exp(-1500) underflows: marginalize with logsumexp in log space"
    )
    tok = ex.rag_nll(logits, lp, mask, "token")
    expected_tok = -T * math.log(0.3 * math.exp(-3.0) + 0.7 * math.exp(-3.01))
    assert tok.item() == pytest.approx(expected_tok, rel=1e-12)


def test_rag_nll_mask_k1_and_prior_normalization():
    logits, lp, mask = _rag_inputs(1)
    lp2 = lp.clone()
    lp2[~mask[:, None, :].expand_as(lp)] = -50.0                           # change only padded positions
    for mode in ("sequence", "token"):
        assert torch.allclose(ex.rag_nll(logits, lp, mask, mode), ex.rag_nll(logits, lp2, mask, mode)), (
            "padded positions must not count"
        )
        assert torch.allclose(ex.rag_nll(logits + 7.0, lp, mask, mode), ex.rag_nll(logits, lp, mask, mode)), (
            "p(z|x) = softmax(doc_logits): adding a constant to every logit changes nothing"
        )
        one = ex.rag_nll(logits[:, :1], lp[:, :1], mask, mode)
        assert torch.allclose(one, -(lp[:, 0] * mask).sum(-1)), "with K = 1 RAG is ordinary seq2seq NLL"


def test_rag_sequence_retriever_gradient_is_prior_minus_posterior():
    logits, lp, mask = _rag_inputs(2)
    logits = logits.clone().requires_grad_(True)
    ex.rag_nll(logits, lp, mask, "sequence").sum().backward()
    prior = torch.softmax(logits.detach(), -1)
    joint = torch.log(prior) + (lp * mask[:, None, :]).sum(-1)
    posterior = torch.softmax(joint, -1)                                  # p(z | x, y)
    assert torch.allclose(logits.grad, prior - posterior, atol=1e-10), (
        "dNLL/ds_z = p(z|x) - p(z|x,y): the retriever is pushed toward documents that explain y"
    )


# ---------------------------------------------------------------------------
# Vectorization constraints (Exercises 4, 5, 8 and 9 say "no Python loops")
# ---------------------------------------------------------------------------
def _python_lines(fn, *args, **kwargs) -> int:
    """How many Python lines fn executes in its own source file (a loop over N items runs O(N))."""
    target, count = fn.__code__.co_filename, 0

    def local(frame, event, arg):
        nonlocal count
        if event == "line":
            count += 1
        return local

    def tracer(frame, event, arg):
        return local if frame.f_code.co_filename == target else None

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        fn(*args, **kwargs)
    finally:
        sys.settrace(old)
    return count


def test_vectorized_exercises_run_the_same_python_lines_at_any_size():
    rng = _rng(11)
    small, large = sp.random(8, 10, density=0.5, random_state=0) * 3, sp.random(300, 400, density=0.05, random_state=1) * 3
    sizes = {"bm25_weights": (_python_lines(ex.bm25_weights, small), _python_lines(ex.bm25_weights, large))}

    def maxp(n_docs):
        chunk_doc = np.concatenate([np.arange(n_docs), rng.integers(0, n_docs, 2 * n_docs)])
        return _python_lines(ex.dense_retrieve_maxp, rng.normal(size=(3, 8)), rng.normal(size=(len(chunk_doc), 8)), chunk_doc, 5)

    sizes["dense_retrieve_maxp"] = (maxp(6), maxp(300))
    ham = lambda n: _python_lines(ex.hamming_distances, rng.integers(0, 256, (n, 4), dtype=np.uint8),
                                  rng.integers(0, 256, (n, 4), dtype=np.uint8))
    sizes["hamming_distances"] = (ham(3), ham(200))

    def maxsim(n, L):
        Q, qm, D, dm = _colbert_inputs(4, n_q=n, n_d=n, Lq=L, Ld=L)
        return _python_lines(ex.colbert_maxsim, Q, qm, D, dm)

    sizes["colbert_maxsim"] = (maxsim(2, 3), maxsim(12, 20))
    for name, (n_small, n_large) in sizes.items():
        assert n_large <= n_small + 3, (
            f"{name} ran {n_small} Python lines on a small input and {n_large} on a large one: "
            "its docstring says no Python loops over documents, chunks, terms or tokens"
        )


# ---------------------------------------------------------------------------
# Debug drill D1: debug_mean_pool
# ---------------------------------------------------------------------------
def test_debug_mean_pool_embeddings_do_not_depend_on_the_batch():
    model = dbg_pool.TinyEncoder().eval()
    queries, _ = dbg_pool.make_pairs(n=16)
    batched = dbg_pool.embed(model, queries)
    alone = torch.cat([dbg_pool.embed(model, [q]) for q in queries])
    assert torch.allclose(batched, alone, atol=1e-5), "a sentence's embedding must not change with its padding"


def test_debug_mean_pool_is_a_masked_mean():
    model = dbg_pool.TinyEncoder().eval()
    seqs = [[5, 6, 7], [8, 9, 10, 11, 12, 13, 14]]
    ids, mask = dbg_pool.pad_batch(seqs)
    with torch.no_grad():
        h = model(ids, mask)
    ref = F.normalize(torch.stack([h[i, : len(s)].mean(0) for i, s in enumerate(seqs)]), dim=-1)
    assert torch.allclose(dbg_pool.embed(model, seqs), ref, atol=1e-6), "average over real tokens only"


def test_debug_mean_pool_batched_recall_matches_unbatched():
    model = dbg_pool.TinyEncoder().eval()
    queries, docs = dbg_pool.make_pairs()
    r_alone = dbg_pool.recall_at_1(model, queries, docs, batched=False)
    r_batch = dbg_pool.recall_at_1(model, queries, docs, batched=True)
    assert r_batch == pytest.approx(r_alone) and r_batch > 0.9, f"recall@1 {r_batch:.3f} batched vs {r_alone:.3f} alone"


# ---------------------------------------------------------------------------
# Debug drill D2: debug_hybrid_fusion
# ---------------------------------------------------------------------------
def test_debug_fusion_alpha_one_reproduces_dense_ranking():
    bm25, dense, _ = dbg_fuse.make_scores()
    fused = dbg_fuse.fuse(bm25[:50], dense[:50], alpha=1.0)
    assert np.array_equal(np.argsort(-fused, 1)[:, :10], np.argsort(-dense[:50], 1)[:, :10]), (
        "alpha = 1 must give exactly the dense ranking: normalize within each query"
    )


def test_debug_fusion_query_ranking_does_not_depend_on_its_batch():
    bm25, dense, _ = dbg_fuse.make_scores()
    batch = dbg_fuse.fuse(bm25[:20], dense[:20], alpha=0.5)
    for i in (0, 7, 19):
        alone = dbg_fuse.fuse(bm25[i:i + 1], dense[i:i + 1], alpha=0.5)
        assert np.ptp(alone) > 0, "a batch of one query must not collapse to constant scores"
        assert np.allclose(alone[0], batch[i]), "a query's fused scores must not depend on the other queries"


def test_debug_fusion_hybrid_beats_both_retrievers():
    bm25, dense, gold = dbg_fuse.make_scores()
    hybrid = dbg_fuse.evaluate(bm25, dense, gold, alpha=0.7)
    assert hybrid > max(dbg_fuse.recall_at_k(dense, gold), dbg_fuse.recall_at_k(bm25, gold)) + 0.1, (
        f"hybrid recall@5 {hybrid:.3f} should clearly beat dense alone on this data"
    )
