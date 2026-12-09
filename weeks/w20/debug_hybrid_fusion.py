"""Debug drill D2: hybrid search by score interpolation.

Setting: for a batch of queries you have BM25 scores and dense cosine scores for every
document, both (n_queries, n_docs). The two scales are incomparable (BM25 is
unbounded, cosine sits in [-1, 1]), so `fuse` z-scores each retriever's scores and
takes the convex combination alpha * dense + (1 - alpha) * bm25 (convex combination
fusion, Bruch et al. 2023). The evaluation batches 50 queries at a time.

Symptom: hybrid recall@5 comes out *below* both retrievers at every alpha (about
0.18 to 0.36, against 0.40 for BM25 and 0.615 for dense), even at alpha = 1.0, where
the fused ranking should be exactly the dense ranking. A query's top 5 also changes
when you evaluate it in a different batch, and a batch of one query scores every
document exactly 0. Nothing crashes, and there are no warnings.
Find the one silent bug and fix it.
Run `python weeks/w20/debug_hybrid_fusion.py` to see it.
"""
import numpy as np

EPS = 1e-9


def zscore(scores: np.ndarray) -> np.ndarray:
    """Standardize the scores of each query over its candidate documents."""
    mu = scores.mean(axis=0, keepdims=True)
    sd = scores.std(axis=0, keepdims=True)
    return (scores - mu) / (sd + EPS)


def fuse(bm25: np.ndarray, dense: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Convex combination of standardized scores, (n_queries, n_docs)."""
    return alpha * zscore(dense) + (1.0 - alpha) * zscore(bm25)


def recall_at_k(scores: np.ndarray, gold: np.ndarray, k: int = 5) -> float:
    """Fraction of queries whose single relevant document gold[i] is in their top k."""
    topk = np.argsort(-scores, axis=1)[:, :k]
    return float(np.mean([g in row for g, row in zip(gold, topk)]))


def make_scores(n_queries: int = 200, n_docs: int = 500, seed: int = 0):
    """Synthetic scores in which dense retrieval beats BM25 and the two make different errors.

    Dense scores carry a per-document offset (some documents are "central" in the
    embedding space and are relevant more often, as in real corpora). BM25 scores have
    a per-query scale (queries with more terms score higher) and a heavy tail.
    """
    rng = np.random.default_rng(seed)
    prior = 0.06 * rng.standard_normal(n_docs)
    p = np.exp(40.0 * prior)
    gold = rng.choice(n_docs, size=n_queries, p=p / p.sum())
    rows = np.arange(n_queries)
    dense = 0.35 + prior[None, :] + 0.05 * rng.standard_normal((n_queries, n_docs))
    dense[rows, gold] += 0.15 * rng.random(n_queries)
    bm25 = rng.gamma(2.0, 1.0, (n_queries, n_docs)) * rng.uniform(1, 8, (n_queries, 1))
    bm25[rows, gold] += 4.0 * rng.random(n_queries) * bm25.mean(axis=1)
    return bm25, dense, gold


def evaluate(bm25, dense, gold, alpha: float, batch: int = 50) -> float:
    fused = np.concatenate([fuse(bm25[i:i + batch], dense[i:i + batch], alpha)
                            for i in range(0, len(gold), batch)])
    return recall_at_k(fused, gold)


if __name__ == "__main__":
    bm25, dense, gold = make_scores()
    print(f"BM25 alone   recall@5 = {recall_at_k(bm25, gold):.3f}")
    print(f"dense alone  recall@5 = {recall_at_k(dense, gold):.3f}")
    for a in (0.0, 0.3, 0.5, 0.7, 1.0):
        print(f"hybrid a={a:.1f} recall@5 = {evaluate(bm25, dense, gold, a):.3f}")
