"""Debug drill D2 (fixed): hybrid search by score interpolation.

The bug: zscore() took the mean and standard deviation over axis=0, that is over the
*queries in the batch* for each document, instead of over axis=1, the documents of
each query. Each column was then shifted and rescaled by statistics of other queries,
so a query's ranking depended on its batch mates, a document's "centrality" (its
typical score, which carries real signal) was subtracted away, and alpha = 1.0 no
longer reproduced the dense ranking. With one query in the batch the std is 0 and
every score became exactly 0. Fix: per-query statistics, mean and std over axis=1 with
keepdims=True. A cheap guard against this class of bug: assert that a query's fused
ranking is the same whether it is scored alone or in a batch.
"""
import numpy as np

EPS = 1e-9


def zscore(scores: np.ndarray) -> np.ndarray:
    """Standardize the scores of each query over its candidate documents."""
    mu = scores.mean(axis=1, keepdims=True)  # FIX: statistics over each query's documents (axis 1)
    sd = scores.std(axis=1, keepdims=True)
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
