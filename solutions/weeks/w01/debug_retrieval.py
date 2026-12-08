"""Debug drill D1 (fixed): nearest-neighbour retrieval between paired embeddings.

The bug: `q2 + k2` added two (n,) vectors elementwise instead of building an
(n, m) table. Because the batches were equal-sized (n == m), broadcasting the
result against the (n, n) matmul silently gave D[i, j] = q2[j] + k2[j] - 2 q_i.k_j,
which biases every query toward keys whose *paired query* has a small norm.
With n != m the same line would have raised, which is why the bug hid in paired
batches. The diagonal of pairwise_sq_dists(X, X) was still zero, so a self-check
passed. Fix: make q2 a column, q2[:, None], so the sum broadcasts to (n, m).
"""
import numpy as np


def pairwise_sq_dists(Q: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances D[i, j] = ||Q[i] - K[j]||^2.

    Q: (n, d), K: (m, d) -> D: (n, m). Uses ||q||^2 + ||k||^2 - 2 q.k, so the
    work is one (n, d) @ (d, m) matmul instead of an (n, m, d) temporary.
    """
    q2 = (Q**2).sum(axis=1)[:, None]  # FIX: (n, 1) column, so q2 + k2 is an (n, m) table
    k2 = (K**2).sum(axis=1)[None, :]  # (1, m) row (the [None, :] is optional, but explicit)
    D = q2 + k2 - 2.0 * Q @ K.T
    return np.maximum(D, 0.0)  # clamp tiny negatives caused by rounding


def retrieve(Q: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Index of the nearest key for every query, shape (n,)."""
    return pairwise_sq_dists(Q, K).argmin(axis=1)


def recall_at_1(Q: np.ndarray, K: np.ndarray) -> float:
    """Fraction of queries whose nearest key is their own pair (Q[i] <-> K[i])."""
    return float(np.mean(retrieve(Q, K) == np.arange(len(Q))))


def make_pairs(n: int = 256, d: int = 32, noise: float = 0.3, seed: int = 0):
    """Paired embeddings whose norms vary by item, as real embeddings do."""
    rng = np.random.default_rng(seed)
    scale = rng.uniform(0.5, 3.0, size=(n, 1))
    K = rng.normal(size=(n, d)) * scale
    Q = K + noise * rng.normal(size=(n, d))
    return Q, K


if __name__ == "__main__":
    Q, K = make_pairs()
    print(f"recall@1 = {recall_at_1(Q, K):.3f}   (a brute-force loop gets 1.000)")
