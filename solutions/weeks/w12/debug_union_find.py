"""Debug drill D1: transitive clustering of near-duplicate pairs.

Setting: MinHash + LSH produced candidate pairs (i, j) of near-duplicate documents.
As in FineWeb, duplicates are clustered transitively (A~B and B~C put A, B and C in
one cluster) and exactly one document per cluster is kept: the lowest index.

Symptom: on the demo corpus the pass keeps 8 of 12 pages, but the pages come from
4 templates, so 4 should survive. A second dedup pass over its own output removes 4
more, and a correct dedup is idempotent. Nothing crashes. Find the one silent bug and
fix it. Run `python weeks/w12/debug_union_find.py` to see it.
"""
import numpy as np


class UnionFind:
    """Disjoint sets over 0..n-1; the smallest index of a set is its root."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        """Merge the sets of a and b, keeping the smaller index as the root."""
        ra, rb = self.find(a), self.find(b)  # FIX: link the two roots, not the node b
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)  # re-pointing b alone split b's old set


def dedup_keep_mask(n: int, pairs) -> np.ndarray:
    """(n,) bool: keep one document (the lowest index) per duplicate cluster."""
    uf = UnionFind(n)
    for a, b in pairs:
        uf.union(a, b)
    return np.array([uf.find(i) == i for i in range(n)], dtype=bool)


def demo():
    """12 pages from 4 templates: clusters {0,3,5,8}, {1,6,10,11}, {2,7,9} and {4}.

    LSH found only some of the edges inside each cluster, which is normal: clustering
    has to connect the rest transitively.
    """
    clusters = [[0, 3, 5, 8], [1, 6, 10, 11], [2, 7, 9], [4]]
    pairs = [(3, 5), (0, 5), (5, 8), (6, 11), (1, 11), (10, 11), (7, 9), (2, 9)]
    return 12, pairs, clusters


if __name__ == "__main__":
    n, pairs, clusters = demo()
    keep = dedup_keep_mask(n, pairs)
    kept = np.nonzero(keep)[0].tolist()
    print(f"kept {len(kept)} of {n} (expected {len(clusters)}): {kept}")
    # A second MinHash pass over the kept pages finds every pair still in one cluster.
    label = {d: c for c, members in enumerate(clusters) for d in members}
    again = [(i, j) for i in range(len(kept)) for j in range(i + 1, len(kept)) if label[kept[i]] == label[kept[j]]]
    removed = len(kept) - int(dedup_keep_mask(len(kept), again).sum())
    print(f"a second pass removes {removed} more (expected 0)")
