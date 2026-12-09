"""Debug drill D1 (fixed version): a weight-stationary systolic array simulator.

Symptom reported by a teammate: "The simulator matches X @ W when W has one
or two columns, and output columns 0 and 1 are always right. From column 2
on, every output is wrong. The cycle count is right, and the per-PE update
looks exactly like the diagram in the notes."

The bug was in the register shift: updating the activation registers in place
from left to right let a new value race across the whole row in one cycle
(the software version of a blocking assignment in Verilog). Shifting from
right to left, so every PE reads its neighbour's value from the previous
cycle, fixes it.
"""
from __future__ import annotations

import numpy as np


def systolic_matmul(X: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, int]:
    """Return (X @ W, cycles) computed on a K x N weight-stationary array."""
    M, K = X.shape
    _, N = W.shape
    act = [[0.0] * N for _ in range(K)]      # activation held by PE (k, n)
    psum = [[0.0] * N for _ in range(K)]     # partial sum leaving PE (k, n) downward
    Y = np.zeros((M, N))
    cycles = M + K + N - 2
    for t in range(cycles):
        # 1) Activations move one PE to the right.
        for k in range(K):
            for n in range(N - 1, 0, -1):    # FIX: right to left, so act[k][n - 1] is still last cycle's value
                act[k][n] = act[k][n - 1]
            m = t - k                        # row k of the input is skewed by k cycles
            act[k][0] = float(X[m, k]) if 0 <= m < M else 0.0
        # 2) Partial sums move one PE down; bottom-up so each PE reads last cycle's sum.
        for k in range(K - 1, -1, -1):
            above = psum[k - 1] if k > 0 else [0.0] * N
            for n in range(N):
                psum[k][n] = above[n] + act[k][n] * float(W[k, n])
        # 3) Column n's bottom PE emits output row m = t - (K - 1) - n.
        for n in range(N):
            m = t - (K - 1) - n
            if 0 <= m < M:
                Y[m, n] = psum[K - 1][n]
    return Y, cycles


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X, W = rng.standard_normal((6, 4)), rng.standard_normal((4, 5))
    Y, cycles = systolic_matmul(X, W)
    print("cycles:", cycles, "max |error| per column:", np.abs(Y - X @ W).max(axis=0).round(3))
