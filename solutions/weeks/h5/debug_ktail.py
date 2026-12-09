"""Debug drill D1, FIXED: a tiled GEMM that is right on the benchmark shapes only.

The bug: the guarded loads copied only the valid part of the K tail and left the
rest of each shared-memory slab stale. Rows M >= mh and columns N >= nh are
harmless (they only feed accumulators that the guarded store throws away), but
the K tail is summed into every valid output, so stale A[:, kw:] times stale
B[kw:, :] was added to C whenever K % BK != 0 (and on the only slab when K < BK).
The fix zero-fills everything outside the matrix, which is what TMA does for
out-of-bounds boxes and what `other=0.0` does in a masked Triton load.

Symptom it caused: K = 256 exact, K = 1000 and K = 24 off by errors as large as C.
"""
import numpy as np


def tiled_matmul(A: np.ndarray, B: np.ndarray, BM: int = 64, BN: int = 64, BK: int = 32,
                 seed: int = 0) -> np.ndarray:
    M, K = A.shape
    K2, N = B.shape
    assert K == K2, "inner dimensions must match"
    rng = np.random.default_rng(seed)
    C = np.zeros((M, N), dtype=np.float32)
    for m0 in range(0, M, BM):
        for n0 in range(0, N, BN):
            # Shared memory is never cleared between kernels: it starts out stale.
            As = rng.standard_normal((BM, BK)).astype(np.float32)
            Bs = rng.standard_normal((BK, BN)).astype(np.float32)
            acc = np.zeros((BM, BN), dtype=np.float32)
            mh, nh = min(BM, M - m0), min(BN, N - n0)
            for k0 in range(0, K, BK):
                kw = min(BK, K - k0)
                # FIX: zero-fill out-of-bounds elements of both slabs on every load,
                # so the K tail contributes exactly 0 to the accumulator.
                As[:] = 0.0
                Bs[:] = 0.0
                As[:mh, :kw] = A[m0:m0 + mh, k0:k0 + kw]
                Bs[:kw, :nh] = B[k0:k0 + kw, n0:n0 + nh]
                acc += As @ Bs
            C[m0:m0 + mh, n0:n0 + nh] = acc[:mh, :nh]   # guarded store
    return C
