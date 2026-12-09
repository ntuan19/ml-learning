"""Debug drill D1: a tiled GEMM that is right on the benchmark shapes only.

`tiled_matmul` emulates, in NumPy, how one thread block of a tiled kernel computes
its tile of C = A @ B. It copies a BK-wide slab of A and of B into reusable
"shared memory" buffers, multiplies the slabs into a register accumulator, and
moves on to the next slab. The buffers start out holding whatever the previous
kernel left there, as real shared memory does (modelled with random values).

Symptom: the unit test at M = N = K = 256 matches NumPy to float32 precision, and
so do M = 1000 and N = 1000. A model layer with K = 1000 is off by errors as large
as the entries of C, and K = 24 (less than one slab) is wrong too.

Find the bug and fix it in place. Keep the slab structure (no single big matmul).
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
                # Guarded loads: copy only the elements that exist.
                As[:mh, :kw] = A[m0:m0 + mh, k0:k0 + kw]
                Bs[:kw, :nh] = B[k0:k0 + kw, n0:n0 + nh]
                acc += As @ Bs
            C[m0:m0 + mh, n0:n0 + nh] = acc[:mh, :nh]   # guarded store
    return C
