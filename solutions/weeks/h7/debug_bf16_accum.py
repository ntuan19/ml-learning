"""Debug drill D2 (fixed version): a blocked matmul in the style of the NKI
"fully optimized" tutorial kernel, modelled in PyTorch on the CPU.

Symptom reported by a teammate: "The blocked kernel matches torch.matmul to
0.4% (one bf16 rounding) at K = 1024. At K = 8192 its worst element is off by
more than 1%, and the error keeps growing with K. With fp32 inputs and
outputs it is perfect. The per-block math is right: each block matches
torch to 1e-6."

The bug was the dtype of the SBUF accumulator that sums the K blocks. It used
the output dtype (bf16), so the running sum was rounded to 8 significant bits
after every K block. The tutorial keeps that accumulator in fp32
(`result_tmps` are `nl.float32`) and casts once, when it copies the result out.
"""
from __future__ import annotations

import torch

TILE_M, TILE_K, TILE_N = 128, 128, 512


def blocked_matmul(lhsT: torch.Tensor, rhs: torch.Tensor, block_k: int = 1024) -> torch.Tensor:
    """Return lhsT.T @ rhs in lhsT's dtype, blocking the K dimension by block_k."""
    K, M = lhsT.shape
    _, N = rhs.shape
    assert K % block_k == 0 and block_k % TILE_K == 0
    assert M % TILE_M == 0 and N % TILE_N == 0
    out_dtype = lhsT.dtype
    # One SBUF accumulator per output tile, summed over the K blocks.
    acc = torch.zeros(M, N, dtype=torch.float32)        # FIX: accumulate in fp32, not out_dtype
    for kb in range(K // block_k):
        k0 = kb * block_k
        for m in range(0, M, TILE_M):
            for n in range(0, N, TILE_N):
                # PSUM tile: fp32 accumulation over the 128-row K tiles of this block.
                psum = torch.zeros(TILE_M, TILE_N, dtype=torch.float32)
                for k in range(k0, k0 + block_k, TILE_K):
                    stationary = lhsT[k:k + TILE_K, m:m + TILE_M].float()
                    moving = rhs[k:k + TILE_K, n:n + TILE_N].float()
                    psum += stationary.T @ moving       # nc_matmul: dst = stationary.T @ moving
                # tensor_tensor add of the PSUM tile into the SBUF accumulator.
                acc[m:m + TILE_M, n:n + TILE_N] = acc[m:m + TILE_M, n:n + TILE_N] + psum
    return acc.to(out_dtype)                            # cast once, at the copy-out


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    for K in (1024, 8192):
        a = torch.rand(K, 128, generator=g).to(torch.bfloat16)
        b = torch.rand(K, 512, generator=g).to(torch.bfloat16)
        ref = a.double().T @ b.double()
        out = blocked_matmul(a, b).double()
        print(f"K={K}: max relative error {((out - ref).abs() / ref.abs()).max().item():.4%}")
