"""Week H5 exercises: fast matmul and Tensor Cores.

Implement each function, then grade yourself:

    pytest weeks/h5 -q                  # all tests (exercises + debug drills)
    pytest weeks/h5 -k swizzle          # one exercise
    python check.py weeks/h5            # the gate

Every exercise models one piece of a fast GPU matmul exactly enough to check on a
CPU: the traffic of a tiling, coalescing, shared-memory banks and swizzles, CuTe
layouts, tensor-core fragments, bf16 rounding, the pipeline, MX block scaling and
Stream-K. Rules: NumPy, plus PyTorch where a docstring says so. The exercises get
harder as the numbers go up. Lecture notes: weeks/h5/notes.md. Paper guide:
papers/thunderkittens.md.
"""
from __future__ import annotations

import math  # noqa: F401

import numpy as np  # noqa: F401
import torch  # noqa: F401


# ---------------------------------------------------------------------------
# Exercise 1: what a block tiling costs
# ---------------------------------------------------------------------------
def blocktile_traffic(M: int, N: int, K: int, BM: int, BN: int, BK: int,
                      TM: int = 1, TN: int = 1, bytes_per_elem: int = 4) -> dict:
    """Count the work and traffic of a block-tiled, thread-tiled GEMM (C = A @ B).

    One thread block computes a BM x BN tile of C, staging a BM x BK slab of A and
    a BK x BN slab of B in shared memory per k-step. Each thread computes a TM x TN
    sub-tile in registers. This is the model behind Boehm's kernels 3-6 (notes §2).

    Args:
        M, N, K: problem size (A is M x K, B is K x N), positive ints.
        BM, BN, BK: block tile. TM, TN: thread tile. bytes_per_elem: 4 for fp32, 2 for bf16.
    Returns:
        dict with
          "threads":          threads per block,
          "smem_bytes":       bytes of shared memory for one A slab plus one B slab,
          "accumulators":     accumulator registers per thread (TM * TN),
          "gmem_per_result":  global-memory element loads per output element (float),
          "smem_per_result":  shared-memory element loads per output element (float),
          "gmem_read_bytes":  total bytes read from global memory for the whole GEMM
                              (no cache: every block reads its own slabs),
          "intensity":        FLOPs per byte of gmem_read_bytes, counting 2*M*N*K FLOPs.
    Raises:
        ValueError for a non-positive argument, or a tile that does not divide
        (M % BM, N % BN, K % BK, BM % TM, BN % TN must all be 0).
    Check: Boehm's kernel 4 (BM=BN=64, BK=8, TM=8, TN=1) does K/32 global and 9K/8
    shared loads per result.
    """
    raise NotImplementedError("Exercise 1: blocktile_traffic")


# ---------------------------------------------------------------------------
# Exercise 2: coalescing, counted in 32-byte sectors
# ---------------------------------------------------------------------------
def warp_sectors(byte_addrs, access_bytes: int = 4, active=None) -> dict:
    """Count the 32-byte sectors and 128-byte lines one warp-wide global load touches.

    Lane i reads `access_bytes` bytes starting at byte_addrs[i]. The memory system
    moves whole 32-byte sectors, so a request costs one sector per distinct
    32-byte-aligned chunk that any active lane touches.

    Args:
        byte_addrs: (32,) integer byte addresses, one per lane.
        access_bytes: 1, 2, 4, 8 or 16 (16 = float4 / 128-bit loads).
        active: optional (32,) bool mask; inactive lanes issue nothing.
    Returns:
        {"sectors": int, "lines": int, "efficiency": float}, where efficiency is the
        number of distinct bytes requested divided by 32 * sectors (1.0 = perfect).
        With no active lane, return {"sectors": 0, "lines": 0, "efficiency": 0.0}.
    Raises:
        ValueError if byte_addrs does not have shape (32,), access_bytes is not
        allowed, or an active address is negative or not a multiple of access_bytes.
    """
    raise NotImplementedError("Exercise 2: warp_sectors")


# ---------------------------------------------------------------------------
# Exercise 3: the shared-memory swizzle of TK Appendix C (= CuTe Swizzle<B,4,3>)
# ---------------------------------------------------------------------------
def swizzle(byte_offset, mode: int):
    """Apply the 32-, 64- or 128-byte shared-memory swizzle to byte offsets.

    ThunderKittens Appendix C (and TMA's swizzle modes, and CuTe's Swizzle<B,4,3>
    on byte offsets) map a byte offset `addr` within a tile to

        addr ^ (((addr % (mode * 8)) >> 7) << 4)                     (TK App. C)

    i.e. the 128-byte row index, taken modulo the pattern period, is XORed into the
    16-byte chunk index. mode == 0 means no swizzle.

    Args:
        byte_offset: int or integer np.ndarray of non-negative byte offsets.
        mode: 0, 32, 64 or 128.
    Returns:
        np.ndarray (int64) of the same shape with the swizzled offsets.
    Raises:
        ValueError for a negative offset or an unknown mode.
    Paper: papers/thunderkittens.md (App. C).
    """
    raise NotImplementedError("Exercise 3: swizzle")


# ---------------------------------------------------------------------------
# Exercise 4: shared-memory wavefronts (bank conflicts) for 4-, 8- and 16-byte accesses
# ---------------------------------------------------------------------------
def smem_wavefronts(byte_addrs, access_bytes: int = 4, active=None) -> int:
    """Count the shared-memory wavefronts one warp-wide access needs.

    Model (notes §3): shared memory has 32 banks of 4-byte words; word w lives in
    bank w % 32. A warp's request is split into phases: 32 lanes per phase for
    4-byte accesses, 16 lanes (0-15, 16-31) for 8-byte, 8 lanes (0-7, 8-15, ...)
    for 16-byte, which is how ldmatrix reads one 8 x 16-byte matrix per phase.
    Within a phase, lanes that touch the same word share it (broadcast); a bank
    serves one distinct word per wavefront. So a phase costs the largest number of
    distinct words that fall in one bank, and the request costs the sum over phases.

    Args:
        byte_addrs: (32,) byte addresses. access_bytes: 4, 8 or 16.
        active: optional (32,) bool mask; inactive lanes issue nothing.
    Returns:
        int, the number of wavefronts (a conflict-free 4-byte access costs 1).
    Raises:
        ValueError for a bad shape, a bad access size, or a misaligned active address.
    """
    raise NotImplementedError("Exercise 4: smem_wavefronts")


# ---------------------------------------------------------------------------
# Exercise 5: CuTe layouts (shape:stride, colexicographic) and coalesce
# ---------------------------------------------------------------------------
def cute_offsets(shape, stride) -> np.ndarray:
    """Evaluate a CuTe layout at every 1-D coordinate.

    A layout is a (possibly nested) shape with a congruent stride, for example
    shape (3, (2, 3)) with stride (3, (12, 1)). A 1-D index i is turned into a
    coordinate colexicographically (the first mode varies fastest, like column
    major), and the offset is the inner product of the coordinate with the stride.

    Args:
        shape, stride: ints or nested tuples of ints with the same nesting.
    Returns:
        np.ndarray (int64) of length prod(shape): offsets[i] = layout(i).
    Raises:
        ValueError if shape and stride are not congruent.
    Check: CuTe's docs give layout (3,(2,3)):(3,(12,1)) evaluated at 16 = 17.
    """
    raise NotImplementedError("Exercise 5: cute_offsets")


def coalesce(shape, stride) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Simplify a layout to the fewest flat modes that give the same function of i.

    Flatten, then combine neighbours left to right: drop size-1 modes; merge
    s0:d0 ++ s1:d1 into (s0*s1):d0 when d1 == s0 * d0; otherwise keep both.

    Args:
        shape, stride: as in cute_offsets.
    Returns:
        (shape, stride) as two flat tuples of ints, for example ((12,), (1,)).
        A layout whose modes all have size 1 becomes ((1,), (0,)).
    Raises:
        ValueError if shape and stride are not congruent.
    """
    raise NotImplementedError("Exercise 5: coalesce")


# ---------------------------------------------------------------------------
# Exercise 6: mma.sync.m16n8k16 fragments (PTX ISA §9.7.16.5.8, .bf16 inputs, .f32 accumulators)
# ---------------------------------------------------------------------------
def mma_m16n8k16_coords(operand: str) -> np.ndarray:
    """Which matrix element each lane holds in each fragment register.

    For mma.sync.aligned.m16n8k16 with .bf16 A and B and .f32 C/D, the PTX ISA
    defines, with groupID = lane >> 2 and threadID_in_group = lane % 4:
      A (16 x 16, registers a0..a7): row = groupID for a0, a1, a4, a5 and
          groupID + 8 for the others; col = threadID_in_group * 2 + (i & 1),
          plus 8 for i >= 4.
      B (16 x 8, b0..b3, coordinates (k, n)): k = threadID_in_group * 2 + (i & 1),
          plus 8 for i >= 2; n = groupID.
      C/D (16 x 8, c0..c3): row = groupID for i < 2, groupID + 8 otherwise;
          col = threadID_in_group * 2 + (i & 1).

    Args:
        operand: "a", "b" or "c".
    Returns:
        int64 array of shape (32, 8, 2) for "a" and (32, 4, 2) for "b" and "c":
        out[lane, i] = (row, col) of the element in register i of that lane.
    Raises:
        ValueError for an unknown operand.
    """
    raise NotImplementedError("Exercise 6: mma_m16n8k16_coords")


def warp_mma_m16n8k16(a_frag, b_frag, c_frag) -> np.ndarray:
    """Emulate one warp-wide mma.sync.m16n8k16 (D = A @ B + C) on lane fragments.

    Args:
        a_frag: (32, 8) float32, a_frag[lane, i] is register a_i of that lane.
        b_frag: (32, 4) float32. c_frag: (32, 4) float32.
        A and B values are rounded to bfloat16 first (the instruction reads bf16);
        C stays float32.
    Returns:
        d_frag: (32, 4) float32 in the same lane layout as c_frag.
    Raises:
        ValueError for wrong fragment shapes.
    Use mma_m16n8k16_coords.
    """
    raise NotImplementedError("Exercise 6: warp_mma_m16n8k16")


# ---------------------------------------------------------------------------
# Exercise 7: float32 -> bfloat16, round to nearest even, on the bits
# ---------------------------------------------------------------------------
def round_to_bf16(x) -> np.ndarray:
    """Round float32 values to the nearest bfloat16, ties to even, using bit operations.

    bfloat16 keeps the top 16 bits of a float32 (sign, 8 exponent bits, 7 fraction
    bits). Round to nearest even: add 0x7FFF plus the lowest kept bit, then clear the
    low 16 bits. Overflow must give +-inf, inf stays inf, and NaN must stay NaN.

    Args:
        x: array-like of float32 (any shape).
    Returns:
        float32 np.ndarray of the same shape whose values are exactly representable
        in bfloat16 and equal torch's x.to(torch.bfloat16) for every non-NaN input.
    Constraints:
        No torch here: work on x.view(np.uint32). Watch the integer width.
    """
    raise NotImplementedError("Exercise 7: round_to_bf16")


# ---------------------------------------------------------------------------
# Exercise 8: an S-stage producer/consumer pipeline
# ---------------------------------------------------------------------------
def pipeline_schedule(n_tiles: int, load_time: float, compute_time: float, stages: int) -> dict:
    """Simulate the K-loop of a warp-specialized GEMM with an S-slot ring buffer.

    A producer loads k-tiles into `stages` shared-memory slots; tile i uses slot
    i % stages. A load takes load_time and many loads may be in flight at once
    (TMA). The consumer computes tiles in order, each taking compute_time, and
    frees its slot when it finishes. So:
      load_start[i]    = compute_end[i - stages] if i >= stages else 0
      compute_start[i] = max(load_start[i] + load_time, compute_end[i - 1])
      compute_end[i]   = compute_start[i] + compute_time

    Args:
        n_tiles, stages: positive ints. load_time >= 0. compute_time > 0.
    Returns:
        {"load_start", "compute_start", "compute_end"}: float64 arrays of length n_tiles.
    Raises:
        ValueError for invalid arguments.
    """
    raise NotImplementedError("Exercise 8: pipeline_schedule")


def steady_state_period(load_time: float, compute_time: float, stages: int) -> float:
    """Time per tile once the pipeline above is full: derive it (notes §6).

    Returns:
        float, the limit of (compute_end[n-1] - compute_end[n-1-j]) / j for long runs.
    """
    raise NotImplementedError("Exercise 8: steady_state_period")


# ---------------------------------------------------------------------------
# Exercise 9: OCP MX block scaling (MXFP8 E4M3, block 32) and its matmul
# ---------------------------------------------------------------------------
E4M3_MAX = 448.0
E4M3_EMAX = 8          # largest power of two in E4M3 is 2**8 = 256


def mx_quantize(x, block: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Quantize to MXFP8 (E4M3 elements, one E8M0 power-of-two scale per block).

    OCP Microscaling Formats v1.0 §6.3, for each block of `block` consecutive values
    along the last axis:
      shared_exp = floor(log2(max |V_i|)) - E4M3_EMAX, clipped to [-127, 127];
                   a block of all zeros gets -127.
      P_i = V_i / 2**shared_exp, rounded to E4M3 (nearest, ties to even), with
            values beyond +-448 clamped to +-448.

    Args:
        x: float32 array (..., K) with K % block == 0.
    Returns:
        (shared_exp, P): shared_exp int32 of shape (..., K // block); P float32 of
        the same shape as x holding E4M3 values (as float32).
    Raises:
        ValueError if the last axis is not a multiple of block.
    Hint: torch's x.to(torch.float8_e4m3fn) rounds to nearest even and saturates.
    """
    raise NotImplementedError("Exercise 9: mx_quantize")


def mx_dequantize(scale_exp, elems, block: int = 32) -> np.ndarray:
    """Inverse of mx_quantize: elems * 2**scale_exp, broadcast over each block. float32."""
    raise NotImplementedError("Exercise 9: mx_dequantize")


def mx_matmul(A, B, block: int = 32) -> np.ndarray:
    """C = A @ B with both operands MX-quantized along K (OCP §6.1-6.2).

    Quantize the rows of A (M, K) and the columns of B (K, N) in blocks of `block`
    along K, compute each block's dot product of E4M3 values, multiply by both
    blocks' scales, and sum over blocks.

    Returns:
        (M, N) float32.
    """
    raise NotImplementedError("Exercise 9: mx_matmul")


# ---------------------------------------------------------------------------
# Exercise 10: Stream-K work partition
# ---------------------------------------------------------------------------
def stream_k_partition(n_tiles: int, iters_per_tile: int, n_workers: int) -> list[list[tuple[int, int, int]]]:
    """Split n_tiles * iters_per_tile MAC-loop iterations evenly over n_workers.

    Stream-K (Osama et al. 2023) lays all tiles' k-iterations end to end (tile t
    owns global iterations [t * iters_per_tile, (t + 1) * iters_per_tile)) and gives
    worker w one contiguous range. The first (total % n_workers) workers get one
    extra iteration.

    Returns:
        A list with one entry per worker: its segments (tile, k_begin, k_end) in
        order, each inside one tile, 0 <= k_begin < k_end <= iters_per_tile.
    Raises:
        ValueError for non-positive arguments.
    """
    raise NotImplementedError("Exercise 10: stream_k_partition")


def fixup_tiles(partition) -> int:
    """Number of tiles whose iterations are split across two or more workers."""
    raise NotImplementedError("Exercise 10: fixup_tiles")


def wave_efficiency(n_tiles: int, n_sms: int) -> float:
    """Data-parallel launch (one tile per block): n_tiles / (waves * n_sms), waves = ceil."""
    raise NotImplementedError("Exercise 10: wave_efficiency")
