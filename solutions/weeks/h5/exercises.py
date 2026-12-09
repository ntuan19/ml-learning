"""Week H5 exercises: fast matmul and Tensor Cores. REFERENCE SOLUTIONS.

Every function models one piece of a fast GPU matmul exactly enough to check on a
CPU: the traffic of a tiling, coalescing, shared-memory banks and swizzles, CuTe
layouts, tensor-core fragments, bf16 rounding, the pipeline, MX block scaling and
Stream-K. Lecture notes: weeks/h5/notes.md. Paper guide: papers/thunderkittens.md.
"""
from __future__ import annotations

import math

import numpy as np
import torch


def _check_pos_ints(**kw) -> None:
    for name, v in kw.items():
        if not isinstance(v, (int, np.integer)) or v <= 0:
            raise ValueError(f"{name} must be a positive int, got {v!r}")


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
    _check_pos_ints(M=M, N=N, K=K, BM=BM, BN=BN, BK=BK, TM=TM, TN=TN, bytes_per_elem=bytes_per_elem)
    if M % BM or N % BN or K % BK:
        raise ValueError("the block tile must divide the problem: M % BM, N % BN, K % BK")
    if BM % TM or BN % TN:
        raise ValueError("the thread tile must divide the block tile: BM % TM, BN % TN")
    # One block owns a BM x BN tile of C; one thread owns TM x TN of it.
    threads = (BM // TM) * (BN // TN)
    # Per k-step the block stages a BM x BK slab of A and a BK x BN slab of B.
    smem_bytes = (BM * BK + BK * BN) * bytes_per_elem
    # Every result needs a full row of A and column of B (K each). A slab of A is
    # shared by the BN results of its row in the block, a slab of B by BM results.
    gmem_per_result = K * (1.0 / BM + 1.0 / BN)
    # Same argument one level down: a thread reuses each SMEM load TN (A) or TM (B) times.
    smem_per_result = K * (1.0 / TM + 1.0 / TN)
    gmem_read_bytes = M * N * gmem_per_result * bytes_per_elem
    flops = 2.0 * M * N * K                      # one multiply and one add per (m, n, k)
    return {
        "threads": int(threads),
        "smem_bytes": int(smem_bytes),
        "accumulators": int(TM * TN),
        "gmem_per_result": float(gmem_per_result),
        "smem_per_result": float(smem_per_result),
        "gmem_read_bytes": float(gmem_read_bytes),
        "intensity": float(flops / gmem_read_bytes),
    }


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
    a = np.asarray(byte_addrs, dtype=np.int64)
    if a.shape != (32,):
        raise ValueError("byte_addrs must hold one address per lane: shape (32,)")
    if access_bytes not in (1, 2, 4, 8, 16):
        raise ValueError("access_bytes must be 1, 2, 4, 8 or 16")
    mask = np.ones(32, bool) if active is None else np.asarray(active, bool)
    a = a[mask]
    if (a < 0).any() or (a % access_bytes).any():
        raise ValueError("every access must be naturally aligned (addr % access_bytes == 0)")
    if a.size == 0:
        return {"sectors": 0, "lines": 0, "efficiency": 0.0}
    touched = np.unique((a[:, None] + np.arange(access_bytes)).ravel())  # every byte asked for
    sectors = np.unique(touched // 32).size     # the memory system moves 32-byte sectors
    lines = np.unique(touched // 128).size      # and tags 128-byte cache lines
    return {"sectors": int(sectors), "lines": int(lines),
            "efficiency": float(touched.size / (32 * sectors))}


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
    off = np.asarray(byte_offset, dtype=np.int64)
    if (off < 0).any():
        raise ValueError("offsets must be non-negative")
    if mode == 0:
        return off.copy()
    if mode not in (32, 64, 128):
        raise ValueError("mode must be 0, 32, 64 or 128")
    # Bits 7.. of the offset (which 128-byte row, modulo the pattern period of
    # mode * 8 bytes) are XORed into bits 4.. (which 16-byte chunk). Bits 0-3 never
    # change, so each 16-byte vector stays contiguous.
    return off ^ (((off % (mode * 8)) >> 7) << 4)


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
    a = np.asarray(byte_addrs, dtype=np.int64)
    if a.shape != (32,):
        raise ValueError("byte_addrs must have shape (32,)")
    if access_bytes not in (4, 8, 16):
        raise ValueError("access_bytes must be 4, 8 or 16")
    mask = np.ones(32, bool) if active is None else np.asarray(active, bool)
    if (a[mask] < 0).any() or (a[mask] % access_bytes).any():
        raise ValueError("accesses must be naturally aligned")
    words_per_thread = access_bytes // 4
    phase = 32 // words_per_thread              # 32, 16 or 8 threads per phase
    total = 0
    for p0 in range(0, 32, phase):
        lanes = np.arange(p0, p0 + phase)
        lanes = lanes[mask[lanes]]
        if lanes.size == 0:
            continue
        # Distinct 4-byte words in this phase: equal words are broadcast for free.
        words = np.unique((a[lanes, None] // 4 + np.arange(words_per_thread)).ravel())
        # A bank serves one distinct word per wavefront; the busiest bank sets the count.
        total += int(np.bincount(words % 32, minlength=32).max())
    return total


# ---------------------------------------------------------------------------
# Exercise 5: CuTe layouts (shape:stride, colexicographic) and coalesce
# ---------------------------------------------------------------------------
def _flatten(t) -> list[int]:
    if isinstance(t, (tuple, list)):
        out: list[int] = []
        for x in t:
            out.extend(_flatten(x))
        return out
    return [int(t)]


def _congruent(shape, stride) -> bool:
    if isinstance(shape, (tuple, list)) != isinstance(stride, (tuple, list)):
        return False
    if isinstance(shape, (tuple, list)):
        return len(shape) == len(stride) and all(_congruent(s, d) for s, d in zip(shape, stride))
    return True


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
    if not _congruent(shape, stride):
        raise ValueError("shape and stride must have the same nesting")
    s, d = _flatten(shape), _flatten(stride)
    idx = np.arange(math.prod(s), dtype=np.int64)
    out = np.zeros_like(idx)
    for si, di in zip(s, d):                     # first mode varies fastest (colex)
        out += (idx % si) * di
        idx //= si
    return out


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
    if not _congruent(shape, stride):
        raise ValueError("shape and stride must have the same nesting")
    modes: list[list[int]] = []
    for s, d in zip(_flatten(shape), _flatten(stride)):
        if s == 1:                               # size-1 modes never move the offset
            continue
        if modes and d == modes[-1][0] * modes[-1][1]:
            modes[-1][0] *= s                    # s0:d0 ++ s1:(s0*d0) => (s0*s1):d0
        else:
            modes.append([s, d])
    if not modes:
        return (1,), (0,)
    return tuple(m[0] for m in modes), tuple(m[1] for m in modes)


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
    lane = np.arange(32)[:, None]
    g, t = lane >> 2, lane % 4                   # groupID and threadID_in_group
    if operand == "a":                           # 16 x 16 (row, col), 8 values per lane
        i = np.arange(8)[None, :]
        row = g + 8 * ((i // 2) % 2)
        col = 2 * t + (i % 2) + 8 * (i // 4)
    elif operand == "b":                         # 16 x 8 (k, n), 4 values per lane
        i = np.arange(4)[None, :]
        row = 2 * t + (i % 2) + 8 * (i // 2)
        col = np.broadcast_to(g, (32, 4))
    elif operand == "c":                         # 16 x 8 (row, col), 4 values per lane
        i = np.arange(4)[None, :]
        row = g + 8 * (i // 2)
        col = 2 * t + (i % 2)
    else:
        raise ValueError("operand must be 'a', 'b' or 'c'")
    return np.stack(np.broadcast_arrays(row, col), axis=-1).astype(np.int64)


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
    a_frag, b_frag, c_frag = (np.asarray(x, np.float32) for x in (a_frag, b_frag, c_frag))
    if a_frag.shape != (32, 8) or b_frag.shape != (32, 4) or c_frag.shape != (32, 4):
        raise ValueError("fragments must have shapes (32, 8), (32, 4), (32, 4)")
    bf16 = lambda x: torch.from_numpy(x).to(torch.bfloat16).float().numpy()  # noqa: E731
    ca, cb, cc = (mma_m16n8k16_coords(o) for o in "abc")
    A = np.zeros((16, 16)); B = np.zeros((16, 8)); C = np.zeros((16, 8))
    A[ca[..., 0], ca[..., 1]] = bf16(a_frag)     # scatter what each lane holds
    B[cb[..., 0], cb[..., 1]] = bf16(b_frag)
    C[cc[..., 0], cc[..., 1]] = c_frag
    D = (A @ B + C).astype(np.float32)           # exact products, fp32 result
    return D[cc[..., 0], cc[..., 1]]             # gather back into lane order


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
    x = np.ascontiguousarray(x, dtype=np.float32)
    bits = x.view(np.uint32).astype(np.uint64)   # 64-bit so the add cannot wrap
    lsb = (bits >> 16) & 1                       # last bit that survives
    rounded = (bits + 0x7FFF + lsb) & 0xFFFF0000  # ties go to the even neighbour
    # NaN: the add above could carry a payload into the exponent or sign. Keep it NaN.
    nan = np.isnan(x)
    rounded[nan] = (bits[nan] | 0x00400000) & 0xFFFF0000
    return rounded.astype(np.uint32).view(np.float32).reshape(x.shape)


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
    _check_pos_ints(n_tiles=n_tiles, stages=stages)
    if load_time < 0 or compute_time <= 0:
        raise ValueError("load_time must be >= 0 and compute_time > 0")
    L, C = float(load_time), float(compute_time)
    s = np.zeros(n_tiles); c = np.zeros(n_tiles); f = np.zeros(n_tiles)
    for i in range(n_tiles):
        # Tile i reuses the buffer of tile i - stages: wait until it has been consumed.
        s[i] = f[i - stages] if i >= stages else 0.0
        c[i] = max(s[i] + L, f[i - 1] if i else 0.0)   # data has landed and the MMA unit is free
        f[i] = c[i] + C
    return {"load_start": s, "compute_start": c, "compute_end": f}


def steady_state_period(load_time: float, compute_time: float, stages: int) -> float:
    # Either the tensor cores are always busy (C), or every buffer is in flight
    # and one tile completes every (L + C) / S.
    """Time per tile once the pipeline above is full: derive it (notes §6).

    Returns:
        float, the limit of (compute_end[n-1] - compute_end[n-1-j]) / j for long runs.
    """
    return max(float(compute_time), (float(load_time) + float(compute_time)) / stages)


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
    x = np.asarray(x, dtype=np.float32)
    if x.ndim < 1 or x.shape[-1] % block:
        raise ValueError("the last axis must be a multiple of the block size")
    xb = x.reshape(*x.shape[:-1], x.shape[-1] // block, block)
    amax = np.abs(xb).max(axis=-1)
    _, e = np.frexp(amax)                        # amax = m * 2**e with m in [0.5, 1)
    shared = np.where(amax > 0, (e - 1) - E4M3_EMAX, -127)   # floor(log2 amax) - emax
    shared = np.clip(shared, -127, 127).astype(np.int32)     # E8M0 range
    scaled = xb / np.exp2(shared.astype(np.float64))[..., None]
    # RNE to E4M3; torch's cast saturates to +-448, which is the OCP clamp rule.
    p = torch.from_numpy(scaled.astype(np.float32)).to(torch.float8_e4m3fn).float().numpy()
    return shared, p.reshape(x.shape)


def mx_dequantize(scale_exp, elems, block: int = 32) -> np.ndarray:
    """Inverse of mx_quantize: elems * 2**scale_exp, broadcast over each block. float32."""
    elems = np.asarray(elems, dtype=np.float64)
    eb = elems.reshape(*elems.shape[:-1], elems.shape[-1] // block, block)
    return (eb * np.exp2(np.asarray(scale_exp, np.float64))[..., None]).reshape(elems.shape).astype(np.float32)


def mx_matmul(A, B, block: int = 32) -> np.ndarray:
    """C = A @ B with both operands MX-quantized along K (OCP §6.1-6.2).

    Quantize the rows of A (M, K) and the columns of B (K, N) in blocks of `block`
    along K, compute each block's dot product of E4M3 values, multiply by both
    blocks' scales, and sum over blocks.

    Returns:
        (M, N) float32.
    """
    A, B = np.asarray(A, np.float32), np.asarray(B, np.float32)
    M, K = A.shape
    N = B.shape[1]
    sa, pa = mx_quantize(A, block)               # blocks run along K for both operands
    sb, pb = mx_quantize(B.T, block)
    nb = K // block
    dots = np.einsum("mbk,nbk->mnb", pa.reshape(M, nb, block).astype(np.float64),
                     pb.reshape(N, nb, block).astype(np.float64))   # OCP §6.1, one per block
    scale = np.exp2(sa[:, None, :].astype(np.float64) + sb[None, :, :])
    return (scale * dots).sum(axis=-1).astype(np.float32)           # §6.2: sum of block dots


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
    _check_pos_ints(n_tiles=n_tiles, iters_per_tile=iters_per_tile, n_workers=n_workers)
    total = n_tiles * iters_per_tile
    base, extra = divmod(total, n_workers)      # first `extra` workers get one more
    out, start = [], 0
    for w in range(n_workers):
        end = start + base + (1 if w < extra else 0)
        segs, g = [], start
        while g < end:                           # cut the range at tile boundaries
            tile, k0 = divmod(g, iters_per_tile)
            k1 = min(iters_per_tile, k0 + (end - g))
            segs.append((tile, k0, k1))
            g += k1 - k0
        out.append(segs)
        start = end
    return out


def fixup_tiles(partition) -> int:
    """Number of tiles whose iterations are split across two or more workers."""
    owners: dict[int, set[int]] = {}
    for w, segs in enumerate(partition):
        for tile, _, _ in segs:
            owners.setdefault(tile, set()).add(w)
    return sum(1 for ws in owners.values() if len(ws) > 1)


def wave_efficiency(n_tiles: int, n_sms: int) -> float:
    """Data-parallel launch (one tile per block): n_tiles / (waves * n_sms), waves = ceil."""
    _check_pos_ints(n_tiles=n_tiles, n_sms=n_sms)
    waves = -(-n_tiles // n_sms)
    return n_tiles / (waves * n_sms)
