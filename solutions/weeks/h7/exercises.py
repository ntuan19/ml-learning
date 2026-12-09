"""Week H7 reference solutions: systolic arrays, TPU v1 arithmetic, low-precision
matmuls, and the NKI tiling and cost model.

Each function matches the stub in weeks/h7/exercises.py. The comments mark the
lines that carry the idea; the docstrings are identical to the stubs.
"""
from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------------------
# Exercise 1: skewing a stream for a systolic array
# ---------------------------------------------------------------------------
def skew(X: np.ndarray) -> np.ndarray:
    """Time-skew the rows of X so that column k starts k cycles late.

    A systolic array is fed one row of X per cycle, but array row k must see
    element X[m, k] exactly k cycles after array row 0 sees X[m, 0]. Skewing
    builds that staircase.

    Args:
        X: (M, K) array, any dtype.
    Returns:
        S of shape (M + K - 1, K) and the dtype of X, with
        S[t, k] = X[t - k, k] when 0 <= t - k < M, and 0 otherwise.
    Notes: notes.md §2 (the wavefront).
    """
    M, K = X.shape
    S = np.zeros((M + K - 1, K), dtype=X.dtype)
    for k in range(K):                 # K short copies; no loop over M
        S[k:k + M, k] = X[:, k]        # column k is delayed by k cycles
    return S


def unskew(S: np.ndarray) -> np.ndarray:
    """Undo skew: recover X (M, K) from S (M + K - 1, K).

    Args:
        S: (T, K) array produced by skew, with T >= K.
    Returns:
        X of shape (T - K + 1, K) and the dtype of S, with X[m, k] = S[m + k, k].
    """
    T, K = S.shape
    M = T - K + 1
    X = np.empty((M, K), dtype=S.dtype)
    for k in range(K):
        X[:, k] = S[k:k + M, k]        # read column k back k cycles late
    return X


# ---------------------------------------------------------------------------
# Exercise 2: a cycle-accurate weight-stationary systolic array
# ---------------------------------------------------------------------------
def ws_systolic_matmul(X: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    """Multiply X @ W on a K x N weight-stationary systolic array, cycle by cycle.

    The array has K rows and N columns of processing elements (PEs). PE (k, n)
    holds W[k, n] for the whole computation (it is "stationary"). Each cycle:
      * activations move one PE to the right; row k of the skewed stream
        (Exercise 1) enters PE (k, 0) from the left;
      * partial sums move one PE down; PE (k, n) adds a[k, n] * W[k, n] to the
        partial sum it receives from PE (k - 1, n) (zero for k = 0);
      * the partial sum leaving PE (K - 1, n) is a finished output.
    Count cycle 0 as the cycle in which X[0, 0] enters PE (0, 0).

    Args:
        X: (M, K) activations. W: (K, N) weights. Integer or float.
    Returns:
        (Y, cycles, active):
          Y: (M, N) equal to X @ W, dtype np.result_type(X, W).
          cycles: the number of cycles until the last output leaves the array,
            counting cycle 0, so the last output leaves in cycle cycles - 1.
          active: (cycles,) int array; active[t] is the number of PEs that
            multiply a real element of X (not a zero from the skew padding)
            in cycle t.
    Constraints:
        Simulate the registers: keep a (K, N) activation register and a (K, N)
        partial-sum register and update them once per cycle. The only Python
        loop is the loop over cycles; never compute X @ W directly.
    Notes: notes.md §2 (timing derivation: cycles = M + K + N - 2).
    """
    M, K = X.shape
    K2, N = W.shape
    assert K == K2, "inner dimensions must match"
    dtype = np.result_type(X, W)
    S = skew(X.astype(dtype))                       # (M + K - 1, K) input stream
    valid = skew(np.ones((M, K), dtype=bool))       # which stream entries are real data
    cycles = M + K + N - 2                          # fill (K - 1) + stream (M) + drain (N - 1)
    a = np.zeros((K, N), dtype=dtype)               # activation register in each PE
    v = np.zeros((K, N), dtype=bool)                # does that activation hold real data?
    p = np.zeros((K, N), dtype=dtype)               # partial sum leaving each PE downward
    Y = np.zeros((M, N), dtype=dtype)
    active = np.zeros(cycles, dtype=np.int64)
    Wd = W.astype(dtype)
    cols = np.arange(N)
    for t in range(cycles):
        # Shift right: every PE takes its left neighbour's value from the previous cycle.
        a[:, 1:] = a[:, :-1].copy()
        v[:, 1:] = v[:, :-1].copy()
        if t < S.shape[0]:
            a[:, 0], v[:, 0] = S[t], valid[t]
        else:
            a[:, 0], v[:, 0] = 0, False
        # Shift down and accumulate: row k adds its product to row k - 1's old sum.
        prod = a * Wd
        p[1:] = p[:-1] + prod[1:]                   # right side uses last cycle's p
        p[0] = prod[0]
        active[t] = int(v.sum())
        # The bottom row emits output row m = t - (K - 1) - n for column n.
        m = t - (K - 1) - cols
        ok = (m >= 0) & (m < M)
        Y[m[ok], cols[ok]] = p[K - 1, ok]
    return Y, cycles, active


# ---------------------------------------------------------------------------
# Exercise 3: an output-stationary systolic array
# ---------------------------------------------------------------------------
def os_systolic_matmul(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    """Multiply A @ B on an M x N output-stationary systolic array.

    PE (i, j) owns the accumulator for C[i, j] (the output is stationary).
    Row i of A enters PE (i, 0) from the left, delayed by i cycles; column j of
    B enters PE (0, j) from the top, delayed by j cycles. Each cycle, A values
    move right, B values move down, and every PE adds the product of the two
    values it holds to its accumulator. Count cycle 0 as the cycle in which
    A[0, 0] and B[0, 0] meet in PE (0, 0).

    Args:
        A: (M, K). B: (K, N). Integer or float.
    Returns:
        (C, cycles, done):
          C: (M, N) equal to A @ B, dtype np.result_type(A, B).
          cycles: cycles until the last PE has added its last product (counting
            cycle 0).
          done: (M, N) int array; done[i, j] is the cycle in which PE (i, j)
            adds its last product.
    Constraints:
        Keep (M, N) registers for the A values, the B values and the
        accumulators, updated once per cycle. Loop only over cycles.
    Notes: notes.md §3 (dataflows: weight-, output- and input-stationary).
    """
    M, K = A.shape
    K2, N = B.shape
    assert K == K2, "inner dimensions must match"
    dtype = np.result_type(A, B)
    # Row i of A is a stream over k delayed by i: that is skew applied to A.T (K, M).
    SA = skew(np.ascontiguousarray(A.T.astype(dtype)))          # (K + M - 1, M): SA[t, i] = A[i, t - i]
    SB = skew(np.ascontiguousarray(B.astype(dtype)))            # (K + N - 1, N): SB[t, j] = B[t - j, j]
    cycles = M + N + K - 2
    a = np.zeros((M, N), dtype=dtype)
    b = np.zeros((M, N), dtype=dtype)
    C = np.zeros((M, N), dtype=dtype)
    for t in range(cycles):
        a[:, 1:] = a[:, :-1].copy()                 # A moves right
        b[1:, :] = b[:-1, :].copy()                 # B moves down
        a[:, 0] = SA[t] if t < SA.shape[0] else 0
        b[0, :] = SB[t] if t < SB.shape[0] else 0
        C += a * b                                  # PE (i, j) meets A[i, k], B[k, j] at t = i + j + k
    i, j = np.indices((M, N))
    done = i + j + K - 1                            # last k = K - 1 arrives at i + j + K - 1
    return C, cycles, done


# ---------------------------------------------------------------------------
# Exercise 4: one layer on a tiled matrix unit (TPU v1, Section 7)
# ---------------------------------------------------------------------------
def mxu_layer_time(
    K: int,
    N: int,
    batch: int,
    array: int = 256,
    weight_bw: float = 34e9,
    clock_hz: float = 700e6,
    bytes_per_weight: int = 1,
) -> tuple[int, float, float]:
    """Time one fully connected layer (batch x K) @ (K x N) on a square matrix unit.

    The unit is an array x array weight-stationary systolic array (TPU v1:
    256 x 256 at 700 MHz, weights read from DDR3 at 34 GB/s). The weight matrix
    is cut into ceil(K / array) * ceil(N / array) tiles; a partial tile is
    padded to a full array x array tile, and every tile, padded or not, is read
    from weight memory in full. Use this double-buffered timeline:
      * load time per tile:   L = array**2 * bytes_per_weight / weight_bw
      * stream time per tile: S = batch / clock_hz   (one row per cycle)
      * drain time, once:     D = (2 * array - 2) / clock_hz
      * total = L + (T - 1) * max(L, S) + S + D, for T tiles
    (load tile 0; then stream tile i while tile i + 1 loads; then stream the
    last tile and let the last wavefront drain).

    Args:
        K, N: weight matrix shape. batch: rows of activations streamed per tile.
        array: side of the systolic array. weight_bw: bytes/s from weight memory.
        clock_hz: array clock. bytes_per_weight: 1 for int8, 2 for bf16.
    Returns:
        (T, seconds, utilization) where utilization = batch * K * N /
        (array**2 * clock_hz * seconds), the fraction of peak MACs doing work.
    Notes: notes.md §4. Paper: papers/tpu-v1.md (Section 7, the 600 x 600 example).
    """
    T = math.ceil(K / array) * math.ceil(N / array)           # padding: partial tiles count fully
    L = array * array * bytes_per_weight / weight_bw          # weight load per tile
    S = batch / clock_hz                                      # stream one row per cycle
    D = (2 * array - 2) / clock_hz                            # last wavefront leaves the array
    seconds = L + (T - 1) * max(L, S) + S + D                 # double buffering hides min(L, S)
    utilization = batch * K * N / (array * array * clock_hz * seconds)
    return T, seconds, utilization


# ---------------------------------------------------------------------------
# Exercise 5: symmetric int8 quantization
# ---------------------------------------------------------------------------
def quantize_int8(x: np.ndarray, axis: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8 quantization: x ~= q * scale, with q in [-127, 127].

    Args:
        x: float array.
        axis: the axis to reduce when computing max|x|. None gives one scale
            for the whole tensor (per-tensor). For a weight matrix W of shape
            (K, N), axis=0 gives one scale per output column (per-channel).
    Returns:
        (q, scale): q is int8 with the shape of x; scale is float32 and
        broadcastable to x (shape () for axis=None, keepdims otherwise).
        scale = max|x| / 127 over the reduced axis, or 1.0 where max|x| is 0.
        q = round-half-to-even(x / scale), clipped to [-127, 127].
    Notes: notes.md §5. -128 is never used, so the range is symmetric and
        negating q never overflows.
    """
    x = np.asarray(x, dtype=np.float32)
    amax = np.max(np.abs(x), axis=axis, keepdims=axis is not None)
    scale = np.where(amax > 0, amax / np.float32(127.0), np.float32(1.0)).astype(np.float32)
    q = np.clip(np.rint(x / scale), -127, 127).astype(np.int8)   # rint rounds half to even
    return q, scale


# ---------------------------------------------------------------------------
# Exercise 6: int8 x int8 -> int32 accumulation, and how wide is wide enough
# ---------------------------------------------------------------------------
def int8_gemm(xq: np.ndarray, wq: np.ndarray, acc_bits: int = 32) -> np.ndarray:
    """Integer matmul with a two's-complement accumulator of acc_bits bits.

    TPU v1 multiplies 8-bit integers into 16-bit products and sums them in
    32-bit accumulators. An accumulator that overflows wraps around: the
    stored value is the true sum modulo 2**acc_bits, read as a signed number.

    Args:
        xq: (M, K) int8. wq: (K, N) int8. acc_bits: accumulator width, 2..62.
    Returns:
        (M, N) int64 array holding the wrapped accumulator values, each in
        [-2**(acc_bits-1), 2**(acc_bits-1) - 1].
    Notes: notes.md §5. Wrap-around is modular, so wrapping once at the end
        equals wrapping after every addition.
    """
    exact = xq.astype(np.int64) @ wq.astype(np.int64)     # exact: |sum| < 2**62 for our sizes
    mod = np.int64(1) << acc_bits
    half = np.int64(1) << (acc_bits - 1)
    return ((exact + half) % mod) - half                   # map to the signed range


def max_safe_k(acc_bits: int, a_bits: int = 8, w_bits: int = 8, signed: bool = True) -> int:
    """Largest contraction length K that can never overflow the accumulator.

    Args:
        acc_bits: accumulator width. a_bits, w_bits: operand widths.
        signed: True for two's-complement operands and accumulator; False for
            unsigned operands and an unsigned accumulator.
    Returns:
        The largest K such that any sum of K products of in-range operands fits.
        For signed operands the largest |product| is 2**(a_bits-1) * 2**(w_bits-1)
        (for example (-128) * (-128)) and the accumulator holds up to
        2**(acc_bits-1) - 1. For unsigned operands the largest product is
        (2**a_bits - 1) * (2**w_bits - 1) and the accumulator holds up to
        2**acc_bits - 1.
    """
    if signed:
        pmax = (1 << (a_bits - 1)) * (1 << (w_bits - 1))   # (-128)(-128) = 16384 for int8
        amax = (1 << (acc_bits - 1)) - 1
    else:
        pmax = ((1 << a_bits) - 1) * ((1 << w_bits) - 1)
        amax = (1 << acc_bits) - 1
    return amax // pmax


# ---------------------------------------------------------------------------
# Exercise 7: float32 -> bfloat16 with round-to-nearest-even
# ---------------------------------------------------------------------------
def round_to_bf16(x: np.ndarray) -> np.ndarray:
    """Round float32 values to the nearest bfloat16, ties to even.

    bfloat16 keeps float32's sign bit and 8 exponent bits and the top 7 of its
    23 mantissa bits. Rounding to nearest even therefore acts on the low 16
    bits of the float32 bit pattern.

    Args:
        x: float32 array (any shape).
    Returns:
        float32 array of the same shape whose values are exactly representable
        in bfloat16 (the low 16 bits of each bit pattern are zero), equal to
        torch's x.to(torch.bfloat16).to(torch.float32): ties go to the even
        neighbour, values past the largest bfloat16 round to inf, inf stays inf
        and NaN stays NaN.
    Constraints:
        Integer bit manipulation on x.view(np.uint32); no torch.
    Notes: notes.md §6.
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)                # widen so the add cannot overflow
    lsb = (u >> 16) & 1                                    # last kept bit decides ties
    r = ((u + 0x7FFF + lsb) & 0xFFFF0000).astype(np.uint32)
    out = r.view(np.float32).copy()
    nan = np.isnan(x)
    out[nan] = x[nan]                                      # rounding could turn a NaN into inf
    return out


# ---------------------------------------------------------------------------
# Exercise 8: where the accumulator lives matters (bf16 vs fp32 accumulation)
# ---------------------------------------------------------------------------
def matmul_lowp(A: np.ndarray, B: np.ndarray, acc: str = "fp32") -> np.ndarray:
    """Matmul with bfloat16 inputs and an fp32 or bf16 running sum.

    Model of a matrix unit: round A and B to bfloat16 (Exercise 7); every
    product of two bfloat16 numbers is exact in float32; the products are
    added in order k = 0, 1, ..., K - 1 into a running sum. With acc="fp32"
    the running sum is float32 (what TensorE's PSUM and the TPU MXU keep).
    With acc="bf16" the float32 result of each addition is rounded to
    bfloat16 before the next one.

    Args:
        A: (M, K) float. B: (K, N) float. acc: "fp32" or "bf16".
    Returns:
        (M, N) float32.
    Constraints:
        One Python loop over k at most; vectorize over (M, N).
    Notes: notes.md §6 (why a bf16 sum of 4096 ones is 256).
    """
    if acc not in ("fp32", "bf16"):
        raise ValueError("acc must be 'fp32' or 'bf16'")
    Ab = round_to_bf16(np.asarray(A, dtype=np.float32))
    Bb = round_to_bf16(np.asarray(B, dtype=np.float32))
    M, K = Ab.shape
    s = np.zeros((M, Bb.shape[1]), dtype=np.float32)
    for k in range(K):
        s = s + np.outer(Ab[:, k], Bb[k, :])              # exact products, float32 add
        if acc == "bf16":
            s = round_to_bf16(s)                          # the running sum is stored in bf16
    return s


# ---------------------------------------------------------------------------
# Exercise 9: NumPy model of the NKI tiled matmul
# ---------------------------------------------------------------------------
def nki_tiled_matmul(
    lhsT: np.ndarray,
    rhs: np.ndarray,
    tile_k: int = 128,
    tile_m: int = 128,
    tile_n: int = 512,
    out_dtype: str = "bf16",
) -> tuple[np.ndarray, int]:
    """Compute lhsT.T @ rhs the way the NKI tiled-matmul tutorial kernel does.

    NKI's nc_matmul computes dst = stationary.T @ moving on the Tensor Engine:
    the stationary tile is (K_tile <= 128 partitions, M_tile <= 128) and the
    moving tile is (K_tile, N_tile <= 512), so the left operand arrives already
    transposed (lhsT, shape (K, M)). For every output tile (m, n) the kernel
    accumulates the K // tile_k partial products in an fp32 PSUM tile, then
    copies the finished tile out, casting it to the output dtype.

    Args:
        lhsT: (K, M) float. rhs: (K, N) float. Inputs are rounded to bfloat16
            first (Exercise 7), as the kernel receives bf16 tensors.
        tile_k, tile_m, tile_n: tile sizes; the hardware limits are
            tile_k <= 128 (SBUF partitions), tile_m <= 128 (stationary free
            size) and tile_n <= 512 (moving free size: one 2 KiB PSUM bank
            holds 512 fp32 values per partition).
        out_dtype: "bf16" rounds the finished tiles to bfloat16; "fp32" keeps them.
    Returns:
        (result, n_matmuls): result is (M, N) float32 (bf16-representable
        values when out_dtype="bf16"); n_matmuls is the number of nc_matmul
        calls, (M // tile_m) * (N // tile_n) * (K // tile_k).
    Raises:
        ValueError if a tile size exceeds its hardware limit, if the K
        dimensions differ, or if K, M or N is not a multiple of its tile size
        (the tutorial kernel asserts this too).
    Notes: notes.md §7. Code reading: the nki-samples tutorial kernels.
    """
    K, M = lhsT.shape
    K2, N = rhs.shape
    if K != K2:
        raise ValueError(f"contraction dims differ: {K} vs {K2}")
    if tile_k > 128 or tile_m > 128 or tile_n > 512:
        raise ValueError("tile exceeds TensorE limits (128 partitions, 128 stationary, 512 moving)")
    if K % tile_k or M % tile_m or N % tile_n:
        raise ValueError("K, M, N must be multiples of tile_k, tile_m, tile_n")
    if out_dtype not in ("bf16", "fp32"):
        raise ValueError("out_dtype must be 'bf16' or 'fp32'")
    L = round_to_bf16(np.asarray(lhsT, dtype=np.float32))
    R = round_to_bf16(np.asarray(rhs, dtype=np.float32))
    out = np.empty((M, N), dtype=np.float32)
    calls = 0
    for m in range(M // tile_m):
        for n in range(N // tile_n):
            psum = np.zeros((tile_m, tile_n), dtype=np.float32)          # one PSUM tile per output tile
            for k in range(K // tile_k):
                st = L[k * tile_k:(k + 1) * tile_k, m * tile_m:(m + 1) * tile_m]   # stationary
                mv = R[k * tile_k:(k + 1) * tile_k, n * tile_n:(n + 1) * tile_n]   # moving
                psum += st.T @ mv                                         # dst = stationary.T @ moving, fp32
                calls += 1
            tile = psum if out_dtype == "fp32" else round_to_bf16(psum)  # cast once, at the copy-out
            out[m * tile_m:(m + 1) * tile_m, n * tile_n:(n + 1) * tile_n] = tile
    return out, calls


# ---------------------------------------------------------------------------
# Exercise 10: a cycle model of the Tensor Engine
# ---------------------------------------------------------------------------
def tensor_engine_cycles(
    M: int,
    K: int,
    N: int,
    dtype: str = "bf16",
    stationary: str = "lhs",
    background_ls: bool = True,
) -> tuple[int, float]:
    """Estimate Tensor Engine cycles for (M x K) @ (K x N) with the NKI cost model.

    Each nc_matmul is a LoadStationary (LS) of a (k_tile <= 128, s_free <= 128)
    tile followed by a MultiplyMoving (MM) of a (k_tile, m_free <= 512) tile.
    Cost rules (NKI Trainium/Inferentia2 architecture guide, NeuronCore-v2):
      * MM costs max(m_free, 64) cycles; LS costs ceil(s_free / 4) cycles
        ("fast LoadStationary" is up to 4x faster than an MM of equal free size);
      * for dtype "fp32" both costs are 4x;
      * loop order: for each stationary tile (over the stationary free dim and
        over K tiles): one LS, then one MM per moving tile (over the moving
        free dim);
      * background_ls=False: total = sum of all LS and MM costs;
      * background_ls=True: the next LS runs while the current group of MMs
        computes, so total = LS_0 + sum over groups g of max(MM_g, LS_{g+1}),
        where MM_g is the summed MM cost of group g and LS_G = 0 after the last.
    stationary="lhs" makes the left operand stationary (s_free runs over M,
    m_free over N). stationary="rhs" computes the transposed product so the
    right operand is stationary (s_free runs over N, m_free over M). A
    dimension that is not a multiple of its tile size ends with one partial
    tile of the remainder (K = 300 gives K tiles of 128, 128 and 44).

    Args:
        M, K, N: matmul shape. dtype: "bf16" or "fp32".
        stationary: "lhs" or "rhs". background_ls: overlap LS with MM.
    Returns:
        (cycles, utilization) with utilization = M * K * N / (128 * 128 * cycles),
        the fraction of the 16,384 PE-cycles per cycle that do useful MACs.
    Notes: notes.md §8 (why decode GEMVs want the weights stationary).
    """
    if dtype not in ("bf16", "fp32"):
        raise ValueError("dtype must be 'bf16' or 'fp32'")
    s_dim, m_dim = (M, N) if stationary == "lhs" else (N, M)
    if stationary not in ("lhs", "rhs"):
        raise ValueError("stationary must be 'lhs' or 'rhs'")
    mult = 4 if dtype == "fp32" else 1

    def sizes(total: int, tile: int) -> list[int]:
        full, rem = divmod(total, tile)
        return [tile] * full + ([rem] if rem else [])

    k_tiles = sizes(K, 128)
    ls, mm = [], []                                        # one LS and one MM-group cost per stationary tile
    group_mm = sum(max(f, 64) for f in sizes(m_dim, 512)) * mult
    for s_free in sizes(s_dim, 128):
        for _ in k_tiles:
            ls.append(math.ceil(s_free / 4) * mult)        # fast LS
            mm.append(group_mm)                            # every stationary tile meets every moving tile
    if background_ls:
        nxt = ls[1:] + [0]
        cycles = ls[0] + sum(max(g, l) for g, l in zip(mm, nxt))   # next LS hides behind this group's MMs
    else:
        cycles = sum(ls) + sum(mm)
    return int(cycles), M * K * N / (128 * 128 * cycles)
