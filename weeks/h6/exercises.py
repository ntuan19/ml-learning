"""Week H6 exercises: Triton and FlashAttention in depth.

Everything runs on the CPU in NumPy. The two hard exercises (9 and 10) are a
CPU reference for the kernels you write in Triton in the build: same tiles,
same loops, same statistics, so you can test the algorithm before you fight
the compiler.

Conventions used throughout:
    q: (Hq, Nq, d), k and v: (Hkv, Nk, d), with Hq a multiple of Hkv (GQA).
    Query head h reads key/value head h // (Hq // Hkv).
    Causal masks are aligned to the bottom-right corner: query i sees key j
    when j <= i + Nk - Nq. A left window w also requires j >= i + Nk - Nq - w.

Run the tests with: pytest weeks/h6 -q
"""
from __future__ import annotations

import heapq  # noqa: F401  (useful for Exercise 4)
import math  # noqa: F401

import numpy as np

LOG2E = 1.4426950408889634   # log2(e): exp(x) = exp2(x * LOG2E)
LN2 = 0.6931471805599453     # ln(2):   log(x) = log2(x) * LN2
E4M3_MAX = 448.0             # largest finite float8_e4m3fn value


# ---------------------------------------------------------------------------
# Exercise 1: the FLOP convention every attention paper uses
# ---------------------------------------------------------------------------
def attention_flops(batch: int, heads: int, seqlen_q: int, seqlen_k: int, head_dim: int,
                    causal: bool = False, mode: str = "fwd") -> float:
    """FLOPs of attention as FlashAttention-2 (section 4.1) and its successors count them.

    Forward: two matmuls (S = Q K^T and O = P V), each 2 * Nq * Nk * d FLOPs per
    head. Causal halves the total (the convention, not an exact triangle count).
    The backward has 5 matmuls (recompute S, then dV, dP, dQ, dK), so it is 2.5x
    the forward.

    Args:
        mode: "fwd", "bwd" or "fwd_bwd" (forward plus backward).
    Returns:
        FLOPs as a float.
    Paper: papers/flashattention-2.md
    """
    raise NotImplementedError("Exercise 1: attention_flops")


# ---------------------------------------------------------------------------
# Exercise 2: KernelBench's fast_p
# ---------------------------------------------------------------------------
def fast_p(correct, t_ref, t_kernel, p: float) -> float:
    """Fraction of problems whose kernel is correct AND more than p times faster.

    fast_p = (1/N) * sum_i 1(correct_i and speedup_i > p), with
    speedup_i = t_ref_i / t_kernel_i (KernelBench, section 3). fast_0 is the
    plain correctness rate. A kernel that failed to compile has t_kernel = nan
    and must never count (and must not raise or warn).

    Args:
        correct: (N,) bools. t_ref, t_kernel: (N,) run times of the PyTorch
        reference and of the generated kernel, in the same units.
    Returns:
        A Python float in [0, 1].
    """
    raise NotImplementedError("Exercise 2: fast_p")


# ---------------------------------------------------------------------------
# Exercise 3: the grouped launch order of the Triton matmul tutorial
# ---------------------------------------------------------------------------
def grouped_pid_to_tile(pid, num_pid_m: int, num_pid_n: int, group_size_m: int):
    """Map program ids to output tiles (pid_m, pid_n) in grouped ("L2-friendly") order.

    Programs walk down GROUP_SIZE_M tile-rows before moving one tile-column
    right, so programs that run at the same time share A and B blocks in L2.
    The last group may be shorter than GROUP_SIZE_M. group_size_m = 1 is
    plain row-major order.

    Args:
        pid: int or integer array of program ids in [0, num_pid_m * num_pid_n).
    Returns:
        (pid_m, pid_n), each the same shape as pid. Vectorize: no Python loop.
    """
    raise NotImplementedError("Exercise 3: grouped_pid_to_tile")


def blocks_loaded(pids, num_pid_m: int, num_pid_n: int, num_k_blocks: int, group_size_m: int) -> int:
    """Number of distinct input blocks that the programs `pids` read from A and B.

    Each tile-row of A is num_k_blocks blocks, and so is each tile-column of B.
    Programs that share a tile-row (or tile-column) share those blocks.
    """
    raise NotImplementedError("Exercise 3: blocks_loaded")


# ---------------------------------------------------------------------------
# Exercise 4: scheduling causal work tiles (FlashAttention-4, section 3.3)
# ---------------------------------------------------------------------------
def causal_tile_costs(n_mblocks: int, n_heads: int) -> np.ndarray:
    """Cost (in key blocks visited) of every (head, query block) tile of square causal attention.

    With equal query and key block sizes, query block i visits i + 1 key
    blocks. Return an int array in launch order: head-major, query blocks
    ascending within each head.
    """
    raise NotImplementedError("Exercise 4: causal_tile_costs")


def list_schedule(costs, num_workers: int, policy: str = "in_order"):
    """Greedy list scheduling: hand each job to the worker that frees up first.

    policy "in_order" takes the jobs in the given order; "lpt" takes them
    longest-processing-time first (stable for ties). When several workers are
    free at the same time, the lowest-numbered one takes the job.

    Returns:
        (makespan, worker) where makespan is the finishing time of the last
        worker and worker[j] is the worker that ran job j (an int array).
    Raises:
        ValueError for an unknown policy.
    """
    raise NotImplementedError("Exercise 4: list_schedule")


# ---------------------------------------------------------------------------
# Exercise 5: exp2 without the special-function unit (FlashAttention-4, section 3.1.3)
# ---------------------------------------------------------------------------
def fit_exp2_poly(degree: int, iters: int = 200) -> np.ndarray:
    """Coefficients p_0..p_degree of the minimax polynomial for 2^f on [0, 1).

    p_0 is fixed to 1 so that p(0) = 2^0 exactly (eq. 5). Choose p_1..p_degree
    to minimize the *maximum* relative error |p(f) / 2^f - 1| on [0, 1).
    Plain least squares is not enough (the tests check the max error).
    Hint: Lawson's algorithm, i.e. weighted least squares where you multiply
    each grid point's weight by its current absolute error, renormalize, repeat.

    Returns:
        float64 array of length degree + 1, lowest power first.
    """
    raise NotImplementedError("Exercise 5: fit_exp2_poly")


def exp2_poly(x, coeffs) -> np.ndarray:
    """float32 2^x by range reduction plus a polynomial (FA4 eq. 4-5).

    2^x = 2^floor(x) * 2^frac(x). Evaluate the polynomial in float32 with
    Horner's rule to get 2^frac in [1, 2), then add floor(x) to its float32
    exponent field (view the bits as int32 and add floor(x) << 23) instead of
    multiplying. Clamp inputs to x >= -127 first, so -inf (a masked score)
    gives exactly 0 rather than a garbage bit pattern.

    Args:
        x: array of float32 (or anything castable), with x <= 127.
        coeffs: from fit_exp2_poly.
    Returns:
        float32 array, same shape as x. Accurate for -126 <= x <= 127.
    """
    raise NotImplementedError("Exercise 5: exp2_poly")


# ---------------------------------------------------------------------------
# Exercise 6: incoherent processing (FlashAttention-3, section 3.3)
# ---------------------------------------------------------------------------
def fwht(x) -> np.ndarray:
    """Normalized fast Walsh-Hadamard transform along the last axis.

    Returns x @ H / sqrt(d), where H is the Sylvester Hadamard matrix
    (scipy.linalg.hadamard), in O(d log d) per row: log2(d) butterfly stages,
    never forming H. Works on any leading shape. Does not modify x.

    Raises:
        ValueError if d (the last dimension) is not a power of two.
    """
    raise NotImplementedError("Exercise 6: fwht")


def incoherent_rotate(x, signs) -> np.ndarray:
    """x @ M with M = diag(signs) H / sqrt(d), a random orthogonal matrix.

    Applied to both Q and K it leaves Q K^T unchanged (M M^T = I) but spreads
    each outlier over all d coordinates before quantization.

    Args:
        x: (..., d). signs: (d,) array of +1 and -1.
    """
    raise NotImplementedError("Exercise 6: incoherent_rotate")


# ---------------------------------------------------------------------------
# Exercise 7: simulated FP8 (E4M3) and block quantization
# ---------------------------------------------------------------------------
def round_to_e4m3(x) -> np.ndarray:
    """Round to the nearest float8_e4m3fn value, ties to even, saturating at +-448.

    E4M3 has 1 sign, 4 exponent (bias 7) and 3 mantissa bits: 8 evenly spaced
    values per power of two. Normal numbers go down to 2^-6; below that the
    spacing stays 2^-9 (subnormals). Must agree exactly with
    torch.tensor(x).to(torch.float8_e4m3fn) for finite inputs. Keep the sign.

    Returns:
        float64 array, same shape as x.
    """
    raise NotImplementedError("Exercise 7: round_to_e4m3")


def quantize_dequantize(x, block_rows: int | None = None) -> np.ndarray:
    """Scale into the E4M3 range, round, and scale back.

    block_rows=None: one scale for the whole tensor (per-tensor scaling).
    block_rows=b: one scale per block of b rows (FA3's block quantization, one
    scale per Br x d tile; the last block may be shorter).
    scale = amax / 448 over the block; an all-zero block uses scale 1.

    Args:
        x: (N, d) array.
    Returns:
        float64 array of the same shape.
    """
    raise NotImplementedError("Exercise 7: quantize_dequantize")


# ---------------------------------------------------------------------------
# Exercise 8: the FA3 FP8 accuracy experiment (section 4.3, Table 3)
# ---------------------------------------------------------------------------
def fp8_attention(q, k, v, block_rows: int | None = None, signs=None) -> np.ndarray:
    """Attention with Q, K and V passed through simulated FP8, exact otherwise.

    1. If signs is given, rotate Q and K: Q M and K M (Exercise 6).
    2. Quantize-dequantize Q, K and V (Exercise 7) with block_rows.
    3. Return softmax(Q K^T / sqrt(d)) V, computed in float64.

    Args:
        q: (Nq, d), k and v: (Nk, d).
    Returns:
        (Nq, d) float64.
    """
    raise NotImplementedError("Exercise 8: fp8_attention")


# ---------------------------------------------------------------------------
# Exercise 9: FlashAttention-2 forward, with GQA, windows and FA4's lazy rescaling
# ---------------------------------------------------------------------------
def flash_forward(q, k, v, causal: bool = False, window_left: int | None = None,
                  block_q: int = 32, block_k: int = 32, rescale_threshold: float = 0.0,
                  matmul=np.matmul):
    """Tiled attention forward (FlashAttention-2, Algorithm 1), in exp2 arithmetic.

    For each query head and each block of block_q query rows, loop over blocks
    of block_k keys keeping a running max m, a running sum l and an
    unnormalized accumulator; divide by l once at the end (FA2 section 3.1.1).
    Never form an (Nq, Nk) array.

    - Work in log2 units: S2 = (Q K^T) * log2(e) / sqrt(d), and use np.exp2.
    - Masking: skip tiles the mask hides entirely; apply the mask only to tiles
      it hides partly. Rows that see no key at all get o = 0 and lse = -inf.
    - Lazy rescaling (FA4 section 3.1.4): move a row's max only when the new
      block max exceeds it by more than rescale_threshold (log2 units);
      otherwise keep the old max and use it for this block's exponentials.
      0 gives the usual FA2 update. The result is exact either way.
    - Every tile product must go through `matmul`: first the Q-tile with the
      transposed K-tile, then P with the V-tile (2 calls per visited tile).

    Args:
        q: (Hq, Nq, d); k, v: (Hkv, Nk, d) with Hq % Hkv == 0.
        window_left: None for no window, else w >= 0 (see the module docstring).
    Returns:
        o: (Hq, Nq, d) float64.
        lse: (Hq, Nq) natural-log logsumexp of the scaled scores Q K^T / sqrt(d).
        stats: dict with "tiles" (tiles visited), "masked_tiles" (visited tiles
            that needed a mask) and "rescales" (row updates where the max moved
            while the accumulator was already non-empty).
    Paper: papers/flashattention-2.md
    """
    raise NotImplementedError("Exercise 9: flash_forward")


# ---------------------------------------------------------------------------
# Exercise 10 (hard): deterministic two-pass backward
# ---------------------------------------------------------------------------
def flash_backward(q, k, v, o, do, lse, causal: bool = False, window_left: int | None = None,
                   block_q: int = 32, block_k: int = 32, matmul=np.matmul):
    """FlashAttention backward without atomics: one pass for dK and dV, one for dQ.

    Preprocess: D_i = rowsum(dO_i * O_i). Rebuild P_ij = exp(S_ij - L_i) from
    the saved logsumexp L, then
        dV = P^T dO,  dP = dO V^T,  dS = P * (dP - D),  dQ = dS K / sqrt(d),  dK = dS^T Q / sqrt(d).
    Pass 1 loops over key blocks outside and query blocks inside, so each key
    block owns its dK and dV rows; with GQA it also sums over the query heads
    that share its K/V head. Pass 2 loops over query blocks outside and owns dQ.
    No output row is written by two loops, so the result is deterministic.

    Skip fully masked tiles exactly as in Exercise 9. Rows with lse = -inf (no
    visible key) get zero gradients, not NaN. Never form an (Nq, Nk) array.
    Every tile product goes through `matmul`: 4 calls per visited tile in pass 1
    (S, dV, dP, dK) and 3 in pass 2 (S, dP, dQ).

    Args:
        q, o, do: (Hq, Nq, d); k, v: (Hkv, Nk, d); lse: (Hq, Nq) from flash_forward.
    Returns:
        dq (Hq, Nq, d), dk and dv (Hkv, Nk, d), float64.
    Paper: papers/flashattention-2.md
    """
    raise NotImplementedError("Exercise 10: flash_backward")
