"""Week H6 exercises: Triton and FlashAttention in depth (reference solutions).

Everything runs on the CPU in NumPy. The two hard exercises (9 and 10) are a
CPU reference for the kernels you write in Triton in the build: same tiles,
same loops, same statistics, so you can test the algorithm before you fight
the compiler.

Conventions used throughout:
    q: (Hq, Nq, d), k and v: (Hkv, Nk, d), with Hq a multiple of Hkv (GQA).
    Query head h reads key/value head h // (Hq // Hkv).
    Causal masks are aligned to the bottom-right corner: query i sees key j
    when j <= i + Nk - Nq. A left window w also requires j >= i + Nk - Nq - w.
"""
from __future__ import annotations

import heapq
import math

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
    head, so 4 * batch * heads * Nq * Nk * d. Causal halves it. The backward has
    5 matmuls (recompute S, dV, dP, dQ, dK), so it is 2.5x the forward.

    Args:
        mode: "fwd", "bwd" or "fwd_bwd".
    Returns:
        FLOPs as a float.
    """
    factor = {"fwd": 1.0, "bwd": 2.5, "fwd_bwd": 3.5}[mode]
    flops = 4.0 * batch * heads * seqlen_q * seqlen_k * head_dim
    if causal:
        flops *= 0.5      # the convention: half the score matrix is masked
    return flops * factor


# ---------------------------------------------------------------------------
# Exercise 2: KernelBench's fast_p
# ---------------------------------------------------------------------------
def fast_p(correct, t_ref, t_kernel, p: float) -> float:
    """Fraction of problems whose kernel is correct AND faster than p times the reference.

    fast_p = (1/N) * sum_i 1(correct_i and speedup_i > p), speedup_i = t_ref_i / t_kernel_i
    (KernelBench, section 3). fast_0 is the plain correctness rate. A kernel that
    failed to compile has t_kernel = nan and never counts.

    Args:
        correct: (N,) bools. t_ref, t_kernel: (N,) run times of the PyTorch
        reference and of the generated kernel, in the same units.
    """
    correct = np.asarray(correct, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        speedup = np.asarray(t_ref, dtype=float) / np.asarray(t_kernel, dtype=float)
    fast = correct & (speedup > p)          # strict: equal speed is not "faster than p"
    return float(fast.mean())


# ---------------------------------------------------------------------------
# Exercise 3: the grouped ("super-grouping") launch order of the Triton matmul tutorial
# ---------------------------------------------------------------------------
def grouped_pid_to_tile(pid, num_pid_m: int, num_pid_n: int, group_size_m: int):
    """Map program ids to output tiles (pid_m, pid_n) in grouped order.

    Programs walk down GROUP_SIZE_M tile-rows before moving one tile-column
    right, so programs that run at the same time share A and B blocks in L2.
    The last group may be shorter than GROUP_SIZE_M.

    Args:
        pid: int or integer array of program ids in [0, num_pid_m * num_pid_n).
    Returns:
        (pid_m, pid_n), same shape as pid.
    """
    pid = np.asarray(pid)
    num_pid_in_group = group_size_m * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * group_size_m
    group_size = np.minimum(num_pid_m - first_pid_m, group_size_m)   # short last group
    pid_m = first_pid_m + (pid % num_pid_in_group) % group_size
    pid_n = (pid % num_pid_in_group) // group_size
    return pid_m, pid_n


def blocks_loaded(pids, num_pid_m: int, num_pid_n: int, num_k_blocks: int, group_size_m: int) -> int:
    """Distinct input blocks the programs `pids` read from A and B together.

    Each tile-row of A is num_k_blocks blocks, each tile-column of B too.
    Programs that share a row (or column) share those blocks.
    """
    pm, pn = grouped_pid_to_tile(np.asarray(pids), num_pid_m, num_pid_n, group_size_m)
    return int((np.unique(pm).size + np.unique(pn).size) * num_k_blocks)


# ---------------------------------------------------------------------------
# Exercise 4: scheduling causal work tiles (FlashAttention-4, section 3.3)
# ---------------------------------------------------------------------------
def causal_tile_costs(n_mblocks: int, n_heads: int) -> np.ndarray:
    """Cost of every (head, query block) work tile of a square causal attention.

    With equal query and key block sizes, query block i visits i + 1 key
    blocks. Returned in launch order: head-major, query blocks ascending.
    """
    return np.tile(np.arange(1, n_mblocks + 1, dtype=np.int64), n_heads)


def list_schedule(costs, num_workers: int, policy: str = "in_order"):
    """Greedy list scheduling: hand each job to the worker that frees up first.

    policy "in_order" takes jobs in the given order; "lpt" takes them longest
    first (stable for ties). Ties between free workers go to the lowest index.

    Returns:
        (makespan, worker) where worker[j] is the worker that ran job j.
    """
    costs = np.asarray(costs)
    if policy == "lpt":
        order = np.argsort(-costs, kind="stable")
    elif policy == "in_order":
        order = np.arange(costs.size)
    else:
        raise ValueError(policy)
    heap = [(0, w) for w in range(num_workers)]     # (time it becomes free, worker)
    worker = np.empty(costs.size, dtype=np.int64)
    for j in order:
        t, w = heapq.heappop(heap)
        worker[j] = w
        heapq.heappush(heap, (t + costs[j], w))
    return max(t for t, _ in heap), worker


# ---------------------------------------------------------------------------
# Exercise 5: exp2 without the special-function unit (FlashAttention-4, section 3.1.3)
# ---------------------------------------------------------------------------
def fit_exp2_poly(degree: int, iters: int = 200) -> np.ndarray:
    """Coefficients p_0..p_degree of the minimax polynomial for 2^f on [0, 1).

    p_0 is fixed to 1 so that p(0) = 2^0 exactly (eq. 5). The rest minimize the
    *maximum* relative error |p(f) / 2^f - 1|, found with Lawson's algorithm:
    weighted least squares, re-weighting each grid point by its current error so
    the worst points pull harder, until the error ripples evenly.
    """
    f = np.linspace(0.0, 1.0, 4097)
    target = np.exp2(f)
    # relative error = sum_i p_i f^i / 2^f - (1 - 1/2^f), linear in p_1..p_degree
    a = f[:, None] ** np.arange(1, degree + 1) / target[:, None]
    b = 1.0 - 1.0 / target
    w = np.full(f.size, 1.0 / f.size)
    for _ in range(iters):
        sw = np.sqrt(w)
        rest, *_ = np.linalg.lstsq(a * sw[:, None], b * sw, rcond=None)
        w = w * np.abs(a @ rest - b)          # Lawson update: weight grows where the error is large
        w /= w.sum()
    return np.concatenate([[1.0], rest])


def exp2_poly(x, coeffs) -> np.ndarray:
    """float32 2^x by range reduction plus a polynomial (FA4 eq. 4-5).

    2^x = 2^floor(x) * 2^frac(x). The polynomial gives 2^frac in [1, 2); adding
    floor(x) to the float32 exponent bits multiplies by 2^floor(x) for free.
    Inputs are clamped to x >= -127, so -inf (a masked score) gives exactly 0
    instead of a garbage bit pattern. Accurate for -126 <= x <= 127.

    Returns:
        float32 array, same shape as x.
    """
    x = np.maximum(np.asarray(x, dtype=np.float32), np.float32(-127.0))
    xi = np.floor(x)
    f = x - xi                                    # in [0, 1)
    c = np.asarray(coeffs, dtype=np.float32)
    p = np.full_like(f, c[-1])
    for ci in c[-2::-1]:                          # Horner: one FMA per degree
        p = p * f + ci
    # p is in [1, 2): its exponent field is 127. Shift floor(x) into the exponent.
    bits = p.view(np.int32) + (xi.astype(np.int32) << 23)
    return bits.view(np.float32)


# ---------------------------------------------------------------------------
# Exercise 6: incoherent processing (FlashAttention-3, section 3.3)
# ---------------------------------------------------------------------------
def fwht(x) -> np.ndarray:
    """Normalized fast Walsh-Hadamard transform along the last axis.

    Returns x @ H / sqrt(d) with H the Sylvester Hadamard matrix
    (scipy.linalg.hadamard), in O(d log d) per row and without forming H.
    d must be a power of two.
    """
    x = np.array(x, dtype=np.float64)            # copy: never modify the caller's array
    d = x.shape[-1]
    if d < 1 or d & (d - 1):
        raise ValueError(f"last dimension must be a power of two, got {d}")
    lead = x.shape[:-1]
    h = 1
    while h < d:
        y = x.reshape(*lead, d // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        x = np.stack([a + b, a - b], axis=-2).reshape(*lead, d)   # one butterfly stage
        h *= 2
    return x / math.sqrt(d)


def incoherent_rotate(x, signs) -> np.ndarray:
    """x @ M with M = diag(signs) H / sqrt(d), a random orthogonal matrix.

    Applied to both Q and K it leaves Q K^T unchanged (M M^T = I) but spreads
    each outlier over all d coordinates before quantization.
    """
    return fwht(np.asarray(x, dtype=np.float64) * np.asarray(signs, dtype=np.float64))


# ---------------------------------------------------------------------------
# Exercise 7: simulated FP8 (E4M3) and block quantization
# ---------------------------------------------------------------------------
def round_to_e4m3(x) -> np.ndarray:
    """Round to the nearest float8_e4m3fn value, ties to even, saturating at +-448.

    E4M3: 1 sign, 4 exponent (bias 7), 3 mantissa bits. Normal numbers go down
    to 2^-6; below that the spacing stays 2^-9 (subnormals). Returns float64.
    """
    x = np.asarray(x, dtype=np.float64)
    a = np.abs(x)
    _, e = np.frexp(a)                       # a = m * 2^e with m in [0.5, 1)
    e = np.maximum(e - 1, -6)                # binade exponent, floored at the subnormal range
    step = np.ldexp(1.0, e - 3)              # 3 mantissa bits -> 8 steps per binade
    q = np.round(a / step) * step            # np.round is round-half-to-even
    q = np.minimum(q, E4M3_MAX)              # saturate instead of overflowing to NaN
    return np.copysign(q, x)


def quantize_dequantize(x, block_rows: int | None = None) -> np.ndarray:
    """Scale to the E4M3 range, round, and scale back.

    block_rows=None: one scale for the whole tensor (per-tensor scaling).
    block_rows=b: one scale per block of b rows (FA3's block quantization, one
    scale per Br x d tile). scale = amax / 448; an all-zero block uses scale 1.

    Args:
        x: (N, d) array.
    Returns:
        float64 array of the same shape.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    b = n if block_rows is None else block_rows
    out = np.empty_like(x)
    for r0 in range(0, n, b):
        blk = x[r0:r0 + b]
        amax = np.abs(blk).max()
        scale = amax / E4M3_MAX if amax > 0 else 1.0
        out[r0:r0 + b] = round_to_e4m3(blk / scale) * scale
    return out


# ---------------------------------------------------------------------------
# Exercise 8: the FA3 FP8 accuracy experiment (section 4.3, Table 3)
# ---------------------------------------------------------------------------
def fp8_attention(q, k, v, block_rows: int | None = None, signs=None) -> np.ndarray:
    """Attention with Q, K, V passed through simulated FP8, computed exactly otherwise.

    1. If signs is given, rotate Q and K: Q M and K M (Exercise 6).
    2. Quantize-dequantize Q, K and V (Exercise 7) with block_rows.
    3. Return softmax(Q K^T / sqrt(d)) V in float64.

    Args:
        q: (Nq, d), k and v: (Nk, d).
    Returns:
        (Nq, d) float64.
    """
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if signs is not None:
        q, k = incoherent_rotate(q, signs), incoherent_rotate(k, signs)
    q, k, v = (quantize_dequantize(t, block_rows) for t in (q, k, v))
    s = q @ k.T / math.sqrt(q.shape[-1])
    p = np.exp(s - s.max(axis=1, keepdims=True))
    return (p / p.sum(axis=1, keepdims=True)) @ v


# ---------------------------------------------------------------------------
# Shared helpers for Exercises 9 and 10
# ---------------------------------------------------------------------------
def _key_range(rows: np.ndarray, nq: int, nk: int, causal: bool, window_left):
    """Inclusive [lo, hi] key range each query row may see (bottom-right aligned)."""
    off = nk - nq
    hi = rows + off if causal else np.full_like(rows, nk - 1)
    lo = rows + off - window_left if window_left is not None else np.zeros_like(rows)
    return np.maximum(lo, 0), np.minimum(hi, nk - 1)


def _tile_kind(r0, r1, c0, c1, nq, nk, causal, window_left):
    """0: fully masked (skip), 1: partly masked (apply the mask), 2: fully visible."""
    lo, hi = _key_range(np.arange(r0, r1), nq, nk, causal, window_left)
    seen = np.minimum(hi, c1 - 1) - np.maximum(lo, c0) + 1      # visible keys per row
    if (seen <= 0).all():
        return 0
    return 2 if ((lo <= c0) & (hi >= c1 - 1)).all() else 1


def _tile_mask(r0, r1, c0, c1, nq, nk, causal, window_left):
    lo, hi = _key_range(np.arange(r0, r1), nq, nk, causal, window_left)
    cols = np.arange(c0, c1)
    return (cols[None, :] >= lo[:, None]) & (cols[None, :] <= hi[:, None])


# ---------------------------------------------------------------------------
# Exercise 9: FlashAttention-2 forward, with GQA, windows and FA4's lazy rescaling
# ---------------------------------------------------------------------------
def flash_forward(q, k, v, causal: bool = False, window_left: int | None = None,
                  block_q: int = 32, block_k: int = 32, rescale_threshold: float = 0.0,
                  matmul=np.matmul):
    """Tiled attention forward (FlashAttention-2, Algorithm 1), in exp2 arithmetic.

    Scores are computed in log2 units: S2 = (Q K^T) * softmax_scale * log2(e), so
    every exponential is an exp2, as in Triton and FA4. The running max only
    moves when it grows by more than rescale_threshold (log2 units, FA4 section
    3.1.4); 0 gives the usual FA2 update. Tiles that the mask hides entirely are
    skipped; only partly hidden tiles apply the mask.

    Every tile product goes through `matmul` (Q-tile @ K-tile^T, then P @ V-tile).

    Args:
        q: (Hq, Nq, d); k, v: (Hkv, Nk, d) with Hq % Hkv == 0.
    Returns:
        o: (Hq, Nq, d) float64. Rows that see no key are 0.
        lse: (Hq, Nq) natural-log logsumexp of the scaled scores (-inf for empty rows).
        stats: {"tiles": tiles visited, "masked_tiles": tiles that needed a mask,
                "rescales": times an existing accumulator was rescaled}.
    """
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    hq, nq, d = q.shape
    hkv, nk, _ = k.shape
    group = hq // hkv
    qk_scale = LOG2E / math.sqrt(d)
    o = np.zeros((hq, nq, d))
    lse = np.full((hq, nq), -np.inf)
    stats = {"tiles": 0, "masked_tiles": 0, "rescales": 0}
    for h in range(hq):
        hk = h // group                                    # GQA: shared K/V head
        for r0 in range(0, nq, block_q):
            r1 = min(r0 + block_q, nq)
            qb = q[h, r0:r1] * qk_scale                    # fold scale and log2(e) into Q once
            m = np.full(r1 - r0, -np.inf)                  # running max (log2 units)
            l = np.zeros(r1 - r0)                          # running sum, relative to m
            acc = np.zeros((r1 - r0, d))                   # unnormalized output (FA2 tweak 1)
            for c0 in range(0, nk, block_k):
                c1 = min(c0 + block_k, nk)
                kind = _tile_kind(r0, r1, c0, c1, nq, nk, causal, window_left)
                if kind == 0:
                    continue                               # skip: nothing visible
                stats["tiles"] += 1
                s = matmul(qb, k[hk, c0:c1].T)
                if kind == 1:
                    stats["masked_tiles"] += 1
                    s = np.where(_tile_mask(r0, r1, c0, c1, nq, nk, causal, window_left), s, -np.inf)
                m_new = np.maximum(m, s.max(axis=1))
                need = m_new > m + rescale_threshold       # FA4: keep a stale max if close enough
                stats["rescales"] += int((need & np.isfinite(m)).sum())
                m_use = np.where(need, m_new, m)
                with np.errstate(invalid="ignore"):
                    alpha = np.where(need, np.exp2(m - m_use), 1.0)
                m_safe = np.where(np.isfinite(m_use), m_use, 0.0)
                p = np.exp2(s - m_safe[:, None])            # <= 2^threshold, so no overflow
                l = l * alpha + p.sum(axis=1)
                acc = acc * alpha[:, None] + matmul(p, v[hk, c0:c1])
                m = m_use
            seen = l > 0
            o[h, r0:r1][seen] = acc[seen] / l[seen, None]  # normalize once, at the end
            with np.errstate(divide="ignore"):
                lse[h, r0:r1] = np.where(seen, (m + np.log2(np.where(seen, l, 1.0))) * LN2, -np.inf)
    return o, lse, stats


# ---------------------------------------------------------------------------
# Exercise 10 (hard): deterministic two-pass backward
# ---------------------------------------------------------------------------
def flash_backward(q, k, v, o, do, lse, causal: bool = False, window_left: int | None = None,
                   block_q: int = 32, block_k: int = 32, matmul=np.matmul):
    """FlashAttention backward without atomics: one pass for dK/dV, one for dQ.

    Preprocess: D_i = rowsum(dO_i * O_i). Then P_ij = exp(S_ij - L_i) is
    recomputed from the saved logsumexp L (no max, no sum needed), and
        dV = P^T dO,   dP = dO V^T,   dS = P * (dP - D),   dQ = dS K * scale,   dK = dS^T Q * scale.
    Pass 1 loops over key blocks outside and query blocks inside, so each
    program owns its dK and dV rows (and, for GQA, sums over the query heads that
    share the K/V head). Pass 2 loops over query blocks outside and owns dQ.
    No output is written by two programs, so the result is deterministic.

    Every tile product goes through `matmul`: 4 per tile in pass 1, 3 in pass 2.

    Args:
        q, o, do: (Hq, Nq, d); k, v: (Hkv, Nk, d); lse: (Hq, Nq) natural log.
    Returns:
        dq (Hq, Nq, d), dk and dv (Hkv, Nk, d), float64.
    """
    q, k, v, o, do = (np.asarray(t, dtype=np.float64) for t in (q, k, v, o, do))
    hq, nq, d = q.shape
    hkv, nk, _ = k.shape
    group = hq // hkv
    scale = 1.0 / math.sqrt(d)
    lse = np.asarray(lse, dtype=np.float64)
    lse = np.where(np.isfinite(lse), lse, np.inf)          # empty rows: exp(s - inf) = 0
    dvec = (do * o).sum(axis=-1)                           # D = rowsum(dO * O), (Hq, Nq)
    dq = np.zeros_like(q)
    dk = np.zeros_like(k)
    dv = np.zeros_like(v)

    def probs(h, hk, r0, r1, c0, c1, kind):
        s = matmul(q[h, r0:r1], k[hk, c0:c1].T) * scale
        if kind == 1:
            s = np.where(_tile_mask(r0, r1, c0, c1, nq, nk, causal, window_left), s, -np.inf)
        return np.exp(s - lse[h, r0:r1, None])             # normalized P, straight from L

    # Pass 1: key/value blocks outside. This program owns dK[hk, c0:c1] and dV[hk, c0:c1].
    for hk in range(hkv):
        for c0 in range(0, nk, block_k):
            c1 = min(c0 + block_k, nk)
            dk_acc = np.zeros((c1 - c0, d))
            dv_acc = np.zeros((c1 - c0, d))
            for h in range(hk * group, (hk + 1) * group):  # GQA: sum over the group
                for r0 in range(0, nq, block_q):
                    r1 = min(r0 + block_q, nq)
                    kind = _tile_kind(r0, r1, c0, c1, nq, nk, causal, window_left)
                    if kind == 0:
                        continue
                    p = probs(h, hk, r0, r1, c0, c1, kind)
                    dv_acc += matmul(p.T, do[h, r0:r1])
                    dp = matmul(do[h, r0:r1], v[hk, c0:c1].T)
                    ds = p * (dp - dvec[h, r0:r1, None])
                    dk_acc += matmul(ds.T, q[h, r0:r1])
            dk[hk, c0:c1] = dk_acc * scale
            dv[hk, c0:c1] = dv_acc

    # Pass 2: query blocks outside. This program owns dQ[h, r0:r1].
    for h in range(hq):
        hk = h // group
        for r0 in range(0, nq, block_q):
            r1 = min(r0 + block_q, nq)
            dq_acc = np.zeros((r1 - r0, d))
            for c0 in range(0, nk, block_k):
                c1 = min(c0 + block_k, nk)
                kind = _tile_kind(r0, r1, c0, c1, nq, nk, causal, window_left)
                if kind == 0:
                    continue
                p = probs(h, hk, r0, r1, c0, c1, kind)
                dp = matmul(do[h, r0:r1], v[hk, c0:c1].T)
                ds = p * (dp - dvec[h, r0:r1, None])
                dq_acc += matmul(ds, k[hk, c0:c1])
            dq[h, r0:r1] = dq_acc * scale
    return dq, dk, dv
