"""Hardware exam (HW), Part B: reference solutions (Weeks H1-H8).

This is the answer key for exams/hw/exam.py. Every function keeps the stub's docstring and
adds a solution with the key lines commented. Grade a sitting with

    ML_SOLUTIONS=1 python -m pytest exams/hw -q      # this file: every test passes
    python exams/hw/test_exam.py                      # your file: the weighted Part B score
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Problem B1 (16 points): what a strided view costs a warp
# ---------------------------------------------------------------------------
def view_load_sectors(
    shape: Sequence[int],
    strides: Sequence[int],
    offset: int = 0,
    itemsize: int = 4,
    base_addr: int = 0,
    warp: int = 32,
    sector: int = 32,
) -> dict:
    """Global-memory sectors that a one-thread-per-element kernel needs to read a strided view.

    The view is described like a needle NDArray (Week H3): `shape`, `strides` and `offset`
    are in ELEMENTS, and element idx = (i_0, ..., i_{D-1}) lives at storage index
    offset + sum_d i_d * strides[d]. Strides may be zero (broadcast) or negative (flip).

    The kernel launches one thread per element of the view: thread t reads the element at
    row-major position t of the view (t = 0 .. numel - 1, i.e. np.unravel_index(t, shape)).
    Threads t = w*warp .. w*warp + warp - 1 form warp w; the last warp may be partial.
    Thread t reads the byte range [a_t, a_t + itemsize) with

        a_t = base_addr + itemsize * (storage index of its element).

    Memory is served in aligned `sector`-byte sectors (Week H4): a byte range touches every
    sector from a_t // sector to (a_t + itemsize - 1) // sector, so a misaligned or wide
    element can touch several. A warp costs the number of DISTINCT sectors its lanes touch
    (lanes that touch the same sector share it).

    Args:
        shape, strides: equal-length sequences of ints (shape entries >= 0). A 0-d view
            (shape == ()) has one element.
        offset: storage offset in elements. itemsize: bytes per element (>= 1).
        base_addr: byte address of storage index 0 (>= 0; need not be aligned).
        warp: threads per warp (>= 1). sector: bytes per sector (>= 1).
    Returns:
        dict with
          "warps":           number of warps launched (ceil(numel / warp)),
          "sectors":         total sectors over all warps (sum of the per-warp counts),
          "worst_warp":      the largest per-warp sector count (0 if numel == 0),
          "requested_bytes": sum over warps of itemsize * (number of distinct element
                             addresses in that warp); a broadcast element counts once per
                             warp,
          "efficiency":      requested_bytes / (sector * sectors), a float; 1.0 if numel == 0.
        All counts are Python ints.
    Raises:
        ValueError if len(shape) != len(strides), any shape entry < 0, itemsize, warp or
        sector < 1, base_addr < 0, or any element address of a non-empty view is negative.
    Constraints:
        Vectorize over elements with NumPy (index arithmetic on whole arrays, np.unique on
        combined keys). No Python loop over elements or over warps.
    """
    shape, strides = tuple(int(s) for s in shape), tuple(int(s) for s in strides)
    if len(shape) != len(strides) or any(s < 0 for s in shape):
        raise ValueError("shape and strides must have the same length, shape entries >= 0")
    if itemsize < 1 or warp < 1 or sector < 1 or base_addr < 0:
        raise ValueError("itemsize, warp and sector must be >= 1 and base_addr >= 0")
    numel = math.prod(shape)
    if numel == 0:
        return {"warps": 0, "sectors": 0, "worst_warp": 0, "requested_bytes": 0, "efficiency": 1.0}

    # storage index of every element in row-major view order: an outer sum of i_d * stride_d
    storage = np.full(shape, offset, dtype=np.int64)
    for d, (n, s) in enumerate(zip(shape, strides)):        # loop over dimensions only
        view = [1] * len(shape)
        view[d] = n
        storage = storage + (np.arange(n, dtype=np.int64) * s).reshape(view)
    addr = base_addr + itemsize * storage.ravel()
    if addr.min() < 0:
        raise ValueError("the view addresses a negative byte address")
    wid = np.arange(numel, dtype=np.int64) // warp           # warp id of every thread

    # every (warp, sector) pair touched: an element spans first..last sector, at most `span`
    first, last = addr // sector, (addr + itemsize - 1) // sector
    span = int((last - first).max()) + 1
    sec = first[:, None] + np.arange(span)[None, :]          # (numel, span) candidate sectors
    valid = sec <= last[:, None]
    w2 = np.broadcast_to(wid[:, None], sec.shape)[valid]
    pairs = np.unique(np.stack([w2, sec[valid]], axis=1), axis=0)   # distinct per warp
    per_warp = np.bincount(pairs[:, 0], minlength=int(wid[-1]) + 1)

    # distinct addresses per warp: element ranges are equal or disjoint (addresses differ by
    # multiples of itemsize), so distinct bytes = itemsize * distinct addresses
    n_addr = len(np.unique(np.stack([wid, addr], axis=1), axis=0))
    sectors = int(per_warp.sum())
    requested = int(itemsize * n_addr)
    return {
        "warps": int(wid[-1]) + 1,
        "sectors": sectors,
        "worst_warp": int(per_warp.max()),
        "requested_bytes": requested,
        "efficiency": requested / (sector * sectors),
    }


# ---------------------------------------------------------------------------
# Problem B2 (18 points): launch order and an LRU cache
# ---------------------------------------------------------------------------
def lru_tile_misses(
    num_pid_m: int,
    num_pid_n: int,
    num_k: int,
    capacity: int,
    order: str = "row",
    group_size_m: int = 8,
) -> dict:
    """Cache misses of a tiled GEMM's block reads under a launch order and an LRU cache.

    The output C (M x N) is cut into num_pid_m x num_pid_n tiles, one program per tile;
    A is cut into blocks A(pm, k) and B into blocks B(k, pn), k = 0 .. num_k - 1, all the
    same size. Programs pid = 0, 1, ..., num_pid_m * num_pid_n - 1 run ONE AT A TIME, in pid
    order. Program pid computes tile (pid_m, pid_n), given by `order`:

      "row":     pid_m = pid // num_pid_n,  pid_n = pid % num_pid_n.
      "grouped": Triton's L2-friendly order (Week H6):
                   num_pid_in_group = group_size_m * num_pid_n
                   group_id     = pid // num_pid_in_group
                   first_pid_m  = group_id * group_size_m
                   gsm          = min(num_pid_m - first_pid_m, group_size_m)
                   pid_m = first_pid_m + (pid % num_pid_in_group) % gsm
                   pid_n = (pid % num_pid_in_group) // gsm

    Program (pid_m, pid_n) reads, for k = 0, 1, ..., num_k - 1 in order, block A(pid_m, k)
    and then block B(k, pid_n). The blocks pass through one fully associative cache that
    holds `capacity` blocks (A and B blocks alike) with LRU replacement:
      * a read of a cached block is a hit and makes it the most recently used;
      * a read of an uncached block is a miss; the block is inserted as the most recently
        used, after evicting the least recently used block if the cache is full;
      * with capacity == 0 every read is a miss.

    Args:
        num_pid_m, num_pid_n, num_k: ints >= 1. capacity: int >= 0.
        order: "row" or "grouped". group_size_m: int >= 1 (used by "grouped" only).
    Returns:
        dict with "misses" (int), "accesses" (int, = 2 * num_pid_m * num_pid_n * num_k),
        "hit_rate" (float, 1 - misses / accesses) and "order" (list of (pid_m, pid_n)
        tuples of ints, in execution order).
    Raises:
        ValueError for num_pid_m, num_pid_n, num_k or group_size_m < 1, capacity < 0, or an
        unknown order.
    """
    from collections import OrderedDict

    if min(num_pid_m, num_pid_n, num_k, group_size_m) < 1 or capacity < 0:
        raise ValueError("sizes and group_size_m must be >= 1 and capacity >= 0")
    if order not in ("row", "grouped"):
        raise ValueError(f"unknown order {order!r}")
    tiles = []
    for pid in range(num_pid_m * num_pid_n):
        if order == "row":
            tiles.append((pid // num_pid_n, pid % num_pid_n))
        else:
            in_group = group_size_m * num_pid_n
            first = (pid // in_group) * group_size_m
            gsm = min(num_pid_m - first, group_size_m)          # the last group may be short
            tiles.append((first + (pid % in_group) % gsm, (pid % in_group) // gsm))

    cache: OrderedDict = OrderedDict()                         # key order = recency, LRU first
    misses = 0
    for pm, pn in tiles:
        for k in range(num_k):
            for key in (("A", pm, k), ("B", k, pn)):
                if key in cache:
                    cache.move_to_end(key)                     # hit: now most recently used
                    continue
                misses += 1
                if capacity == 0:
                    continue
                if len(cache) >= capacity:
                    cache.popitem(last=False)                  # evict the least recently used
                cache[key] = True
    accesses = 2 * num_pid_m * num_pid_n * num_k
    return {"misses": misses, "accesses": accesses, "hit_rate": 1 - misses / accesses,
            "order": tiles}


# ---------------------------------------------------------------------------
# Problem B3 (24 points): split-KV decode attention, forward and backward
# ---------------------------------------------------------------------------
def split_kv_decode(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    n_splits: int,
    mask: np.ndarray | None = None,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode attention (one query per sequence) with the keys split into chunks, as
    flash-decoding does, merged with the online-softmax rule (Weeks H4 and H6).

    Scores s[b, h, j] = scale * q[b, h] . k[b, h, j], with scale = 1/sqrt(d) by default.
    Key j of sequence b takes part only where mask[b, j] is True (all keys if mask is None).

    Algorithm (this is the specification, not a hint):
      1. Split the key positions 0 .. N-1 into n_splits contiguous chunks with
         np.array_split(np.arange(N), n_splits). Chunks may be empty (n_splits > N).
      2. For every chunk compute, for every (b, h), the partial state
             m = max of the valid scores in the chunk          (-inf if there are none)
             l = sum_j exp(s_j - m) over the valid keys          (0 if there are none)
             a = sum_j exp(s_j - m) * v[b, h, j] over the valid keys   (zeros if none)
      3. Merge the partial states left to right with
             m = max(m1, m2),  l = l1 e^(m1 - m) + l2 e^(m2 - m),  a = a1 e^(m1 - m) + a2 e^(m2 - m)
         where (-inf, 0, 0) is the identity: merging it must never produce a NaN.
      4. o = a / l and lse = m + log(l). A (b, h) with no valid key at all gets o = 0 and
         lse = -inf.

    Args:
        q: (B, H, d) float32 or float64. k: (B, H, N, d). v: (B, H, N, dv), same dtype.
        n_splits: int >= 1. mask: None or a (B, N) bool array. scale: float or None.
    Returns:
        (o, lse): o of shape (B, H, dv) and lse of shape (B, H), both in q's dtype.
    Raises:
        ValueError if n_splits < 1.
    Constraints:
        Compute in float64 internally. Never exponentiate a score that has not had its
        chunk's running max subtracted (scores of size 1e4 must work). A Python loop over
        chunks is fine; vectorize over batch, heads and keys. No NaN may reach the outputs.
    """
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    dtype = q.dtype
    q64, k64, v64 = (np.asarray(t, dtype=np.float64) for t in (q, k, v))
    B, H, N, d = k64.shape
    scale = 1.0 / math.sqrt(d) if scale is None else float(scale)
    s = scale * np.einsum("bhd,bhnd->bhn", q64, k64)
    valid = np.ones((B, N), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    s = np.where(valid[:, None, :], s, -np.inf)               # masked keys never count

    m = np.full((B, H), -np.inf)                                # the identity state
    l = np.zeros((B, H))
    a = np.zeros((B, H, v64.shape[-1]))
    for idx in np.array_split(np.arange(N), n_splits):
        sc = s[:, :, idx]
        mc = sc.max(axis=-1, initial=-np.inf)                   # -inf for empty/masked chunks
        safe = np.where(np.isfinite(mc), mc, 0.0)               # subtracting -inf would give NaN
        p = np.exp(sc - safe[..., None])                        # exp(-inf) = 0 for masked keys
        lc, ac = p.sum(-1), np.einsum("bhn,bhne->bhe", p, v64[:, :, idx])
        m_new = np.maximum(m, mc)
        ref = np.where(np.isfinite(m_new), m_new, 0.0)
        f_old, f_new = np.exp(m - ref), np.exp(mc - ref)        # e^(-inf - 0) = 0: no NaN
        l = l * f_old + lc * f_new
        a = a * f_old[..., None] + ac * f_new[..., None]
        m = m_new
    empty = l == 0
    o = np.where(empty[..., None], 0.0, a / np.where(empty, 1.0, l)[..., None])
    with np.errstate(divide="ignore"):
        lse = np.where(empty, -np.inf, m + np.log(np.where(empty, 1.0, l)))
    return o.astype(dtype), lse.astype(dtype)


def decode_attention_backward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    o: np.ndarray,
    lse: np.ndarray,
    do: np.ndarray,
    mask: np.ndarray | None = None,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backward of split_kv_decode, rebuilt from o and lse only (FlashAttention-2 style).

    With s and the mask as in split_kv_decode and dO = do:
        P[b, h, j]  = exp(s[b, h, j] - lse[b, h])   for valid keys, 0 for masked keys and
                      for every key of a (b, h) whose lse is -inf
        D[b, h]     = sum_e dO[b, h, e] * o[b, h, e]
        dV[b,h,j]   = P[b,h,j] * dO[b,h]
        dP[b,h,j]   = dO[b,h] . v[b,h,j]
        dS[b,h,j]   = P[b,h,j] * (dP[b,h,j] - D[b,h])
        dQ[b,h]     = scale * sum_j dS[b,h,j] * k[b,h,j]
        dK[b,h,j]   = scale * dS[b,h,j] * q[b,h]

    Args:
        q, k, v, mask, scale: as in split_kv_decode. o (B, H, dv) and lse (B, H): its outputs.
        do: (B, H, dv), the gradient of the loss with respect to o.
    Returns:
        (dq, dk, dv) with the shapes of q, k and v, in q's dtype, with no NaN anywhere.
    Constraints:
        Do not recompute a softmax max or normalizer: P comes from lse. Compute in float64.
    """
    dtype = q.dtype
    q64, k64, v64, o64, lse64, do64 = (np.asarray(t, dtype=np.float64) for t in (q, k, v, o, lse, do))
    B, H, N, d = k64.shape
    scale = 1.0 / math.sqrt(d) if scale is None else float(scale)
    valid = np.ones((B, N), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    s = scale * np.einsum("bhd,bhnd->bhn", q64, k64)
    live = valid[:, None, :] & np.isfinite(lse64)[..., None]
    P = np.where(live, np.exp(np.where(live, s - lse64[..., None], 0.0)), 0.0)   # from L alone
    D = (do64 * o64).sum(-1)                                    # rowsum(dO * O) = rowsum(P * dP)
    dv = P[..., None] * do64[:, :, None, :]
    dP = np.einsum("bhe,bhne->bhn", do64, v64)
    dS = P * (dP - D[..., None])                                # the softmax VJP
    dq = scale * np.einsum("bhn,bhnd->bhd", dS, k64)
    dk = scale * dS[..., None] * q64[:, :, None, :]
    return dq.astype(dtype), dk.astype(dtype), dv.astype(dtype)


# ---------------------------------------------------------------------------
# Problem B4 (22 points): a two-level all-reduce, message by message
# ---------------------------------------------------------------------------
def hierarchical_allreduce(
    bufs: Sequence[np.ndarray],
    gpus_per_node: int,
    alpha_intra: float = 0.0,
    beta_intra: float = 0.0,
    alpha_inter: float = 0.0,
    beta_inter: float = 0.0,
) -> tuple[list[np.ndarray], dict]:
    """Simulate the two-level all-reduce of Week H8 (notes §2) on in-memory buffers.

    There are p = len(bufs) ranks on n_nodes = p // g nodes of g = gpus_per_node GPUs.
    Rank r is local rank r % g on node r // g. Every buffer is a 1-D array of the same
    length n and dtype. A "ring over q ranks" below means: the ranks are numbered
    0 .. q-1 in the order given, rank i sends only to rank (i + 1) % q, and in every step
    all ranks send at once using the values they held BEFORE the step.

      Phase 1, intra-node reduce-scatter. Split 0..n-1 into g chunks with
        np.array_split(np.arange(n), g). On each node, a ring over its local ranks
        0 .. g-1: in step s = 0 .. g-2, local rank j sends chunk (j - s) mod g and the
        receiver ADDS it into its copy. Afterwards local rank j holds the node's sum of
        chunk c_j = (j + 1) mod g.
      Phase 2, inter-node all-reduce, one ring per rail. For each local rank j, the ranks
        j, g + j, 2g + j, ... (node order) all-reduce chunk c_j: split it into n_nodes
        sub-chunks with np.array_split; reduce-scatter in n_nodes - 1 steps (node i sends
        sub-chunk (i - s) mod n_nodes, the receiver adds), then all-gather in n_nodes - 1
        steps (node i sends sub-chunk (i + 1 - s) mod n_nodes, the receiver overwrites).
      Phase 3, intra-node all-gather. On each node, in step s = 0 .. g-2, local rank j
        sends chunk (j + 1 - s) mod g and the receiver overwrites its copy.

    Cost (alpha-beta model): every step of a phase costs alpha + beta * (the largest
    message, in bytes, that any rank sends in that step), with the intra-node constants for
    phases 1 and 3 and the inter-node constants for phase 2 (all rails run in parallel, so
    a phase-2 step costs the largest message over all rails). Phases run one after another;
    a phase with zero steps costs nothing.

    Args:
        bufs: p >= 1 one-dimensional arrays, all of the same length and dtype (int or float).
        gpus_per_node: g >= 1 with p % g == 0.
        alpha_*: seconds per message. beta_*: seconds per byte.
    Returns:
        (outs, stats): outs is a list of p NEW arrays, each the elementwise sum of all
        buffers in the input dtype, and all p of them bitwise identical. stats is a dict:
          "bytes_intra": (p,) int64 array, bytes each rank sent in phases 1 and 3;
          "bytes_inter": (p,) int64 array, bytes each rank sent in phase 2;
          "time": float, total seconds under the cost model.
    Raises:
        ValueError if bufs is empty, g < 1, p % g != 0, or the buffers differ in length,
        dtype or are not 1-D.
    Constraints:
        Simulate the messages: no np.sum over the stack of buffers. The inputs must not be
        modified.
    """
    p, g = len(bufs), gpus_per_node
    if p == 0 or g < 1 or p % g:
        raise ValueError("need p >= 1 buffers and gpus_per_node dividing p")
    if any(b.ndim != 1 or b.shape != bufs[0].shape or b.dtype != bufs[0].dtype for b in bufs):
        raise ValueError("buffers must be 1-D with the same length and dtype")
    n_nodes, n, item = p // g, bufs[0].shape[0], bufs[0].itemsize
    x = [b.copy() for b in bufs]                               # never touch the inputs
    b_intra, b_inter = np.zeros(p, dtype=np.int64), np.zeros(p, dtype=np.int64)
    time = 0.0

    def ring_step(ranks, pieces, reduce, start, s, counter):
        """Step s of a ring over `ranks`: rank i sends pieces[(i + start - s) % q].
        Returns the largest message of the step, in bytes."""
        q = len(ranks)
        msgs = []                                                # snapshot: send OLD values
        for i, r in enumerate(ranks):
            idx = pieces[(i + start - s) % q]
            msgs.append((ranks[(i + 1) % q], idx, x[r][idx].copy()))
            counter[r] += len(idx) * item
        for dst, idx, val in msgs:
            if reduce:
                x[dst][idx] += val                               # reduce-scatter: add
            else:
                x[dst][idx] = val                                # all-gather: overwrite
        return max(len(idx) for _, idx, _ in msgs) * item

    chunks = np.array_split(np.arange(n), g)
    nodes = [list(range(nd * g, nd * g + g)) for nd in range(n_nodes)]
    # rail j owns chunk c_j = (j + 1) % g after phase 1; split it into n_nodes sub-chunks
    rails = []
    for j in range(g):
        c = chunks[(j + 1) % g]
        rails.append((list(range(j, p, g)), [c[i] for i in np.array_split(np.arange(len(c)), n_nodes)]))

    for s in range(g - 1):                                       # phase 1, all nodes at once
        big = max(ring_step(nd, chunks, True, 0, s, b_intra) for nd in nodes)
        time += alpha_intra + beta_intra * big
    for start, reduce in ((0, True), (1, False)):                # phase 2: RS then AG per rail
        for s in range(n_nodes - 1):
            big = max(ring_step(rail, sub, reduce, start, s, b_inter) for rail, sub in rails)
            time += alpha_inter + beta_inter * big               # rails run in parallel
    for s in range(g - 1):                                       # phase 3: all-gather in nodes
        big = max(ring_step(nd, chunks, False, 1, s, b_intra) for nd in nodes)
        time += alpha_intra + beta_intra * big
    return x, {"bytes_intra": b_intra, "bytes_inter": b_inter, "time": float(time)}


# ---------------------------------------------------------------------------
# Problem B5 (20 points): plan a decode fleet
# ---------------------------------------------------------------------------
def best_decode_plan(
    model: dict,
    chip: dict,
    n_chips: int,
    context: int,
    slo_s: float,
    tp_options: Sequence[int] | None = None,
) -> dict | None:
    """Choose the tensor-parallel degree and batch that maximize decode throughput under a
    per-step latency SLO (Weeks H1 and H8).

    model keys: params, n_layers, d_model, n_kv_heads, head_dim, weight_bytes (bytes per
                parameter), kv_bytes (bytes per cached K or V element).
    chip keys:  hbm_bytes (usable per chip), hbm_bw (B/s), flops (FLOP/s), link_bw (B/s per
                direction for the all-reduce), ar_alpha (s, latency of one all-reduce).

    For each candidate tp (default: every power of two 1, 2, 4, ... that is <= n_chips and
    divides n_chips; otherwise the given tp_options, each 1 <= tp <= n_chips):
      replicas  = n_chips // tp   (the chips that are left over stay idle)
      w         = params * weight_bytes / tp                          bytes of weights per chip
      kv_heads  = ceil(n_kv_heads / tp)   (at least one whole KV head per chip, so the KV
                                           cache is replicated once tp > n_kv_heads)
      kv_tok    = 2 * n_layers * kv_heads * head_dim * kv_bytes       KV bytes per token per chip
      b_mem     = floor((hbm_bytes - w) / (context * kv_tok)), or 0 if the weights don't fit
      step(b)   = max((w + b * context * kv_tok) / hbm_bw, 2 * params * b / (tp * flops))
                  + t_comm(b)
      t_comm(b) = 0 if tp == 1, else 2 * n_layers * (ar_alpha
                  + 2 * (tp - 1) / tp * b * d_model * 2 / link_bw)   (bf16 activations,
                  two all-reduces per layer, not overlapped)
      batch     = the LARGEST integer b with 1 <= b <= b_mem and step(b) <= slo_s; the
                  candidate is infeasible if there is none.
      tokens_per_s = replicas * batch / step(batch)

    Returns:
        None if no candidate is feasible. Otherwise the feasible candidate with the largest
        tokens_per_s (if two are within a relative 1e-12, the smaller tp), as a dict:
          "tp", "replicas", "batch" (ints), "step_s", "tokens_per_s" (floats) and
          "kv_replication" (float, max(1, tp / n_kv_heads)).
    Raises:
        ValueError if n_chips < 1, context < 1, slo_s <= 0, or a tp option is outside
        [1, n_chips].
    Constraints:
        step(b) is nondecreasing in b: find the batch by bisection (or a closed form), not
        by trying every b. b_mem can be in the millions.
    """
    if n_chips < 1 or context < 1 or slo_s <= 0:
        raise ValueError("n_chips and context must be >= 1 and slo_s > 0")
    if tp_options is None:
        tp_options = [1 << i for i in range(n_chips.bit_length()) if n_chips % (1 << i) == 0]
    if any(t < 1 or t > n_chips for t in tp_options):
        raise ValueError("tp options must lie in [1, n_chips]")
    P, L, dm = model["params"], model["n_layers"], model["d_model"]
    best = None
    for tp in tp_options:
        w = P * model["weight_bytes"] / tp
        kv_heads = math.ceil(model["n_kv_heads"] / tp)          # replication beyond n_kv_heads
        kv_tok = 2 * L * kv_heads * model["head_dim"] * model["kv_bytes"]
        b_mem = max(0, math.floor((chip["hbm_bytes"] - w) / (context * kv_tok)))

        def step(b):
            t_mem = (w + b * context * kv_tok) / chip["hbm_bw"]
            t_comp = 2 * P * b / (tp * chip["flops"])
            t_comm = 0.0 if tp == 1 else 2 * L * (chip["ar_alpha"] + 2 * (tp - 1) / tp * b * dm * 2 / chip["link_bw"])
            return max(t_mem, t_comp) + t_comm

        if b_mem < 1 or step(1) > slo_s:
            continue
        lo, hi = 1, b_mem                                       # invariant: step(lo) <= slo
        while lo < hi:                                          # bisection on a monotone step
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if step(mid) <= slo_s else (lo, mid - 1)
        t = step(lo)
        cand = {"tp": tp, "replicas": n_chips // tp, "batch": lo, "step_s": t,
                "tokens_per_s": (n_chips // tp) * lo / t,
                "kv_replication": max(1.0, tp / model["n_kv_heads"])}
        if best is None:
            best = cand
            continue
        better = cand["tokens_per_s"] > best["tokens_per_s"] * (1 + 1e-12)
        tie = abs(cand["tokens_per_s"] - best["tokens_per_s"]) <= 1e-12 * best["tokens_per_s"]
        if better or (tie and tp < best["tp"]):
            best = cand
    return best
