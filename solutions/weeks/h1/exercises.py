"""Hardware week H1 exercises: rooflines and architecture. REFERENCE SOLUTIONS.

Implement each function, then grade yourself:

    pytest weeks/h1 -q                   # all tests (exercises + debug drills)
    pytest weeks/h1 -k occupancy         # one exercise
    python check.py weeks/h1             # the gate

Rules: stdlib, NumPy and SciPy only. Every quantity is in SI units: FLOPs,
bytes, seconds, FLOP/s and bytes/s (so 3.35 TB/s is 3.35e12, never 3.35 or
3350). Read the docstring first: it states the formula, the units and the
constraints. The exercises get harder as the numbers go up.
Lecture notes: weeks/h1/notes.md. Paper guide: papers/roofline.md.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.optimize import least_squares


# ---------------------------------------------------------------------------
# Exercise 1: the cost of a matmul
# ---------------------------------------------------------------------------
def matmul_cost(
    M: int, K: int, N: int, a_bytes: float = 2, b_bytes: float = 2, out_bytes: float = 2
) -> dict:
    """FLOPs, compulsory memory traffic and arithmetic intensity of C = A @ B.

    A is (M, K) with a_bytes per element, B is (K, N) with b_bytes per element,
    and C is (M, N) with out_bytes per element.

    Returns a dict:
        "flops":     2 * M * K * N (one multiply and one add per term of every dot product)
        "bytes":     a_bytes*M*K + b_bytes*K*N + out_bytes*M*N  (read A and B once, write C once)
        "intensity": flops / bytes, in FLOP/byte (a float)
    Compulsory traffic is a lower bound: a real kernel that re-reads tiles moves more.
    Notes: notes.md §2 (Scaling Book ch. 1, "Matrix multiplication").
    """
    flops = 2 * M * K * N
    nbytes = a_bytes * M * K + b_bytes * K * N + out_bytes * M * N
    return {"flops": flops, "bytes": nbytes, "intensity": flops / nbytes}


# ---------------------------------------------------------------------------
# Exercise 2: the roofline bound (Williams, Waterman & Patterson 2009, §3)
# ---------------------------------------------------------------------------
def roofline_time(flops: float, bytes_moved: float, peak_flops: float, bandwidth: float) -> dict:
    """Time bounds and attainable throughput of one kernel on one machine.

    Args:
        flops: operations the kernel performs (FLOPs).
        bytes_moved: bytes it moves to and from memory (bytes).
        peak_flops: the machine's peak throughput (FLOP/s).
        bandwidth: the machine's memory bandwidth (bytes/s).
    Returns a dict of floats (and one string):
        "t_compute":  flops / peak_flops                       (s)
        "t_memory":   bytes_moved / bandwidth                  (s)
        "t_lower":    max(t_compute, t_memory): perfect overlap of math and data movement
        "t_upper":    t_compute + t_memory: no overlap at all (at most 2x t_lower)
        "intensity":  flops / bytes_moved                      (FLOP/byte)
        "ridge":      peak_flops / bandwidth, the intensity where the two roofs meet
        "attainable": min(peak_flops, intensity * bandwidth)   (FLOP/s), the paper's §3 formula
        "bound":      "compute" if t_compute >= t_memory else "memory"
    Paper: papers/roofline.md (the Attainable GFlops/sec formula, §3).
    """
    t_compute = flops / peak_flops
    t_memory = bytes_moved / bandwidth
    intensity = flops / bytes_moved
    return {
        "t_compute": t_compute,
        "t_memory": t_memory,
        "t_lower": max(t_compute, t_memory),
        "t_upper": t_compute + t_memory,
        "intensity": intensity,
        "ridge": peak_flops / bandwidth,
        "attainable": min(peak_flops, intensity * bandwidth),
        "bound": "compute" if t_compute >= t_memory else "memory",
    }


# ---------------------------------------------------------------------------
# Exercise 3: Little's law (how much data must be in flight)
# ---------------------------------------------------------------------------
def bytes_in_flight(bandwidth: float, latency: float) -> float:
    """Bytes that must be in flight to sustain `bandwidth` when each access takes `latency`.

    Little's law: concurrency = throughput x latency. Units: bytes/s x s = bytes.
    Notes: notes.md §6.
    """
    return bandwidth * latency


def warps_to_saturate(
    bandwidth: float, latency: float, num_sms: int, bytes_per_warp_in_flight: float
) -> int:
    """Smallest number of resident warps per SM that keeps memory busy.

    Every SM must hold its share, bytes_in_flight / num_sms, as outstanding loads.
    One warp contributes `bytes_per_warp_in_flight` (for example 32 threads x one
    16-byte load = 512 bytes, or 4x that with four independent loads per thread).
    Returns an int: ceil(share / bytes_per_warp_in_flight).
    Notes: notes.md §6.
    """
    share = bytes_in_flight(bandwidth, latency) / num_sms
    # The tiny relative slack stops an exact multiple from rounding up through float noise.
    return math.ceil(share / bytes_per_warp_in_flight * (1 - 1e-12))


# ---------------------------------------------------------------------------
# Exercise 4: the critical batch size of a matmul
# ---------------------------------------------------------------------------
def critical_batch(
    peak_flops: float, bandwidth: float, d_in: int, d_out: int, w_bytes: float = 2, a_bytes: float = 2
) -> int | float:
    """Smallest integer batch B at which X (B, d_in) @ W (d_in, d_out) is compute-bound.

    Compute-bound means t_compute >= t_memory with the exact compulsory traffic:
        flops = 2 * B * d_in * d_out
        bytes = w_bytes * d_in * d_out + a_bytes * B * (d_in + d_out)   (read W and X, write Y)
    Returns an int, or math.inf when no batch is ever compute-bound (small layers:
    the activation traffic alone outruns the math).
    For d_in, d_out -> infinity the answer tends to ceil(w_bytes * peak_flops / (2 * bandwidth)):
    about 240 for a TPU v5e and 296 for an H100 in bf16 (Scaling Book ch. 1).
    Notes: notes.md §3.
    """
    def compute_bound(b: int) -> bool:
        flops = 2 * b * d_in * d_out
        nbytes = w_bytes * d_in * d_out + a_bytes * b * (d_in + d_out)
        return flops / peak_flops >= nbytes / bandwidth

    # Solve the linear inequality B * (2 d_in d_out / peak - a (d_in + d_out) / bw) >= w d_in d_out / bw.
    denom = 2 * d_in * d_out / peak_flops - a_bytes * (d_in + d_out) / bandwidth
    if denom <= 0:
        return math.inf
    b = max(1, math.ceil(w_bytes * d_in * d_out / bandwidth / denom))
    # Guard against floating-point rounding at the boundary.
    while not compute_bound(b):
        b += 1
    while b > 1 and compute_bound(b - 1):
        b -= 1
    return b


# ---------------------------------------------------------------------------
# Exercise 5: the decode roofline (KV cache and weight streaming)
# ---------------------------------------------------------------------------
def kv_bytes_per_token(layers: int, kv_heads: int, head_dim: int, elem_bytes: float = 2) -> float:
    """KV-cache bytes per token: 2 (K and V) x layers x kv_heads x head_dim x elem_bytes.

    Use the number of KEY-VALUE heads (8 for Llama-3-8B with grouped-query
    attention), not the number of query heads.
    """
    return 2 * layers * kv_heads * head_dim * elem_bytes


def decode_step(
    n_params: float,
    batch: int,
    context: int,
    kv_bytes_token: float,
    peak_flops: float,
    bandwidth: float,
    weight_bytes: float = 2,
) -> dict:
    """Roofline of one batched decode step: every sequence in the batch emits one token.

    Model (notes.md §5):
        flops = 2 * n_params * batch                 (matmul FLOPs; attention FLOPs ignored)
        bytes = n_params * weight_bytes              (the weights are read ONCE per step,
                                                      shared by the whole batch)
              + batch * context * kv_bytes_token     (each sequence reads its own KV cache)
        t_step = max(flops / peak_flops, bytes / bandwidth)
    Returns a dict: "flops", "bytes", "t_step" (s), "tokens_per_s" (= batch / t_step, the
    aggregate rate over the batch) and "bound": "compute" if the compute time is >= the
    memory time (a tie counts as compute, as in Exercise 2), else "memory".
    """
    flops = 2 * n_params * batch
    nbytes = n_params * weight_bytes + batch * context * kv_bytes_token
    t_c, t_m = flops / peak_flops, nbytes / bandwidth
    t = max(t_c, t_m)
    return {
        "flops": flops,
        "bytes": nbytes,
        "t_step": t,
        "tokens_per_s": batch / t,
        "bound": "compute" if t_c >= t_m else "memory",
    }


# ---------------------------------------------------------------------------
# Exercise 6: tile and wave quantization
# ---------------------------------------------------------------------------
def wave_quantization(
    M: int, N: int, tile_m: int, tile_n: int, num_sms: int, blocks_per_sm: int = 1
) -> dict:
    """How much of the GPU a tiled matmul's output grid actually uses.

    The (M, N) output is cut into ceil(M/tile_m) x ceil(N/tile_n) tiles, one thread
    block each. A wave is the num_sms * blocks_per_sm blocks that run at once.
    Returns a dict:
        "tiles":           number of output tiles
        "waves":           ceil(tiles / (num_sms * blocks_per_sm))
        "tile_efficiency": M*N / (tiles * tile_m * tile_n), useful fraction of the padded work
        "wave_efficiency": tiles / (waves * num_sms * blocks_per_sm), busy fraction of the slots
        "efficiency":      tile_efficiency * wave_efficiency
    Notes: notes.md §7 (NVIDIA's Matrix Multiplication Background guide, §3).
    """
    tiles = math.ceil(M / tile_m) * math.ceil(N / tile_n)
    slots = num_sms * blocks_per_sm
    waves = math.ceil(tiles / slots)
    tile_eff = (M * N) / (tiles * tile_m * tile_n)
    wave_eff = tiles / (waves * slots)
    return {
        "tiles": tiles,
        "waves": waves,
        "tile_efficiency": tile_eff,
        "wave_efficiency": wave_eff,
        "efficiency": tile_eff * wave_eff,
    }


# ---------------------------------------------------------------------------
# Exercise 7: occupancy (how many warps an SM can hold)
# ---------------------------------------------------------------------------
H100_SM = dict(
    max_warps=64,                 # 2,048 threads
    max_blocks=32,
    regs_per_sm=65536,
    max_regs_per_thread=255,
    smem_per_sm=228 * 1024,
    max_smem_per_block=227 * 1024,
    smem_reserved_per_block=1024,  # "CUDA reserves 1 KB of shared memory per thread block"
    reg_alloc_unit=256,            # "rounded up to the nearest 256 registers per warp"
    sub_partitions=4,              # four warp schedulers, each with a quarter of the register file
    warp_size=32,
)


def occupancy(
    threads_per_block: int, regs_per_thread: int, smem_per_block: int, limits: dict | None = None
) -> dict:
    """Theoretical occupancy of one kernel on one SM (H100 limits by default).

    Rules (notes.md §6.2; CUDA C++ Best Practices Guide §11.1.1):
        warps/block   = ceil(threads_per_block / warp_size)
        regs/warp     = ceil(regs_per_thread * warp_size / reg_alloc_unit) * reg_alloc_unit
        by "warps":     floor(max_warps / warps_per_block)
        by "registers": the register file is split evenly over `sub_partitions` warp
                        schedulers and a warp's registers live in one of them, so
                        warps_by_regs = sub_partitions * floor(regs_per_sm / sub_partitions / regs_per_warp)
                        and the cap is floor(warps_by_regs / warps_per_block)
        by "shared_memory": floor(smem_per_sm / (smem_per_block + smem_reserved_per_block)),
                        or max_blocks when a block needs no shared memory at all
        by "blocks":    max_blocks
        blocks/SM     = the minimum of the four; the limiter is the first of
                        ("warps", "registers", "shared_memory", "blocks") that attains it.
    Returns a dict: "blocks_per_sm", "active_warps" (= blocks * warps/block),
    "occupancy" (= active_warps / max_warps, a float in [0, 1]) and "limiter".
    Raises ValueError for an impossible launch: more than 1024 threads per block,
    more than max_regs_per_thread registers, or more than max_smem_per_block bytes.
    """
    L = dict(H100_SM if limits is None else {**H100_SM, **limits})
    if threads_per_block < 1 or threads_per_block > 1024:
        raise ValueError("threads_per_block must be in 1..1024")
    if regs_per_thread > L["max_regs_per_thread"]:
        raise ValueError("too many registers per thread")
    if smem_per_block > L["max_smem_per_block"]:
        raise ValueError("too much shared memory per block")
    warps_per_block = math.ceil(threads_per_block / L["warp_size"])
    unit = L["reg_alloc_unit"]
    regs_per_warp = math.ceil(regs_per_thread * L["warp_size"] / unit) * unit
    # Registers come from one sub-partition's quarter of the file, not from one big pool:
    # that is why NVIDIA's 320-thread, 37-register example fits 4 blocks, not 5.
    smem_need = smem_per_block + L["smem_reserved_per_block"]   # bytes one block really takes
    parts = L["sub_partitions"]
    warps_by_regs = parts * (L["regs_per_sm"] // parts // regs_per_warp) if regs_per_warp else L["max_warps"]
    caps = {
        "warps": L["max_warps"] // warps_per_block,
        "registers": warps_by_regs // warps_per_block,
        "shared_memory": L["smem_per_sm"] // smem_need if smem_need else L["max_blocks"],
        "blocks": L["max_blocks"],
    }
    blocks = min(caps.values())
    limiter = next(k for k in ("warps", "registers", "shared_memory", "blocks") if caps[k] == blocks)
    active = blocks * warps_per_block
    return {
        "blocks_per_sm": blocks,
        "active_warps": active,
        "occupancy": active / L["max_warps"],
        "limiter": limiter,
    }


# ---------------------------------------------------------------------------
# Exercise 8: what kernel fusion saves
# ---------------------------------------------------------------------------
def fused_traffic(
    ops: Sequence[tuple[str, Sequence[str]]], sizes: dict[str, float], outputs: Sequence[str]
) -> dict:
    """Memory traffic of an elementwise graph run op by op versus as one fused kernel.

    Args:
        ops: the graph in execution order, each item (output_name, [input_names]).
            Every input is either produced by an earlier op or is a graph input.
        sizes: bytes of every tensor, inputs and intermediates alike.
        outputs: tensors that must end up in memory (the graph's results).
    Returns a dict:
        "unfused": every op reads each DISTINCT input from memory once and writes its
                   output, summed over ops. A tensor read by two ops is read twice,
                   but an op that uses the same tensor twice (x * x) reads it once
        "fused":   one kernel reads each graph input once and writes only `outputs`;
                   intermediates stay in registers
        "speedup_bound": unfused / fused, the most fusion can buy a memory-bound graph
    Raises ValueError if an op uses a tensor that a LATER op produces, or if an
    output is never produced or read (a name that is not in the graph at all).
    Notes: notes.md §4 (Horace He's x.cos().cos() example).
    """
    produced: set[str] = set()
    graph_inputs: list[str] = []
    later = {name for name, _ in ops}
    unfused = 0.0
    for name, inputs in ops:
        for t in dict.fromkeys(inputs):     # x * x is one read of x: both operands are the same bytes
            if t not in produced:
                if t in later:
                    raise ValueError(f"{t} is used before the op that produces it")
                if t not in graph_inputs:
                    graph_inputs.append(t)
            unfused += sizes[t]
        unfused += sizes[name]          # each op writes its result back to memory
        produced.add(name)
    known = produced | set(graph_inputs)
    for t in outputs:
        if t not in known:
            raise ValueError(f"output {t} is not part of the graph")
    fused = sum(sizes[t] for t in graph_inputs) + sum(sizes[t] for t in set(outputs))
    return {"unfused": unfused, "fused": fused, "speedup_bound": unfused / fused}


# ---------------------------------------------------------------------------
# Exercise 9: a tiled matmul that counts its own memory traffic
# ---------------------------------------------------------------------------
def tiled_matmul(
    A: np.ndarray,
    B: np.ndarray,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    fast_mem_bytes: float | None = None,
) -> tuple[np.ndarray, int]:
    """C = A @ B computed tile by tile, counting the bytes moved from slow memory.

    The machine has a small fast memory (registers or shared memory) in front of a
    big slow memory (HBM). The schedule is output-stationary:
        for each (tile_m x tile_n) output tile C[i, j]:
            keep its accumulator in fast memory (zero-initialised, no load)
            for each k-block: load A[i, k] (tile_m x tile_k) and B[k, j] (tile_k x tile_n)
                              from slow memory and accumulate A[i, k] @ B[k, j]
            write C[i, j] to slow memory once
    Edge tiles are smaller; count the bytes they really hold (rows x cols x itemsize).

    Args:
        A: (M, K) array, B: (K, N) array of the same float dtype.
        tile_m, tile_n, tile_k: tile sizes (positive ints).
        fast_mem_bytes: if given, raise ValueError when one A tile, one B tile and
            one C tile of full size don't fit: (tm*tk + tk*tn + tm*tn) * itemsize.
    Returns:
        (C, nbytes): C is (M, N) with A's dtype; nbytes is the int total of loads and stores.
    Constraints: loop over tiles only; inside a tile use `@`, never element loops.
    Notes: notes.md §8 (the traffic formula and why the tile size is the intensity).
    """
    M, K = A.shape
    K2, N = B.shape
    if K != K2:
        raise ValueError("inner dimensions differ")
    item = A.dtype.itemsize
    if fast_mem_bytes is not None and (tile_m * tile_k + tile_k * tile_n + tile_m * tile_n) * item > fast_mem_bytes:
        raise ValueError("the three tiles do not fit in fast memory")
    C = np.empty((M, N), dtype=A.dtype)
    nbytes = 0
    for i in range(0, M, tile_m):
        for j in range(0, N, tile_n):
            acc = np.zeros((min(tile_m, M - i), min(tile_n, N - j)), dtype=A.dtype)
            for k in range(0, K, tile_k):
                a = A[i:i + tile_m, k:k + tile_k]          # load from slow memory
                b = B[k:k + tile_k, j:j + tile_n]
                nbytes += (a.size + b.size) * item
                acc += a @ b                                 # math on data in fast memory
            C[i:i + tile_m, j:j + tile_n] = acc              # one store per output tile
            nbytes += acc.size * item
    return C, nbytes


# ---------------------------------------------------------------------------
# Exercise 10: fit a roofline to measurements
# ---------------------------------------------------------------------------
def roofline_predict(
    flops, bytes_moved, peak: float, bandwidth: float, overhead: float = 0.0
) -> np.ndarray:
    """Predicted seconds: overhead + max(flops / peak, bytes / bandwidth), elementwise.

    Accepts scalars or arrays; returns a float64 ndarray of the broadcast shape.
    """
    F = np.asarray(flops, dtype=np.float64)
    B = np.asarray(bytes_moved, dtype=np.float64)
    return overhead + np.maximum(F / peak, B / bandwidth)


def fit_roofline(flops, bytes_moved, seconds) -> dict:
    """Fit peak, bandwidth and a fixed per-call overhead to measured kernels.

    Model (Horace He's three regimes): T = overhead + max(F / peak, B / bandwidth).
    Fit it by least squares on log T (so a 10 us kernel counts as much as a 10 ms
    one), for example with scipy.optimize.least_squares over the logs of the three
    parameters, started from the "envelope" guess peak = max(F/T), bandwidth = max(B/T).
    The envelope alone is not enough: it ignores the overhead and underestimates
    both roofs when the overhead is a sizeable part of every measurement.

    Args:
        flops, bytes_moved, seconds: 1-D sequences of equal length >= 3, positive,
            with at least one clearly compute-bound and one clearly memory-bound point.
    Returns a dict of floats: "peak" (FLOP/s), "bandwidth" (bytes/s), "overhead" (s, >= 0).
    Notes: notes.md §9. The build uses this on your own measurements.
    """
    F = np.asarray(flops, dtype=np.float64)
    B = np.asarray(bytes_moved, dtype=np.float64)
    T = np.asarray(seconds, dtype=np.float64)
    if not (F.shape == B.shape == T.shape) or F.ndim != 1 or len(F) < 3:
        raise ValueError("need three equal-length 1-D arrays with at least 3 points")
    logT = np.log(T)
    pi0, bw0, tmin = np.max(F / T), np.max(B / T), np.min(T)

    def resid(theta):
        pi, bw, t0 = np.exp(theta)
        return np.log(t0 + np.maximum(F / pi, B / bw)) - logT

    lo = np.log([0.5 * pi0, 0.5 * bw0, 1e-12 * tmin])
    hi = np.log([1e3 * pi0, 1e3 * bw0, tmin])
    best = None
    for frac in (1e-3, 0.1, 0.5, 0.9):      # a few starts: the max() kink makes the problem non-convex
        x0 = np.clip(np.log([pi0, bw0, frac * tmin]), lo + 1e-9, hi - 1e-9)
        r = least_squares(resid, x0, bounds=(lo, hi), x_scale=1.0, xtol=1e-12, ftol=1e-12, gtol=1e-12)
        if best is None or r.cost < best.cost:
            best = r
    pi, bw, t0 = np.exp(best.x)
    return {"peak": float(pi), "bandwidth": float(bw), "overhead": float(t0)}
