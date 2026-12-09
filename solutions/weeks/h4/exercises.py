"""Week H4 exercises: CUDA basics, first simulated in NumPy, then run on a GPU.

Implement each function, then grade yourself:

    pytest weeks/h4 -q                   # all tests (exercises + debug drills)
    pytest weeks/h4 -k bank_conflicts    # one exercise
    python check.py weeks/h4             # the gate

Exercises 1-9 run on any laptop. Each one models in NumPy exactly what the threads of a
CUDA kernel do: which element each thread owns, which shared-memory bank it hits, which
lanes a shuffle reads, and in which order the floats are added. So the tests can check
your indexing and tiling logic without a GPU. Exercise 10 is real CUDA. Its tests run only
where torch.cuda.is_available() (a free Colab T4 is enough) and are skipped elsewhere.

Conventions (CUDA's own):
    - x is the fastest-varying index. A 2-D block's thread id is tid = threadIdx.x + blockDim.x * threadIdx.y.
    - A warp is 32 consecutive tids of one block; lane = tid % 32.
    - Matrices are row-major float32, so one element is one 4-byte word.

Rules: NumPy only in Exercises 1-9; PyTorch only in Exercise 10. Read the docstring first:
it states shapes, dtypes, the source and the constraints. The numbers go up with difficulty.
Lecture notes: weeks/h4/notes.md. Paper guide: papers/volta-microbench.md (Exercise 8).
"""
from __future__ import annotations

import re

import numpy as np

WARP = 32


# ---------------------------------------------------------------------------
# Exercise 1: launch geometry
# ---------------------------------------------------------------------------
def cdiv(a: int, b: int) -> int:
    """Ceiling division of non-negative ints: how many blocks of size b cover a items.

    Args:
        a: int >= 0. b: int >= 1.
    Returns:
        ceil(a / b) as a Python int. Use integer arithmetic only: math.ceil(a / b)
        goes through a float and is wrong once a > 2**53.
    """
    return (a + b - 1) // b  # exact for any Python int


def thread_map(shape: tuple[int, int], block: tuple[int, int]) -> dict:
    """Which matrix element every thread of a 2-D launch owns.

    The launch covers a row-major (rows, cols) matrix with blocks of (bx, by) threads and
    grid = (cdiv(cols, bx), cdiv(rows, by)) blocks: x covers columns and y covers rows, so
    consecutive threads of a warp touch consecutive addresses. The thread with
    threadIdx = (tx, ty) in the block with blockIdx = (gxi, gyi) owns

        col = gxi * bx + tx,    row = gyi * by + ty.

    Args:
        shape: (rows, cols), both >= 1.
        block: (bx, by), both >= 1, with bx * by <= 1024 (CUDA's limit per block).
    Returns:
        dict with "grid": (gx, gy) as Python ints, and these int64 arrays (bool for
        "in_bounds"), each of shape (gy, gx, by, bx) and indexed
        [blockIdx.y, blockIdx.x, threadIdx.y, threadIdx.x]:
            "row", "col":  the element the thread owns (can be out of range in edge blocks)
            "block":       linear block id blockIdx.x + gx * blockIdx.y
            "warp":        tid // 32 with tid = tx + bx * ty (warp number inside its block)
            "lane":        tid % 32
            "in_bounds":   row < rows and col < cols (the kernel's `if` guard)
            "offset":      row * cols + col where in_bounds, else -1
    Raises:
        ValueError if a size is < 1 or bx * by > 1024.
    Constraints: no Python loops over threads (use np.meshgrid or broadcasting).
    Notes: notes.md §1 (launch geometry).
    """
    rows, cols = shape
    bx, by = block
    if min(rows, cols, bx, by) < 1 or bx * by > 1024:
        raise ValueError(f"invalid shape {shape} or block {block} (at most 1024 threads per block)")
    gx, gy = cdiv(cols, bx), cdiv(rows, by)
    # Axis order matches the docstring: [blockIdx.y, blockIdx.x, threadIdx.y, threadIdx.x].
    byi, bxi, ty, tx = np.meshgrid(np.arange(gy), np.arange(gx), np.arange(by), np.arange(bx), indexing="ij")
    col = bxi * bx + tx  # x -> columns: neighbouring lanes read neighbouring words
    row = byi * by + ty
    tid = tx + bx * ty  # x is the fastest index when threads are linearized
    in_bounds = (row < rows) & (col < cols)
    return {
        "grid": (gx, gy),
        "row": row.astype(np.int64),
        "col": col.astype(np.int64),
        "block": (bxi + gx * byi).astype(np.int64),
        "warp": (tid // WARP).astype(np.int64),
        "lane": (tid % WARP).astype(np.int64),
        "in_bounds": in_bounds,
        "offset": np.where(in_bounds, row * cols + col, -1).astype(np.int64),
    }


# ---------------------------------------------------------------------------
# Exercise 2: shared-memory bank conflicts
# ---------------------------------------------------------------------------
def bank_conflicts(word_addr: np.ndarray, n_banks: int = 32, active: np.ndarray | None = None):
    """Conflict degree of one shared-memory access per warp.

    Shared memory has n_banks banks; 4-byte word w lives in bank w % n_banks. Each bank
    serves one word per cycle, and lanes that read the SAME word share it (broadcast).
    So a warp's access takes as many cycles ("wavefronts") as the largest number of
    DISTINCT words any single bank must serve.

    Args:
        word_addr: (..., L) non-negative ints, the word index each lane reads (L = 32 for a warp).
        n_banks: number of banks (32 on every NVIDIA GPU since Maxwell).
        active: optional bool array broadcastable to word_addr; inactive lanes make no access.
    Returns:
        The degree: 1 = conflict-free, 32 = fully serialized, 0 = no lane active. A Python
        int when word_addr is 1-D, else an int64 array of shape word_addr.shape[:-1].
    Constraints: vectorize over the leading (batch) dimensions.
    Notes: notes.md §3. CUDA Programming Guide §2.3.4.2 (shared memory access patterns).
    """
    a = np.asarray(word_addr, dtype=np.int64)
    act = np.ones(a.shape, bool) if active is None else np.broadcast_to(np.asarray(active, bool), a.shape)
    lanes = a.shape[-1]
    w = np.where(act, a, -1).reshape(-1, lanes)  # -1 marks an inactive lane
    w = np.sort(w, axis=1)
    first = np.ones(w.shape, bool)
    first[:, 1:] = w[:, 1:] != w[:, :-1]  # keep one copy of each word: broadcast is free
    keep = first & (w >= 0)
    warp_id = np.broadcast_to(np.arange(w.shape[0])[:, None], w.shape)
    counts = np.zeros((w.shape[0], n_banks), np.int64)
    np.add.at(counts, (warp_id[keep], w[keep] % n_banks), 1)  # distinct words per (warp, bank)
    degree = counts.max(axis=1).reshape(a.shape[:-1])
    return int(degree) if degree.ndim == 0 else degree


# ---------------------------------------------------------------------------
# Exercise 3: divergence and the three classic reduction schedules
# ---------------------------------------------------------------------------
def warp_divergence(pred: np.ndarray) -> tuple[int, int]:
    """Warps that run the body of `if (pred[tid]) { ... }`, and warps that diverge on it.

    Args:
        pred: (n,) bool, one entry per thread of a block, n a multiple of 32.
    Returns:
        (active_warps, divergent_warps) as Python ints: the warps with at least one true
        lane (they spend an issue slot on the body), and the warps with both true and false
        lanes (they run the body with some lanes masked off, which is the cost of divergence).
    """
    p = np.asarray(pred, bool).reshape(-1, WARP)
    anyw, allw = p.any(axis=1), p.all(axis=1)
    return int(anyw.sum()), int((anyw & ~allw).sum())


def reduction_schedule(block: int, scheme: str) -> list[dict]:
    """Per-step cost of a shared-memory tree reduction over one block (Harris, kernels 1-3).

    Every step s does `sdata[a] += sdata[a + s]` for the active threads:
        "interleaved" (cuda-samples reduce0): s = 1, 2, 4, ..., block/2; a thread is active
                       when tid % (2s) == 0, and a = tid.
        "strided"     (reduce1): same s; a = 2 * s * tid, active when a < block.
        "sequential"  (reduce2): s = block/2, ..., 2, 1; active when tid < s, and a = tid.

    Args:
        block: threads per block, a power of two >= 32.
        scheme: one of the three names above.
    Returns:
        One dict per step, in execution order, with int values:
            "stride": s,
            "active_threads": threads that add,
            "active_warps", "divergent_warps": from warp_divergence on the active mask,
            "bank_conflict": the largest bank-conflict degree (Exercise 2) over warps of the
                             access sdata[a] by the active lanes.
    Raises: ValueError for an unknown scheme or a bad block size.
    Notes: notes.md §4. Every scheme does block - 1 additions in total.
    """
    if block < WARP or block & (block - 1):
        raise ValueError("block must be a power of two >= 32")
    if scheme not in ("interleaved", "strided", "sequential"):
        raise ValueError(f"unknown scheme {scheme!r}")
    tid = np.arange(block)
    up = [1 << i for i in range(block.bit_length() - 1)]  # 1, 2, ..., block/2
    steps = []
    for s in (up[::-1] if scheme == "sequential" else up):
        if scheme == "interleaved":
            active, addr = tid % (2 * s) == 0, tid  # modulo test: lanes drop out inside every warp
        elif scheme == "strided":
            addr = 2 * s * tid  # contiguous active threads, but stride-2s words: bank conflicts
            active = addr < block
        else:
            active, addr = tid < s, tid  # contiguous threads AND contiguous words
        aw, dw = warp_divergence(active)
        deg = bank_conflicts(np.where(active, addr, 0).reshape(-1, WARP), active=active.reshape(-1, WARP))
        steps.append({"stride": s, "active_threads": int(active.sum()), "active_warps": aw,
                      "divergent_warps": dw, "bank_conflict": int(deg.max())})
    return steps


# ---------------------------------------------------------------------------
# Exercise 4: warp shuffles
# ---------------------------------------------------------------------------
def shfl_down(v: np.ndarray, delta: int, width: int = 32) -> np.ndarray:
    """__shfl_down_sync(0xffffffff, v, delta, width), for every warp in a batch.

    The warp is split into segments of `width` lanes. Lane i receives v from lane i + delta
    of the same segment. When i + delta leaves the segment, there is no wrap-around: the
    lane keeps its own value (CUDA guide §5.4.6.5: "the upper delta lanes will effectively remain unchanged").

    Args:
        v: (..., 32) array, one value per lane.
        delta: 0 <= delta < width.
        width: a power of two in [1, 32].
    Returns:
        Array with the same shape and dtype as v. Does not modify v.
    """
    v = np.asarray(v)
    lane = np.arange(v.shape[-1])
    src = np.where(lane % width + delta < width, lane + delta, lane)  # stay inside the segment
    return v[..., src]


def shfl_xor(v: np.ndarray, lane_mask: int, width: int = 32) -> np.ndarray:
    """__shfl_xor_sync(0xffffffff, v, lane_mask, width): lane i receives v from lane i ^ lane_mask.

    Args:
        v: (..., 32) array. lane_mask: int with 0 <= lane_mask < width, so the partner lane
        stays inside the lane's own segment of `width` lanes. width: power of two in [1, 32].
    Returns:
        Array with the same shape and dtype as v.
    Raises:
        ValueError if lane_mask is outside [0, width).
    """
    if not 0 <= lane_mask < width:
        raise ValueError("lane_mask must satisfy 0 <= lane_mask < width")
    v = np.asarray(v)
    return v[..., np.arange(v.shape[-1]) ^ lane_mask]


def warp_reduce_sum(v: np.ndarray) -> np.ndarray:
    """The classic shuffle reduction: for offset in 16, 8, 4, 2, 1: v += shfl_down(v, offset).

    Args:
        v: (..., 32) float32.
    Returns:
        (...,) float32: what lane 0 holds at the end, added in exactly the kernel's order
        (the tests compare bit for bit).
    """
    v = np.asarray(v, np.float32)
    for off in (16, 8, 4, 2, 1):
        v = v + shfl_down(v, off)  # lane i += lane i + off; the upper lanes hold junk we never read
    return v[..., 0]


def warp_allreduce(v: np.ndarray, op: str = "sum") -> np.ndarray:
    """Butterfly all-reduce: for mask in 16, 8, 4, 2, 1: v = op(v, shfl_xor(v, mask)).

    Args:
        v: (..., 32) float32. op: "sum" or "max".
    Returns:
        (..., 32) float32 in which every lane holds the result. All lanes are bitwise
        identical (lane i and lane i ^ mask compute a + b and b + a, which are equal in IEEE).
    """
    f = {"sum": np.add, "max": np.maximum}[op]
    v = np.asarray(v, np.float32)
    for mask in (16, 8, 4, 2, 1):
        v = f(v, shfl_xor(v, mask))
    return v


# ---------------------------------------------------------------------------
# Exercise 5: a full multi-launch reduction (cuda-samples reduce4)
# ---------------------------------------------------------------------------
def block_reduce_sum(x: np.ndarray, block: int = 256) -> tuple[np.float32, int]:
    """Sum x in float32 exactly as repeated launches of cuda-samples' reduce4 would.

    One launch with B = block threads per block and cdiv(n, 2B) blocks. In block b, thread t:
        1. mySum = x[b*2B + t] + x[b*2B + t + B]   (an index >= n reads 0.0)
        2. sdata[t] = mySum; then for s = B/2, B/4, ... while s > 32, the threads t < s do
           sdata[t] = mySum = mySum + sdata[t + s]   (with a barrier after every step)
        3. warp 0 only: if B >= 64, mySum = mySum + sdata[t + 32]; then for offset in
           16, 8, 4, 2, 1: mySum += shfl_down(mySum, offset)   (Exercise 4)
        4. lane 0 writes the block's partial sum to out[b].
    Launch again on the partial sums until one value is left.

    Args:
        x: (n,) array, n >= 0; it is cast to float32. Not modified.
        block: B, a power of two in [32, 1024].
    Returns:
        (total, launches): total is np.float32 (0.0 for n == 0) and launches is the number of
        kernel launches (0 when n <= 1). Example: n = 10**6, B = 256 takes 3 launches.
    Constraints: vectorize over blocks and threads; loop only over launches and tree steps.
    Notes: notes.md §4-§5. Code reading: cuda-samples reduction_kernel.cu, reduce4.
    """
    if block < WARP or block > 1024 or block & (block - 1):
        raise ValueError("block must be a power of two in [32, 1024]")
    vals = np.asarray(x, np.float32).ravel()
    launches = 0
    while vals.size > 1:
        nb = cdiv(vals.size, 2 * block)
        padded = np.zeros(nb * 2 * block, np.float32)
        padded[: vals.size] = vals  # the guard: out-of-range loads give 0.0
        pairs = padded.reshape(nb, 2, block)
        sdata = pairs[:, 0, :] + pairs[:, 1, :]  # step 1: first add during the load
        s = block // 2
        while s > WARP:  # step 2: shared-memory tree, barrier after each step
            sdata[:, :s] = sdata[:, :s] + sdata[:, s:2 * s]
            s //= 2
        w = sdata[:, :WARP] + sdata[:, WARP:2 * WARP] if block >= 64 else sdata[:, :WARP]  # step 3
        vals = warp_reduce_sum(w)  # shuffles: lane 0 of each block holds its partial sum
        launches += 1
    total = vals[0] if vals.size else np.float32(0.0)
    return np.float32(total), launches


# ---------------------------------------------------------------------------
# Exercise 6: tiled shared-memory matmul, thread by thread
# ---------------------------------------------------------------------------
def tiled_matmul_sim(A: np.ndarray, B: np.ndarray, tile: int = 16) -> np.ndarray:
    """C = A @ B computed the way the tiled shared-memory kernel (PMPP ch. 5) computes it.

    Launch: blocks of (tile, tile) threads, grid = (cdiv(N, tile), cdiv(M, tile)). The
    thread (tx, ty) of block (bx, by) owns C[row, col] with row = by*tile + ty and
    col = bx*tile + tx, and keeps one float32 accumulator acc = 0. For each phase
    ph = 0 .. cdiv(K, tile) - 1:
        As[ty][tx] = A[row, ph*tile + tx]   if in range, else 0.0
        Bs[ty][tx] = B[ph*tile + ty, col]   if in range, else 0.0
        __syncthreads()
        for k in 0 .. tile-1:  acc = acc + As[ty][k] * Bs[k][tx]   (round the product, then the sum)
        __syncthreads()
    and finally C[row, col] = acc when row < M and col < N.

    Args:
        A: (M, K), B: (K, N); both are cast to float32. tile: int >= 1.
    Returns:
        (M, N) float32. Because every thread adds its K products in the order k = 0..K-1,
        the result is bit-for-bit independent of `tile` (the tests check this).
    Raises:
        ValueError if the inner dimensions differ.
    Constraints: vectorize over threads; loop only over phases and k. Don't call A @ B.
    Notes: notes.md §6.
    """
    A = np.asarray(A, np.float32)
    B = np.asarray(B, np.float32)
    (M, K), (K2, N) = A.shape, B.shape
    if K != K2:
        raise ValueError(f"inner dimensions differ: {A.shape} @ {B.shape}")
    T = tile
    gx, gy, phases = cdiv(N, T), cdiv(M, T), cdiv(K, T)
    # Every thread's guarded load writes 0.0 out of range, which is the same as zero-padding once.
    Ap = np.zeros((gy * T, phases * T), np.float32)
    Ap[:M, :K] = A
    Bp = np.zeros((phases * T, gx * T), np.float32)
    Bp[:K, :N] = B
    acc = np.zeros((gy * T, gx * T), np.float32)  # acc[row, col]: one register per thread
    for ph in range(phases):
        As = Ap[:, ph * T:(ph + 1) * T]  # all blocks' As tiles stacked: row-th row is As[ty] of its block
        Bs = Bp[ph * T:(ph + 1) * T, :]  # all blocks' Bs tiles side by side
        # __syncthreads(): both tiles are complete before anyone reads them
        for k in range(T):
            acc = acc + As[:, k:k + 1] * Bs[k:k + 1, :]  # As[ty][k] * Bs[k][tx], float32 at each step
        # __syncthreads(): nobody overwrites a tile while a neighbour still reads it
    return acc[:M, :N]


# ---------------------------------------------------------------------------
# Exercise 7: transpose through shared memory, with traffic and conflict counts
# ---------------------------------------------------------------------------
def transpose_tiled_sim(X: np.ndarray, tile: int = 32, pad: int = 0, method: str = "smem") -> tuple[np.ndarray, dict]:
    """Y = X.T as a CUDA transpose kernel does it, plus what its memory accesses cost.

    Launch: blocks of (tile, tile) threads (one element per thread), grid =
    (cdiv(cols, tile), cdiv(rows, tile)); thread (tx, ty) of block (bx, by) has
    r = by*tile + ty and c = bx*tile + tx. Warps are 32 consecutive tids, tid = tx + tile*ty.
        method "naive": if (r, c) is in range: Y[c, r] = X[r, c].
        method "smem":  the block's tile lives in shared memory as a (tile, tile + pad) array of
                        words, element [i][j] at word i*(tile + pad) + j.
                        Phase 1: if (r, c) in range: tile[ty][tx] = X[r, c].   __syncthreads()
                        Phase 2: with orow = bx*tile + ty and ocol = by*tile + tx,
                                 if (orow, ocol) is in range of Y: Y[orow, ocol] = tile[tx][ty].
    Args:
        X: (rows, cols) float32 (4-byte elements), base address 0 (aligned).
        tile: 8, 16 or 32 (so a block is a whole number of warps).
        pad: extra words per shared-memory row (0 or 1 in practice).
        method: "smem" or "naive".
    Returns:
        (Y, stats) with Y = X.T (cols, rows), same dtype, and stats a dict of Python ints:
            "load_sectors", "store_sectors": 32-byte global-memory sectors touched, counted per
                warp (distinct byte_address // 32 over the warp's in-range lanes), summed over warps;
            "smem_store_conflict", "smem_load_conflict": the largest bank-conflict degree
                (Exercise 2, active = the lanes whose guard passes) of the phase-1 write and the
                phase-2 read over all warps; 0 for "naive".
        Example: 64 x 64, tile 32: 512 load sectors, 512 store sectors for "smem" but 4096 for
        "naive"; smem_load_conflict 32 with pad 0 and 1 with pad 1.
    Notes: notes.md §2 and §3. CUDA guide §2.3.4.2.1-§2.3.4.2.2 (transpose with shared memory, bank conflicts).
    """
    if tile not in (8, 16, 32):
        raise ValueError("tile must be 8, 16 or 32")
    if method not in ("smem", "naive"):
        raise ValueError(f"unknown method {method!r}")
    X = np.asarray(X)
    R, C = X.shape
    T = tile
    gx, gy = cdiv(C, T), cdiv(R, T)
    byi, bxi, ty, tx = np.meshgrid(np.arange(gy), np.arange(gx), np.arange(T), np.arange(T), indexing="ij")

    def warps(a):  # (gy, gx, T, T) -> (n_warps, 32): ty, tx are the last axes, so tid order is row-major
        return np.asarray(a).reshape(-1, WARP)

    def sectors(word, ok):  # 32-byte sectors per warp, summed (4-byte elements)
        s = np.sort(warps(np.where(ok, word * 4 // 32, -1)), axis=1)
        new = np.ones(s.shape, bool)
        new[:, 1:] = s[:, 1:] != s[:, :-1]
        return int((new & (s >= 0)).sum())

    def worst(word, ok):
        deg = bank_conflicts(warps(word), active=warps(ok))
        return int(deg.max())

    r, c = byi * T + ty, bxi * T + tx
    load_ok = (r < R) & (c < C)
    Y = np.zeros((C, R), X.dtype)
    stats = {"load_sectors": sectors(r * C + c, load_ok)}  # row-wise reads: coalesced either way
    if method == "naive":
        Y[c[load_ok], r[load_ok]] = X[r[load_ok], c[load_ok]]
        stats.update(store_sectors=sectors(c * R + r, load_ok),  # lanes write a column: 1 sector each
                     smem_store_conflict=0, smem_load_conflict=0)
        return Y, stats
    smem = np.zeros((gy, gx, T, T + pad), X.dtype)
    smem[byi[load_ok], bxi[load_ok], ty[load_ok], tx[load_ok]] = X[r[load_ok], c[load_ok]]  # phase 1
    orow, ocol = bxi * T + ty, byi * T + tx  # swap the block indices, keep tx fastest for the write
    store_ok = (orow < C) & (ocol < R)
    Y[orow[store_ok], ocol[store_ok]] = smem[byi[store_ok], bxi[store_ok], tx[store_ok], ty[store_ok]]  # phase 2
    stats.update(
        store_sectors=sectors(orow * R + ocol, store_ok),  # row-wise writes: coalesced
        smem_store_conflict=worst(ty * (T + pad) + tx, load_ok),
        smem_load_conflict=worst(tx * (T + pad) + ty, store_ok),  # column read: padding breaks the conflict
    )
    return Y, stats


# ---------------------------------------------------------------------------
# Exercise 8: register bank conflicts on Volta vs Pascal (paper exercise)
# ---------------------------------------------------------------------------
_REG = re.compile(r"R(\d+)(\.reuse)?")
_BANKS = {"volta": (2, 2), "pascal": (4, 1)}  # (number of banks, registers one bank serves per cycle)


def register_bank_conflicts(code: str, arch: str = "volta") -> list[int]:
    """Extra issue cycles that register-bank conflicts cost each instruction (Jia et al. 2018, §1, §2.1, §3.5).

    Model, from the paper: on Volta the register file has 2 banks, 64 bits wide, so one bank
    serves 2 registers per cycle and the bank of Rn is n % 2. Pascal and Maxwell have 4
    banks, 32 bits wide, serving 1 register per cycle each, and the bank of Rn is n % 4.
    Each of the 4 source-operand slots has a reuse cache. A ".reuse" flag on an operand saves
    that register for the next instruction: a source register is NOT read from its bank
    when the previous instruction had the same register in the same slot with ".reuse".

    For each instruction, take the distinct source registers that must be read from the
    banks; the instruction needs max over banks of ceil(reads_in_bank / per_cycle) cycles,
    so the extra cycles are that number minus 1 (0 when nothing is read).

    Args:
        code: SASS-like text, one instruction per line, e.g. "FFMA R16, R12.reuse, R80, R16;".
            The first operand is the destination; the rest are sources in slots 0, 1, 2, ...
            Only operands of the form Rn or Rn.reuse are registers; anything else (RZ, an
            immediate, c[0x0][0x160]) reads no register bank. Blank lines are ignored.
        arch: "volta" or "pascal".
    Returns:
        A list with one int per instruction. Example: "FFMA R16, R12, R80, R16;" alone costs 1
        extra cycle on Volta (R12, R80 and R16 all sit in bank 0).
    Raises: ValueError for an unknown arch.
    Paper: papers/volta-microbench.md (Table 1.1, Figure 3.8).
    """
    if arch not in _BANKS:
        raise ValueError(f"unknown arch {arch!r}")
    n_banks, per_cycle = _BANKS[arch]
    saved: dict[int, int] = {}  # slot -> register the previous instruction flagged with .reuse
    extra = []
    for line in code.splitlines():
        line = line.strip().rstrip(";").strip()
        if not line:
            continue
        _, _, operands = line.partition(" ")
        sources = [op.strip() for op in operands.split(",")][1:]
        reads, now_saved = set(), {}
        for slot, op in enumerate(sources):
            m = _REG.fullmatch(op)
            if m is None:
                continue  # RZ, immediates, constant-bank operands
            reg = int(m.group(1))
            if saved.get(slot) != reg:
                reads.add(reg)  # not in the reuse cache: must go to its bank
            if m.group(2):
                now_saved[slot] = reg
        saved = now_saved  # a reuse cache entry lives for exactly one following instruction
        per_bank = np.bincount([reg % n_banks for reg in reads], minlength=n_banks)
        extra.append(int(max(0, -(-per_bank.max() // per_cycle) - 1)))
    return extra


# ---------------------------------------------------------------------------
# Exercise 9: one-pass (online) softmax, one block per row
# ---------------------------------------------------------------------------
def softmax_merge(m1, d1, m2, d2) -> tuple[np.ndarray, np.ndarray]:
    """Merge two partial softmax states (Milakov and Gimelshein 2018).

    A state (m, d) summarizes a set S of logits: m = max(S) and d = sum_{j in S} exp(x_j - m).
    The empty set is (-inf, 0). The merge of the states of S1 and S2 is the state of S1 u S2:
        m = max(m1, m2),    d = d1 * exp(m1 - m) + d2 * exp(m2 - m).

    Args:
        m1, d1, m2, d2: float32 arrays (or scalars) that broadcast together.
    Returns:
        (m, d) float32 arrays. Merging with the empty state returns the other state exactly,
        and merging two empty states gives (-inf, 0) with no NaN and no warning.
    """
    m1, d1, m2, d2 = (np.asarray(v, np.float32) for v in (m1, d1, m2, d2))
    m = np.maximum(m1, m2)
    empty = np.isneginf(m)
    ref = np.where(empty, np.float32(0), m)  # avoids (-inf) - (-inf) = nan when both are empty
    d = d1 * np.exp(m1 - ref) + d2 * np.exp(m2 - ref)  # exp(-inf) = 0 drops an empty side
    return m, np.where(empty, np.float32(0), d).astype(np.float32)


def softmax_rows_sim(x: np.ndarray, block: int = 128) -> np.ndarray:
    """Row softmax as a one-block-per-row CUDA kernel computes it, in float32.

    Block of B = block threads per row. Thread t starts from the empty state and folds in
    x[j] for j = t, t + B, t + 2B, ... < n, one element at a time, as the state (x[j], 1)
    (softmax_merge). Then a shared-memory tree with sequential addressing merges the B
    states: for s = B/2, ..., 1, thread t < s does state[t] = merge(state[t], state[t + s]).
    Finally every thread writes y[j] = exp(x[j] - m) / d for its j.

    Args:
        x: (rows, n) float32 logits; -inf means masked out. Every row has at least one finite entry.
        block: B, a power of two >= 1. B may exceed n; threads with no element stay empty.
    Returns:
        (rows, n) float32 probabilities. Stable for logits like +-1000 (no overflow to inf or NaN).
    Constraints: vectorize over rows and threads; loop only over chunks and tree steps.
    Notes: notes.md §7 (the online-softmax derivation).
    """
    if block < 1 or block & (block - 1):
        raise ValueError("block must be a power of two")
    x = np.asarray(x, np.float32)
    rows, n = x.shape
    chunks = cdiv(n, block)
    xp = np.full((rows, chunks * block), -np.inf, np.float32)
    xp[:, :n] = x  # padding with -inf is the same as "no element"
    xp = xp.reshape(rows, chunks, block)
    m = np.full((rows, block), -np.inf, np.float32)
    d = np.zeros((rows, block), np.float32)
    for c in range(chunks):  # block-stride loop: thread t reads x[t + c*B]
        m, d = softmax_merge(m, d, xp[:, c, :], np.float32(1))
    s = block // 2
    while s >= 1:  # tree merge in shared memory, sequential addressing
        m[:, :s], d[:, :s] = softmax_merge(m[:, :s], d[:, :s], m[:, s:2 * s], d[:, s:2 * s])
        s //= 2
    return (np.exp(x - m[:, :1]) / d[:, :1]).astype(np.float32)


# ---------------------------------------------------------------------------
# Exercise 10 (GPU): the same two kernels in real CUDA
# ---------------------------------------------------------------------------
_CPP_SRC = """
torch::Tensor transpose(torch::Tensor x);
torch::Tensor softmax(torch::Tensor x);
"""

_KERNELS = r"""
#define TILE 32
#define ROWS 8
#define SOFTMAX_THREADS 256

// Exercise 7's "smem" method with pad 1, but with a (32, 8) block: each thread moves 4 elements.
__global__ void transpose_kernel(const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    __shared__ float tile[TILE][TILE + 1];          // +1 word per row: column reads hit 32 different banks
    int c = blockIdx.x * TILE + threadIdx.x;
    int r0 = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS) {
        int r = r0 + j;
        if (r < rows && c < cols) tile[threadIdx.y + j][threadIdx.x] = x[(size_t)r * cols + c];
    }
    __syncthreads();                                 // the whole tile is loaded before anyone reads it
    int ocol = blockIdx.y * TILE + threadIdx.x;      // swap block indices, keep threadIdx.x fastest
    int orow0 = blockIdx.x * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS) {
        int orow = orow0 + j;
        if (orow < cols && ocol < rows) y[(size_t)orow * rows + ocol] = tile[threadIdx.x][threadIdx.y + j];
    }
}

__device__ __forceinline__ void merge(float& m, float& d, float m2, float d2) {
    float mn = fmaxf(m, m2);
    if (mn == -INFINITY) { d = 0.f; m = mn; return; }   // both sides empty
    d = d * expf(m - mn) + d2 * expf(m2 - mn);
    m = mn;
}

__device__ __forceinline__ void warp_merge(float& m, float& d) {
    for (int off = 16; off > 0; off >>= 1) {
        float m2 = __shfl_down_sync(0xffffffffu, m, off);
        float d2 = __shfl_down_sync(0xffffffffu, d, off);
        merge(m, d, m2, d2);                          // lane 0 ends with the warp's state
    }
}

// Exercise 9 with shuffles: block-stride online softmax, warp merge, then merge the warps.
__global__ void softmax_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
    const float* xr = x + (size_t)blockIdx.x * n;
    float* yr = y + (size_t)blockIdx.x * n;
    float m = -INFINITY, d = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) merge(m, d, xr[j], 1.f);
    warp_merge(m, d);
    __shared__ float sm[32], sd[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
    if (lane == 0) { sm[warp] = m; sd[warp] = d; }
    __syncthreads();
    if (warp == 0) {
        m = lane < nwarps ? sm[lane] : -INFINITY;
        d = lane < nwarps ? sd[lane] : 0.f;
        warp_merge(m, d);
        if (lane == 0) { sm[0] = m; sd[0] = d; }
    }
    __syncthreads();
    m = sm[0];
    float inv = 1.f / sd[0];
    for (int j = threadIdx.x; j < n; j += blockDim.x) yr[j] = expf(xr[j] - m) * inv;
}
"""

_HOST = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
""" + _KERNELS + r"""
torch::Tensor transpose(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kFloat32, "x: 2-D float32 CUDA tensor");
    x = x.contiguous();
    int rows = x.size(0), cols = x.size(1);
    auto y = torch::empty({cols, rows}, x.options());
    if (x.numel() == 0) return y;
    dim3 block(TILE, ROWS), grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
    transpose_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), y.data_ptr<float>(), rows, cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor softmax(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kFloat32, "x: 2-D float32 CUDA tensor");
    x = x.contiguous();
    auto y = torch::empty_like(x);
    if (x.numel() == 0) return y;
    softmax_kernel<<<x.size(0), SOFTMAX_THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), y.data_ptr<float>(), x.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""

_EXT = None


def _ext():
    """Compile the CUDA source once per process (about a minute the first time; needs ninja)."""
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        _EXT = load_inline(name="h4_ex10_kernels", cpp_sources=_CPP_SRC, cuda_sources=_HOST,
                           functions=["transpose", "softmax"], verbose=False)
    return _EXT


def transpose_cuda(x):
    """X.T with a 32 x 32 shared-memory tile padded to 33 words per row (CUDA).

    Args:
        x: (rows, cols) float32 CUDA tensor.
    Returns:
        (cols, rows) contiguous float32 CUDA tensor equal to x.t() exactly.
    Constraints: block (32, 8), each thread moves 4 elements; coalesced loads AND stores.
    How: write transpose_kernel in _KERNELS above, then return _ext().transpose(x).
    """
    return _ext().transpose(x)


def softmax_cuda(x):
    """Row softmax with one block of 256 threads per row (CUDA).

    Args:
        x: (rows, n) float32 CUDA tensor, every row with at least one finite logit.
    Returns:
        (rows, n) float32, within 1e-6 of torch.softmax(x, dim=1).
    Constraints: one pass over x for the statistics (online softmax, Exercise 9), warp
    shuffles for the merge inside a warp, shared memory across warps, one pass to write.
    How: write softmax_kernel in _KERNELS above, then return _ext().softmax(x).
    """
    return _ext().softmax(x)
