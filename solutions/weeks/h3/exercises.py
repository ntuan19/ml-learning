"""Week H3 reference solutions: inside an NN library and its array backends.

Each function matches the stub in weeks/h3/exercises.py. The comments mark the
lines that carry the idea; the docstrings are kept identical to the stubs.
Strides and offsets count elements unless a name says bytes.
"""

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Exercise 1: the storage offset of every element of a strided view
# ---------------------------------------------------------------------------
def strided_offsets(shape: tuple[int, ...], strides: tuple[int, ...], offset: int = 0) -> np.ndarray:
    """Return the flat storage index of every element of a strided view.

    Element (i_0, ..., i_{k-1}) of a view with this (shape, strides, offset)
    lives at storage index  offset + sum_d i_d * strides[d]  (notes §3.1).

    Args:
        shape: (d_0, ..., d_{k-1}); may be () for a 0-d view or contain zeros.
        strides: same length as shape, in elements; may be 0 (broadcast) or
            negative (a reversed view).
        offset: storage index of element (0, ..., 0).
    Returns:
        int64 array of exactly `shape` whose entry at i is that element's
        storage index. For shape () return a 0-d array holding `offset`.
    Raises:
        ValueError if len(shape) != len(strides).
    Constraints:
        Vectorized: a loop over the k dimensions is fine, a loop over elements
        is not (the tests use views with ~10^5 elements). This is what the HW3
        `Compact` kernel computes; `storage[strided_offsets(...)]` IS compact().
    """
    if len(shape) != len(strides):
        raise ValueError("shape and strides must have the same length")
    out = np.full(tuple(shape), offset, dtype=np.int64)  # 0-d when shape == ()
    for d, (n, s) in enumerate(zip(shape, strides)):
        # Index vector along axis d, shaped to broadcast against the other axes:
        # offset(i) = offset + sum_d i_d * stride_d is a sum of rank-1 terms.
        bshape = [1] * len(shape)
        bshape[d] = n
        out = out + (np.arange(n, dtype=np.int64) * s).reshape(bshape)
    return out


# ---------------------------------------------------------------------------
# Exercise 2: NumPy basic indexing as pure metadata
# ---------------------------------------------------------------------------
def index_view(
    shape: tuple[int, ...], strides: tuple[int, ...], offset: int, index
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Apply a NumPy basic index to view metadata without touching any data.

    Semantics are NumPy's (not needle's, which keeps every axis and allows
    only positive steps):
      - an int pins its axis and REMOVES it; negative ints count from the end;
        an int outside [-n, n) raises IndexError;
      - a slice keeps its axis; any start/stop/step, including negative steps
        and out-of-range bounds (use slice.indices); the new stride is
        stride * step;
      - None inserts a new axis of length 1 with stride 0 and consumes no axis;
      - axes the index does not reach are kept whole.
    `index` is one of those entries or a tuple of them (no Ellipsis, no
    arrays). More non-None entries than axes raises IndexError.

    Args:
        shape, strides, offset: the input view (strides/offset in elements).
        index: an int, slice, None, or a tuple of them.
    Returns:
        (new_shape, new_strides, new_offset) as plain Python ints. When the
        result has no elements, new_offset is unspecified (NumPy does not move
        the pointer for empty slices); everything else must match NumPy.
    Notes: notes §3.2. Exercise 1 materializes the result.
    """
    if not isinstance(index, tuple):
        index = (index,)
    n_real = sum(1 for it in index if it is not None)
    if n_real > len(shape):
        raise IndexError(f"too many indices: {n_real} for {len(shape)} dims")
    new_shape: list[int] = []
    new_strides: list[int] = []
    d = 0  # the source axis the next non-None entry refers to
    for it in index:
        if it is None:  # np.newaxis: a length-1 axis that moves nowhere
            new_shape.append(1)
            new_strides.append(0)
        elif isinstance(it, slice):
            start, stop, step = it.indices(shape[d])  # handles None, negatives, clipping
            n = len(range(start, stop, step))
            if n > 0:
                offset += start * strides[d]
            new_shape.append(n)
            new_strides.append(strides[d] * step)  # a step of k walks k elements per index
            d += 1
        elif isinstance(it, (int, np.integer)) and not isinstance(it, bool):
            i = int(it)
            if i < 0:
                i += shape[d]
            if not 0 <= i < shape[d]:
                raise IndexError(f"index {int(it)} out of range for axis of length {shape[d]}")
            offset += i * strides[d]  # an integer pins the axis and removes it
            d += 1
        else:
            raise TypeError(f"unsupported index entry {it!r}")
    # Axes the index did not mention are kept whole.
    new_shape.extend(shape[d:])
    new_strides.extend(strides[d:])
    return tuple(new_shape), tuple(new_strides), offset


# ---------------------------------------------------------------------------
# Exercise 3: when can a reshape be a view? (PyTorch's computeStride)
# ---------------------------------------------------------------------------
def view_strides(
    shape: tuple[int, ...], strides: tuple[int, ...], new_shape: tuple[int, ...]
) -> Optional[tuple[int, ...]]:
    """Strides that let `new_shape` reuse the same storage, or None if impossible.

    `tensor.view(new_shape)` in PyTorch succeeds exactly when there are strides
    for new_shape that address the same elements in the same row-major order
    without copying; `.reshape` falls back to a copy when there are none. Your
    function must agree with `torch.Tensor.view` on whether a view exists, and,
    when one does, give strides that address the right elements (strides of
    size-1 dimensions are free; the tests ignore them).

    The idea (notes §3.4): split the old dims into maximal "chunks" in which
    each dim's stride equals the next-inner dim's stride times its size
    (size-1 dims never break a chunk). A reshape is a view iff every new dim
    falls inside one chunk, i.e. the products of new sizes line up with the
    chunk boundaries.

    Args:
        shape, strides: the existing view; strides in elements, may be 0.
        new_shape: target shape with no -1 entries.
    Returns:
        A tuple of len(new_shape) strides, or None if a copy is needed.
        A 0-d input (shape ()) gives all-ones strides. If the view holds zero
        elements, return contiguous strides for new_shape (any are valid).
    Raises:
        ValueError if prod(shape) != prod(new_shape).
    """
    shape, strides, new_shape = tuple(shape), tuple(strides), tuple(new_shape)
    if math.prod(shape) != math.prod(new_shape):
        raise ValueError(f"cannot view {shape} ({math.prod(shape)} elements) as {new_shape}")
    if len(shape) == 0:
        return tuple(1 for _ in new_shape)
    numel = math.prod(shape)
    if numel == 0:  # strides are arbitrary for an empty tensor: use contiguous ones
        if shape == new_shape:
            return strides
        out = [0] * len(new_shape)
        acc = 1
        for d in range(len(new_shape) - 1, -1, -1):
            out[d] = acc
            acc *= max(new_shape[d], 1)
        return tuple(out)

    new_strides = [0] * len(new_shape)
    view_d = len(new_shape) - 1
    chunk_base_stride = strides[-1]  # stride of the innermost dim of the current chunk
    tensor_numel = 1
    view_numel = 1
    for tensor_d in range(len(shape) - 1, -1, -1):
        tensor_numel *= shape[tensor_d]
        # A chunk is a run of old dims that is contiguous *with respect to each
        # other*. It ends where the next-outer dim does not continue the run.
        chunk_ends = tensor_d == 0 or (
            shape[tensor_d - 1] != 1 and strides[tensor_d - 1] != tensor_numel * chunk_base_stride
        )
        if chunk_ends:
            # Lay the new dims over this chunk, innermost first, until they hold
            # exactly as many elements (size-1 new dims ride along for free).
            while view_d >= 0 and (view_numel < tensor_numel or new_shape[view_d] == 1):
                new_strides[view_d] = view_numel * chunk_base_stride
                view_numel *= new_shape[view_d]
                view_d -= 1
            if view_numel != tensor_numel:
                return None  # a new dim straddles two chunks: needs a copy
            if tensor_d > 0:
                chunk_base_stride = strides[tensor_d - 1]
                tensor_numel = 1
                view_numel = 1
    if view_d != -1:
        return None
    return tuple(new_strides)


# ---------------------------------------------------------------------------
# Exercise 4: a tiled matmul and its memory traffic
# ---------------------------------------------------------------------------
def tiled_matmul(A: np.ndarray, B: np.ndarray, tm: int, tn: int, tk: int) -> tuple[np.ndarray, int]:
    """C = A @ B computed tile by tile, counting the elements read from memory.

    Output-stationary tiling, the loop nest of HW3's MatmulTiled: for every
    tm x tn tile of C (rows i0:i0+tm, cols j0:j0+tn), keep an accumulator,
    and for every k0 in steps of tk load the A tile A[i0:i0+tm, k0:k0+tk] and
    the B tile B[k0:k0+tk, j0:j0+tn], then accumulate their product. Edge
    tiles are ragged (smaller), never padded.

    Args:
        A: (M, K) float array. B: (K, N) float array. tm, tn, tk: tile sizes >= 1.
    Returns:
        (C, loads): C is (M, N) float64 and equals A @ B to 1e-10; loads is
        the total number of A and B elements loaded, summed over every tile load.
    Raises:
        ValueError if the inner dimensions differ.
    Constraints:
        Loop over tiles only, not over individual elements; use @ on tiles.
    """
    M, K = A.shape
    K2, N = B.shape
    if K != K2:
        raise ValueError("inner dimensions differ")
    C = np.zeros((M, N), dtype=np.result_type(A, B, np.float64))
    loads = 0
    for i0 in range(0, M, tm):
        for j0 in range(0, N, tn):
            acc = np.zeros((min(tm, M - i0), min(tn, N - j0)), dtype=C.dtype)  # stays "in registers"
            for k0 in range(0, K, tk):
                a = A[i0:i0 + tm, k0:k0 + tk]  # ragged at the edges: slicing clips
                b = B[k0:k0 + tk, j0:j0 + tn]
                loads += a.size + b.size  # every tile is fetched from "DRAM" once per use
                acc += a @ b
            C[i0:i0 + tm, j0:j0 + tn] = acc  # one store per output element
    return C, loads


def matmul_traffic(M: int, N: int, K: int, tm: int, tn: int, itemsize: int = 4) -> dict:
    # Each of the ceil(N/tn) column tiles of C re-reads all of A (M*K), and each
    # of the ceil(M/tm) row tiles re-reads all of B (K*N). tk only sets how the
    # reads are chunked, not how many there are.
    """Closed-form DRAM traffic and arithmetic intensity of the tiling above.

    Returns a dict with:
        "loads_bytes":  itemsize * (elements loaded by tiled_matmul; derive it,
                        notes §4.2). It does not depend on tk.
        "stores_bytes": itemsize * M * N (each output written once),
        "flops":        2 * M * N * K,
        "intensity":    flops / (loads_bytes + stores_bytes), in FLOP/byte.
    Example: M = N = K = 1024, 64 x 64 tiles, float32 -> intensity ~ 15.5.
    """
    load_elems = M * K * math.ceil(N / tn) + K * N * math.ceil(M / tm)
    loads = itemsize * load_elems
    stores = itemsize * M * N
    flops = 2 * M * N * K
    return {
        "loads_bytes": loads,
        "stores_bytes": stores,
        "flops": flops,
        "intensity": flops / (loads + stores),
    }


# ---------------------------------------------------------------------------
# Exercise 5: mergeable mean and variance (Chan, Golub and LeVeque 1979)
# ---------------------------------------------------------------------------
def merge_moments(a: tuple, b: tuple) -> tuple:
    """Combine the statistics of two disjoint groups of samples.

    Each argument is (n, mean, M2): the count, the mean, and M2 = sum of
    squared deviations from that group's own mean (so variance = M2 / n).
    mean and M2 may be floats or arrays of the same shape (per-feature stats).

    Returns:
        (n, mean, M2) of the union, exactly as if computed from all samples:
        n = n_a + n_b, delta = mean_b - mean_a,
        mean = mean_a + delta * n_b / n,
        M2 = M2_a + M2_b + delta^2 * n_a * n_b / n        (notes §4.4).
        Merging with an empty group (n = 0) returns the other group unchanged.
    """
    n_a, mean_a, m2_a = a
    n_b, mean_b, m2_b = b
    n = n_a + n_b
    if n == 0:
        return 0, mean_a, m2_a
    delta = np.asarray(mean_b, dtype=np.float64) - np.asarray(mean_a, dtype=np.float64)
    mean = mean_a + delta * (n_b / n)
    # The delta^2 term is the between-group sum of squares: without it, two
    # groups with different means look as tight as each group alone.
    m2 = m2_a + m2_b + delta * delta * (n_a * n_b / n)
    return n, mean, m2


def blocked_mean_var(x: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature mean and biased variance of x, computed block by block.

    Split the rows of x (N, D) into consecutive blocks of `block` rows (the
    last may be shorter), compute each block's (n, mean, M2) with a two-pass
    formula, and combine the blocks pairwise with merge_moments, like the
    tree in a GPU reduction or SyncBatchNorm across devices.

    Returns:
        (mean, var), each (D,) float64; var divides by N (BatchNorm's biased
        variance). Must match np.var(x.astype(np.float64), axis=0) to 1e-6
        relative even when |mean| >> std, where E[x^2] - E[x]^2 in float32
        returns garbage.
    """
    parts = []
    for s in range(0, x.shape[0], block):
        xb = x[s:s + block].astype(np.float64)
        mu = xb.mean(axis=0)
        parts.append((xb.shape[0], mu, ((xb - mu) ** 2).sum(axis=0)))  # two-pass inside a block
    while len(parts) > 1:  # pairwise tree, like a parallel reduction
        merged = [merge_moments(parts[i], parts[i + 1]) for i in range(0, len(parts) - 1, 2)]
        if len(parts) % 2:
            merged.append(parts[-1])
        parts = merged
    n, mean, m2 = parts[0]
    return np.asarray(mean, dtype=np.float64), np.asarray(m2 / n, dtype=np.float64)


# ---------------------------------------------------------------------------
# Exercise 6: memory transactions of a warp, and of a CUDA compact kernel
# ---------------------------------------------------------------------------
def warp_transactions(byte_addresses: np.ndarray, segment: int = 32, warp: int = 32) -> int:
    """Count the memory transactions needed to serve one load per thread.

    Thread t (t = 0, 1, ...) reads the item at byte_addresses[t]. Threads
    t // warp form a warp (the last warp may be partial). A warp's load is
    served by one transaction per distinct aligned `segment`-byte segment it
    touches (32 bytes on compute capability >= 6.0; notes §5.2). Assume
    every item lies inside one segment.

    Returns:
        The total number of transactions over all warps (int).
    """
    addr = np.asarray(byte_addresses, dtype=np.int64).ravel()
    if addr.size == 0:
        return 0
    seg = addr // segment
    warp_id = np.arange(addr.size) // warp  # thread t belongs to warp t // 32
    # Distinct (warp, segment) pairs = transactions: one per segment a warp touches.
    return int(np.unique(np.stack([warp_id, seg], axis=1), axis=0).shape[0])


def compact_kernel_transactions(
    shape: tuple[int, ...], strides: tuple[int, ...], offset: int = 0, itemsize: int = 4, segment: int = 32
) -> tuple[int, int]:
    # Thread gid writes out[gid] (contiguous) and reads in[offset(gid)], where
    # offset(gid) is the storage offset of the gid-th element in row-major order.
    """(read, write) transactions of a one-thread-per-element CUDA compact kernel.

    Thread gid (0 <= gid < size) computes the multi-index of output element
    gid in row-major order, reads the input at its strided storage offset and
    writes out[gid]. Both buffers start at a segment-aligned address (cudaMalloc
    returns 256-byte aligned pointers). Use warp_transactions with warps of 32.

    Returns:
        (reads, writes) as ints.
    Example: compacting the transpose of a contiguous 64 x 64 float32 matrix
    costs 4096 read transactions but only 512 write transactions.
    """
    src = strided_offsets(shape, strides, offset).ravel() * itemsize
    dst = np.arange(src.size, dtype=np.int64) * itemsize
    return warp_transactions(src, segment), warp_transactions(dst, segment)


# ---------------------------------------------------------------------------
# Exercise 7: convolution as one matmul over a strided im2col view
# ---------------------------------------------------------------------------
def im2col_view(x: np.ndarray, kh: int, kw: int, stride: int = 1) -> np.ndarray:
    """All kh x kw windows of an NHWC image batch, as a zero-copy view.

    Args:
        x: (N, H, W, C) array (any strides).
        kh, kw: window height and width; stride: step between windows.
    Returns:
        A read-only view of shape (N, Ho, Wo, kh, kw, C) with
        Ho = (H - kh) // stride + 1, Wo = (W - kw) // stride + 1, whose
        element [n, i, j, p, q, c] is x[n, i*stride + p, j*stride + q, c].
        It must share memory with x (np.shares_memory is True): build it with
        np.lib.stride_tricks.as_strided from x.strides (bytes!).
    """
    N, H, W, C = x.shape
    Ho = (H - kh) // stride + 1
    Wo = (W - kw) // stride + 1
    sN, sH, sW, sC = x.strides  # bytes
    # Window (n, i, j) starts at pixel (i*stride, j*stride); inside it, (p, q, c)
    # moves by the ordinary strides. No data is copied.
    return np.lib.stride_tricks.as_strided(
        x,
        shape=(N, Ho, Wo, kh, kw, C),
        strides=(sN, sH * stride, sW * stride, sH, sW, sC),
        writeable=False,
    )


def conv2d_im2col(x: np.ndarray, w: np.ndarray, stride: int = 1, padding: int = 0) -> np.ndarray:
    """2-D convolution (cross-correlation, as in every DL library) by im2col.

    Args:
        x: (N, H, W, Cin) input. w: (kh, kw, Cin, Cout) weights (needle's
        layout). stride >= 1; padding >= 0 zeros on each side of H and W.
    Returns:
        (N, Ho, Wo, Cout) with Ho = (H + 2*padding - kh) // stride + 1 (and Wo
        likewise), equal to torch.nn.functional.conv2d on the NCHW-permuted
        tensors.
    Constraints:
        Pad, take im2col_view, reshape it to (N*Ho*Wo, kh*kw*Cin) and do ONE
        matmul with w reshaped to (kh*kw*Cin, Cout). No Python loops over
        output positions or kernel offsets.
    """
    kh, kw, cin, cout = w.shape
    if padding:
        x = np.pad(x, ((0, 0), (padding, padding), (padding, padding), (0, 0)))
    cols = im2col_view(x, kh, kw, stride)  # (N, Ho, Wo, kh, kw, Cin), a view
    N, Ho, Wo = cols.shape[:3]
    # The reshape copies (the view is not compact): this is the kh*kw memory blow-up.
    out = cols.reshape(N * Ho * Wo, kh * kw * cin) @ w.reshape(kh * kw * cin, cout)
    return out.reshape(N, Ho, Wo, cout)


# ---------------------------------------------------------------------------
# Exercise 8: a caching device allocator (PyTorch CUDACachingAllocator rules)
# ---------------------------------------------------------------------------
KiB = 1024
MiB = 1024 * KiB
MIN_BLOCK = 512          # every block size is a multiple of this
SMALL_SIZE = 1 * MiB     # requests up to this go to the small pool
SMALL_BUFFER = 2 * MiB   # small-pool segments are this big
MIN_LARGE_ALLOC = 10 * MiB
ROUND_LARGE = 2 * MiB
LARGE_BUFFER = 20 * MiB  # requests in (1 MiB, 10 MiB) get a segment this big


@dataclass(eq=False)
class Block:
    """A range [addr, addr + size) inside one device segment."""

    stream: int
    size: int
    addr: int
    segment: int
    allocated: bool = False
    prev: Optional["Block"] = None
    next: Optional["Block"] = None


class CachingAllocator:
    """A model of PyTorch's CUDA caching allocator (notes §6; code reading).

    "Device memory" is simulated: a segment is a range handed out by a bump
    pointer that starts at address 0 and never reuses addresses; creating one
    is a device malloc (cudaMalloc), and releasing one is a device free.

    Rules, all from c10/cuda/CUDACachingAllocator.cpp:
      1. Round every request up to a multiple of MIN_BLOCK (min MIN_BLOCK).
      2. Rounded sizes <= SMALL_SIZE use the small pool, larger ones the large
         pool. Pools are per stream: a block freed on stream s is reused only
         by requests on stream s, and only within its own pool.
      3. Reuse the cached free block of the right stream and pool with the
         smallest size >= the request (best fit); ties go to the lower address.
      4. With no fit, device-malloc a segment of SMALL_BUFFER if the request is
         <= SMALL_SIZE, LARGE_BUFFER if it is < MIN_LARGE_ALLOC, otherwise the
         request rounded up to a multiple of ROUND_LARGE.
         If `capacity` is set and reserved + segment > capacity, first release
         every cached segment that is one whole free block (as empty_cache),
         then retry once; if it still does not fit, raise MemoryError (the
         released segments stay released; allocated_bytes does not change).
      5. Split the chosen block when the remainder is >= MIN_BLOCK (small
         pool) or > SMALL_SIZE (large pool). The allocation takes the low
         addresses [addr, addr + request); the remainder becomes a new free
         block right after it. Unsplit, the caller gets the whole block.
      6. free(block) returns it to its pool and merges it with a free
         neighbour on either side. Freeing a block that is not allocated
         raises ValueError.
      7. empty_cache() device-frees every segment that is one whole free block.

    Attributes (read by the tests):
        allocated_bytes: sum of the sizes of allocated blocks (block.size, so
            an unsplit 12 MiB block counts 12 MiB even for an 11 MiB request).
        reserved_bytes: sum of the sizes of live segments.
        num_device_mallocs, num_device_frees: counters.
    """
    def __init__(self, capacity: Optional[int] = None):
        self.capacity = capacity
        self.allocated_bytes = 0
        self.reserved_bytes = 0
        self.num_device_mallocs = 0
        self.num_device_frees = 0
        self._pools: dict[tuple[int, bool], list[Block]] = {}  # (stream, is_small) -> cached free blocks
        self._segments: dict[int, tuple[int, bool]] = {}      # segment id -> (size, is_small)
        self._next_addr = 0
        self._next_segment = 0

    @staticmethod
    def round_size(size: int) -> int:
        return max(MIN_BLOCK, MIN_BLOCK * ((size + MIN_BLOCK - 1) // MIN_BLOCK))

    @staticmethod
    def allocation_size(size: int) -> int:
        if size <= SMALL_SIZE:
            return SMALL_BUFFER
        if size < MIN_LARGE_ALLOC:
            return LARGE_BUFFER
        return ROUND_LARGE * ((size + ROUND_LARGE - 1) // ROUND_LARGE)

    def _pool(self, b: Block) -> list[Block]:
        return self._pools.setdefault((b.stream, self._segments[b.segment][1]), [])

    def _device_malloc(self, nbytes: int, small: bool, stream: int) -> Block:
        if self.capacity is not None and self.reserved_bytes + nbytes > self.capacity:
            self.empty_cache()  # release every unsplit cached segment, then retry once
            if self.reserved_bytes + nbytes > self.capacity:
                raise MemoryError(
                    f"out of memory: need {nbytes} bytes, {self.reserved_bytes} reserved of {self.capacity}"
                )
        seg = self._next_segment
        self._next_segment += 1
        self._segments[seg] = (nbytes, small)
        self.reserved_bytes += nbytes
        self.num_device_mallocs += 1
        block = Block(stream=stream, size=nbytes, addr=self._next_addr, segment=seg)
        self._next_addr += nbytes  # a bump pointer: device addresses are never reused
        return block

    def malloc(self, size: int, stream: int = 0) -> Block:
        """Return an allocated Block of at least `size` bytes (ValueError if size <= 0)."""
        if size <= 0:
            raise ValueError("size must be positive")
        size = self.round_size(size)
        small = size <= SMALL_SIZE
        pool = self._pools.setdefault((stream, small), [])
        fits = [b for b in pool if b.size >= size]
        if fits:
            # Best fit: the smallest cached block that fits; ties go to the lower address.
            block = min(fits, key=lambda b: (b.size, b.addr))
            pool.remove(block)
        else:
            block = self._device_malloc(self.allocation_size(size), small, stream)
        remaining = block.size - size
        if (remaining >= MIN_BLOCK) if small else (remaining > SMALL_SIZE):
            # The allocation takes the low addresses; the tail goes back to the pool.
            rest = Block(stream=stream, size=remaining, addr=block.addr + size,
                         segment=block.segment, prev=block, next=block.next)
            if block.next is not None:
                block.next.prev = rest
            block.next = rest
            block.size = size
            pool.append(rest)
        block.allocated = True
        self.allocated_bytes += block.size  # an unsplit block counts in full
        return block

    def free(self, block: Block) -> None:
        if not block.allocated:
            raise ValueError("double free (or a block this allocator did not hand out)")
        block.allocated = False
        self.allocated_bytes -= block.size
        pool = self._pool(block)
        prev, nxt = block.prev, block.next
        if prev is not None and not prev.allocated:  # [prev block] -> one block at prev.addr
            pool.remove(prev)
            block.addr, block.size, block.prev = prev.addr, block.size + prev.size, prev.prev
            if block.prev is not None:
                block.prev.next = block
        if nxt is not None and not nxt.allocated:    # [block next] -> one block
            pool.remove(nxt)
            block.size, block.next = block.size + nxt.size, nxt.next
            if block.next is not None:
                block.next.prev = block
        pool.append(block)

    def empty_cache(self) -> None:
        for pool in self._pools.values():
            for b in list(pool):
                if b.prev is None and b.next is None:  # the whole segment is one free block
                    pool.remove(b)
                    self.reserved_bytes -= self._segments.pop(b.segment)[0]
                    self.num_device_frees += 1
