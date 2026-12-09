"""Week H3 exercises: inside an NN library and its array backends.

Implement each function, then grade yourself:

    pytest weeks/h3 -q                     # all tests (exercises + debug drills)
    pytest weeks/h3 -k view_strides        # one exercise
    python check.py weeks/h3               # the gate

Rules: NumPy and the standard library only (PyTorch appears in the tests as a
reference, not here). DLSys HW2 and HW3 have their own tests; these exercises
cover what they leave out: NumPy/PyTorch view semantics that needle skips
(negative steps, integer indexing, view-or-copy reshapes), the memory traffic
of tiling and coalescing, mergeable statistics, im2col, and the caching
allocator that sits under every PyTorch tensor. The numbers go up with the
difficulty. Lecture notes: weeks/h3/notes.md. Paper guide: papers/pytorch.md.

Conventions: shapes and strides are tuples of ints; strides and offsets count
ELEMENTS (as in needle's NDArray), not bytes, unless a name says `bytes`.
"""

import math  # noqa: F401  (you will want math.prod and math.ceil)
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
    raise NotImplementedError("Exercise 1: strided_offsets")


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
    raise NotImplementedError("Exercise 2: index_view")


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
    raise NotImplementedError("Exercise 3: view_strides")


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
    raise NotImplementedError("Exercise 4: tiled_matmul")


def matmul_traffic(M: int, N: int, K: int, tm: int, tn: int, itemsize: int = 4) -> dict:
    """Closed-form DRAM traffic and arithmetic intensity of the tiling above.

    Returns a dict with:
        "loads_bytes":  itemsize * (elements loaded by tiled_matmul; derive it,
                        notes §4.2). It does not depend on tk.
        "stores_bytes": itemsize * M * N (each output written once),
        "flops":        2 * M * N * K,
        "intensity":    flops / (loads_bytes + stores_bytes), in FLOP/byte.
    Example: M = N = K = 1024, 64 x 64 tiles, float32 -> intensity ~ 15.5.
    """
    raise NotImplementedError("Exercise 4: matmul_traffic")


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
    raise NotImplementedError("Exercise 5: merge_moments")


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
    raise NotImplementedError("Exercise 5: blocked_mean_var")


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
    raise NotImplementedError("Exercise 6: warp_transactions")


def compact_kernel_transactions(
    shape: tuple[int, ...], strides: tuple[int, ...], offset: int = 0, itemsize: int = 4, segment: int = 32
) -> tuple[int, int]:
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
    raise NotImplementedError("Exercise 6: compact_kernel_transactions")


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
    raise NotImplementedError("Exercise 7: im2col_view")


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
    raise NotImplementedError("Exercise 7: conv2d_im2col")


# ---------------------------------------------------------------------------
# Exercise 8: a caching device allocator (PyTorch's CUDACachingAllocator rules)
# ---------------------------------------------------------------------------
KiB = 1024
MiB = 1024 * KiB
MIN_BLOCK = 512          # every block size is a multiple of this
SMALL_SIZE = 1 * MiB     # (rounded) requests up to this go to the small pool
SMALL_BUFFER = 2 * MiB   # small-pool segments are this big
MIN_LARGE_ALLOC = 10 * MiB
ROUND_LARGE = 2 * MiB
LARGE_BUFFER = 20 * MiB  # requests in (1 MiB, 10 MiB) get a segment this big


@dataclass(eq=False)
class Block:
    """A range [addr, addr + size) inside one device segment (provided; do not change).

    prev/next link the blocks of the same segment in address order, so a
    segment that is one unsplit block has prev = next = None.
    """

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
        raise NotImplementedError("Exercise 8: CachingAllocator")

    def malloc(self, size: int, stream: int = 0) -> Block:
        """Return an allocated Block of at least `size` bytes (ValueError if size <= 0)."""
        raise NotImplementedError("Exercise 8: CachingAllocator.malloc")

    def free(self, block: Block) -> None:
        raise NotImplementedError("Exercise 8: CachingAllocator.free")

    def empty_cache(self) -> None:
        raise NotImplementedError("Exercise 8: CachingAllocator.empty_cache")
