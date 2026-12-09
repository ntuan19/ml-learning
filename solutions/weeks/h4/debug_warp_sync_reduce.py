"""Debug drill D2: a block sum with a hand-unrolled last warp.

Setting: one thread block of B threads sums 2B numbers. Each thread adds two inputs into
shared memory, a barrier-separated tree halves the partial sums down to 64, and the last
32 threads finish with an unrolled tail "that needs no barrier, because a warp runs in
lockstep". This file runs the kernel on a tiny simulator of one block: every thread is a
Python generator, every `yield` is a barrier (__syncthreads() here, and inside the tail it
would stand for __syncwarp()), and between two barriers the scheduler runs the threads one
after another, in lane order or in reverse lane order. Both orders are legal on any GPU
since Volta, which schedules the threads of a warp independently.

Symptom: the tree part is correct when you print it, yet the final sum is wrong: too small
in lane order and too large in reverse order. The same kernel "always worked" on a Pascal
GPU with an older compiler. Find the one silent bug and fix it, so that both orders give
np.sum. Run `python weeks/h4/debug_warp_sync_reduce.py`.
"""
import numpy as np


def run_block(kernel, block_dim, order, *args):
    """Run kernel(tid, block_dim, *args), a generator, for every thread of one block."""
    live = [kernel(t, block_dim, *args) for t in range(block_dim)]
    if order == "reverse":
        live = live[::-1]
    while live:  # one round = everyone runs up to its next barrier
        still = []
        for thread in live:
            try:
                next(thread)
                still.append(thread)
            except StopIteration:
                pass
        live = still


def reduce_kernel(tid, block_dim, x, sdata, out):
    sdata[tid] = x[tid] + x[tid + block_dim]
    yield  # __syncthreads()
    s = block_dim // 2
    while s > 32:
        if tid < s:
            sdata[tid] += sdata[tid + s]
        yield  # __syncthreads()
        s //= 2
    if tid < 32:  # FIX: lanes are NOT in lockstep since Volta; sync between every read and write
        for off in (32, 16, 8, 4, 2, 1):
            v = sdata[tid] + sdata[tid + off]
            yield  # __syncwarp(): every lane has read before anyone overwrites
            sdata[tid] = v
            yield  # __syncwarp(): every write is visible before the next read
    if tid == 0:
        out[0] = sdata[0]


def block_sum(x: np.ndarray, block_dim: int, order: str = "forward") -> float:
    """Sum of x (length 2 * block_dim, block_dim a power of two >= 64) on one simulated block."""
    sdata = np.zeros(block_dim)
    out = np.zeros(1)
    run_block(reduce_kernel, block_dim, order, np.asarray(x, float), sdata, out)
    return float(out[0])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for block_dim in (64, 128, 256):
        x = rng.integers(0, 10, size=2 * block_dim).astype(float)  # integers: every sum is exact
        print(block_dim, "np.sum", x.sum(), "forward", block_sum(x, block_dim), "reverse", block_sum(x, block_dim, "reverse"))
