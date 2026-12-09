"""Debug drill D1: a GPU benchmark that reports impossible numbers. (FIXED VERSION)

Setting: `benchmark()` times a kernel the usual way: a few warm-up calls, then
`reps` back-to-back calls between two clock reads, divided by `reps`. On a GPU
(CUDA or Apple MPS), PyTorch launches kernels asynchronously, so `sync` is the
device's synchronize function (torch.cuda.synchronize or torch.mps.synchronize).

Symptom: on a GPU, `matmul_tflops(4096)` reports TFLOP/s far above the chip's
spec-sheet peak, and the time per call barely changes between n = 1024 and n = 4096, which is
64x the work. On the CPU, where nothing is asynchronous, the same
harness gives sensible numbers. Find the one silent bug and fix it.
Run `python weeks/h1/debug_bench_sync.py` on a GPU (Colab T4 or Apple MPS) to see it.
"""
from __future__ import annotations

import time
from typing import Callable


def benchmark(
    fn: Callable[[], object],
    sync: Callable[[], None],
    warmup: int = 3,
    reps: int = 20,
    clock: Callable[[], float] = time.perf_counter,
) -> float:
    """Seconds per call of fn(), averaged over `reps` back-to-back calls."""
    for _ in range(warmup):
        fn()
    sync()                       # start the clock on an idle device
    start = clock()
    for _ in range(reps):
        fn()
    sync()                       # FIX: wait for the queued kernels to finish BEFORE reading the clock
    elapsed = clock() - start
    return elapsed / reps


def achieved_tflops(flops: float, seconds: float) -> float:
    return flops / seconds / 1e12


def matmul_tflops(n: int, reps: int = 20) -> float:
    """Achieved TFLOP/s of an n x n x n matmul on the best available device."""
    import torch

    if torch.cuda.is_available():
        dev, sync = torch.device("cuda"), torch.cuda.synchronize
    elif torch.backends.mps.is_available():
        dev, sync = torch.device("mps"), torch.mps.synchronize
    else:
        dev, sync = torch.device("cpu"), (lambda: None)
    dtype = torch.float32 if dev.type == "cpu" else torch.float16
    a = torch.randn(n, n, device=dev, dtype=dtype)
    b = torch.randn(n, n, device=dev, dtype=dtype)
    return achieved_tflops(2 * n**3, benchmark(lambda: a @ b, sync, reps=reps))


if __name__ == "__main__":
    for n in (1024, 2048, 4096):
        print(f"n = {n}: {matmul_tflops(n):8.2f} TFLOP/s")
