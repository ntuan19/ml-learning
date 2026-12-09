"""Week H7 build: a pipelined weight-stationary systolic array, and a fused
dense + bias + ReLU kernel for the NKI CPU simulator.

Fill in the three TODO blocks: SystolicArray.schedule, the per-cycle loop in
SystolicArray.matmul, and the body of dense_relu_kernel. Everything else
(padding, tiling, the stream bookkeeping, the experiments) is done for you.

Part A runs anywhere (NumPy only):
    python weeks/h7/build/starter.py                 # experiments, results JSON
    python weeks/h7/build/evaluate.py                # grades Part A
Part B needs Linux x86_64 with the `nki` package (Colab works):
    python weeks/h7/build/evaluate.py --nki          # grades Part B too

Handout: weeks/h7/build/BUILD.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Part A: the systolic array
# ---------------------------------------------------------------------------
class SystolicArray:
    """A rows x cols weight-stationary systolic array with double-buffered weights.

    Timing model (BUILD.md, "The machine"):
      * Loading one weight tile takes `rows` cycles (one row per cycle).
      * Each PE has two weight slots. Tile i uses slot i % 2, so tile i's
        weights may only start loading once tile i - 2 has fully left the
        array, and once tile i - 1's load is done (one weight bus).
      * Tile i starts streaming when its weights are loaded and the previous
        tile's last row has entered (one input row per cycle).
      * A row streamed at cycle s leaves column n of the bottom row at
        cycle s + (rows - 1) + n.
    """

    def __init__(self, rows: int = 128, cols: int = 128, acc_dtype=np.float32):
        self.rows, self.cols, self.acc_dtype = rows, cols, np.dtype(acc_dtype)

    # -- schedule -----------------------------------------------------------
    def schedule(self, M: int, T: int) -> tuple[list[int], list[int]]:
        """Return (load_done, start) cycles for T tiles of M streamed rows each."""
        # TODO (BUILD.md, "The machine"): fill load_done[i] and start[i] for
        # i = 0 .. T - 1 with the three rules in the class docstring:
        #   load_done[i] = max(load_done[i-1], drained[i-2]) + rows
        #   start[i]     = max(start[i-1] + M, load_done[i])
        # where drained[j] = start[j] + M + rows + cols - 2 is the cycle in which
        # tile j's last activation has left the array (use 0 for missing terms).
        raise NotImplementedError("build: SystolicArray.schedule")

    # -- the simulation -----------------------------------------------------
    def matmul(self, X: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, dict]:
        """Compute X @ W by streaming X through every weight tile of W.

        Args:
            X: (M, K). W: (K, N). Any K and N: partial tiles are zero-padded.
        Returns:
            (Y, stats). Y is (M, N) in acc_dtype. stats has "cycles" (cycle of
            the last output + 1), "tiles", "active" (per-cycle count of PEs
            multiplying real data; sums to M * K * N) and "utilization".
        """
        R, C = self.rows, self.cols
        acc = self.acc_dtype
        M, K = X.shape
        K2, N = W.shape
        assert K == K2
        kt, nt = math.ceil(K / R), math.ceil(N / C)
        tiles = [(a, b) for b in range(nt) for a in range(kt)]          # K tiles innermost
        T = len(tiles)
        Wp = np.zeros((kt * R, nt * C), dtype=acc)
        Wp[:K, :N] = W
        Xp = np.zeros((M, kt * R), dtype=acc)
        Xp[:, :K] = X
        load_done, start = self.schedule(M, T)
        total = start[-1] + M + R + C - 2

        # The global input stream: stream row g enters at cycle g and belongs to
        # tile tag[g] (-1 for a bubble) and to row m_of[g] of X.
        tag = np.full(total, -1, dtype=np.int64)
        m_of = np.zeros(total, dtype=np.int64)
        for i, s in enumerate(start):
            tag[s:s + M] = i
            m_of[s:s + M] = np.arange(M)

        slots = np.zeros((2, R, C), dtype=acc)                          # two weight slots per PE
        owner = [-1, -1]                                                # which tile each slot holds
        a = np.zeros((R, C), dtype=acc)                                 # activations
        at = np.full((R, C), -1, dtype=np.int64)                        # tile tag of each activation
        p = np.zeros((R, C), dtype=acc)                                 # partial sums
        Y = np.zeros((M, nt * C), dtype=acc)                            # accumulators (padded columns)
        active = np.zeros(total, dtype=np.int64)
        kr = np.arange(R)
        cols = np.arange(C)
        tile_k0 = np.array([ka * R for ka, _ in tiles] + [0])           # index -1 (bubble) maps to 0
        tile_n0 = np.array([nb * C for _, nb in tiles] + [0])
        real_rows = np.zeros((T + 1, R), dtype=bool)                    # PE rows that hold real K
        real_cols = np.zeros((T + 1, C), dtype=bool)                    # PE columns that hold real N
        for i in range(T):
            real_rows[i] = tile_k0[i] + kr < K
            real_cols[i] = tile_n0[i] + cols < N
        commits = sorted((load_done[i], i) for i in range(T))
        nxt = 0
        for t in range(total):
            # TODO: one cycle of the array, vectorized over all R x C PEs
            # (no Python loop over PEs; BUILD.md gives a time budget).
            #  1. Commit every weight load whose load_done <= t into slot i % 2:
            #     slots[s] = Wp[tile_k0[i]:+R, tile_n0[i]:+C]; owner[s] = i.
            #     Assert first that no activation tagged owner[s] is still in the array.
            #  2. Shift a and at one column right. Array row k reads stream row
            #     g = t - k (the skew): a[k, 0] = Xp[m_of[g], tile_k0[tag[g]] + k],
            #     at[k, 0] = tag[g] (or 0 and -1 when g < 0 or tag[g] < 0).
            #  3. Every PE multiplies its activation by the weight in the slot of
            #     its activation's tile (at % 2); bubbles (at < 0) contribute 0.
            #  4. Shift partial sums down: p[k] = p[k-1] (last cycle) + prod[k].
            #  5. active[t] = number of PEs whose activation is real data and whose
            #     row and column are not padding (real_rows, real_cols).
            #  6. Bottom row: column n emits stream row g = t - (R - 1) - n; add
            #     p[R - 1, n] into Y[m_of[g], tile_n0[tag[g]] + n] (K tiles accumulate).
            raise NotImplementedError("build: SystolicArray.matmul cycle loop")
        stats = {
            "cycles": int(total),
            "tiles": T,
            "active": active,
            "utilization": M * K * N / (R * C * total),
        }
        return Y[:, :N], stats


def expected_cycles(M: int, K: int, N: int, rows: int = 128, cols: int = 128) -> int:
    """Closed form of SystolicArray.schedule for the common case (BUILD.md)."""
    T = math.ceil(K / rows) * math.ceil(N / cols)
    _, start = SystolicArray(rows, cols).schedule(M, T)
    return start[-1] + M + rows + cols - 2


# ---------------------------------------------------------------------------
# Part B: fused dense + bias + ReLU in NKI (runs on the NKI CPU simulator)
# ---------------------------------------------------------------------------
def dense_relu_reference(xT: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """yT = relu(w.T @ xT + b), computed in float64. Shapes: xT (K, M), w (K, N), b (N, 1)."""
    return np.maximum(w.astype(np.float64).T @ xT.astype(np.float64) + b.astype(np.float64), 0.0)


def make_dense_relu_kernel():
    """Return the @nki.jit kernel. Imports nki lazily so Part A runs without it."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    @nki.jit
    def dense_relu_kernel(xT, w, b):
        """yT[N, M] = relu(w.T @ xT + b): TPU v1's MatrixMultiply then Activate.

        xT: (K, M) activations, feature-major. w: (K, N) weights. b: (N, 1) fp32.
        K and N must be multiples of 128 and M a multiple of 512. Output
        features sit on the partition axis, so the bias is a per-partition
        [128, 1] vector that ScalarE adds for free while it reads PSUM.
        """
        # TODO (BUILD.md, Part B). Follow the tiled-matmul tutorial kernel:
        #  * tile sizes: nl.tile_size.pmax (K), gemm_stationary_fmax (N, the
        #    weights are stationary), gemm_moving_fmax (M, the activations move);
        #  * allocate yT (N, M) in nl.shared_hbm;
        #  * for each N tile: DMA the (128, 1) bias slice into SBUF;
        #    for each M tile: a (128, 512) fp32 PSUM tile; for each K tile:
        #    DMA a w tile and an xT tile into SBUF and nc_matmul(dst=psum,
        #    stationary=w_tile, moving=x_tile);
        #  * then one nisa.activation(op=nl.relu, data=psum, bias=b_tile) into an
        #    SBUF tile, and a DMA of that tile to yT.
        raise NotImplementedError("build: dense_relu_kernel")

    return dense_relu_kernel


def run_nki_dense_relu(K: int = 256, M: int = 512, N: int = 256, seed: int = 0) -> dict:
    """Run the kernel on the NKI CPU simulator and compare with the reference."""
    import nki

    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    rng = np.random.default_rng(seed)
    xT = rng.standard_normal((K, M)).astype(np.float32)
    w = (rng.standard_normal((K, N)) / np.sqrt(K)).astype(np.float32)
    b = rng.standard_normal((N, 1)).astype(np.float32)
    out = np.asarray(nki.simulate(make_dense_relu_kernel())(xT, w, b), dtype=np.float64)
    ref = dense_relu_reference(xT, w, b)
    return {
        "max_abs_err": float(np.abs(out - ref).max()),
        "allclose": bool(np.allclose(out, ref, atol=1e-4, rtol=1e-2)),
        "frac_zero": float((ref == 0).mean()),
    }


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/h7_build/results.json")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    arr = SystolicArray(128, 128)
    rows = []
    for M in (8, 32, 128, 256, 512, 1024):
        X = rng.standard_normal((M, 256)).astype(np.float32)
        W = rng.standard_normal((256, 256)).astype(np.float32)
        t0 = time.perf_counter()
        Y, st = arr.matmul(X, W)
        dt = time.perf_counter() - t0
        err = float(np.abs(Y - X @ W).max() / np.abs(X @ W).max())
        rows.append({"M": M, "K": 256, "N": 256, "cycles": st["cycles"],
                     "utilization": round(st["utilization"], 4), "rel_err": err, "seconds": round(dt, 3)})
        print(f"M={M:5d}  cycles={st['cycles']:6d}  utilization={st['utilization']:.3f}  "
              f"rel_err={err:.1e}  sim={dt:.2f}s")
    # Padding experiment: a 600 x 600 weight matrix on 128- and 256-wide arrays.
    for side in (128, 256):
        T = math.ceil(600 / side) ** 2
        print(f"600x600 on {side}x{side}: {T} tiles, {600 * 600 / (T * side * side):.1%} of loaded weights are real")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
