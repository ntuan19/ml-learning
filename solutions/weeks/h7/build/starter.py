"""Week H7 build (reference solution): a pipelined weight-stationary systolic
array, and a fused dense + bias + ReLU kernel for the NKI CPU simulator.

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
        R, C = self.rows, self.cols
        L = R
        load_done, start = [], []
        for i in range(T):
            drained = start[i - 2] + M + R + C - 2 if i >= 2 else 0   # slot i % 2 is free again
            bus = load_done[i - 1] if i >= 1 else 0
            load_done.append(max(bus, drained) + L)
            prev = start[i - 1] + M if i >= 1 else 0
            start.append(max(prev, load_done[i]))
        return load_done, start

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
            # A weight load commits at load_done; the slot's old tile must have left.
            while nxt < T and commits[nxt][0] <= t:
                i = commits[nxt][1]
                s = i % 2
                assert owner[s] < 0 or not (at == owner[s]).any(), "weight hazard: slot still in use"
                k0, n0 = tile_k0[i], tile_n0[i]
                slots[s] = Wp[k0:k0 + R, n0:n0 + C]
                owner[s] = i
                nxt += 1
            # Activations shift right; array row k sees stream row t - k (the skew).
            a[:, 1:] = a[:, :-1]
            at[:, 1:] = at[:, :-1]
            g = t - kr
            gi = np.clip(g, 0, total - 1)
            tg = np.where(g >= 0, tag[gi], -1)
            a[:, 0] = np.where(tg >= 0, Xp[m_of[gi], tile_k0[tg] + kr], 0)
            at[:, 0] = tg
            # Each PE multiplies by the weight slot of its activation's tile.
            w = np.where((at % 2) == 0, slots[0], slots[1])
            prod = np.where(at >= 0, a * w, 0)
            p[1:] = p[:-1] + prod[1:]                                   # partial sums shift down
            p[0] = prod[0]
            # Count PEs that multiply real (unpadded) data.
            active[t] = int(((at >= 0) & real_rows[at, kr[:, None]] & real_cols[at, cols[None, :]]).sum())
            # Bottom row: column n emits stream row t - (R - 1) - n.
            g = t - (R - 1) - cols
            gc = np.clip(g, 0, total - 1)
            tgc = np.where(g >= 0, tag[gc], -1)
            e = tgc >= 0
            if e.any():
                Y[m_of[gc[e]], tile_n0[tgc[e]] + cols[e]] += p[R - 1, e]   # accumulate over K tiles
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
        K, M = xT.shape
        K_, N = w.shape
        assert K == K_, "contraction dims must match"
        TILE_K = nl.tile_size.pmax                   # 128 partitions
        TILE_N = nl.tile_size.gemm_stationary_fmax   # 128: weights are stationary
        TILE_M = nl.tile_size.gemm_moving_fmax       # 512: activations stream
        assert K % TILE_K == 0 and N % TILE_N == 0 and M % TILE_M == 0
        yT = nl.ndarray((N, M), dtype=xT.dtype, buffer=nl.shared_hbm)
        for n in nl.affine_range(N // TILE_N):
            b_tile = nl.ndarray((TILE_N, 1), dtype=b.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=b_tile, src=b[n * TILE_N:(n + 1) * TILE_N, 0:1])
            for m in nl.affine_range(M // TILE_M):
                acc = nl.ndarray((TILE_N, TILE_M), dtype=nl.float32, buffer=nl.psum)
                for k in nl.affine_range(K // TILE_K):
                    w_tile = nl.ndarray((TILE_K, TILE_N), dtype=w.dtype, buffer=nl.sbuf)
                    x_tile = nl.ndarray((TILE_K, TILE_M), dtype=xT.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=w_tile, src=w[k * TILE_K:(k + 1) * TILE_K, n * TILE_N:(n + 1) * TILE_N])
                    nisa.dma_copy(dst=x_tile, src=xT[k * TILE_K:(k + 1) * TILE_K, m * TILE_M:(m + 1) * TILE_M])
                    nisa.nc_matmul(dst=acc, stationary=w_tile, moving=x_tile)   # acc += w_tile.T @ x_tile
                y_tile = nl.ndarray((TILE_N, TILE_M), dtype=yT.dtype, buffer=nl.sbuf)
                nisa.activation(dst=y_tile, op=nl.relu, data=acc, bias=b_tile)  # PSUM -> ScalarE -> SBUF
                nisa.dma_copy(dst=yT[n * TILE_N:(n + 1) * TILE_N, m * TILE_M:(m + 1) * TILE_M], src=y_tile)
        return yT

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
