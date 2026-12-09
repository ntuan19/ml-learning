"""Grade the Week H7 build.

    python weeks/h7/build/evaluate.py                       # Part A: the systolic array
    python weeks/h7/build/evaluate.py --nki                 # Part A and Part B (NKI simulator)
    python weeks/h7/build/evaluate.py --starter path/to/starter.py

Part A imports your SystolicArray and checks, on shapes it picks itself:
  1. exact integer results (int8-range inputs, int32 accumulators) and float32
     results within 1e-5 of NumPy, relative to the largest output;
  2. stats["cycles"] equal to the BUILD.md timeline, len(stats["active"]) equal
     to cycles and sum(stats["active"]) equal to M * K * N;
  3. a 512 x 256 x 256 matmul on the 128 x 128 array simulated in <= 5 s.
Part B runs your dense_relu kernel on the NKI CPU simulator (Linux x86_64 with
the `nki` package) and checks np.allclose(out, ref, atol=1e-4, rtol=1e-2), the
tolerance of the NKI matmul tutorial.
Prints `build target: PASS` or `build target: FAIL`.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEED_LIMIT_S = 5.0
REL_TOL = 1e-5


def timeline(M: int, K: int, N: int, R: int, C: int) -> int:
    """The BUILD.md timeline, written out independently of your code."""
    T = math.ceil(K / R) * math.ceil(N / C)
    load, start = [0] * T, [0] * T
    for i in range(T):
        drained = start[i - 2] + M + R + C - 2 if i >= 2 else 0
        load[i] = max(load[i - 1] if i else 0, drained) + R
        start[i] = max(start[i - 1] + M if i else 0, load[i])
    return start[-1] + M + R + C - 2


def load_starter(path: Path):
    spec = importlib.util.spec_from_file_location("h7_starter", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def part_a(mod) -> bool:
    rng = np.random.default_rng(2026)
    ok = True
    int_cases = [(5, 3, 4, 4, 4), (7, 9, 10, 4, 4), (20, 13, 6, 4, 4), (8, 256, 256, 128, 128),
                 (64, 200, 300, 128, 128), (2, 300, 130, 128, 128)]
    print(f"{'shape (M,K,N) on RxC':<28}{'exact':>7}{'cycles':>9}{'expected':>10}{'active ok':>11}")
    for M, K, N, R, C in int_cases:
        X = rng.integers(-128, 128, (M, K))
        W = rng.integers(-128, 128, (K, N))
        try:
            Y, st = mod.SystolicArray(R, C, np.int32).matmul(X, W)
            exact = bool(np.array_equal(np.asarray(Y, dtype=np.int64), X @ W))
            cyc = int(st["cycles"])
            act = np.asarray(st["active"])
            act_ok = len(act) == cyc and int(act.sum()) == M * K * N
        except Exception as e:  # noqa: BLE001 - report any failure as FAIL
            print(f"({M},{K},{N}) on {R}x{C}: error {type(e).__name__}: {e}")
            ok = False
            continue
        exp = timeline(M, K, N, R, C)
        print(f"({M},{K},{N}) on {R}x{C}".ljust(28) + f"{str(exact):>7}{cyc:>9}{exp:>10}{str(act_ok):>11}")
        ok &= exact and cyc == exp and act_ok
    # Float32 accuracy and speed on the timed shape.
    X = rng.standard_normal((512, 256)).astype(np.float32)
    W = rng.standard_normal((256, 256)).astype(np.float32)
    try:
        t0 = time.perf_counter()
        Y, st = mod.SystolicArray(128, 128, np.float32).matmul(X, W)
        dt = time.perf_counter() - t0
        ref = X.astype(np.float64) @ W.astype(np.float64)
        rel = float(np.abs(np.asarray(Y, dtype=np.float64) - ref).max() / np.abs(ref).max())
        util = float(st["utilization"])
        cyc = int(st["cycles"])
    except Exception as e:  # noqa: BLE001
        print(f"float32 512x256x256: error {type(e).__name__}: {e}")
        return False
    exp = timeline(512, 256, 256, 128, 128)
    util_ok = abs(util - 512 * 256 * 256 / (128 * 128 * cyc)) < 1e-9
    print(f"float32 (512,256,256) on 128x128: rel error {rel:.2e} (<= {REL_TOL:g}), "
          f"cycles {cyc} (expected {exp}), utilization {util:.4f}, simulated in {dt:.2f} s (<= {SPEED_LIMIT_S:g} s)")
    ok &= rel <= REL_TOL and cyc == exp and util_ok and dt <= SPEED_LIMIT_S
    return bool(ok)


def part_b(mod) -> bool | None:
    try:
        import nki  # noqa: F401
    except ImportError:
        print("Part B: SKIPPED. It needs the `nki` package on Linux x86_64 (Colab works); see BUILD.md.")
        return None
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    ok = True
    for K, M, N in ((256, 512, 256), (128, 1024, 128)):
        try:
            r = mod.run_nki_dense_relu(K=K, M=M, N=N, seed=K + M + N)
        except Exception as e:  # noqa: BLE001
            print(f"Part B ({K},{M},{N}): error {type(e).__name__}: {e}")
            return False
        print(f"Part B xT ({K},{M}), w ({K},{N}): max |err| {r['max_abs_err']:.2e}, allclose {r['allclose']}")
        ok &= bool(r["allclose"])
    return bool(ok)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--starter", default=str(HERE / "starter.py"))
    ap.add_argument("--nki", action="store_true", help="also grade Part B on the NKI CPU simulator")
    args = ap.parse_args()
    mod = load_starter(Path(args.starter))
    a = part_a(mod)
    print(f"Part A (systolic array): {'PASS' if a else 'FAIL'}")
    b = part_b(mod) if args.nki else None
    if args.nki and b is not None:
        print(f"Part B (NKI dense + bias + ReLU): {'PASS' if b else 'FAIL'}")
    passed = a and (b is not False)
    if args.nki and b is None:
        print("build target: Part A PASS, Part B not run" if a else "build target: FAIL")
        return 0 if a else 1
    print(f"build target: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
