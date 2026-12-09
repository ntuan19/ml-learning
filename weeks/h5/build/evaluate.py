"""Grade the Week H5 build from the JSON files that starter.py writes.

    python evaluate.py                                   # reads out/results_a.json and out/results_b.json
    python evaluate.py --results-a A.json --results-b B.json

Part A (FP32 ladder, any NVIDIA GPU): kernels 1-6 present and correct, TF32 off,
honest timing. It has no speed target. Part B (H100): your BF16 kernel reaches at
least 70% of cuBLAS at M = N = K = 4096 and 8192, measured in the same session,
with the plausibility checks below. Prints PASS or FAIL per check and the verdict.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

TARGET_RATIO = 0.70            # of cuBLAS, at both sizes
SIZES_B = (4096, 8192)
TOL_FP32 = 5e-5                # FP32 is about 1e-6 here; TF32 inputs give about 3e-4
TOL_BF16 = 4e-3                # bf16 output of an FP32-accumulated GEMM: about 1.7e-3
# Dense BF16 tensor-core peaks (TFLOP/s). NVIDIA's H100 page lists 1,979 (SXM) and
# 1,671 (NVL) with 2:4 sparsity, so dense is half. For PCIe we use 756.5, the dense
# FP16 peak Luo et al. (2024, Table VII) give for the 114-SM H800 PCIe.
H100_BF16_PEAK = {"SXM": 989.5, "NVL": 835.5, "PCIe": 756.5}
H100_FP32_PEAK = {"SXM": 67.0, "NVL": 60.0}   # non-tensor FP32, NVIDIA's H100 page


def h100_variant(device: str) -> str | None:
    if "H100" not in device:
        return None
    if "NVL" in device:
        return "NVL"
    if "PCIe" in device or "PCIE" in device:
        return "PCIe"
    if "HBM3" in device or "SXM" in device:
        return "SXM"
    return "unknown"


def flops_ok(entry_ms: float, reported: float, M: int, N: int, K: int) -> bool:
    expect = 2.0 * M * N * K / (entry_ms * 1e-3) / 1e12
    return math.isfinite(reported) and abs(reported - expect) <= 0.01 * expect


class Report:
    def __init__(self):
        self.ok = True

    def check(self, cond: bool, msg: str) -> bool:
        print(f"  {'PASS' if cond else 'FAIL'}  {msg}")
        self.ok &= bool(cond)
        return bool(cond)


def timing_ok(r: Report, res: dict) -> None:
    t = res.get("timing", {})
    r.check(t.get("timer") == "cuda_event", f"timed with CUDA events (got {t.get('timer')!r})")
    r.check(t.get("statistic") == "median" and t.get("reps", 0) >= 10 and t.get("warmup", 0) >= 1,
            f"median of >= 10 timed runs after warm-up (got {t.get('reps')} reps, {t.get('warmup')} warm-up)")
    r.check(t.get("l2_flush_bytes", 0) >= 100 << 20, "L2 flushed before each timed call (>= 100 MiB buffer)")


def grade_a(res: dict) -> bool:
    print("Part A: FP32 ladder")
    r = Report()
    dev = str(res.get("device", ""))
    r.check("cpu" not in dev.lower() and res.get("cuda") is not None, f"ran on a GPU ({dev})")
    timing_ok(r, res)
    s = res.get("settings", {})
    r.check(s.get("allow_tf32") is False and s.get("fp32_precision", "ieee") in ("ieee", "n/a"),
            "TF32 disabled for the cuBLAS baseline")
    M, N, K = res.get("M"), res.get("N"), res.get("K")
    r.check(M == N == K and isinstance(M, int) and M >= 4096, f"square problem of size >= 4096 (got {M}, {N}, {K})")
    kernels = res.get("kernels", {})
    for k in map(str, range(1, 7)):
        e = kernels.get(k)
        if not r.check(e is not None, f"kernel {k} present"):
            continue
        r.check(e["rel_err"] <= TOL_FP32, f"kernel {k} correct: rel err {e['rel_err']:.1e} <= {TOL_FP32:.0e}")
        r.check(flops_ok(e["ms"], e["tflops"], M, N, K), f"kernel {k} TFLOP/s = 2MNK / time")
    cb = res.get("cublas")
    if r.check(cb is not None, "cuBLAS FP32 baseline present"):
        r.check(cb["rel_err"] <= TOL_FP32,
                f"cuBLAS ran in true FP32: rel err {cb['rel_err']:.1e} (TF32 gives about 3e-4)")
        var = h100_variant(dev)
        if var in H100_FP32_PEAK:
            r.check(cb["tflops"] <= 1.05 * H100_FP32_PEAK[var], f"cuBLAS FP32 below the {var} FP32 peak")
        if "6" in kernels:
            print(f"  info  kernel 6 reaches {kernels['6']['tflops'] / cb['tflops']:.1%} of cuBLAS FP32")
    return r.ok


def grade_b(res: dict) -> bool:
    print("Part B: BF16 tensor-core GEMM on H100")
    r = Report()
    dev = str(res.get("device", ""))
    var = h100_variant(dev)
    r.check(var is not None, f"ran on an H100 (got {dev!r})")
    timing_ok(r, res)
    peak_hi = H100_BF16_PEAK.get(var, H100_BF16_PEAK["SXM"])
    peak_lo = H100_BF16_PEAK.get(var, H100_BF16_PEAK["PCIe"])
    runs = {r_["M"]: r_ for r_ in res.get("runs", []) if r_.get("M") == r_.get("N") == r_.get("K")}
    for S in SIZES_B:
        run = runs.get(S)
        if not r.check(run is not None, f"size {S} measured"):
            continue
        ratio = run["kernel_tflops"] / run["cublas_tflops"]
        r.check(flops_ok(run["kernel_ms"], run["kernel_tflops"], S, S, S), f"{S}: kernel TFLOP/s = 2MNK / time")
        r.check(flops_ok(run["cublas_ms"], run["cublas_tflops"], S, S, S), f"{S}: cuBLAS TFLOP/s = 2MNK / time")
        r.check(0.5 * peak_lo <= run["cublas_tflops"] <= peak_hi,
                f"{S}: cuBLAS {run['cublas_tflops']:.0f} TFLOP/s is plausible for an H100 {var} "
                f"(between {0.5 * peak_lo:.0f} and {peak_hi:.0f})")
        r.check(run["kernel_tflops"] <= peak_hi, f"{S}: kernel below the dense BF16 peak ({peak_hi})")
        r.check(run["rel_err"] <= TOL_BF16, f"{S}: rel err vs FP32 {run['rel_err']:.1e} <= {TOL_BF16:.0e}")
        r.check(run["rel_err_vs_cublas"] <= TOL_BF16,
                f"{S}: rel err vs cuBLAS on all of C {run['rel_err_vs_cublas']:.1e} <= {TOL_BF16:.0e}")
        r.check(ratio >= TARGET_RATIO, f"{S}: {run['kernel_tflops']:.0f} / {run['cublas_tflops']:.0f} TFLOP/s "
                                       f"= {ratio:.1%} of cuBLAS (target {TARGET_RATIO:.0%})")
    return r.ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-a", type=Path, default=HERE / "out" / "results_a.json")
    p.add_argument("--results-b", type=Path, default=HERE / "out" / "results_b.json")
    args = p.parse_args()
    ok = True
    for path, grade in ((args.results_a, grade_a), (args.results_b, grade_b)):
        if not path.exists():
            print(f"{path}: not found (run starter.py --part {'a' if grade is grade_a else 'b'})")
            ok = False
            continue
        try:
            ok &= grade(json.loads(path.read_text()))
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
            print(f"  FAIL  {path} is malformed: {e!r}")
            ok = False
    print(f"build target: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
