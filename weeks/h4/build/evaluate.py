"""Grade the Week H4 build: four CUDA kernels, checked and timed against PyTorch on the same GPU.

    python weeks/h4/build/evaluate.py                        # on a CUDA GPU: compile, check, time, grade
    python weeks/h4/build/evaluate.py --starter PATH         # grade another copy of the kernels
    python weeks/h4/build/evaluate.py --results FILE.json    # re-grade a saved run (no GPU needed)

A measured run compiles the kernels in starter.py (its load() function), checks them on
odd sizes against PyTorch, times them with CUDA events (5 warm-up runs, then the median
of 20), and writes weeks/h4/build/out/results.json. Then it grades that file.

Targets (BUILD.md, "How the target was set"):
    all four kernels correct on every check size
    vector_add:   time(torch.add) / time(yours) >= 0.80 at n = 2**24
    reduce_sum:   time(torch.sum) / time(yours) >= 0.70 at n = 2**24
    matmul_tiled: time(your naive) / time(your tiled) >= 1.30 at 2048 x 2048 x 2048, fp32
Reported, not graded: GB/s for the two memory-bound kernels, GFLOP/s and the share of
torch.matmul for the matmuls. Exit code 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VEC_N = 1 << 24
RED_N = 1 << 24
MM_N = 2048
TARGETS = {"vector_add": 0.80, "reduce_sum": 0.70, "tiled_speedup": 1.30}
KERNELS = ("vector_add", "matmul_naive", "matmul_tiled", "reduce_sum")


def bench_ms(fn, warmup: int = 5, reps: int = 20) -> float:
    """Median wall time of fn() on the GPU in milliseconds, from CUDA events."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def check_correct(mod, device: str = "cuda") -> tuple[dict, dict]:
    """Run every kernel on awkward sizes. Returns ({kernel: bool}, {kernel: worst error seen})."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=g).to(device)

    ok, err = {k: True for k in KERNELS}, {k: 0.0 for k in KERNELS}
    for n in (1, 1000, (1 << 20) + 7):
        a, b = rand(n), rand(n)
        e = (mod.vector_add(a, b) - (a + b)).abs().max().item()
        err["vector_add"] = max(err["vector_add"], e)
        ok["vector_add"] &= e == 0.0  # one IEEE add per element: must match exactly
    for M, K, N in ((1, 1, 1), (37, 50, 29), (128, 96, 64), (513, 257, 129)):
        A, B = rand(M, K), rand(K, N)
        ref = (A.double() @ B.double()).float()
        for name in ("matmul_naive", "matmul_tiled"):
            e = (getattr(mod, name)(A, B) - ref).abs().max().item()
            err[name] = max(err[name], e)
            ok[name] &= e <= 1e-3  # fp32 rounding over K <= 257 terms is ~1e-5; a wrong guard is O(1)
    for n in (1, 31, 1000, (1 << 20) + 3, RED_N):
        x = torch.randint(0, 2, (n,), generator=g).float()  # 0/1 values: every partial sum <= 2**24 is exact in fp32
        x[0] = x[-1] = 1.0  # so dropping the first or the last element fails at every size
        x = x.to(device)
        e = abs(mod.reduce_sum(x).item() - x.double().sum().item())
        err["reduce_sum"] = max(err["reduce_sum"], e)
        ok["reduce_sum"] &= e == 0.0
    x = rand(RED_N)
    e = abs(mod.reduce_sum(x).item() - x.double().sum().item())
    ok["reduce_sum"] &= e <= 1e-5 * x.abs().sum().item()
    return ok, err


def measure(mod) -> dict:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False  # compare fp32 with fp32
    correct, errors = check_correct(mod)
    a, b = torch.randn(VEC_N, device="cuda"), torch.randn(VEC_N, device="cuda")
    x = torch.randn(RED_N, device="cuda")
    A, B = torch.randn(MM_N, MM_N, device="cuda"), torch.randn(MM_N, MM_N, device="cuda")
    bench = {
        "vector_add": {"n": VEC_N, "ms": bench_ms(lambda: mod.vector_add(a, b)), "torch_ms": bench_ms(lambda: torch.add(a, b))},
        "reduce_sum": {"n": RED_N, "ms": bench_ms(lambda: mod.reduce_sum(x)), "torch_ms": bench_ms(lambda: torch.sum(x))},
        "matmul": {"n": MM_N, "naive_ms": bench_ms(lambda: mod.matmul_naive(A, B)),
                   "tiled_ms": bench_ms(lambda: mod.matmul_tiled(A, B)), "torch_ms": bench_ms(lambda: torch.matmul(A, B))},
    }
    return {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "correct": correct, "errors": errors, "bench": bench}


def grade(res: dict) -> bool:
    rows, ok = [], True

    def check(name: str, value: str, target: str, passed: bool | None) -> None:
        nonlocal ok
        if passed is not None:
            ok &= bool(passed)
        rows.append((name, value, target, "info" if passed is None else ("PASS" if passed else "FAIL")))

    try:
        bench, correct = res["bench"], res["correct"]
        v, r, m = bench["vector_add"], bench["reduce_sum"], bench["matmul"]
        times = [v["ms"], v["torch_ms"], r["ms"], r["torch_ms"], m["naive_ms"], m["tiled_ms"], m["torch_ms"]]
    except (KeyError, TypeError) as e:
        print(f"FAIL: results file is missing {e}. Produce it with a measured run of evaluate.py.")
        return False
    if not all(isinstance(t, (int, float)) and t > 0 for t in times):
        print("FAIL: every time must be a positive number of milliseconds")
        return False
    print(f"device: {res.get('device', '?')}  torch {res.get('torch', '?')}  CUDA {res.get('cuda', '?')}")
    for k in KERNELS:
        check(f"{k} correct", str(bool(correct.get(k))), "True", correct.get(k) is True)
    check("problem sizes", f"n={v['n']}, n={r['n']}, {m['n']}^3", f"n>={VEC_N}, n>={RED_N}, {MM_N}^3",
          v["n"] >= VEC_N and r["n"] >= RED_N and m["n"] >= MM_N)
    gbs = lambda nbytes, ms: nbytes / (ms * 1e-3) / 1e9  # noqa: E731
    vec_ratio, red_ratio = v["torch_ms"] / v["ms"], r["torch_ms"] / r["ms"]
    check("vector_add vs torch.add", f"{vec_ratio:.2f}x ({gbs(12 * v['n'], v['ms']):.0f} GB/s)",
          f">= {TARGETS['vector_add']:.2f}x", vec_ratio >= TARGETS["vector_add"])
    check("reduce_sum vs torch.sum", f"{red_ratio:.2f}x ({gbs(4 * r['n'], r['ms']):.0f} GB/s)",
          f">= {TARGETS['reduce_sum']:.2f}x", red_ratio >= TARGETS["reduce_sum"])
    speedup = m["naive_ms"] / m["tiled_ms"]
    check("matmul tiled vs your naive", f"{speedup:.2f}x", f">= {TARGETS['tiled_speedup']:.2f}x",
          speedup >= TARGETS["tiled_speedup"])
    flops = 2 * m["n"] ** 3
    for name, key in (("naive", "naive_ms"), ("tiled", "tiled_ms"), ("torch.matmul", "torch_ms")):
        check(f"matmul {name}", f"{flops / (m[key] * 1e-3) / 1e9:.0f} GFLOP/s", "report", None)
    check("matmul tiled share of torch.matmul", f"{100 * m['torch_ms'] / m['tiled_ms']:.1f}%", "report", None)
    width = max(len(row[0]) for row in rows)
    print(f"{'check':<{width}}  {'value':<32}  {'target':<34}  result")
    for name, value, target, status in rows:
        print(f"{name:<{width}}  {value:<32}  {target:<34}  {status}")
    print(f"build target: {'PASS' if ok else 'FAIL'}")
    return ok


def load_starter(path: Path):
    spec = importlib.util.spec_from_file_location("h4_build_starter", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--starter", type=Path, default=HERE / "starter.py", help="file whose load() compiles the kernels")
    ap.add_argument("--results", type=Path, help="grade a saved results.json instead of measuring")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="where a measured run writes results.json")
    args = ap.parse_args(argv)
    if args.results:
        if not args.results.exists():
            print(f"FAIL: {args.results} not found")
            return 1
        return 0 if grade(json.loads(args.results.read_text())) else 1
    import torch

    if not torch.cuda.is_available():
        print("FAIL: no CUDA GPU here. Run on Colab (T4) or a GPU machine, or pass --results FILE to re-grade a saved run.")
        return 1
    res = measure(load_starter(args.starter))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(res, indent=2))
    print(f"wrote {args.out / 'results.json'}")
    return 0 if grade(res) else 1


if __name__ == "__main__":
    sys.exit(main())
