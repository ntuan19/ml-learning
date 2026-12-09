"""Week H1 build: measure your machine's roofline, then predict every point on it.  (SOLVED)

    python weeks/h1/build/starter.py --quick --device cpu     # laptop CPU, about 1 minute
    python weeks/h1/build/starter.py --quick                  # Apple MPS or a small GPU
    python weeks/h1/build/starter.py                          # a CUDA GPU (Colab T4), full sizes
    python weeks/h1/build/starter.py --peak-tflops 65 --bw-gbs 320    # declare the spec-sheet roofs
    python weeks/h1/build/evaluate.py                         # PASS/FAIL against the target

What it does:
  1. Times five kernel families with the repo-root roofline_bench.py harness (its
     time_op synchronizes the device, unlike debug drill D1): square matmuls,
     decode-shaped matmuls, elementwise add, and two you add yourself, softmax and
     LayerNorm.
  2. Fits a three-parameter roofline (peak, bandwidth, per-call overhead) to the
     square-matmul and add points only, with your Exercise 10 (fit_roofline).
  3. Predicts every point with that fit, including the held-out decode matmuls,
     softmax and LayerNorm, and writes
        out/results.json   every measurement, the declared roofs, the fit and the predictions
        out/roofline.png   the plot you annotate in your write-up

Byte counts are compulsory traffic (each input read once, each output written once).
FLOP conventions for the two new ops are fixed in BUILD.md: softmax 5 per element,
LayerNorm 8 per element.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "roofline_bench.py").exists())
sys.path.insert(0, str(REPO))
import roofline_bench as rb  # noqa: E402  (the repo-root benchmark; do not edit it)


def _load_exercises():
    """Your weeks/h1/exercises.py (the solutions mirror loads the solved one)."""
    path = HERE.parent / "exercises.py"
    spec = importlib.util.spec_from_file_location("h1_exercises", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load_exercises()
TRAIN_OPS = ("square matmul", "elementwise add")


# ---------------------------------------------------------------------------
# TODO 1: compulsory FLOPs and bytes of softmax and LayerNorm (BUILD.md, "Conventions")
# ---------------------------------------------------------------------------
def softmax_cost(rows: int, cols: int, elem_bytes: int) -> tuple[float, float]:
    """(FLOPs, bytes) of a row-wise softmax over a (rows, cols) tensor.

    FLOPs: 5 per element (max, subtract, exp, sum, divide; exp counts as one).
    Bytes: read x once and write y once.
    """
    n = rows * cols
    return 5.0 * n, 2.0 * n * elem_bytes


def layernorm_cost(rows: int, cols: int, elem_bytes: int) -> tuple[float, float]:
    """(FLOPs, bytes) of LayerNorm over the last dim of (rows, cols), with weight and bias (cols,).

    FLOPs: 8 per element (mean: 1; variance: subtract, square, add = 3;
    (x - mean) * rstd * weight + bias = 4).
    Bytes: read x and write y once, plus read weight and bias once.
    """
    n = rows * cols
    return 8.0 * n, elem_bytes * (2.0 * n + 2.0 * cols)


# ---------------------------------------------------------------------------
# TODO 2: benchmark them with roofline_bench's harness
# ---------------------------------------------------------------------------
def bench_softmax(rows: int, cols: int, device, dtype) -> rb.Result:
    """Time torch.softmax(x, dim=-1) on a random (rows, cols) tensor with rb.time_op and return
    rb.Result("softmax", f"{rows}x{cols}", flops, bytes, seconds), counts from softmax_cost.
    Model it on rb.bench_add in roofline_bench.py."""
    x = torch.randn(rows, cols, device=device, dtype=dtype)
    secs = rb.time_op(lambda: torch.softmax(x, dim=-1), device)   # time_op synchronizes
    flops, nbytes = softmax_cost(rows, cols, x.element_size())
    return rb.Result("softmax", f"{rows}x{cols}", flops, nbytes, secs)


def bench_layernorm(rows: int, cols: int, device, dtype) -> rb.Result:
    """Time F.layer_norm(x, (cols,), weight, bias) with random weight and bias of shape (cols,)
    and return rb.Result("layernorm", f"{rows}x{cols}", ...), counts from layernorm_cost."""
    x = torch.randn(rows, cols, device=device, dtype=dtype)
    w = torch.randn(cols, device=device, dtype=dtype)
    b = torch.randn(cols, device=device, dtype=dtype)
    secs = rb.time_op(lambda: F.layer_norm(x, (cols,), w, b), device)
    flops, nbytes = layernorm_cost(rows, cols, x.element_size())
    return rb.Result("layernorm", f"{rows}x{cols}", flops, nbytes, secs)


# ---------------------------------------------------------------------------
# TODO 3: fit on the training families, predict everything
# ---------------------------------------------------------------------------
def fit_and_predict(rows: list[dict]) -> tuple[dict, list[dict]]:
    """Fit ex.fit_roofline to the TRAIN_OPS rows, then add to EVERY row:
        "predicted_seconds": ex.roofline_predict(...) with the fitted peak, bandwidth, overhead
        "bound": "compute" if flops / peak >= bytes / bandwidth else "memory" (fitted roofs)
    Returns (fit, rows) where fit = {"peak", "bandwidth", "overhead", "fit_on": list(TRAIN_OPS)}.
    """
    train = [r for r in rows if r["op"] in TRAIN_OPS]
    fit = ex.fit_roofline([r["flops"] for r in train], [r["bytes"] for r in train], [r["seconds"] for r in train])
    for r in rows:
        pred = ex.roofline_predict(r["flops"], r["bytes"], fit["peak"], fit["bandwidth"], fit["overhead"])
        r["predicted_seconds"] = float(pred)
        r["bound"] = "compute" if r["flops"] / fit["peak"] >= r["bytes"] / fit["bandwidth"] else "memory"
    return {**fit, "fit_on": list(TRAIN_OPS)}, rows


# ---------------------------------------------------------------------------
# Provided: sizes, the sweep, the plot and the output files
# ---------------------------------------------------------------------------
def sizes(quick: bool) -> dict:
    if quick:   # under ~400 MB of tensors at a time, so it fits the course's 2 GB per-process limit
        return dict(square=[128, 256, 512, 1024, 2048], decode_d=4096, decode=[1, 4, 16, 64, 256, 1024],
                    add=[2**16, 2**20, 2**22, 2**24, 2**25],
                    rowwise=[(256, 1024), (2048, 4096), (8192, 4096)])
    return dict(square=[256, 512, 1024, 2048, 4096, 8192], decode_d=4096, decode=[1, 4, 16, 64, 256, 1024, 4096],
                add=[2**20, 2**24, 2**26, 2**27], rowwise=[(1024, 4096), (8192, 8192), (32768, 8192)])


def run_sweep(device, dtype, quick: bool, repeats: int = 3) -> list[dict]:
    """Time every shape `repeats` times (each a median of 10 calls) and keep the fastest:
    other processes only ever make a kernel slower, so the minimum is the cleanest estimate."""
    s = sizes(quick)
    out = []

    def add(bench, params: dict, elem: int) -> None:
        res = min((bench() for _ in range(repeats)), key=lambda r: r.seconds)
        out.append({"op": res.op, "shape": res.shape, "params": params, "elem_bytes": elem,
                    "flops": float(res.flops), "bytes": float(res.bytes_moved), "seconds": float(res.seconds)})
        print(f"  {res.op:<16} {res.shape:<14} AI {res.ai:9.2f}   {res.seconds * 1e3:9.3f} ms   "
              f"{res.tflops:8.3f} TFLOP/s   {res.gbs:8.1f} GB/s", flush=True)

    elem = torch.empty((), dtype=dtype).element_size()
    d = s["decode_d"]
    for n in s["square"]:
        add(lambda: rb.bench_square_matmul(n, device, dtype), {"n": n}, elem)
    for b in s["decode"]:
        add(lambda: rb.bench_decode_matmul(b, d, device, dtype), {"batch": b, "d": d}, elem)
    for n in s["add"]:
        add(lambda: rb.bench_add(n, device, dtype), {"n": n}, elem)
    for r, c in s["rowwise"]:
        add(lambda: bench_softmax(r, c, device, dtype), {"rows": r, "cols": c}, elem)
    for r, c in s["rowwise"]:
        add(lambda: bench_layernorm(r, c, device, dtype), {"rows": r, "cols": c}, elem)
    return out


def plot(rows: list[dict], fit: dict, spec: dict, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    markers = {"square matmul": "o", "decode matmul": "s", "elementwise add": "^", "softmax": "D", "layernorm": "v"}
    for op, m in markers.items():
        pts = [r for r in rows if r["op"] == op]
        if not pts:
            continue
        ai = [r["flops"] / r["bytes"] for r in pts]
        perf = [r["flops"] / r["seconds"] / 1e12 for r in pts]
        held = " (held out)" if op not in TRAIN_OPS else ""
        ax.scatter(ai, perf, marker=m, s=36, zorder=3, label=op + held)
        for r, x, y in zip(pts, ai, perf):
            ax.annotate(r["shape"], (x, y), fontsize=6.5, xytext=(4, 3), textcoords="offset points")
    lo = min(r["flops"] / r["bytes"] for r in rows) / 2
    hi = max(r["flops"] / r["bytes"] for r in rows) * 2
    xs = [lo * (hi / lo) ** (i / 300) for i in range(301)]
    ax.plot(xs, [min(fit["peak"], x * fit["bandwidth"]) / 1e12 for x in xs], "k-", lw=1.6, zorder=2,
            label=f"fitted roof: {fit['peak'] / 1e12:.2f} TFLOP/s, {fit['bandwidth'] / 1e9:.0f} GB/s")
    if spec.get("peak_flops") and spec.get("bandwidth"):
        ax.plot(xs, [min(spec["peak_flops"], x * spec["bandwidth"]) / 1e12 for x in xs], color="gray",
                ls="--", lw=1, zorder=1, label="spec-sheet roof")
    ridge = fit["peak"] / fit["bandwidth"]
    ax.axvline(ridge, color="gray", ls=":", lw=1)
    ax.annotate(f"fitted ridge {ridge:.0f} FLOP/B", (ridge, fit["peak"] / 1e12), fontsize=8,
                xytext=(5, -14), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP per byte of compulsory traffic)")
    ax.set_ylabel("Achieved TFLOP/s")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="smaller sizes (CPU, Apple MPS, 2 GB memory budget)")
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = PyTorch default)")
    ap.add_argument("--repeats", type=int, default=3, help="time each shape this many times, keep the fastest")
    ap.add_argument("--peak-tflops", type=float, help="spec-sheet peak for this dtype (TFLOP/s)")
    ap.add_argument("--bw-gbs", type=float, help="spec-sheet memory bandwidth (GB/s)")
    ap.add_argument("--out", type=Path, default=HERE / "out")
    args = ap.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    device = rb.pick_device() if args.device == "auto" else torch.device(args.device)
    dtype = rb.pick_dtype(device)
    torch.manual_seed(0)
    peak_t, bw_g, source = rb.resolve_peaks(device, args)
    spec = {"peak_flops": peak_t * 1e12 if peak_t else None, "bandwidth": bw_g * 1e9 if bw_g else None,
            "source": source}
    name = torch.cuda.get_device_name(0) if device.type == "cuda" else f"{device.type.upper()} ({platform.processor() or platform.machine()})"
    print(f"Device {name} | {dtype} | threads {torch.get_num_threads()} | spec {spec}")

    rows = run_sweep(device, dtype, args.quick, args.repeats)
    fit, rows = fit_and_predict(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    result = {"device": name, "device_type": device.type, "dtype": str(dtype), "torch": torch.__version__,
              "threads": torch.get_num_threads(), "quick": args.quick, "repeats": args.repeats, "spec": spec, "fit": fit, "rows": rows}
    (args.out / "results.json").write_text(json.dumps(result, indent=1))
    plot(rows, fit, spec, f"Roofline: {name} ({dtype})", args.out / "roofline.png")

    print(f"\nfit: peak {fit['peak'] / 1e12:.3f} TFLOP/s, bandwidth {fit['bandwidth'] / 1e9:.1f} GB/s, "
          f"overhead {fit['overhead'] * 1e6:.1f} us")
    print(f"{'op':<16} {'shape':<14} {'bound':<8} {'measured/predicted':>18}")
    for r in rows:
        print(f"{r['op']:<16} {r['shape']:<14} {r['bound']:<8} {r['seconds'] / r['predicted_seconds']:>18.2f}")
    print(f"\nwrote {args.out / 'results.json'} and {args.out / 'roofline.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
