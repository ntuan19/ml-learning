#!/usr/bin/env python3
"""Roofline benchmark (Systems track, week S1).

Measures the throughput you actually get from square matmuls, decode-shaped
matmuls (batch x D @ D x D) and an elementwise add, then plots each one against
the device roofline.

Usage:
    python roofline_bench.py                                  # auto-detect device and peaks
    python roofline_bench.py --peak-tflops 65 --bw-gbs 320    # override the peaks
    python roofline_bench.py --quick                          # smaller sizes (CPU / Apple MPS)

Byte counts are *compulsory* traffic: each input is read once and the output is
written once. Real traffic is higher, so the true arithmetic intensity (AI) is
at most what this script reports.

What to look for:
  - Square matmuls approach the compute roof as N grows (AI ~ N/3 for 2-byte dtypes).
  - Decode-shaped matmuls have AI ~ batch, so they stay memory-bound until the
    batch nears the ridge point. This is why LLM decoding needs batching.
  - Elementwise add has AI ~ 0.17 and sits on the bandwidth roof at every size.
    That is the case for kernel fusion.
  - The smallest sizes fall below both roofs because kernel-launch overhead
    (microseconds) dominates.
"""
import argparse
import re
import statistics
import time
from dataclasses import dataclass

import torch

# Spec-sheet dense half-precision tensor-core peak (TFLOPS) and memory bandwidth (GB/s).
# Assumes SXM / 80GB parts. PCIe or 40GB variants are lower, so pass --peak-tflops / --bw-gbs for those.
# You can usually reach about 70-90% of these numbers in practice.
KNOWN_DEVICES = {
    "H100": (989.0, 3350.0),  # BF16
    "A100": (312.0, 2039.0),  # BF16
    "L4": (121.0, 300.0),  # FP16
    "T4": (65.0, 320.0),  # FP16; no BF16 tensor cores
}


@dataclass
class Result:
    op: str
    shape: str
    flops: float
    bytes_moved: float
    seconds: float

    @property
    def ai(self):
        return self.flops / self.bytes_moved

    @property
    def tflops(self):
        return self.flops / self.seconds / 1e12

    @property
    def gbs(self):
        return self.bytes_moved / self.seconds / 1e9


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(device):
    if device.type == "cuda":
        # Native BF16 tensor cores start at Ampere (compute capability 8.x).
        # Don't use torch.cuda.is_bf16_supported(): it also returns True when BF16 is only emulated, as on a T4.
        major, _ = torch.cuda.get_device_capability()
        return torch.bfloat16 if major >= 8 else torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def time_op(fn, device, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    sync(device)
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        sync(device)
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def bench_square_matmul(n, device, dtype):
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    secs = time_op(lambda: a @ b, device)
    elem = a.element_size()
    return Result("square matmul", f"{n}^3", 2 * n**3, 3 * n * n * elem, secs)


def bench_decode_matmul(batch, d, device, dtype):
    x = torch.randn(batch, d, device=device, dtype=dtype)
    w = torch.randn(d, d, device=device, dtype=dtype)
    secs = time_op(lambda: x @ w, device)
    elem = x.element_size()
    bytes_moved = elem * (batch * d + d * d + batch * d)
    return Result("decode matmul", f"B={batch},D={d}", 2 * batch * d * d, bytes_moved, secs)


def bench_add(n, device, dtype):
    x = torch.randn(n, device=device, dtype=dtype)
    y = torch.randn(n, device=device, dtype=dtype)
    secs = time_op(lambda: x + y, device)
    elem = x.element_size()
    return Result("elementwise add", f"n=2^{n.bit_length() - 1}", n, 3 * n * elem, secs)


def resolve_peaks(device, args):
    peak, bw, source = None, None, "unknown"
    if device.type == "cuda":
        name = torch.cuda.get_device_name(0)
        for key, (p, b) in KNOWN_DEVICES.items():
            if re.search(rf"\b{key}\b", name):
                peak, bw, source = p, b, f"spec sheet ({key})"
                break
    if args.peak_tflops:
        peak, source = args.peak_tflops, "flags"
    if args.bw_gbs:
        bw, source = args.bw_gbs, "flags"
    return peak, bw, source


def print_table(results, peak, bw):
    header = f"{'op':<16} {'shape':<16} {'AI(FLOP/B)':>11} {'time(ms)':>10} {'TFLOPS':>9} {'GB/s':>9} {'%roof':>7}"
    print(header)
    print("-" * len(header))
    for r in results:
        roof = ""
        if peak and bw:
            attainable = min(peak, r.ai * bw / 1000)
            roof = f"{100 * r.tflops / attainable:6.1f}%"
        print(
            f"{r.op:<16} {r.shape:<16} {r.ai:>11.2f} {r.seconds * 1e3:>10.3f} "
            f"{r.tflops:>9.2f} {r.gbs:>9.1f} {roof:>7}"
        )


def plot(results, peak, bw, title, out_path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot (pip install matplotlib)")
        return

    fig, ax = plt.subplots(figsize=(9, 6))
    markers = {"square matmul": "o", "decode matmul": "s", "elementwise add": "^"}
    for op, marker in markers.items():
        pts = [r for r in results if r.op == op]
        if pts:
            ax.scatter([r.ai for r in pts], [r.tflops for r in pts], marker=marker, label=op, zorder=3)
            for r in pts:
                ax.annotate(r.shape, (r.ai, r.tflops), fontsize=7, xytext=(4, 4), textcoords="offset points")

    if peak and bw:
        lo = min(r.ai for r in results) / 2
        hi = max(r.ai for r in results) * 2
        xs = [lo * (hi / lo) ** (i / 200) for i in range(201)]
        ax.plot(xs, [min(peak, x * bw / 1000) for x in xs], "k-", label="roofline", zorder=2)
        ridge = peak * 1000 / bw
        ax.axvline(ridge, color="gray", linestyle="--", linewidth=1)
        ax.annotate(f"ridge ~ {ridge:.0f} FLOP/B", (ridge, peak), fontsize=8, xytext=(6, -14), textcoords="offset points")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP / byte, compulsory traffic)")
    ax.set_ylabel("Achieved TFLOPS")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--peak-tflops", type=float, help="Override peak dense TFLOPS for the chosen dtype")
    parser.add_argument("--bw-gbs", type=float, help="Override peak memory bandwidth in GB/s")
    parser.add_argument("--quick", action="store_true", help="Smaller sizes for CPU / MPS / quick checks")
    parser.add_argument("--out", default="roofline.png", help="Output plot path")
    args = parser.parse_args()

    device = pick_device()
    dtype = pick_dtype(device)
    torch.manual_seed(0)

    if args.quick:
        square_sizes, decode_d, decode_batches = [128, 256, 512, 1024], 1024, [1, 16, 256]
        add_sizes = [2**16, 2**20, 2**22]
    else:
        square_sizes, decode_d = [256, 512, 1024, 2048, 4096, 8192], 4096
        decode_batches = [1, 4, 16, 64, 256, 1024, 4096]
        add_sizes = [2**20, 2**24, 2**27]

    name = torch.cuda.get_device_name(0) if device.type == "cuda" else device.type.upper()
    peak, bw, source = resolve_peaks(device, args)
    print(f"Device: {name} | dtype: {dtype} | peaks: {peak} TFLOPS, {bw} GB/s ({source})\n")

    results = [bench_square_matmul(n, device, dtype) for n in square_sizes]
    results += [bench_decode_matmul(b, decode_d, device, dtype) for b in decode_batches]
    results += [bench_add(n, device, dtype) for n in add_sizes]

    print_table(results, peak, bw)
    if not (peak and bw):
        print("\nNo roofline drawn: pass --peak-tflops and --bw-gbs for this device.")
    plot(results, peak, bw, f"Roofline: {name} ({dtype})", args.out)


if __name__ == "__main__":
    main()
