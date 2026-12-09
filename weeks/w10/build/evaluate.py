"""Grade the Week 10 build: DDP and ZeRO-1 benchmarks on real GPUs.

    python weeks/w10/build/evaluate.py --template > results.json   # a filled-in example to edit
    python weeks/w10/build/evaluate.py results.json                # PASS/FAIL per target

Targets (see BUILD.md for how to measure every field):
  T1  your torch.distributed all-reduce reaches 0.9-1.25x the bus bandwidth that
      nccl-tests' all_reduce_perf reports, at the same world size and message size.
  T2  overlapped DDP hides at least half of what could be hidden:
      h = (T_naive - T_overlap) / min(T_comm_naive, T_backward) >= 0.5.
      SKIP (not FAIL) when communication is under 5% of the naive step.
  T3  ZeRO-1 frees at least 95% of the optimizer state it should, on every rank:
      after_step(baseline) - after_step(sharded) >= 0.95 * state_bytes * (num_params - owned_numel).
Report only: an alpha-beta fit of your all-reduce timings and its prediction of
the flat-DDP communication time.

Exit code 0 when no target FAILs, 1 otherwise. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import sys

TEMPLATE = {
    "hardware": {"gpu": "NVIDIA A100-PCIE-40GB", "gpus": 4, "provider": "Lambda, 4x A100 PCIe 40 GB"},
    "model": {"size": "large", "num_params": 969411840, "batch_size": 4, "context_length": 512},
    "allreduce": {
        "torch": [
            {"world_size": 2, "nbytes": 1000000, "seconds": 0.00031},
            {"world_size": 2, "nbytes": 10000000, "seconds": 0.00095},
            {"world_size": 2, "nbytes": 100000000, "seconds": 0.0072},
            {"world_size": 2, "nbytes": 1000000000, "seconds": 0.070},
            {"world_size": 4, "nbytes": 1000000000, "seconds": 0.105},
        ],
        "nccl_tests": [
            {"world_size": 2, "nbytes": 1073741824, "busbw_gbps": 14.6},
            {"world_size": 4, "nbytes": 1073741824, "busbw_gbps": 14.4},
        ],
    },
    "ddp": {
        "world_size": 2,
        "forward_s": 0.120,
        "backward_s": 0.240,
        "step_s": {"naive": 0.700, "flat": 0.640, "overlap": 0.470},
        "comm_s": {"naive": 0.330, "flat": 0.270},
    },
    "zero1": {
        "world_size": 2,
        "num_params": 969411840,
        "state_bytes_per_param": 8,
        "owned_numel": [484700000, 484711840],
        "after_step_bytes": {"baseline": [15600000000, 15600000000], "sharded": [11720000000, 11720000000]},
    },
}
_NOTE = ("The template's numbers are placeholders that show the format, not measurements. "
         "Replace every one with your own.")


def _ring_factor(n: int) -> float:
    return 2 * (n - 1) / n


def _check_t1(r: dict) -> tuple[str, str]:
    ar = r.get("allreduce") or {}
    torch_rows, nccl_rows = ar.get("torch") or [], ar.get("nccl_tests") or []
    if not torch_rows or not nccl_rows:
        return "FAIL", "need allreduce.torch and allreduce.nccl_tests entries"
    lines, ok = [], True
    for ref in nccl_rows:
        n, size = int(ref["world_size"]), float(ref["nbytes"])
        same = [t for t in torch_rows if int(t["world_size"]) == n]
        if not same:
            return "FAIL", f"no torch all-reduce timing at world_size={n}"
        best = min(same, key=lambda t: abs(float(t["nbytes"]) - size) / size)
        if abs(float(best["nbytes"]) - size) / size > 0.10:
            return "FAIL", f"world_size={n}: no torch timing within 10% of {size:.3g} bytes"
        busbw = float(best["nbytes"]) / float(best["seconds"]) * _ring_factor(n) / 1e9
        ratio = busbw / float(ref["busbw_gbps"])
        good = 0.9 <= ratio <= 1.25
        ok &= good
        hint = "" if good else (" (too slow: warm-up? CPU tensors? gloo?)" if ratio < 0.9
                                else " (faster than NCCL itself: missing torch.cuda.synchronize()?)")
        lines.append(f"n={n}: torch busbw {busbw:.2f} GB/s vs nccl-tests {float(ref['busbw_gbps']):.2f} "
                     f"-> {ratio:.2f}x{hint}")
    return ("PASS" if ok else "FAIL"), "; ".join(lines)


def _check_t2(r: dict) -> tuple[str, str]:
    d = r.get("ddp") or {}
    try:
        naive, overlap = float(d["step_s"]["naive"]), float(d["step_s"]["overlap"])
        comm, bwd = float(d["comm_s"]["naive"]), float(d["backward_s"])
    except (KeyError, TypeError):
        return "FAIL", "need ddp.step_s.naive, ddp.step_s.overlap, ddp.comm_s.naive and ddp.backward_s"
    if comm < 0.05 * naive:
        return "SKIP", f"communication is {comm / naive:.1%} of the step: nothing worth overlapping"
    h = (naive - overlap) / min(comm, bwd)
    msg = f"h = ({naive:.3f} - {overlap:.3f}) / min({comm:.3f}, {bwd:.3f}) = {h:.2f}"
    if h > 1.15:
        msg += " (above 1: the overlapped run also saved something else; check that the runs match)"
    return ("PASS" if h >= 0.5 else "FAIL"), msg


def _check_t3(r: dict) -> tuple[str, str]:
    z = r.get("zero1") or {}
    try:
        psi, per = int(z["num_params"]), float(z.get("state_bytes_per_param", 8))
        owned = [int(x) for x in z["owned_numel"]]
        base, shard = z["after_step_bytes"]["baseline"], z["after_step_bytes"]["sharded"]
    except (KeyError, TypeError):
        return "FAIL", "need zero1.num_params, zero1.owned_numel and zero1.after_step_bytes.{baseline,sharded}"
    if not (len(owned) == len(base) == len(shard) == int(z.get("world_size", len(owned)))):
        return "FAIL", "owned_numel and after_step_bytes need one entry per rank"
    if sum(owned) != psi:
        return "FAIL", f"owned_numel sums to {sum(owned)}, not num_params = {psi}"
    lines, ok = [], True
    for rank, (o, b, s) in enumerate(zip(owned, base, shard)):
        expect = per * (psi - o)
        saved = float(b) - float(s)
        frac = saved / expect if expect else float("inf")
        ok &= frac >= 0.95
        lines.append(f"rank {rank}: saved {saved / 1e9:.2f} GB of {expect / 1e9:.2f} GB expected ({frac:.0%})")
    return ("PASS" if ok else "FAIL"), "; ".join(lines)


def _alpha_beta(r: dict) -> list[str]:
    """Least-squares fit t = alpha * 2(n-1) + (1/B) * 2(n-1)/n * S per world size."""
    out = []
    rows = (r.get("allreduce") or {}).get("torch") or []
    for n in sorted({int(t["world_size"]) for t in rows}):
        pts = [(2 * (n - 1), _ring_factor(n) * float(t["nbytes"]), float(t["seconds"]))
               for t in rows if int(t["world_size"]) == n]
        if len(pts) < 2:
            continue
        # normal equations for two unknowns (alpha, beta)
        saa = sum(a * a for a, _, _ in pts)
        sab = sum(a * b for a, b, _ in pts)
        sbb = sum(b * b for _, b, _ in pts)
        sat = sum(a * t for a, _, t in pts)
        sbt = sum(b * t for _, b, t in pts)
        det = saa * sbb - sab * sab
        if det == 0:
            continue
        alpha, beta = (sat * sbb - sbt * sab) / det, (saa * sbt - sab * sat) / det
        line = f"n={n}: alpha = {alpha * 1e6:.1f} us per step, bus bandwidth = {1 / beta / 1e9:.2f} GB/s" if beta > 0 \
            else f"n={n}: fit gave a non-positive slope; time more sizes"
        d, m = r.get("ddp") or {}, r.get("model") or {}
        if beta > 0 and int(d.get("world_size", -1)) == n and "num_params" in m:
            grad_bytes = 4 * int(m["num_params"])
            pred = 2 * (n - 1) * alpha + _ring_factor(n) * grad_bytes * beta
            meas = (d.get("comm_s") or {}).get("flat")
            line += f"; predicted flat-DDP comm {pred:.3f} s"
            if meas:
                line += f" vs measured {float(meas):.3f} s ({float(meas) / pred:.2f}x; expect within about 0.75-1.25x)"
        out.append(line)
    return out


def evaluate(r: dict) -> bool:
    print(f"hardware: {r.get('hardware', {})}")
    print(f"model:    {r.get('model', {})}")
    results = [("T1 all-reduce busbw vs nccl-tests", _check_t1(r)),
               ("T2 DDP overlap efficiency >= 0.5", _check_t2(r)),
               ("T3 ZeRO-1 memory saved >= 95%", _check_t3(r))]
    for name, (status, msg) in results:
        print(f"{status:4s}  {name}: {msg}")
    for line in _alpha_beta(r):
        print(f"info  alpha-beta fit {line}")
    ok = all(status != "FAIL" for _, (status, _) in results)
    print("overall:", "PASS" if ok else "FAIL")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results", nargs="?", help="your results.json")
    ap.add_argument("--template", action="store_true", help="print an example results.json and exit")
    args = ap.parse_args(argv)
    if args.template:
        print(json.dumps(TEMPLATE, indent=2))
        print(_NOTE, file=sys.stderr)
        return 0
    if not args.results:
        ap.error("give a results.json (or --template)")
    with open(args.results) as f:
        return 0 if evaluate(json.load(f)) else 1


if __name__ == "__main__":
    sys.exit(main())
