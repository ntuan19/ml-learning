"""Grade the Week H1 build: a measured roofline that predicts held-out kernels.

    python weeks/h1/build/evaluate.py               # reads weeks/h1/build/out/
    python weeks/h1/build/evaluate.py --out DIR     # reads DIR/

It reads what starter.py writes:
    results.json   rows of {op, shape, params, elem_bytes, flops, bytes, seconds, ...},
                   the declared spec roofs and your fit {peak, bandwidth, overhead, fit_on}
    roofline.png   your plot
It never re-times anything: it recomputes the FLOP and byte counts from each row's
shape, re-predicts every row from your fitted roofline, and checks the targets in
BUILD.md. Exit code 0 on PASS, 1 on FAIL.

Targets (BUILD.md, "Target and how it is measured"):
  T1 coverage      5 kernel families; at least 4 square sizes, 4 decode batches, 3 of the rest
  T2 counts        every row's FLOPs and compulsory bytes match the conventions (rel. 1e-9)
  T3 fit quality   median |log2(measured / predicted)| <= 0.5 over the square-matmul and add rows,
                   and the roofs (not the overhead term) explain the biggest of them: the fitted
                   overhead is under 10% of the largest square matmul's and the largest add's time;
                   and the fit is a least-squares optimum of log time (Exercise 10): no 5% nudge
                   of one parameter lowers the summed squared log error by more than 1%
  T4 held out      decode matmul at the smallest and largest batch: within 3x of the prediction,
                   and on the predicted side of the ridge (memory-bound, then compute-bound)
  T5 physics       if spec roofs are declared: fitted peak <= 1.05 x spec, fitted bandwidth
                   <= 1.10 x spec, and no row faster than the spec peak allows
  T6 figure        roofline.png exists
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
TRAIN = ("square matmul", "elementwise add")
MIN_SIZES = {"square matmul": 4, "decode matmul": 4, "elementwise add": 3, "softmax": 3, "layernorm": 3}
T3_MAX_MEDIAN_LOG2 = 0.5     # median training error within a factor of 2**0.5 = 1.41
T3_MAX_OVERHEAD_SHARE = 0.10  # an unsynchronized timer fits everything with the overhead term alone
NUDGE, NUDGE_GAIN = 0.05, 0.01
T4_MAX_LOG2 = math.log2(3.0)  # held-out endpoints within a factor of 3 (calibration: worst 2.3x, 8 CPU runs)
PEAK_SLACK, BW_SLACK = 1.05, 1.10


def reference_counts(op: str, p: dict, e: float) -> tuple[float, float]:
    """FLOPs and compulsory bytes under the conventions in BUILD.md."""
    if op == "square matmul":
        n = p["n"]
        return 2.0 * n**3, 3.0 * n * n * e
    if op == "decode matmul":
        b, d = p["batch"], p["d"]
        return 2.0 * b * d * d, e * (2.0 * b * d + d * d)        # read x and W, write y
    if op == "elementwise add":
        n = p["n"]
        return float(n), 3.0 * n * e
    if op == "softmax":
        n = p["rows"] * p["cols"]
        return 5.0 * n, 2.0 * n * e
    if op == "layernorm":
        n = p["rows"] * p["cols"]
        return 8.0 * n, e * (2.0 * n + 2.0 * p["cols"])
    raise KeyError(op)


def predict(r: dict, fit: dict) -> float:
    return fit["overhead"] + max(r["flops"] / fit["peak"], r["bytes"] / fit["bandwidth"])


def grade(out: Path) -> bool:
    checks = []

    def check(name: str, passed: bool | None, note: str) -> None:
        checks.append((name, passed, note))

    path = out / "results.json"
    if not path.exists():
        print(f"FAIL: {path} not found. Run weeks/h1/build/starter.py first.")
        return False
    res = json.loads(path.read_text())
    rows, fit, spec = res.get("rows", []), res.get("fit", {}), res.get("spec", {}) or {}

    # T1 coverage
    fams = {op: sorted({json.dumps(r["params"], sort_keys=True) for r in rows if r["op"] == op}) for op in MIN_SIZES}
    short = [f"{op} ({len(v)}/{MIN_SIZES[op]})" for op, v in fams.items() if len(v) < MIN_SIZES[op]]
    check("T1 coverage", not short, "all five families" if not short else "too few sizes: " + ", ".join(short))

    # T2 counts
    bad = []
    for r in rows:
        try:
            f_ref, b_ref = reference_counts(r["op"], r["params"], r["elem_bytes"])
        except KeyError:
            continue
        if not (math.isclose(r["flops"], f_ref, rel_tol=1e-9) and math.isclose(r["bytes"], b_ref, rel_tol=1e-9)):
            bad.append(f"{r['op']} {r['shape']}: ({r['flops']:.4g}, {r['bytes']:.4g}) vs ({f_ref:.4g}, {b_ref:.4g})")
    check("T2 counts", not bad and bool(rows), "FLOPs and compulsory bytes match" if not bad else "; ".join(bad[:3]))

    # the fit itself
    ok_fit = all(isinstance(fit.get(k), (int, float)) and math.isfinite(fit[k]) for k in ("peak", "bandwidth", "overhead"))
    ok_fit = ok_fit and fit["peak"] > 0 and fit["bandwidth"] > 0 and fit["overhead"] >= 0
    if not ok_fit:
        check("fit present", False, f"need finite peak > 0, bandwidth > 0, overhead >= 0; got {fit}")
        return _report(checks, out)
    if sorted(fit.get("fit_on", [])) != sorted(TRAIN):
        check("fit on training families", False, f"fit_on must be {list(TRAIN)}, got {fit.get('fit_on')}")

    def err(r):
        return math.log2(r["seconds"] / predict(r, fit))

    # T3 training fit
    train = [r for r in rows if r["op"] in TRAIN]
    m3 = median(abs(err(r)) for r in train) if train else float("inf")
    biggest = [max((r for r in train if r["op"] == op), key=lambda r: r["flops"] + r["bytes"])
               for op in TRAIN if any(r["op"] == op for r in train)]
    share = max((fit["overhead"] / r["seconds"] for r in biggest), default=float("inf"))
    check("T3 fit quality", m3 <= T3_MAX_MEDIAN_LOG2 and share <= T3_MAX_OVERHEAD_SHARE,
          f"median |log2 err| {m3:.2f} on {len(train)} training rows (limit {T3_MAX_MEDIAN_LOG2}); "
          f"overhead is {share:.1%} of the largest training kernels (limit {T3_MAX_OVERHEAD_SHARE:.0%})")

    def sse(f):
        return sum(math.log(r["seconds"] / predict(r, f)) ** 2 for r in train)

    base, gains = sse(fit), []
    t_min = min((r["seconds"] for r in train), default=0.0)
    for k in ("peak", "bandwidth", "overhead"):
        for nudged in (fit[k] * (1 - NUDGE), fit[k] * (1 + NUDGE)) + ((fit[k] + NUDGE * t_min,) if k == "overhead" else ()):
            gain = (base - sse({**fit, k: nudged})) / base if base > 0 else 0.0
            gains.append((gain, k))
    gain, k = max(gains)
    check("T3 least squares", bool(train) and gain <= NUDGE_GAIN,
          f"a 5% nudge of {k} lowers the squared log error by {gain:.1%} (limit {NUDGE_GAIN:.0%})" if gain > 5e-4
          else "no 5% nudge of peak, bandwidth or overhead lowers the squared log error")

    # T4 held-out decode endpoints
    dec = sorted((r for r in rows if r["op"] == "decode matmul"), key=lambda r: r["params"]["batch"])
    if len(dec) >= 2:
        notes, ok4 = [], True
        for r, want in ((dec[0], "memory"), (dec[-1], "compute")):
            side = "compute" if r["flops"] / fit["peak"] >= r["bytes"] / fit["bandwidth"] else "memory"
            e = err(r)
            ok4 &= abs(e) <= T4_MAX_LOG2 and side == want
            notes.append(f"B={r['params']['batch']}: measured/predicted {2 ** e:.2f}, {side}-bound (want {want})")
        check("T4 held out", ok4, "; ".join(notes))
    else:
        check("T4 held out", False, "need decode matmul rows")

    # T5 physics against the spec sheet
    sp, sb = spec.get("peak_flops"), spec.get("bandwidth")
    if sp and sb:
        fastest = max(r["flops"] / r["seconds"] for r in rows)
        ok5 = fit["peak"] <= PEAK_SLACK * sp and fit["bandwidth"] <= BW_SLACK * sb and fastest <= PEAK_SLACK * sp
        check("T5 physics", ok5,
              f"fitted peak {fit['peak'] / sp:.0%} and bandwidth {fit['bandwidth'] / sb:.0%} of spec; "
              f"fastest row {fastest / sp:.0%} of spec peak")
    else:
        check("T5 physics", None, "skipped: no spec roofs declared (pass --peak-tflops and --bw-gbs to starter.py)")

    # T6 figure
    fig = out / "roofline.png"
    check("T6 figure", fig.exists() and fig.stat().st_size > 20_000, f"{fig.name} {'present' if fig.exists() else 'missing'}")

    # information for the write-up (not graded)
    print(f"device {res.get('device')} | {res.get('dtype')} | threads {res.get('threads')} | "
          f"fit {fit['peak'] / 1e12:.3g} TFLOP/s, {fit['bandwidth'] / 1e9:.3g} GB/s, {fit['overhead'] * 1e6:.3g} us "
          f"(ridge {fit['peak'] / fit['bandwidth']:.0f} FLOP/B)")
    for op in ("decode matmul", "softmax", "layernorm"):
        pts = [r for r in rows if r["op"] == op]
        if pts:
            ratios = ", ".join(f"{r['shape']} {r['seconds'] / predict(r, fit):.2f}x" for r in pts)
            print(f"  {op:<14} measured/predicted: {ratios}")
    return _report(checks, out)


def _report(checks, out: Path) -> bool:
    width = max(len(c[0]) for c in checks)
    for name, passed, note in checks:
        status = "SKIP" if passed is None else ("PASS" if passed else "FAIL")
        print(f"{status}  {name:<{width}}  {note}")
    ok = all(p is not False for _, p, _ in checks)
    print(f"\nbuild target: {'PASS' if ok else 'FAIL'} ({out})")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "out", help="folder written by starter.py")
    args = ap.parse_args(argv)
    return 0 if grade(args.out) else 1


if __name__ == "__main__":
    sys.exit(main())
