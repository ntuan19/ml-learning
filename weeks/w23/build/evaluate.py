"""Grade the Week 23 build: Qwen3-8B served four ways, plus your own model, with vLLM.

    python weeks/w23/build/evaluate.py                # reads weeks/w23/build/out/
    python weeks/w23/build/evaluate.py --out DIR      # reads DIR/

It reads the raw files that the BUILD.md commands write, plus what starter.py makes:
    sweeps/<config>/rate-<r>.json        vllm bench serve --save-result --save-detailed;
                                         config in bf16 fp8 int4 eagle3 yours, r in 1 2 4 8 16 inf
    spec/acceptance.json                 the EAGLE-3 acceptance run (a vllm bench serve result)
    quality/<config>/**/results_*.json   lm_eval GSM8K results for bf16, fp8 and int4
    summary.json, frontier.png           from `starter.py collect` and `starter.py plot`
Every serving number it grades is vLLM's own (the aggregates inside each result file);
your summary.json only has to agree with them.

Targets (BUILD.md section 4, taken from cited sources and the memory-traffic model,
not calibrated on a GPU by the course author):
    coverage      bf16, fp8, int4, eagle3 at all six rates, >= 200 completed and 0 failed
                  per run; yours at >= 4 rates
    agreement     your recomputed metrics match vLLM's to a relative 1e-6
    shape         per config: throughput at rate inf >= 0.95 x every finite rate's, and
                  median TPOT at inf >= median TPOT at rate 1
    quantization  rate-1 median TPOT: fp8 <= 0.95 x bf16 and int4 <= 0.95 x fp8;
                  rate-inf output throughput: fp8 >= 1.05 x bf16
    quality       GSM8K strict-match: fp8 and int4 each >= bf16 - 3.0 points
    acceptance    EAGLE-3 mean acceptance length >= 2.0 at k = 3 (yours within 2% of vLLM's)
    speculation   rate-1 median TPOT speedup bf16 / eagle3 >= 1.2, and smaller at rate inf
    figure        frontier.png exists; no file is rehearsal data
Exit code 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REQUIRED = ("bf16", "fp8", "int4", "eagle3")
RATES = ("1", "2", "4", "8", "16", "inf")
AGREE_KEYS = ("completed", "failed", "total_output_tokens", "request_throughput", "output_throughput",
              "mean_ttft_ms", "median_ttft_ms", "p99_ttft_ms", "mean_tpot_ms", "median_tpot_ms",
              "p99_tpot_ms", "mean_itl_ms", "p99_itl_ms", "median_e2el_ms", "p90_e2el_ms")
MIN_COMPLETED = 200
SHAPE_TOL = 0.95
TPOT_RATIO_MAX = 0.95       # fp8 vs bf16 and int4 vs fp8 at rate 1
FP8_THROUGHPUT_MIN = 1.05   # fp8 vs bf16 at rate inf
GSM8K_DROP_MAX = 0.03       # 3.0 points, about 2.5 standard errors of one 1,319-question run
ACCEPT_LEN_MIN = 2.0        # model card at k = 3: 2.13 (summarization) to 2.48 (math)
SPEC_SPEEDUP_MIN = 1.2
# Bytes read per decode step (non-embedding weights + lm_head), from Qwen3-8B's config:
STEP_GB = {"bf16": 15.14, "fp8": 8.19, "int4": 4.83}


def _load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _close(a, b, rel=1e-6) -> bool:
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= rel * max(abs(float(a)), abs(float(b))) + 1e-9


def grade(out: Path) -> bool:
    rows, ok = [], True

    def check(name: str, value, passed: bool, note: str = "") -> None:
        nonlocal ok
        ok &= bool(passed)
        rows.append((name, value, "PASS" if passed else "FAIL", note))

    def info(name: str, value, note: str = "") -> None:
        rows.append((name, value, "info", note))

    runs = {cfg: {r: d for r in RATES if (d := _load(out / "sweeps" / cfg / f"rate-{r}.json"))}
            for cfg in REQUIRED + ("yours",)}
    if not any(runs.values()):
        print(f"FAIL: no runs under {out / 'sweeps'}. Follow BUILD.md, or try `starter.py rehearse` first.")
        return False

    def m(cfg: str, rate: str, key: str) -> float:
        return float(runs[cfg][rate].get(key, float("nan")))

    # 1. coverage
    for cfg in REQUIRED + ("yours",):
        have = runs[cfg]
        need = len(RATES) if cfg in REQUIRED else 4
        bad = [r for r, d in have.items() if d.get("failed", 1) != 0 or d.get("completed", 0) < MIN_COMPLETED]
        check(f"coverage: {cfg}", f"{len(have)} rates", len(have) >= need and not bad,
              f"need >= {need} rates; runs with failures or < {MIN_COMPLETED} completed: {bad or 'none'}")

    # 2. agreement with vLLM's own aggregates
    summary = _load(out / "summary.json") or {}
    mismatches, missing = [], []
    for cfg, by_rate in runs.items():
        for rate, d in by_rate.items():
            mine = summary.get("runs", {}).get(cfg, {}).get(rate)
            for k in AGREE_KEYS:
                if k not in d:
                    missing.append(f"{cfg}@{rate}:{k}")
                elif mine is None or not _close(mine.get(k), d[k]):
                    mismatches.append(f"{cfg}@{rate}:{k}")
    note = (f"first mismatch {mismatches[0]}" if mismatches else
            "rerun with --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99" if missing else
            "your serving_metrics reproduces vLLM's numbers")
    check("summary.json agrees with vLLM", f"{len(mismatches) + len(missing)} off", not mismatches and not missing, note)

    # 3. curve shape
    for cfg in REQUIRED:
        if len(runs[cfg]) < len(RATES):
            check(f"shape: {cfg}", "n/a", False, "missing rates")
            continue
        finite = max(m(cfg, r, "output_throughput") for r in RATES[:-1])
        sat = m(cfg, "inf", "output_throughput")
        passed = sat >= SHAPE_TOL * finite and m(cfg, "inf", "median_tpot_ms") >= m(cfg, "1", "median_tpot_ms")
        check(f"shape: {cfg}", f"{sat:.0f} tok/s at inf", passed,
              f"best finite rate {finite:.0f} tok/s; median TPOT {m(cfg, '1', 'median_tpot_ms'):.2f} -> "
              f"{m(cfg, 'inf', 'median_tpot_ms'):.2f} ms")

    have_all = all(len(runs[c]) == len(RATES) for c in REQUIRED)
    # 4. quantization
    if have_all:
        r_fp8 = m("fp8", "1", "median_tpot_ms") / m("bf16", "1", "median_tpot_ms")
        r_int4 = m("int4", "1", "median_tpot_ms") / m("fp8", "1", "median_tpot_ms")
        thr = m("fp8", "inf", "output_throughput") / m("bf16", "inf", "output_throughput")
        check("rate-1 TPOT fp8 / bf16", f"{r_fp8:.3f}", r_fp8 <= TPOT_RATIO_MAX,
              f"<= {TPOT_RATIO_MAX}; weight bytes per step predict {STEP_GB['fp8'] / STEP_GB['bf16']:.2f} plus overhead")
        check("rate-1 TPOT int4 / fp8", f"{r_int4:.3f}", r_int4 <= TPOT_RATIO_MAX,
              f"<= {TPOT_RATIO_MAX}; weight bytes per step predict {STEP_GB['int4'] / STEP_GB['fp8']:.2f} plus overhead")
        check("rate-inf throughput fp8 / bf16", f"{thr:.3f}", thr >= FP8_THROUGHPUT_MIN, f">= {FP8_THROUGHPUT_MIN}")
        info("rate-inf throughput int4 / bf16", f"{m('int4', 'inf', 'output_throughput') / m('bf16', 'inf', 'output_throughput'):.3f}",
             "not graded: explain it in your write-up")
    else:
        check("quantization comparisons", "n/a", False, "need all six rates for bf16, fp8 and int4")

    # 5. quality
    def gsm8k(cfg: str) -> float | None:
        files = sorted((out / "quality" / cfg).rglob("results_*.json"), key=lambda p: p.stat().st_mtime)
        d = _load(files[-1]) if files else None
        try:
            return float(d["results"]["gsm8k"]["exact_match,strict-match"])
        except (TypeError, KeyError):
            return None

    acc = {c: gsm8k(c) for c in ("bf16", "fp8", "int4")}
    for c in ("fp8", "int4"):
        if acc["bf16"] is None or acc[c] is None:
            check(f"GSM8K {c} vs bf16", "n/a", False, "missing lm_eval results (quality/<config>/**/results_*.json)")
        else:
            diff = 100 * (acc[c] - acc["bf16"])
            check(f"GSM8K {c} vs bf16", f"{diff:+.1f} pts", acc[c] >= acc["bf16"] - GSM8K_DROP_MAX,
                  f"{100 * acc[c]:.1f} vs {100 * acc['bf16']:.1f}; must not drop more than {100 * GSM8K_DROP_MAX:.0f} points")

    # 6. acceptance
    spec = _load(out / "spec" / "acceptance.json") or {}
    reported = spec.get("spec_decode_acceptance_length")
    mine = (summary.get("spec") or {}).get("acceptance_length")
    check("EAGLE-3 acceptance length", "n/a" if reported is None else f"{float(reported):.2f}",
          reported is not None and float(reported) >= ACCEPT_LEN_MIN,
          f">= {ACCEPT_LEN_MIN} tokens per target pass at k = 3")
    check("your acceptance length matches vLLM's", "n/a" if mine is None else f"{float(mine):.3f}",
          _close(mine, reported, rel=0.02), "within 2%: the scrapes bracket vLLM's one test prompt too")

    # 7. speculative decoding vs plain bf16
    if have_all:
        s1 = m("bf16", "1", "median_tpot_ms") / m("eagle3", "1", "median_tpot_ms")
        s_inf = m("bf16", "inf", "median_tpot_ms") / m("eagle3", "inf", "median_tpot_ms")
        check("rate-1 TPOT speedup bf16 / eagle3", f"{s1:.2f}x", s1 >= SPEC_SPEEDUP_MIN, f">= {SPEC_SPEEDUP_MIN}")
        check("speedup shrinks under load", f"{s_inf:.2f}x at inf", s_inf < s1, "compute-bound batches leave no slack")
        t_b, t_e = runs["bf16"]["1"].get("generated_texts"), runs["eagle3"]["1"].get("generated_texts")
        if t_b and t_e and len(t_b) == len(t_e):
            same = sum(a == b for a, b in zip(t_b, t_e)) / len(t_b)
            info("greedy outputs identical, bf16 vs eagle3", f"{same:.0%}", "not graded: explain any gap")

    # 8. figure and real data
    fig = out / "frontier.png"
    check("frontier.png", f"{fig.stat().st_size // 1024} KiB" if fig.exists() else "missing",
          fig.exists() and fig.stat().st_size > 1000, "starter.py plot")
    labels = [d.get("label") for by_rate in runs.values() for d in by_rate.values()] + [spec.get("label")]
    check("real data, not rehearsal", "", "synthetic-rehearsal" not in labels,
          "starter.py rehearse output only tests your pipeline")

    width = max(len(r[0]) for r in rows)
    for name, value, status, note in rows:
        print(f"{name:<{width}}  {str(value):>16}  {status:<4}  {note}")
    print(f"\nbuild target: {'PASS' if ok else 'FAIL'}")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Grade the Week 23 serving build.")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="results folder (default build/out)")
    args = ap.parse_args(argv)
    return 0 if grade(args.out) else 1


if __name__ == "__main__":
    raise SystemExit(main())
