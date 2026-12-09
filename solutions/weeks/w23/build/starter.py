"""Week 23 build (reference solution): serve Qwen3-8B four ways, plus your own model.

    python solutions/weeks/w23/build/starter.py rehearse --out /tmp/w23-rehearsal
    python solutions/weeks/w23/build/starter.py collect --out /tmp/w23-rehearsal
    python solutions/weeks/w23/build/starter.py plot --out /tmp/w23-rehearsal
    python weeks/w23/build/evaluate.py --out /tmp/w23-rehearsal

Handout: weeks/w23/build/BUILD.md. This file mirrors weeks/w23/build/starter.py with
every TODO filled in. It imports the reference serving_metrics from the exercises.py
next to its parent folder.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = ("bf16", "fp8", "int4", "eagle3", "yours")
RATES = ("1", "2", "4", "8", "16", "inf")
PERCENTILES = (50, 90, 99)  # must match --metric-percentiles in BUILD.md


def _exercises():
    """Your Exercise 1 lives in ../exercises.py; collect uses it."""
    spec = importlib.util.spec_from_file_location("w23_exercises", HERE.parent / "exercises.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# TODO 1: read one benchmark file
# ---------------------------------------------------------------------------
def load_run(path: Path) -> tuple[list[dict], float]:
    """Read one `vllm bench serve --save-result --save-detailed` JSON file.

    The file stores parallel per-request lists "errors", "ttfts", "latencies", "itls"
    and "output_lens" (seconds and token counts), plus the run's "duration" in seconds.
    Returns (requests, duration_s), where requests holds one dict per request in the
    format serving_metrics (Exercise 1) takes: {"success", "ttft", "latency", "itl",
    "output_len"}. A request succeeded when its error string is empty AND its output
    length is positive: vLLM records 0 tokens for every failure, and some failures
    carry an empty error string.
    """
    d = json.loads(Path(path).read_text())
    reqs = [
        {"success": err == "" and n > 0, "ttft": t, "latency": lat, "itl": list(itl), "output_len": n}
        for err, t, lat, itl, n in zip(d["errors"], d["ttfts"], d["latencies"], d["itls"], d["output_lens"])
    ]
    return reqs, float(d["duration"])


# ---------------------------------------------------------------------------
# TODO 2: acceptance statistics from the server's Prometheus counters
# ---------------------------------------------------------------------------
def acceptance_from_metrics(before: str, after: str) -> dict:
    """Speculative-decoding statistics from two scrapes of the server's /metrics page.

    Prometheus text has one sample per line, `name{labels} value`; lines starting with
    "#" are comments. Use only names ending in "_total" (prometheus also prints
    "_created" timestamps). Sum each counter over all its label sets, except the
    per-position one, which you keep per position:
        vllm:spec_decode_num_drafts_total           draft rounds (one per request per step)
        vllm:spec_decode_num_draft_tokens_total     tokens proposed
        vllm:spec_decode_num_accepted_tokens_total  tokens accepted
        vllm:spec_decode_num_accepted_tokens_per_pos_total{...,position="k"}
    Work with the differences after - before. Returns
        {"num_drafts", "draft_tokens", "accepted_tokens",
         "acceptance_rate": accepted / draft tokens,
         "acceptance_length": 1 + accepted / drafts (tokens per target forward pass),
         "per_position": [accepted at position k / drafts for k = 0, 1, ...]}.
    """

    def parse(text: str) -> tuple[dict[str, float], dict[int, float]]:
        totals: dict[str, float] = {}
        per_pos: dict[int, float] = {}
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name_labels, value = line.rsplit(None, 1)
            name = name_labels.split("{", 1)[0]
            if not name.startswith("vllm:spec_decode") or not name.endswith("_total"):
                continue
            if name == "vllm:spec_decode_num_accepted_tokens_per_pos_total":
                pos = int(name_labels.split('position="', 1)[1].split('"', 1)[0])
                per_pos[pos] = per_pos.get(pos, 0.0) + float(value)  # sum over engines
            else:
                totals[name] = totals.get(name, 0.0) + float(value)
        return totals, per_pos

    (t0, p0), (t1, p1) = parse(before), parse(after)

    def delta(key: str) -> float:
        name = f"vllm:spec_decode_{key}_total"
        return t1.get(name, 0.0) - t0.get(name, 0.0)

    drafts, proposed, accepted = delta("num_drafts"), delta("num_draft_tokens"), delta("num_accepted_tokens")
    return {
        "num_drafts": drafts,
        "draft_tokens": proposed,
        "accepted_tokens": accepted,
        "acceptance_rate": accepted / proposed,
        "acceptance_length": 1.0 + accepted / drafts,  # the bonus token is always emitted
        "per_position": [(p1[k] - p0.get(k, 0.0)) / drafts for k in sorted(p1)],
    }


# ---------------------------------------------------------------------------
# TODO 3: the figure
# ---------------------------------------------------------------------------
def plot_frontier(summary: dict, path: Path) -> None:
    """Two panels, one line per config, saved to `path` (PNG).

    Left: output throughput (tokens/s, y) against median TPOT (ms, x), one point per
    request rate, labeled with the rate: the throughput-latency frontier.
    Right: p99 TTFT (ms, log scale) against request rate (put "inf" at the right end).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for cfg, runs in summary["runs"].items():
        rates = [r for r in RATES if r in runs]
        x = [runs[r]["median_tpot_ms"] for r in rates]
        y = [runs[r]["output_throughput"] for r in rates]
        (line,) = ax1.plot(x, y, marker="o", label=cfg)
        for r, xi, yi in zip(rates, x, y):
            ax1.annotate(r, (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=7)
        ax2.plot(range(len(rates)), [runs[r]["p99_ttft_ms"] for r in rates], marker="o",
                 color=line.get_color(), label=cfg)
    ax1.set(xlabel="median TPOT (ms)", ylabel="output throughput (tokens/s)",
            title="Throughput vs latency (labels: request rate)")
    ax2.set(xlabel="request rate (req/s)", ylabel="p99 TTFT (ms)", yscale="log", title="Queueing shows up in TTFT")
    ax2.set_xticks(range(len(RATES)), RATES)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Given: collect, the lm-eval reader and the rehearsal data
# ---------------------------------------------------------------------------
def gsm8k_strict(quality_dir: Path) -> float | None:
    """GSM8K strict-match accuracy (0..1) from the newest lm_eval results file in a folder."""
    files = sorted(quality_dir.rglob("results_*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        return None
    return float(json.loads(files[-1].read_text())["results"]["gsm8k"]["exact_match,strict-match"])


def collect(out: Path) -> dict:
    """Recompute every run's metrics with your serving_metrics and write out/summary.json."""
    ex = _exercises()
    summary: dict = {"runs": {}, "quality": {}, "spec": None}
    for cfg in CONFIGS:
        for rate in RATES:
            f = out / "sweeps" / cfg / f"rate-{rate}.json"
            if f.exists():
                reqs, duration = load_run(f)
                summary["runs"].setdefault(cfg, {})[rate] = ex.serving_metrics(reqs, duration, PERCENTILES)
        acc = gsm8k_strict(out / "quality" / cfg)
        if acc is not None:
            summary["quality"][cfg] = acc
    before, after = out / "spec" / "metrics_before.txt", out / "spec" / "metrics_after.txt"
    if before.exists() and after.exists():
        summary["spec"] = acceptance_from_metrics(before.read_text(), after.read_text())
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    n_runs = sum(len(v) for v in summary["runs"].values())
    print(f"wrote {out / 'summary.json'}: {n_runs} runs, quality for {sorted(summary['quality'])}, "
          f"spec {'yes' if summary['spec'] else 'no'}")
    return summary


def rehearse(out: Path, seed: int = 0) -> None:
    """Write SYNTHETIC files in vLLM's and lm_eval's formats, to test collect, plot and
    evaluate.py on your laptop. A toy step-time model makes the numbers, not a GPU, and
    evaluate.py marks rehearsal data FAIL. It uses your Exercise 1 for vLLM's aggregates."""
    ex, rng = _exercises(), random.Random(seed)
    toy = {  # (t0 s, t1 s per sequence, tokens per step): made up, shaped like a real H100
        "bf16": (9e-3, 4e-5, 1.0), "fp8": (5.5e-3, 3e-5, 1.0), "int4": (4e-3, 6e-5, 1.0),
        "eagle3": (11e-3, 9e-5, 2.3), "yours": (3e-3, 1.5e-5, 1.0),
    }
    n_req, n_out, max_batch = 300, 256, 256
    for cfg, (t0, t1, k) in toy.items():
        texts = [f"answer {i}" for i in range(n_req)]
        for rate in RATES:
            lam = math.inf if rate == "inf" else float(rate)
            load = lam * n_out / k  # engine steps demanded per second, times t(B), is B
            batch = min(n_req, max_batch) if math.isinf(lam) else min(max_batch, load * t0 / max(1e-9, 1 - load * t1))
            step = t0 + t1 * batch
            starts, t = [], 0.0
            for _ in range(n_req):
                starts.append(t)
                t += 0.0 if math.isinf(lam) else rng.expovariate(lam)
            ttfts, lats, itls = [], [], []
            for _ in range(n_req):
                ttft = 0.02 + 0.0004 * batch * rng.uniform(0.5, 1.5)
                gaps = [step * rng.uniform(0.9, 1.1) for _ in range(math.ceil((n_out - 1) / k))]
                ttfts.append(ttft)
                itls.append(gaps)
                lats.append(ttft + sum(gaps))
            reqs = [{"success": True, "ttft": a, "latency": b, "itl": c, "output_len": n_out}
                    for a, b, c in zip(ttfts, lats, itls)]
            duration = max(s + lat for s, lat in zip(starts, lats))
            result = {"label": "synthetic-rehearsal", "duration": duration, "errors": [""] * n_req,
                      "ttfts": ttfts, "latencies": lats, "itls": itls, "output_lens": [n_out] * n_req,
                      "start_times": starts, "generated_texts": texts, "request_rate": rate}
            result.update(ex.serving_metrics(reqs, duration, PERCENTILES))
            f = out / "sweeps" / cfg / f"rate-{rate}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(result))
        if cfg in ("bf16", "fp8", "int4"):
            q = out / "quality" / cfg / "rehearsal" / "results_rehearsal.json"
            q.parent.mkdir(parents=True, exist_ok=True)
            acc = {"bf16": 0.76, "fp8": 0.78, "int4": 0.75}[cfg]
            q.write_text(json.dumps({"results": {"gsm8k": {"exact_match,strict-match": acc}}}))
    spec = out / "spec"
    spec.mkdir(parents=True, exist_ok=True)
    counters = {"before": (100, 300, 140, (60, 50, 30)), "after": (9100, 27300, 12740, (5460, 4500, 2780))}
    for when, (drafts, proposed, accepted, per_pos) in counters.items():
        lines = ["# HELP vllm:spec_decode_num_drafts Number of spec decoding drafts."]
        lines += [f'vllm:spec_decode_num_drafts_total{{engine="0"}} {drafts}.0',
                  f'vllm:spec_decode_num_drafts_created{{engine="0"}} 1.7e9',
                  f'vllm:spec_decode_num_draft_tokens_total{{engine="0"}} {proposed}.0',
                  f'vllm:spec_decode_num_accepted_tokens_total{{engine="0"}} {accepted}.0']
        lines += [f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine="0",position="{i}"}} {v}.0'
                  for i, v in enumerate(per_pos)]
        (spec / f"metrics_{when}.txt").write_text("\n".join(lines) + "\n")
    (spec / "acceptance.json").write_text(json.dumps({
        "label": "synthetic-rehearsal", "spec_decode_num_drafts": 9000, "spec_decode_draft_tokens": 27000,
        "spec_decode_accepted_tokens": 12600, "spec_decode_acceptance_length": 2.4}))
    print(f"wrote synthetic rehearsal data to {out} (evaluate.py will FAIL it on purpose)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["collect", "plot", "rehearse"])
    ap.add_argument("--out", type=Path, default=HERE / "out", help="results folder (default build/out)")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "rehearse":
        rehearse(args.out)
    elif args.command == "collect":
        collect(args.out)
    else:
        summary = json.loads((args.out / "summary.json").read_text())
        plot_frontier(summary, args.out / "frontier.png")
        print(f"wrote {args.out / 'frontier.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
