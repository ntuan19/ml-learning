"""Grade the Week 9 build: CS336 A1 training runs and the modded-nanogpt speed run.

    python weeks/w09/build/evaluate.py tinystories runs/ts_main.jsonl
    python weeks/w09/build/evaluate.py tinystories runs/ts_low.jsonl --low-resource
    python weeks/w09/build/evaluate.py owt runs/owt_main.jsonl
    python weeks/w09/build/evaluate.py modded logs/RUN1.txt logs/RUN2.txt logs/RUN3.txt
    python weeks/w09/build/evaluate.py all --tinystories A.jsonl --owt B.jsonl --modded logs/*.txt

A1 runs are JSON Lines files written by YOUR training loop (BUILD.md, "Logging format"):
    {"event": "config", "dataset": "tinystories", "vocab_size": 10000, "context_length": 256,
     "d_model": 512, "num_layers": 4, ...}                                  # first line
    {"event": "eval", "step": 500, "tokens": 16384000, "wallclock_s": 61.2, "val_loss": 2.31}
The metric is the val_loss of the LAST eval line; `tokens` there is the number of training
tokens processed so far. modded-nanogpt runs are its own log files (logs/<run_id>.txt); the
metric is val_loss on each log's final line `step:N/N val_loss:... train_time:...ms ...`,
averaged over the runs you pass (the speed run's own rule is a mean over runs).

Targets (BUILD.md; sources there):
    tinystories     val_loss <= 1.45 after 327,680,000 tokens (+-5%), A1 architecture
    --low-resource  val_loss <= 2.00 after 40,000,000 tokens (+-5%), same architecture
    owt             val_loss <= 5.00 after 327,680,000 tokens (+-5%), vocab 32,000
    modded          mean final val_loss <= 3.28 on the FineWeb validation tokens, every run finished
Exit code 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

A1_ARCH = {"context_length": 256, "d_model": 512, "num_layers": 4}
TARGETS = {
    # name: (dataset, vocab_size, token budget, max val loss)
    "tinystories": ("tinystories", 10_000, 327_680_000, 1.45),
    "tinystories-low": ("tinystories", 10_000, 40_000_000, 2.00),
    "owt": ("owt", 32_000, 327_680_000, 5.00),
}
TOKEN_SLACK = 0.05
MODDED_TARGET = 3.28
MODDED_RECORD_MIN = 0.665  # record #92 (2026-08-30), README at commit 4ea6b93
MODDED_LINE = re.compile(r"^step:(\d+)/(\d+) val_loss:([0-9.]+) train_time:(\d+)ms")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{i}: not valid JSON ({e.msg})") from None
    return rows


def grade_a1(path: Path, target: str) -> tuple[bool, str]:
    dataset, vocab, budget, max_loss = TARGETS[target]
    try:
        rows = read_jsonl(path)
    except (OSError, ValueError) as e:
        return False, str(e)
    configs = [r for r in rows if r.get("event") == "config"]
    evals = [r for r in rows if r.get("event") == "eval"]
    if not configs:
        return False, "no {\"event\": \"config\"} line"
    if not evals:
        return False, "no {\"event\": \"eval\"} lines"
    cfg = configs[0]
    problems = []
    if cfg.get("dataset") != dataset:
        problems.append(f"dataset is {cfg.get('dataset')!r}, expected {dataset!r}")
    if cfg.get("vocab_size") != vocab:
        problems.append(f"vocab_size is {cfg.get('vocab_size')}, expected {vocab}")
    for key, want in A1_ARCH.items():
        if cfg.get(key) != want:
            problems.append(f"{key} is {cfg.get(key)}, expected {want} (the A1 architecture)")
    last = evals[-1]
    try:
        loss, tokens = float(last["val_loss"]), int(last["tokens"])
    except (KeyError, TypeError, ValueError):
        return False, "the last eval line needs numeric 'val_loss' and 'tokens'"
    if not math.isfinite(loss):
        problems.append(f"final val_loss is {loss}")
    lo, hi = budget * (1 - TOKEN_SLACK), budget * (1 + TOKEN_SLACK)
    if not lo <= tokens <= hi:
        problems.append(f"trained on {tokens:,} tokens; the target assumes {budget:,} (+-{TOKEN_SLACK:.0%})")
    if not loss <= max_loss:
        problems.append("val_loss above the target")
    detail = f"final val_loss {loss:.4f} (target <= {max_loss:.2f}) at step {last.get('step')}, {tokens:,} tokens"
    if "wallclock_s" in last:
        detail += f", {float(last['wallclock_s']) / 60:.1f} min"
    if problems:
        return False, detail + "; " + "; ".join(problems)
    return True, detail


def final_modded(path: Path) -> tuple[float, float, str | None]:
    """(final val_loss, train_time in minutes, problem or None) for one modded-nanogpt log."""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError as e:
        return math.nan, math.nan, str(e)
    vals = [m for m in map(MODDED_LINE.match, lines) if m]
    if not vals:
        return math.nan, math.nan, f"{path.name}: no 'step:N/N val_loss:...' lines (is this a modded-nanogpt log?)"
    step, total, loss, ms = int(vals[-1][1]), int(vals[-1][2]), float(vals[-1][3]), int(vals[-1][4])
    if step != total:
        return loss, ms / 60000, f"{path.name}: did not finish (last validation at step {step}/{total})"
    return loss, ms / 60000, None


def grade_modded(paths: list[Path]) -> tuple[bool, str]:
    runs = [final_modded(p) for p in paths]
    problems = [r[2] for r in runs if r[2]]
    if problems:
        return False, "; ".join(problems)
    losses = [r[0] for r in runs]
    mean = sum(losses) / len(losses)
    detail = (f"mean final val_loss {mean:.4f} over {len(runs)} run(s) (target <= {MODDED_TARGET}); "
              f"runs {', '.join(f'{l:.4f}' for l in losses)}; best train_time {min(r[1] for r in runs):.3f} min "
              f"(record {MODDED_RECORD_MIN} min)")
    if not mean <= MODDED_TARGET:
        return False, detail + "; mean above the target"
    return True, detail


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    for name in ("tinystories", "owt"):
        p = sub.add_parser(name)
        p.add_argument("log", type=Path)
        if name == "tinystories":
            p.add_argument("--low-resource", action="store_true", help="the CPU/MPS target: 40M tokens, <= 2.00")
    sub.add_parser("modded").add_argument("logs", type=Path, nargs="+")
    p = sub.add_parser("all", help="the full build: H100 TinyStories, OWT and modded-nanogpt")
    p.add_argument("--tinystories", type=Path, required=True)
    p.add_argument("--owt", type=Path, required=True)
    p.add_argument("--modded", type=Path, nargs="+", required=True)
    args = ap.parse_args(argv)

    if args.part == "tinystories":
        results = [("TinyStories" + (" (low-resource)" if args.low_resource else ""),
                    *grade_a1(args.log, "tinystories-low" if args.low_resource else "tinystories"))]
    elif args.part == "owt":
        results = [("OpenWebText", *grade_a1(args.log, "owt"))]
    elif args.part == "modded":
        results = [("modded-nanogpt", *grade_modded(args.logs))]
    else:
        results = [("TinyStories", *grade_a1(args.tinystories, "tinystories")),
                   ("OpenWebText", *grade_a1(args.owt, "owt")),
                   ("modded-nanogpt", *grade_modded(args.modded))]
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    ok = all(r[1] for r in results)
    print(f"\nbuild target: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
