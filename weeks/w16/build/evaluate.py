"""Grade the Week 16 build: on-policy GRPO on GSM8K with OLMo-2-0425-1B (CS336 A5, §4.3).

Target (from the A5 handout, problem grpo_experiments_standard_on_policy): a final validation
accuracy of at least 25%, averaged across random seeds, with 4 seeds, the zero-shot r1_zero prompt
and at least 1,024 validation examples. This script also requires every seed to beat the zero-shot
r1_zero baseline of the untrained model on the same examples.

Input: one or more JSONL files. Each line is one graded validation response:
    {"run": "baseline", "seed": 0, "step": 0, "example_id": 17, "reward": 0.0, "format_reward": 1.0}
    {"run": "grpo",     "seed": 2, "step": 190, "example_id": 17, "reward": 1.0, "format_reward": 1.0,
     "response_len": 143}
"run" is "baseline" for the untrained model's zero-shot r1_zero evaluation and "grpo" (or the name
you pass to --run) for validation passes during training; other run names are ignored.
"reward" and "format_reward" are A5's r1_zero_reward_fn outputs (0 or 1). "response_len" is optional.
For each seed, the record set with the largest "step" is that seed's final evaluation.

Usage:
    python weeks/w16/build/evaluate.py runs/val_*.jsonl
    python weeks/w16/build/evaluate.py runs/all.jsonl --run grpo --min-final-step 190
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

TARGET = 0.25         # handout: final validation accuracy >= 25%, averaged across seeds
MIN_SEEDS = 4         # handout: 4 random seeds
MIN_EXAMPLES = 1024   # handout: at least 1,024 validation examples


def load(paths: list[Path]) -> list[dict]:
    records = []
    for path in paths:
        with open(path) as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    raise SystemExit(f"{path}:{lineno}: not JSON ({e})")
                missing = {"run", "seed", "step", "example_id", "reward"} - rec.keys()
                if missing:
                    raise SystemExit(f"{path}:{lineno}: missing keys {sorted(missing)}")
                if rec["reward"] not in (0, 1, 0.0, 1.0):
                    raise SystemExit(f"{path}:{lineno}: reward must be 0 or 1 (A5 gives no partial credit)")
                records.append(rec)
    return records


def by_example(recs: list[dict], what: str) -> dict:
    out = {}
    for r in recs:
        key = str(r["example_id"])
        if key in out:
            raise SystemExit(f"{what}: example_id {key} appears twice; log each example once per evaluation")
        out[key] = r
    return out


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def grade(records: list[dict], run: str, min_final_step: int) -> bool:
    ok = True
    lines = []

    def check(name: str, passed: bool, detail: str) -> None:
        nonlocal ok
        ok &= passed
        lines.append(f"{'ok  ' if passed else 'FAIL'}  {name:<44} {detail}")

    base_recs = [r for r in records if r["run"] == "baseline"]
    if base_recs:                                   # several baseline passes: use the latest one
        last = max((r["seed"], r["step"]) for r in base_recs)
        base = by_example([r for r in base_recs if (r["seed"], r["step"]) == last], "baseline")
    else:
        base = {}
    check("baseline: zero-shot r1_zero records", len(base) >= MIN_EXAMPLES,
          f"{len(base)} examples (need >= {MIN_EXAMPLES})")

    per_seed = defaultdict(list)
    for r in records:
        if r["run"] == run:
            per_seed[r["seed"]].append(r)
    check(f"{run}: number of seeds", len(per_seed) >= MIN_SEEDS, f"{len(per_seed)} (need >= {MIN_SEEDS})")

    finals, id_sets = {}, []
    for seed in sorted(per_seed, key=str):
        last = max(r["step"] for r in per_seed[seed])
        finals[seed] = (last, by_example([r for r in per_seed[seed] if r["step"] == last], f"seed {seed} step {last}"))
        id_sets.append(frozenset(finals[seed][1]))

    rows = []
    for seed, (step, ex) in finals.items():
        acc = mean(r["reward"] for r in ex.values())
        fmt = mean(r.get("format_reward", float("nan")) for r in ex.values())
        lens = [r["response_len"] for r in ex.values() if "response_len" in r]
        shared = [k for k in ex if k in base]
        base_acc = mean(base[k]["reward"] for k in shared)
        rows.append((seed, step, len(ex), acc, fmt, mean(lens) if lens else float("nan"), base_acc))
        check(f"seed {seed}: final step", step >= min_final_step, f"{step} (need >= {min_final_step})")
        check(f"seed {seed}: validation examples", len(ex) >= MIN_EXAMPLES, f"{len(ex)} (need >= {MIN_EXAMPLES})")
        check(f"seed {seed}: examples covered by the baseline", len(shared) == len(ex),
              f"{len(shared)} of {len(ex)}")
        check(f"seed {seed}: beats the zero-shot baseline", acc > base_acc,
              f"{acc:.3f} vs {base_acc:.3f} on the same examples")
    if id_sets:
        check("all seeds evaluated on the same examples", len(set(id_sets)) == 1,
              f"{len(set(id_sets))} distinct example sets")

    final_mean = mean(r[3] for r in rows)
    check("mean final accuracy across seeds", bool(rows) and final_mean >= TARGET,
          f"{final_mean:.4f} (target >= {TARGET})")

    print(f"{'seed':>6} {'step':>6} {'n':>6} {'acc':>7} {'format':>7} {'len':>7} {'baseline':>9}")
    for seed, step, n, acc, fmt, ln, b in rows:
        print(f"{str(seed):>6} {step:>6} {n:>6} {acc:>7.3f} {fmt:>7.3f} {ln:>7.1f} {b:>9.3f}")
    if rows:
        accs = [r[3] for r in rows]
        print(f"  mean {final_mean:.4f}   min {min(accs):.3f}   max {max(accs):.3f}\n")
    print("\n".join(lines))
    print(f"\nbuild target: {'PASS' if ok else 'FAIL'}")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path, help="JSONL files of graded validation responses")
    ap.add_argument("--run", default="grpo", help="which run name to grade (default: grpo)")
    ap.add_argument("--min-final-step", type=int, default=190,
                    help="smallest acceptable final step; 190 is the last every-10-steps eval of a 200-step run "
                         "counted from 0 (default: 190)")
    args = ap.parse_args(argv)
    return 0 if grade(load(args.files), args.run, args.min_final_step) else 1


if __name__ == "__main__":
    sys.exit(main())
