"""Grade the Week 12 build: does filtered data beat unfiltered data at equal tokens?

    python weeks/w12/build/evaluate.py                    # both tracks (the build target)
    python weeks/w12/build/evaluate.py --track toy        # the toy smoke test only
    python weeks/w12/build/evaluate.py --out DIR          # another output directory

Reads DIR/runs.jsonl (one JSON object per training run, written by starter.py) and, for the
toy track, audits DIR/toy/filtered.jsonl against DIR/toy/raw.jsonl. It does not import your
code. Prints one line per check and `build target: PASS` only if every check passes.
Targets and how they were calibrated: weeks/w12/build/BUILD.md ("Targets").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# --- the fixed configurations (must match starter.py; both arms of a track use the same one) ---
REF_CONFIGS = {
    "toy": {"vocab_size": 256, "d_model": 128, "n_layers": 2, "n_heads": 4, "ctx": 128, "batch": 32,
            "micro_batch": 32, "steps": 960, "lr": 3e-3, "val_tokens": 2**17, "overlap_n": 50},
    "real": {"vocab_size": 50257, "d_model": 256, "n_layers": 4, "n_heads": 4, "ctx": 256, "batch": 32,
             "micro_batch": 8, "steps": 1024, "lr": 1e-3, "val_tokens": 2**20, "overlap_n": 13},
}
ARMS = ("filtered", "unfiltered")

# --- targets (calibrated in BUILD.md, "Targets") -------------------------------------------
MIN_SEEDS = 3            # seeds per arm; 3 vs 3 makes "every filtered run beats every unfiltered run" p = 0.05
EFFECT_SDS = 3.0         # mean gap must be at least this many pooled within-arm standard deviations
TOY_MIN_GAIN = 0.05      # toy: mean gap in nats/byte (reference pipeline 0.076; dedup only 0.013)
TOKEN_TOL = 0.001        # train tokens equal across all runs of a track, within 0.1%
TOY_MAX_JUNK = 0.01      # toy audit: at most 1% of kept documents come from junk pages
TOY_MAX_NEAR_DUP = 100   # toy audit: documents left from the 50 near-duplicate templates (reference 51)
JUNK_KINDS = {"seo", "foreign", "table", "spam", "error"}
INFO: list[str] = []


def load_runs(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def latest_by_seed(runs: list[dict]) -> dict[str, dict[int, dict]]:
    """arm -> seed -> the most recent run (a rerun of a seed replaces the earlier one)."""
    out: dict[str, dict[int, dict]] = defaultdict(dict)
    for r in runs:
        out[r["arm"]][int(r["seed"])] = r
    return out


def permutation_p(f: list[float], u: list[float]) -> float:
    """One-sided exact permutation p-value of mean(u) - mean(f) over all relabelings."""
    pooled, nf = f + u, len(f)
    observed = np.mean(u) - np.mean(f)
    count = total = 0
    for idx in combinations(range(len(pooled)), nf):
        fs = [pooled[i] for i in idx]
        us = [pooled[i] for i in range(len(pooled)) if i not in idx]
        count += np.mean(us) - np.mean(fs) >= observed - 1e-12
        total += 1
    return count / total


def check_track(track: str, runs: list[dict]) -> list[tuple[bool, str]]:
    res: list[tuple[bool, str]] = []
    by = latest_by_seed([r for r in runs if r.get("track") == track])
    ok_seeds = all(len(by.get(a, {})) >= MIN_SEEDS for a in ARMS)
    res.append((ok_seeds, f"seeds per arm: filtered {len(by.get('filtered', {}))}, unfiltered "
                          f"{len(by.get('unfiltered', {}))} (need >= {MIN_SEEDS} each)"))
    if not ok_seeds:
        return res
    rs = [r for a in ARMS for r in by[a].values()]
    ok_cfg = all(r["config"] == REF_CONFIGS[track] for r in rs)
    res.append((ok_cfg, "every run uses the reference config (same model, steps, batch and LR in both arms)"))
    tokens = [r["train_tokens"] for r in rs]
    expect = REF_CONFIGS[track]["steps"] * REF_CONFIGS[track]["batch"] * REF_CONFIGS[track]["ctx"]
    ok_tok = max(tokens) - min(tokens) <= TOKEN_TOL * expect and abs(min(tokens) - expect) <= TOKEN_TOL * expect
    res.append((ok_tok, f"equal training tokens: {min(tokens):,}-{max(tokens):,} (expected {expect:,})"))
    ok_rep = all(r["unique_windows"] == r["windows_used"] <= r["windows_available"] for r in rs)
    res.append((ok_rep, "no repeated data: every window is unique and the data has enough windows"))
    val_ids = {(r["val_sha256"], r["val_tokens"]) for r in rs}
    res.append((len(val_ids) == 1, f"one validation set for all runs ({len(val_ids)} distinct)"))
    shas = {a: {r["train_sha256"] for r in by[a].values()} for a in ARMS}
    ok_arms = all(len(shas[a]) == 1 for a in ARMS) and shas["filtered"] != shas["unfiltered"]
    res.append((ok_arms, "each arm trains on one data file, and the two files differ"))
    f = [by["filtered"][s]["val_loss"] for s in sorted(by["filtered"])]
    u = [by["unfiltered"][s]["val_loss"] for s in sorted(by["unfiltered"])]
    if not all(math.isfinite(x) for x in f + u):
        res.append((False, "validation losses are finite"))
        return res
    gap = float(np.mean(u) - np.mean(f))
    sd = math.sqrt((np.var(f, ddof=1) + np.var(u, ddof=1)) / 2)
    unit = "nats/byte" if track == "toy" else "nats/token"
    res.append((max(f) < min(u), f"every filtered run beats every unfiltered run: worst filtered {max(f):.4f}, "
                                 f"best unfiltered {min(u):.4f} (permutation p = {permutation_p(f, u):.3f})"))
    res.append((gap >= EFFECT_SDS * sd, f"gap {gap:+.4f} {unit} >= {EFFECT_SDS:g} x pooled seed sd {sd:.4f}"))
    if track == "toy":
        res.append((gap >= TOY_MIN_GAIN, f"toy gap {gap:+.4f} >= {TOY_MIN_GAIN} nats/byte"))
    for a in ARMS:
        ov = [r.get("val_ngram_overlap", float("nan")) for r in by[a].values()]
        n = next(iter(by[a].values())).get("overlap_n", "?")
        INFO.append(f"  INFO  {track}/{a}: val {n}-gram overlap with the training windows {np.mean(ov):.4f}")
    return res


def audit_toy(out: Path) -> list[tuple[bool, str]]:
    raw_p, filt_p = out / "toy" / "raw.jsonl", out / "toy" / "filtered.jsonl"
    if not (raw_p.exists() and filt_p.exists()):
        return [(False, f"toy audit: need {raw_p} and {filt_p} (run toy-data and toy-filter)")]
    line_kinds: dict[str, set] = defaultdict(set)
    for line in raw_p.read_text().splitlines():
        page = json.loads(line)
        for ln in page["text"].split("\n"):
            line_kinds[ln.strip()].add(page["kind"])
    kept = [json.loads(line)["text"] for line in filt_p.read_text().splitlines() if line.strip()]
    if not kept:
        return [(False, "toy audit: filtered.jsonl is empty")]
    kinds = [line_kinds.get(max((ln.strip() for ln in d.split("\n")), key=len), {"?"}) for d in kept]
    junk = sum(bool(k & JUNK_KINDS) for k in kinds) / len(kept)
    near = sum("near_dup" in k for k in kinds)
    exact = len(kept) - len({hashlib.sha256(d.encode()).digest() for d in kept})
    return [
        (junk <= TOY_MAX_JUNK, f"toy audit: {junk:.1%} of kept documents come from junk pages (<= {TOY_MAX_JUNK:.0%})"),
        (exact == 0, f"toy audit: {exact} exact duplicate documents left (need 0)"),
        (near <= TOY_MAX_NEAR_DUP, f"toy audit: {near} documents left from the near-duplicate templates "
                                   f"(<= {TOY_MAX_NEAR_DUP})"),
    ]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(HERE / "out"))
    p.add_argument("--track", choices=["toy", "real", "all"], default="all")
    args = p.parse_args(argv)
    out = Path(args.out)
    runs = load_runs(out / "runs.jsonl")
    results: list[tuple[bool, str]] = []
    for track in (["toy", "real"] if args.track == "all" else [args.track]):
        print(f"[{track}]")
        rs = check_track(track, runs) + (audit_toy(out) if track == "toy" else [])
        for ok, msg in rs:
            print(f"  {'ok  ' if ok else 'FAIL'}  {msg}")
        while INFO:
            print(INFO.pop(0))
        results += rs
    passed = bool(results) and all(ok for ok, _ in results)
    label = "build target" if args.track == "all" else f"{args.track} track"
    print(f"{label}: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
