"""Grade the Week 17 build: the nanochat speedrun, its cost, and the contamination scan.

    python weeks/w17/build/evaluate.py --run DIR           # the 8xH100 speedrun (target mode)
    python weeks/w17/build/evaluate.py --run DIR --free    # the free CPU rehearsal (runs/runcpu.sh)

DIR must hold:
    speedrun.log         the full console log (screen -L -Logfile ... bash runs/speedrun.sh)
                         or, in --free mode, the log of bash runs/runcpu.sh
    analysis.json        your cost and probe record (schema in BUILD.md)
    contamination.json   written by build/starter.py
    writeup.md           your written analysis (>= 600 words)

Targets (BUILD.md explains where each number comes from):
    T1  base model: the speedrun's d24 config, and CORE >= 0.250 (GPT-2 is 0.256525)
    T2  SFT model: all five chat_eval tasks reported, and ChatCORE >= 0.20
    T3  spend <= $100, consistent with node_hours x price, and node_hours >= measured training time
    T4  contamination.json: n = 8, all five eval sets x {sft, pretrain}, every value in [0, 1]
    T5  analysis.json has >= 5 chat probes, and writeup.md has >= 600 words
In --free mode, T1-T3 are replaced by "each pipeline stage finished" checks, with no score target.
Exit code 0 when every check passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

CORE_TARGET = 0.250
GPT2_CORE = 0.256525
CHATCORE_TARGET = 0.20
BUDGET_USD = 100.0
CHAT_TASKS = ("ARC-Easy", "ARC-Challenge", "MMLU", "GSM8K", "HumanEval")
EVAL_SETS = CHAT_TASKS
CORPORA = ("sft", "pretrain")
MIN_PROBES = 5
MIN_WORDS = 600

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_NUM = r"([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"


def split_log(text: str) -> tuple[list[str], list[str]]:
    """Lines before chat_sft starts (tokenizer, base_train, base_eval) and from there on."""
    lines = [_ANSI.sub("", ln).strip() for ln in re.split(r"[\r\n]+", text)]
    for i, ln in enumerate(lines):
        if ln.startswith("Training mixture:"):
            return lines[:i], lines[i:]
    return lines, []


def last(lines: list[str], pattern: str, anywhere: bool = False) -> float | None:
    """The number captured by `pattern` on the last matching line.

    The pattern is anchored at the start of the line unless anywhere=True (for strings that
    are unique, which may follow another rank's progress text on the same line).
    """
    rx = re.compile(pattern)
    val = None
    for ln in lines:
        m = rx.search(ln) if anywhere else rx.match(ln)
        if m:
            val = float(m.group(1))
    return val


def parse(text: str) -> dict:
    base, sft = split_log(text)
    out = {
        "n_layer": last(base, r'"n_layer":\s*(\d+)'),
        "gpu": next((ln for ln in base if ln.startswith("GPU:")), None),
        "flops": last(base, r"Total training FLOPs estimate:\s*" + _NUM),
        "base_minutes": last(base, r"Total training time:\s*" + _NUM + "m"),
        "base_min_val_bpb": last(base, r"Minimum validation bpb:\s*" + _NUM),
        "val_bpb": last(base, r"val bpb:\s*" + _NUM),
        "core": last(base, r"CORE metric:\s*" + _NUM),                  # base_eval; base_train lines start with "Step"
        "sft_started": bool(sft),
        "sft_minutes": last(sft, r"Total training time:\s*" + _NUM + "m"),
        "sft_min_val_bpb": last(sft, r"Minimum validation bpb:\s*" + _NUM),
        "chatcore": last(sft, r"ChatCORE metric:\s*" + _NUM, anywhere=True),           # chat_eval; chat_sft prints "| ChatCORE:"
        "tasks": {t: last(sft, re.escape(t) + r" accuracy:\s*" + _NUM + "%", anywhere=True) for t in CHAT_TASKS},
    }
    mfu = [float(m.group(1)) for ln in base for m in [re.search(r"bf16_mfu:\s*" + _NUM, ln)] if m]
    out["mfu_median_last50"] = statistics.median(mfu[-50:]) if mfu else None
    return out


def check_contamination(path: Path, check) -> None:
    if not path.exists():
        check("T4 contamination.json exists", "-", False, f"missing {path.name}: run build/starter.py")
        return
    try:
        d = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        check("T4 contamination.json parses", "-", False, str(e))
        return
    check("T4 n-gram length", d.get("n"), d.get("n") == 8, "Llama 3 uses 8-grams")
    res, bad, missing = d.get("results", {}), [], []
    for name in EVAL_SETS:
        for corpus in CORPORA:
            s = res.get(name, {}).get(corpus)
            if s is None:
                missing.append(f"{name}/{corpus}")
                continue
            vals = [v for k, v in s.items() if k.startswith("frac") or k == "mean_ratio"]
            if not s.get("n_examples") or not vals or not all(isinstance(v, (int, float)) and 0.0 <= v <= 1.0 for v in vals):
                bad.append(f"{name}/{corpus}")
    check("T4 every eval set x corpus present", f"{10 - len(missing)}/10", not missing,
          ("missing " + ", ".join(missing)) if missing else "")
    check("T4 values are ratios in [0, 1]", f"{10 - len(missing) - len(bad)} ok", not bad,
          ("bad " + ", ".join(bad)) if bad else "")
    shards = d.get("corpora", {}).get("pretrain", {}).get("shards", 0) or 0
    check("T4 pretrain shards scanned", shards, shards >= 1, "more shards give a tighter lower bound")


def check_writeup(run: Path, analysis: dict | None, check) -> None:
    probes = (analysis or {}).get("chat_probes", [])
    good = [p for p in probes if isinstance(p, dict) and str(p.get("prompt", "")).strip() and str(p.get("response", "")).strip()]
    check("T5 chat probes recorded", len(good), len(good) >= MIN_PROBES, f"need >= {MIN_PROBES} with prompt and response")
    w = run / "writeup.md"
    words = len(w.read_text().split()) if w.exists() else 0
    check("T5 writeup.md words", words, words >= MIN_WORDS, f"need >= {MIN_WORDS}")


def check_cost(analysis: dict | None, parsed: dict, check) -> None:
    if analysis is None:
        check("T3 analysis.json exists", "-", False, "missing or invalid analysis.json")
        return
    try:
        cost = float(analysis["total_cost_usd"])
        hours = float(analysis["node_hours"])
        rate = float(analysis["price_per_hour_usd"])
    except (KeyError, TypeError, ValueError):
        check("T3 cost fields", "-", False, "need total_cost_usd, node_hours, price_per_hour_usd")
        return
    check("T3 spend <= $100", f"${cost:.2f}", cost <= BUDGET_USD, f"{analysis.get('provider', '?')}, {analysis.get('instance', '?')}")
    expect = hours * rate
    tol = max(2.0, 0.05 * expect)
    check("T3 spend = node_hours x price", f"${expect:.2f}", abs(cost - expect) <= tol,
          f"within ${tol:.2f} of the ${cost:.2f} you reported")
    trained = ((parsed["base_minutes"] or 0) + (parsed["sft_minutes"] or 0)) / 60
    check("T3 node_hours >= training time", f"{hours:.2f} h", hours >= trained, f"the log shows {trained:.2f} h of training")


def grade(run: Path, free: bool) -> bool:
    rows, ok = [], True

    def check(name, value, passed, note=""):
        nonlocal ok
        ok &= bool(passed)
        rows.append((name, value, "PASS" if passed else "FAIL", note))

    log = run / "speedrun.log"
    if not log.exists():
        print(f"FAIL: missing {log}. Capture the run with: screen -L -Logfile runs/speedrun.log ...")
        return False
    p = parse(log.read_text(errors="replace"))
    try:
        analysis = json.loads((run / "analysis.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        analysis = None

    if free:
        check("base_train finished", p["base_min_val_bpb"], p["base_min_val_bpb"] is not None, "Minimum validation bpb line")
        check("base_eval bpb ran", p["val_bpb"], p["val_bpb"] is not None, "val bpb line")
        check("chat_sft finished", p["sft_min_val_bpb"], p["sft_started"] and p["sft_min_val_bpb"] is not None,
              "Training mixture ... Minimum validation bpb")
    else:
        n_layer = None if p["n_layer"] is None else int(p["n_layer"])
        check("T1 speedrun config (d24)", n_layer, n_layer == 24, "Model config n_layer")
        core = p["core"]
        check("T1 base CORE >= 0.250", core, core is not None and core >= CORE_TARGET,
              "beat GPT-2 (0.256525)" if core is not None and core > GPT2_CORE else "below GPT-2's 0.256525")
        found = [t for t in CHAT_TASKS if p["tasks"][t] is not None]
        check("T2 chat_eval tasks reported", f"{len(found)}/5", len(found) == 5,
              "" if len(found) == 5 else "missing " + ", ".join(t for t in CHAT_TASKS if t not in found))
        cc = p["chatcore"]
        check("T2 SFT ChatCORE >= 0.20", cc, cc is not None and cc >= CHATCORE_TARGET, "issue #860 measured 0.2303 at this commit")
        check_cost(analysis, p, check)
    check_contamination(run / "contamination.json", check)
    check_writeup(run, analysis, check)

    width = max(len(r[0]) for r in rows)
    for name, value, verdict, note in rows:
        v = f"{value:.4f}" if isinstance(value, float) else str(value)
        print(f"{verdict}  {name:<{width}}  {v:>12}  {note}")
    info = {
        "device": p["gpu"], "base training minutes": p["base_minutes"], "SFT training minutes": p["sft_minutes"],
        "training FLOPs": p["flops"], "median bf16 MFU % (last 50 steps)": p["mfu_median_last50"],
        "base min val bpb": p["base_min_val_bpb"], "base_eval val bpb": p["val_bpb"],
        "SFT min val bpb": p["sft_min_val_bpb"],
        **{f"{t} accuracy %": p["tasks"][t] for t in CHAT_TASKS},
    }
    print("report (no target):")
    for k, v in info.items():
        if v is not None:
            print(f"      {k}: {v:.6g}" if isinstance(v, float) and math.isfinite(v) else f"      {k}: {v}")
    print(f"build target: {'PASS' if ok else 'FAIL'}" + (" (free mode: pipeline checks only)" if free else ""))
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="folder with speedrun.log, analysis.json, contamination.json, writeup.md")
    ap.add_argument("--free", action="store_true", help="grade the CPU rehearsal instead of the GPU speedrun")
    args = ap.parse_args(argv)
    return 0 if grade(args.run.expanduser(), args.free) else 1


if __name__ == "__main__":
    sys.exit(main())
