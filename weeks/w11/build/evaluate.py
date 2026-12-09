"""Grade the Week 11 build from its run log.

    python weeks/w11/build/evaluate.py                 # reads weeks/w11/build/out/
    python weeks/w11/build/evaluate.py --out DIR       # or another output directory

Reads DIR/runs.jsonl (one JSON object per training run, written by starter.py) and
DIR/prediction.json (written by `starter.py fit` before the held-out run). It recomputes
every FLOP count and refits the IsoFLOP minima itself, so a bug in your starter code cannot
grade itself. Prints one line per check and PASS only if every check passes.
Targets and how they were calibrated: weeks/w11/build/BUILD.md.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# --- targets (measured values and margins: BUILD.md, "Calibration") ---------------
LADDER_MIN_TOKENS = 3_200_000      # each ladder run sees at least this many tokens (200 x 16,384)
MODERN_GAIN = 0.20                 # R5_gqa must beat R0_gpt2 by at least this (nats)
MOE_GAIN = 0.0                     # R6_moe must beat R5_gqa by at least this (nats); see BUILD.md
MAX_EXPERT_LOAD = 1.5              # max/mean tokens per expert over the last 100 steps
FLOP_TOL = 0.01                    # logged FLOPs vs FLOPs recomputed from the config
BUDGET_TOL = 0.03                  # a sweep run's FLOPs vs its budget
MIN_BUDGETS, MIN_PER_BUDGET = 3, 5
MIN_EXTRAPOLATION = 3.0            # held-out budget / largest sweep budget
N_CHOICE_FACTOR = 2.0              # chosen N within this factor of the refit N_opt
HOLDOUT_TOL = 0.05                 # |actual - predicted| / predicted on the held-out run

LADDER = {   # rung: settings it must have (everything else as in R0_gpt2)
    "R0_gpt2": dict(norm="layernorm", pos="learned", ffn="gelu", qk_norm=False, n_experts=0),
    "R1_rmsnorm": dict(norm="rmsnorm", pos="learned", ffn="gelu", qk_norm=False, n_experts=0),
    "R2_rope": dict(norm="rmsnorm", pos="rope", ffn="gelu", qk_norm=False, n_experts=0),
    "R3_swiglu": dict(norm="rmsnorm", pos="rope", ffn="swiglu", qk_norm=False, n_experts=0),
    "R4_qknorm": dict(norm="rmsnorm", pos="rope", ffn="swiglu", qk_norm=True, n_experts=0),
    "R5_gqa": dict(norm="rmsnorm", pos="rope", ffn="swiglu", qk_norm=True, n_experts=0),
    "R6_moe": dict(norm="rmsnorm", pos="rope", ffn="swiglu", qk_norm=True),
}
NOISE = ("R3_swiglu", "R3_swiglu_seed1", "R3_swiglu_seed2")


def flops_per_token(c: dict) -> float:
    """Training FLOPs per token: 6 x (weights a token multiplies through) + 12 L T d_attn."""
    d, L, H, Hkv = c["d_model"], c["n_layers"], c["n_heads"], c["n_kv_heads"]
    hd = d // H
    norm = d if c["norm"] == "rmsnorm" else 2 * d
    weights_per_layer = d * hd * (2 * H + 2 * Hkv) + 2 * norm + (2 * hd if c["qk_norm"] else 0)
    if c["n_experts"]:
        weights_per_layer += d * c["n_experts"] + c["top_k"] * 3 * d * c["d_expert"]
    else:
        weights_per_layer += (3 if c["ffn"] == "swiglu" else 2) * d * c["d_ff"]
    n = L * weights_per_layer + norm + d * c["vocab_size"]
    return 6.0 * n + 12.0 * L * c["context"] * H * hd


def flop_params(c: dict) -> float:
    d_attn = c["n_heads"] * (c["d_model"] // c["n_heads"])   # = d_model for every config in this build
    return (flops_per_token(c) - 12.0 * c["n_layers"] * c["context"] * d_attn) / 6.0


def isoflop_vertex(n, loss):
    u = np.log(np.asarray(n, float))
    a, b, c = np.polyfit(u, np.asarray(loss, float), 2)
    if a <= 0:
        return None
    u0 = -b / (2 * a)
    return math.exp(u0) if u.min() <= u0 <= u.max() else None


class Report:
    def __init__(self):
        self.ok = True

    def check(self, passed: bool, label: str, detail: str = "") -> bool:
        self.ok &= bool(passed)
        print(f"  [{'PASS' if passed else 'FAIL'}] {label}" + (f": {detail}" if detail else ""))
        return passed


def grade(out: Path) -> bool:
    rep = Report()
    log = out / "runs.jsonl"
    if not log.exists():
        print(f"FAIL: {log} not found (run starter.py ladder / sweep first)")
        return False
    runs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    by_name = {r["name"]: r for r in runs}

    print("Part A: architecture ladder")
    missing = [n for n in list(LADDER) + list(NOISE[1:]) if n not in by_name]
    if rep.check(not missing, "all rungs and noise seeds logged", f"missing {missing}" if missing else ""):
        for name, want in LADDER.items():
            r = by_name[name]
            cfg = r["config"]
            bad = {k: cfg.get(k) for k, v in want.items() if cfg.get(k) != v}
            fine = math.isfinite(r["val_loss"]) and r["tokens"] >= LADDER_MIN_TOKENS and not bad
            rep.check(fine, f"{name:12s} val {r['val_loss']:.4f}", f"wrong settings {bad}" if bad else
                      ("" if fine else "non-finite loss or too few tokens"))
        same = {k: by_name["R0_gpt2"]["config"][k] for k in ("d_model", "n_layers", "n_heads", "vocab_size", "context")}
        rep.check(all(all(by_name[n]["config"][k] == v for k, v in same.items()) for n in LADDER),
                  "every rung keeps d_model, n_layers, n_heads, vocab and context of R0")
        seeds = [by_name[n]["val_loss"] for n in NOISE]
        sigma = float(np.std(seeds, ddof=1))
        print(f"  run-to-run noise (std of 3 seeds of R3): {sigma:.4f} nats")
        r0, r5, r6 = (by_name[n]["val_loss"] for n in ("R0_gpt2", "R5_gqa", "R6_moe"))
        rep.check(r0 - r5 >= MODERN_GAIN, f"modern dense (R5) beats GPT-2 (R0) by >= {MODERN_GAIN}", f"{r0 - r5:+.4f}")
        rep.check(r5 - r6 >= MOE_GAIN, f"MoE (R6) vs dense (R5) at equal active FLOPs: R5 - R6 >= {MOE_GAIN}", f"{r5 - r6:+.4f}")
        kv4, kv5 = by_name["R4_qknorm"]["kv_bytes_per_token"], by_name["R5_gqa"]["kv_bytes_per_token"]
        c4, c5 = by_name["R4_qknorm"]["config"], by_name["R5_gqa"]["config"]
        rep.check(c5["n_kv_heads"] < c5["n_heads"] and kv4 * c5["n_kv_heads"] == kv5 * c4["n_kv_heads"],
                  "GQA cuts KV-cache bytes by n_heads / n_kv_heads", f"{kv4} -> {kv5} bytes/token")
        f5, f6 = flops_per_token(c5), flops_per_token(by_name["R6_moe"]["config"])
        rep.check(abs(f6 / f5 - 1) < 0.02, "R6 and R5 cost the same FLOPs per token", f"ratio {f6 / f5:.4f}")
        load = by_name["R6_moe"].get("max_expert_load")
        rep.check(load is not None and load <= MAX_EXPERT_LOAD, f"expert load balanced (max/mean <= {MAX_EXPERT_LOAD})",
                  f"{load}")

    print("Part B: IsoFLOP sweep and held-out prediction")
    sweep = [r for r in runs if r.get("kind") == "sweep"]
    for r in runs:
        want = flops_per_token(r["config"]) * r["tokens"]
        if abs(r["flops"] / want - 1) > FLOP_TOL:
            rep.check(False, f"{r['name']}: logged FLOPs match the config", f"{r['flops']:.3e} vs {want:.3e}")
    budgets = sorted({r["budget"] for r in sweep})
    full = [b for b in budgets if sum(1 for r in sweep if r["budget"] == b) >= MIN_PER_BUDGET]
    rep.check(len(full) >= MIN_BUDGETS, f">= {MIN_BUDGETS} budgets with >= {MIN_PER_BUDGET} sizes each",
              f"{len(full)} budgets: {[f'{b:.3g}' for b in full]}")
    off = [r["name"] for r in sweep if abs(flops_per_token(r["config"]) * r["tokens"] / r["budget"] - 1) > BUDGET_TOL]
    rep.check(not off, f"every sweep run spends its budget (+-{BUDGET_TOL:.0%})", f"off: {off}" if off else "")
    C, N = [], []
    for b in full:
        rs = [r for r in sweep if r["budget"] == b and math.isfinite(r["val_loss"])]
        n_opt = isoflop_vertex([flop_params(r["config"]) for r in rs], [r["val_loss"] for r in rs])
        if rep.check(n_opt is not None, f"budget {b:.3g}: convex profile with an interior minimum",
                     f"N_opt = {n_opt / 1e6:.2f}M" if n_opt else "add sizes around the minimum"):
            C.append(b), N.append(n_opt)
    pred_path = out / "prediction.json"
    if not rep.check(pred_path.exists(), "prediction.json written by `starter.py fit`"):
        return rep.ok
    pred = json.loads(pred_path.read_text())
    if len(C) >= 2:
        a, logk = np.polyfit(np.log(C), np.log(N), 1)
        n_ref = math.exp(logk) * pred["holdout_budget"] ** a
        print(f"  refit: N_opt ~ C^{a:.3f}; predicts N_opt = {n_ref / 1e6:.2f}M at C = {pred['holdout_budget']:.0e}")
        rep.check(0 < a < 1, "both N_opt and D_opt grow with compute (0 < a < 1)", f"a = {a:.3f}")
        hold = [r for r in runs if r.get("kind") == "holdout"]
        if rep.check(len(hold) == 1, "exactly one held-out run logged", f"found {len(hold)}"):
            h = hold[0]
            n_h = flop_params(h["config"])
            rep.check(pred["holdout_budget"] >= MIN_EXTRAPOLATION * max(full),
                      f"held-out budget >= {MIN_EXTRAPOLATION:g}x the largest sweep budget", f"{pred['holdout_budget']:.0e}")
            rep.check(abs(h["flops"] / pred["holdout_budget"] - 1) <= BUDGET_TOL, "held-out run spends the held-out budget")
            rep.check(h["config"]["d_model"] == pred["chosen_d_model"], "held-out run uses the predicted model")
            rep.check(1 / N_CHOICE_FACTOR <= n_h / n_ref <= N_CHOICE_FACTOR,
                      f"its size is within {N_CHOICE_FACTOR:g}x of the refit N_opt", f"{n_h / 1e6:.2f}M vs {n_ref / 1e6:.2f}M")
            rep.check(pred["made_at"] < h["started_at"], "prediction made before the held-out run started",
                      f"{pred['made_at']} vs {h['started_at']}")
            err = (h["val_loss"] - pred["predicted_loss"]) / pred["predicted_loss"]
            rep.check(abs(err) <= HOLDOUT_TOL, f"held-out loss within {HOLDOUT_TOL:.0%} of the prediction",
                      f"predicted {pred['predicted_loss']:.4f}, got {h['val_loss']:.4f} ({err:+.2%})")
    print("PASS" if rep.ok else "FAIL")
    return rep.ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "out"))
    args = ap.parse_args(argv)
    return 0 if grade(Path(args.out)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
