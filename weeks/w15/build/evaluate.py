"""Grade the Week 15 build: a Bradley-Terry reward model, then DPO judged by a gold reward model.

    python weeks/w15/build/evaluate.py --out OUT              # both parts
    python weeks/w15/build/evaluate.py --out OUT --part A     # reward model only

It reads what starter.py writes into OUT:
    rm_test_scores.jsonl     {"idx", "chosen", "rejected"}: RM scores for all 1,000 test pairs
    dpo_heldout_logps.jsonl  {"idx", "policy_chosen", "policy_rejected", "ref_chosen", "ref_rejected"}:
                             summed response log-probs on at least 200 held-out test pairs
    judged.jsonl             {"idx", "dpo_score", "sft_score", "dpo_len", "sft_len"}: gold-RM scores and
                             response lengths (tokens) for at least 300 held-out prompts
    log.json                 run settings written by starter.py (beta, policy_init, judge, ...)

Targets (BUILD.md):
    A   reward-model accuracy on the 1,000 test pairs >= 0.68 (exact ties count 1/2)
    B1  DPO implicit-reward accuracy on the held-out pairs: 95% bootstrap CI lower bound > 0.5
    B2  win rate of DPO over SFT judged by the gold RM, ties 1/2, on >= 300 prompts:
        95% bootstrap CI lower bound > 0.5
Reported but not gated: the 95% intervals, the "longer response wins" baseline (0.5735 on the
same test pairs), the length ratio, and a length-controlled win rate. Exit 0 on PASS, 1 on FAIL.
Only NumPy is needed, so you can run it on your laptop after copying OUT back.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

RM_TARGET = 0.68          # calibrated: trl-lib/Qwen2-0.5B-Reward reached 0.682-0.704 after 6.4k-9.6k pairs
N_TEST_PAIRS = 1000       # trl-lib/ultrafeedback_binarized test split
MIN_HELDOUT_PAIRS = 200   # as in the CS336 supplement's DPO validation set
MIN_JUDGED = 300
LONGER_WINS = 0.5735      # measured on the 1,000 test pairs: a baseline any RM must beat
N_BOOT = 10_000


def read_jsonl(path: Path, keys: tuple[str, ...]) -> tuple[list[dict] | None, str]:
    if not path.exists():
        return None, f"missing {path.name}"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for k, row in enumerate(rows):
        missing = [key for key in keys if key not in row]
        if missing:
            return None, f"{path.name} line {k + 1} lacks {missing}"
        vals = [row[key] for key in keys if key != "idx"]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
            return None, f"{path.name} line {k + 1} has a non-finite or non-numeric value"
    if len({row["idx"] for row in rows}) != len(rows):
        return None, f"{path.name} has duplicate idx values"
    return rows, ""


def wins(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """1 where a > b, 1/2 on exact ties, 0 otherwise."""
    return (a > b).astype(float) + 0.5 * (a == b)


def bootstrap_ci(x: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    """Percentile 95% interval of the mean, resampling items with replacement."""
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def length_controlled(w: np.ndarray, dlen: np.ndarray, iters: int = 50) -> float:
    """Logistic regression of the (soft) win label on the length difference; win rate at zero difference."""
    X = np.column_stack([np.ones_like(dlen), dlen / max(np.std(dlen), 1.0)])
    beta = np.zeros(2)
    for _ in range(iters):                                   # Newton / IRLS with a tiny ridge
        p = 1.0 / (1.0 + np.exp(-X @ beta))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2)
        beta += np.linalg.solve(H, X.T @ (w - p))
    return float(1.0 / (1.0 + np.exp(-beta[0])))


def grade(out: Path, parts: str = "AB") -> bool:
    rows_out, ok = [], True

    def check(name: str, value: float, passed: bool | None, note: str = "") -> None:
        nonlocal ok
        if passed is not None:
            ok &= bool(passed)
        status = "INFO" if passed is None else ("PASS" if passed else "FAIL")
        rows_out.append((name, value, status, note))

    log_path = out / "log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}

    if "A" in parts:
        rm, err = read_jsonl(out / "rm_test_scores.jsonl", ("idx", "chosen", "rejected"))
        if rm is None:
            check("A: RM test accuracy", float("nan"), False, err)
        elif sorted(r["idx"] for r in rm) != list(range(N_TEST_PAIRS)):
            check("A: RM test accuracy", float("nan"), False,
                  f"need idx 0..{N_TEST_PAIRS - 1} exactly once (got {len(rm)} rows): score every test pair")
        else:
            w = wins(np.array([r["chosen"] for r in rm]), np.array([r["rejected"] for r in rm]))
            acc, (lo, hi) = float(w.mean()), bootstrap_ci(w)
            check("A: RM test accuracy", acc, acc >= RM_TARGET,
                  f"target >= {RM_TARGET}; 95% CI [{lo:.3f}, {hi:.3f}]; 'longer wins' gets {LONGER_WINS}")
        check("A: log.json has rm settings", float(all(k in log for k in ("rm_base_model", "n_rm_train_pairs"))),
              all(k in log for k in ("rm_base_model", "n_rm_train_pairs")), "rm_base_model, n_rm_train_pairs")

    if "B" in parts:
        dp, err = read_jsonl(out / "dpo_heldout_logps.jsonl",
                             ("idx", "policy_chosen", "policy_rejected", "ref_chosen", "ref_rejected"))
        beta = float(log.get("beta", 0.1))
        if dp is None:
            check("B1: DPO implicit-reward accuracy", float("nan"), False, err)
        elif len(dp) < MIN_HELDOUT_PAIRS:
            check("B1: DPO implicit-reward accuracy", float("nan"), False,
                  f"{len(dp)} held-out pairs; need at least {MIN_HELDOUT_PAIRS}")
        else:
            pc, pr, rc, rr = (np.array([r[k] for r in dp]) for k in
                              ("policy_chosen", "policy_rejected", "ref_chosen", "ref_rejected"))
            if np.allclose(pc, rc) and np.allclose(pr, rr):
                check("B1: DPO implicit-reward accuracy", 0.5, False,
                      "policy log-probs equal the reference: the policy never changed (or both are the same model)")
            else:
                cw, cl = beta * (pc - rc), beta * (pr - rr)
                w = wins(cw, cl)
                acc, (lo, hi) = float(w.mean()), bootstrap_ci(w)
                check("B1: DPO implicit-reward accuracy", acc, lo > 0.5,
                      f"95% CI [{lo:.3f}, {hi:.3f}] must exclude 0.5; n = {len(dp)}")
                check("B1: mean implicit reward chosen / rejected", float(cw.mean()), None,
                      f"chosen {cw.mean():+.3f}, rejected {cl.mean():+.3f} (beta = {beta:g})")
        jd, err = read_jsonl(out / "judged.jsonl", ("idx", "dpo_score", "sft_score", "dpo_len", "sft_len"))
        if jd is None:
            check("B2: gold-RM win rate, DPO vs SFT", float("nan"), False, err)
        elif len(jd) < MIN_JUDGED:
            check("B2: gold-RM win rate, DPO vs SFT", float("nan"), False,
                  f"{len(jd)} judged prompts; need at least {MIN_JUDGED}")
        else:
            d, s = np.array([r["dpo_score"] for r in jd]), np.array([r["sft_score"] for r in jd])
            dl, sl = np.array([r["dpo_len"] for r in jd], float), np.array([r["sft_len"] for r in jd], float)
            w = wins(d, s)
            wr, (lo, hi) = float(w.mean()), bootstrap_ci(w)
            check("B2: gold-RM win rate, DPO vs SFT", wr, lo > 0.5,
                  f"95% CI [{lo:.3f}, {hi:.3f}] must exclude 0.5; n = {len(jd)}, ties {np.mean(d == s):.1%}")
            check("B2: length ratio DPO / SFT", float(dl.mean() / max(sl.mean(), 1e-9)), None,
                  f"mean tokens {dl.mean():.0f} vs {sl.mean():.0f}")
            check("B2: length-controlled win rate", length_controlled(w, dl - sl), None,
                  "logistic fit on the length difference, read at zero difference")
        judge, rm_base = str(log.get("judge", "")), str(log.get("rm_base_model", ""))
        fine = bool(judge) and "beta" in log and "policy_init" in log and judge != rm_base
        check("B: log.json has beta, policy_init and a separate judge", float(fine), fine,
              f"judge = {judge or '?'}")

    width = max(len(r[0]) for r in rows_out)
    for name, value, status, note in rows_out:
        print(f"{status}  {name:<{width}}  {value:>8.4f}  {note}")
    print(f"\nbuild target: {'PASS' if ok else 'FAIL'}")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="folder written by starter.py")
    ap.add_argument("--part", choices=["A", "B", "AB"], default="AB")
    args = ap.parse_args(argv)
    return 0 if grade(args.out, args.part) else 1


if __name__ == "__main__":
    sys.exit(main())
