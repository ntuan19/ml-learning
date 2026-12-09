"""Grade the Week 24 capstone: the MLOps spine that every track must have.

    python weeks/w24/build/evaluate.py --dir ~/capstone            # everything
    python weeks/w24/build/evaluate.py --dir ~/capstone --monitor-only
    python weeks/w24/build/evaluate.py --dir ~/capstone --seeds 3   # a quick monitor check while you iterate

It reads, from the capstone folder (BUILD.md, "Deliverables"):
    report.json            the claims: scores, the release-gate numbers, ML Test Score
    eval/per_example.csv   one row per eval example: id, slice, baseline, candidate
                           (scores in [0, 1]); track C adds baseline_latency_ms, candidate_latency_ms
    runs/run_a.json, runs/run_b.json   two runs from the same commit, config and data
    mlops_kit.py           your copy of starter.py; it must define make_monitor(reference)
    MODEL_CARD.md, REPORT.md

and checks that the numbers are honest (it recomputes them), that the release
target is met, that training is reproducible, and that your drift monitor
meets its alarm budget and its detection target on synthetic production
streams it generates itself (6 kinds of shift plus clean traffic).
Exit code 0 on PASS, 1 on FAIL. No network, CPU only; about 40 s for the reference
monitor at the default 10 seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

# ---- targets (BUILD.md, "Target and how it is measured") ---------------------
MIN_N_EVAL = 300            # paired examples; see the power calculation in BUILD.md
MIN_SLICES = 2              # slices with at least MIN_SLICE_SIZE rows
MIN_SLICE_SIZE = 30
MAX_MARGIN = 0.01           # you may not loosen the non-inferiority margin beyond this
SLICE_MARGIN = 0.05
ALPHA = 0.05
MAX_REPRO_TOL = 0.005       # largest allowed run-to-run difference in the headline score
LATENCY_RATIO = 0.8         # track C: candidate p95 latency <= 0.8 x baseline p95
MAX_FALSE_ALARM = 0.02      # monitor: share of clean batches that alarm
MIN_POWER = 0.90            # monitor: share of shifted batches that alarm, for EVERY shift
MIN_MLTS = 2.0              # ML Test Score (minimum over the four sections), self-assessed
MIN_REPORT_WORDS = 1000
CARD_HEADINGS = ["intended use", "training data", "evaluation", "limitations", "monitoring"]
REPORT_HEADINGS = ["problem", "system", "evaluation", "release decision", "monitoring",
                   "ml test score", "failure analysis", "next steps"]

# ---- synthetic production streams for the monitor check -----------------------
N_REF, BATCH = 5000, 500
N_CLEAN, N_SHIFTED = 60, 20
SHIFTS = {
    "mean shift (x0 + 0.35 sd)": "mean",
    "scale change (x3 x 1.3)": "scale",
    "category mix (c0 a: 40% -> 30%, d: 10% -> 20%)": "prior",
    "new category (c1 = 'w' in 2% of rows)": "newcat",
    "correlation (x4, x5: 0 -> 0.3, same marginals)": "corr",
    "missing values (x1 null in 2% of rows)": "nulls",
}


def make_rows(n: int, rng: np.random.Generator, kind: str = "clean") -> pd.DataFrame:
    """One batch of synthetic production traffic: 6 numeric and 2 categorical features."""
    x4 = rng.normal(size=n)
    rho = 0.3 if kind == "corr" else 0.0
    x5 = rho * x4 + np.sqrt(1 - rho**2) * rng.normal(size=n)        # N(0, 1) either way
    df = pd.DataFrame({
        "x0": rng.normal(0.35 if kind == "mean" else 0.0, 1.0, n),
        "x1": rng.lognormal(0.0, 0.5, n),
        "x2": rng.normal(5.0, 2.0, n),
        "x3": rng.gamma(2.0, 1.0, n) * (1.3 if kind == "scale" else 1.0),
        "x4": x4,
        "x5": x5,
        "c0": rng.choice(list("abcd"), n, p=[0.3, 0.3, 0.2, 0.2] if kind == "prior" else [0.4, 0.3, 0.2, 0.1]),
        "c1": rng.choice(list("xyz"), n, p=[0.5, 0.3, 0.2]),
    })
    df.loc[rng.uniform(size=n) < 0.02, "x2"] = np.nan                # a normal, known null rate
    if kind == "nulls":
        df.loc[rng.uniform(size=n) < 0.02, "x1"] = np.nan
    if kind == "newcat":
        df.loc[rng.uniform(size=n) < 0.02, "c1"] = "w"
    return df


def grade_monitor(make_monitor, seeds: int = 10, verbose: bool = True) -> tuple[bool, dict]:
    """False-alarm rate on clean streams and detection rate per shift, over `seeds` seeds."""
    alarms = {"clean": []}
    alarms.update({name: [] for name in SHIFTS})
    t0 = time.time()
    for s in range(seeds):
        rng = np.random.default_rng(10_000 + s)
        reference = make_rows(N_REF, rng)
        mon = make_monitor(reference.copy())
        alarms["clean"] += [bool(mon.check(make_rows(BATCH, rng))) for _ in range(N_CLEAN)]
        for name, kind in SHIFTS.items():
            mon = make_monitor(reference.copy())
            alarms[name] += [bool(mon.check(make_rows(BATCH, rng, kind))) for _ in range(N_SHIFTED)]
    rates = {k: float(np.mean(v)) for k, v in alarms.items()}
    ok = rates["clean"] <= MAX_FALSE_ALARM and all(rates[k] >= MIN_POWER for k in SHIFTS)
    if verbose:
        print(f"monitor check: {seeds} seed(s), reference {N_REF} rows, batches of {BATCH}, {time.time() - t0:.1f} s")
        print(f"  {'false-alarm rate on clean batches':<52} {rates['clean']:6.3f}   target <= {MAX_FALSE_ALARM}")
        for k in SHIFTS:
            print(f"  {'detection: ' + k:<52} {rates[k]:6.3f}   target >= {MIN_POWER}")
    return ok, rates


def load_monitor(folder: Path):
    path = folder / "mlops_kit.py"
    spec = importlib.util.spec_from_file_location("capstone_mlops_kit", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(folder))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.pop(0)
    return mod.make_monitor


# ---- the release gate, recomputed (weeks/w24/exercises.py #10) -----------------
def gate(base: np.ndarray, cand: np.ndarray, slices: np.ndarray, margin: float) -> dict:
    d = cand - base
    n = len(d)
    diff, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(n))
    lcb = diff - NormalDist().inv_cdf(1 - ALPHA) * se
    failing = sorted(str(s) for s in np.unique(slices)
                     if (slices == s).sum() >= MIN_SLICE_SIZE and d[slices == s].mean() < -SLICE_MARGIN)
    return {"diff": diff, "se": se, "lcb": lcb, "failing_slices": failing,
            "promote": bool(lcb > -margin and not failing)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def headings(md: str) -> set[str]:
    return {re.sub(r"[^a-z ]", "", h.lower()).strip() for h in re.findall(r"^#{1,4}\s+(.+)$", md, flags=re.M)}


def grade(folder: Path, seeds: int) -> bool:
    rows, ok = [], True

    def check(name: str, passed: bool, note: str = "") -> None:
        nonlocal ok
        ok &= bool(passed)
        rows.append(("PASS" if passed else "FAIL", name, note))

    def done() -> bool:
        width = max(len(r[1]) for r in rows)
        for status, name, note in rows:
            print(f"{status}  {name:<{width}}  {note}")
        print(f"\nbuild target: {'PASS' if ok else 'FAIL'}")
        return ok

    need = ["report.json", "runs/run_a.json", "runs/run_b.json", "mlops_kit.py", "MODEL_CARD.md", "REPORT.md"]
    missing = [p for p in need if not (folder / p).exists()]
    check("required files", not missing, "missing: " + ", ".join(missing) if missing else "all present")
    if missing:
        return done()
    rep = json.loads((folder / "report.json").read_text())

    # 1. The eval file is the one the report describes.
    eval_path = folder / rep.get("eval_file", "eval/per_example.csv")
    if not eval_path.exists():
        check("eval file", False, f"{eval_path} not found")
        return done()
    digest = sha256_file(eval_path)
    check("eval file hash matches report", digest == rep.get("eval_file_sha256"), digest[:12])

    df = pd.read_csv(eval_path)
    cols_ok = {"id", "slice", "baseline", "candidate"} <= set(df.columns)
    check("eval columns", cols_ok, "need id, slice, baseline, candidate")
    if not cols_ok:
        return done()
    base, cand = df["baseline"].to_numpy(float), df["candidate"].to_numpy(float)
    slices = df["slice"].astype(str).to_numpy()
    finite = np.all(np.isfinite(base)) and np.all(np.isfinite(cand))
    in_range = finite and base.min() >= 0 and cand.min() >= 0 and base.max() <= 1 and cand.max() <= 1
    n_big = int(sum((slices == s).sum() >= MIN_SLICE_SIZE for s in np.unique(slices)))
    check(f"eval size: n >= {MIN_N_EVAL}, unique ids", len(df) >= MIN_N_EVAL and df["id"].is_unique, f"n = {len(df)}")
    check("scores finite and in [0, 1]", in_range)
    check(f"slices: >= {MIN_SLICES} with >= {MIN_SLICE_SIZE} rows", n_big >= MIN_SLICES, f"{n_big} large slices")
    if not in_range:
        return done()

    # 2. The report's numbers are the data's numbers.
    g_rep = rep.get("gate", {})
    margin = float(g_rep.get("margin", MAX_MARGIN))
    g = gate(base, cand, slices, margin)
    honest = (np.isclose(rep.get("baseline", {}).get("score", np.nan), base.mean(), atol=1e-9)
              and np.isclose(rep.get("candidate", {}).get("score", np.nan), cand.mean(), atol=1e-9)
              and all(np.isclose(g_rep.get(k, np.nan), g[k], atol=1e-9) for k in ("diff", "se", "lcb"))
              and sorted(map(str, g_rep.get("failing_slices", []))) == g["failing_slices"]
              and bool(g_rep.get("promote")) == g["promote"])
    check("report numbers match the recomputed gate", honest,
          f"baseline {base.mean():.4f}, candidate {cand.mean():.4f}, diff {g['diff']:+.4f}, lcb {g['lcb']:+.4f}")
    check(f"margin <= {MAX_MARGIN}", margin <= MAX_MARGIN + 1e-12, f"margin {margin}")

    # 3. The release target.
    track = str(rep.get("track", "")).upper()
    if track == "C":
        lat_ok = {"baseline_latency_ms", "candidate_latency_ms"} <= set(df.columns)
        ratio = (np.percentile(df["candidate_latency_ms"], 95) / np.percentile(df["baseline_latency_ms"], 95)
                 if lat_ok else np.inf)
        check("track C: candidate non-inferior and promoted", g["promote"], f"lcb {g['lcb']:+.4f} > -{margin}")
        check(f"track C: p95 latency ratio <= {LATENCY_RATIO}", ratio <= LATENCY_RATIO, f"ratio {ratio:.3f}")
    elif track in ("A", "B", "D"):
        check(f"track {track}: promoted and better (lcb > 0)", g["promote"] and g["lcb"] > 0,
              f"lcb {g['lcb']:+.4f}, failing slices {g['failing_slices']}")
    else:
        check("track is one of A, B, C, D", False, f"got {track!r}")

    # 4. Reproducibility.
    ra = json.loads((folder / "runs/run_a.json").read_text())
    rb = json.loads((folder / "runs/run_b.json").read_text())
    same = all(ra.get(k) and ra.get(k) == rb.get(k) for k in ("code_version", "config_sha256", "data_sha256"))
    tol = float(ra.get("tolerance", 0.0))
    gap = abs(float(ra.get("metric", np.nan)) - float(rb.get("metric", np.nan)))
    check("runs: same code, config and data", same, f"code {str(ra.get('code_version'))[:10]}")
    check(f"runs: |metric_a - metric_b| <= tolerance <= {MAX_REPRO_TOL}",
          tol <= MAX_REPRO_TOL and gap <= tol + 1e-12, f"gap {gap:.2e}, tolerance {tol:g}")
    check("run_a's metric is the reported candidate score",
          np.isclose(float(ra.get("metric", np.nan)), cand.mean(), atol=max(tol, 1e-9)))

    # 5. Documentation and the ML Test Score.
    card = headings((folder / "MODEL_CARD.md").read_text())
    report_md = (folder / "REPORT.md").read_text()
    miss_card = [h for h in CARD_HEADINGS if not any(h in x for x in card)]
    miss_rep = [h for h in REPORT_HEADINGS if not any(h in x for x in headings(report_md))]
    n_words = len(re.sub(r"```.*?```", " ", report_md, flags=re.S).split())
    check("MODEL_CARD.md sections", not miss_card, "missing: " + ", ".join(miss_card) if miss_card else "ok")
    check(f"REPORT.md sections and >= {MIN_REPORT_WORDS} words", not miss_rep and n_words >= MIN_REPORT_WORDS,
          (f"missing: {', '.join(miss_rep)}; " if miss_rep else "") + f"{n_words} words")
    m = rep.get("ml_test_score", {})
    parts = [float(m.get(k, 0)) for k in ("data", "model", "infra", "monitoring")]
    check(f"ML Test Score = min of sections >= {MIN_MLTS}",
          np.isclose(float(m.get("final", -1)), min(parts)) and min(parts) >= MIN_MLTS, f"sections {parts}")

    # 6. The drift monitor, on streams it has never seen.
    try:
        mon_ok, rates = grade_monitor(load_monitor(folder), seeds=seeds, verbose=True)
        weakest = min(SHIFTS, key=lambda k: rates[k])
        check("monitor: alarm budget and detection target", mon_ok,
              f"false alarms {rates['clean']:.3f}, weakest detection {rates[weakest]:.2f} ({weakest})")
    except Exception as e:  # the learner's code raised
        check("monitor: alarm budget and detection target", False, f"{type(e).__name__}: {e}")
    return done()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True, help="your capstone folder")
    ap.add_argument("--seeds", type=int, default=10, help="independent monitor streams per scenario (default 10)")
    ap.add_argument("--monitor-only", action="store_true", help="only grade mlops_kit.make_monitor")
    args = ap.parse_args(argv)
    folder = args.dir.expanduser().resolve()
    if args.monitor_only:
        ok, _ = grade_monitor(load_monitor(folder), seeds=args.seeds)
        print(f"\nmonitor target: {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1
    return 0 if grade(folder, args.seeds) else 1


if __name__ == "__main__":
    sys.exit(main())
