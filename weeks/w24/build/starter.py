"""Week 24 capstone kit. Copy it to <your capstone>/mlops_kit.py and fill in the two TODOs.

Done for you: hashing, run manifests, the ML Test Score tally and the eval
writer (eval/per_example.csv + report.json in the format that
weeks/w24/build/evaluate.py reads).

TODO 1, release_gate: port your Exercise 10 (same contract, same numbers).
TODO 2, Monitor: a drift monitor that evaluate.py runs on synthetic production
streams it generates itself: at most 2% of clean batches may alarm, and every
kind of shift must alarm on at least 90% of batches. See BUILD.md, part 4.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Provenance: hashes, code version, run manifests
# ---------------------------------------------------------------------------
def sha256_file(path) -> str:
    """Hex sha256 of a file's bytes, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_paths(paths) -> str:
    """One hash for a set of files or folders: sorted relative paths plus each file's hash."""
    h = hashlib.sha256()
    for p in sorted(Path(p) for p in paths):
        files = sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else [p]
        for f in files:
            h.update(str(f.relative_to(p.parent) if p.is_dir() else f.name).encode())
            h.update(sha256_file(f).encode())
    return h.hexdigest()


def config_hash(config: dict) -> str:
    """sha256 of the config as canonical JSON (sorted keys), so key order never matters."""
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def code_version(repo: str | Path = ".") -> str:
    """The git commit, with '-dirty' if there are uncommitted changes (then the run is not reproducible)."""
    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()
    sha = git("rev-parse", "HEAD")
    return sha + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def write_run_manifest(path, *, metric: float, config: dict, data_paths, tolerance: float,
                       seed: int, repo: str | Path = ".", extra: dict | None = None) -> dict:
    """Write runs/run_a.json (or run_b.json): what produced `metric`, so anyone can redo it."""
    manifest = {
        "metric": float(metric),
        "tolerance": float(tolerance),
        "seed": int(seed),
        "code_version": code_version(repo),
        "config_sha256": config_hash(config),
        "data_sha256": sha256_paths(data_paths),
        "config": config,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **(extra or {}),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


# ---------------------------------------------------------------------------
# ML Test Score (Breck et al. 2017): 0.5 per test done by hand, 1 per automated test
# ---------------------------------------------------------------------------
SECTIONS = ("data", "model", "infra", "monitoring")


def ml_test_score(points: dict) -> dict:
    """points maps each section to its 7 test scores, each 0, 0.5 or 1. Final = min over sections."""
    out = {}
    for s in SECTIONS:
        p = list(points[s])
        if len(p) != 7 or any(x not in (0, 0.5, 1) for x in p):
            raise ValueError(f"{s}: need 7 scores, each 0, 0.5 or 1")
        out[s] = float(sum(p))
    out["final"] = min(out[s] for s in SECTIONS)
    return out


# ---------------------------------------------------------------------------
# TODO 1: the release gate (Exercise 10)
# ---------------------------------------------------------------------------
def release_gate(baseline, candidate, slices=None, margin: float = 0.01, slice_margin: float = 0.05,
                 min_slice_size: int = 30, alpha: float = 0.05) -> dict:
    """Exercise 10's promotion_gate with the champion called `baseline` and the challenger `candidate`.

    d = candidate - baseline (paired), diff = mean(d), se = std(d, ddof=1) / sqrt(n),
    lcb = diff - z_{1-alpha} * se. A slice fails when it has >= min_slice_size rows and
    mean(d) < -slice_margin. promote = (lcb > -margin) and no slice fails.
    Returns {"promote", "diff", "se", "lcb", "failing_slices" (sorted)}.
    evaluate.py recomputes all five numbers from your CSV and fails the build if they differ.
    """
    raise NotImplementedError("TODO 1: port your Exercise 10 promotion_gate")


def write_eval(folder, *, track: str, ids, slices, baseline, candidate, ml_test_points: dict,
               margin: float = 0.01, baseline_latency_ms=None, candidate_latency_ms=None) -> dict:
    """Write eval/per_example.csv and report.json. The gate is computed from the CSV as written."""
    folder = Path(folder)
    df = pd.DataFrame({"id": list(ids), "slice": [str(s) for s in slices],
                       "baseline": np.asarray(baseline, float), "candidate": np.asarray(candidate, float)})
    if baseline_latency_ms is not None:
        df["baseline_latency_ms"] = np.asarray(baseline_latency_ms, float)
        df["candidate_latency_ms"] = np.asarray(candidate_latency_ms, float)
    if not df["id"].is_unique:
        raise ValueError("ids must be unique")
    eval_path = folder / "eval" / "per_example.csv"
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(eval_path, index=False)
    back = pd.read_csv(eval_path)                                           # exactly what the grader reads
    g = release_gate(back["baseline"], back["candidate"], back["slice"].astype(str), margin=margin)
    report = {
        "track": track.upper(),
        "eval_file": "eval/per_example.csv",
        "eval_file_sha256": sha256_file(eval_path),
        "n_eval": int(len(back)),
        "baseline": {"score": float(back["baseline"].mean())},
        "candidate": {"score": float(back["candidate"].mean())},
        "gate": {"margin": float(margin), **g},
        "ml_test_score": ml_test_score(ml_test_points),
    }
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------------------
# TODO 2: the drift monitor
# ---------------------------------------------------------------------------
class Monitor:
    """Alarm when a batch of production rows does not look like the reference.

    evaluate.py builds one Monitor per stream from a clean 5,000-row reference, then calls
    check() on batches of 500 rows: clean ones, and ones with each of six shifts (a mean
    shift, a scale change, a change in category mix, a new category, a change in the
    correlation between two columns whose marginals stay the same, and new missing values).
    Your design decisions, each explained in REPORT.md:
      1. Which test(s) per column, and per failure mode? A distribution test that drops
         NaN cannot see a rise in the null rate; a test over the reference's categories
         cannot see a new one; per-column tests cannot see a change in the joint distribution.
      2. Your false-alarm budget. You will run many tests per batch; what is the chance at
         least one fires on a clean batch, and how do you control it (notes.md §5.4)?
      3. What goes in self.last_report, so that whoever is paged knows what moved.
    You may use scipy.stats or your own Week 24 exercises (copy the functions in).
    Make it general: it must work on any DataFrame, including your capstone's features.
    """

    def __init__(self, reference: pd.DataFrame):
        self.columns = list(reference.columns)
        self.last_report: dict = {}
        # TODO: precompute what check() needs from the reference
        raise NotImplementedError("TODO 2: Monitor.__init__")

    def check(self, batch: pd.DataFrame) -> bool:
        """True means alarm. Put the failing tests and their p-values in self.last_report."""
        raise NotImplementedError("TODO 2: Monitor.check")


def make_monitor(reference: pd.DataFrame) -> Monitor:
    """evaluate.py calls this with a clean reference DataFrame, then .check(batch) per batch."""
    return Monitor(reference)
