"""Week 24 capstone kit, solved. Copy to <your capstone>/mlops_kit.py.

Done for you in the starter: hashing, run manifests, the ML Test Score tally and
the eval writer (eval/per_example.csv + report.json in the format that
weeks/w24/build/evaluate.py reads). The two TODOs, solved here:
  * release_gate: Exercise 10, unchanged.
  * Monitor: a drift monitor with a stated false-alarm budget. One test per
    column per failure mode (distribution, category mix, null rate) plus one
    per pair of numeric columns (correlation), Bonferroni-corrected so that
    P(any false alarm on a clean batch) <= alpha. notes.md §5 and §9.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy import stats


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
# TODO 1 (solved): the release gate, Exercise 10
# ---------------------------------------------------------------------------
def release_gate(baseline, candidate, slices=None, margin: float = 0.01, slice_margin: float = 0.05,
                 min_slice_size: int = 30, alpha: float = 0.05) -> dict:
    d = np.asarray(candidate, float) - np.asarray(baseline, float)          # paired differences
    n = len(d)
    diff = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))
    lcb = diff - NormalDist().inv_cdf(1 - alpha) * se                       # one-sided 95% lower bound
    failing = []
    if slices is not None:
        s = np.asarray(slices)
        for lab in np.unique(s):
            m = s == lab
            if m.sum() >= min_slice_size and d[m].mean() < -slice_margin:
                failing.append(lab.item() if hasattr(lab, "item") else lab)
    return {"promote": bool(lcb > -margin and not failing), "diff": diff, "se": se,
            "lcb": float(lcb), "failing_slices": sorted(failing)}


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
# TODO 2 (solved): the drift monitor
# ---------------------------------------------------------------------------
def _two_sided_z(z: float) -> float:
    return 2.0 * (1.0 - NormalDist().cdf(abs(z)))


class Monitor:
    """Alarm when a batch of production rows does not look like the reference.

    Tests, each giving a p-value:
      * every numeric column: two-sample KS on the non-null values (shape, location, scale);
      * every other column: chi-square on the 2 x K table of category counts, over the
        UNION of categories, so an unseen category counts against the batch;
      * every column: two-proportion z-test on the null rate (KS and chi-square drop nulls);
      * every pair of numeric columns: Fisher z-test on the Pearson correlation of complete
        rows (marginal tests cannot see a change in the joint distribution).
    With m tests, each runs at level alpha / m (Bonferroni), so on clean data
    P(at least one false alarm) <= alpha, whatever the dependence between tests.
    """

    def __init__(self, reference: pd.DataFrame, alpha: float = 0.005):
        self.columns = list(reference.columns)
        self.numeric = [c for c in self.columns
                        if pd.api.types.is_numeric_dtype(reference[c]) and not pd.api.types.is_bool_dtype(reference[c])]
        self.categorical = [c for c in self.columns if c not in self.numeric]
        self.n_ref = len(reference)
        self.ref_values = {c: reference[c].dropna().to_numpy(float) for c in self.numeric}
        self.ref_nulls = {c: int(reference[c].isna().sum()) for c in self.columns}
        self.ref_counts = {c: reference[c].dropna().astype(str).value_counts() for c in self.categorical}
        self.pairs = list(combinations(self.numeric, 2))
        self.ref_corr = {}
        for a, b in self.pairs:
            both = reference[[a, b]].dropna()
            self.ref_corr[(a, b)] = (float(np.corrcoef(both[a], both[b])[0, 1]), len(both))
        self.n_tests = len(self.numeric) + len(self.categorical) + len(self.columns) + len(self.pairs)
        self.alpha = alpha
        self.alpha_each = alpha / self.n_tests
        self.last_report: dict = {}

    def pvalues(self, batch: pd.DataFrame) -> dict:
        p = {}
        n = len(batch)
        for c in self.numeric:
            x = batch[c].dropna().to_numpy(float)
            p[f"ks:{c}"] = float(stats.ks_2samp(self.ref_values[c], x).pvalue) if len(x) else 0.0
        for c in self.categorical:
            cur = batch[c].dropna().astype(str).value_counts()
            cats = sorted(set(self.ref_counts[c].index) | set(cur.index))
            table = np.array([[self.ref_counts[c].get(k, 0) for k in cats], [cur.get(k, 0) for k in cats]])
            p[f"chi2:{c}"] = float(stats.chi2_contingency(table, correction=False)[1]) if len(cats) > 1 else 1.0
        for c in self.columns:
            k1, k2 = self.ref_nulls[c], int(batch[c].isna().sum())
            pooled = (k1 + k2) / (self.n_ref + n)
            if pooled in (0.0, 1.0):
                p[f"nulls:{c}"] = 1.0
            else:
                se = np.sqrt(pooled * (1 - pooled) * (1 / self.n_ref + 1 / n))
                p[f"nulls:{c}"] = _two_sided_z((k2 / n - k1 / self.n_ref) / se)
        for a, b in self.pairs:
            both = batch[[a, b]].dropna()
            r1, n1 = self.ref_corr[(a, b)]
            if len(both) < 10:
                p[f"corr:{a},{b}"] = 1.0
                continue
            r2 = float(np.corrcoef(both[a], both[b])[0, 1])
            z = (np.arctanh(r2) - np.arctanh(r1)) / np.sqrt(1 / (n1 - 3) + 1 / (len(both) - 3))
            p[f"corr:{a},{b}"] = _two_sided_z(z)
        return p

    def check(self, batch: pd.DataFrame) -> bool:
        """True means alarm. Details (failing tests and p-values) go to self.last_report."""
        missing = [c for c in self.columns if c not in batch.columns]
        if missing:                                   # a schema break is always an alarm
            self.last_report = {f"missing:{c}": 0.0 for c in missing}
            return True
        p = self.pvalues(batch)
        self.last_report = {k: v for k, v in p.items() if v < self.alpha_each}
        return bool(self.last_report)


def make_monitor(reference: pd.DataFrame) -> Monitor:
    """evaluate.py calls this with a clean reference DataFrame, then .check(batch) per batch."""
    return Monitor(reference)
