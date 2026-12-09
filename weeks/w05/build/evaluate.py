"""Grade the Week 5 build: an airbench-style CIFAR-10 speed run.

    python weeks/w05/build/evaluate.py --data ~/data/cifar10              # reads weeks/w05/build/out/
    python weeks/w05/build/evaluate.py --data DIR --out DIR --tag main
    python weeks/w05/build/evaluate.py --data DIR --accuracy-only         # no GPU reference timing (never PASS)

It reads what starter.py writes for configuration `tag` (default "main"):
    run_<tag>_seed<k>.json    seed, epochs, seconds, tta_acc, gpu, ...
    preds_<tag>_seed<k>.npy   (10000,) int predicted labels on the CIFAR-10 test set
and the reference timing you record from airbench's own script (BUILD.md, step 0):
    reference.json            {"script": "legacy/airbench94.py", "gpu": "<name>", "seconds": [...]}
It recomputes every accuracy from the predictions and the true test labels (read
from cifar-10-batches-py/test_batch under --data), so a reported number that does
not match its predictions fails.

Target (BUILD.md): at least 5 runs with distinct seeds; mean test accuracy >= 93.90%;
at most 10 epochs per run; mean time per run <= 1.5 x the mean time of airbench94.py
on the same GPU model. Exit code 0 on PASS, 1 on FAIL.

Why 93.90% and not 94.00%: airbench94 averages 94.01% with a run-to-run standard
deviation of 0.128% (Jordan 2024, Table 4, n = 10,000 runs). The mean of 5 runs of a
faithful reimplementation then has a standard deviation of 0.128 / sqrt(5) = 0.057%,
so it lands below 94.00% almost half the time, but below 94.01 - 2 x 0.057 = 93.90%
only about 3% of the time.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TARGET_ACC = 0.9390
MAX_EPOCHS = 10.0
TIME_FACTOR = 1.5
MIN_RUNS = 5


class _ArraysOnly(pickle.Unpickler):
    """CIFAR-10's python batches are pickles: allow only the NumPy array machinery."""
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")
        if name == "_reconstruct":
            return np.ndarray.__reduce__(np.zeros(0))[0]
        return getattr(np, name)


def test_labels(data_dir: Path) -> np.ndarray:
    data_dir = Path(data_dir).expanduser()
    for cand in (data_dir / "cifar-10-batches-py", data_dir):
        path = cand / "test_batch"
        if path.exists():
            with open(path, "rb") as f:
                d = _ArraysOnly(f, encoding="bytes").load()
            labels = np.asarray(d[b"labels"], dtype=np.int64)
            if labels.shape != (10000,):
                raise ValueError(f"{path} has {labels.shape} labels, expected 10000")
            return labels
    raise FileNotFoundError(f"no cifar-10-batches-py/test_batch under {data_dir}")


def load_runs(out: Path, tag: str) -> list[dict]:
    runs = []
    for f in sorted(out.glob(f"run_{tag}_seed*.json")):
        r = json.loads(f.read_text())
        m = re.fullmatch(rf"run_{re.escape(tag)}_seed(-?\d+)\.json", f.name)
        r["_preds_file"] = out / f"preds_{tag}_seed{m.group(1)}.npy"
        runs.append(r)
    return runs


def grade(out: Path, data: Path, tag: str = "main", accuracy_only: bool = False) -> bool:
    rows, ok = [], True

    def check(name: str, value: str, passed: bool | None, note: str = "") -> None:
        nonlocal ok
        if passed is not None:
            ok &= bool(passed)
        rows.append(("PASS" if passed else ("SKIP" if passed is None else "FAIL"), name, value, note))

    labels = test_labels(data)
    runs = load_runs(out, tag)
    if not runs:
        print(f"FAIL: no run_{tag}_seed*.json in {out}. Run starter.py first.")
        return False

    accs, secs, seeds, gpus = [], [], set(), set()
    for r in runs:
        pf = r["_preds_file"]
        if not pf.exists():
            check(f"seed {r.get('seed')}: predictions", "missing", False, pf.name)
            continue
        preds = np.load(pf)
        if preds.shape != labels.shape:
            check(f"seed {r.get('seed')}: predictions", str(preds.shape), False, "need (10000,)")
            continue
        acc = float(np.mean(preds == labels))
        reported = float(r.get("tta_acc", float("nan")))
        if not abs(acc - reported) <= 1e-4:
            check(f"seed {r.get('seed')}: reported accuracy", f"{reported:.4f}", False,
                  f"but its predictions score {acc:.4f}")
        accs.append(acc)
        secs.append(float(r["seconds"]))
        seeds.add(r.get("seed"))
        gpus.add(r.get("gpu", "unknown"))
        epochs = float(r.get("epochs", float("inf")))
        if epochs > MAX_EPOCHS:
            check(f"seed {r.get('seed')}: epochs", f"{epochs:g}", False, f"at most {MAX_EPOCHS:g}")

    check("runs with distinct seeds", str(len(seeds)), len(seeds) >= MIN_RUNS and len(seeds) == len(runs),
          f"need >= {MIN_RUNS}")
    if accs:
        mean_acc = float(np.mean(accs))
        sd = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
        check("mean test accuracy (with TTA)", f"{mean_acc:.4f}", mean_acc >= TARGET_ACC,
              f"target >= {TARGET_ACC:.4f}; std over runs {sd:.4f}; min {min(accs):.4f}")
    check("one GPU model for all runs", ", ".join(sorted(gpus)), len(gpus) == 1)

    ref_file = out / "reference.json"
    if accuracy_only:
        check("time vs airbench94.py", "-", None, "skipped (--accuracy-only), so the build cannot PASS")
        ok = False
    elif not ref_file.exists():
        check("time vs airbench94.py", "-", False, f"write {ref_file.name} first (BUILD.md, step 0)")
    elif secs:
        ref = json.loads(ref_file.read_text())
        ref_secs = [float(s) for s in ref.get("seconds", [])]
        same_gpu = ref.get("gpu") in gpus and len(gpus) == 1
        mean_t, ref_t = float(np.mean(secs)), float(np.mean(ref_secs)) if ref_secs else float("nan")
        check("reference timings", f"{len(ref_secs)} runs", len(ref_secs) >= 3, "need >= 3 airbench94.py runs")
        check("reference on the same GPU model", str(ref.get("gpu")), same_gpu, f"your runs: {', '.join(sorted(gpus))}")
        check("mean seconds per run", f"{mean_t:.2f}", mean_t <= TIME_FACTOR * ref_t,
              f"target <= {TIME_FACTOR} x {ref_t:.2f} = {TIME_FACTOR * ref_t:.2f} s")

    width = max(len(r[1]) for r in rows)
    for status, name, value, note in rows:
        print(f"{status}  {name:<{width}}  {value:>12}  {note}")
    print(f"\nbuild target: {'PASS' if ok else 'FAIL'}")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="folder holding cifar-10-batches-py/")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="folder written by starter.py")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--accuracy-only", action="store_true", help="check accuracy only (for CPU/MPS practice runs)")
    args = ap.parse_args(argv)
    return 0 if grade(args.out, args.data, args.tag, args.accuracy_only) else 1


if __name__ == "__main__":
    sys.exit(main())
