"""Debug drill D1: a parallel LLM-judge runner.

Setting: judge calls are slow network requests, so the harness sends every item
to the judge from a thread pool, then compares the judge's pass/fail verdicts
with your own labels using Cohen's kappa.

Symptom: kappa comes out around 0.1-0.3 and changes from run to run, yet
whenever you open a trace and read it, the judge agrees with your label. `run_judge` returns
one verdict per item, nothing crashes and there are no warnings. Find the one
silent bug and fix it. Run `python weeks/w22/debug_judge_harness.py` to see it.
"""
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def run_judge(items, judge_fn, workers=8):
    """Call judge_fn(item) for every item in parallel.

    Returns the verdicts as a list aligned with `items`: verdicts[i] is the
    judge's verdict on items[i].
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(judge_fn, item) for item in items]
        verdicts = [f.result() for f in futures]   # FIX: keep submission order; as_completed yields in finishing order
    return verdicts


def binary_kappa(a, b):
    """Cohen's kappa for two 0/1 label lists of equal length."""
    a, b = np.asarray(a), np.asarray(b)
    p_o = np.mean(a == b)
    p_e = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((p_o - p_e) / (1 - p_e))


def agreement_report(items, labels, judge_fn, workers=8):
    """Judge every item and compare with the human labels (same order as items)."""
    verdicts = run_judge(items, judge_fn, workers)
    return {"kappa": binary_kappa(labels, verdicts), "agreement": float(np.mean(np.equal(labels, verdicts)))}


def make_demo(n=60, accuracy=0.9, seed=0):
    """Items with hidden true labels, and a judge that is right 90% of the time
    after a random network latency of 0-20 ms."""
    rng = random.Random(seed)
    labels = [rng.random() < 0.5 for _ in range(n)]
    flips = [rng.random() > accuracy for _ in range(n)]
    items = [{"id": i, "truth": int(labels[i]), "flip": flips[i], "latency": rng.random() * 0.02} for i in range(n)]

    def judge_fn(item):
        time.sleep(item["latency"])
        return item["truth"] ^ int(item["flip"])

    return items, [int(x) for x in labels], judge_fn


if __name__ == "__main__":
    items, labels, judge = make_demo()
    print(agreement_report(items, labels, judge), "  (expected kappa about 0.76)")
