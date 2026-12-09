"""Debug drill D2: a bootstrap confidence interval for "model B beats model A".

Setting: both models answered the same n questions and each answer is scored
0 or 1. You want a 95% confidence interval for mean(B) - mean(A), and you use a
bootstrap because it "makes no assumptions".

Symptom: the interval is about twice as wide as the paired standard error
predicts (diff +/- 1.96 * std(b - a, ddof=1) / sqrt(n)). On the demo data, B
wins 35 of the 50 questions where the two models disagree, which is strong
evidence (a two-sided sign test gives p = 0.007), yet the interval straddles
0 and the improvement is reported as "not significant". Nothing crashes.
Find the one silent bug and fix it. Run `python weeks/w22/debug_paired_bootstrap.py` to see it.
"""
import numpy as np


def bootstrap_diff_ci(a, b, n_boot=4000, alpha=0.05, seed=0):
    """Percentile-bootstrap CI for mean(b) - mean(a), where a[i] and b[i] are the
    two models' scores on question i. Returns (diff, lo, hi)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))  # resampled question indices, one row per draw
    # FIX: resample QUESTIONS, keeping each (a[i], b[i]) pair together. Independent
    # indices for a and b destroy the pairing and give the unpaired (wider) interval.
    diffs = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(b.mean() - a.mean()), float(lo), float(hi)


def make_demo(n=500, seed=0):
    """Two strong, highly correlated models: they agree on 450 of 500 questions,
    and B wins 35 of the 50 disagreements (a +4 point improvement)."""
    rng = np.random.default_rng(seed)
    both = rng.random(n - 50) < 0.6
    a = np.concatenate([both, np.r_[np.zeros(35), np.ones(15)]])
    b = np.concatenate([both, np.r_[np.ones(35), np.zeros(15)]])
    perm = rng.permutation(n)
    return a[perm].astype(float), b[perm].astype(float)


if __name__ == "__main__":
    a, b = make_demo()
    diff, lo, hi = bootstrap_diff_ci(a, b)
    se = np.std(b - a, ddof=1) / np.sqrt(len(a))
    print(f"diff = {diff:+.3f}, bootstrap 95% CI = [{lo:+.3f}, {hi:+.3f}]")
    print(f"paired-SE 95% CI   = [{diff - 1.96 * se:+.3f}, {diff + 1.96 * se:+.3f}]")
