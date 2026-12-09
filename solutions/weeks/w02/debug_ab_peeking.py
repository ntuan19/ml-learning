"""Debug drill D1: an A/B test that is monitored every day.

Setting: a team checks its conversion-rate A/B test once a day for five days, with the
same number of new users per arm each day, and stops as soon as the result is
significant. They know that comparing each day's p-value with 0.05 inflates false
positives ("peeking"), so the code uses a Pocock group-sequential boundary: one constant
threshold c on |z| at every look, set by simulation so that under H0 the chance of EVER
crossing it, at any of the looks, is alpha = 5%.

Symptom: in A/A tests (both arms identical) the procedure declares a winner about 14% of
the time instead of 5%, hardly better than peeking against 1.96. With a single look
(n_looks=1) the false-positive rate is a correct 5%, and `two_proportion_z` agrees with a
textbook two-proportion z-test. Nothing crashes. Find the one silent bug and fix it.
Run `python weeks/w02/debug_ab_peeking.py` to see it.
"""
import numpy as np
from scipy.special import ndtri


def two_proportion_z(conv_a, n_a, conv_b, n_b):
    """Pooled two-proportion z statistic for H0: p_a = p_b. Arguments broadcast."""
    p_pool = (conv_a + conv_b) / (n_a + n_b)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    return (conv_b / n_b - conv_a / n_a) / se


def pocock_boundary(n_looks: int, alpha: float = 0.05, n_sim: int = 200_000, seed: int = 0) -> float:
    """Constant boundary c with P(max_k |Z_k| > c) = alpha under H0, by simulation.

    Under H0, the z statistic at look k (computed on all the data so far) is the
    standardized running sum of k independent N(0, 1) increments, one per look.
    """
    rng = np.random.default_rng(seed)
    increments = rng.standard_normal((n_sim, n_looks))
    running_sum = np.cumsum(increments, axis=1)
    # Standardize by sqrt(k): Var(S_k) = k. Dividing by k gives the running MEAN, whose
    # variance 1/k shrinks, so the max is set by look 1 alone and c collapses to about 1.96.
    Z = running_sum / np.sqrt(np.arange(1, n_looks + 1))
    return float(np.quantile(np.abs(Z).max(axis=1), 1 - alpha))


def sequential_ab(p_a, p_b, users_per_look, n_looks, boundary, n_experiments, seed=0):
    """Simulate many A/B tests, each checked at n_looks equally spaced looks.

    Returns a (n_experiments,) bool array: True where |z| crossed `boundary` at some look,
    which is when the team would stop and declare a winner.
    """
    rng = np.random.default_rng(seed)
    conv_a = rng.binomial(users_per_look, p_a, size=(n_experiments, n_looks)).cumsum(axis=1)
    conv_b = rng.binomial(users_per_look, p_b, size=(n_experiments, n_looks)).cumsum(axis=1)
    n = users_per_look * np.arange(1, n_looks + 1)          # users per arm so far
    z = two_proportion_z(conv_a, n, conv_b, n)
    return (np.abs(z) > boundary).any(axis=1)


if __name__ == "__main__":
    looks = 5
    c = pocock_boundary(looks)
    fpr = sequential_ab(0.10, 0.10, 2000, looks, c, 20_000).mean()
    naive = sequential_ab(0.10, 0.10, 2000, looks, ndtri(0.975), 20_000).mean()
    power = sequential_ab(0.10, 0.11, 2000, looks, c, 20_000, seed=1).mean()
    print(f"boundary for {looks} looks:                c = {c:.3f}")
    print(f"A/A false-positive rate with c:      {fpr:.3f}   (designed to be 0.050)")
    print(f"A/A false-positive rate with 1.96:   {naive:.3f}   (plain peeking)")
    print(f"power for 10% -> 11% with c:         {power:.3f}")
