"""Week 22 exercises: evals.

Implement each function, then grade yourself:

    pytest weeks/w22 -q                       # all tests (exercises + debug drills)
    pytest weeks/w22 -k cohens_kappa          # one exercise
    python check.py weeks/w22                 # the gate

Rules: NumPy, SciPy and the standard library only. Do NOT call
sklearn.metrics.cohen_kappa_score, scipy.stats.ttest_1samp or
sklearn.linear_model in your solutions: the tests use them as references.
Read the docstring first: it states shapes, dtypes, the source equation and the
constraints. The exercises get harder as the numbers go up.
Lecture notes: weeks/w22/notes.md. Paper guides: papers/llm-as-judge.md,
papers/contamination.md.
"""
from __future__ import annotations

import math  # noqa: F401
import re  # noqa: F401
import string  # noqa: F401
from collections import Counter  # noqa: F401
from typing import Callable, Sequence

import numpy as np
from scipy import special, stats  # noqa: F401


# ---------------------------------------------------------------------------
# Exercise 1: SQuAD exact match and token F1
# ---------------------------------------------------------------------------
def normalize_answer(s: str) -> str:
    """Normalize an answer string the way the official SQuAD evaluation script does.

    Steps, in this order: lower-case; delete every character in string.punctuation;
    replace the whole words "a", "an" and "the" with a space; squeeze all runs of
    whitespace to single spaces and strip the ends.
    Examples: "The  Eiffel Tower!" -> "eiffel tower"; "Theory" -> "theory".
    Notes: notes.md §2.
    """
    raise NotImplementedError("Exercise 1: normalize_answer")


def em_f1(prediction: str, gold_answers: Sequence[str]) -> tuple[float, float]:
    """Exact match and token-level F1 of one prediction against a list of gold answers.

    Args:
        prediction: the model's answer string.
        gold_answers: one or more acceptable answers (raise ValueError if empty).
    Returns:
        (em, f1), floats in [0, 1]. Both use normalize_answer, and EACH is the
        maximum over the gold answers (they may come from different golds).
        Token F1 splits on whitespace and counts overlapping tokens as a MULTISET
        (collections.Counter intersection): "a a b" vs "a b" has overlap 2,
        precision 2/3, recall 1. If either side has no tokens after normalization,
        F1 is 1.0 when both are empty and 0.0 otherwise (the SQuAD 2.0 rule).
    Notes: notes.md §2.
    """
    raise NotImplementedError("Exercise 1: em_f1")


# ---------------------------------------------------------------------------
# Exercise 2: multiple-choice scoring from log-likelihoods (lm-eval-harness)
# ---------------------------------------------------------------------------
def mc_predict(
    lls: np.ndarray, choices: Sequence[str], lls_uncond: np.ndarray | None = None
) -> dict[str, int]:
    """Pick an answer to one multiple-choice question from per-choice log-likelihoods.

    Args:
        lls: (k,) float64, lls[i] = log p(choice_i | question), the summed token
            log-probs of the continuation choices[i]. Raise ValueError if
            lls.shape != (len(choices),).
        choices: the k answer strings as the task lists them (lm-eval-harness's
            doc_to_choice(doc)). The harness scores target_delimiter + choice (usually
            a leading space) but normalizes by len(choice) WITHOUT the delimiter;
            do the same: divide by the lengths of the strings you are given.
        lls_uncond: optional (k,) float64, log p(choice_i | neutral context) for
            the mutual-information rule.
    Returns:
        dict of predicted indices (Python ints), ties going to the lowest index
        (np.argmax):
            "acc":        argmax lls
            "acc_norm":   argmax lls / len(choice) in CHARACTERS (lm-eval-harness's acc_norm)
            "acc_bytes":  argmax lls / len(choice.encode("utf-8"))
            "acc_mutual_info": argmax (lls - lls_uncond); only present if lls_uncond is given
    Notes: notes.md §3. Code reading: lm-eval-harness lm_eval/api/task.py.
    """
    raise NotImplementedError("Exercise 2: mc_predict")


# ---------------------------------------------------------------------------
# Exercise 3: the unbiased pass@k estimator (Chen et al. 2021)
# ---------------------------------------------------------------------------
def pass_at_k(n, c, k: int) -> np.ndarray:
    """Unbiased estimate of pass@k from n samples of which c are correct.

    pass@k = 1 - C(n - c, k) / C(n, k): the probability that at least one of k
    samples drawn WITHOUT replacement from the n generated samples is correct.

    Args:
        n: int or int array, samples generated per problem.
        c: int or int array (broadcastable with n), correct samples per problem.
        k: int, 1 <= k <= n for every problem. Raise ValueError if k < 1, any
            n < k, or any c outside [0, n].
    Returns:
        float64 array of the broadcast shape of (n, c) (0-d for scalar inputs),
        one estimate per problem. Average it yourself for the benchmark score.
    Constraints:
        No Python loop over problems. Must not overflow for n = 2000: never build
        C(n, k) as a float. Exact answer is 1.0 whenever n - c < k.
        1 - (1 - c/n)**k is a different (biased) quantity: don't use it.
    Notes: notes.md §2.
    """
    raise NotImplementedError("Exercise 3: pass_at_k")


# ---------------------------------------------------------------------------
# Exercise 4: standard errors, independent and clustered (Miller 2024, eqs. 1 and 4)
# ---------------------------------------------------------------------------
def clustered_se(scores: np.ndarray, clusters: np.ndarray | None = None) -> tuple[float, float]:
    """Mean eval score and its standard error.

    Args:
        scores: (n,) float64 per-question scores (0/1 or fractional), n >= 2
            (raise ValueError otherwise).
        clusters: optional (n,) array of cluster ids (any hashable dtype), e.g. the
            passage each reading-comprehension question is about.
    Returns:
        (mean, se) as floats.
        Without clusters: se = sqrt( sum_i (s_i - mean)^2 / (n - 1) / n )      (eq. 1)
        With clusters:    se^2 = eq.1^2 + (1/n^2) sum_c sum_i sum_{j != i} (s_ic - mean)(s_jc - mean)   (eq. 4)
    Constraints:
        No Python loop over clusters: the triple sum equals
        sum_c (sum_i d_ic)^2 - sum_i d_i^2 with d = s - mean.
    Notes: notes.md §4.
    """
    raise NotImplementedError("Exercise 4: clustered_se")


# ---------------------------------------------------------------------------
# Exercise 5: comparing two models on the same questions (Miller 2024, eqs. 5-10)
# ---------------------------------------------------------------------------
def paired_diff(
    a: np.ndarray, b: np.ndarray, clusters: np.ndarray | None = None,
    alpha: float = 0.05, power: float = 0.8,
) -> dict[str, float]:
    """Is model B better than model A on the same n questions?

    Args:
        a, b: (n,) float64 per-question scores of models A and B on the SAME
            questions in the same order, n >= 2 (raise ValueError otherwise).
        clusters: optional (n,) cluster ids, as in Exercise 4.
        alpha: two-sided significance level.  power: 1 - beta.
    Returns:
        dict of floats:
            "diff":        mean(b - a)
            "se_unpaired": sqrt(SE_A^2 + SE_B^2), each SE from eq. 1
            "se_paired":   eq. 7, sqrt(Var(b - a) / n) with ddof = 1; or, with
                           clusters, eq. 8: sqrt(sum_c (sum_i (d_ic - mean d))^2) / n
            "ci_low", "ci_high": diff -/+ z_{alpha/2} * se_paired          (eq. 5)
            "z":           diff / se_paired                                 (eq. 6)
            "corr":        Pearson correlation of a and b (nan if either is constant)
            "mde":         (z_{alpha/2} + z_beta) * se_paired, the minimum
                           detectable effect at this n (eq. 10 with
                           Var(b - a) estimating omega^2 + sigma_A^2 + sigma_B^2)
        where z_p is the standard-normal quantile: z_{alpha/2} = Phi^{-1}(1 - alpha/2),
        z_beta = Phi^{-1}(power).
    Notes: notes.md §4.
    """
    raise NotImplementedError("Exercise 5: paired_diff")


# ---------------------------------------------------------------------------
# Exercise 6: Cohen's kappa, unweighted and weighted
# ---------------------------------------------------------------------------
def cohens_kappa(
    a: Sequence, b: Sequence, labels: Sequence | None = None, weights: str | None = None
) -> float:
    """Cohen's kappa between two raters' labels of the same items.

    kappa = (p_o - p_e) / (1 - p_e), where p_o is observed agreement and p_e the
    agreement expected if the raters labeled independently with their own marginals.
    Weighted form: kappa_w = 1 - sum_ij w_ij O_ij / sum_ij w_ij E_ij, with O the
    confusion counts, E = outer(row sums, column sums) / N, and w_ij = |i - j|
    ("linear") or (i - j)^2 ("quadratic"); unweighted uses w_ij = 1 for i != j.

    Args:
        a, b: equal-length, non-empty sequences of hashable labels (raise ValueError otherwise).
        labels: the label order (it matters for weighted kappa). Default: sorted
            union of a and b. Items whose label is not in `labels` are dropped.
        weights: None, "linear" or "quadratic" (anything else: ValueError).
    Returns:
        float kappa; float("nan") when it is undefined (sum_ij w_ij E_ij == 0,
        for example when both raters always give the same single label).
    Must match sklearn.metrics.cohen_kappa_score (which you may not call).
    Notes: notes.md §5.
    """
    raise NotImplementedError("Exercise 6: cohens_kappa")


# ---------------------------------------------------------------------------
# Exercise 7: position swapping, the conservative rule (Zheng et al. 2023, section 3.4)
# ---------------------------------------------------------------------------
def swap_aggregate(v_ab: Sequence[str], v_ba: Sequence[str]) -> dict:
    """Combine two pairwise-judge verdicts per item, one in each presentation order.

    For item i the judge saw (model_a first, model_b second) and returned v_ab[i],
    then saw (model_b first, model_a second) and returned v_ba[i]. A verdict is
    "A" (the FIRST-shown answer is better), "B" (the second is better) or "C"
    (tie); anything else is a parse error.

    Args:
        v_ab, v_ba: equal-length, non-empty sequences of verdict strings.
    Returns:
        dict with
            "winner": object array of "model_a", "model_b", "tie" or "error".
                Conservative rule (paper section 3.4): a model wins only if it is
                preferred in BOTH orders; every other valid pair is a "tie".
                "error" if either verdict is invalid.
            "consistency":   fraction of items whose two verdicts name the same
                             outcome after un-swapping: (A,B), (B,A) or (C,C)
            "biased_first":  fraction of valid, inconsistent items where the judge
                             picked the first position more often than the second
                             (count "A"s minus "B"s over the two calls is > 0)
            "biased_second": the same with < 0
            "error":         fraction of items with an invalid verdict
        The four fractions sum to 1 (as the columns of the paper's Table 2 do).
    Paper: papers/llm-as-judge.md. Notes: notes.md §6.
    """
    raise NotImplementedError("Exercise 7: swap_aggregate")


# ---------------------------------------------------------------------------
# Exercise 8: correcting a judge's pass rate for its errors (Rogan-Gladen)
# ---------------------------------------------------------------------------
def corrected_pass_rate(
    test_labels: np.ndarray, test_preds: np.ndarray, unlabeled_preds: np.ndarray,
    n_boot: int = 2000, alpha: float = 0.05, seed: int = 0,
) -> tuple[float, float, float]:
    """Estimate the true pass rate of a system from an imperfect judge.

    The judge has true-positive rate TPR = P(judge says pass | truly pass) and
    true-negative rate TNR = P(judge says fail | truly fail), both measured on a
    human-labeled test set. On unlabeled traces it reports a raw pass rate
    p_obs = TPR * theta + (1 - TNR) * (1 - theta). Solving for theta:

        theta_hat = (p_obs + TNR - 1) / (TPR + TNR - 1), clipped to [0, 1].

    Args:
        test_labels: (n,) 0/1 human labels (1 = pass); must contain both values,
            else ValueError.
        test_preds: (n,) 0/1 judge verdicts on the same items.
        unlabeled_preds: (m,) 0/1 judge verdicts on new, unlabeled traces.
        n_boot, alpha, seed: percentile bootstrap with np.random.default_rng(seed).
    Returns:
        (theta_hat, lo, hi): point estimate and the (alpha/2, 1 - alpha/2)
        percentile interval.
    Raises:
        ValueError if TPR + TNR <= 1 on the test set (the judge is no better than chance).
    Constraints:
        Each bootstrap draw resamples BOTH the labeled pairs (with replacement,
        n of them, keeping each label with its prediction) AND the m unlabeled
        verdicts: both are finite samples. Drop draws with no positives, no
        negatives or TPR + TNR <= 1, and clip each draw to [0, 1].
        Vectorize over draws (no Python loop over n_boot).
    Notes: notes.md §5. Code: the judgy library resamples only the labeled set.
    """
    raise NotImplementedError("Exercise 8: corrected_pass_rate")


# ---------------------------------------------------------------------------
# Exercise 9: Bradley-Terry ratings on the Elo scale (Chatbot Arena)
# ---------------------------------------------------------------------------
def bradley_terry(
    model_a: np.ndarray, model_b: np.ndarray, outcome: np.ndarray, n_models: int,
    scale: float = 400.0, base: float = 10.0, init: float = 1000.0,
    tol: float = 1e-10, max_iter: int = 100,
) -> np.ndarray:
    """Fit Bradley-Terry ratings to pairwise battles by maximum likelihood.

    Model: P(i beats j) = 1 / (1 + base ** ((r_j - r_i) / scale)).
    Log-likelihood: sum_t [ y_t log P(a_t beats b_t) + (1 - y_t) log P(b_t beats a_t) ],
    with y_t = 1 (model_a won), 0 (model_b won) or 0.5 (tie: half a win each).

    Args:
        model_a, model_b: (N,) int arrays of model indices in [0, n_models).
        outcome: (N,) float64 in {0, 0.5, 1}.
        n_models: number of models. Assume the comparison graph is connected and
            every model has at least one win and one loss, so the MLE exists.
        scale, base, init: the Elo convention (400, 10, mean rating 1000).
        tol, max_iter: stop when the largest parameter update is below tol.
    Returns:
        (n_models,) float64 ratings with mean exactly `init`. Ratings are only
        defined up to a common shift; the mean pins it down.
    Method: Newton's method (iteratively reweighted least squares) on
        theta = r * ln(base) / scale. The Hessian X^T W X is singular along the
        all-ones direction: take the minimum-norm step (np.linalg.lstsq) and
        re-center theta. At the optimum every model's expected wins equal its
        observed wins (ties count 0.5).
    Notes: notes.md §6.
    """
    raise NotImplementedError("Exercise 9: bradley_terry")


# ---------------------------------------------------------------------------
# Exercise 10: the sharded likelihood comparison test (Oren et al. 2023, Algorithm 1)
# ---------------------------------------------------------------------------
def sharded_contamination_test(
    examples: Sequence, logprob_fn: Callable[[list], float],
    n_shards: int, n_perms: int, seed: int = 0,
) -> tuple[float, np.ndarray]:
    """Test whether a model has memorized the canonical order of a benchmark.

    Algorithm 1 of the paper:
      1. Split the n examples, in their canonical order, into n_shards CONTIGUOUS
         shards; every shard gets floor(n / n_shards) examples and the first
         n mod n_shards shards get one extra.
      2. For shard i: l_canon = logprob_fn(shard as a list, canonical order).
      3. Draw n_perms permutations of THAT shard only (rng.permutation(len(shard)),
         rng = np.random.default_rng(seed), shards processed in order) and set
         l_shuf = the mean of logprob_fn over the permuted lists.
      4. s_i = l_canon - l_shuf.
      5. p = one-sided one-sample t-test of H1: E[s_i] > 0, with n_shards - 1
         degrees of freedom: t = mean(s) / (std(s, ddof=1) / sqrt(n_shards)),
         p = P(T > t) (scipy.stats.t.sf).

    Args:
        examples: the benchmark examples in canonical (published) order.
        logprob_fn: maps a list of examples to log p(concatenation) under the model.
        n_shards: r >= 2. n_perms: m >= 1. Raise ValueError if n_shards < 2,
            n_perms < 1, or there are fewer than 2 examples per shard.
    Returns:
        (p_value, s) with s the (n_shards,) float64 array of shard statistics.
    Paper: papers/contamination.md. Notes: notes.md §7.
    """
    raise NotImplementedError("Exercise 10: sharded_contamination_test")
