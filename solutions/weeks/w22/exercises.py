"""Week 22 exercises: evals (reference solutions).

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

import math
import re
import string
from collections import Counter
from typing import Callable, Sequence

import numpy as np
from scipy import special, stats

_PUNCT = frozenset(string.punctuation)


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
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)         # punctuation first, so "the," loses its comma
    s = re.sub(r"\b(a|an|the)\b", " ", s)                    # whole words only: "theory" survives
    return " ".join(s.split())


def _f1(pred_toks: list[str], gold_toks: list[str]) -> float:
    if not pred_toks or not gold_toks:                       # SQuAD v2 rule for empty answers
        return float(pred_toks == gold_toks)
    common = Counter(pred_toks) & Counter(gold_toks)         # multiset intersection, not a set
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred_toks), overlap / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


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
    if len(gold_answers) == 0:
        raise ValueError("need at least one gold answer")
    pred = normalize_answer(prediction)
    golds = [normalize_answer(g) for g in gold_answers]
    em = max(float(pred == g) for g in golds)
    f1 = max(_f1(pred.split(), g.split()) for g in golds)    # each metric takes its own max
    return em, f1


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
    lls = np.asarray(lls, dtype=np.float64)
    if lls.shape != (len(choices),):
        raise ValueError("lls must have one entry per choice")
    n_chars = np.array([len(c) for c in choices], dtype=np.float64)
    n_bytes = np.array([len(c.encode("utf-8")) for c in choices], dtype=np.float64)
    out = {
        "acc": int(np.argmax(lls)),                          # raw sum of log-probs: favors short answers
        "acc_norm": int(np.argmax(lls / n_chars)),           # per character, as lm-eval-harness does
        "acc_bytes": int(np.argmax(lls / n_bytes)),          # per UTF-8 byte: tokenizer-agnostic
    }
    if lls_uncond is not None:
        pmi = lls - np.asarray(lls_uncond, dtype=np.float64)  # log p(y|x) - log p(y)
        out["acc_mutual_info"] = int(np.argmax(pmi))
    return out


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
    n = np.asarray(n, dtype=np.int64)
    c = np.asarray(c, dtype=np.int64)
    n, c = np.broadcast_arrays(n, c)
    if k < 1 or np.any(n < k) or np.any(c < 0) or np.any(c > n):
        raise ValueError("need 1 <= k <= n and 0 <= c <= n")
    out = np.ones(n.shape, dtype=np.float64)                 # n - c < k: every k-subset holds a correct sample
    m = (n - c) >= k
    nm, cm = n[m].astype(np.float64), c[m].astype(np.float64)
    # log[C(n-c, k) / C(n, k)] = log (n-c)! + log (n-k)! - log n! - log (n-c-k)!, all via gammaln: no overflow
    log_ratio = (special.gammaln(nm - cm + 1) + special.gammaln(nm - k + 1)
                 - special.gammaln(nm + 1) - special.gammaln(nm - cm - k + 1))
    out[m] = -np.expm1(log_ratio)                            # 1 - exp(x), accurate when the ratio is near 1
    return out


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
    s = np.asarray(scores, dtype=np.float64)
    n = s.size
    if n < 2:
        raise ValueError("need at least 2 scores")
    mean = float(s.mean())
    d = s - mean
    var_clt = float(d @ d) / (n * (n - 1))                   # eq. 1 squared: Var(s) / n with Bessel's n - 1
    if clusters is None:
        return mean, math.sqrt(var_clt)
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    S = np.bincount(inv.ravel(), weights=d)                  # S_c = sum of residuals in cluster c
    cross = float(S @ S) - float(d @ d)                      # sum_c sum_i sum_{j != i} d_i d_j
    return mean, math.sqrt(var_clt + cross / n**2)           # eq. 4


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
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError("a and b must be 1-D, same length, n >= 2")
    n = a.size
    d = b - a
    diff = float(d.mean())
    se_a = a.std(ddof=1) / math.sqrt(n)
    se_b = b.std(ddof=1) / math.sqrt(n)
    se_unpaired = math.sqrt(se_a**2 + se_b**2)               # ignores that the questions are shared
    if clusters is None:
        se_paired = float(d.std(ddof=1)) / math.sqrt(n)      # eq. 7
    else:
        _, inv = np.unique(np.asarray(clusters), return_inverse=True)
        S = np.bincount(inv.ravel(), weights=d - diff)
        se_paired = math.sqrt(float(S @ S)) / n               # eq. 8 (note: n, not n - 1)
    sa, sb = a.std(), b.std()
    corr = float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)) if sa > 0 and sb > 0 else float("nan")
    z = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    return {
        "diff": diff,
        "se_unpaired": se_unpaired,
        "se_paired": se_paired,
        "ci_low": diff - z * se_paired,                       # eq. 5 with the paired SE
        "ci_high": diff + z * se_paired,
        "z": diff / se_paired if se_paired > 0 else float("inf") * np.sign(diff),   # eq. 6
        "corr": corr,
        "mde": (z + z_beta) * se_paired,                      # eq. 10 with Var(s_A-B) estimating omega^2 + sigmas
    }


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
    a, b = list(a), list(b)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("a and b must be non-empty and the same length")
    if labels is None:
        labels = sorted(set(a) | set(b))
    index = {lab: i for i, lab in enumerate(labels)}
    keep = [(index[x], index[y]) for x, y in zip(a, b) if x in index and y in index]
    if not keep:
        return float("nan")
    i, j = np.array(keep).T
    K = len(labels)
    O = np.zeros((K, K))
    np.add.at(O, (i, j), 1.0)                                 # observed confusion counts
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()                # expected counts if the raters were independent
    if weights is None:
        W = 1.0 - np.eye(K)                                    # disagreement = any off-diagonal cell
    elif weights in ("linear", "quadratic"):
        g = np.arange(K, dtype=np.float64)
        W = np.abs(g[:, None] - g[None, :])
        if weights == "quadratic":
            W = W**2
    else:
        raise ValueError("weights must be None, 'linear' or 'quadratic'")
    denom = float((W * E).sum())
    if denom == 0.0:
        return float("nan")                                    # chance agreement is perfect: kappa is undefined
    return 1.0 - float((W * O).sum()) / denom                  # = (p_o - p_e) / (1 - p_e) when unweighted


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
    v1 = np.asarray(v_ab, dtype=object)
    v2 = np.asarray(v_ba, dtype=object)
    if v1.shape != v2.shape or v1.ndim != 1 or v1.size == 0:
        raise ValueError("v_ab and v_ba must be 1-D, non-empty and the same length")
    valid = {"A", "B", "C"}
    err = np.array([x not in valid or y not in valid for x, y in zip(v1, v2)])
    a_wins = (v1 == "A") & (v2 == "B")                         # model_a preferred in BOTH orders
    b_wins = (v1 == "B") & (v2 == "A")
    both_tie = (v1 == "C") & (v2 == "C")
    consistent = (a_wins | b_wins | both_tie) & ~err
    lean = (v1 == "A").astype(int) + (v2 == "A") - (v1 == "B") - (v2 == "B")   # first-position picks minus second
    inconsistent = ~consistent & ~err
    winner = np.where(a_wins, "model_a", np.where(b_wins, "model_b", "tie")).astype(object)
    winner[err] = "error"
    n = v1.size
    return {
        "winner": winner,
        "consistency": float(consistent.sum() / n),
        "biased_first": float((inconsistent & (lean > 0)).sum() / n),
        "biased_second": float((inconsistent & (lean < 0)).sum() / n),
        "error": float(err.sum() / n),
    }


# ---------------------------------------------------------------------------
# Exercise 8: correcting a judge's pass rate for its errors (Rogan-Gladen)
# ---------------------------------------------------------------------------
def _rates(labels: np.ndarray, preds: np.ndarray) -> tuple[float, float]:
    pos, neg = labels == 1, labels == 0
    return float(preds[pos].mean()), float((preds[neg] == 0).mean())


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
    y = np.asarray(test_labels).astype(np.int64)
    p = np.asarray(test_preds).astype(np.int64)
    u = np.asarray(unlabeled_preds).astype(np.int64)
    if y.shape != p.shape or y.size == 0 or u.size == 0:
        raise ValueError("bad shapes")
    if not (y.min() == 0 and y.max() == 1):
        raise ValueError("test_labels must contain both passes (1) and fails (0)")
    tpr, tnr = _rates(y, p)
    if tpr + tnr <= 1:
        raise ValueError(f"judge no better than chance: TPR + TNR = {tpr + tnr:.3f} <= 1")
    theta = float(np.clip((u.mean() + tnr - 1) / (tpr + tnr - 1), 0.0, 1.0))   # Rogan-Gladen

    rng = np.random.default_rng(seed)
    n, m = y.size, u.size
    il = rng.integers(0, n, size=(n_boot, n))                 # resample the labeled set ...
    iu = rng.integers(0, m, size=(n_boot, m))                 # ... AND the unlabeled set: both are samples
    yb, pb = y[il], p[il]
    n_pos = yb.sum(1)
    n_neg = n - n_pos
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr_b = (yb * pb).sum(1) / n_pos
        tnr_b = ((1 - yb) * (1 - pb)).sum(1) / n_neg
        den = tpr_b + tnr_b - 1
        th = (u[iu].mean(1) + tnr_b - 1) / den
    ok = (n_pos > 0) & (n_neg > 0) & (den > 0)                # skip degenerate draws, as judgy does
    if not ok.any():
        raise RuntimeError("no valid bootstrap draws")
    th = np.clip(th[ok], 0.0, 1.0)
    lo, hi = np.quantile(th, [alpha / 2, 1 - alpha / 2])
    return theta, float(lo), float(hi)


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
    ia = np.asarray(model_a, dtype=np.int64)
    ib = np.asarray(model_b, dtype=np.int64)
    y = np.asarray(outcome, dtype=np.float64)
    if not (ia.shape == ib.shape == y.shape) or ia.ndim != 1:
        raise ValueError("model_a, model_b and outcome must be 1-D and the same length")
    N = ia.size
    X = np.zeros((N, n_models))
    X[np.arange(N), ia] += 1.0
    X[np.arange(N), ib] -= 1.0                                # logit P(a beats b) = theta_a - theta_b
    theta = np.zeros(n_models)
    for _ in range(max_iter):
        prob = special.expit(X @ theta)
        g = X.T @ (y - prob)                                   # score: observed minus expected wins per model
        H = (X * (prob * (1 - prob))[:, None]).T @ X           # Fisher information (singular along ones)
        step = np.linalg.lstsq(H, g, rcond=None)[0]            # min-norm Newton step: no drift along the gauge
        theta += step
        theta -= theta.mean()
        if np.abs(step).max() < tol:
            break
    return init + scale / math.log(base) * theta               # natural log-odds -> Elo points, mean = init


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
    n = len(examples)
    if n_shards < 2 or n < 2 * n_shards or n_perms < 1:
        raise ValueError("need n_shards >= 2, at least 2 examples per shard and n_perms >= 1")
    rng = np.random.default_rng(seed)
    base, extra = divmod(n, n_shards)
    sizes = [base + 1] * extra + [base] * (n_shards - extra)   # Algorithm 1, line 1: first n mod r shards get +1
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    s = np.empty(n_shards)
    for r in range(n_shards):
        shard = list(examples[bounds[r]:bounds[r + 1]])        # contiguous, in canonical order
        canonical = logprob_fn(shard)
        shuffled = [logprob_fn([shard[i] for i in rng.permutation(len(shard))]) for _ in range(n_perms)]
        s[r] = canonical - float(np.mean(shuffled))           # Algorithm 1, line 5: s_i = l_canon - l_shuf
    mean = s.mean()
    sd = s.std(ddof=1)
    t = mean / (sd / math.sqrt(n_shards))
    p = float(stats.t.sf(t, df=n_shards - 1))                  # Algorithm 1, line 8: one-sided t-test, H1: E[s_i] > 0
    return p, s
