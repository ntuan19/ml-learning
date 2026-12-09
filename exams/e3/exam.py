"""Exam 3, Part B: coding (Weeks 13-17, post-training). 85 minutes, closed notes. Instructions: exams/e3/exam.md.

Implement the five functions below from scratch, in this file. Each docstring is the full
specification: shapes, dtypes, the equations, edge cases and constraints. Grade yourself with

    python exams/e3/test_exam.py           # weighted score out of 100; pass mark 80
    python -m pytest exams/e3 -q -k b2     # the tests of one problem

Rules: NumPy, SciPy (scipy.special) and PyTorch only, as imported below. You may use Python's
help() on library functions. No notes, no web, no AI assistants, and don't open test_exam.py
(it contains reference implementations).

    B1 agentic_gae            16 points   Weeks 14, 15, 17
    B2 soft_optimal_policy    18 points   Weeks 14, 15
    B3 best_of_n_policy       20 points   Weeks 15, 16, 17
    B4 lora_dpo_grads         22 points   Weeks 13, 15, 17
    B5 passk_advantages       24 points   Weeks 14, 16, 17
"""
from __future__ import annotations

import math  # noqa: F401

import numpy as np  # noqa: F401
import torch  # noqa: F401
from scipy.special import expit, log_softmax, logsumexp  # noqa: F401


# ---------------------------------------------------------------------------
# Problem B1 (16 points): GAE over the policy's own tokens in tool-using rollouts
# ---------------------------------------------------------------------------
def agentic_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    action_mask: torch.Tensor,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE over the policy's own tokens in multi-turn, tool-using rollouts (Weeks 14, 15, 17).

    Each row is one episode laid out as tokens: the prompt, assistant tokens, a tool call, the
    tool's output, more assistant tokens, ..., the final <|assistant_end|>, then right padding.
    Only the tokens the policy sampled are actions (action_mask True). The tool call is an
    action, but the tool's output is written by the environment, so it belongs to the
    transition between two actions, like the prompt and the padding. The MDP's clock ticks
    once per action.

    Let t_1 < t_2 < ... < t_n be the action positions of a row. With V_t = values[b, t] and
    r_t = rewards[b, t] (read at action positions only):
        delta_{t_j} = r_{t_j} + gamma * V_{t_{j+1}} - V_{t_j}      for j < n
        delta_{t_n} = r_{t_n} - V_{t_n}                            (the last action ends the episode)
        A_{t_j}     = delta_{t_j} + gamma * lam * A_{t_{j+1}}      (A_{t_n} = delta_{t_n})
        R_{t_j}     = A_{t_j} + V_{t_j}                            (the value targets)
    So the recursion skips non-action positions: it neither bootstraps from them nor stops at
    them, and gamma is applied once per action, not once per position.

    Args:
        rewards: (B, T) float rewards. Entries at non-action positions are ignored.
        values: (B, T) value predictions, same dtype.
        action_mask: (B, T) bool or 0/1, True at action positions. Any pattern is allowed: a row
            may have several separate action spans, or no action at all.
        gamma, lam: floats in [0, 1].
    Returns:
        (advantages, returns), each (B, T) with the dtype of `values`, and exactly 0.0 at every
        non-action position.
    Constraints:
        Entries of `rewards` and `values` at non-action positions can be anything, including nan
        and inf (an untrained value head on padding, a nan reward on tool tokens), and must not
        change any output: select with torch.where before you compute, don't multiply by the
        mask. No Python loop over the batch; one loop over T is fine.
    """
    raise NotImplementedError("Problem B1: agentic_gae")


# ---------------------------------------------------------------------------
# Problem B2 (18 points): the KL-optimal policy, token by token
# ---------------------------------------------------------------------------
def soft_optimal_policy(
    ref_logp: list[torch.Tensor],
    reward: torch.Tensor,
    beta: float,
) -> tuple[list[torch.Tensor], list[torch.Tensor], float, float]:
    """The KL-regularized optimal policy, token by token, by soft Bellman backups (Weeks 14, 15).

    Responses are all sequences y = (y_1, ..., y_L) of L tokens from a vocabulary of size V. The
    reference policy is given by its next-token conditionals, and r(y) is a terminal reward.
    Week 15 showed that the maximizer of  E_pi[r(y)] - beta * KL(pi || pi_ref)  over sequence
    distributions is  pi*(y) = pi_ref(y) exp(r(y) / beta) / Z.  Here you compute pi*'s own
    next-token conditionals without normalizing over all V**L sequences at once.

    Define the soft value of a prefix y_<=t = (y_1..y_t), for t = 0..L:
        V_t(y_<=t) = beta * log E_{y ~ pi_ref}[ exp(r(y) / beta) | y_<=t ],   so V_L = r and V_0 = beta log Z.
    Then  pi*(y_{t+1} | y_<=t) = pi_ref(y_{t+1} | y_<=t) * exp((V_{t+1}(y_<=t+1) - V_t(y_<=t)) / beta).
    Derive the backward recursion that gives V_t from V_{t+1}.

    Tensor layout: a prefix is indexed by its tokens, one axis per position.
        ref_logp[t] has shape (V,) * (t + 1), and ref_logp[t][y_1, ..., y_{t+1}] =
            log pi_ref(y_{t+1} | y_1..y_t). Each slice along the last axis is a normalized
            log-distribution, and entries may be -inf (tokens the reference never emits).
        reward has shape (V,) * L and is finite.
    Args:
        ref_logp: list of L >= 1 float64 tensors as above.
        reward: float64 tensor of shape (V,) * L.
        beta: float > 0.
    Returns:
        (logp_star, values, expected_reward, kl):
        logp_star: list of L tensors shaped like ref_logp, log pi*(y_{t+1} | y_<=t). They are -inf
            exactly where ref_logp is -inf, and never nan.
        values: list of L + 1 tensors; values[t] has shape (V,) * t (values[0] is 0-d and equals
            beta log Z; values[L] equals reward).
        expected_reward = E_{pi*}[r] and kl = KL(pi* || pi_ref), as Python floats.
    Constraints:
        Stable for |r / beta| up to 1e6 (beta = 1e-4 with rewards of order 100). No Python loops
        over tokens or prefixes; one loop over t is fine.
    """
    raise NotImplementedError("Problem B2: soft_optimal_policy")


# ---------------------------------------------------------------------------
# Problem B3 (20 points): the exact best-of-n policy
# ---------------------------------------------------------------------------
def best_of_n_policy(
    ref_probs: np.ndarray,
    rewards: np.ndarray,
    n: int,
) -> tuple[np.ndarray, float, float]:
    """The exact best-of-n (rejection-sampling) policy over a finite set of responses (Weeks 15, 16, 17).

    Best-of-n draws n responses i.i.d. from the reference policy, scores each with a reward
    model and returns the one with the highest reward (rejection sampling in Llama 3, the BoN
    baseline in Gao et al.). If several of the n draws tie for the highest reward, it returns
    one of those tied draws uniformly at random. For one prompt with K possible responses,
    compute the distribution of the returned response, its expected reward and its KL from the
    reference. Hint: group the responses by reward level.

    Args:
        ref_probs: (K,) float64 reference probabilities, >= 0 and summing to 1 (within 1e-9).
            Some may be exactly 0.
        rewards: (K,) float64 rewards. Ties (exactly equal values) are allowed.
        n: the number of draws, an int >= 1 (up to 10**12).
    Returns:
        (pi_bon, expected_reward, kl): pi_bon is a (K,) float64 array summing to 1, and 0 wherever
        ref_probs is 0. expected_reward = sum(pi_bon * rewards), and kl = KL(pi_bon || ref), both
        Python floats (terms with pi_bon = 0 count as 0).
    Raises:
        ValueError if n < 1, if any ref_probs < 0, or if ref_probs doesn't sum to 1 within 1e-9.
    Constraints:
        pi_bon accurate to a relative 1e-9 for every n, even when the top reward level has a tiny
        probability and n is huge (a top response with probability 1e-13 and n = 10**9): 1 - (1 - q)**n loses
        most of its digits in float64, so work with log1p and expm1. No loops over the n draws.
    """
    raise NotImplementedError("Problem B3: best_of_n_policy")


# ---------------------------------------------------------------------------
# Problem B4 (22 points): DPO through a LoRA adapter, gradients by hand
# ---------------------------------------------------------------------------
def lora_dpo_grads(
    H: np.ndarray,
    E: np.ndarray,
    W0: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    chosen: np.ndarray,
    rejected: np.ndarray,
    beta: float = 0.1,
    alpha: float = 16.0,
    nll_coef: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """DPO through a LoRA adapter, with the gradient derived by hand (Weeks 13, 15, 17).

    A toy policy picks one of K candidate responses for each prompt. Prompt n has features
    h_n = H[n] (k,), candidate y has an embedding E[y] (d,), and a frozen linear layer W0 (d, k)
    carries a LoRA adapter B (d, r), A (r, k) with scale s = alpha / r:
        logits_n = E @ (W0 + s * B @ A) @ h_n          shape (K,)
        log pi(y | x_n) = log_softmax(logits_n)[y]
    The reference policy is the same model with the adapter switched off (logits E @ W0 @ h_n),
    as when you disable the LoRA adapter for the reference pass. With w = chosen[n] and
    l = rejected[n],
        m_n = beta * [(log pi(w|x_n) - log pi_ref(w|x_n)) - (log pi(l|x_n) - log pi_ref(l|x_n))]
        L   = (1/N) * sum_n [ -log sigmoid(m_n) - nll_coef * log pi(w|x_n) ]
    which is DPO (eq. 7) plus, when nll_coef > 0, Llama 3's NLL term on the chosen response.

    Args:
        H: (N, k), E: (K, d), W0: (d, k), A: (r, k), B: (d, r), all float64 arrays.
        chosen, rejected: (N,) int arrays of response indices in [0, K), chosen[n] != rejected[n].
        beta, alpha: floats > 0. nll_coef: float >= 0.
    Returns:
        (loss, dA, dB): the loss as a Python float, dL/dA of shape (r, k) and dL/dB of shape
        (d, r), both float64.
    Constraints:
        Derive the gradient and compute it in closed form with NumPy: no torch.autograd and no
        finite differences. Never build an (N, d, k) array. Stable when |m_n| is in the
        thousands.
    """
    raise NotImplementedError("Problem B4: lora_dpo_grads")


# ---------------------------------------------------------------------------
# Problem B5 (24 points): policy-gradient weights for pass@k
# ---------------------------------------------------------------------------
def passk_advantages(rewards: torch.Tensor, group_size: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample policy-gradient weights that optimize pass@k instead of the mean reward (Weeks 14, 16, 17).

    Layout as in Week 16: B = P * G rewards, and each prompt's G = group_size rewards are
    consecutive. For one group r_1..r_G, Week 17's unbiased pass@k estimator generalizes to any
    reward as
        f(r) = (1 / C(G, k)) * sum over k-subsets S of {1..G} of max_{j in S} r_j,
    an unbiased estimate of E[max of k i.i.d. rewards] (pass@k when rewards are 0/1). The
    score-function gradient of E[f] is E[f * sum_i grad log pi(y_i)]. Subsets that don't contain
    i don't depend on y_i, so against grad log pi(y_i) they contribute zero in expectation (the
    baseline argument of Week 14). So the weights
        s_i = (1 / C(G, k)) * sum over the k-subsets S that contain i of max_{j in S} r_j
    give an unbiased estimator  sum_i s_i * grad log pi(y_i)  of grad E[max of k]. A
    leave-one-out baseline doesn't depend on y_i, keeps the estimator unbiased and removes most
    of the variance:
        b_i = (k / G) * f_{G-1}(r without r_i)   (the same estimator on the other G - 1 rewards),
        a_i = s_i - b_i.
    For k = 1 this is RLOO divided by G: a_i = (r_i - mean_{j != i} r_j) / G.

    Args:
        rewards: (B,) float tensor of any real rewards; ties allowed.
        group_size: G >= 2, with B a multiple of G.
        k: an int with 1 <= k <= G - 1.
    Returns:
        (s, a): two (B,) tensors with the dtype of `rewards`, in the order of `rewards`.
    Raises:
        ValueError if G < 2, if B % G != 0, or if k is outside [1, G - 1].
    Constraints:
        Never enumerate subsets (C(64, 16) is about 4.9e14): sort each group once, and count for
        each sorted position how many subsets have their maximum there. With ties, any fixed
        order of the tied values gives the same answer. Compute in float64, with no Python loop
        over groups (a loop over the G sorted positions is fine).
    """
    raise NotImplementedError("Problem B5: passk_advantages")
