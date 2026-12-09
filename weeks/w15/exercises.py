"""Week 15 exercises: reward models, PPO for LLMs, DPO.

Implement each function, then grade yourself:

    pytest weeks/w15 -q                # all tests (exercises + debug drills)
    pytest weeks/w15 -k dpo_loss       # one exercise
    python check.py weeks/w15          # the gate

Rules: PyTorch only, CPU, no Python loops over the batch. Read the docstring
first: it states shapes, dtypes, the source equation and the constraints. The
exercises follow the RLHF pipeline (reward model, PPO pieces, then DPO) and get
harder as the numbers go up; 9 and 10 are the "DPO is secretly a reward model"
check. Lecture notes: weeks/w15/notes.md. Paper guides: papers/instructgpt.md
and papers/dpo.md.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: F401  (F.logsigmoid is the stable log sigma)


# ---------------------------------------------------------------------------
# Exercise 1: Bradley-Terry reward-model loss
# ---------------------------------------------------------------------------
def bradley_terry_loss(
    r_chosen: torch.Tensor, r_rejected: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pairwise reward-model loss and accuracy (InstructGPT eq. 1, one pair per row).

    loss = mean_i [ -log sigmoid(r_chosen[i] - r_rejected[i]) ]

    Args:
        r_chosen: (N,) float scalar rewards of the preferred responses.
        r_rejected: (N,) float scalar rewards of the dispreferred responses.
    Returns:
        (loss, accuracy): two 0-dim tensors. loss is differentiable; accuracy is
        the fraction of pairs with r_chosen > r_rejected, where an exact tie counts
        as 1/2 (so a constant reward model scores exactly 0.5), and carries no grad.
    Constraints:
        Finite for reward gaps of +-1000 in float32: never compute log(sigmoid(.))
        in two steps.
    Notes: notes.md section 2. Paper: papers/instructgpt.md (eq. 1).
    """
    raise NotImplementedError("Exercise 1: bradley_terry_loss")


# ---------------------------------------------------------------------------
# Exercise 2: summed log-probability of the response tokens
# ---------------------------------------------------------------------------
def sequence_logprobs(
    logits: torch.Tensor, input_ids: torch.Tensor, response_mask: torch.Tensor
) -> torch.Tensor:
    """log pi(response | prompt) for each row of a padded batch of prompt+response.

    Args:
        logits: (B, T, V) float; logits[:, t] is the model's prediction for the
            token at position t + 1 (the usual causal-LM output on input_ids).
        input_ids: (B, T) long, prompt tokens then response tokens then padding.
        response_mask: (B, T) bool or 0/1, 1 exactly where input_ids holds a
            response token (0 on the prompt and on padding).
    Returns:
        (B,) float, sum over response positions t of log softmax(logits[:, t - 1])[input_ids[:, t]].
        Differentiable with respect to logits.
    Constraints:
        Use log_softmax (exact at logits of magnitude 1e4); no Python loop over B or T.
    Notes: notes.md section 3.
    """
    raise NotImplementedError("Exercise 2: sequence_logprobs")


# ---------------------------------------------------------------------------
# Exercise 3: the k1, k2, k3 KL estimators
# ---------------------------------------------------------------------------
def kl_estimators(
    logp: torch.Tensor, logp_ref: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-sample estimators of KL(pi || pi_ref) from samples x ~ pi.

    With log_ratio = logp_ref - logp = log(pi_ref(x) / pi(x)):
        k1 = -log_ratio                        unbiased, can be negative
        k2 = log_ratio**2 / 2                  biased, low variance, >= 0
        k3 = (exp(log_ratio) - 1) - log_ratio  unbiased and >= 0

    Args:
        logp: (...) float, log pi(x) at the sampled tokens.
        logp_ref: (...) float, log pi_ref(x) at the same tokens.
    Returns:
        (k1, k2, k3), each with the shape of logp.
    Constraints: k3 must stay accurate (0.1% relative) in float32 when the
        log-ratio is about 1e-3, which is where a policy near its reference lives.
    Notes: notes.md section 4 (Schulman's "Approximating KL Divergence").
    """
    raise NotImplementedError("Exercise 3: kl_estimators")


# ---------------------------------------------------------------------------
# Exercise 4: per-token reward with the KL penalty (RLHF reward shaping)
# ---------------------------------------------------------------------------
def shaped_rewards(
    score: torch.Tensor,
    logp: torch.Tensor,
    logp_ref: torch.Tensor,
    response_mask: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Per-token rewards for PPO: a KL penalty on every token, the RM score on the last.

    r[b, t] = -beta * (logp[b, t] - logp_ref[b, t])   on response tokens
    r[b, last_b] += score[b]                           last_b = last response token of row b
    r[b, t] = 0                                         on padding

    Summed over t this is InstructGPT eq. 2 without the pretraining term:
    score - beta * log(pi(y|x) / pi_ref(y|x)).

    Args:
        score: (B,) reward-model score of each full response.
        logp, logp_ref: (B, T) log-probs of the sampled response tokens under the
            policy and the frozen reference (response positions only, right-padded;
            the values on padding are arbitrary, even inf or nan).
        response_mask: (B, T) 0/1, ones then zeros in every row (right padding);
            every row has at least one response token, and rows differ in length.
        beta: KL coefficient >= 0.
    Returns:
        (B, T) float rewards, exactly 0 on padding.
    Notes: notes.md section 4 (Huang et al. 2024, Details 12 and 23).
    Paper: papers/instructgpt.md (eq. 2).
    """
    raise NotImplementedError("Exercise 4: shaped_rewards")


# ---------------------------------------------------------------------------
# Exercise 5: masked whitening
# ---------------------------------------------------------------------------
def masked_whiten(
    x: torch.Tensor, mask: torch.Tensor, shift_mean: bool = True, eps: float = 1e-8
) -> torch.Tensor:
    """Normalize x to unit variance using only the entries where mask is 1.

    mean = sum(x * m) / sum(m);  var = sum(m * (x - mean)**2) / sum(m)   (population variance)
    out = (x - mean) / sqrt(var + eps), plus mean again if shift_mean is False.

    Args:
        x: (...) float tensor, for example advantages or rewards of shape (B, T).
        mask: same shape, 0/1. Values of x where mask is 0 are arbitrary
            (padding), even inf or nan.
        shift_mean: True for advantages (output mean 0); False for rewards, which
            keeps the original mean so the sign of the average reward survives.
        eps: added to the variance.
    Returns:
        Tensor like x; 0 wherever mask is 0.
    Notes: notes.md section 5.2 (Huang et al. 2024, Details 24 and 25).
    """
    raise NotImplementedError("Exercise 5: masked_whiten")


# ---------------------------------------------------------------------------
# Exercise 6: generalized advantage estimation over tokens
# ---------------------------------------------------------------------------
def token_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    response_mask: torch.Tensor,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE advantages and value targets for a right-padded batch of responses.

    delta_t = r_t + gamma * V_{t+1} - V_t,  A_t = delta_t + gamma * lam * A_{t+1}
    with V_{t+1} = A_{t+1} = 0 after the last response token (the episode ends at EOS).
    returns_t = A_t + V_t is the target for the value head.

    Args:
        rewards, values: (B, T) float; both hold arbitrary values on padding,
            even inf or nan.
        response_mask: (B, T) 0/1, ones then zeros (right padding).
        gamma: discount; lam: GAE lambda.
    Returns:
        (advantages, returns), each (B, T) and 0 on padding.
    Constraints: loop over T in reverse if you like, never over B.
    Notes: notes.md section 5.1.
    """
    raise NotImplementedError("Exercise 6: token_gae")


# ---------------------------------------------------------------------------
# Exercise 7: PPO clipped policy and value losses
# ---------------------------------------------------------------------------
def ppo_losses(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    values: torch.Tensor,
    old_values: torch.Tensor,
    returns: torch.Tensor,
    mask: torch.Tensor,
    clip_eps: float = 0.2,
    value_clip: float = 0.2,
) -> dict[str, torch.Tensor]:
    """Token-level PPO losses (Schulman et al. 2017 eq. 7; InstructGPT section 3.5).

    ratio = exp(logp - old_logp)
    policy_loss = masked_mean( -min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A) )
    v_clip = old_values + clip(values - old_values, -value_clip, value_clip)
    value_loss = 0.5 * masked_mean( max((values - R)**2, (v_clip - R)**2) )
    clipfrac = masked_mean( clip(ratio) * A < ratio * A )   (the clipped branch is active)
    approx_kl = masked_mean( (ratio - 1) - log(ratio) )     (k3 of KL(pi_old || pi))

    masked_mean(z) = sum(z * mask) / sum(mask) over the whole batch (token-level).

    Args:
        logp, values: (B, T) from the current policy and value head (with grad).
        old_logp, old_values, advantages, returns: (B, T) from the rollout, no grad.
        mask: (B, T) 0/1 response mask. Values on padding are arbitrary, even inf
            or nan, and neither the outputs nor the gradients may see them: select
            with torch.where BEFORE computing (NaN * 0 is NaN, and so is the
            gradient 0 * inf through a branch that torch.where discards).
        clip_eps, value_clip: clipping ranges.
    Returns:
        dict with 0-dim tensors "policy_loss", "value_loss" (differentiable), and
        "clipfrac", "approx_kl" (no grad).
    Notes: notes.md section 5.3.
    """
    raise NotImplementedError("Exercise 7: ppo_losses")


# ---------------------------------------------------------------------------
# Exercise 8: the DPO loss (and IPO, cDPO)
# ---------------------------------------------------------------------------
def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    loss_type: str = "sigmoid",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-pair DPO loss (Rafailov et al. 2023, eq. 7) and its implicit rewards.

    h = (policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)
    "sigmoid": loss = -(1 - ls) * log sigmoid(beta * h) - ls * log sigmoid(-beta * h)
               (ls = label_smoothing; ls = 0 is plain DPO, ls > 0 is conservative DPO)
    "ipo":     loss = (h - 1 / (2 * beta))**2   (Azar et al. 2023; label_smoothing ignored)
    chosen_rewards = beta * (policy_chosen - ref_chosen), rejected likewise.

    Args:
        *_logps: (B,) summed response log-probs (Exercise 2) under the policy and
            the frozen reference.
        beta: the KL strength of the objective DPO solves.
        label_smoothing: assumed probability in [0, 0.5) that a label is flipped.
        loss_type: "sigmoid" or "ipo"; anything else raises ValueError.
    Returns:
        (losses, chosen_rewards, rejected_rewards), each (B,). losses is
        differentiable; the rewards are detached (they are for logging).
    Constraints: finite for |beta * h| up to 1e4 in float32.
    Notes: notes.md section 6.2. Paper: papers/dpo.md (eq. 7).
    """
    raise NotImplementedError("Exercise 8: dpo_loss")


# ---------------------------------------------------------------------------
# Exercise 9: the optimum of the KL-regularized objective
# ---------------------------------------------------------------------------
def kl_optimal_policy(
    ref_logprobs: torch.Tensor, rewards: torch.Tensor, beta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form maximizer of E_pi[r] - beta * KL(pi || pi_ref) (DPO eq. 4).

    pi*(y) = pi_ref(y) * exp(r(y) / beta) / Z,   Z = sum_y pi_ref(y) * exp(r(y) / beta)

    Args:
        ref_logprobs: (..., K) log pi_ref over K responses; each row sums to 1 in prob space.
        rewards: (..., K) rewards of the same responses.
        beta: > 0. Must stay finite for beta = 1e-4 and |r| = 10.
    Returns:
        (log_pi_star, log_Z): (..., K) and (...). The DPO identity (eq. 5) holds:
        beta * (log_pi_star - ref_logprobs) = rewards - beta * log_Z[..., None].
    Notes: notes.md section 6.1 (full derivation in DPO Appendix A.1).
    Paper: papers/dpo.md (eqs. 4-5).
    """
    raise NotImplementedError("Exercise 9: kl_optimal_policy")


# ---------------------------------------------------------------------------
# Exercise 10 (hard): DPO on a one-prompt bandit recovers pi*
# ---------------------------------------------------------------------------
def dpo_fit_bandit(
    ref_logprobs: torch.Tensor,
    pairs: torch.Tensor,
    pref: torch.Tensor,
    beta: float,
    steps: int = 2000,
    lr: float = 0.05,
) -> torch.Tensor:
    """Fit a softmax policy over K responses to soft preference labels with DPO.

    The policy is pi_theta = softmax(theta) with theta (K,) initialised to
    ref_logprobs. Pair p compares responses i = pairs[p, 0] and j = pairs[p, 1],
    and pref[p] = P(i is preferred to j). Minimize the mean soft-label DPO loss

        -pref * log sigmoid(beta * h) - (1 - pref) * log sigmoid(-beta * h),
        h = (log pi(i) - log pi_ref(i)) - (log pi(j) - log pi_ref(j)),

    with full-batch torch.optim.Adam(lr) for `steps` steps.

    Args:
        ref_logprobs: (K,) float64 log pi_ref.
        pairs: (P, 2) long, indices into the K responses.
        pref: (P,) float64 in [0, 1].
        beta: > 0.
    Returns:
        (K,) float64 log pi_theta after training (detached). With pref drawn from a
        Bradley-Terry model with rewards r over a set of pairs that connects all K
        responses, this matches log pi* of Exercise 9. Responses that appear in no
        pair keep their logits, so their probabilities move only together.
    Notes: notes.md section 6.3. Paper: papers/dpo.md.
    """
    raise NotImplementedError("Exercise 10: dpo_fit_bandit")
