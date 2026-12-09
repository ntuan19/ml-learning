"""Week 14 exercises (reference solutions): RL foundations.

Policy gradients, value functions, GAE, PPO's losses, DAgger and the token-level
view used for language models. Grade with:

    pytest weeks/w14 -q              # all tests (exercises + debug drills)
    pytest weeks/w14 -k gae          # one exercise
    python check.py weeks/w14        # the gate

Rules: NumPy for the tabular exercises (4, 8, 9), PyTorch for the rest. Read the
docstring first: it gives shapes, dtypes, the source equation and the constraints.
The exercises get harder as the numbers go up.
Lecture notes: weeks/w14/notes.md. Paper guides: papers/ppo.md, papers/gae.md.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Exercise 1: discounted reward-to-go with episode boundaries
# ---------------------------------------------------------------------------
def discounted_returns(
    rewards: torch.Tensor, dones: torch.Tensor, gamma: float, bootstrap: torch.Tensor | None = None
) -> torch.Tensor:
    """Discounted reward-to-go G_t = r_t + gamma * (1 - done_t) * G_{t+1}.

    Args:
        rewards: (T,) or (T, N) float tensor; time is axis 0, N parallel environments.
        dones: same shape, bool or float. dones[t] = 1 if the episode ended at step t
            (after rewards[t] was received), so nothing after t belongs to it.
        gamma: discount in [0, 1].
        bootstrap: None (treat G_T as 0) or a tensor of shape rewards.shape[1:] holding
            V(s_T), the value of the state after the last step. It only enters where the
            episode is still running at t = T - 1.
    Returns:
        G with the shape and dtype of rewards. The inputs are not modified.
    Constraints: one reverse loop over time is fine; no Python loop over N.
    Notes: notes.md section 2 (reward-to-go) and CS285 HW2 eq. (11).
    """
    not_done = 1.0 - dones.to(rewards.dtype)
    G = torch.empty_like(rewards)
    running = torch.zeros_like(rewards[0]) if bootstrap is None else bootstrap.to(rewards.dtype).clone()
    for t in range(rewards.shape[0] - 1, -1, -1):
        running = rewards[t] + gamma * not_done[t] * running  # a done step cuts the sum
        G[t] = running
    return G


# ---------------------------------------------------------------------------
# Exercise 2: categorical log-probabilities and entropy from logits
# ---------------------------------------------------------------------------
def categorical_log_prob_entropy(
    logits: torch.Tensor, actions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """log pi(a | s) of the taken actions and the entropy H(pi(. | s)), from raw logits.

    Args:
        logits: (..., A) float tensor. Entries may be -inf (masked, illegal actions, as
            with a vocabulary mask); every row has at least one finite entry.
        actions: (...) int64 indices of the taken actions (never a masked one).
    Returns:
        (logp, entropy), both of shape (...): logp = log softmax(logits)[action] and
        entropy = -sum_a p_a log p_a with the convention 0 * log 0 = 0.
    Constraints:
        Stable for logits as large as 1e4 (no overflow, no nan, and a finite logp even when
        the taken action's probability underflows to 0 in float32) and differentiable:
        backward through both outputs must give finite gradients even with -inf logits.
        Do not use torch.distributions.
    Notes: notes.md section 3.
    """
    logp_all = torch.log_softmax(logits, dim=-1)  # subtracts the row max internally
    logp = logp_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    # clamp -inf to the most negative finite float, so 0 * log 0 is 0 * (-3e38) = -0
    # in the forward pass and the backward pass never multiplies 0 by inf.
    safe = logp_all.clamp(min=torch.finfo(logp_all.dtype).min)
    entropy = -(logp_all.exp() * safe).sum(-1)
    return logp, entropy


# ---------------------------------------------------------------------------
# Exercise 3: three single-sample KL estimators
# ---------------------------------------------------------------------------
def kl_estimators(logp: torch.Tensor, logp_ref: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-sample estimators of KL(pi || pi_ref) from samples x ~ pi.

    With log r = log pi_ref(x) - log pi(x):
        k1 = -log r                (unbiased, can be negative)
        k2 = (log r)^2 / 2         (biased, low variance, nonnegative)
        k3 = (r - 1) - log r       (unbiased, nonnegative: the estimator PPO's
                                    approx_kl and GRPO's KL penalty use)
    Args:
        logp: (...) log pi(x) of the sampled x.  logp_ref: (...) log pi_ref(x), same shape.
    Returns:
        {"k1": ..., "k2": ..., "k3": ...}, each with the shape of logp.
    Constraints: k3 must stay accurate in float32 when |log r| ~ 1e-3 (a policy that
        barely moved): exp(x) - 1 - x cancels there; torch.expm1 does not.
    Notes: notes.md section 7; Schulman, "Approximating KL divergence" (2020).
    """
    log_r = logp_ref - logp
    return {"k1": -log_r, "k2": 0.5 * log_r**2, "k3": torch.expm1(log_r) - log_r}


# ---------------------------------------------------------------------------
# Exercise 4: exact policy evaluation in a tabular MDP
# ---------------------------------------------------------------------------
def policy_evaluation(
    P: np.ndarray, R: np.ndarray, pi: np.ndarray, gamma: float
) -> tuple[np.ndarray, np.ndarray]:
    """V^pi and Q^pi of a finite MDP by solving the Bellman equation exactly.

    V = r_pi + gamma P_pi V   =>   (I - gamma P_pi) V = r_pi,
    with P_pi[s, s'] = sum_a pi[s, a] P[s, a, s'] and r_pi[s] = sum_a pi[s, a] R[s, a];
    then Q[s, a] = R[s, a] + gamma sum_s' P[s, a, s'] V[s'].

    Args:
        P: (S, A, S) float64 transition probabilities (each P[s, a] sums to 1; a terminal
            state is an absorbing state with zero reward).
        R: (S, A) float64 expected immediate reward.  pi: (S, A) float64, rows sum to 1.
        gamma: discount in [0, 1).
    Returns:
        (V, Q) with shapes (S,) and (S, A), float64.
    Constraints: one linear solve with np.linalg.solve (cheaper and more accurate than
        inv()), not iteration: it must be exact to 1e-9 even at gamma = 0.999, where
        iterative evaluation needs tens of thousands of sweeps.
    Notes: notes.md section 4; Sutton and Barto section 3.5.
    """
    S = P.shape[0]
    P_pi = np.einsum("sa,sat->st", pi, P)
    r_pi = (pi * R).sum(axis=1)
    V = np.linalg.solve(np.eye(S) - gamma * P_pi, r_pi)
    Q = R + gamma * P @ V  # (S, A, S) @ (S,) -> (S, A)
    return V, Q


# ---------------------------------------------------------------------------
# Exercise 5: generalized advantage estimation with termination and truncation
# ---------------------------------------------------------------------------
def gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE(gamma, lambda) advantages and lambda-returns (Schulman et al. 2015, eq. 16).

        delta_t = r_t + gamma * (1 - terminated_t) * next_values_t - values_t
        A_t     = delta_t + gamma * lam * (1 - done_t) * A_{t+1},   A_T = 0
        done_t  = terminated_t or truncated_t;   returns_t = A_t + values_t

    Args:
        rewards, values: (T,) or (T, N) float. values[t] = V(s_t).
        next_values: same shape. V(s'_{t+1}) of the TRUE next observation: for a step that
            ended an episode this is the final observation (not the reset one). At a
            terminated step it is ignored (a terminal state is worth 0); at a truncated
            step (time limit) and at the last step of the rollout it is the bootstrap.
        terminated, truncated: same shape, bool or float, at most one of them set per step.
        gamma, lam: discount and GAE parameter in [0, 1].
    Returns:
        (advantages, returns), each with the shape and dtype of rewards.
    Constraints: one reverse loop over time; no Python loop over N. An episode boundary
        must stop the recursion, so no reward from the next episode leaks backward.
    Paper: papers/gae.md.  Notes: notes.md section 6.
    """
    term = terminated.to(rewards.dtype)
    cont = 1.0 - torch.maximum(term, truncated.to(rewards.dtype))  # 0 where the episode ended
    deltas = rewards + gamma * (1.0 - term) * next_values - values  # bootstrap unless terminal
    adv = torch.empty_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in range(rewards.shape[0] - 1, -1, -1):
        running = deltas[t] + gamma * lam * cont[t] * running  # the boundary resets the sum
        adv[t] = running
    return adv, adv + values


# ---------------------------------------------------------------------------
# Exercise 6: PPO's clipped surrogate loss, with the statistics you should log
# ---------------------------------------------------------------------------
def ppo_clip_loss(
    logp: torch.Tensor,
    logp_old: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Negative clipped surrogate of PPO (Schulman et al. 2017, eq. 7), ready to minimize.

        r_t = exp(logp_t - logp_old_t)
        L   = -mean_t min(r_t A_t, clip(r_t, 1 - eps, 1 + eps) A_t)

    Args:
        logp: (...) log pi_theta(a_t | s_t), carries gradients.
        logp_old: (...) log pi_theta_old(a_t | s_t) from the rollout. Treat it as a
            constant: no gradient may flow into it, even if it requires grad.
        advantages: (...) advantage estimates (already normalized if you normalize).
        clip_eps: epsilon.
        mask: optional (...) 0/1 tensor; the mean and the statistics run only over
            entries with mask = 1 (padding tokens are excluded).
    Returns:
        (loss, stats): loss is a 0-dim tensor. stats holds detached 0-dim tensors
        "clipfrac" (fraction of entries with |r - 1| > eps) and "approx_kl" (mean of
        the k3 estimator (r - 1) - log r, which estimates KL(pi_old || pi_theta)).
    Paper: papers/ppo.md.  Notes: notes.md section 7.
    """
    log_ratio = logp - logp_old.detach()
    ratio = log_ratio.exp()
    surr = torch.minimum(ratio * advantages, ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantages)
    m = torch.ones_like(surr) if mask is None else mask.to(surr.dtype)
    n = m.sum()
    loss = -(surr * m).sum() / n  # pessimistic bound, averaged over valid entries only
    with torch.no_grad():
        clipfrac = (((ratio - 1).abs() > clip_eps).to(surr.dtype) * m).sum() / n
        approx_kl = ((torch.expm1(log_ratio) - log_ratio) * m).sum() / n
    return loss, {"clipfrac": clipfrac, "approx_kl": approx_kl}


# ---------------------------------------------------------------------------
# Exercise 7: PPO's clipped value loss
# ---------------------------------------------------------------------------
def clipped_value_loss(
    values: torch.Tensor,
    old_values: torch.Tensor,
    returns: torch.Tensor,
    clip_eps: float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """The PPO2 / CleanRL value loss, with the value change clipped around the rollout value.

        v_clip = old_values + clip(values - old_values, -eps, +eps)
        loss   = 0.5 * mean max((values - returns)^2, (v_clip - returns)^2)

    Args:
        values: (...) V_phi(s_t), carries gradients.  old_values: (...) V at rollout time
            (a constant).  returns: (...) value targets (a constant).
        clip_eps: absolute clip range, in the units of the return.
        mask: optional (...) 0/1 tensor, as in ppo_clip_loss.
    Returns:
        0-dim tensor.
    Notes: notes.md section 7 (and why the max makes this a pessimistic bound).
    """
    old_values, returns = old_values.detach(), returns.detach()
    v_clip = old_values + (values - old_values).clamp(-clip_eps, clip_eps)
    per = 0.5 * torch.maximum((values - returns) ** 2, (v_clip - returns) ** 2)
    m = torch.ones_like(per) if mask is None else mask.to(per.dtype)
    return (per * m).sum() / m.sum()


# ---------------------------------------------------------------------------
# Exercise 8: DAgger with a tabular learner
# ---------------------------------------------------------------------------
def dagger(
    expert: np.ndarray,
    rollout: Callable[[np.ndarray, np.random.Generator], np.ndarray],
    n_actions: int,
    n_iters: int,
    n_rollouts: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[int]]:
    """Dataset Aggregation (Ross, Gordon and Bagnell 2011, Algorithm 3.1, beta_i = 1[i = 1]).

    Iteration 0 rolls out the EXPERT n_rollouts times and labels the visited states with
    the expert's actions: plain behavior cloning. Every later iteration rolls out the
    current LEARNER n_rollouts times, labels the states it visits with the expert's
    actions, APPENDS them to the dataset (never replaces it), and refits the learner.

    The learner is tabular: for every state, the majority label in the aggregated
    dataset (ties go to the smallest action id); a state never seen gets action 0.

    Args:
        expert: (S,) int array; expert[s] is the expert's action in state s.
        rollout: rollout(policy, rng) runs the (S,) int policy table from the start
            state and returns the 1-D int array of visited states (it uses rng for any
            randomness, so pass the rng you were given).
        n_actions: number of actions A.
        n_iters: total iterations, including iteration 0 (n_iters = 1 is behavior cloning).
        n_rollouts: rollouts per iteration.
        rng: numpy Generator, passed to every rollout call.
    Returns:
        (policy, sizes): the final learner, an (S,) int64 array, and the dataset size
        (number of state-action pairs) after each iteration, a list of n_iters ints.
    Notes: notes.md section 1 (why behavior cloning's error grows like T^2 and DAgger's like T).
    """
    S = len(expert)
    counts = np.zeros((S, n_actions), dtype=np.int64)  # the aggregated dataset, as label counts
    policy = expert.copy()  # iteration 0 executes the expert
    sizes = []
    for _ in range(n_iters):
        for _ in range(n_rollouts):
            states = np.asarray(rollout(policy, rng), dtype=np.int64)
            np.add.at(counts, (states, expert[states]), 1)  # expert labels, aggregated
        seen = counts.sum(axis=1) > 0
        policy = np.where(seen, counts.argmax(axis=1), 0).astype(np.int64)  # argmax breaks ties low
        sizes.append(int(counts.sum()))
    return policy, sizes


# ---------------------------------------------------------------------------
# Exercise 9: the exact policy gradient of a tabular softmax policy
# ---------------------------------------------------------------------------
def exact_policy_gradient(
    P: np.ndarray, R: np.ndarray, rho0: np.ndarray, logits: np.ndarray, gamma: float
) -> tuple[float, np.ndarray]:
    """J(theta) and its exact gradient for pi(a | s) = softmax(logits[s]) (policy gradient theorem).

        J = sum_s rho0(s) V(s)
        dJ / dlogits[s, a] = d(s) * pi(a | s) * A(s, a)
    where d(s) = sum_t gamma^t Pr(s_t = s) is the unnormalized discounted state
    visitation (d^T = rho0^T (I - gamma P_pi)^{-1}, so sum_s d(s) = 1 / (1 - gamma)) and
    A = Q - V. The factor pi(a|s) A(s, a) is E_a[A grad log pi] for a softmax policy,
    because d log pi(a|s) / d logits[s, b] = 1[a = b] - pi(b|s) and sum_a pi A = 0.

    Args:
        P: (S, A, S), R: (S, A) as in policy_evaluation.  rho0: (S,) start distribution.
        logits: (S, A) float64 policy parameters.  gamma: discount in [0, 1).
    Returns:
        (J, grad): J a float, grad an (S, A) float64 array.
    Constraints: exact (linear solves), no sampling, no autograd.
    Notes: notes.md section 5 (the derivation).
    """
    z = logits - logits.max(axis=1, keepdims=True)
    pi = np.exp(z)
    pi /= pi.sum(axis=1, keepdims=True)
    V, Q = policy_evaluation(P, R, pi, gamma)
    P_pi = np.einsum("sa,sat->st", pi, P)
    d = np.linalg.solve((np.eye(len(rho0)) - gamma * P_pi).T, rho0)  # discounted visitation
    grad = d[:, None] * pi * (Q - V[:, None])
    return float(rho0 @ V), grad


# ---------------------------------------------------------------------------
# Exercise 10: token-level rewards and advantages for RL on a language model
# ---------------------------------------------------------------------------
def token_level_advantages(
    score: torch.Tensor,
    logp: torch.Tensor,
    logp_ref: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
    beta: float,
    gamma: float = 1.0,
    lam: float = 0.95,
    whiten: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-token rewards, GAE advantages and returns for a batch of sampled responses.

    Each row is one response, right-padded: mask[b] is 1 for its first L_b >= 1 tokens and
    0 after. Token t is an action, the prefix (prompt + tokens < t) is the state, and the
    response ends after token L_b - 1 (a terminal state, worth 0).
      1. KL-shaped reward (InstructGPT, Ouyang et al. 2022, eq. 2, applied per token):
         r_t = -beta * (logp_t - logp_ref_t), and the sequence score is added at the
         LAST VALID token t = L_b - 1.
      2. GAE over the valid tokens: delta_t = r_t + gamma V_{t+1} - V_t with V_{L_b} = 0,
         A_t = delta_t + gamma lam A_{t+1}.
      3. returns_t = A_t + V_t (computed before whitening).
      4. If whiten: A <- (A - mean) / sqrt(var + 1e-8), with the mean and the population
         variance (divide by n) taken over all valid tokens of the batch.
    Padding positions are 0 in all three outputs.

    Args:
        score: (B,) sequence-level reward-model or verifier scores.
        logp, logp_ref, values: (B, T) per-token log pi, log pi_ref of the sampled tokens,
            and value-head outputs. Their entries at padding positions are arbitrary
            garbage and must not influence anything.
        mask: (B, T) 0/1.  beta: KL coefficient.  gamma, lam: as in gae.
    Returns:
        (rewards, advantages, returns), each (B, T).
    Notes: notes.md section 9 (from policy gradients to token-level RL).
    """
    m = mask.to(values.dtype)
    valid = m > 0
    B, T = m.shape
    lengths = m.sum(1).long()
    zero = torch.zeros_like(values)
    # torch.where, not "* mask": padding garbage such as inf would turn into nan under 0 * inf
    rewards = torch.where(valid, -beta * (logp - logp_ref), zero)
    rewards[torch.arange(B), lengths - 1] += score.to(rewards.dtype)  # score on the last real token
    v = torch.where(valid, values, zero)  # so V_{L_b} = 0: the state after the last token is terminal
    next_v = torch.cat([v[:, 1:], torch.zeros_like(v[:, :1])], dim=1)
    deltas = (rewards + gamma * next_v - v) * m
    adv = torch.zeros_like(v)
    running = torch.zeros_like(v[:, 0])
    for t in range(T - 1, -1, -1):
        running = deltas[:, t] + gamma * lam * running  # padding tail has delta 0, so it adds 0
        adv[:, t] = running
    returns = (adv + v) * m
    if whiten:
        n = m.sum()
        mean = (adv * m).sum() / n
        var = (((adv - mean) * m) ** 2).sum() / n
        adv = (adv - mean) / torch.sqrt(var + 1e-8) * m
    return rewards, adv, returns
