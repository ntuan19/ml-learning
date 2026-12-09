"""Week 16 exercises: RL for reasoning (GRPO and verifiable rewards). REFERENCE SOLUTIONS.

Conventions used by every exercise:
    B = sampled responses in the batch, T = response tokens (padded), V = vocabulary size,
    G = group size (responses per prompt). A batch of P prompts holds B = P * G responses,
    and each prompt's G responses are consecutive: response b belongs to prompt b // G.
    `mask` is 1 (or True) on real response tokens and 0 on padding.

Run `pytest weeks/w16 -q`. Everything runs on CPU in a few seconds.
"""
from __future__ import annotations

import itertools
import re
from fractions import Fraction
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
# Exercise 1: a strict verifiable reward for GSM8K-style answers
# --------------------------------------------------------------------------------------

_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+)?")


def _last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...}, with nested braces matched; None if absent or unclosed."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i, depth = start + len("\\boxed{"), 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None


def _to_number(text: str) -> Fraction | None:
    """Parse one number written the GSM8K way; None if the text is not exactly one number."""
    s = text.strip()
    boxed = _last_boxed(s)
    if boxed is not None:
        s = boxed
    s = re.sub(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", s)   # \frac{1}{2} -> 1/2
    s = s.replace("$", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)                # 1,234,567 -> 1234567
    s = s.rstrip(".")
    if not _NUMBER.fullmatch(s):                                    # "18 or 20", "5^{5^5}", "x+1" all fail here
        return None
    if "/" in s:
        num, den = s.split("/")
        return None if int(den) == 0 else Fraction(num) / int(den)
    return Fraction(s)


def gsm8k_reward(response: str, ground_truth: str) -> dict[str, float]:
    """Exercise 1: R1-Zero-style rule reward, Reward_rule = Reward_acc + Reward_format (R1 eq. 4),
    in the all-or-nothing form CS336 A5 uses: reward = answer_reward, and only for a formatted response.

    The prompt ends with "Assistant: <think>", so a well-formed `response` is
        "<reasoning> </think> <answer> <final answer> </answer>"
    Format rule (format_reward = 1.0 only if ALL hold):
        - exactly one "</think>", exactly one "<answer>" and exactly one "</answer>";
        - only whitespace between "</think>" and "<answer>";
        - only whitespace after "</answer>".
    Answer rule (answer_reward = 1.0 only if the format holds AND):
        - the text inside <answer>...</answer> (or inside its last \\boxed{...}, if present) is exactly
          ONE number after normalization: drop "$", "%", whitespace, thousands commas ("1,000"),
          and one trailing "."; accept integers, decimals ("18.00"), "a/b" and \\frac{a}{b};
        - that number equals the ground truth exactly (compare as fractions: "0.5" == "1/2").
    Anything else ("18 or 20", "x = 18", "5^{5^5}") gets answer_reward 0.0. It must never hang.

    Args:
        response: the generated text after the prompt.
        ground_truth: the GSM8K answer after "####", e.g. "18" or "1,000".
    Returns:
        {"format_reward": f, "answer_reward": a, "reward": a} with floats in {0.0, 1.0}.
    Raises:
        ValueError if ground_truth is not a number.
    Paper: papers/deepseek-r1.md (§2.2, eq. 4)
    """
    truth = _to_number(ground_truth)
    if truth is None:
        raise ValueError(f"ground truth {ground_truth!r} is not a number")
    zero = {"format_reward": 0.0, "answer_reward": 0.0, "reward": 0.0}
    if any(response.count(tag) != 1 for tag in ("</think>", "<answer>", "</answer>")):
        return zero                                                 # repeated tags = answer stuffing
    m = re.fullmatch(r"(?s).*</think>\s*<answer>(.*)</answer>\s*", response)
    if m is None:
        return zero
    value = _to_number(m.group(1))
    correct = 1.0 if value is not None and value == truth else 0.0
    return {"format_reward": 1.0, "answer_reward": correct, "reward": correct}


# --------------------------------------------------------------------------------------
# Exercise 2: unbiased pass@k
# --------------------------------------------------------------------------------------

def pass_at_k(n, c, k: int) -> np.ndarray:
    """Exercise 2: the unbiased pass@k estimator (Chen et al. 2021, eq. 1), per problem.

        pass@k = 1 - C(n - c, k) / C(n, k)

    computed in the stable product form 1 - prod_{i = n-c+1}^{n} (1 - k / i), never with
    binomial coefficients in floating point (C(2000, 1000) overflows float64).

    Args:
        n: int or int array, samples drawn per problem.
        c: int or int array (broadcastable with n), how many of them are correct, 0 <= c <= n.
        k: int with 1 <= k <= every n.
    Returns:
        float64 array of the broadcast shape of n and c (a 0-d array for scalar inputs).
        It is exactly 1.0 when n - c < k (every k-subset contains a correct sample).
    Raises:
        ValueError if k < 1, k > n, c < 0 or c > n anywhere.
    Paper: Chen et al. 2021 (Codex), §2.1; used again by Yue et al. 2025 (README skim list)
    """
    n_arr, c_arr = np.broadcast_arrays(np.asarray(n, dtype=np.int64), np.asarray(c, dtype=np.int64))
    if k < 1 or np.any(k > n_arr) or np.any(c_arr < 0) or np.any(c_arr > n_arr):
        raise ValueError("need 1 <= k <= n and 0 <= c <= n")
    out = np.empty(n_arr.shape, dtype=np.float64)
    for idx in np.ndindex(n_arr.shape):
        ni, ci = int(n_arr[idx]), int(c_arr[idx])
        if ni - ci < k:
            out[idx] = 1.0
        else:                                                       # C(n-c,k)/C(n,k) as a product of c terms in (0, 1]
            out[idx] = 1.0 - np.prod(1.0 - k / np.arange(ni - ci + 1, ni + 1, dtype=np.float64))
    return out


# --------------------------------------------------------------------------------------
# Exercise 3: RLOO advantages
# --------------------------------------------------------------------------------------

def rloo_advantages(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    """Exercise 3: REINFORCE leave-one-out advantages (Ahmadian et al. 2024, §3.4).

        A_j = r_j - (1 / (G - 1)) * sum_{i != j} r_i      (= G / (G - 1) * (r_j - mean(r)))

    Each response's baseline is the mean reward of the OTHER responses to the same prompt, so the
    baseline does not depend on the response's own sample and the gradient stays unbiased.

    Args:
        rewards: (B,) rewards; each prompt's G responses are consecutive. Float dtypes are kept;
            bool or integer rewards become torch.get_default_dtype().
        group_size: G >= 2, and B must be a multiple of G.
    Returns:
        (B,) advantages, same order as `rewards`. No Python loops.
    Raises:
        ValueError if G < 2 or B % G != 0.
    Paper: papers/deepseekmath-grpo.md (contrast with eq. 3's group mean baseline)
    """
    G = group_size
    if G < 2 or rewards.numel() % G != 0:
        raise ValueError("need group_size >= 2 and B divisible by group_size")
    r = rewards if rewards.is_floating_point() else rewards.to(torch.get_default_dtype())
    r = r.reshape(-1, G)                                            # (P, G): row p = prompt p
    baseline = (r.sum(dim=1, keepdim=True) - r) / (G - 1)           # mean of the other G-1
    return (r - baseline).reshape(-1)


# --------------------------------------------------------------------------------------
# Exercise 4: exact bias and variance of a policy-gradient estimator
# --------------------------------------------------------------------------------------

def estimator_moments(p: float, group_size: int,
                      advantage_fn: Callable[[np.ndarray], np.ndarray]) -> tuple[float, float]:
    """Exercise 4: exact mean and variance of one prompt's group policy-gradient estimate.

    Model: one prompt, a one-parameter policy that answers correctly (y = 1) with probability
    p = sigmoid(theta). Reward r = y. Draw G answers y_1..y_G independently. The estimator is

        g = (1 / G) * sum_i A_i * d/dtheta log pi(y_i),   with d/dtheta log pi(y) = y - p,

    where (A_1..A_G) = advantage_fn(rewards). The true gradient of J(theta) = E[r] = p is
    dJ/dtheta = p (1 - p). Enumerate all 2**G outcomes with their probabilities
    p**k (1 - p)**(G - k) (k = number of correct answers) and return E[g] and Var[g] exactly.
    Use this to check bias claims: no baseline (A = r) is unbiased; GRPO's group-mean baseline
    shrinks the mean by (G - 1) / G; RLOO is unbiased again.

    Args:
        p: success probability in [0, 1].
        group_size: G between 1 and 14.
        advantage_fn: maps a float64 array of shape (G,) of rewards to (G,) advantages.
    Returns:
        (mean, variance) as Python floats.
    Paper: papers/deepseekmath-grpo.md (§5.2.1, the unified gradient coefficient)
    """
    G = group_size
    outcomes = np.array(list(itertools.product((0.0, 1.0), repeat=G)))     # (2**G, G)
    k = outcomes.sum(axis=1)
    prob = p ** k * (1.0 - p) ** (G - k)                                    # 0.0 ** 0 == 1.0
    score = outcomes - p                                                    # d/dtheta log pi(y)
    g = np.array([np.mean(np.asarray(advantage_fn(y.copy()), dtype=np.float64) * s)
                  for y, s in zip(outcomes, score)])
    mean = float(np.sum(prob * g))
    var = float(np.sum(prob * (g - mean) ** 2))
    return mean, var


# --------------------------------------------------------------------------------------
# Exercise 5: the three KL estimators
# --------------------------------------------------------------------------------------

def kl_estimators(logp: torch.Tensor, ref_logp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exercise 5: per-token estimators of KL(pi_theta || pi_ref) from tokens sampled from pi_theta.

    With log_r = ref_logp - logp, the log of r = pi_ref(o_t) / pi_theta(o_t):
        k1 = -log_r                    unbiased, can be negative
        k2 = 0.5 * log_r**2            biased, always >= 0
        k3 = r - 1 - log_r             unbiased, always >= 0 (DeepSeekMath eq. 4)

    Keep every output differentiable with respect to `logp` (do not detach): the tests also check
    what each estimator's GRADIENT does when you put it in the loss. In float32, k3 must stay
    accurate when r is close to 1 (|log r| ~ 1e-4, where k3 ~ 5e-9): exp(x) - 1 loses those digits,
    torch.expm1(x) keeps them.

    Args:
        logp: (...) log pi_theta of the sampled tokens.
        ref_logp: (...) log pi_ref of the same tokens, same shape.
    Returns:
        (k1, k2, k3), each with the shape and dtype of logp.
    Paper: papers/deepseekmath-grpo.md (eq. 4 and eq. 21)
    """
    log_r = ref_logp - logp
    k1 = -log_r
    k2 = 0.5 * log_r ** 2
    k3 = torch.expm1(log_r) - log_r          # r - 1 - log r; expm1 keeps digits when r is close to 1
    return k1, k2, k3


# --------------------------------------------------------------------------------------
# Exercise 6: DAPO's clip-higher, token-level policy loss
# --------------------------------------------------------------------------------------

def dapo_token_loss(logp: torch.Tensor, old_logp: torch.Tensor, advantages: torch.Tensor,
                    mask: torch.Tensor, eps_low: float = 0.2,
                    eps_high: float = 0.28) -> tuple[torch.Tensor, torch.Tensor]:
    """Exercise 6: DAPO's policy loss (DAPO eq. 8, with clip-higher eq. 10 and token-level
    normalization eq. 12).

        ratio_t = exp(logp_t - old_logp_t)
        loss    = -(1 / N) * sum_{valid t} min(ratio_t * A, clip(ratio_t, 1 - eps_low, 1 + eps_high) * A)

    where A is the response's advantage, broadcast over its tokens, and N is the number of valid
    tokens in the WHOLE batch (not a per-response mean). For a single group this is eq. 12 exactly;
    over a batch of groups it is the "dapo" mode of verl and TRL.

    Also return clip_frac: the fraction of valid tokens whose gradient the clip switches off,
    i.e. (ratio > 1 + eps_high and A > 0) or (ratio < 1 - eps_low and A < 0).

    Args:
        logp: (B, T) current log-probs of the sampled tokens (requires grad).
        old_logp: (B, T) log-probs under the policy that generated the rollouts.
        advantages: (B,) one advantage per response.
        mask: (B, T) bool or 0/1. Padding must not change the loss or receive gradient.
    Returns:
        (loss, clip_frac): scalar tensors; clip_frac carries no gradient.
    Paper: papers/dapo.md (eqs. 8, 10, 12)
    """
    m = mask.to(logp.dtype)
    ratio = torch.exp(logp - old_logp)
    adv = advantages.to(logp.dtype).unsqueeze(-1)                         # (B, 1) broadcasts over tokens
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv     # decoupled clip range
    per_token = -torch.minimum(unclipped, clipped)
    n_tokens = m.sum().clamp(min=1.0)                                     # token-level: one N for the batch
    loss = (per_token * m).sum() / n_tokens
    with torch.no_grad():
        off = ((ratio > 1.0 + eps_high) & (adv > 0)) | ((ratio < 1.0 - eps_low) & (adv < 0))
        clip_frac = (off.to(logp.dtype) * m).sum() / n_tokens
    return loss, clip_frac


# --------------------------------------------------------------------------------------
# Exercise 7: DAPO's overlong reward shaping and dynamic-sampling filter
# --------------------------------------------------------------------------------------

def dapo_shape_batch(correct: torch.Tensor, lengths: torch.Tensor, group_size: int,
                     max_len: int, cache_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exercise 7: DAPO's reward with soft overlong punishment, and the dynamic-sampling keep mask.

    Reward (DAPO eq. 7 plus eq. 13): R = +1 if correct else -1, plus R_length(|y|) where
        R_length = 0                                       if |y| <= max_len - cache_len
                 = ((max_len - cache_len) - |y|) / cache_len if max_len - cache_len < |y| <= max_len
                 = -1                                      if |y| > max_len
    Dynamic sampling (eq. 11): keep a prompt's group only if 0 < (#correct in the group) < G.
    The filter looks at correctness, not at the shaped reward.

    Args:
        correct: (B,) bool, whether each response's answer is right.
        lengths: (B,) int, response lengths in tokens.
        group_size: G; B must be a multiple of G.
        max_len: L_max, the hard generation limit (DAPO uses 20,480).
        cache_len: L_cache, the soft-punishment interval (DAPO uses 4,096), 0 < cache_len < max_len.
    Returns:
        (rewards, keep): (B,) float32 shaped rewards and (B,) bool, True for every response of a kept group.
    Raises:
        ValueError if B % G != 0 or cache_len is out of range.
    Paper: papers/dapo.md (eqs. 11 and 13)
    """
    G = group_size
    if correct.numel() % G != 0 or not 0 < cache_len < max_len:
        raise ValueError("need B divisible by group_size and 0 < cache_len < max_len")
    base = torch.where(correct.bool(), 1.0, -1.0)
    soft_start = max_len - cache_len
    L = lengths.to(torch.float32)
    penalty = torch.where(lengths > soft_start, (soft_start - L) / cache_len, torch.zeros_like(L))
    penalty = torch.where(lengths > max_len, torch.full_like(L, -1.0), penalty)
    n_correct = correct.bool().reshape(-1, G).sum(dim=1)
    keep = ((n_correct > 0) & (n_correct < G)).repeat_interleave(G)   # one decision per group, per response
    return (base + penalty).to(torch.float32), keep


# --------------------------------------------------------------------------------------
# Exercise 8: high-entropy "forking token" mask
# --------------------------------------------------------------------------------------

def high_entropy_mask(logits: torch.Tensor, mask: torch.Tensor,
                      top_frac: float = 0.2) -> tuple[torch.Tensor, torch.Tensor]:
    """Exercise 8: keep the policy gradient only on the highest-entropy tokens (Wang et al. 2025,
    "Beyond the 80/20 rule"; TRL's top_entropy_quantile).

    Entropy per position: H = -sum_v p_v log p_v with p = softmax(logits). Compute it stably: logits
    may be as large as 1e4, and may contain -inf (tokens a sampler masked out), which must count as
    p = 0 and add nothing.
    Threshold: tau = torch.quantile(H over VALID tokens of the whole batch, 1 - top_frac) (the default
    linear interpolation). Select valid tokens with H >= tau. Padding is never selected, and the
    quantile is batch-wide, not per row. If there are no valid tokens, select nothing.

    Args:
        logits: (B, T, V) next-token logits at each response position.
        mask: (B, T) bool or 0/1.
        top_frac: fraction of valid tokens to keep, in (0, 1].
    Returns:
        (selected, entropy): (B, T) bool and (B, T) float32 entropy (no gradient).
    Paper: README skim list (Wang et al. 2025, arXiv 2506.01939)
    """
    with torch.no_grad():
        logp = torch.log_softmax(logits.float(), dim=-1)
        p = logp.exp()
        entropy = -torch.where(p > 0, p * logp, torch.zeros_like(p)).sum(dim=-1)   # 0 * -inf counted as 0
        valid = mask.bool()
        if not valid.any():
            return torch.zeros_like(valid), entropy
        tau = torch.quantile(entropy[valid], 1.0 - top_frac)
        return (entropy >= tau) & valid, entropy


# --------------------------------------------------------------------------------------
# Exercise 9 (hard): GRPO end to end on a toy verifiable task
# --------------------------------------------------------------------------------------
# Provided: the task and the policy. Do not change them; the tests rely on them.

TOY_VOCAB = 10      # tokens are the digits 0..9
TOY_LEN = 2         # every response is exactly two digits


def toy_reward(prompts: torch.Tensor, responses: torch.Tensor) -> torch.Tensor:
    """Verifiable reward: 1.0 if the response digits sum to the prompt digit mod 10, else 0.0.

    prompts: (B,) long in [0, 10). responses: (B, TOY_LEN) long. Returns (B,) float32.
    A uniformly random policy succeeds 1 time in 10, whatever its first digit.
    """
    return (responses.sum(dim=1) % TOY_VOCAB == prompts).to(torch.float32)


class ToyPolicy(nn.Module):
    """Tiny autoregressive policy: next-digit logits from the prompt, the position and the previous digit."""

    def __init__(self, hidden: int = 64, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.prompt_emb = nn.Embedding(TOY_VOCAB, hidden)
        self.token_emb = nn.Embedding(TOY_VOCAB + 1, hidden)      # index TOY_VOCAB is "no previous token"
        self.pos_emb = nn.Embedding(TOY_LEN, hidden)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, TOY_VOCAB))
        with torch.no_grad():
            for prm in self.parameters():
                prm.copy_(torch.randn(prm.shape, generator=g) * 0.3)
            self.mlp[2].weight.mul_(0.1)                           # start close to uniform
            self.mlp[2].bias.zero_()

    def forward(self, prompts: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        """prompts: (B,) long; prefix: (B, t) long digits generated so far, 0 <= t < TOY_LEN.
        Returns (B, TOY_VOCAB) logits for digit number t."""
        t = prefix.shape[1]
        prev = prefix[:, -1] if t > 0 else torch.full_like(prompts, TOY_VOCAB)
        pos = torch.full_like(prompts, t)
        h = self.prompt_emb(prompts) + self.token_emb(prev) + self.pos_emb(pos)
        return self.mlp(h)


def grpo_toy_train(policy: ToyPolicy, steps: int = 200, prompts_per_step: int = 16,
                   group_size: int = 8, lr: float = 3e-2, seed: int = 0) -> list[float]:
    """Exercise 9 (hard): train `policy` IN PLACE with on-policy GRPO on the toy task.

    Each step:
      1. Draw `prompts_per_step` prompt digits uniformly, and repeat each one `group_size` times so
         that a prompt's G responses are consecutive (B = prompts_per_step * group_size).
      2. Sample TOY_LEN digits autoregressively from `policy` (torch.multinomial on the softmax), and
         keep each sampled digit's log-prob WITH its graph (on-policy, one update per batch, so the
         PPO ratio is 1 and its gradient is grad log pi).
      3. Score with `toy_reward`; GRPO advantages A = (r - group mean) / (group std + 1e-6)
         (DeepSeekMath §4.1.2), torch.std's default (unbiased) std.
      4. Loss = -mean over all B * TOY_LEN tokens of A * log pi(token); one Adam step (lr = `lr`).
      5. Append the batch's mean reward (a Python float) to the history.
    Use ONE torch.Generator seeded with `seed` for every random draw (prompts and samples), so two
    calls with the same seed and the same initial policy return identical histories.

    Returns:
        list of `steps` floats: mean training reward at each step (about 0.1 at the start).
    Paper: papers/deepseekmath-grpo.md (eq. 3 with one update per batch and beta = 0)
    """
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    G, B = group_size, prompts_per_step * group_size
    history: list[float] = []
    for _ in range(steps):
        prompts = torch.randint(0, TOY_VOCAB, (prompts_per_step,), generator=gen).repeat_interleave(G)
        prefix = torch.empty(B, 0, dtype=torch.long)
        token_logps = []
        for _t in range(TOY_LEN):
            logprobs = F.log_softmax(policy(prompts, prefix), dim=-1)                 # (B, V), keeps the graph
            nxt = torch.multinomial(logprobs.detach().exp(), 1, generator=gen)       # (B, 1)
            token_logps.append(logprobs.gather(1, nxt).squeeze(1))
            prefix = torch.cat([prefix, nxt], dim=1)
        rewards = toy_reward(prompts, prefix)
        r = rewards.view(-1, G)                                                       # (P, G)
        adv = ((r - r.mean(dim=1, keepdim=True)) / (r.std(dim=1, keepdim=True) + 1e-6)).view(-1)
        logp = torch.stack(token_logps, dim=1)                                        # (B, TOY_LEN)
        loss = -(adv.unsqueeze(1) * logp).mean()                                      # token mean = seq mean here
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(rewards.mean().item())
    return history
