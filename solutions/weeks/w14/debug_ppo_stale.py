"""Debug drill D2 (fixed): the PPO update loop.

The bug: at the start of every epoch the loop recomputed `old_logp` from the current
policy ("refresh the log-probs for this epoch"), overwriting the log-probs stored at
rollout time. The ratio then measured the change since the start of the epoch, not
since the rollout, so the clip reset every epoch: K epochs allowed about (1 + eps)^K,
and the logged approx_kl and clipfrac reported that one-epoch change. The ratio must
always be taken against the policy that collected the data, pi_theta_old.
"""
import numpy as np
import torch
import torch.nn as nn


class TabularPolicy(nn.Module):
    """pi(a | s) = softmax(logits[s]): one row of logits per state."""

    def __init__(self, n_states: int, n_actions: int):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(n_states, n_actions))

    def log_prob(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        logp_all = torch.log_softmax(self.logits[states], dim=-1)
        return logp_all.gather(-1, actions[:, None]).squeeze(-1)


def ppo_update(policy, opt, states, actions, advantages, old_logp,
               epochs: int = 10, minibatch: int = 64, clip_eps: float = 0.2, seed: int = 0):
    """K epochs of minibatch PPO-clip on one rollout batch. Returns per-epoch stats."""
    rng = np.random.default_rng(seed)
    n = len(states)
    stats = []
    for _ in range(epochs):
        # FIX: no "refresh" here; old_logp stays the rollout log-probs for all epochs
        clipfracs, kls = [], []
        for idx in np.array_split(rng.permutation(n), max(1, n // minibatch)):
            idx = torch.as_tensor(idx)
            logp = policy.log_prob(states[idx], actions[idx])
            log_ratio = logp - old_logp[idx]
            ratio = log_ratio.exp()
            adv = advantages[idx]
            loss = -torch.minimum(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                clipfracs.append(float(((ratio - 1).abs() > clip_eps).float().mean()))
                kls.append(float((ratio - 1 - log_ratio).mean()))
        stats.append({"clipfrac": float(np.mean(clipfracs)), "approx_kl": float(np.mean(kls))})
    return stats


def make_batch(n: int = 512, n_states: int = 8, n_actions: int = 4, seed: int = 0):
    """A rollout from the uniform policy with fixed, normalized advantages."""
    g = torch.Generator().manual_seed(seed)
    states = torch.randint(n_states, (n,), generator=g)
    actions = torch.randint(n_actions, (n,), generator=g)
    advantages = torch.randn(n, generator=g)
    advantages = (advantages - advantages.mean()) / advantages.std()
    old_logp = torch.full((n,), -float(np.log(n_actions)))
    return states, actions, advantages, old_logp


if __name__ == "__main__":
    states, actions, adv, old_logp = make_batch()
    policy = TabularPolicy(8, 4)
    opt = torch.optim.SGD(policy.parameters(), lr=2.0)
    for e, s in enumerate(ppo_update(policy, opt, states, actions, adv, old_logp)):
        print(f"epoch {e}: clipfrac {s['clipfrac']:.3f}  approx_kl {s['approx_kl']:.4f}")
    with torch.no_grad():
        log_ratio = policy.log_prob(states, actions) - old_logp
        print(f"KL(rollout policy || new policy), measured: {float((log_ratio.exp() - 1 - log_ratio).mean()):.4f}")
