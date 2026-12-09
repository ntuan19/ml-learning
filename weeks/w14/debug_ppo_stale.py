"""Debug drill D2: the PPO update loop.

Setting: one rollout batch (states, actions, advantages and the log-probs the
rollout policy assigned to its actions) and K = 10 epochs of minibatch PPO-clip
with eps = 0.2 on a tabular softmax policy, logging clipfrac and approx_kl
(the k3 estimator of KL(pi_old || pi)) every epoch.

Symptom: the logs look perfectly calm: clipfrac stays near 0 and approx_kl below
0.005 in every epoch. Yet when you measure the KL between the policy that
collected the batch and the updated policy, it is about 0.4, more than twenty
times the 0.018 a working update reaches on this batch. The clip is supposed to
stop exactly this, so in a real run more epochs or a higher learning rate would
push the policy far from the data that justified the update. Nothing crashes.
Find the one silent bug and fix it.
Run `python weeks/w14/debug_ppo_stale.py`.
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
        with torch.no_grad():  # log-probs under the current parameters, for this epoch's ratios
            old_logp = policy.log_prob(states, actions)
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
