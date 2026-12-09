"""Debug drill D1: policy gradient with a diagonal Gaussian policy (CS285 HW2 style).

Setting: a one-step continuous-control task. The agent sees s ~ N(0, I) in R^3,
outputs an action a in R^2 from a Gaussian policy N(W_theta s + b, diag(sigma^2)),
and receives r = -||a - W s||^2. REINFORCE with normalized advantages should drive
the mean reward from where it starts (about -12 with seed 0) to about 0 within
150 iterations.

Symptom: the mean reward never improves. It drifts, and on every seed we tried it
ends lower than it started (seed 0: from -12 to -15). The loss is about 1e-5 in
every iteration, where a working version starts near 0.3. Switching advantage
normalization off (train(normalize=False)) makes it learn, but slowly. Nothing
crashes and every shape broadcasts. Find the one silent bug and fix it.
Run `python weeks/w14/debug_gaussian_pg.py`.
"""
import torch
import torch.nn as nn
from torch.distributions import Normal


class GaussianPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.mean = nn.Linear(obs_dim, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def dist(self, obs: torch.Tensor) -> Normal:
        return Normal(self.mean(obs), self.log_std.exp())


def log_prob(policy: GaussianPolicy, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """(B,) log pi(a_i | s_i) of a diagonal Gaussian: the joint density of the action vector."""
    return policy.dist(obs).log_prob(actions).sum()


def pg_loss(policy, obs, actions, rewards, normalize: bool = True) -> torch.Tensor:
    """REINFORCE surrogate for one-step episodes: its gradient is -E[grad log pi * A]."""
    adv = rewards - rewards.mean()
    if normalize:
        adv = adv / (rewards.std() + 1e-8)
    return -(log_prob(policy, obs, actions) * adv).mean()


def make_task(seed: int = 0, obs_dim: int = 3, act_dim: int = 2):
    """One-step task: observe s ~ N(0, I), act a, receive r = -||a - W s||^2."""
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(act_dim, obs_dim, generator=g)

    def reward(obs, actions):
        return -((actions - obs @ W.T) ** 2).sum(-1)

    return W, reward


def train(iters: int = 150, batch: int = 256, lr: float = 0.05, normalize: bool = True, seed: int = 0):
    torch.manual_seed(seed)
    W, reward = make_task(seed)
    policy = GaussianPolicy(W.shape[1], W.shape[0])
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    history = []
    for _ in range(iters):
        obs = torch.randn(batch, W.shape[1])
        with torch.no_grad():
            actions = policy.dist(obs).sample()
            r = reward(obs, actions)
        loss = pg_loss(policy, obs, actions, r, normalize)
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(float(r.mean()))
    return policy, history


if __name__ == "__main__":
    _, hist = train()
    print(f"mean reward: first 10 iters {sum(hist[:10]) / 10:.2f}, last 10 iters {sum(hist[-10:]) / 10:.2f}")
