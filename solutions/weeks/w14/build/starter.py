"""Week 14 build: PPO from scratch on LunarLander-v3 (reference solution).

    python weeks/w14/build/starter.py                          # train; writes weeks/w14/build/out/
    python weeks/w14/build/starter.py --out /tmp/w14 --seed 2  # another seed, another folder
    python weeks/w14/build/starter.py --no-clip                # ablations (see BUILD.md)
    python weeks/w14/build/evaluate.py                         # PASS/FAIL against the target

Needs gymnasium >= 1.2.3 with Box2D:  pip install "gymnasium[box2d]>=1.2.3"
(1.2.3 and later pull the `box2d` wheel, so no swig is needed).

What is given: the config, the network, the environment loop, logging, checkpointing
and the training loop. What you write (marked TODO in the student version): `gae`,
`ppo_loss`, the termination/truncation bookkeeping in `collect_rollout`, and the
minibatch loop in `update`.

The output files are the contract with evaluate.py:
    out/policy.pt   {"actor": state_dict of the actor nn.Sequential, "obs_dim", "act_dim", "hidden", "env_id"}
    out/log.json    {"config": {...}, "env_steps": int, "wall_time_s": float, "iterations": [...]}
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

HERE = Path(__file__).resolve().parent
ENV_ID = "LunarLander-v3"
HIDDEN = 64


@dataclass
class Config:
    # Rollout and optimizer settings: the rl-baselines3-zoo PPO entry for LunarLander-v3
    # (n_envs 16, n_steps 1024, batch_size 64, n_epochs 4, gamma 0.999, gae_lambda 0.98,
    # ent_coef 0.01, 1e6 steps) with SB3's defaults for everything else, plus
    # CleanRL's linear learning-rate annealing.
    total_steps: int = 1_000_000     # environment steps, summed over all parallel envs (the budget)
    num_envs: int = 16
    num_steps: int = 1024            # steps per env per rollout -> 16,384 transitions per update
    gamma: float = 0.999
    gae_lambda: float = 0.98
    lr: float = 3e-4
    anneal_lr: bool = True
    epochs: int = 4
    minibatch_size: int = 64
    clip_eps: float = 0.2            # set to a huge number for the no-clip ablation
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    norm_adv: bool = True
    bootstrap_truncation: bool = True
    seed: int = 1


# ---------------------------------------------------------------------------
# Network (given). evaluate.py rebuilds exactly this actor, so don't change it.
# ---------------------------------------------------------------------------
def mlp(in_dim: int, out_dim: int, out_gain: float) -> nn.Sequential:
    net = nn.Sequential(
        nn.Linear(in_dim, HIDDEN), nn.Tanh(),
        nn.Linear(HIDDEN, HIDDEN), nn.Tanh(),
        nn.Linear(HIDDEN, out_dim),
    )
    for i, layer in enumerate(m for m in net if isinstance(m, nn.Linear)):
        nn.init.orthogonal_(layer.weight, gain=out_gain if i == 2 else np.sqrt(2.0))
        nn.init.zeros_(layer.bias)
    return net


class ActorCritic(nn.Module):
    """Separate actor and critic MLPs (64-64, tanh), as in the PPO paper's MuJoCo setup."""

    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        self.actor = mlp(obs_dim, act_dim, out_gain=0.01)   # near-uniform initial policy
        self.critic = mlp(obs_dim, 1, out_gain=1.0)

    def dist(self, obs: torch.Tensor) -> Categorical:
        return Categorical(logits=self.actor(obs))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


# ---------------------------------------------------------------------------
# TODO 1: generalized advantage estimation (exercises.py #5; GAE paper eq. 16)
# ---------------------------------------------------------------------------
def gae(rewards, values, next_values, terminated, truncated, gamma, lam):
    """All inputs (T, N) tensors. Returns (advantages, returns), both (T, N)."""
    T = rewards.shape[0]
    not_term = 1.0 - terminated.float()
    not_done = 1.0 - (terminated | truncated).float()
    # TD residual: bootstrap from V(s_{t+1}) unless the episode really ended at t.
    deltas = rewards + gamma * not_term * next_values - values
    adv = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(T)):
        # Stop the backward sum at any episode boundary (terminated OR truncated).
        running = deltas[t] + gamma * lam * not_done[t] * running
        adv[t] = running
    return adv, adv + values


# ---------------------------------------------------------------------------
# TODO 2: the PPO loss (exercises.py #6; PPO paper eqs. 7 and 9)
# ---------------------------------------------------------------------------
def ppo_loss(model: ActorCritic, obs, actions, old_logp, advantages, returns, cfg: Config):
    """Returns (total_loss, stats dict of floats) for one minibatch."""
    dist = model.dist(obs)
    new_logp = dist.log_prob(actions)
    log_ratio = new_logp - old_logp
    ratio = log_ratio.exp()
    if cfg.norm_adv:  # per-minibatch normalization, as in SB3 and CleanRL
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    # Pessimistic (min) of the unclipped and clipped surrogates, negated for gradient descent.
    surr1 = ratio * advantages
    surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advantages
    pg_loss = -torch.min(surr1, surr2).mean()
    v_loss = 0.5 * (model.value(obs) - returns).pow(2).mean()
    entropy = dist.entropy().mean()
    loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * entropy
    with torch.no_grad():
        approx_kl = ((ratio - 1.0) - log_ratio).mean()   # k3 estimator of KL(old || new)
        clipfrac = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean()
    stats = {"pg_loss": pg_loss.item(), "v_loss": v_loss.item(), "entropy": entropy.item(),
             "approx_kl": approx_kl.item(), "clipfrac": clipfrac.item()}
    return loss, stats


# ---------------------------------------------------------------------------
# Environments and rollouts
# ---------------------------------------------------------------------------
def default_make_env():
    import gymnasium as gym

    return gym.make(ENV_ID)   # includes the TimeLimit wrapper: truncated=True after 1000 steps


def collect_rollout(envs: list, model: ActorCritic, obs: np.ndarray, cfg: Config, ep_tracker: dict):
    """Run cfg.num_steps steps in every env. Returns (batch dict of (T, N, ...) tensors, next obs).

    The envs are a plain list, stepped one by one and reset by hand when an episode ends,
    so every stored transition (s_t, a_t, r_t, s_{t+1}) is real: s_{t+1} is the true next
    observation even when the episode ended at t, never the first observation of the next one.
    """
    T, N, D = cfg.num_steps, len(envs), obs.shape[1]
    buf = {k: torch.zeros(T, N) for k in ("logp", "values", "rewards")}
    buf["obs"] = torch.zeros(T, N, D)
    buf["actions"] = torch.zeros(T, N, dtype=torch.long)
    buf["terminated"] = torch.zeros(T, N, dtype=torch.bool)
    buf["truncated"] = torch.zeros(T, N, dtype=torch.bool)
    real_next_obs = torch.zeros(T, N, D)
    for t in range(T):
        obs_t = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            dist = model.dist(obs_t)
            action = dist.sample()
            buf["logp"][t] = dist.log_prob(action)
            buf["values"][t] = model.value(obs_t)
        buf["obs"][t], buf["actions"][t] = obs_t, action
        next_obs = np.empty_like(obs)
        for i, env in enumerate(envs):
            o, r, term, trunc, _ = env.step(int(action[i]))
            # (TODO 3 in the starter) Keep terminated and truncated apart, and keep the true
            # next observation: o is the last observation of the episode if it just ended.
            if not cfg.bootstrap_truncation:   # ablation: treat a time limit like a real ending
                term, trunc = term or trunc, False
            trunc = trunc and not term          # at most one flag per step
            buf["rewards"][t, i] = float(r)
            buf["terminated"][t, i], buf["truncated"][t, i] = bool(term), bool(trunc)
            real_next_obs[t, i] = torch.as_tensor(np.asarray(o, dtype=np.float32))  # V(s_{t+1}) uses this
            ep_tracker["ret"][i] += float(r)
            ep_tracker["len"][i] += 1
            if term or trunc:
                ep_tracker["finished"].append((float(ep_tracker["ret"][i]), int(ep_tracker["len"][i]), bool(trunc)))
                ep_tracker["ret"][i], ep_tracker["len"][i] = 0.0, 0
                o, _ = env.reset()
            next_obs[i] = o
        obs = next_obs
    with torch.no_grad():
        buf["next_values"] = model.value(real_next_obs.reshape(-1, D)).reshape(T, N)
    return buf, obs


def update(model: ActorCritic, optimizer, buf: dict, cfg: Config) -> dict:
    adv, ret = gae(buf["rewards"], buf["values"], buf["next_values"],
                   buf["terminated"], buf["truncated"], cfg.gamma, cfg.gae_lambda)
    D = buf["obs"].shape[-1]
    flat = {
        "obs": buf["obs"].reshape(-1, D), "actions": buf["actions"].reshape(-1),
        "logp": buf["logp"].reshape(-1), "adv": adv.reshape(-1), "ret": ret.reshape(-1),
    }
    n = flat["obs"].shape[0]
    history = []
    # (TODO 4 in the starter) K epochs over shuffled minibatches; the ratio always uses
    # flat["logp"], the log-probs stored at rollout time (see debug_ppo_stale.py).
    for _ in range(cfg.epochs):
        perm = torch.randperm(n)
        for start in range(0, n, cfg.minibatch_size):
            idx = perm[start:start + cfg.minibatch_size]
            loss, stats = ppo_loss(model, flat["obs"][idx], flat["actions"][idx], flat["logp"][idx],
                                   flat["adv"][idx], flat["ret"][idx], cfg)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            history.append(stats)
    out = {k: float(np.mean([h[k] for h in history])) for k in history[0]}
    y, v = flat["ret"].numpy(), buf["values"].reshape(-1).numpy()
    out["explained_variance"] = float(1.0 - np.var(y - v) / (np.var(y) + 1e-12))
    return out


# ---------------------------------------------------------------------------
# Training loop (given)
# ---------------------------------------------------------------------------
def train(cfg: Config, out_dir: Path, make_env: Callable | None = None, env_id: str = ENV_ID) -> dict:
    """Train, then write out_dir/policy.pt and out_dir/log.json. Returns the log dict.

    make_env() must return a Gymnasium-style env (reset(seed=...) -> (obs, info) and
    step(a) -> (obs, reward, terminated, truncated, info)). The default builds LunarLander-v3.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    make_env = make_env or default_make_env
    envs = [make_env() for _ in range(cfg.num_envs)]
    obs_dim, act_dim = envs[0].observation_space.shape[0], int(envs[0].action_space.n)
    obs = np.stack([env.reset(seed=cfg.seed * 1000 + i)[0] for i, env in enumerate(envs)]).astype(np.float32)
    model = ActorCritic(obs_dim, act_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    batch = cfg.num_envs * cfg.num_steps
    iterations = cfg.total_steps // batch
    tracker = {"ret": np.zeros(cfg.num_envs), "len": np.zeros(cfg.num_envs, dtype=int), "finished": []}
    log, env_steps, t0 = [], 0, time.time()
    for it in range(1, iterations + 1):
        if cfg.anneal_lr:
            optimizer.param_groups[0]["lr"] = cfg.lr * (1.0 - (it - 1) / iterations)
        buf, obs = collect_rollout(envs, model, obs, cfg, tracker)
        env_steps += batch
        stats = update(model, optimizer, buf, cfg)
        recent = tracker["finished"][-50:]
        stats.update(iteration=it, env_steps=env_steps, wall_time_s=round(time.time() - t0, 1),
                     episodes=len(tracker["finished"]),
                     mean_return_last50=float(np.mean([r for r, _, _ in recent])) if recent else None,
                     truncated_frac_last50=float(np.mean([tr for _, _, tr in recent])) if recent else None)
        log.append(stats)
        print(f"it {it:3d}/{iterations}  steps {env_steps:>8,}  return(last 50) "
              f"{stats['mean_return_last50'] if recent else float('nan'):8.1f}  kl {stats['approx_kl']:.4f}  "
              f"clipfrac {stats['clipfrac']:.3f}  ev {stats['explained_variance']:.2f}  {stats['wall_time_s']:.0f}s",
              flush=True)
    for env in envs:
        env.close()
    torch.save({"actor": model.actor.state_dict(), "obs_dim": obs_dim, "act_dim": act_dim,
                "hidden": HIDDEN, "env_id": env_id}, out_dir / "policy.pt")
    result = {"config": asdict(cfg), "env_steps": env_steps, "wall_time_s": round(time.time() - t0, 1),
              "iterations": log}
    (out_dir / "log.json").write_text(json.dumps(result, indent=1))
    print(f"wrote {out_dir / 'policy.pt'} and {out_dir / 'log.json'}")
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--total-steps", type=int, default=Config.total_steps)
    ap.add_argument("--gae-lambda", type=float, default=Config.gae_lambda)
    ap.add_argument("--no-clip", action="store_true", help="ablation: clip_eps = 1e9")
    ap.add_argument("--no-norm-adv", action="store_true", help="ablation: no advantage normalization")
    ap.add_argument("--no-bootstrap-truncation", action="store_true", help="ablation: time limit = termination")
    args = ap.parse_args(argv)
    cfg = Config(total_steps=args.total_steps, seed=args.seed, gae_lambda=args.gae_lambda,
                 clip_eps=1e9 if args.no_clip else Config.clip_eps, norm_adv=not args.no_norm_adv,
                 bootstrap_truncation=not args.no_bootstrap_truncation)
    train(cfg, args.out)


if __name__ == "__main__":
    main()
