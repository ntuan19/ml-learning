"""Grade the Week 14 build: PPO from scratch on LunarLander-v3.

    python weeks/w14/build/evaluate.py                    # reads weeks/w14/build/out/
    python weeks/w14/build/evaluate.py --out DIR          # reads DIR/
    python weeks/w14/build/evaluate.py --episodes 20      # quick look (the target uses 100)

It reads what starter.py writes:
    policy.pt   {"actor": state_dict, "obs_dim": 8, "act_dim": 4, "hidden": 64, "env_id": "LunarLander-v3"}
                for nn.Sequential(Linear(8, 64), Tanh, Linear(64, 64), Tanh, Linear(64, 4))
    log.json    {"env_steps": int, ...}   the number of environment steps used for training

and runs the actor greedily (argmax over the 4 logits) for 100 episodes of
LunarLander-v3 with the fixed seeds 10_000 ... 10_099, which training never uses.

Target (BUILD.md): mean return over the 100 episodes >= 200 (Gymnasium's
reward_threshold for "solved") with at most 1,000,000 training environment steps.
Exit code 0 on PASS, 1 on FAIL. Needs: pip install "gymnasium[box2d]>=1.2.3".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ENV_ID = "LunarLander-v3"
TARGET_RETURN = 200.0
STEP_BUDGET = 1_000_000
EVAL_SEED0 = 10_000


def build_actor(obs_dim: int, act_dim: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, act_dim))


def load_actor(path: Path) -> nn.Sequential:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    missing = [k for k in ("actor", "obs_dim", "act_dim", "hidden") if k not in ckpt]
    if missing:
        raise ValueError(f"policy.pt is missing keys {missing}; save it the way starter.py does")
    if (ckpt["obs_dim"], ckpt["act_dim"]) != (8, 4):
        raise ValueError(f"expected obs_dim 8 and act_dim 4 for {ENV_ID}, got {ckpt['obs_dim']}, {ckpt['act_dim']}")
    actor = build_actor(ckpt["obs_dim"], ckpt["act_dim"], ckpt["hidden"])
    actor.load_state_dict(ckpt["actor"])   # strict: the architecture must match exactly
    return actor.eval()


def make_lunar_lander():
    import gymnasium as gym

    return gym.make(ENV_ID)   # max_episode_steps=1000, reward_threshold=200


def run_episodes(actor: nn.Sequential, episodes: int, make_env=None) -> np.ndarray:
    env = (make_env or make_lunar_lander)()
    returns = []
    for i in range(episodes):
        obs, _ = env.reset(seed=EVAL_SEED0 + i)
        total, done = 0.0, False
        while not done:
            with torch.no_grad():
                action = int(actor(torch.as_tensor(obs, dtype=torch.float32)).argmax())
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = terminated or truncated
        returns.append(total)
    env.close()
    return np.array(returns)


def grade(out: Path, episodes: int, make_env=None) -> bool:
    """Print the report and return True on PASS. make_env is for testing this script only."""
    policy, log = out / "policy.pt", out / "log.json"
    missing = [p.name for p in (policy, log) if not p.exists()]
    if missing:
        print(f"FAIL: missing {', '.join(missing)} in {out}. Run starter.py first.")
        return False
    try:
        actor = load_actor(policy)
    except (ValueError, RuntimeError, KeyError) as err:
        print(f"FAIL: could not load {policy}: {err}")
        return False
    steps = json.loads(log.read_text()).get("env_steps")
    if not isinstance(steps, int):
        print("FAIL: log.json has no integer 'env_steps' (the number of training environment steps)")
        return False

    returns = run_episodes(actor, episodes, make_env)
    mean, std = float(returns.mean()), float(returns.std())
    sem = std / np.sqrt(len(returns))
    solved = float(np.mean(returns >= 200.0))
    ret_ok, steps_ok = mean >= TARGET_RETURN, steps <= STEP_BUDGET
    print(f"{'PASS' if ret_ok else 'FAIL'}  mean greedy return over {episodes} episodes  {mean:8.1f} "
          f"(std {std:.1f}, s.e. {sem:.1f}; target >= {TARGET_RETURN:.0f})")
    print(f"{'PASS' if steps_ok else 'FAIL'}  training environment steps                {steps:>8,} "
          f"(budget <= {STEP_BUDGET:,})")
    print(f"info  episodes with return >= 200: {solved:.0%}   worst {returns.min():.1f}   best {returns.max():.1f}")
    ok = ret_ok and steps_ok
    if episodes < 100:
        print(f"\nbuild target: not graded ({episodes} episodes; the target uses 100)")
        return False
    print(f"\nbuild target: {'PASS' if ok else 'FAIL'}")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "out", help="folder written by starter.py")
    ap.add_argument("--episodes", type=int, default=100)
    args = ap.parse_args(argv)
    return 0 if grade(args.out, args.episodes) else 1


if __name__ == "__main__":
    sys.exit(main())
