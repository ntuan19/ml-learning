# Build · PPO from scratch on LunarLander-v3

> Week [14](../README.md) · about 9 h · CPU only · $0

## Goal and why it matters

You write the core of Proximal Policy Optimization yourself (GAE, the clipped surrogate, the rollout bookkeeping and the minibatch loop), train it on LunarLander-v3 and land the craft. PPO is the algorithm behind the classic RLHF pipeline (InstructGPT) and the ancestor of GRPO, DAPO and the other critic-free variants you meet in Weeks 15–17. A from-scratch PPO that solves a real control task proves you can make the loop correct, which is harder than it sounds: most PPO bugs don't crash. They make the agent learn slowly, and only the logged statistics give them away.

The lander observes 8 numbers (position, velocity, angle, angular velocity, two leg contacts) and picks one of 4 actions (nothing, left engine, main engine, right engine). An episode ends when it crashes, flies off screen, or comes to rest, and is **truncated** after 1,000 steps (the `TimeLimit` wrapper). Gymnasium's documentation says: "An episode is considered a solution if it scores at least 200 points."

## What you get and what you write

`starter.py` gives you the config, the actor and critic networks, a plain list of environments stepped by hand (no autoreset subtleties), logging, checkpointing and the training loop. You fill in four TODOs:

| TODO | What | Reuse |
|---|---|---|
| 1 | `gae`: advantages and returns over a `(T, N)` rollout with separate `terminated` and `truncated` | `exercises.py` #5 (same contract) |
| 2 | `ppo_loss`: clipped surrogate (PPO eq. 7) + 0.5 · value MSE + entropy bonus (eq. 9), minibatch advantage normalization, and the `approx_kl` (k3) and `clipfrac` statistics | `exercises.py` #2, #3, #6 |
| 3 | rollout bookkeeping in `collect_rollout`: reward, the **true** next observation, `terminated` vs `truncated` | notes §6 and §8 |
| 4 | the minibatch loop in `update`: epochs × shuffled minibatches, gradient clipping, always the rollout log-probs | `debug_ppo_stale.py` |

```bash
cd ~/ml-learning
pip install "gymnasium[box2d]>=1.2.3"        # 1.2.3+ uses the box2d wheel, no swig needed
python weeks/w14/build/starter.py             # writes weeks/w14/build/out/{policy.pt,log.json}
python weeks/w14/build/evaluate.py            # PASS/FAIL
python weeks/w14/build/starter.py --seed 2 --out weeks/w14/build/out_s2
```

The hyperparameters are the [rl-baselines3-zoo entry for LunarLander-v3](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/hyperparams/ppo.yml) (16 envs × 1,024 steps, minibatch 64, 4 epochs, γ = 0.999, λ = 0.98, entropy 0.01, 1M steps) with Stable-Baselines3's defaults for the rest (lr 3e-4, clip 0.2, value coefficient 0.5, gradient norm 0.5, separate 64-64 tanh actor and critic, orthogonal init), plus CleanRL's linear learning-rate decay. One convention differs from SB3: the value loss is CleanRL's 0.5 · MSE, so with the 0.5 coefficient it weighs half as much as in SB3, which uses plain MSE. With separate actor and critic networks this only matters through the shared gradient-norm clip. Don't tune them until your implementation passes. If it fails with these settings, look for a bug first.

## Deliverables

1. `starter.py` with the four TODOs done. Keep the actor layout (two tanh hidden layers): `evaluate.py` rebuilds it from the checkpoint.
2. `out/policy.pt` and `out/log.json` from a passing run (the files `starter.py` writes).
3. An experiment log (your journal, or a notebook) with:
   - three seeds of the default config: learning curves of `mean_return_last50`, `approx_kl`, `clipfrac`, `entropy` and `explained_variance` against `env_steps`;
   - the three ablations below, one seed each, plotted against the default;
   - for every run: the command, the wall time and the `evaluate.py` output.
4. A one-page write-up: what each ablation did and why, with numbers, plus one bug you hit and the statistic that revealed it.

## Target and how it's measured

**Target:** mean greedy return ≥ **200** over **100** evaluation episodes, after at most **1,000,000** training environment steps.

```bash
python weeks/w14/build/evaluate.py --out weeks/w14/build/out     # exit code 0 on PASS
```

`evaluate.py` loads the actor from `policy.pt`, plays 100 episodes with `argmax` actions on the fixed seeds 10,000–10,099 (training never uses them), and reads `env_steps` from `log.json`. Both lines must say PASS. Grade any one seed, but report every seed you ran: picking the best of many seeds without saying so is the cherry-picking the CS285 HW2 handout warns about.

**Where the number comes from (cited, not run here):**
- Gymnasium registers LunarLander-v3 with `reward_threshold=200` and `max_episode_steps=1000` ([v1.4.0 registration](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/__init__.py)), and the [environment page](https://gymnasium.farama.org/environments/box2d/lunar_lander/) defines 200 points as a solution.
- The rl-baselines3-zoo [benchmark table](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/benchmark.md) reports PPO on LunarLander-v2 at **242.1 ± 31.8** after 1M steps (369 evaluation episodes) with these hyperparameters. The table predates v3. v3 resets wind and turbulence on every reset and fixes a nondeterminism bug, and wind is off by default, so the task is the same; the zoo ships the same hyperparameters for v3.
- The Hugging Face Deep RL course, Unit 1, trains SB3's PPO with the same settings for 1M steps on LunarLander-v2 and certifies at mean − std ≥ 200 ([hands-on](https://huggingface.co/learn/deep-rl-course/unit1/hands-on)). Our bar (mean ≥ 200) is a little looser, because you wrote the implementation yourself.

**What was verified locally (2026-12-08):** this course's environment has no Box2D, and this week's authoring rules don't allow installing it, so LunarLander itself wasn't run. Instead:
- The reference `starter.py` solved a NumPy clone of CartPole-v1 (Gymnasium 1.4.0's dynamics, 500-step limit): greedy mean **500.0/500** on 20 held-out episodes for seeds 1, 2 and 3, in 150k steps and about 25 s each (8 envs × 256 steps, 10 epochs, γ = 0.99, λ = 0.95).
- At the LunarLander config, with a stand-in env of the same shapes, PPO's own overhead measured about **1.5 s per iteration** on 2 CPU threads (61 iterations ≈ 1.5 min). Box2D's simulation time comes on top of that and wasn't measured.
- `evaluate.py` was run on stand-in checkpoints. Mean 205 **PASS**es. The near-misses all **FAIL**: mean 195, mean 199.5 (a 50/50 mix of 260 and 139), 1,000,001 training steps, and a wrong action head. A 20-episode run is reported but not graded.

## Compute and cost

CPU only, $0. Each 1M-step run should take minutes, not hours, on a laptop: the PPO overhead above plus 1M Box2D steps. Run seeds one at a time if your machine is shared, with `OMP_NUM_THREADS=2`. All six required runs fit in one evening.

## Ablations (predict first, then measure)

Write your prediction in the log before each run.

| Flag | What changes | What to look at |
|---|---|---|
| `--no-clip` | `clip_eps = 1e9`: the surrogate becomes the unclipped ratio objective of PPO eq. (6) | `approx_kl` per update, return curve stability (PPO Table 1, "No clipping or penalty") |
| `--no-norm-adv` | raw GAE advantages in the loss | the size of `pg_loss` and of the gradient, and learning speed |
| `--no-bootstrap-truncation` | a 1,000-step timeout is recorded as a real termination (CleanRL's `next_done` treats them the same way) | landers that hover until the time limit, and `truncated_frac_last50` |
| `--gae-lambda 0.9` and `--gae-lambda 1.0` | the bias–variance trade-off of GAE (paper §3, eqs. 17–18) | `explained_variance` and how fast the return rises |

## Grading rubric (100 points)

| Points | Criterion |
|---|---|
| 30 | **Correctness.** Your `gae` passes `pytest weeks/w14 -k gae` when pasted into `exercises.py` #5. `ppo_loss` stats are detached and use the rollout log-probs. The truncated/terminated split and the true next observation are handled in `collect_rollout`. |
| 30 | **Target met.** `evaluate.py` prints `build target: PASS` for a run you can reproduce from its `log.json` config and seed. |
| 25 | **Experiment log.** Three seeds plus the ablations, plotted against `env_steps`, each with its command, wall time and evaluation output. |
| 15 | **Write-up.** For each ablation, your prediction, the result with numbers, and the mechanism. One debugging story told through the statistics. |

## 🔥 Stretch

- **Value clipping:** swap the value loss for `clipped_value_loss` (`exercises.py` #7) with ε = 0.2 in return units, and compare. Note that γ = 0.999 makes returns large, so an ε that fits CartPole is far too tight here.
- **Adaptive KL penalty (PPO §4):** replace the clip with β · KL and the halve/double rule for d_targ ∈ {0.003, 0.01, 0.03}. Compare with PPO Table 1.
- **LunarLanderContinuous-v3:** a diagonal Gaussian policy with a state-independent log-std. `debug_gaussian_pg.py` tells you where the `sum(-1)` goes.
- **Vectorized envs:** port the rollout to `gym.vector.SyncVectorEnv(..., autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)`, taking the true last observation from `info["final_obs"]`. Check that you get the same learning curve. Then read the [autoreset note](https://farama.org/Vector-Autoreset-Mode) to see what goes wrong under the default `NEXT_STEP` mode.
- **Against a library:** train `stable_baselines3.PPO("MlpPolicy", "LunarLander-v3", **zoo_hyperparameters)` on the same seeds, then compare wall time and final return.
