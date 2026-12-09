# Week 14 · RL foundations

> **Phase 4: Post-training** · ~40 h · [← Week 13](../w13/README.md) · [Week 15 →](../w15/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w14`

> 💡 **Big idea:** Reinforcement learning is supervised learning in which you have to collect your own data, and the data changes every time you improve. Behavior cloning breaks because the learner wanders off the expert's data. Policy gradients fix the "what to imitate" problem by weighting each action's log-probability with how much better it turned out than expected. PPO keeps every update inside a small trust region, so the data you just collected still describes the policy you are training. It is like a coach who only gives feedback on the moves you actually made, and only asks you to change a little at a time. Next week, the "moves" are tokens.

🎯 **By Sunday you can:**
1. Derive the policy gradient theorem from trajectories and from the Bellman equation, prove that a baseline adds no bias, and find the variance-optimal baseline on a bandit you can check by hand.
2. Derive GAE from k-step advantage estimators, and implement it for a (T, N) rollout with separate termination and truncation. The implementation must pass the 7 `gae` tests, including the explicit-sum reference.
3. Explain every term of PPO's loss and its logged statistics (`clipfrac`, the k3 `approx_kl`, `explained_variance`), and find both PPO bugs in the debug drills from their symptoms alone.
4. Land LunarLander-v3 with your own PPO: mean greedy return ≥ 200 over 100 held-out episodes after ≤ 1M environment steps, with three seeds and three ablations logged.
5. Pass the CS285 Spring 2026 HW1 thresholds (MSE chunking policy ≥ 0.5, flow matching ≥ 0.7) and HW2 Experiments 1–3 (CartPole 200, HalfCheetah with baseline > 300, LunarLander with GAE > 150).
6. Map PPO onto token-level RL for language models (state, action, KL-shaped reward, γ = 1, masked GAE) and say exactly what GRPO removes.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 45-minute time-box or its free alternative) | 6.5 |
| 📖 Reading + 📄 papers + 📝 notes | 3.5 |
| 🎓 Assignment + 🛠 Build (HW1 5 h, HW2 8 h, build 9 h) | 22 |
| 🧪 Exercises + debug drills | 4 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

This is an assignment-heavy week (spec budget 6 / 4 / 22 / 4 / 2 / 2). Half an hour moves from reading to lectures because the 🏢 talk sits in the lecture block. To fit 40 h, Sutton and Barto, Spinning Up and HW2 Experiment 4 moved to 🔥 Stretch. The notes cover the same derivations.

## 📺 Watch

All lectures are from [CS285 Fall 2023](https://www.youtube.com/playlist?list=PL_iWQOsE6TfVYGEGiAOMaOzzv41Jfm_Ps) (Sergey Levine) 🆓, which is posted in short parts with real running times. The [Spring 2026 recordings](https://www.youtube.com/playlist?list=PLKq1TCpsv3Y4) are full-length class streams; use them for Lecture 14 below.

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | Lecture 2, Imitation Learning | [Part 1](https://www.youtube.com/watch?v=tbLaFtYpWWU) (24:48), [Part 2](https://www.youtube.com/watch?v=YivJ9KDjn-o) (23:06), [Part 4](https://www.youtube.com/watch?v=kLuJK6wDmEM) (8:32, the εT² analysis). Parts 3 and 5 are 🔥 | 0.95 h |
| | Lecture 4, Introduction to RL | [Parts 1–6](https://www.youtube.com/watch?v=jds0Wh9jTvE), 61 min: MDPs, the RL objective, value functions, the algorithm families | 1 h |
| ⭐ | Lecture 5, Policy Gradients | [Parts 1–6](https://www.youtube.com/watch?v=GKoKNYaBvM0), 79 min: REINFORCE, causality, baselines, off-policy PG, implementation | 1.3 h |
| ⭐ | Lecture 6, Actor-Critic | [Parts 1–5](https://www.youtube.com/watch?v=wr00ef_TY6Q), 81 min: fitted V, discount, n-step and GAE | 1.35 h |
| ⭐ | Lecture 9, Advanced Policy Gradients | [Parts 1–4](https://www.youtube.com/watch?v=ySenCHPsKJU), 67 min: policy gradient as policy iteration, bounding the distribution change, natural gradient, TRPO | 1.15 h |
| | 🏢 *Reinforcement Learning by Xiang He* (see [🏢 Internal](#-internal)). **Free alternative:** Spring 2026 [Lecture 14, RL with Sequences & LLMs](https://www.youtube.com/watch?v=dlpeF1--e0E), first 45 min | one or the other | 0.75 h |

## 🎓 University assignment

**CS285 (UC Berkeley) Spring 2026: HW1 Imitation Learning (§2–3) and HW2 Policy Gradients (Experiments 1–3).** Handouts: [HW1](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw1.pdf) · [HW2](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw2.pdf) · [Repo](https://github.com/berkeleydeeprlcourse/homework_spring2026) (pinned below) · [Course page](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/)

```bash
git clone https://github.com/berkeleydeeprlcourse/homework_spring2026 ~/ml-assignments/cs285-sp26
cd ~/ml-assignments/cs285-sp26 && git checkout 59e40fc035374fd9b29195a4c3bef02690b515b5
curl -LsSf https://astral.sh/uv/install.sh | sh     # if you don't have uv; each hw has its own uv project
cd hw1 && uv run wandb login && uv run src/hw1_imitation/train.py --help
cd ../hw2 && uv run src/scripts/run.py --env_name CartPole-v0 -n 100 -b 1000 --exp_name cartpole
```

The homeworks ship no unit tests. They are graded from WandB logs against the numeric bars in the handouts, so those bars are your gate.
- **HW1 §2, action chunking with an MSE loss (2 h).** Fill in `MSEPolicy` in `src/hw1_imitation/model.py` and the training loop in `train.py`, calling `evaluate_policy` periodically. **Bar: reward ≥ 0.5** on Push-T. The dataset downloads on first run.
- **HW1 §3, flow matching (3 h).** Fill in `FlowMatchingPolicy`. **Bar: reward ≥ 0.7.** Compare it with §2 in terms of the "multimodal behavior" failure from Lecture 2.
- **HW2 §3, vanilla policy gradient (3 h).** Fill in the TODOs in `src/agents/pg_agent.py` and `src/networks/policies.py`, then run the eight CartPole commands of Experiment 1 (with and without `-rtg`, `-na`, and small and large batch). **Bar: the best configs reach 200.** Exercise 1 is the same reward-to-go as the handout's eq. (11).
- **HW2 §4, a neural-network baseline (2.5 h).** Experiment 2 on HalfCheetah-v4, with and without `--use_baseline`. **Bar: average return > 300 at the end with the baseline** (2–3 seeds at most). Also run the reduced `-bgs` or `-blr` variant.
- **HW2 §5, GAE (2.5 h).** Experiment 3 on LunarLander-v2 with λ ∈ {0, 0.95, 0.98, 0.99, 1}. **Bar: the best run exceeds 150 at least once.** Your answers to "what do λ = 0 and λ = 1 correspond to" are eqs. (17)–(18) of the GAE paper.

HW2 pins `gym[classic_control,mujoco,box2d]==0.25.2` and `numpy<2`. Let `uv run` keep it in its own environment, and don't install it into `~/ml-env`. If `box2d-py` fails to build, the README's fix is `brew install swig cmake`. Each HW2 run takes from seconds to ten minutes on a laptop CPU (handout §1).

**Honor code:** the CS185/285 Spring 2026 [syllabus](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/syllabus#collaboration) says "All homeworks should be done individually." If you are not enrolled, treat these as self-study: don't post your solutions or logs publicly, so the assignments stay usable for Berkeley students.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 1.5 h |
| ⭐ | [papers/ppo.md](../../papers/ppo.md) with the PPO paper | the reading map (§2–5, Table 1, Fig. 2) | 1 h |
| ⭐ | [papers/gae.md](../../papers/gae.md) with the GAE paper | the reading map (§2–4, Figs. 2–3) | 0.75 h |
| | DAgger skim card (below) | Algorithm 3.1, Theorems 2.1 and 3.2 | 0.25 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Proximal Policy Optimization Algorithms (Schulman et al., 2017) | deep | [papers/ppo.md](../../papers/ppo.md) | `exercises.py` #6 (and #3, #7) |
| High-Dimensional Continuous Control Using Generalized Advantage Estimation (Schulman et al., 2015/ICLR 2016) | deep | [papers/gae.md](../../papers/gae.md) | `exercises.py` #5 (and #1, #10) |
| A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (Ross, Gordon and Bagnell, 2011) | skim | card below | `exercises.py` #8 |

**Skim card: DAgger (Ross, Gordon and Bagnell, AISTATS 2011).**
- *What:* Dataset Aggregation. Run the current learner, have the expert label the states it visits, add those labels to everything collected so far, and retrain.
- *Why:* behavior cloning trains on the expert's state distribution but is tested on its own, so its mistakes compound.
- *Key result:* supervised imitation can incur up to T²ε cost (Theorem 2.1), while DAgger finds a policy with J(π̂) ≤ J(π*) + uTε_N + O(1) (Theorem 3.2). That is linear in the horizon, via a reduction to no-regret online learning.
- *Look at:* Algorithm 3.1 (with β_i = 1[i = 1], the variant Exercise 8 implements) and the Super Tux Kart and Super Mario Bros. results in §5.
- [arXiv:1011.0686](https://arxiv.org/abs/1011.0686)

Questions:
- Q1: Why does DAgger need an expert that can be *queried* in states of the learner's choosing, and why does that rule out learning from a fixed set of human driving logs?
- Q2: In Exercise 8, why must the dataset be aggregated rather than replaced by the latest iteration's labels? What would the learner forget?

<details><summary>Skim card answers</summary>

- A1: The labels must come from the states the learner itself visits. Only an expert that can act in arbitrary states (a simulator's planner, a scripted controller, a teacher model) can supply them. Fixed logs cover only the expert's own distribution, which is exactly what behavior cloning already has.
- A2: Each iteration's rollouts visit only the states the current learner reaches. Replace the data and the next learner loses the labels for states it no longer visits. It then drifts back into them with no data, and the cycle repeats. Aggregating is the "follow the leader" step that makes the no-regret argument work. The test `test_dagger_learner_matches_expert_on_every_state_it_ever_visited` catches the replace bug.

</details>

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [*Reinforcement Learning by Xiang He*](https://broadcast.amazon.com/videos/1706977) 🏢 | One talk from REINFORCE (with leave-one-out baselines) through advantage actor-critic and TRPO's performance-difference equation to PPO with GAE, then GRPO. Watch it after Lecture 9, as a recap that ends where Week 15 begins. Length estimated from the transcript; Broadcast shows no running time in the transcript view. | 0.75 h (in 📺) |
| [*MLU: Reinforcement Learning (RL) – Lecture 4*](https://broadcast.amazon.com/videos/606835) 🏢 | MLU's deep-RL lecture: policy gradients, actor-critic and a practical PPO walk-through with a Gaussian policy for continuous actions. Optional, from 🔥 time. | ~2.75 h (estimated from the transcript) |
| [*PPO and GRPO Overview*](https://broadcast.amazon.com/videos/1443507) 🏢 | A discussion of the four models in RLHF-PPO (policy, reward model, critic, frozen reference "anchor"), how the critic is initialized, and GRPO. Good preparation for Week 15. Optional, from 🔥 time. | ~1.1 h (estimated from the transcript) |

## 🔍 Code reading

**[vwxyzjn/cleanrl `cleanrl/ppo.py`](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo.py)** (pinned to fe8d8a0; the file last changed in November 2023 and targets `gymnasium==0.29.1`). It is the single-file PPO most people learn from, and it is very close to your build. Answer before checking [notes.md](notes.md#code-reading-answers):
1. Lines 205–206 and 224–230: CleanRL folds `terminations` and `truncations` into one `next_done`. What does that do to the advantage at a time-limit cut, and which of your exercises would fail if you did the same?
2. Line 195 stores `dones[step] = next_done` *before* the step, and line 227 uses `dones[t + 1]` for step t. Why is t + 1 the right index?
3. Lines 265–267 compute `torch.max(-A·ratio, -A·clamp(ratio)).mean()`. Show that this is −L^CLIP of PPO eq. (7).
4. Lines 256–257 log `old_approx_kl` and `approx_kl`. Which estimators are they (k1, k2, k3), which KL do they estimate, and which can be negative?
5. Lines 271–280 clip the value loss with the policy's `clip_coef`. In what units is that bound, and why is it questionable for LunarLander with γ = 0.999? (Bonus: when is the `target_kl` early stop on line 292 actually checked?)

## 🧪 Exercises

Run: `pytest weeks/w14 -q` (60 tests, about 5 s) · `python check.py weeks/w14` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `discounted_returns` | `exercises.py` | reward-to-go with episode boundaries and bootstrapping (notes §2, HW2 eq. 11) |
| 2 | `categorical_log_prob_entropy` | `exercises.py` | stable log-probs and entropy with masked (−∞) logits, finite gradients (notes §3) |
| 3 | `kl_estimators` | `exercises.py` | k1, k2, k3 from samples; unbiasedness, sign, float32 accuracy (notes §7) |
| 4 | `policy_evaluation` | `exercises.py` | exact V^π and Q^π with one linear solve (notes §4) |
| 5 | `gae` | `exercises.py` | GAE eq. 16 with termination vs truncation ([papers/gae.md](../../papers/gae.md)) |
| 6 | `ppo_clip_loss` | `exercises.py` | PPO eq. 7 with mask, detached old log-probs, `clipfrac` and `approx_kl` ([papers/ppo.md](../../papers/ppo.md)) |
| 7 | `clipped_value_loss` | `exercises.py` | the PPO2/CleanRL value clipping and its pessimistic max |
| 8 | `dagger` | `exercises.py` | DAgger with a tabular learner on a windy lane where behavior cloning drifts off (notes §1) |
| 9 | `exact_policy_gradient` | `exercises.py` | ∂J/∂θ = d(s)π(a\|s)A(s, a), checked against autograd and finite differences (notes §5) |
| 10 | `token_level_advantages` | `exercises.py` | the RLHF-PPO per-token reward, masked GAE and whitening (notes §9) |
| D1 | 🐛 Gaussian policy gradient: the reward drifts down and the loss sits near 1e-5 | `debug_gaussian_pg.py` | find and fix the silent bug |
| D2 | 🐛 PPO update: `clipfrac` ≈ 0.03 and `approx_kl` < 0.005, yet the policy moved far | `debug_ppo_stale.py` | find and fix the silent bug |

## 🛠 Build: PPO from scratch on LunarLander-v3

Fill in GAE, the PPO loss, the termination/truncation bookkeeping and the minibatch loop in `build/starter.py`, train with the rl-baselines3-zoo hyperparameters, and run three seeds and three ablations (no clip, no advantage normalization, timeouts treated as crashes). **Target:** mean greedy return ≥ 200 over 100 held-out episodes with ≤ 1,000,000 training steps, measured by `python weeks/w14/build/evaluate.py`. The number is cited, not invented: Gymnasium's solved threshold, and SB3-zoo's PPO at 242.1 ± 31.8 after 1M steps. **Compute:** CPU only, $0, minutes per run. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (30 min):** delete your `gae` and `ppo_clip_loss`, rewrite both from blank functions, then run `pytest weeks/w14 -k "gae or ppo_clip"` (14 tests). Get termination vs truncation and the masked statistics right on the first run.
- **Whiteboard (45 min, out loud):** derive the policy gradient theorem with reward-to-go and a baseline, then the performance difference lemma. Explain how it leads to PPO's surrogate and why the clip takes a min.
- **System design (45 min):** design an RL post-training pipeline that raises a 7B code model's pass@1 on problems with unit tests, on 64 GPUs for two weeks. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline).

## 🆕 State of the art (December 2026)

- **TRL removes `PPOTrainer`**: v1.13.0 deletes `PPOTrainer`, `PPOConfig` and the value-head model classes (unmaintained, near-zero recorded usage), leaving the GRPO-family trainers. Classic RLHF-PPO now lives in research code and frameworks, not the most popular library. Source: https://github.com/huggingface/trl/releases/tag/v1.13.0 (verified 2026-12-08)
- **BPCO, critics that work for LLM RL**: one response per prompt with a critic matches or beats group-based baselines on math reasoning from 1.5B to 30B-A3B. The recipe: DPPO clipping, values bounded to the reward range, Monte Carlo value targets, no advantage normalization, length-adaptive GAE λ(L) = 1 − 1/(αL). Source: https://arxiv.org/abs/2608.23566 (verified 2026-12-08)
- **PACT, a definition of token-level credit**: three regularity conditions uniquely determine token-level credit. The paper shows that GAE's intermediate critic errors can be as large as the credit itself, and proposes an actor-then-critic update order. Source: https://arxiv.org/abs/2609.26355 (verified 2026-12-08)
- **rl-triton, GAE as a parallel scan**: Triton kernels that solve GAE, TD(λ), V-trace and Retrace as one associative scan in O(log T) steps, with explicit termination and truncation handling. 1.6–5.7× over a `torch.compile` baseline with thousands of environments. Source: https://arxiv.org/abs/2608.17641 (verified 2026-12-08)
- **Gymnasium 1.4.0**: the environment checkers now verify that `reset` and `step` return distinct observation and info objects each step, "preventing buffers being silently overwritten in replay/rollout buffers". The release also adds `max_concurrency` to `AsyncVectorEnv`. Source: https://github.com/Farama-Foundation/Gymnasium/releases/tag/v1.4.0 (verified 2026-12-08)

## 🔥 Stretch

- **Moved here to fit 40 h:**
  - CS285 HW2 Experiment 4 (InvertedPendulum: reach 1,000 within 100k steps by tuning; 2–3 h);
  - Lecture 2 Parts [3](https://www.youtube.com/watch?v=ppN5ORNrMos) (32 min) and [5](https://www.youtube.com/watch?v=awfrsjYnJmw) (9 min);
  - [Spinning Up Part 3: Intro to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) and its [PPO page](https://spinningup.openai.com/en/latest/algorithms/ppo.html);
  - [Sutton and Barto, 2nd ed.](http://incompleteideas.net/book/the-book-2nd.html), §3.5 Policies and Value Functions, §12.1 The λ-return, and §13.1–13.5 (the policy gradient theorem through actor-critic).
- **Toward Week 15:** the "Reinforcement Learning" chapter of Nathan Lambert's [RLHF book](https://rlhfbook.com/c/06-policy-gradients) (PPO, GRPO, GSPO, CISPO, loss-aggregation trade-offs, value-function code), then the full Spring 2026 [Lecture 14](https://www.youtube.com/watch?v=dlpeF1--e0E) (1:40).
- **Implementation details:** [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) (ICLR blog track 2022). Tick off which ones your build already has.
- **Build extensions:** value clipping, adaptive KL, the continuous lander, vectorized envs with `SAME_STEP` autoreset, and a race against SB3 (see [build/BUILD.md](build/BUILD.md#-stretch)).
- **The 🏢 optional talks** listed above.

## 🗓 Day by day

- **Mon (4.5 h):** Lecture 2 Parts 1, 2, 4 (0.95 h) · DAgger skim card (0.25 h) · notes §1 (0.3 h) · HW1 setup and §2 MSE chunking policy (2 h) · Exercises 1, 2 and 8 (1 h)
- **Tue (4.5 h):** Lecture 4 (1 h) · Lecture 5 (1.3 h) · notes §2–5 (0.6 h) · HW1 §3 flow matching (1.6 h)
- **Wed (4.5 h):** Lecture 6 (1.35 h) · HW1 §3, finish and reach the bar (1.4 h) · HW2 §3, implement the PG agent and start Experiment 1 (1.75 h)
- **Thu (4.5 h):** Lecture 9 (1.15 h) · 🏢 Xiang He talk or Spring 2026 Lecture 14 (0.75 h) · notes §6–7 (0.35 h) · PPO paper with [papers/ppo.md](../../papers/ppo.md) (1 h) · HW2 Experiment 1, finish runs and plots (1.25 h)
- **Fri (4.5 h):** GAE paper with [papers/gae.md](../../papers/gae.md) (0.75 h) · Exercises 3–7, 9, 10 and debug drills D1, D2 (3 h) · notes §8–9 (0.25 h) · HW2 Experiment 2, start the HalfCheetah runs (0.5 h)
- **Sat (9 h):** HW2 Experiment 2, finish and plot (2 h) · HW2 Experiment 3, the λ sweep on LunarLander (2.5 h) · Build: TODOs 1–4 and the first full run (4.5 h)
- **Sun (8.5 h):** Build: seeds 2–3, ablations, `evaluate.py`, write-up (4.5 h) · 🔍 Code reading, CleanRL `ppo.py` (2 h) · 🎤 Interview (2 h)

Total: 5 × 4.5 + 9 + 8.5 = 40 h.

## ✅ Gate (all required before Week 15)

- [ ] `python check.py weeks/w14` shows ✅ (60 tests)
- [ ] CS285 HW1: MSE policy reward ≥ 0.5 and flow-matching policy ≥ 0.7. HW2: Experiment 1 best configs reach 200, Experiment 2 baselined HalfCheetah > 300, Experiment 3 best LunarLander run > 150. Logs saved.
- [ ] Build target met (`evaluate.py` prints `build target: PASS`) and logged in your journal with all seeds and ablations
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Derive ∇J = E[Σ_t ∇log π(a_t|s_t)(G_t − b(s_t))] and prove that the baseline adds no bias.
  2. Write GAE's recursion. What are λ = 0 and λ = 1, and what changes at a truncated versus a terminated step?
  3. Sketch L^CLIP against r for Â > 0 and Â < 0. Where is the gradient zero, and why the min?
  4. Why can behavior cloning's cost grow like εT² while DAgger's grows like εT?
  5. Why is k3 = (r − 1) − log r unbiased and nonnegative, and which KL does PPO's `approx_kl` estimate?
  6. Map PPO onto token-level RLHF: state, action, reward, γ, where the KL goes. How does GRPO remove the critic?

## 🆘 Stuck?

- **`box2d-py` fails to install for HW2:** `brew install swig cmake`, then `uv run` again (HW2 README). For the build, `gymnasium[box2d]>=1.2.3` uses the prebuilt `box2d` wheel, so no swig is needed.
- **HW2 and the build fight over `gym` versus `gymnasium`:** keep HW2 in its own `uv` project (old `gym==0.25.2`, `numpy<2`) and the build in `~/ml-env` with Gymnasium 1.x. Never install one into the other's environment.
- **PPO learns, then collapses:** plot `approx_kl` and `clipfrac` per update. A KL above about 0.05 or a `clipfrac` above about 0.3 means steps are too big. Check that the ratio uses the rollout log-probs (D2), that the learning rate anneals, and that you clip the gradient norm.
- **`explained_variance` stays near 0 or negative:** the value targets are wrong. Look for a missing bootstrap at truncations, returns computed after advantage normalization, or a reset observation used as s_{t+1}.
- **`nan` loss with masked logits:** 0·log 0. Clamp the log-probabilities before multiplying (Exercise 2), and never `nan_to_num` the forward pass alone.
- **Agent lands but `evaluate.py` FAILs:** the training return is stochastic, the evaluation greedy. Compare `mean_return_last50` with the evaluation output. A gap of 20–40 points either way is normal: run another seed and report both.
- **A test name to run one exercise:** `pytest weeks/w14 -k gae`, `-k ppo_clip`, `-k token_level`, `-k dagger`, `-k debug_ppo`.
