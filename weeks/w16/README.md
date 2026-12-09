# Week 16 · RL for reasoning: GRPO and verifiable rewards

> **Phase 4: Post-training** · ~40 h · [← Week 15](../w15/README.md) · [Week 17 →](../w17/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w16`

> 💡 **Big idea:** For math and code you don't need a reward model, because you can check the answer. Sample a group of answers to each question, grade them with a rule, and push up the ones that beat their siblings and push down the ones that didn't. That is GRPO, and with nothing more than an answer key it taught DeepSeek-R1-Zero to reason at length and check its own work. It's an exam with an answer key, graded on a curve: un-flatterable, but silent about *where* the working went wrong, and useless when everyone gets the same score.

🎯 **By Sunday you can:**
1. Derive GRPO's group-normalized advantage and prove that the group-mean baseline shrinks the expected gradient by $(G-1)/G$ while leave-one-out doesn't, then check both numerically (notes §2, Exercises 3–4).
2. State which of the KL estimators $k_1, k_2, k_3$ are unbiased and derive the gradient each gives as a loss (notes §4, Exercise 5).
3. Explain and implement DAPO's clip-higher, dynamic sampling, token-level loss and overlong shaping, and the Dr. GRPO length-bias fix (notes §5, Exercises 6–7).
4. Compute unbiased pass@k stably for $n = 2{,}000$ and explain why the plug-in estimate is biased (notes §6, Exercise 2).
5. Pass every test in CS336 A5's `tests/test_grpo.py`, and train OLMo-2-0425-1B with GRPO on GSM8K to **≥ 25% mean final validation accuracy over 4 seeds**, each above the zero-shot baseline (`evaluate.py` PASS).
6. Find a group-layout bug and an inverted-KL-ratio bug from their symptoms alone (D1, D2).

## ⏱ Hour budget

Assignment-heavy week (CS336 A5 in full), using the spec's assignment-heavy budget.

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 time-box or its free alternative) | 6 |
| 📖 Reading + 📄 papers + 📝 notes | 4 |
| 🎓 Assignment + 🛠 Build (CS336 A5 code, tests, written problems and `try_your_own` design 13.75 h; dry run, GPU session, grading and write-up 8.25 h) | 22 |
| 🧪 Exercises + debug drills | 4 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [CS336 *Language Modeling from Scratch* (Stanford, Spring 2026)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) 🆓 | [Lecture 16: Post-Training - RLVR](https://www.youtube.com/watch?v=dIFAi87Ws4E) (1:15:51), the lecture that launches A5. Pause at each derivation and redo it with notes §2–3 | 1.5 h |
| ⭐ | [Nathan Lambert, *RLHF Book* course](https://rlhfbook.com/course) ([playlist](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)) 🆓 | [Lecture 5: The Rise of Reasoning Models](https://www.youtube.com/watch?v=o4AB5xHIDdM) (45:20) | 0.75 h |
| ⭐ | same course | [Lecture 3: Understanding Policy Gradient Algorithms for RL on LLMs](https://www.youtube.com/watch?v=K_Sj_-1BUMM) (57:36), second viewing: last week you watched it for PPO; this time follow the REINFORCE, RLOO and GRPO parts with notes §2 open | 1 h |
| | same course | [Conversation: The State of Frontier Post-Training Recipes (with Finbarr Timbers)](https://www.youtube.com/watch?v=sbXEPxIazqY) (56:36) | 1 h |
| | same course | [Lecture 7: On-Policy Distillation & Using Synthetic Data in Post-Training](https://www.youtube.com/watch?v=6nyJ8y8ghsE) (49:41), the other half of R1's recipe (R1 App. F) | 0.75 h |
| | same course | [Lecture 12: How Evaluation Has Evolved with Frontier Model Progress](https://www.youtube.com/watch?v=dFafQmClYq4) (32:11), with notes §6 on pass@k | 0.5 h |
| | same course | [Q&A 2: Mastering the Derivations, Running Algorithms at Home & Notation Gotcha's](https://www.youtube.com/watch?v=gB-bYUECpzE) (14:56) | 0.25 h |
| | 🏢 The Nova 2.0 RL talk (see [🏢 Internal](#-internal)). **Free alternative of the same length:** [Q&A 3: Post-Training Recipe Questions Answered](https://www.youtube.com/watch?v=6StK9ttLNbQ) (13:53) | one or the other | 0.25 h |

## 🎓 University assignment

**CS336 Assignment 5 (Spring 2026, handout v26.0.0): *Alignment and Reasoning RL*, in full** this week: prompting baselines, on-policy GRPO, the GRPO variants, off-policy RL with GSPO, and your own estimator. The model is OLMo-2-0425-1B and the data is GSM8K (shipped in `data/gsm8k/`). [Course](https://cs336.stanford.edu/) · [Repo](https://github.com/stanford-cs336/assignment5-alignment) · [Handout (PDF, pinned)](https://github.com/stanford-cs336/assignment5-alignment/blob/c2734a26308710949fe13226960a1e8cece94b7e/cs336_spring2026_assignment5_alignment.pdf)

```bash
git clone https://github.com/stanford-cs336/assignment5-alignment ~/ml-assignments/cs336-a5   # you may already have it from Week 15
cd ~/ml-assignments/cs336-a5 && git checkout c2734a26308710949fe13226960a1e8cece94b7e
uv sync --no-install-package flash-attn && uv sync   # the repo README's two steps
uv run pytest tests/test_grpo.py                       # gate: every test must pass
```

The tests in `tests/test_grpo.py`: `test_tokenize_prompt_and_output`, `test_get_response_log_probs`, `test_compute_rollout_rewards`, `test_compute_group_normalized_rewards_grpo`, `_drgrpo` and `_maxrl`, `test_compute_policy_gradient_loss_on_policy`, `_off_policy` and `_off_policy_gspo`, `test_aggregate_loss_across_microbatch_sequence` and `_constant`, `test_grpo_train_step_standard_on_policy`, `test_grpo_train_step_variants_on_policy` (grpo_constant, dr_grpo, rft, maxrl) and `test_grpo_train_step_off_policy` (noclip, grpo, gspo). You wire each function into `tests/adapters.py`.

What to do, part by part (handout points in brackets, 90 in total):
- **§3 Prompting (0.75 h + GPU time).** Read §3.1–3.3: vLLM, the three prompts (`question_only`, `r1_zero`, `r1_zero_three_shot_gsm8k`) and the grader `r1_zero_reward_fn` (answer reward only counts with the format, no partial credit; compare your Exercise 1). Problem `prompting_baselines` [5] runs on the GPU box (BUILD.md).
- **§4.1 Deriving on-policy GRPO (1 h).** Read §4.1.1–4.1.8 with notes §2–3. Problem `baseline_calcs` [5]: the variance of the estimator with and without a baseline, which is notes §2.2 and Exercise 4 done on paper.
- **§4.2 Implementing on-policy GRPO (5.5 h).** `tokenize_prompt_and_output` [1], `get_response_log_probs` [1], `compute_rollout_rewards` [1], `compute_group_normalized_rewards_grpo` [1] (Bessel-corrected `torch.std`, `advantage_eps` 1e-6), `compute_policy_gradient_loss_on_policy` [1], `aggregate_loss_across_microbatch_sequence` [0.5], `grpo_train_step_standard_on_policy` [5].
- **§4.3 Experiments.** `grpo_experiments_standard_on_policy` [10] is this week's build target. `grpo_learning_rate` [3] and `grpo_prompt_ablation` [3] are 🔥 (budget; BUILD.md).
- **§5 RL algorithm variants (2.5 h).** Dr. GRPO, rejection fine-tuning and MaxRL: `think_about_length_normalization` [1], `compute_group_normalized_rewards_drgrpo` [0.5], `aggregate_loss_across_microbatch_constant` [0.5], `think_about_rft` [2], `derive_difficulty_reweightings` [6], `think_about_advantage_normalization` [2], `compute_group_normalized_rewards_maxrl` [0.5], `grpo_train_step_variants_on_policy` [2.5] (skip zero-advantage sequences). `grpo_experiments_variants_on_policy` [10] runs reduced (BUILD.md).
- **§6 Off-policy RL (2.5 h).** Importance reweighting, clipping and GSPO: `derive_surrogate_objectives` [2], `compute_policy_gradient_loss_off_policy` [1], `think_about_importance_reweighting` [2], `compute_policy_gradient_loss_off_policy_gspo` [1], `grpo_train_step_off_policy` [2.5]. The experiment `grpo_experiments_off_policy` [10] is 🔥.
- **§7 `try_your_own` [10] (1.5 h).** Design one change to an estimator from §4–6, write down the hypothesis and the experiment, and run it only if budget remains.
- **What isn't public.** The handout's compute path is Modal with a shared volume and a Stanford ID (`modal_utils.py` requires `SUNET_ID`), with experiment budgets in B200-hours. BUILD.md replaces it with one rented 2×B200 node for ~$40, which covers the graded §4.3 experiment and a reduced §5.4.
- **Honor code.** CS336 follows the Stanford Honor Code ([course page](https://cs336.stanford.edu/), "Honor code"): write your own code, and don't look at existing implementations unless the handout says so. Prompting an LLM is allowed for low-level programming or high-level conceptual questions, not for solving the problems, and the course asks you to disable AI autocomplete. The repo ships an `AGENTS.md` that tells coding assistants not to write the assignment's code for you; respect it. As a courtesy to current students, keep your solutions private.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 1.25 h |
| ⭐ | DeepSeekMath (Shao et al. 2024), with the [paper guide](../../papers/deepseekmath-grpo.md) | see 📄 | 0.75 h |
| ⭐ | DeepSeek-R1 (DeepSeek-AI 2025), with the [paper guide](../../papers/deepseek-r1.md) | see 📄 | 0.75 h |
| ⭐ | DAPO (Yu et al. 2025), with the [paper guide](../../papers/dapo.md) | see 📄 | 0.75 h |
| | Skim cards below: Dr. GRPO and GSPO | see 📄 | 0.5 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (2024) | deep | [papers/deepseekmath-grpo.md](../../papers/deepseekmath-grpo.md) | `exercises.py` #9 (and #3, #4, #5) |
| DeepSeek-AI, *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (2025) | deep | [papers/deepseek-r1.md](../../papers/deepseek-r1.md) | #1 |
| Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* (2025) | deep | [papers/dapo.md](../../papers/dapo.md) | #6, #7 |
| Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO, 2025) | skim | card below | #3, #4, #6 |
| Zheng et al., *Group Sequence Policy Optimization* (GSPO, 2025) | skim | card below | A5 §6.3 |

**Skim card: Liu et al., *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO, 2025).** What: a critical look at both halves of R1-Zero, the base models and the RL. Why: it names two biases in GRPO's objective. The *response-level length bias* comes from dividing by $|o_i|$: short correct answers get bigger updates and long wrong answers are penalized less. The *question-level difficulty bias* comes from dividing by the std: too-easy and too-hard questions get more weight. "Dr. GRPO" removes both. Key result: their minimal recipe, Oat-Zero-7B (Qwen2.5-Math-7B, MATH levels 3–5, 27 h on 8×A100), reaches 43.3% on AIME 2024. They also find that "aha" self-reflection already appears in base models, including DeepSeek-V3-Base (§2.3). Look at Fig. 4 and §3.2's code listing, where `mask.sum` becomes a constant generation budget. The corrected objective is an unnumbered display in App. A, after eq. 6. [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
- Q1: Removing the std makes the advantage equal to RLOO's up to what factor?
- Q2: Why does dividing by a constant instead of $|o_i|$ remove the length bias?

**Skim card: Zheng et al., *Group Sequence Policy Optimization* (GSPO, 2025).** What: the Qwen team's replacement for GRPO's per-token importance ratios. Why: the reward is per sequence, but GRPO corrects off-policy samples token by token; the paper argues those token ratios are high-variance noise that can collapse training irreversibly, worst in mixture-of-experts models. "The unit of optimization objective should match the unit of reward." Key result: stabler and more efficient than GRPO on a cold-start Qwen3-30B-A3B, with no need for "Routing Replay" in MoE RL; used for the later Qwen3 models. It clips two orders of magnitude more tokens than GRPO and still learns faster (Fig. 2). Look at eq. 7, the length-normalized sequence ratio $s_i(\theta) = \big(\pi_\theta(y_i\mid x)/\pi_{\theta_{old}}(y_i\mid x)\big)^{1/|y_i|}$, and the clip ranges 3e-4 / 4e-4 against GRPO's 0.2 / 0.27. [arXiv:2507.18071](https://arxiv.org/abs/2507.18071)
- Q1: Why must GSPO's clip range be so much smaller than GRPO's?
- Q2: What does the $1/|y_i|$ exponent buy compared with the raw sequence ratio?

<details><summary>Skim-card answers</summary>

- Dr. GRPO Q1: $G/(G-1)$. $r_i - \bar r$ times $G/(G-1)$ is the leave-one-out advantage (notes §2.2). Q2: with a constant, every token of every response gets the same weight $\hat A_i/C$, whatever its length, so the gradient is a plain (unbiased) REINFORCE sum. With $1/|o_i|$, the weight per token depends on the response's own length, and its sign interacts with the advantage's.
- GSPO Q1: $s_i$ is a geometric mean of token ratios, so per-token changes average out and $s_i$ stays very close to 1; a 0.2 range would almost never bind. Q2: the raw sequence ratio is a product of hundreds or thousands of token ratios and explodes or vanishes with length; the exponent puts all lengths on the same scale and keeps the variance bounded.

</details>

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [Broadcast: *Developing and Optimizing the Nova 2.0 Foundation Models with Reinforcement Learning*](https://broadcast.amazon.com/videos/1805263) 🏢 | How Nova 2.0's RL stage works: verifiable, reward-model and rubric rewards; a length curriculum; asynchronous rollouts from a stale policy and the instability that causes; dropping groups with no correct answer on the fly (this week's dynamic sampling). About 15 min (estimated from the ~2,100-word transcript; Broadcast shows no duration) | inside the 0.25 h time-box, counted in 📺 |
| [Broadcast: *SageMaker Reading Group Feb 21, 2025: DeepSeek V3/R1 (post-training)*](https://broadcast.amazon.com/videos/1443629) 🏢 | Optional: a reading group on V3's post-training and the R1 paper, GRPO against PPO, and distillation. Duration not shown. Listed in the [R1 guide](../../papers/deepseek-r1.md) | 🔥 |

## 🔍 Code reading

**[verl/trainer/ppo/core_algos.py](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/core_algos.py)** (verl v0.10.0, commit `769b3e6`, 3 December 2026; the repo moved from `volcengine/verl` to `verl-project/verl`). DAPO was built on verl, and this one file holds the advantage estimators, the loss aggregation, the clipped policy losses and the KL estimators that this week's exercises implement. Read `compute_grpo_outcome_advantage` (lines 267–331), `compute_rloo_outcome_advantage` (587–636), `agg_loss` (1140–1206), `compute_policy_loss_vanilla` (1285–1382), `compute_policy_loss_gspo` (1551–1625) and `kl_penalty` / `kl_penalty_forward` (2194–2257). Answer before checking [notes.md](notes.md#code-reading-answers):
1. What does `norm_adv_by_std_in_grpo=False` turn the advantage into? What does a prompt with a group of size 1 get, and why is that a trap?
2. Map `agg_loss`'s modes `seq-mean-token-mean`, `token-mean` and `seq-mean-token-sum-norm` to GRPO, DAPO and Dr. GRPO. Why does `token-mean` need the global token count under data parallelism?
3. In `compute_policy_loss_vanilla`, what are `clip_ratio_low` and `clip_ratio_high` for, why clamp the log-ratio to ±20, and what does dual-clip (`clip_ratio_c`) bound that the ordinary clip doesn't?
4. Which `kl_penalty` options are $k_1$, $k_2$ and $k_3$? Why clamp $k_3$ to $[-10, 10]$, and what does the `+` variant (e.g. `k3+`) change in the value and in the gradient?
5. In `compute_policy_loss_gspo`, what are the value and the gradient of the per-token ratio built from `seq_logratio`? Why does GSPO need such a small clip range?

## 🧪 Exercises

Run: `pytest weeks/w16 -q` (tests) · `python check.py weeks/w16` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `gsm8k_reward` | `exercises.py` | A strict R1-Zero format + answer reward: exact fractions, no answer stuffing, never hangs (R1 eq. 4; notes §1) |
| 2 | `pass_at_k` | `exercises.py` | Unbiased pass@k in product form, vectorized, exact 1.0 when $n-c<k$ (Codex §2.1; notes §6) |
| 3 | `rloo_advantages` | `exercises.py` | Leave-one-out baseline $= \frac{G}{G-1}(r - \bar r)$, consecutive groups (notes §2.2) |
| 4 | `estimator_moments` | `exercises.py` | Exact mean and variance by enumeration: no baseline, group mean ($(G-1)/G$ bias), RLOO (DeepSeekMath §5.2.1; notes §2.2) |
| 5 | `kl_estimators` | `exercises.py` | $k_1, k_2, k_3$, their expectations and their gradients as losses; `expm1` near ratio 1 (DeepSeekMath eqs. 4, 21; notes §4) |
| 6 | `dapo_token_loss` | `exercises.py` | Clip-higher, token-level normalization, clip fraction, inert padding (DAPO eqs. 8, 10, 12; notes §5.1–5.2) |
| 7 | `dapo_shape_batch` | `exercises.py` | Soft overlong punishment and the dynamic-sampling keep mask (DAPO eqs. 7, 11, 13; notes §5.3–5.4) |
| 8 | `high_entropy_mask` | `exercises.py` | Stable entropy with $-\infty$ logits; batch-wide top-20% "forking token" mask (notes §7) |
| 9 | `grpo_toy_train` | `exercises.py` | Hard: on-policy GRPO end to end on a toy verifiable task, reproducible, reaching ≥ 0.7 reward (DeepSeekMath eq. 3; notes §3) |
| D1 | 🐛 GRPO trains slowly; always-solved prompts still get large advantages | `debug_group_order.py` | find and fix the silent bug |
| D2 | 🐛 Logged KL climbs several times faster than the exact KL and pushes hardest on the policy's favourite tokens | `debug_kl_penalty.py` | find and fix the silent bug |

## 🛠 Build: GRPO on GSM8K with OLMo-2-0425-1B (CS336 A5 §4.3) 💲

Write and test all of A5 on your laptop, then rent one 2×B200 node for 2.5 hours. Run the zero-shot baselines, a 50-step sanity run, four 200-step GRPO seeds and a reduced variant study (Dr. GRPO and MaxRL), then copy the logs off and terminate. **Target:** mean final validation accuracy **≥ 25%** over 4 seeds on ≥ 1,024 GSM8K validation examples (the handout's §4.3 deliverable), with every seed above the zero-shot `r1_zero` baseline, measured by `python weeks/w16/build/evaluate.py runs/*.jsonl`. **Compute:** 💲 [Lambda](https://lambda.com/pricing) 2×B200 at $15.78/h × 2.5 h = **$39.45**; everything else is free on CPU. Full handout, shutdown checklist and rubric: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (25 min):** GRPO end to end. Delete your `grpo_toy_train`, rewrite it from the blank function, then run `pytest weeks/w16 -k grpo_toy`.
- **Timed coding (20 min):** the DAPO loss and the KL estimators. Same drill with `dapo_token_loss` and `kl_estimators`: `pytest weeks/w16 -k "dapo_clip or dapo_token or dapo_padding or kl_estimator or k3_gradient"`.
- **System design (45 min):** "A 7B instruction-tuned model writes SQL for an analytics warehouse. You have 40,000 questions with reference queries and a read-only replica. Design an RL pipeline that improves execution accuracy, and say how you'll know it worked." Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline).
- **Review (30 min):** check your design against the outline, then derive the $(G-1)/G$ bias of the group-mean baseline and the $k_3$ gradient out loud in under five minutes each.

## 🆕 State of the art (December 2026)

- **verl v0.10.0 ships train–inference mismatch tooling**: the framework DAPO was built on now has raw log-prob mismatch metrics, an opt-in batch-invariant actor forward for zero-difference train/rollout alignment, score centering for bypass-mode REINFORCE, and stricter $k_1$/$k_3$ validation. Per-token NVFP4 quantization-aware training cut the rollout-correction $k_3$ KL on Qwen3-30B-A3B from 0.060 to 0.0033. Notes §8's "train and inference engines disagree" is now a first-class metric. Source: https://github.com/verl-project/verl/releases/tag/v0.10.0 (verified 2026-12-08)
- **Bitwise-exact training in production RL**: MiniMax's Forge V2.0 post describes RL for MiniMax M4 at 3T parameters on 10,000 accelerators, using CISPO (a clipped, stop-gradient importance weight normalized over all tokens in the group, as in DAPO eq. 12) with semi-asynchronous rollouts. Training is aligned bitwise with inference while keeping 95.64% of unaligned throughput. Source: https://huggingface.co/blog/MiniMaxAI/forge-v2 (verified 2026-12-08)
- **Small RLVR runs need many seeds**: 30 Countdown runs (10 seeds each of PPO, GRPO and DAPO-style training on Qwen2.5-1.5B-Instruct) reach 36.9–40.4% mean accuracy, but runs of the same method differ by up to 52 points, and 22 of 30 checkpoints solve fewer MATH-500 problems within 64 attempts than the base model. That is why the build needs 4 seeds and why BUILD.md's stretch asks for a pass@k curve. Source: https://arxiv.org/abs/2612.04560 (verified 2026-12-08)
- **Rollouts allocated by contrast, in tokens**: CARAT targets the compute wasted on all-right and all-wrong groups (the problem dynamic sampling solves by resampling). It budgets in generated tokens, since failing traces are often 2–3× longer, and uses the within-group contrast $k(n-k)/n$. It reports +5.0 to +6.1 average points over GRPO across 1.5B–7B models and reaches GRPO's accuracy 2.4–3.0× faster. Source: https://arxiv.org/abs/2612.05757 (verified 2026-12-08)
- **MoE routing flips silence the wrong tokens**: across 15 MoE GRPO runs, train–inference mismatch entering the clipped ratio makes PPO clipping silence high-entropy, positive-advantage tokens about 2:1 more than negative ones. BF16 routing flips (40.4% to 95.8% depending on the model) explain about 70% of it and drop to 0 with an integer-exact reference. This is a concrete mechanism behind GSPO's MoE argument. Source: https://arxiv.org/abs/2612.02954 (verified 2026-12-08)

## 🔥 Stretch

- The rest of A5's experiments at full scale (`grpo_learning_rate`, `grpo_prompt_ablation`, all §5.4 variants × 4 seeds, §6.4 off-policy, `try_your_own`): about $165 more at BUILD.md's price.
- RLHF Book [ch. 6 Reinforcement Learning](https://rlhfbook.com/c/06-policy-gradients): "GRPO", "GSPO", "CISPO", "Loss Aggregation Tradeoffs", "Asynchronous RL Systems", "Truncated Importance Sampling", "Example: GRPO"; and [ch. 7 Reasoning and Inference-Time Scaling](https://rlhfbook.com/c/07-reasoning).
- Yue et al., [*Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*](https://arxiv.org/abs/2504.13837) (2025) and its counterpoint ProRL, [*Prolonged Reinforcement Learning Expands Reasoning Boundaries in LLMs*](https://arxiv.org/abs/2505.24864) (2025). Then run the pass@k stretch in BUILD.md.
- Wang et al., [*Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective RL for LLM Reasoning*](https://arxiv.org/abs/2506.01939) (2025), the paper behind Exercise 8; and [*Reinforcement Learning for Reasoning in LLMs with One Training Example*](https://arxiv.org/abs/2504.20571) (2025).
- MiniMax-M1, [arXiv:2506.13585](https://arxiv.org/abs/2506.13585) (2025): CISPO. Implement it as a fourth `importance_reweighting_method` in your A5 code and compare with GSPO.
- *Beyond Chance: Measuring and Reducing Within-Task Forgetting in RLVR*, [arXiv:2612.11064](https://arxiv.org/abs/2612.11064) (December 2026): log per-question correctness across validation passes in your build and count how many questions are solved and then forgotten.

## 🗓 Day by day

- **Mon (4.5 h):** notes §0–3 (0.5) · CS336 Lecture 16 (1.5) · DeepSeekMath with the guide (0.75) · A5: clone, `uv sync`, read handout §1–3 (0.75) · Exercises 1–3 (1)
- **Tue (4.5 h):** RLHF course Lecture 3, second viewing (1) · notes §4 (0.25) · Exercises 4–5 (1) · A5 §4.1 and `baseline_calcs` (1) · A5 §4.2.1 `tokenize_prompt_and_output`, `get_response_log_probs` (1.25)
- **Wed (4.5 h):** RLHF course Lecture 5 (0.75) · notes §5–6 (0.25) · DAPO with the guide (0.75) · Exercises 6–7 (1) · A5 §4.2.3 components until their tests pass (1.75)
- **Thu (4.5 h):** Finbarr Timbers conversation (1) · DeepSeek-R1 with the guide (0.75) · Exercise 8 (0.25) · A5 §4.2.4 `grpo_train_step_standard_on_policy` until its test passes (2.5)
- **Fri (4.5 h):** RLHF course Lecture 7 (0.75) · Q&A 2 (0.25) · 🏢 Nova 2.0 talk, or Q&A 3 (0.25) · notes §7–9 (0.25) · Dr. GRPO and GSPO skim cards (0.5) · A5 §5 written problems and code (2.5)
- **Sat (9 h):** Exercise 9 and drills D1, D2 (0.75) · A5 §6 derivations and off-policy code until all of `tests/test_grpo.py` passes (2.5) · build: CPU dry run and run scripts (1.25) · GPU session (3) · `evaluate.py` and plots (1) · RLHF course Lecture 12 (0.5)
- **Sun (8.5 h):** A5 §7 `try_your_own` design (1.5) · write-up, experiment log and written problems clean-up (3) · code reading (2) · interview drills (2)

Total: 40 h (lectures 6, reading 4, assignment and build 22, exercises 4, code reading 2, interview 2).

## ✅ Gate (all required before Week 17)

- [ ] `python check.py weeks/w16` shows ✅
- [ ] CS336: `uv run pytest tests/test_grpo.py` passes, and every A5 written problem is answered in your journal
- [ ] `python weeks/w16/build/evaluate.py runs/*.jsonl` prints `build target: PASS`, and the experiment log (with the bill) and write-up are in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Write the GRPO objective and its advantage. Why is there no value model, and what happens when every response to a prompt gets the same reward?
  2. Show that the group-mean baseline scales the expected policy gradient by $(G-1)/G$. What fixes it?
  3. Define $k_1$, $k_2$, $k_3$. Which are unbiased, and what gradient does each give when you put it in the loss? What goes wrong if $k_3$'s ratio is inverted?
  4. Compare per-response, token-level and constant loss normalization. Which length bias does each create or remove?
  5. What do clip-higher, dynamic sampling and overlong shaping each fix, and why raise only the upper clip?
  6. Derive the unbiased pass@k estimator. Why is the plug-in biased, and what did Yue et al. find at large $k$?

## 🆘 Stuck?

- **Train reward doesn't move in the first 50 steps:** print advantages per prompt. If every group is all-0 (the base model fails the format), check the `r1_zero` prompt and the stop string `</answer>` with `include_stop_str_in_output=True`; if groups mix prompts, see D1.
- **Format reward rises, answer reward doesn't:** read 20 rollouts. A grader mismatch (the answer inside `<answer>` isn't parsed the way you think) looks exactly like this. Compare `r1_zero_reward_fn` on a hand-written correct response.
- **The loss is `nan`:** a padded position with log-prob `-inf` multiplied by a zero mask. Mask with `torch.where` before multiplying, and check that the response mask starts after the prompt.
- **vLLM keeps sampling with the old policy:** the weight sync after each step isn't happening, or is syncing to the wrong GPU. The train reward then looks like noise around the baseline.
- **CUDA out of memory on the training GPU:** raise `gradient_accumulation_steps` (smaller microbatches), and check that you aren't keeping logits for the whole rollout batch.
- **Response length collapses or explodes:** check your loss normalizer against the handout's (`loss_normalization`, notes §5.1), and look at the entropy plot.
- **A5 tests are off by a bit:** `torch.std` must be the unbiased default; `advantage_eps` is added to the std, not to the variance; `aggregate_loss_across_microbatch_*` must divide by the right count across the whole microbatch.
- **`check.py` is below 100%:** run `pytest weeks/w16 -k <name> -q`. Each assertion message names the likely mistake.
