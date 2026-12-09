# Week 15 · Reward models, PPO for LLMs, DPO

> **Phase 4: Post-training** · ~40 h · [← Week 14](../w14/README.md) · [Week 16 →](../w16/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w15`

> 💡 **Big idea:** People can't write down a loss for "a good answer", but they can say which of two answers is better. RLHF turns those comparisons into a reward model and then optimizes the language model against it, on a KL leash that keeps it close to the model the reward was learned from. DPO shows the leash and the reward fit together exactly, so one classification loss on the comparisons does the whole job. It's the difference between training a food critic and then cooking for the critic, and grading the chef directly on the critic's old scorecards.

🎯 **By Sunday you can:**
1. Derive the Bradley–Terry reward-model loss and its gradient, the closed-form optimum of "reward minus β·KL", and the DPO loss from it, on a blank page, and confirm each one numerically ([notes.md](notes.md) §2 and §6).
2. Implement the PPO pieces for language models (per-token KL rewards, GAE over tokens, masked whitening, clipped policy and value losses) and pass all their tests.
3. Train a reward model on UltraFeedback to **≥ 0.68 accuracy** on its 1,000 test pairs, where "the longer answer wins" gets 0.5735.
4. DPO your Week 13 model and show, with 95% bootstrap intervals that exclude 0.5, that its implicit reward ranks held-out pairs better than chance and that an independent gold reward model prefers it to the SFT model on 300 prompts. Report its length-controlled win rate.
5. Pass the CS336 Spring 2026 test `test_per_instance_dpo_loss`.
6. Find a padding bug in a reward model and a stale-log-prob bug in a PPO loop from their symptoms alone.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 time-box or its free alternative) | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build (CS336 supplement 2.5 h, build 12.5 h) | 15 |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [CS336 *Language Modeling from Scratch* (Stanford, Spring 2026)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) 🆓 | [Lecture 15: Mid/Post-Training](https://www.youtube.com/watch?v=2oH6PWPrYFo) (1:19:55): SFT and RLHF, from the course whose alignment assignment you finish in Week 16 | 1.5 h |
| ⭐ | [Nathan Lambert, *RLHF Book* course](https://rlhfbook.com/course) ([playlist](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)) 🆓 | [Lecture 2: RLHF Foundations, IFT, Reward Modeling, Rejection Sampling](https://www.youtube.com/watch?v=4gIwiSPmQkU) (49:49) and [Lecture 3: Understanding Policy Gradient Algorithms for RL on LLMs](https://www.youtube.com/watch?v=K_Sj_-1BUMM) (57:36) | 2 h |
| ⭐ | same course | [Lecture 4: Implementing RL Algorithms for LLMs](https://www.youtube.com/watch?v=i-AIMpZHgeg) (53:37) and [Q&A 1: Teacher Models, PPO Implementation Questions & More](https://www.youtube.com/watch?v=x-MqKBzoxkI) (15:22) | 1.25 h |
| ⭐ | same course | [Lecture 6: Direct Preference Optimization (DPO) and Friends](https://www.youtube.com/watch?v=6g6b4gvO-y0) (42:45). Pause and do the derivation with notes §6 | 1 h |
| | same course | [Lecture 1: Post-Training and RLHF Overview](https://www.youtube.com/watch?v=o6l6tJQgUg4) (46:10) | 0.75 h |
| | same course | [Lecture 9: Over-Optimization and RLHF's Bad Reputation](https://www.youtube.com/watch?v=y04JhXpiI4s) (23:34) and [Lecture 10: Regularization in RL, Why RL Generalizes, and Why SFT Forgets](https://www.youtube.com/watch?v=IwpYxANrpUs) (31:34) | 1 h |
| | 🏢 Two Broadcast talks on reward models and DPO (see [🏢 Internal](#-internal)). **Free alternative of the same length:** [Conversation 2: From Academic Research to a Frontier LLM: A Case Study in DPO](https://www.youtube.com/watch?v=rhA7pLVt4E0) (1:06:31) and [Lecture 0: ML Foundations (prerequisites) for Post-Training](https://www.youtube.com/watch?v=MMDNaeIFVy8) (23:53) | one or the other | 1.5 h |

## 🎓 University assignment

**CS336 Assignment 5 supplement (Spring 2026), §6.2–6.3** this week: *Safety, Instruction Tuning, and RLHF*, the optional add-on to the alignment assignment. [Course](https://cs336.stanford.edu/) · [Repo](https://github.com/stanford-cs336/assignment5-alignment) · [Supplement handout (PDF)](https://github.com/stanford-cs336/assignment5-alignment/blob/c2734a26308710949fe13226960a1e8cece94b7e/cs336_spring2026_assignment5_supplement_safety_rlhf.pdf)

```bash
git clone https://github.com/stanford-cs336/assignment5-alignment ~/ml-assignments/cs336-a5
cd ~/ml-assignments/cs336-a5 && git checkout c2734a26308710949fe13226960a1e8cece94b7e
uv sync --no-install-package flash-attn && uv sync   # the repo README's two steps; the GPU extras aren't needed here
uv run pytest -k test_per_instance_dpo_loss          # gate: this must pass
```

- **§6.2 Problem `look_at_hh` (1 h).** Write the loader for the four Anthropic HH training files that ship in `data/hh/` (`harmless-base`, `helpful-base`, `helpful-online`, `helpful-rejection-sampled`). Drop conversations where the human speaks more than once, split each example into instruction, chosen and rejected response, and remember the source file. Read three "helpful" and three "harmless" examples and write 2–4 sentences on what separates chosen from rejected, and whether you agree.
- **§6.3 Problem `dpo_loss` (1.5 h).** Implement the per-instance DPO loss for a policy and a reference model, using the Alpaca template in `cs336_alignment/prompts_safety/alpaca_sft.prompt` with EOS appended to each response, then wire it into `run_compute_per_instance_dpo_loss` in `tests/adapters.py`. The test uses two tiny GPT-2 fixtures from the repo, β = 0.5, and expects 0.9104. Your Exercises 2 and 8 are the core.
- **Not this week:** §6.4 `dpo_training` trains an 8B Llama 3.1 on B200 GPUs through a Modal shared volume available to Stanford students only; this week's build is the same experiment at 0.5–1.5B on a free GPU. §3–5 of the supplement (evaluations and SFT) overlap Week 13, and the main A5 assignment (GRPO) is Week 16.
- **Honor code.** CS336 follows the Stanford Honor Code ([course page](https://cs336.stanford.edu/), "Honor code"): study groups are fine, but write your own code, and don't look at existing implementations unless the handout says so. AI tools are allowed for low-level programming or conceptual questions, not for solving the problems directly, and the course asks you to turn off AI autocomplete. As a courtesy to current students, keep your solutions private.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 2.25 h |
| ⭐ | InstructGPT (Ouyang et al. 2022), with the [paper guide](../../papers/instructgpt.md) | see 📄 | 1 h |
| ⭐ | DPO (Rafailov et al. 2023), with the [paper guide](../../papers/dpo.md) | see 📄 | 1.25 h |
| | [Lambert, *RLHF Book*](https://rlhfbook.com/) 🆓 (also [arXiv:2504.12501](https://arxiv.org/abs/2504.12501); [Manning print edition](https://www.manning.com/books/reinforcement-learning-from-human-feedback) 💲) | [ch. 5 Reward Modeling](https://rlhfbook.com/c/05-reward-models): "Training a Bradley-Terry Reward Model", "The Default Reward Model Architecture", "Implementation Example" and "Other Reward Model Variants" (skip outcome and process RMs: Week 16) | 0.25 h |
| | same book | [ch. 6 Reinforcement Learning](https://rlhfbook.com/c/06-policy-gradients): "Proximal Policy Optimization (PPO)", "Understanding the PPO Objective", "Value Functions and PPO", "Loss Aggregation Tradeoffs", "Example: PPO", "Generalized Advantage Estimation (GAE)" (GRPO and the rest: Week 16) | 0.5 h |
| | same book | [ch. 8 Direct-Alignment Algorithms](https://rlhfbook.com/c/08-direct-alignment): "Direct Preference Optimization", "Numerical Concerns, Weaknesses, and Alternatives", "Implementation Details", "DAAs vs. RL: Online vs. Offline Data" | 0.25 h |
| | Skim cards below: Stiennon et al. 2020 and Huang et al. 2024 | see 📄 | 0.5 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Ouyang et al., *Training language models to follow instructions with human feedback* (InstructGPT, 2022) | deep | [papers/instructgpt.md](../../papers/instructgpt.md) | `exercises.py` #1 (and #4, #6, #7) |
| Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (2023) | deep | [papers/dpo.md](../../papers/dpo.md) | `exercises.py` #8, #9, #10 |
| Stiennon et al., *Learning to summarize from human feedback* (2020) | skim | card below | #4 |
| Huang et al., *The N+ Implementation Details of RLHF with PPO* (2024) | skim | card below | #5, #6, D1, D2 |

**Skim card: Stiennon et al., *Learning to summarize from human feedback* (2020).** What: RLHF for Reddit TL;DR summaries with 1.3B and 6.7B GPT-3-style models: collect pairwise human comparisons, train a reward model, optimize it with PPO. Why: it is the recipe InstructGPT scaled up, including the KL-penalized reward and the value function initialized from the RM. Key result: humans prefer the human-feedback models' summaries to the human-written reference summaries and to much larger supervised models (Fig. 1); length explains about a third of the gap at 6.7B (App. F). Look at §3.4: $R(x,y) = r_\theta(x,y) - \beta\log[\pi^{\text{RL}}_\phi(y\mid x)/\pi^{\text{SFT}}(y\mid x)]$ (unnumbered), which the paper says works both as an entropy bonus and as a guard against outputs the RM has never seen. [arXiv:2009.01325](https://arxiv.org/abs/2009.01325)
- Q1: Why would a KL penalty to the SFT model act as an entropy bonus?
- Q2: Fig. 1 compares against reference summaries. Why does App. F's length control matter for reading it?

**Skim card: Huang et al., *The N+ Implementation Details of RLHF with PPO: A Case Study on TL;DR Summarization* (2024).** What: an open, from-scratch reproduction of Stiennon et al. with Pythia 1B, 2.8B and 6.9B, listing 25 numbered implementation details. Why: most RLHF bugs are silent, and this is the checklist. Key result: their 2.8B and 6.9B PPO models outperform OpenAI's released 1.3B checkpoint, and gains scale with model size. Look at Table 7 (PPO hyperparameters: β = 0.05, γ = 1, λ = 0.95, K = 4 PPO update passes per batch, clip 0.2) and Details 7 (disable dropout), 12 (reward at the EOS token), 19 (DPO's implicit reward is less accurate than an explicit RM), 23 (the EOS trick) and 24–25 (reward and advantage whitening). [arXiv:2403.17031](https://arxiv.org/abs/2403.17031) · [code](https://github.com/vwxyzjn/summarize_from_feedback_details)
- Q1: Why does dropout break PPO's ratio at the very first minibatch?
- Q2: Why whiten rewards with `shift_mean=False` but advantages with the mean removed?

<details><summary>Skim-card answers</summary>

- Stiennon Q1: $-\beta\,\mathbb{E}_\pi[\log\pi - \log\pi^{\text{SFT}}] = \beta H(\pi) + \beta\,\mathbb{E}_\pi[\log\pi^{\text{SFT}}]$: the first term rewards entropy, so the policy is pushed away from collapsing onto one high-reward output. Q2: the policies write longer summaries and labelers like longer summaries, so part of the raw win is length; App. F shows about a third of the 6.7B gap is length, and the rest survives the control.
- N+ Q1: with dropout on, the forward pass that computes $\log\pi_\theta$ differs randomly from the one that computed $\log\pi_{\text{old}}$, so the ratio isn't 1 even before any update, and the KL penalty becomes noise. Q2: advantages only need relative values (which actions were better than average), so centering them is harmless and helps; the rewards' mean carries information (whether this batch was good overall, and how it compares with the KL penalty), so it is kept.

</details>

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [Broadcast: *LLM Informational Series - Reward Model & Learning from Human Feedback*](https://broadcast.amazon.com/videos/944584) 🏢 | A practitioner's view of reward models: a two-stage training curriculum, evaluating RMs with and without tied pairs, and preference strength. Pairs with notes §2 and §7. About 38 min (estimated from the transcript; Broadcast shows no duration) | inside the 1.5 h time-box, counted in 📺 |
| [Broadcast: *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*](https://broadcast.amazon.com/videos/1066631) 🏢 | A reading-group walkthrough of the DPO paper, from the RLHF objective to the derivation and experiments. Watch it after notes §6. About 46 min (estimated from the transcript) | inside the time-box |
| [Broadcast: *RAM reading group: InstructGPT and RL for NLP*](https://broadcast.amazon.com/videos/753238) 🏢 | Optional: the InstructGPT pipeline plus RL methods for NLP. About 45 min (estimated). Listed in the [InstructGPT guide](../../papers/instructgpt.md) | 🔥 |

## 🔍 Code reading

**[OpenRLHF/openrlhf/models/loss.py](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/models/loss.py)** (tag v0.12.0, commit `83b31ec`, November 2026). One file holds a production framework's reward-model, PPO and DPO losses, so you can line each one up with this week's exercises. Read `aggregate_loss` (lines 11–39), `PolicyLoss` (116–259; you can skip the dual-clip branch at lines 206–212 and the train/rollout importance-sampling correction at lines 214–247, which is Week 16 material), `ValueLoss` (262–298), `PairWiseLoss` and `LogExpLoss` (301–326) and `DPOLoss` (329–364). Answer before checking [notes.md](notes.md#code-reading-answers):
1. `PairWiseLoss` and `LogExpLoss` compute the same function. Show it, and say which one fails in float32, where and how.
2. `PolicyLoss` clamps the log-ratio to ±20 before `exp` (line 187), then clips the ratio with separate low and high epsilons (lines 200–205). Why the clamp, and what does the min do?
3. What exactly does `clip_ratio` (line 257) count? Does a token whose ratio is outside $[1-\epsilon, 1+\epsilon]$ always count?
4. In `ValueLoss`, why the max of the clipped and unclipped errors, and why the factor 0.5?
5. What do the two modes of `aggregate_loss` weight differently? And in `DPOLoss`, what do `ipo=True` and `label_smoothing` change, and why are the rewards detached?

## 🧪 Exercises

Run: `pytest weeks/w15 -q` (tests) · `python check.py weeks/w15` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `bradley_terry_loss` | `exercises.py` | The RM loss and accuracy, stable at ±1000, ties count 1/2 (InstructGPT eq. 1; notes §2) |
| 2 | `sequence_logprobs` | `exercises.py` | $\log\pi(y\mid x)$ from logits: shift by one, mask prompt and padding (§3) |
| 3 | `kl_estimators` | `exercises.py` | Schulman's $k_1, k_2, k_3$; unbiasedness by Monte Carlo; `expm1` near ratio 1 (§4) |
| 4 | `shaped_rewards` | `exercises.py` | Per-token −β·KL plus the RM score at the last real token (InstructGPT eq. 2; §4) |
| 5 | `masked_whiten` | `exercises.py` | Population-variance whitening over valid tokens, with and without the mean (N+ Details 24–25; §5.2) |
| 6 | `token_gae` | `exercises.py` | GAE over a right-padded batch; λ = 0 and λ = 1 limits; no bootstrapping from padding (§5.1) |
| 7 | `ppo_losses` | `exercises.py` | Clipped surrogate, clipped value loss, clipfrac, approx-KL, token-level means; inf/nan on padding must reach neither the loss nor the gradient (§5.3, §8) |
| 8 | `dpo_loss` | `exercises.py` | DPO eq. 7, its gradient weight, IPO and cDPO (§6.2) |
| 9 | `kl_optimal_policy` | `exercises.py` | $\pi^* = \pi_{\text{ref}}e^{r/\beta}/Z$ and the reparameterization identity (DPO eqs. 4–5; §6.1) |
| 10 | `dpo_fit_bandit` | `exercises.py` | Hard: DPO on soft Bradley–Terry labels recovers $\pi^*$; unpaired responses are unconstrained (§6.3) |
| D1 | 🐛 A response's reward changes with the batch it is scored in | `debug_reward_model.py` | find and fix the silent bug |
| D2 | 🐛 clipfrac and approx_kl are exactly 0 on every minibatch, and the policy overshoots its trust region | `debug_ppo_update.py` | find and fix the silent bug |

## 🛠 Build: a Bradley–Terry reward model, then DPO of your Week 13 model

Part A trains a reward model (Qwen2-0.5B-Instruct with a scalar head) on 10,000 UltraFeedback comparisons and scores the 1,000 test pairs. Part B runs DPO on your Week 13 SFT model with a LoRA adapter (the reference is the same network with the adapter off), then generates answers to 300 held-out prompts from both models and lets an independent gold reward model, Skywork-Reward-V2-Qwen3-1.7B, judge them. The starter does the data and Hugging Face plumbing; you write the six pieces that matter, four of which are this week's exercises. **Target:** RM test accuracy ≥ 0.68 (calibrated from TRL's reference run, which reached 0.682–0.704 after 6,400–9,600 pairs); DPO implicit-reward accuracy and gold-RM win rate over SFT with 95% bootstrap intervals above 0.5, measured by `python weeks/w15/build/evaluate.py --out OUT`. **Compute:** a free Colab or Kaggle T4, three sessions, $0. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (20 min):** the DPO loss with IPO and cDPO. Delete your `dpo_loss`, rewrite it from the blank function, then run `pytest weeks/w15 -k "dpo_loss or dpo_gradient or ipo or dpo_label"`.
- **Timed coding (25 min):** GAE and the PPO losses. Same drill with `token_gae` and `ppo_losses`: `pytest weeks/w15 -k "token_gae or (ppo and not debug)"`.
- **System design (45 min):** "You have an SFT'd 8B customer-support assistant and budget for 50,000 human comparisons. Design how you turn them into a better model, and how you'll know it's better." Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline).
- **Review (30 min):** check your design against the outline, then derive DPO from the KL-regularized objective out loud in under five minutes.

## 🆕 State of the art (December 2026)

- **TRL drops PPO with a value model**: Hugging Face TRL v1.13.0 removed `PPOTrainer`, `PPOConfig` and the value-head model classes, its oldest code, dating from March 2020. The RL trainers it keeps, GRPO and RLOO, have no value model. Use this week's exercises or a framework such as OpenRLHF when you need PPO with a value model. Source: https://github.com/huggingface/trl/releases/tag/v1.13.0 (verified 2026-12-08)
- **Fused LM head for DPO**: TRL v1.15.0 fuses the LM head with the loss in its SFT, DPO, KTO, GRPO, RLOO and distillation trainers. For DPO on gemma-3-1b it raises the longest trainable sequence at 79 GiB from 10,240 to 59,392 tokens, and cuts peak memory at 8,192 tokens from 48.97 to 12.00 GiB. The logits tensor, not the weights, is what DPO runs out of memory on (BUILD.md, memory notes). Source: https://github.com/huggingface/trl/releases/tag/v1.15.0 (verified 2026-12-08)
- **Quantized reward models change decisions silently**: across eight reward models (0.6B–8B), 4-bit quantization rewrites 1.1–12.3% of RewardBench pairwise decisions while accuracy moves by as little as 0.03 points, and changes 14.6–65.7% of best-of-64 selections. Measure decision churn, not just accuracy, when you compress a judge. Source: https://arxiv.org/abs/2611.27155 (verified 2026-12-08)
- **Under-optimized DPO looks like "no effect"**: a controlled ablation on Llama-3.2-3B (QLoRA, 500 pairs) found no GSM8K change, but the final DPO loss was within 0.009 nats of $\log 2$ and reward accuracy 0.46–0.62, so nothing had been learned. Log loss and implicit-reward accuracy and check that they move (BUILD.md step 3). Source: https://arxiv.org/abs/2612.03912 (verified 2026-12-08)
- **A DPO stage isn't a prompt**: on the SFT→DPO stage of OLMo 2 and Tülu 3, no text prompt closes more than 0.02 of the KL between the SFT and DPO models, while 16 learned input vectors close 0.64–0.67. Preference tuning changes the model in ways a system prompt can't imitate. Source: https://arxiv.org/abs/2612.08718 (verified 2026-12-08)
- **Bradley–Terry leaderboards can be gamed**: arena rankings that aggregate pairwise votes with Bradley–Terry are open to strategic voting, prompting and model nomination; each attack can lift a model by up to 15–20 places and combined attacks by up to 45. The same model you fit in Exercise 1 is behind public leaderboards. Source: https://arxiv.org/abs/2611.14769 (verified 2026-12-08)

## 🔥 Stretch

- RLHF Book [ch. 14 Over-Optimization](https://rlhfbook.com/c/14-over-optimization) and [ch. 15 Regularization](https://rlhfbook.com/c/15-regularization).
- Gao et al., [*Scaling Laws for Reward Model Overoptimization*](https://arxiv.org/abs/2210.10760) (2022): the gold-RM methodology this week's build borrows. Then try the build's best-of-N stretch.
- Azar et al., [*A General Theoretical Paradigm to Understand Learning from Human Preferences*](https://arxiv.org/abs/2310.12036) (2023): IPO, and why DPO overfits deterministic preferences.
- DPO App. A.3: derive the Plackett–Luce version (eqs. 18–20) and implement it for $K$-way rankings; check that $K = 2$ gives Exercise 8.
- Run a real PPO loop with your Part A reward model (build stretch 1), or read the N+ repository's [PPO script](https://github.com/vwxyzjn/summarize_from_feedback_details) against Exercises 4–7.
- The two optional reading-group recordings in the paper guides.

## 🗓 Day by day

- **Mon (4.25 h):** notes §0–2 (0.5) · RLHF course Lectures 1 and 2 (1.75) · InstructGPT with the guide (1) · RLHF Book ch. 5 (0.25) · Exercises 1–2 (0.75)
- **Tue (4.5 h):** RLHF course Lecture 3 (1) · CS336 Lecture 15, first half (0.75) · notes §3–4 (0.5) · Stiennon skim card (0.25) · CS336 setup and `look_at_hh` (1) · Exercises 3–4 (1)
- **Wed (4.5 h):** CS336 Lecture 15, second half (0.75) · RLHF course Lecture 4 and Q&A 1 (1.25) · notes §5 (0.5) · RLHF Book ch. 6 sections (0.5) · Exercises 5–7 (1.5)
- **Thu (4.25 h):** RLHF course Lecture 6 (1) · notes §6 (0.5) · DPO with the guide (1.25) · RLHF Book ch. 8 (0.25) · Exercises 8–9 (1.25)
- **Fri (4.5 h):** RLHF course Lectures 9 and 10 (1) · 🏢 Broadcast time-box, or Conversation 2 and Lecture 0 (1.5) · notes §7–9 (0.25) · N+ skim card (0.25) · CS336 `dpo_loss` until the test passes (1.5)
- **Sat (9 h):** Exercise 10 (1) · debug drills D1 and D2 (0.5) · Build: TODOs on your laptop with a tiny model (1.5) · Part A on the GPU (3) · Part B training, first session (3)
- **Sun (9 h):** Part B training, finish (1) · Part B judging and `evaluate.py` (2) · experiment log and write-up (2) · code reading (2) · interview drills (2)

Total: 40 h.

## ✅ Gate (all required before Week 16)

- [ ] `python check.py weeks/w15` shows ✅
- [ ] CS336: `uv run pytest -k test_per_instance_dpo_loss` passes, and your `look_at_hh` notes are in your journal
- [ ] `python weeks/w15/build/evaluate.py --out OUT` prints `build target: PASS`, and the experiment log and write-up are in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Write the Bradley–Terry model and derive the reward-model loss and its gradient. Why is the reward's absolute level unidentified, and what does InstructGPT do about it?
  2. Why does RLHF penalize the KL to the reference model, and how does that penalty become a per-token reward? Where does the reward model's score go?
  3. Write GAE's recursion. What do λ = 0 and λ = 1 give, and why do LLM recipes use γ = 1?
  4. Write PPO's clipped objective. When is a token's gradient zero, and why take the min?
  5. Derive the DPO loss from the KL-regularized objective in four lines. Why does the partition function disappear?
  6. Your DPO run's loss sits at 0.69 and its implicit-reward accuracy at 0.5. Separately, a run whose win rate went up produces answers twice as long. What do you check in each case?

## 🆘 Stuck?

- **Reward-model accuracy stuck at 0.5:** check that chosen and rejected aren't swapped and that the reward is read at the last real token, not at column −1 (D1). Print the scores of one pair padded two different ways: they must match.
- **The DPO loss isn't 0.693 at step 0:** the reference and the policy differ before training. With LoRA, the adapter must start at zero (PEFT's default) and the reference pass must run inside `disable_adapter()`; dropout must be off.
- **The DPO loss doesn't move:** check that gradients reach the adapter (`requires_grad` on the LoRA weights, nothing detached on the policy side), that the reference pass is under `no_grad`, and the learning rate. A LoRA adapter usually needs a much larger rate than full fine-tuning.
- **CUDA out of memory in Part B:** micro-batch 1 pair, `--gradient-checkpointing`, and keep `TRAIN_MAX_TOKENS` at 1,024. The logits tensor, batch × length × vocabulary in float32, is the big one.
- **`loss` is `nan` with float16 on a T4:** the gradient scaler must be in use (the starter creates one when bfloat16 isn't supported); don't call `.half()` on the model yourself.
- **Win rate passes but the length-controlled win rate is about 0.5:** that's a result, not a bug. Report it, look at the generations, and try a larger β.
- **`test_per_instance_dpo_loss` is off by a bit:** check the Alpaca template, that EOS is appended to both responses, and that you sum (not average) the response log-probs.
- **`check.py` is below 100%:** run `pytest weeks/w15 -k <name> -q`. Each assertion message names the likely mistake.
