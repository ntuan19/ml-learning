# Week 17 · The full pipeline: nanochat

> **Phase 4: Post-training** · ~40 h · [← Week 16](../w16/README.md) · [Week 18 →](../w18/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w17`
> 📝 **Exam 3 is this Sunday (3 h):** [exams/e3/exam.md](../../exams/e3/exam.md).

> 💡 **Big idea:** This week you run the whole assembly line: raw text in, a chatbot you can grade out, in about two hours on one rented GPU node. Building it is the easy part. The skill is *auditing* it: knowing what each number measures, how noisy it is, whether the test leaked into training, and how a small model can borrow a big one's knowledge (distillation). Think of a restaurant inspector, not a cook. You taste every dish, and you also check where the ingredients came from.

🎯 **By Sunday you can:**
1. Train nanochat end to end at a pinned commit and reach **base CORE ≥ 0.250 and SFT ChatCORE ≥ 0.20 for ≤ $100**, verified by `build/evaluate.py`.
2. Derive bits per byte, CORE's centered accuracy and the unbiased pass@k estimator, and put a 95% interval on every accuracy you report.
3. Implement the chat loss mask and the calculator tool loop, and find the off-by-one mask bug from its symptom alone.
4. Measure 8-gram contamination of five eval sets against the SFT and pretraining data, and compute an estimated performance gain (Llama 3 §5.1.4).
5. Derive Hinton's distillation gradients (eqs. 2 and 4) and the on-policy reverse-KL gradient, and pass their tests.
6. Explain each Llama 3 change to DPO (formatting-token masking, the 0.2 NLL term) with a gradient argument.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (including a 1.5 h internal time-box) | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build (including 📝 Exam 3, 3 h) | 15 |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [Karpathy, *Deep Dive into LLMs like ChatGPT*](https://www.youtube.com/watch?v=7xTGNNLPyMI) 🆓 | The whole video (3:31:24). Pretraining 0:00–59:23 (GPT-2 at 31:09, Llama 3.1 base at 42:52). Post-training data, hallucination and tool use 59:23–2:07:28. SFT→RL, DeepSeek-R1 and RLHF 2:07:28–3:09:39. Skim the rest | 3.5 |
| ⭐ | [CS336 Spring 2026, Lecture 12: Evaluation](https://www.youtube.com/watch?v=JpAxdTWQJxM) (Percy Liang) 🆓 | The whole lecture (1:18:34), with [lecture_12.py](https://github.com/stanford-cs336/lectures/blob/main/lecture_12.py) open: perplexity, exams, chat and agentic evals, validity, train-test overlap. [Playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) | 1.5 |
| | [CS336 Spring 2026, Lecture 15: Mid/Post-Training](https://www.youtube.com/watch?v=2oH6PWPrYFo) (Tatsu Hashimoto) 🆓 | The whole lecture (1:19:55), with the [slides](https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf) | 1.5 |
| | [MIT 6.5940 Fall 2026, Lecture 9: Knowledge Distillation](https://www.youtube.com/watch?v=JIPaWplqj_A) (Song Han) 🆓 | The whole lecture (58:30): what to match, self- and online distillation, distillation for different tasks. [Course page](https://hanlab.mit.edu/courses/2026-fall-65940) | 1.0 |
| 🏢 | **Time-box 1.5 h:** [MLU Tech Talk, *Look Ma, I shrunk BERT (Knowledge Distillation)*](https://broadcast.amazon.com/videos/1003400) | Distilling a BERT classifier into a small student, end to end. Watch the first 1.5 h of the recording (about 1.75 h, estimated from its transcript). **Free alternative, same length:** [MIT 6.5940 Fall 2026, Lecture 14: LLM Post Training](https://www.youtube.com/watch?v=hd2vvVN4EO8) (1:16:08), then 15 min re-reading Llama 3 §4.1 | 1.5 |

## 🎓 University assignment

No university offers a public, autograded "whole pipeline" assignment. CS336's assignments are per-stage and were covered in earlier weeks. So the 🎓 piece this week is **nanochat itself**, pinned to commit [`92d63d4`](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd) (July 2026, still the head of the main branch on 2026-12-08). It is MIT-licensed, has its own test suite, and its leaderboard is the grading standard. [Repo](https://github.com/karpathy/nanochat) · [README and leaderboard](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/README.md)

```bash
git clone https://github.com/karpathy/nanochat ~/ml-assignments/nanochat
cd ~/ml-assignments/nanochat && git checkout 92d63d4e8bb4df75c3b71618f31ddde2378b2bcd
uv sync --extra cpu --group dev && source .venv/bin/activate
python -m pytest tests -m "not slow" -q        # gate: these must pass (the optimizer tests skip without CUDA)
bash runs/runcpu.sh                             # the CPU rehearsal: ~30 min pretraining + ~10 min SFT on an M3 Max
```

This week:

- **Monday (1.5 h).** Set up, run the tests, and start the CPU rehearsal. While it runs, read `runs/speedrun.sh` and `runs/runcpu.sh` line by line.
- **Saturday.** The GPU speedrun. Everything is in [build/BUILD.md](build/BUILD.md).

The spec's pipeline listed midtraining and RL. As of this commit, midtraining is gone (folded into SFT on 31 January 2026 in commit [`1ddaad1`](https://github.com/karpathy/nanochat/commit/1ddaad1c1c37f3553a59f556bc757c4aea585bef); see [discussion #481](https://github.com/karpathy/nanochat/discussions/481)), and RL (`scripts/chat_rl.py`) is optional and not in the speedrun, so it's a 🔥 item. There is no honor code: nanochat is open source, and publishing your run and analysis is encouraged.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all; run the code blocks | 2.25 |
| ⭐ | [papers/llama3.md](../../papers/llama3.md) with the paper | the reading map (§3.1.3, §3.2.1, §3.4, §4.1–4.2.3, §5.1.4) | 1.75 |
| ⭐ | [papers/distillation.md](../../papers/distillation.md) with the paper | the reading map (§1–4.1, §6) | 0.75 |
| | [nanochat README](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/README.md), [dev/LEADERBOARD.md](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/dev/LEADERBOARD.md), [discussion #481](https://github.com/karpathy/nanochat/discussions/481), [issue #860](https://github.com/karpathy/nanochat/issues/860) | all | 0.5 |
| | [Thinking Machines, *On-Policy Distillation*](https://thinkingmachines.ai/blog/on-policy-distillation/) (Kevin Lu et al., October 2025) | the whole post: the reverse-KL advantage and the Qwen3 cost comparison | 0.5 |
| | OLMo 2 skim card (below) | §4.4.2 and §4.5 | 0.25 |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| The Llama 3 Herd of Models (2024) | deep | [papers/llama3.md](../../papers/llama3.md) | `exercises.py` #9 (DPO), #5 and #6 (contamination) |
| Distilling the Knowledge in a Neural Network (Hinton et al., 2015) | deep | [papers/distillation.md](../../papers/distillation.md) | `exercises.py` #7 and #8 |
| 2 OLMo 2 Furious (2024) | skim | card below | none |

**Skim card: 2 OLMo 2 Furious (Team OLMo, 2024).**

- **What.** AI2's fully open 7B–32B models, which document a *mid-training* stage (Dolmino Mix 1124) between pretraining and post-training.
- **Why.** It is the clearest public account of what nanochat folded into SFT: a late, short anneal on high-quality and math data.
- **Key result.** A "microanneal" of about 200M math tokens lifted a 7B model's GSM* score from 28.5 to 63.5 (§4.4.2). Rewriting code-style math answers into natural language helped a lot, while the code-format version hurt.
- **Look at.** §4.5, checkpoint soups: three 50B-token anneals averaged for 7B; three 100B and one 300B for 13B and 32B.
- **Link.** [arXiv:2501.00656](https://arxiv.org/abs/2501.00656)

Questions:
- Q1: Why would averaging several anneals with different data orders beat one longer anneal?
- Q2: The rewriting result suggests that answer *format* matters as much as content. How does that connect to nanochat's GSM8K drop in issue #860?

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [MLU Tech Talk: *Look Ma, I shrunk BERT (Knowledge Distillation)*](https://broadcast.amazon.com/videos/1003400) 🏢 | The 📺 time-box above: a full distillation walk-through on a classifier. It is the course spec's "MLU talk on distilling small language models" | 1.5 (inside 📺) |
| [*Distributed Training Reading Group Aug 8 - Llama 3.1*](https://broadcast.amazon.com/videos/1246526) 🏢 | Reading-group walk-through of the Llama 3 paper, focused on the training recipe; pairs with [papers/llama3.md](../../papers/llama3.md) | about 0.6 (🔥) |
| [*Knowledge Distillation from Closed-Source LLMs* (LMAI Reading Group, February 2024)](https://broadcast.amazon.com/videos/1063150) 🏢 | Imitation-style LLM distillation: *The False Promise of Imitating Proprietary LLMs*, Orca, Orca 2; pairs with [papers/distillation.md](../../papers/distillation.md) | about 1 (🔥) |
| [AIM119, *Under the Hood: The Advanced Science of Model Distillation in Amazon Bedrock*](https://broadcast.amazon.com/videos/1519778) 🏢 | How a managed service distills from a teacher's *responses* to your prompts (sequence-level distillation, plus synthetic data augmentation), and when distillation can't help: a teacher that isn't accurate enough, or a student that is still too slow | about 1 (🔥) |

The lengths are estimated from transcript word counts. Broadcast showed no durations.

## 🔍 Code reading

**[karpathy/nanochat/scripts/chat_sft.py](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/chat_sft.py) at `92d63d4` (499 lines)** is the whole SFT stage. It inherits hyperparameters (line 96), warm-starts the optimizer (139), sets the mixture (162), packs by best fit (180–298), masks the targets (289), schedules the LR (307) and runs a mini-ChatCORE (359). Answer before checking [notes.md](notes.md#code-reading-answers):

1. How does `sft_data_generator_bos_bestfit` choose the next conversation for a row, and what happens when none fits? Can a conversation ever be cut in half?
2. Why is the loss mask applied as `mask_tensor[:, 1:]` (line 289)? What would `[:, :-1]` train the model to do?
3. Lines 293–296 set `targets[i, content_len-1:] = -1` for padded rows. Why is that redundant given the mask?
4. The loss is `model(x, y) / grad_accum_steps`, with `model` returning a mean over non-ignored targets. Are all supervised tokens weighted equally across micro-batches and GPUs? What would a true per-token mean require?
5. The ChatCORE estimate inside SFT uses `--chatcore-max-sample=24` problems per generative task. What is its standard error at p = 0.05, and how much should you trust a 0.02 move in it?

## 🧪 Exercises

Run: `pytest weeks/w17 -q` (55 tests, about 4 s) · `python check.py weeks/w17` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `render_chat` | `exercises.py` | nanochat's chat format and loss mask, including tool parts |
| 2 | `bits_per_byte` | `exercises.py` | Tokenizer-independent loss; ignore-index and special-token handling |
| 3 | `mc_choice`, `centered_score` | `exercises.py` | CORE's mean-continuation-loss scoring; centered accuracy and ChatCORE |
| 4 | `pass_at_k` | `exercises.py` | The unbiased estimator (Chen et al. 2021, eq. 1), stable for large n |
| 5 | `ngram_contamination` | `exercises.py` | Llama 3 §5.1.4 token-coverage ratio |
| 6 | `contamination_gain` | `exercises.py` | Estimated performance gain and the per-dataset threshold |
| 7 | `kd_loss` | `exercises.py` | Hinton eqs. 1–4 and the T² factor |
| 8 | `on_policy_distill_loss` | `exercises.py` | The reverse KL as a per-token advantage; the score-function identity |
| 9 | `llama3_dpo_loss` | `exercises.py` | DPO with masked formatting tokens and the 0.2 NLL term (Llama 3 §4.1.4) |
| 10 | `generate_with_calculator` | `exercises.py` | nanochat's tool-use state machine with forced tokens |
| D1 | 🐛 After SFT, replies start with an odd word, and sampling past the end of a reply opens a new user turn | `debug_sft_mask.py` | Find and fix the silent bug |
| D2 | 🐛 A student copied from the teacher still has nonzero distillation loss and ends up under-confident | `debug_distill.py` | Find and fix the silent bug |

## 🛠 Build: the nanochat speedrun, audited

Rent one 8×H100 node, run `runs/speedrun.sh` at the pinned commit under `screen -L`, and probe the chat model. Then shut everything down. On your laptop, finish `build/starter.py` to scan the five eval sets for 8-gram overlap with the SFT mixture and the pretraining shards. Write up compute, quality, the GSM8K format failure and contamination. **Target:** base CORE ≥ 0.250, ChatCORE ≥ 0.20, spend ≤ $100, and a complete contamination report, measured by `python weeks/w17/build/evaluate.py --run ~/ml-assignments/w17-run`. **Compute:** 💲 Lambda 8× H100 SXM at $36.72/h × 2.5 h ≈ **$92** (RunPod Community ≈ $54). The free alternative is `runs/runcpu.sh`, graded with `--free`. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (25 min):** on-policy distillation. Delete `on_policy_distill_loss`, rewrite it from a blank function, then run `pytest weeks/w17 -k on_policy`. Say out loud why the advantage must be detached.
- **Timed coding (20 min):** the chat mask. Delete `render_chat`, rewrite it, then run `pytest weeks/w17 -k render_chat`.
- **System design (45 min):** turn an open 1B base model into a support-chat assistant for one product, distilled from a large teacher, on a $5,000 compute budget. Show it beats the base model and isn't memorizing the test set. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline).
- **Review (30 min):** compare your design with the model answer, and list two things you missed.

## 🆕 State of the art (December 2026)

- **nanochat's 2026 speedrun**: time to GPT-2's CORE fell from 3.04 h (January) to 1.65 h (Run 6), through the ClimbMix data switch (March 2026), FP8 training and other changes logged in dev/LEADERBOARD.md, while midtraining was folded into SFT. It is a public benchmark of pipeline engineering in dollars. Source: https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/README.md (verified 2026-12-08)
- **MiniMax-M4**: a 2.74T-parameter MoE (66B active) whose post-training merges separately RL-trained expert models into one with multi-teacher on-policy distillation (MOPD), which is distillation as the *last* stage of the pipeline. Source: https://arxiv.org/abs/2612.11484 (verified 2026-12-08)
- **Not All Teachers Are Reachable**: measures the capacity gap in on-policy distillation. A Qwen3-1.7B student tracks its own RL-trained version almost exactly (top-16 overlap 0.98), but plateaus near 0.75 against 4B and 8B RL teachers. The best teacher is the one the student can reach. Source: https://arxiv.org/abs/2612.11322 (verified 2026-12-08)
- **Distillation Without Completion**: cuts on-policy distillation cost two ways. A restricted forward KL over a few student-sampled candidate tokens replaces the full-vocabulary KL, and updates run on fixed-length windows instead of waiting for whole rollouts. On one H100 it finishes a math-reasoning distillation 1.61× faster (3.32 vs. 5.36 h) without losing quality. Source: https://arxiv.org/abs/2612.07748 (verified 2026-12-08)
- **Benchleaking Is Accelerating**: proposes an "Anti-Hack" score, the benchmark score recomputed with every leaked example marked wrong. One 2026 base model (ERNIE-5.5-Flash-Base) reproduces 96% of HumanEval problems with their reference solutions, and the Anti-Hack correction costs it 16.6 points averaged over 20 benchmarks (1.5 for DeepSeek-V4-Flash-Base). Source: https://arxiv.org/abs/2611.21315 (verified 2026-12-08)
- **How Much Is Left Matters**: shows that "complete the rest of this test item" leakage probes raise false alarms when little text is left to complete. On problems the models can't have seen, an 80% prefix makes even exact match flag 8.6% of them (pooled over seven models), so report the leftover length with any such test. Source: https://arxiv.org/abs/2611.10307 (verified 2026-12-08)

## 🔥 Stretch

- **The #860 ablation:** restore the identity and spelling SFT tasks and re-run SFT only, while your base checkpoint is still on the node. Does GSM8K recover? (BUILD.md 🔥.)
- **RL:** `scripts/chat_rl.py` on GSM8K, then `chat_eval -i rl`. Compare it with distillation: which would you buy with the next $50?
- **EPG for real:** dump per-example correctness from `chat_eval`, join it with your contamination ratios, and run Exercise 6.
- **No mask:** SFT with the loss mask deleted (pull request [#582](https://github.com/karpathy/nanochat/pull/582)).
- **Internal (about 2.6 h):** the Llama 3.1 and closed-source-distillation reading groups, and AIM119 (see 🏢).
- **Read:** GKD ([arXiv 2306.13649](https://arxiv.org/abs/2306.13649)) and MiniLLM ([arXiv 2306.08543](https://arxiv.org/abs/2306.08543)), the two 2023 papers that started on-policy distillation for LLMs.

## 🗓 Day by day

- **Mon (4.5 h):**
  - *Deep Dive* 0:00–1:20:32 (1.25)
  - notes §0–3 (0.75)
  - nanochat README, leaderboard, #481 and #860 (0.5)
  - set up and run the nanochat tests (0.5)
  - start `runs/runcpu.sh` and read the run scripts while it trains (1.0)
  - Exercises 1–2 (0.5)
- **Tue (4.5 h):**
  - *Deep Dive* 1:20:32–end (2.25)
  - CS336 Lecture 15 (1.5)
  - notes §4 (0.25)
  - Exercise 3 (0.5)
- **Wed (4.5 h):**
  - CS336 Lecture 12 (1.5)
  - notes §5–6 (0.5)
  - Llama 3 with its guide (1.75)
  - Exercises 4–6 (0.75)
- **Thu (4.5 h):**
  - MIT 6.5940 Lecture 9 (1.0)
  - notes §7 (0.5)
  - Hinton with its guide (0.75)
  - Thinking Machines post (0.5)
  - Exercises 7–8 (1.25)
  - D2 (0.5)
- **Fri (4.5 h):**
  - 🏢 time-box or its free alternative (1.5)
  - notes §8–10 (0.25)
  - OLMo 2 skim card (0.25)
  - Exercises 9–10 (1.5)
  - D1 (0.5)
  - build prep: probe prompts, `analysis.json` skeleton, pick a provider (0.5)
- **Sat (9 h):**
  - launch the speedrun and monitor it, doing the compute accounting from the live log (3.0)
  - chat probes, copying artifacts and the shutdown checklist (1.0)
  - `starter.py` TODOs and the contamination scan on your laptop (2.0)
  - GSM8K samples and CORE CSV analysis (1.5)
  - code reading: `chat_sft.py`, questions 1–3 (1.5)
- **Sun (8.5 h):**
  - **📝 Exam 3** (3.0)
  - write-up and `evaluate.py` (2.5)
  - code reading, questions 4–5 (0.5)
  - interview (2.0)
  - clean up the exercises until `check.py` is green (0.5)

## ✅ Gate (all required before Week 18)

- [ ] `python check.py weeks/w17` shows ✅
- [ ] nanochat's own tests pass: `python -m pytest tests -m "not slow"` at commit `92d63d4`
- [ ] Build target met: `python weeks/w17/build/evaluate.py --run ~/ml-assignments/w17-run` prints `build target: PASS` (or `--free` for the CPU path), logged in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Why does nanochat report bits per byte instead of mean loss per token? Convert val bpb 0.7177 to nats per token at 4.5 bytes per token.
  2. In nanochat's chat format, which tokens have mask 1 and which 0? Why does the tool *call* get 1 but the tool *output* 0?
  3. Derive that $1-\binom{n-c}{k}/\binom{n}{k}$ is an unbiased estimate of pass@k, and say why $1-(1-c/n)^k$ is not.
  4. Why does Hinton multiply the soft loss by $T^2$, and what does distillation reduce to at high temperature?
  5. How does Llama 3 decide that an eval example is contaminated, what does the estimated performance gain measure, and why is 8-gram overlap useless for HumanEval?
  6. Why does Llama 3 mask header and termination tokens out of the DPO loss? Answer with the gradient.

## 🆘 Stuck?

- **`uv sync` fails on a Mac:** use `--extra cpu`. The `gpu` extra pulls CUDA wheels.
- **The speedrun prints "Flash Attention 3 not available":** you are not on Hopper GPUs (H100 or H200). The run falls back to SDPA and will be slower and cost more. Check `nvidia-smi` before you start the clock.
- **Out of memory in base_train:** another process holds GPU memory, or the node has 40 GB cards. Lowering `--device-batch-size` keeps the math the same (more gradient accumulation) but is slower.
- **`evaluate.py` says CORE is None:** base_eval crashed or the log was cut off. Look for "CORE metric:" in the log, and rerun `torchrun ... -m scripts.base_eval` if the checkpoint is still there.
- **ChatCORE well below 0.20:** check that SFT ran a full epoch ("Training mixture: 789,759 rows") and that you didn't edit the mask. Then read GSM8K and HumanEval samples before you rerun anything.
- **The contamination scan is slow or runs out of memory:** use `--smoltalk-limit 100000` and fewer `--pretrain-shards`, and report the limits.
- **D1 looks right to you:** write out `ids`, `mask`, `ids[1:]` and `mask[1:]` for a 9-token conversation by hand. Which mask bit belongs to which target?
