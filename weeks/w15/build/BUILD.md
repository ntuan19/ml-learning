# Week 15 build · A Bradley–Terry reward model, then DPO of your Week 13 model

**Goal.** Run both halves of preference tuning on real data, measured honestly. In Part A you train a reward model on UltraFeedback comparisons and show that it ranks held-out pairs well beyond a trivial length baseline. In Part B you DPO your Week 13 SFT model on the same kind of comparisons, and show with confidence intervals that (1) its implicit reward ranks held-out pairs better than chance and (2) a much stronger, independent reward model prefers its answers to the SFT model's. Then you check how much of that win is just length.

**Why it matters.** This is the loop every post-training team runs: preference data in, a reward signal or a preference-tuned policy out, and an evaluation that can't be fooled by the thing you optimized. The traps are real and silent: padding read as the reward (D1), a policy that equals its reference, a win rate that is all verbosity, a "significant" result on 50 prompts.

## Deliverables

1. Your completed `weeks/w15/build/starter.py` (TODO 1–6), and an output folder `OUT` with `rm_test_scores.jsonl`, `dpo_heldout_logps.jsonl`, `judged.jsonl`, `generations.jsonl`, `log.json` and the two training logs.
2. `python weeks/w15/build/evaluate.py --out OUT` printing `build target: PASS`.
3. An experiment log (in your journal) with at least: the RM accuracy curve against training steps; DPO loss, implicit-reward accuracy and mean chosen and rejected implicit rewards against steps; one change you tried and its effect (for example $\beta \in \{0.05, 0.1, 0.3\}$, LoRA vs full fine-tuning for the RM, or learning rate).
4. A one-page write-up: the numbers with intervals, the length ratio and length-controlled win rate, five generation pairs you read side by side (`generations.jsonl`) with your own verdict, and what you would change next.

## Data and models

| Role | Name | Notes |
|---|---|---|
| Preference data | [`trl-lib/ultrafeedback_binarized`](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized), revision `47124cb` | 62,135 train and 1,000 test pairs; every pair shares a single-turn prompt. The starter takes 10,000 shuffled training pairs per part and skips those over 1,024 tokens. 10.5% of the test pairs have tied UltraFeedback scores, so even a perfect judge of the original ratings can't reach 1.0 |
| RM base (Part A) | [`Qwen/Qwen2-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2-0.5B-Instruct) | The base of the calibration run below |
| Policy and reference (Part B) | your merged Week 13 SFT checkpoint (`--policy PATH`) | No Week 13 model? `--policy Qwen/Qwen2-0.5B-Instruct` works, but then "SFT" in the report means an instruct model that was already preference-tuned by its makers |
| Gold judge (Part B) | [`Skywork/Skywork-Reward-V2-Qwen3-1.7B`](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B) | A Bradley–Terry RM from the Skywork-Reward-V2 family ([paper](https://arxiv.org/abs/2507.01352)): RewardBench 90.3 and RewardBench 2 68.3 per its card. Never train on it; it plays the human, as the gold RM does in Gao et al. (2022) |

## Targets and how they are measured

```bash
python weeks/w15/build/evaluate.py --out OUT            # A and B; --part A grades the RM alone
```

| | Metric | Target | Where the number comes from |
|---|---|---|---|
| **A** | RM pairwise accuracy on all 1,000 test pairs (ties count 1/2) | **≥ 0.68** | **Cited calibration.** TRL's reference reward model [`trl-lib/Qwen2-0.5B-Reward`](https://huggingface.co/trl-lib/Qwen2-0.5B-Reward) (Qwen2-0.5B-Instruct, full fine-tuning on this dataset, effective batch 64, learning rate 1e-5, max length 2,048, per the [TRL v0.12.0 script](https://github.com/huggingface/trl/blob/v0.12.0/examples/scripts/reward_modeling.py)) logged test accuracy 0.672 at step 50 (3,200 pairs), 0.682 at step 100 (6,400), 0.704 at step 150 (9,600) and 0.728 after the full epoch. With 10,000 pairs, 0.68 leaves room for a shorter max length and a different seed |
| **B1** | DPO implicit-reward accuracy, $\hat r = \beta\log(\pi_\theta/\pi_{\text{ref}})$, on ≥ 200 held-out pairs (the starter scores all 1,000) | **95% bootstrap CI lower bound > 0.5** | A significance bar, not a calibrated level: "the implicit reward model beats a coin flip, and you can show it" |
| **B2** | Win rate of DPO over SFT on the first 300 test prompts, greedy decoding, judged by the gold RM, ties 1/2 | **95% bootstrap CI lower bound > 0.5** | Same: a significance bar. At n = 300 you need a win rate of about 0.56 or more |

**Baselines and near-misses (measured).** On the same 1,000 test pairs, "the longer response wins" scores **0.5735** (95% CI 0.543–0.604). The standard error of an accuracy near 0.7 at n = 1,000 is 0.0145, so 0.68 is about 7 standard errors above that baseline. `evaluate.py` was run on synthetic outputs in `/tmp`: it prints PASS for an RM at 0.700, a DPO accuracy of 0.58 on 1,000 pairs and a win rate of 0.60 on 300 prompts. It prints FAIL for each of these near-misses: RM accuracy 0.675; the length baseline itself (0.5735); 999 of the 1,000 test pairs scored; DPO accuracy 0.55 on 200 pairs (CI 0.480–0.620); policy log-probs equal to the reference; 150 held-out pairs; a win rate of 0.55 on 300 prompts (CI 0.495–0.605); 299 judged prompts; and a judge that is the RM base model.

**Why B has no calibrated level.** No public run matches this setup (your own SFT model, this data, this judge), and the shared machine this course was written on has no GPU. So the bar is statistical, and the write-up must report the actual numbers and intervals. Also report, without a gate, the length ratio and the **length-controlled win rate**: a logistic regression of the win label on the length difference, read at zero difference (notes §7). On synthetic data where the "DPO" model wins only by being longer, `evaluate.py` reports a raw win rate of 0.66 and a length-controlled one of 0.50. If your raw win rate passes and your length-controlled one is near 0.5, say so in the write-up: that is the finding.

## Compute and runtime

Free tier: one T4 (16 GB) on [Google Colab](https://colab.research.google.com/) or [Kaggle](https://www.kaggle.com/code). Keep `OUT` on Google Drive or in a Kaggle dataset, so a session timeout doesn't cost you a part. Each part is a separate run:

| Part | Command | Back-of-envelope time on a T4 |
|---|---|---|
| A | `python weeks/w15/build/starter.py rm --out OUT --gradient-checkpointing` | ~0.6 h of training for 0.5B |
| B, train | `python weeks/w15/build/starter.py dpo --out OUT --policy PATH --gradient-checkpointing` | ~0.8 h for a 0.5B policy, ~2.5 h for 1.5B |
| B, judge | `python weeks/w15/build/starter.py judge --out OUT --policy PATH` | generation of 600 responses plus 600 judge passes |

These are **estimates, not measurements**: 10,000 pairs of about 475 tokens per sequence (measured mean characters in the test split, divided by 4), $6N$ FLOPs per token for training and $2N$ for the reference pass, at an assumed 20% of the T4's 65 TFLOPS float16 peak. Time your first 10 logged steps (`minutes` in the log) and extrapolate before you commit a session. Memory notes:

- **Part A** defaults to full fine-tuning in float32 weights with float16 autocast and a gradient scaler (the T4 has no bfloat16), micro-batch 1 pair and 64 accumulation steps. If it runs out of memory, add `--lora` (rank 32 on all linear layers, plus the trainable head) and raise the learning rate: TRL's reward-trainer docs suggest about 1e-3 for adapters. LoRA wasn't part of the calibration run, so you may need more pairs to reach 0.68.
- **Part B** trains a LoRA adapter, and the reference is the same network with the adapter switched off (`policy.disable_adapter()`), so there's one copy of the weights. The memory hog is the logits tensor, batch × length × vocabulary in float32 (Qwen2's vocabulary has about 150k entries), which is why the micro-batch is 1 pair. The default learning rate, 5e-6 with RMSprop, is a starting point for an adapter. The DPO paper's 1e-6 is for full fine-tuning.

## Steps

1. **Laptop first (1.5 h).** Implement TODO 1–4 by reusing your exercise solutions, then TODO 5 (`rm_step`: one forward pass over the chosen and rejected rows, then the BT loss) and TODO 6 (`dpo_step`: reference log-probs under `no_grad` with the adapter off, policy log-probs, the DPO loss). Test them with a tiny random model: everything above "The three parts" in the starter is plain PyTorch. Check that the DPO loss is exactly $\log 2$ at step 0 and that a reward doesn't change when you pad its batch.
2. **Part A (3 h including the run).** Train, score the test split, run `evaluate.py --part A`. Plot accuracy against steps from `rm_train_log.json`. Look at the 10 test pairs your RM gets most confidently wrong.
3. **Part B, training (4 h).** Merge your Week 13 LoRA into its base and save it (`model.merge_and_unload().save_pretrained(...)` in PEFT), then run `dpo`. Watch the loss leave 0.693 and the implicit-reward accuracy leave 0.5 in the log. If both are still flat after 30 steps, stop and debug (notes §6.4 and §8).
4. **Part B, judging (2 h).** Run `judge`, then `evaluate.py`. Read `generations.jsonl`.
5. **Write-up (2 h).** Deliverables 3 and 4.

## Rubric

| | Points |
|---|---|
| **Correctness:** TODO 1–6 match the exercises; reward read at the last real token; reference frozen; masks shifted with the labels | 30 |
| **Targets met:** `evaluate.py` prints PASS (A: 15, B1: 10, B2: 10) | 35 |
| **Experiment log:** curves, one controlled change with its effect, the confidently-wrong RM pairs | 20 |
| **Write-up:** numbers with intervals, the length analysis, an honest reading of five generation pairs | 15 |

## Rules

- Evaluate on the test split only once per final model. Choose hyperparameters on a slice of the training split, not on the 1,000 test pairs or the 300 judged prompts.
- Never train on the judge's scores or generations, and never use your Part A RM as the judge.
- UltraFeedback, Qwen2 and Skywork-Reward-V2 are public; check each model card's license before you publish anything you train.

## 🔥 Stretch

- **PPO with your RM.** Use Part A's RM and Exercises 3–7 to write a minimal PPO loop on 1,000 prompts (or use OpenRLHF), and compare its gold-RM win rate and KL with DPO's at a similar KL.
- **Best-of-N with your RM.** For each judged prompt sample $N \in \{1, 4, 16\}$ SFT responses, pick the one your RM likes best, and plot the gold-RM score against $N$: a small version of Gao et al.'s over-optimization curves.
- **IPO and cDPO.** Rerun Part B with `loss_type="ipo"` or label smoothing 0.1 (your Exercise 8), and compare implicit-reward accuracy and length.
- **Track held-out accuracy during DPO** on 200 test pairs every 20 steps and keep the best checkpoint, as the CS336 supplement asks.
- **Iterative (on-policy) DPO.** Sample two responses per training prompt from your DPO model, label them with your Part A RM, and run a second round. Does the gold-RM win rate improve over round 1?
