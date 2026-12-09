# Week 16 build · CS336 A5: GRPO on GSM8K with OLMo-2-0425-1B 💲

## Goal and why it matters

You will take a 1B base model that mostly can't do grade-school math in the R1-Zero answer format, and teach it with nothing but an answer checker. This is the whole RLVR loop at small scale: sample groups with vLLM, grade them with a rule, compute group-normalized advantages, take a policy-gradient step, sync the weights back into vLLM, and repeat 200 times. Every frontier reasoning model is trained with a scaled-up version of this loop. Getting it right on one 2-GPU node teaches you where the bugs hide: the group layout, the loss normalizer, train/inference log-prob mismatch, and a grader that can be gamed.

This is **CS336 Assignment 5 (Spring 2026, handout v26.0.0)**, done in full for its code, tests and written problems, and as far as a ~$40 GPU budget allows for its experiments. The README's 🎓 section has the clone and setup commands.

## Deliverables

1. **All A5 code, with `uv run pytest tests/test_grpo.py` passing** (every test listed in the README's 🎓 section). These run on your laptop's CPU.
2. **All written problems** in your journal: `baseline_calcs` (§4.1.5), `think_about_length_normalization` (§5.1), `think_about_rft` (§5.2), `derive_difficulty_reweightings` and `think_about_advantage_normalization` (§5.3), `derive_surrogate_objectives` (§6.2.1), `think_about_importance_reweighting` (§6.3).
3. **`prompting_baselines` (§3.4):** zero-shot evaluation of `question_only`, `r1_zero` and `r1_zero_three_shot` on the same ≥ 1,024 validation examples, with the counts in the handout's three format/answer categories and a few example responses.
4. **`grpo_experiments_standard_on_policy` (§4.3), the graded target:** (a) your GRPO script, (b) a ~50-step run showing it is correct, (c) 4 seeds of 200 rollout steps with the `r1_zero` prompt and the handout's plots (loss, gradient norm, token entropy, train reward and format reward, validation reward and format reward, validation response length) plus rollouts from before and after training.
5. **A reduced `grpo_experiments_variants_on_policy` (§5.4):** at least Dr. GRPO and MaxRL with 1 seed each (the handout asks for 4 seeds of 4 variants; that is 8 B200-hours and outside this week's budget). Say so in your write-up.
6. **Validation logs in the JSONL format `evaluate.py` reads** (below), and its output.
7. **A one-page write-up** answering the questions at the end of this handout.

The other experiments (`grpo_learning_rate`, `grpo_prompt_ablation`, `grpo_experiments_off_policy`, the rest of §5.4 and `try_your_own` runs) are 🔥 stretch: write the code (its tests are in deliverable 1) and your `try_your_own` design, and run them only if you add budget.

## Target and how it's measured

**Target (from the handout, not calibrated here):** §4.3's deliverable asks for "a procedure that achieves a final validation accuracy of at least 25%, averaged across random seeds", with 4 seeds (part c), the `r1_zero` prompt, and the §4.3 setup of at least 1,024 validation examples. `evaluate.py` adds two checks of its own: every seed must beat the untrained model's zero-shot `r1_zero` accuracy on the same examples, and every seed must reach step 190 (the last every-10-steps validation of a 200-step run counted from 0).

I could not calibrate this target: the run needs two datacenter GPUs and vLLM, and this machine has neither. The handout publishes no reference accuracy curve, so expect your number to be the first one you see.

Log one JSON line per graded validation response:

```json
{"run": "baseline", "seed": 0, "step": 0, "example_id": 17, "reward": 0.0, "format_reward": 1.0}
{"run": "grpo", "seed": 2, "step": 190, "example_id": 17, "reward": 1.0, "format_reward": 1.0, "response_len": 143}
```

`reward` and `format_reward` are `r1_zero_reward_fn`'s outputs (0 or 1); `response_len` is optional. Log the baseline once (deliverable 3's `r1_zero` pass) and every validation pass of every seed. Then:

```bash
python weeks/w16/build/evaluate.py runs/val_*.jsonl              # prints a per-seed table and "build target: PASS" or "FAIL"
python weeks/w16/build/evaluate.py runs/all.jsonl --run grpo --min-final-step 190
```

**Checked on synthetic logs (2026-12-08):** 4 seeds at 0.30/0.28/0.27/0.29 over 1,024 examples give mean 0.2805 and PASS; a near miss at 0.25/0.24/0.245/0.235 gives 0.2490 and FAIL. Three seeds, a seed that stops before step 190, a seed evaluated on different examples, or a missing baseline also FAIL.

## Compute, runtime and cost 💲

**What the handout assumes.** Training runs on GPU 0 (the Hugging Face model and AdamW) and vLLM on GPU 1, with NCCL weight sync after each step (§4.2.2). The course's Modal setup (`cs336_alignment/modal_utils.py`) asks for `B200:2` per run, up to 4 containers in parallel, and a 1-hour timeout per run. The handout budgets each experiment problem in B200-hours: `grpo_experiments_standard_on_policy` 2, `grpo_learning_rate` 4, `grpo_prompt_ablation` 4, `grpo_experiments_variants_on_policy` 8, `grpo_experiments_off_policy` 8, so 26 B200-hours in total before `try_your_own`. That is about $205 at the price below. This week's budget line is ~$40, so you run the graded experiment plus a reduced variant study.

**Runtime estimate (an inference, not a measurement).** 2 B200-hours for 4 seeds on 2 GPUs each works out to about 15 minutes of wall-clock per 200-step run. Time your 50-step run (deliverable 4b) and multiply by 4 before you trust this.

**Provider (checked 2026-12-08):** [Lambda on-demand](https://lambda.com/pricing), 2× NVIDIA B200 at **$7.89 per GPU-hour = $15.78 per hour**, billed in one-minute increments ([billing docs](https://docs.lambda.com/public-cloud/billing/)), plus tax.

| Block | Wall-clock | What |
|---|---|---|
| Setup | 0:15 | launch, clone, `uv sync`, run the tests once on the GPU box, download OLMo-2-0425-1B |
| Baselines (§3.4) | 0:10 | three prompts × 1,024+ validation examples with vLLM; write the `baseline` JSONL |
| Sanity run (§4.3b) | 0:15 | ~50 steps, one seed; check that train reward rises and time it |
| Target (§4.3c) | 1:00 | 4 seeds × 200 steps, back to back |
| Variants (§5.4, reduced) | 0:30 | Dr. GRPO and MaxRL, 1 seed each |
| Slack | 0:20 | copy logs and plots off the box, terminate |
| **Total** | **2:30** | **2.5 h × $15.78 = $39.45** |

**Stop rule.** If the sanity run extrapolates to more than 20 minutes per 200-step run, drop the variants, run the 4 seeds, and terminate. The target comes first.

**Cheaper or different hardware.** [RunPod](https://www.runpod.io/pricing) Secure Cloud lists 2× H100 SXM at $4.39 per GPU-hour ($8.78/h, billed per second) and A100 SXM 80 GB at $2.19. Those GPUs are slower than B200s by a factor I couldn't verify, so the per-run time above doesn't transfer; time the 50-step run first. Keep vLLM's memory fraction modest so the policy and optimizer fit on the other GPU.

**Free part.** All code, all tests, all written problems and Exercise 9's toy GRPO run on your laptop. There is no free option that runs the handout's two-GPU vLLM setup, so the GPU session is the only paid step. The CS336 course page lists self-study GPU providers in its "GPU compute for self-study" section; Modal's free monthly credit is mentioned there (prices as of March 2026, not rechecked).

### Shutdown checklist (do all of it, then screenshot the billing page)

- [ ] Copy `runs/*.jsonl`, plots and rollout samples to your laptop **before** terminating (`rsync` or `scp`), and check the files open.
- [ ] **Terminate** the instance (on Lambda, "terminate" is what ends billing; on RunPod, stop and then **delete the pod**).
- [ ] Delete any persistent filesystem or volume you attached, and any snapshots.
- [ ] Remove any temporary SSH key or API key you created for the run; revoke any Weights & Biases or Hugging Face token you pasted onto the box.
- [ ] Open the billing page: confirm no running instances and that the charge matches hours × price. Record launch time, terminate time and the pre-tax charge in your experiment log.

## Step by step

1. **Laptop, Mon–Sat morning: code and tests.** Work through §4.2.1–4.2.4, §5.1–5.4 and §6.2–6.4 in order, and wire each function into `tests/adapters.py`. Your Exercises 3, 5, 6 and 9 are the warm-ups for `compute_group_normalized_rewards_*`, the KL reasoning in §6, the clipped loss and the training step. `uv run pytest tests/test_grpo.py` must pass before you rent anything.
2. **Laptop: a CPU dry run.** Run your training loop for 2–3 steps with a tiny model, `rollout_batch_size` 16 and `sampling_max_tokens` 32, to catch shape and logging bugs for free. Check that your JSONL lines match the format above by running `evaluate.py` on them (it will FAIL on the target; it must not crash).
3. **GPU session.** Follow the table. Use the handout's §4.3 settings: 200 rollout steps, learning rate 1e-5, 256 responses per rollout batch (32 prompts × group size 8), gradient accumulation 32, temperature 1.0, 512 max tokens with stop `</answer>`, max gradient norm 1.0, AdamW (0.9, 0.95) with no weight decay, validation every 10 steps on 1,024 examples.
4. **Grade.** `python weeks/w16/build/evaluate.py runs/*.jsonl`. Keep the output in your journal.

## Grading rubric (100)

| Part | Points | What earns them |
|---|---|---|
| Correctness | 30 | `tests/test_grpo.py` passes in full; the 50-step sanity run shows rising train reward; advantages logged per prompt are 0 for all-solved and all-failed prompts |
| Target met | 25 | `evaluate.py` prints `build target: PASS` (4 seeds, mean ≥ 0.25, each seed above the zero-shot baseline) |
| Experiment log | 20 | Every run's config, seed, wall-clock and cost; the handout's plots; the shutdown checklist done and the bill matching hours × price |
| Write-up | 25 | The questions below, answered with numbers from your runs, and the written problems |

## Write-up questions

1. What was the zero-shot `r1_zero` accuracy, and what fraction of baseline responses failed the *format* check? How fast did format reward reach ~1 during GRPO, compared with answer reward?
2. How did validation response length move during training? Relate it to the loss normalizer you used (notes §5.1).
3. Plot the fraction of prompts per rollout batch with zero advantage (all 8 correct or all 8 wrong) over training. What does it tell you about dynamic sampling (DAPO §3.2)?
4. Seed-to-seed spread: report min, max and mean final accuracy. Would 1 seed have been enough to call the target met?
5. Dr. GRPO and MaxRL against standard GRPO (1 seed each): what changed, and how much of it could be seed noise?
6. Show one rollout where the model got the right answer for the wrong reason, or a wrong answer the grader accepted (if you find one). What would you change in the grader?

## 🔥 Stretch goals

- **The rest of A5's experiments** at full scale: `grpo_learning_rate`, `grpo_prompt_ablation`, all four §5.4 variants × 4 seeds, the §6.4 off-policy comparison (log the clip fraction), and `try_your_own`. Budget about $165 more at the price above, or the course's Modal path if you have access.
- **DAPO on top:** add clip-higher (Exercise 6) and dynamic sampling (Exercise 7) to your on-policy-then-off-policy loop and compare with §6.4's clipped GRPO.
- **pass@k:** sample 64 answers per validation question from the base and the trained model and plot pass@k for $k = 1\dots64$ with Exercise 2. Does the trained model still win at $k = 64$ (Yue et al. 2025)?
