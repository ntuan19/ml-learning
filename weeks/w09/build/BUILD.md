# Week 9 build: train your A1 model for real, then run the speed run

**Time:** 13.5 h of the week's 22 h 🎓 + 🛠 block (Fri 1 h, Sat 6 h, Sun 6.5 h; the CS336 code itself is the other 8.5 h) · **Compute:** your Mac or a free GPU for the practice runs, then 💲 about 2 h on 1×H100 and about 25 min on 8×H100 · **Cost:** about $15 (estimate below)

## Goal and why it matters

So far your Transformer has only passed unit tests. This week it trains. You'll run the CS336 Assignment 1 experiments the way a research engineer does: a cheap sweep on a small budget first, one full-size run on a rented GPU once everything works, and a log that explains every number. Then you'll run the most optimized small-model training script in public, *modded-nanogpt*, and read it: a GPT-2-small-quality model in under a minute on 8 H100s, versus 45 minutes for Karpathy's llm.c reproduction. The gap between your run and that one is the syllabus of the next few weeks: optimizers (Muon), schedules, precision, kernels and parallelism.

Renting GPUs is part of the skill. Every minute on an 8×H100 machine costs about 36 cents, so you will plan the session, test everything locally first, and shut the machine down when you're done.

## Parts and deliverables

| Part | Where | What you hand in | Target |
|---|---|---|---|
| A. Practice runs | your Mac (MPS) or CPU, free | low-resource TinyStories run, a 4-point learning-rate sweep that includes one divergent run, and the `layer_norm_ablation` and `pre_norm_ablation` runs | val loss ≤ **2.00** at 40M tokens |
| B. Full runs | 💲 1×H100, about 2 h | TinyStories at the A1 configuration; OWT `main_experiment`; 256-token samples from both models | TinyStories val loss ≤ **1.45** at 327.68M tokens; OWT val loss ≤ **5.00** |
| C. Speed run | 💲 8×H100, about 25 min | three modded-nanogpt logs at the pinned commit, and the "read before you run" answers | mean final FineWeb val loss ≤ **3.28** |
| D. Write-up | — | experiment log, cost table, answers to the write-up questions | — |

**Where the targets come from.** TinyStories ≤ 1.45 and the low-resource ≤ 2.00 at 40M tokens are the CS336 A1 handout's own deliverables (`learning_rate` problem, §7.2; the handout's reference solution reaches 1.80 at 40.96M tokens on an M4 Max in 36 min on MPS). OWT ≤ 5.00 is the handout's "naive baseline" for the leaderboard (§7.5); the A1 leaderboard repository notes that beating 3.3 is not easy, so 5.00 is a sanity bar, not a stretch. 3.28 is the modded-nanogpt target (repository README). None of these numbers were invented or calibrated here: they are from those sources, and we could not run the GPU parts ourselves (see "Unverified" at the end).

## Logging format (required by `evaluate.py`)

A1's `experiment_log` problem asks you to build logging. Make your training loop write one JSON object per line to `runs/<name>.jsonl`:

```json
{"event": "config", "dataset": "tinystories", "vocab_size": 10000, "context_length": 256, "d_model": 512, "num_layers": 4, "num_heads": 16, "d_ff": 1344, "rope_theta": 10000, "batch_size": 128, "max_steps": 10000, "lr_max": 0.003, "lr_min": 0.0003, "warmup_steps": 500, "weight_decay": 0.1, "betas": [0.9, 0.95], "device": "cuda", "git_sha": "abc1234"}
{"event": "train", "step": 100, "tokens": 3276800, "wallclock_s": 21.4, "train_loss": 4.81, "lr": 0.0006, "grad_norm": 1.7, "tokens_per_s": 153000}
{"event": "eval", "step": 500, "tokens": 16384000, "wallclock_s": 98.0, "val_loss": 2.31}
```

`dataset` is `tinystories` or `owt`. `tokens` counts training tokens so far (batch × context × steps). Evaluate on a fixed slice of the validation set (the same slice every time) and always log an eval at the final step. The hyperparameter values above are an example of the format, not a recommendation: finding them is your job.

```bash
python weeks/w09/build/evaluate.py tinystories runs/ts_low.jsonl --low-resource   # Part A
python weeks/w09/build/evaluate.py all --tinystories runs/ts_main.jsonl \
    --owt runs/owt_main.jsonl --modded runs/modded/*.txt                          # Parts B and C
```

`evaluate.py` checks the dataset, vocabulary and architecture in the config line, the token count (within 5% of the budget) and the final validation loss, and prints `build target: PASS` or `FAIL`. It was tested on synthetic logs, including near misses: 1.4601 on TinyStories, 200M instead of 327.68M tokens, `d_model` 768, a 10K vocabulary on OWT, a mean of 3.2805 over three speed-run logs, and an unfinished run all FAIL.

## Part A: practice runs on your own machine (free)

Everything that can break should break here, not on the clock.

1. Tokenize TinyStories and OWT with your Week 8 tokenizer (vocabulary 10,000 and 32,000) into `uint16` arrays and save them as `.npy`. Load them with `np.load(path, mmap_mode="r")`; `get_batch` then reads only the windows it samples. For OWT you need only about 330M training tokens, so tokenize the first 1.5–2 GB of `owt_train.txt` if the whole file is too slow.
2. **Overfit one batch** (A1 §7.2.3): the training loss on a single fixed batch should drop near zero within a few hundred steps. If not, stop and debug.
3. **Low-resource run** (A1 `learning_rate`, low-resource tip): the A1 architecture on 40M tokens, cosine schedule ending exactly at the last step. Target ≤ 2.00.
4. **Learning-rate sweep:** four peak rates spaced by about 3× (for example $10^{-3.5}$ to $10^{-2}$), short runs of 10M tokens each, one of which must diverge. Plot the curves on one figure. This is a shortened version of A1's sweep, which budgets 2 B200-hours; the full sweep is 🔥.
5. **Ablations** at the low-resource scale: remove RMSNorm (`layer_norm_ablation`) and switch to post-norm (`pre_norm_ablation`). Run them in the background while you work on the exercises.

Use `torch.compile(model, backend="aot_eager")` on MPS, and do **not** enable TF32 there; the handout reports silently broken kernels.

## Part B: one H100 for about two hours (💲)

**Before you rent anything:** your training script runs end to end locally, resumes from a checkpoint, writes the JSONL log and evaluates on a fixed validation slice. You have picked the learning rate from Part A (a full-size run usually wants the best small-run rate or slightly lower).

**Provider and price.** [Runpod](https://www.runpod.io/pricing), checked 2026-12-08: H100 SXM $2.69/h on Community Cloud and $4.39/h on Secure Cloud, billed by the second ([pricing docs](https://docs.runpod.io/pods/pricing)). You need at least one hour of credit in the account to start a pod. Alternative: [Lambda](https://lambda.com/pricing), 1×H100 SXM $4.89/h (checked 2026-12-08).

**Plan for the session** (about 2 h, so about **$5.40** on Community or $8.80 on Secure):

1. Start an H100 SXM pod with a recent PyTorch template and a 50 GB container disk. Clone your A1 repository, run `uv run pytest` to confirm the environment, and copy your `.npy` token files up (about 2 GB) with `scp` or `rsync` over the pod's SSH connection. (10 min)
2. **TinyStories, A1 configuration:** vocabulary 10,000, context 256, $d$ = 512, $d_{ff}$ = 1,344, 4 layers, 16 heads, RoPE θ = 10,000, 327,680,000 tokens. Use `torch.set_float32_matmul_precision("high")` and bf16 autocast on CUDA. Check `tokens_per_s` after two minutes and project the run time; the handout expects 20–30 minutes on a B200, and an H100 will be slower (our estimate: up to about 45 minutes; measure it). If the projection is far worse, your data loading or evaluation is the bottleneck (handout §7.2.2): fix that before continuing.
3. **OWT `main_experiment`:** same architecture and the same number of iterations, vocabulary 32,000. Start it as soon as TinyStories finishes.
4. **Generate** 256-token samples from both models (A1 `generate`; temperature and top-p from your `decoding` code). Copy the logs, the samples and the final checkpoints back to your machine, then shut down (checklist below).

## Part C: the modded-nanogpt speed run on 8×H100 (💲)

**Pinned code.** [KellerJordan/modded-nanogpt at `4ea6b93`](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71) (28 September 2026). Its README lists record #92 at **0.665 minutes** (30 August 2026). The current code needs a **CUDA 13 runtime** because its patched FlashAttention-3 kernel links `libcudart.so.13`, and `torch.compile` adds about 7 minutes to the first run.

**Read before you run** (30 min, on your laptop, free). Open [`train_gpt.py`](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/train_gpt.py), [`track_1_short/config.py`](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/config.py) and [`track_1_short/schedule.py`](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/schedule.py) and answer:
1. `get_lr` returns a multiplier. What is it at step 0, from which step does the cooldown start, and where does it end? (The main stages run `NUM_SCHEDULED_ITERATIONS + SCHEDULE_GROWTH_STEPS` steps.)
2. The stage table sets `lr_mul` to $(16/8)^{0.6}$ and $(24/8)^{0.5}$ when the batch doubles and triples. Which scaling rule is this, and how does it differ from the linear rule you may know from SGD?
3. A comment says the record's README gives a floor of 0.20, but `LR_FLOOR = 0.30`. Which one does your run use, and what's the lesson?
4. `get_rail_beta` warms the momentum up from 0.85 to 0.93 over 240 steps. Why would you warm up momentum?
5. From `STAGE_DURATIONS`, the batch sizes and the step counts, how many training tokens does the run see? Compare it with A1's TinyStories budget.

<details><summary>Answers</summary>

1. At step 0 it is stage 1's `lr_mul`, 1.0. The main stages run 1,122 + 52 = 1,174 steps, and `LR_COOLDOWN_FRAC = 0.80`, so the cooldown starts at step `int(1174 × 0.2) = 234` and falls linearly, from the current stage's multiplier, to 0.30 at step 1,174. The 20 extension steps stay at the floor, for 1,194 steps in total.
2. Square-root-style scaling: the rate grows as $(B/B_0)^{0.5}$ to $(B/B_0)^{0.6}$, not $B/B_0$. For adaptive and orthogonalized optimizers the useful rate grows more slowly than the batch, because a bigger batch mostly reduces noise rather than making the step direction longer; past the critical batch size (notes §9) it barely helps at all.
3. The code: 0.30. Read the code, not the README; the log file embeds the exact source of each run so the record is reproducible.
4. Early in training the gradient direction changes quickly, so a long momentum average mixes in stale directions; starting at 0.85 shortens the average (about $1/(1-\beta)$ = 7 steps instead of 14). Same idea as learning-rate warmup.
5. The stage boundaries come out at steps 320, 681, 1,107, 1,174 and 1,194, so 320, 361, 426, 67 and 20 steps at 8, 16, 24, 20 and 8 units of 2,048 tokens on each of 8 GPUs: about 329M tokens. That is almost exactly A1's 327.68M tokens. Same data budget, a GPT-2-small-class model instead of a 17M one, and a far lower loss on harder data: the difference is architecture, optimizer, schedules and systems.

</details>

**Provider and price.** Runpod 8×H100 SXM: 8 × $2.69 = **$21.52/h** on Community Cloud, or 8 × $4.39 = $35.12/h on Secure (checked 2026-12-08). Plan on about 25 minutes: setup and data download 10 min, the first run about 9 min (mostly compilation), two more runs about 3 min each. That is about **$9** on Community or $15 on Secure. Fallback: Lambda 8×H100 at $4.59 per GPU-hour, $36.72/h, about $15 for the same session (checked 2026-12-08).

**Steps.**
1. Deploy an 8×H100 SXM pod. Under **Additional filters → CUDA Versions**, pick hosts with CUDA 13 drivers ([Runpod docs](https://docs.runpod.io/pods/manage-pods)). For the image, use a template with a CUDA 13 runtime, or the base image from the repository's `Dockerfile` (`nvidia/cuda:13.1.1-cudnn-devel-ubuntu24.04`), with a 50 GB container disk. On a bare CUDA image, run `apt-get update && apt-get install -y git python3-venv`, then `python3 -m venv /venv && . /venv/bin/activate` before the commands below.
2. Run the README's commands at the pinned commit:
   ```bash
   git clone https://github.com/KellerJordan/modded-nanogpt.git && cd modded-nanogpt
   git checkout 4ea6b937337a4889b8cfe3f38a93d120048d8f71
   pip install -r requirements.txt
   pip install torch==2.10 --index-url https://download.pytorch.org/whl/cu128
   python data/cached_fineweb10B.py 9          # 900M training tokens; the run uses about 329M
   ./run.sh                                    # torchrun --standalone --nproc_per_node=8 train_gpt.py
   ```
   If the attention kernel fails to download, run `hf auth login` (README). The log goes to `logs/<run_id>.txt`.
3. Run `./run.sh` two more times. Each run's final line is `step:1194/1194 val_loss:… train_time:…ms`. The record sits only 0.001–0.002 below 3.28, and single runs vary, so the target is the **mean** of your three final losses (the speed run's own rule adds a significance test).
4. Copy `logs/*.txt` to your machine (`runs/modded/`), then shut down.

If the kernel can't load because the host has no CUDA 13 driver, don't debug on the clock: terminate, and redeploy with the CUDA-version filter set, or use the README's Docker route on a Lambda instance.

## Shutdown checklist (both sessions)

- [ ] Logs, samples and checkpoints copied to your machine, and opened locally to check they aren't empty.
- [ ] Pod **terminated**, not just stopped: a stopped pod keeps billing for its volume ($0.20 per GB per month on Runpod; terminating deletes it).
- [ ] No network volumes left under Storage (they bill $0.07 per GB per month).
- [ ] Billing page shows no running resources, and the charge matches your estimate. Write the real numbers in your cost table.
- [ ] On Lambda: instance terminated, and no persistent filesystems left.

## Write-up questions

1. **Learning rate.** Your best peak rate, and the lowest rate that diverged. How far apart are they? Relate this to the edge of stability (notes §3.1).
2. **MFU.** Your H100 TinyStories tokens/s, and MFU at $1.117\times10^8$ FLOPs per token on 989 TFLOP/s (notes §5.2). Why is it so low, and what two changes would raise it most?
3. **TinyStories vs OWT** (A1 `main_experiment`). Why is the OWT loss so much higher for the same model and compute, and why are the samples less fluent? Why can't you compare the two losses directly (think about the vocabulary)?
4. **Ablations.** What did removing RMSNorm and switching to post-norm do to stability and final loss, and at which learning rate?
5. **Speed run.** Your mean final loss and best `train_time`, against the record's 0.665 min. Find the stage switches in your log. Name three techniques from the records table that you now understand and one you don't yet.
6. **Cost.** A table of GPU-hours and dollars, estimate against actual.

## Rubric

| Criterion | Weight | Full marks |
|---|---|---|
| Correctness | 25% | A1 tests for §4–5 pass; the log follows the format; evaluation uses a fixed held-out slice; checkpoints resume |
| Targets | 35% | `evaluate.py all` prints `build target: PASS`, and the Part A low-resource run passes |
| Experiment log | 20% | every run listed with its config, curves against steps and wall-clock time, the sweep with a divergent run, both ablations |
| Write-up | 20% | all six questions answered with your numbers; the cost table matches the billing page |

## 🔥 Stretch

- The full A1 `learning_rate` sweep and `batch_size_experiment` at the full 327.68M-token budget, from batch size 1 up to the memory limit.
- The `no_pos_emb` (NoPE) and `swiglu_ablation` ablations.
- Swap AdamW for Muon (your Exercise 8, or `torch.optim.Muon` with `adjust_lr_fn="match_rms_adamw"`) on the hidden matrices, keeping AdamW for embeddings, the head and the gains (Exercise 3). Same tokens, same learning rate: what changes?
- Replace cosine with WSD and a 1-sqrt cooldown (Exercise 1), and branch two cooldowns from one stable-phase checkpoint.
- Measure the gradient noise scale during your TinyStories run (Exercise 9) and compare it with your batch-size results.
- Enter the [A1 leaderboard](https://github.com/stanford-cs336/assignment1-basics-leaderboard) rules on OWT (45 minutes on a B200 there; use the same wall-clock limit on your GPU and say so).

## Unverified

- H100 run times for Part B are estimates. The handout gives B200 times only; measure tokens/s early and stop if the projection exceeds your budget.
- The Part C session length is an estimate from the README (about 7 min of compilation) and the record time.
- We did not launch a CUDA 13 image on a live Runpod 8×H100 pod. The CUDA-version filter and the image are documented; the fallback is in Part C.
