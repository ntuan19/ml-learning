# Week 5 build: an airbench-style CIFAR-10 speed run on a free T4

**Time:** 7.75 h (Sat 4.75 h, Sun 3 h), plus the 3-hour exam on Sunday · **Compute:** a free Google Colab T4 GPU · **Cost:** $0

## Goal and why it matters

In 2024 Keller Jordan published *airbench* ([arXiv:2404.00498](https://arxiv.org/abs/2404.00498)): a 1.97M-parameter convnet that reaches 94.01% mean test accuracy on CIFAR-10 in 3.83 seconds on one A100, in under 10 epochs. The paper's own baseline, the same network with a plain recipe, needs 45 epochs for the same accuracy. Nothing in airbench is exotic. It is this week's material, done carefully: whitening the input (conditioning), BN with the right momentum, Nesterov SGD with hyperparameters decoupled from the batch size and the momentum, a triangular schedule, label smoothing, weight averaging (Lookahead), test-time augmentation and a smarter flip. Each trick is worth a few epochs, and the paper's §3 measures exactly how many.

You reimplement it from the paper and your exercises, show that your version matches the original's accuracy and speed on the same GPU, then take it apart one trick at a time and measure what each one buys. That habit, "match a reference, then ablate", is how you will work on every model in this course.

## What you start from

`weeks/w05/build/starter.py` gives you the CIFAR-10 loader (no torchvision needed), device selection, GPU-correct timing, the training loop, logging, the warm-up run and the output files. It imports your Exercises 2, 5 and 9 from `weeks/w05/exercises.py`. You fill in the TODOs, each of which raises `NotImplementedError` until you do:

| TODO | What | Paper |
|---|---|---|
| `Conv.reset_parameters` | Dirac initialization: the first $C_\text{in}$ filters copy the input | §3.3 |
| `ConvGroup.forward` | conv → max-pool → BN → GELU → conv → BN → GELU | §3.1, App. A |
| `make_net` | whitening conv (24 channels) → GELU → 3 conv groups (64, 256, 256) → max-pool → linear → × 1/9 | §3.1, App. A |
| `init_whitening` | Copy your Exercise 9 filters into the first conv and freeze them | §3.2 |
| `make_optimizer` | Nesterov SGD with airbench's "per 1024 examples" learning rate and decay, and 64× the learning rate for BN biases | §3.1, §3.4 |
| `lr_multiplier` | The triangular schedule: 0.2 → 1.0 over the first 23% of steps, then down to 0.07 | §3.1 |
| `Lookahead.update` | Every 5 steps, pull every floating-point tensor of the state toward a slow copy, then restart from it | §3.4 |
| `epoch_images` | One epoch of augmented images with your Exercise 5: random translation by up to 2 pixels, and the alternating flip | §3.1, §3.6 |
| `infer` | Logits with multi-crop TTA: 6 views weighted 0.25, 0.25 and 4 × 0.125 | §3.5 |

The docstrings and the code reading of `airbench94.py` (notes §10–12) tell you everything else. Don't change the output file names: `evaluate.py` relies on them.

## Setup on Colab

```bash
# On your machine: pack the three files the build needs.
cd ~/ml-learning
zip -j w05_build.zip weeks/w05/build/starter.py weeks/w05/build/evaluate.py weeks/w05/exercises.py
```

In a new Colab notebook, choose **Runtime → Change runtime type → T4 GPU**, upload `w05_build.zip`, then:

```bash
!mkdir -p /content/w05 && unzip -o w05_build.zip -d /content/w05
%cd /content/w05
!nvidia-smi --query-gpu=name --format=csv            # expect Tesla T4
!python starter.py --data /content/data --download --runs 1 --tag smoke   # first full run
```

`starter.py` finds `exercises.py` next to itself and writes to `/content/w05/out/`. Colab's free tier can disconnect, so after each configuration copy `out/` to Google Drive (or download it). On a Mac you can practice end to end with MPS in fp32 (`--device mps`), at about 6 minutes per run, but timing only counts on the GPU you measured the reference on.

## Step 0: time airbench94.py on your GPU (0.5 h, do this first)

The time target is relative: your mean time per run must be at most 1.5 × the mean time of airbench's own `legacy/airbench94.py` on the same GPU model. Measure it in the same Colab session you use for your runs:

```bash
!git clone https://github.com/KellerJordan/cifar10-airbench /content/cifar10-airbench
%cd /content/cifar10-airbench
!git checkout 4c1b6d1e3889b037efadcfd5c0ea65b246592362
!sed -i 's/range(25)/range(6)/' legacy/airbench94.py   # 6 runs instead of 25
!python legacy/airbench94.py | tee /content/w05/airbench_reference.log
```

Each run ends with a row whose `epoch` column says `eval`; its last column, `total_time_seconds`, is that run's time. **Drop the first run**: it includes cuDNN's autotuning, the same reason your starter does an untimed warm-up run. Write the other five into `reference.json`:

```python
import json, torch
secs = [...]   # total_time_seconds of runs 1-5 (not run 0), copied from the log
json.dump({"script": "legacy/airbench94.py", "gpu": torch.cuda.get_device_name(), "seconds": secs},
          open("/content/w05/out/reference.json", "w"), indent=1)
```

Also note the `Mean:` accuracy line the script prints at the end. On a T4 it should be close to 94.0%: that is your evidence that the GPU and software stack can reproduce the paper.

## Deliverables

1. `starter.py` with every TODO done, and Exercises 2, 5 and 9 passing their tests.
2. In `out/`: 5 runs of your main configuration (`--runs 5`, seeds 0–4, tag `main`), `reference.json`, and one or more runs of each ablation below, each under its own `--tag`.
3. `airbench_reference.log` from Step 0.
4. A write-up in your journal, about one page: the results table, the ablation ladder, and your answers to the questions under "Ablations".

## Target and how it is measured

```bash
python starter.py --data /content/data --runs 5            # tag "main", seeds 0-4
python evaluate.py --data /content/data                    # reads out/, PASS/FAIL
```

`evaluate.py` recomputes every accuracy from your saved predictions and the true CIFAR-10 test labels, so a reported number that doesn't match its predictions fails. It checks:

| Check | Target |
|---|---|
| Runs of the `main` configuration with distinct seeds | ≥ 5 |
| Mean test accuracy with TTA, recomputed from `preds_main_seed<k>.npy` | **≥ 93.90%** |
| Epochs per run | ≤ 10 |
| All runs on one GPU model, and `reference.json` from the same model with ≥ 3 runs | yes |
| Mean seconds per run | **≤ 1.5 × the mean of `reference.json`** |

It prints one line per check, then `build target: PASS` or `FAIL`, and exits with 0 or 1. Use `--out DIR` and `--tag NAME` to grade another folder or configuration. `--accuracy-only` skips the time check for practice runs on a Mac, and can never PASS.

**About the test set.** CIFAR-10 has no official validation split, and airbench reports test accuracy because its hyperparameters are fixed in advance. So does this build: you reproduce a published recipe and ablate it, you don't tune it. If you tune anything (the stretch goals invite it), hold out 5,000 training images as a validation set, tune on those, and run the test set once at the end, as A2 Q4 asks.

**Why 93.90% and not 94.00%.** airbench94 averages 94.01% with a run-to-run standard deviation of 0.128% (paper Table 4, n = 10,000 runs). The mean of 5 runs of a *perfect* reimplementation therefore has a standard deviation of $0.128/\sqrt 5 = 0.057\%$. It lands below 94.00% about 43% of the time, so a 94.00% target would fail a faithful build almost half the time. It lands below $94.01 - 2\times 0.057 = 93.90\%$ only about 3% of the time. A build that is genuinely 0.1% worse than airbench (a missing trick, a subtle bug) fails about half the time, and anything 0.2% worse almost always fails.

**Why ≤ 1.5 ×.** The starter keeps the schedule update and Lookahead in Python, and your Exercise 5 crop is a gather rather than airbench's per-shift slicing. That costs some overhead, but not 50%. Missing synchronization, a CPU–GPU copy inside the step loop or an fp32 model on the T4 cost much more.

## How the target was calibrated

The reference solution (`solutions/weeks/w05/build/starter.py`) was run on an M3 Pro laptop with MPS in fp32, on a GPU shared with other work, and graded with `evaluate.py --accuracy-only`:

| Configuration | Seeds | Test accuracy (TTA) | Seconds per run | Against 93.90% |
|---|---|---|---|---|
| `main` (all tricks) | 0, 1 | 94.11%, 94.01% (mean 94.06%) | 380, 360 | passes |
| `main` without TTA (the same runs' final accuracy without TTA) | 0, 1 | 93.42%, 93.33% | | fails |
| `--no-whiten` | 0 | 92.92% | 474 (shared GPU: times are noisy) | fails |
| random flip instead of alternating (paper Table 1, not rerun here) | n = 10,000 runs in the paper | 93.92% | | borderline: passes about 64% of the time |

The MPS runs match the paper's 94.01% within their noise, and the plausible near-misses (no TTA, no whitening) fail the target clearly. Dropping the alternating flip is worth only 0.09%, so it sits right at the line. That is why the ablation log, not the target alone, is what shows you implemented it. `evaluate.py` itself was tested on synthetic outputs: a correct set passes, and a mean of 93.85%, a mean of 93.76%, a run whose reported accuracy doesn't match its predictions, only 4 seeds, a missing `reference.json`, a reference from another GPU, 1.6× the reference time and 12 epochs all fail.

**Not calibrated here:** the T4 times. `airbench94.py` needs CUDA, and none was available when this handout was written, so the 1.5 × factor rests on the reasoning above, not on a measured T4 run. If your faithful implementation misses it by a small margin, profile before you optimize (`torch.profiler`, or time one epoch with and without Lookahead) and write down what you found.

## Ablations (one or two seeds each; log them)

Run each from the full configuration, removing one trick, in the order of the paper's §3:

```bash
python starter.py --data /content/data --runs 2 --no-altflip    --tag no_altflip
python starter.py --data /content/data --runs 2 --tta 1         --tag tta_mirror
python starter.py --data /content/data --runs 2 --tta 0         --tag no_tta
python starter.py --data /content/data --runs 1 --no-lookahead  --tag no_lookahead
python starter.py --data /content/data --runs 1 --no-scalebias  --tag no_scalebias
python starter.py --data /content/data --runs 1 --no-dirac      --tag no_dirac
python starter.py --data /content/data --runs 1 --no-whiten     --tag no_whiten
python starter.py --data /content/data --runs 2 --epochs 8      --tag epochs8
python evaluate.py --data /content/data --tag no_whiten --accuracy-only   # per-configuration accuracy
```

Put the results in one table: configuration, seeds, mean accuracy (and the spread), mean seconds. Then answer:

1. Rank the tricks by the accuracy they cost when removed. Does your ranking match the paper's epoch ladder (45 → 21 → 18 → 13.5 → 12.0 → 10.8 → 9.9, notes §10)? Where it doesn't, is the difference larger than the run-to-run noise?
2. Whitening matters most. Explain why with conditioning: what does the first trainable layer see with and without it?
3. Without TTA, how much accuracy do you lose, and how much time do you save? Is TTA worth its cost under this target?
4. With `--epochs 8`, how much accuracy do you lose, and how many seconds do you save? Fit the trade-off and estimate the epochs your build needs for a 94.00% mean.
5. Your final training loss is around 0.95 (the calibration runs end near it). Why can't it go below 0.867 nats? (Exercise 2's test is the hint.)

## Grading rubric (100 points)

| Area | Points | Full marks when |
|---|---|---|
| Correctness | 30 | every TODO done; Exercises 2, 5 and 9 pass; the whitening filters are frozen; BN statistics stay in fp32; timing synchronizes before reading the clock and excludes the warm-up run |
| Target met | 30 | `evaluate.py` prints `build target: PASS` |
| Experiment log | 25 | Step 0's log, then the ablation table with numbers, seeds and spreads, compared with the paper's §3 |
| Write-up | 15 | answers the five questions with measurements and this week's theory (conditioning, BN, averaging, TTA), and says honestly where your build differs from airbench |

## 🔥 Stretch goals

- **Beat 94.00% with confidence.** Run 25 seeds of `main` and report the mean with a 95% confidence interval (standard error about $0.128/5 = 0.026\%$). Does it clear 94.00%?
- **Fewer epochs.** Get a 5-seed mean ≥ 93.90% in ≤ 9 epochs by retuning the schedule and the Lookahead decay on a 5,000-image validation split, then confirm on the test set once. Report what you changed and the cost in seconds.
- **Muon.** The repo's `airbench94_muon.py` replaces SGD with Muon for the conv filters (Week 9). Port it into your build and compare epochs to 94%.
- **`torch.compile`.** airbench's `legacy/airbench94_compiled.py` reaches 94.01% in 3.29 s against 3.83 s uncompiled on the A100. Compile your model and measure the change on the T4, counting the compile time honestly.
- **airbench96.** The paper's 96.05% variant (§4) adds 12-pixel Cutout, 40 epochs, a third conv per block, widths 128, 512 and 512, a residual connection across the last two convs of each block, and a 0.78× learning rate. Read `legacy/airbench96.py`, find each change, and run it once on the T4.
