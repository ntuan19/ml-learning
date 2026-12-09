# Week 18 build: flow matching on CIFAR-10, from a published checkpoint to your own model

**Time:** 6.5 h of your time (Thu 1.25 h, Fri 0.75 h, Sat 1.5 h, Sun 3 h), plus GPU wall-clock that runs while you do other work · **Compute:** a free Colab or Kaggle GPU (T4 or P100 class). GPU times below are estimates from a FLOP count, not measurements: time the first chunk and scale · **Cost:** $0

## Goal and why it matters

A generative model is only as good as the number you can trust it by, and on CIFAR-10 that number is FID. FID is easy to get wrong: the wrong reference split, the wrong Inception port, too few samples, a sampler that evaluates the network at the wrong time, or a pixel conversion that wraps 256 around to 0. Each of these moves the score by more than the gaps papers argue about. So this build has two parts.

- **Part A (the graded target).** Load the released TorchCFM I-CFM checkpoint (Tong et al. 2023), sample 50,000 images with **your** Euler step and **your** pixel conversion, and score them with the same FID protocol the paper used. If your pipeline is right you reproduce the paper's number. If anything is off, you will see it.
- **Part B (your own model, report only).** Train the starter's 6.1M-parameter U-Net with your flow-matching loss on CIFAR-10, then measure how FID depends on the number of sampling steps, the solver and the EMA weights, and compare it with the big model from Part A.

You finish with a sampler and an evaluation pipeline you trust, and a measured feel for the trade-off every image and video system tunes in 2026: quality against network evaluations per sample.

## Setup

Work in a Colab or Kaggle notebook with a GPU. Copy `weeks/w18/build/starter.py` and `weeks/w18/build/evaluate.py` into the notebook's working folder (upload them, or put them on Google Drive and mount it). Keep outputs on Drive so a disconnect doesn't lose them.

```bash
pip install torchcfm==1.0.7 clean-fid==0.1.35          # torchcfm for Part A; clean-fid scores both parts
wget https://github.com/atong01/conditional-flow-matching/releases/download/1.0.4/cfm_cifar10_weights_step_400000.pt   # 572 MB
```

`starter.py` has the CIFAR-10 loader (it downloads the official 163 MB archive once and checks its MD5), a DDPM-style U-Net, the training loop with mixed precision, EMA, resumable checkpoints, the TorchCFM loader and the command line. Fill in every TODO (each raises `NotImplementedError`):

| TODO | What | Check it against |
|---|---|---|
| 1 `flow_matching_loss` | Draw x0 ~ N(0, I) and one t per image (uniform or logit-normal), build x_t = (1 − t) x0 + t x1, regress on x1 − x0 | Exercise 5, and the `debug_cfm_batch` drill: one x0 for both |
| 2 `ema_update` | ema ← decay · ema + (1 − decay) · weights, in place; copy buffers | a hand case: decay 0.75, ema 0, weights 1 → 0.25 |
| 3 `velocity_step` | One Euler, midpoint or Heun step from t to t + h | Exercise 6: the call times and the NFE count |
| 4 `to_uint8` | Clamp to [−1, 1] **first**, then map to [0, 255] and round | −1.5 → 0, 0 → 128, 1.2 → 255 |

`evaluate.py` is complete. It computes FID with clean-fid's `legacy_tensorflow` feature extractor and its precomputed statistics of the 50,000 CIFAR-10 training images, as TorchCFM's `compute_fid.py` does. One difference: it computes the Fréchet distance itself, with the symmetric eigendecomposition from Exercise 10, because clean-fid 0.1.35 calls `scipy.linalg.sqrtm(..., disp=False)` and SciPy 1.18 rejects that argument with a `TypeError` (checked 2026-12-08).

## Deliverables

1. `starter.py` with the four TODOs done.
2. **Part A:** `repro.npz` (50,000 images) and the `evaluate.py --reproduce` output in your journal.
3. **Part B:** `ckpt.pt` and `train_log.json` from your training run, the `samples*.npz` files from the experiments, and the experiment table below.
4. A one-page write-up: the Part A result, the Part B table, one figure (FID against NFE for your model and for the TorchCFM model, log-scale x axis), a 10 × 10 grid of your samples, and your answers to the questions in "Experiments".

## Part A: reproduce a published FID with your sampler

```bash
python starter.py reproduce --ckpt cfm_cifar10_weights_step_400000.pt --out /content/drive/MyDrive/w18 --fp16
python evaluate.py --samples /content/drive/MyDrive/w18/repro.npz --reproduce
```

`reproduce` builds TorchCFM's `UNetModelWrapper` exactly as the repo's `examples/images/cifar10/compute_fid.py` does (128 channels, multipliers 1, 2, 2, 2, attention at 16 × 16, 4 heads of 64 channels), loads the EMA weights, wraps the model so your sampler can call it as `model(x, t)`, and runs **your** `velocity_step` with Euler and 100 steps from t = 0 (noise) to t = 1 (data). It writes the images in chunks of 2,500 to a parts folder named after the settings (for example `repro_parts_euler100_seed0_fp16_chunk2500/`) and skips finished chunks when you rerun the same command, so a disconnected session loses at most one chunk.

**GPU time (estimate, measure it).** The model costs about 12 GFLOP per forward pass by the count for a U-Net of this shape, so 50,000 images × 100 steps is about 62 PFLOP. On a T4 that is several hours in fp32 and roughly 1–1.5 h with `--fp16` autocast, if the GPU sustains 40% of its fp32 peak or 20% of its fp16 tensor-core peak. Those utilizations are guesses. The first chunk prints its time; multiply it by 20.

**fp16 is not what the paper used.** Table 5 of the paper is fp32. The `--fp16` flag keeps the state x in fp32 and runs the network in fp16. Its effect on FID was not measured for this handout. If an fp16 run misses the target, rerun one chunk in fp32 and compare before you debug anything else.

### Target and how it is measured

`python evaluate.py --samples repro.npz --reproduce` checks the file (uint8, shape (N, 32, 32, 3), N ≥ 50,000, method `euler`, NFE = 100), scores the first 50,000 images and prints `PASS` or `FAIL`. Exit code 0 or 1.

| Check | Target |
|---|---|
| FID-50k against the CIFAR-10 training set (clean-fid `legacy_tensorflow`), I-CFM checkpoint, Euler with 100 steps | **≤ 4.8** |

**How the target was set.** It is taken from a cited source, not calibrated on this machine. Tong et al. (2023), *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport* ([arXiv:2302.00482](https://arxiv.org/abs/2302.00482), TMLR), Table 5, report FID **4.461** for I-CFM with Euler and 100 steps (3.643 with Euler 1,000 and 3.659 with adaptive dopri5). The TorchCFM repo's [CIFAR-10 README](https://github.com/atong01/conditional-flow-matching/tree/df912a8417e345a1aa2a141644963919e37c9a3a/examples/images/cifar10) releases these 400k-step weights "for easy reproducibility of our results" and computes FID with clean-fid in `legacy_tensorflow` mode against the training split. The margin of 0.34 above 4.461 is a judgment call that covers three things: the paper's own Figure 3 (right) plots I-CFM at 100 NFE at about 4.38, so the same model's FID already varies by about 0.1 between its table and its figure; clean-fid's README reports standard deviations of 0.06 to 0.30 over 10 runs for 10k-sample CIFAR-10 FIDs; and the fp16 option above is untested. It could not be calibrated locally: the course machine sustains about 83 GFLOPS on two CPU threads, so 62 PFLOP would take over a week.

**Near-misses this target catches** (numbers from the cited sources; this handout did not run them; the Fig. 3 values are the plotted points of the figure's SVG in the [arXiv HTML version](https://arxiv.org/html/2302.00482), read to two decimals):

| Mistake | What you would see | Source |
|---|---|---|
| 50 Euler steps instead of 100 | about 5.29 (the paper's Fig. 3, right, I-CFM at 50 NFE): FAIL. `evaluate.py --reproduce` also refuses any file with NFE ≠ 100 | Tong et al. 2023, Fig. 3 |
| 10 or 20 Euler steps | about 13.6 and 8.0 | Tong et al. 2023, Fig. 3 |
| FID against the 10,000 test images | higher on the same samples: DDPM reports 3.17 against train and 5.24 against test | Ho et al. 2020, §4.1 |
| `mode="clean"` instead of `legacy_tensorflow` | a different number for the same images: 11.07 legacy against 12.96 clean for one StyleGAN2 CIFAR-10 model | [clean-fid README](https://github.com/GaParmar/clean-fid/tree/e88c4d6269a4bbf04c04deeb578475b57719acee) |
| 10,000 samples instead of 50,000 | biased upward (notes §7); `--reproduce` refuses fewer than 50,000 | notes §7 |

Bugs in your own TODOs, such as evaluating Euler at t + h or converting to uint8 without clamping (values above 1 wrap around to dark pixels), also raise FID, but by how much was not measured here, so there is no number to quote. Your Part A result is the measurement.

**What was tested locally.** `evaluate.py` was run on dummy files: a 4.461 result passes, 4.8 passes, 5.285 (the 50-step value) fails, 10,000 images, NFE 50, Heun, float32 images, channels-first images, constant images and a missing file are all refused, and without clean-fid it prints a clear FAIL. Its Fréchet distance matches `scipy.linalg.sqrtm` to 1e-8 relative on full-rank covariances. The clean-fid feature path itself needs a GPU and the downloads, so it was not run on the course machine. The `reproduce` command was smoke-tested on CPU with a stand-in network, not with the real checkpoint.

## Part B: your own flow-matching model

```bash
python starter.py train --out /content/drive/MyDrive/w18                    # 30,000 steps, resumable
python starter.py sample --out /content/drive/MyDrive/w18 --n 10000 --steps 50 --samples /content/drive/MyDrive/w18/euler50.npz
python evaluate.py --samples /content/drive/MyDrive/w18/euler50.npz          # prints REPORT FID-10k = ...
```

The default model is a DDPM-style U-Net with 64 base channels, resolutions 32, 16 and 8, attention in the 8 × 8 middle, and 6.1M parameters (DDPM's CIFAR-10 model has 35.7M). Training uses Adam at 2e-4 with 500 warmup steps, batch 128, random horizontal flips, gradient clipping at 1.0, EMA 0.999 and fp16 autocast on CUDA, the TorchCFM recipe scaled down. At about 8.5 GFLOP per image per training step, 30,000 steps is about 33 PFLOP: an hour or two on a T4 if fp16 autocast sustains 5–10 TFLOPS (an estimate; `train_log.json` records seconds every 100 steps, so check it after 1,000 steps). The run resumes from `ckpt.pt` if the session drops.

**There is no pass/fail for Part B.** No source reports FID for a 6M-parameter flow model trained for 30,000 steps, and a training run this size can't be calibrated on the course machine, so any threshold would be invented. You are graded on the experiments and the write-up.

### Experiments (log every number)

FID-10k below means `evaluate.py` in report mode on 10,000 samples, against the training-set statistics. It is biased upward relative to FID-50k (notes §7), so compare FID-10k only with FID-10k.

1. **Steps and solvers.** For your EMA model, measure FID-10k for Euler with 10, 20, 50 and 100 steps, and Heun with 5, 10, 25 and 50 steps (10, 20, 50 and 100 NFE). Plot FID against NFE on a log x axis. At equal NFE, which solver wins, and does the answer change between 10 and 100 NFE? Relate it to Exercise 6 and notes §6: what does a first-order solver do to samples when the paths curve?
2. **EMA against raw weights.** Euler 50 with `--raw` against the EMA weights. Explain the gap with what EMA averages over.
3. **Small against big.** Run `reproduce --n 10000 --steps 10` and `--steps 50` on the TorchCFM checkpoint, each with its own `--samples` file, and score them with `evaluate.py` in report mode. Add both points to your plot. How much of the gap between your model and the 128-channel TorchCFM U-Net is the sampler, and how much the network?
4. **Samples.** Show a 10 × 10 grid at Euler 10 and at Euler 100 from the same noise (same `--seed`). Describe the difference in one paragraph. Notes §6 shows that one Euler step from pure noise returns the data mean: connect that to what you see at 10 steps.
5. **Loss curve.** Plot `train_log.json`. Why doesn't the flow-matching loss go to zero even for a perfect model? (Hint: the target x1 − x0 is random given x_t; notes §4.)

### Experiment table

| Weights | Sampler | Steps | NFE | FID-10k | Sampling time for 10k |
|---|---|---|---|---|---|
| yours, EMA | Euler | 10, 20, 50, 100 | | | |
| yours, EMA | Heun | 5, 10, 25, 50 | | | |
| yours, raw | Euler | 50 | | | |
| TorchCFM I-CFM | Euler | 10, 50 | | | |

## Grading rubric (100 points)

| Area | Points | Full marks when |
|---|---|---|
| Correctness | 35 | The four TODOs match their checks: one x0 for both x_t and the target, t broadcast per image, EMA in place with buffers copied, the solver evaluates at the right times, the uint8 conversion clamps before casting |
| Target met | 25 | `evaluate.py --reproduce` prints `PASS` on 50,000 Euler-100 samples from your sampler |
| Experiment log | 20 | Every row of the experiment table filled in, with the plot and the sample grids |
| Write-up | 20 | Answers each question in "Experiments" with a measurement or a derivation, and states what was fp16 and what was fp32 |

## 🔥 Stretch goals

- **Minibatch OT pairing (OT-CFM).** Re-pair each batch with your Exercise 8 before building x_t, retrain, and repeat experiment 1. Tong et al. report the biggest gains at low NFE. In 3,072 dimensions with batches of 128, how much does the pairing shorten the average pair distance (notes §6 has the measurement for random Gaussians)?
- **Logit-normal times.** Train with `--t-sampling logit_normal` (Esser et al. 2024) and compare experiment 1.
- **Adaptive solver.** Add a dopri5 option with `torchdiffeq.odeint` (atol = rtol = 1e-5, as both flow-matching papers use) and report FID together with the average NFE it chooses.
- **Class conditioning and guidance.** Add a label embedding with 10% label dropout and sample with classifier-free guidance, v = v_uncond + w (v_cond − v_uncond), at w = 0, 1, 2 and 4. Score each w and describe what happens to diversity.
- **The real floor.** Score 10,000 real CIFAR-10 test images with `evaluate.py` in report mode. That is the FID-10k a perfect model would get at this sample size.
