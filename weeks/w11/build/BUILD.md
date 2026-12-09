# Week 11 build: modernize your model, then predict a run you haven't trained

**Time:** 20 h of the week's 22 h assignment-and-build block (A3 `chinchilla_isoflops` takes the other 2) · **Compute:** your Mac (MPS) or CPU, about 3.9 PFLOP of training in all (about 7 h on 2 CPU threads; measure your own speed in Setup step 4) · **Cost:** $0

## Goal and why it matters

A frontier lab can't afford to train its flagship model twice. So before the big run it trains dozens of small ones, fits a scaling law, and bets the budget on the law's prediction: this size, these tokens, this loss. If the held-out loss lands where the law said it would, the method works and the big run is safe. If it misses, something is wrong with the data, the FLOP count, the schedule or the code, and you find out for the price of a small run.

This build does both halves of that job at laptop scale, with your own Assignment 1 model on TinyStories.

- **Part A, the architecture ladder.** You start from a GPT-2 block and add the 2026 changes one at a time (RMSNorm, RoPE, SwiGLU, QK-norm, GQA, MoE), at fixed width, depth, data and steps, and you measure what each one buys against run-to-run noise.
- **Part B, the compute-optimal sweep.** You train five sizes at each of three FLOP budgets, find the IsoFLOP minima (Chinchilla Approach 2, Exercise 6), fit the loss surface (Approach 3, Exercise 9), and write down the predicted loss of the compute-optimal model at a budget about 3× past your largest. Then you train that model and see how close you were.

**Why this replaces CS336 A3's main problem.** A3's `scaling_laws` problem (50 points) runs experiments through a training API at `hyperturing.stanford.edu:8000` that needs an 8-digit Stanford student ID (`A3_API_KEY`); from outside Stanford it doesn't answer (checked 2026-12-08), and the repo's "for non-students" path needs Modal and a copy of tokenized DCLM data. Part B is the same exercise (choose runs under a budget, fit a law, predict size and loss, get graded on the prediction) with your own model and a compute budget you pay for in laptop time.

## Setup

You need your Week 8 outputs, `weeks/w08/build/out/ts_train.npy` and `ts_valid.npy` (TinyStories V2 encoded with your A1 10K tokenizer, uint16). `starter.py` reads them by default. If you skipped Week 8, encode `TinyStoriesV2-GPT4-train.txt` and `-valid.txt` with your A1 `Tokenizer.encode_iterable` into those two files first (Week 8 BUILD.md explains how). Part B's largest run ($d$ = 64 at $3\times10^{14}$) needs about 62M training tokens; the full train file has about 541M.

Fill in every function in `weeks/w11/build/starter.py` that raises `NotImplementedError`. Copy your A1 modules where the TODO says so, and your Exercise 1, 4, 5, 7 and 8 code for the rest. Don't change the logged field names, the configs or the drivers: `evaluate.py` reads the log and recomputes the FLOPs from the configs.

Before any long run, do this smoke test (about 15 minutes):

1. `python -m pytest weeks/w11 -q`: all pass. The build uses the same math.
2. Parameter counts. For every dense rung, the module's parameter count must equal `flop_params(cfg)` plus the embeddings:

   ```bash
   python - <<'EOF'
   import sys; sys.path.insert(0, "weeks/w11/build"); import starter as S
   for name, c in S.LADDER[:6]:
       m = S.TransformerLM(c)
       extra = c.vocab_size * c.d_model + (c.context * c.d_model if c.pos == "learned" else 0)
       assert sum(p.numel() for p in m.parameters()) == S.flop_params(c) + extra, name
   print("parameter counts OK")
   EOF
   ```

3. RoPE. Your `apply_rope` must equal Exercise 4's `rope(x, positions, interleaved=False)` on random input (the build uses the half-split layout; notes §3.3).
4. Speed. Train the R3 configuration for 20 steps and time it:

   ```bash
   python - <<'EOF'
   import sys; sys.path.insert(0, "weeks/w11/build"); import starter as S
   tr, va = S.load_tokens(str(S.W8_OUT / "ts_train.npy")), S.load_tokens(str(S.W8_OUT / "ts_valid.npy"))
   r = S.train_run(dict(S.LADDER)["R3_swiglu"], tr, va, 20 * S.BATCH * S.CONTEXT, lr=2e-3, log_every=5)
   print(r["val_loss"], r["tokens_per_s"], "tok/s,", r["flops"] / r["seconds"] / 1e9, "GFLOP/s")
   EOF
   ```

   The validation loss should already be well below $\ln 10000 = 9.21$ (the reference reached 5.64 after 20 steps on CPU). Divide the FLOP totals in "Compute and runtime" by your GFLOP/s to plan the week.
5. Memory. Watch the process in Activity Monitor during step 4. With the default `--micro-batch 16` the reference peaked at 1.4 GB on CPU (this step 4 run, measured with `/usr/bin/time -l`). If you run out of memory, pass `--micro-batch 8`; the gradient is the same.

## Part A: the architecture ladder

`python weeks/w11/build/starter.py ladder` trains these nine runs, each for 200 optimizer steps of 64 × 256 tokens (3.28M tokens), peak learning rate 2e-3, warmup 5%, cosine to 10%, AdamW (0.9, 0.95), weight decay 0.1, clipping 1.0. All rungs share $d = 192$, 4 layers, 6 query heads of size 32, context 256 and the 10K vocabulary; each adds one change to the rung above.

| Rung | Change | Why it exists |
|---|---|---|
| `R0_gpt2` | LayerNorm, learned absolute positions, GELU MLP with $d_{ff} = 4d = 768$ | the 2019 baseline |
| `R1_rmsnorm` | RMSNorm instead of LayerNorm | cheaper, same quality (notes §4) |
| `R2_rope` | RoPE instead of learned positions | relative positions, length behavior (§3) |
| `R3_swiglu` | SwiGLU with $d_{ff} = 512$ (same 294,912 FFN parameters) | the gate, at equal parameters (§5); this is your A1 model |
| `R4_qknorm` | RMSNorm on each head's q and k | bounded logits, stability (§4) |
| `R5_gqa` | 2 KV heads for the 6 query heads | 3× smaller KV cache (§6.1) |
| `R6_moe` | 8 experts of width 256, top-2, sigmoid router, bias balancing ($\gamma = 10^{-2}$; DeepSeek-V3 used $10^{-3}$, see Calibration) | 4× the FFN parameters at the same active FLOPs (§7) |
| `R3_swiglu_seed1`, `_seed2` | R3 again with seeds 1 and 2 | run-to-run noise |

In the write-up, answer for each rung: did it help, by how much, and is that more than two seed standard deviations? Then say which changes you expect to matter more at scale and why (QK-norm, GQA and MoE exist mostly for reasons this scale can't show).

## Part B: the compute-optimal sweep and the prediction

1. `starter.py sweep` trains five sizes at each budget, with a fixed aspect ratio (head size 32, $n_{layers} = n_{heads} = d/32$, SwiGLU, QK-norm), each for exactly $D = C / \text{FLOPs per token}$ tokens with its own cosine schedule:

   | Budget $C$ | widths $d$ | $N_{flop}$ range |
   |---|---|---|
   | $3\times10^{13}$ | 32, 64, 96, 128, 160 | 0.33M–3.19M |
   | $10^{14}$ | 32, 64, 96, 128, 160 | 0.33M–3.19M |
   | $3\times10^{14}$ | 64, 96, 128, 160, 192 | 0.75M–4.58M |

   FLOPs per token are $6N_{flop} + 12LTd$ (notes §1.2), with the LM head counted in $N_{flop}$ and the input embedding left out. At $d = 32$ the LM head is 97% of the model, which is exactly the regime where Kaplan-style counting goes wrong (notes §2.7).
2. `starter.py fit` writes `out/prediction.json`: the IsoFLOP vertices, the power law $N_{opt} = kC^a$, the width whose $N_{flop}$ is closest to $N_{opt}(10^{15})$, its token count, the Approach 3 fit and the predicted loss of that model at $C = 10^{15}$. Commit to it before you go on: `evaluate.py` checks that the prediction's timestamp is earlier than the held-out run's start.
3. `starter.py holdout` trains that one model at $10^{15}$ FLOPs.

If a profile has no interior minimum, `fit` stops with an error: add a size on the side where the loss is still falling (a 6th run is allowed), and say so in the write-up. `fit` checks only that the parabola's vertex lies inside the sampled sizes. If a profile's best run sits at either end of its grid, the vertex is fitted to one side of the U, as the scaled copy's $10^{13}$ profile below shows: add a size beyond that end too, even though `fit` accepts it.

## Targets and how they're measured

`python weeks/w11/build/evaluate.py` (or `--out DIR`) reads `out/runs.jsonl` and `out/prediction.json`, recomputes every FLOP count from the logged configs and refits the IsoFLOP vertices itself, so a bug in your starter can't grade itself. It prints one line per check and **PASS** only if all of them pass.

| Check | Target |
|---|---|
| Every rung and both noise seeds logged, finite, ≥ 3.2M tokens, with the right settings; width, depth, heads, vocabulary and context equal to R0's | all |
| Modern dense (R5) beats GPT-2 (R0) | by ≥ 0.20 nats |
| MoE (R6) no worse than modern dense (R5) at equal FLOPs per token | R5 − R6 ≥ 0 nats (the reference gained 0.036) |
| R6 and R5 cost the same FLOPs per token | within 2% |
| GQA cuts KV bytes per token by $n_{heads}/n_{kv\,heads}$ | exactly |
| Expert load over the last 100 steps, max/mean in any layer | ≤ 1.5 |
| Logged FLOPs equal FLOPs recomputed from the config | within 1% |
| ≥ 3 budgets with ≥ 5 sizes, each run spending its budget | within 3% |
| Every profile convex with an interior vertex; $0 < a < 1$ | all |
| Held-out budget ≥ 3× the largest sweep budget; one held-out run, at that budget, of the predicted width, within 2× of the refit $N_{opt}$, started after the prediction | all |
| Held-out validation loss vs `predicted_loss` | within 5% |

## Calibration

**Where the numbers come from.** The reference solution (`solutions/weeks/w11/build/starter.py`) was run on 2026-12-08 on CPU with 2 threads, on a shared Mac under heavy load, with a stand-in tokenizer: a byte-level BPE with 10,000 tokens trained on 10 MB of TinyStories V2 train (4.09 bytes per token on the validation file, against 4.12 for the Week 8 reference). TRAIN was the first 80 MiB of `TinyStoriesV2-GPT4-train.txt` (20.5M tokens) and VALID the full validation file (5.50M tokens), of which the first 524,288 tokens are scored. Your tokenizer differs, so your losses will differ by a few hundredths; the gaps between runs are what the targets test.

The shared machine allows at most 10 minutes per run, which shaped what could be calibrated:

- **Part A was run in full**, exactly as you will run it. Every rung took 304–443 s.
- **Part B's smallest budget, $3\times10^{13}$, was run in full** (the five runs took 158–489 s each).
- **The $10^{14}$ and $3\times10^{14}$ budgets and the $10^{15}$ held-out run were not run.** On 2 threads they need about 5.6 h, far past the cap. Instead, a **scaled copy of Part B** was run end to end with the same code (budgets $10^{13}$, $1.732\times10^{13}$ and $3\times10^{13}$ with the same five widths, then `fit` and `holdout`; details below). Its prediction error is the evidence behind the held-out tolerance.

**Part A, measured:**

| Rung | Val loss | Change vs rung above | $N_{flop}$ | FLOPs/token | KV bytes/token | Time |
|---|---|---|---|---|---|---|
| `R0_gpt2` | 3.5641 | | 3.693M | 24.52M | 3,072 | 409 s |
| `R1_rmsnorm` | 3.6033 | +0.039 | 3.691M | 24.51M | 3,072 | 356 s |
| `R2_rope` | 3.2199 | −0.383 | 3.691M | 24.51M | 3,072 | 355 s |
| `R3_swiglu` | 3.1344 | −0.086 | 3.691M | 24.51M | 3,072 | 357 s |
| `R4_qknorm` | 3.1860 | +0.052 | 3.691M | 24.51M | 3,072 | 374 s |
| `R5_gqa` | 3.2233 | +0.037 | 3.495M | 23.33M | 1,024 | 394 s |
| `R6_moe` ($\gamma = 10^{-2}$, max/mean load 1.18) | 3.1869 | −0.036 | 3.501M active, 8.96M total | 23.37M | 1,024 | 304 s |
| `R3_swiglu_seed1`, `_seed2` | 3.1478, 3.1677 | | | | | 358 s, 443 s |

Noise: the three seeds of R3 have a standard deviation $\sigma$ = 0.017 nats (range 0.033).

Against $2\sigma$ = 0.033: RoPE (−0.38) and SwiGLU (−0.086) are clear wins. RMSNorm (+0.039), QK-norm (+0.052) and GQA (+0.037) each made this 200-step run slightly worse, by just over $2\sigma$; GQA also removed 5% of the FLOPs per token, because the K and V projections shrink. MoE gained 0.036 over R5 ($2.2\sigma$) for 0.2% more FLOPs per token. In all, R0 − R5 = 0.341 nats.

How the Part A targets were set:

- **Modern gain ≥ 0.20 nats**, 0.14 below the measured 0.341, to leave room for your tokenizer and your noise. A realistic bug fails it: R5 with its positions dropped (RoPE never applied, so the model has no position information) scored 3.5331, a gain over R0 of only 0.031. (A bar of 0.03 would have passed it.)
- **MoE: R5 − R6 ≥ 0**, i.e. not worse. The measured gain, 0.036, is only 1.5 standard deviations of a difference between two runs ($\sqrt 2\,\sigma$ = 0.024), so any positive bar would fail correct code too often. The write-up asks whether your gain beats $2\sigma$.
- **Expert load ≤ 1.5, and why the ladder uses $\gamma = 10^{-2}$.** With DeepSeek-V3's $\gamma = 10^{-3}$ the balancer hardly acted in 200 steps: max/mean load 3.02 over the last 100 steps (val 3.2001), against 3.17 with no balancing at all ($\gamma = 0$, val 3.1941). A sign step of $10^{-3}$ moves a bias by at most 0.2 over the whole run. With $\gamma = 10^{-2}$ the load stayed under 1.2 in every layer from step 60 on (1.18 over the last 100 steps). The threshold 1.5 sits between the balanced run and the unbalanced ones (≥ 3.0), and both unbalanced runs fail it. All three runs used the same seed and data.

**Part B, measured** ($3\times10^{13}$ FLOPs, full scale):

| $d$ | Layers | $N_{flop}$ | Tokens $D$ | $D/N_{flop}$ | Steps | Val loss | Time |
|---|---|---|---|---|---|---|---|
| 32 | 1 | 0.330M | 14.42M | 43.6 | 880 | 3.6035 | 489 s |
| 64 | 2 | 0.747M | 6.16M | 8.2 | 376 | 3.3078 | 300 s |
| 96 | 3 | 1.293M | 3.47M | 2.7 | 212 | 3.3610 | 232 s |
| 128 | 4 | 2.035M | 2.18M | 1.1 | 133 | 3.6322 | 158 s |
| 160 | 5 | 3.189M | 1.39M | 0.4 | 85 | 3.9219 | 167 s |

The IsoFLOP parabola puts the minimum at $N^* = 0.82$M, about 7 tokens per parameter (notes §2.5 works through it).

**The scaled copy of Part B:**

| Budget | $d$ = 32 | 64 | 96 | 128 | 160 | Vertex $N^*$ |
|---|---|---|---|---|---|---|
| $10^{13}$ | 4.1159 | 4.2573 | 4.4048 | 4.6291 | 5.2121 | 0.46M, but one-sided: the best run is the smallest |
| $1.732\times10^{13}$ | 3.8231 | 3.7083 | 3.8350 | 4.0119 | 4.4409 | 0.66M |
| $3\times10^{13}$ | 3.6035 | 3.3078 | 3.3610 | 3.6322 | 3.9219 | 0.82M |

The $10^{13}$ profile is one-sided. Its loss rises with every step up in size, because at that budget the $d$ = 64 model gets only 125 optimizer steps and every larger model is still far from converged (the step-limited regime, notes §2.5). Its parabola still has a vertex inside the sampled range (0.46M), so `fit` and `evaluate.py` accept it, but that vertex is fitted to one side of the U. The reference left this budget out by hand and fit the other two. (Refitting from the losses printed here with it included gives $a$ = 0.54 instead of 0.40, and an Approach 3 miss of −3.9%.) The held-out run was at $6\times10^{13}$, 2× past the largest budget (3× would not fit in 10 minutes). To grade it, a copy of `evaluate.py` had `MIN_BUDGETS` and `MIN_EXTRAPOLATION` lowered to 2; nothing else changed. (The shipped `evaluate.py` fails exactly those two checks on it and passes every other; this review reproduced that from the numbers in this handout.)

| | Value |
|---|---|
| Power law through the two vertices | $N_{opt} = 3.53\,C^{0.398}$, so $N_{opt}(6\times10^{13})$ = 1.09M |
| Chosen model | $d$ = 96, $N_{flop}$ = 1.29M, 6.95M tokens (424 steps) |
| Approach 3 fit (10 runs) | $E$ = 0.455, $A$ = 2.44e5, $B$ = 144, $\alpha$ = 0.951, $\beta$ = 0.267 |
| `predicted_loss` (Approach 3) | 2.9824 |
| `predicted_loss_isoflop_powerlaw` | 2.8917 |
| Held-out run (288 s) | **2.8882**: Approach 3 off by −3.16%, the IsoFLOP power law by −0.12% |

Approach 3 was too pessimistic by 3.2%. Its $\alpha$ = 0.95 and $\beta$ = 0.27 are far from Chinchilla's 0.34 and 0.28: ten runs, most of them far from their budget's optimum and several step-limited, don't pin down five parameters (notes §2.6). Refitting from the four-decimal losses in the tables above gives $E$ = 0.001, $\alpha$ = 0.949, $\beta$ = 0.236 and a prediction of 2.9630 (−2.5%). Rounding the losses in the fourth decimal moves $E$ from 0.46 to 0, which shows how flat the valley is. The power law through the IsoFLOP minima landed within 0.1%, but with two points it is just the line through them, so don't read much into that. **The held-out tolerance, 5%, is the measured 3.2% plus a margin** for the real build's longer extrapolation (3.3× instead of 2×). It is the least certain target here, because the full-scale error was not measured. If you miss it narrowly and your Approach 2 prediction is close, explain why in the write-up.

Extrapolating the scaled copy's law gives $N_{opt}$ = 1.33M at $10^{14}$, 2.06M at $3\times10^{14}$ and 3.33M at $10^{15}$ (nearest width: $d$ = 160). Each lies inside its budget's width range, so the full design should bracket its minima, but that is itself an extrapolation: if a profile has no interior minimum, add a size as Part B says.

**Near misses fail.** On copies of the reference log, `evaluate.py` printed FAIL for each of these: runs that miss a threshold by a little (R5 only 0.195 better than R0; R6 0.005 worse than R5; expert load 1.55; a missing noise seed; a ladder run with 25% fewer tokens; FLOPs logged as $6ND$, without attention; a sweep run 5% short of its budget; a budget with only 4 sizes; a prediction timestamped after the held-out run; a held-out run of another width; a held-out loss 5.3% off), and four measured variants: R6 with $\gamma = 10^{-3}$ (load 3.02) and with $\gamma = 0$ (load 3.17), R5 without RoPE (val 3.5331, R0 − R5 = 0.031), and a "prediction" that is just the best sweep loss, with no extrapolation (12.7% off).

## Experiments for the write-up

1. **Ladder.** The table above, your version, with the noise row and a one-line verdict per rung.
2. **Noise.** Three seeds of R3. Which rung differences are real?
3. **Expert load.** Plot max/mean load per layer over training for R6. Then rerun R6 with `bias_update=0` and with DeepSeek's `1e-3` (edit the config in a scratch copy, log each under another name) and compare load and loss with the Calibration numbers.
4. **IsoFLOP figure.** Loss against $\log N_{flop}$, one curve per budget, with each fitted parabola and its vertex; a second panel with $N_{opt}$ against $C$ on log-log axes, the fitted line extrapolated to $10^{15}$, and your held-out point.
5. **Two predictions.** `prediction.json` holds the Approach 3 prediction and a second one from a power law through the IsoFLOP minimum losses. Which was closer, and why might they differ?
6. **Tokens per parameter.** What is $D_{opt}/N_{opt}$ in your sweep, counting $N_{flop}$? Recount with non-embedding parameters (drop the LM head) and refit $a$: which way does it move, and how does that connect to Kaplan's 0.73 (notes §2.7)?
7. **Compare with A3.** Your `chinchilla_isoflops` exponents on the A3 data against your exponents here. Give two reasons they can differ.

## Learning rates

The ladder uses one peak learning rate, 2e-3, for every rung, so a rung that wants a different rate is slightly handicapped; say so if you think it matters. The sweep uses `default_lr`: 3e-3 up to $d = 128$, then shrinking like $1/d$. That is a heuristic in the spirit of μP, not a tuned value. To check it, rerun the best width of your smallest budget at half and double the rate: if either beats the default by more than your seed noise, your vertices are biased toward the widths whose rate happens to be best, and the write-up should say so. (Retuning every run is a 🔥 stretch.)

## Compute and runtime

| Part | Runs | Training FLOPs | Reference time on 2 CPU threads |
|---|---|---|---|
| A: ladder | 9 | 0.72 PFLOP | 0.9 h (measured) |
| B: sweep | 15 | 2.15 PFLOP | 4.5 h ($3\times10^{13}$ measured, 0.4 h; the rest estimated from its FLOP/s per width, with $d$ = 192 at $d$ = 160's rate) |
| B: held-out | 1 | 1.0 PFLOP | 1.5 h (estimated, if the predicted width is $d$ = 160) |

The reference speeds on 2 CPU threads, on a shared and busy machine, were 7,400–10,800 tokens/s for the ladder models (181–252 GFLOP/s, counting active FLOPs) and 8,400 ($d$ = 160) to 29,500 ($d$ = 32) for the $3\times10^{13}$ sweep (61–191 GFLOP/s). MPS or more CPU threads should be faster, but neither was measured here (the calibration rules forbade MPS), so use your own number from Setup step 4. Every driver skips runs already in `runs.jsonl`, so you can stop and restart; run the sweep overnight if you need to.

## Grading rubric (100 points)

| Part | Points | What earns them |
|---|---|---|
| Correctness | 30 | Smoke test passes; every TODO matches its exercise; `evaluate.py` recomputes the same FLOPs you log; no change to configs, drivers or field names |
| Targets met | 30 | `evaluate.py` prints PASS (partial credit: 10 for Part A, 20 for Part B) |
| Experiment log | 20 | `runs.jsonl`, `prediction.json`, the figures and the seven experiments above, with numbers |
| Write-up | 20 | About two pages: the ladder verdicts against noise, the scaling law with its uncertainty, the prediction and its error, and what you would change at 100× the compute |

## 🔥 Stretch goals

- A fourth sweep budget ($10^{15}$) and a second held-out run at $3\times10^{15}$: does the error grow with the extrapolation distance?
- A second ladder at $d = 384$: which rungs' gains grow with scale?
- Tune the peak learning rate per width (3 values per run) and refit: how far do the vertices move?
- Refit Approach 3 with variable projection (Czech et al., [arXiv:2603.22339](https://arxiv.org/abs/2603.22339)) and compare its prediction with yours.
- Rerun two budgets with Muon (Week 9) and see whether $N_{opt}$ moves.
