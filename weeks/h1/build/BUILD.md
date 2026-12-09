# Week H1 build: measure your machine's roofline, then predict kernels it has never seen

**Time:** 8 h (Thu 1 h, Sat 4 h, Sun 3 h) · **Compute:** CPU is enough. A `--quick` run took 17–23 s on an M3 Pro laptop with 2 threads, using about 1 GB of memory. A free Colab T4 runs the full sizes · **Cost:** $0

## Goal and why it matters

A roofline is a model, and you only trust a model after it has predicted something it was not fitted to. This week you measure two roofs on your own hardware, a compute roof and a memory roof, plus a fixed cost per call. You fit those three numbers to two kernel families only: square matmuls (compute-bound) and elementwise add (memory-bound). Then you use the fit to predict three families it has never seen:
- decode-shaped matmuls (batch × D times D × D, the shape of LLM token generation)
- softmax
- LayerNorm

Where a prediction lands, the model works. Where it misses, you find the ceiling the model left out, and you name it. That is the loop performance engineers run every day. "This kernel is at 40% of the memory roof, so the problem is X, not more FLOPs" is the sentence you are learning to say with evidence.

The repo-root `roofline_bench.py` already times the first three families and plots them against spec-sheet roofs. You extend it without editing it. `starter.py` imports its timer (`time_op`, which synchronizes the device, unlike debug drill D1) and its three benchmarks. It also loads your `fit_roofline` and `roofline_predict` from Exercise 10.

## Setup

```bash
cd ~/ml-learning
python roofline_bench.py --quick --out /tmp/roofline_bench.png    # 1. the unmodified baseline (Thursday)
python weeks/h1/build/starter.py --quick --device cpu             # 2. your sweep, fit and plot
python weeks/h1/build/evaluate.py                                 # 3. PASS/FAIL against the target
```

`starter.py` writes `weeks/h1/build/out/results.json` and `out/roofline.png` (both gitignored).

**Flags:**
- `--threads N` pins the CPU thread count. The calibration below used `--threads 2`.
- `--repeats N` times every shape N times and keeps the fastest. The default is 3. Raise it on a busy machine.
- `--peak-tflops` and `--bw-gbs` declare your device's spec-sheet roofs, which turns on check T5. On CUDA, `roofline_bench.KNOWN_DEVICES` fills them in for H100, A100, L4 and T4.
- `--device mps` works on Apple silicon in float16. The calibration below was CPU-only.
- On a CUDA GPU, drop `--quick` to get the full sizes.

Don't change these, because `evaluate.py` relies on them:
- the sizes
- the row fields
- `TRAIN_OPS`
- the output file names

## Deliverables

1. `starter.py` with its three TODOs done:
   - **TODO 1** `softmax_cost` and `layernorm_cost`: compulsory FLOPs and bytes, using the conventions below.
   - **TODO 2** `bench_softmax` and `bench_layernorm`: time `torch.softmax(x, dim=-1)` and `F.layer_norm(x, (cols,), weight, bias)` with `rb.time_op`, and return an `rb.Result`. Model them on `rb.bench_add`.
   - **TODO 3** `fit_and_predict`: fit your Exercise 10 `fit_roofline` to the `TRAIN_OPS` rows only. Then give **every** row a `predicted_seconds` and a `bound` (`"compute"` or `"memory"`, from the fitted roofs).
   - Your `weeks/h1/exercises.py` must pass Exercise 10's tests first: `pytest weeks/h1 -k "fit_roofline or roofline_predict"`.
2. `out/results.json` and `out/roofline.png` from one `--quick` run (or a full run on a GPU).
3. `out/log.md`, an experiment log: every command you ran, the device, the thread count and the numbers each experiment asks for.
4. A write-up in your journal, 1–2 pages:
   - the annotated plot
   - a fit-versus-spec table
   - answers to the seven experiments
   - your worked answers to `drills.md` 1–12

### Conventions (fixed, so everyone's points are comparable)

| Kernel | FLOPs | Compulsory bytes (element size e) |
|---|---|---|
| square matmul, N × N × N | 2N³ | 3N²·e |
| decode matmul, (B × D)(D × D) | 2BD² | (2BD + D²)·e: read x and W, write y |
| elementwise add, n | n | 3n·e |
| softmax over rows, n = rows × cols | 5n (max, subtract, exp, sum, divide; exp counts as 1) | 2n·e |
| LayerNorm, n = rows × cols, with weight and bias (cols,) | 8n (mean 1, variance 3, normalize and affine 4) | (2n + 2·cols)·e |

These are *compulsory* counts: each input read once, each output written once (notes §1). Real traffic is never lower, so a point that beats its memory roof means a counting or timing bug.

## Target and how it is measured

`python weeks/h1/build/evaluate.py [--out DIR]` never re-times anything. It reads `results.json`, recomputes every count from each row's shape, re-predicts every row from your fit, and checks:

| Check | Target |
|---|---|
| T1 coverage | all 5 families; at least 4 square sizes, 4 decode batches, and 3 sizes of add, softmax and LayerNorm |
| T2 counts | every row's FLOPs and bytes match the conventions table (relative 1e-9) |
| T3 fit quality | median \|log₂(measured ÷ predicted)\| ≤ 0.5 over the training rows, **and** the fitted overhead is < 10% of the largest training matmul's and add's time |
| T3 least squares | your fit is an optimum of the Exercise 10 objective: no ±5% nudge of peak, bandwidth or overhead lowers the summed squared log error by more than 1% |
| T4 held out | decode matmul at the smallest and largest batch: each within 3× of its prediction, and on the predicted side of the ridge (B = 1 memory-bound, the largest B compute-bound) |
| T5 physics | when spec roofs are declared: fitted peak ≤ 1.05 × spec, fitted bandwidth ≤ 1.10 × spec, and no row faster than the spec peak. Skipped otherwise |
| T6 figure | `roofline.png` exists |

It prints one line per check, the measured-to-predicted ratios of the held-out rows, and then `build target: PASS` or `FAIL`. It exits with 0 or 1.

**How the target was set (calibrated, not invented).** I ran the reference solution 7 times with `--quick --device cpu --threads 2` on an M3 Pro laptop that other jobs were sharing. Runs 1–3 used 1 repeat and runs 4–7 used 3 repeats. A review added run 8 (3 repeats, on a quieter machine). Results in float32:

| Measured | Range over the 8 runs | Limit |
|---|---|---|
| Fitted peak | 0.47–1.06 TFLOP/s | |
| Fitted bandwidth | 48–99 GB/s | |
| Fitted overhead | 0–17 µs | |
| Ridge | 8–18 FLOP/B | |
| T3 median error | 0.09–0.34 | 0.5 |
| Largest training overhead share | 0.3% | 10% |
| Best single nudge gain | 0.0% | 1% |
| T4, B = 1 | 1.52–2.32× | 3× |
| T4, B = 1024 | 1.06–2.09× | 3× |

All 8 runs pass. One-repeat runs took about 10 s, three-repeat runs 17–23 s, with 1.03 GB peak memory. The spread between runs is the shared machine: the 2048³ matmul alone varied from 22 to 53 ms. That is why the default keeps the best of 3, and why T4 allows 3× rather than 2× (with a 2× limit, 5 of the first 7 reference runs failed).

**Near-misses that fail.** I mutated the last reference run's `results.json` and confirmed that each of these exits with 1:
- softmax bytes counting an intermediate tensor (T2)
- LayerNorm without the weight and bias bytes, or at 5 FLOP per element (T2)
- the debug-drill-D2 decode bytes, batch × weights (T2, T4)
- float32 rows labeled as 2-byte (T2)
- an "envelope" fit, peak = max FLOP/s and bandwidth = max GB/s with no overhead (T3, T4)
- a fit on all five families while claiming the training two (T3)
- least squares on linear rather than log time (T3)
- peak and bandwidth swapped (T3, T4)
- an unsynchronized timer that records only launch time, a constant 8 µs (T3: the overhead term explains everything)
- a bloated overhead (T3)
- dropped decode or LayerNorm rows (T1)
- declared spec roofs below what was measured (T5)
- a missing figure (T6)

**What it can't see.** `evaluate.py` trusts your `seconds`. If you edit the timer (for example, drop the synchronize on a GPU), T3 and T5 usually catch it, but the rubric also reads your code.

## Experiments (log the numbers in `out/log.md`, answer in the write-up)

1. **Baseline.** Run the unmodified `roofline_bench.py --quick` (Thursday).
   - It picks its device by itself: CUDA, then MPS, then CPU. So on a Mac with MPS it measures the GPU in float16. Run `starter.py` with the matching `--device` for this comparison.
   - Its decode points use D = 1024 and yours use D = 4096. Work out the size of W in both runs (4 MB and 64 MB in float32; half that in float16).
   - Compare the GB/s the two reach at B = 1, and explain the difference from your device's cache sizes. Which one measures DRAM?
2. **Fit versus spec.**
   - Look up your device's spec peak for the dtype you ran (float32 on CPU, FP16 on a T4) and its memory bandwidth.
   - Rerun with `--peak-tflops` and `--bw-gbs`, so T5 runs.
   - Report the fitted roofs as a percentage of spec.
   - Apple doesn't publish CPU FLOP peaks. If you can't find a number you trust, derive one from cores × FMA width × clock, show the arithmetic, and say how sure you are. A roof you can't source is a guess, so label it that way.
3. **Decode crossover.**
   - Predict the batch where decode turns compute-bound. Use your fitted peak and bandwidth, with Exercise 4's `critical_batch(peak, bw, 4096, 4096, w_bytes=e, a_bytes=e)`. For float32 at D = 4096 it is about 2 × ridge (notes §3).
   - Then find where your measured TFLOP/s stops growing roughly linearly with B.
   - On the calibration CPU, B = 1 ran 1.5–2.3× slower than predicted. Matrix-vector product reached 28–44 GB/s, against a fitted bandwidth of 48–99 GB/s. B = 4 and B = 16 ran 3.5–6.1× slower. Explain both gaps: which roof is each point under, and what limit is it actually hitting?
   - What would you change in a serving system that has to run at B = 4?
4. **In-core ceilings.**
   - Softmax ran 4–11× slower than its memory roof on the calibration CPU, at 5.6–7.7 "GFLOP/s" on the largest tensor.
   - Time `torch.exp` alone on the 8192 × 4096 tensor with `rb.time_op` and turn it into elements per second.
   - Draw that "exp ceiling" on your plot, as Williams et al. draw ceilings in their Figure 2 (`papers/roofline.md`). Does softmax sit on it? Is softmax compute-bound after all, under the right FLOP count?
   - Then explain the LayerNorm gap at the largest size (1.7–2.6×). Count how many times each element crosses the memory bus, pass by pass.
5. **Overhead.**
   - Compare your fitted overhead with the measured time of a trivial op, `x + 1` on a 1-element tensor.
   - How many elements of add are worth one overhead at your fitted bandwidth? That is Horace He's overhead regime (notes §9).
   - On a GPU, compare it with the kernel-launch time. On a CPU, say what the overhead is made of.
6. **Timing honesty** (GPU or MPS only; on a CPU, explain why it doesn't matter).
   - Copy `rb.time_op` into a scratch file, delete the synchronize as in debug drill D1, and time the 2048³ matmul with it.
   - Report the "TFLOP/s" against the spec peak, and say which evaluate check would catch it.
7. **`drills.md`, problems 1–12.**
   - Do them closed-book, then check against the answers at the bottom of the file.
   - For 1, 2, 3 and 12, also check your number with Exercises 1, 5 and 7.
   - Problem 12 says it "ignores allocation granularity". Redo it with the granularity your Exercise 7 models (256 registers per warp, 4 sub-partitions), and show whether the answer changes.

## The figure

`starter.py` draws a log-log plot with your measured points, the fitted roof and the spec roof (if declared), and marks the held-out families. Before it goes in the write-up, add:
- the exp ceiling from experiment 4
- an arrow from each held-out point to its predicted position
- a one-line label on the worst miss, naming the ceiling you think explains it

Points above the fitted roof are fine for training rows (that's noise). A point above the spec roof is a bug.

## Grading rubric (100 points)

| Area | Points | Full marks when |
|---|---|---|
| Correctness | 30 | TODOs 1–3 follow the conventions; both benchmarks use `rb.time_op`; the fit uses only the training families; `roofline_bench.py` is unedited |
| Target met | 25 | `evaluate.py` prints `build target: PASS`, with T5 run (not skipped) whenever a spec roof can be sourced |
| Experiment log | 20 | all seven experiments in `out/log.md`, with commands and numbers rather than adjectives |
| Write-up | 25 | every question in "Experiments" answered with a measurement or a derivation; the plot carries the exp ceiling and labels; drills 1–12 worked, with any mistakes corrected |

## 🔥 Stretch goals

- **A real GPU.**
  - Run the full sizes on a free Colab T4 (FP16; `KNOWN_DEVICES` gives 65 TFLOP/s and 320 GB/s).
  - Does the 8192³ matmul reach the tensor-core roof?
  - Where is the measured decode crossover, compared with the ridge of about 203 FLOP/B?
  - Then time the same matmul with Triton's `do_bench` (this week's code reading) and explain any difference from `time_op`.
- **A hierarchical roofline.** Sweep add from 2¹² to 2²⁰ elements and fit a second bandwidth roof for the cache that holds them. Plot both roofs, and mark which held-out points each one predicts better.
- **Fusion on the plot.**
  - Add GELU on its own, then `torch.compile`'d `gelu(x @ W)` against the unfused pair.
  - Show the fused point move to higher arithmetic intensity, and predict its speedup before you measure it (notes §4).
- **A tiled matmul in NumPy.**
  - Implement Exercise 9's tile schedule for real with NumPy blocks.
  - Measure the time against tile size, and find the tile size where the measured traffic model and your cache size agree.
