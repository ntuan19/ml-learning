# Week H1 · Rooflines and architecture

> **Hardware track** · ~40 h · [← Week 24](../w24/README.md) · [Week H2 →](../h2/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/h1`

> 💡 **Big idea:** Every kernel waits for one of two things: the math units or the bytes from memory. Divide its FLOPs by its bytes and one picture, the roofline, tells you which, how fast it can possibly go, and what to fix first. It is like a kitchen where either the chef or the delivery van is the bottleneck, and buying a faster chef does nothing when you are waiting for the van. This week you learn the picture, the hardware behind its two roofs, and how to measure both on your own machine.

🎯 **By Sunday you can:**
1. Place any kernel on a roofline from its FLOP and byte counts, name the binding roof, and derive the ridge point: 295 FLOP/byte on an H100 in bf16, about 240 on a TPU v5e.
2. Derive the critical batch size of a matmul, with the exact activation term, and use it to size LLM decode: weights read once per step, KV cache per sequence.
3. Explain how a GPU hides latency, and compute bytes in flight (Little's law), occupancy with register granularity, and wave-quantization losses, all to the tests in `exercises.py`.
4. Speed up CS149's Assignment 1 programs with threads, SIMD intrinsics and ISPC, and explain each speedup or its absence with the roofline.
5. Measure your machine's roofline, fit peak, bandwidth and overhead, and predict held-out decode matmuls within 3× on the correct side of the ridge (`build/evaluate.py` PASS).

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 Trainium time-box or its free alternative) | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build (CS149 Assignment 1 7 h, build 8 h) | 15 |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [Stanford CS149 *Parallel Computing* (Fall 2023, Fatahalian and Olukotun)](https://www.youtube.com/playlist?list=PLoROMvodv4rMp7MTFr4hQsDEcX7Bx6Odp) 🆓 | [Lecture 2: A Modern Multi-Core Processor](https://www.youtube.com/watch?v=CKmNpAO5rS4) (1:16:14): cores, SIMD, multithreading for latency hiding, bandwidth limits | 1.25 h |
| ⭐ | CS149 🆓 | [Lecture 3: Multi-core Arch Part II + ISPC Programming Abstractions](https://www.youtube.com/watch?v=F4bVSyz_jxo) (1:16:19): what you need for Assignment 1, Programs 3–5 | 1.25 h |
| ⭐ | CS149 🆓 | [Lecture 7: GPU architecture and CUDA Programming](https://www.youtube.com/watch?v=qQTDF0CBoxE) (1:18:47): SMs, warps, the memory hierarchy (notes §6) | 1.3 h |
| ⭐ | CS149 🆓 | [Lecture 10: Efficiently Evaluating DNNs on GPUs](https://www.youtube.com/watch?v=qbKtU0X6-WU) (1:20:27): tiling, fusion and intensity for real layers (notes §4, §8) | 1.35 h |
| | CS149 🆓 | [Lecture 18: Hardware Specialization](https://www.youtube.com/watch?v=2tAb3EgyjNw) (1:11:48): why accelerators, energy per operation, systolic arrays (notes §10) | 1.2 h |
| | [GPU MODE Lecture 8: CUDA Performance Checklist](https://www.youtube.com/watch?v=SGhfUhlowB4) (1:08:10) 🆓 | Coalescing, occupancy, tiling and fusion, with arithmetic intensity as the lens | 1.15 h |
| | 🏢 Trainium roofline time-box (see [🏢 Internal](#-internal)). **Free alternative:** [re:Invent 2025 AIM3335, *AWS Trn3 UltraServers*](https://www.youtube.com/watch?v=c_1FhdXNUSE) (53:07) and NVIDIA GTC 2021 [*How GPU Computing Works* (S31151)](https://www.nvidia.com/en-us/on-demand/session/gtcspring21-s31151/) (about 40 min) | one or the other | 1.5 h |

## 🎓 University assignment

**Stanford CS149 Assignment 1, *Performance Analysis on a Quad-Core CPU* (Fall 2025), Programs 1–5** this week. [Handout and repo](https://github.com/stanford-cs149/asst1/tree/05e602d3445123eab76ae1d0f81c370c34441e13) · [Apple-silicon notes](https://github.com/stanford-cs149/asst1/blob/05e602d3445123eab76ae1d0f81c370c34441e13/README_aarch64.md)

```bash
git clone https://github.com/stanford-cs149/asst1 ~/ml-assignments/cs149-asst1
cd ~/ml-assignments/cs149-asst1 && git checkout 05e602d3445123eab76ae1d0f81c370c34441e13
# ISPC v1.28.1, the version the handout uses. The handout's "ispc-v1.28.1-MacOS.tar.gz" doesn't exist;
# the Apple-silicon asset is macOS.arm64:
cd ~/ml-assignments && curl -LO https://github.com/ispc/ispc/releases/download/v1.28.1/ispc-v1.28.1-macOS.arm64.tar.gz
tar -xzf ispc-v1.28.1-macOS.arm64.tar.gz && export PATH="$PATH:$HOME/ml-assignments/ispc-v1.28.1-macOS.arm64/bin"
# On an M-series Mac, follow README_aarch64.md: in the Makefiles of Programs 3, 4 and 5,
# change avx2-i32x8 to neon-i32x8 and x86-64 to aarch64 (the handout only says so for 3 and 4,
# but prog5_saxpy/Makefile has the same x86 flags).
cd ~/ml-assignments/cs149-asst1/prog1_mandelbrot_threads && make && ./mandelbrot --threads 4   # gate: prints a speedup, not a mismatch
```

There are no unit tests. Each program checks its parallel output against the serial version (or the reference answer) and reports a mismatch, so "passes" means every program you finish runs clean. The handout asks a question at almost every step. Answer each one in your journal with a number and a roofline-style reason, as if it were the write-up.

| Part | What | Hours |
|---|---|---|
| Program 1 | Mandelbrot with `std::thread`. Speedup against thread count for views 1 and 2, the per-thread timing plot, and a work split that reaches near-linear speedup | 1.5 |
| Program 2 | Vectorizing `clampedExpVector` with the course's fake SIMD intrinsics. Vector utilization against width | 1.25 |
| Program 3 | Mandelbrot in ISPC: part 1 (gangs), part 2 (tasks) | 1.5 |
| Program 4 | Iterative `sqrt` in ISPC. Build inputs that give the best and the worst SIMD speedup, and explain both | 1.25 |
| Program 5 | BLAS `saxpy` in ISPC. Why don't tasks help much? Place it on the roofline (notes §1) | 0.75 |
| Write-up | Collect the answers, with plots | 0.75 |

- **Skip Program 6 (K-means).** It needs an 800 MB dataset on Stanford's AFS, which isn't public.
- The course grades on Stanford's Linux machines. The handout says Arm runs are "optional and not counted for credit", which doesn't matter for you, but your Mac numbers will differ from theirs. Record the machine with every number.
- This is a live course under the Stanford Honor Code: keep your solutions private and never publish them.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 2 h |
| ⭐ | [*How to Scale Your Model* (the Scaling Book), ch. 1: All About Rooflines](https://jax-ml.github.io/scaling-book/roofline/) 🆓 | the whole chapter, plus its worked problems before reading the answers | 1 h |
| ⭐ | [Scaling Book ch. 12: How to Think About GPUs](https://jax-ml.github.io/scaling-book/gpus/) 🆓 | "What Is a GPU?" and Quiz 1 (GPU hardware) only. Networking, collectives and LLM rooflines are Week H8 | 1.25 h |
| ⭐ | [Horace He, *Making Deep Learning Go Brrrr From First Principles*](https://horace.io/brrr_intro.html) 🆓 | all: the compute, memory-bandwidth and overhead regimes (notes §4, §9) | 0.5 h |
| ⭐ | Williams, Waterman and Patterson, *Roofline* (2009), with the [paper guide](../../papers/roofline.md) | see 📄 | 1 h |
| | [Modal, *GPU Glossary*](https://modal.com/gpu-glossary) 🆓 | the Device Hardware entries: streaming multiprocessor, warp scheduler, register file, tensor core, L1 and shared memory, GPU RAM | 0.25 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Williams, Waterman and Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures* (CACM 2009) | deep | [papers/roofline.md](../../papers/roofline.md) | `exercises.py` #2, with #10 |

No skim cards this week.

## 🏢 Internal

Lengths are estimated from the transcripts, since Broadcast shows none on the page. Together they fill the 1.5 h time-box in 📺.

| Resource | What | Time |
|---|---|---|
| [Broadcast: Ron Diamant, *Understand peak performance of Trn1 (Part 1)*](https://broadcast.amazon.com/videos/610942) 🏢 | Where a Trainium1 chip's peak compute and memory numbers come from. This week's §3 and the paper's in-core ceilings, on Annapurna silicon | about 0.5 h |
| [Broadcast: Neuron Data Science book club, *Part 1 - Introduction and the roofline model*](https://broadcast.amazon.com/videos/1490601) 🏢 | A reading group working through the Scaling Book's chapter 1 with Trainium2 numbers. They get about 238 FLOP/byte for one logical core (LNC = 2, two physical cores per HBM stack). Compare it with the 230 you get from the per-chip public spec in notes §3 | about 1 h |

## 🔍 Code reading

**[triton-lang/triton `python/triton/testing.py`](https://github.com/triton-lang/triton/blob/64ccfff9e9bd39c5d7136d904e4671855cbe0438/python/triton/testing.py#L288-L358)** (commit `64ccfff`, 21 October 2026). Read:
- `do_bench` (lines 288–358)
- `_quantile` and `_summarize_statistics` (lines 50–83)
- `get_dram_gbps` and `get_max_tensorcore_tflops` (lines 677–720)
- `set_gpu_clock` (lines 751–777)
- the L2 flush in [`third_party/nvidia/backend/driver.py`](https://github.com/triton-lang/triton/blob/64ccfff9e9bd39c5d7136d904e4671855cbe0438/third_party/nvidia/backend/driver.py#L400-L410) (lines 400–410)

This is how the people who write GPU kernels time them and compute their roofs. Every design choice is a fix for a mistake this week's debug drills and build make you face.

Answer before checking [notes.md](notes.md#code-reading-answers):
1. How does `do_bench` decide how many runs to time, and why is its first estimate biased for very short kernels?
2. Why does it zero a 256 MB buffer before every run, and why is that zeroing not part of the measured time?
3. What does it return by default? When would you ask for quantiles or `"min"` instead, and how does it avoid debug drill D1's bug?
4. Derive `get_dram_gbps` from memory clock and bus width. What is the factor 2? Check it against an A100's 1,555 GB/s.
5. What does `get_max_tensorcore_tflops` return for an H100 compared with its 989 TFLOP/s spec, and why? Which GPU is `set_gpu_clock` hard-coded for?

## 🧪 Exercises

Run: `pytest weeks/h1 -q` (tests) · `python check.py weeks/h1` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `matmul_cost` | `exercises.py` | FLOPs, compulsory bytes and intensity, with a dtype per operand (notes §2; drill 1) |
| 2 | `roofline_time` | `exercises.py` | The paper's §3 bound: overlap and no-overlap times, ridge, attainable FLOP/s, the Opteron X4 check |
| 3 | `bytes_in_flight`, `warps_to_saturate` | `exercises.py` | Little's law on an H100, and instruction-level parallelism as a substitute for warps (§6.1) |
| 4 | `critical_batch` | `exercises.py` | The exact compute-bound batch with activation traffic: 241 on v5e, 296 on H100, ∞ for small layers (§3) |
| 5 | `kv_bytes_per_token`, `decode_step` | `exercises.py` | The decode roofline, with GQA heads and weights shared by the batch (§5; drills 2–3) |
| 6 | `wave_quantization` | `exercises.py` | Tile and wave efficiency, with NVIDIA's A100 tail-wave example (§7) |
| 7 | `occupancy` | `exercises.py` | Four limits, 256-register granularity and per-sub-partition register files, against NVIDIA's own example (§6.2; drill 12) |
| 8 | `fused_traffic` | `exercises.py` | What fusion saves in an elementwise graph: Horace He's `x.cos().cos()` and bias-GELU-residual (§4) |
| 9 | `tiled_matmul` | `exercises.py` | A tiled matmul that counts its own traffic; tile size = intensity, and the fast-memory limit (§8) |
| 10 | `roofline_predict`, `fit_roofline` | `exercises.py` | Fit peak, bandwidth and overhead by least squares on log time; beat the envelope (§9). The build uses it |
| D1 | 🐛 A GPU benchmark reports TFLOP/s above the chip's peak, and time barely grows with 64× the work | `debug_bench_sync.py` | find and fix the silent bug |
| D2 | 🐛 A decode capacity planner says batching barely helps and asks for about 40× too many chips | `debug_decode_planner.py` | find and fix the silent bug |

## 🛠 Build: measure your machine's roofline, then predict kernels it has never seen

Extend the repo-root `roofline_bench.py` (import it, don't edit it). Add softmax and LayerNorm with their FLOP and byte conventions. Fit your Exercise 10 three-parameter roofline to square matmuls and elementwise adds only. Then predict held-out decode-shaped matmuls, softmax and LayerNorm, and explain every miss with a named ceiling. The write-up includes your worked answers to the repo-root [`drills.md`](../../drills.md) problems 1–12.

**Target:** `python weeks/h1/build/evaluate.py` prints `build target: PASS`:
- exact FLOP and byte counts
- a least-squares fit with median training error ≤ 0.5 in log₂
- held-out decode at B = 1 and the largest B within 3× of the prediction, on the predicted side of the ridge
- physics checks against the spec sheet when you declare one

The target was calibrated on an M3 Pro CPU over 8 runs, and the near-misses that fail it are listed in the handout.

**Compute:** CPU, 17–23 s per `--quick` run, or a free Colab T4. $0.

Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (20 min):** occupancy from a blank function. Delete your `occupancy`, rewrite it (four limits, granularity, sub-partitions, launch checks), then run `pytest weeks/h1 -k occupancy`.
- **Timed coding (25 min):** the three-parameter roofline fit. Same drill with `fit_roofline` and `roofline_predict`: `pytest weeks/h1 -k "fit_roofline or roofline_predict"`.
- **System design (45 min):** decode capacity for Llama-3-70B. Serve it in bf16 at 4K context with at most 50 ms per output token and 50,000 output tokens/s in aggregate. Compare 8 × H100 nodes with Trn2 instances, size the fleet, and say what breaks at 32K context. Rubric: requirements · data (traffic and context mix) · model (weights, KV bytes per token) · training (none, but say why the checkpoint format matters) · evaluation (quality under quantization) · serving (batching, paged KV, prefill/decode split) · cost (dollars per million tokens) · risks. Model answer: [notes.md](notes.md#system-design-outline).

## 🆕 State of the art (December 2026)

- **AWS Trainium3SR and the Trn3SR system**: a new inference chip that works with Trainium3 to divide the work of inference. Trainium3 processes the input, and Trn3SR accelerates generating the response, using large on-chip SRAM for the memory bandwidth decode depends on. That is prefill/decode disaggregation chosen at the chip level, because the two phases sit on opposite sides of the ridge (notes §5, §12). Source: https://aws.amazon.com/blogs/aws/aws-builds-for-more-ambitious-agents/ and https://aws.amazon.com/ai/machine-learning/trainium/ (verified 2026-12-08)
- **Trainium3's numbers, and Trainium4's direction**:
  - Trainium3 lists 671 TFLOP/s BF16 and 2,517 TFLOP/s FP8/MXFP4 per chip, with 144 GiB of HBM at 4.9 TB/s. That is a BF16 ridge of 137, against Trainium2's 230.
  - AWS says Trainium4 brings 9× the BF16 compute and 5× the bandwidth of Trainium3, moving the BF16 ridge up 1.8×.
  - Source: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium3.html and https://aws.amazon.com/ai/machine-learning/trainium/ (verified 2026-12-08)
- **P7-Rubin instances**: 8 NVIDIA Rubin GPUs, each with 252 GB of HBM4 at up to 16 TB/s, and 270 PFLOP/s of dense FP4 per instance. That is a ridge of about 2,100 FLOP/byte per GPU in FP4, so the memory roof matters more than ever. Source: https://aws.amazon.com/ec2/instance-types/p7/ (verified 2026-12-08)
- **FLOP rankings reverse across accelerators**: at 4,096–24,576 tokens, a two-stage BF16 projection (bottleneck width 512) takes 17–26% less time than a dense one on TPU v5p and 5–18% more on TPU v6e. The roofline predicts the flip from the crossover machine balance $I_c^\star = F_b/Q_a$; at 2,048 tokens both chips favor the two-stage block, which is where the spec-sheet roofline misses. Source: https://arxiv.org/abs/2612.08656 (verified 2026-12-08)
- **The KV cache as the memory wall**: an SoK that derives decode arithmetic intensity as a decaying function of context length on H100, B200 and MI300X. One 128K-token Llama-3-70B sequence adds 42 GB of KV cache. SLIM complements it with profiling that traces the serving-throughput plateau to decode attention kernels. Source: https://arxiv.org/abs/2609.30854 and https://arxiv.org/abs/2607.29575 (verified 2026-12-08)
- **A two-ridge, per-engine energy roofline of the Apple Neural Engine**: the ANE has a slow activation path and a fast weight-stream path, so two ridges. The consumer-facing roofline doesn't predict it, and int8 weights save energy at unchanged throughput. This is a reminder to measure your own roofs, as the build does. Source: https://arxiv.org/abs/2611.19101 (verified 2026-12-08)

## 🔥 Stretch

- 🏢 [Ron Diamant, *Understand peak performance of Trn1 (Part 2)*](https://broadcast.amazon.com/videos/632205), and the Principals of Amazon talk [*Rethinking Machine-Learning acceleration with Inferentia & Trainium*](https://broadcast.amazon.com/videos/345486), which motivates systolic arrays with the roofline. For the architecture deep dive, see [*Session 2: Trainium Architecture Overview and Deep Dive w/ Ron Diamant*](https://broadcast.amazon.com/videos/535026), which leads into Week H7.
- CS149 [Lecture 19: Accessing Memory + Course Wrap Up](https://www.youtube.com/watch?v=J7v_ubArrno) (1:08:19): DRAM itself, below the memory roof.
- re:Invent 2024 CMP333, [*AWS Trainium2 for breakthrough AI training and inference performance*](https://www.youtube.com/watch?v=Bteba8KLeGc) (50:06).
- CS149 Assignment 1's extra-credit questions, including Program 5's byte count for `saxpy`.
- The build's stretch goals: a Colab T4 roofline with `do_bench`, a hierarchical (cache) roofline, fusion on the plot, and a real NumPy tiled matmul.
- [arXiv 2611.32975](https://arxiv.org/abs/2611.32975): can off-the-shelf LLMs estimate a kernel's roofline intensity from source and compiler artifacts? Compare their hit rate with your own hand counts.

## 🗓 Day by day

- **Mon (4.5 h):** CS149 L2 (1.25) · notes §0–3 (0.75) · Scaling Book ch. 1 (1) · Exercises 1, 2 and 4 (1) · CS149 Assignment 1 setup and Program 1 start (0.5)
- **Tue (4.5 h):** CS149 L3 (1.25) · Roofline paper with the guide (1) · Program 1 (1) · Program 2 (1.25)
- **Wed (4.5 h):** CS149 L7 (1.3) · CS149 L18 (1.2) · Scaling Book ch. 12, "What Is a GPU?" and Quiz 1 (1.25) · Modal GPU Glossary (0.25) · Exercise 3 (0.5)
- **Thu (4.5 h):** CS149 L10 (1.35) · GPU MODE Lecture 8 (1.15) · Horace He (0.5) · Exercise 6 (0.5) · Build part 1: run `roofline_bench.py --quick`, read the handout and `starter.py` (1)
- **Fri (4.5 h):** 🏢 Trainium time-box, or the free AIM3335 and GTC talks (1.5) · notes §4–12 (1.25) · Exercises 5 and 7 (1.5) · Program 3 start (0.25)
- **Sat (9 h):** Program 3 (1.25) · Program 4 (1.25) · Program 5 (0.75) · Build part 2: TODOs 1–3, runs, experiments 1–5 (4) · Exercises 8 and 9 (1.25) · debug drills D1 and D2 (0.5)
- **Sun (8.5 h):** CS149 write-up (0.75) · Exercise 10 (0.75) · Build part 3: `evaluate.py` PASS, experiments 6–7, `drills.md`, write-up (3) · code reading (2) · interview drills (2)

Total: 40 h.

## ✅ Gate (all required before Week H2)

- [ ] `python check.py weeks/h1` shows ✅
- [ ] CS149 Assignment 1 Programs 1–5 build and run with no mismatch against their serial versions, and every handout question is answered in your journal
- [ ] `python weeks/h1/build/evaluate.py` prints `build target: PASS`, and your experiment log, write-up and `drills.md` answers are in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. A kernel does 2 GFLOP and moves 4 GB on an H100. What is the lower bound on its time, and which roof binds?
  2. Derive the critical batch size of a bf16 matmul, and give it for a TPU v5e and an H100.
  3. Why does batch-1 decode of an 8B bf16 model run at about 209 tokens/s on an H100, and what are three ways to go faster?
  4. How many bytes must be in flight to saturate an H100's HBM, and what does that mean for warps per SM?
  5. 64 registers per thread, 256-thread blocks, no shared memory, on an H100: what occupancy, and what limits it?
  6. Why is "peak = the fastest FLOP/s I measured" the wrong way to fit a roofline, and what does the three-parameter fit fix?

## 🆘 Stuck?

- **`ispc: command not found`, or Program 3, 4 or 5 won't link on a Mac:** put ISPC's `bin/` on `PATH` in the same shell, and make both Makefile edits from `README_aarch64.md` (`neon-i32x8`, `aarch64`) in all three program folders, including `prog5_saxpy`.
- **Program 1's speedup is flat or falls at 3 threads:** time each thread (the handout asks you to) and look at which rows the slowest one got. The fix is in how rows map to threads, not in more threads.
- **`evaluate.py` fails T4 on a busy laptop:** close other heavy apps, then rerun with `--repeats 5` and a fixed `--threads`. If B = 1 is still more than 3× slow, look at your matrix-vector GB/s against your add's GB/s: that gap is the experiment-3 question, not a bug.
- **A point lands above the spec roof:** a count is wrong (check against the conventions table) or a timer isn't synchronizing (debug drill D1).
- **`fit_roofline` returns a huge peak or zero bandwidth:** you are fitting seconds rather than log seconds, or you started from one guess. Start from the envelope, try several overhead fractions, and keep the lowest cost.
- **Occupancy is off by one block:** you pooled the register file. Each sub-partition holds a quarter of it, and a warp can't straddle two.
- **Units:** keep everything in SI inside the code (3.35e12 bytes/s, not 3.35 or 3350). Convert only when printing.
