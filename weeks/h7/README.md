# Week H7 · TPU and Trainium

> **Hardware track** · ~40 h · [← Week H6](../h6/README.md) · [Week H8 →](../h8/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/h7`

> 💡 **Big idea:** GPUs are general machines that learned matrix math. TPUs and Trainium are matrix machines with a little generality bolted on. Their heart is a systolic array: a grid of multiply-accumulate cells that keeps one tile of weights still while activations flow through it like paper through a printing press, so each number read from memory is used hundreds of times. The press is only worth having if you print many copies per plate, which is why batch size, padding, accumulator width and who-stays-still decide everything. This week you derive the array cycle by cycle, read the TPU paper through its own counters, simulate a pipelined 128 × 128 array exactly, and write a Trainium kernel in NKI.

🎯 **By Sunday you can:**
1. Derive that PE (k, n) of a weight-stationary array works on input row m at cycle m + k + n, and from it the latency M + K + N − 2 and one tile's utilization; simulate weight- and output-stationary arrays exactly (Exercises 1–3 pass).
2. Explain TPU v1 from its numbers: the 1,350 MAC-per-weight-byte ridge, 4,096 32-bit accumulators, why four of six apps were memory-bound, and why a 512 × 512 array was slower (Exercise 4 reproduces the paper's 18 µs and 32 µs).
3. Round FP32 to BF16 bit-exactly and show why matrix units accumulate in FP32: a BF16 running sum of 4,096 ones is 256 (Exercises 7–8), and find the same bug in a blocked kernel (drill D2).
4. State what `nc_matmul` computes and why its tiles are limited to 128 × 128 stationary and 512 moving, and choose which operand to keep stationary from the Tensor Engine cost model (Exercises 9–10).
5. Build a cycle-exact, vectorized simulator of a double-buffered 128 × 128 array that matches the BUILD.md timeline on every shape and runs 512 × 256 × 256 in ≤ 5 s, and a fused dense + bias + ReLU NKI kernel that passes the CPU simulator (`evaluate.py` prints `build target: PASS`).
6. Pass CS149 Assignment 4's correctness tests for the matrix transpose and the fused conv + max-pool kernels on the NKI simulator.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 hardware deep-dive time-box or its free alternative) | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build (CS149 A4 7 h, Scaling Book problems 1 h, build 7 h) | 15 |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

Lengths are the video lengths; the time column adds pauses for notes.

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [Dave Patterson, *Evaluation of the Tensor Processing Unit*](https://www.youtube.com/watch?v=fhHAArxwzvQ) (UC Berkeley EECS Colloquium, May 2017) 🆓 | All 56 min: a co-author presents the TPU paper weeks after it appeared. Watch before reading it | 1 h |
| ⭐ | [Onur Mutlu, *Computer Architecture Lecture 28: Systolic Array Architectures*](https://www.youtube.com/watch?v=jll-Xc9Gpnw) (ETH Zürich, Fall 2025, recorded 8 Jan 2026) 🆓 | All 43 min: Kung's systolic arrays, dataflows and their trade-offs, from the newest offering of the course | 0.75 h |
| | [Yu-Hsin Chen, *Design for Highly Flexible and Energy-Efficient Deep Neural Network Accelerators*](https://www.youtube.com/watch?v=brhOo-_7NS4) (MIT EEMS group) 🆓 | All 69 min: Eyeriss and the row-stationary dataflow, with energy across the memory hierarchy (notes §3) | 1.25 h |
| | [Stanford CS149 Lecture 18: *Hardware Specialization*](https://www.youtube.com/watch?v=2tAb3EgyjNw) (Fall 2023, the newest public recording) 🆓 | All 72 min: why specialized hardware wins on energy, from the course whose assignment you do this week | 1.25 h |
| ⭐ | [AWS, *How to Build High-Performance Kernels on AWS Trainium*](https://www.youtube.com/watch?v=rtOYVvP1H74) 🆓 | All 24 min: the compiler, kernel libraries and NKI, then the NeuronCore (SBUF, engines, data movement) with visual demos, ending with a FlashAttention forward kernel | 0.5 h |
| ⭐ | 🏢 Broadcast: *NKI Bootcamp, May 2026: TRN2/3 Hardware Deep Dive* (see [🏢 Internal](#-internal)). **Free alternative:** the NKI [Trainium2](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html) and [Trainium3](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium3_arch.html) architecture guides, every section | one or the other | 1.25 h |
| ⭐ | [AWS re:Invent 2025 AIM414, *Performance engineering on Neuron: How to optimize your LLM with NKI*](https://www.youtube.com/watch?v=e09mW8e8G-s) 🆓 | All 44 min: profiling a model on Trainium and writing a custom kernel to speed it up | 0.75 h |
| | [AWS re:Invent 2025 AIM3335, *AWS Trn3 UltraServers*](https://www.youtube.com/watch?v=c_1FhdXNUSE) 🆓 | All 53 min: Trainium3 and its UltraServer, from silicon to server, with how Anthropic optimizes Claude on Trainium | 1 h |
| | [Hot Chips 2025, Session 8: Machine Learning 2](https://www.youtube.com/watch?v=Zy3LfsAxc64) 🆓 | Only the third talk, *Ironwood* (Norm Jouppi and Sridhar Lakshmanamurthy), on TPU7x; skip to its title slide | 0.5 h |
| | [neuralkian, *How to Scale Your Model Series Part 2*](https://www.youtube.com/watch?v=8efmLH1jVPA) 🆓 | All 23 min: a walk through the Scaling Book's TPU chapter. Watch before reading it | 0.5 h |
| | [AWS re:Invent 2026, *Technical Innovations Keynote*](https://www.youtube.com/watch?v=0wajYQ2eZGA) 🆓 | Only 00:29:22–00:48:11: Trainium engineering, Trainium4 and the Trainium3SR deep dive (🆕) | 0.25 h |

## 🎓 University assignment

**Stanford CS149 *Parallel Computing*, Fall 2025: [Assignment 4, *Programming a Machine Learning Accelerator*](https://github.com/stanford-cs149/asst4-trainium2/tree/67a1f8bf24db0f12e8b95aaf13758b512d5e4b7d)**, the newest public offering (the repo's last commit is 21 Nov 2025). Part 1 studies vector-add kernels and has you write a matrix transpose on the Tensor Engine; Part 2 is a fused convolution + max-pool layer on Trainium2. Stanford students run it on a `trn2.3xlarge`. You run the correctness half on the NKI CPU simulator, which needs Linux x86_64 (a free Colab notebook works), and move the performance half to 🔥.

```bash
git clone https://github.com/stanford-cs149/asst4-trainium2 ~/ml-assignments/cs149-asst4
git -C ~/ml-assignments/cs149-asst4 checkout 67a1f8bf24db0f12e8b95aaf13758b512d5e4b7d
pip install neuronx-cc==2.* nki --extra-index-url=https://pip.repos.neuron.amazonaws.com  # the build's install too
cd ~/ml-assignments/cs149-asst4/part2
python3 test_harness.py --simulate --test_maxpool   # gate: the four correctness lines print "Passed"
```

The assignment uses the older `neuronxcc.nki` API (`nki.simulate_kernel`), which ships inside `neuronx-cc`; this week's own code uses the newer `nki` package. In simulation the harness's performance section can't run (it needs a Trainium device), so stop it after the correctness lines. `part1/run_benchmark.py` runs only on hardware; check your Part 1 kernels with this 8-line script instead, saved as `part1/sim_check.py`:

```python
import numpy as np
import neuronxcc.nki as nki
from kernels import vector_add_tiled, vector_add_stream, matrix_transpose
a, b = (np.random.rand(25600).astype(np.float32) for _ in range(2))
for k in (vector_add_tiled, vector_add_stream):
    assert np.allclose(nki.simulate_kernel(k, a, b), a + b), k.__name__
x = np.random.rand(1024, 512).astype(np.float32)
assert np.allclose(nki.simulate_kernel(matrix_transpose, x), x.T); print("Part 1 kernels correct")
```

This week, in order (7 h):
- **Part 0 and Part 1, Steps 1 and 2a (1 h):** read the handout's architecture overview and the vector-add kernels; answer the Step 1 and 2a questions by reasoning about DMA counts (you can't time them in simulation).
- **Part 1, matrix transpose (1.5 h):** write `matrix_transpose` with `nisa.nc_transpose`, 128 × 128 tiles at a time, through PSUM and back to SBUF. Pass `sim_check.py`.
- **Part 2, fused conv + max-pool (4.5 h):** small image without bias first, then the 224 × 224 image that doesn't fit in SBUF, then bias, then max-pool. Pass the four correctness tests.

The Part 1 profiling questions (Step 2b) and Part 2's performance targets need a `trn2` instance: they are 🔥. The repo is public, but Stanford students are graded on it: don't publish your solutions.

**Also this week (1 h): the Scaling Book's TPU problems.** Do Questions 1–6 of the [*Worked Problems*](https://jax-ml.github.io/scaling-book/tpus/#worked-problems) in *How to Think About TPUs* on paper, then check them against the book's answers. They use the same intensity arithmetic as Exercises 4 and 10, at the scale of a pod.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 2 h |
| ⭐ | Jouppi et al., *In-Datacenter Performance Analysis of a Tensor Processing Unit*, with the [paper guide](../../papers/tpu-v1.md) | see 📄 | 1.5 h |
| ⭐ | [*How to Scale Your Model*, ch. 2: *How to Think About TPUs*](https://jax-ml.github.io/scaling-book/tpus/) (Austin et al., Google DeepMind) 🆓 | "What Is a TPU?", "TPU Networking", "Key Takeaways" with the spec table, and Appendix B "How does a systolic array work?". The worked problems are in 🎓 | 1 h |
| ⭐ | NKI docs (Neuron SDK 2.34) 🆓: [*Trainium/Inferentia2 Architecture Guide*](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html), [*Matrix multiplication* tutorial](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/tutorials/matrix_multiplication.html), [*NKI CPU Simulator*](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/nki_simulator.html) | The architecture guide's "Tensor Engine" (with "Performance Consideration", the cost model of notes §8) and "Near-memory accumulation in PSUM"; the tutorial's "Basic compute kernel", "Tiling matrix multiplications" and the three "Optimization" sections; the simulator's "Quick Start", "Target Platform" and "Simulation Limitations" | 1 h |
| | Jouppi et al., *TPU v4* | the skim card in 📄 | 0.5 h |
| | Reference while you code: [NeuronCore-v3](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/neuron-core-v3.html) and [Trainium2](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium2.html) pages (peak numbers), [NKI performance guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/nki_perf_guide.html) 🆓 | look up, don't read through | (reference) |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Jouppi, Young, Patil, Patterson et al., *In-Datacenter Performance Analysis of a Tensor Processing Unit* (ISCA 2017) | deep | [papers/tpu-v1.md](../../papers/tpu-v1.md) | `exercises.py` #4 (the §7 tiling example), with #2 and #5–6 |
| Jouppi et al., *TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings* (ISCA 2023) | skim | card below | #10 (intensity at the tile) |

**Skim card: *TPU v4*** (Jouppi, Kurian, Li, Ma et al., 14 authors, ISCA 2023, [arXiv:2304.01433](https://arxiv.org/abs/2304.01433))
- **What:** Google's third TPU supercomputer: 4,096 chips whose interconnect is rewired by optical circuit switches, each chip with two TensorCores of four 128 × 128 MXUs, plus SparseCores for embeddings.
- **Why:** it shows where the TPU v1 lessons went: HBM instead of DDR3, bf16 for training, and a network that is reconfigured in software.
- **Key result:** 2.1× TPU v3 and 2.7× its performance per Watt; SparseCores speed up embedding-heavy models 5–7× in 5% of the die; the optical switches cost under 5% of the system.
- **Look at:** Figure 16, the rooflines of TPU v4, TPU v3 and the A100 with production models placed on them, and the per-chip spec table (275 bf16 TFLOP/s, 32 GiB of HBM at 1,200 GB/s).
- **Link:** https://arxiv.org/abs/2304.01433
- **Q1.** Compute TPU v4's ridge in FLOP per byte and compare it with TPU v1's 1,350 MACs per weight byte. What does the comparison say about which lesson of TPU v1's §7 was applied?
- **Q2.** Why would an embedding lookup run badly on an MXU, and what kind of processor is a SparseCore instead?

<details><summary>Skim-card answers</summary>

1. 275e12 / 1.2e12 ≈ 229 FLOP per byte of HBM traffic (all operands), against TPU v1's 1,350 MACs (2,700 operations) per byte of *weights*. Peak compute grew 3× (92 to 275 T) while off-chip bandwidth grew 35× (34 to 1,200 GB/s): the §7 finding that memory bandwidth, not MACs, was the lever.
2. A lookup gathers a few rows of a huge table with no reuse: about zero FLOPs per byte, at addresses that depend on the data. A systolic array needs operands it can reuse hundreds of times, so it would sit idle while the gather runs. SparseCores are small dataflow processors built for gathers, scatters and reductions next to memory.
</details>

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [Broadcast: *NKI Bootcamp, May 2026: TRN2/3 Hardware Deep Dive*](https://broadcast.amazon.com/videos/1940147) 🏢 | From the 16-video [NKI Bootcamp playlist](https://broadcast.amazon.com/channels/80392/playlists/78814?page=1). The Trainium2 and Trainium3 hardware as a kernel author sees it: the four engines and how they pipeline, the Tensor Engine reading only SBUF and writing only PSUM, the DMA subsystem, what Trainium3's MX formats change, and how to compute a kernel's achievable peak on paper. 1 h 11 min | 1.25 h time-box, counted in 📺 |
| [Broadcast: *NKI Bootcamp, May 2026: Writing your first functional Kernel*](https://broadcast.amazon.com/videos/1940091) 🏢 | Same playlist, 50 min: a hands-on walk from data movement to tiling to a correct (not yet fast) kernel. Optional companion to build Part B; the public alternative is the NKI quickstart | (optional) |
| [Wiki: *Neuron Kernel Interface (NKI)*](https://w.amazon.com/bin/view/AWS/Neuron/NKI) 🏢 | The team's hub page: docs, recorded talks, the NKI Library and nki-samples repos, and where to ask questions. It still names NKI 0.7.0 as current (written 19 Oct 2026); use the public release notes for 0.8.0 | 10 min |
| [Broadcast: *Programming with Neuron Kernel Interface (NKI)*](https://broadcast.amazon.com/videos/1323744) 🏢 | NKI's technical lead introduces the programming model on Trainium and Inferentia2, with transposes on the Tensor Engine as a running example. Broadcast shows no length; the transcript suggests about 50 minutes. The wiki warns that older talks use syntax NKI no longer supports | (🔥) |
| [Broadcast: *Session 2: Trainium Architecture Overview and Deep Dive w/ Ron Diamant*](https://broadcast.amazon.com/videos/535026) 🏢 | The Trainium1 design rationale: FP8, stochastic rounding, software-managed memory, the runtime. About 85 minutes, estimated from the transcript | (🔥) |

The spec's internal anchor, "internal NKI samples", resolves to the public [aws-neuron/nki-samples](https://github.com/aws-neuron/nki-samples) repo: the internal wiki page about it (*nki-samples Cookbook*) only documents how its docs are generated. So 🔍 uses the public repo.

## 🔍 Code reading

**[aws-neuron/nki-samples `src/nki_samples/tutorials/matrix_multiplication/matrix_multiplication_nki_kernels.py`, lines 347–502](https://github.com/aws-neuron/nki-samples/blob/ef43bf3c681f0ded474775dd28e3550b5a50b522/src/nki_samples/tutorials/matrix_multiplication/matrix_multiplication_nki_kernels.py#L347-L502)** (pinned at `ef43bf3`, 26 Oct 2026): `nki_matmul_fully_optimized_`, the tutorial's final kernel, which blocks M, N and K and keeps fp32 partial sums in SBUF. It is the kernel your build's Part B simplifies and the one drill D2 models. Answer these before checking [notes.md](notes.md#code-reading-answers):
1. What do `TILES_IN_BLOCK_M=16, TILES_IN_BLOCK_N=2, TILES_IN_BLOCK_K=8` buy, in arithmetic intensity, and what do they cost in SBUF for M = 4096?
2. Why is `result_tmps` float32, and why does it live in SBUF rather than PSUM?
3. Why is the K-block loop a `sequential_range` while the other loops are `affine_range`?
4. Why are the `rhs` tiles loaded once per K block outside the M loop, while the `lhsT` tiles are reloaded inside it? How many times is each operand read from HBM over the whole kernel?
5. What does the final loop do with `result_packed`, and why one DMA per row of tiles? Which step casts the result to the input dtype?

## 🧪 Exercises

Run: `pytest weeks/h7 -q` (tests) · `python check.py weeks/h7` (gate). 57 CPU tests in about a second, plus 3 neuron-marked tests of the build kernel that run only where `nki` and `neuronx-cc` are installed.

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `skew`, `unskew` | `exercises.py` | The input staircase of a systolic array and its inverse (notes §2) |
| 2 | `ws_systolic_matmul` | `exercises.py` | A cycle-by-cycle weight-stationary array: exact results, M + K + N − 2 cycles, the diagonal wavefront (§2; TPU paper Fig. 4) |
| 3 | `os_systolic_matmul` | `exercises.py` | Output-stationary: each PE owns an accumulator and finishes at i + j + K − 1 (§3) |
| 4 | `mxu_layer_time` | `exercises.py` | TPU v1's time per layer with double-buffered weight tiles; reproduces 18 µs and 32 µs for 600 × 600 (§4; paper §7) |
| 5 | `quantize_int8` | `exercises.py` | Symmetric int8, round half to even, per-tensor against per-channel scales on an outlier channel (§5) |
| 6 | `int8_gemm`, `max_safe_k` | `exercises.py` | Integer matmul with b-bit two's-complement wrap-around; the largest safe K for 16-, 24- and 32-bit accumulators (§5) |
| 7 | `round_to_bf16` | `exercises.py` | FP32 → BF16 round-to-nearest-even on the bits, with ties, overflow and every NaN kept (§6) |
| 8 | `matmul_lowp` | `exercises.py` | BF16 inputs with FP32 against BF16 accumulation; the sum of ones that stalls at 256 (§6) |
| 9 | `nki_tiled_matmul` | `exercises.py` | `nc_matmul` semantics in NumPy: `stationary.T @ moving`, the 128/128/512 limits, fp32 PSUM, one cast at the end (§7) |
| 10 | `tensor_engine_cycles` | `exercises.py` | The Tensor Engine cost model: max(N, 64) per MultiplyMoving, fast and background LoadStationary; why a GEMV wants the weights stationary (§8) |
| D1 | 🐛 A systolic simulator gets columns 0 and 1 right and every later column wrong, with the right cycle count | `debug_systolic_shift.py` | find and fix the silent bug |
| D2 | 🐛 A blocked bf16 matmul is within one rounding at K = 1024 but off by more than 1% at K = 8192, though each block is exact | `debug_bf16_accum.py` | find and fix the silent bug |

## 🛠 Build: a pipelined systolic array, and a fused NKI kernel

Part A: a cycle-exact simulator of a 128 × 128 weight-stationary array with two weight slots per PE, tile-tagged activations and one weight bus, which tiles any matmul and overlaps the next tile's weight load with the current tile's stream. Part B: dense + bias + ReLU as an NKI kernel (weights stationary, activations moving, fp32 PSUM, bias and ReLU fused into the Scalar Engine's copy-out), checked on the NKI CPU simulator. **Target:** exact integer results and the exact BUILD.md cycle count on six shapes, float32 within 1e-5, 512 × 256 × 256 simulated in ≤ 5 s, and Part B within the NKI tutorial's tolerance, measured by `python weeks/h7/build/evaluate.py [--nki]`. Calibrated on the reference (2,430 cycles, 84.3% utilization, 0.55 s); a version without pipelining (3,192 cycles), one with a single weight slot (3,576), one off by a cycle, one with fp16 accumulators and one with a Python loop over PEs all fail. **Compute:** CPU for Part A; free Colab for Part B. **Cost:** $0. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (25 min):** the weight-stationary array. Delete your `skew`, `unskew` and `ws_systolic_matmul`, rewrite them from the docstrings, then run `pytest weeks/h7 -k "skew or ws_"`.
- **Timed coding (15 min):** the Tensor Engine cost model. Same drill with `tensor_engine_cycles`: `pytest weeks/h7 -k test_te_`.
- **ML system design (45 min, out loud, then 15 min checking yourself):** *"Serve an 8B-parameter decoder at bf16 on Trainium2 with a p99 of 40 ms per output token and 20,000 output tokens/s in total, 2K-token contexts. Choose the batch size, the kernel strategy and the fleet size, and say when you would move to Trainium3SR or TPU 8i instead."* Rubric, scored 0–2 each: **requirements** (tokens/s, p99, context, quality floor, $ per million tokens), **data** (prompt and output length mix, burstiness), **model** (bytes of weights and KV cache per token, decode as a batch of GEMVs), **training** (none, but checkpoint layout and quantization), **evaluation** (p99 under a replayed trace, quality at lower precision), **serving** (sharding over 8 NeuronCores, the bandwidth floor per step, continuous batching, stationary weights, fused epilogues), **cost** (chips from tokens/s per chip, price per chip-hour), **risks** (tail latency, host overhead, simulator-only validation, KV blow-up). Model-answer outline: [notes.md](notes.md#system-design-outline).

## 🆕 State of the art (December 2026)

- **NKI 0.8.0 (Neuron SDK 2.34.0)**: released 30 Nov 2026. The custom NKI language is gone (every kernel is traced Python), kernels get on-device control flow (`if_else`, `while_loop`), `nki.execute()` runs a kernel on hardware without a framework, and NKI can now allocate memory and schedule instructions itself (experimental). Its known issues include a simulator/device mismatch on integer division (notes §7). Source: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/release-notes/components/nki.html (verified 2026-12-08)
- **Trainium3SR**: announced 1 Dec 2026, it pairs Trainium3 for prefill with a new SRAM-based chip for decode, because decode is limited by reading weights (notes §8). Amazon reports its Ergo model going from over 400 to up to 2,200 output tokens per second; Trainium4 now targets 10× Trainium3's compute in the second half of 2027. Source: https://www.aboutamazon.com/news/aws/aws-trainium3sr-ai-inference-chip (verified 2026-12-08)
- **TPU 8tx and TPU 8i Max**: Google's November 2026 systems built from TPU 8 silicon. TPU 8i Max puts two TPU 8i chips in one package for double the compute, SRAM and HBM bandwidth ("memory bandwidth is everything"); TPU 8tx adds confidential computing to TPU 8t. Source: https://www.youtube.com/watch?v=1lIrk27_I54 (verified 2026-12-08)
- **Systolic Linear Attention**: gated-delta linear attention ported directly to 256 × 256 TPU MXUs leaves half of each tile padded for 128-dimension keys; widening keys to 256 and grouping heads runs 2.1–2.6× faster than MaxText's kernel on TPU v7x. Padding to the array (notes §4) as a model-design constraint. Source: https://arxiv.org/abs/2611.06828 (verified 2026-12-08)
- **MIAO**: systolic arrays spread accumulation over a column of PEs, so MIAO gives early stages narrower accumulators and later stages wider ones, chosen under a perplexity constraint for MX-quantized LLMs. Exercise 6's accumulator-width question, solved per stage. Source: https://arxiv.org/abs/2611.19722 (verified 2026-12-08)
- **Agent Memory Scaling Laws for Verified Trainium Kernel Generation**: coding agents write Trainium kernels that must pass a formal verifier; a task-relevant in-context curriculum cuts output tokens to a solution about 2.9×, following an approximate power law in curriculum size. Source: https://arxiv.org/abs/2612.04978 (verified 2026-12-08)

## 🔥 Stretch

- **CS149 A4 on a real Trainium2:** Part 1 Step 2b (`neuron-profile`) and Part 2's performance targets (within 120% of the reference latency, float32 and float16). Only in a personal dev or sandbox AWS account, never a production one; follow the shutdown checklist in [build/BUILD.md](build/BUILD.md#-stretch).
- The rest of [BUILD.md's stretch goals](build/BUILD.md#-stretch): output-stationary at array scale, bf16 inputs, and a comparison with SCALE-Sim TPU.
- **DeltaFlow** ([arXiv:2612.06791](https://arxiv.org/abs/2612.06791), 4 Dec 2026): extends a GEMM systolic array to Gated DeltaNet and reports 38.4% end-to-end utilization, 10.38× an optimized TPU v6e baseline. Read §3 and work out why a stationary-weight array struggles with the chunked recurrence.
- **Pallas, the TPU kernel language:** [*Pallas tutorial, DevLabs 2026*](https://www.youtube.com/watch?v=3u5Md0GGY5E) (OpenXLA, 57 min) and the Pallas talk by Sharad Vikram in [Hot Chips 2025 Tutorial 2, part 1](https://www.youtube.com/watch?v=Ws0d475re0o). Compare its BlockSpecs with NKI's explicit DMAs.
- 🏢 The NKI Bootcamp attention tutorial videos (parts 1–4, 5–8 and 9–12 in the [playlist](https://broadcast.amazon.com/channels/80392/playlists/78814?page=1)), and the two older 🏢 talks in [🏢 Internal](#-internal).
- [Onur Mutlu, *Computer Architecture Lecture 27: Systolic Arrays*](https://www.youtube.com/watch?v=8zbh4gWGa7I) (ETH Zürich, Fall 2020, 65 min), for more worked examples, and [GPU MODE Lecture 88: *TinyTPU*](https://www.youtube.com/watch?v=kccs9xk09rw) (55 min; the listing gives only the title and speaker).

## 🗓 Day by day

- **Mon (4.5 h):** Patterson's TPU talk (1) · notes §0–3 (0.75) · TPU paper §1–2 with the guide (0.75) · Mutlu Lecture 28 (0.75) · Exercises 1 and 2 (1.25)
- **Tue (4.5 h):** Yu-Hsin Chen on Eyeriss (1.25) · TPU paper §4, §7 and §8 (0.75) · notes §4–6 (0.75) · Exercise 2, finishing (0.25) · Exercises 3 and 4 (1) · Exercise 5 (0.5)
- **Wed (4.5 h):** CS149 Lecture 18 (1.25) · Exercise 6 (0.5) · Exercises 7 and 8 (1) · debug drills D1 and D2 (0.5) · Scaling Book ch. 2 (1) · TPU v4 skim card (0.25)
- **Thu (4.5 h):** *Kernels on AWS Trainium* (0.5) · 🏢 TRN2/3 hardware deep dive, or the free Trainium2 and Trainium3 guides (1.25) · NKI docs (1) · notes §7–11 (0.5) · Exercises 9 and 10 (1) · TPU v4 skim card, finishing (0.25)
- **Fri (4.5 h):** re:Invent AIM414 (0.75) · Trn3 UltraServers (1) · the Hot Chips Ironwood talk (0.5) · *How to Scale Your Model* Part 2 (0.5) · the re:Invent 2026 keynote chapters (0.25) · 🎓 Scaling Book Questions 1–6 (1) · Build Part A: `schedule()` and the worked example (0.5)
- **Sat (9 h):** 🎓 CS149 A4 on Colab: setup, Part 0 and Part 1 with the transpose (2.5), Part 2 correctness (4.5) · Build Part A: the hazard and tile tags on paper (0.5), then the vectorized cycle loop (1.5)
- **Sun (8.5 h):** Build Part A: finish the loop and pass `evaluate.py` (1.5), sweep and log (1) · Build Part B on Colab: the NKI kernel and `evaluate.py --nki` (2) · code reading (2) · interview drills (2)

Total: 40 h.

## ✅ Gate (all required before Week H8)

- [ ] `python check.py weeks/h7` shows ✅. On a Mac it shows 🟡 because the 3 neuron-marked tests are skipped; that is allowed **only** if every other test passes and `pytest weeks/h7 -m neuron` passes on Colab
- [ ] CS149 A4: `sim_check.py` prints `Part 1 kernels correct`, and `test_harness.py --simulate --test_maxpool` passes its four correctness tests
- [ ] `python weeks/h7/build/evaluate.py --nki` (on Colab) prints `build target: PASS`, and your experiment log and write-up are in `log.md`
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. When does PE (k, n) of a K × N weight-stationary array work on input row m, and what is one tile's utilization?
  2. Why is TPU v1's ridge 1,350, and what does that say about MLP0 at batch 200?
  3. Why does an int8 matrix unit need 32-bit accumulators?
  4. What goes wrong if a matrix unit accumulates in bf16?
  5. What does `nc_matmul` compute, and what limits its tile sizes?
  6. For a decode GEMV on Trainium, which operand should be stationary, and why?

## 🆘 Stuck?

- **`pip install nki` finds nothing, or `import nki` fails on a Mac:** the wheel is Linux x86_64 only and needs Python ≥ 3.11. Use Colab, and pass `--extra-index-url=https://pip.repos.neuron.amazonaws.com`.
- **The neuron tests are skipped even on Colab:** the course's `conftest.py` runs them only when `neuronxcc` imports. Install `neuronx-cc==2.*` as well as `nki`.
- **CS149 imports fail with the new package:** the assignment uses `import neuronxcc.nki as nki` and `nki.simulate_kernel`, which come from `neuronx-cc`, not from the `nki` package. Don't port it to the new API.
- **Exercise 2 or drill D1: the first column or two are right and the rest are wrong:** you shifted registers in place from left to right, so a value raced across the row in one cycle. Shift from the far end, or assign from a copy.
- **Build: the cycle count is right for one tile but too high for several:** your weight loads don't overlap the previous tile's stream. Check both terms of $\ell_i$ and that tile i uses slot i mod 2.
- **Build: the hazard assert fires:** you committed a weight tile into a slot whose old tile still has activations in the array. Your `schedule()` is too optimistic; recheck $d_{i-2}$.
- **Build: exact on 4 × 4 but wrong on 128 × 128 with K = 200 or N = 300:** padding. The padded PEs must still shift data but must not count as active, and outputs for padded columns must be dropped.
- **Build: correct but slower than 5 s:** you loop over PEs in Python. Each cycle must be a handful of whole-array NumPy operations.
- **Part B: `nc_matmul` shape error:** the stationary tile must be (K ≤ 128, ≤ 128) and the moving tile (K, ≤ 512), both with K on the partition axis. Your weights are the stationary operand.
- **`check.py` is below 100%:** run `pytest weeks/h7 -k <name> -q`; each assertion message names the likely mistake.
