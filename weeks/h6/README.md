# Week H6 · Triton and FlashAttention in depth

> **Hardware track** · ~40 h · [← Week H5](../h5/README.md) · [Week H7 →](../h7/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/h6`

> 💡 **Big idea:** FlashAttention is one algorithm that has been rewritten three times, once for each GPU generation, and each rewrite moved the bottleneck to a new place:
> - **FA2 on the A100** cut the non-matmul work and spread the work across more of the GPU.
> - **FA3 on the H100** overlapped the exponentials with the matmuls and made FP8 accurate.
> - **FA4 on the B200** computes some of the exponentials in software and schedules the longest tiles first.
>
> Triton lets you write these kernels as operations on whole tiles, so you can concentrate on the loops and the numbers, not on single threads. It's like rebuilding the same engine for three different cars: the physics is the same, but which part limits the speed changes every time.

🎯 **By Sunday you can:**
1. Count attention's FLOPs by the convention the papers use, turn a kernel time into TFLOPs/s, and compute KernelBench's `fast_p` (Exercises 1–2), for example 137.4 GFLOP for a causal forward at $B = 4$, $H = 16$, $N = 4096$, $d = 64$.
2. Write Triton kernels with program ids, masked loads, an L2-friendly launch order and int64 offsets. All 12 Triton Puzzles print `Correct!`, and your Triton kernels for KernelBench level 1 problems 23 and 40 pass its correctness check.
3. Derive FlashAttention-2's forward and backward from the logsumexp alone, and implement both in NumPy. They should match float64 autograd with GQA, causal tile skipping and ragged lengths, using exactly 7 matmuls per backward tile and no $N \times N$ array (Exercises 9–10).
4. Ship the same algorithm in Triton. A2's six `test_flash` tests must pass, and `evaluate.py` must print `BUILD: PASS`:
   - error at most 2× (output) and 3× (gradients) PyTorch's own bf16 error
   - speed at least 0.5× (forward) and 0.4× (forward + backward) of SDPA's flash backend
   - extra memory at most 6× the bytes of $q$
   - bitwise-deterministic gradients
5. Explain what FA3 and FA4 change, and reproduce on the CPU the ordering of FA3's FP8 error table (per-tensor, per-block, Hadamard) and FA4's polynomial-exp2 error (Exercises 4–8).

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build | 15 (Triton Puzzles 4, KernelBench 2, build 9) |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

GPU MODE's reading-group lectures, plus talks by the authors of FA2, FA3, FA4 and Triton. The GPU MODE slides and notebooks are in [gpu-mode/lectures at `09a09b6`](https://github.com/gpu-mode/lectures/tree/09a09b68a691f979e1add2d5b0c6955b245bef42).

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [GPU MODE Lecture 14: Practitioners Guide to Triton](https://www.youtube.com/watch?v=DdTsX6DQk24) 🆓 | All of it (82 min). Follow along in the lecture's notebook (`lecture_014/`): the programming model, copying, a matmul and a faster matmul, benchmarking, autotuning | 1.4 |
| ⭐ | [GPU MODE Lecture 29: Triton Internals](https://www.youtube.com/watch?v=njgow_zaJMw) 🆓 | All of it (65 min): how `@triton.jit` becomes TTIR, TTGIR, LLVM IR, PTX and a cubin, and the passes in between (`lecture_029/presentation.md`). Notes §2 | 1.1 |
| | [GPU MODE Lecture 12: Flash Attention](https://www.youtube.com/watch?v=zEuwuCTEf_0) 🆓 | All of it (72 min): FlashAttention's forward written in PyTorch, Numba and CUDA (`lecture_012/`). It's a review of Week 10 and a look at register spilling | 1.2 |
| ⭐ | [Optimizing attention for modern hardware: Tri Dao](https://www.youtube.com/watch?v=cPwt1Y10gjI) 🆓 | All of it (36 min). The author of FlashAttention 1–3 on making attention fast on current hardware: a bridge from Week 10 to this week's three papers | 0.6 |
| ⭐ | [GPU MODE Lecture 36: CUTLASS and Flash Attention 3](https://www.youtube.com/watch?v=JwUcZwPOCpA) 🆓 | All of it (109 min). FA3's first author covers the recap, the FA3 algorithm, and how it becomes CUTLASS code (slides in `lecture_036/`). Watch it before the FA3 paper | 1.8 |
| ⭐ | [FlashAttention-4 by Ted Zadouri x GPU MODE](https://www.youtube.com/watch?v=kPKKvBqQoFI) 🆓 | All of it (46 min). FA4's first author on the paper; pair it with notes §6 | 0.8 |
| | [Phil Tillet and Thomas Raoux: Triton Today and Beyond](https://www.youtube.com/watch?v=FgesnWaMoZ4) 🆓 | All of it (52 min). Triton's creator, Phil Tillet, with Thomas Raoux on the state of Triton and where it is going. Watch it before the 🆕 items | 0.85 |
| | 🏢 time-box: [*Nvidia Hopper Architecture*](https://broadcast.amazon.com/videos/694005) (about 33 min) and [*Flash attention and its application in lmi_dist, vllm, lightLLM*](https://broadcast.amazon.com/videos/916049) (about 37 min), both on Broadcast 🏢. **Free alternative of the same length:** [GPU MODE Lecture 80: How FlashAttention 4 Works](https://www.youtube.com/watch?v=VPslgC9piIw) 🆓 (75 min) | The two internal talks are described in 🏢 below. The free alternative is a second walk through FA4 | 1.25 |

## 🎓 University assignment

No university course has a graded Triton problem set beyond the one optional part of CS336 A2, so this week uses three public, self-checking pieces.

**1. Triton Puzzles (Sasha Rush, Tejas Ramesh and Keren Zhou), all 12 puzzles, 4 h.** Pinned to commit `4d794ab`. [Repo](https://github.com/srush/Triton-Puzzles/tree/4d794abed02292081500ebf4b1e35cd5fc5fb019) · [Open in Colab at that commit](https://colab.research.google.com/github/srush/Triton-Puzzles/blob/4d794abed02292081500ebf4b1e35cd5fc5fb019/Triton-Puzzles.ipynb). The puzzles run in Triton's interpreter, so a CPU runtime is enough, and a visualizer shows which memory each program touched.

```bash
# Colab (a CPU runtime is fine): open the link above, then File > Save a copy in Drive.
# The notebook's first cell installs triton-viz and jaxtyping.
# Gate: every puzzle's test cell prints "Correct!"
```

- **Puzzles 1–8 (2 h):** Constant Add through Long Softmax. These are masks, broadcasting, a backward pass, and a softmax over a row longer than one block (the online softmax of Week 10).
- **Puzzle 9 (0.75 h):** Simple FlashAttention. This is Exercise 9 in miniature.
- **Puzzles 10–12 (1.25 h):** Two Dimensional Convolution, Matrix Multiplication, Quantized Matrix Mult.

**2. KernelBench (Ouyang et al., 2025), level 1 problems 23 (Softmax) and 40 (LayerNorm) in Triton, 2 h.** Pinned to commit `423217d`. [Repo](https://github.com/ScalingIntelligence/KernelBench/tree/423217d9fda91e0c2d67e4a43bf62f96f6d104f1) · [Paper](https://arxiv.org/abs/2502.10517). Each problem is a PyTorch `Model`. You write a `ModelNew` that computes the same thing with your own kernel, and the harness checks it on 5 random inputs and times it against PyTorch eager and `torch.compile`. The evaluation runs on Modal's GPUs from your laptop.

```bash
git clone https://github.com/ScalingIntelligence/KernelBench ~/ml-assignments/kernelbench
cd ~/ml-assignments/kernelbench && git checkout 423217d9fda91e0c2d67e4a43bf62f96f6d104f1 && uv sync
uv run modal token new                      # once
mkdir -p ~/kb && cp src/kernelbench/prompts/model_new_ex_add_triton.py ~/kb/23_softmax.py   # template: ModelNew calling a Triton kernel
uv run python scripts/run_and_check.py ref_origin=kernelbench dataset_src=local level=1 problem_id=23 \
    kernel_src_path=$HOME/kb/23_softmax.py backend=triton eval_mode=modal gpu=L40S
# gate: "[Eval] Kernel eval result" shows the kernel compiled and is correct; record both "[Speedup]" lines
```

- **Problem 23, Softmax (0.75 h):** the input is 4096 rows of 393,216 fp32 values. A row is 1.5 MB and fits in no single block, so you need a two- or three-pass online softmax.
- **Problem 40, LayerNorm (0.75 h):** each sample normalizes over 64 × 256 × 256 values. It's the same row-reduction problem, with a mean and a variance.
- **Setup and Modal (0.5 h).** An L40S costs $0.000553/s ($1.99/h) on Modal, and about 30 minutes of evaluations uses about $1 of the free credit. Use Exercise 2's `fast_p` on your two results; correctness gates, the speedup you only report.

**3. CS336 A2 §4.2.3, the optional Triton backward pass: this week's 🛠 Build.** [Handout](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/cs336_assignment2_systems.pdf) · [Repo](https://github.com/stanford-cs336/assignment2-systems). You cloned A2 at `ca8bc81` in Week 10, and it pins `torch~=2.11`. Your Week 10 PyTorch class and the build's Triton class must both pass:

```bash
cd ~/ml-assignments/cs336-a2 && uv run pytest -k test_flash   # gate, on a GPU: 6 passed
```

**Honor code:** CS336 follows the [Stanford Honor Code](https://ed.stanford.edu/academics/masters-handbook/honor-code). Keep your A2 code and your build kernel out of public repositories. The puzzles and KernelBench exist so that you work them yourself.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, with every code block run | 1.75 h |
| ⭐ | FlashAttention-2 with its guide | see 📄 | 1.5 h |
| ⭐ | FlashAttention-3 with its guide | see 📄 | 1.5 h |
| | [FlashAttention-4](https://arxiv.org/abs/2603.05451) (Zadouri et al., 2026) 🆓 | §3.1.1 Feeds and Speeds, §3.1.3 Emulation of the exponential function, §3.1.4 Skipping online softmax rescaling, §3.2.4 Deterministic backward pass, §3.3 Scheduling (Exercises 4–5) | 0.5 h |
| | Triton tutorials 🆓: [Fused Softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) and [Matrix Multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) | all of Fused Softmax; in Matrix Multiplication, "Motivations" and "L2 Cache Optimizations" (Exercise 3) | 0.5 h |
| | Triton skim card | see 📄 | 0.25 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (2023) | deep | [papers/flashattention-2.md](../../papers/flashattention-2.md) | `exercises.py` #9 and #10 (with #1) |
| FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision (2024) | deep | [papers/flashattention-3.md](../../papers/flashattention-3.md) | `exercises.py` #8 (with #6, #7) |
| FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (2022) | review from Week 10 | [papers/flashattention.md](../../papers/flashattention.md) | Week 10 |
| Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations (2019) | skim | card below | notes §2 |

**Skim card: Triton (Tillet, Kung and Cox, MAPL 2019).**
- *What:* a C-like language (Triton-C), an LLVM-based IR (Triton-IR) and a JIT compiler (Triton-JIT), all built around *tiles*, which are statically shaped multi-dimensional sub-arrays. A program instance owns a tile of the output. The compiler decides how threads cover it, including coalescing, shared-memory allocation and barriers.
- *Why:* operations that cuBLAS and cuDNN don't cover run poorly unless an expert writes CUDA for them.
- *Key result:* matrix multiplication on par with cuBLAS, and up to 3× faster than other DSLs on recurrent and transformer workloads; cuDNN's IMPLICIT_GEMM convolution reimplemented with no loss; and shift-convolutions.
- *Look at:* Fig. 3 (one program per block in Triton against one per thread in CUDA) and §5.2's machine-dependent passes: hierarchical tiling, memory coalescing, shared-memory allocation and synchronization.
- Today's Python `@triton.jit` replaced Triton-C, and the IR became the MLIR dialects TTIR and TTGIR (notes §2). [PDF](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)

Questions:
- Q1: In Fig. 3's model, what does one program instance own that a CUDA thread doesn't, and which jobs does that hand to the compiler?
- Q2: Triton-IR has no tunable keyword. How are tile sizes chosen in the paper, and what replaced that in today's Triton?

<details><summary>Answers</summary>

1. A whole tile of the work, such as a block of output rows and columns, instead of one element. The compiler then decides how the block's threads split the tile, coalesces their memory accesses, allocates and reuses shared memory, and inserts the barriers. In CUDA you write all of these by hand.
2. Triton-JIT's auto-tuner (§5.3) searches exhaustively over powers of two: 32–128 for tile sizes, 8–32 for micro-tiles, 1–4 for nano-tiles. Today you list candidate `triton.Config`s (block sizes, `num_warps`, `num_stages`) in `@triton.autotune`, keyed on input sizes. Higher-level DSLs such as Helion (🆕) derive the search space for you.

</details>

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [*Nvidia Hopper Architecture*](https://broadcast.amazon.com/videos/694005) 🏢 | The Hopper features FA3 is built on, from a presenter who had been working on FlashAttention: thread block clusters and distributed shared memory, TMA copies from global to shared memory that skip registers, and FP8. It explains why address computation used to cost FlashAttention registers and occupancy. Broadcast shows no length; about 33 minutes, judging by the transcript. Watch before FA3 §2.2 | in the 📺 time-box |
| [*Flash attention and its application in lmi_dist, vllm, lightLLM*](https://broadcast.amazon.com/videos/916049) 🏢 | An internal session on FA and FA2's parallelization over batch and query blocks. It explains why that fails for decoding (one query per step), how flash-decoding's split over the KV length fixes it, and how serving engines integrate these kernels. About 37 minutes, judging by the transcript. A good warm-up for the system-design prompt | in the 📺 time-box |
| [*OpenAI Triton Compiler*](https://broadcast.amazon.com/videos/726661) 🏢 🔥 | A reading-group introduction to an early Triton: Python-first kernels lowered through Triton's IR. A discussion follows of where it shone (an attention kernel in a few hundred lines) and its limits at the time: hand-written block-size heuristics, dynamic shapes, and a compiler tied closely to NVIDIA GPUs. About 28 minutes, judging by the transcript. Compare it with the Tillet and Raoux talk to see what changed | 🔥 0.5 h, outside the 40 h |

## 🔍 Code reading

**[triton-lang/triton `python/tutorials/06-fused-attention.py`](https://github.com/triton-lang/triton/blob/b7ddcf86c095de79527ba3098503e73158bb94bd/python/tutorials/06-fused-attention.py)** (at `b7ddcf8`, the v3.9.0 release). This is Triton's own FlashAttention-2 forward and backward, the design your build follows, with tensor descriptors, autotuning and optional warp specialization added. Read `_attn_fwd_inner` (L47–109), `_attn_fwd` (L174–246), the three backward kernels (L248–502) and `_attention.forward`/`backward` (L503–620). Answer before checking [notes.md](notes.md#code-reading-answers):
1. The forward stores `M`, the statistic the backward needs. In what units is it, and how does the backward ([L586–590](https://github.com/triton-lang/triton/blob/b7ddcf86c095de79527ba3098503e73158bb94bd/python/tutorials/06-fused-attention.py#L586-L590)) undo the $\log_2 e$ and `sm_scale` factors in $dQ$ and $dK$?
2. Why does `l_i` start at 1.0 rather than 0 (L215), and does it matter?
3. What do `STAGE` 1, 2 and 3 mean (L55–60, L223–239), and how does this implement "mask only the diagonal block"?
4. Why must `BLOCK_N1 % BLOCK_M1 == 0` (L285), and what is `BLK_SLICE_FACTOR` (L587) for?
5. How does the backward avoid atomic adds on $dQ$, and what does that cost? Why is the offset computed as `(bhid * N_CTX).to(tl.int64)` (L384)?

## 🧪 Exercises

Run: `pytest weeks/h6 -q` (tests) · `python check.py weeks/h6` (gate). All 57 CPU tests run in NumPy in well under a minute. The 7 tests marked `gpu` check your build and are skipped without CUDA.

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `attention_flops` | `exercises.py` | The FLOP convention: $4 N_q N_k d$ per head, halved for causal, 2.5× for the backward (FA2 §4.1) |
| 2 | `fast_p` | `exercises.py` | KernelBench's metric: the fraction of problems both correct and more than $p$× faster |
| 3 | `grouped_pid_to_tile`, `blocks_loaded` | `exercises.py` | The Triton matmul tutorial's grouped launch order: 54 blocks loaded instead of 90 |
| 4 | `causal_tile_costs`, `list_schedule` | `exercises.py` | Longest-processing-time-first scheduling of causal tiles (FA4 §3.3) and Graham's bound |
| 5 | `fit_exp2_poly`, `exp2_poly` | `exercises.py` | Software exp2 by Cody–Waite range reduction and a minimax polynomial (FA4 §3.1.3) |
| 6 | `fwht`, `incoherent_rotate` | `exercises.py` | The fast Walsh–Hadamard transform and FA3's random-sign rotation, in $O(d \log d)$ |
| 7 | `round_to_e4m3`, `quantize_dequantize` | `exercises.py` | Simulated FP8 (E4M3) and per-block scales |
| 8 | `fp8_attention` | `exercises.py` | FA3's accuracy experiment (Table 3): per-tensor, per-block, rotated |
| 9 | `flash_forward` | `exercises.py` | FA2 forward in log2 units: one statistic, tile skipping, GQA, windows, FA4's lazy rescaling |
| 10 | `flash_backward` | `exercises.py` | The deterministic two-pass backward from $L$ alone, with GQA: 7 matmuls per tile, no atomics |
| D1 | 🐛 Non-causal attention is wrong whenever $N$ isn't a multiple of 64, while causal is always right | `debug_masked_load.py` | find and fix the silent bug |
| D2 | 🐛 The forward matches SDPA to 1e-10 but `gradcheck` fails, and dV is too large | `debug_lse_backward.py` | find and fix the silent bug |

## 🛠 Build: FlashAttention-2 forward and backward in Triton

Fill in the seven TODOs of [`build/starter.py`](build/starter.py): the forward's inner loop and epilogue, the $D$ preprocess, and the two backward kernels that own $dK, dV$ and $dQ$ (A2 §4.2.3). Develop in Triton's CPU interpreter, then measure on a GPU. **Target:**
- T1: error ≤ 2× (output) and ≤ 3× (gradients) PyTorch's own bf16 error, on 6 configurations
- T2: ≥ 0.5× SDPA's flash-backend speed in the forward and ≥ 0.4× in forward + backward (causal, $B = 4$, $H = 16$, $N = 4096$, $d = 64$)
- T3: extra memory ≤ 6× bytes($q$) at $N = 16384$
- T4: bitwise-equal gradients across runs

These are measured by `python weeks/h6/build/evaluate.py results.json`. **Compute:** an Ampere or newer GPU for about 3 h. 🆓 Use a Modal L4 on the Starter plan's credits (about $2.20), or 💲 a Lambda 1× A6000 at $1.09/h (about $3.30). Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (45 min):** `flash_backward`. Delete your implementation, rewrite it from a blank function, then run `pytest weeks/h6 -k flash_backward`. If you have time left, do the same for `flash_forward` in 30 minutes.
- **Whiteboard (15 min, out loud):**
  - derive $dS = P \circ (dP - D)$ with $D = \mathrm{rowsum}(dO \circ O)$
  - count the backward's matmuls with and without atomics (5 against 7)
  - explain from the H100's numbers why the exponentials take half as long as the matmuls at $d = 128$
- **System design (45 min):** choose the attention kernels, numerics and scheduling for a 30B GQA model with 128k context, trained and served on a mix of H100s and B200s, for an RL team that needs reproducible gradients. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline).

## 🆕 State of the art (December 2026)

- **Triton 3.9**: released on 27 October 2026. It removes block pointers in favor of tensor descriptors, `x.exp()` on fp16 now fails to compile, and a Python scalar no longer widens `tl.maximum` and similar functions. Code from older tutorials needs a port. This week's starter uses only plain pointers and masks. Source: https://github.com/triton-lang/triton/releases/tag/v3.9.0 (verified 2026-12-08)
- **FlashAttention-4 ships as weekly betas**: the CuTe-DSL kernels from the FA4 paper are the `flash-attn-4` package; 4.0.0b42 came out on 2 December 2026, a week after b41. Source: https://pypi.org/project/flash-attn-4/ (verified 2026-12-08)
- **FA4's pipeline in a Triton dialect**: *Efficient FlashAttention on Blackwell via Fixed-Shift Softmax and Persistent Scheduling* (September 2026) builds an FA4-style kernel in Triton TLX. It reports 7.3% higher geometric-mean throughput than FA4 on B200 at $d = 128$. Source: https://arxiv.org/abs/2610.02229 (verified 2026-12-08)
- **ZYFA, FP8 attention on AMD**: targets the MI355X, which doesn't track matrix-instruction completion in hardware, so the ping-pong overlap has to come from instruction order. It also scales probability blocks by a power of two before rounding $P$ to FP8, the part of FP8 error that Exercise 8 doesn't model. Source: https://arxiv.org/abs/2611.07496 (verified 2026-12-08)
- **FP4 attention**: *Hardware-Aware FP4 FlashAttention-4* (September 2026) maps scores straight to FP4 probabilities on GB200 for inference. It reports that every MXFP4 probability and value training run it tried diverged. Source: https://arxiv.org/abs/2609.04105 (verified 2026-12-08)
- **Helion 1.6.1**: released on 30 November 2026. It is PyTorch's Python-embedded kernel language: you write PyTorch operations over tiles, and it derives a configuration space and autotunes it. Triton is the default backend, with a CuTe backend recommended on B200 and B300. Source: https://github.com/pytorch/helion and https://pypi.org/project/helion/ (verified 2026-12-08)

## 🔥 Stretch

- The build's stretch goals ([BUILD.md](build/BUILD.md#-stretch)): autotuning, lazy rescaling, sliding windows, varlen, an FP8 forward, a persistent LPT kernel, and a comparison with flash-attn and the tutorial.
- KernelBench level 1 problem 97 (`ScaledDotProductAttention`: $B = 32$, $H = 32$, $N = 512$, $d = 1024$ in fp32) and level 3 problem 43 (`MinGPTCausalAttention`). Problem 97's head dimension is far beyond the build's; what has to change?
- Port `starter.py` to Triton 3.9's tensor descriptors (`tl.make_tensor_descriptor`), and compare speed with the pointer version.
- [GPU MODE Lecture 18: Fusing Kernels](https://www.youtube.com/watch?v=m6BSREnQ84U) (83 min) and [Lecture 124: Helion High-Level Kernel Programming Meets Agents and Megakernels](https://www.youtube.com/watch?v=5WoxAhvhJuU) (83 min).
- The 🔥 internal Triton compiler talk above.

## 🗓 Day by day

The puzzles, exercises and interpreter work need only a laptop and Colab. The GPU is needed only on Sunday, through Modal or Lambda.

- **Mon (4.5 h):** Lectures 14 and 29 (2.5 h). Notes §1–2 (0.5 h). Exercises 1–3 (0.75 h). Triton Puzzles 1–4 (0.75 h).
- **Tue (4.5 h):** Triton Puzzles 5–8 (1.25 h), 9 (0.75 h) and 10–12 (1.25 h). Triton tutorials (0.5 h). Triton skim card (0.25 h). Exercise 4, after the scheduling part of notes §6 (0.5 h).
- **Wed (4.5 h):** Lecture 12 (1.2 h). Tri Dao's talk (0.6 h). The FA2 paper with its guide (1.5 h). Notes §3–4 (0.7 h). Debug drills D1–D2 (0.5 h).
- **Thu (4.5 h):** Exercise 9 (1.3 h). Exercise 10 (1 h). Build TODOs 1–4 in the interpreter (2.2 h).
- **Fri (4.5 h):** Lecture 36 (1.8 h). Notes §5 (0.3 h). The FA3 paper with its guide (1.5 h). Exercises 6–7 (0.9 h).
- **Sat (9 h):**
  - talks: Tillet and Raoux (0.85 h), Zadouri on FA4 (0.8 h), the 🏢 time-box or Lecture 80 (1.25 h)
  - FA4 sections (0.5 h), notes §6–8 (0.25 h)
  - Exercises 8 and 5 (1.05 h)
  - build TODOs 5–7 in the interpreter (2.3 h), the A2 adapter (0.5 h)
  - KernelBench setup (0.5 h), code reading, first pass (1 h)
- **Sun (8.5 h):**
  - KernelBench problems 23 and 40 (1.5 h)
  - 🛠 build on the GPU: tests, tuning, profiling, the graded run (3 h), then the log and the write-up (1 h)
  - code reading, answers (1 h)
  - 🎤 interview (2 h)

Total: 40 h.

## ✅ Gate (all required before Week H7)

- [ ] `python check.py weeks/h6` shows ✅ for the 57 CPU tests. On a laptop the 7 GPU tests show as skipped, so also run `pytest weeks/h6 -m gpu` on the GPU and see them pass.
- [ ] Triton Puzzles: all 12 puzzles print `Correct!`. KernelBench level 1 problems 23 and 40 pass correctness with `backend=triton`.
- [ ] `uv run pytest -k test_flash` passes in A2 on a GPU (6 tests).
- [ ] Build target met (`evaluate.py` prints `BUILD: PASS`) and logged in your journal.
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. What problem does the online softmax solve, and what does FA2 change about it?
  2. Why is FlashAttention faster than standard attention at the same FLOPs?
  3. Derive $D_i$ and say why it matters.
  4. What does a deterministic backward cost, and why would you pay it?
  5. Why does FA3 rotate $Q$ and $K$ by a Hadamard matrix before FP8, and why does that leave attention unchanged?
  6. Why can FA4 skip rescaling, and what bounds the risk?

## 🆘 Stuck?

- **`tl.make_block_ptr` raises `NotImplementedError`, or `x.exp()` won't compile on fp16:** you're on Triton 3.9. Use plain pointers and masks as the starter does, or tensor descriptors. Cast to float32 before calling math methods. A2's environment pins an older PyTorch and its Triton.
- **Triton on a Mac or a T4:** Triton publishes no macOS wheels, so use a Colab CPU runtime for the interpreter and the puzzles. bf16 kernels need compute capability 8.0 or newer (A10, A6000, L4, A100, H100), so the build can't run on a T4.
- **The forward is right when $N$ is a multiple of the block size and wrong otherwise:** a masked load fills padded keys with `other=0.0`, which is a real score, not $-\infty$ (D1, and the starter's TODO 2).
- **The forward is right but the gradients are wrong:** you rebuilt $P$ from $m$ instead of $L = m + \log \ell$ (D2), you mixed log2 and natural-log units, or a scale factor is missing on $dK$ or $dQ$. Exercise 10 on the same input tells you which.
- **NaN only in some rows:** a row whose keys are all masked gives $-\infty - (-\infty)$. Guard it as Exercise 9 does, and mask the stores of padded query rows.
- **Correct in the interpreter, wrong or crashing on the GPU:** `tl.dot` needs both tile sides to be at least 16, and both operands in the same dtype, so cast `p` to `v`'s dtype before the second dot. Offsets overflow int32 past $2^{31}$ elements, so compute them in int64 (notes §2).
- **`OutOfResources: shared memory`:** lower `BLOCK_N` or `num_stages` for that head size. fp32 tiles take twice the space of bf16 ones.
- **T2 fails narrowly:** check that tiles above the diagonal are never visited and that the unmasked loop contains no mask code. Then tune `BLOCK_M`, `BLOCK_N`, `num_warps` and `num_stages`, forward first.
- **T4 fails:** some output is written by two programs, or you used `tl.atomic_add`. Each tile of $dQ$, $dK$ and $dV$ must have exactly one writer.
- **A2 says "Expected one tensor of shape (4, 128) in saved tensors":** save the logsumexp, with shape `q.shape[:-1]`. Don't save $m$ and $\ell$ separately.
