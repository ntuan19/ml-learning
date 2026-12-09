# Week H5 · Fast matmul and Tensor Cores

> **Hardware track** · ~40 h · [← Week H4](../h4/README.md) · [Week H6 →](../h6/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/h5`

> 💡 **Big idea:** A modern GPU can multiply matrices far faster than it can fetch them, so a fast matmul is a logistics problem. You choose tiles whose arithmetic intensity beats the memory that serves them, lay them out in shared memory so no two lanes fight over a bank, keep several tiles in flight so the tensor cores never wait, and schedule blocks so neighbours share L2. It is like running a restaurant kitchen whose chef cooks a thousand times faster than the delivery van drives: everything comes down to what sits on the counter, and when. This week you climb from a 1% kernel to a tensor-core kernel at 70% of cuBLAS, and you measure every step.

🎯 **By Sunday you can:**
1. Compute the global- and shared-memory traffic per output and the arithmetic intensity of any block and thread tiling, and predict from them the order of Boehm's six FP32 kernels on your own T4 run.
2. Derive the 128-byte swizzle, prove that it is a bijection that keeps 16-byte vectors intact, and show it removes the 8-way `ldmatrix` conflict of a 16 × 64 BF16 tile (Exercises 3–4 pass).
3. Emulate `mma.sync.m16n8k16` lane by lane from the PTX fragment tables, and round FP32 to BF16 bit-exactly like PyTorch, including ties, overflow and NaN.
4. Derive the pipeline period max(C, (L + C)/S), fit it to ThunderKittens Table 1 (L ≈ 2C), and choose the number of TMA stages for your kernel.
5. Write an H100 BF16 GEMM with TMA, `wgmma`, mbarriers and warp specialization that reaches **≥ 70% of cuBLAS at M = N = K = 4096 and 8192**, with relative error ≤ 4e-3, measured by `evaluate.py`.
6. Explain when FP8 per-tensor scaling fails and MX block scaling doesn't, with numbers from Exercise 9.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 Hopper talk time-box or its free alternative) | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build (MIT labs 4 h, build 11 h) | 15 |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

All GPU MODE lectures are free on its YouTube channel; lengths are the video lengths.

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [GPU MODE Lecture 45: *Outperforming cuBLAS on H100*](https://www.youtube.com/watch?v=ErTmTCRP1_U) (Pranjal Shankhdhar) 🆓 | All 76 min: the author of this week's H100 worklog presents it. Watch it first; the build follows the same kernels | 1.25 h |
| ⭐ | [GPU MODE Lecture 23: *Tensor Cores*](https://www.youtube.com/watch?v=hQ9GPnV0-50) (Vijay Thakkar and Pradeep Ramani) 🆓 | All 108 min on programming tensor cores; the slides are linked from the [GPU MODE lectures repo](https://github.com/gpu-mode/lectures) | 1.75 h |
| ⭐ | [GPU MODE Lecture 57: *CuTe*](https://www.youtube.com/watch?v=vzUhbDO_0qk) (Cris Cecka) 🆓 | All 85 min on CuTe, the layout library under CUTLASS 3 and 4. Pairs with Exercise 5 and the CuTe docs in 📖 | 1.5 h |
| | [GPU MODE Lecture 75: *GPU Programming Fundamentals + ThunderKittens*](https://www.youtube.com/watch?v=Cl2B_hmg4gA) (William Brandon; Simran Arora) 🆓 | All 159 min: a fundamentals talk, then ThunderKittens from one of its authors. Watch before the paper | 2.75 h |
| | [GPU MODE: *Learning CUTLASS the hard way*](https://www.youtube.com/watch?v=_ZOK0WmGm7o) (Kapil Sharma, March 2026) 🆓 | All 71 min, the talk of his [blog post](https://www.kapilsharma.dev/posts/learn-cutlass-the-hard-way/): from a naive FP32 kernel through WMMA, swizzling and pipelining to a tuned CUTLASS BF16 kernel on an RTX 4090. The bridge from Boehm's ladder to tensor cores | 1.25 h |
| | 🏢 Broadcast: *Nvidia Hopper Architecture* (see [🏢 Internal](#-internal)). **Free alternative:** NVIDIA's [*Hopper Architecture In-Depth*](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) blog, the sections on thread block clusters, distributed shared memory, the asynchronous execution features (TMA and the transaction barrier) and the fourth-generation tensor core | one or the other | 0.5 h |

## 🎓 University assignment

**MIT 6.S894 *Accelerated Computing*, Fall 2025 (Jonathan Ragan-Kelley): [Lab 9](https://accelerated-computing.academy/fall25/labs/lab9) Parts 0, 1 and 5, and [Lab 10](https://accelerated-computing.academy/fall25/labs/lab10) Part 0. Lab 10 Part 1 is your build.** These are the newest public H100 labs we know of: TMA loads and stores with mbarriers (Lab 9), then `wgmma` on unswizzled and 64-byte-swizzled shared memory (Lab 10), with MIT's own helper headers. Lab 9 Parts 2–4 are 🔥 (see Stretch).

MIT students submit through **Telerun**, MIT's remote-GPU service, which outside learners can't use. The code is plain CUDA, so you compile it with Telerun's exact flags and run it on your rented H100 (the build's GPU session):

```bash
git clone https://github.com/accelerated-computing-class/lab9 ~/ml-assignments/6s894-lab9
git -C ~/ml-assignments/6s894-lab9 checkout fd927b3ffcf97554db660b2b0e3440bfb6c66bc8
git clone https://github.com/accelerated-computing-class/lab10 ~/ml-assignments/6s894-lab10
git -C ~/ml-assignments/6s894-lab10 checkout d278c7e08843dcd9f8ddc41300b7b17ff7be0df7
# Telerun's H100 flags (CUDA 12.8), plus the libraries each file's "// TL+" header lists (-lcuda, -lcublas):
cd ~/ml-assignments/6s894-lab9
nvcc -O3 --use_fast_math -gencode "arch=compute_90a,code=[sm_90a,compute_90a]" --expt-relaxed-constexpr \
     --std=c++20 0-tma-single-load.cu -lcuda -o tma0 && ./tma0      # prints "Correct output!"
```

Deliverables, in the handouts' order: **Lab 9 Part 0 (prelab)**, a single-block, single-lane, single-tile TMA load in `0-tma-single-load.cu`; **Part 1**, the same as a TMA store in `1-tma-single-store.cu`; **Part 5**, the 64-byte swizzle pattern in `5-tma-swizzle.cu` (the handout notes it repeats every 512 bytes: compare with your Exercise 3). **Lab 10 Part 0**, one `m64n8k16` `wgmma` in `0-m64n8k16-wgmma.cu`, then two 64-byte-swizzled ones for K = 32 in `1-swizzle-m64n8k32-wgmma.cu`. Each file checks itself and prints `Correct output!` on success. Write and compile all of them offline on Saturday (`nvcc` needs no GPU), then run them in the first 30 minutes of Sunday's H100 session.

Two quirks of the Lab 10 harness. `h100-matmul.cu` creates the cuBLAS handle inside the timed call (notes §10). And it requires every entry of C to be within an absolute 0.01 of cuBLAS's. With N(0, 1) inputs, the entries of an 8192³ product are around ±90, where one BF16 step is 0.5, so a correct kernel that sums in a different order from cuBLAS can fail it. The build's harness (`starter.py`) takes the same kernel interface, but checks relative error instead. The labs are public, but MIT students are graded on them: don't publish your solutions.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 2 h |
| ⭐ | [Simon Boehm, *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog*](https://siboehm.com/articles/22/CUDA-MMM) (2022) 🆓 | Kernels 1–6 closely (they are Build Part A), then kernels 9–10 (autotuning, warptiling) for the ideas. Code at [SGEMM_CUDA `5a7dcc5`](https://github.com/siboehm/SGEMM_CUDA/tree/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels) | 1.25 h |
| ⭐ | [Pranjal Shankhdhar, *Outperforming cuBLAS on H100: a Worklog*](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) (2024) 🆓 | Kernels 1–5 closely (they are Build Part B), then 6–11 for the 🔥 ideas. Code at [fast.cu `2dfe5e2`](https://github.com/pranjalssh/fast.cu/tree/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul) | 0.75 h |
| ⭐ | ThunderKittens, with the [paper guide](../../papers/thunderkittens.md) | see 📄 | 1.25 h |
| | Luo et al., *Dissecting the Hopper GPU* | the skim card in 📄 | 0.5 h |
| | [CuTe docs: *01_layout*](https://github.com/NVIDIA/cutlass/blob/53cf432ba9159479f80a175964ba06265c1e41a7/media/docs/cpp/cute/01_layout.md) and the "Coalesce" section of [*02_layout_algebra*](https://github.com/NVIDIA/cutlass/blob/53cf432ba9159479f80a175964ba06265c1e41a7/media/docs/cpp/cute/02_layout_algebra.md), CUTLASS at `53cf432` 🆓 | "Layout", "Coordinate Mapping", "Index Mapping", then "Coalesce" | 0.25 h |
| | Reference while you code: [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) §9.7.16.5.8 (m16n8k16 fragments), §9.7.17 (`wgmma`); [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) §2.3.4.2 (banks) and [§4.13 Asynchronous Data Copies](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html) (TMA, swizzle modes) 🆓 | look up, don't read through | (reference) |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Spector, Arora, Singhal, Fu and Ré, *ThunderKittens: Simple, Fast, and Adorable AI Kernels* (2024) | deep | [papers/thunderkittens.md](../../papers/thunderkittens.md) | `exercises.py` #3 (App. C swizzle), with #4 and #8 |
| Luo et al., *Benchmarking and Dissecting the Nvidia Hopper GPU Architecture* (2024) | skim | card below | #6 |

**Skim card: *Benchmarking and Dissecting the Nvidia Hopper GPU Architecture*** (Luo, Fan, Li, Du, Wang and Chu, 2024, [arXiv:2402.13499](https://arxiv.org/abs/2402.13499))
- **What:** instruction-level microbenchmarks of the memory hierarchy and tensor cores on an A100, an RTX 4090 and an H800 PCIe (the export version of the H100, 114 SMs).
- **Why:** the only public measurements of what `mma.sync` and `wgmma` actually reach on Hopper, and of the latency of each memory level.
- **Key result:** `mma.sync` reaches on average only 62.9% of Hopper's tensor peak (§IV-C, Table VII). `wgmma.m64n256k16` with FP32 accumulation reaches 728.5 of 756.5 TFLOP/s on zero inputs but 665.4 on random ones, because the card hits its 350 W power limit (Table VIII).
- **Look at:** Table VIII (wgmma SS versus RS, zero versus random) and Table X (throughput against N: keep N ≥ 64). Also Table IV (latencies: L2 263 cycles, global 479).
- **Link:** https://arxiv.org/abs/2402.13499
- **Q1.** Why does the random-input `wgmma` run slower than the zero-input one, and what does that mean for how you benchmark your kernel?
- **Q2.** Table X shows `wgmma` throughput falling for N < 64. Which tile shapes does that rule out for your build?

<details><summary>Skim-card answers</summary>

1. Random bits toggle many more transistors than zeros, so the tensor cores draw more power. The H800 PCIe reaches its 350 W cap and lowers its clock (665.4 against 728.5 TFLOP/s). Benchmark with random inputs, run long enough to reach steady clocks, and compare against cuBLAS on the same data in the same session.
2. Any tile whose per-warpgroup N is below 64: thin tiles waste tensor-core issue slots. A 128 × 256 tile with two consumer warpgroups issues `m64n256k16`, the shape Luo et al. measure at the top of Table X.
</details>

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [Broadcast: *Nvidia Hopper Architecture*](https://broadcast.amazon.com/videos/694005) 🏢 | A talk on the Hopper features this week programs: thread block clusters and distributed shared memory, the TMA (address generation, out-of-bounds predicates, freeing registers), swizzled shared-memory layouts and bank conflicts, and FP8 with the Transformer Engine. Broadcast shows no length; the transcript suggests about 30 minutes | 0.5 h time-box, counted in 📺 |
| [Wiki: LLM Inference Engine, *KnowledgeSharing*](https://w.amazon.com/bin/view/Alexa/MLX/LLMInferenceEngine/KnowledgeSharing) 🏢 | A team's curated CUDA reading list. Its two GTC talks are the useful part for this week: *CUTLASS: Software Primitives for Dense Linear Algebra at All Levels and Scales within CUDA* (GTC 2018, S8854) and *Developing CUDA Kernels to Push Tensor Cores to the Absolute Limit on NVIDIA A100* (GTC 2020, S21745), both on NVIDIA On-Demand. Optional | (🔥) |

## 🔍 Code reading

**[HazyResearch/ThunderKittens `kernels/gemm/bf16_h100/bf16_h100_gemm.cu`](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/bf16_h100/bf16_h100_gemm.cu)** (pinned at `67845f5`, 12 Sep 2026, 245 lines), together with the template it plugs into, [`prototype/lcf/lcf.cuh` lines 40–65](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/prototype/lcf/lcf.cuh#L40-L65). This is a complete warp-specialized, persistent, TMA-fed H100 GEMM in about 100 lines of kernel code, the shape your build is aiming at. Answer these before checking [notes.md](notes.md#code-reading-answers):
1. `common_setup` (lines 29–49): for M = N = K = 4096 with `matmul_template<2,4,8>` as `main` runs it, compute Rblocks, Cblocks, super_rows and final_rows, and the tiles of task ids 0, 1 and 8. Which branch is the fix for drill D2?
2. Lines 52 and 68: the producer drops to 40 registers and the consumers rise to 232. Check the budget against 65,536 registers per SM, and say how many registers per thread the `rt_fl<16, 256>` accumulator needs.
3. Lines 13–14 and 23: how much shared memory do four input stages plus the finish block need, and how does `lcf.cuh` (`FINISH_BLOCK_OFFSET`, `SAFE_STAGES_BETWEEN_BLOCKS`) make it fit in 227 KB?
4. Line 26 hard-codes a persistent grid of 132 blocks. What happens on a 114-SM part, and what should the code do instead?
5. `run_benchmark` (lines 109–190): how does it evict L2, why does it sleep 500 ms, and how does its timing differ from `kernels/gemm/educational_h100/launch.cu` (host `chrono`, one call, tolerance 0.2) and from your `starter.py`?

## 🧪 Exercises

Run: `pytest weeks/h5 -q` (tests) · `python check.py weeks/h5` (gate). All CPU, under 2 seconds.

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `blocktile_traffic` | `exercises.py` | Loads per output, shared memory, threads and intensity of a block and thread tiling; Boehm's kernels 3–5 (notes §1–2) |
| 2 | `warp_sectors` | `exercises.py` | Coalescing as 32-byte sectors and 128-byte lines, with vector widths and inactive lanes (§3) |
| 3 | `swizzle` | `exercises.py` | The 32/64/128-byte swizzle of ThunderKittens App. C (= CuTe `Swizzle<B,4,3>`, the TMA modes) (§4) |
| 4 | `smem_wavefronts` | `exercises.py` | Bank conflicts for 4-, 8- and 16-byte accesses with phases; `ldmatrix` on a 16 × 64 tile goes from 8-way to none (TK Fig. 4) |
| 5 | `cute_offsets`, `coalesce` | `exercises.py` | CuTe layouts: nested shape:stride, colexicographic indexing, the coalesce rules (§5) |
| 6 | `mma_m16n8k16_coords`, `warp_mma_m16n8k16` | `exercises.py` | The PTX fragment tables, and a lane-by-lane warp MMA (§6; Luo et al.) |
| 7 | `round_to_bf16` | `exercises.py` | FP32 → BF16 round-to-nearest-even on the bits, with ties, overflow and NaN payloads (§6) |
| 8 | `pipeline_schedule`, `steady_state_period` | `exercises.py` | The S-stage TMA ring and its period max(C, (L + C)/S), fitted to TK Table 1 (§7) |
| 9 | `mx_quantize`, `mx_dequantize`, `mx_matmul` | `exercises.py` | OCP MX v1.0: E8M0 block scales, E4M3 elements, block dot products; per-tensor FP8 against MX on outliers (§9) |
| 10 | `stream_k_partition`, `fixup_tiles`, `wave_efficiency` | `exercises.py` | Wave quantization (133 tiles on 132 SMs) and the Stream-K partition with its fixups (§8) |
| D1 | 🐛 A tiled GEMM is exact at K = 256 but off by errors as large as C at K = 1000 | `debug_ktail.py` | find and fix the silent bug |
| D2 | 🐛 An L2-friendly GEMM leaves blocks of zeros in a corner of C, only for some M | `debug_raster.py` | find and fix the silent bug |

## 🛠 Build: an H100 BF16 GEMM at 70% of cuBLAS

Part A: climb Boehm's FP32 ladder (kernels 1–6) on a free Colab T4, checked against FP64 and timed against cuBLAS FP32 with TF32 off. Part B: write a TMA + `wgmma` + mbarrier, warp-specialized BF16 GEMM for the H100 (the MIT Lab 10 interface), and log the experiments: stages against TFLOP/s, the L2 flush, and one regression you hit. **Target:** your kernel ≥ 0.70 × cuBLAS at M = N = K = 4096 *and* 8192 in the same session, relative error ≤ 4e-3 against FP32 and against cuBLAS, with honest-timing checks, measured by `python weeks/h5/build/evaluate.py`. The threshold is calibrated from the worklog: its single-consumer kernel at 69.6% fails, its two-consumer kernel at 85% passes. **Compute:** a free T4 for Part A; one H100 SXM for about 3.5 h for the labs and Part B. **Cost:** 💲 3.5 h × $2.69/h on RunPod ≈ $9.42, or 🆓 within Modal's $30 monthly credit. Full handout with the calibration table, the near-misses that must fail, and the shutdown checklist: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (20 min):** the swizzle and its conflict count. Delete your `swizzle` and `smem_wavefronts`, rewrite them from the docstrings, then run `pytest weeks/h5 -k "swizzle or wavefronts"`.
- **Timed coding (25 min):** Stream-K. Same drill with `stream_k_partition` and `fixup_tiles`: `pytest weeks/h5 -k stream_k`.
- **ML system design (60 min, out loud, then 15 min checking yourself):** *"Design the GEMM backend of an LLM inference service on H100 today and B200 next year."* Cover prefill against decode shapes, kernel sources (cuBLASLt, CUTLASS, custom), selection and autotuning, FP8 and MX paths, numerics testing, and cost. Rubric, scored 0–2 each: **requirements** (latency targets, shapes, both SKUs), **data** (real shape distributions from traces), **model** (kernel families per regime, with intensity arguments), **training** (offline tuning and selection tables, retuning on driver changes), **evaluation** (cold-L2 medians, random inputs, numerics against FP32, model-level accuracy), **serving** (CUDA graphs, padding to buckets, fused epilogues), **cost** (throughput per dollar, the power cap), **risks** (silent precision changes, races, SKU differences). Model-answer outline: [notes.md](notes.md#system-design-outline).

## 🆕 State of the art (December 2026)

- **Joule is FLOP**: a power-aware cost model for tensor-core kernels. When the chip hits its power cap, hiding latency is no longer enough; the resulting GEMMs beat an exhaustively selected cuBLAS by 4.94% (B200), 6.64% (H100 NVL) and 2.12% (RTX PRO 6000), geometric mean over 60 shapes. This is the effect behind Luo et al.'s zero-versus-random gap and the worklog's power-bound large-N kernels. Source: https://arxiv.org/abs/2611.32440 (verified 2026-12-08)
- **When and Why to Use TMA**: a workload-grounded study of when TMA, multicast, distributed shared memory or plain `cp.async` win on the H100, extended to B200. TMA is a design choice to measure, not an automatic upgrade. Source: https://arxiv.org/abs/2610.34907 (verified 2026-12-08)
- **CUTLASS 4.8 and 4.9, the first Rubin kernels**: 4.8.0 (22 Sep 2026) adds initial Rubin support (Tensor Memory grows from 512 to 576 columns, 328 KB of shared memory, larger MMA K for FP8 and FP4). 4.9.0 (2 Dec 2026) adds Rubin dense-GEMM examples, MXFP8 with E8M0 scales per 32 elements of K (Exercise 9's format), and TMA loads that report validity. Source: https://github.com/NVIDIA/cutlass/releases/tag/v4.9.0 and https://github.com/NVIDIA/cutlass/releases/tag/v4.8.0 (verified 2026-12-08)
- **SentryWard**: formal verification of warp-specialized GPU kernels, which proves the absence of the producer/consumer synchronization bugs (data races, premature buffer reuse) of notes §11 before they corrupt a run. Source: https://arxiv.org/abs/2611.33817 (verified 2026-12-08)
- **Hardware-Aware Features for CUTLASS Kernel Selection**: a dataset of 4.9 million CUTLASS kernels and learned selectors that cut selection regret by up to 64.2% against NVIDIA's heuristics. Picking the kernel is now as much a research problem as writing it (see the system-design drill). Source: https://arxiv.org/abs/2609.35587 (verified 2026-12-08)

## 🔥 Stretch

- MIT Lab 9 Parts 2–4 (TMA reduce, a TMA memcpy at ≥ 2.1 TB/s, and a software warp scheduler at ≥ 2.4 TB/s using all 227 KB of shared memory). They teach TMA throughput, not GEMM, so they are off the ⭐ path, and they need more H100 time than the $10 budget allows.
- Take Part B past 90% of cuBLAS: persistent blocks with grouped order, clusters with TMA multicast, async TMA stores, Hilbert-curve order (worklog kernels 6–11).
- ThunderKittens' [`educational_h100`](https://github.com/HazyResearch/ThunderKittens/tree/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_h100) levels 01–08, after your own kernel works: compare each level with your design.
- GPU MODE [Lecture 36: *CUTLASS and Flash Attention 3*](https://www.youtube.com/watch?v=JwUcZwPOCpA) (Jay Shah, 109 min), [Lecture 37: *Introduction to SASS & GPU Microarchitecture*](https://www.youtube.com/watch?v=we3i5VuoPWk) (111 min) and [Lecture 103: *Fundamentals of CuTe Layout Algebra*](https://www.youtube.com/watch?v=MVh_guNbWMA) (154 min). Lecture 36 previews Week H6.
- Stream-K in full: Osama, Merrill, Cecka, Garland and Owens, [*Stream-K: Work-centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the GPU*](https://arxiv.org/abs/2301.03598) (2023). Implement the hybrid "data-parallel waves plus one Stream-K wave" schedule on top of Exercise 10.
- The OCP [Microscaling Formats (MX) v1.0 specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf), §5–6: extend Exercise 9 to MXFP4 (E2M1) and measure the error on the same outlier data.

## 🗓 Day by day

- **Mon (4.5 h):** GPU MODE Lecture 45 (1.25) · notes §0–2 (0.5) · Boehm's worklog (1.25) · Exercises 1 and 2 (0.75) · Build Step 0, the harness TODOs (0.5) · Build Part A: Colab setup and kernel 2 (0.25)
- **Tue (4.5 h):** Lecture 57, CuTe (1.5) · notes §3–5 (0.5) · CuTe docs (0.25) · Exercises 3, 4 and 5 (1.5) · Part A: kernel 3 (0.75)
- **Wed (4.5 h):** Lecture 23, Tensor Cores (1.75) · notes §6 (0.25) · Hopper skim card (0.5) · Exercises 6 and 7 (1) · Part A: kernels 4 and 5 (1)
- **Thu (4.5 h):** Lecture 75, fundamentals and ThunderKittens (2.75) · ThunderKittens with the guide (1.25) · Exercise 8 (0.5)
- **Fri (4.5 h):** *Learning CUTLASS the hard way* (1.25) · 🏢 Hopper talk, or the free NVIDIA blog sections (0.5) · notes §7–9 (0.5) · the H100 worklog (0.75) · Exercises 9 and 10 (1) · Part A: kernel 6 (0.5)
- **Sat (9 h):** 🎓 Lab 9 Parts 0, 1 and 5, and Lab 10 Part 0, written and compiled offline (3.5) · Build Part B: design, then stages 1–3 of the kernel, written and compiled offline (3.5) · Part A: final run and `evaluate.py` (0.5) · Exercise 9, finishing (0.25) · debug drills D1 and D2 (1) · notes §10–12 (0.25)
- **Sun (8.5 h):** on the rented H100: 🎓 run the lab files (0.5), then Part B correctness, stage 4 and the measurements (3), then shut the pod down · experiment log and write-up (1) · code reading (2) · interview drills (2)

Total: 40 h.

## ✅ Gate (all required before Week H6)

- [ ] `python check.py weeks/h5` shows ✅
- [ ] MIT Lab 9 Parts 0, 1 and 5 and Lab 10 Part 0 each print `Correct output!` on the H100 (see 🎓)
- [ ] `python weeks/h5/build/evaluate.py` prints `build target: PASS`, and your experiment log and write-up are in `log.md`
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Why does a 128 × 256 BF16 tile reach near peak when the HBM ridge is 295 FLOP/byte and the tile's intensity is only 85?
  2. What is a bank conflict, and how does the 128-byte swizzle remove the 8-way conflict of `ldmatrix` on 128-byte rows?
  3. Why is `wgmma` faster than `mma.sync` on the H100?
  4. How many pipeline stages do you need if a load takes twice as long as a k-tile's compute?
  5. Why do 133 tiles on 132 SMs run at half speed? Name two fixes.
  6. What error should a correct BF16 GEMM with FP32 accumulation have against an FP32 reference, and what does an error of 2e-2 tell you?

## 🆘 Stuck?

- **`no kernel image is available for execution on the device`:** you compiled for the wrong architecture. Part B must be built for `sm_90a` (`starter.py` sets `TORCH_CUDA_ARCH_LIST=9.0a`), and it only runs on an H100 or H200.
- **`wgmma` or `setmaxnreg` "not supported on target":** you compiled for `sm_90` without the `a`. These instructions exist only on `sm_90a`.
- **Part B hangs:** an mbarrier never completes. Check that `expect_tx` counts exactly the bytes your TMA loads deliver, and that consumers wait on the right phase parity. Test with one stage first.
- **Errors in a regular pattern of columns:** the swizzle of the TMA tensor map, the `wgmma` descriptor and your epilogue disagree, or a shared buffer isn't aligned to 1024 bytes.
- **Correct at 4096 but wrong at other sizes:** drills D1 and D2. Your harness only grades 4096 and 8192, but test 4096 + 128 too.
- **About 120 TFLOP/s after growing the tile:** register spills (the worklog's kernel 5a). Check `-Xptxas -v`, and split the accumulator across two consumer warpgroups.
- **cuBLAS looks slow, or your ratio looks too good:** check that both run on the same random inputs, after warm-up, with the L2 flush, in the same session. `evaluate.py` rejects a cuBLAS below half the dense peak.
- **Part A cuBLAS error is about 3e-4:** TF32 is on. `starter.py` turns it off, so check you didn't override `torch.backends.cuda.matmul.fp32_precision`.
- **`check.py` is below 100%:** run `pytest weeks/h5 -k <name> -q`. Each assertion message names the likely mistake.
