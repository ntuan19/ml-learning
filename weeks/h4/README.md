# Week H4 · CUDA basics

> **Hardware track** · ~40 h · [← Week H3](../h3/README.md) · [Week H5 →](../h5/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/h4`

> 💡 **Big idea:** A CUDA kernel is one small function that thousands of threads run at once, each working out from its own coordinates which data it owns, like a stadium card stunt where every spectator reads the same instruction sheet and holds up the card for their own seat. Speed comes from three habits: neighbouring threads touch neighbouring bytes (coalescing), a block shares what it loaded (shared memory, without bank conflicts), and the 32 threads of a warp agree on what to do (no divergence). This week you learn each habit as index arithmetic you can check on a laptop, then write the four classic kernels on a real GPU.

🎯 **By Sunday you can:**
1. Write the index math, grid size and guards for any 1-D or 2-D launch, and predict how many 32-byte sectors each warp fetches (`thread_map`, `transpose_tiled_sim`): for example 512 sectors against 4,096 for a coalesced and a naive 64 × 64 transpose.
2. Predict the bank-conflict degree of any shared-memory access, $\gcd(s, 32)$ for stride $s$, and remove a conflict by padding (`bank_conflicts` and `transpose_tiled_sim`, Exercises 2 and 7).
3. Count active warps, divergence and bank conflicts for the reduction ladder (reduce0 to reduce4), and reproduce reduce4's float32 result bit for bit (`reduction_schedule`, `block_reduce_sum`).
4. Derive the online-softmax merge rule and implement a one-block-per-row softmax, on the CPU and in CUDA (`softmax_rows_sim`, `softmax_cuda`).
5. Implement vector add, naive and tiled matmul and a two-pass reduction in CUDA, and hit the build targets: ≥ 0.80× `torch.add`, ≥ 0.70× `torch.sum`, tiled ≥ 1.30× naive at 2048³.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build | 15 (GPU Puzzles 4, LeetGPU 2, build 9) |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

The GPU MODE reading group's lectures, all on YouTube (index and slides: [gpu-mode/lectures at `09a09b6`](https://github.com/gpu-mode/lectures/tree/09a09b68a691f979e1add2d5b0c6955b245bef42)).

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [GPU MODE Lecture 1: How to profile CUDA kernels in PyTorch](https://www.youtube.com/watch?v=LuhJEEJQgUM) 🆓 | `load_inline`, `torch.profiler` and Nsight: the tools your build uses (56 min) | 1 |
| ⭐ | [GPU MODE Lecture 2: Ch 1-3 PMPP book](https://www.youtube.com/watch?v=NQ-0D5Ti2dc) 🆓 | The programming model, grids and blocks, multidimensional data (52 min) | 1 |
| ⭐ | [GPU MODE Lecture 3: Getting Started With CUDA for Python Programmers](https://www.youtube.com/watch?v=4sgKnKbR-WE) 🆓 | First kernels from a notebook, 2-D grids, a naive matmul (78 min) | 1.5 |
| | [GPU MODE Lecture 4: Compute and Memory Basics](https://www.youtube.com/watch?v=lTmYrKwjSOU) 🆓 | PMPP ch. 4-5: warps, scheduling, the memory hierarchy, tiling (57 min) | 1 |
| | [GPU MODE Lecture 5: Going Further with CUDA for Python Programmers](https://www.youtube.com/watch?v=wVsR-YhaHlM) 🆓 | Shared-memory tiled matmul, step by step (78 min) | 1.5 |
| ⭐ | [GPU MODE Lecture 8: CUDA Performance Checklist](https://www.youtube.com/watch?v=SGhfUhlowB4) 🆓 | Coalescing, occupancy, divergence, tiling, thread coarsening, as a checklist (68 min) | 1.25 |
| ⭐ | [GPU MODE Lecture 9: Reductions](https://www.youtube.com/watch?v=09wntC6BT5o) 🆓 | The reduction ladder of Exercises 3-5 and the code reading (47 min) | 0.75 |
| | 🏢 time-box: [TFC NVIDIA Nsight Systems GPU Profiling, All Hands Meeting, 2023-05-09 (Broadcast)](https://broadcast.amazon.com/videos/773285) 🏢. **Free alternative of the same length:** [GPU MODE Lecture 16: On Hands Profiling](https://www.youtube.com/watch?v=SKV6kDk1s94) 🆓 (56 min) | NVIDIA's walk through Nsight Systems and Nsight Compute, a roofline view and a shared-memory occupancy demo. Watch the presentation, which ends at 49:55 when the team announcements start (the video's agenda) | 1 |

## 🎓 University assignment

There is no university CUDA problem set for this week: the course spec pairs it with public, self-checking practice instead. **GPU Puzzles (Sasha Rush, MIT licence), all 14 puzzles** is the graded piece, pinned to commit `b3c4b23`. [Repo](https://github.com/srush/GPU-Puzzles/tree/b3c4b237d7f0dc6d82055b753c8ea6e0cbb845eb) · [Open in Colab at that commit](https://colab.research.google.com/github/srush/GPU-Puzzles/blob/b3c4b237d7f0dc6d82055b753c8ea6e0cbb845eb/GPU_puzzlers.ipynb). Each puzzle is a Numba CUDA kernel you write in Python, with a diagram of which thread touched which memory.

```bash
# Colab (Runtime > Change runtime type > T4 GPU): open the link above, then File > Save a copy in Drive.
# Or on your own NVIDIA machine:
git clone https://github.com/srush/GPU-Puzzles ~/ml-assignments/gpu-puzzles
cd ~/ml-assignments/gpu-puzzles && git checkout b3c4b237d7f0dc6d82055b753c8ea6e0cbb845eb
jupyter notebook GPU_puzzlers.ipynb   # its first cell installs chalk and fetches lib.py
problem.check()                       # gate: every puzzle prints "Passed Tests!"
```

- **Puzzles 1-7 (2 h): Map, Zip, Guards, Map 2D, Broadcast, Blocks, Blocks 2D.** This is Exercise 1's index math, done by hand.
- **Puzzles 8-14 (2 h): Shared, Pooling, Dot Product, 1D Convolution, Prefix Sum, Axis Sum, Matrix Multiply!** Shared memory, barriers, reductions and the tiled matmul. Puzzle 14 is your build's tiled kernel in miniature.
- **The notebook breaks on Colab in two known ways, both open issues on the repo.** For [#34](https://github.com/srush/GPU-Puzzles/issues/34) (the chalk install fails), first pip-install `planar` from git at commit [`1e06d58`](https://github.com/chalk-diagrams/planar/tree/1e06d5894af31984323532092848d87a98278235), using the exact command in the issue's fix comment, then run the notebook's chalk install. For [#48](https://github.com/srush/GPU-Puzzles/issues/48) (`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`), a commenter's fix is `!uv pip install -q --system numba-cuda==0.4.0` in the first cell, plus `from numba import config; config.CUDA_ENABLE_PYNVJITLINK = 1` in the imports cell. Both fixes are from the issue threads and weren't re-tested in December 2026 (see 🆘).
- **LeetGPU (2 h, free account): 5 browser-graded challenges.** Solve [Vector Addition, Matrix Multiplication, Matrix Transpose, Reduction and Softmax](https://leetgpu.com/challenges) in CUDA. Their specs and checkers are public in [AlphaGPU/leetgpu-challenges at `3b2ec31`](https://github.com/AlphaGPU/leetgpu-challenges/tree/3b2ec31a1e088d6b8ed81962fbfd85bb92151b63/challenges) (`easy/1_vector_add` to `medium/5_softmax`). Treat them as a second check of Exercise 10 and the build.
- **Honor code:** GPU Puzzles and LeetGPU ask you to work the problems yourself. Don't post solutions in public repos.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, with the code blocks run | 1.5 |
| ⭐ | *Programming Massively Parallel Processors*, 4th ed. (Hwu, Kirk, El Hajj, 2022) 💲 | Ch. 2 Heterogeneous data parallel computing, ch. 3 Multidimensional grids and data, ch. 4 Compute architecture and scheduling, ch. 5 Memory architecture and data locality; skim ch. 1 and ch. 6 Performance considerations. **Free alternative of the same length:** the [CUDA Programming Guide v13.5](https://docs.nvidia.com/cuda/cuda-programming-guide/) 🆓: [§1.2 Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html), [§2.1 Intro to CUDA C++](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html), [§2.3 Writing SIMT Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) (2.3.2.1 block synchronization, 2.3.4.1 coalescing, 2.3.4.2 shared memory and bank conflicts, 2.3.7 occupancy), [§3.2.2 Hardware Implementation](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html) (3.2.2.1.1 Independent Thread Scheduling, 3.2.2.2 Hardware Multithreading), and [§5.4.6.5 Warp Shuffle Functions](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html) | 2.5 |
| ⭐ | [Harris, *Optimizing Parallel Reduction in CUDA*](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf) 🆓 | All 38 slides: seven kernels from 2.08 to 62.67 GB/s on a G80 | 0.5 |
| ⭐ | 📄 Jia et al. 2018, Volta microbenchmarks: [papers/volta-microbench.md](../../papers/volta-microbench.md) | §1, §2.1-2.2, Table 3.1, §3.5-3.7, Table 4.1 | 1.5 |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking (2018) | deep | [papers/volta-microbench.md](../../papers/volta-microbench.md) | `exercises.py` #8 |

No skim papers this week (docs/papers-allocation.md).

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [TFC NVIDIA Nsight Systems GPU Profiling, All Hands Meeting, 2023-05-09 (Broadcast 773285)](https://broadcast.amazon.com/videos/773285) 🏢 | NVIDIA's developer-relations team walks through Nsight Systems and Nsight Compute: timelines, NVTX ranges, the roofline view, and a live demo in which one kernel's huge shared-memory request limits how many of its blocks can run at once. Watch it before the build so you know what a healthy kernel trace looks like. The talk runs to 49:55, per the agenda in the video's description; the rest is team announcements. | 1 (counted in 📺) |

No MLU course on CUDA or GPU programming exists (catalog searched 2026-12-08).

## 🔍 Code reading

**[NVIDIA/cuda-samples `cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu`](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu)** (at `0ec046d`, the commit after the v13.5 samples release): the seven reduction kernels from Harris's slides, updated for cooperative groups and independent thread scheduling. It is the reference for Exercises 3-5 and the build's reduction. Answer before checking [notes.md](notes.md#code-reading-answers):

1. reduce0 ([lines 104-131](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu#L104-L131)) and reduce1 (lines 136-164) do the same additions. Why is reduce1 faster, and what new problem does it create?
2. What does reduce3 (lines 201-232) change in the load, and why does that help?
3. Why does reduce4's shared-memory loop (lines 248-291) stop at `s > 32`, and why does its final warp need no barrier?
4. What do reduce6's grid-stride loop and its `nIsPow2` template parameter (lines 369-445) buy?
5. What are reduce7's `mask` and `__ballot_sync` for (lines 447-512), and what does `warpReduceSum` become for `int` on sm_80 (lines 86-91)?

## 🧪 Exercises

Run: `pytest weeks/h4 -q` (tests) · `python check.py weeks/h4` (gate). Exercises 1-9 and both drills run on any laptop. Exercise 10's 2 tests run only on a CUDA GPU and show as skipped elsewhere, so run them on Colab.

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `cdiv`, `thread_map` | `exercises.py` | Launch geometry, guards, warp composition |
| 2 | `bank_conflicts` | `exercises.py` | 32 banks, broadcast, padding |
| 3 | `warp_divergence`, `reduction_schedule` | `exercises.py` | Divergence and the reduce0/1/2 ladder |
| 4 | `shfl_down`, `shfl_xor`, `warp_reduce_sum`, `warp_allreduce` | `exercises.py` | Warp shuffles, tree vs butterfly |
| 5 | `block_reduce_sum` | `exercises.py` | reduce4 bit for bit, multi-launch |
| 6 | `tiled_matmul_sim` | `exercises.py` | PMPP ch. 5 tiled matmul, guards, order of additions |
| 7 | `transpose_tiled_sim` | `exercises.py` | Sectors and bank conflicts of a transpose |
| 8 | `register_bank_conflicts` | `exercises.py` | Jia et al. 2018, §1 and §3.5 (paper exercise) |
| 9 | `softmax_merge`, `softmax_rows_sim` | `exercises.py` | Online softmax, one block per row |
| 10 | `transpose_cuda`, `softmax_cuda` (GPU) | `exercises.py` | Exercises 7 and 9 in real CUDA via `load_inline` |
| D1 | 🐛 Square inputs are right; on (100, 300) a band of the output stays 0.0 | `debug_launch_2d.py` | find and fix the silent bug |
| D2 | 🐛 The tree is right, yet the block sum is too small in lane order and too large in reverse order | `debug_warp_sync_reduce.py` | find and fix the silent bug |

## 🛠 Build: four CUDA kernels against PyTorch

Write a vector add, a naive matmul, a tiled shared-memory matmul and a two-pass reduction in `build/starter.py`. Then let `evaluate.py` check them on awkward sizes and time them against PyTorch on the same GPU. **Target:** all four correct; vector add ≥ 0.80× `torch.add` and reduction ≥ 0.70× `torch.sum` at n = 2^24; tiled ≥ 1.30× your naive matmul at 2048³ fp32. Measure with `python weeks/h4/build/evaluate.py`, or re-grade a saved run anywhere with `--results`. The targets are derived from Harris's and Boehm's published measurements and were not calibrated on a GPU; BUILD.md explains how. **Compute:** free Colab T4, $0. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (25 min):** the reduce4 simulation. Delete your `block_reduce_sum`, rewrite it from a blank function, then run `pytest weeks/h4 -k block_reduce_sum`. Explain out loud why the launch count for $10^6$ inputs is 3 and why the result is bit-exact only if you follow the kernel's order.
- **System design (45 min):** serve semantic search over 20M 768-d embeddings at 2,000 QPS with a p99 of 50 ms on T4-class GPUs. Decide what runs in libraries and which custom kernels you would write (a fused dequantize + dot-product scan, a block-level top-k), and how you would prove them correct. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline).

## 🆕 State of the art (December 2026)

- **CUDA 13.5 and tile kernels**: CUDA Toolkit 13.5 Update 1 is the current release. The Programming Guide now teaches CUDA Tile next to SIMT (§2.4): you write a kernel over whole tiles and the compiler maps it onto threads, TMA and tensor cores. CUDA Tile C++ ships from Toolkit 13.3, and `cuda.tile` does the same in Python. SIMT is still the layer underneath. Source: https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-tile-kernels.html and https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html (verified 2026-12-08)
- **Warp divergence, Pascal to Blackwell**: cycle-accurate microbenchmarks show that divergent paths still serialize linearly, $T(k) \approx sk$, with efficiency $32/k$, and that predication removes the cost. That holds even though the compiler's reconvergence instructions changed: Pascal's SSY/SYNC stack gave way to barrier registers, and Blackwell added more. The cost model of notes §4 still holds. Source: https://arxiv.org/abs/2607.23402 (verified 2026-12-08)
- **The load/store unit, dissected**: a cycle-accurate latency formula for shared-memory and L1 accesses, whose address-dependent terms are bank conflicts and tag lookups. The same effects open covert channels under MPS and let one warp slow a co-located cuBLAS matmul by up to 750× on an A100. Bank conflicts are a security issue too. Source: https://arxiv.org/abs/2611.23022 (verified 2026-12-08)
- **LLM-written kernels: correct first, fast second**: a local 7B model on 30 KernelBench tasks. Correct kernels average only 0.97-0.99× of PyTorch eager, the only wins are fused memory-bound epilogues, and best-of-n sampling under a real execution oracle lifts the agent from 3% to 33% correct. Source: https://arxiv.org/abs/2611.12079 (verified 2026-12-08)
- **KernelMosaic**: an open dataset of CUDA tasks with verified solutions and agent trajectories. Fine-tuning a small open model on it raises KernelBench correctness from 4%, 0% and 0% to 88%, 82% and 16% on levels 1-3. Source: https://arxiv.org/abs/2611.14604 (verified 2026-12-08)

## 🔥 Stretch

- **Stanford CS149 Assignment 3 (Fall 2025, public), Parts 1-2:** SAXPY and an exclusive scan with "find repeats" in CUDA, plus Part 3's circle renderer if you have a free weekend. [Repo at `43bf472`](https://github.com/stanford-cs149/asst3/tree/43bf47221f471ecd9e947ad26c6c658ecd2a2130). `git clone https://github.com/stanford-cs149/asst3 ~/ml-assignments/cs149-asst3 && cd ~/ml-assignments/cs149-asst3 && git checkout 43bf472`, then `cd saxpy && make && ./cudaSaxpy`, and `cd ../scan && make && ./checker.py scan && ./checker.py find_repeats`. The handout targets an AWS T4 VM. Parts 1-2 need only `nvcc` and `/usr/local/cuda/lib64`, so a Colab T4 should also work for them (not tested here); Part 3's renderer also links OpenGL and GLUT. Don't publish solutions.
- [GPU MODE Lecture 37: Introduction to SASS & GPU Microarchitecture](https://www.youtube.com/watch?v=we3i5VuoPWk) 🆓 (1 h 51 min): the level below this week's paper. Read your own build's SASS with `cuobjdump -sass`.
- Implement `register_bank_conflicts` for a 3-instruction reuse window and check whether NVCC's Table 1.1 code changes. The paper doesn't say how long a reuse entry lives, so state your assumption.
- The BUILD.md 🔥 list: `float4` loads, thread coarsening, a timed `softmax_cuda`, LeetGPU leaderboard times.

## 🗓 Day by day

- **Mon (4.5 h):** Lectures 1-2 (2 h). PMPP ch. 1-3, or guide §1.2 and §2.1 (1.25 h). Notes §1-2 (0.5 h). Exercise 1 (0.75 h).
- **Tue (4.5 h):** Lecture 3 (1.5 h). GPU Puzzles 1-7 (2 h). Notes §3 (0.25 h). Exercise 2 (0.75 h).
- **Wed (4.5 h):** Lectures 4-5 (2.5 h). GPU Puzzles 8-14 (2 h).
- **Thu (4.5 h):** Lectures 8-9 (2 h). Harris slides (0.5 h). Notes §4-5 (0.5 h). Exercises 3-5 and debug drill D2 (1.5 h).
- **Fri (4.5 h):** The 🏢 profiling talk or GPU MODE Lecture 16 (1 h). PMPP ch. 4-6, or guide §2.3 and §3.2.2 (1.25 h). LeetGPU's 5 challenges (2 h). Notes §6 (0.25 h).
- **Sat (9 h):** The Volta paper with its guide (1.5 h). Exercise 8 (0.75 h). Exercises 6-7 and debug drill D1 (1.25 h). Build: the four kernels, a smoke test, the first `evaluate.py` run (5 h). Code reading, first pass (0.5 h).
- **Sun (8.5 h):** Build: experiments 1-5, the log and the write-up (4 h). Exercises 9-10 on Colab (1 h). Code reading, questions 1-5 (1.5 h). Interview: the timed drill and the system-design prompt (2 h).

## ✅ Gate (all required before Week H5)

- [ ] `python check.py weeks/h4` shows ✅. On a laptop it shows 🟡 because Exercise 10's 2 GPU tests are skipped, so also run `pytest weeks/h4 -k cuda` on Colab and see them pass.
- [ ] GPU Puzzles: all 14 puzzles print "Passed Tests!"
- [ ] Build target met (`build target: PASS` from `evaluate.py`) and logged in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Write the index math, grid size and guard for a 2-D launch over a (rows, cols) matrix, and explain why `threadIdx.x` should map to the column.
  2. Why does reading a column of `__shared__ float tile[32][32]` serialize 32 ways, and why does `[32][33]` fix it? What changes with a 16-wide tile?
  3. Compare reduce0, reduce1 and reduce2 on a 256-thread block: active warp-steps, divergence, bank conflicts.
  4. What does `__shfl_down_sync(0xffffffff, v, 16)` return in lane 20, and how many shuffle steps does a 32-lane sum take?
  5. Why does the tiled matmul need two `__syncthreads()` per phase, and what is its arithmetic intensity against the naive kernel?
  6. Derive the online-softmax merge rule and show that $(-\infty, 0)$ is its identity.

## 🆘 Stuck?

- **`load_inline` fails with "Ninja is required to load C++ extensions":** `pip install ninja`, then restart the Python process.
- **The first compile seems to hang:** it takes about a minute. Pass `verbose=True` to `load()` to watch nvcc. Later runs reuse `~/.cache/torch_extensions`, so delete that folder if a stale build won't pick up your edits.
- **`an illegal memory access was encountered`, reported on a later line:** kernel launches are asynchronous. Rerun with `CUDA_LAUNCH_BLOCKING=1` to see the real launch, then check every guard (`row < M && col < N`, `i < n`).
- **The tiled matmul is right on small sizes but wrong at 2048:** look for a missing second `__syncthreads()`, or 32-bit index overflow (cast to `size_t` before multiplying).
- **GPU results differ from NumPy in the last bits:** nvcc fuses `acc += a * b` into an FMA, and your summation order differs. Compare with a tolerance (notes §6).
- **GPU Puzzles fails to install `chalk`, or fails with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` on Colab:** use the two issue-thread fixes in 🎓 above. If neither works, Numba's CPU simulator (`NUMBA_ENABLE_CUDASIM=1` set before importing numba) runs the puzzles slowly without a GPU. This fallback wasn't tested in December 2026.
- **No GPU at all this week:** Exercises 1-9, both drills and the code reading need none. Do the build and Exercise 10 on Colab, whose free tier usually offers a T4 (availability varies with demand).
- **A debug drill looks right when you read it:** run it (`python weeks/h4/debug_launch_2d.py`) and compare its output with the NumPy reference it prints. Then change one input dimension at a time.
