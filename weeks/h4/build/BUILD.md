# Week H4 build: four CUDA kernels, timed against PyTorch

> Handout for the 🛠 block of [Week H4](../README.md). Budget: about 9 hours. Cost: $0 (free Colab T4, or any NVIDIA GPU you already have).

## Goal and why it matters

You will write the four kernels that every GPU programmer writes first: a vector add, a naive matrix multiply, a tiled shared-memory matrix multiply, and a sum reduction. Then you will check them on awkward sizes and time them against PyTorch on the same GPU. Each kernel teaches one rule that the rest of the course leans on:

- **Vector add:** a memory-bound kernel is only as fast as its memory traffic. Coalesced and guarded is all it takes.
- **Naive matmul:** mapping `threadIdx.x` to the column is the difference between coalesced and strided loads.
- **Tiled matmul:** shared memory turns one global load into `TILE` multiply-adds, provided you place the two barriers correctly.
- **Reduction:** grid-stride loops, warp shuffles and a two-launch tree, which is the skeleton of softmax, LayerNorm and every loss kernel.

FlashAttention (Week H6) and the matmul you tune next week (H5) are these four patterns combined.

## Setup

1. Open a Colab notebook and pick **Runtime > Change runtime type > T4 GPU**. Any NVIDIA GPU with a working PyTorch CUDA install also works.
2. Put `starter.py` and `evaluate.py` from `weeks/h4/build/` in one folder on the GPU machine. On Colab, use the Files panel's upload button, or clone your own copy of this course if you keep it on GitHub. Both scripts find each other through their own folder, and `out/` is created next to them.
3. Install the build tool that `load_inline` needs and check the GPU:

   ```bash
   !pip install -q ninja
   !nvidia-smi                       # confirm the GPU and the driver
   ```

4. Fill in the four kernels in `starter.py` (the `KERNELS` string). The host code, launch configuration and Python bindings are already written. Read them first, because your index math must match the launch.
5. Smoke-test: `!python starter.py` compiles the kernels (about a minute the first time) and prints the error on small inputs.
6. Grade: `!python evaluate.py`. In the course repo the same commands are `python weeks/h4/build/starter.py` and `python weeks/h4/build/evaluate.py`.

## Deliverables

1. `weeks/h4/build/starter.py` with all four kernels implemented.
2. `out/results.json`, written by `evaluate.py` on your GPU. Keep it so you can re-grade later without a GPU: `python weeks/h4/build/evaluate.py --results weeks/h4/build/out/results.json`.
3. `weeks/h4/build/log.md`: the experiment log (below), with one table row per run.
4. A write-up of at most one page in the same file. For each kernel, give its bandwidth or GFLOP/s, the fraction of the matching PyTorch op it reaches, and one sentence on what limits it, using the roofline from Week H1.

## Target and how it is measured

`evaluate.py` compiles your `starter.py`, checks every kernel, times it with CUDA events (5 warm-up runs, then the median of 20), writes `out/results.json` and prints PASS or FAIL for each check:

| Check | Target |
|---|---|
| Correctness | all four kernels pass on every check size: vector add on n = 1, 1000, 2^20 + 7 (bit-exact); both matmuls on (1, 1, 1), (37, 50, 29), (128, 96, 64), (513, 257, 129) (max abs error ≤ 1e-3 against fp64); the reduction on 0/1 data with the first and last elements set to 1, for n = 1, 31, 1000, 2^20 + 3, 2^24 (exact) and on random normals at 2^24 (relative error ≤ 1e-5) |
| Vector add | time(`torch.add`) / time(yours) **≥ 0.80** at n = 2^24 |
| Reduction | time(`torch.sum`) / time(yours) **≥ 0.70** at n = 2^24 |
| Tiled matmul | time(your naive) / time(your tiled) **≥ 1.30** at 2048 × 2048 × 2048, fp32, TF32 off |
| Reported, not graded | GB/s of the two memory-bound kernels; GFLOP/s of all three matmuls; your tiled kernel as a share of `torch.matmul` |

The exit code is 0 on PASS and 1 on FAIL. The `build target: PASS` line is what the ✅ gate asks for.

## How the target was set

**The targets are derived from published measurements. They were not calibrated on a GPU**, because the machine this course was written on has none. Treat the first learner runs as the calibration, and if your PASS or FAIL looks wrong for your GPU, say so in your write-up. Here is where each number comes from:

- **Vector add ≥ 0.80× `torch.add`.** Both kernels move the same 12 bytes per element through the same DRAM, so a coalesced, guarded kernel should land near 1.0×. The threshold leaves 20% for noise and launch details. The near-miss it rejects is a strided or uncoalesced kernel. The CUDA Programming Guide (§2.3.4.1) shows that when each lane's 4-byte access lands in its own 32-byte sector, only 12.5% of the fetched bytes are used. By the same sector count (notes §2), even a stride-2 access wastes half of them.
- **Reduction ≥ 0.70× `torch.sum`.** In Harris's [reduction slides](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf), kernel 7 (many elements per thread, unrolled) reaches 73 GB/s of the G80's 86.4 GB/s peak on 32M elements, which is 84%. Kernel 4 (first add during the load, no unrolling) reaches 17.4 GB/s on 4M elements, which is 20%. `torch.sum` can't beat the peak, so a kernel-7-quality reduction clears 0.70× with room to spare, and a kernel-4-quality one fails.
- **Tiled ≥ 1.30× your naive matmul.** On an A6000 at 4092², Boehm's [CUDA matmul worklog](https://siboehm.com/articles/22/CUDA-MMM) measures 1,986.5 GFLOP/s for the coalesced naive kernel and 2,980.3 for shared-memory caching with 32 × 32 tiles: a ratio of 1.50. The threshold leaves room for a GPU whose caches serve the naive kernel better than the A6000's do. A "tiled" kernel that doesn't actually reuse shared memory, or one with a stray barrier inside the k loop, comes in near 1.0× and fails.
- **Context for the T4.** Jia et al. ([arXiv:1903.07486](https://arxiv.org/abs/1903.07486), Table 3.1) measure 220 GiB/s out of the T4's theoretical 320 GiB/s (68.8%). Expect your vector add and reduction to land near that value, not near 320.

**What was verified on the authoring machine:**

- The reference kernels were checked for correctness on small sizes with a CPU emulator that runs one host thread per CUDA thread, with real barriers and shuffles. The emulator is not shipped.
- The kernels passed a CUDA syntax check with clang's front end.
- The correctness checks were run on the CPU with stand-in kernels written in PyTorch. Correct ones pass. A reduction that drops the first or the last element fails, and so does a tiled matmul that skips the last partial tile of K.
- The grader was run on synthetic results files. A passing file returns `build target: PASS`. Each of these near-misses returns `FAIL`: a reduction at 0.65×, a vector add at 0.50× (the stride-2 case), a tiled matmul at 1.20× of naive, one incorrect kernel, a vector add timed at n = 2^20 instead of 2^24, a missing field, and a zero time. The synthetic numbers are not measurements, and none of them is quoted as one.

## Compute and runtime

- A free Colab T4 is enough.
- The first compile takes about a minute.
- A full `evaluate.py` run takes under a minute: the naive 2048³ matmul (17.2 GFLOP per call) dominates, at tens of milliseconds per call.
- Peak GPU memory use is about 300 MB of tensors, plus the CUDA context.

## Experiments (log them in `log.md` and answer in the write-up)

1. **Block size.** Change `THREADS` to 64, 128, 512 and 1024 for the vector add and the reduction. Does anything change beyond noise? Explain with occupancy (Week H1) and the 128-thread minimum (Jia et al. 2018, §2.2).
2. **Tile size.** Rebuild the tiled matmul with `TILE` 16 (`-DTILE=16` in `extra_cuda_cflags`, or edit the define). Report GFLOP/s for both sizes, and the arithmetic intensity of each: $T/4$ FLOP per byte of global traffic (notes §6).
3. **Break the coalescing on purpose.** Swap `row` and `col` in the naive matmul's index math, so that `threadIdx.x` walks down a column. Measure the slowdown, and predict it first from the sector counts in notes §2.
4. **Reduction ladder.** Implement Harris's kernel 2 (interleaved addressing with a strided index) as a fifth function, and time it next to yours. Where does the gap come from: bank conflicts, idle threads or launch count? Exercise 3's schedule gives the counts.
5. **Profile.** Wrap one call of each kernel in `torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])` (GPU MODE Lecture 1) and print `key_averages().table(sort_by="cuda_time_total")`. Do the kernel times match `evaluate.py`'s event timings? Your reduction should show up as two kernels per call. If you have Nsight Compute on your own GPU (it isn't preinstalled on Colab), also note the reduction's achieved DRAM throughput.

## Grading rubric (100 points)

| Part | Points |
|---|---|
| Correctness: all four kernels pass every check | 30 |
| Targets met: vector add, reduction, tiled speedup (10 each) | 30 |
| Experiment log: all 5 experiments, numbers in a table, each with a prediction written before the run | 20 |
| Write-up: each kernel placed on the roofline, with the binding limit named and justified with numbers | 20 |

## 🔥 Stretch goals

- **Vectorized loads.** Rewrite the vector add and the reduction's load loop with `float4` (needs n divisible by 4, or a scalar tail). Jia et al. (2019) report that 128-bit loads help on Turing. Measure whether they help on your GPU.
- **Thread coarsening.** Make each thread of the tiled matmul compute 4 outputs along a column, Boehm's kernel 4 ("1D blocktiling"). Report the share of `torch.matmul` before and after.
- **One-pass softmax kernel.** Exercise 10's `softmax_cuda`, timed against `torch.softmax` on (4096, 4096).
- **LeetGPU.** Submit your reduction and matmul to the matching [LeetGPU challenges](https://leetgpu.com/challenges) and record the time on their leaderboard GPU.
