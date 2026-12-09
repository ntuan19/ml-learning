# Week H5 build: an H100 BF16 GEMM at 70% of cuBLAS

> Handout for the 🛠 block of [Week H5](../README.md). Budget: 11 hours (plus the 4-hour 🎓 block, which runs on the same rented GPU). Cost: about $9.40 on a rented H100 SXM, or $0 with Modal's free monthly credit.

## Goal and why it matters

You will write the kernel that most of a large model's FLOPs run through, twice. First you climb Simon Boehm's FP32 ladder on a free T4 (Part A), so that every step of tiling is something you have measured. Then you write a BF16 tensor-core GEMM for the H100 with TMA loads, `wgmma`, an mbarrier pipeline and warp specialization, and get it to **at least 70% of cuBLAS** (Part B).

70% is a real bar. The H100 worklog that this week follows sits at 69.6% after four careful kernels: it uses tensor cores, TMA and a producer/consumer pipeline, but with only one consumer warpgroup and a 128 × 128 tile. You pass once you add the next idea, a second consumer warpgroup and a 128 × 256 tile, which the worklog measures at 85%. Getting there teaches the whole Hopper stack, and every later kernel you meet uses it: FlashAttention-3, ThunderKittens, CUTLASS 3 and Triton's Hopper backend.

## Setup

1. **Harness (CPU, any machine).** Copy `starter.py` and `evaluate.py` into a working folder you keep under version control, for example `~/h5-gemm/`. Fill in TODOs 1–4 in `starter.py` (Step 0), then run `python starter.py --selftest --out /tmp/h5-selftest` until it prints `selftest OK`.
2. **Templates.** Run `python starter.py --templates`. It writes `sgemm.cu` (Part A, with kernel 1 given) and `hgemm.cu` (Part B, a naive placeholder kernel with MIT Lab 10's interface) and never overwrites your files.
3. **Part A GPU.** Open a Colab notebook, choose **Runtime > Change runtime type > T4 GPU**, upload the folder, then `!pip install -q ninja` and `!nvidia-smi`. Any NVIDIA GPU works.
4. **Part B, offline first.** Write `hgemm.cu` and the 🎓 lab files, and compile them **before** you rent anything; compiling needs `nvcc`, not an H100. On the T4 runtime, `!python -c "import starter; starter.build('hgemm', hopper=True)"` compiles your Part B kernel for `sm_90a` without running it. For the lab files, use the flags MIT's Telerun uses on its H100s (CUDA 12.8): `!nvcc -O3 --use_fast_math -gencode "arch=compute_90a,code=[sm_90a,compute_90a]" --expt-relaxed-constexpr --std=c++20 -c 0-tma-single-load.cu`. Add `-Xptxas -v` to see register counts and spills.
5. **Part B GPU.** Rent one H100 SXM (below), clone your folder, `pip install ninja`, check `nvidia-smi`, and run the 🎓 lab files first (about 30 minutes). Then iterate on `hgemm.cu` with `python starter.py --part b`.

`starter.py` builds your `.cu` with `torch.utils.cpp_extension.load`. For Part B it sets `TORCH_CUDA_ARCH_LIST=9.0a`, links `-lcuda` (TMA descriptors come from the driver API) and undoes PyTorch's `-D__CUDA_NO_BFLOAT16_CONVERSIONS__`-style defines, so code that compiles with plain `nvcc` for MIT's harness compiles here too.

## Step 0: the benchmarking TODOs (0.5 h)

The four TODOs are where most published GPU numbers go wrong (notes §9):

| TODO | Function | What it must do |
|---|---|---|
| 1 | `make_flush_buffer` | A buffer of max(2 × L2, 256 MiB). Zeroing it before each call evicts A, B and C (H100 L2 is 50 MB; a 4096² BF16 problem is 96 MB, but at 2048² it would all sit in L2) |
| 2 | `time_ms` | Warm-up calls, then one CUDA event pair *around the call only*, the flush outside it, one `synchronize` at the end |
| 3 | `tflops` | 2·M·N·K FLOPs. Counting M·N·K halves every number, which `evaluate.py` detects |
| 4 | `rel_err` | ‖out − ref‖_F / ‖ref‖_F in float64 |

## Part A: the FP32 ladder on a free T4 (3 h)

Implement Boehm's kernels 2–6 as cases 2–6 of `sgemm()` in `sgemm.cu`: global-memory coalescing, shared-memory blocking (32 × 32), 1-D block tiling (BM = BN = 64, BK = 8, TM = 8), 2-D block tiling (128 × 128 × 8, TM = TN = 8) and vectorized `float4` loads with a transposed A slab. Your Exercise 1 predicts each kernel's traffic; write the prediction next to the measurement. Guard every edge: the harness only times 4096, but your kernels must be correct for any size (Exercise D1 is the bug you will otherwise ship).

`python starter.py --part a` checks each kernel against an FP64 reference and times kernels 1–6 and cuBLAS FP32 with TF32 off (median of 10 after 2 warm-ups, L2 flushed). Part A has **no speed target**: nobody publishes T4 numbers for these kernels, and the point is the ladder, not a score. For scale, Boehm's A6000 ladder at 4092² runs 1.3%, 8.5%, 12.8%, 36.5%, 68.7% and 78.4% of cuBLAS for kernels 1–6.

## Part B: the H100 BF16 kernel (6.5 h, about 3 h of it on the GPU)

**Interface** (identical to MIT 6.S894 Lab 10, so your lab work plugs straight in): `launch_h100_matmul(M, N, K, A, B, C)` with A (M, K) and B (N, K) both K-major BF16, and C = A·Bᵀ stored M-major (`C[m + n*M]`), accumulated in FP32. The harness passes contiguous tensors, returns `Ct.t()` and compares against cuBLAS (`torch.matmul(A, B.t())`) on the same GPU in the same session.

**Suggested path** (the worklog's kernels 2 → 5, each one correct before you make it faster):

1. One warpgroup, TMA loads of 64 × 64 tiles with the 128-byte swizzle, one `wgmma.m64n64k16` chain per k-step, `wgmma.wait_group 0` after each tile. Check correctness at 512 and 4096 first. (Worklog kernel 2: 317 TFLOP/s.)
2. Grow the tile to 128 × 128 × 64 with `m64n128k16` (kernel 3: 423).
3. Split the block into a producer warpgroup that issues TMA and consumer warpgroups that issue `wgmma`, with a ring of S shared-memory stages and two mbarriers per stage (full and empty). Exercise 8 tells you how many stages hide the load latency. (Kernel 4: 498, **69.6%: still a FAIL**.)
4. Two consumer warpgroups on a 128 × 256 tile, BK = 64, 3–4 stages (kernel 5: 610, 85%). Use `setmaxnreg` to move registers from the producer to the consumers: each consumer holds a 64 × 256 FP32 accumulator, 128 registers per thread before anything else.
5. 🔥 Beyond the target: persistent blocks with grouped rasterization (Exercise D2), clusters with TMA multicast, async TMA stores, Hilbert-curve order. The worklog reaches 764 at 4096 this way.

Compile with `-Xptxas -v` and keep the consumer kernel free of spills. Use `compute-sanitizer --tool racecheck` on a small size when results are wrong only sometimes.

**Honor code.** MIT's lab repos are public, and so are the worklog's kernels ([fast.cu](https://github.com/pranjalssh/fast.cu/tree/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul)) and ThunderKittens' [educational GEMM levels](https://github.com/HazyResearch/ThunderKittens/tree/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_h100). Read them to understand an idea, then close the tab and write your own. Copying them teaches nothing and makes the 70% meaningless. Don't publish your solution to MIT's labs: MIT students are graded on them.

## Target and how it is measured

```bash
python starter.py --part a      # on the T4: writes out/results_a.json
python starter.py --part b      # on the H100: writes out/results_b.json (about 2 minutes)
python evaluate.py              # grades both; re-grade later without a GPU from the saved JSON
```

`evaluate.py` prints PASS or FAIL for each check and `build target: PASS` only if all pass:

- **Part A:** kernels 1–6 present, each with relative error ≤ 5e-5 against FP64; cuBLAS FP32 with TF32 disabled *and* relative error ≤ 5e-5 (TF32 inputs give about 3e-4); CUDA-event timing, a median of at least 10 runs, L2 flushed.
- **Part B:** the device is an H100; at both 4096 and 8192, relative error ≤ 4e-3 against an FP32 reference on 256 sampled rows *and* against cuBLAS on all of C; reported TFLOP/s equal 2MNK / median time within 1%; cuBLAS between half of the dense BF16 peak and the peak (989.5 TFLOP/s for SXM, 835.5 for NVL, 756.5 for PCIe), so a broken baseline cannot inflate your ratio; **kernel ≥ 0.70 × cuBLAS at both sizes**.

**Where the numbers come from.** I couldn't run an H100 while writing this, so the target is calibrated from cited sources, and the tolerances from CPU emulation:

| Source | Setting | Numbers |
|---|---|---|
| [Shankhdhar, *Outperforming cuBLAS on H100*](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) (Nov 2024) | H100 SXM, 4096³ BF16, CUDA 12.6, mean of 8 runs after warm-up | cuBLAS 716; kernel 3 423 (59%); kernel 4 498 (69.6%, **fails**); kernel 5 610 (85%, **passes**); final 764 |
| [fast.cu README](https://github.com/pranjalssh/fast.cu/tree/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b) at `2dfe5e2` | the same kernels, N = 8192 | kernel 808, cuBLAS 795 |
| [MIT 6.S894 Lab 10](https://accelerated-computing.academy/fall25/labs/lab10) (Fall 2025) | 8192³, H100 SXM5 | "cuBLAS peak … around 798 TFLOPs"; full credit at 95% |
| ThunderKittens Table 1 (2410.20399) | 4096, H100 SXM | 1, 2, 3, 4 pipeline stages: 260, 484, 683, 760 TFLOP/s |
| CPU emulation (this week, `torch` on 128 × 128 outputs) | bf16 inputs, K = 4096 and 8192 | FP32 accumulate then round to bf16: 1.65e-3; bf16 accumulator: 1.9e-2 and 2.6e-2; wrong layout: 1.4. Two FP32 summation orders, each rounded: 4e-5 to 9e-5 apart; one missing 128 × 256 tile at 8192: 2.2e-2 |
| CPU emulation, FP32 at K = 4096 | sequential FP32 vs FP64 | FP32: 1.2e-6; TF32-rounded inputs: 2.9e-4; bf16 inputs: 2.3e-3 |

**Near-misses fail.** On dummy result files, `evaluate.py` gives PASS for a reference run (610/716 = 85% at 4096, 600/795 = 75% at 8192) and FAIL for each of: 69.5% at 4096; the worklog's kernel 4 (498/716); no 8192 run; a bf16 accumulator (error 2e-2); one missing tile (2.2e-2 against cuBLAS); cuBLAS at an impossible 1,200 TFLOP/s; TFLOP/s computed from M·N·K; a T4 for Part B; no L2 flush; a host timer; TF32 left on in Part A; a wrong kernel 4; a missing kernel 6; and the CPU self-test output.

## Compute and cost

| Part | Where | Time on the machine | Cost |
|---|---|---|---|
| Step 0, Part A | your laptop, then a free Colab T4 | about 1 h of T4 | $0 |
| 🎓 labs and Part B | **H100 SXM 80GB** on [RunPod](https://www.runpod.io/pricing), Community Cloud, $2.69/h, billed per second (checked 2026-12-08) | 3.5 h: labs 0.5 h, iterating 2.75 h, final runs 0.25 h | 3.5 × $2.69 = **$9.42** |
| free alternative | [Modal](https://modal.com/pricing): the Starter plan includes $30 of compute per month; H100 at $0.001192/s ≈ $4.29/h (checked 2026-12-08) | the same 3.5 h uses $15 of the credit | $0 |

The 3.5 hours only work if you arrive with code that compiles: do all writing and compiling offline, and treat the H100 as the place where you run and measure. If you need more GPU time, it is 🔥 and outside the budget: Modal's credit covers about 7 hours a month.

**Shutdown checklist (RunPod):**
- [ ] Copy `out/`, your `.cu` files and the log off the pod (`git push` or `scp`).
- [ ] **Terminate** the pod, don't just stop it: stopping keeps its disk, and disk storage is billed separately on the pricing page.
- [ ] Delete any network volume you created.
- [ ] Open the billing page and confirm the hourly spend is $0.00.

**Modal:** containers stop when your function returns; delete any `modal.Volume` you created, and check the usage page.

## Deliverables

1. `sgemm.cu` with kernels 1–6 and `hgemm.cu` with your H100 kernel, plus `starter.py` with TODOs 1–4 filled in.
2. `out/results_a.json` and `out/results_b.json`, and `python evaluate.py` printing `build target: PASS`.
3. `log.md`, the experiment log: one row per run (date, GPU, commit, change, TFLOP/s at 4096 and 8192, % of cuBLAS, error, registers per thread from `-Xptxas -v`). Required experiments:
   - Part A: predicted traffic (Exercise 1) against measured GFLOP/s for each kernel.
   - Part B: TFLOP/s against the number of pipeline stages (1 to 4) at 4096; compare with ThunderKittens Table 1 and with your Exercise 8 model.
   - Part B: with and without the L2 flush, and the first call against the median, for both your kernel and cuBLAS.
   - Part B: at least one regression you hit (the worklog has two: the 128 × 256 tile without a second consumer, and the first persistent kernel), with the cause you found.
4. A write-up of at most one page in `log.md`: where your kernel's remaining gap to cuBLAS goes, with numbers (stalls, tile shape, wave quantization at 4096: 512 tiles of 128 × 256 on 132 SMs is 3.88 waves).

## Grading rubric

| | Weight | Full marks |
|---|---|---|
| Correctness | 30% | Part A and Part B correctness checks pass at every size; your kernels are guarded for sizes that are not multiples of the tile |
| Target met | 30% | `evaluate.py` prints `build target: PASS` |
| Experiment log | 25% | All four required experiments, with numbers, and predictions written before the measurements |
| Write-up | 15% | The gap to cuBLAS is explained with measurements, not guesses |

## 🔥 Stretch

- Keep going to 90% of cuBLAS: persistent blocks with grouped rasterization, clusters of 2 with TMA multicast of the shared operand, async TMA stores of C.
- Port your kernel to ThunderKittens primitives (`kernels/gemm/bf16_h100/bf16_h100_gemm.cu`, this week's code reading) and compare line count and speed.
- Shapes from real models: M = 128 or 512 decode-style GEMMs against N = K = 8192. Where does your 128 × 256 kernel lose, and does a split-K or Stream-K variant (Exercise 10) win it back?
- FP8: an E4M3 `wgmma` kernel with per-block scales applied in FP32 outside the tensor core, the way DeepSeek-V3 promotes partial sums every 128 elements of K.
