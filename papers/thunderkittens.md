# ThunderKittens: Simple, Fast, and Adorable AI Kernels

**Benjamin F. Spector, Simran Arora, Aaryan Singhal, Daniel Y. Fu and Christopher Ré, arXiv preprint 2024** · [arXiv:2410.20399](https://arxiv.org/abs/2410.20399) (v1, 27 Oct 2024; code at [HazyResearch/ThunderKittens](https://github.com/HazyResearch/ThunderKittens/tree/67845f5fa48d05343dbbc1ba1403f11061f08d2d)) · Week [h5](../weeks/h5/README.md) · Exercise: `weeks/h5/exercises.py` #3 (the App. C swizzle), with #4 and #8

> **Why it matters:** It shows that a handful of abstractions (16 × 16 register and shared tiles, one asynchronous load–compute–store–finish template, and a deliberate block order) reach cuBLAS-level GEMMs and FlashAttention-3-level attention on the H100 in a few hundred lines. It also states the hardware facts behind them (banks, swizzles, occupancy, waves, L2 order) more clearly than any NVIDIA manual.

## Reading map (~1.25 h)

Section numbers and titles are copied from the paper (arXiv v1). The paper numbers its figures and tables but **not its equations**, so this guide tags equations by section, for example `\tag{§2.2}`.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Skim | The claim: three levels of parallelism (warp, block, grid), each with one abstraction |
| §2.1 GPU hierarchy | Read | The H100 numbers used all week: 132 SMs, 227 KB of shared memory at 33 TB/s, 50 MB of L2 at 12 TB/s, HBM at 3 TB/s; tensor cores give 16× the FLOPs of the rest |
| §2.2 Cost model | Read | The max-versus-sum model below. It is the roofline with setup and sync costs added |
| §2.3 GPU programming frameworks | Skim | Where TK sits between CUTLASS and Triton |
| §3.1 Warp parallelism with familiar data structures and operations | Read, both parts ("Programming abstractions", "Choosing a memory layout") | 16 × 16 tiles as the base unit, and the bank-conflict argument. Study **Fig. 4** |
| §3.2 Block parallelism with a generalized asynchronous template | Read, both parts | The LCSF template (load, compute, store, finish), and occupancy versus efficiency. Study **Table 1** |
| §3.3 Grid parallelism with block launch scheduling | Read, both parts ("Block launch costs", "L2 reuse and block launch order") | Persistent grids (**Table 2**) and block order (**Table 3**) |
| §4.1 TK enables simple and performant AI kernels | Skim | The kernels and their line counts |
| §4.2 Comparing kernel implementations | Skim | The GEMM figure against cuBLAS, and the attention one against FlashAttention-3 |
| §5 Conclusion, §6 Acknowledgements | Skip | |
| App. A Related work | Skip | |
| App. B.1 Matrix multiply | Read | The GEMM this week's code reading comes from, and the grid-order ablation |
| App. B.2–B.4 Long convolution, Attention, Rotary positional encodings | Skip (attention is Week H6) | |
| App. C Shared memory layouts (C.1–C.7) | Read | Naive, padded, swizzled, and TK's choice. This is Exercise 3 |

## The key idea in plain English

Most of a fast kernel's code moves data and synchronizes, not computes, and the same few patterns recur in every kernel. So give the programmer a small set of tiles whose layouts are always correct for the tensor cores, and one pipeline template whose producer and consumer roles are fixed. The programmer then writes only what differs: which tiles to load, what to compute and what to store. It is like a professional kitchen's *mise en place*: every station is laid out the same way, so a cook can make a new dish without redesigning the kitchen, and still at full speed. The paper's second contribution is honest accounting: it measures each hardware effect (bank conflicts, stages, launch costs, block order) on its own, which is what this week's exercises do too.

## Key equations

The cost model of a kernel, as a set of overlapping resources:

$$C_{\text{Overall}} = \max\big(C_{\text{HBM}}, C_{\text{L2}}, C_{\text{L1}}, C_{\text{Shared}}, C_{\text{Tensor}}, C_{\text{ALU}}, C_{\text{FMA}}, C_{\text{XU}}\big) + C_{\text{Setup}} + C_{\text{Sync}} \tag{§2.2}$$

where each $C_x$ is the time resource x would need if it were the only one (bytes over bandwidth, or FLOPs over throughput). $C_{\text{XU}}$ is the special-function unit (exponentials), and $C_{\text{Setup}}$ and $C_{\text{Sync}}$ are fixed costs such as launch, prologue and barriers. Perfect overlap gives the max; no overlap gives the sum; real kernels lie in between. Every technique in the paper moves a kernel toward the max. Example: a 4096³ BF16 GEMM needs about 0.14 ms of tensor time at 989.5 TFLOP/s and about 0.03 ms of HBM time at 3.35 TB/s for its 96 MB. If they overlapped perfectly, the tensor time would decide.

The swizzle of App. C, for a swizzle width S of 32, 64 or 128 bytes:

$$\text{addr}' = \text{addr} \oplus \Big(\big((\text{addr} \bmod 8S) \gg 7\big) \ll 4\Big) \tag{App. C}$$

where addr is a byte offset in the tile. Bits 7 and up (the 128-byte row, modulo the period 8S) are XORed into bits 4 and up (the 16-byte chunk). It leaves bits 0–3 alone, so 16-byte vectors stay whole. TK uses the 128-byte swizzle for tiles at least 64 BF16 elements wide, 64-byte for 32 and 32-byte for 16. With S = 128, an `ldmatrix` phase that reads one chunk from each of 8 rows hits 8 different bank groups: no conflict, against 8-way for the naive layout (Fig. 4).

The wave argument of §3.3: with one block per SM, a grid of B blocks on P SMs runs in ⌈B/P⌉ waves at utilization $B / (\lceil B/P \rceil P)$. 133 blocks on 132 SMs run at 50.4%.

## What to notice in the results

- **Fig. 4.** On a 16 × 64 BF16 tile, the naive row-major layout causes an 8-way bank conflict when you load the tensor-core fragment layout. Padding removes it, but TMA and `wgmma` don't support padded layouts. The swizzle removes it without padding.
- **Table 1** (stages against TFLOP/s at 4096): 1, 2, 3 and 4 stages give 260, 484, 683 and 760. The speedups (1.86×, 2.63×, 2.92×) fit the pipeline model max(C, (L + C)/S) with a load latency L about twice the compute time C (notes §7, Exercise 8).
- **Table 2** (persistent grid at M = N = 4096): the gain is largest for small K, where fixed costs dominate (93 → 108 TFLOP/s at K = 64; 565 → 600 at K = 1024). At K = 1024, cuBLAS (633) is still faster than TK (600).
- **Table 3** (block order): at 16384, grouped order {8, N, M/8} moves 982 GB/s of HBM traffic for 805 TFLOP/s, while row-major {N, M} moves 3,070 GB/s for 392. Same kernel, same FLOPs: the order alone halves performance. App. B.1 shows the same at 4096 (767 → 735) and 16384 (797 → 387).
- **§4.2.** The TK GEMM matches cuBLAS on the H100 (benchmarks on an H100 80GB SXM with CUDA 12.6), and the paper notes the cuBLAS library is over 600 MB, against TK's few hundred lines per kernel.

## 🏢 Internal pairing

[Broadcast: *Nvidia Hopper Architecture*](https://broadcast.amazon.com/videos/694005) 🏢 is a talk on the hardware this paper programs: thread block clusters, distributed shared memory, the TMA (address generation, bounds predicates), swizzled layouts and bank conflicts, and FP8 with the Transformer Engine. Broadcast doesn't list its length; the transcript suggests about 30 minutes. Watch it before §3, as the hardware half of the story. No reading-group recording of the ThunderKittens paper itself was found (searched 2026-12-08).

## Since then (as of December 2026)

- **ThunderKittens 2.0** (January 2026, per the repo README at `67845f5`): Blackwell support, with MXFP8 and NVFP4 block-scaled formats, and Ampere no longer actively supported. Vera Rubin support followed in September 2026. The repo's `kernels/gemm/educational_h100/` walks through 8 levels of an H100 GEMM, from a scalar loop to multiple consumer warpgroups. It is the best companion to this week's build.
- **HipKittens** (Hu et al., [2511.08083](https://arxiv.org/abs/2511.08083), Nov 2025) tests whether TK's tile primitives are NVIDIA-specific. They carry over to AMD GPUs, but the algorithms that use them (scheduling, layouts) had to be rethought.
- **ParallelKittens** (Sul, Arora, Spector et al., [2511.13940](https://arxiv.org/abs/2511.13940), Nov 2025) extends TK to multi-GPU kernels that overlap compute and communication, with eight primitives and one template, which is the Week H8 topic.
- On the hardware side, Blackwell's `tcgen05.mma` is issued by a single thread and accumulates in Tensor Memory, so "who holds the accumulator" (TK's register tiles) changed. The template idea survived, though: producer, consumer and epilogue roles are how CUTLASS 4 and TK 2.0 structure Blackwell kernels too.

## Questions

1. Using the §2.2 cost model, why can a kernel be slower than every individual $C_x$ predicts, and which TK mechanism attacks each gap?
2. Why is 16 × 16 the base tile, and why does TK choose the swizzle from the tile's width rather than always using 128 bytes?
3. In Table 1, one stage gives 260 TFLOP/s. Using max(C, (L + C)/S), estimate L/C, and predict 5 stages.
4. Table 2 shows persistent launches helping most at small K. Why?
5. Table 3: the grouped order has *lower* HBM bandwidth and *higher* TFLOP/s. Explain why that is not a contradiction, and compute the effective FLOP per HBM byte of both orders.

<details><summary>Answers</summary>

1. Because resources don't overlap perfectly: real time lies between the max and the sum, plus setup and sync costs. TK's LCSF template overlaps loads (HBM, L2 and shared) with tensor work using producer and consumer warps and a multi-stage pipeline. Swizzled layouts cut the shared-memory term by removing conflicts. Persistent grids cut setup (launch and prologue). Block order cuts the HBM term by raising L2 hits.
2. 16 × 16 is the granularity the tensor-core fragment layouts are built from (an m16n8k16 operand, or a slice of a `wgmma` tile), so every operation on a tile maps directly to tensor-core instructions with no repacking. The swizzle period has to fit in the tile's row: a 128-byte swizzle needs rows of at least 128 bytes (64 BF16 values). Narrower tiles use the 64- or 32-byte swizzle, which tolerates a 2- or 4-way conflict, the price of a narrow tile.
3. Speedups are 484/260 = 1.86 at S = 2 and 2.63 at S = 3, then saturate at 2.92. The model's speedup is min(S, 1 + L/C), so it saturates near 3: L/C ≈ 2. Five stages: still max(C, 3C/5) = C, so about the same as four (≈ 760), at the cost of more shared memory.
4. At small K each tile does little work (few k-iterations), so the fixed per-block costs (launch, prologue, barrier setup, the epilogue's store) are a large fraction of its time. A persistent block pays them once and overlaps one tile's epilogue with the next tile's loads. At large K the main loop dominates and the gain shrinks (16% at K = 64, 6% at K = 1024).
5. HBM bandwidth here measures traffic, not useful work. Grouped order reuses A and B tiles from L2, so it needs less HBM traffic per FLOP: 805e12 / 982e9 ≈ 820 FLOP/byte, far above the H100's ridge of about 295, so it stays compute bound. Row-major order streams A and B again and again: 392e12 / 3,070e9 ≈ 128 FLOP/byte, below the ridge, so it is memory bound even though HBM is busier.
</details>
