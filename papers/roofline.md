# Roofline: An Insightful Visual Performance Model for Multicore Architectures

**Samuel Williams, Andrew Waterman, David Patterson · Communications of the ACM 52(4), April 2009, pp. 65–76** · [ACM DOI 10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785) · [free tech report UCB/EECS-2008-134 (PDF)](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf) · Week [h1](../weeks/h1/README.md) · Exercise: `weeks/h1/exercises.py` #2 (the bound), with #10 fitting it to measurements

> **Why it matters:** it reduced "why is my kernel slow?" to one picture with two roofs: peak compute and memory bandwidth. Every profiler chart, accelerator spec comparison and "critical batch size" argument in ML systems is this paper, applied to new hardware.

## Reading map (~1 h)

Read the free technical report (17 October 2008). It is the paper as submitted to CACM, revised in August and October 2008, plus an appendix the magazine version doesn't have. Its title adds "for Floating-Point Programs". Section numbers and titles below are copied from it. The paper numbers no equations, so the equations here are tagged by section.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Skim | Multicore diversity is the motivation |
| §2 Performance Models | Skim | Bound and bottleneck analysis versus predictive models; the 3Cs analogy for "insightful, not perfect" |
| §3 The Roofline Model | **Read closely** | Operational intensity (DRAM bytes after the caches), the Attainable GFlops/sec formula, the ridge point, Fig. 1 (Opteron X2 vs X4). This is Exercise 2 |
| §4 Adding Ceilings to the Model | **Read** | Fig. 2: compute ceilings (ILP/SIMD, multiply-add balance) and bandwidth ceilings (unit stride, affinity, prefetching), and why their order is the optimization order |
| §5 Tying the 3Cs to Operational Intensity | Read | Compulsory misses set the highest intensity; capacity and conflict misses lower it |
| §6 Demonstration of the Model, 6.1–6.2 | Skim | Table 1 (four 2008 multicores) and Table 2 (four kernels and their intensities) |
| §6.3 Roofline Models and Results, 6.3.1–6.3.6 | Read 6.3.3 and 6.3.5, skim the rest | The stencil's 8 FLOPs per 24 compulsory bytes on write-allocate machines; the claim that a low ridge point means easier programming; Table 4 |
| §7 Fallacies about Roofline | **Read** | Nine objections answered. The last ("must use DRAM bandwidth") is the idea of hierarchical rooflines |
| §8 Conclusions | Read | The ridge points versus the 0.25–1.64 intensities real kernels had |
| §9 Acknowledgments, §10 References | Skip | |
| Appendix A.1.1–A.1.4 | Skim A.1.2 and A.1.3 | Why STREAM misreports bandwidth on write-allocate machines; how in-core ceilings are computed from cores × clock × SIMD width |
| Appendix A.2–A.3 | Skip on a first pass | Load-balance ceilings; runtime-oriented rooflines from performance counters (Figs. A5, A6) |
| Fig. 1b, Fig. 2, Table 4 | Study | The ridge moving right; ceilings; every measured point sandwiched between two ceilings |

## The key idea in plain English

A kernel needs two things from a machine: arithmetic and bytes from memory. Divide the work by the bytes and you get its *operational intensity*, a property of the kernel and its cache behavior. The machine has two limits: a peak arithmetic rate, and a peak bandwidth that turns into a rate of bandwidth × intensity. Performance can't exceed the lower of the two.

On a log-log plot, that is a slanted roof meeting a flat roof at the *ridge point*. Kernels left of the ridge wait for memory, and kernels right of it wait for math. The roofline is measured once per machine and reused for every kernel. Adding *ceilings* below it, one per missing optimization, turns the picture into a to-do list.

Analogy: a factory's output is capped by its slowest stage. The roofline draws both stages, so you can see which is slowest for each product.

## Key equations

$$\text{Attainable GFlops/sec} = \min\big(\text{Peak Floating Point Performance},\; \text{Peak Memory Bandwidth} \times \text{Operational Intensity}\big)\tag{§3}$$

where
- **operational intensity** $I = W/Q$ is floating-point operations per byte of DRAM traffic, counted after the cache hierarchy has filtered it
- **peak floating-point performance** $\pi$ comes from the spec sheet or a microbenchmark
- **peak memory bandwidth** $\beta$ is the sustained bandwidth the authors measured with tuned STREAM-like kernels, not the DRAM pin bandwidth

$$I^\star = \frac{\pi}{\beta}\quad\text{(the ridge point: the minimum intensity that can reach peak)}\tag{§3}$$

$$\text{in-core ceiling} = 2 \times \text{Cores} \times \text{Freq.} \times \text{SIMD width} / \text{SIMD throughput}\tag{A.1.3}$$

The factor 2 counts a fused or paired multiply-add. Drop it for the "no multiply-add balance" ceiling, and drop SIMD for the "TLP + ILP only" ceiling.

**Worked example.**
- Table 1's Opteron X4 has 74 GFLOP/s and 16.6 GB/s (STREAM), so its ridge is 74/16.6 ≈ 4.4, the paper's number.
- SpMV, at $I = 0.25$, can reach at most 0.25 × 16.6 ≈ 4.2 GFLOP/s.
- Table 4 reports 4.2 GFLOP/s achieved: SpMV is on the roof, at 6% of peak, and nothing but bandwidth or intensity will make it faster.
- `weeks/h1/test_exercises.py::test_roofline_time_opteron_x4_ridge_from_the_paper` checks these numbers.

## What to notice in the results

- **Fig. 1b:** the X4 doubled the cores and the per-core FLOPs on the same memory system, so the ridge moved right from 1.0 to 4.4. A kernel at intensity 1 gets no faster on the new chip. The same story repeats with every accelerator generation (Week H1 notes §3).
- **Table 2 vs §8:** real kernels had intensities of 0.25–1.64 (median 0.60), while the x86 ridge points were 4.4 and 6.7. Most of the 16 kernel–machine pairs were memory-bound. ML kernels other than big matmuls are the same today.
- **Table 4:** every achieved point sits between an upper and a lower ceiling, which is the model's validation. On Xeon and X4, 15 of the 16 surrounding ceilings are memory ceilings; on T2+ and Cell they are roughly evenly split.
- **§6.3.5:** the machine with the lowest ridge (Sun T2+) was the easiest to program, and the one with the highest (Xeon) the hardest. That is a claim about productivity, not speed.

## 🏢 Internal pairing

These are Amazon-internal (VPN/Midway). Video lengths are estimated from transcripts.
- **Ron Diamant, "Understand peak performance of Trn1 (Part 1)"** ([Broadcast](https://broadcast.amazon.com/videos/610942), about 25–30 min) walks through where a Trainium1 chip's peak compute and memory numbers come from. That is the reasoning of §3 and the appendix's in-core ceilings, applied to an Annapurna chip. Part 2 ([Broadcast](https://broadcast.amazon.com/videos/632205)) is a stretch.
- **Neuron Data Science book club, "Part 1 - Introduction and the roofline model"** ([Broadcast](https://broadcast.amazon.com/videos/1490601), about 55 min) works through the Scaling Book's chapter 1 on Trainium2 numbers.

## Since then (as of December 2026)

- **ML adopted it as "critical batch size."** The *Scaling Book* (ch. 1, [All About Rooflines](https://jax-ml.github.io/scaling-book/roofline/)) writes the same bound as $T \ge \max(W/\pi, Q/\beta)$ and turns the ridge into a batch size: about 240 tokens on a TPU v5e and 295 on an H100 in bf16.
- **Hierarchical rooflines** (one roof per cache level, the paper's last fallacy) are built into NVIDIA's profiler: the [Nsight Compute](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html) roofline section set can draw L1, L2 and device-memory ceilings for each kernel.
- **Rankings flip across chips.** [arXiv 2612.08656](https://arxiv.org/abs/2612.08656) (December 2026) predicts the machine balance $I_c^\star = F_b/Q_a$ at which a lower-FLOP, higher-traffic block stops winning, then measures the flip between TPU v5p and v6e.
- **Two ridges on one chip.** [arXiv 2611.19101](https://arxiv.org/abs/2611.19101) (November 2026) finds that the Apple Neural Engine sees a slow activation path and a fast weight-stream path. Two bandwidths give two ridges, and the consumer-facing roofline mispredicts it.
- **Hardware split along the roofline.** AWS's Trainium3SR / Trn3SR, [announced December 2026](https://aws.amazon.com/blogs/aws/aws-builds-for-more-ambitious-agents/), divides inference: Trainium3 processes the input (compute-bound prefill), and Trn3SR accelerates generating the response (bandwidth-bound decode) with large on-chip SRAM, per the [Trainium page](https://aws.amazon.com/ai/machine-learning/trainium/).

## Questions

1. Why do the authors say *operational* intensity and not *arithmetic* intensity, and what does that change about which bytes you count?
2. A kernel has intensity 0.5. How much faster does it run on the Opteron X4 than on the X2, and why?
3. In Fig. 2c, Kernel 1 falls in the middle parallelogram. Which optimizations does the model suggest, which one can be skipped, and why?
4. Why does doubling the cache not raise the operational intensity of SpMV, Stencil or LBMHD, but can for the 128³ FFT?
5. Your build's softmax runs 4–11× slower than its memory roof on a CPU. Which part of the paper explains how to draw the line it actually hits, and what would you measure?

<details><summary>Answers</summary>

1. *Operational* intensity counts the traffic between the caches and DRAM, after the caches have filtered it. Arithmetic intensity and machine balance count processor-to-cache traffic (§3). So cache optimizations (blocking, padding, no-allocate stores) show up as a *higher* intensity, a move to the right. The bound covers memory-system optimizations as well as compute ones. The model also allows non-arithmetic "operations" (§7: exchanges in the FFT transpose).
2. Only as much as the bandwidth differs: 15 GB/s measured on the X2 against 16.6 GB/s on the X4, about 10%. Both sockets have the same DRAM channels (the X4 prefetches better). At $I = 0.5$ the kernel is left of both ridges (1.0 and 4.4), so its bound is $0.5 \times \beta$ on either machine. The X4's 4× compute only helps kernels with intensity above about 1. That is the paper's point in §3.
3. Both computational and memory optimizations, because the green region is where the two overlap. Kernel 1's vertical line sits below the floating-point-balance ceiling, so optimization 2 (balancing multiplies and adds) can be skipped: the kernel never reaches that ceiling's height, so removing it buys nothing. The gap between successive ceilings is the potential reward (§4).
4. Autotuning had already brought those three kernels close to their compulsory traffic. Their working sets are a small fraction of the cache, so there are no capacity misses left to remove. A larger cache only helps capacity (and possibly conflict) misses. For the 128³ FFT, a large enough cache holds a whole 128 × 128 plane, which removes capacity misses and raises the intensity from 1.09 to 1.64 (§7 and §6.3.4).
5. The in-core ceilings of §4 and Appendix A.1.3–A.1.4. A ceiling is the throughput of the unit the kernel actually saturates, here the exponential, which costs many instructions per element, not one FLOP. Measure `exp`'s element rate on its own (elements/s times your FLOP-per-element convention) and draw it as a horizontal ceiling. If softmax sits near it, softmax is compute-bound on the exp unit even though its "FLOP" count says memory-bound. On Trainium this is literally a different engine (the Scalar Engine).

</details>
