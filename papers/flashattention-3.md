# FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision

**Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao, arXiv 2024** · [arXiv 2407.08608](https://arxiv.org/abs/2407.08608) · Week [H6](../weeks/h6/README.md) · Exercise: `weeks/h6/exercises.py` #8 (the FP8 accuracy experiment), with #6 (Hadamard rotation) and #7 (E4M3 and block quantization)

> **Why it matters:** FA2 reached only about 35% of an H100's peak, because it ignored the two things Hopper added: asynchronous hardware (TMA loads, asynchronous WGMMA matmuls) and FP8. FA3 is the template for how a kernel is written for hardware in which the matmul units are faster than everything around them: specialize warps, overlap the softmax with the matmuls, and make low precision accurate.

## Reading map (~1.5 h)

Section numbers and titles are copied from the paper (arXiv v2, 12 July 2024; the conclusion's title is misspelled in the original). The paper numbers no equations, so the equations below are tagged by section.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Read | The three techniques and the headline numbers |
| §2.1 Multi-Head Attention | Skim | Notation, and the backward equations you know from FA2 |
| §2.2 GPU hardware characteristics and execution model | Read | Table 1 (the H100 memory hierarchy), TMA, WGMMA, warpgroups, and why asynchrony and FP8 need new layouts |
| §2.3 Standard Attention and Flash Attention | Skim | A recap |
| §3 FlashAttention-3: Algorithm (opening) | Read | The exponential bottleneck: 989 vs 3.9 TFLOPS |
| §3.1 Producer-Consumer asynchrony through warp-specialization and pingpong scheduling | Read closely | Algorithm 1 and Fig. 1: producer warps, a circular SMEM buffer, two consumer warpgroups taking turns |
| §3.2 Intra-warpgroup overlapping GEMMs and softmax | Read | Algorithm 2 and Fig. 2: issue the next $QK^\top$ before this softmax finishes; register pressure |
| §3.3 Low-precision with FP8 | Read closely | Layout conformance (Figs. 3–4), block quantization and incoherent processing: Exercises 6–8 |
| §4.1 Benchmarking Attention | Read | Figs. 5–7 against FA2, Triton and cuDNN |
| §4.2 Ablation Study: 2-Stage Pipelining Experiments | Read | Table 2: what each technique is worth |
| §4.3 Numerical Error Validation | Read closely | The outlier distribution and Table 3: Exercise 8 reproduces its ordering |
| §5 Dicussion, Limitations, Conclusion | Skim | Inference, persistent FP8 kernels, low-precision training |
| App. B.1 Asynchrony Through Warp Specialization for the Backward Pass | Skim | Algorithm 3: a dedicated warp for the $dQ$ atomic adds |
| App. A, B.2, B.3, C | Skip | Related work, SASS, 3-stage pipelining, full results |

## The key idea in plain English

On an H100 the tensor cores finish a tile so fast that two other jobs, loading the next tile and computing the exponentials of this one, can't be done in sequence without leaving the tensor cores idle. FA3 assigns them to different workers that run at the same time. Producer warps do nothing but issue asynchronous copies into a ring of shared-memory buffers. Two consumer warpgroups do the math and take turns, so one group's softmax runs while the other group's matmuls do. For FP8, which doubles matmul speed but has only 3 mantissa bits, FA3 quantizes in small blocks and rotates $Q$ and $K$ by a random Hadamard matrix first, which spreads outliers out without changing the attention scores. The analogy is a restaurant kitchen at peak hour: runners only fetch ingredients, two line cooks alternate between plating and cooking, and nobody waits for anybody.

## Key equations

The exponential bottleneck (§3, opening):

$$\frac{\text{matmul FLOPs}}{\text{exponentials}} = 4d = 512 \;\;(d = 128),\qquad \frac{989\ \text{TFLOPS (FP16 matmul)}}{3.9\ \text{TFLOPS (special functions)}} \approx 256 \;\;\Rightarrow\;\; \frac{t_{\exp}}{t_{\text{matmul}}} \approx \frac{256}{512} = 50\% \tag{§3}$$

where 3.9 TFLOPS is 16 special-function operations per SM per clock × 132 SMs × 1830 MHz. With FP8 the matmul throughput doubles and the exponential's doesn't.

Incoherent processing (§3.3):

$$\mathbf{M} = \mathbf{D}\mathbf{H}/\sqrt{d},\qquad \mathbf{M}\mathbf{M}^\top = I \;\;\Rightarrow\;\; (\mathbf{Q}\mathbf{M})(\mathbf{K}\mathbf{M})^\top = \mathbf{Q}\mathbf{K}^\top \tag{§3.3}$$

where $\mathbf{D}$ is a diagonal matrix of random $\pm 1$, $\mathbf{H}$ the $d \times d$ Hadamard matrix (entries $\pm 1$, so $\mathbf{H}\mathbf{H}^\top = d I$), and $\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{N \times d}$. Each entry of $\mathbf{Q}\mathbf{M}$ is a random-sign sum of a row of $\mathbf{Q}$, so one large entry is spread evenly across all $d$ columns before rounding to FP8. Multiplying by $\mathbf{H}$ takes $O(d \log d)$ with the fast Walsh–Hadamard transform, and can be fused with the rotary embedding.

Block quantization (§3.3): split $\mathbf{Q}$ into $B_r \times d$ blocks and $\mathbf{K}, \mathbf{V}$ into $B_c \times d$ blocks and give each its own scale, $s = \max|\text{block}| / 448$ for E4M3. Since the kernel already computes $\mathbf{S}$ one $B_r \times B_c$ tile at a time, the scales are applied to each tile of $\mathbf{S}$ for free.

**Worked example.** Take a row of $d = 128$ values from $N(0,1)$ with one entry set to 100. Its max-to-RMS ratio is about 11.2: the scale is set by the 100, and the other 127 entries sit far below it. After the rotation every entry is about $\pm 100/\sqrt{128} \approx \pm 8.8$ plus small noise, and max/RMS is about 1.3. With an integer format the unrotated row would waste most of its levels; E4M3 is floating point, so the benefit is subtler, and §4.3 is the measurement that settles it: without the rotation, FA3's FP8 error goes back to the baseline's 2.4e-2. (Exercise 6's test checks the pure-spike case, where every rotated entry has magnitude exactly $100/\sqrt d$.)

## What to notice in the results

- **Figs. 5–6 (FP16/BF16):** 1.5–2.0× faster than FA2 in the forward, up to 740 TFLOPs/s (75% of peak), and 1.5–1.75× in the backward; 3–16× faster than standard attention. The gains are largest at long sequences and head dimension 128–256.
- **Fig. 7 (FP8):** close to 1.2 PFLOPs/s. At short sequences and causal masking cuDNN's FP8 kernel is faster; §5 explains that the FP8 FA3 kernel lacks the persistent-kernel load balancing the FP16 one has.
- **Table 2:** with everything on, 661 TFLOPs/s (3.538 ms) for batch 4, seqlen 8448, 16 heads, $d = 128$; without the GEMM–softmax pipelining 582, without warp specialization 570.
- **Table 3:** in FP16, FA2 and FA3 have 1.7× lower RMSE than the baseline (1.9e-4 vs 3.2e-4) because their softmax stays in FP32. In FP8, FA3 reaches 9.1e-3 against the per-tensor baseline's 2.4e-2 (2.6× better). Removing block quantization barely matters (9.3e-3); removing incoherent processing loses everything (2.4e-2). Read that as: on this outlier distribution the rotation does the work.

## 🏢 Internal pairing

[*Nvidia Hopper Architecture*](https://broadcast.amazon.com/videos/694005) (Broadcast; no length shown, about 30–35 minutes judging by the transcript). A presenter who was working on FlashAttention explains the Hopper features FA3 is built on: thread block clusters and distributed shared memory, asynchronous global-to-shared copies through the TMA without staging in registers, and FP8 throughput. They point out that address computation and predicate checks cost registers and limit FlashAttention's occupancy, which TMA removes. Watch it before §2.2.

## Since then (as of December 2026)

- **FlashAttention-4** ([arXiv 2603.05451](https://arxiv.org/abs/2603.05451), March 2026) moves the same ideas to Blackwell, where the exponential is as slow as the matmuls: it emulates part of the exp2 work with polynomials on the FMA units, rescales only when the running max grows by more than a threshold, and schedules causal tiles longest first. It ships as the `flash-attn-4` package ([PyPI](https://pypi.org/project/flash-attn-4/)).
- **A Triton dialect catches up.** [Efficient FlashAttention on Blackwell via Fixed-Shift Softmax and Persistent Scheduling](https://arxiv.org/abs/2610.02229) (September 2026; one author is FA3's first author) builds an FA4-style pipeline in Triton TLX and reports 7.3% higher geometric-mean throughput than FA4 on B200 at $d = 128$.
- **FP8 attention on AMD.** [ZYFA](https://arxiv.org/abs/2611.07496) (November 2026, with an FA3 co-author) targets the MI355X, which doesn't track matrix-instruction completion in hardware, so the ping-pong overlap must come from instruction order; it also rounds $P$ more carefully (scaling probability blocks by a power of two before rounding), the part of FP8 error that Exercise 8 doesn't model.
- **FP4.** [Hardware-Aware FP4 FlashAttention-4](https://arxiv.org/abs/2609.04105) (September 2026) maps scores straight to FP4 probabilities on GB200 for inference, and reports that every MXFP4 probability/value training run it tried diverged.

## Questions

1. Why does FA3 need warp specialization at all, when FA2 already overlapped loads with compute through software pipelining?
2. Show that rotating $Q$ and $K$ by $\mathbf{M} = \mathbf{D}\mathbf{H}/\sqrt d$ leaves attention unchanged, and say why $V$ is not rotated.
3. Using the numbers in §3, at what fraction of the matmul peak would a kernel run if every tile's exponentials ran after its matmuls, with no overlap?
4. Why does FP8 need an in-kernel transpose of $V$ and a register permutation of $P$?
5. In Table 3, block quantization alone barely helps on the test distribution. When would you expect it to matter more?

<details><summary>Answers</summary>

1. On Hopper, loads go through the TMA and matmuls through asynchronous WGMMA, both driven by barriers rather than by the order of instructions in one warp. Giving the loading to producer warps (with few registers) and the math to consumer warpgroups (with many, via register reallocation) lets each side wait on its own barriers and keeps the tensor cores fed; ping-pong between two consumer warpgroups then hides the exponential behind the other group's GEMMs.
2. $(\mathbf{Q}\mathbf{M})(\mathbf{K}\mathbf{M})^\top = \mathbf{Q}\mathbf{M}\mathbf{M}^\top\mathbf{K}^\top = \mathbf{Q}\mathbf{K}^\top$ because $\mathbf{M}\mathbf{M}^\top = \mathbf{D}\mathbf{H}\mathbf{H}^\top\mathbf{D}/d = \mathbf{D}^2 = I$. $V$ enters through $\mathbf{P}\mathbf{V}$; rotating it would rotate the output, which would then need un-rotating, and the scores, where the outliers hurt, don't involve $V$.
3. The exponentials take about 50% as long as the matmuls, so serialized the matmuls are busy $1/(1 + 0.5) \approx 67\%$ of the time: at most two-thirds of the matmul peak, before any other overhead.
4. FP8 WGMMA requires its shared-memory operands to be k-major (contiguous along the reduction dimension). For $\mathbf{P}\mathbf{V}$ the reduction is over keys, but $V$ is stored with the head dimension contiguous, so FA3 transposes $V$ tiles in the kernel. Separately, the FP32 accumulator layout of the first WGMMA differs from the register layout the second WGMMA expects for its A operand in FP8, so FA3 permutes bytes ($\{d0\ d1\ d4\ d5\ d2\ d3\ d6\ d7\}$) and matches it with a row permutation of the transposed $V$.
5. When magnitudes vary *between* blocks rather than within them: some tokens or heads with much larger activations than others, or values that are small overall. One per-tensor scale then pushes the small blocks into E4M3's subnormals; per-block scales keep 3 bits of precision for each block (Exercise 7's test shows this).

</details>
