# FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness

**Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré · NeurIPS 2022** · [arXiv 2205.14135](https://arxiv.org/abs/2205.14135) · Week [w10](../weeks/w10/README.md) · Exercise: `weeks/w10/exercises.py` #7 (tiled forward), with #4, #5 and #8 for the online softmax, the merge rule and the backward pass

> **Why it matters:** it showed that attention is slow because of memory traffic, not arithmetic, and fixed that without approximation. Every modern training and inference stack runs some descendant of this kernel.

## Reading map (~1 h)

Section numbers and titles are copied from the paper (arXiv v2, 23 June 2022).

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Read | The IO-aware framing, and Fig. 1: the tiling loops (left) and the 7.6× attention speedup on GPT-2 (right) |
| §2.1 Hardware Performance | Read | HBM vs. SRAM, compute-bound vs. memory-bound, kernel fusion |
| §2.2 Standard Attention Implementation | Read | Algorithm 0: where the $N^2$ reads and writes come from |
| §3.1 An Efficient Attention Algorithm With Tiling and Recomputation | Read closely | The softmax decomposition and Algorithm 1; this is Exercise 7 |
| §3.2 Analysis: IO Complexity of FlashAttention | Read the statements | Theorem 2 and Proposition 3; skip the proofs on a first pass |
| §3.3 Extension: Block-Sparse FlashAttention | Skim | Skipping zero blocks; the same idea as causal tile skipping |
| §4.1 Faster Models with FlashAttention | Skim | Tables 1–3 (BERT, GPT-2, Long-Range Arena) |
| §4.2 Better Models with Longer Sequences | Skim | Table 4: 4× context and still faster |
| §4.3 Benchmarking Attention | Skim | Fig. 3: runtime and memory against sequence length |
| §5 Limitations and Future Directions | Read | Why it needed CUDA, and the multi-GPU outlook |
| App. B.1–B.2 Memory-efficient forward/backward pass | Read | Eq. (1)–(6): the backward derivation and the $D_i$ identity (Exercise 8) |
| App. B.3–B.4 FlashAttention: Forward/Backward Pass | Skim | Algorithms 2 and 4, with masking and dropout |
| App. B.5, C, D, E | Skip | Comparison with Rabe and Staats, proofs, extensions, full results |
| Fig. 2 | Study | GPT-2 medium on an A100: more FLOPs, far less HBM traffic, faster |

## The key idea in plain English

Standard attention computes a full $N \times N$ score matrix, writes it to the GPU's main memory (HBM), reads it back to take a softmax, writes the probabilities, and reads them again to multiply by $V$. The matmuls are fast; the round trips through HBM are what take the time. FlashAttention loads a tile of queries into fast on-chip SRAM and streams tiles of keys and values past it, keeping only a running max and a running sum per query row so the softmax can be finished at the end. It never writes the $N \times N$ matrices at all. For the backward pass it recomputes each tile of probabilities from $Q$, $K$ and the saved statistics instead of reading them back. The analogy: instead of photocopying every page of a book to the table, reading them, and filing them again, you read each page once at the desk and keep a running tally in the margin.

## Key equations

The softmax decomposition in §3.1 is not numbered. For a block $x \in \mathbb{R}^B$, $m(x) = \max_i x_i$, $f(x) = [e^{x_1 - m(x)}, \dots, e^{x_B - m(x)}]$, $\ell(x) = \sum_i f(x)_i$ and $\mathrm{softmax}(x) = f(x)/\ell(x)$. For the concatenation $x = [x^{(1)}\, x^{(2)}]$:

$$m(x) = \max\big(m(x^{(1)}), m(x^{(2)})\big),\qquad \ell(x) = e^{m(x^{(1)}) - m(x)}\,\ell(x^{(1)}) + e^{m(x^{(2)}) - m(x)}\,\ell(x^{(2)}).\tag{§3.1}$$

App. B (without the max shift, for clarity), with $q_i, k_j, v_j$ the rows of $Q, K, V$ and $P_{ij}$ the softmax weights:

$$L_i = \sum_j e^{q_i^\top k_j}\tag{1}$$

$$o_i = \sum_j P_{ij} v_j = \sum_j \frac{e^{q_i^\top k_j}}{L_i} v_j\tag{2}$$

$$dv_j = \sum_i P_{ij}\, do_i\tag{3}$$

$$D_i = P_{i:}^\top dP_{i:} = do_i^\top o_i\tag{4}$$

$$dq_i = \sum_j P_{ij}\,(dP_{ij} - D_i)\, k_j\tag{5}$$

$$dk_j = \sum_i P_{ij}\,(dP_{ij} - D_i)\, q_i\tag{6}$$

where $do_i$ is the gradient of the loss with respect to $o_i$ and $dP_{ij} = do_i^\top v_j$. Careful with notation: here $L_i$ is the normalizer itself. FlashAttention-2 and CS336 A2 store its logarithm, $L_i = m_i + \log \ell_i$, which is what Exercises 7 and 8 return and consume. With a softmax scale $\tau$, (5) and (6) gain a factor $\tau$.

**Theorem 2:** standard attention needs $\Theta(Nd + N^2)$ HBM accesses; FlashAttention needs $\Theta(N^2 d^2 M^{-1})$ for SRAM size $M$, with $d \le M \le Nd$. **Proposition 3:** no exact attention algorithm achieves $o(N^2 d^2 M^{-1})$ for all $M$ in that range.

**Shape walk-through.** With $N = 1024$, $d = 64$ and tiles of $B_r = B_c = 64$: $Q_i$ is $64 \times 64$, each score tile $S_{ij}$ is $64 \times 64$, and the statistics are two vectors of length 64 per query tile. The full score matrix would be $1024 \times 1024$; at no time does anything that large exist.

## What to notice in the results

- **Fig. 2 (left):** on GPT-2 medium (A100), FlashAttention does *more* work, 75.2 vs. 66.6 GFLOPs, because the backward pass recomputes $S$ and $P$. It moves 4.4 GB of HBM traffic instead of 40.3 GB and runs in 7.3 ms instead of 41.7 ms. Speed follows bytes, not FLOPs.
- **Table 1:** BERT-large trains to the MLPerf 1.1 target in 17.4 minutes vs. 20.0 for NVIDIA's record implementation on 8 A100s, 15% faster.
- **Table 2:** GPT-2 small and medium train 3.5× and 3.0× faster than Hugging Face, and about 1.7× faster than Megatron-LM, at the same perplexity: exact attention changes speed, not results.
- **Table 3:** a 2.4× speedup on Long-Range Arena, and block-sparse FlashAttention is faster than every approximate attention method tested.
- **Table 4:** a GPT-2 small with 4K context trains faster than Megatron's at 1K and gets 0.7 lower perplexity. Faster attention buys longer context.

## 🏢 Internal pairing

[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://broadcast.amazon.com/videos/670513) 🏢 (Broadcast): a talk by one of the paper's authors. The transcript runs about 9,200 words, roughly an hour with questions; the prepared talk is the first 20–30 minutes. It walks through the two obstacles the paper solves (a softmax over a row you only see in blocks, and a backward pass without the stored attention matrix), then block-sparse attention and the GPT-2 results; the questions include how to pick block sizes for different GPUs. Watch it after reading §3.1. Searched and opened 2026-12-08.

## Since then (as of December 2026)

- **FlashAttention-2** (Dao 2023, [2307.08691](https://arxiv.org/abs/2307.08691)) swapped the loops (queries outer), deferred the division by $\ell$, and parallelized over the sequence; CS336 A2 follows its Algorithm 1. Deep guide in hardware week H6.
- **FlashAttention-3** (Shah et al. 2024, [2407.08608](https://arxiv.org/abs/2407.08608)) uses Hopper's asynchronous tensor-core and memory instructions and FP8.
- **Flash-Decoding** ([Stanford CRFM blog, Oct 2023](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)) splits the KV sequence across thread blocks for decoding and merges the partial results with their log-sum-exps: Exercise 5's rule.
- **Ring Attention** (Liu et al. 2023, [2310.01889](https://arxiv.org/abs/2310.01889)) runs the same merge across GPUs as KV blocks rotate around a ring, giving context parallelism.
- **FlashAttention-4** for Blackwell is in beta in the [flash-attention repo](https://github.com/Dao-AILab/flash-attention/releases); **Hardware-Aware FP4 FlashAttention-4** ([2609.04105](https://arxiv.org/abs/2609.04105), Sep 2026) pushes it to FP4.
- **Broken Symmetry in BF16 Attention** ([2609.34272](https://arxiv.org/abs/2609.34272), Sep 2026) traces late-training gradient blow-ups to bf16 rounding of $dS$, which breaks $\sum_j dS_{ij} = 0$, a consequence of eq. (4).
- **Lightning Context Parallel** ([2612.04363](https://arxiv.org/abs/2612.04363), Dec 2026) fuses context-parallel communication and the partial-output merge into the FA4 kernel.

## Questions

1. Why can FlashAttention do more FLOPs than standard attention and still be several times faster?
2. Derive the update for $\ell$ when a new block arrives, and say what goes wrong if a row has seen only $-\infty$.
3. Why is $D_i = do_i^\top o_i$ the key to a memory-efficient backward pass?
4. In the paper's Algorithm 1, which loop is outside, and how many times are $Q$ and $O$ read from HBM? How does FlashAttention-2 change this?
5. What does Proposition 3 claim, and what does it *not* say about practical speed?

<details><summary>Answers</summary>

1. Runtime is set by HBM traffic for attention, which is memory-bound: Fig. 2 shows 9× less traffic for 13% more FLOPs. The extra FLOPs (recomputing $S$ and $P$ in the backward pass) run on-chip from SRAM, which is cheap compared with reading an $N^2$ matrix.
2. With old statistics $(m, \ell)$ and a block $X$: $m' = \max(m, \max X)$ and $\ell' = e^{m - m'}\ell + \sum_{x\in X} e^{x - m'}$, because $e^{x - m'} = e^{x - m}e^{m - m'}$. If every value so far is $-\infty$, then $m' = -\infty$ and $e^{m - m'}$ is $e^{-\infty + \infty} = \mathrm{NaN}$; shift by 0 for such rows so $\ell$ stays 0.
3. The softmax backward needs $\sum_k P_{ik} dP_{ik}$ for each row, which seems to require a whole row of $P$. Eq. (4) rewrites it as a dot product of two $d$-vectors that are already in memory, so you compute it once per row and then process every tile of $P$ independently.
4. Keys and values are on the outside (line 5), queries inside (line 7), so $Q$, $O$, $\ell$ and $m$ are read and written once per outer iteration: $T_c$ times. That gives the $\Theta(N^2 d^2/M)$ bound. FlashAttention-2 puts queries outside, so each query tile's statistics stay on-chip, $O$ is written once, and different query tiles run in parallel.
5. That no exact attention algorithm can make asymptotically fewer HBM accesses than $\Theta(N^2 d^2/M)$ *for all* SRAM sizes $M$ in $[d, Nd]$. It says nothing about constant factors, occupancy, tensor-core use or parallelism, which is where FlashAttention-2, -3 and -4 found their speedups.

</details>
