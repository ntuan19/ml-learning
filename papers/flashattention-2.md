# FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning

**Tri Dao, arXiv 2023** · [arXiv 2307.08691](https://arxiv.org/abs/2307.08691) · Week [H6](../weeks/h6/README.md) · Exercise: `weeks/h6/exercises.py` #9 (forward) and #10 (backward), with #1 for the FLOP convention

> **Why it matters:** FlashAttention-1 removed attention's memory traffic but reached only 25–40% of an A100's peak. FA2 kept the algorithm and reorganized the work (fewer non-matmul FLOPs, parallelism over the sequence, no communication between warps) to reach 50–73%. Its loop order and its single saved statistic are what every later kernel, in CUDA or Triton, starts from.

## Reading map (~1.5 h)

Section numbers and titles are copied from the paper (arXiv v1, 17 July 2023). The paper numbers no equations, so the equations below are tagged by section.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Read | The diagnosis: FA1 is 25–40% of peak, a well-tuned GEMM 80–90% |
| §2.1 Hardware characteristics | Skim | The A100 memory hierarchy, and threads, warps and thread blocks |
| §2.2 Standard Attention Implementation | Read | The forward and the backward equations ($dV$, $dP$, $dS$, $dQ$, $dK$) |
| §2.3 FlashAttention (2.3.1 Forward pass, 2.3.2 Backward pass) | Skim | A recap of FA1's online softmax; Fig. 1 shows the two-block case |
| §3.1 Algorithm, §3.1.1 Forward pass | Read closely | The 16× cost of non-matmul FLOPs, the two tweaks (unscaled output, logsumexp only), Algorithm 1, *Causal masking*: Exercise 9 |
| §3.1.2 Backward pass | Read closely | Algorithm 2 and *Multi-query attention and grouped-query attention*: Exercise 10 |
| §3.2 Parallelism | Read | Forward: one thread block per row block. Backward: one per column block, with atomic adds for $dQ$. Fig. 2 |
| §3.3 Work Partitioning Between Warps | Read | "split-K" versus splitting $Q$, Fig. 3, and *Tuning block sizes* |
| §4.1 Benchmarking Attention | Read | The FLOP convention and Figs. 4–7 |
| §4.2 End-to-end Performance | Skim | Table 1: GPT-style training throughput |
| §5 Discussion and Future Directions | Skim | H100 features (TMA, FP8) that became FlashAttention-3 |

## The key idea in plain English

The math of FlashAttention-1 was right; the bookkeeping wasn't. Every non-matmul operation on an A100 costs 16 times as much as a matmul FLOP, so FA2 stops rescaling the output after every tile (it divides once at the end) and saves one number per row for the backward instead of two. It gives each thread block a slab of query rows, so a long sequence fills the GPU even at batch size 1, and inside a block it gives each warp its own query rows, so warps never have to compare notes through shared memory. The analogy: a kitchen where each cook owns whole orders from start to finish, instead of every cook doing one step of every order and passing plates around.

## Key equations

The forward update for query block $i$ over key blocks $j = 1, \dots, T_c$ (Algorithm 1), with $\mathbf{S}_i^{(j)} = \mathbf{Q}_i \mathbf{K}_j^\top$:

$$m_i^{(j)} = \max\big(m_i^{(j-1)}, \operatorname{rowmax}(\mathbf{S}_i^{(j)})\big),\quad \tilde{\mathbf{P}}_i^{(j)} = \exp\big(\mathbf{S}_i^{(j)} - m_i^{(j)}\big),\quad \ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \ell_i^{(j-1)} + \operatorname{rowsum}(\tilde{\mathbf{P}}_i^{(j)}) \tag{§3.1.1}$$

$$\mathbf{O}_i^{(j)} = \operatorname{diag}\big(e^{m_i^{(j-1)} - m_i^{(j)}}\big)\, \mathbf{O}_i^{(j-1)} + \tilde{\mathbf{P}}_i^{(j)} \mathbf{V}_j,\qquad \mathbf{O}_i = \operatorname{diag}(\ell_i^{(T_c)})^{-1}\, \mathbf{O}_i^{(T_c)},\qquad L_i = m_i^{(T_c)} + \log \ell_i^{(T_c)} \tag{§3.1.1}$$

where $\mathbf{Q}_i \in \mathbb{R}^{B_r \times d}$ is the $i$-th block of query rows, $\mathbf{K}_j, \mathbf{V}_j \in \mathbb{R}^{B_c \times d}$ the $j$-th blocks of keys and values, $m_i$ and $\ell_i \in \mathbb{R}^{B_r}$ the running row max and row sum, and $L_i$ the logsumexp saved for the backward. The output stays unnormalized until the last line (tweak 1), and only $L$ is saved (tweak 2). The scale $1/\sqrt d$ and masks are omitted for clarity, as in the paper.

The backward (§2.2, tiled in Algorithm 2), with $D_i = \operatorname{rowsum}(\mathbf{dO}_i \circ \mathbf{O}_i)$:

$$\mathbf{P}_i^{(j)} = \exp(\mathbf{S}_{ij} - L_i),\quad \mathbf{dV}_j \mathrel{+}= (\mathbf{P}_i^{(j)})^\top \mathbf{dO}_i,\quad \mathbf{dP}_i^{(j)} = \mathbf{dO}_i \mathbf{V}_j^\top,\quad \mathbf{dS}_i^{(j)} = \mathbf{P}_i^{(j)} \circ (\mathbf{dP}_i^{(j)} - D_i) \tag{§3.1.2}$$

$$\mathbf{dQ}_i \mathrel{+}= \mathbf{dS}_i^{(j)} \mathbf{K}_j,\qquad \mathbf{dK}_j \mathrel{+}= (\mathbf{dS}_i^{(j)})^\top \mathbf{Q}_i \tag{§3.1.2}$$

where $\circ$ is the elementwise product. Algorithm 2 loops over key blocks $j$ outside, so $\mathbf{dK}_j$ and $\mathbf{dV}_j$ stay on chip while $\mathbf{dQ}_i$ is updated in HBM with atomic adds. (Line 4 of Algorithm 2 writes $D \in \mathbb{R}^d$; it is one number per query row, so a vector of length $N$.)

**Worked shape check.** $N = 1024$, $d = 64$, $B_r = B_c = 64$: $T_r = T_c = 16$, so the forward visits 256 tiles (136 if causal: $16 \cdot 17/2$), each a $64 \times 64$ score block that never leaves the chip, and HBM holds only $Q, K, V, O$ ($4 \times 1024 \times 64$) plus $L$ (1024 floats).

## What to notice in the results

- **Fig. 4–6 (A100):** FA2 is 1.7–3.0× faster than FA1, 1.3–2.5× faster than FlashAttention in Triton, and 3–10× faster than standard PyTorch attention; the forward reaches up to 230 TFLOPs/s (73% of peak). The forward is 1.3–1.5× faster than the Triton version and the backward about 2×. These two ratios are where this week's build targets come from.
- **How to read the y-axis:** TFLOPs/s by the convention of §4.1: $4 \cdot \text{seqlen}^2 \cdot \text{head dim} \cdot \text{heads}$ per sequence for the forward, halved for causal, 2.5× for the backward. For causal attention the halving matches what a tile-skipping kernel actually computes (slightly more, because of the diagonal tiles), so a kernel that didn't skip would look 2× slower on this axis.
- **Fig. 7 (H100):** the same code reaches up to 335 TFLOPs/s without Hopper's new instructions (TMA, 4th-gen Tensor Cores); the paper expected another 1.5–2× from them, the gap FA3 closes.
- **Table 1:** GPT-style training on 8 A100s reaches 196–225 TFLOPs/s per GPU with FA2, up to 72% model FLOPs utilization; the gain is largest at 8k context (72, 170 and 220 TFLOPs/s for the 1.3B model without FlashAttention, with FA1 and with FA2).

## 🏢 Internal pairing

[*Flash attention and its application in lmi_dist, vllm, lightLLM*](https://broadcast.amazon.com/videos/916049) (Broadcast; no length shown, about 35–40 minutes judging by the transcript). An internal session that walks through FA and FA2's parallelization over the batch and query-sequence dimensions, then explains why that fails for decoding (one query per step) and how flash-decoding's split over the KV length fixes it, and how serving engines integrate these kernels. Watch it after §3.2; it is a good warm-up for the week's system-design prompt.

## Since then (as of December 2026)

- **FlashAttention-3** (2024) rebuilt the kernel for Hopper: warp specialization, ping-pong scheduling, FP8 ([guide](flashattention-3.md)).
- **FlashAttention-4** (March 2026, [arXiv 2603.05451](https://arxiv.org/abs/2603.05451)) for Blackwell: software exp2, lazy rescaling, LPT scheduling and a deterministic backward, written in CuTe-DSL.
- **FA2 is still the Ampere/Ada default.** It is the flash backend of PyTorch's `scaled_dot_product_attention`, and the `flash-attn` package (2.8.3.post2, [PyPI](https://pypi.org/project/flash-attn/), October 2026) still ships it.
- **Triton's fused-attention tutorial** follows FA2's loop order and adds the deterministic two-kernel-loop backward; in Triton 3.9 it uses tensor descriptors and optional warp specialization ([06-fused-attention.py at v3.9.0](https://github.com/triton-lang/triton/blob/b7ddcf86c095de79527ba3098503e73158bb94bd/python/tutorials/06-fused-attention.py)).

## Questions

1. Why does FA2 keep the output unnormalized until the end, and how many divisions does that save per query block?
2. Show that saving $L_i = m_i + \log \ell_i$ is enough to rebuild $P$ in the backward.
3. In the forward, why is splitting $Q$ across warps better than splitting $K$ and $V$ ("split-K")?
4. Algorithm 2 updates $\mathbf{dQ}$ with atomic adds. Give two costs of that choice and one alternative.
5. For causal attention with $B_r = B_c$ and $T$ blocks per side, how many tiles does FA2 visit and how many need a mask? What speedup does the paper report from skipping?

<details><summary>Answers</summary>

1. Each output update would otherwise multiply the whole $B_r \times d$ accumulator by $\operatorname{diag}(\ell^{(j-1)}/\ell^{(j)})$ and divide by $\ell^{(j)}$, at every key block. Deferring the division to the end saves one $B_r \times d$ division per key block: $T_c - 1$ of the $T_c$ normalizations for each query block. Non-matmul FLOPs are 16× more expensive on an A100 (§3.1).
2. $P_{ij} = e^{S_{ij} - m_i}/\ell_i = e^{S_{ij} - m_i - \log \ell_i} = e^{S_{ij} - L_i}$. One subtraction and one exponential per entry, no separate max or sum needed.
3. With split-K every warp computes a partial $QK^\top$ against its slice of keys, and the warps must write partial results to shared memory, synchronize and add them up. Splitting $Q$ gives each warp complete rows: it sees all of $K$ and $V$ and finishes its rows of $O$ alone, with no inter-warp communication (§3.3). (In the backward FA2 still avoids split-K where it can.)
4. Contention (many column-block programs add into the same $dQ$ rows) and nondeterminism (floating-point addition order changes from run to run). Alternatives: a second pass with query blocks outside that owns $dQ$ (deterministic, 7 matmuls instead of 5), or serializing the atomic reductions in a fixed order with semaphores (FA4's deterministic mode).
5. $T(T+1)/2$ visited out of $T^2$, of which $T$ (the diagonal) need a mask; FA2 reports 1.7–1.8× over computing all blocks.

</details>
