# Efficient Memory Management for Large Language Model Serving with PagedAttention

**Woosuk Kwon et al. (Kwon, Li, Zhuang, Sheng, Zheng, Yu, Gonzalez, Zhang, Stoica), SOSP 2023** · [arXiv 2309.06180](https://arxiv.org/abs/2309.06180) · Week [w23](../weeks/w23/README.md) · Exercises: `weeks/w23/exercises.py` #6 (`PagedBlockManager`) and #7 (`paged_attention_decode`)

> **Why it matters:** the KV cache, not compute, limits how many requests a GPU can batch. This paper stores the cache in fixed-size pages, as an operating system stores memory, which nearly eliminates waste, makes sharing between sequences cheap, and gave us vLLM.

## Reading map (~1.5 h)

Section numbers and titles are copied from the paper (arXiv v1). Equations (1)–(4) are numbered in the paper.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Read | The problem in one figure: Fig. 1 (memory layout of a 13B model on an A100) and Fig. 2 (how much KV memory existing systems actually use) |
| §2 Background: 2.1 Transformer-Based Large Language Models; 2.2 LLM Service & Autoregressive Generation; 2.3 Batching Techniques for LLMs | Skim | Eqs. (1)–(3), prefill vs decode, and iteration-level batching (Orca). Notes §1 and §3 cover this |
| §3 Memory Challenges in LLM Serving; 3.1 Memory Management in Existing Systems | Read | Fig. 3: the three kinds of waste (reserved slots, internal and external fragmentation) |
| §4 Method: 4.1 PagedAttention | Read | Eq. (4) and Fig. 5: attention computed block by block through a block table |
| 4.2 KV Cache Manager; 4.3 Decoding with PagedAttention and vLLM | Read closely | Figs. 6–7: logical vs physical blocks, allocation on demand. This is Exercise 6 |
| 4.4 Application to Other Decoding Scenarios | Read | Parallel sampling and beam search with reference counts and copy-on-write (Figs. 8–9); shared prefixes (Fig. 10) |
| 4.5 Scheduling and Preemption | Read | FCFS, all-or-nothing eviction of a sequence group, swapping vs recomputation. Compare with the vLLM v1 scheduler you read this week |
| 4.6 Distributed Execution | Skim | Tensor parallelism with one shared block table |
| §5 Implementation: 5.1 Kernel-level Optimization; 5.2 Supporting Various Decoding Algorithms | Skim | Fused reshape-and-write, block read plus attention, and block copy kernels; the fork/append/free interface (the same three calls as Exercise 6) |
| §6 Evaluation: 6.1 Experimental Setup; 6.2 Basic Sampling; 6.3 Parallel Sampling and Beam Search; 6.4 Shared prefix; 6.5 Chatbot | Read 6.1–6.3, skim 6.4–6.5 | Normalized latency vs request rate (Fig. 12) is the same frontier you plot in the build |
| §7 Ablation Studies: 7.1 Kernel Microbenchmark; 7.2 Impact of Block Size; 7.3 Comparing Recomputation and Swapping | Read | Fig. 18a: the kernel's extra cost; Fig. 18b: how block size trades kernel efficiency against waste; Fig. 19: when recomputation beats swapping |
| §8 Discussion; §9 Related Work; §10 Conclusion | Skim | Why paging pays off for LLM serving (allocation is dynamic, throughput is memory-bound) but not for DNN training (static shapes) or compute-bound serving of other models |

## The key idea in plain English

A request's KV cache grows one token at a time, and nobody knows in advance how long it will get. Older systems reserved one contiguous chunk per request sized for the longest possible output, so most of the chunk sat empty. PagedAttention cuts the cache into blocks of, say, 16 tokens and keeps a small *block table* per sequence that maps its logical blocks to physical blocks anywhere in a shared pool. The analogy is exact: blocks are pages, block tables are page tables, sequences are processes. A new block is allocated only when the last one fills, so each sequence wastes at most one partial block. Because a table is just a list of block ids, two sequences can point at the same physical block; a reference count says how many do, and the first writer into a shared block gets a private copy (copy-on-write).

## Key equations

The model factorizes the sequence probability and computes attention for token $i$ over all earlier tokens:
$$P(x) = P(x_1)\cdot P(x_2 \mid x_1)\cdots P(x_n \mid x_1, \ldots, x_{n-1}) \tag{1}$$
$$q_i = W_q x_i,\quad k_i = W_k x_i,\quad v_i = W_v x_i \tag{2}$$
$$a_{ij} = \frac{\exp(q_i^\top k_j/\sqrt d)}{\sum_{t=1}^{i}\exp(q_i^\top k_t/\sqrt d)},\qquad o_i = \sum_{j=1}^{i} a_{ij} v_j \tag{3}$$
where $x_i$ is the hidden state of token $i$, $W_q, W_k, W_v$ the projections, $d$ the head size and $o_i$ the attention output. (The text in §2.1 and §4.1 refers to this as "Eq. 4"; it means Eq. 3.)

With block size $B$, let $K_j = (k_{(j-1)B+1}, \ldots, k_{jB})$ and $V_j$ be the keys and values of block $j$. Attention becomes a sum over the $\lceil i/B\rceil$ blocks the query can see:
$$A_{ij} = \frac{\exp(q_i^\top K_j/\sqrt d)}{\sum_{t=1}^{\lceil i/B\rceil}\exp(q_i^\top K_t \mathbf 1/\sqrt d)},\qquad o_i = \sum_{j=1}^{\lceil i/B\rceil} V_j A_{ij}^\top \tag{4}$$
where $A_{ij} = (a_{i,(j-1)B+1}, \ldots, a_{i,jB})$ is the row of attention weights on block $j$ and $\mathbf 1$ is the all-ones vector, which sums the scores inside a block. Nothing about the math changes; only where each $K_j$ is fetched from does.

**Worked example.** Block size 4, a sequence with block table $T = [7, 2, 9]$ and 10 tokens. Token 9 is in logical block $\lfloor 9/4\rfloor = 2$ at offset 1, so it lives in physical slot $9 \cdot 4 + 1 = 37$. The sequence holds 12 slots for 10 tokens, wasting 2, where a 2,048-token reservation would waste 2,038 (the paper's Fig. 3 shows exactly that case). Appending token 10 goes to slot $9 \cdot 4 + 2 = 38$; token 12 needs a fourth block.

## What to notice in the results

- **Fig. 2:** existing systems use only 20.4–38.2% of the KV memory for actual token states; vLLM uses 96.3%. More resident tokens mean bigger batches, which is where the abstract's 2–4× throughput gain at the same latency over FasterTransformer and Orca comes from.
- **Fig. 12** plots normalized latency against request rate: each system's curve stays flat and then shoots up at its saturation rate. vLLM's knee is further right: on ShareGPT it sustains 1.7–2.7× the request rate of Orca (Oracle) (§6.2). Your build's frontier is this figure for four configurations of one engine.
- **§6.3:** sharing saves 6.1–9.8% of blocks for parallel sampling and 37.6–55.2% for beam search on Alpaca traces (16.2–30.5% and 44.3–66.3% on ShareGPT). Beam search gains most because beams share long histories.
- **Fig. 18a:** the paged kernel's attention is 20–26% slower than FasterTransformer's contiguous kernel, because of the block-table lookups and branching; the end-to-end gain dwarfs it.
- **Fig. 18b (§7.2):** block sizes 16–128 work best on ShareGPT, but on Alpaca, whose sequences are short, blocks above 32 hurt; 16 is the default.
- **Fig. 19 (§7.3):** swapping is slow with small blocks, which mean many small PCIe transfers, while recomputation costs the same at any block size; for blocks of 16–64 the two perform alike end to end.

## 🏢 Internal pairing

[*Knowledge Sharing: Paged Tensor*](https://broadcast.amazon.com/videos/1228270) (Broadcast) 🏢: an internal talk that starts from how CPUs and GPUs already implement virtual memory, shows that PagedAttention re-creates it in software with block tables, and then presents a prototype that pushes the paging down a layer. It reserves one huge virtually contiguous KV tensor and backs it with physical pages through CUDA's virtual-memory API as sequences grow, so unmodified attention kernels can run on it. The hard part is granularity: GPU pages are 2 MB, while one token's keys and values in one layer take a few KB. This is the same idea as vAttention below. Broadcast shows no duration; the transcript is about 11,700 words, so expect roughly 80 minutes. Watch it after §4.

## Since then (as of December 2026)

- **vAttention** (Prabhu et al., [arXiv 2405.04437](https://arxiv.org/abs/2405.04437)) keeps each KV cache *virtually* contiguous and uses CUDA virtual-memory APIs to back it with physical pages on demand, so unmodified attention kernels work without block tables.
- **SGLang's RadixAttention** (Zheng et al., [arXiv 2312.07104](https://arxiv.org/abs/2312.07104)) extends sharing across requests: cached prefixes live in a radix tree and new requests reuse the longest match. vLLM's automatic prefix caching does the same with chained block hashes (this week's D2 and code reading).
- In vLLM itself, paged KV became the standard layout that the FlashAttention and FlashInfer backends read through block tables. v0.34 (2026-11-16) made 64 the default block size (`--block-size 16` restores the old one) and turned on an extensible KV cache, sized from the memory actually free after warm-up; v0.32 (2026-10-18) extended NVFP4 KV caches to more GPU generations. See the week's 🆕 section.

## Questions

1. Name the three kinds of KV-cache waste in Fig. 3, and say which ones paging removes.
2. With block size $b$, what is the worst-case number of wasted slots per sequence, and why does a smaller $b$ not simply win?
3. A request forks into 4 parallel samples after a 1,000-token prompt, with $b = 16$. How many physical blocks hold the prompt, and what happens when each sample writes its first new token?
4. Why does vLLM preempt whole sequence groups and recompute them, rather than evicting individual blocks as an OS evicts pages?
5. Eq. (4) and Eq. (3) give the same output. What, then, does the PagedAttention kernel cost, and where does the paper measure it?

<details><summary>Answers</summary>

1. **Reserved** slots (held for tokens not generated yet), **internal fragmentation** (slots reserved up to the maximum length that the sequence never reaches) and **external fragmentation** (gaps between per-request chunks left by the allocator). Allocating fixed-size blocks on demand removes external fragmentation entirely and limits the other two to the unfilled part of the last block.
2. At most $b - 1$ slots, in the last block. Smaller blocks waste less, but each block is a separate memory read with its own table lookup, so the kernel reads shorter contiguous runs and parallelizes worse; §7.2 (Fig. 18b) picks 16 as large enough for the GPU and small enough to keep waste low, and vLLM v0.34 moved the default to 64.
3. $\lceil 1000/16\rceil = 63$ blocks, stored once and referenced 4 times. The last block is partly full (1,000 = 62 × 16 + 8) and shared, so each sample's first write triggers copy-on-write: the sample gets a fresh block holding a copy of those 8 tokens' KV and writes into it. The 62 full blocks stay shared for the rest of the generation.
4. A sequence needs *all* of its blocks at every step (attention reads the whole history), so evicting some blocks of a running sequence frees memory without letting it progress. Evicting a whole group (§4.5) makes the decision simple, and recomputing its KV with one prefill pass is fast because prefill is compute-efficient, and with small blocks it beats swapping them over PCIe as many small transfers (§7.3).
5. Indirection: each block's address comes from the table, so reads are less contiguous, and the kernel needs extra index arithmetic and branches. §7.1 (Fig. 18a) measures 20–26% higher attention latency than FasterTransformer's kernel; because attention is only part of each step and batches get much larger, end-to-end throughput still rises 2–4×.

</details>
