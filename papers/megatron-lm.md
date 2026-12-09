# Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism

**Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper and Bryan Catanzaro (NVIDIA), arXiv preprint 2019** · [arXiv:1909.08053](https://arxiv.org/abs/1909.08053) (v4, March 2020) · Week [h8](../weeks/h8/README.md) · Exercises: `weeks/h8/exercises.py` #9 (`tp_mlp_forward`, `tp_mlp_backward`) and #10 (`vocab_parallel_cross_entropy`)

> **Why it matters:** This paper shows how to split every matrix multiply of a transformer across GPUs with a handful of all-reduces and no compiler, just by choosing which dimension to cut. Nearly every large training and serving stack in 2026 still uses its column-then-row split, under the name tensor parallelism.

## Reading map (~1 h)

Section numbers and titles are copied from the paper (arXiv v4). Equations (1)–(3) are numbered in the paper. Later results are tables and figures.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Skim | The headline: 8.3B parameters on 512 GPUs, 15.1 PFLOP/s, 76% scaling efficiency |
| §2 Background and Challenges (§2.1 Neural Language Model Pretraining, §2.2 Transformer Language Models and Multi-Head Attention, §2.3 Data and Model Parallelism in Deep Learning) | Skim §2.1–2.2, read §2.3 | §2.3 sets pipeline (GPipe) and mesh approaches against "intra-layer" parallelism |
| §3 Model Parallel Transformers | **Read with a pen** | Eqs. (1)–(3), Fig. 3 (MLP and attention blocks), Code 1 (the f operator), Fig. 4 (four communication ops per layer), the vocabulary-parallel embedding and fused cross-entropy |
| §4 Setup (§4.1 Training Dataset, §4.2 Training Optimization and Hyperparameters) | Skip | Data cleaning and hyperparameters |
| §5 Experiments: §5.1 Scaling Analysis, §5.1.1 Model and Data Parallelism | Read | Table 1 (configurations, head size fixed at 96), Fig. 1 and Fig. 5 (weak scaling) |
| §5.2 Language Modeling Results Using GPT-2, §5.3 Bi-directional Transformer Results Using BERT | Skim | Fig. 7: rearranging layer norm and the residual connection is what lets BERT-style models grow beyond BERT-Large |
| §6 Conclusion and Future Work | Skim | They name pipeline parallelism and larger models as next steps; that became Narayanan et al. 2021 |
| Appendix B Model Parallel Supplementary Material (B.1 Hybrid Model and Data Parallelism, B.2 Model Parallel Random Number Generation) | Read | Fig. 8: how GPUs are grouped; why dropout outside the parallel region must use the same seed on every rank, and inside it a different one |
| Appendix D Further Scaling Analysis (D.1 Attention Heads and Scaling, D.2 Strong Scaling) | Read | Tables 7 and 8: what limits scaling |
| Appendices A, C, E | Skip | Fine-tuning hyperparameters, text samples, evaluation details |

## The key idea in plain English

A matrix multiply can be split along either of its dimensions, and the choice decides when the GPUs must talk. Split the first MLP weight by columns, so that each GPU produces complete hidden units and can apply the nonlinear GeLU on its own. Then split the second weight by rows, so that each GPU's output is a partial sum. One all-reduce adds the partial sums. Attention gets the same treatment by giving each GPU whole heads. So a transformer layer costs two all-reduces in the forward pass and two in the backward pass, no matter how many GPUs share it. It is like two cooks preparing different courses of a meal and meeting only to plate it, instead of passing every ingredient back and forth.

## Key equations

$$Y = \mathrm{GeLU}(XA) \tag{1}$$

The first half of the MLP: X is the (b·s) × h input, A the h × 4h weight.

$$Y = \mathrm{GeLU}(X_1A_1 + X_2A_2) \tag{2}$$

Splitting A by rows (and X by columns) needs a sum *before* the GeLU, because $\mathrm{GeLU}(u+v) \ne \mathrm{GeLU}(u) + \mathrm{GeLU}(v)$. That is a synchronization point.

$$[Y_1, Y_2] = [\mathrm{GeLU}(XA_1), \mathrm{GeLU}(XA_2)] \tag{3}$$

Splitting A by columns, $A = [A_1, A_2]$, removes it. Then $Z = Y_1B_1 + Y_2B_2$ with B split by rows needs one all-reduce, the operator **g**. The input side uses **f**, the identity in forward and an all-reduce in backward, because the gradient for the shared X is the sum of every rank's $dZ_iA_i^\top$. Fig. 3 draws f and g as *conjugates*.

**Shape walk-through** (t = 2, h = 4, so A is 4 × 16): rank r holds $A_r$ of shape 4 × 8 and $B_r$ of shape 8 × 4, and computes $\mathrm{GeLU}(XA_r)B_r$ of shape (b·s) × 4, a partial sum. After g, every rank holds Z. Exercise 9 checks this against a dense MLP in float64, gradients included.

**The fused loss (§3).** The output embedding is split by vocabulary columns. Instead of all-gathering the b × s × v logits, each rank computes its share of the softmax denominator and of the target logit. Only scalars per token are all-reduced, b × s numbers instead of b × s × v. Exercise 10 sends three per token: a max for stability, the target logit and the exp-sum.

## What to notice in the results

- **Fig. 5 and §5.1.1.** Weak scaling: model size grows with the GPU count, 1.2B on 1 GPU up to 8.3B on 8 GPUs. Model parallelism alone keeps 77% efficiency at 8 GPUs, and model + data parallelism on 512 GPUs keeps 74%. The baseline is 39 TFLOP/s on one V100, 30% of peak. Efficiency is relative to that baseline, not to peak.
- **Table 1.** Hidden size per head is held at 96 and the vocabulary is padded to 51,200 (divisible by 128 × 8) so every split stays even and the GEMMs stay efficient.
- **Table 7 (D.1).** More heads at fixed hidden size means smaller per-head GEMMs, and scaling efficiency falls from 82% (16 heads) to 77% (32).
- **Table 8 (D.2).** Strong scaling of the 1.2B model: 2.98× speedup on 8 GPUs. The per-GPU GEMMs shrink until communication dominates, which is why TP is kept inside the NVLink domain.
- **Fig. 7 and §5.3.** For BERT, the original order of layer normalization and residual connection degrades as the model grows. Rearranging them (Fig. 7) is what lets the 3.9B BERT-style model keep improving. It is a side result, but the lesson that norm placement decides whether depth trains stuck.

## 🏢 Internal pairing

[Broadcast: *Distributed Training for Large Scale Language Model*](https://broadcast.amazon.com/videos/490484) 🏢 (needs VPN/Midway). A reading-group-style walk through data, tensor and pipeline parallelism and ZeRO, ending with the Megatron-LM 3D-parallelism takeaways. The page shows no running time; the transcript suggests about 40 minutes (estimated, checked 2026-12-08). Watch it after §3 and compare its tensor-parallel diagram with Fig. 3.

## Since then (as of December 2026)

- **Pipeline + tensor + data ("PTD-P").** Narayanan et al. 2021, [arXiv:2104.04473](https://arxiv.org/abs/2104.04473), add interleaved 1F1B pipelines across servers and the scatter/gather trick. They train 1T parameters at 502 PFLOP/s on 3,072 A100s and give the rule "TP inside a server, PP across servers". Week H8's skim card.
- **Sequence parallelism and selective recomputation.** Korthikanti et al. 2022, [arXiv:2205.05198](https://arxiv.org/abs/2205.05198), split the layer norms and dropouts that Megatron left replicated along the sequence dimension, turning each all-reduce into a reduce-scatter plus an all-gather. They also recompute only the attention scores. Activation memory falls by t, then by another ~3× (Exercise 3).
- **Sharded data parallelism** (ZeRO, FSDP; Week 10) became the default way to fit optimizer state, usually combined with TP rather than replacing it.
- **Megatron Core 0.20** ([release notes, October 2026](https://github.com/NVIDIA/Megatron-LM/releases/tag/core_v0.20.0)) ships Megatron-FSDP v2 and *Generalized Tensor Parallelism*. The GTP paper (Fan, Narayanan et al., [arXiv:2611.32057](https://arxiv.org/abs/2611.32057), November 2026) treats DP, TP, SP, CP and FSDP as special cases of one sharding scheme and reports 98% weak scaling on 12,288 GB300 GPUs.
- **Serving.** vLLM, SGLang and TensorRT-LLM all use Megatron-style TP inside a node. At decode batch sizes the all-reduce latency floor, not bandwidth, limits it (notes §8).

## Questions

1. Why does splitting A by rows (eq. 2) force a synchronization before the GeLU, and why does the column split (eq. 3) not?
2. Write the backward pass of the parallel MLP. Which gradient needs communication, and which operator (f or g) performs it?
3. A self-attention layer has 32 heads and t = 8. What does each rank hold of $W_Q$, $W_K$, $W_V$ and $W_O$, and how many all-reduces does the layer need in forward?
4. With b = 8, s = 1024 and v = 51,200, how many numbers does the fused cross-entropy save per step compared with all-gathering the logits?
5. Appendix B.2: why must dropout *outside* the tensor-parallel regions use the same random seed on every rank, while dropout *inside* them uses different seeds?

<details><summary>Answers</summary>

1. With the row split, each rank holds a partial pre-activation $X_iA_i$. The true pre-activation is their sum, and GeLU of a sum is not the sum of GeLUs, so the ranks must all-reduce first. With the column split, each rank holds complete pre-activations for its own hidden units, so GeLU applies locally.
2. $dB_i = Y_i^\top dZ$, $dY_i = dZ\,B_i^\top$, $d(XA_i) = dY_i \odot \mathrm{GeLU}'(XA_i)$, $dA_i = X^\top d(XA_i)$, $dX = \sum_i d(XA_i)A_i^\top$. Only dX needs communication, an all-reduce, performed by f in backward. g's backward is the identity because dZ is already replicated.
3. Each rank holds 4 heads: the matching 1/8 of the columns of $W_Q$, $W_K$ and $W_V$, and the matching 1/8 of the rows of $W_O$. The layer needs one all-reduce in forward, after the output projection, and one in backward, at the input.
4. The logits are b·s·v = 8 · 1024 · 51,200 ≈ 419M numbers. The fused loss communicates a few per token, b·s = 8,192 (three per token in Exercise 10), a reduction of about four orders of magnitude.
5. Outside the parallel regions (the dropout before each residual connection) every rank holds the same replicated activations, so the masks must be identical or the copies diverge. Megatron seeds every rank's generator identically at the start. Inside a parallel region each rank works on different heads or columns, and identical masks would correlate the dropout across what is logically one big layer. So Megatron keeps a second generator, seeded uniquely per model-parallel rank, for those regions.

</details>
