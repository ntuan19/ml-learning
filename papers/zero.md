# ZeRO: Memory Optimizations Toward Training Trillion Parameter Models

**Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, Yuxiong He · SC20 (arXiv 2019)** · [arXiv 1910.02054](https://arxiv.org/abs/1910.02054) · Week [w10](../weeks/w10/README.md) · Exercise: `weeks/w10/exercises.py` #10 (ZeRO-1 AdamW), with #2 for the memory and communication accounting

> **Why it matters:** it showed that data parallelism wastes most of its memory on identical copies of optimizer state, and that sharding it costs no extra communication. ZeRO stages 1–3 (and FSDP, which is stage 3) are how almost every large model is trained today.

## Reading map (~45 min)

Section numbers and titles are copied from the paper (arXiv v3, 13 May 2020). The paper has no numbered equations, so the equations below are tagged by section.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Extended Introduction | Read | The three stages in one page, and Fig. 1 |
| §2 Related Work | Skip | Background on model and pipeline parallelism, offload and optimizers |
| §3.1 Model States: Optimizer States, Gradients and Parameters | Read | Where 16 bytes per parameter come from ($K = 12$) |
| §3.2 Residual Memory Consumption | Skim | Activations, temporary buffers and fragmentation |
| §4 ZeRO: Insights and Overview | Skim | The design principles behind ZeRO-DP (§4.1) and ZeRO-R (§4.2) |
| §5.1–5.3 $P_{os}$, $P_g$, $P_p$ | Read | The three partitionings, with Table 1 |
| §5.4 Implication on Model Size | Skim | Table 2: the largest model that fits |
| §6 Deep Dive into ZeRO-R | Skim | §6.1 partitioned activation checkpointing, §6.2 constant-size buffers, §6.3 defragmentation |
| §7 Communication Analysis of ZeRO-DP | Read | §7.1 and §7.2: why stages 1–2 cost $2\Psi$ and stage 3 costs $3\Psi$ |
| §8 Communication Analysis of ZeRO-R | Skip | |
| §9 Step Towards 1 Trillion Parameters | Skim | The arithmetic for a 1T model on 1,024 GPUs |
| §10 Implementation and Evaluation | Skim | Fig. 2 (speedup), Fig. 3 (super-linear scaling), §10.6 Turing-NLG |
| §11 Concluding Remarks | Skip | |
| Fig. 1 and Table 1 | Study | The per-GPU memory of each stage; Exercise 2 reproduces both |

## The key idea in plain English

In data parallelism every GPU holds the same parameters, the same gradients and the same Adam state. All of that redundancy is memory you paid for and can't use. ZeRO gives each of the $N_d$ GPUs one slice of the optimizer state (stage 1), then of the gradients too (stage 2), then of the parameters (stage 3). Each GPU updates only its slice, and collectives move what's missing just in time. The insight that makes stages 1 and 2 free: an all-reduce is already a reduce-scatter followed by an all-gather, so if each GPU only *needs* the reduced gradient for its own slice, you stop after the reduce-scatter, update the slice, and the all-gather moves updated parameters instead of gradients. Same bytes, a fraction of the memory. The analogy: a study group that splits a textbook's chapters instead of everyone buying the whole book, and photocopies the chapter a person needs right before they need it.

## Key equations

Model-state bytes per GPU for $\Psi$ parameters, $N_d$ data-parallel ranks and $K$ bytes of optimizer state per parameter ($K = 12$ for mixed-precision Adam: fp32 parameters, momentum and variance):

$$M_{\text{DP}} = (2 + 2 + K)\,\Psi = 16\Psi\tag{§3.1}$$

$$M_{P_{os}} = 2\Psi + 2\Psi + \frac{K\Psi}{N_d}\tag{§5.1}$$

$$M_{P_{os+g}} = 2\Psi + \frac{(2 + K)\Psi}{N_d}\tag{§5.2}$$

$$M_{P_{os+g+p}} = \frac{(2 + 2 + K)\Psi}{N_d}\tag{§5.3}$$

Communication per step, in elements each rank sends (the paper rounds the ring factor $(N_d - 1)/N_d$ to 1):

$$V_{\text{DP}} = V_{P_{os}} = V_{P_{os+g}} = \underbrace{\Psi}_{\text{reduce-scatter}} + \underbrace{\Psi}_{\text{all-gather}} = 2\Psi,\qquad V_{P_{os+g+p}} = 3\Psi\tag{§7}$$

where the extra $\Psi$ in stage 3 is the parameter all-gather repeated for the backward pass.

**Worked example (Fig. 1).** $\Psi = 7.5$B, $N_d = 64$, $K = 12$: DP needs $16 \times 7.5 = 120$ GB per GPU. $P_{os}$ needs $30 + 90/64 = 31.4$ GB, $P_{os+g}$ needs $15 + 105/64 = 16.6$ GB, and $P_{os+g+p}$ needs $120/64 = 1.9$ GB. Exercise 2 checks every 7.5B cell of Table 1 to the paper's printed precision.

## What to notice in the results

- **Fig. 1 and Table 1:** stage 1 alone gives almost 4× (the optimizer state is 12 of the 16 bytes), stage 2 almost 8×, and stage 3 scales with $N_d$. Read Table 1 down a column to see that stages 1–2 flatten out (the unsharded $4\Psi$ or $2\Psi$ remains) while stage 3 keeps falling.
- **Fig. 2:** ZeRO-100B ($P_{os+g}$ plus ZeRO-R, combined with model parallelism inside a node) runs models up to 170B parameters efficiently, while Megatron-LM alone stops scaling efficiently beyond 40B, where its model parallelism has to cross nodes. At 100B parameters on 400 V100s it sustains over 15 PFLOPS, more than 10× the baseline's throughput.
- **Fig. 3:** super-linear scaling from 64 to 400 GPUs on a 60B model. More GPUs means less memory per GPU, so each GPU fits a larger batch and runs more efficiently. Note that this is a memory effect, not a communication miracle.
- **§10.6:** ZeRO trained Turing-NLG (17B), then the largest published language model.

## 🏢 Internal pairing

[Tutorial: Large Language Model Training](https://broadcast.amazon.com/videos/414654) 🏢 (Broadcast, an internal machine-learning conference tutorial from 2021). The transcript runs about 18,800 words, roughly two hours; the parallelism section in about the first third (around 40 minutes) explains ZeRO's partitioning of optimizer state, gradients and parameters with the same per-GPU picture as Fig. 1, then tensor and pipeline parallelism. The rest covers the team's cluster setup, a hands-on code walkthrough, training tips and tokenizers. No dedicated ZeRO reading-group recording was found (searched 2026-12-08); the segment timing is estimated from the transcript, since Broadcast showed no timestamps.

## Since then (as of December 2026)

- **ZeRO-Offload, ZeRO-Infinity and ZeRO++** in [DeepSpeed](https://github.com/deepspeedai/DeepSpeed) extend the idea to CPU and NVMe memory and to quantized, hierarchical collectives; the v0.20 series is current (v0.20.0 to v0.20.2, all released in November 2026).
- **PyTorch FSDP** (Zhao et al. 2023, [2304.11277](https://arxiv.org/abs/2304.11277)) brought stage 3 into PyTorch; FSDP2 (`fully_shard`) is the current API, and PyTorch 2.15 adds manual backward finalization for it.
- **`torch.distributed.optim.ZeroRedundancyOptimizer`** implements a stage-1 variant that shards whole parameters and broadcasts them (this week's code reading).
- **The Endgame of FSDP Communication** ([2610.38228](https://arxiv.org/abs/2610.38228), Oct 2026) measures what's left to optimize: layout conversions around the collectives and interference between communication kernels and GEMMs.
- **HF Ultra-Scale Playbook** ([2025](https://huggingface.co/spaces/nanotron/ultrascale-playbook)) has the clearest modern walk-through of ZeRO-1/2/3 and how they combine with tensor, pipeline and context parallelism.

## Questions

1. Where do the 16 bytes per parameter come from, and which part does stage 1 shard?
2. Why do stages 1 and 2 have the same communication volume as plain data parallelism?
3. Why does stage 3 cost $3\Psi$, and when is the extra $\Psi$ worth paying?
4. Table 1 shows $P_{os}$ barely improving from $N_d = 64$ to $N_d = 1024$. Why?
5. What explains the super-linear scaling in Fig. 3?

<details><summary>Answers</summary>

1. fp16 parameters (2 bytes), fp16 gradients (2), and $K = 12$ bytes of fp32 optimizer state: a primary copy of the parameters, the momentum and the variance (4 each). Stage 1 shards the 12.
2. An all-reduce is a reduce-scatter plus an all-gather, $\Psi + \Psi$. With sharded optimizer state each rank needs the averaged gradient only for its slice, so the reduce-scatter suffices; after the update, an all-gather of the *parameters* replaces the all-gather of the gradients. Same volume, different payload.
3. With parameters sharded, each layer's parameters must be all-gathered before its forward and again before its backward (they're freed in between), plus the gradient reduce-scatter: $3\Psi$. It's worth it when the model states don't fit even with stage 2, or when the freed memory buys a larger micro-batch that raises throughput more than the 50% extra communication costs, as long as prefetching hides the gathers behind compute.
4. $P_{os}$ leaves $4\Psi$ unsharded (fp16 parameters and gradients): 30 GB for 7.5B. Only the $12\Psi/N_d$ term shrinks, from 1.4 GB to 0.09 GB.
5. Sharding frees memory as $N_d$ grows, so each GPU can run a larger batch, which raises per-GPU efficiency (larger matmuls, better amortized communication). Total throughput then grows faster than the GPU count. It's a memory effect.

</details>
