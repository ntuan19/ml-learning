# Week H8 · Multi-chip and efficient ML

> **Hardware track** · ~40 h · [← Week H7](../h7/README.md) · Last week of the course · 📝 [Hardware exam](../../exams/hw/exam.md) on Sunday
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/h8`

> 💡 **Big idea:** A model too big or too slow for one chip gets split across many, and from then on the chips' conversations, not their arithmetic, decide the speed. A few collectives (all-reduce, reduce-scatter, all-gather) and one cost model, α per message plus β per byte, explain data, tensor and pipeline parallelism, and tell you where each one must live: tensor parallelism inside a node, pipelines across nodes. It is like a kitchen brigade: adding cooks helps only if the hand-offs are few and fast. The other way out is to make the model itself smaller with pruning, 2:4 sparsity and distillation, so it needs fewer chips to begin with.

🎯 **By Sunday you can:**
1. Derive the α–β cost of ring, halving-doubling and two-level all-reduce, and show that a 1 GB all-reduce on 8 H100s needs 3.89 ms of link time (Exercises 1, 7).
2. Implement a bandwidth-optimal ring all-reduce over gloo on 4 processes that sends exactly 2(p−1)/p of the data, beats the naive ring by at least 1.25× at 16 MB, fuses 256 small tensors at least 5× faster, and fits α and β to your timings (`build/evaluate.py` PASS).
3. Derive and implement Megatron's tensor-parallel MLP, forward and backward, and vocabulary-parallel cross-entropy that communicates 3 numbers per token, matching dense PyTorch to 1e-12 and 1e-5 (Exercises 9, 10).
4. Compute activation memory under tensor, sequence and pipeline parallelism (for example 342 MiB per GPT-3 layer at TP=8 with SP) and the pipeline bubble (p−1)/m, and simulate GPipe and 1F1B schedules (Exercises 3, 8).
5. Choose a tensor-parallel layout for Llama-3-70B decode on H100 and Trn2 under a 30 ms per-token SLO, accounting for KV replication and the all-reduce latency floor, and defend it in a design doc (Exercise 6; build Part C).
6. Prune to 2:4 with a compressed format, keep the mask through fine-tuning, and distill with the T² factor (Exercises 4, 5; MIT 6.5940 Lab 2; D2).

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 Neuron Distributed time-box or its free alternative) | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build + 📝 exam (MIT 6.5940 Lab 2 4 h, build 8 h, Hardware exam 3 h) | 15 |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

The 3-hour Hardware exam comes out of build time, so the build is 8 h instead of the usual 11. The Ultra-Scale Playbook's full lecture and DLSys HW4 moved to 🔥 Stretch to make room.

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [MIT 6.5940 *TinyML and Efficient Deep Learning Computing*, Fall 2026](https://hanlab.mit.edu/courses/2026-fall-65940) (Song Han) 🆓 | [Lecture 19: Distributed Training (Part I)](https://www.youtube.com/watch?v=pU6l6sDQ_SA) (53 min): data parallelism, communication primitives, ZeRO and FSDP, pipeline, tensor and sequence parallelism | 1 |
| ⭐ | MIT 6.5940, same course | [Lecture 22: Distributed Training (Part II)](https://www.youtube.com/watch?v=W0acduQHHjY) (60 min; the recording the course page links is titled "Lecture 19 - Distributed-Training (Part II)" from an earlier numbering): hybrid parallelism and auto-parallelization, the bandwidth and latency bottlenecks, gradient compression, delayed gradient updates | 1 |
| ⭐ | [GPU MODE Lecture 17: GPU Collective Communication (NCCL)](https://www.youtube.com/watch?v=T22e3fgit-A) (Dan Johnson) 🆓 | all 60 min: how PyTorch DDP reaches `ncclAllReduce`, communicators, the ring (reduce-scatter + all-gather) step by step, tree all-reduce, and NCCL's Simple, LL and LL128 protocols | 1 |
| | MIT 6.5940 | [Lecture 3: Pruning and Sparsity (Part I)](https://www.youtube.com/watch?v=47nNIPj3B98) (42 min) and [Lecture 4: Pruning and Sparsity (Part II)](https://www.youtube.com/watch?v=y-WU7PVj0cg) (74 min): granularity, criteria, per-layer sensitivity, fine-tuning, and hardware for sparsity including NVIDIA's M:N tensor cores | 2 |
| | MIT 6.5940 | [Lecture 9: Knowledge Distillation](https://www.youtube.com/watch?v=JIPaWplqj_A) (59 min) | 1 |
| | [GPU MODE Lecture 11: Sparsity](https://www.youtube.com/watch?v=mGDnOLcfE8g) (Jesse Cai) 🆓 | all 57 min: sparsity in PyTorch: semi-structured (2:4) sparsity with cuSPARSELt, block sparsity, measured speedups, and composing sparsity with quantization | 1 |
| | [GPU MODE Lecture 113: Every Microsecond Matters](https://www.youtube.com/watch?v=J7-uvBSG7ho) 🆓 | all 58 min: *Achieving Near Speed-of-Light Latency in GPU Collectives* (the α of your model is where the engineering goes) | 1 |
| | 🏢 *Introduction to Neuron Distributed* (see [🏢 Internal](#-internal)). **Free alternative:** [GPU MODE Lecture 48: The Ultra Scale Playbook](https://www.youtube.com/watch?v=1E8GDR8QXKw) (Nouamane Tazi) from 1:32:11 to 2:33:23 (TP, CP, PP, EP: 61 min) | one or the other | 1 |

## 🎓 University assignment

**MIT 6.5940 Fall 2026, Lab 2: Pruning.** [Open in Colab](https://colab.research.google.com/drive/1-HEcO8qxlbOgccAg6TyuDTOqWt1Jx45W) (linked from the [course page](https://hanlab.mit.edu/courses/2026-fall-65940); released Oct 1, due Oct 15 for enrolled students). It has 11 questions worth 100 points, on Gemma-3-270M-it with WikiText-2:
- Q1: weight histograms.
- Q2–Q3: `fine_grained_prune`, with the built-in self-check `test_fine_grained_prune()`.
- Q4–Q5: sensitivity scan and exploration.
- Fine-tuning with the pruner's masks.
- Q6–Q7, Q9: the Wanda criterion.
- Q8: channel pruning (`get_magnitude_importance`).
- Q10–Q11: latency against MACs.

The course has no public autograder; the notebook's self-check cells and its perplexity numbers are your tests.

```text
1. Open the Colab link, then File > Save a copy in Drive.
2. Runtime > Change runtime type > T4 GPU (free tier is enough).
3. Gemma is a gated model: accept its license on Hugging Face, create a read token,
   and add it as HF_TOKEN under Colab's Secrets (key icon). The first cell reads it.
4. Run the setup cells, then work the questions in order. Every `test_...()` cell must pass,
   and your perplexities must be in the ranges the notebook states.
```

Do Q1–Q3 on Friday (1 h) and Q4–Q11 on Saturday (3 h). This week's exercises don't duplicate the lab: they cover 2:4 compression, mask maintenance under a stateful optimizer (D2) and distillation. Collaboration policy: 6.5940 labs are individual work; you may discuss approaches but must list collaborators. Don't publish your solutions.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 1.5 h |
| ⭐ | Shoeybi et al. 2019 (Megatron-LM), with the [paper guide](../../papers/megatron-lm.md) | see 📄 | 1 h |
| | Sergeev & Del Balso 2018 (Horovod), with the [paper guide](../../papers/horovod.md) | see 📄 | 0.5 h |
| | Narayanan et al. 2021 (PTD-P) | skim card in 📄 | 0.25 h |
| ⭐ | [*The Ultra-Scale Playbook*](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (Hugging Face, 2025) 🆓 | Tensor Parallelism (including Sequence parallelism), Context Parallelism, Pipeline Parallelism (AFAB, 1F1B, interleaving, zero bubble), Expert Parallelism, 5D Parallelism in a Nutshell, Finding the Best Training Configuration. Data Parallelism was Week 10 | 1 h |
| | [*How to Scale Your Model*](https://jax-ml.github.io/scaling-book/) (Austin et al., Google DeepMind, 2025) 🆓 | [ch. 12 How to Think About GPUs](https://jax-ml.github.io/scaling-book/gpus/): Networking, How Do Collectives Work on GPUs?, Rooflines for LLM Scaling on GPUs (deferred here from Week H1) | 0.75 h |
| | same book | [ch. 5 How to Parallelize a Transformer for Training](https://jax-ml.github.io/scaling-book/training/): Data Parallelism, FSDP, Tensor Parallelism, Combining FSDP and TP, Pipelining | 0.5 h |
| | same book | [ch. 3 Sharded Matrices and How to Multiply Them](https://jax-ml.github.io/scaling-book/sharding/): Partitioning Notation and Collective Operations, What Have We Learned? | 0.25 h |
| | same book | [ch. 7 All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/): Distributing Inference Over Multiple Accelerators | 0.25 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* (2019) | deep | [papers/megatron-lm.md](../../papers/megatron-lm.md) | `exercises.py` #9, #10 |
| Sergeev & Del Balso, *Horovod: fast and easy distributed deep learning in TensorFlow* (2018) | deep | [papers/horovod.md](../../papers/horovod.md) | `exercises.py` #2, #7; build Parts A–B |
| Narayanan et al., *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM* (2021) | skim | card below | `exercises.py` #8 |

**Skim card: Narayanan et al. 2021 (PTD-P)** · [arXiv:2104.04473](https://arxiv.org/abs/2104.04473)
- **What:** combines pipeline parallelism across servers, tensor parallelism inside them and data parallelism on top ("PTD-P"), with an interleaved 1F1B schedule.
- **Why:** Megatron's TP alone stops scaling at the node boundary. This is the recipe that trained models of hundreds of billions of parameters.
- **Key result:** a 1-trillion-parameter GPT at 502 PFLOP/s on 3,072 A100s, 52% of peak (§1, §5.1).
- **Look at:** §2.2 for the bubble (p−1)/m and the interleaved (1/v)(p−1)/m, Fig. 4 for the two 1F1B schedules, and the three takeaways in §3.
- **Questions:**
  1. Why must the number of microbatches be a multiple of p for the interleaved schedule, and what does interleaving cost?
  2. Takeaway #2 says to make t·p just large enough for the model to fit. Why not use more model parallelism and less data parallelism?

<details><summary>Skim-card answers</summary>

1. Megatron's interleaved schedule cycles through each device's v chunks in groups of p microbatches, so m must be a multiple of p. The bubble shrinks by v, but each microbatch now crosses v times as many stage boundaries, so point-to-point communication grows by v (§2.2.2).
2. Model parallelism adds communication on the critical path (TP all-reduces every layer; PP adds a bubble), and its GEMMs get smaller. Data parallelism's all-reduce happens once per step and overlaps with backward. So past the point where the model fits, DP scales more cheaply (§3.3).

</details>

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [Broadcast: *Introduction to Neuron Distributed*](https://broadcast.amazon.com/videos/821295) 🏢 | The Neuron SDK's distributed-training library: column- and row-parallel layers (Megatron's split, on Trainium) and ZeRO-1 optimizer sharding. The page shows no running time; the transcript suggests about an hour (estimated). Watch it after Wednesday's Megatron reading and map each layer it shows to Exercise 9 | 1 h time-box, counted in 📺 |
| [Broadcast: *Distributed Training for Large Scale Language Model*](https://broadcast.amazon.com/videos/490484) 🏢 | Pairing for the Megatron paper guide (about 40 min, estimated) | optional, inside 📖 |
| [Broadcast: *Distributed Training with Apache MXNet using Horovod*](https://broadcast.amazon.com/videos/124022) 🏢 | Pairing for the Horovod paper guide: parameter servers vs ring all-reduce, with a demo (about 65 min, estimated) | optional, inside 📖 |

MLU's course catalog (checked 2026-12-08) has no course on distributed training, pruning or distillation, so there is no MLU time-box this week. More internal talks are in 🔥 Stretch.

## 🔍 Code reading

**[NVIDIA Megatron-LM, `megatron/core/tensor_parallel/mappings.py`](https://github.com/NVIDIA/Megatron-LM/blob/f7aa73b2d9cdda75421be7067d221a5cb90e0f43/megatron/core/tensor_parallel/mappings.py#L205-L241)** (Megatron Core 0.20.1, commit `f7aa73b`). Read `_reduce` (lines 26–41), `_gather_along_last_dim` and `_reduce_scatter_along_last_dim` (88–119), the f and g classes (205–241) and `_GatherFromSequenceParallelRegion` (304–356). Then read the companion [`cross_entropy.py`](https://github.com/NVIDIA/Megatron-LM/blob/f7aa73b2d9cdda75421be7067d221a5cb90e0f43/megatron/core/tensor_parallel/cross_entropy.py#L119-L160), lines 17–80 and 119–160. This is the production version of your Exercises 9 and 10. Answer before checking [notes.md](notes.md#code-reading-answers):
1. Which class is Megatron's f and which is g? Why is each one's backward the other's forward?
2. `_reduce` calls `input_.contiguous()` and returns `input_`. What goes wrong, and only at TP > 1, if a caller ignores the return value?
3. Why does `_gather_along_last_dim` all-gather into the first dimension and then rearrange?
4. When does `_GatherFromSequenceParallelRegion.backward` reduce-scatter, and when does it only split? Relate it to Korthikanti et al.'s g operator.
5. Which three all-reduces does `_VocabParallelCrossEntropy.forward` make? Lines 42 and 62 work in place: when does that overwrite the caller's logits, and why does Megatron accept it?

## 🧪 Exercises

Run: `pytest weeks/h8 -q` (tests) · `python check.py weeks/h8` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `allreduce_time`, `hierarchical_allreduce_time` | `exercises.py` | α–β costs of ring, halving-doubling, doubling and two-level all-reduce (notes §2) |
| 2 | `fusion_buckets`, `fused_allreduce_time` | `exercises.py` | Horovod §7 tensor fusion: greedy buckets by bytes and dtype, one latency per bucket |
| 3 | `activation_memory_per_layer` | `exercises.py` | Korthikanti et al. 2022 Table 2: TP, SP, selective and full recomputation (§5) |
| 4 | `distillation_loss` | `exercises.py` | Hinton et al. 2015: forward KL at temperature T, the T² factor, a detached teacher (§10) |
| 5 | `nm_prune_mask`, `compress_nm`, `nm_sparse_linear` | `exercises.py` | 2:4 (and 4:8) masks, the values + 2-bit-index format of Mishra et al. 2021, a matmul without the dense weight (§9) |
| 6 | `tp_decode_step` | `exercises.py` | Decode roofline with TP: KV sharding then replication, two all-reduces per layer, the latency floor (§8) |
| 7 | `ring_allreduce_sim` | `exercises.py` | The ring, message by message: 2(p−1) steps, neighbors only, a log that replays to the answer (§2) |
| 8 | `pipeline_schedule`, `simulate_pipeline` | `exercises.py` | GPipe and 1F1B: makespan, bubble (p−1)/m, peak activations, deadlock detection (§6) |
| 9 | `shard_mlp`, `tp_mlp_forward`, `tp_mlp_backward` | `exercises.py` | Megatron eqs. (1)–(3): f and g, forward and hand-written backward, per rank (§4) |
| 10 | `vocab_parallel_cross_entropy` | `exercises.py` | Fused vocabulary-parallel loss and its local gradient, 3 numbers per token, stable at 1e4 (§4) |
| D1 | 🐛 Tensor-parallel attention matches at TP=1 but is O(1) off at TP=2; training from scratch still works | `debug_tp_attention.py` | find and fix the silent bug |
| D2 | 🐛 After fine-tuning, a 50%-pruned network reports 0% sparsity though every pruned gradient is zero | `debug_sparse_finetune.py` | find and fix the silent bug |

Exercises 9 and 10 are per-rank code: the tests run one thread per rank and hand your function an in-process `all_reduce`, so nothing opens a socket.

## 🛠 Build: a measured ring all-reduce, and a tensor-parallel serving design

Part A: write the bandwidth-optimal ring all-reduce from `isend`/`irecv` and run it on 4 local gloo processes next to the PyTorch tutorial's naive ring and gloo's own all-reduce. Part B: add Horovod-style tensor fusion and fit α and β to your timings. Part C: use your Exercise 6 planner to choose a TP layout for Llama-3-70B decode on H100 and Trn2 under a 30 ms per-token SLO, and write the design doc. **Target:** `python weeks/h8/build/evaluate.py` prints `build target: PASS`. That needs:
- exact sums and exactly 2(p−1)/p of the bytes sent, to neighbors only;
- ring ≤ 0.8 × naive and ≤ 2 × gloo at 16 MB;
- fusion ≥ 5× on 256 × 4 KB;
- your α–β fit within 2% of the relative least-squares fit;
- vendor specs within 2%, the largest feasible batch per layout, the best tokens/s per chip, and a complete `design.md`.

Calibrated on the reference Mac: ring/naive 0.34–0.35, fusion 47–56×. **Compute:** CPU only, 4 processes, about 1 GB of RAM, under a minute per run, $0. Loopback only. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (25 min):** vocabulary-parallel cross-entropy. Delete your `vocab_parallel_cross_entropy`, rewrite it from the blank function, then run `pytest weeks/h8 -k vocab_parallel`.
- **Timed coding (20 min):** the ring, step by step. Same drill with `ring_allreduce_sim`: `pytest weeks/h8 -k ring_allreduce_sim`.
- **System design (75 min, out loud or on paper):** *Plan the parallelism for training a 70B dense transformer on 1,024 H100s (128 nodes of 8) over 15T tokens at sequence length 4,096.* Rubric:
  - **requirements:** memory per GPU, global batch, a throughput goal;
  - **data:** tokens per step and per GPU;
  - **model:** parameter, optimizer and activation memory, with the formulas;
  - **training:** the TP/PP/DP layout and why, the microbatch count and bubble, recomputation and ZeRO stage;
  - **evaluation:** MFU and a step-time breakdown, scaling tests;
  - **serving:** how the checkpoint is resharded for inference;
  - **cost:** GPU-hours from 6ND at a stated MFU;
  - **risks:** stragglers, failures, stage imbalance, network contention.

  Spend the last 15 minutes checking yourself against the outline in [notes.md](notes.md#system-design-outline).

## 🆕 State of the art (December 2026)

- **Megatron Core 0.20 and Generalized Tensor Parallelism**: the October release ships Megatron-FSDP v2, Generalized Tensor Parallelism, DeepEP v2 and distributed Muon. The GTP paper (Fan, Narayanan et al.) treats DP, TP, SP, CP and FSDP as special cases of one sharding scheme. It reports 13.0 EFLOP/s on 12,288 GB300 GPUs at 98% weak scaling, and 1.27–1.31× over a tuned 3D layout. Your f/g operators are the base case of that generalization. Source: https://github.com/NVIDIA/Megatron-LM/releases/tag/core_v0.20.0 and https://arxiv.org/abs/2611.32057 (verified 2026-12-08)
- **PyTorch 2.15 distributed**: a rewritten NCCL backend is now the default, with a flight recorder that dumps on hangs (`nccl-legacy` remains for this release only; `nccl-lazy` gives independent point-to-point communicators). It also adds an experimental one-sided `torch.distributed._transport` with a NIXL backend, and `torch.distributed.pipelining.analyze_pipeline_activation_liveness` to compute the activation lifetimes your Exercise 8 counts. Source: https://github.com/pytorch/pytorch/releases/tag/v2.15.0 (verified 2026-12-08)
- **NCCL 2.32**: Vera Rubin support, a ring-based hierarchical copy-engine AllGather, a new Blackwell symmetric-AllGather cost model, and optional TLS for NCCL's own socket traffic; 2.32.7 followed in November. Source: https://github.com/NVIDIA/nccl/releases/tag/v2.32.3-1 (verified 2026-12-08)
- **Every Microsecond Matters**: near-speed-of-light collectives in NCCL, within 7% of the hardware limit. The talk is GPU MODE Lecture 113. When messages are small, α is the whole game. Source: https://arxiv.org/abs/2607.16100 (verified 2026-12-08)
- **SiFAR**: measures tensor-parallel decode on H200. All-reduce is 30% of a Llama-3.1-8B decode step at TP=8, and an 8 KB all-reduce costs about 5 µs, most of it barriers. This is the latency floor your Exercise 6 and build Part C model. Source: https://arxiv.org/abs/2607.08973 (verified 2026-12-08)
- **Is 2:4 sparsity still worth it?**: on current GPUs, lowering precision usually beats adding 2:4 sparsity. At the lowest precision, 2:4 still gives 1.3–1.7× on linear layers (+27% prefill for retrained 2:4 FP8 on H100 in vLLM), and Blackwell's sparse FP4 uses a 4:8 pattern. Source: https://arxiv.org/abs/2610.28947 (verified 2026-12-08)

## 🔥 Stretch

- [CMU 10-414/714 DLSys HW4](https://github.com/dlsyscourse/hw4/tree/f12d0b734e3663c8ceb63c4ade615bfd9e9f87af) (commit `f12d0b7`), in the Needle framework: Part 1 ND backend, Part 3 convolution forward and backward and a ResNet9 on CIFAR-10, Parts 4–7 RNN, LSTM and a word-level language model on Penn Treebank. Its tests run with `pytest` locally; the graded submissions use the course's mugrade, which needs a course key. Moved here from 🎓 because this is an exam week.
- GPU MODE Lecture 48, *The Ultra Scale Playbook*, the rest of its 3 h (data parallelism from 0:51:50, 5D from 2:33:23).
- Write the interleaved 1F1B schedule generator for Exercise 8 and check that its bubble is (1/v)(p−1)/m.
- Read the zero-bubble and DualPipe sections of the Ultra-Scale Playbook, and add a backward split into input-gradient and weight-gradient ops to your simulator.
- 🏢 [Broadcast: *Tutorial: Large Language Model Training*](https://broadcast.amazon.com/videos/414654) (AMLC 2021, about 2 h, estimated): scatter-gather, TP inside a node and 3D parallelism, end to end.
- 🏢 [Broadcast: *Distributed Training Optimizations in Practice*](https://broadcast.amazon.com/videos/765831) (about 40 min, estimated): sequence parallelism and selective recomputation in a production stack.
- 🏢 [Broadcast: *[EOI Talk] Collective Communication using SBUF RAW*](https://broadcast.amazon.com/videos/2031715) (about 45 min, estimated): an intra-chip reduce-scatter for TP=4 on Trainium. More talks are on the [Distributed Training Reading Group channel](https://broadcast.amazon.com/channels/61636) 🏢.
- Korthikanti et al. 2022, [*Reducing Activation Recomputation in Large Transformer Models*](https://arxiv.org/abs/2205.05198): read §4–5 and check Exercise 3 against its Fig. 7 and Table 4.

## 🗓 Day by day

- **Mon (4.5 h):** 6.5940 Lecture 19 (1) · notes §0–2 (0.5) · Horovod with the guide (0.5) · Scaling Book ch. 3 (0.25) · Exercises 1 and 2 (1) · Build Part A: PyTorch tutorial (0.5), start the ring (0.75)
- **Tue (4.5 h):** GPU MODE Lecture 17 (1) · notes §3 (0.25) · Scaling Book ch. 12 (0.75) · Exercise 7 (0.75) · Build Part A: finish the ring, first `bench` (1.75)
- **Wed (4.5 h):** 6.5940 Lecture 22 (1) · notes §4 (0.25) · Megatron with the guide (1) · Exercises 9 and 10 (1) · Build Part B: `fused_allreduce` (1.25)
- **Thu (4.5 h):** Ultra-Scale Playbook (1) · notes §5–7 (0.25) · PTD-P skim card (0.25) · Scaling Book ch. 5 (0.5) · Exercises 3 and 8 (1.25) · Build Part B: `fit_alpha_beta` (0.25) · 🏢 Neuron Distributed, or GPU MODE 48 from 1:32:11 (1)
- **Fri (4.5 h):** 6.5940 Lectures 3 and 4 (2) · notes §8–10 (0.25) · Scaling Book ch. 7 (0.25) · Exercises 5 and 6 (1) · Lab 2 setup and Q1–Q3 (1)
- **Sat (9 h):** 6.5940 Lecture 9 (1) · Exercise 4 (0.5) · Lab 2 Q4–Q11 (3) · GPU MODE Lecture 11 (1) · Build Part C: specs, assumptions, `plan`, `choose`, `design.md`, `evaluate.py` PASS (3.5)
- **Sun (8.5 h):** GPU MODE Lecture 113 (1) · debug drills D1 and D2 (0.5) · code reading (2) · interview drills (2) · 📝 [Hardware exam](../../exams/hw/exam.md) (3)

Total: 40 h.

## ✅ Gate (all required to finish the course)

- [ ] `python check.py weeks/h8` shows ✅
- [ ] MIT 6.5940 Lab 2: every `test_...()` self-check cell passes, and all 11 questions are answered
- [ ] `python weeks/h8/build/evaluate.py` prints `build target: PASS`, and your experiment log, write-up and `design.md` are in your journal
- [ ] The 📝 [Hardware exam](../../exams/hw/exam.md) is done and self-graded
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. What does a ring all-reduce cost in the α–β model, and why is its bandwidth term optimal?
  2. Why does Megatron split the first MLP weight by columns and the second by rows? What are f and g?
  3. What are the bubble and the activation memory of GPipe and 1F1B, and what does interleaving change?
  4. Why does tensor parallelism stay inside a node while pipeline and data parallelism cross nodes?
  5. On a 16-chip Trn2 instance, why serve Llama-3-70B as two TP=8 replicas rather than one TP=16 replica?
  6. What does 2:4 sparsity store, and why does the distillation loss multiply its KL term by T²?

## 🆘 Stuck?

- **gloo fails to start on macOS (`no interface` or connection errors):** `starter.py` sets `GLOO_SOCKET_IFNAME` to `lo0` (macOS) or `lo` (Linux). If you launch workers yourself, set it before `init_process_group`. Keep it on loopback: don't bind to an external interface.
- **The run hangs:** some send has no matching receive. Every step must post `isend` to the right and `irecv` from the left on every rank, then wait on both. With blocking `send`/`recv` on every rank, large messages deadlock. After 60 s gloo raises, and `evaluate.py` gives up after 3 minutes.
- **Sums are slightly off in float32 but exact in int64:** that is rounding from a different summation order. The evaluator allows 1e-5 for floats.
- **`bytes sent per rank` is too large:** you are sending whole tensors instead of chunks, or chunks in both phases twice. Each rank sends exactly 2(p−1) chunks.
- **Timings jump around:** other programs share your CPU. Close them and re-run; the evaluator uses medians and wide margins.
- **`rows match your planner` fails:** re-run `starter.py design` after changing Exercise 6, and don't edit `design.json` by hand.
- **A threaded test fails with `BrokenBarrierError`:** your ranks called `all_reduce` a different number of times, or one rank raised an exception. Every rank must make the same calls in the same order.
- **Lab 2 can't download Gemma:** accept the model's license on Hugging Face with the same account as your token, then restart the Colab runtime.
- **`check.py` is below 100%:** run `pytest weeks/h8 -k <name> -q`. Each assertion message names the likely mistake.
