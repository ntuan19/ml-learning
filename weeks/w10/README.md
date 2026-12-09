# Week 10 · Systems: profiling, Triton FlashAttention, DDP

> **Phase 3: Pretraining** · ~40 h · [← Week 9](../w09/README.md) · [Week 11 →](../w11/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w10`

> 💡 **Big idea:** a GPU is a fast calculator behind a narrow door. Most training time goes to moving bytes, through HBM inside one GPU and through the network between GPUs, not to arithmetic. FlashAttention wins by never carrying the $N \times N$ attention matrix through the door; DDP and ZeRO win by sending each byte once, at the right moment, and keeping one copy of what doesn't need eight. It's like a kitchen where the chef is rarely the bottleneck: the trips to the pantry are.

🎯 **By Sunday you can:**
1. Benchmark and profile GPU code correctly, and pass CS336 A2's tests for FlashAttention-2 (PyTorch and Triton), DDP and optimizer-state sharding.
2. Derive the online softmax, the log-sum-exp merge rule and the FlashAttention backward pass with $D = \mathrm{rowsum}(dO \circ O)$, and implement tiled forward and backward passes that match PyTorch to 1e-12 in float64 without ever building an $N \times N$ tensor.
3. Predict a ring all-reduce's time with the $\alpha$–$\beta$ model and get your own `torch.distributed` all-reduce to within 0.9–1.25× of nccl-tests' bus bandwidth.
4. Compute per-GPU memory and per-step communication for ZeRO stages 0–3, reproducing the ZeRO paper's Fig. 1 and Table 1.
5. Implement bucketed DDP and a flat ZeRO-1 AdamW that match single-process training, and measure on real GPUs an overlap efficiency $h \ge 0.5$ and at least 95% of the predicted ZeRO-1 memory saving.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures | 6 |
| 📖 Reading + 📄 papers + 📝 notes | 4 |
| 🎓 Assignment + 🛠 Build | 22 |
| 🧪 Exercises + debug drills | 4 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [CS336 Spring 2026, Lecture 5: GPUs, TPUs](https://www.youtube.com/watch?v=izZba4UA7iY) 🆓 | How GPUs work, what makes them slow (the roofline, fusion, coalescing, tiling), and FlashAttention unpacked | 1.3 h |
| ⭐ | [CS336 Spring 2026, Lecture 6: Kernels, Triton, XLA](https://www.youtube.com/watch?v=xnDHaNUvHBg) 🆓 | The programming model, benchmarking and profiling, a GELU kernel in Triton against `torch.compile` | 1.45 h |
| ⭐ | [CS336 Spring 2026, Lecture 7: Parallelism](https://www.youtube.com/watch?v=SzpOcwdIL0Y) 🆓 | Executable lecture: collectives with NCCL and `torch.distributed`, benchmarking all-reduce, data, tensor and pipeline parallelism from scratch | 1.35 h |
| ⭐ | [CS336 Spring 2026, Lecture 8: Parallelism](https://www.youtube.com/watch?v=6-cXp-aOmdg) 🆓 | Slides: networking for LLMs, data parallelism and ZeRO 1–3, pipeline, tensor and sequence parallelism, and how large runs combine them | 1.3 h |
| | [FlashAttention author talk](https://broadcast.amazon.com/videos/670513) 🏢, **or** 🆓 step through the [Lecture 6 executable trace](https://cs336.stanford.edu/lectures/?trace=lecture_06) | Time-box: the prepared talk plus questions (see 🏢 below), or the trace's benchmarking and Triton sections | 0.6 h |

Course page and materials: [cs336.stanford.edu](https://cs336.stanford.edu/) (Spring 2026) · [lecture code](https://github.com/stanford-cs336/lectures) · [playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV).

## 🎓 University assignment

**Stanford CS336 Assignment 2: Systems (Spring 2026)**, everything except §7 FSDP, §8.3–8.4 and §9's leaderboard (🔥 below). [Handout](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/cs336_assignment2_systems.pdf) · [Repo](https://github.com/stanford-cs336/assignment2-systems)

```bash
git clone https://github.com/stanford-cs336/assignment2-systems ~/ml-assignments/cs336-a2
cd ~/ml-assignments/cs336-a2 && git checkout ca8bc81a59b70516f7ebb2da4808daade877c736 && uv sync
uv run pytest tests/test_attention.py tests/test_ddp.py tests/test_sharded_optimizer.py   # gate: these must pass
```

The DDP and sharding tests run on CPU with gloo; the Triton tests skip without a CUDA GPU, so run them once on the GPU you use for §2–4. A2 pins `torch~=2.11`. Stay inside its `uv` environment: PyTorch 2.15 ships Triton 3.9, which removed the block pointers the handout's Triton code uses.

**GPU for the single-GPU parts:** Triton needs compute capability 8.0 or newer. 🆓 Modal's Starter plan ($30/month credits; an L4 is $0.74/h) or 💲 Lambda 1× A10 ($1.29/h). The 4-GPU machine is only for the Build.

| Part (handout section) | Problem | Hours |
|---|---|---|
| §2.1.3 | `benchmarking_script`: forward, backward and step timings for the four model sizes of the handout's Table 1 (small to xl) | 1.5 |
| §2.1.4 | `nsys_profile`: which kernels dominate, with NVTX ranges | 1.25 |
| §2.1.5 | `mixed_precision_accumulation`, `benchmarking_mixed_precision` | 1.0 |
| §2.1.6 | `memory_profiling` (a)–(e); (f) is 🔥 | 1.0 |
| §3 | `gradient_checkpointing` | 1.0 |
| §4.1–4.2 | `pytorch_attention`, `torch_compile` | 1.0 |
| §4.2.1 | The Triton weighted-sum walkthrough (read and run it) | 0.5 |
| §4.2.2 | `flash_forward`: tiled PyTorch version, then Triton, then causal | 4.0 |
| §4.2.2 | `flash_backward` (PyTorch with `torch.compile`, using $D$) | 1.0 |
| §4.2.2 | `flash_benchmarking`, a reduced sweep: the handout asks for sequence lengths up to 65,536 on a B200; on a 24 GB GPU go from 128 up to the length where regular attention runs out of memory, with head sizes 16, 64 and 128, in bf16 and fp32, and note where it fails | 0.75 |
| §5 | `naive_ddp`, `ddp_overlap_individual_parameters` (code and tests) | 2.0 |
| §6 | `optimizer_state_sharding` (code and tests) | 1.5 |
| §8.1–8.2 | `alternate_ring_all_reduce`, `data_parallel_calcs` | 0.75 |
| §5–6 benchmarks | The multi-GPU benchmarking problems are this week's 🛠 Build | 4.75 |
| | **Total** | **22** |

The exercises below don't duplicate A2: they add bottom-right causal alignment, ragged lengths and tile skipping to the forward pass, a *tiled* backward, the merge rule, bucketed DDP and the paper's flat ZeRO-1 (A2 shards whole parameters). Honor code: CS336 follows the [Stanford Honor Code](https://ed.stanford.edu/academics/masters-handbook/honor-code). Don't publish your solutions.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, with every code block run | 1.25 h |
| ⭐ | FlashAttention paper with its guide | see 📄 | 1.0 h |
| ⭐ | ZeRO paper with its guide | see 📄 | 0.75 h |
| | GPipe skim card | see 📄 | 0.25 h |
| ⭐ | [HF Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (Tazi et al., 2025) 🆓 | "Data Parallelism" (all of it: overlap, bucketing, gradient accumulation, ZeRO-1/2/3), then Appendix A0 (collectives, ring all-reduce) and A3 (compute/communication overlap math) | 0.75 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (2022) | deep | [papers/flashattention.md](../../papers/flashattention.md) | `exercises.py` #7 (with #4, #5, #8) |
| ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (2019) | deep | [papers/zero.md](../../papers/zero.md) | `exercises.py` #10 (with #2) |
| GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism (2018) | skim | card below | notes §7 |

**Skim card: GPipe (Huang et al., 2018; NeurIPS 2019).** *What:* pipeline parallelism that splits a model into $K$ stages on $K$ accelerators and a mini-batch into $M$ micro-batches, with re-materialization (activation recomputation) to cut memory. *Why:* trains models that don't fit one accelerator, with nearly linear speedup and identical results to unpartitioned training. *Key result:* a 557M-parameter AmoebaNet at 84.4% ImageNet top-1, and a single 6B-parameter, 128-layer multilingual Transformer. *Look at:* Fig. 2(c) and §2.3, where the bubble is $O\left(\frac{K-1}{M+K-1}\right)$ and negligible for $M \ge 4K$. [arXiv 1811.06965](https://arxiv.org/abs/1811.06965) (the PDF's title is *GPipe: Easy Scaling with Micro-Batch Pipeline Parallelism*).
- Q1: With $K = 4$ stages, what is the smallest $M$ that brings the bubble under 20%?
- Q2: What does re-materialization trade, and why does it suit pipelining?

<details><summary>Answers</summary>

1. $\frac{3}{M + 3} < 0.2 \Rightarrow M > 12$, so $M = 13$ (bubble $3/16 = 18.75\%$). GPipe's rule of thumb, $M \ge 16$, gives 15.8%.
2. Each stage stores only the activations at its partition boundary and recomputes the rest of its forward pass during backward: about one extra forward of compute for activation memory that no longer grows with the number of layers per stage. Pipelining needs this because a stage holds activations for many micro-batches in flight at once.

</details>

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://broadcast.amazon.com/videos/670513) 🏢 | A talk by one of the paper's authors (the transcript is about 9,200 words: a 20–30 minute talk plus questions). The two obstacles (a softmax you see one block at a time, and a backward pass with nothing stored), block-sparse attention, GPT-2 results, block sizes per GPU. Watch after reading §3.1. | 0.6 h, in 📺 |
| [[AGI] Surviving large-scale model training: Tips n Tricks](https://broadcast.amazon.com/videos/1480805) 🏢 🔥 | Practitioners on debugging and profiling distributed pretraining day to day: predict, then measure; py-spy for hung processes; traces to find a slowdown; MFU. The habits behind this week's Build. About 50 minutes (7,800-word transcript). | 🔥 0.85 h, outside the 40 h |
| [Tutorial: Large Language Model Training](https://broadcast.amazon.com/videos/414654) 🏢 🔥 | A 2021 internal-conference tutorial; its parallelism segment (roughly the first third, about 40 minutes) explains ZeRO's partitioning with the same picture as the paper's Fig. 1, then tensor and pipeline parallelism. | 🔥 0.7 h, outside the 40 h |

## 🔍 Code reading

**[pytorch/torch/distributed/optim/zero_redundancy_optimizer.py](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/distributed/optim/zero_redundancy_optimizer.py)** (PyTorch v2.15.0): PyTorch's own ZeRO stage-1 optimizer. Read the class docstring (L290–375), `_partition_parameters` (L651–723), `_broadcast_params_from_rank` and `_sync_params` (L760–827), `step` (L1124) and `_build_param_buckets` (L1317–1376), and compare it with your A2 §6 optimizer and Exercise 10. Answer before checking [notes.md](notes.md#code-reading-answers):
1. How does `_partition_parameters` split the work across ranks, and how far from balanced can it be compared with the ZeRO paper's partition?
2. What does `_sync_params` send, with which collective, and how many calls does it make per step?
3. What does `parameters_as_bucket_view=True` change in `_build_param_buckets`, and what does it cost?
4. Why do the first two or three iterations skip the parameter update when `overlap_with_ddp=True`?
5. Used with DDP, how much communication per step does this optimizer add on top of the gradient all-reduce, compared with ZeRO $P_{os}$, and what memory does it still waste?

## 🧪 Exercises

Run: `pytest weeks/w10 -q` (tests) · `python check.py weeks/w10` (gate). Everything runs on CPU in about 10 s except Exercise 6's GPU tests. Exercises 9 and 10 use the module-level `dist`; the tests swap in a thread-per-rank stand-in, and one test runs Exercise 10 on two real gloo processes.

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `benchmark` | `exercises.py` | Timing asynchronous work: warm-up and syncs on both sides (A2 §2.1.3) |
| 2 | `zero_accounting` | `exercises.py` | ZeRO memory and communication per stage; reproduces Fig. 1 and Table 1 |
| 3 | `ring_collective_time` | `exercises.py` | The $\alpha$–$\beta$ model of ring collectives and nccl-tests' bus bandwidth |
| 4 | `online_logsumexp` | `exercises.py` | One-pass log-sum-exp over a stream that reuses its buffer, safe with $-\infty$ |
| 5 | `merge_attention_states` | `exercises.py` | Combining split-KV results (Flash-Decoding, ring attention) |
| 6 | `softmax_triton` | `exercises.py` | A Triton kernel with an online normalizer, any row length (GPU) |
| 7 | `flash_attention_forward` | `exercises.py` | FlashAttention-2 forward: tiles, bottom-right causal mask, tile skipping, no $N^2$ tensor |
| 8 | `flash_attention_backward` | `exercises.py` | Tiled backward with recomputed $P$ and $D = \mathrm{rowsum}(dO \circ O)$ (FlashAttention eq. 4) |
| 9 | `BucketedDDP` | `exercises.py` | Reverse-order gradient buckets, all-reduced from hooks during backward |
| 10 | `ZeroOneAdamW` | `exercises.py` | ZeRO $P_{os}$: one reduce-scatter, a sharded AdamW step, one all-gather |
| D1 | 🐛 Tiled causal attention matches SDPA for 16 tokens and is wrong beyond | `debug_flash_causal.py` | find and fix the silent bug |
| D2 | 🐛 The logged gradient norm doubles when you go from 1 GPU to 2 | `debug_ddp_grads.py` | find and fix the silent bug |

## 🛠 Build: DDP and ZeRO-1 on real GPUs: measure, model, explain

Run A2's distributed benchmarks over NCCL, check your harness against NVIDIA's nccl-tests, and explain every number with the $\alpha$–$\beta$ and ZeRO models. **Target:** T1 your all-reduce bus bandwidth is 0.9–1.25× nccl-tests'; T2 overlap efficiency $h \ge 0.5$; T3 at least 95% of the predicted ZeRO-1 memory saving on every rank; measured by `python weeks/w10/build/evaluate.py results.json`. **Compute:** 💲 Lambda 4× A100 PCIe 40 GB at $7.96/h for about 1.5 h (about $12, budget $14), or 🆓 Modal 4× L4 on the Starter plan's free credits. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (15 min):** `merge_attention_states`. Delete your implementation, rewrite it from a blank function, then run `pytest weeks/w10 -k merge_states`.
- **Timed coding (30 min):** `flash_attention_forward` with causal masking. Delete it, rewrite it, then run `pytest weeks/w10 -k flash_forward`.
- **Whiteboard (15 min, out loud):** derive the ring all-reduce time and the bus-bandwidth factor, then ZeRO's $2\Psi$ vs. $3\Psi$ communication.
- **System design (45 min):** pretrain a 7B dense model on 64 GPUs (8 nodes × 8 × 80 GB) in four weeks. Choose and justify the parallelism layout, and show that communication hides under compute. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline).

## 🆕 State of the art (December 2026)

- **PyTorch 2.15**: the rewritten NCCL backend becomes the default, DDP and FSDP2 get manual backward finalization (overlap the last all-reduce with work after `backward()`), SDPA's FlashAttention-4 path accepts different query/key and value head sizes, and the bundled Triton is updated to 3.9. Source: https://github.com/pytorch/pytorch/releases/tag/v2.15.0 (verified 2026-12-08)
- **Triton 3.9**: removes block pointers (`tl.make_block_ptr`, `tl.advance`) in favor of tensor descriptors. Code written against older tutorials and the A2 handout needs its pinned environment or a port. Source: https://github.com/triton-lang/triton/releases/tag/v3.9.0 (verified 2026-12-08)
- **Broken Symmetry in BF16 Attention**: traces late-training gradient blow-ups in FlashAttention-3 (a 450M model on 50B tokens) to a forward-softmax rounding bug and, after that is fixed, to bf16 rounding of $dS$, which breaks the row-sum-zero identity from notes §3.5. Its fix (GProj) restores the zero sum for 4.7% more step time. Source: https://arxiv.org/abs/2609.34272 (verified 2026-12-08)
- **Lightning Context Parallel**: fuses context-parallel communication and the partial-output merge (Exercise 5's rule) into the FlashAttention-4 kernel, with 1.12–1.39× geometric-mean speedups on 2–8 B200s over the fastest of 13 existing libraries. Source: https://arxiv.org/abs/2612.04363 (verified 2026-12-08)
- **The Endgame of FSDP Communication**: zero-copy, layout-aware collectives on copy engines and NVSwitch; it measures layout conversion at 6.4% of step time for Llama-3.1 70B and a default NCCL reduce-scatter slowing a concurrent GEMM by 69%, and cuts step time by up to 27.1% on 64 GPUs. Source: https://arxiv.org/abs/2610.38228 (verified 2026-12-08)

## 🔥 Stretch

- A2 §7 FSDP (`fsdp`, `fsdp_accounting`), §8.3–8.4 (`fsdp_calcs`, `tp_calcs`, `fsdp_tp_calcs`) and the §9 leaderboard. The leaderboard is sized for 2× B200: budget your own rental if you try it.
- A2 §2.1.6 (f), and §4.2.3, the optional FlashAttention backward in Triton. Hardware week H6 builds on this.
- Run Exercise 9's `BucketedDDP` on the Build's GPUs and sweep the bucket size (see BUILD.md).
- Watch the two 🔥 internal talks above.

## 🗓 Day by day

A CUDA GPU is needed Tuesday to Friday (Modal free credits or a 1× A10); the 4-GPU machine only on Sunday.

- **Mon (4.5 h):** Lectures 5 and 6 (2.75 h). notes §1–2 (0.5 h). A2 setup and `benchmarking_script` (1.25 h).
- **Tue (4.5 h):** Finish `benchmarking_script` (0.25 h). `nsys_profile` (1.25 h). Mixed precision (1 h). `memory_profiling` (1 h). Exercises 1–3 (1 h).
- **Wed (4.5 h):** notes §3 (0.25 h). FlashAttention paper with its guide (1 h). `gradient_checkpointing` (1 h). `pytorch_attention` and `torch_compile` (1 h). The Triton weighted-sum walkthrough (0.5 h). Exercises 4–5 (0.75 h).
- **Thu (4.5 h):** 🏢 FlashAttention talk or the 🆓 Lecture 6 trace (0.6 h). `flash_forward` in PyTorch and Triton (3.35 h). Exercise 6 (0.55 h).
- **Fri (4.5 h):** Lecture 7 (1.35 h). Finish `flash_forward` with causal masking (0.65 h). `flash_backward` (1 h). `flash_benchmarking` (0.75 h). notes §4–7 (0.5 h). GPipe skim card (0.25 h).
- **Sat (9 h):** Lecture 8 (1.3 h). Ultra-Scale Playbook (0.75 h). ZeRO paper with its guide (0.75 h). A2 `naive_ddp` and `ddp_overlap_individual_parameters` (2 h). `optimizer_state_sharding` (1.5 h). Exercises 7–8 (1 h). Exercises 9–10 and both debug drills (0.7 h). Code reading, first pass (1 h).
- **Sun (8.5 h):** 🛠 Build on the rented GPUs, then `evaluate.py` and the write-up (4.75 h). A2 §8.1–8.2 (0.75 h). Code reading, answers (1 h). 🎤 Interview (2 h).

Total: 40 h.

## ✅ Gate (all required before Week 11)

- [ ] `python check.py weeks/w10` shows ✅ (the GPU tests run where you have CUDA)
- [ ] `uv run pytest tests/test_attention.py tests/test_ddp.py tests/test_sharded_optimizer.py` passes in A2, including the Triton tests on a GPU
- [ ] Build target met (`evaluate.py` prints `overall: PASS`) and logged in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Why does timing a CUDA function without `torch.cuda.synchronize()` give times that are too small, and why warm up?
  2. Derive the online softmax update, and the identity $D_i = \mathrm{rowsum}(dO \circ O)_i$ used in the backward pass.
  3. For $\Psi = 7.5$B on 64 GPUs, what are the per-GPU model-state memory and the per-step communication of ZeRO stages 0–3?
  4. What is the time of a ring all-reduce of $S$ bytes over $n$ GPUs, what is bus bandwidth, and why doesn't it depend on $n$?
  5. Why does DDP bucket its gradients, and what limits how much communication overlap can hide?
  6. In causal FlashAttention, how many of the $T^2$ tiles are computed, and why align the mask bottom-right?

## 🆘 Stuck?

- **Triton: `AttributeError` or `NotImplementedError` on `tl.make_block_ptr`:** you're on Triton 3.9 (PyTorch 2.15). Run inside A2's `uv` environment, or use plain pointers and masks (Exercise 6) or tensor descriptors.
- **Triton on a T4 or a Mac:** Triton officially needs compute capability 8.0+ (A10, L4, A100, H100). Use Modal or Lambda; on a Mac, only the CPU tests run.
- **The flash forward is off only for later rows:** compare global positions in the causal mask (D1). Off only when $N_q \ne N_k$: the alignment is top-left instead of bottom-right.
- **NaNs in the online softmax or merge:** a row (or split) that has seen only $-\infty$. Shift by 0 instead of $-\infty$, and select with `where`.
- **A2 DDP tests hang:** a rank skipped a collective or issued them in a different order. Use a timeout in `init_process_group` and print collectives per rank.
- **Gradient norm grows with world size:** you summed instead of averaging (D2).
- **The exercise tests say "collective mismatch across ranks":** every rank must issue the same collectives with the same shapes, in the same order.
- **nccl-tests won't build:** point `NCCL_HOME` at the NCCL install (Lambda Stack ships it). If you can't build it, report T1 as not run and grade T2 and T3.
- **Out of memory in the Build:** drop to the next smaller model size (large → medium), and record it.
