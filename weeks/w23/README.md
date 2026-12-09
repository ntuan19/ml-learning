# Week 23 · Inference and serving

> **Phase 6: Applied and production** · ~40 h · [← Week 22](../w22/README.md) · [Week 24 →](../w24/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w23`

> 💡 **Big idea:** Generating one token means streaming every weight of the model from GPU memory, so a decode step is limited by bytes moved, not by arithmetic. It is like a delivery van that drives the whole route to drop off one parcel. Every serving technique gives each trip more parcels: batch more sequences (continuous batching, with a paged KV cache so they fit), make the van lighter (quantization), or guess the next few parcels and check them all in one trip (speculative decoding). Each trick also has a load at which it stops paying, and this week you measure where.

🎯 **By Sunday you can:**
1. Compute a model's weight and KV-cache memory (144 KiB per token for Qwen3-8B), show why decode is memory-bound and prefill compute-bound, and predict from Little's law the batch size, TPOT and saturation rate of a server at a given arrival rate.
2. Reimplement the TTFT, TPOT, ITL, end-to-end latency and goodput of `vllm bench serve`, so that your numbers match vLLM's to a relative 1e-6 on your own H100 runs.
3. Implement a paged KV-cache block manager with copy-on-write, decode attention through block tables (matching dense SDPA), a static-cache batched decoder and a continuous-batching scheduler step with chunked prefill and FCFS preemption, following vLLM v1's rules.
4. Quantize weights group-wise to INT8 and INT4 within the $s/2$ error bound, round to FP8 E4M3 by hand (matching PyTorch's cast bit for bit), and reach MIT 6.5940 Lab 4's AWQ target of perplexity 17.92 on OPT-1.3B at 3 bits.
5. Prove that speculative sampling outputs exactly the target distribution, derive its expected speedup (Theorem 3.8), and measure on a real server an EAGLE-3 acceptance length of at least 2.0 and a rate-1 TPOT speedup of at least 1.2×.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 time-box or its free alternative) | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build (MIT Lab 4 4 h, build 11 h) | 15 |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [Stanford CS336, *Language Modeling from Scratch* (Spring 2026)](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) 🆓 | [Lecture 10: Inference](https://www.youtube.com/watch?v=EfM546A79aM) (1:25:30): the arithmetic intensity of inference, throughput against latency, shrinking the KV cache (GQA, MLA, sliding windows), quantization (with AWQ) and pruning, speculative sampling, continuous batching and PagedAttention | 1.5 h |
| ⭐ | [MIT 6.5940, *EfficientML.ai* (Fall 2026)](https://hanlab.mit.edu/courses/2026-fall-65940) 🆓, [playlist](https://www.youtube.com/playlist?list=PLH7PIPKvCm38) | [Lecture 5: Quantization (Part I)](https://www.youtube.com/watch?v=Qg_3N8pdK9s) (1:07:41) and [Lecture 6: Quantization (Part II)](https://www.youtube.com/watch?v=_sHTMuOQY5A) (1:01:48). Lecture 5: number formats from INT4 to FP8 E4M3, then K-means, linear, and binary or ternary quantization. Lecture 6: post-training quantization (per-channel and group granularity, range clipping), quantization-aware training and mixed precision. Together they are the theory behind Lab 4 Part A and Exercises 4–5 | 2.25 h |
| ⭐ | MIT 6.5940 🆓 | [Lecture 13: LLM Deployment Techniques](https://www.youtube.com/watch?v=8TbTEyeQd8I) (1:09:20; "LLM Quantization and Deployment" on the course schedule): SmoothQuant (W8A8), AWQ and TinyChat (W4A16), QServe; sparsity; and serving systems (metrics, PagedAttention, continuous batching, FlashAttention, speculative decoding). Lab 4 Part B follows it | 1.25 h |
| | [GPU MODE](https://www.youtube.com/@GPUMODE) 🆓 | [Lecture 22: Hacker's Guide to Speculative Decoding in VLLM](https://www.youtube.com/watch?v=9wNAgpX6z_4) (1:09:25): how vLLM proposes, scores and verifies drafts. Watch it before Exercise 8 | 1.25 h |
| | GPU MODE 🆓 | [Lecture 58: Disaggregated LLM Inference](https://www.youtube.com/watch?v=tIPDwUepXcA) (1:15:19): splitting prefill and decode across GPUs, the DistServe idea in production | 1.25 h |
| | 🏢 AMLC speculative-decoding tutorial plus MLU OPTIM (see [🏢 Internal](#-internal)). **Free alternative:** GPU MODE [Lecture 35: SGLang](https://www.youtube.com/watch?v=XQylGyG7yp8) (45:19) and the first 45 minutes of [Lecture 100: InferenceX Continuous OSS Inference Benchmarking](https://www.youtube.com/watch?v=kPBTBl7xvEY) | one or the other | 1.5 h |

## 🎓 University assignment

**MIT 6.5940 (Fall 2026) Lab 4: Quantization**, both parts this week. [Course page](https://hanlab.mit.edu/courses/2026-fall-65940) · [Lab 4 Colab](https://colab.research.google.com/drive/1r26Togpim59OcHDCD2UInWYQZKz6_wSO)

The lab is one Colab notebook, with no repository to clone. It runs on a free T4.

```text
1. Open the Lab 4 Colab link, then File > Save a copy in Drive.
2. Runtime > Change runtime type > T4 GPU. The first cells pip-install transformers etc.
   and download facebook/opt-1.3b (about 2.6 GB, inside Colab, not on your laptop).
3. Part A gate: test_linear_quantize() and test_quantized_fc() must pass (they assert).
4. Part B gate: the perplexities the notebook asks for (17.15, > 100, 18.93, 17.92).
```

The notebook has 6 questions worth 100 points:
- **Part A: Linear Quantization (Q1–4, 50 points).** You write `linear_quantize`, the scale and zero point, per-channel weight quantization and a quantized fully connected layer with integer accumulation. Do Q1–2 on Wednesday (0.5 h) and Q3–4 on Saturday (1 h). This part grounds Exercise 4, which adds groups, INT4 packing and the error bound.
- **Part B: AWQ on OPT-1.3B (Q5–6, 50 points).** You first see 3-bit round-to-nearest quantization (group size 128) wreck the perplexity. Then you keep the 1% most salient input channels, chosen by activation magnitude, in full precision (Q5.1, target 17.15), and compare with a random 1% (Q5.2, above 100). Finally you scale the salient channels up before quantizing instead (Q6.1, 18.93) and search the scale (Q6.3, 17.92). This is the AWQ skim card, done by hand. Budget 2.5 h on Saturday; every question reloads the model.

The course's collaboration policy says labs must be done individually: you may discuss ideas, but hand in your own answers. Keep your finished notebook private.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 2 h |
| ⭐ | Kwon et al. 2023, *PagedAttention*, with the [paper guide](../../papers/pagedattention.md) | see 📄 | 1.5 h |
| ⭐ | Leviathan et al. 2023, *Speculative Decoding*, with the [paper guide](../../papers/speculative-decoding.md) | see 📄 | 1.25 h |
| | The three skim cards below (EAGLE-3, AWQ, DistServe) | the figure and table each card names | 0.75 h |
| | vLLM docs 🆓: [Speculative Decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/), [Optimization and Tuning](https://docs.vllm.ai/en/latest/configuration/optimization/), [Quantization](https://docs.vllm.ai/en/latest/features/quantization/), [Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching/) | Speculative decoding: "Lossless guarantees" and the `--speculative-config` schema. Optimization: preemption and chunked prefill. Quantization: the hardware-support table. Prefix caching: the hash-chain design (you'll need it for D2) | 0.5 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (SOSP 2023) | deep | [papers/pagedattention.md](../../papers/pagedattention.md) | `exercises.py` #6, #7 |
| Leviathan, Kalman and Matias, *Fast Inference from Transformers via Speculative Decoding* (ICML 2023) | deep | [papers/speculative-decoding.md](../../papers/speculative-decoding.md) | `exercises.py` #3, #8 |
| Li et al., *EAGLE-3* (2025) | skim | card below | build (`eagle3`) |
| Lin et al., *AWQ* (MLSys 2024) | skim | card below | Lab 4 Part B |
| Zhong et al., *DistServe* (OSDI 2024) | skim | card below | notes §3 |

**Skim card: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (Li, Wei, Zhang and Zhang, 2025).** The draft is a light head on the target model itself. It predicts tokens (not features, as EAGLE did) from a fusion of the target's low, middle and high-level hidden states. It is trained with "training-time test": during training the head runs on its own earlier predictions, as it will at inference, so more training data keeps helping. The paper reports speedups up to 6.5×, about 1.4× over EAGLE-2, and 1.38× more throughput at batch size 64 in SGLang. Look at Fig. 5 (the draft pipeline) and Table 3: the throughput gain falls from 1.81× at batch 2 to 1.38× at batch 64. [arXiv 2503.01840](https://arxiv.org/abs/2503.01840)
- Q1: Why does training on the draft's own predictions raise acceptance at draft positions 2 and 3 more than at position 1?
- Q2: Table 3's gain shrinks with batch size. Which assumption of Leviathan's Theorem 3.8 breaks, and what does your build's "speedup shrinks under load" check measure?

**Skim card: AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration (Lin et al., MLSys 2024 Best Paper).** Weight-only 4-bit (W4A16) quantization that finds the roughly 1% of weight channels that matter. It picks them by the size of their *input activations*, not of the weights. Keeping them in FP16 takes OPT-6.7B at INT3 with groups of 128 from perplexity 43.2 to 13.0 (Fig. 2; the paper's own Table 1 gives 23.54 to 11.39 for the same setting, so compare numbers within one table), but mixed precision is slow, so AWQ instead scales those input channels up by $s$ before quantizing and folds $1/s$ into the previous operator. Multiplying the salient 1% by $s = 2$ takes perplexity from 23.54 to 11.92 (Table 2), and the scale is searched as $s = s_X^{\alpha}$ (§3.2). Look at Fig. 2 and Table 2. [arXiv 2306.00978](https://arxiv.org/abs/2306.00978)
- Q1: Why does scaling a channel up by $s$ before rounding cut its relative error, and why does a very large $s$ hurt again (Table 2)?
- Q2: Why does a weight-only format help a batch-1 decode step but not a large prefill (connect it to notes §1)?

**Skim card: DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving (Zhong et al., OSDI 2024).** Prefill and decode compete inside one batch: adding a single prefill to a batch of decodes slows every decode step (Fig. 2), so a server tuned for throughput misses its TTFT or TPOT SLO. DistServe runs the two phases on separate GPUs, each with its own parallelism, sized for *goodput*, the request rate served within both SLOs per GPU. It serves 7.4× more requests or meets a 12.6× tighter SLO than colocated systems, for more than 90% of requests. Look at Fig. 2 and Fig. 3 (throughput of each phase against batch size). [arXiv 2401.09670](https://arxiv.org/abs/2401.09670)
- Q1: Chunked prefill (Exercise 10) is the colocated answer to Fig. 2. What does it trade away compared with disaggregation?
- Q2: What has to move between the prefill and decode GPUs, and how big is it for one 2,000-token Qwen3-8B prompt (notes §1)?

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [Broadcast: *2024 AMLC Tutorial: Practical Guide to Accelerating LLM Inference with Speculative Decoding*](https://broadcast.amazon.com/videos/1313373) 🏢 | It starts with SageMaker's large-model-inference containers (built on vLLM) and the usual serving optimizations, then explains from GPU arithmetic intensity why decode is memory-bound, and walks through draft-and-verify and the engineering around it (CUDA graphs for the draft, greedy drafts). Broadcast shows no duration; the transcript (about 9,700 words) suggests about an hour. Watch it on Friday, after notes §6 and the paper | 1 h, inside the 1.5 h time-box counted in 📺 |
| [MLU: *Optimizing Generative AI Applications on Amazon Bedrock* (OPTIM)](https://portal.mlu.aws.dev/courses/optim/) 🏢 | A self-paced course of about 4 h on making a Bedrock application cheaper and faster; the portal gives no per-module times. This week take only its prompt-caching material (static and dynamic prompt segments: this week's prefix caching from the client's side) and model routing (send each query to the cheapest model that can answer it). The rest (throttling, cross-region inference, prompt compression) is optional | 0.5 h, inside the time-box |
| [Broadcast: *Knowledge Sharing: Paged Tensor*](https://broadcast.amazon.com/videos/1228270) 🏢 | 🔥 Optional. An internal talk on doing PagedAttention's paging with the GPU's own virtual memory instead of block tables, so unmodified attention kernels work. Summary in the [PagedAttention guide](../../papers/pagedattention.md#-internal-pairing). About 80 minutes, not counted | 🔥 |

## 🔍 Code reading

**[vllm/v1/core/sched/scheduler.py, `Scheduler.schedule`](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L735-L1073)** (vLLM v0.35.0, commit `4cc0dd4`, lines 735–1073, plus `_preempt_request` at lines 1877–1923), and **[`hash_block_tokens` in vllm/v1/core/kv_cache_utils.py](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/kv_cache_utils.py#L747-L777)** (lines 747–777). This is the production version of your Exercise 10 and of D2's fix: one function decides, every step, which requests run, how many tokens each gets and who is evicted. Answer before checking [notes.md](notes.md#code-reading-answers):
1. The comment at lines 737–746 says there is no "decoding phase" or "prefill phase". What single quantity does the scheduler move forward for every request, and how does one rule (lines 845–854) cover chunked prefill, prefix-cache hits and speculative tokens?
2. When `allocate_slots` fails for a running request (line 920), which request is preempted under the FCFS policy (lines 944 and 991), and what does `_preempt_request` (lines 1877–1923) do to it?
3. Why does the scheduler admit no waiting requests in a step that preempted (line 1073)?
4. How are speculative tokens budgeted (line 763 and lines 1032–1037)?
5. Why does `hash_block_tokens` hash the parent block's hash together with the block's tokens, and what goes into `extra_keys`?

## 🧪 Exercises

Run: `pytest weeks/w23 -q` (tests) · `python check.py weeks/w23` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `serving_metrics` | `exercises.py` | TTFT, TPOT, ITL, E2EL, throughput and goodput exactly as `vllm bench serve` computes them; the build's `collect` uses it (notes §2) |
| 2 | `operating_point` | `exercises.py` | Little's law: batch, TPOT, latency and the saturation rate of a continuous-batching server, checked against a simulation (§3.1) |
| 3 | `acceptance_rate`, `expected_tokens`, `speculative_speedup`, `operations_factor`, `optimal_gamma` | `exercises.py` | Speculative decoding by the numbers: Thm. 3.5, Eq. (1), Thm. 3.8, Thm. 3.11 and §3.5 of Leviathan et al. (§6.2) |
| 4 | `quantize_groupwise`, `dequantize_groupwise`, `pack_int4`, `unpack_int4` | `exercises.py` | Group-wise INT8/INT4 with the $s/2$ bound, about 6 dB of SQNR per bit, two INT4 codes per byte (§5.1) |
| 5 | `fp8_e4m3_quantize` | `exercises.py` | FP8 E4M3 by hand: subnormals, ties-to-even, saturation at 448; matches `torch.float8_e4m3fn` (§5.2) |
| 6 | `PagedBlockManager` | `exercises.py` | Block tables, reference counts, fork and copy-on-write, all-or-nothing allocation: PagedAttention §4.2–4.4 (§4.2–4.3) |
| 7 | `paged_attention_decode` | `exercises.py` | Decode attention gathered through block tables, with GQA and padding; matches dense SDPA (PagedAttention Eq. 4) |
| 8 | `speculative_verify` | `exercises.py` | Leviathan Algorithm 1, vectorized over the batch; a 200,000-sample test checks the output distribution is exact (§6.1) |
| 9 | `generate_batched` | `exercises.py` | Batched greedy decode with a static KV cache on a tiny transformer; matches the uncached model token for token (§4.1) |
| 10 | `ContinuousBatcher.step` | `exercises.py` | A vLLM v1-style scheduler step: token budget, chunked prefill, FCFS preemption with recompute, no admission after preemption (§3.2) |
| D1 | 🐛 The INT8 layer's worst weight error is a full step, not half, and outputs come out about 0.8% too small | `debug_int8_linear.py` | find and fix the silent bug |
| D2 | 🐛 Prefix-cache hit rate looks great, but some templated replies read the wrong context | `debug_prefix_cache.py` | find and fix the silent bug |

Two GPU tests (`@pytest.mark.gpu`) rerun Exercises 5 and 7 in CUDA; they skip on a Mac.

## 🛠 Build: serve Qwen3-8B four ways and map the throughput-latency frontier

Serve Qwen3-8B with vLLM 0.35.0 on one rented H100 in BF16, FP8 (W8A8), INT4 (W4A16) and BF16 with an EAGLE-3 draft head, plus your own Week 13/15 model. Sweep each across six request rates on Spec-Bench prompts, measure the draft's acceptance from the server's Prometheus counters, and check quality on GSM8K. Your Exercise 1 recomputes every metric from the raw files, and `starter.py` plots throughput against median TPOT. Rehearse the whole pipeline on your laptop first, on synthetic files. **Target:** `python weeks/w23/build/evaluate.py` prints `build target: PASS`. That needs agreement with vLLM's own numbers to 1e-6, rate-1 TPOT with fp8 ≤ 0.95 × bf16 and int4 ≤ 0.95 × fp8, rate-∞ throughput with fp8 ≥ 1.05 × bf16, GSM8K within 3 points of bf16, an EAGLE-3 acceptance length ≥ 2.0, and a rate-1 speculative speedup ≥ 1.2× that shrinks under load. These thresholds come from cited sources and the bytes-per-step model, not from a calibration run. **Compute:** 💲 RunPod 1× H100 PCIe 80 GB at $2.89/h for about 5 h, about **$15**. Free alternative, for partial credit: the laptop rehearsal plus a Qwen3-1.7B sweep on a Colab T4. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (30 min):** speculative verification. Delete your `speculative_verify`, rewrite it from the blank function (vectorized over the batch, residual resampling, bonus token), then run `pytest weeks/w23 -k speculative_verify`.
- **Timed coding (25 min):** the paged block manager. Same drill with `PagedBlockManager`: `pytest weeks/w23 -k block_manager`.
- **System design (45 min):** serve an 8B chat assistant at 2,000 requests per minute at peak, with prompts of about 1,500 tokens (1,000 of them a shared system prompt) and replies of about 300 tokens, under p99 TTFT ≤ 1 s and median TPOT ≤ 30 ms, at minimum cost. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Size the fleet with Little's law and your build's frontier. Model answer: [notes.md](notes.md#system-design-outline).
- **Review (20 min):** check both drills and the design against the notes, and redo whatever you missed.

## 🆕 State of the art (December 2026)

- **vLLM v0.35.0**: released today. It adds DSpine speculative decoding and anchor-first DFlash/DFlash2 drafts, moves the release images to Python 3.14, and moves the default CUDA build from 13.0 to 13.2.1. This is the version the build pins: note the driver check in BUILD.md §3.2. Source: https://github.com/vllm-project/vllm/releases/tag/v0.35.0 (verified 2026-12-08)
- **vLLM v0.34.0**: the default `--block-size` went from 16 to 64, four times the paper's choice in Fig. 18b. An "extensible KV cache" is now on by default: it is sized from the memory actually free after warm-up, and `gpu_memory_utilization` defaults to 1.0. The release notes warn of a TPOT cost of 6–18% on some H200 models at concurrency 128, which is the cache-size-versus-step-time trade-off of notes §3. Model Runner V1 is gone. Source: https://github.com/vllm-project/vllm/releases/tag/v0.34.0 (verified 2026-12-08)
- **SGLang v1.0.0**: the first 1.x release. sgl-router 0.1.0 replaces sgl-model-gateway as the one router across workers, including prefill/decode-disaggregated deployments. The release reports first tokens 36–49% sooner with long shared prefixes (DeepSeek-V4.1-Flash on 4× B300). The change behind that number (PR #48928) is faster prompt *tokenization*, not a GPU kernel: a reminder that TTFT includes CPU work before prefill even starts. Source: https://github.com/sgl-project/sglang/releases/tag/v1.0.0 and https://github.com/sgl-project/sglang/pull/48928 (verified 2026-12-08)
- **Speculation under load: Cadence and CurveK**: two December papers on the problem your build's last check exposes. Cadence (Gandhi and Kozyrakis) shows that in one 112-request batch SGLang's default speculation raised throughput 13% while 26% of requests got slower, and caps each request's delay per step. CurveK picks the draft length per batch in vLLM from the accepted-token depths the verifier already returns. Source: https://arxiv.org/abs/2612.04294 and https://arxiv.org/abs/2612.05252 (verified 2026-12-08)
- **SamePath**: a serving system that makes BF16 inference bit-identical across batch sizes, scheduling, speculative decoding, GPU generations and NVIDIA versus AMD. It does this by fixing the order of every arithmetic operation, and keeps 60–81% of the default throughput within a GPU family. It removes the reason your build's "greedy outputs identical, bf16 vs eagle3" is not 100% (the arithmetic order changes with the batch), and shows what removing it costs. Source: https://arxiv.org/abs/2612.11575 (verified 2026-12-08)

## 🔥 Stretch

- MIT 6.5940 [Lab 5: LLM deployment on a laptop](https://drive.google.com/drive/folders/1ZA9ZpLFHnEXr8sJ-e4lkJyMGvtoQ55A0) (TinyChat): run your own 4-bit kernels on your Mac.
- MIT 6.5940 [Lecture 15: Long-Context LLM](https://www.youtube.com/watch?v=q0WQyW1inqk) (1:08:41): KV-cache compression and sparse attention, where serving goes next.
- 🏢 The *Paged Tensor* talk (see 🏢 Internal), then Prabhu et al., [*vAttention*](https://arxiv.org/abs/2405.04437) (2024): paging with CUDA virtual memory instead of block tables.
- Add prefix caching to your `ContinuousBatcher` with D2's fixed hash chain, and count the prefill tokens saved on a workload whose prompts share a 1,000-token system prompt.
- Extend `speculative_verify` to a tree of drafts (several candidates per position, as SpecInfer and EAGLE-2 do) and keep the distribution test passing.
- The build's own stretch goals: BUILD.md §9.

## 🗓 Day by day

- **Mon (4.5 h):** CS336 Lecture 10 (1.5) · notes §0–3 (0.75) · Exercises 1–2 (0.75) · GPU MODE Lecture 58 (1.25) · DistServe card (0.25)
- **Tue (4.5 h):** notes §4 (0.5) · PagedAttention with the guide (1.5) · Exercises 6–7 (1.25) · Exercise 9 (0.5) · D2 (0.25) · Exercise 10, first pass (0.5)
- **Wed (4.5 h):** MIT Lecture 5 (1.25) · MIT Lecture 6 (1) · notes §5 (0.5) · Exercises 4–5 (1) · D1 (0.25) · Lab 4 Part A, Q1–2 (0.5)
- **Thu (4.5 h):** GPU MODE Lecture 22 (1.25) · notes §6–8 (0.25) · speculative decoding with the guide (1.25) · Exercises 3 and 8 (1.25) · Exercise 10, finish (0.25) · EAGLE-3 card (0.25)
- **Fri (4.5 h):** MIT Lecture 13 (1.25) · 🏢 AMLC tutorial and OPTIM, or the free GPU MODE alternative (1.5) · AWQ card (0.25) · vLLM docs (0.5) · Build part 1: the three `starter.py` TODOs and the laptop rehearsal (1)
- **Sat (9 h):** Lab 4 Part A Q3–4 and Part B (3.5) · Build part 2: rent the H100, run every sweep, the acceptance run and GSM8K, copy `out/` home and shut the pod down (5.5)
- **Sun (8.5 h):** Build part 3: `evaluate.py`, experiment log, write-up (4.5) · code reading (2) · interview drills (2)

Total: 40 h.

## ✅ Gate (all required before Week 24)

- [ ] `python check.py weeks/w23` shows ✅
- [ ] MIT 6.5940 Lab 4: `test_linear_quantize()` and `test_quantized_fc()` pass, and your Part B perplexities match the notebook's targets (17.15, above 100, 18.93, 17.92)
- [ ] `python weeks/w23/build/evaluate.py` prints `build target: PASS`, the pod is terminated, and your experiment log and write-up are in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Why is decode memory-bound and prefill compute-bound? Give the arithmetic intensity of each.
  2. How much memory does Qwen3-8B need in BF16 with an 8K context, and how many such sequences fit on an 80 GB GPU?
  3. Prove that speculative sampling outputs exactly the target distribution $p$.
  4. What do INT4 weight-only and FP8 W8A8 quantization each trade away, and when is each faster?
  5. What does PagedAttention fix, and how does copy-on-write make parallel sampling cheap?
  6. Why does TPOT rise with load, and what sets a server's maximum request rate?

## 🆘 Stuck?

- **`vllm serve` dies with a CUDA driver error:** the host's driver is older than R580. Terminate the pod and deploy on another host; `nvidia-smi` must show CUDA 13.0 or higher (BUILD.md §3.2).
- **The second server runs out of memory at start-up:** the first one is still alive. Run `stop_server`, then check that `nvidia-smi` lists no process before you start the next.
- **`evaluate.py` says keys are missing:** you ran the benchmark without `--percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99`, so there are no `p90_e2el_ms` keys. Rerun that sweep.
- **`summary.json` disagrees with vLLM:** the result file stores no success flag, so treat a request as successful only if its error string is empty *and* its output length is positive (vLLM writes 0 for a failed request); TPOT exists only for replies longer than one token; ITL is pooled over all requests; the standard deviation is the population one; and an empty list reports 0.
- **Your acceptance length is off by more than 2%:** use only the `_total` lines, sum each counter over engines, and remember the `1 +` for the bonus token: acceptance length is $1 + \Delta\text{accepted}/\Delta\text{drafts}$.
- **Exercise 8's distribution test fails narrowly:** after a rejection you must sample from $\max(0, p - q)$, renormalized, not from $p$; and compare $r \cdot q \le p$ instead of dividing by a $q$ that can be 0.
- **Exercise 10's trace doesn't match:** preempt from the *end* of the running list, put the preempted request at the *front* of the waiting queue, reset its computed tokens to 0, and admit nobody in a step that preempted.
- **Exercise 6 fails "out of memory changes nothing":** check that enough blocks are free *before* you take any, so a failed allocation leaves every table and reference count as it was.
- **Lab 4 runs out of GPU memory:** restart the Colab runtime between Part B questions; each one reloads OPT-1.3B.
- **GSM8K comes out far below the model cards:** you dropped `--apply_chat_template --fewshot_as_multiturn`; without them Qwen3 sees a raw prompt.
- **`check.py` is below 100%:** run `pytest weeks/w23 -k <name> -q`. Each assertion message names the likely mistake.
