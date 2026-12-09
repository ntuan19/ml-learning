# 🎤 Interview Drills

Every timed drill in the course, by week. **Coding** drills reuse the week's tests: delete your implementation, rewrite it from the blank function, then run the command (from the repo root) inside the time limit. **System-design** prompts start in Week 6; each has a model-answer outline in the week's `notes.md` (in the collapsed answers at the bottom unless a section is linked). **Whiteboard** drills are derivations you do out loud with no notes.

[How to run a mock interview](#how-to-run-a-mock-interview) is at the bottom.

---

## Phase 1: Foundations

### [w01](weeks/w01/README.md) · Linear algebra, matrix calculus, NumPy

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** PCA via SVD from a blank function | 20 | `pytest weeks/w01 -k pca_svd` |
| **Coding:** Backward pass of a broadcast matmul from a blank function | 25 | `pytest weeks/w01 -k matmul_backward` |

### [w02](weeks/w02/README.md) · Probability, statistics, maximum likelihood

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** Logistic regression by Newton's method with standard errors, from blank functions | 25 | `pytest weeks/w02 -k "newton or logistic_nll"` |
| **Coding:** Benjamini-Hochberg with adjusted p-values from a blank function | 15 | `pytest weeks/w02 -k bh_` |

### [w03](weeks/w03/README.md) · Classical ML

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** k-means++ seeding and Lloyd's algorithm from blank functions | 20 | `pytest weeks/w03 -k "kmeans or lloyd"` |
| **Coding:** Exact greedy split finding with missing values (XGBoost Algorithms 1 and 3) from a blank function | 30 | `pytest weeks/w03 -k "xgb_gain or xgb_split"` |

### [w04](weeks/w04/README.md) · Backprop from scratch

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** Scalar autograd engine (Value) from a blank class | 30 | `pytest weeks/w04 -k value` |
| **Coding:** Cross-entropy with ignore_index and label smoothing, forward and backward | 15 | `pytest weeks/w04 -k cross_entropy` |

### [w05](weeks/w05/README.md) · Training nets well, CNNs

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** conv2d as im2col with stride, padding, dilation and groups, from a blank function | 25 | `pytest weeks/w05 -k im2col` |
| **Coding:** AdamW and Adam + L2 from a blank class | 20 | `pytest weeks/w05 -k adam` |

## Phase 2: Sequence models

### [w06](weeks/w06/README.md) · Word vectors and RNN language models

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** Skip-gram pairs with a dynamic window and the SGNS loss from blank functions | 25 | `pytest weeks/w06 -k "skipgram_pairs or sgns_loss"` |
| **Coding:** One LSTM step in PyTorch's gate layout from memory | 10 | `pytest weeks/w06 -k lstm_cell` |
| **System design:** Next-word suggestions for a phone keyboard, on device and in many languages | 45 | Rubric and model-answer outline: [w06/notes.md](weeks/w06/notes.md#system-design-outline) |
| **Whiteboard:** Review against the model answer, then explain out loud why RNN gradients vanish and what clipping does and does not fix, with numbers from your build log | 40 | Check against [w06/notes.md](weeks/w06/notes.md) |

### [w07](weeks/w07/README.md) · Attention and Transformers

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** FlashAttention forward pass (online softmax) from a blank function | 30 | `pytest weeks/w07 -k flash_attention` |
| **Coding:** Masked scaled dot-product attention from a blank function | 20 | `pytest weeks/w07 -k sdpa` |
| **System design:** A translation service for customer product reviews in six languages | 45 | Rubric and model-answer outline: [w07/notes.md](weeks/w07/notes.md#system-design-outline) |

## Phase 3: Pretraining

### [w08](weeks/w08/README.md) · Tokenizer and Transformer LM

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** One EM step of the unigram tokenizer (forward-backward in log space) from a blank function | 25 | `pytest weeks/w08 -k test_em_` |
| **Coding:** Document-masked causal attention for packed sequences (warm-up) | 15 | `pytest weeks/w08 -k packed` |
| **System design:** Tokenizer and data-packing pipeline for pretraining a multilingual 8B model on 15T tokens | 45 | Rubric and model-answer outline: [w08/notes.md](weeks/w08/notes.md#system-design-outline) |

### [w09](weeks/w09/README.md) · Training loop, optimizers and the speed run

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** Newton-Schulz and Muon from a blank file | 30 | `pytest weeks/w09 -k "test_ns or (muon and not groups)"` |
| **Coding:** Token-weighted gradient accumulation and z-loss | 15 | `pytest weeks/w09 -k "test_accumulate or ce_z"` |
| **System design:** Plan a pretraining run on a fixed $2,000 H100 budget | 45 | Rubric and model-answer outline: [w09/notes.md](weeks/w09/notes.md#system-design-outline) |

### [w10](weeks/w10/README.md) · Systems: profiling, Triton FlashAttention, DDP

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** Log-sum-exp merge of split-KV attention results from a blank function | 15 | `pytest weeks/w10 -k merge_states` |
| **Coding:** Tiled FlashAttention forward with bottom-right causal masking from a blank function | 30 | `pytest weeks/w10 -k flash_forward` |
| **Whiteboard:** Derive the ring all-reduce time, the bus-bandwidth factor, and ZeRO's 2 Psi vs. 3 Psi communication | 15 | Check against [w10/notes.md](weeks/w10/notes.md) |
| **System design:** Pretrain a 7B dense model on 64 GPUs (8 nodes x 8 x 80 GB) in four weeks: choose the parallelism layout and show communication hides under compute | 45 | Rubric and model-answer outline: [w10/notes.md](weeks/w10/notes.md#system-design-outline) |

### [w11](weeks/w11/README.md) · Scaling laws and modern architectures

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** RoPE (both layouts) and GQA with a KV cache and QK-norm from blank functions | 30 | `pytest weeks/w11 -k "rope or gqa"` |
| **Coding:** DeepSeek-style routing and a sparse MoE layer from blank functions | 20 | `pytest weeks/w11 -k "route or moe_"` |
| **System design:** Ship an open-weight model that serves cheaply at 128K context with 4,096 GPUs for 60 days: dense or MoE, size, tokens and attention, with numbers | 45 | Rubric and model-answer outline: [w11/notes.md](weeks/w11/notes.md#system-design-outline) |

### [w12](weeks/w12/README.md) · Data: extraction, filtering, dedup

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** MinHash signatures, LSH banding and union-find dedup from blank functions | 30 | `pytest weeks/w12 -k "minhash or candidate or dedup_keep"` |
| **Coding:** A Bloom filter with optimal parameters and double hashing from blank functions | 20 | `pytest weeks/w12 -k bloom` |
| **Whiteboard:** Prove Pr[MinHash match] = Jaccard; derive the Bloom filter's optimal k and the LSH threshold | 25 | Check against [w12/notes.md](weeks/w12/notes.md) |
| **System design:** Turn one Common Crawl dump into an English pretraining corpus in a week on a CPU cluster, and prove the pipeline helps | 45 | Rubric and model-answer outline: [w12/notes.md](weeks/w12/notes.md#system-design-outline) |

## Phase 4: Post-training

### [w13](weeks/w13/README.md) · Post-training I: SFT, LoRA, chat data

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** tokenize_chat and sft_loss from blank functions | 25 | `pytest weeks/w13 -k "tokenize_chat or sft_loss"` |
| **Coding:** LoRALinear from a blank class | 20 | `pytest weeks/w13 -k lora_linear` |
| **System design:** A fine-tuning service where 500 enterprise customers each get their own model | 45 | Rubric and model-answer outline: [w13/notes.md](weeks/w13/notes.md#system-design-outline) |

### [w14](weeks/w14/README.md) · RL foundations

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** GAE with termination and truncation, and the masked PPO clipped loss with clipfrac and approx_kl, from blank functions | 30 | `pytest weeks/w14 -k "gae or ppo_clip"` |
| **Whiteboard:** Derive the policy gradient theorem with reward-to-go and a baseline, then the performance difference lemma and PPO's surrogate | 45 | Check against [w14/notes.md](weeks/w14/notes.md) |
| **System design:** RL post-training pipeline to raise a 7B code model's pass@1 on unit-tested problems (64 GPUs, two weeks) | 45 | Rubric and model-answer outline: [w14/notes.md](weeks/w14/notes.md#system-design-outline) |

### [w15](weeks/w15/README.md) · Reward models, PPO for LLMs, DPO

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** DPO loss with IPO and cDPO variants from a blank function | 20 | `pytest weeks/w15 -k "dpo_loss or dpo_gradient or ipo or dpo_label"` |
| **Coding:** Token-level GAE and PPO clipped losses from blank functions | 25 | `pytest weeks/w15 -k "token_gae or (ppo and not debug)"` |
| **System design:** Preference-tune an 8B customer-support assistant from 50,000 human comparisons, and prove it is better | 45 | Rubric and model-answer outline: [w15/notes.md](weeks/w15/notes.md#system-design-outline) |

### [w16](weeks/w16/README.md) · RL for reasoning: GRPO and verifiable rewards

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** On-policy GRPO training loop on a toy verifiable task from a blank function | 25 | `pytest weeks/w16 -k grpo_toy` |
| **Coding:** DAPO clip-higher token-level loss and the three KL estimators from blank functions | 20 | `pytest weeks/w16 -k "dapo_clip or dapo_token or dapo_padding or kl_estimator or k3_gradient"` |
| **System design:** RL with an execution-based verifier to improve a 7B text-to-SQL model | 45 | Rubric and model-answer outline: [w16/notes.md](weeks/w16/notes.md#system-design-outline) |

### [w17](weeks/w17/README.md) · The full pipeline: nanochat

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** On-policy distillation loss from a blank function | 25 | `pytest weeks/w17 -k on_policy` |
| **Coding:** nanochat chat rendering and loss mask from a blank function | 20 | `pytest weeks/w17 -k render_chat` |
| **System design:** A distilled 1B support-chat assistant on a $5,000 budget, with a contamination-checked evaluation | 45 | Rubric and model-answer outline: [w17/notes.md](weeks/w17/notes.md#system-design-outline) |

## Phase 5: Beyond text

### [w18](weeks/w18/README.md) · Diffusion and flow matching

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** The exact marginal velocity of a dataset, stable near t = 1, from a blank function | 25 | `pytest weeks/w18 -k marginal_velocity` |
| **Coding:** The DDPM posterior q(x_{t-1} \| x_t, x_0) from a blank function, then derive its variance out loud | 20 | `pytest weeks/w18 -k q_posterior` |
| **System design:** A product-image generation service: 1M images a day, p95 under 5 s, brand-safe | 45 | Rubric and model-answer outline: [w18/notes.md](weeks/w18/notes.md#system-design-outline) |

### [w19](weeks/w19/README.md) · ViT, CLIP and vision-language models

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** The CLIP loss and its gradient with no autograd, from a blank function | 25 | `pytest weeks/w19 -k clip_loss_backward` |
| **Coding:** Splice image tokens into a padded batch with masks and labels, from a blank function | 20 | `pytest weeks/w19 -k build_vlm_inputs` |
| **System design:** Multimodal product search over 200M images: p95 under 150 ms, fresh within an hour, plus photo Q&A | 45 | Rubric and model-answer outline: [w19/notes.md](weeks/w19/notes.md#system-design-outline) |

## Phase 6: Applied and production

### [w20](weeks/w20/README.md) · Prompting, embeddings, RAG

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** BM25 weights and reciprocal rank fusion from blank functions | 30 | `pytest weeks/w20 -k "bm25 or rrf"` |
| **System design:** A cited, permission-aware RAG assistant over 2 million internal documents | 45 | Rubric and model-answer outline: [w20/notes.md](weeks/w20/notes.md#system-design-outline) |
| **Whiteboard:** Derive the RAG-Sequence retriever gradient (prior minus posterior) | 30 | Check against [w20/notes.md](weeks/w20/notes.md) |

### [w21](weeks/w21/README.md) · Agents, tool use, MCP, context engineering

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** An MCP 2026-07-28 server over stdio from a blank function | 25 | `pytest weeks/w21 -k "mcp_server or serve_stdio"` |
| **Coding:** A JSON Schema argument validator with JSON semantics | 20 | `pytest weeks/w21 -k validate_args` |
| **System design:** A customer-support agent that issues refunds under policy, 50,000 conversations a day | 45 | Rubric and model-answer outline: [w21/notes.md](weeks/w21/notes.md#system-design-outline) |

### [w22](weeks/w22/README.md) · Evals

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** Cohen's kappa with linear and quadratic weights from a blank function | 20 | `pytest weeks/w22 -k kappa` |
| **Coding:** Paired comparison with clustered SE and the minimum detectable effect from a blank function | 25 | `pytest weeks/w22 -k "paired_diff or paired_se"` |
| **System design:** Evaluation system for a support assistant whose prompt or model changes every week: release gate and production monitoring | 45 | Rubric and model-answer outline: [w22/notes.md](weeks/w22/notes.md#system-design-outline) |
| **Whiteboard:** Warm-up: How to Ace AI Eval Interview Questions, then answer two of its questions out loud | 30 | Check against [w22/notes.md](weeks/w22/notes.md) |

### [w23](weeks/w23/README.md) · Inference and serving

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** Speculative sampling verification (Leviathan Algorithm 1), vectorized over the batch, from a blank function | 30 | `pytest weeks/w23 -k speculative_verify` |
| **Coding:** Paged KV-cache block manager with fork and copy-on-write from a blank class | 25 | `pytest weeks/w23 -k block_manager` |
| **System design:** Serve an 8B chat assistant at 2,000 requests per minute under p99 TTFT <= 1 s and median TPOT <= 30 ms at minimum cost | 45 | Rubric and model-answer outline: [w23/notes.md](weeks/w23/notes.md#system-design-outline) |
| **Review:** Check both drills and the design against the notes and redo what you missed | 20 | Check against [w23/notes.md](weeks/w23/notes.md) |

### [w24](weeks/w24/README.md) · MLOps and capstone

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** Unbiased MMD with a permutation test from blank functions | 25 | `pytest weeks/w24 -k mmd` |
| **Coding:** Paired one-sided release gate with slice checks from a blank function | 15 | `pytest weeks/w24 -k promotion_gate` |
| **System design:** Card-fraud scoring at 2,000 transactions per second with chargeback labels 30-90 days late | 45 | Rubric and model-answer outline: [w24/notes.md](weeks/w24/notes.md#system-design-outline) |

## Hardware track

### [h1](weeks/h1/README.md) · Rooflines and architecture

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** Occupancy from a blank function | 20 | `pytest weeks/h1 -k occupancy` |
| **Coding:** Three-parameter roofline fit from a blank function | 25 | `pytest weeks/h1 -k "fit_roofline or roofline_predict"` |
| **System design:** Decode capacity for Llama-3-70B: 8 x H100 nodes vs Trn2 instances, 4K and 32K context | 45 | Rubric and model-answer outline: [h1/notes.md](weeks/h1/notes.md#system-design-outline) |

### [h2](weeks/h2/README.md) · DL Systems I: the needle autograd framework

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** Hessian-vector product and top Hessian eigenvalue from blank functions | 20 | `pytest weeks/h2 -k "hvp or top_eigenvalue"` |
| **Coding:** Forward-mode AD with dual numbers from a blank class | 25 | `pytest weeks/h2 -k dual` |
| **System design:** A curvature and training-health monitor for a 7B-parameter pretraining run | 45 | Rubric and model-answer outline: [h2/notes.md](weeks/h2/notes.md#system-design-outline) |

### [h3](weeks/h3/README.md) · DL Systems II: NN library and CPU/CUDA backends

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** A caching allocator (rounding, pools, best-fit split, merge, OOM retry) from its docstring | 30 | `pytest weeks/h3 -k allocator` |
| **Coding:** View or copy: the strides of a reshape, from a blank function | 20 | `pytest weeks/h3 -k view_strides` |
| **System design:** PyTorch support for a new training accelerator | 45 | Rubric and model-answer outline: [h3/notes.md](weeks/h3/notes.md#system-design-outline) |

### [h4](weeks/h4/README.md) · CUDA basics

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** The reduce4 block reduction, bit-exact, from a blank function | 25 | `pytest weeks/h4 -k block_reduce_sum` |
| **System design:** Semantic search over 20M embeddings at 2,000 QPS on T4s: libraries vs custom kernels | 45 | Rubric and model-answer outline: [h4/notes.md](weeks/h4/notes.md#system-design-outline) |

### [h5](weeks/h5/README.md) · Fast matmul and Tensor Cores

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** Shared-memory swizzle and wavefront count from a blank function | 20 | `pytest weeks/h5 -k "swizzle or wavefronts"` |
| **Coding:** Stream-K partition and fixups | 25 | `pytest weeks/h5 -k stream_k` |
| **System design:** The GEMM backend of an LLM inference service on H100 and B200 | 60 | Rubric and model-answer outline: [h5/notes.md](weeks/h5/notes.md#system-design-outline) |

### [h6](weeks/h6/README.md) · Triton and FlashAttention in depth

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** The deterministic FlashAttention backward from a blank function | 45 | `pytest weeks/h6 -k flash_backward` |
| **Coding:** The FlashAttention-2 forward with tile skipping (if time is left) | 30 | `pytest weeks/h6 -k flash_forward` |
| **Whiteboard:** Derive dS = P * (dP - D), count backward matmuls (5 vs 7), and the H100 exponential bottleneck | 15 | Check against [h6/notes.md](weeks/h6/notes.md) |
| **System design:** Attention kernels, numerics and scheduling for a 30B GQA model at 128k context on H100s and B200s, with reproducible gradients for RL | 45 | Rubric and model-answer outline: [h6/notes.md](weeks/h6/notes.md#system-design-outline) |

### [h7](weeks/h7/README.md) · TPU and Trainium

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** Weight-stationary systolic array from the docstrings | 25 | `pytest weeks/h7 -k "skew or ws_"` |
| **Coding:** Tensor Engine cost model | 15 | `pytest weeks/h7 -k test_te_` |
| **System design:** Serve an 8B decoder at bf16 on Trainium2 with p99 40 ms per token and 20,000 tokens/s | 60 | Rubric and model-answer outline: [h7/notes.md](weeks/h7/notes.md#system-design-outline) |

### [h8](weeks/h8/README.md) · Multi-chip and efficient ML

| Drill | Minutes | Run or check |
|---|---|---|
| **Coding:** Vocabulary-parallel cross-entropy from a blank function | 25 | `pytest weeks/h8 -k vocab_parallel` |
| **Coding:** Ring all-reduce simulation, step by step | 20 | `pytest weeks/h8 -k ring_allreduce_sim` |
| **System design:** Training-parallelism plan for a 70B dense model on 1,024 H100s | 75 | Rubric and model-answer outline: [h8/notes.md](weeks/h8/notes.md) |

---

## How to run a mock interview

A mock is a dress rehearsal: same clock, same pressure, no notes. Do one every few weeks, and a full loop before any real interview.

1. **Pick the drills cold.** Choose one or two coding drills and one system-design prompt from weeks you finished at least two weeks ago, so you're recalling, not repeating. A good loop is 2 coding (20–30 min each) + 1 design (45 min) + 1 whiteboard derivation (15 min).
2. **Reset the code.** Make a scratch copy of the week (or stash your work), delete the body of the function you'll write, and leave only the signature and docstring. Don't open `solutions/`.
3. **Set a hard timer and talk.** Say your plan out loud before you type: inputs, shapes, edge cases, complexity. Interviewers grade your reasoning as much as the code. When the timer ends, stop and run the command from the table. A pass after the limit counts as a miss.
4. **System design: follow the rubric.** Spend about 5 minutes on requirements and numbers (traffic, latency, budget), then cover data, model, training, evaluation, serving, cost and risks, in that order. Draw the data flow. Do the back-of-the-envelope math (FLOPs, memory, tokens per second, dollars) on paper.
5. **Grade yourself honestly.** Compare against the outline in the week's `notes.md`. Score each rubric area 0–2 and write down the one thing you missed. Redo any coding drill you failed within 48 hours.
6. **Use a partner when you can.** A teammate plays interviewer: they read the prompt, push on one weak spot ("what if traffic is 10× higher?"), and keep time. Swap roles next time; interviewing someone else teaches you what good answers sound like.
7. **Track it.** Keep a short log: date, drill, time taken, pass or fail, what you missed. The weak spots go into your next week's review.

The written exams in [exams/](exams/) (`e1`–`e4` and `hw`) make good full-length mocks for the theory side.

