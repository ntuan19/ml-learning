# 📅 The Schedule

This is the course schedule: what you do each week, and when. How a week works, grading, setup, compute and safety are in [README.md](README.md). **Each Monday, open the week's README, read 💡 Big idea first, then follow 🗓 Day by day.**

Label key: 🆓 free · 💲 paid (a free alternative is always listed) · 🏢 Amazon-internal · ⭐ do this one if you're short on time · 🔥 stretch (beyond the 40 h)

**Jump to:** [1. Roadmap](#1-roadmap) · [2. Calendar](#2-calendar) · [3. Week by week](#3-week-by-week) · [4. Phase checkpoints](#4-phase-checkpoints) · [How to shift the dates](#how-to-shift-the-dates)

---

## 1. Roadmap

32 weeks at about 40 h each: 24 core weeks, then 8 hardware weeks. Every row links to the week's guide. 💲 marks the six rented-GPU builds (about $185 in total; see [README.md](README.md#-compute-and-the-gpu-budget)).

| Week | Dates | Topic | ⭐ Main resource | 🎓 University assignment | 🛠 Build target | 📝 Exam |
|---|---|---|---|---|---|---|
| **Phase 1: Foundations** | | | | | | |
| [1](weeks/w01/README.md) | Dec 14 – Dec 20, 2026 | Linear algebra, matrix calculus, NumPy | 3Blue1Brown, *Essence of Linear Algebra* | Tensor Puzzles (all 21); CS229 review notes | Least squares 3 ways + PCA: within 1e-6 of sklearn |  |
| [2](weeks/w02/README.md) | Dec 21 – Dec 27, 2026 | Probability, statistics, maximum likelihood | Stanford CS229 (Ng, Autumn 2018) lectures | MIT 18.05 problem sets (selected); CS229 notes | MLE/MAP, A/B simulator, logistic SEs: 27/27 checks |  |
| [3](weeks/w03/README.md) | Dec 28 – Jan 3, 2027 | Classical ML | CS229 lectures: kernels, trees, boosting, EM | UW CSE 446 HW3–HW4 (selected) | House Prices: 5-fold CV RMSLE ≤ 0.125 |  |
| [4](weeks/w04/README.md) | Jan 4 – Jan 10, 2027 | Backprop from scratch | Karpathy, *building micrograd* | CS231n A1 (full) | Own autograd: MNIST ≥ 98% |  |
| [5](weeks/w05/README.md) | Jan 11 – Jan 17, 2027 | Training nets well, CNNs | CS231n Lectures 5–6 (CNNs) | CS231n A2 Q1–Q4 | airbench-style CIFAR-10: ≥ 93.90%, ≤ 1.5× airbench time | [E1](exams/e1/exam.md), Sun Jan 17 |
| **Phase 2: Sequence models** | | | | | | |
| [6](weeks/w06/README.md) | Jan 18 – Jan 24, 2027 | Word vectors and RNN language models | CS224n (Spring 2024) lectures | CS224n A1–A2 | word2vec analogies ≥ 0.33; char LSTM ≤ 1.60 nats |  |
| [7](weeks/w07/README.md) | Jan 25 – Jan 31, 2027 | Attention and Transformers | Karpathy, *Let's build GPT* | CS224n A3; CS231n A3 Q1 | Shakespeare GPT: val loss ≤ 1.5 + 4 ablations |  |
| **Phase 3: Pretraining** | | | | | | |
| [8](weeks/w08/README.md) | Feb 1 – Feb 7, 2027 | Tokenizer and Transformer LM | CS336 Spring 2026, Lectures 1–3 | CS336 A1, part 1 (BPE, tokenizer, modules) | BPE: 4.1169 ± 0.01 bytes/token, ≥ 2 MB/s |  |
| [9](weeks/w09/README.md) | Feb 8 – Feb 14, 2027 | Training loop, optimizers and the speed run | Karpathy, *Let's reproduce GPT-2 (124M)* | CS336 A1, part 2 (training) | TinyStories ≤ 1.45, OWT ≤ 5.00, speed run ≤ 3.28 💲 |  |
| [10](weeks/w10/README.md) | Feb 15 – Feb 21, 2027 | Systems: profiling, Triton FlashAttention, DDP | CS336 Lectures 5–7 (GPUs, kernels, parallelism) | CS336 A2 (systems) | DDP + ZeRO-1: bus BW 0.9–1.25× NCCL 💲 |  |
| [11](weeks/w11/README.md) | Feb 22 – Feb 28, 2027 | Scaling laws and modern architectures | CS336 Lecture 9: Scaling laws | CS336 A3 (`chinchilla_isoflops`) | Modern blocks + MoE; predict held-out loss within 5% |  |
| [12](weeks/w12/README.md) | Mar 1 – Mar 7, 2027 | Data: extraction, filtering, dedup | CS336 Lectures 13–14: Data | CS336 A4 (data) | Filtered beats unfiltered (≥ 3 sd, p = 0.05) | [E2](exams/e2/exam.md), Sun Mar 7 |
| **Phase 4: Post-training** | | | | | | |
| [13](weeks/w13/README.md) | Mar 8 – Mar 14, 2027 | Post-training I: SFT, LoRA, chat data | CS336 Lecture 15: Mid/post-training | CS336 A5 supplement (SFT sections) | LoRA SFT of Qwen2.5-0.5B: IFEval ≥ +8.0 pts |  |
| [14](weeks/w14/README.md) | Mar 15 – Mar 21, 2027 | RL foundations | CS285 Lectures 2, 5, 6 | CS285 HW1–HW2 | PPO on LunarLander: return ≥ 200 |  |
| [15](weeks/w15/README.md) | Mar 22 – Mar 28, 2027 | Reward models, PPO for LLMs, DPO | Lambert, *RLHF Book* course; CS336 | CS336 A5 supplement (`look_at_hh`, `dpo_loss`) | RM accuracy ≥ 0.68; DPO win rate > 0.5 |  |
| [16](weeks/w16/README.md) | Mar 29 – Apr 4, 2027 | RL for reasoning: GRPO and verifiable rewards | CS336 RL lectures; Lambert, *RLHF Book* course | CS336 A5 (full) | GRPO on GSM8K: ≥ 25% over 4 seeds 💲 |  |
| [17](weeks/w17/README.md) | Apr 5 – Apr 11, 2027 | The full pipeline: nanochat | Karpathy, *Deep Dive into LLMs like ChatGPT* | *nanochat* (public graded alternative) | nanochat: CORE ≥ 0.250, ChatCORE ≥ 0.20 💲 | [E3](exams/e3/exam.md), Sun Apr 11 |
| **Phase 5: Beyond text** | | | | | | |
| [18](weeks/w18/README.md) | Apr 12 – Apr 18, 2027 | Diffusion and flow matching | MIT 6.S184 (IAP 2026), Lectures 1–3 | MIT 6.S184 Labs 1–3; CS231n A3 Q3 (DDPM) | Flow matching CIFAR-10: FID-50k ≤ 4.8 |  |
| [19](weeks/w19/README.md) | Apr 19 – Apr 25, 2027 | ViT, CLIP and vision-language models | CS231n Lectures 8, 12, 16 | CS231n A3 Q2 and Q4 (SSL, CLIP/DINO) | CLIP Pets zero-shot ≥ 0.860; projector R@1 ≥ 0.20 |  |
| **Phase 6: Applied and production** | | | | | | |
| [20](weeks/w20/README.md) | Apr 26 – May 2, 2027 | Prompting, embeddings, RAG | Stanford CS329Z, Lectures 2–3 | CS329Z A1, Part 1 | SciFact RAG: recall@5 ≥ 0.795, nDCG@10 ≥ 0.740 |  |
| [21](weeks/w21/README.md) | May 3 – May 9, 2027 | Agents, tool use, MCP, context engineering | CMU 11-768 *AI Agents*, Lectures 1–2 | CMU 11-768 A1, Parts 1–2 | HotpotQA agent + MCP: 13/13, recall@8 ≥ 0.80, EM ≥ 0.30 |  |
| [22](weeks/w22/README.md) | May 10 – May 16, 2027 | Evals | Schoelkopf, *A Deep Dive on LLM Evaluation*; CS336 evaluation lecture | AI Evals *recipe-chatbot* HW2–HW3 | LLM judge: Cohen's κ ≥ 0.40 vs experts |  |
| [23](weeks/w23/README.md) | May 17 – May 23, 2027 | Inference and serving | CS336 inference lecture; MIT 6.5940 (Fall 2026) | MIT 6.5940 Lab 4 (quantization) | Qwen3-8B 4 ways: FP8/INT4/EAGLE-3 gains 💲 |  |
| [24](weeks/w24/README.md) | May 24 – May 30, 2027 | MLOps and capstone | CMU *ML in Production* Lectures 11, 13, 17 | CMU MLiP Lab 9 (DVC, MLflow) | Capstone: release gate, drift monitor PASS | [E4](exams/e4/exam.md), Sun May 30 |
| **Hardware track** | | | | | | |
| [H1](weeks/h1/README.md) | May 31 – Jun 6, 2027 | Rooflines and architecture | Stanford CS149 lectures | CS149 A1 | Roofline fit; predictions within 3× |  |
| [H2](weeks/h2/README.md) | Jun 7 – Jun 13, 2027 | DL Systems I: the needle autograd framework | DLSys Lectures 4–5 (autodiff) | DLSys HW0–HW1 | needle MNIST ≤ 2.1% error; sharpness within 5% |  |
| [H3](weeks/h3/README.md) | Jun 14 – Jun 20, 2027 | DL Systems II: NN library and CPU/CUDA backends | DLSys Lectures 7, 8, 11 | DLSys HW2–HW3 | needle MLP-ResNet ≥ 96.7% on own backend |  |
| [H4](weeks/h4/README.md) | Jun 21 – Jun 27, 2027 | CUDA basics | GPU MODE Lectures 1–3 | GPU Puzzles; 5 LeetGPU challenges | 4 CUDA kernels; tiled ≥ 1.30× naive |  |
| [H5](weeks/h5/README.md) | Jun 28 – Jul 4, 2027 | Fast matmul and Tensor Cores | GPU MODE Lecture 45: *Outperforming cuBLAS on H100* | MIT 6.S894 Labs 9–10 | H100 BF16 GEMM ≥ 0.70× cuBLAS 💲 |  |
| [H6](weeks/h6/README.md) | Jul 5 – Jul 11, 2027 | Triton and FlashAttention in depth | GPU MODE Lectures 14 and 29 (Triton) | Triton Puzzles; KernelBench; CS336 A2 FA2 backward | Triton FA2 fwd+bwd: ≥ 0.5×/0.4× SDPA |  |
| [H7](weeks/h7/README.md) | Jul 12 – Jul 18, 2027 | TPU and Trainium | Patterson, *Evaluation of the TPU* | CS149 A4 (Trainium) | Systolic simulator exact cycles; NKI kernel |  |
| [H8](weeks/h8/README.md) | Jul 19 – Jul 25, 2027 | Multi-chip and efficient ML | MIT 6.5940 (Fall 2026) | MIT 6.5940 Lab 2 (pruning); 🔥 DLSys HW4 | Ring all-reduce ≤ 0.8× naive; TP serving design | [HW](exams/hw/exam.md), Sun Jul 25 |

---

## 2. Calendar

Week 1 starts **Monday 2026-12-14**. Each week runs Monday to Sunday; the core (Weeks 1–24) is followed directly by the hardware track (H1–H8). Every date below was computed, not typed by hand.

- 📝 **Exam days** are the Sundays of Weeks 5, 12, 17, 24 and H8. The 3-hour exam comes out of that week's build time.
- 🕯 **Light weeks** contain Dec 25, Jan 1 or a US federal holiday (the actual date or the observed day off). Plan for them to slip: if they do, shift everything after them by a week (see [How to shift the dates](#how-to-shift-the-dates)). Don't skip the gate to catch up.

| # | Week | Monday | Sunday | Notes |
|---|---|---|---|---|
| 1 | [Week 1](weeks/w01/README.md): Linear algebra, matrix calculus, NumPy | 2026-12-14 | 2026-12-20 |  |
| 2 | [Week 2](weeks/w02/README.md): Probability, statistics, maximum likelihood | 2026-12-21 | 2026-12-27 | 🕯 **Light week, may slip:** Christmas Day (Fri Dec 25) |
| 3 | [Week 3](weeks/w03/README.md): Classical ML | 2026-12-28 | 2027-01-03 | 🕯 **Light week, may slip:** New Year's Day (Fri Jan 1) |
| 4 | [Week 4](weeks/w04/README.md): Backprop from scratch | 2027-01-04 | 2027-01-10 |  |
| 5 | [Week 5](weeks/w05/README.md): Training nets well, CNNs | 2027-01-11 | 2027-01-17 | 📝 **Exam 1 · Foundations** on Sun Jan 17 ([exam](exams/e1/exam.md)) |
| 6 | [Week 6](weeks/w06/README.md): Word vectors and RNN language models | 2027-01-18 | 2027-01-24 | 🕯 **Light week, may slip:** Martin Luther King Jr. Day (Mon Jan 18) |
| 7 | [Week 7](weeks/w07/README.md): Attention and Transformers | 2027-01-25 | 2027-01-31 |  |
| 8 | [Week 8](weeks/w08/README.md): Tokenizer and Transformer LM | 2027-02-01 | 2027-02-07 |  |
| 9 | [Week 9](weeks/w09/README.md): Training loop, optimizers and the speed run | 2027-02-08 | 2027-02-14 |  |
| 10 | [Week 10](weeks/w10/README.md): Systems: profiling, Triton FlashAttention, DDP | 2027-02-15 | 2027-02-21 | 🕯 **Light week, may slip:** Presidents Day (Mon Feb 15) |
| 11 | [Week 11](weeks/w11/README.md): Scaling laws and modern architectures | 2027-02-22 | 2027-02-28 |  |
| 12 | [Week 12](weeks/w12/README.md): Data: extraction, filtering, dedup | 2027-03-01 | 2027-03-07 | 📝 **Exam 2 · Sequence models and pretraining** on Sun Mar 7 ([exam](exams/e2/exam.md)) |
| 13 | [Week 13](weeks/w13/README.md): Post-training I: SFT, LoRA, chat data | 2027-03-08 | 2027-03-14 |  |
| 14 | [Week 14](weeks/w14/README.md): RL foundations | 2027-03-15 | 2027-03-21 |  |
| 15 | [Week 15](weeks/w15/README.md): Reward models, PPO for LLMs, DPO | 2027-03-22 | 2027-03-28 |  |
| 16 | [Week 16](weeks/w16/README.md): RL for reasoning: GRPO and verifiable rewards | 2027-03-29 | 2027-04-04 |  |
| 17 | [Week 17](weeks/w17/README.md): The full pipeline: nanochat | 2027-04-05 | 2027-04-11 | 📝 **Exam 3 · Post-training** on Sun Apr 11 ([exam](exams/e3/exam.md)) |
| 18 | [Week 18](weeks/w18/README.md): Diffusion and flow matching | 2027-04-12 | 2027-04-18 |  |
| 19 | [Week 19](weeks/w19/README.md): ViT, CLIP and vision-language models | 2027-04-19 | 2027-04-25 |  |
| 20 | [Week 20](weeks/w20/README.md): Prompting, embeddings, RAG | 2027-04-26 | 2027-05-02 |  |
| 21 | [Week 21](weeks/w21/README.md): Agents, tool use, MCP, context engineering | 2027-05-03 | 2027-05-09 |  |
| 22 | [Week 22](weeks/w22/README.md): Evals | 2027-05-10 | 2027-05-16 |  |
| 23 | [Week 23](weeks/w23/README.md): Inference and serving | 2027-05-17 | 2027-05-23 |  |
| 24 | [Week 24](weeks/w24/README.md): MLOps and capstone | 2027-05-24 | 2027-05-30 | 📝 **Exam 4 (final)** on Sun May 30 ([exam](exams/e4/exam.md)) |
| 25 | [Week H1](weeks/h1/README.md): Rooflines and architecture | 2027-05-31 | 2027-06-06 | 🕯 **Light week, may slip:** Memorial Day (Mon May 31) |
| 26 | [Week H2](weeks/h2/README.md): DL Systems I: the needle autograd framework | 2027-06-07 | 2027-06-13 |  |
| 27 | [Week H3](weeks/h3/README.md): DL Systems II: NN library and CPU/CUDA backends | 2027-06-14 | 2027-06-20 | 🕯 **Light week, may slip:** Juneteenth (Sat Jun 19, observed Fri Jun 18) |
| 28 | [Week H4](weeks/h4/README.md): CUDA basics | 2027-06-21 | 2027-06-27 |  |
| 29 | [Week H5](weeks/h5/README.md): Fast matmul and Tensor Cores | 2027-06-28 | 2027-07-04 | 🕯 **Light week, may slip:** Independence Day (Sun Jul 4; observed Mon Jul 5, the week after) |
| 30 | [Week H6](weeks/h6/README.md): Triton and FlashAttention in depth | 2027-07-05 | 2027-07-11 | 🕯 **Light week, may slip:** Independence Day observed (Mon Jul 5; the holiday is Sun Jul 4) |
| 31 | [Week H7](weeks/h7/README.md): TPU and Trainium | 2027-07-12 | 2027-07-18 |  |
| 32 | [Week H8](weeks/h8/README.md): Multi-chip and efficient ML | 2027-07-19 | 2027-07-25 | 📝 **Hardware exam** on Sun Jul 25 ([exam](exams/hw/exam.md)) |

**Milestones:** core ends with Exam 4 on **Sun May 30, 2027**; the hardware track and the course end with the hardware exam on **Sun Jul 25, 2027**.

### How to shift the dates

- **Starting later:** keep the order and the Monday-to-Sunday rhythm. If you start on Monday *S*, Week *n* (counting H1 as 25 … H8 as 32) runs from *S* + 7(*n* − 1) days to *S* + 7*n* − 1 days, and each exam is on that week's Sunday. Re-check the light weeks for your new dates; the holidays move relative to the weeks.
- **Slipping mid-course** (a light week, a review week after a failed exam, illness): push every later week back by the same number of weeks. Nothing else changes.
- **The 20 h/week variant:** each course week takes two calendar weeks (64 calendar weeks). Starting Monday 2026-12-14, you finish on **Sun Mar 5, 2028**; Week *n* starts on *S* + 14(*n* − 1) days.
- To recompute the whole calendar for a new start date:

```bash
python -c "import datetime as d; s=d.date(2027,1,4); ids=[f'W{i}' for i in range(1,25)]+[f'H{i}' for i in range(1,9)]; [print(w, s+d.timedelta(7*k), s+d.timedelta(7*k+6)) for k,w in enumerate(ids)]"
```

(Change `2027,1,4` to your first Monday; use `14*k` and `14*k+13` for the 20 h/week variant.)

---

## 3. Week by week

One paragraph per week. Each links the week guide (start there), the lecture notes and the build handout.

### Phase 1: Foundations

**[Week 1 · Linear algebra, matrix calculus, NumPy](weeks/w01/README.md)** (Dec 14 – Dec 20). Linear algebra as geometry, matrix calculus done by hand, and numerically stable NumPy. You solve Tensor Puzzles, read the CS229 review notes, and fit least squares three ways (factorization, gradient descent, Newton) plus PCA, all matched to scikit-learn to 1e-6. [Guide](weeks/w01/README.md) · [Notes](weeks/w01/notes.md) · [Build handout](weeks/w01/build/BUILD.md)

**[Week 2 · Probability, statistics, maximum likelihood](weeks/w02/README.md)** (Dec 21 – Dec 27, 🕯 light week). Maximum likelihood as the principle behind every loss, and how much to trust an estimate: MLE and MAP, Fisher information, Wald intervals, multiple testing and the danger of peeking at A/B tests. The build checks your logistic-regression standard errors against scikit-learn and your A/B simulator against published boundaries. [Guide](weeks/w02/README.md) · [Notes](weeks/w02/notes.md) · [Build handout](weeks/w02/build/BUILD.md)

**[Week 3 · Classical ML](weeks/w03/README.md)** (Dec 28 – Jan 3, 🕯 light week). The classical toolbox as a set of bias–variance knobs: kernels and SVMs, trees, boosting, k-means, EM and PCA, with UW CSE 446 problems and the XGBoost and double-descent papers. The build is House Prices end to end, graded by its own cross-validation loop. [Guide](weeks/w03/README.md) · [Notes](weeks/w03/notes.md) · [Build handout](weeks/w03/build/BUILD.md)

**[Week 4 · Backprop from scratch](weeks/w04/README.md)** (Jan 4 – Jan 10). Backprop as the chain rule run backwards over a recorded graph. You do CS231n A1 in full, write your own autograd engine (micrograd style, but matched to PyTorch on seven graphs), and train an MNIST MLP to 98%. [Guide](weeks/w04/README.md) · [Notes](weeks/w04/notes.md) · [Build handout](weeks/w04/build/BUILD.md)

**[Week 5 · Training nets well, CNNs](weeks/w05/README.md)** (Jan 11 – Jan 17). Training craft: normalization, initialization, optimizers, regularization and CNNs, with CS231n A2. The build reimplements the airbench CIFAR-10 speed run on a free T4 and ablates each trick. **Exam 1 on Sunday.** [Guide](weeks/w05/README.md) · [Notes](weeks/w05/notes.md) · [Build handout](weeks/w05/build/BUILD.md)

### Phase 2: Sequence models

**[Week 6 · Word vectors and RNN language models](weeks/w06/README.md)** (Jan 18 – Jan 24, 🕯 light week). Word vectors and recurrent language models: count-based and prediction-based embeddings, word2vec gradients, and the Bengio neural LM, with CS224n A1–A2. You train word2vec on text8 and a character LSTM on Tiny Shakespeare. [Guide](weeks/w06/README.md) · [Notes](weeks/w06/notes.md) · [Build handout](weeks/w06/build/BUILD.md)

**[Week 7 · Attention and Transformers](weeks/w07/README.md)** (Jan 25 – Jan 31). Attention and the Transformer, derived and built: scaled dot-product attention, multi-head shapes, position encodings and the FlashAttention backward identity. CS224n A3 and CS231n A3 Q1 come with it, and the build is a Shakespeare GPT with four honest ablations. [Guide](weeks/w07/README.md) · [Notes](weeks/w07/notes.md) · [Build handout](weeks/w07/build/BUILD.md)

### Phase 3: Pretraining

**[Week 8 · Tokenizer and Transformer LM](weeks/w08/README.md)** (Feb 1 – Feb 7). The start of CS336. Tokenization (byte-level BPE) and the Transformer LM's modules, A1 part 1, with the GPT-2 and BPE papers. Your tokenizer must hit the reference compression and throughput exactly. [Guide](weeks/w08/README.md) · [Notes](weeks/w08/notes.md) · [Build handout](weeks/w08/build/BUILD.md)

**[Week 9 · Training loop, optimizers and the speed run](weeks/w09/README.md)** (Feb 8 – Feb 14). The training loop as a factory line: AdamW, schedules (including WSD), clipping, checkpointing and Muon, with CS336 A1 part 2. You train on TinyStories and OWT, then reproduce the *modded-nanogpt* speed run on rented H100s (💲 about $15). [Guide](weeks/w09/README.md) · [Notes](weeks/w09/notes.md) · [Build handout](weeks/w09/build/BUILD.md)

**[Week 10 · Systems: profiling, Triton FlashAttention, DDP](weeks/w10/README.md)** (Feb 15 – Feb 21, 🕯 light week). Systems: profiling, mixed precision, FlashAttention-2 in Triton, DDP and optimizer-state sharding (CS336 A2 in full). The build measures all-reduce bandwidth, overlap and ZeRO-1 memory on 4 GPUs and checks them against a model (💲 about $14). [Guide](weeks/w10/README.md) · [Notes](weeks/w10/notes.md) · [Build handout](weeks/w10/build/BUILD.md)

**[Week 11 · Scaling laws and modern architectures](weeks/w11/README.md)** (Feb 22 – Feb 28). Scaling laws and the modern architecture: Chinchilla, RoPE, RMSNorm, SwiGLU, GQA, MLA and MoE (CS336 A3's IsoFLOP problem). You modernize your model, fit a scaling law, and predict the loss of a run before you train it. [Guide](weeks/w11/README.md) · [Notes](weeks/w11/notes.md) · [Build handout](weeks/w11/build/BUILD.md)

**[Week 12 · Data: extraction, filtering, dedup](weeks/w12/README.md)** (Mar 1 – Mar 7). Pretraining data: extraction, language ID, quality and toxicity filters, MinHash dedup (CS336 A4), with FineWeb and DCLM. The build proves, with a permutation test, that your filtered data beats unfiltered data at equal tokens. **Exam 2 on Sunday.** [Guide](weeks/w12/README.md) · [Notes](weeks/w12/notes.md) · [Build handout](weeks/w12/build/BUILD.md)

### Phase 4: Post-training

**[Week 13 · Post-training I: SFT, LoRA, chat data](weeks/w13/README.md)** (Mar 8 – Mar 14). Post-training I: chat templates, loss masking, SFT and LoRA, with Tülu 3 and LoRA as deep papers. You LoRA-tune Qwen2.5-0.5B on a free T4 and must gain 8 IFEval points with a bootstrap interval above zero. [Guide](weeks/w13/README.md) · [Notes](weeks/w13/notes.md) · [Build handout](weeks/w13/build/BUILD.md)

**[Week 14 · RL foundations](weeks/w14/README.md)** (Mar 15 – Mar 21). RL foundations: imitation learning, DAgger, policy gradients, actor-critic, GAE and PPO, with CS285 HW1–HW2. The build is PPO from scratch on LunarLander, held to the Gymnasium solved threshold. [Guide](weeks/w14/README.md) · [Notes](weeks/w14/notes.md) · [Build handout](weeks/w14/build/BUILD.md)

**[Week 15 · Reward models, PPO for LLMs, DPO](weeks/w15/README.md)** (Mar 22 – Mar 28). Reward models and preference optimization: Bradley–Terry, RLHF with PPO and a KL leash, and DPO derived from the KL-constrained objective. You train a reward model on a public preference set, then DPO your Week 13 model. [Guide](weeks/w15/README.md) · [Notes](weeks/w15/notes.md) · [Build handout](weeks/w15/build/BUILD.md)

**[Week 16 · RL for reasoning: GRPO and verifiable rewards](weeks/w16/README.md)** (Mar 29 – Apr 4). RL for reasoning with verifiable rewards: GRPO, DeepSeek-R1, DAPO, Dr. GRPO and GSPO, with CS336 A5 in full. The build runs GRPO on GSM8K with OLMo-2-1B on rented B200s (💲 about $39). [Guide](weeks/w16/README.md) · [Notes](weeks/w16/notes.md) · [Build handout](weeks/w16/build/BUILD.md)

**[Week 17 · The full pipeline: nanochat](weeks/w17/README.md)** (Apr 5 – Apr 11). The full pipeline with *nanochat*: tokenizer → pretraining → midtraining → SFT → RL, then auditing it (noise, contamination, distillation). You run the speedrun on 8×H100 (💲 about $92) and write the analysis. **Exam 3 on Sunday.** [Guide](weeks/w17/README.md) · [Notes](weeks/w17/notes.md) · [Build handout](weeks/w17/build/BUILD.md)

### Phase 5: Beyond text

**[Week 18 · Diffusion and flow matching](weeks/w18/README.md)** (Apr 12 – Apr 18). Diffusion and flow matching from the SDE view, with MIT 6.S184's labs and CS231n's DDPM notebook. You reproduce a published CIFAR-10 flow-matching FID, then train your own model. [Guide](weeks/w18/README.md) · [Notes](weeks/w18/notes.md) · [Build handout](weeks/w18/build/BUILD.md)

**[Week 19 · ViT, CLIP and vision-language models](weeks/w19/README.md)** (Apr 19 – Apr 25). ViT, CLIP and vision-language models: patches as tokens, contrastive training, and LLaVA-style projectors, with CS231n A3's SSL and CLIP/DINO notebooks. The build evaluates zero-shot CLIP on Pets and trains a projector onto a 135M LM. [Guide](weeks/w19/README.md) · [Notes](weeks/w19/notes.md) · [Build handout](weeks/w19/build/BUILD.md)

### Phase 6: Applied and production

**[Week 20 · Prompting, embeddings, RAG](weeks/w20/README.md)** (Apr 26 – May 2). Prompting, embeddings and retrieval: BM25, dense retrieval, late interaction (ColBERT) and RAG, with Stanford CS329Z. The build is hybrid retrieval with a reranker on SciFact. [Guide](weeks/w20/README.md) · [Notes](weeks/w20/notes.md) · [Build handout](weeks/w20/build/BUILD.md)

**[Week 21 · Agents, tool use, MCP, context engineering](weeks/w21/README.md)** (May 3 – May 9). Agents as a model in a loop: tool use, ReAct, Toolformer, MCP and context engineering, with CMU 11-768 A1. You build a HotpotQA research agent with tools and your own MCP server. [Guide](weeks/w21/README.md) · [Notes](weeks/w21/notes.md) · [Build handout](weeks/w21/build/BUILD.md)

**[Week 22 · Evals](weeks/w22/README.md)** (May 10 – May 16). Evals as measurement: exact match, pass@k, log-likelihood, LLM-as-judge, contamination and error bars, with the AI Evals homework. Your judge must agree with human experts (Cohen's κ) better than a length baseline. [Guide](weeks/w22/README.md) · [Notes](weeks/w22/notes.md) · [Build handout](weeks/w22/build/BUILD.md)

**[Week 23 · Inference and serving](weeks/w23/README.md)** (May 17 – May 23). Inference and serving: KV caches, PagedAttention, quantization (MIT 6.5940 Lab 4), speculative decoding and EAGLE-3, disaggregation. You serve Qwen3-8B four ways with vLLM and map the throughput–latency frontier (💲 about $15). [Guide](weeks/w23/README.md) · [Notes](weeks/w23/notes.md) · [Build handout](weeks/w23/build/BUILD.md)

**[Week 24 · MLOps and capstone](weeks/w24/README.md)** (May 24 – May 30). MLOps and the capstone: versioning, release gates, monitoring and drift, with CMU MLiP Lab 9 and the ML technical-debt paper. You ship one model change the way a production team would. **Exam 4 (final) on Sunday.** [Guide](weeks/w24/README.md) · [Notes](weeks/w24/notes.md) · [Build handout](weeks/w24/build/BUILD.md)

### Hardware track

**[Week H1 · Rooflines and architecture](weeks/h1/README.md)** (May 31 – Jun 6, 🕯 light week). Rooflines and architecture: FLOPs over bytes, the memory hierarchy, and CS149 A1 on a multi-core CPU. You measure your machine's roofline and predict kernels it has never seen. [Guide](weeks/h1/README.md) · [Notes](weeks/h1/notes.md) · [Build handout](weeks/h1/build/BUILD.md)

**[Week H2 · DL Systems I: the needle autograd framework](weeks/h2/README.md)** (Jun 7 – Jun 13). DL Systems I: the *needle* autograd framework (DLSys HW0–HW1). Your needle trains MNIST and measures its own curvature with Hessian-vector products. [Guide](weeks/h2/README.md) · [Notes](weeks/h2/notes.md) · [Build handout](weeks/h2/build/BUILD.md)

**[Week H3 · DL Systems II: NN library and CPU/CUDA backends](weeks/h3/README.md)** (Jun 14 – Jun 20, 🕯 light week). DL Systems II: the NN library and the NDArray CPU and CUDA backends (DLSys HW2–HW3). needle trains an MLP-ResNet on its own backend. [Guide](weeks/h3/README.md) · [Notes](weeks/h3/notes.md) · [Build handout](weeks/h3/build/BUILD.md)

**[Week H4 · CUDA basics](weeks/h4/README.md)** (Jun 21 – Jun 27). CUDA basics: the thread hierarchy, memory coalescing, shared memory and reductions, with GPU Puzzles and LeetGPU. You write four CUDA kernels and time them against PyTorch on a free T4. [Guide](weeks/h4/README.md) · [Notes](weeks/h4/notes.md) · [Build handout](weeks/h4/build/BUILD.md)

**[Week H5 · Fast matmul and Tensor Cores](weeks/h5/README.md)** (Jun 28 – Jul 4, 🕯 light week). Fast matmul and Tensor Cores: Boehm's FP32 ladder, then TMA, `wgmma` and warp specialization on H100 (MIT 6.S894 Labs 9–10). Target: 70% of cuBLAS at two sizes (💲 about $9). [Guide](weeks/h5/README.md) · [Notes](weeks/h5/notes.md) · [Build handout](weeks/h5/build/BUILD.md)

**[Week H6 · Triton and FlashAttention in depth](weeks/h6/README.md)** (Jul 5 – Jul 11, 🕯 light week). Triton and FlashAttention in depth: FA1 → FA2 → FA3 and what each moved, with Triton Puzzles and KernelBench. You write FlashAttention-2 forward and backward in Triton, extending Week 10. [Guide](weeks/h6/README.md) · [Notes](weeks/h6/notes.md) · [Build handout](weeks/h6/build/BUILD.md)

**[Week H7 · TPU and Trainium](weeks/h7/README.md)** (Jul 12 – Jul 18). TPU and Trainium: systolic arrays, scratchpads versus caches, and NKI, with CS149 A4 on Trainium. You build a pipelined systolic-array simulator and a fused NKI kernel on the CPU simulator. [Guide](weeks/h7/README.md) · [Notes](weeks/h7/notes.md) · [Build handout](weeks/h7/build/BUILD.md)

**[Week H8 · Multi-chip and efficient ML](weeks/h8/README.md)** (Jul 19 – Jul 25). Multi-chip and efficient ML: collectives and the α–β model, tensor and pipeline parallelism (Megatron-LM), pruning (MIT 6.5940 Lab 2). You build a measured ring all-reduce and a tensor-parallel serving design. **Hardware exam on Sunday.** [Guide](weeks/h8/README.md) · [Notes](weeks/h8/notes.md) · [Build handout](weeks/h8/build/BUILD.md)

---

## 4. Phase checkpoints

At the end of each phase, stop for an hour and check all of this before you go on. Run `python check.py` for the whole table.

### ✅ Phase 1: Foundations (Weeks 1–5, checkpoint on Sun Jan 17, 2027)

You can derive gradients and estimators on paper, run an honest ML experiment, and train a CNN with modern craft.

- [ ] `python check.py` shows ✅ for Weeks 1–5
- [ ] CS231n A1 and A2 checks pass; the Week 5 CIFAR-10 target met on a T4
- [ ] **Exam 1** passed (≥ 80 on both parts), or a review week booked

### ✅ Phase 2: Sequence models (Weeks 6–7, checkpoint on Sun Jan 31, 2027)

You can build a Transformer from a blank file and explain every tensor shape in it.

- [ ] `python check.py` shows ✅ for Weeks 6–7
- [ ] CS224n A1–A3 done; the Shakespeare GPT at validation loss ≤ 1.5 with its ablations logged
- [ ] Masked multi-head attention from a blank file in 20 minutes (the Week 7 🎤 drill)

### ✅ Phase 3: Pretraining (Weeks 8–12, checkpoint on Sun Mar 7, 2027)

You have pretrained your own LM end to end with your own tokenizer, training loop, kernels, scaling fit and data pipeline.

- [ ] `python check.py` shows ✅ for Weeks 8–12, with Week 10's 🟡 GPU tests run on a GPU
- [ ] CS336 A1–A4 tests pass
- [ ] The W9 and W10 💲 runs done, terminated, and the bills checked against the estimates
- [ ] **Exam 2** passed

### ✅ Phase 4: Post-training (Weeks 13–17, checkpoint on Sun Apr 11, 2027)

You can turn a base model into a chat model with SFT, preference optimization and RL, and audit the result.

- [ ] `python check.py` shows ✅ for Weeks 13–17
- [ ] CS285 HW1–HW2 and CS336 A5 pass; the W16 and W17 💲 runs done and shut down (running total about $160)
- [ ] **Exam 3** passed

### ✅ Phase 5: Beyond text (Weeks 18–19, checkpoint on Sun Apr 25, 2027)

You understand generation by flow matching and how images become tokens a language model can read.

- [ ] `python check.py` shows ✅ for Weeks 18–19
- [ ] The FID and CLIP targets met on a free T4

### ✅ Phase 6: Applied and production (Weeks 20–24, checkpoint on Sun May 30, 2027)

You can build, evaluate, serve and ship an LLM system and say how sure you are of every number.

- [ ] `python check.py` shows ✅ for Weeks 20–24, with Week 23's 🟡 GPU tests run on a GPU
- [ ] The W23 💲 run done and shut down; the capstone release gate passes
- [ ] **Exam 4 (final)** passed: the core is complete

### ✅ Hardware track (Weeks H1–H8, checkpoint on Sun Jul 25, 2027)

You can reason about a kernel with a roofline before profiling it, and write fast kernels for GPUs and systolic arrays.

- [ ] `python check.py` shows ✅ for H1–H8 (run the 🟡 GPU tests for H1, H4 and H6 on Colab or a rented GPU; H7's Neuron tests are optional without the Neuron compiler)
- [ ] DLSys HW0–HW3 pass; the H5 💲 run done and shut down (the course total should be at or under about $185)
- [ ] **Hardware exam** passed: the course is complete

If a checkpoint fails, don't push on. Go back to the week whose gate is weakest, redo its exercises from blank stubs, and shift the calendar.
