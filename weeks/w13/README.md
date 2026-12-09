# Week 13 · Post-training I: SFT, LoRA, chat data

> **Phase 4: Post-training** · ~40 h · [← Week 12](../w12/README.md) · [Week 14 →](../w14/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w13`

> 💡 **Big idea:** a base model only continues text. Supervised fine-tuning (SFT) teaches it to play one part in a conversation: whose turn it is, what an answer looks like and when to stop. It barely teaches new facts, so a few thousand good conversations go a long way. LoRA makes this cheap. Instead of repainting every weight of the mural, you paint a few strokes on a sheet of glass in front of it, the low-rank update, and keep one sheet per task.

🎯 **By Sunday you can:**
1. Render a conversation in ChatML and build assistant-only labels that include the `<|im_end|>` stop token, so that `pytest weeks/w13 -k tokenize_chat` and part A of `evaluate.py` (on real Qwen tokens) pass.
2. Derive the masked, shifted SFT loss and the token weights of Tülu 3 eqs. (1)–(2), and fix the gradient-accumulation bug in drill D1.
3. Derive LoRA's gradients at initialization, and count Qwen2.5-0.5B's LoRA parameters by hand (8,798,208 at r = 16 on all linear layers). Implement `LoRALinear` and multi-adapter batching.
4. Build the NF4 code book exactly (QLoRA App. E) and compute QLoRA's 4.127 bits per parameter.
5. Decontaminate SFT data against an evaluation with the Tülu 3 8-gram rule.
6. LoRA-fine-tune Qwen2.5-0.5B and gain **≥ +8.0 points** of IFEval prompt-level strict accuracy over the base model, with a paired-bootstrap interval above 0.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build | 15 (assignment 3, build 12) |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [CS336 Spring 2026, Lecture 15: Mid/Post-Training](https://www.youtube.com/watch?v=2oH6PWPrYFo) 🆓 | Whole lecture (1:19:55) on mid-training and post-training: the course's view of what comes after pretraining. [Slides](https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf) | 1.35 h |
| ⭐ | [Karpathy, Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI&t=2572s) 🆓 | 0:42:52 to 2:01:11 only: base-model inference, "pretraining to post-training", post-training data (conversations), hallucinations and tool use, knowledge of self, "models need tokens to think" | 1.3 h |
| ⭐ | [Lambert, Post-Training Course Lecture 2: RLHF Foundations, IFT, Reward Modeling, Rejection Sampling](https://www.youtube.com/watch?v=4gIwiSPmQkU) 🆓 | Whole lecture (49:49) by the RLHF Book's author: instruction fine-tuning (ch. 4) first, then reward modeling and rejection sampling (ch. 5 and 9) as a preview of Week 15 | 0.85 h |
| | [Lambert, Post-Training Book Course, Lecture 1](https://www.youtube.com/watch?v=o6l6tJQgUg4) 🆓 | Whole lecture (46:10): the course's opening lecture, an overview of post-training to frame Weeks 13–17 | 0.8 h |
| | [Lambert, Tülu 3 talk at Princeton PLI](https://www.youtube.com/watch?v=ltSzUIJ9m6s) 🆓 | Whole talk (1:01:45): the paper's recipe and ablations, from the first author | 1.05 h |
| | [Umar Jamil, LoRA explained and implemented from scratch](https://www.youtube.com/watch?v=PXWYUTMt-AU) 🆓 | Whole video (26:55): the math and a PyTorch implementation, before Exercise 5 | 0.45 h |
| | [Tim Dettmers, QLoRA talk at AMLD](https://www.youtube.com/watch?v=fQirE9N5q_Y) 🆓 | Whole talk (30:48): NF4, double quantization, paged optimizers and Guanaco | 0.5 h |
| ⭐ | [smol-course Unit 1](https://huggingface.co/learn/smol-course/unit1/1) 🆓 (or the overlapping [HF LLM Course chapter 11](https://huggingface.co/learn/llm-course/chapter11/1)) | Pages 1–4: introduction, [Chat Templates](https://huggingface.co/learn/smol-course/unit1/2), [SFT with SmolLM3](https://huggingface.co/learn/smol-course/unit1/3), [Hands-On Exercises](https://huggingface.co/learn/smol-course/unit1/4) 1–2 (on CPU; exercise 3 needs an 8 GB GPU and is 🔥). Skip page 5 (paid HF Jobs) | 1.2 h |
| | 🏢 Internal time-box (see 🏢 below), **or** 🆓 Lambert, [Today's Most Impactful Post-Training Research Directions](https://www.youtube.com/watch?v=Ud4sQz-5TOk) (40:22) + [The State of Frontier Post-Training Recipes](https://www.youtube.com/watch?v=sbXEPxIazqY) (56:36) | Time-box: the two internal talks, or the two free talks | 1.5 h |

Course page: [cs336.stanford.edu](https://cs336.stanford.edu/) (Spring 2026) · [playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV). Spring 2025's [Lecture 15: Alignment - SFT/RLHF](https://www.youtube.com/watch?v=Dfu7vC9jo4w) (1:14:51) is an alternative to the Spring 2026 lecture.

## 🎓 University assignment

**CS336 Assignment 5 Supplement: Safety, Instruction Tuning and RLHF (Spring 2026, handout v26.0.0)**, §3 answer parsing, §4.1 and §4.2.1 this week. [Handout](https://github.com/stanford-cs336/assignment5-alignment/blob/c2734a26308710949fe13226960a1e8cece94b7e/cs336_spring2026_assignment5_supplement_safety_rlhf.pdf) · [Repo](https://github.com/stanford-cs336/assignment5-alignment) (pinned to `c2734a2`)

```bash
git clone https://github.com/stanford-cs336/assignment5-alignment ~/ml-assignments/cs336-a5
cd ~/ml-assignments/cs336-a5 && git checkout c2734a26308710949fe13226960a1e8cece94b7e
uv sync --no-install-package flash-attn       # flash-attn isn't needed for this week's tests
uv run pytest tests/test_metrics.py tests/test_data.py   # gate: these 6 tests must pass
```

Stanford calls the supplement optional for its own students, and it's the part that fits a free GPU budget. Wire each function into `tests/adapters.py`, as the handout says.
- **§3 Zero-Shot Evaluation, parsing only (0.5 h).** Implement the answer parsers from Problems `mmlu_baseline` (a) and `gsm8k_baseline` (a), then run `uv run pytest tests/test_metrics.py`, 4 tests. The baselines themselves need Llama 3.1 8B on Stanford's Modal volumes, so skip running them.
- **§4.1 Problem `look_at_sft` (0.5 h).** The processed data lives on a Stanford Modal volume. It mixes UltraChat-200K with SafetyTunedLlamas, so look at ten random examples of the public [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k), the larger source, and write the 2–4 sentences.
- **§4.2.1 Problem `data_loading` (1.5 h).** The packed SFT `Dataset` and `iterate_batches`: `uv run pytest -k test_packed_sft_dataset` and `-k test_iterate_batches`. Note that the handout packs naively, with no prompt mask, no restarted positions and documents attending to each other. Compare with notes §8 and Exercise 8, and write down what that costs.
- **Setup (0.5 h).** Clone, `uv sync`, read §1–2.

§4.2.2's `sft_script` is what your build does; its `sft` run needs 3 B200-hours on Llama 3.1 8B, and §5 evaluates that run, so skip both. DPO (§6) comes back in Week 15, and the main Assignment 5 (GRPO) in Week 16. Honor code: don't publish your solutions.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all; run every code block | 2 h |
| ⭐ | [papers/tulu3.md](../../papers/tulu3.md) with the paper | the reading map | 1.5 h |
| ⭐ | [papers/lora.md](../../papers/lora.md) with the paper | the reading map | 1.25 h |
| | QLoRA and LIMA skim cards (below) | Figure 1 and Table 4 of QLoRA; Figure 6 of LIMA | 0.5 h |
| ⭐ | [Lambert, RLHF Book, ch. 4: Instruction Fine-Tuning](https://rlhfbook.com/c/04-instruction-tuning) 🆓 | Chat Templates and the Structure of Instructions; Best Practices for Instruction Tuning; Implementation Details (prompt and multi-turn masking, learning rates). Skim Suggested Experiments | 0.5 h |
| | [Schulman et al., LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) 🆓 (Thinking Machines, Sep 2025) | The main findings and the learning-rate section: all layers, about 10× full fine-tuning's LR, batch-size sensitivity | 0.25 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Tülu 3: Pushing Frontiers in Open Language Model Post-Training (2024) | deep | [papers/tulu3.md](../../papers/tulu3.md) | `exercises.py` #6, drill D1 |
| LoRA: Low-Rank Adaptation of Large Language Models (2021) | deep | [papers/lora.md](../../papers/lora.md) | `exercises.py` #5 (also #2, #9, #10) |
| QLoRA: Efficient Finetuning of Quantized LLMs (2023) | skim | card below | `exercises.py` #2, #7 |
| LIMA: Less Is More for Alignment (2023) | skim | card below | none |

**Skim card: QLoRA (Dettmers, Pagnoni, Holtzman, Zettlemoyer, 2023).**
- **What:** LoRA on a frozen base stored in 4-bit NormalFloat (NF4), with double-quantized constants and paged optimizers.
- **Why:** a 65B model fits on one 48 GB GPU.
- **Key result:** NF4 with double quantization recovers 16-bit LoRA's 5-shot MMLU from 7B to 65B (Table 4), and Guanaco reaches 99.3% of ChatGPT on the Vicuna benchmark after 24 h on one GPU.
- **Look at:** Figure 1 (memory of full fine-tuning vs LoRA vs QLoRA) and App. E (the 16 NF4 values, your Exercise 7).
- [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)

Questions:
- Q1: Why are NF4's levels the quantiles of a normal distribution, and why are there 8 positive and 7 negative ones?
- Q2: Where does 0.127 bits per parameter come from, and how many GB does it save on a 65B model compared with 0.5 bits?

**Skim card: LIMA (Zhou et al., 2023).**
- **What:** a 65B LLaMa fine-tuned on only 1,000 curated prompt-response pairs, with no RLHF.
- **Why:** to test how much data alignment needs.
- **Key result:** humans judged LIMA equivalent to or better than GPT-4 in 43% of cases (58% for Bard, 65% for DaVinci003). This is the Superficial Alignment Hypothesis: knowledge comes from pretraining, and SFT teaches format.
- **Look at:** Figure 6, where 7B models trained on up to 16× more filtered Stack Exchange data plateau in quality, and §3 (an end-of-turn token, 15 epochs, residual dropout).
- [arXiv:2305.11206](https://arxiv.org/abs/2305.11206)

Questions:
- Q1: What does Figure 6 say about data quantity vs quality, and does Tülu 3's Figure 4 contradict it?
- Q2: Why does LIMA add a special end-of-turn token, and what goes wrong without one?

<details><summary>Skim-card answers</summary>

- **QLoRA Q1.** Trained weights are roughly normal. Equal-probability bins (quantiles) give each of the 16 codes the same share of weights, which minimizes the expected error for normal data. An exact zero is needed, and so are both −1 and 1 after absmax scaling. With 16 levels that leaves 8 on one side and 7 on the other (notes §6, Exercise 7).
- **QLoRA Q2.** 8-bit constants for each block of 64 weights cost $8/64 = 0.125$ bits, plus one fp32 constant per 256 of those blocks, $32/(64 \cdot 256) \approx 0.002$ bits: 0.127 in total. Saving $0.5 - 0.127 = 0.373$ bits on 65B parameters is $0.373 \times 65 \times 10^9 / 8 \approx 3.0$ GB.
- **LIMA Q1.** Beyond a modest amount of high-quality data, more data of the same kind barely helps generation quality, while diversity and quality do (Figure 5). Tülu 3 finds more data keeps helping on average, mostly on skills like math and code that need many examples. Style saturates quickly and skills don't, so the two results are compatible.
- **LIMA Q2.** The model must learn where its turn ends. Without a distinct end-of-turn token it can't tell the end of an answer from the end of a document, so it keeps generating: drill D2 and the build's `<|im_end|>` label.

</details>

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [PoA Talk: Transforming Knowledge into Wisdom: Rufus and The Art of LLM Post-Training](https://broadcast.amazon.com/videos/1499366) 🏢 | A production post-training recipe: data quality and diversity over scale, combining AI and human feedback, evaluation and benchmarks, and instruction-following constraints. Compare its priorities with Tülu 3's | 0.8 h (inside the 📺 time-box) |
| [MLU Tech Talk: Fine-tuning LLMs on Amazon Bedrock](https://broadcast.amazon.com/videos/995450) 🏢 | The first 42 minutes of a talk of about 1 h 45 min: alternatives to fine-tuning (prompt engineering, few-shot, in-context learning) and when to fine-tune instead, up to the first questions (about 25 min), then how a managed fine-tuning or continued-pretraining job is set up (to about 42 min). Minutes are estimated from the transcript; the page shows no timestamps | 0.7 h (inside the 📺 time-box) |
| [Paper Reading: Parameter-efficient fine-tuning with a spotlight on LoRA](https://broadcast.amazon.com/videos/717860) 🏢 | 🔥 A reading-group talk on PEFT and LoRA, paired with [papers/lora.md](../../papers/lora.md) | 🔥 0.4 h |

The MLU course catalog had no fine-tuning course on 2026-12-08, so there's no MLU course this week.

## 🔍 Code reading

**[huggingface/trl `trl/trainer/sft_trainer.py`](https://github.com/huggingface/trl/blob/39c749ed9ce139c594b4e8540fecd0b3cbcf19c9/trl/trainer/sft_trainer.py)** (v1.19.0, commit `39c749e`): the most-used SFT implementation, with every pitfall of this week handled in code. Read the collator, the end-of-turn handling, the tokenization and `compute_loss`. Answer before checking [notes.md](notes.md#code-reading-answers):
1. Labels are padded with -100 ([line 212](https://github.com/huggingface/trl/blob/39c749ed9ce139c594b4e8540fecd0b3cbcf19c9/trl/trainer/sft_trainer.py#L212)) and input ids with `pad_token_id`. Why doesn't TRL need `labels[input_ids == pad_id] = -100`, and why would that line be dangerous given [lines 1078–1084](https://github.com/huggingface/trl/blob/39c749ed9ce139c594b4e8540fecd0b3cbcf19c9/trl/trainer/sft_trainer.py#L1078-L1084)?
2. [Line 221](https://github.com/huggingface/trl/blob/39c749ed9ce139c594b4e8540fecd0b3cbcf19c9/trl/trainer/sft_trainer.py#L221) sets labels to -100 wherever `position_ids == 0`. Which predictions does that remove, and what are `cu_seq_lens` (lines 224–229) for?
3. [Lines 1447–1461](https://github.com/huggingface/trl/blob/39c749ed9ce139c594b4e8540fecd0b3cbcf19c9/trl/trainer/sft_trainer.py#L1447-L1461): what does `common_prefix_length` guard against, and how does your build avoid the problem?
4. [Lines 1045–1069](https://github.com/huggingface/trl/blob/39c749ed9ce139c594b4e8540fecd0b3cbcf19c9/trl/trainer/sft_trainer.py#L1045-L1069) add two safeguards for the stop token. What are they, and why does the training loss "still look healthy" when the end-of-turn token isn't trained?
5. [Lines 1705–1719](https://github.com/huggingface/trl/blob/39c749ed9ce139c594b4e8540fecd0b3cbcf19c9/trl/trainer/sft_trainer.py#L1705-L1719): how is the loss normalized, how does that relate to Tülu 3's eq. (1), and why the `clamp(min=1)`?

## 🧪 Exercises

Run: `pytest weeks/w13 -q` (tests) · `python check.py weeks/w13` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `render_chatml` | `exercises.py` | ChatML, the generation prompt, rejecting bad role orders and injected control tokens (notes §2) |
| 2 | `lora_param_count`, `quant_bits_per_param` | `exercises.py` | LoRA's r(d + k) with GQA and explicit `head_dim`; LoRA Table 4; QLoRA §3 bits per parameter |
| 3 | `tokenize_chat` | `exercises.py` | Assistant-only labels including `<|im_end|>`, all turns vs last turn (RLHF Book ch. 4) |
| 4 | `sft_loss` | `exercises.py` | Shifted, masked cross-entropy in float32; the all-masked batch (notes §3) |
| 5 | `LoRALinear` | `exercises.py` | LoRA eq. (3), A random and B zero, merging, dropout on the LoRA branch, rsLoRA |
| 6 | `ngram_overlap` | `exercises.py` | Tülu 3 §3.2 decontamination: per training instance, strictly more than 50% |
| 7 | `nf4_codebook`, `quantize_nf4`, `dequantize_nf4` | `exercises.py` | QLoRA eqs. (1) and (4), App. E: blockwise absmax NF4 |
| 8 | `pack_bfd`, `packed_row`, `block_causal_mask` | `exercises.py` | Best-fit-decreasing packing, restarted positions, no attention or loss across documents |
| 9 | `subspace_similarity`, `amplification_factor` | `exercises.py` | LoRA eq. (4) and §7.3 Table 7 |
| 10 | `multi_lora_linear` (hard) | `exercises.py` | Many adapters in one batch over a shared base (S-LoRA, Punica), no Python loops |
| D1 | 🐛 the curve changes when you change gradient accumulation | `debug_grad_accum.py` | find and fix the silent bug (Tülu 3 eqs. 1–2) |
| D2 | 🐛 the fine-tuned model never stops talking | `debug_eos_mask.py` | find and fix the silent bug |

## 🛠 Build: LoRA SFT of Qwen2.5-0.5B into a chat model

You'll sample 4,000 instruction-following and 6,000 general conversations from the Tülu 3 SFT mixture, decontaminate them against IFEval with the 8-gram rule, render them in ChatML and check the loss mask token by token. Then you train LoRA (r = 16, all linear layers) with your own loop and evaluate base vs SFT with lm-evaluation-harness. **Target:** IFEval prompt-level strict accuracy of SFT (with its template) minus the base model (raw prompts) **≥ +8.0 points**, with a paired-bootstrap 95% interval above 0, plus a verified loss mask and a falling validation loss. It's measured by `python weeks/w13/build/evaluate.py`. The target comes from published leaderboard runs (base 10.72%, Qwen's own Instruct model 26.25%), not a local run; BUILD.md explains how. **Compute:** a free Colab or Kaggle T4, $0. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (25 min):** the SFT data path. Delete your `tokenize_chat` and `sft_loss`, rewrite them from blank functions, then run `pytest weeks/w13 -k "tokenize_chat or sft_loss"`.
- **Timed coding (20 min):** delete your `LoRALinear`, rewrite it (init, forward, `delta_weight`, `merged`), then run `pytest weeks/w13 -k lora_linear`.
- **System design (45 min):** design a fine-tuning service in which 500 enterprise customers each upload chat data and get their own model, served at a p95 time-to-first-token of about 1 s. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Spend the last 30 min comparing with the model answer: [notes.md](notes.md#system-design-outline).

## 🆕 State of the art (December 2026)

- **TRL v1.19.0** (2026-11-25): fine-tuned models now stop at the end of their turn, because `SFTTrainer` adds the chat template's end-of-turn token to `generation_config.eos_token_id` (Qwen base models list only `<|endoftext|>`). Packed SFT is about 2x faster with SDPA, by keeping packed examples as rows with restarted `position_ids`. Your build does both by hand. Source: https://github.com/huggingface/trl/releases/tag/v1.19.0 (verified 2026-12-08)
- **PEFT v0.22.0** (2026-11-19): `print_healthcheck()` replaces `print_trainable_parameters()`. LoRA adapters can be hotswapped across target layers, the serving side of Exercise 10, and tensor parallelism and FSDP2 are supported. The next release is announced as 1.0. Source: https://github.com/huggingface/peft/releases/tag/v0.22.0 (verified 2026-12-08)
- **Not Intruders, but Over-Amplified Directions** (Liang and Yang, 2026-12-02): globally scaling a fine-tuned update back toward the pretrained weights reduces forgetting in both LoRA and full fine-tuning. The paper then splits each update by SVD and shrinks only its "over-amplified directions", those whose retraction recovers much pretraining loss at little task cost, found from the two sets of weights alone. It's a direction-by-direction view of the update, in the spirit of LoRA §7.3 and Exercise 9. Source: https://arxiv.org/abs/2612.03595 (verified 2026-12-08)
- **Post-Training Science for Supervised Fine-Tuning** (O'Neill et al., 2026-09-01): controlled sweeps that change one SFT lever at a time (learning rate, batch size, LoRA vs full, rank and α, epochs) across Qwen3 and Llama models up to a 235B mixture of experts. It's the reference for the hyperparameters you choose in the build. Source: https://arxiv.org/abs/2609.01244 (verified 2026-12-08)
- **RLHF Book, in print and as a course** (Lambert): the book came out from Manning in July 2026, and the free lecture course that goes with it finished in August 2026. Chapter 4 is this week's instruction-tuning reading, and the site was last rebuilt on 2026-12-08. Source: https://rlhfbook.com/ (verified 2026-12-08)

## 🔥 Stretch

- The build's stretch goals: the data-mix sweep, rank and placement, full fine-tuning vs LoRA, QLoRA, packing, and Qwen3-0.6B-Base ([build/BUILD.md](build/BUILD.md#-stretch-goals)).
- [Edward Hu, LoRA explained by its inventor](https://www.youtube.com/watch?v=DhRoTONcyZE) (7:29).
- smol-course Unit 1, [Hands-On Exercise 3](https://huggingface.co/learn/smol-course/unit1/4): fine-tune SmolLM3-3B-Base on a GPU with at least 8 GB.
- Read PEFT's LoRA layer, [`src/peft/tuners/lora/layer.py` at v0.22.0](https://github.com/huggingface/peft/blob/0ea6d9656692aacf3f2e996cb156bcdfeaa63963/src/peft/tuners/lora/layer.py), and find your Exercise 5 in it: the initialization of `lora_A` and `lora_B`, `scaling`, rsLoRA and `get_delta_weight`.
- The 🏢 LoRA paper-reading talk (above), after the LoRA guide.

## 🗓 Day by day

- **Mon (4.5 h):** CS336 Lecture 15 (1.35 h) · Karpathy 0:42:52–2:01:11 (1.3 h) · notes §0–3 (0.85 h) · Exercises 1–2 (1 h)
- **Tue (4.5 h):** Lambert course Lectures 1–2 (1.65 h) · notes §4–5 (0.75 h) · Exercises 3–5 and drill D1 (2.1 h)
- **Wed (4.5 h):** Tülu 3 talk (1.05 h) · Tülu 3 guide and paper (1.5 h) · Exercise 6 and drill D2 (0.95 h) · build: Colab setup, `prepare`, `inspect`, part A of `evaluate.py` (1 h)
- **Thu (4.5 h):** Umar Jamil's LoRA video (0.45 h) · LoRA guide and paper (1.25 h) · Exercises 7–9 (1.3 h) · build: the `starter.py` TODOs, test on 20 steps (1.5 h)
- **Fri (4.5 h):** Dettmers' QLoRA talk (0.5 h) · notes §6–12 (0.4 h) · QLoRA and LIMA skim cards (0.5 h) · RLHF Book ch. 4 (0.5 h) · LoRA Without Regret (0.25 h) · Exercise 10 (0.65 h) · build: launch the full training run (1.7 h)
- **Sat (9 h):** smol-course Unit 1 (1.2 h) · 🏢 or free post-training talks (1.5 h) · CS336 A5 supplement setup, §3 parsing and §4.1 (1.5 h) · build: both IFEval runs, `evaluate.py`, experiments 1–3 (4.8 h)
- **Sun (8.5 h):** CS336 A5 supplement §4.2.1 data loading (1.5 h) · build: experiments 4–5 and the write-up (3 h) · code reading (2 h) · interview drills and system design (2 h)

Total: 40 h.

## ✅ Gate (all required before Week 14)

- [ ] `python check.py weeks/w13` shows ✅
- [ ] CS336 A5 supplement: `uv run pytest tests/test_metrics.py tests/test_data.py` passes (6 tests)
- [ ] Build target met (`evaluate.py` prints `build target: PASS`) and logged in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Pretraining vs SFT vs preference tuning: what does each optimize, on what data?
  2. What does LoRA train, and what does the rank mean?
  3. Write the masked, shifted SFT loss and say which tokens are trained.
  4. Why does a per-micro-batch mean loss change training when you change gradient accumulation?
  5. Why can fine-tuning make a model worse?
  6. How much memory does QLoRA's NF4 storage take for Qwen2.5-0.5B, why isn't it simply 0.5B × 4.127 bits, and what does it cost?

## 🆘 Stuck?

- **Out of memory (CUDA OOM):** lower `--max-tokens` first, since the logits of a 151,936-token vocabulary are the largest tensor. Then add `--grad-ckpt`, lower `--max-len` to 768, or load the base in 4-bit (QLoRA, stretch). Keep 16 conversations per step, because the micro-batches only split the work.
- **Strange outputs, or the model continues the prompt:** you're probably prompting without the template. Use `tok.apply_chat_template(..., add_generation_prompt=True)` with the tokenizer saved in `out/adapter`, and pass `tokenizer=out/adapter --apply_chat_template` to lm-eval.
- **The model never stops:** check that every assistant turn's `<|im_end|>` is labeled (`evaluate.py --part mask`). Check that `pad_token` isn't the end-of-turn token (drill D2), and that the saved tokenizer's `eos_token` is `<|im_end|>`.
- **No IFEval gain:** check the SFT run used `--apply_chat_template` and `tokenizer=out/adapter`, both runs used the same dtype, and the validation loss actually fell. Then look at five SFT answers in `samples_ifeval_*.jsonl`.
- **The loss is NaN or doesn't move in fp16:** use `--fp16` (it adds a GradScaler), never bare fp16 autocast. Keep the loss computation in float32.
- **Colab disconnects:** save `out/` to Google Drive after each stage. `prepare`, `train` and the two lm-eval runs are separate commands, so you can resume between them.
- **`uv sync` fails on flash-attn (CS336):** use `uv sync --no-install-package flash-attn`. This week's tests don't need it.
- **lm-eval is slow on the base model:** that's expected, because base models rarely stop before 1,280 tokens. Use `--batch_size auto`, or test the pipeline with `--limit 20` first (but grade only full runs).
