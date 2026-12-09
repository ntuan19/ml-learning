# Week 8 · Tokenizer and Transformer LM

> **Phase 3: Pretraining** · ~40 h · [← Week 7](../w07/README.md) · [Week 9 →](../w09/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w08`

> 💡 **Big idea:** A language model never sees letters. It sees integers, and the tokenizer decides which integers: a fixed dictionary of byte strings learned by greedily gluing together the most frequent neighbours, like a stenographer who invents a shorthand for every phrase she writes often. The tokenizer sets how much text fits in a context, what each training step costs and which loss numbers you may compare. This week you build one from bytes up, then build the Transformer modules that read its output.

🎯 **By Sunday you can:**
1. Pass CS336 Assignment 1's BPE-training, tokenizer and model tests with your own code, and train a 10K-token byte-level BPE on TinyStories (2.2 GB) whose first 1,000 merges equal the reference, in under 30 minutes.
2. Encode TinyStories valid at ≥ 2 MB/s in one process, to 4.1169 ± 0.01 bytes per token, with an exact round trip and a streamed encoding equal to `encode()` on the whole file.
3. Run BPE by hand, prove that encoding by merge rank equals replaying the merges, derive the EM update of the unigram-LM tokenizer, and implement Viterbi and forward–backward in log space.
4. Convert between per-token loss, perplexity and bits per byte, and say which one compares models with different tokenizers (and why BLT reports bits per byte).
5. Count the parameters and forward FLOPs of a GPT-style model from its config, derive GPT-2's 1/√N residual initialization, and build a document mask for packed sequences.

## ⏱ Hour budget

Assignment-heavy week (spec §4).

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 time-box or its free alternative) | 6.25 |
| 📖 Reading + 📄 papers + 📝 notes | 3.75 |
| 🎓 Assignment + 🛠 Build (CS336 A1 §2–3 code and write-up 18.5 h, build harness and runs 3.5 h) | 22 |
| 🧪 Exercises + debug drills | 4 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [CS336 Spring 2026, Lecture 1: Overview, Tokenization](https://www.youtube.com/watch?v=JuoVZkPBiKk) 🆓 ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV), [course page](https://cs336.stanford.edu/)) | All 79 min. The course's case for building everything yourself, then tokenization from characters to bytes to BPE. Watch it before you open the handout | 1.25 |
| ⭐ | [CS336 Spring 2026, Lecture 2: PyTorch (einops)](https://www.youtube.com/watch?v=kuYAsz7zspQ) 🆓 | All 77 min: tensors, einops, and counting the memory and FLOPs of the code you write. It is the method behind `transformer_accounting` and notes §10 | 1.25 |
| ⭐ | [CS336 Spring 2026, Lecture 3: Architectures](https://www.youtube.com/watch?v=lVynu4bo1rY) 🆓 | All 89 min: why A1 asks for pre-norm, RMSNorm, SwiGLU and RoPE, and the hyperparameters modern models share. Week 11 returns to it when you change the architecture | 1.5 |
| ⭐ | Karpathy, [*Let's build the GPT Tokenizer*](https://www.youtube.com/watch?v=zduSFxRajkE) 🆓 | **Only after your A1 tokenizer passes its tests**, because the middle of the video writes BPE in code. Thursday: 57:36–1:25:28 (the GPT-2 regex, tiktoken, OpenAI's `encoder.py`, special tokens). Sunday: 1:28:42–1:48:11 (SentencePiece, choosing the vocabulary size, adding tokens) and 1:51:41–2:10:20 (the quirks of LLM tokenization, explained). 0:00–27:02 repeats Lecture 1 and notes §2–3 (optional); 27:02–57:36 is 🔥 after A1 | 1.25 |
| | 🏢 *Demystifying Modern LLM Pretraining* (see [🏢 Internal](#-internal)). **Free alternative:** Karpathy, [*Deep Dive into LLMs like ChatGPT*](https://www.youtube.com/watch?v=7xTGNNLPyMI) 🆓, 0:00–59:23 (pretraining data, tokenization, the network's inputs and outputs, inference, a GPT-2 training run, a base model) | one or the other | 1 |

## 🎓 University assignment

**CS336 Spring 2026, Assignment 1 (Basics), first half: handout §2 Byte-Pair Encoding (BPE) Tokenizer and §3 Transformer Language Model Architecture.** [Handout PDF](https://github.com/stanford-cs336/assignment1-basics/blob/a158843b20107949f1a8d7df1b05cd33b9166712/cs336_assignment1_basics.pdf) (version 26.0.3) · [Repo at `a158843`](https://github.com/stanford-cs336/assignment1-basics/tree/a158843b20107949f1a8d7df1b05cd33b9166712) · [Course page](https://cs336.stanford.edu/)

A1 is split over two weeks. **Week 8 owns BPE training, the tokenizer, the §3 Transformer modules and the §3 resource accounting. [Week 9](../w09/README.md) owns the rest:** cross-entropy, AdamW, the schedule, clipping, data loading, checkpointing, the training loop, decoding and the §7 experiments.

```bash
git clone https://github.com/stanford-cs336/assignment1-basics ~/ml-assignments/cs336-assignment1-basics
cd ~/ml-assignments/cs336-assignment1-basics && git checkout a158843b20107949f1a8d7df1b05cd33b9166712
uv sync                                    # Python 3.12-3.13, torch 2.11, regex, tiktoken
mkdir -p data && cd data                   # the data download from the repo README:
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz && gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz && gunzip owt_valid.txt.gz
cd ..
# gate: all of these pass (the two memory tests run on Linux only, where one is an expected failure)
uv run pytest tests/test_train_bpe.py tests/test_tokenizer.py tests/test_model.py tests/test_nn_utils.py::test_softmax_matches_pytorch
```

The repo's README still says "Spring 2025", but the handout is version 26 (Spring 2026). Connect each function to the tests through `tests/adapters.py`. The data needs about 15 GB of disk.

This week, part by part (points from the handout):
- **§2.1–2.2 (0.5 h):** `unicode1` and `unicode2`, written. Do them before notes §2.
- **§2.3–2.5 (6 h):** `train_bpe` (15 points): pre-tokenize with the GPT-2 regex, never merge across `<|endoftext|>`, break ties by the lexicographically greater pair. Then `train_bpe_tinystories` (10K vocabulary, ≤ 30 min, ≤ 30 GB; the handout hints that under 2 minutes is possible) with its profiling question, and `train_bpe_expts_owt` (32K vocabulary on OpenWebText, ≤ 12 h; start it Wednesday night).
- **§2.6–2.7 (4 h):** the `Tokenizer` class (15 points): `encode`, `decode`, `encode_iterable` and special tokens, then `tokenizer_experiments`: compression ratios, the TinyStories tokenizer on OpenWebText, throughput and the Pile estimate, and the uint16 arrays. The build harness ([build/BUILD.md](build/BUILD.md)) runs these for you.
- **§3.1–3.5 (5.5 h):** `linear`, `embedding`, `rmsnorm`, `positionwise_feedforward` (SwiGLU), `rope`, `softmax`, `scaled_dot_product_attention`, `multihead_self_attention`, `transformer_block` and `transformer_lm`, each with its test.
- **§3.5 `transformer_accounting` (1 h):** parameters, memory and forward FLOPs of a GPT-2 XL-shaped model in A1's architecture, how the FLOP shares move from GPT-2 small to XL, and what a 16,384-token context does to them. Notes §10 does the same count for a *different* architecture (GPT-2's own: LayerNorm with biases, a GELU MLP, learned positions, tied embeddings); your answer must use A1's.

Plus 1.5 h to read §1–3 of the handout before you code.

**Honor code.** The handout's statement on AI tools allows them for conceptual questions and API documentation, not for implementing any part of the assignment (coding agents and autocomplete included), and the repo's `AGENTS.md` tells AI assistants not to write code for you. Write every line yourself and keep your solutions in a private repository. Nothing in this week's notes or exercises is A1 code; the code reading and the Karpathy chapters come after your tokenizer passes for the same reason.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block, in the order of the 🗓 plan | 2 h |
| ⭐ | Sennrich, Haddow and Birch 2016, with the [paper guide](../../papers/bpe-sennrich.md) | see 📄 | 0.75 h |
| ⭐ | Radford et al. 2019 (GPT-2), with the [paper guide](../../papers/gpt2.md) | see 📄 | 0.75 h |
| | Pagnoni et al. 2024 (BLT): the skim card in 📄 | §2.3 eq. 1, Figs. 3–4 | 0.25 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Sennrich, Haddow and Birch, *Neural Machine Translation of Rare Words with Subword Units* (ACL 2016) | deep | [papers/bpe-sennrich.md](../../papers/bpe-sennrich.md) | `exercises.py` #3 (and #4, #8, #10 for what came after) |
| Radford, Wu, Child, Luan, Amodei and Sutskever, *Language Models are Unsupervised Multitask Learners* (2019) | deep | [papers/gpt2.md](../../papers/gpt2.md) | `exercises.py` #7 (and #1 for bits per byte) |

**Skim card: Pagnoni et al., *Byte Latent Transformer: Patches Scale Better Than Tokens* (2024).** *What:* a byte-level LM with no tokenizer: a small local encoder groups bytes into variable-length patches, a large latent Transformer runs once per patch, and a small local decoder predicts the bytes. *Why:* it attacks every weakness of a fixed vocabulary at once: multilingual inequity, input noise, spelling. *Key result:* the first FLOP-controlled scaling study of byte-level models, up to 8B parameters and 4T training bytes, matching Llama 3 at equal training FLOPs with up to 50% fewer inference FLOPs from longer patches. *Look at:* eq. 1 (next-byte entropy) and §2.3's two patching rules, then Fig. 4 (entropy per byte of a sentence, with the patch starts). Exercise 6 implements both rules. [arXiv:2412.09871](https://arxiv.org/abs/2412.09871)
- Q1: Why must a patching rule decide whether byte *i* starts a patch from bytes ≤ *i* only, and why does BPE not have that property?
- Q2: BLT reports bits per byte, not perplexity. Why is that the only fair choice against a BPE baseline?

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [Broadcast: *Demystifying Modern LLM Pretraining*](https://broadcast.amazon.com/videos/2034787) 🏢 (internal PoA talk) | A pretraining lead's view of the whole field before you dive into one corner of it: next-token prediction and LMs as compressors, the design space (data, architecture, optimizer, on top of scaling laws and systems), why small runs that predict big ones beat one giant run, MFU and goodput, and continued pretraining. Week 9 revisits its optimizer and stability parts. The page shows no duration; the transcript is about 8,600 words, so about an hour | 1 h time-box, counted in 📺 |
| [Broadcast: *DEX AI LLM Knowledge Sharing: Learnings on Tokenization and Embedding*](https://broadcast.amazon.com/videos/1472688) 🏢 🔥 | An introductory internal session: from token to id to embedding vector, the tied embedding and output head, digit-by-digit number tokenization, chat special tokens, and probing what a model "knows" about a team-specific acronym. Useful for the applied framing, not for depth. No duration shown; about 8,000 words of transcript, so about an hour | ~1 h, optional, not in the 40 h |
| [Broadcast: *Alex presents Byte Latent Transformer: Patches Scale Better Than Tokens*](https://broadcast.amazon.com/videos/1418267) 🏢 🔥 | A reading-group walk-through of the BLT paper behind this week's skim card and Exercise 6: patching schemes, entropy patching, the local encoder and decoder, and the FLOP-matched comparison. No duration shown; about 9,300 words of transcript, so about an hour | ~1 h, optional, not in the 40 h |
| [Broadcast: *Language Models are Unsupervised Multitask Learners*](https://broadcast.amazon.com/videos/870493) 🏢 🔥 | A reading-group presentation of the GPT-2 paper; see the 🏢 pairing in [papers/gpt2.md](../../papers/gpt2.md). No duration shown; about 7,600 words of transcript, so about 50 minutes | ~0.75 h, optional, not in the 40 h |

## 🔍 Code reading

**[openai/tiktoken/src/lib.rs](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/src/lib.rs)** (commit `79dc2c0`, version 0.14.0, 702 lines), plus the `encode` wrapper in [`tiktoken/core.py`](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/tiktoken/core.py#L82-L136). It is the tokenizer that A1's tests compare yours against, and the fastest widely used BPE encoder. **Read it only after your A1 tokenizer passes.** Read the performance notes (lines 221–260), `_byte_pair_merge` and `byte_pair_encode` (140–211), `encode_ordinary` and `encode` (360–442) and `_encode_unstable_native` (483–599). Answer before checking [notes.md](notes.md#code-reading-answers):
1. tiktoken has no cache over BPE results (lines 245–254). What replaces it in `encode_ordinary` (360–373), and what do you trade compared with the per-pre-token cache your A1 tokenizer probably has?
2. Lines 145–147 say the ranks are looked up by the merged *bytes*, not by the pair of tokens. Why is that equivalent for BPE trained the usual way, and name two changes to a tokenizer that would break it.
3. `byte_pair_encode` (198–211) switches from `_byte_pair_merge` to `_byte_pair_merge_large` at 100 bytes. What is the complexity of each (lines 174–177), and what kind of input makes the switch necessary?
4. How does `encode` (375–442) treat special tokens that are not in `allowed_special`? Why does the Python wrapper raise on `<|endoftext|>` in ordinary text by default, and what does that protect against?
5. What is an "unstable" token in `_encode_unstable_native` (483–599), and how does it relate to token healing (Exercise 5)?

## 🧪 Exercises

Run: `pytest weeks/w08 -q` (tests) · `python check.py weeks/w08` (gate). These cover what A1 leaves out and never repeat an A1 test: the paper's version of BPE, stochastic and probabilistic tokenizers, tokenizer-independent metrics, streaming, healing, patching, GPT-2's initialization and packing. Python, NumPy and PyTorch only.

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `lm_metrics` | `exercises.py` | Loss, perplexity, bits per byte and bytes per token; only BPB survives a change of tokenizer (notes §8) |
| 2 | `StreamingDetokenizer` | `exercises.py` | Incremental UTF-8: emit each character as soon as it is complete, never a broken one (§2, §6) |
| 3 | `learn_bpe_sennrich`, `segment_sennrich` | `exercises.py` | Sennrich et al. Algorithm 1 with `</w>`, checked against the paper's Figure 1 merges (§3) |
| 4 | `bpe_dropout_encode` | `exercises.py` | BPE-dropout (Provilkov et al. 2020); tests check exact segmentation probabilities (§7) |
| 5 | `heal_last_token` | `exercises.py` | Token healing: back off the prompt's last token and constrain the next one (§6) |
| 6 | `entropy_patch_starts` | `exercises.py` | BLT's global and approximately monotonic patching rules, eq. 1, and the incremental property (§9) |
| 7 | `gpt2_init_` | `exercises.py` | GPT-2 §2.3: std 0.02/√(2L) on the residual projections; tests measure the residual stream's growth with depth (§11) |
| 8 | `unigram_viterbi` | `exercises.py` | The most probable segmentation under a unigram LM (Kudo 2018, eq. 7) in linear time (§7) |
| 9 | `packed_position_ids`, `packed_causal_attention` | `exercises.py` | Document masks, position resets, sliding windows and no `nan` on padding rows (§12) |
| 10 | `unigram_em_step` | `exercises.py` | One EM step for the unigram LM: forward–backward in log space, checked against brute force (§7) |
| D1 | 🐛 After a few merges the vocabulary holds symbols that no merge produced, such as `low</w>` without the merge `(low, </w>)` | `debug_bpe_merge.py` | find and fix the silent bug |
| D2 | 🐛 On uniformly random tokens, where no causal model can beat ln 50 = 3.91 nats, the validation loss falls to about 0.35 | `debug_causal_lm.py` | find and fix the silent bug |

## 🛠 Build: your BPE tokenizer, measured

Train your A1 tokenizer on TinyStories (10K vocabulary) and OpenWebText (32K), save both, encode the data to uint16 arrays for Week 9, and measure compression and throughput. `build/starter.py` imports your code through A1's own `tests/adapters.py` and does the timing, memory measurement and logging; you write four small functions (save, load, streamed encoding, compression ratio). **Target:** A1's tokenizer, BPE and model tests pass; the TinyStories tokenizer's first 1,000 merges equal the reference run's; training in ≤ 30 min and ≤ 30 GB; 4.1169 ± 0.01 bytes per token on TinyStories valid; an exact round trip; ≥ 2 MB/s single-process encoding from a cold start; and `ts_valid.npy` equal to `encode()` of the whole file. All measured by `uv run --project ~/ml-assignments/cs336-assignment1-basics python weeks/w08/build/evaluate.py`. A reference implementation trained in 160 s and encoded at 4.3–8.2 MB/s on an M3 Pro. **Compute:** CPU only, $0. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (25 min):** one EM step of the unigram tokenizer. Delete your `unigram_em_step`, rewrite it from the blank function, then run `pytest weeks/w08 -k test_em_`. Say why you work in log space before you start.
- **Timed coding (15 min, warm-up):** document-masked attention: `pytest weeks/w08 -k packed`.
- **System design (45 min):** design the tokenizer and the data-packing pipeline for pre-training an 8B model on about 15T tokens of web text in 30 languages, plus code and math. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline).
- Spend the remaining 35 min at a whiteboard, out loud: run three BPE merges on {low: 5, lower: 2, newest: 6, widest: 3}, then derive the forward FLOPs of one Transformer block.

## 🆕 State of the art (December 2026)

- **GraphTok**: with prefix caching, agentic requests skip most of the prefill but must still be tokenized in full on the CPU, which becomes the largest part of time-to-first-token. GraphTok runs pre-tokenization, BPE merging and id assembly as one CUDA graph, reproduces the reference ids bit for bit for GPT-2, Llama 3, Qwen 2.5, DeepSeek-V3 and Gemma 3, and lowers mean TTFT in vLLM by 2.1–2.4×. Your throughput number is a serving cost. Source: https://arxiv.org/abs/2610.13325 (verified 2026-12-08)
- **Online tokenization with optimal delay**: Dalirrooyfard and Ye formalize streaming BPE tokenization (emit tokens while the input is still arriving), give a near-linear algorithm whose delay is optimal up to a constant, and report 7.9–34.8× lower latency than tiktoken. A November paper by another author answers one of their open questions: it builds a streaming tokenizer that emits exactly the tokens no continuation can change, and shows that, from GPT-2's 42nd merge on, a string prepended on the left can change a tokenization arbitrarily far away. Source: https://arxiv.org/abs/2610.19139 and https://arxiv.org/abs/2611.13061 (verified 2026-12-08)
- **Greedy BPE's exact approximation ratio**: Baliga, Xie and Byju prove that k greedy merges always save at least ½(1 − (1 − 2/k)^k) of what the best k merges save, so the worst-case ratio is exactly (1 − e⁻²)/2 ≈ 0.432, for the replacement-count rule. The overlapping-count rule real trainers use is pinned between 0.3895 and about 0.4041. Source: https://arxiv.org/abs/2611.08671 (verified 2026-12-08)
- **Universal Byte-Level Encoding (UBE)**: under UTF-8, a 3-byte character costs three symbols before any merge applies, so many scripts start from a worse floor than English. UBE keeps 1–2-byte characters in UTF-8 and routes 3–4-byte characters through UTF-16, cutting cross-language token-count dispersion (Gini 6–14% lower on FLORES-200) and shortening byte-level inputs by 29–33% for scripts written mostly in 3-byte characters. Source: https://arxiv.org/abs/2610.01984 (verified 2026-12-08)
- **Hierarchical byte models lose character skills**: Edman and Fraser find that byte models which pool bytes into words and expand them back (the BLT family) are consistently worse at character manipulation than pure byte-level models, and trace the gap to byte-level attention. Tokenizer-free is not one design. Source: https://arxiv.org/abs/2609.00463 (verified 2026-12-08)
- **PyTorch 2.15 variable-length attention**: `torch.nn.attention.varlen.varlen_attn`, which takes cumulative sequence lengths instead of a dense document mask (Exercise 9), can now dispatch causal attention to cuDNN, including causal grouped-query attention with a paged KV cache. Source: https://github.com/pytorch/pytorch/releases/tag/v2.15.0 (verified 2026-12-08)

## 🔥 Stretch

- Karpathy's tokenizer video, 27:02–57:36 (BPE in code), and his [minbpe exercise](https://github.com/karpathy/minbpe/blob/1acefe89412b20245db5a22d2a02001e547dc602/exercise.md): compare his design choices with yours.
- Build extras in [build/BUILD.md](build/BUILD.md#-stretch): a Rust or PyO3 merge loop, parallel encoding, TinyStories training under 2 minutes, a heap with lazy invalidation, BPE-dropout or token healing inside your own tokenizer, and a unigram tokenizer trained by repeated `unigram_em_step` plus pruning.
- Kudo, [*Subword Regularization*](https://arxiv.org/abs/1804.10959) (2018), §3: the unigram LM and its EM training, the source of Exercises 8 and 10.
- Provilkov, Emelianenko and Voita, [*BPE-Dropout*](https://arxiv.org/abs/1910.13267) (2020): Algorithm 1 and the results tables; Exercise 4 implements it.
- Read the BLT paper fully, then [its code](https://github.com/facebookresearch/blt) for the entropy model.
- The three optional talks in 🏢: tokenization and embeddings (~1 h), the BLT reading group (~1 h) and the GPT-2 reading group (~0.75 h).

## 🗓 Day by day

- **Mon (4.5 h):** CS336 Lecture 1 (1.25) · A1 handout §1–3, read before coding (1.5) · `unicode1`, `unicode2` (0.5) · notes §1–4 (0.5) · Sennrich with the guide (0.75)
- **Tue (4.5 h):** A1 `train_bpe` part 1: pre-tokenization and counting (3) · notes §6–8 (0.5) · Exercises 1–3 (1)
- **Wed (4.5 h):** A1 `train_bpe` part 2: merges, tests pass, the speed test (2) · `starter.py train-ts`, profile it (1) · start `starter.py train-owt` overnight (0.5) · Exercises 4–5 (1)
- **Thu (4.5 h):** A1 `Tokenizer` until its tests pass (3.5) · Karpathy 57:36–1:25:28 (0.5) · notes §5, §9–10 (0.5)
- **Fri (4.5 h):** CS336 Lectures 2 and 3 (2.75) · GPT-2 with the guide (0.75) · notes §11–12 (0.25) · BLT skim card (0.25) · Exercise 6 (0.5)
- **Sat (9 h):** A1 §3.1–3.5, the Transformer modules (5.5) · `starter.py encode` and `experiments`, `evaluate.py` (1.5) · OWT tokenizer: finish, compare with TinyStories (0.5) · Exercises 7–10 and debug drills D1, D2 (1.5)
- **Sun (8.5 h):** `transformer_accounting` (1) · write-up for the A1 §2 questions and the build (1.5) · code reading (2) · Karpathy 1:28:42–1:48:11 and 1:51:41–2:10:20 (0.75) · 🏢 PoA talk or the free alternative (1) · notes §13–14 (0.25) · interview drills (2)

Total: 40 h.

## ✅ Gate (all required before Week 9)

- [ ] `python check.py weeks/w08` shows ✅
- [ ] A1: `uv run pytest tests/test_train_bpe.py tests/test_tokenizer.py tests/test_model.py tests/test_nn_utils.py::test_softmax_matches_pytorch` passes (skips and the expected failure aside)
- [ ] `uv run --project ~/ml-assignments/cs336-assignment1-basics python weeks/w08/build/evaluate.py` prints `build target: PASS`, and your A1 §2 answers, experiment log and write-up are in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Prove that encoding a pre-token by repeatedly merging the lowest-rank pair gives the same tokens as replaying the merge list in order.
  2. Model A: 1.40 nats per token at 4.12 bytes per token. Model B: 0.80 nats per token at 2.30 bytes per token. Which is the better model, and why is per-token loss the wrong thing to compare?
  3. When must a streaming detokenizer hold bytes back, and what is the most it ever holds?
  4. Why does GPT-2 scale its residual projections by 1/√N at initialization? What is N for GPT-2 small, and what std do the projections get?
  5. You pack documents into fixed-length rows. What goes wrong without a document mask, when must position ids restart, and what happens on padding rows?
  6. Count the parameters and the forward FLOPs per 256-token sequence of a GPT-2-style model with V = 10,000, T = 256, d = 512, L = 4 (tied embeddings, learned positions, biases).

## 🆘 Stuck?

- **`test_train_bpe` merges differ from the reference after a few hundred merges:** ties must go to the lexicographically greater pair of *bytes*, compared as a pair (A1 §2.4). Comparing decoded strings or concatenations gives a different order.
- **`test_train_bpe_speed` fails:** you recount every pair after every merge. Keep pair counts and update only the pre-tokens that contain the merged pair (notes §5, after your code passes the correctness tests).
- **Pairs across `<|endoftext|>` show up:** split on the special tokens *before* the regex, and cut parallel chunks only at `<|endoftext|>`.
- **Training on OpenWebText runs out of memory:** never read the 11.9 GB file at once. Pre-tokenize chunk by chunk (cut at `<|endoftext|>`) in a worker pool and merge the counters.
- **`ts_valid.npy` differs from `encode()` by about 0.1%:** you encoded line by line. At a line end, " \n" is one pre-token and "\n\n\n" becomes three, unlike inside the text; `encode_iterable` must not split pre-tokens at chunk boundaries (notes §6, BUILD.md).
- **Throughput is far below 2 MB/s:** cache the tokens of each distinct pre-token; most pre-tokens repeat.
- **`U+FFFD` in decoded text:** you decode tokens one at a time. Concatenate the bytes first (Exercise 2 shows the streaming version).
- **`evaluate.py` cannot import `tests.adapters`:** run it with `uv run --project <your A1 checkout>`, and pass `--a1` if your checkout is not at `~/ml-assignments/cs336-assignment1-basics`.
- **An A1 model test is off by a little:** check the order of the weight dimensions (A1 stores `W` as `(d_out, d_in)`) and whether your RMSNorm upcasts to float32.
- **`check.py` is below 100%:** run `pytest weeks/w08 -k <name> -q`. Each assertion message names the likely mistake.
