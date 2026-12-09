# Week 7 · Attention and Transformers

> **Phase 2: Sequence models** · ~40 h · [← Week 6](../w06/README.md) · [Week 8 →](../w08/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w07`

> 💡 **Big idea:** An RNN reads a sentence once and must remember it all in one vector; attention lets every word look back at every other word and pull out what it needs, like an open-book exam instead of a closed-book one. Stack attention with small per-word networks, add positions and residual connections, and you have the Transformer: the architecture behind every model in the rest of this course. This week you derive it, implement its pieces against PyTorch's, and train one on Shakespeare.

🎯 **By Sunday you can:**
1. Derive scaled dot-product attention, its $1/\sqrt{d_k}$ scaling (a variance argument) and its backward pass, including $D = \mathrm{rowsum}(dO\circ O)$, and check each against autograd.
2. Implement masked multi-head attention that matches `nn.MultiheadAttention` to 1e-10 with padding and causal masks, and a KV cache that matches full causal attention under chunked prefill.
3. Prove that a sinusoidal position code at $p+k$ is a fixed rotation of the code at $p$, and implement FlashAttention's online-softmax forward pass without ever building the $L\times S$ score matrix.
4. Pass all of CS224n Winter 2026 Assignment 3's unit tests (a GPT-2 style decoder from scratch) and CS231n 2026 Assignment 3 Q1's checks (Transformer captioning, ViT above 0.45 CIFAR-10 accuracy).
5. Train a 10.8M-parameter character GPT to validation loss ≤ 1.5 nats per character on Tiny Shakespeare, and measure what positions, residuals, multiple heads and LayerNorm each buy with four ablations.

## ⏱ Hour budget

Assignment-heavy week: two university assignments plus the build.

| Block | Hours |
|---|---|
| 📺 Lectures | 6 |
| 📖 Reading + 📄 papers + 📝 notes | 4 |
| 🎓 Assignment + 🛠 Build (CS224n A3 7 h, CS231n A3 Q1 5 h, build 10 h) | 22 |
| 🧪 Exercises + debug drills | 4 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [CS224n, Spring 2024 playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOaMFbaqxPDoLWjDaRAdP9D) 🆓: [Lecture 8, *Self-Attention and Transformers*](https://www.youtube.com/watch?v=LWMzyfvuehA) (recorded in 2023, 77 min) | The whole lecture: why self-attention replaces recurrence, then the Transformer's pieces one at a time (notes §2–6). The Winter 2026 videos are for enrolled students only; the course page points to this playlist | 1.3 h |
| ⭐ | Karpathy, [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY) 🆓 ([Zero to Hero playlist](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ), 116 min) | All of it, coding along in a scratch file. It builds almost exactly this week's build model, on the same data | 2.1 h |
| | CS224n Spring 2024, [Lecture 7, *Attention, Final Projects and LLM Intro*](https://www.youtube.com/watch?v=J7ruSOIzhrE) 🆓 (78 min) | Attention for sequence-to-sequence models (Bahdanau's idea, notes §1); the final-project and LLM-intro parts are context | 1.3 h |
| | CS224n Spring 2024 playlist, [Lecture 9, *Pretraining*](https://www.youtube.com/watch?v=DGfCRXuNA2w) 🆓 (79 min) | Pretraining encoders, decoders and encoder-decoders, then fine-tuning them (notes §10). Recorded in 2023 | 1.3 h |
| | [CS231n Spring 2025, Lecture 8, *Attention and Transformers*](https://www.youtube.com/watch?v=RQowiOF_FvQ) 🆓 ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16), 67 min) | Optional swap for Lecture 7 if you already know seq2seq attention from Week 6: the vision view, including the ViT you build in CS231n A3 Q1 | (swap) |

The Winter 2026 slides are public: [*Transformers*](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture05-transformers.pdf) and [*Pretraining (Scaling, Systems, Data)*](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture07-pretraining.pdf). Skim them after each video to see what changed since 2024.

## 🎓 University assignment

**CS224n Assignment 3, *Self-Attention and Transformers* (Winter 2026), all of Q1–Q3b this week.** [Handout](https://web.stanford.edu/class/cs224n/assignments_w26/a3.pdf) · [Code](https://web.stanford.edu/class/cs224n/assignments_w26/a3.zip) · [Course page](https://web.stanford.edu/class/cs224n/)

This is the newest public offering. In Winter 2026 it replaced Winter 2025's machine-translation assignment, and Assignment 4 became LLM evaluation; Winter 2025's pretraining assignment is in 🔥.

```bash
mkdir -p ~/ml-assignments/cs224n-a3 && cd ~/ml-assignments/cs224n-a3
curl -LO https://web.stanford.edu/class/cs224n/assignments_w26/a3.zip && unzip a3.zip
cd cs224n-A3-student
conda create -n cs224n-A3 python=3.10 && conda activate cs224n-A3   # the README's setup
pip install -r requirements.txt
cd tests && pytest          # gate: every test passes (run one with pytest test_student.py::test_forward)
```

- **Q1, attention exploration (written, 14 points, 1.5 h):** when attention copies one value, how one query averages two values, and why random key norms make single-head averaging noisy while two heads fix it. Do it on paper after notes §2–4.
- **Q2, position embeddings (written, 6 points, 0.7 h):** prove that a Transformer layer without positions is permutation-equivariant, then reason about sinusoidal codes. Notes §5 checks the first part numerically.
- **Q3a, a GPT-2 style decoder (code, 20 points, 2.8 h):** `MLP`, `CausalAttention`, `DecoderBlock`, `Transformer.forward` and greedy `Transformer.generate` in `model_solution.py`, in that order, each with its own unit test.
- **Q3b, training (code, 10 points, 2 h):** `get_loss_on_batch` (shift the targets by one), then run `train.py`, which trains for 100 steps on the first 1% of TinyStories and saves `losses_and_grad_norms.png`. Through Hugging Face `datasets` it downloads the whole training split once before keeping that 1%, so start it on a good connection. The loss must go down.
- **Q3c (bonus)** is 🔥.

Then **CS231n Assignment 3, Q1: *Image Captioning with Transformers* (Spring 2026), 5 h.** [Handout](https://cs231n.github.io/assignments2026/assignment3/) · [Starter code](https://cs231n.github.io/assignments/2026/assignment3.zip). Download the zip, unzip it into `cs231n/assignments/assignment3/` in your Google Drive, and open `Transformer_Captioning.ipynb` in Colab; its first cell mounts Drive and downloads COCO. You implement `PositionalEncoding`, `MultiHeadAttention`, the rest of `TransformerDecoderLayer` and `CaptioningTransformer.forward`, then a ViT on CIFAR-10 (`PatchEmbedding`, `TransformerEncoderLayer`, `VisionTransformer.forward`). Gate: every `rel_error` check meets the threshold printed above it, the small-data overfit reaches the notebook's final loss below 0.05, and your ViT exceeds 0.45 test accuracy after 2 epochs. Q2–Q4 (self-supervised learning, diffusion, CLIP and DINO) are 🔥 here and return in Weeks 18–19.

**Honor code.** CS224n asks students "to not look at solutions or implementations online", and CS231n says the same about the many old solutions posted online. Both forbid using generative AI to do substantial parts of the work (the CS231n notebook asks you to declare any use). You are not enrolled, but the rules are what make the practice work: write every line yourself and never publish your solutions.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 1.5 h |
| ⭐ | Vaswani et al. 2017, with the [paper guide](../../papers/transformer.md) | see 📄 | 1 h |
| ⭐ | Bahdanau et al. 2014, with the [paper guide](../../papers/bahdanau-attention.md) | see 📄 | 0.75 h |
| | [CS224n *Note 10: Self-Attention & Transformers*](https://web.stanford.edu/class/cs224n/readings/cs224n-self-attention-transformers-2023_draft.pdf) (Hewitt, Winter 2023 draft, 18 pages) 🆓 | §2.1–2.5 (a minimal self-attention architecture: key-query-value, positions, nonlinearity, future masking) and §3.1–3.4 (multi-head attention, LayerNorm, residuals, logit scaling). Skim §1 and §3.5–3.7 | 0.5 h |
| | Xiong et al. 2020: the skim card in 📄 | Theorem 1, Figs. 1 and 3 | 0.25 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Bahdanau, Cho and Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate* (2014, ICLR 2015) | deep | [papers/bahdanau-attention.md](../../papers/bahdanau-attention.md) | `exercises.py` #5 |
| Vaswani et al., *Attention Is All You Need* (NIPS 2017) | deep | [papers/transformer.md](../../papers/transformer.md) | `exercises.py` #1, #2, #3, #4, #6 |

**Skim card: Xiong et al., *On Layer Normalization in the Transformer Architecture* (ICML 2020).** *What:* compares the paper's Post-LN block, $\mathrm{LN}(x + F(x))$, with the Pre-LN block, $x + F(\mathrm{LN}(x))$, at initialization. *Why:* it explains the warmup in the Transformer's learning-rate schedule (eq. 3, Exercise 1) and why GPT-2 and your build use Pre-LN. *Key result:* Theorem 1 bounds the gradient of the last FFN layer by $O(d\sqrt{\ln d})$ for Post-LN, whatever the depth $L$, and by $O(d\sqrt{\ln d / L})$ for Pre-LN, and the experiments train Pre-LN without warmup to comparable results in less time. *Look at:* Fig. 1 (the two layer layouts) and Fig. 3 (gradient norms by layer at initialization). [arXiv:2002.04745](https://arxiv.org/abs/2002.04745)
- Q1: Why do large gradients near the output at initialization make a warmup necessary for Post-LN?
- Q2: Pre-LN adds one LayerNorm that Post-LN doesn't need. Where, and why?

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [Broadcast: *Transformer Architecture Fundamentals Explained: Self-Attention, Encoders, Decoders & Multi-Head Attention*](https://broadcast.amazon.com/videos/1869834) 🏢 🔥 | Part 1 of a two-part internal lecture series: self-attention, Q/K/V, multi-head attention, sinusoidal positions, the encoder and decoder, the $O(L^2)$ cost, and BERT vs GPT vs encoder-decoder, all worked on Amazon customer-behavior event sequences, including when gradient-boosted trees still beat a Transformer. It is introductory: watch it for the applied framing, not for depth. The page shows no duration; the speaker plans "an hour" and the transcript runs about 9,500 words | ~1 h, optional, not in the 40 h |

The MLU course catalog has no Transformer or NLP course (searched 2026-12-08), and the spec lists no internal anchor for this week, so nothing internal is required.

## 🔍 Code reading

**[karpathy/nanoGPT/model.py](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py)** (commit `3adf61e`, the current `master`, 330 lines). It is the reference GPT that Karpathy's video and your build follow, so read it after you have written your own. Read `CausalSelfAttention` (lines 29–76), `Block` (94–106), `GPT.__init__` and `get_num_params` (120–160), `forward` (170–193), `estimate_mfu` (289–303) and `generate` (305–330). Its README now calls the repo deprecated and points to its successor, nanochat (Week 17); the model code is still the clearest small GPT there is. Answer before checking [notes.md](notes.md#code-reading-answers):
1. Trace the shapes through `CausalSelfAttention.forward` (lines 52–76). Why does line 72 call `.contiguous()` before `.view`?
2. Line 64 passes `is_causal=True`. Which mask does that apply, and when would it be wrong? Why does the slow path need the `bias` tensor of line 49, why is it a buffer rather than a parameter, and why does `from_pretrained` skip it (line 235)?
3. How many parameters does weight tying (line 138) save for GPT-2 small (vocabulary 50,257, width 768)? Why does `get_num_params` subtract the position table but not the token table (lines 150–160)?
4. Why initialize every parameter whose name ends in `c_proj.weight` with std $0.02/\sqrt{2\,n_{\text{layer}}}$ (lines 143–145)? Why exactly those?
5. Derive `flops_per_token = 6*N + 12*L*H*Q*T` (line 296). Is it exact for causal attention?

## 🧪 Exercises

Run: `pytest weeks/w07 -q` (tests) · `python check.py weeks/w07` (gate). These cover what the two assignments don't: the original paper's equations, decoding, caching, and the attention backward and FlashAttention derivations. Don't call `F.scaled_dot_product_attention`, `nn.MultiheadAttention`, `F.cross_entropy` or autograd inside your solutions: the tests use them as references.

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `noam_lr` | `exercises.py` | The warmup-then-$1/\sqrt{\text{step}}$ schedule, Vaswani eq. 3 (notes §9.2) |
| 2 | `sinusoidal_positions` | `exercises.py` | §3.5 encodings; tests check that an offset is one fixed rotation (§5) |
| 3 | `scaled_dot_product_attention` | `exercises.py` | Eq. 1 with masks, a stable softmax at scores of 1e4 (even when a masked key holds the row's top score), and fully masked rows that give zeros, not `nan` (§2–3) |
| 4 | `label_smoothed_cross_entropy` | `exercises.py` | §5.4 label smoothing with padding; matches `F.cross_entropy(label_smoothing=0.1)` (§9.1) |
| 5 | `additive_attention` | `exercises.py` | Bahdanau eqs. 5–6 and App. A.1.2, all decoder steps at once with $U_ah$ computed once; a test counts torch calls to prove there are no Python loops (§1) |
| 6 | `multi_head_attention` | `exercises.py` | §3.2.2 with packed projections, padding and causal masks, no loop over heads; matches `nn.MultiheadAttention` (§4) |
| 7 | `KVCache` | `exercises.py` | Prefill, decode and chunked prefill with the bottom-right causal mask (§3, §9.3) |
| 8 | `beam_search` | `exercises.py` | Beam search with the GNMT length penalty of §6.1 (§9.2) |
| 9 | `attention_backward` | `exercises.py` | $dQ$, $dK$, $dV$ by hand, checked against autograd, stable at scores of 1e3; key gradients sum to zero (§7) |
| 10 | `flash_attention_forward` | `exercises.py` | Tiles and the online softmax; tests spy on every tensor op to prove that no full score matrix exists and that only the key blocks are a Python loop, and probe the $m_0 = -\infty$ and mask-before-max edge cases (§8) |
| D1 | 🐛 On i.i.d. random tokens, where nothing can beat ln 32 = 3.47 nats, the training loss falls below 1.0 | `debug_causal_lm.py` | find and fix the silent bug |
| D2 | 🐛 Generation with a KV cache disagrees with generation without one after the first token | `debug_kv_generate.py` | find and fix the silent bug |

## 🛠 Build: a Shakespeare GPT with ablations

Write the model in `build/starter.py` (causal self-attention, the MLP, a Pre-LN block, the GPT with tied embeddings, and sampling); the data, the training loop and the logging are done. Train nanoGPT's `shakespeare_char` configuration (6 layers, 6 heads, width 384, context 256, 10.77M parameters), then four ablations at the same budget: no position embeddings, no residual connections, one head, and no LayerNorm. Explain each result. **Target:** baseline validation loss ≤ 1.5 nats per character over the whole validation split (111,540 characters), a causal model, and four honestly logged ablations, all checked by `python weeks/w07/build/evaluate.py`. nanoGPT's README reports 1.4697 for this configuration on an A100; the reference solution measured 1.4706 on an M3 Pro after 1,500 iterations. **Compute:** a free Colab T4 or an Apple-silicon Mac, $0. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (30 min):** FlashAttention's forward pass. Delete your `flash_attention_forward`, rewrite it from the blank function, then run `pytest weeks/w07 -k flash_attention`. Say the invariant out loud as you go.
- **Timed coding (20 min, warm-up):** masked attention from a blank function: `pytest weeks/w07 -k sdpa`.
- **System design (45 min):** design a service that translates customer product reviews between English and five other languages, with new reviews readable everywhere within 10 minutes and on-demand translation of any old review under 1 s. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline).
- Spend the remaining 25 min deriving $dS = P\circ(dP - D)$ on a whiteboard, out loud.

## 🆕 State of the art (December 2026)

- **Kimi K3 and Attention Residuals**: Moonshot's 2.8T-parameter open MoE (104B active, 1M-token context) is built on Kimi Delta Attention and Attention Residuals, which replace the fixed sum $x + F(x)$ of notes §6 with softmax attention over the outputs of earlier layers, so even the residual stream is now attention. Source: https://arxiv.org/abs/2607.24653 and https://arxiv.org/abs/2603.15031 (verified 2026-12-08)
- **DeepSeek-V4.1-Flash**: a 552B-parameter MoE with a 1M-token context and a "causal encoder-decoder" design. Cross-layer KV reuse plus FP4 KV caching cut its global KV cache to 890 bytes per token, about a quarter of DeepSeek-V4-Flash's. The KV cache of notes §9.3 is now the number model reports compete on. Source: https://arxiv.org/abs/2609.19969 (verified 2026-12-08)
- **Broken symmetry in BF16 attention**: pretraining a 450M-parameter model with FlashAttention-3 in BF16, the gradient norm grew a thousandfold after 25B tokens. Fixing a fused multiply-add in the forward softmax stops the blow-up, but the query gradient stays wrong because of exactly the identity of notes §7: each row of $dS$ should sum to zero, and BF16 rounding breaks that, leaking the mean key into the query gradient. GProj, two rank-one corrections per row, restores FP32-quality gradients for 4.7% more step time. Your Exercise 9 tests this invariant. Source: https://arxiv.org/abs/2609.34272 (verified 2026-12-08)
- **Attention sinks under test**: a sigmoid gate on the attention output (Qiu et al., 2025) was reported to remove attention sinks, heads that dump their weight on the first token. A September 2026 study that measured sinks in four small models finds that the training objective, not the architecture, produces the sink, and that gating did not reproduce its published effect at their scale. Read claims about attention variants with care. Source: https://arxiv.org/abs/2505.06708 and https://arxiv.org/abs/2609.08574 (verified 2026-12-08)
- **Relative positions generalize, absolute positions memorize**: proves that rotary encodings make the attention logit a function of the offset alone, so a rule learned on short sequences holds at every length. On a minimal retrieval task, learned absolute positions, like your build's, instead pin the trained head to a position inside the training range. Your build can't even run past `block_size`, because `wpe` has no row for it; this paper argues that even with extra rows, a learned absolute head would not extrapolate. Source: https://arxiv.org/abs/2607.18759 (verified 2026-12-08)

## 🔥 Stretch

- **CS224n A3 Q3c (bonus):** three different, compounding changes that lower the loss after 100 training steps.
- **CS224n Winter 2026 [Assignment 4, *LLM Evals*](https://web.stanford.edu/class/cs224n/assignments_w26/a4.pdf):** closed-ended benchmarking (GSM8K), LLM-as-judge and red-teaming. It queries Gemini through Google Vertex AI: Stanford students claim course credits, so you need your own Google Cloud project with billing. Better done in Week 22 (Evals).
- **CS224n Winter 2025 [Assignment 4, *Self-Attention, Transformers, and Pretraining*](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1254/assignments_w25/a4.pdf):** pretrain a small character Transformer with span corruption, then fine-tune it to answer "Where was person [x] born?". The handout budgets about an hour of GPU pretraining, done twice. It is the best hands-on demo of notes §10.
- **CS224n Winter 2025 [Assignment 3, *Neural Machine Translation*](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1254/assignments_w25/a3.pdf):** Mandarin-to-English translation with a bidirectional-LSTM encoder, an LSTM decoder and multiplicative attention: Bahdanau's architecture end to end, with a different score.
- **CS231n A3 Q2–Q4:** self-supervised learning, DDPM and CLIP/DINO (they come back in Weeks 18–19).
- **Build extras:** sinusoidal instead of learned positions; Post-LN with and without warmup (reproduce Xiong's claim); sweep the number of heads at fixed width, as in Table 3 (A); add a KV cache to `generate` and measure the speedup.
- Read the [FlashAttention paper](https://arxiv.org/abs/2205.14135) §3 and Algorithm 1 next to your Exercise 10; you write it in Triton in Week 10.
- The Broadcast talk in 🏢 (~1 h).

## 🗓 Day by day

- **Mon (4.5 h):** CS224n Lecture 7 (1.3) · notes §0–1 (0.3) · Bahdanau with the guide (0.75) · Exercise 5 (0.25) · Exercises 1–2 (0.5) · CS224n A3 setup and Q1 (1.4)
- **Tue (4.5 h):** CS224n Lecture 8 (1.3) · notes §2–4 (0.4) · Vaswani with the guide (1) · Exercises 3 and 6 (1) · CS224n A3 Q1 finished, Q2 (0.8)
- **Wed (4.5 h):** Karpathy, *Let's build GPT* (2.1) · notes §5–6 (0.3) · CS224n Note 10 (0.5) · CS224n A3 Q3a: `MLP`, `CausalAttention`, `DecoderBlock` (1.6)
- **Thu (4.5 h):** notes §7–8 (0.3) · Xiong skim card (0.25) · Exercises 7, 9 and 10 (1) · CS224n A3 Q3a: `forward`, `generate` (1.2) · Q3b: `get_loss_on_batch`, `train.py` (1) · Build part 1: the model (0.75)
- **Fri (4.5 h):** CS224n Lecture 9 (1.3) · notes §9–12 (0.2) · Exercises 4 and 8 (0.75) · debug drills D1 and D2 (0.5) · Build part 1: smoke test, start the baseline (1.75)
- **Sat (9 h):** CS231n A3 Q1 (5) · CS224n A3: rerun all tests, finish the Q3b plot and write-up (1) · Build part 2: the four ablations, `evaluate.py` (3)
- **Sun (8.5 h):** Build part 3: `evaluate.py` PASS, experiment log, write-up (4.5) · code reading (2) · interview drills (2)

Total: 40 h.

## ✅ Gate (all required before Week 8)

- [ ] `python check.py weeks/w07` shows ✅
- [ ] CS224n A3: `cd tests && pytest` passes every test, and `train.py`'s loss curve goes down
- [ ] CS231n A3 Q1: every check in `Transformer_Captioning.ipynb` meets its stated threshold, and the ViT exceeds 0.45 test accuracy
- [ ] `python weeks/w07/build/evaluate.py` prints `build target: PASS`, and your experiment log and write-up are in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Why do we divide attention scores by $\sqrt{d_k}$? Give the variance argument and say what goes wrong without it.
  2. Give every tensor shape in multi-head self-attention for an input `(B, T, E)` with `h` heads, and count its parameters and FLOPs.
  3. Why does a Transformer need position information, and how do sinusoidal encodings encode relative offsets?
  4. Derive $dS$ for $O = \mathrm{softmax}(cQK^\top)V$, and explain why $D = \mathrm{rowsum}(dO\circ O)$.
  5. How does FlashAttention compute exact attention without storing the $L\times S$ matrix, and what does it keep for the backward pass?
  6. What does a KV cache store, how many bytes per token does your build model need in FP16, and why does a chunk after a prefix need a bottom-right causal mask?

## 🆘 Stuck?

- **Your loss is far below ln(vocabulary size) too early, or near zero:** your model sees the future. Check the mask is applied (D1) and run `evaluate.py`'s causality check.
- **`nan` in attention:** a row with no allowed key, or `-inf` minus `-inf`. Test a fully masked row (Exercise 3) and subtract a finite row max.
- **Your MHA differs from `nn.MultiheadAttention` by a lot:** its masks are `True` where attention is *blocked*; ours are `True` where it is *allowed*. Also check you split heads with `view(B, T, h, d).transpose(1, 2)`.
- **Cached generation drifts after the first token:** the position ids of new tokens must start at the cache length (D2), and a multi-token chunk needs the bottom-right mask (Exercise 7).
- **CS224n A3 tests can't import your code:** run `pytest` from inside `tests/`, as the README says.
- **CS224n `train.py` is slow to start:** it downloads TinyStories and the GPT-2 tokenizer once, then caches the tokenized data in `./datasets/`.
- **CS231n Colab can't find `cs231n`:** `FOLDERNAME` in the first cell must match where you unzipped the assignment in Drive.
- **The build loss plateaus near 2.5:** that is what a bigram model gets (2.48 on this validation split, with add-one smoothing), so attention isn't helping. Check the causal mask, the head split and that the blocks really run.
- **`evaluate.py` says an ablation trained for a different number of iterations:** train all five runs with the same `--max_iters` (`--run all` does this).
- **The build is slow on a Mac:** pass `--device mps`. Check `python -c "import torch; print(torch.backends.mps.is_available())"`.
- **`check.py` is below 100%:** run `pytest weeks/w07 -k <name> -q`. Each assertion message names the likely mistake.
