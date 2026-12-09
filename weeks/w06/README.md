# Week 6 · Word vectors and RNN language models

> **Phase 2: Sequence models** · ~40 h · [← Week 5](../w05/README.md) · [Week 7 →](../w07/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w06`

> 💡 **Big idea:** Language is a sequence of symbols, and a model can only generalize across symbols if similar ones get similar vectors. This week you learn those vectors the way word2vec does, by predicting a word's neighbours, and then use them in models that predict the next token: first from a fixed window (Bengio 2003), then from a running memory (an RNN). Think of it as giving the model a map instead of a phone book: on a map, things that behave alike sit close together, so what it learns about one place transfers to its neighbours.

🎯 **By Sunday you can:**
1. Derive the gradient of the skip-gram negative-sampling loss and show on paper that its optimum is $\mathrm{PMI}(w,c) - \log k$.
2. Train skip-gram word2vec from scratch on text8 (17M tokens) to at least 0.33 accuracy on the Google analogy questions (3CosAdd, top 30,000 words), measured by `evaluate.py`.
3. Implement Bengio et al.'s neural language model from eq. (1) and count its parameters with the paper's formula.
4. Derive backpropagation through time for a tanh RNN, prove $\lVert\delta_{t-1}\rVert \le \lVert W_{hh}\rVert_2\lVert\delta_t\rVert$, and show the vanishing and exploding cases numerically.
5. Train a 2-layer character-level LSTM on Tiny Shakespeare with stateful truncated BPTT and correctly placed gradient clipping to a validation loss of at most 1.60 nats per character (2.31 bits), the baseline Week 7's Transformer must beat on the same split.
6. Pass the CS224n A1 notebook and A2's parser checks, with a dev UAS above 87 for your neural dependency parser.

## ⏱ Hour budget

This is an assignment-heavy week (CS224n A1 and A2), so it uses the spec's assignment-heavy budget.

| Block | Hours |
|---|---|
| 📺 Lectures (includes the optional 🏢 time-box) | 6 |
| 📖 Reading + 📄 papers + 📝 notes | 4 |
| 🎓 Assignment + 🛠 Build (CS224n A1 3 h, A2 9 h, build 10 h) | 22 |
| 🧪 Exercises + debug drills | 4 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [Stanford CS224n, Spring 2024 (Manning)](https://www.youtube.com/playlist?list=PLoROMvodv4rOaMFbaqxPDoLWjDaRAdP9D) 🆓 | [Lecture 1: Intro and Word Vectors](https://www.youtube.com/watch?v=DzpHeXVSC5I) (80 min), all of it: word meaning, word2vec, the softmax gradient you derive in A2 | 1.3 h |
| ⭐ | same | [Lecture 2: Word Vectors and Language Models](https://www.youtube.com/watch?v=nBor4jfWetQ) (79 min). Watch the first 60 min, sections 1–7 of the lecture plan (optimization, word2vec details, negative sampling, count-based methods and GloVe, evaluation, word senses). Skip sections 8–9 (classification and neural network basics, which Weeks 3–4 covered) | 1 h |
| ⭐ | same | [Lecture 5: Recurrent Neural Networks](https://www.youtube.com/watch?v=fyc0Jzr74y4) (79 min). Skip the first 10 min ("a bit more about neural networks"); watch language modeling, RNNs, and vanishing and exploding gradients | 1.2 h |
| ⭐ | same | [Lecture 6: Sequence to Sequence Models](https://www.youtube.com/watch?v=Ba6Fn1-Jsfw) (77 min), all of it: LSTMs, gradient clipping, bidirectional and multi-layer RNNs, neural machine translation | 1.3 h |
| ⭐ | [Karpathy, *Building makemore Part 2: MLP*](https://www.youtube.com/watch?v=TCH_1BHY58I) 🆓 | All 76 min: Bengio et al. 2003 built live in PyTorch, with embeddings, a train/dev/test split and learning-rate search. Exercise 7 is the same model from the paper's equations | 1.2 h |
| | same | [Lecture 4: Dependency Parsing](https://www.youtube.com/watch?v=KVKvde-_MYc) (79 min), all of it: transition-based parsing and Chen and Manning's neural parser, the exact model of A2 Part 3. Watch it on Friday before Part 3 | counted in 🎓 (1.3 h of A2's 9 h) |
| | 🏢 *MLU NLP1 – Lecture 3* (see [🏢 Internal](#-internal)), as an alternative to Lecture 5 above | Time-box 1.2 h: the recurrent-network part. **Free alternative of the same length:** CS224n Lecture 5 above | (swap) |

## 🎓 University assignment

**Stanford CS224n, Winter 2026: Assignment 1 (Exploring Word Vectors) and Assignment 2 (Word2Vec and Dependency Parsing), both in full.** [Course page](https://web.stanford.edu/class/cs224n/) · [A1 code](https://web.stanford.edu/class/cs224n/assignments_w26/a1.zip) · [A2 handout](https://web.stanford.edu/class/cs224n/assignments_w26/a2.pdf) · [A2 code](https://web.stanford.edu/class/cs224n/assignments_w26/a2.zip)

Winter 2026 is the newest offering with public materials (checked 2026-12-08). The assignments are distributed as zip files, not a repository. There is no public autograder: enrolled students submit to Gradescope, so you use the notebook's sanity checks, A2's built-in tests and A2's stated performance targets as your grader.

```bash
mkdir -p ~/ml-assignments && cd ~/ml-assignments
curl -LO https://web.stanford.edu/class/cs224n/assignments_w26/a1.zip && unzip -q a1.zip -d cs224n-a1
curl -LO https://web.stanford.edu/class/cs224n/assignments_w26/a2.zip && unzip -q a2.zip -d cs224n-a2
curl -L -o cs224n-a2/a2.pdf https://web.stanford.edu/class/cs224n/assignments_w26/a2.pdf

# A1: a Jupyter notebook (its README uses conda; env.yml pins the versions it expects)
cd ~/ml-assignments/cs224n-a1/student && conda env create -f env.yml && conda activate cs224n
python -m ipykernel install --user --name cs224n   # then pick the cs224n kernel in Jupyter (A1's README, step 3)
jupyter notebook exploring_word_vectors.ipynb      # run the sanity-check cells after Q1.1-1.3

# A2: Python files plus a written part
cd ~/ml-assignments/cs224n-a2/a2 && conda env create -f local_env.yml && conda activate cs224n_a2
python parser_transitions.py part_c && python parser_transitions.py part_d   # gate: both pass
python parser_model.py -e -f                                                  # gate: both sanity checks pass
python run.py -d      # debug mode: train loss < 0.2 and dev UAS > 65
python run.py         # full run (up to 15 min): train loss < 0.08 and dev UAS > 87 (gate)
```

- **A1 (3 h, Mon–Tue).** Part 1, count-based vectors (Q1.1–1.5): a co-occurrence matrix and SVD, the count route of notes §3. Part 2, prediction-based vectors (Q2.1–2.9): GloVe vectors, similarity, analogies and the bias questions. The notebook downloads its corpus and the GloVe vectors on first run.
- **A2 Part 1 (2 h, Wed).** "Understanding word2vec" (a)–(g): the naive-softmax gradients with respect to $v_c$, $U$ and each $u_w$, plus the Leaky ReLU and sigmoid derivatives. Do it on paper first; notes §2.1–2.2 do the negative-sampling version, which A2 no longer asks for, and Exercise 4 tests it.
- **A2 Part 2 (1 h, Thu).** Adam's momentum and adaptive learning rates, and inverted dropout's scaling factor $\gamma$.
- **A2 Part 3 (6 h, Fri–Sat, including CS224n Lecture 4).** A transition-based dependency parser: (a)–(b) transitions by hand, (c) `PartialParse`, (d) minibatch parsing, (e) the feed-forward parser model in `parser_model.py` (no `nn.Linear` or `nn.Embedding` allowed) and the training loop in `run.py`. Report your best dev UAS and the test UAS. The model is Bengio-style: embeddings of 36 features, concatenated, then one hidden layer.

**Honor code:** CS224n's materials are public, but its course page expects students "to not look at solutions or implementations online", says it uses automated methods to detect overly similar solutions, and applies the Stanford Honor Code to anyone taking it for credit. Don't look up solutions yourself, and keep your answers in a private repository so they never become someone else's.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block (§0–2 Mon, §3–4 Tue, §5 Wed, §6 Thu) | 1.5 h |
| ⭐ | Mikolov et al. 2013, with the [paper guide](../../papers/word2vec.md) | see 📄 | 1 h |
| ⭐ | Bengio et al. 2003, with the [paper guide](../../papers/bengio-nplm.md) | see 📄 | 1 h |
| | The two skim cards below (GloVe, seq2seq) | | 0.5 h |
| | [CS224n notes: *Word Vectors II: GloVe, Evaluation and Training*](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes02-wordvecs2.pdf) and [*Language Models, RNN, GRU and LSTM*](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes05-LM_RNN.pdf) 🆓 | Reference while you do A1–A2 and the build; not counted | – |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Mikolov, Sutskever, Chen, Corrado and Dean, *Distributed Representations of Words and Phrases and their Compositionality* (2013) | deep | [papers/word2vec.md](../../papers/word2vec.md) | `exercises.py` #4 (also #2, #6) |
| Bengio, Ducharme, Vincent and Jauvin, *A Neural Probabilistic Language Model* (2003) | deep | [papers/bengio-nplm.md](../../papers/bengio-nplm.md) | `exercises.py` #7 |
| Pennington, Socher and Manning, *GloVe* (2014) | skim | card below | – |
| Sutskever, Vinyals and Le, *Sequence to Sequence Learning with Neural Networks* (2014) | skim | card below | – |

**Skim card: GloVe: Global Vectors for Word Representation (2014).** *What:* word vectors fitted by weighted least squares to the logs of global co-occurrence counts. *Why:* it joins the count methods (LSA, PMI) and the prediction methods (word2vec) in one objective, and explains where the linear analogy structure comes from (ratios of co-occurrence probabilities). *Key result:* 75.0% on the word analogy task with 300-dimensional vectors trained on 42B tokens (Table 2). *Look at:* eq. (8), $J = \sum_{i,j} f(X_{ij})(w_i^\top\tilde w_j + b_i + \tilde b_j - \log X_{ij})^2$, and the weighting function of eq. (9) and Fig. 1, with $x_{\max} = 100$ and $\alpha = 3/4$. [EMNLP 2014, ACL Anthology](https://aclanthology.org/D14-1162/)
- Q1: Why must the weighting function satisfy $f(0) = 0$, and why should it be capped for large counts?
- Q2: Notes §3.2 shows that SGNS fits $\mathrm{PMI} - \log k$. What does GloVe's fitted dot product $w_i^\top\tilde w_j$ approximate, and why do its biases matter for that comparison?

**Skim card: Sequence to Sequence Learning with Neural Networks (2014).** *What:* one deep LSTM reads the source sentence into a fixed vector and a second deep LSTM generates the translation from it. *Why:* it is the encoder-decoder template that attention (Week 7) was invented to fix, and it showed that plain LSTMs can do machine translation end to end. *Key result:* 34.8 BLEU on WMT'14 English→French with an ensemble of 5 deep LSTMs, against 33.3 for the phrase-based baseline, and 36.5 when rescoring the baseline's 1000-best lists. *Look at:* §3.3, where reversing the source sentence drops the test perplexity from 5.8 to 4.7 and raises BLEU from 25.9 to 30.6, and the model sizes in §3.4 (4 layers of 1,000 cells, 384M parameters). [arXiv:1409.3215](https://arxiv.org/abs/1409.3215)
- Q1: Why does reversing the source help? Use the "minimal time lag" argument and the BPTT bound from notes §6.1.
- Q2: What is the information bottleneck in this architecture, and how would you expect quality to change with sentence length?

## 🏢 Internal

MLU's current course catalog (opened 2026-12-08) has no NLP or word-embedding course: it lists Agentic AI, Generative AI, Responsible AI and Additional Resources. These Broadcast recordings were opened and checked on 2026-12-08. Broadcast showed no durations, so the times are estimated from the transcript lengths.

| Resource | What | Time |
|---|---|---|
| [Broadcast: *MLU NLP1 – Lecture 3*](https://broadcast.amazon.com/videos/609902) 🏢 | A recorded MLU NLP lecture on recurrent neural networks for text (it also covers sentence embeddings and points to the course's notebooks). About 1 h 55 min in all (estimated from its transcript); take the RNN part | 1.2 h time-box, as a swap for CS224n Lecture 5 in 📺 |
| [Broadcast: *Vizier Biweely Knowledge Sharing - Traditional NLP Embeddings CBOW/Word2Vec*](https://broadcast.amazon.com/videos/1715737) 🏢 | An internal team's walk-through from bag-of-words to CBOW and skip-gram, the softmax cost and negative sampling, with a discussion of using the vectors as model features. Pairs with the word2vec paper guide | 🔥 about 55 min, not counted |
| [Broadcast: *[Friday Learning] Embeddings and a quick tour from word2vec to Transformer and BERT*](https://broadcast.amazon.com/videos/745134) 🏢 | A knowledge-sharing talk from word2vec to contextual embeddings, with an example built on playlists | 🔥 about 1 h, not counted |

## 🔍 Code reading

**[tmikolov/word2vec/word2vec.c](https://github.com/tmikolov/word2vec/blob/20c129af10659f7c50e86e3be406df663beff438/word2vec.c)** (commit `20c129a`, the last commit, July 2017). The original C implementation, about 700 lines, that produced the paper's results. Read [`InitUnigramTable`](https://github.com/tmikolov/word2vec/blob/20c129af10659f7c50e86e3be406df663beff438/word2vec.c#L52-L68) (lines 52–68), the subsampling and learning-rate code in [`TrainModelThread`](https://github.com/tmikolov/word2vec/blob/20c129af10659f7c50e86e3be406df663beff438/word2vec.c#L395-L434) (lines 395–434) and the [skip-gram update](https://github.com/tmikolov/word2vec/blob/20c129af10659f7c50e86e3be406df663beff438/word2vec.c#L495-L543) (lines 495–543). Every one of your Exercises 2–4 and 6 has a counterpart here, written for speed. Answer before checking [notes.md](notes.md#code-reading-answers):
1. How does `InitUnigramTable` implement $U(w)^{3/4}/Z$, and what does drawing one negative sample cost?
2. Compare the subsampling formula on line 409 with eq. (5) of the paper. Which words does the code keep more often, and what is the default threshold `sample` (line 44)?
3. Lines 433–434 and 496 implement the dynamic window. What is the distribution of the radius, and how much weight does a context at distance $j$ get?
4. In the skip-gram branch (line 502 onward), which word's `syn0` row is the input and which word is the target? Why is that still skip-gram, and why is `neu1e` accumulated and applied only at line 542?
5. Derive `g = (label - sigmoid(f)) * alpha` (lines 535–537) from eq. (4). What happens when $|f| > 6$, and why does the hierarchical-softmax branch (lines 510–511) behave differently?

## 🧪 Exercises

Run: `pytest weeks/w06 -q` (tests) · `python check.py weeks/w06` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `sppmi` | `exercises.py` | Shifted positive PMI with context smoothing; checked against the SGNS optimum found by bisection (notes §3) |
| 2 | `word2vec_tables` | `exercises.py` | Subsampling keep-probabilities (eq. 5) and the unigram^(3/4) noise distribution, without warnings on zero counts |
| 3 | `skipgram_pairs` | `exercises.py` | (center, context) pairs with word2vec's dynamic window, no loop over positions (§2.1) |
| 4 | `sgns_loss` | `exercises.py` | The negative-sampling loss (eq. 4), stable at scores of ±200, gradient against the closed form (§2.2) |
| 5 | `analogy` | `exercises.py` | 3CosAdd and 3CosMul with the question words excluded, as (Q, V) matmuls (§4) |
| 6 | `huffman_codes`, `hs_log_probs` | `exercises.py` | A word2vec-style Huffman tree and the hierarchical softmax (eq. 3); probabilities sum to 1 (§2.4) |
| 7 | `NPLM` | `exercises.py` | Bengio et al. 2003, eq. (1), with the paper's parameter names and count |
| 8 | `tbptt_batches` | `exercises.py` | Contiguous rows for stateful truncated BPTT (§6.3) |
| 9 | `lstm_cell` | `exercises.py` | One LSTM step in PyTorch's (i, f, g, o) layout, matching `nn.LSTMCell` and its gradients (§6.2) |
| 10 | `rnn_bptt` | `exercises.py` | Hand-written BPTT for a tanh RNN against autograd, plus the vanishing and exploding bound (§6.1) |
| D1 | 🐛 The skip-gram loss falls to 0.0000 and every word ends up with cosine > 0.99 to every other word | `debug_sgns.py` | find and fix the silent bug |
| D2 | 🐛 A char-RNN's loss bounces between 4 and 28 (worse than uniform) while the logged gradient norm reads 0.0000 | `debug_charrnn.py` | find and fix the silent bug |

## 🛠 Build: word2vec on text8, and a character-level LSTM on Tiny Shakespeare

**Part A:** train skip-gram with negative sampling from scratch on text8 (the first $10^8$ bytes of a 2006 Wikipedia dump, 17M tokens), reusing your Exercises 2–4, and save the vectors. **Part B:** train a 2-layer character-level LSTM on Tiny Shakespeare with stateful truncated BPTT, gradient clipping and temperature sampling. **Targets:** Part A, analogy accuracy ≥ 0.33 (3CosAdd, the 30,000 most frequent words, compute-accuracy's protocol); Part B, validation loss ≤ 1.60 nats per character on the last 10% of the text (nanoGPT's split, which Week 7 also uses). Both are measured by `python weeks/w06/build/evaluate.py`, and both were calibrated by running the reference solution on the CPU of an M3 Pro with 2 threads (0.354 and 1.585; see the handout). **Compute:** CPU is enough, about 7 min for Part A and 8.5 min for Part B (a free Colab T4 or an Apple-silicon GPU is faster for Part B), $0. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (25 min):** skip-gram pairs and the SGNS loss. Delete your `skipgram_pairs` and `sgns_loss`, rewrite them from the blank functions, then run `pytest weeks/w06 -k "skipgram_pairs or sgns_loss"`. Then 10 more minutes for `lstm_cell` from memory: `pytest weeks/w06 -k lstm_cell`.
- **System design (45 min):** design next-word suggestions for a phone keyboard used by hundreds of millions of people, in many languages, where typed text must not leave the device. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline).
- **Review (40 min):** check yourself against the model answer, then explain out loud, with numbers from your build log, why an RNN's gradient vanishes and what clipping does and doesn't fix.

## 🆕 State of the art (December 2026)

- **Recurrent layers inside frontier LLMs**: Qwen4-35B-A3B, released on 3 December 2026, stacks three Gated DeltaNet layers (linear attention with a fixed-size recurrent state and a decay gate, the LSTM forget gate's descendant) for every sparse-attention layer, which is how it affords a native 1,048,576-token context. Your Part B state-carrying code is the mental model for its inference cache. Source: https://huggingface.co/Qwen/Qwen4-35B-A3B (verified 2026-12-08)
- **N-gram embedding tables as a second kind of sparsity**: DeepSeek's Engram (January 2026) adds learned, hashed n-gram lookup tables to an LLM next to mixture-of-experts. Qwen's Qwen3.8-Flash-Next (report, August 2026) keeps 51B parameters of n-gram tables in host memory and prefetches the rows it needs, and Qwen4-35B-A3B adds a 10M-entry bigram and trigram table at layer 2. It is Bengio's lookup table applied to the n-grams Bengio competed against, and it has word2vec's training problem: most rows are rare and see few updates. Source: https://arxiv.org/abs/2601.07372, https://arxiv.org/abs/2608.30320 and https://huggingface.co/Qwen/Qwen4-35B-A3B (verified 2026-12-08)
- **Negative sampling's descendant still ships in embedding models**: Google's EmbeddingGemma 2 (technical report, October 2026) maps text, images, audio and video into one 768-dimensional space, truncatable to 512, 256 or 128 dimensions (Matryoshka training), from a 271M-parameter text backbone plus vision and audio encoders. Its main loss (eq. 2) is a softmax of each true pair against in-batch, hard and same-tower negatives: Exercise 4's "real pair against noise" game with one softmax in place of $k$ sigmoids, scored by the cosine similarity of Exercise 5. Source: https://arxiv.org/abs/2610.37364 (verified 2026-12-08)
- **Rare embedding rows can silently stall training**: Liu et al. (November 2026) find near-zero input-embedding rows (norm below $10^{-6}$) in 20 of 38 untied gated and hybrid checkpoints, caused by tokens that get no gradient while AdamW decay shrinks them. In Mamba, Gated DeltaNet and xLSTM layers such a row can blow up gradients until FP32 global-norm clipping overflows and zeroes whole batches. It joins this week's two lessons: embedding rows only learn when their word appears, and clipping is only as good as the norm it computes (debug drill D2). Source: https://arxiv.org/abs/2611.04449 (verified 2026-12-08)
- **What a finite recurrent state remembers**: Park and Yang (November 2026) show that language-trained recurrent models such as RWKV-7 recall mostly by exact token matching rather than by deciding what to store, and that the pressure of a finite state can still push a model to learn better features than a Transformer trained on the same task. Source: https://arxiv.org/abs/2611.40596 (verified 2026-12-08)

## 🔥 Stretch

- **Hierarchical softmax in the build.** Replace negative sampling with your Exercise 6 and compare accuracy and time, as in the paper's Table 1.
- **Count against predict.** Build the text8 co-occurrence matrix (window 5, top 30k words), apply your `sppmi` with $k = 5$ and $\alpha = 0.75$, take a rank-100 truncated SVD (`scipy.sparse.linalg.svds`) and score it with `evaluate.py`. Levy, Goldberg and Dagan, [*Improving Distributional Similarity with Lessons Learned from Word Embeddings*](https://aclanthology.org/Q15-1016/) (2015), say it should be competitive.
- **Subword vectors.** Add character n-gram vectors in the style of fastText, [*Enriching Word Vectors with Subword Information*](https://arxiv.org/abs/1607.04606), and look at the nearest neighbours of words that are not in the vocabulary.
- **GRU against LSTM, and weight tying** in Part B, with the same parameter budget (Press and Wolf, [*Using the Output Embedding to Improve Language Models*](https://arxiv.org/abs/1608.05859)).
- **A bigger LSTM on a GPU** (2 × 512 units, 15–20 epochs on a free Colab T4 or an Apple-silicon GPU): how close to 1.50 nats per character do you get before it overfits? See the handout's 🔥 list.
- Karpathy, [*The Unreasonable Effectiveness of Recurrent Neural Networks*](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) (2015): the blog post behind char-rnn, with visualizations of individual LSTM cells that track quotes and line length. Try to find such a cell in your Part B model.

## 🗓 Day by day

- **Mon (4.5 h):** CS224n Lecture 1 (1.3) · notes §0–2 (0.7) · A1 Part 1, Q1.1–1.5 (1.75) · Exercises 2 and 3 (0.75)
- **Tue (4.5 h):** CS224n Lecture 2, first 60 min (1) · word2vec paper with its guide (1) · notes §3–4 (0.25) · GloVe skim card (0.25) · A1 Part 2, Q2.1–2.9 (1.25) · Exercises 1 and 4 (0.75)
- **Wed (4.5 h):** makemore Part 2 (1.2) · Bengio 2003 with its guide (1) · notes §5 (0.25) · A2 Part 1, written (1.3) · Exercises 5 and 6 (0.75)
- **Thu (4.5 h):** CS224n Lecture 5, or the 🏢 MLU swap (1.2) · notes §6 (0.3) · A2 Part 1 finish and Part 2 (1.5) · Exercises 7 and 8 (0.5) · Build Part A setup: data, vocabulary, `subsample`, `NoiseSampler` (1)
- **Fri (4.5 h):** CS224n Lecture 6 (1.3) · seq2seq skim card (0.25) · CS224n Lecture 4, Dependency Parsing, as A2 time (1.3) · A2 Part 3 (a)–(c) (0.9) · Exercises 9 and 10 (0.75)
- **Sat (9 h):** A2 Part 3 (d)–(e): minibatch parsing, parser model, training loop, full run, UAS (4) · Build Part A: `SkipGram`, the training loop, a full run and `evaluate.py` (4.5) · debug drills D1 and D2 (0.5)
- **Sun (8.5 h):** Build Part B: `CharLSTM`, stateful TBPTT, a full run, samples, write-up (4.5) · code reading (2) · interview drills (2)

Total: 40 h.

## ✅ Gate (all required before Week 7)

- [ ] `python check.py weeks/w06` shows ✅
- [ ] CS224n A1's sanity checks pass; A2's `parser_transitions.py part_c` and `part_d` and `parser_model.py -e -f` pass, and `run.py` reaches dev UAS > 87 (A2's own target)
- [ ] `python weeks/w06/build/evaluate.py` prints `build target: PASS` for both parts, and your experiment log and write-up are in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Derive the gradients of the SGNS loss for one pair with respect to $v_c$, $u_o$ and each negative $u_k$.
  2. Show that the optimum of SGNS for a word-context pair is $\mathrm{PMI}(w, c) - \log k$.
  3. Why do RNN gradients vanish or explode? Derive the bound, and say what gradient clipping and the LSTM each fix.
  4. Write the LSTM update. Why does a forget gate near 1 preserve the gradient, and in what order does PyTorch store the gates?
  5. A model reaches 1.48 nats per character. What is that in bits per character and in perplexity, and what is the uniform baseline for 65 characters?
  6. How do you batch one long stream for stateful truncated BPTT, and what goes wrong if you don't detach the state, or if the rows are not contiguous?

## 🆘 Stuck?

- **A2 `run.py` is slow or UAS is stuck near 70:** check that `embedding_lookup` is one indexing operation (no loops), that you call `model.train()` and `model.eval()` in the right places, and that you zero the gradients every step.
- **Part A accuracy is near 0:** look at the nearest neighbours of "france" and "three" with your Exercise 5 first. If every word is close to every other word, you have reproduced debug drill D1's symptom: check the sign of every term of your loss against eq. (4). If the vectors have barely moved from their initial values, you set both tables to zero (then every gradient is zero; only `out` starts at zero) or the learning rate decays to nothing early (`progress["total"]` counts pairs, not tokens).
- **Part A loss is NaN:** the learning rate is too high for summed per-pair SGD. In one batch a frequent word's row receives the sum of dozens of pair gradients, so go back to the default 0.05 or shrink `--batch`. Also check that you multiply the batch-mean loss by the batch size exactly once before `backward()`.
- **Part B: "Trying to backward through the graph a second time":** you carried the LSTM state without `.detach()`.
- **Part B loss is stuck near 3.3:** the model is predicting character frequencies only (a unigram model gets 3.35 on the validation split). Check that `y` is `x` shifted by one, and that the rows of a batch are contiguous text (decode one row back to characters and read it).
- **Part B loss bounces or explodes:** clip after `backward()`, not before (debug drill D2), and lower the peak learning rate.
- **`evaluate.py` can't import your model:** it builds `CharLSTM(**checkpoint["config"])` from your `starter.py`. Keep the class name, the constructor arguments and the `forward(x, state=None) -> (logits, state)` signature.
- **`check.py` is below 100%:** run `pytest weeks/w06 -k <name> -q`. Each assertion message names the likely mistake.
