# Week 20 · Prompting, embeddings, RAG

> **Phase 6: Applied and production** · ~40 h · [← Week 19](../w19/README.md) · [Week 21 →](../w21/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w20`

> 💡 **Big idea:** A language model can only use what is in its weights or in its prompt. Retrieval-augmented generation (RAG) fills the prompt with evidence, so the answer is only as good as the search that found it. This week you learn to build that search the way production systems do (a word-matching retriever, a meaning-matching retriever, a fusion of the two and a reranker) and to measure it honestly. Think of an open-book exam: the book is useless if you cannot find the right page in time.

🎯 **By Sunday you can:**
1. Implement BM25 as one sparse matrix product, chunked dense retrieval, reciprocal rank fusion, the InfoNCE loss, ColBERT's MaxSim, binary search with rescoring and both RAG likelihoods, passing all 56 tests (`python check.py weeks/w20`).
2. Build a SciFact retrieval pipeline that reaches recall@5 ≥ 0.795 and nDCG@10 ≥ 0.740 on the 300 test claims, with every weight tuned on the 809 training claims.
3. Derive on a blank page BM25's saturation and length terms, the InfoNCE gradient, and the RAG retriever's gradient (prior minus posterior).
4. Report a paired bootstrap interval for each pipeline stage's gain, and say which gains you would defend.
5. Pass the deterministic tests of CS329Z Assignment 1, Part 1, including its inverted-index BM25.
6. Find two silent retrieval bugs from their symptoms alone: padding in mean pooling, and fusion normalized over the wrong axis.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 time-box or its free alternative, 2 h) | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build (CS329Z A1 Part 1 4 h, build 11 h) | 15 |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [Stanford CS329Z *Engineering AI Agents* (Fall 2026)](https://cs329z.stanford.edu/), [Lecture 3: *RAG Explained: From BM25 to Agentic RAG*](https://www.youtube.com/watch?v=psLc-46GqY0) (Diyi Yang) 🆓 | The whole lecture (1:16:31): indexing (chunking, contextual retrieval, HNSW), BM25 and DPR, hybrid search, reranking and ColBERT, agentic RAG and common failure modes. Its readings are this week's three papers. [Slides](https://web.stanford.edu/class/cs329z/slides/lecture03.pdf) | 1.5 h |
| ⭐ | CS329Z [Lecture 2: *LLMs for Agent Builders: Context Engineering*](https://www.youtube.com/watch?v=Vr1NzH8bT44) (Michael Ryan) 🆓 | The whole lecture (1:17:53): decoding, attention and context length, the pretraining-to-post-training pipeline, structured output and constrained decoding, and context engineering. [Slides](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf) | 1.5 h |
| | [Stanford CS224N (2023), Lecture 10: *Prompting, Reinforcement Learning from Human Feedback*](https://www.youtube.com/watch?v=SXpJ9EmG3s4) 🆓 | The prompting part only (of 1:16:15): zero- and few-shot in-context learning and chain-of-thought prompting; stop when it moves on to finetuning | 0.75 h |
| ⭐ | Stanford XCS224U (Spring 2023), *Information Retrieval* 🆓: [Part 1: Guiding Ideas](https://www.youtube.com/watch?v=enRb6fp5_hw) (17:48), [Part 2: Classical IR](https://www.youtube.com/watch?v=D3yL63aYNMQ) (14:46), [Part 3: IR metrics](https://www.youtube.com/watch?v=9YCb-IxtbFQ) (19:23), [Part 4: Neural IR](https://www.youtube.com/watch?v=EDVqG86AT0Q) (22:55), [Part 5: Datasets and Conclusion](https://www.youtube.com/watch?v=Bqps-t-U9jw) (5:12) | All five (80 min): classical IR, the metrics of notes §6, and neural IR | 1.5 h |
| | Hamel Husain's channel 🆓: [*Back to Basics for RAG* w/ Jo Bergum](https://www.youtube.com/watch?v=nc0BupOkrhI) (44:47) and [*Beyond the Basics of Retrieval for Augmenting Generation* (w/ Ben Clavié)](https://www.youtube.com/watch?v=0nA5QG3087g) (48:46) | Both, by retrieval practitioners (Bergum works on the Vespa search engine; Clavié maintains RAGatouille, a ColBERT library) | 1.75 h |
| | 🏢 Time-box (see [🏢 Internal](#-internal)): the PoA RAG talk, then the RAG session or MLU AGRAG. **Free alternative:** [Stanford CS230 (Autumn 2025), Lecture 8: *Agents, Prompts, and RAG*](https://www.youtube.com/watch?v=k1njvbBmfsw) (1:49:54) | one or the other | 2 h |

## 🎓 University assignment

**Stanford CS329Z Assignment 1, *Building an Agent Harness* (Fall 2026), Part 1 (Problems 1–4) this week.** [Handout (PDF)](https://github.com/cs329z/assignment1-harness/blob/95f4cb7bfe28a27a7cf5bcb1eccb1aaaf1385eb3/cs329z_assignment1_harness.pdf) · [Repo](https://github.com/cs329z/assignment1-harness/tree/95f4cb7bfe28a27a7cf5bcb1eccb1aaaf1385eb3)

```bash
git clone https://github.com/cs329z/assignment1-harness ~/ml-assignments/cs329z-a1
cd ~/ml-assignments/cs329z-a1 && git checkout 95f4cb7bfe28a27a7cf5bcb1eccb1aaaf1385eb3
cp .env.example .env               # put your own OPENROUTER_API_KEY here (live tests only)
uv run python data/download.py     # verifies and unpacks the 26,278-email archive (58 MB)
uv run pytest tests/test_priority.py tests/test_daily_digest.py tests/test_bm25.py tests/test_email_qa.py   # gate: free, no model calls
CS329Z_EVAL_SLICE=5 uv run pytest tests/test_email_qa.py -m live -s   # live tests: cost money, see below
```

The assignment runs a set of LLM pipelines, and later an agent, over a corporate email archive (handout §4). Part 1 is this week:
- **Problem 1, `priority` (3 points, 0.75 h with setup):** one LLM call that labels an email's priority.
- **Problem 2, `daily_digest` (4 points, 1 h):** a multi-call pipeline on top of Problem 1.
- **Problem 3, `bm25` (8 points, 1 h):** BM25 on an inverted index with no search libraries. Its tests are deterministic: hand-computed scores on five documents, recall@10 ≥ 0.90 over 17 queries, a 15 s index build and 20 ms per query. This is the inverted-index twin of your Exercise 4; notes §3.2 points out the one convention that differs (repeated query terms).
- **Problem 4, `email_qa` (8 points, 1.25 h):** multi-hop RAG with a hop budget of 3 searches per question. The live test needs ≥ 70% accuracy on 25 questions, with supporting email ids.

Parts 2 and later build the agent loop and its tools; leave them for later. **Cost and access:** the deterministic tests are free and run with no key. The live tests call the course's grading model through OpenRouter, so you need your own OpenRouter account and key; the handout says one full run of the three Part 1 live tests costs about $0.03 with the reference solution. Develop with `CS329Z_EVAL_SLICE=5`. The starter is MIT-licensed and the handout sets no publication rule, but if you are enrolled at Stanford the Honor Code applies: never publish your solutions, and keep yours private either way so the assignment stays useful.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 1.75 h |
| ⭐ | Lewis et al. 2020, *RAG*, with the [paper guide](../../papers/rag.md) | see 📄 | 1.25 h |
| ⭐ | Khattab and Zaharia 2020, *ColBERT*, with the [paper guide](../../papers/colbert.md) | see 📄 | 1.25 h |
| | DPR skim card (below) | §3, Tables 2–3 | 0.25 h |
| | 💲 Chip Huyen, [*AI Engineering*](https://github.com/chiphuyen/aie-book) (O'Reilly, 2025) | Ch. 5 *Prompt Engineering* (pp. 211–251, read "Defensive Prompt Engineering" closely) and the RAG half of ch. 6 *RAG and Agents* (pp. 253–275); leave the agents half for Week 21. **Free alternative, same time:** Jurafsky and Martin, [*Speech and Language Processing* (3rd ed. draft, August 2026), ch. 11 *Information Retrieval and Retrieval-Augmented Generation*](https://web.stanford.edu/~jurafsky/slp3/11.pdf), §11.1–11.4, plus Lilian Weng, [*Prompt Engineering*](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/) (2023) | 1.5 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020) | deep | [papers/rag.md](../../papers/rag.md) | `exercises.py` #10 |
| Khattab and Zaharia, *ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT* (2020) | deep | [papers/colbert.md](../../papers/colbert.md) | `exercises.py` #9 |

**Skim card: Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering* (EMNLP 2020).** Two BERT encoders, a dot product, and a contrastive loss with in-batch negatives (eq. 2, §3.2). Why: it showed that a learned dense retriever trained on question–passage pairs beats a strong BM25, and it is the retriever inside RAG. Key result: 9–19 points better top-20 passage retrieval accuracy than BM25 across open-domain QA datasets; on Natural Questions test, 78.4 against 59.1 (Table 2). Look at Table 3: the best training uses gold passages plus one BM25 hard negative, with in-batch negatives. [arXiv:2004.04906](https://arxiv.org/abs/2004.04906)
- Q1: Why are in-batch negatives almost free to compute, and what does a batch of $B$ give each question?
- Q2: Why does one BM25 hard negative help more than many random negatives? Answer with the gradient in notes §4.2.

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [Broadcast: *PoA Talk: From RAGs to Riches: Retrieval Augmented Generation for Everyone*](https://broadcast.amazon.com/videos/1042782) 🏢 | An engineering lead on Bedrock Knowledge Bases walks from naive RAG to the techniques this week measures: hybrid search, reranking and query decomposition. About 50–65 min (estimated from its 9,400-word transcript; the page lists no duration) | the first part of the 2 h time-box, counted in 📺 |
| [Broadcast: *Week 4 - Retrieval-Augmented Generation*](https://broadcast.amazon.com/videos/1968275) 🏢 | A course session (lecture plus two lab notebooks): hybrid search, rerankers, agentic RAG and multimodal embeddings with Nova. About 100–120 min (estimated from its 17,600-word transcript; the page lists no duration) | the rest of the time-box (about 1 h: stop when the 2 h are up), or swap in AGRAG |
| [MLU: *Agentic AI: Retrieval-Augmented Generation* (AGRAG)](https://portal.mlu.aws.dev/courses/agrag/) 🏢 | Self-paced, about 5 h in total, built on the Strands agents SDK; the portal gives no per-module times. Use it instead of the Week 4 session if you prefer labs; its agentic half suits the next week | inside the time-box |
| [MLU: *Building Generative AI Applications on Amazon Bedrock* (BUILD)](https://portal.mlu.aws.dev/courses/build/) 🏢 | About 4 h: the Converse API, zero- and few-shot prompting, chain of thought, self-consistency, tree of thoughts, prompt flows. Useful if you will run Part E of the build on Bedrock | 🔥 optional |

## 🔍 Code reading

**[stanford-futuredata/ColBERT `colbert/modeling/colbert.py`](https://github.com/stanford-futuredata/ColBERT/blob/cc4f3dc91c0b45d2d08c251d9d95178285c65f1c/colbert/modeling/colbert.py)** (commit `cc4f3dc`, October 2025): the reference implementation's encoders, scoring and in-batch loss, about 200 lines. Compare it line by line with your Exercise 9. Answer before checking [notes.md](notes.md#code-reading-answers):
1. In `colbert_score` and `colbert_score_reduce` (lines 132–177), which axis does `.max(1)` reduce and which does `.sum(-1)` reduce? Map each to eq. 3. What model would you get if you swapped them?
2. Line 134 fills padded document positions with −9999, and the docstring at line 164 says "EVENTUALLY: Consider masking with -inf". Why −9999 rather than −inf, given line 106?
3. `query` (lines 85–93) zeroes padded positions and then normalizes. What do those positions add to the score? Why are the [MASK] augmentation tokens not zeroed?
4. `doc` (lines 95–115) already zeroes punctuation and padding vectors. Why does `forward` (line 55) still ask for `keep_dims='return_mask'` and pass the mask to the reduction?
5. In `compute_ib_loss` (lines 67–83), which scores are dropped by `all_except_self_negatives`, and why is the label `arange(B) * nway`?

## 🧪 Exercises

Run: `pytest weeks/w20 -q` (tests) · `python check.py weeks/w20` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `chunk_spans` | `exercises.py` | Fixed windows with overlap, last window shifted to the end (notes §2) |
| 2 | `recall_at_k`, `mrr_at_k`, `ndcg_at_k` | `exercises.py` | BEIR / `trec_eval` conventions: recall over all relevant, IDCG from all judged documents (§6) |
| 3 | `rrf_fuse` | `exercises.py` | Reciprocal rank fusion with weights, depth and deterministic ties (§5) |
| 4 | `bm25_weights` | `exercises.py` | Lucene BM25 as a sparse weight matrix; scoring is one matmul (§3) |
| 5 | `dense_retrieve_maxp` | `exercises.py` | Cosine retrieval over chunks, a document scored by its best chunk, no loops (§2, §4.1) |
| 6 | `info_nce_loss` | `exercises.py` | InfoNCE with in-batch and shared hard negatives, stable at τ = 0.05 (§4.2, DPR eq. 2) |
| 7 | `contextual_calibration` | `exercises.py` | Calibrate Before Use: divide by the content-free prior (§1.2) |
| 8 | `sign_bits`, `hamming_distances`, `binary_search_rescore` | `exercises.py` | Binary codes, popcount Hamming search, float rescoring; P[bit differs] = θ/π (§4.4) |
| 9 | `colbert_maxsim` | `exercises.py` | ColBERT eq. 3 with padding masks and gradients ([guide](../../papers/colbert.md)) |
| 10 | `rag_nll` | `exercises.py` | RAG-Sequence and RAG-Token in log space; the retriever gradient is prior − posterior (§7, [guide](../../papers/rag.md)) |
| D1 | 🐛 Sentence embeddings change with the batch; batched recall@1 drops from 0.97 to 0.48 | `debug_mean_pool.py` | find and fix the silent bug |
| D2 | 🐛 Hybrid search scores below both retrievers at every α, even α = 1 | `debug_hybrid_fusion.py` | find and fix the silent bug |

## 🛠 Build: hybrid retrieval and a late-interaction reranker on SciFact

Retrieve evidence for 300 scientific claims from 5,183 abstracts. You score every abstract with your own BM25 and with bge-small embeddings, fuse the two with z-scored scores and a weight tuned on training claims, rerank the top 30 with a small ColBERT model through your Exercise 9, and write the four runs for grading. Then you send 20 claims with their evidence to an LLM and grade the answers by hand. **Target:** final recall@5 ≥ 0.795 and nDCG@10 ≥ 0.740, plus a hybrid recall@5 ≥ 0.775 that beats both single retrievers, measured by `python weeks/w20/build/evaluate.py`. The reference solution reaches 0.804 and 0.754. **Compute:** laptop CPU, about 15 min for the first run, $0 (Part E costs a few cents on a paid API). Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (30 min):** BM25 and RRF from scratch. Delete your `bm25_weights` and `rrf_fuse`, rewrite them from the blank functions, then run `pytest weeks/w20 -k "bm25 or rrf"`.
- **System design (45 min):** design a RAG assistant that answers employees' questions over 2 million internal documents (wiki pages, design docs, tickets), with citations, per-document access permissions, edits searchable within minutes, and p95 latency under 3 s at 50,000 questions a day. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline).
- **Whiteboard (30 min, out loud, no notes):** derive the RAG-Sequence retriever gradient (notes §7.3) and explain what retrieval collapse looks like in it. Then spend 15 min comparing your system design with the model answer.

## 🆕 State of the art (December 2026)

- **sentence-transformers v6 `MultiVectorEncoder`**: ColBERT-style late-interaction models load and score with the same API as single-vector embedders (`encode_query`, `encode_document`, MaxSim `similarity`), including the small ColBERT your build uses; v6 requires transformers v5, and the current release is v6.3.0 (2026-11-11). Source: <https://huggingface.co/blog/multi-vector-encoder> and <https://github.com/huggingface/sentence-transformers/releases/tag/v6.3.0> (verified 2026-12-08)
- **Nemotron 3.5 Embed and Rerank (NVIDIA, 2026-12-01)**: open 1B and 8B embedding and reranking models for multilingual text and page images; state of the art on RTEB and on ViDoRe v3 among single-vector models, and adding the reranker improves retrieval while cutting an agent's inference tokens. Source: <https://arxiv.org/abs/2612.02850> (verified 2026-12-08)
- **Cheaper late interaction: pplx-embed-v2-late and FLINT (October 2026)**: Perplexity distills 0.6B and 9B late-interaction models from an 18B teacher into one shared space (index with the large model, query with the small one); FLINT (Handa, Arabzadeh and Zaharia) pools both queries and documents to a fixed number of vectors, attacking ColBERT's index size. Sources: <https://arxiv.org/abs/2610.29523>, <https://arxiv.org/abs/2610.27273> (verified 2026-12-08)
- **Context that travels with the chunk (October–November 2026)**: pplx-embed-v2-context trains contextual chunk embeddings without gold-chunk labels and adds benchmarks where the evidence spans several chunks; ConTra trains a 2B model with RL to write one prefix per chunk, beating a prompted 9B baseline that uses Anthropic's contextual-retrieval method on ConTEB while indexing faster. Sources: <https://arxiv.org/abs/2610.38854>, <https://arxiv.org/abs/2611.34366> (verified 2026-12-08)
- **Rerankers are now a poisoning target (2026-11-30)**: Yang et al. find that an in-domain reranker filters most poisoned passages from earlier attacks, then show character-level perturbations of about 1% that get poisoned text ranked again, even with a single poisoned document. Source: <https://arxiv.org/abs/2611.41116> (verified 2026-12-08)

## 🔥 Stretch

- The build's stretch goals: chunking for ColBERT's 300-token limit, contextual retrieval, fine-tuning bge-small with your InfoNCE, a binary index, end-to-end ColBERT ([build/BUILD.md](build/BUILD.md#-stretch-goals)).
- Santhanam et al., [*ColBERTv2*](https://arxiv.org/abs/2112.01488) (2021) §3: residual compression. Compute what it would save on your SciFact index.
- Asai et al., [*Self-RAG*](https://arxiv.org/abs/2310.11511) (2023): when to retrieve, and how the model critiques its own evidence.
- Faysse et al., [*ColPali*](https://arxiv.org/abs/2407.01449) (2024): late interaction over page images, no OCR.
- 🏢 MLU BUILD's prompting modules (about 4 h), if you will build on Bedrock.

## 🗓 Day by day

- **Mon (4.5 h):** CS329Z Lecture 3 (1.5) · notes §1–3 (0.75) · Exercises 1–4 (1.5) · A1 setup and Problem 1 (0.75)
- **Tue (4.5 h):** XCS224U IR Parts 1–5 (1.5) · notes §4–9 (1) · A1 Problem 3, BM25 (1) · debug drills D1 and D2 (1)
- **Wed (4.5 h):** ColBERT paper with the guide (1.25) · Exercises 9 and 10 (1.25) · CS224N Lecture 10, first part (0.75) · Build: install, TODOs 1–3, first BM25 and dense runs (1.25)
- **Thu (4.5 h):** RAG paper with the guide (1.25) · Exercises 5 and 6 (1.25) · CS329Z Lecture 2 (1.5) · Build: TODO 4 and the α grid (0.5)
- **Fri (4.5 h):** Exercises 7 and 8 (1) · A1 Problem 2 (1) · A1 Problem 4 (1.25) · code reading, questions 1–3 (1) · DPR skim card (0.25)
- **Sat (9 h):** Build: TODOs 5–6, the ColBERT runs, `evaluate.py`, experiments 1–4 (5.25) · 🏢 time-box or CS230 Lecture 8 (2) · the two Hamel Husain talks (1.75)
- **Sun (8.5 h):** Build: experiments 5–6, Part E, write-up (4) · *AI Engineering* ch. 5–6 or the free SLP3 + Weng pair (1.5) · code reading, questions 4–5 (1) · 🎤 interview block (2)

**Total: 40 h.**

## ✅ Gate (all required before Week 21)

- [ ] `python check.py weeks/w20` shows ✅
- [ ] CS329Z A1 Part 1 deterministic tests pass: `uv run pytest tests/test_priority.py tests/test_daily_digest.py tests/test_bm25.py tests/test_email_qa.py`
- [ ] Build target met (`evaluate.py` prints `build target: PASS`) and logged in your journal, with the bootstrap intervals
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Derive what BM25's term weight does as $f \to \infty$, at $|d| = \text{avgdl}$, and at $b = 0$, $b = 1$ and $k_1 = 0$.
  2. Why do you z-score each query's scores before mixing BM25 and dense scores, and what breaks if you normalize per document instead?
  3. Write InfoNCE with in-batch and hard negatives, its gradient with respect to the logits, and what the temperature does.
  4. Write RAG-Sequence and RAG-Token, and the gradient of the RAG-Sequence loss with respect to a retrieval logit. Interpret it.
  5. Estimate the size of ColBERT's index on SciFact against bge-small's, and with sign bits.
  6. Your reranker adds 0.02 recall@5 on 300 test claims. Is that real? How do you check?

## 🆘 Stuck?

- **`ImportError: cannot import name 'MultiVectorEncoder'`:** your sentence-transformers is older than v6. Run `python -c "import sentence_transformers as s; print(s.__version__)"`, then reinstall the pinned version from BUILD.md (it pulls transformers 5.x).
- **The first build run is slow:** most of it is encoding the corpus twice. The embeddings are cached in `out/cache/` after the first run; pass `device="mps"` to both model constructors on a Mac to go faster.
- **Hybrid recall@5 is below dense:** check that `zscore` normalizes rows (per query), not columns (that is debug drill D2), and that α comes from the train grid.
- **ColBERT scores look wrong or NaN:** every document needs at least one real token in `d_mask`; padded positions must be −inf before the max, never 0 (paper guide question 5).
- **`evaluate.py` says ids are not in the corpus:** SciFact ids are strings such as `"4983"`. Don't convert them to integers.
- **CS329Z live tests cost money:** develop on `CS329Z_EVAL_SLICE=5`, and run the full live set once at the end. The deterministic tests are the gate and are free.
- **`np.bitwise_count` is missing:** it needs NumPy 2.0 or newer (the course pins 2.5.5); a 256-entry lookup table works too.
