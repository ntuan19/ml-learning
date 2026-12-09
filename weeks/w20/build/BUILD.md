# Week 20 build: hybrid retrieval and a late-interaction reranker on SciFact

**Time:** 11 h (Wed 1.25 h, Thu 0.5 h, Sat 5.25 h, Sun 4 h) · **Compute:** laptop CPU (MPS optional). The first full run is about 15 minutes on 2 CPU threads, most of it spent encoding the corpus twice; the caches make reruns take about a minute · **Cost:** $0 for retrieval; Part E sends 40 short prompts to any LLM you can use (a few cents on a paid API, $0 locally)

## Goal and why it matters

Every RAG system is only as good as its retriever: if the right passage is not in the top 5, the generator cannot use it, and it will answer anyway. This build is the retrieval half of a production RAG stack, measured honestly. You build the three stages that 2026 systems still use: a sparse retriever (BM25), a dense retriever (a small embedding model), a fusion of the two, and a reranker on the fused top-k. Then you feed the result to an LLM and see what retrieval buys the answer.

The data is **SciFact** in its [BEIR](https://github.com/beir-cellar/beir) packaging: 5,183 scientific abstracts and expert-written claims such as "1 in 5 million in UK have abnormal PrP positivity". For each claim, you retrieve the abstracts that support or contradict it. There are 809 training claims with labels (you tune on these) and 300 test claims (`evaluate.py` scores these). 277 of the 300 test claims have exactly one relevant abstract, so recall@5 is close to "did the evidence make the top 5".

Two ideas from this week meet here:
- **Fusion needs comparable scores.** BM25 scores are unbounded counts-and-logs; cosine similarities live in $[-1, 1]$. You z-score each query's scores over the corpus and mix them with a weight tuned on training claims (notes §5).
- **Reranking is a cost trade.** A cross-encoder reads query and document together and is slow. ColBERT (your Exercise 9) precomputes one vector per document token and scores with MaxSim, so reranking 30 documents costs a few matrix products (paper guide: [papers/colbert.md](../../../papers/colbert.md)).

## Setup

```bash
cd ~/ml-learning
uv pip install --python ~/ml-env/bin/python "sentence-transformers==6.3.0"   # pulls transformers 5.x and huggingface-hub 1.x
python weeks/w20/build/starter.py           # writes weeks/w20/build/out/ (gitignored)
python weeks/w20/build/evaluate.py          # PASS/FAIL against the target
```

`starter.py` downloads SciFact (a 2.8 MB zip) into `weeks/w20/build/out/data/`, loads it, pins both models to exact Hugging Face revisions, caches the corpus embeddings in `out/cache/`, and writes every output file. It imports your `weeks/w20/exercises.py`, so finish Exercises 2, 4 and 9 first. Fill in the six functions that raise `NotImplementedError`. The models are small: [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) (33M parameters, 384-dimensional vectors, about 130 MB) and [`answerdotai/answerai-colbert-small-v1`](https://huggingface.co/answerdotai/answerai-colbert-small-v1) (33M parameters, 96-dimensional token vectors, about 130 MB). sentence-transformers v6 loads ColBERT checkpoints with its `MultiVectorEncoder` class ([release blog](https://huggingface.co/blog/multi-vector-encoder)).

## Deliverables

1. `starter.py` with every TODO done:
   - **TODO 1** `bm25_scores`: scikit-learn's `CountVectorizer` with English stop words, then your `bm25_weights` (Exercise 4), then one sparse matmul per query list.
   - **TODO 2** `dense_scores`: bge-small embeddings, normalized, dot products. The query instruction is a flag (`--instruction`).
   - **TODO 3** `zscore`: per query, over the corpus. Debug drill D2 is this exact bug.
   - **TODO 4** `tune`: pick a weight on the training claims by recall@5.
   - **TODO 5** `colbert_scores`: pad each query's candidate token matrices and call your `colbert_maxsim` (Exercise 9).
   - **TODO 6** `fuse_rerank`: rerank the hybrid's top-k by a mix of z-scored ColBERT and hybrid scores, with the mixing weight β tuned on training claims.
2. The outputs in `weeks/w20/build/out/`: `bm25.json`, `dense.json`, `hybrid.json`, `final.json` (each maps the 300 test claim ids to 100 ranked abstract ids), `log.json` (the tuned α and β, both grids, timings, embedding shapes) and `rag_prompts.jsonl` for Part E.
3. A write-up in your journal, about two pages: the results table from `evaluate.py`, the experiment table, the Part E grading table and your answers to the questions below.

## Target and how it is measured

`python weeks/w20/build/evaluate.py` checks that every run file covers all 300 test claims with 100 distinct, valid abstract ids, computes the metrics with its own code (BEIR conventions: recall@k divides by the number of relevant abstracts, nDCG uses linear gains), and checks:

| Check | Target |
|---|---|
| **`final` recall@5 (the target)** | **≥ 0.795** |
| `final` nDCG@10 | ≥ 0.740 |
| `hybrid` recall@5 | ≥ 0.775, and above both `bm25` and `dense` |
| `bm25` recall@5, `dense` recall@5 (sanity floors) | ≥ 0.70, ≥ 0.74 |

It prints the metrics table, one PASS/FAIL line per check, then `build target: PASS` or `FAIL`, and exits with 0 or 1. Use `--out DIR` if you wrote your outputs elsewhere.

**How the target was set.** I calibrated it by running the reference solution on CPU (2 threads). sentence-transformers was not installed on the calibration machine, so the reference used a short pure-PyTorch BERT that loads the same checkpoints and tokenizer files. Its numbers match the published ones: bge-small with the query instruction gives recall@5 0.7590, recall@10 0.8362 and nDCG@10 0.7127 on SciFact test, against 0.75983, 0.83622 and 0.71275 on the [model card](https://huggingface.co/BAAI/bge-small-en-v1.5)'s MTEB results. ColBERT-small scored over the whole corpus gives nDCG@10 0.7446, against 0.7477 on [its card](https://huggingface.co/answerdotai/answerai-colbert-small-v1). BM25 gives nDCG@10 0.6626, against 0.665 in the [BEIR paper](https://arxiv.org/abs/2104.08663). The measured test values:

| Run (α and β tuned on the train claims) | recall@5 | recall@10 | recall@100 | nDCG@10 | MRR@10 |
|---|---|---|---|---|---|
| BM25, k1 = 0.9, b = 0.4, English stop words | 0.7236 | 0.7793 | 0.8792 | 0.6626 | 0.6300 |
| bge-small, no instruction | 0.7653 | 0.8452 | 0.9533 | 0.7200 | 0.6845 |
| Hybrid, α = 0.9 (train recall@5 0.8335) | 0.7832 | 0.8552 | 0.9817 | 0.7391 | 0.7071 |
| **Final: ColBERT fused into the hybrid's top 30, β = 0.5 (train 0.8374)** | **0.8043** | 0.8692 | 0.9817 | **0.7539** | 0.7218 |

So the targets leave about 0.009 of margin on recall@5 and 0.014 on nDCG@10 for the prescribed recipe. Variants that are reasonable but weaker, as measured:

| Variant | hybrid or final recall@5 | nDCG@10 | evaluate.py |
|---|---|---|---|
| Hybrid by RRF with k = 60, untuned | 0.7624 | 0.7041 | FAIL (hybrid below dense) |
| Hybrid with α = 0.5, untuned | 0.7633 | 0.7063 | FAIL |
| Final = the hybrid, no reranker | 0.7832 | 0.7391 | FAIL |
| Final = MS MARCO cross-encoder (`ms-marco-MiniLM-L6-v2`) reranking the RRF top 30 | 0.7416 | 0.6929 | FAIL: a reranker trained on web search hurts here |
| Final = ColBERT plain rerank (β = 1) of the top 10 | 0.7869 | 0.7428 | FAIL |
| Final = ColBERT plain rerank of the top 30 | 0.7994 | 0.7506 | PASS, barely |
| Final = ColBERT alone over the whole corpus | 0.8028 | 0.7446 | PASS |
| Final = 3-way z-score mix of BM25, dense and ColBERT, weights (0.1, 0.6, 0.3) tuned on train | 0.8126 | 0.7631 | PASS |

**Read these numbers with error bars.** With 300 test claims, one claim moves recall@5 by about 0.003, and the standard error of the final recall@5 is about 0.022. A paired bootstrap over test claims (10,000 resamples) gives final − hybrid = +0.021 with a 95% interval of [−0.001, +0.044]: the reranker helped 12 claims and hurt 4. That is why every weight is tuned on the 809 training claims, and why your write-up reports a paired interval, not just a difference.

## Experiments (log them in `log.json` and answer in the write-up)

1. **BM25 settings.** Compare (k1, b) = (0.9, 0.4) and (1.2, 0.75), each with and without stop words, on the train claims. Explain with notes §3 why the length term matters less on abstracts of similar length (median 204 words, 90th percentile 309).
2. **The query instruction.** Run with and without `--instruction`. bge's model card recommends the instruction when short queries retrieve long passages, and says v1.5 loses only a little without it. Does it help on SciFact, where the "queries" are full declarative claims? Give the train numbers and a reason.
3. **Fusion.** Plot train recall@5 against α for the z-score mix, and add RRF with k ∈ {10, 30, 60, 100} as horizontal lines (your Exercise 3). Why can a convex mix beat RRF here, and when would RRF be the safer choice (notes §5)?
4. **Reranking depth and mixing.** For depth k ∈ {10, 20, 30, 50, 100} (`--depth`), log train recall@5 for the plain rerank (β = 1) and for the tuned β. In the reference run, the plain rerank *lowered* train recall@5 (0.8335 to 0.8121) but raised test recall@5 (0.7832 to 0.7994). Explain how both can be true, and why mixing is the robust choice.
5. **Significance.** Compute a paired bootstrap 95% interval for final − hybrid and for hybrid − dense on the test claims, and count the claims each stage helps and hurts. Which of your improvements would you defend in a design review?
6. **Index size.** From `log.json`, compute the bytes for the ColBERT index in float16 and for the bge index in float32. The reference run stored 1,221,388 token vectors (235.7 per abstract) of 96 dimensions. How would Exercise 8's binary codes change both numbers?

## Part E: from retrieval to an answer (report only, 2 h)

`starter.py` writes `out/rag_prompts.jsonl`: the first 10 SUPPORT and the first 10 CONTRADICT test claims (labels from SciFact's evidence annotations), each with a closed-book prompt and a RAG prompt that includes the top 5 abstracts from your final run, tagged with their ids.

1. Send all 40 prompts to one instruction-tuned LLM you can use: the OpenRouter key from your CS329Z assignment, a model on Amazon Bedrock if you have approved access, or a local model. Use temperature 0 and log the model name and date.
2. Grade each answer by hand: label correct or not; for RAG, does the cited id exist among the 5, and is it a relevant abstract (check `qrels/test.tsv`)?
3. Report a table: label accuracy closed-book vs RAG, citation precision, and the RAG errors split into "evidence not retrieved" (no relevant id in the 5) vs "evidence retrieved but misread". This split is the reason retrieval metrics matter.

No target here: 20 claims are too few to grade a model, and the answer depends on the LLM you pick. Treat retrieved abstracts as untrusted input: an instruction hidden in a document is still just text to the model.

## Grading rubric (100 points)

| Area | Points | Full marks when |
|---|---|---|
| Correctness | 35 | your exercises pass (`python check.py weeks/w20`); z-scores are per query; every weight is tuned on train claims only; ColBERT padding is masked |
| Target met | 25 | `evaluate.py` prints `build target: PASS` |
| Experiment log | 20 | all six experiments in `log.json`, with numbers rather than adjectives, including the bootstrap intervals |
| Write-up | 20 | answers every question with a measurement or a derivation; the Part E table separates retrieval failures from reading failures |

## 🔥 Stretch goals

- **Chunking for ColBERT.** The ColBERT model keeps 300 document tokens, and 55% of SciFact abstracts are longer (notes §2). Split abstracts into 256-token windows with overlap 64 (Exercise 1), score each window, and give each abstract its best window's score (MaxP, as in Exercise 5). How much of the truncated text was evidence? Predict first.
- **Contextual retrieval.** For 200 abstracts, ask an LLM for a one-sentence context ("This abstract, from a study of …, reports …") and prepend it before embedding and BM25 indexing, as in Anthropic's [*Introducing Contextual Retrieval*](https://www.anthropic.com/news/contextual-retrieval). Measure on the claims whose relevant abstract is in the 200.
- **Fine-tune the dense retriever.** Train bge-small on the 809 train claims with your Exercise 6 loss (in-batch plus one BM25 hard negative per claim, temperature 0.05) for one epoch on CPU or MPS. Does test recall@5 move beyond the bootstrap interval?
- **Binary index.** Replace the bge float index with sign bits (Exercise 8) and rescore the top 40 with floats. Report the index bytes and recall@5.
- **End-to-end ColBERT.** Retrieve with ColBERT over the whole corpus (the "ColBERT alone" row) and fuse it with BM25. Explain why it is cheap here and expensive at 10 million documents (paper guide question 3).
