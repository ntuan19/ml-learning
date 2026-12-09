# DataComp-LM: In search of the next generation of training sets for language models

**Jeffrey Li, Alex Fang, Georgios Smyrnis, Maor Ivgi et al. (many institutions), 2024** · [arXiv:2406.11794](https://arxiv.org/abs/2406.11794) · Week [w12](../weeks/w12/README.md) · Exercises: `weeks/w12/exercises.py` #8 (the §4.4 fastText-style classifier and top-k% selection) and #7 (the App. L Bloom filter)

> **Why it matters:** DCLM turns "which data is better?" into a benchmark: a fixed 240T-token pool, fixed training recipes at five scales, and 53 evaluations. Its baseline shows that one cheap model-based filter beats years of hand-tuned heuristics. DCLM-Baseline trains a 7B model to 64% MMLU with 2.6T tokens.

## Reading map (~0.75 h for §3.2, §4.4, §5 and App. L.1; ~1.75 h for every Read row)

Section numbers and titles are copied from the paper. The main text has no numbered equations, so the equations below are tagged by section or table (`\tag{…}`).

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction, Fig. 1 | Read | The claim, and the compute-versus-MMLU frontier |
| §2 Related work | Skim | |
| §3 The DataComp for language models (DCLM) benchmark, §3.1 DCLM-Pool | Read | 240T tokens extracted with resiliparse; decontamination report required |
| §3.2 Competition scales: Supporting participants with different compute constraints (Table 1, Fig. 3) | Read carefully | Five scales, 20 tokens per parameter × a multiplier, and the evidence that small-scale rankings transfer |
| §3.3 Benchmark tracks: Filtering and mixing | Skim | Your build is a filtering-track experiment |
| §3.4 Training, §3.5 Evaluation | Read | Fixed recipe; Core, MMLU and Extended metrics |
| §4 Building high-quality training datasets with DCLM, §4.1 Evaluating existing training datasets | Read | RefinedWeb is the strongest prior baseline (Table 2) |
| §4.2 Text extraction (Table 3) | Read | resiliparse ≈ trafilatura ≫ WET, at 8× the speed |
| §4.3 Deduplication | Read | MinHash and Bloom-filter dedup within 0.2 Core; Bloom chosen because it scales |
| §4.4 Model-based quality filtering (Tables 4–5) | Read carefully | The central result. Exercise 8 |
| §4.5 Dataset mixing, §4.6 Decontamination | Skim | Mixing in Wikipedia, books and code helps weaker CC subsets but hurts DCLM-Baseline (Table 6). Removing MMLU and HellaSwag overlaps doesn't lower scores (Table 7) |
| §5 Scaling up DCLM-baseline to the trillion token scale | Read | 2.6T tokens, the 7B results (Table 8) |
| §6 Conclusion and limitations | Read | |
| App. J Model-based quality filters (J.1 fastText classifiers) | Read | How the classifier is trained: about 400k documents, half positive |
| App. L Deduplication (L.1 methods, L.2 experiments) | Read L.1 | The Bloom-filter math and why 1% false positives suffice. Exercise 7 |
| App. A–I, K, M–U | Skip | Rules, tooling, hyperparameters, extraction examples, human judgments, datasheet |

## The key idea in plain English

Fix everything except the data (the model, the training recipe, the token budget and the evaluation), so that data curation can be compared like any other machine-learning method. Then try everything:

- three text extractors
- several dedup methods
- PageRank, semantic dedup, embedding classifiers, LLM grading, perplexity filters and fastText

The winner is the plainest. A fastText bigram classifier is trained to tell instruction-style answers (OpenHermes 2.5 and r/ExplainLikeImFive) from random web pages, and only the top 10% of the pool by its score is kept. The analogy is a librarian who learns what "worth shelving" looks like from 200,000 examples of good answers, rather than from a rulebook.

## Key equations

Scale and compute (Table 1). For a scale with $N$ parameters and multiplier $m$,

$$D = 20\,N\,m, \qquad C_{\text{train}} = 6\,N\,D \tag{Table 1}$$

| Scale | $N$ | $D$ |
|---|---|---|
| 400M-1x | 412M | 8.2B |
| 1B-1x | 1.4B | 28.8B |
| 3B-1x | 2.8B | 55.9B |
| 7B-1x | 6.9B | 138B |
| 7B-2x | 6.9B | 276B |

The quality filter keeps document $x$ when its classifier score is in the top $q$ fraction of the pool:

$$\text{keep}(x) \iff \hat p(\text{positive}\mid x) \ge F^{-1}(1-q), \quad q = 0.1 \tag{§4.4}$$

where $F$ is the distribution of scores over the pool. Week 12's notes (§4.1) show that the classifier's odds estimate the density ratio $p_+(x)/p_-(x)$, so this keeps the crawl documents that look most like the positives.

Bloom filter dedup (BFF). With $n$ items, $m$ bits, $k$ hashes and false-positive rate $\varepsilon$:

$$\varepsilon = \left(1 - e^{-kn/m}\right)^k, \qquad k^* = -\frac{\ln\varepsilon}{\ln 2} \tag{App. L.1}$$

so memory scales linearly with $-\ln\varepsilon$. A document or paragraph is removed when more than a fraction $T$ of its n-grams are already in the filter.

**Walk-through.** At 1B-1x, $C = 6 \times 1.4\times10^9 \times 2.88\times10^{10} \approx 2.4\times10^{20}$ FLOPs. That is 1/24 of 7B-1x's $5.7\times10^{21}$, which is why many of DCLM's ablations (Tables 3, 4 and 6) run at 1B-1x and the key ones are rerun at 7B. At $\varepsilon = 0.01$, $k^* = 6.6$ and memory is 9.6 bits per item. DCLM notes that $\varepsilon = 10^{-12}$ for 1T tokens would need 6.5 TB of RAM.

## What to notice in the results

- **Table 3 (1B-1x).** resiliparse 24.1 Core, trafilatura 24.5, WET 20.7. Extraction alone is worth about 3.5–4 points.
- **Table 4 (1B-1x).** RefinedWeb reproduction 27.5. PageRank 26.1, SemDedup 27.1, BGE embeddings 27.2, AskLLM 28.6, perplexity 29.0, top-k logits 29.2, **fastText OH-2.5 + ELI5 30.2**. The cheapest filter wins.
- **Table 5 (7B-1x).** With 10% kept, the positives decide the outcome: OH-2.5 + ELI5 scores 41.0 Core and 29.2 MMLU, against Wikipedia 35.7, OpenWebText2 34.7 and the GPT-3 approximation 37.5. Keeping 15% or 20% drops Core to 39.8 and 38.7.
- **§3.2.** Pearson's r between scores at 400M-1x, 1B-1x and 3B-1x and those at 7B-1x is 0.838, 0.956 and 0.982. Small ablations are informative, and more so the closer the scale.
- **§4.3.** MinHash and Bloom-filter dedup land within 0.2 Core at 7B-2x. The choice between them is about engineering at 10+ TB, not quality.

## 🏢 Internal pairing

- [PoA Talk: *LLM Pre-Training Data Curation: A Symphony of Science, Engineering and Art!*](https://broadcast.amazon.com/videos/1411011) 🏢 includes a model-based quality classifier built from LLM-annotated positives and random negatives, the DCLM recipe with a different source of positives, and the experimentation problems of comparing data at scale. It runs about 70 min, estimated from its transcript; Broadcast shows no duration.
- [*DataComp-LM: In search of the next generation of training sets for language models*](https://broadcast.amazon.com/videos/1215763) 🏢 is a paper presentation: DCLM-Pool, the $20 \times N \times$ multiplier token rule, the heuristics → dedup → fastText pipeline, the top-10% result against LLM judges, and why mixing in extra sources did not help. It ends with a short demo of the DCLM repository's heuristic filters on 100 pages. About 25 min, estimated from its transcript (Broadcast shows no duration); optional, outside the 40 h.

## Since then (as of December 2026)

- **Nemotron-CC** ([arXiv:2412.02595](https://arxiv.org/abs/2412.02595)) argues that DCLM's top-10% cut throws away too much for long training runs. Classifier ensembles, synthetic rephrasing and fewer heuristics keep more tokens. Training 8B models for 1T tokens, its high-quality subset gains 5.6 MMLU points over DCLM data.
- **GC-LLM / GC-Cascade** ([arXiv:2612.02061](https://arxiv.org/abs/2612.02061), 2026-12-01) replaces extraction and filtering with an LLM that follows a natural-language specification. It gets 13.5× DCLM's tokens and 1.3× Nemotron-CC's, with up to 12.9% lower bits per byte at 157M, 1B and 2.9B parameters. It then distills the LLM into a fastText + 26M transformer + 68M BERT cascade that agrees with it 94.6% of the time. DCLM's cheap fastText classifier survives, as one part of a cascade distilled from an LLM curator.
- **ReScraper** ([arXiv:2609.34287](https://arxiv.org/abs/2609.34287), 2026-09-28) uses one 0.6B model to extract and to keep, edit, delete or rewrite each page. It reports +3.8% to +4.7% relative DCLM Core at 400M, 1.4B and 2.8B.
- **WebGraphMix** ("Hubs or Fringes", [arXiv:2606.11499](https://arxiv.org/abs/2606.11499), 2026-06-09) mixes by host-graph centrality inside the DCLM pipeline, at 400M/8B and 1B/28B tokens. **Host-Aware Web Crawling** ([arXiv:2610.13321](https://arxiv.org/abs/2610.13321), 2026-10-09) finds that about half of the variance in classifier scores lies between hosts.
- **"How Much Is an AI Token Worth?"** ([arXiv:2609.40295](https://arxiv.org/abs/2609.40295), 2026-09-30) labels 27.5% of filtered June 2026 web tokens as AI-generated, and 31.1% by August.

## Questions

1. Why do OH-2.5 + ELI5 positives beat Wikipedia positives at 7B-1x? What does that say about "quality"?
2. Keeping the top 10% beat 15% and 20% at 7B-1x. When would the ordering reverse?
3. What evidence does DCLM give that ablations at 1B-1x predict 7B-1x, and what is the weakest link?
4. Show that a Bloom filter's memory grows linearly with $-\ln\varepsilon$, and compute bits per item at $\varepsilon = 10^{-2}$ and $10^{-12}$.
5. Why is a false-positive rate of 0.01 acceptable in BFF, when it would not be for, say, a URL blocklist?

<details><summary>Answers</summary>

1. The classifier learns whatever separates its positives from random web pages. Instruction answers and ELI5 explanations are direct, explanatory and question-shaped, the register that the benchmarks (MMLU, Core's QA tasks) reward. Wikipedia teaches an encyclopedic register. "Quality" here means "resembles the positives", which is chosen to resemble what you will evaluate on. That is a deliberate distribution match, and it is the confound your build's write-up asks about.
2. When the budget needs more tokens than the top 10% contains. A tighter cut then forces repetition, and at some number of epochs extra repeats of top-10% data are worth less than fresh top-20% data. This is the trade-off that Nemotron-CC targets for 15T-token runs, and that the 2026 repetition papers measure. It can also reverse with weak positives, where the top of the score is dominated by artifacts such as length.
3. Ten methods are scored at every scale, and the scores at 400M-1x, 1B-1x and 3B-1x correlate with 7B-1x at r = 0.838, 0.956 and 0.982 (§3.2, Fig. 3). The weak link is the smallest scale: r = 0.84 leaves room for rank swaps between close methods. And correlation over 10 methods says little about methods whose effect only appears at scale, such as dedup (FineWeb App. E.2).
4. At the optimal $k$, $\varepsilon = 2^{-k}$ and $k = (m/n)\ln 2$, so $m/n = -\ln\varepsilon/(\ln 2)^2 = 2.08 \times (-\ln\varepsilon)$, which is linear in $-\ln\varepsilon$. At $10^{-2}$ that is 9.6 bits per item, and at $10^{-12}$ it is 57.5 bits per item, 6× the memory.
5. BFF removes a paragraph only when more than a fraction $T$ of its n-grams are flagged. The flagged count is the true duplicates plus Binomial$(N-S, \varepsilon)$ false positives. Unless the paragraph is already close to the threshold, wrongly crossing it needs many independent false positives, which a Hoeffding bound makes exponentially unlikely in the number of n-grams (App. L.1). A URL blocklist decides on a single lookup, so its error rate is $\varepsilon$ itself.

</details>
