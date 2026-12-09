# The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale

**Guilherme Penedo, Hynek Kydlíček, Loubna Ben Allal, Anton Lozhkov, Margaret Mitchell, Colin Raffel, Leandro Von Werra and Thomas Wolf (Hugging Face), 2024** · [arXiv:2406.17557](https://arxiv.org/abs/2406.17557) · Week [w12](../weeks/w12/README.md) · Exercises: `weeks/w12/exercises.py` #2 (the §3.6 line filters), #3–5 (the §3.4 / App. E.1 MinHash setup)

> **Why it matters:** this is the most fully documented open web pipeline. Every stage, from extraction to custom filters, is justified by an equal-token ablation, and the released data and code (datatrove) let you check each claim. It is also the clearest published case of deduplication hurting.

## Reading map (~1 h for §3.1, §3.4, §3.6 and App. E.1; ~1.75 h for every Read row)

Section numbers and titles are copied from the paper. It has no numbered equations, so the equations below are tagged by section (`\tag{§…}`).

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Read | The claims: 15T tokens from 96 snapshots, and FineWeb-Edu |
| §2 Background | Skim | C4, RefinedWeb, Dolma and the MassiveText (Gopher) rules this builds on |
| §3 Building FineWeb, §3.1 Experimental setup | Read carefully | The ablation protocol: 1.71B models on ~28B tokens, 2 seeds per data variant, low-variance benchmarks. Your build copies the idea |
| §3.2 Text extraction | Read | trafilatura on WARC vs WET (Fig. 1) |
| §3.3 Base filtering | Read | URL blocklist, fastText English ≥ 0.65, MassiveText quality and repetition filters |
| §3.4 Deduplication | Read carefully | 5-gram MinHash, 14 × 8. Global dedup barely helps (Figs. 3–4); per-snapshot dedup matches RefinedWeb (Fig. 5) |
| §3.5 Adding C4's filters | Read | The terminal-punctuation trade-off (Fig. 6) |
| §3.6 Developing additional heuristic filters | Read carefully | How they found thresholds (Fig. 8), the three rules and their ablations (Fig. 7). Exercise 2 |
| §3.7 The final FineWeb dataset | Read | Each step's uplift (Fig. 9) and the comparison with other open sets (Fig. 10) |
| §4 FineWeb-Edu, §4.1 Topic distribution, §4.2 Domain fit | Read §4; skim §4.1–4.2 | LLM-annotated educational classifier (threshold 3), MMLU and ARC gains (Fig. 11) |
| §5 Bias analyses, §6 Conclusion | Skim | |
| App. D Data ablation setup (D.1–D.3) | Skim | Architecture and optimizer of the ablation models |
| App. E.1 Deduplication parameters, E.2 Measuring the effect of deduplication | Read | The match probabilities (Fig. 13), and why small ablations can't see dedup (Fig. 14) |
| App. E.3 Alternative global deduplication, E.4 Other filters considered | Skim | URL and line-level global dedup don't help (Fig. 15) |
| App. F FineWeb-Edu (F.1 Annotation Prompt) | Skim | The additive 0–5 prompt |
| App. A–C, F.2–F.4, G | Skip | Datasheet, licensing, extra plots, bias details |

## The key idea in plain English

Don't argue about what "good data" is. Measure it. FineWeb trains a small model on equal numbers of tokens from each candidate version of the data and keeps a pipeline change only if those models score better. Doing this for every stage gives some surprises:

- Re-extracting text from raw HTML beats the text Common Crawl provides.
- Deduplicating across all snapshots throws away the good pages, which recur in every crawl, and keeps the bad ones.
- The best new heuristics come from comparing statistics of data you already know to be better and worse.

Think of tuning a recipe by blind taste tests at a fixed portion size: you change one ingredient at a time, and you serve every version in the same amount.

## Key equations

MinHash with $k = 112$ hash functions in $b = 14$ buckets of $r = 8$. Two documents with 5-gram Jaccard similarity $s$ share a bucket with probability

$$P(s) = 1 - \left(1 - s^{8}\right)^{14} \tag{§E.1}$$

which is 56%, 77%, 92% and 98.8% at $s$ = 0.70, 0.75, 0.80 and 0.85. RefinedWeb's 9,000 hashes (450 buckets of 20) give a steeper curve at about 80 times the hashing, storage and comparison cost.

The three custom filters remove a document $d$ with non-empty lines $\ell_1, \dots, \ell_L$ if

$$\frac{1}{L}\sum_i \mathbb 1[\ell_i \text{ ends in punctuation}] \le 0.12 \ \ \lor\ \ \frac{\sum_{i \in \text{dup}} |\ell_i|}{\sum_i |\ell_i|} \ge 0.1 \ \ \lor\ \ \frac{1}{L}\sum_i \mathbb 1[|\ell_i| < 30] \ge 0.67 \tag{§3.6}$$

where "dup" is the set of lines that repeat an earlier line, and $|\ell|$ is a length in characters. They remove 10.14%, 12.47% and 3.73% of tokens, and about 22% together, for about +1% aggregate score. MassiveText's original duplicate-line-character threshold was 0.2.

**Walk-through.** At $s = 0.8$, $0.8^8 = 0.168$, so one bucket misses with probability 0.832, all 14 miss with probability $0.832^{14} = 0.077$, and $P = 0.92$. The steep part of the curve is near $(1/14)^{1/8} \approx 0.72$. Week 12's notes (§3.3) list the five places where datatrove's `FineWebQualityFilter` differs from the §3.6 statement. The most consequential is a default duplicate-character threshold of 0.01.

## What to notice in the results

- **Fig. 4, the 2013-48 study.** The 10% of the oldest snapshot that survived global dedup trained a worse model than the 90% it removed. The global step had kept the pages that appeared in no later crawl: ads, keyword lists, badly formatted text.
- **Fig. 5.** Per-snapshot dedup (20T tokens) matches RefinedWeb. Global dedup (4T tokens) doesn't. More dedup is not always better.
- **Fig. 6.** C4's terminal-punctuation rule gives the largest single gain but removes about 30% of tokens. All the other C4 rules together remove only about 7%. FineWeb kept the others and dropped that one.
- **Fig. 14 (App. E.2).** At 1B sampled tokens almost every document is unique, even if the full set repeats each one 100 times. Dedup effects only show up in large ablations, so FineWeb ran its dedup ablations at 350B tokens.
- **Fig. 11.** FineWeb-Edu reaches 33.6% MMLU at 38B tokens, where the second-best open set needs about 300B. A classifier trained on LLM annotations does what heuristics can't.

## 🏢 Internal pairing

- [PoA Talk: *LLM Pre-Training Data Curation: A Symphony of Science, Engineering and Art!*](https://broadcast.amazon.com/videos/1411011) 🏢 walks through a production pipeline with the same stages: HTML parsing, language ID, rule-based filters, URL, fuzzy and paragraph dedup, toxicity and privacy filtering, a model-based quality classifier, and synthetic rewriting. It also covers the experimentation problems behind §3.1. It runs about 70 min, estimated from its transcript; Broadcast shows no duration.
- No FineWeb reading-group recording was found (searched 2026-12-08).

## Since then (as of December 2026)

- **FineWeb2** ([arXiv:2506.20920](https://arxiv.org/abs/2506.20920), 2025) adapts the pipeline to every language automatically. The hard part is tailoring filtering and dedup to each one.
- **Nemotron-CC** ([arXiv:2412.02595](https://arxiv.org/abs/2412.02595)) trades heuristic filtering for classifier ensembles and synthetic rephrasing to keep more tokens. Training 8B models for 1T tokens, its high-quality subset beats DCLM's data by 5.6 MMLU points.
- **GC-LLM** ([arXiv:2612.02061](https://arxiv.org/abs/2612.02061), 2026-12-01) replaces extraction and filtering with an LLM that follows a natural-language specification. It yields 13.5× DCLM's tokens, and up to 12.9% lower bits per byte at 157M–2.9B parameters. The LLM is then distilled into a cheap cascade.
- **FOLD** ([arXiv:2606.03001](https://arxiv.org/abs/2606.03001), June 2026) proposes online fuzzy dedup with approximate nearest neighbors instead of offline MinHash bands.
- **datatrove v0.10.0** (2026-08-13) pinned `xxhash<4` after xxhash 4.0.0 (2026-08-12) began raising a TypeError on `str` inputs, which broke every datatrove dedup pipeline, MinHash included, on fresh installs. v0.10.1 followed on 2026-09-30.

## Questions

1. Why did global MinHash dedup across 96 snapshots produce a worse dataset than per-snapshot dedup?
2. Compute the match probability at $s = 0.75$ for FineWeb's 14 × 8 and for RefinedWeb's 450 × 20. Which is steeper, and what does steepness cost?
3. How were the §3.6 thresholds chosen, and what is the risk in that method?
4. Why train two models per data variant, and what can a 28B-token ablation not detect?
5. The paper says "≤ 0.12" and "≥ 0.1". datatrove says `< 0.12` and a default of 0.01. You are reproducing FineWeb. Which do you implement, and how do you decide?

<details><summary>Answers</summary>

1. Global dedup was iterative, newest snapshot first, so old snapshots lost up to 90% of their data. What survived was content that appeared in no other crawl. In the 2013-48 study that content was worse than what was removed (Fig. 4). Good pages recur across crawls, so cross-snapshot duplication is partly a quality signal. The paper's hypothesis: the gain comes from removing huge clusters, and dedup of small clusters (fewer than about 100 copies) hurts.
2. 14 × 8: $1-(1-0.75^8)^{14} = 0.77$. 450 × 20: $0.75^{20} = 0.00317$ and $0.99683^{450} = 0.24$, so $P = 0.76$, almost the same. The difference is the slope around that point. At $s = 0.7$ the two curves give 0.56 and 0.30, and at $s = 0.8$ they give 0.92 and 0.995. RefinedWeb's curve is a sharper step at about $(1/450)^{1/20} \approx 0.74$, but it costs 9,000 hashes per document instead of 112 to compute, store and compare. FineWeb judged the savings worth the extra uncertainty near the threshold (App. E.1).
3. They computed over 50 statistics on a "high-quality" set (2013-48, individually deduplicated) and a "low-quality" set (the same snapshot, globally deduplicated). They then picked thresholds where the low-quality histogram dominates, and kept the 3 of 16 candidates that improved 28B-token ablations. The risk is that the low-quality set is defined by a dedup artifact. The filters may learn "looks like a page that appeared in only one crawl", and the selection is tuned to one snapshot and one benchmark mix.
4. Each data variant gets two seeds and two different random subsets, so the score difference can be compared with sampling noise. With one model you can't tell a 0.5-point gain from noise. A 28B sample of a 20T set contains almost no repeats (App. E.2), so dedup's effect on repeated documents is invisible at that size. That is why dedup was measured at 350B tokens.
5. Decide by what you want to reproduce. To reproduce the released dataset, implement the code version (it generated the data) and pin the datatrove commit. To reproduce the paper's ablation claim, implement the paper's version and say so. Either way, write the version down, because the two remove different documents. A 0.01 versus 0.1 threshold is a 10× difference in how much repetition you tolerate.

</details>
