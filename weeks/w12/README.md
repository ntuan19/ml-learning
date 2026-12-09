# Week 12 · Data: extraction, filtering, dedup

> **Phase 3: Pretraining** · ~40 h · [← Week 11](../w11/README.md) · [Week 13 →](../w13/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w12` · 📝 **Exam 2 is on Sunday:** [exams/e2/exam.md](../../exams/e2/exam.md)

> 💡 **Big idea:** a language model is mostly its data, and the web is mostly junk. You get a pretraining corpus by running a pipeline:
> 1. extract text from the HTML
> 2. keep the languages you want
> 3. drop pages that fail cheap heuristics (too short, too repetitive, no sentences)
> 4. keep what a quality classifier says looks like your positives
> 5. remove duplicates, both exact and near (MinHash + LSH)
> 6. decontaminate against your evaluations
>
> Each stage is a guess about what helps. The only way to check a guess is an equal-token ablation: train the same model on the same number of tokens with and without the change. It's like refining ore. Every stage throws most of the rock away, and you assay the result instead of trusting the machinery.

🎯 **By Sunday you can:**
1. Build CS336 Assignment 4's pipeline on real Common Crawl data and pass its tests: WARC extraction, language ID, PII masking, harmful-content and Gopher filters, a fastText quality classifier, exact line dedup and MinHash dedup.
2. Prove that MinHash collisions estimate Jaccard similarity, derive the LSH S-curve and the Bloom filter's optimal $k$ on a blank page, and pick bands × rows for a target threshold (Exercises 3, 4 and 7).
3. Implement FineWeb's line filters and Gopher's repetition signals exactly as the papers state them, and name where the reference code differs (Exercises 2 and 6, notes §3).
4. Find exact repeated substrings with a suffix array and an LCP array (Exercise 10).
5. Show that your filtered data beats unfiltered data at equal tokens: 3 seeds per arm, every filtered run better than every unfiltered run, a gap of at least 3 seed standard deviations (build).

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 time-box or its free alternative) | 6 |
| 📖 Reading + 📄 papers + 📝 notes | 4 |
| 🎓 Assignment + 🛠 Build + 📝 Exam 2 (A4 problems 10.5 h, build 8.5 h, Exam 2 3 h) | 22 |
| 🧪 Exercises + debug drills | 4 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

This is an assignment-heavy exam week. To fit A4 into 40 h, its final 8×B200 training run is replaced by the build's laptop-scale Track R. The full-scale Modal run is a 🔥 stretch.

## 📺 Watch

The lectures are from **Stanford CS336, Spring 2026** ([course page](https://cs336.stanford.edu/), [YouTube playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)). Each lecture is an executable Python file. Open its trace in the course's lecture viewer and step through the code while you watch.

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [CS336 Lecture 13: Data (Sources, Datasets)](https://www.youtube.com/watch?v=-qm0ln33G24) 🆓 ([lecture_13.py](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_13.py)) | Common Crawl, WebText, CCNet, C4, the Pile, Gopher's MassiveText, RefinedWeb, Dolma, DCLM, Nemotron-CC, the Stack, Common Pile | 1.4 h (82 min) |
| ⭐ | [CS336 Lecture 14: Data](https://www.youtube.com/watch?v=5sxHosTLPF8) 🆓 ([lecture_14.py](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_14.py)) | Filtering (fastText language ID, quality classifiers, toxicity), dedup (hashing, exact, Jaccard, MinHash, LSH), mixing (UniMax, regression mixing, simulated epoching), post-training data | 1.4 h (85 min) |
| | [CS336 Lecture 12: Evaluation](https://www.youtube.com/watch?v=JpAxdTWQJxM) 🆓 | Perplexity and its limits, exam, chat, agentic and safety benchmarks, and validity, including train-test overlap. It is the other half of "how do you know your data is better?" | 1.3 h (79 min) |
| ⭐ | Step through `lecture_14.py`'s dedup and MinHash sections in the [lecture viewer](https://cs336.stanford.edu/lectures/?trace=lecture_14) | Rerun the LSH threshold cell with $b$ and $r$ swapped. Notes §5.4 explains the notation trap | 0.9 h |
| | 🏢 time-box (1 h, see [🏢 Internal](#-internal)): [PoA Talk: *LLM Pre-Training Data Curation: A Symphony of Science, Engineering and Art!*](https://broadcast.amazon.com/videos/1411011) | Watch the first hour: HTML parsing, language filtering, rule-based filters, paragraph, fuzzy and URL dedup, toxicity and privacy filtering, and a model-based quality classifier. Compare each stage with A4's. **Free alternative, same length:** the first hour of the [FineWeb blog post](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1), the long-form version of the paper | 1 h |

## 🎓 University assignment

**CS336 Assignment 4 (data), Spring 2026 (v26.0.1).** Do every problem except the final Modal training run, which the build replaces. [Repo at `0555bea`](https://github.com/stanford-cs336/assignment4-data/tree/0555bea66369872d912652debf10b115ca0688c8) · [Handout (PDF)](https://github.com/stanford-cs336/assignment4-data/blob/0555bea66369872d912652debf10b115ca0688c8/cs336_assignment4_data.pdf)

```bash
git clone https://github.com/stanford-cs336/assignment4-data ~/ml-assignments/cs336-a4
git -C ~/ml-assignments/cs336-a4 checkout 0555bea   # v26.0.1, the version this week was written against
cd ~/ml-assignments/cs336-a4 && uv sync
uv run scripts/download_data.py --offline-only        # the files the tests need (see below)
uv run pytest                                         # everything fails until you fill in tests/adapters.py
uv run pytest -k minhash                              # one problem at a time
```

The offline download is several GB:

- the tokenized Paloma C4-100-domains validation set (19.5 MB)
- one CC-MAIN-2026-12 WARC file and its WET file
- fastText `lid.176.bin` (131 MB)
- Dolma's NSFW and hate-speech classifiers (about 1 GB each)

Everything lands in `local-shared-data/`.

**One fix before `quality_classifier`.** `scripts/download_data.py` hard-codes the `20260501` English Wikipedia dump, and dumps.wikimedia.org has since deleted it (it returned 404 on 2026-12-08). Change both `dump_date = "20260501"` lines to the newest finished dump listed at [dumps.wikimedia.org/enwiki](https://dumps.wikimedia.org/enwiki/) (`20261101` on 2026-12-08). BUILD.md, Track R step 1, shows how to extract URLs from one or two shards instead of all 71.

| Problem | Points | This week |
|---|---|---|
| `look_at_cc`, `extract_text` | 4 + 3 | Mon. Read 20 raw records before writing code |
| `language_identification`, `mask_pii`, `harmful_content` | 6 + 3 + 6 | Tue |
| `gopher_quality_filters`, `exact_deduplication`, `minhash_deduplication` | 3 + 3 + 8 | Wed. Do `minhash_deduplication` **before** Exercises 3–5 |
| `quality_classifier` | 15 | Thu. Wikipedia-linked positives from one or two enwiki shards (BUILD.md, Track R step 1) |
| `filter_data`, `inspect_filtered_data`, `tokenize_data` | 6 + 4 + 2 | Sat, on 8 WET files, as the build's Track R |
| `train_model` | 8 | Replaced by the build. The handout's final run uses 8 B200 GPUs on Modal for about 2 h, which is not free. See 🔥 |

What's public and what isn't: the code, tests, handout and data scripts are public. Stanford's `/shared-data` volume (2,500 English WET files and the extracted Wikipedia URLs) and its Modal credits are for enrolled students. Non-students build smaller versions with the same script, as BUILD.md describes.

**Honor code.** CS336's [AI policy](https://cs336.stanford.edu/) allows LLMs for low-level programming questions and high-level conceptual questions, but not for solving the problems, and asks you to turn off AI autocomplete. The repository's `AGENTS.md` tells AI assistants not to write any of your assignment code. Write it yourself. Do A4's `minhash_deduplication` before Exercises 3–5. Don't open `solutions/weeks/w12/` until you have done both. Keep your A4 code, your filtered data and your classifier private.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all; run the code blocks | 1.25 h |
| ⭐ | [papers/fineweb.md](../../papers/fineweb.md) with the paper | §3.1, §3.4, §3.6, App. E.1 | 1 h |
| ⭐ | [papers/dclm.md](../../papers/dclm.md) with the paper | §3.2, §4.4, §5, App. L.1 | 0.75 h |
| | [*Mining of Massive Datasets*](http://www.mmds.org/), ch. 3 | §3.3 Similarity-Preserving Summaries of Sets, §3.4 Locality-Sensitive Hashing for Documents (the banding analysis, §3.4.2) | 0.5 h |
| | [Hugging Face *Smol Training Playbook*](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) | "The Art of Data Curation": its ablation setup and SmolLM3's mixture | 0.25 h |
| | Skim card below (Lee et al.) | | 0.25 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale (Penedo et al., 2024) | deep | [papers/fineweb.md](../../papers/fineweb.md) | `exercises.py` #2, #3–5 |
| DataComp-LM: In search of the next generation of training sets for language models (Li et al., 2024) | deep | [papers/dclm.md](../../papers/dclm.md) | `exercises.py` #7, #8 |
| Deduplicating Training Data Makes Language Models Better (Lee et al., 2021) | skim | card below | #10 (ExactSubstr), #3–5 (NearDup) |

**Skim card: Deduplicating Training Data Makes Language Models Better (Lee et al., 2021).**
- **What:** two dedup tools for C4, RealNews, LM1B and Wiki-40B. ExactSubstr removes any 50-token substring that occurs more than once, using a suffix array (§4.1). NearDup uses MinHash over 5-grams with 9,000 hashes, plus an edit-similarity check above 0.8 (§4.2).
- **Why:** duplicates inflate memorization and leak test data into training.
- **Key result:** one 61-word sentence appears over 60,000 times in C4. More than 1% of tokens generated by models trained on the non-deduplicated data are copied verbatim, and deduplicated models emit memorized text about 10× less often. Train/test overlap affects over 4% of the validation set of standard datasets.
- **Look at:** the matching probability in §4.2, $1-(1-s^b)^r$ with $b = 20$, $r = 450$, and the suffix-array example for "banana" in §4.1.1.
- [arXiv:2107.06499](https://arxiv.org/abs/2107.06499) · [code](https://github.com/google-research/deduplicate-text-datasets)

Questions:
- Q1: In §4.2, which of $b$ and $r$ is the rows per band? What threshold does that give, and what do you get if you read the formula the MMDS way?
- Q2: Why must the separator after each document be unique when you build one suffix array over the whole corpus?

<details><summary>Skim-card answers</summary>

- Lee Q1: $b = 20$ is the exponent of $s$, so it is the rows per band, and $r = 450$ is the number of bands. The threshold is $(1/450)^{1/20} \approx 0.737$. Read the MMDS way, with 20 bands of 450 rows, it would be $(1/20)^{1/450} \approx 0.993$, which only catches near-exact copies (notes §5.4).
- Lee Q2: With a shared separator, the suffixes starting at "…xyzab⟨SEP⟩" in two documents share a prefix that includes the separator. That reports a repeat which exists in neither document and can push short repeats over the length threshold. Unique separators end every common prefix at a document boundary. Exercise 10 uses code points above Unicode's range (0x110000 + document index).

</details>

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [PoA Talk: *LLM Pre-Training Data Curation: A Symphony of Science, Engineering and Art!*](https://broadcast.amazon.com/videos/1411011) 🏢 | A production pretraining-data pipeline, stage by stage, then LLM-annotated positives for a quality classifier, synthetic rewriting and the experimentation problems of comparing data. Compare each stage with A4's | 1 h, the first hour (the 📺 time-box; about 70 min in total, estimated from its transcript) |
| [*DataComp-LM: In search of the next generation of training sets for language models*](https://broadcast.amazon.com/videos/1215763) 🏢 | A paper presentation of DCLM: the pool, the scales, the heuristics → dedup → fastText pipeline and the top-10% result, then a short demo of the DCLM repository's heuristic filters. Watch it with [papers/dclm.md](../../papers/dclm.md) | about 25 min (estimated from its transcript; optional, outside the 40 h) |

## 🔍 Code reading

**[huggingface/datatrove `src/datatrove/pipeline/dedup/minhash.py`](https://github.com/huggingface/datatrove/blob/1977fbb0f3c163d43cace334b073dda17fa3ef26/src/datatrove/pipeline/dedup/minhash.py)** (pinned at `1977fbb`, release v0.10.1, 745 lines) is the code that deduplicated FineWeb. Read `MinhashConfig`, `MinhashDedupSignature.parameters`, `get_signature` and `get_shingles`, then `MinhashDedupBuckets.run` and `MinhashDedupCluster.run`. Skim [`examples/fineweb.py`](https://github.com/huggingface/datatrove/blob/1977fbb0f3c163d43cace334b073dda17fa3ef26/examples/fineweb.py) for the whole pipeline. Answer these before checking [notes.md](notes.md#code-reading-answers):

1. What hash family does `get_signature` use, and is it exactly the universal family of Exercise 3? Look at the prime and the dtypes.
2. Where do 14 × 8 and the 0.72 threshold come from in the code?
3. How does `MinhashDedupBuckets` find candidate pairs without an in-memory hash table?
4. How are clusters formed, which document of a cluster survives, and how does that differ from Exercise 5 and debug drill D1?
5. Does datatrove check the Jaccard similarity of candidate pairs? What false-positive rate does that imply at $s = 0.5$?

## 🧪 Exercises

Run: `pytest weeks/w12 -q` (tests) · `python check.py weeks/w12` (gate) · one exercise: `pytest weeks/w12 -q -k <name>`

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `normalize_text`, `word_ngrams`, `jaccard` | `exercises.py` | Normalization before shingling, word 5-grams, Jaccard similarity |
| 2 | `fineweb_line_filters` | `exercises.py` | FineWeb §3.6's three rules, with inclusive thresholds |
| 3 | `minhash_signatures` | `exercises.py` | Universal hashing mod $2^{31}-1$, vectorized; Pr[match] = Jaccard |
| 4 | `lsh_match_probability`, `choose_lsh_params` | `exercises.py` | The S-curve (FineWeb App. E.1) and the weighted-area choice of bands × rows |
| 5 | `lsh_candidate_pairs`, `dedup_keep_mask` | `exercises.py` | Banding into buckets, transitive clustering with union-find |
| 6 | `gopher_repetition_signals`, `gopher_repetition_keep` | `exercises.py` | Gopher Table A1: duplicate lines and paragraphs, top n-grams, duplicated n-grams without double counting |
| 7 | `bloom_params`, `bloom_false_positive_rate`, `BloomFilter` | `exercises.py` | Optimal $k$, $m$ for a target rate (DCLM App. L), Kirsch–Mitzenmacher double hashing |
| 8 | `hashed_ngram_ids`, `FastTextClassifier`, `train_quality_classifier`, `quality_scores`, `keep_top_fraction` | `exercises.py` | A fastText-style quality filter and DCLM's top-10% selection |
| 9 | `temperature_weights`, `unimax_weights` | `exercises.py` | Mixture sampling: $p \propto n^{1/\tau}$ in log space; UniMax Algorithm 1 |
| 10 | `suffix_array`, `lcp_array`, `exact_substring_spans` | `exercises.py` | Lee et al.'s ExactSubstr: prefix doubling, Kasai's LCP, unique separators |
| D1 | 🐛 A second dedup pass removes more pages | `debug_union_find.py` | find and fix the silent bug |
| D2 | 🐛 The quality filter works in training, but scores at chance in the filtering job | `debug_hashed_features.py` | find and fix the silent bug |

## 🛠 Build: filtered beats unfiltered, at equal tokens

Train the same small GPT on the same number of tokens from raw crawl text and from your filtered text, with 3 seeds per arm, and compare validation loss. There are two tracks:

- **Track T, the toy crawl.** A synthetic 13,100-page crawl built from TinyStories, with boilerplate, exact and near-duplicate copies, SEO spam, a "foreign" cipher, product tables and error pages. Your `toy_pipeline` uses your exercises. It takes 6 byte-level runs of 3.9M bytes each, about 10 minutes on CPU.
- **Track R, real data.** 8 Common Crawl WET files. The English text is the unfiltered arm and your A4 `filter_data` output is the filtered arm. It takes 6 GPT-2-token runs of 8.4M tokens each, scored on Paloma C4-100-domains, on MPS.

**Target:** `python weeks/w12/build/evaluate.py` prints `build target: PASS`. That needs, on both tracks:

- equal training tokens, no repeated data, and one fixed model and validation set
- every filtered run better than every unfiltered run (a permutation test at p = 0.05)
- a mean gap of at least 3 pooled seed standard deviations

Track T also needs a gap of at least 0.05 nats/byte and a clean data audit. The reference measured a gap of 0.076 nats/byte at about 10 sd. Track R isn't calibrated (see BUILD.md). **Compute:** about 10 min on CPU for Track T, and an estimated 1 h on an M-series GPU for Track R (3.4 s per step measured on 2 CPU threads, MPS not measured). **Cost:** $0. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (30 min): MinHash, LSH and dedup from a blank file.** Delete `minhash_signatures`, `lsh_candidate_pairs` and `dedup_keep_mask`, rewrite them from their docstrings, then run `pytest weeks/w12 -k "minhash or candidate or dedup_keep"`.
- **Timed coding (20 min): a Bloom filter.** Rewrite `bloom_params` and `BloomFilter`, then run `pytest weeks/w12 -k bloom`.
- **Whiteboard (25 min), out loud:**
  - prove Pr[MinHash match] = Jaccard
  - derive the Bloom filter's optimal $k$ and bits per item
  - derive the LSH threshold $(1/b)^{1/r}$ and evaluate FineWeb's 14 × 8 at $s = 0.8$
- **System design (45 min):** *Turn one Common Crawl dump into an English pretraining corpus within a week on a CPU cluster, and prove your pipeline helps.* Rubric: requirements · stages and their order · scale (memory for signatures, sorting versus hashing) · evaluation · risks. Model answer: [notes.md](notes.md#system-design-outline).

## 🆕 State of the art (December 2026)

- **GC-LLM and GC-Cascade.** An LLM given a natural-language specification replaces both extraction and filtering. It yields 13.5× DCLM's tokens and 1.3× Nemotron-CC's, with up to 12.9% lower bits per byte at 157M–2.9B parameters. A fastText + 26M transformer + 68M BERT cascade then reproduces 94.6% of its decisions at web scale. Source: https://arxiv.org/abs/2612.02061 (verified 2026-12-08)
- **ReScraper.** One 0.6B model extracts each page and decides whether to keep, edit, delete or rewrite it. It reports +3.8% to +4.7% relative DCLM Core at 400M, 1.4B and 2.8B parameters. Source: https://arxiv.org/abs/2609.34287 (verified 2026-12-08)
- **How Much Is an AI Token Worth?** Of the web tokens that pass FineWeb-style filtering, 27.5% in June 2026 and 31.1% in August are labeled AI-generated. Across 800 trained models, AI-generated tokens help data-starved models, then hurt. Source: https://arxiv.org/abs/2609.40295 (verified 2026-12-08)
- **Host-Aware Web Crawling.** About half of the variance in quality-classifier scores lies between hosts. Sampling a few pages per host, then crawling deeper into good hosts, collects several times more high-quality pages per fetch. Source: https://arxiv.org/abs/2610.13321 (verified 2026-12-08)
- **WebGraphMix ("Hubs or Fringes").** It mixes data by host-graph centrality inside the DCLM pipeline, tested at 400M parameters on 8B tokens and 1B on 28B. Source: https://arxiv.org/abs/2606.11499 (verified 2026-12-08)
- **datatrove pins `xxhash<4`.** xxhash 4.0.0 (2026-08-12) began raising a TypeError on `str` inputs, which broke every datatrove dedup pipeline, MinHash included, on fresh installs. v0.10.0 pinned the dependency, and the code-reading commit is v0.10.1. Source: https://github.com/huggingface/datatrove/releases (verified 2026-12-08)

## 🔥 Stretch

- **A4 `train_model` at full scale.** The handout's 8×B200 Modal run on your filtered data, scored on Paloma C4-100-domains. It is not free (about 2 h on 8 B200s). Compare its loss with your Track R gap: does the ranking of your two arms hold at that scale? (2–3 h plus waiting)
- **FineWeb-Edu in miniature.** Label 2,000 of your Track R pages 0–5 for educational value with any LLM you can run locally, using FineWeb's additive prompt (paper App. F.1). Train Exercise 8's classifier on the labels, then rerun Track R keeping only pages scored ≥ 3 (3 h).
- **ExactSubstr on real data.** Run Lee et al.'s [deduplicate-text-datasets](https://github.com/google-research/deduplicate-text-datasets) or your Exercise 10 on 20 MB of filtered text. How much do repeated spans add beyond MinHash? (2 h)
- **Dolma** ([arXiv:2402.00159](https://arxiv.org/abs/2402.00159)): the data-curation sections and their ablations, as a third design to compare with FineWeb and DCLM (1 h).
- **DSIR** ([arXiv:2302.03169](https://arxiv.org/abs/2302.03169)): importance resampling with hashed n-gram densities. Replace your classifier's hard threshold with resampling in proportion to the density ratio (notes §4.1) (2 h).
- **Nemotron-CC** ([arXiv:2412.02595](https://arxiv.org/abs/2412.02595)): classifier ensembles and synthetic rephrasing to keep more tokens for long runs (1 h).
- **UniMax** ([arXiv:2304.09151](https://arxiv.org/abs/2304.09151)): Algorithm 1 and the experiments around it, then apply Exercise 9 to a five-language mixture with realistic token counts (1 h).
- **Build extensions:** see BUILD.md (attribution arms, keep-fraction sweep, a scale check).

## 🗓 Day by day

- **Mon (5.5 h):** Lecture 13 (1.4 h); notes §1–3 with the code blocks (0.5 h); A4 setup, `look_at_cc` and `extract_text` (2 h); Exercises 1–2 (0.6 h); FineWeb guide and paper (1 h).
- **Tue (5.65 h):** Lecture 14 (1.4 h); notes §4–5 (0.5 h); A4 `language_identification`, `mask_pii` and `harmful_content` (3 h); MMDS §3.3–3.4 (0.5 h); Lee et al. skim card (0.25 h).
- **Wed (5.4 h):** A4 `minhash_deduplication`, `exact_deduplication` and `gopher_quality_filters` (2.5 h); Exercises 3–5 (0.9 h); notes §6–10 (0.25 h); DCLM guide and paper (0.75 h); the 🏢 time-box or its free alternative (1 h).
- **Thu (5.6 h):** A4 `quality_classifier` (3 h); Exercises 6–8 (1.3 h); Lecture 12 (1.3 h).
- **Fri (5.35 h):** Exercises 9–10 (0.8 h); both debug drills (0.4 h); the `lecture_14.py` trace (0.9 h); the Smol Playbook section (0.25 h); build Track T: TODOs, `toy-filter`, `toy-train`, `evaluate.py --track toy` (2 h); code reading, part 1 (1 h).
- **Sat (6.5 h):** build Track R: download 8 WET files, A4 `filter_data`, `inspect_filtered_data` and `tokenize_data` for both arms, then start the six runs (4 h); write-up draft while they train (1.5 h); code reading, part 2 (1 h).
- **Sun (6 h):** 📝 **Exam 2, 3 h, closed notes:** [exams/e2/exam.md](../../exams/e2/exam.md). Then the build: `evaluate.py`, fix anything that fails, final write-up (1 h); 🎤 interview drills, system design and the gate questions without notes (2 h).

## ✅ Gate (all required before Week 13)

- [ ] `python check.py weeks/w12` shows ✅
- [ ] CS336 A4: `uv run pytest` passes in your A4 clone, and your `filter_data` removal table and `inspect_filtered_data` examples are in your journal
- [ ] `python weeks/w12/build/evaluate.py` prints `build target: PASS`, logged in your journal with the write-up
- [ ] 📝 Exam 2 taken under exam conditions and self-graded: [exams/e2/exam.md](../../exams/e2/exam.md)
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Prove that MinHash collisions estimate Jaccard similarity, and give the variance of the estimate.
  2. Derive the Bloom filter's optimal number of hashes and its size for $n$ items at false-positive rate $\varepsilon$.
  3. Compute FineWeb's LSH match probability at $s = 0.8$ and its threshold. What changes with 20 bands × 5 rows?
  4. Why compare data at equal tokens and without repetition, and what do 3 seeds per arm buy you?
  5. What does a quality classifier's score estimate, and why does the choice of positives matter so much?
  6. Why did FineWeb's global deduplication across all snapshots not help?

## 🆘 Stuck?

- **MinHash estimates look right, but nothing matches in LSH:** check that bands use contiguous column slices and that each band has its own bucket dictionary, and print $(1/b)^{1/r}$. If it is above 0.95, you swapped bands and rows (notes §5.4).
- **Dedup is not idempotent (a second pass removes more):** your union links a node instead of its root (debug drill D1).
- **Results change between runs, or a saved classifier scores at chance:** something hashes with Python's `hash()` (debug drill D2). Use `hashlib` or another seeded, stable hash.
- **Gopher signals above 1 or long poems rejected:** you counted characters under overlapping n-grams more than once. Mark covered word positions instead.
- **`suffix_array` is wrong only on repetitive input** (like "aaaa"): a suffix that runs off the end must sort first. Use −1, not 0, for the missing second rank.
- **The toy audit fails:** read `toy-filter`'s "kept documents by source kind" line. Cipher pages have no stop words, near-duplicates need 5-gram MinHash (not exact hashes), and spam repeats one line.
- **Track R refuses to train ("would repeat data"):** your filtered file has fewer than 8.4M tokens. Loosen the classifier threshold or add WET files. Don't allow repetition.
- **Track R filtered loses to unfiltered:** look at the data before the model (BUILD.md, "If filtered loses").
- **Out of memory on Track R:** the 50,257-way logits dominate. `micro_batch` is fixed at 8 for comparability, so close other apps or use CPU for a smoke test. The reference CPU process peaked at 2.5 GB.
