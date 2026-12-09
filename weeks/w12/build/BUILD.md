# Week 12 build: filtered data beats unfiltered data at equal tokens

**Goal.** Show, with a controlled experiment, that your data pipeline makes a better language model. Train the same model twice on the same number of tokens: once on raw crawl text, once on your filtered text. Then compare validation loss across 3 seeds per arm. This is the experiment behind every result in FineWeb and DCLM ("ablation models trained on equal tokens", FineWeb §3.1; DCLM §3.2–3.5) at laptop scale. It is also the last step of CS336 Assignment 4 (`train_model`), which Stanford runs on 8 B200 GPUs.

**Why it matters.** A data pipeline is a set of guesses: that a line without punctuation is boilerplate, that pages linked from Wikipedia are "good", that 80% Jaccard means "the same page". Inspecting samples tells you whether the filters do what you meant. Only an equal-token training comparison tells you whether that helps. "Equal tokens" is the point: a filter that keeps 10% of the data must still beat raw data when both arms see the same number of training tokens. And the filtered arm must not repeat data to get there.

## Two tracks

| Track | Data | Model and compute | Role |
|---|---|---|---|
| **T, toy crawl** | a synthetic 13,100-page crawl built from TinyStories: clean story pages, boilerplate, exact and near-duplicate copies, SEO keyword pages, a "foreign" letter-substitution cipher, product tables, spam and error pages | byte-level GPT (vocab 256, d 128, 2 layers, context 128), 960 steps × 32 sequences = **3,932,160 bytes per run**, CPU | smoke test of your pipeline and of the whole loop; calibrated here |
| **R, real crawl** | 8 Common Crawl WET files (CC-MAIN-2026-17), English only: the raw text vs your A4 `filter_data` output | GPT-2 tokens (vocab 50,257), d 256, 4 layers, context 256, 1024 steps × 32 sequences = **8,388,608 tokens per run**, MPS or CUDA | the real experiment; validation on Paloma C4-100-domains |

The build target is **`python weeks/w12/build/evaluate.py` prints `build target: PASS`**, which needs both tracks. `--track toy` grades Track T alone.

## Deliverables

1. `weeks/w12/build/starter.py` with its three TODOs done: `toy_pipeline`, `sample_windows` and `ngram_overlap`.
2. `weeks/w12/build/out/runs.jsonl` holding 12 runs: 2 tracks × 2 arms × 3 seeds (0, 1, 2). Also `out/toy/filtered.jsonl`. Both are written by `starter.py`; don't edit them.
3. `weeks/w12/build/out/REPORT.md`, at most 2 pages:
   - **Removal tables.** For each track, how many documents (and, for Track R, how many tokens) each filter step removes. This is A4 `filter_data` (a).
   - **The result.** Validation loss per seed and arm, the gap with its pooled seed standard deviation, and the permutation p-value that evaluate.py prints.
   - **Inspection.** Five kept and five removed Track R documents, each with one sentence on whether the filter's decision was right. This is A4 `inspect_filtered_data`.
   - **Confounds.** The 13-gram overlap of each arm with the validation set. Then answer: how much of your gain could be "matching C4's distribution" rather than "better data"? Paloma's C4 domains are themselves heuristically filtered Common Crawl.
   - **Cost.** Wall-clock time of your filter pipeline and of each training run, and the device you used.

## Targets

`evaluate.py` checks every track for:

- **Seeds and setup.** At least 3 seeds per arm. Every run uses the reference config (one model, LR and step count for both arms). Training tokens are equal across runs within 0.1%. Every window is unique and the data file has enough windows, so nothing repeats. All runs share one validation set, and the two arms train on two different files.
- **Ranking.** Every filtered run beats every unfiltered run. With 3 seeds per arm that is the exact one-sided permutation test at p = 1/C(6,3) = 0.05.
- **Effect size.** The mean gap is at least **3 pooled within-arm seed standard deviations**.
- **Toy only.** The mean gap is at least **0.05 nats/byte**. The audit of `out/toy/filtered.jsonl` must also pass: at most 1% of kept documents come from junk pages, no exact duplicate documents are left, and at most 100 documents are left from the 50 near-duplicate templates.

It also prints the validation n-gram overlap of each arm's training windows (50-byte n-grams for Track T, 13-token n-grams for Track R) as INFO. This number is not graded. Report it.

**Where the toy numbers come from (measured here).** The reference solution (`solutions/weeks/w12/build/starter.py`) was run on 2026-12-08 on CPU with 2 threads, on a shared Mac. It used `TinyStoriesV2-GPT4-valid.txt`, the Week 8 download.

- **The crawl.** 13,100 pages and 12,029,010 bytes. The reference pipeline removed, in order:
  - exact dedup: −2,231 pages
  - near dedup: −2,052
  - line dedup and length: −10
  - language: −1,805
  - quality: −109

  That keeps 6,893 documents and 5,465,948 bytes (45%). The audit found 0.0% junk, 0 exact duplicates and 51 documents left from the near-duplicate templates.
- **The runs.** Validation loss in nats/byte, for seeds 0/1/2:

  | Arm | Seed 0 | Seed 1 | Seed 2 | Mean |
  |---|---|---|---|---|
  | Unfiltered | 1.2860 | 1.2774 | 1.2676 | 1.2770 |
  | Filtered | 1.2064 | 1.1991 | 1.1967 | 1.2007 |

  That is a gap of **0.0763** with a pooled seed sd of 0.0074, so about 10 sd. Each run took 48–72 s, and up to about 120 s while other jobs were running. The 50-byte overlap was 0.0079 for unfiltered and 0.0118 for filtered.
- **Partial pipelines.** These are seed 0 only, so they carry seed noise of about ±0.01:
  - dedup only: 1.2643, a gap of 0.013
  - quality filters only, without dedup: 1.2207, a gap of 0.056

  So the 0.05 floor separates "has quality filters" from "has only dedup". The audit catches "has no dedup": quality-only data leaves 1,501 exact duplicates and 1,541 near-duplicate documents.
- **An earlier config.** A 4-layer model trained for 480 steps (also measured) gave one unfiltered seed at 1.928 against 1.66 and 1.64. That seed escaped the early loss plateau late. The gap then failed the 3-sd rule even though the filtered arm was clearly better. The 2-layer, 960-step config used here trains well past the plateau, so seed noise no longer hides the data effect. If you change the toy config (you shouldn't), check the plateau first.

**Near misses that fail (tested on 2026-12-08).** Each line below is one change to the reference log or data. Every one of them makes evaluate.py print FAIL:

- Only 2 seeds per arm.
- One filtered run trains on 2% more tokens.
- One filtered seed at 1.2700, worse than the best unfiltered run. This also gives p = 0.10.
- A dedup-only gap of 0.015. This fails both the 3-sd rule and the 0.05 floor.
- `windows_available` below `windows_used`: the arm would repeat data.
- The filtered arm uses `d_model` 192.
- Both arms train on the same file.
- One run scored on a different validation set.
- Quality-only data: the audit finds exact and near duplicates.
- Dedup-only data: 20.6% of the kept documents are junk.
- A real-track gap of exactly 2.5 pooled sd, even though every filtered run beats every unfiltered one.
- A real track with no runs.

**Track R is not calibrated.** Its target is only the statistical rule above: every filtered run beats every unfiltered run, by at least 3 seed sd. That rule doesn't depend on a number we would have had to invent. We could not run it here, because this course's authoring rules forbid downloading Common Crawl. We did measure the real config's speed on CPU with 2 threads, using random tokens: **3.4 s per step**. A run is therefore about 58 min, and the 6 runs take about 6 h on CPU (peak memory 2.5 GB). We did not measure MPS.

An estimate, not a measurement: the A1 handout reports about 19k tokens/s on an M4 Max for a model with similar FLOPs per token (see Week 9's BUILD.md). That would put one 8.4M-token run at about 8 min including evaluation, or about 50 min for all six. On an older Mac it could take 2–4 times that. Time 20 steps first.

## Track T: the toy crawl (about 2 h, of which 10 min is compute)

1. `python weeks/w12/build/starter.py toy-data --stories PATH/TinyStoriesV2-GPT4-valid.txt`. This writes `out/toy/raw.jsonl` (the pages, each with a `kind` label), `unfiltered.txt` and `val.txt`. The last 600 stories are the validation set and never enter the crawl. Open `raw.jsonl` and read 20 random pages of each kind before you write a filter. This is A4 `look_at_cc` in miniature.
2. Implement `toy_pipeline` with your Week 12 exercises. The docstring gives an order that passes. Your pipeline sees only the texts, never the labels. Run `starter.py toy-filter`. It prints how many documents each step removed and which source kinds survived.
3. Implement `sample_windows` and `ngram_overlap`, then run `starter.py toy-train`: 6 runs, about 6–10 min on CPU.
4. Run `python weeks/w12/build/evaluate.py --track toy`.

If the audit fails, read the kinds that survived. The cipher pages contain none of the stop words. The near-duplicates differ by one or two words, so 5-gram Jaccard similarity is about 0.9. Spam repeats one line, so its 5-gram set is the same whatever the repeat count, and MinHash catches it before the repetition filter does.

## Track R: real Common Crawl (about 4 h plus training)

Work in your A4 clone (`uv` environment), after A4's tests pass.

1. **Data.**
   - In `cs336_data/wet_files.py`, set `n_files: int = 8`.
   - Implement `is_english`: lid.176 with probability ≥ 0.7, as the assertion message there says.
   - Don't run the full `uv run scripts/download_data.py`. Before it touches a WET file, it downloads and scans all 71 enwiki shards for URLs, which is many GB. Build only the WET files, with the same call its `main` ends with:

     ```bash
     uv run python -c "from cs336_data.wet_files import EnglishWetFiles; print(EnglishWetFiles().load_or_create())"
     ```

     This downloads 8 WET files of CC-MAIN-2026-17 (about 70 MB each) and writes two English-only chunks of 4 files each under `local-shared-data/furu/`.
   - **Wikipedia positives.** The quality classifier needs only a few thousand positive URLs. A4 hard-codes the `20260501` Wikipedia dump, which has been deleted (404 on 2026-12-08). First change both `dump_date = "20260501"` lines in `scripts/download_data.py` to the newest finished dump at [dumps.wikimedia.org/enwiki](https://dumps.wikimedia.org/enwiki/) (`20261101` on 2026-12-08). Then extract the URLs of one shard (repeat with a second shard if you need more):

     ```bash
     uv run python -c "import sys; sys.path.insert(0, 'scripts'); import download_data as d; \
       open('wiki_urls.txt', 'w').write('\n'.join(d.extract_wiki_urls.local('enwiki-20261101-pages-articles-multistream1.xml-p1p41242.bz2')))"
     ```

     Subsample about 4,000 URLs, and fetch them with 8–16 parallel `wget --timeout=5 --warc-file=...` processes (A4 §2.7).
2. **Unfiltered arm.** Take every English WET record's text, one document per line with newlines escaped, as A4's tokenize_data starter code expects. Tokenize it with A4's `tokenize_data` script (GPT-2 tokenizer, `<|endoftext|>` after each document) into `unfiltered.bin`, as flat uint16.
3. **Filtered arm.**
   - Run your A4 `filter_data` pipeline on the same two chunks: langid, Gopher rules, harmful-content and PII handling, your quality classifier, exact line dedup, then MinHash dedup.
   - Tokenize the output the same way into `filtered.bin`.
   - The trainer refuses to run if `filtered.bin` has fewer than 32,768 windows of 256 tokens, about 8.4M tokens. If yours is smaller, loosen the classifier threshold or add WET files. Don't repeat data.
   - Using Paloma to build a classifier is allowed by A4. If you do, use only tokens after the first 2^20, which are the ones scored.
4. **Training.** For each arm and seed 0, 1, 2, run:

   ```bash
   python weeks/w12/build/starter.py train --track real --arm ARM --seed SEED \
       --train-bin ARM.bin --val-bin local-shared-data/tokenized_paloma_c4_100_domains_validation.bin --device mps
   ```

   Run it in `~/ml-env` or the A4 environment; it needs only NumPy and PyTorch.
5. Run `python weeks/w12/build/evaluate.py`.

**If filtered loses.** Look first at what you kept, not at the model:

- Is the filtered file mostly one domain, or one language variety?
- Did line dedup strip the body text out of short pages?
- Does your quality classifier reward length?

Then compare the overlap values. A large gap together with a much larger 13-gram overlap in the filtered arm means your data is closer to the validation text, which is a different claim from "better". Report a loss honestly. A negative result with a clear diagnosis earns more than a lucky pass.

## Grading rubric

| Part | Weight | Full marks |
|---|---|---|
| Correctness | 30% | The three TODOs are right. Track T's audit passes. The A4 tests pass. |
| Target met | 30% | `build target: PASS`. Half marks for `--track toy` PASS plus a diagnosed Track R result. |
| Experiment log | 20% | `runs.jsonl` complete and unedited, removal tables for both tracks, wall-clock times. |
| Write-up | 20% | The inspection examples, the confound analysis (overlap, distribution match), and one change you would make next and why. |

## 🔥 Stretch

- **Attribution on real data.** Add two Track R arms, dedup only and heuristics only, on equal tokens. Which stage buys the gain? Compare your answer with FineWeb §3.4–3.6.
- **Keep fraction.** Keep the top 10%, 20% and 40% by your quality classifier at equal tokens, as in DCLM Table 5. Where is the optimum at 8M tokens, and does repetition (if you allow it) change the answer?
- **ExactSubstr.** Run Exercise 10's `exact_substring_spans` on 20 MB of the filtered text, with `min_len` of about 200 characters (Lee et al. use 50 tokens). Remove the spans and rerun one seed. Does removing repeated spans help beyond MinHash?
- **Scale check.** Repeat Track R at `d_model` 384. Does the gap grow or shrink with model size? DCLM §3.2 relies on rankings transferring across scales.

## Shutdown checklist

This build costs $0. Delete `/tmp/CC-MAIN-*.warc.wet.gz`, the raw WET files that A4's download caches. Keep `out/`.
