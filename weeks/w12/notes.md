# Week 12 lecture notes: Data — extraction, filtering and deduplication

These notes are the lesson for the week. Read them alongside CS336 Lectures 13 and 14, before Assignment 4 and the build. Every number in them was checked by running the code blocks; each block is self-contained, so paste it into a Python session to rerun it. Where a number comes from my own calibration runs instead of a paper, I say so.

One question organizes the week: **what should a language model be trained on, and how do you know?** The raw material is the web, and most of it is not worth reading. Navigation menus, cookie banners, keyword spam, product tables, machine-translated filler and a thousand copies of the same terms of service all make it in. The answer is a pipeline: extract the text, identify the language, apply cheap heuristic filters and then a learned quality filter, deduplicate, decontaminate and mix. The proof is an experiment, not an argument: train the same model on the same number of tokens with and without the pipeline, and compare. That experiment is this week's build.

## Learning objectives

By the end of the week you can:

1. Describe Common Crawl's WARC, WAT and WET formats and explain why FineWeb and DCLM re-extract text from WARC instead of using WET.
2. Implement Gopher's repetition signals and FineWeb's three line filters exactly as the papers state them, and name the places where the reference code differs.
3. Derive why a quality classifier's odds estimate a density ratio, and what that implies about choosing positives.
4. Prove that the MinHash collision probability equals Jaccard similarity, derive the LSH S-curve and its threshold, and choose bands and rows for a target.
5. Derive the Bloom filter's optimal number of hashes and its memory for a target false-positive rate.
6. Build exact-substring dedup with a suffix array and an LCP array.
7. Design and run an equal-token data ablation with a valid statistical test.

## 1. From a crawl to a corpus

### 1.1 What Common Crawl gives you

Common Crawl publishes a new crawl every month or two. Each crawl comes in three formats:

- **WARC** files hold the raw HTTP responses: headers plus HTML bytes.
- **WAT** files hold metadata extracted from them, such as links and headers.
- **WET** files hold plain text extracted by Common Crawl's own simple converter.

A4 starts you on one WARC and its WET twin (`look_at_cc`). Read twenty records of each before you write a single filter. The first lesson of data work is that you can't filter what you haven't looked at.

### 1.2 Text extraction

WET text keeps everything visible on the page: menus, footers and link lists, in page order. FineWeb (§3.2) compared trafilatura run on WARC with the WET files, at 28B tokens with only language filtering. The WARC extraction won clearly. DCLM ran the same comparison at its 1B-1x scale (Table 3). Resiliparse scored 24.1 Core, trafilatura 24.5 and WET 20.7, and DCLM chose resiliparse because it is about 8× faster. In A4 `extract_text` you use resiliparse.

Extraction is the one step you can't undo later. Anything the extractor drops is gone, and any boilerplate it keeps you must remove with heuristics.

### 1.3 Ordering a pipeline

Order the stages by cost per document. URL blocklists and language ID cost almost nothing per page, so they run first on billions of pages. Heuristics are cheap string statistics. A fastText classifier is still cheap. MinHash dedup is a global operation, because it compares documents with each other, so it runs on what is left. LLM-based filters, the 2026 trend in §10, run last or are distilled into cheap classifiers. FineWeb runs URL filtering, extraction, language ID, Gopher repetition and quality rules, MinHash, C4's rules and its own rules (`examples/fineweb.py` in datatrove).

## 2. Language identification

fastText's `lid.176` model scores 176 languages from character n-grams of the text. FineWeb keeps a document if its top language is English with probability at least 0.65. A4 uses 0.7 to build its English WET files.

The failure modes are predictable:

- Very short texts.
- Code and tables, which have no language.
- Pages that mix languages (a translated menu around an English article).
- Dialects and low-resource languages that the model confuses with a neighbor.

Language ID is also the first fairness lever. Filters tuned on English don't transfer: FineWeb2 (2025) exists to adapt filtering and deduplication to each language automatically. Report how much each filter removes per language, not just in total.

## 3. Heuristic quality filters

### 3.1 Gopher's quality rules

Gopher (Rae et al. 2021, App. A.1.1) removes a document unless all of these hold:

- It has 50 to 100,000 words.
- The mean word length is between 3 and 10 characters.
- The ratio of symbols (# or ellipsis) to words is at most 0.1.
- At most 90% of lines start with a bullet.
- At most 30% of lines end with an ellipsis.
- At least 80% of words contain an alphabetic character.
- At least two of these eight stop words appear: the, be, to, of, and, that, have, with.

A4 `gopher_quality_filters` asks for four of these: the word count, mean word length, ellipsis lines and alphabetic words. A4 leaves out the stop-word rule. That rule is a cheap second language check, and it is the one that removes the build's cipher pages.

### 3.2 Gopher's repetition signals

Repetition is the strongest single signal of machine-generated junk. Gopher's Table A1 defines 13 signals and a threshold for each:

- the fraction of duplicate lines and of duplicate paragraphs, counted per unit and per character
- the fraction of characters covered by the most frequent 2-, 3- and 4-gram
- the fraction of characters covered by all duplicated 5- to 10-grams

The thresholds fall from 0.20 to 0.10 as n grows. Exercise 6 implements them. The phrase that matters is "taking care not to count characters that occur in overlapping n-grams more than once". In `"la la la la la end"`, the 5-gram windows overlap, so you must count covered positions, not windows times n.

The 10-gram rule is stricter than it looks. Take a document of n distinct 10-word sentences plus one repeated sentence, with words of about equal length. The duplicated 10-grams cover 20 of the 10(n+1) words, a fraction of 2/(n+1). That exceeds the 0.10 threshold whenever n + 1 < 20. So one repeated sentence removes any page shorter than about 19 sentences. The tests check exactly this case: 8 sentences give 2/9 and the page is removed, 24 give 2/25 and it is kept.

```python
def dup_fraction(n):                 # n distinct sentences + one repeat, equal-length words
    return 2 / (n + 1)
assert dup_fraction(8) > 0.10 and dup_fraction(24) < 0.10
assert max(n for n in range(1, 100) if dup_fraction(n) > 0.10) == 18
```

### 3.3 C4's and FineWeb's line rules, and what the code actually does

C4 keeps only lines that end in terminal punctuation, among other rules. FineWeb (§3.5) found that this single rule gives the biggest benchmark gain of the C4 rules, but it removes about 30% of tokens. All the C4 rules except it remove only about 7%, and FineWeb kept those.

FineWeb then searched for its own rules by comparing statistics of data that dedup kept with data it removed (§3.6). That produced three line rules: remove a document if

- the fraction of lines ending in punctuation is ≤ 0.12,
- the fraction of characters in duplicated lines is ≥ 0.1, or
- the fraction of lines shorter than 30 characters is ≥ 0.67.

Together they remove about 22% of tokens and add about 1% to the aggregate score in the 28B-token ablations. Exercise 2 implements the paper's statement.

Read datatrove's `FineWebQualityFilter` and you find five differences:

1. Lines are not stripped before `endswith`.
2. The comparisons are strict (`ratio < 0.12`, `ratio > 0.67`).
3. "Short" means `<= 30` characters.
4. The duplicate-character denominator is the whole text without newlines, and the default threshold is **0.01**, not 0.1.
5. There is a fourth "list ratio" rule: newlines per word > 0.3.

Which one is FineWeb? The released data came from the code. That isn't a criticism: code and paper drift apart in every project. It is a habit to build. When you reproduce a result, read the code that produced it, and write down which version you implemented. The tests in this week grade the paper's version, and the notes tell you where it differs.

## 4. Model-based filtering

### 4.1 What a quality classifier estimates

Train a binary classifier with positives drawn from a "good" distribution $p_+$ and negatives from the raw crawl $p_-$. The class prior is $\pi = n_+/(n_+ + n_-)$. The Bayes-optimal posterior is

$$P(y=1\mid x) = \frac{\pi\, p_+(x)}{\pi\, p_+(x) + (1-\pi)\, p_-(x)}, \qquad \frac{P(y=1\mid x)}{P(y=0\mid x)} = \frac{\pi}{1-\pi}\cdot\frac{p_+(x)}{p_-(x)}.$$

So the classifier's odds are, up to a constant, the density ratio $p_+/p_-$. This is the importance weight that turns crawl samples into samples from the positive distribution. Thresholding the score keeps the crawl documents that look most like the positives. Resampling in proportion to the ratio is DSIR (Xie et al. 2023), which estimates it with hashed n-gram densities instead of a classifier.

Three consequences follow:

1. **The positives define "quality".** Wikipedia-linked pages (A4, GPT-3), OpenHermes 2.5 plus r/ExplainLikeImFive answers (DCLM) and LLM-graded educational pages (FineWeb-Edu) each select a different web.
2. **A hard top-k% cut is a truncated importance weight.** It concentrates on the mode of $p_+$ and loses diversity. DCLM found that the top 10% beat the top 15% and 20% at 7B-1x (Table 5: Core 41.0, 39.8 and 38.7). Keeping a tighter cut needs a bigger pool, or the tokens start repeating.
3. **The classifier learns whatever separates the classes.** If the positives are longer, it rewards length. If they come from one era, it rewards that era's vocabulary.

A 1-D check: with $p_+ = N(1, 1)$ and $p_- = N(0, 1)$ and balanced classes, the log-odds are exactly $x - 1/2$. A logistic regression recovers that.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(0)
x = np.concatenate([rng.normal(1, 1, 200_000), rng.normal(0, 1, 200_000)])[:, None]
y = np.r_[np.ones(200_000), np.zeros(200_000)]
m = LogisticRegression(C=1e6).fit(x, y)
assert abs(m.coef_[0, 0] - 1.0) < 0.02 and abs(m.intercept_[0] + 0.5) < 0.02   # log p+/p- = x - 1/2
```

### 4.2 Classifiers in practice

DCLM compared many filters at 1B-1x (Table 4):

| Filter | Core |
|---|---|
| RefinedWeb reproduction | 27.5 |
| PageRank | 26.1 |
| SemDedup | 27.1 |
| BGE embeddings | 27.2 |
| AskLLM | 28.6 |
| Perplexity | 29.0 |
| Top-k logits | 29.2 |
| **fastText bigram classifier (OH-2.5 + ELI5 positives)** | **30.2** |

The fastText classifier won. It is a bag of hashed n-gram embeddings followed by a linear layer, trained on about 400k documents. Exercise 8 builds one in PyTorch.

The cheapest model won because it runs over 240T tokens, and the positives mattered more than the architecture. A4's `quality_classifier` asks you to build positives from Wikipedia-linked URLs. Filter those too: a page linked from Wikipedia can still be a login wall.

## 5. Deduplication

### 5.1 Why deduplicate

Lee et al. (2021) found a single 61-word English sentence repeated over 60,000 times in C4. They also found that models trained on non-deduplicated data emit memorized text about 10× more often, and that train/test overlap affects over 4% of the validation set of standard datasets. Duplicates waste compute, raise memorization, and leak test data.

Dedup is not always a pure win, though. FineWeb deduplicated all 96 snapshots globally and the result was worse than deduplicating each snapshot separately (§3.4). Global dedup kept about 10% of the oldest snapshot. Those survivors were mostly pages that appeared in no later crawl, and a model trained on them was worse than one trained on the 90% that was removed. Duplicates across dumps are partly a quality signal: good pages persist.

### 5.2 Exact dedup and the Bloom filter

Exact dedup hashes each document, or each line or paragraph, and keeps the first occurrence. A4's `exact_deduplication` removes every line that occurs more than once in the corpus, which strips boilerplate shared across pages. At web scale, the hash set itself is the problem, and a Bloom filter answers "seen before?" with $m$ bits and $k$ hash functions. It has no false negatives and a tunable false-positive rate.

After inserting $n$ items, a given bit is still 0 with probability $(1 - 1/m)^{kn} \approx e^{-kn/m}$. A new item is a false positive when all $k$ of its bits are set:

$$\varepsilon(k) \approx \left(1 - e^{-kn/m}\right)^k.$$

Write $\ln\varepsilon = k \ln(1 - e^{-kn/m})$ and substitute $q = e^{-kn/m}$, so that $k = -(m/n)\ln q$:

$$\ln \varepsilon = -\tfrac{m}{n}\,\ln q\,\ln(1-q).$$

The product $\ln q \ln(1-q)$ is symmetric in $q \leftrightarrow 1-q$ and is maximized at $q = 1/2$, which minimizes $\ln\varepsilon$. So half the bits should be set at the optimum, and

$$k^* = \frac{m}{n}\ln 2, \qquad \varepsilon^* = 2^{-k^*}, \qquad m = -\frac{n \ln \varepsilon}{(\ln 2)^2}, \qquad k^* = -\frac{\ln\varepsilon}{\ln 2}.$$

The last formula is the one DCLM Appendix L uses. Memory is about 9.6 bits per item at 1% false positives, and each factor of 10 lower costs another 4.8 bits.

```python
import math
n, eps = 1000, 0.01
m = math.ceil(-n * math.log(eps) / math.log(2) ** 2); k = round(m / n * math.log(2))
assert (m, k) == (9586, 7)
assert abs((1 - math.exp(-k * n / m)) ** k - 0.01) < 0.0005
bits = lambda e: -math.log(e) / math.log(2) ** 2              # bits per item at rate e
assert abs(bits(0.01) - 9.585) < 0.001 and abs(bits(0.001) - bits(0.01) - 4.79) < 0.01
assert abs(1e10 * bits(0.01) / 8 / 1e9 - 11.98) < 0.01         # 10^10 items at 1%: about 12 GB
```

DCLM computes that a false-positive rate of $10^{-12}$ would need 6.5 TB of RAM at its scale, and argues that 0.01 is enough: a false positive only drops one extra paragraph. Two implementation details matter.

- **Double hashing.** You don't need $k$ independent hashes. Positions $h_1 + i\,h_2 \bmod m$ from one 128-bit digest give the same asymptotic rate (Kirsch and Mitzenmacher), as long as $h_2 \bmod m \ne 0$: otherwise all $k$ positions coincide. Exercise 7 forces $h_2$ odd so it is never 0.
- **Stable hashes.** The hash must give the same value in every process. Python's `hash()` of a string is salted per process. Debug drill D2 shows what happens to a classifier trained on salted features.

### 5.3 MinHash: Jaccard similarity from a sketch

Near-duplicates differ by a date, a name or a reordered menu, so exact hashes miss them. Represent a document by its set $S$ of word 5-grams (shingles) and compare sets with Jaccard similarity, $J(A,B) = |A\cap B|/|A\cup B|$.

**Theorem.** Let $h$ be a random permutation of the shingle universe. Then $\Pr[\min h(A) = \min h(B)] = J(A,B)$.

**Proof.** Consider the element $x^*$ of $A \cup B$ with the smallest $h$-value. Under a random permutation every element of $A\cup B$ is equally likely to be $x^*$. The two minima are equal exactly when $x^* \in A \cap B$: if $x^*$ is in only one set, that set's minimum is $h(x^*)$ while the other's is larger. So the probability is $|A\cap B|/|A\cup B|$. ∎

With $k$ independent hash functions, the fraction of agreeing signature entries is an unbiased estimate of $J$ with variance $J(1-J)/k$. At FineWeb's $k = 112$ and $J = 0.8$, the standard deviation is 0.038.

In practice $h$ is a universal hash $h(x) = (a x + b) \bmod P$, not a true permutation. A 2-universal family is not exactly min-wise independent, so the estimate carries a small bias, but in practice it behaves like a random permutation for this purpose. Exercise 3 uses $P = 2^{31} - 1$ with $x < P$, so the products fit in 64 bits.

```python
import math
assert abs(math.sqrt(0.8 * 0.2 / 112) - 0.0378) < 0.0001
```

### 5.4 LSH: from sketches to candidate pairs

Comparing all pairs of signatures is $O(N^2)$. Split the $k$ signature values into $b$ bands of $r$ rows ($br \le k$), and call two documents candidates if they agree on every row of at least one band. Each band matches with probability $s^r$, so

$$P(s) = 1 - (1 - s^r)^b,$$

an S-curve whose steepest rise is near $t \approx (1/b)^{1/r}$ (MMDS §3.4.2). FineWeb uses $b = 14$ bands of $r = 8$ rows (112 hashes). The threshold is about 0.72, and the match probabilities are 56%, 77%, 92% and 98.8% at $s$ = 0.70, 0.75, 0.80 and 0.85 (Appendix E.1). A pair at $s = 0.5$ still collides 5% of the time. That is why Lee et al. verify candidates with edit similarity, while datatrove doesn't verify at all.

**A notation trap.** Lee et al. write $1 - (1 - s^b)^r$ with $b = 20$ and $r = 450$. In their notation $b$ is the rows per band and $r$ the number of bands, the reverse of MMDS. Their threshold is $(1/450)^{1/20} \approx 0.737$. Plug the same two numbers into the MMDS formula, as CS336's executable lecture 14 does, and you get $(1/20)^{1/450} \approx 0.993$. That is an exact-match detector, not a near-duplicate detector. Always check which letter is the exponent.

```python
import numpy as np
P = lambda s, b, r: 1 - (1 - np.asarray(s) ** r) ** b
assert np.allclose(P([0.7, 0.75, 0.8, 0.85], 14, 8), [0.5645, 0.7716, 0.9235, 0.9884], atol=1e-4)
assert abs((1 / 14) ** (1 / 8) - 0.7190) < 1e-4 and abs(float(P(0.5, 14, 8)) - 0.0533) < 1e-4
assert abs((1 / 450) ** (1 / 20) - 0.7367) < 1e-4 and abs((1 / 20) ** (1 / 450) - 0.9934) < 1e-4
```

To choose $(b, r)$ for a target $t$, minimize the weighted area of false positives below $t$ plus false negatives above it (Exercise 4; this is datasketch's rule).

### 5.5 Clusters and which copy to keep

LSH gives pairs, not groups. If A≈B and B≈C, FineWeb removes all but one of A, B and C even when A and C never collided. That is transitive clustering with union-find. The classic bug, debug drill D1, links node b instead of b's root. That splits b's old cluster, so a second dedup pass finds more duplicates. A correct dedup is idempotent: run it twice and the second pass removes nothing. Which copy survives is a policy choice. Exercise 5 keeps the lowest index, and datatrove keeps whichever root union-by-size leaves.

### 5.6 Exact substrings with suffix arrays

MinHash works on whole documents. A 400-word license block inside otherwise unique pages needs substring dedup. Lee et al.'s ExactSubstr does it in three steps:

1. Concatenate the corpus, with a unique separator between documents.
2. Build the suffix array, the start positions of all suffixes in sorted order, and the LCP array of longest common prefixes between neighbors.
3. Every neighbor pair with LCP ≥ k (50 tokens in the paper) marks a repeated substring in both places.

Exercise 10 builds the suffix array by prefix doubling. Each round sorts by the pair (rank of the first $2^j$ symbols, rank of the next $2^j$), so $\lceil\log_2 n\rceil$ rounds of $O(n\log n)$ sorts suffice. It then computes the LCP array with Kasai's algorithm in $O(n)$. Kasai works because the LCP can drop by at most 1 when you move from suffix $i$ to suffix $i+1$. The separator must be unique per document. With a shared separator, "xyzab" + SEP repeated across two documents looks like a 6-character repeat that exists in neither.

## 6. PII, harmful content and decontamination

A4's `mask_pii` replaces emails, phone numbers and IP addresses with placeholders using regular expressions. Its write-up asks you to find false positives and false negatives, and you will: phone formats vary and version numbers look like IPs. `harmful_content` uses Dolma's NSFW and hate-speech fastText classifiers. Their thresholds trade recall against removing medical and educational text, so audit both errors.

**Decontamination** removes training text that overlaps the evaluation sets. The standard test since GPT-3 is n-gram overlap, with 13-grams as the usual choice. The build reports the fraction of validation 13-grams that occur in each arm's training windows. If the filtered arm's overlap is much higher, part of its gain is memorization or distribution matching, not quality. A4 allows you to use Paloma to build filters but forbids copying it. The build asks you to use only tokens after the scored prefix.

## 7. Mixtures

A corpus has sources, such as web, code, papers, books and languages, of very different sizes $n_i$. **Temperature sampling** draws source $i$ with probability $p_i \propto n_i^{1/\tau}$:

- $\tau = 1$ samples in proportion to size.
- $\tau \to \infty$ samples uniformly.
- Large $\tau$ upsamples small sources, which then repeat for many epochs.

**UniMax** (Chung et al. 2023, Algorithm 1) fixes that directly. It visits sources from smallest to largest, gives each an equal share of the remaining budget, and caps any source at $N$ epochs. For sizes 1, 10 and 100, a budget of 60 and $N = 4$, the small source gets 4 (capped) and the other two split the remaining 56 equally.

```python
import numpy as np
def unimax(sizes, budget, N):
    sizes = np.asarray(sizes, float); alloc = np.zeros_like(sizes); rem = budget
    for i, j in enumerate(np.argsort(sizes, kind="stable")):
        alloc[j] = min(rem / (len(sizes) - i), N * sizes[j]); rem -= alloc[j]
    return alloc
assert np.allclose(unimax([1, 10, 100], 60, 4), [4, 28, 28])
w = np.sqrt([1, 10, 100]); assert np.allclose(w / w.sum(), [0.0706, 0.2233, 0.7061], atol=1e-4)  # tau = 2
```

Mixture search at scale uses small proxy runs and regression. CS336 lecture 14 covers this, including simulated epoching. The principle is the same as in §8: an experiment, at equal tokens.

## 8. Measuring data: the equal-token ablation

FineWeb trained 1.71B-parameter ablation models on 28B tokens for each data variant, with identical architecture and hyperparameters. DCLM fixes five scales, from 412M parameters on 8.2B tokens to 6.9B on 276B tokens, and reports that rankings at small scales correlate with the 7B ranking. The rules that make such a comparison mean something are few and strict:

1. **Equal training tokens.** Comparing a 10%-filtered corpus "trained to convergence" with raw data trained for the same number of steps confounds data with compute.
2. **No hidden repetition.** If the filtered arm must repeat its data to reach the token budget, you are measuring a repetition trade-off, which is a different and legitimate question (DCLM §5 and the 2026 repetition papers).
3. **Same validation set, same model, same schedule.** The only thing that differs is the data.
4. **Seeds.** Seed noise must be measured, not assumed. With 3 seeds per arm, "every filtered run beats every unfiltered run" happens by chance with probability $1/\binom{6}{3} = 0.05$ under the null that labels are exchangeable. That is the exact permutation test the build uses, plus an effect-size rule: the gap must be at least 3 pooled seed standard deviations.

```python
from math import comb
assert comb(6, 3) == 20 and 1 / comb(6, 3) == 0.05
```

One lesson from calibrating the build: small transformers sit on a loss plateau early in training and leave it at a seed-dependent step. My first toy configuration (4 layers, 480 steps) had one unfiltered seed at 1.93 nats/byte against 1.66 and 1.64. The data effect was real, but seed noise swamped it. Training past the plateau (2 layers, 960 steps) brought the seed spread down to about 0.01 against a gap of 0.076. Before you trust a data ablation, make sure every seed has left the plateau.

## 9. Common mistakes (and how to spot them)

- **Salted hashes.** Using Python's `hash()` for shingles, Bloom positions or hashed features. Spot it: results change between processes, and a saved model scores at chance (D2).
- **Linking nodes, not roots, in union-find.** Spot it: a second dedup pass removes more documents (D1).
- **Swapping bands and rows.** Spot it: almost nothing matches, or almost everything does. Compute $(1/b)^{1/r}$ before you run.
- **Counting overlapping n-grams twice.** In Gopher's signals this inflates repetition and removes good pages. Spot it: a fraction above 1, or long poems rejected.
- **Strict versus inclusive thresholds.** These are tiny differences that change which documents survive at scale. Implement the version you can cite.
- **Unequal tokens or repeated data across arms.** Spot it: the filtered arm "wins" with a smaller model budget or after several epochs.
- **A val set drawn from your filter's positives.** Spot it: a huge gain together with high n-gram overlap.

## 10. How this is used in practice in 2026

The heuristic-plus-classifier pipeline of FineWeb and DCLM is the baseline that 2026 papers try to beat. The newest work moves extraction and filtering into language models, then distills them back into cheap classifiers for scale:

- **GC-LLM** ([arXiv:2612.02061](https://arxiv.org/abs/2612.02061), December 2026) replaces extraction and filtering with an LLM that follows a natural-language specification. It then distills the result into a cascade of fastText, a 26M transformer and a 68M BERT, which agrees with the LLM 94.6% of the time.
- **ReScraper** ([arXiv:2609.34287](https://arxiv.org/abs/2609.34287)) uses one 0.6B model to extract and to decide whether to keep, edit, delete or rewrite each page.

The web is also changing under the filters:

- "How Much Is an AI Token Worth?" ([arXiv:2609.40295](https://arxiv.org/abs/2609.40295)) estimates that 27.5% of June 2026 web tokens that survive FineWeb filtering are AI-generated, rising to 31.1% by August.
- Host-level structure carries much of the quality signal. About half of the variance of classifier scores lies between hosts ([arXiv:2610.13321](https://arxiv.org/abs/2610.13321)), and host-graph centrality can drive mixing ([arXiv:2606.11499](https://arxiv.org/abs/2606.11499)).

The engineering lesson of the year is smaller and older. In August 2026, xxhash 4.0 began rejecting `str` inputs and broke every datatrove dedup pipeline on fresh installs until datatrove pinned `xxhash<4`. Hashes are dependencies, too.

---

## Answers

<details id="gate-answers"><summary>✅ Gate answers</summary>

1. **Prove that MinHash collisions estimate Jaccard similarity.** Under a random permutation, the minimum over $A\cup B$ is uniformly any of its elements. The two minima agree exactly when that element lies in $A\cap B$, so $\Pr = |A\cap B|/|A\cup B|$. With $k$ hashes the agreement rate has variance $J(1-J)/k$ (§5.3).
2. **Derive the Bloom filter's optimal $k$ and its size.** $\varepsilon \approx (1-e^{-kn/m})^k$. Minimizing over $k$ gives half the bits set, so $k^* = (m/n)\ln 2$ and $\varepsilon^* = 2^{-k^*}$. Hence $m = -n\ln\varepsilon/(\ln 2)^2$, about 9.6 bits per item at 1% (§5.2).
3. **FineWeb's LSH at $s = 0.8$, and the effect of 20 bands × 5 rows.** $1-(1-0.8^8)^{14} = 0.924$, and the threshold is $(1/14)^{1/8} \approx 0.72$. With 20×5, the threshold is $(1/20)^{1/5} \approx 0.55$: more near-duplicates are caught, and many more false candidates (§5.4).
4. **Why equal tokens, no repetition and 3 seeds?** Equal tokens isolate data from compute. Without repetition you measure data quality, not epoch effects. Three seeds per arm make "all filtered runs below all unfiltered runs" a $p = 0.05$ permutation test, and they measure the seed noise that the effect must exceed (§8).
5. **What does a quality classifier estimate?** Its odds are $\frac{\pi}{1-\pi}\, p_+(x)/p_-(x)$, a density ratio. Thresholding keeps crawl text that resembles the positives, so the positives define "quality", and a hard top-k% cut truncates the importance weights and costs diversity (§4.1).
6. **Why did FineWeb's global dedup not help?** Across 96 snapshots it kept mostly pages that appear in no other crawl, which tended to be lower quality. A model trained on the kept 10% of an old snapshot did worse than one trained on the removed 90%. Per-snapshot dedup matched RefinedWeb (§5.1).

</details>

<details id="code-reading-answers"><summary>🔍 Code-reading answers (datatrove <code>src/datatrove/pipeline/dedup/minhash.py</code> @ 1977fbb, v0.10.1)</summary>

1. **What hash family does `get_signature` use, and is it exactly the universal family?** It draws `a` in [1, p) and `b` in [0, p) with `np.random.RandomState(seed)` (lines 165–168), where p is the Mersenne prime $2^{61}-1$ (line 28). It computes `(shingles * a + b) % _mersenne_prime` (line 182) and takes the per-column minimum (line 187). The shingles are 64-bit hashes, so `shingles * a` overflows uint64 and wraps modulo $2^{64}$ before the mod p. Strictly, this is not the textbook universal family, though it mixes well enough in practice. Exercise 3 keeps $x < P = 2^{31}-1$ so that no product overflows.
2. **Where do 14 × 8 and the 0.72 threshold come from?** `MinhashConfig` defaults to 5-grams, `num_buckets = 14`, `hashes_per_bucket = 8` and seed 1 (lines 41–57). The module docstring (lines 29–35) computes $(1/14)^{1/8} \approx 0.72$ and $P(0.8) = 0.924$.
3. **How does `MinhashDedupBuckets` find candidate pairs without a hash table?** Each worker writes its signatures sorted per bucket. The bucket step merges the sorted files with a heap (`heapq`, lines 455 and 468) and emits a pair whenever two consecutive entries have equal signatures (`last.sig == v.sig`, line 471). Sorting and merging streams from disk, so memory doesn't grow with the corpus. Matches against a prebuilt index use `SENTINEL` as the file id (lines 474–475).
4. **How are clusters formed, and which document survives?** `MinhashDedupCluster` (line 500) runs union-find with path compression (`parent`, lines 537–543) and union by size (`union`, lines 545–558). Note `union_set[root_b] = root_a` at line 556: it links roots, which is the fix for D1. A document is removed if it is not its cluster's root (`if node != p`, line 579). So the survivor is whichever root union-by-size leaves, not the lowest index. Documents in no pair never enter `union_set` and are kept.
5. **Does datatrove verify candidate pairs?** No. Every band collision is treated as a duplicate, with no Jaccard or edit-similarity check. At $s = 0.5$, a pair collides with probability $1-(1-0.5^8)^{14} \approx 5.3\%$. Lee et al. add an edit-similarity check above 0.8, which costs a pass over the candidates.

</details>

<details id="system-design-outline"><summary>🎤 System-design outline: a dedup and filtering pipeline for one Common Crawl dump</summary>

**Prompt.** Turn one Common Crawl dump into an English pretraining corpus within a week on a CPU cluster. Assume about $3\times10^9$ pages; state that assumption and ask. Prove that your pipeline helps.

- **Requirements.** Target language or languages, the token budget the training team needs, the allowed repetition, and a compute and storage budget. Licensing and robots.txt policy, PII handling, and the evaluation suites to decontaminate against.
- **Stages, cheapest first.** URL blocklist, then WARC extraction (resiliparse), then lid.176 (≥ 0.65), then Gopher and FineWeb heuristics, then MinHash within the dump. A fastText quality classifier comes next (positives chosen deliberately, with the keep fraction set by ablation), then PII masking and toxicity, then 13-gram decontamination. Log the removal at every stage.
- **Scale.** Stream the shards; filters are embarrassingly parallel. MinHash: 112 hashes × 8 bytes per document. With $3\times10^9$ documents that is about 2.7 TB of signatures, so use datatrove's sort-and-merge bucket step rather than an in-memory dict, and run union-find on the pairs only. Line or paragraph dedup uses a Bloom filter at 1% (§5.2).
- **Evaluation.** Equal-token ablations at two small scales, with 3 seeds and a permutation test. Check that the ranking holds at the larger scale (DCLM §3.2). Report the overlap with the eval sets.
- **Risks.** Over-filtering dialects or languages (report per-language keep rates), classifier bias toward its positives, global-dedup quality loss (FineWeb §3.4), AI-generated text drift (§10), and hash-library changes (pin versions and test hash stability across processes).

</details>
