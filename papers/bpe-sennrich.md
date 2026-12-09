# Neural Machine Translation of Rare Words with Subword Units

**Rico Sennrich, Barry Haddow and Alexandra Birch, ACL 2016** · [arXiv:1508.07909](https://arxiv.org/abs/1508.07909) (v5, June 2016; [ACL Anthology P16-1162](https://aclanthology.org/P16-1162/)) · Week [w08](../weeks/w08/README.md) · Exercise: `weeks/w08/exercises.py` #3 (`learn_bpe_sennrich`, `segment_sennrich`) and debug drill D1

> **Why it matters:** This is where byte pair encoding became a tokenizer. A 1994 compression trick, run on a word-frequency table, gives a fixed-size vocabulary that can still spell every word. Every GPT, Llama and Qwen tokenizer is this algorithm with bytes instead of characters.

## Reading map (~0.75 h)

Section numbers and titles are copied from the paper (arXiv v5, 11 pages). The paper numbers no equations, so this guide tags its formulas by section. Its one code listing is Algorithm 1 and its toy merge table is Figure 1, both in §3.2.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Abstract | Read | The claim: subword units beat a back-off dictionary by up to 1.1 BLEU (English→German) and 1.3 BLEU (English→Russian) on WMT 15 |
| §1 Introduction | Read | The open-vocabulary problem (NMT vocabularies of 30,000–50,000 words) and the two contributions |
| §2 Neural Machine Translation | Skip | The Bahdanau attention encoder–decoder; you read that paper in Week 7 |
| §3 Subword Translation (opening) | Read | Why subwords should work: named entities, cognates and loanwords, morphologically complex words, each "translatable via smaller units" |
| §3.1 Related Work | Skim | Character models, morpheme segmentation, and why a fixed-size vocabulary of variable-length units is the goal |
| §3.2 Byte Pair Encoding (BPE) | Read with a pen | Algorithm 1 and Figure 1 (Exercise 3), the end-of-word symbol, "we do not consider pairs that cross word boundaries", and joint BPE |
| §4 Evaluation (opening) | Skim | Data (WMT 15) and the systems compared |
| §4.1 Subword statistics, Table 1 | Read | Tokens, types and unknown words for each segmentation of the German training data |
| §4.2 Translation experiments, Tables 2–3 | Skim | BLEU, chrF3 and unigram F1 split into all, rare and OOV words |
| §5 Analysis: §5.1 Unigram accuracy, Figures 2–3 | Skim | F1 by training-set frequency rank: where subwords help |
| §5.2 Manual Analysis, Tables 4–5 | Skim | Compounds and transliterations, segmented and translated |
| §6 Conclusion | Skip | |

## The key idea in plain English

A word-level translation model has a fixed list of words and writes `UNK` for everything else, which is most names, compounds and inflected forms. Characters fix that but make sequences very long. BPE sits in between: start from characters, repeatedly glue together the most frequent adjacent pair, and stop after a chosen number of merges. Frequent words end up as one symbol, rare words as a few known pieces, and no word is ever unknown. **Analogy:** a stenographer who invents a shorthand sign for every letter pair she writes often, then for pairs of signs, until she has as many signs as she can remember. A word she has never heard still comes out as a short string of signs she knows.

## Key equations

**One merge (§3.2).** Each word *w* of the training dictionary, with frequency *f(w)*, is a sequence of symbols, initially its characters plus the end-of-word symbol `</w>`. Let #<sub>(a,b)</sub>(*w*) be the number of times symbol *a* is immediately followed by symbol *b* in *w*. The next merge is

$$(a^\*, b^\*) = \arg\max_{(a,b)} \sum_{w} f(w)\, \#_{(a,b)}(w)\tag{§3.2}$$

and every occurrence of *a\** followed by *b\** is replaced, left to right and without overlap, by the new symbol *a\*b\**. The paper does not specify ties; its code takes the first maximum its dictionary yields. Assignment 1 and Exercise 3 take the lexicographically greatest pair.

**Vocabulary size (§3.2).** With *C* initial symbols and *M* merges,

$$|V| = C + M\tag{§3.2}$$

"the latter is the only hyperparameter of the algorithm". (Some intermediate symbols may no longer occur once longer ones absorb them, and §4.1 drops infrequent units from the network vocabulary, so the vocabulary a network uses is slightly smaller.)

**Applying the merges (§3.2).** To segment any word, seen or unseen, split it into characters plus `</w>` and apply the learned merges in the order they were learned. Week 8 notes §4 prove that "apply the lowest-rank pair until none is left" gives the same result, which is how fast encoders run.

**Worked example** (Algorithm 1's dictionary, {low: 5, lower: 2, newest: 6, widest: 3}). The first pair counts are (e, s), (s, t), (t, `</w>`): 9 each; (w, e): 8; (l, o), (o, w): 7; (n, e), (e, w): 6. Three pairs tie at 9. The paper's code picks (e, s); the greatest-pair rule picks (t, `</w>`). After ten merges both rules segment the four training words the same way, but "newer" becomes `new e r </w>` under the first and `ne w e r </w>` under the second. Run both in notes §3.

**Joint BPE (§3.2).** Learn one merge table on the union of the source and target vocabularies, so that a name is split the same way on both sides. For English–Russian the Cyrillic side is transliterated to Latin (ISO-9) to learn the joint table, and the merges are transliterated back.

## What to notice in the results

- **Table 1** (German training side): no segmentation gives 100 m tokens, 1,750,000 types and 1,079 unknown tokens in newstest2013; characters give 550 m tokens and 3,000 types; BPE gives 112 m tokens, 63,000 types and **0** unknowns. BPE costs only 12% more tokens than words and has no unknowns: that is the whole argument.
- **Table 2** (English→German, newstest2015): the back-off dictionary baseline WDict scores 22.0 BLEU single and 24.2 as an 8-model ensemble; joint BPE (BPE-J90k) scores 22.8 and 24.7. Look at the unigram F1 columns: on *rare* words, F1 rises from 36.8 to 41.8, but on *OOV* words WDict's 36.8 beats BPE-J90k's 33.6, because most OOVs are names that a dictionary simply copies (§5.1 explains the spike).
- **Figures 2–3** plot unigram F1 against training-set frequency rank. Every system gets worse for rarer words. Beyond rank 500,000, outside a 500,000-word vocabulary, the back-off dictionary beats producing `UNK`, and C2-3/500k, a system with the same vocabulary plus character bigrams for unseen words, beats the dictionary. The spike at the far right is OOV names, which the baseline copies.

## 🏢 Internal pairing

None verified (searched Broadcast on 2026-12-08 for the title, BPE and subword units). A talk by co-author Alexandra Birch on neural machine translation at Edinburgh appears in search, but its page has no transcript and no length, so it could not be checked. Week 8's 🏢 section lists the verified internal talks.

## Since then (as of December 2026)

- **Bytes instead of characters:** GPT-2 (2019) ran BPE on UTF-8 bytes with a regex pre-tokenizer that stops merges across letters, digits and punctuation, so the base vocabulary is 256 and nothing is ever unknown. See [papers/gpt2.md](gpt2.md).
- **Probabilistic and stochastic segmentation:** Kudo's unigram LM ([arXiv:1804.10959](https://arxiv.org/abs/1804.10959), 2018) learns piece probabilities by EM and samples segmentations; [SentencePiece](https://arxiv.org/abs/1808.06226) (2018) implements BPE and the unigram model on raw text; [BPE-dropout](https://arxiv.org/abs/1910.13267) (2020) randomly skips merges during training. Exercises 4, 8 and 10.
- **Beyond word boundaries:** [SuperBPE](https://arxiv.org/abs/2503.13423) (2025) first learns subwords, then lifts the whitespace restriction this paper introduced, and encodes text with up to 33% fewer tokens than BPE at a 200K vocabulary.
- **No tokenizer at all:** the [Byte Latent Transformer](https://arxiv.org/abs/2412.09871) (2024) replaces the fixed vocabulary with entropy-based byte patches (Week 8 skim card, Exercise 6).
- **Theory, 2026:** greedy BPE's worst-case approximation ratio is now known exactly for the replacement-count rule, (1 − e⁻²)/2 ≈ 0.432, with the overlapping-count rule real trainers use pinned between 0.3895 and about 0.4041 ([arXiv:2611.08671](https://arxiv.org/abs/2611.08671)); and the "left ripple" paper decides, for any merge table, how far prepending text can change a tokenization ([arXiv:2611.13061](https://arxiv.org/abs/2611.13061)).

## Questions

1. Run the first three merges of Algorithm 1's dictionary under the paper's code and under the greatest-pair rule. Which symbols exist after three merges in each case?
2. §3.2 says the final vocabulary has the initial size plus the number of merges. Why can the number of symbols that actually occur in the segmented corpus be smaller?
3. Why does BPE not count pairs across word boundaries, and what is the cost of that choice? What does GPT-2 do instead?
4. What does joint BPE buy, and what does it cost, compared with two separate merge tables? Why transliterate Russian before learning it?
5. In Table 2, BPE-J90k beats the back-off dictionary on rare-word F1 (41.8 vs 36.8) but loses on OOV F1 (33.6 vs 36.8). Explain both numbers.

<details><summary>Answers</summary>

1. Paper's code: (e, s), then (es, t), then (est, `</w>`), giving `est</w>`, which now ends "newest" and "widest". Greatest-pair rule: (t, `</w>`), then (s, `t</w>`), then (e, `st</w>`), which reaches the same symbol `est</w>` by a different path. The intermediate symbols differ (`es` and `est` against `t</w>` and `st</w>`), and so does every later merge that depends on them.
2. A merge (a, b) can consume every occurrence of *a*, so *a* no longer appears anywhere in the segmented corpus even though it is in the table (in the example, `es` and `est` vanish once `est</w>` exists). The table still needs it, because unseen words may contain *a* without *b*. In practice the paper also drops infrequent units from the network vocabulary (§4.1).
3. For efficiency: the algorithm then runs on the dictionary of distinct words weighted by frequency, not on the running text, and merges stay inside words, which keeps segmentations reversible with `</w>`. The cost is that no token spans two words ("of the" can never be one token). GPT-2 keeps the idea but generalizes the boundary: a regex splits text into pre-tokens (words with their leading space, digit runs, punctuation runs, whitespace), and merges never cross a pre-token boundary. SuperBPE (2025) shows the restriction does cost compression.
4. One table segments a name identically in both languages, so the network can learn to copy or transliterate it piece by piece. It costs compactness: the table must cover both languages, so each side's text gets slightly longer and some units occur only on the other side (0.05% of test tokens, §4.1 footnote). Russian uses a different alphabet, so without transliteration no merge could be shared; ISO-9 maps Cyrillic to Latin, the joint table is learned, and the merges are mapped back.
5. Rare words (in the training data, but beyond a word-level vocabulary) are mostly compounds and inflections that BPE can translate piece by piece, while the dictionary only helps words it happens to contain. OOV words (absent from training) are mostly names; for English→German the best strategy is to copy them, which a back-off dictionary does perfectly through its alignment, while a subword model must reproduce every piece and sometimes mangles one (§5.1).

</details>
