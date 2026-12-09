# Week 8 notes: tokenizers and the Transformer LM

These notes go with CS336 Assignment 1 (A1), parts 2 and 3: a byte-level BPE tokenizer and the modules of a Transformer LM. A1 says *what* to build and tests it. The notes explain *why* it works and cover what A1 leaves out.

**Honor code.** Nothing here is A1 code or an A1 written answer. Where a derivation overlaps an A1 problem (parameter and FLOP accounting), it is done on a *different* architecture (GPT-2's) so you still have to do the A1 version yourself. Do A1's unicode problems before you read §2, and finish your own `train_bpe` before you read §5.

## 1. What you should be able to do by Sunday

1. Explain UTF-8 at the byte level and write a streaming detokenizer that never prints a broken character.
2. Run BPE by hand on a small corpus, prove that encoding by merge rank equals replaying the merges, and say exactly what the GPT-2 pre-tokenizer and special tokens change.
3. Derive the EM update of the unigram-LM tokenizer and compute BPE-dropout segmentation probabilities.
4. Convert between per-token loss, perplexity and bits per byte, and say which one compares models with different tokenizers.
5. Count the parameters and forward FLOPs of a GPT-style model from its config, and derive GPT-2's 1/√N residual initialization.
6. Build a document mask for packed sequences and explain when position ids must restart.

## 2. Text is bytes: Unicode and UTF-8

A language model reads integers. Unicode assigns every character an integer *code point* (`ord("é") == 233`, `ord("😀") == 128512`), from U+0000 to U+10FFFF. Code points are too many to use as a vocabulary (GPT-2's paper counts over 130,000 base symbols, §2.2), and most are rare. So we encode text as **UTF-8 bytes** and start from 256 symbols.

UTF-8 is a variable-length code. Think of it as an envelope system: the first byte says how many envelopes the letter comes in.

| Code points | Bytes | Byte 1 | Bytes 2–4 |
|---|---|---|---|
| U+0000–U+007F | 1 | `0xxxxxxx` (0x00–0x7F) | — |
| U+0080–U+07FF | 2 | `110xxxxx` (0xC2–0xDF) | `10xxxxxx` (0x80–0xBF) |
| U+0800–U+FFFF | 3 | `1110xxxx` (0xE0–0xEF) | `10xxxxxx` |
| U+10000–U+10FFFF | 4 | `11110xxx` (0xF0–0xF4) | `10xxxxxx` |

Three facts matter for tokenizers:

- **ASCII is one byte**, so English text costs about one byte per character, and the base vocabulary is exactly 256.
- **Continuation bytes are recognizable**: every byte of the form `10xxxxxx` is the middle of a character. A decoder that lands anywhere can find the next character start. This *self-synchronizing* property is what makes streaming decoding possible (Exercise 2).
- **Some bytes never appear**: 0xC0 and 0xC1 could only start "overlong" encodings of ASCII, and 0xF5–0xFF would encode code points above U+10FFFF. They are always errors.

```python
s = "a😀é"
assert list(s.encode("utf-8")) == [0x61, 0xF0, 0x9F, 0x98, 0x80, 0xC3, 0xA9]
assert b"\xf0\x9f".decode("utf-8", errors="replace") == "\ufffd"     # half an emoji is garbage
assert b"\xf0\x9f\x98\x80".decode("utf-8") == "😀"
```

A byte-level BPE token is a byte string, not a string of characters, so a token can end halfway through an emoji. If you decode tokens one at a time you print `U+FFFD` (the replacement character) where the user should see 😀. The fix is to hold back an unfinished character. The rule, which Exercise 2 implements: look at the last byte that is not a continuation byte. If it is a lead byte that promises *k* bytes and fewer than *k* have arrived, wait; otherwise decode everything now. You never hold more than 3 bytes, because a character is at most 4 bytes and the 4th would complete it.

Why is the output identical to decoding the whole stream at once? Every position that holds a lead byte is a boundary for the full decoder too (a lead byte can never be swallowed by the previous character), so cutting there cannot change how the bytes on either side are decoded.

## 3. BPE as Sennrich wrote it

Byte pair encoding began as a compression trick (Gage, 1994): repeatedly replace the most frequent pair of adjacent bytes with a new symbol. Sennrich, Haddow and Birch (2016) used it to fix the open-vocabulary problem in machine translation. Rare words and names become sequences of known subwords instead of `<unk>`. The analogy: a stenographer who invents a shorthand sign for every letter pair she writes often, then for pairs of signs, until she has enough signs.

**The algorithm** (their Algorithm 1). Start with a dictionary of words and frequencies. Write each word as characters plus an end-of-word symbol `</w>`. Repeat *M* times: count every adjacent symbol pair, weighted by word frequency; merge the most frequent pair everywhere it occurs; record the merge.

Worked example, the paper's own dictionary `{low: 5, lower: 2, newest: 6, widest: 3}`. The initial pair counts are:

| pair | count | from |
|---|---|---|
| (e, s), (s, t), (t, `</w>`) | 9 each | newest ×6 + widest ×3 |
| (w, e) | 8 | lower ×2 + newest ×6 |
| (l, o), (o, w) | 7 each | low ×5 + lower ×2 |
| (n, e), (e, w) | 6 each | newest |

Three pairs tie at 9. Ties need a rule, and the rule changes the merge list. The paper's code takes whichever pair its dictionary yields first, which is (e, s). A1, and Exercise 3, break ties by the **lexicographically greatest** pair, which is (t, `</w>`). The first ten merges under each rule:

```
paper's code: es  est  est</w>  lo  low  ne  new  newest</w>  low</w>  wi
greatest pair: t</w>  st</w>  est</w>  ow  low  west</w>  ne  newest</w>  low</w>  wi
```

Different paths, same destination here: after ten merges, both rules segment the four training words identically (`low</w>`, `low e r </w>`, `newest</w>`, `wi d est</w>`). The vocabularies still differ (`new` exists only under the paper's rule), so unseen words can split differently: "newer" becomes `new e r </w>` under one rule and `ne w e r </w>` under the other. Tie-breaking rarely changes compression much, but it changes every merge after the first tie, so it must be specified exactly if two implementations are to agree.

**Applying it to a new word.** Split it into characters plus `</w>` and replay the merges in the order learned. With the ten merges above, "lowest" (never seen) becomes `low | est</w>`: two known subwords. The paper's Figure 1 shows the same idea with four merges on `{low, lowest, newer, wider}`, giving `low | er</w>` for "lower". (Figure 1's merge order does not follow from the tie rule above, so Exercise 3 uses its merges for segmentation only.)

**Why `</w>`?** It makes "est at the end of a word" a different symbol from "est inside a word", so the segmentation can be undone: delete the spaces between symbols and turn `</w>` into a space. GPT-2 does the same job with a leading space: " the" and "the" are different tokens.

**Cost.** Done naively, each merge rescans every word: O(M · N) for N symbols in the corpus. The paper notes the fix in one sentence: index all pairs and update the counts incrementally. Merging (a, b) only changes pairs inside the words that contain (a, b), and only the pairs touching the merged position. That observation is the whole speed story of A1's `train_bpe` (§5).

One implementation detail bites people: a merge must match *whole symbols*. The paper's code stores a word as a space-separated string and uses the regex `(?<!\S)a b(?!\S)`. With plain `str.replace`, merging ("ow", `</w>`) also rewrites "l**ow** `</w>`" inside "low `</w>`" into "low`</w>`", a symbol no merge produced. Debug drill D1 is exactly this bug.

## 4. Byte-level BPE for language models

GPT-2 (Radford et al., 2019, §2.2) made three changes that every modern tokenizer keeps.

**Bytes, not characters.** The base vocabulary is the 256 byte values, so any string can be encoded and nothing is ever unknown. GPT-2's vocabulary is 256 bytes + 50,000 merges + 1 special token = 50,257.

**Pre-tokenization.** Naive byte BPE wastes merges: GPT-2's authors saw it learn `dog.`, `dog!` and `dog?` as separate tokens. So the text is first split into *pre-tokens* with a regex, and merges never cross a pre-token boundary. A1 uses this pattern:

```
'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
```

Read it left to right: English contractions; an optional space plus a run of letters; an optional space plus a run of digits; an optional space plus a run of other symbols; whitespace that is not followed by a non-space; any other whitespace. The fifth branch is the clever one. In "go  home" (two spaces), it matches only the first space, leaving the second to attach to the next word as " home". So a word keeps its usual leading-space token however much whitespace precedes it.

```python
import regex as re   # the third-party `regex` package (the built-in `re` has no \p{L}); run in A1's env: uv run --project <A1> python
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
assert re.findall(PAT, "It's 2026...  Café") == ["It", "'s", " 2026", "...", " ", " Café"]
assert re.findall(PAT, "x\n\n\nTom") == ["x", "\n\n", "\n", "Tom"]
```

The second example matters later: three newlines become the pre-tokens "\n\n" and "\n", because the greedy `\s+` must give back one character for the lookahead to succeed.

**Special tokens.** `<|endoftext|>` separates documents. It must never be split by the regex or merged with its neighbors, and it must never be produced by accident. So the text is split on special tokens *first*, both in training (no pair counts across a document boundary) and in encoding (the special string maps straight to its id). When special tokens overlap (A1 tests `<|endoftext|><|endoftext|>` as one token), match the longest first.

**From training to an encoder.** Training produces an ordered merge list. Each merge creates one new token, and its position in the list is its *rank*. To encode a pre-token, start from its bytes and repeatedly merge the adjacent pair with the lowest rank until no adjacent pair has a rank.

*Claim:* this gives exactly the result of replaying the merge list in order. *Proof sketch:* a token can only take part in merges learned after it was created, so every merge that a new adjacency enables has a higher rank than the merge that created it. Suppose that at some point the lowest-rank pair present is merge *r*. Every merge with rank below *r* is absent now and cannot reappear, because new pairs only have higher ranks than the merge that formed them. So replaying the list would also have reached merge *r* with nothing left to do before it, and it would merge exactly these occurrences. Induct on the steps. (Overlaps like "aaa" with the merge (a, a) are resolved left to right in both procedures.)

## 5. Training BPE at scale

Read this after your own `train_bpe` passes A1's tests.

The structure that makes BPE trainable on gigabytes:

```
file ─► chunks cut at <|endoftext|> ─► (parallel) split on specials, regex pre-tokenize
     ─► Counter{pre-token bytes: count} ─► BPE over the *distinct* pre-tokens, weighted by count
```

The key move is the counter: TinyStories train is 2.2 GB but has few *distinct* pre-tokens, so BPE on the counter is §3's algorithm on a word-frequency table, with byte strings as symbols.

Pre-tokenization touches every byte once; the merge loop touches the distinct pre-tokens thousands of times. Which dominates depends on your code, and A1 asks you to profile it, so measure. Two things decide the merge loop's cost:

1. **Incremental counts.** Keep the pair counts and an index from each pair to the pre-tokens that contain it. After merging (a, b), visit only those pre-tokens: subtract their old pairs, rewrite them, add their new pairs.
2. **Finding the best pair.** A linear scan over all pair counts per merge is simple and, at 10K merges, acceptable. A heap is faster but must handle stale entries (counts that changed after insertion) and A1's tie rule (lexicographically greatest *bytes*, which a min-heap of negated counts does not give you for free).

Chunking must respect document boundaries: cut the file only at `<|endoftext|>`, or a chunk boundary can split a word and create pairs that do not exist.

## 6. Encoding, decoding, streaming and token healing

**Encoding speed.** Text is Zipfian: a few thousand pre-tokens cover most of it. So cache the ids of each pre-token string. On TinyStories valid, the calibration runs for this week's build encoded 3–8 MB/s in one process with such a cache and about 1 MB/s (0.7–1.3) without it (BUILD.md). tiktoken has no cache at all; it checks whether the whole pre-token is itself a token first (code reading, question 1).

**Streaming encode must match full encode.** A1's `encode_iterable` takes an iterator, and iterating a file yields lines. If you encode line by line, every line ends at a string end, and the whitespace branches of the regex behave differently there. A trailing space before a newline, "end. \nTom", pre-tokenizes as " " + "\n" inside the text (the lookahead `(?!\S)` gives back the "\n") but as one " \n" at the end of a line: one token fewer. A run of three newlines, "\n\n\nTom", is "\n\n" + "\n" inside the text (§4) but three separate "\n" lines: one token more. TinyStories valid has 7,825 of the first and 2,628 of the second, and line-by-line encoding comes out 4,673 tokens short (5,461,210 instead of 5,465,883, −0.09%). A1's tiktoken comparison for `encode_iterable` runs on a 3.8 KB fixture with neither pattern, so its tests pass anyway; the build's evaluator does not. Cut the stream only after a special token, or carry the last pre-token over to the next chunk.

**Decoding** concatenates the token bytes and decodes them once with `errors="replace"`. Streaming decoding (generation, a chat UI) is §2's rule, Exercise 2.

**Token healing.** Prompts end at awkward places. Suppose a prompt ends with `http:`. In training, the model saw "://" as one token almost every time, and ":" followed by "//" almost never. Feeding the encoded prompt `[http][:]` asks the model to continue from a position it has rarely seen, and it may not produce `//` at all. Token healing removes the last token and constrains the first generated token to start with the removed bytes, so the model can pick `://` itself (Exercise 5). tiktoken's `_encode_unstable_native` is the general version: it returns the stable prefix plus every token sequence that could replace the unstable tail (code reading, question 5). A November 2026 paper works out how far a prepended string can change a BPE tokenization, and what a streaming tokenizer can safely emit (🆕 in the README).

## 7. Beyond greedy BPE: BPE-dropout and the unigram LM

BPE is deterministic: "unrelated" is always segmented one way. That hides from the model that "un" + "related" and "unrelat" + "ed" mean the same thing. Two fixes expose the model to several segmentations of the same text.

### 7.1 BPE-dropout

Provilkov, Emelianenko and Voita (2020) keep the merge table and change only encoding: at every merge step, each candidate merge occurrence is dropped independently with probability *p* (their footnote 1: the two (e, r) in "merger" get separate coin flips); the best surviving candidate is applied, one occurrence per step; if none survive, segmentation stops. With *p* = 0 this is BPE; with *p* = 1 it returns single characters (bytes here). They train with *p* = 0.1 (0.6 for Chinese and Japanese) and test with *p* = 0.

Worked example: "abc" with merges (a, b) rank 0 and (b, c) rank 1, *p* = 0.3. In step 1 both pairs are candidates.

- (a, b) survives (0.7): it wins on rank, giving `ab c`. No merge applies to (ab, c), so stop. P = 0.7.
- (a, b) dropped and (b, c) survives (0.3 × 0.7): `a bc`. P = 0.21.
- Both dropped (0.3 × 0.3): stop at once with `a b c`. P = 0.09.

The last case is why "stop when nothing survives" matters: an implementation that redraws until something survives never returns `a b c`. Exercise 4's statistical tests catch exactly that, and also one coin per merge *type* instead of per occurrence, or merging every occurrence of the winner at once: on "abab" with the single merge (a, b) and *p* = 0.5, the correct procedure gives `ab ab` with probability 0.375 = 0.75 × 0.5, one coin per type gives 0.5 × 0.5 = 0.25, and merging every occurrence of the winner gives 0.75.

### 7.2 The unigram language-model tokenizer

Kudo (2018) replaces merge rules with a probabilistic model. Each piece *u* in the vocabulary has a probability p(*u*), and a segmentation **x** = (x₁, …, x_M) of a string X has probability

$$P(\mathbf{x}) = \prod_{i=1}^{M} p(x_i), \qquad \sum_{u \in V} p(u) = 1 \tag{Kudo eq. 6}$$

**Encoding = Viterbi** (eq. 7): **x**\* = argmax over segmentations S(X). Dynamic programming over end positions: best[*j*] = max over pieces X[*i*:*j*] in V of best[*i*] + log p(X[*i*:*j*]). Each end position looks back at most L characters, the longest piece, so the cost is O(|X| · L) (Exercise 8). Worked example: pieces a, b, c, ab, bc with probabilities 0.1, 0.1, 0.3, 0.3, 0.2. For "abc": `ab|c` = 0.09, `a|bc` = 0.02, `a|b|c` = 0.003. Viterbi picks `ab|c`.

**Training = EM on the marginal likelihood.** For a corpus D, maximize

$$L = \sum_{s=1}^{|D|} \log P(X^{(s)}) = \sum_{s} \log \sum_{\mathbf{x} \in S(X^{(s)})} P(\mathbf{x})$$

The segmentation is a hidden variable, so EM applies. Derivation:

- **E-step.** With the current p, the posterior of segmentation **x** is P(**x** | X) = P(**x**) / Z(X), Z(X) = Σ P(**x**). The expected count of piece *u* is c_u = Σ_s Σ_**x** P(**x** | X⁽ˢ⁾) · #(*u* in **x**).
- **M-step.** Maximize Σ_u c_u log p(*u*) subject to Σ p = 1. The Lagrangian gives p(*u*) = c_u / Σ_v c_v: probabilities proportional to expected counts.
- **Monotonicity.** By Jensen's inequality, the E-step builds a lower bound on L that touches it at the current p, and the M-step maximizes the bound, so L never decreases. Exercise 10 checks that numerically.

The sum over segmentations is exponential, so compute it with **forward–backward** on the lattice of spans. Let α(*j*) be the total probability of all segmentations of X[:*j*] and β(*i*) that of X[*i*:]:

$$\alpha(j) = \sum_{i:\,X[i:j] \in V} \alpha(i)\, p(X[i{:}j]),\quad \beta(i) = \sum_{j:\,X[i:j] \in V} p(X[i{:}j])\, \beta(j),\quad \alpha(0) = \beta(n) = 1$$

Then Z = α(*n*), and the posterior that piece X[*i*:*j*] appears as one segment is α(*i*) p(X[*i*:*j*]) β(*j*) / Z. Sum those over spans to get c_u. Do it in log space with log-sum-exp: a 1,000-character word with p ≈ 10⁻³ per piece has probabilities near 10⁻³⁰⁰⁰, far below float64's 10⁻³⁰⁸.

Worked example, one word "ab" (count 1), pieces a, b, ab, each with p = 1/3. Segmentations: `ab` (1/3) and `a|b` (1/9), so Z = 4/9, with posteriors 3/4 and 1/4. Expected counts: ab 0.75, a 0.25, b 0.25 (total 1.25). New probabilities: ab 0.6, a 0.2, b 0.2. The log-likelihood rises from log(4/9) = −0.811 to log(0.6 + 0.04) = −0.446.

```python
import math
z_old = 1/3 + (1/3) * (1/3)
post_ab = (1/3) / z_old
c = {"ab": post_ab, "a": 1 - post_ab, "b": 1 - post_ab}
p = {u: v / sum(c.values()) for u, v in c.items()}
assert abs(p["ab"] - 0.6) < 1e-12 and abs(p["a"] - 0.2) < 1e-12
assert math.log(p["ab"] + p["a"] * p["b"]) > math.log(z_old)     # EM never decreases L
```

Kudo's full trainer alternates EM with pruning: start from a large seed vocabulary, run EM, drop the pieces whose removal costs the least likelihood (keeping the top η%, "η is 80, for example"), and repeat until the vocabulary is small enough. Single characters are never pruned. *Subword regularization* then samples segmentations from P(**x** | X) during training. SentencePiece implements both BPE and the unigram model on raw text, with whitespace turned into a visible symbol ("▁").

## 8. Measuring tokenizers and language models

Three numbers get confused all the time.

- **Compression** (bytes per token) describes the tokenizer alone. Your 10K TinyStories tokenizer gets about 4.12 on TinyStories valid. A 256-token context therefore holds about 1 KB of story.
- **Loss** (mean nats per token) and **perplexity** (e^loss) describe the model *with its tokenizer*. A tokenizer with longer tokens makes each prediction harder and the per-token loss larger, even for the same model quality.
- **Bits per byte** (BPB) removes the tokenizer. By the chain rule, the sum of per-token losses is −ln p(text). Divide by ln 2 and the number of bytes:

$$\text{BPB} = \frac{\sum_t \text{nll}_t}{\ln 2 \cdot \text{bytes}} = \frac{\text{loss}}{\ln 2 \cdot \text{bytes per token}}$$

Example. Model A: 1.40 nats/token with 4.12 bytes/token. Model B: 0.80 nats/token with 2.30 bytes/token. B's loss looks much better, but A is the better model: 0.490 BPB against 0.502. GPT-2 reports BPB for exactly this reason: on enwik8 its 1.5B model reaches 0.93 bits per byte zero-shot (Table 3), directly comparable with the previous best of 0.99 from a character-level model.

```python
import math
bpb = lambda loss, bytes_per_token: loss / (math.log(2) * bytes_per_token)
assert round(bpb(1.40, 4.12), 3) == 0.490 and round(bpb(0.80, 2.30), 3) == 0.502
```

One subtlety: the model assigns probability to the *canonical* tokenization of the text, but other tokenizations of the same string also get some probability. So −log p(canonical tokens) slightly overestimates −log p(text), and BPB computed this way is an upper bound. It is the standard measurement anyway.

**Vocabulary size** trades compression against parameters and compute. The embedding and output matrices have V·d parameters each, the output softmax costs 2·d·V FLOPs per token, and rare tokens get few gradient updates. Llama 3 grew its vocabulary to 128K tokens (100K from tiktoken plus 28K for other languages) and improved English compression from 3.17 to 3.94 characters per token (Llama 3 paper, §3.2). The BLT paper notes the price: average token size went from 3.7 to 4.4 bytes, and the embedding table grew 4× (BLT §2.4).

## 9. Without a tokenizer: the Byte Latent Transformer

Why not model bytes directly? Sequences become about 4× longer, and attention and per-step compute grow with them. The Byte Latent Transformer (Pagnoni et al., 2024) groups bytes into variable-length *patches* and runs the big model once per patch. A small local encoder turns bytes into patch vectors, a large latent transformer runs over patches, and a small local decoder predicts the bytes. The analogy: a reader who skims predictable stretches and slows down at surprises.

Where should patches end? Where the next byte is hard to predict. A small byte LM gives next-byte distributions p_e(x_i | x_<i), and their entropy

$$H(x_i) = -\sum_{v \in V} p_e(x_i = v \mid x_{<i}) \log p_e(x_i = v \mid x_{<i}) \tag{BLT eq. 1}$$

is high at the start of a word and low in the middle of a name. (The paper prints eq. 1 without the minus sign; entropy is the negative of that sum.) Two rules (§2.3): the **global constraint** starts a patch when H(x_t) > θ_g; the **approximately monotonic constraint** starts one when H(x_t) − H(x_{t−1}) > θ_r, that is, when entropy jumps up. Both decide byte *t* from bytes ≤ *t* only. BLT calls this *incremental patching*, f_p(x_{<i}) = f_p(x)_{<i}, and it is what makes generation possible: you must decide whether a new patch starts before you see the future. BPE is *not* incremental, since appending text can change how a prefix is tokenized. Exercise 6 implements both rules and tests the incremental property.

## 10. The Transformer LM: shapes, parameters and FLOPs

A1's model is a pre-norm decoder in the Llama style: token embedding, *L* blocks of `x + MHA(RMSNorm(x))` (causal, with RoPE) then `x + SwiGLU(RMSNorm(x))`, a final RMSNorm, and an output projection to vocabulary logits, with no biases. Shapes, for batch B, length T, width d, vocabulary V:

```
ids (B, T) ─► embed (B, T, d) ─► L × [ norm ─► attention ─► + ;  norm ─► FFN ─► + ] ─► norm ─► logits (B, T, V)
attention inside: (B, T, d) ─► q, k, v (B, h, T, d/h) ─► scores (B, h, T, T) ─► (B, h, T, d/h) ─► (B, T, d)
```

A note on SwiGLU's width. A GELU MLP with hidden size 4d has 2·d·4d = 8d² weights. SwiGLU has three matrices, so with hidden size d_ff = (8/3)d it has 3·d·(8/3)d = 8d²: the same budget. A1 rounds d_ff to a multiple of 64.

**Counting, the method.** Do it on the GPT-2 architecture of Exercise 7 (learned positions, LayerNorm with bias, a 4d GELU MLP, biases everywhere, tied output), so you can still do A1's version yourself. Per block: `c_attn` 3d² + 3d, attention `c_proj` d² + d, `c_fc` 4d² + 4d, MLP `c_proj` 4d² + d, two LayerNorms 4d. Total 12d² + 13d. With embeddings and the final LayerNorm:

$$N = Vd + Td + L(12d^2 + 13d) + 2d$$

For GPT-2 small (V = 50,257, T = 1,024, d = 768, L = 12) this gives 124,439,808: the "124M" of OpenAI's released checkpoint. The paper's Table 2 says 117M, a miscount that the [gpt-2 repository](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/README.md) later corrected.

**FLOPs.** A matrix product (m × k)(k × n) costs 2mkn FLOPs: one multiply and one add per term. Per block, for a sequence of T tokens: QKV 6Td², the scores QKᵀ 2T²d, the weighted sum of values 2T²d, the output projection 2Td², and the MLP 16Td². The output layer adds 2TdV:

$$C_\text{forward} = L\,(24\,T d^2 + 4\,T^2 d) + 2\,T d V$$

The backward pass costs about twice the forward: for Y = XW you need both ∂L/∂X = (∂L/∂Y)Wᵀ and ∂L/∂W = Xᵀ(∂L/∂Y), each as expensive as the forward product. Hence training ≈ 3× forward ≈ 6 FLOPs per parameter per token: the "6ND" rule you will use in Week 11. (Kaplan et al., 2020, Table 1, count attention as 2·n_layer·n_ctx·d_attn FLOPs per token, half the dense 4·T·d per layer above. Counting only the unmasked, causal half of the score and value products gives the same number.)

Check all of it numerically, on a small config:

```python
import torch
from torch.utils.flop_counter import FlopCounterMode
from mlgrade import load
ex = load("weeks/w08/test_exercises.py")            # your exercises.py (TinyGPT is provided there)
V, T, d, L = 10_000, 256, 512, 4
model = ex.TinyGPT(V, T, d, L, n_head=8)
assert sum(p.numel() for p in model.parameters()) == V*d + T*d + L*(12*d*d + 13*d) + 2*d == 17_861_632
with FlopCounterMode(display=False) as fc, torch.no_grad():
    model(torch.randint(0, V, (1, T)))
assert fc.get_total_flops() == L*(24*T*d*d + 4*T*T*d) + 2*T*d*V == 9_600_761_856
```

At this size, the output layer is 27% of the forward FLOPs and the embedding matrix is 29% of the parameters. Both shares shrink as d and L grow, and the T² term grows with context length.

## 11. Initialization: why GPT-2 scales residual projections by 1/√N

GPT-2 §2.3: "We scale the weights of residual layers at initialization by a factor of 1/√N where N is the number of residual layers." Each block has two residual branches, attention and MLP, so N = 2L. In nanoGPT and in Exercise 7, the two `c_proj` weights get std 0.02/√(2L); everything else gets 0.02.

**Derivation.** The residual stream is a running sum: x_{k+1} = x_k + f_k(x_k), for k = 0, …, N − 1. In a pre-norm block, f_k sees LayerNorm(x_k), whose scale is fixed, so at initialization the branch outputs have a variance σ_f² that does not depend on k or on the size of x_k. They are also uncorrelated with the stream and with each other in expectation, because each branch ends in an independent zero-mean weight matrix. Variances of uncorrelated terms add:

$$\operatorname{Var}(x_N) = \operatorname{Var}(x_0) + N\,\sigma_f^2$$

The stream grows linearly with depth. A branch's output variance is proportional to its last weight's variance (fan-in × σ_w² × the second moment of its input), so scaling that weight's std by 1/√N divides each σ_f² by N, and the sum becomes Var(x₀) + σ_f², independent of depth. That is GPT-2's rule. Without it, the embeddings are drowned by the sum of the branches, and each block's share of the stream shrinks like 1/N.

Numbers for the test configuration (d = 64, L = 24, std = 0.02, T = 32). The embeddings give Var(x₀) = 2 × 0.02² = 8 × 10⁻⁴ (token plus position). The MLP: `c_fc` maps unit-variance LayerNorm outputs to h with Var(h) = 64 × 0.02² = 0.0256, E[GELU(h)²] ≈ 0.0067, and `c_proj` (fan-in 256) gives 256 × 0.02² × 0.0067 ≈ 6.9 × 10⁻⁴ per block. Attention at initialization averages the values almost uniformly over the prefix, which shrinks their variance; it adds about 0.8 × 10⁻⁴. So one block adds about 7.7 × 10⁻⁴, close to Var(x₀) itself. Over 24 blocks, the predicted ratio Var(x_N)/Var(x₀) is about 24× without scaling and 1.48× with it. Five random seeds (8 rows of 32 tokens) measure 27–32× and 1.47–1.53×: the simple estimate gets the linear growth and the fix right. This is the property Exercise 7's last test checks.

## 12. Packed sequences and document masks

TinyStories documents average about 198 tokens with a 10K tokenizer (median 177; 11% are longer than 256). With a 256-token context, padding every story to a multiple of 256 tokens would waste 31% of the compute. So we *pack*: concatenate documents with `<|endoftext|>` between them and cut fixed-length rows. A1's data loader (Week 9) samples random windows from one long array, which is packing.

Packing creates a question: may a token attend to the previous document in its row? With plain causal attention it can. GPT-3 accepted that: its packed sequences "are not masked in any special way", and the end-of-text token tells the model that the context before it is unrelated (GPT-3, Appendix B). Llama 3 uses "an attention mask that prevents self-attention between different documents within the same sequence", reporting limited impact in standard pre-training but importance in continued pre-training on very long sequences (Llama 3, §3.2). BLT's global model uses the same block-causal mask.

The mask: query i may see key j if and only if `doc[i] == doc[j]`, `j ≤ i` and, for sliding-window layers, `i − j < w`. Build it by broadcasting doc ids, (B, T, 1) == (B, 1, T), and AND it with the causal triangle. Padding rows see nothing, so softmax of an all −∞ row is 0/0 = nan. Handle those rows explicitly and give them zero output (Exercise 9). Real kernels never build the T × T matrix. FlashAttention's variable-length interface takes cumulative sequence lengths instead, and PyTorch has FlexAttention block masks and `torch.nn.attention.varlen.varlen_attn`, which since 2.15 can send causal attention to cuDNN (🆕).

**Position ids.** With learned absolute positions (GPT-2), a document that starts at row position 180 would see positions 180, 181, … that it never sees at the start of a real context. So reset positions at each document (Exercise 9's `packed_position_ids`). With RoPE, the attention score between two tokens depends only on their *offset* i − j. Once the mask keeps attention inside a document, offsets are the same whether or not you reset, so the reset changes nothing in attention. It still matters for anything that uses absolute positions.

## 13. Common mistakes

| Symptom | Cause | Where it is drilled |
|---|---|---|
| Symbols in the vocabulary that no merge produced | merging substrings instead of whole symbols | D1 |
| Editing a late token changes early logits; loss on random tokens far below ln V | normalization over the wrong axis (time instead of features) | D2 |
| `U+FFFD` in streamed output | decoding each token separately | Ex. 2 |
| Perplexity "improves" after a tokenizer change | comparing per-token metrics across tokenizers | Ex. 1 |
| `encode_iterable` disagrees with `encode` by ~0.1% | encoding line by line | BUILD.md |
| Merge list differs from the reference after a few hundred merges | ties broken on strings or counts only, not on bytes | A1 tests |
| Pairs across `<|endoftext|>` counted | chunking or splitting that ignores special tokens | A1 tests |
| nan in packed attention | softmax over rows with no allowed key | Ex. 9 |
| Residual variance grows with depth at init | 1/√(2L) missing, or applied to `c_fc` instead of `c_proj` | Ex. 7 |

On D2: a LayerNorm over `dim=1` is right on the (batch, d_model) tensor you unit-test it with and wrong on (batch, T, d_model), where it averages over *time* and leaks the future around the causal mask. On random tokens, where no causal model beats ln 50 = 3.91 nats, the buggy model reaches 0.34–0.40 (d_model 64, 1,500 AdamW steps at batch 64, three seeds; 0.42–0.45 at batch 32), while the fixed one stays at 3.91. The cheap test for every leak of this kind: change token t and assert that the logits before t do not move.

## 14. Practice in 2026

- **Byte-level BPE with a regex pre-tokenizer** is still the default: tiktoken's `cl100k_base` and `o200k_base`, and Llama 3's 128K vocabulary. Newer regexes split digits into groups of at most three (`\p{N}{1,3}`). Training runs in Rust or C++, not Python.
- **Tokenization is a serving cost.** With prefix caching, agentic workloads skip most of the prefill but still tokenize the whole prompt on the CPU; bit-exact GPU tokenizers are now a research topic (🆕).
- **Theory caught up.** 2026 papers bound greedy BPE's approximation ratio, give a linear-time online tokenizer with optimal delay, and bound how far a prepended string ripples through a tokenization (🆕).
- **Multilingual fairness** is measured: bytes per token per language, and the cost of 3-byte scripts under UTF-8 (🆕: a proposal routes them through UTF-16).
- **Tokenizer-free models** are credible: BLT matched a BPE baseline FLOP for FLOP up to 8B parameters, but hierarchical byte models can lose character-level skills that pure byte models keep (🆕).
- **Packing with document masks** is standard, on variable-length attention kernels instead of dense masks.

---

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **Rank encoding = replaying the merges.** Merges created later have higher ranks, and a merge can only become possible through merges of lower rank (its parts must exist first). At each step, the lowest-rank pair present is the next merge in the list that still has an occurrence, because every lower-rank merge has no occurrence left and cannot get one back. So both procedures apply the same merges to the same positions, in the same order (overlaps resolved left to right in both). See §4.
2. **A or B?** BPB_A = 1.40 / (ln 2 × 4.12) = 0.490; BPB_B = 0.80 / (ln 2 × 2.30) = 0.502. A is better. Per-token loss depends on how much text a token carries; BPB divides the total −log₂ p(text) by bytes, which every tokenizer agrees on.
3. **Streaming decoder.** It holds bytes only when the last non-continuation byte is a lead byte (0xC2–0xF4) whose declared length has not arrived. A character has at most 4 bytes, so at most 3 are ever pending. ASCII, complete characters and bytes that can never start or finish a character (stray continuation bytes, 0xC0, 0xC1, 0xF5–0xFF) are emitted at once: holding them could not change the result.
4. **GPT-2 initialization.** The residual stream is a sum of branch outputs whose variances add, so at initialization Var(x_N) = Var(x₀) + Nσ_f², linear in depth. Scaling each residual projection's std by 1/√N divides every σ_f² by N, and the total stays Var(x₀) + σ_f². GPT-2 small has 12 blocks, so N = 24 and the projections get 0.02/√24 ≈ 0.0041.
5. **Packing.** Without a document mask, tokens attend to the previous documents in their row: harmless-ish in short-context pre-training, harmful for long-context training and for evaluation. With learned absolute positions you must also reset position ids at each document; with RoPE and a document mask, scores depend only on within-document offsets, so the reset does not change attention. Padding rows have no allowed key, so softmax gives 0/0 = nan unless you handle them.
6. **Counting.** N = Vd + Td + L(12d² + 13d) + 2d = 5,120,000 + 131,072 + 12,609,536 + 1,024 = 17,861,632 parameters for V = 10,000, T = 256, d = 512, L = 4. Forward FLOPs for one 256-token sequence: L(24Td² + 4T²d) + 2TdV = 6,979,321,856 + 2,621,440,000 ≈ 9.6 GFLOPs, about 37.5 MFLOPs per token. Training costs about 3× that.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (tiktoken `src/lib.rs` at 79dc2c0)</summary>

1. **No cache (lines 245–254, 360–373).** `encode_ordinary` first looks up the whole pre-token in `self.encoder`; only if it is missing does it run `byte_pair_encode`. The comment explains the choice: the reference Python tokenizer had an LRU cache, an early tiktoken did too, but a cache shared between threads needs a lock, and the lock hurt multi-threaded throughput. The vocabulary itself is a perfect cache for the hottest pre-tokens, because frequent words *are* tokens. Your A1 cache also catches frequent pre-tokens that are not single tokens; tiktoken pays BPE for those every time but scales across threads.
2. **Hashing bytes, not pairs (lines 145–147).** The rank of merging two adjacent parts is looked up as the rank of their *concatenated bytes*. For BPE trained the usual way, each token is created by one merge and its id equals that merge's rank, so "rank of the merged token" equals "rank of the merge". It breaks if merge priority is decoupled from token ids (tokens appended or reordered after training), if two different pairs produce the same bytes with different intended priorities, or if you want to forbid a specific merge such as (a, bc) while allowing (ab, c): the byte lookup would allow both.
3. **Two merge paths (lines 174–177, 198–211).** `_byte_pair_merge` keeps a vector of parts and rescans it for the minimum after each merge: O(m·n) for n bytes and m merges, but cache-friendly and fast for short pieces. `byte_pair_encode` uses it for pieces under 100 bytes and switches to `_byte_pair_merge_large`, a binary heap with lazy invalidation (stale entries are skipped when popped), O(m log n), for longer ones. Pre-tokens are usually a few bytes, but adversarial or unusual input (a long run of one character class, base64, minified code) produces pieces thousands of bytes long, where the quadratic loop is a denial-of-service risk. The changelog for v0.13.0 lists this as "Branch byte pair encoding to fix performance on unusual input".
4. **Special tokens (lines 375–442, and `tiktoken/core.py`).** `encode` scans for the next special-token match; matches not in `allowed_special` are skipped and stay ordinary text. Text up to the allowed match is regex-split and BPE-encoded, then the special id is pushed. The Python wrapper adds the safety net: by default `disallowed_special="all"`, so text that merely *contains* `<|endoftext|>` raises `ValueError` instead of silently becoming a control token. That stops user-supplied text from injecting document boundaries or chat-role tokens. A1's tokenizer treats every listed special token as special, which is fine for training data you control and unsafe for user input.
5. **Unstable tokens (lines 483–599).** The tokens of the last regex piece may change when more text arrives ("hel" + "lo" encodes differently from "hello"). `_encode_unstable_native` removes those tokens (plus any all-whitespace tokens just before them, because whitespace splits can move too) and returns the stable prefix and the set of token sequences that could start a continuation: every single token starting with the unstable bytes, plus re-encodings of the unstable bytes joined to each token that could straddle the boundary. Exercise 5 is the single-token part of this: back off one token and allow only tokens that start with its bytes.

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design outline: the tokenizer and packing pipeline for a multilingual 8B pre-training run</summary>

**Prompt.** Design the tokenizer and the data-packing pipeline for pre-training an 8B model on about 15T tokens of web text in 30 languages, plus code and math.

- **Requirements.** Lossless round trip for any bytes; good compression in every target language (set a per-language bytes-per-token floor, not just an English number); code- and math-friendly splits (digits in short groups, whitespace runs for indentation); fast enough that tokenization never limits data loading or time-to-first-token; frozen and versioned, because changing it later means retraining.
- **Data for the tokenizer.** A sample of a few hundred GB, balanced across languages with temperature sampling (raw web data is mostly English), deduplicated, with boilerplate removed. Measure compression on held-out data per language.
- **Model choices.** Byte-level BPE with a regex pre-tokenizer (or unigram via SentencePiece with byte fallback). Vocabulary size from a small sweep: compression gain against embedding parameters (V·d twice if untied) and the output-softmax cost; 128K–256K is typical at 8B. Reserve special tokens (document boundary, chat roles, tool calls, fill-in-the-middle) up front.
- **Training pipeline.** Parallel pre-tokenization in Rust; a deterministic trainer (fixed tie rule) so the merge list is reproducible; publish a checksum. Encode the corpus once into uint32 shards (uint16 is too small above 65,536 tokens), with document boundaries kept.
- **Packing.** Concatenate documents into fixed-length rows, with document masks and position resets, implemented with variable-length attention (cumulative sequence lengths) rather than dense masks. Decide how to split documents longer than the context (truncate or continue in the next row).
- **Evaluation.** Bytes per token and its spread across languages (for example a Gini coefficient); fraction of under-trained ("glitch") tokens; bits per byte of a small proxy model trained with each candidate tokenizer at equal compute; downstream checks on arithmetic and code.
- **Serving.** The same tokenizer build in training and serving; streaming detokenization; token healing or unstable-token handling at prompt boundaries; reject special-token strings in user text by default.
- **Cost.** Tokenizer training and corpus encoding are CPU jobs (hours on a few hundred cores); users are billed per token, so poor compression in a language is a direct price increase there.
- **Risks.** Glitch tokens that appear in the vocabulary but almost never in training; prompt injection through special tokens; cross-lingual unfairness; a tokenizer bug found after training starts, which is very expensive to fix.

</details>
