# Language Models are Unsupervised Multitask Learners

**Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei and Ilya Sutskever, OpenAI technical report 2019** · [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (not on arXiv) · [code and weights](https://github.com/openai/gpt-2/tree/9b63575ef42771a015060c964af2c3da4cf7c8ab) · Week [w08](../weeks/w08/README.md) · Exercise: `weeks/w08/exercises.py` #7 (`gpt2_init_`) and #1 (`lm_metrics`, bits per byte)

> **Why it matters:** GPT-2 fixed the recipe that every decoder-only LM still follows: byte-level BPE with a regex pre-tokenizer, pre-norm blocks with a final LayerNorm, depth-scaled initialization, and one model evaluated zero-shot on many tasks. It is also the reference architecture of your Week 8 accounting and Week 9 speed run.

## Reading map (~0.75 h)

Section numbers and titles are copied from the paper (24 pages including the samples appendix). The paper numbers one equation, eq. 1; the other formulas below are tagged by section.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Abstract, Figure 1 | Read | Zero-shot task performance rises steadily with model size, and the largest model "still underfits WebText" |
| §1 Introduction | Skim | The argument: narrow supervised systems generalize poorly; a big enough LM may learn tasks from natural text |
| §2 Approach | Read | Eq. 1, and tasks as conditioning: p(output \| input, task) |
| §2.1 Training Dataset | Read | WebText: outbound Reddit links with at least 3 karma, 45 million links, slightly over 8 million documents and 40 GB after de-duplication, Wikipedia removed |
| §2.2 Input Representation | Read with a pen | Byte-level BPE, why code-point BPE needs over 130,000 base symbols, the `dog. dog! dog?` problem, and the rule against merging across character categories (notes §4) |
| §2.3 Model, Table 2 | Read with a pen | Pre-norm LayerNorm, the extra final LayerNorm, the 1/√N residual initialization (Exercise 7), vocabulary 50,257, context 1,024, batch 512 |
| §3 Experiments; §3.1 Language Modeling, Table 3 | Read | Zero-shot language modeling on 8 benchmarks with invertible de-tokenizers, and bits per byte on enwik8 (Exercise 1) |
| §3.2 Children's Book Test to §3.8 Question Answering | Skim | One paragraph each: LAMBADA, Winograd, CoQA, summarization with "TL;DR:", translation, Natural Questions |
| §4 Generalization vs Memorization, Table 6 | Read | 8-gram Bloom-filter overlap between test sets and WebText: the first contamination analysis of a web-scale LM (Week 22) |
| §5 Related Work, §6 Discussion, §7 Conclusion | Skim | Figure 4: train and test perplexity on WebText both still fall with size |
| §8 Appendix A: Samples | Skip | Generated text |

## The key idea in plain English

Train one large Transformer to predict the next token of a broad, quality-filtered web crawl, and many tasks come along for free, because the web is full of demonstrations of them: "TL;DR:" before a summary, a French phrase followed by its English translation. To make that work on any text, the model must be able to assign a probability to *any* string, which is why it reads bytes through byte-level BPE instead of words with an `<unk>`. **Analogy:** a student who never sat a class but read the whole library. Nobody taught them translation, yet they have seen so many bilingual footnotes that they can do a passable job when you write "in English:" after a French sentence.

## Key equations

**The language model** (§2):

$$p(x) = \prod_{i=1}^{n} p(s_i \mid s_1, \ldots, s_{i-1})\tag{1}$$

where *x* is one example and *s*<sub>1</sub>, …, *s*<sub>n</sub> its symbols (tokens). The paper typesets the factor as p(s<sub>n</sub> | s<sub>1</sub>, …, s<sub>n−1</sub>) under a product over *i*; the index is a typo. Training minimizes −log p(x), the sum of the per-token cross-entropies.

**Byte-level BPE** (§2.2). The base vocabulary is the 256 byte values; 50,000 merges and one special token `<|endoftext|>` give 256 + 50,000 + 1 = 50,257 (§2.3). A pre-tokenizer splits text into letters, digits, punctuation and whitespace runs, with a leading space kept on words, and merges never cross those boundaries (Week 8 notes §4 reads the regex).

**Residual initialization** (§2.3): "We scale the weights of residual layers at initialization by a factor of 1/√N where N is the number of residual layers." With two residual branches per block (attention and MLP) and *L* blocks, N = 2*L*. With GPT-1's base std of 0.02 (GPT-1 §4.1, "Model specifications"),

$$W_\text{proj} \sim \mathcal N\!\left(0,\ \left(\tfrac{0.02}{\sqrt{2L}}\right)^2\right)\tag{§2.3}$$

for the two output projections that write into the residual stream; everything else gets std 0.02. Because the residual stream is a sum of branch outputs whose variances add, this keeps Var(x<sub>N</sub>) from growing linearly with depth (derivation in notes §11). For GPT-2 small, N = 24 and the projections get 0.02/√24 ≈ 0.0041. nanoGPT does exactly this ([`model.py` line 145](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L142-L145)).

**Bits per byte** (§3.1). Results are reported in "the average negative log probability per canonical prediction unit". For byte-level benchmarks such as enwik8:

$$\text{BPB} = -\frac{1}{B \ln 2}\sum_{t} \ln p(x_t \mid x_{<t})\tag{§3.1}$$

with *B* the number of bytes in the test text. The sum is −ln p(text) whatever the tokenizer, which is why BPB compares a BPE model with a character-level one (Exercise 1).

**Parameter count, worked.** For GPT-2's architecture (learned positions, LayerNorm with biases, a 4d GELU MLP, tied output):

$$N = Vd + Td + L(12d^2 + 13d) + 2d$$

For the smallest model (V = 50,257, T = 1,024, d = 768, L = 12) this is 124,439,808. Table 2 says "117M": the [repository README](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/README.md) notes that the original counts were wrong, and the released checkpoint is called 124M.

## What to notice in the results

- **Table 3** (zero-shot, no fine-tuning): the 1542M model sets the state of the art on 7 of 8 language-modeling datasets: LAMBADA perplexity 8.63 against 99.8 and accuracy 63.24% against 59.23%, CBT-CN 93.30% and CBT-NE 89.05%, WikiText-2 18.34, PTB 35.76, enwik8 **0.93 bits per byte** against 0.99, text8 0.98 bits per character against 1.08, WikiText-103 17.48. The one miss is the One Billion Word Benchmark (42.16 against 21.8), whose sentence-level shuffling destroys long-range structure.
- **§3.1:** the invertible de-tokenizers alone are worth 2.5 to 5 perplexity, a reminder of how much a benchmark's own tokenization artifacts cost a model that never saw them.
- **Figure 4:** train and held-out perplexity on WebText fall together with model size; nothing is overfitting yet, which foreshadows the scaling laws of Week 11.
- **Table 6:** the percentage of test-set 8-grams that also occur in WebText train ranges from 0.88% (PTB) to 6.31% (enwik8), mostly *below* each benchmark's overlap with its own training split (for example 13.19% for 1BW). §4 then checks whether overlap inflates scores: on LAMBADA, for example, the average overlap is 1.2%, and GPT-2 does about 2 perplexity better on the examples with more than 15% overlap.

## 🏢 Internal pairing

[Broadcast: *Language Models are Unsupervised Multitask Learners*](https://broadcast.amazon.com/videos/870493) 🏢, a paper presentation in an internal ML reading group: the zero-shot framing, the Reddit-filtered dataset, the pre-norm changes and the memorization analysis. The page shows no duration; the transcript is about 7,600 words, so about 50 minutes. Optional, after you have read §2 yourself (searched and opened 2026-12-08).

## Since then (as of December 2026)

- **Scale and few-shot prompting:** GPT-3 ([arXiv:2005.14165](https://arxiv.org/abs/2005.14165), 2020) kept the architecture, added alternating sparse attention, and trained models up to 175B parameters on 300B tokens (Week 9 skim card).
- **The architecture moved on:** modern decoders keep pre-norm and depth-scaled initialization but swap LayerNorm for RMSNorm, learned positions for RoPE, GELU for SwiGLU, and drop biases: exactly CS336 A1's model and Week 11's topic.
- **The tokenizer recipe stuck:** byte-level BPE with a regex pre-tokenizer is still the default (tiktoken's `cl100k_base` and `o200k_base`, Llama 3's 128K vocabulary); newer regexes split digits into groups of at most three.
- **Reproductions became cheap:** Karpathy's [llm.c reproduction of GPT-2 124M](https://github.com/karpathy/llm.c/discussions/481) (2024) trained it in 90 minutes for about $20, and the modded-nanogpt speed run you meet in Week 9 has since pushed that far lower.
- **Contamination analysis grew up:** §4's n-gram overlap is now a standard section of every model report, and Week 22 covers tests that work without the training data.

## Questions

1. Why does a code-point BPE need a base vocabulary of over 130,000, and what does byte-level BPE give up in exchange for 256?
2. What goes wrong when byte-level BPE runs without pre-tokenization, and how does GPT-2 fix it? Why make an exception for spaces?
3. Derive the 1/√N rule from the variance of a sum. What is N for GPT-2 XL (48 layers), and what std do its projections get?
4. Why can GPT-2 be evaluated on enwik8, PTB and LAMBADA without any change to its tokenizer, and why report bits per byte on enwik8 rather than perplexity?
5. GPT-2 misses the state of the art only on the One Billion Word Benchmark. Give the paper's explanation, and say what Table 6's overlap numbers do and do not show about the other wins.

<details><summary>Answers</summary>

1. Unicode defines well over 100,000 assigned characters, so a base vocabulary that covers every string must include all of them before a single merge, against the 32,000–64,000 tokens typical of BPE (§2.2). Bytes need only 256 symbols and can encode anything, but a non-ASCII character costs 2–4 symbols before merges, and a token can end in the middle of a character, so decoding must handle incomplete UTF-8 (notes §2, Exercise 2).
2. Greedy frequency-based merging spends vocabulary on variants such as `dog.`, `dog!` and `dog?`, wasting slots and model capacity. GPT-2 forbids merges across character categories (letters, digits, punctuation), which in practice is a regex that splits text into pre-tokens. The exception for spaces lets " dog" be a single token, which "significantly improves the compression efficiency while adding only minimal fragmentation of words".
3. The stream after N residual branches is x<sub>N</sub> = x<sub>0</sub> + Σ f<sub>k</sub>. At initialization the branch outputs are zero-mean and uncorrelated with each other and with x<sub>0</sub>, so Var(x<sub>N</sub>) = Var(x<sub>0</sub>) + Nσ<sub>f</sub>², and σ<sub>f</sub>² is proportional to the variance of the branch's last weight matrix. Dividing that weight's std by √N divides each σ<sub>f</sub>² by N, so the sum stays Var(x<sub>0</sub>) + σ<sub>f</sub>² at any depth. GPT-2 XL: N = 96, std 0.02/√96 ≈ 0.0020.
4. The model assigns a probability to any byte string, so it scores each benchmark's raw text, with an invertible de-tokenizer to undo benchmark-specific artifacts, and divides the total log-probability by the benchmark's own canonical units (§3.1). Perplexity per token depends on the tokenizer; bits per byte divides −log₂ p(text), which every tokenizer agrees on, by the byte count, so it compares directly with character-level models (0.93 against the previous 0.99).
5. 1BW is the largest benchmark and shuffles sentences, which "removes all long-range structure" that a WebText model relies on, and it has "some of the most destructive pre-processing" of the benchmarks. Table 6 shows the test sets overlap WebText by only 1–6% of 8-grams, mostly less than they overlap their own training splits, so memorization cannot explain the wins on the whole. It does not prove zero benefit: §4 measures small gains on overlapping examples (about 2 perplexity on LAMBADA examples with high overlap, about 0.5–1.0 F1 on CoQA), and 8-gram overlap misses paraphrases.

</details>
