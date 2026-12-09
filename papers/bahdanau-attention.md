# Neural Machine Translation by Jointly Learning to Align and Translate

**Dzmitry Bahdanau, KyungHyun Cho and Yoshua Bengio, ICLR 2015** · [arXiv:1409.0473](https://arxiv.org/abs/1409.0473) (v7, May 2016) · Week [w07](../weeks/w07/README.md) · Exercise: `weeks/w07/exercises.py` #5

> **Why it matters:** This is where attention comes from. Instead of squeezing a sentence into one vector, the decoder learns where to look in the source at every step, and the alignment it learns is visible, soft and trained end to end. ICLR named it the runner-up for its 2025 Test of Time award.

## Reading map (~0.75 h)

Section numbers and titles are copied from the paper (it prints them in small capitals). Equations (1)–(6) are numbered in the main text and (7), the annotation, in App. A.2.1; the alignment model of App. A.1.2 is unnumbered, so this guide tags it by section.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Abstract, §1 Introduction | Read | The conjecture: the fixed-length vector is the bottleneck of the basic encoder-decoder |
| §2 Background: Neural Machine Translation, §2.1 RNN Encoder–Decoder | Skim | Eqs. (1)–(3): the Week 6 model, $p(y_t\mid y_{<t}, c)$ with a single context $c$ |
| §3 Learning to Align and Translate, §3.1 Decoder: General Description, Fig. 1 | Read with a pen | Eqs. (4)–(6): a separate context $c_i$ for each target word, the alignment model $a$, and its reading as an expected annotation. Exercise 5 |
| §3.2 Encoder: Bidirectional RNN for Annotating Sequences | Read | Why each annotation $h_j$ concatenates a forward and a backward state |
| §4 Experiment Settings, §4.1 Dataset, §4.2 Models | Skim | WMT '14 English-French, a 30,000-word shortlist per language, RNNencdec vs RNNsearch trained on sentences up to 30 or 50 words, beam search |
| §5 Results, §5.1 Quantitative Results, Table 1, Fig. 2 | Read | BLEU by model, and BLEU against sentence length |
| §5.2 Qualitative Analysis: §5.2.1 Alignment (Fig. 3), §5.2.2 Long Sentences | Read | The alignment matrices, and translations of long sentences |
| §6 Related Work (§6.1, §6.2), §7 Conclusion | Skim | |
| App. A.1.2 Alignment Model | Read | The exact form $v_a^\top\tanh(W_as_{i-1} + U_ah_j)$ and the precomputation trick |
| App. A.2 Detailed Description of the Model (A.2.1–A.2.3), Table 2 | Skim | The gated units, the maxout output layer, the sizes ($n = 1000$, $m = 620$) and the training statistics |
| App. B Training Procedure, App. C Translations of Long Sentences | Skip | |

## The key idea in plain English

The basic encoder-decoder reads a whole sentence, writes one summary vector, and translates from that summary alone: a translator who must close the book before writing a word. Bahdanau, Cho and Bengio keep the book open. The encoder writes one vector per source word (an *annotation*, summarizing that word and its neighbors in both directions). Before producing each target word, the decoder scores every annotation against its current state with a tiny neural network, turns the scores into probabilities, and reads the weighted average. Nothing tells it which source word to look at; it learns that from the translation loss, because every step is differentiable. Its weights turn out to be a good word alignment, including reorderings like *European Economic Area* → *zone économique européenne*.

## Key equations

**The decoder with a per-step context** (§3.1):

$$p(y_i \mid y_1,\dots,y_{i-1}, x) = g(y_{i-1}, s_i, c_i),\qquad s_i = f(s_{i-1}, y_{i-1}, c_i)\tag{4}$$

where $s_i$ is the decoder's hidden state, $g$ the output network and $f$ the recurrent update. Compare eq. (2), where one $c$ serves every step.

**The context is a weighted sum of annotations:**

$$c_i = \sum_{j=1}^{T_x}\alpha_{ij}h_j\tag{5}$$

**The weights are a softmax of alignment scores:**

$$\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^{T_x}\exp(e_{ik})},\qquad e_{ij} = a(s_{i-1}, h_j)\tag{6}$$

**The alignment model** (App. A.1.2, unnumbered):

$$a(s_{i-1}, h_j) = v_a^\top\tanh(W_as_{i-1} + U_ah_j)\tag{A.1.2}$$

with $W_a\in\mathbb{R}^{n'\times n}$, $U_a\in\mathbb{R}^{n'\times2n}$ and $v_a\in\mathbb{R}^{n'}$ ($n = n' = 1000$ in the paper). $h_j = [\overrightarrow{h}_j; \overleftarrow{h}_j] \in \mathbb{R}^{2n}$ concatenates the forward and backward encoder states (§3.2; written out as eq. 7 in App. A.2.1). Because $U_ah_j$ doesn't depend on $i$, you compute it once per sentence.

**Shape walk-through** for one batch: annotations `h` are `(B, Tx, 2n)`; precompute `U_a h` as `(B, Tx, n')`. For decoder state `s` `(B, n)`, `W_a s` is `(B, n')`; broadcast-add to `(B, Tx, n')`, apply tanh, dot with $v_a$ to get scores `(B, Tx)`, mask padding with $-\infty$, softmax over `Tx`, and contract with `h` to get the context `(B, 2n)`. With teacher forcing you can do all $T_y$ decoder steps at once as `(B, Ty, Tx)`, which is Exercise 5.

**Worked example.** Two annotations $h_1 = (1, 0)$, $h_2 = (0, 1)$ and scores $e = (2, 0)$ give $\alpha = (0.8808, 0.1192)$ and $c = (0.8808, 0.1192)$ (Week 7 notes §1).

## What to notice in the results

- **Table 1** (test BLEU on news-test-2014, all sentences / sentences with no unknown words): RNNencdec-50 scores 17.82 / 26.71, RNNsearch-50 scores 26.75 / 34.16, and RNNsearch-50 trained longer scores 28.45 / 36.15, against 33.30 / 35.63 for the phrase-based Moses system. With no unknown words the attention model matches Moses, which also used a 418M-word monolingual corpus.
- **Table 1 again:** RNNsearch-30 (21.50) beats RNNencdec-50 (17.82) even though it was trained only on sentences of up to 30 words.
- **Fig. 2:** the encoder-decoder's BLEU falls as sentences get longer; RNNsearch-50 shows no deterioration even at 50 words or more. That is the bottleneck conjecture, confirmed.
- **Fig. 3:** the alignments are mostly diagonal, with the noun-adjective reorderings between English and French, and soft where a hard alignment would fail (*the man* → *l' homme*: choosing *l'* needs the next word).

## 🏢 Internal pairing

None verified (searched 2026-12-08). Broadcast lists a paper review of this paper and a talk on the history of attention, but neither page offers a transcript or a duration, so neither is included.

## Since then (as of December 2026)

- **Luong, Pham and Manning (2015)**, [*Effective Approaches to Attention-based Neural Machine Translation*](https://arxiv.org/abs/1508.04025), replaced the additive score with multiplicative ones ($s^\top Wh$, $s^\top h$) and compared global with local attention; CS224n's Winter 2025 NMT assignment uses the multiplicative form.
- **Vaswani et al. (2017)**, [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) ([guide](transformer.md)), kept the attention, scaled the dot-product score by $1/\sqrt{d_k}$, and removed the RNN entirely. Its §3.2.1 notes that additive attention beats unscaled dot-product attention for large $d_k$, which motivated the scaling.
- **Subwords** (Sennrich et al. 2015, Week 8) removed the 30,000-word shortlist and its `[UNK]` problem that Table 1 works around.
- **Recognition.** The ICLR 2025 Test of Time award went to Adam, with this paper as runner-up ([announcement](https://blog.iclr.cc/2025/04/14/announcing-the-test-of-time-award-winners-from-iclr-2015/)).
- **The idea outlived the architecture.** Additive attention is rare in 2026 models, but "a softmax over learned scores, then a weighted sum" is in every layer of every LLM, and even in the residual connections of Kimi K3 ([Attention Residuals](https://arxiv.org/abs/2603.15031)).

## Questions

1. What is the fixed-length bottleneck, and which result in the paper is the most direct evidence that attention removes it?
2. Why does the alignment model score $s_{i-1}$, the state *before* emitting $y_i$, rather than $s_i$?
3. The paper calls $c_i$ an "expected annotation". Expected over what distribution?
4. The alignment model runs $T_x\times T_y$ times per sentence pair. What does precomputing $U_ah_j$ save, and what is the remaining cost per decoder step?
5. Why is soft alignment better than hard alignment for translating *the man* into French?

<details><summary>Answers</summary>

1. The basic encoder-decoder must compress the whole source sentence into one vector $c$, whatever its length. Fig. 2 is the direct evidence: RNNencdec's BLEU falls as sentences get longer, while RNNsearch-50 shows no deterioration even at 50 words or more. Table 1's RNNsearch-30 beating RNNencdec-50 points the same way.
2. The context $c_i$ is an input to computing $s_i$ (eq. 4), so $s_i$ doesn't exist yet when you need $c_i$. The decoder decides where to look using what it knows just before emitting the word.
3. Over the alignments: $\alpha_{ij}$ is the probability that target word $y_i$ is aligned to (translated from) source word $x_j$, so $c_i = \sum_j\alpha_{ij}h_j = \mathbb{E}_{j\sim\alpha_i}[h_j]$.
4. $U_ah_j$ is a $n'\times2n$ matrix times a vector for each of the $T_x$ annotations; computed naively it would be repeated at every one of the $T_y$ decoder steps, $T_x T_y$ products in all, and precomputing it leaves $T_x$. Each decoder step still computes $W_as_{i-1}$ once, then $T_x$ additions, tanh's and dot products with $v_a$ of length $n'$, so the scoring costs $O(T_xn')$ per step after that one matrix-vector product.
5. French needs the noun to choose the article: *le*, *la*, *les* or *l'*. A hard alignment maps *the* to one output word and *man* to another, so the article is chosen without seeing *man*. With soft weights the decoder can attend to both *the* and *man* while emitting *l'* (Fig. 3 (d)).

</details>
