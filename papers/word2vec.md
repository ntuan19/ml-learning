# Distributed Representations of Words and Phrases and their Compositionality

**Tomas Mikolov, Ilya Sutskever, Kai Chen, Greg Corrado and Jeffrey Dean, NIPS 2013** · [arXiv:1310.4546](https://arxiv.org/abs/1310.4546) (v1, October 2013; [NeurIPS proceedings page](https://papers.nips.cc/paper/5021-distributed-representations-of-words-and-phrases-and-their-compositionality)) · Week [w06](../weeks/w06/README.md) · Exercises: `weeks/w06/exercises.py` #4 (negative sampling, eq. 4), #2 (subsampling, eq. 5), #6 (hierarchical softmax, eq. 3)

> **Why it matters:** This is the paper that made word vectors cheap enough to train on a billion words in hours. Its negative-sampling loss is the ancestor of every contrastive objective you will meet later (InfoNCE, CLIP, embedding models), and its tricks (subsampling, a smoothed noise distribution) are still how lookup tables are trained.

## Reading map (~1 h)

Section numbers and titles are copied from the paper (arXiv v1, 9 pages). Equations are numbered (1)–(6) in the paper, and this guide uses the same numbers.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Abstract, §1 Introduction | Skim | The claims: faster training, better rare-word vectors, phrases, and vector addition that means something |
| §2 The Skip-gram Model | Read | Eq. (1), the objective, and eq. (2), the full softmax whose cost is proportional to the vocabulary size W |
| §2.1 Hierarchical Softmax | Read with a pen | Eq. (3): a word's probability as a product of about log₂ W sigmoids along its path in a Huffman tree. Exercise 6 |
| §2.2 Negative Sampling | Read carefully | Eq. (4) and the unigram^(3/4) noise distribution. Exercise 4, and the bug in debug drill D1 |
| §2.3 Subsampling of Frequent Words | Read | Eq. (5). Exercise 2 |
| Table 1, §3 Empirical Results | Read | NEG beats HS on analogies; subsampling makes training several times faster *and* more accurate |
| Fig. 2 | Study | Country → capital offsets are roughly parallel in the PCA projection |
| §4 Learning Phrases, eq. (6), §4.1 Phrase Skip-Gram Results, Tables 2–4 | Skim | Bigram scores turn "New York Times" into one token. HS with subsampling wins here, unlike in Table 1 |
| §5 Additive Compositionality, Table 5 | Read | Why vec("Russian") + vec("river") lands near "Volga River": sums of log-probabilities act like an AND |
| §6 Comparison to Published Word Representations, Table 6 | Skim | Nearest neighbours of rare words, against older models |
| §7 Conclusion | Skim | |

## The key idea in plain English

You can learn what a word means from the company it keeps, so train a model to predict a word's neighbours and keep the model's internal vectors. The obvious model, a softmax over the whole vocabulary (eq. 2), costs as much as the vocabulary per training pair, which is millions of operations. The paper replaces it with a cheap binary question: "is this pair (center word, context word) real, or did I make it up by drawing a random word?" A logistic regression that answers it well must give real neighbours similar vectors. Two tricks make it fast and good: throw away most occurrences of very frequent words (eq. 5), and draw the fake words from a flattened unigram distribution. **Analogy:** instead of asking a wine taster to rank all 100,000 wines in the cellar for every sip (the softmax), you hand them the real bottle and five random ones and ask which is real (negative sampling). Getting good at that game requires the same knowledge, at a fraction of the cost.

## Key equations

**The skip-gram objective.** Over a corpus $w_1, \dots, w_T$ with a context of radius $c$,

$$\frac{1}{T}\sum_{t=1}^{T}\ \sum_{-c\le j\le c,\ j\ne 0} \log p(w_{t+j}\mid w_t)\tag{1}$$

where $c$ may depend on the center word (word2vec.c draws it uniformly from 1 to the window size, the "dynamic window" of Exercise 3).

**The full softmax** that eq. (1) would need:

$$p(w_O\mid w_I) = \frac{\exp\big({v'_{w_O}}^{\top} v_{w_I}\big)}{\sum_{w=1}^{W}\exp\big({v'_{w}}^{\top} v_{w_I}\big)}\tag{2}$$

where $v_w$ is the "input" vector of word $w$ (the one you keep), $v'_w$ its "output" vector, and $W$ the vocabulary size.

**Hierarchical softmax.** Put the words at the leaves of a binary tree. Let $n(w, j)$ be the $j$-th node on the path from the root to $w$, $L(w)$ the path length, $ch(n)$ an arbitrary fixed child of $n$, and $[\![x]\!] = 1$ if $x$ is true and $-1$ otherwise. Then

$$p(w\mid w_I) = \prod_{j=1}^{L(w)-1}\sigma\Big([\![\, n(w, j+1) = ch(n(w, j))\,]\!]\cdot {v'_{n(w,j)}}^{\top} v_{w_I}\Big)\tag{3}$$

with $\sigma(x) = 1/(1 + e^{-x})$ and one vector $v'_n$ per inner node. Because $\sigma(x) + \sigma(-x) = 1$, the two children of every node split its probability, so the leaves sum to 1. Exercise 6 checks that and uses word2vec.c's convention: bit 0 means "go to the child that gets $\sigma(+x)$".

**Negative sampling (NEG).** Replace each $\log p(w_O\mid w_I)$ term in eq. (1) by

$$\log\sigma\big({v'_{w_O}}^{\top} v_{w_I}\big) + \sum_{i=1}^{k}\mathbb{E}_{w_i\sim P_n(w)}\Big[\log\sigma\big(-{v'_{w_i}}^{\top} v_{w_I}\big)\Big]\tag{4}$$

where $k$ is the number of negative samples (5–20 for small corpora, 2–5 for large ones) and $P_n(w) = U(w)^{3/4}/Z$ is the unigram distribution raised to the 3/4 power (§2.2). Note the minus sign inside the second sigmoid. Exercise 4 is the negative of eq. (4), averaged over a batch, and debug drill D1 is what happens when the sign is lost.

**Subsampling.** Discard each occurrence of word $w_i$ with probability

$$P(w_i) = 1 - \sqrt{\frac{t}{f(w_i)}}\tag{5}$$

where $f(w_i)$ is the word's relative frequency and $t \approx 10^{-5}$. Words rarer than $t$ are never discarded. A word's expected surviving count is $\sqrt{t f}\cdot N$, which still grows with $f$, so the frequency ranking is preserved. (word2vec.c uses a slightly different formula, $(\sqrt{f/t} + 1)\,t/f$ for the keep probability; Exercise 2 uses the paper's.)

**Phrase score** (§4): $\mathrm{score}(w_i, w_j) = \dfrac{\mathrm{count}(w_iw_j) - \delta}{\mathrm{count}(w_i)\times\mathrm{count}(w_j)}$ (6), where $\delta$ stops rare pairs from becoming phrases.

**Worked example (the hand case in the tests).** Take $v = (1, 0)$, the true context $u_{pos} = (2, 0)$ and two negatives $(1, 0)$ and $(0, 3)$, so the scores are 2 for the true pair and 1 and 0 for the negatives. The loss is $-[\log\sigma(2) + \log\sigma(-1) + \log\sigma(0)] = 0.1269 + 1.3133 + 0.6931 = 2.1333$. The negative scored 1 costs the most: the model is penalized for agreeing with a random word.

## What to notice in the results

- **Table 1, top half against bottom half.** With $10^{-5}$ subsampling, NEG-5 trains in 14 minutes instead of 38 and stays at 60% total accuracy (59% without). Hierarchical softmax gains the most from it (47% → 55%). Subsampling is a free win.
- **Table 1, NEG against NCE.** NEG-5 (59%) beats NCE-5 (53%) although NEG is NCE with the noise probabilities dropped. The goal is good vectors, not a normalized language model, so the simpler objective is enough.
- **Table 3 reverses the HS ranking.** On phrases, HS-Huffman with subsampling is best (47% against 42% for NEG-15). Which output layer wins depends on the task: report both, or test both.
- **§5 and Table 5** show that vector addition composes meaning ("Vietnam" + "capital" → "Hanoi"). The explanation in §5 is the right mental model: input vectors live in log-probability space, so adding them multiplies context distributions.

## 🏢 Internal pairing

*Vizier Biweely Knowledge Sharing - Traditional NLP Embeddings CBOW/Word2Vec* (the title's spelling) on [Broadcast](https://broadcast.amazon.com/videos/1715737) 🏢 (about 55 minutes, estimated from the transcript; opened 2026-12-08). An internal team walks from bag-of-words to CBOW and skip-gram, the softmax cost and negative sampling, and discusses using the vectors as model features. No reading-group session on this exact paper was found (searched Broadcast for the title, "word2vec", "skip-gram" and "negative sampling" on 2026-12-08).

## Since then (as of December 2026)

- **What SGNS actually computes.** Levy and Goldberg, [*Neural Word Embedding as Implicit Matrix Factorization*](https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization) (NIPS 2014), show that at its optimum SGNS factorizes the word-context PMI matrix shifted by $\log k$. Levy, Goldberg and Dagan, [*Improving Distributional Similarity with Lessons Learned from Word Embeddings*](https://aclanthology.org/Q15-1016/) (TACL 2015), then show that most of word2vec's edge comes from its "hyperparameters" (the 3/4 smoothing, subsampling, dynamic windows), which transfer to count-based methods. Exercise 1 builds that SPPMI matrix and checks it against the SGNS optimum.
- **Count-based and subword successors.** GloVe (2014, the skim card in this week's README) fits log co-occurrence counts directly. fastText, Bojanowski et al., [*Enriching Word Vectors with Subword Information*](https://arxiv.org/abs/1607.04606) (2016), adds character n-gram vectors so unseen words get vectors.
- **Contextual vectors replaced static ones for most tasks** (ELMo, then BERT, then every LLM), but the input embedding table of each of those models is still a word2vec-style lookup table trained by gradient descent, and negative sampling became the contrastive loss of modern embedding models. Google DeepMind's [*EmbeddingGemma 2*](https://arxiv.org/abs/2610.37364) (October 2026) is one current example: an open multimodal embedding model (a 271M-parameter text backbone, embedding table included, plus vision and audio encoders) trained with a softmax of each true pair against in-batch, hard and same-tower negatives (its eq. 2). That is this paper's "real pair against noise" game, with one softmax in place of $k$ sigmoids.
- **Lookup tables are back at scale.** DeepSeek's Engram, Cheng et al., [*Conditional Memory via Scalable Lookup*](https://arxiv.org/abs/2601.07372) (January 2026), adds hashed n-gram embedding tables to an LLM as a second axis of sparsity next to mixture-of-experts. Qwen's [*On the Design of Qwen3.8-Next Architecture*](https://arxiv.org/abs/2608.30320) (August 2026) gives its Qwen3.8-Flash-Next model 51B parameters of n-gram embedding tables, held in host memory and prefetched, next to a 125B-parameter mixture-of-experts backbone. The training problem is this paper's: most rows are rare and see few updates.

## Questions

1. Why does word2vec keep two vectors per word ($v_w$ and $v'_w$)? What would go wrong with a single table?
2. Starting from the NEG objective summed over a corpus, show that the optimal score ${v'_c}^\top v_w$ for a word-context pair is $\mathrm{PMI}(w, c) - \log k$ (with $P_n$ the unigram distribution).
3. With $t = 10^{-5}$, what fraction of the occurrences of a word with frequency 5% (like "the") does eq. (5) keep? Why does the paper say the formula "preserves the ranking of the frequencies"?
4. In eq. (3), why do the probabilities of all leaves sum to 1, and what does one training step cost for a word at depth 20? Why use a Huffman tree rather than a balanced one?
5. NEG-15 takes 97 minutes against 38 for NEG-5 in Table 1 but gains only 2 points. With subsampling, both gain speed. Which costs scale with $k$, and which with the number of training tokens?

<details><summary>Answers</summary>

1. A word rarely appears in its own context window, so $p(w\mid w)$ should be small. With one table the score of $(w, w)$ would be $v_w^\top v_w = \|v_w\|^2 \ge 0$, so a word would always score itself highly, and similar words could not have dissimilar roles as center and context. Two tables decouple "what I mean" from "what I predict". In practice people keep $v$ (or sometimes $v + v'$).
2. Write $x = {v'_c}^\top v_w$. Summed over the corpus, the terms involving the pair are $\#(w,c)\log\sigma(x) + k\,\#(w)\,P_n(c)\log\sigma(-x)$. Setting the derivative to zero, $\#(w,c)(1 - \sigma(x)) = k\,\#(w)\,P_n(c)\,\sigma(x)$, so $e^{x} = \sigma(x)/(1-\sigma(x)) = \#(w,c)/(k\,\#(w)\,P_n(c))$. With $P_n(c) = \#(c)/D$ that is $x = \log\frac{\#(w,c)\,D}{\#(w)\#(c)} - \log k = \mathrm{PMI}(w,c) - \log k$. With the 3/4 smoothing, $P_n$ becomes $P_{0.75}$ and you get the smoothed PMI of Exercise 1. The test `test_sppmi_is_the_sgns_optimum` finds this optimum by bisection.
3. $\sqrt{10^{-5}/0.05} = 0.014$, so it keeps about 1.4% of the occurrences of "the" and discards 98.6%. The expected surviving count is $N f\sqrt{t/f} = N\sqrt{t f}$, which still increases with $f$: frequent words stay more frequent than rare ones, just much less so (the counts are compressed to their square root).
4. At each inner node the two children receive $\sigma(x)$ and $\sigma(-x)$ of the node's probability, which sum to 1, so by induction from the root the leaf probabilities sum to 1. A step for a word at depth 20 touches 20 inner-node vectors (20 dot products and 20 updates of size $d$) instead of $W$. A Huffman tree minimizes the expected depth $\sum_w f(w)L(w)$, so frequent words, which dominate the training pairs, get the shortest paths and training is fastest on average.
5. Each training pair costs $(k + 1)$ dot products and updates of size $d$, so time grows roughly linearly with $k + 1$ (6 against 16, or 2.7 times, close to 38 → 97 minutes). The number of pairs grows with the number of kept tokens, and subsampling removes most frequent-word tokens, which cuts the pairs (and the time) for every $k$. That is why subsampling speeds both up by a similar factor (38 → 14 and 97 → 36 minutes).

</details>
