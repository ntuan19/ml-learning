# A Neural Probabilistic Language Model

**Yoshua Bengio, Réjean Ducharme, Pascal Vincent and Christian Jauvin, Journal of Machine Learning Research 3, 2003** · [JMLR PDF](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf) (pages 1137–1155; submitted 4/02, published 2/03) · Week [w06](../weeks/w06/README.md) · Exercise: `weeks/w06/exercises.py` #7

> **Why it matters:** This is the first neural language model that worked at the scale of real corpora, and the paper that introduced learned word feature vectors (embeddings) as a by-product of predicting the next word. Every LLM still has its three parts: a lookup table C, a network on top, and a softmax over the vocabulary.

## Reading map (~1 h)

Section numbers and titles are copied from the paper (19 pages). The paper numbers only one equation, (1). Other formulas are cited here by section.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Abstract, §1 Introduction | Read | The curse of dimensionality for word sequences, and how n-grams fight it by gluing together short overlaps |
| §1.1 Fighting the Curse of Dimensionality with Distributed Representations | Read | The core claim: similar words get similar vectors, so one training sentence informs many unseen ones |
| §1.2 Relation to Previous Work | Skim | Class-based n-grams, LSA and earlier neural work |
| §2 A Neural Model, Fig. 1 | Read with a pen | The model, eq. (1), the parameter count and the update rule. Exercise 7 |
| §3 Parallel Implementation (§3.1 Data-Parallel Processing, §3.2 Parameter-Parallel Processing) | Skim | The output units are "where the vast majority of the computation is taking place" (99.7% for their AP News model), so §3.2 splits the |V| output units across the CPUs of a cluster (32 × 2 Athlon CPUs, MPI). The same bottleneck motivates hierarchical softmax and negative sampling |
| §4 Experimental Results, §4.1 N-Gram Models | Read | The Brown and AP News setups, and the strong n-gram baselines (interpolated trigram, Kneser-Ney, class-based) |
| §4.2 Results, Table 1 (Brown), Table 2 (AP News) | Read | The best n-gram's test perplexity is about 24% higher than the network's on Brown and about 8% higher on AP News |
| §5 Extensions and Future Work (§5.1 An Energy Minimization Network, §5.2 Other Future Work) | Skim | §5.2 foresees a tree-structured output (hierarchical softmax), recurrent networks and polysemy |
| §6 Conclusion | Skim | |

## The key idea in plain English

An n-gram model treats "the cat is walking in the bedroom" and "a dog was running in a room" as unrelated strings, so seeing one teaches it nothing about the other. Bengio et al. give every word a learned vector of features, feed the vectors of the previous n − 1 words to a small neural network, and train the vectors and the network together to predict the next word. Because similar words end up with similar vectors, a sentence the model has seen raises the probability of all the sentences that differ from it by similar words. **Analogy:** an n-gram model is a phrase book: it knows exactly the sentences it has seen. The neural model is a learner who knows that "cat" and "dog" play the same role, so one example sentence teaches them a whole family of sentences.

## Key equations

**Next-word probability (§2).** For a context $w_{t-n+1}, \dots, w_{t-1}$, the model outputs a softmax

$$\hat P(w_t \mid w_{t-1}, \dots, w_{t-n+1}) = \frac{e^{y_{w_t}}}{\sum_i e^{y_i}}\tag{§2}$$

**The network (eq. 1).**

$$y = b + Wx + U\tanh(d + Hx)\tag{1}$$

where $x = (C(w_{t-1}), C(w_{t-2}), \dots, C(w_{t-n+1}))$ is the concatenation of the context words' feature vectors, most recent word first; $C$ is the $|V|\times m$ word feature matrix; $H$ ($h \times (n-1)m$) and $d$ ($h$) are the hidden layer's weights and biases; $U$ ($|V| \times h$) the hidden-to-output weights; $W$ ($|V| \times (n-1)m$) optional direct connections from the features to the output (zero when absent); $b$ ($|V|$) the output biases; $m$ the number of features per word and $h$ the number of hidden units.

**Parameter count (§2).**

$$|V|(1 + nm + h) + h(1 + (n-1)m)\tag{§2}$$

dominated by $|V|(nm + h)$: the vocabulary-sized matrices $C$, $W$ and $U$.

**Training (§2).** Maximize the penalized log-likelihood $L = \frac1T\sum_t \log f(w_t, w_{t-1}, \dots, w_{t-n+1}; \theta) + R(\theta)$ by stochastic gradient ascent, $\theta \leftarrow \theta + \varepsilon\,\partial \log \hat P(w_t\mid \dots)/\partial\theta$. Only the rows of $C$ for the words in the current window need an update, which the tests check (`test_nplm_gradient_only_touches_context_rows_of_C`).

**Perplexity (§2).** The reported metric is the geometric average of $1/\hat P(w_t\mid w_1^{t-1})$, which is the exponential of the average negative log-likelihood.

**Shape walk-through (the test configuration).** $|V| = 50$, $n - 1 = 3$ context words, $m = 8$, $h = 16$. A batch of contexts `(B, 3)` becomes `C[context.flip(-1)]` of shape `(B, 3, 8)`, flattened to $x$ of shape `(B, 24)`; the hidden layer is `(B, 16)` and the logits are `(B, 50)`. The count is $50(1 + 4\cdot 8 + 16) + 16(1 + 3\cdot 8) = 2450 + 400 = 2850$, which `test_nplm_parameter_count_matches_the_paper` checks against `model.parameters()`.

## What to notice in the results

- **Table 1, the best rows.** MLP10 ($n = 5$, $h = 100$, $m = 30$, no direct connections, mixed with the trigram) has the lowest validation perplexity (265) and test perplexity 252. The best n-gram, a class-based back-off model with 500 classes, reaches 312, a perplexity 24% higher. The deleted-interpolation trigram (336) is 33% higher.
- **More context helps the network, not the n-grams.** Going from $n = 3$ to $n = 5$ improves the MLPs (MLP7 against MLP5: test 293 against 279) while Kneser-Ney is flat from order 4 to 5 (321 and 321).
- **Hidden units matter.** MLP3 and MLP4 ($h = 0$, only the direct linear path) are much worse than MLP1 and MLP2 ($h = 50$): 310 against 268 test perplexity without mixing.
- **Mixing always helps.** Averaging with the trigram lowers every MLP's perplexity, which the paper reads as the two models making errors in different places.
- **The cost.** On AP News (about 14M training words) they ran only 5 epochs, which took three weeks on 40 CPUs (§4.2). This is the computational wall that word2vec's cheap objectives (the other deep paper this week) were designed to get around.

## 🏢 Internal pairing

None found for this paper (searched Broadcast for the title, "neural probabilistic language model" and "Bengio 2003" on 2026-12-08). The nearest internal material is *MLU NLP1 – Lecture 3* on [Broadcast](https://broadcast.amazon.com/videos/609902) 🏢, a recorded MLU lecture on recurrent neural networks for text (it also covers sentence embeddings); see the 🏢 time-box in this week's README.

## Since then (as of December 2026)

- **Recurrent networks removed the fixed window.** Mikolov et al.'s RNN language model ([Interspeech 2010](https://www.isca-archive.org/interspeech_2010/mikolov10_interspeech.html)) replaced the $n - 1$ word window with a hidden state, as §2 of this paper suggests, and LSTMs made long contexts trainable. This week's Part B build is that model at character level.
- **The output layer got cheaper.** Morin and Bengio's hierarchical softmax (2005, foreseen in §5.2), negative sampling in word2vec (2013) and the adaptive softmax of Grave et al., [*Efficient softmax approximation for GPUs*](https://arxiv.org/abs/1609.04309) (2016), all attack the $|V|\,h$ term. Press and Wolf, [*Using the Output Embedding to Improve Language Models*](https://arxiv.org/abs/1608.05859) (2016), tie $U$ to $C$ and halve the vocabulary-sized parameters.
- **Transformers replaced the window with attention** (Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762), 2017), but the input lookup table and the output softmax are exactly this paper's. In small models the paper's "dominating factor" still dominates: GPT-2 small's token table, 50,257 × 768 = 38.6M parameters, is 31% of its 124.4M (count them from its 12-layer, 768-wide, 1,024-position configuration).
- **N-gram lookups came back as memory.** DeepSeek's Engram, [*Conditional Memory via Scalable Lookup*](https://arxiv.org/abs/2601.07372) (January 2026), adds learned, hashed n-gram embedding tables to a transformer. Magnusson, Smith and Koh, [*The COUNT*](https://arxiv.org/abs/2610.20456) (October 2026), build n-gram input embeddings with no new learned parameters, from precomputed corpus counts that weight the model's own output embeddings of the tokens that usually follow each n-gram. Both join this paper's distributed features to the n-gram statistics it competed against (and, in Table 1, mixed with).

## Questions

1. Compute the number of free parameters of MLP1 in Table 1 ($|V| = 16{,}383$, $n = 5$, $h = 50$, $m = 60$, direct connections). Which term dominates, and what does it say about where to spend parameters?
2. Why does the paper concatenate the context vectors rather than add them? What would be lost with a sum?
3. After one training example, which parameters get a nonzero gradient? Why did this matter for the parallel implementation in §3?
4. Table 1 shows that mixing the network with the trigram always helps. What does that tell you about the two models, and how would you choose the mixing weight properly?
5. Count the multiply-adds of one forward pass of eq. (1) for MLP1. Which part dominates, and how did later work reduce it?

<details><summary>Answers</summary>

1. $16{,}383\,(1 + 5\cdot 60 + 50) + 50\,(1 + 4\cdot 60) = 16{,}383 \cdot 351 + 50\cdot 241 = 5{,}750{,}433 + 12{,}050 = 5{,}762{,}483$. The vocabulary term $|V|(nm + h) = 5{,}734{,}050$ is 99.5% of it: $C$ ($|V| m$), $W$ ($|V|(n-1)m$) and $U$ ($|V| h$). The network that does the "thinking" (the $H$ matrix, 12,000 weights) is tiny. Parameters are cheap to store in lookup tables but each row is trained only when its word appears, which is why rare words get poor vectors.
2. Concatenation keeps the position of each word: $H$ has a separate block of weights for $w_{t-1}$ and for $w_{t-4}$, so "dog bites man" differs from "man bites dog". A sum (as in CBOW) is order-invariant: cheaper and fine for learning word similarity, but a weaker language model. The test `test_nplm_context_order_is_most_recent_first` checks that your $x$ puts $C(w_{t-1})$ first, as the paper does.
3. The output biases $b$ and the weights $U$ and $W$ (all rows, because of the softmax normalization), $H$ and $d$, and only the $n - 1$ rows of $C$ for the words in the window (§2 says so explicitly). In §3.2 the expensive, dense part is the output layer, so they partition the $|V|$ output units, with their rows of $U$, $W$ and $b$, across processors. Each processor computes its share of the outputs and updates their weights. Per example the processors exchange only the softmax normalizer and the gradients on the hidden layer and on $x$, vectors of size $h$ and $(n-1)m$, while every processor repeats the cheap lookup and hidden-layer computation.
4. If the two models made the same errors, averaging could not help much. Since a fixed 0.5 average always helps, they give low probability to observed words in different places: the trigram is sharp on frequent exact contexts, while the network generalizes to unseen combinations. To choose the weight, fit it by maximum likelihood on held-out data (the paper also tries weights conditioned on the context frequency, estimated with EM on the validation set). Never tune it on the test set.
5. Hidden layer: $h \times (n-1)m = 50 \times 240 = 12{,}000$. Output layer: $|V|\times h = 819{,}150$ for $U$ plus $|V|\times(n-1)m = 3{,}931{,}920$ for $W$, so about 4.76 million multiply-adds, 99.7% of them in the $|V|$-sized output, plus the softmax over 16,383 values. Later work cut this with hierarchical softmax ($O(\log|V|)$ per word, word2vec eq. 3), negative sampling (k + 1 outputs), the adaptive softmax (cheap clusters for rare words), dropping the direct connections, and on GPUs by simply batching the output matmul.

</details>
