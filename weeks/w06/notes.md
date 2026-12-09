# Week 6 lecture notes · Word vectors and RNN language models

These notes are the lesson. Read them with a pen, and run every code block top to bottom in one session: each `assert` checks a claim from the text.

**Notation.** $V$ is the vocabulary (and $|V|$ its size), $d$ the vector dimension, $\sigma(x) = 1/(1+e^{-x})$ the logistic sigmoid. Each word $w$ has an *input* (center) vector $v_w$ and an *output* (context) vector $u_w$; word2vec's paper writes $v'_w$ for $u_w$, and CS224n writes $v_c$ and $u_o$. $\#(w, c)$ counts how often context $c$ appears in a window around word $w$; $\#(w) = \sum_c \#(w, c)$, $\#(c) = \sum_w \#(w,c)$ and $D = \sum_{w,c}\#(w,c)$. Logs are natural unless a unit says otherwise.

## 0. Learning objectives

By the end you can:
1. Derive the gradient of the skip-gram negative-sampling (SGNS) loss and show that its optimum is the shifted PMI matrix, $\mathrm{PMI} - \log k$.
2. Implement word2vec's pieces (pair generation, subsampling, the noise distribution, the SGNS loss, hierarchical softmax) and train skip-gram on 17M tokens to a measured analogy accuracy.
3. Evaluate word vectors with 3CosAdd and 3CosMul, and say what analogy accuracy does and does not measure.
4. Write Bengio et al.'s neural language model from eq. (1), count its parameters, and convert between cross-entropy, bits per character and perplexity.
5. Derive backpropagation through time for a tanh RNN, prove the bound $\lVert\delta_{t-1}\rVert \le \lVert W_{hh}\rVert_2\lVert\delta_t\rVert$, and explain how gradient clipping and the LSTM's additive cell state each address it.
6. Train a character-level LSTM with stateful truncated BPTT to a target validation loss.

## 1. Why vectors: from one-hot to distributed representations

**Intuition.** A one-hot vector gives every word its own axis. "Hotel" and "motel" are then exactly as different as "hotel" and "banana": every pair of distinct words is orthogonal, so the representation knows nothing. A distributed representation puts words in a shared space of a few hundred dimensions, so that similar words can be near each other and a model can generalize from one to the other. The *distributional hypothesis* says where to get the similarity from: "you shall know a word by the company it keeps" (Firth, 1957). **Analogy:** one-hot is a phone book, where names sorted next to each other tell you nothing about the people. A distributed representation is a map, where neighbours really are close.

**Definition.** An embedding is a matrix $E \in \mathbb{R}^{|V|\times d}$; word $i$'s vector is row $i$, which is the same as the one-hot vector $e_i$ times $E$. Looking it up costs nothing, and its gradient touches only the rows that were used. Similarity is the cosine, $\cos(a, b) = a^\top b/(\lVert a\rVert\lVert b\rVert)$.

**Worked example.** One-hot vectors for any two distinct words have cosine 0. With 3-dimensional learned vectors $v_{\text{hotel}} = (0.9, 0.1, 0.2)$, $v_{\text{motel}} = (0.8, 0.2, 0.1)$ and $v_{\text{banana}} = (0.1, 0.9, -0.3)$, the cosine of hotel and motel is about 0.99, while hotel and banana is about 0.14.

```python
import numpy as np
onehot = np.eye(5)
assert onehot[1] @ onehot[3] == 0.0                        # distinct one-hot words are orthogonal
cos = lambda a, b: a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
hotel, motel, banana = np.array([0.9, 0.1, 0.2]), np.array([0.8, 0.2, 0.1]), np.array([0.1, 0.9, -0.3])
assert abs(cos(hotel, motel) - 0.99) < 0.005 and abs(cos(hotel, banana) - 0.14) < 0.005
E = np.random.default_rng(0).normal(size=(5, 3))
assert np.allclose(onehot[2] @ E, E[2])                    # a lookup is a one-hot matmul
```

## 2. Skip-gram with negative sampling

### 2.1 The objective and the training pairs

**Intuition.** Turn raw text into a supervised problem for free: every word predicts the words around it. A model that predicts the neighbours of "Paris" well has to know that "Paris" behaves like "Rome" and "London", so it must put them close together.

**Definition.** For a corpus $w_1, \dots, w_T$ and a radius $c$, skip-gram maximizes $\frac1T\sum_t\sum_{-c\le j\le c,\, j\ne 0}\log p(w_{t+j}\mid w_t)$ (word2vec paper, eq. 1). The training data is the list of (center, context) pairs. word2vec.c draws the radius per position uniformly from $1..c$ (the *dynamic window*). A context word at distance $j$ is therefore used with probability $(c - j + 1)/c$, so near words count more. Exercise 3 builds the pairs without a Python loop over positions.

**Worked example.** For the stream (10, 11, 12, 13) and window 1, the pairs are (10, 11), (11, 10), (11, 12), (12, 11), (12, 13), (13, 12): 6 pairs, because the edge words have one neighbour each. With a fixed window $c$, a stream of $N \ge 2c + 1$ tokens has $2cN - c(c+1)$ pairs, and with the dynamic window about $(c + 1)N$ on average.

```python
def pairs(ids, window):
    return [(ids[i], ids[j]) for i in range(len(ids)) for j in range(len(ids)) if 1 <= abs(i - j) <= window]
assert pairs([10, 11, 12, 13], 1) == [(10, 11), (11, 10), (11, 12), (12, 11), (12, 13), (13, 12)]
N, c = 50, 3
assert len(pairs(list(range(N)), c)) == 2 * c * N - c * (c + 1)
```

The naive model is a softmax over the vocabulary, $p(o\mid c) = \exp(u_o^\top v_c)/\sum_{w\in V}\exp(u_w^\top v_c)$ (eq. 2). Its loss for one pair is $-\log p(o\mid c)$, the cross-entropy with a one-hot target, and its gradient with respect to $v_c$ is $U^\top(\hat y - y)$, where $\hat y$ is the predicted distribution and $U$ stacks the output vectors as rows. CS224n A2 Part 1 derives exactly this. The trouble is the cost: every pair touches all $|V|$ output vectors, and $|V|$ is $10^5$ to $10^7$.

### 2.2 Negative sampling, and the gradient you will implement

**Intuition.** Replace "which of the 70,000 words is the neighbour?" with "is this pair real or fake?". For each real pair, draw $k$ fake contexts from a noise distribution and train a logistic regression to tell them apart. The scoring function is the dot product $u_o^\top v_c$.

**Definition.** For one center $c$, true context $o$ and negatives $w_1, \dots, w_k$:

$$J(v_c, u_o, u_{1..k}) = -\log\sigma(u_o^\top v_c) - \sum_{i=1}^{k}\log\sigma(-u_{w_i}^\top v_c)$$

This is the negative of eq. (4) of the paper, and Exercise 4 averages it over a batch. Note the minus sign inside the second sigmoid: a negative sample should get a *low* score.

**Derivation: the gradients.** Use two facts about the sigmoid: $\sigma'(x) = \sigma(x)(1-\sigma(x))$, so $\frac{d}{dx}\log\sigma(x) = 1 - \sigma(x)$; and $\sigma(-x) = 1 - \sigma(x)$, so $\frac{d}{dx}\log\sigma(-x) = -\sigma(x)$. Write $s_o = \sigma(u_o^\top v_c)$ and $s_i = \sigma(u_{w_i}^\top v_c)$. By the chain rule through each dot product,

$$\frac{\partial J}{\partial v_c} = -(1 - s_o)\,u_o + \sum_{i=1}^{k} s_i\, u_{w_i},\qquad \frac{\partial J}{\partial u_o} = -(1 - s_o)\,v_c,\qquad \frac{\partial J}{\partial u_{w_i}} = s_i\, v_c .$$

Read them as forces. The true context pulls $v_c$ towards $u_o$, more strongly the less sure the model is ($1 - s_o$ large). Each negative pushes $v_c$ away from $u_{w_i}$, more strongly the more the model wrongly believes it ($s_i$ large). A step costs $O((k + 1)d)$ instead of $O(|V|d)$. If the same word is drawn twice as a negative, its two gradients add up. word2vec.c's update line, `g = (label - sigmoid(f)) * alpha`, is these formulas times the learning rate.

**Worked example (the hand case in the tests).** $v_c = (1, 0)$, $u_o = (2, 0)$, negatives $(1, 0)$ and $(0, 3)$. The scores are 2, 1 and 0, so $J = \log(1 + e^{-2}) + \log(1 + e^{1}) + \log 2 = 0.1269 + 1.3133 + 0.6931 = 2.1333$. The gradient is $\partial J/\partial v_c = -(1 - 0.8808)(2, 0) + 0.7311\,(1, 0) + 0.5\,(0, 3) = (0.4927, 1.5)$.

```python
import torch, torch.nn.functional as F
v = torch.tensor([1.0, 0.0], dtype=torch.float64, requires_grad=True)
u_o = torch.tensor([2.0, 0.0], dtype=torch.float64)
u_neg = torch.tensor([[1.0, 0.0], [0.0, 3.0]], dtype=torch.float64)
J = -(F.logsigmoid(u_o @ v) + F.logsigmoid(-(u_neg @ v)).sum())
J.backward()
assert abs(J.item() - 2.1333) < 1e-4
s_o, s = torch.sigmoid(u_o @ v), torch.sigmoid(u_neg @ v)
closed_form = -(1 - s_o) * u_o + (s[:, None] * u_neg).sum(0)
assert torch.allclose(v.grad, closed_form) and torch.allclose(v.grad, torch.tensor([0.4927, 1.5], dtype=torch.float64), atol=1e-4)
```

**Stability.** Never write `torch.log(torch.sigmoid(x))`. For $x = -200$ in float32, $\sigma(x)$ underflows to 0 and the log is $-\infty$. `F.logsigmoid(x)` computes $-\log(1 + e^{-x})$ with the log-sum-exp trick and stays finite. A test feeds your loss scores of ±200.

### 2.3 Subsampling and the noise distribution

**Intuition.** "the" appears in almost every window, so the pair (France, the) teaches almost nothing, and the vector of "the" stops changing after a few million updates. Throwing most of its occurrences away saves time and lets the rarer, informative pairs dominate.

**Definition.** Each occurrence of word $w$ is discarded with probability $1 - \sqrt{t/f(w)}$ (eq. 5), where $f(w)$ is its relative frequency and $t \approx 10^{-5}$. So it is kept with probability $\min(1, \sqrt{t/f(w)})$. A word's expected surviving count is $N\sqrt{t f(w)}$: still increasing in $f$, so the ranking of frequencies is preserved, but compressed to a square root. Negatives are drawn from $P_n(w) = \#(w)^{3/4}/Z$. The 3/4 power is between the unigram distribution (power 1, mostly stop words) and uniform (power 0, mostly junk), and the paper found it beats both. Exercise 2 computes both tables.

**Worked example (text8).** "the" occurs 1,061,396 times in text8's 17,005,207 tokens, so $f = 0.0624$. With $t = 10^{-5}$ it is kept with probability $\sqrt{10^{-5}/0.0624} = 0.0127$: 98.7% of its occurrences are dropped. "queen" ($f = 1.1\times 10^{-4}$) keeps 30%, and every word rarer than $10^{-5}$ keeps all its occurrences. For the noise distribution, a word 1,000 times rarer than another is drawn only $1000^{3/4} \approx 178$ times less often.

```python
f_the = 1_061_396 / 17_005_207
assert abs(np.sqrt(1e-5 / f_the) - 0.0127) < 1e-4
counts = np.array([900.0, 90.0, 9.0, 1.0])
noise = counts**0.75 / np.sum(counts**0.75)
assert abs(noise[0] / noise[3] - 900**0.75) < 1e-9 and noise[0] / noise[3] < 900   # rare words gain mass
kept = counts * np.minimum(1, np.sqrt(1e-3 * counts.sum() / counts))              # expected survivors, t = 1e-3
assert np.all(np.diff(kept) < 0)                                                   # the ranking is preserved
```

### 2.4 Hierarchical softmax

**Intuition.** A softmax over 70,000 words is one 70,000-way decision. A binary tree turns it into about 16 two-way decisions: go left or right at each node from the root to the word's leaf. **Analogy:** finding a word in a dictionary by opening it in the middle and halving, instead of reading every page.

**Definition.** Each inner node $n$ has a vector $u_n$. For a word whose path from the root visits nodes $n_1, \dots, n_L$ with bits $b_1, \dots, b_L$,

$$p(w\mid c) = \prod_{j=1}^{L}\sigma\big(s_j\,u_{n_j}^\top v_c\big),\qquad s_j = +1 \text{ if } b_j = 0,\ -1 \text{ if } b_j = 1$$

(the paper's eq. 3 with word2vec.c's bit convention). At every node the two children get $\sigma(x)$ and $\sigma(-x) = 1 - \sigma(x)$, which sum to 1, so by induction the leaves sum to 1: no normalizer needed. word2vec uses a Huffman tree, which minimizes the expected path length $\sum_w f(w)L(w)$, so frequent words have short codes. Exercise 6 builds the codes with `heapq` and checks that the leaf probabilities sum to 1.

**Worked example.** Counts (1, 2, 4). Huffman first merges 1 and 2 (inner node 0, word 0 gets bit 0 and word 1 gets bit 1), then merges that node (count 3) with 4 (inner node 1, the root). The node of count 3 is popped first and gets bit 0, word 2 gets bit 1. So the codes are 00, 01 and 1, and the expected length is $(1\cdot 2 + 2\cdot 2 + 4\cdot 1)/7 = 10/7$ bits. If every node vector is 0, every $\sigma$ is 1/2 and $p(w) = 2^{-L(w)}$: 1/4, 1/4 and 1/2, which sum to 1.

```python
import heapq
def huffman_lengths(counts):
    heap = [(c, i, 0) for i, c in enumerate(counts)]     # (count, tiebreak, depth placeholder)
    depth = {i: 0 for i in range(len(counts))}
    members = {i: [i] for i in range(len(counts))}
    heapq.heapify(heap); nxt = len(counts)
    while len(heap) > 1:
        c1, a, _ = heapq.heappop(heap); c2, b, _ = heapq.heappop(heap)
        members[nxt] = members.pop(a) + members.pop(b)
        for w in members[nxt]: depth[w] += 1
        heapq.heappush(heap, (c1 + c2, nxt, 0)); nxt += 1
    return [depth[i] for i in range(len(counts))]
L = huffman_lengths([1, 2, 4])
assert L == [2, 2, 1] and abs(sum(2.0**-l for l in L) - 1) < 1e-12
```

## 3. Counting instead of predicting: PMI, and what SGNS factorizes

### 3.1 PMI and shifted positive PMI

**Intuition.** Count how often each word appears near each context and ask: is this pair more frequent than chance? "New" and "York" co-occur far more than their separate frequencies predict, "new" and "the" do not.

**Definition.** Pointwise mutual information is

$$\mathrm{PMI}(w, c) = \log\frac{P(w, c)}{P(w)P(c)} = \log\frac{\#(w,c)\,D}{\#(w)\,\#(c)} .$$

It is $-\infty$ for pairs never seen, so in practice people use positive PMI, $\max(\mathrm{PMI}, 0)$. Levy, Goldberg and Dagan (2015) add two of word2vec's ideas: *context-distribution smoothing*, replacing $P(c)$ by $P_\alpha(c) = \#(c)^\alpha/\sum_{c'}\#(c')^\alpha$ with $\alpha = 0.75$ (the same 3/4 power), and a *shift* by $\log k$. The result is $\mathrm{SPPMI}_k(w, c) = \max(\mathrm{PMI}_\alpha(w,c) - \log k, 0)$, Exercise 1. Factor it with a truncated SVD and you get word vectors that compete with word2vec. CS224n A1 does the unsmoothed, unweighted version (raw co-occurrence counts and SVD).

**Worked example (the hand case in the tests).** Counts $\begin{bmatrix}2&0\\1&1\end{bmatrix}$: $D = 4$, $\#(w) = (2, 2)$, $\#(c) = (3, 1)$. Then $\mathrm{PMI}(0,0) = \log\frac{2\cdot 4}{2\cdot 3} = \log\frac43 = 0.288$, $\mathrm{PMI}(1,0) = \log\frac{1\cdot 4}{2\cdot 3} = \log\frac23 < 0$ (clipped to 0), $\mathrm{PMI}(1,1) = \log\frac{1\cdot 4}{2\cdot 1} = \log 2 = 0.693$, and the unseen cell (0, 1) is 0.

```python
C = np.array([[2.0, 0.0], [1.0, 1.0]])
D, row, col = C.sum(), C.sum(1, keepdims=True), C.sum(0, keepdims=True)
with np.errstate(divide="ignore"):
    pmi = np.log(C * D / (row * col))
assert np.isneginf(pmi[0, 1]) and np.allclose(np.maximum(pmi, 0), [[np.log(4 / 3), 0], [0, np.log(2)]])
```

### 3.2 Derivation: the SGNS optimum is PMI − log k

This is Levy and Goldberg (2014). Sum the SGNS objective over the corpus. Every occurrence of the pair $(w, c)$ contributes $\log\sigma(x)$ with $x = u_c^\top v_w$. Every occurrence of $w$ as a center draws $k$ negatives, and in expectation $k\,P_n(c)$ of them are $c$, each contributing $\log\sigma(-x)$. So the terms that involve $x$ are

$$\ell(x) = \#(w,c)\log\sigma(x) + k\,\#(w)\,P_n(c)\log\sigma(-x).$$

Assume the vectors are rich enough to set every $x$ independently (true when $d$ is large). Differentiate with the two sigmoid facts from §2.2: $\ell'(x) = \#(w,c)(1 - \sigma(x)) - k\,\#(w)P_n(c)\,\sigma(x)$. Setting it to zero gives $\frac{\sigma(x)}{1-\sigma(x)} = \frac{\#(w,c)}{k\,\#(w)\,P_n(c)}$, and $\sigma(x)/(1-\sigma(x)) = e^x$. Hence

$$x^\star = \log\frac{\#(w,c)}{\#(w)\,P_n(c)} - \log k = \mathrm{PMI}_\alpha(w, c) - \log k ,$$

where $\mathrm{PMI}_\alpha$ uses $P_n$ in place of $P(c)$: the plain PMI for unigram noise, the smoothed one for the 3/4 power. $\ell$ is concave ($\ell'' < 0$), so this is the maximum. Two consequences: SGNS is implicitly factorizing the shifted PMI matrix $UV^\top \approx \mathrm{PMI} - \log k$, and more negatives shift every score down. The test `test_sppmi_is_the_sgns_optimum` finds $x^\star$ by bisection on $\ell'$ and checks it against your Exercise 1 where it is positive.

```python
w_c, w_, Pn, k = 6.0, 20.0, 0.05, 5
dl = lambda x: w_c * (1 - 1 / (1 + np.exp(-x))) - k * w_ * Pn / (1 + np.exp(-x))
lo, hi = -20.0, 20.0
for _ in range(100):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if dl(mid) > 0 else (lo, mid)
assert abs(lo - (np.log(w_c / (w_ * Pn)) - np.log(k))) < 1e-9          # x* = PMI - log k
```

### 3.3 GloVe in one paragraph

GloVe (Pennington et al. 2014, the skim card in the README) fits the logs of the counts directly: $J = \sum_{i,j} f(X_{ij})\,(w_i^\top\tilde w_j + b_i + \tilde b_j - \log X_{ij})^2$ (its eq. 8), a weighted least-squares problem over the nonzero cells of the co-occurrence matrix $X$, with $f(x) = (x/x_{\max})^{3/4}$ below $x_{\max}$ and 1 above (eq. 9). The fitted dot products approximate $\log X_{ij}$ minus the biases, which is PMI up to row and column constants. So the "predict" (word2vec) and "count" (PMI, GloVe) families aim at the same matrix; they differ in weighting and optimization, and with matched hyperparameters they perform about the same (Levy, Goldberg and Dagan 2015).

## 4. Evaluating word vectors with analogies

**Intuition.** If the offset from "man" to "king" means "royal", then adding it to "woman" should land near "queen". Mikolov et al.'s analogy set (19,544 questions in 14 sections: 5 semantic, such as capitals and currencies, and 9 syntactic, such as plurals and tenses) tests whether such offsets are consistent.

**Definition.** For "a is to b as c is to ?", with unit-length vectors:

- **3CosAdd:** $\arg\max_{d\notin\{a,b,c\}} \cos(d, b) - \cos(d, a) + \cos(d, c)$, which equals the cosine of $d$ with $b - a + c$ up to a per-question scale.
- **3CosMul** (Levy and Goldberg 2014): $\arg\max_d \frac{s(d,b)\,s(d,c)}{s(d,a) + \varepsilon}$ with $s = (\cos + 1)/2$ in $[0, 1]$ and $\varepsilon = 10^{-3}$. Multiplying instead of adding stops one large similarity from dominating.

Always exclude the three question words, because the nearest vector to $b - a + c$ is very often $b$ or $c$ itself. Excluding them is the protocol of the paper and of `compute-accuracy.c`, and without it accuracy collapses. The standard text8 protocol restricts the search to the 30,000 most frequent words and skips questions that contain rarer words (12,268 of the 19,544 questions survive on text8). Exercise 5 implements both rules with matmuls, and `build/evaluate.py` uses 3CosAdd.

**Worked example (the test case).** Vectors man (1, 0, 0), woman (0, 1, 0), king (1, 0, 1), queen (0, 1, 1) and apple (0, 0, 1). Then king − man + woman = (0, 1, 1), exactly queen.

```python
Ev = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 1], [0, 1, 1], [0, 0, 1]], float)
En = Ev / np.linalg.norm(Ev, axis=1, keepdims=True)
score = En @ (En[2] - En[0] + En[1])
score[[0, 1, 2]] = -np.inf                                     # exclude man, woman, king
assert score.argmax() == 3                                     # queen
```

**What it measures.** Analogy accuracy rewards linear, consistent offsets for a narrow set of relations, and it is sensitive to the vocabulary cut-off and to frequency. It says little about downstream usefulness, it hides bias (CS224n A1 Questions 2.7–2.9 probe gender bias with exactly these offsets), and Linzen, [*Issues in evaluating semantic spaces using word analogies*](https://arxiv.org/abs/1606.07736) (2016), showed that 3CosAdd's reliance on cosine similarity mixes offset consistency with plain neighbourhood structure, and proposed simple baselines to control for it. Use it as a sanity check and a calibrated build target, not as proof of meaning.

## 5. Language models, perplexity and Bengio et al. 2003

### 5.1 Language models and perplexity

**Definition.** A language model assigns $P(w_1, \dots, w_T) = \prod_t P(w_t\mid w_{<t})$. Train it by minimizing the average negative log-likelihood (the cross-entropy) $H = -\frac1T\sum_t\log P(w_t\mid w_{<t})$. Report it in nats, in bits ($H/\ln 2$), or as **perplexity** $\mathrm{PPL} = e^{H}$: the model is as uncertain as a uniform choice among PPL options.

**Worked example.** For Tiny Shakespeare's 65 characters, a uniform model has $H = \ln 65 = 4.17$ nats per character (6.02 bits, perplexity 65). A unigram model (character frequencies only) gets 3.35 nats on the validation text. The build's reference LSTM reaches 1.585 nats per character, which is 2.29 bits and perplexity 4.88: on average it hesitates between about five characters. Next week's Transformer gets below 1.5 on the same split.

```python
import math
assert abs(math.log(65) - 4.174) < 1e-3 and abs(1.585 / math.log(2) - 2.287) < 1e-3 and abs(math.exp(1.585) - 4.879) < 1e-3
```

An n-gram model estimates $P(w_t\mid w_{t-n+1}^{t-1})$ from counts, with smoothing (Kneser-Ney) for unseen n-grams. It suffers from the curse of dimensionality: with $|V| = 16{,}383$ there are $|V|^4 \approx 7\times 10^{16}$ possible 4-word contexts, and almost all of them are never seen.

### 5.2 The neural probabilistic language model

Bengio et al. (2003) map each context word to a learned feature vector $C(w) \in \mathbb{R}^m$, concatenate the $n-1$ vectors, most recent first, into $x$, and compute logits $y = b + Wx + U\tanh(d + Hx)$ (eq. 1) followed by a softmax. Because similar words get similar rows of $C$, a sentence seen in training raises the probability of all its "similar" variants. The parameter count is $|V|(1 + nm + h) + h(1 + (n-1)m)$, dominated by the vocabulary-sized matrices. On the Brown corpus their best model reached test perplexity 252, while the best n-gram was at 312. Exercise 7 builds the model, and the paper guide `papers/bengio-nplm.md` walks through it. Two lessons carry to every LLM: the embedding table gets sparse gradients (only the rows of words in the window), and the output layer over $|V|$ is where the compute goes.

## 6. Recurrent language models

A fixed window forgets everything older than $n - 1$ words. A recurrent network carries a hidden state $h_t$ that summarizes the whole prefix: $h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b)$, and the logits are $W_{hy}h_t$. The same weights are used at every step, so the model handles any length. **Analogy:** reading a novel and keeping a running mental summary, instead of rereading only the last four words before each guess.

### 6.1 Derivation: backpropagation through time, and why gradients vanish or explode

Write $a_t = W_{xh}x_t + W_{hh}h_{t-1} + b$ and $h_t = \tanh(a_t)$ for $t = 1..T$, with a loss $L = \sum_t \ell_t(h_t)$. Let $g_t = \partial\ell_t/\partial h_t$ be the gradient the output layer sends into $h_t$ (the `dhs[t]` of Exercise 10), and let $\delta_t = \partial L/\partial h_t$ be the **total** gradient at $h_t$. Because $h_t$ affects the loss directly and through $h_{t+1}$,

$$\delta_t = g_t + \Big(\frac{\partial a_{t+1}}{\partial h_t}\Big)^{\!\top}\frac{\partial L}{\partial a_{t+1}} = g_t + W_{hh}^\top\big(\delta_{t+1}\odot(1 - h_{t+1}^2)\big),\qquad \delta_T = g_T,$$

using $\tanh'(a) = 1 - \tanh(a)^2$. The weights are shared across steps, so their gradients add up over time:

$$\frac{\partial L}{\partial W_{hh}} = \sum_{t=1}^{T}\big(\delta_t\odot(1-h_t^2)\big)\,h_{t-1}^\top,\quad \frac{\partial L}{\partial W_{xh}} = \sum_t\big(\delta_t\odot(1-h_t^2)\big)\,x_t^\top,\quad \frac{\partial L}{\partial b} = \sum_t \delta_t\odot(1-h_t^2),$$

and $\partial L/\partial h_0 = W_{hh}^\top(\delta_1\odot(1-h_1^2))$. With row-vector batches of shape (B, H), as in the code, $da_t = \delta_t \odot (1 - h_t^2)$, the carry to step $t-1$ is `da @ W_hh`, and `dW_hh += da.T @ h_prev`.

**The bound.** Suppose no loss enters at step $t - 1$ ($g_{t-1} = 0$). Then $\delta_{t-1} = W_{hh}^\top(\delta_t\odot(1-h_t^2))$. Since $0 < 1 - h^2 \le 1$, the element-wise product cannot increase the norm, and a matrix cannot stretch a vector by more than its largest singular value $\lVert W_{hh}\rVert_2$:

$$\lVert\delta_{t-1}\rVert \le \lVert W_{hh}\rVert_2\,\lVert\delta_t\odot(1-h_t^2)\rVert \le \lVert W_{hh}\rVert_2\,\lVert\delta_t\rVert ,\qquad\text{so}\qquad \lVert\delta_{t-k}\rVert \le \lVert W_{hh}\rVert_2^{\,k}\,\lVert\delta_t\rVert .$$

If $\lVert W_{hh}\rVert_2 < 1$, the signal from a loss $k$ steps later shrinks at least geometrically: the gradient **vanishes**, and the model cannot learn long dependencies. If the largest singular value is above 1 and the units are not saturated, the gradient can grow geometrically and **explode** (Pascanu, Mikolov and Bengio 2013, cited on the CS224n schedule). The worked example in the tests: an orthogonal matrix scaled by 0.5 shrinks the gradient by at least $0.5^{11} = 4.9\times 10^{-4}$ over 12 steps, and one scaled by 1.5, with tiny inputs that keep $\tanh$ linear, grows it by exactly $1.5^9 = 38.4$ over 10 steps.

```python
rng = np.random.default_rng(0)
Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
for gain, T in ((0.5, 12), (1.5, 10)):
    W, delta = gain * Q, rng.normal(size=5)
    norms = [np.linalg.norm(delta)]
    for _ in range(T - 1):
        delta = W.T @ delta                              # linear regime: tanh' = 1
        norms.append(np.linalg.norm(delta))
    assert abs(norms[-1] / norms[0] - gain ** (T - 1)) < 1e-9 * gain ** (T - 1)
```

**The two fixes.** Exploding is easy: **clip** the global gradient norm, $g \leftarrow g\cdot\min(1, \tau/\lVert g\rVert)$, after `backward()` and before `step()`. Clipping keeps the direction and bounds the step. Vanishing needs an architectural fix: a path along which the gradient is not multiplied by $W_{hh}$ and $\tanh'$ at every step. That is the LSTM.

### 6.2 The LSTM and the constant error carousel

**Intuition.** Give the network a separate memory lane, the cell state $c_t$, that is updated by *adding* new information, with gates deciding what to forget, what to write and what to show. **Analogy:** a conveyor belt running alongside an assembly line. Workers (gates) can take items off, put items on, or look at the belt, but the belt itself just keeps moving, so things put on early still arrive at the end.

**Definition** (with forget gate, in PyTorch's order):

$$\begin{aligned}
[\,i;\ f;\ g;\ o\,] &= W_{ih}x_t + b_{ih} + W_{hh}h_{t-1} + b_{hh}\quad\text{(four blocks of size } H)\\
i_t, f_t, o_t &= \sigma(i), \sigma(f), \sigma(o),\qquad g_t = \tanh(g)\\
c_t &= f_t\odot c_{t-1} + i_t\odot g_t\\
h_t &= o_t\odot\tanh(c_t)
\end{aligned}$$

$i$ is the input gate, $f$ the forget gate, $g$ the candidate cell update and $o$ the output gate. `nn.LSTM` stores the four blocks stacked in the order (i, f, g, o) in `weight_ih_l0` of shape (4H, I). Exercise 9 must match `nn.LSTMCell` exactly, which is a good way to learn the layout.

**Why it fixes vanishing.** Along the cell path, $\partial c_t/\partial c_{t-1} = \mathrm{diag}(f_t)$ plus terms that go through the gates. There is no $W_{hh}$ and no $\tanh'$ on that direct path. If the forget gate is near 1 and the input gate near 0, the cell copies itself and so does its gradient: Hochreiter and Schmidhuber's *constant error carousel*. The network learns when to hold ($f \approx 1$) and when to reset ($f \approx 0$). This is also why practitioners initialize the forget-gate bias to 1 or more: the gradient then survives from the first step. The LSTM makes long dependencies *learnable*; it does not make them free, since $\prod f_t$ still decays if the gates are not near 1.

**Worked example.** With $f = \sigma(3) = 0.953$ held for 50 steps, the cell-path gradient is $0.953^{50} = 0.088$. A plain RNN with $\lVert W_{hh}\rVert_2 = 0.9$ is bounded by $0.9^{50} = 0.0052$, 17 times smaller, and with a typical $\tanh' \approx 0.5$ per step it would be about $(0.9 \cdot 0.5)^{50} \approx 5\times 10^{-18}$.

```python
f = 1 / (1 + np.exp(-3.0))
assert abs(f**50 - 0.088) < 1e-3 and abs(0.9**50 - 0.0052) < 1e-4
x, h0, c0 = torch.randn(2, 3), torch.randn(2, 4), torch.randn(2, 4)
cell = torch.nn.LSTMCell(3, 4)
gates = x @ cell.weight_ih.T + cell.bias_ih + h0 @ cell.weight_hh.T + cell.bias_hh
i_, f_, g_, o_ = gates.chunk(4, dim=1)                       # PyTorch's order
c1 = torch.sigmoid(f_) * c0 + torch.sigmoid(i_) * torch.tanh(g_)
h1 = torch.sigmoid(o_) * torch.tanh(c1)
h_ref, c_ref = cell(x, (h0, c0))
assert torch.allclose(h1, h_ref, atol=1e-6) and torch.allclose(c1, c_ref, atol=1e-6)
```

The GRU (Cho et al. 2014) merges the cell and hidden state and uses two gates. It is cheaper and usually about as good.

### 6.3 Training an RNN language model in practice

**Truncated BPTT.** You cannot backpropagate through a million characters. Cut the stream into chunks of $T$ steps (here 128), backpropagate within each chunk, and carry the hidden state forward between chunks with `state = state.detach()`. The forward pass still sees the whole history, while gradients flow at most $T$ steps back.

**Stateful batching (Exercise 8).** To run $B$ sequences in parallel and still carry state, reshape the stream into $B$ contiguous rows of length $n = \lfloor (N-1)/B\rfloor$: row $b$ is `stream[b*n:(b+1)*n]`, and the targets are the same slice shifted by one. Then cut the columns into chunks of $T$. Row $b$ of chunk $k+1$ continues exactly where row $b$ of chunk $k$ stopped, so the carried state is the right one. **Analogy:** $B$ people each reading a different, contiguous part of the same book, each keeping their own bookmark and summary. The classic bug is `stream.reshape(n, B).T`: each row then jumps through the book with a stride of $B$ characters, and the carried state belongs to the wrong text.

```python
stream = torch.arange(161)
B, T = 4, 10
n = (len(stream) - 1) // B
X, Y = stream[: B * n].reshape(B, n), stream[1 : B * n + 1].reshape(B, n)
chunks = [(X[:, i : i + T], Y[:, i : i + T]) for i in range(0, n, T)]
assert torch.equal(chunks[1][0][:, 0], chunks[0][1][:, -1])     # row b continues across chunks
assert torch.equal(chunks[0][1], chunks[0][0] + 1)              # targets are the next tokens
```

**Clipping order.** `loss.backward()`, then `clip_grad_norm_(model.parameters(), max_norm)`, then `opt.step()`. Clip before `backward()` and you clip nothing (debug drill D2).

**Sampling.** Generate by feeding the model its own output: sample $x_{t+1}\sim\mathrm{softmax}(z_t/\tau)$ and carry the state. A temperature $\tau < 1$ sharpens the distribution (safer, more repetitive text), $\tau > 1$ flattens it. Greedy decoding ($\tau\to 0$) tends to loop.

**Teacher forcing and exposure bias.** Training always feeds the true previous character, generation feeds the model's own guesses. Small errors can compound at generation time. The validation loss does not see this, so also read your samples.

## 7. Common mistakes, and how to spot them

- **The negative-sample sign** (debug drill D1). `logsigmoid(u_neg · v)` instead of `logsigmoid(-u_neg · v)` rewards agreeing with random words. The loss falls to almost 0 within a few dozen steps, far below any real SGNS loss (on text8 it stays around 2), and every vector points the same way. *Spot it:* a loss that is too good, and nearest neighbours with cosines all near 1.
- **Clipping before `backward()`** (debug drill D2). After `zero_grad()` the gradients are `None` (or zero), so `clip_grad_norm_` returns 0.0 and clips nothing; the step then uses the full, exploding gradient. *Spot it:* a logged gradient norm of exactly 0.0000 while the loss bounces, and a loss above $\ln|V|$, worse than uniform guessing.
- **Not detaching the carried state.** Autograd then tries to backpropagate through every previous chunk: memory and time grow every step, or PyTorch raises "Trying to backward through the graph a second time". *Spot it:* steps getting slower.
- **Column-major batching** (`reshape(n, B).T`): the loss is a little worse and nothing crashes. *Spot it:* decode one row of a batch back to text and read it.
- **Forgetting to exclude the query words** in analogies: accuracy near zero, because the answer is usually $b$ or $c$. Or comparing accuracies computed over different vocabularies (top 30k against all words).
- **Using `log(sigmoid(x))`:** fine on small scores, `-inf` and NaN gradients on large ones.
- **Evaluating with dropout on:** call `model.eval()` for validation and sampling, and `model.train()` after.
- **A shuffled validation split.** For language modeling the validation set must be a contiguous held-out piece of text (here, the last 10%), never random characters drawn from the training text.

## 8. How this is used in practice in 2026

Static word vectors are no longer the input to NLP systems; contextual models replaced them. But every idea of this week is alive, mostly under new names (see 🆕 in the README):

- **Every LLM starts with an embedding table** trained exactly like $C$ or $v_w$: a lookup whose rows get sparse gradients. Rows that are rarely used can drift. A November 2026 study found near-zero input-embedding rows in half of the untied gated and hybrid checkpoints it surveyed, rows that can stall training in Mamba-, Gated DeltaNet- and xLSTM-style models.
- **Negative sampling became contrastive learning.** Embedding models for search and retrieval are trained to tell a true pair from negatives drawn from the batch, the same "real against fake" game with a softmax in place of $k$ sigmoids, and compared by cosine similarity, as in §4. Google's EmbeddingGemma 2 (October 2026) is a current example: its main loss is a softmax of each true pair against in-batch, hard and same-tower negatives.
- **N-gram lookup tables are back,** as huge hashed embedding tables next to the transformer (DeepSeek's Engram, and the n-gram embeddings of Qwen3.8-Flash-Next and Qwen4). It is Bengio's lookup idea applied to the n-grams Bengio competed against, and the training problem is word2vec's: most rows are rare.
- **Recurrence is back inside frontier models.** Linear-attention layers such as Gated DeltaNet keep a fixed-size state updated at every token, with a decay gate that plays the role of the LSTM's forget gate. Qwen4-35B-A3B (December 2026) stacks three Gated DeltaNet layers for every attention layer to make a 1M-token context affordable. Everything in §6 (state carrying, gates that decide what to keep, gradient flow through time) is the background you need to read those papers, which Week 11 and later weeks cover.

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **SGNS gradients.** With $s_o = \sigma(u_o^\top v_c)$ and $s_i = \sigma(u_i^\top v_c)$: $\partial J/\partial v_c = -(1-s_o)u_o + \sum_i s_i u_i$, $\partial J/\partial u_o = -(1-s_o)v_c$ and $\partial J/\partial u_i = s_i v_c$ (§2.2). They follow from $\frac{d}{dx}\log\sigma(x) = 1-\sigma(x)$ and $\frac{d}{dx}\log\sigma(-x) = -\sigma(x)$. One step touches $k + 2$ vectors.
2. **SGNS optimum.** The terms for a pair are $\#(w,c)\log\sigma(x) + k\#(w)P_n(c)\log\sigma(-x)$. The derivative is zero when $e^x = \#(w,c)/(k\#(w)P_n(c))$, so $x^\star = \mathrm{PMI}(w,c) - \log k$ (§3.2). So SGNS factorizes the shifted PMI matrix, and SPPMI + SVD is its count-based twin.
3. **Vanishing and exploding.** $\delta_{t-1} = g_{t-1} + W_{hh}^\top(\delta_t\odot(1-h_t^2))$. With $g_{t-1} = 0$ and $|\tanh'| \le 1$, $\lVert\delta_{t-1}\rVert \le \lVert W_{hh}\rVert_2\lVert\delta_t\rVert$, so after $k$ steps the gradient is at most $\lVert W_{hh}\rVert_2^k$ times as large: it vanishes when the largest singular value is below 1, and can explode when it is above 1 (§6.1). Clipping bounds the update when it explodes, but cannot restore a vanished signal. The LSTM's additive cell path, with $\partial c_t/\partial c_{t-1} = \mathrm{diag}(f_t)$ on the direct path, lets the gradient survive when $f\approx 1$.
4. **LSTM.** $c_t = f_t\odot c_{t-1} + i_t\odot g_t$ and $h_t = o_t\odot\tanh(c_t)$, with the gates computed from $[x_t, h_{t-1}]$. PyTorch stacks the blocks as (input, forget, cell, output). With $f = 1$ and $i = 0$ the cell and its gradient pass through unchanged (the constant error carousel), and with $o = 0$ the cell is hidden from $h$ but still updates (§6.2).
5. **Units.** 1.48 nats per character is $1.48/\ln 2 = 2.14$ bits and perplexity $e^{1.48} = 4.39$. The uniform baseline over 65 characters is $\ln 65 = 4.17$ nats (perplexity 65). A loss above 4.17 is worse than guessing, which is the debug drill D2 symptom (§5.1).
6. **Stateful TBPTT.** Reshape the stream into $B$ contiguous rows of length $n = \lfloor(N-1)/B\rfloor$, targets shifted by one, and cut columns into chunks of $T$. Carry the state between chunks and detach it. Without the detach, backward tries to go through all previous chunks: memory grows, or PyTorch raises an error about backpropagating through the graph a second time. With rows that are not contiguous (column-major), the carried state belongs to different text, and the model silently learns less (§6.3).

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (word2vec `word2vec.c` at `20c129a`)</summary>

1. **The unigram table (L52–L68).** `InitUnigramTable` fills an array of `table_size` = $10^8$ ints. It walks the vocabulary in order and gives word $w$ a run of about $10^8\cdot\#(w)^{0.75}/Z$ consecutive slots, so $Z = \sum_w \#(w)^{0.75}$ is `train_words_pow` and `power = 0.75` is the 3/4 power. Drawing a negative is then one random index, `table[(next_random >> 16) % table_size]` (L527), so $O(1)$ per sample, at the price of 400 MB of memory. The loop advances by at most one word per slot, so every word gets at least one slot: words with less than $10^{-8}$ of the mass are slightly over-sampled, and the cumulative sum lags behind (L66 stops it from running past the last word). Exercise 2 computes the exact distribution and the build's `NoiseSampler` uses the same table trick with $10^7$ slots. When the draw lands on word 0, the sentence-end token `</s>`, L528 replaces it with a word drawn uniformly from 1..V−1.
2. **Subsampling (L407–L412).** The keep probability is `ran` $= (\sqrt{f/t} + 1)\,t/f = \sqrt{t/f} + t/f$ with $f = \#(w)/$`train_words` and $t$ = `sample`, compared with a uniform draw. It is the paper's $\sqrt{t/f}$ plus $t/f$, so it keeps somewhat more mid-frequency words: at $f = 4t$ the paper keeps 50% and the code 75%, and it keeps everything up to $f \approx 2.6\,t$ (the paper only up to $f = t$). The default `sample` is $10^{-3}$ (L44); the repository's demo scripts (`demo-word.sh`, `demo-word-accuracy.sh`) pass `-sample 1e-4`. Keep this in mind when you compare your eq. 5 runs with word2vec.c's.
3. **The dynamic window (L433–L434, L496).** `b = next_random % window` is uniform in $0..\text{window}-1$, and the loop `for (a = b; a < window * 2 + 1 - b; a++) if (a != window)` visits offsets $-(\text{window}-b)..(\text{window}-b)$ except 0. So the radius $\text{window} - b$ is uniform in $1..\text{window}$, exactly the `radii` of Exercise 3. A word at distance $j$ is used with probability $(\text{window} - j + 1)/\text{window}$, a linear down-weighting of far contexts.
4. **Which vector is the input? (L495–L543).** In the skip-gram branch, `l1 = last_word * layer1_size` (L502): the *context* word's `syn0` row is the input, and the *center* word (`word`) is the target, both for hierarchical softmax and for negatives (L523). So word2vec.c predicts the center from each context word, the reverse of the paper's notation. It is equivalent, because the set of pairs is symmetric: if $(a, b)$ is a pair, so is $(b, a)$ (exactly with a fixed window, in expectation with the dynamic one). The update to `syn0` is accumulated in `neu1e` over the positive and all $k$ negatives and applied once at L542, so all $k + 1$ terms use the same input vector, like one small minibatch.
5. **The gradient and the clamp (L533–L539 and L510–L512).** `g = (label - σ(f)) * alpha` is the gradient of eq. (4) times the learning rate: $1 - \sigma(f)$ for the positive (label 1) and $-\sigma(f)$ for a negative (label 0), as in §2.2. `neu1e += g * syn1neg[target]` accumulates the input vector's update, and `syn1neg[target] += g * syn0[input]` updates the output vector immediately. The sigmoid is read from a precomputed `expTable` of 1,000 entries over $[-6, 6]$ (`MAX_EXP` = 6, L23). Beyond that, negative sampling clamps $\sigma$ to 0 or 1 (L535–L536), while hierarchical softmax skips the node entirely (`continue`, L510–L511). In HS, `g = (1 - code - f) * alpha` (L514) trains bit 0 towards $\sigma = 1$ and bit 1 towards $\sigma = 0$, the convention Exercise 6 uses.

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design model answer: next-word suggestions for a phone keyboard</summary>

A strong answer covers these points, roughly in this order. Hard et al., [*Federated Learning for Mobile Keyboard Prediction*](https://arxiv.org/abs/1811.03604) (2018), describe a production version for Gboard: a single-layer CIFG (an LSTM whose input and forget gates are coupled, 25% fewer parameters per cell) with 670 units and tied 96-dimensional embeddings, 1.4M parameters in all, trained with federated averaging and compared against an n-gram FST baseline.

- **Requirements.** Show three suggestions after every keystroke or space. Latency of tens of milliseconds on a low-end phone, a model of a few megabytes, battery-friendly, works offline. Typed text is among the most sensitive data there is: it must not leave the device in raw form. Multilingual, with a per-language vocabulary.
- **Data.** Public corpora (news, web text, chat logs with consent) for pretraining; user typing only on device. Tokenize into words (a 10k–30k vocabulary with an out-of-vocabulary class) or subwords; handle casing, punctuation and emoji. Hold out by user and by time, never by random sentence.
- **Model.** Baseline: an n-gram model in a finite-state transducer (fast, small, easy to blocklist). Neural: a 1–2 layer LSTM or a coupled-gate variant (fewer parameters) with tied input and output embeddings, because the $|V| \times d$ matrices dominate the size (Bengio's parameter count). A small transformer is possible, but an RNN's constant memory per step suits incremental typing. Quantize weights to 8 bits.
- **Training.** Pretrain on the server, then federated averaging: phones compute updates on local text while charging and on Wi-Fi, the server averages them, with secure aggregation and differential privacy to bound what any one user contributes. Watch for non-IID data and stragglers.
- **Evaluation.** Offline: perplexity, top-1 and top-3 recall of the next word, and keystroke savings, on held-out users. Online: an A/B test of suggestion click-through and typing speed. Check slices: languages, new users, rare words.
- **Serving.** On-device inference with the state carried between keystrokes (exactly the stateful setup of §6.3), a softmax over the vocabulary or a shortlist, and an n-gram or user-dictionary blend for names. A blocklist and a safety filter for offensive or sensitive suggestions.
- **Cost.** Inference is free for the provider (on device) but limited by phone compute. Training cost is mostly coordination: rounds, client availability and communication, which you reduce with update compression and fewer, larger rounds.
- **Risks.** Memorization of rare sequences (phone numbers, passwords): mitigate with differential privacy and by testing with planted "canaries". Bias and offensive completions, and feedback loops (users accept suggestions, which become training data). Model updates that change suggestions users rely on.

</details>
