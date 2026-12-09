# Week 20 lecture notes · Prompting, embeddings, RAG

> Every code block runs as is with `~/ml-env/bin/python` and checks its numbers with `assert`. Paper guides: [RAG](../../papers/rag.md), [ColBERT](../../papers/colbert.md).

A language model answers from two places: its weights and its prompt. This week is about the prompt, and about filling it with the right evidence: how a prompt biases a model, how retrievers score text, how to combine and rerank them, how to measure them honestly, and how the RAG paper turns "retrieve, then read" into one trainable probabilistic model.

## 0. Learning objectives

By the end of the week you can:
1. Correct a few-shot classifier's label bias with contextual calibration, and explain why it works.
2. Derive BM25's saturation and length terms from first principles, and implement BM25 as one sparse matrix product.
3. Write the InfoNCE loss with in-batch and hard negatives, derive its gradient, and explain what the temperature does.
4. Compute ColBERT's MaxSim score with correct padding masks, and the storage cost of a multi-vector index.
5. Fuse two retrievers by reciprocal ranks or by z-scored scores, and say when each one wins.
6. Derive the RAG-Sequence and RAG-Token likelihoods and the retriever's gradient, and measure a retrieval pipeline with recall, nDCG, MRR and a paired bootstrap.

## 1. Prompting: conditioning without training

### 1.1 What a prompt does

A prompt is a context that changes the model's next-token distribution. With **in-context learning** (ICL), you put $k$ labelled examples ("shots") in the prompt and the model continues the pattern on a new input. No weights change. **Zero-shot** means instructions only; **few-shot** adds examples. For classification, you read the model's probabilities of the label words (say "Positive" and "Negative") at the answer position and take the largest.

This works surprisingly well and is surprisingly fragile. Zhao et al., [*Calibrate Before Use*](https://arxiv.org/abs/2102.09690) (ICML 2021), showed that GPT-3's few-shot accuracy can swing from near chance to near state of the art just by changing which examples you pick, or their order. They traced the swings to three biases:
- **Majority label bias:** the model favours the label that appears most among the shots.
- **Recency bias:** it favours the label of the last shot or two.
- **Common token bias:** it favours label words that are frequent in pretraining text.

**Analogy:** a scale that reads 200 g with nothing on it. You can still weigh things, but only after you subtract the reading for an empty pan.

Prompts in 2026 look different (system prompts, structured outputs, chain-of-thought), but the biases remain. Models also use the beginning and end of a long context better than the middle. Liu et al., [*Lost in the Middle*](https://arxiv.org/abs/2307.03172) (2023), found exactly that U-shape for multi-document question answering: accuracy was often highest when the passage with the answer came first or last, and dropped sharply when it sat in the middle. This matters for RAG, where you choose the order of the retrieved passages (§7.4).

### 1.2 Contextual calibration

Zhao et al.'s fix needs no labels. Put a **content-free input** ("N/A", "[MASK]" or the empty string) in place of the test input. A fair model would give every label the same probability; whatever it gives instead is the prompt's bias.

Let $\hat{\mathbf p} \in \mathbb R^C$ be the model's probabilities of the $C$ label words for a test input, renormalized to sum to 1, and let $\hat{\mathbf p}_{cf}$ be the same for the content-free inputs, averaged. Calibration (their §5) applies an affine map and takes the argmax:

$$\mathbf q = \mathbf W \hat{\mathbf p} + \mathbf b, \qquad \mathbf W = \mathrm{diag}(\hat{\mathbf p}_{cf})^{-1},\quad \mathbf b = \mathbf 0\tag{§1.2}$$

This $\mathbf W$ makes the content-free input score the same for every label: $\mathbf W \hat{\mathbf p}_{cf} = \mathbf 1$. In words, divide each label's probability by how much the prompt likes it for no reason. (A footnote tries $\mathbf W = \mathbf I$, $\mathbf b = -\hat{\mathbf p}_{cf}$; Exercise 7 implements both.)

**Worked example (the paper's prior, our test input).** In the paper's example, a sentiment prompt scores the content-free input "N/A" as 61.8% Positive. Suppose a test input gets 60% Positive. Uncalibrated, you predict Positive. Calibrated, Positive scores $0.6 / 0.618 = 0.971$ and Negative $0.4 / 0.382 = 1.047$, so you predict Negative: 60% is *below* what this prompt gives to nothing at all.

```python
import numpy as np
p, p_cf = np.array([0.6, 0.4]), np.array([0.618, 0.382])   # [Positive, Negative]
q = p / p_cf                                                 # W = diag(p_cf)^-1, b = 0
assert np.allclose(q, [0.9709, 1.0471], atol=1e-4) and q.argmax() == 1   # Negative
assert np.allclose(p_cf / p_cf, 1.0)                         # the content-free input becomes uniform
```

Calibration needs label-word probabilities (open models, or APIs that return log-probabilities). It removes a constant tilt; it cannot fix a model that does not know the answer.

## 2. Chunking: what you index

Embedding models have a maximum input length: 512 tokens for bge-small, 256 for all-MiniLM-L6-v2, 300 document tokens for the ColBERT model in the build. Longer inputs are **truncated silently**. Even below the limit, one vector for a long document averages many topics into a blur. So long documents are split into **chunks**: windows of `size` tokens that start every `stride = size − overlap` tokens. The overlap keeps a sentence that straddles a boundary whole in at least one chunk.

Exercise 1 fixes one convention: every window has exactly `size` tokens, and the last window is shifted back to end at the document's end. For $n > \text{size}$ that gives

$$n_{\text{chunks}} = \left\lceil \frac{n - \text{size}}{\text{stride}} \right\rceil + 1.\tag{§2}$$

For $n = 11$, size 4, overlap 2 (stride 2): $\lceil 7/2 \rceil + 1 = 5$ windows, $(0,4), (2,6), (4,8), (6,10), (7,11)$.

```python
import math
def n_chunks(n, size, overlap):
    return 0 if n == 0 else 1 if n <= size else math.ceil((n - size) / (size - overlap)) + 1
assert n_chunks(11, 4, 2) == 5 and n_chunks(10, 4, 2) == 4 and n_chunks(3, 4, 1) == 1
assert n_chunks(1000, 128, 32) == 11      # 11 x 128 = 1,408 token slots for 1,000 tokens
assert abs(11 * 128 / 1000 - 1.408) < 1e-12   # about size/stride = 4/3, plus the shifted last window
```

To score a *document* from its chunks, the standard choice is **MaxP**: the document's score is its best chunk's score (Exercise 5). The mean would punish a long document for its off-topic parts.

**Measure your truncation.** SciFact's abstracts look short (median 204 words), but with the BERT WordPiece tokenizer (counting [CLS] and [SEP]) their median is 316 tokens, the 90th percentile is 502 and the longest is 1,939. So bge-small truncates 455 of the 5,183 abstracts (8.8%), and the ColBERT model, at 300 document tokens, truncates 55% of them. 54 of the 300 test claims also exceed the 29 query tokens ColBERT keeps. Nothing raises an error.

Chunking also cuts a passage off from its document: "revenue grew 3%" is useless without the company's name. Anthropic's [*Contextual Retrieval*](https://www.anthropic.com/news/contextual-retrieval) (2024) prepends 50–100 LLM-written tokens of context to each chunk before indexing, and reports 49% fewer top-20 retrieval failures (67% with a reranker).

## 3. BM25, derived

### 3.1 From counts to saturation

The oldest good idea in retrieval: a document is relevant if it contains the query's words, especially rare ones. TF-IDF scores document $d$ for query $q$ as $\sum_{t \in q} \mathrm{tf}(t, d) \cdot \mathrm{idf}(t)$. Two things are wrong with the raw term frequency $\mathrm{tf}$:

1. **It does not saturate.** The tenth "insulin" says much less than the first. A document is either *about* insulin or not; extra mentions should add less and less.
2. **It ignores length.** A long document contains more of every word by chance.

BM25 comes from Robertson and colleagues' 2-Poisson model, in which a term's frequency depends on a hidden "is this document about $t$?". The exact model is unwieldy, but its shape rises from 0 and flattens out, so BM25 uses the simplest such curve, $f/(f + k)$, scaled to equal 1 at $f = 1$ in a document of average length:

$$w(t, d) = \mathrm{idf}(t)\cdot \frac{f\,(k_1 + 1)}{f + k_1\left(1 - b + b\,\frac{|d|}{\mathrm{avgdl}}\right)}, \qquad \mathrm{idf}(t) = \ln\!\left(1 + \frac{N - \mathrm{df}(t) + 0.5}{\mathrm{df}(t) + 0.5}\right)\tag{§3.1}$$

where $f = \mathrm{tf}(t,d)$, $|d|$ is the document's length in tokens, avgdl the mean length, $N$ the number of documents and $\mathrm{df}(t)$ the number that contain $t$. Read off the properties:
- $f = 0$ gives 0. As $f \to \infty$, $w \to \mathrm{idf}\,(k_1 + 1)$: **saturation**. $k_1$ sets how fast; $k_1 = 0$ makes BM25 binary (present or not).
- At $|d| = \mathrm{avgdl}$ and $f = 1$, the fraction is exactly 1.
- $b$ interpolates between no length normalization ($b = 0$) and full normalization ($b = 1$): a long document needs more occurrences to earn the same weight.
- The classic idf, $\ln\frac{N - \mathrm{df} + 0.5}{\mathrm{df} + 0.5}$, goes negative for terms in more than half the documents; Lucene adds 1 inside the log so it never does. Exercise 4 uses Lucene's form.

Anserini defaults to $k_1 = 0.9$, $b = 0.4$; Lucene and Elasticsearch to $k_1 = 1.2$, $b = 0.75$. On SciFact they differ by 0.006 in recall@5 (0.7236 and 0.7293 in the build's reference run), under two test claims.

**Worked example (Exercise 4's hand case).** Three documents with counts over three terms: $[2,0,1], [0,1,0], [1,1,1]$. Term 0 is in 2 of 3 documents, so $\mathrm{idf} = \ln(1 + 1.5/2.5) = \ln 1.6 = 0.470$. Document 0 has length 3 against avgdl $7/3$. With $k_1 = 0.9$, $b = 0.4$, its length factor is $0.9\,(0.6 + 0.4 \cdot 9/7) = 1.0029$, so $w = 0.470 \cdot 2 \cdot 1.9 / (2 + 1.0029) = 0.5948$.

```python
import numpy as np
tf = np.array([[2, 0, 1], [0, 1, 0], [1, 1, 1]], float)
N, k1, b = 3, 0.9, 0.4
dl, df = tf.sum(1), (tf > 0).sum(0)
idf = np.log1p((N - df + 0.5) / (df + 0.5))
W = np.where(tf > 0, idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl[:, None] / dl.mean())), 0.0)
assert abs(idf[0] - np.log(1.6)) < 1e-12 and abs(W[0, 0] - 0.5947714813480764) < 1e-12
assert np.isclose(idf[0] * (k1 + 1) * 1e6 / (1e6 + k1), idf[0] * (k1 + 1))   # saturation ceiling
q = np.array([[1, 0, 1]])                       # a query with terms 0 and 2
assert (q @ W.T).argmax() == 0                  # scoring every document is one matrix product
```

### 3.2 Scoring is a sparse matrix product

Put the weights in a sparse matrix $W$ (documents × vocabulary) and the query's term counts in $Q_c$ (queries × vocabulary). Then all scores are $S = Q_c W^\top$. A compressed-column copy of $W$ *is* an inverted index: column $t$ lists the documents that contain $t$. That is why the CS329Z assignment's 2 ms limit for a rare term is easy for an inverted index and impossible for a loop over documents. One convention differs: the assignment scores each distinct query term once, while $Q_c W^\top$ counts a repeated term twice. Know which one you implement.

## 4. Dense retrieval

### 4.1 Bi-encoders

A **bi-encoder** maps query and document separately to vectors and scores them by cosine similarity, so you encode the corpus once and search it with a nearest-neighbour index. A transformer gives one vector per token, so you **pool** them: bge-small takes the [CLS] token's vector, all-MiniLM-L6-v2 averages the token vectors. The average must skip padding:

$$\mathbf e = \frac{\sum_i m_i \mathbf h_i}{\sum_i m_i},\tag{§4.1}$$

with $m_i = 1$ for real tokens and 0 for padding. Debug drill D1 averages over padding too. Then a sentence's embedding depends on how long the *other* sentences in its batch are, and recall@1 falls from 0.97 to 0.48 when you batch.

Dense retrievers win on paraphrase ("heart attack" against "myocardial infarction") and lose on rare exact strings (gene names, drug codes, numbers), where BM25 is strong. That asymmetry is the whole case for hybrid search (§5).

### 4.2 Training with InfoNCE

How does an encoder learn that a claim and its evidence belong together? With a contrastive loss. For a batch of $B$ queries with their positive documents, let $s_{ij} = \cos(\mathbf q_i, \mathbf d_j)/\tau$. Treat "which document is mine?" as a $B$-way classification:

$$\mathcal L = -\frac{1}{B}\sum_{i=1}^{B} \log \frac{e^{s_{ii}}}{\sum_{j} e^{s_{ij}}}.\tag{§4.2}$$

Every other query's positive is a free negative: these **in-batch negatives** made DPR (Karpukhin et al., [2020](https://arxiv.org/abs/2004.04906), eq. 2 and §3.2) practical. **Hard negatives**, documents that look relevant but are not, become extra columns that every query sees (Exercise 6); DPR's best setting adds one BM25 negative per question. DPR uses a plain dot product; modern embedders (E5, BGE) train with cosine over $\tau$.

**The gradient.** This is softmax cross-entropy over logits $s_{i\cdot}$, so $\partial \mathcal L_i / \partial s_{ij} = \mathrm{softmax}(s_{i\cdot})_j - [j = i]$. The loss pulls the positive up by $1 - p_{ii}$ and pushes each negative down by its own probability $p_{ij}$. Easy negatives have $p_{ij} \approx 0$ and teach nothing, which is why hard negatives matter.

**The temperature.** Cosines live in $[-1, 1]$, so without a temperature the logits barely differ and the softmax stays nearly uniform. With $\tau = 0.05$, a cosine gap of 0.6 becomes a logit gap of 12. Example: $B = 4$, positive cosine 0.8, three negatives at 0.2. At $\tau = 1$, $\mathcal L = \ln(1 + 3e^{-0.6}) = 0.973$; at $\tau = 0.05$, $\mathcal L = \ln(1 + 3e^{-12}) \approx 1.8 \times 10^{-5}$. When all cosines are equal, $\mathcal L = \ln B$ whatever $\tau$ is.

```python
import math, torch, torch.nn.functional as F
for tau, want in ((1.0, math.log(1 + 3 * math.exp(-0.6))), (0.05, math.log(1 + 3 * math.exp(-12)))):
    logits = torch.tensor([[0.8, 0.2, 0.2, 0.2]], dtype=torch.float64) / tau
    assert abs(F.cross_entropy(logits, torch.tensor([0])).item() - want) < 1e-12
assert abs(F.cross_entropy(torch.zeros(1, 4), torch.tensor([0])).item() - math.log(4)) < 1e-6
s = torch.tensor([[2.0, 0.5, -1.0]], requires_grad=True)
F.cross_entropy(s, torch.tensor([0])).backward()
assert torch.allclose(s.grad, torch.softmax(s, 1) - torch.tensor([[1.0, 0.0, 0.0]]))   # p - onehot
```

Oord et al.'s [CPC paper](https://arxiv.org/abs/1807.03748) named the loss and showed $I(\text{query}; \text{document}) \ge \ln B - \mathcal L$, one reason contrastive training likes large batches.

### 4.3 Late interaction (ColBERT)

ColBERT keeps every token vector and scores $S_{q,d} = \sum_i \max_j \mathbf E_{q_i}\cdot\mathbf E_{d_j}$ (eq. 3); the paper guide covers it in depth. Three things to carry:

1. **Shapes and masks.** For $B$ queries of $L_q$ tokens and $K$ documents padded to $L_d$: the similarity tensor is $B \times K \times L_q \times L_d$; you take the max over $L_d$ and the sum over $L_q$. Padded document positions must be $-\infty$ before the max, or a zero-filled pad wins whenever every real similarity is negative. Padded query positions must add 0. ColBERT's [MASK] query-expansion slots are *not* padding: they are scored.
2. **Cost.** Scoring is a few small matrix products; the expensive part is storing and moving the vectors. In the build, ColBERT stores 1,221,388 token vectors of 96 dimensions for 5,183 abstracts: $1{,}221{,}388 \times 96 \times 2$ bytes $= 234.5$ MB in float16, against $5{,}183 \times 384 \times 4 = 7.96$ MB for bge's single float32 vectors, about 29 times more.
3. **Where it sits.** Fused with the hybrid score over the top 30, ColBERT lifts SciFact test recall@5 from 0.783 to 0.804 (the build).

```python
docs_vectors, dims = 1_221_388, 96
colbert_mb = docs_vectors * dims * 2 / 1e6
bge_mb = 5183 * 384 * 4 / 1e6
assert round(colbert_mb, 1) == 234.5 and round(bge_mb, 2) == 7.96 and 29 < colbert_mb / bge_mb < 30
```

### 4.4 Binary embeddings

Vector indexes are memory-bound, so systems compress. The bluntest way keeps one bit per dimension, the sign: a 384-dimensional float32 vector (1,536 bytes) becomes 48 bytes, 32 times smaller. You compare codes by **Hamming distance** (the number of differing bits), which a CPU computes with XOR and popcount.

Why does it work? Take two unit vectors at angle $\theta$ and a random direction $\mathbf r$. Bit $\mathrm{sign}(\mathbf r\cdot\mathbf u)$ differs from $\mathrm{sign}(\mathbf r\cdot\mathbf v)$ exactly when the hyperplane orthogonal to $\mathbf r$ separates $\mathbf u$ and $\mathbf v$. Project $\mathbf r$ onto the plane of $\mathbf u$ and $\mathbf v$: its direction there is uniform on the circle, and the separating directions fill two arcs of total angle $2\theta$ out of $2\pi$. So

$$P[\text{bit differs}] = \frac{\theta}{\pi}, \qquad \mathbb E[\text{Hamming}] = n_{\text{bits}}\,\frac{\theta}{\pi}.\tag{§4.4}$$

This is random-hyperplane hashing (Charikar, 2002); taking signs of the raw coordinates works similarly in practice. Hamming distance ranks coarsely, so systems shortlist $m \cdot k$ documents by Hamming and **rescore** them with the float vectors (Exercise 8).

```python
import numpy as np
rng = np.random.default_rng(0)
u, v = np.array([1.0, 0.0]), np.array([0.5, np.sqrt(0.75)])          # 60 degrees apart
R = rng.standard_normal((2, 200_000))
frac = np.mean(np.sign(u @ R) != np.sign(v @ R))
assert abs(frac - 1 / 3) < 0.005                                      # theta / pi = (pi/3) / pi
```

## 5. Fusion: combining two retrievers

You have BM25 scores and dense scores for every document. Their scales are unrelated: BM25 is an unbounded sum of logs, cosine sits in $[-1, 1]$. Two standard ways to combine them:

**Reciprocal rank fusion** (Cormack, Clarke and Büttcher, [SIGIR 2009](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)) throws the scores away and keeps ranks:

$$\mathrm{RRF}(d) = \sum_{r} \frac{1}{k + \mathrm{rank}_r(d)},\qquad k = 60.\tag{§5.1}$$

A document missing from a list adds nothing. With $k = 60$, rank 1 earns $1/61$ and rank 10 earns $1/70$, so agreement between lists matters more than either list's top spot. RRF needs no tuning and no score calibration: the safe default when you have no labels.

**Convex combination of normalized scores** keeps the scores. Standardize each retriever's scores *within each query*, then mix:

$$s(q, d) = \alpha\, z_q(s_{\text{dense}}(q, d)) + (1 - \alpha)\, z_q(s_{\text{bm25}}(q, d)), \qquad z_q(x) = \frac{x - \mu_q}{\sigma_q}\tag{§5.2}$$

where $\mu_q$ and $\sigma_q$ are the mean and standard deviation of that retriever's scores *for query $q$*. Bruch, Gai and Ingber, [*An Analysis of Fusion Functions for Hybrid Retrieval*](https://arxiv.org/abs/2210.11934) (TOIS 2023), found that the convex combination beats RRF in and out of domain, needs only a few labelled queries to tune $\alpha$, and that RRF is sensitive to its parameters. On SciFact they report NDCG@100 of 0.698 (BM25), 0.681 (MiniLM dense), 0.730 (RRF) and 0.753 (convex combination with $\alpha = 0.8$, chosen on in-domain validation sets and applied to SciFact zero-shot). The build agrees in recall@5: tuned combination 0.783, RRF 0.762, just below dense (0.765).

Magnitudes carry information that ranks lose: when BM25's top document scores far above its second (an exact rare-term match), the z-score keeps the gap and RRF does not.

**Worked example.** Four documents, one query. BM25 scores $(12, 3, 2, 1)$: document A is an exact match. Dense cosines $(0.60, 0.62, 0.61, 0.30)$: B and C are paraphrases, A is close behind. The z-scored mix at $\alpha = 0.5$ puts A first. RRF puts B first. Check it:

```python
import numpy as np
bm25, dense = np.array([12.0, 3, 2, 1]), np.array([0.60, 0.62, 0.61, 0.30])
z = lambda x: (x - x.mean()) / x.std()
cc = 0.5 * z(dense) + 0.5 * z(bm25)
rank = lambda s: np.argsort(np.argsort(-s)) + 1                       # 1 = best
rrf = 1 / (60 + rank(bm25)) + 1 / (60 + rank(dense))
assert cc.argmax() == 0                                               # the exact match wins
assert rrf.argmax() == 1 and rank(bm25)[1] == 2 and rank(dense)[1] == 1   # RRF prefers B
```

B is second in BM25 and first in dense; A is first and third. RRF cannot see that A's BM25 lead is 12 against 3. Which answer is right depends on your data: tune on labelled training queries.

**The axis bug.** $\mu_q$ and $\sigma_q$ are per *query* (per row of a queries × documents matrix). Normalizing per *document* (per column, `axis=0`) makes a query's scores depend on the other queries in the batch, and a batch of one query becomes all zeros. That is debug drill D2: recall@5 falls below both retrievers at every $\alpha$, even $\alpha = 1$.

## 6. Measuring retrieval

### 6.1 The metrics

For one query with relevance labels (qrels) $\mathrm{rel}(d) \in \{0, 1, 2, \dots\}$ and a ranked list:
- **Recall@k** $= |\{\text{relevant}\} \cap \text{top } k| \,/\, |\{\text{relevant}\}|$. Divide by the number of relevant documents, not by $k$ (that would be precision).
- **MRR@k** $= 1/\text{rank of the first relevant document}$ if it is in the top $k$, else 0.
- **nDCG@k** $= \mathrm{DCG@k} / \mathrm{IDCG@k}$ with $\mathrm{DCG@k} = \sum_{i=1}^{k} \mathrm{rel}(d_i)/\log_2(i + 1)$. IDCG is the DCG of the best possible ranking of *all* judged relevant documents, including ones you never retrieved.

BEIR and `trec_eval` use linear gains (some libraries use $2^{\mathrm{rel}} - 1$); Exercise 2 fixes linear gains and tests against scikit-learn's `ndcg_score`.

**Worked example (Exercise 2's hand case).** Ranked list $(d_3, d_1, d_7, d_2, d_9)$, qrels $\{d_1: 1, d_2: 2, d_5: 1\}$. Recall@5 $= 2/3$ ($d_5$ never appears). MRR@5 $= 1/2$. DCG@5 $= 1/\log_2 3 + 2/\log_2 5 = 1.4923$; the ideal order of the grades $(2, 1, 1)$ gives IDCG@5 $= 2 + 1/\log_2 3 + 1/2 = 3.1309$; nDCG@5 $= 0.4766$.

```python
import numpy as np
ranked, qrels = ["d3", "d1", "d7", "d2", "d9"], {"d1": 1, "d2": 2, "d5": 1}
dcg = sum(qrels.get(d, 0) / np.log2(i + 2) for i, d in enumerate(ranked))
idcg = sum(g / np.log2(i + 2) for i, g in enumerate(sorted(qrels.values(), reverse=True)))
assert abs(dcg - 1.4923) < 1e-4 and abs(idcg - 3.1309) < 1e-4
assert abs(dcg / idcg - 0.47662611018851303) < 1e-12
assert len(set(qrels) & set(ranked)) / len(qrels) == 2 / 3
```

For RAG, recall@k at the $k$ you put in the prompt is the metric that matters most: a passage that is not retrieved cannot be used.

### 6.2 Is the difference real?

The SciFact test split has 300 claims, 277 of them with exactly one relevant abstract. One claim moves recall@5 by about 0.003, and the standard error of a recall@5 near 0.8 is about $\sqrt{0.8 \cdot 0.2 / 300} \approx 0.023$. Compare systems with a **paired bootstrap**: resample the *claims* with replacement, recompute the difference on each resample, and read the 2.5th and 97.5th percentiles. Pairing matters because two systems mostly succeed and fail on the same claims. In the build's reference run, the reranker's gain of 0.021 had a 95% interval of $[-0.001, 0.044]$: suggestive, not proven. Tune on the training split, report the test split once, with its interval.

```python
import numpy as np
se = np.sqrt(0.8 * 0.2 / 300)
assert 0.022 < se < 0.024
rng = np.random.default_rng(0)
a = rng.random(300) < 0.80                       # two correlated systems: b fixes 6 of a's misses
b = a.copy(); b[np.flatnonzero(~a)[:6]] = True
diff = b.astype(float) - a
boot = [diff[rng.integers(0, 300, 300)].mean() for _ in range(2000)]
lo, hi = np.percentile(boot, [2.5, 97.5])
assert diff.mean() == 0.02 and lo > 0            # paired: 6 wins, 0 losses is significant
```

The toy system never loses a claim; real systems win and lose, and the interval widens.

## 7. RAG as a latent-variable model

### 7.1 The two marginals

Lewis et al. ([guide](../../papers/rag.md)) treat the retrieved passage $z$ as a hidden variable. A retriever gives a prior over the top-$K$ passages, $p_\eta(z \mid x) = \mathrm{softmax}_z(\mathbf d(z)^\top \mathbf q(x))$, and a generator gives $p_\theta(y_i \mid x, z, y_{<i})$. The paper's equations are unnumbered, so they are tagged with the paper's section number:

$$p_{\text{seq}}(y \mid x) = \sum_{z} p_\eta(z \mid x) \prod_{i=1}^{N} p_\theta(y_i \mid x, z, y_{<i}),\qquad p_{\text{tok}}(y \mid x) = \prod_{i=1}^{N} \sum_{z} p_\eta(z \mid x)\, p_\theta(y_i \mid x, z, y_{<i}).\tag{§2.1}$$

RAG-Sequence picks one passage for the whole answer; RAG-Token may switch passages at every token. Compute both in log space, with a logsumexp over $z$ (outside the sum over positions for RAG-Sequence, inside it for RAG-Token): 50 probabilities near 0.1 multiply to $10^{-50}$, which is just $-115$ as a log.

**Worked example.** Uniform prior over two passages, a two-token answer. If each passage knows one token, with probabilities $(0.9, 0.1)$ and $(0.1, 0.9)$, then $p_{\text{seq}} = 0.5 \cdot 0.09 + 0.5 \cdot 0.09 = 0.09$ and $p_{\text{tok}} = 0.5 \cdot 0.5 = 0.25$. If one passage knows both, $(0.9, 0.9)$ against $(0.1, 0.1)$, then $p_{\text{seq}} = 0.5 \cdot 0.81 + 0.5 \cdot 0.01 = 0.41$ and $p_{\text{tok}} = 0.25$. Neither model dominates: RAG-Token wins when evidence is spread out, RAG-Sequence when one passage has it all.

### 7.2 Training without retrieval labels

Nobody tells RAG which passage is right. It maximizes the marginal likelihood $\sum_j \log p(y_j \mid x_j)$, updating the query encoder and the generator. The document encoder stays frozen, because changing it would mean re-encoding and re-indexing 21 million passages during training (§2.4 of the paper).

### 7.3 Derivation: the retriever's gradient is prior minus posterior

Take RAG-Sequence with retrieval logits $s_z = \mathbf d(z)^\top \mathbf q(x)$. Write $\ell_z = \log p_\eta(z \mid x) + \log p_\theta(y \mid x, z)$ with $\log p_\eta(z\mid x) = s_z - \log\sum_{z'} e^{s_{z'}}$. The loss is $L = -\log \sum_z e^{\ell_z}$. Define the **posterior** $\pi_z = e^{\ell_z} / \sum_{z'} e^{\ell_{z'}} = p(z \mid x, y)$: how much passage $z$ explains the answer, weighted by the prior. By the chain rule,

$$\frac{\partial L}{\partial s_z} = -\sum_{z'} \pi_{z'} \frac{\partial \ell_{z'}}{\partial s_z} = -\sum_{z'} \pi_{z'}\big([z' = z] - p_\eta(z \mid x)\big) = p_\eta(z \mid x) - \pi_z.\tag{§7.3}$$

The last step uses $\sum_{z'} \pi_{z'} = 1$. Gradient descent therefore raises $s_z$ exactly when the posterior exceeds the prior: when passage $z$ explained the answer better than the retriever expected. That is the whole learning signal for the retriever, and it needs no labels. It also shows why Appendix H's "retrieval collapse" (the retriever returns the same passages for every input, and the generator learns to ignore them) does not undo itself: once the generator ignores passages, every $p_\theta(y \mid x, z)$ is equal, the posterior equals the prior, and the retriever's gradient is zero.

**Numbers.** With the "one passage knows both tokens" case, $p_\theta(y \mid x, z) = (0.81, 0.01)$ and a uniform prior, the posterior is $(0.81, 0.01)/0.82 = (0.988, 0.012)$, so the gradient is $(0.5 - 0.988,\ 0.5 - 0.012) = (-0.488,\ +0.488)$.

```python
import torch
s = torch.zeros(2, dtype=torch.float64, requires_grad=True)          # uniform prior over 2 passages
log_lik = torch.log(torch.tensor([0.81, 0.01], dtype=torch.float64))  # log p(y | x, z)
loss = -torch.logsumexp(torch.log_softmax(s, 0) + log_lik, 0)
loss.backward()
post = torch.softmax(torch.log_softmax(s, 0) + log_lik, 0)
assert torch.allclose(s.grad, torch.softmax(s, 0) - post)            # prior - posterior
assert torch.allclose(s.grad, torch.tensor([-0.4878, 0.4878], dtype=torch.float64), atol=1e-4)
assert abs((-loss).exp().item() - 0.41) < 1e-12                       # p_seq from the worked example
```

### 7.4 What 2026 systems actually do

Most production RAG retrieves with frozen models, reranks, and pastes the top passages into a long-context LLM's prompt: closest to RAG-Sequence with all passages in one context. The derivation still teaches three things. The retriever caps the answer, so watch recall@k at your prompt's $k$. Passage order matters, because models use the middle of a long context worst; put the best passages first. And when you do fine-tune a retriever on answer quality, the signal is posterior minus prior, so passages the generator ignores teach nothing.

## 8. Common mistakes, and how to spot them

- **Averaging over padding** when mean pooling (D1). Symptom: embeddings change with the batch. Test: embed a sentence alone and next to a long one; the vectors must match.
- **Normalizing fusion scores over the wrong axis** (D2). Symptom: $\alpha = 1$ does not reproduce the dense ranking; a single query scores all zeros.
- **Tuning on the test set.** Choose $\alpha$ by test recall and your number is optimistic by an unknown amount. The build tunes on the 809 training claims.
- **Dividing recall by $k$, or building IDCG from retrieved documents only.** Both inflate or deflate scores silently; Exercise 2 tests both.
- **Silent truncation.** 55% of SciFact abstracts exceed the ColBERT model's 300 document tokens. Measure token lengths first.
- **Query instructions.** Some embedders expect a query prefix ("query: ", or bge's "Represent this sentence for searching relevant passages: "). Put it on queries only, and measure it: on SciFact, bge-small is slightly better *without* it (0.765 against 0.759 recall@5).
- **Domain-mismatched rerankers.** A cross-encoder trained on MS MARCO web queries *lowered* SciFact recall@5 from 0.762 to 0.742 when it reranked the RRF top 30 (the build's reference run). Measure, never assume.
- **Padding winning the max** in MaxSim. Fill padded similarities with $-\infty$, never 0.
- **Trusting retrieved text.** A document can carry instructions aimed at your model (prompt injection), and attackers can plant documents that rerankers promote. Treat retrieved text as data, and keep tool permissions narrow.

## 9. How this is used in practice in 2026

- **Hybrid search plus a reranker is the default stack**, with fusion built into search engines and a reranker over the top 20 to 100. NVIDIA's Nemotron 3.5 ships its embedder and reranker as a pair (🆕).
- **Late interaction became a library feature**: sentence-transformers v6 (August 2026) added `MultiVectorEncoder`, which the build uses. FLINT and pplx-embed-v2-late attack the index size.
- **Context travels with the chunk**: prepended context, contextual embedding models (pplx-embed-v2-context) and learned prefix generators (ConTra) restore what chunking removes.
- **Retrieval is now often a tool call.** Agents issue several searches and decide when to stop, which is the CS329Z assignment's `email_qa` and the topic of Week 21; RL-trained search (Search-R1) learns that policy directly.
- **Long context did not kill RAG, it changed the threshold.** If the whole knowledge base fits in the prompt (Anthropic suggests under about 200,000 tokens), skip retrieval and use prompt caching. Above that, retrieve.
- **The corpus is an attack surface.** Poisoning attacks now target rerankers. Log the passages behind every answer so a bad answer can be traced.

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **BM25's saturation and length terms.** The term weight is $\mathrm{idf}\cdot f(k_1+1)/(f + K)$ with $K = k_1(1 - b + b|d|/\mathrm{avgdl})$. It is 0 at $f = 0$, increasing in $f$, and tends to $\mathrm{idf}(k_1 + 1)$ as $f \to \infty$, so repeated mentions add less and less. At $|d| = \mathrm{avgdl}$, $K = k_1$ and $f = 1$ gives exactly $\mathrm{idf}$. A longer document has a larger $K$, so it needs more occurrences for the same weight; $b$ scales how strongly length counts, from not at all ($b = 0$) to fully ($b = 1$). $k_1 = 0$ gives a binary match.
2. **Why z-score per query before mixing.** BM25 and cosine scores have unrelated scales, and BM25's scale even varies from query to query (long queries score higher). Per-query standardization puts both on the same footing for each query, so $\alpha$ means the same thing for every query. Normalizing per document across queries (D2) makes a query's ranking depend on which other queries share its batch, and a single query normalizes to all zeros.
3. **InfoNCE.** $\mathcal L = -\frac1B\sum_i \log\big(e^{s_{ii}}/\sum_j e^{s_{ij}}\big)$, $s_{ij} = \cos(\mathbf q_i, \mathbf d_j)/\tau$, with hard negatives as extra columns. $\partial \mathcal L_i/\partial s_{ij} = p_{ij} - [j = i]$. A small $\tau$ stretches the cosine range so the softmax can become confident and the gradient concentrates on the negatives that score high (the hard ones); too small a $\tau$ makes training unstable and overreacts to false negatives.
4. **RAG.** $p_{\text{seq}} = \sum_z p_\eta(z\mid x)\prod_i p_\theta(y_i\mid x,z,y_{<i})$; $p_{\text{tok}} = \prod_i\sum_z p_\eta(z\mid x)p_\theta(y_i\mid x,z,y_{<i})$. For RAG-Sequence, $\partial(-\log p)/\partial s_z = p_\eta(z\mid x) - p(z\mid x,y)$: passages that explain the answer better than expected get pulled up.
5. **ColBERT's index on SciFact.** $1{,}221{,}388 \times 96 \times 2$ B $= 234.5$ MB in float16, against $5{,}183 \times 384 \times 4$ B $= 7.96$ MB for bge in float32: about 29 times more. Sign bits would cut bge to $5{,}183 \times 48$ B $\approx 0.25$ MB and ColBERT's 96-dimensional vectors to 12 bytes each, about 14.7 MB.
6. **Is +0.02 recall@5 on 300 claims real?** Not by itself. The standard error of one system's recall@5 is about 0.023, and a paired bootstrap of the build's final-minus-hybrid difference gives $[-0.001, 0.044]$. You defend it with a paired interval that excludes 0, or with a larger evaluation set, and you never tune on the test claims.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (stanford-futuredata/ColBERT `colbert/modeling/colbert.py` at `cc4f3dc`)</summary>

1. **Which axis is which (lines 132–154 and 158–177).** `colbert_score` computes `scores = D_padded @ Q.permute(0, 2, 1)`, shape (documents, document tokens, query tokens). `colbert_score_reduce` takes `.max(1)`, the maximum over **document tokens**, giving (documents, query tokens), then `.sum(-1)` over **query tokens**: exactly eq. 3. Swapping the two gives a different model that, for each document token, asks for its best query token, which rewards long documents.
2. **Why −9999 instead of −inf (line 134 and the docstring at line 164).** Similarities of unit vectors are in $[-1, 1]$, so −9999 can never win a max against a real token, and it is finite in float16 (whose largest magnitude is 65,504), which matters because document embeddings are stored with `.half()` (line 106). With −inf, a document with no real tokens would score −inf, and any arithmetic with it (a sum, a softmax, a difference) can produce NaN in the loss. The docstring's "EVENTUALLY: Consider masking with -inf" shows the authors know −9999 is a stand-in for −inf.
3. **Padded query positions (lines 85–93).** `query` multiplies the vectors by a mask that is 0 only for pad tokens (`skiplist=[]`), then normalizes; a zero vector stays zero after `normalize`. Its dot product with every document vector is 0, so its max is 0 and it adds 0 to the sum. The [MASK] augmentation tokens are not pad tokens, so they keep their vectors and contribute: that is query augmentation.
4. **Why the document mask is still needed (lines 95–115 and 53–55).** `doc` zeroes the vectors of punctuation and padding, but a zero vector has similarity 0, which beats every real token whenever all real similarities for a query token are negative. So `forward` asks for `keep_dims='return_mask'` and passes `D_mask` to the reduction, which overwrites those positions with −9999 before the max. Zeroing alone would let empty slots, and documents with more of them, win.
5. **The in-batch loss (lines 67–83).** `scores` holds every query against every document in the batch (each query's `nway` documents, the positive first). For query `qidx`, the list comprehension keeps all documents before its own group plus its own positive, skips its own `nway − 1` negatives, and keeps the rest. Those negatives are already in the main pairwise loss; here the extra negatives are the *other* queries' documents. After dropping them, the positive of query `qidx` sits at column `nway * qidx`, hence `labels = arange(B) * nway`.

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design outline: a RAG assistant over a company's internal documents</summary>

**Prompt.** Employees ask questions in chat; answers must cite sources from about 2 million documents (wiki pages, design docs, tickets, runbooks), respect each document's access permissions, and return in under 3 s at p95. About 50,000 questions a day.

- **Requirements.** Grounded answers with citations; "I don't know" when retrieval finds nothing good; permission checks on every passage; freshness (edits indexed within minutes); multilingual is a stretch. Non-goals: taking actions.
- **Data.** Connectors per source; parse to text with structure (titles, headings, tables); chunk at about 300–500 tokens along headings with overlap; store document id, ACL groups, timestamps and URL per chunk; add contextual prefixes (one LLM call per chunk at indexing time, cached). Deduplicate near-identical pages. Build an evaluation set of 300–1,000 real questions with labelled supporting documents, refreshed quarterly.
- **Model.** Hybrid first stage: BM25 (exact identifiers, error codes, service names) plus a dense embedder; fuse with a z-score mix tuned on the labelled set (RRF if you have no labels yet). Rerank the top 50 with a cross-encoder or a late-interaction model, then send the top 5–10 chunks, best first, to the generator with instructions to cite chunk ids and to answer only from them.
- **Training.** Start with off-the-shelf models. If recall@10 is the bottleneck, fine-tune the embedder with InfoNCE on (question, cited document) pairs mined from logs, with BM25 hard negatives; fine-tune the reranker on clicks and thumbs with care for position bias.
- **Evaluation.** Offline: recall@k at the prompt's $k$, nDCG@10 and MRR on the labelled set, with paired bootstrap intervals; answer faithfulness and citation precision with an LLM judge checked against human labels (Week 22). Online: thumbs, citation clicks, "no answer" rate, escalations.
- **Serving.** Permission filter applied *inside* the search (filtered ANN or post-filter with oversampling), never after generation. Latency budget: about 100 ms retrieval, 150 ms rerank, the rest generation with streaming. Cache embeddings of frequent queries and use prompt caching for the system prompt.
- **Cost.** Index: chunks × dimensions × bytes (binary or int8 codes with float rescoring cut memory 4–32 times). Per query: one embedding, one rerank of 50 pairs, one LLM call of about 4,000 input tokens; the LLM dominates, so cap $k$ and passage length.
- **Risks.** Leaking documents across permissions (test with red-team accounts); stale or conflicting documents (prefer newer, show dates); prompt injection from retrieved text (treat as data, no tool access from this path); poisoning of the corpus by anyone who can edit a wiki page; over-trust in fluent answers (always show citations).

</details>
