# ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT

**Omar Khattab and Matei Zaharia, SIGIR 2020** · [arXiv:2004.12832](https://arxiv.org/abs/2004.12832) · Week [w20](../weeks/w20/README.md) · Exercise: `weeks/w20/exercises.py` #9

> **Why it matters:** Cross-encoders (BERT reading query and passage together) rank best but cost one full BERT pass per candidate. Single-vector bi-encoders are cheap but squeeze a passage into one point. ColBERT keeps one vector per token, precomputes the document side, and scores with a sum of maxima, getting close to cross-encoder quality at bi-encoder cost. Its MaxSim operator is the basis of every "multi-vector" retriever in 2026.

## Reading map (~1.5 h)

Section numbers and titles are copied from the paper.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction, Fig. 1 | Read | Effectiveness against latency on a log scale: the whole argument in one plot |
| Fig. 2 | Study | The four paradigms: (a) Representation-based Similarity, (b) Query-Document Interaction, (c) All-to-all Interaction, (d) Late Interaction. Place every model you know in one of the four |
| §2 Related Work | Skim | |
| §3.1 Architecture, Fig. 3 | Read | Query encoder, document encoder, late interaction |
| §3.2 Query & Document Encoders | Read with a pen | Eqs. (1) and (2): the [Q]/[D] markers, [mask] padding to $N_q = 32$, the linear layer to $m = 128$, normalization, the punctuation filter |
| §3.3 Late Interaction | Read with a pen | Eq. (3), MaxSim, and the training loss (last paragraph). Exercise 9 implements Eq. (3) with padding masks |
| §3.4 Offline Indexing: Computing & Storing Document Embeddings | Skim | Sort by length before batching; store 16- or 32-bit values |
| §3.5 Top-k Re-ranking with ColBERT | Read | Pad the $k$ document matrices into one 3-D tensor, one batched product, max over document tokens, sum over query tokens |
| §3.6 End-to-end Top-k Retrieval with ColBERT | Read | Two stages: $N_q$ ANN searches in a faiss IVFPQ index, then exact MaxSim on the union of candidates |
| §4.1 Methodology (4.1.1–4.1.3) | Skim | MS MARCO, TREC CAR, hardware |
| §4.2 Quality–Cost Tradeoff: Top-k Re-ranking, Table 1, Fig. 4 | Read | The latency and FLOPs comparison |
| §4.3 End-to-end Top-k Retrieval, Table 2 | Read | Recall@1000 when ColBERT retrieves from the full collection |
| §4.4 Ablation Studies, Fig. 5 | Read | Single vector, average instead of max, no query augmentation |
| §4.5 Indexing Throughput & Footprint, Table 4 | Read | Space against dimension and bytes per value |
| §5 Conclusions | Skim | |

## The key idea in plain English

Encode the query and the document separately, as in a bi-encoder, but keep a vector for every token instead of pooling them into one. To score a document, let each query token find its single best-matching document token (the maximum dot product), and add up those best matches. Because the document side never sees the query, you encode the whole collection once, offline, and at query time you run BERT only on the short query. Because the score is a sum of per-token maxima, you can also find candidates by running one nearest-neighbour search per query token. **Analogy:** a checklist interview. Each item on the query's checklist looks through the candidate's CV for its best supporting line, and the candidate's score is the total over items. A single-vector model compares one-sentence summaries instead, and a cross-encoder interviews every candidate in person.

## Key equations

**Query encoder.** For query tokens $q_1 \dots q_l$, prepend [CLS] and the marker [Q], pad with [mask] tokens (#) to $N_q = 32$, or truncate to $N_q$:

$$E_q := \mathrm{Normalize}\big(\mathrm{CNN}\big(\mathrm{BERT}(\text{“[Q]}\,q_0 q_1 \dots q_l\,\#\#\dots\#\text{”})\big)\big)\tag{1}$$

**Document encoder.** Prepend [CLS] and [D], no [mask] padding, then drop the vectors of punctuation tokens:

$$E_d := \mathrm{Filter}\big(\mathrm{Normalize}\big(\mathrm{CNN}\big(\mathrm{BERT}(\text{“[D]}\,d_0 d_1 \dots d_n\text{”})\big)\big)\big)\tag{2}$$

where "CNN" is the paper's name for a linear layer with no activation from BERT's hidden size (768) to $m = 128$, and Normalize scales each row to unit $L_2$ norm, so dot products are cosines in $[-1, 1]$. $E_q$ is $N_q \times m$; $E_d$ is $n' \times m$, with $n'$ the number of non-punctuation tokens.

**Late interaction (MaxSim).**

$$S_{q,d} := \sum_{i \in [|E_q|]}\ \max_{j \in [|E_d|]}\ E_{q_i} \cdot E_{d_j}^{T}\tag{3}$$

**Training (§3.3, unnumbered).** For a triple $\langle q, d^+, d^-\rangle$, a softmax cross-entropy over the two scores, $-\log \frac{e^{S_{q,d^+}}}{e^{S_{q,d^+}} + e^{S_{q,d^-}}}$. The interaction has no trainable parameters; training updates BERT, the linear layer and the marker embeddings.

**Worked example.** Two query vectors $q_1 = (1, 0)$, $q_2 = (0, 1)$ and three document vectors $d_1 = (0.6, 0.8)$, $d_2 = (1, 0)$, $d_3 = (-1, 0)$. The similarity matrix has rows $(0.6, 1, -1)$ and $(0.8, 0, 0)$. MaxSim takes the row maxima, $1$ and $0.8$, so $S = 1.8$. The "average similarity" variant from the ablation would give $0.2 + 0.267 = 0.467$: the opposite token $d_3$ cancels the good match, which is why the average variant is weaker.

**Shapes in a batch (§3.5).** With $B$ queries and $k$ documents padded to length $L$: $Q$ is $B \times N_q \times m$, $D$ is $k \times L \times m$, `einsum("aid,bjd->abij")` gives $B \times k \times N_q \times L$, then max over $j$ (document tokens) and sum over $i$ (query tokens). Padded document positions must never win the max. Exercise 9 masks them to $-\infty$; the reference implementation uses $-9999$.

## What to notice in the results

- **Table 1 (re-ranking BM25's top 1000 on MS MARCO).** ColBERT reaches 34.9 MRR@10 on Dev against 34.7 for Nogueira and Cho's BERT-base reranker and 36.0 for the authors' own BERT-base training, at 61 ms instead of 10,700 ms and 7B FLOPs per query instead of 97T (13,900×). Read the FLOPs column as the main result: almost all of a cross-encoder's cost is re-reading the query with every candidate.
- **Fig. 4.** BERT's FLOPs overhead relative to ColBERT grows with the number of candidates $k$: about 180× at $k = 10$, 13,900× at $k = 1000$, 23,000× at $k = 2000$, because ColBERT encodes the query once.
- **Table 2 (end-to-end retrieval over 8.8M passages).** ColBERT-L2 end-to-end reaches 36.0 MRR@10 and 96.8 recall@1000, against 85.7 for BM25 (Anserini), at 458 ms. Re-ranking is capped at BM25's recall (81.4), so the extra quality comes from finding passages BM25 never returned.
- **Fig. 5 (ablations, 5-layer models).** A single [CLS] vector [A] is clearly worse; average instead of max [B] is worse; removing query augmentation [C] is noticeably worse. All three design choices matter.
- **Table 4 (space).** 128 dimensions at 4 bytes take 286 GiB for MS MARCO; 24 dimensions at 2 bytes take 27 GiB and lose only 1 point of MRR@10 (34.9 to 33.9). Multi-vector indexes are large, and the dimension is the main lever.

## 🏢 Internal pairing

None found (searched Broadcast and the MLU portal for "ColBERT", "late interaction" and "multi-vector retrieval" on 2026-12-08).

## Since then (as of December 2026)

- **Compression and distillation.** Santhanam et al., [*ColBERTv2*](https://arxiv.org/abs/2112.01488) (2021), store each token vector as a centroid id plus a quantized residual, cutting the index 6–10×, and train with distillation from a cross-encoder. [*PLAID*](https://arxiv.org/abs/2205.09707) (2022) uses those centroids to prune candidates before exact MaxSim and is the engine behind most ColBERT deployments.
- **Pages instead of text.** Faysse et al., [*ColPali*](https://arxiv.org/abs/2407.01449) (2024), apply late interaction to image patches of document pages from a vision-language model, skipping OCR and chunking.
- **Library support.** [sentence-transformers v6](https://huggingface.co/blog/multi-vector-encoder) (August 2026) added a `MultiVectorEncoder` that loads ColBERT checkpoints, including the small model your build uses. Its blog post shows the cost plainly: encoding 4,874 Natural Questions passages with the LateOn model gives 608,414 token vectors, 311.5 MB in float32, against 7.5 MB for all-MiniLM-L6-v2's single vectors (about 42×).
- **Fixed budgets.** [*FLINT*](https://arxiv.org/abs/2610.27273) (Handa, Arabzadeh and Zaharia, October 2026) pools query and document tokens to a fixed number of vectors on both sides, attacking the index size directly. Perplexity's [*pplx-embed-v2-late*](https://arxiv.org/abs/2610.29523) (October 2026) distills late-interaction models of 0.6B and 9B parameters from an 18B teacher.

## Questions

1. Count the multiply-adds in Eq. (3) for one query and one document with $N_q = 32$, $n' = 180$ and $m = 128$. Why is ColBERT's re-ranking cost dominated by something other than this arithmetic (§3.5)?
2. What does padding the query with [mask] tokens do, and why do those positions produce useful vectors even though they are not real words?
3. Table 4 says 128 dimensions at 4 bytes take 286 GiB for MS MARCO's 8.8M passages. Estimate the average number of stored vectors per passage. What does a single 128-dimensional float vector per passage cost?
4. Why does §3.6's candidate generation (one ANN search per query vector, then exact MaxSim on the union) work for MaxSim but not for the average-similarity variant?
5. In Exercise 9 you mask padded document positions with $-\infty$ before the max. Construct a case where filling them with 0 instead changes the ranking.

<details><summary>Answers</summary>

1. $32 \times 180 \times 128 = 737{,}280$ multiply-adds, under a million, against a BERT forward pass over a few hundred tokens (billions of FLOPs). The cost that remains is moving data: gathering the stored document matrices, stacking and padding them, and copying them to the GPU (§3.2 and §3.5). This is also why dimension and bytes per value matter so much.
2. The [mask] slots go through BERT with the query, so their outputs are contextual vectors conditioned on the query's words. The paper calls this query augmentation: a soft, learned way to add expansion terms or re-weight existing ones (§3.2). In MaxSim each slot contributes one more maximum to the sum, so the model can learn to point those slots at related vocabulary. Ablation [C] in Fig. 5 shows the loss when they are removed.
3. $286 \times 2^{30} / (8.8 \times 10^6 \times 128 \times 4) \approx 68$ vectors per passage. One 128-dimensional float32 vector per passage would take $8.8 \times 10^6 \times 512$ bytes $\approx 4.2$ GiB, about 68 times less.
4. A document's MaxSim score is a sum of per-query-token maxima, so any document with a high score must contain, for at least some query vectors, a token vector very close to that query vector. Searching each query vector's nearest neighbours finds those documents. An average over all document tokens can be high without any single document token being near any query vector, so nearest-neighbour search offers no guarantee of finding the best documents.
5. Take one query vector $q = (0, 1)$. Document A has one real token $(0, -1)$ and one padded slot; document B has one real token $(0.6, -0.8)$ and no padding. The true scores are $-1$ for A and $-0.8$ for B, so B ranks first. Fill A's padded similarity with 0 instead of $-\infty$ and A scores $\max(-1, 0) = 0$, jumping above B. Whenever every real similarity for a query token is negative, a zero-filled pad wins the max, and documents with more padding (the shorter ones in the batch) gain. Exercise 9's `test_colbert_maxsim_padding_never_matters` fills padded slots with garbage and checks that no score moves.

</details>
