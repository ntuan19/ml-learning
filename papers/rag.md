# Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks

**Patrick Lewis et al., NeurIPS 2020** · [arXiv:2005.11401](https://arxiv.org/abs/2005.11401) (v4, April 2021) · Week [w20](../weeks/w20/README.md) · Exercise: `weeks/w20/exercises.py` #10

> **Why it matters:** This paper named the pattern every LLM product now uses: retrieve a few passages, condition the generator on them, and treat *which* passage as a hidden variable you sum over. It shows that a model with a swappable text index beats much larger closed-book models on knowledge tasks, and that you can update its knowledge by replacing the index instead of retraining.

## Reading map (~1.5 h)

Section numbers and titles are copied from the paper (arXiv v4). The paper numbers none of its equations, so this guide tags each one by its section (`\tag{§2.1}`).

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Read | Parametric memory (the generator's weights) versus non-parametric memory (the index), and Figure 1, the whole system on one page |
| §2 Methods (opening) | Read | The retrieved document $z$ as a latent variable |
| §2.1 Models | Read with a pen | RAG-Sequence and RAG-Token: where the sum over documents sits. Exercise 10 implements both |
| §2.2 Retriever: DPR | Read | $p_\eta(z\mid x) \propto \exp(\mathbf d(z)^\top\mathbf q(x))$: a dot product of two BERT encoders, searched with MIPS |
| §2.3 Generator: BART | Skim | The generator simply sees the input and the passage concatenated |
| §2.4 Training | Read | Marginal likelihood, no retrieval labels, and why the document encoder stays frozen |
| §2.5 Decoding | Read | RAG-Token decodes like any seq2seq model; RAG-Sequence needs "Thorough" or "Fast" decoding |
| §3 Experiments (opening), §3.1 Open-domain Question Answering | Read | The index: 21M disjoint 100-word chunks of December 2018 Wikipedia, FAISS HNSW, $k \in \{5, 10\}$ for training |
| §3.2 Abstractive Question Answering, §3.3 Jeopardy Question Generation | Skim | Generation tasks where RAG-Token's mixing pays off |
| §3.4 Fact Verification | Read | FEVER: classification as a one-token "sequence". This is the setting of your SciFact build |
| §4 Results, §4.1–4.4 | Read Table 1, skim the rest | Open-domain QA exact match against closed-book T5 and extractive DPR |
| §4.5 Additional Results | Read | Index hot-swapping, more retrieved documents (Figure 3), retrieval ablations (Table 6) |
| §5 Related Work, §6 Discussion, Broader Impact | Skim | |
| Appendices A–I | Skip, except H Retrieval Collapse | H: when the retriever learns to return the same documents for every input |

## The key idea in plain English

A language model stores facts in its weights, where you cannot see, cite or update them. RAG adds a second memory: an index of text passages and a retriever that picks the top $K$ for each input. The generator reads the input together with one passage and produces the answer. Nobody labels which passage was the right one, so the model treats the choice as a hidden variable and averages over it, weighting each passage by the retriever's probability. Training then pushes the retriever toward the passages that made the correct answer likely. **Analogy:** an open-book exam where you may bring five pages but nobody tells you which five. You get better at both choosing pages and using them, because you are graded only on the final answer.

## Key equations

**The retriever (§2.2).** With BERT encoders for documents and queries,

$$p_\eta(z \mid x) \propto \exp\!\big(\mathbf d(z)^\top \mathbf q(x)\big),\qquad \mathbf d(z) = \mathrm{BERT}_d(z),\quad \mathbf q(x) = \mathrm{BERT}_q(x)\tag{§2.2}$$

where $x$ is the input, $z$ a passage, and the normalization runs over the top-$K$ passages that maximum inner product search (MIPS) returns. In code: `softmax(doc_logits)` over the $K$ retrieved passages.

**RAG-Sequence (§2.1).** One passage explains the whole output $y = (y_1, \dots, y_N)$:

$$p_{\text{RAG-Sequence}}(y\mid x) \approx \sum_{z \in \text{top-}k(p(\cdot\mid x))} p_\eta(z\mid x)\prod_{i=1}^{N} p_\theta(y_i \mid x, z, y_{1:i-1})\tag{§2.1}$$

**RAG-Token (§2.1).** Each output token may draw on a different passage:

$$p_{\text{RAG-Token}}(y\mid x) \approx \prod_{i=1}^{N}\ \sum_{z \in \text{top-}k(p(\cdot\mid x))} p_\eta(z\mid x)\, p_\theta(y_i \mid x, z, y_{1:i-1})\tag{§2.1}$$

where $p_\theta$ is the generator (BART-large, 400M parameters) and $y_{1:i-1}$ the tokens so far. The only difference is whether the sum over $z$ sits outside or inside the product over $i$. For a one-token output, the two are equal (§2.1, last paragraph).

**Training (§2.4).** For training pairs $(x_j, y_j)$, minimize $\sum_j -\log p(y_j \mid x_j)$ with Adam, updating the query encoder and the generator. The document encoder and the index stay fixed.

**RAG-Token decoding (§2.5).** A standard beam search over the mixture

$$p'_\theta(y_i \mid x, y_{1:i-1}) = \sum_{z \in \text{top-}k(p(\cdot\mid x))} p_\eta(z\mid x)\, p_\theta(y_i\mid x, z, y_{1:i-1}).\tag{§2.5}$$

**The retriever's gradient (derived in notes §7.3, tested in Exercise 10).** For RAG-Sequence with retrieval logits $s_z$, $\partial(-\log p(y\mid x))/\partial s_z = p_\eta(z\mid x) - p(z \mid x, y)$, the prior minus the posterior. The retriever is pushed toward the passages that explain $y$ better than it expected.

**Worked example (the hand case in the tests).** Uniform prior over two passages, a two-token answer. If passage 1 gives the two tokens probabilities $(0.9, 0.1)$ and passage 2 gives $(0.1, 0.9)$, then RAG-Sequence gives $0.5(0.09) + 0.5(0.09) = 0.09$, and RAG-Token gives $(0.5)(0.5) = 0.25$: mixing per token wins when the evidence is split. If instead passage 1 gives $(0.9, 0.9)$ and passage 2 gives $(0.1, 0.1)$, RAG-Sequence gives $0.5(0.81) + 0.5(0.01) = 0.41$ while RAG-Token still gives $0.25$: committing to one passage wins when one passage has everything.

## What to notice in the results

- **Table 1 (open-domain QA, exact match).** RAG-Sequence reaches 44.5 on Natural Questions against 36.6 for the closed-book T5-11B+SSM and 41.5 for DPR's extractive reader. Appendix G puts this in proportion: RAG has 626M trainable parameters, T5-11B has 11 billion, and T5-large, the closest in size (770M), scores 28.9. A smaller model with an index beats a much bigger model without one.
- **§3.4 and Table 2 (FEVER).** RAG reaches 72.5% (3-way) and 89.5% (2-way) label accuracy. That is within 4.3 points of the 3-way state of the art, a pipeline trained with retrieval supervision, and within 2.7 points of a 2-way RoBERTa classifier that is given the gold evidence sentence. RAG never sees which passages are evidence.
- **§4.5, index hot-swapping.** With the 2016 index, the model names 70% of 82 world leaders as of 2016, and with the 2018 index 68% as of 2018. Mismatched pairs drop to 12% and 4%. You update the model's knowledge by swapping the index, with no retraining.
- **Figure 3 (left).** RAG-Sequence keeps improving as you retrieve more passages at test time; RAG-Token peaks at 10.
- **Table 6 (ablations).** A learned retriever beats a frozen one, and both beat BM25 for QA. On FEVER, BM25 does best: claims are entity-heavy, and exact word overlap matters. Your SciFact build sees the same effect, which is why you fuse BM25 with dense retrieval.

## 🏢 Internal pairing

No reading-group recording of this paper was found (searched Broadcast and the MLU portal on 2026-12-08 for the title, "retrieval-augmented generation" and "RAG reading group"). The nearest is [*PoA Talk: From RAGs to Riches: Retrieval Augmented Generation for Everyone*](https://broadcast.amazon.com/videos/1042782) 🏢 (about 50–65 min, estimated from the transcript), an engineering lead on Bedrock Knowledge Bases walking from naive RAG to hybrid search, reranking and query decomposition. It is in Week 20's 🏢 time-box.

## Since then (as of December 2026)

- **Retrieval inside pretraining and few-shot learning.** Izacard et al., [*Atlas*](https://arxiv.org/abs/2208.03299) (2022), train the retriever and a Fusion-in-Decoder reader jointly and match much larger models with few examples.
- **Deciding when to retrieve.** Asai et al., [*Self-RAG*](https://arxiv.org/abs/2310.11511) (2023), train the model to emit reflection tokens that trigger retrieval and critique its own use of the passages. Jin et al., [*Search-R1*](https://arxiv.org/abs/2503.09516) (2025), train the model with reinforcement learning to issue search queries in the middle of its reasoning: retrieval becomes a tool call (Week 21).
- **The retriever got better at the index side.** Anthropic's [*Contextual Retrieval*](https://www.anthropic.com/news/contextual-retrieval) (September 2024) prepends a 50–100-token, LLM-written description of where each chunk sits in its document before embedding and BM25 indexing. Top-20 retrieval failures drop by 49%, and by 67% with a reranker. The post also says to skip retrieval entirely when the knowledge base fits in the prompt (under about 200,000 tokens).
- **Late 2026 open retrieval stacks still retrieve, then rerank.** NVIDIA's [*Nemotron 3.5 Embed and Rerank*](https://arxiv.org/abs/2612.02850) (December 2026) releases 1B and 8B embedding and reranking models for text and page images, and reports that adding its reranker improves retrieval accuracy while cutting an agent's inference tokens.
- **The index is an attack surface.** Yang et al., [*Reranker Helps, but Not Enough*](https://arxiv.org/abs/2611.41116) (November 2026), show that a reranker filters most poisoned passages that earlier attacks planted in RAG corpora, and that about 1% character-level perturbations get them ranked again. Treat retrieved text as untrusted input.

## Questions

1. Write $p(y\mid x)$ for RAG-Sequence and RAG-Token. Which one can a standard beam search decode, and why not the other?
2. Why does the paper keep the document encoder frozen, and what would updating it cost?
3. Derive the gradient of the RAG-Sequence loss with respect to the retrieval logit $s_z$. What does it push the retriever to do?
4. For a classification task such as FEVER, show that RAG-Sequence and RAG-Token give the same probability.
5. Table 6 shows BM25 beating the learned retriever on FEVER. Give one reason, and say what it implies for a scientific-claim dataset such as SciFact.

<details><summary>Answers</summary>

1. RAG-Sequence: $\sum_z p_\eta(z\mid x)\prod_i p_\theta(y_i\mid x,z,y_{<i})$. RAG-Token: $\prod_i\sum_z p_\eta(z\mid x)p_\theta(y_i\mid x,z,y_{<i})$. RAG-Token factorizes over tokens, so the mixture $p'_\theta(y_i\mid x, y_{<i})$ is an ordinary next-token distribution and beam search applies (§2.5). RAG-Sequence's probability of a prefix does not determine the probability of its extensions (the passage weights change as tokens arrive), so the paper runs a beam per passage and adds forward passes for hypotheses missing from some beams ("Thorough Decoding"), or assumes their probability is zero ("Fast Decoding").
2. Every update to $\mathrm{BERT}_d$ changes all 21M document vectors, so the MIPS index would have to be recomputed periodically, as REALM does during pretraining (§2.4). The authors found that fine-tuning only the query encoder and the generator was enough. The cost of updating would be re-encoding the corpus and rebuilding the HNSW index many times during training.
3. Let $\ell_z = \log p_\eta(z\mid x) + \log p_\theta(y\mid x,z)$, so the loss is $L = -\log\sum_z e^{\ell_z}$. With $\log p_\eta(z\mid x) = s_z - \log\sum_{z'} e^{s_{z'}}$, the derivative is $\partial L/\partial s_z = -\pi_z + p_\eta(z\mid x)\sum_{z'}\pi_{z'} = p_\eta(z\mid x) - \pi_z$, where $\pi_z = p(z\mid x, y)$ is the posterior. Gradient descent raises $s_z$ for passages whose posterior exceeds their prior, meaning those that explained the answer better than the retriever expected, and lowers the rest. Exercise 10's last test checks this identity with autograd.
4. With $N = 1$, both formulas are $\sum_z p_\eta(z\mid x)\,p_\theta(y_1\mid x,z)$: the product has one factor, so the sum can sit outside or inside it.
5. FEVER claims are short and full of entity names (people, films, places), and the evidence page usually contains those exact names, which BM25 matches exactly while a dense encoder may blur them. SciFact claims are similar: they name genes, drugs and cell types. Expect BM25 to be competitive there, and expect a hybrid of BM25 and dense retrieval to beat either alone, which your Week 20 build measures.

</details>
