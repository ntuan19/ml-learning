# Attention Is All You Need

**Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser and Illia Polosukhin, NIPS 2017** · [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) (v7, August 2023, 15 pages) · Week [w07](../weeks/w07/README.md) · Exercise: `weeks/w07/exercises.py` #1 (eq. 3), #2 (§3.5), #3 (eq. 1), #4 (§5.4), #6 (§3.2.2)

> **Why it matters:** It threw out recurrence and convolution and built a translation model from attention, per-position feed-forward layers, residuals and LayerNorm alone. Every large language model, vision transformer and speech model you will meet in this course is a descendant of this 15-page paper.

## Reading map (~1 h)

Section numbers and titles are copied from the paper. It numbers only three equations (1–3); this guide cites everything else by section.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction, §2 Background | Skim | The motivation: recurrence is sequential, so it can't use the parallel hardware; earlier convolutional models need many layers to connect distant positions |
| §3 Model Architecture, Fig. 1 | Study | The encoder-decoder picture. Trace one sentence through it with a finger |
| §3.1 Encoder and Decoder Stacks | Read | $N = 6$ layers, $d_{\text{model}} = 512$, $\mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))$ (Post-LN), and the decoder's masking plus the one-position shift of the outputs |
| §3.2 Attention, §3.2.1 Scaled Dot-Product Attention, Fig. 2 | Read with a pen | Eq. 1 and footnote 4, the variance argument for $1/\sqrt{d_k}$. Exercise 3 |
| §3.2.2 Multi-Head Attention | Read with a pen | The projection shapes and $h = 8$, $d_k = d_v = 64$. Exercise 6 |
| §3.2.3 Applications of Attention in our Model | Read | The three uses: encoder self-attention, masked decoder self-attention, encoder-decoder (cross) attention |
| §3.3 Position-wise Feed-Forward Networks | Read | Eq. 2, inner width 2048 |
| §3.4 Embeddings and Softmax | Read | Weight tying between the two embeddings and the output layer, and the $\sqrt{d_{\text{model}}}$ scale |
| §3.5 Positional Encoding | Read with a pen | The sinusoids and the claim that $PE_{pos+k}$ is a linear function of $PE_{pos}$ (notes §5 proves it). Exercise 2 |
| §4 Why Self-Attention, Table 1 | Read | Per-layer cost, sequential operations and path length for self-attention, recurrent and convolutional layers |
| §5 Training: §5.1 Training Data and Batching, §5.2 Hardware and Schedule | Skim | WMT 2014, about 25,000 source and 25,000 target tokens per batch, 8 P100 GPUs, 12 hours for the base model |
| §5.3 Optimizer | Read | Eq. 3, the warmup schedule. Exercise 1 |
| §5.4 Regularization | Read | Residual dropout 0.1 and label smoothing 0.1. Exercise 4 |
| §6.1 Machine Translation, Table 2 | Read | The headline BLEU scores and the training cost in FLOPs; beam 4, length penalty 0.6 (Exercise 8) |
| §6.2 Model Variations, Table 3 | Study | The ablations: heads, $d_k$, size, dropout, label smoothing, learned positions |
| §6.3 English Constituency Parsing, Table 4 | Skim | The architecture transfers to a different task |
| §7 Conclusion | Skim | |
| Attention Visualizations (Figs. 3–5) | Look | Heads that follow long-distance dependencies and resolve pronouns |

## The key idea in plain English

To translate a word you need to look at other words: the source word it comes from, the words that agree with it, the pronoun's antecedent. A recurrent network passes that information along one step at a time, like a message whispered down a line of people, so distant words arrive late and garbled and nothing can run in parallel. The Transformer lets every position look at every other position directly, in one step, through attention: each position emits a query, matches it against every position's key, and takes a weighted average of their values. Several such heads run side by side, each free to track a different relationship. A small feed-forward network then processes each position on its own. Stacking six of these layers, with residual connections and LayerNorm to keep the deep stack trainable and sinusoidal codes to tell positions apart, beat every earlier translation model at a fraction of the training cost.

## Key equations

**Scaled dot-product attention** (§3.2.1):

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V \tag{1}$$

$Q \in \mathbb{R}^{L\times d_k}$ holds $L$ queries, $K \in \mathbb{R}^{S\times d_k}$ and $V\in\mathbb{R}^{S\times d_v}$ hold $S$ keys and values, and the softmax normalizes each row. Footnote 4: if the components of $q$ and $k$ are independent with mean 0 and variance 1, then $q\cdot k$ has mean 0 and variance $d_k$, so dividing by $\sqrt{d_k}$ keeps the scores at unit scale. Masked positions get $-\infty$ before the softmax (§3.2.3).

**Multi-head attention** (§3.2.2, unnumbered):

$$\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\,W^O,\qquad \mathrm{head}_i = \mathrm{Attention}(QW_i^Q, KW_i^K, VW_i^V)\tag{§3.2.2}$$

with $W_i^Q, W_i^K \in \mathbb{R}^{d_{\text{model}}\times d_k}$, $W_i^V \in \mathbb{R}^{d_{\text{model}}\times d_v}$, $W^O\in\mathbb{R}^{hd_v\times d_{\text{model}}}$, $h = 8$ and $d_k = d_v = d_{\text{model}}/h = 64$.

**Feed-forward network** (§3.3), applied to each position separately:

$$\mathrm{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2 \tag{2}$$

with $d_{\text{model}} = 512$ in and out and an inner width $d_{ff} = 2048$.

**Positional encoding** (§3.5, unnumbered), for position $pos$ and dimension pair $i$:

$$PE_{(pos,2i)} = \sin\!\left(pos/10000^{2i/d_{\text{model}}}\right),\qquad PE_{(pos,2i+1)} = \cos\!\left(pos/10000^{2i/d_{\text{model}}}\right)\tag{§3.5}$$

The wavelengths run from $2\pi$ to $10000\cdot2\pi$.

**Learning-rate schedule** (§5.3), with Adam ($\beta_1 = 0.9$, $\beta_2 = 0.98$, $\epsilon = 10^{-9}$):

$$\mathrm{lrate} = d_{\text{model}}^{-0.5}\cdot\min\!\left(\mathrm{step\_num}^{-0.5},\ \mathrm{step\_num}\cdot\mathrm{warmup\_steps}^{-1.5}\right)\tag{3}$$

with $\mathrm{warmup\_steps} = 4000$: a linear rise, then decay as $1/\sqrt{\text{step}}$.

**Shape walk-through** for the base model, one sentence of $n = 20$ tokens: the embedding gives `(20, 512)`; each of the 8 heads projects to `(20, 64)` queries, keys and values; the scores are `(20, 20)` per head; each head outputs `(20, 64)`; concatenation gives `(20, 512)`; $W^O$ maps back to `(20, 512)`; the FFN goes `(20, 512) → (20, 2048) → (20, 512)`.

## What to notice in the results

- **Table 2:** the big model reaches 28.4 BLEU on English-German and 41.8 on English-French (newstest2014), and the base model's 27.3 already beats every earlier single model and ensemble on English-German at an estimated $3.3\times10^{18}$ training FLOPs. Note that v7's §6.1 text says 41.0 for English-French while Table 2 says 41.8: read the table and the text against each other.
- **Table 3 (A):** at constant computation, 1 head scores 24.9 dev BLEU, 8 heads 25.8, 16 heads 25.8 and 32 heads 25.4. Heads help, up to a point.
- **Table 3 (B):** shrinking $d_k$ to 16 hurts (25.1), which the authors read as "determining compatibility is not easy".
- **Table 3 (D):** without label smoothing dev perplexity is better (4.67 against the base model's 4.92) but BLEU is worse (25.3 against 25.8): the metric you optimize isn't the metric you report.
- **Table 3 (E):** learned position embeddings instead of sinusoids give 25.7 against 25.8. The paper keeps sinusoids hoping they extrapolate to longer sequences.
- **Table 1:** self-attention costs $O(n^2\cdot d)$ per layer against $O(n\cdot d^2)$ for a recurrent layer, but needs $O(1)$ sequential steps and has path length $O(1)$ against $O(n)$.

## 🏢 Internal pairing

[Broadcast: *Attention is all you need*](https://broadcast.amazon.com/videos/1998793) 🏢: an internal walkthrough of this paper that traces tensor shapes through every stage and ties the math to PyTorch snippets, covering multi-head attention, positional encodings, residuals, LayerNorm and masking. The page shows no duration; the transcript runs about 7,800 words, roughly 50 minutes. Optional, after you have read the paper yourself.

## Since then (as of December 2026)

- **Pre-LN replaced Post-LN.** GPT-2 (2019) moved the LayerNorm inside the residual branch; Xiong et al. (2020, [arXiv:2002.04745](https://arxiv.org/abs/2002.04745)) explain why that removes the need for warmup (Week 7 skim card).
- **One stack, not two.** Decoder-only models (GPT) and encoder-only models (BERT, [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)) each keep half of the architecture; T5 ([arXiv:1910.10683](https://arxiv.org/abs/1910.10683)) kept the encoder-decoder and cast every task as text to text.
- **Positions.** Rotary embeddings (RoFormer, [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)) rotate queries and keys so scores depend on relative offsets; a July 2026 paper argues, with proofs on a minimal retrieval task, that this equivariance is why rotary models extrapolate and learned absolute positions don't ([arXiv:2607.18759](https://arxiv.org/abs/2607.18759)).
- **The KV cache.** Multi-query attention ([arXiv:1911.02150](https://arxiv.org/abs/1911.02150)), grouped-query attention ([arXiv:2305.13245](https://arxiv.org/abs/2305.13245)) and multi-head latent attention (DeepSeek-V2, [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)) shrink it; DeepSeek-V4.1-Flash reports 890 bytes per token of global cache ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969)).
- **Kernels.** FlashAttention ([arXiv:2205.14135](https://arxiv.org/abs/2205.14135)) computes eq. 1 exactly without materializing the score matrix; in September 2026, a late-training gradient blow-up in BF16 FlashAttention-3 was traced to a fused multiply-add in the forward softmax and to BF16 rounding that breaks the zero row sums of the backward's score gradient ([arXiv:2609.34272](https://arxiv.org/abs/2609.34272)).
- **Changing the block itself.** A sigmoid gate on each head's output was reported to improve stability and mitigate attention sinks ([arXiv:2505.06708](https://arxiv.org/abs/2505.06708)), though a 2026 small-model study did not reproduce the sink effect ([arXiv:2609.08574](https://arxiv.org/abs/2609.08574)); Attention Residuals replace the fixed residual sum with attention over earlier layers ([arXiv:2603.15031](https://arxiv.org/abs/2603.15031)) and power Kimi K3, a 2.8T-parameter open model ([arXiv:2607.24653](https://arxiv.org/abs/2607.24653)).

## Questions

1. Why scale the scores by $1/\sqrt{d_k}$ rather than $1/d_k$, and what would each choice do to the attention weights as $d_k$ grows?
2. Table 3 (A) varies the number of heads "keeping the amount of computation constant". Why does 1 head of width 512 cost about the same as 8 heads of width 64?
3. Using Table 1, when is a self-attention layer cheaper in FLOPs than a recurrent layer? Is it cheaper for $n = 1024$ and $d = 512$? Why might you still prefer it?
4. In Table 3, label smoothing makes dev perplexity worse but BLEU better. How can both be true?
5. What is the peak learning rate of eq. 3 for the base model, and at which step? Why would a Post-LN Transformer need this warmup at all?

<details><summary>Answers</summary>

1. With unit-variance components, $q\cdot k$ has standard deviation $\sqrt{d_k}$, so dividing by $\sqrt{d_k}$ gives unit-variance scores at every width. Unscaled, the softmax saturates as $d_k$ grows: the weights become nearly one-hot and their gradients vanish. Dividing by $d_k$ over-corrects: the scores' standard deviation becomes $1/\sqrt{d_k}$, so the weights approach uniform and attention can't focus.
2. The projections cost the same, because 8 heads of 64 columns are one $512\times512$ matrix cut into blocks. The scores cost $2n^2d_k$ per head, and $8\times64 = 1\times512$, so they cost the same too. Only the softmax runs 8 times, on $n^2$ numbers each, which is small next to the matmuls. At 32 heads of 16, each head's keys are too narrow to match well, and BLEU drops to 25.4.
3. Self-attention costs $O(n^2d)$ against $O(nd^2)$, so it is cheaper when $n < d$. At $n = 1024$, $d = 512$: $n^2d \approx 5.4\times10^8$ against $nd^2 \approx 2.7\times10^8$ multiply-adds, so the recurrent layer does half the arithmetic. But the recurrent layer needs 1,024 sequential steps, while self-attention runs as a few large matmuls that keep a GPU busy, and any two positions are one step apart instead of up to 1,024.
4. Perplexity measures how much probability the model puts on the reference token. Label smoothing caps that confidence on purpose (the best loss is the entropy of the smoothed target, notes §9.1), so perplexity rises. BLEU depends only on which tokens beam search picks. Less overconfident distributions generalize better and rank alternatives more sensibly, so the chosen translations improve.
5. The two branches of the min are equal at step 4000, where $\mathrm{lrate} = (512\cdot4000)^{-0.5} \approx 7.0\times10^{-4}$. Xiong et al. show that in Post-LN the gradients of the parameters near the output are large at initialization, $O(d\sqrt{\ln d})$ for the last FFN layer whatever the depth, so a full learning rate in the first steps can blow training up; warmup keeps the early updates small until the gradients settle.

</details>
