# An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale

**Alexey Dosovitskiy et al., ICLR 2021** · [arXiv:2010.11929](https://arxiv.org/abs/2010.11929) · Week [w19](../weeks/w19/README.md) · Exercise: `weeks/w19/exercises.py` #1 (also #2, #3, #9)

> **Why it matters:** it showed that a plain transformer over image patches, with almost no vision-specific design, beats the best CNNs once it is pretrained on enough data. Nearly every 2026 vision encoder, and so every VLM, descends from it.

## Reading map (~1.5 h)

Section numbers and titles are copied from the paper (arXiv v2). Equations (1)–(4) are in §3.1 and (5)–(8) in Appendix A.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Skim | The claim: large-scale training trumps inductive bias |
| §2 Related Work | Skip | |
| §3.1 Vision Transformer (ViT), with Fig. 1 | Read | Eqs. (1)–(4), *Inductive bias*, *Hybrid Architecture*. Exercise 1 is eq. (1) |
| §3.2 Fine-tuning and Higher Resolution | Read | Zero-init head, 2-D interpolation of position embeddings (Exercise 3) |
| §4.1 Setup, Table 1 | Skim | Datasets (ImageNet, ImageNet-21k, JFT-300M) and the B/L/H shapes (Exercise 2) |
| §4.2 Comparison to State of the Art, Table 2 | Read | Accuracy and TPUv3-core-days next to BiT and Noisy Student |
| §4.3 Pre-training Data Requirements, Fig. 3–4 | Read | The crossover: CNNs win on small data, ViT on large |
| §4.4 Scaling Study, Fig. 5 | Skim | Performance against pretraining compute |
| §4.5 Inspecting Vision Transformer, Fig. 7 | Read | Embedding filters, position-embedding similarity, mean attention distance (Exercise 9) |
| §4.6 Self-supervision | Skim | Masked patch prediction: 79.9% on ImageNet, 4% behind supervised |
| Appendix A Multihead Self-attention | Read | Eqs. (5)–(8), the attention you count in Exercise 2 |
| D.3 Head Type and class token, Fig. 9 | Skim | `[class]` token vs global average pooling: equal, with different learning rates |
| D.4 Positional Embedding, Table 8 | Read | No position embedding 0.614, 1-D 0.642, 2-D 0.640 |
| D.7 Attention Distance, Fig. 11 | Read | How Exercise 9's metric behaves per layer and head |
| B, C, D.1–D.2, D.5–D.6, D.8–D.10 | Skip | Training details, extra tables, axial attention |

## The key idea in plain English

Cut an image into 16 × 16 squares, flatten each square, multiply it by one learned matrix, and you have a sentence of "visual words". Feed it, plus a learned `[class]` token and learned position embeddings, to the same transformer encoder BERT uses, and read the answer off the `[class]` token. Nothing tells the model that neighbouring patches are related, so it has to learn locality from data, the way a student who skipped geometry class can still learn it from enough worked problems. With 1.3M ImageNet images that's a handicap; with 303M JFT images it stops mattering, and the transformer's scaling takes over.

## Key equations

$$z_0 = [x_{class};\, x_p^1E;\, x_p^2E;\cdots;\, x_p^NE] + E_{pos},\qquad E\in\mathbb R^{(P^2C)\times D},\ E_{pos}\in\mathbb R^{(N+1)\times D}\tag{1}$$

$$z'_\ell = \mathrm{MSA}(\mathrm{LN}(z_{\ell-1})) + z_{\ell-1},\qquad \ell = 1\dots L\tag{2}$$

$$z_\ell = \mathrm{MLP}(\mathrm{LN}(z'_\ell)) + z'_\ell,\qquad \ell = 1\dots L\tag{3}$$

$$y = \mathrm{LN}(z_L^0)\tag{4}$$

where $x\in\mathbb R^{H\times W\times C}$ is the image, $P$ the patch size, $N = HW/P^2$ the number of patches, $x_p^i\in\mathbb R^{P^2C}$ the $i$-th flattened patch, $D$ the model width, $L$ the depth, MSA multi-head self-attention, LN LayerNorm, and $z_L^0$ the final state of the `[class]` token. Appendix A defines attention: $[q,k,v] = zU_{qkv}$ (5), $A = \mathrm{softmax}(qk^\top/\sqrt{D_h})$ (6), $\mathrm{SA}(z) = Av$ (7), and $\mathrm{MSA}(z) = [\mathrm{SA}_1(z);\dots;\mathrm{SA}_k(z)]U_{msa}$ (8), with $D_h = D/k$ for $k$ heads.

**Shape walk-through, ViT-B/16 at 224 px.** $(224, 224, 3)$ → 14 × 14 = 196 patches of 768 values → $E$ maps 768 → 768 → prepend `[class]`: $(197, 768)$ → 12 blocks with 12 heads of $D_h = 64$ and MLP width 3,072 → $y\in\mathbb R^{768}$. That's 86,567,656 parameters with a 1,000-class head and 35.1 GFLOPs per image counting 2 FLOPs per multiply-accumulate (17.6 G multiply-accumulates, the number vision papers call "FLOPs"). Derivation in [notes §2](../weeks/w19/notes.md#2-counting-parameters-and-flops).

## What to notice in the results

- **Table 2:** ViT-H/14 pretrained on JFT-300M reaches 88.55% on ImageNet for 2.5k TPUv3-core-days, against 9.9k for BiT-L and 12.3k for Noisy Student. ViT-L/16 on the public ImageNet-21k takes 0.23k core-days. The claim is about accuracy *per unit of compute*, not only accuracy.
- **Fig. 3 and 4:** the crossover. Pretrained on ImageNet-1k, ViT-L does worse than ViT-B and both trail BiT; on ImageNet-21k they tie; on JFT-300M the large ViTs win. Fig. 4 shows the same with random JFT subsets of 9M to 300M images.
- **Fig. 7 (center):** learned 1-D position embeddings end up encoding 2-D distance, with row and column structure, which is why 2-D-aware embeddings didn't help (Table 8).
- **Fig. 7 (right) and Fig. 11:** some heads are global from the first layer, others local; attention distance grows with depth.

## 🏢 Internal pairing

[*An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, on Broadcast](https://broadcast.amazon.com/videos/302339) 🏢: a team reading-group presentation of this paper, about 30 minutes by its transcript (4,600 words; Broadcast shows no running time), with 10 minutes of transformer background and a Q&A on data requirements and compute. Watch it critically: it says ImageNet-21k has "21 K images", but it has 21k *classes* and 14M images (§4.1). Searched 2026-12-08.

## Since then (as of December 2026)

- **Data efficiency without JFT:** DeiT trained ViTs on ImageNet-1k alone with strong augmentation and distillation ([arXiv:2012.12877](https://arxiv.org/abs/2012.12877)); masked autoencoders made self-supervised pretraining work for ViTs, the idea §4.6 left open ([arXiv:2111.06377](https://arxiv.org/abs/2111.06377)).
- **Any resolution:** NaViT packs patches from images of any aspect ratio into one sequence ([arXiv:2307.06304](https://arxiv.org/abs/2307.06304)), the native-resolution processing that 2026 VLMs use.
- **Prefix tokens:** large ViTs park attention on a few high-norm background patches; adding learned register tokens fixes the artifacts ([arXiv:2309.16588](https://arxiv.org/abs/2309.16588)), and a November 2026 study shows token pruning fails unless such sink tokens are kept ([arXiv:2611.31025](https://arxiv.org/abs/2611.31025)).
- **The encoders VLMs use:** SigLIP 2 ([arXiv:2502.14786](https://arxiv.org/abs/2502.14786)) and DINOv3 ([arXiv:2508.10104](https://arxiv.org/abs/2508.10104)) are plain ViTs trained with better objectives; the architecture of eq. (1)–(4) has barely changed.
- **Back to convolutions, partly:** LFM3 (Nov 2026) replaces 8 of 14 encoder layers with gated 2-D convolutions to cut compute on edge devices ([arXiv:2612.00514](https://arxiv.org/abs/2612.00514)).

## Questions

1. Why is the patch embedding of eq. (1) the same as a convolution with kernel size and stride $P$, and in what order must a patch be flattened to reuse a conv weight?
2. ViT-B/16 and ViT-B/32 have almost the same parameter count. Why does B/16 cost about four times the FLOPs?
3. You fine-tune a 224 px ViT-B/16 at 384 px. What breaks, and how does §3.2 fix it?
4. Read Fig. 3: why does ViT-L lose to ViT-B when pretrained on ImageNet-1k, and what does that say about inductive bias?
5. Table 8: no position embedding scores 0.614 and 1-D embeddings 0.642. Why is the gap so small for a model that otherwise sees a bag of patches?

<details><summary>Answers</summary>

1. Each patch is multiplied by the same matrix $E$, and patches don't overlap: that's a convolution whose filters are the columns of $E$, applied with stride $P$. A conv weight has shape $(D, C, P, P)$, so flatten each patch in $(C, P, P)$ order (channel first) and list patches in row-major order over the grid.
2. The blocks have the same width and depth, and only the patch embedding and position table depend on $P$, so parameters are nearly equal (86.6M vs 88.2M with heads). FLOPs scale with tokens: 197 vs 50, about 4× for the linear parts and 16× for the small attention part.
3. The sequence grows from 197 to 577 tokens and the learned position table has 196 grid rows, not 576. ViT reshapes the grid rows to 14 × 14, interpolates them in 2-D to 24 × 24 according to their image location, and keeps the `[class]` row. The classifier head is replaced by a zero-initialized one.
4. With little data, the larger, assumption-free model overfits: it must learn locality and translation structure that a CNN gets for free. The bias that helps on small data becomes unnecessary, and slightly limiting, with enough data.
5. Patches are 16 × 16 pixels, so each one already carries local structure, and the `[class]` token can classify much of ImageNet from a bag of such patches. Position helps by about 3 points; how it's encoded (1-D, 2-D, relative) barely matters at this resolution, because the learned 1-D table learns 2-D structure (Fig. 7 center).

</details>
