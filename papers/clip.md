# Learning Transferable Visual Models From Natural Language Supervision

**Alec Radford et al. (OpenAI), ICML 2021** · [arXiv:2103.00020](https://arxiv.org/abs/2103.00020) · Week [w19](../weeks/w19/README.md) · Exercise: `weeks/w19/exercises.py` #4 (also #5, #8)

> **Why it matters:** CLIP turned 400M web image-caption pairs into a vision encoder you can point at any list of class names, with no labelled training images. Its image tower is the eyes of the first open VLMs (LLaVA), its loss is the template for SigLIP, and zero-shot evaluation became the default test of a vision model.

## Reading map (~1.75 h)

Section numbers and titles are copied from the paper. The paper has **no numbered equations**: the loss is the Figure 3 pseudocode, so the equations below are tagged by section (`§2.3`).

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction and Motivating Work | Skim | Why natural-language supervision, and why earlier attempts (11.5% zero-shot ImageNet) stalled |
| §2.1 Natural Language Supervision | Skim | |
| §2.2 Creating a Sufficiently Large Dataset | Read | WIT: 400M pairs from 500,000 queries, class-balanced up to 20,000 pairs per query |
| §2.3 Selecting an Efficient Pre-Training Method, Fig. 2 and Fig. 3 | Read | Contrastive beats predictive: 4× over bag-of-words, which is 3× over a transformer captioner. Fig. 3 is Exercise 4 |
| §2.4 Choosing and Scaling a Model | Read | The ViT tweak (an extra LayerNorm before the transformer), the 63M-parameter text transformer, [EOS] features |
| §2.5 Training | Read | Batch 32,768, 32 epochs, temperature initialized to 0.07 and clipped at 100, sharded similarities |
| §3.1.1–3.1.3 | Skim | What "zero-shot" means here; 76.2% on ImageNet, matching a ResNet-50 |
| §3.1.2 Using CLIP for Zero-Shot Transfer | Read | The classifier is logistic regression whose weights come from the text encoder (Exercise 8) |
| §3.1.4 Prompt Engineering and Ensembling, Fig. 4 | Read | Polysemy, "a photo of a {label}.", 80-prompt ensembles in embedding space |
| §3.1.5 Analysis of Zero-Shot CLIP Performance, Fig. 5 | Skim | Zero-shot beats a ResNet-50 linear probe on 16 of 27 datasets; weak on specialized tasks |
| §3.2 Representation Learning, Fig. 10 | Skim | Linear probes; App. A.3 for the protocol your build uses |
| §3.3 Robustness to Natural Distribution Shift, Fig. 13–14 | Skim | Zero-shot closes the "robustness gap" by up to 75% |
| §4 Comparison to Human Performance | Skip | |
| §5 Data Overlap Analysis | Skim | How they checked test-set contamination |
| §6 Limitations | Read | About 1000× more compute to reach state of the art zero-shot; poor on abstract and out-of-distribution tasks |
| §7 Broader Impacts, §8 Related Work | Skim | |
| Tables 10 and 11 (appendix) | Look up | ViT-B/32 on Oxford-IIIT Pets: 90.0 linear probe, 87.0 zero-shot, your build's targets |

## The key idea in plain English

Instead of labelling images with 1,000 fixed classes, learn from the captions people already wrote. Train an image encoder and a text encoder together on a matching game: in a batch of $N$ pairs, each image must pick out its own caption among $N$, and each caption its own image. After 400M pairs, the shared space knows what "a photo of a Bengal cat" looks like, so any list of class names, turned into sentences and embedded, becomes a classifier. It's like learning a language from subtitled films rather than from a dictionary: messier supervision, but vastly more of it, and you can describe things no dictionary listed.

## Key equations

Let $I_f\in\mathbb R^{d_i}$ and $T_f\in\mathbb R^{d_t}$ be the image and text features, $W_i, W_t$ the learned projections, and

$$u_k = \frac{W_i^\top I_{f,k}}{\lVert W_i^\top I_{f,k}\rVert},\qquad v_k = \frac{W_t^\top T_{f,k}}{\lVert W_t^\top T_{f,k}\rVert},\qquad S_{kj} = e^{t}\,u_k^\top v_j \tag{§2.3, Fig. 3}$$

the joint embeddings and the $N\times N$ logits, with $t$ the learned log-temperature ($e^t$ initialized to $1/0.07$ and clipped at 100, §2.5). The loss is the mean of the image→text and text→image cross-entropies with the diagonal as targets:

$$\mathcal L = \frac12\left[\frac1N\sum_{k}\Big(-S_{kk} + \log\sum_j e^{S_{kj}}\Big) + \frac1N\sum_{j}\Big(-S_{jj} + \log\sum_k e^{S_{kj}}\Big)\right]\tag{§2.3}$$

Its gradient with respect to the logits is $(\mathrm{softmax}_{rows}(S) - I + \mathrm{softmax}_{cols}(S) - I)/(2N)$, derived in full through the normalization in [notes §4.3](../weeks/w19/notes.md#43-the-gradient-by-hand). Zero-shot prediction (§3.1.2) for $K$ classes with normalized prompt embeddings $w_1,\dots,w_K$:

$$p(y = c\mid x) = \frac{\exp(e^t\,u^\top w_c)}{\sum_{c'}\exp(e^t\,u^\top w_{c'})}\tag{§3.1.2}$$

**Worked example.** Two pairs with $S = \begin{pmatrix}0.7071 & 0\\ 0.7071 & 1\end{pmatrix}$ at scale 1: the row losses are 0.4009 and 0.5574, the column losses 0.6931 and 0.3133, and $\mathcal L = 0.4912$. The second text is equally close to both images, which only the column loss sees. Notes §4.1 runs this.

## What to notice in the results

- **Fig. 2:** zero-shot ImageNet accuracy against images processed. The contrastive objective reaches the bag-of-words predictor's accuracy with 4× fewer images; predicting the exact caption with a transformer is 3× slower still.
- **Fig. 4:** prompt engineering and ensembling add almost 5 points on average across 36 datasets, "similar to the gain from using 4 times more compute", and free once the class embeddings are cached.
- **Fig. 5:** zero-shot CLIP against a linear probe on ResNet-50 features: big wins on Stanford Cars and Food101, losses of over 10 points on Flowers102 and FGVC Aircraft, and on specialized tasks like satellite images and tumour detection.
- **Fig. 13:** on ImageNet distribution shifts (sketches, ObjectNet, ImageNet-A), zero-shot CLIP's accuracy falls far less than an ImageNet-trained model's of the same ImageNet accuracy, but Fig. 14 shows that fine-tuning on ImageNet gives some of that robustness back.

## 🏢 Internal pairing

[*PARS ML Reading Group: Learning Transferable Visual Models From Natural Language Supervision*, on Broadcast](https://broadcast.amazon.com/videos/285999) 🏢: a team reading-group walkthrough of this paper from shortly after it came out, introduced next to DALL·E; about 30 minutes by its transcript (Broadcast shows no running time). Searched 2026-12-08.

## Since then (as of December 2026)

- **Open data and models:** ALIGN scaled the same idea to over one billion noisier alt-text pairs ([arXiv:2102.05918](https://arxiv.org/abs/2102.05918)); OpenCLIP reproduced CLIP on LAION and measured its scaling laws ([arXiv:2212.07143](https://arxiv.org/abs/2212.07143)); MetaCLIP reconstructed CLIP's data curation ([arXiv:2309.16671](https://arxiv.org/abs/2309.16671)) and Data Filtering Networks showed that filtering matters as much as scale ([arXiv:2309.17425](https://arxiv.org/abs/2309.17425)).
- **The loss:** SigLIP replaced the softmax with per-pair sigmoids, so batches shard without a global normalizer ([arXiv:2303.15343](https://arxiv.org/abs/2303.15343)); SigLIP 2 added captioning and dense objectives ([arXiv:2502.14786](https://arxiv.org/abs/2502.14786)). SigMI (Nov 2026) shows that such sigmoid models estimate pointwise mutual information, up to a correction for the class prior ([arXiv:2612.00292](https://arxiv.org/abs/2612.00292)).
- **As a VLM encoder:** LLaVA and LLaVA-1.5 put a frozen CLIP ViT-L/14 in front of an LLM ([arXiv:2310.03744](https://arxiv.org/abs/2310.03744)); PaliGemma switched to SigLIP ([arXiv:2407.07726](https://arxiv.org/abs/2407.07726)).
- **Current dual encoders:** Clipstral (Nov 2026) is a 1.2B open-weight image, video and multilingual text embedder that works at native resolution from 224 to 1,036 px and introduces a fine-detail zero-shot benchmark on which every model tested scores within 10 points of chance on full images ([arXiv:2611.40240](https://arxiv.org/abs/2611.40240)).

## Questions

1. Why does CLIP use a contrastive objective instead of predicting the caption, and what does Fig. 2 measure?
2. Why must the temperature be learned and why must it be clipped?
3. Why is zero-shot CLIP "logistic regression", and what plays the role of the weights?
4. Why ensemble prompts in embedding space rather than averaging predicted probabilities?
5. CLIP's pretraining batch is 32,768. Why does a contrastive model want such big batches, and what made them affordable in §2.5?

<details><summary>Answers</summary>

1. Predicting the exact words of a caption is a much harder task than recognizing which caption fits, and most of its difficulty (wording, style) is irrelevant to vision. Fig. 2 plots zero-shot ImageNet accuracy against the number of images processed: the contrastive model reaches the same accuracy as the bag-of-words predictor with 4× fewer images.
2. Logits are cosines in $[-1, 1]$; without a scale the softmax can't become confident. Learning $t$ lets the model sharpen as embeddings separate. Without the clip at 100 the scale can grow until the softmax is a hard max, gradients collapse onto the top negative and training becomes unstable.
3. The prediction is $\mathrm{softmax}(e^t\,Wu)$, a linear classifier with no bias over L2-normalized inputs and weights, at temperature $e^{-t}$. The weight rows are the normalized text embeddings of the class prompts: the text encoder is a hypernetwork that writes the classifier.
4. The averaged, renormalized embedding gives one weight vector per class, computed once and cached, so the ensemble costs nothing per image; averaging probabilities needs $T$ forward comparisons per image. Normalizing each prompt before averaging stops one prompt with a large norm from dominating.
5. Each image's negatives are the other $N - 1$ captions in the batch, so a bigger batch gives more and harder negatives and a higher ceiling ($\log N$) on the information the loss can capture. §2.5: mixed precision, gradient checkpointing, half-precision Adam statistics and stochastically rounded text-encoder weights, and similarities sharded so each GPU computes only the rows it needs for its local embeddings.

</details>
