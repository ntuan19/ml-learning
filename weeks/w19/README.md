# Week 19 · ViT, CLIP and vision-language models

> **Phase 5: Beyond text** · ~40 h · [← Week 18](../w18/README.md) · [Week 20 →](../w20/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w19`

> 💡 **Big idea:** Cut an image into patches and it becomes a sentence a transformer can read. Train that transformer to match photos with their captions and its embeddings line up with language, so any list of class names becomes a classifier. Then translate its patch embeddings into a language model's word space with a small projector and the LM can talk about the picture, like dubbing a film: the vision model already understands the scene, the projector is the interpreter.

🎯 **By Sunday you can:**
1. Count a ViT's parameters and forward FLOPs exactly (ViT-B/16 at 224 px: 86,567,656 parameters, 35.1 GFLOPs) and pass `pytest weeks/w19 -k "patchify or vit_ or interpolate_pos_embed"`.
2. Derive the gradient of CLIP's symmetric InfoNCE loss through the temperature and the L2 normalization, and implement it with no autograd (Exercise 5).
3. Explain why SigLIP's sigmoid loss can be computed block by block across devices while CLIP's softmax can't, and implement the chunked version without building the $N\times N$ matrix (Exercise 7).
4. Splice image tokens into a language model's input and mask its labels so that only the caption and its EOS are trained (Exercise 10 and debug drill D2).
5. Reach the CLIP paper's Oxford-IIIT Pets numbers with a released ViT-B/32: **zero-shot ≥ 0.860 and linear probe ≥ 0.885** mean per-class accuracy, and train a LLaVA-style projector whose image tokens lower the caption loss and pick the right image out of ten with **recall@1 ≥ 0.20**.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (CS231n L8, L12, L16 4 h; paper videos 1.5 h; Umar Jamil's VLM build, selected chapters 2.25 h; 🏢 time-box or free alternative 1.25 h) | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build (CS231n A3 Q2 3 h, Q4 3 h, build 9 h) | 15 |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [CS231n Spring 2025, Lecture 8, *Attention and Transformers*](https://www.youtube.com/watch?v=RQowiOF_FvQ) 🆓 ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16), 66 min) | Attention, the transformer block, and the Vision Transformer as a model of images | 1.25 h |
| ⭐ | [CS231n Spring 2025, Lecture 12, *Self-Supervised Learning*](https://www.youtube.com/watch?v=4howBU7THbM) 🆓 (75 min) | Pretext tasks, contrastive learning (SimCLR, MoCo), DINO: the lecture behind A3 Q2 and Q4 | 1.5 h |
| ⭐ | [CS231n Spring 2025, Lecture 16, *Vision and Language*](https://www.youtube.com/watch?v=mQOK0Mfyrkk) 🆓 (70 min) | CLIP-style models and multimodal LMs, the week's main topic | 1.25 h |
| | [Yannic Kilcher, *An Image is Worth 16x16 Words* (Paper Explained)](https://www.youtube.com/watch?v=TrdevFK_am4) 🆓 (30 min) | A walk through the ViT paper's figures; watch after Monday's reading | 0.5 h |
| | [Yannic Kilcher, *OpenAI CLIP: ConnectingText and Images* (Paper Explained)](https://www.youtube.com/watch?v=T9XSU0pKX2E) 🆓 (48 min) | The CLIP paper section by section, including prompt engineering and the robustness results | 1 h |
| ⭐ | [Umar Jamil, *Coding a Multimodal (Vision) Language Model from scratch in PyTorch*](https://www.youtube.com/watch?v=vAmKB7iPkWw) 🆓 (5 h 46 min in all) | Only these chapters: 00:05:52–01:20:45 (contrastive learning and CLIP, softmax stability, SigLIP, ViT, coding the SigLIP encoder), 02:15:40–02:40:56 (PaliGemma architecture and its input processor: where the image tokens go), 03:52:05–04:02:45 (image features projection). About 1 h 51 min of video | 2.25 h |
| | 🏢 time-box: two reading-group recordings (see [🏢 Internal](#-internal)), **or** free alternative: [Alec Radford, OpenAI: *CLIP*](https://www.youtube.com/watch?v=3X3EY2Fgp3g) 🆓 (50 min) plus Umar Jamil 05:23:40–05:46:05 (inference code and top-p sampling, 22 min) | One or the other | 1.25 h |
| 🔥 | The rest of Umar Jamil's video | Gemma, KV cache, GQA and RoPE coded from scratch, all review from earlier weeks | (about 3.5 h) |

Total: 9 h.

## 🎓 University assignment

**CS231n Assignment 3 (Spring 2026), Q2 *Self-Supervised Learning for Image Classification* (3 h) and Q4 *CLIP and Dino* (3 h).** [Handout](https://cs231n.github.io/assignments2026/assignment3/) · [Starter code (zip)](https://cs231n.github.io/assignments/2026/assignment3.zip)

You already have the assignment folder on Drive from Week 18's Q3 (`cs231n/assignments/assignment3/`). If not:

```bash
mkdir -p ~/ml-assignments && cd ~/ml-assignments
curl -LO https://cs231n.github.io/assignments/2026/assignment3.zip && unzip assignment3.zip
# upload the assignment3/ folder to Google Drive as cs231n/assignments/assignment3/,
# open Self_Supervised_Learning.ipynb and CLIP_DINO.ipynb in Colab with a GPU runtime
# (Runtime > Change runtime type > T4). Each notebook mounts Drive and installs what it needs.
```

There is no pytest suite; the notebooks are the grader. Every check is printed in a cell, and the gate is that each one passes.

- **Q2, `Self_Supervised_Learning.ipynb` (3 h):** SimCLR on CIFAR-10. You write the augmentation (`compute_train_transform` and `CIFAR10Pair.__getitem__` in `cs231n/simclr/data_utils.py`), then in `cs231n/simclr/contrastive_loss.py` the cosine `sim`, `simclr_loss_naive`, `sim_positive_pairs`, `compute_sim_matrix` and `simclr_loss_vectorized`, then the train loop in `cs231n/simclr/utils.py`. Gate: each "Maximum error" printout is below 1e-07 and `test_sim_matrix` prints "Test passed!"; then the notebook fine-tunes a linear layer with and without SimCLR pretraining and plots both test accuracies, and the pretrained model's best top-1 accuracy must be at least 70% (the notebook's own check), with its curve above the baseline's. Compare `simclr_loss_vectorized` with notes §4: it is CLIP's loss with two augmented views instead of an image and a caption, and $2N - 2$ negatives per row.
- **Q4, `CLIP_DINO.ipynb` (3 h):** in `cs231n/clip_dino.py`, `get_similarity_no_loop` (relative error under 1e-5 against the expected matrix), `clip_zero_shot_classifier` (must print the expected list, `['a person', 'an animal', 'an animal', 'food', ...]`), `CLIPImageRetriever` (top-2 results must match the comments), then DINO attention maps and `DINOSegmentation`, a light model on DINO patch features for DAVIS video segmentation: mean IoU above 0.45 on the first test frame, above 0.50 on the last and above 0.55 over all frames.

CS231n's policy treats generative AI like a collaborator: write every solution yourself, don't use AI tools to substantially complete it, and don't publish your solutions. Exercises 4 and 8 below cover the same ideas from a different angle (CLIP's temperature and both directions of the loss, prompt ensembling), so they don't give the notebook away.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, with every code block run | 2 h |
| ⭐ | [ViT](https://arxiv.org/abs/2010.11929) with [the guide](../../papers/vit.md) | the guide's reading map: §3.1–3.2, §4.2–4.3, §4.5, App. A, D.4, D.7 | 1.5 h |
| ⭐ | [CLIP](https://arxiv.org/abs/2103.00020) with [the guide](../../papers/clip.md) | §2.2–2.5, §3.1.2, §3.1.4, §6, Tables 10–11 | 1.75 h |
| | The three skim cards below | SigLIP, LLaVA, LFM3 | 0.75 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (Dosovitskiy et al., 2020) | deep | [papers/vit.md](../../papers/vit.md) | `exercises.py` #1, #2, #3, #9 |
| Learning Transferable Visual Models From Natural Language Supervision (Radford et al., 2021) | deep | [papers/clip.md](../../papers/clip.md) | `exercises.py` #4, #5, #8 |
| Sigmoid Loss for Language Image Pre-Training (Zhai et al., 2023) | skim | card below | `exercises.py` #6, #7 |
| Visual Instruction Tuning (Liu et al., 2023) | skim | card below | `exercises.py` #10 |
| LFM3 Technical Report (Liquid AI, 2026) | skim | card below | |

**Skim card: Sigmoid Loss for Language Image Pre-Training (SigLIP, 2023).** **What:** replace CLIP's softmax with an independent sigmoid per image-text pair (§3.2), with a learned temperature and bias initialized to $t' = \log 10$ and $b = -10$, and compute it chunk by chunk as devices pass text embeddings around a ring (§3.3, Fig. 1). **Why:** no global normalizer, so memory per device no longer grows with the batch, and the loss works better than the softmax at small batches. **Key result:** a SigLiT model reaches 84.5% zero-shot ImageNet on four TPU-v4 chips in two days (§4.4); for both losses the gains saturate around a 32k batch. **Look at** Algorithm 1 (the whole loss as pseudocode) and §4.9 on the bias term. [arXiv:2303.15343](https://arxiv.org/abs/2303.15343)
- Q1: Why does initializing $b = -10$ matter for a batch of 32k, and what is the prior log-odds of a random pair being positive?
- Q2: Why can CLIP's loss not be computed from $b\times b$ blocks alone, while SigLIP's can?

**Skim card: Visual Instruction Tuning (LLaVA, 2023).** **What:** connect a frozen CLIP ViT-L/14 to the Vicuna LLM with one trainable projection, $H_v = W\cdot Z_v$ (§4.1, eq. 1), and train on 158K instruction-following conversations that text-only GPT-4 wrote from captions and boxes (§3). Training has two stages (§4.2): feature alignment, where only $W$ learns, on 595K filtered CC3M pairs; then end-to-end fine-tuning of $W$ and the LLM. **Why:** it showed that a cheap connector plus generated data gives a usable multimodal chatbot; it's the template for most open VLMs. **Key result:** 85.1% relative score to GPT-4 on its synthetic benchmark, and 92.53% on ScienceQA when combined with GPT-4 as a judge (§5.2). **Look at** eq. (3): the likelihood covers only the answer tokens, which is your label mask in Exercise 10. [arXiv:2304.08485](https://arxiv.org/abs/2304.08485)
- Q1: In stage 1, what is trained and what is frozen, and why do that before stage 2?
- Q2: [LLaVA-1.5](https://arxiv.org/abs/2310.03744) replaced the linear $W$ with a two-layer MLP and moved to 336 px. How many image tokens does a 336 px ViT-L/14 produce, and what does that cost in context?

**Skim card: LFM3 Technical Report (2026), a current open VLM.** **What:** a family of open-weight 2B-class models for phones and laptops sharing one 1.73B backbone; the vision model LFM3-VL-2B uses a 164M-parameter "Liquid vision encoder" (§4.1) in which 8 of 14 layers are gated 2-D convolutions and 6 are bidirectional attention, plus a 25.2M-parameter MLP projector. **Why:** it's this week's architecture with 2026's changes: native aspect ratio and variable resolution, one LM token per 32 × 32 pixel block (64 to 16,384 visual tokens per image, §8.1), and a projector warm-up stage with everything else frozen before joint mid-training (§8.3), exactly LLaVA's stage 1. **Key result:** the encoder matches the Qwen3.5-2B vision encoder's accuracy at 2.2× lower compute, and the VLM averages 71.4 over 62 vision benchmarks. **Look at** Fig. 5 (the architecture) and §8.1's token arithmetic. [arXiv:2612.00514](https://arxiv.org/abs/2612.00514)
- Q1: Convolutions cost linear time in the number of patches, attention quadratic. Why does that matter more for a variable-resolution encoder than for a 224 px ViT-B/16?
- Q2: How many visual tokens does a 1024 × 768 image get at one token per 32 × 32 block, and how does that compare with LLaVA-1.5's 576?

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [*Generative AI Reading Group Session 39 - Qwen-VL, Qwen2-VL*, on Broadcast](https://broadcast.amazon.com/videos/2254554) 🏢 | A reading-group session on the Qwen-VL papers: why fixed 224 px inputs lose detail, and how dynamic resolution and the vision-language connector are built. Pairs with notes §6 and the LFM3 skim card. No length is shown; about 45 min by its transcript | 0.75 h, in the 📺 time-box |
| [*PARS ML Reading Group: Learning Transferable Visual Models From Natural Language Supervision*, on Broadcast](https://broadcast.amazon.com/videos/285999) 🏢 | A team walkthrough of the CLIP paper; pairs with [the CLIP guide](../../papers/clip.md). About 30 min by its transcript | 0.5 h, in the 📺 time-box |
| [*An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, on Broadcast](https://broadcast.amazon.com/videos/302339) 🏢 | A reading-group presentation of the ViT paper with Q&A; about 30 min by its transcript. It misstates ImageNet-21k's size (see [the ViT guide](../../papers/vit.md)) | 🔥 |

MLU's course catalog wasn't searched for this week. The free alternative to the time-box is in 📺 above.

## 🔍 Code reading

**[mlfoundations/open_clip `src/open_clip/loss.py`](https://github.com/mlfoundations/open_clip/blob/24e9429471da1ceb45352c6ffd1596d8deb23dd7/src/open_clip/loss.py)** (pinned 2026-12-08, 817 lines): the losses that train most open CLIP and SigLIP models, with the distributed details your exercises simulate on one process. Read `gather_features` (line 31), `ClipLoss` (line 59), `SigLipLoss` (line 387) and its `forward` (line 494). Answer before checking [notes.md](notes.md#code-reading-answers):
1. Why does `get_ground_truth` add `num_logits * self.rank` to the labels when `local_loss` is set (line 85)?
2. With `gather_with_grad=False`, why does `gather_features` put the local tensor back into the gathered list (line 51), and when is the gradient still exact?
3. Compare `ClipLoss.forward` (lines 123–147) with your `clip_loss`. Where are the exponentiation and the clip at 100 done, and how does that differ from clipping with `min` in the forward?
4. In `SigLipLoss._loss` (lines 429–446), what does `get_ground_truth` build, why does line 445 divide by `image_features.shape[0]`, and why cast the logits to float32 first (line 438)?
5. How do `forward`'s neighbour exchanges with `negative_only=True` map onto your Exercise 7, and what does `_chunked_loss` add on top, including `logits.diagonal(offset=start).neg_()` (line 491)?

## 🧪 Exercises

Run: `pytest weeks/w19 -q` (51 tests, about 2 s) · `python check.py weeks/w19` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `patchify`, `unpatchify` | `exercises.py` | Patch embedding as a strided conv, row-major order (ViT eq. 1) |
| 2 | `vit_num_params`, `vit_forward_flops` | `exercises.py` | Exact parameter and FLOP counts (ViT Table 1), checked with `FlopCounterMode` |
| 3 | `interpolate_pos_embed` | `exercises.py` | 2-D interpolation of position embeddings, prefix tokens kept (ViT §3.2) |
| 4 | `clip_loss` | `exercises.py` | Symmetric InfoNCE with a clipped learned temperature (CLIP §2.3, §2.5) |
| 5 | `clip_loss_backward` | `exercises.py` | The CLIP gradient by hand, through the normalization (notes §4.3) |
| 6 | `siglip_loss` | `exercises.py` | Pairwise sigmoid loss, stable for huge logits (SigLIP §3.2) |
| 7 | `siglip_loss_chunked` | `exercises.py` | The ring-of-devices computation with $b\times b$ blocks (SigLIP §3.3) |
| 8 | `zero_shot_classifier`, `zero_shot_predict` | `exercises.py` | Prompt ensembling in embedding space (CLIP §3.1.4) |
| 9 | `mean_attention_distance` | `exercises.py` | ViT's receptive-field analogue (§4.5, App. D.7) |
| 10 | `build_vlm_inputs` | `exercises.py` | Splice image tokens, build the attention mask and labels (LLaVA): hard |
| D1 | 🐛 Zero-shot pet accuracy is about 0.11 while retrieval looks right; the confusion matrix is a near-permutation | `debug_zero_shot.py` | find and fix the silent bug |
| D2 | 🐛 A captioner trains well but never stops generating at inference | `debug_caption_labels.py` | find and fix the silent bug |

## 🛠 Build: zero-shot CLIP on Pets, then a LLaVA-style projector on a 135M LM

Part A turns 37 breed names into a CLIP ViT-B/32 zero-shot classifier with three prompt styles and fits a linear probe on frozen features. Part B trains a 775K-parameter MLP projector that feeds 49 CLIP patch tokens to a frozen SmolLM2-135M, and captions COCO images. **Target:** zero-shot ≥ 0.860 and linear probe ≥ 0.885 mean per-class accuracy on the official Pets test split (CLIP Tables 11 and 10 report 0.870 and 0.900, cited), and for Part B text→image recall@1 ≥ 0.20 among 10 candidates with a positive shuffled-minus-matched NLL gap, measured by `python weeks/w19/build/evaluate.py`. **Compute:** a free Colab or Kaggle T4, under an hour of GPU time by the starter's estimates. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (25 min):** the CLIP loss and its gradient with no autograd. Delete your `clip_loss_backward`, rewrite it from a blank function, then run `pytest weeks/w19 -k clip_loss_backward`.
- **Timed coding (20 min):** splice image tokens into a padded batch. Rewrite `build_vlm_inputs` from a blank function and run `pytest weeks/w19 -k build_vlm_inputs`. Then explain out loud, in 3 minutes, why pad tokens must be masked by position.
- **System design (45 min):** design multimodal product search for a marketplace with 200M product images: shoppers type a query or upload a photo, p95 latency under 150 ms, new listings searchable within an hour, plus a "what is this?" answer for uploaded photos. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline). Spend the last 30 minutes grading yourself against it.

## 🆕 State of the art (December 2026)

- **LFM3**: Liquid AI's open-weight edge models include a 2B VLM whose vision encoder is mostly gated 2-D convolutions, reads images at native resolution with 64–16,384 visual tokens, and matches a ViT encoder's accuracy at 2.2× less compute. Source: [arXiv:2612.00514](https://arxiv.org/abs/2612.00514) (verified 2026-12-08)
- **Clipstral**: a 1.2B open-weight dual encoder for images, video and long multilingual text at native resolution (224–1,036 px), compared with 13 open encoders under one zero-shot protocol, with a new fine-detail benchmark on which every model scores within 10 points of chance on full images. Source: [arXiv:2611.40240](https://arxiv.org/abs/2611.40240) (verified 2026-12-08)
- **What a vision encoder buys**: encoder-free VLMs that read raw patches through a linear layer learn global image statistics quickly but layout slowly; a frozen SigLIP 2 encoder helps mainly through layout, above all reading text. Source: [arXiv:2611.26917](https://arxiv.org/abs/2611.26917) (verified 2026-12-08)
- **SigMI**: sigmoid contrastive models like SigLIP estimate pointwise mutual information, up to a correction for the class prior, and gives information-theoretic readings of its temperature and bias (the paper applies this to medical image registration). Compare the bias argument in notes §5.1. Source: [arXiv:2612.00292](https://arxiv.org/abs/2612.00292) (verified 2026-12-08)
- **Sink tokens and token pruning**: visual-token pruning keeps working on DINOv3 but fails on SigLIP 2 unless the high-norm "sink" tokens it forms on patches are protected. Source: [arXiv:2611.31025](https://arxiv.org/abs/2611.31025) (verified 2026-12-08)

## 🔥 Stretch

- The build's stretch goals: prompt ensembling, a SigLIP encoder for Part A, last layer vs penultimate, a linear projector, LoRA on the LM.
- Implement `siglip_loss_chunked` with real `torch.distributed` on 4 CPU processes (`gloo` backend) and check it against Exercise 6.
- The rest of Umar Jamil's video and the 🔥 internal ViT recording.
- Read the SigLIP 2 paper ([arXiv:2502.14786](https://arxiv.org/abs/2502.14786)) §2: what it adds to the sigmoid loss.

## 🗓 Day by day

- **Mon (4.5 h):** CS231n Lecture 8 (1.25) · notes §0–3 (0.5) · ViT with the guide (1.5) · Exercises 1–3 (1.25)
- **Tue (4.5 h):** Yannic's ViT video (0.5) · Yannic's CLIP video (1) · notes §4 (0.5) · CLIP with the guide (1.75) · Exercise 4 (0.75)
- **Wed (4.5 h):** CS231n Lecture 12 (1.5) · CS231n A3 Q2, SimCLR (3)
- **Thu (4.5 h):** Umar Jamil's chapters (2.25) · notes §5 (0.5) · Exercises 5–7 (1.75)
- **Fri (4.5 h):** CS231n Lecture 16 (1.25) · notes §6–8 (0.5) · the three skim cards (0.75) · Exercises 8–10 (1) · debug drills (1)
- **Sat (9 h):** CS231n A3 Q4, CLIP and DINO (3) · Build Part A (3.5) · Build Part B: TODOs, features, first training run (2.5)
- **Sun (8.5 h):** 🏢 time-box or free alternative (1.25) · Build Part B: evaluation, ablation and write-up (3) · code reading (2) · interview drills and system design (2) · full test run and fixes (0.25)

Total: 40 h.

## ✅ Gate (all required before Week 20)

- [ ] `python check.py weeks/w19` shows ✅
- [ ] CS231n A3 Q2's error checks print under 1e-07 and the pretrained model reaches a best top-1 accuracy of at least 70% and beats the baseline; Q4's similarity check is under 1e-5, the zero-shot and retrieval outputs match the expected ones, and DINO segmentation's mean IoU is above 0.45 on the first and 0.50 on the last test frame, and above 0.55 over all frames
- [ ] Build target met (`evaluate.py` prints `build target: PASS`) and the prompt ablation and Part B numbers logged in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. How many tokens, parameters and forward FLOPs does ViT-B/16 have at 224 px, and why does 384 px cost about 3.2 times more?
  2. Write CLIP's loss and derive $\partial\mathcal L/\partial S$. Why is the gradient with respect to an unnormalized embedding orthogonal to it?
  3. Why does SigLIP not need the full $N\times N$ matrix on any device, and why initialize its bias to −10?
  4. Build a zero-shot classifier from five prompt templates per class. Why normalize before averaging, and why average embeddings rather than probabilities?
  5. In a LLaVA training batch, what label does each position get (image, prompt, caption, EOS, padding), and why mask padding by position?
  6. What does ViT lack that a CNN has, what does Fig. 3 show about data, and what does mean attention distance reveal?

## 🆘 Stuck?

- **`test_patchify_matches_strided_conv_patch_embedding` fails but shapes are right:** you flattened each patch as $(P, P, C)$. Permute to $(B, H/P, W/P, C, P, P)$ before the last reshape.
- **`vit_forward_flops` is exactly half the expected value:** you counted multiply-accumulates. The exercise counts 2 FLOPs per MAC; vision papers and timm quote MACs.
- **`interpolate_pos_embed` passes on square grids and fails on (2, 3) → (4, 5):** you reshaped the grid as (gw, gh), or included the `[class]` row in it.
- **`test_clip_loss_normalizes_each_row_not_each_column` fails:** `F.normalize(x, dim=0)` normalizes features across the batch. Use `dim=1` (or `dim=-1`).
- **`clip_loss_backward` is close but not equal to autograd:** you forgot the normalization Jacobian $(I - uu^\top)/\lVert x\rVert$, or the factor $1/(2N)$, or used the row softmax for both directions.
- **`siglip_loss` is `inf` or `nan` for huge logits:** use `F.logsigmoid`, not `torch.log(torch.sigmoid(...))`. If it's off by a factor of $N$, you took a mean over the $N^2$ pairs instead of the sum divided by $N$.
- **`build_vlm_inputs` puts the right features in the wrong rows:** image features are in reading order across the batch, row 0 left to right, then row 1. Keep a running index into `image_features`.
- **Part A zero-shot is near 0.03 for every prompt, or about 0.11:** check that both image and text embeddings are normalized, and that class names come from the dataset's (id, label) pairs (debug drill D1).
- **Part B's NLL gap is about 0:** the image positions have attention mask 0, the projector output isn't in `inputs_embeds`, or the logits are read at the wrong offset after the 49 image positions.
