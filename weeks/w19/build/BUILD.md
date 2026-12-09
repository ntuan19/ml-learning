# Week 19 build: zero-shot CLIP on Oxford-IIIT Pets, then teach a small LM to see

**Budget: 9 h of the week's 15 h assignment-and-build block** (Part A 3.5 h, Part B 5.5 h, including the write-up). Free Colab or Kaggle T4. No paid compute.

## Goal and why it matters

Two halves of a modern VLM, built from released parts.

- **Part A** puts CLIP to the test it was designed for. You turn 37 breed names into a zero-shot classifier with three prompt styles, then fit a logistic-regression probe on CLIP's frozen image features, and match the CLIP paper's Oxford-IIIT Pets numbers for ViT-B/32. You'll see how much the prompt matters, and how far zero-shot sits from a probe trained on 3,680 labelled images.
- **Part B** is LLaVA's stage 1 at toy scale. A frozen CLIP ViT-B/32 gives 49 patch tokens per image; a frozen 135M-parameter language model (SmolLM2-135M) reads them through a two-layer MLP projector that you train, and learns to caption COCO images. The question isn't whether the captions are pretty, but whether the image measurably helps: a matched image must lower the caption loss compared with someone else's image, and that loss must be able to pick the right image out of ten.

Every 2026 open VLM is a scaled-up version of Part B: a contrastive encoder, a projector, an LM, and labels masked to the answer.

## Deliverables

1. `weeks/w19/build/starter.py` with every `TODO` filled in (A1–A3, B1–B5). Each raises `NotImplementedError` until you do.
2. The outputs in `weeks/w19/build/out/`: `pets_preds.npz`, `pets_log.json`, `coco_feats.pt`, `projector.pt`, `vlm_scores.npz`, `vlm_log.json`.
3. A one-page write-up in your journal: the Part A table (three prompts, linear probe, few-shot curve) next to the paper's numbers; the Part B training curve, matched and shuffled NLL, recall@1, and five generated captions with a comment on their failure modes.

## Setup

```bash
# Colab: Runtime > Change runtime type > T4 GPU, then
git clone <your fork of this course> ml-learning && cd ml-learning
pip install transformers pyarrow scikit-learn          # Colab already has all three
# Pets (official splits, 3,680 trainval + 3,669 test, about 790 MB of parquet)
huggingface-cli download timm/oxford-iiit-pet --repo-type dataset --local-dir data/pets
# COCO val2017 images (816 MB) and captions (253 MB)
mkdir -p data/coco && cd data/coco
wget http://images.cocodataset.org/zips/val2017.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip -q val2017.zip && unzip -q annotations_trainval2017.zip && cd ../..
```

The checkpoints are `openai/clip-vit-base-patch32` (about 600 MB) and `HuggingFaceTB/SmolLM2-135M` (about 270 MB), downloaded by `transformers` on first use.

## Part A: zero-shot and linear probe (3.5 h)

```bash
python weeks/w19/build/starter.py zeroshot --pets data/pets
python weeks/w19/build/evaluate.py --part A
```

- **A1 `encode_images`:** run the vision tower, take `pooler_output` (CLIP's $I_f$, the post-LayerNorm `[class]` state), apply `visual_projection`, and return both the L2-normalized projected embedding (for zero-shot) and the pooled feature (for the probe).
- **A2 `text_classifier`:** tokenize `template.format(name)` for every class, take `get_text_features`, L2-normalize. The three templates are the bare name (CLIP's contextless baseline), "a photo of a {}." and "a photo of a {}, a type of pet." (CLIP §3.1.4). Class names come from the dataset's own (id, label) pairs, never from sorting names yourself: that's debug drill D1.
- **A3 `linear_probe`:** `StandardScaler` fit on train features only, a sweep over `C` on a stratified 80/20 split of the training set, refit on all of it (a smaller version of CLIP App. A.3). The starter then draws a 1-, 2-, 4-, 8- and 16-shot curve with the chosen `C`.

The metric is **mean per-class accuracy** over the 37 breeds on the official 3,669-image test split, the metric CLIP Table 9 lists for this dataset. `evaluate.py` recomputes the labels from the image ids and refuses a file that doesn't contain exactly the official test images.

## Part B: a LLaVA-style projector on a frozen LM (5.5 h)

```bash
python weeks/w19/build/starter.py features --coco data/coco      # CLIP patch tokens for 5,000 images
python weeks/w19/build/starter.py projector                      # train, evaluate, write vlm_scores.npz
python weeks/w19/build/evaluate.py --part B
```

- **B1 `clip_patch_tokens`:** `output_hidden_states=True`, take `hidden_states[-2]` (the penultimate layer, as LLaVA-1.5 does) and drop the `[class]` token: $(B, 49, 768)$.
- **B2 `Projector`:** `Linear(768, 576) → GELU → Linear(576, 576)`, LLaVA-1.5's connector; 775,296 parameters.
- **B3 `tokenize_captions`:** `"Caption:" + " " + caption + EOS` per row, right-padded; the loss mask is True on the caption tokens and the final EOS only. SmolLM2 has no pad token, so padding must be masked **by position** (debug drill D2).
- **B4 `caption_token_logprobs`:** concatenate [projected image tokens, text embeddings] as `inputs_embeds`, extend the attention mask with ones for the 49 image positions, run the frozen LM, and gather $\log p$ of each next token. Mind the shift: the logit at position $k$ predicts token $k + 1$.
- **B5 the training step:** mean negative log-likelihood per trained token, AdamW at 1e-3 with 3% warm-up and a cosine decay, 2 epochs over every caption of the 4,000 training images (about 20,000 pairs), batch 32.

The split is fixed in `evaluate.py`: COCO val2017's 4,000 smallest image ids train, the 1,000 largest test, and each test image is scored by its first caption. `evaluate_projector` reports the held-out NLL per caption token with the matched image and with a shuffled one (image $i + 1$), and for each test caption $\log p(\text{caption}\mid\text{image})$ under its own image and 9 others from `candidate_table()`.

## Targets and how they're measured

`python weeks/w19/build/evaluate.py` prints each metric, PASS or FAIL, and exits 0 only if all pass.

| Metric | Target | Source |
|---|---|---|
| Zero-shot, "a photo of a {}, a type of pet.", mean per-class accuracy | **≥ 0.860** | **Cited:** CLIP Table 11 reports 87.0 for ViT-B/32; the OpenCLIP benchmark table lists 0.8700 for `ViT-B-32 / openai` |
| Linear probe, mean per-class accuracy | **≥ 0.885** | **Cited:** CLIP Table 10 reports 90.0 for ViT-B/32 |
| Text→image recall@1 among 10 candidates (1,000 captions) | **≥ 0.20** | A significance bar, not calibrated: chance is 0.10 with a standard error of 0.0095 over 1,000 captions, so 0.20 is twice chance and more than 10 standard errors above it |
| Shuffled minus matched NLL per caption token | **> 0** | The image must lower the caption loss |

**Why these margins.** The Part A targets sit 1.0 and 1.5 points under the paper. Hugging Face's CLIP preprocessing (bicubic resize, center crop) is close to but not exactly OpenAI's, and our probe sweeps 11 values of `C` on one split where the paper uses a finer search; a correct pipeline should land within a point of the paper, and a bug in the prompts, the class order or the normalization costs far more than that (debug drill D1 drops zero-shot to about 0.11).

**What was and wasn't run here.** These targets are **cited, not calibrated**: the course machine may not download checkpoints, so no reference run of Part A or Part B was made. `evaluate.py` was tested on synthetic prediction files: files at the paper's accuracies (0.870 and 0.900) pass; near misses fail (zero-shot 0.859, probe 0.880, recall@1 0.19, an NLL gap of 0 or −0.1), as do a test split missing 10 images and a modified candidate table. The solved starter was run end to end on CPU with a stand-in CLIP, tokenizer and LM to check every file format and the CLI; its numbers mean nothing. Run times below are the starter's estimates for a T4; time your own first stage before relying on them.

## Compute and runtime

| Stage | Hardware | Estimate |
|---|---|---|
| `zeroshot` (encode 7,349 Pets images, three prompts, probe sweep) | T4 | about 5 min |
| `features` (49 × 768 patch tokens for 5,000 COCO images, about 750 MB in fp32) | T4 | about 3 min |
| `projector` (2 epochs, frozen 135M LM) | T4 | about 15 min |

Everything fits in a T4's 16 GB with batch 32. On a laptop CPU, Part A runs in well under an hour; Part B training is slow but possible with `--epochs 1`.

## Grading rubric

| Criterion | Points |
|---|---|
| Correctness: every TODO implemented as specified; D1 and D2 bugs absent from your code | 30 |
| Targets met: `evaluate.py` prints `build target: PASS` | 30 |
| Experiment log: the prompt ablation (three templates), the few-shot curve, the Part B train-loss curve, matched vs shuffled NLL | 20 |
| Write-up: why the bare class name scores so much worse; where zero-shot loses to the probe and why; what the generated captions get wrong (objects, counts, colours) and which part of the system you'd change first | 20 |

## 🔥 Stretch goals

- **Prompt ensembling:** average normalized embeddings of 5–10 templates per class (Exercise 8) and measure the gain over the single pet prompt.
- **A SigLIP encoder:** redo Part A with `google/siglip-base-patch16-224`, scoring with its sigmoid (logit scale and bias) rather than a softmax, and compare.
- **Last layer vs penultimate:** retrain Part B with `hidden_states[-1]` and compare NLL gap and recall@1.
- **Linear projector:** replace the MLP with one `Linear` (original LLaVA) and compare.
- **Unfreeze the LM** with LoRA for one epoch (LLaVA's stage 2 in miniature), and check whether the NLL gap grows or the LM just memorizes captions.
