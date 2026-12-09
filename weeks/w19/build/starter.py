"""Week 19 build: zero-shot CLIP on Oxford-IIIT Pets, then teach a small LM to see.

    pip install transformers pyarrow scikit-learn          # Colab has all three
    python weeks/w19/build/starter.py zeroshot  --pets data/pets       # Part A (about 5 min on a T4)
    python weeks/w19/build/starter.py features  --coco data/coco       # Part B step 1 (about 3 min)
    python weeks/w19/build/starter.py projector                        # Part B step 2 (about 15 min)
    python weeks/w19/build/evaluate.py                                 # PASS/FAIL against the targets

Fill in every TODO (each raises NotImplementedError until you do). Data loading,
the split, the CLI and saving are done for you. Don't change the split, the
candidate table or the output file names: evaluate.py relies on them.
Handout: weeks/w19/build/BUILD.md.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
for _p in (HERE, *HERE.parents):                 # find weeks/w19/build/evaluate.py (shared with the grader)
    if (_p / "weeks" / "w19" / "build" / "evaluate.py").exists():
        sys.path.insert(0, str(_p / "weeks" / "w19" / "build"))
        break
from evaluate import candidate_table, coco_split  # noqa: E402

CLIP_ID = "openai/clip-vit-base-patch32"
LM_ID = "HuggingFaceTB/SmolLM2-135M"
PROMPTS = {
    "name": "{}",                                  # the contextless baseline of CLIP Figure 4
    "photo": "a photo of a {}.",                   # CLIP's default prompt (section 3.1.4)
    "pet": "a photo of a {}, a type of pet.",      # CLIP's Oxford-IIIT Pet prompt
}
CAPTION_PROMPT = "Caption:"


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Data (done for you)
# ---------------------------------------------------------------------------
def pets_batches(pets_dir: Path, split: str, batch_size: int = 64):
    """Yield (PIL images, image_ids, labels) from the timm/oxford-iiit-pet parquet files.

    Download once:  huggingface-cli download timm/oxford-iiit-pet --repo-type dataset --local-dir data/pets
    split is "train" (the official trainval, 3,680 images) or "test" (3,669 images).
    Labels 0..36 follow the breeds in case-insensitive alphabetical order (Abyssinian = 0).
    """
    import pyarrow.parquet as pq
    from PIL import Image

    files = sorted(Path(pets_dir).rglob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {split}-*.parquet under {pets_dir}")
    for f in files:
        for batch in pq.ParquetFile(f).iter_batches(batch_size=batch_size, columns=["image", "label", "image_id"]):
            rows = batch.to_pylist()
            imgs = [Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB") for r in rows]
            yield imgs, [r["image_id"] for r in rows], [int(r["label"]) for r in rows]


def pets_class_names(image_ids: list[str], labels: list[int]) -> list[str]:
    """Breed name for each label id, read from the image ids ("Bengal_12" -> "Bengal").

    Built from (id, label) pairs, never by sorting names yourself (debug drill D1).
    """
    names = {}
    for i, y in zip(image_ids, labels):
        names[y] = i.rsplit("_", 1)[0].replace("_", " ")
    return [names[y] for y in range(len(names))]


def coco_captions(coco_dir: Path):
    """(train_ids, test_ids, captions_by_image) for COCO val2017, split by evaluate.coco_split.

    Download once into data/coco: val2017.zip from http://images.cocodataset.org/zips/ and
    annotations_trainval2017.zip from http://images.cocodataset.org/annotations/, then unzip both.
    """
    ann = json.loads((Path(coco_dir) / "annotations" / "captions_val2017.json").read_text())
    return coco_split(ann)


# ---------------------------------------------------------------------------
# Part A: zero-shot CLIP and a linear probe on Oxford-IIIT Pets
# ---------------------------------------------------------------------------
@torch.no_grad()
def encode_images(clip, processor, images, dev) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (image_embeds, pooled) for a list of PIL images.

    image_embeds: (B, 512), the L2-normalized joint-space embeddings (CLIP Figure 3's I_e).
    pooled: (B, 768), the vision tower's pooled [class] output BEFORE the projection
        (I_f), which is what CLIP's linear probes use (CLIP Appendix A.3).
    """
    raise NotImplementedError(
        "TODO A1: encode_images. Run the vision tower, take pooler_output (I_f), project "
        "it with visual_projection and L2-normalize (I_e)")


@torch.no_grad()
def text_classifier(clip, processor, class_names: list[str], template: str, dev) -> torch.Tensor:
    """(K, 512) zero-shot weights: the normalized text embedding of template.format(name) per class."""
    raise NotImplementedError(
        "TODO A2: text_classifier. Tokenize template.format(name) for every class "
        "(padding=True), run text_model, project its pooler_output with text_projection, "
        "L2-normalize")


def mean_per_class_accuracy(pred: np.ndarray, labels: np.ndarray) -> float:
    """The Oxford-IIIT Pet metric (CLIP Table 9): accuracy averaged over the 37 classes."""
    classes = np.unique(labels)
    return float(np.mean([(pred[labels == c] == c).mean() for c in classes]))


def linear_probe(x_tr, y_tr, x_te, Cs=np.logspace(-3, 2, 11), seed=0):
    """Logistic regression on frozen features (CLIP Appendix A.3, a smaller sweep).

    Choose C on a stratified 80/20 split of the training set by mean per-class accuracy,
    refit on all of it, predict the test set. Returns (test predictions, best C).
    """
    raise NotImplementedError(
        "TODO A3: linear_probe. StandardScaler fit on train only; sweep Cs on a "
        "stratified 80/20 split by mean per-class accuracy; refit on all of train with "
        "the best C")


def few_shot_curve(x_tr, y_tr, x_te, y_te, C, shots=(1, 2, 4, 8, 16), seeds=(0, 1, 2)):
    """Mean per-class test accuracy of a k-shot linear probe, averaged over seeds."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    curve = {}
    for k in shots:
        accs = []
        for s in seeds:
            rng = np.random.default_rng(s)
            idx = np.concatenate([rng.choice(np.flatnonzero(y_tr == c), k, replace=False) for c in np.unique(y_tr)])
            sc = StandardScaler().fit(x_tr[idx])
            clf = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(x_tr[idx]), y_tr[idx])
            accs.append(mean_per_class_accuracy(clf.predict(sc.transform(x_te)), y_te))
        curve[k] = float(np.mean(accs))
    return curve


def run_zeroshot(args) -> None:
    from transformers import CLIPModel, CLIPProcessor

    dev = device()
    clip = CLIPModel.from_pretrained(CLIP_ID).to(dev).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID)
    feats = {}
    for split in ("train", "test"):
        embs, pooled, ids, labels = [], [], [], []
        t0 = time.time()
        for imgs, i, y in pets_batches(args.pets, split):
            e, p = encode_images(clip, processor, imgs, dev)
            embs.append(e); pooled.append(p); ids += i; labels += y
        feats[split] = (torch.cat(embs), torch.cat(pooled).numpy(), ids, np.array(labels))
        print(f"encoded {len(ids)} {split} images in {time.time() - t0:.0f} s")
    emb_te, pool_te, ids_te, y_te = feats["test"]
    names = pets_class_names(ids_te, y_te.tolist())
    preds, log = {"image_id": np.array(ids_te), "labels": y_te}, {}
    for key, template in PROMPTS.items():
        W = text_classifier(clip, processor, names, template, dev)
        preds[f"zs_{key}"] = (emb_te @ W.T).argmax(-1).numpy()
        log[f"zs_{key}"] = mean_per_class_accuracy(preds[f"zs_{key}"], y_te)
        print(f"zero-shot [{template}]: mean per-class accuracy {log[f'zs_{key}']:.4f}")
    _, pool_tr, _, y_tr = feats["train"]
    preds["linear_probe"], C = linear_probe(pool_tr, y_tr, pool_te)
    log["linear_probe"], log["linear_probe_C"] = mean_per_class_accuracy(preds["linear_probe"], y_te), C
    print(f"linear probe (C = {C:.3g}): mean per-class accuracy {log['linear_probe']:.4f}")
    log["few_shot"] = few_shot_curve(pool_tr, y_tr, pool_te, y_te, C)
    print("few-shot linear probe:", log["few_shot"])
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "pets_preds.npz", **preds)
    (args.out / "pets_log.json").write_text(json.dumps(log, indent=2))


# ---------------------------------------------------------------------------
# Part B: a LLaVA-style projector between frozen CLIP and a frozen SmolLM2-135M
# ---------------------------------------------------------------------------
@torch.no_grad()
def clip_patch_tokens(clip, processor, images, dev) -> torch.Tensor:
    """(B, 49, 768) patch tokens from the PENULTIMATE layer, [class] token dropped (LLaVA-1.5)."""
    raise NotImplementedError(
        "TODO B1: clip_patch_tokens. output_hidden_states=True, take hidden_states[-2], "
        "drop the [class] token, return fp16 on the CPU")


def run_features(args) -> None:
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    dev = device()
    clip = CLIPModel.from_pretrained(CLIP_ID).to(dev).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID)
    train_ids, test_ids, caps = coco_captions(args.coco)
    ids = train_ids + test_ids
    out, t0 = [], time.time()
    for s in range(0, len(ids), 64):
        imgs = [Image.open(Path(args.coco) / "val2017" / f"{i:012d}.jpg").convert("RGB") for i in ids[s:s + 64]]
        out.append(clip_patch_tokens(clip, processor, imgs, dev))
    feats = torch.cat(out)
    print(f"encoded {len(ids)} COCO images in {time.time() - t0:.0f} s -> {tuple(feats.shape)}")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"image_ids": ids, "feats": feats, "n_train": len(train_ids), "captions": caps}, args.out / "coco_feats.pt")


class Projector(nn.Module):
    """LLaVA-1.5's connector: Linear(d_vision, d_lm) -> GELU -> Linear(d_lm, d_lm)."""

    def __init__(self, d_vision: int, d_lm: int):
        super().__init__()
        raise NotImplementedError(
            "TODO B2: Projector. Linear(d_vision, d_lm) -> GELU -> Linear(d_lm, d_lm), as in "
            "LLaVA-1.5")

    def forward(self, x):
        raise NotImplementedError("TODO B2: Projector.forward")


def tokenize_captions(tok, captions: list[str]):
    """Right-padded (ids, attention_mask, loss_mask) for CAPTION_PROMPT + ' ' + caption + EOS.

    loss_mask is True on the caption tokens and the final EOS, False on the prompt and
    the padding. Pad with EOS but mask padding by position (debug drill D2).
    """
    raise NotImplementedError(
        "TODO B3: tokenize_captions. prompt + ' ' + caption + EOS per row, right-pad with"
        " EOS, attention_mask and loss_mask by position")


def caption_token_logprobs(lm, projector, img_tokens, ids, attn, loss_mask):
    """Per-token log p(caption token | image, previous tokens), shape (B, L), 0 where not trained.

    Sequence = [M projected image tokens] + [text tokens]. Position t's logits predict token t + 1.
    """
    raise NotImplementedError(
        "TODO B4: caption_token_logprobs. Concatenate [projected image tokens, text "
        "embeddings], run the LM, read the logits that predict each text token, gather, "
        "zero where loss_mask is False")


def run_projector(args) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = device()
    torch.manual_seed(args.seed)
    data = torch.load(args.out / "coco_feats.pt")
    feats, ids, n_train, caps = data["feats"], data["image_ids"], data["n_train"], data["captions"]
    lm = AutoModelForCausalLM.from_pretrained(LM_ID, dtype=torch.float32).to(dev).eval()
    for p in lm.parameters():
        p.requires_grad_(False)                                          # the LM stays frozen
    tok = AutoTokenizer.from_pretrained(LM_ID)
    proj = Projector(feats.shape[-1], lm.config.hidden_size).to(dev)
    pairs = [(k, c) for k in range(n_train) for c in caps[ids[k]]]     # every caption of every train image
    steps = args.epochs * math.ceil(len(pairs) / args.batch_size)
    opt = torch.optim.AdamW(proj.parameters(), lr=args.lr, weight_decay=0.0)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    log, step, t0 = {"train_loss": []}, 0, time.time()
    for epoch in range(args.epochs):
        order = torch.randperm(len(pairs)).tolist()
        for s in range(0, len(order), args.batch_size):
            batch = [pairs[j] for j in order[s:s + args.batch_size]]
            x = feats[[k for k, _ in batch]].to(dev)
            t_ids, t_attn, t_loss = (t.to(dev) for t in tokenize_captions(tok, [c for _, c in batch]))
            # TODO B5: loss = the mean negative log-likelihood per TRAINED token (use
            # caption_token_logprobs and t_loss), then zero_grad, backward, opt.step(), sched.step().
            raise NotImplementedError("TODO B5: the training step in run_projector")
            step += 1
            if step % 50 == 0:
                log["train_loss"].append((step, loss.item()))
                print(f"epoch {epoch} step {step}/{steps} loss {loss.item():.3f} ({time.time() - t0:.0f} s)")
    proj.eval()
    log.update(evaluate_projector(lm, tok, proj, feats[n_train:], [caps[i][0] for i in ids[n_train:]], dev, args.out))
    log["train_seconds"] = time.time() - t0
    torch.save(proj.state_dict(), args.out / "projector.pt")
    (args.out / "vlm_log.json").write_text(json.dumps(log, indent=2))


@torch.no_grad()
def evaluate_projector(lm, tok, proj, test_feats, test_caps, dev, out: Path, k: int = 10):
    """Held-out NLL (matched vs shuffled images), the retrieval score table and a few captions.

    Writes out/vlm_scores.npz for evaluate.py. The candidate table must come from
    evaluate.candidate_table() unchanged.
    """
    n = len(test_caps)
    sums = {"matched": [0.0, 0], "shuffled": [0.0, 0]}
    for s in range(0, n, 64):
        ids, attn, lm_ = (t.to(dev) for t in tokenize_captions(tok, test_caps[s:s + 64]))
        idx = torch.arange(s, min(s + 64, n))
        for key, img_idx in (("matched", idx), ("shuffled", (idx + 1) % n)):
            lp = caption_token_logprobs(lm, proj, test_feats[img_idx].to(dev), ids, attn, lm_)
            sums[key][0] += float(-lp.sum()); sums[key][1] += int(lm_.sum())
    nll = {f"nll_{key}": v[0] / v[1] for key, v in sums.items()}
    cand, true_pos = candidate_table(n, k)
    logp = np.zeros((n, k))
    for s in range(0, n, 10):
        rows = list(range(s, min(s + 10, n)))
        caps = [test_caps[i] for i in rows for _ in range(k)]
        ids, attn, lm_ = (t.to(dev) for t in tokenize_captions(tok, caps))
        img = test_feats[cand[rows].reshape(-1)].to(dev)
        lp = caption_token_logprobs(lm, proj, img, ids, attn, lm_).sum(-1)
        logp[rows] = lp.reshape(len(rows), k).cpu().numpy()
    r1 = float(np.mean(logp.argmax(1) == true_pos))
    print(f"NLL/token matched {nll['nll_matched']:.3f} vs shuffled {nll['nll_shuffled']:.3f}; "
          f"text->image recall@1 among {k}: {r1:.3f}")
    np.savez(Path(out) / "vlm_scores.npz", logp=logp, candidates=cand, **nll)
    samples = [{"reference": test_caps[i], "generated": greedy_caption(lm, tok, proj, test_feats[i:i + 1].to(dev))}
               for i in range(8)]
    return {**nll, "recall_at_1": r1, "samples": samples}


@torch.no_grad()
def greedy_caption(lm, tok, proj, img_tokens, max_new_tokens: int = 30) -> str:
    """Greedy decoding from [image tokens] + CAPTION_PROMPT until EOS."""
    ids = torch.tensor([tok(CAPTION_PROMPT, add_special_tokens=False).input_ids], device=img_tokens.device)
    out = []
    for _ in range(max_new_tokens):
        embeds = torch.cat([proj(img_tokens.float()), lm.get_input_embeddings()(ids)], dim=1)
        nxt = int(lm(inputs_embeds=embeds).logits[0, -1].argmax())
        if nxt == tok.eos_token_id:
            break
        out.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], dim=1)
    return tok.decode(out).strip()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["zeroshot", "features", "projector"])
    ap.add_argument("--pets", type=Path, default=Path("data/pets"))
    ap.add_argument("--coco", type=Path, default=Path("data/coco"))
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    {"zeroshot": run_zeroshot, "features": run_features, "projector": run_projector}[args.stage](args)

if __name__ == "__main__":
    main()
