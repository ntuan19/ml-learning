"""Grade the Week 19 build: zero-shot CLIP on Oxford-IIIT Pets + a LLaVA-style projector.

    python weeks/w19/build/evaluate.py                 # reads weeks/w19/build/out/
    python weeks/w19/build/evaluate.py --out DIR       # reads DIR/
    python weeks/w19/build/evaluate.py --part A        # only Part A (or B)

It reads what starter.py writes:
    pets_preds.npz   image_id (3669,) and predicted class ids zs_name, zs_photo, zs_pet,
                     linear_probe (each (3669,), 0..36) on the official Pets test split
    vlm_scores.npz   logp (1000, 10): log p(caption_i | candidate image j), summed over the
                     caption tokens; candidates (1000, 10) from candidate_table();
                     nll_matched, nll_shuffled: held-out NLL per caption token
Labels are recomputed from the image ids (the breed is the part before the last "_";
class ids follow the breeds in case-insensitive order), so no dataset is needed here.

Targets (BUILD.md explains where each comes from):
    Part A (cited): zero-shot with the pet prompt >= 0.860 mean per-class accuracy, and
        linear probe >= 0.885. The CLIP paper reports 0.870 and 0.900 for ViT-B/32.
    Part B (a significance bar, not calibrated against a reference run): text-to-image
        recall@1 among 10 candidates >= 0.20, twice chance and more than 10 standard
        errors above it for 1,000 captions; and shuffled minus matched NLL > 0, so the
        image tokens must lower the caption loss.
Exit code 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

TARGETS = {"zs_pet": 0.860, "linear_probe": 0.885, "recall_at_1": 0.20, "nll_gap": 0.0}
CLIP_PAPER = {"zs_pet": 0.870, "linear_probe": 0.900}   # CLIP ViT-B/32, Tables 11 and 10
N_TEST_COCO, K_CANDIDATES, N_TRAIN_COCO = 1000, 10, 4000
# Images per class in the official Oxford-IIIT Pet test split, in class-id order.
PETS_TEST_COUNTS = [98, 100, 100, 100, 100, 100, 100, 88, 99, 100, 100, 97, 100, 100, 100, 100, 100, 100, 99,
                    100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 99, 100, 100, 100, 89, 100, 100]


def coco_split(ann: dict):
    """Split COCO val2017 by image id: the 4,000 smallest ids train, the 1,000 largest test.

    Returns (train_ids, test_ids, captions) with captions[image_id] = that image's captions
    in annotation-id order. The test caption of an image is its first caption.
    """
    caps: dict[int, list[tuple[int, str]]] = {}
    for a in ann["annotations"]:
        caps.setdefault(a["image_id"], []).append((a["id"], a["caption"].strip()))
    ids = sorted(caps)
    if len(ids) != N_TRAIN_COCO + N_TEST_COCO:
        raise ValueError(f"expected 5,000 captioned images in captions_val2017.json, found {len(ids)}")
    captions = {i: [c for _, c in sorted(v)] for i, v in caps.items()}
    return ids[:N_TRAIN_COCO], ids[N_TRAIN_COCO:], captions


def candidate_table(n: int = N_TEST_COCO, k: int = K_CANDIDATES, seed: int = 0):
    """For caption i: its own image i plus k - 1 other test images, shuffled.

    Returns (candidates (n, k) int64, true_pos (n,) int64) with candidates[i, true_pos[i]] == i.
    """
    rng = np.random.default_rng(seed)
    cand = np.zeros((n, k), dtype=np.int64)
    true_pos = np.zeros(n, dtype=np.int64)
    for i in range(n):
        others = rng.choice(n - 1, size=k - 1, replace=False)
        others = others + (others >= i)                    # skip i itself
        row = rng.permutation(np.concatenate([[i], others]))
        cand[i], true_pos[i] = row, int(np.flatnonzero(row == i)[0])
    return cand, true_pos


def mean_per_class_accuracy(pred: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean([(pred[labels == c] == c).mean() for c in np.unique(labels)]))


def pets_labels(image_ids: np.ndarray) -> np.ndarray:
    breeds = np.array([str(i).rsplit("_", 1)[0] for i in image_ids])
    order = sorted(set(breeds), key=str.lower)
    return np.array([order.index(b) for b in breeds])


def grade(out: Path, part: str) -> bool:
    rows, ok = [], True

    def check(name, value, passed, note=""):
        nonlocal ok
        ok &= bool(passed)
        rows.append((name, value, "PASS" if passed else "FAIL", note))

    def info(name, value, note=""):
        rows.append((name, value, "info", note))

    if part in ("A", "all"):
        f = out / "pets_preds.npz"
        if not f.exists():
            check("pets_preds.npz present", float("nan"), False, f"missing in {out}: run `starter.py zeroshot`")
        else:
            P = np.load(f, allow_pickle=False)
            labels = pets_labels(P["image_id"])
            counts = np.bincount(labels, minlength=37).tolist()
            if len(labels) != 3669 or len(set(P["image_id"].tolist())) != 3669 or counts != PETS_TEST_COUNTS:
                check("pets: official test split", float(len(labels)), False,
                      "need the 3,669 test images of the official split, each once")
            else:
                for key in ("zs_name", "zs_photo", "zs_pet", "linear_probe"):
                    if key not in P or P[key].shape != labels.shape:
                        check(f"pets: {key}", float("nan"), False, "missing or wrong shape")
                        continue
                    acc = mean_per_class_accuracy(np.asarray(P[key]), labels)
                    if key in TARGETS:
                        check(f"pets: {key} mean per-class acc", acc, acc >= TARGETS[key],
                              f"target >= {TARGETS[key]:.3f}; CLIP paper {CLIP_PAPER[key]:.3f}")
                    else:
                        info(f"pets: {key} mean per-class acc", acc, "prompt ablation (no target)")

    if part in ("B", "all"):
        f = out / "vlm_scores.npz"
        if not f.exists():
            check("vlm_scores.npz present", float("nan"), False, f"missing in {out}: run `starter.py projector`")
        else:
            S = np.load(f, allow_pickle=False)
            cand, true_pos = candidate_table()
            logp = np.asarray(S["logp"], dtype=np.float64)
            if logp.shape != cand.shape or "candidates" not in S or not np.array_equal(S["candidates"], cand):
                check("vlm: candidate table", float("nan"), False, "use candidate_table() from evaluate.py unchanged")
            elif not np.all(np.isfinite(logp)):
                check("vlm: scores finite", float("nan"), False, "logp has nan or inf")
            else:
                r1 = float(np.mean(logp.argmax(1) == true_pos))
                check("vlm: text->image recall@1 (10 cand.)", r1, r1 >= TARGETS["recall_at_1"],
                      f"target >= {TARGETS['recall_at_1']:.2f}; chance 0.10 +- 0.01")
                gap = float(S["nll_shuffled"]) - float(S["nll_matched"])
                check("vlm: NLL gap shuffled - matched", gap, gap > TARGETS["nll_gap"],
                      f"target > {TARGETS['nll_gap']:.2f} nats/token (matched {float(S['nll_matched']):.3f})")

    width = max(len(r[0]) for r in rows)
    for name, value, status, note in rows:
        print(f"{status:4s}  {name:<{width}}  {value:>8.4f}  {note}")
    print(f"\nbuild target: {'PASS' if ok else 'FAIL'}")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "out", help="folder written by starter.py")
    ap.add_argument("--part", choices=["A", "B", "all"], default="all")
    args = ap.parse_args(argv)
    return 0 if grade(args.out, args.part) else 1


if __name__ == "__main__":
    sys.exit(main())
