"""Grade the Week 6 build: word2vec analogies (Part A) and a character-level LM (Part B).

    python weeks/w06/build/evaluate.py                    # both parts, reads weeks/w06/build/out/
    python weeks/w06/build/evaluate.py --part w2v         # only Part A
    python weeks/w06/build/evaluate.py --out DIR --data DIR --model-src FILE

Part A reads out/vectors.txt (word2vec text format) and scores the Google analogy
set (questions-words.txt) with 3CosAdd, the protocol of word2vec's compute-accuracy:
the search runs over the 30,000 most frequent words of text8, the three question
words are excluded, and only questions whose four words are all in those 30,000
count. A question word missing from your file counts as a wrong answer.

Part B reads out/charlm.pt, rebuilds CharLSTM from --model-src (your starter.py),
checks that it is causal (changing later characters must not change earlier logits),
and computes the mean cross-entropy in nats per character on the validation split
(the last 10% of Tiny Shakespeare), streaming it once with the state carried.

Targets (BUILD.md): analogy accuracy >= 0.33 and validation loss <= 1.60.
Exit code 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DATA = Path.home() / "ml-data" / "w06"
TOP_WORDS = 30_000
TARGET_ANALOGY = 0.33       # Part A: total accuracy, at least
TARGET_VAL = 1.60           # Part B: nats per character, at most
VAL_FRACTION = 0.1          # must match starter.py
SHA = {
    "questions-words.txt": "8c29b3332afc46f3fb8be04cb5297bf96f39aa7131272dff57869b4485b22a36",
    "tinyshakespeare.txt": "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
}


def checked(path: Path) -> Path:
    if not path.exists():
        sys.exit(f"FAIL: {path} not found. Run starter.py once (it downloads the data), or pass --data.")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA[path.name]:
        sys.exit(f"FAIL: {path} has the wrong SHA-256 ({digest}).")
    return path


# ---------------------------------------------------------------------------
# Part A
# ---------------------------------------------------------------------------
def top_words(data: Path) -> list[str]:
    """The TOP_WORDS most frequent text8 tokens, most frequent first."""
    path = data / "text8"
    if not path.exists():
        sys.exit(f"FAIL: {path} not found. Run `starter.py w2v` first (it unpacks text8), or pass --data.")
    raw, counter, start = path.read_bytes(), Counter(), 0
    while start < len(raw):                      # count in pieces: 17M Python strings would need ~1.3 GB
        end = raw.find(b" ", min(start + 4_000_000, len(raw)))
        end = len(raw) if end < 0 else end
        counter.update(raw[start:end].split())
        start = end + 1
    return [w.decode() for w, _ in counter.most_common(TOP_WORDS)]


def read_vectors(path: Path) -> dict[str, np.ndarray]:
    with open(path) as f:
        n, d = map(int, f.readline().split())
        vecs = {}
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) == d + 1:
                vecs[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
    if len(vecs) != n:
        print(f"note: header says {n} words, read {len(vecs)}")
    return vecs


def read_questions(path: Path):
    """[(section, a, b, c, d)] in lowercase. The first 5 sections are semantic, the rest syntactic."""
    out, section = [], None
    for line in path.read_text().splitlines():
        if line.startswith(":"):
            section = line[1:].strip()
        elif line.strip():
            out.append((section, *line.lower().split()))
    return out


def analogy_accuracy(vecs: dict[str, np.ndarray], words: list[str], questions) -> dict:
    index = {w: i for i, w in enumerate(words)}
    d = len(next(iter(vecs.values())))
    E = np.zeros((len(words), d), dtype=np.float32)
    missing = 0
    for w, i in index.items():
        if w in vecs:
            E[i] = vecs[w]
        else:
            missing += 1
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
    sections = list(dict.fromkeys(q[0] for q in questions))
    semantic = set(sections[:5])
    q = [(s, *(index[w] for w in ws)) for s, *ws in questions if all(w in index for w in ws)]
    sec = np.array([s in semantic for s, *_ in q])
    abcd = np.array([ids for _, *ids in q], dtype=np.int64)
    known = np.all(np.linalg.norm(E[abcd], axis=2) > 0, axis=1)   # every word present in your file
    correct = np.zeros(len(q), dtype=bool)
    for s in range(0, len(q), 2048):
        a, b, c, gold = abcd[s:s + 2048].T
        scores = (E[b] - E[a] + E[c]) @ E.T                       # 3CosAdd on unit vectors
        rows = np.arange(len(a))
        for z in (a, b, c):
            scores[rows, z] = -np.inf
        correct[s:s + 2048] = scores.argmax(axis=1) == gold
    correct &= known
    return {"total": correct.mean(), "semantic": correct[sec].mean(), "syntactic": correct[~sec].mean(),
            "n": len(q), "of": len(questions), "missing_words": missing}


def grade_w2v(out: Path, data: Path, rows: list) -> None:
    vec_file = out / "vectors.txt"
    if not vec_file.exists():
        rows.append(("Part A: out/vectors.txt", "missing", "FAIL", "run `starter.py w2v` first"))
        return
    r = analogy_accuracy(read_vectors(vec_file), top_words(data), read_questions(checked(data / "questions-words.txt")))
    note = (f"{r['n']} of {r['of']} questions in the top {TOP_WORDS:,} words; "
            f"semantic {r['semantic']:.3f}, syntactic {r['syntactic']:.3f}")
    if r["missing_words"]:
        note += f"; {r['missing_words']} top words missing from your file"
    rows.append((f"Part A: analogy accuracy (target >= {TARGET_ANALOGY})", f"{r['total']:.4f}",
                 "PASS" if r["total"] >= TARGET_ANALOGY else "FAIL", note))


# ---------------------------------------------------------------------------
# Part B
# ---------------------------------------------------------------------------
def load_model_class(src: Path):
    spec = importlib.util.spec_from_file_location("w06_build_starter", src)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(src.resolve().parent.parent))     # so its `import exercises` resolves
    spec.loader.exec_module(module)
    return module.CharLSTM


@torch.no_grad()
def stream_loss(model, ids: torch.Tensor, chunk: int = 1000) -> float:
    """Mean next-character cross-entropy over one pass of ids, batch 1, state carried."""
    total, state = 0.0, None
    for s in range(0, len(ids) - 1, chunk):
        x = ids[s:s + chunk][None]
        y = ids[s + 1:s + chunk + 1][None]
        x = x[:, : y.shape[1]]
        logits, state = model(x, state)
        total += F.cross_entropy(logits[0], y[0], reduction="sum").item()
    return total / (len(ids) - 1)


@torch.no_grad()
def is_causal(model, vocab_size: int, T: int = 64) -> bool:
    """Changing the characters from position T // 2 on must leave the earlier logits unchanged.

    A model that peeks at later characters (a bidirectional LSTM, a shifted target) would
    otherwise score a near-zero loss here without being a language model.
    """
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, vocab_size, (2, T), generator=g)
    x2 = x.clone()
    x2[:, T // 2:] = (x[:, T // 2:] + 1 + torch.randint(0, vocab_size - 1, (2, T - T // 2), generator=g)) % vocab_size
    a, _ = model(x)
    b, _ = model(x2)
    return torch.allclose(a[:, : T // 2], b[:, : T // 2], atol=1e-5)


def grade_charlm(out: Path, data: Path, src: Path, rows: list) -> None:
    ckpt_file = out / "charlm.pt"
    if not ckpt_file.exists():
        rows.append(("Part B: out/charlm.pt", "missing", "FAIL", "run `starter.py charlm` first"))
        return
    text = checked(data / "tinyshakespeare.txt").read_text()
    chars = sorted(set(text))
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    if ckpt["chars"] != chars:
        rows.append(("Part B: vocabulary", "mismatch", "FAIL", "checkpoint chars != sorted(set(text))"))
        return
    model = load_model_class(src)(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    if not is_causal(model, len(chars)):
        rows.append(("Part B: causality", "fails", "FAIL",
                     "logits at position t changed when later characters changed: the model sees the future"))
        return
    ids = torch.tensor([chars.index(ch) for ch in text], dtype=torch.long)
    val = ids[int(len(ids) * (1 - VAL_FRACTION)):]            # the last 111,540 characters, as nanoGPT and Week 7
    loss = stream_loss(model, val)
    params = sum(p.numel() for p in model.parameters())
    rows.append((f"Part B: validation loss, nats/char (target <= {TARGET_VAL})", f"{loss:.4f}",
                 "PASS" if loss <= TARGET_VAL else "FAIL",
                 f"{loss / math.log(2):.3f} bits/char, perplexity {math.exp(loss):.2f}, {params / 1e6:.2f}M params"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=HERE / "out")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--model-src", type=Path, default=HERE / "starter.py",
                   help="the file that defines CharLSTM (your starter.py)")
    p.add_argument("--part", choices=["w2v", "charlm", "both"], default="both")
    args = p.parse_args(argv)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    rows: list = []
    if args.part in ("w2v", "both"):
        grade_w2v(args.out, args.data, rows)
    if args.part in ("charlm", "both"):
        grade_charlm(args.out, args.data, args.model_src, rows)
    for name, value, verdict, note in rows:
        print(f"{verdict}  {name}: {value}" + (f"  ({note})" if note else ""))
    ok = all(v == "PASS" for _, _, v, _ in rows)
    print(f"build target: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
