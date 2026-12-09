"""Week 6 build: skip-gram word2vec on text8, and a character-level LSTM on Tiny Shakespeare.

    python weeks/w06/build/starter.py w2v       # Part A: writes out/vectors.txt, out/w2v_log.json
    python weeks/w06/build/starter.py charlm    # Part B: writes out/charlm.pt, out/charlm_log.json, out/samples.txt
    python weeks/w06/build/evaluate.py          # PASS/FAIL for both parts

Fill in every TODO (each raises NotImplementedError until you do). Downloading,
tokenizing, the vocabulary, the train/validation split, saving and main() are done
for you. Part A imports your Exercises 2-4 from weeks/w06/exercises.py, so finish
those first. Don't change the data, the split, the checkpoint format or the output
file names: evaluate.py relies on them. Handout: weeks/w06/build/BUILD.md.

(Solution file: every TODO is filled in.)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                 # weeks/w06/ (or solutions/weeks/w06/)
from exercises import sgns_loss, skipgram_pairs, tbptt_batches, word2vec_tables  # noqa: E402  Exercises 2-4, 8

DATA = Path.home() / "ml-data" / "w06"
FILES = {   # name: (url, sha256)
    "text8.zip": ("https://mattmahoney.net/dc/text8.zip",
                  "a6640522afe85d1963ad56c05b0ede0a0c000dddc9671758a6cc09b7a38e5232"),
    "questions-words.txt": (
        "https://raw.githubusercontent.com/tmikolov/word2vec/"
        "20c129af10659f7c50e86e3be406df663beff438/questions-words.txt",
        "8c29b3332afc46f3fb8be04cb5297bf96f39aa7131272dff57869b4485b22a36"),
    "tinyshakespeare.txt": (
        "https://raw.githubusercontent.com/karpathy/char-rnn/"
        "6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt",
        "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"),
}
VAL_FRACTION = 0.1          # Part B: the last 10% of Tiny Shakespeare is the validation set


# ---------------------------------------------------------------------------
# Data (done for you)
# ---------------------------------------------------------------------------
def fetch(name: str, data: Path = DATA) -> Path:
    """Download one file into data/ once and check its SHA-256."""
    url, sha = FILES[name]
    path = data / name
    if not path.exists():
        data.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url} ...")
        urllib.request.urlretrieve(url, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha:
        raise RuntimeError(f"{path} has SHA-256 {digest}, expected {sha}: delete it and rerun")
    return path


def text8_pieces(path: Path, piece: int = 4_000_000):
    """text8 (one 10^8-byte line of words) as lists of byte-string tokens, about `piece` bytes each.

    Splitting the whole file at once would hold 17M Python strings, about 1.3 GB; pieces keep
    the peak memory of this script near 0.5 GB. Pieces end at a space, so no word is cut.
    """
    raw = path.read_bytes()
    start = 0
    while start < len(raw):
        end = raw.find(b" ", min(start + piece, len(raw)))
        end = len(raw) if end < 0 else end
        yield raw[start:end].split()
        start = end + 1


def load_text8(data: Path = DATA, min_count: int = 5):
    """text8 (the first 10^8 bytes of a 2006 Wikipedia dump, 17,005,207 lowercase tokens) as ids.

    The vocabulary is the words with count >= min_count, most frequent first (ties: first
    occurrence first). Returns (words, counts, ids): words[i] is the word with id i, counts[i]
    its count, and ids the corpus as an int64 array with the rare words dropped, as word2vec.c
    does (16,718,844 tokens and 71,290 words for min_count = 5).
    """
    path = data / "text8"
    if not path.exists():
        with zipfile.ZipFile(fetch("text8.zip", data)) as z:
            z.extract("text8", data)
    counter = Counter()
    for tokens in text8_pieces(path):
        counter.update(tokens)
    vocab = [(w, c) for w, c in counter.most_common() if c >= min_count]
    index = {w: i for i, (w, _) in enumerate(vocab)}
    ids = np.concatenate([np.fromiter((index[t] for t in tokens if t in index), dtype=np.int64)
                          for tokens in text8_pieces(path)])
    words = [w.decode() for w, _ in vocab]
    counts = np.array([c for _, c in vocab], dtype=np.int64)
    return words, counts, ids


def save_vectors(path: Path, words: list[str], E: np.ndarray) -> None:
    """word2vec text format: a header line "V d", then one "word x1 ... xd" line per word."""
    with open(path, "w") as f:
        f.write(f"{len(words)} {E.shape[1]}\n")
        for w, row in zip(words, E):
            f.write(w + " " + " ".join(f"{x:.5f}" for x in row) + "\n")


def load_shakespeare(data: Path = DATA):
    """Tiny Shakespeare (1,115,394 characters, 65 distinct). Returns (chars, train_ids, val_ids).

    The split is nanoGPT's (and Week 7's): the first 90% (1,003,854 characters) to train on,
    the last 10% (111,540) to validate on, so next week's Transformer is scored on the same text.
    """
    text = fetch("tinyshakespeare.txt", data).read_text()
    chars = sorted(set(text))
    ids = torch.tensor([chars.index(ch) for ch in text], dtype=torch.long)
    n_train = int(len(ids) * (1 - VAL_FRACTION))
    return chars, ids[:n_train], ids[n_train:]


def device(name: str = "auto") -> torch.device:
    """"auto" picks CUDA, then Apple-silicon MPS, then the CPU (the calibration ran on the CPU)."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Part A: skip-gram with negative sampling
# ---------------------------------------------------------------------------
def subsample(ids: np.ndarray, keep_prob: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Drop each token independently: keep token i with probability keep_prob[ids[i]].

    A fresh draw every epoch (word2vec.c does the same). Returns the kept ids, in order.
    """
    return ids[rng.random(len(ids)) < keep_prob[ids]]        # one vectorized coin flip per token


class NoiseSampler:
    """Draw negative samples from a distribution over word ids, fast.

    word2vec.c's trick: fill a big table so that word w occupies about
    table_size * noise[w] slots, then sample uniform slots.
    """

    def __init__(self, noise: np.ndarray, table_size: int = 10_000_000, seed: int = 0):
        reps = np.round(noise * table_size).astype(np.int64)
        self.table = torch.from_numpy(np.repeat(np.arange(len(noise)), reps))
        self.g = torch.Generator().manual_seed(seed)

    def sample(self, shape: tuple[int, ...]) -> torch.Tensor:
        """int64 tensor of the given shape with ids drawn from the noise distribution."""
        slots = torch.randint(0, len(self.table), shape, generator=self.g)
        return self.table[slots]


class SkipGram(nn.Module):
    """Two embedding tables: inp (v_w, the vectors you keep) and out (v'_w, the context vectors).

    Initialize as word2vec.c does: inp uniform in [-0.5/d, 0.5/d], out all zeros.
    Use sparse=True embeddings so that each step only touches the rows it uses.
    """

    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.inp = nn.Embedding(vocab_size, dim, sparse=True)
        self.out = nn.Embedding(vocab_size, dim, sparse=True)
        nn.init.uniform_(self.inp.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.out.weight)                         # word2vec.c starts v' at 0

    def forward(self, center, context, negatives):
        """Mean SGNS loss of a batch (your Exercise 4)."""
        return sgns_loss(self.inp(center), self.out(context), self.out(negatives))


def w2v_epoch(model: SkipGram, opt, sampler: NoiseSampler, kept: np.ndarray, args, rng,
              progress: dict) -> float:
    """One pass of SGD over the (center, context) pairs of the subsampled stream `kept`.

    Work in blocks of args.chunk tokens so the pairs fit in memory: build each block's
    pairs with a dynamic window (Exercise 3, radii drawn with rng), shuffle them, and
    take SGD steps on batches of args.batch pairs with args.negative negatives each.
    Set the learning rate before every step to args.lr * max(1e-4, 1 - seen / total),
    word2vec.c's linear decay, where progress["seen"] counts the pairs trained so far
    and progress["total"] the expected pairs of the whole run. Step on the SUM of the
    per-pair losses (mean * batch size), so that each pair gets a word2vec-sized update.
    Returns the last batch's mean loss.
    Hint: give each block a margin of args.window tokens on both sides, and call
    skipgram_pairs on np.arange(len(block)) to get positions, so you can keep only the
    pairs whose center lies inside the block (no pair is lost or counted twice).
    """
    for start in range(0, len(kept), args.chunk):
        lo = max(0, start - args.window)                         # a margin on both sides, so the
        seg = kept[lo:start + args.chunk + args.window]          # chunk's edge tokens keep their contexts
        radii = rng.integers(1, args.window + 1, size=len(seg))
        pc, px = skipgram_pairs(np.arange(len(seg)), args.window, radii)   # pairs of positions
        own = (pc >= start - lo) & (pc < start - lo + args.chunk)          # centers in this chunk
        c, x = seg[pc[own]], seg[px[own]]
        perm = rng.permutation(len(c))                           # shuffle within the chunk
        c, x = torch.from_numpy(c[perm]), torch.from_numpy(x[perm])
        for b in range(0, len(c), args.batch):
            cb, xb = c[b:b + args.batch], x[b:b + args.batch]
            lr = args.lr * max(1e-4, 1.0 - progress["seen"] / progress["total"])   # linear decay
            for group in opt.param_groups:
                group["lr"] = lr
            loss = model(cb, xb, sampler.sample((len(cb), args.negative)))
            opt.zero_grad()
            (loss * len(cb)).backward()                          # sum over pairs: per-pair SGD steps
            opt.step()
            progress["seen"] += len(cb)
    return loss.item()


def train_w2v(args) -> dict:
    """Train SGNS on text8 and write out/vectors.txt (input vectors, most frequent word first).

    The recipe is word2vec.c's: subsample each epoch with eq. 5 (Exercise 2), a dynamic
    window (Exercise 3), k negatives from unigram^0.75, plain SGD with a learning rate
    that decays linearly to lr * 1e-4 over all the training pairs.
    """
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.time()
    words, counts, ids = load_text8(args.data, args.min_count)
    keep, noise = word2vec_tables(counts, t=args.sample)
    sampler = NoiseSampler(noise, seed=args.seed)
    model = SkipGram(len(words), args.dim)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr)
    # Expected pairs per epoch, to schedule the learning rate: kept tokens x 2 E[r].
    est_pairs = float((keep[ids]).sum()) * (args.window + 1) * args.epochs
    print(f"vocab {len(words):,}  tokens {len(ids):,}  expected pairs {est_pairs:,.0f}")
    progress, log = {"seen": 0, "total": est_pairs}, {"loss": []}
    for epoch in range(args.epochs):
        kept = subsample(ids, keep, rng)                         # fresh subsample per epoch
        loss = w2v_epoch(model, opt, sampler, kept, args, rng, progress)
        log["loss"].append(round(loss, 4))
        print(f"epoch {epoch + 1}/{args.epochs}  loss {loss:.4f}  {time.time() - t0:.0f}s", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    save_vectors(args.out / "vectors.txt", words, model.inp.weight.detach().numpy())
    log.update(vars_for_log(args), seconds=round(time.time() - t0, 1), vocab=len(words))
    (args.out / "w2v_log.json").write_text(json.dumps(log, indent=1))
    return log


# ---------------------------------------------------------------------------
# Part B: character-level LSTM language model
# ---------------------------------------------------------------------------
class CharLSTM(nn.Module):
    """Embedding -> multi-layer LSTM -> linear head, predicting the next character.

    evaluate.py builds CharLSTM(**checkpoint["config"]) and calls forward, so keep
    this signature: forward(x, state=None) -> (logits, state), where x is (B, T) int64,
    logits is (B, T, vocab_size) and state is whatever nn.LSTM returns (h, c).
    """

    def __init__(self, vocab_size: int, emb_dim: int = 64, hidden: int = 256, layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=layers, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, x, state=None):
        out, state = self.lstm(self.emb(x), state)
        return self.head(self.drop(out)), state


@torch.no_grad()
def val_loss(model: CharLSTM, val: torch.Tensor, dev: torch.device, batch_size: int = 8,
             seq_len: int = 256) -> float:
    """Mean cross-entropy (nats per character) over the validation stream, state carried."""
    model.eval()
    total, count, state = 0.0, 0, None
    for x, y in tbptt_batches(val, batch_size, seq_len):
        logits, state = model(x.to(dev), state)
        total += F.cross_entropy(logits.flatten(0, 1), y.to(dev).flatten(), reduction="sum").item()
        count += y.numel()
    model.train()
    return total / count


@torch.no_grad()
def sample(model: CharLSTM, chars: list[str], prompt: str, n: int, temperature: float = 0.8,
           dev: torch.device = torch.device("cpu"), seed: int = 0) -> str:
    """Generate n characters after prompt, one at a time, sampling from softmax(logits / T)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    model.eval()
    x = torch.tensor([[chars.index(ch) for ch in prompt]], device=dev)
    logits, state = model(x)                                    # warm the state up on the prompt
    out = list(prompt)
    for _ in range(n):
        probs = F.softmax(logits[0, -1].float().cpu() / temperature, dim=-1)
        nxt = torch.multinomial(probs, 1, generator=g).item()
        out.append(chars[nxt])
        logits, state = model(torch.tensor([[nxt]], device=dev), state)
    model.train()
    return "".join(out)


def charlm_epoch(model: CharLSTM, opt, sched, batches, clip: float, dev: torch.device) -> float:
    """One epoch of stateful truncated BPTT over `batches` (from tbptt_batches).

    Start with state None. For each (x, y) chunk: forward with the carried state,
    DETACH the new state (that is the truncation), take the mean cross-entropy over all
    B * T positions, backward, clip the global gradient norm to `clip` AFTER backward()
    (debug drill D2), then opt.step() and sched.step(). Returns the last chunk's loss.
    """
    state = None
    for x, y in batches:
        logits, state = model(x.to(dev), state)
        state = tuple(s.detach() for s in state)                # truncate BPTT at the chunk edge
        loss = F.cross_entropy(logits.flatten(0, 1), y.to(dev).flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)      # after backward()
        opt.step()
        sched.step()
    return loss.item()


def train_charlm(args) -> dict:
    """Train CharLSTM with stateful truncated BPTT; save the best checkpoint by val loss.

    Each epoch walks the training stream as B parallel rows (tbptt_batches). The
    hidden state is carried from chunk to chunk and DETACHED (truncation). Clip the
    global gradient norm AFTER backward() and before the step (debug drill D2).
    """
    torch.manual_seed(args.seed)
    dev = device(args.device)
    chars, train, val = load_shakespeare(args.data)
    config = dict(vocab_size=len(chars), emb_dim=args.emb, hidden=args.hidden, layers=args.layers,
                  dropout=args.dropout)
    model = CharLSTM(**config).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    batches = tbptt_batches(train, args.batch, args.seq)      # your Exercise 8
    total_steps = args.epochs * len(batches)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps,
                                                pct_start=0.05)
    args.out.mkdir(parents=True, exist_ok=True)
    t0, best, log = time.time(), math.inf, {"train": [], "val": []}
    for epoch in range(args.epochs):
        loss = charlm_epoch(model, opt, sched, batches, args.clip, dev)
        v = val_loss(model, val, dev)
        log["train"].append(round(loss, 4))
        log["val"].append(round(v, 4))
        print(f"epoch {epoch + 1}/{args.epochs}  train {loss:.4f}  val {v:.4f}  "
              f"{time.time() - t0:.0f}s", flush=True)
        if v < best:
            best = v
            weights = {k: t.detach().cpu() for k, t in model.state_dict().items()}
            torch.save({"config": config, "chars": chars, "state_dict": weights}, args.out / "charlm.pt")
    best_model = CharLSTM(**config)
    best_model.load_state_dict(torch.load(args.out / "charlm.pt", weights_only=True)["state_dict"])
    text = sample(best_model, chars, "ROMEO:\n", 600, seed=args.seed)
    (args.out / "samples.txt").write_text(text)
    log.update(vars_for_log(args), best_val=round(best, 4), seconds=round(time.time() - t0, 1),
               params=sum(p.numel() for p in model.parameters()))
    (args.out / "charlm_log.json").write_text(json.dumps(log, indent=1))
    return log


# ---------------------------------------------------------------------------
# main (done for you)
# ---------------------------------------------------------------------------
def vars_for_log(args) -> dict:
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "func"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=DATA, help="where the datasets are cached")
    p.add_argument("--out", type=Path, default=HERE / "out")
    p.add_argument("--seed", type=int, default=0)
    sub = p.add_subparsers(dest="part", required=True)
    a = sub.add_parser("w2v", help="Part A: skip-gram with negative sampling on text8")
    a.add_argument("--dim", type=int, default=100)
    a.add_argument("--window", type=int, default=5)
    a.add_argument("--negative", type=int, default=5)
    a.add_argument("--min-count", type=int, default=5)
    a.add_argument("--sample", type=float, default=1e-4, help="subsampling threshold t (eq. 5)")
    a.add_argument("--epochs", type=int, default=3)
    a.add_argument("--lr", type=float, default=0.05)
    a.add_argument("--batch", type=int, default=4096)
    a.add_argument("--chunk", type=int, default=200_000, help="tokens per shuffled block of pairs")
    a.set_defaults(func=train_w2v)
    b = sub.add_parser("charlm", help="Part B: character-level LSTM on Tiny Shakespeare")
    b.add_argument("--emb", type=int, default=64)
    b.add_argument("--hidden", type=int, default=256)
    b.add_argument("--layers", type=int, default=2)
    b.add_argument("--dropout", type=float, default=0.2)
    b.add_argument("--batch", type=int, default=64)
    b.add_argument("--seq", type=int, default=128)
    b.add_argument("--epochs", type=int, default=8)
    b.add_argument("--lr", type=float, default=3e-3)
    b.add_argument("--clip", type=float, default=1.0)
    b.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    b.set_defaults(func=train_charlm)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
