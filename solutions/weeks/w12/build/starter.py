"""Week 12 build (starter): filtered data must beat unfiltered data at equal tokens.

Track T, the toy crawl (CPU, about 10 minutes, a smoke test of your pipeline):
    python weeks/w12/build/starter.py toy-data --stories TinyStoriesV2-GPT4-valid.txt
    python weeks/w12/build/starter.py toy-filter             # runs toy_pipeline (yours)
    python weeks/w12/build/starter.py toy-train              # 2 arms x 3 seeds
    python weeks/w12/build/evaluate.py --track toy

Track R, real Common Crawl (your CS336 A4 pipeline, MPS or CUDA, about 1-2 hours):
    python weeks/w12/build/starter.py train --track real --arm unfiltered --seed 0 \
        --train-bin unfiltered.bin --val-bin tokenized_paloma_c4_100_domains_validation.bin --device mps
    ... the same for --arm filtered --train-bin filtered.bin, seeds 0, 1, 2 ...
    python weeks/w12/build/evaluate.py                       # both tracks

The .bin files are flat uint16 GPT-2 token ids with <|endoftext|> (50256) between documents,
the format of A4's tokenize_data problem. Every run appends one JSON line to out/runs.jsonl;
evaluate.py grades that log. Handout: weeks/w12/build/BUILD.md.

Done for you: the toy crawl, the model, the training loop, evaluation, logging and the CLI.
Yours: the three functions that raise NotImplementedError (search for TODO). Do not change the
configs or the logged field names: evaluate.py checks them.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


# ---------------------------------------------------------------------------
# Configuration: identical for both arms of a track (evaluate.py checks this)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TrackConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    ctx: int
    batch: int          # sequences per optimizer step
    micro_batch: int    # sequences per forward/backward (gradient accumulation)
    steps: int
    lr: float
    val_tokens: int     # validation tokens scored (a fixed prefix of the validation file)
    overlap_n: int      # n of the n-gram train/val overlap report

    @property
    def train_tokens(self) -> int:
        return self.steps * self.batch * self.ctx


TRACKS = {
    # byte-level model on the toy crawl: 960 x 32 x 128 = 3,932,160 training bytes per run
    "toy": TrackConfig(vocab_size=256, d_model=128, n_layers=2, n_heads=4, ctx=128, batch=32,
                       micro_batch=32, steps=960, lr=3e-3, val_tokens=2**17, overlap_n=50),
    # GPT-2 tokens on real crawl text: 1024 x 32 x 256 = 8,388,608 training tokens per run
    "real": TrackConfig(vocab_size=50257, d_model=256, n_layers=4, n_heads=4, ctx=256, batch=32,
                        micro_batch=8, steps=1024, lr=1e-3, val_tokens=2**20, overlap_n=13),
}


def config_hash(cfg: TrackConfig) -> str:
    return hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# TODO 1: the toy pipeline (uses your Week 12 exercises)
# ---------------------------------------------------------------------------
def load_exercises():
    """Your weeks/w12/exercises.py (the solutions mirror loads the reference solutions)."""
    path = HERE.parent / "exercises.py"
    spec = importlib.util.spec_from_file_location("w12_exercises", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


STOP_WORDS = {"the", "be", "to", "of", "and", "that", "have", "with"}  # Gopher's list


def toy_pipeline(docs: list[str]) -> list[str]:
    """TODO: filter the toy crawl. Return the kept documents (possibly edited), in input order.

    You get the page texts only (no labels). Use your exercises; a pipeline in the order
    of FineWeb and A4 that passes the target:
        1. exact document dedup: a BloomFilter (Exercise 7) over normalize_text(doc);
        2. near-duplicate dedup: 5-word shingles of normalize_text(doc).split(),
           minhash_signatures with 112 permutations, LSH with 14 bands x 8 rows,
           dedup_keep_mask (Exercises 1, 3-5);
        3. boilerplate: corpus-wide exact line dedup as in A4 §3.1 (count every stripped
           line across the corpus by a hash of it, then delete each line seen more than
           once); drop documents left with fewer than 30 words;
        4. language: keep documents containing at least 2 of the Gopher STOP_WORDS;
        5. quality: fineweb_line_filters(doc)["keep"] and gopher_repetition_keep(doc)
           (Exercises 2 and 6).
    Print how many documents each step removes: you will need those numbers in the write-up.
    """
    ex = load_exercises()
    n0 = len(docs)
    # 1. exact document dedup with a Bloom filter (one false positive in 10^4 is affordable)
    m, k = ex.bloom_params(len(docs), 1e-4)
    bloom = ex.BloomFilter(m, k, seed=0)
    docs = [d for d in docs if bloom.add_if_new(ex.normalize_text(d))]
    n1 = len(docs)
    # 2. MinHash + LSH near-duplicate dedup, clusters joined transitively
    shingles = [ex.word_ngrams(ex.normalize_text(d).split(), 5) for d in docs]
    sig = ex.minhash_signatures(shingles, num_perm=112, seed=1)
    keep = ex.dedup_keep_mask(len(docs), ex.lsh_candidate_pairs(sig, 14, 8))
    docs = [d for d, kp in zip(docs, keep) if kp]
    n2 = len(docs)
    # 3. corpus-wide exact line dedup (boilerplate), then a minimum length
    def line_key(line: str) -> bytes:
        return hashlib.blake2b(line.strip().encode("utf-8"), digest_size=8).digest()

    counts = Counter(line_key(line) for d in docs for line in d.split("\n") if line.strip())
    docs = ["\n".join(ln for ln in d.split("\n") if ln.strip() and counts[line_key(ln)] == 1) for d in docs]
    docs = [d for d in docs if len(d.split()) >= 30]
    n3 = len(docs)
    # 4. language: Gopher's stop-word rule
    docs = [d for d in docs if len(STOP_WORDS & set(d.lower().split())) >= 2]
    n4 = len(docs)
    # 5. quality heuristics
    docs = [d for d in docs if ex.fineweb_line_filters(d)["keep"] and ex.gopher_repetition_keep(d)]
    n5 = len(docs)
    print(f"exact dedup -{n0 - n1}, near dedup -{n1 - n2}, line dedup + length -{n2 - n3}, "
          f"language -{n3 - n4}, quality -{n4 - n5}: kept {n5} of {n0}")
    return docs


# ---------------------------------------------------------------------------
# TODO 2: equal tokens, no repetition
# ---------------------------------------------------------------------------
def sample_windows(n_tokens: int, ctx: int, n_windows: int, seed: int) -> np.ndarray:
    """TODO: start offsets of n_windows training windows, without repetition.

    A window is ctx + 1 consecutive tokens (inputs and shifted targets). Candidate starts
    are 0, ctx, 2 ctx, ... with start + ctx + 1 <= n_tokens, so no target token is used
    twice. Pick n_windows of them uniformly without replacement with
    np.random.default_rng(seed).choice(..., replace=False) and return them as int64
    multiples of ctx, in the order chosen. If there are fewer candidates than n_windows,
    raise ValueError: the arm would have to repeat data, and the comparison would no
    longer be at equal unique tokens.
    """
    n_avail = (n_tokens - 1) // ctx
    if n_windows > n_avail:
        raise ValueError(f"need {n_windows} windows of {ctx} tokens but the data has {n_avail}: "
                         "this arm would repeat data. Add more source data.")
    rng = np.random.default_rng(seed)
    return rng.choice(n_avail, size=n_windows, replace=False).astype(np.int64) * ctx


# ---------------------------------------------------------------------------
# TODO 3: train/validation n-gram overlap (a contamination report)
# ---------------------------------------------------------------------------
def ngram_overlap(train: np.ndarray, val: np.ndarray, n: int) -> float:
    """TODO: fraction of the validation n-grams (one per position) that occur anywhere in train.

    Hash every length-n window of each 1-D integer array to one uint64 with a polynomial
    rolling hash, h = sum_j x[i + j] * B^(n - 1 - j) mod 2^64 (B = 1_000_003; NumPy uint64
    arithmetic wraps, which is the mod), built with n vectorized passes, not a Python loop
    over positions. Then return np.isin(val_hashes, np.unique(train_hashes)).mean().
    Return 0.0 if either array is shorter than n. This is the 13-gram decontamination test
    of GPT-3 and the A4 handout, applied to what the model trained on.
    """
    if len(train) < n or len(val) < n:
        return 0.0

    def hashes(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x).astype(np.uint64)
        m = len(x) - n + 1
        h = np.zeros(m, dtype=np.uint64)
        base = np.uint64(1_000_003)
        for j in range(n):
            h = h * base + x[j : j + m]  # uint64 wraps around: arithmetic mod 2^64
        return h

    return float(np.isin(hashes(val), np.unique(hashes(train))).mean())


# ---------------------------------------------------------------------------
# The toy crawl (provided)
# ---------------------------------------------------------------------------
SITES = ["kidsreads", "storytime", "bedtimehub", "talesforall", "minifables", "readaloud"]
SEO_WORDS = ("cheap toys best buy online kids books sale free shipping deal discount 2026 top gift "
             "puzzle games story app download fast").split()
SPAM = ["Click here to claim your free prize now!", "Limited offer: buy two books, get one free!",
        "You are our lucky visitor today, claim your reward!", "Subscribe now and win a new tablet!"]
ITEMS = "teddy bear|wooden train|picture book|crayon set|toy car|kite|ball|puzzle|doll house".split("|")
ERRORS = ["404 Not Found", "Page not found.", "Access denied", "Loading...", "Error 503: Service Unavailable",
          "This page has moved."]


def _header(site: str) -> list[str]:
    return [f"{site}.example | Home | Stories | About | Contact", "Menu", "Search"]


def _footer(site: str) -> list[str]:
    return ["Share this story: Facebook | Twitter | Email", f"© 2026 {site}.example. All rights reserved.",
            "Privacy Policy | Terms of Use | Cookie Settings", "We use cookies to improve your experience. Accept"]


def _page(story: str, rng: np.random.Generator) -> str:
    if rng.random() < 0.5:
        return story
    site = SITES[rng.integers(len(SITES))]
    return "\n".join(_header(site) + story.split("\n") + _footer(site))


def make_toy_crawl(stories: list[str], seed: int = 0) -> list[dict]:
    """A synthetic crawl: clean story pages plus the junk a real crawl is full of."""
    rng = np.random.default_rng(seed)
    pages = [{"kind": "clean", "text": _page(s, rng)} for s in stories]
    popular = [p["text"] for p in pages[:80]]
    zipf = 1 / np.arange(1, 81)
    for i in rng.choice(80, size=1500, p=zipf / zipf.sum()):  # exact copies (mirrors, archives)
        pages.append({"kind": "exact_dup", "text": popular[i]})
    templates = stories[80:130]
    for _ in range(1500):  # near-duplicates: the same story with one or two words changed
        words = templates[rng.integers(len(templates))].split(" ")
        for _ in range(rng.integers(1, 3)):
            words[rng.integers(len(words))] = ["Mia", "Tom", "Ben", "red", "big", "happy"][rng.integers(6)]
        pages.append({"kind": "near_dup", "text": _page(" ".join(words), rng)})
    for _ in range(600):  # keyword-stuffed SEO pages
        lines = [" ".join(rng.choice(SEO_WORDS, size=rng.integers(3, 7))) for _ in range(rng.integers(20, 41))]
        pages.append({"kind": "seo", "text": "\n".join(lines)})
    letters = "abcdefghijklmnopqrstuvwxyz"
    sub = dict(zip(letters, rng.permutation(list(letters))))
    sub.update({c.upper(): v.upper() for c, v in list(sub.items())})
    for s in stories[130:1330]:  # another language: a letter-substitution cipher of English
        pages.append({"kind": "foreign", "text": "".join(sub.get(c, c) for c in s)})
    for _ in range(500):  # product tables
        rows = ["SKU | Item | Price | Stock"] + [
            f"{rng.integers(10000, 99999)} | {ITEMS[rng.integers(len(ITEMS))]} | ${rng.integers(1, 99)}.99 | "
            f"{rng.integers(0, 500)}" for _ in range(rng.integers(20, 41))]
        pages.append({"kind": "table", "text": "\n".join(rows)})
    for _ in range(500):  # repeated-sentence spam
        pages.append({"kind": "spam", "text": "\n".join([SPAM[rng.integers(len(SPAM))]] * int(rng.integers(15, 31)))})
    for _ in range(300):  # error and stub pages
        pages.append({"kind": "error", "text": ERRORS[rng.integers(len(ERRORS))]})
    order = rng.permutation(len(pages))
    return [dict(id=int(j), **pages[i]) for j, i in enumerate(order)]


def read_stories(path: str) -> list[str]:
    text = Path(path).read_text(encoding="utf-8")
    stories = [s.strip() for s in text.split("<|endoftext|>")]
    return [s for s in stories[1:] if len(s.split()) >= 30]  # the file starts mid-story


def cmd_toy_data(args) -> None:
    stories = read_stories(args.stories)
    n_val = 600
    if len(stories) < 7000 + n_val:
        raise SystemExit(f"need at least {7000 + n_val} stories, got {len(stories)}")
    crawl_src, val = stories[:7000], stories[-n_val:]  # validation stories never enter the crawl
    pages = make_toy_crawl(crawl_src, seed=0)
    out = Path(args.out) / "toy"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "raw.jsonl", "w") as f:
        for p in pages:
            f.write(json.dumps(p) + "\n")
    (out / "unfiltered.txt").write_text("\n\n".join(p["text"] for p in pages), encoding="utf-8")
    (out / "val.txt").write_text("\n\n".join(val), encoding="utf-8")
    kinds = Counter(p["kind"] for p in pages)
    print(f"wrote {len(pages)} pages to {out}: {dict(kinds)}")


def cmd_toy_filter(args) -> None:
    out = Path(args.out) / "toy"
    pages = [json.loads(line) for line in open(out / "raw.jsonl")]
    t0 = time.time()
    kept = toy_pipeline([p["text"] for p in pages])
    (out / "filtered.txt").write_text("\n\n".join(kept), encoding="utf-8")  # the training stream
    with open(out / "filtered.jsonl", "w") as f:  # one document per line: evaluate.py audits it
        for d in kept:
            f.write(json.dumps({"text": d}) + "\n")
    # Diagnostic only (your pipeline never sees the labels): label each kept document by the
    # kinds of the pages that contain its longest line.
    line_kinds: dict[str, set] = {}
    for p in pages:
        for ln in p["text"].split("\n"):
            line_kinds.setdefault(ln.strip(), set()).add(p["kind"])
    labels = Counter("+".join(sorted(line_kinds.get(max((ln.strip() for ln in d.split("\n")), key=len), {"?"})))
                     for d in kept)
    print("kept documents by source kind:", dict(labels.most_common()))
    print(f"exact duplicates left: {len(kept) - len(set(kept))}")
    size_u, size_f = (out / "unfiltered.txt").stat().st_size, (out / "filtered.txt").stat().st_size
    print(f"filtered.txt: {size_f:,} bytes ({size_f / size_u:.0%} of unfiltered) in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------
# Model (provided): a small pre-norm GPT
# ---------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    def __init__(self, cfg: TrackConfig):
        super().__init__()
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.ctx, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg.d_model, cfg.n_heads) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.ln_f(x) @ self.tok.weight.T  # tied output embedding


# ---------------------------------------------------------------------------
# Training and evaluation (provided)
# ---------------------------------------------------------------------------
def load_tokens(path: str, track: str) -> np.ndarray:
    if track == "toy":
        return np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)  # UTF-8 bytes
    return np.memmap(path, dtype=np.uint16, mode="r")


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def lr_at(step: int, total: int, peak: float, warmup_frac: float = 0.05, final_frac: float = 0.1) -> float:
    warm = max(1, int(warmup_frac * total))
    if step < warm:
        return peak * (step + 1) / warm
    t = (step - warm) / max(1, total - warm)
    return peak * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * t)))


def batch_from(data: np.ndarray, starts: np.ndarray, ctx: int, device) -> torch.Tensor:
    return torch.from_numpy(np.stack([np.asarray(data[s : s + ctx + 1], dtype=np.int64) for s in starts])).to(device)


@torch.no_grad()
def eval_loss(model: TinyLM, val: np.ndarray, cfg: TrackConfig, device) -> float:
    model.eval()
    starts = np.arange(0, cfg.val_tokens - cfg.ctx + 1, cfg.ctx)  # non-overlapping windows
    total, count = 0.0, 0
    for i in range(0, len(starts), cfg.micro_batch):
        xy = batch_from(val, starts[i : i + cfg.micro_batch], cfg.ctx, device)
        logits = model(xy[:, :-1]).float()
        total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), xy[:, 1:].reshape(-1), reduction="sum").item()
        count += xy[:, 1:].numel()
    model.train()
    return total / count


def train_run(track: str, arm: str, seed: int, train_path: str, val_path: str, device: str, out: Path) -> dict:
    cfg = TRACKS[track]
    data, val = load_tokens(train_path, track), load_tokens(val_path, track)
    if len(val) < cfg.val_tokens + 1:
        raise SystemExit(f"validation file has {len(val)} tokens; need {cfg.val_tokens + 1}")
    n_windows = cfg.steps * cfg.batch
    starts = sample_windows(len(data), cfg.ctx, n_windows, seed)
    assert len(set(starts.tolist())) == n_windows, "sample_windows returned a repeated window"
    torch.manual_seed(seed)
    model = TinyLM(cfg).to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=cfg.lr, betas=(0.9, 0.95))
    n_micro = cfg.batch // cfg.micro_batch
    t0, loss_log = time.time(), []
    for step in range(cfg.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg.steps, cfg.lr)
        step_loss = 0.0
        for mi in range(n_micro):
            lo = step * cfg.batch + mi * cfg.micro_batch
            xy = batch_from(data, starts[lo : lo + cfg.micro_batch], cfg.ctx, device)
            logits = model(xy[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), xy[:, 1:].reshape(-1)) / n_micro
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        loss_log.append(step_loss)
        if step % max(1, cfg.steps // 8) == 0 or step == cfg.steps - 1:
            print(f"  [{track}/{arm}/seed {seed}] step {step:5d}/{cfg.steps}  train loss {step_loss:.4f}  "
                  f"{time.time() - t0:6.0f} s", flush=True)
    val_loss = eval_loss(model, val, cfg, device)
    seen = np.concatenate([np.asarray(data[s : s + cfg.ctx + 1]) for s in starts])  # what the model trained on
    rec = {
        "track": track, "arm": arm, "seed": seed, "config": asdict(cfg), "config_hash": config_hash(cfg),
        "train_file": str(train_path), "train_sha256": file_sha256(train_path), "tokens_available": int(len(data)),
        "windows_available": int((len(data) - 1) // cfg.ctx), "windows_used": int(n_windows),
        "unique_windows": int(len(set(starts.tolist()))), "train_tokens": int(n_windows * cfg.ctx),
        "val_file": str(val_path), "val_sha256": hashlib.sha256(np.asarray(val[: cfg.val_tokens + 1]).tobytes()).hexdigest()[:16],
        "val_tokens": int(cfg.val_tokens), "val_loss": float(val_loss),
        "final_train_loss": float(np.mean(loss_log[-10:])),
        "val_ngram_overlap": ngram_overlap(seen, np.asarray(val[: cfg.val_tokens + 1]), cfg.overlap_n),
        "overlap_n": cfg.overlap_n, "seconds": round(time.time() - t0, 1), "device": device,
        "date": time.strftime("%Y-%m-%d"),
    }
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"  -> val loss {val_loss:.4f} ({'nats/byte' if track == 'toy' else 'nats/token'}), "
          f"{rec['seconds']:.0f} s, {cfg.overlap_n}-gram overlap {rec['val_ngram_overlap']:.4f}")
    return rec


def cmd_train(args) -> None:
    if args.track == "toy":
        toy = Path(args.out) / "toy"
        args.train_bin = args.train_bin or str(toy / f"{args.arm}.txt")
        args.val_bin = args.val_bin or str(toy / "val.txt")
    if not args.train_bin or not args.val_bin:
        raise SystemExit("--train-bin and --val-bin are required for the real track")
    train_run(args.track, args.arm, args.seed, args.train_bin, args.val_bin, args.device, Path(args.out))


def cmd_toy_train(args) -> None:
    for seed in args.seeds:
        for arm in ("unfiltered", "filtered"):
            args.arm, args.seed, args.track, args.train_bin, args.val_bin = arm, seed, "toy", None, None
            cmd_train(args)


def main(argv=None) -> int:
    torch.set_num_threads(2)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(OUT), help="output directory (default weeks/w12/build/out)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("toy-data")
    s.add_argument("--stories", required=True, help="TinyStoriesV2-GPT4-valid.txt (the Week 8 download)")
    sub.add_parser("toy-filter")
    s = sub.add_parser("toy-train")
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    s.add_argument("--device", default="cpu")
    s = sub.add_parser("train")
    s.add_argument("--track", choices=sorted(TRACKS), required=True)
    s.add_argument("--arm", choices=["filtered", "unfiltered"], required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--train-bin", default=None)
    s.add_argument("--val-bin", default=None)
    s.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    {"toy-data": cmd_toy_data, "toy-filter": cmd_toy_filter, "toy-train": cmd_toy_train, "train": cmd_train}[args.cmd](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
