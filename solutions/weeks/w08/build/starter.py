"""Week 8 build harness: train, save, encode and measure YOUR Assignment 1 tokenizer.

Run it with the Assignment 1 environment, so it imports your code through the
assignment's own test adapters (tests/adapters.py):

    A1=~/ml-assignments/cs336-assignment1-basics
    uv run --project $A1 python weeks/w08/build/starter.py train-ts      # TinyStories, 10K vocab
    uv run --project $A1 python weeks/w08/build/starter.py train-owt     # OpenWebText, 32K (overnight)
    uv run --project $A1 python weeks/w08/build/starter.py encode        # uint16 token arrays
    uv run --project $A1 python weeks/w08/build/starter.py experiments   # compression, throughput
    uv run --project $A1 python weeks/w08/build/evaluate.py              # PASS/FAIL

Options: --a1 DIR (default ~/ml-assignments/cs336-assignment1-basics), --data DIR
(default <a1>/data, where the assignment README downloads the data), --out DIR
(default weeks/w08/build/out). Every step adds its numbers to <out>/log.json.

This is the reference solution of the four functions the starter leaves as TODOs.
"""
from __future__ import annotations

import argparse
import json
import random
import resource
import sys
import time
from array import array
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPECIAL = "<|endoftext|>"
FILES = {
    "ts_train": "TinyStoriesV2-GPT4-train.txt",
    "ts_valid": "TinyStoriesV2-GPT4-valid.txt",
    "owt_train": "owt_train.txt",
    "owt_valid": "owt_valid.txt",
}


# ---------------------------------------------------------------------------
# Provided: plumbing
# ---------------------------------------------------------------------------
def load_adapters(a1: Path):
    """Import the assignment's tests/adapters.py, which calls your cs336_basics code."""
    sys.path.insert(0, str(a1))
    import tests.adapters as adapters  # noqa: PLC0415  (needs the path set first)

    return adapters


def peak_rss_gb() -> float:
    """Peak resident memory of this process plus its largest child, in GB.

    ru_maxrss is bytes on macOS and kilobytes on Linux. For children it is the
    largest single child, so with a worker pool the true total can be higher;
    `/usr/bin/time -l` (macOS) or `/usr/bin/time -v` (Linux) gives the full picture.
    """
    unit = 1 if sys.platform == "darwin" else 1024
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return (own + child) * unit / 1e9


def update_log(out: Path, **entries) -> None:
    path = out / "log.json"
    log = json.loads(path.read_text()) if path.exists() else {}
    log.update(entries)
    path.write_text(json.dumps(log, indent=2))


def sample_documents(path: Path, n: int = 10, seed: int = 0, max_bytes: int = 50_000_000) -> list[str]:
    """n random documents from the first max_bytes of a file (documents end with <|endoftext|>)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read(max_bytes)
    docs = [d for d in text.split(SPECIAL)[:-1] if d.strip()]  # the last piece may be cut off
    return random.Random(seed).sample(docs, n)


def show(token: bytes) -> str:
    return token.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# TODO 1 and 2: serialization
# ---------------------------------------------------------------------------
def save_tokenizer(path: Path, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]],
                   special_tokens: list[str]) -> None:
    """Write the tokenizer as JSON. evaluate.py reads exactly this format:

        {"vocab": {"<id>": "<hex of the token bytes>", ...},
         "merges": [["<hex a>", "<hex b>"], ...],          # in the order learned
         "special_tokens": ["<|endoftext|>"]}

    Hex, because many tokens are not valid UTF-8 on their own (bytes.hex / bytes.fromhex).
    """
    data = {
        "vocab": {str(i): b.hex() for i, b in vocab.items()},
        "merges": [[a.hex(), b.hex()] for a, b in merges],
        "special_tokens": list(special_tokens),
    }
    path.write_text(json.dumps(data))


def load_tokenizer(path: Path) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]], list[str]]:
    """Inverse of save_tokenizer: (vocab, merges, special_tokens)."""
    data = json.loads(path.read_text())
    vocab = {int(i): bytes.fromhex(h) for i, h in data["vocab"].items()}
    merges = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in data["merges"]]
    return vocab, merges, data["special_tokens"]


# ---------------------------------------------------------------------------
# TODO 3: streaming encode to a uint16 array
# ---------------------------------------------------------------------------
def encode_to_uint16(tokenizer, text_path: Path, out_path: Path) -> int:
    """Encode a text file with tokenizer.encode_iterable and save the ids as a uint16 .npy.

    Never read the whole text into memory (OpenWebText train is about 11 GB); holding
    the ids is fine, at 2 bytes each. Fail loudly if an id does not fit in 16 bits.
    The ids must equal tokenizer.encode(whole_file_text): evaluate.py checks that.
    Returns the number of tokens.
    """
    ids = array("H")                          # C unsigned short: 2 bytes, values 0..65535
    batch: list[int] = []
    with open(text_path, encoding="utf-8") as f:
        for token_id in tokenizer.encode_iterable(f):
            batch.append(token_id)
            if len(batch) >= 1 << 20:
                ids.extend(batch)             # OverflowError if an id is >= 65536
                batch.clear()
    ids.extend(batch)
    np.save(out_path, np.frombuffer(ids, dtype=np.uint16))
    return len(ids)


# ---------------------------------------------------------------------------
# TODO 4: compression ratio
# ---------------------------------------------------------------------------
def compression_ratio(tokenizer, docs: list[str]) -> float:
    """UTF-8 bytes per token over all the documents together (not a mean of ratios)."""
    n_bytes = sum(len(d.encode("utf-8")) for d in docs)
    n_tokens = sum(len(tokenizer.encode(d)) for d in docs)
    return n_bytes / n_tokens


# ---------------------------------------------------------------------------
# Provided: the steps
# ---------------------------------------------------------------------------
def step_train(args, adapters, name: str, vocab_size: int) -> None:
    src = args.data / FILES[f"{name}_train"]
    print(f"training {name} BPE, vocab {vocab_size}, on {src} ...", flush=True)
    t0 = time.perf_counter()
    vocab, merges = adapters.run_train_bpe(src, vocab_size, [SPECIAL])
    seconds = time.perf_counter() - t0
    save_tokenizer(args.out / f"{name}{vocab_size // 1000}k.json", vocab, merges, [SPECIAL])
    longest = max(vocab.values(), key=len)
    update_log(args.out, **{
        f"{name}_train_seconds": round(seconds, 1),
        f"{name}_peak_rss_gb": round(peak_rss_gb(), 2),
        f"{name}_longest_token": show(longest),
        f"{name}_longest_token_bytes": len(longest),
    })
    print(f"  {seconds:.1f} s, peak RSS {peak_rss_gb():.2f} GB, longest token {show(longest)!r} ({len(longest)} bytes)")


def tokenizer_for(args, adapters, name: str):
    path = args.out / {"ts": "ts10k.json", "owt": "owt32k.json"}[name]
    if not path.exists():
        return None
    return adapters.get_tokenizer(*load_tokenizer(path))


def step_encode(args, adapters) -> None:
    for name in ("ts", "owt"):
        tok = tokenizer_for(args, adapters, name)
        if tok is None:
            print(f"skipping {name}: no tokenizer in {args.out}")
            continue
        for split in ("valid", "train"):
            src = args.data / FILES[f"{name}_{split}"]
            t0 = time.perf_counter()
            n = encode_to_uint16(tok, src, args.out / f"{name}_{split}.npy")
            seconds = time.perf_counter() - t0
            mb_s = src.stat().st_size / seconds / 1e6
            update_log(args.out, **{f"{name}_{split}_tokens": n, f"{name}_{split}_encode_mb_s": round(mb_s, 2)})
            print(f"{name}_{split}: {n:,} tokens in {seconds:.0f} s ({mb_s:.2f} MB/s)")


def step_experiments(args, adapters) -> None:
    toks = {name: tokenizer_for(args, adapters, name) for name in ("ts", "owt")}
    samples = {name: sample_documents(args.data / FILES[f"{name}_valid"])
               for name in ("ts", "owt") if (args.data / FILES[f"{name}_valid"]).exists()}
    table = {}
    for tname, tok in toks.items():
        for dname, docs in samples.items():
            if tok is not None:
                table[f"{tname}_tokenizer_on_{dname}"] = round(compression_ratio(tok, docs), 3)
    print("bytes/token:", table)
    with open(args.data / FILES["ts_valid"], encoding="utf-8") as f:
        text = f.read(5_000_000)
    t0 = time.perf_counter()
    toks["ts"].encode(text)
    bytes_per_s = len(text.encode()) / (time.perf_counter() - t0)
    update_log(args.out, compression=table, ts_encode_bytes_per_s=round(bytes_per_s),
               pile_825gb_hours_single_process=round(825e9 / bytes_per_s / 3600, 1))
    print(f"throughput {bytes_per_s / 1e6:.2f} MB/s -> the Pile (825 GB) in {825e9 / bytes_per_s / 3600:.0f} h")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["train-ts", "train-owt", "encode", "experiments"])
    p.add_argument("--a1", type=Path, default=Path("~/ml-assignments/cs336-assignment1-basics").expanduser())
    p.add_argument("--data", type=Path, default=None)
    p.add_argument("--out", type=Path, default=HERE / "out")
    args = p.parse_args()
    args.data = (args.data or args.a1 / "data").expanduser()
    args.out.mkdir(parents=True, exist_ok=True)
    adapters = load_adapters(args.a1.expanduser())
    if args.step == "train-ts":
        step_train(args, adapters, "ts", 10_000)
    elif args.step == "train-owt":
        step_train(args, adapters, "owt", 32_000)
    elif args.step == "encode":
        step_encode(args, adapters)
    else:
        step_experiments(args, adapters)


if __name__ == "__main__":
    main()
