"""Grade the Week 8 build: your Assignment 1 tokenizer and model code.

    A1=~/ml-assignments/cs336-assignment1-basics
    uv run --project $A1 python weeks/w08/build/evaluate.py              # everything
    uv run --project $A1 python weeks/w08/build/evaluate.py --no-tests   # skip the A1 unit tests

Run it with the Assignment 1 environment: it imports your tokenizer through the
assignment's tests/adapters.py (--a1, default ~/ml-assignments/cs336-assignment1-basics)
and reads what starter.py wrote in --out (default weeks/w08/build/out):
    ts10k.json                    your TinyStories tokenizer (hex JSON, see starter.py)
    log.json                      training time and peak memory, written by starter.py
    ts_valid.npy, ts_train.npy    uint16 token ids
    owt32k.json                   your OpenWebText tokenizer (checked if present)
The data comes from --data (default <a1>/data).

Target (BUILD.md): the Assignment 1 tokenizer, BPE and model tests pass; the
TinyStories tokenizer is well formed, its first 1,000 merges equal the reference
run's, it was trained within 30 min and 30 GB, compresses TinyStories valid to the
calibrated bytes/token +- 0.01, round-trips it exactly, encodes at >= 2 MB/s in one
process, and the uint16 arrays equal your encoder's output. Exit code 0 on PASS,
1 on FAIL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPECIAL = "<|endoftext|>"
TS_VALID = "TinyStoriesV2-GPT4-valid.txt"
TS_TRAIN = "TinyStoriesV2-GPT4-train.txt"

# Calibration (BUILD.md, "How the target was set"): a reference trainer that matches the
# assignment's reference merges exactly, trained on TinyStories train with vocab 10,000.
REF_BYTES_PER_TOKEN = 4.1169      # TinyStories valid: 22,502,601 bytes / 5,465,883 tokens
REF_VALID_TOKENS = 5_465_883
REF_TRAIN_TOKENS = 541_229_347    # TinyStories train: 2,227,753,162 bytes
REF_MERGES_SHA = "98251735666c27625482c584dafc79b69fe9602e3f8b63776e77bcae32e72368"  # first 1,000 merges
TOL_BYTES_PER_TOKEN = 0.01
MIN_MB_PER_S = 2.0
A1_TESTS = ["tests/test_train_bpe.py", "tests/test_tokenizer.py", "tests/test_model.py",
            "tests/test_nn_utils.py::test_softmax_matches_pytorch"]


def load_tokenizer_json(path: Path):
    data = json.loads(path.read_text())
    vocab = {int(i): bytes.fromhex(h) for i, h in data["vocab"].items()}
    merges = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in data["merges"]]
    return vocab, merges, data.get("special_tokens", [])


def structure_problems(vocab, merges, specials, vocab_size: int) -> list[str]:
    """What is wrong with a byte-level BPE vocabulary of the assignment's shape."""
    problems = []
    n_merges = vocab_size - 256 - 1
    if len(vocab) != vocab_size or set(vocab) != set(range(vocab_size)):
        problems.append(f"vocab has {len(vocab)} ids, need exactly 0..{vocab_size - 1}")
    if len(merges) != n_merges:
        problems.append(f"{len(merges)} merges, need {n_merges} (= {vocab_size} - 256 bytes - 1 special)")
    values = list(vocab.values())
    if len(set(values)) != len(values):
        problems.append("duplicate tokens in vocab")
    tokens = set(values)
    if not all(bytes([b]) in tokens for b in range(256)):
        problems.append("some of the 256 single bytes are missing")
    if specials != [SPECIAL] or SPECIAL.encode() not in tokens:
        problems.append(f"special tokens should be [{SPECIAL!r}] and in the vocab")
    bad = [m for m in merges if m[0] not in tokens or m[1] not in tokens or m[0] + m[1] not in tokens]
    if bad:
        problems.append(f"{len(bad)} merges whose parts or result are not in the vocab, e.g. {bad[0]}")
    return problems


def merges_sha(merges, n: int = 1000) -> str:
    return hashlib.sha256("\n".join(a.hex() + " " + b.hex() for a, b in merges[:n]).encode()).hexdigest()


def run_a1_tests(a1: Path) -> tuple[bool, str]:
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *A1_TESTS]
    try:
        proc = subprocess.run(cmd, cwd=a1, capture_output=True, text=True, timeout=3600)
    except subprocess.TimeoutExpired:
        return False, "timed out after 1 h"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return proc.returncode == 0, (lines[-1] if lines else proc.stderr.strip()[-200:])


def grade(a1: Path, out: Path, data: Path, run_tests: bool) -> bool:
    rows, ok = [], True

    def check(name: str, value, passed: bool | None, note: str = "") -> None:
        nonlocal ok
        status = "SKIP" if passed is None else ("PASS" if passed else "FAIL")
        ok &= passed is not False
        rows.append((status, name, value, note))

    if run_tests:
        passed, summary = run_a1_tests(a1)
        check("A1 tests: BPE, tokenizer, model, softmax", "", passed, summary)

    tok_file, valid_file = out / "ts10k.json", data / TS_VALID
    if not tok_file.exists() or not valid_file.exists():
        print(f"FAIL: need {tok_file} (run starter.py train-ts) and {valid_file} (see the A1 README).")
        return False
    vocab, merges, specials = load_tokenizer_json(tok_file)
    problems = structure_problems(vocab, merges, specials, 10_000)
    check("ts10k.json well formed", len(vocab), not problems, "; ".join(problems) or "10,000 tokens, 9,743 merges")
    check("first 1,000 merges equal the reference", "", merges_sha(merges) == REF_MERGES_SHA,
          "the assignment's rules make BPE training deterministic; train on TinyStories train")

    log = json.loads((out / "log.json").read_text()) if (out / "log.json").exists() else {}
    secs, rss = log.get("ts_train_seconds"), log.get("ts_peak_rss_gb")
    check("TinyStories training time (s)", secs if secs is not None else "-",
          secs is not None and secs <= 1800, "limit 30 min, hint < 2 min (from log.json)")
    check("TinyStories peak memory (GB)", rss if rss is not None else "-",
          rss is not None and rss <= 30, "limit 30 GB (from log.json)")

    sys.path.insert(0, str(a1))
    import tests.adapters as adapters  # noqa: PLC0415  (needs the path set first)

    text = valid_file.read_text(encoding="utf-8")
    n_bytes = len(text.encode("utf-8"))
    tokenizer = adapters.get_tokenizer(vocab, merges, specials)   # fresh: no warm cache
    t0 = time.perf_counter()
    ids = list(tokenizer.encode(text))
    mb_s = n_bytes / (time.perf_counter() - t0) / 1e6
    bpt = n_bytes / len(ids)
    check("bytes/token on TinyStories valid", round(bpt, 4), abs(bpt - REF_BYTES_PER_TOKEN) <= TOL_BYTES_PER_TOKEN,
          f"reference {REF_BYTES_PER_TOKEN} +- {TOL_BYTES_PER_TOKEN} ({len(ids):,} tokens, reference {REF_VALID_TOKENS:,})")
    check("encode throughput (MB/s, one process)", round(mb_s, 2), mb_s >= MIN_MB_PER_S, f"target >= {MIN_MB_PER_S}")
    check("decode(encode(valid)) == valid", "", tokenizer.decode(ids) == text, "exact round trip")

    arr_file = out / "ts_valid.npy"
    if arr_file.exists():
        arr = np.load(arr_file, mmap_mode="r")
        same = arr.dtype == np.uint16 and arr.shape == (len(ids),) and np.array_equal(arr, np.asarray(ids))
        check("ts_valid.npy == encode(valid text)", arr.shape[0], same,
              f"dtype {arr.dtype}; must equal encode() of the whole file, not line by line")
    else:
        check("ts_valid.npy == encode(valid text)", "-", False, "missing: run starter.py encode")

    arr_file, train_file = out / "ts_train.npy", data / TS_TRAIN
    if arr_file.exists() and train_file.exists():
        arr = np.load(arr_file, mmap_mode="r")
        with open(train_file, encoding="utf-8") as f:
            head = f.read(2_000_000)
        head = head[: head.rfind(SPECIAL) + len(SPECIAL)]           # cut at a document boundary
        head_ids = np.asarray(list(tokenizer.encode(head)))
        same = arr.dtype == np.uint16 and len(arr) >= len(head_ids) and np.array_equal(arr[: len(head_ids)], head_ids)
        close = abs(len(arr) / REF_TRAIN_TOKENS - 1) <= 0.01
        check("ts_train.npy starts like encode(train)", len(arr), same and close,
              f"dtype {arr.dtype}; {len(arr):,} tokens, reference {REF_TRAIN_TOKENS:,} +- 1%")
    else:
        check("ts_train.npy starts like encode(train)", "-", False, "missing: run starter.py encode")

    owt = out / "owt32k.json"
    if owt.exists():
        o_vocab, o_merges, o_specials = load_tokenizer_json(owt)
        o_problems = structure_problems(o_vocab, o_merges, o_specials, 32_000)
        check("owt32k.json well formed", len(o_vocab), not o_problems, "; ".join(o_problems) or "32,000 tokens")
        o_secs = log.get("owt_train_seconds")
        check("OpenWebText training time (s)", o_secs if o_secs is not None else "-",
              o_secs is not None and o_secs <= 12 * 3600, "limit 12 h (from log.json)")
    else:
        check("owt32k.json", "-", None, "not trained yet: required for the rubric, not for this target")

    longest = max(vocab.values(), key=len)
    width = max(len(r[1]) for r in rows)
    for status, name, value, note in rows:
        print(f"{status}  {name:<{width}}  {value!s:>10}  {note}")
    print(f"INFO  longest token: {longest.decode('utf-8', errors='replace')!r} ({len(longest)} bytes)")
    print(f"\nbuild target: {'PASS' if ok else 'FAIL'}")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a1", type=Path, default=Path("~/ml-assignments/cs336-assignment1-basics"), help="your Assignment 1 checkout")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="folder written by starter.py")
    ap.add_argument("--data", type=Path, default=None, help="folder with the TinyStories files (default <a1>/data)")
    ap.add_argument("--no-tests", action="store_true", help="skip the Assignment 1 unit tests")
    args = ap.parse_args(argv)
    a1 = args.a1.expanduser().resolve()
    data = (args.data or a1 / "data").expanduser().resolve()
    return 0 if grade(a1, args.out.expanduser().resolve(), data, not args.no_tests) else 1


if __name__ == "__main__":
    sys.exit(main())
