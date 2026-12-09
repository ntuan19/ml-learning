"""Week 17 build, part 3 (solved): an 8-gram contamination scan of nanochat's eval sets.

Run it inside the nanochat venv, which has pyarrow and nanochat's `tasks` package:

    cd ~/ml-assignments/nanochat && source .venv/bin/activate
    python ~/ml-learning/weeks/w17/build/starter.py \\
        --out ~/ml-assignments/w17-run/contamination.json --pretrain-shards 8

What it does (Llama 3, section 5.1.4, with words instead of tokens):
  1. Loads the five ChatCORE eval sets (ARC-Easy and ARC-Challenge test, MMLU test, GSM8K test,
     HumanEval) and turns every example into normalized words.
  2. Indexes every 8-gram of every eval example (a few million at most).
  3. Streams two corpora once each and records which of those 8-grams occur in them:
        sft       the SFT training mixture: SmolTalk train, MMLU auxiliary_train, GSM8K train
        pretrain  the first --pretrain-shards ClimbMix training shards (base_train reads them first)
  4. For every eval example, computes the coverage ratio (the share of its words inside a
     matched 8-gram) against each corpus, and writes a summary per eval set and corpus.

Coverage against "the 8-grams of the corpus" equals coverage against "the eval 8-grams found
in the corpus", so the corpus never has to be held in memory.

Test the core functions without any downloads:  python starter.py --self-test
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Iterable

N = 8
THRESHOLDS = (0.2, 0.5, 0.8)
EVAL_SETS = ("ARC-Easy", "ARC-Challenge", "MMLU", "GSM8K", "HumanEval")
_NON_WORD = re.compile(r"[^0-9a-z]+")


# ---------------------------------------------------------------------------
# Given: text normalization and how each dataset row becomes text
# ---------------------------------------------------------------------------
def normalize(text: str) -> list[str]:
    """Lowercase, turn every run of non-alphanumeric characters into one space, split."""
    return _NON_WORD.sub(" ", text.lower()).split()


def example_text(name: str, row: dict) -> str:
    """The raw content of one dataset row, without nanochat's prompt template.

    Using the raw fields matters: the template words ("Multiple Choice question", "Respond
    only with the letter") are identical in MMLU test and MMLU auxiliary_train and would
    match everywhere.
    """
    if name in ("ARC-Easy", "ARC-Challenge"):
        return " ".join([row["question"], *row["choices"]["text"]])
    if name in ("MMLU", "MMLU-aux"):
        return " ".join([row["question"], *row["choices"]])
    if name == "GSM8K":
        return row["question"] + " " + row["answer"]
    if name == "HumanEval":
        return row["prompt"] + " " + row["canonical_solution"]
    if name == "SmolTalk":
        return " ".join(m["content"] for m in row["messages"] if isinstance(m["content"], str))
    raise ValueError(f"unknown dataset {name}")


# ---------------------------------------------------------------------------
# TODO 1-4 (solved here)
# ---------------------------------------------------------------------------
def build_index(eval_words: dict[str, list[list[str]]], n: int = N) -> set[tuple]:
    """Every n-gram (as a tuple of words) of every example of every eval set."""
    index: set[tuple] = set()
    for examples in eval_words.values():
        for words in examples:
            index.update(zip(*(words[i:] for i in range(n))))   # all n-grams in one pass
    return index


def scan(docs: Iterable[str], index: set[tuple], n: int = N) -> tuple[set[tuple], int]:
    """Stream `docs` once; return (the index n-grams that occur in any doc, number of docs).

    Never store the documents: normalize one, take its n-grams, keep the hits, move on.
    """
    found: set[tuple] = set()
    count = 0
    for text in docs:
        words = normalize(text)
        count += 1
        if len(words) >= n:
            grams = set(zip(*(words[i:] for i in range(n))))
            found |= grams & index                               # set intersection runs in C
    return found, count


def coverage(words: list[str], found: set[tuple], n: int = N) -> float:
    """Share of `words` covered by at least one n-gram in `found` (Exercise 5)."""
    L = len(words)
    if L < n:
        return 0.0
    covered = [False] * L
    for i in range(L - n + 1):
        if tuple(words[i:i + n]) in found:
            for j in range(i, i + n):
                covered[j] = True
    return sum(covered) / L


def summarize(ratios: list[float], thresholds: Iterable[float] = THRESHOLDS) -> dict:
    """{"n_examples", "mean_ratio", "frac_ge_<t>" for each t, "frac_eq_1"} over the ratios."""
    k = len(ratios)
    if k == 0:
        raise ValueError("no examples")
    out = {"n_examples": k, "mean_ratio": sum(ratios) / k}
    for t in thresholds:
        out[f"frac_ge_{t}"] = sum(r >= t for r in ratios) / k
    out["frac_eq_1"] = sum(r == 1.0 for r in ratios) / k
    return out


# ---------------------------------------------------------------------------
# Given: data loading through nanochat (imports are lazy so --self-test needs nothing)
# ---------------------------------------------------------------------------
def _rows(task) -> Iterable[dict]:
    """Rows of a nanochat Task's underlying table, in storage order, batch by batch."""
    for batch in task.ds.table.to_batches():
        yield from batch.to_pylist()


def load_eval_sets(limit: int | None) -> dict[str, list[list[str]]]:
    from tasks.arc import ARC
    from tasks.gsm8k import GSM8K
    from tasks.humaneval import HumanEval
    from tasks.mmlu import MMLU

    tasks = {"ARC-Easy": ARC(subset="ARC-Easy", split="test"),
             "ARC-Challenge": ARC(subset="ARC-Challenge", split="test"),
             "MMLU": MMLU(subset="all", split="test"),
             "GSM8K": GSM8K(subset="main", split="test"),
             "HumanEval": HumanEval()}
    out = {}
    for name, task in tasks.items():
        rows = list(_rows(task))[:limit]
        out[name] = [normalize(example_text(name, r)) for r in rows]
        print(f"eval {name}: {len(out[name])} examples", flush=True)
    return out


def iter_sft_docs(smoltalk_limit: int | None) -> Iterable[str]:
    from tasks.gsm8k import GSM8K
    from tasks.mmlu import MMLU
    from tasks.smoltalk import SmolTalk

    for i, row in enumerate(_rows(SmolTalk(split="train"))):
        if smoltalk_limit is not None and i >= smoltalk_limit:
            break
        yield example_text("SmolTalk", row)
    for row in _rows(MMLU(subset="all", split="auxiliary_train")):
        yield example_text("MMLU-aux", row)
    for row in _rows(GSM8K(subset="main", split="train")):
        yield example_text("GSM8K", row)


def iter_pretrain_docs(num_shards: int) -> Iterable[str]:
    import pyarrow.parquet as pq
    from nanochat.dataset import list_parquet_files

    shards = list_parquet_files()[:-1][:num_shards]                # the last file is the val shard
    if len(shards) < num_shards:
        print(f"warning: only {len(shards)} train shards on disk; run python -m nanochat.dataset -n {num_shards}")
    for path in shards:
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            yield from pf.read_row_group(rg).column("text").to_pylist()


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def run(eval_words, corpora: dict[str, Iterable[str]], meta: dict, n: int = N) -> dict:
    index = build_index(eval_words, n)
    print(f"indexed {len(index):,} distinct {n}-grams", flush=True)
    result = {"n": n, "normalization": "lowercase, non-alphanumeric runs -> space, whitespace split",
              "index_ngrams": len(index), "corpora": {}, "results": {name: {} for name in eval_words}}
    for cname, docs in corpora.items():
        t0 = time.time()
        found, ndocs = scan(docs, index, n)
        result["corpora"][cname] = {**meta.get(cname, {}), "docs": ndocs, "matched_ngrams": len(found),
                                    "seconds": round(time.time() - t0, 1)}
        print(f"{cname}: {ndocs:,} docs, {len(found):,} eval {n}-grams found", flush=True)
        for name, examples in eval_words.items():
            result["results"][name][cname] = summarize([coverage(w, found, n) for w in examples])
    return result


def self_test() -> None:
    evals = {"A": [normalize("the cat sat on the mat and then it slept all day long"),
                   normalize("short one")]}
    corpus = ["Yesterday THE cat sat on the mat, and then it slept!", "unrelated text " * 5]
    res = run(evals, {"c": iter(corpus)}, {})
    s = res["results"]["A"]["c"]
    # 13 words; 8-grams found: "the cat sat on the mat and then", "cat sat on the mat and then it",
    # "sat on the mat and then it slept" -> words 0..9 covered = 10/13
    assert abs(s["mean_ratio"] - (10 / 13 + 0.0) / 2) < 1e-12, s
    assert s["frac_ge_0.5"] == 0.5 and s["frac_eq_1"] == 0.0 and res["corpora"]["c"]["docs"] == 2
    print("self-test: OK")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("contamination.json"))
    ap.add_argument("--pretrain-shards", type=int, default=8, help="ClimbMix train shards to scan (~92 MB each)")
    ap.add_argument("--smoltalk-limit", type=int, default=None, help="scan only the first K SmolTalk rows")
    ap.add_argument("--eval-limit", type=int, default=None, help="debug: only the first K examples per eval set")
    ap.add_argument("--self-test", action="store_true", help="check the core functions on a toy example")
    args = ap.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    eval_words = load_eval_sets(args.eval_limit)
    corpora = {"sft": iter_sft_docs(args.smoltalk_limit), "pretrain": iter_pretrain_docs(args.pretrain_shards)}
    meta = {"sft": {"sources": ["SmolTalk train" + (f" (first {args.smoltalk_limit})" if args.smoltalk_limit else ""),
                                "MMLU auxiliary_train", "GSM8K main train"]},
            "pretrain": {"sources": ["ClimbMix train shards"], "shards": args.pretrain_shards}}
    result = run(eval_words, corpora, meta)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
