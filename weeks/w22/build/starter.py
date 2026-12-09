"""Week 22 build: a pairwise LLM judge for MT-Bench, run in both orders, checked against experts.

    python weeks/w22/build/starter.py --mock --split dev --limit 40   # offline plumbing test, no LLM
    python weeks/w22/build/starter.py --split dev --variant base      # iterate on dev (413 items)
    python weeks/w22/build/evaluate.py --verdicts weeks/w22/build/out/verdicts_dev_base.jsonl --split dev
    python weeks/w22/build/starter.py --split test --variant base     # the graded run, once, at the end
    python weeks/w22/build/evaluate.py --verdicts weeks/w22/build/out/verdicts_test_base.jsonl

The judge is any OpenAI-compatible chat-completions endpoint (BUILD.md, "Compute"):
    JUDGE_BASE_URL  default http://localhost:11434/v1 (Ollama on this machine, bound to localhost)
    JUDGE_MODEL     default qwen3:8b
    JUDGE_API_KEY   default "ollama" (Ollama ignores it; a hosted API needs your real key)
    JUDGE_EXTRA     optional JSON merged into every request body, e.g. '{"reasoning_effort": "minimal"}'

Outputs (out/ is git-ignored):
    out/verdicts_<split>_<variant>.jsonl  one row per item; the file evaluate.py grades
    out/traces_<split>_<variant>.jsonl    prompts, raw judge outputs and token usage, for error analysis
    out/cache.jsonl                       every LLM response, keyed by a hash of the request: reruns are free
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "check.py").exists())
sys.path.insert(0, str(ROOT / "weeks" / "w22" / "build"))
from evaluate import DATA, conservative, fetch_questions, item_key, load_items  # noqa: E402

OUT = ROOT / "weeks" / "w22" / "build" / "out"


# ---------------------------------------------------------------------------
# TODO 1: the prompt. Start from the paper's pairwise prompt (Zheng et al. 2023, Fig. 4
# in Appendix A; FastChat's "pair-v2"), in your own words, then add at least two more variants
# for the experiment log (BUILD.md, part 2). Every variant must make the judge END its reply
# with [[A]], [[B]] or [[C]] (tie), and must be added to VARIANTS.
# ---------------------------------------------------------------------------
VARIANTS = ("base",)


def build_prompt(question: str, answer_1: str, answer_2: str, variant: str = "base",
                 reference: str | None = None) -> list[dict]:
    """Chat messages that show answer_1 as "Assistant A" and answer_2 as "Assistant B".

    Return [{"role": "system", "content": ...}, {"role": "user", "content": ...}]. Keep the two
    answers in clearly marked blocks (the paper uses "[The Start of Assistant A's Answer]" ...
    "[The End of Assistant A's Answer]"), and never let the model names into the prompt.
    reference is the GPT-4 reference answer, which 39 of the 80 questions have (all of math and
    reasoning, most of coding, some extraction and STEM), else None: use it in a reference-guided
    variant (paper, section 3.4).
    """
    raise NotImplementedError("Build TODO 1: build_prompt")


# ---------------------------------------------------------------------------
# TODO 2: parse the verdict.
# ---------------------------------------------------------------------------
def parse_verdict(text: str | None) -> str | None:
    """Return "A", "B" or "C" from the judge's reply, or None if there is no valid verdict.

    Take the LAST [[A]] / [[B]] / [[C]]: explanations often quote the format before deciding.
    Reasoning models may put their thinking inside <think>...</think>; ignore anything in there.
    """
    raise NotImplementedError("Build TODO 2: parse_verdict")


# ---------------------------------------------------------------------------
# TODO 3: the HTTP client. Temperature 0, retries with exponential backoff and jitter on
# 429 / 5xx / network errors (honor Retry-After), and no retry on other 4xx (a bad key or
# a bad model name will not fix itself).
# ---------------------------------------------------------------------------
RETRY_CODES = (408, 429, 500, 502, 503, 504)


def call_llm(messages: list[dict], *, model: str, base_url: str, api_key: str, max_tokens: int = 1024,
             extra: dict | None = None, timeout: float = 120.0, tries: int = 6) -> tuple[str, dict]:
    """POST {base_url}/chat/completions; return (reply text, usage dict).

    Body: {"model", "messages", "temperature": 0, "max_tokens", **extra}; header
    "Authorization: Bearer <api_key>". The reply text is data["choices"][0]["message"]["content"]
    (it can be null) and the token counts are in data["usage"]. Retry the codes in RETRY_CODES and
    network errors, sleeping min(2**attempt, 60) seconds times a random factor in [0.5, 1.5)
    (or Retry-After, if the server sends it). Raise at once on any other HTTP error.
    """
    raise NotImplementedError("Build TODO 3: call_llm")


# ---------------------------------------------------------------------------
# Provided: a thread-safe JSONL cache, so a rerun (or a crash at item 300) costs nothing.
# ---------------------------------------------------------------------------
class Cache:
    def __init__(self, path: Path):
        self.path, self.lock, self.data = Path(path), threading.Lock(), {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.data[r["key"]] = r["value"]

    @staticmethod
    def key(request: dict) -> str:
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()

    def get(self, k: str):
        return self.data.get(k)

    def put(self, k: str, value) -> None:
        with self.lock:
            self.data[k] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps({"key": k, "value": value}) + "\n")


def make_llm(cache: Cache, model: str, base_url: str, api_key: str, max_tokens: int, extra: dict):
    """A callable messages -> (text, usage) that checks the cache first."""
    def llm(messages):
        k = Cache.key({"model": model, "base_url": base_url, "messages": messages,
                       "max_tokens": max_tokens, "extra": extra})
        hit = cache.get(k)
        if hit is not None:
            return hit["text"], {**hit["usage"], "cached": True}
        text, usage = call_llm(messages, model=model, base_url=base_url, api_key=api_key,
                               max_tokens=max_tokens, extra=extra)
        cache.put(k, {"text": text, "usage": usage})
        return text, usage
    return llm


def mock_llm(messages):
    """Offline stand-in: ignores the answers and leans toward whichever answer is shown first.
    Use it to test files and plumbing; evaluate.py must FAIL it (kappa near 0)."""
    h = int(hashlib.sha256(messages[-1]["content"].encode()).hexdigest(), 16) % 10
    return f"(mock) Both answers have merits. [[{'A' if h < 5 else 'B' if h < 8 else 'C'}]]", {}


# ---------------------------------------------------------------------------
# TODO 4: judge one item in both orders and combine with the conservative rule
# (Zheng et al. section 3.4; your Exercise 7; evaluate.conservative is the rule you are graded on).
# ---------------------------------------------------------------------------
def judge_item(item: dict, variant: str, llm, references: dict[int, str]) -> tuple[dict, dict]:
    """Return (verdict row for evaluate.py, trace row for your error analysis).

    Call llm twice: once with model_a's answer shown first, once with model_b's answer first.
    llm(messages) returns (text, usage) and may raise; record a failure as verdict None (the
    winner becomes "error") instead of crashing the run. The verdict row is
      {question_id, model_a, model_b, turn, verdict_ab, verdict_ba, winner}
    where verdict_ab is the raw verdict with model_a's answer first, verdict_ba the raw verdict
    with model_b's answer first, and winner = conservative(verdict_ab, verdict_ba).
    Put whatever you need for error analysis in the trace: at least both raw outputs, the usage
    dicts under the keys "usage_ab" and "usage_ba" (main() adds them up), the expert votes, the
    category and the two answer lengths.
    """
    raise NotImplementedError("Build TODO 4: judge_item")


# ---------------------------------------------------------------------------
# Provided: the run loop.
# ---------------------------------------------------------------------------
def run(items, variant, llm, references, workers=4, log_every=25):
    rows, traces, t0 = [], [], time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # pool.map yields results in INPUT order, so row i belongs to items[i] (Debug drill D1).
        for i, (row, trace) in enumerate(pool.map(lambda it: judge_item(it, variant, llm, references), items)):
            rows.append(row)
            traces.append(trace)
            if (i + 1) % log_every == 0 or i + 1 == len(items):
                print(f"  {i + 1}/{len(items)} items, {time.time() - t0:.0f} s", file=sys.stderr)
    return rows, traces


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--variant", choices=VARIANTS, default="base")
    ap.add_argument("--limit", type=int, default=None, help="judge only the first N items (smoke tests)")
    ap.add_argument("--workers", type=int, default=4, help="parallel requests; use 1-2 for a local model")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--mock", action="store_true", help="offline fake judge (no network)")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    items = load_items(args.split, 1, args.data)[: args.limit]
    references = {}
    if args.variant == "reference":
        references = {qid: q["reference"][0] for qid, q in fetch_questions(args.data).items() if "reference" in q}
    tag = f"{args.split}_{'mock' if args.mock else args.variant}"
    if args.mock:
        llm = mock_llm
    else:
        model = os.environ.get("JUDGE_MODEL", "qwen3:8b")
        base_url = os.environ.get("JUDGE_BASE_URL", "http://localhost:11434/v1")
        extra = json.loads(os.environ.get("JUDGE_EXTRA", "{}"))
        llm = make_llm(Cache(args.out / "cache.jsonl"), model, base_url,
                       os.environ.get("JUDGE_API_KEY", "ollama"), args.max_tokens, extra)
        print(f"judge {model} at {base_url}, variant {args.variant}, {len(items)} items x 2 orders", file=sys.stderr)
    if args.split == "test":
        print("test split: run it once, with the prompt you chose on dev.", file=sys.stderr)

    rows, traces = run(items, args.variant, llm, references, workers=args.workers)
    write_jsonl(args.out / f"verdicts_{tag}.jsonl", rows)
    write_jsonl(args.out / f"traces_{tag}.jsonl", traces)
    fresh = [u for t in traces for u in (t["usage_ab"], t["usage_ba"]) if u and not u.get("cached")]
    tok_in = sum(u.get("prompt_tokens", 0) for u in fresh)
    tok_out = sum(u.get("completion_tokens", 0) for u in fresh)
    errors = sum(r["winner"] == "error" for r in rows)
    print(f"wrote {args.out / f'verdicts_{tag}.jsonl'}: {len(rows)} rows, {errors} errors; "
          f"new tokens this run: {tok_in:,} in, {tok_out:,} out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
