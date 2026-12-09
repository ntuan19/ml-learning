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
# in Appendix A; FastChat's "pair-v2"), then write at least two more variants for the
# experiment log. Every variant must end its answer with [[A]], [[B]] or [[C]] (tie).
# ---------------------------------------------------------------------------
BASE_SYSTEM = (
    "You are an impartial judge. Compare the answers that two AI assistants gave to the user "
    "question below and decide which one answers it better. Weigh helpfulness, relevance, accuracy, "
    "depth, creativity and level of detail. Begin with a short comparison of the two answers. Do not "
    "let the order in which the answers appear, their length or the assistants' names affect your "
    "decision. Be as objective as possible. After your explanation, give your final verdict in exactly "
    'this format: "[[A]]" if assistant A is better, "[[B]]" if assistant B is better, "[[C]]" for a tie.'
)
REFERENCE_NOTE = (
    " A reference answer is provided. First check each assistant's answer against the reference and "
    "point out any mistakes; an answer with a wrong final result cannot beat a correct one."
)
TERSE_SYSTEM = (
    "You are an impartial judge. Read the user question and the two assistants' answers. Reply with "
    'one token and nothing else: "[[A]]" if assistant A is better, "[[B]]" if assistant B is better, '
    '"[[C]]" for a tie.'
)
VARIANTS = ("base", "reference", "terse")


def build_prompt(question: str, answer_1: str, answer_2: str, variant: str = "base",
                 reference: str | None = None) -> list[dict]:
    """Chat messages that show answer_1 as "Assistant A" and answer_2 as "Assistant B".

    variant "base" is the paper's default prompt; "reference" adds the GPT-4 reference answer
    (the paper's reference-guided judge, section 3.4) when the question has one; "terse" asks for
    the verdict alone, with no explanation first.
    """
    system = {"base": BASE_SYSTEM, "reference": BASE_SYSTEM + (REFERENCE_NOTE if reference else ""),
              "terse": TERSE_SYSTEM}[variant]
    parts = [f"[User Question]\n{question}\n"]
    if variant == "reference" and reference:
        parts.append(f"[The Start of Reference Answer]\n{reference}\n[The End of Reference Answer]\n")
    parts.append(f"[The Start of Assistant A's Answer]\n{answer_1}\n[The End of Assistant A's Answer]\n")
    parts.append(f"[The Start of Assistant B's Answer]\n{answer_2}\n[The End of Assistant B's Answer]")
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(parts)}]


# ---------------------------------------------------------------------------
# TODO 2: parse the verdict.
# ---------------------------------------------------------------------------
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_VERDICT = re.compile(r"\[\[([ABC])\]\]")


def parse_verdict(text: str | None) -> str | None:
    """The LAST [[A]] / [[B]] / [[C]] in the reply, ignoring any <think>...</think> block; else None."""
    if not text:
        return None
    found = _VERDICT.findall(_THINK.sub("", text))   # the explanation may quote "[[A]]" before deciding
    return found[-1] if found else None


# ---------------------------------------------------------------------------
# TODO 3: the HTTP client. Temperature 0, retries with exponential backoff and jitter on
# 429 / 5xx / network errors (honor Retry-After), and no retry on other 4xx (a bad key or
# a bad model name will not fix itself).
# ---------------------------------------------------------------------------
RETRY_CODES = (408, 429, 500, 502, 503, 504)


def call_llm(messages: list[dict], *, model: str, base_url: str, api_key: str, max_tokens: int = 1024,
             extra: dict | None = None, timeout: float = 120.0, tries: int = 6) -> tuple[str, dict]:
    """POST {base_url}/chat/completions; return (reply text, usage dict)."""
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens, **(extra or {})}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    for attempt in range(tries):
        wait = min(2.0 ** attempt, 60.0) * (0.5 + random.random())   # jitter: workers don't retry in lockstep
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.load(r)
            msg = data["choices"][0]["message"]
            return msg.get("content") or "", data.get("usage") or {}
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_CODES or attempt == tries - 1:
                raise RuntimeError(f"HTTP {e.code} from {base_url}: {e.read()[:300]!r}") from e
            retry_after = e.headers.get("Retry-After") if e.headers else None
            if retry_after and retry_after.isdigit():
                wait = max(wait, float(retry_after))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == tries - 1:
                raise
        time.sleep(wait)
    raise RuntimeError("unreachable")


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
    """Return (verdict row for evaluate.py, trace row for your error analysis)."""
    ref = references.get(item["question_id"]) if variant == "reference" else None
    q, a, b = item["question"], item["answer_a"], item["answer_b"]
    msgs_ab = build_prompt(q, a, b, variant, ref)        # model_a's answer shown first
    msgs_ba = build_prompt(q, b, a, variant, ref)        # model_b's answer shown first
    outs, err = [], None
    for msgs in (msgs_ab, msgs_ba):
        try:
            outs.append(llm(msgs))
        except Exception as e:                           # one bad item must not kill a 400-item run
            outs.append((None, {}))
            err = f"{type(e).__name__}: {e}"
    v_ab, v_ba = parse_verdict(outs[0][0]), parse_verdict(outs[1][0])
    key = dict(zip(("question_id", "model_a", "model_b", "turn"), item_key(item)))
    row = {**key, "verdict_ab": v_ab, "verdict_ba": v_ba, "winner": conservative(v_ab, v_ba)}
    trace = {**key, "category": item["category"], "variant": variant, "expert_votes": item["expert_votes"],
             "len_a": len(a), "len_b": len(b), "output_ab": outs[0][0], "output_ba": outs[1][0],
             "usage_ab": outs[0][1], "usage_ba": outs[1][1], "error": err, "winner": row["winner"]}
    return row, trace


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
