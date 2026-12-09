"""Week 21 build: a HotpotQA research agent whose tools live in your own MCP server. (SOLUTION)

    python weeks/w21/build/starter.py download --data ~/ml-data/w21        # once: 7,405 dev questions, ~50 MB
    python weeks/w21/build/starter.py serve --data ~/ml-data/w21           # the MCP server on stdin/stdout
    python weeks/w21/build/starter.py run --data ~/ml-data/w21 --policy oneshot      # baselines, no LLM
    python weeks/w21/build/starter.py run --data ~/ml-data/w21 --policy scripted
    python weeks/w21/build/starter.py run --data ~/ml-data/w21 --policy llm \\
        --base-url http://localhost:11434/v1 --model qwen3:8b                         # your agent
    python weeks/w21/build/evaluate.py --data ~/ml-data/w21 --pred ~/ml-data/w21/pred_llm.jsonl

`run` starts `starter.py serve` as a subprocess and talks MCP to it over a
pipe (the stdio transport): no network port is opened. The server's tools are
built from YOUR weeks/w21/exercises.py (function_to_tool, MCPServer,
serve_stdio), and the agent uses your clear_tool_results.
"""
import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
VERSION = "2026-07-28"
META = {"io.modelcontextprotocol/protocolVersion": VERSION,
        "io.modelcontextprotocol/clientCapabilities": {},
        "io.modelcontextprotocol/clientInfo": {"name": "w21-agent", "version": "1.0.0"}}
ROWS_API = ("https://datasets-server.huggingface.co/rows?dataset=hotpotqa/hotpot_qa"
            "&config=distractor&split=validation&offset={offset}&length={length}")
DEV_ROWS = 7405


def log(*args) -> None:
    print(*args, file=sys.stderr, flush=True)  # never stdout: in `serve`, stdout belongs to MCP


def load_exercises():
    """Import ../exercises.py: yours in weeks/w21, the reference in solutions/weeks/w21."""
    spec = importlib.util.spec_from_file_location("w21_exercises", HERE.parent / "exercises.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["w21_exercises"] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Data (given): HotpotQA dev, distractor setting, through the HF datasets-server API
# ---------------------------------------------------------------------------
def download(data: Path, rows: int = DEV_ROWS) -> None:
    """Fetch the dev set 100 rows at a time (about 75 requests, 48 MB). Pages are cached in
    data/pages/, so if the API rate-limits you, just run the command again: it resumes."""
    pages = data / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    for offset in range(0, rows, 100):
        path = pages / f"{offset:05d}.json"
        if path.exists():
            continue
        url = ROWS_API.format(offset=offset, length=min(100, rows - offset))
        for attempt in range(8):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    page = json.load(r)
                break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                wait = min(60, 2 ** attempt)
                log(f"offset {offset}: {e}; retrying in {wait}s")
                time.sleep(wait)
        else:
            raise SystemExit(f"download stopped at offset {offset}: run the same command again to resume")
        path.write_text(json.dumps(page["rows"]))
        log(f"downloaded {min(offset + 100, rows)}/{rows}")
    corpus: dict[str, str] = {}
    with (data / "hotpot_dev.jsonl").open("w") as f:
        for offset in range(0, rows, 100):
            for item in json.loads((pages / f"{offset:05d}.json").read_text()):
                r = item["row"]
                ctx = list(zip(r["context"]["title"], r["context"]["sentences"]))
                f.write(json.dumps({"id": r["id"], "question": r["question"], "answer": r["answer"],
                                    "type": r["type"], "level": r["level"],
                                    "supporting_titles": sorted(set(r["supporting_facts"]["title"])),
                                    "context_titles": [t for t, _ in ctx]}) + "\n")
                for title, sents in ctx:
                    corpus.setdefault(title, "".join(sents).strip())
    with (data / "corpus.jsonl").open("w") as f:
        for title, text in corpus.items():
            f.write(json.dumps({"title": title, "text": text}) + "\n")
    log(f"{rows} questions, {len(corpus)} unique paragraphs -> {data}")


def load_questions(data: Path, n: int) -> list[dict]:
    with (data / "hotpot_dev.jsonl").open() as f:
        return [json.loads(line) for _, line in zip(range(n), f)]


# ---------------------------------------------------------------------------
# Retrieval (given): BM25 over every paragraph of the dev set (~66k pages)
# ---------------------------------------------------------------------------
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an and are as at be by did do does for from had has have he her his how in is it its of on "
                  "or she that the their this to was were what when where which who whom whose why with".split())


def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 0.9, b: float = 0.4):
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        lengths = np.zeros(len(docs))
        for i, doc in enumerate(docs):
            counts = Counter(tokens(doc))
            lengths[i] = sum(counts.values())
            for w, c in counts.items():
                rows.append(i)
                cols.append(vocab.setdefault(w, len(vocab)))
                vals.append(c)
        rows, cols, tf = np.array(rows), np.array(cols), np.array(vals, dtype=np.float64)
        df = np.bincount(cols, minlength=len(vocab))
        idf = np.log1p((len(docs) - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * lengths / max(lengths.mean(), 1.0))
        w = tf * (k1 + 1) / (tf + norm[rows]) * idf[cols]
        self.W = sp.csc_matrix((w, (rows, cols)), shape=(len(docs), len(vocab)))
        self.vocab = vocab

    def search(self, query: str, k: int) -> list[int]:
        ids = sorted({self.vocab[t] for t in tokens(query) if t in self.vocab})
        if not ids:
            return []
        scores = np.asarray(self.W[:, ids].sum(axis=1)).ravel()
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.lexsort((top, -scores[top]))]  # by score, ties by index: deterministic
        return [int(i) for i in top if scores[i] > 0]


class Wiki:
    def __init__(self, data: Path):
        self.titles, self.texts = [], []
        with (data / "corpus.jsonl").open() as f:
            for line in f:
                d = json.loads(line)
                self.titles.append(d["title"])
                self.texts.append(d["text"])
        self.exact = {t: i for i, t in enumerate(self.titles)}
        self.folded = {}
        for i, t in enumerate(self.titles):
            self.folded.setdefault(t.casefold(), i)
        t0 = time.time()
        self.bm25 = BM25([f"{t} {x}" for t, x in zip(self.titles, self.texts)])
        log(f"indexed {len(self.titles)} pages in {time.time() - t0:.1f}s")

    def find(self, title: str) -> int | None:
        i = self.exact.get(title)
        return self.folded.get(title.strip().casefold()) if i is None else i


def first_sentence(text: str, limit: int = 200) -> str:
    s = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    return s if len(s) <= limit else s[:limit] + "..."


# ---------------------------------------------------------------------------
# Part 1: the MCP server (your function_to_tool + MCPServer + serve_stdio)
# ---------------------------------------------------------------------------
def make_server(wiki: Wiki, ex):
    def search(query: str, k: int = 5) -> dict:
        """Find Wikipedia pages by keyword (BM25). Returns up to k hits, each a title and its first sentence.

        Search for one entity at a time with its exact name; then open the pages you need. If the
        answer depends on something a page mentions, search for that next.

        Args:
            query: keywords, for example a person's full name or a film title; not a whole question.
            k: number of hits to return, from 1 to 10.
        """
        if not 1 <= k <= 10:
            raise ValueError("k must be between 1 and 10")
        return {"hits": [{"title": wiki.titles[i], "snippet": first_sentence(wiki.texts[i])}
                         for i in wiki.bm25.search(query, k)]}

    def open_page(title: str) -> dict:
        """Open one Wikipedia page (its introduction) by title, exactly as search returned it.

        Args:
            title: the page title, for example "Scott Derrickson".
        """
        i = wiki.find(title)
        if i is None:  # an error the model can act on: say what to try instead
            near = [wiki.titles[j] for j in wiki.bm25.search(title, 3)]
            raise LookupError(f"no page titled {title!r}; closest titles: {near}")
        return {"title": wiki.titles[i], "text": wiki.texts[i]}

    tools = [ex.function_to_tool(search), ex.function_to_tool(open_page)]
    return ex.MCPServer("w21-wiki", "1.0.0", tools,
                        instructions="Every answer is in these pages: search for each entity, open the pages, cite them.")


def serve(data: Path) -> None:
    ex = load_exercises()
    server = make_server(Wiki(data), ex)
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    log("w21-wiki MCP server ready on stdio")
    ex.serve_stdio(server, sys.stdin, sys.stdout)


# ---------------------------------------------------------------------------
# Part 2: the MCP client
# ---------------------------------------------------------------------------
class McpError(Exception):
    def __init__(self, error: dict):
        super().__init__(f"MCP error {error.get('code')}: {error.get('message')}")
        self.error = error


class McpClient:
    """Talks MCP 2026-07-28 to a server subprocess over its stdin/stdout."""

    def __init__(self, cmd: list[str]):
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                     encoding="utf-8", bufsize=1)
        self.next_id = 0

    def request(self, method: str, params: dict | None = None) -> dict:
        """Send one request (with the required _meta), read one response line, return its result."""
        self.next_id += 1
        msg = {"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": {**(params or {}), "_meta": META}}
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"server exited (code {self.proc.poll()}); see its stderr above")
        resp = json.loads(line)
        if resp.get("id") != self.next_id:
            raise RuntimeError(f"response id {resp.get('id')!r} != request id {self.next_id}")
        if "error" in resp:
            raise McpError(resp["error"])
        return resp["result"]

    def discover(self) -> dict:
        info = self.request("server/discover")
        if VERSION not in info.get("supportedVersions", []):
            raise RuntimeError(f"server does not speak {VERSION}: {info.get('supportedVersions')}")
        return info

    def list_tools(self) -> list[dict]:
        tools, cursor = [], None
        while True:
            res = self.request("tools/list", {} if cursor is None else {"cursor": cursor})
            tools += res["tools"]
            cursor = res.get("nextCursor")
            if cursor is None:
                return tools

    def call_tool(self, name: str, arguments: dict) -> tuple[str, bool, object]:
        """Returns (text for the model, is_error, structuredContent or None)."""
        res = self.request("tools/call", {"name": name, "arguments": arguments})
        text = "\n".join(c["text"] for c in res.get("content", []) if c.get("type") == "text")
        return text, bool(res.get("isError")), res.get("structuredContent")

    def close(self) -> None:
        self.proc.stdin.close()  # stdio shutdown: close the server's stdin, then wait
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def openai_tools(mcp_tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["inputSchema"]}} for t in mcp_tools]


# ---------------------------------------------------------------------------
# The LLM (given): any OpenAI-compatible chat endpoint (Ollama, vLLM, a provider)
# ---------------------------------------------------------------------------
def make_chat(base_url: str, model: str, temperature: float = 0.0, timeout: float = 600.0):
    key = os.environ.get("OPENAI_API_KEY")  # only needed for hosted endpoints

    def chat(messages: list[dict], tools: list[dict]) -> tuple[dict, dict]:
        body = {"model": model, "messages": messages, "tools": tools, "temperature": temperature}
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.load(r)
        msg = data["choices"][0]["message"]
        reply = {"role": "assistant", "content": msg.get("content") or ""}
        calls = []
        for k, c in enumerate(msg.get("tool_calls") or []):
            args = c["function"].get("arguments")
            calls.append({"id": c.get("id") or f"call_{k}", "type": "function",
                          "function": {"name": c["function"]["name"],
                                       "arguments": args if isinstance(args, str) else json.dumps(args or {})}})
        if calls:
            reply["tool_calls"] = calls
        u = data.get("usage") or {}
        return reply, {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}
    return chat


def final_answer(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if "answer:" in text.lower():
        text = text[text.lower().rindex("answer:") + len("answer:"):]
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[0].strip(" .*\"'") if lines else ""


def approx_tokens(m: dict) -> int:
    return len(json.dumps(m)) // 4 + 4


# ---------------------------------------------------------------------------
# Part 3: policies. Baselines (given) and your agent loop
# ---------------------------------------------------------------------------
def _open(client: McpClient, title: str, opened: list[str]) -> str:
    text, is_error, st = client.call_tool("open_page", {"title": title})
    if not is_error and st and st["title"] not in opened:
        opened.append(st["title"])
        return st["text"]
    return ""


def run_oneshot(q: dict, client: McpClient, budget: int = 8) -> dict:
    """Baseline: one BM25 search with the question, open the top `budget` pages."""
    opened: list[str] = []
    _, _, st = client.call_tool("search", {"query": q["question"], "k": budget})
    for hit in st["hits"]:
        _open(client, hit["title"], opened)
    return {"answer": "", "opened": opened, "steps": 1, "stop_reason": "scripted", "tool_calls": 1 + len(opened)}


def run_scripted(q: dict, client: McpClient, budget: int = 8) -> dict:
    """Baseline: a fixed two-hop recipe. Open the top half of the budget, then search
    again with the question plus the best page's text (the bridge entity is often
    named there) and open the best new pages."""
    opened: list[str] = []
    half = budget // 2
    _, _, st = client.call_tool("search", {"query": q["question"], "k": half})
    texts = [_open(client, h["title"], opened) for h in st["hits"]]
    query2 = q["question"] + " " + (texts[0] if texts else "")
    _, _, st2 = client.call_tool("search", {"query": query2[:2000], "k": 10})
    for h in st2["hits"]:
        if len(opened) >= budget:
            break
        if h["title"] not in opened:
            _open(client, h["title"], opened)
    return {"answer": "", "opened": opened, "steps": 2, "stop_reason": "scripted", "tool_calls": 2 + len(opened)}


SYSTEM = """You answer multi-hop questions about Wikipedia with two tools: search and open_page.
- Each question needs facts from two pages. Find the first entity, open its page, and if the answer
  depends on something that page mentions (a person, a film, a place), search for it and open that page too.
- Do not answer from memory. Answer only from pages you opened.
- You may open at most 8 pages.
- When you know the answer, reply with only "Answer: <short answer>": a name, a date, a number, or yes/no."""


def run_llm_agent(q: dict, client: McpClient, tools: list[dict], chat, ex, max_steps: int = 12,
                  max_obs_chars: int = 3000) -> dict:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q["question"]}]
    opened: list[str] = []
    n_calls = n_errors = 0
    usage = Counter()
    cleared = 0
    for step in range(1, max_steps + 1):
        # context editing: drop old tool results once the transcript is long (your Exercise 8)
        messages, info = ex.clear_tool_results(messages, approx_tokens, trigger=6000, keep=4, clear_at_least=1000)
        cleared += info["cleared_tool_uses"]
        reply, u = chat(messages, tools)
        usage.update(u)
        messages.append(reply)
        calls = reply.get("tool_calls") or []
        if not calls:
            return {"answer": final_answer(reply["content"]), "opened": opened, "steps": step, "stop_reason": "final",
                    "tool_calls": n_calls, "tool_errors": n_errors, "cleared": cleared, **usage}
        for call in calls:  # one stdio connection serves one request at a time: run them in order
            n_calls += 1
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be a JSON object")
                text, is_error, st = client.call_tool(name, args)
            except (ValueError, McpError) as e:  # bad JSON, unknown tool...: tell the model, don't crash
                text, is_error, st = f"Error: {e}", True, None
            if is_error:
                n_errors += 1
            elif name == "open_page" and st and st["title"] not in opened:
                opened.append(st["title"])
            if len(text) > max_obs_chars:
                text = text[:max_obs_chars] + f"\n[truncated {len(text) - max_obs_chars} chars]"
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": text})
    return {"answer": "", "opened": opened, "steps": max_steps, "stop_reason": "max_steps",
            "tool_calls": n_calls, "tool_errors": n_errors, "cleared": cleared, **usage}


def run(args) -> None:
    data = Path(args.data).expanduser()
    questions = load_questions(data, args.n)
    out = Path(args.out).expanduser() if args.out else data / f"pred_{args.policy}.jsonl"
    client = McpClient([sys.executable, str(Path(__file__).resolve()), "serve", "--data", str(data)])
    try:
        info = client.discover()
        mcp_tools = client.list_tools()
        log(f"server {info['_meta']['io.modelcontextprotocol/serverInfo']}, tools {[t['name'] for t in mcp_tools]}")
        if args.policy == "llm":
            ex, chat, tools = load_exercises(), make_chat(args.base_url, args.model), openai_tools(mcp_tools)
        t0 = time.time()
        with out.open("w") as f:
            for k, q in enumerate(questions, 1):
                if args.policy == "oneshot":
                    rec = run_oneshot(q, client)
                elif args.policy == "scripted":
                    rec = run_scripted(q, client)
                else:
                    rec = run_llm_agent(q, client, tools, chat, ex, max_steps=args.max_steps)
                f.write(json.dumps({"id": q["id"], **rec}) + "\n")
                f.flush()
                if k % 10 == 0:
                    log(f"{k}/{len(questions)} questions, {time.time() - t0:.0f}s")
    finally:
        client.close()
    log(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "serve", "run"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="~/ml-data/w21", help="folder for the questions, corpus and predictions")
        if name == "download":
            p.add_argument("--rows", type=int, default=DEV_ROWS)
        if name == "run":
            p.add_argument("--policy", choices=["oneshot", "scripted", "llm"], default="llm")
            p.add_argument("--n", type=int, default=100, help="first n dev questions (the target uses 100)")
            p.add_argument("--out", default=None)
            p.add_argument("--base-url", default="http://localhost:11434/v1")
            p.add_argument("--model", default="qwen3:8b")
            p.add_argument("--max-steps", type=int, default=12)
    args = ap.parse_args()
    if args.cmd == "download":
        download(Path(args.data).expanduser(), args.rows)
    elif args.cmd == "serve":
        serve(Path(args.data).expanduser())
    else:
        run(args)


if __name__ == "__main__":
    main()
