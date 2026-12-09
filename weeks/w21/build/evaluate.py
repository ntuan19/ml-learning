"""Week 21 build: score a HotpotQA agent run, and check an MCP server for conformance.

    # the agent's answers and evidence (first 100 dev questions)
    python weeks/w21/build/evaluate.py --data ~/ml-data/w21 --pred ~/ml-data/w21/pred_llm.jsonl
    # the server, driven over stdio exactly as a client would
    python weeks/w21/build/evaluate.py --server "python weeks/w21/build/starter.py serve --data ~/ml-data/w21"

Give both flags to check the whole build target at once. The script prints
each metric, PASS or FAIL against its target, and a final "build target: PASS"
only when everything it was asked to check passes (--pred and --server are
both required for the full target).

Targets (see BUILD.md, "How the targets were set"):
    MCP conformance       every check below passes
    support recall@8      >= SUPPORT_TARGET (mean share of the gold supporting pages among
                          the first 8 pages the agent opened)
    exact match           >= EM_TARGET (HotpotQA answer normalization)
"""
import argparse
import json
import queue
import re
import shlex
import string
import subprocess
import sys
import threading
from collections import Counter
from pathlib import Path

N_QUESTIONS = 100
OPEN_BUDGET = 8
SUPPORT_TARGET = 0.80
EM_TARGET = 0.30
VERSION = "2026-07-28"
META = {"io.modelcontextprotocol/protocolVersion": VERSION, "io.modelcontextprotocol/clientCapabilities": {}}


# ---------------------------------------------------------------------------
# Answers: the official HotpotQA normalization, EM and F1
# ---------------------------------------------------------------------------
def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred), normalize_answer(gold)
    if (p in ("yes", "no", "noanswer") or g in ("yes", "no", "noanswer")) and p != g:
        return 0.0
    common = Counter(p.split()) & Counter(g.split())
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p.split()), same / len(g.split())
    return 2 * precision * recall / (precision + recall)


def score_predictions(data: Path, pred_path: Path) -> list[tuple[str, float, float, bool]]:
    with (data / "hotpot_dev.jsonl").open() as f:
        gold = [json.loads(line) for _, line in zip(range(N_QUESTIONS), f)]
    preds = {}
    with pred_path.open() as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                preds[rec["id"]] = rec
    missing = [g["id"] for g in gold if g["id"] not in preds]
    if missing:
        print(f"WARNING: {len(missing)} of the first {N_QUESTIONS} questions have no prediction; they score 0")
    em = f1 = sup = both = 0.0
    steps, calls, errors, stops = [], [], [], Counter()
    for g in gold:
        p = preds.get(g["id"], {})
        answer = str(p.get("answer") or "")
        em += float(normalize_answer(answer) == normalize_answer(g["answer"]))
        f1 += f1_score(answer, g["answer"])
        opened = list(dict.fromkeys(p.get("opened") or []))[:OPEN_BUDGET]  # only the first 8 distinct pages count
        found = len(set(opened) & set(g["supporting_titles"]))
        sup += found / len(g["supporting_titles"])
        both += float(found == len(g["supporting_titles"]))
        if p:
            steps.append(p.get("steps", 0))
            calls.append(p.get("tool_calls", 0))
            errors.append(p.get("tool_errors", 0))
            stops[p.get("stop_reason", "?")] += 1
    n = len(gold)
    print(f"questions scored        {n} (first {N_QUESTIONS} dev questions)")
    print(f"exact match             {em / n:.3f}")
    print(f"F1                      {f1 / n:.3f}")
    print(f"support recall@{OPEN_BUDGET}       {sup / n:.3f}")
    print(f"both pages opened       {both / n:.3f}")
    if steps:
        print(f"mean steps / tool calls {sum(steps) / len(steps):.2f} / {sum(calls) / len(calls):.2f}"
              f"  (tool errors {sum(errors)}, stop reasons {dict(stops)})")
    return [(f"support recall@{OPEN_BUDGET} >= {SUPPORT_TARGET:.2f}", sup / n, SUPPORT_TARGET, sup / n >= SUPPORT_TARGET),
            (f"exact match >= {EM_TARGET:.2f}", em / n, EM_TARGET, em / n >= EM_TARGET)]


# ---------------------------------------------------------------------------
# The server: an MCP 2026-07-28 conformance mini-suite over stdio
# ---------------------------------------------------------------------------
class Server:
    def __init__(self, cmd: str):
        self.proc = subprocess.Popen(shlex.split(cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1)
        self.lines: queue.Queue = queue.Queue()
        self.bad_lines: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            try:
                msg = json.loads(line)
                if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
                    raise ValueError
                self.lines.put(msg)
            except ValueError:
                self.bad_lines.append(line.rstrip("\n")[:120])
        self.lines.put(None)

    def send(self, obj) -> None:
        try:
            self.proc.stdin.write((obj if isinstance(obj, str) else json.dumps(obj)) + "\n")
            self.proc.stdin.flush()
        except OSError:  # the server died (BrokenPipeError): the checks that follow will fail
            pass

    def recv(self, timeout: float = 10.0):
        try:
            return self.lines.get(timeout=timeout)
        except queue.Empty:
            return None

    def rpc(self, id_, method: str, params: dict | None = None, meta=True, timeout: float = 10.0):
        p = dict(params or {})
        if meta:
            p["_meta"] = META
        self.send({"jsonrpc": "2.0", "id": id_, "method": method, "params": p})
        return self.recv(timeout)

    def close(self) -> bool:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)
            return True
        except subprocess.TimeoutExpired:
            self.proc.kill()
            return False


def conformance(cmd: str) -> list[tuple[str, bool]]:
    s = Server(cmd)
    results: list[tuple[str, bool]] = []

    def check(name: str, fn) -> None:
        try:
            ok = bool(fn())
        except Exception as e:  # a malformed response fails the check, it doesn't crash the suite
            print(f"    ({name}: {type(e).__name__}: {e})")
            ok = False
        results.append((name, ok))

    disc = s.rpc(1, "server/discover", timeout=180.0)  # the first request waits for the index to load
    if disc is None:
        print(f"    the server sent no response; exit code {s.proc.poll()} (run the command by hand to see its stderr)")
    res = (disc or {}).get("result", {})
    check("server/discover: supportedVersions, capabilities.tools, ttlMs, cacheScope, serverInfo",
          lambda: disc["id"] == 1 and VERSION in res["supportedVersions"] and "tools" in res["capabilities"]
          and isinstance(res["ttlMs"], int) and res["ttlMs"] >= 0 and res["cacheScope"] in ("public", "private")
          and res.get("resultType", "complete") == "complete" and "io.modelcontextprotocol/serverInfo" in res["_meta"])
    l1, l2 = s.rpc(2, "tools/list"), s.rpc(3, "tools/list")
    tools = {t["name"]: t for t in (l1 or {}).get("result", {}).get("tools", [])}
    check("tools/list: search and open_page with object inputSchemas, ttlMs and cacheScope",
          lambda: {"search", "open_page"} <= set(tools) and all(t["inputSchema"]["type"] == "object"
                                                               and t["description"] for t in tools.values())
          and isinstance(l1["result"]["ttlMs"], int) and l1["result"]["cacheScope"] in ("public", "private"))
    check("tools/list: identical on every call (deterministic order)",
          lambda: json.dumps(l1["result"]["tools"]) == json.dumps(l2["result"]["tools"]))
    r = s.rpc(4, "tools/call", {"name": "search", "arguments": {"query": "Scott Derrickson director", "k": 3}})
    check("tools/call search: a successful result with text content",
          lambda: r["result"]["isError"] is False and r["result"]["content"][0]["type"] == "text"
          and len(r["result"]["content"][0]["text"]) > 0)
    r = s.rpc(5, "tools/call", {"name": "open_page", "arguments": {"title": "No Such Page 1f3a9"}})
    check("tools/call open_page on a missing title: isError result, not a protocol error",
          lambda: "error" not in r and r["result"]["isError"] is True)
    r = s.rpc(6, "tools/call", {"name": "search", "arguments": {"query": "x", "k": "five"}})
    check("tools/call with a wrongly typed argument: isError result",
          lambda: "error" not in r and r["result"]["isError"] is True)
    r = s.rpc(7, "tools/call", {"name": "rm_rf", "arguments": {}})
    check("tools/call unknown tool: error -32602", lambda: r["id"] == 7 and r["error"]["code"] == -32602)
    r = s.rpc(8, "tools/list", meta=False)
    check("request without _meta: error -32602", lambda: r["error"]["code"] == -32602)
    s.send({"jsonrpc": "2.0", "id": 9, "method": "tools/list",
            "params": {"_meta": {**META, "io.modelcontextprotocol/protocolVersion": "2024-11-05"}}})
    r = s.recv()
    check("unsupported protocol version: error -32022 listing the supported versions",
          lambda: r["error"]["code"] == -32022 and VERSION in r["error"]["data"]["supported"])
    r = s.rpc(10, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}}, meta=False)
    check("legacy initialize: error -32022 (the spec leaves the code to the server; Exercise 9 fixes it)", lambda: r["id"] == 10 and r["error"]["code"] == -32022)
    s.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 3}})
    r = s.rpc(11, "server/discover")
    check("notification: no response (the next line answers the next request)", lambda: r["id"] == 11)
    s.send('{"jsonrpc": "2.0", "id": 12, "method": "tools/list"')
    r = s.recv()
    check("unparseable line: error -32700 with id null", lambda: r["error"]["code"] == -32700 and r["id"] is None)
    exited = s.close()
    check("stdout carries only JSON-RPC lines, and closing stdin stops the server",
          lambda: exited and not s.bad_lines and s.recv(timeout=1.0) is None)
    if s.bad_lines:
        print(f"    non-JSON-RPC output on stdout: {s.bad_lines[:3]}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="the folder `starter.py download` wrote (needed with --pred)")
    ap.add_argument("--pred", help="predictions .jsonl written by `starter.py run`")
    ap.add_argument("--server", help="command that starts your MCP server on stdio")
    args = ap.parse_args()
    if not (args.pred or args.server):
        ap.error("give --pred (with --data), --server, or both")
    verdicts = []
    if args.server:
        print("MCP conformance")
        checks = conformance(args.server)
        for name, ok in checks:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        passed = sum(ok for _, ok in checks)
        verdicts.append((f"MCP conformance {passed}/{len(checks)}", passed == len(checks)))
    if args.pred:
        if not args.data:
            ap.error("--pred needs --data")
        print("Agent run")
        for name, value, _, ok in score_predictions(Path(args.data).expanduser(), Path(args.pred).expanduser()):
            verdicts.append((f"{name} (got {value:.3f})", ok))
    print()
    for name, ok in verdicts:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    complete = bool(args.pred and args.server)
    ok = all(v for _, v in verdicts)
    print(f"build target: {'PASS' if ok and complete else 'FAIL'}"
          + ("" if complete else " (only part of the target was checked: give both --pred and --server)"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
