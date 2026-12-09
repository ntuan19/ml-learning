"""Grade the Week 22 build: a pairwise LLM judge checked against MT-Bench expert votes.

    python weeks/w22/build/evaluate.py --verdicts weeks/w22/build/out/verdicts_test_<variant>.jsonl   # the graded run
    python weeks/w22/build/evaluate.py --split dev --verdicts FILE   # score a dev-split run while you iterate
    python weeks/w22/build/evaluate.py --compare A.jsonl B.jsonl --split dev   # is prompt B better than A?
    python weeks/w22/build/evaluate.py --reference             # the calibration numbers (GPT-4 2023, experts, length)

Data: the MT-Bench human judgments released with Zheng et al. (2023), CC-BY-4.0:
3,355 votes (2,668 by 58 expert labelers, the rest by the authors) on answers from
6 models to the 80 MT-Bench questions, plus 2,400 GPT-4 pairwise verdicts. The first
run downloads both splits through the Hugging Face datasets-server JSON API (about
27 MB, standard library only) into out/data/, which git ignores.

Protocol (BUILD.md):
  * items are (question_id, model_a, model_b, turn) with model_a < model_b alphabetically
    and at least one EXPERT vote (author votes are excluded, as in the paper's Table 5);
  * dev = odd question ids, test = even question ids (5 questions per category each);
  * the graded run is turn 1 of the test split: 408 items, 673 expert votes.

Verdict file (JSONL, one row per item, as starter.py writes it):
  {"question_id": 82, "model_a": "alpaca-13b", "model_b": "claude-v1", "turn": 1,
   "verdict_ab": "B", "verdict_ba": "A", "winner": "model_b"}
  verdict_ab is the judge's raw verdict when model_a's answer is shown FIRST (as
  "Assistant A"); verdict_ba is the verdict when model_b's answer is shown first.
  Each is "A", "B" or "C" (tie); anything else is a parse error. winner must follow
  the paper's conservative rule (section 3.4; Exercise 7): a model wins only if it is
  preferred in both orders, any other valid pair is a tie, an invalid verdict is "error".

Target (all must hold):
  1. coverage: verdicts for >= 98% of the split's items
  2. parse errors: <= 2% of the rows
  3. every winner follows the conservative rule
  4. Cohen's kappa (judge winner vs each expert vote, 3 classes) >= 0.40
  5. the judge beats the "longer answer wins" heuristic: the 95% bootstrap interval of
     kappa(judge) - kappa(length), resampling questions, lies above 0
Exit code 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "out" / "data"
ROWS_API = "https://datasets-server.huggingface.co/rows"
DATASET = "lmsys/mt_bench_human_judgments"   # revision f7d2896 (2023-07-20), checked 2026-12-08
QUESTIONS_URL = ("https://raw.githubusercontent.com/lm-sys/FastChat/"
                 "587d5cfa1609a43d192cedb8441cac3c17db105d/fastchat/llm_judge/data/mt_bench/question.jsonl")
LABELS = ("model_a", "model_b", "tie")
ALL_LABELS = LABELS + ("error",)
KAPPA_TARGET = 0.40
COVERAGE_TARGET = 0.98
ERROR_MAX = 0.02
LENGTH_TIE = 0.10          # the baseline calls a tie when the two answers' lengths differ by <= 10%
N_BOOT = 2000
CATEGORIES = ("writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities")


# ---------------------------------------------------------------------------
# Data: download once, cache as JSONL
# ---------------------------------------------------------------------------
def _get_json(url: str, tries: int = 8) -> dict:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ml-learning-w22-evaluate"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:          # the API rate-limits bursts with 429
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
        except urllib.error.URLError:
            if attempt == tries - 1:
                raise
        time.sleep(min(2 ** attempt, 60))
    raise RuntimeError(f"could not fetch {url}")


def fetch_split(split: str, data_dir: Path = DATA) -> Path:
    """Download one split ("human" or "gpt4_pair") to data_dir/<split>.jsonl, once."""
    path = Path(data_dir) / f"{split}.jsonl"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, offset, total = [], 0, None
    print(f"downloading {DATASET} [{split}] ...", file=sys.stderr)
    while total is None or offset < total:
        q = urllib.parse.urlencode(dict(dataset=DATASET, config="default", split=split, offset=offset, length=100))
        page = _get_json(f"{ROWS_API}?{q}")
        total = page["num_rows_total"]
        rows += [r["row"] for r in page["rows"]]
        offset += 100
        time.sleep(0.5)
    tmp = path.with_suffix(".part")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.rename(path)                                  # never leave a half-written cache behind
    return path


def fetch_questions(data_dir: Path = DATA) -> dict[int, dict]:
    """MT-Bench questions; 39 of the 80 carry a GPT-4 reference answer (all of math and reasoning)."""
    path = Path(data_dir) / "question.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(QUESTIONS_URL, headers={"User-Agent": "ml-learning-w22-evaluate"})
        with urllib.request.urlopen(req, timeout=60) as r:
            path.write_bytes(r.read())
    return {q["question_id"]: q for q in map(json.loads, path.read_text().splitlines())}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def category(qid: int) -> str:
    return CATEGORIES[(qid - 81) // 10]


def in_split(qid: int, split: str) -> bool:
    return split == "all" or (split == "test") == (qid % 2 == 0)


def _canon(row: dict):
    """Key with model_a < model_b; the winner and conversations re-ordered to match."""
    a, b, w = row["model_a"], row["model_b"], row["winner"]
    if a < b:
        return (row["question_id"], a, b, row["turn"]), w, row["conversation_a"], row["conversation_b"]
    w = {"model_a": "model_b", "model_b": "model_a"}.get(w, w)
    return (row["question_id"], b, a, row["turn"]), w, row["conversation_b"], row["conversation_a"]


def _tie(w: str) -> str:
    return "tie" if "tie" in w else w              # GPT-4's "tie (inconsistent)" is a tie (setup S1)


def load_items(split: str = "test", turn: int | None = 1, data_dir: Path = DATA) -> list[dict]:
    """One dict per judged item, sorted by key. Conversations are in canonical order."""
    items: dict[tuple, dict] = {}
    for row in _read_jsonl(fetch_split("human", data_dir)):
        key, w, conv_a, conv_b = _canon(row)
        qid, a, b, t = key
        if not in_split(qid, split) or (turn is not None and t != turn):
            continue
        it = items.setdefault(key, dict(question_id=qid, model_a=a, model_b=b, turn=t, category=category(qid),
                                        conversation_a=conv_a, conversation_b=conv_b, expert_votes=[], author_votes=[]))
        (it["expert_votes"] if row["judge"].startswith("expert") else it["author_votes"]).append(_tie(w))
    for row in _read_jsonl(fetch_split("gpt4_pair", data_dir)):
        key, w, _, _ = _canon(row)
        if key in items:
            items[key]["gpt4"] = _tie(w)
    out = [it for _, it in sorted(items.items()) if it["expert_votes"]]
    for it in out:                                   # convenience fields for a turn-t judge
        t = it["turn"]
        it["question"] = it["conversation_a"][2 * t - 2]["content"]
        it["answer_a"] = it["conversation_a"][2 * t - 1]["content"]
        it["answer_b"] = it["conversation_b"][2 * t - 1]["content"]
    return out


def item_key(it: dict) -> tuple:
    return (int(it["question_id"]), it["model_a"], it["model_b"], int(it["turn"]))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def conservative(v_ab: str, v_ba: str) -> str:
    """Zheng et al. section 3.4: win only if preferred in both orders (Exercise 7)."""
    if v_ab not in ("A", "B", "C") or v_ba not in ("A", "B", "C"):
        return "error"
    if (v_ab, v_ba) == ("A", "B"):
        return "model_a"
    if (v_ab, v_ba) == ("B", "A"):
        return "model_b"
    return "tie"


def _confusions(winners: dict[tuple, str], items: list[dict]) -> tuple[np.ndarray, list[int]]:
    """Per-question 4x4 confusion counts: rows = judge label, cols = expert vote."""
    qids = sorted({it["question_id"] for it in items})
    pos = {q: i for i, q in enumerate(qids)}
    idx = {lab: i for i, lab in enumerate(ALL_LABELS)}
    C = np.zeros((len(qids), len(ALL_LABELS), len(ALL_LABELS)))
    for it in items:
        k = item_key(it)
        if k not in winners:
            continue
        j = idx.get(winners[k], idx["error"])
        for v in it["expert_votes"]:
            C[pos[it["question_id"]], j, idx[v]] += 1
    return C, qids


def kappa_from_confusion(O: np.ndarray) -> float:
    """Cohen's kappa from a confusion matrix (works on a batch: (..., K, K))."""
    n = O.sum(axis=(-2, -1))
    p_o = np.trace(O, axis1=-2, axis2=-1) / n
    p_e = np.sum(O.sum(-1) * O.sum(-2), axis=-1) / n**2
    return (p_o - p_e) / (1 - p_e)


def _boot_weights(n_q: int, n_boot: int, seed: int = 0) -> np.ndarray:
    """(n_boot, n_q) multinomial counts: how often each question is drawn (cluster bootstrap)."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_q, size=(n_boot, n_q))
    return np.stack([np.bincount(d, minlength=n_q) for d in draws]).astype(float)


def kappa_with_ci(winners, items, n_boot=N_BOOT, weights=None):
    C, qids = _confusions(winners, items)
    W = _boot_weights(len(qids), n_boot) if weights is None else weights
    point = float(kappa_from_confusion(C.sum(0)))
    boot = kappa_from_confusion(np.einsum("bq,qij->bij", W, C))
    return point, boot


def length_winners(items: list[dict], tie: float = LENGTH_TIE) -> dict[tuple, str]:
    out = {}
    for it in items:
        la, lb = len(it["answer_a"]), len(it["answer_b"])
        out[item_key(it)] = "tie" if abs(la - lb) <= tie * max(la, lb) else ("model_a" if la > lb else "model_b")
    return out


def expert_pair_kappa(items: list[dict]) -> float:
    """Kappa between two different experts on the same item (all ordered pairs)."""
    idx = {lab: i for i, lab in enumerate(ALL_LABELS)}
    O = np.zeros((4, 4))
    for it in items:
        v = it["expert_votes"]
        for i in range(len(v)):
            for j in range(len(v)):
                if i != j:
                    O[idx[v[i]], idx[v[j]]] += 1
    return float(kappa_from_confusion(O))


def agreement(winners, items) -> tuple[float, float, int]:
    """The paper's setups: S1 counts ties (and errors, as ties); S2 keeps only non-tie pairs."""
    s1, s2, n1, n2 = 0, 0, 0, 0
    for it in items:
        k = item_key(it)
        if k not in winners:
            continue
        j = winners[k] if winners[k] in LABELS else "tie"
        for v in it["expert_votes"]:
            n1 += 1
            s1 += j == v
            if j != "tie" and v != "tie":
                n2 += 1
                s2 += j == v
    return s1 / max(n1, 1), s2 / max(n2, 1), n2


def position_stats(rows: list[dict]) -> dict[str, float]:
    """Table 2 of the paper: consistency, biased toward first / second, error."""
    cnt = Counter()
    for r in rows:
        a, b = r.get("verdict_ab"), r.get("verdict_ba")
        if a not in ("A", "B", "C") or b not in ("A", "B", "C"):
            cnt["error"] += 1
        elif (a, b) in (("A", "B"), ("B", "A"), ("C", "C")):
            cnt["consistency"] += 1
        else:
            lean = (a == "A") + (b == "A") - (a == "B") - (b == "B")   # first-position picks minus second
            cnt["biased_first" if lean > 0 else "biased_second"] += 1
    n = max(len(rows), 1)
    return {k: cnt[k] / n for k in ("consistency", "biased_first", "biased_second", "error")}


def read_verdicts(path: Path) -> tuple[dict[tuple, dict], list[str]]:
    rows, problems = {}, []
    for i, r in enumerate(_read_jsonl(path)):
        try:
            k = item_key(r)
        except (KeyError, ValueError, TypeError):
            problems.append(f"line {i + 1}: missing question_id/model_a/model_b/turn")
            continue
        if k[1] > k[2]:
            problems.append(f"line {i + 1}: model_a must sort before model_b (canonical order)")
        if k in rows:
            problems.append(f"line {i + 1}: duplicate item {k}")
        rows[k] = r
    return rows, problems


# ---------------------------------------------------------------------------
# Grading
# ---------------------------------------------------------------------------
def grade(path: Path, split: str, turn: int, data_dir: Path, n_boot: int = N_BOOT) -> bool:
    items = load_items(split, turn, data_dir)
    keys = {item_key(it) for it in items}
    rows, problems = read_verdicts(path)
    for p in problems[:5]:
        print("problem:", p)
    present = [rows[k] for k in sorted(keys) if k in rows]
    extra = len(set(rows) - keys)
    winners = {item_key(r): (r.get("winner") if r.get("winner") in ALL_LABELS else "error") for r in present}

    checks, ok = [], True

    def check(name, value, passed, note=""):
        nonlocal ok
        ok &= bool(passed)
        checks.append(("PASS" if passed else "FAIL", name, value, note))

    coverage = len(present) / len(items)
    check("coverage", coverage, coverage >= COVERAGE_TARGET and not problems,
          f"{len(present)}/{len(items)} items{f', {extra} rows outside the split ignored' if extra else ''}")
    err = sum(w == "error" for w in winners.values()) / max(len(present), 1)
    check("parse errors", err, err <= ERROR_MAX, "rows whose winner is 'error'")
    bad_rule = sum(r.get("winner") != conservative(r.get("verdict_ab"), r.get("verdict_ba")) for r in present)
    check("conservative swap rule", float(bad_rule), bad_rule == 0, "rows whose winner contradicts (verdict_ab, verdict_ba)")

    C, qids = _confusions(winners, items)
    W = _boot_weights(len(qids), n_boot)
    kappa, boot = kappa_with_ci(winners, items, weights=W)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    check("kappa vs expert votes", kappa, kappa >= KAPPA_TARGET, f"95% CI [{lo:.3f}, {hi:.3f}] over {len(qids)} questions")
    k_len, boot_len = kappa_with_ci(length_winners(items), items, weights=W)
    d_lo, d_hi = np.quantile(boot - boot_len, [0.025, 0.975])
    check("beats 'longer answer wins'", kappa - k_len, d_lo > 0,
          f"length kappa {k_len:.3f}; paired 95% CI of the gap [{d_lo:+.3f}, {d_hi:+.3f}]")

    width = max(len(c[1]) for c in checks)
    print(f"\nW22 build: {path} ({split} split, turn {turn})\n")
    for status, name, value, note in checks:
        print(f"{status}  {name:<{width}}  {value:>8.3f}  {note}")

    s1, s2, n2 = agreement(winners, items)
    pos = position_stats(present)
    print(f"\nreport (not graded): agreement S1 {s1:.3f}, S2 {s2:.3f} on {n2} non-tie pairs (paper, turn 1: GPT-4 66% / 85%)")
    print("  position: " + ", ".join(f"{k} {v:.1%}" for k, v in pos.items()))
    print("  verdicts: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(winners.values()).items())))
    per_cat = defaultdict(list)
    for it in items:
        k = item_key(it)
        if k in winners:
            per_cat[it["category"]] += [winners[k] == v for v in it["expert_votes"]]
    print("  S1 agreement by category: " + ", ".join(f"{c} {np.mean(per_cat[c]):.2f}" for c in CATEGORIES if per_cat[c]))
    print(f"\nbuild target: {'PASS' if ok else 'FAIL'} (kappa >= {KAPPA_TARGET}, coverage >= {COVERAGE_TARGET:.0%}, "
          f"errors <= {ERROR_MAX:.0%}, conservative rule, beats length)")
    return ok


def compare(path_a: Path, path_b: Path, split: str, turn: int, data_dir: Path, n_boot: int = N_BOOT) -> None:
    """Paired comparison of two judge runs on the same items (Exercise 5, with kappa)."""
    items = load_items(split, turn, data_dir)
    wa = {k: r.get("winner", "error") for k, r in read_verdicts(path_a)[0].items()}
    wb = {k: r.get("winner", "error") for k, r in read_verdicts(path_b)[0].items()}
    common = [it for it in items if item_key(it) in wa and item_key(it) in wb]
    _, qids = _confusions(wa, common)
    W = _boot_weights(len(qids), n_boot)
    ka, ba = kappa_with_ci(wa, common, weights=W)
    kb, bb = kappa_with_ci(wb, common, weights=W)
    lo, hi = np.quantile(bb - ba, [0.025, 0.975])
    print(f"{len(common)} common items on {len(qids)} questions")
    print(f"kappa A {ka:.3f} | kappa B {kb:.3f} | B - A {kb - ka:+.3f}, paired 95% CI [{lo:+.3f}, {hi:+.3f}]")
    print("significant" if lo > 0 or hi < 0 else "not significant: you cannot tell these two judges apart at this n")


def reference(split: str, turn: int, data_dir: Path, n_boot: int = N_BOOT) -> None:
    items = load_items(split, turn, data_dir)
    gpt4 = {item_key(it): it["gpt4"] for it in items if "gpt4" in it}
    _, qids = _confusions(gpt4, items)
    W = _boot_weights(len(qids), n_boot)
    print(f"{split} split, turn {turn}: {len(items)} items, {sum(len(it['expert_votes']) for it in items)} expert votes, "
          f"{len(qids)} questions")
    for name, w in [("GPT-4 pairwise judge (2023)", gpt4), ("longer answer wins", length_winners(items))]:
        k, boot = kappa_with_ci(w, items, weights=W)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        s1, s2, _ = agreement(w, items)
        print(f"  {name:<28} kappa {k:.3f} [{lo:.3f}, {hi:.3f}]  S1 {s1:.3f}  S2 {s2:.3f}")
    print(f"  {'expert vs another expert':<28} kappa {expert_pair_kappa(items):.3f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verdicts", type=Path, default=None,
                    help="the file starter.py wrote: out/verdicts_<split>_<variant>.jsonl")
    ap.add_argument("--split", choices=("dev", "test", "all"), default="test")
    ap.add_argument("--turn", type=int, choices=(1, 2), default=1)
    ap.add_argument("--data", type=Path, default=DATA, help="cache folder for the downloaded data")
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"))
    ap.add_argument("--reference", action="store_true")
    args = ap.parse_args(argv)
    if args.reference:
        reference(args.split, args.turn, args.data)
        return 0
    if args.compare:
        compare(*args.compare, args.split, args.turn, args.data)
        return 0
    path = args.verdicts or HERE / "out" / f"verdicts_{args.split}.jsonl"
    if not path.exists():
        print(f"FAIL: {path} not found. Run starter.py --split {args.split} --variant <v>, then pass "
              f"--verdicts {HERE / 'out'}/verdicts_{args.split}_<v>.jsonl")
        return 1
    return 0 if grade(path, args.split, args.turn, args.data) else 1


if __name__ == "__main__":
    sys.exit(main())
