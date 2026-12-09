"""Grade the Week 20 build: hybrid retrieval with a late-interaction reranker on SciFact.

    python weeks/w20/build/evaluate.py                         # reads weeks/w20/build/out/
    python weeks/w20/build/evaluate.py --out DIR               # reads DIR/
    python weeks/w20/build/evaluate.py --out DIR --data PATH   # SciFact folder elsewhere

It reads what starter.py writes, one JSON file per stage, each mapping every SciFact
test query id to a ranked list of corpus ids (best first, at least 100 distinct ids):

    bm25.json   dense.json   hybrid.json   final.json

and the BEIR test qrels from the data folder (default OUT/data/scifact, which
starter.py downloads). It does not import your exercises: the metrics below are
written out independently, with the BEIR / trec_eval conventions:
    recall@k = |relevant in top k| / |relevant|
    nDCG@10  = DCG@10 / IDCG@10, linear gain, IDCG from all judged relevant documents
    MRR@10   = 1 / rank of the first relevant document in the top 10 (0 if none)

Targets (BUILD.md):
    hybrid   recall@5 >= 0.775, and above both bm25 and dense
    final    recall@5 >= 0.795 and nDCG@10 >= 0.740
    sanity   bm25 recall@5 >= 0.70, dense recall@5 >= 0.74
Exit code 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = ("bm25", "dense", "hybrid", "final")
MIN_DEPTH = 100
TARGETS = {
    "bm25_recall5": 0.70,
    "dense_recall5": 0.74,
    "hybrid_recall5": 0.775,
    "final_recall5": 0.795,
    "final_ndcg10": 0.740,
}


def load_qrels(data: Path) -> dict[str, dict[str, int]]:
    path = data / "qrels" / "test.tsv"
    if not path.exists():
        sys.exit(f"missing {path}: run starter.py once (it downloads SciFact), or pass --data")
    qrels: dict[str, dict[str, int]] = {}
    with open(path) as f:
        next(f)  # header: query-id corpus-id score
        for line in f:
            q, d, s = line.strip().split("\t")
            qrels.setdefault(q, {})[d] = int(s)
    return qrels


def load_corpus_ids(data: Path) -> set[str]:
    with open(data / "corpus.jsonl") as f:
        return {json.loads(line)["_id"] for line in f}


def recall(ranked: list[str], rel: dict[str, int], k: int) -> float:
    good = {d for d, g in rel.items() if g > 0}
    return len(good.intersection(ranked[:k])) / len(good)


def ndcg(ranked: list[str], rel: dict[str, int], k: int) -> float:
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if rel.get(d, 0) > 0)
    ideal = sorted((g for g in rel.values() if g > 0), reverse=True)[:k]
    return dcg / sum(g / math.log2(i + 2) for i, g in enumerate(ideal))


def mrr(ranked: list[str], rel: dict[str, int], k: int) -> float:
    return next((1.0 / (i + 1) for i, d in enumerate(ranked[:k]) if rel.get(d, 0) > 0), 0.0)


def validate(name: str, run: object, qrels: dict, corpus: set[str]) -> list[str]:
    """Return a list of problems; an empty list means the run is well formed."""
    if not isinstance(run, dict):
        return [f"{name}: expected a JSON object {{query_id: [doc_id, ...]}}"]
    problems = []
    missing = sorted(set(qrels) - set(run), key=int)
    if missing:
        problems.append(f"{name}: {len(missing)} of {len(qrels)} test queries missing (first: {missing[:3]})")
    for q in sorted(set(qrels) & set(run), key=int):
        ranked = run[q]
        if not isinstance(ranked, list) or not all(isinstance(d, str) for d in ranked):
            problems.append(f"{name}[{q}]: expected a list of doc-id strings")
        elif len(set(ranked)) != len(ranked):
            problems.append(f"{name}[{q}]: duplicate doc ids (a document may appear once)")
        elif len(ranked) < MIN_DEPTH:
            problems.append(f"{name}[{q}]: {len(ranked)} ids, need at least {MIN_DEPTH} for recall@100")
        elif not corpus.issuperset(ranked):
            problems.append(f"{name}[{q}]: ids not in the corpus, e.g. {sorted(set(ranked) - corpus)[:3]}")
        if len(problems) >= 5:
            problems.append("(stopping after 5 problems)")
            break
    return problems


def metrics(run: dict, qrels: dict) -> dict[str, float]:
    qs = list(qrels)
    mean = lambda f, k: sum(f(run[q], qrels[q], k) for q in qs) / len(qs)
    return {
        "recall5": mean(recall, 5),
        "recall10": mean(recall, 10),
        "recall100": mean(recall, 100),
        "ndcg10": mean(ndcg, 10),
        "mrr10": mean(mrr, 10),
    }


def grade(out: Path, data: Path) -> bool:
    qrels = load_qrels(data)
    corpus = load_corpus_ids(data)
    results, problems = {}, []
    for name in RUNS:
        path = out / f"{name}.json"
        if not path.exists():
            problems.append(f"missing {path}")
            continue
        run = json.loads(path.read_text())
        p = validate(name, run, qrels, corpus)
        problems += p
        if not p:
            results[name] = metrics(run, qrels)
    for p in problems:
        print("ERROR", p)
    if problems:
        print("build target: FAIL (fix the run files above, then re-run evaluate.py)")
        return False

    print(f"SciFact test: {len(qrels)} queries, {sum(len(v) for v in qrels.values())} relevant pairs, {len(corpus)} documents\n")
    print(f"{'run':8s} {'recall@5':>9s} {'recall@10':>10s} {'recall@100':>11s} {'nDCG@10':>8s} {'MRR@10':>7s}")
    for name, m in results.items():
        print(f"{name:8s} {m['recall5']:9.4f} {m['recall10']:10.4f} {m['recall100']:11.4f} {m['ndcg10']:8.4f} {m['mrr10']:7.4f}")
    print()

    ok = True

    def check(label: str, value: float, passed: bool, need: str) -> None:
        nonlocal ok
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'}  {label:38s} {value:.4f}  (need {need})")

    r = {k: v["recall5"] for k, v in results.items()}
    check("bm25 recall@5 (sanity)", r["bm25"], r["bm25"] >= TARGETS["bm25_recall5"], f">= {TARGETS['bm25_recall5']}")
    check("dense recall@5 (sanity)", r["dense"], r["dense"] >= TARGETS["dense_recall5"], f">= {TARGETS['dense_recall5']}")
    check("hybrid recall@5", r["hybrid"], r["hybrid"] >= TARGETS["hybrid_recall5"], f">= {TARGETS['hybrid_recall5']}")
    best_single = max(r["bm25"], r["dense"])
    check("hybrid recall@5 above both retrievers", r["hybrid"], r["hybrid"] > best_single, f"> {best_single:.4f}")
    check("final recall@5 (the target)", r["final"], r["final"] >= TARGETS["final_recall5"], f">= {TARGETS['final_recall5']}")
    nd = results["final"]["ndcg10"]
    check("final nDCG@10", nd, nd >= TARGETS["final_ndcg10"], f">= {TARGETS['final_ndcg10']}")
    print("\nbuild target: PASS" if ok else "\nbuild target: FAIL")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=HERE / "out", help="folder with bm25/dense/hybrid/final.json")
    ap.add_argument("--data", type=Path, default=None, help="SciFact folder (default OUT/data/scifact)")
    args = ap.parse_args()
    data = args.data or args.out / "data" / "scifact"
    sys.exit(0 if grade(args.out, data) else 1)


if __name__ == "__main__":
    main()
