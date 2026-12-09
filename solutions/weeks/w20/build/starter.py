"""Week 20 build: hybrid retrieval and a late-interaction reranker on SciFact (BEIR).

    uv pip install --python ~/ml-env/bin/python "sentence-transformers==6.3.0"   # once
    python weeks/w20/build/starter.py                  # writes weeks/w20/build/out/
    python weeks/w20/build/evaluate.py                 # PASS/FAIL against the target

Fill in every TODO (each raises NotImplementedError until you do). The download, the
loading, the model pins, the caches, main() and the output files are done for you; don't
change the output file names, because evaluate.py relies on them. The stages reuse your
Week 20 exercises (bm25_weights, recall_at_k, colbert_maxsim), imported from
exercises.py in the folder above this one. Handout: weeks/w20/build/BUILD.md.

Every weight (alpha, beta) is tuned on the 809 TRAIN claims only. The 300 test claims
are for evaluate.py.
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
DENSE_MODEL, DENSE_REV = "BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
COLBERT_MODEL, COLBERT_REV = "answerdotai/answerai-colbert-small-v1", "934fa8bb4ce2284f4c2baa232d81aca4d076fa5e"
BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "
GRID = [round(0.1 * i, 1) for i in range(11)]  # candidate values for alpha and beta
DEPTH = 100                                     # ids written per query (evaluate.py needs 100)


def load_exercises():
    """Your exercises.py (Exercises 2, 4 and 9 are used here)."""
    spec = importlib.util.spec_from_file_location("w20_exercises", HERE.parent / "exercises.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = load_exercises()


# ---------------------------------------------------------------- data (done)
def download(data: Path) -> Path:
    """SciFact from the BEIR mirror (a 2.8 MB zip), unpacked once into data/scifact."""
    root = data / "scifact"
    if not (root / "corpus.jsonl").exists():
        data.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SCIFACT_URL, timeout=60) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(data)
    return root


def load_scifact(root: Path):
    """5,183 abstracts; claims; train (809 claims) and test (300 claims) relevance labels."""
    docs = [json.loads(line) for line in open(root / "corpus.jsonl")]
    doc_ids = [d["_id"] for d in docs]
    texts = [(d["title"] + " " + d["text"]).strip() for d in docs]
    queries, meta = {}, {}
    for line in open(root / "queries.jsonl"):
        q = json.loads(line)
        queries[q["_id"]], meta[q["_id"]] = q["text"], q["metadata"]
    splits = {}
    for split in ("train", "test"):
        qrels: dict[str, dict[str, int]] = {}
        with open(root / "qrels" / f"{split}.tsv") as f:
            next(f)  # header
            for line in f:
                q, d, s = line.strip().split("\t")
                qrels.setdefault(q, {})[d] = int(s)
        splits[split] = (sorted(qrels, key=int), qrels)
    return doc_ids, texts, queries, meta, splits


def top_indices(S: np.ndarray, k: int = DEPTH) -> np.ndarray:
    """(n_q, N) scores -> (n_q, k) document indices, best first (ties: lower index)."""
    return np.argsort(-S, axis=1, kind="stable")[:, :k]


def mean_recall_at_5(ranked: np.ndarray, doc_ids: list[str], qids: list[str], qrels: dict) -> float:
    """Mean recall@5 of ranked document indices (n_q, >=5), with your Exercise 2."""
    return float(np.mean([ex.recall_at_k([doc_ids[j] for j in row[:5]], qrels[q], 5) for row, q in zip(ranked, qids)]))


def cached(path: Path, compute):
    """Load path if it exists, else compute() and save it. Delete out/cache/ to recompute."""
    if path.exists():
        return np.load(path)
    value = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, value)
    return value


# ---------------------------------------------------------------- TODO 1: BM25
def bm25_scores(doc_texts: list[str], query_lists: list[list[str]]) -> list[np.ndarray]:
    """BM25 score of every document for every query, one (n_q, N) float32 array per list.

    Fit sklearn's CountVectorizer(lowercase=True, stop_words="english") on the documents,
    weight the counts with your ex.bm25_weights(tf, k1=0.9, b=0.4), and score each list of
    queries with one sparse matmul (notes.md §3).
    """
    from sklearn.feature_extraction.text import CountVectorizer

    cv = CountVectorizer(lowercase=True, stop_words="english")
    W = ex.bm25_weights(cv.fit_transform(doc_texts), k1=0.9, b=0.4)  # (N, V) csr
    return [(cv.transform(qs) @ W.T).toarray().astype(np.float32) for qs in query_lists]


# ---------------------------------------------------------------- TODO 2: dense
def dense_scores(doc_texts: list[str], query_lists: list[list[str]], instruction: str, cache: Path) -> list[np.ndarray]:
    """Cosine similarity of every document to every query with bge-small-en-v1.5.

    Load SentenceTransformer(DENSE_MODEL, revision=DENSE_REV). Encode the documents once
    with normalize_embeddings=True (wrap it in cached(cache / "bge_docs.npy", ...), it takes
    a few minutes on a laptop CPU), encode each query list with `instruction` prepended to
    every query, and return query_embeddings @ doc_embeddings.T per list, as float32.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(DENSE_MODEL, revision=DENSE_REV)
    D = cached(cache / "bge_docs.npy", lambda: model.encode(
        doc_texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True))
    out = []
    for qs in query_lists:
        Q = model.encode([instruction + q for q in qs], batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        out.append((Q @ D.T).astype(np.float32))  # unit vectors: dot product = cosine
    return out


# ---------------------------------------------------------------- TODO 3: z-score
def zscore(S: np.ndarray) -> np.ndarray:
    """Standardize each query's scores over the corpus: (S - row mean) / row std.

    One mean and one std per query (row), never per document (column): Debug drill D2.
    """
    return (S - S.mean(axis=1, keepdims=True)) / (S.std(axis=1, keepdims=True) + 1e-9)


# ---------------------------------------------------------------- TODO 4: tuning
def tune(rank_fn, grid: list[float], doc_ids: list[str], qids: list[str], qrels: dict) -> tuple[float, dict]:
    """Pick the grid value whose ranking has the best mean recall@5 on these (TRAIN) queries.

    rank_fn(w) returns ranked document indices (n_q, >=5) for weight w. Returns
    (best_w, {w: recall@5}); on a tie, keep the first (smallest) w.
    """
    scores = {w: mean_recall_at_5(rank_fn(w), doc_ids, qids, qrels) for w in grid}
    best = max(grid, key=lambda w: (scores[w], -w))  # highest recall, then smallest w
    return best, scores


# ---------------------------------------------------------------- TODO 5: ColBERT scores
def colbert_scores(q_embs: list[torch.Tensor], doc_embs: list[torch.Tensor], cand: np.ndarray) -> np.ndarray:
    """MaxSim score of each query's candidate documents, with your ex.colbert_maxsim.

    Args:
        q_embs: one (Lq, dim) tensor per query, from model.encode_query.
        doc_embs: one (n_tokens, dim) tensor per corpus document, from model.encode_document.
        cand: (n_q, k) candidate document indices per query.
    Returns:
        (n_q, k) float32, score[i, j] = S(q_i, doc cand[i, j]) (ColBERT eq. 3).
    Pad the k candidate matrices of one query into D (k, L, dim) with a boolean mask,
    give the query an all-True mask, and call ex.colbert_maxsim. A loop over queries is fine.
    encode_query returns tensors on the model's device (mps if you chose it), while the cached
    document matrices are on the CPU: move each query to the CPU first.
    """
    out = np.zeros(cand.shape, dtype=np.float32)
    for i, (q, row) in enumerate(zip(q_embs, cand)):
        mats = [doc_embs[j].float() for j in row]
        L, dim = max(len(m) for m in mats), mats[0].shape[1]
        D = torch.zeros(len(mats), L, dim)
        mask = torch.zeros(len(mats), L, dtype=torch.bool)
        for r, m in enumerate(mats):
            D[r, : len(m)], mask[r, : len(m)] = m, True  # pad to the longest candidate
        Q = q.float().cpu()[None]                         # (1, Lq, dim) on the CPU; [MASK] slots are real tokens
        out[i] = ex.colbert_maxsim(Q, torch.ones(Q.shape[:2], dtype=torch.bool), D, mask)[0].numpy()
    return out


# ---------------------------------------------------------------- TODO 6: fused rerank
def fuse_rerank(H: np.ndarray, C: np.ndarray, cand: np.ndarray, beta: float) -> np.ndarray:
    """Rerank each query's top-k by beta * z(ColBERT) + (1 - beta) * z(hybrid), z over the k.

    Args:
        H: (n_q, N) hybrid scores. C: (n_q, k) ColBERT scores of cand. cand: (n_q, k), the
            top-k of H, best first. beta = 1 is a plain rerank; beta = 0 keeps the hybrid order.
    Returns:
        (n_q, DEPTH) document indices: the reranked top-k, then H's order for ranks k+1..DEPTH.
    """
    Hk = np.take_along_axis(H, cand, axis=1)
    s = beta * zscore(C) + (1 - beta) * zscore(Hk)
    top = np.take_along_axis(cand, np.argsort(-s, axis=1, kind="stable"), axis=1)
    rest = top_indices(H, DEPTH)[:, cand.shape[1]:]  # cand is H's top-k, so no overlap
    return np.concatenate([top, rest], axis=1)


# ---------------------------------------------------------------- RAG prompts (done)
def write_prompts(path: Path, ranked: np.ndarray, qids, queries, meta, texts, doc_ids, n_each: int = 10) -> None:
    """Part E: closed-book and RAG prompts for the first n_each SUPPORT and CONTRADICT test claims."""
    labels = {q: {e["label"] for ev in meta[q].values() for e in ev} for q in qids}
    pick = [q for q in qids if labels[q] == {"SUPPORT"}][:n_each] + [q for q in qids if labels[q] == {"CONTRADICT"}][:n_each]
    row = {q: r for q, r in zip(qids, ranked)}
    ask = ("Does the evidence SUPPORT or CONTRADICT the claim? Answer with one word, SUPPORT or CONTRADICT, "
           "then one sentence of justification that cites the [doc id] you relied on.")
    with open(path, "w") as f:
        for q in pick:
            ctx = "\n\n".join(f"[{doc_ids[j]}] {texts[j][:1500]}" for j in row[q][:5])
            f.write(json.dumps({
                "qid": q, "claim": queries[q], "label": labels[q].pop(), "retrieved": [doc_ids[j] for j in row[q][:5]],
                "closed_book_prompt": f"Claim: {queries[q]}\n\nFrom what you know, is this claim true? Answer SUPPORT or CONTRADICT, then one sentence.",
                "rag_prompt": f"Evidence:\n\n{ctx}\n\nClaim: {queries[q]}\n\n{ask}",
            }) + "\n")


# ---------------------------------------------------------------- main (done)
def main() -> None:
    ap = argparse.ArgumentParser(description="Week 20 build: hybrid retrieval + ColBERT reranking on SciFact")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="output folder")
    ap.add_argument("--instruction", action="store_true", help="prepend the bge query instruction")
    ap.add_argument("--depth", type=int, default=30, help="how many hybrid results ColBERT reranks")
    args = ap.parse_args()
    out, cache = args.out, args.out / "cache"
    out.mkdir(parents=True, exist_ok=True)
    root = download(out / "data")
    doc_ids, texts, queries, meta, splits = load_scifact(root)
    (tr_q, tr_rel), (te_q, te_rel) = splits["train"], splits["test"]
    qtext = {s: [queries[q] for q in splits[s][0]] for s in splits}
    log: dict = {"instruction": args.instruction, "depth": args.depth, "seconds": {}}
    t = time.time()

    # Stage 1 and 2: two retrievers, every document scored for every claim
    Sb_tr, Sb_te = bm25_scores(texts, [qtext["train"], qtext["test"]])
    log["seconds"]["bm25"] = round(time.time() - t, 1)
    inst = BGE_INSTRUCTION if args.instruction else ""
    Sd_tr, Sd_te = dense_scores(texts, [qtext["train"], qtext["test"]], inst, cache)
    log["seconds"]["dense"] = round(time.time() - t, 1)
    log["train_recall5"] = {"bm25": mean_recall_at_5(top_indices(Sb_tr, 5), doc_ids, tr_q, tr_rel),
                            "dense": mean_recall_at_5(top_indices(Sd_tr, 5), doc_ids, tr_q, tr_rel)}

    # Stage 3: convex combination of per-query z-scores, alpha tuned on train
    hyb = lambda a, Sd, Sb: a * zscore(Sd) + (1 - a) * zscore(Sb)
    alpha, log["alpha_grid"] = tune(lambda a: top_indices(hyb(a, Sd_tr, Sb_tr), 5), GRID, doc_ids, tr_q, tr_rel)
    H_tr, H_te = hyb(alpha, Sd_tr, Sb_tr), hyb(alpha, Sd_te, Sb_te)
    log["alpha"] = alpha

    # Stage 4: ColBERT on the hybrid's top-k, fused with the hybrid score, beta tuned on train
    from sentence_transformers import MultiVectorEncoder

    model = MultiVectorEncoder(COLBERT_MODEL, revision=COLBERT_REV)
    flat = cache / "colbert_docs.npy"
    if not flat.exists():
        embs = model.encode_document(texts, batch_size=32, show_progress_bar=True)
        np.save(cache / "colbert_lens.npy", np.array([len(e) for e in embs]))
        np.save(flat, torch.cat([e.cpu().half() for e in embs]).numpy())  # float16 halves the memory
    lens, cat = np.load(cache / "colbert_lens.npy"), torch.from_numpy(np.load(flat))
    doc_embs = list(torch.split(cat, lens.tolist()))
    log["colbert"] = {"doc_vectors": int(lens.sum()), "mean_per_doc": float(lens.mean()), "dim": int(cat.shape[1]),
                      "query_shape": list(model.encode_query(["shape check"])[0].shape)}
    cand_tr, cand_te = top_indices(H_tr, args.depth), top_indices(H_te, args.depth)
    C_tr = colbert_scores(model.encode_query(qtext["train"]), doc_embs, cand_tr)
    C_te = colbert_scores(model.encode_query(qtext["test"]), doc_embs, cand_te)
    log["seconds"]["colbert"] = round(time.time() - t, 1)
    beta, log["beta_grid"] = tune(lambda b: fuse_rerank(H_tr, C_tr, cand_tr, b), GRID, doc_ids, tr_q, tr_rel)
    log["beta"] = beta

    runs = {"bm25": top_indices(Sb_te), "dense": top_indices(Sd_te), "hybrid": top_indices(H_te),
            "final": fuse_rerank(H_te, C_te, cand_te, beta)}
    for name, ranked in runs.items():
        (out / f"{name}.json").write_text(json.dumps({q: [doc_ids[j] for j in row] for q, row in zip(te_q, ranked)}))
    write_prompts(out / "rag_prompts.jsonl", runs["final"], te_q, queries, meta, texts, doc_ids)
    (out / "log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1))
    print(f"wrote {', '.join(runs)} runs and rag_prompts.jsonl to {out}. Next: python weeks/w20/build/evaluate.py --out {out}")


if __name__ == "__main__":
    main()
