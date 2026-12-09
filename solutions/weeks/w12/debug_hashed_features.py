"""Debug drill D2: a hashed n-gram quality classifier that only works where it was trained.

Setting: a fastText-style quality filter. Documents become bags of hashed unigram and
bigram ids, and a logistic regression scores them. The training job saves the weights;
a separate filtering job loads them and scores documents.

Symptom: training reports validation AUC of about 1.0, but the filtering job, loading
the same weights file and scoring the same documents, gets about 0.5 (random). Nothing
crashes, every shape is right. Find the one silent bug and fix it. Run
`python weeks/w12/debug_hashed_features.py`: it scores in a fresh subprocess.
"""
import hashlib
import json
import subprocess
import sys

import numpy as np

N_BUCKETS = 2**10


def featurize(text: str) -> np.ndarray:
    """Bucket ids of the lowercased unigrams and bigrams of text."""
    words = text.lower().split()
    grams = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
    # FIX: Python's hash() of a str is salted per process (PYTHONHASHSEED), so the same
    # gram lands in a different bucket in every process. Use a stable hash.
    return np.array(
        [int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little") % N_BUCKETS for g in grams],
        dtype=np.int64,
    )


def bag(texts) -> np.ndarray:  # (len(texts), N_BUCKETS) bag of ids, rows sum to 1
    X = np.zeros((len(texts), N_BUCKETS), dtype=np.float32)
    for i, t in enumerate(texts):
        np.add.at(X[i], featurize(t), 1.0)
        X[i] /= max(X[i].sum(), 1.0)
    return X


def train_logreg(X, y, steps: int = 200, lr: float = 20.0):  # full-batch GD on logistic loss
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * X.T @ (p - y) / len(y)
        b -= lr * float(np.mean(p - y))
    return w, b


def make_data(n: int = 400, seed: int = 0):
    """Synthetic 'clean' (label 1) vs 'spam' (label 0) documents sharing function words."""
    rng = np.random.default_rng(seed)
    good = [f"story{i}" for i in range(150)]
    spam = [f"deal{i}" for i in range(150)]
    common = [f"the{i}" for i in range(60)]
    texts = [
        " ".join(rng.choice(good if i % 2 == 0 else spam) if rng.random() < 0.5 else rng.choice(common) for _ in range(40))
        for i in range(n)
    ]
    return texts, np.array([1.0 - i % 2 for i in range(n)])


def auc(scores, labels) -> float:  # P(random positive outscores random negative)
    d = scores[labels == 1][:, None] - scores[labels == 0][None, :]
    return float((d > 0).mean() + 0.5 * (d == 0).mean())


def score_file(weights_path: str) -> float:
    """What the filtering job does: load the weights, score the validation set, return AUC."""
    d = json.load(open(weights_path))
    texts, labels = make_data(seed=1)
    return auc(bag(texts) @ np.array(d["w"]) + d["b"], labels)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--score"]:  # the filtering job
        print(f"{score_file(sys.argv[2]):.3f}")
    else:  # the training job
        texts, y = make_data(seed=0)
        w, b = train_logreg(bag(texts), y)
        path = "/tmp/w12_d2_weights.json"
        json.dump({"w": w.tolist(), "b": b}, open(path, "w"))
        print(f"validation AUC in the training process: {score_file(path):.3f}")
        out = subprocess.run([sys.executable, __file__, "--score", path], capture_output=True, text=True)
        print(f"validation AUC in a fresh process:      {out.stdout.strip()}")
