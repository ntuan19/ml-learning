"""Exam 2, Part B grader: run `python exams/e2/test_exam.py` for your weighted score.

    python exams/e2/test_exam.py                 # score table, out of 100 (pass mark 80)
    python -m pytest exams/e2 -q                 # the raw test results
    python -m pytest exams/e2 -q -k b4           # one problem

Don't read this file during the exam: it contains reference implementations. Points per
problem (a problem's score is its points times the share of its tests that pass):

    B1 sgns_sgd_step       14 points   (Weeks 6, 11)
    B2 dsir_select         18 points   (Weeks 6, 12)
    B3 unigram_lattice     20 points   (Weeks 6, 8)
    B4 flash_decode        22 points   (Weeks 7, 10, 11)
    B5 zero1_adamw_step    26 points   (Weeks 9, 10)

References: autograd through F.logsigmoid, Counter-based bag-of-n-gram models, brute-force
enumeration of every segmentation, F.scaled_dot_product_attention with repeat_interleave,
torch.optim.AdamW with clip_grad_norm_, and loop-based reimplementations of each RNG protocol.
Properties and edge cases: repeated ids, scores of +-200, Gumbel-max frequencies, posterior
sample frequencies, 3,000-character texts, nan garbage in the cache, empty sequences and
splits, token weighting across ranks, and invariance to the number of splits and of ranks.
Every test fails against the blank stubs; see `python check.py --verify exams/e2`.
CPU only; the whole file runs in a few seconds.
"""
import hashlib
import itertools
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for `python exams/e2/test_exam.py`
from mlgrade import load  # noqa: E402

ex = load(__file__, "exam")

POINTS = {"b1": 14, "b2": 18, "b3": 20, "b4": 22, "b5": 26}


def _close(a, b, atol=1e-12, rtol=1e-10):
    """allclose with BOTH tolerances explicit (torch's default rtol of 1e-5 would hide real errors)."""
    return torch.allclose(a, b, rtol=rtol, atol=atol)


# ===========================================================================
# B1 sgns_sgd_step (14 points)
# ===========================================================================
def _sgns_autograd(V, U, c, o, neg, lr):
    """Reference: the same loss through autograd, in float64."""
    V = V.detach().double().clone().requires_grad_(True)
    U = U.detach().double().clone().requires_grad_(True)
    v, uo, un = V[c], U[o], U[neg]
    J = -(F.logsigmoid((uo * v).sum(-1)) + F.logsigmoid(-(un @ v[:, :, None]).squeeze(-1)).sum(-1)).mean()
    J.backward()
    return (V - lr * V.grad).detach(), (U - lr * U.grad).detach(), J.item()


def _sgns_case(seed, n_words=9, d=5, B=7, k=3, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    V = torch.randn(n_words, d, generator=g, dtype=dtype)
    U = torch.randn(n_words, d, generator=g, dtype=dtype)
    c = torch.randint(0, n_words, (B,), generator=g)
    o = torch.randint(0, n_words, (B,), generator=g)
    neg = torch.randint(0, n_words, (B, k), generator=g)
    return V, U, c, o, neg


def test_b1_matches_autograd_with_repeated_ids():
    V, U, c, o, neg = _sgns_case(1)
    c[:4] = 2                                    # one center in four rows
    neg[0] = torch.tensor([5, 5, 5])             # one word three times among a row's negatives
    neg[1, 0] = o[1]                             # a negative equal to its row's context
    o[2] = c[2]                                  # a context equal to its center (different tables)
    V0, U0 = V.clone(), U.clone()
    Vn, Un, loss = ex.sgns_sgd_step(V, U, c, o, neg, lr=0.3)
    Vr, Ur, Jr = _sgns_autograd(V, U, c, o, neg, 0.3)
    assert torch.equal(V, V0) and torch.equal(U, U0), "don't modify the input tables"
    assert Vn.shape == V.shape and Un.shape == U.shape and Vn.dtype == U.dtype == torch.float64
    assert isinstance(loss, float) and math.isclose(loss, Jr, rel_tol=1e-12), "loss = mean_b J_b before the step"
    assert _close(Vn, Vr), \
        "V update differs: repeated ids must accumulate (index_add_), and J is a mean over the batch"
    assert _close(Un, Ur), "U update differs (context and negative terms both land in U)"


def test_b1_hand_case_from_the_notes():
    # Week 6 §2.2: v_c = (1, 0), u_o = (2, 0), negatives (1, 0) and (0, 3): J = 2.1333,
    # dJ/dv_c = (0.4927, 1.5), dJ/du_o = -(1 - sigma(2)) v_c, dJ/du_neg = sigma(score) v_c.
    V = torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
    U = torch.tensor([[0.0, 0.0], [2.0, 0.0], [1.0, 0.0], [0.0, 3.0]], dtype=torch.float64)
    Vn, Un, loss = ex.sgns_sgd_step(V, U, torch.tensor([0]), torch.tensor([1]), torch.tensor([[2, 3]]), lr=1.0)
    assert abs(loss - 2.13334) < 1e-4
    assert _close(V[0] - Vn[0], torch.tensor([0.49272, 1.5], dtype=torch.float64), atol=1e-4, rtol=0), \
        "dJ/dv_c = -(1 - s_o) u_o + sum_i s_i u_i"
    s2 = 1 / (1 + math.exp(-2.0))
    assert _close(Un[1], torch.tensor([2.0 + (1 - s2), 0.0], dtype=torch.float64))
    assert _close(Un[2], torch.tensor([1.0 - 1 / (1 + math.exp(-1.0)), 0.0], dtype=torch.float64))
    assert _close(Un[3], torch.tensor([-0.5, 3.0], dtype=torch.float64)), "sigma(0) = 1/2"


def test_b1_stable_at_scores_of_200_in_float32():
    V = torch.zeros(4, 2)
    U = torch.zeros(4, 2)
    V[0] = torch.tensor([10.0, 0.0])
    U[1], U[2] = torch.tensor([20.0, 0.0]), torch.tensor([-20.0, 0.0])    # scores +200 and -200
    c = torch.tensor([0, 0])
    o = torch.tensor([1, 2])                     # row 0: right (+200); row 1: wrong (-200)
    neg = torch.tensor([[2], [1]])               # row 0: right (-200); row 1: wrong (+200)
    Vn, Un, loss = ex.sgns_sgd_step(V, U, c, o, neg, lr=0.01)
    assert math.isfinite(loss) and abs(loss - 200.0) < 1e-3, \
        "mean of 0 and 400 = 200: use logsigmoid, not log(sigmoid(x)), which is -inf at -200 in float32"
    assert torch.isfinite(Vn).all() and torch.isfinite(Un).all()
    Vr, Ur, _ = _sgns_autograd(V, U, c, o, neg, 0.01)
    assert _close(Vn.double(), Vr, atol=1e-4, rtol=1e-5) and _close(Un.double(), Ur, atol=1e-4, rtol=1e-5)


def test_b1_untouched_rows_float32_and_no_negatives():
    V, U, c, o, neg = _sgns_case(3, n_words=12, dtype=torch.float32)
    c, o, neg = c % 6, o % 6, neg % 6            # rows 6..11 are never used
    Vn, Un, _ = ex.sgns_sgd_step(V, U, c, o, neg, lr=0.1)
    assert Vn.dtype == Un.dtype == torch.float32, "keep the dtype of the tables"
    assert torch.equal(Vn[6:], V[6:]) and torch.equal(Un[6:], U[6:]), "rows not in the batch must not change"
    Vr, Ur, _ = _sgns_autograd(V, U, c, o, neg, 0.1)
    assert _close(Vn.double(), Vr, atol=1e-5, rtol=1e-5) and _close(Un.double(), Ur, atol=1e-5, rtol=1e-5)
    Vn0, Un0, loss0 = ex.sgns_sgd_step(V, U, c, o, neg[:, :0], lr=0.1)        # k = 0
    Vr0, Ur0, Jr0 = _sgns_autograd(V, U, c, o, neg[:, :0], 0.1)
    assert math.isclose(loss0, Jr0, rel_tol=1e-5) and _close(Vn0.double(), Vr0, atol=1e-5, rtol=1e-5)


def test_b1_closed_form_without_autograd():
    V, U, c, o, neg = _sgns_case(4, n_words=6, B=40, k=5)
    Vr, Ur, Jr = _sgns_autograd(V, U, c, o, neg, 0.5)
    with torch.inference_mode():                 # autograd is unavailable on inference tensors
        Vi, Ui, ci, oi, ni = (t.clone() for t in (V, U, c, o, neg))
        Vn, Un, loss = ex.sgns_sgd_step(Vi, Ui, ci, oi, ni, lr=0.5)
    assert math.isclose(loss, Jr, rel_tol=1e-12)
    assert _close(Vn, Vr) and _close(Un, Ur), \
        "use the closed-form gradients of Week 6 §2.2, with index_add_ for repeated ids"


# ===========================================================================
# B2 dsir_select (18 points)
# ===========================================================================
def _bucket(s, n_buckets):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little") % n_buckets


def _features(text, n_buckets):
    w = text.lower().split()
    return [_bucket(f, n_buckets) for f in w + [f"{a} {b}" for a, b in zip(w, w[1:])]]


def _dsir_log_w(raw, target, n_buckets, alpha):
    ct = Counter(f for d in target for f in _features(d, n_buckets))
    cr = Counter(f for d in raw for f in _features(d, n_buckets))
    zt, zr = sum(ct.values()) + alpha * n_buckets, sum(cr.values()) + alpha * n_buckets
    out = []
    for d in raw:
        lw = 0.0
        for j, nj in Counter(_features(d, n_buckets)).items():
            lw += nj * (math.log((ct[j] + alpha) / zt) - math.log((cr[j] + alpha) / zr))
        out.append(lw)
    return np.array(out)


TARGET = [
    "the proof of the theorem follows from the lemma by induction on n",
    "we derive the gradient of the loss and prove that the update converges",
    "a short proof shows that the bound is tight for every n",
]
SHORT = ["proof", "click here", "the", "now", "theorem lemma", "free watches", "the bound"]   # close weights
RAW = [
    "buy cheap watches now best price free shipping click here",
    "we prove the theorem by induction and the lemma gives the bound",
    "",
    "click here to win free watches now now now",
    "the gradient of the loss converges and the proof is short",
    "cookie policy terms of service privacy policy contact us",
    "THE PROOF OF THE THEOREM follows from the lemma",
]


def test_b2_log_weights_match_bag_of_ngrams_reference():
    for n_buckets, alpha in [(4096, 1.0), (64, 0.5), (1_000_003, 2.0)]:
        log_w, idx = ex.dsir_select(RAW, TARGET, k=3, n_buckets=n_buckets, alpha=alpha, seed=0)
        ref = _dsir_log_w(RAW, TARGET, n_buckets, alpha)
        assert isinstance(log_w, np.ndarray) and log_w.dtype == np.float64 and log_w.shape == (len(RAW),)
        assert np.allclose(log_w, ref, rtol=1e-10, atol=1e-10), \
            "log_w = sum_j n_x(j) (log p_t(j) - log p_r(j)), counts (not document frequencies), add-alpha smoothing"
    assert log_w[2] == 0.0, "an empty document has log_w = 0"
    assert log_w[1] > log_w[0] and log_w[4] > log_w[3], "on-topic text must outweigh spam"


def test_b2_gumbel_top_k_follows_the_protocol():
    for seed in (0, 1, 7, 12):
        log_w, idx = ex.dsir_select(SHORT, TARGET, k=4, n_buckets=512, seed=seed)
        keys = _dsir_log_w(SHORT, TARGET, 512, 1.0) + np.random.default_rng(seed).gumbel(size=len(SHORT))
        ref = sorted(range(len(SHORT)), key=lambda i: (-keys[i], i))[:4]
        assert isinstance(idx, np.ndarray) and idx.dtype == np.int64 and idx.tolist() == ref, \
            "keys = log_w + default_rng(seed).gumbel(size=n); return the k largest, by decreasing key"
    _, all_idx = ex.dsir_select(RAW, TARGET, k=len(RAW), seed=3)
    assert sorted(all_idx.tolist()) == list(range(len(RAW))), "k = n returns every document once"
    _, none = ex.dsir_select(RAW, TARGET, k=0)
    assert none.shape == (0,) and none.dtype == np.int64


def test_b2_selection_frequencies_are_proportional_to_w():
    log_w, _ = ex.dsir_select(SHORT, TARGET, k=1, n_buckets=512, seed=0)
    w = np.exp(log_w - log_w.max())
    p = w / w.sum()                              # about (0.17, 0.01, 0.30, 0.22, 0.05, 0.02, 0.24)
    counts = np.zeros(len(SHORT))
    n = 3000
    for seed in range(n):
        counts[ex.dsir_select(SHORT, TARGET, k=1, n_buckets=512, seed=seed)[1][0]] += 1
    sd = np.sqrt(p * (1 - p) / n)
    assert np.all(np.abs(counts / n - p) < 4 * sd + 1e-3), \
        f"Gumbel-max must pick document i with probability w_i / sum w: got {counts / n}, want {p}"


def test_b2_smoothing_limits_and_bucket_collisions():
    log_w, _ = ex.dsir_select(RAW, TARGET, k=2, alpha=1e13)
    assert np.all(np.abs(log_w) < 1e-6), "as alpha -> infinity both models become uniform: log_w -> 0"
    log_w1, _ = ex.dsir_select(RAW, TARGET, k=2, n_buckets=1)
    assert np.all(np.abs(log_w1) < 1e-12), "with one bucket every feature collides: p_t = p_r = 1"
    dup = RAW + [RAW[1]]
    lw_dup, _ = ex.dsir_select(dup, TARGET, k=1, seed=5)
    assert lw_dup[1] == lw_dup[-1], "identical documents get identical weights"
    assert np.allclose(lw_dup, _dsir_log_w(dup, TARGET, 4096, 1.0), rtol=1e-10, atol=1e-10), \
        "p_r is estimated from the raw pool itself, duplicates included"


def test_b2_rejects_bad_arguments():
    for bad in [dict(k=-1), dict(k=len(RAW) + 1)]:
        with pytest.raises(ValueError):
            ex.dsir_select(RAW, TARGET, **bad)
    with pytest.raises(ValueError):
        ex.dsir_select(RAW, [], k=1)
    log_w, idx = ex.dsir_select([], TARGET, k=0)
    assert log_w.shape == (0,) and idx.shape == (0,)


# ===========================================================================
# B3 unigram_lattice (20 points)
# ===========================================================================
def _segmentations(text, vocab):
    if not text:
        yield []
        return
    for j in range(1, len(text) + 1):
        if text[:j] in vocab:
            for rest in _segmentations(text[j:], vocab):
                yield [text[:j]] + rest


def _brute(text, logp):
    segs = list(_segmentations(text, logp))
    scores = np.array([sum(logp[p] for p in s) for s in segs])
    return segs, scores


VOCAB = {"a": math.log(0.2), "b": math.log(0.15), "c": math.log(0.1), "ab": math.log(0.2),
         "bc": math.log(0.1), "abc": math.log(0.05), "ca": math.log(0.1), "cab": math.log(0.1)}


def test_b3_log_z_and_viterbi_match_enumeration():
    for text in ["abc", "abcab", "cabca", "ababcabc", "a"]:
        out = ex.unigram_lattice(text, VOCAB)
        segs, scores = _brute(text, VOCAB)
        lz = float(np.logaddexp.reduce(scores))
        assert isinstance(out["log_z"], float) and math.isclose(out["log_z"], lz, rel_tol=1e-12, abs_tol=1e-12), \
            f"log_z of {text!r}: log of the SUM over all {len(segs)} segmentations"
        assert math.isclose(out["viterbi"], scores.max(), rel_tol=1e-12), f"viterbi of {text!r} is the MAX"
        n2 = math.log(2) * len(text)
        assert math.isclose(out["bpc_marginal"], -lz / n2, rel_tol=1e-12)
        assert math.isclose(out["bpc_viterbi"], -scores.max() / n2, rel_tol=1e-12)
        assert out["bpc_marginal"] <= out["bpc_viterbi"] + 1e-12
        assert out["samples"] == []


def _ffbs_reference(text, logp, n_samples, seed):
    n = len(text)
    a = [-math.inf] * (n + 1)
    a[0] = 0.0
    cands = [[] for _ in range(n + 1)]
    for j in range(1, n + 1):
        for i in range(j):
            if text[i:j] in logp and a[i] > -math.inf:
                cands[j].append((i, logp[text[i:j]]))
        if cands[j]:
            a[j] = float(np.logaddexp.reduce([a[i] + lp for i, lp in cands[j]]))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_samples):
        j, pieces = n, []
        while j > 0:
            u, acc, pick = rng.random(), 0.0, cands[j][-1][0]
            for i, lp in cands[j]:
                acc += math.exp(a[i] + lp - a[j])
                if acc > u:
                    pick = i
                    break
            pieces.append(text[pick:j])
            j = pick
        out.append(pieces[::-1])
    return out


def test_b3_samples_follow_the_rng_protocol():
    for text, seed in [("abcab", 0), ("ababcabc", 3), ("cabca", 11)]:
        out = ex.unigram_lattice(text, VOCAB, n_samples=25, seed=seed)
        assert out["samples"] == _ffbs_reference(text, VOCAB, 25, seed), \
            "backward sampling from j = len(text): candidates by increasing start i, one u = rng.random() per step"
        assert all("".join(s) == text and all(p in VOCAB for p in s) for s in out["samples"])


def test_b3_sample_frequencies_match_the_exact_posterior():
    text = "ababcab"
    segs, scores = _brute(text, VOCAB)
    post = np.exp(scores - np.logaddexp.reduce(scores))
    n = 4000
    counts = Counter(tuple(s) for s in ex.unigram_lattice(text, VOCAB, n_samples=n, seed=2)["samples"])
    assert set(counts) <= {tuple(s) for s in segs}, "every sample must be a valid segmentation"
    for seg, p in zip(segs, post):
        f = counts.get(tuple(seg), 0) / n
        assert abs(f - p) < 4 * math.sqrt(p * (1 - p) / n) + 2e-3, \
            f"P({'|'.join(seg)} | text) = {p:.4f}, sampled {f:.4f}: sample from alpha(i) p(piece) / alpha(j)"


def test_b3_long_text_stays_in_log_space():
    n = 3000
    logp = {"a": math.log(0.3), "aa": math.log(0.2), "aaa": math.log(0.05)}
    z = [0.0, logp["a"], np.logaddexp(2 * logp["a"], logp["aa"])]   # Z_j = p1 Z_{j-1} + p2 Z_{j-2} + p3 Z_{j-3}
    for j in range(3, n + 1):
        z.append(np.logaddexp.reduce([z[j - 1] + logp["a"], z[j - 2] + logp["aa"], z[j - 3] + logp["aaa"]]))
    out = ex.unigram_lattice("a" * n, logp, n_samples=3, seed=1)
    assert math.isfinite(out["log_z"]) and math.isclose(out["log_z"], z[n], rel_tol=1e-10), \
        "Z is about 1e-478 here, far below float64's 1e-308: use log-sum-exp, never exp"
    best = max(n * logp["a"], (n // 2) * logp["aa"], (n // 3) * logp["aaa"])   # 3000 is divisible by 2 and 3
    assert math.isclose(out["viterbi"], best, rel_tol=1e-12)
    assert all("".join(s) == "a" * n for s in out["samples"])


def test_b3_rejects_empty_and_unsegmentable_text():
    with pytest.raises(ValueError):
        ex.unigram_lattice("", VOCAB)
    with pytest.raises(ValueError):
        ex.unigram_lattice("abd", VOCAB)          # no piece contains "d"
    with pytest.raises(ValueError):
        ex.unigram_lattice("b", {"a": 0.0, "ab": 0.0})
    out = ex.unigram_lattice("c", {"c": -1.5}, n_samples=2)
    assert out["log_z"] == -1.5 and out["viterbi"] == -1.5 and out["samples"] == [["c"], ["c"]]


# ===========================================================================
# B4 flash_decode (22 points)
# ===========================================================================
def _decode_reference(q, k, v, lens):
    """SDPA with K and V expanded to H heads and a key mask; float64."""
    B, H, d = q.shape
    g = H // k.shape[1]
    kk, vv = k.double().repeat_interleave(g, 1), v.double().repeat_interleave(g, 1)
    mask = (torch.arange(k.shape[2])[None, :] < lens[:, None])[:, None, None, :]
    kk = torch.where(mask.transpose(-1, -2), kk, 0.0)
    vv = torch.where(mask.transpose(-1, -2), vv, 0.0)
    out = F.scaled_dot_product_attention(q.double()[:, :, None], kk, vv, attn_mask=mask)[:, :, 0]
    s = torch.where(mask[:, :, 0], (q.double()[:, :, None] * kk).sum(-1) / math.sqrt(d), -math.inf)
    return out, torch.logsumexp(s, -1)


def _decode_case(seed, B=4, H=6, Hkv=2, S=13, d=8, dv=5, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, d, generator=g, dtype=dtype)
    k = torch.randn(B, Hkv, S, d, generator=g, dtype=dtype)
    v = torch.randn(B, Hkv, S, dv, generator=g, dtype=dtype)
    return q, k, v


def test_b4_matches_sdpa_with_grouped_heads():
    q, k, v = _decode_case(0)
    lens = torch.tensor([13, 1, 7, 10])
    out, lse = ex.flash_decode(q, k, v, lens, n_splits=3)
    ref, ref_lse = _decode_reference(q, k, v, lens)
    assert out.shape == (4, 6, 5) and lse.shape == (4, 6) and out.dtype == lse.dtype == torch.float64
    assert _close(out, ref), \
        "query head h reads KV head h // (H // H_kv) (repeat_interleave), scale 1/sqrt(d), keys < cache_lens only"
    assert _close(lse, ref_lse), "lse = logsumexp of the scaled valid scores"


def test_b4_same_answer_for_any_number_of_splits():
    q, k, v = _decode_case(1, S=17)
    lens = torch.tensor([17, 16, 9, 2])
    ref, ref_lse = _decode_reference(q, k, v, lens)
    for n_splits in [1, 2, 4, 5, 17, 40]:        # 40 > S_max: most chunks are empty
        out, lse = ex.flash_decode(q, k, v, lens, n_splits)
        assert _close(out, ref) and _close(lse, ref_lse), \
            f"n_splits = {n_splits}: merging partial results must be exact, and empty chunks the identity"


def test_b4_ignores_nan_garbage_beyond_the_cache_length():
    q, k, v = _decode_case(2)
    lens = torch.tensor([3, 13, 6, 8])
    ref, ref_lse = _decode_reference(q, k, v, lens)
    k, v = k.clone(), v.clone()
    for b, n in enumerate(lens.tolist()):
        k[b, :, n:] = float("nan")
        v[b, :, n:] = float("inf")
    out, lse = ex.flash_decode(q, k, v, lens, n_splits=4)
    assert torch.isfinite(out).all() and _close(out, ref), \
        "select with torch.where: probability 0 times a nan or inf value is still nan"
    assert _close(lse, ref_lse)


def test_b4_empty_and_single_position_sequences():
    q, k, v = _decode_case(3, B=3, H=4, Hkv=4)    # H_kv = H: plain multi-head attention
    lens = torch.tensor([0, 1, 5])
    out, lse = ex.flash_decode(q, k, v, lens, n_splits=2)
    assert torch.all(out[0] == 0) and torch.all(torch.isneginf(lse[0])), "no valid key: out = 0, lse = -inf, no nan"
    assert _close(out[1], v[1, :, 0]), "one key: the output is its value"
    assert _close(lse[1], (q[1] * k[1, :, 0]).sum(-1) / math.sqrt(8))
    ref, _ = _decode_reference(q[2:], k[2:], v[2:], lens[2:])
    assert _close(out[2:], ref)


def test_b4_float32_large_scores_and_mqa():
    q, k, v = _decode_case(4, H=8, Hkv=1, dtype=torch.float32)   # H_kv = 1: multi-query attention
    q = q * 3e3                                                    # scores of order 1e4
    lens = torch.tensor([13, 4, 9, 12])
    out, lse = ex.flash_decode(q, k, v, lens, n_splits=3)
    ref, ref_lse = _decode_reference(q, k, v, lens)
    assert out.dtype == lse.dtype == torch.float32 and torch.isfinite(out).all()
    assert _close(out.double(), ref, atol=1e-4, rtol=1e-5) and _close(lse.double(), ref_lse, atol=0, rtol=1e-5), \
        "subtract each chunk's max before exp"
    q6, k4, v4 = _decode_case(5, H=6, Hkv=4)
    with pytest.raises(ValueError):
        ex.flash_decode(q6, k4, v4, lens, 2)      # 6 query heads can't share 4 KV heads evenly
    with pytest.raises(ValueError):
        ex.flash_decode(q, k, v, lens, 0)


# ===========================================================================
# B5 zero1_adamw_step (26 points)
# ===========================================================================
SHAPES = [(3, 4), (5,), (2, 3)]                  # P = 23 elements: not a multiple of 3


def _zero_problem(seed, n_ranks, steps, dtype=torch.float64, tokens=None):
    g = torch.Generator().manual_seed(seed)
    params = [torch.randn(s, generator=g, dtype=dtype) for s in SHAPES]
    grads, toks = [], []
    for _ in range(steps):
        t = tokens or [int(x) for x in torch.randint(1, 50, (n_ranks,), generator=g)]
        grads.append([[torch.randn(s, generator=g, dtype=dtype) * 3 * tr for s in SHAPES] for tr in t])
        toks.append(t)
    return params, grads, toks


def _torch_reference(params, grads, toks, lr, betas, eps, wd, max_norm):
    ps = [torch.nn.Parameter(p.clone()) for p in params]
    opt = torch.optim.AdamW(ps, lr=lr, betas=betas, eps=eps, weight_decay=wd)
    norms = []
    for rank_grads, t in zip(grads, toks):
        for i, p in enumerate(ps):
            p.grad = sum(rg[i] for rg in rank_grads) / sum(t)       # token-weighted mean
        norms.append(float(torch.nn.utils.clip_grad_norm_(ps, max_norm)))
        opt.step()
    return [p.detach() for p in ps], norms


def _run_zero(params, grads, toks, **kw):
    states, norms = None, []
    for rank_grads, t in zip(grads, toks):
        params, states, norm = ex.zero1_adamw_step(params, rank_grads, t, states, **kw)
        norms.append(norm)
    return params, states, norms


HYPER = dict(lr=0.05, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, max_norm=1.0)


def test_b5_matches_torch_adamw_with_clipping_over_three_steps():
    params, grads, toks = _zero_problem(0, n_ranks=3, steps=3)
    out, states, norms = _run_zero(params, grads, toks, **HYPER)
    ref, ref_norms = _torch_reference(params, grads, toks, 0.05, (0.9, 0.95), 1e-8, 0.1, 1.0)
    assert [o.shape for o in out] == [torch.Size(s) for s in SHAPES] and out[0].dtype == torch.float64
    assert np.allclose(norms, ref_norms, rtol=1e-12), "total_norm: the global norm before clipping"
    assert max(ref_norms) > 1.0, "(this case clips)"
    for o, r in zip(out, ref):
        assert _close(o, r), \
            "params differ from torch.optim.AdamW + clip_grad_norm_ on the token-weighted mean gradient"


def test_b5_each_rank_holds_only_its_shard():
    params, grads, toks = _zero_problem(1, n_ranks=3, steps=2)
    p0 = [p.clone() for p in params]
    g0 = [[t.clone() for t in rg] for rg in grads[0]]
    new, states, _ = ex.zero1_adamw_step(params, grads[0], toks[0], None, **HYPER)
    assert all(torch.equal(a, b) for a, b in zip(params, p0)), "don't modify params"
    assert all(torch.equal(a, b) for ra, rb in zip(grads[0], g0) for a, b in zip(ra, rb)), "don't modify grads"
    assert len(states) == 3 and all(st["step"] == 1 for st in states)
    assert all(st["exp_avg"].shape == (8,) and st["exp_avg_sq"].shape == (8,) for st in states), \
        "s = ceil(23 / 3) = 8 elements per rank: ZeRO-1 shards the optimizer state"
    _, states2, _ = ex.zero1_adamw_step(new, grads[1], toks[1], states, **HYPER)
    assert all(st["step"] == 2 for st in states2) and states[0]["step"] == 1, "return new state dicts"


def test_b5_token_weighted_not_mean_of_means():
    tokens = [1, 10, 100]                        # very unequal ranks
    params, grads, toks = _zero_problem(2, n_ranks=3, steps=2, tokens=tokens)
    kw = dict(HYPER, max_norm=math.inf)
    out, _, _ = _run_zero(params, grads, toks, **kw)
    ref, _ = _torch_reference(params, grads, toks, 0.05, (0.9, 0.95), 1e-8, 0.1, math.inf)
    assert all(_close(o, r) for o, r in zip(out, ref)), \
        "g = (sum of the ranks' summed-loss gradients) / (total tokens)"
    mom = [[[t / tr * sum(tokens) / len(tokens) for t in rg] for rg, tr in zip(step, tokens)] for step in grads]
    wrong, _ = _torch_reference(params, mom, toks, 0.05, (0.9, 0.95), 1e-8, 0.1, math.inf)
    assert not all(_close(o, w, atol=1e-6, rtol=1e-6) for o, w in zip(out, wrong))


def test_b5_any_number_of_ranks_gives_the_same_step():
    params, grads3, toks3 = _zero_problem(3, n_ranks=1, steps=2)
    ref, _ = _torch_reference(params, grads3, toks3, 0.05, (0.9, 0.95), 1e-8, 0.1, 1.0)
    for n in [1, 2, 4, 7, 30]:                   # n = 30 > P = 23: some ranks own only padding
        grads, toks = [], []
        for rank_grads, t in zip(grads3, toks3):
            # split one rank's summed gradient and tokens into n ranks that add up to the same totals
            frac = torch.linspace(1, 2, n, dtype=torch.float64)
            frac = frac / frac.sum()
            grads.append([[g * f for g in rank_grads[0]] for f in frac])
            toks.append([t[0]] + [0] * (n - 1) if n > 1 else t)
        out, states, _ = _run_zero(params, grads, toks, **HYPER)
        assert len(states) == n and all(st["exp_avg"].numel() == -(-23 // n) for st in states)
        assert all(_close(o, r) for o, r in zip(out, ref)), \
            f"world size {n}: pad to n * ceil(P / n), and the padding must not change the norm or the update"


def test_b5_float32_no_clip_and_errors():
    params, grads, toks = _zero_problem(4, n_ranks=2, steps=2, dtype=torch.float32)
    kw = dict(lr=1e-2, betas=(0.8, 0.99), eps=1e-6, weight_decay=0.5, max_norm=1e9)
    out, _, norms = _run_zero(params, grads, toks, **kw)
    ref, ref_norms = _torch_reference(params, grads, toks, 1e-2, (0.8, 0.99), 1e-6, 0.5, 1e9)
    assert out[0].dtype == torch.float32
    assert np.allclose(norms, ref_norms, rtol=1e-5)
    assert all(_close(o, r, atol=1e-6, rtol=1e-5) for o, r in zip(out, ref)), \
        "no clipping when the norm is below max_norm; decoupled weight decay theta *= 1 - lr * wd"
    with pytest.raises(ValueError):
        ex.zero1_adamw_step(params, grads[0], [0, 0], None, **kw)


if __name__ == "__main__":
    tally = {k: [0, 0] for k in POINTS}

    class _Tally:
        def pytest_runtest_logreport(self, report):
            key = report.nodeid.split("::")[-1].split("_")[1]           # test_b3_... -> b3
            if key in tally and (report.when == "call" or (report.when == "setup" and report.outcome != "passed")):
                tally[key][1] += 1                                     # one count per test
                tally[key][0] += report.outcome == "passed"

    pytest.main([__file__, "-q", "-p", "no:cacheprovider"], plugins=[_Tally()])
    total = 0.0
    print(f"\n{'problem':<8} {'tests':>7} {'points':>8}")
    for key, pts in POINTS.items():
        passed, ran = tally[key]
        score = pts * passed / ran if ran else 0.0
        total += score
        print(f"{key.upper():<8} {passed:>3}/{ran:<3} {score:>5.1f}/{pts}")
    print(f"Part B: {total:.1f}/100  {'PASS' if total >= 80 else 'FAIL'} (pass mark 80)")
