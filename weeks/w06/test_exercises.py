"""Tests for Week 6: run `pytest weeks/w06 -q`, or one exercise with `-k <name>`.

References used: closed-form values you can check by hand, brute-force loops,
an independent numerical optimizer (bisection) for the SGNS optimum, heapq for
the optimal Huffman cost, and PyTorch's nn.LSTMCell, nn.RNN and autograd in
float64. Every test fails against the blank stubs and the buggy debug files;
see `python check.py --verify weeks/w06`.
"""
import copy
import heapq
import math
import sys
import warnings
from collections import Counter

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mlgrade import load

ex = load(__file__)
dbg_sgns = load(__file__, "debug_sgns")
dbg_rnn = load(__file__, "debug_charrnn")


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _log_sigmoid(x):
    return -np.logaddexp(0.0, -x)


def _python_lines(fn, *args, **kwargs) -> int:
    """How many Python lines fn executes in its own source file (a loop over N items runs O(N))."""
    target, count = fn.__code__.co_filename, 0

    def local(frame, event, arg):
        nonlocal count
        if event == "line":
            count += 1
        return local

    def tracer(frame, event, arg):
        return local if frame.f_code.co_filename == target else None

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        fn(*args, **kwargs)
    finally:
        sys.settrace(old)
    return count


# ---------------------------------------------------------------------------
# Exercise 1: sppmi
# ---------------------------------------------------------------------------
def test_sppmi_hand_example():
    counts = np.array([[2.0, 0.0], [1.0, 1.0]])
    # #(w) = (2, 2), P(c) = (3/4, 1/4); PMI(0,0) = log(2 / (2 * 3/4)), PMI(1,1) = log(1 / (2 * 1/4)).
    expected = np.array([[math.log(4 / 3), 0.0], [0.0, math.log(2.0)]])
    S = ex.sppmi(counts)
    assert S.shape == (2, 2)
    assert np.allclose(S, expected, atol=1e-12), "PMI(1,0) = log(2/3) < 0 must be clipped to 0"


def test_sppmi_zero_counts_are_zero_without_warnings():
    rng = _rng(1)
    counts = rng.poisson(0.7, size=(12, 9)).astype(float)
    counts[3] = 0.0          # a word that never occurs
    counts[:, 5] = 0.0       # a context that never occurs
    with warnings.catch_warnings():
        warnings.simplefilter("error")   # log(0) or 0/0 would raise here
        S = ex.sppmi(counts, k=2.0, alpha=0.75)
    assert np.all(np.isfinite(S)) and np.all(S >= 0)
    assert np.all(S[counts == 0] == 0.0), "unobserved (w, c) pairs have PMI = -inf: SPPMI is 0"


def test_sppmi_shift_subtracts_log_k_before_clipping():
    counts = _rng(2).poisson(2.0, size=(10, 10)).astype(float)
    S1, S5 = ex.sppmi(counts, k=1.0), ex.sppmi(counts, k=5.0)
    assert np.allclose(S5, np.maximum(S1 - math.log(5.0), 0.0), atol=1e-12)


def test_sppmi_alpha_one_is_textbook_pmi_and_smoothing_lowers_rare_contexts():
    counts = np.array([[50.0, 5.0, 1.0], [30.0, 2.0, 1.0], [20.0, 1.0, 1.0]])
    D = counts.sum()
    pmi = np.log((counts / D) / (counts.sum(1, keepdims=True) / D * counts.sum(0, keepdims=True) / D))
    assert np.allclose(ex.sppmi(counts, alpha=1.0), np.maximum(pmi, 0.0), atol=1e-12)
    raw, smooth = ex.sppmi(counts, alpha=1.0), ex.sppmi(counts, alpha=0.75)
    positive = raw[:, 2] > 0                  # rows 1 and 2; row 0 is clipped to 0 either way
    assert positive.sum() == 2 and np.all(smooth[positive, 2] < raw[positive, 2]), (
        "alpha < 1 gives rare contexts more probability mass, which lowers their PMI"
    )


@pytest.mark.parametrize("alpha", [1.0, 0.75])
def test_sppmi_is_the_sgns_optimum(alpha):
    """Levy and Goldberg 2014: the SGNS objective per (w, c) cell,
    #(w,c) log s(x) + k #(w) P_alpha(c) log s(-x), peaks at x = PMI_alpha(w, c) - log k."""
    k = 2.0
    counts = _rng(3).poisson(2.0, size=(10, 12)).astype(float) + 1.0
    counts[np.arange(10), np.arange(10)] += 60.0    # strong associations, so PMI - log k > 0 there
    row = counts.sum(1, keepdims=True)
    col = counts.sum(0, keepdims=True)
    p_ctx = col**alpha / np.sum(col**alpha)
    neg = k * row * p_ctx
    lo, hi = np.full(counts.shape, -50.0), np.full(counts.shape, 50.0)
    for _ in range(200):     # bisection on the derivative, which decreases in x
        mid = (lo + hi) / 2
        s = 1 / (1 + np.exp(-mid))
        grad = counts * (1 - s) - neg * s
        lo, hi = np.where(grad > 0, mid, lo), np.where(grad > 0, hi, mid)
    x_star = (lo + hi) / 2
    assert (x_star > 0.5).sum() >= 10 and (x_star < 0).sum() >= 10, "the test needs both kinds of cell"
    assert np.allclose(ex.sppmi(counts, k=k, alpha=alpha), np.maximum(x_star, 0.0), atol=1e-8)


# ---------------------------------------------------------------------------
# Exercise 2: word2vec_tables
# ---------------------------------------------------------------------------
def test_word2vec_tables_eq5_keep_probabilities():
    counts = np.array([1_000_000, 10_000, 100, 1])
    keep, _ = ex.word2vec_tables(counts, t=1e-5)
    f = counts / counts.sum()
    assert keep.shape == (4,) and keep.dtype == np.float64
    assert np.allclose(keep, np.minimum(1.0, np.sqrt(1e-5 / f)), rtol=1e-12)
    assert abs(keep[0] - 0.003178) < 1e-5, "eq. 5: P(discard) = 1 - sqrt(t / f), so keep = sqrt(t / f)"


def test_word2vec_tables_rare_words_kept_and_ranking_preserved():
    counts = np.sort(_rng(4).integers(1, 10_000, size=200))
    keep, _ = ex.word2vec_tables(counts, t=1e-3)
    f = counts / counts.sum()
    assert np.all(keep[f <= 1e-3] == 1.0), "words rarer than t are never discarded"
    kept = counts * keep                      # expected surviving count, sqrt(t f) * total for frequent words
    assert np.all(np.diff(kept) >= -1e-9), "subsampling must preserve the frequency ranking"


def test_word2vec_tables_noise_is_unigram_to_the_three_quarters():
    counts = np.array([900.0, 90.0, 9.0, 1.0])
    _, noise = ex.word2vec_tables(counts)
    assert np.isclose(noise.sum(), 1.0)
    assert np.allclose(noise, counts**0.75 / np.sum(counts**0.75), rtol=1e-12)
    assert noise[3] / noise[0] > counts[3] / counts[0], "the 3/4 power up-weights rare words"
    _, uni = ex.word2vec_tables(counts, power=1.0)
    _, flat = ex.word2vec_tables(counts, power=0.0)
    assert np.allclose(uni, counts / counts.sum()) and np.allclose(flat, 0.25)


def test_word2vec_tables_zero_count_words():
    counts = np.array([5.0, 0.0, 3.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        keep, noise = ex.word2vec_tables(counts, t=1e-2, power=0.0)
    assert keep[1] == 1.0 and noise[1] == 0.0, "a word that never occurs is never sampled as a negative"
    assert np.allclose(noise, [0.5, 0.0, 0.5])


# ---------------------------------------------------------------------------
# Exercise 3: skipgram_pairs
# ---------------------------------------------------------------------------
def _brute_pairs(ids, window, radii=None):
    out = []
    for i in range(len(ids)):
        r = window if radii is None else radii[i]
        for j in range(len(ids)):
            if 1 <= abs(i - j) <= r:
                out.append((ids[i], ids[j]))
    return out


def test_skipgram_pairs_hand_example():
    c, x = ex.skipgram_pairs(np.array([10, 11, 12, 13]), window=1)
    assert list(zip(c.tolist(), x.tolist())) == [
        (10, 11), (11, 10), (11, 12), (12, 11), (12, 13), (13, 12)
    ], "order: by center position, then context position left to right"


def test_skipgram_pairs_dynamic_window_matches_brute_force():
    rng = _rng(5)
    ids = rng.integers(0, 30, size=50)
    radii = rng.integers(1, 5, size=50)
    c, x = ex.skipgram_pairs(ids, window=4, radii=radii)
    assert c.dtype == np.int64 and x.dtype == np.int64
    assert list(zip(c.tolist(), x.tolist())) == _brute_pairs(ids.tolist(), 4, radii.tolist())


def test_skipgram_pairs_count_and_symmetry():
    rng = _rng(6)
    n, w = 37, 3
    ids = rng.integers(0, 8, size=n)
    c, x = ex.skipgram_pairs(ids, window=w)
    assert len(c) == sum(min(w, i) + min(w, n - 1 - i) for i in range(n)), "edges get fewer contexts"
    assert Counter(zip(c.tolist(), x.tolist())) == Counter(zip(x.tolist(), c.tolist())), (
        "with a fixed window every pair (a, b) also appears as (b, a)"
    )


def test_skipgram_pairs_radius_one_everywhere_is_window_one():
    ids = _rng(7).integers(0, 100, size=25)
    c1, x1 = ex.skipgram_pairs(ids, window=5, radii=np.ones(25, dtype=int))
    c2, x2 = ex.skipgram_pairs(ids, window=1)
    assert np.array_equal(c1, c2) and np.array_equal(x1, x2)


def test_skipgram_pairs_short_streams_are_empty():
    for ids in (np.array([7]), np.array([], dtype=np.int64)):
        c, x = ex.skipgram_pairs(ids, window=3)
        assert c.shape == (0,) and x.shape == (0,) and c.dtype == np.int64


def test_skipgram_pairs_has_no_python_loop_over_positions():
    rng = _rng(41)
    short, long = rng.integers(0, 50, size=100), rng.integers(0, 50, size=3000)
    n_short = _python_lines(ex.skipgram_pairs, short, 3, rng.integers(1, 4, size=100))
    n_long = _python_lines(ex.skipgram_pairs, long, 3, rng.integers(1, 4, size=3000))
    assert n_long <= n_short + 10, (
        f"{n_short} Python lines for 100 tokens but {n_long} for 3,000: loop over the 2 * window "
        "offsets, never over positions (text8 has 17M of them)"
    )


# ---------------------------------------------------------------------------
# Exercise 4: sgns_loss
# ---------------------------------------------------------------------------
def test_sgns_loss_hand_example():
    v = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    u_pos = torch.tensor([[2.0, 0.0]], dtype=torch.float64)
    u_neg = torch.tensor([[[1.0, 0.0], [0.0, 3.0]]], dtype=torch.float64)   # scores 1 and 0
    expected = -(_log_sigmoid(2.0) + _log_sigmoid(-1.0) + _log_sigmoid(0.0))
    loss = ex.sgns_loss(v, u_pos, u_neg)
    assert loss.dim() == 0
    assert abs(loss.item() - expected) < 1e-12, "negatives enter as log sigma(-u_k . v)"


def test_sgns_loss_matches_formula_batched():
    g = torch.Generator().manual_seed(8)
    B, k, d = 7, 4, 5
    v = torch.randn(B, d, generator=g, dtype=torch.float64)
    u = torch.randn(B, d, generator=g, dtype=torch.float64)
    n = torch.randn(B, k, d, generator=g, dtype=torch.float64)
    vv, uu, nn_ = v.numpy(), u.numpy(), n.numpy()
    per = _log_sigmoid((uu * vv).sum(1)) + _log_sigmoid(-np.einsum("bkd,bd->bk", nn_, vv)).sum(1)
    assert np.isclose(ex.sgns_loss(v, u, n).item(), -per.mean(), atol=1e-12), "average over the batch"
    logits = torch.cat([(u * v).sum(1, keepdim=True), torch.einsum("bkd,bd->bk", n, v)], dim=1)
    labels = torch.cat([torch.ones(B, 1), torch.zeros(B, k)], dim=1).double()
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="sum") / B
    assert torch.isclose(ex.sgns_loss(v, u, n), bce), "SGNS = logistic regression: true pair vs k noise words"


def test_sgns_loss_is_stable_in_float32():
    B, k, d = 3, 5, 4
    v = torch.ones(B, d, requires_grad=True)
    u_pos = torch.full((B, d), -50.0)        # score -200 for the true pair
    u_neg = torch.full((B, k, d), 50.0)      # score +200 for every negative
    loss = ex.sgns_loss(v, u_pos, u_neg)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss) and abs(loss.item() - 200.0 * (1 + k)) < 1e-2, (
        "log(sigmoid(-200)) is log(0) = -inf in float32: use F.logsigmoid"
    )
    loss.backward()
    assert torch.all(torch.isfinite(v.grad))


def test_sgns_loss_gradient_matches_closed_form():
    g = torch.Generator().manual_seed(9)
    B, k, d = 4, 3, 6
    v = torch.randn(B, d, generator=g, dtype=torch.float64, requires_grad=True)
    u = torch.randn(B, d, generator=g, dtype=torch.float64, requires_grad=True)
    n = torch.randn(B, k, d, generator=g, dtype=torch.float64, requires_grad=True)
    ex.sgns_loss(v, u, n).backward()
    with torch.no_grad():
        sp = torch.sigmoid((u * v).sum(1, keepdim=True))           # (B, 1)
        sn = torch.sigmoid(torch.einsum("bkd,bd->bk", n, v))       # (B, k)
        gv = (-(1 - sp) * u + torch.einsum("bk,bkd->bd", sn, n)) / B
        gu = -(1 - sp) * v / B
        gn = sn[..., None] * v[:, None, :] / B
    assert torch.allclose(v.grad, gv) and torch.allclose(u.grad, gu) and torch.allclose(n.grad, gn), (
        "dL/dv = [-(1 - s(u.v)) u + sum_k s(u_k.v) u_k] / B"
    )


def test_sgns_loss_has_no_python_loop_over_the_batch():
    g = torch.Generator().manual_seed(42)
    sizes = {}
    for B in (4, 400):
        v, u, n = torch.randn(B, 8, generator=g), torch.randn(B, 8, generator=g), torch.randn(B, 5, 8, generator=g)
        sizes[B] = _python_lines(ex.sgns_loss, v, u, n)
    assert sizes[400] <= sizes[4] + 5, f"Python lines grow with the batch ({sizes}): use batched ops, not a loop"


# ---------------------------------------------------------------------------
# Exercise 5: analogy
# ---------------------------------------------------------------------------
def _toy_analogy_space():
    # 0 man, 1 woman, 2 king, 3 queen, 4 apple
    return np.array([[1, 0, 0], [0, 1, 0], [1, 0, 1], [0, 1, 1], [0, 0, 1]], dtype=float)


def _brute_analogy(E, a, b, c, method, eps=1e-3):
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    out = []
    for qa, qb, qc in zip(a, b, c):
        best, arg = -np.inf, -1
        target = En[qb] - En[qa] + En[qc]
        for w in range(len(E)):
            if w in (qa, qb, qc):
                continue
            if method == "add":
                s = En[w] @ target / np.linalg.norm(target)
            else:
                cos = lambda i: (En[w] @ En[i] + 1) / 2
                s = cos(qb) * cos(qc) / (cos(qa) + eps)
            if s > best:
                best, arg = s, w
        out.append(arg)
    return np.array(out)


@pytest.mark.parametrize("method", ["add", "mul"])
def test_analogy_hand_example(method):
    pred = ex.analogy(_toy_analogy_space(), np.array([0]), np.array([2]), np.array([1]), method=method)
    assert pred.tolist() == [3], "man : king :: woman : queen"


def test_analogy_never_returns_a_query_word():
    E = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.02], [-0.3, 1.0], [0.5, -1.0]])
    # b - a + c = (0.0, 1.02) points almost exactly at b (row 1): without exclusion b wins.
    assert ex.analogy(E, np.array([0]), np.array([1]), np.array([2])).tolist() == [3]
    rng = _rng(10)
    E = rng.normal(size=(40, 5))
    q = np.array([rng.choice(40, 3, replace=False) for _ in range(30)])
    for method in ("add", "mul"):
        pred = ex.analogy(E, q[:, 0], q[:, 1], q[:, 2], method=method)
        assert not np.any(pred[:, None] == q), "the three question words are excluded from the search"


@pytest.mark.parametrize("method, eps", [("add", 1e-3), ("mul", 1e-3), ("mul", 0.5)])
def test_analogy_matches_brute_force(method, eps):
    rng = _rng(11)
    E = rng.normal(size=(30, 6))
    q = np.array([rng.choice(30, 3, replace=False) for _ in range(25)])
    pred = ex.analogy(E, q[:, 0], q[:, 1], q[:, 2], method=method, eps=eps)
    assert pred.shape == (25,)
    assert np.array_equal(pred, _brute_analogy(E, q[:, 0], q[:, 1], q[:, 2], method, eps)), (
        "3CosMul is s(d, b) s(d, c) / (s(d, a) + eps) with s = (cos + 1) / 2: eps is added after the shift"
    )


def test_analogy_excluded_words_lose_even_when_every_score_is_negative():
    # Unit a, b, c, so b - a + c = (-1, 1, 1): every real candidate has a 3CosAdd score below 0.
    E = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.2, 0.1], [1.0, -0.5, 0.0]])
    pred = ex.analogy(E, np.array([0]), np.array([1]), np.array([2]), method="add")
    assert pred.tolist() == [3], "mask the question words with -inf, not 0: here a masked 0 beats every candidate"


def test_analogy_has_no_python_loop_over_queries():
    rng = _rng(43)
    E = rng.normal(size=(60, 5))
    sizes = {}
    for Q in (3, 300):
        q = np.array([rng.choice(60, 3, replace=False) for _ in range(Q)])
        sizes[Q] = sum(_python_lines(ex.analogy, E, q[:, 0], q[:, 1], q[:, 2], method=m) for m in ("add", "mul"))
    assert sizes[300] <= sizes[3] + 10, f"Python lines grow with the number of queries ({sizes}): use (Q, V) matmuls"


def test_analogy_3cosmul_uses_eps_for_antipodal_words():
    # a = e1. Word 3 is exactly -a, so s(cos(3, a)) = 0: without eps its score is x / 0 = inf.
    E = np.array([[1.0, 0.0, 0.0], [0.99, 0.141, 0.0], [0.99, 0.0, 0.141],
                  [-1.0, 0.0, 0.0], [0.0, 0.707, 0.707]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pred = ex.analogy(E, np.array([0]), np.array([1]), np.array([2]), method="mul")
    assert pred.tolist() == [4], "3CosMul divides by s(cos(d, a)) + eps, never by 0"


def test_analogy_ignores_vector_lengths():
    rng = _rng(12)
    E = rng.normal(size=(30, 6))
    q = np.array([rng.choice(30, 3, replace=False) for _ in range(25)])
    scaled = E * rng.uniform(0.1, 10.0, size=(30, 1))
    for method in ("add", "mul"):
        p1 = ex.analogy(E, q[:, 0], q[:, 1], q[:, 2], method=method)
        p2 = ex.analogy(scaled, q[:, 0], q[:, 1], q[:, 2], method=method)
        assert np.array_equal(p1, p2), "cosine similarity: normalize the rows first"


# ---------------------------------------------------------------------------
# Exercise 6: huffman_codes and hs_log_probs
# ---------------------------------------------------------------------------
def _optimal_huffman_cost(counts):
    heap = [int(c) for c in counts]
    heapq.heapify(heap)
    cost = 0
    while len(heap) > 1:
        a, b = heapq.heappop(heap), heapq.heappop(heap)
        cost += a + b
        heapq.heappush(heap, a + b)
    return cost


def test_huffman_codes_are_a_valid_tree():
    counts = _rng(13).integers(1, 1000, size=50)
    V = len(counts)
    codes, points = ex.huffman_codes(counts)
    assert len(codes) == len(points) == V
    strings = ["".join(map(str, cw)) for cw in codes]
    assert len(set(strings)) == V
    for s1 in strings:
        for s2 in strings:
            assert s1 == s2 or not s2.startswith(s1), "codes must be prefix-free"
    node_of_prefix = {}
    for cw, pw in zip(codes, points):
        assert len(cw) == len(pw) >= 1 and pw[0] == V - 2, "every path starts at the root, node V - 2"
        for j in range(len(cw)):
            key = tuple(cw[:j])
            assert node_of_prefix.setdefault(key, pw[j]) == pw[j], "one inner node per code prefix"
    assert sorted(node_of_prefix.values()) == list(range(V - 1)), "the V - 1 inner nodes are 0..V-2"


def test_huffman_codes_have_optimal_expected_length():
    counts = _rng(14).integers(1, 5000, size=64)
    codes, _ = ex.huffman_codes(counts)
    cost = sum(int(c) * len(cw) for c, cw in zip(counts, codes))
    assert cost == _optimal_huffman_cost(counts), "sum_w count(w) * len(code(w)) must be minimal"


def test_huffman_codes_frequent_words_get_short_codes():
    counts = np.array([2**k for k in range(12, 0, -1)])    # distinct, sorted from most frequent
    codes, _ = ex.huffman_codes(counts)
    lengths = [len(cw) for cw in codes]
    assert all(l1 <= l2 for l1, l2 in zip(lengths, lengths[1:])), "frequent words get shorter codes"
    two_codes, two_points = ex.huffman_codes(np.array([5, 3]))
    assert two_codes == [[1], [0]] and two_points == [[0], [0]], (
        "the first node popped (the smaller count, word 1) gets bit 0"
    )
    _, three_points = ex.huffman_codes(np.array([1, 2, 4]))
    assert three_points == [[1, 0], [1, 0], [1]], "inner nodes are numbered in creation order; root = V - 2"


def test_hs_log_probs_sum_to_one():
    rng = _rng(15)
    counts = rng.integers(1, 100, size=37)
    codes, points = ex.huffman_codes(counts)
    lp = ex.hs_log_probs(rng.normal(size=8), rng.normal(size=(36, 8)), codes, points)
    assert lp.shape == (37,) and np.all(lp <= 0)
    assert abs(np.logaddexp.reduce(lp)) < 1e-10, "eq. 3 defines a distribution: sum_w p(w | w_I) = 1"


def test_hs_log_probs_zero_vectors_give_two_to_minus_depth():
    counts = _rng(16).integers(1, 100, size=20)
    codes, points = ex.huffman_codes(counts)
    lp = ex.hs_log_probs(np.ones(4), np.zeros((19, 4)), codes, points)
    assert np.allclose(lp, [-len(cw) * math.log(2) for cw in codes]), "sigma(0) = 1/2 at every node"


def test_hs_log_probs_match_path_product_and_are_stable():
    rng = _rng(17)
    counts = rng.integers(1, 50, size=15)
    codes, points = ex.huffman_codes(counts)
    v, nodes = rng.normal(size=5), rng.normal(size=(14, 5))
    lp = ex.hs_log_probs(v, nodes, codes, points)
    for w in range(15):
        ref = sum(_log_sigmoid((1 - 2 * bit) * nodes[n] @ v) for bit, n in zip(codes[w], points[w]))
        assert np.isclose(lp[w], ref, atol=1e-12), "bit 0 -> sigma(+v'.v), bit 1 -> sigma(-v'.v)"
    big = ex.hs_log_probs(50 * v / np.linalg.norm(v), 50 * nodes / np.linalg.norm(nodes, axis=1, keepdims=True),
                          codes, points)
    assert np.all(np.isfinite(big)) and abs(np.logaddexp.reduce(big)) < 1e-9, "use a stable log-sigmoid"


# ---------------------------------------------------------------------------
# Exercise 7: NPLM (Bengio et al. 2003)
# ---------------------------------------------------------------------------
def _set_random_params(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.5)


def test_nplm_parameter_count_matches_the_paper():
    V, n1, m, h = 50, 3, 8, 16
    n = n1 + 1
    model = ex.NPLM(V, n1, m, h, direct=True)
    shapes = {name: tuple(p.shape) for name, p in model.named_parameters()}
    assert shapes == {"C": (V, m), "H": (h, n1 * m), "d": (h,), "U": (V, h), "b": (V,), "W": (V, n1 * m)}
    total = sum(p.numel() for p in model.parameters())
    assert total == V * (1 + n * m + h) + h * (1 + (n - 1) * m) == 2850, "the paper's count, section 2"
    no_direct = ex.NPLM(V, n1, m, h, direct=False)
    assert no_direct.W is None and sum(p.numel() for p in no_direct.parameters()) == 2850 - V * n1 * m


def test_nplm_forward_is_eq1():
    V, n1, m, h = 11, 3, 4, 5
    model = ex.NPLM(V, n1, m, h, direct=True)
    _set_random_params(model, seed=18)
    ctx = torch.tensor([[1, 2, 3], [4, 4, 0], [10, 9, 8]])
    y = model(ctx)
    with torch.no_grad():
        x = torch.cat([model.C[ctx[:, 2]], model.C[ctx[:, 1]], model.C[ctx[:, 0]]], dim=1)
        ref = model.b + x @ model.W.T + torch.tanh(model.d + x @ model.H.T) @ model.U.T
    assert y.shape == (3, V)
    assert torch.allclose(y, ref, atol=1e-5), "y = b + W x + U tanh(d + H x)"


def test_nplm_context_order_is_most_recent_first():
    V, n1, m, h = 9, 3, 4, 6
    model = ex.NPLM(V, n1, m, h, direct=True)
    _set_random_params(model, seed=19)
    with torch.no_grad():
        model.H[:, m:] = 0.0      # the hidden layer now sees only the first block of x
        model.W.zero_()
    base = model(torch.tensor([[1, 2, 3]]))
    oldest_changed = model(torch.tensor([[7, 2, 3]]))
    newest_changed = model(torch.tensor([[1, 2, 7]]))
    assert torch.allclose(base, oldest_changed), (
        "x must start with C(w_{t-1}) = C(context[:, -1]), as in the paper: x = (C(w_{t-1}), C(w_{t-2}), ...)"
    )
    assert not torch.allclose(base, newest_changed)


def test_nplm_without_direct_or_hidden_weights_predicts_the_bias():
    model = ex.NPLM(7, 2, 3, 4, direct=False)
    _set_random_params(model, seed=20)
    with torch.no_grad():
        model.U.zero_()
    y = model(torch.tensor([[0, 1], [5, 6]]))
    assert torch.allclose(y, model.b.expand(2, 7)), "with U = 0 and no W, y = b"


def test_nplm_gradient_only_touches_context_rows_of_C():
    model = ex.NPLM(20, 2, 3, 4, direct=True)
    _set_random_params(model, seed=21)
    ctx = torch.tensor([[2, 5], [5, 11]])
    F.cross_entropy(model(ctx), torch.tensor([3, 4])).backward()
    used = torch.zeros(20, dtype=torch.bool)
    used[[2, 5, 11]] = True
    assert torch.all(model.C.grad[~used] == 0), "rows of C for words outside the window get no gradient"
    assert torch.all(model.C.grad[used].abs().sum(1) > 0)


# ---------------------------------------------------------------------------
# Exercise 8: tbptt_batches
# ---------------------------------------------------------------------------
def test_tbptt_batches_shapes_and_count():
    chunks = ex.tbptt_batches(torch.arange(103), batch_size=4, seq_len=7)
    # n = (103 - 1) // 4 = 25 columns -> chunks of 7, 7, 7, 4
    assert [tuple(x.shape) for x, _ in chunks] == [(4, 7), (4, 7), (4, 7), (4, 4)]
    assert all(x.shape == y.shape for x, y in chunks)


def test_tbptt_batches_targets_are_the_next_tokens():
    for x, y in ex.tbptt_batches(torch.arange(200), batch_size=5, seq_len=8):
        assert torch.equal(y, x + 1), "y[:, t] must be the token right after x[:, t] in the stream"


def test_tbptt_batches_rows_continue_across_chunks():
    chunks = ex.tbptt_batches(torch.arange(161), batch_size=4, seq_len=10)
    assert torch.equal(chunks[0][0][:, 0], torch.tensor([0, 40, 80, 120])), "row b starts at b * n"
    for (x0, y0), (x1, _) in zip(chunks, chunks[1:]):
        assert torch.equal(x1[:, 0], y0[:, -1]), (
            "row b of chunk k+1 must continue row b of chunk k, or the carried hidden state is wrong"
        )


def test_tbptt_batches_rows_are_contiguous_slices_of_any_stream():
    g = torch.Generator().manual_seed(22)
    stream = torch.randint(0, 65, (1000,), generator=g)
    B = 6
    n = (len(stream) - 1) // B
    chunks = ex.tbptt_batches(stream, batch_size=B, seq_len=32)
    X = torch.cat([x for x, _ in chunks], dim=1)
    Y = torch.cat([y for _, y in chunks], dim=1)
    for b in range(B):
        assert torch.equal(X[b], stream[b * n:(b + 1) * n])
        assert torch.equal(Y[b], stream[b * n + 1:(b + 1) * n + 1])


# ---------------------------------------------------------------------------
# Exercise 9: lstm_cell
# ---------------------------------------------------------------------------
def _cell_and_inputs(seed=23, B=3, I=5, H=4):
    torch.manual_seed(seed)
    cell = nn.LSTMCell(I, H).double()
    x = torch.randn(B, I, dtype=torch.float64, requires_grad=True)
    h = torch.randn(B, H, dtype=torch.float64, requires_grad=True)
    c = torch.randn(B, H, dtype=torch.float64, requires_grad=True)
    return cell, x, h, c


def test_lstm_cell_matches_torch():
    cell, x, h, c = _cell_and_inputs()
    h1, c1 = ex.lstm_cell(x, h, c, cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh)
    h_ref, c_ref = cell(x, (h, c))
    assert h1.shape == (3, 4) and c1.shape == (3, 4)
    assert torch.allclose(h1, h_ref, atol=1e-12) and torch.allclose(c1, c_ref, atol=1e-12), (
        "gate order in PyTorch's weights is (input, forget, cell, output)"
    )


def test_lstm_cell_gradients_match_torch():
    cell, x, h, c = _cell_and_inputs(seed=24)
    r, s = torch.randn(3, 4, dtype=torch.float64), torch.randn(3, 4, dtype=torch.float64)
    h1, c1 = ex.lstm_cell(x, h, c, cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh)
    mine = torch.autograd.grad((h1 * r).sum() + (c1 * s).sum(), [x, h, c, cell.weight_hh])
    h2, c2 = cell(x, (h, c))
    ref = torch.autograd.grad((h2 * r).sum() + (c2 * s).sum(), [x, h, c, cell.weight_hh])
    for a, b in zip(mine, ref):
        assert torch.allclose(a, b, atol=1e-12)


def test_lstm_cell_open_forget_gate_is_a_constant_error_carousel():
    B, I, H = 2, 3, 4
    x = torch.randn(B, I, dtype=torch.float64)
    h = torch.randn(B, H, dtype=torch.float64)
    c = torch.randn(B, H, dtype=torch.float64, requires_grad=True)
    W_ih, W_hh = torch.zeros(4 * H, I, dtype=torch.float64), torch.zeros(4 * H, H, dtype=torch.float64)
    b = torch.zeros(4 * H, dtype=torch.float64)
    b[:H], b[H:2 * H] = -50.0, 50.0        # input gate shut, forget gate open
    _, c1 = ex.lstm_cell(x, h, c, W_ih, W_hh, b, torch.zeros_like(b))
    assert torch.allclose(c1, c, atol=1e-15), "f = 1, i = 0: the cell state passes through unchanged"
    (g,) = torch.autograd.grad(c1.sum(), c)
    assert torch.allclose(g, torch.ones_like(g)), "and so does its gradient: dc'/dc = f = 1"


def test_lstm_cell_closed_output_gate_hides_the_cell():
    B, I, H = 2, 3, 4
    torch.manual_seed(25)
    x, h, c = torch.randn(B, I), torch.randn(B, H), torch.randn(B, H)
    W_ih, W_hh = torch.randn(4 * H, I), torch.randn(4 * H, H)
    b = torch.zeros(4 * H)
    b[3 * H:] = -60.0                      # output gate: the last block
    h1, c1 = ex.lstm_cell(x, h, c, W_ih, W_hh, b, torch.zeros_like(b))
    assert torch.allclose(h1, torch.zeros_like(h1), atol=1e-6), "o = 0 -> h' = 0"
    assert c1.abs().max() > 0.1, "the cell state still updates when the output gate is closed"


# ---------------------------------------------------------------------------
# Exercise 10: rnn_bptt
# ---------------------------------------------------------------------------
def _rnn_problem(seed=26, T=6, B=3, I=4, H=5, scale=0.5):
    rng = _rng(seed)
    return (rng.normal(size=(T, B, I)), rng.normal(size=(B, H)), rng.normal(size=(H, I)) * scale,
            rng.normal(size=(H, H)) * scale, rng.normal(size=H) * scale, rng.normal(size=(T, B, H)))


def test_rnn_bptt_forward_matches_torch_rnn():
    xs, h0, W_xh, W_hh, b, dhs = _rnn_problem()
    hs, _ = ex.rnn_bptt(xs, h0, W_xh, W_hh, b, dhs)
    rnn = nn.RNN(4, 5, nonlinearity="tanh").double()
    with torch.no_grad():
        rnn.weight_ih_l0.copy_(torch.tensor(W_xh))
        rnn.weight_hh_l0.copy_(torch.tensor(W_hh))
        rnn.bias_ih_l0.copy_(torch.tensor(b))
        rnn.bias_hh_l0.zero_()
        ref, _ = rnn(torch.tensor(xs), torch.tensor(h0)[None])
    assert hs.shape == (6, 3, 5) and np.allclose(hs, ref.numpy(), atol=1e-12)


def test_rnn_bptt_gradients_match_autograd():
    xs, h0, W_xh, W_hh, b, dhs = _rnn_problem(seed=27)
    _, grads = ex.rnn_bptt(xs, h0, W_xh, W_hh, b, dhs)
    t = {k: torch.tensor(v, requires_grad=True) for k, v in
         dict(xs=xs, h0=h0, W_xh=W_xh, W_hh=W_hh, b=b).items()}
    h, loss = t["h0"], 0.0
    for step in range(xs.shape[0]):
        h = torch.tanh(t["xs"][step] @ t["W_xh"].T + h @ t["W_hh"].T + t["b"])
        loss = loss + (torch.tensor(dhs[step]) * h).sum()
    loss.backward()
    for k in ("W_xh", "W_hh", "b", "h0", "xs"):
        assert grads[k].shape == t[k].shape
        assert np.allclose(grads[k], t[k].grad.numpy(), atol=1e-10), f"wrong gradient for {k}"


def test_rnn_bptt_gradient_norms_obey_the_spectral_bound():
    T = 12
    xs, h0, W_xh, _, b, dhs = _rnn_problem(seed=28, T=T)
    Q, _ = np.linalg.qr(_rng(29).normal(size=(5, 5)))
    W_hh = 0.5 * Q                                     # ||W_hh||_2 = 0.5
    dhs = np.zeros_like(dhs)
    dhs[-1] = _rng(30).normal(size=dhs[-1].shape)      # gradient enters only at the last step
    _, grads = ex.rnn_bptt(xs, h0, W_xh, W_hh, b, dhs)
    norms = grads["dh_norms"]
    assert norms.shape == (T,) and np.isclose(norms[-1], np.linalg.norm(dhs[-1]))
    assert np.all(norms[:-1] <= 0.5 * norms[1:] + 1e-12), "||delta_{t-1}|| <= ||W_hh||_2 ||delta_t|| (|tanh'| <= 1)"
    assert norms[0] / norms[-1] <= 0.5 ** (T - 1), "the gradient vanishes geometrically"


def test_rnn_bptt_gradients_explode_when_the_gain_exceeds_one():
    T, B, H = 10, 2, 5
    Q, _ = np.linalg.qr(_rng(31).normal(size=(H, H)))
    xs = 1e-6 * _rng(32).normal(size=(T, B, 3))         # tiny inputs keep tanh in its linear regime
    dhs = np.zeros((T, B, H))
    dhs[-1] = _rng(33).normal(size=(B, H))
    _, grads = ex.rnn_bptt(xs, np.zeros((B, H)), _rng(34).normal(size=(H, 3)), 1.5 * Q, np.zeros(H), dhs)
    ratio = grads["dh_norms"][0] / grads["dh_norms"][-1]
    assert np.isclose(ratio, 1.5 ** (T - 1), rtol=1e-3), "orthogonal W_hh with gain 1.5: x1.5 per step"


# ---------------------------------------------------------------------------
# Debug drill D1: debug_sgns.py
# ---------------------------------------------------------------------------
def _sgns_model_with(vectors_in, vectors_out):
    model = dbg_sgns.SkipGramNS(len(vectors_in), len(vectors_in[0]))
    with torch.no_grad():
        model.inp.weight.copy_(torch.tensor(vectors_in))
        model.out.weight.copy_(torch.tensor(vectors_out))
    return model


def test_debug_sgns_loss_matches_eq4_by_hand():
    model = _sgns_model_with([[1.0, 0.0]] * 4, [[0.0, 0.0], [2.0, 0.0], [1.0, 0.0], [0.0, 3.0]])
    loss = model.loss(torch.tensor([0]), torch.tensor([1]), torch.tensor([[2, 3]]))
    expected = -(_log_sigmoid(2.0) + _log_sigmoid(-1.0) + _log_sigmoid(0.0))
    assert abs(loss.item() - expected) < 1e-6, f"loss {loss.item():.4f}, eq. 4 gives {expected:.4f}"


def test_debug_sgns_loss_rises_when_a_negative_agrees_with_the_center():
    near = _sgns_model_with([[1.0, 0.0]] * 3, [[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    far = _sgns_model_with([[1.0, 0.0]] * 3, [[0.0, 0.0], [1.0, 0.0], [-3.0, 0.0]])
    args = (torch.tensor([0]), torch.tensor([1]), torch.tensor([[2]]))
    assert near.loss(*args) > far.loss(*args), "a noise word that agrees with the center must cost more"


def test_debug_sgns_learns_the_two_topics():
    model, _ = dbg_sgns.train()
    within, across = dbg_sgns.topic_similarity(model)
    assert within - across > 0.5, f"within-topic cosine {within:.2f} vs across {across:.2f}: no structure"


# ---------------------------------------------------------------------------
# Debug drill D2: debug_charrnn.py
# ---------------------------------------------------------------------------
def _rnn_step_setup(seed=35):
    torch.manual_seed(seed)
    model = dbg_rnn.CharRNN(10, hidden=16)
    x = torch.randint(0, 10, (4, 12))
    y = torch.randint(0, 10, (4, 12))
    return model, x, y


def _true_grad_norm(model, x, y):
    m = copy.deepcopy(model)
    logits, _ = m(x)
    F.cross_entropy(logits.reshape(-1, 10), y.reshape(-1)).backward()
    return torch.sqrt(sum((p.grad ** 2).sum() for p in m.parameters())).item()


def test_debug_charrnn_reports_the_true_gradient_norm():
    model, x, y = _rnn_step_setup()
    true_norm = _true_grad_norm(model, x, y)
    _, gnorm, _ = dbg_rnn.train_step(model, torch.optim.SGD(model.parameters(), lr=0.1), x, y, max_norm=0.1)
    assert true_norm > 0.2
    assert math.isclose(gnorm, true_norm, rel_tol=1e-5), f"logged grad norm {gnorm} but the true norm is {true_norm:.4f}"


def test_debug_charrnn_update_is_bounded_by_the_clip():
    model, x, y = _rnn_step_setup(seed=36)
    assert _true_grad_norm(model, x, y) > 0.2
    before = [p.detach().clone() for p in model.parameters()]
    dbg_rnn.train_step(model, torch.optim.SGD(model.parameters(), lr=1.0), x, y, max_norm=0.1)
    step = math.sqrt(sum(((p.detach() - q) ** 2).sum().item() for p, q in zip(model.parameters(), before)))
    assert step <= 0.1 * (1 + 1e-5), f"SGD step of size {step:.3f} with lr 1 and max_norm 0.1: nothing was clipped"


def test_debug_charrnn_gradients_left_after_the_step_are_clipped():
    model, x, y = _rnn_step_setup(seed=37)
    assert _true_grad_norm(model, x, y) > 0.2
    dbg_rnn.train_step(model, torch.optim.SGD(model.parameters(), lr=0.01), x, y, max_norm=0.1)
    norm = math.sqrt(sum((p.grad ** 2).sum().item() for p in model.parameters()))
    assert norm <= 0.1 * (1 + 1e-5), f"the gradients the optimizer used have norm {norm:.3f} > max_norm 0.1"
