"""Tests for Week 12: run `pytest weeks/w12 -q`, or one exercise with `-k <name>`.

References used: hand-computed cases, brute-force implementations written here
independently of the exercises (all-pairs band matching, window counting, sorting all
suffixes), scipy's connected components and quad, scikit-learn's ROC AUC, the numbers
printed in the FineWeb and DCLM papers, and binomial error bars for the randomized
sketches. Every test fails against the blank stubs and the buggy debug files; see
`python check.py --verify weeks/w12`.
"""
import hashlib
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score

from mlgrade import load, source_path

ex = load(__file__)
dbg_uf = load(__file__, "debug_union_find")
dbg_hash = load(__file__, "debug_hashed_features")

P31 = (1 << 31) - 1


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _components(n, pairs):
    """Reference clustering: scipy connected components; returns (count, labels)."""
    pairs = list(pairs)
    rows = [a for a, _ in pairs] + [b for _, b in pairs]
    cols = [b for _, b in pairs] + [a for a, _ in pairs]
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(g, directed=False)


def _random_graph(n, m, seed):
    rng = _rng(seed)
    pairs = set()
    while len(pairs) < m:
        a, b = rng.integers(0, n, size=2)
        if a != b:
            pairs.add((int(min(a, b)), int(max(a, b))))
    order = sorted(pairs, key=lambda p: rng.random())  # random processing order
    return [(b, a) if rng.random() < 0.5 else (a, b) for a, b in order]  # pairs may come either way round


# ---------------------------------------------------------------------------
# Exercise 1: normalize_text, word_ngrams, jaccard
# ---------------------------------------------------------------------------
def test_normalize_text_accents_case_punctuation_numbers():
    out = ex.normalize_text("Café — Ünïcödé!!  3.14 apples,\tand 1,000.50 PEARS…")
    assert out == "cafe unicode 0 apples and 0 pears", f"got {out!r}"


def test_normalize_text_numbers_flag_and_symbols():
    assert ex.normalize_text("Price: $12.99 (2026)", numbers=False) == "price 12 99 2026", (
        "with numbers=False, '.' is punctuation like any other and '$' is a symbol"
    )
    assert ex.normalize_text("a+b=c © x") == "a b c x", "math symbols and © are category S: replace them"
    assert ex.normalize_text("  \n\t ") == ""


def test_word_ngrams_counts_short_and_empty_docs():
    words = "the cat sat on the mat the cat sat".split()
    grams = ex.word_ngrams(words, 3)
    assert ("the", "cat", "sat") in grams and len(grams) == 6, "9 words -> 7 trigrams, one repeated"
    assert ex.word_ngrams(["a", "b"], 5) == {("a", "b")}, "a document shorter than n is one shingle"
    assert ex.word_ngrams([], 5) == set()


def test_jaccard_hand_example_and_edge_cases():
    assert ex.jaccard({1, 2, 3, 4}, {1, 2, 3, 5}) == pytest.approx(3 / 5)
    assert ex.jaccard({1}, {2}) == 0.0
    assert ex.jaccard(set(), set()) == 1.0, "two empty documents are identical"


# ---------------------------------------------------------------------------
# Exercise 2: fineweb_line_filters
# ---------------------------------------------------------------------------
_LONG = "This sentence is comfortably longer than thirty characters"


def test_fineweb_filters_keep_clean_prose():
    text = "\n".join(f"{_LONG}, version {i}." for i in range(6)) + "\n\n"
    r = ex.fineweb_line_filters(text)
    assert r["keep"]
    assert r["line_punct_ratio"] == pytest.approx(1.0) and r["short_line_ratio"] == 0.0
    assert r["dup_line_char_ratio"] == 0.0


def test_fineweb_filters_ratios_on_mixed_document():
    lines = [f"{_LONG} number {i}." for i in range(3)] + ["Home", "Login", "Home", f"{_LONG} without a stop"]
    r = ex.fineweb_line_filters("\n".join(lines) + "\n   \n")
    assert r["line_punct_ratio"] == pytest.approx(3 / 7), "blank lines don't count; 3 of 7 end with '.'"
    assert r["short_line_ratio"] == pytest.approx(3 / 7), "'Home', 'Login', 'Home' are under 30 chars"
    total = sum(len(x) for x in lines)
    assert r["dup_line_char_ratio"] == pytest.approx(4 / total), "only the second 'Home' is a duplicate"
    assert r["keep"]


def test_fineweb_filters_boundaries_are_inclusive():
    # 3 of 25 lines end with punctuation: ratio 0.12 exactly, removed (<= 0.12)
    lines = [f"{_LONG} item {i:02d}." if i < 3 else f"{_LONG} item {i:02d}" for i in range(25)]
    r = ex.fineweb_line_filters("\n".join(lines))
    assert r["line_punct_ratio"] == pytest.approx(0.12) and not r["keep"], "the paper removes at <= 0.12"
    # duplicated characters exactly 10%: 9 distinct lines + 1 repeat, all the same length
    base = [f"{_LONG} line {c}." for c in "abcdefghi"]
    r = ex.fineweb_line_filters("\n".join(base + [base[0]]))
    assert r["dup_line_char_ratio"] == pytest.approx(0.1) and not r["keep"], "removed at >= 0.1"
    exact30 = "\n".join(f"Line {i:02d} is exactly thirty chr." for i in range(5))
    r = ex.fineweb_line_filters(exact30)
    assert r["short_line_ratio"] == 0.0 and r["keep"], "a 30-character line is not short (< 30); datatrove uses <= 30"


def test_fineweb_filters_strip_lines_and_handle_empty():
    text = "\n".join(f"   {_LONG} {i}.   " for i in range(4))
    assert ex.fineweb_line_filters(text)["line_punct_ratio"] == pytest.approx(1.0), "strip before endswith"
    for empty in ("", "\n\n  \n"):
        r = ex.fineweb_line_filters(empty)
        assert not r["keep"] and r["line_punct_ratio"] == r["short_line_ratio"] == r["dup_line_char_ratio"] == 0.0
    spam = "\n".join(["cheap toys", "best toys", "buy now", "toys sale", f"{_LONG}."])
    assert not ex.fineweb_line_filters(spam)["keep"], "keyword lists fail the short-line rule"


# ---------------------------------------------------------------------------
# Exercise 3: minhash_signatures
# ---------------------------------------------------------------------------
def _minhash_reference(sets, num_perm, seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, P31, size=num_perm, dtype=np.uint64).astype(object)
    b = rng.integers(0, P31, size=num_perm, dtype=np.uint64).astype(object)
    out = np.full((len(sets), num_perm), P31, dtype=np.uint64)
    for d, s in enumerate(sets):
        for i in range(num_perm):
            vals = [(int(a[i]) * (ex.hash_shingle(t) % P31) + int(b[i])) % P31 for t in s]
            if vals:
                out[d, i] = min(vals)
    return out


def test_minhash_matches_slow_reference_exactly():
    sets = [{("a", "b"), ("b", "c"), ("c", "d")}, {"x", "y"}, set(), {("a", "b")}]
    sig = ex.minhash_signatures(sets, num_perm=16, seed=7)
    assert sig.shape == (4, 16) and sig.dtype == np.uint64
    assert np.array_equal(sig, _minhash_reference(sets, 16, 7)), (
        "draw a, b with default_rng(seed).integers exactly as documented, hash x = hash_shingle(s) % P, take the min"
    )


def test_minhash_empty_set_sentinel_and_identical_sets():
    sig = ex.minhash_signatures([set(), {"p", "q"}, {"q", "p"}], num_perm=32, seed=0)
    assert np.all(sig[0] == P31), "an empty document gets the sentinel P everywhere"
    assert np.array_equal(sig[1], sig[2]), "equal sets must have equal signatures"
    assert np.all(sig[1] < P31)


@pytest.mark.parametrize("overlap", [50, 150, 270])
def test_minhash_agreement_estimates_jaccard(overlap):
    A = {f"w{i}" for i in range(300)}
    B = {f"w{i}" for i in range(300 - overlap, 600 - overlap)}
    J = len(A & B) / len(A | B)
    k = 1024
    sig = ex.minhash_signatures([A, B], num_perm=k, seed=11)
    est = float(np.mean(sig[0] == sig[1]))
    sigma = math.sqrt(J * (1 - J) / k)
    assert abs(est - J) < 4 * sigma + 1e-3, f"estimate {est:.3f} vs J = {J:.3f} (4 sigma = {4 * sigma:.3f})"


def test_minhash_is_unbiased_over_seeds_and_seed_matters():
    A, B = {f"t{i}" for i in range(40)}, {f"t{i}" for i in range(20, 60)}  # J = 1/3
    sigs = [ex.minhash_signatures([A, B], 64, seed=s) for s in range(30)]
    ests = [np.mean(sig[0] == sig[1]) for sig in sigs]
    assert abs(np.mean(ests) - 1 / 3) < 0.035, "the match rate must average to the Jaccard similarity"
    s1, s2 = ex.minhash_signatures([A], 64, seed=1), ex.minhash_signatures([A], 64, seed=2)
    assert not np.array_equal(s1, s2), "different seeds must give different hash functions"


# ---------------------------------------------------------------------------
# Exercise 4: lsh_match_probability, choose_lsh_params
# ---------------------------------------------------------------------------
def test_lsh_probability_reproduces_fineweb_appendix_e1():
    p = ex.lsh_match_probability(np.array([0.7, 0.75, 0.8, 0.85]), bands=14, rows=8)
    assert p.shape == (4,)
    assert np.allclose(p, [0.56, 0.77, 0.92, 0.988], atol=0.006), (
        "FineWeb App. E.1: 56%, 77%, 92% and 98.8% for 14 buckets of 8 hashes"
    )


def test_lsh_probability_limits_and_monotonicity():
    s = np.linspace(0, 1, 101)
    p = ex.lsh_match_probability(s, 20, 5)
    assert p[0] == 0.0 and p[-1] == pytest.approx(1.0)
    assert np.all(np.diff(p) >= 0), "the S-curve is increasing"
    t = (1 / 20) ** (1 / 5)
    assert 0.5 < float(ex.lsh_match_probability(t, 20, 5)) < 0.7, "P at (1/b)^(1/r) is about 1 - 1/e"
    assert float(ex.lsh_match_probability(0.9, 1, 1)) == pytest.approx(0.9), "one band of one row: P = s"


def _choose_reference(num_perm, t, wfp, wfn):
    best, err = None, math.inf
    for b in range(1, num_perm + 1):
        for r in range(1, num_perm // b + 1):
            e = wfp * quad(lambda s: 1 - (1 - s**r) ** b, 0, t)[0] + wfn * quad(lambda s: (1 - s**r) ** b, t, 1)[0]
            if e < err:
                best, err = (b, r), e
    return best


@pytest.mark.parametrize("num_perm,t,wfp,wfn", [(128, 0.5, 0.5, 0.5), (112, 0.75, 0.5, 0.5), (64, 0.8, 0.9, 0.1)])
def test_choose_lsh_params_matches_reference(num_perm, t, wfp, wfn):
    b, r = ex.choose_lsh_params(num_perm, t, wfp, wfn)
    assert b * r <= num_perm
    assert (b, r) == _choose_reference(num_perm, t, wfp, wfn), "minimize the weighted FP + FN areas over all (b, r)"


def test_choose_lsh_params_weights_move_the_threshold():
    b1, r1 = ex.choose_lsh_params(100, 0.6, fp_weight=0.1, fn_weight=0.9)
    b2, r2 = ex.choose_lsh_params(100, 0.6, fp_weight=0.9, fn_weight=0.1)
    t1, t2 = (1 / b1) ** (1 / r1), (1 / b2) ** (1 / r2)
    assert t1 < 0.6 < t2, "fearing false negatives lowers the curve's threshold; fearing false positives raises it"


# ---------------------------------------------------------------------------
# Exercise 5: lsh_candidate_pairs, dedup_keep_mask
# ---------------------------------------------------------------------------
def _pairs_reference(sig, bands, rows):
    out = set()
    for i in range(len(sig)):
        for j in range(i + 1, len(sig)):
            if any(np.array_equal(sig[i, k * rows : (k + 1) * rows], sig[j, k * rows : (k + 1) * rows]) for k in range(bands)):
                out.add((i, j))
    return out


def test_candidate_pairs_match_brute_force():
    rng = _rng(3)
    sig = rng.integers(0, 3, size=(40, 12)).astype(np.uint64)  # tiny alphabet: many collisions
    got = ex.lsh_candidate_pairs(sig, bands=4, rows=3)
    assert isinstance(got, set) and all(i < j for i, j in got)
    assert got == _pairs_reference(sig, 4, 3)


def test_candidate_pairs_keep_bands_separate():
    sig = np.array([[1, 2, 3, 4], [3, 4, 9, 9], [1, 2, 7, 7]], dtype=np.uint64)
    assert ex.lsh_candidate_pairs(sig, bands=2, rows=2) == {(0, 2)}, (
        "doc 0's band 1 equals doc 1's band 0: different bands, so not a candidate"
    )


def test_candidate_pairs_on_real_near_duplicates():
    vocab = "the quick brown fox jumps over lazy dog while cat watches from warm sunny window".split()
    base = [vocab[i] for i in _rng(9).integers(0, len(vocab), size=200)]
    near = list(base)
    near[100] = "leaps"  # 5 of 196 shingles change: Jaccard about 0.95
    other = [f"pasta{i}" for i in range(200)]
    sets = [ex.word_ngrams(w, 5) for w in (base, near, other)]
    sig = ex.minhash_signatures(sets, num_perm=112, seed=1)
    pairs = ex.lsh_candidate_pairs(sig, 14, 8)
    assert (0, 1) in pairs and (0, 2) not in pairs and (1, 2) not in pairs


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dedup_keep_mask_matches_connected_components(seed):
    n = 60
    pairs = _random_graph(n, 45, seed)
    keep = ex.dedup_keep_mask(n, pairs)
    ncomp, labels = _components(n, pairs)
    assert keep.dtype == bool and keep.shape == (n,)
    assert keep.sum() == ncomp, f"kept {keep.sum()} documents but there are {ncomp} clusters"
    expected = np.zeros(n, dtype=bool)
    for c in range(ncomp):
        expected[np.nonzero(labels == c)[0].min()] = True
    assert np.array_equal(keep, expected), "keep the lowest index of every cluster"


def test_dedup_keep_mask_transitive_chain_and_singletons():
    keep = ex.dedup_keep_mask(6, [(4, 5), (3, 4), (1, 3)])
    assert keep.tolist() == [True, True, True, False, False, False]
    assert ex.dedup_keep_mask(3, []).tolist() == [True, True, True]


# ---------------------------------------------------------------------------
# Exercise 6: gopher_repetition_signals, gopher_repetition_keep
# ---------------------------------------------------------------------------
def _dup_ngram_frac_reference(words, n, top_only=False):
    total = sum(len(w) for w in words)
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    counts = {}
    for g in grams:
        counts[g] = counts.get(g, 0) + 1
    if not grams or total == 0:
        return 0.0
    if top_only:
        top = max(counts.values())
        if top < 2:
            return 0.0
        best = 0.0
        for cand in [g for g, c in counts.items() if c == top]:
            cov = set()
            for i, g in enumerate(grams):
                if g == cand:
                    cov.update(range(i, i + n))
            best = max(best, sum(len(words[i]) for i in cov) / total)
        return best
    cov = set()
    for i, g in enumerate(grams):
        if counts[g] >= 2:
            cov.update(range(i, i + n))
    return sum(len(words[i]) for i in cov) / total


def test_gopher_signals_hand_example():
    text = "a b c d e f g h i j\na b c d e f g h i j\nunique line here\n\nnew para"
    sig = ex.gopher_repetition_signals(text)
    assert list(sig) == list(ex.GOPHER_REPETITION_THRESHOLDS), "return the 13 Table A1 keys in that order"
    assert sig["dup_line_frac"] == pytest.approx(1 / 4)
    assert sig["dup_line_char_frac"] == pytest.approx(19 / 62), "19 chars repeated out of 19+19+16+8"
    assert sig["dup_para_frac"] == 0.0 and sig["dup_para_char_frac"] == 0.0
    assert sig["top_2gram_char_frac"] == pytest.approx(4 / 41), "word characters only: 41 in total"
    assert sig["dup_5gram_char_frac"] == pytest.approx(20 / 41)
    assert sig["dup_10gram_char_frac"] == pytest.approx(20 / 41)


def test_gopher_overlapping_ngrams_counted_once():
    sig = ex.gopher_repetition_signals("la " * 12 + "end")
    assert sig["dup_5gram_char_frac"] == pytest.approx(24 / 27), (
        "the 12 'la' are covered by 8 overlapping duplicate 5-grams: count each character once, not once per n-gram"
    )
    assert sig["top_2gram_char_frac"] == pytest.approx(24 / 27)


def test_gopher_top_ngram_zero_without_repeats():
    sig = ex.gopher_repetition_signals("one two three four five six seven eight nine ten")
    assert all(v == 0.0 for v in sig.values()), "nothing repeats, so every signal is 0"
    assert ex.gopher_repetition_signals("") == {k: 0.0 for k in ex.GOPHER_REPETITION_THRESHOLDS}


@pytest.mark.parametrize("seed", [0, 1])
def test_gopher_ngram_fractions_match_brute_force(seed):
    rng = _rng(seed)
    vocab = ["the", "cat", "sat", "on", "mat", "a", "dog", "ran", "home", "fast"]
    words = [vocab[i] for i in rng.integers(0, len(vocab), size=120)]
    words[40:52] = words[0:12]  # plant a long repeat
    sig = ex.gopher_repetition_signals(" ".join(words))
    for n in range(2, 5):
        assert sig[f"top_{n}gram_char_frac"] == pytest.approx(_dup_ngram_frac_reference(words, n, top_only=True))
    for n in range(5, 11):
        assert sig[f"dup_{n}gram_char_frac"] == pytest.approx(_dup_ngram_frac_reference(words, n))


def test_gopher_units_strip_lines_and_split_paragraphs_on_blank_lines():
    menu = "  Repeated menu line  \nRepeated menu line\n\tRepeated menu line\nSomething else entirely here"
    sig = ex.gopher_repetition_signals(menu)
    assert sig["dup_line_frac"] == pytest.approx(2 / 4), "strip each line before comparing: indentation doesn't make a new line"
    assert sig["dup_line_char_frac"] == pytest.approx(36 / 82)
    para = "First paragraph line one.\nline two here.\n   \t\nFirst paragraph line one.\nline two here.\n \nTail para."
    sig = ex.gopher_repetition_signals(para)
    assert sig["dup_para_frac"] == pytest.approx(1 / 3), (
        "a line holding only spaces or tabs still separates paragraphs: split on \\n\\s*\\n, not '\\n\\n'"
    )
    assert sig["dup_para_char_frac"] == pytest.approx(40 / 90)


def test_gopher_keep_threshold_is_strict():
    rng = _rng(0)
    lines = [" ".join(f"w{j:04d}" for j in rng.integers(0, 10000, size=10)) + "." for _ in range(19)]
    doc = "\n".join(lines + [lines[3]])  # equal-length words: the repeat covers exactly 2/20 of the characters
    sig = ex.gopher_repetition_signals(doc)
    assert sig["dup_10gram_char_frac"] == pytest.approx(0.10, abs=1e-12)
    assert ex.gopher_repetition_keep(doc), "Table A1 removes a document only when a signal is above its threshold"


def test_gopher_keep_rejects_repetitive_spam_and_keeps_prose():
    prose = (
        "Gradient descent moves the parameters a small step against the gradient. The step size sets "
        "how fast it converges and whether it diverges. Momentum averages recent gradients, which damps "
        "oscillations across steep directions and speeds progress along shallow ones."
    )
    assert ex.gopher_repetition_keep(prose)
    spam = "\n".join(["Buy cheap watches online today at the best price."] * 5 + [prose])
    assert not ex.gopher_repetition_keep(spam)


def test_gopher_keep_one_repeated_sentence_depends_on_length():
    rng = _rng(0)
    for n_lines, kept in ((8, False), (24, True)):
        lines = [" ".join(f"w{j}" for j in rng.integers(0, 5000, size=10)) + "." for _ in range(n_lines)]
        doc = "\n".join(lines + [lines[3]])
        assert ex.gopher_repetition_keep(doc) == kept, (
            f"one repeated 10-word sentence among {n_lines}: its duplicate n-grams cover "
            f"{'22%' if n_lines == 8 else '8%'} of the characters (threshold 10% for 10-grams)"
        )


# ---------------------------------------------------------------------------
# Exercise 7: bloom_params, bloom_false_positive_rate, BloomFilter
# ---------------------------------------------------------------------------
def test_bloom_params_closed_form():
    assert ex.bloom_params(1000, 0.01) == (9586, 7), "m = ceil(-n ln p / ln^2 2) = 9586, k = round(m/n ln 2) = 7"
    m, k = ex.bloom_params(10**6, 1e-3)
    assert k == 10 and m == math.ceil(-(10**6) * math.log(1e-3) / math.log(2) ** 2)
    assert ex.bloom_false_positive_rate(9586, 1000, 7) == pytest.approx((1 - math.exp(-7000 / 9586)) ** 7)
    assert ex.bloom_false_positive_rate(9586, 1000, 7) == pytest.approx(0.01, rel=0.05)
    assert ex.bloom_params(1000, 0.05) == (6236, 4), "k = round(m/n ln 2) = round(4.32) = 4: round, don't take the ceiling"


def test_bloom_positions_follow_double_hashing_spec():
    bf = ex.BloomFilter(1000, 5, seed=3)
    d = hashlib.blake2b(b"hello", digest_size=16, salt=(3).to_bytes(16, "little")).digest()
    h1, h2 = int.from_bytes(d[:8], "little"), int.from_bytes(d[8:], "little") | 1
    assert bf.positions("hello").tolist() == [(h1 + i * h2) % 1000 for i in range(5)]
    assert not np.array_equal(ex.BloomFilter(1000, 5, seed=4).positions("hello"), bf.positions("hello"))


def test_bloom_no_false_negatives_and_fpr_near_theory():
    n, p = 2000, 0.01
    m, k = ex.bloom_params(n, p)
    bf = ex.BloomFilter(m, k, seed=0)
    members = [f"doc-{i}" for i in range(n)]
    bf.add(members)
    assert bf.contains(members).all(), "a Bloom filter never forgets an inserted item"
    fp = bf.contains([f"other-{i}" for i in range(20000)]).mean()
    assert 0.006 < fp < 0.015, f"false-positive rate {fp:.4f}; theory {ex.bloom_false_positive_rate(m, n, k):.4f}"


def test_bloom_add_if_new_streaming_dedup():
    bf = ex.BloomFilter(10_000, 7)
    stream = ["a", "b", "a", "c", "b", "a"]
    assert [bf.add_if_new(x) for x in stream] == [True, True, False, True, False, False]
    assert bf.contains(["a", "b", "c"]).tolist() == [True, True, True]


# ---------------------------------------------------------------------------
# Exercise 8: hashed_ngram_ids, train_quality_classifier, quality_scores, keep_top_fraction
# ---------------------------------------------------------------------------
def _synthetic_quality_data(n, seed):
    rng = _rng(seed)
    good = [f"insight{i}" for i in range(200)]
    bad = [f"bargain{i}" for i in range(200)]
    common = ["the", "a", "of", "and", "to", "in", "is", "for", "on", "with"] + [f"w{i}" for i in range(90)]
    texts, labels = [], []
    for i in range(n):
        label = i % 2
        vocab = good if label else bad
        words = [vocab[rng.integers(200)] if rng.random() < 0.3 else common[rng.integers(100)] for _ in range(40)]
        texts.append(" ".join(words))
        labels.append(label)
    return texts, np.array(labels)


def test_hashed_ngram_ids_exact():
    ids = ex.hashed_ngram_ids("The cat The", 97)
    grams = ["the", "cat", "the", "the cat", "cat the"]
    ref = [int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little") % 97 for g in grams]
    assert ids.dtype == np.int64 and ids.tolist() == ref, "unigrams in order, then bigrams, blake2b-8 mod n_buckets"
    assert ex.hashed_ngram_ids("", 97).shape == (0,)


def test_quality_classifier_separates_held_out_documents():
    texts, labels = _synthetic_quality_data(400, seed=0)
    pos = [t for t, y in zip(texts, labels) if y == 1]
    neg = [t for t, y in zip(texts, labels) if y == 0]
    model = ex.train_quality_classifier(pos, neg, n_buckets=2**14, dim=16, epochs=5, seed=0)
    test_texts, test_labels = _synthetic_quality_data(200, seed=1)
    scores = ex.quality_scores(model, test_texts)
    assert scores.shape == (200,) and np.all((scores > 0) & (scores < 1)), "probabilities in (0, 1)"
    assert roc_auc_score(test_labels, scores) > 0.95, "a hashed bag of n-grams separates these classes easily"


def test_quality_classifier_is_deterministic_and_scores_empty_text():
    texts, labels = _synthetic_quality_data(100, seed=2)
    pos = [t for t, y in zip(texts, labels) if y]
    neg = [t for t, y in zip(texts, labels) if not y]
    m1 = ex.train_quality_classifier(pos, neg, n_buckets=2**12, epochs=2, seed=5)
    m2 = ex.train_quality_classifier(pos, neg, n_buckets=2**12, epochs=2, seed=5)
    s1, s2 = ex.quality_scores(m1, texts[:10] + [""]), ex.quality_scores(m2, texts[:10] + [""])
    assert np.allclose(s1, s2), "seed the init and the shuffling: same seed, same classifier"
    assert np.isfinite(s1[-1]), "an empty document still gets a score"


def test_quality_scores_are_per_document_sigmoids_of_mean_embeddings():
    texts, labels = _synthetic_quality_data(60, seed=3)
    model = ex.train_quality_classifier(
        [t for t, y in zip(texts, labels) if y], [t for t, y in zip(texts, labels) if not y], n_buckets=2**10, epochs=1, seed=0
    )
    assert not model.training, "return the trained model in eval mode"
    docs = [" ".join(t.split()[: 3 + 7 * i]) for i, t in enumerate(texts[:6])]  # different lengths: offsets matter
    batch = ex.quality_scores(model, docs)
    alone = np.array([ex.quality_scores(model, [t])[0] for t in docs])
    assert np.allclose(batch, alone, atol=1e-6), "a document's score must not depend on the rest of the batch"
    with torch.no_grad():
        W, w, b0 = model.emb.weight.double().numpy(), model.out.weight[0].double().numpy(), float(model.out.bias[0])
    z = np.array([W[ex.hashed_ngram_ids(t, 2**10)].mean(0) @ w + b0 for t in docs])
    assert np.allclose(batch, 1 / (1 + np.exp(-z)), atol=1e-5), "score = sigmoid(linear(mean of the n-gram embeddings))"


def test_keep_top_fraction_exact_with_ties():
    scores = np.array([0.2, 0.9, 0.5, 0.9, 0.1, 0.5, 0.7, 0.3, 0.5, 0.0])
    assert np.nonzero(ex.keep_top_fraction(scores, 0.3))[0].tolist() == [1, 3, 6]
    assert np.nonzero(ex.keep_top_fraction(scores, 0.27))[0].tolist() == [1, 3, 6], "round(2.7) = 3: round, don't truncate"
    assert np.nonzero(ex.keep_top_fraction(scores, 0.4))[0].tolist() == [1, 2, 3, 6], "tie at 0.5: earliest wins"
    assert ex.keep_top_fraction(scores, 0.0).sum() == 0 and ex.keep_top_fraction(scores, 1.0).all()


# ---------------------------------------------------------------------------
# Exercise 9: temperature_weights, unimax_weights
# ---------------------------------------------------------------------------
def test_temperature_weights_limits():
    sizes = np.array([1.0, 10.0, 100.0])
    assert np.allclose(ex.temperature_weights(sizes, 1.0), sizes / sizes.sum())
    assert np.allclose(ex.temperature_weights(sizes, 2.0), np.sqrt(sizes) / np.sqrt(sizes).sum())
    assert np.allclose(ex.temperature_weights(sizes, 1e9), 1 / 3)


def test_temperature_weights_stable_for_huge_sizes():
    w = ex.temperature_weights([1e12, 5e12, 2e13], tau=0.02)  # (2e13)^50 overflows float64
    assert np.all(np.isfinite(w)) and w.sum() == pytest.approx(1.0), "work in log space: n^(1/tau) overflows"
    assert w[2] > 0.999


def test_unimax_hand_example():
    alloc, p = ex.unimax_weights([1, 10, 100], budget=60, max_epochs=4)
    assert np.allclose(alloc, [4, 28, 28]), "tiny source capped at 4 epochs, the rest split the remainder evenly"
    assert np.allclose(p, np.array([4, 28, 28]) / 60)


def test_unimax_caps_budget_and_order():
    sizes = np.array([500.0, 20.0, 3.0, 80.0, 1000.0])
    alloc, p = ex.unimax_weights(sizes, budget=900, max_epochs=2)
    assert np.all(alloc <= 2 * sizes + 1e-9), "no source repeats more than max_epochs times"
    assert alloc.sum() == pytest.approx(900), "the whole budget is used when the caps allow it"
    alloc_sorted, _ = ex.unimax_weights(np.sort(sizes), budget=900, max_epochs=2)
    assert np.allclose(np.sort(alloc), np.sort(alloc_sorted)), "the result must not depend on input order"
    assert np.allclose(alloc[[2, 1, 3]], [6, 40, 160]) and np.allclose(alloc[[0, 4]], [347, 347])
    big_alloc, big_p = ex.unimax_weights(sizes, budget=1e9, max_epochs=2)
    assert np.allclose(big_p, sizes / sizes.sum()), "when every source is capped, p is proportional"


# ---------------------------------------------------------------------------
# Exercise 10: suffix_array, lcp_array, exact_substring_spans
# ---------------------------------------------------------------------------
def test_suffix_array_banana():
    seq = np.array([ord(c) for c in "banana"])
    assert ex.suffix_array(seq).tolist() == [5, 3, 1, 0, 4, 2], "Lee et al. §4.1.1, 0-based"
    assert ex.lcp_array(seq, ex.suffix_array(seq)).tolist() == [1, 3, 0, 0, 2]


@pytest.mark.parametrize("seed,alphabet,n", [(0, 2, 200), (1, 4, 500), (2, 1, 30)])
def test_suffix_and_lcp_arrays_match_brute_force(seed, alphabet, n):
    seq = _rng(seed).integers(0, alphabet, size=n)
    lst = seq.tolist()
    ref = sorted(range(n), key=lambda i: lst[i:])
    sa = ex.suffix_array(seq)
    assert sa.dtype == np.int64 and sa.tolist() == ref
    lcp = ex.lcp_array(seq, sa)

    def common(i, j):
        h = 0
        while i + h < n and j + h < n and lst[i + h] == lst[j + h]:
            h += 1
        return h

    assert lcp.tolist() == [common(ref[i], ref[i + 1]) for i in range(n - 1)]


def _spans_reference(docs, k):
    counts = {}
    for d in docs:
        for i in range(len(d) - k + 1):
            counts[d[i : i + k]] = counts.get(d[i : i + k], 0) + 1
    out = []
    for d in docs:
        cov = np.zeros(len(d), dtype=bool)
        for i in range(len(d) - k + 1):
            if counts[d[i : i + k]] >= 2:
                cov[i : i + k] = True
        edges = np.diff(np.concatenate([[0], cov.astype(int), [0]]))
        out.append(list(zip(np.nonzero(edges == 1)[0].tolist(), np.nonzero(edges == -1)[0].tolist())))
    return out


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_exact_substring_spans_match_window_counting(seed):
    rng = _rng(seed)
    letters = np.array(list("abcdefgh "))
    docs = ["".join(rng.choice(letters, size=int(rng.integers(60, 120)))) for _ in range(6)]
    planted = "the same boilerplate"
    docs[1] = docs[1][:20] + planted + docs[1][20:]
    docs[4] = planted + docs[4]
    docs[5] = docs[5][:10] + planted + docs[5][10:40] + planted
    got = ex.exact_substring_spans(docs, 12)
    assert got == _spans_reference(docs, 12)
    assert any(s <= 20 and e >= 20 + len(planted) for s, e in got[1]), "the planted repeat must be marked"


def test_exact_substring_spans_do_not_cross_documents():
    docs = ["xxxxhello", "worldyyyy", "qq helloworld qq"]
    got = ex.exact_substring_spans(docs, 8)
    assert got == [[], [], []], "'helloworld' only exists across a document boundary in docs 0-1"
    got = ex.exact_substring_spans(["abcabcabcabc", "zzz"], 6)
    assert got == [[(0, 12)], []], "a repeat inside one document counts (overlapping occurrences too)"
    assert ex.exact_substring_spans(["xyzab", "xyzab"], 6) == [[], []], "each separator must be unique"
    assert ex.exact_substring_spans(["xyzab", "xyzab"], 5) == [[(0, 5)], [(0, 5)]]


# ---------------------------------------------------------------------------
# Debug drill D1: debug_union_find.py
# ---------------------------------------------------------------------------
def test_debug_union_find_demo_keeps_one_per_cluster():
    n, pairs, clusters = dbg_uf.demo()
    keep = dbg_uf.dedup_keep_mask(n, pairs)
    assert np.nonzero(keep)[0].tolist() == sorted(min(c) for c in clusters), (
        "each template's pages are one cluster: keep exactly one per cluster"
    )


@pytest.mark.parametrize("seed", [3, 4])
def test_debug_union_find_matches_connected_components(seed):
    n = 50
    pairs = _random_graph(n, 40, seed)
    ncomp, _ = _components(n, pairs)
    assert dbg_uf.dedup_keep_mask(n, pairs).sum() == ncomp, "a union must link the two roots, not the node"


# ---------------------------------------------------------------------------
# Debug drill D2: debug_hashed_features.py
# ---------------------------------------------------------------------------
def _run_in_fresh_process(code: str, hashseed: str) -> str:
    env = dict(os.environ, PYTHONHASHSEED=hashseed)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.strip()


def _loader(path) -> str:
    return (
        "import importlib.util, json\n"
        f"spec = importlib.util.spec_from_file_location('d2', {str(path)!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
    )


def test_debug_hashed_features_identical_across_processes():
    path = source_path(__file__, "debug_hashed_features")
    code = _loader(path) + "print(json.dumps(m.featurize('the quick brown fox jumps over the lazy dog').tolist()))"
    a, b = _run_in_fresh_process(code, "1"), _run_in_fresh_process(code, "2")
    assert a == b, "the same text must map to the same buckets in every process"


def test_debug_hashed_features_weights_transfer_to_a_new_process(tmp_path):
    texts, y = dbg_hash.make_data(seed=0)
    w, b = dbg_hash.train_logreg(dbg_hash.bag(texts), y)
    path = tmp_path / "weights.json"
    path.write_text(json.dumps({"w": w.tolist(), "b": b}))
    code = _loader(source_path(__file__, "debug_hashed_features")) + f"print(m.score_file({str(path)!r}))"
    auc_fresh = float(_run_in_fresh_process(code, "12345"))
    assert auc_fresh > 0.95, f"AUC {auc_fresh:.3f} in a fresh process: features must not depend on the process"
