"""Week 12 exercises: data extraction, filtering and deduplication.

Replace each `raise NotImplementedError` with your code, then grade yourself:

    pytest weeks/w12 -q                 # all tests (exercises + debug drills)
    pytest weeks/w12 -k minhash         # one exercise
    python check.py weeks/w12           # the gate

Rules: stdlib, NumPy, SciPy and PyTorch only. Read each docstring first: it states
shapes, dtypes, the source equation and the constraints. The exercises get harder
as the numbers go up. Add private helpers as you like. Lecture notes:
weeks/w12/notes.md. Paper guides: papers/fineweb.md and papers/dclm.md.

Honor code: do CS336 A4's own MinHash problem (`minhash_deduplication`) before
Exercises 3-5, and don't open solutions/weeks/w12/ until you have.
"""
from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np
import torch
from scipy.integrate import quad
from torch import nn

# ---------------------------------------------------------------------------
# Given helpers and constants (already implemented: use them, don't edit them)
# ---------------------------------------------------------------------------
MERSENNE31 = (1 << 31) - 1  # the prime P of the universal hash family in Exercise 3

# Characters that count as "terminal punctuation" at the end of a line (Exercise 2).
TERMINAL_PUNCT = (".", "!", "?", "…", '"', "”", "'", "’")

# Gopher (Rae et al. 2021), Appendix A.1.1, Table A1: a document is removed when a
# signal is strictly above its threshold.
GOPHER_REPETITION_THRESHOLDS = {
    "dup_line_frac": 0.30,
    "dup_para_frac": 0.30,
    "dup_line_char_frac": 0.20,
    "dup_para_char_frac": 0.20,
    "top_2gram_char_frac": 0.20,
    "top_3gram_char_frac": 0.18,
    "top_4gram_char_frac": 0.16,
    "dup_5gram_char_frac": 0.15,
    "dup_6gram_char_frac": 0.14,
    "dup_7gram_char_frac": 0.13,
    "dup_8gram_char_frac": 0.12,
    "dup_9gram_char_frac": 0.11,
    "dup_10gram_char_frac": 0.10,
}


def hash_shingle(shingle: tuple[str, ...] | str) -> int:
    """Stable 32-bit hash of a shingle: blake2b of its UTF-8 bytes (words joined by one space).

    Stable means the same value in every process and on every machine. Python's built-in
    hash() of a str is salted per process (PYTHONHASHSEED), so never use it for data
    that outlives the process (debug drill D2).
    """
    if isinstance(shingle, tuple):
        shingle = " ".join(shingle)
    return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=4).digest(), "little")


# ---------------------------------------------------------------------------
# Exercise 1: normalization, word n-grams, Jaccard similarity
# ---------------------------------------------------------------------------
def normalize_text(text: str, numbers: bool = True) -> str:
    """Normalize text before shingling, to raise near-duplicate recall.

    Steps, in this order (the order matters: "3.14" must become one "0"):
        1. Unicode NFD, then drop combining marks (category "Mn"): "Café" -> "Cafe".
        2. Lowercase.
        3. If numbers: replace each run of digits, with optional ".ddd" or ",ddd"
           groups, by "0" ("1,000.50" -> "0", "2026" -> "0"), as datatrove does.
        4. Replace every punctuation or symbol character (Unicode category starting
           with "P" or "S") by a space.
        5. Collapse all whitespace runs to one space and strip the ends.
    Args:
        text: any str.
        numbers: whether to apply step 3.
    Returns:
        The normalized str (possibly empty).
    Notes: notes.md §5.3 (shingles). CS336 A4 §3.2 asks for steps 1, 2, 4, 5.
    """
    raise NotImplementedError("Exercise 1: normalize_text")


def word_ngrams(words: Sequence[str], n: int) -> set[tuple[str, ...]]:
    """The set of word n-grams (shingles) of a token list.

    Args:
        words: list of tokens (for example normalize_text(doc).split()).
        n: shingle length in words, n >= 1.
    Returns:
        A set of n-tuples. A document with 1 <= len(words) < n yields one shingle,
        tuple(words), so short documents can still match; an empty list yields set().
    """
    raise NotImplementedError("Exercise 1: word_ngrams")


def jaccard(a: set, b: set) -> float:
    """Jaccard similarity |a ∩ b| / |a ∪ b|. Two empty sets are identical: return 1.0."""
    raise NotImplementedError("Exercise 1: jaccard")


# ---------------------------------------------------------------------------
# Exercise 2: FineWeb's three custom line filters (Penedo et al. 2024, §3.6)
# ---------------------------------------------------------------------------
def fineweb_line_filters(
    text: str,
    line_punct_thr: float = 0.12,
    short_line_thr: float = 0.67,
    short_line_len: int = 30,
    dup_char_thr: float = 0.10,
) -> dict:
    """FineWeb's custom heuristic filters, with the thresholds of the paper (§3.6).

    Work on lines = [l.strip() for l in text.split("\\n") if l.strip()] (non-empty, stripped).
        line_punct_ratio    = fraction of lines ending with a character in TERMINAL_PUNCT
        short_line_ratio    = fraction of lines with len(line) < short_line_len
        dup_line_char_ratio = (characters in lines that repeat an earlier line) /
                              (characters in all lines); the first occurrence is not counted
    The document is removed ("keep": False) if line_punct_ratio <= line_punct_thr, or
    short_line_ratio >= short_line_thr, or dup_line_char_ratio >= dup_char_thr
    (inclusive comparisons, as the paper states them). A document with no non-empty
    line has all three ratios 0.0 and keep False.
    Returns:
        {"line_punct_ratio": float, "short_line_ratio": float,
         "dup_line_char_ratio": float, "keep": bool}
    Paper: papers/fineweb.md (§3.6). Notes §3.3 compares these with datatrove's code.
    """
    raise NotImplementedError("Exercise 2: fineweb_line_filters")


# ---------------------------------------------------------------------------
# Exercise 3: MinHash signatures with a universal hash family
# ---------------------------------------------------------------------------
def minhash_signatures(shingle_sets: Sequence[set], num_perm: int = 112, seed: int = 1) -> np.ndarray:
    """MinHash signatures (Broder 1997) for a list of shingle sets.

    Hash family h_i(x) = (a_i * x + b_i) mod P with P = MERSENNE31 = 2^31 - 1 and
    x = hash_shingle(s) % P. Draw the parameters exactly like this, so signatures from
    different runs (and different machines) are comparable:
        rng = np.random.default_rng(seed)
        a = rng.integers(1, P, size=num_perm, dtype=np.uint64)
        b = rng.integers(0, P, size=num_perm, dtype=np.uint64)
    signature[d, i] = min over shingles s of document d of h_i(x_s).
    Args:
        shingle_sets: n sets of shingles (tuples of words or strings).
        num_perm: number of hash functions k (FineWeb uses 112 = 14 bands x 8 rows).
        seed: parameter seed; every worker must use the same one.
    Returns:
        (n, num_perm) uint64 array. An empty set gets the sentinel P in every column
        (larger than any real hash value, so it matches nothing except other empty sets).
    Constraints:
        No Python loop over the num_perm hash functions: broadcast (|S|, 1) against
        (1, num_perm). All products stay below 2^63, so uint64 never overflows.
        Pr[sig_A[i] == sig_B[i]] = Jaccard(A, B) (notes §5.3).
    """
    raise NotImplementedError("Exercise 3: minhash_signatures")


# ---------------------------------------------------------------------------
# Exercise 4: the LSH S-curve and choosing (bands, rows)
# ---------------------------------------------------------------------------
def lsh_match_probability(s, bands: int, rows: int) -> np.ndarray:
    """Probability that two documents with Jaccard similarity s share at least one band.

    P(s) = 1 - (1 - s^rows)^bands      (MMDS §3.4.2; FineWeb Appendix E.1)
    Args:
        s: float or array of similarities in [0, 1].
        bands, rows: b bands of r rows each (b * r MinHash values in total).
    Returns:
        float64 array with the shape of s.
    """
    raise NotImplementedError("Exercise 4: lsh_match_probability")


def choose_lsh_params(
    num_perm: int, threshold: float, fp_weight: float = 0.5, fn_weight: float = 0.5
) -> tuple[int, int]:
    """Choose (bands, rows) with bands * rows <= num_perm that best matches a threshold.

    Minimize  fp_weight * ∫_0^t P(s) ds  +  fn_weight * ∫_t^1 (1 - P(s)) ds
    (the area of false positives below t plus false negatives above t), computing
    each integral with scipy.integrate.quad. Search bands = 1..num_perm and, for each,
    rows = 1..num_perm // bands, in that order, and keep the first strict minimum.
    Returns:
        (bands, rows)
    Notes: notes §5.4. This is the rule datasketch's MinHashLSH uses.
    """
    raise NotImplementedError("Exercise 4: choose_lsh_params")


# ---------------------------------------------------------------------------
# Exercise 5: LSH buckets -> candidate pairs -> clusters (union-find)
# ---------------------------------------------------------------------------
def lsh_candidate_pairs(signatures: np.ndarray, bands: int, rows: int) -> set[tuple[int, int]]:
    """All document pairs that agree on every row of at least one band.

    Band j is columns [j*rows, (j+1)*rows). Two documents fall in the same bucket of
    band j when those columns are identical. Buckets of different bands are separate:
    equal values in band 0 of one document and band 1 of another are not a match.
    Args:
        signatures: (n, k) MinHash matrix with bands * rows <= k (extra columns unused).
        bands, rows: the LSH layout.
    Returns:
        A set of (i, j) with i < j.
    """
    raise NotImplementedError("Exercise 5: lsh_candidate_pairs")


def dedup_keep_mask(n: int, pairs: Iterable[tuple[int, int]]) -> np.ndarray:
    """Transitive clustering of duplicate pairs; keep the lowest index of each cluster.

    If (a, b) and (b, c) are pairs, a, b and c form one cluster even when (a, c) isn't
    a pair (FineWeb §3.4). Use union-find (disjoint sets) with path compression.
    Args:
        n: number of documents; pairs: (i, j) index pairs in [0, n).
    Returns:
        (n,) bool array, True for the documents to keep: exactly one per cluster (its
        smallest index), and every document that appears in no pair.
    """
    raise NotImplementedError("Exercise 5: dedup_keep_mask")


# ---------------------------------------------------------------------------
# Exercise 6: Gopher repetition signals (Rae et al. 2021, Appendix A.1.1, Table A1)
# ---------------------------------------------------------------------------
def gopher_repetition_signals(text: str) -> dict[str, float]:
    """The 13 repetition measurements of Gopher's Table A1.

    Units:
        lines      = [l.strip() for l in text.split("\\n") if l.strip()]
        paragraphs = [p.strip() for p in re.split(r"\\n\\s*\\n", text) if p.strip()]
        words      = text.split()
    For lines and for paragraphs U:
        dup_*_frac      = (# units equal to an earlier unit) / len(U)
        dup_*_char_frac = (characters in those repeated units) / (characters in all units)
    For n in 2..4, "top_{n}gram_char_frac": take the most frequent word n-gram (count c).
        If c == 1 the value is 0.0. Otherwise it is the fraction of word characters
        (sum of len(w) over all words, spaces not counted) covered by the occurrences
        of that n-gram, each word counted once even where occurrences overlap. If
        several n-grams share the top count, take the largest such fraction.
    For n in 5..10, "dup_{n}gram_char_frac": the fraction of word characters covered
        by every occurrence of every n-gram that occurs at least twice, each word
        counted once ("taking care not to count characters that occur in overlapping
        n-grams more than once").
    Every value is 0.0 when its units are empty. Keys are exactly those of
    GOPHER_REPETITION_THRESHOLDS.
    Paper: Rae et al. 2021, Appendix A.1.1 (notes §3.2). datatrove counts differently
    (see the notes): follow this docstring.
    """
    raise NotImplementedError("Exercise 6: gopher_repetition_signals")


def gopher_repetition_keep(text: str) -> bool:
    """True when no signal of gopher_repetition_signals is above its Table A1 threshold."""
    raise NotImplementedError("Exercise 6: gopher_repetition_keep")


# ---------------------------------------------------------------------------
# Exercise 7: a Bloom filter for exact deduplication (DCLM Appendix L)
# ---------------------------------------------------------------------------
def bloom_params(n_items: int, fpr: float) -> tuple[int, int]:
    """Bit count m and hash count k for n_items at false-positive rate fpr.

    m = ceil(-n ln(fpr) / (ln 2)^2),  k = max(1, round((m / n) ln 2)).
    At the optimum k = -ln(fpr) / ln 2 (DCLM Appendix L). Derivation: notes §5.2.
    Returns:
        (m_bits, k), both int.
    """
    raise NotImplementedError("Exercise 7: bloom_params")


def bloom_false_positive_rate(m_bits: int, n_items: int, k: int) -> float:
    """Expected false-positive rate after inserting n_items: (1 - exp(-k n / m))^k."""
    raise NotImplementedError("Exercise 7: bloom_false_positive_rate")


class BloomFilter:
    """A Bloom filter over strings with Kirsch-Mitzenmacher double hashing.

    positions(item): d = blake2b(item.encode("utf-8"), digest_size=16, salt=seed as 16
    little-endian bytes).digest(); h1 = int.from_bytes(d[:8], "little");
    h2 = int.from_bytes(d[8:], "little") | 1 (odd, never 0); position i is
    (h1 + i * h2) % m_bits for i = 0..k-1 (Python ints: no overflow).
    The bit array is a numpy bool array of length m_bits. __init__ is given.
    """

    def __init__(self, m_bits: int, k: int, seed: int = 0) -> None:
        self.m_bits, self.k = int(m_bits), int(k)
        self._salt = int(seed).to_bytes(16, "little")
        self.bits = np.zeros(self.m_bits, dtype=bool)

    def positions(self, item: str) -> np.ndarray:
        """(k,) int64 array of bit positions for one item (see the class docstring)."""
        raise NotImplementedError("Exercise 7: BloomFilter.positions")

    def add(self, items: Iterable[str]) -> None:
        """Insert every item."""
        raise NotImplementedError("Exercise 7: BloomFilter.add")

    def contains(self, items: Iterable[str]) -> np.ndarray:
        """(len(items),) bool array: True if an item may have been added (never a false negative)."""
        raise NotImplementedError("Exercise 7: BloomFilter.contains")

    def add_if_new(self, item: str) -> bool:
        """Streaming dedup in one call: return True (and insert) if item was not already present."""
        raise NotImplementedError("Exercise 7: BloomFilter.add_if_new")


# ---------------------------------------------------------------------------
# Exercise 8: a fastText-style quality classifier (DCLM §4.4)
# ---------------------------------------------------------------------------
def hashed_ngram_ids(text: str, n_buckets: int) -> np.ndarray:
    """Hashed unigram and bigram ids, the features of a fastText classifier.

    words = text.lower().split(); grams = all unigrams in order, then all bigrams
    ("w1 w2", one space) in order; id(g) = int.from_bytes(blake2b(g.encode("utf-8"),
    digest_size=8).digest(), "little") % n_buckets.
    Returns:
        (len(grams),) int64 array (empty for empty text).
    """
    raise NotImplementedError("Exercise 8: hashed_ngram_ids")


class FastTextClassifier(nn.Module):
    """Mean of hashed n-gram embeddings followed by one linear unit (a logit). __init__ is given."""

    def __init__(self, n_buckets: int, dim: int = 16) -> None:
        super().__init__()
        self.n_buckets = n_buckets
        self.emb = nn.EmbeddingBag(n_buckets, dim, mode="mean")
        self.out = nn.Linear(dim, 1)

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """ids: (total,) int64; offsets: (B,) int64 start of each bag. Returns (B,) logits."""
        raise NotImplementedError("Exercise 8: FastTextClassifier.forward")


def train_quality_classifier(
    pos_texts: Sequence[str],
    neg_texts: Sequence[str],
    n_buckets: int = 2**16,
    dim: int = 16,
    epochs: int = 10,
    lr: float = 0.05,
    batch_size: int = 32,
    seed: int = 0,
) -> FastTextClassifier:
    """Train a FastTextClassifier: label 1 for pos_texts, 0 for neg_texts.

    Minibatch Adam on the binary cross-entropy of the logits, shuffling each epoch with
    torch.Generator().manual_seed(seed); initialize with torch.manual_seed(seed) so the
    result is deterministic. DCLM trains this on about 400k documents (OH-2.5 + ELI5
    positives, random RefinedWeb-style negatives) with fastText itself.
    Returns:
        The trained model in eval mode.
    """
    raise NotImplementedError("Exercise 8: train_quality_classifier")


@torch.no_grad()
def quality_scores(model: FastTextClassifier, texts: Sequence[str]) -> np.ndarray:
    """(len(texts),) float64 probabilities sigmoid(logit) in (0, 1)."""
    raise NotImplementedError("Exercise 8: quality_scores")


def keep_top_fraction(scores: np.ndarray, frac: float) -> np.ndarray:
    """Bool mask keeping the round(frac * n) highest scores (DCLM keeps the top 10%).

    Ties are broken by index: the earlier document wins. Use a stable sort.
    """
    raise NotImplementedError("Exercise 8: keep_top_fraction")


# ---------------------------------------------------------------------------
# Exercise 9: data mixtures: temperature sampling and UniMax
# ---------------------------------------------------------------------------
def temperature_weights(sizes: Sequence[float], tau: float) -> np.ndarray:
    """Sampling weights p_i ∝ n_i^(1/tau) over sources of sizes n_i (tokens).

    tau = 1 is proportional sampling, tau -> infinity is uniform, tau < 1 sharpens
    toward the biggest source. Returns a float64 array that sums to 1.
    """
    raise NotImplementedError("Exercise 9: temperature_weights")


def unimax_weights(sizes: Sequence[float], budget: float, max_epochs: float) -> tuple[np.ndarray, np.ndarray]:
    """UniMax (Chung et al. 2023, Algorithm 1): uniform budget, capped at max_epochs per source.

    Visit sources from smallest to largest (stable order for equal sizes). Each gets
    the remaining budget divided by the number of sources still to visit, unless that
    exceeds max_epochs * size, in which case it gets max_epochs * size; subtract and
    move on. p = allocation / allocation.sum().
    Args:
        sizes: tokens per source, in any order. budget: total training tokens.
        max_epochs: the cap N on repeats of any source.
    Returns:
        (allocation, p): float64 arrays in the input order.
    """
    raise NotImplementedError("Exercise 9: unimax_weights")


# ---------------------------------------------------------------------------
# Exercise 10: exact-substring duplicates with a suffix array (Lee et al. 2021, §4.1)
# ---------------------------------------------------------------------------
def suffix_array(seq: np.ndarray) -> np.ndarray:
    """Suffix array of an integer sequence: the start indices of its suffixes in sorted order.

    Example: "banana" -> [5, 3, 1, 0, 4, 2] (Lee et al. §4.1.1 give the 1-based
    (6 4 2 1 5 3)). A suffix that is a prefix of another sorts first.
    Args:
        seq: (n,) integer array.
    Returns:
        (n,) int64 array.
    Constraints:
        Prefix doubling with NumPy sorts, O(n log^2 n): no Python loop over positions.
    """
    raise NotImplementedError("Exercise 10: suffix_array")


def lcp_array(seq: np.ndarray, sa: np.ndarray) -> np.ndarray:
    """Kasai's algorithm: lcp[i] = length of the longest common prefix of suffixes sa[i], sa[i+1].

    Returns:
        (max(n - 1, 0),) int64 array. O(n): one pass with the "h decreases by at most 1" trick.
    """
    raise NotImplementedError("Exercise 10: lcp_array")


def exact_substring_spans(docs: Sequence[str], min_len: int) -> list[list[tuple[int, int]]]:
    """Character spans that belong to a substring of length >= min_len occurring twice or more.

    Concatenate the documents' code points with a unique separator after each document
    (0x110000 + doc index, outside Unicode, so no match can cross a document boundary),
    build the suffix array and the LCP array, and mark [p, p + lcp) for both suffixes of
    every adjacent pair with lcp >= min_len. Repeats inside one document count too.
    Every occurrence is marked; which copy to keep is a separate policy (Lee et al.
    remove the substring from one of the two examples).
    Args:
        docs: list of str. min_len: Lee et al. use 50 tokens; here it is characters.
    Returns:
        One list per document of merged, sorted, half-open (start, end) character spans.
    Paper: Lee et al. 2021 §4.1 (skim card in the README); notes §5.6.
    """
    raise NotImplementedError("Exercise 10: exact_substring_spans")
