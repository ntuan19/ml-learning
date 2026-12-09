"""Debug drill D1: BPE learned on space-separated symbol strings.

Setting: this is the compact style of the code in Sennrich et al. (2016),
Figure 1. A word is stored as one string of space-separated symbols
("l o w </w>"), and a merge rewrites those strings.

Symptom: on the corpus {"low": 4, "now": 5, "lower": 8} with 6 merges, the
learned vocabulary contains the symbol "low</w>" although the merge
("low", "</w>") was never learned, and segment("low") returns one symbol. The
paper's toy corpus {"low", "lower", "newest", "widest"} gives the expected
merges, so the bug hides on the usual example. Find the one silent bug and fix
it. Run `python weeks/w08/debug_bpe_merge.py` to see it.
"""
from __future__ import annotations

from collections import defaultdict


def get_stats(vocab: dict[str, int]) -> dict[tuple[str, str], int]:
    """Frequency-weighted counts of adjacent symbol pairs."""
    pairs: dict[tuple[str, str], int] = defaultdict(int)
    for word, freq in vocab.items():
        symbols = word.split()
        for a, b in zip(symbols, symbols[1:]):
            pairs[a, b] += freq
    return pairs


def merge_vocab(pair: tuple[str, str], vocab: dict[str, int]) -> dict[str, int]:
    """Replace every occurrence of the symbol pair `pair` by the merged symbol."""
    bigram = " ".join(pair)
    return {word.replace(bigram, "".join(pair)): freq for word, freq in vocab.items()}


def learn_bpe(word_freqs: dict[str, int], num_merges: int) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Merges in the order learned (ties: lexicographically greatest pair) and the final vocab."""
    vocab = {" ".join(word) + " </w>": freq for word, freq in word_freqs.items()}
    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        stats = get_stats(vocab)
        if not stats:
            break
        best = max(stats, key=lambda p: (stats[p], p))
        merges.append(best)
        vocab = merge_vocab(best, vocab)
    return merges, vocab


def segment(word: str, merges: list[tuple[str, str]]) -> list[str]:
    """Segment a word by replaying the merges in order."""
    vocab = {" ".join(word) + " </w>": 1}
    for pair in merges:
        vocab = merge_vocab(pair, vocab)
    return next(iter(vocab)).split()


if __name__ == "__main__":
    merges, vocab = learn_bpe({"low": 4, "now": 5, "lower": 8}, 6)
    print("merges:", merges)
    print("vocab: ", vocab)
    made = {a + b for a, b in merges}
    stray = sorted({s for w in vocab for s in w.split() if len(s) > 1 and s != "</w>" and s not in made})
    print("symbols no merge produced:", stray, "  (expected: [])")
    print("segment('low'):", segment("low", merges), "  (expected: ['low', '</w>'])")
