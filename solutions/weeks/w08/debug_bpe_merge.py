r"""Debug drill D1 (fixed): BPE learned on space-separated symbol strings.

The bug: merge_vocab used str.replace(" ".join(pair), "".join(pair)), which
matches substrings, not symbols. After ("l", "ow") the word "low" is stored as
"low </w>"; the next merge ("ow", "</w>") looks for "ow </w>", finds it inside
"low </w>", and writes "low</w>", a symbol no learned merge produces. It only
fires when a symbol ends with the pair's first symbol (or starts with its second),
so the paper's toy corpus never triggers it. Segmentation replays the same
function, so learner and segmenter agree with each other and the bug survives a
"train and re-segment" self-check. Fix: match the pair only at symbol boundaries,
with the paper's regex (?<!\S)a b(?!\S) (or keep words as tuples of symbols,
as Exercise 3 does).
"""
from __future__ import annotations

import re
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
    # FIX: match whole symbols only (whitespace or a string end on both sides), not substrings.
    pattern = re.compile(r"(?<!\S)" + re.escape(" ".join(pair)) + r"(?!\S)")
    return {pattern.sub("".join(pair), word): freq for word, freq in vocab.items()}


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
