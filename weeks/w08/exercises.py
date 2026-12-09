"""Week 8 exercises: tokenizers and the Transformer LM, beyond CS336 Assignment 1.

Assignment 1 has you build byte-level BPE and the Transformer modules. These
exercises cover the parts it leaves out: the original BPE paper, BPE-dropout,
the unigram-LM tokenizer (Viterbi and EM), tokenizer-independent metrics,
streaming detokenization, token healing, entropy patching (BLT), GPT-2's scaled
residual initialization, and packed-sequence (document-masked) attention.
None of them repeats an Assignment 1 test, so solving them gives nothing away.

Implement each function, then grade yourself:

    pytest weeks/w08 -q              # all tests (exercises + debug drills)
    pytest weeks/w08 -k sennrich     # one exercise
    python check.py weeks/w08        # the gate

Rules: Python, NumPy and PyTorch only. Read the docstring first: it states the
shapes, the source equation and the constraints. The exercises get harder as the
numbers go up. Lecture notes: weeks/w08/notes.md. Paper guides:
papers/bpe-sennrich.md and papers/gpt2.md.
"""
from __future__ import annotations

import math  # noqa: F401  (you will want it)
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EOW = "</w>"  # Sennrich et al.'s end-of-word symbol (Algorithm 1)


# ---------------------------------------------------------------------------
# Exercise 1: tokenizer-agnostic language-model metrics
# ---------------------------------------------------------------------------
def lm_metrics(token_nll: np.ndarray, token_num_bytes: np.ndarray) -> dict[str, float]:
    """Loss, perplexity, bits per byte and compression from per-token losses.

    Args:
        token_nll: (n,) per-token negative log-likelihoods -ln p(x_t | x_<t), in nats.
        token_num_bytes: (n,) number of UTF-8 bytes each token decodes to.
    Returns:
        A dict of Python floats:
          "loss":            mean NLL per token (nats), the number training curves show;
          "perplexity":      exp(loss);
          "bits_per_byte":   total NLL / (ln 2 * total bytes);
          "bytes_per_token": total bytes / n (the tokenizer's compression ratio).
        Only bits_per_byte can be compared across tokenizers: the total NLL of a
        text is -ln p(text) whatever the segmentation, while n is not.
    Raises:
        ValueError if there are no tokens or the tokens cover zero bytes.
    Notes: notes.md §8 (metrics).
    """
    raise NotImplementedError("Exercise 1: lm_metrics")


# ---------------------------------------------------------------------------
# Exercise 2: streaming detokenizer (incremental UTF-8)
# ---------------------------------------------------------------------------
class StreamingDetokenizer:
    """Turn a stream of token ids into text, emitting each character as soon as it is complete.

    A byte-level BPE token can end in the middle of a UTF-8 character (an emoji
    is 4 bytes and may be split over 2 tokens), so decoding each token on its own
    prints U+FFFD garbage. This class buffers only what it must.

    Contract:
        push(token_id) appends vocab[token_id] to the pending bytes and returns
        every character that is now final. It holds back the trailing bytes only
        when they are an unfinished character: the last byte that is not a
        continuation byte (0x80-0xBF) is a lead byte declaring a longer sequence
        (0xC2-0xDF: 2 bytes, 0xE0-0xEF: 3, 0xF0-0xF4: 4) and fewer bytes than that
        have arrived. Anything else, valid or not, is decoded at once with
        bytes.decode("utf-8", errors="replace").
        flush() decodes and returns whatever is still held (end of generation).
    Invariant:
        "".join(push(i) for i in ids) + flush()
            == b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")
    Constraint:
        Write the byte logic yourself. The standard library has an incremental
        decoder (codecs.getincrementaldecoder); use it afterwards to check yourself.
    Notes: notes.md §2 (UTF-8) and §6 (decoding).
    """

    def __init__(self, vocab: dict[int, bytes]):
        raise NotImplementedError("Exercise 2: StreamingDetokenizer")

    def push(self, token_id: int) -> str:
        raise NotImplementedError("Exercise 2: StreamingDetokenizer.push")

    def flush(self) -> str:
        raise NotImplementedError("Exercise 2: StreamingDetokenizer.flush")


# ---------------------------------------------------------------------------
# Exercise 3: BPE exactly as in Sennrich et al. (2016), Algorithm 1
# ---------------------------------------------------------------------------
def learn_bpe_sennrich(word_freqs: dict[str, int], num_merges: int) -> list[tuple[str, str]]:
    """Learn BPE merges from a word-frequency table, as in the paper.

    Args:
        word_freqs: word -> corpus frequency (words contain no spaces).
        num_merges: number of merge operations to learn.
    Returns:
        The merges in the order learned, each a pair of symbols (a, b).
    Algorithm (Sennrich et al., Algorithm 1):
        Write each word as its characters followed by the separate symbol "</w>"
        ("low" -> l, o, w, </w>). Each iteration counts every adjacent symbol pair,
        weighted by word frequency, picks the most frequent pair (a, b), and
        replaces every occurrence of a followed by b with the single symbol a + b
        (non-overlapping, scanning left to right). Ties go to the lexicographically
        greatest pair (Python tuple order), the rule Assignment 1 uses; the paper's
        code takes whichever pair its dict yields first. Stop early when no word has
        two symbols left.
    Notes: notes.md §3 (BPE as Sennrich wrote it). Paper guide: papers/bpe-sennrich.md.
    """
    raise NotImplementedError("Exercise 3: learn_bpe_sennrich")


def segment_sennrich(word: str, merges: list[tuple[str, str]]) -> list[str]:
    """Segment one word, seen or unseen, by replaying the merges in the order learned.

    Args:
        word: a word without spaces.
        merges: output of learn_bpe_sennrich (or the paper's Figure 1 list).
    Returns:
        The final symbols; they concatenate to word + "</w>".
    Notes: notes.md §3.
    """
    raise NotImplementedError("Exercise 3: segment_sennrich")


# ---------------------------------------------------------------------------
# Exercise 4: BPE-dropout (Provilkov et al., 2020, Algorithm 1)
# ---------------------------------------------------------------------------
def bpe_dropout_encode(
    word: bytes, ranks: dict[tuple[bytes, bytes], int], p: float, rng: random.Random
) -> list[bytes]:
    """Segment one pre-token with BPE-dropout.

    Args:
        word: the pre-token's UTF-8 bytes.
        ranks: merge -> priority (0 = learned first = applied first).
        p: dropout probability in [0, 1].
        rng: the only source of randomness you may use.
    Returns:
        The segments as bytes objects; they concatenate to `word`.
    Algorithm:
        Start from single bytes. In each step, every adjacent position whose pair is
        in `ranks` is a candidate; drop each candidate independently with
        probability p. If no candidate survives, stop. Otherwise apply the surviving
        candidate with the lowest rank (leftmost on ties) and repeat.
        With p = 0 this is ordinary BPE encoding; with p = 1 it returns single bytes.
    Notes: notes.md §7 (BPE-dropout).
    """
    raise NotImplementedError("Exercise 4: bpe_dropout_encode")


# ---------------------------------------------------------------------------
# Exercise 5: token healing
# ---------------------------------------------------------------------------
def heal_last_token(
    ids: list[int], vocab: dict[int, bytes], special_ids: frozenset[int] = frozenset()
) -> tuple[list[int], torch.Tensor]:
    """Back off the prompt's last token and constrain the next token to extend it.

    A prompt that ends mid-word (or with "http:") was cut at a token boundary the
    model rarely saw in training. Token healing drops the last token and lets the
    model regenerate it, restricted to tokens that start with the dropped bytes.

    Args:
        ids: the encoded prompt.
        vocab: token id -> bytes, ids 0..V-1.
        special_ids: ids of special tokens; they never take part in healing.
    Returns:
        (prompt_ids, allowed). If ids is non-empty and its last id is not special:
        prompt_ids = ids[:-1] and allowed is a (V,) bool tensor, True exactly for
        the non-special tokens whose bytes start with vocab[ids[-1]] (the dropped
        token itself included). Otherwise: a copy of ids and an all-True mask.
    Notes: notes.md §6 (token healing).
    """
    raise NotImplementedError("Exercise 5: heal_last_token")


# ---------------------------------------------------------------------------
# Exercise 6: entropy patching (Byte Latent Transformer, Pagnoni et al., 2024)
# ---------------------------------------------------------------------------
def entropy_patch_starts(
    probs: np.ndarray, theta: float, mode: str = "global"
) -> tuple[np.ndarray, np.ndarray]:
    """Patch boundaries from next-byte entropies (BLT section 2.3).

    Args:
        probs: (n, V) row i is a small byte LM's distribution p(x_i | x_<i) over the
            V possible values of byte i. Rows sum to 1 and may contain exact zeros.
        theta: the threshold.
        mode: "global"     byte i starts a patch if H(x_i) > theta;
              "monotonic"  byte i starts a patch if H(x_i) - H(x_{i-1}) > theta.
    Returns:
        (starts, H): starts is a sorted int64 array of the patch start indices and
        always contains 0 (when n > 0); H is the (n,) float64 entropy in nats,
        H(x_i) = -sum_v p log p with 0 log 0 = 0 (no nan, no warnings).
    Raises:
        ValueError for any other mode.
    Notes: notes.md §9 (BLT). Both rules decide byte i from bytes <= i only, which
    is what lets BLT patch while it generates.
    """
    raise NotImplementedError("Exercise 6: entropy_patch_starts")


# ---------------------------------------------------------------------------
# Exercise 7: GPT-2's scaled residual initialization (Radford et al., 2019, section 2.3)
# The model is provided; only gpt2_init_ is the exercise.
# ---------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        self.c_proj = nn.Linear(d_model, d_model)    # writes into the residual stream

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=-1)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.c_fc = nn.Linear(d_model, 4 * d_model)
        self.c_proj = nn.Linear(4 * d_model, d_model)  # writes into the residual stream

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))   # pre-norm: LayerNorm at the input of each sub-block
        return x + self.mlp(self.ln_2(x))


class TinyGPT(nn.Module):
    """A GPT-2-style decoder (provided, not an exercise): pre-norm blocks, learned positions, tied embeddings."""

    def __init__(self, vocab_size: int, context_length: int, d_model: int, n_layer: int, n_head: int):
        super().__init__()
        self.n_layer = n_layer
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(context_length, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_head) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d_model)             # the extra LayerNorm after the last block
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight         # weight tying, as in GPT-2

    def forward(self, ids: torch.Tensor, return_residuals: bool = False):
        T = ids.shape[1]
        x = self.wte(ids) + self.wpe(torch.arange(T, device=ids.device))
        residuals = [x]
        for block in self.blocks:
            x = block(x)
            residuals.append(x)
        logits = self.lm_head(self.ln_f(x))
        return (logits, residuals) if return_residuals else logits


@torch.no_grad()
def gpt2_init_(model: TinyGPT, std: float = 0.02) -> None:
    """Initialize `model` in place the GPT-2 way.

    Rules:
        - every nn.Linear weight ~ N(0, std^2), except the weights of modules whose
          name ends in "c_proj" (the two projections that write into the residual
          stream), which get std / sqrt(N) with N = 2 * model.n_layer residual layers;
        - every Linear bias = 0;
        - wte and wpe ~ N(0, std^2);
        - every LayerNorm: weight = 1, bias = 0;
        - lm_head must still be the same Parameter object as wte (tying survives).
    Why: each block adds two residual branches; without the 1/sqrt(N) the variance
    of the residual stream grows linearly with depth. See the paper's section 2.3.
    Notes: notes.md §11 (initialization). Paper guide: papers/gpt2.md.
    """
    raise NotImplementedError("Exercise 7: gpt2_init_")


# ---------------------------------------------------------------------------
# Exercise 8: unigram LM tokenizer, Viterbi segmentation (Kudo, 2018, eq. 7)
# ---------------------------------------------------------------------------
def unigram_viterbi(text: str, logp: dict[str, float]) -> tuple[list[str], float]:
    """Most probable segmentation of `text` under a unigram LM over pieces.

    Args:
        text: the string to segment ("" is allowed).
        logp: piece -> log probability; -inf marks a pruned piece (never use it).
    Returns:
        (pieces, score): pieces concatenate to text and maximize
        score = sum(logp[u] for u in pieces). Any optimal segmentation is accepted.
    Raises:
        ValueError if no segmentation exists.
    Constraints:
        Dynamic programming over end positions, O(len(text) * L) piece lookups with
        L the longest piece; a 5,000-character text must take well under a second.
    Notes: notes.md §7 (unigram LM).
    """
    raise NotImplementedError("Exercise 8: unigram_viterbi")


# ---------------------------------------------------------------------------
# Exercise 9: packed sequences, document masking and position ids
# ---------------------------------------------------------------------------
def packed_position_ids(doc_ids: torch.Tensor) -> torch.Tensor:
    """Position of every token inside its own document; 0 for padding.

    Args:
        doc_ids: (B, T) int64. Each document is one contiguous run of the same
            non-negative id (adjacent documents have different ids); -1 is padding.
    Returns:
        (B, T) int64, e.g. [[0, 0, 0, 1, 1, 2, -1, -1]] -> [[0, 1, 2, 0, 1, 0, 0, 0]].
    Constraint: no Python loops over B or T (torch.cummax helps).
    Notes: notes.md §12 (packing).
    """
    raise NotImplementedError("Exercise 9: packed_position_ids")


def packed_causal_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, doc_ids: torch.Tensor, window: int | None = None
) -> torch.Tensor:
    """Causal attention that never crosses a document boundary inside a packed row.

    Args:
        q, k, v: (B, H, T, D).
        doc_ids: (B, T) as in packed_position_ids.
        window: if given, query i sees only keys with i - j < window (sliding window).
    Returns:
        (B, H, T, D): softmax(q k^T / sqrt(D) + mask) v, where query i may attend key
        j only if doc_ids[b, i] == doc_ids[b, j] >= 0, j <= i, and the window allows
        it. Padding queries attend to nothing: their output rows are 0, and the
        output and its gradients contain no nan.
    Constraint: build one boolean (B, 1, T, T) mask by broadcasting; no Python loops.
    Notes: notes.md §12.
    """
    raise NotImplementedError("Exercise 9: packed_causal_attention")


# ---------------------------------------------------------------------------
# Exercise 10: one EM step for the unigram LM tokenizer (Kudo, 2018, section 3.2)
# ---------------------------------------------------------------------------
def unigram_em_step(
    corpus: dict[str, int], logp: dict[str, float]
) -> tuple[dict[str, float], float]:
    """One EM step: expected piece counts by forward-backward, then renormalize.

    Args:
        corpus: word -> count.
        logp: piece -> log probability (-inf for pruned pieces).
    Returns:
        (new_logp, loglik):
          new_logp has the same keys; new_logp[u] = log(c_u / sum_v c_v), where c_u
            is the expected number of times piece u occurs, summing over words
            (times their counts) and over each word's segmentations weighted by
            their posterior probability. Pieces with c_u = 0 get -inf.
          loglik = sum_w count_w * log sum_{segmentations s of w} prod_{u in s} p(u),
            computed with the input logp (the quantity EM never decreases).
    Raises:
        ValueError if some word has no segmentation.
    Constraints:
        Forward-backward in log space; never enumerate segmentations (a word has
        exponentially many). Probabilities of a 1,000-character word underflow
        float64, so work with log-sum-exp throughout.
    Notes: notes.md §7 (unigram LM, EM derivation).
    """
    raise NotImplementedError("Exercise 10: unigram_em_step")
