"""Week 8 reference solutions: tokenizers and the Transformer LM, beyond CS336 A1.

Each function matches the stub in weeks/w08/exercises.py. The comments mark the
lines that carry the idea; the docstrings are kept identical to the stubs.
"""
from __future__ import annotations

import math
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
    nll = np.asarray(token_nll, dtype=np.float64)
    nbytes = np.asarray(token_num_bytes, dtype=np.float64)
    if nll.size == 0 or nbytes.sum() <= 0:
        raise ValueError("need at least one token and at least one byte")
    total_nll = nll.sum()                       # -ln p(text), in nats (chain rule: losses add)
    loss = total_nll / nll.size                 # nats per token: depends on the tokenizer
    return {
        "loss": float(loss),
        "perplexity": float(math.exp(loss)),
        # bits per byte: -log2 p(text) / bytes. The numerator is the same for every
        # tokenizer that can encode the text, so BPB compares models across vocabularies.
        "bits_per_byte": float(total_nll / (math.log(2.0) * nbytes.sum())),
        "bytes_per_token": float(nbytes.sum() / nll.size),
    }


# ---------------------------------------------------------------------------
# Exercise 2: streaming detokenizer (incremental UTF-8)
# ---------------------------------------------------------------------------
def _utf8_seq_len(lead: int) -> int:
    """Declared length of a UTF-8 sequence from its lead byte; 0 if not a valid lead."""
    if lead < 0x80:
        return 1
    if 0xC2 <= lead <= 0xDF:
        return 2
    if 0xE0 <= lead <= 0xEF:
        return 3
    if 0xF0 <= lead <= 0xF4:
        return 4
    return 0  # continuation byte (0x80-0xBF) or a byte that never starts a character (C0, C1, F5-FF)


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
        self.vocab = vocab
        self.pending = b""

    def _incomplete_tail(self, buf: bytes) -> int:
        """Length of the trailing bytes that could still become a valid character."""
        # A character is at most 4 bytes, so only the last 3 bytes can be an unfinished one,
        # and an unfinished character starts at the last byte that is not a continuation byte.
        for k in range(1, min(3, len(buf)) + 1):
            if not 0x80 <= buf[-k] <= 0xBF:
                return k if _utf8_seq_len(buf[-k]) > k else 0  # the lead promises more bytes
        return 0

    def push(self, token_id: int) -> str:
        buf = self.pending + self.vocab[token_id]
        k = self._incomplete_tail(buf)
        ready, self.pending = (buf[:-k], buf[-k:]) if k else (buf, b"")
        # `ready` ends where the full decode also has a boundary (a complete character, or
        # bytes no continuation can repair), so decoding it now gives what a full decode would.
        # codecs.getincrementaldecoder("utf-8")(errors="replace") does the same job; it differs
        # only in when it reports a few invalid sequences, never in the final text.
        return ready.decode("utf-8", errors="replace")

    def flush(self) -> str:
        out, self.pending = self.pending.decode("utf-8", errors="replace"), b""
        return out


# ---------------------------------------------------------------------------
# Exercise 3: BPE exactly as in Sennrich et al. (2016), Algorithm 1
# ---------------------------------------------------------------------------
def _merge_word(symbols: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    """Replace every non-overlapping occurrence of `pair`, scanning left to right."""
    a, b = pair
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return tuple(out)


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
    # Words are tuples of symbols, so a merge can never match across a symbol boundary
    # (the bug in debug drill D1, which edits space-joined strings instead).
    vocab = {tuple(w) + (EOW,): n for w, n in word_freqs.items()}
    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        pairs: dict[tuple[str, str], int] = {}
        for sym, n in vocab.items():
            for pair in zip(sym, sym[1:]):
                pairs[pair] = pairs.get(pair, 0) + n
        if not pairs:
            break
        best = max(pairs, key=lambda p: (pairs[p], p))  # count first, then lexicographically greatest
        merges.append(best)
        vocab = {_merge_word(sym, best): n for sym, n in vocab.items()}
    return merges


def segment_sennrich(word: str, merges: list[tuple[str, str]]) -> list[str]:
    """Segment one word, seen or unseen, by replaying the merges in the order learned.

    Args:
        word: a word without spaces.
        merges: output of learn_bpe_sennrich (or the paper's Figure 1 list).
    Returns:
        The final symbols; they concatenate to word + "</w>".
    Notes: notes.md §3.
    """
    sym = tuple(word) + (EOW,)
    for pair in merges:
        if len(sym) == 1:
            break
        sym = _merge_word(sym, pair)
    return list(sym)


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
    sym = [bytes([b]) for b in word]
    while len(sym) > 1:
        # Every occurrence of every known pair is a candidate, dropped independently with prob. p.
        candidates = [
            (ranks[(sym[i], sym[i + 1])], i)
            for i in range(len(sym) - 1)
            if (sym[i], sym[i + 1]) in ranks and rng.random() >= p
        ]
        if not candidates:
            break                                   # all merges dropped this round: stop
        _, i = min(candidates)                      # highest priority = lowest rank, then leftmost
        sym[i : i + 2] = [sym[i] + sym[i + 1]]
    return sym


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
    size = max(vocab) + 1
    if not ids or ids[-1] in special_ids:
        return list(ids), torch.ones(size, dtype=torch.bool)   # nothing to heal
    prefix = vocab[ids[-1]]
    allowed = torch.zeros(size, dtype=torch.bool)
    for t, b in vocab.items():
        if t not in special_ids and b.startswith(prefix):
            allowed[t] = True                       # includes the removed token itself
    return list(ids[:-1]), allowed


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
    p = np.asarray(probs, dtype=np.float64)
    # H(x_i) = -sum_v p log p, with 0 log 0 = 0 (np.where avoids log(0) = -inf * 0 = nan).
    plogp = np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)
    H = -plogp.sum(axis=-1)
    if mode == "global":
        is_start = H > theta                         # global constraint: H(x_t) > theta_g
    elif mode == "monotonic":
        is_start = np.zeros_like(H, dtype=bool)      # approx. monotonic: H(x_t) - H(x_{t-1}) > theta_r
        is_start[1:] = np.diff(H) > theta
    else:
        raise ValueError(f"unknown mode {mode!r}")
    if len(H):
        is_start[0] = True                           # the first byte always opens a patch
    return np.flatnonzero(is_start).astype(np.int64), H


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
    # There are 2 residual layers per block (attention, MLP), so N = 2 * n_layer in the paper's 1/sqrt(N).
    resid_std = std / math.sqrt(2 * model.n_layer)
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # lm_head shares its weight with wte; re-initializing it with the same std is harmless.
            module.weight.normal_(0.0, resid_std if name.endswith("c_proj") else std)
            if module.bias is not None:
                module.bias.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.normal_(0.0, std)
        elif isinstance(module, nn.LayerNorm):
            module.weight.fill_(1.0)
            module.bias.zero_()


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
    n = len(text)
    max_len = max(len(u) for u in logp)
    best = [-math.inf] * (n + 1)          # best[j] = best log-prob of text[:j]
    back = [-1] * (n + 1)                 # back[j] = start of the last piece on that best path
    best[0] = 0.0
    for j in range(1, n + 1):
        for i in range(max(0, j - max_len), j):
            if best[i] == -math.inf:
                continue
            lp = logp.get(text[i:j], -math.inf)
            if lp != -math.inf and best[i] + lp > best[j]:
                best[j], back[j] = best[i] + lp, i
    if best[n] == -math.inf:
        raise ValueError("text cannot be segmented with this vocabulary")
    pieces, j = [], n
    while j > 0:                          # follow the back-pointers from the end
        i = back[j]
        pieces.append(text[i:j])
        j = i
    return pieces[::-1], best[n]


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
    B, T = doc_ids.shape
    idx = torch.arange(T, device=doc_ids.device).expand(B, T)
    new_doc = torch.ones_like(doc_ids, dtype=torch.bool)
    new_doc[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    # Index of the first token of the current document: a running max over "starts here" indices.
    start = torch.cummax(torch.where(new_doc, idx, torch.zeros_like(idx)), dim=1).values
    pos = idx - start
    return torch.where(doc_ids >= 0, pos, torch.zeros_like(pos))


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
    T, D = q.shape[-2], q.shape[-1]
    i = torch.arange(T, device=q.device)
    allowed = i[None, :] <= i[:, None]                                  # causal: key j <= query i
    if window is not None:
        allowed = allowed & (i[:, None] - i[None, :] < window)          # sliding window
    same_doc = (doc_ids[:, :, None] == doc_ids[:, None, :]) & (doc_ids[:, :, None] >= 0)
    mask = (allowed[None] & same_doc)[:, None]                          # (B, 1, T, T), broadcast over heads
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(D)
    scores = scores.masked_fill(~mask, float("-inf"))
    has_key = mask.any(dim=-1, keepdim=True)                            # padding rows have no key
    probs = torch.softmax(scores.masked_fill(~has_key, 0.0), dim=-1)    # avoid softmax of all -inf (nan)
    probs = torch.where(has_key, probs, torch.zeros_like(probs))
    return probs @ v


# ---------------------------------------------------------------------------
# Exercise 10: one EM step for the unigram LM tokenizer (Kudo, 2018, section 3.2)
# ---------------------------------------------------------------------------
def _logsumexp(values: list[float]) -> float:
    m = max(values)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(x - m) for x in values))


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
    max_len = max(len(u) for u in logp)
    expected = {u: 0.0 for u in logp}
    total_ll = 0.0
    for word, count in corpus.items():
        n = len(word)
        spans = [
            (i, j, word[i:j], logp[word[i:j]])
            for j in range(1, n + 1)
            for i in range(max(0, j - max_len), j)
            if logp.get(word[i:j], -math.inf) != -math.inf
        ]
        # Forward: alpha[j] = log of the total probability of all segmentations of word[:j].
        alpha = [-math.inf] * (n + 1)
        alpha[0] = 0.0
        ending = [[] for _ in range(n + 1)]
        starting = [[] for _ in range(n + 1)]
        for i, j, u, lp in spans:
            ending[j].append((i, lp))
            starting[i].append((j, lp))
        for j in range(1, n + 1):
            if ending[j]:
                alpha[j] = _logsumexp([alpha[i] + lp for i, lp in ending[j]])
        # Backward: beta[i] = log of the total probability of all segmentations of word[i:].
        beta = [-math.inf] * (n + 1)
        beta[n] = 0.0
        for i in range(n - 1, -1, -1):
            if starting[i]:
                beta[i] = _logsumexp([beta[j] + lp for j, lp in starting[i]])
        log_z = alpha[n]
        if log_z == -math.inf:
            raise ValueError(f"cannot segment {word!r}")
        total_ll += count * log_z
        # E-step: posterior probability that piece u covers span (i, j), times the word count.
        for i, j, u, lp in spans:
            post = alpha[i] + lp + beta[j] - log_z
            if post > -math.inf:
                expected[u] += count * math.exp(post)
    # M-step: maximum-likelihood unigram probabilities from the expected counts.
    total = sum(expected.values())
    new_logp = {u: (math.log(c / total) if c > 0 else -math.inf) for u, c in expected.items()}
    return new_logp, total_ll
