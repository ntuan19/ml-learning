"""Week 6 exercises: word vectors and RNN language models.

Fill in each function, then run `pytest weeks/w06 -q` (or `-k <name>` for one).
Exercises are in order of difficulty. The two debug drills are separate files:
debug_sgns.py and debug_charrnn.py. Reference solutions: solutions/weeks/w06/.
"""
from __future__ import annotations

import heapq
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Exercise 1: shifted positive PMI with context-distribution smoothing
# ---------------------------------------------------------------------------
def sppmi(counts: np.ndarray, k: float = 1.0, alpha: float = 1.0) -> np.ndarray:
    """Shifted positive PMI of a word-context count matrix (Levy, Goldberg and Dagan 2015).

        PMI_alpha(w, c) = log( #(w, c) / (#(w) * P_alpha(c)) ),
        P_alpha(c)      = #(c)^alpha / sum_c' #(c')^alpha,
        SPPMI(w, c)     = max(PMI_alpha(w, c) - log k, 0).

    #(w) and #(c) are the row and column sums of counts. With alpha = 1 this is the
    plain PMI log(P(w, c) / (P(w) P(c))); alpha = 0.75 is the smoothing that
    word2vec's noise distribution applies.

    Args:
        counts: (V, C) float64, non-negative co-occurrence counts.
        k: the shift; SGNS with k negative samples implicitly targets PMI - log k.
        alpha: the context-distribution smoothing exponent, 0 < alpha <= 1.
    Returns:
        (V, C) float64. Cells with a zero count are exactly 0. No RuntimeWarnings
        (never take log(0)).
    Notes: notes.md §3 (PMI, and why SGNS factorizes PMI - log k).
    """
    raise NotImplementedError("Exercise 1: sppmi")


# ---------------------------------------------------------------------------
# Exercise 2: word2vec's two sampling tables
# ---------------------------------------------------------------------------
def word2vec_tables(
    counts: np.ndarray, t: float = 1e-5, power: float = 0.75
) -> tuple[np.ndarray, np.ndarray]:
    """Subsampling keep-probabilities and the negative-sampling noise distribution.

    Mikolov et al. 2013, eq. 5: each occurrence of word w is discarded with
    probability 1 - sqrt(t / f(w)), where f(w) = count(w) / total count. So it is
    kept with probability min(1, sqrt(t / f(w))). Section 2.2: negatives are drawn
    from the unigram distribution raised to the 3/4 power, U(w)^(3/4) / Z.

    Args:
        counts: (V,) non-negative word counts (ints or floats).
        t: subsampling threshold (the paper uses about 1e-5).
        power: exponent of the noise distribution (0.75 in the paper; 1 = unigram,
            0 = uniform over the words that occur).
    Returns:
        (keep_prob, noise): both (V,) float64. keep_prob is in [0, 1] and is 1.0 for
        words with a zero count; noise sums to 1 and is 0.0 for zero-count words.
        No RuntimeWarnings.
    Paper: papers/word2vec.md (eq. 5 and section 2.2).
    """
    raise NotImplementedError("Exercise 2: word2vec_tables")


# ---------------------------------------------------------------------------
# Exercise 3: skip-gram (center, context) pairs with word2vec's dynamic window
# ---------------------------------------------------------------------------
def skipgram_pairs(
    ids: np.ndarray, window: int, radii: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """All (center, context) training pairs of one token stream.

    Position i is paired with every position j with 1 <= |i - j| <= r_i and
    0 <= j < N, where r_i = window, or r_i = radii[i] when radii is given (word2vec
    draws r_i uniformly from 1..window per position: the "dynamic window").

    Args:
        ids: (N,) int64 token ids.
        window: maximum radius, >= 1.
        radii: optional (N,) ints in [1, window], the radius used at each position.
    Returns:
        (centers, contexts): two (P,) int64 arrays of token ids, ordered by center
        position, then by context position (left to right). Empty arrays when N < 2.
    Constraints: no Python loop over positions. A loop over the 2 * window offsets
    is fine.
    Notes: notes.md §2.
    """
    raise NotImplementedError("Exercise 3: skipgram_pairs")


# ---------------------------------------------------------------------------
# Exercise 4: the negative-sampling loss (Mikolov et al. 2013, eq. 4)
# ---------------------------------------------------------------------------
def sgns_loss(v_center: torch.Tensor, u_pos: torch.Tensor, u_neg: torch.Tensor) -> torch.Tensor:
    """Skip-gram negative-sampling loss, averaged over the batch.

        loss = -(1/B) sum_b [ log sigma(u_pos_b . v_b) + sum_k log sigma(-u_neg_bk . v_b) ]

    This is the negative of eq. 4 of Mikolov et al. 2013, with v = v_{w_I} (the
    center word's "input" vector) and u = v' (the "output" vectors).

    Args:
        v_center: (B, d) center vectors.
        u_pos: (B, d) output vectors of the true context words.
        u_neg: (B, k, d) output vectors of k negative samples per pair.
    Returns:
        0-dim tensor, same dtype as the inputs, differentiable.
    Constraints: numerically stable: finite loss and gradients when dot products
    reach +-200 in float32 (log(sigmoid(x)) underflows there; F.logsigmoid does not).
    No Python loops.
    Paper: papers/word2vec.md (eq. 4).
    """
    raise NotImplementedError("Exercise 4: sgns_loss")


# ---------------------------------------------------------------------------
# Exercise 5: word analogies by 3CosAdd and 3CosMul
# ---------------------------------------------------------------------------
def analogy(
    E: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray,
    method: str = "add", eps: float = 1e-3,
) -> np.ndarray:
    """Answer "a is to b as c is to ?" for a batch of queries.

    With cos(x, y) the cosine similarity of rows of E:
        add (3CosAdd, Mikolov et al. 2013): argmax_d cos(d, b) - cos(d, a) + cos(d, c)
        mul (3CosMul, Levy and Goldberg 2014): argmax_d s(d, b) s(d, c) / (s(d, a) + eps),
            with s = (cos + 1) / 2 shifted into [0, 1].
    The three query words are never valid answers.

    Args:
        E: (V, d) float embeddings, rows not necessarily unit length.
        a, b, c: (Q,) int word ids.
        method: "add" or "mul".
        eps: the 3CosMul smoothing constant.
    Returns:
        (Q,) int64 predicted ids.
    Constraints: no Python loop over queries (build the (Q, V) score matrices with
    matmuls on the row-normalized E).
    Notes: notes.md §4.
    """
    raise NotImplementedError("Exercise 5: analogy")


# ---------------------------------------------------------------------------
# Exercise 6: hierarchical softmax over a Huffman tree (Mikolov et al. 2013, eq. 3)
# ---------------------------------------------------------------------------
def huffman_codes(counts: np.ndarray) -> tuple[list[list[int]], list[list[int]]]:
    """Huffman codes and inner-node paths for every word, word2vec style.

    Build the Huffman tree of the counts (repeatedly merge the two smallest nodes).
    Number the V - 1 inner nodes 0..V-2 in the order they are created, so the root
    is V - 2. When two nodes merge, the first one popped gets bit 0 and the second
    gets bit 1.

    Args:
        counts: (V,) positive counts, V >= 2.
    Returns:
        (codes, points): two lists of length V. codes[w] is the list of bits on the
        path from the root to leaf w; points[w] is the list of inner-node indices on
        that path, starting with the root, with len(points[w]) == len(codes[w]).
        Ties may be broken any way: every Huffman tree has the same optimal
        expected code length sum_w counts[w] * len(codes[w]).
    Paper: papers/word2vec.md (section 2.1).
    """
    raise NotImplementedError("Exercise 6a: huffman_codes")


def hs_log_probs(
    v_in: np.ndarray, node_vecs: np.ndarray, codes: list[list[int]], points: list[list[int]]
) -> np.ndarray:
    """log p(w | w_I) for every word w under the hierarchical softmax (eq. 3).

        p(w | w_I) = prod_j sigma( sign_j * node_vecs[points[w][j]] . v_in ),
        sign_j = +1 if codes[w][j] == 0 else -1,

    i.e. bit 0 plays the role of the paper's "[[n(w, j+1) = ch(n(w, j))]] = 1"
    (word2vec.c trains bit 0 with label 1 - code = 1).

    Args:
        v_in: (d,) float64 input vector v_{w_I}.
        node_vecs: (V - 1, d) float64 inner-node vectors v'_n.
        codes, points: from huffman_codes.
    Returns:
        (V,) float64 log-probabilities. exp of it sums to 1 over the vocabulary.
        Stable when node scores reach the thousands (log(sigmoid(x)) gives -inf
        there; use log sigma(x) = -logaddexp(0, -x)).
    Paper: papers/word2vec.md (eq. 3).
    """
    raise NotImplementedError("Exercise 6b: hs_log_probs")


# ---------------------------------------------------------------------------
# Exercise 7: Bengio et al. 2003, the neural probabilistic language model (eq. 1)
# ---------------------------------------------------------------------------
class NPLM(nn.Module):
    """y = b + W x + U tanh(d + H x), with x the concatenated context word features.

    Bengio, Ducharme, Vincent and Jauvin 2003, section 2, eq. 1. Parameters, named as
    in the paper (create them as nn.Parameter attributes with exactly these names):
        C: (V, m)            word feature matrix, one row per word
        H: (h, (n-1) m)      input-to-hidden weights
        d: (h,)              hidden biases
        U: (V, h)            hidden-to-output weights
        b: (V,)              output biases
        W: (V, (n-1) m)      direct input-to-output weights, or None when direct=False
    With direct=True the model has |V|(1 + n m + h) + h(1 + (n-1) m) free parameters
    (the paper's count, section 2).

    Args (constructor):
        vocab_size: |V|.  context_size: n - 1 (number of previous words).
        emb_dim: m.  hidden_dim: h.  direct: include W.
    forward(context):
        context: (B, n-1) int64 ids, oldest word first, so context[:, -1] is w_{t-1}.
        Returns (B, V) logits y. As in the paper, x = (C(w_{t-1}), C(w_{t-2}), ...,
        C(w_{t-n+1})): the most recent word's features come FIRST.
    Paper: papers/bengio-nplm.md (eq. 1).
    """

    def __init__(self, vocab_size: int, context_size: int, emb_dim: int, hidden_dim: int,
                 direct: bool = True):
        super().__init__()
        raise NotImplementedError("Exercise 7: NPLM")

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Exercise 7: NPLM")


# ---------------------------------------------------------------------------
# Exercise 8: batches for truncated backpropagation through time
# ---------------------------------------------------------------------------
def tbptt_batches(
    stream: torch.Tensor, batch_size: int, seq_len: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Cut one long token stream into (input, target) chunks for stateful TBPTT.

    Let n = (N - 1) // batch_size. Row b of the inputs is the contiguous slice
    stream[b*n : (b+1)*n] and row b of the targets is the same slice shifted by one,
    stream[b*n + 1 : (b+1)*n + 1]. The columns are then cut into consecutive chunks
    of seq_len (the last chunk may be shorter). Because row b of chunk k+1 continues
    exactly where row b of chunk k stopped, the hidden state can be carried from one
    chunk to the next (detached), which is what "stateful" TBPTT means.

    Args:
        stream: (N,) int64 token ids, N >= batch_size + 1.
        batch_size: B, the number of parallel streams.
        seq_len: T, the truncation length.
    Returns:
        A list of (x, y) pairs, each (B, T_k) int64 with T_k = seq_len except
        possibly the last; y[:, t] is the token that follows x[:, t] in the stream.
    Notes: notes.md §6.3.
    """
    raise NotImplementedError("Exercise 8: tbptt_batches")


# ---------------------------------------------------------------------------
# Exercise 9: one LSTM step, gate for gate like torch.nn.LSTMCell
# ---------------------------------------------------------------------------
def lstm_cell(
    x: torch.Tensor, h: torch.Tensor, c: torch.Tensor,
    W_ih: torch.Tensor, W_hh: torch.Tensor, b_ih: torch.Tensor, b_hh: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One step of an LSTM with forget gate, in PyTorch's parameter layout.

        [i, f, g, o] = split(x W_ih^T + b_ih + h W_hh^T + b_hh, 4)   (in that order)
        i, f, o = sigmoid(i), sigmoid(f), sigmoid(o);   g = tanh(g)
        c' = f * c + i * g
        h' = o * tanh(c')

    Args:
        x: (B, I) input.  h, c: (B, H) previous hidden and cell state.
        W_ih: (4H, I).  W_hh: (4H, H).  b_ih, b_hh: (4H,).
    Returns:
        (h', c'), each (B, H). Must match torch.nn.LSTMCell with the same weights.
    Notes: notes.md §6.2 (why the additive c' path carries gradient).
    """
    raise NotImplementedError("Exercise 9: lstm_cell")


# ---------------------------------------------------------------------------
# Exercise 10: backpropagation through time for a tanh RNN, by hand
# ---------------------------------------------------------------------------
def rnn_bptt(
    xs: np.ndarray, h0: np.ndarray, W_xh: np.ndarray, W_hh: np.ndarray, b: np.ndarray,
    dhs: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Forward pass and hand-written BPTT for h_t = tanh(W_xh x_t + W_hh h_{t-1} + b).

    The loss is L = sum_t <dhs[t], h_t>, so dhs[t] is the gradient that the output
    layer sends into h_t at step t. The total gradient at h_t also receives what
    flows back from step t+1:  delta_t = dhs[t] + W_hh^T-path from delta_{t+1}.

    Args (all float64, rows are batch elements):
        xs: (T, B, I).  h0: (B, H).  W_xh: (H, I).  W_hh: (H, H).  b: (H,).
        dhs: (T, B, H).
    Returns:
        (hs, grads): hs is (T, B, H), the hidden states h_1..h_T. grads is a dict
        with keys "W_xh", "W_hh", "b", "h0", "xs" (dL/d each, same shapes as the
        inputs) and "dh_norms": (T,) the Frobenius norm of the TOTAL gradient
        dL/dh_t (delta_t) at each step, for studying vanishing and exploding.
    Constraints: NumPy only; one loop forward over t and one loop backward.
    Notes: notes.md §6.1 (the derivation, and the bound
    ||delta_{t-1}|| <= ||W_hh||_2 ||delta_t|| when dhs[t-1] = 0).
    """
    raise NotImplementedError("Exercise 10: rnn_bptt")
