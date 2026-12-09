"""Tests for Week 8: run `pytest weeks/w08 -q`, or one exercise with `-k <name>`.

References used: worked examples from the papers (Sennrich et al. Algorithm 1 and
Figure 1, the Assignment 1 handout's BPE example), brute-force enumeration of
segmentations, exact probabilities worked out by hand, PyTorch's
scaled_dot_product_attention run document by document, and Python's own UTF-8
decoder. Every test fails against the blank stubs and the buggy debug files; see
`python check.py --verify weeks/w08`.
"""
import contextlib
import itertools
import math
import random
import signal
import time
import warnings
from collections import Counter

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mlgrade import load

ex = load(__file__)
dbg_bpe = load(__file__, "debug_bpe_merge")
dbg_lm = load(__file__, "debug_causal_lm")

BYTE_VOCAB = {i: bytes([i]) for i in range(256)}
MULTILINGUAL = "Tokenizers 😀 naïve café, 日本語のテキスト, Ελληνικά, emoji 👩‍💻 and ‘quotes’."


@contextlib.contextmanager
def _time_limit(seconds: float):
    """Fail instead of hanging when an implementation loops forever (Unix only; no-op elsewhere)."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def _raise(signum, frame):
        raise TimeoutError(f"took longer than {seconds} s: is there an infinite loop?")

    old = signal.signal(signal.SIGALRM, _raise)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _segmentations(text: str):
    """Every way to cut `text` into non-empty pieces (2^(n-1) of them)."""
    n = len(text)
    for cuts in itertools.product([False, True], repeat=max(n - 1, 0)):
        pieces, start = [], 0
        for i, cut in enumerate(cuts, start=1):
            if cut:
                pieces.append(text[start:i])
                start = i
        pieces.append(text[start:])
        yield pieces


# ---------------------------------------------------------------------------
# Exercise 1: lm_metrics
# ---------------------------------------------------------------------------
def test_lm_metrics_hand_example():
    m = ex.lm_metrics(np.array([math.log(2), math.log(4)]), np.array([1, 3]))
    assert m["loss"] == pytest.approx(1.5 * math.log(2))
    assert m["perplexity"] == pytest.approx(2**1.5)
    assert m["bits_per_byte"] == pytest.approx(3 / 4), "3 bits over 4 bytes"
    assert m["bytes_per_token"] == pytest.approx(2.0)
    assert all(isinstance(v, float) for v in m.values())


def test_lm_metrics_uniform_byte_model_is_8_bits_per_byte():
    n = 1000
    m = ex.lm_metrics(np.full(n, math.log(256)), np.ones(n, dtype=int))
    assert m["bits_per_byte"] == pytest.approx(8.0)
    assert m["perplexity"] == pytest.approx(256.0)


def test_lm_metrics_bits_per_byte_ignores_how_the_text_is_cut():
    rng = np.random.default_rng(0)
    nll = rng.uniform(0.1, 5.0, size=40)
    nbytes = rng.integers(1, 4, size=40)
    fine = ex.lm_metrics(nll, nbytes)
    # Merge neighbouring tokens: p(ab) = p(a) p(b | a), so their losses add (chain rule).
    coarse = ex.lm_metrics(nll.reshape(20, 2).sum(1), nbytes.reshape(20, 2).sum(1))
    assert coarse["bits_per_byte"] == pytest.approx(fine["bits_per_byte"])
    assert coarse["loss"] == pytest.approx(2 * fine["loss"]), "per-token loss depends on the tokenizer"
    assert coarse["bytes_per_token"] == pytest.approx(2 * fine["bytes_per_token"])


def test_lm_metrics_identity_and_errors():
    rng = np.random.default_rng(1)
    m = ex.lm_metrics(rng.uniform(0, 6, 100), rng.integers(1, 9, 100))
    assert m["bits_per_byte"] == pytest.approx(m["loss"] / (math.log(2) * m["bytes_per_token"]))
    with pytest.raises(ValueError):
        ex.lm_metrics(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        ex.lm_metrics(np.array([1.0]), np.array([0]))


# ---------------------------------------------------------------------------
# Exercise 2: StreamingDetokenizer
# ---------------------------------------------------------------------------
def test_streaming_random_cuts_of_valid_text_never_print_garbage():
    data = MULTILINGUAL.encode()
    rng = random.Random(0)
    for _ in range(200):
        cuts = sorted(rng.sample(range(1, len(data)), k=rng.randint(1, 30)))
        chunks = [data[a:b] for a, b in zip([0] + cuts, cuts + [len(data)])]
        det = ex.StreamingDetokenizer(dict(enumerate(chunks)))
        pieces = [det.push(i) for i in range(len(chunks))] + [det.flush()]
        assert "".join(pieces) == MULTILINGUAL
        assert not any("�" in p for p in pieces), "a split character was decoded too early"


def test_streaming_emits_each_character_as_soon_as_it_is_complete():
    det = ex.StreamingDetokenizer(BYTE_VOCAB)
    out = [det.push(b) for b in "a😀é".encode()]
    assert out == ["a", "", "", "", "😀", "", "é"]
    assert det.flush() == ""


def test_streaming_invalid_bytes():
    det = ex.StreamingDetokenizer(BYTE_VOCAB)
    assert det.push(0x80) == "�", "a lone continuation byte can never be completed"
    assert det.push(0xC3) == "", "0xC3 starts a 2-byte character: wait"
    assert det.push(ord("A")) == "�A", "'A' cannot continue it: emit the error and the A"
    assert det.push(0xE2) == "" and det.push(0x82) == ""
    assert det.flush() == "�", "a dangling partial character is flushed as one U+FFFD"
    assert det.push(0xFF) == "�", "0xFF never occurs in UTF-8"
    assert det.push(0xC0) == "�", "0xC0 and 0xC1 could only start overlong encodings: never valid"
    assert det.push(0xF5) == "�", "0xF5-0xF7 would encode code points above U+10FFFF"


def test_streaming_random_bytes_match_a_full_decode():
    rng = random.Random(1)
    for _ in range(3000):
        data = bytes(rng.randrange(256) for _ in range(rng.randint(1, 16)))
        cuts = sorted(rng.sample(range(1, len(data)), k=min(len(data) - 1, rng.randint(0, 4))))
        chunks = [data[a:b] for a, b in zip([0] + cuts, cuts + [len(data)])]
        det = ex.StreamingDetokenizer(dict(enumerate(chunks)))
        text = "".join(det.push(i) for i in range(len(chunks))) + det.flush()
        assert text == data.decode("utf-8", errors="replace"), chunks


# ---------------------------------------------------------------------------
# Exercise 3: learn_bpe_sennrich / segment_sennrich
# ---------------------------------------------------------------------------
PAPER_DICT = {"low": 5, "lower": 2, "newest": 6, "widest": 3}


def test_sennrich_algorithm1_example_merges():
    assert ex.learn_bpe_sennrich(PAPER_DICT, 10) == [
        ("t", "</w>"), ("s", "t</w>"), ("e", "st</w>"), ("o", "w"), ("l", "ow"),
        ("w", "est</w>"), ("n", "e"), ("ne", "west</w>"), ("low", "</w>"), ("w", "i"),
    ]


def test_sennrich_segments_an_unseen_word():
    merges = ex.learn_bpe_sennrich(PAPER_DICT, 10)
    assert ex.segment_sennrich("lowest", merges) == ["low", "est</w>"]
    assert ex.segment_sennrich("newer", merges) == ["ne", "w", "e", "r", "</w>"]


def test_sennrich_figure1_merges():
    # The four merges listed in the paper's Figure 1, applied to an unseen word.
    figure1 = [("r", "</w>"), ("l", "o"), ("lo", "w"), ("e", "r</w>")]
    assert ex.segment_sennrich("lower", figure1) == ["low", "er</w>"]


def test_sennrich_stops_when_nothing_is_left_to_merge():
    assert ex.learn_bpe_sennrich({"ab": 1}, 10) == [("b", "</w>"), ("a", "b</w>")]
    merges = ex.learn_bpe_sennrich({"aaaa": 3}, 50)
    assert merges == [("a", "a"), ("aa", "aa"), ("aaaa", "</w>")], "non-overlapping, left to right"
    assert ex.segment_sennrich("aaaa", merges) == ["aaaa</w>"]
    assert ex.segment_sennrich("aaa", merges) == ["aa", "a", "</w>"]


def test_sennrich_counts_every_occurrence_of_a_pair():
    # "lolol" holds (l, o) and (o, l) twice each: 2 occurrences x frequency 2 = 4, which beats cat's 3.
    merges = ex.learn_bpe_sennrich({"lolol": 2, "cat": 3}, 3)
    assert merges[0] == ("o", "l"), "count a pair once per occurrence, not once per word"
    assert merges == [("o", "l"), ("t", "</w>"), ("c", "a")]


def test_sennrich_learn_and_segment_agree():
    rng = random.Random(0)
    words = {"".join(rng.choice("abcde") for _ in range(rng.randint(1, 8))): rng.randint(1, 20) for _ in range(40)}
    merges = ex.learn_bpe_sennrich(words, 60)
    produced = {a + b for a, b in merges}
    for w in words:
        pieces = ex.segment_sennrich(w, merges)
        assert "".join(pieces) == w + "</w>"
        assert all(len(p) == 1 or p == "</w>" or p in produced for p in pieces)
    for w in list(words)[:10]:
        assert ex.segment_sennrich(w, ex.learn_bpe_sennrich({w: 1}, 100)) == [w + "</w>"]


# ---------------------------------------------------------------------------
# Exercise 4: bpe_dropout_encode
# ---------------------------------------------------------------------------
HANDOUT_MERGES = [(b"t", b"h"), (b" ", b"c"), (b" ", b"a"), (b"th", b"e"), (b" a", b"t")]
HANDOUT_RANKS = {m: i for i, m in enumerate(HANDOUT_MERGES)}


def test_bpe_dropout_p0_is_plain_bpe():
    rng = random.Random(0)
    with _time_limit(5):
        enc = [ex.bpe_dropout_encode(w, HANDOUT_RANKS, 0.0, rng) for w in (b"the", b" cat", b" ate")]
        right_first = ex.bpe_dropout_encode(b"abc", {(b"a", b"b"): 1, (b"b", b"c"): 0}, 0.0, rng)
        overlap = [ex.bpe_dropout_encode(w, {(b"a", b"a"): 0}, 0.0, rng) for w in (b"aaa", b"aaaa")]
    assert enc == [[b"the"], [b" c", b"a", b"t"], [b" at", b"e"]]
    assert right_first == [b"a", b"bc"], "apply the lowest-rank surviving pair, not the leftmost one"
    assert overlap == [[b"aa", b"a"], [b"aa", b"aa"]], "equal ranks: merge the leftmost occurrence first"


def test_bpe_dropout_p1_gives_single_bytes():
    rng = random.Random(0)
    with _time_limit(5):
        assert ex.bpe_dropout_encode(b" ate", HANDOUT_RANKS, 1.0, rng) == [b" ", b"a", b"t", b"e"]
        assert ex.bpe_dropout_encode(b"", HANDOUT_RANKS, 0.5, rng) == []


def test_bpe_dropout_pieces_concatenate_to_the_word():
    rng = random.Random(0)
    ranks = {(bytes([a]), bytes([b])): i for i, (a, b) in enumerate(itertools.product(b"abc", repeat=2))}
    ranks[(b"ab", b"c")] = 9
    ranks[(b"abc", b"abc")] = 10
    with _time_limit(10):
        for _ in range(300):
            word = bytes(rng.choice(b"abc") for _ in range(rng.randint(1, 12)))
            pieces = ex.bpe_dropout_encode(word, ranks, rng.random(), rng)
            assert b"".join(pieces) == word and all(pieces)


def test_bpe_dropout_probabilities():
    rng = random.Random(0)
    n = 20000
    ranks = {(b"a", b"b"): 0, (b"b", b"c"): 1}
    with _time_limit(20):
        merged = sum(ex.bpe_dropout_encode(b"ab", {(b"a", b"b"): 0}, 0.25, rng) == [b"ab"] for _ in range(n))
        counts = Counter(tuple(ex.bpe_dropout_encode(b"abc", ranks, 0.3, rng)) for _ in range(n))
    assert merged / n == pytest.approx(0.75, abs=0.015)
    # Step 1: keep (a,b) w.p. 0.7 -> "ab c". Else keep (b,c) w.p. 0.7 -> "a bc". Else both dropped: stop.
    assert counts[(b"ab", b"c")] / n == pytest.approx(0.70, abs=0.015)
    assert counts[(b"a", b"bc")] / n == pytest.approx(0.21, abs=0.015)
    assert counts[(b"a", b"b", b"c")] / n == pytest.approx(0.09, abs=0.015), "stop when every merge is dropped"


def test_bpe_dropout_drops_occurrences_and_merges_one_per_step():
    rng = random.Random(1)
    n = 20000
    with _time_limit(20):
        counts = Counter(tuple(ex.bpe_dropout_encode(b"abab", {(b"a", b"b"): 0}, 0.5, rng)) for _ in range(n))
    # Step 1 has two (a, b) candidates, each kept w.p. 0.5: both or only the left -> "ab a b" (0.5), only the
    # right -> "a b ab" (0.25), neither -> stop (0.25). Step 2 keeps the remaining (a, b) w.p. 0.5.
    expected = {(b"ab", b"ab"): 0.375, (b"ab", b"a", b"b"): 0.25, (b"a", b"b", b"ab"): 0.125,
                (b"a", b"b", b"a", b"b"): 0.25}
    for seg, prob in expected.items():
        assert counts[seg] / n == pytest.approx(prob, abs=0.015), (
            f"P{seg}: drop each occurrence independently (not each merge type), apply one occurrence "
            "per step (not all of them), leftmost first")


# ---------------------------------------------------------------------------
# Exercise 5: heal_last_token
# ---------------------------------------------------------------------------
HEAL_VOCAB = {0: b"h", 1: b"t", 2: b"p", 3: b":", 4: b"/", 5: b"http", 6: b"://", 7: b":/",
              8: b" ", 9: b"<|endoftext|>", 10: b"<", 11: b"s", 12: b"<|", 13: b"https"}


def test_heal_last_token_backs_off_and_masks():
    prompt, allowed = ex.heal_last_token([5, 3], HEAL_VOCAB, frozenset({9}))
    assert prompt == [5]
    assert allowed.dtype == torch.bool and allowed.shape == (14,)
    assert allowed.nonzero().flatten().tolist() == [3, 6, 7], "tokens that start with ':'"


def test_heal_last_token_never_allows_special_tokens():
    _, allowed = ex.heal_last_token([1, 10], HEAL_VOCAB, frozenset({9}))
    assert allowed.nonzero().flatten().tolist() == [10, 12], "b'<|endoftext|>' starts with '<' but is special"
    _, allowed = ex.heal_last_token([0, 5], HEAL_VOCAB, frozenset({9}))
    assert allowed.nonzero().flatten().tolist() == [5, 13]


def test_heal_last_token_nothing_to_heal():
    for ids in ([], [5, 9]):
        prompt, allowed = ex.heal_last_token(ids, HEAL_VOCAB, frozenset({9}))
        assert prompt == ids and prompt is not ids
        assert allowed.dtype == torch.bool and allowed.shape == (14,) and bool(allowed.all())


def test_heal_last_token_completion_reproduces_the_prompt_bytes():
    rng = random.Random(0)
    vocab = dict(BYTE_VOCAB)
    for _ in range(200):
        vocab[len(vocab)] = bytes(rng.choice(b"abc") for _ in range(rng.randint(2, 4)))
    for _ in range(50):
        ids = [rng.randrange(len(vocab)) for _ in range(5)]
        prompt, allowed = ex.heal_last_token(ids, vocab)
        original = b"".join(vocab[i] for i in ids)
        for t in allowed.nonzero().flatten().tolist():
            assert (b"".join(vocab[i] for i in prompt) + vocab[t]).startswith(original)
        assert allowed[ids[-1]]


# ---------------------------------------------------------------------------
# Exercise 6: entropy_patch_starts
# ---------------------------------------------------------------------------
PATCH_PROBS = np.array([[1.0, 0, 0, 0], [0.25] * 4, [0.5, 0.5, 0, 0], [1.0, 0, 0, 0], [0.25] * 4])


def test_entropy_patch_global_threshold():
    with warnings.catch_warnings():
        warnings.simplefilter("error")      # log(0) must not be evaluated where p = 0
        starts, H = ex.entropy_patch_starts(PATCH_PROBS, 0.5)
    assert np.allclose(H, [0.0, math.log(4), math.log(2), 0.0, math.log(4)])
    assert starts.dtype == np.int64 and starts.tolist() == [0, 1, 2, 4]
    starts, _ = ex.entropy_patch_starts(PATCH_PROBS, math.log(2))
    assert starts.tolist() == [0, 1, 4], "strictly greater: H = ln 2 does not exceed theta = ln 2"


def test_entropy_patch_monotonic_threshold():
    starts, _ = ex.entropy_patch_starts(PATCH_PROBS, 0.5, mode="monotonic")
    assert starts.tolist() == [0, 1, 4], "byte 2's entropy fell from ln 4 to ln 2: no new patch"
    with pytest.raises(ValueError):
        ex.entropy_patch_starts(PATCH_PROBS, 0.5, mode="adaptive")


def test_entropy_patch_first_byte_always_starts_a_patch():
    starts, _ = ex.entropy_patch_starts(np.full((3, 4), 0.25), theta=10.0)
    assert starts.tolist() == [0]


def test_entropy_patch_decisions_only_use_the_past():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.full(256, 0.05), size=64)
    for mode, theta in (("global", 2.0), ("monotonic", 0.3)):
        full, H = ex.entropy_patch_starts(probs, theta, mode)
        assert np.allclose(H, -(probs * np.log(probs, where=probs > 0, out=np.zeros_like(probs))).sum(1))
        for n in (1, 7, 30, 63):
            prefix, _ = ex.entropy_patch_starts(probs[:n], theta, mode)
            assert prefix.tolist() == [s for s in full.tolist() if s < n]


# ---------------------------------------------------------------------------
# Exercise 7: gpt2_init_
# ---------------------------------------------------------------------------
def test_gpt2_init_standard_deviations():
    torch.manual_seed(0)
    model = ex.TinyGPT(vocab_size=4096, context_length=256, d_model=256, n_layer=6, n_head=4)
    with torch.no_grad():                      # as if the model had been trained: init must reset these
        for m in model.modules():
            if isinstance(m, torch.nn.LayerNorm):
                m.weight.fill_(2.0)
                m.bias.fill_(0.5)
    out = ex.gpt2_init_(model)
    assert out is None
    assert torch.all(model.ln_f.weight == 1) and torch.all(model.ln_f.bias == 0), "reset every LayerNorm"
    resid = 0.02 / math.sqrt(12)
    for block in model.blocks:
        assert block.attn.c_attn.weight.std().item() == pytest.approx(0.02, rel=0.03)
        assert block.mlp.c_fc.weight.std().item() == pytest.approx(0.02, rel=0.03)
        assert block.attn.c_proj.weight.std().item() == pytest.approx(resid, rel=0.03)
        assert block.mlp.c_proj.weight.std().item() == pytest.approx(resid, rel=0.03)
        assert abs(block.mlp.c_fc.weight.mean().item()) < 1e-3
        for lin in (block.attn.c_attn, block.attn.c_proj, block.mlp.c_fc, block.mlp.c_proj):
            assert torch.count_nonzero(lin.bias) == 0
        for ln in (block.ln_1, block.ln_2):
            assert torch.all(ln.weight == 1) and torch.all(ln.bias == 0)
    assert model.wte.weight.std().item() == pytest.approx(0.02, rel=0.03)
    assert model.wpe.weight.std().item() == pytest.approx(0.02, rel=0.03)


def test_gpt2_init_keeps_the_embedding_tied():
    model = ex.TinyGPT(vocab_size=100, context_length=16, d_model=32, n_layer=2, n_head=2)
    ex.gpt2_init_(model)
    assert model.lm_head.weight is model.wte.weight


def test_gpt2_init_uses_the_std_argument():
    torch.manual_seed(0)
    model = ex.TinyGPT(vocab_size=4096, context_length=64, d_model=256, n_layer=4, n_head=4)
    ex.gpt2_init_(model, std=0.05)
    assert model.blocks[0].mlp.c_fc.weight.std().item() == pytest.approx(0.05, rel=0.03)
    assert model.blocks[0].mlp.c_proj.weight.std().item() == pytest.approx(0.05 / math.sqrt(8), rel=0.03)


def test_gpt2_init_keeps_the_residual_stream_from_growing_with_depth():
    torch.manual_seed(0)
    model = ex.TinyGPT(vocab_size=100, context_length=32, d_model=64, n_layer=24, n_head=4)
    ex.gpt2_init_(model)
    ids = torch.randint(0, 100, (8, 32))
    with torch.no_grad():
        _, residuals = model(ids, return_residuals=True)
    growth = residuals[-1].var().item() / residuals[0].var().item()
    # Unscaled N(0, 0.02^2) projections give about 28x here; 1/sqrt(2L) keeps it below 2.
    assert growth < 3.0, f"residual variance grew {growth:.1f}x over 24 blocks"


# ---------------------------------------------------------------------------
# Exercise 8: unigram_viterbi
# ---------------------------------------------------------------------------
def test_viterbi_hand_example():
    logp = {u: math.log(p) for u, p in {"a": 0.1, "b": 0.1, "c": 0.3, "ab": 0.3, "bc": 0.2}.items()}
    pieces, score = ex.unigram_viterbi("abc", logp)
    assert pieces == ["ab", "c"]                      # 0.09 beats a|bc (0.02) and a|b|c (0.003)
    assert score == pytest.approx(math.log(0.09))
    assert ex.unigram_viterbi("", logp) == ([], 0.0)


def test_viterbi_matches_brute_force():
    rng = random.Random(0)
    vocab = ["a", "b", "c", "ab", "bc", "ca", "abc", "cab", "bca", "aa"]
    for trial in range(30):
        logp = {u: math.log(rng.random()) for u in vocab}
        text = "".join(rng.choice("abc") for _ in range(rng.randint(1, 11)))
        pieces, score = ex.unigram_viterbi(text, logp)
        best = max(sum(logp.get(u, -math.inf) for u in s) for s in _segmentations(text))
        assert "".join(pieces) == text
        assert score == pytest.approx(best)
        assert score == pytest.approx(sum(logp[u] for u in pieces))


def test_viterbi_never_uses_pruned_pieces_and_raises_when_stuck():
    logp = {"a": math.log(0.5), "b": math.log(0.4), "ab": -math.inf, "c": -math.inf}
    assert ex.unigram_viterbi("ab", logp)[0] == ["a", "b"]
    with pytest.raises(ValueError):
        ex.unigram_viterbi("abc", logp)
    with pytest.raises(ValueError):
        ex.unigram_viterbi("abz", logp)


def test_viterbi_is_linear_time():
    rng = random.Random(0)
    logp = {u: math.log(rng.random()) for u in ["a", "b", "c", "ab", "bc", "abc", "cab", "bcab"]}
    text = "".join(rng.choice("abc") for _ in range(5000))
    start = time.perf_counter()
    with _time_limit(10):
        pieces, _ = ex.unigram_viterbi(text, logp)
    assert time.perf_counter() - start < 1.0, "loop over start positions within the longest piece only"
    assert "".join(pieces) == text


# ---------------------------------------------------------------------------
# Exercise 9: packed_position_ids / packed_causal_attention
# ---------------------------------------------------------------------------
def _per_document_reference(q, k, v, doc_ids, window=None):
    """Run SDPA separately on every document (loops are fine in a test)."""
    out = torch.zeros_like(q)
    T = q.shape[2]
    for b in range(q.shape[0]):
        for d in doc_ids[b].unique().tolist():
            if d < 0:
                continue
            idx = (doc_ids[b] == d).nonzero().flatten()
            n = len(idx)
            i = torch.arange(n)
            allowed = i[None, :] <= i[:, None]
            if window is not None:
                allowed &= i[:, None] - i[None, :] < window
            out[b, :, idx] = F.scaled_dot_product_attention(
                q[b : b + 1, :, idx], k[b : b + 1, :, idx], v[b : b + 1, :, idx], attn_mask=allowed
            )[0]
    assert out.shape[2] == T
    return out


DOCS = torch.tensor([[0, 0, 0, 1, 1, 2, -1, -1], [5, 5, 5, 5, 7, 7, 7, 7], [3, 3, 3, 3, 3, 3, 3, 3]])


def test_packed_position_ids_example():
    assert ex.packed_position_ids(DOCS).tolist() == [
        [0, 1, 2, 0, 1, 0, 0, 0], [0, 1, 2, 3, 0, 1, 2, 3], [0, 1, 2, 3, 4, 5, 6, 7]]


def test_packed_attention_matches_attention_run_per_document():
    torch.manual_seed(0)
    q, k, v = (torch.randn(3, 2, 8, 4, dtype=torch.float64) for _ in range(3))
    out = ex.packed_causal_attention(q, k, v, DOCS)
    assert out.shape == q.shape
    assert torch.allclose(out, _per_document_reference(q, k, v, DOCS), atol=1e-10)
    assert torch.all(out[0, :, 6:] == 0), "padding queries attend to nothing"


def test_packed_attention_sliding_window():
    torch.manual_seed(1)
    docs = torch.tensor([[0] * 10 + [1] * 6])
    q, k, v = (torch.randn(1, 3, 16, 8, dtype=torch.float64) for _ in range(3))
    for w in (1, 3, 7):
        out = ex.packed_causal_attention(q, k, v, docs, window=w)
        assert torch.allclose(out, _per_document_reference(q, k, v, docs, window=w), atol=1e-10)
    assert torch.allclose(ex.packed_causal_attention(q, k, v, docs, window=1), v), "window 1 sees only itself"


def test_packed_attention_single_document_is_plain_causal_attention():
    torch.manual_seed(2)
    q, k, v = (torch.randn(2, 4, 12, 16) for _ in range(3))
    out = ex.packed_causal_attention(q, k, v, torch.zeros(2, 12, dtype=torch.long))
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-5)


def test_packed_attention_gradients_stay_inside_documents():
    torch.manual_seed(3)
    q, k, v = (torch.randn(3, 2, 8, 4, requires_grad=True) for _ in range(3))
    out = ex.packed_causal_attention(q, k, v, DOCS)
    out[0, :, :3].sum().backward()                     # loss on document 0 of row 0 only
    for g in (q.grad, k.grad, v.grad):
        assert torch.isfinite(g).all(), "padding rows must not produce nan gradients"
        assert torch.all(g[0, :, 3:] == 0) and torch.all(g[1:] == 0)
    assert v.grad[0, :, :3].abs().sum() > 0


# ---------------------------------------------------------------------------
# Exercise 10: unigram_em_step
# ---------------------------------------------------------------------------
EM_PIECES = ["a", "b", "c", "ab", "bc", "abc", "ca", "cab", "bca", "zz"]
EM_CORPUS = {"abc": 3, "ab": 2, "cab": 1, "bca": 4, "cc": 2}


def _brute_force_em(corpus, logp):
    expected, loglik = Counter(), 0.0
    for word, count in corpus.items():
        segs = [(s, sum(logp[u] for u in s)) for s in _segmentations(word) if all(u in logp for u in s)]
        segs = [(s, lp) for s, lp in segs if lp > -math.inf]
        z = sum(math.exp(lp) for _, lp in segs)
        loglik += count * math.log(z)
        for s, lp in segs:
            for u in s:
                expected[u] += count * math.exp(lp) / z
    total = sum(expected.values())
    return {u: expected[u] / total for u in logp}, loglik


def test_em_matches_brute_force_expected_counts():
    rng = random.Random(0)
    logp = {u: math.log(rng.uniform(0.05, 1.0)) for u in EM_PIECES}
    new, loglik = ex.unigram_em_step(EM_CORPUS, logp)
    ref, ref_loglik = _brute_force_em(EM_CORPUS, logp)
    assert set(new) == set(logp)
    assert loglik == pytest.approx(ref_loglik)
    for u in EM_PIECES:
        assert math.exp(new[u]) == pytest.approx(ref[u], abs=1e-12)
    assert new["zz"] == -math.inf, "a piece no segmentation uses gets probability 0"
    assert sum(math.exp(x) for x in new.values()) == pytest.approx(1.0)


def test_em_never_decreases_the_likelihood():
    logp = {u: -math.log(len(EM_PIECES)) for u in EM_PIECES}
    history = []
    for _ in range(8):
        logp, loglik = ex.unigram_em_step(EM_CORPUS, logp)
        history.append(loglik)
    assert all(b >= a - 1e-9 for a, b in zip(history, history[1:])), history
    assert history[-1] > history[0] + 1.0


def test_em_long_words_do_not_underflow():
    logp = {"a": math.log(1e-3), "aa": math.log(1e-3), "b": math.log(0.998)}
    # log Z_n for "a" * n satisfies Z_n = p_a Z_{n-1} + p_aa Z_{n-2}; 1e-3 ** 1000 underflows float64.
    lz = [0.0, logp["a"]]
    for _ in range(2, 1001):
        m = max(lz[-1] + logp["a"], lz[-2] + logp["aa"])
        lz.append(m + math.log(math.exp(lz[-1] + logp["a"] - m) + math.exp(lz[-2] + logp["aa"] - m)))
    new, loglik = ex.unigram_em_step({"a" * 1000: 2}, logp)
    assert loglik == pytest.approx(2 * lz[1000], rel=1e-9)
    assert new["b"] == -math.inf
    assert math.exp(new["a"]) + math.exp(new["aa"]) == pytest.approx(1.0)
    assert math.isfinite(new["a"]) and math.isfinite(new["aa"])


def test_em_raises_on_a_word_it_cannot_segment():
    with pytest.raises(ValueError):
        ex.unigram_em_step({"abd": 1}, {u: -1.0 for u in EM_PIECES})


# ---------------------------------------------------------------------------
# Debug drill D1: debug_bpe_merge.py
# ---------------------------------------------------------------------------
def test_debug_bpe_merge_every_symbol_comes_from_a_merge():
    merges, vocab = dbg_bpe.learn_bpe({"low": 4, "now": 5, "lower": 8}, 6)
    produced = {a + b for a, b in merges}
    symbols = {s for word in vocab for s in word.split()}
    stray = {s for s in symbols if len(s) > 1 and s != "</w>" and s not in produced}
    assert not stray, f"symbols no learned merge produces: {stray}"


def test_debug_bpe_merge_segments_like_the_reference():
    merges = [("o", "w"), ("l", "ow"), ("r", "</w>"), ("low", "e"), ("lowe", "r</w>"), ("ow", "</w>")]
    assert dbg_bpe.segment("low", merges) == ["low", "</w>"]
    assert dbg_bpe.segment("aaaa", [("a", "a"), ("aa", "a")]) == ["aa", "aa", "</w>"]


def test_debug_bpe_merge_agrees_with_tuple_based_bpe():
    rng = random.Random(0)
    for _ in range(30):
        words = {"".join(rng.choice("lowne") for _ in range(rng.randint(2, 6))): rng.randint(1, 9) for _ in range(6)}
        merges, vocab = dbg_bpe.learn_bpe(words, 12)
        for word in words:
            pieces = dbg_bpe.segment(word, merges)
            symbols = tuple(word) + ("</w>",)
            for a, b in merges:                       # replay the merges on tuples of symbols
                out, i = [], 0
                while i < len(symbols):
                    if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == (a, b):
                        out.append(a + b)
                        i += 2
                    else:
                        out.append(symbols[i])
                        i += 1
                symbols = tuple(out)
            assert pieces == list(symbols), (words, merges, word)


# ---------------------------------------------------------------------------
# Debug drill D2: debug_causal_lm.py
# ---------------------------------------------------------------------------
def test_debug_causal_lm_earlier_logits_ignore_later_tokens():
    model = dbg_lm.make_model()
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 50, (2, 12), generator=g)
    with torch.no_grad():
        base = model(ids)
        for t in (3, 7, 11):
            edited = ids.clone()
            edited[:, t:] = torch.randint(0, 50, (2, 12 - t), generator=g)
            assert torch.allclose(model(edited)[:, :t], base[:, :t], atol=1e-5), f"tokens >= {t} leaked backwards"


def test_debug_causal_lm_prefix_alone_matches_prefix_in_context():
    model = dbg_lm.make_model()
    ids = torch.randint(0, 50, (3, 16), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        assert torch.allclose(model(ids[:, :5]), model(ids)[:, :5], atol=1e-5)


def test_debug_causal_lm_layernorm_on_sequences():
    ln = dbg_lm.LayerNorm(32)
    x = torch.randn(2, 9, 32) * 3 + 1
    assert torch.allclose(ln(x), F.layer_norm(x, (32,)), atol=1e-5)
