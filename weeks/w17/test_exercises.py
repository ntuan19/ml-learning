"""Tests for Week 17: run `pytest weeks/w17 -q`, or one exercise with `-k <name>`.

References used: hand-computed cases, brute-force enumeration (pass@k, n-gram coverage),
exact rational arithmetic, torch.nn.functional (cross_entropy, kl_div, logsigmoid), and
autograd for the gradient identities of Hinton et al. (eqs. 2 and 4) and on-policy
distillation (the score-function identity). Every test fails against the blank stubs and
the buggy debug files; see `python check.py --verify weeks/w17`.
"""
import copy
import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.stats import binom

from mlgrade import load

ex = load(__file__)
dbg_mask = load(__file__, "debug_sft_mask")
dbg_kd = load(__file__, "debug_distill")

# A toy tokenizer: one id per character, special tokens from 1000 up.
NAMES = ("bos", "user_start", "user_end", "assistant_start", "assistant_end",
         "python_start", "python_end", "output_start", "output_end")
SP = {name: 1000 + i for i, name in enumerate(NAMES)}
BOS, US, UE, AS, AE = SP["bos"], SP["user_start"], SP["user_end"], SP["assistant_start"], SP["assistant_end"]
PS, PE, OS, OE = SP["python_start"], SP["python_end"], SP["output_start"], SP["output_end"]


def enc(s: str) -> list[int]:
    return [ord(ch) for ch in s]


def dec(ids) -> str:
    return "".join(chr(i) for i in ids)


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# ---------------------------------------------------------------------------
# Exercise 1: render_chat
# ---------------------------------------------------------------------------
def test_render_chat_single_turn_masks():
    conv = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    ids, mask = ex.render_chat(conv, SP, enc)
    assert ids == [BOS, US, *enc("hi"), UE, AS, *enc("yo"), AE]
    assert mask == [0, 0, 0, 0, 0, 0, 1, 1, 1], (
        "only the assistant's text and <|assistant_end|> are targets; <|assistant_start|> is given")


def test_render_chat_tool_call_parts():
    parts = [{"type": "text", "text": "a"}, {"type": "python", "text": "1+1"},
             {"type": "python_output", "text": "2"}, {"type": "text", "text": "b"}]
    conv = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": parts}]}
    ids, mask = ex.render_chat(conv, SP, enc)
    assert ids == [BOS, US, *enc("q"), UE, AS, *enc("a"), PS, *enc("1+1"), PE, OS, *enc("2"), OE, *enc("b"), AE]
    expected = [0, 0, 0, 0, 0] + [1] + [1, 1, 1, 1, 1] + [0, 0, 0] + [1] + [1]
    assert mask == expected, "the model writes the tool call (mask 1) but Python writes the output (mask 0)"


def test_render_chat_merges_system_and_does_not_mutate():
    conv = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                         {"role": "assistant", "content": "A"}]}
    before = copy.deepcopy(conv)
    ids, mask = ex.render_chat(conv, SP, enc)
    assert ids == [BOS, US, *enc("S\n\nU"), UE, AS, *enc("A"), AE], "system text is prepended to the first user turn"
    assert len(mask) == len(ids)
    assert conv == before, "render_chat must not modify the caller's conversation"


def test_render_chat_multi_turn_and_truncation():
    conv = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "bb"},
                         {"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}]}
    ids, mask = ex.render_chat(conv, SP, enc)
    assert ids == [BOS, US, 97, UE, AS, 98, 98, AE, US, 99, UE, AS, 100, AE]
    assert mask == [0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1]
    short_ids, short_mask = ex.render_chat(conv, SP, enc, max_tokens=6)
    assert short_ids == ids[:6] and short_mask == mask[:6], "truncate both lists to max_tokens"


def test_render_chat_rejects_bad_input():
    with pytest.raises(ValueError):
        ex.render_chat({"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]}, SP, enc)
    with pytest.raises(ValueError):
        ex.render_chat({"messages": [{"role": "assistant", "content": "a"}]}, SP, enc)
    bad = [{"type": "image", "text": "x"}]
    with pytest.raises(ValueError):
        ex.render_chat({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": bad}]}, SP, enc)


def test_render_chat_validates_system_and_user_content():
    parts = [{"type": "text", "text": "a"}]
    with pytest.raises(ValueError):                          # parts are for the assistant only
        ex.render_chat({"messages": [{"role": "user", "content": parts}, {"role": "assistant", "content": "b"}]}, SP, enc)
    with pytest.raises(ValueError):                          # merging S into an assistant turn would train on it
        ex.render_chat({"messages": [{"role": "system", "content": "S"}, {"role": "assistant", "content": "A"}]}, SP, enc)


# ---------------------------------------------------------------------------
# Exercise 2: bits_per_byte
# ---------------------------------------------------------------------------
def test_bits_per_byte_hand_example():
    token_bytes = torch.tensor([0, 1, 2, 3])
    nll = torch.tensor([[1.0, 1.0, 4.0]])
    targets = torch.tensor([[1, 2, 3]])
    got = ex.bits_per_byte(nll, targets, token_bytes)
    assert isinstance(got, float)
    assert math.isclose(got, 6.0 / (math.log(2) * 6), rel_tol=1e-9), (
        "total nats / (ln 2 * total bytes); not nats, and not a mean of per-token ratios")


def test_bits_per_byte_ignores_masked_and_special_targets():
    token_bytes = torch.tensor([0, 2, 3, 5])                 # id 0 is special; the LAST id has 5 bytes
    nll = torch.tensor([[2.0, float("nan"), 9.0], [1.0, 3.0, float("nan")]])
    targets = torch.tensor([[1, -1, 0], [2, 1, -1]])         # -1 = ignore (loss there is garbage)
    got = ex.bits_per_byte(nll, targets, token_bytes)
    want = (2.0 + 1.0 + 3.0) / (math.log(2) * (2 + 3 + 2))
    assert math.isfinite(got), "NaN losses at ignored positions must not leak into the sum"
    assert math.isclose(got, want, rel_tol=1e-9), "-1 targets must not index token_bytes[-1]; special tokens count 0"


def test_bits_per_byte_is_tokenizer_independent():
    # The same 4-byte text under two tokenizers, with the same total log-likelihood (2 nats).
    tb = torch.tensor([0, 1, 2])                             # id 1 = one byte, id 2 = a two-byte merge
    byte_level = ex.bits_per_byte(torch.full((1, 4), 0.5), torch.ones(1, 4, dtype=torch.long), tb)
    merged = ex.bits_per_byte(torch.full((2, 1), 1.0), torch.full((2, 1), 2, dtype=torch.long), tb)
    assert math.isclose(byte_level, merged, rel_tol=1e-9), "mean loss per token differs (0.5 vs 1.0); bpb must not"
    assert math.isclose(byte_level, 2.0 / (4 * math.log(2)), rel_tol=1e-9)


def test_bits_per_byte_raises_when_nothing_counts():
    with pytest.raises(ValueError):
        ex.bits_per_byte(torch.ones(1, 2), torch.tensor([[-1, 0]]), torch.tensor([0, 1]))


# ---------------------------------------------------------------------------
# Exercise 3: mc_choice and centered_score
# ---------------------------------------------------------------------------
def _mc_reference(logits, ids, starts, ends):
    means = []
    for c in range(logits.shape[0]):
        losses = [F.cross_entropy(logits[c, t - 1].double()[None], ids[c, t][None]) for t in range(starts[c], ends[c])]
        means.append(torch.stack(losses).mean())
    return torch.stack(means)


def test_mc_choice_matches_loop_reference():
    g = _gen(3)
    C, T, V = 4, 12, 7
    logits = torch.randn(C, T, V, generator=g) * 2
    ids = torch.randint(0, V, (C, T), generator=g)
    starts, ends = [5, 5, 5, 5], [7, 9, 6, 12]
    pred, mean_nll = ex.mc_choice(logits, ids, starts, ends)
    ref = _mc_reference(logits, ids, starts, ends)
    assert torch.allclose(mean_nll.double(), ref, atol=1e-9), (
        "score token t with logits[t - 1]: the logits at a position predict the NEXT token")
    assert pred == int(torch.argmin(ref))


def _logits_with_nll(nll: float) -> torch.Tensor:
    """Two-way logits whose cross-entropy for target 0 equals nll."""
    return torch.tensor([0.0, math.log(math.expm1(nll))])


def test_mc_choice_uses_mean_not_sum():
    T, V = 5, 2
    logits = torch.zeros(2, T, V)
    ids = torch.zeros(2, T, dtype=torch.long)
    logits[0, 1] = _logits_with_nll(1.0)                     # choice 0: one token, loss 1.0
    for t in (1, 2, 3):
        logits[1, t] = _logits_with_nll(0.6)                 # choice 1: three tokens, 0.6 each (sum 1.8)
    pred, mean_nll = ex.mc_choice(logits, ids, [2, 2], [3, 5])
    assert torch.allclose(mean_nll.double(), torch.tensor([1.0, 0.6], dtype=torch.float64), atol=1e-9)
    assert pred == 1, "a summed loss would penalize long answers; CORE uses the mean"


def test_mc_choice_ignores_padding_and_rejects_bad_spans():
    g = _gen(4)
    logits = torch.randn(2, 8, 5, generator=g)
    ids = torch.randint(0, 5, (2, 8), generator=g)
    _, a = ex.mc_choice(logits, ids, [3, 3], [5, 6])
    logits2, ids2 = logits.clone(), ids.clone()
    logits2[0, 4:] = 100 * torch.randn(4, 5, generator=g)    # beyond choice 0's last scoring position (end - 2 = 3)
    ids2[0, 5:] = 0
    _, b = ex.mc_choice(logits2, ids2, [3, 3], [5, 6])
    assert torch.allclose(a, b), "positions after the continuation (padding) must not matter"
    with pytest.raises(ValueError):
        ex.mc_choice(logits, ids, [0, 3], [2, 6])             # start 0 has no previous position


def test_centered_score_reproduces_chatcore_from_issue_860():
    base = {"ARC-Easy": 0.25, "ARC-Challenge": 0.25, "MMLU": 0.25, "GSM8K": 0.0, "HumanEval": 0.0}
    accs = {"ARC-Easy": 0.6292, "ARC-Challenge": 0.4974, "MMLU": 0.3732, "GSM8K": 0.0235, "HumanEval": 0.1280}
    mean, per_task = ex.centered_score(accs, base)
    assert math.isclose(per_task["ARC-Easy"], (0.6292 - 0.25) / 0.75, rel_tol=1e-12)
    assert math.isclose(per_task["GSM8K"], 0.0235, rel_tol=1e-12), "open-ended tasks have baseline 0"
    assert abs(mean - 0.2303) < 2e-4, "nanochat issue #860 reports ChatCORE 0.2303 for these accuracies"


def test_centered_score_defaults_and_validation():
    mean, per_task = ex.centered_score({"A": 0.5, "B": 0.25}, {"B": 0.25})
    assert per_task == {"A": 0.5, "B": 0.0}, "a missing baseline means 0; chance-level accuracy centers to 0"
    assert math.isclose(mean, 0.25)
    with pytest.raises(ValueError):
        ex.centered_score({"A": 0.5}, {"A": 25.0})          # percent, not a fraction
    with pytest.raises(ValueError):
        ex.centered_score({}, {})


# ---------------------------------------------------------------------------
# Exercise 4: pass_at_k
# ---------------------------------------------------------------------------
def _brute_pass_at_k(n, c, k):
    samples = [1] * c + [0] * (n - c)
    subsets = list(itertools.combinations(range(n), k))
    return sum(any(samples[i] for i in s) for s in subsets) / len(subsets)


def test_pass_at_k_matches_brute_force():
    for n in range(1, 8):
        for c in range(n + 1):
            for k in range(1, n + 1):
                got = ex.pass_at_k(n, c, k)
                assert math.isclose(got, _brute_pass_at_k(n, c, k), abs_tol=1e-12), (n, c, k)


def test_pass_at_k_edge_cases_and_types():
    assert ex.pass_at_k(10, 0, 3) == 0.0
    assert ex.pass_at_k(10, 10, 3) == 1.0
    assert ex.pass_at_k(10, 8, 3) == 1.0, "n - c < k: every k-subset contains a correct sample"
    assert math.isclose(ex.pass_at_k(10, 3, 1), 0.3, rel_tol=1e-12), "pass@1 is c / n"
    assert isinstance(ex.pass_at_k(5, 2, 2), float)
    out = ex.pass_at_k(np.array([5, 10, 100]), np.array([1, 0, 50]), np.array([2, 3, 10]))
    assert isinstance(out, np.ndarray) and out.shape == (3,)
    assert np.allclose(out, [_brute_pass_at_k(5, 1, 2), 0.0, ex.pass_at_k(100, 50, 10)])


def test_pass_at_k_is_unbiased_where_plug_in_is_not():
    n, k, p = 20, 5, 0.1
    cs = np.arange(n + 1)
    est = ex.pass_at_k(np.full(n + 1, n), cs, np.full(n + 1, k))
    expected = float(np.sum(binom.pmf(cs, n, p) * est))
    assert math.isclose(expected, 1 - (1 - p) ** k, abs_tol=1e-12), "E_c[pass_at_k(n, c, k)] must equal 1 - (1-p)^k"
    plug_in = float(np.sum(binom.pmf(cs, n, p) * (1 - (1 - cs / n) ** k)))
    assert abs(plug_in - (1 - (1 - p) ** k)) > 1e-2   # why the naive 1 - (1 - c/n)^k is wrong


def test_pass_at_k_large_n_is_stable():
    n, c, k = 5000, 50, 1000
    exact = 1 - Fraction(math.comb(n - c, k), math.comb(n, k))
    got = ex.pass_at_k(n, c, k)
    assert math.isfinite(got) and math.isclose(got, float(exact), rel_tol=1e-9), (
        "C(5000, 1000) overflows float64: work with log-gamma or a running product")
    tiny = ex.pass_at_k(100000, 1, 1)
    assert math.isclose(tiny, 1e-5, rel_tol=1e-9), "keep precision when the answer is tiny"


def test_pass_at_k_rejects_bad_input():
    with pytest.raises(ValueError):
        ex.pass_at_k(5, 6, 1)
    with pytest.raises(ValueError):
        ex.pass_at_k(5, 2, 0)


# ---------------------------------------------------------------------------
# Exercise 5: ngram_contamination
# ---------------------------------------------------------------------------
def test_ngram_contamination_is_token_coverage():
    toks = list(range(10))
    corpus = {tuple(range(8))}                               # only the first of three 8-grams appears
    assert math.isclose(ex.ngram_contamination(toks, corpus, n=8), 0.8), (
        "8 of 10 tokens are covered (the fraction of matching 8-grams would be 1/3)")


def test_ngram_contamination_counts_overlaps_once():
    toks = list(range(10))
    corpus = {tuple(range(8)), tuple(range(1, 9))}
    assert math.isclose(ex.ngram_contamination(toks, corpus, n=8), 0.9), "overlapping matches cover 9 tokens, not 16"


def test_ngram_contamination_edges_and_words():
    words = "the quick brown fox jumps over the lazy dog".split()
    corpus = set(ex.ngrams(words, 8))
    assert ex.ngram_contamination(words, corpus, n=8) == 1.0
    assert ex.ngram_contamination(words[:7], corpus, n=8) == 0.0, "shorter than n: nothing can match"
    assert ex.ngram_contamination(words, set(), n=8) == 0.0


def test_ngram_contamination_matches_brute_force():
    rng = np.random.default_rng(5)
    corpus_doc = rng.integers(0, 3, size=200).tolist()
    corpus = set(ex.ngrams(corpus_doc, 4))
    for _ in range(20):
        toks = rng.integers(0, 3, size=int(rng.integers(1, 30))).tolist()
        covered = [False] * len(toks)
        for i in range(len(toks) - 3):
            if tuple(toks[i:i + 4]) in corpus:
                for j in range(i, i + 4):
                    covered[j] = True
        want = sum(covered) / len(toks) if len(toks) >= 4 else 0.0
        assert math.isclose(ex.ngram_contamination(toks, corpus, n=4), want, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# Exercise 6: contamination_gain
# ---------------------------------------------------------------------------
def _epg_data():
    ratios = np.array([0.0] * 20 + [0.5] * 10 + [0.9] * 10)
    correct = np.array([1] * 10 + [0] * 10 + [1] * 6 + [0] * 4 + [1] * 10)
    return correct, ratios


def test_contamination_gain_hand_example():
    correct, ratios = _epg_data()
    out = ex.contamination_gain(correct, ratios, thresholds=[0.5, 0.9], min_count=10)
    assert math.isclose(out["acc_all"], 0.65)
    assert out["threshold"] == 0.5
    assert math.isclose(out["acc_clean"], 0.5), "clean = ratio < t; a ratio equal to t is contaminated"
    assert math.isclose(out["gain"], 0.15), "EPG = acc(all) - acc(clean), not acc(contaminated) - acc(clean)"
    assert math.isclose(out["frac_contaminated"], 0.5)


def test_contamination_gain_respects_min_count():
    correct, ratios = _epg_data()
    out = ex.contamination_gain(correct, ratios, thresholds=[0.5, 0.9], min_count=11)
    assert out["threshold"] == 0.5, "t = 0.9 leaves only 10 contaminated examples"
    none = ex.contamination_gain(correct, ratios, thresholds=[0.95], min_count=10)
    assert none["threshold"] is None and math.isnan(none["gain"]) and math.isnan(none["acc_clean"])
    assert math.isclose(none["acc_all"], 0.65)


def test_contamination_gain_is_zero_without_leakage():
    ratios = np.array([0.0] * 20 + [1.0] * 20)
    correct = np.array([1, 0] * 20)                          # half right in both groups
    out = ex.contamination_gain(correct, ratios, thresholds=[0.5], min_count=5)
    assert math.isclose(out["gain"], 0.0, abs_tol=1e-12)


def test_contamination_gain_needs_enough_clean_examples():
    correct, ratios = _epg_data()
    out = ex.contamination_gain(correct, ratios, thresholds=[0.0, 0.5], min_count=10)
    assert out["threshold"] == 0.5, "t = 0.0 marks all 40 examples contaminated and leaves no clean set: skip it"


def test_contamination_gain_first_threshold_wins_ties():
    ratios = np.array([0.0] * 10 + [0.7] * 10)
    correct = np.array([0] * 10 + [1] * 10)
    out = ex.contamination_gain(correct, ratios, thresholds=[0.6, 0.3, 0.7], min_count=5)
    assert out["threshold"] == 0.6 and math.isclose(out["gain"], 0.5)


# ---------------------------------------------------------------------------
# Exercise 7: kd_loss
# ---------------------------------------------------------------------------
def test_kd_loss_matches_torch_reference():
    g = _gen(7)
    s, t = torch.randn(6, 5, generator=g), torch.randn(6, 5, generator=g) * 2
    y = torch.randint(0, 5, (6,), generator=g)
    T, alpha = 3.0, 0.7
    ref = (alpha * T * T * F.kl_div(F.log_softmax(s / T, -1), F.softmax(t / T, -1), reduction="batchmean")
           + (1 - alpha) * F.cross_entropy(s, y))
    got = ex.kd_loss(s, t, y, T=T, alpha=alpha)
    assert torch.allclose(got, ref, atol=1e-6), "alpha T^2 KL(p_T || q_T) + (1 - alpha) CE"


def test_kd_loss_gradient_is_T_times_q_minus_p():
    g = _gen(8)
    s = torch.randn(4, 6, generator=g, dtype=torch.float64, requires_grad=True)
    t = torch.randn(4, 6, generator=g, dtype=torch.float64)
    T = 2.5
    ex.kd_loss(s, t, torch.zeros(4, dtype=torch.long), T=T, alpha=1.0).backward()
    q, p = F.softmax(s.detach() / T, -1), F.softmax(t / T, -1)
    assert torch.allclose(s.grad, T * (q - p) / 4, atol=1e-10), "eq. 2 times T^2: dL/dz = T (q - p), mean over rows"


def test_kd_loss_high_temperature_limit_eq4():
    g = _gen(9)
    V, T = 10, 50.0
    z = torch.randn(1, V, generator=g, dtype=torch.float64)
    v = torch.randn(1, V, generator=g, dtype=torch.float64)
    z, v = (z - z.mean()).requires_grad_(), v - v.mean()
    ex.kd_loss(z, v, torch.zeros(1, dtype=torch.long), T=T, alpha=1.0).backward()
    approx = (z.detach() - v) / V                            # eq. 4 is (z - v)/(N T^2); T^2 cancels it
    assert torch.allclose(z.grad, approx, rtol=0.1, atol=2e-3), (
        "at high T, T^2-scaled distillation is logit matching: gradient ~ (z - v)/V")


def test_kd_loss_zero_at_match_and_teacher_fixed():
    g = _gen(10)
    t = torch.randn(5, 4, generator=g, requires_grad=True)
    s = t.detach().clone().requires_grad_()
    y = torch.zeros(5, dtype=torch.long)
    loss = ex.kd_loss(s, t, y, T=4.0, alpha=1.0)
    assert abs(loss.item()) < 1e-6, "the soft term is a KL divergence: zero when the student equals the teacher"
    loss.backward()
    assert t.grad is None or torch.count_nonzero(t.grad) == 0, "no gradient may flow into the teacher"
    shifted = ex.kd_loss(s, t.detach() + 5.0, y, T=4.0, alpha=1.0)
    assert abs(shifted.item()) < 1e-6, "softmax ignores a constant shift of the teacher logits"


def test_kd_loss_ignore_index_drops_rows_from_both_terms():
    g = _gen(11)
    s, t = torch.randn(6, 5, generator=g), torch.randn(6, 5, generator=g)
    y = torch.tensor([1, -100, 2, 3, -100, 0])
    keep = y != -100
    got = ex.kd_loss(s, t, y, T=2.0, alpha=0.5)
    want = ex.kd_loss(s[keep], t[keep], y[keep], T=2.0, alpha=0.5)
    ref = (0.5 * 4 * F.kl_div(F.log_softmax(s[keep] / 2, -1), F.softmax(t[keep] / 2, -1), reduction="batchmean")
           + 0.5 * F.cross_entropy(s[keep], y[keep]))
    assert torch.allclose(got, ref, atol=1e-6) and torch.allclose(got, want, atol=1e-6)


# ---------------------------------------------------------------------------
# Exercise 8: on_policy_distill_loss
# ---------------------------------------------------------------------------
def test_on_policy_gradient_estimates_reverse_kl_gradient():
    g = _gen(12)
    V, S = 6, 200_000
    z = torch.randn(V, generator=g, dtype=torch.float64, requires_grad=True)
    v = torch.randn(V, generator=g, dtype=torch.float64)
    q = F.softmax(z.detach(), -1)
    tokens = torch.multinomial(q, S, replacement=True, generator=g)[None]       # (1, S) samples from the student
    loss, _ = ex.on_policy_distill_loss(z.expand(1, S, V), v.expand(1, S, V), tokens, torch.ones(1, S))
    loss.backward()
    grad_mc = z.grad.clone()
    z.grad = None
    log_q, log_p = F.log_softmax(z, -1), F.log_softmax(v, -1)
    (log_q.exp() * (log_q - log_p)).sum().backward()                            # exact KL(pi_s || pi_t)
    assert torch.allclose(grad_mc, z.grad, atol=1.5e-2), (
        "the surrogate's gradient must estimate grad KL(student || teacher); detach the advantage, mind the sign")


def test_on_policy_zero_gradient_when_student_equals_teacher():
    g = _gen(13)
    s = torch.randn(2, 5, 7, generator=g, requires_grad=True)
    tokens = torch.randint(0, 7, (2, 5), generator=g)
    loss, rkl = ex.on_policy_distill_loss(s, s.detach().clone(), tokens, torch.ones(2, 5))
    loss.backward()
    assert torch.count_nonzero(s.grad) == 0 and abs(float(rkl)) < 1e-6, "advantage is 0 when the models agree"


def test_on_policy_mask_and_metric():
    g = _gen(14)
    s = torch.randn(2, 4, 5, generator=g, dtype=torch.float64, requires_grad=True)
    t = torch.randn(2, 4, 5, generator=g, dtype=torch.float64)
    tokens = torch.randint(0, 5, (2, 4), generator=g)
    mask = torch.tensor([[1, 1, 0, 0], [1, 0, 1, 0]], dtype=torch.float64)
    loss, rkl = ex.on_policy_distill_loss(s, t, tokens, mask)
    ls = F.log_softmax(s.detach(), -1).gather(-1, tokens[..., None])[..., 0]
    lt = F.log_softmax(t, -1).gather(-1, tokens[..., None])[..., 0]
    want_rkl = ((ls - lt) * mask).sum() / mask.sum()
    assert torch.allclose(rkl.double(), want_rkl, atol=1e-10) and not rkl.requires_grad
    assert torch.allclose(loss.detach(), ((ls - lt) * ls * mask).sum() / mask.sum(), atol=1e-10), (
        "loss value is -mean(A * log pi_s) over unmasked tokens, A = -(log pi_s - log pi_t)")
    loss.backward()
    assert torch.count_nonzero(s.grad[0, 2:]) == 0 and torch.count_nonzero(s.grad[1, 1]) == 0, "masked positions get no gradient"


def test_on_policy_teacher_gets_no_gradient():
    g = _gen(15)
    s = torch.randn(1, 3, 4, generator=g, requires_grad=True)
    t = torch.randn(1, 3, 4, generator=g, requires_grad=True)
    loss, _ = ex.on_policy_distill_loss(s, t, torch.tensor([[0, 1, 2]]), torch.ones(1, 3))
    loss.backward()
    assert t.grad is None or torch.count_nonzero(t.grad) == 0, "the teacher is a fixed reward model here"
    assert s.grad is not None and torch.count_nonzero(s.grad) > 0


def test_on_policy_lowers_reverse_kl_when_followed():
    g = _gen(16)
    V = 5
    z = torch.zeros(V, dtype=torch.float64, requires_grad=True)
    v = torch.randn(V, generator=g, dtype=torch.float64) * 2
    opt = torch.optim.SGD([z], lr=0.5)

    def exact_rkl():
        lq, lp = F.log_softmax(z.detach(), -1), F.log_softmax(v, -1)
        return float((lq.exp() * (lq - lp)).sum())

    start = exact_rkl()
    for _ in range(60):
        tokens = torch.multinomial(F.softmax(z.detach(), -1), 512, replacement=True, generator=g)[None]
        loss, _ = ex.on_policy_distill_loss(z.expand(1, 512, V), v.expand(1, 512, V), tokens, torch.ones(1, 512))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert exact_rkl() < 0.25 * start, "following the surrogate's gradient must pull the student toward the teacher"


# ---------------------------------------------------------------------------
# Exercise 9: llama3_dpo_loss
# ---------------------------------------------------------------------------
def _dpo_batch(seed=17, B=3, L=6):
    g = _gen(seed)
    lp = lambda: -torch.rand(B, L, generator=g, dtype=torch.float64) * 3     # noqa: E731 (token log-probs < 0)
    mask_c = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1], [1, 1, 0, 0, 0, 0]], dtype=torch.float64)
    mask_r = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]], dtype=torch.float64)
    fmt_c = torch.zeros(B, L, dtype=torch.float64)
    fmt_r = torch.zeros(B, L, dtype=torch.float64)
    fmt_c[0, 3] = fmt_c[1, 5] = fmt_c[2, 1] = 1            # e.g. the <|eot|> at the end of each response
    fmt_r[0, 2] = fmt_r[1, 4] = fmt_r[2, 3] = 1
    return dict(policy_chosen=lp().requires_grad_(), policy_rejected=lp().requires_grad_(),
                ref_chosen=lp(), ref_rejected=lp(), chosen_mask=mask_c, rejected_mask=mask_r,
                chosen_format=fmt_c, rejected_format=fmt_r)


def test_dpo_reduces_to_plain_dpo():
    b = _dpo_batch()
    b["chosen_format"] = torch.zeros_like(b["chosen_format"])
    b["rejected_format"] = torch.zeros_like(b["rejected_format"])
    loss, stats = ex.llama3_dpo_loss(**b, beta=0.3, nll_coef=0.0)
    pc, pr = (b["policy_chosen"] * b["chosen_mask"]).sum(-1), (b["policy_rejected"] * b["rejected_mask"]).sum(-1)
    rc, rr = (b["ref_chosen"] * b["chosen_mask"]).sum(-1), (b["ref_rejected"] * b["rejected_mask"]).sum(-1)
    margin = 0.3 * ((pc - rc) - (pr - rr))
    assert torch.allclose(loss, -F.logsigmoid(margin).mean(), atol=1e-12), "Rafailov et al. eq. 7"
    assert math.isclose(stats["reward_acc"], float((margin > 0).double().mean()))
    assert isinstance(stats["dpo"], float)


def test_dpo_is_log2_when_policy_equals_reference():
    b = _dpo_batch()
    b["ref_chosen"], b["ref_rejected"] = b["policy_chosen"].detach().clone(), b["policy_rejected"].detach().clone()
    loss, stats = ex.llama3_dpo_loss(**b, nll_coef=0.0)
    assert math.isclose(loss.item(), math.log(2), rel_tol=1e-12) and stats["reward_acc"] == 0.0


def test_dpo_formatting_tokens_get_no_dpo_gradient():
    b = _dpo_batch()
    loss, _ = ex.llama3_dpo_loss(**b, nll_coef=0.0)
    loss.backward()
    for side in ("chosen", "rejected"):
        grad, fmt, msk = b[f"policy_{side}"].grad, b[f"{side}_format"], b[f"{side}_mask"]
        assert torch.count_nonzero(grad[fmt.bool()]) == 0, f"formatting tokens in the {side} response must be masked"
        assert torch.count_nonzero(grad[(msk * (1 - fmt)).bool()]) == int((msk * (1 - fmt)).sum()), "content tokens get gradient"
        assert torch.count_nonzero(grad[~msk.bool()]) == 0, "prompt and padding get no gradient"


def test_dpo_nll_term_is_length_normalized_over_chosen():
    b = _dpo_batch()
    b["ref_chosen"], b["ref_rejected"] = b["policy_chosen"].detach().clone(), b["policy_rejected"].detach().clone()
    loss, stats = ex.llama3_dpo_loss(**b)                    # defaults: beta 0.1, nll_coef 0.2
    pc, mc = b["policy_chosen"].detach(), b["chosen_mask"]
    nll = (-(pc * mc).sum(-1) / mc.sum(-1)).mean()          # formatting tokens included
    assert math.isclose(stats["nll"], float(nll), rel_tol=1e-12), "per-sequence mean NLL over chosen response tokens"
    assert math.isclose(loss.item(), math.log(2) + 0.2 * float(nll), rel_tol=1e-12), "nll_coef defaults to 0.2"


def test_dpo_default_beta_is_point_one():
    b = _dpo_batch(seed=18)
    loss, stats = ex.llama3_dpo_loss(**b, nll_coef=0.0)
    keep_c = b["chosen_mask"] * (1 - b["chosen_format"])
    keep_r = b["rejected_mask"] * (1 - b["rejected_format"])
    margin = 0.1 * (((b["policy_chosen"] - b["ref_chosen"]) * keep_c).sum(-1)
                    - ((b["policy_rejected"] - b["ref_rejected"]) * keep_r).sum(-1))
    assert torch.allclose(loss, -F.logsigmoid(margin).mean(), atol=1e-12)
    assert math.isclose(stats["dpo"], loss.item(), rel_tol=1e-12)


# ---------------------------------------------------------------------------
# Exercise 10: generate_with_calculator
# ---------------------------------------------------------------------------
class Scripted:
    """A fake model that writes `script` token by token and ignores tool-output spans."""

    def __init__(self, prompt_len, script):
        self.prompt_len, self.script, self.calls = prompt_len, list(script), 0

    def __call__(self, seq):
        self.calls += 1
        kept, inside = [], False
        for t in seq[self.prompt_len:]:
            if t == OS:
                inside = True
            elif t == OE:
                inside = False
            elif not inside:
                kept.append(t)
        return self.script[len(kept)] if len(kept) < len(self.script) else AE


PROMPT = [BOS, US, *enc("q"), UE, AS]


def test_calculator_forces_tool_output():
    model = Scripted(len(PROMPT), [*enc("A "), PS, *enc("3*4"), PE, *enc(" ok"), AE])
    out, mask = ex.generate_with_calculator(model, PROMPT, SP, enc, dec)
    assert out == [*enc("A "), PS, *enc("3*4"), PE, OS, *enc("12"), OE, *enc(" ok"), AE]
    assert mask == [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1], "forced tokens have mask 0"


def test_calculator_does_not_call_model_for_forced_tokens():
    model = Scripted(len(PROMPT), [PS, *enc("7/2"), PE, AE])
    out, mask = ex.generate_with_calculator(model, PROMPT, SP, enc, dec)
    assert dec(out[out.index(OS) + 1:out.index(OE)]) == "3.5"
    assert model.calls == sum(mask), "while forced tokens are queued, emit them without calling the model"


def test_calculator_two_calls_reset_the_expression():
    script = [PS, *enc("1,000*3"), PE, PS, *enc("2+2"), PE, AE]
    out, mask = ex.generate_with_calculator(Scripted(len(PROMPT), script), PROMPT, SP, enc, dec)
    first = dec(out[out.index(OS) + 1:out.index(OE)])
    second_os = len(out) - 1 - out[::-1].index(OS)
    second = dec(out[second_os + 1:len(out) - 1 - out[::-1].index(OE)])
    assert first == "3000", "commas are stripped before evaluating"
    assert second == "4", "the second expression must not include the first one's tokens"
    assert out.count(OS) == 2 and out[-1] == AE


def test_calculator_refuses_and_ignores_stray_end():
    script = [*enc("1+1"), PE, PS, *enc("2**8"), PE, PS, PE, AE]
    out, mask = ex.generate_with_calculator(Scripted(len(PROMPT), script), PROMPT, SP, enc, dec)
    assert OS not in out, (
        "a python_end with no open call is ignored (text before it is not an expression), ** is refused, "
        "and an empty call does nothing")
    assert out == script and all(m == 1 for m in mask)


def test_calculator_budget_and_bos_stop():
    model = Scripted(len(PROMPT), [PS, *enc("9*9"), PE, *enc("zzzz")])
    out, mask = ex.generate_with_calculator(model, PROMPT, SP, enc, dec, max_new_tokens=7)
    assert out == [PS, *enc("9*9"), PE, OS, ord("8")], "forced tokens count toward max_new_tokens"
    assert mask == [1, 1, 1, 1, 1, 0, 0]
    out2, _ = ex.generate_with_calculator(Scripted(len(PROMPT), [*enc("a"), BOS, *enc("b")]), PROMPT, SP, enc, dec)
    assert out2 == [ord("a"), BOS], "<|bos|> also ends the row"


# ---------------------------------------------------------------------------
# Debug drill D1: debug_sft_mask.py
# ---------------------------------------------------------------------------
CONV1 = ([BOS, US, 97, UE, AS, 98, 99, AE], [0, 0, 0, 0, 0, 1, 1, 1])


def test_debug_sft_mask_first_answer_token_is_a_target():
    inputs, targets = dbg_mask.make_sft_rows([CONV1], row_len=10, pad_id=BOS)
    assert inputs[0].tolist() == [BOS, US, 97, UE, AS, 98, 99, BOS, BOS, BOS]
    assert targets[0].tolist() == [-1, -1, -1, -1, 98, 99, AE, -1, -1, -1], (
        "the position holding <|assistant_start|> must be trained to predict the first answer token")


def test_debug_sft_mask_never_trains_the_user_turn():
    ids = [BOS, US, 97, UE, AS, 98, AE, US, 99, UE, AS, 100, AE]
    mask = [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1]
    _, targets = dbg_mask.make_sft_rows([(ids, mask)], row_len=12, pad_id=BOS)
    assert targets[0, 6].item() == -1, "after <|assistant_end|> the next token is the user's: never a target"
    assert sorted(t for t in targets[0].tolist() if t != -1) == sorted([98, AE, 100, AE])


def test_debug_sft_mask_supervises_each_assistant_token_once():
    class Uniform(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(*x.shape, 1200)

    inputs, targets = dbg_mask.make_sft_rows([CONV1, CONV1], row_len=7, pad_id=BOS)
    assert int((targets != -1).sum()) == 2 * sum(CONV1[1]), "one target per mask-1 token"
    loss = dbg_mask.sft_loss(Uniform(), inputs, targets)
    assert math.isclose(float(loss), math.log(1200), rel_tol=1e-6)
    assert set(targets[targets != -1].tolist()) == {98, 99, AE}


# ---------------------------------------------------------------------------
# Debug drill D2: debug_distill.py
# ---------------------------------------------------------------------------
def test_debug_distill_zero_at_match():
    g = _gen(20)
    t = torch.randn(2, 3, 8, generator=g)
    s = t.clone().requires_grad_()
    loss = dbg_kd.distill_loss(s, t, torch.ones(2, 3), T=4.0)
    loss.backward()
    assert abs(loss.item()) < 1e-6, "a student identical to its teacher must have zero distillation loss"
    assert float(s.grad.abs().max()) < 1e-6


def test_debug_distill_matches_reference_and_skips_padding():
    g = _gen(21)
    s, t = torch.randn(2, 4, 6, generator=g), torch.randn(2, 4, 6, generator=g)
    am = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    s[am == 0] = 1e3 * torch.randn(int((am == 0).sum()), 6, generator=g)     # garbage at padding
    T = 2.0
    keep = am.bool()
    ref = T * T * F.kl_div(F.log_softmax(s[keep] / T, -1), F.log_softmax(t[keep] / T, -1),
                           reduction="batchmean", log_target=True)
    assert torch.allclose(dbg_kd.distill_loss(s, t, am, T=T), ref, atol=1e-5), "T^2 KL(p_T || q_T) over real tokens"


def test_debug_distill_step_keeps_a_perfect_student():
    torch.manual_seed(22)
    teacher = torch.nn.Sequential(torch.nn.Embedding(11, 8), torch.nn.Linear(8, 11))
    student = copy.deepcopy(teacher)
    opt = torch.optim.SGD(student.parameters(), lr=1.0)
    ids = torch.randint(0, 11, (3, 5))
    before = [p.detach().clone() for p in student.parameters()]
    loss = dbg_kd.distill_step(student, teacher, ids, torch.ones(3, 5), opt, T=3.0)
    assert abs(loss) < 1e-6
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(before, student.parameters())), (
        "a perfect copy of the teacher must not be pushed away from it")
