"""Tests for Week 15: run `pytest weeks/w15 -q`, or one exercise with `-k <name>`.

References used: float64 loop implementations written out term by term, PyTorch
autograd, closed forms (log 2 at DPO's start, the KL-optimal policy, reward-to-go
at lambda = 1) and small cases you can check by hand. Every test fails against
the blank stubs and the buggy debug files; see `python check.py --verify weeks/w15`.
"""
import itertools
import math

import pytest
import torch
import torch.nn.functional as F

from mlgrade import load

ex = load(__file__)
dbg_rm = load(__file__, "debug_reward_model")
dbg_ppo = load(__file__, "debug_ppo_update")

D = torch.float64


def _g(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _right_mask(lengths, T):
    """(B, T) 0/1 mask with lengths[b] leading ones in row b."""
    return (torch.arange(T).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)).long()


# ---------------------------------------------------------------------------
# Exercise 1: bradley_terry_loss
# ---------------------------------------------------------------------------
def test_bradley_terry_loss_matches_reference():
    g = _g(1)
    rc, rr = torch.randn(64, generator=g, dtype=D) * 3, torch.randn(64, generator=g, dtype=D) * 3
    loss, acc = ex.bradley_terry_loss(rc, rr)
    m = rc - rr
    ref = torch.log1p(torch.exp(-m)).mean()
    assert loss.shape == () and acc.shape == ()
    assert torch.allclose(loss, ref, atol=1e-12), "loss is the MEAN of -log sigmoid(r_chosen - r_rejected)"
    assert abs(float(acc) - float((m > 0).double().mean())) < 1e-12


def test_bradley_terry_loss_is_stable_at_large_gaps():
    rc = torch.tensor([500.0, -500.0], requires_grad=True)
    rr = torch.tensor([-500.0, 500.0])
    loss, _ = ex.bradley_terry_loss(rc, rr)
    assert torch.isfinite(loss), "log(sigmoid(-1000)) = log(0) in float32: use F.logsigmoid"
    assert abs(float(loss.detach()) - 500.0) < 1e-3, "pair losses are 0 and 1000, so the mean is 500"
    loss.backward()
    assert torch.isfinite(rc.grad).all()
    assert torch.allclose(rc.grad, torch.tensor([0.0, -0.5]), atol=1e-6)


def test_bradley_terry_loss_shift_invariance_and_gradient():
    g = _g(2)
    rc = torch.randn(8, generator=g, dtype=D).requires_grad_(True)
    rr = torch.randn(8, generator=g, dtype=D).requires_grad_(True)
    loss, _ = ex.bradley_terry_loss(rc, rr)
    loss.backward()
    shifted, _ = ex.bradley_terry_loss(rc.detach() + 7.5, rr.detach() + 7.5)
    assert torch.allclose(loss.detach(), shifted, atol=1e-12), "BT only sees reward differences"
    w = torch.sigmoid(-(rc - rr)).detach() / 8
    assert torch.allclose(rc.grad, -w, atol=1e-12), "dL/dr_chosen = -sigmoid(r_rejected - r_chosen) / N"
    assert torch.allclose(rr.grad, w, atol=1e-12)


def test_bradley_terry_accuracy_counts_ties_as_half():
    r = torch.zeros(10)
    loss, acc = ex.bradley_terry_loss(r, r.clone())
    assert abs(float(loss) - math.log(2)) < 1e-6, "a constant reward model has loss log 2"
    assert abs(float(acc) - 0.5) < 1e-7, "a constant reward model must score accuracy 0.5, not 0 or 1"
    _, acc2 = ex.bradley_terry_loss(torch.tensor([1.0, 0.0, 3.0, 5.0]), torch.tensor([0.0, 1.0, 3.0, 2.0]))
    assert abs(float(acc2) - 0.625) < 1e-7, "(1 + 0 + 0.5 + 1) / 4"
    assert not acc2.requires_grad


# ---------------------------------------------------------------------------
# Exercise 2: sequence_logprobs
# ---------------------------------------------------------------------------
def _seq_batch(seed=3, V=11):
    g = _g(seed)
    B, T = 3, 8
    ids = torch.randint(1, V, (B, T), generator=g)
    prompt_len, total_len = [2, 3, 1], [6, 8, 4]
    mask = torch.zeros(B, T, dtype=torch.long)
    for b in range(B):
        mask[b, prompt_len[b] : total_len[b]] = 1
        ids[b, total_len[b] :] = 0                       # padding id
    logits = torch.randn(B, T, V, generator=g, dtype=D) * 2
    return logits, ids, mask


def _ref_seq_logprobs(logits, ids, mask):
    out = torch.zeros(logits.shape[0], dtype=D)
    for b in range(logits.shape[0]):
        for t in range(1, logits.shape[1]):
            if mask[b, t]:
                out[b] += torch.log_softmax(logits[b, t - 1].double(), dim=-1)[ids[b, t]]
    return out


def test_sequence_logprobs_matches_loop_reference():
    logits, ids, mask = _seq_batch()
    out = ex.sequence_logprobs(logits, ids, mask)
    assert out.shape == (3,)
    assert torch.allclose(out.double(), _ref_seq_logprobs(logits, ids, mask), atol=1e-10), \
        "sum of log p(token t | tokens < t) over response tokens only"


def test_sequence_logprobs_shifts_labels_by_one():
    _, ids, mask = _seq_batch(4)
    V = 11
    logits = torch.full((3, 8, V), -50.0, dtype=D)
    logits[:, :-1].scatter_(-1, ids[:, 1:].unsqueeze(-1), 50.0)   # logits[t] predicts ids[t + 1]
    out = ex.sequence_logprobs(logits, ids, mask)
    assert out.abs().max() < 1e-6, "logits[:, t - 1] scores input_ids[:, t]: a perfect predictor gives log p = 0"


def test_sequence_logprobs_ignores_prompt_and_padding():
    logits, ids, mask = _seq_batch(5)
    base = ex.sequence_logprobs(logits, ids, mask)
    noisy = logits.clone()
    for b in range(3):
        for t in range(7):
            if not mask[b, t + 1]:                                   # predicts a prompt or pad token
                noisy[b, t] += 10 * torch.randn(11, generator=_g(b * 10 + t), dtype=D)
    assert torch.allclose(ex.sequence_logprobs(noisy, ids, mask), base, atol=1e-10), \
        "positions that predict prompt or padding tokens must not count (shift the mask with the labels)"
    first_resp = int(mask[0].nonzero()[0])
    bumped = logits.clone()
    bumped[0, first_resp - 1] += 5 * torch.randn(11, generator=_g(99), dtype=D)
    assert not torch.allclose(ex.sequence_logprobs(bumped, ids, mask)[0], base[0]), \
        "the prediction of the first response token comes from the last prompt position"


def test_sequence_logprobs_is_exact_for_huge_logits():
    logits, ids, mask = _seq_batch(6)
    big = (logits * 5e3).float()
    out = ex.sequence_logprobs(big, ids, mask)
    ref = _ref_seq_logprobs(big.double(), ids, mask)
    assert torch.isfinite(out).all(), "log(softmax(x)) underflows to log(0); use log_softmax"
    assert torch.allclose(out.double(), ref, rtol=1e-5)


def test_sequence_logprobs_gradient_only_reaches_response_predictions():
    logits, ids, mask = _seq_batch(7)
    logits = logits.clone().requires_grad_(True)
    ex.sequence_logprobs(logits, ids, mask).sum().backward()
    used = torch.zeros(3, 8, dtype=torch.bool)
    used[:, :-1] = mask[:, 1:].bool()
    gnorm = logits.grad.abs().sum(-1)
    assert (gnorm[~used] == 0).all(), "no gradient into positions that predict prompt or padding"
    assert (gnorm[used] > 0).all()


# ---------------------------------------------------------------------------
# Exercise 3: kl_estimators
# ---------------------------------------------------------------------------
def test_kl_estimators_hand_values():
    k1, k2, k3 = ex.kl_estimators(torch.tensor([math.log(0.5)], dtype=D), torch.tensor([math.log(0.25)], dtype=D))
    lr = math.log(0.5)                                   # log(pi_ref / pi)
    assert abs(float(k1) - (-lr)) < 1e-12, "k1 = log pi - log pi_ref = log 2 here"
    assert abs(float(k2) - lr**2 / 2) < 1e-12
    assert abs(float(k3) - ((0.5 - 1) - lr)) < 1e-12, "k3 = (r - 1) - log r with r = pi_ref / pi = 0.5"


def test_k1_and_k3_are_unbiased_for_kl_policy_to_ref():
    p = torch.tensor([0.4, 0.3, 0.15, 0.1, 0.05], dtype=D)       # policy
    q = torch.tensor([0.1, 0.2, 0.3, 0.2, 0.2], dtype=D)         # reference
    kl = float((p * (p / q).log()).sum())                        # KL(pi || pi_ref) = 0.4336
    x = torch.multinomial(p, 200_000, replacement=True, generator=_g(8))
    k1, k2, k3 = ex.kl_estimators(p.log()[x], q.log()[x])
    for name, k in (("k1", k1), ("k3", k3)):
        se = float(k.std()) / math.sqrt(len(x))
        assert abs(float(k.mean()) - kl) < 4 * se, f"{name} must be unbiased for KL(pi || pi_ref) under x ~ pi"
    assert abs(float(k2.mean()) - kl) > 0.02, "k2 is biased at this KL (its mean is not the KL)"


def test_kl_estimators_signs():
    lr = torch.linspace(-20, 20, 401, dtype=D)
    k1, k2, k3 = ex.kl_estimators(torch.zeros_like(lr), lr)
    assert (k2 >= 0).all() and (k3 >= 0).all(), "k2 and k3 are non-negative for every sample"
    assert (k1 < 0).any(), "k1 is negative whenever pi_ref(x) > pi(x)"
    assert torch.isfinite(k3).all()


def test_k3_is_accurate_near_ratio_one_in_float32():
    lr = torch.full((4,), 1e-3, dtype=torch.float32)
    _, _, k3 = ex.kl_estimators(torch.zeros_like(lr), lr)
    true = math.expm1(1e-3) - 1e-3                                # 5.0017e-07
    assert torch.allclose(k3.double(), torch.full((4,), true, dtype=D), rtol=1e-3), \
        "exp(x) - 1 cancels catastrophically near x = 0 in float32; use torch.expm1"


# ---------------------------------------------------------------------------
# Exercise 4: shaped_rewards
# ---------------------------------------------------------------------------
def test_shaped_rewards_hand_example():
    logp = torch.tensor([[-1.0, -2.0, -0.5], [-1.0, -1.0, 9.0]], dtype=D)
    ref = torch.tensor([[-1.5, -1.0, -0.5], [-2.0, -0.5, 9.0]], dtype=D)
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
    out = ex.shaped_rewards(torch.tensor([2.0, -1.0], dtype=D), logp, ref, mask, beta=0.1)
    expected = torch.tensor([[-0.05, 0.1, 2.0], [-0.1, 0.05 - 1.0, 0.0]], dtype=D)
    assert torch.allclose(out, expected, atol=1e-12), \
        "-beta * (logp - logp_ref) per token, the score added at each row's LAST response token"


def test_shaped_rewards_score_goes_on_the_last_real_token():
    g = _g(9)
    lengths, T = [5, 2, 7, 1], 7
    mask = _right_mask(lengths, T)
    logp = torch.randn(4, T, generator=g, dtype=D)
    ref = torch.randn(4, T, generator=g, dtype=D)
    logp[mask == 0], ref[mask == 0] = 7.0, -7.0                   # garbage on padding
    score = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=D)
    out = ex.shaped_rewards(score, logp, ref, mask, beta=0.0)
    assert (out[mask == 0] == 0).all(), "padding gets reward 0"
    for b, L in enumerate(lengths):
        assert out[b, L - 1] == score[b], f"row {b}: the score goes at index {L - 1}, not at column -1"
        assert (out[b, : L - 1] == 0).all()
    clean = ex.shaped_rewards(score, logp, ref, mask, beta=0.1)
    logp[mask == 0], ref[mask == 0] = float("inf"), float("nan")
    assert torch.allclose(ex.shaped_rewards(score, logp, ref, mask, beta=0.1), clean, atol=1e-12), \
        "padding may hold inf or nan: select with torch.where, don't multiply by the mask (NaN * 0 = NaN)"


def test_shaped_rewards_sum_is_the_kl_penalized_score():
    g = _g(10)
    mask = _right_mask([6, 3, 4], 6)
    logp = torch.randn(3, 6, generator=g, dtype=D)
    ref = torch.randn(3, 6, generator=g, dtype=D)
    logp[mask == 0] = 3.0
    score = torch.randn(3, generator=g, dtype=D)
    out = ex.shaped_rewards(score, logp, ref, mask, beta=0.05)
    seq = score - 0.05 * ((logp - ref) * mask).sum(1)
    assert torch.allclose(out.sum(1), seq, atol=1e-12), "sum_t r_t = score - beta * log(pi(y|x) / pi_ref(y|x))"


# ---------------------------------------------------------------------------
# Exercise 5: masked_whiten
# ---------------------------------------------------------------------------
def test_masked_whiten_mean_zero_population_variance_one():
    x = torch.tensor([[1.0, 2.0, 4.0, 0.0], [8.0, -3.0, 0.0, 0.0]], dtype=D)
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
    out = ex.masked_whiten(x, mask, eps=0.0)
    v = out[mask.bool()]
    assert abs(float(v.mean())) < 1e-12
    assert abs(float((v**2).mean()) - 1.0) < 1e-10, \
        "use the population variance (divide by n = 5), not the unbiased n - 1"


def test_masked_whiten_ignores_padding_values():
    g = _g(11)
    x = torch.randn(3, 6, generator=g, dtype=D)
    mask = _right_mask([6, 2, 4], 6)
    a = ex.masked_whiten(x, mask)
    x2 = x.clone()
    x2[mask == 0] = 1e6
    b = ex.masked_whiten(x2, mask)
    assert torch.allclose(a, b, atol=1e-12), "statistics come from masked entries only"
    assert (a[mask == 0] == 0).all(), "output is 0 on padding"
    x3 = x.clone()
    x3[mask == 0] = float("nan")
    assert torch.allclose(ex.masked_whiten(x3, mask), a, atol=1e-12), \
        "padding may hold nan: select with torch.where, don't multiply by the mask (NaN * 0 = NaN)"


def test_masked_whiten_without_shift_keeps_the_mean():
    g = _g(12)
    x = 3.0 + 2.0 * torch.randn(4, 5, generator=g, dtype=D)
    mask = _right_mask([5, 3, 1, 4], 5)
    out = ex.masked_whiten(x, mask, shift_mean=False)
    v, xv = out[mask.bool()], x[mask.bool()]
    assert abs(float(v.mean() - xv.mean())) < 1e-10, "shift_mean=False adds the mean back (rewards keep their sign)"
    assert abs(float(v.std(unbiased=False)) - 1.0) < 1e-6


def test_masked_whiten_matches_reference():
    g = _g(13)
    x = torch.randn(5, 7, generator=g, dtype=D) * 4 + 1
    mask = (torch.rand(5, 7, generator=g) > 0.3).long()
    out = ex.masked_whiten(x, mask, eps=1e-8)
    v = x[mask.bool()]
    ref = (x - v.mean()) / torch.sqrt(v.var(unbiased=False) + 1e-8) * mask
    assert torch.allclose(out, ref, atol=1e-10)


# ---------------------------------------------------------------------------
# Exercise 6: token_gae
# ---------------------------------------------------------------------------
def _ref_gae(rewards, values, mask, gamma, lam):
    B, T = rewards.shape
    adv = torch.zeros(B, T, dtype=D)
    for b in range(B):
        L = int(mask[b].sum())
        a_next = 0.0
        for t in reversed(range(L)):
            v_next = float(values[b, t + 1]) if t + 1 < L else 0.0
            delta = float(rewards[b, t]) + gamma * v_next - float(values[b, t])
            a_next = delta + gamma * lam * a_next
            adv[b, t] = a_next
    return adv, (adv + values.double()) * mask


def test_token_gae_hand_example():
    r = torch.tensor([[0.0, 0.0, 1.0]], dtype=D)
    v = torch.tensor([[0.5, 0.2, 0.4]], dtype=D)
    adv, ret = ex.token_gae(r, v, torch.ones(1, 3), gamma=1.0, lam=0.5)
    # deltas: 0 + 0.2 - 0.5 = -0.3, 0 + 0.4 - 0.2 = 0.2, 1 + 0 - 0.4 = 0.6
    expected = torch.tensor([[-0.3 + 0.5 * (0.2 + 0.5 * 0.6), 0.2 + 0.5 * 0.6, 0.6]], dtype=D)
    assert torch.allclose(adv, expected, atol=1e-12), "A_t = delta_t + gamma * lam * A_{t+1}, computed right to left"
    assert torch.allclose(ret, expected + v, atol=1e-12), "returns = advantages + values"


def test_token_gae_lambda_one_is_reward_to_go_minus_value():
    g = _g(14)
    mask = _right_mask([5, 3], 5)
    r = torch.randn(2, 5, generator=g, dtype=D) * mask
    v = torch.randn(2, 5, generator=g, dtype=D) * mask
    adv, ret = ex.token_gae(r, v, mask, gamma=1.0, lam=1.0)
    rtg = torch.flip(torch.cumsum(torch.flip(r, [1]), 1), [1]) * mask
    assert torch.allclose(ret, rtg, atol=1e-12), "with gamma = lambda = 1 the value target is the reward-to-go"
    assert torch.allclose(adv, (rtg - v) * mask, atol=1e-12)


def test_token_gae_lambda_zero_is_the_td_error():
    g = _g(15)
    mask = _right_mask([4, 4, 2], 4)
    r = torch.randn(3, 4, generator=g, dtype=D) * mask
    v = torch.randn(3, 4, generator=g, dtype=D) * mask
    adv, _ = ex.token_gae(r, v, mask, gamma=0.9, lam=0.0)
    v_next = torch.cat([v[:, 1:], torch.zeros(3, 1, dtype=D)], 1) * torch.cat([mask[:, 1:], torch.zeros(3, 1)], 1)
    assert torch.allclose(adv, (r + 0.9 * v_next - v) * mask, atol=1e-12), \
        "lambda = 0 gives the one-step TD error delta_t = r_t + gamma V_{t+1} - V_t"


def test_token_gae_padding_values_do_not_leak():
    g = _g(16)
    mask = _right_mask([3, 6, 1], 6)
    r = torch.randn(3, 6, generator=g, dtype=D) * mask
    v = torch.randn(3, 6, generator=g, dtype=D) * mask
    clean = ex.token_gae(r, v, mask, gamma=1.0, lam=0.95)
    v_bad = v.clone()
    v_bad[mask == 0] = 1e3
    dirty = ex.token_gae(r, v_bad, mask, gamma=1.0, lam=0.95)
    assert torch.allclose(dirty[0], clean[0], atol=1e-10), \
        "the value after the last (EOS) token must be 0, not whatever sits in the padding"
    assert torch.allclose(dirty[1], clean[1], atol=1e-10)
    assert (dirty[0][mask == 0] == 0).all() and (dirty[1][mask == 0] == 0).all()
    r_nan, v_inf = r.clone(), v.clone()
    r_nan[mask == 0], v_inf[mask == 0] = float("nan"), float("inf")
    worst = ex.token_gae(r_nan, v_inf, mask, gamma=1.0, lam=0.95)
    assert torch.allclose(worst[0], clean[0], atol=1e-10) and torch.allclose(worst[1], clean[1], atol=1e-10), \
        "padding may hold inf or nan: select with torch.where, don't multiply by the mask (NaN * 0 = NaN)"


def test_token_gae_matches_loop_reference():
    g = _g(17)
    mask = _right_mask([7, 2, 5, 4], 7)
    r = torch.randn(4, 7, generator=g, dtype=D) * mask
    v = torch.randn(4, 7, generator=g, dtype=D) * mask
    adv, ret = ex.token_gae(r, v, mask, gamma=0.99, lam=0.95)
    ref_adv, ref_ret = _ref_gae(r, v, mask, 0.99, 0.95)
    assert torch.allclose(adv, ref_adv, atol=1e-12), "delta uses gamma; the recursion uses gamma * lambda"
    assert torch.allclose(ret, ref_ret, atol=1e-12)


# ---------------------------------------------------------------------------
# Exercise 7: ppo_losses
# ---------------------------------------------------------------------------
def _ppo_inputs(seed=18):
    g = _g(seed)
    B, T = 3, 5
    mask = _right_mask([5, 2, 4], T)
    old = torch.randn(B, T, generator=g, dtype=D) - 2
    logp = old + 0.4 * torch.randn(B, T, generator=g, dtype=D)
    adv = torch.randn(B, T, generator=g, dtype=D)
    old_v = torch.randn(B, T, generator=g, dtype=D)
    v = old_v + 0.5 * torch.randn(B, T, generator=g, dtype=D)
    ret = torch.randn(B, T, generator=g, dtype=D)
    return logp, old, adv, v, old_v, ret, mask


def test_ppo_losses_on_policy_values():
    logp, _, adv, v, _, ret, mask = _ppo_inputs()
    out = ex.ppo_losses(logp, logp.clone(), adv, v, v.clone(), ret, mask)
    m = mask.double()
    assert torch.allclose(out["policy_loss"], -(adv * m).sum() / m.sum(), atol=1e-12), \
        "at ratio 1 the policy loss is minus the token-level mean advantage"
    assert float(out["clipfrac"]) == 0.0 and abs(float(out["approx_kl"])) < 1e-15


def test_ppo_losses_match_reference():
    logp, old, adv, v, old_v, ret, mask = _ppo_inputs(19)
    out = ex.ppo_losses(logp, old, adv, v, old_v, ret, mask, clip_eps=0.2, value_clip=0.2)
    m = mask.double()
    mm = lambda z: (z * m).sum() / m.sum()  # noqa: E731
    ratio = torch.exp(logp - old)
    s1, s2 = ratio * adv, ratio.clamp(0.8, 1.2) * adv
    vc = old_v + (v - old_v).clamp(-0.2, 0.2)
    assert torch.allclose(out["policy_loss"], mm(-torch.min(s1, s2)), atol=1e-12)
    assert torch.allclose(out["value_loss"], 0.5 * mm(torch.max((v - ret) ** 2, (vc - ret) ** 2)), atol=1e-12)
    assert torch.allclose(out["clipfrac"], mm((s2 < s1).double()), atol=1e-12)
    assert torch.allclose(out["approx_kl"], mm(ratio - 1 - (logp - old)), atol=1e-12)
    assert not out["clipfrac"].requires_grad and not out["approx_kl"].requires_grad


def test_ppo_clip_removes_gradient_only_when_it_should():
    ratios = torch.tensor([[1.5, 0.5, 1.5, 0.5]], dtype=D)
    adv = torch.tensor([[1.0, 1.0, -1.0, -1.0]], dtype=D)
    logp = ratios.log().clone().requires_grad_(True)
    zeros = torch.zeros(1, 4, dtype=D)
    out = ex.ppo_losses(logp, zeros, adv, zeros, zeros, zeros, torch.ones(1, 4), clip_eps=0.2)
    out["policy_loss"].backward()
    g = logp.grad[0]
    assert g[0] == 0 and g[3] == 0, \
        "A > 0 with ratio > 1 + eps, and A < 0 with ratio < 1 - eps, are clipped: no gradient"
    assert g[1] != 0 and g[2] != 0, "the min keeps the unclipped (pessimistic) term for the other two"
    assert abs(float(out["clipfrac"]) - 0.5) < 1e-12, "clipfrac counts tokens where the clipped branch is active"


def test_ppo_value_loss_takes_the_max():
    z = torch.zeros(1, 1, dtype=D)
    one = torch.ones(1, 1, dtype=D)
    out = ex.ppo_losses(z, z, z, one, z, one, torch.ones(1, 1), value_clip=0.2)
    # unclipped error (1 - 1)^2 = 0; clipped value 0.2 has error 0.64; max -> 0.64, times 0.5
    assert abs(float(out["value_loss"]) - 0.32) < 1e-12, "value_loss = 0.5 * max(unclipped, clipped) squared error"


def test_ppo_losses_are_token_level_means_and_ignore_padding():
    logp, old, adv, v, old_v, ret, mask = _ppo_inputs(20)
    base = ex.ppo_losses(logp, old, adv, v, old_v, ret, mask)
    pad = mask == 0
    logp2, adv2, v2, ret2 = logp.clone(), adv.clone(), v.clone(), ret.clone()
    logp2[pad], adv2[pad], v2[pad], ret2[pad] = 3.0, 100.0, 50.0, -50.0
    out = ex.ppo_losses(logp2, old, adv2, v2, old_v, ret2, mask)
    for k in ("policy_loss", "value_loss", "clipfrac", "approx_kl"):
        assert torch.allclose(out[k], base[k], atol=1e-12), f"{k} must ignore padded tokens"
    # token-level mean: one long row and one short row with different losses
    z = torch.zeros(2, 4, dtype=D)
    a = torch.tensor([[1.0, 1.0, 1.0, 1.0], [-3.0, 0.0, 0.0, 0.0]], dtype=D)
    m = _right_mask([4, 1], 4)
    pl = ex.ppo_losses(z, z, a, z, z, z, m)["policy_loss"]
    assert abs(float(pl) - (-(4 - 3) / 5)) < 1e-12, "average over all 5 tokens, not the mean of per-row means"


def test_ppo_losses_use_their_own_clip_ranges():
    logp, old, adv, v, old_v, ret, mask = _ppo_inputs(37)
    out = ex.ppo_losses(logp, old, adv, v, old_v, ret, mask, clip_eps=0.1, value_clip=0.5)
    m = mask.double()
    mm = lambda z: (z * m).sum() / m.sum()  # noqa: E731
    ratio = torch.exp(logp - old)
    s1, s2 = ratio * adv, ratio.clamp(0.9, 1.1) * adv
    vc = old_v + (v - old_v).clamp(-0.5, 0.5)
    assert torch.allclose(out["policy_loss"], mm(-torch.min(s1, s2)), atol=1e-12), \
        "the ratio is clipped to [1 - clip_eps, 1 + clip_eps]"
    assert torch.allclose(out["clipfrac"], mm((s2 < s1).double()), atol=1e-12)
    assert torch.allclose(out["value_loss"], 0.5 * mm(torch.max((v - ret) ** 2, (vc - ret) ** 2)), atol=1e-12), \
        "the value head is clipped by value_clip, not by clip_eps"


def test_ppo_losses_padding_may_hold_inf_and_nan():
    logp, old, adv, v, old_v, ret, mask = _ppo_inputs(38)
    pad = mask == 0
    lp, vv = logp.clone().requires_grad_(True), v.clone().requires_grad_(True)
    base = ex.ppo_losses(lp, old, adv, vv, old_v, ret, mask)
    (base["policy_loss"] + base["value_loss"]).backward()
    lp2, old2, adv2, v2, ov2, ret2 = (t.clone() for t in (logp, old, adv, v, old_v, ret))
    lp2[pad], old2[pad], adv2[pad] = float("inf"), float("-inf"), float("nan")
    v2[pad], ov2[pad], ret2[pad] = float("nan"), float("inf"), float("-inf")
    lp2.requires_grad_(True)
    v2.requires_grad_(True)
    out = ex.ppo_losses(lp2, old2, adv2, v2, ov2, ret2, mask)
    for k in ("policy_loss", "value_loss", "clipfrac", "approx_kl"):
        assert torch.allclose(out[k].detach(), base[k].detach(), atol=1e-12), \
            f"{k}: padding may hold inf or nan; select with torch.where, don't multiply by the mask (NaN * 0 = NaN)"
    (out["policy_loss"] + out["value_loss"]).backward()
    assert torch.isfinite(lp2.grad).all() and torch.isfinite(v2.grad).all(), \
        "NaN gradients on padding reach the model: select the inputs BEFORE computing, not the result after"
    assert torch.allclose(lp2.grad, lp.grad, atol=1e-12) and torch.allclose(v2.grad, vv.grad, atol=1e-12)


# ---------------------------------------------------------------------------
# Exercise 8: dpo_loss
# ---------------------------------------------------------------------------
def _dpo_inputs(seed=21, n=16):
    g = _g(seed)
    return [torch.randn(n, generator=g, dtype=D) * 5 - 40 for _ in range(4)]


def test_dpo_loss_is_log2_at_initialization():
    pc, pr, _, _ = _dpo_inputs()
    losses, cr, rr = ex.dpo_loss(pc, pr, pc.clone(), pr.clone(), beta=0.1)
    assert losses.shape == (16,)
    assert torch.allclose(losses, torch.full((16,), math.log(2), dtype=D), atol=1e-12), \
        "policy == reference gives h = 0 and loss log 2 for every pair"
    assert (cr == 0).all() and (rr == 0).all()


def test_dpo_loss_matches_the_paper():
    pc, pr, rc, rr = _dpo_inputs(22)
    losses, cr, rj = ex.dpo_loss(pc, pr, rc, rr, beta=0.5)
    ref = -F.logsigmoid(0.5 * ((pc - pr) - (rc - rr)))
    assert torch.allclose(losses, ref, atol=1e-12), "-log sigmoid(beta * [(pi_c - ref_c) - (pi_r - ref_r)])"
    assert torch.allclose(cr, 0.5 * (pc - rc), atol=1e-12) and torch.allclose(rj, 0.5 * (pr - rr), atol=1e-12)
    assert not cr.requires_grad and not rj.requires_grad


def test_dpo_gradient_is_weighted_by_the_wrong_implicit_reward_margin():
    pc, pr, rc, rr = _dpo_inputs(23)
    pc, pr = pc.requires_grad_(True), pr.requires_grad_(True)
    beta = 0.2
    losses, cr, rj = ex.dpo_loss(pc, pr, rc, rr, beta=beta)
    assert not cr.requires_grad and not rj.requires_grad, "detach the implicit rewards: they are for logging"
    losses.sum().backward()
    w = torch.sigmoid(rj - cr)                         # sigma(r_hat_l - r_hat_w)
    assert torch.allclose(pc.grad, -beta * w, atol=1e-12), "dL/dlog pi(y_w) = -beta * sigma(r_hat_l - r_hat_w)"
    assert torch.allclose(pr.grad, beta * w, atol=1e-12)


def test_dpo_loss_is_stable_at_extreme_margins():
    pc = torch.tensor([1e4, -1e4], requires_grad=True)
    z = torch.zeros(2)
    losses, _, _ = ex.dpo_loss(pc, z, z, z, beta=1.0)
    assert torch.isfinite(losses).all(), "use F.logsigmoid, not log(sigmoid(.))"
    assert torch.allclose(losses, torch.tensor([0.0, 1e4]), rtol=1e-6)
    losses.sum().backward()
    assert torch.isfinite(pc.grad).all()


def test_dpo_label_smoothing_is_conservative():
    pc, pr, rc, rr = _dpo_inputs(24)
    losses, _, _ = ex.dpo_loss(pc, pr, rc, rr, beta=0.3, label_smoothing=0.1)
    h = (pc - pr) - (rc - rr)
    ref = -0.9 * F.logsigmoid(0.3 * h) - 0.1 * F.logsigmoid(-0.3 * h)
    assert torch.allclose(losses, ref, atol=1e-12)
    # cDPO's minimum sits at a finite margin beta * h = log((1 - ls) / ls)
    h_star = torch.tensor([math.log(0.9 / 0.1) / 0.3], dtype=D, requires_grad=True)
    z = torch.zeros(1, dtype=D)
    loss, _, _ = ex.dpo_loss(h_star, z, z, z, beta=0.3, label_smoothing=0.1)
    loss.sum().backward()
    assert abs(float(h_star.grad)) < 1e-12, "with label smoothing the loss stops pushing at a finite margin"


def test_ipo_loss_and_unknown_type():
    pc, pr, rc, rr = _dpo_inputs(25)
    losses, _, _ = ex.dpo_loss(pc, pr, rc, rr, beta=0.1, loss_type="ipo")
    h = (pc - pr) - (rc - rr)
    assert torch.allclose(losses, (h - 5.0) ** 2, atol=1e-10), "IPO regresses h (no beta inside) onto 1 / (2 beta)"
    with pytest.raises(ValueError):
        ex.dpo_loss(pc, pr, rc, rr, loss_type="hinge-typo")


# ---------------------------------------------------------------------------
# Exercise 9: kl_optimal_policy
# ---------------------------------------------------------------------------
def _bandit(K=6, seed=26):
    g = _g(seed)
    ref = torch.log_softmax(torch.randn(K, generator=g, dtype=D) * 1.5, dim=0)
    r = torch.randn(K, generator=g, dtype=D) * 2
    return ref, r


def _objective(logpi, ref, r, beta):
    pi = logpi.exp()
    return (pi * r).sum(-1) - beta * (pi * (logpi - ref)).sum(-1)


def test_kl_optimal_policy_matches_the_formula():
    ref, r = _bandit()
    logpi, logZ = ex.kl_optimal_policy(ref, r, beta=0.7)
    w = ref.exp() * torch.exp(r / 0.7)
    assert torch.allclose(logpi.exp(), w / w.sum(), atol=1e-12), "pi* = pi_ref exp(r / beta) / Z (the reference matters)"
    assert torch.allclose(logZ, w.sum().log(), atol=1e-12)


def test_kl_optimal_policy_reparameterizes_the_reward():
    ref, r = _bandit(seed=27)
    for beta in (0.1, 1.0, 5.0):
        logpi, logZ = ex.kl_optimal_policy(ref, r, beta)
        assert torch.allclose(beta * (logpi - ref), r - beta * logZ, atol=1e-10), \
            "DPO eq. 5: r = beta log(pi* / pi_ref) + beta log Z"


def test_kl_optimal_policy_maximizes_the_objective():
    ref, r = _bandit(seed=28)
    beta = 0.5
    logpi, logZ = ex.kl_optimal_policy(ref, r, beta)
    best = _objective(logpi, ref, r, beta)
    assert abs(float(best) - beta * float(logZ)) < 1e-10, "the optimal value is beta log Z"
    others = torch.log_softmax(logpi + 0.3 * torch.randn(200, 6, generator=_g(1), dtype=D), dim=-1)
    assert (_objective(others, ref, r, beta) < best).all(), "any other policy scores lower"


def test_kl_optimal_policy_limits_and_stability():
    ref, r = _bandit(seed=29)
    r = r * 5                                                    # |r| up to about 10
    cold, _ = ex.kl_optimal_policy(ref, r, beta=1e-4)
    assert torch.isfinite(cold).all(), "use logsumexp: r / beta is about 1e5 here"
    assert int(cold.argmax()) == int(r.argmax()) and float(cold.max().exp()) > 1 - 1e-9, \
        "beta -> 0: all mass on the best response"
    hot, _ = ex.kl_optimal_policy(ref, r, beta=1e6)
    assert torch.allclose(hot, ref, atol=1e-4), "beta -> infinity: pi* = pi_ref"


def test_kl_optimal_policy_batched_and_shift_invariant():
    g = _g(30)
    ref = torch.log_softmax(torch.randn(3, 2, 5, generator=g, dtype=D), -1)
    r = torch.randn(3, 2, 5, generator=g, dtype=D)
    logpi, logZ = ex.kl_optimal_policy(ref, r, 0.25)
    assert logpi.shape == (3, 2, 5) and logZ.shape == (3, 2), "normalize over the last axis only"
    logpi2, logZ2 = ex.kl_optimal_policy(ref, r + 3.0, 0.25)
    assert torch.allclose(logpi2, logpi, atol=1e-12), "adding a constant to r does not change pi*"
    assert torch.allclose(logZ2, logZ + 12.0, atol=1e-10), "it shifts log Z by c / beta"


# ---------------------------------------------------------------------------
# Exercise 10: dpo_fit_bandit
# ---------------------------------------------------------------------------
def _bt_pairs(r, pairs):
    pairs = torch.tensor(pairs)
    return pairs, torch.sigmoid(r[pairs[:, 0]] - r[pairs[:, 1]])


def test_dpo_bandit_recovers_pi_star_from_all_pairs():
    ref, r = _bandit(seed=31)
    pairs, pref = _bt_pairs(r, list(itertools.combinations(range(6), 2)))
    logpi = ex.dpo_fit_bandit(ref, pairs, pref, beta=0.5)
    star, _ = ex.kl_optimal_policy(ref, r, 0.5)
    assert logpi.shape == (6,) and not logpi.requires_grad
    assert torch.allclose(logpi, star, atol=1e-4), \
        "with Bradley-Terry labels DPO's minimizer is pi_ref exp(r / beta) / Z"


def test_dpo_bandit_recovers_pi_star_from_a_chain_of_pairs():
    ref, r = _bandit(seed=32)
    pairs, pref = _bt_pairs(r, [(k, k + 1) for k in range(5)])
    logpi = ex.dpo_fit_bandit(ref, pairs, pref, beta=1.0)
    star, _ = ex.kl_optimal_policy(ref, r, 1.0)
    assert torch.allclose(logpi, star, atol=1e-4), "a connected chain of comparisons pins down every reward gap"


def test_dpo_bandit_implicit_reward_equals_true_reward_up_to_a_constant():
    ref, r = _bandit(seed=33)
    pairs, pref = _bt_pairs(r, list(itertools.combinations(range(6), 2)))
    beta = 2.0
    logpi = ex.dpo_fit_bandit(ref, pairs, pref, beta=beta)
    implicit = beta * (logpi - ref)
    gap = implicit - r
    assert float(gap.max() - gap.min()) < 1e-3, "beta log(pi / pi_ref) recovers r up to the shift beta log Z"


def test_dpo_bandit_unpaired_responses_only_move_together():
    ref, r = _bandit(seed=34)
    pairs, pref = _bt_pairs(r, list(itertools.combinations(range(4), 2)))     # responses 4, 5 unseen
    logpi = ex.dpo_fit_bandit(ref, pairs, pref, beta=0.5)
    assert abs(float((logpi[4] - logpi[5]) - (ref[4] - ref[5]))) < 1e-6, \
        "responses in no pair get no gradient: their logits stay at the reference"
    seen = 0.5 * (logpi[:4] - ref[:4]) - r[:4]
    assert float(seen.max() - seen.min()) < 1e-3, "the compared responses still match pi* among themselves"
    assert abs(float(logpi[4] - ref[4])) > 1e-3, "but their probability changes through the normalizer"


def test_dpo_bandit_ties_keep_the_reference():
    ref, _ = _bandit(seed=35)
    pairs = torch.tensor(list(itertools.combinations(range(6), 2)))
    logpi = ex.dpo_fit_bandit(ref, pairs, torch.full((15,), 0.5, dtype=D), beta=0.5, steps=200)
    assert torch.allclose(logpi, ref, atol=1e-6), "all-tie labels leave the policy at pi_ref"


# ---------------------------------------------------------------------------
# Debug drill D1: debug_reward_model.py
# ---------------------------------------------------------------------------
def test_debug_reward_score_does_not_depend_on_padding():
    torch.manual_seed(0)
    model = dbg_rm.TinyRewardModel()
    seq = [3, 7, 9, 2]
    alone = dbg_rm.score(model, [seq])
    padded = dbg_rm.score(model, [seq, [1] * 9])
    assert torch.allclose(alone[0], padded[0], atol=1e-6), \
        "a sequence's reward must not change when its batch is padded to a longer length"


def test_debug_reward_scores_match_one_at_a_time():
    torch.manual_seed(1)
    model = dbg_rm.TinyRewardModel()
    g = _g(36)
    seqs = [torch.randint(1, 32, (n,), generator=g).tolist() for n in (3, 8, 5, 1, 6)]
    batched = dbg_rm.score(model, seqs)
    single = torch.stack([dbg_rm.score(model, [s])[0] for s in seqs])
    assert torch.allclose(batched, single, atol=1e-6)


def test_debug_reward_reads_the_last_real_token():
    torch.manual_seed(2)
    model = dbg_rm.TinyRewardModel()
    ids, mask = dbg_rm.collate([[4, 5, 6], [4, 5, 6, 7, 8]])
    with torch.no_grad():
        values = model.head(model.hidden(ids)).squeeze(-1)
        out = model(ids, mask)
    assert torch.allclose(out, torch.stack([values[0, 2], values[1, 4]]), atol=1e-7), \
        "read the value head at index attention_mask.sum(1) - 1 (the EOS token), not at column -1"


# ---------------------------------------------------------------------------
# Debug drill D2: debug_ppo_update.py
# ---------------------------------------------------------------------------
def _run_d2(lr=0.5):
    logits = torch.zeros(4, requires_grad=True)
    p_old = torch.softmax(logits.detach(), 0)
    actions, adv = dbg_ppo.rollout()
    stats = dbg_ppo.ppo_update(logits, actions, adv, lr=lr)
    p_new = torch.softmax(logits.detach(), 0)
    return stats, p_old, p_new


def test_debug_ppo_ratio_moves_away_from_one_after_the_first_step():
    stats, _, _ = _run_d2()
    assert stats["approx_kl"][0] == 0.0, "the very first minibatch is on-policy"
    assert min(stats["approx_kl"][1:]) > 1e-4, \
        "after the first optimizer step, pi / pi_old must differ from 1: are the old log-probs really old?"


def test_debug_ppo_clipping_activates():
    stats, _, _ = _run_d2()
    assert max(stats["clipfrac"]) > 0.3, "with lr 0.5 and 4 epochs some tokens must hit the clip"


def test_debug_ppo_update_stays_near_the_rollout_policy():
    _, p_old, p_new = _run_d2()
    kl = float((p_new * (p_new / p_old).log()).sum())
    assert kl < 0.2, f"KL(new || old) = {kl:.3f}: the clipped objective should stop the policy near pi_old"
    assert float((p_new / p_old).max()) < 2.0
