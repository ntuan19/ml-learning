"""Tests for Week 16. Run: pytest weeks/w16 -q  (CPU only, a few seconds)."""
import math
import time
from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest
import torch

from mlgrade import load

ex = load(__file__)
dbg_group = load(__file__, "debug_group_order")
dbg_kl = load(__file__, "debug_kl_penalty")


def R(text):
    """A well-formed response with `text` as the final answer."""
    return f"First 3 + 15 = 18. </think> <answer> {text} </answer>"


# ---------------------------------------------------------------- Exercise 1: gsm8k_reward

def test_gsm8k_reward_correct_wrong_and_unformatted():
    assert ex.gsm8k_reward(R("18"), "18") == {"format_reward": 1.0, "answer_reward": 1.0, "reward": 1.0}
    assert ex.gsm8k_reward(R("17"), "18") == {"format_reward": 1.0, "answer_reward": 0.0, "reward": 0.0}, \
        "formatted but wrong: format_reward 1, reward 0"
    out = ex.gsm8k_reward("The answer is 18.", "18")
    assert out == {"format_reward": 0.0, "answer_reward": 0.0, "reward": 0.0}, \
        "a right number with no tags earns nothing: reward requires the format"
    out = ex.gsm8k_reward("I think </think> 18", "18")
    assert out["reward"] == 0.0 and out["format_reward"] == 0.0, "missing <answer> tags"


@pytest.mark.parametrize("answer,truth", [
    ("1,000", "1000"), ("1000", "1,000"), ("$18.00", "18"), ("18.", "18"), ("\\boxed{18}", "18"),
    ("0.5", "1/2"), ("\\frac{1}{2}", "0.5"), ("-3", "-3"), ("25%", "25"), (" 1,234,567 ", "1234567"),
])
def test_gsm8k_reward_normalizes_numbers(answer, truth):
    assert ex.gsm8k_reward(R(answer), truth)["reward"] == 1.0, \
        f"{answer!r} should equal {truth!r} after normalization ($, commas, %, trailing '.', boxed, fractions)"


@pytest.mark.parametrize("answer,truth", [
    ("18 or 20", "18"), ("x = 18", "18"), ("1,00", "100"), ("0.333", "1/3"), ("180", "18"), ("", "18"),
])
def test_gsm8k_reward_rejects_non_answers(answer, truth):
    assert ex.gsm8k_reward(R(answer), truth)["reward"] == 0.0, \
        f"{answer!r} must not match {truth!r}: exactly one number, compared exactly"


def test_gsm8k_reward_blocks_answer_stuffing_and_trailing_text():
    stuffed = "hmm </think> <answer> 17 </answer> <answer> 18 </answer>"
    assert ex.gsm8k_reward(stuffed, "18")["format_reward"] == 0.0, "two <answer> blocks is a reward hack"
    assert ex.gsm8k_reward("a </think> </think> <answer> 18 </answer>", "18")["reward"] == 0.0
    assert ex.gsm8k_reward(R("18") + " So 18 it is.", "18")["format_reward"] == 0.0, \
        "text after </answer> breaks the format"
    assert ex.gsm8k_reward("work </think> then more <answer> 18 </answer>", "18") == \
        {"format_reward": 0.0, "answer_reward": 0.0, "reward": 0.0}, \
        "only whitespace may sit between </think> and <answer>, and no format means no reward"
    assert ex.gsm8k_reward("work</think>\n<answer>18</answer>\n", "18")["reward"] == 1.0, \
        "any whitespace (or none) around the tags is fine"


def test_gsm8k_reward_pathological_answer_is_fast_and_zero():
    t = time.perf_counter()
    out = ex.gsm8k_reward(R("5^{5^{5^{5^5}}}"), "18")
    assert out["reward"] == 0.0 and time.perf_counter() - t < 0.5, \
        "never evaluate the expression: parse a number or give up"
    with pytest.raises(ValueError):
        ex.gsm8k_reward(R("18"), "eighteen")


# ---------------------------------------------------------------- Exercise 2: pass_at_k

def _pass_at_k_exact(n, c, k):
    return float(1 - Fraction(math.comb(n - c, k), math.comb(n, k)))


def test_pass_at_k_matches_brute_force_subsets():
    for n, c, k in [(5, 2, 1), (5, 2, 3), (6, 1, 2), (7, 3, 4), (6, 0, 3), (6, 6, 2)]:
        samples = [1] * c + [0] * (n - c)
        subsets = list(combinations(range(n), k))
        brute = sum(any(samples[i] for i in s) for s in subsets) / len(subsets)
        got = float(np.asarray(ex.pass_at_k(n, c, k)))
        assert abs(got - brute) < 1e-12, f"n={n}, c={c}, k={k}: got {got}, brute force {brute}"


def test_pass_at_k_is_the_unbiased_estimator_not_the_plug_in():
    got = float(np.asarray(ex.pass_at_k(10, 2, 5)))
    assert abs(got - (1 - 56 / 252)) < 1e-12, "1 - C(8,5)/C(10,5) = 0.778; 1 - (1 - c/n)**k = 0.672 is biased"
    assert abs(float(np.asarray(ex.pass_at_k(10, 3, 1))) - 0.3) < 1e-12, "pass@1 is c/n"


def test_pass_at_k_vectorized_edges_and_large_n():
    n = np.array([10, 10, 10, 2000, 2000])
    c = np.array([0, 10, 7, 5, 1])
    got = np.asarray(ex.pass_at_k(n, c, 4), dtype=np.float64)
    assert got.shape == (5,)
    assert got[0] == 0.0 and got[1] == 1.0 and got[2] == 1.0, "c=0 -> 0; n - c < k -> exactly 1"
    big = np.asarray(ex.pass_at_k(2000, 5, 1000), dtype=np.float64)
    assert np.isfinite(big) and abs(float(big) - _pass_at_k_exact(2000, 5, 1000)) < 1e-9, \
        "C(2000, 1000) overflows float64: use the product form"
    assert abs(got[4] - 4 / 2000) < 1e-12
    with pytest.raises(ValueError):
        ex.pass_at_k(3, 1, 4)


# ---------------------------------------------------------------- Exercise 3: rloo_advantages

def test_rloo_hand_values_and_layout():
    r = torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0])          # prompts: [1,0,0,1] and [1,1,0,0]
    got = ex.rloo_advantages(r, 4)
    want = torch.tensor([1 - 1 / 3, -2 / 3, -2 / 3, 1 - 1 / 3, 1 - 1 / 3, 1 - 1 / 3, -2 / 3, -2 / 3])
    assert torch.allclose(got, want, atol=1e-6), "A_j = r_j - mean of the OTHER responses of the same prompt"
    r2 = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])                    # G=3: prompt 0 all right, prompt 1 all wrong
    assert torch.allclose(ex.rloo_advantages(r2, 3), torch.zeros(6)), \
        "consecutive responses form a group: [1,1,1] and [0,0,0] give zero advantages"


def test_rloo_equals_rescaled_mean_baseline_and_keeps_dtype():
    g = torch.Generator().manual_seed(1)
    r = torch.rand(24, generator=g, dtype=torch.float64)
    got = ex.rloo_advantages(r, 6)
    grp = r.view(4, 6)
    want = (6 / 5) * (grp - grp.mean(1, keepdim=True))
    assert got.dtype == torch.float64 and got.shape == (24,)
    assert torch.allclose(got, want.view(-1), atol=1e-12), "RLOO = G/(G-1) * (r - group mean)"
    b = ex.rloo_advantages(torch.tensor([True, False, False, False]), 4)
    assert b.is_floating_point() and torch.allclose(b, torch.tensor([1.0, -1 / 3, -1 / 3, -1 / 3]))
    with pytest.raises(ValueError):
        ex.rloo_advantages(torch.ones(6), 4)
    with pytest.raises(ValueError):
        ex.rloo_advantages(torch.ones(4), 1)


# ---------------------------------------------------------------- Exercise 4: estimator_moments

def _none(r):
    return r


def _mean_baseline(r):
    return r - r.mean()


def _rloo(r):
    G = len(r)
    return r - (r.sum() - r) / (G - 1)


@pytest.mark.parametrize("p", [0.1, 0.5, 0.8])
def test_estimator_no_baseline_is_unbiased_with_known_variance(p):
    G = 6
    mean, var = ex.estimator_moments(p, G, _none)
    assert abs(mean - p * (1 - p)) < 1e-12, "E[g] must equal dJ/dtheta = p(1-p) with no baseline"
    assert abs(var - (1 - p) ** 2 * p * (1 - p) / G) < 1e-12, "Var[g] = (1-p)^2 p(1-p) / G for A = r"


@pytest.mark.parametrize("G", [2, 4, 8])
def test_estimator_mean_baseline_bias_and_rloo_unbiased(G):
    p = 0.3
    m_mean, _ = ex.estimator_moments(p, G, _mean_baseline)
    m_rloo, v_rloo = ex.estimator_moments(p, G, _rloo)
    _, v_none = ex.estimator_moments(p, G, _none)
    assert abs(m_mean - (G - 1) / G * p * (1 - p)) < 1e-12, "the group-mean baseline scales E[g] by (G-1)/G"
    assert abs(m_rloo - p * (1 - p)) < 1e-12, "leave-one-out keeps the estimator unbiased"
    if G >= 4:
        assert v_rloo < v_none, "a good baseline lowers the variance"


def test_estimator_degenerate_policies_have_zero_gradient():
    for p in (0.0, 1.0):
        mean, var = ex.estimator_moments(p, 5, _none)
        assert abs(mean) < 1e-15 and abs(var) < 1e-15, f"p={p}: every sample agrees, nothing to learn"


# ---------------------------------------------------------------- Exercise 5: kl_estimators

def _categorical_pair(V=6, seed=3, temp=1.5):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(V, generator=g, dtype=torch.float64) * temp
    ref_logits = torch.randn(V, generator=g, dtype=torch.float64)
    return logits, ref_logits


def test_kl_estimators_expectations_are_exact_kl():
    logits, ref_logits = _categorical_pair()
    logp, ref_logp = torch.log_softmax(logits, 0), torch.log_softmax(ref_logits, 0)
    p = logp.exp()                                                        # tokens sampled from pi_theta
    kl = torch.sum(p * (logp - ref_logp))
    k1, k2, k3 = ex.kl_estimators(logp, ref_logp)
    assert k1.shape == logp.shape and k3.dtype == torch.float64
    assert torch.allclose((p * k1).sum(), kl, atol=1e-12), "E_pi[k1] = KL(pi || ref)"
    assert torch.allclose((p * k3).sum(), kl, atol=1e-12), \
        "E_pi[k3] = KL(pi || ref); with the ratio inverted you get chi^2 - KL instead"
    assert (p * k2).sum() > 0


def test_kl_estimators_signs_and_zero_at_equality():
    g = torch.Generator().manual_seed(0)
    logp = torch.randn(1000, generator=g, dtype=torch.float64) - 3
    ref_logp = logp + torch.randn(1000, generator=g, dtype=torch.float64)
    k1, k2, k3 = ex.kl_estimators(logp, ref_logp)
    assert (k3 >= 0).all() and (k2 >= 0).all(), "k2 and k3 are never negative"
    assert (k1 < 0).any(), "k1 is negative whenever the reference likes the token more"
    _, _, k3_same = ex.kl_estimators(logp, logp.clone())
    assert torch.equal(k3_same, torch.zeros_like(logp)), "k3 = 0 exactly when the policies agree on the token"
    tiny = ex.kl_estimators(torch.tensor([-2.0]), torch.tensor([-2.0 + 1e-4]))[2]
    assert abs(tiny.item() - 0.5e-8) < 1e-9, "k3 ~ (log r)^2 / 2 near r = 1"


def test_kl_estimator_gradients_as_losses():
    """Sampling distribution held fixed (as in a minibatch), what does each estimator's gradient do?"""
    logits, ref_logits = _categorical_pair(seed=5)
    ref_logp = torch.log_softmax(ref_logits, 0)

    def grad_of(fn):
        th = logits.clone().requires_grad_(True)
        logp = torch.log_softmax(th, 0)
        fn(logp).backward()
        return th.grad

    def est(i):
        return lambda logp: (logp.detach().exp() * ex.kl_estimators(logp, ref_logp)[i]).sum()

    g_fwd = grad_of(lambda logp: (logp.exp() * (logp - ref_logp)).sum())      # grad KL(pi || ref)
    g_rev = grad_of(lambda logp: (ref_logp.exp() * (ref_logp - logp)).sum())  # grad KL(ref || pi)
    assert torch.allclose(grad_of(est(0)), torch.zeros_like(logits), atol=1e-12), \
        "k1 as a loss has zero expected gradient: it regularizes nothing"
    assert torch.allclose(grad_of(est(1)), g_fwd, atol=1e-12), "k2 as a loss gives grad KL(pi || ref)"
    assert torch.allclose(grad_of(est(2)), g_rev, atol=1e-12), \
        "k3 as a loss gives grad KL(ref || pi): keep it differentiable in logp, ratio = ref / pi"


def test_k3_gradient_matches_deepseekmath_coefficient():
    logp = torch.tensor([-0.5, -2.0, -4.0], dtype=torch.float64, requires_grad=True)
    ref_logp = torch.tensor([-1.0, -1.0, -6.0], dtype=torch.float64)
    ex.kl_estimators(logp, ref_logp)[2].sum().backward()
    want = 1 - torch.exp(ref_logp - logp.detach())
    assert torch.allclose(logp.grad, want, atol=1e-12), \
        "d k3 / d log pi = 1 - pi_ref/pi, so -beta*k3 adds beta*(pi_ref/pi - 1) to the gradient coefficient (eq. 21)"


# ---------------------------------------------------------------- Exercise 6: dapo_token_loss

def _per_token_case(ratio, adv, eps_low=0.2, eps_high=0.28):
    logp = torch.log(torch.tensor([[ratio]], dtype=torch.float64)).requires_grad_(True)
    old = torch.zeros(1, 1, dtype=torch.float64)
    loss, frac = ex.dapo_token_loss(logp, old, torch.tensor([adv], dtype=torch.float64),
                                    torch.ones(1, 1, dtype=torch.bool), eps_low, eps_high)
    loss.backward()
    return loss.item(), frac.item(), logp.grad.item()


def test_dapo_clip_cases_by_hand():
    cases = [  # ratio, A, loss, clipped?
        (1.5, 1.0, -1.28, True), (0.5, 1.0, -0.5, False), (0.5, -1.0, 0.8, True), (1.5, -1.0, 1.5, False),
        (1.25, 1.0, -1.25, False), (0.75, -1.0, 0.8, True),
    ]
    for ratio, adv, want, clipped in cases:
        loss, frac, grad = _per_token_case(ratio, adv)
        assert abs(loss - want) < 1e-9, f"ratio {ratio}, A {adv}: loss {loss}, want {want} (eps_low 0.2, eps_high 0.28)"
        assert frac == float(clipped), f"ratio {ratio}, A {adv}: clip_frac {frac}"
        assert (abs(grad) < 1e-12) == clipped, "clipped tokens get exactly zero gradient, others do not"
    assert abs(_per_token_case(1.25, 1.0, 0.2, 0.2)[0] + 1.2) < 1e-9, "symmetric 0.2 clips 1.25 at 1.2"


def test_dapo_token_level_normalization():
    logp = torch.zeros(2, 3, dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[1, 0, 0], [1, 1, 1]])
    adv = torch.tensor([3.0, -1.0], dtype=torch.float64)
    loss, frac = ex.dapo_token_loss(logp, logp.detach(), adv, mask)
    assert abs(loss.item() - (-(3.0 - 3.0) / 4)) < 1e-12, \
        "divide by all 4 valid tokens: -(3 - 1 - 1 - 1)/4 = 0, not the per-response mean -(3 - 1)/2"
    loss.backward()
    want = torch.tensor([[-0.75, 0, 0], [0.25, 0.25, 0.25]], dtype=torch.float64)
    assert torch.allclose(logp.grad, want, atol=1e-12), "on-policy gradient is -A / N per valid token"
    assert frac.item() == 0.0 and not frac.requires_grad


def test_dapo_padding_is_inert():
    g = torch.Generator().manual_seed(0)
    old = -torch.rand(3, 5, generator=g, dtype=torch.float64)
    logp = (old + 0.4 * torch.randn(3, 5, generator=g, dtype=torch.float64)).requires_grad_(True)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]], dtype=torch.bool)
    adv = torch.tensor([1.0, -0.5, 2.0], dtype=torch.float64)
    loss, frac = ex.dapo_token_loss(logp, old, adv, mask)
    loss.backward()
    junk = logp.detach().clone()
    junk[~mask] = 3.0                                                       # garbage at padded positions
    loss2, frac2 = ex.dapo_token_loss(junk, old, adv, mask)
    assert torch.allclose(loss, loss2) and torch.allclose(frac, frac2), "padding must not change the loss"
    assert (logp.grad[~mask] == 0).all(), "padding must not receive gradient"


def test_dapo_clip_frac_counts_valid_tokens_only():
    logp = torch.zeros(2, 4, dtype=torch.float64)
    logp[0, 0] = math.log(1.5)                                              # one valid token past 1 + eps_high
    logp[0, 2:] = math.log(1.5)                                             # padding past the clip too
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    adv = torch.tensor([1.0, 1.0], dtype=torch.float64)
    _, frac = ex.dapo_token_loss(logp, torch.zeros_like(logp), adv, mask)
    assert abs(frac.item() - 1 / 6) < 1e-12, \
        f"clip_frac {frac.item():.4f}: 1 clipped token out of 6 VALID tokens (padding counts in neither part)"


# ---------------------------------------------------------------- Exercise 7: dapo_shape_batch

def test_dapo_overlong_penalty_boundaries():
    lengths = torch.tensor([100, 16384, 16385, 18432, 20480, 20481])
    correct = torch.ones(6, dtype=torch.bool)
    rewards, _ = ex.dapo_shape_batch(correct, lengths, 6, max_len=20480, cache_len=4096)
    want = torch.tensor([1.0, 1.0, 1 - 1 / 4096, 0.5, 0.0, 0.0])
    assert rewards.dtype == torch.float32
    assert torch.allclose(rewards, want, atol=1e-6), \
        "R_length is 0 up to L_max - L_cache (inclusive), falls linearly to -1 at L_max, and is -1 beyond"
    wrong, _ = ex.dapo_shape_batch(~correct, lengths, 6, max_len=20480, cache_len=4096)
    assert torch.allclose(wrong, want - 2.0, atol=1e-6), "a wrong answer is -1, plus the same length term"


def test_dapo_dynamic_sampling_uses_correctness():
    correct = torch.tensor([1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0], dtype=torch.bool)
    lengths = torch.tensor([10, 10, 10, 19000, 10, 10, 10, 10, 10, 10, 10, 10])
    rewards, keep = ex.dapo_shape_batch(correct, lengths, 4, max_len=20480, cache_len=4096)
    assert keep.dtype == torch.bool and keep.shape == (12,)
    assert keep.tolist() == [False] * 4 + [True] * 4 + [False] * 4, \
        "keep a group only if 0 < #correct < G; the length penalty in group 0 must not rescue it"
    assert rewards[3] < rewards[0], "the long correct answer is still penalized"
    with pytest.raises(ValueError):
        ex.dapo_shape_batch(correct, lengths, 5, max_len=20480, cache_len=4096)


# ---------------------------------------------------------------- Exercise 8: high_entropy_mask

def test_entropy_values_and_stability():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 5, 11, generator=g) * 3
    logits[0, 0] *= 1e4                                                     # nearly one-hot, huge logits
    logits[1, 2, :4] = float("-inf")                                         # masked-out vocabulary
    mask = torch.ones(2, 5, dtype=torch.bool)
    _, H = ex.high_entropy_mask(logits, mask)
    ref = torch.distributions.Categorical(logits=logits).entropy()
    assert H.shape == (2, 5) and torch.isfinite(H).all(), "use log_softmax; count p log p as 0 where p = 0"
    assert torch.allclose(H, ref, atol=1e-5), "H = -sum p log p"


def test_entropy_mask_quantile_padding_and_batch_wide():
    g = torch.Generator().manual_seed(1)
    temps = torch.linspace(0.05, 3.0, 40).view(4, 10)                       # distinct entropies
    logits = torch.randn(4, 10, 32, generator=g) / temps.unsqueeze(-1)
    mask = torch.ones(4, 10, dtype=torch.bool)
    mask[:, 8:] = False                                                      # 32 valid tokens
    logits[:, 8:] = 0.0                                                      # padding: maximal entropy log(32)
    sel, H = ex.high_entropy_mask(logits, mask, top_frac=0.25)
    assert sel.dtype == torch.bool and not sel[~mask].any(), "padding is never selected"
    tau = torch.quantile(H[mask], 0.75)
    assert torch.equal(sel, (H >= tau) & mask), "threshold = quantile of VALID entropies at 1 - top_frac"
    assert sel.sum().item() == 8, "top 25% of 32 valid tokens"
    assert sel[3].sum() > sel[0].sum(), "the quantile is batch-wide: the hot row keeps more tokens"
    all_sel, _ = ex.high_entropy_mask(logits, mask, top_frac=1.0)
    assert torch.equal(all_sel, mask), "top_frac = 1 keeps every valid token"
    none_sel, _ = ex.high_entropy_mask(logits, torch.zeros(4, 10, dtype=torch.bool))
    assert not none_sel.any()


# ---------------------------------------------------------------- Exercise 9: grpo_toy_train

def test_grpo_toy_learns_the_task():
    policy = ex.ToyPolicy(seed=0)
    hist = ex.grpo_toy_train(policy, steps=80, seed=0)
    assert len(hist) == 80 and all(isinstance(h, float) for h in hist)
    assert hist[0] < 0.25, f"an untrained policy succeeds about 1 time in 10, got {hist[0]:.2f}"
    late = sum(hist[-10:]) / 10
    assert late >= 0.7, f"mean reward over the last 10 steps is {late:.2f}: check the advantage sign and layout"


def test_grpo_toy_is_reproducible_and_trains_in_place():
    p1, p2 = ex.ToyPolicy(seed=3), ex.ToyPolicy(seed=3)
    before = [w.detach().clone() for w in p1.parameters()]
    h1 = ex.grpo_toy_train(p1, steps=15, seed=7)
    h2 = ex.grpo_toy_train(p2, steps=15, seed=7)
    assert h1 == h2, "use one torch.Generator(seed) for prompts and samples"
    assert any(not torch.equal(b, w) for b, w in zip(before, p1.parameters())), "update the policy in place"


def test_grpo_toy_identical_rewards_give_no_update(monkeypatch):
    monkeypatch.setattr(ex, "toy_reward", lambda prompts, responses: torch.ones(prompts.shape[0]))
    policy = ex.ToyPolicy(seed=2)
    before = [w.detach().clone() for w in policy.parameters()]
    hist = ex.grpo_toy_train(policy, steps=3, seed=0)
    assert hist == [1.0, 1.0, 1.0], "score with the module's toy_reward"
    assert all(torch.equal(b, w) for b, w in zip(before, policy.parameters())), \
        "when every response in a group gets the same reward, GRPO's advantages are 0 and nothing moves"


def test_grpo_toy_groups_are_per_prompt(monkeypatch):
    monkeypatch.setattr(ex, "toy_reward",
                        lambda prompts, responses: (prompts % 2 == 0).to(torch.float32))
    policy = ex.ToyPolicy(seed=4)
    before = [w.detach().clone() for w in policy.parameters()]
    ex.grpo_toy_train(policy, steps=3, seed=0)
    assert all(torch.equal(b, w) for b, w in zip(before, policy.parameters())), \
        "a reward that depends only on the prompt is constant within each prompt's group, so nothing " \
        "should move: repeat each prompt G times consecutively (repeat_interleave) and normalize per group"


def test_grpo_toy_other_seed_and_group_size():
    hist = ex.grpo_toy_train(ex.ToyPolicy(seed=1), steps=80, group_size=4, prompts_per_step=32, seed=1)
    assert sum(hist[-10:]) / 10 >= 0.7, "should learn with G = 4 too"


# ---------------------------------------------------------------- D1: debug_group_order

def _det_sampler():
    counter = {"n": 0}

    def sample_fn(prompt):
        counter["n"] += 1
        return f"{prompt}-{counter['n']}"
    return sample_fn


def test_debug_group_order_solved_prompts_get_zero_advantage():
    def reward_fn(prompt, response):
        return 1.0 if prompt == "easy" else 0.0                           # easy always solved, hard never
    bp, resp, rewards, adv = dbg_group.make_rollout_batch(["easy", "hard"], 4, _det_sampler(), reward_fn)
    assert len(bp) == len(resp) == rewards.numel() == adv.numel() == 8
    assert torch.allclose(adv, torch.zeros(8), atol=1e-6), \
        "all-correct and all-wrong groups carry no signal: every advantage should be 0"


def test_debug_group_order_advantages_are_per_prompt():
    g = torch.Generator().manual_seed(0)
    table = {}

    def reward_fn(prompt, response):
        table[response] = float(torch.rand(1, generator=g).item() < {"a": 0.3, "b": 0.6, "c": 0.9}[prompt])
        return table[response]
    bp, resp, rewards, adv = dbg_group.make_rollout_batch(["a", "b", "c"], 5, _det_sampler(), reward_fn)
    for i, (p, r) in enumerate(zip(bp, resp)):
        assert r.startswith(p) and rewards[i].item() == table[r], "rewards must line up with their rollouts"
    for prompt in "abc":
        idx = [i for i, p in enumerate(bp) if p == prompt]
        assert len(idx) == 5
        assert abs(adv[idx].sum().item()) < 1e-4, f"advantages of prompt {prompt!r} must sum to 0 within its group"


# ---------------------------------------------------------------- D2: debug_kl_penalty

def _stratified_batch():
    """8 one-token responses drawn in exact proportion to pi = [1/2, 1/4, 1/8, 1/8]."""
    logp_v = torch.log(torch.tensor([0.5, 0.25, 0.125, 0.125], dtype=torch.float64))
    ref_v = torch.log(torch.tensor([0.05, 0.15, 0.4, 0.4], dtype=torch.float64))
    tokens = torch.tensor([0, 0, 0, 0, 1, 1, 2, 3])
    return logp_v, ref_v, tokens


def test_debug_kl_logged_kl_is_unbiased():
    logp_v, ref_v, tokens = _stratified_batch()
    logp = logp_v[tokens].unsqueeze(1)
    ref = ref_v[tokens].unsqueeze(1)
    _, mean_kl = dbg_kl.grpo_kl_loss(logp, logp, ref, torch.zeros(8, dtype=torch.float64),
                                     torch.ones(8, 1), beta=0.04)
    exact = torch.sum(logp_v.exp() * (logp_v - ref_v))
    assert abs(mean_kl.item() - exact.item()) < 1e-9, \
        f"logged KL {mean_kl.item():.3f} vs exact KL(pi || ref) {exact.item():.3f}"


def test_debug_kl_gradient_coefficient():
    logp_v, ref_v, tokens = _stratified_batch()
    logp = logp_v[tokens].unsqueeze(1).clone().requires_grad_(True)
    ref = ref_v[tokens].unsqueeze(1)
    beta = 0.04
    loss, _ = dbg_kl.grpo_kl_loss(logp, logp.detach(), ref, torch.zeros(8, dtype=torch.float64),
                                  torch.ones(8, 1), beta=beta)
    loss.backward()
    want = beta * (1 - torch.exp(ref - logp.detach())) / 8
    assert torch.allclose(logp.grad, want, atol=1e-12), \
        "the KL term's gradient wrt log pi must be beta * (1 - pi_ref / pi) (DeepSeekMath eq. 21)"
