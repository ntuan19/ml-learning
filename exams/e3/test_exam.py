"""Exam 3, Part B grader: run `python exams/e3/test_exam.py` for your weighted score.

    python exams/e3/test_exam.py                 # score table, out of 100 (pass mark 80)
    python -m pytest exams/e3 -q                 # the raw test results
    python -m pytest exams/e3 -q -k b3           # one problem

Don't read this file during the exam: it contains reference implementations. Points per
problem (a problem's score is its points times the share of its tests that pass):

    B1 agentic_gae            16 points   (Weeks 14, 15, 17)
    B2 soft_optimal_policy    18 points   (Weeks 14, 15)
    B3 best_of_n_policy       20 points   (Weeks 15, 16, 17)
    B4 lora_dpo_grads         22 points   (Weeks 13, 15, 17)
    B5 passk_advantages       24 points   (Weeks 14, 16, 17)

References: loop-based GAE over the compressed action sequence, the brute-force joint
distribution over all V**L sequences, brute-force enumeration of all n-tuples of draws and of
all k-subsets, torch autograd with F.logsigmoid, exact enumeration of all 2**G binary outcomes,
and 60-digit Decimal arithmetic. Properties: limits (lambda = 0 and 1, beta -> 0 and infinity,
n = 1, k = 1), invariances (W0 cancels in DPO, alpha and B trade off, permutations), the BoN KL
bound log n - (n - 1)/n, and unbiasedness of the pass@k gradient. Every test fails against the
blank stubs; see `python check.py --verify exams/e3`. CPU only; the file runs in a few seconds.
"""
import itertools
import math
import sys
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for `python exams/e3/test_exam.py`
from mlgrade import load  # noqa: E402

ex = load(__file__, "exam")

POINTS = {"b1": 16, "b2": 18, "b3": 20, "b4": 22, "b5": 24}

D = torch.float64


# ===========================================================================
# B1 agentic_gae (16 points)
# ===========================================================================
def _gae_reference(r, v, m, gamma, lam):
    """Run plain GAE on each row's action tokens only, then scatter back."""
    A = torch.zeros(r.shape, dtype=v.dtype)
    for b in range(r.shape[0]):
        pos = torch.nonzero(m[b].bool()).flatten().tolist()
        next_v, next_a = 0.0, 0.0
        for t in reversed(pos):
            delta = float(r[b, t]) + gamma * next_v - float(v[b, t])
            a = delta + gamma * lam * next_a
            A[b, t] = a
            next_v, next_a = float(v[b, t]), a
    return A


def _random_rollouts(Bsz, T, seed, dtype=D):
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(Bsz, T, generator=g, dtype=dtype)
    v = torch.randn(Bsz, T, generator=g, dtype=dtype)
    m = torch.zeros(Bsz, T, dtype=torch.bool)
    for b in range(Bsz):                                   # prompt, then alternating action / tool spans, then padding
        t = int(torch.randint(1, 4, (1,), generator=g))
        end = T - int(torch.randint(0, 4, (1,), generator=g))
        while t < end:
            span = int(torch.randint(1, 5, (1,), generator=g))
            m[b, t:min(t + span, end)] = True
            t += span + int(torch.randint(1, 4, (1,), generator=g))
    return r, v, m


def test_b1_hand_example_skips_tool_output():
    # prompt, prompt, a, call, out, out, a, EOS, pad, pad  (values of 9.0 off the actions are traps)
    m = torch.tensor([[0, 0, 1, 1, 0, 0, 1, 1, 0, 0]], dtype=torch.bool)
    v = torch.full((1, 10), 9.0, dtype=D)
    v[0, [2, 3, 6, 7]] = torch.tensor([0.5, 0.6, 0.4, 0.8], dtype=D)
    r = torch.zeros(1, 10, dtype=D)
    r[0, 7] = 1.0
    r[0, 5] = 5.0                                          # a reward on a tool-output token is ignored
    A, R = ex.agentic_gae(r, v, m, gamma=1.0, lam=0.5)
    want = torch.zeros(1, 10, dtype=D)
    want[0, [2, 3, 6, 7]] = torch.tensor([0.125, 0.05, 0.5, 0.2], dtype=D)
    assert torch.allclose(A, want, atol=1e-12), \
        "deltas (0.1, -0.2, 0.4, 0.2): bootstrap from the NEXT ACTION's value, skipping tool output"
    assert torch.allclose(R[0, [2, 3, 6, 7]], torch.tensor([0.625, 0.65, 0.9, 1.0], dtype=D), atol=1e-12)
    assert (A[~m] == 0).all() and (R[~m] == 0).all(), "non-action positions must be exactly 0"


@pytest.mark.parametrize("gamma,lam", [(1.0, 0.95), (0.9, 0.8), (0.97, 1.0)])
def test_b1_matches_reference_on_random_masks(gamma, lam):
    r, v, m = _random_rollouts(8, 24, seed=11)
    A, R = ex.agentic_gae(r, v, m, gamma=gamma, lam=lam)
    ref = _gae_reference(r, v, m, gamma, lam)
    assert A.shape == R.shape == (8, 24) and A.dtype == D
    assert torch.allclose(A, ref, atol=1e-12), "gamma is applied once per ACTION, not once per position"
    assert torch.allclose(R, torch.where(m, ref + v, torch.zeros((), dtype=D)), atol=1e-12)


def test_b1_lambda_limits():
    r, v, m = _random_rollouts(5, 20, seed=12)
    A1, _ = ex.agentic_gae(r, v, m, gamma=1.0, lam=1.0)
    A0, _ = ex.agentic_gae(r, v, m, gamma=0.9, lam=0.0)
    for b in range(5):
        pos = torch.nonzero(m[b]).flatten()
        if len(pos) == 0:
            continue
        ra, va = r[b, pos], v[b, pos]
        mc = torch.flip(torch.cumsum(torch.flip(ra, [0]), 0), [0]) - va        # lambda = gamma = 1: MC return - V
        assert torch.allclose(A1[b, pos], mc, atol=1e-12), "lambda = 1, gamma = 1 gives the reward-to-go minus V"
        v_next = torch.cat([va[1:], torch.zeros(1, dtype=D)])
        assert torch.allclose(A0[b, pos], ra + 0.9 * v_next - va, atol=1e-12), "lambda = 0 gives the TD error"


def test_b1_garbage_off_the_actions_changes_nothing():
    r, v, m = _random_rollouts(6, 18, seed=13)
    A_clean, R_clean = ex.agentic_gae(r, v, m, gamma=0.99, lam=0.9)
    r2, v2 = r.clone(), v.clone()
    junk = torch.tensor([float("nan"), float("inf"), -float("inf"), 1e30], dtype=D)
    off = (~m).nonzero()
    for i, (b, t) in enumerate(off.tolist()):
        r2[b, t] = junk[i % 4]
        v2[b, t] = junk[(i + 1) % 4]
    A, R = ex.agentic_gae(r2, v2, m, gamma=0.99, lam=0.9)
    assert torch.isfinite(A).all() and torch.isfinite(R).all(), "nan * 0 is nan: select with torch.where, don't multiply"
    assert torch.equal(A, A_clean) and torch.equal(R, R_clean)


def test_b1_edge_rows_and_dtypes():
    r = torch.tensor([[1.0, 2.0, 3.0], [0.0, 4.0, 0.0], [5.0, 6.0, 7.0]], dtype=torch.float32)
    v = torch.tensor([[0.5, 0.5, 0.5], [9.0, 1.5, 9.0], [1.0, 1.0, 1.0]], dtype=torch.float32)
    m = torch.tensor([[0, 0, 0], [0, 1, 0], [1, 0, 1]], dtype=torch.int64)     # 0/1 ints are allowed
    A, R = ex.agentic_gae(r, v, m, gamma=0.5, lam=0.5)
    assert A.dtype == torch.float32 and R.dtype == torch.float32
    assert (A[0] == 0).all() and (R[0] == 0).all(), "a row with no action gets zeros"
    assert torch.allclose(A[1], torch.tensor([0.0, 2.5, 0.0])), "a single action: A = r - V"
    assert torch.allclose(A[2], torch.tensor([5.0 + 0.5 * 1.0 - 1.0 + 0.25 * 6.0, 0.0, 6.0])), \
        "actions at t = 0 and t = 2 are consecutive actions: delta_0 = r_0 + gamma V_2 - V_0"


# ===========================================================================
# B2 soft_optimal_policy (18 points)
# ===========================================================================
def _random_tree(V, L, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    ref = [torch.log_softmax(torch.randn((V,) * (t + 1), generator=g, dtype=D), -1) for t in range(L)]
    reward = scale * torch.randn((V,) * L, generator=g, dtype=D)
    return ref, reward


def _joint(conds):
    """Sum next-token log-probs along every path: a tensor of shape (V,) * L."""
    L = len(conds)
    total = torch.zeros((), dtype=D)
    for t in range(L):
        total = total.unsqueeze(-1) + conds[t]
    return total


def test_b2_matches_the_sequence_level_optimum():
    ref, reward = _random_tree(3, 3, seed=21)
    beta = 0.7
    logp, values, er, kl = ex.soft_optimal_policy(ref, reward, beta)
    joint_ref = _joint(ref)
    joint_star = torch.log_softmax((joint_ref + reward / beta).flatten(), 0).reshape(joint_ref.shape)
    assert len(logp) == 3 and len(values) == 4
    assert [tuple(x.shape) for x in values] == [(), (3,), (3, 3), (3, 3, 3)]
    assert torch.allclose(_joint(logp), joint_star, atol=1e-12), "the product of conditionals must be pi_ref e^{r/beta} / Z"
    logZ = torch.logsumexp((joint_ref + reward / beta).flatten(), 0)
    assert abs(float(values[0]) - beta * float(logZ)) < 1e-12 and torch.allclose(values[3], reward)
    p = joint_star.exp()
    assert abs(er - float((p * reward).sum())) < 1e-12
    assert abs(kl - float((p * (joint_star - joint_ref)).sum())) < 1e-12
    assert abs((er - beta * kl) - float(values[0])) < 1e-12, "the optimum's objective is beta log Z"


def test_b2_values_are_soft_backups_and_the_dpo_identity_holds():
    ref, reward = _random_tree(4, 2, seed=22)
    beta = 0.3
    logp, values, _, _ = ex.soft_optimal_policy(ref, reward, beta)
    for t in range(2):
        assert torch.allclose(torch.logsumexp(logp[t], -1), torch.zeros((), dtype=D), atol=1e-12), "each conditional sums to 1"
    # E_ref[e^{r/beta} | y_1] by brute force
    v1 = beta * torch.logsumexp(ref[1] + reward / beta, -1)
    assert torch.allclose(values[1], v1, atol=1e-12)
    # beta * sum_t log(pi*/pi_ref) along each sequence = r(y) - V_0 (DPO eq. 5, token by token)
    lhs = beta * (_joint(logp) - _joint(ref))
    assert torch.allclose(lhs, reward - values[0], atol=1e-11)


def test_b2_masked_tokens_stay_impossible():
    ref, reward = _random_tree(4, 3, seed=23)
    ref = [x.clone() for x in ref]
    ref[0][2] = -float("inf")                      # the reference never starts with token 2
    ref[1][0, 1] = -float("inf")
    ref[2][..., 3] = -float("inf")                 # never ends with token 3
    ref = [x - torch.logsumexp(x, -1, keepdim=True) for x in ref]
    reward[2] = 1e3                                # a huge reward on impossible sequences must not matter
    reward[..., 3] = 1e3
    logp, values, er, kl = ex.soft_optimal_policy(ref, reward, beta=0.5)
    for t in range(3):
        assert not torch.isnan(logp[t]).any(), "-inf + finite stays -inf; no nan"
        assert torch.equal(torch.isinf(logp[t]), torch.isinf(ref[t])), "pi* puts no mass where pi_ref has none"
    assert math.isfinite(er) and math.isfinite(kl) and er < 1e3


def test_b2_greedy_and_reference_limits():
    ref, reward = _random_tree(3, 3, seed=24, scale=100.0)
    best = torch.argmax(reward)
    logp, values, er, kl = ex.soft_optimal_policy(ref, reward, beta=1e-4)          # |r / beta| ~ 1e6
    jp = _joint(logp).flatten()
    assert all(torch.isfinite(x).all() for x in values), "use logsumexp: e^{1e6} overflows"
    assert float(jp[best].exp()) > 1 - 1e-9, "beta -> 0: all mass on the best sequence"
    assert abs(er - float(reward.flatten()[best])) < 1e-6
    assert abs(kl / -float(_joint(ref).flatten()[best]) - 1) < 1e-3, "KL -> -log pi_ref(best sequence)"
    logp, values, er, kl = ex.soft_optimal_policy(ref, reward, beta=1e7)
    for t in range(3):
        assert torch.allclose(logp[t], ref[t], atol=1e-4), "beta -> infinity: pi* -> pi_ref"
    mean_r = float((_joint(ref).exp() * reward).sum())
    assert abs(float(values[0]) - mean_r) < 1e-2 and kl < 1e-8


def test_b2_single_token_is_the_week15_example():
    ref = [torch.log(torch.tensor([0.5, 0.5], dtype=D))]
    reward = torch.tensor([1.0, 0.0], dtype=D)
    logp, values, er, kl = ex.soft_optimal_policy(ref, reward, beta=1.0)
    assert torch.allclose(logp[0].exp(), torch.tensor([math.e, 1.0], dtype=D) / (math.e + 1), atol=1e-12)
    assert abs(float(values[0]) - math.log((math.e + 1) / 2)) < 1e-12 and values[0].dim() == 0
    assert abs(er - math.e / (math.e + 1)) < 1e-12 and abs(kl - (er - float(values[0]))) < 1e-12


# ===========================================================================
# B3 best_of_n_policy (20 points)
# ===========================================================================
def _bon_brute_force(p, r, n):
    pi = np.zeros(len(p))
    for tup in itertools.product(range(len(p)), repeat=n):
        prob = float(np.prod(p[list(tup)]))
        if prob == 0.0:
            continue
        best = max(r[y] for y in tup)
        tied = [y for y in tup if r[y] == best]            # one of the tied DRAWS, uniformly
        for y in tied:
            pi[y] += prob / len(tied)
    return pi


def _kl(pi, p):
    pos = pi > 0
    return float((pi[pos] * np.log(pi[pos] / p[pos])).sum())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_b3_matches_brute_force_with_ties(seed):
    rng = np.random.default_rng(30 + seed)
    for n in (2, 3, 4):
        K = 5
        p = rng.dirichlet(np.ones(K))
        if seed == 2:
            p[1] = 0.0
            p /= p.sum()
        r = rng.integers(0, 3, K).astype(np.float64)        # plenty of ties
        pi, er, kl = ex.best_of_n_policy(p, r, n)
        want = _bon_brute_force(p, r, n)
        assert pi.shape == (K,) and np.allclose(pi, want, rtol=1e-12, atol=1e-15), \
            "a tied level is shared in proportion to ref, and the level wins with prob F^n - F_<^n"
        assert abs(er - float((want * r).sum())) < 1e-12 and abs(kl - _kl(want, p)) < 1e-12


def test_b3_one_draw_is_the_reference_and_binary_is_pass_at_n():
    p = np.array([0.2, 0.5, 0.3])
    r = np.array([1.0, 0.0, 1.0])
    pi, er, kl = ex.best_of_n_policy(p, r, 1)
    assert np.allclose(pi, p, rtol=1e-12) and abs(kl) < 1e-14 and abs(er - 0.5) < 1e-12
    for n in (2, 5, 37):
        pi, er, kl = ex.best_of_n_policy(p, r, n)
        assert abs(er - (1 - 0.5**n)) < 1e-12, "with 0/1 rewards, BoN succeeds with probability pass@n = 1 - (1 - p)^n"
        assert abs(pi[0] / pi[2] - 0.2 / 0.3) < 1e-12


def test_b3_kl_bound_and_its_continuous_limit():
    rng = np.random.default_rng(31)
    for _ in range(40):
        K = int(rng.integers(2, 8))
        p = rng.dirichlet(np.ones(K))
        r = rng.integers(0, 3, K).astype(np.float64)
        n = int(rng.integers(1, 60))
        pi, er, kl = ex.best_of_n_policy(p, r, n)
        assert kl <= math.log(n) - (n - 1) / n + 1e-12 and abs(pi.sum() - 1) < 1e-12
    K = 20_000
    p = np.full(K, 1.0 / K)
    r = rng.permutation(K).astype(np.float64)                 # distinct rewards, many tiny atoms
    for n in (4, 16):
        pi, er, kl = ex.best_of_n_policy(p, r, n)
        assert abs(kl - (math.log(n) - (n - 1) / n)) < 1e-6, "KL -> log n - (n-1)/n for continuous-like references"


def test_b3_tiny_top_level_and_huge_n():
    q = 1e-13
    p = np.array([0.5, 0.5 - q, q])
    r = np.array([0.0, 1.0, 2.0])
    getcontext().prec = 60
    for n in (10**3, 10**9, 10**12):
        pi, er, kl = ex.best_of_n_policy(p, r, n)
        want = float(1 - (1 - Decimal(p[2])) ** n)
        assert abs(pi[2] / want - 1) < 1e-9, "1 - (1 - q)**n cancels: use -expm1(n * log1p(-q))"
        # the middle level wins with F_1^n - F_0^n, F_1 = 1 - q: take F_1 from the tail above, not a cumsum
        want_mid = float((1 - Decimal(p[2])) ** n - Decimal(p[0]) ** n)
        assert abs(pi[1] / want_mid - 1) < 1e-9, "F = 1 - P(above) near 1: sum the small tail from the top"
        assert abs(pi.sum() - 1) < 1e-12 and np.all(pi >= 0) and math.isfinite(kl)


def test_b3_zero_mass_permutations_monotonicity_and_errors():
    p = np.array([0.0, 0.3, 0.7, 0.0])
    r = np.array([9.0, 1.0, 0.0, 1.0])                          # best and tied responses with zero mass
    pi, er, kl = ex.best_of_n_policy(p, r, 3)
    assert pi[0] == 0 and pi[3] == 0 and abs(pi[1] - (1 - 0.7**3)) < 1e-12
    rng = np.random.default_rng(32)
    p = rng.dirichlet(np.ones(6))
    r = rng.normal(size=6)
    perm = rng.permutation(6)
    pi, _, _ = ex.best_of_n_policy(p, r, 7)
    pi_p, _, _ = ex.best_of_n_policy(p[perm], r[perm], 7)
    assert np.allclose(pi_p, pi[perm], rtol=1e-12)
    ers = [ex.best_of_n_policy(p, r, n)[1] for n in (1, 2, 4, 8, 64)]
    assert all(a <= b + 1e-12 for a, b in zip(ers, ers[1:])), "more draws never lower the expected best reward"
    for bad in [(p, r, 0), (np.array([0.5, 0.6]), np.zeros(2), 2), (np.array([1.2, -0.2]), np.zeros(2), 2)]:
        with pytest.raises(ValueError):
            ex.best_of_n_policy(*bad)


# ===========================================================================
# B4 lora_dpo_grads (22 points)
# ===========================================================================
def _lora_case(seed, N=9, K=6, d=5, k=7, r=3, b_scale=1.0):
    rng = np.random.default_rng(seed)
    H = rng.normal(size=(N, k))
    E = rng.normal(size=(K, d))
    W0 = rng.normal(size=(d, k)) / math.sqrt(k)
    A = rng.normal(size=(r, k)) / math.sqrt(k)
    B = b_scale * rng.normal(size=(d, r))
    chosen = rng.integers(0, K, N)
    rejected = (chosen + rng.integers(1, K, N)) % K
    return H, E, W0, A, B, chosen, rejected


def _torch_lora_dpo(H, E, W0, A, B, chosen, rejected, beta, alpha, nll_coef):
    tA = torch.tensor(A, requires_grad=True)
    tB = torch.tensor(B, requires_grad=True)
    tH, tE, tW0 = (torch.tensor(x) for x in (H, E, W0))
    s = alpha / A.shape[0]
    logp = torch.log_softmax((tH @ (tW0 + s * tB @ tA).T) @ tE.T, 1)
    logp_ref = torch.log_softmax((tH @ tW0.T) @ tE.T, 1)
    i, w, l = torch.arange(len(chosen)), torch.tensor(chosen), torch.tensor(rejected)
    m = beta * ((logp[i, w] - logp_ref[i, w]) - (logp[i, l] - logp_ref[i, l]))
    loss = (-F.logsigmoid(m)).mean() - nll_coef * logp[i, w].mean()
    loss.backward()
    return loss.item(), tA.grad.numpy(), tB.grad.numpy(), m.detach().numpy()


@pytest.mark.parametrize("seed,nll_coef", [(40, 0.0), (41, 0.25)])
def test_b4_matches_autograd(seed, nll_coef):
    case = _lora_case(seed)
    loss, dA, dB = ex.lora_dpo_grads(*case, beta=0.5, alpha=8.0, nll_coef=nll_coef)
    ref_loss, ref_dA, ref_dB, _ = _torch_lora_dpo(*case, 0.5, 8.0, nll_coef)
    assert isinstance(loss, float) and dA.shape == case[3].shape and dB.shape == case[4].shape
    assert math.isclose(loss, ref_loss, rel_tol=1e-12)
    assert np.allclose(dA, ref_dA, rtol=1e-10, atol=1e-13), "dA = s B^T G_W, with G_W = E^T G^T H"
    assert np.allclose(dB, ref_dB, rtol=1e-10, atol=1e-13), "dB = s G_W A^T"


def test_b4_zero_B_starts_at_the_reference():
    H, E, W0, A, B, ch, rj = _lora_case(42)
    B = np.zeros_like(B)
    loss, dA, dB = ex.lora_dpo_grads(H, E, W0, A, B, ch, rj, beta=0.1, alpha=16.0)
    _, _, ref_dB, _ = _torch_lora_dpo(H, E, W0, A, B, ch, rj, 0.1, 16.0, 0.0)
    assert abs(loss - math.log(2)) < 1e-14, "pi = pi_ref: every margin is 0 and the loss is log 2"
    assert np.abs(dA).max() < 1e-15, "with B = 0 only B gets a gradient on the first step"
    assert np.abs(dB).max() > 1e-3 and np.allclose(dB, ref_dB, rtol=1e-10, atol=1e-14)


def test_b4_frozen_weight_cancels_in_the_dpo_margin():
    H, E, W0, A, B, ch, rj = _lora_case(43)
    W1 = W0 + np.random.default_rng(0).normal(size=W0.shape)
    l0, a0, b0 = ex.lora_dpo_grads(H, E, W0, A, B, ch, rj, beta=0.3, alpha=4.0)
    l1, a1, b1 = ex.lora_dpo_grads(H, E, W1, A, B, ch, rj, beta=0.3, alpha=4.0)
    assert math.isclose(l0, l1, rel_tol=1e-12) and np.allclose(a0, a1, atol=1e-13) and np.allclose(b0, b1, atol=1e-13), \
        "log Z cancels and W0 cancels against the reference: the margin is beta s (e_w - e_l)^T B A h"
    l0, _, _ = ex.lora_dpo_grads(H, E, W0, A, B, ch, rj, beta=0.3, alpha=4.0, nll_coef=0.5)
    l1, _, _ = ex.lora_dpo_grads(H, E, W1, A, B, ch, rj, beta=0.3, alpha=4.0, nll_coef=0.5)
    assert abs(l0 - l1) > 1e-3, "the NLL term does depend on W0"


def test_b4_stable_for_huge_margins():
    case = _lora_case(44, b_scale=30.0)
    with np.errstate(over="raise", invalid="raise"):
        loss, dA, dB = ex.lora_dpo_grads(*case, beta=200.0, alpha=16.0, nll_coef=0.1)
    ref_loss, ref_dA, ref_dB, m = _torch_lora_dpo(*case, 200.0, 16.0, 0.1)
    assert np.abs(m).max() > 1e3, "test setup: margins in the thousands"
    assert math.isfinite(loss) and math.isclose(loss, ref_loss, rel_tol=1e-10), "-log sigmoid(m) = logaddexp(0, -m)"
    assert np.allclose(dA, ref_dA, rtol=1e-8, atol=1e-10) and np.allclose(dB, ref_dB, rtol=1e-8, atol=1e-10)


def test_b4_scale_rank_and_batch_conventions():
    H, E, W0, A, B, ch, rj = _lora_case(45)
    l1, a1, b1 = ex.lora_dpo_grads(H, E, W0, A, B, ch, rj, beta=0.2, alpha=8.0, nll_coef=0.3)
    l2, a2, b2 = ex.lora_dpo_grads(H, E, W0, A, 2 * B, ch, rj, beta=0.2, alpha=4.0, nll_coef=0.3)
    assert math.isclose(l1, l2, rel_tol=1e-12), "(alpha, B) and (alpha / 2, 2B) are the same model"
    assert np.allclose(a1, a2, atol=1e-13) and np.allclose(b1, 2 * b2, atol=1e-13), "s = alpha / r multiplies both gradients"
    H2, ch2, rj2 = np.vstack([H, H]), np.concatenate([ch, ch]), np.concatenate([rj, rj])
    l3, a3, b3 = ex.lora_dpo_grads(H2, E, W0, A, B, ch2, rj2, beta=0.2, alpha=8.0, nll_coef=0.3)
    assert math.isclose(l1, l3, rel_tol=1e-12) and np.allclose(a1, a3, atol=1e-13), "the loss is a mean over pairs"


# ===========================================================================
# B5 passk_advantages (24 points)
# ===========================================================================
def _passk_brute_force(r, k):
    G = len(r)
    s = np.zeros(G)
    for S in itertools.combinations(range(G), k):
        mx = max(r[j] for j in S)
        for i in S:
            s[i] += mx
    s /= math.comb(G, k)
    a = np.zeros(G)
    for i in range(G):
        rest = [r[j] for j in range(G) if j != i]
        f = sum(max(c) for c in itertools.combinations(rest, k)) / math.comb(G - 1, k)
        a[i] = s[i] - k / G * f
    return s, a


def _passk_pairs_reference(r, k):
    """An O(G^2) reference that counts, for each pair (i, j), the k-subsets with i in S and argmax j."""
    G = len(r)
    order = sorted(range(G), key=lambda j: (r[j], j))      # ties broken by index
    rank = {j: q for q, j in enumerate(order)}
    s = np.zeros(G)
    a = np.zeros(G)
    for i in range(G):
        tot = 0
        for j in range(G):
            if j == i:
                tot += r[j] * math.comb(rank[j], k - 1)
            elif rank[j] > rank[i]:
                tot += r[j] * math.comb(rank[j] - 1, k - 2) if k >= 2 else 0
        s[i] = tot / math.comb(G, k)
        loo = sum(r[j] * math.comb(rank[j] - (rank[j] > rank[i]), k - 1) for j in range(G) if j != i)
        a[i] = s[i] - k / G * loo / math.comb(G - 1, k)
    return s, a


def test_b5_matches_brute_force_subsets():
    rng = np.random.default_rng(50)
    r = torch.tensor(rng.integers(0, 4, 3 * 7).astype(np.float64))   # three groups of 7, with ties
    for k in range(1, 7):
        s, a = ex.passk_advantages(r, 7, k)
        assert s.shape == a.shape == (21,) and s.dtype == torch.float64
        for g in range(3):
            sb, ab = _passk_brute_force(r[7 * g:7 * g + 7].tolist(), k)
            assert np.allclose(s[7 * g:7 * g + 7].numpy(), sb, atol=1e-12), f"s wrong for k = {k}"
            assert np.allclose(a[7 * g:7 * g + 7].numpy(), ab, atol=1e-12), f"leave-one-out baseline wrong for k = {k}"
    r = torch.tensor(rng.normal(size=2 * 9))
    s, a = ex.passk_advantages(r, 9, 4)
    for g in range(2):
        sb, ab = _passk_brute_force(r[9 * g:9 * g + 9].tolist(), 4)
        assert np.allclose(s[9 * g:9 * g + 9].numpy(), sb, atol=1e-12) and np.allclose(a[9 * g:9 * g + 9].numpy(), ab, atol=1e-12)


def test_b5_k1_is_rloo_and_other_identities():
    r = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 3.0, -1.0, 2.0, 0.5, 0.5, 0.0, 1.0, 2.0], dtype=D)
    s, a = ex.passk_advantages(r, 8, 1)
    g = r.reshape(2, 8)
    rloo = (g - (g.sum(1, keepdim=True) - g) / 7).reshape(-1) / 8
    assert torch.allclose(s, r / 8, atol=1e-14) and torch.allclose(a, rloo, atol=1e-14), "k = 1: s = r/G, a = RLOO/G"
    s, a = ex.passk_advantages(r, 8, 3)
    for gi in range(2):
        grp = r[8 * gi:8 * gi + 8].tolist()
        f = sum(max(c) for c in itertools.combinations(grp, 3)) / math.comb(8, 3)
        assert abs(float(s[8 * gi:8 * gi + 8].sum()) - 3 * f) < 1e-12, "sum_i s_i = k f(r): each subset is counted k times"
    s, a = ex.passk_advantages(torch.full((6,), 0.7, dtype=D), 6, 4)
    assert torch.allclose(s, torch.full((6,), 0.7 * 4 / 6, dtype=D), atol=1e-14) and torch.allclose(a, torch.zeros(6, dtype=D), atol=1e-14), \
        "a group that agrees carries no signal"


@pytest.mark.parametrize("G,k", [(6, 3), (5, 2), (8, 6)])
def test_b5_unbiased_gradient_of_pass_at_k(G, k):
    outcomes = torch.tensor(list(itertools.product([0.0, 1.0], repeat=G)), dtype=D)      # every 0/1 group, one per row
    s, a = ex.passk_advantages(outcomes.reshape(-1), G, k)
    s, a = s.reshape(-1, G), a.reshape(-1, G)
    c = outcomes.sum(1)
    for p in (0.1, 0.5, 0.8):
        prob = p**c * (1 - p) ** (G - c)
        score = outcomes - p                       # d/dtheta log pi(y) for pi(correct) = sigmoid(theta)
        gs, ga = (s * score).sum(1), (a * score).sum(1)
        true = k * p * (1 - p) ** k                # d/dtheta [1 - (1 - p)^k]
        assert abs(float((prob * gs).sum()) - true) < 1e-12, "sum_i s_i grad log pi(y_i) is unbiased for grad pass@k"
        assert abs(float((prob * ga).sum()) - true) < 1e-12, "the leave-one-out baseline adds no bias"
        assert float((prob * ga**2).sum()) < float((prob * gs**2).sum()), "the baseline must reduce the variance"


def test_b5_order_groups_dtype_and_a_larger_group():
    rng = np.random.default_rng(51)
    r = torch.tensor(rng.integers(0, 3, 4 * 10).astype(np.float32))
    s, a = ex.passk_advantages(r, 10, 4)
    assert s.dtype == torch.float32 and a.dtype == torch.float32
    perm = torch.cat([torch.randperm(10, generator=torch.Generator().manual_seed(g)) + 10 * g for g in range(4)])
    s_p, a_p = ex.passk_advantages(r[perm], 10, 4)
    assert torch.allclose(s_p, s[perm], atol=1e-6) and torch.allclose(a_p, a[perm], atol=1e-6), \
        "outputs follow the input order (scatter back after sorting)"
    r2 = r.clone()
    r2[:10] = 5.0
    s2, a2 = ex.passk_advantages(r2, 10, 4)
    assert torch.allclose(s2[10:], s[10:], atol=1e-7) and torch.allclose(a2[10:], a[10:], atol=1e-7), "groups are independent"
    big = torch.tensor(rng.normal(size=2 * 40))
    s, a = ex.passk_advantages(big, 40, 4)
    for g in range(2):
        sb, ab = _passk_pairs_reference(big[40 * g:40 * g + 40].tolist(), 4)
        assert np.allclose(s[40 * g:40 * g + 40].numpy(), sb, atol=1e-12) and np.allclose(a[40 * g:40 * g + 40].numpy(), ab, atol=1e-12)


def test_b5_rejects_bad_arguments():
    r = torch.zeros(12, dtype=D)
    for G, k in [(1, 1), (5, 2), (6, 0), (6, 6), (4, 7)]:
        with pytest.raises(ValueError):
            ex.passk_advantages(r, G, k)


# ===========================================================================
# Weighted score: python exams/e3/test_exam.py
# ===========================================================================
if __name__ == "__main__":
    tally = {k: [0, 0] for k in POINTS}

    class _Tally:
        def pytest_runtest_logreport(self, report):
            key = report.nodeid.split("::")[-1].split("_")[1]           # test_b3_... -> b3
            if key in tally and (report.when == "call" or (report.when == "setup" and report.outcome != "passed")):
                tally[key][1] += 1                                     # one count per test
                tally[key][0] += report.outcome == "passed"

    pytest.main([__file__, "-q", "-p", "no:cacheprovider"], plugins=[_Tally()])
    total = 0.0
    print(f"\n{'problem':<8} {'tests':>7} {'points':>8}")
    for key, pts in POINTS.items():
        passed, ran = tally[key]
        score = pts * passed / ran if ran else 0.0
        total += score
        print(f"{key.upper():<8} {passed:>3}/{ran:<3} {score:>5.1f}/{pts}")
    print(f"Part B: {total:.1f}/100  {'PASS' if total >= 80 else 'FAIL'} (pass mark 80)")
