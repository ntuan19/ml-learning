"""Tests for Week 14: run `pytest weeks/w14 -q`, or one exercise with `-k <name>`.

References used: PyTorch built-ins (torch.distributions, autograd in float64),
closed-form values you can check by hand, independent formulas (GAE as an explicit
sum of discounted TD errors, scipy.signal.lfilter for discounted sums), and tiny
tabular MDPs solved exactly. Every test fails against the blank stubs and the
buggy debug files; see `python check.py --verify weeks/w14`.
"""
import math

import numpy as np
import pytest
import scipy.signal
import torch
from torch.distributions import Categorical, MultivariateNormal

from mlgrade import load

ex = load(__file__)
dbg_pg = load(__file__, "debug_gaussian_pg")
dbg_ppo = load(__file__, "debug_ppo_stale")

f64 = torch.float64


def _t(x, dtype=f64):
    return torch.as_tensor(x, dtype=dtype)


def _random_mdp(S=5, A=3, seed=0, unreachable_last=False):
    """Random finite MDP (P, R, rho0). With unreachable_last, nothing ever enters state S-1."""
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.ones(S), size=(S, A))
    rho0 = rng.dirichlet(np.ones(S))
    if unreachable_last:
        P[:, :, -1] = 0.0
        P /= P.sum(-1, keepdims=True)
        rho0[-1] = 0.0
        rho0 /= rho0.sum()
    R = rng.normal(size=(S, A))
    return P, R, rho0


# ---------------------------------------------------------------------------
# Exercise 1: discounted_returns
# ---------------------------------------------------------------------------
def test_discounted_returns_hand_example():
    G = ex.discounted_returns(_t([1.0, 1.0, 1.0]), _t([0.0, 0.0, 1.0]), 0.9)
    assert torch.allclose(G, _t([2.71, 1.9, 1.0])), "G_0 = 1 + 0.9 + 0.81 = 2.71: sum backward in time"


def test_discounted_returns_resets_at_episode_end():
    G = ex.discounted_returns(_t([1.0, 2.0, 3.0, 4.0]), _t([0.0, 1.0, 0.0, 1.0]), 0.5)
    assert torch.allclose(G, _t([2.0, 2.0, 5.0, 4.0])), (
        "rewards after a done step belong to the next episode: G_1 = 2, not 2 + 0.5 * 5"
    )


def test_discounted_returns_matches_lfilter_per_episode():
    rng = np.random.default_rng(1)
    T, N, gamma = 30, 4, 0.97
    r = rng.normal(size=(T, N))
    d = rng.random((T, N)) < 0.15
    d[-1] = True
    ref = np.zeros_like(r)
    for n in range(N):
        start = 0
        for end in np.flatnonzero(d[:, n]):
            seg = r[start:end + 1, n]
            ref[start:end + 1, n] = scipy.signal.lfilter([1.0], [1.0, -gamma], seg[::-1])[::-1]
            start = end + 1
    G = ex.discounted_returns(_t(r), torch.as_tensor(d), gamma)
    assert G.shape == (T, N)
    assert torch.allclose(G, _t(ref), atol=1e-10), "each column is an independent environment"


def test_discounted_returns_bootstrap_only_for_unfinished_episodes():
    r = _t([[1.0, 1.0], [1.0, 1.0]])
    d = _t([[0.0, 0.0], [0.0, 1.0]])  # env 0 still running at the end, env 1 just finished
    G = ex.discounted_returns(r, d, 0.5, bootstrap=_t([10.0, 10.0]))
    assert torch.allclose(G[:, 0], _t([1 + 0.5 * (1 + 0.5 * 10), 1 + 0.5 * 10])), "bootstrap V(s_T) if not done"
    assert torch.allclose(G[:, 1], _t([1.5, 1.0])), "a finished episode must ignore the bootstrap value"


def test_discounted_returns_keeps_dtype_and_inputs():
    r = _t([1.0, -2.0, 0.5])
    d = torch.tensor([False, True, False])
    r0, d0 = r.clone(), d.clone()
    G = ex.discounted_returns(r, d, 1.0)
    assert G.dtype == f64 and G.shape == (3,)
    assert torch.allclose(G, _t([-1.0, -2.0, 0.5])), "gamma = 1 is the reverse cumulative sum per episode"
    assert torch.equal(r, r0) and torch.equal(d, d0), "do not modify the inputs"


# ---------------------------------------------------------------------------
# Exercise 2: categorical_log_prob_entropy
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(5, 7), (2, 3, 6)])
def test_categorical_matches_torch_distributions(shape):
    g = torch.Generator().manual_seed(2)
    logits = 3 * torch.randn(*shape, generator=g, dtype=f64)
    actions = torch.randint(shape[-1], shape[:-1], generator=g)
    logp, ent = ex.categorical_log_prob_entropy(logits, actions)
    ref = Categorical(logits=logits)
    assert logp.shape == ent.shape == shape[:-1]
    assert torch.allclose(logp, ref.log_prob(actions), atol=1e-12)
    assert torch.allclose(ent, ref.entropy(), atol=1e-12)


def test_categorical_is_stable_for_huge_logits():
    logits = torch.tensor([[1e4, 0.0, -1e4], [5e3, 5e3, 0.0]], dtype=torch.float32)
    logp, ent = ex.categorical_log_prob_entropy(logits, torch.tensor([0, 1]))
    assert torch.isfinite(logp).all() and torch.isfinite(ent).all(), "softmax of 1e4 overflows: use log_softmax"
    assert torch.allclose(logp, torch.tensor([0.0, -math.log(2)]), atol=1e-5)
    assert torch.allclose(ent, torch.tensor([0.0, math.log(2)]), atol=1e-5)


def test_categorical_log_prob_of_an_unlikely_taken_action_is_finite():
    # PPO evaluates old samples under a newer policy, so a taken action can have p ~ 1e-53:
    # softmax underflows to 0 in float32 and log(0) = -inf, while log_softmax gives -120.
    logits = torch.tensor([[0.0, 120.0, -float("inf")], [1e4, 0.0, -1e4]], dtype=torch.float32,
                          requires_grad=True)
    actions = torch.tensor([0, 2])
    logp, _ = ex.categorical_log_prob_entropy(logits, actions)
    assert torch.isfinite(logp).all(), "log(softmax(z)[a]) underflows to -inf: take log_softmax first"
    assert torch.allclose(logp, torch.tensor([-120.0, -2e4]), rtol=1e-6)
    logp.sum().backward()
    want = torch.nn.functional.one_hot(actions, 3).float() - torch.softmax(logits.detach(), -1)
    assert torch.allclose(logits.grad, want, atol=1e-6), "d log pi(a) / dz = onehot(a) - softmax(z)"


def test_categorical_masked_logits_give_finite_entropy():
    inf = float("inf")
    logits = _t([[0.0, -inf, 0.0, -inf], [1.0, 2.0, -inf, 3.0]])
    logp, ent = ex.categorical_log_prob_entropy(logits, torch.tensor([2, 3]))
    sub = _t([1.0, 2.0, 3.0])
    assert torch.isfinite(ent).all(), "0 * log 0 must count as 0, not 0 * -inf = nan"
    assert torch.allclose(ent, torch.stack([_t(math.log(2)), Categorical(logits=sub).entropy()]), atol=1e-12)
    assert torch.allclose(logp, _t([-math.log(2), torch.log_softmax(sub, 0)[2].item()]), atol=1e-12)


def test_categorical_gradients_are_finite_with_masks():
    inf = float("inf")
    logits = _t([[0.5, -inf, 1.0], [-inf, 2.0, 0.0]]).requires_grad_()
    logp, ent = ex.categorical_log_prob_entropy(logits, torch.tensor([0, 1]))
    (logp.sum() + ent.sum()).backward()
    assert torch.isfinite(logits.grad).all(), "masked logits must get a 0 gradient, not nan"
    ref = logits.detach().clone().requires_grad_()
    d = Categorical(logits=ref)
    (d.log_prob(torch.tensor([0, 1])).sum() + d.entropy().sum()).backward()
    assert torch.allclose(logits.grad, ref.grad, atol=1e-12)


def test_categorical_entropy_extremes():
    logp, ent = ex.categorical_log_prob_entropy(torch.zeros(3, 5, dtype=f64), torch.tensor([0, 2, 4]))
    assert torch.allclose(ent, _t([math.log(5)] * 3)) and torch.allclose(logp, _t([-math.log(5)] * 3))
    _, ent1 = ex.categorical_log_prob_entropy(_t([[60.0, 0.0, 0.0]]), torch.tensor([0]))
    assert 0 <= ent1.item() < 1e-20, "a nearly deterministic policy has nearly zero entropy"


# ---------------------------------------------------------------------------
# Exercise 3: kl_estimators
# ---------------------------------------------------------------------------
def test_kl_estimators_hand_values():
    k = ex.kl_estimators(_t([math.log(0.5)]), _t([math.log(0.25)]))  # log r = -log 2
    l2 = math.log(2)
    assert torch.allclose(k["k1"], _t([l2])) and torch.allclose(k["k2"], _t([0.5 * l2**2]))
    assert torch.allclose(k["k3"], _t([0.5 - 1 + l2])), "k3 = (r - 1) - log r with r = pi_ref / pi = 0.5"


def test_kl_estimators_exact_expectations():
    rng = np.random.default_rng(3)
    p, q = rng.dirichlet(np.ones(6)), rng.dirichlet(np.ones(6))  # pi = p samples, pi_ref = q
    kl = float(np.sum(p * np.log(p / q)))
    k = ex.kl_estimators(_t(np.log(p)), _t(np.log(q)))
    e = {name: float((_t(p) * v).sum()) for name, v in k.items()}  # exact E_{x ~ pi}
    assert abs(e["k1"] - kl) < 1e-12, "E_pi[k1] = KL(pi || pi_ref): check which argument is which"
    assert abs(e["k3"] - kl) < 1e-12, "k3 is unbiased because E_pi[r] = 1"
    assert abs(e["k2"] - kl) > 1e-3, "k2 is biased"


def test_kl_estimators_signs():
    g = torch.Generator().manual_seed(4)
    a, b = torch.randn(1000, generator=g, dtype=f64), torch.randn(1000, generator=g, dtype=f64)
    k = ex.kl_estimators(a, b)
    assert (k["k3"] >= 0).all() and (k["k2"] >= 0).all()
    assert (k["k1"] < 0).any(), "k1 is unbiased but single samples can be negative"
    z = ex.kl_estimators(a, a.clone())
    assert all(torch.allclose(v, torch.zeros_like(v)) for v in z.values())


def test_kl_estimators_k3_accurate_for_tiny_log_ratios():
    x = torch.tensor([1e-3, -2e-3, 5e-4], dtype=torch.float32)  # log r, as when pi barely moved
    k3 = ex.kl_estimators(torch.zeros_like(x), x)["k3"]
    series = (x.double() ** 2 / 2 + x.double() ** 3 / 6).float()
    assert torch.allclose(k3, series, rtol=1e-3, atol=0), (
        "exp(x) - 1 - x cancels catastrophically in float32 (up to 34% error here): use torch.expm1(x) - x"
    )


# ---------------------------------------------------------------------------
# Exercise 4: policy_evaluation
# ---------------------------------------------------------------------------
def test_policy_evaluation_hand_example():
    P = np.zeros((2, 2, 2))
    P[0, 0, 0] = 1.0  # stay in s0, reward 0
    P[0, 1, 1] = 1.0  # move to the absorbing s1, reward 1
    P[1, :, 1] = 1.0
    R = np.array([[0.0, 1.0], [0.0, 0.0]])
    V, Q = ex.policy_evaluation(P, R, np.full((2, 2), 0.5), 0.5)
    assert np.allclose(V, [2 / 3, 0.0]), "V0 = 0.5 (0.5 V0) + 0.5 (1)  =>  V0 = 2/3"
    assert np.allclose(Q, [[1 / 3, 1.0], [0.0, 0.0]])


def test_policy_evaluation_single_state_geometric_series():
    V, Q = ex.policy_evaluation(np.ones((1, 1, 1)), np.array([[2.0]]), np.ones((1, 1)), 0.9)
    assert V.shape == (1,) and Q.shape == (1, 1)
    assert np.allclose(V, [20.0]) and np.allclose(Q, [[20.0]]), "V = r / (1 - gamma)"


def test_policy_evaluation_bellman_consistency():
    P, R, _ = _random_mdp(6, 3, seed=5)
    pi = np.random.default_rng(6).dirichlet(np.ones(3), size=6)
    P0, R0, pi0 = P.copy(), R.copy(), pi.copy()
    V, Q = ex.policy_evaluation(P, R, pi, 0.9)
    assert np.allclose(V, (pi * Q).sum(1), atol=1e-12), "V(s) = sum_a pi(a|s) Q(s, a)"
    assert np.allclose(Q, R + 0.9 * np.einsum("sat,t->sa", P, V), atol=1e-12), "Q = R + gamma P V"
    assert np.array_equal(P, P0) and np.array_equal(R, R0) and np.array_equal(pi, pi0)


def test_policy_evaluation_matches_iterative_evaluation():
    P, R, _ = _random_mdp(5, 2, seed=7)
    pi = np.random.default_rng(8).dirichlet(np.ones(2), size=5)
    V = np.zeros(5)
    for _ in range(3000):
        V = (pi * (R + 0.9 * np.einsum("sat,t->sa", P, V))).sum(1)
    assert np.allclose(ex.policy_evaluation(P, R, pi, 0.9)[0], V, atol=1e-10)


def test_policy_evaluation_exact_at_gamma_near_one():
    P, R, _ = _random_mdp(8, 3, seed=9)
    pi = np.random.default_rng(10).dirichlet(np.ones(3), size=8)
    V, Q = ex.policy_evaluation(P, R, pi, 0.999)
    resid = np.abs(V - (pi * (R + 0.999 * np.einsum("sat,t->sa", P, V))).sum(1)).max()
    assert resid < 1e-9, f"Bellman residual {resid:.1e}: solve (I - gamma P_pi) V = r_pi, do not iterate"


# ---------------------------------------------------------------------------
# Exercise 5: gae
# ---------------------------------------------------------------------------
def _rollout_tensors(T=40, N=5, seed=11):
    rng = np.random.default_rng(seed)
    r, v, nv = rng.normal(size=(3, T, N))
    u = rng.random((T, N))
    term, trunc = u < 0.08, (u >= 0.08) & (u < 0.14)
    return r, v, nv, term, trunc


def _gae_reference(r, v, nv, term, trunc, gamma, lam):
    """Explicit sum A_t = sum_l (gamma lam)^l delta_{t+l} up to the end of t's episode (eq. 16)."""
    delta = r + gamma * (1 - term) * nv - v
    done = term | trunc
    A = np.zeros_like(r)
    T, N = r.shape
    for n in range(N):
        for t in range(T):
            acc, w = 0.0, 1.0
            for k in range(t, T):
                acc += w * delta[k, n]
                if done[k, n]:
                    break
                w *= gamma * lam
            A[t, n] = acc
    return A


def _gae(r, v, nv, term, trunc, gamma, lam):
    return ex.gae(_t(r), _t(v), _t(nv), torch.as_tensor(term), torch.as_tensor(trunc), gamma, lam)


def test_gae_lambda_zero_is_the_td_error():
    r, v, nv, term, trunc = _rollout_tensors()
    adv, _ = _gae(r, v, nv, term, trunc, 0.99, 0.0)
    assert torch.allclose(adv, _t(r + 0.99 * (1 - term) * nv - v), atol=1e-12), "GAE(gamma, 0) = delta_t"


def test_gae_lambda_one_is_monte_carlo_return_minus_value():
    r = np.array([1.0, 0.0, 2.0, 3.0])
    v = np.array([0.5, -1.0, 2.0, 0.0])
    term = np.array([False, False, False, True])
    adv, ret = _gae(r, v, np.array([-1.0, 2.0, 0.0, 99.0]), term, np.zeros(4, bool), 1.0, 1.0)
    mc = np.array([6.0, 5.0, 5.0, 3.0])
    assert torch.allclose(adv, _t(mc - v)), "GAE(1, 1) telescopes to the Monte Carlo return minus V(s_t)"
    assert torch.allclose(ret, _t(mc)), "returns = advantages + values"


def test_gae_matches_the_explicit_sum_formula():
    r, v, nv, term, trunc = _rollout_tensors()
    adv, ret = _gae(r, v, nv, term, trunc, 0.97, 0.9)
    assert adv.shape == ret.shape == r.shape and adv.dtype == f64
    assert torch.allclose(adv, _t(_gae_reference(r, v, nv, term, trunc, 0.97, 0.9)), atol=1e-10)
    assert torch.allclose(ret, adv + _t(v))


def test_gae_terminated_step_ignores_next_value():
    r, v, nv, term, trunc = _rollout_tensors(T=6, N=1, seed=12)
    term[:], trunc[:] = False, False
    term[3] = True
    a1, _ = _gae(r, v, nv, term, trunc, 0.9, 0.8)
    nv2 = nv.copy()
    nv2[3] += 100.0
    a2, _ = _gae(r, v, nv2, term, trunc, 0.9, 0.8)
    assert torch.allclose(a1, a2), "a terminal state is worth 0: next_values at a terminated step is unused"


def test_gae_truncated_step_bootstraps_from_next_value():
    r, v, nv, term, trunc = _rollout_tensors(T=6, N=1, seed=13)
    term[:], trunc[:] = False, False
    trunc[3] = True
    a1, _ = _gae(r, v, nv, term, trunc, 0.9, 0.8)
    nv2 = nv.copy()
    nv2[3] += 1.0
    a2, _ = _gae(r, v, nv2, term, trunc, 0.9, 0.8)
    diff = (a2 - a1)[:, 0]
    assert torch.allclose(diff[3], _t(0.9)), "a time-limit cut bootstraps: delta_3 gains gamma * dV"
    assert torch.allclose(diff[:3], _t([0.9 * 0.72**3, 0.9 * 0.72**2, 0.9 * 0.72])), (
        "earlier steps see the bootstrap through the (gamma lambda)^k weights"
    )
    assert torch.allclose(diff[4:], _t([0.0, 0.0])), "the next episode does not see this episode's values"
    a3, _ = _gae(r, v, nv, term, trunc, 0.9, 0.8)
    assert torch.allclose(a3, a1)


def test_gae_does_not_leak_across_episode_boundaries():
    rng = np.random.default_rng(14)
    r1, v1, nv1 = rng.normal(size=(3, 5))
    r2, v2, nv2 = rng.normal(size=(3, 4))
    t1, t2 = np.zeros(5, bool), np.zeros(4, bool)
    tr1 = np.zeros(5, bool)
    tr1[-1] = True  # episode 1 hits the time limit, episode 2 is cut by the rollout end
    cat = lambda a, b: np.concatenate([a, b])
    a_cat, _ = _gae(cat(r1, r2), cat(v1, v2), cat(nv1, nv2), cat(t1, t2), cat(tr1, np.zeros(4, bool)), 0.99, 0.95)
    a_1, _ = _gae(r1, v1, nv1, t1, tr1, 0.99, 0.95)
    a_2, _ = _gae(r2, v2, nv2, t2, np.zeros(4, bool), 0.99, 0.95)
    assert torch.allclose(a_cat, torch.cat([a_1, a_2]), atol=1e-12), (
        "the recursion must stop at done = terminated OR truncated"
    )


def test_gae_rollout_end_bootstraps():
    adv, _ = _gae(np.array([0.0, 0.0]), np.array([0.0, 0.0]), np.array([0.0, 5.0]),
                  np.zeros(2, bool), np.zeros(2, bool), 0.5, 1.0)
    assert torch.allclose(adv, _t([1.25, 2.5])), "an unfinished episode at the rollout end bootstraps V(s_T)"


# ---------------------------------------------------------------------------
# Exercise 6: ppo_clip_loss
# ---------------------------------------------------------------------------
def test_ppo_clip_at_ratio_one_is_the_policy_gradient():
    A = _t([1.0, -2.0, 0.5, 3.0])
    logp = _t([-1.0, -0.3, -2.0, -0.7]).requires_grad_()
    loss, stats = ex.ppo_clip_loss(logp, logp.detach().clone(), A)
    loss.backward()
    assert torch.allclose(loss, -A.mean()), "at theta = theta_old the surrogate is mean(A)"
    assert torch.allclose(logp.grad, -A / 4), "and its gradient is the vanilla policy gradient"
    assert stats["clipfrac"].item() == 0.0 and abs(stats["approx_kl"].item()) < 1e-15


def test_ppo_clip_hand_cases():
    # (A, r): (+1, 1.5) clipped; (+1, 0.5) unclipped; (-1, 0.5) clipped; (-1, 1.5) unclipped
    A = _t([1.0, 1.0, -1.0, -1.0])
    r = _t([1.5, 0.5, 0.5, 1.5])
    logp = torch.log(r).requires_grad_()
    loss, _ = ex.ppo_clip_loss(logp, torch.zeros(4, dtype=f64), A, clip_eps=0.2)
    loss.backward()
    assert torch.allclose(loss, -_t([1.2, 0.5, -0.8, -1.5]).mean()), "per-term min(rA, clip(r)A)"
    assert torch.allclose(logp.grad, _t([0.0, -0.5 / 4, 0.0, 1.5 / 4])), (
        "gradient is 0 only where clipping makes the objective flat; d(rA)/dlogp = rA elsewhere"
    )


def test_ppo_clip_keeps_the_pessimistic_unclipped_term():
    logp = torch.log(_t([0.5])).requires_grad_()  # A > 0 and r < 1 - eps: the policy got worse
    loss, _ = ex.ppo_clip_loss(logp, _t([0.0]), _t([2.0]), clip_eps=0.2)
    loss.backward()
    assert logp.grad.abs().item() > 0.5, (
        "min(), not the clipped term alone: PPO still corrects a move in the wrong direction"
    )


def test_ppo_clip_statistics():
    logp = torch.log(_t([1.0, 1.1, 1.3, 0.7])).requires_grad_()
    _, stats = ex.ppo_clip_loss(logp, torch.zeros(4, dtype=f64), _t([1.0, 1.0, 1.0, 1.0]), clip_eps=0.2)
    assert abs(stats["clipfrac"].item() - 0.5) < 1e-12, "clipfrac counts |r - 1| > eps on both sides"
    r = np.array([1.0, 1.1, 1.3, 0.7])
    assert abs(stats["approx_kl"].item() - np.mean(r - 1 - np.log(r))) < 1e-12, "approx_kl is mean k3"
    assert not stats["clipfrac"].requires_grad and not stats["approx_kl"].requires_grad


def test_ppo_clip_treats_old_logp_as_constant():
    logp = _t([-1.0, -0.5]).requires_grad_()
    old = _t([-1.2, -0.4]).requires_grad_()
    loss, _ = ex.ppo_clip_loss(logp, old, _t([1.0, -1.0]))
    loss.backward()
    assert old.grad is None or torch.all(old.grad == 0), "detach logp_old: it is data from the rollout"


def test_ppo_clip_mask_excludes_padding():
    logp = _t([[-1.0, -0.2, 9.0], [-0.5, 7.0, 7.0]]).requires_grad_()
    old = _t([[-1.1, -0.1, -9.0], [-0.4, -7.0, -7.0]])
    A = _t([[1.0, -1.0, 50.0], [2.0, 50.0, 50.0]])
    mask = _t([[1, 1, 0], [1, 0, 0]])
    loss, stats = ex.ppo_clip_loss(logp, old, A, mask=mask)
    keep = mask.bool()
    ref, ref_stats = ex.ppo_clip_loss(logp[keep], old[keep], A[keep])
    assert torch.allclose(loss, ref), "average over the 3 valid tokens only"
    assert torch.allclose(stats["clipfrac"], ref_stats["clipfrac"])
    assert torch.allclose(stats["approx_kl"], ref_stats["approx_kl"])


# ---------------------------------------------------------------------------
# Exercise 7: clipped_value_loss
# ---------------------------------------------------------------------------
def test_clipped_value_loss_inside_the_range_is_half_mse():
    v = _t([0.1, -0.05, 0.15])
    R = _t([1.0, 2.0, -1.0])
    loss = ex.clipped_value_loss(v, torch.zeros(3, dtype=f64), R, clip_eps=0.2)
    assert torch.allclose(loss, 0.5 * ((v - R) ** 2).mean()), "0.5 * mean squared error when |v - v_old| <= eps"


@pytest.mark.parametrize("v,expected,grad", [(0.5, 0.32, 0.0), (1.5, 0.32, 0.0), (-0.5, 1.125, -1.5)])
def test_clipped_value_loss_hand_cases(v, expected, grad):
    vt = _t([v]).requires_grad_()
    loss = ex.clipped_value_loss(vt, _t([0.0]), _t([1.0]), clip_eps=0.2)
    loss.backward()
    assert abs(loss.item() - expected) < 1e-12, "max of the clipped and unclipped squared errors, times 0.5"
    assert abs(vt.grad.item() - grad) < 1e-12, "the clipped branch is flat once |v - v_old| > eps"


def test_clipped_value_loss_mask():
    v = _t([[0.1, 5.0], [0.3, 0.2]])
    old = _t([[0.0, 0.0], [0.0, 0.0]])
    R = _t([[1.0, -50.0], [0.0, 1.0]])
    mask = _t([[1, 0], [1, 1]])
    keep = mask.bool()
    assert torch.allclose(ex.clipped_value_loss(v, old, R, 0.2, mask=mask),
                          ex.clipped_value_loss(v[keep], old[keep], R[keep], 0.2))


# ---------------------------------------------------------------------------
# Exercise 8: dagger
# ---------------------------------------------------------------------------
S_DRIFT, C_DRIFT, H_DRIFT = 16, 2, 40


def _drift_env(record=None):
    """A lane with a gusty wind to the right. Actions: 0 stay, 1 left, 2 right. Cost: |s - c|."""
    expert = np.where(np.arange(S_DRIFT) > C_DRIFT, 1, np.where(np.arange(S_DRIFT) < C_DRIFT, 2, 0))

    def rollout(policy, rng):
        s, visited = C_DRIFT, []
        for _ in range(H_DRIFT):
            visited.append(s)
            u = rng.random()
            wind = 2 if u < 0.1 else (1 if u < 0.5 else 0)
            s = int(np.clip(s + (0, -1, 1)[int(policy[s])] + wind, 0, S_DRIFT - 1))
        visited = np.array(visited)
        if record is not None:
            record.append(visited)
        return visited

    def cost(policy, n=300, seed=123):
        rng = np.random.default_rng(seed)
        return float(np.mean([np.abs(rollout(policy, rng) - C_DRIFT).mean() for _ in range(n)]))

    return expert, rollout, cost


def test_dagger_one_iteration_is_behavior_cloning():
    expert, rollout, _ = _drift_env()
    policy, sizes = ex.dagger(expert, rollout, 3, 1, 3, np.random.default_rng(0))
    rng = np.random.default_rng(0)
    seen = np.unique(np.concatenate([rollout(expert, rng) for _ in range(3)]))  # replay iteration 0
    assert sizes == [3 * H_DRIFT]
    want = np.zeros(S_DRIFT, dtype=int)
    want[seen] = expert[seen]
    assert policy.shape == (S_DRIFT,) and np.array_equal(policy, want), (
        "iteration 0 rolls out the expert; unseen states get action 0"
    )


def test_dagger_dataset_grows_by_one_batch_of_rollouts_per_iteration():
    expert, rollout, _ = _drift_env()
    _, sizes = ex.dagger(expert, rollout, 3, 5, 2, np.random.default_rng(1))
    assert sizes == [2 * H_DRIFT * (i + 1) for i in range(5)], "aggregate: the dataset never shrinks"


def test_dagger_learner_matches_expert_on_every_state_it_ever_visited():
    record = []
    expert, rollout, _ = _drift_env(record)
    policy, _ = ex.dagger(expert, rollout, 3, 6, 3, np.random.default_rng(1))
    assert len(record) == 18, "n_iters * n_rollouts calls to rollout"
    seen = np.unique(np.concatenate(record))
    assert np.array_equal(policy[seen], expert[seen]), (
        "label with the EXPERT and keep every iteration's data: no visited state may be forgotten"
    )


def test_dagger_beats_behavior_cloning_on_a_drifting_lane():
    expert, rollout, cost = _drift_env()
    bc, _ = ex.dagger(expert, rollout, 3, 1, 3, np.random.default_rng(1))
    dg, _ = ex.dagger(expert, rollout, 3, 6, 3, np.random.default_rng(1))
    c_exp, c_bc, c_dg = cost(expert), cost(bc), cost(dg)
    assert c_bc > c_exp + 0.5, f"behavior cloning should drift off ({c_bc:.2f} vs expert {c_exp:.2f})"
    assert c_dg < c_exp + 0.05, f"DAgger should recover the expert's cost ({c_dg:.2f} vs {c_exp:.2f})"


# ---------------------------------------------------------------------------
# Exercise 9: exact_policy_gradient
# ---------------------------------------------------------------------------
def _J_torch(P, R, rho0, logits, gamma):
    pi = torch.softmax(logits, dim=1)
    P_pi = torch.einsum("sa,sat->st", pi, _t(P))
    r_pi = (pi * _t(R)).sum(1)
    V = torch.linalg.solve(torch.eye(len(rho0), dtype=f64) - gamma * P_pi, r_pi)
    return _t(rho0) @ V


def test_exact_policy_gradient_matches_autograd():
    P, R, rho0 = _random_mdp(5, 3, seed=15)
    logits = np.random.default_rng(16).normal(size=(5, 3))
    J, grad = ex.exact_policy_gradient(P, R, rho0, logits, 0.9)
    th = _t(logits).requires_grad_()
    J_ref = _J_torch(P, R, rho0, th, 0.9)
    J_ref.backward()
    assert isinstance(J, float) and abs(J - J_ref.item()) < 1e-10
    assert grad.shape == (5, 3)
    assert np.allclose(grad, th.grad.numpy(), atol=1e-10), (
        "grad[s, a] = d(s) pi(a|s) A(s, a) with d = unnormalized discounted visitation"
    )


def test_exact_policy_gradient_matches_central_differences():
    P, R, rho0 = _random_mdp(4, 2, seed=17)
    logits = np.random.default_rng(18).normal(size=(4, 2))
    _, grad = ex.exact_policy_gradient(P, R, rho0, logits, 0.8)
    num = np.zeros_like(logits)
    for idx in np.ndindex(*logits.shape):
        e = np.zeros_like(logits)
        e[idx] = 1e-6
        num[idx] = (ex.exact_policy_gradient(P, R, rho0, logits + e, 0.8)[0]
                    - ex.exact_policy_gradient(P, R, rho0, logits - e, 0.8)[0]) / 2e-6
    assert np.allclose(grad, num, atol=1e-7)


def test_exact_policy_gradient_rows_sum_to_zero_and_unreachable_states_get_none():
    P, R, rho0 = _random_mdp(5, 3, seed=19, unreachable_last=True)
    logits = np.random.default_rng(20).normal(size=(5, 3))
    _, grad = ex.exact_policy_gradient(P, R, rho0, logits, 0.95)
    assert np.allclose(grad.sum(1), 0, atol=1e-12), "sum_a pi(a|s) A(s, a) = 0: use A = Q - V, not Q"
    assert np.allclose(grad[-1], 0, atol=1e-14), "a state the policy never reaches has d(s) = 0"
    assert np.abs(grad[:-1]).max() > 1e-3


def test_exact_policy_gradient_ascent_improves_J():
    P, R, rho0 = _random_mdp(6, 3, seed=21)
    logits = np.zeros((6, 3))
    Js = []
    for _ in range(30):
        J, g = ex.exact_policy_gradient(P, R, rho0, logits, 0.9)
        Js.append(J)
        logits = logits + 0.5 * g
    assert all(b >= a - 1e-12 for a, b in zip(Js, Js[1:])) and Js[-1] > Js[0] + 0.1


# ---------------------------------------------------------------------------
# Exercise 10: token_level_advantages
# ---------------------------------------------------------------------------
def _token_batch(seed=22, garbage=(0.0, 0.0, 0.0)):
    """Right-padded batch of 3 responses with lengths 6, 3, 1; `garbage` fills (logp, logp_ref, values) padding."""
    g = torch.Generator().manual_seed(seed)
    B, T = 3, 6
    lengths = torch.tensor([6, 3, 1])
    mask = (torch.arange(T)[None, :] < lengths[:, None]).to(f64)
    logp = -torch.rand(B, T, generator=g, dtype=f64) * 3
    logp_ref = -torch.rand(B, T, generator=g, dtype=f64) * 3
    values = torch.randn(B, T, generator=g, dtype=f64)
    pad = mask == 0
    for x, junk in zip((logp, logp_ref, values), garbage):
        x[pad] = junk
    score = _t([1.0, -2.0, 0.5])
    return score, logp, logp_ref, values, mask, lengths


def test_token_level_score_lands_on_the_last_valid_token():
    score, logp, logp_ref, values, mask, lengths = _token_batch()
    rewards, _, _ = ex.token_level_advantages(score, logp, logp_ref, values, mask, beta=0.0, whiten=False)
    want = torch.zeros_like(mask)
    want[torch.arange(3), lengths - 1] = score
    assert torch.allclose(rewards, want), "a padded row ends at L_b - 1, not at T - 1"


def test_token_level_kl_penalty_is_per_token():
    score, logp, logp_ref, values, mask, lengths = _token_batch()
    rewards, _, _ = ex.token_level_advantages(score, logp, logp_ref, values, mask, beta=0.1, whiten=False)
    want = -0.1 * (logp - logp_ref) * mask
    want[torch.arange(3), lengths - 1] += score
    assert torch.allclose(rewards, want), "r_t = -beta (log pi - log pi_ref) on every response token"


def test_token_level_lambda_one_is_reward_to_go_minus_value():
    score, logp, logp_ref, values, mask, _ = _token_batch()
    rewards, adv, ret = ex.token_level_advantages(score, logp, logp_ref, values, mask, 0.1, 1.0, 1.0, whiten=False)
    rtg = torch.flip(torch.cumsum(torch.flip(rewards, [1]), 1), [1])
    assert torch.allclose(adv, (rtg - values) * mask), "gamma = lam = 1: A_t = sum_{t' >= t} r_t' - V_t"
    assert torch.allclose(ret, rtg * mask), "returns = A + V before whitening"


def test_token_level_padding_garbage_has_no_effect():
    clean = ex.token_level_advantages(*_token_batch()[:5], beta=0.05)
    # -inf log-probs at padding are common (a masked log_softmax), and buffers from torch.empty can
    # hold nan: "* mask" turns 0 * inf and 0 * nan into nan
    dirty = ex.token_level_advantages(*_token_batch(garbage=(-math.inf, 1e4, math.nan))[:5], beta=0.05)
    for a, b in zip(clean, dirty):
        assert torch.allclose(a, b), "values and log-probs at padding positions must not leak in (use torch.where)"
    mask = _token_batch()[4]
    for a in clean:
        assert torch.all(a[mask == 0] == 0), "padding positions are 0 in every output"


def test_token_level_advantages_match_the_explicit_sum():
    score, logp, logp_ref, values, mask, lengths = _token_batch()
    gamma, lam = 0.9, 0.8
    rewards, adv, ret = ex.token_level_advantages(score, logp, logp_ref, values, mask, 0.1, gamma, lam, whiten=False)
    for b in range(3):
        L = int(lengths[b])
        v = torch.cat([values[b, :L], torch.zeros(1, dtype=f64)])  # V after the last token is 0
        delta = rewards[b, :L] + gamma * v[1:] - v[:-1]
        for t in range(L):
            w = (gamma * lam) ** torch.arange(L - t, dtype=f64)
            want = (w * delta[t:]).sum()
            assert torch.allclose(adv[b, t], want), f"A[{b}, {t}] = sum_l (gamma lam)^l delta_(t+l)"
            assert torch.allclose(ret[b, t], want + values[b, t])


def test_token_level_rows_are_independent_of_their_padding():
    score, logp, logp_ref, values, mask, lengths = _token_batch()
    _, adv, ret = ex.token_level_advantages(score, logp, logp_ref, values, mask, 0.1, 1.0, 0.9, whiten=False)
    for b in range(3):
        L = int(lengths[b])
        _, a1, r1 = ex.token_level_advantages(score[b:b + 1], logp[b:b + 1, :L], logp_ref[b:b + 1, :L],
                                              values[b:b + 1, :L], mask[b:b + 1, :L], 0.1, 1.0, 0.9, whiten=False)
        assert torch.allclose(adv[b, :L], a1[0]) and torch.allclose(ret[b, :L], r1[0]), (
            "the value after the last real token is 0 (terminal), whatever sits in the padding"
        )


def test_token_level_whitening_uses_valid_tokens_only():
    score, logp, logp_ref, values, mask, _ = _token_batch()
    _, raw, ret_raw = ex.token_level_advantages(score, logp, logp_ref, values, mask, 0.1, whiten=False)
    _, adv, ret = ex.token_level_advantages(score, logp, logp_ref, values, mask, 0.1, whiten=True)
    assert torch.allclose(ret, ret_raw), "returns (the value targets) come from the raw advantages"
    valid = adv[mask.bool()]
    assert abs(valid.mean().item()) < 1e-12 and abs(valid.var(unbiased=False).item() - 1) < 1e-6
    r = raw[mask.bool()]
    assert torch.allclose(valid, (r - r.mean()) / torch.sqrt(r.var(unbiased=False) + 1e-8))


# ---------------------------------------------------------------------------
# Debug drill D1: debug_gaussian_pg.py
# ---------------------------------------------------------------------------
def test_debug_gaussian_log_prob_is_one_density_per_sample():
    torch.manual_seed(0)
    pol = dbg_pg.GaussianPolicy(3, 2)
    with torch.no_grad():
        pol.log_std.copy_(torch.tensor([-0.5, 0.3]))
    obs, act = torch.randn(7, 3), torch.randn(7, 2)
    lp = dbg_pg.log_prob(pol, obs, act)
    with torch.no_grad():
        ref = MultivariateNormal(pol.mean(obs), torch.diag(pol.log_std.exp() ** 2)).log_prob(act)
    assert lp.shape == (7,), "log pi(a|s) is one number per sample: sum over the action dimension only"
    assert torch.allclose(lp, ref, atol=1e-5)


def test_debug_gaussian_pg_loss_gives_the_reinforce_gradient():
    torch.manual_seed(1)
    pol = dbg_pg.GaussianPolicy(3, 2)
    obs, act, rew = torch.randn(16, 3), torch.randn(16, 2), torch.randn(16)
    dbg_pg.pg_loss(pol, obs, act, rew, normalize=True).backward()
    g = pol.mean.weight.grad.clone()
    pol.zero_grad()
    adv = (rew - rew.mean()) / (rew.std() + 1e-8)
    per = torch.stack([pol.dist(obs[i]).log_prob(act[i]).sum() for i in range(16)])
    (-(per * adv).mean()).backward()
    assert g.abs().max() > 1e-3, "with normalized advantages the bug makes the gradient vanish"
    assert torch.allclose(g, pol.mean.weight.grad, atol=1e-6)


def test_debug_gaussian_pg_learns_the_task():
    _, hist = dbg_pg.train(iters=60)
    start, end = np.mean(hist[:10]), np.mean(hist[-10:])
    assert end > -0.5 and end > start + 5, f"mean reward went {start:.2f} -> {end:.2f}"


# ---------------------------------------------------------------------------
# Debug drill D2: debug_ppo_stale.py
# ---------------------------------------------------------------------------
def _run_ppo():
    torch.manual_seed(0)
    states, actions, adv, old_logp = dbg_ppo.make_batch()
    policy = dbg_ppo.TabularPolicy(8, 4)
    opt = torch.optim.SGD(policy.parameters(), lr=2.0)
    stats = dbg_ppo.ppo_update(policy, opt, states, actions, adv, old_logp)
    with torch.no_grad():
        log_ratio = policy.log_prob(states, actions) - old_logp
        kl = float((log_ratio.exp() - 1 - log_ratio).mean())
    return stats, kl


def test_debug_ppo_stays_close_to_the_rollout_policy():
    _, kl = _run_ppo()
    assert kl < 0.05, f"KL(pi_old || pi_new) = {kl:.3f}: the ratio must use the rollout log-probs every epoch"


def test_debug_ppo_logged_kl_matches_the_real_kl():
    stats, kl = _run_ppo()
    assert abs(stats[-1]["approx_kl"] - kl) < 0.2 * kl, (
        f"logged approx_kl {stats[-1]['approx_kl']:.4f} vs measured {kl:.4f}: the logs must measure the "
        "distance from the data-collecting policy"
    )


def test_debug_ppo_clip_engages_in_later_epochs():
    stats, _ = _run_ppo()
    assert stats[-1]["clipfrac"] > 0.1, "after several epochs many ratios should sit at the clip boundary"
