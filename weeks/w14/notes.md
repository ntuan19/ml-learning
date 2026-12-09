# Week 14 notes · RL foundations: from imitation to PPO, and on to tokens

These notes are the lesson. Read them with a Python prompt open: every code block runs on its own (NumPy, PyTorch, SciPy), and every number in the text comes from one of them. Notation follows CS285 and the papers: s is a state, a an action, r a reward, π_θ(a|s) the policy, γ the discount, and τ = (s_0, a_0, r_0, s_1, …) a trajectory.

## 0. Learning objectives

By the end of the week you can:
1. Derive why behavior cloning's cost can grow like εT² and DAgger's like εT, and run DAgger on a toy problem where behavior cloning drifts off.
2. Derive the policy gradient theorem twice: from trajectories (the log-derivative trick) and from the Bellman equation (the state-visitation form). Then prove that a baseline adds no bias, and find the variance-optimal one.
3. Derive GAE as an exponentially weighted average of k-step advantage estimators, implement it with separate termination and truncation, and explain the bias–variance roles of γ and λ.
4. Explain each piece of PPO: the importance-sampled surrogate, the clip and its pessimistic min, value clipping, the entropy bonus, advantage normalization, and the k3 KL estimator you log. Then make it land LunarLander.
5. Map all of it onto token-level RL for language models: the state, action, reward and KL-shaped return of RLHF-PPO, and what GRPO-style methods remove.

## 1. Imitation learning: behavior cloning and DAgger

**Intuition.** Behavior cloning (BC) is supervised learning on an expert's (state, action) pairs. It works until the learner makes one small mistake and lands in a state the expert never visited. There it has no data, so it makes a bigger mistake, and the errors compound. Think of a student driver who has only ever seen the car perfectly centered in its lane: the first time it drifts, they have never seen what correcting looks like.

**The bound.** Let the per-step cost be c(s, a) = 1 if a ≠ π*(s) and 0 otherwise, so the total cost counts mistakes. Suppose the learner errs with probability at most ε on the expert's state distribution p_train. Assume the worst case: after its first mistake, the learner is off-distribution and stays there. Then the learner's state distribution at time t is a mixture

p_θ(s_t) = (1 − ε)^t p_train(s_t) + (1 − (1 − ε)^t) p_mistake(s_t),

where p_mistake is anything at all. The total-variation distance is then |p_θ(s_t) − p_train(s_t)| ≤ 2(1 − (1 − ε)^t) ≤ 2εt, using (1 − ε)^t ≥ 1 − εt (Bernoulli's inequality). Since c ≤ 1,

E_{p_θ}[Σ_t c_t] ≤ Σ_{t=1}^{T} (ε + 2εt) = εT + εT(T + 1) = O(εT²).

This is the CS285 Lecture 2 argument. Ross, Gordon and Bagnell (2011) state it as Theorem 2.1: J(π) ≤ J(π*) + T²ε. The square comes from two factors of T: there are T steps, and the distribution gap at step t grows like t.

**DAgger** (Dataset Aggregation, their Algorithm 3.1) removes the mismatch by changing where the data comes from. Run the *current learner*, ask the expert to label the states the learner actually visits, add those labels to the dataset (never replace it), retrain, and repeat. Training data now comes from the learner's own distribution, so the ε guarantee holds where it is needed. Their Theorem 3.2 gives J(π̂) ≤ J(π*) + uTε_N + O(1), which is linear in T. Here u bounds how much one mistake can raise the cost-to-go, and ε_N is the training loss of the best policy in hindsight. The price is an expert you can query online, which a human driver is not. That is why DAgger is the standard answer for simulated experts and scripted teachers, and on-policy distillation of language models is a cousin of it.

**Worked numbers.** With ε = 0.01 and T = 50, the BC bound is 0.5 + 25.5 = 26 expected mistakes, against εT = 0.5 if the errors stay at rate ε on the learner's own states. Exercise 8 builds a lane with a gusty wind to the right. There, BC's cost is 1.2–2.5 on most seeds (2.5 with the tests' seed), and DAgger lands within 0.05 of the expert's 0.81.

```python
import numpy as np
eps, T = 0.01, 50
t = np.arange(1, T + 1)
assert np.all((1 - eps) ** t >= 1 - eps * t)                 # Bernoulli: (1-eps)^t >= 1 - eps t
bound = np.sum(eps + 2 * eps * t)
assert abs(bound - 26.0) < 1e-12 and abs(eps * T - 0.5) < 1e-12
```

## 2. MDPs, returns and reward-to-go

A Markov decision process has states S, actions A, transitions P(s'|s, a), a reward r(s, a), a start distribution ρ_0 and a discount γ ∈ [0, 1]. A policy π(a|s) induces a distribution over trajectories:

p_θ(τ) = ρ_0(s_0) Π_t π_θ(a_t|s_t) P(s_{t+1}|s_t, a_t).

The objective is J(θ) = E_{τ∼p_θ}[Σ_t γ^t r_t]. The **reward-to-go** from step t is G_t = Σ_{t'≥t} γ^{t'−t} r_{t'}. It satisfies the backward recursion G_t = r_t + γ(1 − done_t)G_{t+1}, where done_t cuts the sum at an episode boundary. Exercise 1 implements it for a (T, N) batch of parallel environments.

The discount does two jobs, and it pays to keep them apart. In a continuing task it makes the sum finite. In an episodic task it is mostly a variance-reduction knob: rewards far in the future are noisy and only weakly caused by today's action, so you shrink them. The GAE paper insists on this view. It optimizes the undiscounted return and treats γ as a bias–variance parameter (§2).

*Worked example:* r = (1, 1, 1) and γ = 0.9, with the episode ending at the last step, give G = (2.71, 1.9, 1). Discounted sums are linear filters, so `scipy.signal.lfilter` on the reversed sequence computes the same thing. Exercise 1's tests use exactly this as their reference.

```python
import numpy as np, scipy.signal
r, gamma = np.array([1.0, 1.0, 1.0]), 0.9
G = np.zeros(3); run = 0.0
for t in reversed(range(3)):
    run = r[t] + gamma * run; G[t] = run
assert np.allclose(G, [2.71, 1.9, 1.0])
assert np.allclose(G, scipy.signal.lfilter([1.0], [1.0, -gamma], r[::-1])[::-1])
```

## 3. Policies and their log-probabilities

**Discrete actions.** A categorical policy maps the state to logits z, and π(a|s) = softmax(z)_a. You need two numbers per sample: log π(a_t|s_t) for the gradient and the entropy H = −Σ_a π_a log π_a for the bonus. Compute both from `log_softmax`, which subtracts the row maximum internally. Then logits of 10⁴ don't overflow, and you never take the log of a probability that underflowed to 0. With masked (illegal) actions, the logits hold −∞, so π_a = 0 and log π_a = −∞. The product 0·(−∞) is `nan` in floating point. Its backward pass is `nan` too, even if you patch the forward value with `nan_to_num`. Exercise 2 tests exactly these failure modes. Clamping the log-probabilities to the most negative finite float before multiplying fixes both passes.

The score function of a softmax has a clean form: ∂ log π(a|s) / ∂z_b = 1[a = b] − π_b. It is "the action you took, minus the action you expected", so its expectation over a ∼ π is zero.

*Worked example:* z = (1, 0, −1) gives π = (0.665, 0.245, 0.090). The score for a = 0 is (0.335, −0.245, −0.090), and the entropy is 0.832 nats (log 3 = 1.099 is the uniform maximum).

```python
import torch
z = torch.tensor([1.0, 0.0, -1.0], dtype=torch.float64, requires_grad=True)
logp = torch.log_softmax(z, 0)
logp[0].backward()
pi = logp.exp().detach()
assert torch.allclose(pi, torch.tensor([0.6652, 0.2447, 0.0900], dtype=torch.float64), atol=1e-4)
assert torch.allclose(z.grad, torch.tensor([1.0, 0, 0], dtype=torch.float64) - pi)   # e_a - pi
H = -(pi * pi.log()).sum()
assert abs(H.item() - 0.8324) < 1e-4
```

**Continuous actions.** A diagonal Gaussian policy outputs a mean μ_θ(s) ∈ ℝ^d and usually a state-independent log σ. The log-density of an action *vector* is a sum over its dimensions: log π(a|s) = Σ_j log N(a_j; μ_j, σ_j). In PyTorch that is `Normal(mu, std).log_prob(a).sum(-1)`, with shape (B,). Write `.sum()` instead and you get one scalar for the whole batch. The loss becomes (Σ log π)·mean(A), and with normalized advantages that is zero. Debug drill D1 is this bug.

## 4. Value functions and the Bellman equation

Three functions measure how good things are under π:
- V^π(s) = E[Σ_t γ^t r_t | s_0 = s], the value of a state;
- Q^π(s, a) = r(s, a) + γ E_{s'}[V^π(s')], the value of taking action a and then following π;
- A^π(s, a) = Q^π(s, a) − V^π(s), the **advantage**: how much better a is than the policy's average action.

By definition, Σ_a π(a|s) A^π(s, a) = 0 in every state.

In a finite MDP the Bellman expectation equation V = r_π + γP_πV is a linear system. Here P_π[s, s'] = Σ_a π(a|s) P(s'|s, a) and r_π(s) = Σ_a π(a|s) r(s, a). So (I − γP_π)V = r_π, solved in one call to `np.linalg.solve` (Exercise 4). Iterating V ← r_π + γP_πV also converges, but only at rate γ. At γ = 0.999 it takes about 26,000 sweeps to reach 1e-9 on the eight-state MDP in the tests. The matrix I − γP_π is invertible for γ < 1, because P_π is row-stochastic and its eigenvalues have modulus at most 1.

*Worked example.* Take two states. From s_0, action 0 stays in s_0 with reward 0, and action 1 moves to an absorbing, rewardless s_1 with reward 1. Let π be uniform and γ = 0.5. Then V_0 = 0.5(0 + 0.5V_0) + 0.5(1 + 0), so V_0 = 2/3, and Q(s_0, ·) = (0.5 · 2/3, 1) = (1/3, 1).

```python
import numpy as np
P = np.zeros((2, 2, 2)); P[0, 0, 0] = 1; P[0, 1, 1] = 1; P[1, :, 1] = 1
R = np.array([[0.0, 1.0], [0.0, 0.0]]); pi = np.full((2, 2), 0.5); g = 0.5
P_pi = np.einsum("sa,sat->st", pi, P); r_pi = (pi * R).sum(1)
V = np.linalg.solve(np.eye(2) - g * P_pi, r_pi); Q = R + g * P @ V
assert np.allclose(V, [2 / 3, 0]) and np.allclose(Q[0], [1 / 3, 1])
assert np.allclose((pi * (Q - V[:, None])).sum(1), 0)     # sum_a pi A = 0
```

## 5. The policy gradient theorem

**Derivation 1: from trajectories.** Write J(θ) = ∫ p_θ(τ)R(τ)dτ and use ∇p = p ∇log p (the log-derivative trick):

∇J = E_{τ∼p_θ}[∇ log p_θ(τ) R(τ)], with ∇ log p_θ(τ) = Σ_t ∇ log π_θ(a_t|s_t).

The dynamics drop out because they don't depend on θ, which is why policy gradients are "model-free". Two refinements make this estimator usable.

*Causality.* The **expected grad-log-prob lemma** says E_{a∼π(·|s)}[∇ log π(a|s)] = ∇ Σ_a π(a|s) = ∇1 = 0. A reward r_{t'} earned before step t is fixed by the time a_t is drawn, so E[∇ log π(a_t|s_t) r_{t'}] = 0 for t' < t. Dropping those terms leaves ∇J = E[Σ_t ∇ log π(a_t|s_t) G_t], with G_t the reward-to-go.

*Baselines.* For any b(s_t) that does not depend on a_t, the same lemma gives E[∇ log π(a_t|s_t) b(s_t)] = E_{s_t}[b(s_t) · 0] = 0. Subtracting b changes the variance but not the mean. The best b is easiest to find for one scalar parameter and one step. With g = ∂ log π(a)/∂θ, the variance of g(R − b) is E[g²(R − b)²] − (E[gR])². Setting its derivative to zero gives

b* = E[g²R] / E[g²],

a return average weighted by the squared score. In practice everybody uses b = V^π(s), learned by regression: it is close to b*, works for every parameter at once, and turns G_t − b into an advantage estimate. That is **actor–critic**: the actor is π_θ and the critic is V_φ, fit to returns. Its one-step form uses A ≈ r_t + γV_φ(s_{t+1}) − V_φ(s_t).

*Worked example (a 3-arm softmax bandit).* Take logits θ = (0.5, 0, −0.5), rewards R = (1, 2, 4) and the score of θ_0. The variance of the one-sample estimator is 1.011 with no baseline, 0.1191 with b = E[R] = 1.866, and 0.1190 with b* = 1.889. Now add 4 to every reward. The gradient doesn't change, but the variance without a baseline jumps to 8.79, while both baselined variances stay put. The code computes all of this exactly, with no sampling. The lesson: a baseline buys you almost everything, and the optimal one barely beats the mean.

```python
import numpy as np
th = np.array([0.5, 0.0, -0.5]); R = np.array([1.0, 2.0, 4.0])
pi = np.exp(th) / np.exp(th).sum()
g = np.eye(3)[:, 0] - pi[0]                    # d log pi(a) / d theta_0 for a = 0, 1, 2
var = lambda b: (pi * g**2 * (R - b) ** 2).sum() - ((pi * g * R).sum()) ** 2
b_star = (pi * g**2 * R).sum() / (pi * g**2).sum()
assert abs((pi * g * (R - 3.0)).sum() - (pi * g * R).sum()) < 1e-12   # a baseline changes no mean
assert abs(var(0) - 1.011) < 1e-3 and abs(pi @ R - 1.866) < 1e-3 and abs(var(pi @ R) - 0.1191) < 1e-4
assert abs(b_star - 1.889) < 1e-3 and abs(var(b_star) - 0.1190) < 1e-4
assert all(var(b_star) <= var(b) + 1e-15 for b in np.linspace(-5, 10, 301))
R = R + 4.0                                       # same gradient, shifted rewards
assert abs(var(0) - 8.787) < 1e-3 and abs(var(b_star + 4) - 0.1190) < 1e-4
```

**Derivation 2: from the Bellman equation.** Differentiate V(s) = Σ_a π(a|s)Q(s, a), with Q(s, a) = r(s, a) + γ Σ_{s'} P(s'|s, a)V(s'). The reward and the dynamics do not depend on θ, so

∇V(s) = φ(s) + γ Σ_{s'} P_π(s'|s)∇V(s'), with φ(s) = Σ_a ∇π(a|s) Q(s, a).

That is a Bellman equation for ∇V, so ∇V = (I − γP_π)^{−1}φ, and

∇J = ρ_0^⊤(I − γP_π)^{−1}φ = Σ_s d^π(s) Σ_a ∇π(a|s)Q^π(s, a).

Here d^π(s) = Σ_t γ^t Pr(s_t = s) is the *unnormalized discounted state visitation*: d^⊤ = ρ_0^⊤(I − γP_π)^{−1}, and it sums to 1/(1 − γ). This is the policy gradient theorem (Sutton et al. 2000; Sutton and Barto §13.2). For a tabular softmax, ∂π(a|s)/∂θ_{s,b} = π(a|s)(1[a = b] − π(b|s)), so

∂J/∂θ_{s,b} = d^π(s) π(b|s) A^π(s, b).

Read that formula slowly. A state you never visit (d = 0) gets no gradient. Each row of the gradient sums to zero. Using Q in place of A would add d^π(s)V^π(s)π(b|s) to every entry. When V > 0 that pushes up whichever actions are already likely (and pushes them down when V < 0), which is not the gradient: the true gradient has zero row sums. Exercise 9 computes this formula exactly and checks it against autograd and against central differences.

## 6. Generalized advantage estimation

Any estimate Â_t of A^π(s_t, a_t) can stand in for G_t − b. The GAE paper builds a family of them from the TD residual of an approximate value function V:

δ_t = r_t + γV(s_{t+1}) − V(s_t).

If V = V^{π,γ}, then E[δ_t] = A^{π,γ}(s_t, a_t) (eq. 10). Summing k residuals telescopes (eqs. 11–14):

Â_t^{(k)} = Σ_{l=0}^{k−1} γ^l δ_{t+l} = −V(s_t) + r_t + γr_{t+1} + … + γ^{k−1}r_{t+k−1} + γ^k V(s_{t+k}).

Small k leans on V, giving low variance but bias wherever V is wrong. As k → ∞ you get the Monte Carlo return minus a baseline (eq. 15): no bias from V, but high variance. **GAE(γ, λ)** is the exponentially weighted average (1 − λ)(Â^{(1)} + λÂ^{(2)} + λ²Â^{(3)} + …). Collect the coefficient of each δ_{t+l}: it is γ^l(1 − λ)(λ^l + λ^{l+1} + …) = γ^l λ^l, so

Â_t^{GAE(γ,λ)} = Σ_{l≥0} (γλ)^l δ_{t+l}  (eq. 16).

The special cases are λ = 0, which gives δ_t (eq. 17), and λ = 1, which gives Σ_l γ^l r_{t+l} − V(s_t) (eq. 18). The sum obeys the backward recursion Â_t = δ_t + γλ(1 − done_t)Â_{t+1}. That one line is what CleanRL, SB3 and your build implement. γ and λ play different roles (§3): γ < 1 biases the gradient even with a perfect V, while λ < 1 adds bias only where V is inaccurate. That is why the best λ (0.92–0.98 in the paper's cart-pole runs) sits well below the best γ. The value targets are the λ-returns Â_t + V(s_t).

**Termination versus truncation.** The recursion needs two different flags.
- *Terminated* means the episode really ended: the lander crashed, or the response emitted EOS. The next state is worth 0, so δ_t = r_t − V(s_t) and the recursion stops.
- *Truncated* means a time limit cut the episode, and the state you reached still has value. The recursion stops, because the next step belongs to a new episode, but δ_t must bootstrap: δ_t = r_t + γV(s_{t+1}) − V(s_t). Here s_{t+1} is the *true final observation*, not the first observation of the next episode.

Exercise 5 tests both rules, and the build's `--no-bootstrap-truncation` ablation measures what happens if you treat a timeout as a crash.

*Worked example:* r = (0, 0, 1) and V = (0.5, 0.6, 0.7), with the episode terminating at the last step and γ = 1. Then δ = (0.1, 0.1, 0.3). With λ = 0.5, Â = (0.225, 0.25, 0.3). With λ = 1, Â_0 = 1 − 0.5 = 0.5, the Monte Carlo return minus the baseline.

```python
import numpy as np
r = np.array([0.0, 0.0, 1.0]); V = np.array([0.5, 0.6, 0.7]); Vn = np.array([0.6, 0.7, 0.0])
def gae(lam, gamma=1.0):
    d = r + gamma * Vn - V; A = np.zeros(3); run = 0.0
    for t in reversed(range(3)):
        run = d[t] + gamma * lam * run; A[t] = run
    return d, A
d, A = gae(0.5)
assert np.allclose(d, [0.1, 0.1, 0.3]) and np.allclose(A, [0.225, 0.25, 0.3])
assert np.isclose(gae(1.0)[1][0], r.sum() - V[0])                                   # lambda = 1: MC - V
assert np.allclose(A, [sum((0.5) ** l * d[t + l] for l in range(3 - t)) for t in range(3)])  # eq. 16
```

## 7. From trust regions to PPO

**Why not just take big steps?** The policy gradient is a first-order statement: it holds at θ_old. One sampled batch tells you how to improve a little. Taking many SGD steps on L^PG = Ê[log π_θ(a|s)Â] with the same batch "often leads to destructively large policy updates" (PPO §2.1). The data was collected by π_old, and once π_θ moves far from it, the batch no longer describes the new policy's behavior.

**The performance difference lemma** (Kakade and Langford 2002, the first equation of TRPO) makes this exact:

J(π') − J(π) = E_{τ∼π'}[Σ_t γ^t A^π(s_t, a_t)] = Σ_s d^{π'}(s) Σ_a π'(a|s)A^π(s, a).

*Proof.* A^π(s_t, a_t) = E[r_t + γV^π(s_{t+1}) − V^π(s_t)]. Summed with weights γ^t along a trajectory of π', the V terms telescope. What remains is E_{π'}[Σγ^t r_t] − E_{s_0}[V^π(s_0)] = J(π') − J(π).

The right side needs states from the *new* policy, which you don't have. So substitute d^π for d^{π'} and write π'(a|s) = π(a|s) r(a|s), with the ratio r = π'/π. The result is the **surrogate**

L_π(π') = J(π) + Σ_s d^π(s) Σ_a π(a|s) r(a|s) A^π(s, a) = J(π) + E_{π}[r_t A_t],

which is computable from old data, matches J(π') at π' = π, and matches its gradient there too. TRPO's theorem bounds the gap by a constant times the largest KL divergence between π and π' over states, and then maximizes the surrogate subject to a KL constraint (PPO eqs. 3–4).

```python
import numpy as np
rng = np.random.default_rng(0); S, A, g = 5, 3, 0.9
P = rng.dirichlet(np.ones(S), size=(S, A)); R = rng.normal(size=(S, A)); rho = rng.dirichlet(np.ones(S))
def evaluate(pi):
    P_pi = np.einsum("sa,sat->st", pi, P); V = np.linalg.solve(np.eye(S) - g * P_pi, (pi * R).sum(1))
    d = np.linalg.solve((np.eye(S) - g * P_pi).T, rho)          # discounted visitation
    return rho @ V, V, R + g * P @ V, d
pi, pi2 = rng.dirichlet(np.ones(A), size=S), rng.dirichlet(np.ones(A), size=S)
J1, V1, Q1, d1 = evaluate(pi); J2, _, _, d2 = evaluate(pi2)
Adv = Q1 - V1[:, None]
assert np.isclose(J2 - J1, (d2[:, None] * pi2 * Adv).sum())      # performance difference lemma, exact
assert np.isclose(d1.sum(), 1 / (1 - g))
gaps = []
for a in (0.1, 0.3, 1.0):                                         # move from pi toward pi2
    pa = (1 - a) * pi + a * pi2
    Ja = evaluate(pa)[0]
    surrogate = (d1[:, None] * pa * Adv).sum()                    # d^pi instead of d^pa: an approximation
    gaps.append(abs((Ja - J1) - surrogate))
    print(f"step {a:.1f}: true improvement {Ja - J1:+.4f}, surrogate {surrogate:+.4f}")
assert gaps[0] < 1e-3 and gaps[0] < gaps[1] < gaps[2]
assert 0.06 < gaps[0] / 0.1**2 < 0.08                            # second order in the step for small steps
```

On this MDP the gap between true improvement and surrogate is 0.0007 for a 10% step toward π', 0.004 for 30% and 0.015 for the full step. For small steps it grows with the square of the step size (gap/α² stays near 0.07–0.08 for α ≤ 0.1), which is what a first-order approximation promises and why the step has to stay small.

**The clip** (PPO §3). PPO keeps the surrogate but removes the incentive to push the ratio r_t = π_θ(a_t|s_t)/π_old(a_t|s_t) outside [1 − ε, 1 + ε]:

L^CLIP(θ) = Ê_t[min(r_t Â_t, clip(r_t, 1 − ε, 1 + ε)Â_t)]  (eq. 7).

Work through the four cases with ε = 0.2. In each, the gradient of the term with respect to log π equals rÂ where the unclipped branch is active, and 0 where the clipped branch is.

| Â | r | rÂ | clip(r)Â | min | gradient |
|---|---|---|---|---|---|
| +1 | 1.5 | 1.5 | 1.2 | 1.2 (clipped) | 0: already more likely enough, stop pushing |
| +1 | 0.5 | 0.5 | 0.8 | 0.5 | flows: a good action became *less* likely, so undo that |
| −1 | 0.5 | −0.5 | −0.8 | −0.8 (clipped) | 0: already less likely enough |
| −1 | 1.5 | −1.5 | −1.2 | −1.5 | flows: a bad action became more likely, so undo that |

The min makes L^CLIP a *pessimistic* lower bound on the unclipped objective: "we only ignore the change in probability ratio when it would make the objective improve, and we include it when it makes the objective worse" (§3). Rows 2 and 4 are why you cannot drop the min and keep only the clipped term. Exercise 6 has a test for each row.

Two details make or break implementations. First, `logp_old` is data: it must be detached, and it must be the log-probability *stored at rollout time*. If you recompute it at the start of each epoch, the ratio resets to 1 every epoch. The clip then barely binds (`clipfrac` stays at 0.03 or below in D2), and K epochs can move the policy about (1 + ε)^K. Debug drill D2 is that bug: its logged `approx_kl` ends at 0.004, while the measured KL from the rollout policy is 0.40, 22 times the 0.018 that the fixed update reaches. Second, log `clipfrac` (the fraction of samples with |r − 1| > ε) and `approx_kl`. Together they tell you whether the trust region is doing anything.

**The adaptive KL penalty** (§4) is the alternative PPO reports as a baseline. Maximize Ê[r_tÂ_t − βKL[π_old, π_θ]] (eq. 8), measure the KL d after the update, halve β if d < d_targ/1.5, and double it if d > 1.5·d_targ. In the paper's MuJoCo comparison (Table 1), the clip with ε = 0.2 scored 0.82, the best adaptive KL 0.74, and no clip or penalty −0.39.

**KL estimators.** You rarely compute KL[π_old, π_θ] exactly. Over a vocabulary of 150k tokens you don't want to. Instead you estimate it from the sampled actions. Take x ∼ π_old, and let r = π_θ(x)/π_old(x) for PPO's `approx_kl`, or r = π_ref(x)/π(x) for a KL-to-reference penalty. Schulman's note (2020) compares three estimators:
- k1 = −log r is unbiased but noisy, and single samples can be negative;
- k2 = ½(log r)² is biased, with low variance;
- k3 = (r − 1) − log r is unbiased, because E_{x∼π_old}[r] = Σ_x π_θ(x) = 1, and nonnegative, because x − 1 ≥ log x.

So `approx_kl = mean((ratio − 1) − log_ratio)` estimates KL(π_old ‖ π_θ), the direction of PPO's constraint (eq. 4). GRPO uses the same k3 form for its penalty toward π_ref. In float32, compute k3 with `torch.expm1(x) − x`. When |x| ~ 10⁻³, exp(x) − 1 − x loses several percent of its value to cancellation, and at x = 5·10⁻⁴ it loses a third (Exercise 3).

```python
import torch
x = torch.tensor([1e-3, -2e-3], dtype=torch.float32)       # log r for a policy that barely moved
naive, good = torch.exp(x) - 1 - x, torch.expm1(x) - x
exact = x.double() ** 2 / 2 + x.double() ** 3 / 6
assert ((good.double() - exact).abs() / exact).max() < 1e-3
assert ((naive.double() - exact).abs() / exact).max() > 0.02  # catastrophic cancellation
p = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64); q = torch.tensor([0.4, 0.4, 0.2], dtype=torch.float64)
log_r = q.log() - p.log()                                 # samples from p, r = q / p
kl = (p * (p / q).log()).sum()
assert torch.isclose((p * -log_r).sum(), kl) and torch.isclose((p * (log_r.exp() - 1 - log_r)).sum(), kl)
```

**The rest of the PPO loss** (§5, eq. 9) is L^{CLIP+VF+S} = Ê[L^CLIP − c_1 L^VF + c_2 S[π_θ]]:
- *Value loss.* L^VF is a squared error to the λ-return targets. The PPO2/CleanRL variant clips the value change, v_clip = v_old + clip(v − v_old, −ε, ε), and takes the max of the clipped and unclipped squared errors: pessimistic again, like the policy term (Exercise 7). Note that ε is then in *return units*, so the same 0.2 that suits CartPole is tiny for LunarLander with γ = 0.999. SB3 leaves value clipping off by default.
- *Entropy bonus.* c_2·H[π(·|s)] keeps the policy from collapsing to deterministic too early.
- *Advantage normalization.* Subtract the mean and divide by the std of Â in each minibatch. This fixes the scale of the policy gradient and acts as a moving baseline.
- *Gradient clipping* to a norm of 0.5, *Adam* with ε = 10⁻⁵, *orthogonal init* with a small final policy layer (gain 0.01, so the initial policy is near-uniform), and *learning-rate annealing* are the remaining CleanRL/SB3 defaults. Huang et al.'s "37 implementation details of PPO" (ICLR blog track, 2022) catalogs them.

## 8. Common mistakes, and how to spot them

| Mistake | Symptom | Where you train it |
|---|---|---|
| `log_prob(a).sum()` instead of `.sum(-1)` for a Gaussian | the loss is about 0 and the reward drifts: the gradient is (Σ log π)·mean(A) ≈ 0 | D1 |
| `old_logp` recomputed each epoch | `clipfrac` < 0.05 and `approx_kl` < 0.005, yet the policy moves far and learning is erratic | D2 |
| truncation treated as termination | values at timeouts are pulled toward 0; agents that are fine at the time limit look like failures | Ex 5, build ablation |
| the reset observation used as s_{t+1} | V(next episode's start) leaks into the last δ of the old episode | Ex 5, build TODO 3 |
| `logp_old` not detached | gradient flows into the denominator of the ratio and the update is wrong | Ex 6 |
| `max` and `min` swapped in the clip | optimistic objective: the policy runs away | Ex 6 hand cases |
| 0·log 0 with masked logits | `nan` entropy, `nan` gradients | Ex 2 |
| padding included in means or whitening | advantages depend on how much padding the batch had | Ex 6 mask, Ex 10 |
| value targets computed after whitening | the critic regresses to unit-variance numbers and never fits returns | Ex 10 |
| GAE recursion not cut at a done | rewards of the next episode leak backward | Ex 5 |
| Gymnasium 1.x `NEXT_STEP` autoreset with naive storage | one garbage transition per episode end: the step after `done` returns the reset observation with reward 0 | BUILD stretch |

Two statistics catch most of these. `explained_variance` = 1 − Var(R − V)/Var(R) should rise toward 1 as the critic learns. If it sits near 0 or goes negative, look at the value targets. `approx_kl` should stay around 0.01–0.02 per update. Near 0 means the policy isn't moving, or you are measuring the wrong thing (D2). Above 0.1 means steps are too big.

## 9. How this is used in 2026: from policy gradients to token-level RL for language models

**The MDP of a language model.** Put a prompt x in front of the policy π_θ, a language model, and let it sample a response y = (y_0, …, y_{L−1}). Read it as an MDP:
- the **state** s_t = (x, y_{<t}) is the prompt plus the prefix;
- the **action** a_t = y_t is the next token, drawn from a softmax over the vocabulary (§3, with logit masks for illegal tokens);
- the **transition** is deterministic and known: append the token;
- the episode **terminates** at EOS, and is *truncated* if it hits the length limit;
- the **reward** is mostly at the end: a reward model's score, or a verifier's 0/1 for a correct math answer or passing unit tests.

Since log π(y|x) = Σ_t log π(y_t|s_t), everything in §5 applies token by token, and the "trajectory" is the response.

**RLHF-PPO** (InstructGPT; Ouyang et al. 2022, eq. 2) maximizes E[r_φ(x, y) − β log(π_θ(y|x)/π_ref(y|x))]. The log-ratio of the sequence is a sum over tokens, so the penalty splits into a per-token reward:

r_t = −β(log π_θ(y_t|s_t) − log π_ref(y_t|s_t)), plus the score r_φ(x, y) at the last token t = L − 1.

Each per-token term is the k1 estimator of the KL, evaluated at the sampled token. A value head on the LM (or a separate critic model) predicts V(s_t). GAE runs over the valid tokens with γ = 1, typically λ = 0.95, and V = 0 after the last token, because EOS is terminal. The masked, clipped PPO loss of §7 then averages over response tokens only. Exercise 10 implements exactly this, padding and all.

*Worked example:* β = 0.1, per-token log-ratios (0.2, −0.1, 0, 0.3), score 1 and V = (0.4, 0.5, 0.6, 0.8), with γ = λ = 1. The rewards are (−0.02, 0.01, 0, 0.97), the rewards-to-go (0.96, 0.98, 0.97, 0.97) and the advantages (0.56, 0.48, 0.37, 0.17). Every token shares the same end-of-sequence score. Which tokens get the credit is decided by the critic, through the V_t it subtracts.

```python
import numpy as np
beta, lr, score = 0.1, np.array([0.2, -0.1, 0.0, 0.3]), 1.0
V = np.array([0.4, 0.5, 0.6, 0.8])
rew = -beta * lr; rew[-1] += score
rtg = np.cumsum(rew[::-1])[::-1]
assert np.allclose(rew, [-0.02, 0.01, 0.0, 0.97]) and np.allclose(rtg, [0.96, 0.98, 0.97, 0.97])
assert np.allclose(rtg - V, [0.56, 0.48, 0.37, 0.17])
```

**Critic-free methods.** A critic the size of the policy doubles memory and is hard to train on sparse end-of-sequence rewards. GRPO (DeepSeekMath, Shao et al. 2024) drops it. It samples G responses per prompt, scores them, and gives every token of response i the advantage Â_i = (R_i − mean(R))/std(R). That is REINFORCE (§5) with the group mean as a Monte Carlo estimate of V(prompt), plus the PPO clip and a k3 penalty toward π_ref placed in the loss rather than in the reward. A group with scores (1, 0, 0, 1) gives advantages (+1, −1, −1, +1) with the population std. Several follow-ups argue about the normalizers:
- RLOO (Ahmadian et al. 2024) uses the leave-one-out mean, which is unbiased.
- Dr. GRPO (Liu et al. 2025) removes the per-response length division and the std division, which bias the update toward long wrong answers and toward prompts that are nearly always or nearly never solved.
- DAPO (Yu et al. 2025) raises the upper clip to ε_high = 0.28 ("clip-higher"), averages the loss over tokens rather than sequences, and drops groups where all responses agree.
- GSPO (Zheng et al. 2025) takes the ratio at the sequence level, as the length-normalized geometric mean of the token ratios.

Every one of them is a choice about the estimator Â_t, the ratio and the aggregation: exactly the pieces you built this week.

**What changed in 2026.**
- **Critics came back in research while leaving the libraries.** TRL v1.13.0 (10 September 2026) removed `PPOTrainer` and its value-head models, citing near-zero use. In August 2026, BPCO ("Best Practice Critic Optimization", arXiv 2608.23566) argued that a carefully trained critic matches group-based baselines while sampling *one* response per prompt. Its recipe: value predictions bounded to the reward range, Monte Carlo value targets, no advantage normalization, and a **length-adaptive GAE** with λ(L) = 1 − 1/(αL). This is your eq. 16 with λ tied to the response length, so the terminal reward's weight on the first token, about e^{−1/α}, no longer vanishes for long responses.
- **Theory of token-level credit.** PACT (arXiv 2609.26355) shows that critic errors inside GAE can grow as large as the credit signal itself, and changes the order of the critic update to compensate.
- **Systems.** rl-triton (arXiv 2608.17641) writes GAE as a first-order linear recurrence, A_t = δ_t + c_tA_{t+1}, and solves it with an associative scan in O(log T) parallel steps on a GPU. This is the backward loop of Exercise 5, made parallel.

See the README's 🆕 section for sources and verification dates.

---

## Answers

<details><summary>Gate answers</summary>

### Gate answers

1. **Policy gradient with a baseline.** ∇J = E[∇log p_θ(τ)R(τ)] by the log-derivative trick, and the dynamics drop out of ∇log p_θ. Causality (E[∇log π(a_t|s_t)] = 0) removes rewards earned before t, which leaves Σ_t ∇log π(a_t|s_t)G_t. For b(s_t), E[∇log π(a_t|s_t)b(s_t)] = E_{s_t}[b(s_t)Σ_a ∇π(a|s_t)] = E[b·∇1] = 0, so the baseline adds no bias. The variance-optimal scalar baseline is E[g²R]/E[g²].
2. **GAE.** δ_t = r_t + γ(1 − term_t)V(s'_{t+1}) − V(s_t), and Â_t = δ_t + γλ(1 − done_t)Â_{t+1}. λ = 0 gives the one-step TD error (low variance, biased by V). λ = 1 gives the Monte Carlo return minus V (unbiased, high variance). At a truncated step you still bootstrap from V of the true final observation but stop the recursion. At a terminated step you do neither.
3. **The clip.** For Â > 0, L^CLIP rises like rÂ up to r = 1 + ε and is flat after: zero gradient for r > 1 + ε. For Â < 0, it is flat for r < 1 − ε and falls like rÂ for larger r. The min keeps the unclipped term whenever it is *worse*, which makes L^CLIP a lower bound on the surrogate. Moves that hurt are always corrected, and moves that help are capped.
4. **BC versus DAgger.** BC is trained on p_train but evaluated on p_θ. After t steps the two can differ by up to 2(1 − (1 − ε)^t) ≤ 2εt in total variation, and summing over T steps gives O(εT²). DAgger trains on states drawn from the learner's own distribution, labeled by the expert, so the per-step error ε applies where the learner actually is. The no-regret analysis then gives J ≤ J* + uTε_N + O(1).
5. **k3.** E_{x∼q}[p(x)/q(x)] = 1, so E[(r − 1) − log r] = E[−log r] = KL(q‖p): unbiased. And f(r) = r − 1 − log r ≥ 0, with equality only at r = 1, because log r ≤ r − 1. PPO's `approx_kl` samples from π_old and uses r = π_θ/π_old, so it estimates KL(π_old‖π_θ), the direction of the TRPO constraint.
6. **Token-level RL.** The state is prompt + prefix, the action is the next token, the transition is "append", and EOS is terminal. The reward is −β(log π − log π_ref) per token, plus the score at the last valid token. Use γ = 1, GAE over the valid tokens with V = 0 after EOS, and the masked clipped loss. GRPO replaces V with the mean score of G responses to the same prompt, gives every token of response i the same normalized advantage, and moves the KL term from the reward into the loss (as k3).

</details>

<details><summary>Code reading answers (CleanRL ppo.py)</summary>

### Code reading answers

The file is [`cleanrl/ppo.py` at fe8d8a0](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo.py), written against `gymnasium==0.29.1`.

1. **Truncation (lines 205–206, 224–230).** `next_done = np.logical_or(terminations, truncations)` folds both into one flag, and `nextnonterminal = 1 − dones[t+1]` multiplies the bootstrap. So at a time limit the advantage is computed as if the state were worth 0. That biases V downward near the limit. It matters for CartPole-v1, whose episodes are truncated at 500 once the agent is good, and for LunarLander at 1,000. Your `gae` keeps the two flags apart and bootstraps from the true final observation. (The vector env's final observation, which CleanRL would need for this, is in `infos`; CleanRL doesn't use it.)
2. **The index t + 1 (lines 195, 227).** `dones[step]` is stored *before* the step, so it says whether `obs[step]` is the first observation of a new episode, that is, whether the previous step ended an episode. "Step t ended its episode" is therefore `dones[t+1]`, and for the last step it is `next_done`. Off-by-one errors here are common when people port this code.
3. **The policy loss (lines 265–267).** `max(−Â·r, −Â·clip(r))` = −min(Â·r, Â·clip(r)), so the mean is −L^CLIP, ready to minimize. Same function, sign flipped.
4. **The two KL estimates (lines 256–257).** `old_approx_kl = mean(−logratio)` is k1 and `approx_kl = mean((ratio − 1) − logratio)` is k3. Both estimate KL(π_old‖π_θ) from samples of π_old, because `logratio = log π_θ − log π_old`. k3 is never negative, since x − 1 − log x ≥ 0. k1 can be negative on a minibatch even though the KL is not.
5. **Value clipping (lines 271–280).** It reuses `clip_coef = 0.2` as an absolute bound on V − V_old, in return units. With CartPole's returns of up to ~100 (γ = 0.99) that is already tight, and with LunarLander at γ = 0.999 (returns in the hundreds) it barely lets the critic move per update. The max of the clipped and unclipped errors makes it pessimistic, like the policy clip. Also note line 292: with `target_kl` set, the early stop is checked only after a full epoch, using the last minibatch's `approx_kl`.

</details>

<details><summary>System design outline</summary>

### System design outline

**Prompt (45 min):** *Design an RL post-training pipeline that raises a 7B code model's pass@1 on problems with unit tests, on a budget of 64 GPUs for two weeks.*

- **Requirements.** The target metric is pass@1 on a held-out set of contest-style and repo-style tasks, decontaminated against the training data. Constraints: no regression on general chat (an eval suite), latency unchanged at serving time (the same model size), and a fixed compute budget.
- **Data.** Prompts with executable tests. Filter out problems the SFT model solves 0/16 or 16/16 times: they give zero-variance groups and no gradient. Deduplicate, and hold out by problem source. Run the tests in a sandbox (no network, CPU and time limits).
- **Model and algorithm.** Start from the SFT checkpoint and keep a frozen copy as π_ref. Decide between a critic-free method (GRPO/DAPO: G = 8–16 samples per prompt, group-normalized advantage, clip-higher, token-level loss averaging) and a critic (PPO or BPCO-style: one sample per prompt, a value model initialized from the policy, GAE with λ adapted to length). Trade off sample count, which costs inference, against critic memory and stability. The reward is the fraction of tests passed or a 0/1 pass, with a KL penalty β tuned so the KL to π_ref stays within budget.
- **Training system.** Split generation (an inference engine such as vLLM or SGLang) from training (FSDP), and sync weights every step. Optionally run asynchronously, with off-policy correction (truncated importance sampling). Log `clipfrac`, `approx_kl`, KL to ref, entropy, response length and the reward distribution per step.
- **Evaluation.** pass@1 and pass@k on held-out problems at fixed temperatures, the general-capability suite, and length and verbosity trends. Read samples by hand for reward hacking (for example, special-casing the tests).
- **Serving.** The same architecture, so serving doesn't change. Track the cost per solved task, since longer reasoning costs tokens.
- **Cost.** Generation dominates (long samples × G). Estimate tokens per step × steps × the cost per token on the inference engine, then add the training FLOPs (≈ 6 × parameters × tokens). Trimming the group size and dropping zero-variance prompts are the big levers.
- **Risks.** Reward hacking through weak tests (mitigate with hidden tests and mutation tests), entropy collapse (watch entropy, use clip-higher), length blow-up (length penalties, aggregation choice), contamination, and sandbox escape (isolation).

</details>
