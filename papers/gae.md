# High-Dimensional Continuous Control Using Generalized Advantage Estimation

**John Schulman, Philipp Moritz, Sergey Levine, Michael I. Jordan and Pieter Abbeel, ICLR 2016** · [arXiv:1506.02438](https://arxiv.org/abs/1506.02438) · Week [w14](../weeks/w14/README.md) · Exercise: `weeks/w14/exercises.py` #5 (with #1 and #10)

> **Why it matters:** GAE is the advantage estimator inside essentially every actor-critic policy-gradient implementation since 2016: PPO, the SB3 and CleanRL defaults, and the token-level advantages of RLHF-PPO. One parameter λ slides between the low-variance TD error and the unbiased Monte Carlo return, and the whole estimator is one backward recursion.

## Reading map (~1.25 h)

Section numbers and titles are copied from the paper (arXiv v6, the ICLR 2016 version). Equations are numbered (1)–(33) as in the paper.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Skim | The two problems: sample complexity (variance) and stability (step size) |
| §2 Preliminaries | Read | Eq. (1): the six choices of Ψ_t in g = E[Σ Ψ_t ∇log π]. Eqs. (2)–(6): V, Q, A and their γ-discounted versions; γ as a variance-reduction parameter. Definition 1 (γ-just) and Proposition 1 |
| §3 Advantage Function Estimation | Read carefully | Eqs. (9)–(19): δ^V, the k-step estimators, the exponentially weighted average, GAE(γ, 0) and GAE(γ, 1), and the paragraph on how γ and λ trade bias differently |
| §4 Interpretation as Reward Shaping | Read | Eqs. (20)–(25): λ as an extra discount after potential-based shaping with Φ = V; eq. (25) is GAE as the γλ-discounted sum of shaped rewards. The response function (eqs. 26–27) is optional |
| §5 Value Function Estimation | Skim | Eqs. (28)–(30): Monte Carlo regression with a trust region on the value function. PPO later swapped this for plain SGD on the λ-returns |
| §6 Experiments, §6.1 Policy Optimization Algorithm | Skim | TRPO with GAE (eq. 31) and Algorithm 1 |
| §6.2 Experimental Setup (§6.2.1 Architecture, §6.2.2 Task Details) | Skip | |
| §6.3 Experimental Results (§6.3.1 Cart-pole, §6.3.2 3D Bipedal Locomotion, §6.3.3 Other 3D Robot Tasks) | Read the figures | Fig. 2 and Fig. 3: the best results at intermediate γ and λ |
| §7 Discussion | Skim | Open questions, including choosing γ and λ adaptively |
| A Frequently Asked Questions | Read | How this relates to compatible features and why not use a Q-function |
| B Proofs | Skip | Proposition 1 |

## The key idea in plain English

To judge an action you can look one step ahead and trust your value estimate (δ_t = r_t + γV(s_{t+1}) − V(s_t)), or you can wait for the whole episode and add up what actually happened. The first is steady but wrong wherever V is wrong. The second is right on average but very noisy. GAE averages all the k-step lookaheads with weights that decay like λ^k, and the average collapses to a simple discounted sum of TD errors. It is like asking a forecaster for tomorrow's weather, the day after's and so on, trusting the near-term forecasts most, with λ setting how fast that trust fades.

## Key equations

$$g=\mathbb E\Big[\sum_{t=0}^\infty \Psi_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t)\Big] \tag{1}$$

$$\delta_t^V=r_t+\gamma V(s_{t+1})-V(s_t),\qquad \mathbb E_{s_{t+1}}\big[\delta_t^{V^{\pi,\gamma}}\big]=A^{\pi,\gamma}(s_t,a_t) \tag{10}$$

$$\hat A_t^{(k)}=\sum_{l=0}^{k-1}\gamma^l\delta^V_{t+l}=-V(s_t)+r_t+\gamma r_{t+1}+\dots+\gamma^{k-1}r_{t+k-1}+\gamma^kV(s_{t+k}) \tag{14}$$

$$\hat A_t^{GAE(\gamma,\lambda)}=(1-\lambda)\big(\hat A_t^{(1)}+\lambda\hat A_t^{(2)}+\lambda^2\hat A_t^{(3)}+\dots\big)=\sum_{l=0}^\infty(\gamma\lambda)^l\delta^V_{t+l} \tag{16}$$

$$GAE(\gamma,0):\ \hat A_t=\delta_t \tag{17}\qquad GAE(\gamma,1):\ \hat A_t=\sum_{l\ge0}\gamma^l r_{t+l}-V(s_t)\tag{18}$$

$$\tilde r(s,a,s')=r(s,a,s')+\gamma\Phi(s')-\Phi(s) \tag{20}$$

where:
- r_t is the reward;
- V is the approximate value function and V^{π,γ} the true discounted one;
- A^{π,γ} = Q^{π,γ} − V^{π,γ} is the discounted advantage;
- γ is the discount, treated as a variance-reduction parameter (the true objective is undiscounted);
- λ ∈ [0, 1] is the GAE parameter;
- Φ is a shaping potential.

With Φ = V, the shaped reward is exactly δ^V, so GAE is the (γλ)-discounted return of the shaped MDP (§4).

**From the sum to code.** Eq. (16) is a backward recursion: Â_t = δ_t + γλ·Â_{t+1}, with Â_T = 0. With episode boundaries inside a rollout (an addition the paper doesn't need, because it works with whole episodes) it becomes Â_t = δ_t + γλ(1 − done_t)Â_{t+1}. Then δ_t must drop the γV(s_{t+1}) term only when the episode *terminated*, not when a time limit truncated it. Worked example: r = (0, 0, 1), V = (0.5, 0.6, 0.7), termination at the end, γ = 1, λ = 0.5. Then δ = (0.1, 0.1, 0.3) and Â = (0.225, 0.25, 0.3). The notes (§6) run this.

## What to notice in the results

- **§3, the γ versus λ paragraph:** "Taking γ < 1 introduces bias into the policy gradient estimate, regardless of the value function's accuracy. On the other hand, λ < 1 introduces bias only when the value function is inaccurate." Hence the best λ is well below the best γ.
- **Fig. 2 (cart-pole, 21 seeds):** the fastest improvement is at λ ∈ [0.92, 0.98] for γ = 0.99. The text summarizes the best region as γ ∈ [0.96, 0.99] and λ ∈ [0.92, 0.99].
- **Fig. 3 (3D biped, 9 seeds):** again intermediate values, γ ∈ [0.99, 0.995] and λ ∈ [0.96, 0.99]. "No VF", a time-dependent baseline, is far worse: the learned V is what makes λ < 1 pay off.
- **§6.3.2:** 1,000 iterations of 50,000 steps correspond to 5.8 days of real time. That is how expensive on-policy learning was, and why PPO's reuse of each batch for several epochs mattered.

## 🏢 Internal pairing

None dedicated to GAE found (Broadcast and wiki searched 2026-12-08). The PPO part of [*Reinforcement Learning by Xiang He*](https://broadcast.amazon.com/videos/1706977) 🏢 explains GAE as the bias–variance trade-off between the one-step advantage and the full rollout, in a few minutes. Use it as a recap after §3.

## Since then (as of December 2026)

- **PPO (2017)** adopted a truncated GAE over fixed-length segments (eqs. 11–12 of [ppo.md](ppo.md)) and fit V by SGD on the λ-returns. That pairing became the default in CleanRL, SB3 and RLHF-PPO.
- **Length-adaptive λ for language models.** BPCO ([arXiv:2608.23566](https://arxiv.org/abs/2608.23566), August 2026, §3.6), following VAPO ([arXiv:2504.05118](https://arxiv.org/abs/2504.05118)), sets λ_π(L) = 1 − 1/(αL) for a response of length L. With a fixed λ < 1, a 4,000-token response gives the terminal reward weight λ^L ≈ 0 at the first token. With the adaptive λ, the weight stays near e^{−1/α}. BPCO keeps λ = 1 for the critic's targets.
- **Where GAE falls short.** In imperfect-information self-play, the sampled future actions add variance that GAE cannot remove even with an exact critic. VRPO replaces it with an expected-SARSA(λ)-style trace ([arXiv:2605.19235](https://arxiv.org/abs/2605.19235), May 2026).
- **Token-level credit theory.** PACT ([arXiv:2609.26355](https://arxiv.org/abs/2609.26355), September 2026) shows that critic errors in GAE can be as large as the token-level credit itself under sparse outcome rewards, and changes the actor/critic update order to compensate.
- **Kernels.** rl-triton ([arXiv:2608.17641](https://arxiv.org/abs/2608.17641), August 2026) writes GAE, TD(λ), V-trace and Retrace as one first-order linear recurrence. It solves them with an associative scan in O(log T) parallel steps, handling terminated and truncated episodes explicitly.

## Questions

1. Show that Σ_{l≥0}(γλ)^l δ_{t+l} equals (1 − λ)Σ_{k≥1}λ^{k−1}Â_t^{(k)}. Which identity collapses the coefficients?
2. Why is GAE(γ, 1) γ-just for any V, while GAE(γ, 0) is γ-just only if V = V^{π,γ}?
3. The paper treats γ as a variance-reduction parameter for an undiscounted objective. What bias does γ < 1 introduce that λ < 1 does not?
4. Explain §4's reward-shaping view: with Φ = V, what is the shaped reward, and why does the shaping leave the advantage unchanged (eq. 24)?
5. In a rollout of fixed length with a time-limit truncation at step t, what goes into δ_t, and why must the recursion still stop there?

<details><summary>Answers</summary>

1. Expand: (1 − λ)Σ_k λ^{k−1}Σ_{l<k}γ^lδ_{t+l}. The coefficient of γ^lδ_{t+l} is (1 − λ)Σ_{k>l}λ^{k−1} = (1 − λ)λ^l/(1 − λ) = λ^l, by the geometric series Σ_{j≥0}λ^j = 1/(1 − λ). So the sum is Σ_l(γλ)^lδ_{t+l}.
2. GAE(γ, 1) telescopes to Σγ^l r_{t+l} − V(s_t). That is an unbiased estimate of Q^{π,γ} minus a baseline that depends only on s_t, and such a baseline adds no bias (Proposition 1). GAE(γ, 0) = r_t + γV(s_{t+1}) − V(s_t) estimates Q^{π,γ} correctly only if V(s_{t+1}) is the true value.
3. γ < 1 changes the objective itself: it optimizes discounted return, down-weighting delayed effects even with a perfect critic. λ < 1 only changes how the advantage is estimated. With V = V^{π,γ}, every k-step estimator is unbiased for A^{π,γ}, and so is their average.
4. With Φ = V, r̃ = r + γV(s') − V(s) = δ^V. The shaped returns subtract Φ(s_t) (eq. 21), so Q̃ = Q − Φ and Ṽ = V − Φ, and Ã = Q̃ − Ṽ = A (eqs. 22–24). Shaping changes no advantage, so GAE is "discount the shaped rewards by γλ": λ acts as an extra discount on an MDP whose reward is already advantage-like.
5. δ_t = r_t + γV(s'_{t+1}) − V(s_t), where s'_{t+1} is the true final observation, because the state still has value after the time limit. The recursion still stops (done_t = 1) because the next stored step belongs to a new episode. Its TD errors say nothing about the action at t.

</details>
