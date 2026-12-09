# Proximal Policy Optimization Algorithms

**John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford and Oleg Klimov (OpenAI), arXiv preprint 2017** · [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) · Week [w14](../weeks/w14/README.md) · Exercise: `weeks/w14/exercises.py` #6 (with #3 and #7)

> **Why it matters:** PPO is TRPO's trust region done with a first-order trick: clip the probability ratio and take the pessimistic minimum. That made it simple enough to become the default policy-gradient algorithm for nine years. It is the RL step of InstructGPT-style RLHF, and the template that GRPO, DAPO and GSPO modify.

## Reading map (~1.5 h)

Section numbers and titles are copied from the paper (arXiv v2, 12 pages). Equations are numbered (1)–(12) as in the paper.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Skim | The goal: TRPO's data efficiency and reliability with first-order optimization only |
| §2 Background: Policy Optimization, §2.1 Policy Gradient Methods | Read | Eqs. (1)–(2): the estimator ĝ and the loss L^PG. Note the warning that many steps on L^PG "often leads to destructively large policy updates" |
| §2.2 Trust Region Methods | Read | Eqs. (3)–(5): TRPO's constrained problem and the penalty form. Why a fixed β fails |
| §3 Clipped Surrogate Objective | Read carefully | Eqs. (6)–(7), Fig. 1 (one term of L^CLIP for Â > 0 and Â < 0), Fig. 2 (the surrogates along the update direction) |
| §4 Adaptive KL Penalty Coefficient | Read | Eq. (8) and the halve/double rule for β, the baseline that loses to clipping |
| §5 Algorithm | Read | Eq. (9), the combined loss with value term and entropy bonus. Eqs. (10)–(12): truncated GAE over a length-T segment. Algorithm 1 |
| §6 Experiments, §6.1 Comparison of Surrogate Objectives | Read | Table 1: clipping vs KL penalty vs nothing, on 7 MuJoCo tasks |
| §6.2 Comparison to Other Algorithms in the Continuous Domain | Skim | Fig. 3 |
| §6.3 Showcase in the Continuous Domain: Humanoid Running and Steering | Skip | Videos and Roboschool |
| §6.4 Comparison to Other Algorithms on the Atari Domain | Skim | Table 2: the number of Atari games "won" by PPO, A2C and ACER |
| §7 Conclusion | Skim | |
| A Hyperparameters | Read Table 3 | The MuJoCo 1M-step settings: horizon 2048, Adam 3×10⁻⁴, 10 epochs, minibatch 64, γ = 0.99, λ = 0.95 |
| B Performance on More Atari Games | Skip | |

## The key idea in plain English

A policy gradient tells you which direction improves the policy, but only near the current policy, because the data came from it. TRPO enforces "stay near" with a KL constraint and a second-order solver. PPO enforces it inside the loss. It multiplies each sample's advantage by the probability ratio r = π_θ/π_old and clips that ratio to [1 − ε, 1 + ε]. Then it takes the minimum of the clipped and unclipped terms, so the clip can only remove reasons to move further, never hide a move that made things worse. Think of a dog on an elastic leash that goes slack inside a circle: it can wander freely near you, gets no reward for straining beyond the circle, and is always pulled back if it runs the wrong way. Because the objective is safe to optimize for several epochs, PPO reuses each batch K times with minibatch Adam, which is where its sample efficiency comes from.

## Key equations

$$\hat g = \hat{\mathbb E}_t\big[\nabla_\theta \log \pi_\theta(a_t\mid s_t)\,\hat A_t\big] \tag{1}$$

$$\underset{\theta}{\text{maximize}}\ \hat{\mathbb E}_t\Big[\tfrac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{old}}(a_t\mid s_t)}\hat A_t\Big]\quad\text{s.t.}\quad \hat{\mathbb E}_t\big[\mathrm{KL}[\pi_{\theta_{old}}(\cdot\mid s_t),\pi_\theta(\cdot\mid s_t)]\big]\le\delta \tag{3, 4}$$

$$L^{CPI}(\theta)=\hat{\mathbb E}_t\big[r_t(\theta)\hat A_t\big],\qquad r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{old}}(a_t\mid s_t)} \tag{6}$$

$$L^{CLIP}(\theta)=\hat{\mathbb E}_t\Big[\min\big(r_t(\theta)\hat A_t,\ \mathrm{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\big)\Big] \tag{7}$$

$$L^{KLPEN}(\theta)=\hat{\mathbb E}_t\Big[r_t(\theta)\hat A_t-\beta\,\mathrm{KL}[\pi_{\theta_{old}}(\cdot\mid s_t),\pi_\theta(\cdot\mid s_t)]\Big] \tag{8}$$

$$L_t^{CLIP+VF+S}(\theta)=\hat{\mathbb E}_t\Big[L_t^{CLIP}(\theta)-c_1L_t^{VF}(\theta)+c_2S[\pi_\theta](s_t)\Big],\quad L_t^{VF}=(V_\theta(s_t)-V_t^{targ})^2 \tag{9}$$

$$\hat A_t=\delta_t+(\gamma\lambda)\delta_{t+1}+\dots+(\gamma\lambda)^{T-t-1}\delta_{T-1},\qquad \delta_t=r_t+\gamma V(s_{t+1})-V(s_t) \tag{11, 12}$$

Here:
- Ê_t is the average over the batch of timesteps;
- Â_t is an advantage estimate (GAE, see [gae.md](gae.md));
- ε is the clip parameter (0.2 in the paper's experiments);
- β is the KL penalty coefficient, d_targ its target;
- c_1 and c_2 are the value and entropy coefficients;
- S is the entropy;
- T is the segment length.

One erratum: the printed eqs. (10) and (11) give the last exponent as T − t + 1. Since δ_{T−1} is T − 1 − t steps after δ_t, it should be **T − t − 1**, as written above. Check it yourself: count the terms for t = T − 1.

**Shape walk-through.** N actors each collect T steps. That gives NT samples, each with an observation, an action, log π_old(a|s), V_old(s), Â and a target V^targ. Each of K epochs shuffles the NT samples into minibatches of size M. For every minibatch you recompute log π_θ(a|s) (shape M), take ratio = exp(log π_θ − log π_old) with log π_old **detached** and fixed for all K epochs, and form the per-sample min, also shape M. The minibatch loss is minus its mean plus the value and entropy terms.

## What to notice in the results

- **Table 1** is the paper's ablation. It averages normalized scores over 21 runs (7 MuJoCo tasks × 3 seeds):

  | Setting | Score |
  |---|---|
  | no clipping or penalty | −0.39 (half-cheetah ends worse than random) |
  | clipping, ε = 0.1 / 0.2 / 0.3 | 0.76 / **0.82** / 0.70 |
  | adaptive KL, d_targ = 0.003 / 0.01 / 0.03 | 0.68 / 0.74 / 0.71 |
  | fixed KL, β = 0.3 … 10 | 0.62–0.72 |

  The clip wins, but the margins are modest. The large effect is having *some* trust region at all.
- **Fig. 2** plots the surrogates along the direction of one update. L^CLIP is a lower bound on L^CPI that peaks near KL ≈ 0.02, then falls. That is the picture of "pessimistic".
- **§5, Algorithm 1** shows why PPO is cheap: it only constructs a different loss for the autodiff framework, then runs ordinary minibatch Adam.
- **Table 3:** the MuJoCo hyperparameters (horizon 2048, 10 epochs, minibatch 64, γ = 0.99, λ = 0.95) are still close to the defaults in SB3 and CleanRL.

## 🏢 Internal pairing

[*Reinforcement Learning by Xiang He*](https://broadcast.amazon.com/videos/1706977) 🏢 (Broadcast, about 45 minutes, estimated from the transcript length). It walks from REINFORCE and leave-one-out baselines through advantage actor-critic and TRPO's performance-difference equation to PPO with GAE, then GRPO. The middle third matches §2–§3 of this paper. Watch it after reading §3, as a check on your understanding. No dedicated PPO reading-group recording with a transcript was found (Broadcast searched 2026-12-08).

## Since then (as of December 2026)

- **RLHF.** InstructGPT (Ouyang et al. 2022, [arXiv:2203.02155](https://arxiv.org/abs/2203.02155); guide: [instructgpt.md](instructgpt.md)) used PPO with a per-token KL penalty to the SFT model. That became the classic RLHF pipeline. See notes §9 for the token-level MDP.
- **Critic-free variants.** GRPO (DeepSeekMath, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)) keeps the PPO clip but replaces the critic with a group-mean baseline. DAPO ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)) decouples the clip range (ε_low = 0.2, ε_high = 0.28) to avoid entropy collapse. GSPO ([arXiv:2507.18071](https://arxiv.org/abs/2507.18071)) clips a sequence-level ratio. All three are eq. (7) with a different Â and ratio.
- **Libraries moved on.** TRL v1.13.0 (10 September 2026) removed `PPOTrainer`, `PPOConfig` and its value-head model classes, citing an unmaintained, unused codebase ([release notes](https://github.com/huggingface/trl/releases/tag/v1.13.0)). GRPO-family trainers remain.
- **Critics revisited.** BPCO ([arXiv:2608.23566](https://arxiv.org/abs/2608.23566), August 2026) replaces PPO's ratio clip with DPPO's clip on the change in the sampled token's probability, bounds the critic's predictions to the reward range, and reports matching group-based baselines with one sample per prompt.
- **Smoother clipping.** "OR Else" ([arXiv:2607.18163](https://arxiv.org/abs/2607.18163), July 2026) asks whether a smooth one-sided saturation rule (Output Reset) is a better alternative to the clip's abrupt saturation, in both PPO and GRPO. On Llama-3.2-1B with hh-rlhf, it raised PPO's final reward-model score but not GRPO's, so the evidence is mixed.

## Questions

1. For a sample with Â_t < 0, sketch L^CLIP as a function of r. Where is the gradient zero, and why is the term not clipped for r < 1 − ε?
2. Why does the paper take a minimum of the clipped and unclipped terms instead of simply optimizing clip(r)Â?
3. At θ = θ_old, what are L^CLIP and its gradient? What does that say about the first epoch of PPO?
4. Why does a fixed β in eq. (5)/(8) work poorly, and what does the adaptive rule in §4 do about it?
5. In eq. (11), why does PPO truncate the GAE sum at the segment end T, and what must replace the missing terms?

<details><summary>Answers</summary>

1. For Â < 0 the term is min(rÂ, clip(r)Â). For r < 1 − ε the clipped value (1 − ε)Â is *smaller* (more negative) than rÂ, so the min picks it. It is constant, so the gradient is zero: the bad action is already less likely enough. For r > 1 − ε, the unclipped rÂ is the smaller one, including all r > 1 + ε, so the gradient is Â·∂r/∂θ. A bad action that became more likely is always pushed back.
2. Clipping alone would also flatten the cases where the policy moved the *wrong* way (Â > 0 with r < 1 − ε, or Â < 0 with r > 1 + ε). Those samples would stop contributing exactly when they most need correcting. The min keeps the unclipped term whenever it is worse, which makes L^CLIP a lower bound on L^CPI (§3, "a pessimistic bound").
3. With r = 1 the clip is inactive, so L^CLIP = Ê[Â] and ∇L^CLIP = Ê[∇log π_θ Â], the vanilla policy gradient of eq. (1). The first minibatch step of the first epoch is an ordinary policy-gradient step. The clip only matters once the policy has moved.
4. The right β depends on the problem and changes during training (§2.2): too small allows destructive steps, too large freezes learning. The adaptive rule measures the realized KL d after each update and halves or doubles β to keep d near d_targ, an outer feedback loop on the step size.
5. Each actor collects a fixed-length segment that usually ends mid-episode, so the sum stops at T − 1 and the value function bootstraps the rest. The last δ_{T−1} = r_{T−1} + γV(s_T) − V(s_{T−1}) contains V(s_T). With λ = 1 this is eq. (10), the A3C-style T-step return minus V(s_t). Episode ends inside the segment must stop the sum too (notes §6).

</details>
