# Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO)

**Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn, NeurIPS 2023** · [arXiv:2305.18290](https://arxiv.org/abs/2305.18290) (v3, July 2024; [HTML](https://arxiv.org/html/2305.18290v3)) · Week [w15](../weeks/w15/README.md) · Exercise: `weeks/w15/exercises.py` #8 (the loss), #9 (the optimal policy) and #10 (DPO recovers it)

> **Why it matters:** DPO showed that the reward model and the RL loop of RLHF can be replaced by one supervised loss on preference pairs, with the same optimum. It turned preference tuning from a four-model distributed-systems project into something you can run on one GPU, and most open models since 2024 have been trained with it or a close variant.

## Reading map (~1.25 h)

Section numbers and titles are copied from the paper (v3). Equations are numbered (1)–(22); (1)–(7) are the main line, (11)–(22) are in Appendix A. The gradient in §4 is unnumbered, so this guide tags it by section.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Abstract, §1 Introduction | Read | The claim, and Fig. 1 (RLHF vs DPO pipelines) |
| §2 Related Work | Skip | |
| §3 Preliminaries | Read | SFT, reward modeling with Bradley–Terry (eqs. 1–2), the RL objective (eq. 3): the RLHF you met in InstructGPT, in clean notation |
| §4 Direct Preference Optimization | Read with a pen | Eqs. 4–7, the gradient and its weighting, and the "DPO outline" (where $\pi_{\text{ref}}$ comes from) |
| §5.1 Your Language Model Is Secretly a Reward Model | Read | Reward equivalence classes, Lemmas 1–2 and Theorem 1 (eqs. 8–9): every reward class has a representative of the form $\beta\log(\pi/\pi_{\text{ref}})$ |
| §5.2 Instability of Actor-Critic Algorithms | Skim | Eq. 10: why PPO needs a value baseline for the normalizer that DPO cancels |
| §6.1 How well can DPO optimize the RLHF objective? | Read | Fig. 2 left: the reward–KL frontier on IMDb |
| §6.2 Can DPO scale to real preference datasets? | Read | Fig. 2 right (TL;DR) and Fig. 3 (Anthropic HH) |
| §6.3 Generalization to a new input distribution, §6.4 Validating GPT-4 judgments with human judgments | Skim | Table 1 (CNN/DailyMail); how much to trust GPT-4 as a judge |
| §7 Discussion | Read | The open questions the field then worked on |
| App. A.1 Deriving the Optimum of the KL-Constrained Reward Maximization Objective | Read | Eqs. 11–15: the derivation in notes §6.1 |
| App. A.2 (Bradley–Terry), A.3 (Plackett–Luce), A.4 (the gradient) | Read A.2 and A.4, skim A.3 | Eqs. 16–22 |
| App. A.5–A.6 Proofs | Skip on first reading | |
| App. B DPO Implementation Details and Hyperparameters | Read | The ten-line PyTorch loss, β = 0.1, batch 64, RMSprop at 1e-6 |
| App. C–D | Skip | Baselines and extra results |

## The key idea in plain English

RLHF maximizes reward minus $\beta$ times the KL to a reference policy. That problem has a closed-form answer: the reference reweighted by $e^{r/\beta}$ and renormalized. Read backwards, the formula says any policy defines a reward, $\beta\log(\pi/\pi_{\text{ref}})$ plus a term that depends only on the prompt. Put that reward into the Bradley–Terry likelihood of the human comparisons. The prompt-only term cancels between the two responses, and what's left is a logistic loss on the difference of two log-ratios, which you can minimize directly over the policy's parameters. No reward model, no sampling, no value function. **Analogy:** instead of hiring a critic and then teaching the chef to please the critic, you grade the chef directly on the critic's old scorecards, and you can read the critic's opinion off the chef whenever you want.

## Key equations

**Bradley–Terry preferences (eq. 1)** and the **reward-model loss (eq. 2):**

$$p^*(y_1 \succ y_2 \mid x) = \frac{\exp(r^*(x, y_1))}{\exp(r^*(x, y_1)) + \exp(r^*(x, y_2))}\tag{1}$$

$$\mathcal{L}_R(r_\phi, \mathcal{D}) = -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\big[\log\sigma(r_\phi(x, y_w) - r_\phi(x, y_l))\big]\tag{2}$$

**The RL objective (eq. 3)**, with $\pi_\theta$ the policy, $\pi_{\text{ref}}$ the frozen reference (usually the SFT model) and $\beta$ the KL strength:

$$\max_{\pi_\theta}\;\mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(y\mid x)}\big[r_\phi(x, y)\big] - \beta\,\mathbb{D}_{\text{KL}}\big[\pi_\theta(y\mid x)\,\|\,\pi_{\text{ref}}(y\mid x)\big]\tag{3}$$

**Its optimum (eq. 4)** and the **reparameterization (eq. 5)**, where $Z(x) = \sum_y \pi_{\text{ref}}(y\mid x)\exp(r(x, y)/\beta)$ is the partition function:

$$\pi_r(y\mid x) = \frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\exp\Big(\frac{1}{\beta}r(x, y)\Big)\tag{4}$$

$$r(x, y) = \beta\log\frac{\pi_r(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta\log Z(x)\tag{5}$$

**Preferences in terms of the optimal policy (eq. 6)**: substituting eq. 5 into eq. 1, $Z(x)$ cancels:

$$p^*(y_1 \succ y_2 \mid x) = \frac{1}{1 + \exp\Big(\beta\log\frac{\pi^*(y_2\mid x)}{\pi_{\text{ref}}(y_2\mid x)} - \beta\log\frac{\pi^*(y_1\mid x)}{\pi_{\text{ref}}(y_1\mid x)}\Big)}\tag{6}$$

**The DPO loss (eq. 7):**

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big)\Big]\tag{7}$$

**The gradient (§4; App. A.4, eqs. 21–22)**, with the implicit reward $\hat r_\theta(x, y) = \beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$:

$$\nabla_\theta\mathcal{L}_{\text{DPO}} = -\beta\,\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\Big[\sigma\big(\hat r_\theta(x, y_l) - \hat r_\theta(x, y_w)\big)\big(\nabla_\theta\log\pi(y_w\mid x) - \nabla_\theta\log\pi(y_l\mid x)\big)\Big]\tag{§4}$$

**Shape walk-through.** A batch of $B$ pairs needs four `(B,)` vectors of *summed* response log-probs: policy and reference, chosen and rejected (Exercise 2 computes them from `(B, T, V)` logits). The loss is `-logsigmoid(beta * ((pc - pr) - (rc - rr)))`, shape `(B,)`, averaged. At initialization the policy equals the reference, so every loss is $\log 2 \approx 0.693$ and every implicit reward is 0.

## What to notice in the results

- **Fig. 2 left (IMDb, §6.1):** with a ground-truth sentiment reward, DPO's reward–KL frontier dominates PPO's, even PPO given the true reward. That is the cleanest test of "same objective, better optimizer".
- **Fig. 2 right (TL;DR, §6.2):** with GPT-4 judging against the reference summaries, DPO's best win rate is about 61% at temperature 0 versus PPO's 57%, and DPO is much less sensitive to the sampling temperature. In §6.4 humans preferred DPO samples (temperature 0.25) to PPO samples (temperature 0) 58% of the time.
- **Fig. 3 (Anthropic HH):** DPO is the only computationally efficient method that improves over the preferred completions in the test set.
- **Table 1 (§6.3):** on out-of-distribution CNN/DailyMail articles, DPO beats PPO (win rate against reference summaries 0.36 vs 0.26 at temperature 0).
- **What it doesn't show:** a large-scale comparison with a well-tuned PPO on a broad chat distribution, or how much of a judged win is length. Both became the next two years of follow-up work.

## 🏢 Internal pairing

- [Broadcast: *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*](https://broadcast.amazon.com/videos/1066631) 🏢: a reading-group walkthrough of the paper, from the RLHF objective through the derivation to the experiments. About 46 min, estimated from the transcript (Broadcast shows no duration).
- [Broadcast: *Direct Preference Optimization*](https://broadcast.amazon.com/videos/955261) 🏢: a shorter talk on the same paper, about 33 min (estimated from the transcript).

## Since then (as of December 2026)

- **Fixes for the loss.** IPO ([Azar et al. 2023](https://arxiv.org/abs/2310.12036)) points out that with deterministic preferences the DPO optimum pushes $\pi(y_l) \to 0$ whatever $\beta$ is, and replaces the log-sigmoid with a squared loss toward a finite margin. Conservative DPO ([Mitchell's note](https://ericmitchell.ai/cdpo.pdf)) adds label smoothing. SimPO ([Meng et al. 2024](https://arxiv.org/abs/2405.14734)) drops the reference and averages log-probs per token. Exercise 8 implements DPO, IPO and cDPO.
- **The implicit RM isn't a free explicit RM.** Huang et al. ([N+ details, 2024](https://arxiv.org/abs/2403.17031), Detail 19) trained DPO and an explicit RM with matched settings and found lower validation preference accuracy for DPO's implicit reward across 3 model sizes and 4 seeds.
- **DPO is a standard stage of open recipes.** Tülu 3 ([Lambert et al. 2024](https://arxiv.org/abs/2411.15124)) runs SFT, then DPO, then RL with verifiable rewards.
- **Memory got cheaper.** TRL [v1.15.0](https://github.com/huggingface/trl/releases/tag/v1.15.0) (October 2026) fused the LM head and the loss in its DPO trainer, cutting peak memory at 8,192 tokens from 48.97 to 12.00 GiB on gemma-3-1b; the logits tensor, not the weights, is what DPO runs out of memory on.
- **Small DPO runs can do nothing.** A December 2026 ablation on Llama-3.2-3B with 500 pairs ([Sani](https://arxiv.org/abs/2612.03912)) ended with the DPO loss within 0.009 nats of $\log 2$ and reward accuracy 0.46–0.62, so the "no change on GSM8K" result can't separate "no signal" from "nothing learned". Log the loss and implicit-reward accuracy and check that they moved.
- **DPO as a voting rule.** [Holliday et al. (November 2026)](https://arxiv.org/abs/2611.39371) treat DPO and Nash learning from human feedback (NLHF) as probabilistic voting rules: DPO is monotonic for every $\beta$, while NLHF is monotonic only when its KL parameter is above a bound.

## Questions

1. Derive eq. 4 from eq. 3 in three lines. What is the optimal value of the objective?
2. Why can't you use eq. 4 directly to compute $\pi^*$ for a language model, and how does DPO avoid needing $Z(x)$?
3. What is the DPO loss at initialization, and why? What does the gradient weight $\sigma(\hat r_l - \hat r_w)$ do, and what happens without it?
4. If every comparison in your data is deterministic ($y_w$ always beats $y_l$), what does DPO's optimum look like? How do IPO and cDPO change it?
5. DPO needs no reward model. Name two reasons you might still train one.

<details><summary>Answers</summary>

1. $J(\pi) = \sum_y\pi r - \beta\sum_y\pi\log\frac{\pi}{\pi_{\text{ref}}} = -\beta\sum_y\pi\log\frac{\pi}{\pi_{\text{ref}}e^{r/\beta}} = -\beta\,\mathrm{KL}(\pi\|\pi^*) + \beta\log Z$, with $\pi^* = \pi_{\text{ref}}e^{r/\beta}/Z$. KL is minimized (at 0) only by $\pi = \pi^*$, and the optimal value is $\beta\log Z(x)$ (App. A.1, eqs. 11–15).
2. $Z(x)$ sums over every possible response, an astronomically large set, so you can't normalize. DPO uses eq. 5 only inside a *difference* of two rewards for the same prompt, where $\beta\log Z(x)$ cancels (eq. 6), and it parameterizes $\pi$ directly, so normalization is automatic.
3. $\log 2$: the policy equals the reference, so both log-ratios are 0, $h = 0$ and $-\log\sigma(0) = \log 2$. The weight is the implicit RM's probability of ordering the pair wrongly: badly ranked pairs get large updates, well-ranked ones small updates. The paper reports that the unweighted version (raise $y_w$, lower $y_l$ uniformly) makes the model degenerate.
4. The likelihood keeps increasing as $\hat r_w - \hat r_l \to \infty$, so the optimum sends $\pi(y_l)\to 0$, and $\beta$ doesn't prevent it: the KL regularization isn't enforced on finite data. IPO regresses the log-ratio margin $h$ to $1/(2\beta)$ with a squared loss; cDPO assumes a flip rate $\varepsilon$, which puts the optimum at $\beta h = \log\frac{1-\varepsilon}{\varepsilon}$.
5. (a) Evaluation and reranking: an explicit RM scores new samples (best-of-N, rejection sampling, monitoring), while DPO's implicit reward needs the reference model and scores only through log-ratios. (b) On-policy data: labeling fresh samples from the current policy (iterative DPO or PPO/GRPO) needs a labeler, and an RM is a cheap one. N+ Detail 19 also found explicit RMs more accurate on held-out preferences.

</details>
