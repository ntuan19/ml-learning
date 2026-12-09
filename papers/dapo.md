# DAPO: An Open-Source LLM Reinforcement Learning System at Scale

**Qiying Yu et al. (35 authors, ByteDance Seed, Tsinghua AIR, HKU), arXiv 2025** · [arXiv:2503.14476](https://arxiv.org/abs/2503.14476) (v2, 20 May 2025; [HTML](https://arxiv.org/html/2503.14476)) · Week [w16](../weeks/w16/README.md) · Exercises: `weeks/w16/exercises.py` #6 (clip-higher and the token-level loss, eqs. 8, 10, 12) and #7 (dynamic sampling and overlong shaping, eqs. 11, 13)

> **Why it matters:** DeepSeek-R1 reported results but not a recipe you could reproduce. DAPO published one, with code (on verl) and data, and named the four changes that take naive GRPO from 30 to 50 points on AIME 2024 with a Qwen2.5-32B base. Those changes are now switches in every open RL framework.

## Reading map (~0.75 h)

Section numbers, titles and equation numbers are copied from the paper (v2). Eqs. 10, 11 and 12 are eq. 8 repeated with a different term highlighted.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Abstract, §1 Introduction | Read | Fig. 1: 50 on AIME 2024 in half the steps of DeepSeek-R1-Zero-Qwen-32B |
| §2 Preliminary (2.1 PPO, 2.2 GRPO, 2.3 Removing KL Divergence, 2.4 Rule-based Reward Modeling) | Read 2.3–2.4, skim 2.1–2.2 | Why no KL term; the ±1 reward (eq. 7) |
| §3 DAPO | Read | The objective (eqs. 8–9) and Algorithm 1 |
| §3.1 Raise the Ceiling: Clip-Higher | Read with a pen | Eq. 10, Fig. 2 (entropy collapse and its fix), Fig. 3 |
| §3.2 The More the Merrier: Dynamic Sampling | Read | Eq. 11, Fig. 3(b) (the growing share of all-correct groups), Fig. 6 |
| §3.3 Rebalancing Act: Token-Level Policy Gradient Loss | Read | Eq. 12, Fig. 4 (entropy and length with and without it) |
| §3.4 Hide and Seek: Overlong Reward Shaping | Read | Overlong filtering and eq. 13; Fig. 5 |
| §3.5 Dataset Transformation | Skim | DAPO-Math-17K: answers rewritten as integers so the verifier is exact |
| §4.1 Training Details | Read | The hyperparameters (below) |
| §4.2 Main Results | Read | Table 1, the ablation ladder |
| §4.3 Training Dynamics | Read | Fig. 7: what to log (length, reward, entropy, generation probability) |
| §4.4 Case Study, §5, Appendices | Skim | Emergent reflection (Table 2) |

## The key idea in plain English

Long chain-of-thought RL fails in four specific ways, and each has a targeted fix. The policy's entropy collapses because PPO's upper clip stops rare tokens from growing (fix: a higher upper clip only). As the model improves, more and more groups are all correct, carry zero advantage and waste the batch (fix: keep sampling until every group in the batch has mixed results). Per-response averaging lets long, rambling, wrong answers off lightly (fix: average over all tokens in the group). Answers cut off at the length limit get punished as wrong even when the reasoning was fine (fix: mask them, and add a gentle length penalty near the limit). **Analogy:** a coach's checklist for a team that keeps stalling: let the rookies try new plays, only scrimmage against teams you can sometimes beat, grade every minute played rather than every game, and don't count a game lost just because the clock ran out.

## Key equations

**The DAPO objective (eq. 8), with the ratio and advantage of eq. 9:**

$$\mathcal{J}_{DAPO}(\theta)=\mathbb{E}_{(q,a)\sim\mathcal{D},\{o_i\}_{i=1}^G\sim\pi_{\theta_{old}}(\cdot|q)}\Bigg[\frac{1}{\sum_{i=1}^{G}|o_{i}|}\sum_{i=1}^{G}\sum_{t=1}^{|o_{i}|}\min\Big(r_{i,t}(\theta)\hat{A}_{i,t},\ \text{clip}\big(r_{i,t}(\theta),1-\varepsilon_{low},1+\varepsilon_{high}\big)\hat{A}_{i,t}\Big)\Bigg]\quad\text{s.t.}\quad 0<\Big|\{o_{i}\mid\texttt{is\_equivalent}(a,o_{i})\}\Big|<G\tag{8}$$

$$r_{i,t}(\theta)=\frac{\pi_{\theta}(o_{i,t}|q,o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}|q,o_{i,<t})},\qquad \hat{A}_{i,t}=\frac{R_{i}-\mathrm{mean}(\{R_{i}\}_{i=1}^{G})}{\mathrm{std}(\{R_{i}\}_{i=1}^{G})}\tag{9}$$

where $a$ is the ground-truth answer and `is_equivalent` the verifier. Read eq. 8 three times, once per highlighted part:

- **Clip-higher (eq. 10):** separate $\varepsilon_{low} = 0.2$ and $\varepsilon_{high} = 0.28$. With a positive advantage, a token at probability 0.01 can grow to at most $0.01(1+\varepsilon)$: 0.012 with 0.2, 0.0128 with 0.28. Likely tokens aren't constrained either way.
- **Dynamic sampling (eq. 11):** the "s.t." constraint. Groups with 0 or $G$ correct answers are filtered out and more are sampled until the batch is full.
- **Token-level loss (eq. 12):** the $1/\sum_i|o_i|$ normalizer, instead of GRPO's $\frac1G\sum_i\frac1{|o_i|}$. Every token in the group carries equal weight.

**Rule reward (eq. 7)** and **soft overlong punishment (eq. 13)**, added together:

$$R(\hat{y},y)=\begin{cases}1,&\texttt{is\_equivalent}(\hat{y},y)\\-1,&\text{otherwise}\end{cases}\tag{7}$$

$$R_{length}(y)=\begin{cases}0,&|y|\leq L_{max}-L_{cache}\\\dfrac{(L_{max}-L_{cache})-|y|}{L_{cache}},&L_{max}-L_{cache}<|y|\leq L_{max}\\-1,&L_{max}<|y|\end{cases}\tag{13}$$

**Worked example.** In the paper's setup the hard limit is 20,480 tokens and $L_{cache} = 4{,}096$, so the ramp starts at 16,384. A correct 18,000-token answer scores $1 + (16{,}384 - 18{,}000)/4{,}096 = 1 - 0.395 = 0.605$. A correct 16,000-token answer scores 1. Note that eq. 13 writes $L_{max}$ for the hard limit; §4.1 calls 16,384 the "expected maximum length" and adds the 4,096-token cache to reach 20,480. Exercise 7 uses the hard limit as `max_len`.

**Hyperparameters (§4.1):** verl; AdamW at a constant 1e-6 with 20 rollout steps of linear warm-up; 512 prompts × 16 responses per rollout step; minibatch 512, so 16 gradient updates per rollout step; max generation 20,480 tokens; $\varepsilon_{low} = 0.2$, $\varepsilon_{high} = 0.28$; no KL term. Evaluation: avg@32 at temperature 1.0, top-p 0.7.

## What to notice in the results

- **Table 1 (AIME 2024, avg@32), the ablation ladder:** naive GRPO 30 → + overlong filtering 36 → + clip-higher 38 → + soft overlong punishment 41 → + token-level loss 42 → + dynamic sampling (DAPO) 50. DeepSeek-R1-Zero-Qwen-32B is 47. The steps are cumulative, so each number is the gain *given the earlier fixes*, not alone.
- **Fig. 2:** without clip-higher, the entropy of the actor collapses within a few hundred steps and the AIME curve flattens; with it, entropy stays up.
- **Fig. 3(b) and Fig. 6:** the share of prompts with accuracy 1 keeps growing during training; dynamic sampling costs more generation per step but reaches the same accuracy in fewer steps.
- **Fig. 4:** without the token-level loss, entropy and response length grow unhealthily (long, repetitive outputs).
- **Fig. 7 (§4.3):** the paper's monitoring advice. Response length, reward, entropy and mean generation probability tell you whether a run is healthy before the benchmark does.

## 🏢 Internal pairing

None verified (searched Broadcast for the DeepSeek-R1 reading groups only, 2026-12-08). The [🏢 Nova 2.0 talk](../weeks/w16/README.md#-internal) describes the same dynamic-sampling idea (discarding groups whose 16 generations all fail) in a production RL system.

## Since then (as of December 2026)

- **Dr. GRPO** ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783), March 2025) pushed eq. 12's logic one step further: divide by a constant (the generation budget) rather than by $\sum_i|o_i|$, and drop the std from eq. 9.
- **High-entropy "forking" tokens** (Wang et al., [arXiv:2506.01939](https://arxiv.org/abs/2506.01939), June 2025): updating only the top 20% highest-entropy tokens gives +11.04 on AIME'25 for a Qwen3-32B base, a sharper version of clip-higher's "protect exploration" argument (Exercise 8).
- **CISPO** (MiniMax-M1, [arXiv:2506.13585](https://arxiv.org/abs/2506.13585), June 2025): instead of dropping clipped tokens' gradients, clip the importance-sampling *weight* and keep every token's gradient; MiniMax's December 2026 [Forge V2.0 post](https://huggingface.co/blog/MiniMaxAI/forge-v2) reports running it at 3T parameters, normalized over all tokens in the group as in eq. 12.
- **GSPO** ([arXiv:2507.18071](https://arxiv.org/abs/2507.18071)): sequence-level ratios and clipping; its clip ranges are three orders of magnitude smaller (3e-4 / 4e-4), so DAPO's ε values don't transfer.
- **December 2026:** *CARAT* ([arXiv:2612.05757](https://arxiv.org/abs/2612.05757)) attacks the waste dynamic sampling fixes from the other end, allocating rollouts by generated tokens and within-group contrast $k(n-k)/n$, and reports reaching GRPO's accuracy 2.4–3.0× faster. *Beyond Chance* ([arXiv:2612.11064](https://arxiv.org/abs/2612.11064)) moves samples from zero-gradient prompts to prompts that still carry signal, to cut mid-run forgetting.

## Questions

1. Why raise only $\varepsilon_{high}$, and not $\varepsilon_{low}$ too?
2. A batch has 512 prompts with per-prompt accuracy 0.9 and $G = 16$. About how many groups carry zero advantage? What does dynamic sampling do about it, and what does it cost?
3. Compare the total gradient weight on a 100-token and a 1,000-token wrong answer (same advantage) under GRPO's normalization and under eq. 12.
4. Why does overlong filtering alone already help (Table 1: 30 → 36)?
5. Why does DAPO drop the KL term entirely, and when would you put it back?

<details><summary>Answers</summary>

1. The upper clip limits how fast an unlikely token can become likely, which is what kills exploration; raising it lets rare, useful tokens grow and keeps entropy up. The lower clip limits how fast a token can be pushed *down*; raising $\varepsilon_{low}$ would let the policy drive tokens to near-zero probability in one update, collapsing the sampling space (§3.1).
2. A group is all-correct with probability $0.9^{16} = 0.185$ (all-wrong is negligible, $10^{-16}$), so about 95 of 512 groups are useless. Dynamic sampling over-samples and filters until 512 mixed groups are collected. Cost: more generation per step (and a variable amount), in exchange for every training sample carrying gradient.
3. GRPO: each response's tokens are averaged inside the response, so each answer gets the same total weight $A/G$, spread over 100 or 1,000 tokens. Eq. 12: every token gets $A/\sum_i|o_i|$, so the 1,000-token answer gets ten times the total weight of the 100-token one. Long wrong answers are penalized in proportion to their length, which curbs gibberish and repetition.
4. A truncated answer may have correct reasoning that simply didn't finish; scoring it −1 teaches the model that its reasoning was wrong. That is reward noise. Masking truncated samples out of the loss removes the noise without adding any length incentive.
5. With a verifiable reward there is no learned reward model to over-optimize, and long chain-of-thought training needs the policy to move far from the initial model; a KL leash slows that (§2.3). Put it back when the reward is learned or hackable (RLHF, LLM judges), when you must preserve general capabilities, or when the run is unstable.

</details>
