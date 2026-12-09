# DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)

**Zhihong Shao et al. (11 authors, DeepSeek-AI, Tsinghua, Peking University), arXiv 2024** · [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) (v3, 27 April 2024; [HTML](https://arxiv.org/html/2402.03300)) · Week [w16](../weeks/w16/README.md) · Exercise: `weeks/w16/exercises.py` #9 (GRPO end to end), #5 (eq. 4's KL estimator and eq. 21's coefficient), #3 and #4 (the group baseline)

> **Why it matters:** this is the paper that introduced GRPO, the value-model-free PPO variant behind DeepSeek-R1 and most open reasoning models since. Its §5.2 also gives a single lens (data source, reward, gradient coefficient) that puts SFT, rejection sampling, DPO, PPO and GRPO in one formula.

## Reading map (~0.75 h)

Section numbers and titles are copied from the paper (v3). Eqs. 1–5 are in the main text; 6–21 are in Appendix A.1. The outcome-supervision advantage in §4.1.2 is unnumbered, so this guide tags it by section.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Abstract, §1 Introduction (1.1 Contributions, 1.2 Summary of Evaluations and Metrics) | Skim | The headline numbers: 51.7% on MATH without tools or voting, 60.9% with 64-sample self-consistency |
| §2 Math Pre-Training, §3 Supervised Fine-Tuning | Skip (or skim §2.1 for data decontamination) | The 120B-token math corpus; Week 12 material |
| §4.1.1 From PPO to GRPO | Read with a pen | Eqs. 1–4 and Fig. 4: PPO with a value model vs GRPO with a group baseline, and the KL estimator |
| §4.1.2 Outcome Supervision RL with GRPO | Read | The group-normalized advantage $\tilde r_i$, shared by every token |
| §4.1.3 Process Supervision RL with GRPO, §4.1.4 Iterative RL with GRPO | Skim | Per-step rewards summed into token advantages; refreshing the reward model with 10% replay |
| §4.2 Training and Evaluating DeepSeekMath-RL | Read | The hyperparameters and Table 5 |
| §5.1 Lessons Learnt in Pre-Training | Skip | |
| §5.2.1 Towards to a Unified Paradigm | Read | Eq. 5 and Table 10: every method as (data source, reward function, gradient coefficient); Figs. 5–6 |
| §5.2.2 Why RL Works? | Read | Fig. 7: RL improves Maj@K but not Pass@K |
| §5.2.3 How to Achieve More Effective RL? | Read | The paper's own research agenda, which DAPO and Dr. GRPO then pursued |
| App. A.1.1–A.1.5 | Skim | Eqs. 6–18: the other methods' gradient coefficients |
| App. A.1.6 GRPO | Read | Eqs. 19–21: GRPO's gradient coefficient, the target of Exercise 5's last test |

## The key idea in plain English

PPO needs a critic: a second network, as big as the policy, that predicts how good each partial answer is. For math, where the only reward is "was the final answer right?", that critic is expensive and hard to train. GRPO throws it away. For each question it samples a group of answers (64 in the paper), grades them, and uses the group's own mean and standard deviation as the baseline: an answer's advantage is how many standard deviations it scored above its siblings. Every token of that answer gets the same advantage. The KL penalty to the reference model moves from the reward into the loss, estimated per token with an unbiased, always-positive estimator. **Analogy:** instead of hiring a coach to predict each student's score before the exam, you grade each student against the others who sat the same exam.

## Key equations

**The GRPO objective (eq. 3):**

$$\mathcal{J}_{GRPO}(\theta)=\mathbb{E}\big[q\sim P(Q),\{o_{i}\}_{i=1}^{G}\sim\pi_{\theta_{old}}(O|q)\big]\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_{i}|}\sum_{t=1}^{|o_{i}|}\Big\{\min\Big[\frac{\pi_{\theta}(o_{i,t}|q,o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}|q,o_{i,<t})}\hat{A}_{i,t},\ \text{clip}\Big(\frac{\pi_{\theta}(o_{i,t}|q,o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}|q,o_{i,<t})},1-\varepsilon,1+\varepsilon\Big)\hat{A}_{i,t}\Big]-\beta\,\mathbb{D}_{KL}\big[\pi_{\theta}\|\pi_{ref}\big]\Big\}\tag{3}$$

where $q$ is a question, $o_i$ the $i$-th of $G$ sampled outputs, $o_{i,t}$ its $t$-th token, $\pi_{\theta_{old}}$ the policy that sampled them, $\pi_{ref}$ the frozen reference (the SFT model), $\varepsilon$ the clip range and $\beta$ the KL coefficient.

**The KL estimator (eq. 4)**, Schulman's $k_3$ with $r = \pi_{ref}/\pi_\theta$:

$$\mathbb{D}_{KL}\big[\pi_{\theta}\|\pi_{ref}\big]=\frac{\pi_{ref}(o_{i,t}|q,o_{i,<t})}{\pi_{\theta}(o_{i,t}|q,o_{i,<t})}-\log\frac{\pi_{ref}(o_{i,t}|q,o_{i,<t})}{\pi_{\theta}(o_{i,t}|q,o_{i,<t})}-1\tag{4}$$

The paper calls it unbiased and "guaranteed to be positive". It is unbiased as a *value*; as a *loss* its gradient is that of $\mathbb D_{KL}[\pi_{ref}\|\pi_\theta]$ (week notes §4.2).

**Outcome-supervision advantage (§4.1.2, unnumbered):**

$$\hat{A}_{i,t}=\tilde{r}_{i}=\frac{r_{i}-\mathrm{mean}(\mathbf{r})}{\mathrm{std}(\mathbf{r})}\tag{§4.1.2}$$

for every token $t$ of $o_i$, where $\mathbf r = \{r_1,\dots,r_G\}$ are the group's rewards.

**The unified paradigm (eq. 5)** and **GRPO's gradient coefficient (eq. 21):**

$$\nabla_{\theta}\mathcal{J}_{\mathcal{A}}(\theta)=\mathbb{E}\big[(q,o)\sim\mathcal{D}\big]\Big(\frac{1}{|o|}\sum_{t=1}^{|o|}GC_{\mathcal{A}}(q,o,t,\pi_{rf})\,\nabla_{\theta}\log\pi_{\theta}(o_{t}|q,o_{<t})\Big)\tag{5}$$

$$GC_{GRPO}(q,o,t,\pi_{\theta_{rm}})=\hat{A}_{i,t}+\beta\Big(\frac{\pi_{ref}(o_{i,t}|o_{i,<t})}{\pi_{\theta}(o_{i,t}|o_{i,<t})}-1\Big)\tag{21}$$

A method is its data source $\mathcal D$ (offline SFT data, or samples from the current policy), its reward function (rule or model) and its gradient coefficient $GC$ (how hard each token is pushed). SFT has $GC = 1$; rejection-sampling fine-tuning has $GC = \mathbb I(o\text{ correct})$ (eq. 10); GRPO has eq. 21.

**Shape walk-through.** One step: $Q$ questions × $G = 64$ outputs × up to 1,024 tokens. Rewards: $(Q, G)$. Advantages: $(Q, G)$, broadcast to $(Q, G, T)$ and masked. Log-probs from three models (policy, old policy, reference): each $(Q\cdot G, T)$.

## What to notice in the results

- **Table 5:** DeepSeekMath-RL 7B reaches 88.2% on GSM8K and 51.7% on MATH with chain-of-thought, up from the Instruct model, using only GSM8K and MATH chain-of-thought questions (about 144K) for RL. Out-of-domain benchmarks improve too.
- **Hyperparameters (§4.2):** policy learning rate 1e-6, KL coefficient 0.04, 64 samples per question, max length 1,024, batch 1,024, and a single update per exploration stage (so the clip is mostly inactive). The clip range $\varepsilon$ is not given.
- **Fig. 5:** on 1.3B Instruct, online RFT beats offline RFT, GRPO beats online RFT, and process supervision beats outcome supervision. Online data and graded (not just filtered) feedback both matter.
- **Fig. 7 (§5.2.2):** RL improves Maj@K but not Pass@K. The paper's reading is that RL makes the output distribution more robust by "boosting the correct response from TopK", not that it adds fundamental capability. Yue et al. (2025) later tested this claim at scale.

## 🏢 Internal pairing

None found for DeepSeekMath alone (searched Broadcast 2026-12-08). A SageMaker reading group on DeepSeek-V3/R1 post-training also covers GRPO from this paper; see the [DeepSeek-R1 guide](deepseek-r1.md#-internal-pairing).

## Since then (as of December 2026)

- **DeepSeek-R1** (January 2025; Nature, September 2025) used GRPO with rule-based rewards at 671B scale and made it the default RLVR algorithm. Guide: [deepseek-r1.md](deepseek-r1.md).
- **Dr. GRPO** (Liu et al., [arXiv:2503.20783](https://arxiv.org/abs/2503.20783), March 2025) showed that eq. 3's $1/|o_i|$ and the std in §4.1.2 bias the optimization (toward longer wrong answers, and toward too-easy or too-hard questions) and removed both; their 7B recipe reaches 43.3% on AIME 2024.
- **DAPO** ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476), March 2025) dropped the KL term and changed the clip, the loss normalization and the batch. Guide: [dapo.md](dapo.md).
- **GSPO** (Qwen, [arXiv:2507.18071](https://arxiv.org/abs/2507.18071), July 2025) argued that eq. 3's token-level importance ratios are ill-posed noise for a sequence-level reward and replaced them with a length-normalized sequence ratio; it stabilized MoE RL and trained the later Qwen3 models.
- **RLOO** (Ahmadian et al., [arXiv:2402.14740](https://arxiv.org/abs/2402.14740), February 2024, concurrent): the leave-one-out baseline that removes the group mean's $(G-1)/G$ shrink (Exercises 3–4).
- **One-example RLVR** (Wang et al., [arXiv:2504.20571](https://arxiv.org/abs/2504.20571), April 2025): RLVR with a single training example lifts Qwen2.5-Math-1.5B on MATH500 from 36.0% to 73.6%, which says a lot of the gain is eliciting what the base model already has.
- **December 2026:** the group-size question is still open. *Critical Batch Size for LLM Policy Optimization* ([arXiv:2612.07110](https://arxiv.org/abs/2612.07110)) argues that more prompts reduce both between-prompt and within-prompt gradient noise, while a larger $G$ reduces only the latter.

## Questions

1. Why does GRPO not need a value model, and what does it pay for that?
2. Eq. 3 puts the KL in the loss; InstructGPT put it in the reward (eq. 2 here). Name one practical difference.
3. With $G = 64$ and binary rewards, what fraction of a question's outputs carry zero advantage when it is solved 64 times out of 64? 63 out of 64?
4. In the unified paradigm, what are the data source, reward function and gradient coefficient of online rejection-sampling fine-tuning, and how does GRPO differ?
5. What does Fig. 7 show, and why does it suggest caution in reading RL gains?

<details><summary>Answers</summary>

1. The group mean (and std) of $G$ sampled answers to the same question is the baseline, so there is no critic to train or store. The price: $G$ samples per question (64 here, so generation dominates the cost), a baseline that is noisy for small $G$ and slightly biased (it includes the response itself), and no per-token credit assignment: every token of an answer gets the same advantage.
2. In the reward it flows through the advantage (and, with a critic, through GAE), so it changes which answers look good; it is usually computed with $k_1$ and detached. In the loss it is a separate gradient term per token, independent of the advantage, so the group normalization doesn't rescale it, and the estimator's *gradient* matters ($k_3$ gives $\nabla\mathbb D_{KL}[\pi_{ref}\|\pi_\theta]$).
3. 64/64: all rewards equal, so all 64 advantages are 0 (the whole question is wasted). 63/64: the mean is 63/64; the 63 correct answers get a small positive advantage and the one wrong answer a large negative one ($-(63/64)/\text{std}$, with std $\approx 0.125$, so about $-7.9$), so none are exactly zero but most of the signal is on one sample.
4. Online RFT: data sampled from the current policy, a rule reward, $GC = \mathbb I(o\text{ correct})$ (reinforce correct answers, ignore wrong ones). GRPO: same data source, a model (or rule) reward, and $GC = \hat A_{i,t} + \beta(\pi_{ref}/\pi_\theta - 1)$, which also pushes wrong answers down and scales by how much better than the group an answer is.
5. RL improves Maj@K (the majority vote over $K$ samples) but not Pass@K (any of $K$ correct). The RL model is more likely to put its top answer on the right one, but it does not solve problems the SFT model could never solve in $K$ tries. Gains at pass@1 can be redistribution of probability, not new capability.

</details>
