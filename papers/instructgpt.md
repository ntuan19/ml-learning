# Training language models to follow instructions with human feedback (InstructGPT)

**Long Ouyang, Jeff Wu, Xu Jiang et al. (OpenAI), NeurIPS 2022** · [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) (v1, March 2022; [HTML](https://ar5iv.labs.arxiv.org/html/2203.02155)) · Week [w15](../weeks/w15/README.md) · Exercise: `weeks/w15/exercises.py` #1 (and #4, #6, #7 for the PPO side)

> **Why it matters:** This is the paper that made RLHF the standard way to turn a pretrained model into an assistant: SFT, then a reward model trained on human rankings, then PPO against that reward with a KL leash. Its 1.3B model was preferred to the 175B GPT-3, and every post-training pipeline since, including DPO, is defined relative to it.

## Reading map (~1 h)

Section numbers and titles are copied from the paper. It numbers only two equations, (1) and (2), both in §3.5.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Abstract, §1 Introduction | Read | The headline results and the list of main findings, including the "alignment tax" |
| Fig. 2 | Study | The three steps (SFT, RM, PPO) in one diagram |
| §2 Related work | Skip | |
| §3.1 High-level methodology | Read | Steps 1–3, and the note that steps 2 and 3 can be iterated |
| §3.2 Dataset | Skim | 13k SFT, 33k RM and 31k PPO training prompts, mostly from API users |
| §3.3 Tasks, §3.4 Human data collection | Skim | Labelers, and the inter-annotator agreement that caps RM accuracy |
| §3.5 Models | Read carefully | SFT; the RM and eq. 1 (all $\binom{K}{2}$ comparisons of a prompt in one batch element, and why); RL with the per-token KL penalty and eq. 2 (PPO-ptx) |
| §3.6 Evaluation | Skim | Win rate against the 175B SFT model, labeler metadata, public NLP datasets |
| §4.1 Results on the API distribution | Read | Fig. 1 and Fig. 3: preference by model size; Fig. 4: metadata |
| §4.2 Results on public NLP datasets | Skim | Truthfulness, toxicity, and the regressions that PPO-ptx reduces |
| §4.3 Qualitative results | Skim | |
| §5.1–5.5 Discussion | Read §5.2 and §5.3, skim the rest | Who the model is aligned to, and the limitations |
| App. C.2 Details of RM training, C.4 Details of RLHF training | Read | The hyperparameters you'll reuse: one RM epoch, β = 0.02, clip 0.2, no discount in GAE, value function initialized from the RM |
| App. E.2 RM generalization, E.7 Optimal KL reward coefficient | Read | Held-out labeler accuracy; the KL coefficient sweep |

## The key idea in plain English

Labelers can't easily write the perfect answer, but they can rank several answers. Train a reward model to predict those rankings, then use reinforcement learning to make the language model produce answers that the reward model scores highly. Add a penalty for drifting away from the supervised model, because the reward model has only seen answers like the supervised model's and is easy to fool outside that range. Optionally mix in ordinary language-modeling gradients on pretraining data, so the model doesn't forget skills that the labelers never tested. **Analogy:** an apprentice chef (the SFT model) cooks; a food critic (the RM) learned from diners' rankings; the chef improves by cooking for the critic, on a leash (the KL term) that keeps the dishes close enough to the old menu for the critic's opinion to mean something.

## Key equations

**Reward-model loss (eq. 1).** For a prompt $x$ with $K$ ranked responses, every pair $(y_w, y_l)$ with $y_w$ ranked higher contributes:

$$\text{loss}(\theta) = -\frac{1}{\binom{K}{2}}\,\mathbb{E}_{(x, y_w, y_l)\sim D}\Big[\log\sigma\big(r_\theta(x, y_w) - r_\theta(x, y_l)\big)\Big]\tag{1}$$

where $r_\theta(x, y)$ is the scalar output of the reward model (the SFT architecture with the unembedding layer replaced by a scalar head), $\sigma$ is the logistic function, and $D$ is the comparison dataset. $K$ ranges from 4 to 9, so a prompt gives 6 to 36 pairs. Because the loss depends only on reward differences, the RM is shifted after training so that labeler demonstrations score 0 on average.

**RL objective (eq. 2).**

$$\text{objective}(\phi) = \mathbb{E}_{(x,y)\sim D_{\pi_\phi^{\text{RL}}}}\Big[r_\theta(x, y) - \beta\log\big(\pi_\phi^{\text{RL}}(y\mid x)/\pi^{\text{SFT}}(y\mid x)\big)\Big] + \gamma\,\mathbb{E}_{x\sim D_{\text{pretrain}}}\big[\log\pi_\phi^{\text{RL}}(x)\big]\tag{2}$$

where $\pi_\phi^{\text{RL}}$ is the policy being trained, $\pi^{\text{SFT}}$ the frozen supervised model, $\beta$ the KL coefficient (0.02 in App. C.4), and $\gamma$ the pretraining-mix coefficient ($\gamma = 0$ is "PPO", $\gamma > 0$ is "PPO-ptx"). The KL term is applied per token (§3.5), which is how notes §4 turns it into per-token rewards.

**Shape walk-through.** A batch of 512 rollouts (App. C.4) gives a response tensor `(512, T)`. The RM returns one number per row, read at the final token; the reference returns `(512, T)` log-probs; the per-token reward is `(512, T)` with the RM score added at each row's last token; GAE gives `(512, T)` advantages.

## What to notice in the results

- **Fig. 1 / §4.1:** outputs of the 1.3B PPO-ptx model are preferred to the 175B GPT-3's, and the 175B InstructGPT is preferred to the 175B GPT-3 85 ± 3% of the time (71 ± 4% against few-shot GPT-3). Alignment beat 100× scale on this distribution.
- **§3.4 and App. E.2:** training labelers agree with each other 72.6 ± 1.5% of the time; RMs predict held-out labeler groups at 69.6 ± 0.9% versus 72.4 ± 0.4% on their own groups. RM accuracy near 70% is the ceiling, not a failure.
- **§4.2:** PPO alone causes regressions on SQuAD, DROP, HellaSwag and WMT translation (the "alignment tax"); the pretraining mix in eq. 2 reduces them without hurting labeler preference.
- **App. E.7:** both a KL coefficient of 0 and one of 2 do badly; the best is about 0.01–0.02.

## 🏢 Internal pairing

- [Broadcast: *RAM reading group: InstructGPT and RL for NLP*](https://broadcast.amazon.com/videos/753238) 🏢: a reading-group session that walks through the InstructGPT pipeline and connects it to RL methods for NLP (RL4LMs, NLPO). About 45 min, estimated from the transcript (Broadcast shows no duration).
- [Broadcast: *Instruct GPT paper reading*](https://broadcast.amazon.com/videos/724414) 🏢: a second reading-group walkthrough of the same paper, about 46 min (estimated from the transcript).

## Since then (as of December 2026)

- **DPO** (Rafailov et al. 2023, [guide](dpo.md)) showed that steps 2 and 3 can be replaced by one classification loss with the same optimum, and became the default open recipe.
- **Reproductions spelled out the details.** Huang et al., [*The N+ Implementation Details of RLHF with PPO*](https://arxiv.org/abs/2403.17031) (2024), reproduce the TL;DR summarization results with Pythia models and list 25 details that matter (reward at EOS, dropout off, reward and advantage whitening). See the README's skim card.
- **Over-optimization was measured.** Gao et al., [*Scaling Laws for Reward Model Overoptimization*](https://arxiv.org/abs/2210.10760) (2022), used a gold RM in place of humans and showed the gold score rising and then falling as the policy optimizes the proxy RM, which is the reason for eq. 2's KL term.
- **Open pipelines moved to SFT → DPO → RL with verifiable rewards.** Tülu 3 ([Lambert et al. 2024](https://arxiv.org/abs/2411.15124)) is the reference recipe; Week 16 covers the RL part (GRPO), which drops the value model.
- **PPO with a learned value model is now niche in libraries.** Hugging Face TRL removed `PPOTrainer` and its value-head models in [v1.13.0](https://github.com/huggingface/trl/releases/tag/v1.13.0) (September 2026); frameworks such as [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) still implement it.
- **Reward models grew up.** Skywork-Reward-V2 ([Liu et al. 2025](https://arxiv.org/abs/2507.01352)) is still a Bradley–Terry model like eq. 1, trained on 26 million curated pairs; this week's build uses its 1.7B version as the judge.

## Questions

1. Why does InstructGPT put all $\binom{K}{2}$ comparisons from one prompt into one batch element instead of shuffling them as independent examples?
2. The RM loss is invariant to adding a constant to every reward. What does the paper do about that, and why does it matter before RL?
3. Where in eq. 2 does the KL penalty act, sequence or token, and what would happen with $\beta = 0$?
4. What is the "alignment tax", and how does PPO-ptx reduce it?
5. Labelers agree with each other about 73% of the time. What does that imply for the reward-model accuracy you should expect, and for this week's build target?

<details><summary>Answers</summary>

1. With $K = 9$ each response appears in $K - 1 = 8$ pairs. Shuffled as separate examples, one epoch shows each response eight times in correlated pairs, and the RM overfit within a single pass (§3.5, footnote 3). One batch element per prompt also needs only $K$ forward passes instead of $2\binom{K}{2}$.
2. It adds a bias so that the labeler demonstrations score 0 on average (§3.5). The RL reward's absolute level then means something: the value function, initialized from the RM, starts near the right scale, and the KL penalty and the reward are compared in consistent units.
3. The KL is a sequence-level log-ratio applied as a per-token penalty: each sampled token gets $-\beta\log(\pi^{\text{RL}}/\pi^{\text{SFT}})$, and the RM score arrives at the end. With $\beta = 0$, nothing stops the policy from moving where the RM is wrong; App. E.7 shows a coefficient of 0 performs poorly.
4. PPO on the API distribution lowers performance on public benchmarks such as SQuAD, DROP, HellaSwag and WMT. Adding $\gamma\,\mathbb{E}[\log\pi(x)]$ on pretraining data keeps those language-modeling skills, and labelers' preference scores don't drop.
5. An RM can't be expected to agree with a held-out labeler much more often than labelers agree with each other: the RMs reach 69.6–72.4% on InstructGPT's data. UltraFeedback's labels come from a model, so this week's RM can reach about 0.7–0.73 at 0.5B (the calibration run), and 0.68 is a realistic bar rather than a low one.

</details>
