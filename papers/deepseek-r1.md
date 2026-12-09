# DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning

**DeepSeek-AI (Daya Guo et al., about 200 authors), arXiv 2025; Nature 2025** · [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) (v2, 4 January 2026; [HTML](https://arxiv.org/html/2501.12948)) · [Nature version](https://doi.org/10.1038/s41586-025-09422-z) · Week [w16](../weeks/w16/README.md) · Exercise: `weeks/w16/exercises.py` #1 (the rule reward, eq. 4)

> **Why it matters:** R1-Zero showed that RL with nothing but an answer checker and a format check, applied straight to a base model, produces long chain-of-thought reasoning, self-verification and the "aha moment" without any supervised reasoning data. R1 turned that into a usable model that matched OpenAI's o1 on math, and the open weights started the 2025 wave of reasoning models.

## Reading map (~0.75 h)

Section numbers, titles and equation numbers are copied from **arXiv v2** (January 2026), which was restructured after the Nature publication. v1 (January 2025) is shorter: its §2 "Approach" holds R1-Zero in §2.2 (2.2.1 RL Algorithm, 2.2.2 Reward Modeling, 2.2.3 Training Template, 2.2.4 Performance, Self-evolution Process and Aha Moment), it has only eqs. 1–3, and it reports R1-Zero's AIME 2024 pass@1 as 71.0% rather than v2's 77.9%. Use v2.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Abstract, §1 Introduction | Read | The claim: reasoning can be incentivized by RL alone |
| §2 DeepSeek-R1-Zero, §2.1 Group Relative Policy Optimization | Read | Eqs. 1–3 (GRPO, written with sequence-level ratios) and R1-Zero's hyperparameters |
| §2.2 Reward Design | Read | Eq. 4, the rule reward: accuracy plus format, and why no neural reward model for reasoning |
| §2.3 Incentivize Reasoning Capability in LLMs | Read | The template (Table 1), Fig. 1 (AIME accuracy and response length during training), the aha moment (Table 2) |
| §3 DeepSeek-R1, §3.1 Model-based Rewards | Skim | Eqs. 5–10: helpful, safety and language-consistency rewards for the general stages |
| §3.2 Training Details (3.2.1, 3.2.2) | Skim | The multi-stage pipeline: cold start, reasoning RL, rejection sampling + SFT, all-scenario RL |
| §4 Experiment | Read | Table 3: R1-Zero → Dev1 → Dev2 → Dev3 → R1 |
| §5 Ethics and Safety Statement, §6 Conclusion, Limitation, and Future Work | Skim §6 | Limitations: readability, language mixing, software engineering |
| App. A.3 A Comparison of GRPO and PPO | Read | Why they chose GRPO at this scale |
| App. B.4 Hyper-Parameters, B.5 Reward Hacking | Read B.5 | What went wrong with model-based rewards |
| App. C Self-Evolution of DeepSeek-R1-Zero | Skim | The "wait" counts behind the aha moment (Fig. 9) |
| App. E.4, App. F.1 Distillation v.s. Reinforcement Learning | Read F.1 | Distilling R1 into a 32B beats RL on the 32B (Table 16) |
| App. G.2 Unsuccessful Attempts | Read | Process reward models and MCTS didn't work for them |
| Other appendices | Skip | |

## The key idea in plain English

Take a strong base model (DeepSeek-V3-Base), give it a prompt that asks it to think inside `<think>` tags and answer inside `<answer>` tags, and run GRPO with a reward that only checks two things: is the final answer right, and are the tags there. No examples of good reasoning, no learned reward model. Over 10,400 steps the responses get longer and longer, the model starts re-checking its work and backtracking ("wait, let me re-evaluate"), and AIME accuracy climbs from 15.6% to 77.9%. The raw R1-Zero is hard to read and mixes languages, so the final R1 adds a small cold-start SFT set and further RL and SFT stages. **Analogy:** a student given only an answer key and a rule ("show your work in this box") who, after enough practice exams, teaches themselves to check their own algebra.

## Key equations

**GRPO as written in R1 (eq. 1)**, with a sequence-level ratio, and **its advantage (eq. 3):**

$$\mathcal{J}_{GRPO}(\theta)=\mathbb{E}\big[q\sim P(Q),\{o_{i}\}_{i=1}^{G}\sim\pi_{\theta_{old}}(O|q)\big]\frac{1}{G}\sum_{i=1}^{G}\Big(\min\Big(\frac{\pi_{\theta}(o_{i}|q)}{\pi_{\theta_{old}}(o_{i}|q)}A_{i},\ \text{clip}\Big(\frac{\pi_{\theta}(o_{i}|q)}{\pi_{\theta_{old}}(o_{i}|q)},1-\varepsilon,1+\varepsilon\Big)A_{i}\Big)-\beta\,\mathbb{D}_{KL}\big(\pi_{\theta}\|\pi_{ref}\big)\Big)\tag{1}$$

$$A_{i}=\frac{r_{i}-\mathrm{mean}(\{r_{1},r_{2},\cdots,r_{G}\})}{\mathrm{std}(\{r_{1},r_{2},\cdots,r_{G}\})}\tag{3}$$

Eq. 2 is DeepSeekMath's $k_3$ estimator, written over whole outputs $o_i$. The paper writes the ratio over whole sequences for compactness; in practice the per-token form of [DeepSeekMath](deepseekmath-grpo.md) eq. 3 is what frameworks implement, and that gap is the one [GSPO](https://arxiv.org/abs/2507.18071) later took seriously.

**The rule reward (eq. 4):**

$$Reward_{\text{rule}}=Reward_{\text{acc}}+Reward_{\text{format}}\tag{4}$$

"combined with the same weight". The accuracy reward checks the final answer (a boxed answer for math, test cases for code); the format reward checks the `<think>`/`<answer>` structure. Exercise 1 implements the stricter all-or-nothing variant CS336 A5 uses (the answer counts only if the format holds).

**Hyperparameters of R1-Zero (§2.1):** learning rate 3e-6, KL coefficient 0.001, sampling temperature 1, 16 outputs per question, 32 questions per step (batch 512), max length 32,768 tokens until step 8.2k and 65,536 after, 10,400 steps (1.6 epochs), the reference model replaced every 400 steps, each rollout of 8,192 outputs split into 16 minibatches with one inner epoch. The clip range for R1-Zero is not stated.

## What to notice in the results

- **Fig. 1(a):** R1-Zero's AIME 2024 pass@1 rises from 15.6% to 77.9% during RL, and to 86.7% with self-consistency (cons@16). **Fig. 1(b):** average response length grows steadily, with a jump when the length limit is raised at step 8.2k. Length growth is the paper's evidence of "learning to think longer" (but see Dr. GRPO below for a confound).
- **Table 2 and App. C.2:** the "aha moment", an intermediate checkpoint that stops and re-evaluates mid-solution; v2 ties it to a sudden rise in the frequency of "wait" (Fig. 9(b)).
- **Table 3:** the final R1 reaches AIME 2024 pass@1 79.8 and MATH-500 97.3. Note that Dev1 (after cold-start SFT) *drops* AIME to 59.0 from R1-Zero's 77.9 before later RL brings it back: readability costs accuracy until RL recovers it.
- **App. F.1, Table 16:** zero-RL on Qwen2.5-32B reaches 47.0 on AIME 2024, while distilling R1's outputs into the same base does much better. For small models, distillation from a strong reasoner beats doing RL yourself.
- **§2.2 and App. B.5:** neural reward models were avoided for reasoning because of reward hacking: rule rewards are the reason RLVR scales.

## 🏢 Internal pairing

[Broadcast: *SageMaker Reading Group Feb 21, 2025: DeepSeek V3/R1 (post-training)*](https://broadcast.amazon.com/videos/1443629) 🏢 walks through the V3 post-training section and the R1 paper (R1-Zero, the multi-stage pipeline, GRPO vs PPO, distillation) and discusses the limitations section. Opened 2026-12-08; Broadcast shows no duration.

## Since then (as of December 2026)

- **Nature (September 2025):** the peer-reviewed version, [doi:10.1038/s41586-025-09422-z](https://doi.org/10.1038/s41586-025-09422-z), with the 15.6% → 77.9% AIME curve; arXiv v2 (January 2026) folds in its supplementary material.
- **Does RL really add reasoning?** Yue et al., [arXiv:2504.13837](https://arxiv.org/abs/2504.13837) (April 2025): RLVR models win at small $k$, but base models reach higher pass@k at large $k$, suggesting RL mostly re-weights reasoning the base model already has. **ProRL** ([arXiv:2505.24864](https://arxiv.org/abs/2505.24864), May 2025) is the counterpoint: with KL control and reference resets, prolonged RL beats the base model across pass@k, including on tasks the base fails at any $k$.
- **Dr. GRPO** ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)): part of R1-Zero-style length growth comes from GRPO's per-response normalization, not from better reasoning; and "aha" self-reflection already appears in base models, including DeepSeek-V3-Base.
- **DeepSeek-V3.2** ([arXiv:2512.02556](https://arxiv.org/abs/2512.02556), December 2025) scaled RL further; its Speciale variant reached gold-medal level at IMO and IOI 2025.
- **December 2026:** *What Standard Evaluation Misses in Small-Model RLVR* ([arXiv:2612.04560](https://arxiv.org/abs/2612.04560)) ran 30 Countdown runs on a 1.5B model and found runs of the same method differing by up to 52 points, and 22 of 30 checkpoints solving fewer MATH-500 problems within 64 attempts than the base. Small-scale R1-Zero replications need many seeds and a pass@k curve.

## Questions

1. What are the two components of R1-Zero's reward, and why no neural reward model?
2. R1's eq. 1 writes the ratio over whole outputs, DeepSeekMath's eq. 3 per token. Why does that matter for a 30,000-token response?
3. Why does Fig. 1(b)'s length growth not, by itself, prove that the model "learned to think longer"?
4. Why does R1 add cold-start SFT before RL, and what does Table 3's Dev1 row show?
5. What does App. F.1 suggest you should do if you want a strong 7B reasoning model?

<details><summary>Answers</summary>

1. An accuracy reward (is the final answer right, by rule or test cases) and a format reward (are the thinking and answer tags used), added with equal weight (eq. 4). Neural reward models can be hacked during large-scale RL, retraining them costs resources, and they complicate the pipeline (§2.2, App. B.5).
2. A sequence ratio is a product of 30,000 token ratios: tiny per-token changes compound into a huge or tiny number, so clipping it per sequence either clips almost everything or nothing. Per-token ratios keep each clip local. GSPO's fix is the geometric mean, $(\pi_\theta(o)/\pi_{old}(o))^{1/|o|}$.
3. Length can also grow because of the optimizer: per-response normalization ($1/|o_i|$) penalizes long wrong answers less per token, and truncation at the limit interacts with the reward. Dr. GRPO shows length grows less without that bias at similar accuracy. You need accuracy at matched length, or a length-unbiased objective, to separate the two.
4. R1-Zero's outputs are hard to read and mix languages; a few thousand long chain-of-thought examples give RL a readable starting format. Dev1 drops AIME from 77.9 (R1-Zero) to 59.0: the SFT model is more readable but weaker at reasoning until later RL stages recover it (Dev3 78.1, R1 79.8).
5. Distill: fine-tune the 7B on reasoning traces from a much stronger model. Table 16 shows distillation into Qwen2.5-32B beats zero-RL on the same base (47.0 AIME). RL on the small model afterwards can still help, but it isn't the first lever.

</details>
