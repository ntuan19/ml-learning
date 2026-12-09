# The Llama 3 Herd of Models

**Aaron Grattafiori, Abhimanyu Dubey et al. (Llama Team, AI @ Meta), arXiv 2024** · [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) (v3, 23 November 2024; [HTML](https://arxiv.org/html/2407.21783v3)) · Week [w17](../weeks/w17/README.md) · Exercises: `weeks/w17/exercises.py` #9 (the §4.1.4 DPO loss), #5 and #6 (the §5.1.4 contamination ratio and estimated performance gain)

> **Why it matters:** This is the most complete public account of how a frontier lab built, post-trained and evaluated an open model, from compute-optimal sizing to contamination tables. Its post-training loop (reward model, rejection sampling, SFT, DPO, averaging, six rounds) is the template most 2025–2026 open recipes start from.

## Reading map (~1.75 h)

Section numbers and titles are copied from the paper (arXiv v3). The paper is about 90 pages. This week you read the language-model parts and skip vision and speech. Its equations are unnumbered, so this guide tags them by section, for example (§3.2.1).

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction, §2 General Overview | Skim | The three levers (data, scale, managing complexity) and the pipeline figure |
| §3.1.1 Web Data Curation, §3.1.2 Determining the Data Mix | Skim | Compare with nanochat's ClimbMix choice |
| §3.1.3 Annealing Data | Read | Annealing on small high-quality sets, and using annealing to value a dataset (question 3) |
| §3.2 Model Architecture | Skim | Dense Transformer, GQA, 128K vocabulary |
| §3.2.1 Scaling Laws | Read | The IsoFLOP fit and the two-step downstream forecast (Fig. 2–4); question 1 |
| §3.3 Infrastructure, Scaling, and Efficiency (§3.3.1–3.3.4) | Skip | Week 20 territory; come back for the reliability numbers |
| §3.4.1 Initial Pre-Training, §3.4.2 Long Context Pre-Training, §3.4.3 Annealing | Read | LR annealed to 0 at the end, plus checkpoint (Polyak) averaging |
| §4.1 Modeling (§4.1.1–4.1.6) | Read carefully | The core of this week: chat format, reward model, SFT, DPO changes, averaging, six rounds. Exercise 9 |
| §4.2.1 Preference Data, §4.2.2 SFT Data | Skim | What the six rounds collect |
| §4.2.3 Data Processing and Quality Control | Read | Rule-based cleaning, quality and difficulty scoring, semantic dedup |
| §4.3 Capabilities (§4.3.1–4.3.7) | Skim §4.3.3 and §4.3.5 | Math/reasoning and tool use, the two skills nanochat's SFT targets |
| §5.1.1–5.1.3 | Skim | Benchmarks and robustness |
| §5.1.4 Contamination Analysis, Table 15 | Read carefully | The 8-gram ratio and the estimated performance gain. Exercises 5 and 6 |
| §5.2–5.4 | Skim the tables | Post-trained results, human evaluations, safety |
| §6 Inference | Skim | Pipeline parallelism and FP8 inference |
| §7 Vision, §8 Speech | Skip | Not this week |
| §9 Related Work, §10 Conclusion | Skim | |

## The key idea in plain English

Llama 3 bets on simple methods done at enormous scale and with great care: a dense Transformer rather than a mixture of experts, and DPO rather than PPO. Most of the paper is about *process*. The team sizes the model with scaling laws, anneals on clean data at the end, and then runs the same post-training loop six times. In each round, the best model so far writes candidate answers. A reward model keeps the good ones for SFT, and fresh human preferences drive DPO. Think of a kitchen that refines one recipe over six tastings: every tasting uses the latest dish to decide what to change next. The paper is also unusually honest about measurement. It reports which benchmarks overlap with its pretraining data, and how much that overlap seems to help.

## Key equations

**Compute-optimal tokens (§3.2.1).**

$$N^\star(C) = A\,C^{\alpha},\qquad (\alpha, A) = (0.53, 0.29)\tag{§3.2.1}$$

where $C$ is the training compute in FLOPs and $N^\star$ is the compute-optimal number of training *tokens* (the paper's $N$ is tokens, not parameters). The fit comes from IsoFLOP experiments between $6\times10^{18}$ and $10^{22}$ FLOPs. The paper extrapolates it to $3.8\times10^{25}$ FLOPs and gets "a 402B parameter model on 16.55T tokens". Check: $6 \times 402\text{B} \times 16.55\text{T} = 3.99\times10^{25}$, consistent with $C\approx 6ND$. But plugging the printed constants into the formula gives only $0.29\times(3.8\times10^{25})^{0.53} = 1.05\times10^{13}$ tokens. The exponent is rounded, and $N^\star$ is very sensitive to it: $d\ln N^\star/d\alpha = \ln C \approx 58.9$, so $\alpha = 0.537$ would already give 15.8T. Question 1 asks you to work this out.

**DPO as modified for Llama 3 (§4.1.4).** With chosen response $y_w$, rejected $y_l$, policy $\pi_\theta$ and reference $\pi_{\text{ref}}$ (the SFT model), and with sums over response tokens *excluding formatting tokens* (headers and termination tokens):

$$L = -\log\sigma\!\Big(\beta\big[\log\tfrac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)} - \log\tfrac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)}\big]\Big) \;+\; 0.2\cdot\Big(-\tfrac{1}{|y_w|}\log\pi_\theta(y_w)\Big)\tag{§4.1.4}$$

with $\beta = 0.1$ and learning rate $10^{-5}$. The first term is standard DPO (see [papers/dpo.md](dpo.md)). The second is the NLL regularizer "with a scaling coefficient of 0.2 on the chosen sequences", following Pang et al. (2024), which normalize it by length. The paper gives no formula for it. This guide and Exercise 9 use the per-sequence length-normalized form, over all chosen response tokens.

**Contamination (§5.1.4).** An example $x$ of dataset $D$ is contaminated if

$$r(x) = \frac{\#\{\text{tokens of }x\text{ inside an 8-gram that occurs in the pretraining corpus}\}}{|x|} \;\ge\; \mathcal T_D,\tag{§5.1.4}$$

where $\mathcal T_D$ is chosen per dataset as "the value that shows the maximal significant estimated performance gain across the three model sizes". The estimated performance gain comes from Singh et al. (2024): accuracy on the whole set minus accuracy on its clean part.

**Worked example.** A 10-token example whose first 8 tokens form one 8-gram found in the corpus has $r = 0.8$ (the fraction of matching 8-grams would be only 1/3). If $\mathcal T_D = 0.8$, it counts as contaminated.

## What to notice in the results

- **Fig. 2–4 (§3.2.1).** The IsoFLOP curves flatten near their minima as compute grows, so the team rounded 402B up to 405B with little risk. Fig. 4 is the two-step forecast: compute to normalized NLL (linear), then NLL to ARC-Challenge accuracy (sigmoid). The paper calls it "quite accurate" over four orders of magnitude: it only slightly underestimated the flagship.
- **§3.1.3.** Annealing on the GSM8k and MATH training sets raised the 8B model's validation scores by 24.0% and 6.4%, but did almost nothing for 405B. Then they *left benchmark training sets out* of the real annealing mix.
- **§4.1.4.** The two DPO changes are motivated by observed failures: tail repetition and abrupt termination tokens (masking), and a falling likelihood of chosen responses (NLL).
- **Table 15 (§5.1.4).** Read the percentage and the gain together. HellaSwag (85%, about 14–15 points of gain) and PiQA (55%, about 8 points) look inflated. Natural Questions (52%) shows almost no gain, and QuaC (99%) gains 2.4, 11.0 and 6.4 points across the three sizes, so the estimates are noisy. SQuAD (0%) and MATH (1%) are *not* shown to be clean: the paper says low thresholds flag a lot of contamination there but give no gain, and each row is reported at the gain-maximizing threshold. HumanEval, MBPP, MMLU and MMLU-Pro are absent: even at high thresholds 8-gram overlap flagged so much that no gain estimate was possible.

## 🏢 Internal pairing

*Distributed Training Reading Group Aug 8 - Llama 3.1* ([Broadcast](https://broadcast.amazon.com/videos/1246526), about 35 min estimated from its transcript, needs VPN). An internal reading-group walk-through of this paper, focused on the training infrastructure and recipe. Watch it after the reading map, as a check on §3. (Verified 2026-12-08.)

## Since then (as of December 2026)

- **Open recipes.** Tülu 3 ([papers/tulu3.md](tulu3.md), arXiv [2411.15124](https://arxiv.org/abs/2411.15124)) published a complete open post-training recipe in the same spirit (SFT, then DPO, then RL with verifiable rewards). OLMo 2 ([arXiv 2501.00656](https://arxiv.org/abs/2501.00656), this week's skim card) applies it with a documented mid-training stage and checkpoint soups.
- **Reasoning RL.** DeepSeek-R1 ([arXiv 2501.12948](https://arxiv.org/abs/2501.12948)) showed that RL with verifiable rewards can teach long reasoning. That shifted the post-training budget from DPO toward RL (Week 16), and then toward on-policy distillation of RL experts into one model, as in MiniMax-M4 ([arXiv 2612.11484](https://arxiv.org/abs/2612.11484), December 2026).
- **Better contamination metrics.** Singh et al. ([arXiv 2411.03923](https://arxiv.org/abs/2411.03923)) found that the longest contaminated substring is a better signal than the union of matches used in §5.1.4, and that per-model, per-benchmark thresholds matter. *Benchleaking Is Accelerating* ([arXiv 2611.21315](https://arxiv.org/abs/2611.21315)) proposes scoring leaked examples as wrong.

## Questions

1. Compute $N^\star(3.8\times10^{25})$ from the printed constants. Why doesn't it match 16.55T? How large a change in $\alpha$ closes the gap, and what does that say about extrapolating a power law more than three orders of magnitude past the largest experiment ($10^{22}$ FLOPs)?
2. Llama 3 uses DPO, not PPO (§4.1.4). Give the paper's two reasons, and one reason the 2025–2026 field moved back toward on-policy RL anyway.
3. §3.1.3 uses annealing to *value* a dataset: anneal a half-trained 8B model to zero learning rate on 40B tokens, with 30% weight on the new data. Why is this cheaper and more informative than a scaling-law experiment for each candidate dataset?
4. Derive why a token that appears in both the chosen and the rejected response gets contradictory DPO gradients. Why doesn't the NLL term need the same masking?
5. Table 15 reports 41% contamination for GSM8K but a gain of only 0.0 to 1.3 points. Give two explanations, and a test that would tell them apart.

<details><summary>Answers</summary>

1. $0.29\times(3.8\times10^{25})^{0.53} = 1.05\times10^{13}$, about 10.5T tokens, not 16.55T. $\ln N^\star$ is linear in $\alpha$ with slope $\ln C = 58.9$, so a gap of $\ln(16.55/10.46) = 0.46$ needs $\Delta\alpha \approx 0.008$. Rounding $\alpha$ to two digits can move the answer by more than 1.5×. The published constants are rounded, and the fit is only as good as its exponent. Extrapolating from $10^{22}$ to $3.8\times10^{25}$ FLOPs amplifies any error in $\alpha$ by $\ln C$. The flat IsoFLOP minima are what make the decision robust anyway.
2. The paper found that DPO "required less compute for large-scale models and performed better, especially on instruction following benchmarks like IFEval". Later, reasoning tasks with checkable answers (math, code) made outcome-reward RL with on-policy samples clearly better than off-policy preference fitting (DeepSeek-R1, Week 16). Learning from your own samples fixes your own mistakes.
3. One annealing run of 40B tokens costs a small fraction of training a model from scratch. It measures the data's value *at the end of training*, which is where high-quality data is actually used. A per-dataset scaling-law sweep would need many full runs, and small models may not show the effect at all (compare the 8B and 405B results for GSM8k and MATH).
4. $L = -\log\sigma(m)$ with $m = \beta[\sum_t \ell^w_t - \sum_t \ell^l_t - \text{ref}]$. So $\partial L/\partial\ell^w_t = -\beta\sigma(-m)$ and $\partial L/\partial\ell^l_t = +\beta\sigma(-m)$. A shared end-of-turn token in nearly the same context gets pushed up in one sum and down in the other, and the net update depends on tiny context differences. That instability shows up as tail repetition and abrupt termination. The NLL term only increases the likelihood of the chosen sequence. It has no opposing term, so it creates no conflict, and it helps keep the format.
5. (a) The overlapping 8-grams are generic math phrasing ("how many apples does she have left"), not the problems themselves: that is a false positive. (b) The problems did leak, but the model doesn't benefit at its scale: memorization without gain. To tell them apart, check whether the *answers* (the final numbers and the solution steps) also appear near the matched spans, or use the longest-match criterion of Singh et al. Or retrain a small model with and without the matched documents and compare.

</details>
