# Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena

**Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang et al. (13 authors), NeurIPS 2023 Datasets and Benchmarks Track** · [arXiv:2306.05685](https://arxiv.org/abs/2306.05685) (v4, 24 December 2023) · Week [w22](../weeks/w22/README.md) · Exercise: `weeks/w22/exercises.py` #7 (and #6, #9)

> **Why it matters:** This is the paper that made "ask a strong LLM which answer is better" a standard evaluation method. It also measured, with real expert votes, how often that judge agrees with people and in which ways it is biased. Almost every LLM-judge pipeline in 2026 still starts from its prompt, its swap trick and its agreement numbers.

## Reading map (~1.25 h)

Section numbers and titles are copied from the paper (arXiv v4). The paper numbers no equations, so this guide cites its definitions by section (`\tag{§4.1}`). Its prompt figures (Figs. 4–9) and most examples are in Appendix A and B.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Skim | The problem: chat assistants beat old benchmarks, yet people still prefer some over others |
| §2 MT-Bench and Chatbot Arena (2.1 Motivation, 2.2 MT-Bench, 2.3 Chatbot Arena) | Skim | 80 two-turn questions in 8 categories; Arena's anonymous side-by-side votes. Table 1 lists sample questions |
| §3.1 Types of LLM-as-a-Judge | Read | Pairwise comparison, single-answer grading, reference-guided grading, and the trade-off between them |
| §3.2 Advantages of LLM-as-a-Judge | Skim | Scalability and explanations |
| §3.3 Limitations of LLM-as-a-Judge | Read carefully | Position bias (Table 2), verbosity bias (the "repetitive list" attack, Table 3), self-enhancement bias, weak math grading (Table 4) |
| §3.4 Addressing limitations | Read carefully | The conservative swap rule (Exercise 7, the build), few-shot judges, chain-of-thought and reference-guided judges |
| §3.5 Multi-turn judge | Read | Show the whole conversation in one prompt (the build's turn-2 stretch goal) |
| §4.1 Setup | Read carefully | 6 models, 58 expert labelers, the agreement definition and setups S1 and S2 |
| §4.2 High agreement between GPT-4 and humans | Read | Table 5 is the result the build is calibrated against |
| §4.3 Win rates under different judges | Skim | Figs. 2–3: judge and human win-rate curves match |
| §5 Human Preference Benchmark and Standardized Benchmark | Skim | Why you need both MT-Bench-style and MMLU-style evaluation |
| §6 Discussion, §7 Conclusion | Skim | Limitations: helpfulness only, no safety |
| Appendix A Prompt templates | Study Fig. 4 | The default pairwise prompt you adapt in the build; Fig. 6 (chain of thought) and Fig. 7 (reference-guided) for the variants |
| Appendix C Data Collection (C.1–C.3) | Skim | Who the experts were and what was released |
| Appendix D.1 Position bias, D.2 Few-shot judge, D.3 Agreement Evaluation | Read D.3 | The exact agreement computation, with a worked example |
| Appendix B, D.4, E, F | Skip | Case studies, category scores, Vicuna training, Vicuna as a judge |

## The key idea in plain English

A strong LLM can stand in for a human grader of open-ended answers, if you check it against humans and correct the ways it cheats. The authors collected about 3,000 votes from 58 expert labelers comparing answers from six models, ran GPT-4 as a judge on the same pairs, and found that GPT-4 agreed with the experts about as often as the experts agreed with each other. They also showed how the judge goes wrong. It prefers whichever answer it reads first, prefers longer answers, may prefer its own style, and can be talked into a wrong math answer. Then they offered cheap fixes: ask twice with the answers swapped, and give it a reference answer for math. **Analogy:** a new referee is trained by having them officiate alongside experienced ones. You trust them once their calls match the veterans' as often as the veterans match each other, and you still rotate which end of the field they stand on, because everyone has a blind side.

## Key definitions

**Conservative swap rule** (§3.4). Ask the judge twice, with the answers in both orders. Let $v_{ab}$ be the verdict with model $a$'s answer first and $v_{ba}$ the verdict with model $b$'s answer first, each naming the *position* it prefers ("first", "second" or "tie").
$$\text{winner} = \begin{cases} a & \text{if } v_{ab} = \text{first and } v_{ba} = \text{second},\\ b & \text{if } v_{ab} = \text{second and } v_{ba} = \text{first},\\ \text{tie} & \text{otherwise.}\end{cases}\tag{§3.4}$$
The paper also mentions an "aggressive" alternative, randomizing the order once per comparison, which is unbiased only on average over many comparisons.

**Agreement** (§4.1 and Appendix D.3). For judge types $J_1$ and $J_2$,
$$\text{agree}(J_1, J_2) = P\big(\text{vote}_{j_1}(q) = \text{vote}_{j_2}(q)\big),\tag{§4.1}$$
where $q$ is a random question (a model pair on one turn), $j_1$ a random judge of type $J_1$ and $j_2$ a random judge of type $J_2$ who voted on $q$, with $j_1 \ne j_2$ when both are humans. Each vote is one of "model $a$", "model $b$", "tie". **Setup S1** keeps all votes and counts a position-inconsistent LLM verdict as a tie. **Setup S2** keeps only the votes where neither side said tie. Two random voters agree with probability $R = 1/3$ under S1 and $R = 1/2$ under S2 (Table 5's "R =" values).

**Average win rate** (§4.3): a model's win rate against each other model, averaged over the other models, with or without ties.

**Single-answer grading** is turned into pairwise verdicts by comparing the two scores (Table 5's caption), so all judges can be scored the same way.

What the build adds: Cohen's κ (Exercise 6, notes §5) corrects agreement for chance using each rater's *own* label frequencies instead of the uniform $R$. Chance agreement depends on how often each rater uses each label (experts call ties on about 22% of turn-1 votes, a judge may almost never do so), and a fixed 1/3 ignores that.

## What to notice in the results

- **Table 5(a), first turn.** GPT-4 pairwise against experts: 66% (S1, 1,343 votes) and 85% (S2, 859 votes). Expert against expert: 63% (721 votes) and 81% (479 votes). The judge agrees with experts slightly *more* often than experts agree with each other. The build reproduces these numbers exactly from the released data, and on its test half finds κ = 0.445 for GPT-4 against 0.431 for expert pairs.
- **Table 2, position bias.** The test pairs are two similar GPT-3.5 answers per question, so they are hard. With the default prompt GPT-4 is consistent on 65.0% of them (30.0% biased toward the first position), GPT-3.5 on 46.2% and Claude-v1 on 23.8%. Renaming the assistants shows that Claude-v1's bias is partly about the *name* "Assistant A".
- **Table 3, verbosity.** Padding a numbered list with rephrased copies of its own items fools Claude-v1 and GPT-3.5 on 91.3% of 23 answers, and GPT-4 on 8.7%.
- **Table 4, math.** On 10 math questions (LLaMA-13B against Vicuna-13B, both orders), GPT-4 calls a wrong answer correct 14/20 times with the default prompt, 6/20 with chain of thought and 3/20 with a reference answer.
- **§3.4, few-shot judge.** Three worked judgments raise GPT-4's consistency from 65.0% to 77.5% (Table 13), at 4 times the cost, and the authors warn that consistency is not accuracy.

## 🏢 Internal pairing

- [Broadcast: *What Do LLM-Judge Scores Mean? Three Principles from Production Evaluators*](https://broadcast.amazon.com/videos/2226958) (AAIS 2026 oral, 9 min). A production view of what a judge's score can be used for: decide what the score is for before building it, derive the pass line from labeled data instead of picking it, and keep re-checking it as the system changes. It pairs with §4 and with the build's calibration step.
- [Broadcast: *From Decomposition to Disagreement: Research Insights on LLM as a Judge*](https://broadcast.amazon.com/videos/2160988) (the page shows no length; about 20 minutes, judging by its transcript). Two research results: judges that break a quality criterion into sub-criteria did not beat a fairly tuned direct judge, and judges predict the majority human label much better than the *spread* of human labels. That second point is why κ against a single panel is not the whole story.

## Since then (as of December 2026)

- **Chatbot Arena** (Chiang et al. 2024, [arXiv:2403.04132](https://arxiv.org/abs/2403.04132)) moved the leaderboard from online Elo to a Bradley–Terry fit with confidence intervals, the model of Exercise 9.
- **Validating the validators.** Shankar et al. 2024 ([arXiv:2404.12272](https://arxiv.org/abs/2404.12272)) found that people's grading criteria shift as they read outputs, so a judge has to be re-aligned with labels in a loop. This is the workflow HW3 teaches.
- **The panel matters.** *Agreement With Humans Is Not a Property of the Judge* ([arXiv:2611.39969](https://arxiv.org/abs/2611.39969), November 2026): on SummEval, one judge's scores correlate 0.43–0.61 with the three experts and 0.03–0.07 with the five crowdworkers, so an agreement number must name its panel. *Agreement Without Alignment* ([arXiv:2610.13303](https://arxiv.org/abs/2610.13303), October 2026): clarifying a rubric makes judges agree more with each other but not with humans.
- **Small local judges.** *When Consistency Does Not Mean Reliability* ([arXiv:2609.13824](https://arxiv.org/abs/2609.13824), September 2026): LLaMA-3-8B and Qwen2.5-7B judges correlate only 0.275 and 0.340 with human ratings, while repeating their own scores 97.3% and 92.3% of the time.
- **Bradley–Terry's limits.** *Similar Models, Broken Odds* ([arXiv:2610.19095](https://arxiv.org/abs/2610.19095), October 2026): on 1.8 million Arena votes, votes between two versions of one model are 1.37 times as decisive as Bradley–Terry predicts.

## Questions

1. GPT-4 reaches 85% agreement with experts under S2. Why is that number less impressive than it looks, and what would you report instead?
2. Table 2 says GPT-4 is position-consistent on 65% of pairs. Why should you expect a higher rate on real MT-Bench pairs, and what is it?
3. When would you choose the conservative swap rule, and when the "aggressive" random-order approach?
4. Why does the reference-guided judge beat the chain-of-thought judge on math (Table 4)?
5. How would you test a judge for self-enhancement bias, and why does the paper say it can't settle the question?

<details><summary>Answers</summary>

1. S2 drops every tie, and two coin-flipping voters already agree 50% of the time on the rest. On the build's test split, "the longer answer wins" scores S2 = 0.717 against GPT-4's 0.827. Report Cohen's κ over all three labels, which corrects for each rater's own label frequencies (GPT-4 0.445, length 0.260, expert pairs 0.431), with a confidence interval that resamples questions.
2. Table 2's pairs are two similar GPT-3.5 answers to the same question, chosen to be hard to tell apart. Real MT-Bench pairs often differ clearly in quality, so the judge has a reason to be consistent. On the build's test split, GPT-4's released verdicts are consistent on 82.6% of pairs.
3. Conservative: when each verdict matters on its own (a per-item label, a regression gate, error analysis). It costs two calls per pair and turns every inconsistency into a tie, so the judge becomes less decisive but never wins a comparison on position alone. Random order: when you only need aggregate win rates over many comparisons and want one call per pair. The position bias then averages out in expectation, but every single verdict still carries it, and the aggregate gets noisier.
4. With chain of thought, the judge solves the problem in the same context as the answers it is grading, and the paper finds it often copies their mistake (Fig. 14). In the reference-guided method the judge's own answer is generated *separately* first and then shown as a reference, so the answers under review can't mislead the solving step.
5. Compare the win rates the judge gives each model with the win rates humans give, and look for a judge that inflates its own model (§3.3, Fig. 2(b)): GPT-4 favors itself by about 10% and Claude-v1 by about 25%. But the judges also favor other models, GPT-3.5 doesn't favor itself, and the data is small. A controlled test would need the same answer rewritten in different models' styles without changing its quality, which is hard to do.

</details>
