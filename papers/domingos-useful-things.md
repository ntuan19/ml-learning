# A Few Useful Things to Know About Machine Learning

**Pedro Domingos, *Communications of the ACM* 55(10), 2012, pp. 78–87** · [PDF (author's copy)](https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf) · [doi:10.1145/2347736.2347755](https://doi.org/10.1145/2347736.2347755) · Week [w02](../weeks/w02/README.md) · Exercises: `weeks/w02/exercises.py` #3 (`benjamini_hochberg`) and #5 (`mvn_logpdf`)

> **Why it matters:** Twelve lessons that practitioners usually learn the hard way: generalization is the only goal, overfitting hides in many forms (including running too many tests), intuition breaks in high dimensions, and theoretical guarantees promise less than they seem to. This week gives you the statistics behind half of them.

## Reading map (~0.75 h)

The paper numbers no sections, equations or lessons. This guide copies the section headings exactly and cites the CACM page numbers, and tags equations by section name.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Opening and the "key insights" box (p. 78) | Skim | The promise: folk knowledge that textbooks leave out |
| Learning = Representation + Evaluation + Optimization (p. 79), Table 1 and Algorithm 1 (p. 80) | Read | Every learner is a choice in three columns. Place this week's models in them (question 1) |
| It's Generalization that Counts (p. 80) | Read | Test-set contamination; the training objective is only a proxy for the real goal |
| Data Alone Is Not Enough (p. 81) | Read | No free lunch: every learner needs assumptions. In this week's language, a prior (notes §4) |
| Overfitting Has Many Faces (pp. 81–82), Figures 1 and 2 | Read carefully | Bias and variance as darts (Fig. 1); naive Bayes beating a rule learner on rule-generated data (Fig. 2); and multiple testing with the false discovery rate, which Exercise 3 implements |
| Intuition Fails in High Dimensions (p. 82) | Read carefully | The Gaussian "shell" and the orange that is all peel. Exercise 5's last test measures it |
| Theoretical Guarantees Are Not What They Seem (p. 83) | Read with a pen | The union-bound sample-size argument. Check its inequality (question 4) |
| Feature Engineering Is The Key (p. 84) | Skim | Where most project time goes |
| More Data Beats a Cleverer Algorithm (pp. 84–85), Figure 3 | Read | The idea that scaling laws later made quantitative (see "Since then") |
| Learn Many Models, Not Just One (p. 85) | Skim | Bagging, boosting, stacking, the Netflix prize; Week 3 builds them |
| Simplicity Does Not Imply Accuracy (p. 86) | Read | Occam's razor, carefully stated |
| Representable Does Not Imply Learnable (p. 86) | Skim | |
| Correlation Does Not Imply Causation (p. 87) | Read | Beer and diapers. Why A/B tests randomize (notes §7) |
| Conclusion, References (p. 87) | Skip | Reference 3 is Benjamini and Hochberg (1995), the FDR paper behind Exercise 3 |

## The key idea in plain English

Machine learning is induction: you see a finite sample and must predict cases you have never seen. Nothing about the sample alone tells you how to do that, so every learner carries assumptions, and every success comes from assumptions that happen to fit the world. The paper's twelve lessons are the consequences: the training error lies, the dimensions conspire against you, many tests guarantee false discoveries, bounds are loose, and more data often beats more cleverness. **Analogy:** it is the briefing an experienced mountain guide gives before a climb. None of it is a theorem, and all of it keeps you from falling.

## Key equations

**The union bound behind sample-size guarantees.** Call a classifier *bad* if its true error exceeds $\varepsilon$. A bad classifier agrees with $n$ independent training examples with probability less than $(1-\varepsilon)^n$, so, over a hypothesis space $H$,

$$P(\text{some bad classifier is consistent with the data}) < |H|(1-\varepsilon)^n \le \delta \iff n > \frac{\ln(\delta/|H|)}{\ln(1-\varepsilon)}.\tag{Theoretical Guarantees}$$

where $\delta$ is the allowed failure probability and $|H|$ the number of hypotheses. Because $-\ln(1-\varepsilon) \ge \varepsilon$,

$$\frac{\ln(\delta/|H|)}{\ln(1-\varepsilon)} = \frac{\ln|H| + \ln(1/\delta)}{-\ln(1-\varepsilon)} \le \frac{1}{\varepsilon}\Big(\ln|H| + \ln\frac1\delta\Big),$$

so taking $n$ at least the simpler right-hand side is sufficient. The paper prints this step with "≥"; the inequality runs the other way (question 4). The bound grows only logarithmically in $|H|$ and $1/\delta$, which is the remarkable part, but linearly in $1/\varepsilon$.

**Worked example.** The paper says that for decision trees of up to 10 levels over 100 Boolean features, $\delta = \varepsilon = 1\%$ needs "half a million examples". It doesn't show $|H|$. One reconstruction: a complete depth-10 tree has 1,023 internal nodes (choose one of 100 features each) and 1,024 leaves (choose a class each), so $|H| \le 100^{1023}\,2^{1024}$ and $\ln|H| \approx 5{,}421$. Then $n \approx (5{,}421 + 4.6)/0.01 \approx 543{,}000$, consistent with the paper.

**Multiple testing.** If each of 1,000 funds beats the market in a year with probability 1/2, independently,

$$P(\text{at least one fund wins 10 years running}) = 1 - \big(1 - 2^{-10}\big)^{1000} \approx 0.62.\tag{Overfitting Has Many Faces}$$

**The curse of dimensionality.** A trillion examples over 100 Boolean features cover $10^{12}/2^{100} \approx 8\times10^{-19}$ of the input space, the paper's "about $10^{-18}$" (Intuition Fails in High Dimensions). For $x \sim N(0, I_d)$, $\lVert x\rVert^2$ has mean $d$ and variance $2d$, so samples sit at radius $\sqrt d \pm 1/\sqrt2$, far from the mean where the density peaks (notes §2).

```python
import numpy as np
eps = delta = 0.01
lnH = 1023 * np.log(100) + 1024 * np.log(2)
exact = (lnH + np.log(1 / delta)) / -np.log(1 - eps)
simple = (lnH + np.log(1 / delta)) / eps
assert exact <= simple and 5.3e5 < exact < simple < 5.5e5       # "half a million", and <= not >=
assert abs(1 - (1 - 2**-10) ** 1000 - 0.6236) < 1e-4
assert 7e-19 < 1e12 / 2**100 < 9e-19
```

## What to notice in the results

The paper is an essay; its evidence is three figures and a handful of worked numbers.
- **Figure 1 (p. 81)** separates bias (darts consistently off-center) from variance (darts scattered). Keep it in mind for Week 3.
- **Figure 2 (p. 81)** shows naive Bayes more accurate than C4.5rules for up to 1,000 examples, even though the data come from a set of rules; later (p. 85) the paper points out that naive Bayes, a fixed-size learner, levels off at about 70%. The paper's reading: "strong false assumptions can be better than weak true ones". It is the same trade as GDA against logistic regression in notes §6.1.
- **Figure 3 (p. 85)** shows that very different decision frontiers can make nearly the same predictions, which is why comparing learners by their representation alone misleads.
- **The mutual-fund example (p. 82)** is the cleanest one-paragraph explanation of multiple testing you will find. It ends by recommending the false discovery rate, which is Exercise 3.

## 🏢 Internal pairing

None found (searched 2026-12-08). Broadcast has recordings of a Domingos talk about his later book, but not a reading group on this paper, and their length could not be confirmed, so they aren't listed.

## Since then (as of December 2026)

- **Generalization got stranger.** Zhang et al., [*Understanding deep learning requires rethinking generalization*](https://arxiv.org/abs/1611.03530) (2016), showed that standard networks fit random labels perfectly, so capacity-based bounds like the one above can't explain why they generalize. Belkin et al., [*Reconciling modern machine learning practice and the bias-variance trade-off*](https://arxiv.org/abs/1812.11118) (2019), found "double descent": past the interpolation point, test error falls again. That is one face of overfitting the paper didn't anticipate (Week 3's deep paper).
- **"More data beats a cleverer algorithm" became a law with exponents.** Kaplan et al., [*Scaling Laws for Neural Language Models*](https://arxiv.org/abs/2001.08361) (2020), and Hoffmann et al., [*Training Compute-Optimal Large Language Models*](https://arxiv.org/abs/2203.15556) (2022), fit loss as a power law in parameters and data, and showed how to split a compute budget between them (Week 11).
- **Reusing a test set is multiple testing.** Dwork et al., [*Preserving Statistical Validity in Adaptive Data Analysis*](https://arxiv.org/abs/1411.2664) (2015), showed that answering adaptively chosen queries with plain empirical averages overfits the sample, and that noise-adding (differential-privacy) mechanisms can answer exponentially many of them accurately. Their follow-up, [*Generalization in Adaptive Data Analysis and Holdout Reuse*](https://arxiv.org/abs/1506.02629) (2015), turned this into the "reusable holdout". Benchmark leaderboards are the large-scale version of the paper's mutual funds.
- **Feature engineering moved into the model.** Learned representations replaced hand-built features for images, speech and text (Weeks 4–8). The lesson survives as data curation, which is where much of the effort now goes (Week 12).
- **Sequential evaluation, 2026.** Kuang and Xia, [*Anytime-Valid Model Evaluation with Selective Queries*](https://arxiv.org/abs/2611.37108) (November 2026), identify the top-K models on LLM benchmarks with error control that holds at any stopping time; on six Open LLM Leaderboard benchmarks their full-observation method uses 41.3–46.5% fewer questions than the RankCS baseline for top-5 identification. Multiple comparisons and peeking, handled together.

## Questions

1. Place logistic regression fitted by Newton's method (Exercise 9) and multinomial naive Bayes (Exercise 7) in the three columns of Table 1: representation, evaluation, optimization.
2. In the mutual-fund example, how many funds would make a ten-year streak more likely than not? If you report the best of 20 independent A/B metrics, what is the chance of at least one $p < 0.05$ under the null, and which correction would you use?
3. Why does most of a high-dimensional Gaussian's mass lie in a shell? Give the radius and thickness for $d = 1000$, and say what it means for nearest-neighbor methods.
4. In *Theoretical Guarantees Are Not What They Seem*, compare $\ln(\delta/|H|)/\ln(1-\varepsilon)$ with $\frac1\varepsilon(\ln|H| + \ln\frac1\delta)$. Which is larger, and what should the printed "≥" be?
5. "Strong false assumptions can be better than weak true ones" (Figure 2). Explain it with bias and variance, and connect it to GDA versus logistic regression.

<details><summary>Answers</summary>

1. **Logistic regression:** representation = linear models passed through a sigmoid (hyperplanes); evaluation = the log-likelihood (the NLL, plus $\frac\lambda2\lVert w\rVert^2$ for MAP); optimization = Newton's method, a constrained continuous (here unconstrained convex) method. **Naive Bayes:** representation = a product of per-class word distributions, which is again a linear classifier in the counts; evaluation = the joint likelihood $p(x, y)$ (with a Dirichlet prior when smoothed); optimization = closed form, by counting. Same representation family, different evaluation and optimization.
2. Solve $1 - (1 - 2^{-10})^m > 0.5$: $m > \ln 0.5/\ln(1 - 2^{-10}) = 709.4$, so 710 funds. For 20 independent null metrics, $1 - 0.95^{20} = 0.64$. Use Bonferroni ($p < 0.0025$) to keep the chance of any false positive at 5%, or BH at $q = 0.05$ if you can tolerate a 5% share of false discoveries in exchange for more power, which is what Domingos recommends.
3. $\lVert x\rVert^2 = \sum_j x_j^2$ is a sum of $d$ independent terms with mean 1 and variance 2, so it concentrates at $d \pm \sqrt{2d}$ and the radius at $\sqrt d \pm 1/\sqrt2$: $31.6 \pm 0.7$ for $d = 1000$. The density is highest at the mean, but the volume near radius $r$ grows like $r^{d-1}$, and that wins. For nearest neighbors, all pairwise distances concentrate around the same value ($\sqrt{2d}$ for two independent samples), so "nearest" carries little information.
4. Since $-\ln(1-\varepsilon) \ge \varepsilon$ for $0 < \varepsilon < 1$, the left side is at most the right side: $\ln(\delta/|H|)/\ln(1-\varepsilon) \le \frac1\varepsilon(\ln|H| + \ln\frac1\delta)$. The simpler expression is the larger one, and it is a *sufficient* sample size. The "≥" should be "≤" (for $\varepsilon = \delta = 0.01$ and the depth-10 trees above, about 539,800 against 542,500).
5. A strong assumption (naive Bayes's independence, GDA's shared Gaussian) means few parameters to estimate: low variance, at the price of bias if the assumption is false. A weak but true assumption (a rule learner that can represent the true rules, or logistic regression) has low bias and high variance, so with little data its estimation error dominates. As data grows, variance shrinks and the flexible learner catches up and wins. GDA is more data-efficient than logistic regression when its assumptions hold, and logistic regression is the safer choice with more data or non-Gaussian features.

</details>
