# Hidden Technical Debt in Machine Learning Systems

**D. Sculley, Gary Holt, Daniel Golovin, Eugene Davydov, Todd Phillips, Dietmar Ebner, Vinay Chaudhary, Michael Young, Jean-François Crespo and Dan Dennison (Google), NeurIPS 2015** · [PDF](https://papers.nips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf) · [abstract page](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) · Week [w24](../weeks/w24/README.md) · Exercise: `weeks/w24/exercises.py` #2

> **Why it matters:** It's the paper that gave the field its vocabulary for why ML systems are cheap to build and expensive to keep: entanglement, undeclared consumers, data dependencies, feedback loops, glue code, pipeline jungles and configuration debt. Every MLOps tool you meet this week (data contracts, lineage, registries, drift monitors) pays down one of the debts it names.

## Reading map (~1.25 h)

Section numbers and titles are copied from the paper (9 pages). The named subsections are bold run-in paragraph headings in the paper, not numbered. The paper has **no equations and no experiments**. Its one figure is Fig. 1. So this guide tags its formal statements by the section they formalize, for example $\tag{§2}$.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Abstract, §1 Introduction | Read | Technical debt as a metaphor (Cunningham 1992), and the claim that ML adds *system-level* debt on top of code debt |
| §2 Complex Models Erode Boundaries: Entanglement, Correction Cascades, Undeclared Consumers | Read carefully | CACE, "Changing Anything Changes Everything" (question 1), and why slice-level metrics are the first mitigation |
| §3 Data Dependencies Cost More than Code Dependencies: Unstable Data Dependencies, Underutilized Data Dependencies, Static Analysis of Data Dependencies | Read carefully | The core of the paper for this week. Exercise 2's data contract and the capstone's data hash are the mitigations |
| Fig. 1 | Study | The small ML-code box inside the large ring of infrastructure. The box sizes are an illustration, not a measurement |
| §4 Feedback Loops: Direct Feedback Loops, Hidden Feedback Loops | Read | Why a fraud model that blocks transactions never sees their labels, and why randomization helps (notes §9) |
| §5 ML-System Anti-Patterns: Glue Code, Pipeline Jungles, Dead Experimental Codepaths, Abstraction Debt, Common Smells | Read | "At most 5% machine learning code and at least 95% glue code", and the Knight Capital story |
| §6 Configuration Debt | Read | The six principles of a good configuration system. Your capstone's config hash, its MLflow parameters and a committed config cover three of them |
| §7 Dealing with Changes in the External World: Fixed Thresholds in Dynamic Systems, Monitoring and Testing | Read carefully | Prediction bias, action limits and upstream producers: the three things to monitor (notes §9) |
| §8 Other Areas of ML-related Debt: Data Testing Debt, Reproducibility Debt, Process Management Debt, Cultural Debt | Skim | One paragraph each. Reproducibility debt is this week's §2 and D2 |
| §9 Conclusions: Measuring Debt and Paying it Off | Read | Five questions that make a debt audit. The ML Test Score (2017) turned them into 28 tests |

## The key idea in plain English

Fast progress in ML is often a loan. You ship a model in a week by reading a signal another team produces, gluing a library in with scripts, tuning a threshold by hand and adding one more flag to the config. Each shortcut is cheap today, and each one charges interest later. The upstream signal changes without notice. The glue freezes you to one library. The threshold goes stale when the model retrains. The flag interacts with three others. Ordinary software has these debts too, but ML adds a kind that the usual tools can't see: the *behavior* of the system depends on data, and data dependencies have no compiler, no linker and no type checker. It's like a house whose wiring runs through the neighbors' walls. Nothing on your own blueprint shows that unplugging their toaster turns off your fridge.

## Key equations

The paper states its ideas in prose. These are this guide's formalizations, tagged by section.

**Entanglement (CACE).** Train a model on features $x_1, \dots, x_n$, so its weights are $w^{\star} = \arg\min_w \mathbb E[\ell(f_w(x), y)]$. Each weight depends on the *joint* distribution of all features, so changing any one input changes the others' weights:

$$w^{\star}_j = w^{\star}_j\big(P(x_1, \dots, x_n, y)\big) \quad\text{for every } j \tag{§2}$$

For least squares, $w^{\star} = \Sigma^{-1}\,\mathbb E[xy]$, with $\Sigma = \mathbb E[xx^\top]$. A change in one row and column of $\Sigma$ moves every entry of $\Sigma^{-1}$.

*Worked example.* Let $x_1, x_2$ be standard normals with correlation $\rho = 0.8$, $x_3$ independent, and $y = x_1 + 0.5x_3 + \varepsilon$. With all three features, least squares gives $w = (1, 0, 0.5)$: $x_2$ looks useless. Remove $x_1$ (its upstream producer is deprecated), retrain, and $x_2$'s weight jumps from 0 to $\rho = 0.8$, while the residual variance grows by $1 - \rho^2 = 0.36$. So "unused" $x_2$ was a dependency all along. A leave-one-feature-out evaluation (§3, "Underutilized Data Dependencies") finds such features *before* the upstream change does. (Checked by simulation with 200,000 rows: $w = (1.001, -0.001, 0.500)$, then $(0.800, 0.500)$.)

**Correction cascade.** A model for a related problem $A'$ built on top of model $m_a$:

$$m'_a(x) = g\big(x,\ m_a(x)\big) \tag{§2}$$

Now $m'_a$'s training data depends on $m_a$'s version. "Improving" $m_a$ changes $g$'s inputs, and can make the system worse until $g$ is retrained. A cascade of these is what the paper calls an improvement deadlock.

**Prediction bias.** For a system working as intended, the distribution of predictions matches the distribution of outcomes, overall and per slice $s$:

$$b_s = \frac{1}{|s|}\sum_{i \in s} \hat p_i \;-\; \frac{1}{|s|}\sum_{i \in s} y_i \approx 0 \tag{§7}$$

The paper is careful: a model that always predicts the average label passes this test, so it is a cheap alarm, not a quality metric. A sudden change in $b_s$ on one slice is often the first sign that the world moved. The CBPE estimator of notes §7.1 rests on the same calibration assumption.

**A feedback loop.** If the deployed model $\theta_t$ chooses which examples get labeled, the next training set is drawn from a distribution that depends on it:

$$\mathcal D_{t+1} = \mathcal D(\pi_{\theta_t}) \tag{§4}$$

so offline metrics on $\mathcal D_{t+1}$ say little about what an alternative model would have done. The paper's mitigations are randomization (a small share of decisions not made by the model, as in a contextual bandit) and isolating part of the data from the model's influence.

## What to notice in the results

There are no tables or experiments. The evidence is experience at Google, so read the paper as a set of hypotheses to check on your own systems.
- **Fig. 1** is the paper's most-cited artifact. The ML-code box is small because the authors judge that a mature system "might end up being (at most) 5% machine learning code and (at least) 95% glue code" (§5). That's a judgment, not a measurement, but your capstone will show you the same ratio: `mlops_kit.py` plus your pipeline is far longer than the line that calls `.fit`.
- **§5 Dead Experimental Codepaths** cites Knight Capital losing $465 million in 45 minutes, "apparently because of unexpected behavior from obsolete experimental codepaths". It's a reminder that debt is a risk, not only a slowdown.
- **§6's six principles** for configuration (small diffs from a previous config, hard to make manual errors, visual diffs, automatic assertions such as the transitive closure of data dependencies, detecting unused settings, code review) read like a specification for MLflow parameters plus a config hash plus a pull request.
- **§9's five questions** make a ready-made audit. How easily can a new approach be tested at full scale? What is the transitive closure of all data dependencies? How precisely can the impact of a change be measured? Does improving one model degrade others? How fast can a new team member get up to speed? Answer them for your capstone in REPORT.md's "Next steps".

## 🏢 Internal pairing

No recorded internal session on this paper was found (searched 2026-12-08). It appears on internal reading lists, but none had a recording. Pair it with the MLU LLMOP course listed in the [week README](../weeks/w24/README.md#-internal), which covers the generative-AI version of the same operational debts.

## Since then (as of December 2026)

- **Breck, Cai, Nielsen, Salib and Sculley, *The ML Test Score* (IEEE Big Data 2017)** turned the debts into 28 tests with a score. It is this week's skim card and the capstone's self-assessment. [PDF](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/46555.pdf)
- **Sambasivan et al., "Everyone wants to do the model work, not the data work": *Data Cascades in High-Stakes AI* (CHI 2021)** documents, from interviews with practitioners, how data problems compound downstream: §3's data dependencies seen from the people's side. [DOI](https://doi.org/10.1145/3411764.3445518)
- **Shankar, Garcia, Hellerstein and Parameswaran, *Operationalizing Machine Learning: An Interview Study* (2022)** interviewed 18 ML engineers about the day-to-day work the paper predicted. They name three variables that govern success in production, Velocity, Validation and Versioning, and catalog the pain points and anti-patterns the engineers reported. [arXiv](https://arxiv.org/abs/2209.09125)
- **Kästner, *Machine Learning in Production*, ch. 22: Technical Debt** recasts the paper with a delivery-robot scenario, and separates deliberate, prudent debt from the reckless kind. [Chapter](https://mlip-cmu.github.io/book/22-technical-debt.html)
- **2026: detecting the debt that matters.** Two recent papers sharpen §7's question of what to monitor. CALD ([arXiv 2611.34767](https://arxiv.org/abs/2611.34767)) alarms only on shifts likely to harm a tabular foundation model. Vaquet and Hinder ([arXiv 2611.37631](https://arxiv.org/abs/2611.37631)) show that detection-triggered retraining can hurt under mild drift. MLflow 3.18 ([release notes](https://github.com/mlflow/mlflow/releases/tag/v3.18.0)) adds online evaluation and issue detection on traces: §7's "comprehensive live monitoring", now for LLM agents.

## Questions

1. State the CACE principle, and give an example of each of the three ways the paper says it bites: changing an input's distribution, adding a feature, and removing one. Which mitigation does §2 propose that you use in this week's release gate?
2. Why do data dependencies cost more than code dependencies (§3)? Give the paper's example of an "improvement" to an upstream signal that hurts the consumer, and two mitigations.
3. A recommender is retrained weekly on the clicks it generated. Which kind of feedback loop is this (§4), why do offline metrics mislead, and what is the paper's mitigation?
4. §7 lists three things to monitor. Name them, and say which of this week's exercises or capstone checks implements each.
5. Map four of the debts in the paper to the four sections of the ML Test Score (data, model, infrastructure, monitoring), naming one test for each.

<details><summary>Answers</summary>

1. CACE, "Changing Anything Changes Everything": no input is independent, because every weight depends on the joint distribution of all features (§2). *Changing a distribution:* an upstream team recalibrates feature $x_1$, and the weights the model learned for the correlated $x_2$ are now wrong. *Adding:* a new feature correlated with old ones takes over part of their weight, so their importances and any thresholds built on them shift. *Removing:* the worked example above, where $x_2$'s weight jumps from 0 to 0.8 when $x_1$ goes. The same holds for hyperparameters, sampling and convergence settings. The paper's mitigations are isolating sub-models (ensembles where the problem decomposes, with a warning that ensembles entangle too), and detecting changes in prediction behavior as they occur, especially with slice-by-slice metrics. That's the slice check in Exercise 10's gate.
2. Code dependencies are found by compilers and linkers. Nothing equivalent exists for data, so long, undocumented dependency chains are easy to build and hard to untangle (§3). The paper's example: an input signal that was mis-calibrated is silently corrected, and the model, which had fit itself to the mis-calibration, suddenly gets worse. Mitigations: a *versioned copy* of the signal, frozen until a new version is vetted (at the cost of staleness and maintaining versions); removing underutilized dependencies found by leave-one-feature-out evaluation; and static analysis of data dependencies, with annotated features and automated checks. This week's versions are a data contract (Exercise 2), data hashes in every run manifest, and lineage in the registry.
3. A *direct* feedback loop: the model selects its own future training data (§4). Users can only click what was shown, so the logged data over-represents the model's own choices. An offline comparison on those logs favors the current model and can't tell how an alternative would have done. Mitigations: some randomization of what is shown (contextual-bandit style exploration), or isolating a share of traffic from the model's influence, which gives an unbiased slice for training and evaluation. (A *hidden* loop would be two systems, such as the product chooser and the review chooser on one page, influencing each other through users.)
4. *Prediction bias:* the predicted-label distribution should match the observed one, sliced. Your monitor's prediction-distribution checks and CBPE (Exercise 6) rely on the same calibration, and late labels close the loop. *Action limits:* broad caps on real-world actions (bids, spam flags) whose breach fires an alert for manual investigation. In the system-design answer it is a cap on blocks per hour. *Up-stream producers:* every input pipeline monitored and tested against a service-level objective that covers the ML system's needs, with its alerts propagated to the ML system's control plane. Your data contract (Exercise 2) and drift monitor (Exercises 3, 4 and 8, and the capstone monitor) are the consumer-side half.
5. For example. *Data dependencies* (§3) → Data 1, "Feature expectations are captured in a schema" (Exercise 2). *Entanglement* (§2) → Model 6, "Model quality is sufficient on all important data slices" (Exercise 10's slice check). *Reproducibility debt* (§8) → Infra 1, "Training is reproducible" (the capstone's two runs and D2). *Changes in the external world* (§7) → Monitor 2, "Data invariants hold in training and serving inputs", and Monitor 3, "Training and serving features compute the same values" (the capstone monitor and D1). *Configuration debt* (§6) → Model 1, "Every model specification undergoes a code review and is checked in to a repository".

</details>
