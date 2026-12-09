# Week 3 · Classical ML

> **Phase 1: Foundations** · ~40 h · [← Week 2](../w02/README.md) · [Week 4 →](../w04/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w03`

> 💡 **Big idea:** Every model trades bias (being systematically wrong) against variance (being wrong in a different way on every training set), and the classical toolbox gives you a separate knob for each: margins and kernels, trees and the forests that average them, boosting that stacks small corrections, and mixtures fitted by EM. Cross-validation is the referee, and it is only honest if nothing the model learns sees the held-out fold. Think of a carpenter who owns ten saws: the skill isn't any one saw, it's knowing which cut each one makes and measuring twice.

🎯 **By Sunday you can:**
1. Derive the bias–variance decomposition and compute both terms exactly for ridge regression, matching a 20,000-run simulation within 5%.
2. Derive the soft-margin SVM dual and its KKT conditions, and solve it with SMO to the same decision function as scikit-learn's `SVC` (within 1e-4).
3. Derive XGBoost's leaf weight and split gain (eqs. 5–7) and implement exact greedy split finding with learned missing-value directions; with λ = 0 your booster matches `GradientBoostingRegressor` to 1e-8.
4. Implement k-means++, Lloyd's algorithm and EM for a Gaussian mixture in log space, matching `KMeans` and `GaussianMixture`, and explain why each step never makes its objective worse.
5. Reach a 5-fold CV RMSE on log(SalePrice) of at most 0.125 on House Prices with a leak-free pipeline, and find a leaky CV loop from its symptom alone.
6. Explain double descent with the minimum-norm solution, and reproduce the test-error peak at N = n.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 boosting time-box or its free alternative) | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build (UW CSE 446 problems 5 h, build 10 h) | 15 |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [Stanford CS229, Autumn 2018 (Andrew Ng), YouTube playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU) 🆓 | [Lecture 6: Support Vector Machines](https://www.youtube.com/watch?v=lDwow4aOrtg) (81 min) and [Lecture 7: Kernels](https://www.youtube.com/watch?v=8NYoQiRANpg) (80 min) | 2.7 h |
| ⭐ | CS229, same playlist | [Lecture 8: Data Splits, Models & Cross-Validation](https://www.youtube.com/watch?v=rjbkWSTjHzM) (83 min) and [Lecture 9: Decision Trees and Ensemble Methods](https://www.youtube.com/watch?v=wr9gUr-eWdA) (81 min) | 2.75 h |
| ⭐ | CS229, same playlist | [Lecture 13: Expectation-Maximization Algorithms](https://www.youtube.com/watch?v=rVfZHWTwXSA) (81 min): mixtures of Gaussians, Jensen's inequality, the general EM algorithm | 1.35 h |
| | CS229, same playlist | [Lecture 12: Debugging ML Models and Error Analysis](https://www.youtube.com/watch?v=ORrStCArmP4) (79 min): bias versus variance diagnostics and error analysis, which you apply to the build's 20 worst houses | 1.3 h |
| | 🏢 Boosting time-box (see [🏢 Internal](#-internal)). **Free alternative:** StatQuest [Gradient Boost Part 1: Regression Main Ideas](https://www.youtube.com/watch?v=3CC4N4z3GJc) (16 min), [XGBoost Part 1: Regression](https://www.youtube.com/watch?v=OtD8wVaFm6E) (26 min) and [XGBoost Part 3: Mathematical Details](https://www.youtube.com/watch?v=ZVFeW798-2I) (27 min) | one or the other | 1 h |

The lecture numbers are the playlist's titles (Lecture 9 is the decision-trees lecture there). PCA (Lecture 15) was Week 1's build; it is 🔥 here.

## 🎓 University assignment

**UW CSE 446/546 (Autumn 2026), Homework 3 problems A2, A3 and B1, and Homework 4 problem A6**, this week. [Assignments page](https://courses.cs.washington.edu/courses/cse446/26au/assignments/) · [HW3 handout](https://courses.cs.washington.edu/courses/cse446/26au/assignments/hw3/hw3.pdf) · [HW4 handout](https://courses.cs.washington.edu/courses/cse446/26au/assignments/hw4/hw4.pdf)

The spec's anchor is CS229 PS1–PS2, but CS229's problem sets aren't public: the current offering (Summer 2026) keeps its course documents behind Stanford login, and the problem-set PDFs on cs229.stanford.edu return 404 (checked 2026-12-08). UW's CSE 446 is the closest public replacement: the same topics, current handouts, and starter code with public unit tests.

```bash
mkdir -p ~/ml-assignments/uw-cse446-hw3 && cd ~/ml-assignments/uw-cse446-hw3
curl -LO https://courses.cs.washington.edu/courses/cse446/26au/assignments/hw3/hw3-A.zip && unzip -q hw3-A.zip
uv sync                                       # once: Python 3.9 + the course's pinned packages (needs ~5 GB)
uv run inv test --problem kernel_bootstrap    # gate: the 4 public kernel tests must pass

mkdir -p ~/ml-assignments/uw-cse446-hw4 && cd ~/ml-assignments/uw-cse446-hw4
curl -LO https://courses.cs.washington.edu/courses/cse446/26au/assignments/hw4/hw4-A.zip && unzip -q hw4-A.zip
uv sync
uv run inv test --problem k_means             # gate: the 3 public k-means tests must pass
```

- **HW3 A2 (0.75 h with setup):** prove that the RBF kernel on one-dimensional inputs has an infinite-dimensional feature map. Do it on paper; notes §3.1 deliberately stops short of it.
- **HW3 A3 (2.2 h):** kernel ridge regression with polynomial and RBF kernels on $f^*(x) = 6\sin(\pi x)\cos(4\pi x^2)$, n = 30, with leave-one-out CV over λ ∈ 10^[−5, −1] and d ∈ [5, 25], in `homeworks/kernel_bootstrap/main.py` (`poly_kernel`, `rbf_kernel`, `train`, `cross_validation`, the two parameter searches), plus the two plots. Skip A4 and the rest of HW3 (neural networks are Weeks 4–5).
- **HW3 B1 (0.5 h):** the Perceptron as subgradient descent on max{0, −y wᵀx}. Compare it with the hinge loss of notes §4.1.
- **HW4 A6 (1.5 h):** Lloyd's algorithm on MNIST with k = 10 in `homeworks/k_means/k_means.py`, the 10 center images, and the objective per iteration. Exercise 5 adds k-means++ seeding and checks yours against scikit-learn; A6 is the plain version on real data.

**Honor code and AI policy.** CSE 446 follows the Allen School's "AI as a Reference Tool" policy: AI tools may be used to learn concepts but not to produce, debug or check graded work, and course materials (handouts, starter code, datasets) must not be uploaded to AI tools. You aren't enrolled, but follow it anyway: write these solutions yourself, keep `~/ml-assignments` outside any folder you open with a coding agent, and never publish your solutions.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 2 h |
| ⭐ | Chen and Guestrin 2016, with the [paper guide](../../papers/xgboost.md) | see 📄 | 1.25 h |
| ⭐ | Belkin et al. 2019, with the [paper guide](../../papers/double-descent.md), plus [CS229 main notes](https://cs229.stanford.edu/main_notes.pdf) 🆓 §8.2 *The double descent phenomenon* (pp. 123–128) | see 📄 | 1 h |
| ⭐ | [*The Elements of Statistical Learning*](https://hastie.su.domains/ElemStatLearn/) (Hastie, Tibshirani, Friedman) 🆓 | §7.10.2 *The Wrong and Right Way to Do Cross-validation* (2 pages): the experiment behind debug drill D1 | 0.25 h |
| | [CS229 main notes](https://cs229.stanford.edu/main_notes.pdf) 🆓 | §6.8 *The SMO algorithm* (6.8.1 coordinate ascent, 6.8.2 SMO): the algorithm of Exercise 10 | 0.25 h |
| | [*An Introduction to Statistical Learning, with Applications in Python*](https://www.statlearning.com/) (ISLP) 🆓 | §8.2 *Bagging, Random Forests, Boosting, and Bayesian Additive Regression Trees*, read 8.2.1–8.2.3 and skim 8.2.4–8.2.5. **💲 swap:** Géron, *Hands-On Machine Learning*, 3rd ed., ch. 6 *Decision Trees* and ch. 7 *Ensemble Learning and Random Forests* (notebooks below) | 0.5 h |
| | [Géron, handson-ml3: 02_end_to_end_machine_learning_project](https://github.com/ageron/handson-ml3/blob/main/02_end_to_end_machine_learning_project.ipynb) 🆓 | Read before the build: the end-to-end recipe (look at the data, split first, one `Pipeline`, `ColumnTransformer`, CV, error analysis). Chapters 5, 6, 7 and 9 have notebooks in the same repo ([SVMs](https://github.com/ageron/handson-ml3/blob/main/05_support_vector_machines.ipynb), [trees](https://github.com/ageron/handson-ml3/blob/main/06_decision_trees.ipynb), [ensembles](https://github.com/ageron/handson-ml3/blob/main/07_ensemble_learning_and_random_forests.ipynb), [unsupervised](https://github.com/ageron/handson-ml3/blob/main/09_unsupervised_learning.ipynb)) for reference | 0.5 h |
| | Breiman 2001 | skim card below | 0.25 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Chen and Guestrin, *XGBoost: A Scalable Tree Boosting System* (2016) | deep | [papers/xgboost.md](../../papers/xgboost.md) | `exercises.py` #9 |
| Belkin, Hsu, Ma and Mandal, *Reconciling modern machine learning practice and the bias-variance trade-off* (2019) | deep | [papers/double-descent.md](../../papers/double-descent.md) | `exercises.py` #8 |
| Breiman, *Statistical Modeling: The Two Cultures* (2001) | skim | card below | — |

**Skim card: Breiman, *Statistical Modeling: The Two Cultures* (Statistical Science, 2001).** An essay by the inventor of CART and random forests arguing that statistics had bet everything on *data models* (assume $y = X\beta + \varepsilon$, check the fit, interpret the coefficients) while *algorithmic models* (trees, forests, neural nets, SVMs) were winning on prediction. Why it matters: it is the founding argument for judging a model by held-out accuracy, which is how this whole course judges models. Key result: §9.2's Table 2, where a random forest beats a single tree's test error on all ten datasets (3.4% vs 12.4% on Letters, 8.6% vs 14.8% on Satellite); in Breiman's words, "some errors are halved, others are reduced by one-third". Look at §8 *Rashomon and the Multiplicity of Good Models* (many different models fit equally well, so "the" coefficients of one aren't the truth) and §11 *Information from a Black Box* (variable importance from forests). [doi:10.1214/ss/1009213726](https://doi.org/10.1214/ss/1009213726)
- Q1: What is the Rashomon effect, and why does it undercut interpreting one fitted model's coefficients as facts about nature?
- Q2: Breiman says Occam's razor conflicts with accuracy. Using §2 of the notes, explain why an average of 100 deep trees can predict better than one simple tree.

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [Broadcast: *Decision Trees and Ensemble Models - Lecture 5*](https://broadcast.amazon.com/videos/611476) 🏢 | An internal course lecture on boosting: weak learners and gradient boosting, then XGBoost, LightGBM and CatBoost, with the practical differences between them. The page shows no duration and the full lecture runs well past an hour (the course uses 3-hour sessions), so watch the gradient-boosting and XGBoost parts as a time-box. Lectures 3 and 4 of the same series ([bagging and random forests](https://broadcast.amazon.com/videos/611467), [forest proximities and feature importance](https://broadcast.amazon.com/videos/611472)) are 🔥 | 1 h time-box, counted in 📺 |
| [Broadcast: *[a9mlrg] Greedy Function Approximation: A Gradient Boosting Machine*](https://broadcast.amazon.com/videos/297973) 🏢 | A reading-group session on Friedman (2001), the paper XGBoost builds on; pairs with the XGBoost guide. About 40 minutes judging by the transcript (no duration shown) | 🔥, or inside the 📖 paper time if you skip the CS229 notes rows |
| [Broadcast: *Foundation Models for Tabular and Time Series Data with AutoGluon*](https://broadcast.amazon.com/videos/2175933) 🏢 | A 2026 talk from the AutoGluon team on pretrained tabular and time-series models: the 🆕 section's challenger to boosted trees. Roughly 75 minutes judging by the transcript (no duration shown) | 🔥 |

## 🔍 Code reading

**[scikit-learn/sklearn/ensemble/_hist_gradient_boosting/splitting.pyx](https://github.com/scikit-learn/scikit-learn/blob/866c0f51e7560ef0303cbcc5f159df5382ea9e3f/sklearn/ensemble/_hist_gradient_boosting/splitting.pyx#L426-L737)** (release 1.9.1, commit `866c0f5`, the version you have installed). Read `find_node_split` and `_find_best_bin_to_split_left_to_right` (lines 426–737), skim `_find_best_bin_to_split_right_to_left` (738–853), then read [`_split_gain`, `_loss_from_value` and `compute_node_value`](https://github.com/scikit-learn/scikit-learn/blob/866c0f51e7560ef0303cbcc5f159df5382ea9e3f/sklearn/ensemble/_hist_gradient_boosting/splitting.pyx#L1089-L1198) (lines 1089–1198). It is the production version of your Exercise 9: XGBoost's equations on 255-bin histograms instead of sorted values. Answer before checking [notes.md](notes.md#code-reading-answers):
1. Match `compute_node_value`, `_loss_from_value` and `_split_gain` to eqs. 5, 6 and 7 of the XGBoost paper. scikit-learn's gain differs from eq. 7 by a constant factor and has no γ. What is the factor, and which parameter plays γ's role?
2. Why does `compute_node_value` add `1e-15` to the denominator? When would the hessian sum of a node be zero?
3. With `hessians_are_constant`, the scan adds `hist.count` instead of a sum of hessians (line 679). Why is that correct, and for which loss?
4. How does `find_node_split` implement Algorithm 3 (default directions for missing values)? What happens at predict time to a missing value in a feature that had none during training? (Hint: `grower.py`, the comment near `missing_go_to_left`.)
5. In the left-to-right scan, a leaf that is too small on the left leads to `continue`, but on the right it leads to `break` (lines 689–699). Why the difference, and what property of the loss makes the hessian version of that `break` safe?

## 🧪 Exercises

Run: `pytest weeks/w03 -q` (tests) · `python check.py weeks/w03` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `roc_auc` | `exercises.py` | AUC as the Mann–Whitney statistic from average ranks, ties count ½ (notes §8.1) |
| 2 | `oof_target_encode` | `exercises.py` | Out-of-fold m-estimate target encoding, matching `TargetEncoder` (§8.3) |
| 3 | `ridge_bias_variance` | `exercises.py` | Exact bias² and variance of ridge predictions, checked by Monte Carlo (§2.2) |
| 4 | `best_split_sse` | `exercises.py` | The CART split in O(n log n) with cumulative sums, stable for large targets (§5.1) |
| 5 | `kmeans_pp_init`, `lloyd` | `exercises.py` | D² seeding (checked by its sampling frequencies) and Lloyd's algorithm against `KMeans` (§6) |
| 6 | `rbf_kernel`, `kernel_ridge_loo` | `exercises.py` | Kernel ridge and exact leave-one-out residuals from one eigendecomposition (§3) |
| 7 | `gmm_em` | `exercises.py` | EM for a full-covariance mixture in log space, against `GaussianMixture` (§7) |
| 8 | `relu_features`, `min_norm_fit`, `double_descent_curve` | `exercises.py` | Minimum-norm random-features regression and the peak at N = n: Belkin et al. §2 |
| 9 | `xgb_best_split`, `TinyXGB` | `exercises.py` | XGBoost eqs. 5–7, Algorithms 1 and 3, second-order boosting: Chen and Guestrin §2–3 |
| 10 | `svm_smo` | `exercises.py` | The soft-margin dual by SMO with maximal-violating pairs; KKT and `SVC` checks (§4) |
| D1 | 🐛 Coin-flip labels score 80–90% CV accuracy | `debug_cv_leakage.py` | find and fix the silent bug |
| D2 | 🐛 Boosting's training loss falls for 10 rounds, then climbs past where it started | `debug_boosting.py` | find and fix the silent bug |

## 🛠 Build: House Prices end to end, with cross-validation and boosting

Predict the sale price of 1,460 houses in Ames, Iowa from 79 features (Kaggle's *House Prices: Advanced Regression Techniques*), the classic end-to-end tabular project. You build one leak-free scikit-learn pipeline per model and climb a ladder (median baseline, regularized linear model, random forest, histogram gradient boosting, a blend), then run an ablation of your features and of your outlier rule, an error analysis of the 20 worst predictions, and optionally a Kaggle submission. **Target:** 5-fold CV RMSE of log(SalePrice) ≤ 0.125 (the Kaggle metric), measured by `python weeks/w03/build/evaluate.py`, which re-runs your `make_model()` in its own CV loop. **Compute:** CPU only, about 1 minute per full run, $0. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (20 min):** k-means++ and Lloyd's algorithm. Delete your `kmeans_pp_init` and `lloyd`, rewrite them from the blank functions, then run `pytest weeks/w03 -k "kmeans or lloyd"`.
- **Timed coding (30 min):** exact greedy split finding with missing values. Same drill with `xgb_best_split`: `pytest weeks/w03 -k "xgb_gain or xgb_split"`.
- **Whiteboard (45 min, out loud, no notes):** derive the SVM dual and its KKT table from the Lagrangian; derive XGBoost's eqs. 5–7 from the Taylor expansion; prove EM never lowers the likelihood. Then explain to an imaginary interviewer why a 0.90 CV accuracy on 2,000 features and 100 samples is a red flag, using D1's numbers. Spend the last 25 min checking yourself against [notes.md](notes.md).
- System design starts in Week 6.

## 🆕 State of the art (December 2026)

- **TabPFN-3.5**: Prior Labs' tabular foundation model predicts a new table in one forward pass, with no training or tuning, and its technical report claims a new state of the art on the TabArena benchmark, extended to non-i.i.d. data (temporal and grouped splits), text and image columns, plus a faster variant. Code is Apache-2.0 but the weights have their own license. It is a serious challenger to tuned boosted trees on small and medium tables. Source: https://arxiv.org/abs/2609.17895 (verified 2026-12-08)
- **Mitra-v2**: Amazon's 77M-parameter tabular foundation model, pretrained only on synthetic tables; the report claims parity with a 1.6B model and results above TabPFN-3 on TabArena, under Apache-2.0. Small, open models are now competitive, so "try one" is a cheap experiment for your build. Source: https://arxiv.org/abs/2609.04540 (verified 2026-12-08)
- **AutoGluon 1.6**: a reworked `extreme` preset (recommended with a GPU) that ensembles tabular foundation models (TabICLv2, TabDPT-Turbo, Nori) with a LightGBM, and a `validation_structure` option for grouped and temporal validation splits, the leakage problems of notes §8.2 as a library flag. Source: https://github.com/autogluon/autogluon/releases/tag/v1.6.0 (verified 2026-12-08)
- **XGBoost 3.3 and 3.4**: 3.3 turns categorical support on by default and improves the weighted quantile sketch (the paper's §3.3); 3.4 makes vector-leaf trees feature-complete for `hist` (experimental) and replaces the line search for quantile and absolute-error leaves with a smooth approximation, the second-order view of notes §9.2 applied to non-smooth losses. Source: https://xgboost.readthedocs.io/en/latest/changes/v3.3.0.html and https://xgboost.readthedocs.io/en/latest/changes/v3.4.0.html (verified 2026-12-08)
- **scikit-learn 1.9**: experimental callbacks (a progress bar and a scoring monitor) for long fits, and `sklearn.metrics.metric_at_thresholds` for computing any metric across decision thresholds, which is how you turn an AUC-good model into an operating point. Source: https://scikit-learn.org/stable/auto_examples/release_highlights/plot_release_highlights_1_9_0.html (verified 2026-12-08)
- **Double descent in boosted trees**: Kanoh finds a test-error peak at intermediate numbers of split candidates per feature in XGBoost, LightGBM and CatBoost, while random forests improve monotonically. It connects this week's two deep papers: the approximate split finding of XGBoost §3.2 and the curve of Belkin et al. Source: https://arxiv.org/abs/2608.03111 (verified 2026-12-08)

## 🔥 Stretch

- CS229 [Lecture 14: EM Algorithm & Factor Analysis](https://www.youtube.com/watch?v=tw6cmL5STuY), [Lecture 15: PCA and ICA](https://www.youtube.com/watch?v=dyb_cFywuik) and the [Learning Theory discussion section](https://www.youtube.com/watch?v=iVOxMcumR4A).
- UW CSE 446 HW4 B1, random Fourier features: derive them from Bochner's theorem and check that they approximate the RBF kernel.
- StatQuest [XGBoost Part 2: Classification](https://www.youtube.com/watch?v=8b1JEDvenQU) and [Part 4: Crazy Cool Optimizations](https://www.youtube.com/watch?v=oRrKeUCEbq8).
- Histogram split finding: bin each feature into 255 quantile bins once, build (G, H) histograms per node, and compare the speed and the splits with your exact `xgb_best_split` on 10⁶ rows. That is XGBoost's Fig. 3 and this week's code reading in your own code.
- Reproduce Belkin et al.'s Fig. 2 at small scale: random Fourier features on 1,000 MNIST digits, N from 100 to 20,000, with test error and ‖a‖ on log axes. Then add ridge with a CV-chosen λ and watch the peak vanish.
- ESL ch. 10 *Boosting and Additive Trees* (§10.10 *Numerical Optimization via Gradient Boosting* and §10.12 *Regularization*), the free textbook version of Friedman's paper.
- The two extra Broadcast talks in 🏢 Internal.

## 🗓 Day by day

- **Mon (4.5 h):** CS229 Lecture 8 (1.4) · notes §0–2 and §8 (0.5) · ESL §7.10.2 (0.25) · Breiman skim card (0.25) · Exercises 1, 2, 3 and D1 (1.35) · UW setup and HW3 A2 (0.75)
- **Tue (4.45 h):** CS229 Lectures 6 and 7 (2.7) · notes §3–4 (0.5) · CS229 main notes §6.8 (0.25) · Exercise 6 (0.5) · HW3 B1 (0.5)
- **Wed (4.5 h):** CS229 Lecture 9 (1.35) · 🏢 boosting time-box or StatQuest (1) · notes §5 and §9 (0.5) · ISLP §8.2 or Géron ch. 6–7 (0.5) · Géron's end-to-end notebook (0.5) · Exercise 4 and D2 (0.65)
- **Thu (4.5 h):** XGBoost paper with the guide (1.25) · Exercises 9 and 10 (1.75) · HW3 A3 part a (1.5)
- **Fri (4.6 h):** CS229 Lecture 13 (1.35) · notes §6–7 and §10–12 (0.5) · double descent paper with the guide and CS229 notes §8.2 (1) · Exercises 5, 7 and 8 (1.75)
- **Sat (9 h):** CS229 Lecture 12 (1.3) · HW3 A3 part b (0.7) · HW4 A6 (1.5) · Build parts 1–2: data, the ladder, the blend (5.5)
- **Sun (8.5 h):** Build parts 3–4: ablation, error analysis, `evaluate.py` PASS, write-up (4.5) · code reading (2) · interview drills (2)

Total: 40.05 h (lectures 9.1, reading 6, assignment 4.95 and build 10, exercises 6, code reading 2, interview 2).

## ✅ Gate (all required before Week 4)

- [ ] `python check.py weeks/w03` shows ✅
- [ ] UW CSE 446: `uv run inv test --problem kernel_bootstrap` (HW3) and `uv run inv test --problem k_means` (HW4) pass, and your A3 plots and A6 center images are in your journal (CS229's problem sets aren't public; see 🎓)
- [ ] `python weeks/w03/build/evaluate.py` prints `build target: PASS`, and your results table, ablation and error analysis are in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Derive the bias–variance decomposition. Which term does a bigger random forest reduce, and which does boosting reduce?
  2. Write the soft-margin SVM dual and its KKT conditions. Which training points determine the classifier, and why can you replace $x_i^\top x_j$ by a kernel?
  3. Derive XGBoost's optimal leaf weight and split gain from the second-order expansion. What do λ and γ each do?
  4. Why does EM never decrease the likelihood? What goes wrong if you compute the responsibilities with `exp` and then divide?
  5. Name three ways leakage gets into a cross-validation estimate, and how you prevent each.
  6. Why does test error peak at N = n in random-features regression, and what does the minimum-norm solution do past it?

## 🆘 Stuck?

- **`uv sync` fails for the UW homework:** it needs Python 3.9 (uv downloads it for you) and about 5 GB for PyTorch. Run it inside the unzipped folder, next to `pyproject.toml`, and use `uv run inv test ...` rather than your course environment.
- **`HistGradientBoostingRegressor` is mysteriously slow:** on 1,460 rows, a dozen OpenMP threads spend more time waiting than working. `starter.py` and `evaluate.py` limit them to two with `threadpoolctl`; do the same in your notebooks.
- **`evaluate.py` says `add_features` isn't row-wise:** you computed something across rows (a neighborhood median, a frequency count, a fitted scaler). Move it into the pipeline so cross-validation refits it on each training fold.
- **Your CV score jumps by 0.002 when you change nothing important:** that is the noise of one 5-fold split (the reference model ranges from 0.1196 to 0.1234 across fold seeds). Compare models on the same folds, and don't chase differences smaller than that.
- **`lloyd` disagrees with `KMeans`:** break distance ties toward the lowest index, keep empty clusters where they were, and stop only when no label changes.
- **`gmm_em` returns `nan`:** you normalized `exp(log_p)` directly. Subtract the row maximum first, or use `scipy.special.logsumexp`.
- **`TinyXGB` doesn't match `GradientBoostingRegressor`:** start from the mean, use `lam=0`, `min_child_weight=0`, midpoint thresholds with `x <= t` going left, and recompute g and h every round.
- **`svm_smo` never stops or violates the box:** clip the step $t$ so both multipliers stay in $[0, C]$, and build the "can move up" and "can move down" sets from the current α every iteration.
- **No double-descent peak:** normalize every row of V to unit length, use `lstsq` or `pinv` (not the normal equations, and not ridge), and use the first N rows of one V for every N.
- **`check.py` is below 100%:** run `pytest weeks/w03 -k <name> -q`. Each assertion message names the likely mistake.
