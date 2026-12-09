# Week 2 · Probability, statistics, maximum likelihood

> **Phase 1: Foundations** · ~40 h · [← Week 1](../w01/README.md) · [Week 3 →](../w03/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w02`

> 💡 **Big idea:** Training a model means choosing the parameters under which your data would have been least surprising: maximum likelihood, the principle behind every loss you will minimize this year. The same likelihood also tells you how much to trust the answer, and the rest of statistics (priors, tests, intervals, the bootstrap) is the discipline of not fooling yourself with it. Think of a weather forecaster: making a forecast is easy; being right 70% of the time when you say "70%" is the job.

🎯 **By Sunday you can:**
1. Derive the MLE, Fisher information and Wald interval for the Bernoulli, Gaussian and Gamma models, and show by simulation that your Gamma intervals cover the true shape 93.5–96.5% of the time.
2. Derive the logistic-regression gradient and Hessian, Newton's method as reweighted least squares, and the logistic posterior of Gaussian discriminant analysis; fit the Titanic model with coefficients and standard errors within 1e-6 of scikit-learn's.
3. Explain MAP as MLE plus a prior, and implement Laplace-smoothed naive Bayes in log space that matches `sklearn.naive_bayes.MultinomialNB`.
4. Size an A/B test (3,841 users per arm for 10% → 12%), show that peeking at 10 looks raises the false-positive rate to about 19%, and restore 5% with a Pocock boundary.
5. Control the false discovery rate with Benjamini–Hochberg, and build percentile and BCa bootstrap intervals that match `scipy.stats.bootstrap` exactly.
6. Measure whether probabilities and intervals mean what they claim: ECE and Brier on a test set, and the exact coverage of Wald, Wilson and Jeffreys intervals.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 MLU MATH time-box or its free alternative) | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build (MIT 18.05 problems 3 h, build 12 h) | 15 |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [Stanford CS229, Autumn 2018 (Andrew Ng)](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU) 🆓 | [Lecture 3: Locally weighted and logistic regression](https://www.youtube.com/watch?v=het9HFqo1TQ) (80 min: the probabilistic interpretation of least squares from 21:00, logistic regression from 46:00, Newton's method from 65:00), [Lecture 4: Perceptron and generalized linear models](https://www.youtube.com/watch?v=iZTeva0WSTQ) (82 min: the exponential family from 14:00, GLMs from 35:00, softmax regression from 68:00), [Lecture 5: GDA and naive Bayes](https://www.youtube.com/watch?v=nt63k3bfXS0) (79 min) | 4 |
| ⭐ | [Stanford CS229, Summer 2019, Lecture 3: Probability and statistics](https://www.youtube.com/watch?v=Mi8wnYc1m04) 🆓 | The probability review as a lecture (113 min): random variables, joint and marginal distributions, Bayes' rule, independence, the multivariate Gaussian, conditional expectation | 2 |
| | 3Blue1Brown on probability 🆓 | [Bayes theorem, the geometry of changing beliefs](https://www.youtube.com/watch?v=HZGCoVF3YvM) (15 min), [The medical test paradox](https://www.youtube.com/watch?v=lG4VkPoG3ko) (21 min), [Binomial distributions](https://www.youtube.com/watch?v=8idr1WZ1A7Q) (13 min), [But what is the Central Limit Theorem?](https://www.youtube.com/watch?v=zeJD6dqJ5lo) (31 min), [Why Gaussian + Gaussian = Gaussian](https://www.youtube.com/watch?v=d_qvLDhkg00) (13 min) | 1.5 |
| | 🏢 MLU MATH, Lectures 3–5 labs (see [🏢 Internal](#-internal)). **Free alternative:** CMU 36-705 (Balakrishnan, Fall 2019) lecture notes [23: Multiple testing](https://www.stat.cmu.edu/~siva/teaching/705/lec23.pdf) and [26: Confidence intervals and the bootstrap](https://www.stat.cmu.edu/~siva/teaching/705/lec26.pdf), read with a pen | one or the other | 1.5 |

CS229's Spring 2026 offering (Tengyu Ma and Chris Ré) also posted its lectures: [Lecture 4: Exponential family, GLMs, classification](https://www.youtube.com/watch?v=8gVi4Rk21Eg) (74 min) and [Lecture 5: Gaussian discriminant analysis](https://www.youtube.com/watch?v=zRdE8A4UZes) (82 min). You may watch them instead of 2018 Lectures 4–5. Their titles match this week, but they have no chapter markers or captions, so their contents weren't checked line by line; the 2018 lectures were.

## 🎓 University assignment

**MIT 18.05 *Introduction to Probability and Statistics* (Spring 2022), selected problems from Problem Sets 6, 7, 8 and 10**, with MIT's free online problem checker. [Problem sets and checkers](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/pages/problem-sets/) · [Course](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/)

This week's university anchor is CS229 (lectures above, notes in 📖), but its current problem sets go to enrolled students through Ed (see Week 1), so there is no public autograded CS229 work to do. MIT 18.05 publishes its problem sets, solutions and an interactive checker on the Open Learning Library: you type each answer into a box and it says right or wrong. That is the graded piece.

```bash
mkdir -p ~/ml-assignments/mit-18.05 && cd ~/ml-assignments/mit-18.05
curl -sLO https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_pset06.pdf
curl -sLO https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_pset07.pdf
curl -sLO https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_pset08.pdf
curl -sLO https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_pset10.pdf
# gate: every part below shows "correct" in that problem set's checker (links on the problem-sets page)
```

- **PS6 Problem 1 (Continuous MLE) and Problem 3 (Estimating uniform parameters)**, Tuesday, 0.75 h. An MLE you get by calculus and one you can't (the maximum sits on the boundary).
- **PS7 Problem 6 (Normal is the new normal)**, Wednesday, 0.75 h. Normal–normal updating: shrinkage toward the prior (notes §4.1).
- **PS8 Problem 3 (z-test)**, Friday, 0.5 h. Threshold, type I error, power, and how many measurements buy 90% power.
- **PS10 Problem 5 (Probabilities for hypotheses)**, Saturday, 1 h. What "95%" in a confidence interval does and doesn't mean, by simulation and by Bayes.

The problems say "use R"; use Python instead (`scipy.stats.norm.ppf` for `qnorm`, `stats.t.cdf` for `pt`, and so on). OCW content is CC BY-NC-SA and MIT publishes the solutions, so there is no honor code to break, but the drill only works if you commit to an answer in the checker before you open a solution PDF. Keep your worked answers private.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 2 |
| ⭐ | [CS229 main notes](https://cs229.stanford.edu/main_notes.pdf) (Ng, Ma) 🆓 | §1.3 Probabilistic interpretation; §2.1 Logistic regression, §2.3 Multi-class classification, §2.4 Another algorithm for maximizing ℓ(θ) (Newton); §3.1 The exponential family, §3.2 Constructing GLMs; §4.1 Gaussian discriminant analysis (all three subsections), §4.2 Naive Bayes with §4.2.1 Laplace smoothing and §4.2.2 Event models for text classification; §9.4 Bayesian statistics and regularization (MAP, 3 pages) | 1.5 |
| | [CS229 *Review of Probability Theory*](https://cs229.stanford.edu/section/cs229-prob.pdf) (Maleki and Do) 🆓 | The parts Week 1 skipped: §1 Elements of probability, §2.1–2.3 (CDFs, PMFs, PDFs), §2.6 Some common random variables, §3.1–3.6 (joint and marginal distributions, Bayes's rule, independence) | 0.5 |
| | [*Mathematics for Machine Learning*](https://mml-book.github.io/book/mml-book.pdf) (Deisenroth, Faisal, Ong) 🆓 | §6.5 Gaussian Distribution, §6.6 Conjugacy and the Exponential Family, §8.3 Parameter Estimation (MLE and MAP) | 1 |
| ⭐ | Domingos 2012, with the [paper guide](../../papers/domingos-useful-things.md) | see 📄 | 0.75 |
| | Efron 1979 | the skim card in 📄 | 0.25 |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Domingos, *A Few Useful Things to Know About Machine Learning* (CACM 2012) | deep | [papers/domingos-useful-things.md](../../papers/domingos-useful-things.md) | `exercises.py` #3 and #5 |

**Skim card: Efron, *Bootstrap Methods: Another Look at the Jackknife* (1979).** The paper that introduced the bootstrap: to learn the sampling distribution of any statistic, recompute it on samples drawn with replacement from your data. It replaced a derivation per statistic with computation, and is the basis of Exercise 10 and build part C. Key result: the jackknife turns out to be a linear (delta-method) approximation to the bootstrap, and in the paper's examples the bootstrap does as well or better, including against cross-validation for the error rate of a discriminant. Look at §2, eq. (2.1) and the three-step recipe that follows it (draw from the empirical distribution, recompute, repeat). [*Annals of Statistics* 7(1), 1–26, doi:10.1214/aos/1176344552](https://doi.org/10.1214/aos/1176344552) · a free scan of the July 1977 Stanford technical report (BIO-32) is in the Stanford Digital Repository at `purl.stanford.edu/rt125xb5465` (the section and equation numbers above are the report's). Answers: [notes.md](notes.md#skim-card-answers).
- Q1: In the bootstrap, what stands in for the unknown distribution $F$, and when is that substitution a bad idea?
- Q2: Name a statistic whose jackknife standard error is unreliable but whose bootstrap standard error works, and say why.

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [MLU: *Mathematical Fundamentals for Machine Learning* (MATH)](https://portal.mlu.aws.dev/courses/technique-math/) 🏢 | The second half of the course Week 1 started. Take the labs of Lecture 3 (lab 4, inferential statistics), Lecture 4 (lab 3, logistic regression) and Lecture 5 (lab 1, hypothesis testing; lab 2, naive Bayes). The portal gives only the 20 h total, not per-lecture lengths, and lists no modules; the lab list comes from the course's lab notebooks. Labs 1–3 of Lecture 3 (probability, random variables, distributions) repeat notes §1–2, and Lecture 5 labs 3–4 (entropy, probability and LLMs) and the Lecture 6 recommender project are 🔥 | 1.5 h time-box, counted in 📺 |
| [Broadcast: *Statistics for BIEs: A/B Testing*](https://broadcast.amazon.com/videos/283924) 🏢 | An analyst-oriented walk through A/B-test basics, hypotheses, power and sample size, the practitioner's side of notes §7. Its length isn't shown; the transcript suggests about an hour | 🔥 about 1 h |
| [Broadcast: *[Session-2] Weblab: Statistics, In-flight experiments, APT vocabulary*](https://broadcast.amazon.com/videos/2143547) 🏢 | How p-values and intervals appear in Weblab, and what to check while an experiment is running. Watch it after notes §7.6. Length not shown; the transcript suggests about an hour | 🔥 about 1 h |

## 🔍 Code reading

**[scikit-learn/sklearn/naive_bayes.py](https://github.com/scikit-learn/scikit-learn/blob/866c0f51e7560ef0303cbcc5f159df5382ea9e3f/sklearn/naive_bayes.py#L811-L937)** (release 1.9.1, commit `866c0f5`, the version you have installed). Read `MultinomialNB` (lines 811–937), the shared `predict_log_proba` (lines 119–141), `_update_class_log_prior` and `_check_alpha` (lines 615–661), and in `GaussianNB` the `var_smoothing` logic (lines 445–524) and `_update_mean_variance` (lines 288–361). It is the production version of your Exercise 7, and every line of it is this week's math: MAP smoothing, log-space normalization, priors. Answer before checking [notes.md](notes.md#code-reading-answers):
1. Why does `predict_log_proba` normalize with `_logsumexp` (line 140) instead of exponentiating and dividing?
2. `_update_feature_log_prob` (lines 925–932) computes `log(feature_count_ + alpha) - log(sum(...))`. Which estimate is this in the language of notes §4.2? What happens to a word never seen in a class, and why does `_check_alpha` (lines 639–661) refuse an alpha below 1e-10 unless `force_alpha=True`?
3. `_joint_log_likelihood` (lines 934–937) is one matrix product plus a vector. What does that say about the decision boundary, and where did the multinomial coefficient $n!/\prod_j x_j!$ go?
4. `_update_class_log_prior` (lines 615–637) has three branches. What are they, and when would you pass `class_prior` yourself?
5. `GaussianNB` adds `epsilon_` (line 451) to every variance (line 524) and subtracts it before an incremental update (line 491). Why add it, and is the amount subtracted always the amount that was added? Why does `_update_mean_variance` merge sums of squared deviations instead of keeping a running $\sum x^2$?

## 🧪 Exercises

Run: `pytest weeks/w02 -q` (tests) · `python check.py weeks/w02` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `log_sum_exp` | `exercises.py` | The max-shift trick, with all-`-inf` rows handled (notes §6.3) |
| 2 | `welch_t_test` | `exercises.py` | Welch's t and the Welch–Satterthwaite degrees of freedom, two- and one-sided (§7.2) |
| 3 | `benjamini_hochberg` | `exercises.py` | Step-up FDR control with adjusted p-values: Domingos's multiple testing (§7.5) |
| 4 | `sample_size_per_arm` | `exercises.py` | Users per arm for a two-proportion test, checked by simulating its power (§7.4) |
| 5 | `mvn_logpdf` | `exercises.py` | The Gaussian log-density by Cholesky, finite when $\det\Sigma$ underflows; Domingos's shell (§2) |
| 6 | `gda_fit` | `exercises.py` | GDA's MLE and the $\theta, \theta_0$ of its logistic posterior; matches sklearn's LDA (§6.1) |
| 7 | `MultinomialNB` | `exercises.py` | Laplace-smoothed naive Bayes in log space; matches sklearn on 20,000-word documents (§4.2, §6.2) |
| 8 | `logistic_nll` | `exercises.py` | Loss, gradient and Hessian, stable at logits of ±800, checked with PyTorch autograd (§5.2) |
| 9 | `fit_logistic_newton` | `exercises.py` | Newton/IRLS with standard errors $\sqrt{\mathrm{diag}(H^{-1})}$, 95% coverage, and a separation check (§3.3, §5.3) |
| 10 | `bootstrap_ci` | `exercises.py` | Percentile and BCa intervals, identical to `scipy.stats.bootstrap`, ties counted half (§8) |
| D1 | 🐛 An A/B test watched daily with a Pocock boundary still "finds" a winner in 14% of A/A tests | `debug_ab_peeking.py` | find and fix the silent bug |
| D2 | 🐛 95% Wald intervals of two correlated coefficients cover the truth less than half the time | `debug_logreg_stderr.py` | find and fix the silent bug |

## 🛠 Build: MLE and MAP, an A/B-test simulator, and logistic regression with honest error bars

Fit a Gamma distribution by Newton's method and check its Wald intervals by simulation; compute the exact coverage of three binomial intervals; size an A/B test, simulate peeking and the Pocock repair, and watch 20 metrics produce false winners; then fit the Titanic logistic regression from scratch, with Hessian, bootstrap and simulated-coverage checks of its standard errors and a calibration measurement on held-out passengers. **Target:** all 27 checks pass, including Titanic coefficients and standard errors within 1e-6 of scikit-learn's, Wald coverage of 93–97% for every coefficient, Pocock boundaries within 0.02 of the published constants and an A/A false-positive rate within 0.007 of 5% at every number of looks, measured by `python weeks/w02/build/evaluate.py`. **Compute:** CPU only, about 5 s per run, $0. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (25 min):** logistic regression by Newton's method with standard errors. Delete your `logistic_nll` and `fit_logistic_newton`, rewrite them from the blank functions, then run `pytest weeks/w02 -k "newton or logistic_nll"`.
- **Timed coding (15 min):** Benjamini–Hochberg with adjusted p-values. Same drill: `pytest weeks/w02 -k bh_`.
- **Whiteboard (50 min, out loud, no notes):** derive GDA's logistic posterior, the Bernoulli Fisher information and why standard errors need the diagonal of the *inverse*, and the A/B sample-size formula. Then explain to an imaginary interviewer why peeking at a dashboard breaks a 5% test, with numbers from your build log. Spend the last 30 min checking yourself against [notes.md](notes.md).
- System design starts in Week 6.

## 🆕 State of the art (December 2026)

- **Anytime-valid A/B tests on clustered data (CAQ)**: Lu and Oh build confidence sequences and a sequential test for quantile treatment effects that stay (asymptotically) valid at any stopping time *and* when each user produces many correlated events; in their simulations it is the only method that holds both coverage and the false-positive rate, while fixed-horizon tests fail under continuous monitoring and independence-assuming sequential tests fail as within-user correlation grows. It combines D1's lesson (peeking) with notes §7.3's (the unit of randomization). Source: https://arxiv.org/abs/2610.30019 (verified 2026-12-08)
- **AI forecasts as a prior for A/B tests**: Kessler and Taubinsky define "forecast information", the share of variation in a forecast due to the true effect, and apply it to agentic-AI forecasts of over 1,500 product changes that Amazon evaluated by A/B tests. Combining test estimates with forecasts from a stronger model given examples of other tests improves prediction and decisions as much as raising each test's sample size by 38% and 37%. It is notes §4.1's shrinkage, with the prior bought with compute instead of users. Source: https://arxiv.org/abs/2612.02894 (verified 2026-12-08)
- **Statistics over LLM judges (evalstats)**: Arawjo finds that running significance tests on raw LLM-judge scores inflates false positives, worst at "almost perfect" human–LLM agreement, and releases tooling (`evalstats`) with nine prediction-powered inference tests and a bootstrap-based tuning that keeps PPI++ stable on small human-labeled sets. Its simulations of small evaluations (N < 100) also warn *against* bootstrap confidence intervals there: Exercise 10's method has a sample-size floor. Evaluating models is now this week's statistics. Source: https://arxiv.org/abs/2609.35815 (verified 2026-12-08)
- **Anytime-valid model evaluation (PACE)**: Kuang and Xia identify the top-K models on LLM benchmarks with e-processes updated by betting, choosing which models answer each new question; error control holds at any stopping time, and on six Open LLM Leaderboard benchmarks the full-observation version uses 41.3–46.5% fewer questions than the RankCS baseline for top-5 identification (the selective version cuts total model queries by 35.5–38.4% against RankCS with model retirement). Multiple comparisons and peeking, solved together. Source: https://arxiv.org/abs/2611.37108 (verified 2026-12-08)
- **Maximum likelihood can be limited by float64**: Scott shows that Gaussian-process hyperparameters fitted by maximizing the marginal likelihood in double precision can be a different model from the high-precision fit, because the covariance's condition number exceeds what 53 bits resolve and Cholesky failures act as a hidden constraint; fits converge only once the precision exceeds $\log_2\kappa$, about 70 bits in their example. Week 1's conditioning meets this week's likelihood. Source: https://arxiv.org/abs/2611.33647 (verified 2026-12-08)

## 🔥 Stretch

- **MLU MATH, the rest of the second half** 🏢: the Lecture 6 final project (a collaborative-filtering recommender) and Lecture 5 labs 3–4 (entropy; probability and LLMs). The spec lists the recommender project for this week, but it doesn't fit in 40 h next to the build; it makes a good second weekend.
- The two 🏢 Broadcast talks in [🏢 Internal](#-internal), about 1 h each.
- **Kaggle Titanic**, the original guide's submission: see [BUILD.md](build/BUILD.md#-stretch-goals), with a Wilson interval on your leaderboard score.
- CMU 36-705 [Lecture 19: Asymptotic normality of the MLE](https://www.stat.cmu.edu/~siva/teaching/705/lec19.pdf), the proof behind notes §3.3, and [Lecture 27: More on the bootstrap](https://www.stat.cmu.edu/~siva/teaching/705/lec27.pdf).
- 3Blue1Brown, [Why π is in the normal distribution](https://www.youtube.com/watch?v=cy8r7WSuT1I) (25 min) and [Why "probability of 0" does not mean "impossible"](https://www.youtube.com/watch?v=ZA4JkHKZM50) (10 min).
- Johari, Pekelis and Walsh, [*Always Valid Inference: Bringing Sequential Analysis to A/B Testing*](https://arxiv.org/abs/1512.04922) (2015): the mSPRT behind modern always-valid experiment dashboards. Implement it as a build extension.
- Guo, Pleiss, Sun and Weinberger, [*On Calibration of Modern Neural Networks*](https://arxiv.org/abs/1706.04599) (2017): why deep networks are overconfident and how one temperature parameter fixes most of it.

## 🗓 Day by day

- **Mon (4.5 h):** 3B1B Bayes, medical test and binomial videos (0.75) · CS229 Summer 2019 Lecture 3 (2) · notes §0–2 (0.25) · CS229 probability review (0.5) · Exercises 1 and 5 (0.75) · Build setup: run `starter.py` once to download the Titanic data (0.25)
- **Tue (4.5 h):** CS229 2018 Lecture 3 (1.25) · notes §3–4 (0.5) · CS229 main notes §1.3, §2 and §9.4 (0.75) · MML §8.3 (0.5) · 18.05 PS6 Problems 1 and 3 (0.75) · Exercise 8 (0.75)
- **Wed (4.5 h):** CS229 2018 Lecture 4 (1.5) · notes §5 (0.5) · CS229 main notes §3 (0.25) · MML §6.5–6.6 (0.5) · Exercise 9 (1) · 18.05 PS7 Problem 6 (0.75)
- **Thu (4.5 h):** CS229 2018 Lecture 5 (1.25) · notes §6 (0.25) · CS229 main notes §4 (0.5) · Exercises 6 and 7 (1.25) · Build part A (1.25)
- **Fri (4.5 h):** 3B1B central limit theorem and Gaussian videos (0.75) · 🏢 MLU MATH labs, or the free CMU notes 23 and 26 (1.5) · notes §7–9 (0.5) · Exercises 2, 3 and 4 (1) · 18.05 PS8 Problem 3 (0.5) · Build part A: the coverage simulation (0.25)
- **Sat (9 h):** Domingos with the guide (0.75) · Efron skim card (0.25) · 18.05 PS10 Problem 5 (1) · Exercise 10 and debug drills D1 and D2 (1.25) · Build part B (3) · Build part C: Newton, standard errors, bootstrap (2.75)
- **Sun (8.5 h):** Build part C: coverage, calibration, `evaluate.py` PASS, experiment log and write-up (4.5) · code reading (2) · interview drills (2)

Total: 40 h.

## ✅ Gate (all required before Week 3)

- [ ] `python check.py weeks/w02` shows ✅
- [ ] MIT 18.05: every part of PS6 Problems 1 and 3, PS7 Problem 6, PS8 Problem 3 and PS10 Problem 5 shows "correct" in the problem checker (CS229 has no public autograded assignment; see 🎓)
- [ ] `python weeks/w02/build/evaluate.py` prints `build target: PASS (27/27 checks)`, and your experiment log and write-up are in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Derive the gradient and Hessian of the logistic NLL. Why is it convex?
  2. What is Fisher information, and how do you get the standard error of one logistic-regression coefficient? Why is `1 / sqrt(H[j, j])` wrong?
  3. Show that GDA gives a logistic posterior. When does GDA beat logistic regression, and when does it lose?
  4. MAP versus MLE: which prior gives ridge regression, and what is Laplace smoothing?
  5. How many users per arm do you need to detect 10% → 12% at α = 0.05 with 80% power? Why does peeking break the test, and what fixes it?
  6. What does a 95% confidence interval mean, and when can the bootstrap give you one?

## 🆘 Stuck?

- **`fetch_openml` fails with a `TypeError` in `strip_single_quotes`:** you're on pandas 3.x with the default parser. The starter passes `parser="liac-arff"`; keep it.
- **The NLL is `inf` or `nan`:** you computed `log(1 + exp(z))` or `log(expit(z))` directly. Use `np.logaddexp(0, z)`; never take the log of a probability you could have computed in log space.
- **Newton raises "separation" or the weights explode:** some feature combination predicts the label perfectly, so no MLE exists. Add `lam > 0` (a prior) or remove the feature.
- **Your standard errors are about √n times too small:** you used the mean NLL's Hessian. Use the sum's.
- **Welch's degrees of freedom don't match SciPy:** sample variances need `ddof=1`.
- **BH adjusted p-values aren't monotone, or reject too little:** take the cumulative minimum from the largest p-value down (step-up), then put the values back in the original order.
- **`bootstrap_ci` is close to SciPy's but not identical:** draw indices exactly as the docstring says, `rng.integers(0, n, size=(n_boot, n))` from `np.random.default_rng(seed)`, and call the statistic with `axis=-1`.
- **The Pocock boundary comes out near 1.98:** that's debug drill D1's bug.
- **The 18.05 problems ask for R:** `scipy.stats` has every function (`norm.ppf` for `qnorm`, `norm.cdf` for `pnorm`, `t.ppf` for `qt`, `chi2.ppf` for `qchisq`).
- **`check.py` is below 100%:** run `pytest weeks/w02 -k <name> -q`. Each assertion message names the likely mistake.
