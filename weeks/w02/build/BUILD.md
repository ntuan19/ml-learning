# Week 2 build: MLE and MAP, an A/B-test simulator, and logistic regression with honest error bars

**Time:** 12 h (Mon 0.25 h, Thu 1.25 h, Fri 0.25 h, Sat 5.75 h, Sun 4.5 h) · **Compute:** CPU only, about 5 s per full run · **Cost:** $0

## Goal and why it matters

Every number a model reports should come with an honest statement of how wrong it might be. This build makes you produce three kinds of such statements and then check them against reality by simulation, which is the habit that separates an analysis from a guess.

- **Part A, estimation.** Fit a Gamma distribution by maximum likelihood with Newton's method, put Wald intervals on its two parameters, and simulate 2,000 datasets to see whether those "95%" intervals cover the truth 95% of the time. Then compute the *exact* coverage of three binomial intervals, and the MLE, MAP and posterior mean under a Beta prior.
- **Part B, an A/B-test simulator.** Size a test, confirm its false-positive rate and power by simulating 20,000 experiments, watch peeking inflate the false-positive rate, repair it with a Pocock boundary, and see what 20 metrics do to your error rate with and without corrections.
- **Part C, logistic regression on the Titanic.** This is the original guide's Week 2 build with the bar raised. Fit it from scratch with Newton's method, report standard errors from the inverse Hessian, check them against a case bootstrap and against simulated coverage, and measure calibration on a held-out split.

By Sunday you have one `results.json`, a three-panel figure, and an experiment log that says which uncertainty statements you can trust and why.

The data: Part A simulates $n = 500$ draws from Gamma(shape 2.5, scale 1.7). Part B simulates conversion data (10% baseline). Part C uses the 1,309 Titanic passengers from OpenML with 8 columns: an intercept, 2nd- and 3rd-class indicators (1st class is the baseline), male, age (263 missing ages filled with the median), log(1 + fare), and the numbers of siblings or spouses (`sibsp`) and parents or children (`parch`) aboard. Age, log fare, `sibsp` and `parch` are z-scored, so their coefficients are log-odds per standard deviation. The columns `boat` and `body` are never used: they were recorded after the outcome.

## Setup

```bash
cd ~/ml-learning
python weeks/w02/build/starter.py           # writes weeks/w02/build/out/ (gitignored)
python weeks/w02/build/evaluate.py          # PASS/FAIL against the target
```

`starter.py` has the Titanic loading, the train/test split, the two-proportion z statistic, the seeds, the figure and `main()` done for you. Fill in the 16 functions that raise `NotImplementedError`, in file order; each docstring gives the formula and the notes section. The first run downloads the Titanic data (about 100 kB) from OpenML into `~/scikit_learn_data`; set `SCIKIT_LEARN_DATA=/some/folder` to put it elsewhere. The loader passes `parser="liac-arff"` because the default pandas parser fails on this dataset under pandas 3.1. Don't change the seeds, the features, the split or the output names: `evaluate.py` recomputes its references from them.

## Deliverables

1. `starter.py` with every TODO done:
   - **Part A:** `gamma_mle` (Newton on the profile score, notes §3.4), `gamma_wald_se` (invert the full 2 × 2 Fisher information), `gamma_coverage`, `binomial_interval` (Wald, Wilson, Jeffreys), `exact_coverage` (enumerate $k = 0..n$; no simulation), `beta_bernoulli`
   - **Part B:** `sample_size_per_arm` (your Exercise 4), `ab_pvalues` (vectorized, no Python loop over experiments), `pocock_boundary` (the fixed debug drill D1), `peeking_rejects`, `benjamini_hochberg` (your Exercise 3, row by row), `many_metrics_fwer`
   - **Part C:** `fit_logistic` (your Exercise 9), `bootstrap_se` (resample rows of `X` and `y` together), `wald_coverage` (synthetic data with known weights and two features correlated at 0.8), `reliability` (10 equal-width bins, ECE)
2. The outputs in `weeks/w02/build/out/`: `results.json` and `figures.png`.
3. A write-up in your journal, about one page: the results, the figure, and your answers to "Experiments" below.

## Target and how it is measured

`python weeks/w02/build/evaluate.py` reads `results.json`, recomputes every reference itself (SciPy's Gamma fit, a finite-difference observed information, the exact binomial coverage, scikit-learn's unpenalized logistic regression and its Hessian standard errors, ECE and Brier on the same split) and runs 27 checks:

| Check | Target |
|---|---|
| A1 Gamma $(\hat k, \hat\theta)$ vs `scipy.stats.gamma.fit(x, floc=0)` | max relative error ≤ 1e-8 |
| A2 Newton steps for $k$ | ≤ 8 |
| A3 Wald SEs vs a finite-difference observed information | relative error ≤ 1e-4 |
| A4 simulated Wald coverage of $k$ / of $\theta$ (2,000 datasets of $n = 100$) | in [0.935, 0.965] / in [0.915, 0.950] |
| A5 exact coverage curves of Wald, Wilson and Jeffreys at $n = 40$, $p \in \{0.01, \dots, 0.99\}$ | max error ≤ 1e-9 each |
| A6 Beta(2, 2) prior, 3 successes of 3: MLE, MAP, posterior mean | 1, 0.8, 5/7 |
| B1 users per arm for 10% → 12% at α = 0.05, power 0.8 | exactly 3,841 |
| B2, B3 simulated A/A false-positive rate / power at that size (20,000 experiments each) | in [0.045, 0.055] / in [0.785, 0.815] |
| B4 false-positive rate with $\lvert z\rvert > 1.96$ at each of 10 looks | in [0.175, 0.205], and increasing in the number of looks |
| B5 Pocock boundaries for 2, 5, 10 looks | within 0.02 of 2.178, 2.413, 2.555 |
| B5 A/A false-positive rate with the Pocock boundary, at 1, 2, 5, 10, 20 looks | within 0.007 of 0.05 at every number of looks |
| B6 20 null metrics: share of experiments with any raw $p < 0.05$ / with Bonferroni / with BH | in [0.62, 0.66] / in [0.04, 0.06] / in [0.04, 0.06] |
| C1 Titanic coefficients vs `LogisticRegression(C=np.inf, fit_intercept=False)` | max \|diff\| ≤ 1e-6 |
| C2 standard errors vs $\sqrt{\mathrm{diag}((X^\top SX)^{-1})}$ | relative error ≤ 1e-6 |
| C3 bootstrap SE / Wald SE (1,000 case resamples) | in [0.8, 1.25] for every coefficient |
| C4 synthetic Wald coverage (≥ 1,000 datasets of $n = 400$) | in [0.93, 0.97] for every coefficient |
| C5 test-set ECE and Brier score (fit on the 70% split, evaluate on the 30%) | within 1e-6 of the reference |
| C6 `figures.png` | exists |

It prints one PASS/FAIL line per check, then `build target: PASS (27/27 checks)` or `FAIL`, and exits with 0 or 1. Use `--out DIR` if you wrote your outputs elsewhere.

**How the target was set.** It was calibrated by running the reference solution on an Apple M3 Pro laptop (about 4 s, 27/27 PASS). Deterministic quantities have tight tolerances, because a correct implementation hits them to rounding: the reference matches SciPy's Gamma fit to 3e-16 after 4 Newton steps and scikit-learn's coefficients and standard errors to 8e-16. Simulated quantities have ranges about 3 standard errors wide around their true values: for example, a false-positive rate estimated from 20,000 experiments has a standard error of 0.0015, and Wald coverage of the Gamma scale averages 0.932 over six seeds (the scale's interval undercovers a little at $n = 100$). The reference values are:

- **A:** $\hat k = 2.4820 \pm 0.1476$, $\hat\theta = 1.7406 \pm 0.1147$; simulated coverage 0.952 for $k$ and 0.935 for $\theta$. Exact binomial coverage at $n = 40$ (mean / minimum over the 99-point grid): Wald 0.900 / 0.331, Wilson 0.951 / 0.928, Jeffreys 0.952 / 0.925. On a 9,801-point grid over the same range the minima drop to 0.894 (Wilson) and 0.886 (Jeffreys), because coverage is a sawtooth in $p$ (notes §9.2).
- **B:** 3,841 per arm, false-positive rate 0.050, power 0.802. Peeking at 1.96: 0.050, 0.083, 0.139, 0.190, 0.247 for 1, 2, 5, 10, 20 looks; with Pocock boundaries (2.181, 2.420, 2.558 and 2.672 at 20 looks) every rate is 0.049–0.051, and power falls to 0.76, 0.71, 0.68, 0.66. Twenty metrics: 0.635 raw, 0.050 Bonferroni, 0.051 BH.
- **C:** coefficients (SE, bootstrap SE): intercept +2.166 (0.241, 0.243), class_2 −0.957 (0.255, 0.242), class_3 −1.757 (0.285, 0.307), male −2.568 (0.157, 0.152), age −0.471 (0.082, 0.087), log_fare +0.257 (0.125, 0.134), sibsp −0.397 (0.100, 0.091), parch −0.065 (0.080, 0.080). Synthetic coverage 0.942, 0.946, 0.955, 0.945. On the 393 test passengers: ECE 0.082, Brier 0.151, log loss 0.466, accuracy 0.784.

Plausible near-misses fail. Each of these was run against `evaluate.py`:

| Near-miss | What fails |
|---|---|
| Gamma SEs from the diagonal of the Fisher information only (ignores the $k$–$\theta$ correlation of −0.90) | A3, A4 (coverage 0.598 for $k$, 0.599 for $\theta$) |
| D1's unfixed `pocock_boundary` | B5 (boundary 1.98 at every number of looks; A/A rate 0.18 at 10 looks) |
| A one-sided z-test in `ab_pvalues` | B3 (power 0.875) |
| Titanic SEs as `1 / sqrt(diag(H))` (D2's bug) | C2, C3 (ratio up to 3.4), C4 (coverage 0.75 for the two correlated features) |
| SEs from the Hessian of the mean NLL | C2, C3 (ratio 0.03), C4 (coverage 1.0) |
| A bootstrap that resamples `y` but keeps `X` fixed | C3 (ratios 0.70–0.84) |
| Accidental ridge ($\lambda = 1$) in `fit_logistic` | C1, C2 |
| ECE without the bin weights $n_b/n$ | C5 (0.094 against 0.082) |

Two near-misses pass, and you should know why: Wilson intervals with $z = 1.96$ instead of $\Phi^{-1}(0.975)$, and Jeffreys intervals without the endpoint rule at $k = 0$ and $k = n$, change the coverage curves by less than the grid can show. They aren't graded, but use the exact forms.

## Experiments (put the numbers in your write-up)

1. **The Gamma correlation.** Compute the correlation of $\hat k$ and $\hat\theta$ from the inverse Fisher information and compare it with the correlation across your 2,000 simulated fits. Then recompute the coverage of $k$ with diagonal-only standard errors. Explain the drop with notes §3.3.
2. **Wald versus Wilson versus Jeffreys.** From the left panel: where does Wald fail, and why exactly at $p = 0.01$ (compute $1 - 0.99^{40}$)? What is each interval's mean and minimum coverage? Recompute both on a grid 100 times finer (`exact_coverage(m, p_grid=np.linspace(0.01, 0.99, 9801))`): which number moves, which doesn't, and why? Which interval would you put on an LLM benchmark score from 40 prompts?
3. **The price of peeking.** Plot (or tabulate) the false-positive rate against the number of looks with 1.96, and with Pocock boundaries. How much power do you lose for the right to stop early at 5 looks? How many more users would the 5-look Pocock design need to get back to 80% power? (Search over `users_per_look`.)
4. **Twenty metrics.** Compare the raw rate with $1 - 0.95^{20}$. Then make 2 of the 20 metrics real effects (10% → 12%) and report, for Bonferroni and BH, how often each real effect is found and the share of false discoveries among everything reported.
5. **Reading the Titanic model.** Convert `male`, `class_3` and `age` into odds ratios with 95% intervals (exponentiate the endpoints). What does the median imputation of 263 ages do to the age coefficient and its SE? (Refit on the 1,046 passengers with a recorded age and compare.) Name one way the SEs could still be too optimistic. (Hint: families and cabins.)
6. **Bootstrap versus Wald.** Where do the two disagree most, and is it more than Monte Carlo noise? (The bootstrap SE from 1,000 resamples has a relative error of about $1/\sqrt{2 \cdot 1000} \approx 2\%$.) Rerun with 200 resamples and say how stable the ratios are.
7. **How noisy is ECE?** Bootstrap the 393 test points (1,000 resamples) and report a 95% interval for the ECE. Is 0.08 distinguishable from 0? Compare with the Brier score's interval.
8. **MAP on three coin flips.** For 3 heads in 3 flips, tabulate the MLE, the MAP and the posterior mean under Beta(1, 1), Beta(2, 2) and Beta(10, 10), and say which you would report for a click-through rate after three impressions.

## The figure

Three panels, saved with matplotlib's `Agg` backend (`plot_figures` does it for you):
- **Left:** exact coverage against the true $p$ for the three intervals at $n = 40$, with the nominal 0.95 dashed. The y-axis starts at 0.75, so Wald's minimum of 0.33 near the edges is off the chart, and the panel says so.
- **Middle:** the reliability diagram of the Titanic test set: observed survival rate per bin as bars, the mean prediction per bin as points, and the diagonal.
- **Right:** the A/A false-positive rate against the number of looks, with 1.96 and with Pocock boundaries.

## Grading rubric (100 points)

| Area | Points | Full marks when |
|---|---|---|
| Correctness | 35 | Newton for both the Gamma and the logistic model, solving with a Cholesky factorization; standard errors from the full inverse; no Python loop over experiments in Part B; bootstrap resamples rows of `X` and `y` together |
| Target met | 25 | `evaluate.py` prints `build target: PASS (27/27 checks)` |
| Experiment log | 20 | all eight experiments, with numbers rather than adjectives, and Monte Carlo error stated for every simulated number |
| Write-up | 20 | answers every question with a derivation or a measurement; the odds ratios are interpreted correctly; the figure is readable and honest about what is off the chart |

## 🔥 Stretch goals

- **Kaggle Titanic** (the original guide's submission). Train the same model on [Kaggle's](https://www.kaggle.com/c/titanic) `train.csv` (891 passengers) and submit predictions for `test.csv`. The leaderboard accuracy is one estimate from 418 passengers: give it a Wilson interval before you read anything into a 0.01 difference.
- **Always-valid A/B testing.** Implement the mixture sequential probability ratio test of Johari, Pekelis and Walsh, [*Always Valid Inference*](https://arxiv.org/abs/1512.04922) (2015), check its A/A false-positive rate under continuous monitoring, and compare its power with the Pocock design.
- **CUPED.** Give each simulated user a pre-experiment conversion propensity correlated with the outcome, regress it out, and measure how much it shrinks the sample size for 10% → 12%.
- **Temperature and Platt scaling.** Fit a one-parameter temperature on the training split (Guo et al., [*On Calibration of Modern Neural Networks*](https://arxiv.org/abs/1706.04599), 2017) and report the test ECE, Brier and log loss before and after. Why does it barely help this model? (Notes §9.1.)
- **Separation and Firth's penalty.** Fit random subsamples of 30 Titanic passengers until your Newton solver reports separation. Then fit that subsample with ridge and with Firth's bias-reduced likelihood, and compare the coefficients and SEs.
