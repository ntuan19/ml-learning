# Week 1 build: least squares three ways, plus PCA, on California Housing

**Time:** 11 h (Thu 1.5 h, Sat 5 h, Sun 4.5 h) · **Compute:** CPU only, about 25 s per full run (most of it the 20,000-step raw-feature experiment) · **Cost:** $0

## Goal and why it matters

Linear regression is the one model you can solve in every way at once, so it is where you learn what each way costs. A factorization gives the exact answer in one shot. Gradient descent is how every neural network is trained, and its speed is set by a number you can compute in advance, the condition number. Newton's method uses curvature to finish in one step, and shows why we can't afford it at scale. PCA on the same data shows you the directions that make the problem ill conditioned. By Sunday you will have one dataset, three solvers that agree with scikit-learn to 1e-6, and an experiment log that explains every number.

The data is California Housing: 20,640 districts from the 1990 census, 8 features (median income, house age, average rooms and bedrooms, population, average occupancy, latitude, longitude) and a target, the median house value in units of $100,000. You split it 80/20 with `random_state=42` (16,512 train, 4,128 test).

## Setup

```bash
cd ~/ml-learning
python weeks/w01/build/starter.py           # writes weeks/w01/build/out/ (gitignored)
python weeks/w01/build/evaluate.py          # PASS/FAIL against the target
```

`starter.py` has the data loading, the split, the design matrix, the loss and `main()` done for you. Fill in every function that raises `NotImplementedError`. The first run downloads the dataset (well under 1 MB) into `~/scikit_learn_data`; set `SCIKIT_LEARN_DATA=/some/folder` to put it elsewhere. Don't change the split, the standardization rule (training mean and standard deviation, per column) or the output file names: `evaluate.py` relies on them.

## Deliverables

1. `starter.py` with every TODO done:
   - `standardize`, `grad`, `hessian` (derive both first: notes §5.1)
   - **Way 1** `fit_closed_form`: `np.linalg.lstsq` or your QR from Exercise 4. Never `inv(A.T @ A)`.
   - **Way 2** `fit_gd`: full-batch gradient descent from zero with step 1/L, where L is the largest Hessian eigenvalue, until ‖gradient‖ ≤ 1e-10
   - **Way 3** `fit_newton`: two Newton steps from zero, solving with a Cholesky factorization (`scipy.linalg.cho_factor` / `cho_solve`)
   - `pca_svd` (your Exercise 8) and `plot_pca`
   - `experiments` (below)
2. The outputs in `weeks/w01/build/out/`: `predictions.npz`, `pca.npz`, `pca.png` and `log.json`.
3. A write-up in your journal, about one page: the results table, the figure, and your answers to the questions under "Experiments".

## Target and how it is measured

`python weeks/w01/build/evaluate.py` recomputes scikit-learn's answers on the same split and checks:

| Check | Target |
|---|---|
| Closed form, gradient descent, Newton: max \|your test prediction − `LinearRegression` prediction\| | ≤ 1e-6 each |
| PCA on the z-scored training features: max over components of (1 − \|cos\|) against `PCA(svd_solver="full")` | ≤ 1e-6 |
| PCA explained-variance ratios: max \|yours − sklearn's\| | ≤ 1e-6 |
| `pca.png` | exists |

It prints one PASS/FAIL line per check, then `build target: PASS` or `FAIL`, and exits with 0 or 1. Use `--out DIR` if you wrote your outputs elsewhere.

**How the target was set.** It was calibrated by running the reference solution on an M3 Pro laptop: the closed form and Newton agree with sklearn to 3.6e-13, gradient descent to 4.7e-9 after 848 steps, and PCA to 7e-16. So 1e-6 leaves a wide margin for honest implementations. It still fails a gradient descent stopped at ‖gradient‖ ≤ 1e-6 (prediction error 4.7e-5), PCA run on unstandardized features or on features standardized with train-plus-test statistics, and a changed split. It can't see *how* you solved, though: on this data even `inv(A.T @ A) @ A.T @ y` on raw features gives test predictions within 2e-10 of sklearn's (its coefficients are off by 1e-10 relative, against 2e-15 for `lstsq`), so the rubric checks for explicit inverses by reading your code. The test RMSE you should see for all three methods is 0.7456 (R² = 0.576): linear regression is a weak model for house prices, and Week 3 does better.

## Experiments (log them in `log.json` and answer in the write-up)

1. **Conditioning.** Compute κ(A) and κ(AᵀA) for the standardized and the raw design matrices (both with the intercept column). Check that κ(AᵀA) = κ(A)². How many of float64's 16 digits can the normal-equations route lose on raw features, by the bound? (The last stretch goal measures how many it actually loses.)
2. **Gradient descent on raw features.** Run `fit_gd` on `design(X_tr)` for 20,000 iterations. Report κ, the final gradient norm, the largest coefficient error against `lstsq`, and the run time. Use §6.2 of the notes to estimate how many iterations it would need to reach 1e-10, and compare that with the 848 on standardized features.
3. **Learning-rate sweep** on the standardized problem, max 5,000 iterations each: η = 0.5/L, 1/L, 2/(L+μ), 1.9/L and 2.1/L. Record the iterations to ‖gradient‖ ≤ 1e-10, or "diverged". Explain the pattern with the eigenvalues of H. Why is 2.1/L the only one that diverges, and why does it take thousands of steps to blow up? Why can 1.9/L finish slightly sooner than the "optimal" 2/(L+μ)? (Hint: which eigen-directions dominate the gradient norm?)
4. **Newton.** Log the gradient norm before and after each of the two steps. Explain why the second step changes nothing.
5. **PCA.** From the scree plot and the loadings: how much variance do PC1 and PC2 explain, which features load on them, and what do the two smallest components (about 1% and 0.6%) say about the features? Connect that to κ(A) on the standardized design.

## The figure

Two panels, saved with matplotlib's `Agg` backend:
- **Left:** the explained-variance ratio of each component as bars, plus the cumulative ratio as a line.
- **Right:** PC1 against PC2 for the training districts, colored by median house value with a single-hue (light to dark) colormap and a labeled colorbar.

Check the axis range. A few districts with extreme average rooms or occupancy sit far from the rest and squash the bulk into a corner, so zoom to the central 99% and say in the axis label how many points fall outside.

## Grading rubric (100 points)

| Area | Points | Full marks when |
|---|---|---|
| Correctness | 35 | `grad` and `hessian` pass a central-difference check (Exercise 2); no explicit inverse anywhere; standardization uses training statistics only; Newton uses a Cholesky solve |
| Target met | 25 | `evaluate.py` prints `build target: PASS` |
| Experiment log | 20 | all five experiments in `log.json`, with numbers rather than adjectives |
| Write-up | 20 | answers every question in "Experiments" with a derivation or a measurement; the figure is readable, labeled and honest about clipped points |

## 🔥 Stretch goals

- **Conjugate gradient.** Add `fit_cg`. In exact arithmetic it needs at most 9 steps here (one per parameter). Measure what it needs in float64, against gradient descent's 848.
- **Stochastic gradient descent.** Minibatches of 64 with a decaying step size. How close to sklearn can you get in 10 epochs, and why can't a constant step reach 1e-6?
- **Ridge path.** Use your Exercise 9 to plot test RMSE against λ over `np.logspace(-4, 4, 50)` with one SVD. Does any λ beat ordinary least squares here?
- **The normal equations, honestly.** Solve the raw-feature problem with `np.linalg.solve(A.T @ A, A.T @ y)` and with `lstsq`, and compare both with the standardized solution mapped back to raw units. Relate the error you see to κ(AᵀA).
