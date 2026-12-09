# Week 3 build: House Prices end to end, with cross-validation and boosting

**Time:** 10 h (Sat 5.5 h, Sun 4.5 h) · **Compute:** CPU only, about 1 minute per full run of `starter.py` on an idle laptop, and about 25 s of CPU time for `evaluate.py` (both take several times longer on a busy machine) · **Cost:** $0

## Goal and why it matters

Most of the data a company owns sits in tables: rows of customers, orders, claims or houses, with a mix of numbers, categories and gaps. This build is the full workflow on such a table, done the way you would do it at work. You look at the data, set up an honest cross-validation, build every model as one pipeline so nothing leaks, climb from a trivial baseline to gradient boosting, and then find out *why* your model is wrong where it is wrong. By Sunday you will have a model that beats a strong target, a results table you can defend, and an ablation that tells you which of your ideas actually helped. The last part matters most: most feature ideas don't help, and the only way to know is to measure.

The data is Kaggle's *House Prices: Advanced Regression Techniques*: 1,460 houses sold in Ames, Iowa between 2006 and 2010, with 79 features (43 categorical, 36 numeric) collected by Dean De Cock as a modern replacement for the Boston housing data, and the sale price in dollars. Kaggle scores submissions by the RMSE between the log of the predicted price and the log of the true price, so a 0.10 error means "off by about 10%" for cheap and expensive houses alike. You fit every model on $y = \log(\text{SalePrice})$.

## Setup

```bash
cd ~/ml-learning
python weeks/w03/build/starter.py            # runs the model ladder, writes weeks/w03/build/out/ (gitignored)
python weeks/w03/build/evaluate.py           # re-runs YOUR make_model() in 5-fold CV: PASS/FAIL
```

`starter.py` loads the data, defines the cross-validation loop (`oof_predict`, 5-fold `KFold` with `shuffle=True, random_state=42`), runs the ladder, writes the error analysis and saves everything. You fill in the six functions that raise `NotImplementedError`. The first run fetches the training table from OpenML (dataset 42165, the same 1,460 rows as Kaggle's `train.csv`, about 0.5 MB) into `~/scikit_learn_data`; set `SCIKIT_LEARN_DATA=/some/folder` to put it elsewhere.

**Optional, for a Kaggle submission:** sign in at [the competition page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques), accept the rules, download `train.csv` and `test.csv` from its Data tab, and put them in `weeks/w03/build/data/`. The starter then uses them, and also writes `out/submission.csv` for the 1,459 test houses, which you upload on the same page. Without `test.csv`, everything else works and `evaluate.py` skips the submission check.

## Deliverables

1. `starter.py` with every TODO done:
   - **`add_features(X)`**: engineered columns, *row-wise only* (each output row depends only on its input row). Anything learned from the data (medians, encodings, scalers) belongs inside a pipeline, where CV refits it per fold. `evaluate.py` checks this.
   - **`select_training_rows(X, y_log)`**: a boolean mask over a *training* fold. It decides what you fit on, never what you're scored on: every one of the 1,460 houses is predicted exactly once by a model that never saw it. Returning all `True` is allowed. Justify any rule you use (experiment 3).
   - **`make_linear()`**: one `Pipeline` with a `ColumnTransformer`: impute, log-transform skewed numerics, scale, one-hot encode categories (with `handle_unknown` set), then Ridge or Lasso.
   - **`make_forest()`**: a `RandomForestRegressor` pipeline.
   - **`make_boosting()`**: a `HistGradientBoostingRegressor` with native categorical splits (notes §9; the code reading is its split finder).
   - **`make_model()`**: the model you submit, built fresh on every call. Your best single model, a `VotingRegressor` or a `StackingRegressor`.
2. The outputs in `weeks/w03/build/out/`: `results.json` (the ladder, written by `main()`), `oof.csv` (out-of-fold predictions), `worst20.csv` (the 20 largest errors), and `submission.csv` if you have Kaggle's test file.
3. A write-up in your journal, about one page: the results table, the answers to the experiments below, and your Kaggle public score if you submitted.

## Target and how it is measured

`python weeks/w03/build/evaluate.py` imports your `starter.py` (or `--module path/to/file.py` with the same functions), loads the data itself, and runs its **own** 5-fold CV on all 1,460 houses with your `add_features`, `select_training_rows` and `make_model`. Nothing you compute outside those three functions can change the score.

| Check | Target |
|---|---|
| `add_features` is row-wise: `add_features(X[:300])` equals `add_features(X)[:300]`, and `X` is unchanged | must hold |
| 5-fold CV RMSE of log(SalePrice), every house scored once | **≤ 0.125** |
| `results.json` lists the ladder: at least 5 models with a finite CV RMSE | must hold |
| `submission.csv` has columns `Id,SalePrice`, Ids 1461–2919 in order, dollar prices (median between $50k and $500k) | only if `data/test.csv` exists |

It prints one PASS/FAIL (or SKIP) line per check, then `build target: PASS` or `FAIL`, and exits with 0 or 1.

**How the target was set.** It was calibrated by running a reference solution on an M3 Pro laptop, CPU only. The numbers below are 5-fold CV RMSE of log(SalePrice) on the fixed folds:

| Model | Engineered features | Training rows | CV RMSE |
|---|---|---|---|
| Median baseline (predict the median log price) | no | all | 0.4004 |
| Ridge, one-hot categories, raw numeric features | no | all | 0.1526 |
| Ridge after log-transforming the skewed numeric features | no | all | 0.1336 |
| Random forest, 300 trees | yes | two outliers dropped | 0.1374 |
| Histogram gradient boosting, 800 rounds at learning rate 0.05, 15 leaves | yes | two outliers dropped | 0.1285 |
| Lasso (α = 5e-4) after the log transforms | yes | two outliers dropped | 0.1276 |
| **Reference: the average of that Lasso and that boosting model** | **yes** | **two outliers dropped** | **0.1218** |
| Reference blend | yes | all | 0.1248 |
| Reference blend | no | two outliers dropped | 0.1213 |

The target, 0.125, sits just above the reference. Every single model fails it, and so does the reference blend with `RidgeCV` in place of the Lasso when it trains on all rows (0.1260); that same blend passes once the two outliers are dropped from training (0.1230). The reference's score moves with the fold assignment: across five other shuffles of the folds it ranged from 0.1196 to 0.1234 (standard deviation 0.0014), so differences under about 0.002 are noise. The two outliers are houses with more than 4,000 sq ft of living area that sold for under $300,000 (Ids 524 and 1299, both partial sales of new houses); De Cock's [paper introducing the dataset](https://jse.amstat.org/v19n3/decock.pdf) (*Journal of Statistics Education*, 2011) calls the partial sales among the houses over 4,000 sq ft "true outliers" and recommends removing every house over 4,000 sq ft before teaching with the data. `evaluate.py` was also run against near-misses: boosting alone (0.1285, FAIL), a median baseline (0.4004, FAIL), an `add_features` that adds a neighborhood median (row-wise check FAIL), and one that modifies its input in place (FAIL).

The Kaggle leaderboard score of a submission is computed by Kaggle on the hidden test labels, so it isn't part of the target, and this handout quotes no leaderboard number because none was measured for it. Expect it to land near your CV estimate, not on it.

## Experiments (record them in your write-up)

1. **The ladder.** Fill in the results table from `results.json` for the baseline, linear, forest, boosting and final models. Which jump is the biggest, and why does a linear model on log-transformed areas get so close to boosting on this dataset?
2. **Feature ablation.** `main()` also scores your final model on the raw features. Then drop your engineered features one group at a time and re-run. Which ones survive a difference larger than the fold noise (about 0.002)? (In the reference, none did: the blend scored 0.1213 without them and 0.1218 with them. Your features may do better. Report what you measure.)
3. **Training-row rule.** Compare your final model with and without `select_training_rows` (`main()` logs both). Then look at the two houses in `worst20.csv` with the largest errors. Is dropping them from training "cheating"? Argue both sides, and say why it is different from dropping them from scoring.
4. **Error analysis.** For the 20 worst houses in `worst20.csv`: what do they have in common (neighborhood, `SaleCondition`, size, age)? Propose one change motivated by that pattern, implement it, and report its CV effect with the noise level in mind.
5. **Leakage check.** Write one deliberately leaky variant: fit a `StandardScaler` or a target encoding of `Neighborhood` on all 1,460 rows before CV, inside your own loop. Report how much it "improves" the CV score, and explain why `evaluate.py` can't be fooled by it.
6. **Tuning.** For boosting, vary `learning_rate` × `max_iter` at a fixed product (0.1 × 400, 0.05 × 800, 0.02 × 2,000) and `l2_regularization` (0, 1, 10). Which matters more here? Relate `l2_regularization` to λ in XGBoost's eq. 5.

## Grading rubric (100 points)

| Area | Points | Full marks when |
|---|---|---|
| Correctness | 35 | every preprocessing step is inside a pipeline; `add_features` is row-wise; `select_training_rows` only ever touches training folds; unseen categories at test time don't crash; the submission is in dollars |
| Target met | 25 | `evaluate.py` prints `build target: PASS` |
| Experiment log | 20 | all six experiments, with numbers and the fold noise in mind |
| Write-up | 20 | the results table, a clear answer to experiment 3, and one concrete, measured improvement from the error analysis |

## 🔥 Stretch goals

- **Stacking.** Replace the 50/50 average with a `StackingRegressor` whose final estimator is a non-negative linear regression on out-of-fold predictions. Does it beat the simple average by more than the noise?
- **Your own booster.** Swap `make_boosting()` for your Exercise 9 `TinyXGB` with squared loss, wrapped in a small estimator class (ordinal-encode the categories first). How close does exact greedy get to histogram boosting, and how much slower is it?
- **XGBoost, LightGBM or CatBoost.** `pip install` one into a separate environment and compare it with `HistGradientBoostingRegressor` at matched settings. CatBoost's ordered target statistics are the out-of-fold idea of Exercise 2.
- **A tabular foundation model.** Try a pretrained tabular model (see 🆕 in the README) through its own package, under the same `evaluate.py` folds. Check its license and where it runs before you upload any data.
- **Repeated CV.** Change `oof_predict` to `RepeatedKFold(5, 3)` and report the mean and standard deviation of your final score.
