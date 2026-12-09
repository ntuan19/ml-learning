"""Debug drill D1: cross-validating a "pick the best features, then classify" model.

Setting: a wide dataset (100-120 samples, 2,000 features), the shape of a
gene-expression or a click-log study. The model keeps the k features with the
highest ANOVA F-score against the label, standardizes them, and fits a
logistic regression. cv_accuracy() reports its 5-fold cross-validated accuracy.

Symptom: on labels that are pure coin flips, independent of X, it reports
80 to 90% accuracy on every seed, where anything honest must hover around 50%.
On data with real signal the score also looks better than the model is. No
error, no warning. Find the one silent bug and fix it. Run
`python weeks/w03/debug_cv_leakage.py`.

Solution: the feature selector was fit on all the data before cross-validation.
"""
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def cv_accuracy(X: np.ndarray, y: np.ndarray, k: int = 20, seed: int = 0) -> float:
    """Mean 5-fold CV accuracy of: top-k features by F-score -> standardize -> logistic regression."""
    # The fix: selection is part of the model, so it goes INSIDE the pipeline and is
    # refit on each training fold. Fitting SelectKBest on all of (X, y) first let it
    # see the held-out labels: on random labels it picks the 20 features that happen
    # to correlate with them, held-out rows included (ESL section 7.10.2).
    model = make_pipeline(SelectKBest(f_classif, k=k), StandardScaler(),
                          LogisticRegression(C=1.0, max_iter=1000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return float(cross_val_score(model, X, y, cv=cv).mean())


def make_data(seed: int = 0, n: int = 100, d: int = 2000, signal: bool = False):
    """X ~ N(0, I). With signal=False the labels are a balanced random shuffle;
    with signal=True, y = 1[x_0 + x_1 > 0] (two informative features out of d)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    if signal:
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
    else:
        y = np.repeat([0, 1], n // 2)
        rng.shuffle(y)
    return X, y


if __name__ == "__main__":
    for s in range(3):
        print(f"random labels, seed {s}: CV accuracy {cv_accuracy(*make_data(s)):.3f}")
    print(f"real signal, seed 0:   CV accuracy {cv_accuracy(*make_data(0, n=120, signal=True), k=10):.3f}")
