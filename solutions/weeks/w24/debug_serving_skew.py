"""Debug drill D1, fixed: standardize with the TRAINING statistics at serving time.

The bug: `_standardize` computed the mean and std of whatever batch it was given.
On the full test set those are close to the training statistics, so offline
evaluation looked right. Online, a row's features were measured against its
batch-mates, so the score depended on who else was in the request, a single row
gave 0/0 = nan, and a batch of only high spenders was re-centered until it looked
average. This is training/serving skew (ML Test Score, monitoring test 3).
"""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class ChurnModel:
    """Standardize, then logistic regression fit by full-batch gradient descent."""

    def fit(self, X, y, lr=0.5, steps=800):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.mean_, self.std_ = X.mean(axis=0), X.std(axis=0)   # training statistics, kept for serving
        Z = self._standardize(X)
        self.w, self.b = np.zeros(X.shape[1]), 0.0
        for _ in range(steps):
            g = sigmoid(Z @ self.w + self.b) - y                 # d(mean log loss) / d(logit)
            self.w -= lr * Z.T @ g / len(y)
            self.b -= lr * g.mean()
        return self

    def _standardize(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.std_                      # FIX: the statistics learned at fit time

    def score(self, X):
        """Churn probability for each row of X, shape (n,)."""
        return sigmoid(self._standardize(X) @ self.w + self.b)


def make_data(n=4000, seed=0):
    """Tenure (months), monthly spend ($), support calls, discount (%): different scales."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([
        rng.gamma(2.0, 12.0, n),
        rng.lognormal(4.0, 0.5, n),
        rng.poisson(2.0, n).astype(float),
        rng.uniform(0, 30, n),
    ])
    logit = -0.06 * (X[:, 0] - 24) + 0.02 * (X[:, 1] - 60) + 0.5 * (X[:, 2] - 2) - 0.05 * (X[:, 3] - 15)
    y = (rng.uniform(size=n) < sigmoid(logit)).astype(float)
    return X, y


def auc(y, s):
    """Area under the ROC curve via the rank-sum (Mann-Whitney) formula; no ties expected."""
    ranks = np.empty(len(s))
    ranks[np.argsort(s)] = np.arange(1, len(s) + 1)
    n1 = y.sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


if __name__ == "__main__":
    X, y = make_data()
    model = ChurnModel().fit(X[:3000], y[:3000])
    X_te, y_te = X[3000:], y[3000:]
    print(f"offline AUC (whole test set in one batch): {auc(y_te, model.score(X_te)):.3f}")
    print(f"one customer, alone:            {model.score(X_te[:1])[0]:.3f}")
    print(f"same customer, in a batch of 8: {model.score(X_te[:8])[0]:.3f}")
