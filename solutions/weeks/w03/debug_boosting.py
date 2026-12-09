"""Debug drill D2: gradient boosting for squared error, from scratch.

Setting: Friedman's gradient boosting with regression trees. Start from the
mean, then each round fits a small tree to the negative gradient of
1/2 (y - F)^2, which is the residual y - F, and adds learning_rate x tree.

Symptom: the training MSE falls nicely for about the first 1/learning_rate
rounds (10 here), then turns around and climbs; by round 100 it is worse than
the constant model it started from. More trees make it worse, a smaller
learning rate only delays the turn, and staged predictions drift away from
sklearn's GradientBoostingRegressor with the same settings after the first
round. Nothing crashes. Find the one silent bug and fix it. Run
`python weeks/w03/debug_boosting.py`.

Solution: the residual was computed from the initial prediction F0, not the current F.
"""
import numpy as np
from sklearn.tree import DecisionTreeRegressor


class Boost:
    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1, max_depth: int = 2):
        self.n_estimators, self.learning_rate, self.max_depth = n_estimators, learning_rate, max_depth

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Boost":
        self.init_ = float(np.mean(y))
        F0 = np.full(len(y), self.init_)
        F = F0.copy()
        self.trees_, self.train_mse_ = [], []
        for _ in range(self.n_estimators):
            # The fix: the negative gradient must be taken at the CURRENT model F, every
            # round. With y - F0 every tree fit the same first-round residual, so F
            # walked F0 + m * lr * tree(x) straight past the target once m * lr > 1.
            residual = y - F
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=0).fit(X, residual)
            F += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
            self.train_mse_.append(float(np.mean((y - F) ** 2)))
        return self

    def staged_predict(self, X: np.ndarray):
        F = np.full(len(X), self.init_)
        for tree in self.trees_:
            F = F + self.learning_rate * tree.predict(X)
            yield F

    def predict(self, X: np.ndarray) -> np.ndarray:
        *_, last = self.staged_predict(X)
        return last


def make_data(n: int = 300, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, size=(n, 4))
    y = np.sin(X[:, 0]) * 2 + X[:, 1] ** 2 - X[:, 2] + 0.3 * rng.normal(size=n)
    return X, y


if __name__ == "__main__":
    X, y = make_data()
    model = Boost().fit(X, y)
    mse = model.train_mse_
    print(f"start {np.var(y):.3f}  round 10 {mse[9]:.3f}  round 30 {mse[29]:.3f}  round 100 {mse[-1]:.3f}")
