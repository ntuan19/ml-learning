"""Debug drill D2 (fixed): linear regression by full-batch gradient descent.

The bug: `std = X.std()` with no axis returns ONE number, the std of the whole
array, which is dominated by the column in the thousands. Dividing by it leaves
the columns with the same wildly different scales they started with (it only
rescales all of them together), so cond(A^T A) stays around 1e10 and gradient
descent, whose error shrinks like (1 - 1/kappa)^k, barely moves along the
low-curvature directions. Raising the step past 2/L diverges along the
high-curvature one. The back-transform w = theta / std still "works" with a
scalar, so nothing crashes. Fix: per-column statistics, X.std(axis=0)
(mean was already per-column). With it, cond(A^T A) is a few units and 2000
steps converge to machine precision.
"""
import numpy as np


def standardize(X: np.ndarray):
    """Return (Z, mean, std) where every column of Z has mean 0 and std 1."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)  # FIX: one std per column, shape (d,), not one for the whole array
    return (X - mean) / std, mean, std


def fit_gd(X: np.ndarray, y: np.ndarray, n_iters: int = 2000):
    """Gradient descent on the MSE (1/n)||A theta - y||^2 with A = [1, Z].

    Returns (w, b, losses) with w, b in the ORIGINAL feature units.
    """
    Z, mean, std = standardize(X)
    n, d = Z.shape
    A = np.column_stack([np.ones(n), Z])
    L = 2.0 / n * np.linalg.eigvalsh(A.T @ A).max()  # Lipschitz constant of the gradient
    theta = np.zeros(d + 1)
    losses = []
    for _ in range(n_iters):
        r = A @ theta - y
        losses.append(float(r @ r) / n)
        theta -= (1.0 / L) * (2.0 / n) * (A.T @ r)
    w = theta[1:] / std  # undo the scaling: y = b' + (x - mean)/std . w'
    b = theta[0] - mean @ w
    return w, b, np.array(losses)


def make_data(n: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3)) * np.array([1.0, 1e3, 1e-2]) + np.array([5.0, 2e3, 0.0])
    w_true = np.array([2.0, -3e-3, 150.0])
    y = X @ w_true + 4.0 + 0.1 * rng.normal(size=n)
    return X, y


if __name__ == "__main__":
    X, y = make_data()
    w, b, losses = fit_gd(X, y)
    A = np.column_stack([np.ones(len(X)), X])
    best = np.linalg.lstsq(A, y, rcond=None)[0]
    opt = float(np.mean((A @ best - y) ** 2))
    print(f"final GD loss {losses[-1]:.6f} vs optimal {opt:.6f}")
    print("GD    w, b:", w, b)
    print("lstsq w, b:", best[1:], best[0])
