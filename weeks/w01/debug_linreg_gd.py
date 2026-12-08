"""Debug drill D2: linear regression by full-batch gradient descent.

Setting: fit y ~ X w + b on features with very different scales (one column is
in the thousands, one in the hundredths). The code standardizes the features,
runs gradient descent with the step size 1/L (L = the largest Hessian
eigenvalue), and maps the answer back to the original units.

Symptom: the loss falls smoothly and then flattens out far above the
closed-form optimum, and the coefficients disagree with np.linalg.lstsq.
Raising the learning rate past 2/L makes it diverge instead of converging
faster, and running 10x more iterations barely helps. Nothing crashes. Find
the one silent bug and fix it. Run `python weeks/w01/debug_linreg_gd.py`.
"""
import numpy as np


def standardize(X: np.ndarray):
    """Return (Z, mean, std) where every column of Z has mean 0 and std 1."""
    mean = X.mean(axis=0)
    std = X.std()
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
