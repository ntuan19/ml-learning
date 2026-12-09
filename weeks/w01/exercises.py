"""Week 1 exercises: linear algebra, matrix calculus, NumPy.

Implement each function, then grade yourself:

    pytest weeks/w01 -q              # all tests (exercises + debug drills)
    pytest weeks/w01 -k pca_svd      # one exercise
    python check.py weeks/w01        # the gate

Rules: NumPy and SciPy only (PyTorch appears in the tests as a reference, not
here). Read the docstring first: it states shapes, dtypes, the source equation
and the constraints. The exercises get harder as the numbers go up.
Lecture notes: weeks/w01/notes.md. Paper guide: papers/matrix-calculus.md.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.linalg import solve_triangular  # noqa: F401  (you will want it for Exercise 4)


# ---------------------------------------------------------------------------
# Exercise 1: orthogonal projection onto a column space
# ---------------------------------------------------------------------------
def project(b: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthogonally project b onto the column space of A.

    Args:
        b: (m,) float64 vector.
        A: (m, n) float64 matrix with full column rank, n <= m.
    Returns:
        (p, r) with p the projection of b onto col(A) and r = b - p, both (m,).
        r is orthogonal to every column of A: A.T @ r is zero to working precision,
        even when A is ill-conditioned (cond(A) ~ 1e8).
    Constraints:
        Compute p = Q (Q^T b) from the reduced QR factorization (np.linalg.qr).
        Never form inv(A.T @ A): it squares the condition number.
    Notes: notes.md §2 (projections) and §3 (conditioning).
    """
    raise NotImplementedError("Exercise 1: project")


# ---------------------------------------------------------------------------
# Exercise 2: central-difference Jacobian (your gradient checker)
# ---------------------------------------------------------------------------
def numerical_jacobian(
    f: Callable[[np.ndarray], np.ndarray | float], x: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """Central-difference Jacobian J[i, j] = d f_i / d x_j at x.

    Args:
        f: maps an (n,) float64 array to an (m,) array or to a scalar (then m = 1).
        x: (n,) point. Must not be modified. Work in float64: an integer array
            would round x + eps * e_j back to x and give a silent zero Jacobian.
        eps: step size.
    Returns:
        (m, n) float64 array, column j = (f(x + eps e_j) - f(x - eps e_j)) / (2 eps).
        The truncation error is O(eps^2) for smooth f (a forward difference is only O(eps)).
    Notes: notes.md §5 (checking every derivative numerically).
    """
    raise NotImplementedError("Exercise 2: numerical_jacobian")


# ---------------------------------------------------------------------------
# Exercise 3: numerical rank and null space from the SVD
# ---------------------------------------------------------------------------
def rank_and_nullspace(A: np.ndarray, rtol: float | None = None) -> tuple[int, np.ndarray]:
    """Numerical rank of A and an orthonormal basis of its null space, via the SVD.

    Args:
        A: (m, n) float64 matrix (any shape, any rank).
        rtol: singular values <= rtol * sigma_max count as zero. Default
            max(m, n) * machine epsilon, the same rule as np.linalg.matrix_rank.
    Returns:
        (r, N): r is an int; N is (n, n - r) with N.T @ N = I and A @ N ~ 0.
        Rank-nullity holds by construction: r + N.shape[1] == n.
    Notes: notes.md §3 (rank) and §4 (SVD).
    """
    raise NotImplementedError("Exercise 3: rank_and_nullspace")


# ---------------------------------------------------------------------------
# Exercise 4: least squares via QR (never the normal equations)
# ---------------------------------------------------------------------------
def lstsq_qr(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares solution argmin_w ||X w - y||_2 via the reduced QR of X.

    Args:
        X: (n, d) float64 with full column rank, n >= d.
        y: (n,) or (n, k) float64 (k right-hand sides).
    Returns:
        w: (d,) or (d, k) float64.
    Constraints:
        Never form X.T @ X. Factor X = QR, then solve the triangular system
        R w = Q^T y by back substitution (scipy.linalg.solve_triangular).
        The error then grows like cond(X), not cond(X)^2.
    Notes: notes.md §3 and §6.1.
    """
    raise NotImplementedError("Exercise 4: lstsq_qr")


# ---------------------------------------------------------------------------
# Exercise 5: the softmax Jacobian, batched and stable
# ---------------------------------------------------------------------------
def softmax_jacobian(z: np.ndarray) -> np.ndarray:
    """Jacobian of s = softmax(z) over the last axis: J[..., i, j] = d s_i / d z_j.

    Args:
        z: (..., k) float64, any number of leading batch dimensions.
    Returns:
        (..., k, k) float64 with J = diag(s) - s s^T for each batch element.
    Constraints:
        Stable for entries of size 1e3 (no overflow, no nan). No Python loops
        over the batch: use broadcasting.
    Derivation: notes.md §5.2.
    """
    raise NotImplementedError("Exercise 5: softmax_jacobian")


# ---------------------------------------------------------------------------
# Exercise 6: one ReLU neuron under MSE (Parr & Howard 2018, sections 5-6)
# ---------------------------------------------------------------------------
def relu_neuron_grad(
    w: np.ndarray, b: float, X: np.ndarray, y: np.ndarray
) -> tuple[float, np.ndarray, float]:
    """Loss and gradients of one ReLU neuron under mean squared error.

    activation_i = max(0, w . x_i + b),   C = (1/N) sum_i (y_i - activation_i)^2

    Args:
        w: (d,) float64 weights.  b: float bias.
        X: (N, d) float64 inputs, one row per sample.  y: (N,) float64 targets.
    Returns:
        (C, dC_dw, dC_db): C is a float, dC_dw has shape (d,) (the transpose of the
        paper's row vector), dC_db is a float.
        Use the paper's convention d max(0, z)/dz = 0 at z = 0.
    Constraints: vectorized over samples (no Python loop over N).
    Paper: papers/matrix-calculus.md (sections 5, 6.1, 6.2).
    """
    raise NotImplementedError("Exercise 6: relu_neuron_grad")


# ---------------------------------------------------------------------------
# Exercise 7: power iteration for the dominant eigenpair
# ---------------------------------------------------------------------------
def power_iteration(
    A: np.ndarray, num_iters: int = 10_000, tol: float = 1e-10, seed: int = 0
) -> tuple[float, np.ndarray]:
    """Dominant eigenpair (largest |lambda|) of a symmetric matrix by power iteration.

    Args:
        A: (n, n) float64 symmetric matrix with |lambda_1| > |lambda_2|.
        num_iters: maximum number of iterations.
        tol: stop when ||A v - lam v|| <= tol * |lam|.
        seed: seed for the random start vector (np.random.default_rng(seed)).
    Returns:
        (lam, v): lam = v^T A v (the Rayleigh quotient; it keeps its sign, so a
        dominant eigenvalue of -5 is returned as -5.0) and v a unit vector, with the
        sign fixed so that the entry of largest absolute value is positive.
    Notes: notes.md §4. The error shrinks like |lambda_2 / lambda_1|^k.
    """
    raise NotImplementedError("Exercise 7: power_iteration")


# ---------------------------------------------------------------------------
# Exercise 8: PCA via the SVD of the centered data
# ---------------------------------------------------------------------------
def pca_svd(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """PCA via the thin SVD of the centered data matrix.

    Args:
        X: (n, d) float64 data, one row per sample.
        k: number of components, 1 <= k <= min(n, d).
    Returns:
        (components, explained_variance, explained_variance_ratio, scores):
          components (k, d): the top-k right singular vectors of X - mean, as rows.
          explained_variance (k,): S**2 / (n - 1), the top eigenvalues of the sample covariance.
          explained_variance_ratio (k,): explained_variance / total variance (all directions).
          scores (n, k): (X - mean) @ components.T.
        Sign convention (sklearn's svd_flip with u_based_decision=False): in each
        component the entry of largest absolute value is positive.
    Constraints: no covariance matrix and no eigh. Use np.linalg.svd(..., full_matrices=False).
    Notes: notes.md §7 (PCA = top singular vectors).
    """
    raise NotImplementedError("Exercise 8: pca_svd")


# ---------------------------------------------------------------------------
# Exercise 9: the whole ridge path from one SVD
# ---------------------------------------------------------------------------
def ridge_path_svd(X: np.ndarray, y: np.ndarray, lambdas: np.ndarray) -> np.ndarray:
    """Ridge solutions for many regularization strengths from ONE SVD.

    w(lam) = argmin_w ||X w - y||^2 + lam ||w||^2 = V diag(s / (s^2 + lam)) U^T y

    Args:
        X: (n, d) float64 of any rank (wide, tall or rank-deficient).
        y: (n,) float64.
        lambdas: (L,) float64, every entry >= 0.
    Returns:
        W: (L, d) float64 with W[i] = w(lambdas[i]). For lam = 0 return the
        minimum-norm least-squares solution, pinv(X) @ y, treating singular values
        <= max(n, d) * eps * s_max as zero.
    Constraints: exactly one call to np.linalg.svd and no Python loop over
    lambdas (broadcast a (L, 1) array against the (r,) singular values).
    Notes: notes.md §6.4.
    """
    raise NotImplementedError("Exercise 9: ridge_path_svd")


# ---------------------------------------------------------------------------
# Exercise 10: backward pass of a broadcasting matmul
# ---------------------------------------------------------------------------
def matmul_backward(
    A: np.ndarray, B: np.ndarray, grad_C: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Backward pass (vector-Jacobian product) of C = A @ B under NumPy broadcasting.

    Args:
        A: (..., m, k) float64 with at least 2 dims.
        B: (..., k, n) float64 with at least 2 dims. Batch dims broadcast as in np.matmul.
        grad_C: (..., m, n) = dL/dC, with the broadcast batch shape.
    Returns:
        (grad_A, grad_B) with exactly A.shape and B.shape:
          grad_A = grad_C @ B^T and grad_B = A^T @ grad_C (transposes of the last two
          axes), each summed over the batch dimensions that broadcasting created or stretched.
    Derivation: notes.md §5.3 (dL = tr(G^T dC)).
    """
    raise NotImplementedError("Exercise 10: matmul_backward")
