"""Week 18 exercises: diffusion and flow matching.

Implement each function, then grade yourself:

    pytest weeks/w18 -q                    # all tests (exercises + debug drills)
    pytest weeks/w18 -k marginal_velocity  # one exercise
    python check.py weeks/w18              # the gate

Rules: PyTorch, NumPy and SciPy only. Read the docstring first: it states shapes,
dtypes, the source equation and the constraints. The exercises get harder as the
numbers go up.

Conventions (read these once):
    * DDPM (Ho et al. 2020): t = 1..T is an integer, t = 0 is data. Schedules are
      tensors of length T, so the value for step t lives at index t - 1.
    * Flow matching (Lipman et al. 2022): t in [0, 1] is continuous, t = 0 is noise
      x0 ~ N(0, I) and t = 1 is data x1. Velocity fields are called as v(x, t)
      with t a tensor of shape (B,).
Lecture notes: weeks/w18/notes.md. Paper guides: papers/ddpm.md, papers/flow-matching.md.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def _expand(v: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Reshape a (B,) tensor to (B, 1, ..., 1) so it broadcasts against `like`."""
    return v.reshape(v.shape[0], *([1] * (like.ndim - 1)))


# ---------------------------------------------------------------------------
# Exercise 1: the DDPM noise schedule
# ---------------------------------------------------------------------------
def ddpm_schedule(
    T: int = 1000, beta_1: float = 1e-4, beta_T: float = 0.02
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The linear DDPM schedule and its derived quantities (Ho et al. 2020, §2 and §4).

    Args:
        T: number of diffusion steps.
        beta_1, beta_T: first and last variance; the betas are linearly spaced between them.
    Returns:
        (betas, alphas, alpha_bars, posterior_var), each a float64 tensor of shape (T,),
        where index i holds the value for step t = i + 1:
            alphas[i]        = 1 - betas[i]
            alpha_bars[i]    = prod_{s <= t} alpha_s                      (eq. 4)
            posterior_var[i] = beta_tilde_t = (1 - abar_{t-1}) / (1 - abar_t) * beta_t   (eq. 7)
        with abar_0 = 1, so posterior_var[0] = 0.
    Notes: notes.md §2.
    """
    raise NotImplementedError("Exercise 1: ddpm_schedule")


# ---------------------------------------------------------------------------
# Exercise 2: jump straight to x_t (the forward process in closed form)
# ---------------------------------------------------------------------------
def q_sample(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, alpha_bars: torch.Tensor) -> torch.Tensor:
    """Sample x_t ~ q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I)   (DDPM eq. 4).

    Args:
        x0: (B, ...) clean data, any float dtype.
        t: (B,) integer steps in 1..T, one per example.
        noise: same shape as x0, standard normal.
        alpha_bars: (T,) cumulative products from ddpm_schedule (index t - 1 holds abar_t).
    Returns:
        x_t with the shape and dtype of x0: sqrt(abar_t) * x0 + sqrt(1 - abar_t) * noise.
    Constraints: no Python loop over the batch; one t per example, broadcast over the rest.
    Paper: papers/ddpm.md
    """
    raise NotImplementedError("Exercise 2: q_sample")


# ---------------------------------------------------------------------------
# Exercise 3: the forward-process posterior q(x_{t-1} | x_t, x_0)
# ---------------------------------------------------------------------------
def q_posterior(
    x0: torch.Tensor, xt: torch.Tensor, t: torch.Tensor, betas: torch.Tensor, alpha_bars: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and variance of q(x_{t-1} | x_t, x_0)   (DDPM eqs. 6-7).

        mu_tilde = sqrt(abar_{t-1}) beta_t / (1 - abar_t) * x0 + sqrt(alpha_t) (1 - abar_{t-1}) / (1 - abar_t) * xt
        beta_tilde = (1 - abar_{t-1}) / (1 - abar_t) * beta_t,   with abar_0 = 1.

    Args:
        x0, xt: (B, ...) float tensors of the same shape.
        t: (B,) integer steps in 1..T.
        betas, alpha_bars: (T,) schedule tensors (index t - 1 holds step t).
    Returns:
        (mean, var): mean has the shape of x0; var has shape (B, 1, ..., 1) so it broadcasts.
        Both in x0's dtype. At t = 1 the posterior is a point mass at x0: mean = x0, var = 0.
    Paper: papers/ddpm.md
    """
    raise NotImplementedError("Exercise 3: q_posterior")


# ---------------------------------------------------------------------------
# Exercise 4: one network, four parameterizations
# ---------------------------------------------------------------------------
def convert_prediction(pred, kind, xt, alpha, sigma, dalpha, dsigma) -> dict[str, torch.Tensor]:
    """Convert a network output between the four standard parameterizations.

    For a Gaussian path x_t = alpha x0 + sigma eps (eps ~ N(0, I)), a network can predict
    the noise eps, the clean data x0, the velocity v = dx_t/dt = dalpha x0 + dsigma eps
    (flow matching), or the conditional score -eps / sigma. Given any one of them and x_t,
    the other three follow (notes §3).

    Args:
        pred: (B, ...) the network output.
        kind: which quantity pred is: "eps", "x0", "v" or "score".
        xt: (B, ...) the noisy input.
        alpha, sigma, dalpha, dsigma: path coefficients and their time derivatives, as
            floats or tensors broadcastable to xt (for example (B, 1, 1, 1)).
    Returns:
        dict with keys "eps", "x0", "v", "score", each shaped like xt.
    Raises:
        ValueError for an unknown kind.
    Notes: for the linear path alpha = t, sigma = 1 - t this gives x0 = xt + (1 - t) v.
    """
    raise NotImplementedError("Exercise 4: convert_prediction")


# ---------------------------------------------------------------------------
# Exercise 5: the conditional flow-matching path and target (Lipman et al. 2022)
# ---------------------------------------------------------------------------
def cfm_path(
    x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor, sigma_min: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """The OT conditional path and its regression target (Lipman et al. 2022, eqs. 22-23).

        x_t = psi_t(x0) = (1 - (1 - sigma_min) t) x0 + t x1          (eq. 22)
        u_t = d/dt psi_t(x0) = x1 - (1 - sigma_min) x0                (the target in eq. 23)

    Args:
        x0: (B, ...) noise samples; x1: (B, ...) data samples; t: (B,) times in [0, 1].
        sigma_min: the std of p_1(x | x1); 0 gives the straight line (rectified flow / I-CFM).
    Returns:
        (x_t, u_t), both shaped like x1 and in x1's dtype.
    Paper: papers/flow-matching.md
    """
    raise NotImplementedError("Exercise 5: cfm_path")


# ---------------------------------------------------------------------------
# Exercise 6: fixed-step ODE solvers for sampling
# ---------------------------------------------------------------------------
@torch.no_grad()
def ode_solve(
    v: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    n_steps: int,
    method: str = "euler",
    t0: float = 0.0,
    t1: float = 1.0,
) -> tuple[torch.Tensor, int]:
    """Integrate dx/dt = v(x, t) from t0 to t1 with n_steps equal steps (h may be negative).

    Methods, with h = (t1 - t0) / n_steps and t_k = t0 + k h:
        "euler":    x + h v(x, t)                                                  1 evaluation / step
        "midpoint": x + h v(x + h/2 v(x, t), t + h/2)                              2
        "heun":     x + h/2 (k1 + k2), k1 = v(x, t), k2 = v(x + h k1, t + h)       2
        "rk4":      classical Runge-Kutta, x + h/6 (k1 + 2 k2 + 2 k3 + k4)          4
    v is always called with t as a tensor of shape (B,) (B = x.shape[0]) filled with the
    current time, in x's dtype and on x's device, as a neural network expects.

    Args:
        v: velocity field; x0: (B, ...) initial state; n_steps >= 1.
    Returns:
        (x_t1, nfe) with nfe the number of calls to v.
    Constraints: global error O(h) for Euler, O(h^2) for midpoint and Heun, O(h^4) for RK4.
    Raises: ValueError for an unknown method.
    """
    raise NotImplementedError("Exercise 6: ode_solve")


# ---------------------------------------------------------------------------
# Exercise 7: stochastic sampling with the same model (Euler-Maruyama)
# ---------------------------------------------------------------------------
@torch.no_grad()
def sde_sample(
    u: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    score: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    n_steps: int,
    sigma: float | Callable[[float], float],
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Simulate dX = [u_t(X) + sigma_t^2 / 2 * score_t(X)] dt + sigma_t dW from t = 0 to 1.

    This SDE has the same marginals p_t as the ODE dX = u_t(X) dt for every sigma_t >= 0
    (the "SDE extension trick", Holderrieth & Erives, Theorem 17). Discretize it with
    Euler-Maruyama on the grid t_k = k h, h = 1 / n_steps:
        x <- x + h (u + sigma^2/2 score) + sigma sqrt(h) z,   z ~ N(0, I) drawn with `generator`.

    Args:
        u, score: callables (x, t) -> tensor shaped like x; t is a (B,) tensor, as in Exercise 6.
        x0: (B, ...) samples from N(0, I).
        sigma: a float, or a function of the time t (a float) returning sigma_t.
    Returns:
        x at t = 1, shaped like x0. With sigma = 0 it is exactly Euler on the ODE.
    """
    raise NotImplementedError("Exercise 7: sde_sample")


# ---------------------------------------------------------------------------
# Exercise 8: minibatch optimal-transport pairing (OT-CFM)
# ---------------------------------------------------------------------------
def minibatch_ot_pairs(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Re-pair noise and data to minimize the total squared distance (Tong et al. 2023, OT-CFM).

    Solve the assignment problem: find the permutation perm minimizing
        sum_i || x0[perm[i]] - x1[i] ||^2
    exactly (scipy.optimize.linear_sum_assignment on the (B, B) cost matrix).

    Args:
        x0, x1: (B, ...) tensors with the same shape (flattened per example).
    Returns:
        perm: (B,) int64 tensor, a permutation of 0..B-1, so that (x0[perm], x1) are the pairs.
    """
    raise NotImplementedError("Exercise 8: minibatch_ot_pairs")


# ---------------------------------------------------------------------------
# Exercise 9: the exact marginal vector field of a finite dataset
# ---------------------------------------------------------------------------
def marginal_velocity(
    x: torch.Tensor, t: torch.Tensor | float, data: torch.Tensor, sigma_min: float = 0.0
) -> torch.Tensor:
    """The marginal velocity u_t(x) of flow matching when q(x1) is a finite dataset (FM eq. 8).

    With q = (1/N) sum_i delta(x1_i), the OT conditional path p_t(x | x1) = N(t x1, s_t^2 I),
    s_t = 1 - (1 - sigma_min) t, and conditional field u_t(x | x1) = (x1 - (1 - sigma_min) x) / s_t
    (eq. 21), the marginal field is the posterior-weighted average
        u_t(x) = sum_i w_i(x) u_t(x | x1_i),   w_i(x) = softmax_i( -||x - t x1_i||^2 / (2 s_t^2) ).
    This is what a perfectly trained network learns; integrating it reproduces the dataset.

    Args:
        x: (B, D) points; t: float or (B,) tensor of times in [0, 1); data: (N, D).
    Returns:
        (B, D) tensor in x's dtype.
    Constraints: numerically stable for t close to 1 and for far-away points (no nan or
        inf at t = 1 - 1e-6 with sigma_min = 0): work with logits, not raw exponentials.
        No Python loops over B or N.
    Paper: papers/flow-matching.md
    """
    raise NotImplementedError("Exercise 9: marginal_velocity")


# ---------------------------------------------------------------------------
# Exercise 10: the Frechet distance behind FID
# ---------------------------------------------------------------------------
def frechet_distance(mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray) -> float:
    """Frechet (2-Wasserstein) distance between N(mu1, sigma1) and N(mu2, sigma2) (Heusel et al. 2017).

        d^2 = ||mu1 - mu2||^2 + tr(sigma1) + tr(sigma2) - 2 tr( (sigma1^1/2 sigma2 sigma1^1/2)^1/2 )

    FID is this distance between Gaussian fits to Inception features of real and generated images.

    Args:
        mu1, mu2: (d,) float64 means; sigma1, sigma2: (d, d) symmetric positive semidefinite
            covariances, possibly singular (fewer samples than dimensions).
    Returns:
        A Python float >= 0 (up to rounding).
    Constraints: never take the square root of a non-symmetric matrix and never return nan
        or a complex number: use symmetric eigendecompositions (np.linalg.eigh) and clip the
        tiny negative eigenvalues that rounding creates.
    Notes: notes.md §7.
    """
    raise NotImplementedError("Exercise 10: frechet_distance")
