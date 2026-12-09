"""Week H2 exercises: automatic differentiation beyond HW1.

Implement each function, then grade yourself:

    pytest weeks/h2 -q                 # all tests (exercises + debug drills)
    pytest weeks/h2 -k dual            # one exercise
    python check.py weeks/h2           # the gate

HW1 makes you write reverse mode (VJPs, topological sort, backward) inside
needle. These exercises cover what HW1 doesn't: forward mode (dual numbers and
JVP rules), checking gradients cheaply, what each mode costs, second-order
products (Hessian and Gauss-Newton), adjoints of solvers and fixed points, and
Taylor-mode higher derivatives. Rules: NumPy, SciPy and PyTorch only; read the
docstring first (shapes, dtypes, source equation, constraints). The exercises
get harder as the numbers go up.
Lecture notes: weeks/h2/notes.md. Paper guide: papers/autodiff-survey.md.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Exercise 1: forward mode with dual numbers
# ---------------------------------------------------------------------------
class Dual:
    """A dual number primal + tangent * eps with eps**2 = 0 (survey §3.1.1, eq. 5).

    Every operation must keep the invariant f(v + v' eps) = f(v) + f'(v) v' eps, so
    any program built from these operations computes its own derivative.

        x = Dual(2.0, 1.0)            # seed: dx/dx = 1
        y = x * x + 3 * x             # Dual(10.0, 7.0)

    Supports, with a Dual or a plain number on either side: +, -, *, /, unary -,
    and ** (Dual ** number for any base, including negative bases with integer
    exponents; number ** Dual and Dual ** Dual for positive bases). Comparisons
    <, <=, >, >= compare primals, so `if x > 1:` and `while` loops work.
    Methods: exp(), log(), sin(), cos(), tanh(), sqrt(), each returning a Dual.

    Attributes:
        primal: float, the value.
        tangent: float, the derivative carried along with it.
    Constraints: plain Python floats and the math module; no NumPy, no autograd.
    Paper: papers/autodiff-survey.md (eq. 5, Table 2). Notes: notes.md §2.
    """

    __slots__ = ("primal", "tangent")

    def __init__(self, primal: float, tangent: float = 0.0):
        self.primal = float(primal)
        self.tangent = float(tangent)

    @staticmethod
    def _lift(x) -> "Dual":
        """A plain number c becomes the constant c + 0 eps."""
        return x if isinstance(x, Dual) else Dual(x, 0.0)

    def __repr__(self) -> str:
        return f"Dual({self.primal!r}, {self.tangent!r})"

    def __add__(self, other):
        raise NotImplementedError("Exercise 1: Dual.__add__")

    __radd__ = __add__

    def __neg__(self):
        raise NotImplementedError("Exercise 1: Dual.__neg__")

    def __sub__(self, other):
        raise NotImplementedError("Exercise 1: Dual.__sub__")

    def __rsub__(self, other):
        raise NotImplementedError("Exercise 1: Dual.__rsub__")

    def __mul__(self, other):
        raise NotImplementedError("Exercise 1: Dual.__mul__")

    __rmul__ = __mul__

    def __truediv__(self, other):
        raise NotImplementedError("Exercise 1: Dual.__truediv__")

    def __rtruediv__(self, other):
        raise NotImplementedError("Exercise 1: Dual.__rtruediv__")

    def __pow__(self, other):
        raise NotImplementedError("Exercise 1: Dual.__pow__")

    def __rpow__(self, other):                      # c ** self, c > 0
        raise NotImplementedError("Exercise 1: Dual.__rpow__")

    # Comparisons look at the value only: the branch taken is the one the primal takes.
    def __lt__(self, other):
        raise NotImplementedError("Exercise 1: Dual.__lt__")

    def __le__(self, other):
        raise NotImplementedError("Exercise 1: Dual.__le__")

    def __gt__(self, other):
        raise NotImplementedError("Exercise 1: Dual.__gt__")

    def __ge__(self, other):
        raise NotImplementedError("Exercise 1: Dual.__ge__")

    def exp(self):
        raise NotImplementedError("Exercise 1: Dual.exp")

    def log(self):
        raise NotImplementedError("Exercise 1: Dual.log")

    def sin(self):
        raise NotImplementedError("Exercise 1: Dual.sin")

    def cos(self):
        raise NotImplementedError("Exercise 1: Dual.cos")

    def tanh(self):
        raise NotImplementedError("Exercise 1: Dual.tanh")

    def sqrt(self):
        raise NotImplementedError("Exercise 1: Dual.sqrt")


def derivative(f: Callable, x: float) -> tuple[float, float]:
    """(f(x), f'(x)) for a scalar function f written with Dual-compatible operations.

    Seed the input with tangent 1 and read the tangent of the output. If f returns a
    plain number (a constant function), its derivative is 0.0. Both results are floats.
    """
    raise NotImplementedError("Exercise 1: derivative")


# ---------------------------------------------------------------------------
# Exercise 2: a gradient check that costs 2 function calls per probe
# ---------------------------------------------------------------------------
def fast_gradcheck(
    f: Callable[[np.ndarray], np.ndarray],
    vjp: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x: np.ndarray,
    n_probes: int = 4,
    eps: float = 1e-6,
    seed: int = 0,
) -> float:
    """Check a hand-written VJP against finite differences, one random probe at a time.

    For each probe draw a direction v ~ N(0, I) shaped like x and a cotangent u ~ N(0, I)
    shaped like f(x), then compare two numbers that are equal when vjp is right:
        numeric  = u . (f(x + eps v) - f(x - eps v)) / (2 eps)     (central difference)
        analytic = vjp(x, u) . v                                    (= u^T J v)
    This is the dot-product test behind PyTorch's fast-mode gradcheck: a full Jacobian
    check needs one pass per input, this needs two calls of f per probe.

    Args:
        f: maps an x-shaped float64 array to an array (any shape, including scalar).
        vjp: vjp(x, u) returns J(x)^T u, shaped like x.
        x: float64 array of any shape. Must not be modified.
        n_probes: number of (u, v) pairs.
        eps: finite-difference step.
        seed: for np.random.default_rng; draw v, then u, for each probe in turn.
    Returns:
        The worst relative mismatch over the probes,
        |numeric - analytic| / max(|numeric|, |analytic|, 1e-12), as a float.
    Constraints: exactly 2 * n_probes calls to f and n_probes calls to vjp.
    Notes: notes.md §3.
    """
    raise NotImplementedError("Exercise 2: fast_gradcheck")


# ---------------------------------------------------------------------------
# Exercise 3: what forward, reverse and the best order cost
# ---------------------------------------------------------------------------
def jacobian_accumulation_cost(dims: Sequence[int]) -> dict[str, int]:
    """Multiply-add counts for forming the Jacobian of a chain of maps.

    The chain is R^{d0} -> R^{d1} -> ... -> R^{dL}; map k has Jacobian J_k of shape
    (d_k, d_{k-1}), and the full Jacobian is J = J_L ... J_2 J_1, shape (d_L, d_0).
    Multiplying an (a, b) matrix by a (b, c) matrix costs a*b*c.
        forward: start from J_1 and multiply on the left, J_2 J_1, then J_3 (J_2 J_1), ...
                 (forward mode carries d_0 tangent columns through every map)
        reverse: start from J_L and multiply on the right, J_L J_{L-1}, ...
                 (reverse mode carries d_L adjoint rows back through every map)
        optimal: the cheapest of all parenthesizations (the matrix-chain problem),
                 by dynamic programming in O(L^3).

    Args:
        dims: [d0, d1, ..., dL] with L >= 1, positive integers.
    Returns:
        {"forward": int, "reverse": int, "optimal": int}. A single map (L = 1) costs 0.
    Raises:
        ValueError if len(dims) < 2.
    Paper: survey §3.2 (forward costs n c ops(f), reverse m c ops(f)). Notes: notes.md §4.
    """
    raise NotImplementedError("Exercise 3: jacobian_accumulation_cost")


# ---------------------------------------------------------------------------
# Exercise 4: forward-mode rules (JVPs) for the needle op set
# ---------------------------------------------------------------------------
def needle_jvp(op: str, primals: tuple, tangents: tuple, **attrs) -> tuple[np.ndarray, np.ndarray]:
    """Forward-mode rule for one needle op: (output, output tangent).

    HW1 writes each op's gradient (a VJP). Here you write its JVP: given inputs a and
    their tangents a' (same shapes), return op(a) and d op(a)[a'] = J a'.

    Ops and attributes (semantics exactly as in needle's ops_mathematic.py):
        "add", "mul", "div"            two inputs of the same shape
        "add_scalar", "mul_scalar", "div_scalar", "power_scalar"   attr scalar: float
        "negate", "log", "exp", "relu"  one input
        "matmul"                       two inputs, batched with NumPy broadcasting (a @ b)
        "summation"                    attr axes: None (all), an int, or a tuple of ints
        "broadcast_to", "reshape"      attr shape: tuple
        "transpose"                    attr axes: None swaps the LAST TWO axes;
                                       a pair (i, j) swaps axes i and j (not np.transpose)
    Args:
        op: the op name above.
        primals: tuple of float64 arrays (one or two).
        tangents: tuple of arrays with the same shapes as primals.
    Returns:
        (out, out_tangent), float64 arrays of the output's shape.
    Raises:
        ValueError for an unknown op.
    Hint: a linear op (summation, broadcast_to, reshape, transpose, negate) is its own
    JVP; its VJP is its transpose, which is why summation and broadcast_to swap in HW1.
    Notes: notes.md §5.
    """
    raise NotImplementedError("Exercise 4: needle_jvp")


# ---------------------------------------------------------------------------
# Exercise 5: Hessian-vector products and the top Hessian eigenvalue
# ---------------------------------------------------------------------------
def hvp(f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """H v, the Hessian of the scalar f at x times v, by reverse-over-reverse.

    Take the gradient g(x) with create_graph=True (so g is itself differentiable),
    then differentiate <g(x), v> with respect to x (Pearlmutter 1994; survey §4.1).
    Cost: about two gradients; H (n x n) is never formed.

    Args:
        f: maps a tensor shaped like x to a scalar tensor.
        x: float64 tensor of any shape. It may or may not have requires_grad set.
        v: tensor shaped like x.
    Returns:
        A tensor shaped like x with no autograd history (requires_grad False).
    Constraints: leave x untouched (x.grad stays None, x.requires_grad unchanged).
        A function that is linear in x has H v = 0: return zeros, don't crash.
    Notes: notes.md §6.
    """
    raise NotImplementedError("Exercise 5: hvp")


def top_hessian_eigenvalue(
    f: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, iters: int = 100, seed: int = 0
) -> tuple[float, torch.Tensor]:
    """Largest-magnitude eigenvalue of the Hessian of f at x, by power iteration on hvp.

    Start from v ~ N(0, I) (torch.Generator seeded with `seed`), normalize, and repeat
    v <- H v / ||H v||. Report the Rayleigh quotient v^T H v of a unit v, which keeps
    the eigenvalue's sign (||H v|| would not).

    Returns:
        (lam, v): lam a float, v a unit-norm tensor shaped like x (sign arbitrary).
    Notes: notes.md §6. The build does this with your needle engine.
    """
    raise NotImplementedError("Exercise 5: top_hessian_eigenvalue")


# ---------------------------------------------------------------------------
# Exercise 6: Gauss-Newton vector products (forward then reverse)
# ---------------------------------------------------------------------------
def ggn_vp(
    net: Callable[[torch.Tensor], torch.Tensor],
    loss: Callable[[torch.Tensor], torch.Tensor],
    w: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    """G v for the generalized Gauss-Newton matrix G = J^T H_L J (Schraudolph 2002).

    For a loss L(w) = loss(net(w)), J = d net / d w (outputs x parameters) and H_L is the
    Hessian of `loss` with respect to the network output z = net(w). G drops the term of
    the full Hessian that involves the second derivatives of the network, so G is
    positive semidefinite whenever `loss` is convex in z (cross-entropy, squared error).
    K-FAC, Shampoo-style preconditioners and Sophia's Gauss-Newton estimator build on it.

    Do it in three matrix-free steps:
        1. J v        one forward-mode pass (torch.func.jvp)
        2. H_L (J v)  a Hessian-vector product of `loss` at z (cheap: z is small)
        3. J^T (...)  one reverse-mode pass (torch.func.vjp)
    Args:
        net: maps w (any shape) to the output z (any shape); pure (no side effects).
        loss: maps z to a scalar.
        w: float64 parameters; v: shaped like w.
    Returns:
        G v shaped like w, with no autograd history; w.grad stays None.
    Notes: notes.md §6.
    """
    raise NotImplementedError("Exercise 6: ggn_vp")


# ---------------------------------------------------------------------------
# Exercise 7: the adjoint of a linear solve
# ---------------------------------------------------------------------------
def solve_vjp(A: np.ndarray, x: np.ndarray, grad_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gradients of x = solve(A, b) with respect to A and b, given grad_x = dL/dx.

    From A x = b: dx = A^{-1}(db - dA x), so
        grad_b = A^{-T} grad_x            (one solve with the transpose)
        grad_A = -grad_b x^T
    Args:
        A: (..., n, n) float64, nonsingular (batch dims allowed).
        x: (..., n, k) the forward solution; grad_x: (..., n, k).
    Returns:
        (grad_A, grad_b) with the shapes of A and b = (..., n, k).
    Constraints: one np.linalg.solve with A transposed (swap the last two axes);
        never call np.linalg.inv or pinv. Reuse x: don't solve the forward system again.
    Notes: notes.md §7. PyTorch's linalg_solve backward does exactly this.
    """
    raise NotImplementedError("Exercise 7: solve_vjp")


# ---------------------------------------------------------------------------
# Exercise 8: Taylor mode (higher derivatives in one pass)
# ---------------------------------------------------------------------------
class Jet:
    """A truncated Taylor polynomial x(t) = c[0] + c[1] t + ... + c[K] t^K.

    Pushing x(t) = x0 + t through a function f gives f(x(t)), whose coefficients are
    f^(k)(x0) / k!. Each operation maps input coefficients to output coefficients in
    O(K^2) work, so all K derivatives cost one pass, not K nested passes (nesting
    first-order AD K times costs exponentially more in K for general programs).

    Supports, with a Jet or a plain number on either side: +, -, *, /, unary -.
    Methods exp(), log(), sin(), cos(). Recurrences for k >= 1 (notes.md §8):
        product   z = a b:   z_k = sum_{j=0..k} a_j b_{k-j}                (Cauchy product)
        quotient  z = a / b: z_k = (a_k - sum_{j=0..k-1} z_j b_{k-j}) / b_0
        exp       y = e^x:   y_k = (1/k) sum_{j=1..k} j x_j y_{k-j}
        log       y = log x: y_k = (x_k - (1/k) sum_{j=1..k-1} (k-j) x_j y_{k-j}) / x_0
        sin, cos  s_k = (1/k) sum_{j=1..k} j x_j c_{k-j},  c_k = -(1/k) sum_{j=1..k} j x_j s_{k-j}
    Attributes:
        c: (K+1,) float64 array of coefficients. Two Jets in one operation have the same K.
    Constraints: NumPy only, no autograd.
    """

    def __init__(self, coeffs):
        self.c = np.array(coeffs, dtype=np.float64)

    def _lift(self, x) -> "Jet":
        if isinstance(x, Jet):
            return x
        c = np.zeros_like(self.c)
        c[0] = x
        return Jet(c)

    def __add__(self, other):
        raise NotImplementedError("Exercise 8: Jet.__add__")

    __radd__ = __add__

    def __neg__(self):
        raise NotImplementedError("Exercise 8: Jet.__neg__")

    def __sub__(self, other):
        raise NotImplementedError("Exercise 8: Jet.__sub__")

    def __rsub__(self, other):
        raise NotImplementedError("Exercise 8: Jet.__rsub__")

    def __mul__(self, other):
        raise NotImplementedError("Exercise 8: Jet.__mul__")

    __rmul__ = __mul__

    def __truediv__(self, other):
        raise NotImplementedError("Exercise 8: Jet.__truediv__")

    def __rtruediv__(self, other):
        raise NotImplementedError("Exercise 8: Jet.__rtruediv__")

    def exp(self):
        raise NotImplementedError("Exercise 8: Jet.exp")

    def log(self):
        raise NotImplementedError("Exercise 8: Jet.log")

    def sin(self):
        raise NotImplementedError("Exercise 8: Jet.sin")

    def cos(self):
        raise NotImplementedError("Exercise 8: Jet.cos")


def taylor_derivatives(f: Callable, x0: float, order: int) -> np.ndarray:
    """[f(x0), f'(x0), ..., f^(order)(x0)] in one Taylor-mode pass.

    Seed x(t) = x0 + t (coefficients [x0, 1, 0, ..., 0]), run f on the Jet, and turn
    coefficients into derivatives: f^(k)(x0) = k! c_k.
    Returns: (order + 1,) float64 array.
    Notes: notes.md §8. JAX ships this as jax.experimental.jet.
    """
    raise NotImplementedError("Exercise 8: taylor_derivatives")


# ---------------------------------------------------------------------------
# Exercise 9: differentiating through a fixed point (implicit function theorem)
# ---------------------------------------------------------------------------
def implicit_fixed_point_grad(
    f: Callable[..., torch.Tensor],
    z_star: torch.Tensor,
    params: Sequence[torch.Tensor],
    grad_z: torch.Tensor,
    tol: float = 1e-10,
    max_iter: int = 1000,
) -> tuple[torch.Tensor, ...]:
    """Gradients of a loss through z* = f(z*, *params), without unrolling the solver.

    Differentiating z* = f(z*, theta) gives dz* = J_z dz* + J_theta dtheta, so
    dz*/dtheta = (I - J_z)^{-1} J_theta. For the adjoint, solve
        u = grad_z + J_z^T u                      (a linear fixed point in u)
    by iterating it with vector-Jacobian products, then return grad_theta = J_theta^T u.
    This is the backward pass of deep equilibrium models (Bai et al. 2019) and of
    implicit layers in general: memory doesn't grow with the number of solver steps.

    Args:
        f: f(z, *params) -> tensor shaped like z.
        z_star: a fixed point of f (already solved, any shape).
        params: tensors theta_1, ..., theta_P.
        grad_z: dL/dz*, shaped like z_star.
        tol: stop when ||u_new - u|| <= tol * max(1, ||grad_z||).
        max_iter: raise RuntimeError if not converged by then.
    Returns:
        Tuple of P tensors (dL/dtheta_p), shaped like the params, with no autograd
        history. Don't change z_star, params or their .grad.
    Constraints: evaluate f once and reuse its graph for every VJP
        (torch.autograd.grad with retain_graph=True). Never form J_z.
    Notes: notes.md §7.
    """
    raise NotImplementedError("Exercise 9: implicit_fixed_point_grad")
