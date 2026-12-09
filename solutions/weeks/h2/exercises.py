"""Week H2 exercises: automatic differentiation beyond HW1. SOLUTIONS.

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
        o = Dual._lift(other)
        return Dual(self.primal + o.primal, self.tangent + o.tangent)

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.primal, -self.tangent)

    def __sub__(self, other):
        return self + (-Dual._lift(other))

    def __rsub__(self, other):
        return Dual._lift(other) + (-self)          # other - self, not self - other

    def __mul__(self, other):
        o = Dual._lift(other)
        # (a + a' eps)(b + b' eps) = ab + (a b' + a' b) eps: the product rule falls out
        return Dual(self.primal * o.primal, self.primal * o.tangent + self.tangent * o.primal)

    __rmul__ = __mul__

    def __truediv__(self, other):
        o = Dual._lift(other)
        q = self.primal / o.primal
        return Dual(q, (self.tangent - q * o.tangent) / o.primal)   # (a/b)' = (a' - (a/b) b') / b

    def __rtruediv__(self, other):
        return Dual._lift(other) / self

    def __pow__(self, other):
        if isinstance(other, Dual):                 # a**b = exp(b log a): needs a > 0
            return (other * self.log()).exp()
        c = float(other)
        if c == 0.0:
            return Dual(1.0, 0.0)
        # power rule; works for negative bases when c is an integer (no log involved)
        return Dual(self.primal ** c, c * self.primal ** (c - 1.0) * self.tangent)

    def __rpow__(self, other):                      # c ** self, c > 0
        c = float(other)
        p = c ** self.primal
        return Dual(p, p * math.log(c) * self.tangent)

    # Comparisons look at the value only: the branch taken is the one the primal takes.
    def __lt__(self, other):
        return self.primal < Dual._lift(other).primal

    def __le__(self, other):
        return self.primal <= Dual._lift(other).primal

    def __gt__(self, other):
        return self.primal > Dual._lift(other).primal

    def __ge__(self, other):
        return self.primal >= Dual._lift(other).primal

    def exp(self):
        e = math.exp(self.primal)
        return Dual(e, e * self.tangent)

    def log(self):
        return Dual(math.log(self.primal), self.tangent / self.primal)

    def sin(self):
        return Dual(math.sin(self.primal), math.cos(self.primal) * self.tangent)

    def cos(self):
        return Dual(math.cos(self.primal), -math.sin(self.primal) * self.tangent)

    def tanh(self):
        t = math.tanh(self.primal)
        return Dual(t, (1.0 - t * t) * self.tangent)

    def sqrt(self):
        s = math.sqrt(self.primal)
        return Dual(s, self.tangent / (2.0 * s))


def derivative(f: Callable, x: float) -> tuple[float, float]:
    """(f(x), f'(x)) for a scalar function f written with Dual-compatible operations.

    Seed the input with tangent 1 and read the tangent of the output. If f returns a
    plain number (a constant function), its derivative is 0.0. Both results are floats.
    """
    y = f(Dual(x, 1.0))
    if isinstance(y, Dual):
        return y.primal, y.tangent
    return float(y), 0.0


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
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    worst = 0.0
    for _ in range(n_probes):
        v = rng.standard_normal(x.shape)
        # x + eps * v makes a new array, so x itself is never touched
        jv = (np.asarray(f(x + eps * v)) - np.asarray(f(x - eps * v))) / (2.0 * eps)
        u = rng.standard_normal(np.shape(jv))
        numeric = float(np.sum(u * jv))
        analytic = float(np.sum(np.asarray(vjp(x, u)) * v))
        worst = max(worst, abs(numeric - analytic) / max(abs(numeric), abs(analytic), 1e-12))
    return worst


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
    d = [int(k) for k in dims]
    if len(d) < 2:
        raise ValueError("need at least one map: dims = [d0, d1, ...]")
    L = len(d) - 1
    forward = sum(d[k + 1] * d[k] * d[0] for k in range(1, L))        # J_{k+1} @ (d_k x d_0)
    reverse = sum(d[L] * d[k + 1] * d[k] for k in range(0, L - 1))    # (d_L x d_{k+1}) @ J_{k+1}
    # Matrix chain: A_1 = J_L, ..., A_L = J_1, so A_i has shape (p[i-1], p[i]) with p = d reversed.
    p = d[::-1]
    best = [[0] * (L + 1) for _ in range(L + 1)]
    for length in range(2, L + 1):
        for i in range(1, L - length + 2):
            j = i + length - 1
            best[i][j] = min(best[i][s] + best[s + 1][j] + p[i - 1] * p[s] * p[j] for s in range(i, j))
    return {"forward": forward, "reverse": reverse, "optimal": best[1][L]}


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
    a = [np.asarray(p, dtype=np.float64) for p in primals]
    t = [np.asarray(q, dtype=np.float64) for q in tangents]
    s = attrs.get("scalar")
    if op == "add":
        return a[0] + a[1], t[0] + t[1]
    if op == "mul":
        return a[0] * a[1], t[0] * a[1] + a[0] * t[1]                  # product rule
    if op == "div":
        out = a[0] / a[1]
        return out, (t[0] - out * t[1]) / a[1]
    if op == "add_scalar":
        return a[0] + s, t[0]
    if op == "mul_scalar":
        return a[0] * s, t[0] * s
    if op == "div_scalar":
        return a[0] / s, t[0] / s
    if op == "power_scalar":
        return a[0] ** s, s * a[0] ** (s - 1) * t[0]
    if op == "negate":
        return -a[0], -t[0]
    if op == "log":
        return np.log(a[0]), t[0] / a[0]
    if op == "exp":
        e = np.exp(a[0])
        return e, e * t[0]
    if op == "relu":
        return np.maximum(a[0], 0.0), t[0] * (a[0] > 0)
    if op == "matmul":
        return a[0] @ a[1], t[0] @ a[1] + a[0] @ t[1]                  # bilinear: one term per input
    if op == "summation":                                              # linear ops: apply the op to the tangent
        axes = attrs.get("axes")
        return np.sum(a[0], axis=axes), np.sum(t[0], axis=axes)
    if op == "broadcast_to":
        shape = tuple(attrs["shape"])
        return np.broadcast_to(a[0], shape).copy(), np.broadcast_to(t[0], shape).copy()
    if op == "reshape":
        shape = tuple(attrs["shape"])
        return a[0].reshape(shape), t[0].reshape(shape)
    if op == "transpose":
        axes = attrs.get("axes")
        i, j = (-2, -1) if axes is None else axes                      # needle: swap two axes only
        return np.swapaxes(a[0], i, j), np.swapaxes(t[0], i, j)
    raise ValueError(f"unknown op {op!r}")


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
    x = x.detach().requires_grad_(True)            # a fresh leaf: the caller's x is never touched
    with torch.enable_grad():
        (g,) = torch.autograd.grad(f(x), x, create_graph=True)
        if not g.requires_grad:                    # gradient doesn't depend on x: f is linear
            return torch.zeros_like(x).detach()
        (hv,) = torch.autograd.grad(g, x, grad_outputs=v, allow_unused=True)
    return torch.zeros_like(x).detach() if hv is None else hv.detach()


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
    gen = torch.Generator().manual_seed(seed)
    v = torch.randn(x.shape, generator=gen, dtype=x.dtype)
    v = v / v.norm()
    lam = 0.0
    for _ in range(iters):
        hv = hvp(f, x, v)
        lam = float((v * hv).sum())                # Rayleigh quotient of the unit v: keeps the sign
        n = hv.norm()
        if n == 0:
            break
        v = hv / n
    return lam, v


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
    w = w.detach()
    z, jv = torch.func.jvp(net, (w,), (v,))                                    # 1. forward mode
    _, hjv = torch.func.jvp(torch.func.grad(loss), (z.detach(),), (jv.detach(),))  # 2. output-space HVP
    _, vjp_fn = torch.func.vjp(net, w)
    (gv,) = vjp_fn(hjv)                                                        # 3. reverse mode
    return gv.detach()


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
    A_T = np.swapaxes(A, -1, -2)
    grad_b = np.linalg.solve(A_T, grad_x)                  # A^T grad_b = grad_x: backward-stable, no inverse
    grad_A = -grad_b @ np.swapaxes(x, -1, -2)              # outer product with the saved forward output
    return grad_A, grad_b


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
        return Jet(self.c + self._lift(other).c)

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.c)

    def __sub__(self, other):
        return Jet(self.c - self._lift(other).c)

    def __rsub__(self, other):
        return Jet(self._lift(other).c - self.c)

    def __mul__(self, other):
        o = self._lift(other)
        return Jet(np.convolve(self.c, o.c)[: len(self.c)])        # Cauchy product, truncated at t^K

    __rmul__ = __mul__

    def __truediv__(self, other):
        a, b = self.c, self._lift(other).c
        z = np.zeros_like(a)
        for k in range(len(a)):                                    # solve b * z = a for z, order by order
            z[k] = (a[k] - np.dot(z[:k], b[k:0:-1])) / b[0]
        return Jet(z)

    def __rtruediv__(self, other):
        return self._lift(other) / self

    def exp(self):
        x, K = self.c, len(self.c)
        y = np.zeros_like(x)
        y[0] = math.exp(x[0])
        for k in range(1, K):                                      # from y' = x' y
            j = np.arange(1, k + 1)
            y[k] = np.dot(j * x[1 : k + 1], y[k - 1 :: -1][:k]) / k
        return Jet(y)

    def log(self):
        x, K = self.c, len(self.c)
        y = np.zeros_like(x)
        y[0] = math.log(x[0])
        for k in range(1, K):                                      # from x y' = x'
            j = np.arange(1, k)
            y[k] = (x[k] - np.dot((k - j) * x[1:k], y[k - 1 : 0 : -1]) / k) / x[0]
        return Jet(y)

    def _sincos(self):
        x, K = self.c, len(self.c)
        s, c = np.zeros_like(x), np.zeros_like(x)
        s[0], c[0] = math.sin(x[0]), math.cos(x[0])
        for k in range(1, K):                                      # s' = x' c and c' = -x' s, together
            j = np.arange(1, k + 1)
            jx = j * x[1 : k + 1]
            s[k] = np.dot(jx, c[k - 1 :: -1][:k]) / k
            c[k] = -np.dot(jx, s[k - 1 :: -1][:k]) / k
        return Jet(s), Jet(c)

    def sin(self):
        return self._sincos()[0]

    def cos(self):
        return self._sincos()[1]


def taylor_derivatives(f: Callable, x0: float, order: int) -> np.ndarray:
    """[f(x0), f'(x0), ..., f^(order)(x0)] in one Taylor-mode pass.

    Seed x(t) = x0 + t (coefficients [x0, 1, 0, ..., 0]), run f on the Jet, and turn
    coefficients into derivatives: f^(k)(x0) = k! c_k.
    Returns: (order + 1,) float64 array.
    Notes: notes.md §8. JAX ships this as jax.experimental.jet.
    """
    seed = np.zeros(order + 1)
    seed[0] = x0
    if order >= 1:
        seed[1] = 1.0
    y = f(Jet(seed))
    c = y.c if isinstance(y, Jet) else np.r_[float(y), np.zeros(order)]
    return c * np.array([math.factorial(k) for k in range(order + 1)], dtype=np.float64)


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
    z = z_star.detach().requires_grad_(True)
    ps = tuple(p.detach().requires_grad_(True) for p in params)
    with torch.enable_grad():
        fz = f(z, *ps)                                             # one evaluation; its graph serves every VJP
    g0 = grad_z.detach()
    scale = max(1.0, float(g0.norm()))
    u = g0.clone()
    for _ in range(max_iter):
        (jtu,) = torch.autograd.grad(fz, z, grad_outputs=u, retain_graph=True)   # J_z^T u
        u_new = g0 + jtu
        done = float((u_new - u).norm()) <= tol * scale
        u = u_new
        if done:
            break
    else:
        raise RuntimeError(f"adjoint fixed point did not converge in {max_iter} iterations")
    grads = torch.autograd.grad(fz, ps, grad_outputs=u, allow_unused=True)       # J_theta^T u
    return tuple(torch.zeros_like(p) if g is None else g.detach() for p, g in zip(ps, grads))
