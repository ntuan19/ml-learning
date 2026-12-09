# Week H2 lecture notes · DL Systems I: the needle autograd framework

These notes are the lessons. Read them alongside DLSys Lectures 4–5 and the Baydin et al. survey ([paper guide](../../papers/autodiff-survey.md)). Every code block runs on its own with `~/ml-env/bin/python`, and every number in the text came from running it. Section numbers match the exercise docstrings.

---

## 0. Learning objectives

By Sunday you can:

1. Explain why automatic differentiation is neither numerical nor symbolic differentiation, and reproduce Tables 2 and 3 of the survey (forward and reverse mode on $y = \ln x_1 + x_1x_2 - \sin x_2$) by hand.
2. Implement forward mode twice, as dual numbers and as JVP rules for every needle op, and say why a linear op is its own JVP while its VJP is its transpose.
3. Count what forward mode, reverse mode and the best bracketing cost for a chain of Jacobians, and pick the right mode from the shapes alone.
4. Build second-order quantities from first-order ones: a Hessian-vector product by reverse-over-reverse, a Gauss–Newton product by forward-then-reverse, and the top Hessian eigenvalue by power iteration.
5. Derive and implement the adjoints of a linear solve and of a fixed point (the implicit function theorem), and higher derivatives in one pass with Taylor mode.
6. Finish DLSys HW0 and HW1, then use your own needle to train MNIST to ≤ 2.1% test error and measure its sharpness within 5% of a float64 reference.

## 1. Three ways to get a derivative

Suppose a program computes $f:\mathbb{R}^n \to \mathbb{R}^m$ and you want its derivative. There are three options, and only one of them scales.

**Numerical differentiation** perturbs the input and watches the output. The forward difference $(f(x + h) - f(x))/h$ has truncation error $\tfrac{h}{2}f''(x)$, so it's first-order accurate. The central difference $(f(x+h) - f(x-h))/(2h)$ cancels the even terms of the Taylor series and has error $\tfrac{h^2}{6}f'''(x)$ (survey eq. 2). Both also suffer rounding: you subtract two nearly equal numbers and divide by a small one, so a relative rounding error $u$ (about $10^{-16}$ in float64, $6\times10^{-8}$ in float32) becomes about $u/h$. Worse, a full gradient needs $n$ or $2n$ evaluations of $f$. That's fine for checking code, hopeless for training a model with $10^9$ parameters.

**Symbolic differentiation** manipulates expressions, as a computer algebra system does. It's exact, but the expressions swell: the survey's Table 1 iterates the logistic map $l_{n+1} = 4l_n(1 - l_n)$ and shows the symbolic derivative of $l_n$ growing much faster than $l_n$ itself, because shared subexpressions get copied instead of reused (Figure 2 compares all the approaches on $l_4$). It also can't handle a `while` loop whose trip count depends on the data.

**Automatic differentiation (AD)** applies the chain rule to the *program*, one elementary operation at a time, with numbers rather than formulas. It's exact up to floating point, it reuses every intermediate value, and it differentiates control flow for free because it only ever sees the operations that actually ran. An analogy: numerical differentiation is measuring a slope by walking up the hill; symbolic differentiation is writing the hill's equation and differentiating the formula; AD is a hiker who carries a slope meter and reads it at every step of the path actually taken.

Worked example: $f = \sin$ at $x = 1$ with $h = 10^{-5}$.

```python
import math
x, h = 1.0, 1e-5
fwd = (math.sin(x + h) - math.sin(x)) / h - math.cos(x)
cen = (math.sin(x + h) - math.sin(x - h)) / (2 * h) - math.cos(x)
assert abs(fwd + 0.5 * h * math.sin(x)) < 1e-9          # error ~ -(h/2) sin(1) = -4.2e-6
assert abs(cen) < 2e-11                                  # error ~ (h^2/6) cos(1) + rounding ~ 1e-11
```

The forward difference is off by $4.2\times10^{-6}$; the central one by $1.1\times10^{-11}$. Exercise 2 uses central differences for exactly this reason.

## 2. Forward mode and dual numbers

Write the program as an **evaluation trace**: inputs $v_{1-n},\dots,v_0$, then intermediate variables $v_1, v_2, \dots$, each one elementary operation applied to earlier ones, and outputs at the end (survey §3: the left half of Table 2 is this trace, also called a Wengert list, and Figure 4 draws it as a graph). Forward mode attaches to every $v_i$ a **tangent** $\dot v_i = \partial v_i/\partial x_j$ for a chosen input $x_j$ and pushes it forward with the local derivative of each operation: if $v_i = \phi(v_a, v_b)$, then $\dot v_i = \tfrac{\partial\phi}{\partial v_a}\dot v_a + \tfrac{\partial\phi}{\partial v_b}\dot v_b$.

Seeding $\dot x = r$ instead of a unit vector gives the **Jacobian-vector product** (JVP) $J_f r$ in one pass (survey eq. 4). One forward pass gives one column of $J$, so the whole Jacobian takes $n$ passes.

**Dual numbers** make this an algebra. Take numbers $v + \dot v\varepsilon$ with $\varepsilon^2 = 0$. Then $(v + \dot v\varepsilon)(u + \dot u\varepsilon) = vu + (v\dot u + \dot vu)\varepsilon$: the product rule appears by itself. For any smooth $f$, Taylor expansion stops after one term:

$$f(v + \dot v\varepsilon) = f(v) + f'(v)\,\dot v\,\varepsilon \tag{5}$$

So if every elementary operation respects eq. (5), every composition does too (the chain rule falls out of applying (5) twice), and evaluating $f$ at $x + 1\varepsilon$ returns $f(x) + f'(x)\varepsilon$. In Python this is operator overloading: a `Dual` class whose `__mul__`, `exp` and so on carry the tangent along. That's Exercise 1. Comparisons look only at the primal, so `if x > 1:` takes the branch the real number takes and the derivative is that branch's derivative.

Worked example (survey Table 2): $y = \ln x_1 + x_1x_2 - \sin x_2$ at $(2, 5)$, seeded with $\dot x_1 = 1$, $\dot x_2 = 0$:

| Primal | Tangent |
|---|---|
| $v_1 = \ln 2 = 0.693$ | $\dot v_1 = 1/2$ |
| $v_2 = 2\cdot5 = 10$ | $\dot v_2 = 1\cdot5 + 2\cdot0 = 5$ |
| $v_3 = \sin 5 = -0.959$ | $\dot v_3 = \cos5\cdot0 = 0$ |
| $y = v_1 + v_2 - v_3 = 11.652$ | $\dot y = 0.5 + 5 - 0 = 5.5$ |

```python
import math

class D:                                       # a minimal dual number, for this block only
    def __init__(s, p, t=0.0): s.p, s.t = p, t
    def __add__(s, o): return D(s.p + o.p, s.t + o.t)
    def __sub__(s, o): return D(s.p - o.p, s.t - o.t)
    def __mul__(s, o): return D(s.p * o.p, s.p * o.t + s.t * o.p)
    def log(s): return D(math.log(s.p), s.t / s.p)
    def sin(s): return D(math.sin(s.p), math.cos(s.p) * s.t)

y = D(2.0, 1.0).log() + D(2.0, 1.0) * D(5.0) - D(5.0).sin()
assert abs(y.p - 11.652) < 1e-3 and y.t == 5.5
```

A trap the survey warns about (§5): **perturbation confusion**. If you nest derivatives, say $\tfrac{d}{dx}\big[x\cdot\tfrac{d}{dy}(x + y)\big]$, both levels use the same $\varepsilon$ unless you tag them, and the inner derivative leaks into the outer one. Correct answer: the inner derivative is 1, so the result is $\tfrac{d}{dx}x = 1$; an untagged implementation returns 2. JAX and PyTorch's forward AD keep the levels apart with tags ("levels"); your `Dual` doesn't, so don't nest it.

## 3. Reverse mode, VJPs, and how to check them

Reverse mode runs the trace forward once, storing intermediates, then sweeps backward carrying **adjoints** $\bar v_i = \partial y/\partial v_i$. Each operation sends its adjoint to its inputs: if $v_i = \phi(v_a, v_b)$, then $\bar v_a \mathrel{+}= \bar v_i\,\partial\phi/\partial v_a$. The `+=` is the multivariable chain rule: a variable used twice collects contributions from both uses (survey §3.2). Seeding $\bar y = r$ gives the **vector-Jacobian product** (VJP) $J_f^\top r$, one row of $J$ per pass. For a scalar loss, one pass gives the whole gradient.

Survey Table 3 runs the same function in reverse: $\bar x_1 = 1/x_1 + x_2 = 5.5$ (matches forward mode) and $\bar x_2 = x_1 - \cos x_2 = 2 - \cos 5 = 1.716$. Note that $x_2$ is used twice, in $v_2 = x_1x_2$ and in $v_3 = \sin x_2$, and $y = v_1 + v_2 - v_3$. So $\bar v_2 = 1$ and $\bar v_3 = -1$, and $\bar x_2$ collects two contributions: $\bar v_2\cdot x_1 = 2$ and $\bar v_3\cdot\cos x_2 = -\cos 5$. Their sum is $1.716$.

This is what HW1 builds. Each needle `TensorOp` has a `compute` (the forward, on NDArrays) and a `gradient(out_grad, node)` that returns one VJP per input, written **with needle ops** so the backward pass is itself a graph. `find_topo_sort` orders the nodes, and `compute_gradient_of_variables` walks them in reverse, summing the partial adjoints of each node before passing them on.

**Checking a VJP cheaply.** HW1's `gradient_check` perturbs every input entry: $2n$ evaluations. The **dot-product test** needs two. Pick random $v$ (input-shaped) and $u$ (output-shaped). Then

$$u^\top\!\left(\frac{f(x + \epsilon v) - f(x - \epsilon v)}{2\epsilon}\right) \approx u^\top J v = (J^\top u)^\top v .$$

The left side uses only $f$; the right side uses only your VJP. If they agree for a few random pairs, your VJP is right with high probability, because a wrong VJP would have to be wrong only in directions orthogonal to random vectors. This is PyTorch's fast-mode `gradcheck` (Exercise 2), and a classic test in adjoint codes for weather and fluid models.

## 4. What each mode costs

A network is a chain $\mathbb{R}^{d_0} \to \mathbb{R}^{d_1} \to \dots \to \mathbb{R}^{d_L}$ with Jacobians $J_k$ of shape $(d_k, d_{k-1})$, so the full Jacobian is the matrix product $J = J_L\cdots J_1$. Count multiply-adds, with $(a\times b)(b\times c)$ costing $abc$.

- **Forward mode** multiplies from the right end: $J_2J_1$, then $J_3(J_2J_1)$, … It carries $d_0$ tangent columns through every map: cost $\sum_{k=1}^{L-1} d_{k+1}d_kd_0$.
- **Reverse mode** multiplies from the left end: $J_LJ_{L-1}$, then $(J_LJ_{L-1})J_{L-2}$, … It carries $d_L$ adjoint rows back: cost $\sum_{k=0}^{L-2} d_Ld_{k+1}d_k$.

The survey states the same thing per evaluation: forward mode costs $n\,c\,\mathrm{ops}(f)$ for the full Jacobian and reverse mode $m\,c\,\mathrm{ops}(f)$, with $c < 6$ and typically 2 to 3 (§3.2). Reverse wins when $m \ll n$, which is every training loss ($m = 1$).

Worked example, a chain shaped like a network with a scalar loss, $[1000, 100, 10, 1]$. Forward: $J_2J_1$ is $(10\times100)(100\times1000)$, which costs $10^6$, and then $J_3(J_2J_1)$ is $(1\times10)(10\times1000)$, which costs $10^4$: $1{,}010{,}000$ in total. Reverse: $J_3J_2$ is $(1\times10)(10\times100)$, costing $10^3$, and then $(J_3J_2)J_1$ is $(1\times100)(100\times1000)$, costing $10^5$: $101{,}000$ in total, ten times cheaper.

Neither mode is optimal in general. Finding the cheapest bracketing is the **matrix-chain problem**, solved by dynamic programming in $O(L^3)$: $C[i,j] = \min_s C[i,s] + C[s{+}1,j] + p_{i-1}p_sp_j$. For the "hourglass" $[10, 1000, 1, 1000, 10]$ both modes cost $120{,}000$, but $(J_4J_3)(J_2J_1)$ costs $10^4 + 10^4 + 100 = 20{,}100$. Exercise 3 computes all three. Real AD systems mostly stick to the two pure modes (the bracketing must be known before the program runs), but the idea returns in "mixed mode" for Jacobians of layers in the middle of a network and in the sparse-Jacobian tricks of §11.

```python
def chain_costs(d):
    L = len(d) - 1
    fwd = sum(d[k + 1] * d[k] * d[0] for k in range(1, L))
    rev = sum(d[L] * d[k + 1] * d[k] for k in range(L - 1))
    return fwd, rev

assert chain_costs([1000, 100, 10, 1]) == (1_010_000, 101_000)
assert chain_costs([10, 1000, 1, 1000, 10]) == (120_000, 120_000)
```

Memory is the other cost. Reverse mode must keep every intermediate needed by a VJP until the backward sweep reaches it, so its memory grows with the length of the program; forward mode needs only the current values. Activation checkpointing (Week 4) trades recomputation for that memory.

## 5. JVP rules for needle's ops, and the transpose trick

HW1 asks for each op's VJP. Its JVP is the same derivative applied on the other side. For an op $y = \phi(a, b)$ with tangents $\dot a, \dot b$:

| Op | JVP $\dot y$ | VJP (HW1's `gradient`) |
|---|---|---|
| $a \odot b$ | $\dot a\odot b + a\odot\dot b$ | $\bar y\odot b,\ \bar y\odot a$ |
| $a / b$ | $(\dot a - y\odot\dot b)/b$ | $\bar y/b,\ -\bar y\odot a/b^2$ |
| $a^s$ | $s\,a^{s-1}\odot\dot a$ | $s\,a^{s-1}\odot\bar y$ |
| $\log a$, $e^a$ | $\dot a/a$, $y\odot\dot a$ | $\bar y/a$, $\bar y\odot y$ |
| $\mathrm{relu}(a)$ | $\dot a\odot[a > 0]$ | $\bar y\odot[a > 0]$ |
| $a\,b$ (matmul) | $\dot a\,b + a\,\dot b$ | $\bar y\,b^\top$, $a^\top\bar y$ (then sum over broadcast batch dims) |
| `summation` | `summation`$(\dot a)$ | `broadcast_to`$(\bar y)$ |
| `broadcast_to` | `broadcast_to`$(\dot a)$ | `summation`$(\bar y)$ over the broadcast axes |
| `reshape`, `transpose` | the same op on $\dot a$ | the inverse reshape, the same swap |

The pattern in the last three rows: a **linear** op $L$ is its own JVP ($\dot y = L\dot a$), and its VJP is its **transpose** $L^\top$ (because $\langle \bar y, L\dot a\rangle = \langle L^\top\bar y, \dot a\rangle$). Summing over an axis and broadcasting along it are transposes of each other, which is why they swap roles in HW1. PyTorch writes this into `derivatives.yaml`: the forward formula of `expand` and of `sum` is just `auto_linear` (this week's code reading).

Mind needle's `transpose`: `axes=None` swaps the **last two** axes, and a pair `(i, j)` swaps those two. That's not `np.transpose`, which reverses all axes. Exercise 4 has a test for it.

**The transpose trick (build TODO 3).** Your engine only does reverse mode. Can it give a JVP? Yes, with two reverse passes. Introduce a dummy cotangent $u$ and compute $g(u) = J^\top u$ by one backward pass through $\langle f(x), u\rangle$. Because HW1's gradients are needle Tensors, $g(u)$ is a graph, and it's **linear in $u$**. Its own VJP is the transpose of $J^\top$, which is $J$. So a second backward pass through $\langle g(u), v\rangle$, differentiated with respect to $u$, gives

$$\frac{\partial}{\partial u}\langle J^\top u, v\rangle = Jv .$$

The value of $u$ doesn't matter (zeros work), because the map is linear. This is the "double-VJP" trick, described by Jamie Townsend in a [2017 post](https://j-towns.github.io/2017/06/12/A-new-trick.html) as a way to get JVPs from frameworks that only have reverse mode (his example uses Theano's `Lop`). JAX works in the opposite direction (§11): it transposes the linear part of a JVP to get a VJP, and `jax.linear_transpose` exposes that transposition directly.

```python
import torch
A = torch.tensor([[1., 2., 0.], [0., 1., 3.]], dtype=torch.float64)
x = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64, requires_grad=True)
v = torch.tensor([1.0, 0.0, -1.0], dtype=torch.float64)
y = torch.tanh(A @ x)
u = torch.zeros(2, dtype=torch.float64, requires_grad=True)
(g,) = torch.autograd.grad(y, x, grad_outputs=u, create_graph=True)   # g = J^T u, linear in u
(jv,) = torch.autograd.grad(g, u, grad_outputs=v)                      # d<J^T u, v>/du = J v
_, ref = torch.func.jvp(lambda t: torch.tanh(A @ t), (x.detach(),), (v,))
assert torch.allclose(jv, ref)
```

## 6. Second order from first order

### 6.1 Derivation: Hessian-vector products

For a scalar $f$, the Hessian $H = \nabla^2 f$ is $n\times n$: $10^{18}$ entries for a billion-parameter model. You never form it. You form $Hv$, which is a directional derivative of the gradient:

$$Hv = \frac{d}{d\epsilon}\nabla f(x + \epsilon v)\Big|_{\epsilon=0} = \nabla_x\big\langle \nabla f(x), v\big\rangle .$$

The right-hand form is **reverse-over-reverse**: backward once with `create_graph=True` to get $g(x) = \nabla f(x)$ as a differentiable graph, then backward through the scalar $\langle g(x), v\rangle$ (Pearlmutter 1994; the survey's §4.1 describes the reverse-on-forward variant). The middle form is **forward-over-reverse**: push a tangent $v$ through the gradient computation, `jvp(grad(f), (x,), (v,))`. Both cost a small multiple of one gradient. The JAX autodiff cookbook prefers forward-over-reverse for `hvp`: compared with reverse-over-reverse it saves memory (the outer pass doesn't store a second tape over the whole gradient computation), and forward mode has less overhead than reverse mode, which matters most on the outside, where the computation being differentiated is the larger one. Your needle has no forward mode, so the build uses reverse-over-reverse (TODO 2).

Worked example: $f(x_1, x_2) = x_1^2x_2 + \sin x_2$ at $(1, 2)$. Then $H = \begin{pmatrix}2x_2 & 2x_1\\ 2x_1 & -\sin x_2\end{pmatrix} = \begin{pmatrix}4 & 2\\ 2 & -0.909\end{pmatrix}$, so $H(1, 0)^\top = (4, 2)^\top$.

```python
import torch
x = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
f = x[0] ** 2 * x[1] + torch.sin(x[1])
(g,) = torch.autograd.grad(f, x, create_graph=True)
(hv,) = torch.autograd.grad(g, x, grad_outputs=torch.tensor([1.0, 0.0], dtype=torch.float64))
assert torch.allclose(hv, torch.tensor([4.0, 2.0], dtype=torch.float64))
```

### 6.2 Sharpness, power iteration, and 2/η

The largest Hessian eigenvalue $\lambda_{\max}$ is called the **sharpness**. Power iteration finds the largest-magnitude eigenvalue with HVPs only: $v \leftarrow Hv/\lVert Hv\rVert$, converging at rate $|\lambda_2/\lambda_1|$ per step. Report the Rayleigh quotient $v^\top Hv$, not $\lVert Hv\rVert$: the norm throws away the sign, and a saddle's most negative eigenvalue can dominate (Exercise 5 tests this). Normalize all parameter blocks *jointly*; normalizing $W_1$ and $W_2$ separately changes the operator you iterate (the build's near-miss table shows a 28% error).

Why sharpness matters: on a quadratic with curvature $\lambda$, a gradient step multiplies the error along that direction by $1 - \eta\lambda$. It shrinks only if $|1 - \eta\lambda| < 1$, that is, $\eta < 2/\lambda$. With $\eta = 0.2$ the threshold is $2/\eta = 10$. In the build, the sharpness of the 1,000-image loss at initialization is about 107, so $|1 - 0.2\cdot107| \approx 20$: plain gradient descent on that quadratic model would blow up. It doesn't, because the iterate leaves that region: by the end of epoch 1 the sharpness is 2.6, and after 20 epochs about 1.0. Cohen et al. (2021) found the opposite drift in full-batch gradient descent: sharpness *rises* until it hovers at $2/\eta$, the "edge of stability". Measuring this is exactly an HVP plus an eigen-solver.

### 6.3 Derivation: the Gauss–Newton matrix

Write the loss as $\mathcal{L}(w) = \ell(z(w))$ with network outputs $z \in \mathbb{R}^K$ and $J = \partial z/\partial w$. Differentiate twice:

$$\nabla^2_w\mathcal{L} = J^\top\,\nabla^2_z\ell\,J + \sum_{k=1}^{K}\frac{\partial \ell}{\partial z_k}\,\nabla^2_w z_k .$$

The first term is the **generalized Gauss–Newton** (GGN) matrix $G = J^\top H_\ell J$ (Schraudolph 2002). The second term involves the network's own curvature and has no sign. If $\ell$ is convex in $z$ (cross-entropy, squared error), $H_\ell \succeq 0$, so $v^\top Gv = (Jv)^\top H_\ell(Jv) \ge 0$: $G$ is positive semidefinite even where the Hessian isn't. For softmax cross-entropy averaged over $N$ examples, $H_\ell$ is block diagonal with blocks $(\mathrm{diag}(p) - pp^\top)/N$. $G$ is what K-FAC and Shampoo-style preconditioners approximate, and what Sophia's Gauss–Newton–Bartlett estimator approximates on its diagonal.

$Gv$ costs one JVP, one tiny output-space HVP and one VJP: forward mode for $Jv$, then $H_\ell(Jv)$, then reverse mode for $J^\top(\cdot)$ (Exercise 6). For a model that is linear in $w$, $\nabla^2_w z_k = 0$, so $G = H$ exactly; the tests use that.

## 7. Adjoints of solvers

### 7.1 Derivation: the adjoint of a linear solve

Let $x = A^{-1}b$ and a loss with gradient $\bar x = \partial L/\partial x$. Differentiate $Ax = b$: $dA\,x + A\,dx = db$, so $dx = A^{-1}(db - dA\,x)$. Then

$$dL = \bar x^\top dx = (A^{-\top}\bar x)^\top db - (A^{-\top}\bar x)^\top dA\,x .$$

Name $\bar b = A^{-\top}\bar x$. Reading off the coefficients of $db$ and $dA$ (using $u^\top dA\,x = \langle ux^\top, dA\rangle$):

$$\bar b = A^{-\top}\bar x, \qquad \bar A = -\bar b\,x^\top .$$

One solve with $A^\top$ and an outer product with the saved solution. Never form $A^{-1}$: `solve` is backward stable, the inverse isn't, and you'd waste the factorization the forward pass already computed. PyTorch saves the LU factors in the forward pass and reuses them in the backward pass (code reading, question 5). Exercise 7 implements this, batched.

Worked example: $A = \begin{pmatrix}2 & 1\\0 & 1\end{pmatrix}$, $b = (1, 1)$, so $x = (0, 1)$. With $L = x_1$, $\bar x = (1, 0)$. Solving $A^\top\bar b = \bar x$ gives $\bar b = (0.5, -0.5)$, and $\bar A = -\bar b\,x^\top = \begin{pmatrix}0 & -0.5\\ 0 & 0.5\end{pmatrix}$.

```python
import numpy as np, torch
A = np.array([[2.0, 1.0], [0.0, 1.0]]); b = np.array([1.0, 1.0]); gx = np.array([1.0, 0.0])
x = np.linalg.solve(A, b)
gb = np.linalg.solve(A.T, gx); gA = -np.outer(gb, x)
At, bt = torch.tensor(A, requires_grad=True), torch.tensor(b, requires_grad=True)
torch.linalg.solve(At, bt)[0].backward()
assert np.allclose(x, [0, 1]) and np.allclose(gb, [0.5, -0.5]) and np.allclose(gb, bt.grad) and np.allclose(gA, At.grad)
```

### 7.2 Derivation: differentiating through a fixed point

A deep equilibrium model (Bai et al. 2019) defines its output as the fixed point $z^\star = f(z^\star, \theta)$, found by some iterative solver. Unrolling the solver and backpropagating through every iteration works, but memory grows with the number of iterations, and it differentiates the solver's path rather than the answer. The **implicit function theorem** gives the derivative of the answer directly. Differentiate the fixed-point equation:

$$dz^\star = J_z\,dz^\star + J_\theta\,d\theta \quad\Longrightarrow\quad \frac{dz^\star}{d\theta} = (I - J_z)^{-1}J_\theta ,$$

where $J_z = \partial f/\partial z$ and $J_\theta = \partial f/\partial\theta$ at $(z^\star, \theta)$, and $I - J_z$ must be invertible. For the adjoint, $\bar\theta = J_\theta^\top(I - J_z)^{-\top}\bar z$. Set $u = (I - J_z)^{-\top}\bar z$. It solves $u = \bar z + J_z^\top u$, a linear fixed point that you can iterate with VJPs alone; it converges when the spectral radius of $J_z$ is below 1 (the same condition that makes the forward iteration converge). Then $\bar\theta = J_\theta^\top u$. Memory is one evaluation of $f$, however many solver steps you ran. Exercise 9 implements this, and checks it against unrolling 200 iterations.

Worked example (scalar): $z = az + b$ with $a = 0.5$, $b = 1$, so $z^\star = b/(1 - a) = 2$. The theorem gives $dz^\star/db = 1/(1-a) = 2$ and $dz^\star/da = z^\star/(1-a) = 4$, which match differentiating $b/(1-a)$ directly.

```python
a, b = 0.5, 1.0
z = b / (1 - a)
u = 1.0                                         # zbar = 1; iterate u = zbar + J_z^T u with J_z = a
for _ in range(60):
    u = 1.0 + a * u
assert abs(z - 2) < 1e-15 and abs(u * 1.0 - 2) < 1e-12 and abs(u * z - 4) < 1e-12   # J_b = 1, J_a = z*
```

## 8. Taylor mode: many derivatives in one pass

Dual numbers carry one derivative. To get $f', f'', \dots, f^{(K)}$, you could nest AD $K$ times, but nesting multiplies the work at every level, so the cost grows exponentially in $K$ for general programs. **Taylor mode** pushes a truncated polynomial instead: represent $x(t) = x_0 + t$ by its coefficients $(x_0, 1, 0, \dots, 0)$, and give every operation a rule that maps input coefficients to output coefficients. The output's coefficients are $f^{(k)}(x_0)/k!$.

The rules come from matching powers of $t$:

- **Product** $z = ab$: $z_k = \sum_{j=0}^{k}a_jb_{k-j}$ (the Cauchy product).
- **Quotient** $z = a/b$: from $bz = a$, $z_k = \big(a_k - \sum_{j=0}^{k-1}z_jb_{k-j}\big)/b_0$.
- **Exponential** $y = e^x$: $y' = x'y$. Write $y'(t) = \sum_k ky_kt^{k-1}$ and match the coefficient of $t^{k-1}$: $ky_k = \sum_{j=1}^{k}jx_jy_{k-j}$.
- **Logarithm** $y = \log x$: $xy' = x'$, so $\sum_{i=0}^{k-1}x_i(k-i)y_{k-i} = kx_k$ and $y_k = \big(x_k - \tfrac1k\sum_{j=1}^{k-1}(k-j)x_jy_{k-j}\big)/x_0$.
- **Sine and cosine** together: $s' = x'c$, $c' = -x's$, so $s_k = \tfrac1k\sum_j jx_jc_{k-j}$ and $c_k = -\tfrac1k\sum_j jx_js_{k-j}$.

Each rule costs $O(K^2)$, so all $K$ derivatives cost $O(K^2)$ times the cost of $f$. Worked example: $f(x) = xe^x$ at 0. The input jet is $(0, 1, 0, 0)$. $e^x$ gives $(1, 1, \tfrac12, \tfrac16)$, and the product with $(0, 1, 0, 0)$ shifts it: $(0, 1, 1, \tfrac12)$. Multiplying by $k!$ gives $f(0) = 0$, $f' = 1$, $f'' = 2$, $f''' = 3$, matching $f^{(k)}(x) = (x + k)e^x$ at 0.

```python
import math, numpy as np
K = 3
x = np.array([0.0, 1.0, 0.0, 0.0])
y = np.zeros(K + 1); y[0] = math.exp(x[0])
for k in range(1, K + 1):
    y[k] = sum(j * x[j] * y[k - j] for j in range(1, k + 1)) / k        # exp recurrence
z = np.convolve(x, y)[: K + 1]                                           # x * e^x, Cauchy product
derivs = z * np.array([math.factorial(k) for k in range(K + 1)])
assert np.allclose(derivs, [0, 1, 2, 3])
```

JAX ships this as `jax.experimental.jet`. By default (`factorial_scaled=True`) its series terms are the derivatives $\partial^k f(x)[v,\dots,v]$, which are $k!$ times the Taylor coefficients your `Jet` stores; `factorial_scaled=False` gives the coefficients themselves. Taylor mode suits losses that need high-order derivatives of a network with respect to its inputs, such as the differential operators in physics-informed networks. Exercise 8 builds a minimal version.

## 9. Inside needle: what makes double backward work

Three design choices in HW1 decide whether the build works.

1. **Gradients are Tensors.** `gradient()` must use needle ops (`out_grad * rhs`, `broadcast_to`, `summation`), not NumPy. Then `w.grad` is a node in a graph that still depends on `w`, and calling `backward()` on a function of `w.grad` differentiates the backward pass. A `gradient()` that computes on NumPy arrays and wraps the result in a new Tensor passes HW1's value tests and silently returns zero second derivatives.
2. **ReLU's mask is a constant.** HW1 lets ReLU's gradient read `realize_cached_data()` for the mask. That's correct for second order too: ReLU is piecewise linear, so its second derivative is zero almost everywhere, and the HVP of a ReLU network only sees curvature from the softmax and from products of weights.
3. **Updates start fresh leaves.** HW1's `nn_epoch` must compute the new weights in NumPy and wrap them in new Tensors. If you write `W1 = W1 - lr * W1.grad` with needle ops, the new `W1` has the whole previous step (forward and backward) as its history. Every later `backward()` walks all earlier steps: step time and memory grow linearly with the step count. In the build calibration the graph behind `W1` grew by 29 nodes per minibatch, and step 60 took 279 ms instead of 1.4 ms. Debug drill D1 is this bug in a 50-line engine. Needle's global `TENSOR_COUNTER` (in `autograd.py`) is a quick way to watch live tensors pile up.

```
   forward graph                 after backward()                   leaked update
   X ─┐                          w.grad = (… X^T @ g …)             W1_new = W1 - lr * W1.grad
      matmul ─ relu ─ … ─ loss       │                                   │
   W1 ┘                             └─ inputs reach back to W1          └─ history = all of step k
```

One more consequence of (1): `w.grad` points at a graph that points back at `w`, a **reference cycle**. Python's reference counting can't free it; only the cyclic garbage collector can. In a loop of 50 HVPs this matters, which is why the build's `sharpness` calls `gc.collect()` after each one. PyTorch avoids most of this by storing saved tensors in C++ autograd nodes and freeing the graph after `backward()` unless you pass `retain_graph=True`.

## 10. Common mistakes, and how to spot them

- **Carrying the graph across steps** (D1). Symptom: correct losses, ever slower steps, growing memory. Check: the weights after an update should have no inputs (`count_graph_nodes(W) == 1`).
- **`where` doesn't stop NaN gradients** (D2). `torch.where(mask, sqrt(s), 0)` computes $\sqrt{s}$ everywhere, and its backward multiplies the masked-out gradient (0) by $\tfrac{1}{2\sqrt{0}} = \infty$: $0\cdot\infty = \mathrm{NaN}$. Symptom: finite loss, NaN gradients, then NaN parameters. Fix: make the input safe first, `sqrt(where(mask, s, 1))`, then select with the outer `where`. The JAX FAQ ("Gradients contain NaN where using where") gives this fix, an inner `where` inside the partially defined function in addition to the original one; it's often called the "double where". `derivatives.yaml` shows both halves: `where`'s backward is `where(condition, grad, 0)` and `sqrt`'s is `grad / (2 * result)`.
- **Untransposed VJPs.** Returning $Ju$ instead of $J^\top u$ is invisible on symmetric test matrices. Test with non-symmetric ones (Exercises 2, 7, 9 do).
- **One-sided differences in a checker.** Forward differences are off by $O(h)$; use central differences with $h \approx 10^{-6}$ in float64 and $10^{-3}$ to $10^{-4}$ in float32, and remember that ReLU kinks break finite differences of gradients (build E5).
- **Norm instead of Rayleigh quotient** in power iteration: you lose the sign of the eigenvalue.
- **Perturbation confusion** when nesting forward mode (§2).
- **In-place updates of saved tensors.** If the forward pass saved `x` for the backward pass and you then modify `x` in place, the gradient is wrong. PyTorch catches this with version counters ("one of the variables needed for gradient computation has been modified by an inplace operation"); needle doesn't.

## 11. How this is used in practice in 2026

- **PyTorch** keeps every derivative in [`tools/autograd/derivatives.yaml`](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/tools/autograd/derivatives.yaml): a backward formula per input and a forward (JVP) formula per output, from which code generation produces the C++ autograd nodes. `torch.func` composes them: `jvp`, `vjp`, `jacrev`, `jacfwd` and `hessian` (which is `jacfwd(jacrev(f))`, forward-over-reverse). PyTorch 2.15 fixed its fast-mode `gradcheck`, which is the dot-product test of Exercise 2 (🆕).
- **JAX** has only forward-mode rules for most primitives, and gets reverse mode by **linearizing** (a JVP) and **transposing** the linear part, the general form of §5's transpose trick. `jax.experimental.jet` is Taylor mode. JAX 0.12.1 enabled a custom JVP rule for `softmax` by default and fixed NaN leaks through `where` in its gradient (🆕).
- **Curvature at scale.** HVPs and Lanczos are how researchers measure sharpness and diagnose optimizers; a November 2026 paper uses held-out gradients and HVPs to show where Muon's equal-step update goes wrong in a 124M-parameter decoder (🆕). Sparse AD (graph coloring of the Jacobian's columns) turns $O(N)$ HVPs into a constant number when the Hessian is sparse, as in recent molecular-potential work (🆕).
- **Forward-mode training.** Forward gradients (a JVP along a random direction, scaled) avoid storing activations but get noisier as the parameter count grows; recent work restricts them to part of the network and computes the rest exactly (🆕).
- **Implicit differentiation** powers deep equilibrium models, differentiable optimization layers, meta-learning and training-data attribution; an October 2026 paper derives influence functions and a target-response Jacobian from the same implicit-function argument as §7.2 (🆕).

---

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **Why is AD neither numerical nor symbolic differentiation?** It applies the chain rule to the operations a program actually executes, with numbers. That makes it exact up to rounding (unlike finite differences, which have truncation and cancellation error and need $O(n)$ evaluations) and keeps the cost a small multiple of the program's (unlike symbolic differentiation, whose expressions swell and can't follow data-dependent control flow).
2. **Forward or reverse mode for $f:\mathbb{R}^n\to\mathbb{R}^m$?** Forward mode gives $Jv$ in one pass, so the full Jacobian costs $n$ passes; reverse mode gives $J^\top u$ in one pass, so it costs $m$ passes but stores the intermediates. Use reverse for $m \ll n$ (every scalar loss) and forward for $n \ll m$ or when memory is the constraint.
3. **How do you get $Hv$ without $H$, and why must HW1's `gradient()` use needle ops?** $Hv = \nabla\langle\nabla f, v\rangle$: backward with a graph kept, then backward through the dot product (or push a tangent through the gradient). The second pass differentiates the first one, so the first must be built from differentiable needle ops; NumPy inside `gradient()` cuts the graph.
4. **Gradients of $x = A^{-1}b$?** $\bar b = A^{-\top}\bar x$ (one solve with $A^\top$, reusing the LU factors) and $\bar A = -\bar b\,x^\top$.
5. **Gradient through a fixed point $z^\star = f(z^\star,\theta)$?** Solve $u = \bar z + J_z^\top u$ by iterating VJPs (it converges when the spectral radius of $J_z$ is below 1), then $\bar\theta = J_\theta^\top u$. Memory doesn't depend on how many forward iterations you ran.
6. **Why did your build's sharpness start far above $2/\eta$ without diverging, and what did it measure?** It's the top Hessian eigenvalue of the mean loss on the first 1,000 training images. At init it's about 107 while $2/\eta = 10$, so the quadratic model predicts divergence along that direction, but SGD leaves the sharp region within the first epoch (2.6 after epoch 1, about 1.0 after epoch 20). The threshold is a statement about a fixed quadratic; the loss surface changes under the iterate.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (PyTorch `tools/autograd/derivatives.yaml` at `31a77fc`, the v2.15.0 tag)</summary>

1. **Why do `exp` (line 653), `sqrt` (line 1652), `tanh` (line 1790) and `relu` (line 2134) differentiate in terms of `result`?** Their derivatives are cheap functions of the output: $e^x$, $1/(2\sqrt x)$, $1 - \tanh^2$, and the mask $[y > 0]$. Saving the output means the input can be freed (or overwritten in place, for example by a following in-place op) as soon as the forward pass is done; when the output is needed anyway, nothing extra is stored. `relu` passes `result` to `threshold_backward(grad, result, 0)`, the same mask that HW1's ReLU reads from its cached data. Every one of these lines also says `result: auto_element_wise`: for a one-input elementwise op the forward rule is the backward rule with the tangent in place of `grad`.
2. **`expand` (line 666) has backward `at::sum_to(grad, self.sym_sizes())` and forward `auto_linear`. Why?** Broadcasting is linear, so its JVP is broadcasting the tangent, which the generator can produce from the op itself ("auto_linear"). Its VJP is the transpose of broadcasting: summing over the broadcast axes back to the input shape. That's exactly HW1's `BroadcastTo.gradient` (summation plus reshape), and the reverse pairing appears in `sum.dim_IntList` (line 1727), whose backward is `sum_backward` (an expand) and whose forward is again `auto_linear`.
3. **`mm` (line 1238): how do the backward and forward formulas relate?** Forward: `result: at::mm(self_t, mat2_p) + at::mm(self_p, mat2_t)`, which is $\dot A B + A\dot B$ (the product rule, Exercise 4). Backward: `mm_mat1_backward(grad, mat2, …)` is $\bar Y B^\top$ and `mm_mat2_backward(grad, self, …)` is $A^\top\bar Y$. They're transposes in the dot-product sense: $\langle\bar Y, \dot AB\rangle = \operatorname{tr}(\bar Y^\top\dot AB) = \langle\bar YB^\top, \dot A\rangle$, and similarly for $\dot B$. The extra arguments (sizes, strides, layout) let the backward produce a gradient in the input's layout, for example sparse or with the input's stride order.
4. **Explain debug drill D2 from `where.self` (line 1970) and `sqrt` (line 1652).** `where`'s backward routes `grad` to `self` where the condition holds and sends **zeros** (not nothing) to the other branch: `self: where(condition, grad, 0)`. Those zeros then reach `sqrt`'s backward, `grad / (2 * result)`, where `result` is $\sqrt 0 = 0$: $0/0 = \mathrm{NaN}$. The masked branch was computed and is differentiated like any other. The fix keeps `sqrt` away from 0 on masked entries, so its backward sees a finite denominator, and then `where` selects.
5. **`_linalg_solve_ex` (line 1617) returns `LU` and `pivots` with `output_differentiability: [True, False, False, False]`. Why, and how does the backward match Exercise 7?** The forward pass already factors $A = PLU$; returning the factors as auxiliary, non-differentiable outputs saves them for the backward pass. `linalg_solve_backward` ([FunctionsManual.cpp, line 6649](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/csrc/autograd/FunctionsManual.cpp#L6649)) computes $\bar B = A^{-H}\bar X$ with `linalg_lu_solve(LU, pivots, gX, left, /*adjoint*/ true)`, so no new factorization, and $\bar A = -\bar BX^H$: Exercise 7's formulas, with the conjugate transpose for complex inputs. When grad mode is on (you asked for higher-order gradients) it calls `linalg_solve(A.mH(), gX)` instead, because the LU factors aren't differentiable and the second derivative needs a graph through $A$.

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System design outline: a curvature monitor for a large pretraining run</summary>

**Prompt (45 min).** You run a 7B-parameter decoder pretraining job on 256 GPUs with FSDP, bf16 and activation checkpointing. Loss spikes have cost you two restarts from old checkpoints. Design a service that measures training health (sharpness, gradient norms, update-to-weight ratios) often enough to warn about a spike before it happens, and that can take a mitigating action.

1. **Requirements.** Measure the top Hessian eigenvalue of the training loss (and optionally of the GGN) every $N$ steps, the per-layer gradient and update norms every step, and the loss on a fixed probe batch. Overhead under 2% of step time on average, no extra memory spikes that would OOM the job, alerts within a few hundred steps, and a reproducible record next to the checkpoints.
2. **Data.** A fixed probe set (say 64 sequences of 2,048 tokens, drawn once from the training mix and held constant), so that sharpness values are comparable over time; plus the current minibatch for the cheap per-step statistics. Keep the probe set out of evaluation data.
3. **Model and method.** Sharpness by 10–20 Lanczos steps on HVPs, warm-started from the previous top eigenvector (it changes slowly), which cuts the iterations by about half. HVP by forward-over-reverse (`torch.func.jvp` of the gradient) where the kernels support it; otherwise reverse-over-reverse with `create_graph=True`. Check early that fused attention kernels support double backward or forward AD; if not, run the probe with the math attention path. Compute in fp32 for the probe batch (bf16 HVPs are too noisy for 1% precision). Report $\lambda_{\max}$ against $2/\eta$ for SGD and the preconditioned sharpness for Adam (the HVP of the preconditioned loss).
4. **Training integration.** Run the probe on the same FSDP-sharded parameters, between optimizer steps; HVPs need the same all-gathers as a normal backward pass. One HVP costs roughly 2–3 times a gradient on the probe batch. If the probe batch is 1/16 of the training batch, one HVP costs about $2.5/16 \approx 0.16$ training steps, so 15 HVPs every 500 steps add about 2.4 steps per 500: about 0.5%. Run the cheap statistics (norms, update ratios, max logit) every step.
5. **Evaluation.** Backtest on logs of past runs with spikes: does sharpness approaching $2/\eta$ (or the per-layer update ratio jumping) precede the spikes, and with what lead time and false-alarm rate? Validate the HVP itself on a small model against an exact Hessian (as this week's tests do) and against finite differences in fp64.
6. **Serving.** A metrics stream to the experiment tracker, a dashboard of sharpness, $2/\eta$ and norms per layer, and alert rules. Mitigations ranked from mild to strong: lower the learning rate for $k$ steps, skip a batch with an outlier gradient norm, roll back a few hundred steps to the last in-memory snapshot.
7. **Cost.** Mostly the HVP compute; the probe set is tiny. Storage of the eigenvector (one parameter-sized fp32 vector, 28 GB for 7B) for warm starts: shard it like the parameters, or keep it in bf16.
8. **Risks.** Double backward unsupported by some fused kernels; HVP memory with activation checkpointing (recomputation happens twice); noisy estimates if the probe batch is too small; Lanczos missing a negative eigenvalue (run it for the most negative one too); alert fatigue; and actions that hide a data problem (a bad shard) instead of fixing it.

</details>
