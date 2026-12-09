# Week 1 lecture notes · Linear algebra, matrix calculus, NumPy

These notes are the lesson. Read them with a pen, and run every code block top to bottom in one session: each `assert` checks a claim from the text.

**Notation.** Vectors are columns; a data matrix $X \in \mathbb{R}^{n \times d}$ has one sample per row. The Jacobian of $f:\mathbb{R}^n \to \mathbb{R}^m$ is $m \times n$, one row per output: the *numerator layout* of Parr & Howard and MML ch. 5 (eq. 5.40), where a scalar function's derivative is a row vector. In code the gradient $\nabla f$ has the shape of the input. $\lVert\cdot\rVert$ is the 2-norm.

## 0. Learning objectives

By the end you can:
1. Explain a matrix as a transformation, and read rank, null space, eigenvectors and the SVD off that picture.
2. Derive the normal equations, the least-squares gradient and Hessian, the softmax Jacobian and the backward pass of a matmul, and check each one numerically.
3. Solve least squares three ways (factorization, gradient descent, Newton) and predict the number of gradient steps from the condition number.
4. Derive PCA as the top right singular vectors of the centered data.
5. Write loop-free NumPy with broadcasting, and spot the silent broadcasting bug.

## 1. A matrix is a function; matmul is composition

**Intuition.** A matrix is a machine that moves space. Feed it the basis vector $e_j$ and out comes column $j$. Any other vector is a mix of basis vectors, so its output is the same mix of columns. Applying $B$ and then $A$ is one machine, $AB$: that is why matmul is defined the way it is.

**Definition.** For $A \in \mathbb{R}^{m\times k}$ and $B \in \mathbb{R}^{k\times n}$, $(AB)_{ij} = \sum_{l=1}^{k} A_{il}B_{lj}$, an $m \times n$ result. Inner sizes must match. Cost: $mn$ dot products of length $k$, about $2mkn$ floating-point operations (FLOPs). Order matters: $AB \ne BA$ in general.

**Worked example.** $R = \begin{bmatrix}0&-1\\1&0\end{bmatrix}$ rotates by 90°, $S = \mathrm{diag}(2, 1)$ stretches $x$. Then $SR\,e_1 = S e_2 = e_2$ but $RS\,e_1 = R(2e_1) = 2e_2$. Rotate-then-stretch differs from stretch-then-rotate.

```python
import numpy as np
R, S = np.array([[0., -1.], [1., 0.]]), np.diag([2., 1.])
assert np.allclose(S @ R @ [1, 0], [0, 1]) and np.allclose(R @ S @ [1, 0], [0, 2])
```

Check shapes first in any ML code. With $X$ `(n, d)` and `w` `(d,)`, `X @ w` is `(n,)` and `X.T @ X` is `(d, d)`.

## 2. Dot products, norms and projections

**Intuition.** A dot product asks "how much do these two arrows agree?". Divide out the lengths and you get the cosine of their angle, the similarity score behind embedding search.

**Definitions.** $a^\top b = \sum_i a_i b_i = \lVert a\rVert\lVert b\rVert\cos\theta$. Norms measure size: $\lVert x\rVert_1 = \sum|x_i|$, $\lVert x\rVert_2 = \sqrt{x^\top x}$, $\lVert x\rVert_\infty = \max|x_i|$. For matrices, the Frobenius norm is $\lVert A\rVert_F = \sqrt{\sum A_{ij}^2}$ and the spectral norm $\lVert A\rVert_2 = \sigma_{\max}(A)$ is the most $A$ can stretch a unit vector.

**Projection.** The point on the line through $a$ closest to $b$ is $p = \frac{a^\top b}{a^\top a}a$, and the residual $r = b - p$ is perpendicular to $a$. For the column space of $A$ (full column rank), demand $A^\top r = 0$:

$$A^\top(b - A\hat w) = 0 \;\Rightarrow\; \hat w = (A^\top A)^{-1}A^\top b,\qquad p = A(A^\top A)^{-1}A^\top b = QQ^\top b,$$

where $A = QR$ is the reduced QR factorization ($Q$ has orthonormal columns with the same span). Compute $QQ^\top b$; the inverse form is for derivations only (Exercise 1 shows why).

**Worked example.** Project $b = (1,2,3)$ onto $a = (1,1,1)$: $a^\top b = 6$ and $a^\top a = 3$, so $p = (2,2,2)$, $r = (-1,0,1)$ and $a^\top r = 0$. Projecting onto the ones vector gives the mean: least squares with only an intercept predicts the mean.

```python
b, A = np.array([1., 2., 3.]), np.ones((3, 1))
Q, _ = np.linalg.qr(A)
p = Q @ (Q.T @ b)
assert np.allclose(p, 2) and np.allclose(A.T @ (b - p), 0)
```

## 3. Rank, inverses, solving, and conditioning

**Rank** is the dimension of the column space: how many independent directions $A$ can output. **Rank–nullity:** for $A \in \mathbb{R}^{m\times n}$, $\mathrm{rank}(A) + \dim\mathrm{null}(A) = n$; every input direction is either kept or crushed to zero. $Ax = b$ is solvable exactly when $b$ is in the column space, with a unique solution exactly when the null space is $\{0\}$. A square $A$ is invertible exactly when its rank is $n$.

**Conditioning.** The condition number $\kappa(A) = \sigma_{\max}/\sigma_{\min}$ measures how much $A$ amplifies relative errors: a relative perturbation $\epsilon$ in $b$ can move the solution of $Ax=b$ by up to $\kappa\epsilon$. In float64 ($\epsilon_{\text{mach}} \approx 1.1\times10^{-16}$) a backward-stable solver loses about $\log_{10}\kappa$ of its ~16 digits. *Conditioning* belongs to the problem and *stability* to the algorithm: you can't fix the first, but you can avoid making it worse.

**Why you never invert explicitly.**
1. *Cost.* `solve` does one LU factorization ($\tfrac{2}{3}n^3$ FLOPs) and two triangular solves. Forming $A^{-1}$ costs about $2n^3$, and you still have to multiply.
2. *Accuracy.* $A^{-1}b$ is not backward stable: its residual $\lVert b - Ax\rVert$ can be about $\kappa$ times larger than `solve`'s. The normal equations are worse: $\kappa(A^\top A) = \kappa(A)^2$, since the singular values of $A^\top A$ are $\sigma_i^2$. On raw California Housing features (your build), $\kappa(A) = 2.4\times10^5$ and $\kappa(A^\top A) = 5.6\times10^{10}$, so the error bound allows 11 of 16 digits to go before you start. QR and SVD solvers work on $A$, and their bound is only $\log_{10}\kappa(A)$, about 5 digits here. Bounds are worst cases. Measured on the build data, the normal equations give coefficients with relative error $10^{-10}$, against $2\times10^{-15}$ for `lstsq`: five digits thrown away for nothing, though the test predictions still agree to $2\times10^{-10}$.

```python
X = np.vander(np.linspace(0, 1, 60), 8, increasing=True)     # degree-7 polynomial fit
assert np.isclose(np.linalg.cond(X.T @ X), np.linalg.cond(X) ** 2, rtol=1e-6)   # (1.1e5)^2 = 1.3e10
```

At degree 12 (the matrix in Exercises 1 and 4), $\kappa(X) = 1.2\times10^8$ and $\kappa(X)^2 \approx 1.4\times10^{16}$, beyond $1/\epsilon_{\text{mach}}$. The computed $\kappa(X^\top X)$ is then off by 3%: forming $X^\top X$ already destroyed the information needed even to measure it. Here the bound is reached. The normal equations return coefficients with a relative error of about 7%, while QR's error is $2\times10^{-9}$ (the Exercise 4 test).

## 4. Eigenvectors and the SVD

**Eigenvectors** are the directions a square matrix only stretches: $Av = \lambda v$. **Spectral theorem:** a symmetric matrix has real eigenvalues and orthonormal eigenvectors, $A = V\Lambda V^\top$. Covariances, Hessians and $X^\top X$ are symmetric, so this is the case you meet most.

**The SVD** works for any matrix: $A = U\Sigma V^\top = \sum_i \sigma_i u_i v_i^\top$ with orthonormal $U$, $V$ and $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$. **Analogy:** every linear map is *rotate, stretch along the axes, rotate*: $V^\top$ lines the special directions up with the axes, $\Sigma$ stretches axis $i$ by $\sigma_i$, and $U$ turns the result into place. Rank is the number of nonzero $\sigma_i$, and the $v_i$ with $\sigma_i = 0$ span the null space (Exercise 3). Since $A^\top A = V\Sigma^2V^\top$, the right singular vectors are the eigenvectors of $A^\top A$, with eigenvalues $\sigma_i^2$.

**Eckart–Young.** The best rank-$k$ approximation of $A$ in Frobenius (and spectral) norm is the truncated sum $A_k = \sum_{i\le k}\sigma_i u_i v_i^\top$, with $\lVert A - A_k\rVert_F^2 = \sum_{i>k}\sigma_i^2$. PCA (§7), LoRA (Week 13) and low-rank compression all rest on this theorem.

**Worked example.** $A = \begin{bmatrix}3&0\\4&5\end{bmatrix}$: $A^\top A = \begin{bmatrix}25&20\\20&25\end{bmatrix}$ has eigenvalues $45$ and $5$ (eigenvectors $(1,1)/\sqrt2$ and $(1,-1)/\sqrt2$), so $\sigma = (3\sqrt5, \sqrt5)$ and $\kappa(A) = 3$.

**Power iteration** finds the dominant eigenpair by repeating $v \leftarrow Av/\lVert Av\rVert$. After $k$ steps the component along $v_i$ has shrunk relative to $v_1$ by $|\lambda_i/\lambda_1|^k$, so the error falls like $|\lambda_2/\lambda_1|^k$ (Exercise 7).

```python
A = np.array([[3., 0.], [4., 5.]])
assert np.allclose(np.linalg.svd(A, compute_uv=False), [3 * 5**0.5, 5**0.5])
v = np.ones(2) / 2**0.5
for _ in range(50):
    v = A.T @ A @ v; v /= np.linalg.norm(v)
assert np.isclose(v @ A.T @ A @ v, 45.0)
```

## 5. Matrix calculus

**The idea (Parr & Howard).** A Jacobian is the best linear approximation of a function at a point, $f(x + dx) \approx f(x) + J\,dx$, and the Jacobians of a composition multiply: $J_{f\circ g}(x) = J_f(g(x))\,J_g(x)$. The rest is bookkeeping.

**Three rules you will use all year** (derive each by writing out the sum):
- $\nabla_x(a^\top x) = a$.
- $\nabla_x(x^\top Mx) = (M + M^\top)x$, which is $2Mx$ for symmetric $M$.
- **The differential trick:** if a scalar $L$ changes by $dL = \mathrm{tr}(G^\top dX) = \sum_{ij}G_{ij}\,dX_{ij}$ for every small $dX$, then $\partial L/\partial X = G$.

**Autodiff never builds Jacobians.** The loss is a scalar, so backprop passes *vector–Jacobian products* (VJPs) $v^\top J$ backward, layer by layer: for a 4096-to-4096 layer, one 4096-vector instead of a 16.8-million-entry Jacobian. Exercises 6 and 10 are VJPs; Exercise 5 builds a full Jacobian so you see what a VJP avoids.

**Check every derivative numerically.** The central difference $\frac{f(x+\epsilon e_j) - f(x-\epsilon e_j)}{2\epsilon}$ has error $O(\epsilon^2)$ because the $f''$ terms cancel; the forward difference has error $O(\epsilon)$ (Exercise 2). With $\epsilon = 10^{-6}$, expect 8–10 correct digits.

### 5.1 Derivation: the gradient of least squares

Let $f(w) = \lVert Xw - y\rVert^2 = (Xw-y)^\top(Xw-y) = w^\top X^\top X w - 2y^\top Xw + y^\top y$. The first two rules (with $M = X^\top X$ symmetric and $a = X^\top y$) give

$$\nabla f(w) = 2X^\top Xw - 2X^\top y = 2X^\top(Xw - y),\qquad \nabla^2 f(w) = 2X^\top X.$$

Shapes: $X^\top$ is `(d, n)` and the residual is `(n,)`, so the gradient is `(d,)`, like $w$. For the mean squared error $\frac1n f$, divide both by $n$. The Hessian doesn't depend on $w$: $f$ is a quadratic bowl whose shape $X^\top X$ sets.

### 5.2 Derivation: the softmax Jacobian

$s_i = e^{z_i}/S$ with $S = \sum_k e^{z_k}$. By the quotient rule, with $\partial S/\partial z_j = e^{z_j}$:

$$\frac{\partial s_i}{\partial z_j} = \frac{\delta_{ij}e^{z_i}S - e^{z_i}e^{z_j}}{S^2} = s_i\delta_{ij} - s_is_j \quad\Longrightarrow\quad J = \mathrm{diag}(s) - ss^\top.$$

Consequences. $J$ is symmetric. $J\mathbf{1} = s - s(s^\top\mathbf 1) = 0$, because adding a constant to every logit changes nothing; that is also why you may subtract $\max(z)$ before `exp` to avoid overflow. $J$ is positive semidefinite: it is the covariance of a one-hot sample drawn from $s$. When $s$ is one-hot, $J = 0$: a saturated softmax passes no gradient. With cross-entropy $L = -\log s_y$, the chain rule gives $\nabla_z L = J^\top(-e_y/s_y) = s - e_y$, the cleanest gradient in deep learning (Week 4).

**Worked example.** $z = (0, \ln 2)$ gives $s = (\tfrac13, \tfrac23)$ and $J = \begin{bmatrix}2/9 & -2/9\\-2/9 & 2/9\end{bmatrix}$.

```python
sm = lambda z: np.exp(z) / np.exp(z).sum()
z = np.array([0., np.log(2.)]); s = sm(z); J = np.diag(s) - np.outer(s, s)
Jn = np.stack([(sm(z + e) - sm(z - e)) / 2e-6 for e in 1e-6 * np.eye(2)], axis=1)   # central differences
assert np.allclose(J, [[2/9, -2/9], [-2/9, 2/9]]) and np.allclose(J, Jn, atol=1e-9)
```

### 5.3 Derivation: the backward pass of a matmul

$C = AB$, and the loss sends back $G = \partial L/\partial C$. By the product rule $dC = dA\,B + A\,dB$, so

$$dL = \mathrm{tr}(G^\top dC) = \mathrm{tr}(G^\top dA\,B) + \mathrm{tr}(G^\top A\,dB) = \mathrm{tr}\big((GB^\top)^\top dA\big) + \mathrm{tr}\big((A^\top G)^\top dB\big),$$

using $\mathrm{tr}(XY) = \mathrm{tr}(YX)$. The differential trick reads off $\partial L/\partial A = GB^\top$ and $\partial L/\partial B = A^\top G$. Shapes confirm it: `(m, n) @ (n, k)` is `(m, k)`, like $A$. With batch dimensions, broadcasting copied $A$ or $B$ across the batch, and the gradient of a copied input is the **sum** of the gradients of its copies, so you sum over every broadcast dimension (Exercise 10).

```python
rng = np.random.default_rng(0)
A, B, G = rng.normal(size=(3, 4)), rng.normal(size=(4, 2)), rng.normal(size=(3, 2))
dA, dB = 1e-7 * rng.normal(size=A.shape), 1e-7 * rng.normal(size=B.shape)
L = lambda A, B: np.sum(G * (A @ B))         # a linear loss with dL/dC = G
assert np.isclose(L(A + dA, B + dB) - L(A, B), np.sum(G @ B.T * dA) + np.sum(A.T @ G * dB), rtol=1e-6)
```

## 6. Least squares three ways

Fit $y \approx Xw$ by minimizing $f(w) = \frac1n\lVert Xw - y\rVert^2$, with an intercept column of ones inside $X$.

### 6.1 Derivation: the normal equations, and how to actually solve them

Set the gradient from §5.1 to zero: $\frac2nX^\top(Xw - y) = 0$, so

$$X^\top X\,\hat w = X^\top y.$$

**Geometry.** This says $X^\top r = 0$: the residual is perpendicular to every column, so $X\hat w$ is the projection of $y$ onto the column space (§2). With full column rank the solution is unique, and it is the minimum because the Hessian $\frac2nX^\top X$ is positive definite. **To solve it**, factor $X = QR$: the equations become $R^\top R\hat w = R^\top Q^\top y$, so $R\hat w = Q^\top y$, one back substitution (Exercise 4). `np.linalg.lstsq` uses the SVD and also handles rank deficiency. Both work with $\kappa(X)$, never $\kappa(X)^2$.

**Worked example.** Points $(0,1), (1,3), (2,4)$ with $X = [\mathbf 1, x]$: $X^\top X = \begin{bmatrix}3&3\\3&5\end{bmatrix}$ and $X^\top y = (8, 11)$, so $\hat w = \tfrac16\begin{bmatrix}5&-3\\-3&3\end{bmatrix}\begin{bmatrix}8\\11\end{bmatrix} = (\tfrac76, \tfrac32)$. The residuals $(-\tfrac16, \tfrac13, -\tfrac16)$ sum to zero and are perpendicular to $x$.

### 6.2 Gradient descent, and why the condition number sets its speed

Update $w_{t+1} = w_t - \eta\nabla f(w_t)$. With $H = \frac2nX^\top X$ and the optimum $w^\star$, the gradient is exactly $H(w_t - w^\star)$, so the error obeys

$$w_{t+1} - w^\star = (I - \eta H)(w_t - w^\star).$$

In the eigenbasis of $H$, each component is multiplied by $1 - \eta\lambda_i$ every step. Stability needs $|1 - \eta\lambda_i| < 1$ for all $i$, so $\eta < 2/L$ with $L = \lambda_{\max}$; beyond that, the steepest direction blows up. With $\eta = 1/L$ the slowest direction ($\mu = \lambda_{\min}$) shrinks by $1 - \mu/L = 1 - 1/\kappa$ per step, so reaching relative error $\varepsilon$ takes about $\kappa\ln(1/\varepsilon)$ steps. The best fixed step, $\eta = 2/(L+\mu)$, gives the rate $\frac{\kappa-1}{\kappa+1}$, about twice as fast.

**Why standardize.** Feature scales set $\kappa$. On California Housing, $\kappa(H)$ is $5.6\times10^{10}$ on raw features and $43$ after z-scoring each column, so gradient descent needs about 850 steps instead of "never" (your build measures this). **Analogy:** in a long, narrow valley, gradient descent bounces between the steep walls and creeps along the flat floor. Standardizing makes the valley round.

```python
X, y = np.array([[1., 0.], [1., 1.], [1., 2.]]), np.array([1., 3., 4.])
H = 2 / 3 * X.T @ X; mu, L = np.linalg.eigvalsh(H)
w, w_star = np.zeros(2), np.linalg.lstsq(X, y, rcond=None)[0]
k = 0
while np.linalg.norm(w - w_star) > 1e-6 * np.linalg.norm(w_star):
    w -= (1 / L) * 2 / 3 * X.T @ (X @ w - y); k += 1
assert np.allclose(w_star, [7/6, 3/2]) and k <= (L / mu) * np.log(1e6)   # 85 steps vs bound 118
```

### 6.3 Derivation: Newton's method solves a quadratic in one step

Newton's method jumps to the minimizer of the second-order Taylor model at the current point: $w_{t+1} = w_t - H^{-1}\nabla f(w_t)$. For a quadratic, the Taylor model **is** the function (third and higher derivatives are zero), so its minimizer is the true minimizer. Explicitly, from any $w_0$:

$$w_1 = w_0 - (X^\top X)^{-1}X^\top(Xw_0 - y) = w_0 - w_0 + (X^\top X)^{-1}X^\top y = \hat w.$$

The $\frac2n$ factors in $H^{-1}$ and $\nabla f$ cancel. Newton is gradient descent with the perfect preconditioner $H^{-1}$, which makes the valley round, so $\kappa$ stops mattering. The price: forming and factoring $H$ costs $O(nd^2 + d^3)$ time and $O(d^2)$ memory, nothing for $d = 9$ and impossible for a 7-billion-parameter model ($d^2 \approx 5\times10^{19}$ entries). Deep learning lives in between, with cheap curvature approximations (Adam's diagonal scaling, Shampoo's Kronecker factors, Muon's orthogonalization).

```python
rng = np.random.default_rng(1)
Xr, yr, w0 = rng.normal(size=(50, 4)), rng.normal(size=50), rng.normal(size=4)
g = 2 / 50 * Xr.T @ (Xr @ w0 - yr); Hr = 2 / 50 * Xr.T @ Xr
w1 = w0 - np.linalg.solve(Hr, g)
assert np.allclose(w1, np.linalg.lstsq(Xr, yr, rcond=None)[0]) and np.allclose(Xr.T @ (Xr @ w1 - yr), 0)
```

### 6.4 One SVD, every ridge solution

Ridge adds $\lambda\lVert w\rVert^2$: $(X^\top X + \lambda I)w = X^\top y$. Substituting $X = U\Sigma V^\top$ gives $w(\lambda) = V\,\mathrm{diag}\!\big(\tfrac{\sigma_i}{\sigma_i^2 + \lambda}\big)U^\top y$, so one factorization serves every $\lambda$ (Exercise 9). As $\lambda \to 0$ the filter $\sigma/(\sigma^2+\lambda)$ tends to $1/\sigma$ for $\sigma > 0$ and stays $0$ for $\sigma = 0$: the pseudo-inverse, which gives the minimum-norm least-squares solution.

| Method | Cost | Use when |
|---|---|---|
| QR / SVD (`lstsq`) | $O(nd^2)$ | the default, for $d$ up to a few thousand |
| Normal equations + Cholesky | $O(nd^2)$, fastest | well conditioned, or $X^\top X$ streamed in chunks |
| Gradient descent / SGD | $O(nd)$ per step | huge $n$ or $d$, sparse $X$, or inside a bigger model |
| Newton | $O(nd^2 + d^3)$ per step | small $d$, non-quadratic loss (logistic regression, Week 2) |

## 7. Derivation: PCA is the top singular vectors

**Intuition.** Turn the cloud of points until you look along its longest axis. PCA finds the orthogonal directions of greatest spread, in order.

Center the data, $X_c = X - \mathbf 1\bar x^\top$, with sample covariance $C = \frac{1}{n-1}X_c^\top X_c$. The projections $X_cw$ onto a unit vector $w$ have variance $w^\top Cw$. Maximize it subject to $w^\top w = 1$ with a Lagrange multiplier:

$$\nabla_w\big(w^\top Cw - \lambda(w^\top w - 1)\big) = 2Cw - 2\lambda w = 0 \;\Rightarrow\; Cw = \lambda w,\quad w^\top Cw = \lambda.$$

So the best direction is the top eigenvector; adding "orthogonal to those already chosen" gives the next ones in order. Now substitute the thin SVD $X_c = U\Sigma V^\top$:

$$C = \tfrac{1}{n-1}V\Sigma U^\top U\Sigma V^\top = V\,\tfrac{\Sigma^2}{n-1}\,V^\top.$$

That is an eigendecomposition, so **the principal directions are the right singular vectors $v_i$ of $X_c$, with variances $\sigma_i^2/(n-1)$**, and the scores are $X_cV_k = U_k\Sigma_k$. Read the other way, PCA minimizes the reconstruction error $\lVert X_c - X_cV_kV_k^\top\rVert_F^2 = \sum_{i>k}\sigma_i^2$: Eckart–Young again. Take the SVD of $X_c$ rather than eigendecomposing $C$, which squares the condition number (the code reading shows sklearn making this trade). Singular vectors have arbitrary signs, so fix a rule, as sklearn's `svd_flip` does.

**Standardize first** when features have different units, or the feature with the biggest numbers becomes PC1. On standardized California Housing, PC1 and PC2 explain 25% and 23%, and the last two only 1.0% and 0.6%. Those two load mostly on *rooms minus bedrooms* and *latitude plus longitude*, the directions in which two strongly correlated pairs barely vary (correlations 0.84 and −0.92). They are why $\kappa(A)$ is 6.5 rather than 1.

```python
rng = np.random.default_rng(2)
Xp = rng.normal(size=(200, 3)) @ np.array([[3., 1., 0.], [0., 1., 0.], [0., 0., .2]])
Xc = Xp - Xp.mean(axis=0); _, Sg, Vt = np.linalg.svd(Xc, full_matrices=False)
evals, evecs = np.linalg.eigh(np.cov(Xp, rowvar=False))
assert np.allclose(Sg**2 / 199, evals[::-1]) and np.allclose(np.abs(Vt[0]), np.abs(evecs[:, -1]))
assert np.isclose(np.sum((Xc - Xc @ Vt[:1].T @ Vt[:1]) ** 2), np.sum(Sg[1:] ** 2))
```

## 8. NumPy: broadcasting and vectorization

**Broadcasting rule.** Align shapes from the right. Two dimensions are compatible when they are equal or one of them is 1; a size-1 (or missing) dimension is stretched without copying.

```
q2[:, None]   (n, 1)
k2[None, :]   (1, m)        ->  (n, m) table of q2[i] + k2[j]
Q @ K.T       (n, m)
```

**Vectorize:** replace Python loops with whole-array operations, one call into compiled code instead of $n^2$ interpreter steps. Pairwise squared distances need no `(n, m, d)` temporary: $\lVert q_i - k_j\rVert^2 = \lVert q_i\rVert^2 + \lVert k_j\rVert^2 - 2q_i^\top k_j$ is one matmul plus broadcasting (then clamp rounding's tiny negatives).

**The silent bug.** `q2 + k2` with two `(n,)` vectors is an elementwise sum, not a table. When $n = m$ it broadcasts against the `(n, n)` matmul silently and gives garbage (debug drill D1). Likewise `y` of shape `(n, 1)` minus predictions of shape `(n,)` becomes `(n, n)`. Assert shapes, and use `keepdims=True` in reductions you broadcast back.

```python
Qe, Ke = rng.normal(size=(4, 3)), rng.normal(size=(5, 3))
D = (Qe**2).sum(1)[:, None] + (Ke**2).sum(1)[None, :] - 2 * Qe @ Ke.T
assert np.allclose(D, ((Qe[:, None, :] - Ke[None, :, :]) ** 2).sum(-1))
```

## 9. Common mistakes, and how to spot them

- **Missing `[:, None]`** (D1): test with unequal sizes against a slow loop.
- **Statistics over the wrong axis** (D2): `X.std()` is one number for the whole array. After standardizing, `Z.std(axis=0)` must be all ones.
- **Forming `X.T @ X` or calling `inv`**: quietly wrong when $\kappa$ is large. Use `lstsq`, QR or `solve`.
- **Statistics from the test set**: standardize with the training mean and std only.
- **Forgetting to center before PCA**: the first "component" points at the mean.
- **Comparing singular vectors without fixing signs.**
- **`*` versus `@`**: elementwise versus matrix product. `np.dot` on stacks of matrices is not a batched matmul (the NumPy 2.6.0 release candidate of 8 December 2026 deprecates it); use `@`.
- **An unchecked gradient**: run the central difference on every new derivative.

## 10. How this is used in practice in 2026

- scikit-learn's `LinearRegression` centers the data and calls `scipy.linalg.lstsq` (SVD-based), your build's reference. Its `PCA` eigendecomposes the covariance for tall, narrow data, trading a squared condition number for speed (this week's code reading).
- PyTorch autograd is a library of hand-derived VJPs like §5.3; `torch.func.jacrev` builds full Jacobians when you need them.
- Muon, the optimizer, replaces each weight matrix's momentum-averaged gradient $M = U\Sigma V^\top$ by $UV^\top$, using a few Newton–Schulz iterations instead of an SVD (Weeks 9 and 11; 🆕 has an October 2026 analysis on quadratics).
- Precision is a budget: matmuls run in BF16 or FP8 with FP32 accumulation, and FP64 can now be emulated on low-precision tensor cores (🆕). $\kappa$ tells you how many digits you can afford to lose.
- Low rank is everywhere: LoRA (Week 13), embedding retrieval (D1's setting), KV-cache compression.

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **What does multiplying a vector by a matrix do geometrically, and what does the SVD add?** $Ax$ is the mix of $A$'s columns weighted by $x$: where $x$ lands when each $e_j$ lands on column $j$. The SVD says every matrix is rotate ($V^\top$), stretch axis $i$ by $\sigma_i$, rotate ($U$). The $\sigma_i$ give its size ($\sigma_1$), rank (nonzero count) and conditioning ($\sigma_1/\sigma_r$).
2. **What does a dot product tell you, and how do you project $b$ onto the columns of $A$?** $a^\top b = \lVert a\rVert\lVert b\rVert\cos\theta$: how much two vectors agree. Project with $p = Q(Q^\top b)$ from $A = QR$, never with $(A^\top A)^{-1}$: that squares the condition number, doubling the digits lost.
3. **Shapes for $X$ `(n, d)`:** $w$ `(d,)`, $Xw$ `(n,)`, $X^\top X$ `(d, d)`, $\nabla_w\lVert Xw - y\rVert^2 = 2X^\top(Xw - y)$ `(d,)`, Hessian $2X^\top X$ `(d, d)` (§5.1).
4. **Why does gradient descent need standardized features?** The step must stay below $2/\lambda_{\max}$, so the slowest direction shrinks by only $1 - 1/\kappa$ per step: about $\kappa\ln(1/\varepsilon)$ steps. Unequal feature scales make $\kappa$ huge ($5.6\times10^{10}$ raw vs $43$ standardized on California Housing).
5. **Why does one Newton step solve least squares, and why not use Newton on a 7B model?** The loss is quadratic, so its second-order Taylor model is exact (§6.3). With $d = 7\times10^9$ the Hessian has about $5\times10^{19}$ entries, and factoring it costs $O(d^3)$.
6. **What is the softmax Jacobian, and why does it have a zero eigenvalue?** $\mathrm{diag}(s) - ss^\top$. Adding the same constant to every logit doesn't change $s$, so $J\mathbf 1 = 0$.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (scikit-learn `sklearn/decomposition/_pca.py` at `866c0f5`)</summary>

1. **Which solver does `PCA()` pick for a 16,512 × 8 matrix?** `covariance_eigh`: in `_fit` (lines 524–536), `auto` picks it when `n_features <= 1000` and `n_samples >= 10 * n_features`. One pass builds the 8 × 8 covariance, whose eigendecomposition is far cheaper than the SVD of the full data.
2. **"Effectively doubles the condition number" (lines 196–199), made precise.** $\kappa(X_c^\top X_c) = \kappa(X_c)^2$: the digits lost, $\log_{10}\kappa$, double. With $\kappa(X_c) = 10^5$ the covariance has $\kappa = 10^{10}$, leaving about 6 correct digits in the smallest components. Your standardized build data has a small $\kappa$, so `full` and `covariance_eigh` agree to about $10^{-13}$.
3. **Lines 604–610 never center $X$. Why does $X^\top X - n\bar x\bar x^\top$ equal $X_c^\top X_c$, and when is it dangerous?** Expand $(X - \mathbf 1\bar x^\top)^\top(X - \mathbf 1\bar x^\top)$ and use $X^\top\mathbf 1 = n\bar x$. It subtracts two large, nearly equal numbers when a feature's mean is large compared with its spread. For raw latitude (mean 35.6, std 2.1), $\sum x^2 \approx n(35.6^2 + 2.1^2)$ and $n\bar x^2 \approx n \cdot 35.6^2$ share their first 2–3 digits, so about 2.4 of 16 digits cancel; mean $10^6$ with std 1 would lose 12. Standardize first, or center as the SVD branch does.
4. **Why divide by `n_samples - 1` (line 584), and does it change the components or the ratios?** It makes the sample covariance unbiased. It scales every eigenvalue by the same constant, so the directions and the explained-variance ratios don't change.
5. **What does `svd_flip(U, Vt, u_based_decision=False)` (line 640) guarantee?** Flipping $(u_i, v_i) \to (-u_i, -v_i)$ leaves $U\Sigma V^\top$ unchanged, so LAPACK's signs are arbitrary and can differ across versions and BLAS libraries. The flip makes the largest-magnitude entry of each row of `Vt` positive, so the output is deterministic. Your `pca_svd` uses the same rule, so the tests can compare it with sklearn directly.

</details>
