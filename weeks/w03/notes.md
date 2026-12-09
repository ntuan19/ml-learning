# Week 3 lecture notes: classical ML

These notes are the lectures in writing. Read them with a Python prompt open and run every code block: each one checks a claim with `assert`. Section numbers (§) are the ones the exercises, the README and the build refer to.

**Notation.** $n$ training points, $d$ features. $X \in \mathbb{R}^{n\times d}$ has rows $x_i^\top$; $y \in \mathbb{R}^n$. The truth is $y = f(x) + \varepsilon$ with $\mathbb{E}\varepsilon = 0$ and $\operatorname{Var}\varepsilon = \sigma^2$; $\hat f$ is a fitted model. $\lambda$ is a ridge (L2) penalty, $k(x, z)$ a kernel and $K_{ij} = k(x_i, x_j)$ the kernel matrix. In boosting, $g_i$ and $h_i$ are the first and second derivatives of the loss at the current prediction, $G = \sum g_i$ and $H = \sum h_i$ over a set of points, $T$ is the number of leaves of a tree and $w_j$ the value of leaf $j$. $\eta$ is the learning rate.

## 0. Learning objectives

By Sunday you can:
1. Derive the bias–variance decomposition, compute both terms exactly for ridge regression, and say which knob of each model moves which term.
2. Derive the soft-margin SVM dual and its KKT conditions from the Lagrangian, and solve it with SMO to the same decision function as scikit-learn.
3. Derive XGBoost's leaf weight and split gain from a second-order Taylor expansion, and implement exact greedy split finding with learned directions for missing values.
4. Implement k-means++, Lloyd's algorithm, and EM for a Gaussian mixture in log space, and prove that each step never makes its objective worse.
5. Find leakage in a cross-validation loop from its symptom, and encode categories out of fold.
6. Explain double descent with the minimum-norm solution, and reproduce the peak at $N = n$.

## 1. The map of the week

Classical ML is the part of the field where you can still see every moving part. A tree, a kernel machine and a mixture model each fit in a page of NumPy, and the ideas they introduce (regularization, margins, ensembles, latent variables, honest validation) are the same ideas you will use on transformers in Week 11. They are also not museum pieces. On tables of numbers and categories, which is most of the data inside a company, gradient-boosted trees are still the default model in December 2026 (§12).

Leo Breiman, whose 2001 essay is this week's skim paper, split statisticians into two cultures. The *data modeling* culture assumes a stochastic model ($y = X\beta + \varepsilon$) and judges it by goodness of fit. The *algorithmic modeling* culture treats nature as a black box and judges a model by how well it predicts held-out data. This week lives in the second culture, so the most important tool of the week is not a model at all: it is cross-validation done right.

Here is the lens for every model this week:

```
           more flexible  ------------------------------------>  less flexible
trees:     deeper, smaller min_samples_leaf          shallower, bigger leaves
kernels:   larger gamma (RBF), smaller lambda         smaller gamma, larger lambda
SVM:       larger C                                   smaller C
k-means:   larger k                                   smaller k
boosting:  more rounds, bigger eta, smaller lambda    fewer rounds, smaller eta, bigger lambda/gamma
           low bias, high variance                    high bias, low variance
```

## 2. Bias, variance and model selection

### 2.1 The decomposition

**Intuition.** Think of training a model as throwing darts with a randomly bent arm. Each training set bends the arm differently. *Bias* is how far the center of your dart cloud is from the bullseye; *variance* is how spread out the cloud is; and *noise* is the bullseye itself wobbling, which nothing can fix.

**Derivation.** Fix a test input $x$. The training set $D$ is random, so $\hat f(x)$ is a random variable; the test label is $y = f(x) + \varepsilon$ with fresh noise, independent of $D$. Write $\bar f(x) = \mathbb{E}_D \hat f(x)$. Then

$$
\begin{aligned}
\mathbb{E}\big[(y - \hat f(x))^2\big]
&= \mathbb{E}\big[(\varepsilon + (f(x) - \bar f(x)) + (\bar f(x) - \hat f(x)))^2\big]\\
&= \underbrace{\sigma^2}_{\text{noise}} + \underbrace{(f(x) - \bar f(x))^2}_{\text{bias}^2} + \underbrace{\mathbb{E}_D(\hat f(x) - \bar f(x))^2}_{\text{variance}}.
\end{aligned}
$$

All three cross terms vanish. Two of them contain $\mathbb{E}\varepsilon = 0$ times something independent of $\varepsilon$, and the third is $(f - \bar f)\,\mathbb{E}_D(\bar f - \hat f) = 0$ by the definition of $\bar f$. The decomposition holds at each $x$; average over test inputs to get the expected test error.

### 2.2 Ridge, exactly

Ridge regression without an intercept fits $\hat w = (X^\top X + \lambda I)^{-1}X^\top y$. Its prediction at $x_0$ is linear in $y$: $\hat f(x_0) = s^\top y$ with $s^\top = x_0^\top (X^\top X + \lambda I)^{-1} X^\top$. With a fixed design and $y = f(X) + \varepsilon$:

$$\text{bias}(x_0) = s^\top f(X) - f(x_0), \qquad \text{var}(x_0) = \sigma^2 \lVert s\rVert^2.$$

That is Exercise 3, and it holds for any linear smoother (kernel ridge, k-nearest neighbors, a fixed tree's leaf averages).

**Worked example.** Take one feature, $X = (1, 2)^\top$, the truth $f(x) = 2x$, $\sigma = 1$ and $x_0 = 1$. Then $X^\top X = 5$, $\mathbb{E}\hat w = X^\top f(X)/(5 + \lambda) = 10/(5+\lambda)$, so the bias is $10/(5+\lambda) - 2 = -2\lambda/(5+\lambda)$ and the variance is $\lVert X\rVert^2/(5+\lambda)^2 = 5/(5+\lambda)^2$. At $\lambda = 0$: bias 0, variance 0.2. At $\lambda = 5$: bias² 1, variance 0.05. Shrinking traded a lot of bias for a little variance; a good $\lambda$ sits where their sum is smallest.

```python
import numpy as np
X, f = np.array([[1.0], [2.0]]), lambda x: 2 * x
for lam, b2, var in [(0.0, 0.0, 0.2), (5.0, 1.0, 0.05)]:
    s = X @ np.linalg.solve(X.T @ X + lam * np.eye(1), np.array([1.0]))   # s = X (X^T X + lam)^-1 x0
    assert np.isclose((s @ f(X[:, 0]) - f(1.0)) ** 2, b2) and np.isclose(s @ s, var)
# and the decomposition itself, by simulation
rng = np.random.default_rng(0)
Y = f(X[:, 0]) + rng.normal(size=(200_000, 2))
pred = Y @ X[:, 0] / (5 + 5.0)                      # ridge with lam = 5, predicting at x0 = 1
y0 = f(1.0) + rng.normal(size=200_000)
assert abs(np.mean((y0 - pred) ** 2) - (1 + 1.0 + 0.05)) < 0.02   # noise + bias^2 + variance
```

### 2.3 Cross-validation

You can't compute bias and variance on real data, because you don't know $f$. What you can estimate is their sum plus noise, the test error, and that is what cross-validation does. **K-fold CV** splits the data into $K$ folds, trains on $K-1$ and scores the held-out one, $K$ times. **Leave-one-out (LOO)** is $K = n$. Two facts matter in practice:

- **CV estimates the error of a procedure, not of one fitted model.** Everything that learns from data (scaling, imputation, feature selection, target encoding, choosing $\lambda$) is part of the procedure, so it must be refit inside every training fold (§8.2).
- **CV estimates are noisy.** In this week's build, the same model scored between 0.1196 and 0.1234 RMSE on five different shuffles of the folds (standard deviation 0.0014). A 0.0005 improvement is not a result.

## 3. Kernels

### 3.1 Feature maps and the kernel trick

**Intuition.** A linear model in a richer feature space is a nonlinear model in the original space. Polynomial features $\phi(x) = (1, \sqrt 2\,x, x^2)$ make a parabola linear. A kernel is a shortcut: it computes the dot product $\phi(x)^\top\phi(z)$ without ever building $\phi$, like a hotel concierge who tells you how similar two guests are without opening their files.

**Definition.** A kernel is a function $k(x, z) = \phi(x)^\top \phi(z)$ for some feature map $\phi$. Mercer's condition: $k$ is a kernel if and only if, for every finite set of points, the kernel matrix $K$ is symmetric positive semidefinite. Two you will use: the polynomial kernel $(1 + x^\top z)^p$ and the RBF (Gaussian) kernel $\exp(-\gamma\lVert x - z\rVert^2)$, whose feature map is infinite-dimensional. Proving that is UW CSE 446 HW3 problem A2, so these notes leave it to you.

**Worked example.** For $k(x, z) = (1 + xz)^2$ in one dimension, $(1 + 2\cdot 3)^2 = 49$, and $\phi(2)^\top\phi(3) = 1 + 2\cdot 6 + 4 \cdot 9 = 49$.

```python
import numpy as np
phi = lambda x: np.array([1.0, np.sqrt(2) * x, x ** 2])
assert np.isclose(phi(2.0) @ phi(3.0), (1 + 2.0 * 3.0) ** 2)
```

### 3.2 Kernel ridge regression and the representer theorem

Start from ridge in feature space, $\min_w \lVert y - \Phi w\rVert^2 + \lambda\lVert w\rVert^2$, with $\Phi$ the $n \times D$ matrix of features. Its solution satisfies $(\Phi^\top\Phi + \lambda I)w = \Phi^\top y$. The *push-through identity* $(\Phi^\top\Phi + \lambda I)^{-1}\Phi^\top = \Phi^\top(\Phi\Phi^\top + \lambda I)^{-1}$ (multiply both sides by $(\Phi^\top\Phi + \lambda I)$ on the left and by $(\Phi\Phi^\top + \lambda I)$ on the right to check) gives

$$w = \Phi^\top \alpha, \qquad \alpha = (K + \lambda I)^{-1} y, \qquad \hat f(x) = \sum_i \alpha_i\, k(x_i, x),$$

because $\Phi\Phi^\top = K$. The weight vector is a combination of the training points: that is the **representer theorem**, and it holds for any loss plus an L2 penalty. You never touch $\phi$, so $D$ can be infinite. The price is an $n\times n$ solve, $O(n^3)$, which is why kernel methods stall around $n \approx 10^5$ and why random features (§10) were invented.

**Choosing γ.** For the RBF kernel, a tiny $\gamma$ makes $K$ nearly all ones (every point looks alike: high bias) and a huge $\gamma$ makes $K \approx I$ (every point is alone: the model memorizes). HW3 suggests the *median heuristic*, $\gamma = 1/\operatorname{median}\lVert x_i - x_j\rVert^2$, as the center of a search grid.

### 3.3 Leave-one-out for free

For any linear smoother $\hat y = Hy$ fit by penalized least squares, the LOO residual needs no refitting (ESL eq. 7.51):

$$y_i - \hat f^{(-i)}(x_i) = \frac{y_i - \hat y_i}{1 - H_{ii}}.$$

**Derivation.** Let $\hat f^{(-i)}$ be the fit without point $i$. Build labels $\tilde y$ equal to $y$ except $\tilde y_i = \hat f^{(-i)}(x_i)$. Fitting on $\tilde y$ gives $\hat f^{(-i)}$ again: adding a point that $\hat f^{(-i)}$ already fits perfectly adds zero to its loss, and $\hat f^{(-i)}$ already minimizes everything else. So $\hat f^{(-i)}(x_i) = (H\tilde y)_i = \hat y_i + H_{ii}(\hat f^{(-i)}(x_i) - y_i)$. Subtract both sides from $y_i$ and solve for $y_i - \hat f^{(-i)}(x_i)$. For kernel ridge, $H = K(K + \lambda I)^{-1}$. With one eigendecomposition $K = U\operatorname{diag}(s)U^\top$, $H = U\operatorname{diag}(s/(s+\lambda))U^\top$ for every $\lambda$ at once, so a whole LOO curve costs one $O(n^3)$ factorization instead of $n$ of them per $\lambda$ (Exercise 6).

```python
import numpy as np
rng = np.random.default_rng(1)
x = rng.uniform(size=25); y = np.sin(6 * x) + 0.3 * rng.normal(size=25)
K, lam = np.exp(-10 * (x[:, None] - x[None, :]) ** 2), 0.1
H = K @ np.linalg.inv(K + lam * np.eye(25))            # fine for a 25 x 25 check
shortcut = (y - H @ y) / (1 - np.diag(H))
brute = [y[i] - K[i, m] @ np.linalg.solve(K[np.ix_(m, m)] + lam * np.eye(24), y[m])
         for i in range(25) for m in [np.arange(25) != i]]
assert np.allclose(shortcut, brute)
```

## 4. Support vector machines

### 4.1 Margins and the primal

**Intuition.** Of all the lines that separate two classes, pick the one with the widest empty street around it. Points far from the street don't matter; only the ones on its edges, the *support vectors*, hold it in place, like tent poles.

For a classifier $f(x) = w^\top x + b$ with labels $y_i \in \{-1, +1\}$, the distance of $x_i$ from the boundary is $y_i f(x_i)/\lVert w\rVert$ (the *geometric margin*). Scale $w$ and $b$ so that the closest points have $y_i f(x_i) = 1$; then the street is $2/\lVert w\rVert$ wide and maximizing it means

$$\min_{w, b}\ \tfrac12\lVert w\rVert^2 \quad\text{s.t.}\quad y_i(w^\top x_i + b) \ge 1.$$

Real data overlaps, so the **soft margin** adds slack $\xi_i \ge 0$ and pays $C$ per unit:

$$\min_{w, b, \xi}\ \tfrac12\lVert w\rVert^2 + C\sum_i \xi_i \quad\text{s.t.}\quad y_i(w^\top x_i + b) \ge 1 - \xi_i,\ \xi_i \ge 0.$$

At the optimum $\xi_i = \max(0, 1 - y_i f(x_i))$, so this is the **hinge loss** plus an L2 penalty, with $C$ playing $1/\lambda$. The hinge loss is zero beyond the margin, which is why most points end up with no influence. Logistic regression has the same shape with a smooth loss that never quite reaches zero (ISLP §9.5).

### 4.2 The dual, derived

Attach multipliers $\alpha_i \ge 0$ to the margin constraints and $r_i \ge 0$ to $\xi_i \ge 0$:

$$\mathcal L = \tfrac12\lVert w\rVert^2 + C\sum_i\xi_i - \sum_i \alpha_i\big[y_i(w^\top x_i + b) - 1 + \xi_i\big] - \sum_i r_i \xi_i.$$

Set the derivatives with respect to the primal variables to zero:

$$\frac{\partial\mathcal L}{\partial w} = 0 \Rightarrow w = \sum_i \alpha_i y_i x_i, \qquad \frac{\partial\mathcal L}{\partial b} = 0 \Rightarrow \sum_i \alpha_i y_i = 0, \qquad \frac{\partial\mathcal L}{\partial \xi_i} = 0 \Rightarrow \alpha_i = C - r_i \le C.$$

Substitute them back. The $\xi$ terms cancel, $b$ drops out, and $\tfrac12\lVert w\rVert^2 - \sum_i \alpha_i y_i w^\top x_i = -\tfrac12\lVert w\rVert^2$, leaving the dual

$$\max_{\alpha}\ \sum_i \alpha_i - \tfrac12\sum_{i,j}\alpha_i\alpha_j y_i y_j\, x_i^\top x_j \quad\text{s.t.}\quad 0 \le \alpha_i \le C,\ \sum_i\alpha_i y_i = 0.$$

The data appears only through dot products, so replace $x_i^\top x_j$ by $K_{ij}$ and the decision function becomes $f(x) = \sum_i \alpha_i y_i k(x_i, x) + b$: a kernel SVM. The problem is a convex quadratic program, and Slater's condition holds (the constraints are linear), so there is no duality gap.

### 4.3 The KKT conditions

Complementary slackness, $\alpha_i[y_i f(x_i) - 1 + \xi_i] = 0$ and $r_i\xi_i = 0$, sorts every training point into one of three groups:

| $\alpha_i$ | meaning | margin $y_i f(x_i)$ |
|---|---|---|
| $0$ | outside the street, no influence | $\ge 1$ |
| $0 < \alpha_i < C$ | exactly on the edge (a *free* support vector) | $= 1$ |
| $C$ | inside the street or misclassified | $\le 1$ |

Free support vectors give you $b$: $y_i f(x_i) = 1$ means $b = y_i - \sum_j \alpha_j y_j K_{ji}$; average it over all of them for stability. Exercise 10's tests check exactly this table.

### 4.4 SMO

Sequential minimal optimization (Platt 1998; CS229 main notes §6.8) is coordinate ascent that respects the constraint $\sum_i \alpha_i y_i = 0$. Changing one $\alpha_i$ alone would break it, so SMO moves two at a time along the line $y_i\,\delta_i + y_j\,\delta_j = 0$. Write the dual as a minimization, $F(\alpha) = \tfrac12\alpha^\top Q\alpha - \mathbf 1^\top\alpha$ with $Q_{ij} = y_iy_jK_{ij}$, gradient $\nabla F = Q\alpha - \mathbf 1$, and score $s_t = -y_t(\nabla F)_t$. Moving $\alpha_i \mathrel{+}= y_i t$ and $\alpha_j \mathrel{-}= y_j t$ changes $F$ by

$$-t\,(s_i - s_j) + \tfrac12 t^2 (K_{ii} + K_{jj} - 2K_{ij}),$$

a parabola minimized at $t^* = (s_i - s_j)/(K_{ii} + K_{jj} - 2K_{ij})$, which you then clip so both multipliers stay in $[0, C]$. The *maximal violating pair* picks $i$ with the largest score among points that can move up and $j$ with the smallest among points that can move down. When the gap $s_i - s_j$ falls below a tolerance, the KKT conditions hold to that tolerance and you stop. That is LIBSVM's first-order rule, and it is what Exercise 10 asks for.

**Worked example.** Two points, $x_1 = (1, 0)$ with $y_1 = +1$ and $x_2 = (-1, 0)$ with $y_2 = -1$, linear kernel, large $C$. At $\alpha = 0$ the gradient is $-\mathbf 1$, so $s = (1, -1)$; the curvature is $1 + 1 - 2(-1) = 4$, so $t^* = 2/4 = 0.5$ and one step gives $\alpha = (0.5, 0.5)$. Then $w = 0.5\,(1, 0) + 0.5\,(-1)(-1, 0) = (1, 0)$, $b = 1 - w^\top x_1 = 0$, and the street has half-width $1/\lVert w\rVert = 1$: the boundary is the vertical axis, exactly halfway between the points.

```python
import numpy as np
from sklearn.svm import SVC
X = np.array([[1.0, 0.0], [-1.0, 0.0]]); y = np.array([1.0, -1.0])
K = X @ X.T
s = -y * (-np.ones(2))                              # scores at alpha = 0
t = (s[0] - s[1]) / (K[0, 0] + K[1, 1] - 2 * K[0, 1])
alpha = np.array([y[0] * t, -y[1] * t])
w = (alpha * y) @ X
ref = SVC(kernel="linear", C=1e6).fit(X, y)
assert np.allclose(alpha, 0.5) and np.allclose(w, ref.coef_[0]) and abs(ref.intercept_[0]) < 1e-12
```

## 5. Trees and forests

### 5.1 Growing a regression tree

**Intuition.** A tree plays twenty questions with your data: "is the living area above 1,500 square feet?", then "is the quality above 7?", and predicts the average answer in each final box. CART grows it greedily: at each node, try every feature and every threshold, and keep the split that most reduces the squared error.

**The split criterion.** For a set $S$, $\text{SSE}(S) = \sum_{i\in S}(y_i - \bar y_S)^2 = \sum_{i\in S} y_i^2 - (\sum_{i\in S} y_i)^2/|S|$. When a node splits into $L$ and $R$, the $\sum y_i^2$ terms are the same on both sides of the ledger, so

$$\text{gain} = \text{SSE}(S) - \text{SSE}(L) - \text{SSE}(R) = \frac{s_L^2}{n_L} + \frac{s_R^2}{n_R} - \frac{s^2}{n},$$

with $s_L, n_L$ the sum and count on the left. Sort the feature once, take a cumulative sum of $y$, and you have $s_L$ for every threshold at once: $O(n\log n)$ per feature instead of $O(n^2)$ (Exercise 4). One trap: the formula subtracts large numbers when $y$ has a large mean. The gain doesn't change if you shift $y$, so center it first.

**Worked example.** $x = (1, 2, 3, 4)$, $y = (0, 0, 10, 10)$. Splitting at 2.5 gives $s_L = 0$, $s_R = 20$, so the gain is $0 + 400/2 - 400/4 = 100$, which is all of $\text{SSE}(S) = 4\cdot 25$: both children are pure.

```python
import numpy as np
x, y = np.array([1.0, 2, 3, 4]), np.array([0.0, 0, 10, 10])
c = np.cumsum(y - y.mean())                            # centered cumulative sums
n_l = np.arange(1, 4)
gain = c[:-1] ** 2 / n_l + (c[-1] - c[:-1]) ** 2 / (4 - n_l) - c[-1] ** 2 / 4
assert np.allclose(gain, [100 / 3, 100, 100 / 3])      # the middle threshold wins
yb = y + 1e8                                           # same data, shifted
cb = np.cumsum(yb)
naive = cb[:-1] ** 2 / n_l + (cb[-1] - cb[:-1]) ** 2 / (4 - n_l) - cb[-1] ** 2 / 4
assert not np.allclose(naive, gain)                    # uncentered sums lose the digits
```

For classification, the same recipe uses an impurity instead of SSE: Gini, $1 - \sum_k p_k^2$, or entropy, $-\sum_k p_k\log p_k$. Both are strictly concave in the class proportions, so a split that makes the children purer always scores better. The misclassification rate is piecewise linear, and many useful splits don't change it at all.

**Stopping and pruning.** A tree grown until every leaf is pure has low bias and huge variance. Limit the depth, require `min_samples_leaf`, or grow big and prune with *cost-complexity* $\text{SSE}(T) + \alpha|T|$, a penalty per leaf. Keep $\alpha|T|$ in mind: XGBoost's $\gamma T$ is the same idea (§9).

### 5.2 Bagging and random forests

Averaging $B$ models whose predictions each have variance $\sigma^2$ and pairwise correlation $\rho$ gives variance (ESL eq. 15.1)

$$\rho\,\sigma^2 + \frac{1 - \rho}{B}\,\sigma^2.$$

More trees kill the second term, but the first stays. Bagging (each tree on a bootstrap sample) lowers variance only as far as the trees are decorrelated. Random forests decorrelate them further by letting each split consider only a random subset of features (`max_features`). The rows a tree never saw (about $e^{-1} \approx 37\%$ of them) give a free *out-of-bag* error estimate. Forests reduce variance and leave the bias of a deep tree alone; boosting does the opposite (§9).

```python
import numpy as np
rng = np.random.default_rng(2)
rho, sigma2, B, T = 0.3, 1.0, 25, 200_000
common = rng.normal(size=(T, 1)) * np.sqrt(rho)          # shared part creates the correlation
preds = common + rng.normal(size=(T, B)) * np.sqrt(1 - rho)
assert abs(preds.mean(axis=1).var() - (rho * sigma2 + (1 - rho) * sigma2 / B)) < 0.01
assert abs(np.mean(np.all(rng.integers(0, 1000, size=(2000, 1000)) != 0, axis=1)) - np.exp(-1)) < 0.03
```

## 6. k-means and k-means++

### 6.1 Lloyd's algorithm

**Intuition.** Drop $k$ flags on a map, send every house to its nearest flag, then move each flag to the middle of its houses. Repeat until nobody moves.

**Objective.** $J(c, \mu) = \sum_i \lVert x_i - \mu_{c_i}\rVert^2$. Lloyd's algorithm alternates two steps, and neither can raise $J$. Assigning each point to its nearest center minimizes $J$ over $c$ for fixed $\mu$. Moving each center to the mean of its points minimizes it over $\mu$ for fixed $c$, because $\sum_{i\in S}\lVert x_i - m\rVert^2 = \sum_{i \in S}\lVert x_i - \bar x_S\rVert^2 + |S|\,\lVert \bar x_S - m\rVert^2$. There are finitely many partitions, so it stops, but only at a local minimum, and which one depends on where you start. Features must be on comparable scales, since $J$ is a plain Euclidean distance.

### 6.2 k-means++

Arthur and Vassilvitskii (2007) start smarter: the first center is a uniformly random point, and each next one is point $x$ with probability $D(x)^2/\sum_{x'} D(x')^2$, where $D(x)$ is the distance to the nearest center chosen so far. Far, unclaimed points are likely picks; points already covered are never picked again. The payoff is a guarantee: in expectation, the seeding alone is within a factor $8(\ln k + 2)$ of the optimal $J$. It is the default in scikit-learn.

**Worked example.** Points $0, 1, 3, 10$ on a line, first center at 0. The squared distances are $0, 1, 9, 100$, so the second center is 1, 3 or 10 with probability $1/110$, $9/110$ and $100/110$. Uniform sampling would give $1/3$ each, and sampling by $D$ instead of $D^2$ would give $1/14$, $3/14$, $10/14$. Exercise 5's test tells these three apart.

### 6.3 k-means is hard EM

Take a Gaussian mixture (§7) with equal weights and shared covariance $\sigma^2 I$, and let $\sigma \to 0$. Each responsibility becomes 1 for the nearest center and 0 for the rest, and the M-step mean becomes the cluster mean. So k-means is EM with hard assignments, and EM is k-means with soft ones.

## 7. EM and Gaussian mixtures

### 7.1 The model

A Gaussian mixture says each point first picks a component $z \in \{1..K\}$ with probability $\pi_k$, then draws $x \sim \mathcal N(\mu_k, \Sigma_k)$. If you knew every $z_i$, fitting would be $K$ separate Gaussian MLEs. You don't, and the log-likelihood $\ell(\theta) = \sum_i \log\sum_k \pi_k\,\mathcal N(x_i\mid\mu_k, \Sigma_k)$ has a sum inside the log, with no closed form.

### 7.2 Why EM works

**Intuition.** EM is like fitting a dress with a seamstress who can only take in one seam at a time: guess who belongs where, refit, guess again. Each round the fit can only get better.

**Derivation.** For any distribution $q_i$ over $z$, Jensen's inequality (log is concave) gives a lower bound, the *evidence lower bound* (ELBO):

$$\log p(x_i;\theta) = \log\sum_z q_i(z)\,\frac{p(x_i, z;\theta)}{q_i(z)} \ \ge\ \sum_z q_i(z)\log\frac{p(x_i, z;\theta)}{q_i(z)},$$

with equality when $q_i(z) = p(z\mid x_i;\theta)$, because the ratio inside is then constant in $z$. The **E-step** sets $q_i$ to that posterior, which makes the bound tight at the current $\theta_t$. The **M-step** maximizes the bound over $\theta$. Then

$$\ell(\theta_{t+1}) \ \ge\ \text{ELBO}(q_t, \theta_{t+1})\ \ge\ \text{ELBO}(q_t, \theta_t) = \ell(\theta_t).$$

The likelihood never decreases (CS229 main notes §11.2–11.4). That gives you a free unit test: if your log-likelihood ever goes down, you have a bug.

### 7.3 The GMM updates

With responsibilities $r_{ik} = q_i(k)$, the bound is $\sum_{i,k} r_{ik}[\log\pi_k + \log\mathcal N(x_i\mid\mu_k, \Sigma_k)]$ plus terms without $\theta$. Setting its gradient in $\mu_k$ to zero, $\sum_i r_{ik}\Sigma_k^{-1}(x_i - \mu_k) = 0$, gives a weighted mean. The same steps give the rest:

$$N_k = \sum_i r_{ik},\quad \pi_k = \frac{N_k}{n},\quad \mu_k = \frac{1}{N_k}\sum_i r_{ik}x_i,\quad \Sigma_k = \frac{1}{N_k}\sum_i r_{ik}(x_i - \mu_k)(x_i - \mu_k)^\top.$$

($\pi_k$ comes from a Lagrange multiplier for $\sum_k \pi_k = 1$.) $\Sigma_k$ uses the *new* $\mu_k$ and divides by $N_k$, not $N_k - 1$: it is a maximum-likelihood estimate.

**Worked example.** One dimension, $\pi = (\tfrac12, \tfrac12)$, $\mu = (1, -1)$, $\sigma = 1$, and $x = 0.5$. Then $r_1 = e^{-0.125}/(e^{-0.125} + e^{-1.125}) = 1/(1 + e^{-1}) \approx 0.731$.

### 7.4 Log space and singularities

Far from every mean, $\log\mathcal N$ is around $-10^6$ and `exp` returns exactly 0 for every component, so naive normalization gives $0/0$. Compute $\log\pi_k + \log\mathcal N$ for all $k$ and normalize with log-sum-exp, $\log\sum_k e^{a_k} = m + \log\sum_k e^{a_k - m}$ with $m = \max_k a_k$; you wrote it in Week 2. Get $\log\mathcal N$ from a Cholesky factor $\Sigma = LL^\top$: the Mahalanobis term is $\lVert L^{-1}(x - \mu)\rVert^2$ and $\log\det\Sigma = 2\sum_j\log L_{jj}$. Finally, the GMM likelihood is unbounded: put one component on one data point and shrink its covariance, and $\ell \to \infty$. Adding `reg_covar` $\cdot I$ to every $\Sigma_k$ (scikit-learn's default is $10^{-6}$) keeps EM away from those spikes.

```python
import numpy as np
from scipy.special import logsumexp
a = np.array([-0.5 * (0.5 - 1) ** 2, -0.5 * (0.5 + 1) ** 2])     # log N up to a shared constant
assert np.isclose(np.exp(a[0] - logsumexp(a)), 1 / (1 + np.exp(-1)))
far = np.array([-1e6, -1e6 - 2.0])
with np.errstate(invalid="ignore"):
    assert np.isnan(np.exp(far)[0] / np.exp(far).sum())          # 0 / 0
assert np.isclose(np.exp(far[0] - logsumexp(far)), 1 / (1 + np.exp(-2.0)))
```

## 8. Evaluation and leakage

### 8.1 ROC AUC is a ranking statistic

The ROC curve plots the true-positive rate against the false-positive rate as the threshold slides. Its area has a cleaner meaning: **AUC is the probability that a random positive scores above a random negative**, with ties counting one half. That is the Mann–Whitney U statistic, so you can compute it from ranks. Rank all scores ($1..n$, ties get the average rank); the sum of the positives' ranks minus $n_+(n_+ + 1)/2$ counts the (positive, negative) pairs ordered correctly. Divide by $n_+ n_-$. One sort, $O(n\log n)$ (Exercise 1).

**Worked example.** Scores $(0.1, 0.4, 0.35, 0.8)$ with labels $(0, 0, 1, 1)$ have ranks $(1, 3, 2, 4)$. The positives' ranks sum to 6, $6 - 3 = 3$ of the 4 pairs are correct, and AUC $= 0.75$.

AUC ignores calibration (any increasing transform of the scores gives the same AUC) and can look excellent on a 1%-positive problem where precision is terrible. For rare positives, read the precision–recall curve too.

```python
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
s, y = np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])
r = rankdata(s)
assert (r[y == 1].sum() - 3) / 4 == 0.75 == roc_auc_score(y, s)
```

### 8.2 Leakage: anything that learns is part of the model

**Leakage** is any path by which information about the held-out labels reaches the model you are scoring. The CV number then measures how well you peeked. The classic version is ESL §7.10.2, "The Wrong and Right Way to Do Cross-validation". Take 50 samples, 5,000 features and labels independent of everything. Pick the 100 features most correlated with the labels on all the data, then cross-validate a 1-nearest-neighbor classifier on them: over 50 simulations, the average CV error came out at 3%, where the true error is 50%. Debug drill D1 is that experiment. With 2,000 features and coin-flip labels, selection outside the loop reports 80–90% accuracy; inside a `Pipeline` it reports about 50%.

The rule: **fit nothing on data the held-out fold contains.** Put scaling, imputation, feature selection, encoders and the model in one scikit-learn `Pipeline` and hand the pipeline to `cross_val_score`; then every step is refit on each training fold. Three more ways leakage gets in:
- **Tuning on the test set.** If you pick hyperparameters by CV score, that score is optimistic. Use nested CV, or a final holdout you touch once.
- **Groups and time.** If one house sells twice, or one patient has five scans, random folds put near-copies on both sides. Use `GroupKFold`; for forecasting, `TimeSeriesSplit`.
- **Features from the future**, such as "number of support tickets in the 30 days after signup" used to predict churn at signup.

### 8.3 Target encoding, out of fold

High-cardinality categories (zip codes, product IDs) are awkward to one-hot. *Target encoding* replaces each category by its mean target, shrunk toward the global mean when the category is rare (the *m-estimate*):

$$\text{enc}(c) = \frac{n_c\,\bar y_c + m\,\mu}{n_c + m}.$$

Computed on the same rows you train on, it leaks: a category seen once encodes its own label, and the model learns to trust that column completely. The fix is cross-fitting. Split the training data into folds and encode each fold with statistics from the other folds only (Exercise 2). scikit-learn's `TargetEncoder.fit_transform` does exactly this, while its `.transform` on new data uses statistics from all the training data.

## 9. Boosting: from Friedman to XGBoost

### 9.1 Gradient descent in function space

**Intuition.** Boosting builds a committee of weak experts one at a time, each one hired to fix the mistakes the committee is still making. Forests average independent opinions to cancel noise (variance); boosting stacks corrections to remove systematic error (bias).

Friedman's view (2001) is that boosting is gradient descent where the parameter is the function itself. Start from a constant $F_0$, the best one for the loss (the mean, for squared error). At round $m$, compute the negative gradient of the loss at the *current* predictions, $-\partial \ell(y_i, F)/\partial F\,|_{F = F_{m-1}(x_i)}$; for $\tfrac12(y - F)^2$ that is the residual $y_i - F_{m-1}(x_i)$. Fit a small tree $h_m$ to it, and take a step: $F_m = F_{m-1} + \eta\, h_m$. The learning rate $\eta$ (*shrinkage*) trades more rounds for better generalization. The gradient must be recomputed every round. Debug drill D2 computes it once, so every tree chases the first residual and the model overshoots once $m\eta > 1$.

### 9.2 XGBoost's second-order objective, derived

Chen and Guestrin (2016) make two changes: they regularize the trees, and they use the second derivative too. The full objective (eq. 2) is the loss plus $\Omega(f_k)$ for every tree, with $\Omega(f) = \gamma T + \tfrac12\lambda\lVert w\rVert^2$. Training is greedy: at round $t$ the model adds one tree $f_t$ and minimizes (the unnumbered display at the start of §2.2)

$$\mathcal L^{(t)} = \sum_i \ell\big(y_i, \hat y_i^{(t-1)} + f_t(x_i)\big) + \Omega(f_t).$$

Expand $\ell$ to second order around the current prediction, with $g_i = \partial_{\hat y}\ell(y_i, \hat y^{(t-1)})$ and $h_i = \partial^2_{\hat y}\ell(y_i, \hat y^{(t-1)})$, and drop the constant $\sum_i \ell(y_i, \hat y_i^{(t-1)})$ (eq. 3):

$$\tilde{\mathcal L}^{(t)} = \sum_i\big[g_i f_t(x_i) + \tfrac12 h_i f_t(x_i)^2\big] + \gamma T + \tfrac12\lambda\sum_{j=1}^T w_j^2.$$

A tree is constant on each leaf: $f_t(x_i) = w_j$ for every $i$ in leaf $I_j$. Group the sum by leaf, with $G_j = \sum_{i\in I_j}g_i$ and $H_j = \sum_{i\in I_j}h_i$ (eq. 4):

$$\tilde{\mathcal L}^{(t)} = \sum_{j=1}^T\big[G_j w_j + \tfrac12(H_j + \lambda)w_j^2\big] + \gamma T.$$

Each bracket is a separate one-dimensional parabola in $w_j$. Its minimizer and minimum are (eqs. 5 and 6)

$$w_j^* = -\frac{G_j}{H_j + \lambda}, \qquad \tilde{\mathcal L}^{(t)}(q) = -\frac12\sum_{j=1}^T\frac{G_j^2}{H_j + \lambda} + \gamma T.$$

Eq. 6 scores a tree *structure* $q$ without fitting anything. Splitting one leaf into $L$ and $R$ replaces one term by two and adds one leaf, so the improvement is (eq. 7)

$$\text{gain} = \frac12\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma.$$

Split only if the gain is positive. **What each knob does:** $\lambda$ shrinks every leaf weight toward zero, most for leaves with little hessian (few points or confident points); $\gamma$ is a fixed price per leaf, which prunes splits that don't pay; `min_child_weight` refuses children with $H < $ that value; $\eta$ scales every tree.

**Two sanity checks.** For squared loss, $g_i = \hat y_i - y_i$ and $h_i = 1$, so $w^* = \sum(\text{residuals})/(n_j + \lambda)$: with $\lambda = 0$ it is the mean residual, and the gain is half the SSE reduction of §5.1. XGBoost with $\lambda = \gamma = 0$ and squared loss *is* Friedman's gradient boosting (Exercise 9's test checks this against scikit-learn). For logistic loss, $g_i = p_i - y_i$ and $h_i = p_i(1 - p_i)$, so the leaf value is one Newton step on the log-odds.

**Worked example.** One feature $x = (1, 2, 3, 4)$, gradients $g = (-1, -1, 1, 1)$, $h = 1$, $\lambda = 1$, $\gamma = 0$. The split at 2.5 has $G_L = -2$, $H_L = 2$, $G_R = 2$, $H_R = 2$ and a parent with $G = 0$, so the gain is $\tfrac12(4/3 + 4/3 - 0) = 4/3$, and the leaves get $w_L = 2/3$ and $w_R = -2/3$.

```python
import numpy as np
gL, hL, gR, hR, lam = -2.0, 2.0, 2.0, 2.0, 1.0
gain = 0.5 * (gL**2 / (hL + lam) + gR**2 / (hR + lam) - (gL + gR) ** 2 / (hL + hR + lam))
assert np.isclose(gain, 4 / 3) and np.isclose(-gL / (hL + lam), 2 / 3)
# the second-order objective of a leaf is minimized at w* = -G/(H + lam)
w = np.linspace(-2, 2, 40001)
assert np.isclose(w[np.argmin(gL * w + 0.5 * (hL + lam) * w**2)], 2 / 3, atol=1e-4)
# section 3.3: the objective is a weighted squared loss with weights h_i and labels -g_i/h_i
rng = np.random.default_rng(3); g, h, f = rng.normal(size=5), rng.uniform(0.1, 1, 5), rng.normal(size=5)
assert np.allclose(g * f + 0.5 * h * f**2, 0.5 * h * (f + g / h) ** 2 - g**2 / (2 * h))
```

The last check is worth a note: the paper's §3.3 writes the labels as $g_i/h_i$, but completing the square gives $-g_i/h_i$. The sign doesn't affect the sketch, which only uses the weights $h_i$.

### 9.3 Finding splits at scale

**Exact greedy** (Algorithm 1) sorts every feature at every node and scans all thresholds with running sums of $g$ and $h$: your Exercise 9. **Approximate** split finding (Algorithm 2) proposes candidate thresholds from quantiles of each feature and scans only those. XGBoost picks the quantiles with a *weighted quantile sketch* (§3.3) that weights each point by $h_i$, since that is the weight it carries in the objective. LightGBM and scikit-learn's `HistGradientBoostingRegressor` go further: they bin each feature into at most 255 buckets once, up front, and build histograms of $(G, H)$ per bucket, so a split scan costs $O(\text{bins})$, not $O(n)$. That is why histogram boosting is the default everywhere now.

**Missing values** (Algorithm 3, §3.4): at each split, the rows where the feature is missing are sent all left or all right, whichever gains more, and that *default direction* is stored in the node. Missingness itself becomes a signal. This week's code reading shows scikit-learn doing the same thing with two scans.

## 10. Double descent

### 10.1 The picture

The classical U-curve says test error falls and then rises as capacity grows past the sweet spot. Belkin, Hsu, Ma and Mandal (2019) showed the curve keeps going: past the *interpolation threshold*, where the model first fits the training data exactly, test error peaks and then falls again, often below the bottom of the U. Their cleanest example is random-features regression: fix $N$ random features $\phi_k(x)$ (random Fourier or random ReLU), fit only the output weights $a$, and take the minimum-norm least-squares solution $a = \Phi^+ y$.

### 10.2 Why the peak sits at N = n

For $N < n$ the fit is ordinary least squares. For $N > n$ there are infinitely many interpolants, and the pseudo-inverse picks the one with the smallest $\lVert a\rVert$ (which is also where gradient descent from zero converges). At $N = n$, $\Phi$ is square, and a random square matrix almost always has a tiny smallest singular value $s_{\min}$. The solution $a = \Phi^{-1}y$ contains $u^\top y / s_{\min}$ along the worst direction, so the noise in $y$ gets multiplied by a huge factor and the coefficients blow up. Past the threshold, extra features give the pseudo-inverse more directions to choose from, $s_{\min}$ grows, $\lVert a\rVert$ falls, and the fitted function gets smoother. In Exercise 8's setup ($n = 100$), the coefficient norm goes from 9 at $N = 60$ to 62 at $N = 100$ and back to 1.9 at $N = 3{,}000$, and test MSE goes from 0.35 to 4.8 and back to 0.29. A well-tuned ridge penalty removes the peak entirely; the min-norm solution is ridge with $\lambda \to 0$.

```python
import numpy as np
rng = np.random.default_rng(4)
n, d = 100, 8
X = rng.normal(size=(n, d)) / np.sqrt(d)
V = rng.normal(size=(1000, d)); V /= np.linalg.norm(V, axis=1, keepdims=True)
smin = {N: np.linalg.svd(np.maximum(X @ V[:N].T, 0), compute_uv=False).min() for N in (50, 100, 200, 1000)}
assert smin[100] < 0.2 * min(smin[50], smin[200]) and smin[1000] > smin[200]
Phi, y = np.maximum(X @ V.T, 0), rng.normal(size=n)
a = np.linalg.pinv(Phi) @ y
assert np.allclose(Phi @ a, y) and np.allclose(a, Phi.T @ np.linalg.solve(Phi @ Phi.T, y))   # a lies in the row space
```

The paper finds the same shape for fully connected networks (with $N$ counted in parameters, the threshold sits at $n \cdot K$ for $K$ classes) and for random forests and boosting as the number of leaves and trees grows (§3). In 2026, Kanoh showed it also appears in gradient-boosted trees as you vary the number of split candidates per feature (see 🆕).

## 11. Common mistakes

- **Preprocessing outside the CV loop** (D1). Symptom: CV scores that are too good to be true, especially with many features. Fix: one `Pipeline`, fit inside each fold.
- **Stale gradients in boosting** (D2). Symptom: training loss falls for about $1/\eta$ rounds, then rises. Fix: recompute the residual at the current $F$ every round.
- **Target encoding in sample.** Symptom: the encoded column dominates training, and the test score is much worse than the training score. Fix: out-of-fold encoding.
- **Unscaled features for SVMs, k-means and kernels.** Distances are dominated by the feature with the largest units. Trees don't care; everything distance-based does.
- **`exp` then normalize in EM.** Symptom: `nan` responsibilities as soon as a point is far from all components. Fix: log-sum-exp.
- **Comparing CV scores within their noise.** Re-run with a different fold shuffle before you believe a 0.001 difference.
- **Forgetting the target transform.** Train on $\log(\text{price})$, then submit $\exp(\hat y)$, not $\hat y$. The build's `evaluate.py` checks for it.
- **Tuning on the test set.** Every look at the test score is a little bit of training on it.

## 12. How this is used in practice in 2026

- **Gradient-boosted trees are still the default for tables.** XGBoost (the 3.4 line, released in August 2026, is current in December), LightGBM, CatBoost and scikit-learn's histogram boosting all implement §9, with histogram split finding, native categorical splits and learned missing-value directions. XGBoost 3.3 turned categorical support on by default.
- **Tabular foundation models are the challenger.** Models pretrained on millions of synthetic tables (TabPFN-3.5 from Prior Labs, Amazon's Mitra-v2) predict a new table in one forward pass with no tuning, and their 2026 technical reports claim state-of-the-art results on the TabArena benchmark of small and medium tables. AutoGluon 1.6's `extreme` preset ensembles other foundation models of this kind (TabICLv2, TabDPT-Turbo, Nori) with a LightGBM. The practical recipe in 2026 is to try both, under the same honest CV.
- **Kernels live on in other forms.** Few teams train kernel SVMs at scale, but the kernel view explains random features, the neural tangent kernel, and attention, which is a normalized kernel smoother over the tokens.
- **k-means is infrastructure.** Vector databases build their IVF indexes and product quantizers with k-means, and k-means++ seeding is the default everywhere.
- **Double descent is why overparameterization isn't scary.** Modern networks sit far past the interpolation threshold, where more parameters and implicit regularization make test error go down.

## Answers

<a id="gate-answers"></a>
<details>
<summary>✅ Gate answers (try first, then open)</summary>

1. **Bias–variance.** $\mathbb{E}(y - \hat f(x))^2 = \sigma^2 + (f - \mathbb{E}\hat f)^2 + \operatorname{Var}\hat f$, because the cross terms have zero mean (§2.1). A bigger random forest averages more decorrelated trees, which lowers the variance term $\rho\sigma^2 + (1-\rho)\sigma^2/B$ and leaves the bias of the deep trees alone. Boosting adds small, high-bias trees that each fix the remaining error, so it mainly lowers bias, and too many rounds raise variance.
2. **SVM dual.** $\max_\alpha \sum\alpha_i - \tfrac12\sum_{ij}\alpha_i\alpha_jy_iy_jK_{ij}$ subject to $0 \le \alpha_i \le C$ and $\sum\alpha_iy_i = 0$. KKT: $\alpha_i = 0 \Rightarrow y_if(x_i) \ge 1$; $0 < \alpha_i < C \Rightarrow y_if(x_i) = 1$; $\alpha_i = C \Rightarrow y_if(x_i) \le 1$. Only the support vectors ($\alpha_i > 0$) appear in $f(x) = \sum\alpha_iy_ik(x_i, x) + b$. The data enters the dual only through dot products $x_i^\top x_j$, so any positive semidefinite kernel can replace them (§4.2).
3. **XGBoost.** Expand the loss to second order, group by leaf, and minimize each parabola $G_jw_j + \tfrac12(H_j + \lambda)w_j^2$: $w_j^* = -G_j/(H_j + \lambda)$ and the structure score is $-\tfrac12\sum_j G_j^2/(H_j + \lambda) + \gamma T$. The gain of a split is the drop in that score, eq. 7. $\lambda$ shrinks leaf weights toward zero, most for leaves with small $H$; $\gamma$ is a fixed cost per leaf that prunes splits whose gain doesn't cover it (§9.2).
4. **EM.** The E-step makes the Jensen lower bound tight at $\theta_t$; the M-step raises the bound; the likelihood is always above the bound, so $\ell(\theta_{t+1}) \ge \text{ELBO}(q_t, \theta_{t+1}) \ge \ell(\theta_t)$ (§7.2). Computing $\pi_k\mathcal N(x\mid\mu_k, \Sigma_k)$ with `exp` underflows to 0 for every component when $x$ is far from all of them, and $0/0$ gives `nan`; normalize in log space with log-sum-exp (§7.4).
5. **Leakage.** (a) Feature selection, scaling or imputation fit on all the data: put them in the `Pipeline`, so each fold refits them. (b) Target encoding computed on the rows being scored: encode out of fold, inside the pipeline (`TargetEncoder` cross-fits in `fit_transform`). (c) Hyperparameters chosen by the same CV score you report: use nested CV or a final holdout. Group and time leakage need the right splitter (`GroupKFold`, `TimeSeriesSplit`), not a pipeline (§8.2).
6. **Double descent.** At $N = n$ the feature matrix is square, its smallest singular value is close to zero, and the only interpolant has a huge norm that amplifies the label noise. Past $N = n$, the minimum-norm solution picks, among infinitely many interpolants, the smallest one; it shrinks as $N$ grows, so the function gets smoother and test error falls again (§10.2).

</details>

<a id="code-reading-answers"></a>
<details>
<summary>🔍 Code-reading answers (scikit-learn 1.9.1, <code>_hist_gradient_boosting/splitting.pyx</code>)</summary>

1. **Eqs. 5, 6, 7, and a factor of two.** `compute_node_value` (line 1172) is eq. 5: `-sum_gradient / (sum_hessian + l2_regularization + 1e-15)`, then clipped to the monotonic bounds. `_loss_from_value` (line 1138) returns `sum_gradient * value`, which for an unclipped value is $G \cdot (-G/(H + \lambda)) = -G^2/(H + \lambda)$: eq. 6 for one leaf, *without* the $\tfrac12$. `_split_gain` (line 1089) returns loss(parent) − loss(left) − loss(right) $= G_L^2/(H_L + \lambda) + G_R^2/(H_R + \lambda) - G^2/(H + \lambda)$, which is **twice** eq. 7, without $\gamma$. The role of $\gamma$ is played by `min_gain_to_split` (the check `gain > self.min_gain_to_split` at line 709), so `min_gain_to_split` $= 2\gamma$ in the paper's units. Computing the gain from the clipped values also makes monotonic constraints and `min_gain_to_split` interact correctly (the comment at line 1132 and the `value` docstring at lines 452–461).
2. **The `1e-15`.** With `l2_regularization=0` (the default) and a node whose hessians sum to zero, eq. 5 would divide by zero. That happens with log loss when every sample in a node is predicted with probability that rounds to exactly 0 or 1, so $h = p(1-p) = 0$. The epsilon turns `nan` or `inf` into a large finite value, and the `min_hessian_to_split` check (default 1e-3) keeps such nodes from being split further.
3. **`sum_hessian_left += hist.count`** (line 679). For losses with a constant hessian (squared error, where $h = 1$), scikit-learn stores a single hessian of 1 instead of one per sample (`hessians.shape[0] == 1` in `grower.py`), so a hessian sum is just a count. It saves memory and a pass over the data, and it is exactly XGBoost's reduction to Friedman's boosting: with $h = 1$, $H$ is the number of points in the node.
4. **Missing values = Algorithm 3.** Missing values sit in their own last bin. `_find_best_bin_to_split_left_to_right` never adds that bin to the left sums, so it scores every threshold with missing values going right, and it sets `missing_go_to_left = False` (line 721). If the feature had any missing values in the training data, `find_node_split` also calls `_find_best_bin_to_split_right_to_left` (line 570), which starts with the missing bin on the left. It replaces the stored split only if its gain is strictly larger, then sets `missing_go_to_left = True` (line 837). The paper does the same with two sorted scans. If a feature had no missing values at fit time, `grower.py` sends future missing values to the child with more training samples.
5. **`continue` versus `break`** (lines 689–699). The scan goes left to right, so the left child only grows. If the left child is too small (`n_samples_left < min_samples_leaf`, or its hessian sum is below `min_hessian_to_split`), a later bin may fix it: `continue`. If the right child is too small, it only gets smaller from here on: `break`. The hessian version relies on hessians being nonnegative, which holds because the losses are convex. The right-to-left scan mirrors both tests.

</details>
