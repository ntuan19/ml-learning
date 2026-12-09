# Exam 1 · Answer key and grading rubric

Worked answers for [Part A](../../../exams/e1/exam.md#part-a--written-100-points-95-minutes), a rubric for each question, the constraint checks for Part B, and retake variants. Every number below was computed and checked in Python (NumPy, SciPy, PyTorch, scikit-learn).

**How to grade Part A.** Grade each part against its rubric line. Give the points for a step when it is present and correct, even if a later step goes wrong; deduct once for an arithmetic slip and carry the wrong value forward (no double penalty). A bare final answer without the derivation it asks for earns at most half the points. Numeric answers within rounding of the key are correct. Pass: at least 80/100.

| Q | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 | A11 | A12 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Points | 9 | 8 | 9 | 9 | 8 | 9 | 9 | 9 | 8 | 8 | 8 | 6 | 100 |

---

## A1 · Least squares and gradient descent (9)

**(a)** $X^\top X = \begin{pmatrix}4 & 6\\ 6 & 14\end{pmatrix}$ and $X^\top y = (8, 17)$. The determinant is $56 - 36 = 20$, so

$$\hat w = \tfrac{1}{20}\begin{pmatrix}14 & -6\\ -6 & 4\end{pmatrix}\begin{pmatrix}8\\ 17\end{pmatrix} = \tfrac{1}{20}(10, 20) = (0.5,\ 1).$$

The fit is $(0.5, 1.5, 2.5, 3.5)$, so $r = (0.5, -0.5, -0.5, 0.5)$. Check: $\mathbf 1^\top r = 0$ and $x^\top r = 0 - 0.5 - 1 + 1.5 = 0$. Geometrically, $X^\top r = 0$ says the residual is perpendicular to the column space, so $X\hat w$ is the orthogonal projection of $y$ onto $\mathrm{span}(\mathbf 1, x)$: the residuals have mean zero and no linear trend in $x$ left.

*Rubric (3):* 1 for $X^\top X$ and $X^\top y$; 1 for $\hat w$; 0.5 for $r$ and both checks; 0.5 for the projection sentence.

**(b)** $H = \frac2nX^\top X = \begin{pmatrix}2 & 3\\ 3 & 7\end{pmatrix}$. Its eigenvalues solve $\lambda^2 - 9\lambda + 5 = 0$: $\lambda = (9 \pm \sqrt{61})/2 = 8.405$ and $0.5949$, so $\kappa = 14.13$. The error obeys $e_{t+1} = (I - \eta H)e_t$, so gradient descent converges from every start exactly when $|1 - \eta\lambda_i| < 1$ for all $i$: $0 < \eta < 2/L = 0.2380$. With $\eta = 1/L$ the slowest component is multiplied by $1 - \mu/L = 1 - 1/\kappa = 0.92922$ per step, so

$$k = \left\lceil \frac{\ln 10^6}{-\ln 0.92922}\right\rceil = \lceil 13.816/0.07341\rceil = \lceil 188.2\rceil = 189.$$

*Rubric (3):* 1 for $H$, its eigenvalues and $\kappa$; 1 for $\eta < 2/L$ with the reason; 1 for $k$. Accept $\kappa\ln 10^6 \approx 195$ if the approximation is stated.

**(c)** With $x_c = (-1.5, -0.5, 0.5, 1.5)$: $X^\top X = \mathrm{diag}(4, 5)$, $H = \mathrm{diag}(2, 2.5)$ and $\kappa = 1.25$. With $\eta = 1/L = 0.4$ the two components are multiplied by $0.2$ and $0$, so $k = \lceil 13.816/1.609\rceil = 9$ ($0.2^9 = 5.1\times10^{-7}$). Centering helps because the uncentered columns $\mathbf 1$ and $x$ (mean 1.5) are strongly correlated: the off-diagonal 3 tilts and stretches the bowl into a narrow valley. Centered, $\mathbf 1 \perp x_c$, $H$ is diagonal and nearly round.

*Rubric (2):* 1 for the numbers; 1 for the explanation (correlated columns, off-diagonal of $H$).

**(d)** $\kappa(X^\top X) = \kappa(X)^2 = 10^{16} \approx 1/\epsilon_\text{mach}$, so the error bound $\kappa^2\epsilon \approx 1$: in the worst case no digit is correct (and the explicit inverse adds error on top). Use `np.linalg.lstsq` (SVD) or QR with back substitution: their bound is $\kappa\epsilon \approx 10^{-8}$, about 8 correct digits.

*Rubric (1):* 0.5 for "about 0 digits, because $\kappa^2$"; 0.5 for `lstsq` or QR.

## A2 · Two backward passes (8)

**(a)** Let $s = \lVert x\rVert$, so $ds = x^\top dx/s = u^\top dx$. Then

$$du = \frac{dx}{s} - \frac{x\,ds}{s^2} = \frac{(I - uu^\top)\,dx}{s}, \qquad \frac{\partial u}{\partial x} = \frac{I - uu^\top}{\lVert x\rVert},$$

a symmetric matrix, so the VJP is $\bar x = J^\top\bar u = \big(\bar u - u\,(u^\top\bar u)\big)/\lVert x\rVert$. Then $x^\top\bar x = \big(x^\top\bar u - (x^\top u)(u^\top\bar u)\big)/\lVert x\rVert = (x^\top\bar u - \lVert x\rVert u^\top\bar u)/\lVert x\rVert = 0$, because $x = \lVert x\rVert u$. It had to be: $u(cx) = u(x)$ for every $c > 0$, so no loss computed from $u$ can change along the direction $x$ (the same scale invariance as batch norm in A10). Numerically, $u = (0.6, 0.8)$, $u^\top\bar u = 0.6$, and $\bar x = \big((1, 0) - 0.6\,(0.6, 0.8)\big)/5 = (0.64, -0.48)/5 = (0.128, -0.096)$; check $3(0.128) + 4(-0.096) = 0$.

*Rubric (4):* 1 for the differential and $J$; 1 for the VJP; 1 for $x^\top\bar x = 0$ with the scale-invariance reason; 1 for the numbers.

**(b)** The batch shapes $(8, 1)$ and $(4,)$ broadcast to $(8, 4)$, and $(5, 3) @ (3, 2)$ gives $(5, 2)$, so `C.shape == (8, 4, 5, 2)`.

```python
dA = (G @ B.swapaxes(-1, -2)).sum(axis=1, keepdims=True)   # (8, 4, 5, 3) -> (8, 1, 5, 3)
dB = (A.swapaxes(-1, -2) @ G).sum(axis=0)                   # (8, 4, 3, 2) -> (4, 3, 2)
```

Broadcasting uses `A` four times (once per entry of the size-4 batch axis) and `B` eight times. By the multivariate chain rule a value used several times gets the **sum** of the gradients of its uses, so you sum over every axis that broadcasting created or stretched ("unbroadcast").

*Rubric (4):* 1 for the shape of `C`; 1 for `dA` (with `keepdims` or a reshape); 1 for `dB`; 1 for the sum-over-uses explanation. Any equivalent `einsum`, `transpose` or `np.matmul` form earns full points.

## A3 · Waiting times: MLE, Fisher information, MAP (9)

**(a)** $\ell(\lambda) = n\log\lambda - \lambda S$ with $S = \sum x_i$. $\ell'(\lambda) = n/\lambda - S = 0$ gives $\hat\lambda = n/S = 20/50 = 0.4$ per second. The observed information is $-\ell''(\hat\lambda) = n/\hat\lambda^2 = 125$, so $\mathrm{SE} = 1/\sqrt{125} = \hat\lambda/\sqrt n = 0.0894$, and the 95% Wald interval is $0.4 \pm 1.96 \times 0.0894 = [0.225, 0.575]$.

*Rubric (2):* 1 for the MLE derivation; 1 for the information, SE and interval.

**(b)** With $g(\lambda) = 1/\lambda$ and $g'(\lambda) = -1/\lambda^2$: $\mathrm{SE}(1/\hat\lambda) \approx |g'(\hat\lambda)|\,\mathrm{SE}(\hat\lambda) = 6.25 \times 0.0894 = 0.559$ seconds. (That is $\bar x/\sqrt n = 2.5/\sqrt{20}$, as it must be: $\bar x$ is the MLE of the mean.)

*Rubric (2):* 1 for the delta method; 1 for the number.

**(c)** $\mathbb E[\hat\lambda] = n\,\mathbb E[1/S] = \frac{n}{n-1}\lambda = \frac{20}{19}\lambda$: biased upward by 5.3% (Jensen: $1/S$ is convex). $\tilde\lambda = (n-1)/S = 19/50 = 0.38$ is unbiased. The MLE is still consistent; the bias is $O(1/n)$.

*Rubric (2):* 1 for the bias; 1 for the unbiased estimator.

**(d)** $p(\lambda\mid x) \propto \lambda^n e^{-\lambda S}\cdot\lambda^{a-1}e^{-b\lambda} = \lambda^{a+n-1}e^{-(b+S)\lambda}$: the posterior is $\mathrm{Gamma}(a + n, b + S) = \mathrm{Gamma}(22, 60)$. Its mode is $(a + n - 1)/(b + S) = 21/60 = 0.35$ (the MAP) and its mean $(a + n)/(b + S) = 22/60 = 0.367$. Matching $\lambda^{a-1}e^{-b\lambda}$ with the likelihood's form $\lambda^n e^{-\lambda S}$, the prior acts like $a - 1 = 1$ imaginary gap of total length $b = 10$ seconds for the MAP (and like $a = 2$ gaps for the posterior mean). The MAP lies between the prior mode $0.1$ and the MLE $0.4$, close to the MLE because the data hold 20 gaps.

*Rubric (3):* 1 for the posterior and its derivation; 1 for MAP and mean; 1 for the pseudo-observations.

## A4 · Logistic regression by Newton's method (9)

**(a)** At $w = 0$: $p_i = \sigma(0) = \tfrac12$ and $S = \mathrm{diag}(p_i(1-p_i)) = \tfrac14 I$. The gradient is $g = X^\top(p - y) = -X^\top(y - \tfrac12)$ and the Hessian $H = X^\top SX = \tfrac14X^\top X$. Newton's step is

$$w_1 = -H^{-1}g = 4\,(X^\top X)^{-1}X^\top(y - \tfrac12),$$

the least-squares solution for the target $4(y - \tfrac12)$ (IRLS's working response $Xw + S^{-1}(y - p)$ at $w = 0$). Here $X^\top X = \mathrm{diag}(4, 2)$ and $X^\top(y - \tfrac12) = (0, 1)$, so $w_1 = (0, 2)$.

*Rubric (3):* 1 for $g$ and $H$ at 0; 1 for the identity; 1 for $(0, 2)$.

**(b)** $\partial L/\partial w_1 = \sum_i x_i(p_i - y_i) = -p_1 + (p_4 - 1) = -\sigma(w_0 - w_1) - \sigma(-w_0 - w_1) < 0$ for every finite $(w_0, w_1)$. The gradient never vanishes, so there is no stationary point, and a convex differentiable function without a stationary point has no minimizer: no finite MLE. (This is quasi-complete separation: $x = -1$ always has $y = 0$ and $x = 1$ always $y = 1$; only the two points at $x = 0$ disagree.) The infimum $2\log 2 = 1.386$ is approached as $w_1 \to \infty$ with $w_0 = 0$. Newton's iterates keep $w_0 = 0$ and add about 1 to $w_1$ per step (2, 3.14, 4.18, 5.19, …) without converging. The outer points' weights $p(1-p)$ go to 0, the Hessian becomes nearly singular, and the reported SE of $w_1$ grows by a factor of about 1.65 per step (2.2, 3.5, 5.8, 9.5, …). Fixes (any two): an L2 penalty or Gaussian prior ($\lambda > 0$ makes the objective strictly convex and coercive, so the MAP is finite and unique), Firth's penalized likelihood, dropping or merging the separating feature, more data, or a one-sided profile-likelihood bound instead of a Wald interval.

*Rubric (3):* 1.5 for the proof (the sign of $\partial L/\partial w_1$ for all $w$, or equivalently: the two $x = 0$ terms are at least $2\log 2$ and the other two are positive, so $L > 2\log 2$ everywhere while $L(0, t) \to 2\log 2$, and the infimum is never attained); 1 for what Newton and the SEs do; 0.5 for two fixes.

**(c)** $\det H = 1600 - 1296 = 304$, so $[H^{-1}]_{11} = 40/304 = 0.1316$ and $\mathrm{SE}(w_1) = 0.363$. The buggy value is $1/\sqrt{40} = 0.158$. Their ratio is $\sqrt{40 \cdot 40/304} = 1/\sqrt{1 - \rho^2} = 2.29$ with $\rho = 36/40 = 0.9$. The features are strongly correlated, so the data can't separate their two effects: the diagonal of the inverse accounts for that, while the inverse of the diagonal pretends the other coefficient is known. The buggy intervals are 2.3 times too narrow and cover far less than 95%.

*Rubric (3):* 1 for the correct SE; 1 for the buggy value; 1 for the ratio and the correlation explanation.

## A5 · Running experiments (8)

**(a)** With $\bar p = (p_0 + p_1)/2$, $q = 1 - p$ and $\delta = p_1 - p_0$:

$$n = \left\lceil\frac{\big(z_{1-\alpha/2}\sqrt{2\bar p\bar q} + z_{1-\beta}\sqrt{p_0q_0 + p_1q_1}\big)^2}{\delta^2}\right\rceil.$$

First term: under $H_0$ both arms share the rate $\bar p$, the difference of the two observed rates has standard deviation $\sqrt{2\bar p\bar q/n}$, and the test rejects above $c = z_{1-\alpha/2}\sqrt{2\bar p\bar q/n}$. Second term: under $H_1$ the difference is $N\big(\delta, (p_0q_0 + p_1q_1)/n\big)$, and power $1 - \beta$ needs $\delta - c = z_{1-\beta}\sqrt{(p_0q_0 + p_1q_1)/n}$. Numbers: $\bar p = 0.21$, $\sqrt{2(0.21)(0.79)} = 0.57602$, $\sqrt{0.16 + 0.1716} = 0.57585$, so $n = (1.12900 + 0.48464)^2/0.0004 = 2.6038/0.0004 = 6{,}509.6$, which rounds up to **6,510 per arm**. For 21%, $\delta$ halves, so $n$ roughly quadruples: 25,583 per arm (3.93 times), because $n \propto 1/\delta^2$.

*Rubric (3):* 1 for the formula with both justifications; 1.5 for 6,510 (accept 6,505 to 6,515 from rounding); 0.5 for about 4 times as many, with $1/\delta^2$.

**(b)** Under $H_0$ each day adds an independent $N(0, 1)$ increment, so $S_k$ has variance $k$ and the z-statistic of the cumulative data is $Z_k = S_k/\sqrt k$ (the mean $S_k/k$ has standard deviation $1/\sqrt k$). $\mathrm{Cov}(Z_j, Z_k) = \mathrm{Cov}(S_j, S_k)/\sqrt{jk} = j/\sqrt{jk}$, so $\mathrm{corr}(Z_j, Z_k) = \sqrt{j/k}$. The rate is about **20%** (19% by simulation): the ten looks share most of their data, so they are far from ten independent tests and the 40% of independent tests overstates it, while each extra look still adds false positives. Valid fixes: test once at the planned horizon; Pocock's constant boundary ($|Z_k| > 2.56$ for 10 looks); O'Brien–Fleming; always-valid tests (mSPRT, confidence sequences).

*Rubric (2):* 1 for $Z_k$ and the correlation; 1 for "about 20%", why not 40%, and a fix.

**(c)** With $m = 10$ and $q = 0.10$ the thresholds $kq/m$ are $0.01, 0.02, \dots$. The sorted p-values pass at $k = 1, 2, 3$ ($0.003 \le 0.01$, $0.012 \le 0.02$, $0.021 \le 0.03$), fail at $k = 4$ ($0.041 > 0.04$), pass at $k = 5$ ($0.047 \le 0.05$) and fail from $k = 6$ on. The largest passing $k$ is 5, so BH rejects **the five smallest**, including 0.041 (step-up: a larger p-value that passes carries the ones below it). Bonferroni tests at $0.10/10 = 0.01$ and rejects **only 0.003**. The adjusted p-value of 0.041 is $\min_{j \ge 4} m\,p_{(j)}/j = \min(0.1025, 0.094, 0.2, \dots) = 0.094$. Insist on Bonferroni (FWER control) when a single false positive is costly: guardrail or safety metrics that block a launch, a few confirmatory primary metrics, regulatory or medical decisions. BH's FDR control fits screening many metrics, where a small share of false discoveries is acceptable.

*Rubric (3):* 1 for BH's five rejections with the step-up reasoning; 0.5 for Bonferroni's one; 1 for 0.094; 0.5 for when to use Bonferroni.

## A6 · A support vector machine by hand (9)

**(a)** The negative point is at distance 2 from the line $x^{(1)} = 2$ through both positives, so the widest street has its middle at $x^{(1)} = 1$: $w \propto (1, 0)$, and requiring $y_if(x_i) = 1$ at the support vectors gives $w = (1, 0)$, $b = -1$. KKT stationarity: $w = \sum_i\alpha_iy_ix_i = (2\alpha_1 + 2\alpha_2,\ 2\alpha_2 - \alpha_3) = (1, 0)$, and $\sum_i\alpha_iy_i = \alpha_1 + \alpha_2 - \alpha_3 = 0$. So $\alpha_3 = 2\alpha_2$, $\alpha_1 + \alpha_2 = \alpha_3$ and $2\alpha_3 = 1$: $\alpha = (\tfrac14, \tfrac14, \tfrac12)$, all $\ge 0$. All three margins equal 1 ($2 - 1$, $2 - 1$ and $-(0 - 1)$), so primal feasibility and complementary slackness hold. The KKT conditions are sufficient for this convex QP, so this is the optimum. Primal $\tfrac12\lVert w\rVert^2 = \tfrac12$; dual $\sum\alpha_i - \tfrac12\lVert\sum\alpha_iy_ix_i\rVert^2 = 1 - \tfrac12 = \tfrac12$: equal. The street is $2/\lVert w\rVert = 2$ wide.

*Rubric (3):* 1 for $(w, b)$; 1 for $\alpha$ from stationarity and $\sum\alpha_iy_i = 0$; 1 for checking feasibility, slackness and the equal objectives.

**(b)** $y_4f(x_4) = 3 - 1 = 2 > 1$. With $\alpha_4 = 0$ stationarity is unchanged, $x_4$ is feasible, and complementary slackness $\alpha_4(y_4f(x_4) - 1) = 0$ holds. Every KKT condition still holds, so the solution is unchanged: $x_4$ is not a support vector.

*Rubric (2):* 1 for the margin computation; 1 for the KKT argument.

**(c)** The soft margin adds the box $0 \le \alpha_i \le C$. For $w = (1, 0)$, stationarity forces the unique $\alpha_3 = \tfrac12 > C = 0.3$, so the hard-margin solution violates dual feasibility and is no longer optimal. With the guess $\alpha_3 = C = 0.3$: $\sum\alpha_iy_i = 0$ gives $\alpha_1 + \alpha_2 = 0.3$, so $w = (0.6,\ 2\alpha_2 - 0.3)$. Putting $x_1$ and $x_2$ on the margin, $2w_1 + b = 1$ and $2w_1 + 2w_2 + b = 1$, so $w_2 = 0$, $\alpha_2 = 0.15$, $\alpha_1 = 0.15$, $w = (0.6, 0)$ and $b = -0.2$. Check: $0 < \alpha_1, \alpha_2 = 0.15 < C$ with margins exactly 1 (free support vectors); $\alpha_3 = C$ with $y_3f(x_3) = 0.2 \le 1$ (slack $\xi_3 = 0.8$). Primal $\tfrac12(0.36) + 0.3(0.8) = 0.42$ equals the dual $0.6 - 0.18 = 0.42$. The street widens from 2 to $2/0.6 = 3.33$, and $x_3$ now sits inside it (margin 0.2): the SVM pays $C$ per unit of slack instead of keeping the street narrow.

*Rubric (3):* 1 for why the hard solution fails ($\alpha_3 = \tfrac12 > C$); 1 for $(w, b, \alpha)$; 1 for the KKT checks and the interpretation.

**(d)** No. A kernel must give a positive semidefinite Gram matrix on every finite set of points, and for the single point $x = 0$ the Gram matrix is $[k(0, 0)] = [-1]$. (Equivalently, $k(x, x) = \lVert\phi(x)\rVert^2 \ge 0$ fails.)

*Rubric (1):* 1 for the counterexample.

## A7 · Boosting by hand (9)

**(a)** $L(F) = \sum_i[\log(1 + e^F) - y_iF]$ has $L'(F) = n\sigma(F) - \sum_iy_i = 0$, so $\sigma(F_0) = \bar y = 0.75$ and $F_0 = \log\frac{0.75}{0.25} = \log 3 = 1.0986$. At $F_0$: $p = 0.75$, $g = p - y = (-0.25, -0.25, 0.75, -0.25)$ and $h = p(1 - p) = 0.1875$ for every point. $\sum_ig_i = L'(F_0) = 0$ because $F_0$ minimizes the loss over constants, so the root's $G = 0$.

*Rubric (2):* 1 for $F_0$; 1 for $g$, $h$ and the reason.

**(b)** Gain $= \tfrac12\big[G_L^2/(H_L + \lambda) + G_R^2/(H_R + \lambda) - G^2/(H + \lambda)\big] - \gamma$ with $G = 0$:

| Threshold | $G_L$, $H_L$ | $G_R$, $H_R$ | Gain |
|---|---|---|---|
| 1.5 | −0.25, 0.1875 | 0.25, 0.5625 | $\tfrac12(0.0526 + 0.0400) = 0.0463$ |
| 2.5 | −0.5, 0.375 | 0.5, 0.375 | $\tfrac12(0.1818 + 0.1818) = 0.1818 = 2/11$ |
| 3.5 | 0.25, 0.5625 | −0.25, 0.1875 | 0.0463 (mirror image of 1.5) |

The split at **2.5** wins, with leaf weights $w^* = -G/(H + \lambda)$: $w_L = 0.5/1.375 = +0.364$ (both points left are positive, so raise their margin) and $w_R = -0.364$. One step with these leaves lowers the mean log loss from 0.562 to 0.484.

*Rubric (4):* 1 for the gain formula; 2 for the three gains (the symmetry argument for 3.5 counts); 1 for the leaf weights with their signs.

**(c)** With `min_child_weight = 0.4` every candidate has a child with $H < 0.4$ (0.1875 at 1.5 and 3.5; 0.375 on both sides at 2.5), so no split is made: the root stays one leaf, with weight $-G/(H + \lambda) = 0$. With $\gamma = 0.2$ the best gain is $0.1818 - 0.2 < 0$, so again no split.

*Rubric (2):* 1 for each.

**(d)** $w^* = -G/(H + \lambda)$, and $H = 0.375$ is small here (two points, and $h = p(1-p) \le \tfrac14$), so $\lambda = 1$ dominates the denominator: $0.5/1.375$ instead of $0.5/0.375$. That is what you want: a Newton step computed from two points with little curvature is noisy, and $\lambda$ (a Gaussian prior on leaf values) shrinks it most exactly where the curvature estimate is least reliable.

*Rubric (1):* 1 for the small-$H$ explanation and why the shrinkage is desirable.

## A8 · Backprop, initialization and memory (9)

**(a)** Forward: $a = 1$, $b = e = 2.71828$, $c = e + 1 = 3.71828$, $d = \ln(e + 1) = 1.31326$, $L = d\,y = 1.31326$. Reverse, from $\bar L = 1$:

| Node | Adjoint | Value |
|---|---|---|
| $d$ | $\bar d = y\,\bar L$ | 1 |
| $y$ (via $L$) | $d\,\bar L$ | 1.31326 |
| $c$ | $\bar c = \bar d/c = 1/(e + 1)$ | 0.26894 |
| $b$ | $\bar b = \bar c$ | 0.26894 |
| $x$ (via $c$) | $\bar c$ | 0.26894 |
| $a$ | $\bar a = \bar b\,e^a = e/(e + 1)$ | 0.73106 |
| $x$ (via $a$) | $\bar a\,y$ | 0.73106 |
| $y$ (via $a$) | $\bar a\,x$ | 0.73106 |

$x$ is consumed by $a$ and $c$, and $y$ by $a$ and $L$, so their adjoints are sums: $\partial L/\partial x = 0.26894 + 0.73106 = 1$ (exactly $(1 + e)/(1 + e)$) and $\partial L/\partial y = 1.31326 + 0.73106 = 2.04432$. Check: $\partial L/\partial x = y(ye^{xy} + 1)/(e^{xy} + x) = (e + 1)/(e + 1) = 1$.

*Rubric (4):* 1 for the forward values; 1 for $\bar c$, $\bar b$, $\bar a$; 1 for identifying both sums; 1 for the two final values.

**(b)** (i) A scalar loss: reverse mode takes 1 pass (one VJP seeded with 1), forward mode $10^6$ (one JVP per input direction). (ii) A $1000 \times 3$ Jacobian: forward mode takes 3 JVPs, reverse mode 1,000 VJPs, so use forward mode. Reverse mode needs more memory: it must keep (or recompute) the forward pass's intermediates to evaluate local derivatives on the way back, while forward mode carries each tangent along with its value and can free everything behind it.

*Rubric (2):* 1 for the four counts; 1 for the memory reason.

**(c)** $\mathrm{Var}[y_l] = n\,\mathrm{Var}[w]\,\mathbb E[x^2]$ with $x = f(y_{l-1})$. For a zero-mean symmetric $y$, $\mathbb E[f(y)^2] = \tfrac12\mathbb E[y^2] + \tfrac12a^2\mathbb E[y^2] = \tfrac12(1 + a^2)\mathrm{Var}[y]$, so each layer multiplies the variance by $\tfrac12(1 + a^2)\,n\,\mathrm{Var}[w]$. It equals 1 for $\mathrm{std} = \sqrt{2/((1 + a^2)n)} = \sqrt{2/(1.01\,n)}$ (0.0622 for $n = 512$). PyTorch's default gives the factor $\tfrac12(1.01)/3 = 0.168$ per layer, and $0.168^{20} = 3.3\times10^{-16}$ over 20 layers ($2.0\times10^{-15}$ if you count 19 transitions): the signal, and with it the gradient, vanishes unless normalization layers rescue it.

*Rubric (2):* 1 for the derivation and the std; 1 for the default's factor and the 20-layer consequence.

**(d)** The peak is about $L/k + ck = 50/k + 2k$, minimized at $k = \sqrt{L/c} = 5$: 20 arrays instead of 100. The price is one extra forward pass, about 33% more compute per step (forward 1, backward 2).

*Rubric (1):* 0.5 for $k = 5$ and 20 vs 100; 0.5 for the compute cost.

## A9 · CNN arithmetic and batch norm (8)

**(a)** With $n_\text{out} = \lfloor(n + 2p - d(k - 1) - 1)/s\rfloor + 1$, $r_l = r_{l-1} + d(k - 1)j_{l-1}$ and $j_l = j_{l-1}s$:

| Layer | Size | Receptive field | Jump |
|---|---|---|---|
| L1 | $\lfloor 63/2\rfloor + 1 = 32$ | $1 + 4 = 5$ | 2 |
| L2 | $\lfloor 31/1\rfloor + 1 = 32$ | $5 + 2\cdot2\cdot2 = 13$ | 2 |
| L3 | 32 | 13 | 2 |
| L4 | $\lfloor 30/2\rfloor + 1 = 16$ | $13 + 1\cdot2 = 15$ | 4 |
| L5 | $\lfloor 15/2\rfloor + 1 = 8$ | $15 + 2\cdot4 = 23$ | 8 |

One L5 unit sees a 23 × 23 patch of the input, and neighboring L5 units are 8 pixels apart. (Backpropagating from one L5 output in PyTorch touches exactly 23 rows and 23 columns.)

*Rubric (3):* 1.5 for the five sizes (0.3 each); 1.5 for the receptive field and jump.

**(b)** L2 has $32 \cdot 9 = 288$ weights and $288 \cdot 32^2 = 294{,}912$ MACs. L3 has $64 \cdot 32 = 2{,}048$ weights and $2{,}048 \cdot 1{,}024 = 2{,}097{,}152$ MACs. Together: 2,336 weights and 2.39 M MACs. An ordinary dilated 3 × 3 conv from 32 to 64 channels has $64 \cdot 32 \cdot 9 = 18{,}432$ weights and 18.9 M MACs: 7.9 times more of both.

*Rubric (2):* 1 for the counts; 1 for the comparison.

**(c)** Write $\hat\sigma = \sqrt{\sigma^2 + \epsilon}$ and $\hat g_i = \partial L/\partial\hat x_i = \gamma g_i$. Each $x_i$ reaches the loss through $\hat x_i$, through $\mu$ and through $\sigma^2$:

$$\frac{\partial L}{\partial\sigma^2} = -\frac{1}{2\hat\sigma^3}\sum_j\hat g_j(x_j - \mu),\qquad \frac{\partial L}{\partial\mu} = -\frac{1}{\hat\sigma}\sum_j\hat g_j + \frac{\partial L}{\partial\sigma^2}\cdot\frac{-2}{m}\sum_j(x_j - \mu) = -\frac{1}{\hat\sigma}\sum_j\hat g_j,$$

$$\frac{\partial L}{\partial x_i} = \frac{\hat g_i}{\hat\sigma} + \frac{\partial L}{\partial\sigma^2}\cdot\frac{2(x_i - \mu)}{m} + \frac{1}{m}\frac{\partial L}{\partial\mu} = \frac{\gamma}{m\hat\sigma}\Big(m\,g_i - \sum_jg_j - \hat x_i\sum_jg_j\hat x_j\Big).$$

Summing over $i$ gives $\frac{\gamma}{m\hat\sigma}\big(m\sum g - m\sum g - \sum_i\hat x_i\sum_jg_j\hat x_j\big) = 0$, since $\sum_i\hat x_i = 0$. Reason: adding a constant to every $x_i$ changes no $\hat x_i$, so the gradient is orthogonal to the all-ones direction. Weighting by $\hat x_i$ gives $\frac{\gamma}{m\hat\sigma}\sum_jg_j\hat x_j\big(m - \sum_i\hat x_i^2\big)$, which is 0 when $\epsilon = 0$, because then $\sum_i\hat x_i^2 = m\sigma^2/(\sigma^2 + \epsilon) = m$. Reason: with $\epsilon = 0$, scaling the centered batch $x - \mu$ changes no $\hat x_i$, so the gradient is orthogonal to the direction $x - \mu \propto \hat x$. (With $\epsilon > 0$ the invariance, and the identity, hold only approximately.)

*Rubric (3):* 1.5 for the closed form (1 for the three-path structure, 0.5 for simplifying it); 0.75 for each property with its reason.

## A10 · Optimizers and normalization (8)

**(a)** With a constant $g$, $m_t = (1 - \beta_1)\sum_{i=1}^t\beta_1^{t-i}g = (1 - \beta_1^t)\,g$ and $v_t = (1 - \beta_2^t)\,g^2$. Bias correction gives $\hat m_t = g$ and $\hat v_t = g^2$, so every step is $-\alpha g/|g| = -\alpha\,\mathrm{sign}(g)$. Without it, $m_t/\sqrt{v_t} = r_t\,\mathrm{sign}(g)$ with $r_1 = 0.1/\sqrt{0.001} = 3.162$, $r_{10} = 0.6513/0.09978 = 6.528$ and $r_{100} = 1.0000/0.3085 = 3.241$. The ratio peaks near 6.6 at $t = 12$ and only slowly decays toward 1 ($r_{1000} = 1.26$), because $v$'s average has the longer memory ($\beta_2 > \beta_1$) and so stays biased low for longer. Without bias correction, the first few hundred steps are 3 to 6.5 times larger than intended, at the moment when $v$ is a poor estimate and the network is most fragile: a recipe for early divergence.

*Rubric (3):* 1 for the derivation; 1 for the three values; 1 for the interpretation.

**(b)** Differentiate $L(aW) = L(W)$ with respect to $a$ at $a = 1$: $\langle\nabla L(W), W\rangle = 0$. Differentiate it with respect to $W$: $a\,\nabla L(aW) = \nabla L(W)$, so $\nabla L(aW) = \nabla L(W)/a$. For SGD, $\lVert W - \eta\nabla L\rVert^2 = \lVert W\rVert^2 - 2\eta\langle\nabla L, W\rangle + \eta^2\lVert\nabla L\rVert^2 = \lVert W\rVert^2 + \eta^2\lVert\nabla L\rVert^2$: every step is orthogonal to $W$, so the norm grows (Pythagoras). Only the direction $W/\lVert W\rVert$ matters, and it turns by an angle of about $\eta\lVert\nabla L(W)\rVert/\lVert W\rVert$, which scales like $\eta/\lVert W\rVert^2$. As $\lVert W\rVert$ grows the effective learning rate decays on its own. Weight decay shrinks $\lVert W\rVert$ against that growth, so the decay strength sets an equilibrium norm and with it the effective learning rate: a hidden schedule (and too much decay makes the effective rate too high and training spiky).

*Rubric (3):* 1 for the two identities; 1 for the norm growth; 1 for the effective-learning-rate argument.

**(c)** PyTorch's AdamW multiplies $\theta$ by $1 - \texttt{lr}\cdot\texttt{weight\_decay}$ with $\texttt{lr} = \alpha\eta_t$, while the paper decays by $\eta_t\lambda\theta$. Matching $\alpha\eta_t\,\texttt{wd} = \eta_t\lambda$ gives $\texttt{wd} = \lambda/\alpha = 10^{-4}/10^{-3} = 0.1$. With Adam + L2 the term $\texttt{wd}\cdot\theta$ joins the gradient and is divided by $\sqrt{\hat v}$, so a weight whose gradients are typically of size $\sigma$ decays by about $\alpha\,\texttt{wd}\,\theta/\sigma$ per step: weights with large gradients are barely regularized. Decoupled decay shrinks every weight by the same factor.

*Rubric (2):* 1 for 0.1 with the matching argument; 1 for the L2 explanation.

## A11 · Debugging by reading (8)

Two points per bug: 1 for the location and the symptom, 1 for the fix.

1. **Lines 2–4: leakage.** The features are selected by their correlation with $y$ on every row, validation rows included, so the validation score is optimistic. On pure-noise labels this pipeline still reports about 80% validation accuracy (five 500 × 5,000 simulations with logistic regression gave 75–84%, against 47–55% when the selection uses the training rows only). Fix: split first, and compute `corr` from `X[tr]` and `y[tr]` (or inside each CV fold, in a pipeline).
2. **Lines 18–20: no `opt.zero_grad()`.** Gradients accumulate, so step $t$ uses the sum of all gradients so far. The loss falls for a few steps, then stalls, oscillates or diverges, and the gradient norm grows with the step count. Fix: `opt.zero_grad()` before `loss.backward()`.
3. **Line 21: the scheduler steps every batch, but `T_max` counts epochs.** `CosineAnnealingLR` is periodic with period $2T_\text{max}$ = 60 *batches*: the learning rate reaches 0 after 30 batches, is back at $10^{-3}$ after 60, and so on. The loss keeps jumping back up and training never anneals. Fix: call `sched.step()` once per epoch, after the inner loop (or set `T_max = EPOCHS * steps_per_epoch`).
4. **Lines 22–23: no `model.eval()`.** Validation runs in training mode: dropout drops 30% of the hidden units, and batch norm normalizes with the validation batch's own statistics (and folds validation data into its running averages). Validation accuracy comes out lower and noisier than it should, and it would change with the evaluation batch size. Fix: `model.eval()` before line 22 (line 14 switches back to training mode).

Not bugs: line 7 standardizes with training statistics only (correct), and printing the last batch's loss is noisy but not wrong. Award no points for those.

## A12 · Design trade-offs (6)

One point for the choice, one for the quantitative reason.

**(a)** Accumulate $X^\top X$ (2,000 × 2,000 = 4 M entries, 32 MB) and $X^\top y$ in one streaming pass, then solve by Cholesky. That costs $nd^2 = 2\times10^{15}$ FLOPs, parallelizes and updates incrementally each day, and with $\kappa(X) \approx 30$ squaring the condition number to 900 loses only about 3 of 16 digits. `lstsq` or QR on the full matrix needs $X$ in memory: $5\times10^8 \times 2{,}000 \times 8$ bytes = 8 TB. SGD needs many passes over 8 TB plus tuning, and only approximates an answer that one pass gives exactly.

**(b)** Histogram gradient-boosted trees. Exact kernel ridge needs the $n \times n$ kernel matrix (10¹² entries, 8 TB) and an $O(n^3) = 10^{18}$-FLOP solve, and an RBF distance on mixed categorical and missing values needs imputation, encoding and careful scaling. Histogram boosting costs about $O(nd)$ per tree after one binning pass, learns default directions for missing values, splits categoricals natively, and is the strong default for tabular data. (Kernel methods at this size need Nyström or random features.)

**(c)** Activation checkpointing recomputes the forward pass from saved checkpoints: the batch statistics and the gradients are exactly those of batch 256, at the cost of one extra forward pass (about +33% compute), with activation memory down from $O(L)$ to $O(\sqrt L)$. (A naive recomputation also updates batch norm's running averages a second time; that changes the inference statistics slightly, never the gradients.) Gradient accumulation costs no extra compute and halves activation memory, and with each micro-batch loss scaled by ½ it reproduces the mean gradient, but not with batch norm: statistics come from 128 samples instead of 256, so normalization and gradients differ, and the running averages update twice per step. Without batch norm (LayerNorm or GroupNorm) accumulation is exact up to rounding.

---

## Part B constraint checks

The tests measure correctness, stability and the memory bound. When you grade yourself, also read your code against these constraints, which the tests can't see. Each broken one costs **half that problem's points**, applied after the test score.

| Problem | Check by reading |
|---|---|
| B1 | One Cholesky factor and triangular solves; no `inv`, `det`, `pinv` or `solve` on $A$; no Python loop over points. |
| B2 | Hessian-vector products by double backward (`torch.autograd.grad` with `create_graph=True`, then `grad_outputs=v`); no full Hessian (`torch.autograd.functional.hessian`, `jacobian`, or a loop over unit vectors), no finite differences. |
| B3 | No Python loop over samples, features or components; the E-step in log space with two matrix products. |
| B4 | No `scipy.optimize`; vectorized over examples and classes. |
| B5 | NumPy only; a loop over chunks, never over rows (the memory bound itself is tested). |

The reference solutions are in [`exam.py`](exam.py), each key line commented.

---

## Retake variants

For the review-week retake: same questions, new numbers. Work them under the time guide, then check the final values below and grade with the rubric above.

- **A1'.** $x = (0, 1, 2, 4)$, $y = (1, 2, 2, 5)$. → $X^\top X = \begin{pmatrix}4 & 7\\ 7 & 21\end{pmatrix}$, $X^\top y = (10, 26)$, $\hat w = (0.8, 0.9714)$, $r = (0.2, 0.2286, -0.7429, 0.3143)$. $H = \begin{pmatrix}2 & 3.5\\ 3.5 & 10.5\end{pmatrix}$, eigenvalues 0.744 and 11.756, $\kappa = 15.79$, $2/L = 0.170$, $k = 212$. Centered ($\bar x = 1.75$): $H = \mathrm{diag}(2, 4.375)$, $\kappa = 2.19$, $k = 23$.
- **A2'.** $x = (1, 2, 2)$, $\bar u = (0, 1, 0)$ → $\bar x = (-2, 5, -4)/27$. `A.shape == (2, 1, 7, 4)`, `B.shape == (6, 4, 3)` → `C.shape == (2, 6, 7, 3)`; `dA` sums over axis 1 with `keepdims`, `dB` over axis 0.
- **A3'.** $n = 25$, $\sum x_i = 100$, prior $\mathrm{Gamma}(3, 20)$. → $\hat\lambda = 0.25$, information 400, SE 0.05, interval $[0.152, 0.348]$; SE of the mean 0.8; bias factor 25/24, unbiased $24/100 = 0.24$; posterior $\mathrm{Gamma}(28, 120)$, MAP 0.225, mean 0.233; the prior is worth 2 gaps totalling 20 seconds.
- **A4'.** $x = (-2, 0, 0, 2)$, $y = (0, 0, 1, 1)$; $H = \begin{pmatrix}50 & 40\\ 40 & 50\end{pmatrix}$. → First Newton step $(0, 1)$; quasi-separated again, so no finite MLE; SE 0.236 vs the buggy 0.141, ratio $1/\sqrt{1 - 0.8^2} = 1.67$.
- **A5'.** Detect 30% → 33% at $\alpha = 0.05$ with 90% power ($z_{0.90} = 1.2816$) → 5,037 per arm; 30% → 31.5% → 19,888. BH at $q = 0.05$ on (0.001, 0.009, 0.013, 0.026, 0.031, 0.044, 0.20, 0.38, 0.55, 0.91) → rejects 3; Bonferroni rejects 1; the adjusted p-value of 0.026 is 0.062.
- **A6'.** Positives $(2, -1)$ and $(2, 1)$, negative $(-2, 0)$. → Hard margin: $w = (0.5, 0)$, $b = 0$, $\alpha = (\tfrac1{16}, \tfrac1{16}, \tfrac18)$, width 4, objectives 0.125. Soft margin with $C = 0.1$: $\alpha = (0.05, 0.05, 0.1)$, $w = (0.4, 0)$, $b = 0.2$, $x_3$'s margin 0.6 (slack 0.4), width 5, objectives 0.12.
- **A7'.** $y = (0, 1, 1, 1)$ at $x = (1, 2, 3, 4)$. → $F_0 = \log 3$, $g = (0.75, -0.25, -0.25, -0.25)$, $h = 0.1875$. Gains with $\lambda = 1$: 0.4168 (1.5), 0.1818 (2.5), 0.0463 (3.5); the winner 1.5 has leaves $-0.632$ and $+0.48$. With `min_child_weight = 0.3` only 2.5 is valid, so it splits there; with $\gamma = 0.2$ it still splits at 1.5.
- **A8'.** $L = y\ln(e^{xy} + x)$ at $x = 2$, $y = 0.5$ → $L = 0.7757$, $\partial L/\partial x = 0.25$, $\partial L/\partial y = 2.1276$. Leaky slope $a = 0.2$: std $\sqrt{2/(1.04\,n)}$; PyTorch's default factor $1.04/6 = 0.173$, and $0.173^{16} = 6.6\times10^{-13}$ over 16 layers. Checkpointing 72 layers: $k = 6$, 24 arrays vs 144.
- **A9'.** $3 \times 96 \times 96$ input: conv 7 × 7, stride 2, padding 3, 3 → 24; depthwise 3 × 3, padding 1; pointwise 24 → 48; max-pool 3 × 3, stride 2, padding 1; conv 3 × 3, stride 2, padding 1, 48 → 96. → Sizes 48, 48, 48, 24, 12; receptive field 23, jump 8. Depthwise + pointwise: 1,368 weights and 3.15 M MACs, against 10,368 weights and 23.9 M MACs for a dense 3 × 3 (7.6 times).
- **A10'.** $\beta_1 = 0.95$, $\beta_2 = 0.99$ → $r_1 = 0.50$, $r_{10} = 1.30$, $r_{100} = 1.25$ (now the uncorrected first step is too small, then too large). A paper with $\alpha = 5\times10^{-4}$ and $\lambda = 5\times10^{-5}$ → `weight_decay = 0.1`.
- **A11 and A12** have no variants: redo Week 3's D1 (`debug_cv_leakage`) and Week 5's D1 and D2 (`debug_eval_mode`, `debug_lr_schedule`) from their buggy files, and write the three trade-offs again from memory with your own numbers.
