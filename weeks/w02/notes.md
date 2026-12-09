# Week 2 lecture notes · Probability, statistics, maximum likelihood

These notes are the lesson. Read them with a pen, and run every code block top to bottom in one session: each `assert` checks a claim from the text.

**Notation.** A data matrix $X \in \mathbb{R}^{n\times d}$ has one sample per row, $x_i^\top$. $p(x;\theta)$ is a density or mass function with parameter $\theta$, and $\ell(\theta) = \sum_i \log p(x_i;\theta)$ is the log-likelihood of $n$ independent samples. $\sigma(z) = 1/(1+e^{-z})$ is the sigmoid, $\Phi$ the standard normal CDF and $z_q = \Phi^{-1}(q)$ its quantile, so $z_{0.975} = 1.95996$. "log" is the natural log, and information is measured in nats.

## 0. Learning objectives

By the end you can:
1. Use Bayes' rule, the multivariate Gaussian and its Cholesky log-density, and explain why high-dimensional Gaussian samples live far from the mean.
2. Derive maximum-likelihood estimates (Bernoulli, Gaussian, Gamma), their Fisher information and Wald intervals, and say when those intervals lie.
3. Derive MAP estimates from conjugate priors, and recognize ridge regression and Laplace smoothing as MAP.
4. Derive the logistic-regression gradient and Hessian, Newton's method as reweighted least squares, and the logistic posterior of Gaussian discriminant analysis.
5. Run and size hypothesis tests (Welch's t, the two-proportion z-test), control error rates across many tests and many looks, and build bootstrap intervals.
6. Measure whether probabilities and intervals mean what they claim: calibration, ECE, and exact coverage.

## 1. Probability in one page, and Bayes' rule

A **random variable** is a number whose value depends on chance. Its **distribution** says how likely each value is: a mass function $p(x)$ for discrete values, a density for continuous ones (probability is the area under the density). Two rules generate everything else:

$$p(a, b) = p(a \mid b)\,p(b)\quad\text{(product rule)},\qquad p(a) = \sum_b p(a, b)\quad\text{(sum rule)}.$$

Write the product rule both ways and divide, and you get **Bayes' rule**:

$$p(h \mid d) = \frac{p(d \mid h)\,p(h)}{p(d)} = \frac{p(d \mid h)\,p(h)}{\sum_{h'} p(d \mid h')\,p(h')}.$$

The prior $p(h)$ is what you believed before the data; the likelihood $p(d\mid h)$ is how well each hypothesis predicts the data; the posterior is what you should believe after. **Analogy:** Bayes' rule is a filter. Start with a crowd of hypotheses in proportion to the prior; the data lets each one through with probability equal to its likelihood; the posterior is the share of each hypothesis among the survivors.

**Worked example (the medical-test paradox).** A disease has prevalence 1%. A test catches 90% of cases (sensitivity) and has a 9% false-positive rate. Out of 1,000 people, 10 are sick and 9 of them test positive; 990 are healthy and about 89 of them test positive. So a positive result means a $9/98 \approx 9.2\%$ chance of disease, not 90%. The trap of confusing $p(d\mid h)$ with $p(h\mid d)$ is the same one that makes people read a p-value as "the probability the null is true" (§7.1).

```python
import numpy as np
from scipy import stats

prev, sens, fpr = 0.01, 0.90, 0.09
post = sens * prev / (sens * prev + fpr * (1 - prev))
assert abs(post - 0.0917) < 1e-4                 # about 1 in 11, not 9 in 10
```

**Expectation** $\mathbb{E}[x] = \sum_x x\,p(x)$ is the long-run average; **variance** $\mathrm{Var}[x] = \mathbb{E}[(x - \mathbb{E}x)^2]$ is the average squared distance from it. For a vector, the covariance matrix $\Sigma = \mathbb{E}[(x - \mu)(x-\mu)^\top]$ holds every pairwise covariance (Week 1 §7 diagonalized it). Two facts carry most of this week. The **law of large numbers**: a sample mean converges to the true mean. The **central limit theorem**: the error of a sample mean of $n$ independent draws is approximately $N(0, \sigma^2/n)$, whatever the shape of the original distribution (as long as its variance $\sigma^2$ is finite), once $n$ is moderately large. Every standard error in these notes is a CLT in disguise.

## 2. The Gaussian, computed safely, and its shell

The multivariate Gaussian $N(\mu, \Sigma)$ in $d$ dimensions has log-density

$$\log N(x;\mu,\Sigma) = -\tfrac12\Big[d\log 2\pi + \log\det\Sigma + (x-\mu)^\top\Sigma^{-1}(x-\mu)\Big].$$

The last term is the squared **Mahalanobis distance**: distance measured in units of the spread in each direction. Never compute $\det\Sigma$ or $\Sigma^{-1}$ directly. Factor $\Sigma = LL^\top$ once (Cholesky, $L$ lower triangular with positive diagonal). Then

$$\log\det\Sigma = 2\sum_{j}\log L_{jj},\qquad (x-\mu)^\top\Sigma^{-1}(x-\mu) = \lVert u\rVert^2\ \text{ where } Lu = x - \mu,$$

and $u$ comes from one triangular solve, $O(d^2)$ per point. Why it matters: the determinant is a product of $d$ eigenvalues, so it overflows or underflows long before its log does. With $\Sigma = 0.1 I$ in $d = 400$ dimensions, $\det\Sigma = 10^{-400}$, which is 0.0 in float64, while $\log\det\Sigma = -921.0$ is perfectly ordinary. The Cholesky also doubles as a test: it fails if and only if $\Sigma$ is not positive definite, which is exactly when the density doesn't exist (Exercise 5 raises on it).

**Worked example.** $\Sigma = \begin{pmatrix}4&2\\2&3\end{pmatrix}$, $\mu = 0$, $x = (1, 1)$. Then $L = \begin{pmatrix}2&0\\1&\sqrt2\end{pmatrix}$, $\log\det\Sigma = 2(\log 2 + \log\sqrt 2) = \log 8$ (and indeed $\det\Sigma = 12 - 4 = 8$). Solving $Lu = x$ gives $u = (0.5, 0.5/\sqrt2)$, so $\lVert u\rVert^2 = 0.375$, which equals $x^\top\Sigma^{-1}x = \tfrac18(3 - 2 - 2 + 4)$. The log-density is $-\tfrac12(2\log 2\pi + \log 8 + 0.375) = -3.0651$.

```python
from scipy.linalg import cholesky, solve_triangular

S, x = np.array([[4.0, 2.0], [2.0, 3.0]]), np.array([1.0, 1.0])
L = cholesky(S, lower=True)
u = solve_triangular(L, x, lower=True)
lp = -0.5 * (2 * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + u @ u)
assert np.isclose(u @ u, 0.375) and np.isclose(lp, stats.multivariate_normal([0, 0], S).logpdf(x))
assert np.linalg.det(0.1 * np.eye(400)) == 0.0          # the determinant underflows ...
assert np.isclose(2 * np.log(np.diag(cholesky(0.1 * np.eye(400)))).sum(), 400 * np.log(0.1))  # ... its log doesn't
```

**The shell.** For $x \sim N(0, I_d)$, $\lVert x\rVert^2 = \sum_j x_j^2$ is a sum of $d$ independent terms with mean 1 and variance 2, so it is about $d \pm \sqrt{2d}$, and $\lVert x\rVert \approx \sqrt d \pm 1/\sqrt2$. In $d = 1000$ almost every sample sits at distance $31.6 \pm 0.7$ from the mean, which is the single most likely point. The density at a typical sample is $e^{-d/2} = e^{-500}$ times the density at the mean. Domingos makes this point in *Intuition Fails in High Dimensions* (paper guide): the mass of a high-dimensional Gaussian is in a thin shell, like an orange that is all peel. It is why "the most likely point" is a poor summary in high dimensions, why nearest-neighbor distances all look alike, and why LLM sampling ("typical" text) is not the same as greedy decoding ("most likely" text).

```python
rng = np.random.default_rng(0)
r = np.linalg.norm(rng.standard_normal((2000, 1000)), axis=1)
assert abs(r.mean() - np.sqrt(1000)) < 0.05 and abs(r.std() - 1 / np.sqrt(2)) < 0.05
assert r.min() > 28                           # no sample comes anywhere near the mean
```

## 3. Maximum likelihood

**Intuition.** Choose the parameter under which the data you actually saw would have been least surprising. **Analogy:** a detective picks the suspect whose story best explains the evidence.

$$\hat\theta_{\text{MLE}} = \arg\max_\theta \ell(\theta),\qquad \ell(\theta) = \sum_{i=1}^n \log p(x_i;\theta).$$

We maximize the log because a product of $n$ small numbers underflows, and a sum of logs has the same maximizer. Dividing by $n$, $\ell(\theta)/n \to \mathbb{E}_{x\sim p^*}[\log p(x;\theta)] = -H(p^*) - \mathrm{KL}(p^*\,\|\,p_\theta)$, so maximizing likelihood means minimizing the KL divergence from the true distribution to the model. That is why "cross-entropy loss" and "negative log-likelihood" are the same thing, from logistic regression to LLM pretraining.

### 3.1 Bernoulli and Gaussian

**Bernoulli.** $k$ successes in $n$ trials: $\ell(p) = k\log p + (n-k)\log(1-p)$. Setting $\ell'(p) = k/p - (n-k)/(1-p) = 0$ gives $\hat p = k/n$. With 7 heads in 10 flips, $\hat p = 0.7$.

**Gaussian.** $\ell(\mu, \sigma^2) = -\frac n2\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_i (x_i-\mu)^2$. The $\mu$-derivative gives $\hat\mu = \bar x$. The $\sigma^2$-derivative, $-\frac{n}{2\sigma^2} + \frac{1}{2\sigma^4}\sum_i(x_i - \mu)^2 = 0$, gives $\hat\sigma^2 = \frac1n\sum_i (x_i - \bar x)^2$. This divides by $n$, not $n - 1$: the MLE of the variance is biased low by the factor $(n-1)/n$, because $\bar x$ was fitted to the same data. The bias vanishes as $n$ grows, and the MLE is what GDA uses (Exercise 6 tests for $n$). For linear regression with Gaussian noise, maximizing $\ell$ over the weights is minimizing squared error: least squares *is* an MLE (CS229 notes §1.3, and 18.05 PS6).

### 3.2 When there is no formula

Most MLEs have no closed form, and you climb the log-likelihood numerically. If it is concave (true for every GLM with its canonical link, §5), any local maximum is global. Two things can still go wrong. The maximum can be at infinity: logistic regression on separable data (§5.3). Or it can be at the boundary of the parameter space: the MLE of a probability can be exactly 0, and MAP (§4) is the fix.

### 3.3 Fisher information, standard errors and Wald intervals

The **score** is the gradient of the log-likelihood of one observation, $s(\theta) = \nabla_\theta\log p(x;\theta)$. At the true parameter it has mean zero, and its covariance is the **Fisher information**

$$I(\theta) = \mathrm{Cov}[s(\theta)] = -\mathbb{E}\big[\nabla^2_\theta \log p(x;\theta)\big].$$

It measures how sharply the log-likelihood curves around the truth: a sharp peak pins the parameter down, a flat one doesn't. **Analogy:** information is the steepness of the walls of the valley you are trying to locate the bottom of. The central result (under smoothness conditions; CMU 36-705 Lecture 19 proves it) is **asymptotic normality**:

$$\sqrt n\,(\hat\theta - \theta) \xrightarrow{d} N\big(0,\ I(\theta)^{-1}\big),\qquad\text{so}\qquad \mathrm{Cov}(\hat\theta) \approx \big(nI(\hat\theta)\big)^{-1} \approx \big(-\nabla^2\ell(\hat\theta)\big)^{-1}.$$

The last matrix is the **observed information**, the Hessian of the negative log-likelihood at the MLE: the one your Newton solver already computes. The **Wald interval** for coordinate $j$ is

$$\hat\theta_j \pm z_{1-\alpha/2}\sqrt{\big[(-\nabla^2\ell(\hat\theta))^{-1}\big]_{jj}}.$$

**Bernoulli example.** $I(p) = 1/(p(1-p))$, so $\mathrm{SE}(\hat p) = \sqrt{\hat p(1-\hat p)/n}$. With 7 of 10, SE $= 0.145$ and the 95% Wald interval is $[0.416, 0.984]$. With 0 of 10 it is $[0, 0]$: an interval of width zero, a warning that the approximation behind Wald can fail badly (§9).

**Diagonal of the inverse, not inverse of the diagonal.** $[H^{-1}]_{jj} \ge 1/H_{jj}$, with equality only when parameter $j$ is uncorrelated with the others. For two standardized features with correlation $\rho$, $H = n\begin{pmatrix}1&\rho\\\rho&1\end{pmatrix}$ gives $[H^{-1}]_{11} = \frac{1}{n(1-\rho^2)}$ but $1/H_{11} = 1/n$. At $\rho = 0.95$ the variance ratio is $1/(1-\rho^2) = 10.3$, so `1 / sqrt(diag(H))` reports standard errors about 3.2 times too small. The data cannot tell two nearly identical features apart, and only the full inverse knows. That is debug drill D2.

```python
rho, n = 0.95, 1000
H = n * np.array([[1.0, rho], [rho, 1.0]])
right, wrong = np.sqrt(np.diag(np.linalg.inv(H))), 1 / np.sqrt(np.diag(H))
assert np.allclose(right / wrong, 1 / np.sqrt(1 - rho**2)) and 3.1 < (right / wrong)[0] < 3.3
p_hat, n10 = 0.7, 10
se = np.sqrt(p_hat * (1 - p_hat) / n10)
assert np.allclose([p_hat - 1.96 * se, p_hat + 1.96 * se], [0.416, 0.984], atol=1e-3)
```

**The delta method** turns an SE for $\hat\theta$ into one for $g(\hat\theta)$: $\mathrm{SE}(g(\hat\theta)) \approx |g'(\hat\theta)|\,\mathrm{SE}(\hat\theta)$. For an odds ratio $e^{w}$ that is $e^{\hat w}\,\mathrm{SE}(\hat w)$; in practice you exponentiate the endpoints of the interval for $w$, which respects positivity.

### 3.4 Derivation: the Gamma MLE by Newton on the profile score

The Gamma density with shape $k$ and scale $\theta$ is $p(x) = x^{k-1}e^{-x/\theta}/(\Gamma(k)\theta^k)$ for $x > 0$, mean $k\theta$. For $n$ samples,

$$\ell(k,\theta) = (k-1)\sum_i\log x_i - \frac{1}{\theta}\sum_i x_i - nk\log\theta - n\log\Gamma(k).$$

1. $\partial\ell/\partial\theta = \sum_i x_i/\theta^2 - nk/\theta = 0$ gives $\theta = \bar x/k$ for any $k$.
2. Substitute it to get the **profile log-likelihood** in $k$ alone, $\ell_p(k) = (k-1)\sum\log x_i - nk - nk\log(\bar x/k) - n\log\Gamma(k)$.
3. Differentiate, using $\frac{d}{dk}[-nk\log(\bar x/k)] = -n\log(\bar x/k) + n$ and $\psi = (\log\Gamma)'$, the digamma function:
$$\frac{\ell_p'(k)}{n} = \overline{\log x} - \log\bar x + \log k - \psi(k).$$
4. So the MLE solves $f(k) = \log k - \psi(k) - s = 0$ with $s = \log\bar x - \overline{\log x}$, which is positive by Jensen's inequality. $\log k - \psi(k)$ falls monotonically from $+\infty$ to 0, so the root is unique.
5. Newton: $k \leftarrow k - f(k)/f'(k)$ with $f'(k) = 1/k - \psi'(k)$, where $\psi'$ is the trigamma function. Minka's starting point $k_0 = \big(3 - s + \sqrt{(s-3)^2 + 24s}\big)/(12s)$ is within 1.5% of the root for every shape from 0.05 to 200, so Newton finishes in 2–4 steps.

The Fisher information per observation is $I(k,\theta) = \begin{pmatrix}\psi'(k) & 1/\theta\\ 1/\theta & k/\theta^2\end{pmatrix}$. The middle entries say $\hat k$ and $\hat\theta$ are strongly correlated: $\mathrm{corr} = -1/\sqrt{k\psi'(k)} = -0.90$ at $k = 2.5$. (A larger shape with a smaller scale gives nearly the same mean, so the data can't separate the two well.) Build part A has you verify this by simulation, and watch the diagonal-only mistake of §3.3 shrink the coverage of the "95%" interval for $k$ to about 60%.

```python
from scipy.special import digamma, polygamma
x = np.random.default_rng(1).gamma(2.5, 1.7, size=500)
s = np.log(x.mean()) - np.log(x).mean()
k = (3 - s + np.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
for it in range(1, 20):
    step = (np.log(k) - digamma(k) - s) / (1 / k - polygamma(1, k))
    k -= step
    if abs(step) < 1e-12 * k:
        break
a_ref, _, scale_ref = stats.gamma.fit(x, floc=0)
assert it <= 5 and np.isclose(k, a_ref, rtol=1e-6) and np.isclose(x.mean() / k, scale_ref, rtol=1e-6)
assert np.isclose(-1 / np.sqrt(2.5 * polygamma(1, 2.5)), -0.903, atol=1e-3)
```

## 4. MAP and conjugate priors

**Intuition.** MLE trusts the data completely. With three coin flips that all land heads, it says the coin can never land tails. A prior is what you knew before, and the **maximum a posteriori** (MAP) estimate balances the two:

$$\hat\theta_{\text{MAP}} = \arg\max_\theta\ \big[\ell(\theta) + \log p(\theta)\big].$$

**Analogy:** the prior is a set of imaginary observations you add to the real ones before you count.

A prior is **conjugate** to a likelihood when the posterior is in the same family, so updating is just adding counts. **Beta–Bernoulli:** with prior $\mathrm{Beta}(a, b) \propto p^{a-1}(1-p)^{b-1}$ and $k$ successes in $n$ trials, the posterior is $\mathrm{Beta}(a + k,\ b + n - k)$, with

$$\text{mode (MAP)} = \frac{k + a - 1}{n + a + b - 2},\qquad\text{mean} = \frac{k + a}{n + a + b}.$$

$\mathrm{Beta}(a,b)$ acts like $a - 1$ prior successes and $b - 1$ prior failures for the mode, and like $a$ and $b$ for the mean. With a $\mathrm{Beta}(2,2)$ prior and 9 heads in 10, the MLE is 0.9, the MAP is $10/12 = 0.833$ and the posterior mean is $11/14 = 0.786$. As $n$ grows, all three converge: the data outvotes any fixed prior.

**Ridge is MAP.** For weights with a Gaussian prior $w \sim N(0, \lambda^{-1}I)$, $-\log p(w) = \frac\lambda2\lVert w\rVert^2 + \text{const}$, so MAP logistic regression minimizes the NLL plus $\frac\lambda2\lVert w\rVert^2$: exactly the `lam` term in Exercise 8, and scikit-learn's `C = 1/λ` on the summed loss. Weight decay in every neural network is the same prior.

### 4.1 Normal–normal: shrinkage

With a $N(\mu_0, \tau^2)$ prior on a mean and $n$ observations of known variance $\sigma^2$, the posterior is normal with precision (inverse variance) $1/\tau^2 + n/\sigma^2$ and mean

$$\mu_{\text{post}} = \frac{\mu_0/\tau^2 + n\bar x/\sigma^2}{1/\tau^2 + n/\sigma^2},$$

a precision-weighted average of the prior mean and the sample mean. Precisions add; the estimate is pulled ("shrunk") toward the prior by an amount that falls as $n$ grows. 18.05 PS7 Problem 6 drills this, and the 🆕 forecast-information paper uses the same idea to combine an A/B test with an AI forecast.

### 4.2 Dirichlet priors and Laplace smoothing

For a categorical distribution over $V$ outcomes (words, tokens) with counts $N_1, \dots, N_V$ and $N = \sum_j N_j$, the MLE is $\hat\theta_j = N_j/N$. The conjugate prior is the Dirichlet, $\mathrm{Dir}(\theta;\alpha_1..\alpha_V) \propto \prod_j\theta_j^{\alpha_j - 1}$, and the posterior is $\mathrm{Dir}(\alpha_j + N_j)$. Maximizing $\sum_j (N_j + \alpha_j - 1)\log\theta_j$ subject to $\sum_j\theta_j = 1$ (a Lagrange multiplier) gives the mode $(N_j + \alpha_j - 1)/(N + \sum_j\alpha_j - V)$. With every $\alpha_j = \alpha + 1$:

$$\hat\theta_j^{\text{MAP}} = \frac{N_j + \alpha}{N + \alpha V},$$

which is also the posterior *mean* under $\mathrm{Dir}(\alpha)$. With $\alpha = 1$ this is **Laplace smoothing**. **Worked example:** counts $(5, 3, 0, 0)$ give the MLE $(0.625, 0.375, 0, 0)$. Laplace gives $(6, 4, 1, 1)/12 = (0.5, 0.333, 0.083, 0.083)$: a word never seen in training no longer gets probability zero, which in naive Bayes would veto the whole class (§6.2).

```python
counts, alpha = np.array([5, 3, 0, 0]), 1.0
lap = (counts + alpha) / (counts.sum() + alpha * len(counts))
assert np.allclose(lap, [0.5, 1 / 3, 1 / 12, 1 / 12])
a, b, k, n = 2, 2, 9, 10
assert np.allclose([k / n, (k + a - 1) / (n + a + b - 2), (k + a) / (n + a + b)], [0.9, 10 / 12, 11 / 14])
```

## 5. The exponential family and GLMs

Many distributions share one form (CS229 notes §3.1, MML §6.6):

$$p(y;\eta) = b(y)\exp\big(\eta^\top T(y) - a(\eta)\big).$$

$\eta$ is the natural parameter, $T(y)$ the sufficient statistic and $a(\eta)$ the log-partition function, which makes the density integrate to one. Its derivatives are the moments: $a'(\eta) = \mathbb{E}[T(y)]$ and $a''(\eta) = \mathrm{Var}[T(y)] \ge 0$, so $a$ is convex. **Bernoulli:** $p^y(1-p)^{1-y} = \exp\big(y\log\frac{p}{1-p} - \log\frac{1}{1-p}\big)$, so $\eta = \log\frac{p}{1-p}$ (the log-odds), $T(y) = y$ and $a(\eta) = \log(1 + e^\eta)$. Then $a'(\eta) = \sigma(\eta) = p$ and $a''(\eta) = \sigma(\eta)(1 - \sigma(\eta)) = p(1-p)$, the Bernoulli mean and variance. **Gaussian** with unit variance: $\eta = \mu$, $a = \eta^2/2$. **Poisson:** $\eta = \log\lambda$, $a = e^\eta$.

A **generalized linear model** sets $\eta = w^\top x$ and predicts $\mathbb{E}[y\mid x] = a'(w^\top x)$. Choose Bernoulli and you get logistic regression, Gaussian gives linear regression, categorical gives softmax regression. For every GLM with this canonical link, the NLL of one sample is $a(\eta) - y\eta$ (dropping $b$), whose gradient is $(a'(\eta) - y)\,x = (\text{prediction} - \text{target})\,x$ and whose Hessian is $a''(\eta)\,xx^\top \succeq 0$. So every such NLL is convex, and they all share one gradient formula. **Analogy:** the exponential family is a socket standard; any distribution with that plug works with the same training code.

### 5.1 The logistic model

$p(y = 1\mid x) = \sigma(w^\top x)$. The log-odds are linear in $x$: $\log\frac{p}{1-p} = w^\top x$, so a coefficient $w_j$ is the change in log-odds per unit of $x_j$, and $e^{w_j}$ multiplies the odds. On the Titanic (build part C), the coefficient of `male` is about $-2.57$: being male multiplied the odds of survival by $e^{-2.57} \approx 0.08$, holding class, age and fare fixed.

### 5.2 Derivation: the logistic NLL, its gradient and its Hessian

Write $z_i = x_i^\top w$ and $p_i = \sigma(z_i)$. The NLL of one sample is $-y_i\log p_i - (1 - y_i)\log(1 - p_i)$.

1. Use $\log\sigma(z) = -\log(1 + e^{-z})$ and $\log(1 - \sigma(z)) = \log\sigma(-z) = -\log(1 + e^{z})$.
2. Since $\log(1 + e^{-z}) = \log(1 + e^{z}) - z$, the NLL becomes $y_i(\log(1+e^{z_i}) - z_i) + (1-y_i)\log(1 + e^{z_i}) = \log(1 + e^{z_i}) - y_iz_i$.
3. Sum over samples and add the prior:
$$L(w) = \sum_{i=1}^n\Big[\mathrm{softplus}(z_i) - y_iz_i\Big] + \frac\lambda2\lVert w\rVert^2,\qquad \mathrm{softplus}(z) = \log(1 + e^z).$$
4. $\mathrm{softplus}'(z) = \sigma(z)$, and $\partial z_i/\partial w = x_i$, so $\nabla L = \sum_i (p_i - y_i)x_i + \lambda w = X^\top(p - y) + \lambda w$.
5. $\sigma'(z) = \sigma(z)(1-\sigma(z))$, so $\nabla^2L = \sum_i p_i(1-p_i)\,x_ix_i^\top + \lambda I = X^\top SX + \lambda I$ with $S = \mathrm{diag}(p_i(1 - p_i))$.

Shapes: $X$ is `(n, d)`, $p - y$ is `(n,)`, the gradient `(d,)` and the Hessian `(d, d)`. $X^\top SX$ is positive semidefinite (for any $v$, $v^\top X^\top SXv = \sum_i p_i(1-p_i)(x_i^\top v)^2 \ge 0$), so $L$ is convex.

Two implementation rules. **Compute softplus stably:** $\log(1 + e^{800})$ overflows to `inf`, while `np.logaddexp(0, z)` returns 800. Never compute $\log\sigma(z)$ as `np.log(expit(z))`, which is $\log 0 = -\infty$ at $z = -800$. **Use the sum, not the mean:** the mean NLL has the same minimizer, but its Hessian is $n$ times smaller, so standard errors computed from it come out $\sqrt n$ times too small (Exercise 8 tests for this).

```python
from scipy.special import expit
rng = np.random.default_rng(2)
X, y, w, lam = rng.standard_normal((40, 3)), (rng.random(40) < 0.5).astype(float), rng.standard_normal(3), 0.3
def nll(w):
    z = X @ w
    return np.sum(np.logaddexp(0, z) - y * z) + 0.5 * lam * w @ w
g = X.T @ (expit(X @ w) - y) + lam * w
eps = 1e-6
g_num = np.array([(nll(w + eps * e) - nll(w - eps * e)) / (2 * eps) for e in np.eye(3)])
assert np.allclose(g, g_num, atol=1e-6)
assert np.logaddexp(0, 800.0) == 800.0                 # softplus without overflow
```

### 5.3 Newton's method is iteratively reweighted least squares

Newton steps to the minimum of the local quadratic model (Week 1 §6.3): $w \leftarrow w - H^{-1}g$. Rearrange with $H = X^\top SX$ and $g = X^\top(p - y)$:

$$w_{\text{new}} = H^{-1}(Hw - g) = (X^\top SX)^{-1}X^\top S\,\zeta,\qquad \zeta = Xw + S^{-1}(y - p).$$

That is a **weighted least-squares** problem: regress the "working response" $\zeta$ on $X$ with weights $p_i(1 - p_i)$. Each step reweights (points the model is unsure about, $p_i \approx 0.5$, weigh most) and re-solves, hence the name **IRLS**. Near the optimum Newton converges quadratically: the number of correct digits roughly doubles per step, so 5–8 steps reach a gradient of $10^{-10}$ on the Titanic, where gradient descent would need thousands. And the Hessian you factor at the last step is the observed information of §3.3: the standard errors come for free.

**Separation.** If some $w$ puts every positive on one side of a hyperplane and every negative on the other, then scaling $w$ up drives every $p_i$ toward its label and the NLL toward 0, so no finite MLE exists. Newton then "converges" to huge weights with $p_i(1-p_i) \approx 0$, a near-singular Hessian and absurd standard errors. Check for it (Exercise 9 raises) and fix it with a prior (any $\lambda > 0$ makes the MAP finite), or with fewer features. With many features and few samples, separation is common, not exotic.

```python
from scipy.linalg import cho_factor, cho_solve
Xd = np.column_stack([np.ones(40), X])
wd = np.zeros(4)
p = expit(Xd @ wd); S = p * (1 - p)
newton = wd - cho_solve(cho_factor((Xd * S[:, None]).T @ Xd), Xd.T @ (p - y))
zeta = Xd @ wd + (y - p) / S
wls = np.linalg.lstsq(Xd * np.sqrt(S)[:, None], np.sqrt(S) * zeta, rcond=None)[0]
assert np.allclose(newton, wls)                        # one Newton step = one weighted least squares
```

## 6. Generative classifiers

A **discriminative** model learns $p(y\mid x)$ directly (logistic regression). A **generative** model learns how each class produces data, $p(x\mid y)$ and $p(y)$, and classifies with Bayes' rule. **Analogy:** the discriminative learner memorizes the border between two countries; the generative learner learns what each country looks like and decides by resemblance.

### 6.1 Derivation: Gaussian discriminant analysis gives a logistic posterior

GDA assumes $y \sim \mathrm{Bernoulli}(\phi)$ and $x\mid y = k \sim N(\mu_k, \Sigma)$, with one covariance shared by both classes. The MLE (CS229 notes §4.1.2) is $\hat\phi = \bar y$, $\hat\mu_k$ = the mean of the class-$k$ points, and $\hat\Sigma = \frac1n\sum_i(x_i - \hat\mu_{y_i})(x_i - \hat\mu_{y_i})^\top$, the pooled within-class covariance divided by $n$. Now the posterior log-odds:

$$\log\frac{p(y=1\mid x)}{p(y=0\mid x)} = \log N(x;\mu_1,\Sigma) - \log N(x;\mu_0,\Sigma) + \log\frac{\phi}{1-\phi}.$$

The normalizing constants are equal (same $\Sigma$) and cancel. Expand the two quadratics:

$$-\tfrac12(x-\mu_1)^\top\Sigma^{-1}(x-\mu_1) + \tfrac12(x-\mu_0)^\top\Sigma^{-1}(x-\mu_0) = (\mu_1-\mu_0)^\top\Sigma^{-1}x - \tfrac12\big(\mu_1^\top\Sigma^{-1}\mu_1 - \mu_0^\top\Sigma^{-1}\mu_0\big).$$

The $x^\top\Sigma^{-1}x$ terms cancel; that is where the shared covariance matters. So

$$p(y = 1\mid x) = \sigma(\theta^\top x + \theta_0),\qquad \theta = \Sigma^{-1}(\mu_1 - \mu_0),\qquad \theta_0 = -\tfrac12\big(\mu_1^\top\Sigma^{-1}\mu_1 - \mu_0^\top\Sigma^{-1}\mu_0\big) + \log\frac{\phi}{1-\phi}.$$

GDA's posterior has exactly the logistic form. The converse is false: many class-conditional distributions give a logistic posterior. So GDA makes the stronger assumption. When it is true, GDA is more data-efficient; when it is false (heavy tails, unequal covariances, binary features), logistic regression is more robust. With separate covariances per class, the quadratic terms don't cancel and you get quadratic discriminant analysis.

```python
mu0, mu1, Sig, phi = np.array([0.0, 1.0]), np.array([1.5, -0.5]), np.array([[1.0, 0.3], [0.3, 0.5]]), 0.3
Si = np.linalg.inv(Sig)
theta = Si @ (mu1 - mu0)
theta0 = -0.5 * (mu1 @ Si @ mu1 - mu0 @ Si @ mu0) + np.log(phi / (1 - phi))
xq = np.array([0.7, 0.2])
joint1 = phi * stats.multivariate_normal(mu1, Sig).pdf(xq)
joint0 = (1 - phi) * stats.multivariate_normal(mu0, Sig).pdf(xq)
assert np.isclose(joint1 / (joint1 + joint0), expit(theta @ xq + theta0))
```

### 6.2 Naive Bayes

For text, $x$ is a vector of word counts over a vocabulary of size $V$. The **multinomial event model** (CS229 notes §4.2.2) treats a class-$k$ document as independent draws of words from a class-specific distribution $\theta_k$: $p(x\mid y = k) \propto \prod_j\theta_{kj}^{x_j}$. "Naive" means words are assumed independent given the class, which is false and works anyway, because classification needs only the ranking of the classes, not calibrated probabilities. Training is counting, smoothed by §4.2: $\hat\theta_{kj} = (N_{kj} + \alpha)/(N_k + \alpha V)$, where $N_{kj}$ is the count of word $j$ in all class-$k$ documents. Prediction is

$$\log p(y = k\mid x) = \log\pi_k + \sum_j x_j\log\theta_{kj} - \log\sum_{k'}\exp\Big(\log\pi_{k'} + \sum_j x_j\log\theta_{k'j}\Big).$$

The first two terms form one matrix product, `X @ log_theta.T + log_prior`: naive Bayes is a linear classifier in the counts, with weights $\log\theta_{1j} - \log\theta_{0j}$ for two classes. The multinomial coefficient $n!/\prod_j x_j!$ is the same for every class and cancels in the normalization, so you never compute it.

### 6.3 Why everything is computed in log space

A document of 2,000 words, each with probability around $10^{-3}$ under a class, has likelihood around $10^{-6000}$, and float64 underflows below about $10^{-308}$. In log space the same quantity is $-13{,}800$, an ordinary number. The only hard step is normalizing, which needs $\log\sum_k e^{a_k}$. The **log-sum-exp** trick subtracts the maximum first:

$$\mathrm{LSE}(a) = m + \log\sum_k e^{a_k - m},\qquad m = \max_k a_k.$$

Now the largest exponent is $e^0 = 1$, so nothing overflows, and the sum is at least 1, so its log is finite. One edge case: if every $a_k = -\infty$ (all classes impossible), then $m = -\infty$ and $a_k - m$ is `nan`; Exercise 1 replaces an infinite $m$ by 0 to return $-\infty$ cleanly. The same function appears as `torch.logsumexp` inside every cross-entropy loss and attention softmax you will meet.

```python
from scipy.special import logsumexp
a = np.array([-1000.0, -1001.0, -1002.0])
with np.errstate(divide="ignore"):
    assert np.log(np.exp(a).sum()) == -np.inf           # the naive version underflows to log(0)
m = a.max()
assert np.isclose(m + np.log(np.exp(a - m).sum()), logsumexp(a))
assert np.isclose(logsumexp([1000.0, 1000.0]), 1000 + np.log(2))
```

## 7. Hypothesis testing

### 7.1 The logic

A test asks: if nothing were going on (the **null hypothesis** $H_0$), how surprising would this data be? You compute a test statistic $T$, and the **p-value** is the probability under $H_0$ of a statistic at least as extreme as the one observed. Reject $H_0$ when $p < \alpha$. Then a **type I error** (false positive) happens with probability $\alpha$ when $H_0$ is true; a **type II error** (missed effect) has probability $\beta$, and **power** $= 1 - \beta$ is the chance of detecting an effect of a given size. **Analogy:** a courtroom. The null is "innocent"; the p-value measures how hard the evidence is to explain under innocence; $\alpha$ is the rate of convicting the innocent you are willing to accept.

What a p-value is **not**: the probability that $H_0$ is true. That would be $p(h\mid d)$, and §1 showed how far it can be from $p(d\mid h)$. 18.05 PS10 Problem 5 makes the same point about confidence intervals. A confidence interval is a procedure: 95% of the intervals it produces, over repeated experiments, contain the truth. Any single interval either does or doesn't.

### 7.2 Welch's t-test

To compare the means of two groups with possibly different variances, use

$$t = \frac{\bar x_a - \bar x_b}{\sqrt{s_a^2/n_a + s_b^2/n_b}},\qquad \nu = \frac{\big(s_a^2/n_a + s_b^2/n_b\big)^2}{\frac{(s_a^2/n_a)^2}{n_a - 1} + \frac{(s_b^2/n_b)^2}{n_b - 1}},$$

where $s^2$ are sample variances with $n - 1$ in the denominator, and $\nu$ is the Welch–Satterthwaite degrees of freedom: it matches the variance of the denominator to a scaled $\chi^2$. The two-sided p-value is $2\,P(T_\nu > |t|)$ for Student's $t$ with $\nu$ degrees of freedom (not an integer, and that's fine). Use Welch by default. The pooled ("Student") test assumes equal variances and can be badly miscalibrated when the smaller group has the larger variance, and Welch loses almost nothing when variances are equal.

**Worked example.** $a = (12, 15, 11, 14, 13, 15)$ and $b = (16, 18, 13, 21, 17, 19, 22, 14)$. Then $\bar x_a = 13.33$, $\bar x_b = 17.5$, $s_a^2/n_a = 0.444$ and $s_b^2/n_b = 1.25$, so $t = -4.167/\sqrt{1.694} = -3.20$ with $\nu = 10.9$, and $p = 0.0085$.

```python
xa = np.array([12.0, 15, 11, 14, 13, 15]); xb = np.array([16.0, 18, 13, 21, 17, 19, 22, 14])
va, vb = xa.var(ddof=1) / len(xa), xb.var(ddof=1) / len(xb)
t = (xa.mean() - xb.mean()) / np.sqrt(va + vb)
nu = (va + vb) ** 2 / (va**2 / (len(xa) - 1) + vb**2 / (len(xb) - 1))
p = 2 * stats.t.sf(abs(t), nu)
ref = stats.ttest_ind(xa, xb, equal_var=False)
assert np.isclose(t, ref.statistic) and np.isclose(p, ref.pvalue) and np.isclose(nu, 10.93, atol=0.01)
```

### 7.3 The two-proportion z-test

An A/B test with conversion counts $c_a$ of $n_a$ and $c_b$ of $n_b$ uses

$$z = \frac{\hat p_b - \hat p_a}{\sqrt{\bar p(1 - \bar p)(1/n_a + 1/n_b)}},\qquad \bar p = \frac{c_a + c_b}{n_a + n_b}.$$

Under $H_0$ both arms share one rate, so the variance uses the pooled $\bar p$. By the CLT, $z \approx N(0,1)$ under $H_0$, and $p = 2(1 - \Phi(|z|))$. The unit you randomize (users) must be the unit you count: if one user produces many correlated events and you treat events as independent, the variance is underestimated and false positives multiply (the 🆕 CAQ paper is about exactly this).

### 7.4 Derivation: how many users you need

Fix the significance $\alpha$, the power $1 - \beta$, the baseline rate $p_0$ and the smallest lift worth detecting, $p_1 = p_0 + \delta$, with $n$ users per arm.

1. Under $H_0$ the observed difference $D = \hat p_b - \hat p_a$ has standard deviation $\sqrt{2\bar p\bar q/n}$, with $\bar p = (p_0 + p_1)/2$ and $\bar q = 1 - \bar p$. A two-sided test rejects when $D > c = z_{1-\alpha/2}\sqrt{2\bar p\bar q/n}$ (ignoring the negligible opposite tail).
2. Under $H_1$, $D \sim N\big(\delta,\ (p_0q_0 + p_1q_1)/n\big)$. Power is $P(D > c) = \Phi\Big(\frac{\delta - c}{\sqrt{(p_0q_0 + p_1q_1)/n}}\Big)$.
3. Set that equal to $1 - \beta$, so the argument equals $z_{1-\beta}$: $\delta - z_{1-\alpha/2}\sqrt{2\bar p\bar q/n} = z_{1-\beta}\sqrt{(p_0q_0 + p_1q_1)/n}$.
4. Multiply by $\sqrt n$ and solve:
$$n = \left\lceil\frac{\Big(z_{1-\alpha/2}\sqrt{2\bar p\bar q} + z_{1-\beta}\sqrt{p_0q_0 + p_1q_1}\Big)^2}{\delta^2}\right\rceil.$$

**Worked example.** Detecting 5% → 6% at $\alpha = 0.05$ and 80% power needs 8,158 users per arm. The rule of thumb $n \approx 16\bar p\bar q/\delta^2$ (from $(1.96 + 0.84)^2 \cdot 2 \approx 16$) gives 8,316. Two lessons: $n$ scales as $1/\delta^2$, so halving the lift you want to detect roughly quadruples the traffic (5% → 5.5% needs 31,234 per arm, 3.8 times as many); and small baseline rates are expensive. Build part B checks your formula by simulating 20,000 experiments.

```python
from scipy.special import ndtri
def n_per_arm(p0, p1, alpha=0.05, power=0.8):
    za, zb, pb = ndtri(1 - alpha / 2), ndtri(power), (p0 + p1) / 2
    return int(np.ceil(((za * np.sqrt(2 * pb * (1 - pb)) + zb * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) / (p1 - p0)) ** 2))
assert n_per_arm(0.05, 0.06) == 8158 and abs(16 * 0.055 * 0.945 / 0.01**2 - 8316) < 1e-6
assert n_per_arm(0.05, 0.055) == 31234                              # half the lift, 3.8x the users
```

### 7.5 Multiple testing: Bonferroni and Benjamini–Hochberg

Run $m$ independent tests at $\alpha = 0.05$ with every null true, and the chance of at least one false positive (the **family-wise error rate**, FWER) is $1 - 0.95^m$: 0.64 for $m = 20$ metrics. Domingos gives the classic version in *Overfitting Has Many Faces*: among 1,000 coin-flipping mutual funds, the chance that at least one "beats the market" 10 years running is $1 - (1 - 2^{-10})^{1000} = 0.62$. **Analogy:** buy enough lottery tickets and somebody wins; the winner is not a genius.

**Bonferroni** tests each hypothesis at $\alpha/m$, which guarantees FWER $\le \alpha$ by the union bound, at a steep cost in power when $m$ is large. **Benjamini–Hochberg** controls a gentler quantity, the **false discovery rate** $\mathrm{FDR} = \mathbb{E}[V/\max(R, 1)]$: the expected share of false ones among your $R$ discoveries, of which $V$ are false. The procedure: sort the p-values $p_{(1)} \le \dots \le p_{(m)}$, find the largest $k$ with $p_{(k)} \le kq/m$, and reject the $k$ smallest. It is a **step-up** procedure: it searches from the largest p-value down, so a p-value can be rejected even if it is above its own threshold, as long as a larger one passes. The **adjusted p-value** is $\tilde p_{(k)} = \min_{j\ge k}\min\big(1, m\,p_{(j)}/j\big)$, and you reject when $\tilde p \le q$. For independent tests, BH guarantees $\mathrm{FDR} \le q\,m_0/m \le q$, where $m_0$ is the number of true nulls.

**Worked example** with $q = 0.05$ and p-values $(0.001, 0.008, 0.039, 0.041, 0.6)$, $m = 5$: the thresholds $kq/m$ are $(0.01, 0.02, 0.03, 0.04, 0.05)$. $p_{(4)} = 0.041 > 0.04$ and $p_{(3)} = 0.039 > 0.03$, but $p_{(2)} = 0.008 \le 0.02$, so BH rejects two. Bonferroni (threshold 0.01) also rejects two here. The adjusted values are $(0.005, 0.02, 0.05125, 0.05125, 0.6)$.

```python
pv = np.array([0.001, 0.008, 0.039, 0.041, 0.6]); m = len(pv)
ranked = np.sort(pv) * m / np.arange(1, m + 1)
adj = np.minimum(1, np.minimum.accumulate(ranked[::-1])[::-1])
assert np.allclose(adj, [0.005, 0.02, 0.05125, 0.05125, 0.6])
assert np.allclose(adj, stats.false_discovery_control(pv))
assert abs((1 - 0.95**20) - 0.6415) < 1e-4 and abs((1 - (1 - 2**-10) ** 1000) - 0.6236) < 1e-4
```

### 7.6 Peeking, and the Pocock boundary

Suppose you check an A/B test after every day and stop the first time $|z| > 1.96$. Each look is a 5% test, but you get many chances: the false-positive rate is about 14% over 5 looks and 19% over 10. **Analogy:** opening the oven every minute and declaring the cake done the first time the top looks brown.

To see why, standardize the data so that each look adds an independent $N(0,1)$ increment under $H_0$. After $k$ looks the running sum is $S_k$, with variance $k$, so the z-statistic is $Z_k = S_k/\sqrt k$, not $S_k/k$. The $Z_k$ are strongly correlated ($\mathrm{corr}(Z_j, Z_k) = \sqrt{j/k}$), but the maximum of $|Z_k|$ over $K$ looks still exceeds 1.96 far more than 5% of the time. The **Pocock boundary** is the single constant $c_K$ with $P(\max_{k\le K}|Z_k| > c_K) = \alpha$: 2.178 for 2 looks, 2.413 for 5 and 2.555 for 10 (Pocock 1977; you can recover them by simulating $S_k$). You pay for the right to stop early with power: at the same total sample, power falls (from 0.80 to about 0.71 at 5 looks in build part B). O'Brien–Fleming boundaries spend less $\alpha$ early and lose less power; always-valid methods (mSPRT, confidence sequences; 🆕) allow continuous monitoring. Debug drill D1 gets one detail of this paragraph wrong: its simulated boundary comes out far too small, and an honest-looking procedure declares winners in 14% of A/A tests.

```python
rng = np.random.default_rng(0)
S = np.cumsum(rng.standard_normal((200_000, 5)), axis=1)
Z = S / np.sqrt(np.arange(1, 6))
assert 0.13 < np.mean(np.abs(Z).max(axis=1) > 1.96) < 0.155        # 5 looks at 1.96: about 14%
assert abs(np.quantile(np.abs(Z).max(axis=1), 0.95) - 2.413) < 0.02   # Pocock's constant for 5 looks
```

## 8. The bootstrap

**Intuition.** To know how much an estimate would vary across datasets, you would collect many datasets. You can't, so you treat your sample as the population and draw new samples from it. **Analogy:** if you can't go back to the lake, you study the variability of your catch by repeatedly drawing fish (with replacement) from your own bucket.

**The plug-in principle** (Efron 1979, §2): the data $x_1..x_n$ define the empirical distribution $\hat F$, which puts mass $1/n$ on each point. A **bootstrap sample** draws $n$ points from $\hat F$, that is, $n$ indices uniformly with replacement. Compute the statistic on $B$ bootstrap samples to get $\hat\theta^*_1, \dots, \hat\theta^*_B$. Their standard deviation estimates the standard error of $\hat\theta$, and their spread approximates the sampling distribution. It works for medians, ratios, correlations and model coefficients alike, with no formula. For regression, resample whole rows $(x_i, y_i)$ (case resampling, build part C), never $y$ alone. For the mean, the bootstrap variance is exactly the plug-in variance $\frac{1}{n}\cdot\frac{1}{n}\sum_i(x_i - \bar x)^2$, slightly smaller than $s^2/n$.

**Percentile interval:** the $\alpha/2$ and $1 - \alpha/2$ quantiles of the $\hat\theta^*_b$. It is simple and transformation-respecting, but biased when the sampling distribution is skewed or the estimator is biased.

**BCa (bias-corrected and accelerated)** fixes both by moving the quantile levels:

$$z_0 = \Phi^{-1}\!\left(\frac{\#\{\hat\theta^*_b < \hat\theta\} + \tfrac12\#\{\hat\theta^*_b = \hat\theta\}}{B}\right),\qquad a = \frac{\sum_i d_i^3}{6\big(\sum_i d_i^2\big)^{3/2}},\qquad d_i = \bar\theta_{(\cdot)} - \hat\theta_{(i)},$$

where $\hat\theta_{(i)}$ is the statistic with point $i$ left out (the jackknife) and $\bar\theta_{(\cdot)}$ their mean. $z_0$ measures median bias (zero when half the replicates fall below $\hat\theta$); $a$ measures how the standard error changes with the parameter (skewness). The interval uses the quantiles at levels $\alpha_1 = \Phi\big(z_0 + \frac{z_0 + z_{\alpha/2}}{1 - a(z_0 + z_{\alpha/2})}\big)$ and $\alpha_2$ (the same with $z_{1-\alpha/2}$). With $z_0 = a = 0$ it reduces to the percentile interval. Ties matter for discrete data: count them as half, as SciPy does, or $z_0$ is biased (Exercise 10 tests this).

The bootstrap fails for statistics that depend on the extremes (the sample maximum), for tiny $n$, and for dependent data unless you resample blocks. "Tiny" is larger than it sounds. The bootstrap spread uses the plug-in variance (divisor $n$) and has no $t$-style widening, so for the mean of normal data a 95% percentile interval covers about 91% at $n = 10$, 93% at $n = 20$ and 95% only by $n \approx 50$ (2,000 simulated samples each). The 🆕 evalstats simulations likewise warn against bootstrap intervals for AI evaluations with fewer than 100 items. And it can only show the variability that is in your data: it cannot fix a biased sample.

```python
rng = np.random.default_rng(3)
xs = rng.exponential(size=30)
idx = rng.integers(0, 30, size=(20_000, 30))
boot_means = xs[idx].mean(axis=1)
assert abs(boot_means.std() / (xs.std(ddof=0) / np.sqrt(30)) - 1) < 0.02   # bootstrap SE = plug-in SE
lo, hi = np.quantile(boot_means, [0.025, 0.975])
assert lo < xs.mean() < hi
cover = []
for _ in range(1000):                          # 95% percentile intervals for a normal mean at n = 10
    x10 = rng.standard_normal(10)
    lo10, hi10 = np.quantile(x10[rng.integers(0, 10, size=(2000, 10))].mean(axis=1), [0.025, 0.975])
    cover.append(lo10 <= 0 <= hi10)
assert 0.88 < np.mean(cover) < 0.93            # about 91%, not 95%
```

## 9. Do your probabilities and intervals mean what they say?

### 9.1 Calibration

A classifier is **calibrated** if, among all the cases where it says 70%, about 70% are positive. Accuracy doesn't measure this; a model can rank perfectly and still be overconfident. A **reliability diagram** bins the predictions (10 equal-width bins on $[0, 1]$) and plots, per bin, the observed positive rate against the mean prediction; a calibrated model lies on the diagonal. The **expected calibration error** summarizes it:

$$\mathrm{ECE} = \sum_{b=1}^{B}\frac{n_b}{n}\,\big|\mathrm{acc}_b - \mathrm{conf}_b\big|,$$

the gap in each bin weighted by the share of predictions it holds. The **Brier score** $\frac1n\sum_i(p_i - y_i)^2$ and the log loss are **proper scoring rules**: they are minimized in expectation only by the true probabilities, so they reward calibration and sharpness together. ECE is not proper, depends on the binning, and on a few hundred test points is noisy (build part C asks you to bootstrap it). Unregularized logistic regression trained by maximum likelihood is calibrated *in the large* on its training data: the gradient condition $X^\top(p - y) = 0$, read off the intercept column, forces the mean prediction to equal the mean label (and the same holds within any group defined by a 0/1 feature). Calibration bin by bin also needs the model to be roughly right, and on new data it holds only approximately. Modern neural networks are often overconfident, and temperature scaling (Guo et al. 2017, 🔥) is the standard one-parameter repair.

```python
pp = np.array([0.05, 0.15, 0.18, 0.62, 0.71, 0.95]); yy = np.array([0, 0, 1, 1, 0, 1])
bins = np.minimum((pp * 10).astype(int), 9)
cnt = np.bincount(bins, minlength=10)
acc = np.bincount(bins, weights=yy, minlength=10) / np.maximum(cnt, 1)
conf = np.bincount(bins, weights=pp, minlength=10) / np.maximum(cnt, 1)
ece = np.sum(cnt / len(pp) * np.abs(acc - conf))
# bins: {0.05}->0 vs 0.05, {0.15, 0.18}->0.5 vs 0.165, {0.62}->1 vs 0.62, {0.71}->0 vs 0.71, {0.95}->1 vs 0.95
assert np.isclose(ece, (0.05 + 2 * 0.335 + 0.38 + 0.71 + 0.05) / 6)
```

### 9.2 Exact coverage of binomial intervals

For a binomial proportion you don't need simulation to check an interval: the interval depends on the data only through $k \in \{0, \dots, n\}$, so the exact coverage at a true $p$ is $\sum_k \binom nk p^k(1-p)^{n-k}\,\mathbf 1[p \in \mathrm{CI}(k)]$. Three intervals:

- **Wald**, $\hat p \pm z\sqrt{\hat p(1-\hat p)/n}$: the §3.3 interval. At $k = 0$ it is $[0, 0]$, so at $p = 0.01$ and $n = 40$ it covers only when $k \ge 1$: probability $1 - 0.99^{40} = 0.33$. Over $p \in [0.01, 0.99]$ its average coverage at $n = 40$ is 0.90, not 0.95.
- **Wilson** inverts the score test, solving $|\hat p - p| \le z\sqrt{p(1-p)/n}$ for $p$ (a quadratic), which uses the null's variance instead of the estimate's. Its center $(\hat p + z^2/2n)/(1 + z^2/n)$ is pulled toward 1/2. Average coverage 0.951 at $n = 40$.
- **Jeffreys** takes the 2.5% and 97.5% quantiles of the $\mathrm{Beta}(k + \frac12, n - k + \frac12)$ posterior: a Bayesian interval with excellent frequentist coverage (0.952 average).

**Coverage is a sawtooth, so the grid matters.** As $p$ moves, an endpoint $\mathrm{CI}(k)$ crosses $p$ and the coverage jumps by a whole binomial probability. On the 99-point grid $p = 0.01, 0.02, \dots, 0.99$ (build part A) the worst cases are Wilson 0.928 and Jeffreys 0.925. On a grid of 9,801 points over the same range they are 0.894 (Wilson, near $p = 0.986$) and 0.886 (Jeffreys, near $p = 0.06$). Both still average about 0.95, while Wald's 0.90 average and its collapse near the edges are real. Always report the grid with a minimum coverage.

Brown, Cai and DasGupta (2001) show that Wald's coverage is erratic at every $n$, not only small ones. They recommend Wilson or the equal-tailed Jeffreys interval for small $n$, and the Agresti–Coull interval for larger $n$. For an LLM evaluation that reports "0 failures in 40 red-team prompts", Wald says the failure rate is exactly 0; Wilson's upper bound is 0.088 (the "rule of three" approximation $3/n$ gives 0.075).

```python
from scipy.special import ndtri
z, n40 = ndtri(0.975), 40
assert abs((1 - 0.99**40) - 0.331) < 1e-3
wilson_hi = (0 + z**2 / (2 * n40)) / (1 + z**2 / n40) + z * np.sqrt(z**2 / (4 * n40**2)) / (1 + z**2 / n40)
assert abs(wilson_hi - 0.0876) < 1e-3
kk = np.arange(n40 + 1); ph = kk / n40; den = 1 + z**2 / n40
wc, wh = (ph + z**2 / (2 * n40)) / den, z * np.sqrt(ph * (1 - ph) / n40 + z**2 / (4 * n40**2)) / den
def wilson_coverage(grid):                   # exact: sum the binomial pmf over the k whose interval covers p
    pmf = stats.binom.pmf(kk[None, :], n40, grid[:, None])
    return (pmf * ((wc - wh <= grid[:, None]) & (grid[:, None] <= wc + wh))).sum(axis=1)
coarse, fine = wilson_coverage(np.linspace(0.01, 0.99, 99)), wilson_coverage(np.linspace(0.01, 0.99, 9801))
assert abs(coarse.mean() - 0.951) < 1e-3 and abs(coarse.min() - 0.928) < 1e-3
assert abs(fine.min() - 0.894) < 1e-3                  # the coarse grid hides the worst dips
```

## 10. Common mistakes, and how to spot them

- **Peeking with a fixed-horizon test** (D1): an A/A test that "finds" winners more than 5% of the time. Simulate A/A tests through your exact stopping rule before trusting it.
- **Inverse of the diagonal instead of the diagonal of the inverse** (D2): standard errors that are suspiciously small for correlated features, and intervals that cover far less than 95% in simulation.
- **Mean instead of sum** in the NLL whose Hessian gives your standard errors: SEs $\sqrt n$ too small.
- **Reading a p-value as $P(H_0\mid\text{data})$**, or a 95% CI as "95% probability the parameter is inside".
- **Forgetting the unit of analysis**: randomizing users but testing events, which understates the variance.
- **Testing 20 metrics and reporting the one with $p < 0.05$** without Bonferroni or BH.
- **A sample-ratio mismatch** (say 50.8% / 49.2% on a million users when you assigned 50/50) means the assignment or logging is broken; a $\chi^2$ test on the counts catches it before any metric does.
- **Probabilities outside log space**: products of likelihoods that underflow to 0, or `log(expit(z))` returning `-inf`.
- **Zero counts** without smoothing: one unseen word vetoes a class.
- **Separable data with no prior**: huge coefficients and standard errors in the thousands mean no MLE exists.
- **The MLE variance with $n - 1$** where the formula needs $n$ (GDA), or the reverse (Welch).
- **Bootstrapping $y$ without $x$**, or resampling events when the unit is users.

## 11. How this is used in practice in 2026

- **Every training loss is a negative log-likelihood.** Cross-entropy for classification and LLM pretraining is §3's MLE; weight decay is §4's Gaussian prior; label smoothing is close to a Dirichlet prior on the target distribution.
- **Online experiments** run sequential tests: always-valid p-values and confidence sequences let teams monitor dashboards without the peeking inflation of §7.6, and variance-reduction methods such as CUPED (regressing the metric on its pre-experiment value) cut the sample sizes of §7.4. The 🆕 section has two such papers from October and December 2026, one of which uses LLM forecasts of over 1,500 Amazon A/B tests as an informative prior.
- **LLM evaluation is a statistics problem.** Benchmark scores are binomial proportions with Wilson or bootstrap intervals; comparing many models or prompts is multiple testing; LLM-as-judge scores need calibration against human labels (🆕 evalstats, PACE).
- **Calibration** matters wherever a probability drives a decision: ads, fraud, medical triage and LLM confidence scores. Temperature scaling and reliability diagrams are routine.
- **Classical models are still production baselines.** Logistic regression with honest standard errors explains which factors matter; naive Bayes remains a fast, strong baseline for text; and GDA reappears on top of frozen network features: fitting class-conditional Gaussians with one shared covariance to a classifier's penultimate-layer features gives the Mahalanobis out-of-distribution detector of Lee et al., [*A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks*](https://arxiv.org/abs/1807.03888) (2018).

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **Derive the gradient and Hessian of the logistic NLL. Why is it convex?** With $z = Xw$ and $p = \sigma(z)$, the summed NLL is $\sum_i[\log(1 + e^{z_i}) - y_iz_i]$ (§5.2). Its gradient is $X^\top(p - y)$ and its Hessian $X^\top SX$ with $S = \mathrm{diag}(p_i(1 - p_i))$. The Hessian is positive semidefinite because $v^\top X^\top SXv = \sum_i p_i(1-p_i)(x_i^\top v)^2 \ge 0$, so the NLL is convex and any local minimum is global. Ridge adds $\lambda w$ and $\lambda I$.
2. **What is Fisher information, and how do you get the standard error of one logistic coefficient? Why is `1/sqrt(H[j, j])` wrong?** It is the covariance of the score, equal to minus the expected Hessian of the log-likelihood: how sharply the likelihood peaks. The MLE is asymptotically $N(\theta, (nI)^{-1})$, so $\mathrm{SE}_j = \sqrt{[H^{-1}]_{jj}}$ with $H = X^\top SX$ of the summed NLL at $\hat w$. $1/H_{jj}$ ignores the correlation between coefficients and is always at most $[H^{-1}]_{jj}$; with two features correlated at 0.95 it understates the SE by a factor of 3.2 (§3.3, D2).
3. **Show that GDA gives a logistic posterior. When does GDA win, and when does it lose?** The log-odds are $\log N(x;\mu_1,\Sigma) - \log N(x;\mu_0,\Sigma) + \log\frac{\phi}{1-\phi}$; with a shared $\Sigma$ the quadratic terms cancel and leave $\theta^\top x + \theta_0$ with $\theta = \Sigma^{-1}(\mu_1 - \mu_0)$ (§6.1). GDA assumes more, so it needs less data when the classes really are Gaussian with a shared covariance; logistic regression is more robust when they aren't (heavy tails, binary features, unequal covariances).
4. **MAP versus MLE: which prior gives ridge, and what is Laplace smoothing?** MAP adds $\log p(\theta)$ to the log-likelihood. A Gaussian prior $N(0, \lambda^{-1}I)$ adds $-\frac\lambda2\lVert w\rVert^2$: ridge. Laplace smoothing, $(N_j + 1)/(N + V)$, is the MAP estimate under a $\mathrm{Dirichlet}(2, \dots, 2)$ prior, or equivalently the posterior mean under the uniform $\mathrm{Dirichlet}(1, \dots, 1)$ (§4.2).
5. **How many users per arm to detect 10% → 12% at $\alpha = 0.05$ with 80% power? Why does peeking break the test, and what fixes it?** $n = \lceil(1.96\sqrt{2 \cdot 0.11 \cdot 0.89} + 0.8416\sqrt{0.09 + 0.1056})^2/0.02^2\rceil = 3{,}841$ (§7.4). Peeking gives the null many chances to cross 1.96: the maximum of the correlated statistics $Z_k = S_k/\sqrt k$ exceeds it about 19% of the time over 10 looks. Fix it with a boundary designed for the number of looks (Pocock 2.555 for 10, or O'Brien–Fleming), or with an always-valid method (§7.6).
6. **What does a 95% confidence interval mean, and when can the bootstrap give you one?** The procedure covers the true parameter in 95% of repeated experiments; it is not a probability statement about one interval. The bootstrap gives one whenever the plug-in distribution $\hat F$ is a good stand-in for $F$ and the statistic is smooth: resample the rows $B$ times and take percentile or BCa quantiles. It fails for extremes (the maximum), tiny samples, and dependent data without block resampling (§8).

</details>

<a id="skim-card-answers"></a>
<details><summary>📄 Skim-card answers (Efron 1979)</summary>

1. **What stands in for $F$, and when is that a bad idea?** The empirical distribution $\hat F$, which puts mass $1/n$ on each observed point (the plug-in principle, §8). It works when the sample is large and representative and the observations are independent. It is a bad idea for tiny samples, for statistics driven by the extremes (the sample maximum can never exceed the observed maximum under $\hat F$), for dependent data (time series, many events per user) unless you resample whole blocks or users, and for a biased sample, whose bias the bootstrap faithfully copies.
2. **A statistic where the jackknife fails but the bootstrap works.** The sample median. Leaving one point out barely moves the median: the $n$ leave-one-out medians take at most three distinct values (two when $n$ is even), so the jackknife variance estimate is inconsistent; the bootstrap standard error of the median is consistent. Jackknifing works for smooth statistics, where Efron's linear (delta-method) approximation holds, and the median isn't smooth. With tied data it can be worse: every leave-one-out median can be identical, and BCa's jackknife acceleration becomes $0/0$.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (scikit-learn `sklearn/naive_bayes.py` at `866c0f5`)</summary>

1. **Why does `predict_log_proba` (lines 119–141) normalize with `_logsumexp` on line 140?** The joint log-likelihoods `jll` of a long document are around $-10^4$; `np.exp` of them is exactly 0.0 for every class, and normalizing would give $0/0$. Subtracting the log-sum-exp in log space returns finite log-posteriors (§6.3), which your Exercise 7 test with 15,000- to 26,000-word documents checks.
2. **`_update_feature_log_prob` (lines 925–932) computes `log(feature_count_ + alpha) - log(sum(feature_count_ + alpha))`. Which estimate is that, what does it do for an unseen word, and why does `_check_alpha` (lines 639–661) clip tiny alphas?** It is the MAP estimate under a $\mathrm{Dirichlet}(\alpha + 1)$ prior, or the posterior mean under $\mathrm{Dirichlet}(\alpha)$ (§4.2). An unseen word gets $\alpha/(N_k + \alpha V)$ instead of 0, so its log is finite and it can't veto a class. With $\alpha = 0$ an unseen word gets $\log 0 = -\infty$, and the dense product in `_joint_log_likelihood` then computes $0 \cdot (-\infty) = $ `nan` for every document that lacks the word, poisoning all predictions. Clipping alpha to $10^{-10}$ (unless `force_alpha=True`) keeps every log finite.
3. **`_joint_log_likelihood` (lines 934–937) is one sparse matrix product plus a vector. What does that say about the model, and where did the multinomial coefficient go?** `X @ feature_log_prob_.T + class_log_prior_` is linear in the counts: for two classes the decision is $\sum_j x_j(\log\theta_{1j} - \log\theta_{0j}) + \log(\pi_1/\pi_0) > 0$, a linear classifier, just like logistic regression but with weights from counting instead of optimization. The coefficient $n!/\prod_j x_j!$ depends only on the document, not the class, so it cancels in the normalization.
4. **`_update_class_log_prior` (lines 615–637) has three branches. What are they, and when would you pass `class_prior`?** A user-supplied prior; the empirical class frequencies (the MLE, when `fit_prior=True`); or uniform. Pass `class_prior` when the class balance at deployment differs from training, for example when you trained on a balanced sample of a rare class. The prior enters only as an additive log term, exactly like the $\log(\phi/(1-\phi))$ in GDA's $\theta_0$ (§6.1).
5. **In `GaussianNB`, `epsilon_` (line 451) is added to every variance (line 524) and removed before an update (line 491); `_update_mean_variance` (lines 288–361) merges variances with the Chan–Golub–LeVeque formula. Why each?** A feature that is constant within a class has variance 0, and the Gaussian log-density then divides by zero. Adding $10^{-9}$ times the largest feature variance is a small, scale-aware floor: a crude regularizer, like a prior that keeps variances positive. It is subtracted before each incremental update and added back after, so that it isn't added twice. (Strictly, line 451 recomputes `epsilon_` from the new batch before line 491 subtracts it, so the amount removed is the new batch's epsilon, not the one added last time. At $10^{-9}$ of the variance that is harmless, but it is the kind of detail careful code reading catches.) The merge formula combines sums of squared deviations from each batch's own mean instead of keeping a running $\sum x^2$, which would cancel catastrophically when the mean is large compared with the spread (Week 1's code-reading question 3).

</details>
