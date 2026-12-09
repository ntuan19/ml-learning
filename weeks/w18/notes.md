# Week 18 lecture notes · Diffusion and flow matching

These notes are the lesson. Read them with a pen, and run every code block top to bottom in one session: each `assert` checks a claim from the text.

**Notation.** Two conventions meet this week, so read this once. In **DDPM** (Ho et al. 2020), time is an integer $t = 1, \dots, T$, $x_0$ is the clean image and $x_T$ is noise. In **flow matching** (Lipman et al. 2022) and its relatives, time is continuous, $t \in [0, 1]$, $x_0 \sim \mathcal N(0, I)$ is noise and $x_1$ is data. Where both appear (§3, §5), I write a general Gaussian path as $x_t = \alpha_t\,x + \sigma_t\,\epsilon$ with $x$ the data and $\epsilon \sim \mathcal N(0, I)$; dots are time derivatives, $\dot\alpha_t = d\alpha_t/dt$. $p_t$ is the distribution of $x_t$, $\nabla \log p_t(x)$ its **score** (the direction in which density increases fastest), $u_t(x)$ a velocity field, and NFE the number of network evaluations per sample.

## 0. Learning objectives

By the end you can:
1. Derive DDPM's closed-form forward marginal $q(x_t\mid x_0)$ and posterior $q(x_{t-1}\mid x_t, x_0)$, and implement the schedule, the forward jump and the posterior.
2. Convert a network's output between noise, clean-data, velocity and score predictions for any Gaussian path.
3. Derive the conditional flow-matching loss, prove it has the same gradient as the intractable flow-matching loss, and compute the exact marginal velocity of a finite dataset.
4. Sample with ODE solvers (Euler, Heun, RK4) and an SDE solver that keeps the same marginals, and predict how quality depends on NFE.
5. Compute FID stably, explain its biases, and reproduce a published CIFAR-10 FID (≤ 4.8 with 100 Euler steps) with your own sampler.

## 1. The picture: carry noise to data

**Intuition.** Every model this week does the same thing. It defines a *path* of distributions $p_t$ that starts at plain Gaussian noise and ends at the data, and it learns a *rule of motion* that moves samples along that path. Training never runs the motion: it only asks the network, at random points of the path, "which way should a sample here move?". Sampling then starts from noise and follows the network's answers. **Analogy:** think of a sculptor who learns by watching statues crumble into sand. Shown the sand pile at every stage of crumbling, she learns which way each grain should move back. After enough lessons she can start from a fresh pile of sand, which never was a statue, and walk it into a new one.

```
 t = 0 (noise)                                            t = 1 (data)
   p_0 = N(0, I)  ──>  p_t  ──>  ...  ──>  p_1 ≈ data distribution
        x_0  ──── dx/dt = u_t(x)  (ODE)  ─────────────>  x_1
        x_0  ── dx = [u_t + σ²/2 ∇log p_t] dt + σ dW ──>  x_1   (SDE, same p_t)
 Training: sample (x_0, x_1, t), build x_t, regress the network on a known target.
 Sampling: integrate the learned field with a solver; cost = NFE network calls.
```

The choices that differ between methods are the path (DDPM's variance-preserving path, flow matching's straight line), what the network predicts (noise, clean data, velocity or score) and the solver. Sections 2–6 take them in that order; §7 is how the results are scored.

## 2. DDPM: noising in closed form

**Definition.** The forward process adds Gaussian noise in $T$ small steps with variances $\beta_t$: $q(x_t\mid x_{t-1}) = \mathcal N(\sqrt{1-\beta_t}\,x_{t-1}, \beta_t I)$. The factor $\sqrt{1-\beta_t}$ shrinks the signal so that the total variance stays 1 for unit-variance data, which is why this is called a *variance-preserving* process. DDPM uses $T = 1000$ and $\beta_t$ linear from $10^{-4}$ to $0.02$.

### 2.1 Derivation: jump to any step

Write $\alpha_t = 1-\beta_t$ and $\bar\alpha_t = \prod_{s\le t}\alpha_s$. Claim: $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$ (DDPM eq. 4). It holds at $t = 1$. If it holds at $t-1$, then $x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon'$ $= \sqrt{\alpha_t\bar\alpha_{t-1}}\,x_0 + \sqrt{\alpha_t(1-\bar\alpha_{t-1})}\,\epsilon'' + \sqrt{\beta_t}\,\epsilon'$. The two noise terms are independent Gaussians, so their sum is Gaussian with variance $\alpha_t - \alpha_t\bar\alpha_{t-1} + 1 - \alpha_t = 1 - \bar\alpha_t$. Done. This is what makes training cheap: to train at step 700 you don't run 700 steps, you draw one $\epsilon$.

**Worked numbers.** The signal-to-noise ratio $\mathrm{SNR}_t = \bar\alpha_t/(1-\bar\alpha_t)$ falls from about $10^4$ at $t = 1$ to $1.10$ at $t = 250$, $0.085$ at $t = 500$ and $4\times 10^{-5}$ at $t = 1000$, where the image is scaled by $\sqrt{\bar\alpha_T} \approx 0.0064$. The last quarter of the schedule is almost pure noise.

```python
import math
import numpy as np
import torch

torch.set_num_threads(2)
betas = torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64)
abar = torch.cumprod(1 - betas, 0)                      # index t-1 holds step t
snr = abar / (1 - abar)
assert abs(abar[-1].item() - 4.04e-5) < 0.01e-5 and abs(abar[-1].sqrt().item() - 0.0064) < 1e-4
assert abs(snr[249].item() - 1.10) < 0.01 and abs(snr[499].item() - 0.085) < 0.001
# the closed form matches 1000 explicit steps
g = torch.Generator().manual_seed(0)
x = torch.full((100_000,), 2.0, dtype=torch.float64)
for t in range(500):
    x = (1 - betas[t]).sqrt() * x + betas[t].sqrt() * torch.randn(x.shape, generator=g, dtype=torch.float64)
assert abs(x.mean().item() - 2 * abar[499].sqrt().item()) < 0.01 and abs(x.var().item() - (1 - abar[499].item())) < 0.01
```

### 2.2 Derivation: one step back, given the clean image

To learn the reverse process we need the best guess of $x_{t-1}$ from $x_t$. That is intractable without knowing the data, but with $x_0$ in hand it is Bayes' rule between two Gaussians: a prior $q(x_{t-1}\mid x_0) = \mathcal N(\sqrt{\bar\alpha_{t-1}}x_0, (1-\bar\alpha_{t-1})I)$ and a likelihood $q(x_t\mid x_{t-1}) = \mathcal N(\sqrt{\alpha_t}x_{t-1}, \beta_t I)$. Multiply the densities and collect the terms in $x_{t-1}$ (completing the square). The precisions add,

$$\frac1{\tilde\beta_t} = \frac{1}{1-\bar\alpha_{t-1}} + \frac{\alpha_t}{\beta_t} = \frac{\beta_t + \alpha_t - \alpha_t\bar\alpha_{t-1}}{\beta_t(1-\bar\alpha_{t-1})} = \frac{1-\bar\alpha_t}{\beta_t(1-\bar\alpha_{t-1})},$$

and the mean is the precision-weighted combination $\tilde\mu_t = \tilde\beta_t\big(\frac{\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_{t-1}}x_0 + \frac{\sqrt{\alpha_t}}{\beta_t}x_t\big)$. Substituting $\tilde\beta_t$ gives DDPM eq. (7):

$$\tilde\mu_t = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\,x_0 + \frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,x_t,\qquad \tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t .$$

**Worked example** (small enough to do by hand; it is a test in Exercise 1). With $\beta = (0.1, 0.2, 0.3)$, $\bar\alpha = (0.9, 0.72, 0.504)$. At $t = 2$ the coefficients are $\sqrt{0.9}\cdot 0.2/0.28 = 0.6776$ and $\sqrt{0.8}\cdot 0.1/0.28 = 0.3194$, so for $x_0 = 1$, $x_t = 0.5$ the posterior mean is $0.8374$ and the variance $\tilde\beta_2 = 1/14 = 0.0714$.

```python
b = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64)
ab = torch.cumprod(1 - b, 0)
c0 = ab[0].sqrt() * b[1] / (1 - ab[1])
ct = (1 - b[1]).sqrt() * (1 - ab[0]) / (1 - ab[1])
mean, var = c0 * 1.0 + ct * 0.5, (1 - ab[0]) / (1 - ab[1]) * b[1]
assert abs(c0 - 0.6776) < 1e-4 and abs(ct - 0.3194) < 1e-4
assert abs(mean - 0.8374) < 1e-4 and abs(var - 1 / 14) < 1e-12
prec = 1 / (1 - ab[0]) + (1 - b[1]) / b[1]                 # Bayes' rule, the long way
assert abs(1 / prec - var) < 1e-12
assert abs((ab[0].sqrt() / (1 - ab[0]) * 1.0 + (1 - b[1]).sqrt() / b[1] * 0.5) / prec - mean) < 1e-12
```

### 2.3 From the bound to "predict the noise"

The reverse model is $p_\theta(x_{t-1}\mid x_t) = \mathcal N(\mu_\theta(x_t, t), \sigma_t^2 I)$ with fixed $\sigma_t$. The variational bound on $-\log p_\theta(x_0)$ splits into one KL divergence per step, $D_{KL}(q(x_{t-1}\mid x_t, x_0)\,\|\,p_\theta(x_{t-1}\mid x_t))$. Between two Gaussians with fixed variances, that KL is $\|\tilde\mu_t - \mu_\theta\|^2/(2\sigma_t^2)$ plus a constant. Now use §2.1 to write $x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$ inside $\tilde\mu_t$: the mean becomes $\frac{1}{\sqrt{\alpha_t}}\big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\big)$. So parameterize $\mu_\theta$ the same way with a network $\epsilon_\theta(x_t, t)$ in place of $\epsilon$ (DDPM eq. 11), and the KL becomes a weighted noise-prediction error, weight $\beta_t^2/(2\sigma_t^2\alpha_t(1-\bar\alpha_t))$ (eq. 12). DDPM's finding is that dropping the weight, $L_{\text{simple}} = \mathbb E\|\epsilon - \epsilon_\theta(x_t, t)\|^2$ with $t$ uniform, gives better samples: the weight is largest at small $t$, where the steps only polish imperceptible detail.

**Sampling** (Algorithm 2) runs the chain backward: $x_{t-1} = \mu_\theta(x_t, t) + \sigma_t z$, no noise at $t = 1$, with $\sigma_t^2 = \beta_t$. $\sigma_t$ is a *standard deviation*. The first debug drill is a sampler that uses $\beta_t$ where $\sqrt{\beta_t}$ belongs: its samples have the right mean and a standard deviation of 0.03 instead of 0.5.

## 3. One network, four outputs

For a Gaussian path $x_t = \alpha_t x + \sigma_t\epsilon$, a network that sees $x_t$ can be trained to output any of four things, and each determines the others given $x_t$:

| Output | Target | Used by |
|---|---|---|
| noise | $\epsilon$ | DDPM, Stable Diffusion 1–2 |
| clean data | $x$ | some distillation and pixel-space models |
| velocity | $\dot\alpha_t x + \dot\sigma_t\epsilon$ | flow matching, SD3, FLUX |
| score | $-\epsilon/\sigma_t$ | score-based models |

The conversions are linear algebra on two equations in two unknowns: $x_t = \alpha x + \sigma\epsilon$ and $v = \dot\alpha x + \dot\sigma\epsilon$. Solving, $x = (\dot\sigma x_t - \sigma v)/(\alpha\dot\sigma - \dot\alpha\sigma)$ and $\epsilon = (\alpha v - \dot\alpha x_t)/(\alpha\dot\sigma - \dot\alpha\sigma)$. For the straight path ($\alpha = t$, $\sigma = 1-t$, $\dot\alpha = 1$, $\dot\sigma = -1$) the determinant is $-1$ and the formulas collapse to $x = x_t + (1-t)v$ and $\epsilon = x_t - t v$: from any point, move along the velocity for the remaining time.

**Why "score" belongs in the table (Tweedie's formula).** The network can't know the actual $\epsilon$; least squares makes it output $\mathbb E[\epsilon\mid x_t]$. The score of the noisy distribution is exactly that expectation, rescaled: $\nabla\log p_t(x) = \mathbb E[\nabla_x\log p_t(x\mid x_{\text{data}})\mid x_t = x] = \mathbb E[-(x - \alpha_t x_{\text{data}})/\sigma_t^2\mid x_t = x] = -\mathbb E[\epsilon\mid x_t = x]/\sigma_t$. So a noise predictor *is* a score model, and denoising is score estimation.

**Worked example.** At $t = 0.3$ on the straight path with data $x = 1$ and noise $\epsilon = -0.5$: $x_t = 0.3 - 0.35 = -0.05$, $v = x - \epsilon = 1.5$, and $x_t + (1-t)v = -0.05 + 1.05 = 1$ recovers the data. The conditional score is $-\epsilon/\sigma = 0.5/0.7 = 0.714$.

```python
t, x_data, eps = 0.3, 1.0, -0.5
xt, v = t * x_data + (1 - t) * eps, x_data - eps
assert abs(xt + 0.05) < 1e-12 and abs(xt + (1 - t) * v - x_data) < 1e-12 and abs(xt - t * v - eps) < 1e-12
assert abs(-eps / (1 - t) - 0.714) < 1e-3
```

Exercise 4 implements the general conversion; its tests use a curved path where the straight-line shortcut is wrong.

## 4. Flow matching

### 4.1 Flows and the continuity equation

A velocity field $u_t(x)$ moves points by $dx/dt = u_t(x)$. Moving every point of a distribution moves the distribution, and mass is conserved: the density obeys the **continuity equation** $\partial_t p_t + \nabla\cdot(p_t u_t) = 0$, which says that density at a point changes only by what flows in or out. We say $u_t$ *generates* $p_t$. Flow matching's goal: find a $u_t$ that generates a path from $\mathcal N(0, I)$ at $t = 0$ to the data at $t = 1$, and train $v_\theta \approx u_t$ by regression, $\mathcal L_{FM} = \mathbb E_{t, x\sim p_t}\|v_\theta(x, t) - u_t(x)\|^2$. The catch: we don't know $p_t$ or $u_t$.

### 4.2 Derivation: build the path from per-example paths

For one data point $x_1$, a path is easy. The straight line $x_t = (1-t)x_0 + t x_1$ with $x_0 \sim \mathcal N(0, I)$ has $p_t(x\mid x_1) = \mathcal N(t x_1, (1-t)^2 I)$ and velocity $\dot x_t = x_1 - x_0$, which, written as a field of position, is $u_t(x\mid x_1) = (x_1 - x)/(1-t)$ (Lipman eq. 21 with $\sigma_{\min} = 0$). Now mix over the data: $p_t(x) = \int p_t(x\mid x_1)q(x_1)\,dx_1$ (eq. 6) starts at $\mathcal N(0, I)$ and ends at the data. Which field generates it? Try the posterior-weighted average

$$u_t(x) = \int u_t(x\mid x_1)\,\frac{p_t(x\mid x_1)\,q(x_1)}{p_t(x)}\,dx_1 = \mathbb E[u_t(x\mid x_1)\mid x_t = x]\qquad\text{(eq. 8)}.$$

Check the continuity equation. Each conditional pair satisfies $\partial_t p_t(x\mid x_1) + \nabla\cdot(p_t(x\mid x_1)u_t(x\mid x_1)) = 0$. Multiply by $q(x_1)$ and integrate over $x_1$. The first term becomes $\partial_t p_t(x)$. The second becomes $\nabla\cdot\int p_t(x\mid x_1)u_t(x\mid x_1)q(x_1)\,dx_1 = \nabla\cdot(p_t(x)u_t(x))$ by the definition of $u_t$. So $u_t$ generates $p_t$ (Theorem 1). The continuity equation is linear in the pair (density, flux), so mixtures of solutions are solutions, as long as we average the *flux* $p\,u$ and not the velocity alone.

### 4.3 Derivation: regress on the conditional target instead

Eq. (8) still needs the posterior, so we can't compute the target. Conditional flow matching regresses on the per-example target instead: $\mathcal L_{CFM} = \mathbb E_{t, x_1\sim q, x\sim p_t(\cdot\mid x_1)}\|v_\theta(x, t) - u_t(x\mid x_1)\|^2$. Expand both losses at a fixed $t$:

- $\mathbb E_{p_t(x)}\|v_\theta\|^2 = \mathbb E_{q(x_1)}\mathbb E_{p_t(x\mid x_1)}\|v_\theta\|^2$, because $p_t$ is the mixture.
- The cross terms: $\mathbb E_{p_t(x)}\langle v_\theta(x), u_t(x)\rangle = \int \langle v_\theta(x), \int u_t(x\mid x_1)p_t(x\mid x_1)q(x_1)dx_1\rangle dx = \mathbb E_{q(x_1), p_t(x\mid x_1)}\langle v_\theta(x), u_t(x\mid x_1)\rangle$, by eq. (8) with $p_t(x)$ cancelled.
- The remaining terms, $\|u_t(x)\|^2$ and $\|u_t(x\mid x_1)\|^2$, don't contain θ.

So $\mathcal L_{FM} - \mathcal L_{CFM}$ is a constant and the gradients are identical (Theorem 2). In words: the least-squares minimizer of a noisy target is its conditional mean, and the conditional mean of the conditional velocity is the marginal velocity. In the sample form of the straight path, the target is simply $x_1 - x_0$ at the point $x_t = (1-t)x_0 + t x_1$: one line of code, and the debug drill `debug_cfm_batch` is what happens when $x_0$ is drawn twice.

### 4.4 A case you can solve: Gaussian data

Let the data be $\mathcal N(\mu, s^2)$ in one dimension. Then $x_t = (1-t)x_0 + t x_1$ and $x_1 - x_0$ are jointly Gaussian, so the conditional mean is a linear regression: $\mathbb E[x_t] = t\mu$, $\mathrm{Var}(x_t) = v_t = t^2 s^2 + (1-t)^2$, $\mathrm{Cov}(x_1 - x_0, x_t) = t s^2 - (1-t)$, and

$$u_t(x) = \mu + \frac{t s^2 - (1-t)}{v_t}(x - t\mu),\qquad \nabla\log p_t(x) = -\frac{x - t\mu}{v_t}.$$

**Worked example.** $\mu = 1.5$, $s = 0.5$, $t = 0.5$: $v_t = 0.0625 + 0.25 = 0.3125$; at $x = 1$ the velocity is $1.5 + (0.125 - 0.5)(0.25)/0.3125 = 1.2$. The leftover variance, $\mathrm{Var}(x_1 - x_0\mid x_t) = (s^2 + 1) - (ts^2 - (1-t))^2/v_t = 1.25 - 0.45 = 0.8$, is the floor of the CFM loss at this $t$: even a perfect network has loss 0.8 here, because the target is random given $x_t$. Don't expect the training loss to approach zero.

```python
mu, s, n = 1.5, 0.5, 4_000_000
g = torch.Generator().manual_seed(0)
x1 = mu + s * torch.randn(n, generator=g, dtype=torch.float64)
x0 = torch.randn(n, generator=g, dtype=torch.float64)
t = 0.5
xt, target = (1 - t) * x0 + t * x1, x1 - x0
vt = t**2 * s**2 + (1 - t) ** 2
u_closed = mu + (t * s**2 - (1 - t)) * (1.0 - t * mu) / vt
near = (xt - 1.0).abs() < 0.01                        # Monte Carlo E[x1 - x0 | x_t = 1]
assert abs(u_closed - 1.2) < 1e-12 and abs(target[near].mean().item() - 1.2) < 0.03
assert abs((s**2 + 1) - (t * s**2 - (1 - t)) ** 2 / vt - 0.8) < 1e-12 and abs(target[near].var().item() - 0.8) < 0.03
```

### 4.5 A perfect model memorizes

For a finite dataset $\{x_1^{(i)}\}_{i=1}^N$, eq. (8) is a finite sum: the posterior weights are a softmax of $-\|x - t x_1^{(i)}\|^2/(2(1-t)^2)$, and $u_t(x) = (\hat x_1(x) - x)/(1-t)$ with $\hat x_1$ the weighted mean of the data points. Exercise 9 implements it with logits, because near $t = 1$ the exponent is huge. Integrate this exact field from noise and every sample lands on a training point: in the run below, 1,000 samples end within $3\times 10^{-8}$ of one of three points, about a third on each. A network that fit eq. (8) perfectly would only reproduce its training set. Generalization comes from *not* fitting it perfectly: the architecture and the finite training budget smooth the field between data points.

```python
data = torch.tensor([[-2.0, 0.0], [2.0, 1.0], [0.0, -2.0]], dtype=torch.float64)

def u_exact(x, t):                                    # eq. (8) for a finite dataset, sigma_min = 0
    t = t[:, None]
    w = torch.softmax(-((x[:, None, :] - t[:, None] * data[None]) ** 2).sum(-1) / (2 * (1 - t) ** 2), dim=1)
    return (w @ data - x) / (1 - t)

x = torch.randn(1000, 2, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
h = 1 / 200
for k in range(200):                                  # midpoint rule; never evaluates t = 1
    tk = torch.full((1000,), k * h, dtype=torch.float64)
    x = x + h * u_exact(x + 0.5 * h * u_exact(x, tk), tk + 0.5 * h)
dist = torch.cdist(x, data)
assert dist.min(1).values.max() < 1e-7
assert all(0.28 < (dist.argmin(1) == i).float().mean() < 0.39 for i in range(3))
```

## 5. Diffusion and flows are one family

**Score and velocity determine each other.** For a Gaussian path, $u_t(x) = \mathbb E[\dot\alpha_t x_{\text{data}} + \dot\sigma_t\epsilon\mid x_t = x]$. Substitute $\mathbb E[x_{\text{data}}\mid x] = (x - \sigma_t\mathbb E[\epsilon\mid x])/\alpha_t$ and Tweedie, $\mathbb E[\epsilon\mid x] = -\sigma_t\nabla\log p_t(x)$:

$$u_t(x) = \frac{\dot\alpha_t}{\alpha_t}x + \Big(\frac{\dot\alpha_t\sigma_t^2}{\alpha_t} - \dot\sigma_t\sigma_t\Big)\nabla\log p_t(x).$$

On the straight path this is $u_t(x) = x/t + \frac{1-t}{t}\nabla\log p_t(x)$ (MIT 6.S184 notes, §4.1, Proposition 1). A trained flow model therefore also gives you the score, and a diffusion model gives you a velocity. DDPM is the special case $\alpha = \sqrt{\bar\alpha_t}$, $\sigma = \sqrt{1-\bar\alpha_t}$, with $\alpha^2 + \sigma^2 = 1$ (variance preserving) and time running the other way.

```python
def u_gauss(x, t):
    return mu + (t * s**2 - (1 - t)) * (x - t * mu) / (t**2 * s**2 + (1 - t) ** 2)

def score_gauss(x, t):
    return -(x - t * mu) / (t**2 * s**2 + (1 - t) ** 2)

xs = torch.linspace(-2, 4, 7, dtype=torch.float64)
for t in [0.2, 0.5, 0.9]:
    assert torch.allclose(u_gauss(xs, t), xs / t + (1 - t) / t * score_gauss(xs, t))
```

### 5.1 Derivation: the SDE extension trick

The ODE $dx = u_t(x)\,dt$ is deterministic. Can we inject noise without changing $p_t$? Consider $dX = [u_t(X) + \frac{\sigma_t^2}{2}\nabla\log p_t(X)]\,dt + \sigma_t\,dW$, where $W$ is Brownian motion. Its density obeys the Fokker–Planck equation, which is the continuity equation plus a diffusion term:

$$\partial_t p_t = -\nabla\cdot\Big(p_t\big(u_t + \tfrac{\sigma_t^2}{2}\nabla\log p_t\big)\Big) + \tfrac{\sigma_t^2}{2}\Delta p_t = -\nabla\cdot(p_t u_t) - \tfrac{\sigma_t^2}{2}\nabla\cdot\nabla p_t + \tfrac{\sigma_t^2}{2}\Delta p_t = -\nabla\cdot(p_t u_t),$$

using $p_t\nabla\log p_t = \nabla p_t$ and $\nabla\cdot\nabla = \Delta$. That is the continuity equation of the ODE, so the marginals are the same for every $\sigma_t \ge 0$ (MIT 6.S184 notes, Theorem 17). The score term is Langevin dynamics: it pushes samples toward high density exactly as fast as the noise spreads them. DDPM's ancestral sampler is one discretization of such an SDE. Exercise 7 simulates it with Euler–Maruyama ($x \leftarrow x + h\,\text{drift} + \sigma_t\sqrt h\,z$). On the Gaussian example with 200 steps and $\sigma = 1$, samples come out with mean 1.503 and standard deviation 0.506 (target 1.5 and 0.5). Drop the factor ½ and the standard deviation falls to 0.36. Drop the score term and it rises to 1.03, because then nothing counters the injected noise.

```python
def em(sigma, drift_scale=0.5, steps=200, n=20_000, seed=0):
    g = torch.Generator().manual_seed(seed)
    x, h = torch.randn(n, generator=g, dtype=torch.float64), 1 / steps
    for k in range(steps):
        t = k * h
        drift = u_gauss(x, t) + drift_scale * sigma**2 * score_gauss(x, t)
        x = x + h * drift + sigma * math.sqrt(h) * torch.randn(n, generator=g, dtype=torch.float64)
    return x.mean().item(), x.std().item()

m, sd = em(1.0)
assert abs(m - 1.5) < 0.01 and abs(sd - 0.506) < 0.005
assert abs(em(1.0, drift_scale=1.0)[1] - 0.36) < 0.01 and abs(em(1.0, drift_scale=0.0)[1] - 1.03) < 0.01
```

## 6. Sampling: steps, solvers and straight paths

**NFE is the cost.** Sampling integrates the learned field with a solver, and each solver step costs one to four network evaluations. A solver of order $k$ has global error $O(h^k)$: Euler is first order (1 NFE per step), midpoint and Heun second order (2 NFE), classical Runge–Kutta fourth order (4 NFE). Exercise 6 measures these orders.

**One Euler step returns the data mean.** With independent pairing of noise and data, at $t = 0$ the point $x$ *is* the noise, so $u_0(x) = \mathbb E[x_1 - x_0\mid x_0 = x] = \mathbb E[x_1] - x$ for any data distribution. A single Euler step of size 1 lands on $x + u_0(x) = \mathbb E[x_1]$: every sample becomes the average image. With a few more steps, Euler under-shoots the spread. On the Gaussian example (target standard deviation 0.5), Euler with 1, 2, 4, 8, 16 and 100 steps gives 0, 0.199, 0.339, 0.413, 0.454 and 0.491, while Heun with 4 steps (8 NFE) already gives 0.503. This is why few-step samples look blurry and why the build's NFE sweep matters.

```python
def solve(n_steps, heun=False, n=200_000):
    x, h = torch.randn(n, generator=torch.Generator().manual_seed(2), dtype=torch.float64), 1 / n_steps
    for k in range(n_steps):
        t = k * h
        k1 = u_gauss(x, t)
        x = x + (0.5 * h * (k1 + u_gauss(x + h * k1, t + h)) if heun else h * k1)
    return x.std().item()

stds = [solve(n) for n in [1, 2, 4, 8, 16, 100]]
assert stds[0] < 1e-9 and all(abs(a - b) < 0.001 for a, b in zip(stds[1:], [0.199, 0.339, 0.413, 0.454, 0.491]))
assert abs(solve(4, heun=True) - 0.503) < 0.001
```

**Straighter paths need fewer steps.** If the marginal paths were straight lines, Euler would be exact in one step. The conditional paths of flow matching are straight, but the marginal paths bend where the posterior over $x_1$ changes (Euler starts toward the mean, then has to turn). One fix is to pair noise and data more cleverly: inside each batch, solve an assignment problem so that each noise sample goes to a nearby data point (minibatch optimal transport, OT-CFM, Exercise 8). It works well in low dimension and poorly in high dimension with small batches. For random Gaussians in 8 dimensions with batch 64, the OT pairing cuts the total squared distance to 0.34 of a random pairing. In 3,072 dimensions (a CIFAR-10 image, with data of standard deviation 0.5 like pixels in $[-1, 1]$) it cuts it only to 0.98 at batch 16, 0.97 at 64 and 0.96 at 256. Tong et al. still report better FID at low NFE with it on CIFAR-10.

```python
from scipy.optimize import linear_sum_assignment

def ot_ratio(B, d, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    a, b = torch.randn(B, d, generator=g, dtype=torch.float64), scale * torch.randn(B, d, generator=g, dtype=torch.float64)
    cost = torch.cdist(b, a).pow(2).numpy()
    r, c = linear_sum_assignment(cost)
    return cost[r, c].sum() / np.trace(cost)

assert ot_ratio(64, 8, 0) < 0.45
assert 0.94 < np.mean([ot_ratio(64, 3072, k, scale=0.5) for k in range(3)]) < 0.99
```

**Guidance.** For conditional generation (a class, a caption), train one network with the condition dropped 10% of the time, then sample with $v = v_\varnothing + w(v_c - v_\varnothing)$. With $w > 1$ this classifier-free guidance pushes samples toward what the condition explains best, trading diversity for fidelity. MIT Lab 3 implements it.

**Timestep shift.** Large image models spend more steps at high noise by remapping the noise level $\sigma \in [0, 1]$ (diffusers' convention: $\sigma = 1 - t$) to $\sigma' = s\sigma/(1 + (s-1)\sigma)$. Since $(1-\sigma')/\sigma' = (1-\sigma)/(s\sigma)$, the shift divides the signal-to-noise ratio $((1-\sigma)/\sigma)^2$ by $s^2$ at every step. SD3 motivates it by resolution: more pixels carry more redundant signal, so the same noise level destroys less. With $s = 3$, $\sigma = 0.5$ becomes 0.75. The code reading this week is the scheduler that implements this.

```python
for sg in [0.25, 0.5, 0.75]:
    sh = 3 * sg / (1 + 2 * sg)
    assert abs(((1 - sh) / sh) ** 2 / ((1 - sg) / sg) ** 2 - 1 / 9) < 1e-12
assert abs(3 * 0.5 / (1 + 2 * 0.5) - 0.75) < 1e-12
```

## 7. Measuring: FID and its traps

**Definition.** Fréchet Inception Distance (Heusel et al. 2017) embeds real and generated images with an Inception-v3 network (2,048-dimensional pool features), fits a Gaussian to each set, and computes the 2-Wasserstein (Fréchet) distance between the two Gaussians:

$$\mathrm{FID} = \|\mu_1 - \mu_2\|^2 + \mathrm{tr}\,\Sigma_1 + \mathrm{tr}\,\Sigma_2 - 2\,\mathrm{tr}\big(\Sigma_1^{1/2}\Sigma_2\Sigma_1^{1/2}\big)^{1/2}.$$

For commuting covariances (both diagonal in the same basis), the last three terms are $\sum_i(\sqrt{a_i} - \sqrt{b_i})^2$: the distance between standard deviations. In one dimension, $\mathcal N(0, 1)$ against $\mathcal N(1, 4)$ gives $1 + (1-2)^2 = 2$. Compute the cross term with symmetric eigendecompositions: $\Sigma_1^{1/2}\Sigma_2\Sigma_1^{1/2}$ is symmetric positive semidefinite with the same eigenvalues as $\Sigma_1\Sigma_2$, so you never take the square root of a non-symmetric matrix (Exercise 10). Lower is better.

**Trap 1: sample size.** FID is biased upward with fewer samples. The estimated covariances carry sampling noise, and the trace terms turn noise into distance. Two independent samples from the *same* 64-dimensional Gaussian have FID 4.44 at 500 samples each, 1.09 at 2,000, 0.28 at 8,000 and 0.068 at 32,000, falling like $1/n$. That is why FID-10k and FID-50k can't be compared, and why the build's target uses 50,000 samples.

```python
def fid(a, b):
    m1, m2 = a.mean(0), b.mean(0)
    S1, S2 = np.atleast_2d(np.cov(a, rowvar=False)), np.atleast_2d(np.cov(b, rowvar=False))
    w, V = np.linalg.eigh(S1)
    r = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    cross = np.sqrt(np.clip(np.linalg.eigvalsh(r @ S2 @ r), 0, None)).sum()
    return float(((m1 - m2) ** 2).sum() + np.trace(S1) + np.trace(S2) - 2 * cross)

rng = np.random.default_rng(0)
vals = [fid(rng.normal(size=(n, 64)), rng.normal(size=(n, 64))) for n in [500, 2000, 8000]]
assert all(abs(v - r) < 0.02 * r for v, r in zip(vals, [4.44, 1.09, 0.283]))
assert abs(fid(rng.normal(size=(32000, 64)), rng.normal(size=(32000, 64))) - 0.068) < 0.01
assert abs(fid(rng.normal(0, 1, (200_000, 1)), rng.normal(1, 2, (200_000, 1))) - 2.0) < 0.02
```

**Trap 2: the reference set and the implementation.** DDPM's 3.17 is against the CIFAR-10 training set; against the test set the same samples score 5.24. The Inception port and the resizing also matter: clean-fid's README reports 11.07 with the legacy TensorFlow pipeline and 12.96 with its corrected one for the same StyleGAN2 model. A FID is only comparable when the split, the sample count and the implementation all match. The build fixes all three to match the TorchCFM paper.

## 8. How this is used in practice in 2026

The recipe that won is a **flow-matching (rectified-flow) transformer in a latent space**. An autoencoder compresses images by about 8× per side (latent diffusion's observation that most bits are imperceptible detail), a transformer in the style of DiT processes the latent patches with the time and the text conditioning injected through adaptive layer norms initialized to zero, and training uses the straight path with logit-normal time sampling and a resolution-dependent timestep shift (SD3). Sampling uses 20–50 Euler steps with classifier-free guidance, or a distilled student with 1–8 steps. The 2026 releases in the README's 🆕 section follow this pattern: FLUX.3 Klein ships both a base and a step-distilled checkpoint, MiniMax-H3 has a single transformer denoise one packed sequence of text conditioning, conditioning media, and video and audio latents, and Stable Audio 3 is a rectified-flow DiT for audio. Two research threads push back on parts of the recipe: pixel-space diffusion transformers that drop the autoencoder, and one-step generators that drop the multi-step sampler. Diffusion has also left images: discrete (masked) diffusion language models are a serious alternative to autoregressive decoding (MIT Lecture 5). On AWS, these models are ported to Trainium and Inferentia with the Neuron SDK (the 🏢 AIM123 talk walks through FLUX).

## 9. Common mistakes, and how to spot them

- **Variance for standard deviation.** $\sigma_t^2 = \beta_t$ means the noise is $\sqrt{\beta_t}z$. Symptom: samples have the right mean and almost no spread (drill 1).
- **Two different noises.** Building $x_t$ with one draw of $x_0$ and the target with another. Symptom: a loss that looks fine, even a little low, and samples smeared between the modes (drill 2). Test: $x_t + (1-t)\,\text{target}$ must equal $x_1$.
- **Off-by-one schedules.** Step $t$ lives at index $t - 1$; $\bar\alpha_0 = 1$ must be prepended for the posterior. Test with $t = 1$, where the posterior is a point mass.
- **One $t$ for the whole batch, or a $t$ that doesn't broadcast.** Reshape a `(B,)` time to `(B, 1, 1, 1)`.
- **Solver at the wrong time.** Euler evaluates at the left end of the step; Heun's second evaluation is at $t + h$, midpoint's at $t + h/2$. In diffusers' σ convention time runs backward, so $dt$ is negative.
- **Pixel conversion without clamping.** ODE samples overshoot $[-1, 1]$ slightly; casting to `uint8` without clamping wraps 256 to 0.
- **fp16 in the ODE state.** Many small increments added to a large state are rounded away in half precision; keep the state in fp32 (the diffusers scheduler upcasts for this reason).
- **Incomparable FIDs.** Different sample counts, reference splits or implementations (§7).

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **$q(x_t\mid x_0)$ and $\bar\alpha_T$.** By induction (§2.1), $x_t = \sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\epsilon$, because the sum of the scaled previous noise and the new noise has variance $\alpha_t(1-\bar\alpha_{t-1}) + \beta_t = 1 - \bar\alpha_t$. For the linear schedule $\bar\alpha_{1000} \approx 4.04\times 10^{-5}$, so $x_T$ keeps 0.6% of the signal amplitude: starting sampling from $\mathcal N(0, I)$ is consistent with training.
2. **CFM and FM have the same gradient.** Expand both squares (§4.3). The $\|v_\theta\|^2$ terms agree because $p_t$ is the mixture of the conditional paths; the cross terms agree because eq. (8) defines $u_t$ as the posterior average of $u_t(\cdot\mid x_1)$; the rest is independent of θ. So the losses differ by a constant.
3. **From a velocity prediction on the straight path:** $\hat x_1 = x_t + (1-t)v$, $\hat\epsilon = x_t - tv$, and the score is $-\hat\epsilon/(1-t) = (tv - x_t)/(1-t)$; equivalently $\nabla\log p_t = (t\,u_t(x) - x)/(1-t)$ from §5.
4. **A perfect fit memorizes.** For a finite dataset the exact marginal field (eq. 8) is a softmax-weighted pull toward the training points, and integrating it lands every sample on one of them (§4.5). Generalization comes from the network's inability to represent that field exactly: smoothness from the architecture, limited capacity and training time, and EMA.
5. **FID comparability.** With fewer samples the covariance estimates are noisier and the trace terms turn that noise into distance, so FID-10k is biased upward relative to FID-50k (§7, falling like $1/n$). The reference statistics define the target distribution: CIFAR-10 train and test differ (DDPM: 3.17 against 5.24 for the same samples), and the Inception port and resizing change the features (legacy against clean: 11.07 against 12.96 for one model). Only identical protocols are comparable.
6. **SDE extension trick.** Adding $\frac{\sigma_t^2}{2}\nabla\log p_t$ to the drift adds a flux $-\frac{\sigma_t^2}{2}\nabla p_t$ that exactly cancels the spreading term $\frac{\sigma_t^2}{2}\Delta p_t$ of the Fokker–Planck equation, so $p_t$ obeys the same continuity equation as under the ODE (§5.1).

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (diffusers `scheduling_flow_match_euler_discrete.py` at `423ab90`)</summary>

1. **Conventions.** `scale_noise` (line 234) computes `sigma * noise + (1.0 - sigma) * sample`, so diffusers' σ is the noise fraction: σ = 1 − t in Lipman's convention, σ = 1 is noise and σ = 0 is data. The model is trained to output $d x_\sigma/d\sigma = \text{noise} - \text{data}$, which is $-u_t$ in this week's notation.
2. **The Euler step.** In `step`, `dt = sigma_next - sigma` (line 513) is negative because σ decreases from 1 to 0, and `prev_sample = sample + dt * model_output` (line 520) is Euler on $dx/d\sigma$. Since $d\sigma = -dt_{\text{Lipman}}$ and the output is $-u_t$, the update is $x + h\,u_t(x)$: the same Euler step as `velocity_step`.
3. **The shift.** Lines 133 and 357 apply $\sigma' = s\sigma/(1 + (s-1)\sigma)$. With $s > 1$ every σ moves toward 1, so more of the fixed step budget is spent at high noise, where the global layout is decided; the signal-to-noise ratio at each step is divided by $s^2$ (§6). SD3 uses it because a high-resolution image keeps more recognizable signal at the same σ than a small one, so it needs more noise to reach the same difficulty. `_time_shift_exponential` (lines 655–656) with exponent 1 equals the same formula with $s = e^{\mu}$, where μ is computed from the image size when `use_dynamic_shifting` is on.
4. **`stochastic_sampling`** (lines 515–518) predicts the clean sample, $\hat x_0 = x - \sigma\,v$, then re-noises it to the next level with fresh noise, $(1 - \sigma_{\text{next}})\hat x_0 + \sigma_{\text{next}}\,\epsilon$. This discards the current sample's noise entirely. It is exact only if $\hat x_0$ were a *sample* from the posterior; a regular flow model outputs the posterior *mean*, so re-noising it gives too little variance (blurrier samples). Step-distilled models that are trained to output samples use it. Exercise 7's SDE instead keeps the marginals exact for any noise level by adding the score term.
5. **Upcasting and the terminal σ.** The step upcasts the sample to float32 (line 493) because adding many small increments `dt * model_output` to a large state in fp16 or bf16 rounds them away, and casts back (line 526) for the next model call. `set_timesteps` appends a final σ = 0 (line 386) so the last step lands exactly on the data end, $t = 1$; $N$ inference steps use $N$ model evaluations, one per σ before the terminal one.

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design model answer: product-image generation service</summary>

**Prompt recap.** Generate 1024 × 1024 lifestyle images of catalog products from a text prompt and a product photo; 1M images a day; p95 latency under 5 s; brand-safe.

1. **Requirements.** Clarify: does the product have to be pixel-exact (logos, text on packaging), or is "recognizably the product" enough? Who reviews the outputs before customers see them? Peak traffic (1M a day is about 12 per second on average; plan for 3–5× peaks). Languages of prompts. What counts as unsafe (people, competitors' brands, medical claims).
2. **Data.** Licensed photography of products in scenes; product cut-outs paired with scene images; captions written or cleaned by a vision-language model and spot-checked. De-duplicate, filter for quality and safety, and hold out products for evaluation so you measure generalization to unseen items.
3. **Model.** Start from a licensed latent rectified-flow transformer (DiT-style, text encoder plus VAE), fine-tuned to condition on the product image: encode the product photo into latent tokens and concatenate them with the image tokens (as in-context conditioning), or add an adapter. Train with the flow-matching loss, logit-normal times and the resolution shift, with condition dropout for classifier-free guidance. For pixel-exact products, composite the original cut-out and generate only the background and lighting (inpainting mode).
4. **Training.** LoRA or full fine-tune on the curated pairs; EMA weights; checkpoints scored on a fixed prompt set. Then distill to a few-step student (4–8 steps) for serving, and check that it keeps product fidelity.
5. **Evaluation.** Offline: FID or FD-DINO on a held-out set with a fixed protocol, a CLIP-style text–image score for prompt adherence, a product-fidelity score (embedding similarity between the product crop and the original, OCR on packaging text), safety classifier rates. Human side-by-side ratings before launch. Online: acceptance rate by human reviewers or sellers, and A/B tests on engagement.
6. **Serving.** A GPU or Inferentia/Trainium fleet behind a queue. Cache text and product embeddings. Batch requests of the same resolution. Use the distilled student (4–8 NFE) and fp8 or bf16 inference with the ODE state kept in fp32, the VAE decode included in the latency budget. Run the safety classifiers on the prompt and on the output; return several candidates per request and let the user pick.
7. **Cost.** Cost per image is roughly NFE × (transformer FLOPs per step) + VAE decode, divided by sustained accelerator throughput. Going from 50 steps with guidance (100 NFE) to a 4-step distilled student cuts cost about 25×. That usually decides the architecture of the service.
8. **Risks.** Hallucinated product details (wrong logo, wrong number of buttons) that mislead customers; copyright and trademark leakage from training data; unsafe or biased depictions of people; prompt injection through product titles. Mitigate with compositing for exact products, provenance metadata or watermarking on outputs, red-teaming, reviewer sampling, and a fast kill switch.

</details>
