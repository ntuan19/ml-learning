# Denoising Diffusion Probabilistic Models (DDPM)

**Jonathan Ho, Ajay Jain and Pieter Abbeel, NeurIPS 2020** · [arXiv:2006.11239](https://arxiv.org/abs/2006.11239) · Week [w18](../weeks/w18/README.md) · Exercise: `weeks/w18/exercises.py` #2 (`q_sample`, eq. 4) and #3 (`q_posterior`, eqs. 6–7)

> **Why it matters:** DDPM made diffusion models work on images. It turned a 2015 idea (learn to reverse a slow noising process) into a recipe that beat GANs on CIFAR-10 FID with a one-line loss: predict the noise. Every image, video and audio generator of the last five years descends from it, and its forward process is the "variance preserving" path you will meet again in flow matching.

## Reading map (~1.25 h with this guide)

Section numbers and titles are copied from the paper. Equations are numbered (1)–(16) in the main text (eq. 16 sits in §4.3); the two algorithms are boxed side by side in §3.2 (top of page 4 in the PDF).

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction, Fig. 2 | Read | The graphical model: a fixed forward chain q that adds noise, a learned reverse chain p_θ |
| §2 Background | Read with a pen | Eqs. (1)–(5): the reverse and forward processes, the variational bound, the closed-form marginal q(x_t\|x_0) (eq. 4), the posterior (eqs. 6–7) |
| §3 Diffusion models and denoising autoencoders | Read | The design choices, one subsection per term of the bound |
| §3.1 Forward process and L_T | Read | β_t is fixed, so L_T is a constant: nothing to learn at t = T |
| §3.2 Reverse process and L_{1:T−1} | Read carefully | σ_t² = β_t or β̃_t (eq. 8); the ε-parameterization (eqs. 9–12); Algorithm 2 is Langevin-like sampling with a learned score |
| §3.3 Data scaling, reverse process decoder, and L_0 | Skim | Pixels scaled to [−1, 1]; a discrete decoder for the last step (eq. 13) |
| §3.4 Simplified training objective | Read | Eq. (14), L_simple, which Algorithm 1 (boxed in §3.2) trains on |
| §4 Experiments (setup paragraph) | Read | T = 1000, β from 1e-4 to 0.02 linearly, a U-Net with self-attention at 16 × 16 |
| §4.1 Sample quality, Table 1 | Read | FID 3.17 on CIFAR-10 (against the training set; 5.24 against the test set) |
| §4.2 Reverse process parameterization and training objective ablation, Table 2 | Read | Why ε-prediction with L_simple wins |
| §4.3 Progressive coding, §4.4 Interpolation | Skim | Rate–distortion view; most bits go to imperceptible detail |
| §5 Related Work, §6 Conclusion, Broader Impact | Skim | The link to score matching and Langevin dynamics |
| App. A Extended derivations | Read eq. (17)–(22) if the bound in eq. (5) felt like magic | The ELBO rewritten as KL terms |
| App. B Experimental details | Skim | 35.7M-parameter CIFAR-10 model, 800k steps, batch 128, TPU v3-8, dropout 0.1, EMA 0.9999 |
| App. C, D | Skip | |

## The key idea in plain English

Take an image and add a little Gaussian noise, a thousand times. By the end it is pure noise, and every step was so small that it is easy to undo *on average*. DDPM trains one network to undo one small step, for every step. Two facts make this practical. First, you never have to simulate the chain to train: the noisy image at any step t has a closed form, a shrunken copy of the clean image plus Gaussian noise of known size (eq. 4). Second, the best guess of the previous step, given the clean image, is also Gaussian with a closed form (eqs. 6–7), so the network only has to estimate the clean image, or equivalently the noise that was added. Ho et al. found that simply regressing the added noise, with every step weighted equally (eq. 14), gives the best samples. **Analogy:** a restorer is shown a photo at a random level of fading and asked "which speckles did the fading add?". Practice that at every level of fading, and you can start from pure speckle and restore a photo that never existed, one level at a time.

## Key equations

**Forward process.** With variances $\beta_1, \dots, \beta_T$ (fixed, linear from $10^{-4}$ to $0.02$, $T = 1000$),

$$q(x_t \mid x_{t-1}) := \mathcal N\big(x_t;\ \sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\big)\tag{2}$$

**Closed-form marginal.** With $\alpha_t := 1 - \beta_t$ and $\bar\alpha_t := \prod_{s=1}^t \alpha_s$,

$$q(x_t \mid x_0) = \mathcal N\big(x_t;\ \sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t) I\big)\tag{4}$$

so $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$ with $\epsilon \sim \mathcal N(0, I)$. For the linear schedule, $\bar\alpha_{1000} \approx 4.04\times 10^{-5}$: the signal is scaled by $\sqrt{\bar\alpha_T} \approx 0.0064$, so $x_T$ is noise for all practical purposes (notes §2 derives eq. 4 by induction).

**Posterior.** Given both ends, one step back is Gaussian:

$$q(x_{t-1}\mid x_t, x_0) = \mathcal N\big(x_{t-1};\ \tilde\mu_t(x_t, x_0),\ \tilde\beta_t I\big)\tag{6}$$

$$\tilde\mu_t(x_t, x_0) := \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\,x_0 + \frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,x_t, \qquad \tilde\beta_t := \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t\tag{7}$$

with $\bar\alpha_0 = 1$, so $\tilde\beta_1 = 0$. Worked example (Exercise 1's hand case): $\beta = (0.1, 0.2, 0.3)$ gives $\bar\alpha = (0.9, 0.72, 0.504)$; at $t = 2$ with $x_0 = 1$, $x_t = 0.5$, the coefficients are $0.6776$ and $0.3194$, so $\tilde\mu_2 = 0.8374$ and $\tilde\beta_2 = 0.2 \cdot 0.1/0.28 = 1/14$.

**ε-parameterization.** Writing $x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$ into eq. (7) and letting the network predict $\epsilon$:

$$\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t, t)\Big)\tag{11}$$

**The simplified loss** (Algorithm 1 trains on it):

$$L_{\text{simple}}(\theta) := \mathbb E_{t, x_0, \epsilon}\Big[\big\|\epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\ t\big)\big\|^2\Big]\tag{14}$$

with $t$ uniform on $\{1, \dots, T\}$. **Sampling** (Algorithm 2): start from $x_T \sim \mathcal N(0, I)$ and for $t = T, \dots, 1$ set $x_{t-1} = \mu_\theta(x_t, t) + \sigma_t z$ with $z \sim \mathcal N(0, I)$ (no noise at $t = 1$) and $\sigma_t^2 = \beta_t$ or $\tilde\beta_t$; §3.2 reports that both give similar results. Note that $\sigma_t$ is a standard deviation: the `debug_ddpm_sampler` drill is what happens when you use $\beta_t$ instead of $\sqrt{\beta_t}$.

**The estimate of the clean image** used for progressive decoding:

$$x_0 \approx \hat x_0 = \big(x_t - \sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t)\big)/\sqrt{\bar\alpha_t}\tag{15}$$

This is the same conversion you implement in Exercise 4 (`kind="eps"` with $\alpha = \sqrt{\bar\alpha_t}$, $\sigma = \sqrt{1-\bar\alpha_t}$).

## What to notice in the results

- **Table 1.** L_simple gives IS 9.46 and FID 3.17 on unconditional CIFAR-10, better than the conditional BigGAN's 14.73 in the same table. Its NLL (≤ 3.75 bits/dim) is worse than the model trained on the true bound (≤ 3.70) and worse than likelihood models such as Sparse Transformer (2.80). Good samples and good likelihoods are different objectives.
- **The FID sentence in §4.1.** 3.17 is computed against the training set; against the test set it is 5.24. When you compare FIDs, the reference split matters more than most architecture changes (the Week 18 build relies on this).
- **Table 2.** Predicting $\tilde\mu$ only works with the true bound (FID 13.22); predicting $\epsilon$ with the bound and fixed variances gives 13.51, and with L_simple 3.17. Learned variances were unstable. Dropping the bound's weights shifts effort toward the hard, high-noise steps.
- **§4.3, Fig. 5 and Table 4 (App.).** Rate 1.78 bits/dim, distortion 1.97 bits/dim (an RMSE of 0.95 on the 0–255 scale): more than half the codelength describes imperceptible detail. This is the observation latent diffusion builds on.
- **App. B.** 21 training steps per second at batch 128 on a TPU v3-8, 800k steps in 10.6 h. Sampling needs 1,000 network evaluations per image, which is the cost every later paper attacks.

## 🏢 Internal pairing

[*PoA Talk: Generative AI Using Diffusion Models: Why so much excitement?*, on Broadcast](https://broadcast.amazon.com/videos/824040) 🏢: a university researcher's talk that presents diffusion models through stochastic calculus and optimal control, a good companion to §2 and to the score view in notes §5. The page shows no length; about 50 minutes by its transcript. Optional (🔥).

## Since then (as of December 2026)

- **Faster, deterministic sampling.** DDIM ([Song, Meng and Ermon 2020](https://arxiv.org/abs/2010.02502)) showed that a model trained with eq. (14) can be sampled by a deterministic, non-Markovian process with 10–50 steps; that ODE view is the probability-flow ODE of the score-SDE paper ([Song et al. 2020](https://arxiv.org/abs/2011.13456)), which unified DDPM with score matching in continuous time.
- **Better recipes.** Improved DDPM ([Nichol and Dhariwal 2021](https://arxiv.org/abs/2102.09672)) added the cosine schedule and learned variances; [Dhariwal and Nichol 2021](https://arxiv.org/abs/2105.05233) beat GANs on ImageNet with classifier guidance; classifier-free guidance ([Ho and Salimans 2022](https://arxiv.org/abs/2207.12598)) became the standard conditioning trick; EDM ([Karras et al. 2022](https://arxiv.org/abs/2206.00364)) cleaned up the design space (preconditioning, noise levels, second-order samplers).
- **Different spaces and backbones.** Latent diffusion moved the process into an autoencoder's latent space, and DiT replaced the U-Net with a transformer (both are skim cards this week).
- **Flow matching and rectified flow** ([Lipman et al. 2022](flow-matching.md), [Liu et al. 2022](https://arxiv.org/abs/2209.03003)) replaced the discrete chain with a velocity field on straight paths; SD3 ([Esser et al. 2024](https://arxiv.org/abs/2403.03206)) made rectified-flow transformers the default for large image models, and the 2026 releases in this week's 🆕 section (FLUX.3, MiniMax-H3, Stable Audio 3) are of that kind. DDPM's eq. (4) survives as one choice of Gaussian path (notes §5).
- **Fewer steps.** Progressive distillation ([Salimans and Ho 2022](https://arxiv.org/abs/2202.00512)) and consistency models ([Song et al. 2023](https://arxiv.org/abs/2303.01469); [Lu and Song 2024](https://arxiv.org/abs/2410.11081)) cut sampling to 1–4 steps. In late 2026, [Park et al.](https://arxiv.org/abs/2610.20331) argue that one-step generators can be trained more simply than the distillation pipelines suggest.
- **Back to pixels.** A [July 2026 survey of pixel-space diffusion transformers](https://arxiv.org/abs/2607.17585) and [Ning et al. (November 2026)](https://arxiv.org/abs/2611.34093) revisit DDPM's original setting, diffusion directly on pixels, at ImageNet 256 and 512.
- **Beyond images.** Discrete and masked diffusion now competes with autoregression for text ([Kuleshov et al., October 2026](https://arxiv.org/abs/2610.33391)); MIT 6.S184's Lecture 5 covers it.

## Questions

1. Derive eq. (4) from eq. (2) for $t = 2$, and state the induction step for general $t$.
2. Why is $L_T$ a constant in DDPM, and what would have to change for it to depend on $\theta$?
3. Show that eq. (11) follows from eq. (7) by substituting $x_0$ from eq. (4). What does the network's output need to be for $\mu_\theta$ to equal $\tilde\mu_t$ exactly?
4. The paper says $\sigma_t^2 = \beta_t$ is optimal when $x_0 \sim \mathcal N(0, I)$ and $\sigma_t^2 = \tilde\beta_t$ when $x_0$ is a single point. Explain both in one sentence each, and say why it barely matters at $T = 1000$.
5. L_simple drops the weights that the true bound puts on each $t$. Which steps does that up-weight or down-weight, and why does that help FID but hurt NLL (Table 1)?

<details><summary>Answers</summary>

1. $x_1 = \sqrt{\alpha_1}x_0 + \sqrt{\beta_1}\epsilon_1$ and $x_2 = \sqrt{\alpha_2}x_1 + \sqrt{\beta_2}\epsilon_2 = \sqrt{\alpha_1\alpha_2}\,x_0 + \sqrt{\alpha_2\beta_1}\,\epsilon_1 + \sqrt{\beta_2}\,\epsilon_2$. The two noise terms are independent Gaussians, so their sum is Gaussian with variance $\alpha_2\beta_1 + \beta_2 = \alpha_2(1-\alpha_1) + 1 - \alpha_2 = 1 - \alpha_1\alpha_2 = 1 - \bar\alpha_2$. Induction: if $x_{t-1} = \sqrt{\bar\alpha_{t-1}}x_0 + \sqrt{1-\bar\alpha_{t-1}}\,\epsilon$, then $x_t = \sqrt{\alpha_t\bar\alpha_{t-1}}x_0 + $ noise of variance $\alpha_t(1-\bar\alpha_{t-1}) + \beta_t = 1 - \bar\alpha_t$.
2. $L_T = D_{KL}(q(x_T\mid x_0)\,\|\,p(x_T))$ involves only the fixed forward process and the fixed prior $\mathcal N(0, I)$; with β fixed there are no parameters in it. It would depend on θ if the β_t were learned (as in variational diffusion models) or the prior were learned.
3. Substitute $x_0 = (x_t - \sqrt{1-\bar\alpha_t}\epsilon)/\sqrt{\bar\alpha_t}$ into $\tilde\mu_t$ and use $\bar\alpha_t = \alpha_t\bar\alpha_{t-1}$ and $\beta_t = 1 - \alpha_t$: the $x_t$ coefficients combine to $1/\sqrt{\alpha_t}$ and the $\epsilon$ coefficient to $-\beta_t/(\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t})$. So $\mu_\theta = \tilde\mu_t$ exactly when $\epsilon_\theta(x_t, t)$ equals the noise that produced $x_t$; since the network only sees $x_t$, the best it can do is $\mathbb E[\epsilon\mid x_t]$ (Exercise 4 and notes §3).
4. If $x_0 \sim \mathcal N(0, I)$, then $x_{t-1}$ given $x_t$ has the full forward variance β_t of uncertainty about the step; if $x_0$ is one known point, the only uncertainty left is the posterior's $\tilde\beta_t$. At $T = 1000$ the two differ only for small t (for large t, $\bar\alpha_{t-1}\approx\bar\alpha_t$, so $\tilde\beta_t \approx \beta_t$: at t = 500, $\tilde\beta_t = 0.01003$ against $\beta_t = 0.01004$ for the linear schedule), and those steps are tiny anyway.
5. The bound's weight on the ε-error is $\beta_t^2/(2\sigma_t^2\alpha_t(1-\bar\alpha_t))$, which is largest for small t. L_simple weights all t equally, so relative to the bound it down-weights the low-noise steps (imperceptible detail, which dominates the likelihood) and up-weights the high-noise steps that decide the global structure, which is what FID measures. Likelihood suffers because the fine-detail steps carry most of the bits (§4.3).

</details>
