# Adam: A Method for Stochastic Optimization · Decoupled Weight Decay Regularization (AdamW)

**Diederik P. Kingma and Jimmy Ba, ICLR 2015** · [arXiv:1412.6980](https://arxiv.org/abs/1412.6980) (v9, January 2017) · **Ilya Loshchilov and Frank Hutter, ICLR 2019** · [arXiv:1711.05101](https://arxiv.org/abs/1711.05101) (v3, January 2019) · Week [w05](../weeks/w05/README.md) · Exercise: `weeks/w05/exercises.py` #6

> **Why it matters:** Adam is the default optimizer for Transformers, and AdamW is the form everyone actually uses. The second paper found that "weight decay" in Adam had been implemented as L2 regularization, and that the two are different things for adaptive optimizers. Getting this wrong quietly changes which weights get regularized.

## Reading map (~0.75 h for both)

Section numbers and titles are copied from the papers. Adam numbers its equations (1)–(4) in §3. AdamW numbers its equations (1) and (2) in §2, (3) and (4) in §3 (which this guide skips), and the rest in its appendix, and it numbers its algorithms' lines; this guide cites Alg. 2 by line, as the paper does.

**Adam (arXiv v9)**

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Skim | Adam = momentum (first moment) + RMSProp (second moment) + bias correction |
| §2 Algorithm, with Alg. 1 | Read carefully | The update rule and its defaults $\alpha = 0.001$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$ |
| §2.1 Adam's update rule | Read | The step is bounded by about $\alpha$ and invariant to the gradient's scale: a trust region |
| §3 Initialization bias correction | Read with a pen | Eqs. (1)–(4): where $1 - \beta_2^t$ comes from |
| §4 Convergence analysis | Skip | The regret bound's proof has an error (see "Since then") |
| §5 Related work | Skim | How Adam relates to RMSProp (no bias correction) and AdaGrad ($\beta_1 = 0$, $\beta_2 \to 1$ and a step size decaying like $1/\sqrt t$) |
| §6.1–6.3 Experiments: logistic regression, multi-layer neural networks, convolutional neural networks | Skim the figures | Adam is competitive with tuned SGD with Nesterov momentum. On CIFAR-10 CNNs the gap is small |
| §6.4 Experiment: bias-correction term | Read | Without bias correction, $\beta_2$ close to 1 makes the first epochs unstable |
| §7.1 AdaMax | Skim | The $L^\infty$ variant |
| §7.2 Temporal averaging, §8 Conclusion | Skip | |

**AdamW (arXiv v3)**

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Read | The claim: L2 regularization and weight decay are equivalent for SGD but not for Adam |
| §2 Decoupling the weight decay from the gradient-based update | Read carefully | Eq. (1), Propositions 1–3, Alg. 1 (SGDW) and Alg. 2 (AdamW, line 12) |
| §3 Justification of decoupled weight decay via a view of adaptive gradient methods as Bayesian filtering | Skip | |
| §4.1 Evaluating decoupled weight decay with different learning rate schedules | Skim | Decoupled decay beats L2 with fixed, step-drop and cosine schedules, and cosine annealing is best of the three |
| §4.2 Decoupling the weight decay and initial learning rate parameters, Fig. 2 | Read | The hyperparameter heat maps: diagonal basins with L2, separable ones with decoupled decay |
| §4.3 Better generalization of AdamW, Fig. 3 | Read | AdamW gets lower test error at the same training loss |
| §4.4 AdamWR with warm restarts for better anytime performance | Skim | The cosine schedule with restarts (SGDR) applied to AdamW |
| §4.5 Use of AdamW on other datasets and architectures, §5 Conclusion and future work | Skip | |

## The key idea in plain English

**Adam** keeps two running averages per weight: the mean of recent gradients $m$ (which direction) and the mean of recent squared gradients $v$ (how loud this weight's gradients usually are). It steps along $m/\sqrt{v}$, so every weight moves by about the same amount, $\alpha$, whatever the size of its gradients. Both averages start at zero, so early on they are too small. Dividing by $1 - \beta^t$ fixes that. **AdamW** fixes how weight decay is added. The usual way adds $\lambda\theta$ to the gradient (L2 regularization), so Adam then divides the decay by $\sqrt v$ too: weights with large gradients barely decay, and weights with small gradients decay a lot. AdamW shrinks every weight by the same fraction directly, outside the adaptive step. **Analogy:** Adam is a hiker who takes steps of the same length on any slope and uses the slope only to pick the direction. L2-in-Adam is a leash toward the origin that the hiker also measures in "slope units", so on steep ground it feels weak and on flat ground it feels strong. AdamW's leash pulls the same everywhere.

## Key equations

**Adam, Alg. 1.** For each parameter (all operations element-wise), with gradient $g_t$ at step $t = 1, 2, \dots$ and $m_0 = v_0 = 0$:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t,\quad v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2,\quad \hat m_t = \frac{m_t}{1-\beta_1^t},\quad \hat v_t = \frac{v_t}{1-\beta_2^t},\quad \theta_t = \theta_{t-1} - \alpha\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}\tag{Alg. 1}$$

where $\alpha$ is the step size, $\beta_1, \beta_2 \in [0, 1)$ the decay rates of the two averages, and $\epsilon$ a small constant against division by zero.

**Bias correction (§3).** Unrolling the average,

$$v_t = (1-\beta_2)\sum_{i=1}^{t}\beta_2^{t-i}\,g_i^2\tag{1}$$

$$\mathbb{E}[v_t] = \mathbb{E}\Big[(1-\beta_2)\sum_{i=1}^{t}\beta_2^{t-i}\,g_i^2\Big]\tag{2}$$

$$= \mathbb{E}[g_t^2]\,(1-\beta_2)\sum_{i=1}^{t}\beta_2^{t-i} + \zeta\tag{3}$$

$$= \mathbb{E}[g_t^2]\,(1-\beta_2^t) + \zeta\tag{4}$$

where $\zeta = 0$ if the second moment is stationary, and small otherwise. So $v_t / (1 - \beta_2^t)$ is unbiased. At $t = 1$ with $g = 0.5$: $m_1 = 0.05$, $v_1 = 0.00025$, the uncorrected ratio $m_1/\sqrt{v_1} = 3.16$ and the corrected one is exactly 1 (notes.md §7.2).

**Weight decay as defined by Hanson and Pratt (AdamW eq. 1).**

$$\theta_{t+1} = (1-\lambda)\,\theta_t - \alpha\nabla f_t(\theta_t)\tag{1}$$

where $\lambda$ is the decay rate per step. **Proposition 1:** for plain SGD this equals L2 regularization, a loss $f_t(\theta) + \frac{\lambda'}{2}\lVert\theta\rVert^2$, with $\lambda' = \lambda/\alpha$. So with L2 the best $\lambda'$ depends on the learning rate. **Proposition 2:** for an optimizer that preconditions the gradient with a matrix $M_t \neq kI$, as Adam does, no L2 coefficient reproduces weight decay. **Proposition 3 (eq. 2):** with a fixed diagonal preconditioner $\mathrm{diag}(s)^{-1}$, decoupled decay equals an L2 penalty on $\theta \odot \sqrt{s}$: weights with historically large gradients (large $s_i$) are regularized *more* than plain L2 would.

**AdamW, Alg. 2.** Adam with L2 regularization adds the decay to the gradient on line 6; AdamW leaves line 6 alone and decays on line 12:

$$\text{line 6 (Adam + L2):}\quad g_t \leftarrow \nabla f_t(\theta_{t-1}) + \lambda\theta_{t-1}$$

$$\text{line 12 (AdamW):}\quad \theta_t \leftarrow \theta_{t-1} - \eta_t\Big(\alpha\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \lambda\,\theta_{t-1}\Big)\tag{Alg. 2}$$

where $\eta_t$ is the schedule multiplier. Note that the decay is multiplied by the schedule $\eta_t$ but *not* by $\alpha$.

**PyTorch's convention.** `torch.optim.AdamW(lr, weight_decay)` computes $\theta \leftarrow \theta - \text{lr}\cdot\text{weight\_decay}\cdot\theta$, then the Adam step. With $\text{lr} = \eta_t\alpha$, that is the paper's line 12 with $\lambda = \alpha\cdot\text{weight\_decay}$. So PyTorch's `weight_decay` is the paper's $\lambda/\alpha$: the default 0.01 at lr $10^{-3}$ is $\lambda = 10^{-5}$ per step. `torch.optim.Adam(weight_decay=...)` is line 6, the L2 version. Exercise 6 implements both and checks them against PyTorch.

**Worked example: who gets decayed.** Two weights start at $\theta = 1$, with loss gradients of random sign and size 1 and 0.001. Run 2,000 steps at lr $10^{-3}$ and weight decay 0.1. With AdamW, both shrink by the same factor $(1 - 10^{-4})^{2000} \approx 0.82$ and end near 0.82, give or take about 0.04 (the random walk of 2,000 gradient steps of size about $\alpha$). With Adam + L2, the large-gradient weight also ends near 0.82, but the small-gradient weight falls to about 0.02. Its gradient is mostly the decay term $0.1\,\theta$, and Adam normalizes that to a full step of size $\alpha$ toward zero.

## What to notice in the results

- **Adam §6.4, Fig. 4: bias correction matters when $\beta_2$ is close to 1.** On a VAE with $\beta_2 \in \{0.99, 0.999, 0.9999\}$, removing the correction (which gives RMSProp with momentum) makes training unstable in the first epochs, and the best results use $\beta_2$ close to 1 *with* the correction.
- **Adam §6.3, Fig. 3: CNNs.** On a CIFAR-10 CNN, Adam and SGD with Nesterov momentum both lower the *training cost* much faster than AdaGrad, with Adam marginally ahead. These are training curves only. Test error is where Adam later looked worse than SGD on image classification, and that is the gap AdamW addressed.
- **AdamW §4.2, Fig. 2: read the shape of the basins.** For SGD with L2 and Adam with L2, the good settings lie on a diagonal in the (learning rate, decay) plane: change one and you must change the other. With SGDW and AdamW the basin is closer to a rectangle, so you can tune the two separately. Adam with L2 was no better than Adam with no regularization at all.
- **AdamW §4.3, Fig. 3: generalization, not just optimization.** At the same training loss, AdamW has lower test error than Adam with L2, so the gain isn't only faster convergence. §4.4 reports a 15% relative improvement in test error over Adam at the default learning rate on CIFAR-10 and ImageNet 32 × 32.
- **The lasting legacy is the convention.** "AdamW, weight decay 0.1, cosine schedule with warmup" became the default recipe for Transformers (Week 9). Remember that each library defines "weight decay" its own way (question 4).

## 🏢 Internal pairing

AGI M* Reading Group, [*Nov 6 2025 - Cautious Weight Decay*](https://broadcast.amazon.com/videos/1744023) 🏢 on Broadcast: a reading-group discussion of the 2025 paper below, which changes AdamW's decay by one line. It covers the rule (decay a coordinate only when the update and the weight have the same sign), why that leaves the original loss unchanged instead of adding a penalty, and the reported gains across model sizes and optimizers without retuning. The page shows no length; the transcript suggests about 30 minutes. It is 🔥 optional this week: read this guide first.

## Since then (as of December 2026)

- **Adam's convergence proof was wrong.** Reddi, Kale and Kumar, [*On the Convergence of Adam and Beyond*](https://arxiv.org/abs/1904.09237) (ICLR 2018), give a simple convex problem where Adam doesn't converge. The exponential average forgets rare large gradients too quickly. Their AMSGrad keeps the running maximum of $v$. In practice Adam with a warmup is still the default.
- **Lion.** Chen et al., [*Symbolic Discovery of Optimization Algorithms*](https://arxiv.org/abs/2302.06675) (2023), found by program search an optimizer that steps along the *sign* of an interpolated momentum: every coordinate moves by the same amount, and only one moment is stored. It keeps AdamW's decoupled decay.
- **How to set AdamW's weight decay.** Wang and Aitchison, [*How to set AdamW's weight decay as you scale model and dataset size*](https://arxiv.org/abs/2405.13698) (ICML 2025), show that AdamW's weights are an exponential moving average of recent updates, with a timescale of $1/(\text{lr}\cdot\text{weight\_decay})$ steps. The best timescale, measured in epochs, stays roughly constant, so the decay should fall as the dataset grows.
- **Cautious Weight Decay.** Chen et al., [*Cautious Weight Decay*](https://arxiv.org/abs/2510.12402) (October 2025), apply decay only where the update and the weight agree in sign. It is a drop-in change for AdamW, Lion and Muon that improved language-model and ImageNet results without new hyperparameters.
- **AdamW's fixed points can be unstable.** Su, Chen and Liu, [*A Stability Analysis of AdamW*](https://arxiv.org/abs/2611.11526) (November 2026), show that AdamW's fixed points are the stationary points of a constrained, regularized problem, but that some are unstable even in one dimension: the iterates can oscillate forever instead of converging. They propose a modification that converges.
- **Beyond element-wise preconditioning.** Muon orthogonalizes each weight matrix's update instead of scaling each coordinate. You meet it in Week 9.

## Questions

1. With $\beta_1 = 0.9$ and $\beta_2 = 0.999$ and no bias correction, how large is Adam's first step relative to $\alpha$ for a constant gradient? Which of the two averages causes the problem, and why does $\beta_2$ close to 1 make it worse?
2. §2.1 says Adam's step is invariant to rescaling the gradient. Prove it (ignore $\epsilon$). Give one practical benefit and one way it can hurt.
3. Prove Proposition 1 for plain SGD (no momentum): one step of weight decay $\lambda$ equals one step on $f + \frac{\lambda'}{2}\lVert\theta\rVert^2$ with $\lambda' = \lambda/\alpha$. Then explain in one paragraph why the same argument fails for Adam.
4. A paper reports "AdamW with $\alpha = 3\times 10^{-4}$ and $\lambda = 3\times 10^{-5}$" in the notation of Alg. 2. What `weight_decay` do you pass to `torch.optim.AdamW`? What happens to the decay per step when your cosine schedule lowers the learning rate, in PyTorch and in the paper?
5. Why does Adam + L2 hardly regularize the weights that have large gradients? Use the worked example above, and say what Proposition 3 implies AdamW does instead.

<details><summary>Answers</summary>

1. For a constant gradient $g$: $m_1 = 0.1g$ and $v_1 = 0.001g^2$, so $m_1/\sqrt{v_1} = 0.1/\sqrt{0.001} = 3.16$: the first step is 3.16 $\alpha$. In general the uncorrected step is $\alpha(1 - 0.9^t)/\sqrt{1 - 0.999^t}$. Both averages are biased toward zero, but the denominator's bias lasts much longer: $1 - 0.9^t$ is 0.88 by step 20, while $1 - 0.999^t$ is still 0.095 at step 100. So the step *grows* after step 1, to about 6.6 $\alpha$ at step 12, is still 3.2 $\alpha$ at step 100 and 1.26 $\alpha$ at step 1,000, and approaches $\alpha$ only after a few thousand steps. The closer $\beta_2$ is to 1, the smaller and longer-lived the denominator's bias, so the early steps are larger for longer. That is the instability in the first epochs that §6.4 reports.
2. Replace $g$ by $cg$ with $c > 0$: $m \to cm$, $v \to c^2 v$, so $\hat m/\sqrt{\hat v} \to cm/(c\sqrt v)$, unchanged. Benefit: you can pick $\alpha$ by how far the weights should move per step, without knowing the gradient's scale, and multiplying the loss by a constant (as fp16 loss scaling does) doesn't change training. Harm: Adam can't tell a tiny, noise-level gradient from a meaningful one. Near a flat region or with very small consistent gradients, it still takes steps of size about $\alpha$, which is one reason a small $\epsilon$ and learning-rate decay matter.
3. On $f + \frac{\lambda'}{2}\lVert\theta\rVert^2$ SGD steps $\theta \leftarrow \theta - \alpha(\nabla f + \lambda'\theta) = (1 - \alpha\lambda')\theta - \alpha\nabla f$, which is eq. (1) when $\alpha\lambda' = \lambda$. For Adam, the L2 term $\lambda'\theta$ enters $g$ before the division by $\sqrt{\hat v}$, so the effective decay of coordinate $i$ is about $\alpha\lambda'\theta_i/\sqrt{\hat v_i}$. It depends on each weight's gradient history, so no single $\lambda'$ gives the same shrink factor $(1-\lambda)$ for every weight (Proposition 2). The momentum also mixes the decay into later steps.
4. `weight_decay` $= \lambda/\alpha = 3\times10^{-5}/3\times10^{-4} = 0.1$, the common Transformer setting. PyTorch decays by $\text{lr}_t\cdot\text{weight\_decay}$ per step, so the decay follows the schedule. In the paper's Alg. 2 it is $\eta_t\lambda$, and $\eta_t$ is the same schedule multiplier, so the two agree: the decay per step falls with the learning rate. (A library that decays by a fixed $\lambda$ regardless of the schedule would not match.)
5. With L2, the decay term $\lambda\theta$ is added to the gradient, and Adam divides the sum by $\sqrt{\hat v}$. For a weight with large gradients, $\sqrt{\hat v}$ is large, so the decay is divided by a large number. For a weight with tiny gradients, the decay term *is* most of its gradient, so Adam normalizes it into a full step of size $\alpha$ toward zero. In the example, the small-gradient weight collapses to 0.02 while the large-gradient weight barely notices the decay. AdamW shrinks every weight by the same factor $(1 - \text{lr}\cdot\text{weight\_decay})$. Proposition 3 says that, relative to L2, this regularizes the large-gradient weights *more*: the equivalent penalty is on $\theta \odot \sqrt s$.

</details>
