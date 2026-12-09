# Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift

**Sergey Ioffe and Christian Szegedy, ICML 2015** · [arXiv:1502.03167](https://arxiv.org/abs/1502.03167) (v3, March 2015) · Week [w05](../weeks/w05/README.md) · Exercise: `weeks/w05/exercises.py` #4 (and debug drill D1)

> **Why it matters:** BN let networks train with learning rates 5–30 times higher, cut the training steps for an ImageNet model by 14×, and made deep CNNs much less sensitive to initialization. It is also the layer that behaves differently in training and inference, and that difference causes some of the most common silent bugs in deep learning.

## Reading map (~0.75 h)

Section numbers and titles are copied from the paper (arXiv v3). The paper numbers no equations, so this guide cites its two algorithms and its sections.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Skim | Defines *internal covariate shift*: each layer's input distribution keeps changing as the layers before it train |
| §2 Towards Reducing Internal Covariate Shift | Skim | Why normalizing outside the gradient step fails (the bias $b$ blows up), and why full whitening is too expensive |
| §3 Normalization via Mini-Batch Statistics, with Alg. 1 | Read carefully | Normalize each feature over the mini-batch, then scale and shift with learned $\gamma$, $\beta$. The backprop formulas are here |
| §3.1 Training and Inference with Batch-Normalized Networks, with Alg. 2 | Read carefully | Population statistics at inference, the unbiased variance, and folding BN into one affine map (Exercise 4) |
| §3.2 Batch-Normalized Convolutional Networks | Read | Statistics per channel over the batch *and* the spatial positions; the layer's bias becomes redundant |
| §3.3 Batch Normalization enables higher learning rates | Read with a pen | Scale invariance: $\mathrm{BN}(Wu) = \mathrm{BN}((aW)u)$ and the $1/a$ gradient (notes.md §5.4) |
| §3.4 Batch Normalization regularizes the model | Read | The noise from the other examples in the batch acts as a regularizer, so dropout can be reduced |
| §4.1 Activations over time | Skim | MNIST: Fig. 1 shows the inputs to a sigmoid stay stable with BN |
| §4.2 ImageNet classification: §4.2.1 Accelerating BN Networks | Read | The recipe changes that BN makes possible (higher LR, no dropout, less L2, faster decay) |
| §4.2.2 Single-Network Classification, Fig. 2 and Fig. 3 | Read | Steps to reach Inception's accuracy |
| §4.2.3 Ensemble Classification | Skim | 4.9% top-5 validation error, beating the estimated human rate |
| §5 Conclusion | Skip | |

## The key idea in plain English

A layer is easiest to train when its inputs are centered and scaled the same way every step. BN enforces that inside the network: for each feature (each channel, for convs), subtract the mini-batch mean and divide by the mini-batch standard deviation. Then it gives the layer back its freedom with a learned scale $\gamma$ and shift $\beta$, so it can still represent the identity, or anything else it needs. Because the statistics come from the batch, the normalization is part of the computation graph, and the gradient knows about it. At inference there may be no batch, so BN switches to fixed averages collected during training. **Analogy:** a sound engineer who sets every microphone to the same level before the mix, while the band can still ask for "more guitar" through $\gamma$ and $\beta$. During the concert (inference) the levels are locked at the values from the rehearsals.

## Key equations

**Alg. 1, the BN transform**, over a mini-batch $\mathcal B = \{x_1, \dots, x_m\}$ of one feature's values:

$$\mu_\mathcal{B} = \frac1m\sum_{i=1}^m x_i,\qquad \sigma^2_\mathcal{B} = \frac1m\sum_{i=1}^m (x_i - \mu_\mathcal{B})^2,\qquad \hat x_i = \frac{x_i - \mu_\mathcal{B}}{\sqrt{\sigma^2_\mathcal{B} + \epsilon}},\qquad y_i = \gamma\hat x_i + \beta\tag{Alg. 1}$$

where $\epsilon$ is a small constant for numerical stability, and $\gamma$, $\beta$ are learned, one pair per feature. Note the *biased* variance ($1/m$).

**Alg. 2, inference** (lines 8–11). After training, average over training batches of size $m$:

$$\mathrm{E}[x] \leftarrow \mathrm{E}_\mathcal{B}[\mu_\mathcal{B}],\qquad \mathrm{Var}[x] \leftarrow \frac{m}{m-1}\,\mathrm{E}_\mathcal{B}[\sigma^2_\mathcal{B}],\qquad y = \frac{\gamma}{\sqrt{\mathrm{Var}[x]+\epsilon}}\,x + \Big(\beta - \frac{\gamma\,\mathrm{E}[x]}{\sqrt{\mathrm{Var}[x]+\epsilon}}\Big)\tag{Alg. 2}$$

The last formula is a fixed affine map, so it can be folded into the conv or linear layer before it: Exercise 4. PyTorch tracks the averages with an exponential moving average instead, $\text{running} \leftarrow (1-\text{momentum})\,\text{running} + \text{momentum}\cdot\text{batch stat}$ with momentum 0.1 by default, and uses the unbiased variance $\frac{m}{m-1}\sigma^2_\mathcal B$ for `running_var`, as Alg. 2 does.

**§3.2, convolutional layers.** One $(\gamma, \beta)$ per channel; for a batch of $m$ feature maps of size $p \times q$, the statistics run over $m' = m\cdot p\cdot q$ values. The layer's bias $b$ is cancelled by the mean subtraction, so it can be dropped: $\beta$ takes its role. That is why `Conv2d(..., bias=False)` comes before `BatchNorm2d`.

**§3.3, scale invariance.** For a scalar $a > 0$,

$$\mathrm{BN}(Wu) = \mathrm{BN}((aW)u),\qquad \frac{\partial\,\mathrm{BN}((aW)u)}{\partial u} = \frac{\partial\,\mathrm{BN}(Wu)}{\partial u},\qquad \frac{\partial\,\mathrm{BN}((aW)u)}{\partial (aW)} = \frac1a\cdot\frac{\partial\,\mathrm{BN}(Wu)}{\partial W}\tag{§3.3}$$

where $W$ is the weight of the layer feeding BN and $u$ its input (ignoring $\epsilon$). Larger weights get smaller gradients, so the weight norm stabilizes itself. Notes §5.4 draws the consequence the paper doesn't: weight decay on such weights changes the *effective* learning rate.

**Worked example.** A batch of one feature, $x = (1, 2, 3, 6)$, with $\gamma = 2$, $\beta = 1$, $\epsilon = 0$. Then $\mu = 3$, $\sigma^2 = (4 + 1 + 0 + 9)/4 = 3.5$, $\sigma = 1.871$, $\hat x = (-1.069, -0.535, 0, 1.604)$ and $y = (-1.138, -0.069, 1, 4.207)$. The running variance PyTorch stores for this batch is the unbiased $14/3 = 4.667$, not 3.5.

## What to notice in the results

- **Fig. 2 and Fig. 3 (§4.2.2): the speed-up.** Inception needs $31.0\cdot 10^6$ steps to reach 72.2% single-crop accuracy. BN-Baseline (just adding BN) needs $13.3\cdot 10^6$. BN-x5 (5× the learning rate plus the §4.2.1 changes) needs $2.1\cdot 10^6$, 14 times fewer, and peaks at 73.0%. BN-x30 is slower at first but reaches 74.8%.
- **BN-x5-Sigmoid reaches 69.8%.** Without BN the same sigmoid network stayed at chance. Normalization is what makes saturating units trainable at that depth.
- **§4.2.1 changes the whole recipe, not one layer.** Higher learning rate, dropout removed, L2 weight decay reduced 5×, learning-rate decay 6× faster, local response normalization removed, more thorough shuffling, fewer photometric distortions. When you compare "with and without BN", compare tuned recipes, not one switch.
- **§4.2.3: the ensemble** of six BN-Inception networks reaches 4.9% top-5 validation error (4.82% on the test server), better than the previous best and the estimated human error.
- **What the paper does not show** is that reducing internal covariate shift is *why* BN works. It is a hypothesis, and later work (below) tested it.

## 🏢 Internal pairing

No reading-group recording of this paper was found (searched 2026-12-08 on Broadcast for the paper's title and "batch normalization"). The MLU *Deep Learning 2*, Lecture 2 recording on [Broadcast](https://broadcast.amazon.com/videos/610162) 🏢 covers BN in its second half: where BN goes (after the affine map, before the activation) and how to use the PyTorch layer instead of a hand-written one. The recording has no timestamps.

## Since then (as of December 2026)

- **Is it really covariate shift?** Santurkar, Tsipras, Ilyas and Madry, [*How Does Batch Normalization Help Optimization?*](https://arxiv.org/abs/1805.11604) (NeurIPS 2018), add noise after BN layers so that the input distributions shift *more*, and training still works. They argue that BN works by making the loss and its gradients smoother, which allows larger steps.
- **Normalizing without the batch.** Ba, Kiros and Hinton, [*Layer Normalization*](https://arxiv.org/abs/1607.06450) (2016), normalize over the features of one example. That is the default in Transformers and RNNs. Wu and He, [*Group Normalization*](https://arxiv.org/abs/1803.08494) (ECCV 2018), normalize over groups of channels, and at batch size 2 their ResNet-50 has 10.6% lower ImageNet error than with BN. You implement both in A2 Q1 and Q3.
- **Without any normalization.** Brock, De, Smith and Simonyan, [*High-Performance Large-Scale Image Recognition Without Normalization*](https://arxiv.org/abs/2102.06171) (2021), replace BN with careful scaling and adaptive gradient clipping (NFNets) and match EfficientNet-B7 while training up to 8.7× faster.
- **BN's hidden traps.** Wu and Johnson, [*Rethinking "Batch" in BatchNorm*](https://arxiv.org/abs/2105.07576) (2021), catalogue the ways the "batch" causes trouble: the moving-average statistics lag the weights (they recompute "precise" statistics after training), and train-test inconsistency, domain shift and information leaks between examples in the batch.
- **Scale invariance, weight decay and loss spikes (2026).** Li, Zhou and Xu, [*Weight-norm Criticality*](https://arxiv.org/abs/2607.21005) (July 2026), show that weight decay keeps shrinking the norm of scale-invariant weights until the loss gets sharp and spikes. Amin, Chang and Khanna, [*When Does Scale-Invariant Optimization Become Unstable?*](https://arxiv.org/abs/2609.09116) (September 2026), derive an exact discrete-time law for how the learning-rate schedule and weight decay set the effective step through the weight norm. Both build directly on §3.3.

## Questions

1. Why does BN learn $\gamma$ and $\beta$ at all, if the point is to normalize? Give the paper's sigmoid example.
2. Show that the gradient $\partial\ell/\partial x_i$ that BN passes back sums to zero over the batch and is orthogonal to $\hat x$ (ignore $\epsilon$). Why must that be true without doing any algebra?
3. Using §3.3, explain why weight decay on a conv layer that feeds a BN layer acts like a learning-rate schedule rather than a regularizer on what the network computes.
4. A model scores 93% when you evaluate with batch size 500 but 30% with batch size 1. Which line of Alg. 2 did the code skip, and why does the batch size change the result?
5. Santurkar et al. made internal covariate shift *worse* and BN still helped. What did they do, and what explanation did they propose instead?

<details><summary>Answers</summary>

1. Normalizing alone limits what a layer can represent. The paper's example: normalized inputs to a sigmoid sit near 0, in its almost linear region, so the nonlinearity would be wasted. With $y = \gamma\hat x + \beta$, setting $\gamma = \sqrt{\sigma^2 + \epsilon}$ and $\beta = \mu$ recovers the original activation, so BN can represent the identity (§3). The network decides how much normalization it wants; what BN changes is the *parameterization* that the optimizer sees.
2. The closed form (notes.md, gate answer 3) is $\frac{\partial\ell}{\partial x_i} = \frac{\gamma}{m\sigma}\big(m g_i - \sum_j g_j - \hat x_i\sum_j g_j\hat x_j\big)$ with $g_i = \partial\ell/\partial y_i$. Summing over $i$ uses $\sum_i \hat x_i = 0$; multiplying by $\hat x_i$ and summing uses $\sum_i \hat x_i^2 = m$. Both give 0. Without algebra: BN's output doesn't change if you add a constant to every $x_i$ or (ignoring $\epsilon$) multiply them all by $c > 0$. So moving $x$ along $(1, \dots, 1)$ or along $x - \mu$ cannot change the loss, and the gradient has no component in those two directions. A2 Q1's "alternative backward pass" is this formula.
3. The layer's output doesn't depend on $\lVert W\rVert$, so decaying $W$ doesn't change the function. It changes the dynamics: the gradient is orthogonal to $W$ and scales like $1/\lVert W\rVert$, so one step turns $W$ by an angle of about $\eta\lVert\nabla\rVert/\lVert W\rVert$, with $\lVert\nabla\rVert \propto 1/\lVert W\rVert$: about $\eta/\lVert W\rVert^2$. Weight decay shrinks $\lVert W\rVert$, which raises the effective learning rate; gradient steps grow $\lVert W\rVert$, which lowers it. Their balance sets an equilibrium step size. The 2026 papers above show that too much decay pushes it past a stability boundary.
4. The code evaluates in training mode, so BN normalizes with the current batch's statistics instead of the population statistics of Alg. 2 (lines 8–11). With 500 test images the batch statistics are close to the population's. With one image, each channel is normalized by that image's own mean and variance over its pixels, which erases whatever differs between images in a channel's overall level, such as brightness or a color tint (in D1 that is the class signal itself). Each prediction also depends on which other images share the batch, dropout stays on, and every evaluation overwrites the running statistics. The fix is `model.eval()` for the evaluation, then restoring the previous mode (debug drill D1).
5. They added random noise with a non-zero mean and non-unit variance, changing at every step, after each BN layer, so each layer's input distribution shifted more than in a network without BN. The "noisy BN" network trained almost as well as standard BN, and much better than no BN. Their explanation: BN makes the loss landscape smoother. The loss and its gradient change more slowly along the step (better Lipschitz and smoothness constants), so the gradient is a more reliable guide and larger learning rates are safe.

</details>
