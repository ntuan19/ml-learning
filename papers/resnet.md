# Deep Residual Learning for Image Recognition

**Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun, CVPR 2016** · [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) (v1, December 2015) · Week [w05](../weeks/w05/README.md) · Exercise: `weeks/w05/exercises.py` #8

> **Why it matters:** Before this paper, adding layers to a plain network made even its *training* error worse. Residual connections fixed that, took ImageNet networks from about 20 to 152 layers, and became part of almost every deep model since, Transformers included.

## Reading map (~0.75 h)

Section numbers and titles are copied from the paper. The paper numbers only two equations, Eqn. (1) and Eqn. (2).

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction, with Fig. 1 | Read | The *degradation problem*: a 56-layer plain net has higher training error on CIFAR-10 than a 20-layer one, so this is not overfitting |
| §2 Related Work | Skip | |
| §3.1 Residual Learning | Read carefully | Why learning $F(x) = H(x) - x$ is easier: driving weights to zero gives the identity |
| §3.2 Identity Mapping by Shortcuts | Read | Eqns. (1) and (2): the identity and the projection shortcut |
| §3.3 Network Architectures, with Fig. 3 | Read | Plain vs residual nets, and the shortcut options (A) zero padding and (B) projection when the shape changes |
| §3.4 Implementation | Skim | The training recipe: BN after every conv, SGD with momentum 0.9, weight decay 1e-4, no dropout |
| §4.1 ImageNet Classification: Plain Networks, Residual Networks, Table 2, Fig. 4 | Read | The main result, and why the authors don't blame vanishing gradients |
| §4.1 Identity vs. Projection Shortcuts, Table 3 | Read | Options A, B and C: projections are not essential |
| §4.1 Deeper Bottleneck Architectures, Fig. 5 | Skim | The 1×1–3×3–1×1 block of ResNet-50/101/152 |
| §4.2 CIFAR-10 and Analysis, Table 6, Fig. 6, Fig. 7 | Read with a pen | Exercise 8 builds this network. Fig. 7 shows the residual functions stay small |
| §4.3 Object Detection on PASCAL and MS COCO | Skip | The features transfer: +6.0 points of COCO mAP over VGG-16 |

## The key idea in plain English

Stacking more layers should never hurt, because the extra layers could just learn the identity. In practice, plain networks found that hard: a deeper plain net trained *worse*. So don't ask a block to learn its whole output $H(x)$. Ask it to learn the *change* $F(x) = H(x) - x$, and add the input back. If the best thing a block can do is nothing, its weights only need to go to zero. Gradients also flow straight back through the additions, so every block gets a direct signal from the loss. **Analogy:** editing a draft instead of rewriting it from memory each time. Each block is an editor who passes the text on with a few changes in the margin. If an editor has nothing to add, the text goes through untouched.

## Key equations

**The residual block (Eqn. 1).**

$$y = \mathcal{F}(x, \{W_i\}) + x\tag{1}$$

where $x$ and $y$ are the input and output of the block, of the same shape, and $\mathcal{F}$ is the residual function: here two 3 × 3 conv layers with BN and a ReLU between them, $\mathcal{F} = W_2\,\sigma(W_1 x)$ in the paper's simplified notation, with $\sigma$ the ReLU. A second ReLU comes after the addition. The addition is element-wise, channel by channel.

**The projection shortcut (Eqn. 2).** When the block changes the shape (stride 2, more channels),

$$y = \mathcal{F}(x, \{W_i\}) + W_s x\tag{2}$$

where $W_s$ is a linear projection (a 1 × 1 conv with the block's stride) that matches the dimensions. Option (A) instead subsamples $x$ and pads the new channels with zeros, which adds no parameters. That is the option the CIFAR-10 networks use, and the one in Exercise 8.

**Why gradients survive (not in the paper, but it is the point).** Write block $l$ as $x_{l+1} = x_l + \mathcal F_l(x_l)$ and ignore the ReLU after the addition. The chain rule through $L$ blocks gives

$$\frac{\partial x_L}{\partial x_0} = \prod_{l=0}^{L-1}\Big(I + \frac{\partial \mathcal F_l}{\partial x_l}\Big) = I + \sum_l \frac{\partial \mathcal F_l}{\partial x_l} + \dots$$

The identity term means the loss gradient reaches every layer directly, whatever the other terms do. In a plain net the product has no $I$ in it, and a product of 50 matrices with norms below one shrinks fast. He et al.'s follow-up (below) makes this exact by removing the ReLU after the addition.

**Shape walk-through: ResNet-20 for CIFAR-10 (§4.2).** The network has $6n + 2$ weighted layers, here $n = 3$:

```
input 3×32×32
stem    conv3×3 3→16, BN, ReLU                       16×32×32
stage 1 3 blocks 16→16                                16×32×32
stage 2 3 blocks, first 16→32 with stride 2           32×16×16   shortcut: x[:, :, ::2, ::2] + 16 zero channels
stage 3 3 blocks, first 32→64 with stride 2           64×8×8     shortcut: x[:, :, ::2, ::2] + 32 zero channels
head    global average pool → linear 64→10            10
```

It has 269,722 parameters, the paper's "0.27M". Your Exercise 8 model must match that count exactly (notes.md §6 adds it up).

## What to notice in the results

- **Table 2 is the whole story in four numbers.** ImageNet top-1 error (10-crop): plain-18 27.94, plain-34 28.54, ResNet-18 27.88, ResNet-34 25.03. Going deeper hurts the plain net and helps the residual one, with *the same* parameters, because option A adds none.
- **Fig. 1 and Fig. 6 (left) plot training error.** The deeper plain net is worse on the training set itself, so this is an optimization problem, not overfitting. §4.1 argues it isn't vanishing gradients either: the plain nets use BN, and the authors checked that the backward gradients had healthy norms.
- **Table 3: shortcuts don't need parameters.** For ResNet-34, A (zero padding) 25.03, B (projection only where the shape changes) 24.52, C (projections everywhere) 24.19. The small gaps say identity shortcuts are enough, which matters for the bottleneck blocks.
- **Table 6: depth helps, up to a point.** CIFAR-10 test error: ResNet-20 8.75, ResNet-32 7.51, ResNet-44 7.17, ResNet-56 6.97, ResNet-110 6.43 (mean 6.61 ± 0.16 over 5 runs), ResNet-1202 7.93. The 1202-layer net reaches under 0.1% training error, so its worse test error is overfitting: 19.4M parameters for 50k images, with no dropout.
- **Fig. 7: the residual functions are small.** The standard deviation of each 3 × 3 layer's output (after BN, before the addition) is smaller in ResNets than in plain nets, and smaller still in deeper ResNets. Each block nudges the signal. That supports §3.1 and is why initializing each block's last BN scale to zero (so every block starts as the identity) works well.
- **A first warmup.** For ResNet-110, a learning rate of 0.1 was "slightly too large to start converging", so the authors trained at 0.01 until the training error fell below 80% (about 400 iterations), then switched to 0.1. Week 5's schedules (notes.md §8) grow out of this.

## 🏢 Internal pairing

No reading-group recording of this paper was found (searched 2026-12-08 on Broadcast for the paper's title, "ResNet" and "residual"). The nearest internal material is the MLU *Deep Learning 2*, Lecture 2 recording on [Broadcast](https://broadcast.amazon.com/videos/610162) 🏢, a class on modern CNN architectures (AlexNet, VGG, Inception, batch normalization and ResNet). Its ResNet segment is near the end. The recording has no timestamps, so the README time-boxes it.

## Since then (as of December 2026)

- **Pre-activation blocks.** He, Zhang, Ren and Sun, [*Identity Mappings in Deep Residual Networks*](https://arxiv.org/abs/1603.05027) (ECCV 2016), move BN and ReLU before each conv so that nothing sits on the shortcut path. Then $x_L = x_l + \sum_{i=l}^{L-1}\mathcal F_i(x_i)$ holds exactly, and a 1001-layer ResNet reaches 4.62% error on CIFAR-10. Transformers' "pre-norm" blocks are the same idea.
- **Better training, same network.** Wightman, Touvron and Jégou, [*ResNet strikes back*](https://arxiv.org/abs/2110.00476) (2021), train a plain ResNet-50 to 80.4% ImageNet top-1 with a modern recipe (longer training, Mixup and CutMix, the LAMB optimizer, a binary cross-entropy loss), against 76.1% for the standard PyTorch model. Much of what later papers credited to new architectures was training recipe.
- **The ConvNet modernized.** Liu et al., [*A ConvNet for the 2020s*](https://arxiv.org/abs/2201.03545) (CVPR 2022), turn a ResNet into ConvNeXt step by step (larger kernels, depthwise convs, LayerNorm, fewer activations) and compete with Swin Transformers.
- **The residual stream.** Every Transformer block is $x + \mathrm{Attn}(\mathrm{LN}(x))$, then $x + \mathrm{MLP}(\mathrm{LN}(x))$: Eqn. (1) with pre-activation. Weeks 7–11 build on it.
- **Are residual nets ODE solvers?** $x + f(x)$ is one Euler step. Ivars Grimalt, [*What Extra Euler Steps Reveal About Residual Networks*](https://arxiv.org/abs/2612.06303) (December 2026), apply each trained block $R$ times with step $1/R$ and lose less than one ImageNet point at 128-fold refinement, while interpolating between neighboring blocks costs 8–23 points. Each block acts like its own small ODE, not a slice of one smooth flow.

## Questions

1. Fig. 1 shows a 56-layer plain net with higher *training* error than a 20-layer one. Why does that rule out overfitting, and what argument does §4.1 give against vanishing gradients?
2. Why does the residual form make the identity easy to learn? What would a plain block have to learn to be the identity, and why is that hard with ReLUs and BN in it?
3. Count the parameters that option B would add to ResNet-20 on CIFAR-10 (projections only where the shape changes, without BN on the projections). Then explain why the paper's Table 3 argues that option A is good enough.
4. Write $\partial x_L/\partial x_0$ for a stack of residual blocks without the post-addition ReLU, and compare it with a plain stack. Why does the identity term matter more for a 100-layer net than for a 10-layer one?
5. ResNet-1202 has a lower training error than ResNet-110 but a higher test error. What is going on, and what in Fig. 7 tells you that most of its blocks do very little?

<details><summary>Answers</summary>

1. Overfitting means low training error and high test error. Here the deeper net is worse on the training set itself, even though it could copy the 20-layer net and set the extra layers to the identity. So the optimizer fails to find a solution that exists. Vanishing gradients: the plain nets use BN, which keeps the forward signals at non-zero variance, and the authors checked that the backward gradients had healthy norms. They conjecture instead that deep plain nets converge exponentially slowly.
2. With $y = \mathcal F(x) + x$, the identity is $\mathcal F = 0$: weight decay and small initial weights already pull toward it. A plain block must learn $W_2\,\sigma(W_1 x) = x$ exactly through a ReLU, which zeroes half its input, and through BN, which re-normalizes the signal. Approximating the identity that way needs special, finely balanced weights. With the residual form, any block that isn't useful can fade out.
3. Two projections, each a 1 × 1 conv: 16 → 32 has $16 \cdot 32 = 512$ weights and 32 → 64 has $32 \cdot 64 = 2{,}048$, so 2,560 extra (2,752 with a BN on each projection), about 1% of 269,722. Table 3 shows that on ResNet-34 the gain from B over A is 0.5 points of top-1 and C over B another 0.3. The paper credits B's small gain to the zero-padded channels of A, which do no residual learning. The gaps are small next to the 3.5-point gap between plain-34 and ResNet-34, so the shortcuts' benefit doesn't come from their parameters.
4. $\partial x_L/\partial x_0 = \prod_l (I + J_l)$ with $J_l = \partial \mathcal F_l/\partial x_l$. Expanded, it is $I + \sum_l J_l + \sum_{l<m} J_m J_l + \dots$: the identity plus paths through any subset of blocks. A plain stack gives $\prod_l J_l$, only the longest path. If each $\lVert J_l\rVert \approx 0.9$, that product shrinks like $0.9^{L}$: about 0.35 for $L = 10$ but $3\times 10^{-5}$ for $L = 100$. The residual stack always keeps the $I$ term, so the gradient reaching early layers can't vanish this way, at any depth.
5. Overfitting: 19.4M parameters on 50k images, trained without dropout or other strong regularization, reach under 0.1% training error but 7.93% test error, against 6.43% for the 1.7M-parameter ResNet-110. Fig. 7 shows that the deeper the ResNet, the smaller each layer's response, so most blocks of a 1202-layer net change the signal very little. The extra depth adds capacity to memorize more than it adds useful computation.

</details>
