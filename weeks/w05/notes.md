# Week 5 lecture notes · Training nets well, CNNs

These notes are the lesson. Read them with a pen, and run every code block top to bottom in one session: each `assert` checks a claim from the text. They go past CS231n Lectures 5–6 and Assignment 2 into the derivations, the optimizers and the tricks behind a 94% CIFAR-10 model that trains in seconds.

**Notation.** Images are `(N, C, H, W)` and conv weights `(C_out, C_in, k, k)`, as in PyTorch. $g$ is an upstream gradient, $\eta$ a learning rate, $\mu$ a momentum. A "step" is one optimizer step.

```python
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.manual_seed(0)
```

## 0. Learning objectives

By the end you can:
1. Compute the output size, parameter count, FLOPs and receptive field of any conv stack, and write a convolution as one matrix multiply (im2col), including strides, dilation and groups.
2. Derive the backward pass of a convolution and show that it is a transposed convolution.
3. Explain batch normalization at training and at inference time, fold it into the layer before it, and say what its scale invariance does to weight decay and the learning rate.
4. Derive why residual connections keep gradients alive, and count the parameters of a CIFAR ResNet.
5. Derive Adam's bias correction, explain why L2 regularization is not weight decay for Adam, and implement AdamW.
6. Build a warmup + cosine schedule, label smoothing and augmentation, and explain each trick in airbench, the recipe that reaches 94% on CIFAR-10 in under 10 epochs.

## 1. Convolution: one small filter, slid everywhere

**Intuition.** A fully connected layer gives every output its own weight for every pixel, ignoring two facts about images: nearby pixels belong together (*locality*), and a cat's ear looks the same in any corner (*translation equivariance*). A convolution slides one small filter over the image, like a stencil, asking the same question at every position. $C_\text{out}$ filters make $C_\text{out}$ feature maps.

**Definition.** For input $x \in \mathbb{R}^{C_\text{in}\times H\times W}$, weights $w \in \mathbb{R}^{C_\text{out}\times C_\text{in}\times k\times k}$, bias $b$, stride $s$, zero padding $p$ and dilation $d$:

$$y[o, i, j] = b[o] + \sum_{c}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} w[o, c, u, v]\; x_\text{pad}[c,\; s i + d u,\; s j + d v].$$

Strictly this is cross-correlation (no kernel flip); since the kernel is learned it doesn't matter, but your im2col must not flip it. The output size per axis is

$$H_\text{out} = \left\lfloor \frac{H + 2p - d(k-1) - 1}{s} \right\rfloor + 1.$$

It has $C_\text{out}C_\text{in}k^2$ weights and costs that many multiply-adds (MACs) per output pixel.

**Worked example.** A 32 × 32 input with $k = 3$, $p = 1$: stride 1 gives $\lfloor 31/1\rfloor + 1 = 32$ ("same"); stride 2 gives $\lfloor 31/2 \rfloor + 1 = 16$. A 3 × 3 conv from 64 to 64 channels on a 32 × 32 map has 36,864 weights and $36{,}864 \cdot 1024 \approx 37.7$ M MACs per image; a dense layer between the same two tensors would need $65{,}536^2 \approx 4.3$ billion weights.

```python
def conv_out(H, k, s=1, p=0, d=1):
    return (H + 2 * p - d * (k - 1) - 1) // s + 1

x = torch.randn(2, 64, 32, 32)
for s, p, d in [(1, 1, 1), (2, 1, 1), (1, 2, 2), (2, 0, 1)]:
    y = F.conv2d(x, torch.randn(64, 64, 3, 3), stride=s, padding=p, dilation=d)
    assert y.shape[-1] == conv_out(32, 3, s, p, d)
assert conv_out(32, 3, 2, 1) == 16 and 64 * 64 * 9 * 32 * 32 == 37_748_736
```

## 2. The receptive field

**Intuition.** The receptive field of an output pixel is the patch of the input it can see; to recognize an object, deep units must see all of it.

**The recurrence.** Track the receptive field $r$ and the *jump* $j$, the distance in input pixels between neighboring outputs of the current layer. Start with $r_0 = j_0 = 1$. A layer (conv or pooling) with kernel $k$, stride $s$ and dilation $d$ gives

$$r_l = r_{l-1} + d\,(k-1)\,j_{l-1}, \qquad j_l = j_{l-1}\, s.$$

Each layer widens the view by $k - 1$ of its input steps, each $j_{l-1}$ pixels wide. Padding shifts the field but doesn't widen it.

**Worked example.** Three 3 × 3 stride-1 convs: $r = 1 + 2 + 2 + 2 = 7$, the reach of one 7 × 7 conv with $27C^2$ weights instead of $49C^2$, VGG's argument for small filters. The ResNet ImageNet stem (7 × 7 conv, stride 2, then 3 × 3 max-pool, stride 2): $r = 7$, $j = 2$, then $r = 7 + 2\cdot 2 = 11$, $j = 4$, so each pixel of the 56 × 56 output sees 11 × 11 input pixels. Exercise 1 implements the recurrence; its test checks it the empirical way, which works on any network: backpropagate from one output pixel and see which input pixels get a nonzero gradient.

```python
x = torch.randn(1, 1, 33, 33, requires_grad=True)
w = torch.ones(1, 1, 3, 3)
y = F.conv2d(F.conv2d(F.conv2d(x, w, padding=1), w, padding=1), w, padding=1)
y[0, 0, 16, 16].backward()
rows = x.grad[0, 0].abs().sum(1).nonzero().flatten()
assert rows.max() - rows.min() + 1 == 7          # three 3x3 layers see 7 pixels
```

## 3. Convolution as one matrix multiply: im2col and groups

**Intuition.** Copy every window into a column of a big matrix ("image to columns"); the convolution becomes one matrix product, which GPUs are built for.

**Shapes.** For one group, unfold `x` into `cols` of shape `(C_in·k·k, N·H_out·W_out)`, reshape `w` to `(C_out, C_in·k·k)`, and compute `w @ cols`, giving `(C_out, N·H_out·W_out)`, which you reshape to `(N, C_out, H_out, W_out)`. The price is memory: each pixel is copied up to $k^2$ times.

**Groups.** With `groups = G`, inputs and filters split into $G$ blocks, and filter block $g$ sees only input block $g$. The weight is `(C_out, C_in/G, k, k)`: $G$ times fewer parameters and FLOPs. *Depthwise* convolution ($G = C_\text{in} = C_\text{out}$) has one filter per channel; a depthwise-separable block (MobileNet, ConvNeXt) adds a 1 × 1 conv to mix channels. For 256 channels and 3 × 3 kernels that is $256\cdot 9 + 256^2 = 67{,}840$ weights instead of $256^2\cdot 9 = 589{,}824$, 8.7× fewer. Exercise 7 builds im2col with stride, padding, dilation and groups in NumPy, looping only over the $k^2$ kernel offsets.

```python
x, w = torch.randn(2, 6, 8, 8), torch.randn(4, 3, 3, 3)          # groups=2: each filter sees 3 channels
cols = F.unfold(x, kernel_size=3, padding=1)                       # (2, 6*9, 64)
cols = cols.view(2, 2, 3 * 9, 64)                                  # split channels into 2 groups
out = torch.einsum("gok,ngkl->ngol", w.view(2, 2, 27), cols).reshape(2, 4, 8, 8)
assert torch.allclose(out, F.conv2d(x, w, padding=1, groups=2), atol=1e-5)
```

## 4. Derivation: the backward pass of a convolution is a transposed convolution

The forward pass is linear in $x$, so it is some matrix: $y = Ax$. Backprop needs $\partial L/\partial x = A^\top g$. Take one channel in 1-D, with stride $s$, dilation $d$ and no padding:

$$y[i] = \sum_{u} w[u]\, x[s i + d u] \quad\Longrightarrow\quad \frac{\partial L}{\partial x[t]} = \sum_i \sum_u g[i]\, w[u]\; \mathbb{1}[t = s i + d u].$$

Read the right-hand side as an algorithm: for each output position $i$, scale the whole kernel by $g[i]$ and *add* it into the input positions $s i, s i + d, \ldots$ that $y[i]$ came from. That is the definition of a transposed convolution: each input pixel stamps a scaled copy of the kernel onto a larger grid, stride $s$ apart, and overlapping stamps add up. In im2col terms, $\partial L/\partial \texttt{cols} = W^\top \partial L/\partial Y$, and *col2im* scatter-adds the columns back to their pixels. With channels, $c$ and $o$ swap roles. The weight gradient is the same sum read the other way: $\partial L/\partial w[u] = \sum_i g[i]\, x[s i + d u]$.

So `F.conv_transpose2d(g, w, stride, padding)` *is* the input gradient of `F.conv2d`, and its size formula inverts the forward one:

$$H_\text{in} = (H_\text{out} - 1)\,s - 2p + d(k-1) + 1 + \texttt{output\_padding}.$$

The forward floor maps several input sizes to one output size (31 and 32 both give 16 at stride 2, $k = 3$, $p = 1$); `output_padding` picks one. Decoders and U-Nets use transposed convs to upsample, and when $k$ is not a multiple of $s$ the uneven overlaps leave checkerboard artifacts ([Odena et al., Distill 2016](https://distill.pub/2016/deconv-checkerboard/)). Exercise 10 implements the scatter in NumPy.

```python
x = torch.randn(2, 3, 9, 9, dtype=torch.float64, requires_grad=True)
w = torch.randn(4, 3, 3, 3, dtype=torch.float64)
y = F.conv2d(x, w, stride=2, padding=1)                           # (2, 4, 5, 5)
g = torch.randn_like(y)
(dx,) = torch.autograd.grad(y, x, g)
assert torch.allclose(dx, F.conv_transpose2d(g, w, stride=2, padding=1))   # A^T g
assert (5 - 1) * 2 - 2 * 1 + (3 - 1) + 1 == 9                    # the size formula
assert F.conv_transpose2d(torch.randn(1, 4, 16, 16), torch.randn(4, 3, 3, 3), stride=2,
                          padding=1, output_padding=1).shape[-1] == 32
```

## 5. Batch normalization

### 5.1 Training and inference

**Intuition.** Deep nets train badly when each layer's inputs drift while the layers below learn. BatchNorm grades on a curve: in each mini-batch it standardizes every feature to mean 0 and variance 1, then rescales with a learned $\gamma$ and shifts with a learned $\beta$.

**Definition (Ioffe & Szegedy, Alg. 1).** For the $m$ values $x_1, \ldots, x_m$ of one feature in a mini-batch:

$$\mu_B = \frac1m \sum_i x_i,\qquad \sigma_B^2 = \frac1m\sum_i (x_i - \mu_B)^2,\qquad \hat x_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}},\qquad y_i = \gamma \hat x_i + \beta.$$

For conv layers (paper §3.2) a "feature" is a channel, and the statistics run over the batch *and* the spatial positions: $m' = m \cdot H \cdot W$ values per channel. That is `nn.BatchNorm2d`.

At inference (Alg. 2) a prediction must not depend on its batch-mates, so BN uses population statistics, with the unbiased variance $\frac{m}{m-1}\mathbb{E}_B[\sigma_B^2]$. PyTorch keeps running estimates, `running = (1 - momentum) * running + momentum * batch_stat` (default `momentum=0.1`), updating `running_var` with the *unbiased* batch variance while normalizing with the biased one. `model.train()` and `model.eval()` switch modes.

**Worked example.** Batch values $[1, 2, 3, 6]$: $\mu_B = 3$, $\sigma_B^2 = 14/4 = 3.5$, $\hat x \approx [-1.069, -0.535, 0, 1.604]$, and the running variance moves toward $3.5 \cdot 4/3 \approx 4.667$.

```python
bn = nn.BatchNorm1d(1, eps=1e-12)            # PyTorch 2.15 rejects eps=0 in training
out = bn(torch.tensor([[1.], [2.], [3.], [6.]]))
assert torch.allclose(out.flatten(), torch.tensor([-1.0690, -0.5345, 0.0, 1.6036]), atol=1e-4)
assert math.isclose(bn.running_var.item(), 0.9 * 1 + 0.1 * 3.5 * 4 / 3, rel_tol=1e-5)
```

### 5.2 The backward pass

A2 Q1 asks you to backprop through Alg. 1 node by node and then in closed form. Each $x_i$ reaches the loss along three paths: through $\hat x_i$, through $\mu_B$ and through $\sigma_B^2$ (which also depends on $\mu_B$). Sum them and use $\sum_i (x_i - \mu_B) = 0$. The result is orthogonal to the constant vector and to $\hat x$, because shifting or scaling the whole batch doesn't change $\hat x$. Derive it yourself; the closed form and a check are in the [gate answers](#gate-answers).

### 5.3 Folding BN into the layer before it

At inference BN is a fixed affine map per channel. If it follows $z = w * x + b$, then

$$\gamma\frac{z - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta = \underbrace{\frac{\gamma}{\sqrt{\sigma^2+\epsilon}}\, w}_{w'} * x \;+\; \underbrace{\frac{\gamma\,(b - \mu)}{\sqrt{\sigma^2+\epsilon}} + \beta}_{b'}.$$

Scale each filter by $\gamma/\sqrt{\sigma^2+\epsilon}$, fix the bias, delete the BN layer. **Worked example** (scalars, $\epsilon = 0$): $w = 2$, $b = 1$, $\mu = 3$, $\sigma = 2$, $\gamma = 0.5$, $\beta = 0.1$ give $w' = 0.5$ and $b' = 0.5\cdot(1 - 3)/2 + 0.1 = -0.4$. At $x = 4$: $z = 9$, $\mathrm{BN}(z) = 0.5 \cdot 6/2 + 0.1 = 1.6 = 0.5\cdot 4 - 0.4$. This is Exercise 4 (and makemore Part 3's exercise E02).

### 5.4 Scale invariance: why BN changes what weight decay does

Because BN divides by the standard deviation, scaling the weights before it changes nothing: $\mathrm{BN}((aW)u) = \mathrm{BN}(Wu)$ for $a > 0$ (paper §3.3). First, $L(aW) = L(W)$ for all $a$; differentiating in $a$ at $a = 1$ gives $\langle \nabla_W L, W\rangle = 0$, so the gradient is orthogonal to the weights. Second, $\nabla L(aW) = \nabla L(W)/a$. Plain SGD therefore only *grows* $\lVert W\rVert$ ($\lVert W - \eta\nabla\rVert^2 = \lVert W\rVert^2 + \eta^2\lVert\nabla\rVert^2$), and the angle $W$ turns per step, which is what matters, scales like $\eta/\lVert W\rVert^2$. Weight decay shrinks $\lVert W\rVert$ and so *raises* the effective learning rate: on BN networks it acts as a hidden learning-rate schedule, and too much of it makes training spike (🆕).

```python
u = torch.randn(16, 5, dtype=torch.float64)
def loss(W):                                         # any loss of BN(W u), here with eps = 0
    h = u @ W.T
    return (((h - h.mean(0)) / h.std(0, unbiased=False)) ** 3).sum()
W = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
W2 = (10 * W).detach().requires_grad_(True)
(gW,), (gW2,) = torch.autograd.grad(loss(W), W), torch.autograd.grad(loss(W2), W2)
assert torch.isclose(loss(W), loss(W2))                              # BN(aWu) = BN(Wu)
assert (gW * W).sum(1).abs().max() < 1e-10                           # gradient is orthogonal to each row
assert torch.allclose(gW2, gW / 10)                                  # and shrinks like 1/a
```

### 5.5 Where BN breaks

- **Eval mode forgotten (debug drill D1).** In training mode a prediction depends on the batch-mates, so accuracy changes with the evaluation batch size.
- **Small batches.** With 2–4 images per GPU the statistics are noise. GroupNorm (Wu & He 2018) normalizes each example over groups of channels; LayerNorm (Ba et al. 2016), over all its features, as Transformers do (Week 7).
- **Train/test mismatch**, for example statistics gathered under heavy augmentation. Wu & Johnson's *Rethinking "Batch" in BatchNorm* (2021) catalogs the cases.

## 6. Residual networks

**The problem.** In He et al. (2015, Fig. 1) a plain 56-layer CIFAR net has higher *training* error than a 20-layer one. That is an optimization failure, not overfitting: the deep net could copy the shallow one and make its extra layers identities, but SGD doesn't find that.

**The fix.** Make the identity the default and learn only the correction: $y = F(x, \{W_i\}) + x$ (Eq. 1). Editing a draft is easier than writing from scratch, and leaving it alone is always an option. When shapes change, *option A* subsamples and zero-pads the new channels (no parameters); *option B* projects with $W_s x$ (Eq. 2).

**Derivation: the gradient highway.** For one block, $\partial y/\partial x = I + \partial F/\partial x$. Through $L$ blocks,

$$\frac{\partial x_L}{\partial x_0} = \prod_{l=1}^{L}(I + J_l) = I + \sum_l J_l + \sum_{l < m} J_m J_l + \cdots,$$

a sum over all $2^L$ paths. A plain net keeps only $J_L\cdots J_1$, which shrinks or explodes geometrically with depth; the residual net always keeps $I$, so gradients reach early layers even when every $J_l$ is small.

```python
torch.manual_seed(0)
Js = [0.3 * torch.randn(16, 16) / 4 for _ in range(50)]            # 50 small layer Jacobians
plain, resid = torch.eye(16), torch.eye(16)
for J in Js:
    plain, resid = J @ plain, (torch.eye(16) + J) @ resid
assert torch.linalg.matrix_norm(plain, 2) < 1e-20                   # vanishes
assert 0.1 < torch.linalg.matrix_norm(resid, 2) < 100               # stays alive
```

**The CIFAR ResNet (§4.2), Exercise 8.** A 3 × 3 conv with 16 filters, three stages of $n$ blocks (two 3 × 3 convs each) at widths 16, 32, 64 on 32, 16 and 8-pixel maps, global average pooling and a linear layer: $6n + 2$ weight layers, with stride 2 and option A where stages change. For $n = 3$ (ResNet-20):

| Part | Weights | BN | Total |
|---|---|---|---|
| stem conv 3→16 | 432 | 32 | 464 |
| stage 1: 6 convs 16→16 | 6 × 2,304 | 6 × 32 | 14,016 |
| stage 2: 16→32, then 5 × 32→32 | 4,608 + 5 × 9,216 | 6 × 64 | 51,072 |
| stage 3: 32→64, then 5 × 64→64 | 18,432 + 5 × 36,864 | 6 × 128 | 203,520 |
| fc 64→10 with bias | 650 | | 650 |
| **total** | | | **269,722** |

That is the paper's "0.27M" (Table 6): 8.75% test error with SGD (momentum 0.9, weight decay $10^{-4}$, batch 128, learning rate 0.1 divided by 10 at 32k and 48k iterations, 64k total). ResNet-110 reaches 6.43%; ResNet-1202 trains but overfits (7.93%). A modern detail: set the last BN's $\gamma$ in each block to 0 so every block starts as an identity (Goyal et al. 2017, §5.1).

```python
assert 432 + 32 + 6 * (2304 + 32) + (4608 + 5 * 9216 + 6 * 64) + (18432 + 5 * 36864 + 6 * 128) + 650 == 269_722
```

## 7. Optimizers

### 7.1 SGD with momentum and Nesterov

**Intuition.** Momentum is a ball rolling downhill: it speeds up along a steady slope and averages out zigzags. PyTorch's form: `buf = μ·buf + g`; heavy-ball momentum steps `p -= lr·buf`; Nesterov steps `p -= lr·(g + μ·buf)`, a look-ahead. With a constant gradient both settle at `buf = g/(1-μ)`, and both step $\eta g/(1-\mu)$: momentum 0.9 multiplies the step by 10, and 0.85 by 6.67. Change $\mu$ and you change the learning rate, unless you divide it back out, as airbench's "decoupled" hyperparameters do (code reading, question 3).

```python
mu, buf = 0.85, 0.0
for _ in range(300):
    buf = mu * buf + 1.0
    nesterov_step = 1.0 + mu * buf
assert math.isclose(nesterov_step, 1 / (1 - mu), rel_tol=1e-9)     # 6.67, not 1 + 1/(1 - mu)
```

### 7.2 Adam and its bias correction

Adam (Kingma & Ba, Alg. 1) divides a moving average of the gradient by the root of a moving average of its square, per parameter:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t,\quad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2,\quad \hat m_t = \frac{m_t}{1-\beta_1^t},\quad \hat v_t = \frac{v_t}{1-\beta_2^t},\quad \theta_t = \theta_{t-1} - \alpha\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}.$$

**Derivation (paper §3).** Unroll the average from $v_0 = 0$: $v_t = (1-\beta_2)\sum_{i=1}^{t}\beta_2^{t-i} g_i^2$ (Eq. 1). If the second moment is stationary, $\mathbb{E}[v_t] = \mathbb{E}[g^2](1-\beta_2)\sum_{i=1}^t \beta_2^{t-i} = \mathbb{E}[g^2](1 - \beta_2^t)$ by the geometric series (Eqs. 2–4). Dividing by $1 - \beta_2^t$ removes the bias; likewise for $m_t$. **Worked example:** at $t = 1$ with $\beta = (0.9, 0.999)$ and $g = 0.5$, $m = 0.05$ and $v = 0.00025$. Uncorrected, $m/\sqrt v = 3.16$: the first step would be 3.16 times too big. Corrected, $\hat m/\sqrt{\hat v} = 1$: the first step moves every parameter by $\alpha$, whatever the gradient's scale, and multiplying the loss by 1,000 doesn't change the trajectory (up to $\epsilon$; an Exercise 6 test checks it).

```python
b1, b2, g = 0.9, 0.999, 0.5
m, v = (1 - b1) * g, (1 - b2) * g * g
assert math.isclose(m / math.sqrt(v), 3.1623, rel_tol=1e-4)
assert math.isclose((m / (1 - b1)) / math.sqrt(v / (1 - b2)), 1.0)
```

### 7.3 AdamW: L2 regularization is not weight decay for Adam

For SGD, adding $\frac\lambda2\lVert\theta\rVert^2$ to the loss and decaying the weights by $\eta\lambda\theta$ per step are the same thing (Loshchilov & Hutter, Prop. 1). For Adam they are not (Prop. 2). With L2 the term $\lambda\theta$ joins the gradient and is then divided by $\sqrt{\hat v}$, so a weight whose gradients are typically of size $\sigma$ decays at a rate of about $\alpha\lambda/\sigma$. Weights with large gradients are barely regularized. AdamW decouples the decay (Alg. 2, line 12):

$$\theta_t = \theta_{t-1} - \eta_t\left(\alpha\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\theta_{t-1}\right),$$

where $\eta_t$ is the schedule multiplier and $\alpha$ the base rate. PyTorch's `AdamW` multiplies the weights by $(1 - \texttt{lr}\cdot\texttt{weight\_decay})$ before the Adam step, with `lr` $= \alpha\eta_t$, so its `weight_decay` equals the paper's $\lambda/\alpha$. Mind this when copying $\lambda$ from papers.

```python
lam, alpha = 0.01, 1e-3
for sigma in [1.0, 0.01]:                       # typical gradient size of two different weights
    l2_shrink = alpha * (lam * 1.0) / sigma     # Adam + L2 at theta = 1, v_hat ~ sigma^2
    adamw_shrink = alpha * lam * 1.0            # AdamW (PyTorch: lr * wd * theta)
    print(f"sigma={sigma}: L2 shrinks by {l2_shrink:.0e}, AdamW by {adamw_shrink:.0e}")
assert math.isclose((alpha * lam / 0.01) / (alpha * lam / 1.0), 100.0)   # 100x unequal under L2
```

## 8. Learning-rate schedules

**Warmup.** Early on, Adam's $v$ estimates are a few steps old, BN statistics are wild and gradients are large; a full-size step can throw the network somewhere it never recovers from. Warmup ramps the rate up linearly over the first few percent of steps, like warming up an engine (Goyal et al. 2017, §2.2).

**Cosine decay** (SGDR, Loshchilov & Hutter 2016): with progress $\tau \in [0, 1]$, $\eta(\tau) = \eta_\text{min} + \tfrac12(\eta_\text{max} - \eta_\text{min})(1 + \cos\pi\tau)$. Exercise 3 uses these conventions: during warmup, $\eta = \eta_\text{max}(t+1)/T_w$; after it, $\tau = (t - T_w)/(T - 1 - T_w)$, so the last step $t = T - 1$ lands exactly on $\eta_\text{min}$. **Worked example** ($T = 100$, $T_w = 10$, peak 1, final 0): steps 0, 9, 10 and 99 give 0.1, 1, 1 and 0, and 0.5 falls at $t = 54.5$, where $\tau = 44.5/89 = 0.5$.

airbench uses a triangle, 0.2× up to the peak over 23% of the steps, then down to 0.07× (its paper says 20% and "to zero"; trust the code). LLM pretraining mostly uses warmup–stable–decay (Week 9).

**Debug drill D2.** A schedule is a function of *optimizer steps*. Give it the number of epochs as its length, step it every batch, and it restarts every few epochs: no crash, just a loss that jumps back up. Plot the learning rate you actually used.

```python
def wc(t, T, Tw, peak=1.0, final=0.0):
    if t < Tw:
        return peak * (t + 1) / Tw
    return final + (peak - final) * 0.5 * (1 + math.cos(math.pi * (t - Tw) / (T - 1 - Tw)))
assert [round(wc(t, 100, 10), 6) for t in (0, 9, 10, 99)] == [0.1, 1.0, 1.0, 0.0]
assert math.isclose(wc(54.5, 100, 10), 0.5)
```

## 9. Regularization: label smoothing, dropout, augmentation

### 9.1 Label smoothing

**Intuition.** Tell the network "be 82% sure, never 100%". One-hot targets reward pushing the correct logit to infinity; label smoothing mixes the target with the uniform distribution:

$$q = (1 - s)\,\mathrm{onehot}(y) + \frac{s}{K}, \qquad \ell = -\sum_k q_k \log p_k = (1-s)\,(-\log p_y) + s\cdot\frac1K\sum_k (-\log p_k).$$

**Derivation.** With $p = \mathrm{softmax}(z)$ and $\sum_k q_k = 1$, $\partial \ell/\partial z_j = \sum_k q_k(p_j - \mathbb{1}[j = k]) = p_j - q_j$: the same form as plain cross-entropy, with $q$ in place of the one-hot vector. The loss is minimized at $p = q$, where it equals the entropy $H(q)$, not 0. For $K = 10$ and $s = 0.2$ (airbench), $q_y = 0.82$ and the other nine are 0.02, so $H(q) = -0.82\ln 0.82 - 9\cdot 0.02\ln 0.02 \approx 0.867$ nats, and the best logit gap is $\ln(0.82/0.02) = \ln 41 \approx 3.71$. A smoothed training loss that flattens near 0.9 is fine. Exercise 2 implements this stably.

```python
K, s = 10, 0.2
q = torch.full((K,), s / K); q[3] += 1 - s
z = torch.log(q).requires_grad_(True)                                # logits with softmax(z) = q
loss = -(q * F.log_softmax(z, 0)).sum()
loss.backward()
assert math.isclose(loss.item(), 0.8669, abs_tol=1e-4) and z.grad.abs().max() < 1e-6
assert torch.isclose(F.cross_entropy(z[None], torch.tensor([3]), label_smoothing=s), loss)
```

### 9.2 Dropout

Dropout zeros each activation with probability $p$ in training and does nothing at test time. *Inverted* dropout (PyTorch, A2 Q2) divides the survivors by $1 - p$ so the expectations match; the original paper scales the weights at test time instead. It trains an ensemble of thinned networks that share weights. BN reduces the need for it (BN paper, §3.4).

```python
drop = nn.Dropout(0.5)
h = torch.ones(10_000)
assert set(drop(h).unique().tolist()) <= {0.0, 2.0} and abs(drop(h).mean() - 1) < 0.05
drop.eval()
assert torch.equal(drop(h), h)
```

### 9.3 Data augmentation and test-time augmentation

Augmentation encodes what you know: a cat shifted two pixels or mirrored is still a cat (upside down is another matter, so horizontal flips only). The CIFAR standard is "pad 4, random 32 × 32 crop, flip" (ResNet §4.2); airbench pads 2 with *reflection*. Exercise 5 does this batched, with gathers. *Test-time augmentation* (TTA) averages the predictions for a few augmented copies of each test image: accuracy for inference time.

## 10. The airbench recipe: 94% on CIFAR-10 in under 10 epochs

Jordan (2024) trains a 1.97 M-parameter VGG-style net to 94.01% mean accuracy in 3.83 A100-seconds. The baseline (Nesterov SGD, batch 1024, label smoothing 0.2, flip and translate, mirror TTA) needs 45 epochs; each trick cuts that (paper §3):

| Added trick | Epochs to 94% |
|---|---|
| baseline (§3.1) | 45 |
| + patch whitening (§3.2) | 21 |
| + dirac init (§3.3) | 18 |
| + scalebias (§3.4) | 13.5 |
| + Lookahead (§3.4) | 12.0 |
| + multi-crop TTA, 6 views weighted 0.25, 0.25 and 4 × 0.125 (§3.5) | 10.8 |
| + alternating flip (§3.6) | 9.9 |

**Derivation: patch whitening (Exercise 9).** Flatten each 2 × 2 × 3 training patch into $p \in \mathbb{R}^{12}$ and form $\Sigma = \mathbb{E}[pp^\top] = V\Lambda V^\top$. The filters $W = (\Lambda + \epsilon I)^{-1/2}V^\top$ (one filter per row) give outputs $z = Wp$ with

$$\mathbb{E}[zz^\top] = (\Lambda+\epsilon I)^{-1/2}V^\top\,V\Lambda V^\top\,V(\Lambda+\epsilon I)^{-1/2} = \Lambda(\Lambda + \epsilon I)^{-1} \approx I.$$

Every direction in patch space arrives at the same loudness, like an equalizer with every band at one level, so the first trainable layer sees well-conditioned input. (The inputs are normalized per channel, so the second moment is close to the covariance.) airbench stacks $W$ with $-W$ to make 24 filters because of the GELU that follows: $\mathrm{GELU}(z) - \mathrm{GELU}(-z) = z\Phi(z) + z\Phi(-z) = z$, so no information is lost.

```python
p = torch.randn(5000, 12, dtype=torch.float64) @ torch.randn(12, 12, dtype=torch.float64)
S = p.T @ p / len(p)
lam, V = torch.linalg.eigh(S)
Wh = V.T / torch.sqrt(lam + 5e-4)[:, None]
z = p @ Wh.T
assert torch.allclose(z.T @ z / len(z), torch.diag(lam / (lam + 5e-4)), atol=1e-8)
t = torch.linspace(-5, 5, 101)
assert torch.allclose(F.gelu(t) - F.gelu(-t), t, atol=1e-6)
```

**The other tricks.** *Dirac init* makes the first $C_\text{in}$ filters of each conv copy their input, a residual connection without the wiring. *Scalebias*: BN's $\gamma$ is frozen at 1 and the convs after the first have no biases (§3.1), so apart from the whitening layer's bias (trained for the first 3 epochs only) the BN biases are the only biases, and they get 64× the learning rate but not 64× the decay. *Lookahead* (Zhang et al. 2019) keeps a slow copy of the weights, moves it toward the fast weights every 5 steps, restarts the fast weights from it, and ends on it. *Alternating flip* mirrors a random half of the images in epoch 1 and the complementary half on every other epoch, so each pair of epochs shows all $2N$ inputs instead of about $1.5N$.

**Timing GPU code.** CUDA kernels run asynchronously, so a clock around a launch measures the launch. Synchronize before reading the clock (`torch.cuda.synchronize()` or CUDA events), and discard a warm-up run, because `cudnn.benchmark = True` tries several algorithms on first use. airbench runs in fp16 with `channels_last` layout, which Tensor Cores prefer. Average over seeds: run-to-run noise is about 0.13% (paper, Table 4), larger than many claimed effects.

## 11. Common mistakes, and how to spot them

- **`model.eval()` forgotten** (D1): accuracy changes with the evaluation batch size. Evaluate under `eval()` and `no_grad()`, then restore the training flag.
- **A schedule in the wrong unit** (D2): the per-step learning-rate plot must have one rise and one fall.
- **L2 inside Adam** when you meant weight decay: use `AdamW`.
- **Decaying BN parameters and biases** by accident: use parameter groups.
- **Tuning on the test set**: A2 Q4 says to touch it once, at the end.
- **Augmenting the validation set** by reusing the training transform.
- **Timing without synchronizing**, or counting the autotuning run.
- **One seed**: a 0.1% "gain" from one run is noise; use 5 or more.

## 12. How this is used in practice in 2026

- CNNs remain common where latency and power are tight (phones, cameras, robots), and ConvNeXt rebuilt the CNN with depthwise 7 × 7 convs and LayerNorm. Deployment toolchains fold BN into the convs (§5.3).
- AdamW is still the default for Transformers; Muon, which orthogonalizes each matrix update, is the main challenger (Week 9). PyTorch 2.15 (October 2026) exposes `adam`, `adamw`, `sgd` and `muon` in a new `torch.optim.functional` module (🆕).
- The scale-invariance view of §5.4 is active research: 2026 papers derive how the schedule and weight decay set the effective step under normalization, and why too much decay causes loss spikes (🆕).
- Speed runs are a research method: the CIFAR-10 record fell from airbench's 3.29 s to 2.59 s with Muon and to 1.98 s ([hiverge, 2025](https://github.com/hiverge/cifar10-speedrun)), and an October 2026 optimizer paper uses the CIFAR-10 and NanoGPT speed runs as test beds (🆕).

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **Output size and receptive field.** $H_\text{out} = \lfloor (H + 2p - d(k-1) - 1)/s\rfloor + 1$, and $r_l = r_{l-1} + d(k-1)j_{l-1}$ with $j_l = j_{l-1}s$. For the ResNet stem (7 × 7 conv with stride 2 and padding 3, then a 3 × 3 max-pool with stride 2 and padding 1) on 224 × 224: 112 then 56 pixels, receptive field 7 then 11, jump 4.
2. **Why is the conv backward pass a transposed convolution?** The forward pass is linear, $y = Ax$, so $\partial L/\partial x = A^\top g$. Writing out $A^\top g$ shows that each upstream gradient value scatters a scaled copy of the kernel back onto the input positions it came from, stride $s$ apart, adding where copies overlap. That is the definition of a transposed convolution. `output_padding` resolves which input size the forward floor collapsed.
3. **BN at training and inference, the `eval()` bug, and folding.** Training normalizes with the mini-batch's mean and biased variance (per channel, over $N\times H\times W$ for conv) and updates running averages, the variance unbiased. Inference uses the running statistics, so predictions don't depend on batch-mates. Forget `eval()` and accuracy depends on the batch size: D1 scores 100% at batch 500 and 28.5% at batch 1. To fold, use $w' = w\gamma/\sqrt{\sigma^2+\epsilon}$ and $b' = (b-\mu)\gamma/\sqrt{\sigma^2+\epsilon} + \beta$. The closed-form backward pass (A2 Q1), with $N = m$ values per feature, is

   $$\frac{\partial L}{\partial x_i} = \frac{\gamma}{N\sqrt{\sigma_B^2+\epsilon}}\left(N g_i - \sum_j g_j - \hat x_i\sum_j g_j\hat x_j\right).$$

   ```python
   x = torch.randn(8, 3, dtype=torch.float64, requires_grad=True)
   gam, g = torch.randn(3, dtype=torch.float64), torch.randn(8, 3, dtype=torch.float64)
   mu_, var = x.mean(0), x.var(0, unbiased=False)
   xh = (x - mu_) / torch.sqrt(var + 1e-5)
   (dx,) = torch.autograd.grad(gam * xh, x, g)
   N = 8
   closed = gam / (N * torch.sqrt(var + 1e-5)) * (N * g - g.sum(0) - xh * (g * xh).sum(0))
   assert torch.allclose(dx, closed.detach())
   ```
4. **Why do residual connections help, and what is option A?** $\partial y/\partial x = I + \partial F/\partial x$, so the product of block Jacobians always contains the identity: the gradient has a path that skips every layer, and each block only has to learn a correction to the identity. Option A matches shapes by subsampling the input with the stride and zero-padding the extra channels, with no parameters. ResNet-20 has 269,722 parameters.
5. **Adam vs AdamW, and bias correction.** $m_0 = v_0 = 0$ makes $\mathbb{E}[v_t] = (1-\beta_2^t)\mathbb{E}[g^2]$, so Adam divides by $1-\beta^t$. Without that, step 1 is 3.16 times too large at the default betas. L2 regularization adds $\lambda\theta$ to the gradient, which Adam then divides by $\sqrt{\hat v}$, so weights with large gradients are barely decayed. AdamW applies $-\eta\lambda\theta$ separately, the same for every weight. In PyTorch the per-step shrink is `lr * weight_decay`.
6. **Which airbench trick matters most, and why can't the training loss go below 0.867?** Patch whitening: adding it to the baseline cuts the epochs to 94% from 45 to 21 (paper §3.2). With label smoothing 0.2 over 10 classes the target is $q = (0.82, 0.02, \ldots)$. Cross-entropy against $q$ is minimized at $p = q$ with value $H(q) = 0.867$ nats; the reference run's final training loss is 0.95.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (cifar10-airbench <code>legacy/airbench94.py</code> at <code>4c1b6d1</code>)</summary>

1. **Whitening (lines 242–257).** `est_patch_covariance` is `patches_flat.T @ patches_flat / n`, the uncentered second moment, not a covariance. The patches come from images already normalized with the CIFAR channel means and stds, so their mean is close to zero and the two are close. With $W = (\Lambda+\epsilon)^{-1/2}V^\top$, the outputs satisfy $\mathbb{E}[zz^\top] = \Lambda(\Lambda+\epsilon)^{-1}$: identity in the large-eigenvalue directions, damped in the near-singular ones, which is what $\epsilon = 5\cdot10^{-4}$ is for. `.flip(0)` orders the filters by decreasing eigenvalue. The concatenation with the negated filters doubles 12 filters to 24 so that no information is lost through the GELU, because $\mathrm{GELU}(z) - \mathrm{GELU}(-z) = z$. Line 230 freezes the weights; only the bias trains, for 3 epochs.
2. **`BatchNorm` (lines 171–177).** `momentum=1-momentum` converts airbench's "keep 60% of the old running statistic" into PyTorch's convention, where `momentum` is the weight of the *new* batch statistic (0.4 here). PyTorch's default 0.1 averages over roughly the last 10 steps; 0.4 averages over about 2.5. A run has only 476 steps and the weights change fast, so stale running statistics would hurt accuracy at evaluation. The scale is frozen (`weight=False`) and only the bias trains, a choice the paper takes from earlier speed runs (§3.1) rather than derives; the next conv can still rescale what it receives. `eps=1e-12` is nearly zero.
3. **`kilostep_scale` (lines 359–361) and the parameter groups (lines 375–379).** For PyTorch's Nesterov SGD with constant gradient $g$, `buf` converges to $g/(1-\mu)$ and the step to $g + \mu g/(1-\mu) = g/(1-\mu)$: 6.67 for $\mu = 0.85$. The comment's $1 + 1/(1-\mu) = 7.67$ overstates it by one. The only effect is a constant factor of 1.15 in the learning rate, which tuning absorbed, so the decoupling still works: retune $\mu$ and the average step stays put. Each group's `weight_decay` is `wd / lr_group`, and PyTorch's SGD adds `weight_decay * p` to the gradient, which is then scaled by `lr_group`. The per-step decay `lr_group * weight_decay = wd` (about 0.0020) is therefore identical for the BN biases (64× learning rate) and the other weights.
4. **`LookaheadState` (lines 263–271).** It copies the whole `state_dict`, so it averages the BN running means and variances too, and skips the integer `num_batches_tracked` with its dtype check. `ema.lerp_(net, 1 - decay)` moves the slow copy a fraction `1 - decay` toward the current weights; `net.copy_(ema)` then restarts the fast weights from the slow copy. That is Lookahead, run every 5 steps (line 430), with a decay schedule that rises from 0 to $0.95^5$ as $(t/T)^3$, so it averages hardly at all early and strongly at the end. The final call with `decay=1.0` leaves the slow copy unchanged and copies it into the network, so the evaluated model is the averaged one.
5. **Multi-crop TTA (lines 307–334) and alternating flip (lines 128–147).** `infer_mirror_translate` returns `0.5 * mirror(x) + 0.5 * mean(mirror(t1), mirror(t2))`. That gives weights 0.25 for the original and for its mirror, and 0.125 for each of the four translated views (two diagonal one-pixel shifts, each also mirrored), matching the paper's §3.5. Reflect padding by 1 and slicing `0:32` and `2:34` shift the image by one pixel diagonally, one way and the other. In the loader, epoch 0 flips a random half of the images once and stores them (`proc_images['flip']`); every odd epoch flips the whole stored set. So each image alternates between its two orientations, and any two consecutive epochs contain all $2N$ distinct inputs.

</details>
