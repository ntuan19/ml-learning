# Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification

**Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun (Microsoft Research), ICCV 2015** · [arXiv:1502.01852](https://arxiv.org/abs/1502.01852) (v1, 6 Feb 2015) · Week [w04](../weeks/w04/README.md) · Exercise: `weeks/w04/exercises.py` #6 (`init_weights`, `"he_normal"` and `"he_uniform"`, with `a` and `mode`) and #7 (`signal_propagation`)

> **Why it matters:** This is `kaiming_normal_`, the default initialization for ReLU convolutional networks, including torchvision's ResNets. It shows that Glorot's derivation is off by a factor of 2 per layer for ReLU, derives the correct $\sqrt{2/n}$, and proves the point with a 30-layer network that trains with the new init and stalls completely with the old one. The same paper introduces PReLU and the first ImageNet result reported below the human error estimate.

## Reading map (~0.75 h)

Section numbers and titles are copied from the paper (arXiv v1). Equations are numbered (1)–(15); the paragraph headings inside §2.2 are unnumbered in the paper.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Abstract, §1 Introduction | Skim | Two contributions: PReLU and a rectifier-aware initialization |
| §2 Approach: §2.1 Parametric Rectifiers (Definition, Optimization, Comparison Experiments) | Skim eqs. (1)–(4) | PReLU, $f(y) = \max(0, y) + a\min(0, y)$ with a learned slope $a$ (eq. 1). Its gradient, eqs. (2)–(3), is a two-line VJP you can now write yourself; eq. (4) is the momentum update for $a$, with no weight decay |
| **§2.2 Initialization of Filter Weights for Rectifiers: Forward Propagation Case** | **Read with a pen** | Eqs. (5)–(10): the derivation. Exercise 6 implements eq. (10) |
| **§2.2 Backward Propagation Case** | **Read** | Eqs. (11)–(14): the same argument for gradients, with the fan-out $\hat n$ (`mode="fan_out"`) |
| §2.2 Discussions | Read | Why std 0.01 stalls VGG-style nets (the $1/(1.7\times10^4)$ example), and eq. (15) for PReLU or leaky ReLU (the `a` argument) |
| §2.2 Comparisons with "Xavier" Initialization | Read, study Figs. 2–3 | The experiment that settles it |
| §2.3 Architectures | Skip | 2015 VGG-style ImageNet models |
| §3 Implementation Details (Training, Testing, Multi-GPU Implementation) | Skip | |
| §4 Experiments on ImageNet | Skim the tables | 4.94% top-5 on the ImageNet 2012 test set, against the 5.1% human estimate. §4's last subsection, "Comparisons with Human Performance from [22]", is worth two minutes for its caveats |

## The key idea in plain English

Glorot's derivation assumed that the activation behaves like the identity near 0. ReLU doesn't: it zeroes the negative half of its input, so it passes on only half of the second moment, $\mathbb{E}[\text{ReLU}(y)^2] = \frac12\text{Var}[y]$ for a symmetric $y$. Each layer must make up that factor of 2, so the weights need twice Glorot's forward variance: $\text{Var}[w] = 2/n$. The backward pass loses the same factor of 2, because half the units have zero derivative. So the same $2/n$ works there, with $n$ counted as the fan-out. **Analogy:** a relay of pumps where every pump leaks half its flow. Each pump has to push twice as hard as in a leak-free pipe, or the flow halves at every stage, and after 30 stages nothing comes out.

## Key equations

Notation from the paper: for a conv layer, a response is $y_l = W_lx_l + b_l$ (5), where $x_l$ is the $k^2c$-vector of co-located $k \times k$ pixels in $c$ input channels, $n_l = k_l^2c_l$ is the number of connections (the **fan-in**), $W_l$ is $d \times n$ with $d$ filters, and $x_l = f(y_{l-1})$, so $c_l = d_{l-1}$. The variables $y_l$, $w_l$, $x_l$ denote single elements, and weights, inputs and their elements are independent.

**Forward:**
$$\text{Var}[y_l] = n_l\text{Var}[w_lx_l]\tag{6}$$
$$\text{Var}[y_l] = n_l\text{Var}[w_l]\,\mathbb{E}[x_l^2]\tag{7}$$
$$\text{Var}[y_l] = \tfrac12 n_l\text{Var}[w_l]\,\text{Var}[y_{l-1}]\tag{8}$$
$$\text{Var}[y_L] = \text{Var}[y_1]\left(\prod_{l=2}^{L}\tfrac12 n_l\text{Var}[w_l]\right)\tag{9}$$
$$\tfrac12 n_l\text{Var}[w_l] = 1,\quad \forall l\tag{10}$$

Eq. (7) needs only that $w_l$ has zero mean; note $\mathbb{E}[x_l^2] \ne \text{Var}[x_l]$, because a ReLU output has positive mean. Eq. (8) uses $\mathbb{E}[x_l^2] = \frac12\text{Var}[y_{l-1}]$ for a zero-mean, symmetric $y_{l-1}$. Eq. (10) gives a zero-mean Gaussian with std $\sqrt{2/n_l}$ and $b = 0$.

**Backward**, with $\Delta x$ and $\Delta y$ the gradients $\partial E/\partial x$ and $\partial E/\partial y$:
$$\Delta x_l = \hat W_l\,\Delta y_l\tag{11}$$
$$\text{Var}[\Delta x_l] = \hat n_l\text{Var}[w_l]\text{Var}[\Delta y_l] = \tfrac12\hat n_l\text{Var}[w_l]\text{Var}[\Delta x_{l+1}]\tag{12}$$
$$\text{Var}[\Delta x_2] = \text{Var}[\Delta x_{L+1}]\left(\prod_{l=2}^{L}\tfrac12\hat n_l\text{Var}[w_l]\right)\tag{13}$$
$$\tfrac12\hat n_l\text{Var}[w_l] = 1,\quad\forall l\tag{14}$$

Here $\hat W$ is $W$ rearranged for back-propagation ($c \times \hat n$), and $\hat n_l = k_l^2d_l$ is the **fan-out**. The $\frac12$ in (12) comes from $f'(y) \in \{0, 1\}$ with equal probability, so $\mathbb{E}[(\Delta y_l)^2] = \frac12\text{Var}[\Delta x_{l+1}]$. Either (10) or (14) alone is enough. With (14), the forward product in (9) becomes $\prod n_l/\hat n_l = c_2/d_L$, a ratio of two widths rather than an exponential in depth.

**PReLU or leaky ReLU with slope $a$:**
$$\tfrac12(1+a^2)\,n_l\text{Var}[w_l] = 1,\quad\forall l\tag{15}$$
$a = 0$ is ReLU, and $a = 1$ is the linear case, where it reduces to Glorot's forward condition. PyTorch encodes eq. (15) as `calculate_gain("leaky_relu", a)` $= \sqrt{2/(1+a^2)}$.

**Worked example.** A $3\times3$ conv from 64 to 128 channels: $n = 9\cdot64 = 576$ and $\hat n = 9\cdot128 = 1{,}152$. `mode="fan_in"` gives std $\sqrt{2/576} = 0.0589$ and `mode="fan_out"` gives $\sqrt{2/1152} = 0.0417$. These are two of the four values the paper lists for VGG model B (0.059, 0.042, 0.029, 0.021 for 64, 128, 256 and 512 filters, using eq. 14). That model's std of 0.01 is $5.9\times$ too small in its first two layers, $4.2\times$ in the next two, and so on, so over conv10 → conv2 the gradient shrinks to $1/(5.9\cdot4.2^2\cdot2.9^2\cdot2.1^4) \approx 1/(1.7\times10^4)$ of the derived scale (the paper's numbers).

## What to notice in the results

- **Fig. 2** (22-layer model B, ReLU): both initializations converge, but He starts reducing the error earlier. The final accuracy is about the same (33.82/13.34 against Xavier's 33.90/13.44 top-1/top-5 error on the Table 2 model), so the paper says it has "not observed clear superiority" in accuracy at that depth.
- **Fig. 3** (30-layer model: 27 conv and 3 fully connected layers): He converges; Xavier "completely stalls", and the authors check that its gradients are all diminishing. The theory predicts this: Glorot's $n\text{Var}[w] = 1$ leaves a factor of $\frac12$ per layer, so its std is $1/\sqrt2^{L}$ of He's after $L$ layers.
- **The headline:** a multi-model PReLU ensemble reaches 4.94% top-5 error on the ImageNet 2012 test set, below the 5.1% human estimate of Russakovsky et al. §4 is careful to say that this does not mean machine vision beats human vision in general.

## 🏢 Internal pairing

None verified (searched Broadcast and the MLU catalog, 2026-12-08). The Week 4 README lists a verified internal introduction to neural networks that states the $\text{Var}[w] = 2/n$ rule and the vanishing-signal argument at an introductory level.

## Since then (as of December 2026)

- **ResNets** (He et al., [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)) and batch normalization made 100+ layer networks routine. torchvision's ResNet still initializes every conv with this paper's rule: [`kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")`](https://github.com/pytorch/vision/blob/a095de183d3811d79ed0db2715e7a1c3162fa19d/torchvision/models/resnet.py#L210), which is eq. (14).
- **Residual-aware initializations** such as Fixup (Zhang, Dauphin and Ma, [arXiv:1901.09321](https://arxiv.org/abs/1901.09321)) scale residual branches by depth so that very deep ResNets train without normalization. The variance bookkeeping is the same as this paper's, applied to a sum of branches.
- **Transformers** use GELU or SwiGLU with LayerNorm or RMSNorm and a small fixed std (GPT-2 style, with scaled residual projections), so the exact $\sqrt{2/n}$ matters less than it did for plain conv nets. The question this paper asks, which factor per layer and how it compounds with depth, became **μP and depth-μP** (CompleteP, [arXiv:2505.01618](https://arxiv.org/abs/2505.01618)), which set per-layer initialization *and* learning-rate scales so hyperparameters transfer across width and depth. In November 2026 Pot et al. extended depth-wise learning-rate transfer, with CompleteP's $1/L$ residual scaling, to constrained spectral optimizers such as Scion ([arXiv:2611.15291](https://arxiv.org/abs/2611.15291)).
- PyTorch's own `nn.Linear` default is **not** this paper's init: it uses `kaiming_uniform_(a=√5)`, which gives one sixth of He's variance (Week 4 code reading).

## Questions

1. Derive eq. (7) from eq. (6). Which assumption lets you drop the cross term, and why is the result $\mathbb{E}[x^2]$ rather than $\text{Var}[x]$?
2. Prove $\mathbb{E}[\max(0, y)^2] = \frac12\text{Var}[y]$ for a zero-mean symmetric $y$. Does it need $y$ to be Gaussian?
3. For the 784 → 512 → 256 → 10 MLP of this week's build, compute He's std for each layer in `fan_in` and in `fan_out` mode. Which layer's choice changes the forward variance the most, and does it matter?
4. Glorot with ReLU loses a factor of 2 in variance per layer. How many layers until the variance is down by $10^{6}$? Compare with the 22- and 30-layer results in Figs. 2–3.
5. Derive eq. (15) for a leaky ReLU with slope $a$, and check it against `torch.nn.init.calculate_gain("leaky_relu", a)`. What does $a = \sqrt5$ (PyTorch's `nn.Linear` default) correspond to?

<details><summary>Answers</summary>

1. $y = \sum_{j=1}^{n} w_jx_j$ with independent terms, so $\text{Var}[y] = n\text{Var}[wx]$ (6). For independent $w$ and $x$, $\text{Var}[wx] = \mathbb{E}[w^2]\mathbb{E}[x^2] - \mathbb{E}[w]^2\mathbb{E}[x]^2$. Zero-mean weights kill the second term and make $\mathbb{E}[w^2] = \text{Var}[w]$, leaving $n\text{Var}[w]\mathbb{E}[x^2]$. It is $\mathbb{E}[x^2]$ because nothing forces $x$ to have zero mean, and a ReLU output never does.
2. $\mathbb{E}[\max(0,y)^2] = \int_0^\infty y^2p(y)\,dy$. Symmetry gives $\int_0^\infty y^2p(y)\,dy = \int_{-\infty}^0 y^2p(y)\,dy$, so each half is $\frac12\mathbb{E}[y^2] = \frac12\text{Var}[y]$ (zero mean). Only symmetry is needed, not Gaussianity, which is why the paper requires symmetric zero-mean weights and zero biases.
3. Fan-in mode: $\sqrt{2/784} = 0.0505$, $\sqrt{2/512} = 0.0625$ and $\sqrt{2/256} = 0.0884$. Fan-out mode: $\sqrt{2/512} = 0.0625$, $\sqrt{2/256} = 0.0884$, $\sqrt{2/10} = 0.447$. The last layer changes most: fan-out makes its weights 5 times larger, so the logits start with 25 times the variance. With only 3 layers neither choice compounds; the paper's point that either (10) or (14) suffices is about depth, and the first and last layers are where they differ.
4. $2^{-k} = 10^{-6}$ at $k = 6\log_2 10 \approx 20$ layers. Model B has 22 layers, and the variance after 22 layers is down by $2^{22} \approx 4\times10^6$: small, yet it still trains, more slowly (Fig. 2). At 30 layers it is $2^{30} \approx 10^9$, and training stalls (Fig. 3). That is consistent with the paper's remark that Xavier's shortfall "is not small enough to completely stall" its 22-layer models.
5. With $f(y) = y$ for $y > 0$ and $ay$ otherwise, $\mathbb{E}[f(y)^2] = \frac12\text{Var}[y] + \frac12a^2\text{Var}[y] = \frac12(1+a^2)\text{Var}[y]$ for a symmetric $y$. Eq. (7) then gives $\frac12(1+a^2)n\text{Var}[w] = 1$, so std $= \sqrt{2/(1+a^2)}/\sqrt n$: exactly `calculate_gain("leaky_relu", a)` over $\sqrt n$. $a = \sqrt5$ gives gain $\sqrt{2/6} = 1/\sqrt3$, so std $= 1/\sqrt{3n}$: not any network's real slope, just a way to write $U(\pm1/\sqrt n)$ through `kaiming_uniform_`.

</details>
