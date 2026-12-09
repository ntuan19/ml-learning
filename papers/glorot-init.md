# Understanding the difficulty of training deep feedforward neural networks

**Xavier Glorot and Yoshua Bengio, AISTATS 2010** (JMLR W&CP vol. 9, pp. 249–256) · [PMLR page and PDF](https://proceedings.mlr.press/v9/glorot10a.html) · Week [w04](../weeks/w04/README.md) · Exercise: `weeks/w04/exercises.py` #6 (`init_weights`, `"glorot_uniform"` and `"glorot_normal"`) and #7 (`signal_propagation`)

> **Why it matters:** This is the paper behind `xavier_uniform_` and Keras's default `glorot_uniform`. It asks why plain gradient descent from a random start failed on deep networks in 2010, finds the answer in how activations and gradients shrink layer by layer, and fixes it with one line: scale the weights by the layer widths. Every initialization you will meet later (He, LSUV, Fixup, μP) is a correction of this argument.

## Reading map (~0.75 h)

Section numbers and titles are copied from the paper (8 pages). Equations are numbered (1)–(17).

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Abstract, §1 Deep Neural Networks | Skim | The question: deep supervised nets trained from random initialization do badly; why? |
| §2 Experimental Setting and Datasets (§2.1 Online Learning on an Infinite Dataset: Shapeset-3×2, §2.2 Finite Datasets, §2.3 Experimental Setting) | Skim | Shapeset-3×2 is a synthetic shapes dataset with unlimited samples, so overfitting can't hide the optimization problem. Networks have 1–5 hidden layers of 1,000 units |
| §3 Effect of Activation Functions and Saturation During Training (§3.1 Experiments with the Sigmoid, §3.2 Experiments with the Hyperbolic tangent, §3.3 Experiments with the Softsign) | Read §3.1, skim §3.2–3.3 | Fig. 2: with sigmoid, the last hidden layer is pushed to its saturation value 0 very early in training, and the depth-five model never escapes. The authors hypothesize that random initialization combines with the fact that an output of 0 is a saturated sigmoid; the abstract blames sigmoid's mean value |
| §4 Studying Gradients and their Propagation: §4.1 Effect of the Cost Function | Skim | Fig. 5: cross-entropy has far fewer plateaus than the quadratic cost. Week 3's argument, seen as a loss surface |
| **§4.2 Gradients at initialization: §4.2.1 Theoretical Considerations and a New Normalized Initialization** | **Read with a pen** | Eqs. (2)–(16): the variance argument. Exercises 6 and 7 implement it |
| §4.2.2 Gradient Propagation Study | Read | Figs. 6–8 and eq. (17): histograms per layer, and the average singular value of the layer Jacobian (0.5 with the old init, about 0.8 with the new one) |
| §4.3 Back-propagated Gradients During Learning | Skim | Fig. 9: during training, the weight gradients' spread per layer diverges more with the old initialization |
| §5 Error Curves and Conclusions | Read Table 1 | The payoff in test error |

## The key idea in plain English

Near initialization a tanh network is almost linear, so each layer multiplies the variance of the signal by a fixed factor: $n_{in}\text{Var}[W]$ going forward and $n_{out}\text{Var}[W]$ going backward. Multiply 5 or 10 such factors and anything other than 1 explodes or vanishes. The old rule $U[-1/\sqrt n, 1/\sqrt n]$ gives a factor of $1/3$ per layer. The fix is to choose $\text{Var}[W]$ so that both factors are close to 1. Forward and backward want slightly different values when the widths differ, so the paper takes the harmonic compromise $2/(n_{in}+n_{out})$. **Analogy:** a line of people whispering a message. If each person speaks a third as loudly as they heard, the message is gone after a few people. Tell everyone to repeat it at the volume they heard it, and it reaches the end of the line, in both directions.

## Key equations

Notation from the paper: $z^i$ is the activation vector of layer $i$ (with $z^0 = x$, the input), $s^i = z^iW^i + b^i$ the pre-activation, $z^{i+1} = f(s^i)$, $n_i$ the width of layer $i$, and $d$ the number of layers. $W^i$ has shape $(n_i, n_{i+1})$: the row-vector layout of CS231n and of this week's build. Variances are over the random initialization, assuming independent weights, inputs of equal variance $\text{Var}[x]$, and the linear regime $f'(s) \approx 1$ (eq. 4).

**The old initialization:**
$$W_{ij} \sim U\!\left[-\frac{1}{\sqrt n}, \frac{1}{\sqrt n}\right]\tag{1}$$
with $n$ the size of the previous layer (the fan-in).

**Forward and backward variances:**
$$\text{Var}[z^i] = \text{Var}[x]\prod_{i'=0}^{i-1} n_{i'}\text{Var}[W^{i'}]\tag{5}$$
$$\text{Var}\!\left[\frac{\partial\,\text{Cost}}{\partial s^i}\right] = \text{Var}\!\left[\frac{\partial\,\text{Cost}}{\partial s^d}\right]\prod_{i'=i}^{d} n_{i'+1}\text{Var}[W^{i'}]\tag{6}$$

Eq. (7) multiplies the two to get the variance of the weight gradient $\partial\,\text{Cost}/\partial w^i$.

**Keeping both products at 1:**
$$\forall i,\ n_i\text{Var}[W^i] = 1\tag{10}$$
$$\forall i,\ n_{i+1}\text{Var}[W^i] = 1\tag{11}$$
$$\forall i,\ \text{Var}[W^i] = \frac{2}{n_i + n_{i+1}}\tag{12}$$

Eq. (10) keeps forward activations at constant variance, eq. (11) does the same for back-propagated gradients, and eq. (12) is the compromise. With all widths equal, eqs. (13)–(14) show that the variance of the *weight* gradient is the same in every layer, even when the back-propagated gradient shrinks. That is why Fig. 8 surprised the authors.

**What the old rule does, and the fix:**
$$n\text{Var}[W] = \frac13\tag{15}$$
$$W \sim U\!\left[-\frac{\sqrt6}{\sqrt{n_j + n_{j+1}}},\ \frac{\sqrt6}{\sqrt{n_j + n_{j+1}}}\right]\tag{16}$$

Eq. (15) follows from $\text{Var}\,U(-b, b) = b^2/3$ with $b = 1/\sqrt n$. Eq. (16), the "normalized initialization", is eq. (12) written as a uniform: $b^2/3 = 2/(n_j + n_{j+1})$ gives $b = \sqrt{6/(n_j+n_{j+1})}$.

**The Jacobian monitored in §4.2.2:**
$$J^i = \frac{\partial z^{i+1}}{\partial z^i}\tag{17}$$

**Worked example.** A layer from 784 to 256 units. Glorot's bound is $\sqrt{6/1040} = 0.0760$, with std $0.0760/\sqrt3 = 0.0439$. The old rule's bound is $1/\sqrt{784} = 0.0357$, with std $0.0206$, so $784 \cdot 0.0206^2 = 1/3$, as eq. (15) says. He initialization for the same layer (next paper) uses std $\sqrt{2/784} = 0.0505$.

## What to notice in the results

- **Table 1** (5 hidden layers): tanh test error drops from 27.15% to **15.60%** on Shapeset-3×2 with the normalized initialization ("Tanh N"), from 1.76% to 1.64% on MNIST, from 55.9% to 52.92% on CIFAR-10 and from 70.58% to 68.57% on Small-ImageNet. The gain is largest on the hardest optimization problem, and sigmoid is the worst everywhere (82.61% on Shapeset).
- **Figs. 6–7:** with the old initialization, the activation and back-propagated gradient histograms narrow layer by layer (the peak at 0 grows toward the top for activations, toward the bottom for gradients). With eq. (16) the layers look alike.
- **§4.2.2:** the average singular value of $J^i$ is about 0.8 with the normalized initialization and 0.5 with the old one. A product of 5 such Jacobians shrinks a gradient by about $0.8^5 = 0.33$ against $0.5^5 = 0.03$.

## 🏢 Internal pairing

None found (searched Broadcast and the MLU catalog, 2026-12-08). The Broadcast introduction to neural networks listed in the Week 4 README covers the same variance argument at an introductory level.

## Since then (as of December 2026)

- **He et al. 2015** ([arXiv:1502.01852](https://arxiv.org/abs/1502.01852), guide: [he-init.md](he-init.md)) redid the derivation for ReLU, which is not linear around 0 and halves the second moment, and got $\text{Var}[W] = 2/n_{in}$. Glorot's eq. (10) with ReLU loses a factor of 2 in variance per layer.
- **Batch normalization** (Ioffe & Szegedy 2015, [arXiv:1502.03167](https://arxiv.org/abs/1502.03167)) and later LayerNorm re-standardize every layer during training, which removes most of the sensitivity this paper fought. **Data-driven inits** such as LSUV (Mishkin & Matas, [arXiv:1511.06422](https://arxiv.org/abs/1511.06422)) measure the variance on a batch and rescale each layer to 1, which is eq. (10) done empirically.
- **Mean-field theory** (Poole et al. 2016, [arXiv:1606.05340](https://arxiv.org/abs/1606.05340); Schoenholz et al. 2017, [arXiv:1611.01232](https://arxiv.org/abs/1611.01232)) made "keep the factor at 1" exact for nonlinear networks of infinite width, the "edge of chaos". Saxe et al. ([arXiv:1312.6120](https://arxiv.org/abs/1312.6120)) showed that orthogonal initialization keeps *all* singular values of eq. (17) at 1, not just their average.
- **μP and its depth extensions** (Yang & Hu, [arXiv:2011.14522](https://arxiv.org/abs/2011.14522); Yang et al., [arXiv:2203.03466](https://arxiv.org/abs/2203.03466); CompleteP, [arXiv:2505.01618](https://arxiv.org/abs/2505.01618)) extend the question from "what variance at step 0?" to "what initialization *and* learning rate per layer keep training stable as width and depth grow?". In November 2026 Pot et al. extended depth-wise learning-rate transfer to constrained spectral optimizers such as Scion ([arXiv:2611.15291](https://arxiv.org/abs/2611.15291)).
- Eq. (16) is still `torch.nn.init.xavier_uniform_` and Keras's default `glorot_uniform` for dense layers, 16 years on.

## Questions

1. Derive eq. (15) from eq. (1). What does it predict for the activation variance after 5 layers of width 1,000 in the linear regime?
2. Why do eqs. (10) and (11) conflict, and when do they agree? For a layer from 784 to 10 units, what are the three variances given by (10), (11) and (12)?
3. Section 3.1 blames sigmoid's saturation on its mean of 0.5. Use eq. (5)'s assumptions to say which assumption sigmoid violates and why tanh doesn't.
4. Eqs. (13)–(14) say the weight-gradient variance is the same in every layer even when the back-propagated gradient shrinks. Explain this from eq. (3), $\partial\text{Cost}/\partial w^i_{l,k} = z^i_l\,\partial\text{Cost}/\partial s^i_k$.
5. Exercise 7 measures a 30-layer tanh network with Glorot weights and finds the forward variance falls to about 0.018 of its first value. The derivation says 1. Which assumption fails, and why does it fail slowly rather than exponentially?

<details><summary>Answers</summary>

1. $W \sim U(-b, b)$ has variance $b^2/3$; with $b = 1/\sqrt n$, $\text{Var}[W] = 1/(3n)$ and $n\text{Var}[W] = 1/3$. By eq. (5) each layer multiplies the variance by $1/3$, so after 5 layers it is $3^{-5} = 1/243$ of $\text{Var}[x]$, whatever the width.
2. The forward pass sums over $n_{in}$ inputs per unit and the backward pass sums over $n_{out}$ outputs per unit, so each wants $\text{Var}[W]$ to be one over its own count. They agree only when $n_{in} = n_{out}$. For 784 → 10: eq. (10) gives $1/784 = 1.28\times10^{-3}$, eq. (11) gives $1/10 = 0.1$, and eq. (12) gives $2/794 = 2.52\times10^{-3}$, much closer to the forward value because the wider side dominates the sum.
3. The derivation assumes zero-mean activations and $f'(0) = 1$, so that $f(s) \approx s$. Sigmoid has $\sigma(0) = 0.5$ and $\sigma'(0) = 1/4$, so its outputs have a large positive mean that the next layer's weights turn into a large, saturating input. Tanh is odd, with $\tanh(0) = 0$ and $\tanh'(0) = 1$, so it fits the linear regime near 0.
4. The weight gradient is the product of the layer's input activation $z^i$ and the back-propagated gradient at its output. Going down the network, the activation variance (eq. 5) is a product over the layers below, and the gradient variance (eq. 6) a product over the layers above. With equal widths, eq. (7) multiplies all $d$ factors exactly once whichever layer you are at, hence $[n\text{Var}(W)]^d$ in eq. (14), independent of $i$. If the factor is below 1, the activations grow toward the bottom as fast as the gradients shrink, and the two cancel.
5. The linear-regime assumption $f'(s) \approx 1$ (eq. 4). $\tanh$ is contractive: $\mathbb{E}[\tanh(s)^2] < \text{Var}[s]$ for any nonzero variance, so with $n\text{Var}[W] = 1$ each layer shrinks the variance a little. The smaller the variance gets, the more linear tanh becomes and the smaller the loss per layer. So the decay slows down as it goes (roughly like $1/l$, not like $\beta^l$).

</details>
