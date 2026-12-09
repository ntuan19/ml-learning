# The Matrix Calculus You Need For Deep Learning

**Terence Parr and Jeremy Howard, arXiv preprint 2018** · [arXiv:1802.01528](https://arxiv.org/abs/1802.01528) (v3, July 2018; also as a web article at [explained.ai](https://explained.ai/matrix-calculus/index.html)) · Week [w01](../weeks/w01/README.md) · Exercise: `weeks/w01/exercises.py` #6

> **Why it matters:** Backpropagation is the chain rule applied to vectors and matrices. This paper builds exactly the rules you need, one element at a time, until the gradient of a neuron's loss falls out. After it you can derive a layer's gradient yourself instead of trusting a framework.

## Reading map (~1.25 h)

Section numbers and titles are copied from the paper (arXiv v3, 33 pages). The paper numbers none of its equations or figures, so this guide cites results by section.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Skim | The running example: a neuron, activation(x) = max(0, w · x + b), and its loss |
| §2 Review: Scalar derivative rules | Skip | Single-variable calculus; 3Blue1Brown covered it |
| §3 Introduction to vector calculus and partial derivatives | Skim | The gradient of f(x, y) written as a row vector |
| §4 Matrix calculus (opening page) | Read | The first Jacobian, and the note that the paper uses the *numerator layout* while many papers and libraries use its transpose |
| §4.1 Generalization of the Jacobian | Read | The m × n Jacobian, one row per output |
| §4.2 Derivatives of vector element-wise binary operators | Read | The "element-wise diagonal condition": the Jacobian of w ⊗ x is diagonal |
| §4.3 Derivatives involving scalar expansion | Read | Adding or multiplying a vector by a scalar |
| §4.4 Vector sum reduction | Read | ∂ sum(x)/∂x = 1ᵀ, a row of ones |
| §4.5 The Chain Rules: §4.5.1 Single-variable chain rule, §4.5.2 Single-variable total-derivative chain rule | Skim | The four-step recipe (introduce intermediate variables, differentiate each, multiply, substitute back) and why the total derivative adds terms |
| §4.5.3 Vector chain rule | Read carefully | The one rule that contains all the others |
| §5 The gradient of neuron activation | Read | The payoff: ∂ activation/∂w |
| §6 The gradient of the neural network loss function: §6.1 The gradient with respect to the weights, §6.2 The derivative with respect to the bias | Read with a pen | Exercise 6 implements this. Watch where the piecewise condition goes (question 4) |
| §7 Summary | Skip | |
| §8 Matrix Calculus Reference (§8.1–8.5) | Keep open | A two-page cheat sheet of every rule in the paper |
| §9 Notation, §10 Resources | Skim | |

## The key idea in plain English

Don't memorize matrix-calculus identities. Break every expression into simple pieces, write each piece's Jacobian, and multiply the Jacobians in order. Most pieces in a network are element-wise (each output depends only on the matching input), so their Jacobians are diagonal, and the matrix products collapse into element-wise products. **Analogy:** a Jacobian is an exchange-rate table that says how much each output moves per unit of each input. Converting dollars to euros to yen multiplies two tables, and the order matters. An element-wise operation is a table with entries only on the diagonal, like a currency that converts one-to-one and touches nothing else.

## Key equations

All are in the paper's numerator layout: the derivative of a scalar with respect to a vector is a *row*. Your code keeps gradients in the shape of the parameter, which is the transpose.

**Jacobian (§4.1).** For $y = f(x)$ with $x \in \mathbb{R}^n$ and $y \in \mathbb{R}^m$,

$$\frac{\partial y}{\partial x} \in \mathbb{R}^{m\times n},\qquad \left(\frac{\partial y}{\partial x}\right)_{ij} = \frac{\partial y_i}{\partial x_j}\tag{§4.1}$$

**Element-wise operations (§4.2).** When $y_i$ depends only on $w_i$ and $x_i$, the Jacobian is diagonal:

$$\frac{\partial (w + x)}{\partial w} = I,\qquad \frac{\partial (w \otimes x)}{\partial w} = \mathrm{diag}(x),\qquad \frac{\partial (w \otimes x)}{\partial x} = \mathrm{diag}(w)\tag{§4.2}$$

where $\otimes$ is the element-wise (Hadamard) product.

**Scalar expansion (§4.3).** For a scalar $z$: $\frac{\partial(x + z)}{\partial x} = I$, $\frac{\partial(x+z)}{\partial z} = \vec 1$, $\frac{\partial(xz)}{\partial x} = Iz$ and $\frac{\partial(xz)}{\partial z} = x$.

**Sum reduction (§4.4).**

$$\frac{\partial\, \mathrm{sum}(x)}{\partial x} = \vec 1^{\,\top},\qquad \frac{\partial\, \mathrm{sum}(xz)}{\partial z} = \mathrm{sum}(x)\tag{§4.4}$$

**Vector chain rule (§4.5.3).** For $f:\mathbb{R}^k \to \mathbb{R}^m$ and $g:\mathbb{R}^n \to \mathbb{R}^k$,

$$\frac{\partial}{\partial x} f(g(x)) = \frac{\partial f}{\partial g}\,\frac{\partial g}{\partial x}\qquad (m\times k)\,(k\times n)\tag{§4.5.3}$$

If both are element-wise, it collapses to $\mathrm{diag}\big(\frac{\partial f_i}{\partial g_i}\frac{\partial g_i}{\partial x_i}\big)$.

**The neuron (§5).** With $z = w\cdot x + b$: $\frac{\partial z}{\partial w} = x^\top$ and $\frac{\partial z}{\partial b} = 1$, so

$$\frac{\partial\,\mathrm{activation}}{\partial w} = \begin{cases}\vec 0^{\,\top} & z \le 0\\ x^\top & z > 0\end{cases},\qquad \frac{\partial\,\mathrm{activation}}{\partial b} = \begin{cases}0 & z \le 0\\ 1 & z > 0\end{cases}\tag{§5}$$

**The loss (§6).** For $N$ samples $x_i$ (the rows of $X$) with targets $y_i$, $C(w, b) = \frac1N\sum_{i=1}^N \big(y_i - \max(0, w\cdot x_i + b)\big)^2$. With the error $e_i = w\cdot x_i + b - y_i$, the paper's result for the active case is

$$\frac{\partial C}{\partial w} = \frac{2}{N}\sum_{i=1}^{N} e_i\, x_i^\top,\qquad \frac{\partial C}{\partial b} = \frac{2}{N}\sum_{i=1}^{N} e_i\tag{§6.1, §6.2}$$

where the sums should run only over the samples with $w\cdot x_i + b > 0$ (question 4).

**Shape walk-through (the hand example in the tests).** Take $w = (1, -1)$, $b = 0.5$, $x_1 = (1, 0)$, $x_2 = (0, 2)$, $y = (1, 0)$. Then $z = (1.5, -1.5)$, so only sample 1 is active, with $e_1 = 0.5$. $C = \frac12(0.5^2 + 0^2) = 0.125$, $\partial C/\partial w = \frac22 \cdot 0.5\cdot(1, 0) = (0.5, 0)$ and $\partial C/\partial b = 0.5$. In NumPy the whole thing is `g = (2/N) * e * (z > 0)`, then `X.T @ g` (shape `(d,)`, the transpose of the paper's row) and `g.sum()`.

## What to notice in the results

The paper has no experiments: its results are derivations. Notice four things.
- **§4.2's diagonal condition is why element-wise layers are cheap.** Backprop through them is an element-wise multiply, O(n), never a product with an n × n diagonal matrix.
- **§4.5.3 contains the other chain rules.** The single-variable and total-derivative rules are special cases. The order of the product matters, because the shapes are (m × k)(k × n).
- **§6.1 reads as a weighted average.** The gradient is the average of the inputs $x_i$ weighted by their errors $e_i$, which is why large errors dominate a gradient step.
- **§8's tables use the numerator layout.** When you implement them, transpose to the parameter's shape, and check with a central difference.

## 🏢 Internal pairing

None found (searched 2026-12-08 on Broadcast and the MLU portal for the paper's title, its authors, "matrix calculus" and "backpropagation"). The nearest internal material is the gradient and gradient-descent labs of MLU [*Mathematical Fundamentals for Machine Learning*](https://portal.mlu.aws.dev/courses/technique-math/) 🏢 (its stated outcome: compute derivatives and gradients and implement gradient descent in PyTorch and NumPy), already in Week 1's 🏢 time-box.

## Since then (as of December 2026)

- **A fuller course on the same idea.** Bright, Edelman and Johnson, [*Matrix Calculus (for Machine Learning and Beyond)*](https://arxiv.org/abs/2501.14787) (MIT course notes, January 2025), treat derivatives as linear operators. That handles what this paper stops short of: functions of matrices such as inverses and factorizations, and reverse-mode ("adjoint") differentiation.
- **Frameworks expose the paper's objects directly.** PyTorch's [`torch.func`](https://docs.pytorch.org/docs/stable/func.html) computes Jacobians (`jacrev`, `jacfwd`) and vector–Jacobian products (`vjp`) as functions. Week 1's tests compare your gradients against PyTorch autograd.
- **Exact second derivatives of a whole Transformer block.** Petrov, Kiselev, Meshkov and Grabovoy, [*Closing the Curvature Gap: Full Transformer Hessians*](https://arxiv.org/abs/2510.16927) (v1 October 2025, v2 August 2026), derive the closed-form Hessian of a full block with LayerNorm, the FFN and residuals, and check it against autodiff: this paper's method, carried to second order.
- **Optimizers analysed with these tools.** Muon orthogonalizes each weight matrix's update; Shulgin, Laing, Orvieto and Richtárik, [*A Quadratic Lens on Muon's Polar Update*](https://arxiv.org/abs/2610.30280) (October 2026), study it on matrix quadratics with exactly this week's calculus and SVD.

## Questions

1. The paper writes $\partial(w\cdot x)/\partial w = x^\top$, but after `(w @ x).backward()` PyTorch's `w.grad` has the shape of `w`. Reconcile the two.
2. Why is the Jacobian of an element-wise operation diagonal, and what does that mean for the cost of backprop through it?
3. Derive $\partial(w\cdot x)/\partial w$ with the vector chain rule, from §4.4's sum and §4.2's $\otimes$.
4. The last lines of §6.1 attach the condition "$w\cdot x_i + b \le 0$" to the whole sum. Write the correct per-sample gradient and its vectorized NumPy form. What is the gradient when every sample is inactive?
5. §5 uses $\frac{d}{dz}\max(0, z) = 0$ at $z = 0$. Is that a derivative? What does PyTorch return there, and when does the choice matter?

<details><summary>Answers</summary>

1. They are transposes. The paper uses the numerator layout, where the derivative of a scalar with respect to an $n$-vector is a $1 \times n$ row. Frameworks store the gradient in the parameter's shape (the denominator layout), so `w.grad` equals $x$. The numbers are the same, and only the bookkeeping differs. Pick one convention per derivation and check it with a central difference.
2. Output $i$ depends only on inputs $w_i$ and $x_i$, so $\partial y_i/\partial w_j = 0$ for $j \ne i$ (§4.2). Backprop needs only the vector–Jacobian product $v^\top \mathrm{diag}(d) = v \otimes d$, which costs $O(n)$ instead of the $O(n^2)$ of a dense Jacobian. Every activation function, dropout mask and residual addition is handled this way.
3. Let $u = w \otimes x$ and $y = \mathrm{sum}(u)$. Then $\frac{\partial y}{\partial w} = \frac{\partial y}{\partial u}\frac{\partial u}{\partial w} = \vec 1^{\,\top}\mathrm{diag}(x) = x^\top$. This is exactly how §5 does it.
4. The condition is per sample: $\frac{\partial C}{\partial w} = \frac2N\sum_{i:\,w\cdot x_i + b > 0} e_i x_i^\top$ and $\frac{\partial C}{\partial b} = \frac2N\sum_{i:\,w\cdot x_i + b > 0} e_i$. In NumPy (gradient-shaped): `g = (2/N) * e * (z > 0)`, then `dw = X.T @ g` and `db = g.sum()`. Inactive samples still add $y_i^2$ to the loss but nothing to the gradient. When every sample is inactive, the gradient is exactly zero and gradient descent can never revive the neuron: a "dead ReLU". The tests check both the mixed and the all-inactive cases.
5. $\max(0, z)$ has no derivative at $z = 0$, and any value in $[0, 1]$ is a valid subgradient. PyTorch's `relu` passes gradient only where the input is positive, so it returns 0 at exactly 0, the same as the paper. It rarely matters, because a pre-activation that is exactly 0.0 is rare in floating point. It does matter in edge cases, for example a zero-initialized layer whose units all start at $z = 0$ and get no gradient at all, or a gradient check placed exactly on the kink, where central differences return 0.5.

</details>
