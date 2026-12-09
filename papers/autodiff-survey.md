# Automatic Differentiation in Machine Learning: a Survey

**Atılım Güneş Baydin, Barak A. Pearlmutter, Alexey Andreyevich Radul and Jeffrey Mark Siskind, *Journal of Machine Learning Research* 18(153):1–43, 2018** (arXiv v1 February 2015, v4 February 2018) · [arXiv 1502.05767](https://arxiv.org/abs/1502.05767) · [JMLR](https://jmlr.org/papers/v18/17-468.html) · Week [h2](../weeks/h2/README.md) · Exercise: `weeks/h2/exercises.py` #1 (dual numbers, eq. 5)

> **Why it matters:** this is the reference that fixed the vocabulary (forward mode, reverse mode, tangents, adjoints, JVPs and VJPs) that PyTorch, JAX and your needle all use. It also shows that backpropagation is one special case of a much older and broader toolbox, and points at the tools from that toolbox (Hessian-vector products, checkpointing, fixed-point adjoints, sparsity) that deep learning keeps rediscovering.

## Reading map (~2 h)

Section numbers and titles are copied from the paper (arXiv v4). Equations (1)–(5) are the paper's only numbered equations; the other formulas below are tagged by section.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Read | The four ways to get derivatives, and why "autodiff" is not symbolic differentiation |
| §2 What AD Is Not: §2.1 AD Is Not Numerical Differentiation, §2.2 AD Is Not Symbolic Differentiation | Read | Eqs. (1)–(3); Figure 3 (truncation vs round-off error) and Table 1 (expression swell on the logistic map) |
| Fig. 2 | Study | The same function, $l_4$ of the logistic map, differentiated four ways. Exercise 1's test reproduces its AD column |
| §3 AD and Its Main Modes (opening) | Read | Evaluation traces and Figure 4, the computational graph of the running example |
| §3.1 Forward Mode, §3.1.1 Dual Numbers | Read slowly | Table 2, eq. (4) (the JVP), eq. (5) (dual numbers): Exercises 1 and 4 |
| §3.2 Reverse Mode | Read slowly | Table 3, the VJP, the $n\,c\,\mathrm{ops}(f)$ vs $m\,c\,\mathrm{ops}(f)$ cost statement and the storage cost: HW1 and Exercise 3 |
| §3.3 Origins of AD and Backpropagation | Skim | Who invented what, and when |
| §4 AD and Machine Learning (opening), §4.1 Gradient-Based Optimization | Read | Table 4 and Figure 5 (gradient cost against $n$); Hessian-vector products by reverse-on-forward (Pearlmutter 1994): Exercise 5 and the build |
| §4.2 Neural Networks, Deep Learning, Differentiable Programming | Read | Why frameworks moved from module-level backprop to general AD ("define-by-run") |
| §4.3 Computer Vision, §4.4 Natural Language Processing | Skip | Dated application lists |
| §4.5 Probabilistic Modeling and Inference | Skim | AD inside HMC and variational inference |
| §5 Implementations (opening) | Read | Overheads, perturbation confusion, and why numerical care (log-sum-exp) still matters with AD |
| §5.1 Elemental Libraries, §5.2 Compilers and Source Code Transformation, §5.3 Operator Overloading | Skim | The three ways to build an AD tool; needle and PyTorch are operator overloading with a graph ("tape"), JAX traces and transforms |
| §6 Conclusions | Read | The list of AD techniques ML could still adopt: tape elimination, fixed-point iterations, sparsity by matrix coloring, checkpointing |

## The key idea in plain English

A computer program is a long chain of tiny operations whose derivatives you already know: add, multiply, log, sin. AD applies the chain rule to that chain, with numbers, while (or after) the program runs. Done left to right it's **forward mode**: every value carries its derivative along, like a hiker carrying a slope meter. Done right to left it's **reverse mode**: run the program once, remember the intermediate values, then sweep backward from the output asking "how much does the output change if this value changes?" Forward mode gives one column of the Jacobian per pass, reverse mode one row, which is why reverse mode (backpropagation) wins for a scalar loss with a billion inputs. Neither mode approximates anything, so AD is not numerical differentiation; and it works on values, not formulas, so its cost stays within a small constant of the program's and it handles loops and branches, which symbolic differentiation can't.

## Key equations

$$\frac{\partial f(\mathbf{x})}{\partial x_i} \approx \frac{f(\mathbf{x} + h\mathbf{e}_i) - f(\mathbf{x})}{h} \tag{1}$$

the forward-difference approximation, where $\mathbf{e}_i$ is the $i$-th unit vector and $h > 0$ a small step. Its truncation error is $O(h)$, and $n$ inputs need $n + 1$ evaluations of $f$.

$$\frac{\partial f(\mathbf{x})}{\partial x_i} = \frac{f(\mathbf{x} + h\mathbf{e}_i) - f(\mathbf{x} - h\mathbf{e}_i)}{2h} + O(h^2) \tag{2}$$

the center difference: the first-order error terms cancel. Round-off grows like $u/h$ for machine precision $u$, so there's a best $h$ (Figure 3).

$$\frac{d}{dx}\big(f(x)g(x)\big) = \Big(\frac{d}{dx}f(x)\Big)g(x) + f(x)\Big(\frac{d}{dx}g(x)\Big) \tag{3}$$

the product rule, used to show why symbolic derivatives swell: $f$ and $g$ each appear twice on the right.

$$J_f\,\mathbf{r} = \begin{bmatrix}\frac{\partial y_1}{\partial x_1} & \cdots & \frac{\partial y_1}{\partial x_n}\\ \vdots & \ddots & \vdots\\ \frac{\partial y_m}{\partial x_1} & \cdots & \frac{\partial y_m}{\partial x_n}\end{bmatrix}\begin{bmatrix}r_1\\ \vdots\\ r_n\end{bmatrix} \tag{4}$$

the Jacobian-vector product of $f:\mathbb{R}^n\to\mathbb{R}^m$ at a point, which one forward pass computes by seeding the input tangents with $\dot{\mathbf{x}} = \mathbf{r}$.

$$f(v + \dot v\epsilon) = f(v) + f'(v)\,\dot v\,\epsilon \tag{5}$$

dual numbers: $v, \dot v \in \mathbb{R}$ and $\epsilon$ is nilpotent ($\epsilon^2 = 0$, $\epsilon \ne 0$). If every elementary operation respects (5), so does every composition, and the derivative of a program is the $\epsilon$-coefficient of running it on $x + 1\epsilon$.

$$J_f^\top\mathbf{r} \;\;\text{(computed by reverse mode, seeding } \bar{\mathbf y} = \mathbf r\text{)},\qquad \mathrm{cost}_{\text{fwd}}(J_f) = n\,c\,\mathrm{ops}(f),\quad \mathrm{cost}_{\text{rev}}(J_f) = m\,c\,\mathrm{ops}(f) \tag{§3.2}$$

where $\mathrm{ops}(f)$ is the operation count of $f$ and $c$ is a constant, guaranteed below 6 and typically 2 to 3 (Griewank and Walther 2008). Reverse mode's price is memory: in the worst case it grows with the number of operations.

$$\mathbf{H}_f\mathbf{v} = \nabla\big(\nabla f\cdot\mathbf{v}\big) \tag{§4.1}$$

the Hessian-vector product: forward mode gives the directional derivative $\nabla f\cdot\mathbf v$ (seed $\dot{\mathbf x} = \mathbf v$), and reverse mode applied to that gives $\mathbf H_f\mathbf v$ in $O(n)$ time, without forming the $n\times n$ Hessian (Pearlmutter 1994).

**Worked example (Tables 2 and 3).** $y = \ln x_1 + x_1x_2 - \sin x_2$ at $(x_1, x_2) = (2, 5)$. Forward mode with $\dot x_1 = 1$: $\dot v_1 = 1/2$ for $\ln$, $\dot v_2 = 5$ for the product, $\dot v_3 = 0$ for $\sin x_2$, so $y = 11.652$ and $\dot y = 5.5$. Reverse mode gives both partials in one backward sweep: $\bar x_1 = 5.5$ and $\bar x_2 = x_1 - \cos x_2 = 1.716$. Exercise 1's first test checks your `Dual` against these numbers.

## What to notice in the results

- **Table 4 and Figure 5** (the Helmholtz free-energy function, $n$ up to 50): relative to evaluating $f$ at the same $n$, the gradient by reverse mode stays at about 2× (1.52 at $n = 1$, 1.96 at $n = 50$), forward mode grows to 7.69×, and central differences to 28.63×. That's the $m\,c\,\mathrm{ops}(f)$ vs $n\,c\,\mathrm{ops}(f)$ statement measured.
- **Figure 3**: the error of forward and center differences against $h$ is V-shaped on a log-log plot, truncation on the right and round-off on the left. Your build's experiment E5 reproduces this shape, plus a third effect the figure doesn't have: ReLU kinks.
- **Table 1**: the symbolic derivative of the logistic map grows much faster than the map itself; AD's cost stays proportional.

## 🏢 Internal pairing

No reading-group recording on this paper was found (searched Broadcast, the MLU portal and the wiki, 2026-12-08). Two internal talks cover the same ground from the systems side: [*Graph-level auto differentiation*](https://broadcast.amazon.com/videos/302931) 🏢 (about 50 min, estimated from its transcript), which surveys how frameworks implement reverse mode (operator overloading with a tape, as PyTorch does at runtime, versus source transformation, as TensorFlow 1 did) and how control flow complicates it; and [*Automatic Differentiation on Low-level Statements*](https://broadcast.amazon.com/videos/473901) 🏢 (about 40 min, estimated), which contrasts runtime taping with ahead-of-time differentiation of an IR (TensorFlow, JAX, TVM's Relay), forward with reverse mode, and graph-level with tensor-level (loop and statement) differentiation, including AD in TVM. Both pair with §5.

## Since then (as of December 2026)

- **Frameworks became the survey's "general-purpose AD"**: PyTorch's define-by-run autograd with `torch.func` (`jvp`, `vjp`, `jacfwd`, `jacrev`, `hessian`) and JAX's composable transformations, which derive reverse mode by linearizing and transposing forward-mode rules. PyTorch keeps both a backward and a forward formula per op in [`derivatives.yaml`](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/tools/autograd/derivatives.yaml) (this week's code reading).
- **Higher order without nesting**: Taylor-mode AD shipped as [`jax.experimental.jet`](https://docs.jax.dev/en/latest/jax.experimental.jet.html), which propagates truncated Taylor polynomials instead of nesting first-order AD (Exercise 8).
- **Implicit differentiation** grew into deep equilibrium models (Bai, Kolter and Koltun 2019, [arXiv 1909.01377](https://arxiv.org/abs/1909.01377)) and differentiable optimization layers; the survey's §6 had pointed at fixed-point adjoints (Christianson 1994). Blondel and Roulet's [*The Elements of Differentiable Programming*](https://arxiv.org/abs/2403.14606) (v4, August 2026) is the modern textbook treatment, including Gauss–Newton products and the implicit function theorem.
- **Curvature as a diagnostic**: HVPs plus Lanczos underpin the edge-of-stability line of work (Cohen et al. 2021, [arXiv 2103.00065](https://arxiv.org/abs/2103.00065)) and, in November 2026, a per-singular-direction curvature analysis of Muon's updates ([arXiv 2611.24644](https://arxiv.org/abs/2611.24644)).
- **Sparsity by coloring**, another §6 item, gives exact Hessians of local machine-learned interatomic potentials in $O(N)$ ([arXiv 2609.24720](https://arxiv.org/abs/2609.24720), September 2026).
- **Forward mode for training** returned as "forward gradients" (a JVP along a random direction); July 2026 work splits a network so only the trunk uses the noisy forward estimate ([arXiv 2607.16612](https://arxiv.org/abs/2607.16612)).

## Questions

1. Using eq. (2) and a machine precision $u$, estimate the best step $h$ for a center difference, and say why a gradient check in float32 needs a much larger $h$ than in float64.
2. Why does forward mode need $n$ passes for the gradient of $f:\mathbb{R}^n\to\mathbb{R}$, and reverse mode only one? What does reverse mode pay for that?
3. Derive the dual-number rule for division from eq. (5), and use it to compute the derivative of $1/x$ at $x = 2$.
4. What is "perturbation confusion" (§5), and give a two-line nested derivative where an implementation without tags gets the wrong answer.
5. §4.1 computes $\mathbf H_f\mathbf v$ "reverse-on-forward". Name the other two compositions that give the same product, and which one your needle build uses and why.

<details><summary>Answers</summary>

1. The total error is about $\tfrac{h^2}{6}|f'''| + \tfrac{u|f|}{h}$, minimized near $h \sim u^{1/3}$ (for $|f| \approx |f'''| \approx 1$): about $5\times10^{-6}$ in float64 ($u \approx 1.1\times10^{-16}$) and $4\times10^{-3}$ in float32 ($u \approx 6\times10^{-8}$), with best errors near $u^{2/3}$: about $10^{-11}$ and $10^{-5}$. So a float32 check uses $h \approx 10^{-3}$ and can't promise more than about 4 to 5 digits.
2. A forward pass seeds one input direction and gives one column of the Jacobian ($\partial f/\partial x_j$ for one $j$), so the full gradient needs $n$ passes. A reverse pass seeds the single output and gives the whole row, all $n$ partials, in one sweep. The price is storage: every intermediate value needed by the backward sweep must be kept (or recomputed), so memory grows with the length of the computation.
3. With $u + \dot u\epsilon$ and $v + \dot v\epsilon$: $\frac{u + \dot u\epsilon}{v + \dot v\epsilon} = \frac{(u + \dot u\epsilon)(v - \dot v\epsilon)}{v^2} = \frac{u}{v} + \frac{\dot uv - u\dot v}{v^2}\epsilon$, using $\epsilon^2 = 0$. For $1/x$ at 2 with $\dot x = 1$: $(0\cdot2 - 1\cdot1)/4 = -0.25$.
4. When two differentiations are active at once, their infinitesimals must be kept distinct. In $\tfrac{d}{dx}\big[x\cdot\tfrac{d}{dy}(x + y)\big|_{y=1}\big]$ the inner derivative is 1, so the answer is 1. An untagged dual-number implementation lets the outer perturbation of $x$ leak into the inner derivative and returns 2.
5. Forward-over-reverse (`jvp` of `grad`, JAX's usual choice) and reverse-over-reverse (`grad` of $\langle\nabla f, \mathbf v\rangle$); reverse-over-forward is the survey's. Needle has only reverse mode, so the build uses reverse-over-reverse, which works because HW1's `gradient()` methods return needle Tensors and the backward pass is itself differentiable.

</details>
