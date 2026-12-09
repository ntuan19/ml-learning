# Week 4 lecture notes · Backprop from scratch

These notes are the lesson. Read them with a pen, and run every code block top to bottom in one session: each `assert` checks a claim from the text.

**Notation.** A batch is a matrix with one example per row, as in CS231n and in Glorot & Bengio: a layer computes $Y = XW + b$ with $X \in \mathbb{R}^{B\times n_{in}}$, $W \in \mathbb{R}^{n_{in}\times n_{out}}$ and $b \in \mathbb{R}^{n_{out}}$. (PyTorch stores `nn.Linear` weights the other way round, as $(n_{out}, n_{in})$, and computes $XW^\top$; §7.4 shows why that matters.) $L$ is always a scalar loss. For any intermediate value $v$, the **adjoint** $\bar v = \partial L/\partial v$ has the shape of $v$: it is what your code stores in `v.grad`. $\odot$ is the elementwise product.

## 0. Learning objectives

By the end you can:
1. Run reverse-mode differentiation by hand on a small graph, explain why it needs a reverse topological order and why gradients add up, and implement it without recursion.
2. Derive the local vector-Jacobian products (VJPs) of GELU, softmax, cross-entropy with label smoothing and padding, an embedding lookup, broadcasting and matmul.
3. Backpropagate through an MLP in matrix form, and count its FLOPs (about 6 per parameter per example) and its activation memory.
4. Derive Glorot's and He's initializations from the variance of a single layer, and predict how any initialization makes a signal grow or die with depth.
5. Trade compute for memory with activation checkpointing, and derive the $\sqrt{L}$ rule.
6. Gradient-check all of the above, and recognize the common bugs from their symptoms.

## 1. Graphs, the chain rule, and why gradients add

**Intuition.** Think of the loss as a bill and backprop as working out who owes what. The last node is told "you owe 1 per unit of loss". Every node then passes the bill on to its inputs, in proportion to how strongly each input moved it. A node that fed two consumers is billed by both, so its share is the sum of the two. Each node must wait until every consumer has sent its bill before it can pass its own total on.

**Definition.** A *computation graph* is a directed acyclic graph. Each node computes $v_i = f_i(\text{parents}(v_i))$ with a primitive operation, and the last node is $L$. The multivariate chain rule gives every adjoint:

$$\bar v_j \;=\; \sum_{i\,:\,v_j \in \text{parents}(v_i)} \bar v_i\,\frac{\partial v_i}{\partial v_j}, \qquad \bar L = 1. \tag{1.1}$$

Two facts follow, and every bug in this week's debug drill D1 and Exercise 5 breaks one of them. First, $\bar v_j$ is complete only after **all** its consumers $v_i$ have been processed, so nodes must be visited in reverse topological order. Second, the sum means each consumer **adds** its term: `parent.grad += local * node.grad`, never `=`.

**Worked example.** $L = (ab + a)^2$ at $a = 2$, $b = -3$.

| Forward | value | Backward | value |
|---|---|---|---|
| $c = ab$ | $-6$ | $\bar L = 1$ | 1 |
| $d = c + a$ | $-4$ | $\bar d = 2d\,\bar L$ | $-8$ |
| $L = d^2$ | 16 | $\bar c = \bar d$ | $-8$ |
| | | $\bar b = \bar c\,a$ | $-16$ |
| | | $\bar a = \bar d \cdot 1 + \bar c\,b$ | $-8 + 24 = 16$ |

$a$ is used twice (in $c$ and in $d$), so its adjoint has two terms. Check against the closed form $L = a^2(b+1)^2$: $\partial L/\partial a = 2a(b+1)^2 = 16$ and $\partial L/\partial b = 2a^2(b+1) = -16$.

```python
import math
import numpy as np
import torch
import torch.nn.functional as F

a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(-3.0, requires_grad=True)
L = (a * b + a) ** 2
L.backward()
assert L.item() == 16.0 and a.grad.item() == 16.0 and b.grad.item() == -16.0
```

## 2. Forward mode and reverse mode

**Intuition.** Differentiating a chain $f = f_3 \circ f_2 \circ f_1$ means multiplying Jacobians, $J = J_3 J_2 J_1$, and there are two orders to do it in. *Forward mode* pushes a direction $u$ through from the input, $J_3(J_2(J_1 u))$: a Jacobian-vector product (JVP), one pass per input direction. *Reverse mode* pulls a row vector back from the output, $((\bar y^\top J_3) J_2) J_1$: a vector-Jacobian product (VJP), one pass per output. A loss has millions of inputs (the parameters) and one output, so reverse mode gets the whole gradient in a single backward pass. Forward mode would need one pass per parameter. Like asking "how does the bill change if any one item's price changes?": you can reprice items one at a time (forward), or walk the receipt once from the total (reverse).

**Cost.** One reverse pass costs a small constant multiple of the forward pass. This is the "cheap gradient principle" of automatic differentiation (Baydin et al., [*Automatic differentiation in machine learning: a survey*](https://arxiv.org/abs/1502.05767), §3). For a network made of matmuls the multiple is exactly 2 (§6.3). The price is memory: the backward pass needs values from the forward pass, so they must be kept or recomputed (§8).

**Worked example.** Forward mode on the same $L$, seeded with $\dot a = 1, \dot b = 0$: $\dot c = \dot a b + a \dot b = -3$, $\dot d = \dot c + \dot a = -2$, $\dot L = 2d\,\dot d = 16$. That is $\partial L/\partial a$ only; $\partial L/\partial b$ needs a second pass seeded with $\dot b = 1$.

```python
f = lambda a, b: (a * b + a) ** 2
a0, b0 = torch.tensor(2.0), torch.tensor(-3.0)
_, dL_da = torch.func.jvp(f, (a0, b0), (torch.tensor(1.0), torch.tensor(0.0)))   # one input direction
_, vjp = torch.func.vjp(f, a0, b0)
grads = vjp(torch.tensor(1.0))                                                   # every input at once
assert dL_da.item() == 16.0 and [g.item() for g in grads] == [16.0, -16.0]
```

## 3. The engine

**What a node stores.** Its value, its adjoint, its parents, and a way to send gradient back to them. Two designs exist. In Karpathy's micrograd each operation attaches a closure, `out._backward`, which adds into its parents' `.grad`. In his later [microgpt](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) each node stores the local derivatives $\partial v_i/\partial v_j$ as plain numbers when it is created (`_local_grads`), and one generic loop applies (1.1). Exercise 5 uses the second design: it is shorter, and it makes (1.1) literal. Tensors need the first design, because their local Jacobians are too big to store (§5.1). So the build's `Tensor` stores a VJP closure for each operation instead.

**Topological order.** Exercise 5's test builds $b = a\cdot a$, $c = b\cdot a$, $e = (c + b)\cdot b$, which is $e = a^5 + a^4$. At $a = 2$, $\bar b$ collects three terms, $(c+b) + b + b\,a = 12 + 4 + 8 = 24$. Then $\bar a = \bar b \cdot 2a + \bar c\, b = 96 + 16 = 112 = 5a^4 + 4a^3$. An engine that processes $b$ before all three of its consumers have reported gets a smaller $\bar b$, and every gradient below it is wrong. A depth-first *post-order* walk appends a node only after all its parents. Reversed, that list puts every node before its parents, so each node comes after all its consumers.

**No recursion.** micrograd builds the order with a recursive function, and Python stops recursion at a depth of 1,000 by default. A chain of 10,000 operations (an unrolled recurrent net, or the test's `y = y * 0.9999` loop) raises `RecursionError`. Use an explicit stack that holds `(node, parents_done)` pairs:

```python
def topo_order(root, parents):
    """Post-order DFS without recursion: every node appears after all of its parents."""
    order, seen, stack = [], set(), [(root, False)]
    while stack:
        node, done = stack.pop()
        if done:
            order.append(node)
        elif node not in seen:
            seen.add(node)
            stack.append((node, True))                       # revisit after the parents
            stack.extend((p, False) for p in parents[node] if p not in seen)
    return order

graph = {"e": ["s", "b"], "s": ["c", "b"], "c": ["b", "a"], "b": ["a", "a"], "a": []}
order = topo_order("e", graph)
assert all(order.index(p) < order.index(v) for v in graph for p in graph[v])
deep = {i: [i - 1] if i else [] for i in range(10_000)}
assert len(topo_order(9_999, deep)) == 10_000                  # recursion would fail here
```

**Accumulation and `zero_grad`.** Leaf gradients keep accumulating across `backward()` calls, in PyTorch and in Exercise 5. That is a feature: it lets you sum gradients over several micro-batches before one optimizer step. It is also why every training loop calls `zero_grad()`. Debug drill D1 breaks the other kind of accumulation. One branch of one operation writes `=` where it should write `+=`. That is invisible on a single neuron, but wrong wherever a value is used twice. In a two-layer net the first layer's inputs fan out to every neuron, so the first layer's gradients go wrong while the last two layers stay right.

## 4. Local derivatives you will need

### 4.1 Elementwise functions

For $y = f(x)$ elementwise, the Jacobian is diagonal, so the VJP is just $\bar x = \bar y \odot f'(x)$.

| $f$ | $f'$ | note |
|---|---|---|
| ReLU, $\max(x, 0)$ | $\mathbb{1}[x > 0]$ | PyTorch uses 0 at exactly $x = 0$ |
| $\tanh$ | $1 - \tanh^2 x$ | compute it from the saved **output** |
| sigmoid $\sigma$ | $\sigma(1 - \sigma)$ | also from the output |
| GELU, $x\,\Phi(x)$ | $\Phi(x) + x\,\varphi(x)$ | $\Phi$ and $\varphi$ are the standard normal CDF and density |

**GELU** (Hendrycks & Gimpel, [arXiv:1606.08415](https://arxiv.org/abs/1606.08415)) is the activation in BERT, GPT-2 and ViT. You can read it as "multiply $x$ by the probability that a standard normal falls below $x$". The product rule gives $f'(x) = \Phi(x) + x\varphi(x)$, so $f'(0) = 1/2$, $f(1) = \Phi(1) = 0.8413$ and $f'(1) = 0.8413 + 0.2420 = 1.0833$. Unlike ReLU, GELU is not monotone. It dips to $-0.170$ at $x = -0.752$, and its slope rises above 1 for positive $x$ ($f'(3) = 1.012$). The tanh form, $\tfrac12 x\,(1 + \tanh u)$ with $u = \sqrt{2/\pi}\,(x + 0.044715x^3)$, is what GPT-2 shipped. Its derivative is $\tfrac12(1 + \tanh u) + \tfrac12 x\,(1 - \tanh^2 u)\,\sqrt{2/\pi}\,(1 + 3\cdot 0.044715x^2)$. The two forms differ by at most $4.7\times10^{-4}$ (near $x = 2.70$). Keep the two numerically safe: `np.tanh` saturates cleanly to $\pm1$, while writing tanh as $(e^{2u}-1)/(e^{2u}+1)$, or its derivative as $1/\cosh^2 u$, overflows at $|x| = 10^4$. $e^{-x^2/2}$ underflows to 0, which is harmless.

```python
from scipy.special import erf

def gelu_and_grad(x):
    cdf, pdf = 0.5 * (1 + erf(x / math.sqrt(2))), np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    return x * cdf, cdf + x * pdf

x = torch.tensor([-0.7517915, 0.0, 1.0, 3.0], dtype=torch.float64, requires_grad=True)
F.gelu(x).sum().backward()
y, dy = gelu_and_grad(x.detach().numpy())
assert np.allclose(dy, x.grad.numpy(), atol=1e-12)
assert abs(y[0] + 0.170) < 1e-3 and abs(dy[0]) < 1e-6          # the minimum of GELU
assert abs(y[2] - 0.8413) < 1e-4 and abs(dy[2] - 1.0833) < 1e-4 and dy[3] > 1
```

### 4.2 Broadcasting, and why you must unbroadcast

If $y = x + b$ with $x$ of shape $(B, n)$ and $b$ of shape $(n,)$, NumPy copies $b$ into every row. A value used $B$ times gets the sum of $B$ gradients, by (1.1), so $\bar b = \sum_{\text{rows}} \bar y$. The general rule, `unbroadcast(grad, shape)`, has two steps. First, sum away the leading axes that broadcasting prepended. Then, for every axis where the input had size 1 and the output doesn't, sum with `keepdims=True`. Example: in $((x + b) \odot c)$ with $c$ of shape $(4, 1)$, $\bar c = \sum_{\text{axis }1} \bar y \odot (x + b)$, kept as $(4, 1)$. Forgetting this either crashes on a shape mismatch, or worse, silently gives a bias gradient with a batch dimension that then broadcasts into the update.

```python
def unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for ax, n in enumerate(shape):
        if n == 1 and g.shape[ax] != 1:
            g = g.sum(axis=ax, keepdims=True)
    return g

rng = np.random.default_rng(0)
xs, bs, cs = rng.normal(size=(4, 3)), rng.normal(size=3), rng.normal(size=(4, 1))
xt, bt, ct = (torch.tensor(v, requires_grad=True) for v in (xs, bs, cs))
((xt + bt) * ct).sum().backward()
gy = np.ones((4, 3))
assert np.allclose(unbroadcast(gy * cs, bs.shape), bt.grad.numpy())
assert np.allclose(unbroadcast(gy * (xs + bs), cs.shape), ct.grad.numpy())
```

### 4.3 Matmul

From Week 1 (§5.3): if $Y = XW$, then $\bar X = \bar Y W^\top$ and $\bar W = X^\top \bar Y$. The shapes force the answer: $\bar W$ must be $(n_{in}, n_{out})$, and the only product of $X$ $(B, n_{in})$ and $\bar Y$ $(B, n_{out})$ with that shape is $X^\top \bar Y$, which sums over the batch.

### 4.4 Embedding lookup is a one-hot matmul

`out = W[ids]` equals $\text{onehot}(ids)\,W$, a $(T, V)$ by $(V, D)$ matmul. By §4.3, $\bar W = \text{onehot}(ids)^\top\,\overline{out}$: row $v$ of $\bar W$ is the **sum** of the output gradients at every position whose id is $v$. That is a scatter-add. NumPy's `dW[ids] += g` looks like one, but fancy-index assignment is buffered: with a repeated id, only one of the repeats lands. `np.add.at` is the unbuffered version. In a language model this bug means frequent tokens (which repeat in every batch) get a fraction of their gradient.

```python
g = np.arange(12.0).reshape(4, 3)
ids = np.array([1, 1, 1, 3])
wrong = np.zeros((5, 3)); wrong[ids] += g
right = np.zeros((5, 3)); np.add.at(right, ids, g)
assert np.array_equal(wrong[1], [6, 7, 8])                       # only the last repeat survived
assert np.array_equal(right[1], g[:3].sum(axis=0))               # [9, 12, 15]
assert np.array_equal(right, np.eye(5)[ids].T @ g)               # the one-hot matmul
```

## 5. Softmax and cross-entropy

### 5.1 Derivation: the softmax VJP without the Jacobian

For $s = \text{softmax}(z)$, Week 1 derived the Jacobian $J = \text{diag}(s) - ss^\top$, which is symmetric. The VJP is then

$$\bar z = J^\top \bar s = s \odot \bar s - s\,(s^\top \bar s) = s \odot \big(\bar s - \langle \bar s, s\rangle\big). \tag{5.1}$$

That costs one dot product per row, $O(k)$, instead of a $k \times k$ matrix. For a 128,000-token vocabulary, one row's Jacobian in float32 would take 65.5 GB. Two checks: $\sum_j \bar z_j = \langle \bar s, s\rangle - \langle \bar s, s\rangle \cdot 1 = 0$, because softmax ignores a constant shift of $z$; and a constant $\bar s$ gives $\bar z = 0$. **Worked example:** $s = (0.2, 0.3, 0.5)$, $\bar s = (1, 0, 0)$: $\langle \bar s, s\rangle = 0.2$, so $\bar z = (0.2 \cdot 0.8,\; 0.3\cdot(-0.2),\; 0.5\cdot(-0.2)) = (0.16, -0.06, -0.10)$. FlashAttention's backward pass uses (5.1), with $\langle \bar s, s\rangle$ precomputed as a row sum (Week 10).

```python
s, gs = np.array([0.2, 0.3, 0.5]), np.array([1.0, 0.0, 0.0])
gz = s * (gs - gs @ s)
J = np.diag(s) - np.outer(s, s)
assert np.allclose(gz, [0.16, -0.06, -0.10]) and np.allclose(gz, J.T @ gs) and abs(gz.sum()) < 1e-15
```

### 5.2 Derivation: cross-entropy with label smoothing and padding

Write $\log p_c = z_c - \text{LSE}(z)$ with $\text{LSE}(z) = \log\sum_j e^{z_j}$ and $\partial\,\text{LSE}/\partial z_j = p_j$. For any target distribution $q$ with $\sum_c q_c = 1$, the per-row loss is

$$\ell = -\sum_c q_c \log p_c = -q^\top z + \text{LSE}(z)\sum_c q_c = -q^\top z + \text{LSE}(z), \qquad \frac{\partial \ell}{\partial z} = p - q. \tag{5.2}$$

The softmax Jacobian has cancelled out completely. That is why frameworks fuse softmax and cross-entropy into one node. Two options change only $q$ and the count:

- **Label smoothing** (Szegedy et al., [arXiv:1512.00567](https://arxiv.org/abs/1512.00567), §7) mixes the one-hot target with the uniform distribution, $q = (1-\varepsilon)\,\text{onehot}(t) + \varepsilon/C$. In PyTorch's convention the $\varepsilon/C$ goes to every class, the target included. With smoothing, the loss is minimized at $p = q$, so the logits stay finite: the target's logit ends up $\ln\frac{1-\varepsilon+\varepsilon/C}{\varepsilon/C}$ above the others, $\ln 91 = 4.51$ for $\varepsilon = 0.1$ and $C = 10$. Without smoothing it would grow forever.
- **`ignore_index`** drops the padding positions. The mean is over the $N$ kept positions only, and the gradient is $(p - q)/N$ on kept rows and exactly 0 on ignored rows. If you divide by all positions, the loss and the gradient shrink with the padding fraction. If every position is ignored, PyTorch returns `nan` ($0/0$); Exercise 3 returns 0.

Every entry of $p - q$ lies in $[-1, 1]$, so every gradient entry is at most $1/N$ in size. **Stability:** compute $\text{LSE}$ with the row max subtracted, so that $e^{z}$ never overflows even for logits of $10^4$.

**Worked example.** Uniform logits over $C = 4$ classes with target 2: $p = 0.25$ everywhere, $\ell = \ln 4$, and $\bar z = (0.25, 0.25, -0.75, 0.25)$. With $\varepsilon = 0.2$: $q = (0.05, 0.05, 0.85, 0.05)$ and $\bar z = (0.2, 0.2, -0.6, 0.2)$. The loss is still $\ln 4$, because $-\sum_c q_c \ln\tfrac14 = \ln 4$ for any $q$.

```python
z = torch.zeros(1, 4, dtype=torch.float64, requires_grad=True)
loss = F.cross_entropy(z, torch.tensor([2]), label_smoothing=0.2)
loss.backward()
assert abs(loss.item() - math.log(4)) < 1e-12 and torch.allclose(z.grad, torch.tensor([[0.2, 0.2, -0.6, 0.2]], dtype=torch.float64))
assert math.isnan(F.cross_entropy(torch.randn(3, 4), torch.full((3,), -100)).item())    # all ignored
```

## 6. Backprop through an MLP in matrix form

### 6.1 The equations

Forward, for $l = 1 \dots L$: $y_l = h_{l-1}W_l + b_l$ and $h_l = f(y_l)$, with $h_0 = X$, and the logits $y_L$ go straight into the loss. Backward, with $\delta_l = \bar y_l$ and $\delta_L$ coming from (5.2):

$$\bar W_l = h_{l-1}^\top \delta_l,\qquad \bar b_l = \mathbf 1^\top \delta_l,\qquad \bar h_{l-1} = \delta_l W_l^\top,\qquad \delta_{l-1} = \bar h_{l-1} \odot f'(y_{l-1}). \tag{6.1}$$

The bias gradient is the unbroadcast of §4.2. These are Glorot & Bengio's eqs. 2–3, written for a whole batch.

### 6.2 Shapes

```
 h_{l-1} (B, n_in) ──@ W_l (n_in, n_out) ──+ b_l (n_out,) ──► y_l (B, n_out) ──f──► h_l
   ▲                    ▲                    ▲                    │
   │ δ_l W_lᵀ           │ h_{l-1}ᵀ δ_l       │ sum over B         │ δ_l = h̄_l ⊙ f'(y_l)
 h̄_{l-1} (B, n_in)    W̄_l (n_in, n_out)    b̄_l (n_out,)       ◄─┘
```

### 6.3 FLOPs: the "6N" rule

A forward matmul $(B, n_{in}) \times (n_{in}, n_{out})$ costs $2Bn_{in}n_{out}$ FLOPs (a multiply and an add per term). The backward pass does two matmuls of the same size, $\bar h_{l-1}$ and $\bar W_l$, for $4Bn_{in}n_{out}$. So one training step costs about $6$ FLOPs per weight per example: 2 forward and 4 backward. The backward pass costs twice the forward. The build's 784 → 512 → 256 → 10 MLP has $N = 535{,}818$ parameters, so a batch of 128 costs $6 \times 535{,}818 \times 128 = 412$ MFLOP. At the reference's 2.3 ms per step, that is 179 GFLOP/s. In Week 11 you meet the same count as training compute $C \approx 6ND$ for $N$ parameters and $D$ tokens. (The first layer needs no $\bar X$, which saves a little; the rule is an estimate.)

### 6.4 Memory

Each VJP in (6.1) needs something from the forward pass: $h_{l-1}$ for $\bar W_l$, and $y_{l-1}$ (or just the 1-bit mask $y > 0$) for $f'$. So training memory holds the parameters, their gradients, the optimizer state (one velocity per weight for momentum), **plus activations proportional to batch × width × depth**. In large models the activations dominate, which is what §8 is about.

```python
rng = np.random.default_rng(1)
X, W1, W2 = rng.normal(size=(5, 4)), rng.normal(size=(4, 3)), rng.normal(size=(3, 2))
d2 = rng.normal(size=(5, 2))                                           # dL/dy_2
y1 = X @ W1; h1 = np.maximum(y1, 0)
gW2 = h1.T @ d2; d1 = (d2 @ W2.T) * (y1 > 0); gW1 = X.T @ d1          # eq. 6.1
Xt, W1t, W2t = (torch.tensor(v, requires_grad=True) for v in (X, W1, W2))
(torch.relu(Xt @ W1t) @ W2t * torch.tensor(d2)).sum().backward()
assert np.allclose(gW1, W1t.grad.numpy()) and np.allclose(gW2, W2t.grad.numpy())
```

## 7. Initialization: keeping the signal alive

**Intuition.** A deep network is a chain of amplifiers. If each stage multiplies the signal's variance by $\beta$, then $L$ stages multiply it by $\beta^L$, and for $L = 30$ even $\beta = 0.5$ means a factor of $10^{-9}$. Backward, the gradient passes through the same chain. Initialization picks the weight scale so that $\beta = 1$ at the start of training.

### 7.1 Derivation: one layer's variance

Take one output unit $y = \sum_{j=1}^{n} w_j x_j$ with $n = n_{in}$. Assume the weights are i.i.d. with zero mean and independent of the inputs, and the inputs are identically distributed. Then

$$\text{Var}[y] = n\,\text{Var}[w x] = n\big(\mathbb{E}[w^2]\,\mathbb{E}[x^2] - (\mathbb{E}[w]\,\mathbb{E}[x])^2\big) = n\,\text{Var}[w]\,\mathbb{E}[x^2]. \tag{He 7}$$

Note $\mathbb{E}[x^2]$, not $\text{Var}[x]$. The two are equal only when $x$ has zero mean, and a ReLU's output never does.

### 7.2 Glorot: the linear regime

For tanh-like activations with $f'(0) = 1$, near initialization $f(y) \approx y$, so $\mathbb{E}[x_l^2] \approx \text{Var}[y_{l-1}]$. The variance after $l$ layers is a product of factors $n_{i}\,\text{Var}[W_i]$ (Glorot eq. 5). Backward, $\bar x = \bar y\,W^\top$ sums over $n_{out}$ terms, so the backward factor is $n_{out}\text{Var}[W]$ (eq. 6). Keeping both at 1 requires $n_{in}\text{Var}[W] = 1$ (eq. 10) and $n_{out}\text{Var}[W] = 1$ (eq. 11). Both hold only when the widths are equal. Glorot and Bengio compromise:

$$\text{Var}[W] = \frac{2}{n_{in} + n_{out}}\ \ (12), \qquad W \sim U\!\left[-\frac{\sqrt 6}{\sqrt{n_{in}+n_{out}}},\, \frac{\sqrt 6}{\sqrt{n_{in}+n_{out}}}\right]\ \ (16),$$

because $U(-b, b)$ has variance $b^2/3$. The old heuristic $U[-1/\sqrt n, 1/\sqrt n]$ (eq. 1) gives $n\,\text{Var}[W] = 1/3$ (eq. 15), so in the linear regime it shrinks the variance threefold per layer.

### 7.3 He: the ReLU correction

If $y_{l-1}$ is symmetric around zero (zero-mean symmetric weights, zero biases), then $\mathbb{E}[\max(y, 0)^2] = \int_0^\infty y^2 p(y)\,dy = \tfrac12\,\mathbb{E}[y^2]$, so ReLU halves the second moment:

$$\text{Var}[y_l] = \tfrac12\, n_l\,\text{Var}[w_l]\,\text{Var}[y_{l-1}]\ \ (\text{He } 8) \quad\Rightarrow\quad \tfrac12\, n_l\,\text{Var}[w_l] = 1,\ \ \text{std} = \sqrt{2/n_l}\ \ (\text{He } 10).$$

Backward, $f'(y) \in \{0, 1\}$ with equal probability, so $\text{Var}[\bar x_l] = \tfrac12\,\hat n_l\,\text{Var}[w_l]\,\text{Var}[\bar x_{l+1}]$ (He 12), with $\hat n$ the fan-out. That gives $\tfrac12\,\hat n_l\,\text{Var}[w_l] = 1$ (He 14). Either condition alone suffices. If you use one, the other's product is a ratio of the first and last widths, not an exponential. For leaky ReLU or PReLU with negative slope $a$, the factor $\tfrac12$ becomes $\tfrac12(1 + a^2)$ (He 15). Glorot's $n\text{Var}[w] = 1$, used with ReLU, loses a factor $\sqrt 2$ in std per layer, so 30 layers shrink the signal's variance by $2^{29}$.

**Measured** with `var_ratio` in the code block below (seed 0; width 256, batch 256, 30 bias-free layers; the ratio is the variance of the last pre-activation over the first). Exercise 7's `signal_propagation` gives the same numbers on the same weights:

| Weights | Activation | Forward ratio | Prediction |
|---|---|---|---|
| He, $\mathcal N(0, 2/n)$ | ReLU | 2.2 | 1 |
| LeCun, $\mathcal N(0, 1/n)$ | ReLU | $4.1\times10^{-9}$ | $2^{-29} = 1.9\times10^{-9}$ |
| PyTorch default, $\text{Var} = 1/(3n)$ | ReLU | $6.0\times10^{-23}$ | $6^{-29} = 2.7\times10^{-23}$ |
| $\mathcal N(0, 0.01^2)$ | ReLU | $2.9\times10^{-55}$ | $0.0128^{29} = 1.3\times10^{-55}$ |
| He | none (linear) | $5.5\times10^{8}$ | $2^{29} = 5.4\times10^{8}$ |
| Glorot | tanh | 0.017 | decays slowly: tanh compresses |

He's ratio of 2.2 is not an exponential trend. Thirty layers of finite-width noise compound to a factor of about 2 in either direction (other seeds give 1.0 to 1.9), and the same noise puts the other rows within a factor of about 2 of their predictions.

```python
def var_ratio(std, act, L=30, n=256, B=256, seed=0):
    r = np.random.default_rng(seed)
    h = r.normal(size=(B, n)); first = None
    for l in range(L):
        y = h @ r.normal(0, std, size=(n, n))
        first = y.var() if first is None else first
        h = act(y)
    return y.var() / first

relu = lambda y: np.maximum(y, 0)
assert 0.25 < var_ratio(math.sqrt(2 / 256), relu) < 4                          # He: flat
assert 0.1 < var_ratio(math.sqrt(1 / 256), relu) / 2.0**-29 < 10                # LeCun: halves per layer
assert 0.1 < var_ratio(math.sqrt(1 / (3 * 256)), relu) / 6.0**-29 < 10          # PyTorch default: 1/6 per layer
```

### 7.4 Fans and layouts

$n$ is the **fan-in**, the number of inputs one output unit sums over, and $\hat n$ is the **fan-out**. For PyTorch's linear weight of shape $(n_{out}, n_{in})$, fan-in is `shape[1]`. For a convolution $(c_{out}, c_{in}, k, k)$ each output sums over $c_{in}k^2$ inputs, so fan-in is $c_{in}k^2$ and fan-out is $c_{out}k^2$. These are He's $n = k^2c$ and $\hat n = k^2 d$. The layout trap: if your weights are $(n_{in}, n_{out})$, as in CS231n, the build and Exercise 7, then `torch.nn.init.kaiming_normal_(w)` reads the fan from the wrong axis. For a 784 → 256 layer it uses 256 instead of 784, and the std comes out $\sqrt{784/256} = 1.75$ times too big (variance 3.06 times). PyTorch's docstring says to pass `w.T`.

### 7.5 Gains, tanh, and PyTorch's default

PyTorch writes every scheme as std = gain / √fan. `calculate_gain` returns 1 for linear and sigmoid, $\sqrt 2$ for ReLU, $\sqrt{2/(1+a^2)}$ for leaky ReLU, $5/3$ for tanh and $3/4$ for SELU. For tanh no single scale is perfect. With gain 1, a deep tanh net's forward variance decays slowly toward 0. With gain 5/3, the forward variance settles at a fixed point $q^* \approx 1.18$, where $q^* = g^2\,\mathbb{E}[\tanh(\sqrt{q^*}z)^2]$ for $z \sim \mathcal N(0,1)$. At that point, though, the backward factor $g^2\,\mathbb{E}[\tanh'(y)^2] \approx 1.21$ is above 1, so gradients grow toward the input: about 150 times over 30 layers of width 256 in Exercise 7 (143 to 155 over three seeds). Mean-field theory makes this trade-off precise: Poole et al., [arXiv:1606.05340](https://arxiv.org/abs/1606.05340), and Schoenholz et al., [arXiv:1611.01232](https://arxiv.org/abs/1611.01232), call it the edge of chaos.

**`nn.Linear`'s default** is `kaiming_uniform_(w, a=math.sqrt(5))`. The gain is $\sqrt{2/(1+5)} = \sqrt{1/3}$, so the std is $1/\sqrt{3n}$ and the bound is $\sqrt3$ times that, $1/\sqrt n$. The variance is $1/(3n)$, **one sixth of He's**. In a deep plain ReLU MLP it shrinks the std by $1/\sqrt6 = 0.41$ per layer: the build's ablation measures 0.549 at layer 1 and $2.05\times10^{-4}$ at layer 10, and $0.549 \times 0.408^9 = 1.7\times10^{-4}$. The rule is older than PyTorch. In the issue that the code links, a maintainer explains that it comes from a heuristic of Collobert et al., "not recorded in literature anywhere" but carried in code from Lush and Torch7 onward. It does little harm in shallow nets or in nets with normalization layers.

```python
zs = np.random.default_rng(0).normal(size=1_000_000)
q = 1.0
for _ in range(100):
    q = (5 / 3) ** 2 * np.mean(np.tanh(math.sqrt(q) * zs) ** 2)           # forward fixed point
chi = (5 / 3) ** 2 * np.mean((1 - np.tanh(math.sqrt(q) * zs) ** 2) ** 2)   # backward factor per layer
assert abs(q - 1.18) < 0.02 and abs(chi - 1.21) < 0.02
w = torch.nn.Linear(784, 256).weight
assert abs(w.var().item() * 784 - 1 / 3) < 0.01                               # Var = 1/(3 fan_in)
```

### 7.6 What modern networks do

Normalization layers (LayerNorm, RMSNorm) re-standardize every layer, and residual connections give the signal an identity path. Together they make deep networks far less sensitive to the weight scale, but not insensitive. GPT-2 scales the weights of its residual layers at initialization by $1/\sqrt N$, where $N$ is the number of residual layers ([GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), §2.3). Every residual branch adds its variance to the residual stream, and the scaling keeps the sum from growing with depth. [nanoGPT's `model.py`](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L140-L168) implements it as a fixed std of 0.02 for every weight and $0.02/\sqrt{2 n_{layer}}$ for the two output projections in each block. μP and its depth extensions (CompleteP, Dey et al. 2025, [arXiv:2505.01618](https://arxiv.org/abs/2505.01618)) go further. They choose each layer's initialization and learning rate so that hyperparameters tuned on a small model transfer to a wide and deep one; 🆕 has a November 2026 follow-up.

## 8. Memory and activation checkpointing

**Intuition.** Backprop is a round trip: the backward pass consumes the forward pass's intermediates in reverse order, so naively you keep all of them. Checkpointing is like hiking with breadcrumbs. Drop one every $k$ steps, and on the way back re-walk each $k$-step stretch from its breadcrumb, carrying only that stretch.

**The trade.** Split $L$ layers into segments of length $k$. The forward pass keeps only each segment's input, $L/k$ arrays. The backward pass recomputes one segment at a time from its checkpoint, holding about $ck$ arrays, where $c$ is how many arrays each layer stores ($c = 2$ for $h$ and $y$). The peak is about $L/k + ck$, minimized at $k = \sqrt{L/c}$, which gives $O(\sqrt L)$ memory instead of $O(L)$ (Chen, Xu, Zhang and Guestrin, [*Training Deep Nets with Sublinear Memory Cost*](https://arxiv.org/abs/1604.06174), 2016). The cost is one extra forward pass, about a third more compute when the backward pass is twice the forward (§6.3).

**Measured** with `tracemalloc` (Exercise 8; $L = 32$, width 128, batch 1,024, float64, 1 MB per activation): plain backprop that stores every $h$ and $y$ peaks at 72.4 MB. With checkpointing the peak is 37.0 MB at $k = 1$, 22.5 at $k = 2$, **18.9 at $k = 4$** ($= \sqrt{32/2}$), 21.0 at $k = 6$, 24.1 at $k = 8$, 40.9 at $k = 16$ and 73.4 at $k = 32$. Both ends are bad: $k = 1$ stores every input, and $k = L$ recomputes everything at once.

**The boundary detail.** At a segment boundary you hold the checkpoint $h = f(y)$, not $y$. For ReLU and tanh, $f'$ can be read off the output: $\mathbb{1}[h > 0]$ and $1 - h^2$. For GELU it can't, so a real implementation would checkpoint $y$ instead.

## 9. Gradient checking

**Central differences.** $\frac{f(x+h) - f(x-h)}{2h} = f'(x) + \frac{h^2}{6}f'''(x) + \dots$, an $O(h^2)$ error, where the forward difference $\frac{f(x+h)-f(x)}{h}$ has $O(h)$ error. For $f(x) = x^3$ at $x = 1$ with $h = 10^{-3}$: the forward error is $3.0\times10^{-3}$, the central error $1.0\times10^{-6}$. At $h = 10^{-5}$ the central error is $10^{-10}$. At $h = 10^{-8}$ rounding takes over and the error rises to $7\times10^{-9}$. In float32 the rounding error is about $\epsilon_{32}/h$ with $\epsilon_{32} \approx 1.2\times10^{-7}$: at $h = 10^{-3}$ the error is already $5\times10^{-5}$, and no step size does much better than about $10^{-5}$ (the balance point is near $h \approx 3\times10^{-3}$). So **always gradient-check in float64**.

**What to compare.** Use the relative error $|a - b| / \max(|a| + |b|, \text{tiny})$, elementwise. The CS231n notes ([Neural Networks Part 3, Gradient checks](https://cs231n.github.io/neural-networks-3/)) give the scale: above $10^{-2}$ is probably a bug; between $10^{-4}$ and $10^{-2}$, be uncomfortable; below $10^{-4}$ is usually fine for objectives with kinks; at $10^{-7}$ or less, be happy. Kinks (a ReLU input within $h$ of 0) give occasional large errors that aren't bugs. For big models, check a few random entries of each parameter rather than all of them.

```python
f3 = lambda v: v ** 3
for h, fwd_err, ctr_err in [(1e-3, 3e-3, 1e-6), (1e-5, 3e-5, 1e-10)]:
    assert abs((f3(1 + h) - f3(1)) / h - 3) < 1.01 * fwd_err
    assert abs((f3(1 + h) - f3(1 - h)) / (2 * h) - 3) < 1.01 * ctr_err
x32 = np.float32(1.0)
assert abs((f3(x32 + np.float32(1e-3)) - f3(x32 - np.float32(1e-3))) / np.float32(2e-3) - 3) > 1e-5   # float32 floor
```

## 10. Common mistakes, and how to spot them

- **`=` instead of `+=`** in one VJP. Single-neuron checks pass. Values used twice get only the last contribution. In an MLP the last layers match PyTorch while the first layer doesn't (D1).
- **Recursive topological sort.** Fine on toy graphs, then `RecursionError` at depth 1,000.
- **Wrong visiting order** (pre-order, or breadth-first from the loss). Wrong only on graphs with shared nodes, which every real model has.
- **No unbroadcast.** A shape error, or a bias gradient of shape $(B, n)$ that broadcasts silently into the update.
- **`dW[ids] += g` for embeddings.** Repeated tokens lose gradient, and frequent tokens learn slowest.
- **Averaging the loss over padding.** The loss and the gradients shrink as the padding fraction grows, so the effective learning rate depends on the batch's lengths.
- **Std where the formula gives a variance.** `std = 2 / fan_in` instead of `sqrt(2 / fan_in)`. With width 128 each layer multiplies the variance by $2/128$, so the signal dies at depth while the gradient check still passes (D2).
- **The fan from the wrong axis** in an $(n_{in}, n_{out})$ layout (§7.4).
- **tanh′ computed as $1 - x^2$** from the input instead of the output.
- **Gradient checking in float32**, or across a ReLU kink.
- **No `zero_grad`.** Gradients accumulate across steps, and updates grow until training diverges.

## 11. How this is used in practice in 2026

- **PyTorch's autograd is this engine.** The forward pass records a graph of `Node` objects. Each saves what its VJP needs (`ctx.save_for_backward` in a custom `torch.autograd.Function`). `backward()` runs the nodes in dependency order and accumulates into `.grad`. PyTorch 2.15 (October 2026) exposes the engine's gradient accumulation buffers to custom Functions (`ctx.input_grad_buffers`), adds `torch.autograd.graph.queue_callback`, and points `torch.utils.checkpoint` users to the new `torch_remat` package. PyTorch 2.14 redefined the subgradients exactly at the bounds of `clamp`, `min` and `max`. At a fixed scalar bound the input's gradient at equality changed from 1 to 0, the minimum-norm choice. Where the input ties with a tensor bound, the gradient is now split 0.5/0.5 between the two. In the installed 2.15, ReLU′(0) = 0 (§4.1) and a tie in `max` also splits 0.5/0.5.
- **Fused losses.** `F.linear_cross_entropy` takes the LM head's weight and the targets and returns the loss. With chunking enabled (`options=LinearCrossEntropyOptions(...)`) it never materializes the full tokens × vocabulary logits, and it computes the gradient during the forward pass. That is (5.2) applied one chunk at a time, and it is why the chunked path supports plain `backward()` but not higher-order or forward-mode AD.
- **Activation memory** is the binding constraint in LLM training. Teams use selective checkpointing (keep expensive matmul outputs, recompute cheap pointwise ops), compress saved activations losslessly, and research approximate rematerialization. 🆕 has the December 2026 examples.
- **Initialization** in LLMs is a small fixed std plus scaled residual branches, with μP-style rules (CompleteP and its successors) that make hyperparameters transfer across width and depth.

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **Gradient of mean cross-entropy with label smoothing and padding.** Per kept row, $\ell = -\sum_c q_c\log p_c = -q^\top z + \text{LSE}(z)$ because $\sum_c q_c = 1$, so $\partial\ell/\partial z = p - q$ with $q = (1-\varepsilon)\text{onehot} + \varepsilon/C$. Averaging over the $N$ non-ignored positions gives $(p - q)/N$ on kept rows and 0 on padding rows. Padding is excluded from $N$ too, otherwise the loss scales with the padding fraction.
2. **Why reverse topological order, and why `+=`.** By (1.1), a node's adjoint is the sum over its consumers, so it is complete only after every consumer has run: reverse topological order guarantees that. Each consumer adds one term, hence `+=`. For $L = a\cdot a$, both operands are the same node: each branch contributes $a\,\bar L$, and the total is $2a$. With `=` in one branch, you get $a$.
3. **He initialization, and D2.** $\text{Var}[y_l] = n\,\text{Var}[w]\,\mathbb{E}[x_l^2]$, and for $x_l = \text{ReLU}(y_{l-1})$ with symmetric $y_{l-1}$, $\mathbb{E}[x_l^2] = \tfrac12\text{Var}[y_{l-1}]$. Requiring $\text{Var}[y_l] = \text{Var}[y_{l-1}]$ gives $\tfrac12 n\,\text{Var}[w] = 1$, so std $= \sqrt{2/n}$. D2 used std $= 2/n$, so $\text{Var}[w] = 4/n^2$ and each layer multiplies the variance by $\tfrac12 n \cdot 4/n^2 = 2/n = 1/64$ at $n = 128$: the std falls about 8 times per layer, $8^6 \approx 3\times10^5$ times over the six layers with fan-in 128 (measured: 0.24 at layer 1, $8.9\times10^{-7}$ at the logits). The logits are near zero, the softmax is uniform, and the loss sits at $\ln 4$.
4. **PyTorch's `nn.Linear` default.** `kaiming_uniform_(a=√5)` gives $U(\pm 1/\sqrt{n})$, with variance $1/(3n)$, one sixth of He's $2/n$. In a 10-layer plain ReLU MLP the std shrinks by $1/\sqrt6$ per layer, about $3\times10^{-4}$ over 9 layers. The build's ablation measured $2.05\times10^{-4}$ at the logits and chance accuracy after an epoch. Normalization layers or a shallow net hide the problem.
5. **Checkpointing.** With segments of length $k$, the peak is about $L/k$ checkpoints plus $ck$ arrays for the segment being recomputed, minimized at $k = \sqrt{L/c}$: $O(\sqrt L)$ memory. The cost is one extra forward pass, about +33% compute for matmul networks, where the backward pass is twice the forward.
6. **Why reverse mode.** A loss maps $n$ parameters to 1 number. Forward mode computes one directional derivative per pass, so it needs $n$ passes. Reverse mode computes the VJP $\bar L^\top J$ for all parameters in one backward pass, at a small constant multiple of the forward cost (2× for matmuls), paid for by storing or recomputing the forward intermediates.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (PyTorch `torch/nn/init.py` and `torch/nn/modules/linear.py` at v2.15.0, `31a77fc`)</summary>

1. **Where tanh's 5/3 comes from (`calculate_gain`, L173).** The code just returns `5.0 / 3`; it is a convention, not a derived constant. Numerically, with std $= (5/3)/\sqrt n$, the variance recursion $q \leftarrow g^2\,\mathbb{E}[\tanh(\sqrt q z)^2]$ settles at $q^* \approx 1.18$: the signal neither dies nor saturates. With gain 1 it decays slowly toward 0. The price is a backward factor $g^2\,\mathbb{E}[\tanh'^2] \approx 1.21$ per layer, so gradients grow toward the input (§7.5).
2. **The $\sqrt 3$ in `xavier_uniform_` (L507) and `kaiming_uniform_` (L614).** Both compute the std the scheme wants, then the bound $a$ of $U(-a, a)$ with that std. $\text{Var}\,U(-a,a) = a^2/3$, so $a = \sqrt3\cdot\text{std}$.
3. **Convolutions in `_calculate_fan_in_and_fan_out` (L458).** For a weight of shape $(c_{out}, c_{in}, k_1, k_2, \dots)$ the receptive-field size is the product of the kernel dimensions. Fan-in is $c_{in}\times$ that and fan-out is $c_{out}\times$ that: each output pixel sums over $k^2 c_{in}$ inputs, exactly He's $n = k^2c$. Tensors with fewer than 2 dimensions raise `ValueError`.
4. **`nn.Linear.reset_parameters` (linear.py L117–128).** It calls `kaiming_uniform_(self.weight, a=math.sqrt(5))`: the leaky-ReLU gain $\sqrt{2/(1+5)} = 1/\sqrt3$, so the bound is $\sqrt3 \cdot (1/\sqrt3)/\sqrt{n} = 1/\sqrt n$. That is the documented $U(\pm1/\sqrt n)$, with variance $1/(3n)$, one sixth of He's. The comment links issue #57109, where a maintainer traces the rule to a heuristic of Collobert et al. that was carried in code from Lush and Torch5/Torch7 onward, with no paper behind it. The bias is $U(\pm 1/\sqrt{n_{in}})$ as well.
5. **The layout Note in `kaiming_uniform_` (L589–595).** The fan is read assuming PyTorch's $(n_{out}, n_{in})$ layout. If your weight is $(n_{in}, n_{out})$ and you compute `x @ w`, then `mode="fan_in"` actually uses $n_{out}$. For a $784\times256$ array that is 256 instead of 784, a std $\sqrt{784/256} = 1.75$ times too large and a variance 3.06 times too large. Pass `w.T`, a view, so the in-place init still writes into `w`.

</details>
