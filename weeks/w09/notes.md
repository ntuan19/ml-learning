# Week 9 lecture notes · Training loop, optimizers and the speed run

These notes are the lesson. Read them with a pen, and run every code block top to bottom in one session: each `assert` checks a claim from the text. They need only PyTorch.

**Notation.** $\theta$ is the vector of all parameters, $g_t = \nabla_\theta \mathcal L(\theta_{t-1})$ the minibatch gradient at step $t$ (steps start at $t = 1$), $\alpha$ or $\eta$ the learning rate, $\lambda$ the weight decay. For one weight matrix $W \in \mathbb R^{A\times B}$ (PyTorch's `nn.Linear` stores it as `(out_features, in_features)`), $G = U S V^\top$ is the reduced SVD of its gradient or momentum. $N$ is the number of parameters that take part in matmuls, $D$ the number of training tokens, $L$ layers, $d$ the model width, $T$ the context length, $V$ the vocabulary size. "FLOPs" counts floating-point operations; "FLOP/s" is a rate.

## 0. Learning objectives

By the end you can:
1. Derive Adam's bias correction and show why AdamW's decoupled weight decay is not L2 regularization.
2. Write warmup, cosine and warmup-stable-decay (WSD) schedules, explain the stability limit that warmup protects, and say when you'd pick WSD.
3. Count training FLOPs per token ($6N + 12LdT$), compute MFU, and budget a run in GPU-hours and dollars.
4. Derive Muon from steepest descent under the spectral norm, show that Newton–Schulz acts on singular values, and scale its update to match AdamW.
5. Explain mixed precision (master weights, autocast, stochastic rounding), token-weighted gradient accumulation, the gradient noise scale, and what a checkpoint needs to resume bit-exactly.

## 1. The training loop, and where things go wrong

**Intuition.** A training loop is a factory line. Raw material (token IDs) comes in, each station does one job, and a defect at any station ships silently: the product still comes out, it is just worse. Nothing in this week's bugs crashes. Your job is to know what each station must do and how to test it.

```
 tokens on disk (np.memmap, uint16)
        │  get_batch: B random windows of T+1 tokens       ← data RNG state
        ▼
 x (B,T) int64 ──► model (bf16 autocast, fp32 master weights) ──► logits (B,T,V)
        │                                                       │
        │                    cross-entropy (+ z-loss), fp32  ◄──┘
        ▼
 loss / accum ──► backward ──► grads accumulate in p.grad (fp32)
        │   (repeat for `accum` microbatches)
        ▼
 clip global grad norm ──► optimizer.step() (AdamW / Muon) ──► zero_grad
        │
        ▼
 scheduler.step() once per OPTIMIZER step ──► log loss, lr, grad norm, tokens/s
        │
        ├── every k steps: eval on held-out tokens (model.eval(), no_grad)
        └── every m steps: checkpoint (model, optimizer, step, RNG states)
```

CS336 Assignment 1 has you build each box: `cross_entropy`, `AdamW`, `get_lr_cosine_schedule`, `gradient_clipping`, `get_batch`, `save_checkpoint` and `load_checkpoint`. This week's exercises cover the parts it leaves out: WSD, FLOP accounting, z-loss, low-precision rounding, token-weighted accumulation, Muon, the noise scale and exact resumption.

## 2. AdamW from first principles

**Intuition.** Plain SGD takes the same step size in every direction. That is bad when some parameters see gradients a thousand times larger than others, like steering a car whose wheel is very sensitive on one axis and dead on the other. Adam keeps two running averages per parameter: of the gradient (the direction, smoothed) and of the squared gradient (how loud this parameter usually is). It divides one by the square root of the other, so every parameter moves by roughly the same amount, about $\alpha$ per step.

**Definition** (CS336 A1 Algorithm 1; Loshchilov and Hutter 2019). Start with $m_0 = v_0 = 0$. For $t = 1, 2, \dots$:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t,\qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2,$$
$$\alpha_t = \alpha\,\frac{\sqrt{1-\beta_2^t}}{1-\beta_1^t},\qquad \theta \leftarrow \theta - \alpha_t\,\frac{m_t}{\sqrt{v_t}+\epsilon},\qquad \theta \leftarrow \theta - \alpha\lambda\theta .$$

Squares and square roots are elementwise. Typical LLM values: $\beta_1 = 0.9$, $\beta_2 = 0.95$, $\epsilon = 10^{-8}$, $\lambda = 0.1$ (GPT-3 used exactly these, App. B). PyTorch's `torch.optim.AdamW` applies the decay first and folds the corrections slightly differently: its $\epsilon$ is added after dividing $\sqrt{v_t}$ by $\sqrt{1-\beta_2^t}$, so early in training A1's effective $\epsilon$ is larger by $1/\sqrt{1-\beta_2^t}$. That matters only when $\sqrt{v}$ is near $\epsilon$.

### 2.1 Derivation: bias correction

Unroll the recursion: $m_t = (1-\beta_1)\sum_{k=1}^{t}\beta_1^{t-k}g_k$. If the gradients have a constant mean $\mathbb E[g_k] = \mu$, then

$$\mathbb E[m_t] = \mu(1-\beta_1)\sum_{j=0}^{t-1}\beta_1^{j} = \mu(1-\beta_1^t).$$

So $m_t$ underestimates $\mu$ by the factor $1-\beta_1^t$, which is $0.1$ at $t=1$ for $\beta_1 = 0.9$. The same argument gives $\mathbb E[v_t] = (1-\beta_2^t)\,\mathbb E[g^2]$. Dividing by these factors, $\hat m_t = m_t/(1-\beta_1^t)$ and $\hat v_t = v_t/(1-\beta_2^t)$, gives the step $\alpha\,\hat m_t/\sqrt{\hat v_t}$, which is A1's $\alpha_t$ form.

**Worked example.** At $t=1$, $m_1 = 0.1\,g$ and $v_1 = (1-\beta_2)g^2$. With $\beta_2 = 0.999$ and no correction, the step is $\alpha \cdot 0.1|g|/(\sqrt{0.001}\,|g|) = 3.16\,\alpha$ per coordinate, whatever the size of $g$. With the correction it is exactly $\alpha\,\mathrm{sign}(g)$. In general the uncorrected step is $(1-\beta_1^t)/\sqrt{1-\beta_2^t}$ times the corrected one. For $\beta_2 = 0.999$ that is 3.16 at $t = 1$, peaks at 6.6 at $t = 12$, and is still 3.2 at $t = 100$. So the first few hundred steps are several times too large, exactly when the network is most fragile. (With GPT-3's $\beta_2 = 0.95$ the first step is instead too small, 0.45×, and from step 20 on the ratio is within 10% of 1.)

```python
import math, torch
torch.manual_seed(0)
theta0, g = torch.tensor([1.0, 1.0]), torch.tensor([0.5, -2e-3])
p = torch.nn.Parameter(theta0.clone())
opt = torch.optim.AdamW([p], lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)
p.grad = g.clone(); opt.step()
# by hand: decay 1 -> 1 - 0.01*0.1 = 0.999, then the bias-corrected step is lr * sign(g)
expected = theta0 * (1 - 0.01 * 0.1) - 0.01 * g / (g.abs() + 1e-8)
assert torch.allclose(p.detach(), expected, atol=1e-6)
assert math.isclose(0.1 / math.sqrt(1 - 0.999), 3.162, rel_tol=1e-3)   # uncorrected first step
ratio = lambda t, b2: (1 - 0.9 ** t) / math.sqrt(1 - b2 ** t)            # uncorrected / corrected step
r = [ratio(t, 0.999) for t in range(1, 1001)]
assert round(max(r), 1) == 6.6 and r.index(max(r)) + 1 == 12 and round(r[99], 1) == 3.2
assert round(ratio(1, 0.95), 2) == 0.45 and all(1.0 <= ratio(t, 0.95) < 1.1 for t in range(20, 1001))
```

### 2.2 Derivation: decoupled weight decay is not L2

Adding $\tfrac{\lambda}{2}\lVert\theta\rVert^2$ to the loss changes the gradient to $g + \lambda\theta$. In SGD that is the same as shrinking $\theta$ by $\alpha\lambda$ each step. In Adam it is not, because the decay term goes through the preconditioner: its share of the step is about $\alpha\lambda\theta/\sqrt{\hat v}$. A parameter with a loud gradient (large $\hat v$) is barely decayed and a quiet one is decayed hard, which is backwards from what regularization intends. AdamW takes the decay out of the gradient and applies $\theta \leftarrow \theta - \alpha\lambda\theta$ directly, so every weight shrinks by the same fraction.

**Worked example.** Two weights at $\theta = 1$ with $\alpha = 10^{-3}$, $\lambda = 0.1$. Weight A has gradient RMS 10, weight B has 0.01, and both data gradients average to zero. L2 inside Adam adds $\lambda\theta = 0.1$ to each gradient. For A that is lost in the noise: $\sqrt{\hat v} \approx 10$, so A decays by about $10^{-3}\cdot 0.1/10 = 10^{-5}$ per step. For B the decay term is ten times the data gradient, so it dominates B's own $\hat v$ ($\sqrt{\hat v} \approx 0.1$), and Adam turns it into a nearly full step: B decays by about $\alpha = 10^{-3}$ per step, 100 times faster than A. (The naive $10^{-3}\cdot0.1/0.01 = 10^{-2}$ is wrong, because the decay gradient enters $\hat v$ too, and Adam rarely moves a weight by much more than $\alpha$.) With AdamW both decay by $\alpha\lambda = 10^{-4}$.

```python
torch.manual_seed(0)
decay = []
for rms in (10.0, 0.01):                                   # weight A, then weight B: 20,000 copies each
    p = torch.nn.Parameter(torch.ones(20_000, dtype=torch.float64))
    opt = torch.optim.Adam([p], lr=1e-3, weight_decay=0.1)  # Adam's weight_decay is L2 added to the gradient
    for t in range(300):
        p.grad = rms * torch.randn(20_000, dtype=torch.float64)
        opt.step()
        if t == 99:
            start = p.detach().mean().item()
    decay.append((start - p.detach().mean().item()) / 200)  # mean decay per step over steps 100-300
assert 0.5e-5 < decay[0] < 2e-5 and 7e-4 < decay[1] < 1.1e-3   # about 1e-5 and 1e-3: 100x apart, not 1,000x
```

### 2.3 Memory: 16 bytes per parameter

In fp32 you hold the parameters, the gradients, $m$ and $v$: $4 \times 4 = 16$ bytes per parameter, before activations. GPT-2 small (124M parameters) needs about 2.0 GB for these. A1's `adamw_accounting` problem asks you to do the full count, activations included, for GPT-2 XL; do it yourself. Muon keeps one buffer instead of two, saving 4 bytes per matrix parameter.

## 3. Learning-rate schedules

### 3.1 Warmup and the edge of stability

**Intuition.** A learning rate is safe only if it is small compared with the curvature of the loss. Early in training the curvature is high and Adam's $v$ estimates are noisy, so you start small and raise the rate as the network settles. Warmup is a car's clutch: let it out slowly or you stall.

**Derivation: the stability limit with momentum.** Take one direction of a quadratic loss $\tfrac{h}{2}x^2$ with curvature $h$, and EMA momentum: $m_t = \beta m_{t-1} + (1-\beta)hx_{t-1}$, $x_t = x_{t-1} - \eta m_t$. The state $(x, m)$ evolves by a $2\times2$ matrix with trace $\tau = 1+\beta-\eta h(1-\beta)$ and determinant $\beta$. A $2\times2$ linear recursion is stable when $|\det| < 1$ and $|\tau| < 1 + \det$, which here gives

$$\eta h < \frac{2(1+\beta)}{1-\beta}.$$

For $\beta = 0$ (plain gradient descent) this is the familiar $\eta h < 2$ from Week 1. For $\beta = 0.9$ it is $\eta h < 38$. Cohen et al. 2022 (arXiv 2207.14484) found that full-batch Adam with $\beta_1 = 0.9$ trains with the largest eigenvalue of its *preconditioned* Hessian hovering right at $38/\eta$: training sits at the edge of stability and pushes against it. Too high a peak rate and the run diverges. A1's `learning_rate` problem asks you to find that edge on TinyStories.

```python
def stable(eta_h, beta, steps=2000):
    x, m = 1.0, 0.0
    for _ in range(steps):
        m = beta * m + (1 - beta) * eta_h * x      # eta folded in: x <- x - m
        x = x - m
    return abs(x) < 1.0
assert stable(1.99, 0.0) and not stable(2.01, 0.0)
assert stable(37.9, 0.9) and not stable(38.1, 0.9)
```

### 3.2 Cosine decay

A1's `get_lr_cosine_schedule` warms up linearly to $\alpha_{\max}$, then follows half a cosine down to $\alpha_{\min}$ at step $T_c$, and stays there. It works well, but it has one real cost: the shape depends on the total length $T_c$. To train longer you must restart from scratch, because every checkpoint was taken at a learning rate chosen for a different end point.

### 3.3 WSD and the 1-sqrt cooldown

**Warmup-stable-decay** (Hägele et al. 2024, the [paper guide](../../papers/wsd-schedule.md)) holds the rate constant after warmup and decays only in a final cooldown of $N_d$ steps out of $N$. With $x = (n - (N - N_d))/N_d$ the fraction of cooldown done, the paper's preferred shape is

$$\eta(n) = \eta_{\max}\,\bigl(1-\sqrt{x}\bigr),$$

which drops fast and then lingers near zero. The findings you should remember: a cooldown of about 20% of training matches cosine; 1-sqrt beats linear; and because the stable phase doesn't depend on $N$, you can branch a cooldown from any checkpoint. That is how scaling-law sweeps and "train until the budget runs out" runs are done in 2026, and the paper reproduces scaling laws for about half the FLOPs (§5).

**Worked example.** $N = 10{,}000$, $N_d = 2{,}000$, $\eta_{\max} = 1$. The cooldown starts after step 8,000. At step 9,000 ($x = 0.5$) linear gives 0.5, cosine gives 0.5, and 1-sqrt gives $1-\sqrt{0.5} = 0.293$. At step 8,500 ($x = 0.25$) 1-sqrt is already at 0.5. Exercise 1 implements all three.

**Why the loss drops during cooldown.** With a constant rate, SGD-style noise keeps the iterate bouncing in a band around the valley floor whose width grows with $\eta$. Lowering $\eta$ shrinks the band, and the loss falls quickly: you are cashing in progress made along the valley during the stable phase. That is also why weight averaging (keeping a running mean of checkpoints) recovers part of the cooldown's gain (§4.1 of the paper).

## 4. Clipping and gradient accumulation

### 4.1 Global-norm clipping

Compute one norm over every gradient in the model, $\lVert g\rVert = \sqrt{\sum_p \lVert g_p\rVert^2}$, and if it exceeds $c$ (usually 1.0, as in GPT-3 and PaLM), scale all gradients by $c/(\lVert g\rVert+\epsilon)$ (A1 uses $\epsilon = 10^{-6}$). Clipping the whole vector keeps its direction; clipping each tensor separately would change it. Log the pre-clip norm every step: spikes in it are the earliest warning of an instability.

### 4.2 Derivation: token-weighted accumulation

**Intuition.** Accumulation fakes a big batch by running several small ones and adding up their gradients before one optimizer step. If every microbatch has the same number of real tokens, dividing each loss by `accum` is exact. With padding or packed documents of different lengths, it isn't.

Let microbatch $k$ have $n_k$ valid tokens with losses $\ell_{k,i}$, and $N = \sum_k n_k$. The big-batch loss is the mean over tokens,

$$\mathcal L = \frac{1}{N}\sum_k\sum_{i=1}^{n_k}\ell_{k,i}\quad\Rightarrow\quad \nabla\mathcal L = \sum_k \nabla\Bigl(\frac{1}{N}\sum_i \ell_{k,i}\Bigr).$$

So each microbatch should backpropagate its **sum** of token losses divided by the **global** count $N$. The common mistake, averaging the per-microbatch means, gives each token weight $1/(K n_k)$ instead of $1/N$: tokens in short microbatches count more.

**Worked example.** Microbatch 1 has 10 tokens with mean loss 2.0; microbatch 2 has 2 tokens with mean loss 5.0. The token mean is $(20 + 10)/12 = 2.5$. The mean of means is $3.5$, and each of the two short-batch tokens carries 5 times the weight of a long-batch token. Exercise 6 makes you get this right.

```python
sums, counts = [2.0 * 10, 5.0 * 2], [10, 2]
token_mean = sum(sums) / sum(counts)
mean_of_means = sum(s / n for s, n in zip(sums, counts)) / 2
assert math.isclose(token_mean, 2.5) and math.isclose(mean_of_means, 3.5)
```

The scheduler counts **optimizer** steps, not microbatches. Put `scheduler.step()` next to `optimizer.step()`, inside the "every `accum` microbatches" branch (D1). The same token-weighting problem reappears across GPUs in data-parallel training (Week 10).

## 5. FLOPs, MFU and the compute budget

### 5.1 Derivation: $6N$ per token, plus attention

**Intuition.** Count the multiply-adds. A matmul $y = Wx$ with $W \in \mathbb R^{A\times B}$ costs $AB$ multiply-adds, which is $2AB$ FLOPs, so the forward pass costs 2 FLOPs per weight per token. The backward pass computes two things of the same size: the gradient with respect to the input ($W^\top \delta$, another $2AB$) and with respect to the weight ($\delta x^\top$, another $2AB$). Forward plus backward is $6$ FLOPs per weight per token: $6N$.

Attention adds work that has no weights. Per layer and per token, the scores $QK^\top$ against $T$ keys cost $2Td$ FLOPs (summing over all heads, $H \cdot d_{head} = d$) and the weighted sum $AV$ another $2Td$. Times 3 for forward and backward gives $12LdT$. That is PaLM's App. B formula, $6N + 12LHQT$ FLOPs per token. It ignores the causal mask, which halves the real attention work. The token embedding is a lookup, not a matmul, so it is not in $N$; the output head ($V\times d$) is.

### 5.2 Worked example: the A1 TinyStories model

The A1 config is $V = 10{,}000$, $L = 4$, $d = 512$, $d_{ff} = 1{,}344$ (SwiGLU, three matrices), $T = 256$:

$$N = 4\,(4\cdot512^2 + 3\cdot512\cdot1344) + 10{,}000\cdot512 = 17{,}571{,}840,$$
$$6N + 12LdT = 105{,}431{,}040 + 6{,}291{,}456 = 111{,}722{,}496\ \text{FLOPs per token}.$$

The handout's run is 327,680,000 tokens, so about $3.66\times10^{16}$ FLOPs. An H100 SXM does about 989 TFLOP/s of dense BF16 (NVIDIA's headline 1,979 assumes 2:4 sparsity; A1's 495 TFLOP/s is the dense TF32 figure). At 100% utilization the run is 37 seconds of math, yet the handout budgets 20–30 minutes on a B200, a faster chip. A model with $d = 512$ is too small to keep a big GPU busy: kernel launches, memory traffic and Python overhead dominate.

**MFU** (model FLOPs utilization, PaLM App. B) is the honest speedometer:

$$\mathrm{MFU} = \frac{\text{tokens/s} \times \text{FLOPs per token}}{\text{peak FLOP/s}} .$$

If you measure 150,000 tokens/s on the H100, MFU is $1.5\times10^5 \cdot 1.117\times10^8 / 9.89\times10^{14} = 1.7\%$. Large, well-tuned runs reach 40–50% (PaLM reported 46.2%). Exercise 2 computes both quantities; your build logs tokens/s so you can report MFU.

```python
V, L, d, dff, T = 10_000, 4, 512, 1344, 256
N = L * (4 * d * d + 3 * d * dff) + V * d
flops = 6 * N + 12 * L * d * T
assert (N, flops) == (17_571_840, 111_722_496)
assert round(flops * 327_680_000 / 989e12) == 37               # seconds at 100% MFU on one H100
assert math.isclose(1.5e5 * flops / 989e12, 0.0169, rel_tol=1e-2)  # 1.7% MFU
```

## 6. Logit stability: z-loss

**Intuition.** Softmax doesn't care if you add a constant to every logit, so nothing in cross-entropy stops the logits from drifting up together. Drift is harmless in exact math but not in bf16: near 20, bf16 values are spaced 0.125 apart, so logits that differ by less than that become equal. z-loss is a gentle spring that pulls the normalizer back to zero.

**Definition** (PaLM §5). With $\log Z = \operatorname{logsumexp}(o)$, add $c\,(\log Z)^2$ per token, with $c = 10^{-4}$.

**Derivation of the gradient.** Since $\partial \log Z/\partial o = \mathrm{softmax}(o) = p$,

$$\frac{\partial}{\partial o}\Bigl[-o_y + \log Z + c(\log Z)^2\Bigr] = p - e_y + 2c\,\log Z\;p .$$

The extra term is proportional to $p$, so it shifts all logits down together, in proportion to how far $\log Z$ is from 0, and leaves the relative logits alone. **Worked example:** all-zero logits over $V = 4$ classes give $\log Z = \log 4$, so the loss is $\log 4 + 10^{-4}(\log 4)^2 = 1.38649$. Exercise 4 implements this with padding masked out, stably for logits of size $10^4$, and the test checks your gradient against the formula above.

```python
o = torch.randn(5, 7, requires_grad=True); y = torch.tensor([0, 3, 6, 1, 2]); c = 0.1
lse = torch.logsumexp(o, -1)
(lse - o[torch.arange(5), y] + c * lse ** 2).sum().backward()
p = o.detach().softmax(-1)
manual = p - torch.nn.functional.one_hot(y, 7) + 2 * c * lse.detach()[:, None] * p
assert torch.allclose(o.grad, manual, atol=1e-6)
t = torch.tensor(20.0, dtype=torch.bfloat16)
assert (t + 0.05).item() == 20.0 and (t + 0.07).item() == 20.125       # spacing 0.125 near 20
```

Two related tricks from CS336 Lecture 3 (slides 54–56): **QK-norm** normalizes queries and keys before the dot product so attention logits can't blow up, and **logit soft-capping** squashes logits with $\tanh$. modded-nanogpt uses both (records #5 and #9).

## 7. Precision: bf16, master weights and stochastic rounding

### 7.1 Spacing, and the half-ulp stall

A float stores a sign, an exponent and a mantissa. bf16 keeps fp32's 8 exponent bits (same range, up to about $3.4\times10^{38}$, so no loss scaling is needed) but only 7 mantissa bits. On $[1, 2)$ the spacing ("ulp", unit in the last place) is $2^{-7} = 0.0078$; fp16 has $2^{-10}$ and fp32 $2^{-23}$. Round-to-nearest maps $w + u$ back to $w$ whenever $|u|$ is below half an ulp of $w$.

**Worked example.** For $|w|$ in $[0.25, 0.5)$ the bf16 spacing is $2^{-9} \approx 0.002$, so any update smaller than about 0.001 vanishes. AdamW's updates are about $\alpha$ in size, so once a cosine schedule takes $\alpha$ below $10^{-3}$, bf16 weights stop moving. That is D2: the loss flattens at twice the fp32 loss exactly as the rate decays, with no error anywhere.

```python
w = torch.tensor(0.3, dtype=torch.bfloat16)                    # stored as 0.30078125
assert (w + 0.0009).item() == w.item() and (w + 0.0011).item() == 0.302734375
assert torch.finfo(torch.bfloat16).eps == 2 ** -7
```

### 7.2 The mixed-precision recipe

Keep **fp32 master weights** and optimizer states. Run the matmuls in bf16 with `torch.autocast(device_type, dtype=torch.bfloat16)`: autocast casts inputs to matmuls and convolutions and keeps reductions such as softmax, norms and the loss in fp32. The gradient lands in fp32 because the parameters are fp32. Memory per parameter stays at 16 bytes plus the bf16 activations, which is where the savings are. FP8 goes one step further for the big matmuls: modded-nanogpt's current record runs the MLP forward and backward fully in FP8 (🆕).

### 7.3 Derivation: stochastic rounding is unbiased

If you must store bf16 weights (to save memory), round **stochastically**: with neighbours $lo \le x \le hi$, return $hi$ with probability $p = (x - lo)/(hi - lo)$. Then $\mathbb E[\text{round}(x)] = lo + p(hi - lo) = x$, so tiny updates survive on average. The bit trick in Exercise 5 does this exactly: bf16 is the top 16 bits of fp32, so the low 16 bits $r$ of $x$ measure how far $x$ is above $lo$ in units of $(hi-lo)/2^{16}$. Add a uniform integer $U \in [0, 2^{16})$ and truncate. A carry into the kept bits happens exactly when $r + U \ge 2^{16}$, with probability $r/2^{16} = p$. The test adds $10^{-4}$ to 10,000 weights at 1.0 a thousand times: round-to-nearest stays at 1.0, and stochastic rounding ends at 1.1 on average.

## 8. Muon

### 8.1 Derivation: steepest descent under the spectral norm

**Intuition.** The gradient of a weight matrix is usually dominated by a few directions (a few large singular values). A step along it mostly pushes those, while useful but quiet directions barely move. Muon flattens the spectrum: it keeps the gradient's singular directions and sets every singular value to 1. Think of a mixing desk where you keep which instruments are playing but set every fader to the same level.

Ask for the step $\Delta$ that changes the loss fastest at a fixed size, with size measured by the spectral norm $\lVert\Delta\rVert_2$ (the most $\Delta$ can stretch a vector, which is what matters for a layer's output). Using $G = \sum_i \sigma_i u_i v_i^\top$,

$$\langle G, \Delta\rangle = \operatorname{tr}(G^\top\Delta) = \sum_i \sigma_i\, u_i^\top\Delta v_i \le \sum_i \sigma_i \lVert\Delta\rVert_2 \le \eta\sum_i\sigma_i,$$

because $u_i^\top\Delta v_i \le \lVert\Delta\rVert_2$ for unit vectors. Equality holds at $\Delta = \eta\,UV^\top$, since then $u_i^\top\Delta v_i = \eta$ for every $i$. So the steepest-descent step is $W \leftarrow W - \eta\,UV^\top$. Under the elementwise max-norm the same argument gives $-\eta\,\mathrm{sign}(G)$, which is Adam with its averaging switched off. Muon is to the spectral norm what sign descent is to the max-norm. Bernstein's [*Deriving Muon*](https://jeremybernste.in/writing/deriving-muon) adds a dimension factor, $\sqrt{\text{fan-out}/\text{fan-in}}$, by measuring vectors in RMS norm.

In practice Muon orthogonalizes the **momentum**, not the raw gradient (Liu et al. 2025, eqs. 1–4, with Nesterov momentum in footnote 1):

$$M_t = \mu M_{t-1} + G_t,\qquad O_t = \mathrm{NS}(G_t + \mu M_t),\qquad W_t = W_{t-1} - \eta_t\,(s\,O_t + \lambda W_{t-1}),$$

with $\mu = 0.95$ and a shape-dependent scale $s$ (§8.3). See the [paper guide](../../papers/muon.md).

### 8.2 Derivation: Newton–Schulz acts on singular values

An SVD per matrix per step is too slow on a GPU. Newton–Schulz needs only matmuls. If $X = USV^\top$, then $XX^\top = US^2U^\top$, so

$$aX + b(XX^\top)X + c(XX^\top)^2X = U\,(aS + bS^3 + cS^5)\,V^\top .$$

An odd polynomial in $X$ keeps $U$ and $V$ and applies $\varphi(s) = as + bs^3 + cs^5$ to every singular value. Iterating applies $\varphi$ repeatedly. Start from $X_0 = G/\lVert G\rVert_F$, so that every $s \le 1$ (because $\lVert G\rVert_2 \le \lVert G\rVert_F$), and pick $\varphi$ so that repeated application pushes every $s \in (0, 1]$ towards 1.

The classic cubic $\varphi(s) = 1.5s - 0.5s^3$ has $\varphi(1) = 1$ and $\varphi'(1) = 0$, so it converges to exactly $UV^\top$, but its slope at zero is only 1.5: a singular value of 0.01 is still 0.076 after 5 steps. Keller Jordan's quintic $(a, b, c) = (3.4445, -4.7750, 2.0315)$ maximizes the slope at zero ($a$) and gives up exact convergence: $\varphi(1) = 0.701$, and after 5 steps every singular value from about 0.002 up to 1 lands in $[0.68, 1.21]$ (those above 0.03 in $[0.68, 1.14]$). Jordan's post aims for a band of about $1 \pm 0.3$: good enough, and the model doesn't notice. Worked numbers for $s = 0.01$: $0.034 \to 0.118 \to 0.400 \to 1.093 \to 0.699$.

```python
a, b, c = 3.4445, -4.7750, 2.0315
phi = lambda s: a * s + b * s ** 3 + c * s ** 5
assert math.isclose(phi(1.0), 0.701, abs_tol=1e-9)
x0 = torch.linspace(0.002, 1.0, 100_000, dtype=torch.float64)
s = x0.clone()
for _ in range(5):
    s = phi(s)
assert 0.68 < s.min() and s.max() < 1.21
assert 0.68 < s[x0 >= 0.03].min() and s[x0 >= 0.03].max() < 1.14
G = torch.randn(32, 64, dtype=torch.float64)
X = G / G.norm()
for _ in range(5):
    A = X @ X.T
    X = a * X + (b * A + c * A @ A) @ X
U, S, Vh = torch.linalg.svd(G, full_matrices=False)
s5 = S / G.norm()
for _ in range(5):
    s5 = phi(s5)
assert torch.allclose(X, U @ torch.diag(s5) @ Vh, atol=1e-10)   # NS = U phi^5(S) V^T
```

### 8.3 Scaling Muon: Lemma 1, weight decay and which parameters

**Lemma 1** (Liu et al. 2025, proof in App. A). For a full-rank $A\times B$ matrix, $UV^\top$ has $r = \min(A, B)$ singular values equal to 1, so $\lVert UV^\top\rVert_F^2 = r$ and

$$\mathrm{RMS}(UV^\top) = \sqrt{\frac{\min(A,B)}{AB}} = \frac{1}{\sqrt{\max(A,B)}} .$$

AdamW's updates have an RMS of about 0.2 to 0.4 in practice, so Moonlight scales Muon's update by $s = 0.2\sqrt{\max(A,B)}$ (eq. 4). Then AdamW's learning rate and weight decay carry over unchanged, which is what lets a lab switch optimizers without a new hyperparameter sweep. Keller's original code uses $\sqrt{\max(1, A/B)}$ and Bernstein's derivation uses $\sqrt{A/B}$; PyTorch 2.15's `torch.optim.Muon` offers all three (code reading).

Two more findings from the paper. **Weight decay** is essential at scale: without it, weights and layer outputs keep growing in long runs (§2.2). And Muon applies only to **hidden 2-D matrices**. Embeddings, the output head, biases and norm gains stay on AdamW (Jordan 2024; Exercise 3). An embedding is a lookup table whose rows are updated independently, so orthogonalizing it across rows makes no sense, even though it is 2-D. With those rules, the paper's scaling-law fits say Muon reaches AdamW's loss with about 52% of the training FLOPs.

```python
for A_, B_ in [(64, 256), (256, 64), (128, 128)]:
    U, _, Vh = torch.linalg.svd(torch.randn(A_, B_, dtype=torch.float64), full_matrices=False)
    O = U @ Vh
    assert math.isclose(O.square().mean().sqrt().item(), 1 / math.sqrt(max(A_, B_)), rel_tol=1e-9)
    assert math.isclose((0.2 * math.sqrt(max(A_, B_)) * O).square().mean().sqrt().item(), 0.2, rel_tol=1e-9)
```

### 8.4 Derivation: what Newton–Schulz costs

For a square $m\times m$ matrix, one NS step is three matmuls ($XX^\top$, $A^2$, and the product with $X$), $6m^3$ FLOPs; $T$ steps cost $6Tm^3$. Training that matrix on a batch of $B$ tokens costs $6m^2B$. The ratio is $Tm/B$ (Jordan 2024). For the October 2024 speed run in Jordan's post ($m = 768$, $B = 524{,}288$ tokens, $T = 5$) that is 0.7%; for a Llama-405B-sized layer ($m = 16{,}384$, $B = 16$M tokens) about 0.5%. For a rectangular matrix, work on the side that makes $XX^\top$ the smaller Gram matrix (the transpose in Exercise 7). The real cost at scale is communication, because NS needs the whole matrix on one device (Distributed Muon, §2.3 of the paper; the 🏢 talk).

```python
assert math.isclose(5 * 768 / 524_288, 0.0073, rel_tol=1e-2) and math.isclose(5 * 16_384 / 16e6, 0.0051, rel_tol=1e-2)
```

## 9. The gradient noise scale and the critical batch size

**Intuition.** A minibatch gradient is the true gradient plus noise. Averaging $B$ examples shrinks the noise like $1/B$. Past some batch size the noise is already small compared with the signal, and doubling the batch buys almost nothing. The noise scale estimates where that point is, from quantities you can measure during training.

**Derivation** (McCandlish et al. 2018, App. A.1). Write per-example gradients as $g_i = G + \xi_i$ with $\mathbb E\xi_i = 0$ and covariance $\Sigma$. The batch mean $G_B = G + \frac1B\sum_i\xi_i$ has

$$\mathbb E\lVert G_B\rVert^2 = \lVert G\rVert^2 + \frac{\operatorname{tr}\Sigma}{B}\qquad\text{(eq. A.1)},$$

because the cross term has zero mean and the noise terms are independent. Measure $\lVert G_B\rVert^2$ at two batch sizes, $B_{small}$ (each worker's local gradient, before the all-reduce) and $B_{big}$ (after it), and solve the two linear equations for the two unknowns:

$$|\mathcal G|^2 = \frac{B_{big}\lVert G_{big}\rVert^2 - B_{small}\lVert G_{small}\rVert^2}{B_{big} - B_{small}},\qquad \mathcal S = \frac{\lVert G_{small}\rVert^2 - \lVert G_{big}\rVert^2}{1/B_{small} - 1/B_{big}}\qquad\text{(eq. A.2)}.$$

Both are unbiased; their ratio $B_{simple} = \mathcal S/|\mathcal G|^2$ is not, so average numerator and denominator over many steps before dividing. **Worked example:** four one-dimensional gradients $1, 3, 5, 7$ in workers of two: $\lVert G_{small}\rVert^2 = (2^2 + 6^2)/2 = 20$ and $\lVert G_{big}\rVert^2 = 4^2 = 16$, so $|\mathcal G|^2 = (64 - 40)/2 = 12$, $\mathcal S = 4/0.25 = 16$ and $B_{simple} = 1.33$. Exercise 9 implements this.

**What to do with it.** In the paper's model, the number of steps $S$ and the number of examples $E$ needed to reach a loss trade off as $(S/S_{min} - 1)(E/E_{min} - 1) = 1$ (eq. 2.11). At a batch of $B_{crit} = E_{min}/S_{min}$ you pay twice the minimum steps and twice the minimum data, the balanced point, and the noise scale estimates $B_{crit}$. It grows as the loss falls, which is why GPT-3 ramped its batch from 32k tokens to full over the first 4–12 billion tokens (App. B) and why modded-nanogpt grows its batch from 8 to 24 sequences per GPU during the run.

```python
g_small = (2.0 ** 2 + 6.0 ** 2) / 2; g_big = 4.0 ** 2
G2 = (4 * g_big - 2 * g_small) / (4 - 2); S_ = (g_small - g_big) / (1 / 2 - 1 / 4)
assert (G2, S_) == (12.0, 16.0)
```

## 10. Checkpoints that resume exactly

A checkpoint that "loads" is not the same as one that resumes. To continue as if training never stopped you need:

| State | Why |
|---|---|
| model `state_dict` | the weights |
| optimizer `state_dict` | AdamW's $m$, $v$ and per-parameter step counts; Muon's momentum. Without them the next steps are wrong for a while |
| step counter | the schedule's position |
| data RNG state (or the loader's position) | the same batches in the same order |
| global CPU RNG (and CUDA RNG on a GPU) | dropout masks |
| grad scaler, EMA weights, if used | |

Load with `torch.load(path, weights_only=True)`, the default since PyTorch 2.6: unpickling arbitrary objects can run arbitrary code, so store only tensors, numbers, strings, lists and dicts. Write to a temporary file and `os.replace` it, so a crash mid-save never leaves a half-written checkpoint. Exercise 10 checks that 5 steps, save, load into fresh objects, then 7 steps gives parameters bit-identical to 12 uninterrupted steps, with dropout on. Two PyTorch 2.15 changes matter here (🆕): passing a Python `set` of parameters to an optimizer is deprecated, because a set has no fixed order and the optimizer state could map to the wrong tensors on reload; and distributed checkpoints saved by 2.15 can't be read by 2.14.

## 11. Anatomy of a speed run

The *modded-nanogpt* speed run asks: how fast can 8 H100s train a model to 3.28 cross-entropy on the first 10,485,760 tokens of the FineWeb validation set? The target is Karpathy's llm.c GPT-2 (124M) reproduction, which took 45 minutes (record #1). Muon arrived in record #3 (24.9 minutes, October 2024). As of the repository's head commit `4ea6b93` (28 September 2026) the record is #92, **0.665 minutes**, set on 30 August 2026. Submissions must show their mean loss is ≤ 3.28 at $p < 0.01$ across runs, and the record is kept 0.001–0.002 below the target.

What an almost 70× speed-up (45 / 0.665 = 68) is made of, from the records table and the track-1 config you'll run:

- **The optimizer.** Muon (#3), then refinements: Polar Express coefficients (#38), NorMuon (#41), cautious weight decay (#43), and the current record's ANVIL optimizer. Embeddings, the head and scalars stay on an Adam variant.
- **The schedules.** The batch per GPU grows from 8 to 16 to 24 units of 2,048 tokens (131k to 393k tokens per step across the 8 GPUs), then tapers to 20 and finishes at 8 (the batch-size schedule arrived in #46). The learning rate scales with the batch ($(16/8)^{0.6} = 1.52$, $(24/8)^{0.5} = 1.73$), and decays linearly over the last 80% of the main stages to a floor of 0.30: a WSD shape with a long cooldown. Momentum warms up from 0.85 to 0.93 over 240 steps.
- **Curriculum.** Documents are cut to 896 tokens first, then 2,048, then 3,072; attention windows grow with them.
- **Systems.** FP8 matmuls, CUDA graphs, a patched FlashAttention-3 kernel, `torch.compile`.
- **Architecture.** Rotary embeddings, QK-norm and ReLU² (#5), soft-capped logits (#9), value embeddings (#14) and, in #92, a hashed n-gram table and mixed-width attention.

You'll run this code in the build. Your target is the 3.28 loss, not the record time: you'll get a log, see the stages switch, and compare your `train_time` with the record's.

## 12. Common mistakes, and how to spot them

- **Scheduler stepped per microbatch** (D1): log the rate at every optimizer step and compare it with your schedule function. With `accum=4` it reaches its floor at a quarter of the run.
- **bf16 parameters** (D2): print `next(model.parameters()).dtype`. If the loss stalls as the rate decays, check whether updates smaller than half an ulp are being rounded away.
- **Mean of microbatch means** with uneven padding (Exercise 6): test with microbatches of very different token counts against one big batch.
- **No bias correction, or $t$ starting at 0**: with $\beta_2 = 0.999$ the first few hundred steps are 3–6.6× too large, or you divide by zero.
- **L2 inside Adam instead of decoupled decay**: decay strength then depends on gradient size.
- **Weight decay on norm gains and biases**: most recipes exclude 1-D parameters from decay.
- **Muon on embeddings or the head**: the update makes no sense for a lookup table. Route by module type, not by `ndim` alone (Exercise 3).
- **Clipping per tensor instead of globally**: changes the update direction.
- **Resuming without RNG or optimizer state**: the loss curve shows a bump right after the resume.
- **Evaluating with dropout on, or on training data**: always `model.eval()` and a held-out split; validation loss, not training loss, is the number that counts.

## 13. How this is used in practice in 2026

- **Optimizers.** Muon-family optimizers are now a standard choice for hidden matrices in open pretraining recipes, with AdamW for the rest. PyTorch ships `torch.optim.Muon`, and 2.15 fixed a bug where Muon overwrote its momentum with bf16 gradients (🆕). Research continues on when to reset momentum and how weight decay interacts with it (🆕).
- **Schedules.** WSD-style schedules dominate when the training length isn't fixed in advance or when one run must serve several budgets; new work removes the need to choose the horizon at all (🆕).
- **Precision.** BF16 compute with FP32 master weights is the baseline. FP8 matmuls are routine on H100 and newer, and the speed run's record runs the whole MLP in FP8.
- **Batch size.** Batches ramp up as the noise scale grows, and labs fit scaling laws for the best batch size and learning rate as functions of compute.
- **Reproducibility.** Large runs checkpoint asynchronously and sharded (PyTorch DCP), and resume bit-exactly from step counters and RNG states.

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **Derive Adam's bias correction. What goes wrong at step 1 without it?** $m_t = (1-\beta_1)\sum_k \beta_1^{t-k}g_k$, so with a constant mean $\mathbb E[m_t] = (1-\beta_1^t)\mathbb E[g]$, and likewise $\mathbb E[v_t] = (1-\beta_2^t)\mathbb E[g^2]$. Divide by those factors. Without it, at $t = 1$ the step is $\alpha(1-\beta_1)/\sqrt{1-\beta_2}$ per coordinate: $3.16\alpha$ for $\beta_2 = 0.999$, rising to $6.6\alpha$ at step 12 and still above $3\alpha$ at step 100, when the network is most fragile.
2. **Why is AdamW's weight decay not L2 in Adam?** L2 adds $\lambda\theta$ to the gradient, which is then divided by $\sqrt{\hat v}$: loud parameters barely decay, quiet ones decay hard. AdamW applies $\theta \leftarrow \theta(1-\alpha\lambda)$ outside the preconditioner, so all weights shrink by the same fraction.
3. **What do warmup and clipping protect against, and why WSD?** Warmup keeps the rate below the stability limit ($\eta h < 38$ for Adam-style momentum at $\beta_1 = 0.9$) while curvature is high and Adam's $v$ is still a poor estimate. Clipping caps the step when a bad batch produces a huge gradient. WSD (constant, then a 1-sqrt cooldown over about the last 20%) matches cosine without fixing the length in advance, so you can extend a run or branch cooldowns from any checkpoint.
4. **FLOPs per token, and MFU for 150k tokens/s on the A1 model on an H100?** $6N + 12LdT$: 2 FLOPs per weight forward, 4 backward, plus attention scores and values. For the A1 model, $1.117\times10^8$ FLOPs per token; MFU $= 1.5\times10^5\cdot1.117\times10^8/9.89\times10^{14} = 1.7\%$.
5. **What does Muon do to singular values, why Newton–Schulz, and what stays on AdamW?** It replaces the (Nesterov) momentum $U S V^\top$ by roughly $UV^\top$, every singular value about 1 (roughly 0.7 to 1.2 with Jordan's coefficients): steepest descent under the spectral norm. Newton–Schulz uses only matmuls, which GPUs run fast in bf16, and costs about $Tm/B < 1\%$ extra FLOPs; an SVD is slow and hard to parallelize. Embeddings, the output head, biases, norm gains and scalars stay on AdamW.
6. **What must a checkpoint hold to resume bit-exactly?** Model and optimizer `state_dict`s, the step, the data sampler's RNG state or position, the global CPU and CUDA RNG states (dropout), and any scaler or EMA state. Load with `weights_only=True`.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (PyTorch `torch/optim/_muon.py` at `31a77fc`, release 2.15.0)</summary>

1. **Line 344 is `buf.lerp_(grad, 1 - momentum)`, an EMA, while the docstring writes $B_t = \mu B_{t-1} + g_t$. Do they give the same update?** `lerp_(grad, 1-μ)` computes $B \leftarrow \mu B + (1-\mu)g$, which is $(1-\mu)$ times the docstring's sum. With Nesterov (line 345), `grad.lerp(buf, μ)` $= (1-\mu)g + \mu B_{ema} = (1-\mu)(g + \mu B_{sum})$. Both inputs to Newton–Schulz are the same matrix times the constant $1-\mu$, and NS divides by the Frobenius norm first (line 60), so the output is identical. Only the stored buffer differs by that factor, which matters if you load a buffer from one implementation into another.
2. **Line 56 casts to bf16 before Newton–Schulz. Why is that fine here when D2 shows bf16 weights are not?** NS produces a direction whose singular values only need to land in a wide band (the docstring's lines 36–42 say $S' \sim \mathrm{Uniform}(0.5, 1.5)$ is fine), so relative errors of about 0.4% don't matter. The update is then added to fp32 parameters. D2's problem was different: tiny updates being rounded away in the stored weights themselves, every step, cumulatively.
3. **Lines 57–58 and 69–70 transpose when `rows > cols`. What does that save for a 4096×1024 weight?** NS then works on $X$ of shape 1024×4096, so the Gram matrix $XX^\top$ is 1024×1024 instead of 4096×4096. Per step that is $2\cdot1024^2\cdot4096 + 2\cdot1024^3 + 2\cdot1024^2\cdot4096 \approx 1.9\times10^{10}$ FLOPs instead of $2\cdot4096^2\cdot1024 + 2\cdot4096^3 + 2\cdot4096^2\cdot1024 \approx 2.1\times10^{11}$, about 11 times less.
4. **`_adjust_lr` (lines 74–87) has three options. What update RMS does each give for 1024×4096 and 4096×1024 weights?** By Lemma 1, $\mathrm{RMS}(UV^\top) = 1/\sqrt{4096} = 1/64$ for both shapes. "original", $\sqrt{\max(1, A/B)}$: 1 → 0.0156 for 1024×4096, and 2 → 0.031 for 4096×1024. "match_rms_adamw", $0.2\sqrt{\max(A,B)} = 12.8$: RMS 0.2 for both. "spectral_unclamped", $\sqrt{A/B}$: 0.5 → 0.0078, and 2 → 0.031. Only the Moonlight option makes AdamW's learning rate transfer; the default (`None`) is "original" (line 78), so set `adjust_lr_fn="match_rms_adamw"` if you reuse AdamW's rate.
5. **The docstring example (lines 289–296) sends every `p.ndim == 2` parameter to Muon, and line 351 decays with the unadjusted `lr`. What is wrong or surprising?** The example puts the token embedding and the output head into Muon, against the docstring's own advice a few lines up (Args, `params`) and against Jordan's and Moonlight's practice; route by module (Exercise 3). Line 351 multiplies by $1 - \text{lr}\cdot\lambda$ with the *unadjusted* lr while the update uses `adjusted_lr` (line 352), which matches Moonlight's eq. 4 ($W \leftarrow W - \eta(0.2\sqrt{\max(A,B)}\,O + \lambda W)$). Switching `adjust_lr_fn` therefore changes the ratio of update to decay: retune $\lambda$ when you switch.

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design outline: plan a pretraining run on a fixed GPU budget</summary>

**Prompt.** "You have $2,000 of on-demand H100 time and two weeks. Train the best English base model you can for a downstream fine-tuning team. Walk me through the plan."

1. **Requirements.** Clarify the target: a base model for fine-tuning, English, quality judged by validation loss on a held-out web sample plus a few zero-shot benchmarks. Inference cost matters, so smaller and over-trained may beat compute-optimal. Fix the deliverables: checkpoints, a training log and an eval report.
2. **Compute budget.** At about $2.69 per H100-hour (Runpod Community, checked 2026-12-08) that is about 740 GPU-hours. At 40% MFU on 989 TFLOP/s dense BF16: $740 \cdot 3600 \cdot 9.89\times10^{14}\cdot0.4 \approx 1.06\times10^{21}$ FLOPs. Keep 20% back for ablations and failures, so about $8\times10^{20}$ for the main run.
3. **Model size.** With $C \approx 6ND$ and the Chinchilla ratio $D \approx 20N$ (Week 11), $N = \sqrt{C/120} \approx 2.6$B parameters on about 52B tokens. Since inference cost matters, consider about 1B parameters on about 130B tokens. Choose width and depth from known-good shapes; count $6N + 12LdT$.
4. **Data.** A deduplicated, filtered web corpus (FineWeb-Edu-style) plus some code; tokenize once to `uint16` memmaps; hold out a validation split; check for contamination of the benchmarks.
5. **Training.** Pre-norm decoder with RoPE, SwiGLU and QK-norm; bf16 autocast with fp32 master weights; Muon for hidden matrices (with RMS matching, so AdamW's rate transfers) and AdamW for embeddings, head and gains; WSD schedule, so the run can be extended and you can branch cooldowns; batch ramp guided by the gradient noise scale; global clipping at 1.0; z-loss $10^{-4}$. Tune the learning rate on a 50–100M-parameter proxy first.
6. **Parallelism and throughput.** 8×H100 nodes with data parallel plus sharded optimizer state (Week 10); measure MFU in the first hour and fix the input pipeline if it's below about 35%.
7. **Evaluation.** Validation loss every N steps; small benchmark suite at each cooldown branch; loss-vs-compute plot against a scaling-law prediction.
8. **Serving handoff.** Export bf16 weights in safetensors, with the tokenizer and a config; document the context length and the data mix.
9. **Cost and risks.** Spot or community instances can disappear: checkpoint every 30–60 minutes with exact resume. Loss spikes: log the gradient norm, keep skip-batch and rollback procedures. Silent bugs: overfit one batch first, compare a 10-minute run against a known reference curve, and check scheduler and accumulation logic with tests (this week's drills). Budget overrun: hard spend limits and an automatic shutdown script.

</details>
