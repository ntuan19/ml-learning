# Week 11 lecture notes: Scaling laws and modern architectures

These notes are the lesson for the week. Read them alongside CS336 Lectures 3, 4, 9 and 11, before the build. Every number in them was checked by running the code blocks (each block is self-contained; paste it into a Python session to rerun it). Where a number comes from my own calibration runs instead of a paper, I say so.

Two questions organize the week. First: **given a compute budget, how big should the model be and how many tokens should it see?** That is the scaling-law question, and the answer since 2022 is Chinchilla's: grow both about equally, roughly 20 tokens per parameter at the optimum. Second: **what does a 2026 transformer block look like, and why?** The answer is a short list of changes to the 2019 GPT-2 block: RMSNorm, rotary positions, a gated FFN, normalized queries and keys, shared or compressed key-value heads, and sparse experts. You will measure each one.

## Learning objectives

By the end of the week you can:

1. Count the parameters, training FLOPs and KV-cache bytes of a dense, GQA, MoE or MLA transformer by hand, and derive $C \approx 6ND$.
2. Derive Chinchilla's compute-optimal allocation (eq. 4) and explain why Kaplan et al. got a different exponent.
3. Fit IsoFLOP parabolas (Approach 2) and the Huber parametric law (Approach 3), and use them to predict a held-out run's loss within 5%.
4. Prove that RoPE makes attention scores depend only on relative position, and implement it in both memory layouts with a KV cache.
5. Implement GQA with QK-norm, DeepSeek-V3 routing with bias-only balancing, a sparse MoE layer, and MLA in its absorbed inference form.
6. Measure what each architecture change buys on TinyStories at fixed compute.

---

## 1. What a model costs

Think of a model as a factory. The **parameters** are the machines you have to buy and store. The **FLOPs** are the work each item (token) needs on its way through. The **KV cache** is the warehouse of half-finished items you keep while serving. You cannot plan a training run or a deployment without all three.

### 1.1 Parameters

A pre-norm decoder block with model width $d$, $H$ query heads, $H_{kv}$ key-value heads, head size $d_h$ and a SwiGLU FFN of width $d_{ff}$ has these weight matrices (no biases, as in Llama and in your A1 model):

| Piece | Shape | Parameters |
|---|---|---|
| $W_Q$, $W_O$ | $d \times H d_h$ each | $2\,d\,H d_h$ |
| $W_K$, $W_V$ | $d \times H_{kv} d_h$ each | $2\,d\,H_{kv} d_h$ |
| SwiGLU $W_1, W_3$ ($d \times d_{ff}$) and $W_2$ ($d_{ff}\times d$) | | $3\,d\,d_{ff}$ |
| two RMSNorm weights | $d$ each | $2d$ |

Add the token embedding ($Vd$), the LM head ($Vd$, unless tied to the embedding) and a final norm ($d$). A LayerNorm has a weight and a bias, so it counts $2d$.

**Worked example (by hand).** $V = 10$, $d = 4$, one layer, $H = H_{kv} = 2$, $d_h = 2$, $d_{ff} = 8$. Attention: four $4\times4$ matrices, 64. FFN: $3 \cdot 4 \cdot 8 = 96$. Norms: $2\cdot 4 + 4 = 12$. Embedding and head: $40 + 40$. Total **252**.

**Llama 3 8B.** $V = 128{,}256$, $d = 4096$, $L = 32$, $H = 32$, $H_{kv} = 8$, $d_h = 128$, $d_{ff} = 14{,}336$. Per layer: attention $2\cdot4096\cdot4096 + 2\cdot4096\cdot1024 = 41{,}943{,}040$, FFN $176{,}160{,}768$, norms $8192$, so $218{,}112{,}000$. Times 32 is $6{,}979{,}584{,}000$. Embedding plus head is $1{,}050{,}673{,}152$, and the final norm adds $4096$. Total: **8,030,261,248**, exactly the Hugging Face count. Notice that the embedding and head are 13% of the model. At small scale they dominate: in this week's sweep, the LM head is 97% of the $d = 32$ model.

For an MoE layer with $E$ routed experts of width $d_e$, $k$ of which fire per token, plus $S$ shared experts, the FFN holds $dE$ (router) $+ (E + S)\cdot 3 d d_e$ parameters but a token only touches $dE + (k + S)\cdot 3dd_e$ of them. That second count is the **active** parameter count. Mixtral 8x7B has 46.7B total and 12.9B active; DeepSeek-V3 has 671B total and 37B active (5.5%). Exercise 1 makes you get both right.

```python
import torch.nn as nn
V, d, dff = 10, 4, 8
m = nn.ModuleList([nn.Embedding(V, d), nn.Linear(d, V, bias=False), nn.RMSNorm(d)] +
                  [nn.Linear(d, d, bias=False) for _ in range(4)] + [nn.RMSNorm(d), nn.RMSNorm(d)] +
                  [nn.Linear(d, dff, bias=False), nn.Linear(d, dff, bias=False), nn.Linear(dff, d, bias=False)])
assert sum(p.numel() for p in m.parameters()) == 252
L, d, H, Hkv, hd, dff, V = 32, 4096, 32, 8, 128, 14336, 128256
per_layer = 2 * d * H * hd + 2 * d * Hkv * hd + 3 * d * dff + 2 * d
assert L * per_layer + 2 * V * d + d == 8_030_261_248
```

### 1.2 FLOPs: where $C \approx 6ND$ comes from

Multiplying an $m\times k$ matrix by a $k\times n$ matrix takes $mkn$ multiply-adds, which we count as $2mkn$ FLOPs. Take one linear layer $Y = XW$ with $X \in \mathbb R^{B\times k}$ and $W\in\mathbb R^{k\times n}$:

- forward: $Y = XW$ costs $2Bkn$;
- backward to the input: $\partial X = \partial Y\, W^\top$ costs $2Bkn$;
- backward to the weight: $\partial W = X^\top \partial Y$ costs $2Bkn$.

Each of the $kn$ weights therefore costs **2 FLOPs per token forward and 4 backward, 6 in all**. Summing over every weight matrix that a token passes through gives $6N$ FLOPs per token, and $C \approx 6ND$ for $D$ training tokens. The embedding lookup is not a matmul, so it doesn't count (Kaplan et al. leave embeddings out of $N$ for this reason; Chinchilla App. F counts the embedding as a matmul, which matters only for small models).

Attention adds work that has no weights. Per token and per layer, the query dots against $T$ keys ($2Td_{attn}$ FLOPs) and the softmax weights mix $T$ values (another $2Td_{attn}$), with $d_{attn} = Hd_h$. That is $4Td_{attn}$ forward and $12\,L\,T\,d_{attn}$ for training. Chinchilla App. F counts it this way, over the full $T\times T$ square. Kaplan's Table 1 counts attention as $2n_{layer}n_{ctx}d_{attn}$ (its "Mask" row), and eq. 2.2 writes $C_{forward} \approx 2N + 2n_{layer}n_{ctx}d_{model}$ (the same when $d_{attn} = d_{model}$): half of our count, which is what you get if you count only the causal half. Kernels and FLOP counters compute the full square, so this course uses $12LTd_{attn}$.

How big is that term? Its ratio to $6N$ is $12LTd/(6N)$. For the build's GPT-2 ladder model ($L=4$, $T=256$, $d=192$, $N_{flop} = 3.69$M, of which the LM head is 1.92M) it is 11%. For Llama 3 8B it is 7% at $T = 2048$ and 27% at $T = 8192$: at long context, "6N" undercounts noticeably.

```python
import torch, torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
B, k, n = 3, 5, 7
X = torch.randn(B, k, requires_grad=True); W = torch.randn(n, k, requires_grad=True)
with FlopCounterMode(display=False) as fc:
    F.linear(X, W).sum().backward()
assert fc.get_total_flops() == 6 * B * k * n          # 2 forward + 2 + 2 backward per weight per row
n_flop = 4 * (4 * 192 * 192 + 2 * 192 * 768 + 4 * 192) + 2 * 192 + 192 * 10_000   # ladder R0, LayerNorm
assert n_flop == 3_692_928 and round(12 * 4 * 256 * 192 / (6 * n_flop), 3) == 0.106
assert round(12 * 32 * 8192 * 4096 / (6 * 8_030_261_248), 2) == 0.27
```

### 1.3 Memory: training state and the KV cache

Training with AdamW in mixed precision stores, per parameter, bf16 weights (2 bytes), bf16 gradients (2), an fp32 master copy (4) and two fp32 moments (4 + 4): **16 bytes per parameter**, before activations (the ZeRO paper's $16\Psi$; see `papers/zero.md`). An 8B model needs 128 GB of training state; serving it in bf16 needs 16 GB of weights.

Serving adds the **KV cache**: every past token's keys and values, in every layer, kept so the next token doesn't recompute them. Per token it costs

$$\text{KV bytes per token} = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot b,$$

with the 2 for K and V and $b$ bytes per element. Llama 3 8B in bf16: $2\cdot32\cdot8\cdot128\cdot2 = 131{,}072$ bytes = 128 KiB per token, so an 8K-token sequence holds 1 GiB. Without GQA ($H_{kv} = 32$) it would be 4 GiB. Decoding one token reads all the weights and the whole cache once while doing only about $2N$ FLOPs, so decode is limited by memory bandwidth, not FLOPs. That is why the architecture changes in §6 attack the cache.

---

## 2. Scaling laws

### 2.1 The shape of the loss

Kaplan et al. (2020) trained hundreds of models and found that test loss falls as a power law in each resource when the others are not the bottleneck: $L(N) = (N_c/N)^{\alpha_N}$ with $\alpha_N \approx 0.076$ (eq. 1.1, $N$ = non-embedding parameters), $L(D) = (D_c/D)^{\alpha_D}$ with $\alpha_D \approx 0.095$ (eq. 1.2), and $L(C_{min})$ with $\alpha_C^{min} \approx 0.050$ (eq. 1.3). A power law is a straight line on log-log axes, so "10× more compute" buys a fixed *fraction* of loss reduction. Their headline allocation was $N_{opt} \propto C^{0.73}$ (eq. 6.1): with 10× more compute, make the model 5.4× bigger and train on only 1.9× more data. Models of that era were sized in that spirit; GPT-3 had 175B parameters and saw 300B tokens, under 2 tokens per parameter.

Chinchilla (Hoffmann et al., 2022) reached a different answer with a cleaner experiment: $N_{opt}\propto C^{0.50}$, meaning 10× compute buys a 3.2× bigger model *and* 3.2× more data. Their 70B Chinchilla, trained on 1.4T tokens (20 tokens per parameter) with Gopher's compute, beat the 280B Gopher on a large range of downstream tasks.

The model behind both is a decomposition of the loss into three parts (Chinchilla eq. 2):

$$\hat L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta} \tag{2}$$

Here $E$ is the entropy of natural text, the loss of a perfect model, which no amount of compute removes. $A/N^\alpha$ is the penalty for a model too small to represent the distribution (approximation error). $B/D^\beta$ is the penalty for seeing too little data, training too briefly (estimation and optimization error). An analogy: a student preparing for an exam with a fixed number of hours. Some questions are unanswerable ($E$). A student with a small notebook can't hold all the formulas ($A/N^\alpha$). A student who reads too few practice problems hasn't seen enough examples ($B/D^\beta$). With fixed hours, a bigger notebook means fewer problems read.

### 2.2 Derivation: the compute-optimal allocation

We want $\min_{N,D} \hat L(N,D)$ subject to $6ND = C$ (Chinchilla eq. 1 with the FLOP model). Substitute $D = C/(6N)$:

$$\hat L(N) = E + A N^{-\alpha} + B\left(\frac{C}{6}\right)^{-\beta} N^{\beta}.$$

Differentiate and set to zero:

$$\frac{d\hat L}{dN} = -\alpha A N^{-\alpha-1} + \beta B \left(\frac{C}{6}\right)^{-\beta} N^{\beta - 1} = 0
\;\;\Longrightarrow\;\; N^{\alpha+\beta} = \frac{\alpha A}{\beta B}\left(\frac{C}{6}\right)^{\beta}.$$

So

$$N_{opt}(C) = G\left(\frac{C}{6}\right)^{a},\quad D_{opt}(C) = G^{-1}\left(\frac{C}{6}\right)^{b},\quad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha+\beta}},\; a = \frac{\beta}{\alpha+\beta},\; b = \frac{\alpha}{\alpha+\beta}. \tag{4}$$

$D_{opt}$ follows from $D = C/(6N)$, and $a + b = 1$ because $N \cdot D$ must grow exactly like $C$. In $u = \ln N$ the objective is $E + Ae^{-\alpha u} + B'e^{\beta u}$, a sum of convex functions, so the stationary point is the global minimum.

The Lagrangian view gives a cleaner intuition. With multiplier $\lambda$ on $6ND = C$, the conditions $\partial_N: \alpha A N^{-\alpha} = 6\lambda ND$ and $\partial_D: \beta B D^{-\beta} = 6\lambda ND$ give

$$\frac{A/N^{\alpha}}{B/D^{\beta}} = \frac{\beta}{\alpha}.$$

**At the optimum, the model-size penalty and the data penalty stand in the fixed ratio $\beta:\alpha$, whatever the budget.** If one term is too large relative to the other, shift compute toward it. The exponent tells you who wins when compute grows: if $\alpha = \beta$, parameters and data grow equally ($a = b = 1/2$); if data helps faster ($\beta > \alpha$), spend relatively more of each new FLOP on parameters ($a > 1/2$).

### 2.3 Worked example and the "20 tokens per parameter" rule

Chinchilla's own fit (App. D.2, eq. 10) is $E = 1.69$, $A = 406.4$, $B = 410.7$, $\alpha = 0.34$, $\beta = 0.28$. Then $a = 0.28/0.62 = 0.452$ and $G = (0.34\cdot406.4 / (0.28\cdot410.7))^{1/0.62} = 1.345$. At Gopher's budget, $C = 5.76\times10^{23}$: $N_{opt} = 32$B and $D_{opt} = 3.0$T, about 93 tokens per parameter. That is *not* the famous 20. The paper's own Table A3 shows the same tension: Approach 3 says a 67B model wants 4.1T tokens (61 per parameter), while Approaches 1 and 2 (Table 3, Table A3) say 1.5–1.7T (22–25 per parameter).

Besiroglu et al. (2024) re-extracted the data from the paper's figures and refit eq. 2. They found the published Approach 3 fit inconsistent with the data and its confidence intervals implausibly narrow, and traced it to two causes: the original optimizer stopped before converging (a poor choice of loss scale), and the coefficients printed in the paper body are rounded in a way that biases predictions. Their refit, $E = 1.8172$, $A = 482.01$, $B = 2085.43$, $\alpha = 0.3478$, $\beta = 0.3658$, gives $a = 0.513$, and at Gopher's budget $N_{opt} = 72$B and $D_{opt} = 1.33$T, about 18 tokens per parameter, close to Chinchilla itself (70B, 1.4T). So "about 20 tokens per parameter" is the robust part of the result. The exact constants are fragile; §2.5 explains why.

```python
def opt(C, E, A, B, al, be):
    G = (al * A / (be * B)) ** (1 / (al + be))
    return G * (C / 6) ** (be / (al + be)), (C / 6) ** (al / (al + be)) / G
N, D = opt(5.76e23, 1.69, 406.4, 410.7, 0.34, 0.28)
assert round(N / 1e9) == 32 and round(D / 1e12, 1) == 3.0 and round(D / N) == 93
N, D = opt(5.76e23, 1.8172, 482.01, 2085.43, 0.3478, 0.3658)
assert round(N / 1e9) == 72 and round(D / 1e12, 2) == 1.33 and round(D / N) == 18
A, B, al, be = 406.4, 410.7, 0.34, 0.28
N, D = opt(1e21, 1.69, A, B, al, be)
assert abs((A / N**al) / (B / D**be) - be / al) < 1e-9            # penalties in ratio beta : alpha
```

### 2.4 The three approaches

Chinchilla estimated $N_{opt}(C)$ three independent ways (§3.1–3.3), which is the paper's real methodological contribution:

1. **Approach 1, training-curve envelope.** Train each model size with several schedule lengths. At each FLOP count, take the lowest loss over all runs; that envelope gives $N_{opt}(C)$. Result: $a = 0.50$.
2. **Approach 2, IsoFLOP profiles.** Fix a set of budgets. For each budget, train a range of model sizes, each for exactly $D = C/(6N)$ tokens, fit a parabola to loss versus $\ln N$, and take its vertex. Fit a power law through the vertices. Result: $a = 0.49$.
3. **Approach 3, parametric fit.** Fit eq. 2 to all runs and use eq. 4. Result: $a = 0.46$.

A detail of the method: each run's cosine schedule decays exactly over its own token budget. Kaplan used one schedule length for all runs and read losses off intermediate checkpoints, which makes short runs look worse than they are (Chinchilla's Fig. A1 shows a too-long cycle hurts). Chinchilla argued (App. B) that this is part of why Kaplan's models grew so fast with compute. Porian et al. (2024) later tested that and found careful decay is *not* essential to recover Chinchilla's exponent (§2.7). Matching the schedule is still right, because it gives every run its best final loss. Your build does what Chinchilla did: every run decays to 10% of its peak learning rate at its last step.

### 2.5 Approach 2 in detail: the IsoFLOP parabola

At a fixed budget, a tiny model can't use its data and a huge model can't take enough steps, so loss versus $\ln N$ is U-shaped. Near its minimum any smooth function looks like a parabola (its second-order Taylor expansion), so we fit $L \approx a u^2 + bu + c$ with $u = \ln N$. The vertex is at $u^* = -b/(2a)$ with loss $c - b^2/(4a)$. Two guards: $a > 0$ (convex), and $u^*$ inside the sampled range. A vertex outside your sizes is an extrapolation, not a measurement.

**Worked example from this week's calibration.** At $C = 3\times10^{13}$ FLOPs on TinyStories (my reference run of the build on 2026-12-08, CPU, with a stand-in BPE-10K tokenizer; build/BUILD.md, "Calibration"), five sizes gave:

| $N_{flop}$ | 0.330M | 0.747M | 1.293M | 2.035M | 3.189M |
|---|---|---|---|---|---|
| tokens | 14.4M | 6.2M | 3.5M | 2.2M | 1.4M |
| optimizer steps | 880 | 376 | 212 | 133 | 85 |
| val loss | 3.6035 | 3.3078 | 3.3610 | 3.6322 | 3.9219 |

The fit is $a = 0.343$, $b = -9.350$, $c = 67.00$, so $u^* = 13.62$, $N^* = 0.82$M and $L^* = 3.311$. The best measured run is $d = 64$ at 0.75M; the parabola puts the optimum a little higher, between the two best points, as the asymmetric losses suggest. At that vertex the model sees only about 7 tokens per parameter, far from Chinchilla's 20: at this scale the LM head is most of $N_{flop}$, and a model that gets fewer than a few hundred optimizer steps is limited by steps, not by tokens.

The second point shows at a budget 3× smaller. At $10^{13}$ the same five widths gave 4.116, 4.257, 4.405, 4.629 and 5.212: the best run is the *smallest*, because the larger ones get only 28–125 steps. The parabola still has a vertex inside the sampled range (0.46M, between the two smallest sizes), so the range guard passes, but it is fitted to one side of the U and deserves less trust. That is why the build's smallest budget is $3\times10^{13}$.

```python
import numpy as np, math
N = np.array([0.330, 0.747, 1.293, 2.035, 3.189]) * 1e6
L = np.array([3.6035, 3.3078, 3.3610, 3.6322, 3.9219])
a, b, c = np.polyfit(np.log(N), L, 2)
assert a > 0 and round(math.exp(-b / (2 * a)) / 1e6, 2) == 0.82 and round(c - b * b / (4 * a), 3) == 3.311
L13 = np.array([4.1159, 4.2573, 4.4048, 4.6291, 5.2121])
a, b, c = np.polyfit(np.log(N), L13, 2)
assert L13.argmin() == 0 and round(math.exp(-b / (2 * a)) / 1e6, 2) == 0.46    # vertex inside, best run at the edge
```

Approach 2 has known biases. Czech et al. (2026) show that the parabola is a Taylor approximation, so a wide grid, an off-center grid, or an asymmetric loss surface ($\alpha \ne \beta$) shifts the vertex even with noise-free data. On the published Llama 3 IsoFLOP data they estimate the bias at 6.5% of the training budget. Keep your grid centered on the optimum and not too wide, and check your vertices with Approach 3.

### 2.6 Approach 3 in detail: the Huber fit, and why it is fragile

Chinchilla fits eq. 2 by minimizing, over $(a, b, e, \alpha, \beta)$ with $A = e^a$, $B = e^b$, $E = e^e$ (eq. 3 and App. D.2 eq. 11):

$$\min \sum_i \operatorname{Huber}_\delta\Big(\operatorname{LSE}(a - \alpha\ln N_i,\; b - \beta \ln D_i,\; e) - \ln L_i\Big),\qquad \delta = 10^{-3}.$$

Each design choice has a reason:

- **LSE in log space.** $\ln(e^{a - \alpha \ln N} + e^{b - \beta\ln D} + e^e) = \ln(A/N^\alpha + B/D^\beta + E)$ exactly, so the residual is a relative error on the loss, and the reparametrization keeps $A, B, E$ positive without constraints.
- **Huber loss.** Quadratic for residuals under $\delta$, linear beyond, so a few diverged or mis-logged runs can't drag the fit. Chinchilla reports that larger $\delta$ overfits the small-compute runs. In the Exercise 9 test, four runs with 15% too-high loss move a least-squares fit to $\alpha = 0.27$, $\beta = 0.17$, while the Huber fit stays at $0.344$ and $0.276$.
- **L-BFGS from a grid.** The objective is not convex and has flat valleys where $A$ trades off against $\alpha$ (a larger exponent with a larger coefficient fits a narrow range of $N$ almost equally well). Chinchilla started from 4,500 points ($\alpha, \beta \in \{0, 0.5, \ldots, 2\}$, $e \in \{-1, -0.5, \ldots, 1\}$, $a, b \in \{0, 5, \ldots, 25\}$) and kept the best.

The gradient is short enough to write by hand, which makes L-BFGS fast and exact. Let $t_{i1} = a - \alpha u_i$, $t_{i2} = b - \beta v_i$, $t_{i3} = e$ with $u = \ln N$, $v = \ln D$, residual $r_i = \operatorname{LSE}(t_i) - \ln L_i$, and $w_{ij} = \operatorname{softmax}(t_i)_j \cdot \operatorname{Huber}'(r_i)$ with $\operatorname{Huber}'(r) = \operatorname{clip}(r, -\delta, \delta)$. Then

$$\frac{\partial}{\partial a} = \sum_i w_{i1},\quad \frac{\partial}{\partial \alpha} = -\sum_i w_{i1}u_i,\quad \frac{\partial}{\partial b} = \sum_i w_{i2},\quad \frac{\partial}{\partial \beta} = -\sum_i w_{i2} v_i,\quad \frac{\partial}{\partial e} = \sum_i w_{i3}.$$

```python
import numpy as np
from scipy.special import logsumexp, softmax
rng = np.random.default_rng(0); u, v, y = rng.uniform(15, 20, 8), rng.uniform(18, 24, 8), rng.uniform(0.7, 1.2, 8)
def obj(t, delta=1e-3):
    terms = np.stack([t[0] - t[3] * u, t[1] - t[4] * v, np.full_like(u, t[2])])
    r = logsumexp(terms, axis=0) - y
    w = softmax(terms, axis=0) * np.clip(r, -delta, delta)
    val = np.where(abs(r) <= delta, 0.5 * r**2, delta * (abs(r) - 0.5 * delta)).sum()
    return val, np.array([w[0].sum(), w[1].sum(), w[2].sum(), -(w[0] * u).sum(), -(w[1] * v).sum()])
t = np.array([6.0, 7.0, 0.5, 0.35, 0.3]); g = obj(t)[1]
num = np.array([(obj(t + h)[0] - obj(t - h)[0]) / 2e-7 for h in np.eye(5) * 1e-7])
assert np.allclose(g, num, rtol=1e-4, atol=1e-9)
```

What happened in this week's calibration (BUILD.md, "Calibration"): on a scaled copy of the build, ten runs at two budgets gave an Approach 3 fit with $\alpha = 0.95$ and $\beta = 0.27$, far from Chinchilla's 0.34 and 0.28, and a held-out prediction 3.2% too high at 2× the largest budget. A power law through the two IsoFLOP minimum losses came within 0.1%, though with two points that is partly luck. Few points, most of them far from their budget's optimum, leave the valley flat. You can see how flat: refitting from the four-decimal losses printed in BUILD.md moves $E$ from 0.455 to 0.001 and $\beta$ from 0.27 to 0.24, while the prediction moves only from 2.982 to 2.963. A practical rule: when the points span only a decade or two of compute, use Approach 2 for *where* the optimum is, report both loss predictions, and treat their disagreement as your error bar.

### 2.7 Why Kaplan said 0.73 and Chinchilla said 0.5

Two 2024 papers resolved the disagreement:

- **Pearce and Song (2024)** show that most of the gap comes from Kaplan counting *non-embedding* parameters while working at small scale (768 to 1.5B parameters). At small scale the embedding is a large share of the model, so the non-embedding count grows faster than the total as models get bigger, which bends the fitted exponent. Simulating the Chinchilla study under Kaplan's conditions reproduces exponents close to 0.73. Their recommendation: use total parameters and total compute.
- **Porian et al. (2024)** reproduce both results and trace the rest to three factors: the FLOPs of the last (LM head) layer, the warmup length, and optimizer hyperparameters that were not tuned for each scale (in particular AdamW's $\beta_2$ at small batch sizes). With those fixed, they recover Chinchilla's exponent. They also test Chinchilla's own explanation, the single schedule length, and find that careful learning-rate decay is not essential for it.

The lesson for your own sweeps: count everything consistently (this course counts the LM head and the attention-score FLOPs), match the schedule to each run, and tune the learning rate as a function of width.

### 2.8 Beyond compute-optimal

Chinchilla minimizes training compute. A deployed model also pays for inference, roughly $2N$ FLOPs per generated token. If you will serve trillions of tokens, a smaller model trained far past 20 tokens per parameter is cheaper overall. Sardana et al. (2023) formalize this, and they find that quality keeps improving out to extreme token-to-parameter ratios. Llama 3 was pretrained on about 15T tokens, so the 8B model saw roughly 1,900 tokens per parameter. Llama 3 still used IsoFLOP scaling laws (§3.2.1) to size its flagship. Budgets from $6\times10^{18}$ to $10^{22}$ FLOPs and a fit $D^\star(C) = AC^{\alpha}$ with $(\alpha, A) = (0.53, 0.29)$ predicted a 402B model on 16.55T tokens at $3.8\times10^{25}$ FLOPs; they trained 405B. A cautionary detail: plugging the printed coefficients into the formula gives 10.5T tokens, not 16.55T. Rounding alone can't explain the gap, because no pair that rounds to (0.53, 0.29) reaches 16.55T; the most favorable gives 14.3T. So the printed pair can't be the fit behind the paper's own number. Rounding still matters. $A$ is the value at $C = 1$ FLOP, 25 decades below the prediction, so rounding $\alpha$ by $\pm0.005$ alone moves the prediction by up to 34%. Report unrounded fits, and give the intercept at a budget inside your data.

```python
assert round(0.29 * 3.8e25**0.53 / 1e12, 1) == 10.5
assert round(0.295 * 3.8e25**0.535 / 1e12, 1) == 14.3 and round(3.8e25**0.005, 2) == 1.34
assert round(10**0.73, 1) == 5.4 and round(10**0.27, 1) == 1.9 and round(10**0.5, 1) == 3.2
```

---

## 3. Rotary position embeddings (RoPE)

### 3.1 Intuition and definition

Attention by itself is order-blind: permute the tokens and the outputs permute with them. GPT-2 adds a learned vector per absolute position to the input. RoPE instead *rotates* each query and key by an angle proportional to its position. Picture each pair of coordinates as a clock hand. Each pair turns at its own speed, from very fast (seconds) to very slow (hours). When a query at time $m$ compares itself to a key at time $n$, only the angle between their hands matters, and that depends only on $m - n$.

Formally (RoFormer §3.2), split a head vector $x \in \mathbb R^d$ into $d/2$ pairs. Pair $i$ is rotated by angle $m\theta_i$, with

$$\theta_i = 10000^{-2(i-1)/d},\quad i = 1, \ldots, d/2,$$

so $f(x, m) = R^d_{\Theta, m}x$ with $R^d_{\Theta,m}$ block-diagonal with $2\times2$ rotations (eq. 15). The efficient form (eq. 34) never builds the matrix:

$$R^d_{\Theta,m}x = x \otimes \cos(m\theta) + \operatorname{rot}(x)\otimes\sin(m\theta),\qquad \operatorname{rot}(x) = (-x_2, x_1, -x_4, x_3, \ldots),$$

where $\cos(m\theta)$ repeats each $\cos(m\theta_i)$ twice. In complex numbers, pair $(x_{2i}, x_{2i+1})$ is $z_i = x_{2i} + \mathrm{i}\,x_{2i+1}$ and RoPE is $z_i \mapsto z_i e^{\mathrm{i} m\theta_i}$. That is exactly how DeepSeek-V3's `apply_rotary_emb` computes it.

### 3.2 Proof of the relative-position property

Rotations are orthogonal and compose by adding angles: $R_m^\top = R_{-m}$ and $R_{-m}R_n = R_{n-m}$. So

$$\langle R_m q, R_n k\rangle = q^\top R_m^\top R_n k = q^\top R_{n-m}k, \tag{16}$$

which depends on positions only through $n - m$ (eq. 11 is satisfied with $g$ depending on $m - n$). In complex form, eq. 35 is the same statement: $\operatorname{Re}\sum_i q_i \bar k_i e^{\mathrm{i}(m-n)\theta_i}$. Two consequences. Rotation preserves norms, so RoPE never changes the size of $q$ or $k$. And it acts on $q$ and $k$ only, never on $v$, so it changes *where* a head looks, not *what* it reads.

**Worked example.** $d = 2$, $\theta = 1$, $q = k = (1, 0)$. At $m = 1$, $n = 0$ the score is $\cos(1) = 0.5403$. Shift both by 100: still $0.5403$. Change to $m = 1$, $n = 1$: the score becomes $1$.

```python
import torch
def rope_c(x, pos, base=10000.0):
    d = x.shape[-1]; th = base ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    z = torch.view_as_complex(x.double().reshape(*x.shape[:-1], d // 2, 2).contiguous())
    return torch.view_as_real(z * torch.polar(torch.ones_like(pos.double()[:, None] * th), pos.double()[:, None] * th)).flatten(-2)
q, k = torch.randn(64, dtype=torch.float64), torch.randn(64, dtype=torch.float64)
s = lambda m, n: float(rope_c(q[None], torch.tensor([m]))[0] @ rope_c(k[None], torch.tensor([n]))[0])
assert abs(s(7, 3) - s(107, 103)) < 1e-9 and abs(s(7, 3) - s(7, 5)) > 1e-3
x = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
assert abs(float(rope_c(x, torch.tensor([1]), base=1.0)[0] @ x[0]) - 0.5403) < 1e-4
```

### 3.3 Two layouts, and the KV cache

Eq. 34 pairs *adjacent* coordinates $(x_{2i}, x_{2i+1})$; Meta's Llama code and DeepSeek use it. Hugging Face and GPT-NeoX pair $(x_i, x_{i + d/2})$, the "rotate half" layout, which avoids a strided copy. The two are the same operation up to a fixed permutation of the head dimensions: evens first, then odds. Because $\langle Pq, Pk\rangle = \langle q, k\rangle$ for any permutation $P$, converting a checkpoint between layouts permutes the rows of $W_Q$ and $W_K$ (per head) and leaves every attention score unchanged. Exercise 4 asks you to prove this with a test. The common failure is mixing layouts: weights trained in one, inference code in the other. The model still runs and produces plausible-looking garbage.

With a KV cache, the new token at step $t$ must be rotated by its *absolute* position $t$, not by 0. Cached keys were rotated when they were computed; the new query must sit at the right angle relative to them. DeepSeek-V3's `Transformer.forward` slices `freqs_cis[start_pos:start_pos+seqlen]` for exactly this. Forgetting the offset is the bug in `debug_kv_rope.py`: the prefill is right and every later token is rotated as if it were at the start.

### 3.4 Frequencies, long context and precision

Pair $i$ has wavelength $\lambda_i = 2\pi/\theta_i$, from $2\pi$ tokens for the fastest pair to $2\pi\cdot 10000^{(d-2)/d}$ for the slowest: 54,410 tokens for $d_h = 128$. RoFormer §3.4.3 shows that this spread makes the bound on the score decay with distance (eqs. 36–37). Llama 3 raised the base to 500,000 so the slowest pair turns once per 2.56M tokens, which helps at 128K context. Context-extension methods (position interpolation, NTK scaling, YaRN) all work by rescaling these frequencies.

Compute the angles in float32, never in bf16. bf16 has an 8-bit significand, so between 16,384 and 32,768 representable numbers are 128 apart. At position 30,000, $m\theta_0 = 30000$ radians rounds by up to 64 radians, which scrambles the fast pairs. float32 spacing there is 0.002 radians. The Exercise 4 test feeds positions near 30,000 to catch this.

```python
import torch
assert torch.tensor(30000.0).bfloat16().item() == 29952.0         # bf16 spacing at 3e4 is 128
assert float(torch.tensor(30001.0, dtype=torch.float32)) == 30001.0
import math; assert round(2 * math.pi * 10000 ** (126 / 128)) == 54410 and round(2 * math.pi * 500000 ** (126 / 128) / 1e6, 2) == 2.56
```

---

## 4. Normalization: RMSNorm, pre-norm and QK-norm

**RMSNorm** (Zhang and Sennrich, 2019) rescales a vector by its root mean square: $\operatorname{RMSNorm}(x) = x / \sqrt{\tfrac{1}{d}\sum_j x_j^2 + \epsilon}\odot g$. Unlike LayerNorm it doesn't subtract the mean and has no bias. It is cheaper (one reduction instead of two, fewer parameters) and works as well, so every 2026 open model uses it. **Pre-norm** (normalize the input of each sub-layer, add the raw residual) keeps an identity path from the output back to the embeddings, which is what lets deep stacks train without warmup tricks. You built both in A1.

**QK-norm** applies RMSNorm to each head's query and key, after the projection and before RoPE. It bounds the attention logits. After normalization $\|\hat q\| = \|\hat k\| = \sqrt{d_h}$ (with unit weights), so by Cauchy–Schwarz

$$\left|\frac{\hat q\cdot \hat k}{\sqrt{d_h}}\right| \le \frac{\sqrt{d_h}\sqrt{d_h}}{\sqrt{d_h}} = \sqrt{d_h}.$$

For $d_h = 128$ the logits stay within $\pm 11.3$, so no single key can grab more than $e^{22.6}\approx 7\times10^9$ times the weight of another. Without it, logits can grow without bound as $W_Q$ and $W_K$ grow, the softmax collapses onto one token, and training spikes or diverges. That failure was documented at scale in ViT-22B (Dehghani et al., 2023). OLMo 2 and Qwen3 use QK-norm. With learned weights $g_q, g_k$ the bound becomes $\sqrt{d_h}\,\max|g_q|\max|g_k|$, which still can't run away quickly. Because RoPE preserves norms, the bound survives RoPE.

Two caveats from 2026. MLA caches latents, not keys, so QK-norm seemed incompatible with it until Han et al. ([arXiv:2606.16310](https://arxiv.org/abs/2606.16310)) showed the key-side RMS reduces to one scalar per token (see 🆕). And Tao et al., *Large Language Models without QK-Normalization* ([arXiv:2611.10560](https://arxiv.org/abs/2611.10560)), argue that normalizing throws away useful magnitude information (a query's norm sets how sharp its attention is; a key's norm, how strongly it attracts queries) and propose QK-MAP, a magnitude-aware projection. QK-norm is the default, not the last word.

```python
import torch
q, k = torch.randn(1000, 128) * 50, torch.randn(1000, 128) * 50
rms = lambda t: t / t.pow(2).mean(-1, keepdim=True).sqrt()
logits = (rms(q) * rms(k)).sum(-1) / 128 ** 0.5
assert logits.abs().max() <= 128 ** 0.5 + 1e-4
```

## 5. SwiGLU and the 8/3 rule

GPT-2's FFN is $W_2\,\operatorname{GELU}(W_1x)$ with $d_{ff} = 4d$: $8d^2$ parameters. SwiGLU (Shazeer, 2020) multiplies two projections, one through SiLU: $W_2(\operatorname{SiLU}(W_1x)\odot W_3x)$. The gate lets each hidden unit switch the other off smoothly, which consistently lowers loss at equal parameters. It has three matrices, so matching the parameter count needs $3d\,d_{ff} = 8d^2$, i.e. $d_{ff} = \tfrac{8}{3}d$, usually rounded to a multiple of 64 for the GPU. In the build's ladder, $d = 192$ gives exactly 512, and the GELU rung uses $4d = 768$: both FFNs have 294,912 parameters, so rung R3 measures the gate, not extra capacity.

## 6. Shrinking the KV cache: MQA, GQA, MLA

### 6.1 Grouped-query attention

From §1.3, the cache is $2LH_{kv}d_h$ elements per token. **Multi-query attention** (Shazeer, 2019) shares one K and one V head across all query heads ($H_{kv} = 1$), shrinking the cache $H$-fold, but it costs quality. **Grouped-query attention** (Ainslie et al., 2023) uses $G$ groups: query head $h$ reads KV head $\lfloor h/(H/G)\rfloor$. The GQA paper converts ("uptrains") a T5-XXL multi-head checkpoint by mean-pooling its K and V heads and continuing pretraining for 5% of the original steps. In their Table 1, uptrained GQA-8 nearly matches multi-head quality (47.1 vs 47.2 average) at nearly multi-query inference time (0.28 s vs 0.24 s, against 1.51 s for multi-head XXL). Llama 3 uses 8 KV heads at every size.

Implementation detail that Exercise 5 checks: group the *queries*, $(B, H_{kv}, g, T, d_h)$, rather than copying K and V $g$ times. And get the mapping right. `repeat_interleave` (head $h$ uses KV head $h // g$) is correct; `repeat` (KV head $h \bmod H_{kv}$) is a different, wrong model that still trains.

### 6.2 Multi-head latent attention and the absorption trick

DeepSeek-V2 and V3 go further: cache one low-rank latent per token and rebuild per-head keys and values from it. With $c_t = W^{DKV}h_t\in\mathbb R^{d_c}$ (eq. 1), per-head keys $k^C_{t,i} = W^{UK}_i c_t$ (eq. 2) and values $v^C_{t,i} = W^{UV}_i c_t$ (eq. 5), the content part of a score is

$$q_{t,i}^{C\top} k^C_{s,i} = q_{t,i}^{C\top} W^{UK}_i c_s = \big(W^{UK\top}_i q^C_{t,i}\big)^\top c_s.$$

Fold $W^{UK}_i$ into the query once per new token, then dot the result with the cached latents directly. No per-head key is ever built for past tokens. The same works on the output side:

$$o_{t,i} = \sum_s a_{ts} W^{UV}_i c_s = W^{UV}_i\Big(\sum_s a_{ts}c_s\Big),$$

so attend over the latents and apply $W^{UV}_i$ (and then $W^O$) once. That is the inference form in DeepSeek-V3's `model.py` (`attn_impl = "absorb"`): `q_nope` is multiplied by the $W^{UK}$ slice of `wkv_b`, scores are taken against `kv_cache` (the latents), and the output is multiplied by the $W^{UV}$ slice. Exercise 10 implements both forms and checks they agree to $10^{-10}$.

### 6.3 Why RoPE needs a decoupled key

RoPE breaks absorption. With rotated content keys the score would be $q^\top R_t^\top R_s W^{UK} c_s = q^\top R_{s-t}W^{UK}c_s$, and the matrix between $q$ and $c_s$ now depends on the position pair, so no single folded matrix exists. MLA's fix is a small separate key $k^R_t = \operatorname{RoPE}(W^{KR}h_t)\in\mathbb R^{d^R_h}$, **shared by all heads** (eq. 3), with a matching per-head RoPE query (eq. 8). The score becomes $(q^{C\top}k^C + q^{R\top}k^R)/\sqrt{d_h + d^R_h}$ (eq. 10). The cache per token per layer is $d_c + d^R_h$ elements. DeepSeek-V3 uses $d_c = 512$, $d^R_h = 64$, so 576 elements, against $2\cdot128\cdot128 = 32{,}768$ for full multi-head attention with its 128 heads of size 128: 57× smaller. Over 61 layers in bf16 that is 70,272 bytes per token, smaller than Llama 3 8B's 128 KiB despite a model 84 times larger.

The price is compute. In the absorbed form each score is a dot product of length $512 + 64 = 576$ instead of $128 + 64$, so prefill (compute-bound) often uses the naive form while decode (bandwidth-bound) uses the absorbed one.

```python
assert 61 * (512 + 64) * 2 == 70_272 and 2 * 32 * 8 * 128 * 2 == 128 * 1024
assert round(32768 / 576, 1) == 56.9
```

## 7. Mixture of experts

### 7.1 Routing and the load-balancing problem

An MoE layer replaces one FFN with $E$ expert FFNs and a **router** that sends each token to its top $k$. Think of hospital triage: a nurse (the router) sends each patient to two of many specialists. Total knowledge (parameters) grows with the number of specialists; the cost per patient (FLOPs) stays at two consultations. The danger is collapse. A slightly better expert gets more tokens, learns faster, gets even more tokens, while the rest starve. Collapse wastes parameters, and in expert-parallel training an overloaded expert's GPU makes every other GPU wait.

### 7.2 The Switch auxiliary loss and its gradient

Switch Transformers (Fedus et al., 2021, §2.2) add, per MoE layer,

$$\text{loss} = \alpha\, N\sum_{i=1}^N f_i P_i \tag{4}$$

with $f_i$ the fraction of the batch's tokens dispatched to expert $i$ (eq. 5, not differentiable) and $P_i$ the mean router probability for expert $i$ (eq. 6), and $\alpha = 10^{-2}$. Under uniform routing $f_i = P_i = 1/N$ and the loss equals $\alpha$. Why does it balance? Write $p_{t,j}$ for token $t$'s softmax probability of expert $j$ and $z_{t,j}$ for its logit. Since $\partial p_{t,i}/\partial z_{t,j} = p_{t,i}(\delta_{ij} - p_{t,j})$,

$$\frac{\partial\, \text{loss}}{\partial z_{t,j}} = \frac{\alpha N}{T}\, p_{t,j}\Big(f_j - \sum_i f_i\,p_{t,i}\Big).$$

Gradient descent lowers the logit of expert $j$ exactly when its load $f_j$ is above the token's probability-weighted average load. Overloaded experts lose probability, underloaded ones gain it. The cost is that this gradient flows into the same router weights as the language-modeling gradient and competes with it. A large $\alpha$ balances well and hurts quality.

```python
import torch
torch.manual_seed(0); T, N, alpha = 6, 4, 0.01
z = torch.randn(T, N, requires_grad=True); p = z.softmax(-1)
f = torch.bincount(p.argmax(-1), minlength=N).float() / T
(alpha * N * (f * p.mean(0)).sum()).backward()
pd = p.detach(); ref = alpha * N / T * pd * (f - (pd * f).sum(-1, keepdim=True))
assert torch.allclose(z.grad, ref, atol=1e-7)
```

### 7.3 DeepSeek-V3: sigmoid gates and bias-only balancing

DeepSeek-V3 (§2.1.2) changes three things.

1. **Sigmoid affinities.** $s_{i,t} = \sigma(u_t^\top e_i)$ (eq. 15) instead of a softmax over experts, so each expert's score is independent of the others. Gates are the selected affinities renormalized over the top $K_r$ (eqs. 13–14), and the inference code multiplies them by `route_scale = 2.5`.
2. **Bias for selection only.** Each expert has a bias $b_i$, added *only* when choosing the top-$K_r$: select on $s_{i,t} + b_i$, gate with $s_{i,t}$ (eq. 16). After each step, $b_i$ decreases by $\gamma$ if expert $i$ was overloaded and increases by $\gamma$ if underloaded. No gradient touches $b_i$, so balancing never fights the language-modeling loss. They used $\gamma = 0.001$ for the first 14.3T tokens and 0 for the last 500B (§4.2).
3. **A tiny sequence-wise loss** for safety (eqs. 17–20): $\mathcal L_{Bal} = \alpha\sum_i f_iP_i$ with $f_i = \frac{N_r}{K_rT}\sum_t\mathbb 1[i\in\text{TopK}_t]$ and $P_i = \frac1T\sum_t s'_{i,t}$, $s'$ being the affinities normalized over all experts, computed per sequence, with $\alpha = 10^{-4}$. Balanced routing gives exactly $\alpha$; total collapse onto $K_r$ experts gives $\alpha N_r/K_r$.

They also restrict each token to experts on at most 4 nodes and drop no tokens. The 2026 view (Hou and Yurtsever) is that the auxiliary loss behaves like a proportional controller and the bias update like an integral controller on the sign of the load error. The integral term is what removes persistent imbalance; that's why the bias update works.

**Worked example.** Four experts receive $[10, 2, 4, 4]$ tokens (mean 5) with $\gamma = 0.1$. The biases move by $[-0.1, +0.1, +0.1, +0.1]$. Expert 0 becomes less likely to be selected next step; its gate values, when it is selected, don't change.

```python
import torch
load = torch.tensor([10., 2., 4., 4.])
assert torch.equal(0.1 * torch.sign(load.mean() - load), torch.tensor([-0.1, 0.1, 0.1, 0.1]))
T, E, K, a = 16, 8, 2, 1e-4
s = torch.full((T, E), 0.5); P = (s / s.sum(-1, keepdim=True)).mean(0)
f = torch.bincount((torch.arange(T * K) % E), minlength=E).float() * E / (K * T)
assert abs(float(a * (f * P).sum()) / a - 1) < 1e-6           # balanced routing gives exactly alpha
```

### 7.4 Implementation pitfalls

- **Duplicate indices.** If you flatten the (token, expert) slots and write `out[token_ids] += contributions`, PyTorch's indexed assignment writes each index once, so with top-2 routing one of each token's two experts silently disappears. Use `index_add_`. A per-expert loop with `y[idx] += ...` is safe only because, inside one expert, each token appears at most once (top-$k$ picks distinct experts); DeepSeek's `MoE.forward` relies on that. This is `debug_moe_combine.py`.
- **Router precision.** Compute router logits and affinities in float32. DeepSeek's code does the softmax variant in float32 explicitly.
- **Counting FLOPs.** Active parameters, not total, set FLOPs per token, but total parameters set memory and communication. Sarkar et al. ([arXiv:2608.10605](https://arxiv.org/abs/2608.10605)) show that the compute-optimal sparsity and the *cluster*-optimal sparsity differ once you model the hardware.

---

## 8. What the build's ladder measures

The build trains seven models at the same width (192), depth (4), context (256) and token budget (200 steps, 3.28M tokens), each adding one change. The reference run (CPU, 2 threads, a shared machine, a stand-in tokenizer; see BUILD.md, "Calibration") gave:

| Rung | Val loss | Change | Change in seed σ |
|---|---|---|---|
| R0: GPT-2 block | 3.564 | | |
| R1: + RMSNorm | 3.603 | +0.039 | +2.3 |
| R2: + RoPE | 3.220 | −0.383 | −22.9 |
| R3: + SwiGLU | 3.134 | −0.086 | −5.1 |
| R4: + QK-norm | 3.186 | +0.052 | +3.1 |
| R5: + GQA (2 KV heads) | 3.223 | +0.037 | +2.2 |
| R6: + MoE (8 experts, top-2) | 3.187 | −0.036 | −2.2 |
| R3 with seeds 0, 1, 2 | 3.134, 3.148, 3.168 | σ = 0.017 | |

```python
import numpy as np
sigma = np.std([3.1344, 3.1478, 3.1677], ddof=1)
deltas = {"rmsnorm": 0.0392, "rope": -0.3834, "swiglu": -0.0855, "qknorm": 0.0516, "gqa": 0.0373, "moe": -0.0364}
z = {k: round(v / sigma, 1) for k, v in deltas.items()}
assert round(sigma, 3) == 0.017 and z == {"rmsnorm": 2.3, "rope": -22.9, "swiglu": -5.1, "qknorm": 3.1, "gqa": 2.2, "moe": -2.2}
assert round(np.sqrt(2) * sigma, 3) == 0.024     # the noise of a difference between two runs
```

Read it with the noise row in mind. A difference smaller than about two seed standard deviations is not a result, and the difference of two single runs has noise $\sqrt 2\,\sigma = 0.024$, so even the 2–3σ rows are weak evidence. Position information is the one change that matters enormously here: RoPE is worth 0.38 nats over learned positions. SwiGLU's gate is a clear, smaller win at equal parameters. The rest are small or slightly negative at this scale, and that is a finding too. Several of these changes exist for reasons a 4-layer, 3M-token model can't show: QK-norm for stability at high learning rates and scale, GQA for serving memory (here it cut the KV cache 3× and the FLOPs per token by 5%, and cost 0.037 nats), MoE for capacity per FLOP at large token counts. The MoE rung also needed a faster bias step than DeepSeek-V3's: with $\gamma = 10^{-3}$ the experts never balanced in 200 steps, so the ladder uses $10^{-2}$ (BUILD.md, "Calibration").

## 9. Common mistakes (and how to spot them)

| Mistake | Symptom | Check |
|---|---|---|
| Decode step rotated from position 0 (`debug_kv_rope.py`) | Prefill and the first generated token are right; later tokens drift | Cached logits must equal a full forward over the same tokens |
| Mixing RoPE layouts between checkpoint and code | Fluent nonsense, no error | Convert with the even/odd permutation; test scores before and after |
| RoPE angles in bf16 | Long-context quality falls off a cliff | Compute angles in float32 |
| GQA with `repeat` instead of `repeat_interleave` | Trains fine, can't load real checkpoints | Compare with SDPA using `repeat_interleave` |
| `out[idx] += ...` with duplicate indices (`debug_moe_combine.py`) | top-2 behaves like top-1 | Compare with a per-token loop |
| Gate computed from $s + b$ | Biases change outputs, balancing disturbs the LM loss | `bias.grad` must stay empty; gates sum to 1 over the chosen $s$ |
| FLOPs counted with non-embedding $N$ at small scale | Exponent drifts toward Kaplan's | Count the LM head; include $12LTd_{attn}$ |
| One schedule length for all sweep runs | Small budgets look worse than they are | Decay each run over its own tokens |
| IsoFLOP vertex outside the sampled sizes | Wild $N_{opt}$, huge extrapolation errors | Add sizes on the open side |
| Fitting the parabola in $N$ instead of $\ln N$ | Vertex skewed toward large $N$ | Fit in $\ln N$ |
| Least squares instead of Huber in Approach 3 | One diverged run moves $\alpha$, $\beta$ by 0.1 | Use Huber with $\delta = 10^{-3}$ |
| Quoting rounded fit coefficients | Extrapolation off by tens of percent | Keep full precision |

## 10. How this is used in practice in 2026

The 2026 open frontier is almost entirely MoE plus aggressively compressed attention, and every item in this week's 🆕 list builds on these notes. DeepSeek-V4 (a preview report in 2026, [arXiv:2606.19348](https://arxiv.org/abs/2606.19348)) moves to a hybrid of compressed sparse attention and heavily compressed attention and trains with Muon (W9), and V4.1-Flash (September 2026, [arXiv:2609.19969](https://arxiv.org/abs/2609.19969)) adds cross-layer KV reuse and FP4 KV storage, bringing the global KV cache to 890 bytes per token, against about 70 KB for V3 (§6.3). Kimi K3 (July 2026) routes each token to 16 of 896 experts, an even sparser version of §7. QK-normed MLA (June 2026) reconciles §4 with §6. The feedback-control paper (November 2026) reinterprets §7.3. Systems work such as the redesigned Olmo-core MoE stack (November 2026) reports that routers can learn to game load-balancing losses ("token gerrymandering"), one more reason to prefer bias-based balancing and to monitor real loads. And "Compute-Optimal Is Not Cluster-Optimal" (August 2026) argues that the Chinchilla question should be asked with the cluster in the loop: once MFU, memory and communication are modeled, the optimal sparsity changes. Scaling laws themselves are still Chinchilla-shaped. What changed is what people fit them to (sparsity, data mixtures, inference cost) and how carefully (Approach 3 with variable projection instead of parabolas, per Czech et al.).

---

## Answers

<details id="gate-answers"><summary>✅ Gate answers</summary>

1. **Derive $C\approx 6ND$.** For each weight matrix, forward is $2$ FLOPs per weight per token, the input gradient $2$, the weight gradient $2$ (§1.2). Sum over the weights a token passes through ($N$) and the $D$ tokens. Attention scores add $12LTd_{attn}$ per token, which matters at long context.
2. **Derive eq. 4.** Substitute $D = C/(6N)$ into eq. 2, differentiate in $N$, solve: $N_{opt} = G(C/6)^{\beta/(\alpha+\beta)}$, $G = (\alpha A/\beta B)^{1/(\alpha+\beta)}$, and $D_{opt} = C/(6N_{opt})$. At the optimum $A/N^\alpha : B/D^\beta = \beta:\alpha$.
3. **Why did Kaplan get 0.73?** Mainly non-embedding parameter counting at small scale (Pearce and Song); also LM-head FLOPs, warmup, and untuned optimizer settings per scale (Porian et al.). Chinchilla blamed the fixed schedule length read at intermediate checkpoints, but Porian et al. found careful decay is not needed to recover the 0.5 exponent.
4. **KV cache of Llama 3 8B at 8K context in bf16, and with MHA instead of GQA.** $2\cdot32\cdot8\cdot128\cdot2 = 128$ KiB/token, so 1 GiB; with 32 KV heads, 4 GiB.
5. **Why does MLA need a decoupled RoPE key?** RoPE puts a position-dependent rotation between $q$ and $W^{UK}c$, so $W^{UK}$ can't be folded into the query once. A separate small RoPE key shared across heads keeps the latent path position-free.
6. **What does DeepSeek-V3's bias do, and what doesn't it do?** It shifts which experts are selected, nudged by $\pm\gamma$ per step against the load error. It doesn't change gate values and receives no gradient, so balancing doesn't distort the LM objective.

</details>

<details id="code-reading-answers"><summary>🔍 Code-reading answers (DeepSeek-V3 `inference/model.py` @ 9b4e978)</summary>

1. **What is cached per token in the absorbed path, and how big is it?** `kv_cache` holds the normalized latent (`kv_lora_rank = 512`) and `pe_cache` the rotated shared key (`qk_rope_head_dim = 64`), lines 443–444: 576 numbers per layer per token. The naive path caches full per-head K (`n_heads × 192`) and V (`n_heads × 128`), lines 440–441.
2. **Where is $W^{UK}$ absorbed, and where is $W^{UV}$?** Line 483 multiplies `q_nope` by `wkv_b[:, :qk_nope_head_dim]` (the $W^{UK}$ rows of `wkv_b`), so scores are taken directly against `kv_cache` (lines 486–487). Line 495 multiplies the attended latents by `wkv_b[:, -v_head_dim:]` ($W^{UV}$) before `wo`.
3. **How does the code apply RoPE, and how does it handle the cache offset?** `apply_rotary_emb` (lines 378–394) views adjacent pairs as complex numbers and multiplies by `freqs_cis`, the interleaved layout of eq. 34, computed in float32. `Transformer.forward` slices `freqs_cis[start_pos:start_pos+seqlen]` (line 786), so new tokens get their absolute positions.
4. **In `Gate.forward`, what does the bias touch?** It is added to `scores` for group and expert selection (lines 582–583), but `weights` gathers from `original_scores` (line 594), the bias-free affinities; with sigmoid scoring the weights are renormalized (lines 595–596) and scaled by `route_scale` (line 597). The bias exists only for the 671B config (`dim == 7168`, line 564).
5. **Why is `y[idx] += expert(x[idx]) * weights[idx, top, None]` (line 689) safe here, when the same pattern is the bug in `debug_moe_combine.py`?** `torch.where(indices == i)` (line 688) returns each token at most once for a given expert, because top-$k$ selects distinct experts. Duplicates only arise when you flatten all experts' slots into one indexed write. The shared expert's output is added unconditionally (line 690).

</details>

<details id="system-design-outline"><summary>🎤 System-design outline: plan the pretraining run for a 2026 open model</summary>

**Prompt.** You have 4,096 H100-class GPUs for 60 days and must ship an open-weight chat model that serves cheaply at 128K context. Choose dense versus MoE, size, tokens, and architecture, and justify each with numbers.

- **Requirements.** Quality target (beat a named open baseline), serving budget (tokens/s per GPU, max KV memory per sequence), context length, license, deadline. Ask about expected inference volume: it decides how far past Chinchilla-optimal to train.
- **Data.** Token budget available after dedup and filtering, mixture by domain, decontamination, tokenizer (vocabulary size trades embedding parameters for sequence length).
- **Model.** Compute: GPUs × days × 86,400 s × peak FLOP/s × MFU (state your MFU assumption, for example 40%). Run an IsoFLOP sweep at 3–4 small budgets (each 10× apart, about $10^{19}$–$10^{21}$), fit Approach 2 and Approach 3, extrapolate $N_{opt}$, then deliberately go smaller and longer if inference volume is large (§2.8). Architecture: pre-norm RMSNorm, RoPE with a large base, SwiGLU, QK-norm, GQA (8 KV heads) or MLA if KV memory dominates, MoE with fine-grained experts, a shared expert, and bias-based balancing if parameter memory per FLOP is cheap for you.
- **Training.** AdamW or Muon (W9), warmup plus cosine or WSD schedule (`papers/wsd-schedule.md`), learning rate transferred across width (μP-style), batch-size ramp, bf16 with fp32 master weights or FP8 with fine-grained scaling, checkpointing and loss-spike recovery, MoE load monitoring per layer.
- **Evaluation.** Held-out loss tracked against the scaling-law prediction (a miss of more than a few percent means a bug or a data problem), downstream benchmarks at checkpoints, long-context evaluation after context extension.
- **Serving.** KV bytes per token × context × concurrent sequences must fit next to the weights; compute it for the chosen attention (§1.3, §6). Expert parallelism and routing balance at inference.
- **Cost.** GPU-hours × price; the sweep should be under 10–25% of the main run (CS336 A3 uses 25%).
- **Risks.** Extrapolation error, loss spikes, router collapse, data exhaustion (repeated epochs), and hardware failures; mitigations are a mid-scale validation run, QK-norm, bias balancing with load alarms, and frequent checkpoints.

</details>
