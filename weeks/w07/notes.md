# Week 7 lecture notes · Attention and Transformers

These notes are the lesson. Read them with a pen, and run every code block top to bottom in one session: each `assert` checks a claim from the text. The exercises in `exercises.py` are numbered in the order these sections introduce them.

**Notation.** One sequence of $T$ tokens is a matrix $X \in \mathbb{R}^{T\times d}$ with one token per row. In code a batch is `(B, T, C)`: batch, time, channels. A query matrix is $Q \in \mathbb{R}^{L\times d_k}$ ($L$ queries), keys $K \in \mathbb{R}^{S\times d_k}$ and values $V \in \mathbb{R}^{S\times d_v}$ ($S$ keys). Softmax acts on each row. A boolean mask is `True` where attention is **allowed**, the convention of `F.scaled_dot_product_attention` and of this week's exercises. `nn.MultiheadAttention` uses the opposite convention (§3).

## 0. Learning objectives

By the end you can:
1. Explain attention as a differentiable lookup, from Bahdanau's additive score to scaled dot-product attention, and justify the $1/\sqrt{d_k}$ with a variance argument.
2. Implement masked scaled dot-product attention and multi-head attention that match PyTorch's, including padding, fully masked rows and the bottom-right causal mask a KV cache needs.
3. Prove that a sinusoidal position code at $p+k$ is a fixed rotation of the code at $p$, and say what learned absolute positions cannot do.
4. Derive the attention backward pass, including $D = \mathrm{rowsum}(dO\circ O)$, and the online softmax behind FlashAttention.
5. Count a Transformer's parameters ($\approx 12d^2$ per block) and FLOPs ($\approx 6N$ per token, plus attention), and train a character GPT to validation loss ≤ 1.5 with ablations that show what each part buys.

## 1. From a bottleneck to a search: Bahdanau attention

**The problem.** Week 6's sequence-to-sequence model squeezes the whole source sentence into one fixed vector, then decodes from it. That is like translating a page after reading it once and closing the book: fine for a short sentence, hopeless for a long one. Bahdanau, Cho and Bengio (2014) let the decoder reopen the book at every step. Their Fig. 2 shows the payoff: the plain encoder-decoder's BLEU drops sharply as sentences get longer, while the attention model trained on sentences of up to 50 words shows no drop even at 50 words or more.

**Definition.** The encoder is a bidirectional RNN. It turns source word $j$ into an *annotation* $h_j$, the forward and backward states concatenated. At target step $i$ the decoder, in state $s_{i-1}$, scores every annotation with a small neural network, turns the scores into a distribution, and reads a weighted average (paper eqs. 5–6 and App. A.1.2):

$$e_{ij} = v_a^\top \tanh(W_a s_{i-1} + U_a h_j),\qquad \alpha_{ij} = \frac{\exp e_{ij}}{\sum_{k=1}^{T_x}\exp e_{ik}},\qquad c_i = \sum_{j=1}^{T_x}\alpha_{ij}h_j.$$

$W_a \in \mathbb{R}^{n'\times n}$, $U_a \in \mathbb{R}^{n'\times 2n}$ and $v_a \in \mathbb{R}^{n'}$ are learned; $n$ is the decoder width. The context $c_i$ then feeds the next decoder state and the output layer. The weights $\alpha_{ij}$ are a *soft alignment*. The paper reads $c_i$ as the expected annotation under the alignment distribution, and because everything is differentiable, the alignment is learned from translation loss alone, with no alignment labels.

**Cost.** The score network runs $T_x \times T_y$ times per sentence pair. $U_a h_j$ doesn't depend on $i$, so you compute it once per sentence (App. A.1.2), which Exercise 5 requires.

**Worked example.** Two annotations $h_1 = (1, 0)$ and $h_2 = (0, 1)$ with scores $e = (2, 0)$. Then $\alpha = (e^2, 1)/(e^2 + 1) = (0.8808, 0.1192)$ and $c = (0.8808, 0.1192)$: mostly word 1, a little of word 2.

```python
import math
import numpy as np
import torch
import torch.nn.functional as F
torch.manual_seed(0)

h = torch.tensor([[1., 0.], [0., 1.]])
alpha = torch.softmax(torch.tensor([2., 0.]), dim=0)
assert torch.allclose(alpha, torch.tensor([0.8808, 0.1192]), atol=1e-4)
assert torch.allclose(alpha @ h, alpha)          # c = sum_j alpha_j h_j
```

## 2. Scaled dot-product attention

**Intuition.** Attention is a soft dictionary lookup. Each position asks a question (its *query*), every position advertises what it holds (its *key*), and the answer is a blend of the *values*, weighted by how well each key matches the query. A Python `dict` returns the one value whose key equals your query; attention returns a weighted average of all values, with weights set by similarity. Vaswani et al. (2017) score with a dot product instead of Bahdanau's small network, because a batch of dot products is one matrix multiplication, which GPUs run very fast (§3.2.1).

**Definition** (paper eq. 1):

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.$$

Shapes: $QK^\top$ is $L\times S$, one score per (query, key) pair; the softmax makes each row a distribution $P$; $PV$ is $L \times d_v$. In *self*-attention, $Q = XW^Q$, $K = XW^K$ and $V = XW^V$ all come from the same sequence. In *cross*-attention (the encoder-decoder layer), queries come from the decoder and keys and values from the encoder output (paper §3.2.3).

**Why divide by $\sqrt{d_k}$.** Suppose the components of $q$ and $k$ are independent with mean 0 and variance 1 (paper footnote 4). Then $q\cdot k = \sum_{i=1}^{d_k} q_ik_i$ is a sum of $d_k$ independent terms, each with mean 0 and variance $E[q_i^2]E[k_i^2] = 1$, so $\mathrm{Var}(q\cdot k) = d_k$. At $d_k = 512$ the scores have a standard deviation of about 22.6, and a softmax over numbers that far apart is nearly one-hot. Its Jacobian, $\mathrm{diag}(p) - pp^\top$ (Week 1), then has entries near zero, so almost no gradient reaches the queries and keys. Dividing by $\sqrt{d_k}$ brings the variance back to 1, whatever the width.

**Worked example.** $q = (1, 0)$, keys $k_1 = (1, 0)$ and $k_2 = (0, 1)$, values $v_1 = (1, 2)$ and $v_2 = (3, 4)$, so $d_k = 2$. The scores are $(1/\sqrt2, 0) = (0.7071, 0)$, the weights $(0.6698, 0.3302)$ and the output $0.6698\,v_1 + 0.3302\,v_2 = (1.6605, 2.6605)$.

```python
q = torch.tensor([[1., 0.]]); K = torch.tensor([[1., 0.], [0., 1.]]); V = torch.tensor([[1., 2.], [3., 4.]])
P = torch.softmax(q @ K.T / math.sqrt(2), dim=-1)
assert torch.allclose(P, torch.tensor([[0.6698, 0.3302]]), atol=1e-4)
assert torch.allclose(P @ V, torch.tensor([[1.6605, 2.6605]]), atol=1e-4)

d = 512                                           # Var(q.k) = d for unit-variance components
dots = (torch.randn(100_000, d) * torch.randn(100_000, d)).sum(-1)
assert abs(dots.var().item() / d - 1) < 0.03
raw = (torch.randn(2000, 1, d) @ torch.randn(2000, d, 16)).squeeze(1)      # 16 keys per query
p_raw, p_scaled = torch.softmax(raw, -1), torch.softmax(raw / math.sqrt(d), -1)
assert p_raw.max(-1).values.mean() > 0.9          # unscaled: nearly one-hot
assert p_scaled.max(-1).values.mean() < 0.35      # scaled: a real distribution
```

**Stability.** $\mathrm{softmax}(s) = \mathrm{softmax}(s - \max_j s_j)$, so subtract each row's maximum before `exp`. Every score is then ≤ 0 and nothing overflows. Exercise 3 must survive scores of $10^4$.

## 3. Masks: causal, padding, and which corner

A mask removes (query, key) pairs before the softmax. You set their scores to $-\infty$, so $\exp(-\infty) = 0$ and they get exactly zero weight.

- **Causal mask.** A language model predicting token $t+1$ may read tokens $0..t$ only. Query $i$ may attend to key $j$ only if $j \le i$: a lower-triangular `torch.tril` pattern. Without it, position $t$ reads token $t+1$, which is its own target, and the loss falls toward zero while the model learns nothing (D1).
- **Padding mask.** Batched sentences of unequal length are padded. Padding is masked as a **key**, so nobody reads it. A padded *query* row produces garbage that you then ignore in the loss (§9.1).
- **Conventions differ.** In `F.scaled_dot_product_attention`, a boolean `attn_mask` is `True` where attention is allowed. In `nn.MultiheadAttention`, `attn_mask` and `key_padding_mask` are `True` where attention is **blocked**. Passing one library's mask to the other inverts it, silently.
- **Fully masked rows.** If a query can attend to nothing (a padded query whose keys are all masked, say), its row is all $-\infty$ and the softmax computes $0/0 = $ `nan`. One `nan` spreads through every later matmul and into the gradients. Exercise 3 returns zeros for such rows instead; real kernels choose their own rule, so check yours.

**Which corner.** When $L \ne S$ the causal mask must say where the queries sit. `is_causal=True` aligns the triangle to the **top-left** corner: query $i$ sees keys $0..i$. With a KV cache you hold $n$ old positions and feed $m$ new queries at absolute positions $n..n+m-1$. Query $i$ must see keys $0..n+i$: the triangle aligned to the **bottom-right** corner. For $n = 3$ old keys and $m = 2$ new queries (`x` = allowed):

```
               keys 0 1 2 3 4                    keys 0 1 2 3 4
top-left   query 0  x . . . .     bottom-right  query 0 (pos 3)  x x x x .
           query 1  x x . . .                   query 1 (pos 4)  x x x x x
```

Top-left lets the first new token see only key 0 and hides most of the prompt. PyTorch has both: `torch.nn.attention.bias.causal_upper_left` (what `is_causal=True` means) and `causal_lower_right`. Exercise 7 builds the bottom-right mask, `j <= n + i`, by hand.

```python
n, m = 3, 2
i, j = torch.arange(m)[:, None], torch.arange(n + m)[None, :]
bottom_right = j <= n + i
top_left = torch.ones(m, n + m, dtype=torch.bool).tril()
assert bottom_right.tolist() == [[True] * 4 + [False], [True] * 5]
assert top_left.tolist() == [[True] + [False] * 4, [True, True] + [False] * 3]
```

## 4. Multi-head attention

**Intuition.** One attention head computes one weighted average per query, so it can follow one relationship at a time. Multi-head attention is a committee of readers, each with a highlighter of a different color: one marks the previous word, one the subject of the verb, one the matching bracket. Each head works in its own small subspace, and an output projection merges their notes.

**Definition** (paper §3.2.2):

$$\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O,\qquad \mathrm{head}_i = \mathrm{Attention}(QW_i^Q, KW_i^K, VW_i^V),$$

with $W_i^Q, W_i^K \in \mathbb{R}^{d_{\text{model}}\times d_k}$, $W_i^V \in \mathbb{R}^{d_{\text{model}}\times d_v}$, $W^O \in \mathbb{R}^{hd_v\times d_{\text{model}}}$ and $d_k = d_v = d_{\text{model}}/h$. In code you never loop over heads. One `(E, 3E)` projection makes Q, K and V for all heads, then `view` and `transpose` move the heads into a batch dimension:

```
x (B, T, E) --Linear(E, 3E)--> split --> q, k, v (B, T, E)
  --view--> (B, T, h, E/h) --transpose(1, 2)--> (B, h, T, E/h)
  --attention per (batch, head)--> (B, h, T, E/h) --transpose, reshape--> (B, T, E) --Linear(E, E)--> out
```

**Parameters and FLOPs.** The four $E\times E$ projections plus biases give $4E^2 + 4E$ parameters, whatever $h$ is. Splitting into heads costs nothing: the paper keeps total computation constant across Table 3 rows (A). Count a multiply-add as 2 FLOPs. Per sequence of $T$ tokens, the projections cost $4 \times 2TE^2 = 8TE^2$. The scores $QK^\top$ cost $2T^2E$ summed over heads, and $PV$ another $2T^2E$, so $4T^2E$ in all. For GPT-2 small ($E = 768$) at $T = 1024$ that is 4.83 GFLOP of projections and 3.22 GFLOP of attention per layer. The $T^2$ term wins once $T > 2E$; that is why long context is expensive.

```python
E, T = 768, 1024
assert round(8 * T * E**2 / 1e9, 2) == 4.83 and round(4 * T**2 * E / 1e9, 2) == 3.22
mha = torch.nn.MultiheadAttention(E, num_heads=12, bias=True)
assert sum(p.numel() for p in mha.parameters()) == 4 * E**2 + 4 * E
```

**What heads buy.** Table 3 rows (A): one head of width 512 scores 24.9 dev BLEU; 8 heads of 64 score 25.8; 32 heads of 16 drop back to 25.4. The build's `one_head` ablation repeats this experiment on Shakespeare.

## 5. Positions

**Attention has no sense of order.** Permute the input rows and self-attention's output rows permute the same way: $\mathrm{Attn}(PX) = P\,\mathrm{Attn}(X)$ for any permutation matrix $P$. Shuffle a sentence and each word gets the same output vector, just in a new place, because nothing in $QK^\top$ knows where a row came from. CS224n A3 Q2 asks you to prove this for a whole layer.

```python
Wq, Wk, Wv = (torch.randn(8, 8, dtype=torch.float64) for _ in range(3))
def self_attn(X):
    return torch.softmax((X @ Wq) @ (X @ Wk).T / math.sqrt(8), dim=-1) @ (X @ Wv)
X, perm = torch.randn(5, 8, dtype=torch.float64), torch.tensor([3, 0, 4, 1, 2])
assert torch.allclose(self_attn(X[perm]), self_attn(X)[perm])     # equivariant: order is invisible
```

So you must inject position. There are three families.

**Sinusoids** (paper §3.5): $PE_{(p, 2i)} = \sin(p\,\omega_i)$ and $PE_{(p, 2i+1)} = \cos(p\,\omega_i)$ with $\omega_i = 10000^{-2i/d}$. Each pair of columns is a clock hand turning at its own speed, with wavelengths from $2\pi$ to $10000\cdot2\pi$. Read together, the hands tell the time, the way a clock's second, minute and hour hands do.

**Derivation: an offset is a rotation.** Fix one frequency $\omega$, and let $a = p\omega$ and $b = k\omega$. The angle-addition formulas give

$$\begin{bmatrix}\sin(a+b)\\ \cos(a+b)\end{bmatrix} = \begin{bmatrix}\sin a\cos b + \cos a\sin b\\ \cos a\cos b - \sin a\sin b\end{bmatrix} = \underbrace{\begin{bmatrix}\cos b & \sin b\\ -\sin b & \cos b\end{bmatrix}}_{R(k\omega)}\begin{bmatrix}\sin a\\ \cos a\end{bmatrix}.$$

$R(k\omega)$ depends on the offset $k$ but not on $p$. Stacking one such block per frequency gives a block-diagonal $M_k$ with $PE_{p+k} = M_k\,PE_p$ for every $p$: the "linear function of $PE_{pos}$" the paper hoped would make relative positions easy to learn. Rotations preserve dot products, so $PE_p\cdot PE_{p+k} = \sum_i \cos(k\omega_i)$ depends only on $k$.

```python
def pe(n_pos, dm, base=10000.0):
    w = base ** (-torch.arange(0, dm, 2, dtype=torch.float64) / dm)
    ang = torch.arange(n_pos, dtype=torch.float64)[:, None] * w
    out = torch.empty(n_pos, dm, dtype=torch.float64)
    out[:, 0::2], out[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return out, w
P_, w = pe(64, 16)
k = 5
blocks = [torch.tensor([[math.cos(k * x), math.sin(k * x)], [-math.sin(k * x), math.cos(k * x)]], dtype=torch.float64) for x in w]
M = torch.block_diag(*blocks)
assert torch.allclose(P_[k:], P_[:-k] @ M.T)                        # PE[p + k] = M_k PE[p] for every p
assert torch.allclose((P_[:-k] * P_[k:]).sum(-1), torch.cos(k * w).sum().expand(64 - k))
```

**Learned absolute positions** (GPT-2, nanoGPT, this week's build) are just a second embedding table, `wpe`, with one row per position up to `block_size`. They work as well as sinusoids in the paper (Table 3 row (E): 25.7 vs 25.8 BLEU). But they have no row for position `block_size`, so the model can't run on longer inputs, and with a KV cache you must look up the **absolute** position of each new token, not its index in the current chunk (D2).

**Relative positions.** Rotary embeddings (RoPE, Week 11) rotate $q$ and $k$ instead of adding a vector to $x$, so the score $q_m\cdot k_n$ depends on $m - n$ alone. A July 2026 paper argues, with proofs on a minimal retrieval task and experiments on a multi-layer model, that this exact equivariance is why rotary models extrapolate to longer inputs while learned absolute positions memorize the training range (🆕).

## 6. The Transformer block

**The residual stream.** Think of the hidden state as a shared whiteboard that runs the length of the network. Each sublayer reads it, computes something, and *adds* a note: $x \leftarrow x + \mathrm{Sublayer}(x)$. Nothing is erased, so a gradient can flow straight from the loss to the first layer along the identity path. The `no_residual` ablation removes the whiteboard and makes each layer overwrite the last.

**Two sublayers.** Attention moves information *between* positions. The feed-forward network (paper eq. 2) transforms each position *on its own*: $\mathrm{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$ with an inner width of $4d$ (2048 for $d = 512$). GPT-2 and the build use GELU instead of ReLU. Attention is the meeting where tokens share notes; the FFN is each token's own desk work afterwards.

**LayerNorm** rescales each token's vector over its $d$ features: $\mathrm{LN}(x) = \gamma\odot(x - \mu)/\sqrt{\sigma^2 + \epsilon} + \beta$, with $\mu$ and $\sigma^2$ the mean and variance of that token's features. Unlike BatchNorm it never mixes positions or examples, so it behaves the same in training and at batch size 1.

**Post-LN vs Pre-LN.** The paper normalizes *after* the residual add, $x \leftarrow \mathrm{LN}(x + \mathrm{Sublayer}(x))$ (§3.1, "Post-LN"). GPT-2 and nearly every model since normalize the sublayer's input instead, $x \leftarrow x + \mathrm{Sublayer}(\mathrm{LN}(x))$, and add one final LN before the output head ("Pre-LN"). Xiong et al. (2020, Theorem 1) show why at initialization. For Post-LN, the gradient of the last FFN layer's weights is $O(d\sqrt{\ln d})$ whatever the depth $L$. For Pre-LN it is $O(d\sqrt{\ln d / L})$, shrinking with depth. Large early gradients are why Post-LN needs a learning-rate warmup, and Pre-LN trains without one (see the 📄 skim card).

**Parameter count.** Per block, with biases: attention $4d^2 + 4d$, MLP $d\cdot4d + 4d + 4d\cdot d + d = 8d^2 + 5d$, two LayerNorms $4d$; total $12d^2 + 13d$. The build model ($V = 65$, $d = 384$, $L = 6$, `block_size` 256, tied embeddings) has $6(12d^2 + 13d) + Vd + 256d + 2d = 10{,}770{,}816$ parameters, the number `starter.py` prints. **Weight tying** (paper §3.4) reuses the token-embedding matrix as the output layer, so it is counted once. For GPT-2 small it saves $50257\times768 = 38.6$M parameters.

**FLOPs per token.** A forward and backward pass costs about $6N$ FLOPs per token for the matmuls with the $N$ non-embedding parameters (2 forward, 4 backward), plus $12LTd$ for the attention scores and the weighted sums. That is the estimate in nanoGPT's `estimate_mfu` (this week's code reading), which cites the PaLM paper's App. B. For the build, $6N = 64.0$M and $12LTd = 7.1$M, about 71M FLOPs per token, or $1.17\times10^{12}$ per iteration of $64\times256$ tokens.

```python
d, L, V, blk = 384, 6, 65, 256
total = L * (12 * d**2 + 13 * d) + V * d + blk * d + 2 * d
assert total == 10_770_816
N = total - blk * d                               # nanoGPT's non-embedding count subtracts wpe only
per_token = 6 * N + 12 * L * blk * d
assert per_token == 71_112_960 and round(per_token * 64 * blk / 1e12, 2) == 1.17
```

**Initialization.** GPT-2 scales the init of each residual output projection by $1/\sqrt{2L}$ (two residual adds per block), so the stream's variance doesn't grow with depth.

## 7. Derivation: the attention backward pass

You will meet this derivation in every attention kernel. Forward, for one head:

$$S = c\,QK^\top,\qquad P = \mathrm{softmax}_{\text{rows}}(S),\qquad O = PV,$$

with $c = 1/\sqrt{d_k}$. Given $dO = \partial\mathcal{L}/\partial O$, find $dQ$, $dK$ and $dV$. Use the matmul rule from Week 1: for $Y = AB$, $dA = dY\,B^\top$ and $dB = A^\top dY$.

1. $O = PV$ gives $dV = P^\top dO$ and $dP = dO\,V^\top$.
2. Each row of $P$ is the softmax of the matching row of $S$, with Jacobian $\mathrm{diag}(p) - pp^\top$. The vector-Jacobian product for row $i$ is $dS_i = p_i\circ dP_i - p_i\,(p_i\cdot dP_i)$, that is

$$dS = P\circ(dP - D\mathbf{1}^\top),\qquad D_i = \sum_j P_{ij}\,dP_{ij}.$$

3. The trick that FlashAttention uses: $D_i = \sum_j P_{ij}\,(dO_i\cdot V_j) = dO_i\cdot\sum_j P_{ij}V_j = dO_i\cdot O_i$. So $D = \mathrm{rowsum}(dO\circ O)$: a length-$L$ vector computed from $O$, without the $L\times S$ matrix $dP$.
4. $S = cQK^\top$ gives $dQ = c\,dS\,K$ and $dK = c\,dS^\top Q$.

**A conservation law.** Every row of $dS$ sums to zero: $\sum_j P_{ij}(dP_{ij} - D_i) = D_i - D_i\sum_j P_{ij} = 0$. Therefore $\sum_j dK_j = c\sum_i Q_i\sum_j dS_{ij} = 0$. That makes sense: adding the same vector $u$ to every key adds $c\,q_i\cdot u$ to every score in row $i$, which the softmax ignores, so the loss can't depend on the keys' common shift. A September 2026 paper finds that BF16 rounding in FlashAttention's backward breaks exactly this zero sum, leaking the mean key into the query gradient; together with a fused multiply-add in the forward softmax, it drives a late-training gradient blow-up (🆕). Exercise 9 tests the invariant.

```python
torch.manual_seed(1)
Q, K_, V_ = (torch.randn(4, 3, dtype=torch.float64, requires_grad=True) for _ in range(3))
dO = torch.randn(4, 3, dtype=torch.float64)
c = 3 ** -0.5
P = torch.softmax(c * Q @ K_.T, dim=-1); O = P @ V_
O.backward(dO)
D = (dO * O).sum(-1, keepdim=True)
dS = P * (dO @ V_.T - D)
assert torch.allclose(c * dS @ K_, Q.grad) and torch.allclose(c * dS.T @ Q, K_.grad)
assert torch.allclose(P.T @ dO, V_.grad) and torch.allclose(K_.grad.sum(0), torch.zeros(3, dtype=torch.float64))
```

**Memory.** A naive backward stores $P$: $L\times S$ numbers per head per layer. At $L = S = 8192$ that is 67M numbers for one head. FlashAttention stores only $O$ and the per-row log-sum-exp, then *recomputes* $P$ tile by tile in the backward pass. That costs extra FLOPs but saves memory traffic, which is the real bottleneck.

## 8. Derivation: the online softmax (FlashAttention's forward)

**The problem.** To compute $\mathrm{softmax}(s)\,V$ for a row of scores you need $\max_j s_j$ and $\sum_j e^{s_j - \max}$, which seem to need the whole row. FlashAttention (Dao et al. 2022) streams the keys in blocks that fit in fast on-chip memory (SRAM) and never writes the $L\times S$ matrix to GPU main memory (HBM). The analogy: you keep savings in a currency whose exchange rate only goes up. Each time the rate jumps, you rescale what you hold, and nothing is lost.

**The recurrence.** For one query, process key blocks $1, 2, \dots$. Keep a running max $m$, a running denominator $\ell$ and an unnormalized output $a$, starting from $m_0 = -\infty$, $\ell_0 = 0$, $a_0 = 0$. For block $b$ with scores $s_t$ and values $v_t$:

$$m_b = \max\!\big(m_{b-1}, \max_{t\in b}s_t\big),\quad \ell_b = e^{m_{b-1}-m_b}\,\ell_{b-1} + \sum_{t\in b}e^{s_t - m_b},\quad a_b = e^{m_{b-1}-m_b}\,a_{b-1} + \sum_{t\in b}e^{s_t - m_b}\,v_t.$$

**Proof by induction.** Claim: after block $b$, $\ell_b = \sum_{t\le b}e^{s_t - m_b}$ and $a_b = \sum_{t\le b}e^{s_t - m_b}v_t$, where $t\le b$ means every key seen so far. It holds trivially before the first block. If it holds after block $b-1$, then $e^{m_{b-1}-m_b}\ell_{b-1} = \sum_{t\le b-1}e^{s_t - m_{b-1}}e^{m_{b-1}-m_b} = \sum_{t\le b-1}e^{s_t - m_b}$: the old terms are re-expressed relative to the new max. Adding the new block's terms gives the claim for $b$, and likewise for $a$. After the last block, $a/\ell = \sum_t e^{s_t}v_t / \sum_t e^{s_t}$ is exactly the softmax-weighted average. Every exponent is ≤ 0, so it is also stable. The kernel also saves $\mathrm{lse} = m + \ln\ell$ for the backward pass, which rebuilds $P = e^{S - \mathrm{lse}}$ tile by tile.

**Worked example.** Scores $(1, 2 \mid 3)$ with scalar values $(10, 20 \mid 30)$. Block 1: $m = 2$, $\ell = e^{-1} + 1 = 1.3679$, $a = 10e^{-1} + 20 = 23.679$. Block 2: the max grows to 3, so both are rescaled by $e^{2-3} = 0.3679$: $\ell = 0.5032 + 1 = 1.5032$, $a = 8.711 + 30 = 38.711$, and $a/\ell = 25.752$, the full softmax answer.

```python
s, v = torch.tensor([1., 2., 3.]), torch.tensor([10., 20., 30.])
m, l, a = float("-inf"), 0.0, 0.0
for sb, vb in [(s[:2], v[:2]), (s[2:], v[2:])]:
    m_new = max(m, sb.max().item())
    corr = math.exp(m - m_new)                       # exp(-inf) = 0 on the first block
    l = l * corr + torch.exp(sb - m_new).sum().item()
    a = a * corr + (torch.exp(sb - m_new) * vb).sum().item()
    m = m_new
assert abs(a / l - (torch.softmax(s, 0) @ v).item()) < 1e-5 and round(a / l, 3) == 25.752
assert abs(m + math.log(l) - torch.logsumexp(s, 0).item()) < 1e-6
```

**Why it is faster.** FlashAttention does the same $O(N^2d)$ FLOPs (its Theorem 1). Its Theorem 2 counts HBM accesses: $\Theta(Nd + N^2)$ for standard attention against $\Theta(N^2d^2M^{-1})$ for FlashAttention, where $M$ is the SRAM size. For the paper's typical values, $d$ of 64–128 and $M$ around 100 KB, $d^2$ is many times smaller than $M$, so FlashAttention moves many times fewer bytes. Exercise 10 implements the forward pass, and its test checks that you never build a full $L\times S$ score tensor.

## 9. The training and decoding recipe

### 9.1 Label smoothing

The paper trains against a softened target (§5.4, $\epsilon_{ls} = 0.1$): $q = (1-\epsilon)\,\mathrm{onehot}(y) + \epsilon/V$, spreading $\epsilon$ uniformly over all $V$ classes (PyTorch's convention, which also gives the true class a share). The loss is $-\sum_k q_k\log p_k = (1-\epsilon)(-\log p_y) + \epsilon\cdot\mathrm{mean}_k(-\log p_k)$. It stops the model from driving one logit to infinity. The best achievable loss is now the entropy $H(q)$, not 0: for $V = 4$ and $\epsilon = 0.1$, $q = (0.925, 0.025, 0.025, 0.025)$ and $H(q) = 0.3488$ nats. The paper says it "hurts perplexity ... but improves accuracy and BLEU", and Table 3 rows (D) show it: without smoothing, dev perplexity is 4.67 and BLEU 25.3; with $\epsilon = 0.1$ (the base model), 4.92 and 25.8. Padding positions must contribute nothing to the sum *or* to the count you divide by.

```python
eps, Vn = 0.1, 4
qd = torch.full((Vn,), eps / Vn); qd[0] += 1 - eps
H = -(qd * qd.log()).sum()
assert abs(H.item() - 0.3488) < 1e-4
logits = qd.log()[None]                          # the optimum predicts p = q
assert torch.allclose(F.cross_entropy(logits, torch.tensor([0]), label_smoothing=eps), H)
```

### 9.2 Decoding: greedy, beam search and the length penalty

A trained model gives $p(y_t \mid y_{<t}, x)$. **Greedy** decoding takes the most likely token at each step, which can miss the best *sequence*. Suppose the first token is A with probability 0.6 or B with 0.4. After A the best next token has probability 0.4; after B, 0.9. Greedy commits to A and ends with $0.6\times0.4 = 0.24$, while A-then-anything never beats $0.4\times0.9 = 0.36$. **Beam search** keeps the $k$ best prefixes at each step, so beam 2 finds B. Summed log-probabilities favor short outputs, because every token adds a negative term. GNMT's length penalty divides the score by $lp(y) = ((5 + |y|)/6)^\alpha$. The paper decodes with beam 4 and $\alpha = 0.6$ (§6.1). Exercise 8 implements this exact algorithm.

```python
greedy, beam_best = 0.6 * 0.4, 0.4 * 0.9
assert beam_best > greedy
lp = lambda n, alpha=0.6: ((5 + n) / 6) ** alpha
assert lp(1) == 1.0 and lp(20) > lp(10)          # longer outputs get a larger divisor
```

**The schedule.** Paper eq. 3 warms the learning rate up linearly, then decays it as $1/\sqrt{\text{step}}$: $\mathrm{lr} = d^{-0.5}\min(\text{step}^{-0.5}, \text{step}\cdot w^{-1.5})$. The two branches meet at step $w$, where $\mathrm{lr} = (d\,w)^{-0.5}$, which is $7.0\times10^{-4}$ for $d = 512$ and $w = 4000$ (Exercise 1). The build uses nanoGPT's linear warmup and cosine decay instead.

```python
assert abs((512 * 4000) ** -0.5 - 6.99e-4) < 1e-6
```

### 9.3 The KV cache

Generation runs one token at a time. Without a cache, step $t$ recomputes keys and values for all $t$ earlier tokens, so generating $n$ tokens costs $O(n^2)$ projections. Each earlier token's $k$ and $v$ never change: causal masking means later tokens can't affect them. So you keep them. **Prefill** runs the prompt once and stores its keys and values. **Decode** runs one new token, appends its $k$ and $v$, and attends over the cache. Serving systems also split long prompts into chunks (*chunked prefill*), and each chunk needs the bottom-right causal mask of §3.

**Memory.** Per token, the cache holds $2\times L\times d$ numbers (keys and values, every layer). For the build model in FP16 that is $2\times6\times384\times2 = 9{,}216$ bytes. A 32-layer model with $d = 4096$ and full multi-head attention (the shape of Llama 2 7B) needs 512 KiB per token, so a 32k-token context takes 16 GiB for one sequence. That is why grouped-query attention, latent attention and cache compression exist (Weeks 11 and 23). DeepSeek-V4.1-Flash reports 890 bytes per token for its global cache (🆕).

```python
assert 2 * 6 * 384 * 2 == 9216
assert 2 * 32 * 4096 * 2 == 512 * 1024 and 32_768 * 512 * 1024 == 16 * 2**30
```

**Two classic bugs.** Use the cache's length as the position offset (D2), and the bottom-right mask for any chunk after the first (Exercise 7).

## 10. Pretraining: three shapes of Transformer

The same blocks make three families, which differ in their masks and their training objective. CS224n's pretraining lecture covers all three.

- **Encoder-only** (BERT, 2018): no causal mask, so every token sees both sides. It is trained with *masked language modeling*: hide 15% of the tokens and predict them. Good for understanding tasks such as classification, retrieval embeddings and tagging. It can't generate text left to right.
- **Decoder-only** (GPT): a causal mask and next-token prediction, so every position of every sequence is a training example. It generates naturally and caches well (§9.3). Most large language models are decoder-only, and this week's build is one; DeepSeek-V4.1-Flash's "causal encoder-decoder" (🆕) shows the line is moving again.
- **Encoder-decoder** (the 2017 Transformer, T5): a bidirectional encoder over the input, a causal decoder with cross-attention over the encoder's output. T5 pretrains it with *span corruption*: replace random spans of the input with sentinel tokens and generate the missing spans.

Vision uses the same encoder. A Vision Transformer (ViT) cuts an image into fixed-size patches, embeds each patch as a token, adds positions and runs an encoder-only Transformer; CS231n A3 Q1 builds a small one after the captioning decoder, and Week 19 returns to it. Pretraining a decoder on next-token prediction and then fine-tuning it is the subject of Phase 3 (Weeks 8–12).

## 11. Common mistakes, and how to spot them

- **A mask that is never applied** (D1): `att.masked_fill(...)` returns a new tensor; without `att = ...` the mask is lost. Symptom: a loss below the entropy floor. On i.i.d. random tokens no model can beat $\ln V$, so a training loss under $\ln 32 = 3.47$ means the model reads its targets.
- **Position ids not offset by the cache** (D2): the first generated token matches, the rest drift. Test: cached and uncached generation must agree token for token.
- **The wrong mask convention**: `nn.MultiheadAttention` blocks where the mask is `True`, `F.scaled_dot_product_attention` allows. Test against a slow loop that applies the mask by hand.
- **`is_causal=True` on a chunk after a prefix**: top-left alignment hides the prompt (§3).
- **Softmax over the wrong dimension**: `dim=-2` normalizes over queries. Check that each row of weights sums to 1.
- **Masking padded queries instead of padded keys**, or averaging the loss over padding: compare the loss with and without extra padding; it must not change.
- **`nan` from a fully masked row**: test a row with no allowed key.
- **Splitting heads with `reshape(B, h, T, d)` instead of `view(B, T, h, d).transpose(1, 2)`**: this mixes positions across heads, and nothing crashes. The MHA test compares against `nn.MultiheadAttention`.
- **Forgetting the $1/\sqrt{d_k}$**: training is slower and attention becomes nearly one-hot early.
- **Dropout left on at evaluation**: always call `model.eval()` before measuring validation loss or sampling.
- **Generating past `block_size` with learned positions**: crop the context to the last `block_size` tokens, as `generate` does.

## 12. How this is used in practice in 2026

- **The block.** Pre-normalization (usually RMSNorm), rotary positions, SwiGLU feed-forward layers and no biases make up the Llama-style decoder that most open models start from; you will add each to your model in Week 11.
- **Attention variants.** Multi-query, grouped-query and latent attention shrink the KV cache. Gating the attention output with a sigmoid improved stability and mitigated attention sinks in Qiu et al. (2025), although a September 2026 study did not reproduce the sink effect in small models (🆕). Kimi K3 (July 2026) combines Kimi Delta Attention, a linear-attention layer, with *Attention Residuals*, which replace the fixed residual sum with softmax attention over earlier layers' outputs (🆕).
- **Kernels.** Nobody ships the naive $L\times S$ attention. `F.scaled_dot_product_attention` dispatches to FlashAttention-style kernels, and the September 2026 BF16 analysis shows that the backward pass's numerics still matter at scale (🆕).
- **Serving.** LLM servers such as vLLM and SGLang use a paged KV cache, chunked prefill and continuous batching (Week 23). Cache compression is now a headline number in model reports (DeepSeek-V4.1-Flash, 🆕).
- **Decoding.** Beam search survives in translation and speech recognition. Chat models sample with temperature and top-$p$ instead, because beam search makes open-ended text repetitive.

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **Why divide by $\sqrt{d_k}$?** For unit-variance, independent components, $\mathrm{Var}(q\cdot k) = d_k$. Unscaled scores at $d_k = 512$ have a standard deviation of about 22.6, the softmax saturates to nearly one-hot, and its Jacobian $\mathrm{diag}(p) - pp^\top$ is near zero, so queries and keys stop learning. Scaling restores unit variance at any width (§2).
2. **Shapes and costs of multi-head attention for `(B, T, E)` with `h` heads.** QKV projection to `(B, T, 3E)`, split and view to `(B, h, T, E/h)`, scores `(B, h, T, T)`, weighted values `(B, h, T, E/h)`, merge to `(B, T, E)`, output projection. Parameters $4E^2 + 4E$, independent of $h$. FLOPs per sequence: $8TE^2$ for the projections plus $4T^2E$ for scores and values (§4).
3. **Why do Transformers need positions, and how do sinusoids help?** Self-attention is permutation-equivariant: shuffling the input shuffles the output the same way. Sinusoids add a position code; by the angle-addition formulas, $PE_{p+k} = M_kPE_p$ with $M_k$ block-diagonal rotations that depend only on $k$, so relative offsets are linear maps and $PE_p\cdot PE_{p+k}$ depends only on $k$ (§5).
4. **Derive $dS$.** $dV = P^\top dO$, $dP = dO\,V^\top$; the row-wise softmax VJP is $dS = P\circ(dP - D\mathbf{1}^\top)$ with $D_i = \sum_j P_{ij}dP_{ij} = dO_i\cdot\sum_jP_{ij}V_j = dO_i\cdot O_i$; then $dQ = c\,dS\,K$ and $dK = c\,dS^\top Q$. The rows of $dS$ sum to zero, so the key gradients sum to zero (§7).
5. **How does FlashAttention avoid the $L\times S$ matrix?** It streams key blocks through SRAM, keeping a running max, denominator and unnormalized output per query and rescaling them by $e^{m_{\text{old}} - m_{\text{new}}}$ when the max grows. It stores $O$ and the log-sum-exp per row; the backward pass recomputes $P = e^{S - \mathrm{lse}}$ tile by tile (§8).
6. **What does a KV cache store, how big is it, and why the bottom-right mask?** Every layer's keys and values for every past token: $2Ld$ numbers per token (9,216 bytes in FP16 for the build model). New queries sit at absolute positions $n..n+m-1$ and must see keys $0..n+i$; `is_causal=True` aligns the triangle top-left and would hide the prompt (§3, §9.3).

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (nanoGPT `model.py` at `3adf61e`)</summary>

1. **Shapes through `CausalSelfAttention.forward` (lines 52–76), and why `.contiguous()` on line 72?** `c_attn(x)` is `(B, T, 3C)`; `split` gives three `(B, T, C)`; `view(B, T, nh, hs).transpose(1, 2)` gives `(B, nh, T, hs)` with `hs = C // nh`. Attention returns `(B, nh, T, hs)`; `transpose(1, 2)` makes it `(B, T, nh, hs)`, but only as a strided view of memory laid out in head-major order. `.view` needs contiguous memory, so `.contiguous()` copies first; `reshape` would do the same thing implicitly.
2. **What does `is_causal=True` (line 64) mean, why a buffer for the manual path (line 49), and why line 235 drops it?** It applies the top-left causal triangle: query $i$ sees keys $0..i$. That is correct here because queries and keys are the same $T$ positions; for a chunk of new queries after a KV cache it would be wrong (notes §3). The manual path needs the triangle as a tensor. `register_buffer` makes it move with `.to(device)` and live in the state dict, but it is not a parameter, so the optimizer never touches it. It is a constant, not a learned weight, which is why `from_pretrained` skips it when copying GPT-2's weights.
3. **How much does weight tying (line 138) save, and why does `get_num_params` subtract `wpe` but not `wte` (line 159)?** For GPT-2 small, $50257\times768 = 38.6$M parameters (nanoGPT pads its vocabulary to 50304, so its own saving is $50304\times768$). The docstring explains the asymmetry: because of the sharing, `wte` is also the output layer, a matmul that costs FLOPs on every token, so it stays in the count; the position table is only a lookup.
4. **Why std $0.02/\sqrt{2\cdot n_{\text{layer}}}$ for parameters ending in `c_proj.weight` (lines 143–145)?** Those are the two projections that write into the residual stream in each block (attention's `c_proj` and the MLP's `c_proj`), so $2L$ terms are added to the stream. If each adds independent variance $\sigma^2$, the stream's variance grows by $2L\sigma^2$; scaling each std by $1/\sqrt{2L}$ keeps the total independent of depth (GPT-2 paper §2.3).
5. **Derive `flops_per_token = 6*N + 12*L*H*Q*T` (line 296).** $6N$: each parameter does one multiply-add (2 FLOPs) per token forward and twice that backward. Attention: per layer, per token, $QK^\top$ and $PV$ each take $H\cdot Q\cdot T = dT$ multiply-adds against the $T$ keys, so $2\times2dT = 4dT$ FLOPs forward and $12dT$ with the backward; times $L$ layers gives $12LdT$. It counts the full $T\times T$ score matrix, although causal attention could skip half of it, so it slightly overstates useful work for a causal model. Line 190 is a related inference trick: with no targets, only the last position goes through `lm_head`.

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design outline: a product-review translation service</summary>

**Prompt.** Translate customer product reviews between English and 5 other languages so shoppers can read reviews written in any of them. Reviews are typically 20–200 words; new reviews must be readable in all languages within 10 minutes; shoppers may also click "translate" on an old review and expect a result in under 1 s.

1. **Requirements.** Two paths: a batch path for new reviews (throughput, cost per million characters) and an on-demand path (p95 latency under 1 s for 200 words). Quality bar measured against human references and human ratings. Never invent content, keep product names and numbers exact, handle code-switched text, and fail safe by showing the original.
2. **Data.** Public parallel corpora (WMT, OPUS) plus in-domain pairs: reviews already translated by professionals, and back-translation of monolingual reviews (translate target-language reviews into English, train on the reversed pairs). Deduplicate, filter misaligned pairs with a language-ID and length-ratio check, and hold out a test set by product category and by time.
3. **Model.** Option A: an encoder-decoder Transformer per language pair, or one multilingual model with target-language tags. The encoder reads the whole review once, bidirectionally, and the decoder cross-attends to its outputs, which are computed once per request: the 2017 design. Option B: prompt or fine-tune a decoder-only LLM. It has better robustness and slang handling, but costs more per token and risks adding text. A strong answer picks A for the batch path, distills B into A, and justifies the choice with cost.
4. **Training.** Shared subword vocabulary, label smoothing 0.1, Pre-LN, warmup plus decay, checkpoint averaging (the paper averages the last 5 or 20). Fine-tune on in-domain data; tag back-translated data.
5. **Evaluation.** Offline: BLEU plus a learned metric (COMET-style), per language pair and per category, with special tests for numbers, product names, negation and very long reviews (§1's failure mode). Human side-by-side ratings before launch. Online: an A/B test of review engagement, plus the rate of "show original" clicks and of reports of bad translations.
6. **Serving.** Batch path: large batches sorted by length, beam 4 with length penalty 0.6, and an INT8 or FP8 model. On-demand path: a smaller distilled model, greedy or beam 2, a KV cache, and the cross-attention keys and values computed once per request. Cache translations by (review id, language, model version).
7. **Cost.** Estimate tokens per day × FLOPs per token ($\approx 2N$ forward for decoding, plus the encoder) ÷ realistic GPU throughput, and compare with an external translation API's price. Batch translation of new reviews dominates; on-demand translation of old reviews is cached.
8. **Risks.** Hallucinated or dropped content (detect with length-ratio and back-translation checks), toxic or offensive output, mistranslated safety information, bias across languages, and drift as product vocabulary changes. Mitigations: show the original, label machine translations as such, add a feedback button, and monitor per-language quality.

</details>
