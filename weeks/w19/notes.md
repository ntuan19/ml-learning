# Week 19 lecture notes · ViT, CLIP and vision-language models

These notes are the written lesson for the week. Read them with a Python shell open: every code block runs on a laptop CPU in under a second (`~/ml-env/bin/python`), and each one checks its own claims with `assert`. The exercises in `exercises.py` implement the same equations, so the section numbers here match the docstrings there.

## 0. Learning objectives

By Sunday you can:

1. Turn an image into a sequence of patch tokens, prove that the patch embedding is a strided convolution, and count a ViT's parameters and forward FLOPs exactly (Exercises 1 and 2).
2. Explain what changes when you fine-tune a ViT at a higher resolution, and resize its position embeddings (Exercise 3).
3. Write CLIP's symmetric InfoNCE loss, derive its gradient by hand through the temperature and the L2 normalization, and check it against autograd (Exercises 4 and 5).
4. Derive SigLIP's sigmoid loss, explain its bias initialization, and compute it chunk by chunk the way it is sharded across devices (Exercises 6 and 7).
5. Build a zero-shot classifier from prompts, and reach the CLIP paper's Oxford-IIIT Pets accuracy with a released checkpoint (Exercise 8 and build Part A).
6. Splice projected image tokens into a language model's input, mask the labels correctly, and train a LLaVA-style projector that measurably lowers caption loss (Exercise 10 and build Part B).

## 1. Patches as tokens

**Intuition.** A transformer eats a sequence of vectors. Text arrives as a sequence already; an image does not. ViT's move is blunt: cut the image into a grid of small squares, flatten each square into a vector, and treat each square as a word. It is like reading a comic strip panel by panel, where every panel becomes one token.

**Definition (ViT §3.1, eq. 1).** An image $x \in \mathbb R^{H\times W\times C}$ is reshaped into $N = HW/P^2$ flattened patches $x_p^i \in \mathbb R^{P^2 C}$. A learned matrix $E \in \mathbb R^{(P^2C)\times D}$ maps each patch to the model width $D$, a learned `[class]` token is prepended, and learned position embeddings $E_{pos}\in\mathbb R^{(N+1)\times D}$ are added:

$$z_0 = [x_{class};\, x_p^1E;\, x_p^2E;\dots;\, x_p^NE] + E_{pos}.$$

Then $L$ pre-LayerNorm blocks follow (eqs. 2 and 3): $z'_\ell = \mathrm{MSA}(\mathrm{LN}(z_{\ell-1})) + z_{\ell-1}$ and $z_\ell = \mathrm{MLP}(\mathrm{LN}(z'_\ell)) + z'_\ell$. The image representation is $y = \mathrm{LN}(z_L^0)$, the final state of the `[class]` token (eq. 4).

**Patch embedding is a convolution.** Multiplying each non-overlapping $P\times P$ patch by the same matrix $E$ is exactly a convolution with kernel size $P$ and stride $P$: each output pixel of the convolution is a dot product of one filter with one patch. That's why every implementation (timm, Hugging Face, open_clip) writes `nn.Conv2d(C, D, kernel_size=P, stride=P)`. The only thing you must get right is the flattening order. A conv weight has shape $(D, C, P, P)$, so a patch must be flattened in $(C, P, P)$ order, channel first, to line up with `weight.reshape(D, -1)`. Patches are listed in row-major order over the $(H/P)\times(W/P)$ grid.

```
image (B, C, H, W)
  └─ reshape (B, C, H/P, P, W/P, P)
     └─ permute (B, H/P, W/P, C, P, P)
        └─ reshape (B, N, C·P·P)   N = (H/P)(W/P)
           └─ @ E (C·P·P, D)  ->  (B, N, D)  ==  conv(x).flatten(2).transpose(1, 2)
```

**Worked example.** A 224 × 224 RGB image with $P = 16$ gives a 14 × 14 grid, so $N = 196$ patches of $16\cdot16\cdot3 = 768$ numbers each. With $P = 32$ the grid is 7 × 7 and $N = 49$. Halving the patch size quadruples the sequence length.

```python
import torch
from torch import nn

def patchify(x, P):
    B, C, H, W = x.shape
    x = x.reshape(B, C, H // P, P, W // P, P).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(B, (H // P) * (W // P), C * P * P)

torch.manual_seed(0)
x = torch.randn(2, 3, 32, 48)                        # a wide image: grid 2 x 3
conv = nn.Conv2d(3, 8, kernel_size=16, stride=16)
p = patchify(x, 16)
assert p.shape == (2, 6, 768)
ref = conv(x).flatten(2).transpose(1, 2)             # (B, N, D)
mine = p @ conv.weight.reshape(8, -1).T + conv.bias
assert torch.allclose(mine, ref, atol=1e-5)
assert torch.equal(p[0, 1], x[0, :, 0:16, 16:32].reshape(-1))   # patch (0, 1) is index 1
```

**Inductive bias.** A CNN bakes in locality and translation equivariance at every layer. In ViT only the patch cut and the MLPs are local, and the 1-D position embeddings start with no idea that patch 15 sits under patch 1 (§3.1, *Inductive bias*). It must learn 2-D structure from data: pretrained on ImageNet-1k, ViT-L loses to a ResNet; on 303M JFT images it wins (§4.3, Fig. 3 and 4).

## 2. Counting parameters and FLOPs

Counting a model by hand is the fastest way to find out whether you understand it, and every serving and training estimate starts here.

**Parameters.** With width $D$, MLP width $M$, depth $L$, patch size $P$, $C$ channels and $N$ patches (all Linear layers with biases):

- patch embedding: $P^2CD + D$
- `[class]` token and position embeddings: $D + (N+1)D$
- one block: two LayerNorms ($2\cdot 2D$), fused QKV ($3D^2 + 3D$), output projection ($D^2 + D$), MLP ($DM + M + MD + D$)
- final LayerNorm $2D$ and a head $DK + K$ for $K$ classes.

Per block this is about $4D^2 + 2DM = 12D^2$ when $M = 4D$. For ViT-B ($D = 768$, $M = 3072$, $L = 12$) that's 7.08M per block and 85M in the blocks, which is the "86M" of ViT Table 1. Note that the count barely depends on the patch size: only the patch embedding and the position table change.

**FLOPs.** Count matrix multiplies at 2 FLOPs per multiply-accumulate. With $T = N + 1$ tokens, one block costs

$$\underbrace{2T\cdot D\cdot 3D}_{\text{QKV}} + \underbrace{2T^2D}_{QK^\top} + \underbrace{2T^2D}_{AV} + \underbrace{2TD^2}_{\text{out}} + \underbrace{4TDM}_{\text{MLP}} = 24TD^2 + 4T^2D \quad (M = 4D).$$

The linear part is $24TD^2$, which is $2T$ times the $12D^2$ block parameters: the usual "2 FLOPs per parameter per token". The attention part $4T^2D$ is quadratic in tokens. For ViT-B/16 at 224 px, $T = 197$ and $4T^2D / 24TD^2 = T/(6D) = 4.3\%$: at this size attention scores are cheap and the MLPs dominate.

**Worked example.** ViT-B/16 at 224 px: the patch embedding costs $2\cdot196\cdot768\cdot768 = 0.231$ GFLOPs; each block costs $0.697 + 0.119 + 0.232 + 1.859 = 2.908$ GFLOPs; twelve blocks plus the head give **35.13 GFLOPs**, or 17.56 G multiply-accumulates. Vision papers and timm quote the MAC number as "FLOPs", so when a table says ViT-B/16 is 17.6 GFLOPs, it means yours divided by two. At 384 px the grid becomes 24 × 24, $T = 577$, and the cost is 110.97 GFLOPs, 3.16 times more: the linear terms grow by $577/197 = 2.93$, the attention terms by $2.93^2 = 8.6$.

```python
def vit_params(img, P, D, L, M, K, C=3):
    n = (img // P) ** 2
    block = 4 * D + (3 * D * D + 3 * D) + (D * D + D) + (D * M + M) + (M * D + D)
    return (C * P * P * D + D) + D + (n + 1) * D + L * block + 2 * D + (D * K + K if K else 0)

def vit_flops(img, P, D, L, M, K, C=3):
    n = (img // P) ** 2; T = n + 1
    block = 2 * T * D * 3 * D + 4 * T * T * D + 2 * T * D * D + 4 * T * D * M
    return 2 * n * C * P * P * D + L * block + 2 * D * K

assert vit_params(224, 16, 768, 12, 3072, 1000) == 86_567_656
f224, f384 = vit_flops(224, 16, 768, 12, 3072, 1000), vit_flops(384, 16, 768, 12, 3072, 1000)
assert round(f224 / 1e9, 2) == 35.13 and round(f384 / 1e9, 2) == 110.97
assert abs(f384 / f224 - 3.16) < 0.01
# CLIP's ViT-B/32 image tower is ~4x cheaper than B/16 at the same resolution
assert abs(vit_flops(224, 32, 768, 12, 3072, 0) / vit_flops(224, 16, 768, 12, 3072, 0) - 0.25) < 0.01
```

## 3. Resolution, position embeddings and what attention looks at

**Fine-tuning at a higher resolution (ViT §3.2).** Fine-tuning at a higher resolution than pretraining usually helps. You keep the patch size, so the sequence gets longer, and the learned position table no longer fits: it has 196 grid rows and you need 576. ViT interpolates the table in 2-D "according to their location in the original image". Think of it as resizing a 14 × 14 image with 768 channels to 24 × 24. The `[class]` row (and any register rows) has no grid location, so you copy it unchanged. This step and the patch cut are the only places where the model is told the image is 2-D.

The mistakes are about layout: interpolating the flat 196-row table as a 1-D signal wraps rows into each other, and including the `[class]` row in the grid shifts every position. Exercise 3 uses a non-square grid so that swapping height and width fails loudly.

**Mean attention distance (ViT §4.5, Fig. 7 right, App. D.7).** To ask whether ViT uses its global attention, the paper measures, for each head, the attention-weighted average pixel distance between a query patch and the patches it attends to: the transformer's version of a receptive field. Some heads in the first layers are already global; others are local, behaving like early convolutions; and the distance grows with depth. Exercise 9 computes it. Two details matter: drop the `[class]` key and renormalize over patches (attention parked on `[class]` is not "local"), and measure between patch centers, $P\sqrt{\Delta r^2 + \Delta c^2}$.

**Worked example.** A 2 × 2 grid with $P = 16$. From any patch the distances to the four patches are 0, 16, 16 and $16\sqrt2 = 22.63$. Uniform attention gives a mean distance of $(0 + 16 + 16 + 22.63)/4 = 13.66$ px; attention only to yourself gives 0.

```python
import math, torch
P, g = 16, 2
r, c = torch.meshgrid(torch.arange(g), torch.arange(g), indexing="ij")
pos = torch.stack([r.flatten(), c.flatten()], 1).float() * P
dist = torch.cdist(pos, pos)                          # (4, 4) center-to-center distances
uniform = torch.full((4, 4), 0.25)
assert abs((uniform * dist).sum(1).mean().item() - (32 + 16 * math.sqrt(2)) / 4) < 1e-4
assert (torch.eye(4) * dist).sum().item() == 0
```

## 4. CLIP: learning from captions with a contrastive loss

**Intuition.** CLIP trains an image encoder and a text encoder so that a photo and its caption land close together in one shared space. The training game: in a batch of $N$ photos and their $N$ captions, shuffle the captions and ask each photo to find its own, and each caption to find its photo. It's a matching quiz, played 32,768 pairs at a time (CLIP §2.5). The paper chose this over predicting the caption's words because it learned 4 times faster on zero-shot ImageNet than a bag-of-words predictor, which was itself 3 times faster than a transformer captioner (§2.3, Fig. 2). Predicting *which* caption is easier than predicting *the exact words*.

### 4.1 The symmetric InfoNCE loss

Let $x_i, y_i \in \mathbb R^d$ be the image and text embeddings of pair $i$, and $u_i = x_i/\lVert x_i\rVert$, $v_i = y_i/\lVert y_i\rVert$ their unit vectors. With a learned scale $s$ the logits are $S_{ij} = s\, u_i^\top v_j$, a cosine similarity times $s$. CLIP's loss (§2.3 and the Fig. 3 pseudocode) is the average of two cross-entropies, one over each row (image → text) and one over each column (text → image):

$$\mathcal L = \frac{1}{2N}\sum_{i=1}^N\Big[-S_{ii} + \log\sum_{j} e^{S_{ij}}\Big] + \frac{1}{2N}\sum_{j=1}^N\Big[-S_{jj} + \log\sum_{i} e^{S_{ij}}\Big].$$

The paper has no numbered equations; the loss is written as code in Figure 3. "InfoNCE" is the name from contrastive predictive coding: each row is an $N$-way classification of the positive against $N - 1$ negatives. Its minimum is 0, and at $s = 0$ every row is uniform and the loss is exactly $\log N$.

**The temperature.** $s = e^{t}$ with $t$ learned. CLIP initializes $s = 1/0.07 = 14.3$ and clips it at 100 (§2.5); open_clip stores $t$ and clamps it to $\ln 100 = 4.6052$ after each optimizer step. Why learn it? Cosines live in $[-1, 1]$, so without a scale the softmax can never be confident: the best possible row probability with $N$ entries at scale 1 is $e/(e + (N-1)e^{-1})$, under 0.03% for $N = 32{,}768$. Why clip it? A huge scale makes the softmax a hard max, gradients vanish for all but the top negative, and training becomes unstable.

**Worked example.** Two pairs, $x_1 = (1, 0)$, $x_2 = (0, 1)$, $y_1 = (1, 1)$, $y_2 = (0, 1)$, scale 1. Then $u = x$, $v_1 = (0.7071, 0.7071)$, $v_2 = (0, 1)$, and

$$S = \begin{pmatrix} 0.7071 & 0 \\ 0.7071 & 1\end{pmatrix}.$$

Rows: $\log(1 + e^{-0.7071}) = 0.4009$ and $\log(1 + e^{-0.2929}) = 0.5574$, mean 0.4791. Columns: column 1 has two equal entries, so $\log 2 = 0.6931$; column 2 gives $\log(1 + e^{-1}) = 0.3133$; mean 0.5032. The loss is $(0.4791 + 0.5032)/2 = 0.4912$. Notice the asymmetry: text 1 is equally close to both images, which the column loss punishes and the row loss can't see. That's why CLIP uses both directions.

```python
import math, torch, torch.nn.functional as F

def clip_loss(x, y, t, max_scale=100.0):
    s = torch.clamp(t.exp(), max=max_scale)
    S = s * F.normalize(x, dim=1) @ F.normalize(y, dim=1).T
    lab = torch.arange(len(x))
    return (F.cross_entropy(S, lab) + F.cross_entropy(S.T, lab)) / 2

x = torch.tensor([[1.0, 0.0], [0.0, 1.0]]); y = torch.tensor([[1.0, 1.0], [0.0, 1.0]])
assert abs(clip_loss(x, y, torch.tensor(0.0)).item() - 0.4912) < 1e-4
rows = (math.log(1 + math.exp(-0.70711)) + math.log(1 + math.exp(-0.29289))) / 2
cols = (math.log(2) + math.log(1 + math.exp(-1))) / 2
assert abs((rows + cols) / 2 - 0.4912) < 1e-4
# at scale -> 0 the loss is log N
assert abs(clip_loss(torch.randn(8, 4), torch.randn(8, 4), torch.tensor(-30.0)).item() - math.log(8)) < 1e-6
```

### 4.2 Why it works: a lower bound on mutual information

Minimizing InfoNCE maximizes a lower bound on the mutual information between images and texts, $I(X;Y) \ge \log N - \mathcal L_{row}$, which can never certify more than $\log N$ (10.4 nats at $N = 32{,}768$): one reason contrastive models like large batches. The negatives are the rest of the batch, so near-duplicate pairs become false negatives that get pushed apart anyway.

### 4.3 The gradient, by hand

Exercise 5 asks you to compute the gradient without autograd. It's worth doing once, because the result explains how contrastive training moves embeddings.

**Step 1: the logits.** Let $P = \mathrm{softmax}(S)$ along rows and $Q = \mathrm{softmax}(S)$ along columns ($Q_{ij} = e^{S_{ij}}/\sum_k e^{S_{kj}}$). The derivative of a mean cross-entropy over $N$ rows is (softmax − one-hot)/$N$, and each direction has weight ½, so

$$G \equiv \frac{\partial\mathcal L}{\partial S} = \frac{(P - I) + (Q - I)}{2N}.$$

Each row of $P - I$ sums to 0 and each column of $Q - I$ sums to 0: the gradient pushes the positive up exactly as hard as it pushes the negatives down, weighted by how much probability each negative steals.

**Step 2: the scale and the matmul.** $S = s\,UV^\top$ with $U, V$ the stacked unit vectors. Then $\partial\mathcal L/\partial U = s\,GV$, $\partial\mathcal L/\partial V = s\,G^\top U$, and $\partial\mathcal L/\partial s = \sum_{ij} G_{ij}(UV^\top)_{ij}$. Because $s = e^t$, $\partial\mathcal L/\partial t = s\,\partial\mathcal L/\partial s$, and it is 0 when the clip is active ($e^t > 100$), since then $s$ doesn't depend on $t$.

**Step 3: the normalization.** For $u = x/r$ with $r = \lVert x\rVert$, the Jacobian is $\partial u/\partial x = (I - uu^\top)/r$. So for each row,

$$\frac{\partial\mathcal L}{\partial x_i} = \frac{1}{\lVert x_i\rVert}\big(I - u_iu_i^\top\big)\frac{\partial\mathcal L}{\partial u_i}.$$

This removes the component along $u_i$: the gradient is **tangent to the sphere**, $x_i^\top\nabla_{x_i}\mathcal L = 0$. The loss can only rotate an embedding, never grow it, and the step is scaled by $1/\lVert x_i\rVert$, so embeddings with large norms learn slowly. That's one reason encoders end with a LayerNorm before the projection.

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
N, d = 6, 5
x = torch.randn(N, d, dtype=torch.float64, requires_grad=True)
y = torch.randn(N, d, dtype=torch.float64, requires_grad=True)
t = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
u, v, s = F.normalize(x, dim=1), F.normalize(y, dim=1), t.exp()
S = s * u @ v.T
lab = torch.arange(N)
loss = (F.cross_entropy(S, lab) + F.cross_entropy(S.T, lab)) / 2
loss.backward()

with torch.no_grad():
    I = torch.eye(N, dtype=torch.float64)
    G = (S.softmax(1) - I + S.softmax(0) - I) / (2 * N)
    gU, gV = s * G @ v, s * G.T @ u
    gt = s * (G * (u @ v.T)).sum()
    proj = lambda g, z, w: (g - (g * w).sum(1, keepdim=True) * w) / z.norm(dim=1, keepdim=True)
    gx, gy = proj(gU, x, u), proj(gV, y, v)
assert torch.allclose(gx, x.grad) and torch.allclose(gy, y.grad) and torch.allclose(gt, t.grad)
assert torch.allclose((gx * x).sum(1), torch.zeros(N, dtype=torch.float64), atol=1e-12)   # tangent
assert torch.allclose((S.softmax(1) - I).sum(1), torch.zeros(N, dtype=torch.float64))
```

### 4.4 Zero-shot classification

Once text and images share a space, any list of class names becomes a classifier. Embed a prompt per class ("a photo of a {}."), normalize, and stack the $K$ vectors into $W \in \mathbb R^{K\times d}$. For a normalized image embedding $u$, the class probabilities are $\mathrm{softmax}(s\,Wu)$. CLIP §3.1.2 points out that this is exactly multinomial logistic regression with L2-normalized inputs and weights, no bias and temperature $1/s$, where the text encoder *generates* the weights from language. No training images of these classes are needed.

**Prompts matter (§3.1.4).** A bare class name is ambiguous ("boxer": a dog or an athlete? "crane": a bird or a machine?) and unlike training captions, which are sentences. "A photo of a {label}." adds 1.3% on ImageNet; task-specific context ("a photo of a {label}, a type of pet.") helps more; and averaging 80 prompts adds another 3.5%, almost 5% in total. The ensemble is built in **embedding space**: normalize each prompt's embedding, average, and renormalize. Averaging before normalizing lets the prompt with the largest norm dominate; averaging probabilities instead would cost $T$ times more at inference, whereas the averaged weight matrix is computed once and cached.

**Worked example.** One class, two templates with embeddings $(10, 0)$ and $(0, 1)$. Normalized first: $(1,0)$ and $(0,1)$, average $(0.5, 0.5)$, renormalized $(0.7071, 0.7071)$: both prompts count equally. Averaged raw: $(5, 0.5)$, direction $(0.995, 0.0995)$: the first prompt wins by its norm alone.

```python
import torch, torch.nn.functional as F
E = torch.tensor([[[10.0, 0.0], [0.0, 1.0]]])                  # (K=1, T=2, D=2)
w = F.normalize(F.normalize(E, dim=-1).mean(1), dim=-1)
assert torch.allclose(w, torch.tensor([[0.70711, 0.70711]]), atol=1e-5)
w_bad = F.normalize(E.mean(1), dim=-1)
assert w_bad[0, 0] > 0.99                                      # dominated by the big-norm prompt
```

**What the numbers look like.** CLIP ViT-B/32 reaches 87.0% mean per-class accuracy zero-shot on Oxford-IIIT Pets (Table 11) and 90.0% with a logistic-regression probe on its frozen features (Table 10), and 63.2% zero-shot on ImageNet. Your build's Part A reproduces the Pets pair.

## 5. SigLIP: a sigmoid instead of a softmax

**Intuition.** CLIP's softmax makes every pair compete with the whole batch: to normalize a row you need every text in it. SigLIP (Zhai et al. 2023) asks a simpler question of each pair separately: "do these two belong together, yes or no?" It turns the matching quiz into $N^2$ independent binary questions, like grading true/false questions instead of ranking the whole class.

### 5.1 The loss and its bias

With $x_i, y_j$ L2-normalized, temperature $t = e^{t'}$, bias $b$ and labels $z_{ij} = 1$ if $i = j$ and $-1$ otherwise (SigLIP §3.2; the paper's equations are unnumbered):

$$\mathcal L = -\frac{1}{N}\sum_{i=1}^N\sum_{j=1}^N \log\sigma\big(z_{ij}(t\,x_i\cdot y_j + b)\big).$$

Note the $\frac1N$: it's a sum over $N^2$ pairs divided by $N$, which keeps the loss per image on the scale of CLIP's. With $\ell_{ij} = t\,x_i\cdot y_j + b$, the derivative is pleasantly simple: $\partial\mathcal L/\partial\ell_{ij} = (\sigma(\ell_{ij}) - \mathbb 1[i = j])/N$. Each pair is a logistic regression with its own residual. Compute $-\log\sigma(m)$ as `softplus(-m)` or `-F.logsigmoid(m)`: `torch.log(torch.sigmoid(m))` returns `-inf` once $m < -104$ in float32.

**Why $b = -10$.** Only $N$ of the $N^2$ pairs are positives. At initialization the embeddings are unrelated, all cosines are near 0, and with $b = 0$ every logit is near 0 and every $\sigma$ is 0.5. Then $\partial\mathcal L/\partial b \approx (N^2\cdot 0.5 - N)/N \approx N/2$: the first steps spend themselves shoving every logit down to fix the imbalance. The paper initializes $t' = \log 10$ and $b = -10$ so that training "starts roughly close to the prior" (§3.2). The prior log-odds of a random pair being positive are $\log\frac{1}{N-1}$, about $-10.4$ for $N = 32{,}768$. At this initialization the negatives already have almost zero loss and the loss is about 10 per image, all of it from the positives.

**Worked example.** The two pairs of §4.1 with $t = 10$, $b = -10$. The logits are $10S - 10 = \begin{pmatrix}-2.929 & -10\\ -2.929 & 0\end{pmatrix}$. Positives: $\mathrm{softplus}(2.929) = 2.982$ and $\mathrm{softplus}(0) = 0.693$. Negatives: $\mathrm{softplus}(-10) = 0.0000454$ and $\mathrm{softplus}(-2.929) = 0.052$. Sum 3.727; divided by $N = 2$, **1.863**.

```python
import math, torch, torch.nn.functional as F

def siglip_loss(x, y, log_t, b):
    logits = log_t.exp() * F.normalize(x, dim=1) @ F.normalize(y, dim=1).T + b
    z = 2 * torch.eye(len(x)) - 1
    return -F.logsigmoid(z * logits).sum() / len(x)

x = torch.tensor([[1.0, 0.0], [0.0, 1.0]]); y = torch.tensor([[1.0, 1.0], [0.0, 1.0]])
L = siglip_loss(x, y, torch.tensor(math.log(10)), torch.tensor(-10.0))
sp = lambda m: math.log1p(math.exp(m))
assert abs(L.item() - (sp(2.9289) + sp(0) + sp(-10) + sp(-2.9289)) / 2) < 1e-4 and abs(L.item() - 1.863) < 1e-3
torch.manual_seed(0)
L0 = siglip_loss(torch.randn(512, 64), torch.randn(512, 64), torch.tensor(math.log(10)), torch.tensor(-10.0))
assert abs(L0.item() - 10.0) < 0.1                     # at init: ~10 per image, from the positives
assert torch.isfinite(-F.logsigmoid(torch.tensor(-1e4)))    # stable where log(sigmoid) is -inf
assert torch.isinf(torch.log(torch.sigmoid(torch.tensor(-1e4))))
```

### 5.2 Why the sigmoid chunks and the softmax doesn't

Suppose $D$ devices each hold $b = N/D$ images and their $b$ texts. For CLIP, image $i$'s loss term needs $\log\sum_j e^{S_{ij}}$ over **all** $N$ texts, so every device must all-gather all $N$ text embeddings and hold a $b\times N$ block of logits (plus its softmax and gradient). A naive implementation builds the full $N\times N$ matrix on every device.

SigLIP's loss is a plain sum of independent terms, so the sum can be accumulated block by block (§3.3, Fig. 1). Step 0: each device scores its own images against its own texts, a $b\times b$ block that holds the $b$ positives. Then, $D - 1$ times, each device passes its current text chunk to its neighbour and scores its images against the chunk it receives: all negatives. After $D$ steps every block has been visited once. The communication volume equals an all-gather, but peak memory per device is one $b\times b$ block and two text chunks, independent of $N$. Autograd handles the backward because each received chunk is a function of another device's parameters; open_clip wraps the exchange in an `autograd.Function` so gradients travel back around the ring.

**Worked example.** A batch of $N = 2^{20} = 1{,}048{,}576$ (SigLIP §4 pushes the batch to about one million) on $D = 1{,}024$ devices, so $b = 1{,}024$. CLIP's local block is $b\times N$: $1{,}024\cdot1{,}048{,}576\cdot 4$ bytes = 4 GiB of float32 logits per device, before the softmax and its gradient. SigLIP's block is $1{,}024^2\cdot 4$ bytes = 4 MiB, a thousand times less.

```python
import math, torch, torch.nn.functional as F
torch.manual_seed(0)
N, D_dev, d = 12, 4, 8
x, y = torch.randn(N, d), torch.randn(N, d)
log_t, b = torch.tensor(math.log(10)), torch.tensor(-10.0)
xn, yn = F.normalize(x, dim=1), F.normalize(y, dim=1)
full = -F.logsigmoid((2 * torch.eye(N) - 1) * (log_t.exp() * xn @ yn.T + b)).sum() / N
bs = N // D_dev
total = 0.0
for dev in range(D_dev):
    imgs = xn[dev * bs:(dev + 1) * bs]
    for k in range(D_dev):                                  # step k: texts of device (dev + k) % D
        src = (dev + k) % D_dev
        logits = log_t.exp() * imgs @ yn[src * bs:(src + 1) * bs].T + b   # a (bs, bs) block
        z = (2 * torch.eye(bs) - 1) if k == 0 else -torch.ones(bs, bs)
        total = total + (-F.logsigmoid(z * logits)).sum()
assert torch.allclose(total / N, full, atol=1e-5)
assert 1024 * 2**20 * 4 == 4 * 2**30 and 1024 * 1024 * 4 == 4 * 2**20      # 4 GiB vs 4 MiB
```

**What it buys.** SigLIP trains a SigLiT model (frozen image tower, trained text tower) to 84.5% zero-shot ImageNet on four TPU-v4 chips in two days (§4.4), and finds the sigmoid clearly better than the softmax at small batches, with both saturating around 32k. SigLIP towers became the default encoders of open VLMs such as PaliGemma, which the Umar Jamil video codes.

## 6. Vision-language models: splicing image tokens into a language model

**Intuition.** A language model only reads token embeddings. LLaVA's trick (Liu et al. 2023, §4.1) is to translate the image into "words" the LM can read: run a frozen CLIP vision encoder, take its grid of patch features $Z_v = g(X_v)$, and map each feature into the LM's embedding space with a learned projection, $H_v = W\cdot Z_v$ (eq. 1). The projected patches are then pasted into the prompt where an `<image>` placeholder stood. It's like dubbing a foreign film: the vision encoder already understands the scene; the projector is the interpreter who renders it in the LM's language.

```
input_ids:   [ Caption: ][<image>][ a  dog  on  a  couch ][EOS][pad][pad]
                           │
image ─ CLIP ViT ─ Z_v (M, d_v) ─ projector ─ H_v (M, d_lm)
                           ▼
inputs_embeds: [e(Caption:)][h_1 … h_M][e(a) e(dog) … ][e(EOS)][0][0]
labels:        [   -100    ][-100 …-100][ a  dog …     ][ EOS  ][-100][-100]
```

**The training objective (eq. 3).** The model maximizes $p(X_a\mid X_v, X_{instruct}) = \prod_i p_\theta(x_i\mid X_v, X_{instruct,<i}, X_{a,<i})$: only the answer (or caption) tokens are predicted. In code that means a labels tensor equal to the token ids on the answer and its EOS, and `-100` (PyTorch's `ignore_index`) on the image positions, the prompt and the padding. Hugging Face causal LMs shift inside the loss (position $k$'s logits predict label $k+1$), so you pass unshifted labels; shifting them yourself as well is an off-by-one that still trains, just worse.

**Shapes and lengths.** A row with real length $\ell_b$ and $n_b$ placeholders, each replaced by $M$ image tokens, grows to $\ell_b + n_b(M - 1)$, and the batch is right-padded to the longest row, so you build each row and pad (Exercise 10). Image features arrive one block per placeholder in reading order, and the attention mask must be 1 on image positions, or the LM won't look at them.

**Worked example.** Row: `[Caption:, <image>, a, dog, EOS]` (5 tokens) with $M = 49$ (CLIP ViT-B/32 at 224 px, a 7 × 7 grid). New length $5 + 48 = 53$. Labels: 1 (prompt) + 49 (image) = 50 positions are `-100`, then 3 supervised positions (`a`, `dog`, `EOS`). LLaVA-1.5 uses CLIP ViT-L/14 at 336 px, a 24 × 24 grid, so $M = 576$, and an image costs more context than most questions.

**The projector.** LLaVA used one linear layer; LLaVA-1.5 found a two-layer MLP (Linear, GELU, Linear) better. For your build's CLIP B/32 ($d_v = 768$) and SmolLM2-135M ($d_{lm} = 576$) it has $768\cdot576 + 576 + 576\cdot576 + 576 = 775{,}296$ parameters. LLaVA-1.5 (and your starter) also takes features from the **penultimate** layer and drops the `[class]` token: the last layer is shaped by the contrastive objective toward one global summary, while the layer before keeps more local detail.

```python
import torch
from torch import nn
proj = nn.Sequential(nn.Linear(768, 576), nn.GELU(), nn.Linear(576, 576))
assert sum(p.numel() for p in proj.parameters()) == 775_296

IMG, EOS, M = 99, 0, 49
row = [5, IMG, 7, 8, EOS]                    # Caption:, <image>, a, dog, EOS
loss_mask = [False, False, True, True, True]
labels = []
for tok, m in zip(row, loss_mask):
    labels += [-100] * M if tok == IMG else [tok if m else -100]
assert len(labels) == len(row) + (M - 1) == 53
assert labels.count(-100) == 50 and labels[-3:] == [7, 8, EOS]
```

**Training stages (LLaVA §4.2).** Stage 1, feature alignment: freeze the vision encoder and the LM, train only $W$ on 595K CC3M image-caption pairs (one epoch, learning rate 2e-3, batch 128). Stage 2: keep the vision encoder frozen and fine-tune $W$ and the LM on 158K GPT-4-generated instruction conversations (three epochs, 2e-5). Your build is stage 1 at toy scale: a frozen SmolLM2-135M learns to caption COCO images through a 775K-parameter projector. The test that it works is not the captions' prose but whether the matched image lowers the caption loss compared with a shuffled one, and whether that loss difference can pick the right image out of ten.

## 7. Common mistakes (what the drills train)

- **Wrong patch flattening order.** Flattening patches in $(P, P, C)$ order works with your own `nn.Linear` but breaks when you load a pretrained conv weight. Test against `nn.Conv2d` (Exercise 1).
- **Normalizing the wrong axis.** `F.normalize(emb, dim=0)` normalizes each feature across the batch. The loss still falls. Exercise 4 has a test for exactly this.
- **Clipping the temperature with no gradient path, or forgetting it.** An unclipped scale drifts up and the loss spikes.
- **`log(sigmoid(x))`** returns `-inf` for large negative logits; use `logsigmoid`.
- **Class ids that don't match the dataset's order** (debug drill D1). Sorting breed names with `sorted()` puts every capitalized cat breed before every lowercase dog breed, and zero-shot accuracy collapses to about 11% while retrieval looks perfect. The fix is the dataset's own (case-insensitive) order, or better, names built from (id, label) pairs.
- **Padding masked by token id when pad equals EOS** (debug drill D2). With `pad_token = eos_token` (the default in many tutorials), `labels[ids == pad_id] = -100` also deletes every real EOS from the loss, and the model never learns to stop. Mask padding by position, with the attention mask.
- **Image positions in the loss, or a zero attention mask on them.** The first trains the LM to predict image features as tokens; the second hides the image from the LM.
- **Double shifting the labels** before a Hugging Face causal LM, which shifts them again.

## 8. How this is used in practice in 2026

The parts you build this week are the parts every open VLM still has: a ViT-style encoder, usually SigLIP-trained or a descendant, a small projector, and a decoder LM that reads the spliced tokens. What has moved since LLaVA is mostly around the edges, and the 🆕 section of the README dates each item.

- **Native resolution.** Encoders now take images at their own aspect ratio, and neighbouring patches are merged into one LM token. LFM3 (Nov 2026) gives one token per 32 × 32 block, 64 to 16,384 per image: position interpolation (§3) taken to its conclusion.
- **Cheaper encoders.** LFM3's encoder swaps most attention layers for gated 2-D convolutions, bringing back the inductive bias ViT dropped.
- **Encoder-free VLMs** feed raw patches to the LM through a linear layer (ViT's eq. 1 with the LM as the transformer). A November 2026 study finds a pretrained encoder mainly adds *layout* information, above all reading text.
- **Contrastive towers** such as Clipstral target long, multilingual captions and video; SigMI reads the optimal SigLIP logit as pointwise mutual information up to a correction for the sampling class prior; compare the prior log-odds $\log\frac1{N-1}$ behind the bias initialization in §5.1.
- **Token pruning** in serving breaks SigLIP 2 unless the high-norm "sink" tokens it forms on patches are kept, the phenomenon register tokens address.

## 9. Answers

<details><summary>Answers: gate questions, code reading and the system-design outline (try first)</summary>

### Gate answers

<a id="gate-answers"></a>

1. **ViT-B/16 at 224 and 384 px.** $N = 196$ patches of 768 values, $T = 197$ tokens; 86.6M parameters; 35.1 GFLOPs (17.6 GMACs) per image at 224 px. At 384 px, $T = 577$: the linear terms grow by 2.93× and the attention terms by 8.6×, 111.0 GFLOPs in all (3.16×). The parameter count barely changes (only the position table), which is why "same model, higher resolution" is a compute decision, not a memory one.
2. **CLIP's loss and gradient.** $\mathcal L = \frac12[\mathrm{CE}_{rows}(S) + \mathrm{CE}_{cols}(S)]$ with $S = s\,UV^\top$. $\partial\mathcal L/\partial S = (P - I + Q - I)/(2N)$ with row-softmax $P$ and column-softmax $Q$; then $s\,GV$ and $s\,G^\top U$ for the unit vectors, and the normalization Jacobian $(I - uu^\top)/\lVert x\rVert$. The projection removes the radial component, so the gradient is orthogonal to $x$: the loss only depends on directions.
3. **Why SigLIP doesn't need the full matrix, and why $b = -10$.** Its loss is a sum of independent per-pair terms with no normalizer, so devices can accumulate it over $b\times b$ blocks while passing text chunks around a ring; CLIP's row normalizer needs all $N$ texts at once. $b = -10$ starts every logit near the prior log-odds $\log\frac1{N-1}\approx-10.4$ (for 32k), so the $N^2 - N$ negatives don't produce huge initial gradients.
4. **Zero-shot from prompts.** Embed each template per class, normalize each, average, renormalize; classify by $\mathrm{softmax}(s\,W u)$ with CLIP's learned scale (about 100 at the end of training). Averaging normalized vectors stops one prompt's norm from dominating, and averaging in embedding space costs one matrix at inference instead of $T$.
5. **Labels in a LLaVA batch.** Image positions: `-100`. Prompt: `-100`. Caption tokens and the final real EOS: their ids. Padding: `-100`. Mask padding by position (attention mask), because when the pad id equals the EOS id, masking by id also removes every real EOS and the model never learns to stop.
6. **Inductive bias and attention distance.** ViT assumes almost nothing about 2-D structure, so it must learn locality from data: it trails ResNets when pretrained on ImageNet-1k and beats them from ImageNet-21k and JFT-300M upward (§4.3). Mean attention distance shows it does learn both: some early heads are local like convolutions, some are global from layer 1, and all grow wider with depth.

### Code-reading answers

<a id="code-reading-answers"></a>

The file is `src/open_clip/loss.py` at commit `24e9429471da1ceb45352c6ffd1596d8deb23dd7`.

1. **`labels + num_logits * self.rank` (line 85).** With `local_loss=True`, rank $r$ computes only its own $b$ rows against all $N$ gathered texts, a $b\times N$ block. Its positives are at columns $rb + i$, not $i$, so the targets are offset by $b\cdot r$. With `local_loss=False` every rank computes the full $N\times N$ matrix and the targets are `arange(N)`.
2. **`gathered_image_features[rank] = image_features` (line 51).** `dist.all_gather` returns tensors with no autograd history. Putting the local tensor back gives a gradient path to this rank's own embeddings. With `local_loss=False` every rank computes the whole loss, so that path already carries every term that involves its embeddings, and the gradient is exact. With `local_loss=True` it would miss the terms computed on other ranks, which is why the gathered-with-grad path (`_all_gather_with_grad`, line 25) exists for that setting.
3. **`ClipLoss.forward` (lines 123–147) against your `clip_loss`.** Lines 141–144 are your symmetric average of two cross-entropies. The scale arrives already exponentiated: the model calls `self.logit_scale.exp()` (`model.py` line 514 at the same commit), and the clip at 100 isn't in the loss at all. The training loop clamps the stored parameter to $\ln 100 = 4.6052$ after the optimizer step (`open_clip_train/train.py` line 178). Your exercise clips in the forward with `min`, which gives a zero gradient once clipped; clamping the parameter instead keeps the gradient but undoes any step past the bound. Both keep the logits at or below 100.
4. **`SigLipLoss._loss` (lines 429–446).** `get_ground_truth` (line 417) builds $z = 2I - 1$, or all $-1$ with `negative_only`. Line 445 is your `siglip_loss`: `-logsigmoid(z * logits).sum() / B`, a sum over pairs divided by the local batch, the paper's $\frac1{|B|}$. Line 438 casts the logits to float32 first, because summing $B\times N$ positive terms in fp16 or bf16 can overflow or lose precision even when each term is fine.
5. **`_loss_chunk` (line 485) and `forward` (line 494).** `forward` is your Exercise 7: the local $b\times b$ block with positives, then one negative-only block per text chunk received from neighbouring ranks (`bidir` sends both ways to halve the steps, `shift` goes one way round the ring). `_chunked_loss` chunks a second time *inside* one device, over its images, and checkpoints each chunk so its logits are recomputed in backward instead of stored. `logits.diagonal(offset=start).neg_()` flips the sign of the positives inside a chunk that starts at row `start`, because $-\log\sigma(\ell) = \mathrm{softplus}(-\ell)$ for positives and $\mathrm{softplus}(\ell)$ for negatives.

### System design outline

<a id="system-design-outline"></a>

**Prompt:** multimodal product search for a marketplace with 200M product images. Shoppers type a query or upload a photo; p95 latency under 150 ms; new listings searchable within an hour; a "what is this?" answer for uploaded photos.

- **Requirements.** Text→image and image→image retrieval, top-50 candidates for a downstream ranker; multilingual queries; freshness under 1 h; 10k QPS peak; a VLM answer for photo questions where latency can be about 2 s.
- **Data.** Catalog images with titles, attributes and categories as captions; query logs with clicks and purchases as weak positives (and position-debiased); deduplicate near-identical listings so they don't become false negatives; hold out by seller and time, not at random.
- **Model.** A dual encoder (SigLIP-style) initialized from an open checkpoint and fine-tuned on (query, clicked image) and (title, image) pairs. Sigmoid loss, so large batches fit and duplicates in a batch are less harmful. A small VLM (SigLIP encoder, MLP projector, 1–3B LM) for photo questions, LLaVA-style two-stage training.
- **Training.** Stage 1 contrastive fine-tune with hard negatives mined from the same category; prompt templates for attribute text; stage 2 instruction tuning of the VLM on catalog Q&A with labels masked to the answers.
- **Evaluation.** Offline recall@k and nDCG on held-out click logs, zero-shot category accuracy as a sanity check, per-language and per-category slices; online A/B on purchase rate. For the VLM: exact-match on attribute questions, and a judge with human audit for open answers.
- **Serving.** Precompute and store normalized image embeddings (200M × 512 × 1 byte with int8 quantization ≈ 100 GB) in an ANN index (IVF-PQ or HNSW), sharded; the text tower runs per query on GPU or CPU (a few ms); new listings embedded by a streaming job within minutes. Cache frequent queries. The VLM runs on a separate GPU pool with a capped visual-token budget per image.
- **Cost.** Embedding 200M images once with a B/16 tower is about $200\text{M}\times 35$ GFLOPs ≈ 7 EFLOPs, hours on a few GPUs; the index memory and the VLM pool dominate the steady-state cost.
- **Risks.** Embedding drift when the encoder is retrained (re-embed everything, or train a compatible query encoder); spurious text in images (prices, watermarks) steering retrieval; bias across product lines and languages; counterfeit or unsafe listings surfaced by visual similarity; VLM hallucinated attributes, so ground answers in catalog fields.

</details>
