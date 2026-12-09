"""Week 5 exercises: training nets well, CNNs. REFERENCE SOLUTIONS.

Implement each function, then grade yourself:

    pytest weeks/w05 -q                 # all tests (exercises + debug drills)
    pytest weeks/w05 -k im2col          # one exercise
    python check.py weeks/w05           # the gate

Rules: NumPy and PyTorch only. Exercises 7 and 10 are NumPy (float64) so that
you build the convolution yourself; the others take and return torch tensors.
Never call the library function an exercise asks you to implement (F.conv2d in
7, F.conv_transpose2d in 10, F.cross_entropy in 2, torch.optim in 6): the tests
use those as the reference. The exercises get harder as the numbers go up.
Lecture notes: weeks/w05/notes.md. Paper guides: papers/resnet.md,
papers/batchnorm.md, papers/adam-adamw.md.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _pair(v) -> tuple[int, int]:
    return (v, v) if isinstance(v, int) else (int(v[0]), int(v[1]))


# ---------------------------------------------------------------------------
# Exercise 1: conv arithmetic and the receptive field
# ---------------------------------------------------------------------------
def receptive_field(layers: Sequence[tuple[int, int, int, int]], in_size: int) -> tuple[int, int, int]:
    """Output size, receptive field and jump after a stack of conv/pool layers.

    Every layer is square and given as (kernel, stride, padding, dilation).
    Pooling layers count too (a 2x2 max-pool is (2, 2, 0, 1)).

    Args:
        layers: the stack, first layer first. May be empty.
        in_size: input height (= width), an int >= 1.
    Returns:
        (out_size, rf, jump):
          out_size: spatial size after the last layer,
              floor((n + 2p - d(k - 1) - 1) / s) + 1 per layer (PyTorch's rule).
          rf: receptive field of one output unit, in input pixels:
              rf_l = rf_{l-1} + d(k - 1) * jump_{l-1}, with rf_0 = 1.
          jump: distance in input pixels between adjacent output units:
              jump_l = jump_{l-1} * s, with jump_0 = 1.
    Raises:
        ValueError if any layer's output size would be < 1.
    Notes: notes.md §2 (worked example: three 3x3 convs see 7x7).
    """
    n, rf, jump = in_size, 1, 1
    for k, s, p, d in layers:
        k_eff = d * (k - 1) + 1                      # a dilated kernel covers d(k-1)+1 pixels
        n = (n + 2 * p - k_eff) // s + 1
        if n < 1:
            raise ValueError(f"layer {(k, s, p, d)} leaves an output of size {n} < 1")
        rf += (k_eff - 1) * jump                     # each new tap reaches 'jump' input pixels further
        jump *= s                                    # strides compound multiplicatively
    return n, rf, jump


# ---------------------------------------------------------------------------
# Exercise 2: cross-entropy with label smoothing, stable
# ---------------------------------------------------------------------------
def label_smoothing_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor, smoothing: float = 0.0
) -> torch.Tensor:
    """Mean cross-entropy against label-smoothed targets (Szegedy et al. 2016, §7).

    The target distribution for a sample of class y is
        q = (1 - smoothing) * onehot(y) + smoothing / K        (K = number of classes),
    i.e. the smoothing mass is spread over ALL K classes, PyTorch's convention.
    Loss = mean over the batch of  -sum_k q_k log softmax(logits)_k.

    Args:
        logits: (N, K) float tensor (float32 or float64), any magnitude (|z| up to 1e4).
        targets: (N,) int64 class indices in [0, K).
        smoothing: in [0, 1).
    Returns:
        0-dim tensor, same dtype as logits, differentiable w.r.t. logits.
        Its gradient w.r.t. logits is (softmax(logits) - q) / N.
    Constraints: no F.cross_entropy, F.log_softmax or nn.CrossEntropyLoss (they are the
    reference). Use torch.logsumexp for stability.
    Notes: notes.md §9.1.
    """
    n, k = logits.shape
    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)   # stable log-softmax
    nll = -log_probs.gather(1, targets[:, None]).squeeze(1)            # -log p_y
    uniform = -log_probs.mean(dim=1)                                   # -(1/K) sum_k log p_k
    return ((1.0 - smoothing) * nll + smoothing * uniform).mean()


# ---------------------------------------------------------------------------
# Exercise 3: linear warmup + cosine decay
# ---------------------------------------------------------------------------
def warmup_cosine_lr(step, total_steps: int, peak_lr: float, warmup_steps: int, final_lr: float = 0.0):
    """Learning rate used by optimizer step `step` (0-indexed) of a warmup + cosine schedule.

        step <  warmup_steps:  lr = peak_lr * (step + 1) / warmup_steps        (linear warmup)
        step >= warmup_steps:  progress = (step - warmup_steps) / (total_steps - 1 - warmup_steps)
                               lr = final_lr + (peak_lr - final_lr) * (1 + cos(pi * progress)) / 2

    So the first step already has a nonzero LR, step warmup_steps runs at peak_lr, and
    the last step (total_steps - 1) runs at exactly final_lr.

    Args:
        step: an int, or an integer np.ndarray of steps (vectorized; no Python loop).
        total_steps: number of optimizer steps in the run.
        peak_lr, final_lr: floats with final_lr <= peak_lr.
        warmup_steps: int with 0 <= warmup_steps <= total_steps - 2.
    Returns:
        a float for an int step, or a float64 np.ndarray of the same shape.
    Raises:
        ValueError if any step is outside [0, total_steps).
    Notes: notes.md §8. Debug drill D2 is this schedule wired up wrong.
    """
    s = np.asarray(step)
    if np.any(s < 0) or np.any(s >= total_steps):
        raise ValueError(f"step must be in [0, {total_steps})")
    s = s.astype(np.float64)
    warm = peak_lr * (s + 1.0) / max(warmup_steps, 1)
    progress = np.clip((s - warmup_steps) / (total_steps - 1 - warmup_steps), 0.0, 1.0)
    cosine = final_lr + (peak_lr - final_lr) * 0.5 * (1.0 + np.cos(np.pi * progress))
    lr = np.where(s < warmup_steps, warm, cosine)
    return float(lr) if lr.ndim == 0 else lr


# ---------------------------------------------------------------------------
# Exercise 4: fold an inference-mode BatchNorm into the preceding conv/linear layer
# ---------------------------------------------------------------------------
def fold_batchnorm(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    gamma: torch.Tensor | None,
    beta: torch.Tensor | None,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold y = BN(conv(x)) at inference into a single conv with new weight and bias.

    At inference BN is the per-channel affine map (Ioffe & Szegedy 2015, Alg. 2, line 11)
        BN(z) = gamma * (z - mean) / sqrt(var + eps) + beta,
    so with s = gamma / sqrt(var + eps):  W' = s * W (per output channel),  b' = s * (b - mean) + beta.

    Args:
        weight: (C_out, C_in, kh, kw) conv weight or (C_out, C_in) linear weight.
        bias: (C_out,) or None (treat as zeros).
        gamma, beta: (C_out,) BN affine parameters, or None for a BN with affine=False
            (treat as ones and zeros).
        running_mean, running_var: (C_out,) BN running statistics.
        eps: BN epsilon.
    Returns:
        (weight_folded, bias_folded) with the shapes of weight and (C_out,), same dtype.
        Inputs must not be modified.
    Notes: notes.md §5.3; Karpathy's makemore Part 3, exercise E02.
    """
    if gamma is None:
        gamma = torch.ones_like(running_var)
    if beta is None:
        beta = torch.zeros_like(running_mean)
    if bias is None:
        bias = torch.zeros_like(running_mean)
    scale = gamma / torch.sqrt(running_var + eps)                      # (C_out,)
    w = weight * scale.reshape(-1, *([1] * (weight.dim() - 1)))         # scale each output channel
    b = (bias - running_mean) * scale + beta
    return w, b


# ---------------------------------------------------------------------------
# Exercise 5: batched random-translate (reflect padding) + horizontal flip
# ---------------------------------------------------------------------------
def _reflect(idx: torch.Tensor, size: int) -> torch.Tensor:
    """Map indices in [-(size-1), 2(size-1)] into [0, size) by reflection without edge repeat."""
    idx = idx.abs()                                                    # -i -> i
    return torch.where(idx > size - 1, 2 * (size - 1) - idx, idx)      # size-1+j -> size-1-j


def crop_flip(images: torch.Tensor, shifts: torch.Tensor, flips: torch.Tensor, pad: int) -> torch.Tensor:
    """Translate each image by its own (dy, dx) with reflect padding, then flip some left-right.

    Equivalent, image by image, to
        padded = F.pad(images[i:i+1], (pad, pad, pad, pad), mode="reflect")
        out[i] = padded[0, :, pad+dy : pad+dy+H, pad+dx : pad+dx+W]
        if flips[i]: out[i] = out[i].flip(-1)
    i.e. airbench's batch_crop on reflect-padded images followed by batch_flip_lr.

    Args:
        images: (N, C, H, W) tensor of any dtype (float or uint8), H, W > pad.
        shifts: (N, 2) int64, columns (dy, dx), every entry in [-pad, pad].
        flips: (N,) bool, True = mirror left-right (the last axis).
        pad: int >= 0.
    Returns:
        (N, C, H, W) tensor, same dtype and device as images.
    Raises:
        ValueError if any |shift| > pad.
    Constraints: no Python loop over the batch (build index tensors and gather).
    Notes: notes.md §9.3.
    """
    n, c, h, w = images.shape
    if shifts.numel() and int(shifts.abs().max()) > pad:
        raise ValueError(f"shifts must be within [-{pad}, {pad}]")
    dev = images.device
    rows = _reflect(torch.arange(h, device=dev)[None, :] + shifts[:, :1], h)   # (N, H) source rows
    cols = _reflect(torch.arange(w, device=dev)[None, :] + shifts[:, 1:], w)   # (N, W) source cols
    cols = torch.where(flips[:, None], cols.flip(-1), cols)                   # mirror = read columns backwards
    batch = torch.arange(n, device=dev)[:, None, None]
    out = images.permute(0, 2, 3, 1)[batch, rows[:, :, None], cols[:, None, :]]  # (N, H, W, C) gather
    return out.permute(0, 3, 1, 2)                                     # (N, C, H, W), channels-last memory


# ---------------------------------------------------------------------------
# Exercise 6: AdamW (decoupled weight decay) and Adam + L2, from scratch
# ---------------------------------------------------------------------------
class AdamW:
    """Adam with decoupled weight decay (Loshchilov & Hutter 2019, Alg. 2), PyTorch's convention.

    For each parameter p with gradient g at step t = 1, 2, ...:
        decoupled=True  (AdamW):      p <- p - lr * weight_decay * p      (before the Adam step)
        decoupled=False (Adam + L2):  g <- g + weight_decay * p
        m <- b1 m + (1 - b1) g ;   v <- b2 v + (1 - b2) g^2
        m_hat = m / (1 - b1^t) ;   v_hat = v / (1 - b2^t)                 (bias correction)
        p <- p - lr * m_hat / (sqrt(v_hat) + eps)

    This matches torch.optim.AdamW (decoupled=True) and torch.optim.Adam(weight_decay=...)
    (decoupled=False). Note PyTorch multiplies the decay by lr = alpha * eta_t, so the paper's
    per-step decay eta_t * lambda is lr * weight_decay here: weight_decay = lambda / alpha
    (papers/adam-adamw.md).

    Args:
        params: iterable of tensors with requires_grad=True.
        lr, betas, eps, weight_decay: as above. `self.lr` may be changed between steps
            (that is how a schedule drives it).
    Behavior: step() skips parameters whose .grad is None; zero_grad() sets every .grad
    to None. All updates are in place and under torch.no_grad().
    Constraints: do not use torch.optim. A Python loop over the parameter list is fine.
    Paper: papers/adam-adamw.md.
    """

    def __init__(self, params: Iterable[torch.Tensor], lr: float = 1e-3, betas=(0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 1e-2, decoupled: bool = True):
        self.params = list(params)
        self.lr, self.betas, self.eps = lr, betas, eps
        self.weight_decay, self.decoupled = weight_decay, decoupled
        self.state = {id(p): {"t": 0, "m": torch.zeros_like(p), "v": torch.zeros_like(p)} for p in self.params}

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self) -> None:
        b1, b2 = self.betas
        for p in self.params:
            if p.grad is None:
                continue
            st = self.state[id(p)]
            st["t"] += 1
            t, g = st["t"], p.grad
            if self.decoupled:
                p.mul_(1.0 - self.lr * self.weight_decay)              # decay the weights, not the gradient
            elif self.weight_decay:
                g = g + self.weight_decay * p                          # L2: the decay goes through Adam's scaling
            st["m"].mul_(b1).add_(g, alpha=1.0 - b1)
            st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
            m_hat = st["m"] / (1.0 - b1 ** t)                          # undo the zero-initialization bias
            v_hat = st["v"] / (1.0 - b2 ** t)
            p.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))


# ---------------------------------------------------------------------------
# Exercise 7: conv2d as im2col + one matmul (stride, padding, dilation, groups)
# ---------------------------------------------------------------------------
def conv2d_im2col(x: np.ndarray, w: np.ndarray, b: np.ndarray | None = None,
                  stride=1, padding=0, dilation=1, groups: int = 1) -> np.ndarray:
    """2-D convolution (PyTorch's cross-correlation) via im2col, in NumPy.

        out[n, o, i, j] = b[o] + sum_{c, u, v} w[o, c, u, v] * xpad[n, g*Cg + c, i*sh + u*dh, j*sw + v*dw]
    where g = o // (C_out / groups) is o's group and Cg = C_in / groups.

    Args:
        x: (N, C_in, H, W) float64.
        w: (C_out, C_in // groups, kh, kw) float64. C_in and C_out divisible by groups.
        b: (C_out,) float64 or None.
        stride, padding, dilation: int or (h, w) pair; zero padding.
    Returns:
        (N, C_out, Ho, Wo) float64 with Ho = floor((H + 2p - d(kh - 1) - 1) / s) + 1 (same for Wo).
    Constraints: no F.conv2d / torch; no Python loops over N, C or output positions.
    A loop over the kh * kw kernel offsets is allowed (or use sliding_window_view).
    Notes: notes.md §3 (im2col, groups, depthwise).
    """
    (sh, sw), (ph, pw), (dh, dw) = _pair(stride), _pair(padding), _pair(dilation)
    n, c_in, h, wd = x.shape
    c_out, cg, kh, kw = w.shape
    ho = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    wo = (wd + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
    # cols[n, c, u, v, i, j] = xp[n, c, i*sh + u*dh, j*sw + v*dw]: one strided slice per kernel offset
    cols = np.empty((n, c_in, kh, kw, ho, wo), dtype=x.dtype)
    for u in range(kh):
        for v in range(kw):
            r0, c0 = u * dh, v * dw
            cols[:, :, u, v] = xp[:, :, r0:r0 + sh * (ho - 1) + 1:sh, c0:c0 + sw * (wo - 1) + 1:sw]
    cols = cols.reshape(n, groups, cg, kh, kw, ho, wo)                 # split channels into groups
    wg = w.reshape(groups, c_out // groups, cg, kh, kw)
    out = np.einsum("ngcuvij,gocuv->ngoij", cols, wg, optimize=True)  # one matmul per group
    out = out.reshape(n, c_out, ho, wo)
    return out if b is None else out + b[None, :, None, None]


# ---------------------------------------------------------------------------
# Exercise 8: the CIFAR ResNet of He et al. (2016), section 4.2, option A shortcuts
# ---------------------------------------------------------------------------
class BasicBlock(nn.Module):
    """Two 3x3 convs with BN and a parameter-free (option A) shortcut.

        out = relu( bn2(conv2( relu(bn1(conv1(x))) )) + shortcut(x) )

    conv1: c_in -> c_out, 3x3, stride `stride`, padding 1, bias=False; conv2: c_out -> c_out,
    3x3, stride 1, padding 1, bias=False; bn1, bn2: nn.BatchNorm2d(c_out).
    shortcut (option A, paper §3.3): identity when stride == 1 and c_in == c_out; otherwise
    subsample x[:, :, ::stride, ::stride] and append (c_out - c_in) all-zero channels AFTER
    the existing ones. The shortcut has no parameters.
    Attributes conv1, bn1, conv2, bn2 must exist with those names.
    Paper: papers/resnet.md (eq. 1).
    """

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.c_in, self.c_out, self.stride = c_in, c_out, stride
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)

    def shortcut(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1 and self.c_in == self.c_out:
            return x
        x = x[:, :, ::self.stride, ::self.stride]                       # subsample like the strided conv
        return F.pad(x, (0, 0, 0, 0, 0, self.c_out - self.c_in))        # zero channels at the end

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))                           # eq. (1): y = F(x) + x, then ReLU


class ResNetCIFAR(nn.Module):
    """ResNet-(6n+2) for CIFAR-10 (He et al. 2016, §4.2): ResNet-20 for n = 3.

    stem: conv 3 -> 16, 3x3, padding 1, bias=False; BN; ReLU      (32x32 maps)
    stage 1: n BasicBlocks 16 -> 16                                 (32x32)
    stage 2: n BasicBlocks, the first 16 -> 32 with stride 2         (16x16)
    stage 3: n BasicBlocks, the first 32 -> 64 with stride 2         (8x8)
    head: global average pooling, nn.Linear(64, num_classes) (with bias)

    Register the blocks in forward order (e.g. three nn.Sequential stages), so that
    iterating model.modules() meets them in the order they run.
    Initialization: PyTorch's defaults are fine (the tests check structure and counts).
    ResNet-20 has 0.27M parameters (paper Table 6); compute the exact count yourself.
    Paper: papers/resnet.md (§4.2, Table 6).
    """

    def __init__(self, n: int, num_classes: int = 10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU())

        def stage(c_in: int, c_out: int, stride: int) -> nn.Sequential:
            blocks = [BasicBlock(c_in, c_out, stride)] + [BasicBlock(c_out, c_out) for _ in range(n - 1)]
            return nn.Sequential(*blocks)

        self.stage1, self.stage2, self.stage3 = stage(16, 16, 1), stage(16, 32, 2), stage(32, 64, 2)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage3(self.stage2(self.stage1(self.stem(x))))
        return self.fc(x.mean(dim=(2, 3)))                               # global average pooling


# ---------------------------------------------------------------------------
# Exercise 9: patch-whitening filters for the first conv layer (airbench, §3.2)
# ---------------------------------------------------------------------------
def patch_whitening_filters(images: torch.Tensor, kernel_size: int = 2, eps: float = 5e-4) -> torch.Tensor:
    """Conv filters that whiten k x k patches, plus their negations (Jordan 2024, §3.2).

    1. Collect every k x k patch (stride 1, no padding) of every image: P rows of length
       d = C*k*k, flattened in (c, u, v) order, i.e. the layout of a conv weight.
    2. Second-moment matrix S = X^T X / P (UNcentered, as airbench does; the inputs are
       already normalized).
    3. Eigendecomposition S = V diag(lam) V^T, sorted by DEcreasing eigenvalue.
    4. Filter i is v_i / sqrt(lam_i + eps), reshaped to (C, k, k). Fix each eigenvector's
       sign so that its entry of largest absolute value is positive.
    5. Return cat([filters, -filters]): 2d filters. The negated copies let the GELU that
       follows keep both signs of every whitened coordinate.

    Args:
        images: (N, C, H, W) float32 or float64, already normalized.
        kernel_size: k.
        eps: added to every eigenvalue (keeps near-singular directions finite).
    Returns:
        (2 * C * k * k, C, k, k) tensor, same dtype as images, so that
        F.conv2d(images, W[:C*k*k]) has second-moment matrix diag(lam / (lam + eps)) ~ I.
    Constraints: compute the eigendecomposition in float64 (torch.linalg.eigh), then cast.
    Notes: notes.md §10 (patch whitening). Code reading: airbench94.py, get_patches / init_whitening_conv.
    """
    n, c, h, w = images.shape
    k = kernel_size
    x = images.to(torch.float64)
    patches = x.unfold(2, k, 1).unfold(3, k, 1)                        # (N, C, H', W', k, k)
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(-1, c * k * k)  # rows in (c, u, v) order
    cov = patches.T @ patches / patches.shape[0]                       # uncentered second moment
    lam, vecs = torch.linalg.eigh(cov)                                 # ascending
    lam, vecs = lam.flip(0), vecs.flip(1)                              # descending
    idx = vecs.abs().argmax(dim=0)
    signs = torch.sign(vecs[idx, torch.arange(vecs.shape[1])])
    vecs = vecs * signs                                                # deterministic sign
    filters = (vecs / torch.sqrt(lam + eps)).T.reshape(c * k * k, c, k, k)
    return torch.cat([filters, -filters]).to(images.dtype)


# ---------------------------------------------------------------------------
# Exercise 10: transposed convolution = the backward pass of conv w.r.t. its input
# ---------------------------------------------------------------------------
def conv_transpose2d(y: np.ndarray, w: np.ndarray, stride=1, padding=0, output_padding=0) -> np.ndarray:
    """Transposed 2-D convolution (col2im), the adjoint of conv2d with the same w, stride, padding.

    For the forward conv x -> conv2d(x, w, stride, padding) with w of shape (C_out, C_in, kh, kw),
    conv_transpose2d(y, w) is the map with <conv2d(x, w), y> = <x, conv_transpose2d(y, w)>
    for all x, y; it is exactly dL/dx when y = dL/d(conv output), and equals
    F.conv_transpose2d(y, w, stride=stride, padding=padding, output_padding=output_padding).
    Every input pixel y[n, o, i, j] scatters w[o, :, :, :] * y[n, o, i, j] into the output
    window starting at (i*sh - ph, j*sw - pw).

    Args:
        y: (N, C_out, Ho, Wo) float64.
        w: (C_out, C_in, kh, kw) float64 (the forward conv's weight; groups = 1, dilation = 1).
        stride, padding: int or (h, w) pair.
        output_padding: int or pair, < stride; extra rows/cols added at the bottom/right so
            that, e.g., a stride-2 conv of a 32x32 input (16x16 out) maps back to 32x32.
    Returns:
        (N, C_in, H, W) float64 with H = (Ho - 1) * sh - 2 * ph + kh + oph (same for W).
    Constraints: no torch; no Python loops over N, C or positions. A loop over the
    kh * kw kernel offsets is allowed (use np.add.at or strided slice-adds).
    Notes: notes.md §4 (derivation: the conv backward pass is a transposed conv).
    """
    (sh, sw), (ph, pw), (oph, opw) = _pair(stride), _pair(padding), _pair(output_padding)
    n, c_out, ho, wo = y.shape
    _, c_in, kh, kw = w.shape
    h = (ho - 1) * sh - 2 * ph + kh + oph
    wd = (wo - 1) * sw - 2 * pw + kw + opw
    cols = np.einsum("noij,ocuv->ncuvij", y, w, optimize=True)        # each y pixel times its kernel
    full = np.zeros((n, c_in, h + 2 * ph, wd + 2 * pw), dtype=np.result_type(y, w))
    for u in range(kh):
        for v in range(kw):
            # output rows u, u+sh, ..., u+sh(ho-1) receive tap (u, v) of every input pixel
            full[:, :, u:u + sh * (ho - 1) + 1:sh, v:v + sw * (wo - 1) + 1:sw] += cols[:, :, u, v]
    return full[:, :, ph:ph + h, pw:pw + wd]                           # crop the forward conv's padding
