"""Week 9 exercises: the training loop, optimizers and the speed run. REFERENCE SOLUTIONS.

Implement each function, then grade yourself:

    pytest weeks/w09 -q                    # all tests (exercises + debug drills)
    pytest weeks/w09 -k newton_schulz      # one exercise
    python check.py weeks/w09              # the gate

Rules: PyTorch, NumPy and the standard library only. Read the docstring first: it
states shapes, dtypes, the source equation and the constraints. The exercises get
harder as the numbers go up. CS336 Assignment 1 already tests AdamW, the cosine
schedule, gradient clipping, get_batch and basic checkpointing, so these exercises
cover what it leaves out: WSD schedules, FLOP accounting, z-loss, low-precision
rounding, token-weighted accumulation, Muon, the gradient noise scale and
bit-exact resumption.
Lecture notes: weeks/w09/notes.md. Paper guides: papers/muon.md, papers/wsd-schedule.md.
"""
from __future__ import annotations

import math
import os
from typing import Callable, Iterable

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Exercise 1: warmup-stable-decay (WSD) learning-rate schedule
# ---------------------------------------------------------------------------
def wsd_lr(
    step: int,
    max_lr: float,
    total_steps: int,
    warmup_steps: int,
    decay_frac: float = 0.2,
    shape: str = "linear",
    min_lr: float = 0.0,
) -> float:
    """Learning rate at `step` for warmup -> constant -> cooldown (Haegele et al. 2024, eq. 1).

    Let N = total_steps, N_w = warmup_steps, N_d = round(decay_frac * N).
      * step < N_w:              max_lr * step / N_w                      (linear warmup from 0)
      * N_w <= step <= N - N_d:  max_lr                                   (stable phase)
      * N - N_d < step:          min_lr + (max_lr - min_lr) * f(x),  x = (step - (N - N_d)) / N_d,
        with x clipped to [0, 1] and f one of
            "linear":  1 - x
            "1-sqrt":  1 - sqrt(x)               (the paper's eq. "1-sqrt")
            "cosine":  (1 + cos(pi x)) / 2
    So the rate is max_lr at step N - N_d, min_lr at step N, and min_lr after N.
    Returns a Python float. Raise ValueError for an unknown `shape`.
    Paper: papers/wsd-schedule.md. Notes: notes.md section 3.
    """
    if shape not in ("linear", "1-sqrt", "cosine"):
        raise ValueError(f"unknown cooldown shape {shape!r}")
    decay_steps = int(round(decay_frac * total_steps))
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    decay_start = total_steps - decay_steps
    if step <= decay_start:
        return float(max_lr)
    x = min(1.0, (step - decay_start) / decay_steps)
    if shape == "linear":
        f = 1.0 - x
    elif shape == "1-sqrt":
        f = 1.0 - math.sqrt(x)  # drops fast at first, then lingers near min_lr
    else:
        f = 0.5 * (1.0 + math.cos(math.pi * x))
    return min_lr + (max_lr - min_lr) * f


# ---------------------------------------------------------------------------
# Exercise 2: training FLOPs per token and model FLOPs utilization (MFU)
# ---------------------------------------------------------------------------
def train_flops_per_token(
    vocab_size: int, n_layer: int, d_model: int, d_ff: int, n_ctx: int, glu: bool = True
) -> tuple[int, int]:
    """Matmul parameter count and training FLOPs per token (PaLM, Chowdhery et al. 2022, App. B).

    Model: a pre-norm decoder-only Transformer with no biases. Per layer it has the four
    attention projections W_q, W_k, W_v, W_o (each d_model x d_model) and an MLP with
    three d_model x d_ff matrices if `glu` (SwiGLU) or two if not. The output head is
    one vocab_size x d_model matmul. The token embedding is a lookup, not a matmul, so it
    is NOT counted (even when tied to the head, the head matmul still happens and IS counted).
    Norm gains are negligible and not counted.

    Returns (n_matmul, flops) as Python ints, with
        n_matmul = n_layer * (4 d^2 + k d d_ff) + vocab_size * d,   k = 3 if glu else 2
        flops    = 6 * n_matmul + 12 * n_layer * d_model * n_ctx
    The second term is the attention scores QK^T and the weighted sum AV: 2 matmuls,
    2 FLOPs per multiply-add, times 3 for forward + backward, over the full n_ctx
    (PaLM's 12 L H Q T with H Q = d_model; no discount for the causal mask).
    Notes: notes.md section 5.
    """
    k = 3 if glu else 2
    n_matmul = n_layer * (4 * d_model * d_model + k * d_model * d_ff) + vocab_size * d_model
    flops = 6 * n_matmul + 12 * n_layer * d_model * n_ctx
    return int(n_matmul), int(flops)


def mfu(tokens_per_sec: float, flops_per_token: float, peak_flops_per_sec: float) -> float:
    """Model FLOPs utilization: achieved model FLOP/s divided by the hardware's peak FLOP/s.

    Example: 1e6 tokens/s at 1e8 FLOPs/token on a 1e15 FLOP/s chip is 0.1 (10% MFU).
    Use the DENSE peak for the dtype you train in (H100 SXM BF16: about 989e12;
    NVIDIA's 1,979 TFLOPS figure assumes 2:4 sparsity). Returns a float in [0, 1] for
    honest inputs.
    """
    return float(tokens_per_sec) * float(flops_per_token) / float(peak_flops_per_sec)


# ---------------------------------------------------------------------------
# Exercise 3: which parameters go to Muon and which to AdamW
# ---------------------------------------------------------------------------
def muon_param_groups(
    model: torch.nn.Module, head_names: Iterable[str] = ("lm_head.weight",)
) -> tuple[list[str], list[str]]:
    """Split a model's trainable parameters between Muon and AdamW.

    Rule (Jordan 2024, "Empirical considerations"; Liu et al. 2025, sec. 2.2):
      * Muon: 2-D weight matrices of hidden layers (attention and MLP projections).
      * AdamW: everything else: parameters with ndim != 2 (biases, norm gains, scalars,
        stacked 3-D banks), the weight of every nn.Embedding (input layer), and the output
        head (any name in `head_names`).
    Iterate `model.named_parameters()` (which lists a tied weight once, under its first
    name) and skip parameters with requires_grad=False.
    Returns (muon_names, adamw_names), each in named_parameters() order; together they
    hold every trainable parameter exactly once.
    """
    embedding_weights = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Embedding)}
    head_names = set(head_names)
    muon, adamw = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_input_or_output = id(p) in embedding_weights or name in head_names
        if p.ndim == 2 and not is_input_or_output:
            muon.append(name)
        else:
            adamw.append(name)
    return muon, adamw


# ---------------------------------------------------------------------------
# Exercise 4: cross-entropy with PaLM's z-loss, ignoring padding
# ---------------------------------------------------------------------------
def cross_entropy_z_loss(
    logits: torch.Tensor, targets: torch.Tensor, z_loss_coef: float = 1e-4, ignore_index: int = -100
) -> torch.Tensor:
    """Mean over valid tokens of  -log softmax(o)[y] + z_loss_coef * (log Z)^2.

    PaLM (Chowdhery et al. 2022, sec. 5): z_loss = 1e-4 * log^2 Z keeps the softmax
    normalizer log Z = logsumexp(o) near 0, which stabilizes training.
    Args:
        logits: (..., V) float tensor.
        targets: (...) int64 class indices; positions equal to `ignore_index` count in
            neither term nor in the denominator of the mean.
    Returns:
        A 0-d tensor (differentiable). Compute it in float32 (upcast bf16 input),
        stable for logits of size 1e4: use torch.logsumexp, never exp().sum().log().
        If there are no valid tokens, return 0.0 (not nan).
    Notes: notes.md section 6.
    """
    o = logits.float().reshape(-1, logits.shape[-1])
    y = targets.reshape(-1)
    valid = y != ignore_index
    n = valid.sum()
    log_z = torch.logsumexp(o, dim=-1)  # (N,), stable: subtracts the max internally
    safe_y = torch.where(valid, y, torch.zeros_like(y))  # gather needs an in-range index
    target_logit = o.gather(-1, safe_y[:, None]).squeeze(-1)
    per_token = (log_z - target_logit) + z_loss_coef * log_z.square()
    per_token = torch.where(valid, per_token, torch.zeros_like(per_token))
    return per_token.sum() / n.clamp(min=1)


# ---------------------------------------------------------------------------
# Exercise 5: stochastic rounding from float32 to bfloat16
# ---------------------------------------------------------------------------
def stochastic_round_bf16(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Round float32 -> bfloat16 stochastically, so that E[result] = x.

    A bfloat16 is the top 16 bits of a float32. Let lo <= |x| <= hi be the two
    neighbouring bfloat16 magnitudes. Return sign(x) * hi with probability
    (|x| - lo) / (hi - lo) and sign(x) * lo otherwise. Values already representable
    in bfloat16 come back unchanged.
    Args:
        x: float32 tensor of finite values, any shape.
        generator: torch.Generator for the random bits (reproducible when seeded).
    Returns:
        bfloat16 tensor of x's shape.
    Constraints: vectorized and exact. Hint: reinterpret the bits
    (x.view(torch.int32)), add a uniform random integer in [0, 2**16) and clear the
    low 16 bits. Adding to the bit pattern moves away from zero for either sign.
    Notes: notes.md section 7.
    """
    if x.dtype != torch.float32:
        raise TypeError("stochastic_round_bf16 expects float32 input")
    bits = x.contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, x.shape, dtype=torch.int32, generator=generator, device=x.device)
    rounded = (bits + noise) & -65536  # -65536 == 0xFFFF0000: keep sign, exponent, top 7 mantissa bits
    return rounded.view(torch.float32).to(torch.bfloat16)  # exact: the low 16 bits are zero


# ---------------------------------------------------------------------------
# Exercise 6: gradient accumulation weighted by tokens, not by microbatch
# ---------------------------------------------------------------------------
def accumulate_gradients(
    model: torch.nn.Module,
    microbatches: list[tuple[torch.Tensor, torch.Tensor]],
    ignore_index: int = -100,
) -> float:
    """Leave in p.grad the gradient of the token-mean cross-entropy over ALL microbatches.

    model(x) maps (B, T) int64 tokens to (B, T, V) logits. Each microbatch (x, y) has
    targets y of shape (B, T) where `ignore_index` marks padding; microbatches may hold
    different numbers of valid tokens. The result must equal the gradient of
        sum over all valid tokens of CE  /  total number of valid tokens
    i.e. what one big batch would give, NOT the mean of per-microbatch means.
    Constraints:
        * zero the existing gradients first (set them to None or 0);
        * run one forward and one backward per microbatch (never concatenate them:
          the point of accumulation is to bound activation memory);
        * skip nothing silently: a microbatch with no valid tokens contributes 0.
    Returns the global token-mean loss as a Python float.
    Notes: notes.md section 4.
    """
    model.zero_grad(set_to_none=True)
    total_tokens = sum(int((y != ignore_index).sum()) for _, y in microbatches)
    if total_tokens == 0:
        return 0.0
    total_loss = 0.0
    for x, y in microbatches:
        logits = model(x)
        loss_sum = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1),
            ignore_index=ignore_index, reduction="sum",
        )
        (loss_sum / total_tokens).backward()  # divide by the GLOBAL count, so gradients add up exactly
        total_loss += loss_sum.item()
    return total_loss / total_tokens


# ---------------------------------------------------------------------------
# Exercise 7: Newton-Schulz orthogonalization (the core of Muon)
# ---------------------------------------------------------------------------
NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(
    G: torch.Tensor, steps: int = 5, coeffs: tuple[float, float, float] = NS_COEFFS, eps: float = 1e-7
) -> torch.Tensor:
    """Approximate the orthogonal polar factor U V^T of G (with G = U S V^T) by an odd quintic iteration.

    Liu et al. 2025, eq. 2 (Jordan 2024): X_0 = G / (||G||_F + eps), then for k = 1..steps
        A = X X^T,   X <- a X + (b A + c A A) X       with (a, b, c) = coeffs.
    Each step maps every singular value s -> a s + b s^3 + c s^5 and keeps U and V.
    Args:
        G: (..., m, n) float tensor; leading dimensions are a batch.
    Returns:
        Tensor of G's shape and dtype. If m > n, work on the transpose (so that X X^T is
        the smaller n x n Gram matrix) and transpose back.
    Constraints: no Python loops over the batch; ||.||_F is taken per matrix (over the last
    two dims). Production code casts to bfloat16 here; keep the input dtype so the tests
    can check the math exactly.
    Paper: papers/muon.md. Notes: notes.md section 8.
    """
    a, b, c = coeffs
    X = G / (torch.linalg.matrix_norm(G, keepdim=True) + eps)  # ||X||_2 <= ||X||_F = 1
    tall = G.size(-2) > G.size(-1)
    if tall:
        X = X.mT
    for _ in range(steps):
        A = X @ X.mT                      # (..., min, min): the cheap Gram matrix
        X = a * X + (b * A + c * (A @ A)) @ X
    if tall:
        X = X.mT
    return X


# ---------------------------------------------------------------------------
# Exercise 8: the Muon optimizer (Moonlight variant)
# ---------------------------------------------------------------------------
class Muon(torch.optim.Optimizer):
    """Muon with Nesterov momentum, shape-aware scaling and decoupled weight decay.

    For each 2-D parameter W (shape A x B) with gradient g, Liu et al. 2025 eqs. 1, 2, 4:
        M <- mu M + g                                  (momentum buffer, starts at 0)
        U <- g + mu M  if nesterov else  M             (sec. 2.1, footnote 1)
        O <- newton_schulz(U, ns_steps, ns_coeffs)     (Exercise 7)
        W <- W - lr * (scale * O + weight_decay * W)
    with scale = 0.2 * sqrt(max(A, B)) for adjust="match_rms_adamw" (eq. 4: the update RMS
    matches AdamW's ~0.2 so AdamW's lr and weight decay carry over), sqrt(max(1, A / B)) for
    adjust="original" (Keller Jordan's code) and 1.0 for adjust=None.
    The weight-decay term uses the unscaled lr. Keep the buffer in state["momentum_buffer"].
    Raise ValueError in __init__ for any parameter with ndim != 2, and for an unknown `adjust`.
    Parameters whose .grad is None are skipped.
    Paper: papers/muon.md. Code reading: torch/optim/_muon.py.
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        ns_coeffs: tuple[float, float, float] = NS_COEFFS,
        adjust: str | None = "match_rms_adamw",
    ):
        if adjust not in ("match_rms_adamw", "original", None):
            raise ValueError(f"unknown adjust {adjust!r}")
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay,
                        ns_steps=ns_steps, ns_coeffs=ns_coeffs, adjust=adjust)
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"Muon only handles 2-D parameters, got shape {tuple(p.shape)}")

    @staticmethod
    def _scale(shape: torch.Size, adjust: str | None) -> float:
        A, B = shape
        if adjust == "match_rms_adamw":
            return 0.2 * math.sqrt(max(A, B))  # Lemma 1: RMS(U V^T) = 1/sqrt(max(A, B))
        if adjust == "original":
            return math.sqrt(max(1.0, A / B))
        return 1.0

    @torch.no_grad()
    def step(self, closure: Callable | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, mu, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                M = state["momentum_buffer"]
                M.mul_(mu).add_(g)                              # M = mu M + g
                U = g + mu * M if group["nesterov"] else M      # look-ahead input
                O = newton_schulz(U, group["ns_steps"], group["ns_coeffs"])
                scale = self._scale(p.shape, group["adjust"])
                p.mul_(1.0 - lr * wd)                           # decoupled weight decay
                p.add_(O.to(p.dtype), alpha=-lr * scale)
        return loss


# ---------------------------------------------------------------------------
# Exercise 9: the gradient noise scale (McCandlish et al. 2018, App. A.1)
# ---------------------------------------------------------------------------
def gradient_noise_scale(per_example_grads: torch.Tensor, b_small: int) -> tuple[float, float, float]:
    """Unbiased |G|^2, tr(Sigma) and the simple noise scale B_simple = tr(Sigma) / |G|^2.

    Treat the n rows of `per_example_grads` (n, d) as n examples split, in order, into
    n // b_small consecutive "workers" of b_small examples each (data-parallel training).
      |G_small|^2 = mean over workers of ||mean of that worker's rows||^2     (B_small = b_small)
      |G_big|^2   = ||mean of all n rows||^2                                 (B_big = n)
    Then (McCandlish et al. 2018, eq. A.2)
      |G|^2  = (B_big |G_big|^2 - B_small |G_small|^2) / (B_big - B_small)
      S      = (|G_small|^2 - |G_big|^2) / (1 / B_small - 1 / B_big)
    Each is unbiased because E||G_B||^2 = |G|^2 + tr(Sigma) / B (eq. A.1). The ratio is NOT
    unbiased; in practice you average |G|^2 and S over many steps before dividing.
    Returns (G2, S, S / G2) as Python floats (compute in float64).
    Raise ValueError unless 1 <= b_small < n and b_small divides n.
    Notes: notes.md section 9.
    """
    g = per_example_grads.double()
    n = g.shape[0]
    if not (1 <= b_small < n) or n % b_small:
        raise ValueError("need 1 <= b_small < n with b_small dividing n")
    workers = g.reshape(n // b_small, b_small, -1).mean(dim=1)   # each worker's local gradient
    g_small_sq = workers.square().sum(dim=1).mean().item()
    g_big_sq = g.mean(dim=0).square().sum().item()               # the all-reduced gradient
    b_big = n
    G2 = (b_big * g_big_sq - b_small * g_small_sq) / (b_big - b_small)
    S = (g_small_sq - g_big_sq) / (1.0 / b_small - 1.0 / b_big)
    return G2, S, S / G2


# ---------------------------------------------------------------------------
# Exercise 10: checkpoints that resume bit-exactly
# ---------------------------------------------------------------------------
def save_training_state(
    path: str | os.PathLike,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    data_generator: torch.Generator,
) -> None:
    """Write everything needed to continue training as if it had never stopped.

    That is the model and optimizer state_dicts, the step counter, the state of the
    torch.Generator that samples batches, AND the global CPU RNG state (torch.get_rng_state()),
    which drives dropout. Requirements:
      * the file must load with torch.load(path, weights_only=True), the default since
        PyTorch 2.6 (so store tensors, ints, floats, strings, lists and dicts only);
      * saving must not change any state (it must not consume random numbers).
    """
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": int(step),
            "data_rng": data_generator.get_state(),   # a uint8 tensor
            "torch_rng": torch.get_rng_state(),       # dropout masks come from here
        },
        path,
    )


def load_training_state(
    path: str | os.PathLike,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    data_generator: torch.Generator,
) -> int:
    """Restore what save_training_state wrote into fresh objects; return the saved step.

    After loading, running k more training steps must give parameters bit-identical
    (torch.equal) to an uninterrupted run, even with dropout and random batch sampling.
    Load with torch.load(path, weights_only=True).
    """
    ckpt = torch.load(path, weights_only=True)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    data_generator.set_state(ckpt["data_rng"])
    torch.set_rng_state(ckpt["torch_rng"])
    return int(ckpt["step"])
