"""Debug drill D1: gradient accumulation with a warmup + cosine schedule. FIXED VERSION.

Setting: a small MLP regresses a noisy nonlinear target. It trains with AdamW, gradient
clipping at 1.0, a warmup + cosine learning-rate schedule over `n_steps` OPTIMIZER steps
(PyTorch's LambdaLR), and gradient accumulation: each optimizer step averages `accum`
microbatches of `micro_bs` examples, so the effective batch is accum * micro_bs.

Symptom: with accum=1 the run is fine. With accum=4 and the same number of optimizer
steps, the loss stops improving early, and the learning rate logged at each optimizer
step reaches its floor when only about a quarter of the steps are done. Nothing crashes.
Find the one silent bug and fix it. Run `python weeks/w09/debug_accum_schedule.py`.

The bug: sched.step() ran once per MICRObatch, so the schedule advanced accum times per
optimizer step. It must run once per optimizer step, right after opt.step().
"""
import math

import torch
import torch.nn.functional as F

MAX_LR, MIN_LR, WARMUP = 1e-2, 1e-3, 10


def lr_schedule(step: int, n_steps: int) -> float:
    """Linear warmup over WARMUP steps, then cosine from MAX_LR to MIN_LR at step n_steps."""
    if step < WARMUP:
        return MAX_LR * (step + 1) / WARMUP
    t = min(1.0, (step - WARMUP) / max(1, n_steps - WARMUP))
    return MIN_LR + 0.5 * (MAX_LR - MIN_LR) * (1.0 + math.cos(math.pi * t))


def make_data(n: int = 2048, d: int = 8, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g)
    y = torch.sin(X @ torch.randn(d, 1, generator=g) / math.sqrt(d)) + 0.05 * torch.randn(n, 1, generator=g)
    return X, y


def train(X, y, n_steps: int = 120, accum: int = 4, micro_bs: int = 16, seed: int = 0):
    """Return (model, lrs, losses): the lr used at each optimizer step and the loss after it."""
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 32), torch.nn.GELU(), torch.nn.Linear(32, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_schedule(s, n_steps) / MAX_LR)
    gen = torch.Generator().manual_seed(seed)
    lrs, losses = [], []
    for micro_step in range(n_steps * accum):
        idx = torch.randint(0, len(X), (micro_bs,), generator=gen)
        loss = F.mse_loss(model(X[idx]), y[idx]) / accum   # average over the microbatches
        loss.backward()
        if (micro_step + 1) % accum == 0:                  # one optimizer step per `accum` microbatches
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()                                   # FIX: advance the schedule per optimizer step
            with torch.no_grad():
                losses.append(F.mse_loss(model(X), y).item())
    return model, lrs, losses


if __name__ == "__main__":
    X, y = make_data()
    for accum in (1, 4):
        _, lrs, losses = train(X, y, accum=accum)
        floor_at = next((i for i, lr in enumerate(lrs) if i >= WARMUP and lr <= MIN_LR * 1.01), None)
        print(f"accum={accum}: final loss {losses[-1]:.4f}, lr reaches its floor at step {floor_at} of {len(lrs)}")
