"""Debug drill D2: a warmup + cosine learning-rate schedule in a training loop.

Setting: a small MLP classifier is trained with SGD + momentum for several
epochs of mini-batches. The learning rate should rise linearly for the first
10% of the optimizer steps, then follow one half-cosine down to 1% of the peak
at the very last step (notes.md §8, Exercise 3). The schedule is a LambdaLR,
stepped once after every optimizer step, and the loop logs the LR it used.

Symptom: the loss falls for a while, then jumps back up, more than once. A plot
of the logged learning rate has many peaks instead of one rise and one long
fall, and it keeps returning to the peak until the end of training. Nothing
crashes and there are no warnings. Find the one silent bug and fix it.
Run `python weeks/w05/debug_lr_schedule.py`.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def lr_factor(step: int, total_steps: int, warmup_steps: int, final_frac: float) -> float:
    """Multiplier of the peak LR at optimizer step `step` (0-indexed)."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - 1 - warmup_steps)
    return final_frac + (1.0 - final_frac) * 0.5 * (1.0 + math.cos(math.pi * progress))


def make_data(n: int = 512, seed: int = 0):
    """Three overlapping Gaussian blobs in 8 dimensions."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 3, (n,), generator=g)
    centers = torch.randn(3, 8, generator=g)
    return centers[y] + torch.randn(n, 8, generator=g), y


def train(epochs: int = 10, batch_size: int = 32, peak_lr: float = 0.4, warmup_frac: float = 0.1,
          final_frac: float = 0.01, seed: int = 0):
    """Returns (model, lrs, losses): the LR and the loss of every optimizer step."""
    x, y = make_data(seed=seed)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 3))
    opt = torch.optim.SGD(model.parameters(), lr=peak_lr, momentum=0.9)
    steps_per_epoch = math.ceil(len(x) / batch_size)
    total_steps = epochs * steps_per_epoch   # FIX: the schedule counts optimizer steps, not epochs
    warmup_steps = max(1, int(warmup_frac * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, total_steps, warmup_steps, final_frac))
    g = torch.Generator().manual_seed(seed)
    lrs, losses = [], []
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for i in range(steps_per_epoch):
            idx = perm[i * batch_size:(i + 1) * batch_size]
            loss = F.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
            losses.append(loss.item())
    return model, lrs, losses


if __name__ == "__main__":
    _, lrs, losses = train()
    spe = len(lrs) // 10
    peaks = sum(1 for a, b, c in zip(lrs, lrs[1:], lrs[2:]) if b > a and b >= c)
    print(f"{len(lrs)} optimizer steps, {peaks} LR peak(s), LR at the last step {lrs[-1]:.4f}")
    for e in range(10):
        lr_e, loss_e = lrs[e * spe:(e + 1) * spe], losses[e * spe:(e + 1) * spe]
        print(f"epoch {e}: lr in [{min(lr_e):.3f}, {max(lr_e):.3f}]  mean loss {sum(loss_e) / spe:.3f}")
