"""Debug drill D2: mixed-precision training that quietly stops learning. FIXED VERSION.

Setting: a two-layer MLP fits a regression target with AdamW and a warmup + cosine
schedule that decays the learning rate towards zero. To save memory and time, the
forward pass runs in bfloat16.

Symptom: the loss falls normally for the first hundred steps, then flattens out at about
twice the loss of the same run in float32, exactly while the learning rate decays.
In the second half of training the weights barely change at all. Nothing crashes, no
nan, no warning. Find the one silent bug and fix it.
Run `python weeks/w09/debug_bf16_master.py`.

The bug: model.to(torch.bfloat16) made the PARAMETERS bfloat16, so AdamW applied each
update to a bfloat16 weight. For |w| in [0.25, 0.5) the bfloat16 spacing is 2**-9 ~ 0.002,
so any update smaller than about 0.001 rounds away, and AdamW's updates are about lr in
size. The fix keeps float32 master weights and runs only the matmuls in bfloat16 with
torch.autocast.
"""
import math

import torch


def make_data(n: int = 512, d: int = 16, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g)
    y = X @ torch.randn(d, 1, generator=g) + 0.01 * torch.randn(n, 1, generator=g)
    return X, y


def lr_at(step: int, n_steps: int, peak: float = 1e-2, warmup: int = 20) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(1, n_steps - warmup)
    return peak * 0.5 * (1.0 + math.cos(math.pi * t))


def train(X, y, n_steps: int = 400, lr_scale: float = 1.0, seed: int = 0):
    """Return (model, losses). lr_scale multiplies the whole schedule."""
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.GELU(), torch.nn.Linear(64, 1))
    # FIX: parameters (and AdamW's states) stay float32; only the compute is bfloat16.
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    losses = []
    for step in range(n_steps):
        for group in opt.param_groups:
            group["lr"] = lr_scale * lr_at(step, n_steps)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            pred = model(X)
        loss = torch.mean((pred.float() - y) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return model, losses


if __name__ == "__main__":
    X, y = make_data()
    _, losses = train(X, y)
    print(f"loss at step 0: {losses[0]:.4f}, 100: {losses[100]:.5f}, 200: {losses[200]:.5f}, final: {losses[-1]:.5f}")
