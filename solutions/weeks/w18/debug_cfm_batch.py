"""Debug drill: a conditional flow-matching training loop (Lipman et al. 2022, eq. 23). Fixed version.

Setting: a one-dimensional sanity run before the CIFAR-10 build. The data are a mixture
of two bumps at -2 and +2 (std 0.3). A small MLP learns the velocity field with the
straight-line path x_t = (1 - t) x0 + t x1 (sigma_min = 0), then Euler sampling with 50
steps should put almost every sample on one of the two bumps.

Symptom: the training loss falls and settles a little *lower* than a colleague's run of
the same config (about 2.36 against 2.61), so nothing looks wrong. But fewer than half
of the samples land within 0.6 of a bump; the rest are smeared between and beyond them.
The MLP, the optimizer and the sampler are fine.

Find and fix the one bug in `cfm_batch`. Run:  python weeks/w18/debug_cfm_batch.py
"""
from __future__ import annotations

import torch
from torch import nn


def two_bumps(n: int, generator: torch.Generator) -> torch.Tensor:
    side = torch.where(torch.rand(n, 1, generator=generator) < 0.5, -2.0, 2.0)
    return side + 0.3 * torch.randn(n, 1, generator=generator)


def cfm_batch(x1: torch.Tensor, generator: torch.Generator):
    """One CFM training batch: returns (x_t, t, target) with target the conditional velocity."""
    t = torch.rand(x1.shape[0], generator=generator)
    tb = t.view(-1, *([1] * (x1.ndim - 1)))
    x0 = torch.randn(x1.shape, generator=generator)
    xt = (1 - tb) * x0 + tb * x1
    target = x1 - x0                              # FIX: the target uses the same x0 as x_t, not fresh noise
    return xt, t, target


class VelocityMLP(nn.Module):
    def __init__(self, dim: int = 1, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, t[:, None]], dim=1))


def train(steps: int = 1500, batch: int = 256, lr: float = 3e-3, seed: int = 0):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    data, model = two_bumps(4096, g), VelocityMLP()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        xt, t, target = cfm_batch(data[torch.randint(0, len(data), (batch,), generator=g)], g)
        loss = ((model(xt, t) - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return model, losses


@torch.no_grad()
def sample(model: nn.Module, n: int = 2000, steps: int = 50, seed: int = 1) -> torch.Tensor:
    x = torch.randn(n, 1, generator=torch.Generator().manual_seed(seed))
    for k in range(steps):
        x = x + model(x, torch.full((n,), k / steps)) / steps
    return x


if __name__ == "__main__":
    model, losses = train()
    x = sample(model)
    near = ((x.abs() - 2).abs() < 0.6).float().mean().item()
    print(f"final loss {sum(losses[-100:]) / 100:.3f}   fraction within 0.6 of a bump {near:.2f} (want > 0.85)")
