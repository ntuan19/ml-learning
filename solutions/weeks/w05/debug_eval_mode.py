"""Debug drill D1: evaluating a small CNN with BatchNorm and dropout.

Setting: a 4-class image classifier (conv-BN-ReLU-pool twice, dropout, linear)
is trained for 150 steps on synthetic 16x16 images, then `accuracy` reports
validation accuracy through `predict`, which runs the model in mini-batches.

Symptom: validation accuracy depends on the evaluation batch size. It is high
at batch size 500 and falls apart at batch size 1. Calling `predict` twice on
the same images gives different logits, and every evaluation quietly changes
the model, so the next evaluation disagrees with the previous one. Nothing
crashes. Find the one silent bug and fix it. `predict` must leave the model in
the mode (train or eval) it found it in. Run `python weeks/w05/debug_eval_mode.py`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_model(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Dropout(0.3), nn.Linear(32 * 4 * 4, 4),
    )


def make_data(n: int = 512, seed: int = 0):
    """Class k in {0, 1, 2} tints channel k; class 3 is untinted. Plus pixel noise."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 4, (n,), generator=g)
    tint = torch.cat([torch.eye(3), torch.zeros(1, 3)])[y]          # (n, 3)
    x = torch.randn(n, 3, 16, 16, generator=g) + 1.5 * tint[:, :, None, None]
    return x, y


def train(model: nn.Module, x: torch.Tensor, y: torch.Tensor, steps: int = 150, batch_size: int = 64, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, len(x), (batch_size,), generator=g)
        loss = F.cross_entropy(model(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    """Logits for every row of x, computed batch_size rows at a time."""
    # FIX: evaluate in eval mode. In train mode BatchNorm normalizes with the statistics of
    # the current batch (so the answer depends on batch size and on the other images) and
    # updates its running statistics with validation data, and dropout is still active.
    was_training = model.training
    model.eval()
    try:
        logits = [model(x[i:i + batch_size]) for i in range(0, len(x), batch_size)]
    finally:
        model.train(was_training)          # leave the model in the mode we found it in
    return torch.cat(logits)


def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 256) -> float:
    return (predict(model, x, batch_size).argmax(dim=1) == y).float().mean().item()


if __name__ == "__main__":
    x_tr, y_tr = make_data(512, seed=0)
    x_va, y_va = make_data(256, seed=1)
    model = train(make_model(), x_tr, y_tr)
    for bs in (500, 32, 1):
        print(f"val accuracy at eval batch size {bs:3d}: {accuracy(model, x_va, y_va, bs):.3f}")
