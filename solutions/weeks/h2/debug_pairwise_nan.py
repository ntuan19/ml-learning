"""Debug drill D2: spreading embeddings apart with a pairwise-distance energy.

Setting: gradient descent pushes a batch of embeddings apart by minimizing the
mean of exp(-d_ij) over all pairs i != j, where d_ij is the Euclidean distance
(a soft repulsion term, like the uniformity loss used in contrastive learning).
pairwise_dist is written so the diagonal d_ii stays exactly 0 and never feeds
a square root of a tiny negative rounding error.

Symptom: the loss is about 0.07 at step 0, then jumps to exactly 1.0 (the value
it would take if every point sat on top of every other) and stays there, and
the returned embeddings are all NaN. The inputs are finite, the forward pass
never divides by zero, and a smaller learning rate doesn't help. Find the one
silent bug and fix it.
Run `python weeks/h2/debug_pairwise_nan.py` to see it.
"""
import torch


def pairwise_dist(x: torch.Tensor) -> torch.Tensor:
    """(n, d) -> (n, n) Euclidean distances, exactly 0 where two rows are equal."""
    sq = (x[:, None, :] - x[None, :, :]).pow(2).sum(-1)
    # torch.where routes the gradient, but both branches are still differentiated:
    # on the masked-out entries the sqrt branch gets 0 * d sqrt(0) = 0 * inf = NaN.
    # Make the sqrt branch safe first (the "double where"), then select.
    positive = sq > 0
    safe = torch.where(positive, sq, torch.ones_like(sq))
    return torch.where(positive, safe.sqrt(), torch.zeros_like(sq))


def repulsion_loss(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[0]
    off_diag = ~torch.eye(n, dtype=torch.bool)
    return torch.exp(-pairwise_dist(x))[off_diag].mean()


def train(x0: torch.Tensor, steps: int = 20, lr: float = 0.5):
    """Plain gradient descent on repulsion_loss. Returns (x, losses)."""
    x = x0.clone().requires_grad_(True)
    losses = []
    for _ in range(steps):
        loss = repulsion_loss(x)
        loss.backward()
        losses.append(loss.item())
        with torch.no_grad():
            x -= lr * x.grad
        x.grad = None
    return x.detach(), losses


if __name__ == "__main__":
    torch.manual_seed(0)
    x, losses = train(torch.randn(16, 4, dtype=torch.float64))
    print("losses:", [round(v, 4) for v in losses[:5]], "...")
    print("any NaN in x:", bool(torch.isnan(x).any()))
