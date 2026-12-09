"""Debug drill D2 (fixed): magnitude pruning, then fine-tuning the sparse network.

The bug: masking the gradient is not enough when the optimizer has state.
SGD's momentum buffer still holds the dense-phase velocity of every pruned
weight, so `opt.step()` keeps moving those weights away from zero even though
their gradient is 0 (Adam's moment estimates do the same). The fix re-applies
the mask to the weights after every optimizer step. That is why the MIT
6.5940 pruning lab keeps its masks in `FineGrainedPruner` and re-applies them
whenever the weights change, and why `torch.nn.utils.prune` recomputes
weight = weight_orig * mask in a forward pre-hook. Masking only the gradient
is safe only with a freshly created optimizer (no stale state), as in the
lab's own fine-tuning loop. Resetting the momentum of pruned weights also
works, but only for this optimizer; re-masking works for all of them.

Original description:

Setting: a small regression MLP is trained dense, pruned to 50% by weight
magnitude (each weight matrix on its own), and fine-tuned with the pruned
weights meant to stay at zero. Fine-tuning reuses the optimizer from dense
training, so the run continues smoothly from where it was.

Symptom: right after pruning, `sparsity(model)` reports 50.0% and the loss
jumps, as expected. After fine-tuning the loss is back down, but
`sparsity(model)` reports 0.0%, although the gradient hook zeroes the
gradient of every pruned weight (check `.grad` yourself: it is exactly 0
there). Find the one silent bug and fix it.
Run `python weeks/h8/debug_sparse_finetune.py` to see it.
"""
import torch
import torch.nn.functional as F
from torch import nn


def make_problem(n=512, d=16, hidden=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g)
    y = torch.sin(X @ torch.randn(d, 1, generator=g)) + 0.1 * torch.randn(n, 1, generator=g)
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    return X, y, model


def prune_by_magnitude(model, sparsity):
    """Zero the smallest-|w| fraction of every weight matrix; return the keep-masks."""
    masks = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 2:
                k = int(sparsity * p.numel())
                threshold = p.abs().flatten().kthvalue(k).values
                masks[name] = p.abs() > threshold
                p.mul_(masks[name])
    return masks


def sparsity(model):
    ws = [p for p in model.parameters() if p.dim() == 2]
    return sum((w == 0).sum().item() for w in ws) / sum(w.numel() for w in ws)


def train(model, opt, X, y, steps, masks=None):
    params = dict(model.named_parameters())
    hooks = [params[n].register_hook(lambda g, m=m: g * m) for n, m in (masks or {}).items()]
    for _ in range(steps):
        opt.zero_grad()
        loss = F.mse_loss(model(X), y)
        loss.backward()  # the hooks zero the gradient of every pruned weight
        opt.step()
        with torch.no_grad():  # FIX: keep pruned weights at exactly zero after every step
            for n, m in (masks or {}).items():
                params[n].mul_(m)
    for hk in hooks:
        hk.remove()
    with torch.no_grad():
        return F.mse_loss(model(X), y).item()


def run(dense_steps=200, finetune_steps=100, target=0.5):
    X, y, model = make_problem()
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    loss_dense = train(model, opt, X, y, dense_steps)
    masks = prune_by_magnitude(model, target)
    with torch.no_grad():
        loss_pruned = F.mse_loss(model(X), y).item()
    s_pruned = sparsity(model)
    loss_ft = train(model, opt, X, y, finetune_steps, masks)
    return {"loss_dense": loss_dense, "loss_pruned": loss_pruned, "loss_finetuned": loss_ft,
            "sparsity_pruned": s_pruned, "sparsity_finetuned": sparsity(model),
            "model": model, "masks": masks}


if __name__ == "__main__":
    r = run()
    print(f"dense loss {r['loss_dense']:.4f}")
    print(f"pruned:     loss {r['loss_pruned']:.4f}, sparsity {r['sparsity_pruned']:.1%}")
    print(f"fine-tuned: loss {r['loss_finetuned']:.4f}, sparsity {r['sparsity_finetuned']:.1%}")
