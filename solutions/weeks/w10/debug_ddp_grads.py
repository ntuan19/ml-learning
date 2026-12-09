"""Debug drill D2 (fixed): data-parallel SGD with a hand-written gradient sync.

Setting: every rank runs forward and backward on its own equal slice of the
global batch. `sync_gradients` then packs all gradients into one flat buffer,
all-reduces it in a single message (cheaper than one call per parameter), and
unpacks it. `train_step` clips the gradient norm and takes an SGD step, so
the run should behave exactly like one process on the whole batch.

Symptom: the logged gradient norm grows with the number of ranks: on the
same global batch, 1 rank logs 0.696 and 2 ranks log 1.392, so the clip at
1.0 fires on 2 ranks and never on 1. The loss curves split after the first
step, and the 2-rank curve even looks better (it falls faster), which is why
nobody files a bug until a bigger run diverges. Nothing crashes. Find the one
silent bug and fix it. Run `python weeks/w10/debug_ddp_grads.py` (it starts real gloo
processes on this machine).

The bug: dist.all_reduce defaults to op=SUM. Each rank's gradient is the mean
over its own slice, so the sum over W ranks is W times the global-batch mean
gradient. Every downstream number inherits the factor: the logged norm, the
clipping decision, and the SGD step (an effective learning rate of W * lr
whenever the clip doesn't bind). Adam would mostly hide it, since its update
is invariant to a constant gradient scale (up to eps). Fix: divide by the
world size after the sum (or pass op=ReduceOp.AVG where the backend supports
it). With equal slices, the mean of the per-rank means is the global mean.
"""
import datetime
import socket

import torch
import torch.distributed as dist
import torch.nn as nn


def sync_gradients(model: nn.Module) -> None:
    """Make every rank's .grad the gradient of the GLOBAL-batch mean loss."""
    params = [p for p in model.parameters() if p.grad is not None]
    flat = torch.cat([p.grad.reshape(-1) for p in params])
    dist.all_reduce(flat)  # one message for the whole model
    flat /= dist.get_world_size()  # FIX: SUM of W per-rank means -> the global mean
    offset = 0
    for p in params:
        n = p.numel()
        p.grad.copy_(flat[offset:offset + n].view_as(p.grad))
        offset += n


def train_step(model, opt, x, y, max_norm: float = 1.0) -> tuple[float, float]:
    """One step on this rank's slice (x, y). Returns (local loss, grad norm before clipping)."""
    opt.zero_grad()
    loss = nn.functional.mse_loss(model(x), y)
    loss.backward()
    sync_gradients(model)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    opt.step()
    return loss.item(), norm.item()


def make_problem(n: int = 64, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 8, generator=g)
    y = 0.2 * x @ torch.randn(8, 1, generator=g) + 0.05 * torch.randn(n, 1, generator=g)
    return x, y


def make_model(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 1))


def _worker(rank: int, world: int, port: int, steps: int = 5) -> None:
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=60))
    (x, y), model = make_problem(), make_model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    mine = slice(rank * len(x) // world, (rank + 1) * len(x) // world)  # this rank's equal slice
    for step in range(steps):
        _, norm = train_step(model, opt, x[mine], y[mine])
        full = nn.functional.mse_loss(model(x), y).item()
        if rank == 0:
            print(f"world {world} step {step}: grad norm {norm:.3f}, global-batch loss after step {full:.4f}")
    dist.destroy_process_group()


if __name__ == "__main__":
    import torch.multiprocessing as mp
    for world in (1, 2):
        with socket.socket() as s:  # find a free port on loopback, then release it
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        mp.spawn(_worker, args=(world, port), nprocs=world)
