"""Debug drill D1: SGD on a two-layer net with a tiny needle-style autograd engine.

Setting: `Tensor` below is a 50-line cousin of HW1's needle. Every op records its
inputs, and backward() writes each gradient as a Tensor built from the same ops
(so a gradient could be differentiated again, as in HW1). `train` fits a
2-layer ReLU regression net with plain SGD, the way HW1's nn_epoch does.

Symptom: the loss curve is right (it matches a hand-written NumPy version to the
last digit), but every step takes longer than the one before and memory climbs
until a long run is killed. A profiler shows backward() visiting more nodes at
every step. Nothing crashes. Find the one silent bug and fix it.
Run `python weeks/h2/debug_sgd_graph.py` to see it.
"""
import time

import numpy as np


class Tensor:
    def __init__(self, data, inputs=(), grad_fn=None):
        self.data = np.asarray(data, dtype=np.float64)
        self.inputs, self.grad_fn, self.grad = tuple(inputs), grad_fn, None

    def __add__(self, o): return Tensor(self.data + o.data, (self, o), lambda g: (g, g))
    def __sub__(self, o): return Tensor(self.data - o.data, (self, o), lambda g: (g, g.scale(-1.0)))
    def __mul__(self, o): return Tensor(self.data * o.data, (self, o), lambda g: (g * o, g * self))
    def __matmul__(self, o): return Tensor(self.data @ o.data, (self, o), lambda g: (g @ o.T, self.T @ g))
    def scale(self, c): return Tensor(self.data * c, (self,), lambda g: (g.scale(c),))
    def sum(self): return Tensor(self.data.sum(), (self,), lambda g: (g.broadcast_to(self.data.shape),))
    def broadcast_to(self, shape): return Tensor(np.broadcast_to(self.data, shape), (self,), lambda g: (g.sum(),))

    @property
    def T(self): return Tensor(self.data.T, (self,), lambda g: (g.T,))

    def relu(self):
        mask = Tensor(self.data > 0)
        return Tensor(np.maximum(self.data, 0.0), (self,), lambda g: (g * mask,))

    def backward(self):
        order, seen, stack = [], set(), [(self, False)]
        while stack:                                     # iterative post-order DFS
            node, done = stack.pop()
            if done:
                order.append(node)
            elif id(node) not in seen:
                seen.add(id(node))
                stack.append((node, True))
                stack.extend((i, False) for i in node.inputs)
        grads = {id(self): Tensor(np.ones_like(self.data))}
        for node in reversed(order):                     # reverse topological order
            node.grad = grads.pop(id(node))
            if node.grad_fn is not None:
                for inp, g in zip(node.inputs, node.grad_fn(node.grad)):
                    grads[id(inp)] = g if id(inp) not in grads else grads[id(inp)] + g


def count_nodes(t: Tensor) -> int:
    seen, stack = set(), [t]
    while stack:
        node = stack.pop()
        if id(node) not in seen:
            seen.add(id(node))
            stack.extend(node.inputs)
    return len(seen)


def train(X, y, steps=50, lr=0.05, hidden=16, seed=0):
    """SGD on mean squared error. Returns (params, losses, last_loss_tensor)."""
    rng = np.random.default_rng(seed)
    params = [Tensor(rng.standard_normal((X.shape[1], hidden)) / np.sqrt(X.shape[1])),
              Tensor(rng.standard_normal((hidden, 1)) / np.sqrt(hidden))]
    Xt, yt = Tensor(X), Tensor(y.reshape(-1, 1))
    losses = []
    for _ in range(steps):
        r = (Xt @ params[0]).relu() @ params[1] - yt
        loss = (r * r).sum().scale(1.0 / len(X))
        loss.backward()
        losses.append(float(loss.data))
        # Step on the raw data and start a fresh leaf. `p - lr * p.grad` (Tensor ops) would
        # chain this step's whole forward and backward graph onto the new weights, so
        # every later backward() walks all earlier steps: O(steps) time and memory per step.
        params = [Tensor(p.data - lr * p.grad.data) for p in params]
    return params, losses, loss


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    X = rng.standard_normal((256, 8))
    y = np.sin(X @ rng.standard_normal(8))
    for steps in (10, 40, 160):
        t = time.perf_counter()
        params, losses, loss = train(X, y, steps=steps)
        print(f"{steps:4d} steps  {time.perf_counter() - t:6.2f} s  final loss {losses[-1]:.5f}  "
              f"nodes in the last loss graph {count_nodes(loss):6d}  nodes behind W1 {count_nodes(params[0])}")
