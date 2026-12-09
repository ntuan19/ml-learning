"""Debug drill D1: a scalar autograd engine and a 2-layer MLP on four points.

Setting: the micrograd-style engine below trains a 3 -> 4 -> 4 -> 1 tanh MLP on
four labelled points with a squared-error loss and plain gradient descent.

Symptom: checked against PyTorch on the same weights, the gradients of the last
two layers agree to 1e-12, but every gradient of the first layer is wrong, and
the loss falls more slowly than in PyTorch's run of the same model. A single
neuron checked on its own agrees with PyTorch. Nothing crashes. Find the one
silent bug and fix it. Run `python weeks/w04/debug_autograd.py` to see it.
"""
import math
import random


class Value:
    def __init__(self, data, _children=()):
        self.data, self.grad = float(data), 0.0
        self._backward = lambda: None
        self._prev = _children

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))

        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))

        def _backward():
            self.grad += other.data * out.grad
            other.grad = self.data * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,))

        def _backward():
            self.grad += (1.0 - t * t) * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k):
        out = Value(self.data**k, (self,))

        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    __radd__, __rmul__ = __add__, __mul__

    def __sub__(self, other):
        return self + (-1.0) * other

    def backward(self):
        topo, seen = [], set()

        def build(v):
            if v not in seen:
                seen.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()


def make_mlp(sizes=(3, 4, 4, 1), seed=0):
    """Weights as nested lists: layers[l][j] = (list of weights, bias) of neuron j."""
    rng = random.Random(seed)
    return [[([Value(rng.uniform(-1, 1)) for _ in range(n_in)], Value(rng.uniform(-1, 1)))
             for _ in range(n_out)] for n_in, n_out in zip(sizes[:-1], sizes[1:])]


def forward(layers, x):
    for layer in layers:
        x = [(sum((w * xi for w, xi in zip(ws, x)), b)).tanh() for ws, b in layer]
    return x[0]


def parameters(layers):
    return [p for layer in layers for ws, b in layer for p in ws + [b]]


XS = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
YS = [1.0, -1.0, -1.0, 1.0]


def loss_fn(layers):
    return sum(((forward(layers, x) - y) ** 2 for x, y in zip(XS, YS)), Value(0.0))


def train(steps=60, lr=0.05, seed=0):
    layers, losses = make_mlp(seed=seed), []
    for _ in range(steps):
        for p in parameters(layers):
            p.grad = 0.0
        loss = loss_fn(layers)
        loss.backward()
        for p in parameters(layers):
            p.data -= lr * p.grad
        losses.append(loss.data)
    return layers, losses


if __name__ == "__main__":
    _, losses = train()
    print(f"loss: step 0 {losses[0]:.4f}, step 59 {losses[-1]:.4f}   (PyTorch reaches about 0.01)")
