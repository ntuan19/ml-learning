"""Debug drill D2: a deep ReLU MLP trained with hand-written backprop.

Setting: a 32 -> 128 x 6 -> 4 ReLU network (NumPy, manual forward and backward,
He initialization, plain SGD) classifies four Gaussian clusters that a linear
model separates easily.

Symptom: the loss starts at 1.3863 = ln 4 and is still 1.385 after 100 steps;
the accuracy is chance. A 10x larger learning rate gives the same numbers. The
gradient check (central differences) agrees with the backward pass, and the
same code with ONE hidden layer trains. Nothing crashes and nothing is nan.
Find the one silent bug and fix it.
Run `python weeks/w04/debug_deep_init.py` to see it.
"""
import numpy as np

SIZES = (32, 128, 128, 128, 128, 128, 128, 4)


def init_params(sizes=SIZES, seed=0):
    """He et al. (2015) initialization for ReLU layers, zero biases."""
    rng = np.random.default_rng(seed)
    params = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        std = 2.0 / fan_in  # He et al. eq. 10: (1/2) * fan_in * Var[w] = 1
        params.append((rng.normal(0.0, std, size=(fan_in, fan_out)), np.zeros(fan_out)))
    return params


def forward(params, X):
    """Returns logits and the cache of (input, pre-activation) per layer."""
    h, cache = X, []
    for i, (W, b) in enumerate(params):
        y = h @ W + b
        cache.append((h, y))
        h = np.maximum(y, 0.0) if i < len(params) - 1 else y
    return h, cache


def loss_and_grads(params, X, labels):
    logits, cache = forward(params, X)
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    n = len(labels)
    loss = -np.log(p[np.arange(n), labels]).mean()
    g = p.copy()
    g[np.arange(n), labels] -= 1.0
    g /= n                                       # dL/dlogits
    grads = [None] * len(params)
    for i in range(len(params) - 1, -1, -1):
        h, y = cache[i]
        if i < len(params) - 1:
            g = g * (y > 0)                      # through the ReLU
        grads[i] = (h.T @ g, g.sum(axis=0))
        g = g @ params[i][0].T
    return loss, grads


def make_data(n=256, d=32, k=4, seed=1):
    rng = np.random.default_rng(seed)
    centers = 3.0 * rng.normal(size=(k, d)) / np.sqrt(d)
    labels = rng.integers(0, k, size=n)
    return centers[labels] + 0.5 * rng.normal(size=(n, d)), labels


def train(steps=100, lr=0.1, seed=0):
    X, labels = make_data()
    params, losses = init_params(seed=seed), []
    for _ in range(steps):
        loss, grads = loss_and_grads(params, X, labels)
        params = [(W - lr * gW, b - lr * gb) for (W, b), (gW, gb) in zip(params, grads)]
        losses.append(loss)
    acc = (forward(params, X)[0].argmax(axis=1) == labels).mean()
    return params, np.array(losses), acc


if __name__ == "__main__":
    _, losses, acc = train()
    print(f"loss: step 0 {losses[0]:.4f}, step 99 {losses[-1]:.4f}; train accuracy {acc:.2f}")
