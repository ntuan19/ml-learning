"""Debug drill D2 (fixed): a deep ReLU MLP trained with hand-written backprop.

Setting: a 32 -> 128 x 6 -> 4 ReLU network (NumPy, manual forward and backward,
He initialization, plain SGD) classifies four Gaussian clusters that a linear
model separates easily.

The bug: `std = 2.0 / fan_in` sets the STANDARD DEVIATION to 2/n, but He et al.'s
eq. 10, (1/2) n Var[w] = 1, fixes the VARIANCE at 2/n, so std = sqrt(2/n).
With n = 128 the weights are 8x too small (std 0.0156 instead of 0.125), and by
eq. 8, Var[y_l] = (1/2) n_l Var[w_l] Var[y_{l-1}], every ReLU layer multiplies the
signal's variance by (1/2) * 128 * (2/128)^2 = 1/64. After six of them the logits
have a standard deviation near 1e-6: the softmax is uniform (loss ln 4), and
every weight gradient, which is (layer input)^T (backward signal), is either
scaled by a vanished activation or by a vanished backward signal. Only the
output bias learns the class frequencies, which takes the loss from 1.3863 to
1.385. The backward pass is correct, which is why the gradient check passes: the
gradients really are that small. A learning-rate increase cannot fix a product
of vanishing factors. Fix: std = np.sqrt(2.0 / fan_in); the pre-activation std
then stays near 1 in every layer and the loss reaches 0.002 in 100 steps.
"""
import numpy as np

SIZES = (32, 128, 128, 128, 128, 128, 128, 4)


def init_params(sizes=SIZES, seed=0):
    """He et al. (2015) initialization for ReLU layers, zero biases."""
    rng = np.random.default_rng(seed)
    params = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        std = np.sqrt(2.0 / fan_in)  # FIX: eq. 10 fixes the VARIANCE at 2/fan_in, so std = sqrt(2/fan_in)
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
