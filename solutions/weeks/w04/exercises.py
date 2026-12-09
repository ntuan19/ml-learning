"""Week 4 reference solutions: backprop from scratch.

Each function matches the stub in weeks/w04/exercises.py. The comments mark the
lines that carry the idea; the docstrings are kept identical to the stubs.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import erf

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


# ---------------------------------------------------------------------------
# Exercise 1: GELU and its derivative (exact and tanh forms)
# ---------------------------------------------------------------------------
def gelu(x: np.ndarray, approximate: str = "none") -> tuple[np.ndarray, np.ndarray]:
    """GELU(x) = x * Phi(x), the activation of GPT-2, BERT and ViT, and its derivative.

    Args:
        x: float64 array of any shape.
        approximate: "none" for the exact form, Phi(x) = (1 + erf(x / sqrt(2))) / 2;
            "tanh" for 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x**3)))
            (Hendrycks & Gimpel 2016, section 2; the form GPT-2 used).
    Returns:
        (y, dy_dx), both with the shape and dtype of x. dy_dx is the elementwise
        derivative, so the backward pass is grad_x = grad_y * dy_dx.
    Constraints:
        Vectorized, and finite for |x| up to 1e4 (no overflow warnings, no nan).
        Matches torch.nn.functional.gelu(x, approximate=...) and its autograd.
    Notes: notes.md §4 (local derivatives).
    """
    if approximate == "none":
        cdf = 0.5 * (1.0 + erf(x / math.sqrt(2.0)))                 # Phi(x)
        pdf = np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)       # phi(x); underflows to 0, never overflows
        return x * cdf, cdf + x * pdf                               # product rule: Phi + x phi
    if approximate == "tanh":
        u = _SQRT_2_OVER_PI * (x + 0.044715 * x**3)
        t = np.tanh(u)                                              # saturates to +-1: no overflow
        du_dx = _SQRT_2_OVER_PI * (1.0 + 3 * 0.044715 * x * x)
        y = 0.5 * x * (1.0 + t)
        return y, 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du_dx
    raise ValueError(f"approximate must be 'none' or 'tanh', got {approximate!r}")


# ---------------------------------------------------------------------------
# Exercise 2: the softmax backward pass without the Jacobian
# ---------------------------------------------------------------------------
def softmax_backward(s: np.ndarray, grad_s: np.ndarray) -> np.ndarray:
    """Vector-Jacobian product of s = softmax(z) over the last axis.

    Args:
        s: (..., k) float64, the softmax OUTPUT saved by the forward pass.
        grad_s: (..., k) float64, dL/ds from the layer above.
    Returns:
        grad_z: (..., k) float64 with grad_z = J^T grad_s for each row, where
        J = diag(s) - s s^T (Week 1, Exercise 5).
    Constraints:
        Never build the (k, k) Jacobian: O(k) work and memory per row. This is the
        identity FlashAttention's backward pass uses (Week 10).
    Derivation: notes.md §5.1.
    """
    # J^T g = s * g - s (s . g): one dot product per row instead of a k x k matrix
    return s * (grad_s - np.sum(grad_s * s, axis=-1, keepdims=True))


# ---------------------------------------------------------------------------
# Exercise 3: cross-entropy with ignore_index and label smoothing
# ---------------------------------------------------------------------------
def cross_entropy(
    logits: np.ndarray,
    targets: np.ndarray,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Mean cross-entropy of softmax(logits) against integer targets, and its gradient.

    Args:
        logits: (..., C) float64 scores; the class axis is LAST (as in an LM's
            (batch, seq, vocab) output; PyTorch puts it at axis 1 instead).
        targets: (...) int class indices in [0, C), or ignore_index (padding).
        ignore_index: positions with this target add nothing to the loss or the gradient.
        label_smoothing: eps in [0, 1). The target distribution becomes
            q = (1 - eps) * onehot(target) + eps / C (Szegedy et al. 2016, section 7).
    Returns:
        (loss, dlogits): loss = mean over the N non-ignored positions of
        -sum_c q_c log softmax(logits)_c, as a Python float; dlogits has the shape of
        logits, equals (softmax(logits) - q) / N on kept rows and 0 on ignored rows.
        If every position is ignored, return (0.0, zeros) (PyTorch returns nan).
    Constraints:
        Stable for logits of size 1e4 (log-sum-exp with the max subtracted).
        No Python loops. Matches torch.nn.functional.cross_entropy forward and backward.
    Derivation: notes.md §5.2.
    """
    C = logits.shape[-1]
    z = logits.reshape(-1, C)
    t = np.asarray(targets).reshape(-1)
    keep = t != ignore_index
    n = int(keep.sum())
    if n == 0:
        return 0.0, np.zeros_like(logits)
    zs = z - z.max(axis=1, keepdims=True)                          # shift: exp never overflows
    logp = zs - np.log(np.exp(zs).sum(axis=1, keepdims=True))      # log-softmax, all finite
    q = np.full_like(z, label_smoothing / C)
    rows = np.flatnonzero(keep)
    q[rows, t[rows]] += 1.0 - label_smoothing                      # smoothed one-hot on kept rows
    loss = -(q[rows] * logp[rows]).sum() / n
    grad = (np.exp(logp) - q) / n                                  # d(-sum q log p)/dz = p - q
    grad[~keep] = 0.0                                              # padding sends no gradient
    return float(loss), grad.reshape(logits.shape)


# ---------------------------------------------------------------------------
# Exercise 4: the embedding backward pass (scatter-add)
# ---------------------------------------------------------------------------
def embedding_backward(
    ids: np.ndarray, grad_out: np.ndarray, num_embeddings: int, padding_idx: int | None = None
) -> np.ndarray:
    """Gradient of the embedding table for out = W[ids].

    Args:
        ids: (...) int token ids in [0, num_embeddings). Ids may repeat.
        grad_out: (..., D) float64, dL/dout.
        num_embeddings: V, the number of rows of W.
        padding_idx: if given, that row receives no gradient (as in torch.nn.Embedding).
    Returns:
        dW: (V, D) with the dtype of grad_out. Row v is the SUM of grad_out over every
        position whose id is v; rows that never appear are zero.
    Constraints:
        No Python loop over positions. Beware: `dW[ids] += g` with repeated ids keeps
        only one of the repeats (NumPy buffers fancy-index assignment). Use np.add.at,
        np.bincount or a one-hot matmul.
    Notes: notes.md §4 (a lookup is a one-hot matmul).
    """
    D = grad_out.shape[-1]
    dW = np.zeros((num_embeddings, D), dtype=grad_out.dtype)
    np.add.at(dW, np.asarray(ids).reshape(-1), grad_out.reshape(-1, D))   # unbuffered: repeats add up
    if padding_idx is not None:
        dW[padding_idx] = 0.0
    return dW


# ---------------------------------------------------------------------------
# Exercise 5: a scalar autograd engine (micrograd)
# ---------------------------------------------------------------------------
class Value:
    """A scalar that remembers how it was computed, so it can backpropagate.

    Build it after Karpathy's micrograd lecture, then make it robust:

        a, b = Value(2.0), Value(-3.0)
        c = (a * b + a ** 2).tanh()
        c.backward()          # now a.grad == dc/da and b.grad == dc/db

    Supports: v + w, v - w, v * w, v / w, -v, v ** p (p an int or float constant),
    the same operators with a plain number on either side (2 * v, 1 - v, 3 / v),
    and the methods v.exp(), v.log(), v.tanh(), v.relu() and v.backward().

    Attributes:
        data: float, the value computed in the forward pass.
        grad: float, d(root)/d(self) after root.backward(); starts at 0.0.
    backward():
        Sets self.grad = 1.0, then visits every node that self depends on in reverse
        topological order and adds its contribution to each input's grad.
        - A node used several times gets the SUM of the gradients from each use.
        - Leaf gradients accumulate across separate backward() calls, as in PyTorch
          (that is why training loops call zero_grad()).
        - Non-leaf nodes restart from 0 at every backward(): a node shared by two
          graphs must not carry the first call's gradient into the second
          (micrograd itself has this bug).
        - No recursion: a graph 10,000 nodes deep must work (Python's default
          recursion limit is 1,000).
        - relu has derivative 0 at exactly 0, as in PyTorch.
    Notes: notes.md §3 (the engine).
    """

    __slots__ = ("data", "grad", "_parents", "_local")

    def __init__(self, data: float, _parents: tuple = (), _local: tuple = ()):
        self.data = float(data)
        self.grad = 0.0
        self._parents = _parents      # the Values this one was computed from
        self._local = _local          # d(self)/d(parent) for each parent, fixed at forward time

    @staticmethod
    def _wrap(other) -> "Value":
        return other if isinstance(other, Value) else Value(other)

    def __add__(self, other):
        other = Value._wrap(other)
        return Value(self.data + other.data, (self, other), (1.0, 1.0))

    def __mul__(self, other):
        other = Value._wrap(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, p):
        assert isinstance(p, (int, float)), "only constant exponents"
        return Value(self.data**p, (self,), (p * self.data ** (p - 1),))

    def exp(self):
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def log(self):
        return Value(math.log(self.data), (self,), (1.0 / self.data,))

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, (self,), (1.0 - t * t,))               # derivative from the OUTPUT

    def relu(self):
        return Value(max(self.data, 0.0), (self,), (1.0 if self.data > 0 else 0.0,))

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-Value._wrap(other))

    def __truediv__(self, other):
        return self * Value._wrap(other) ** -1

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return Value._wrap(other) - self

    def __rtruediv__(self, other):
        return Value._wrap(other) / self

    def backward(self) -> None:
        # Iterative post-order DFS: a node is appended only after all its parents are.
        order, seen = [], set()
        stack = [(self, False)]
        while stack:
            node, parents_done = stack.pop()
            if parents_done:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if id(p) not in seen:
                    stack.append((p, False))
        for node in order:
            if node._parents:
                node.grad = 0.0                                # intermediates restart; leaves accumulate
        self.grad = 1.0
        for node in reversed(order):                           # consumers before producers
            for parent, local in zip(node._parents, node._local):
                parent.grad += local * node.grad               # += : every use contributes

    def __repr__(self) -> str:
        return f"Value(data={self.data:.6g}, grad={self.grad:.6g})"


# ---------------------------------------------------------------------------
# Exercise 6: fans and initializers (Glorot & Bengio 2010; He et al. 2015)
# ---------------------------------------------------------------------------
def fan_in_fan_out(shape: tuple[int, ...]) -> tuple[int, int]:
    """Fan-in and fan-out of a weight tensor in PyTorch's layout.

    Args:
        shape: (out_features, in_features) for a linear layer, or
            (out_channels, in_channels, *kernel) for a convolution.
    Returns:
        (fan_in, fan_out) = (in * receptive, out * receptive), where receptive is the
        product of the kernel sizes (1 for a linear layer).
    Raises:
        ValueError if len(shape) < 2.
    Notes: notes.md §7.4. The code reading (torch/nn/init.py) has the reference.
    """
    if len(shape) < 2:
        raise ValueError("fan-in and fan-out need a tensor with at least 2 dimensions")
    receptive = int(np.prod(shape[2:])) if len(shape) > 2 else 1   # each output sees k*k*c inputs
    return shape[1] * receptive, shape[0] * receptive


def init_weights(
    shape: tuple[int, ...],
    scheme: str,
    rng: np.random.Generator,
    a: float = 0.0,
    mode: str = "fan_in",
) -> np.ndarray:
    """Sample a weight tensor (PyTorch layout, see fan_in_fan_out) from a named scheme.

    Schemes (n_in, n_out = fan_in_fan_out(shape)):
        "glorot_uniform": U(-b, b), b = sqrt(6 / (n_in + n_out))    Glorot & Bengio eq. 16
        "glorot_normal":  N(0, 2 / (n_in + n_out))                  Glorot & Bengio eq. 12
        "he_normal":      N(0, 2 / ((1 + a^2) n)), n = n_in if mode == "fan_in" else n_out
                                                                    He et al. eqs. 10, 14, 15
        "he_uniform":     U(-b, b) with the he_normal variance, b = sqrt(3) * std
        "lecun_normal":   N(0, 1 / n_in)
        "pytorch_default": U(-1/sqrt(n_in), 1/sqrt(n_in)), what nn.Linear does by default
    Args:
        shape: weight shape, at least 2-D.
        scheme: one of the names above.
        rng: the generator to draw from (use rng.normal / rng.uniform).
        a: negative slope of the leaky ReLU / PReLU that follows (He schemes only).
        mode: "fan_in" (preserve forward variance) or "fan_out" (backward), He schemes only.
    Returns:
        float64 array of the given shape.
    Notes: notes.md §7; papers/glorot-init.md and papers/he-init.md.
    """
    n_in, n_out = fan_in_fan_out(shape)
    if scheme in ("he_normal", "he_uniform"):
        if mode not in ("fan_in", "fan_out"):
            raise ValueError(f"mode must be 'fan_in' or 'fan_out', got {mode!r}")
        n = n_in if mode == "fan_in" else n_out
        std = math.sqrt(2.0 / ((1.0 + a * a) * n))                   # 1/2 (1 + a^2) n Var[w] = 1
        if scheme == "he_normal":
            return rng.normal(0.0, std, size=shape)
        b = math.sqrt(3.0) * std                                      # Var U(-b, b) = b^2 / 3
        return rng.uniform(-b, b, size=shape)
    if scheme == "glorot_uniform":
        b = math.sqrt(6.0 / (n_in + n_out))                           # Var = b^2/3 = 2/(n_in + n_out)
        return rng.uniform(-b, b, size=shape)
    if scheme == "glorot_normal":
        return rng.normal(0.0, math.sqrt(2.0 / (n_in + n_out)), size=shape)
    if scheme == "lecun_normal":
        return rng.normal(0.0, math.sqrt(1.0 / n_in), size=shape)
    if scheme == "pytorch_default":
        b = 1.0 / math.sqrt(n_in)                                     # kaiming_uniform_(a=sqrt(5))
        return rng.uniform(-b, b, size=shape)
    raise ValueError(f"unknown scheme {scheme!r}")


# ---------------------------------------------------------------------------
# Exercise 7: forward and backward signal through a deep MLP
# ---------------------------------------------------------------------------
def _act(y: np.ndarray, activation: str) -> np.ndarray:
    if activation == "relu":
        return np.maximum(y, 0.0)
    if activation == "tanh":
        return np.tanh(y)
    if activation == "linear":
        return y
    raise ValueError(f"unknown activation {activation!r}")


def _act_grad(y: np.ndarray, activation: str) -> np.ndarray:
    """f'(y), evaluated at the pre-activation y."""
    if activation == "relu":
        return (y > 0).astype(y.dtype)
    if activation == "tanh":
        return 1.0 - np.tanh(y) ** 2
    return np.ones_like(y)


def signal_propagation(
    x: np.ndarray, weights: list[np.ndarray], grad_out: np.ndarray, activation: str = "relu"
) -> dict:
    """Forward and backward pass of a bias-free MLP, with per-layer variance statistics.

    The network (CS231n layout, weights are (n_in, n_out)):
        h_0 = x;  y_l = h_{l-1} @ W_l  for l = 1..L;  h_l = f(y_l) for l < L.
        The output is y_L (no activation on the last layer).
    The backward pass starts from grad_out = dLoss/dy_L, i.e. Loss = sum(y_L * grad_out).

    Args:
        x: (B, n_0) float64.
        weights: list of L arrays, W_l of shape (n_{l-1}, n_l).
        grad_out: (B, n_L) float64.
        activation: "relu", "tanh" or "linear".
    Returns:
        dict with
          "y_var":      (L,) array, np.var(y_l) over all its entries (population variance)
          "grad_y_var": (L,) array, np.var(dLoss/dy_l)
          "grad_W":     list of L arrays, dLoss/dW_l, each with W_l's shape
          "grad_x":     (B, n_0), dLoss/dx
    Constraints: one forward and one backward pass, no autograd, no loop over samples.
    Paper: He et al. eqs. 7-9 (forward) and 11-13 (backward); Glorot & Bengio eqs. 5-7.
    Derivation: notes.md §6 and §7.
    """
    hs, ys = [x], []
    for l, W in enumerate(weights):
        y = hs[-1] @ W
        ys.append(y)
        if l < len(weights) - 1:
            hs.append(_act(y, activation))
    grad_W = [None] * len(weights)
    grad_y = [None] * len(weights)
    g = grad_out                                            # dLoss/dy_L
    for l in range(len(weights) - 1, -1, -1):
        grad_y[l] = g
        grad_W[l] = hs[l].T @ g                             # dW = h_{l-1}^T delta_l
        g_h = g @ weights[l].T                              # dLoss/dh_{l-1}
        g = g_h * _act_grad(ys[l - 1], activation) if l > 0 else g_h   # through f'(y_{l-1})
    return {
        "y_var": np.array([y.var() for y in ys]),
        "grad_y_var": np.array([gy.var() for gy in grad_y]),
        "grad_W": grad_W,
        "grad_x": g,
    }


# ---------------------------------------------------------------------------
# Exercise 8: activation checkpointing (Chen et al. 2016)
# ---------------------------------------------------------------------------
def checkpointed_backward(
    x: np.ndarray,
    weights: list[np.ndarray],
    grad_out: np.ndarray,
    every: int,
    activation: str = "relu",
) -> tuple[list[np.ndarray], np.ndarray]:
    """The gradients of Exercise 7's network, storing only every `every`-th activation.

    Forward: run all L layers, but keep only the inputs of layers 0, every, 2*every, ...
    (the checkpoints) and drop everything else. Backward: for each segment, last to
    first, recompute the segment's activations from its checkpoint, backpropagate
    through it, and free them before moving to the previous segment.

    Args:
        x, weights, grad_out, activation: as in signal_propagation.
        every: segment length k >= 1. The peak is about L/k checkpoints plus the
            2k arrays (h and y per layer) of one recomputed segment, minimized near
            k = sqrt(L/2): O(sqrt(L)) memory instead of O(L).
    Returns:
        (grad_W, grad_x), equal to signal_propagation's (to rounding).
    Constraints:
        Peak memory must really drop: the test measures it with tracemalloc, and for
        L = 32, k = 4 it must be under 40% of the peak of plain backprop. Never hold
        more than one segment's activations at a time.
    Paper: Chen, Xu, Zhang and Guestrin, "Training Deep Nets with Sublinear Memory
    Cost" (2016), section 4.3. Notes: notes.md §8.
    """
    L = len(weights)
    last = L - 1
    checkpoints = {}                                        # layer index -> input of that layer
    h = x
    for l, W in enumerate(weights):
        if l % every == 0:
            checkpoints[l] = h                              # keep only segment inputs
        y = h @ W
        h = _act(y, activation) if l < last else y          # previous h is dropped here
    del h, y
    grad_W = [None] * L
    g = grad_out                                            # dLoss/dy at the end of the segment
    for start in sorted(checkpoints, reverse=True):
        stop = min(start + every, L)
        hs, ys = [checkpoints.pop(start)], []               # recompute this segment only
        for l in range(start, stop):
            ys.append(hs[-1] @ weights[l])
            if l < stop - 1:
                hs.append(_act(ys[-1], activation))
        for i in range(stop - start - 1, -1, -1):           # backprop through the segment
            l = start + i
            grad_W[l] = hs[i].T @ g
            g_h = g @ weights[l].T                          # dLoss/dh_{l-1}
            if l == 0:
                g = g_h
            elif i > 0:
                g = g_h * _act_grad(ys[i - 1], activation)
            else:                                           # crossing into the previous segment:
                h_in = hs[0]                                # the checkpoint is h = f(y_{l-1}), and
                if activation == "relu":                    # f' can be read off the output:
                    g = g_h * (h_in > 0)                    # relu' = 1[h > 0]
                elif activation == "tanh":
                    g = g_h * (1.0 - h_in**2)               # tanh' = 1 - h^2
                else:
                    g = g_h
        del hs, ys                                          # free the segment before the next one
    return grad_W, g
