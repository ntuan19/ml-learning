"""Week 4 exercises: backprop from scratch.

Implement each function (and the Value class), then grade yourself:

    pytest weeks/w04 -q                  # all tests (exercises + debug drills)
    pytest weeks/w04 -k cross_entropy    # one exercise
    python check.py weeks/w04            # the gate

Rules: NumPy, SciPy and the standard library only (PyTorch appears in the tests as
the reference, not here). Read the docstring first: it states shapes, dtypes, the
source equation and the constraints. The exercises get harder as the numbers go up.
Lecture notes: weeks/w04/notes.md. Paper guides: papers/glorot-init.md, papers/he-init.md.
"""
from __future__ import annotations

import math  # noqa: F401  (Exercises 1 and 5)

import numpy as np
from scipy.special import erf  # noqa: F401  (Exercise 1)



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
    raise NotImplementedError("Exercise 1: gelu")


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
    raise NotImplementedError("Exercise 2: softmax_backward")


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
    raise NotImplementedError("Exercise 3: cross_entropy")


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
    raise NotImplementedError("Exercise 4: embedding_backward")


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

    def __init__(self, data: float):
        raise NotImplementedError("Exercise 5: Value (write the whole class)")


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
    raise NotImplementedError("Exercise 6: fan_in_fan_out")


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
    raise NotImplementedError("Exercise 6: init_weights")


# ---------------------------------------------------------------------------
# Exercise 7: forward and backward signal through a deep MLP
# ---------------------------------------------------------------------------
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
    raise NotImplementedError("Exercise 7: signal_propagation")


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
    raise NotImplementedError("Exercise 8: checkpointed_backward")
