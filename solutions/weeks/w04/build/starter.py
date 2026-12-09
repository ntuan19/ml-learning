"""Week 4 build: a NumPy autograd engine that trains an MNIST MLP to >= 98% test accuracy.

    python weeks/w04/build/starter.py download     # MNIST into build/out/mnist (about 11 MB, MD5-checked)
    python weeks/w04/build/starter.py gradcheck    # your engine against central differences
    python weeks/w04/build/starter.py train        # 784-512-256-10 MLP -> out/mlp.npz and out/log.json
    python weeks/w04/build/starter.py ablate       # init ablation on a 10-layer MLP -> out/log.json
    python weeks/w04/build/starter.py all          # all of the above
    python weeks/w04/build/evaluate.py             # the grade

Fill in every TODO (each raises NotImplementedError until you do). The data
loading, the training loop, the experiments and saving are done for you. Rules:
NumPy and the standard library only; evaluate.py checks that this file never
imports torch. Handout: weeks/w04/build/BUILD.md.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MEAN, STD = 0.1307, 0.3081          # MNIST pixel statistics; evaluate.py normalizes the same way

# ---------------------------------------------------------------------------
# Part 1: the engine
# ---------------------------------------------------------------------------


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum grad down to `shape`, undoing NumPy broadcasting (notes.md §4.2).

    Broadcasting prepends axes and stretches size-1 axes. The gradient of a
    stretched input is the SUM over the copies, so: sum away the extra leading
    axes, then sum (keepdims) over every axis where shape has size 1.
    """
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)                                   # leading axes broadcasting added
    for axis, n in enumerate(shape):
        if n == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)             # size-1 axes it stretched
    return grad


class Tensor:
    """An n-d array that records the operations applied to it, so it can backpropagate.

    t.data: np.ndarray (floats keep their dtype; ints and lists become float64).
    t.grad: np.ndarray of t.data's shape after backward(), else None.
    Each op returns a new Tensor holding its parents and a closure `_backward`
    that adds the op's vector-Jacobian product into the parents' .grad.
    """

    def __init__(self, data, requires_grad: bool = False, _parents: tuple = ()):
        data = np.asarray(data)
        self.data = data if np.issubdtype(data.dtype, np.floating) else data.astype(np.float64)
        self.grad = None
        self.requires_grad = requires_grad
        self._parents = _parents
        self._backward = lambda: None

    @property
    def shape(self):
        return self.data.shape

    def _accumulate(self, g: np.ndarray) -> None:
        g = unbroadcast(g, self.data.shape)
        self.grad = g.copy() if self.grad is None else self.grad + g   # += : a node used twice gets both

    def _lift(self, other) -> "Tensor":
        """Wrap a plain number as a constant Tensor of OUR dtype (so 0.5 * x stays float32)."""
        return other if isinstance(other, Tensor) else Tensor(np.asarray(other, dtype=self.data.dtype))

    # --- elementwise ops --------------------------------------------------
    def __add__(self, other):
        other = self._lift(other)
        out = Tensor(self.data + other.data, _parents=(self, other))

        def _backward():
            self._accumulate(out.grad)
            other._accumulate(out.grad)
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = self._lift(other)
        out = Tensor(self.data * other.data, _parents=(self, other))

        def _backward():
            self._accumulate(out.grad * other.data)
            other._accumulate(out.grad * self.data)
        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-self._lift(other))

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return self._lift(other) - self

    def __matmul__(self, other):
        """2-D @ 2-D only: (n, k) @ (k, m)."""
        other = self._lift(other)
        out = Tensor(self.data @ other.data, _parents=(self, other))

        def _backward():
            self._accumulate(out.grad @ other.data.T)             # dA = G B^T
            other._accumulate(self.data.T @ out.grad)             # dB = A^T G
        out._backward = _backward
        return out

    def relu(self):
        out = Tensor(np.maximum(self.data, 0.0), _parents=(self,))

        def _backward():
            self._accumulate(out.grad * (self.data > 0))          # 0 at exactly 0, as in PyTorch
        out._backward = _backward
        return out

    def tanh(self):
        t = np.tanh(self.data)
        out = Tensor(t, _parents=(self,))

        def _backward():
            self._accumulate(out.grad * (1.0 - t * t))            # from the saved output
        out._backward = _backward
        return out

    # --- reductions ---------------------------------------------------------
    def sum(self, axis=None, keepdims: bool = False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), _parents=(self,))

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)                       # put the summed axis back
            self._accumulate(np.broadcast_to(g, self.data.shape))
        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims: bool = False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    # --- backward -------------------------------------------------------------
    def backward(self, grad: np.ndarray | None = None) -> None:
        """Reverse-mode sweep from this tensor. grad defaults to 1 for a scalar."""
        order, seen, stack = [], set(), [(self, False)]
        while stack:                                              # iterative post-order DFS
            node, done = stack.pop()
            if done:
                order.append(node)
            elif id(node) not in seen:
                seen.add(id(node))
                stack.append((node, True))
                stack.extend((p, False) for p in node._parents if id(p) not in seen)
        for node in order:
            if node is not self and node._parents:
                node.grad = None                                  # intermediates restart each sweep
        self.grad = np.ones_like(self.data) if grad is None else np.asarray(grad, dtype=self.data.dtype)
        for node in reversed(order):                              # consumers before producers
            if node.grad is not None:
                node._backward()


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean softmax cross-entropy over the batch, fused: one node, gradient (p - onehot) / N.

    logits: Tensor (N, C). targets: int array (N,). Returns a scalar Tensor.
    Stable for any logits (subtract the row max). Exercise 3 without the options.
    """
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    n = len(targets)
    out = Tensor(-logp[np.arange(n), targets].mean(), _parents=(logits,))

    def _backward():
        g = np.exp(logp)
        g[np.arange(n), targets] -= 1.0
        logits._accumulate(g * (out.grad / n))
    out._backward = _backward
    return out


# ---------------------------------------------------------------------------
# Part 2: layers and the optimizer
# ---------------------------------------------------------------------------


def init_weight(n_in: int, n_out: int, scheme: str, rng: np.random.Generator, dtype=np.float32) -> np.ndarray:
    """(n_in, n_out) weights. "he": N(0, 2/n_in). "pytorch_default": U(+-1/sqrt(n_in)).
    "std=<s>": N(0, s^2), for example "std=0.01". (Exercise 6, in the (in, out) layout.)"""
    if scheme == "he":
        w = rng.normal(0.0, math.sqrt(2.0 / n_in), size=(n_in, n_out))
    elif scheme == "pytorch_default":
        b = 1.0 / math.sqrt(n_in)
        w = rng.uniform(-b, b, size=(n_in, n_out))
    elif scheme.startswith("std="):
        w = rng.normal(0.0, float(scheme[4:]), size=(n_in, n_out))
    else:
        raise ValueError(f"unknown init {scheme!r}")
    return w.astype(dtype)


class Linear:
    """y = x @ W + b with W (n_in, n_out) and b (n_out,), both trainable."""

    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator, init: str = "he", dtype=np.float32):
        self.W = Tensor(init_weight(n_in, n_out, init, rng, dtype), requires_grad=True)
        self.b = Tensor(np.zeros(n_out, dtype=dtype), requires_grad=True)

    def __call__(self, x: Tensor) -> Tensor:
        return x @ self.W + self.b                                # b broadcasts over the batch

    def parameters(self) -> list[Tensor]:
        return [self.W, self.b]


class MLP:
    """ReLU between layers, none after the last. sizes = (784, 512, 256, 10) for example."""

    def __init__(self, sizes, rng: np.random.Generator, init: str = "he", dtype=np.float32):
        self.layers = [Linear(m, n, rng, init, dtype) for m, n in zip(sizes[:-1], sizes[1:])]

    def __call__(self, x: Tensor) -> Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = x.relu()
        return x

    def parameters(self) -> list[Tensor]:
        return [p for layer in self.layers for p in layer.parameters()]

    def state_dict(self) -> dict[str, np.ndarray]:
        out = {}
        for i, layer in enumerate(self.layers):
            out[f"W{i}"], out[f"b{i}"] = layer.W.data, layer.b.data
        return out


class SGD:
    """SGD with heavy-ball momentum and L2 weight decay added to the gradient (CS231n's sgd_momentum):
    v = mu * v - lr * (grad + wd * w);  w = w + v.  Weight decay applies to 2-D weights only."""

    def __init__(self, params: list[Tensor], lr: float, momentum: float = 0.9, weight_decay: float = 0.0):
        self.params, self.lr, self.mu, self.wd = params, lr, momentum, weight_decay
        self.v = [np.zeros_like(p.data) for p in params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def step(self) -> None:
        for p, v in zip(self.params, self.v):
            if p.grad is None:
                continue
            g = p.grad + self.wd * p.data if p.data.ndim == 2 else p.grad
            v *= self.mu
            v -= self.lr * g                                      # in place: v is the stored buffer
            p.data += v


# ---------------------------------------------------------------------------
# Part 3: data (done for you)
# ---------------------------------------------------------------------------
MNIST_FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
MIRRORS = ["https://ossci-datasets.s3.amazonaws.com/mnist/", "https://storage.googleapis.com/cvdf-datasets/mnist/"]


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def download_mnist(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, md5 in MNIST_FILES.items():
        path = data_dir / name
        if path.exists() and _md5(path) == md5:
            continue
        for mirror in MIRRORS:
            try:
                urllib.request.urlretrieve(mirror + name, path)
            except OSError as err:
                print(f"  {mirror}{name}: {err}")
                continue
            if _md5(path) == md5:
                print(f"  downloaded {name}")
                break
            path.unlink()
        else:
            raise RuntimeError(f"could not download {name} with MD5 {md5}")


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    ndim = raw[3]
    dims = np.frombuffer(raw, dtype=">u4", count=ndim, offset=4)
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(tuple(int(d) for d in dims))


def load_mnist(data_dir: Path):
    """Returns (X_train, y_train, X_test, y_test): X float32 (n, 784) normalized as
    (pixel / 255 - 0.1307) / 0.3081, y int64. Checks the MD5 of every file first."""
    for name, md5 in MNIST_FILES.items():
        if not (data_dir / name).exists() or _md5(data_dir / name) != md5:
            raise FileNotFoundError(f"{data_dir / name} missing or corrupt: run `starter.py download`")

    def images(name):
        return ((_read_idx(data_dir / name).reshape(-1, 784) / 255.0 - MEAN) / STD).astype(np.float32)

    def labels(name):
        return _read_idx(data_dir / name).astype(np.int64)

    return (images("train-images-idx3-ubyte.gz"), labels("train-labels-idx1-ubyte.gz"),
            images("t10k-images-idx3-ubyte.gz"), labels("t10k-labels-idx1-ubyte.gz"))


# ---------------------------------------------------------------------------
# Part 4: training and experiments (done for you, once Parts 1-2 work)
# ---------------------------------------------------------------------------


def accuracy(model: MLP, X: np.ndarray, y: np.ndarray, batch: int = 2000) -> float:
    hits = 0
    for i in range(0, len(X), batch):
        hits += int((model(Tensor(X[i:i + batch])).data.argmax(axis=1) == y[i:i + batch]).sum())
    return hits / len(X)


def train(model: MLP, X, y, X_val, y_val, epochs: int, lr: float, batch: int = 128,
          weight_decay: float = 0.0, seed: int = 0, log_every: int = 1):
    """Minibatch SGD with momentum 0.9 and a cosine learning-rate schedule. Returns the history."""
    rng = np.random.default_rng(seed)
    opt = SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    steps, step, history = epochs * (len(X) // batch), 0, []
    for epoch in range(epochs):
        t0, losses = time.perf_counter(), []
        perm = rng.permutation(len(X))
        for i in range(0, len(X) - batch + 1, batch):
            idx = perm[i:i + batch]
            opt.lr = 0.5 * lr * (1.0 + math.cos(math.pi * step / steps))
            loss = cross_entropy(model(Tensor(X[idx])), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.data))
            step += 1
        row = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)),
               "val_acc": accuracy(model, X_val, y_val), "seconds": time.perf_counter() - t0}
        history.append(row)
        if (epoch + 1) % log_every == 0:
            print(f"  epoch {row['epoch']:2d}  loss {row['train_loss']:.4f}  val acc {row['val_acc']:.4f}  "
                  f"{row['seconds']:.1f} s")
    return history


def gradcheck(seed: int = 0) -> float:
    """Max relative error of the engine's gradients against central differences (float64)."""
    rng = np.random.default_rng(seed)
    model = MLP((6, 5, 4, 3), rng, dtype=np.float64)
    x, y = rng.normal(size=(7, 6)), rng.integers(0, 3, size=7)

    def f():
        h = model(Tensor(x))
        return float((cross_entropy(h, y) + (h.tanh() * h).mean()).data)   # reuse + tanh + mean

    h = model(Tensor(x))
    for p in model.parameters():
        p.grad = None
    (cross_entropy(h, y) + (h.tanh() * h).mean()).backward()
    worst = 0.0
    for p in model.parameters():
        for idx in np.ndindex(p.data.shape):
            old = p.data[idx]
            p.data[idx] = old + 1e-6
            up = f()
            p.data[idx] = old - 1e-6
            down = f()
            p.data[idx] = old
            num = (up - down) / 2e-6
            worst = max(worst, abs(num - p.grad[idx]) / max(abs(num) + abs(p.grad[idx]), 1e-8))
    return worst


def init_ablation(X, y, X_val, y_val, seed: int = 0) -> dict:
    """784 -> 256 x 9 -> 10 ReLU MLP (10 layers): per-layer pre-activation std at init, then 1 epoch."""
    sizes = (784,) + (256,) * 9 + (10,)
    results = {}
    for init in ("he", "pytorch_default", "std=0.01", "std=1.0"):
        model = MLP(sizes, np.random.default_rng(seed), init=init)
        h, stds = Tensor(X[:512]), []
        for i, layer in enumerate(model.layers):
            h = layer(h)
            stds.append(float(h.data.std()))
            if i < len(model.layers) - 1:
                h = h.relu()
        with np.errstate(all="ignore"):                            # std=1.0 overflows on purpose
            hist = train(model, X, y, X_val, y_val, epochs=1, lr=0.02, seed=seed, log_every=10**9)
        results[init] = {"preact_std": stds, "train_loss": hist[0]["train_loss"], "val_acc": hist[0]["val_acc"]}
        print(f"  {init:16s} logit std at init {stds[-1]:9.3g}   1-epoch val acc {hist[0]['val_acc']:.4f}")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["download", "gradcheck", "train", "ablate", "all"])
    ap.add_argument("--out", type=Path, default=HERE / "out", help="output folder (gitignored)")
    ap.add_argument("--data", type=Path, default=None, help="MNIST folder (default: OUT/mnist)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.05)
    args = ap.parse_args(argv)
    out, data = args.out, args.data or args.out / "mnist"
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}

    if args.cmd in ("download", "all"):
        download_mnist(data)
    if args.cmd in ("gradcheck", "all"):
        log["gradcheck_max_rel_error"] = gradcheck()
        print(f"gradcheck: max relative error {log['gradcheck_max_rel_error']:.2e}")
    if args.cmd in ("train", "ablate", "all"):
        X, y, X_test, y_test = load_mnist(data)
        X_tr, y_tr, X_val, y_val = X[:55000], y[:55000], X[55000:], y[55000:]
    if args.cmd in ("train", "all"):
        sizes = (784, 512, 256, 10)
        model = MLP(sizes, np.random.default_rng(0))
        t0 = time.perf_counter()
        hist = train(model, X_tr, y_tr, X_val, y_val, epochs=args.epochs, lr=args.lr, weight_decay=5e-4)
        secs = time.perf_counter() - t0
        n_params = sum(p.data.size for p in model.parameters())
        steps = args.epochs * (len(X_tr) // 128)
        np.savez(out / "mlp.npz", **model.state_dict())
        log["train"] = {"sizes": sizes, "epochs": args.epochs, "lr": args.lr, "batch": 128, "weight_decay": 5e-4,
                        "history": hist, "seconds": secs, "params": n_params,
                        "ms_per_step": 1000 * secs / steps,
                        "gflops_per_s": 6 * n_params * 128 * steps / secs / 1e9}   # ~6 N FLOPs per sample
        print(f"train: {secs:.0f} s, {log['train']['ms_per_step']:.1f} ms/step, "
              f"{log['train']['gflops_per_s']:.1f} GFLOP/s; final val acc {hist[-1]['val_acc']:.4f}")
    if args.cmd in ("ablate", "all"):
        log["init_ablation"] = init_ablation(X_tr, y_tr, X_val, y_val)
    log_path.write_text(json.dumps(log, indent=2))
    print(f"wrote {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
