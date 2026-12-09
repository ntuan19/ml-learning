"""Week H2 build: your needle trains MNIST, then measures its own curvature. SOLVED.

    python weeks/h2/build/starter.py --hw1 ~/ml-assignments/dlsys-hw1            # writes weeks/h2/build/out/
    python weeks/h2/build/evaluate.py --hw1 ~/ml-assignments/dlsys-hw1           # PASS/FAIL

You need a finished DLSys HW1 (all of `python3 -m pytest tests/hw1` green): this
file imports *your* needle from <hw1>/python and *your* parse_mnist, softmax_loss
and nn_epoch from <hw1>/apps/simple_ml.py. Nothing here re-implements an op or a
backward rule; every derivative comes from your engine. The four functions
marked TODO in the learner's copy are filled in below.

Outputs (in --out, default weeks/h2/build/out/):
    predictions.npy   (10000,) int64, argmax of relu(X_te @ W1) @ W2
    weights.npz       W1 (784, 400) and W2 (400, 10), float32, after the last epoch
    log.json          per-epoch timings, losses and errors, graph sizes, curvature, checks
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HIDDEN, EPOCHS, LR, BATCH = 400, 20, 0.2, 100   # HW0's train_nn run, the one the handout reports (1.89%)
N_CURV = 1000                                   # curvature batch: the first 1000 training images
SHARP_EPOCHS = (0, 1, 5, 10, 20)                # measure sharpness after these epochs (0 = at init)


def import_needle(hw1: Path):
    """Import needle and simple_ml from a DLSys HW1 checkout."""
    hw1 = Path(hw1).expanduser().resolve()
    for sub in ("apps", "python"):
        p = str(hw1 / sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    import needle as ndl
    import simple_ml
    return ndl, simple_ml


# ---------------------------------------------------------------------------
# TODO 1: graph size
# ---------------------------------------------------------------------------
def count_graph_nodes(t) -> int:
    """Number of distinct needle Values reachable from t through .inputs, t included.

    Iterative (no recursion: a leaked training graph can be 100,000 nodes deep).
    A leaf, such as a properly detached weight, has exactly 1.
    """
    seen, stack = set(), [t]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.extend(node.inputs)              # leaves have inputs == []
    return len(seen)


# ---------------------------------------------------------------------------
# TODO 2: Hessian-vector product by reverse-over-reverse (Pearlmutter 1994)
# ---------------------------------------------------------------------------
def hvp(ndl, loss_fn, params, vecs):
    """H v for the Hessian of loss_fn at params, using only your engine.

    Args:
        ndl: the needle module.
        loss_fn: maps needle Tensors (one per parameter) to a scalar needle Tensor.
        params: list of numpy arrays (the point).
        vecs: list of numpy arrays with the same shapes (the direction v).
    Returns:
        list of numpy float32 arrays, the blocks of H v.
    How: backward once to get the gradient g(w) as a needle graph that still depends
    on w (HW1 asked you to write every gradient() with needle ops for exactly this),
    then backward again through s(w) = sum_p <g_p(w), v_p>, a scalar whose gradient
    is H v. Never form H: it would have 317,600^2 entries here.
    """
    ws = [ndl.Tensor(np.asarray(p, dtype=np.float32), requires_grad=True) for p in params]
    loss_fn(*ws).backward()
    grads = [w.grad for w in ws]               # Tensors, still connected to ws
    s = None
    for g, v in zip(grads, vecs):
        term = ndl.summation(g * ndl.Tensor(np.asarray(v, dtype=np.float32), requires_grad=False))
        s = term if s is None else s + term
    s.backward()                               # overwrites w.grad with d<g, v>/dw = H v
    return [w.grad.numpy().astype(np.float32) for w in ws]


# ---------------------------------------------------------------------------
# TODO 3: forward mode from reverse mode (the transpose trick)
# ---------------------------------------------------------------------------
def jvp(ndl, f, x, v):
    """J v for f at x, from two reverse passes of your engine.

    Args:
        f: maps one needle Tensor to a needle Tensor of any shape.
        x, v: numpy arrays of the same shape.
    Returns:
        numpy array with the shape of f(x): the directional derivative J v.
    How: u -> J^T u is linear in a dummy cotangent u, and your engine builds it as a
    graph. Differentiate <J^T u, v> with respect to u: the result is J v. Two reverse
    passes, no forward-mode rules (Exercise 4 writes those by hand).
    """
    xt = ndl.Tensor(np.asarray(x, dtype=np.float32), requires_grad=True)
    y = f(xt)
    u = ndl.Tensor(np.zeros(y.shape, dtype=np.float32), requires_grad=True)   # any value works: J^T u is linear
    ndl.summation(y * u).backward()            # xt.grad = J^T u, as a graph through u
    ndl.summation(xt.grad * ndl.Tensor(np.asarray(v, dtype=np.float32), requires_grad=False)).backward()
    return u.grad.numpy()


# ---------------------------------------------------------------------------
# TODO 4: sharpness = top Hessian eigenvalue, by power iteration on HVPs
# ---------------------------------------------------------------------------
def sharpness(ndl, loss_fn, params, iters: int = 50, seed: int = 0) -> float:
    """Largest-magnitude eigenvalue of the Hessian of loss_fn at params (Rayleigh quotient).

    Start from a seeded Gaussian direction over all parameters jointly, normalize the
    concatenated vector, and repeat v <- Hv / ||Hv||. Return v^T H v for the final unit v.
    Call gc.collect() after each hvp: w.grad holds a graph that points back at w (a reference
    cycle), so without it memory climbs for the 50 iterations.
    """
    rng = np.random.default_rng(seed)
    v = [rng.standard_normal(np.shape(p)).astype(np.float32) for p in params]
    norm = math.sqrt(sum(float((b.astype(np.float64) ** 2).sum()) for b in v))
    v = [b / norm for b in v]
    lam = 0.0
    for _ in range(iters):
        Hv = hvp(ndl, loss_fn, params, v)
        gc.collect()                           # w.grad -> grad graph -> w is a cycle: free it now
        lam = sum(float((a.astype(np.float64) * b).sum()) for a, b in zip(v, Hv))   # v is unit
        norm = math.sqrt(sum(float((b.astype(np.float64) ** 2).sum()) for b in Hv))
        v = [b / norm for b in Hv]
    return lam


# ---------------------------------------------------------------------------
# Provided: data, the loss on a fixed batch, the experiments and main()
# ---------------------------------------------------------------------------
def one_hot(y: np.ndarray, k: int = 10) -> np.ndarray:
    Y = np.zeros((y.shape[0], k), dtype=np.float32)
    Y[np.arange(y.size), y] = 1.0
    return Y


def make_loss_fn(ndl, simple_ml, X: np.ndarray, y: np.ndarray):
    """(W1, W2) -> mean softmax loss of relu(X W1) W2 on a fixed batch, as a needle scalar."""
    Xt = ndl.Tensor(X, requires_grad=False)
    Yt = ndl.Tensor(one_hot(y), requires_grad=False)
    return lambda W1, W2: simple_ml.softmax_loss(ndl.relu(Xt @ W1) @ W2, Yt)


def logits(X, W1, W2, chunk: int = 10_000):
    """relu(X W1) W2, computed in chunks of rows to keep memory flat."""
    return np.concatenate([np.maximum(X[i:i + chunk] @ W1, 0) @ W2 for i in range(0, len(X), chunk)])


def error_and_loss(X, y, W1, W2):
    Z = logits(X, W1, W2).astype(np.float64)
    Z = Z - Z.max(axis=1, keepdims=True)
    lse = np.log(np.exp(Z).sum(axis=1))
    return float(np.mean(Z.argmax(axis=1) != y)), float(np.mean(lse - Z[np.arange(y.size), y]))


def self_checks(ndl, simple_ml) -> dict:
    """Compare jvp and hvp with central differences on small random problems (float32 engine)."""
    rng = np.random.default_rng(1)
    M = rng.standard_normal((6, 4)).astype(np.float32) / 2
    f = lambda t: ndl.log(ndl.summation(ndl.exp(t @ ndl.Tensor(M, requires_grad=False)), axes=(1,)))
    fnp = lambda a: np.log(np.exp(a.astype(np.float64) @ M).sum(axis=1))
    x, v = rng.standard_normal((5, 6)), rng.standard_normal((5, 6))
    eps = 1e-4
    fd = (fnp(x + eps * v) - fnp(x - eps * v)) / (2 * eps)
    jv = jvp(ndl, f, x, v)
    jvp_err = float(np.linalg.norm(jv - fd) / np.linalg.norm(fd))

    X, y = rng.random((40, 12)).astype(np.float32), rng.integers(0, 10, 40)
    W1, W2 = rng.standard_normal((12, 8)) / 3, rng.standard_normal((8, 10)) / 3
    loss_fn = make_loss_fn(ndl, simple_ml, X, y)
    V1, V2 = rng.standard_normal(W1.shape), rng.standard_normal(W2.shape)

    def grad64(a, b):   # exact gradient of the same loss in float64, to difference
        H = X @ a; R = np.maximum(H, 0); Z = R @ b
        P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        G2 = (P - one_hot(y)) / len(y)
        return [X.T @ ((G2 @ b.T) * (H > 0)), R.T @ G2]
    gp, gm = grad64(W1 + eps * V1, W2 + eps * V2), grad64(W1 - eps * V1, W2 - eps * V2)
    fd_h = np.concatenate([((a - b) / (2 * eps)).ravel() for a, b in zip(gp, gm)])
    hv = np.concatenate([h.ravel() for h in hvp(ndl, loss_fn, [W1, W2], [V1, V2])])
    hvp_err = float(np.linalg.norm(hv - fd_h) / np.linalg.norm(fd_h))
    return {"jvp_rel_err_vs_fd": jvp_err, "hvp_rel_err_vs_fd": hvp_err}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hw1", type=Path, default=Path("~/ml-assignments/dlsys-hw1"))
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args(argv)
    ndl, simple_ml = import_needle(args.hw1)
    data = Path(args.hw1).expanduser() / "data"
    X_tr, y_tr = simple_ml.parse_mnist(str(data / "train-images-idx3-ubyte.gz"), str(data / "train-labels-idx1-ubyte.gz"))
    X_te, y_te = simple_ml.parse_mnist(str(data / "t10k-images-idx3-ubyte.gz"), str(data / "t10k-labels-idx1-ubyte.gz"))
    args.out.mkdir(parents=True, exist_ok=True)

    np.random.seed(0)                          # HW0's train_nn initialization, exactly
    W1 = ndl.Tensor(np.random.randn(784, HIDDEN).astype(np.float32) / np.sqrt(HIDDEN))
    W2 = ndl.Tensor(np.random.randn(HIDDEN, 10).astype(np.float32) / np.sqrt(10))
    curv_loss = make_loss_fn(ndl, simple_ml, X_tr[:N_CURV], y_tr[:N_CURV])

    # Graph size of one minibatch step (forward + loss), before any training.
    probe = make_loss_fn(ndl, simple_ml, X_tr[:BATCH], y_tr[:BATCH])(W1, W2)
    log = {"config": {"hidden": HIDDEN, "epochs": args.epochs, "lr": LR, "batch": BATCH, "n_curv": N_CURV},
           "nodes_per_minibatch_loss": count_graph_nodes(probe), "epochs": [], "sharpness": {}}
    del probe

    def measure_sharpness(epoch):
        t = time.perf_counter()
        lam = sharpness(ndl, curv_loss, [W1.numpy(), W2.numpy()])
        log["sharpness"][str(epoch)] = lam
        print(f"  sharpness after epoch {epoch}: {lam:.4f}  (2/lr = {2 / LR:.1f}; {time.perf_counter() - t:.1f} s)")

    measure_sharpness(0)
    for epoch in range(1, args.epochs + 1):
        t = time.perf_counter()
        W1, W2 = simple_ml.nn_epoch(X_tr, y_tr, W1, W2, lr=LR, batch=BATCH)
        sec = time.perf_counter() - t
        gc.collect()
        w1, w2 = W1.numpy(), W2.numpy()
        tr_err, tr_loss = error_and_loss(X_tr, y_tr, w1, w2)
        te_err, te_loss = error_and_loss(X_te, y_te, w1, w2)
        row = {"epoch": epoch, "seconds": sec, "train_loss": tr_loss, "train_err": tr_err,
               "test_loss": te_loss, "test_err": te_err,
               "w1_nodes": count_graph_nodes(W1), "w2_nodes": count_graph_nodes(W2)}
        log["epochs"].append(row)
        print(f"epoch {epoch:2d}  {sec:5.1f} s  train loss {tr_loss:.5f}  test err {te_err:.4f}  W1 nodes {row['w1_nodes']}")
        if epoch in SHARP_EPOCHS:
            measure_sharpness(epoch)
    log["sharpness_final"] = log["sharpness"][str(args.epochs)] if str(args.epochs) in log["sharpness"] else None
    log["checks"] = self_checks(ndl, simple_ml)
    print("self-checks:", log["checks"])

    w1, w2 = W1.numpy().astype(np.float32), W2.numpy().astype(np.float32)
    np.save(args.out / "predictions.npy", logits(X_te, w1, w2).argmax(axis=1).astype(np.int64))
    np.savez(args.out / "weights.npz", W1=w1, W2=w2)
    (args.out / "log.json").write_text(json.dumps(log, indent=2))
    print(f"wrote {args.out}/predictions.npy, weights.npz, log.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
