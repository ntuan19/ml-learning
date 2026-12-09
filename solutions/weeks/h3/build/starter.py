"""Week H3 build: your needle trains an MLP-ResNet on MNIST on its own NDArray backend.

    python weeks/h3/build/starter.py --hw3 ~/ml-assignments/dlsys-hw3                 # C++ CPU backend
    python weeks/h3/build/starter.py --hw3 ~/ml-assignments/dlsys-hw3 --device cuda   # on a Colab T4
    python weeks/h3/build/evaluate.py --hw3 ~/ml-assignments/dlsys-hw3                # PASS/FAIL

You need a finished DLSys HW3 (its CPU tests green, `make` run) with your HW2
library ported into it (BUILD.md, "Port HW2 onto HW3"). This file imports *your*
needle from <hw3>/python with NEEDLE_BACKEND=nd, so every op runs through your
NDArray class and your compiled kernels. Nothing here re-implements a layer, an
op or an optimizer. Fill in the three functions marked TODO, then run it.

Outputs (in --out, default weeks/h3/build/out/):
    predictions.npy   (10000,) int64 test-set predictions, from your model in eval mode
    weights.npz       every Linear and BatchNorm1d array, in model order (export_state)
    log.json          backend, device, array type, per-epoch time/loss/error, kernel benchmarks
"""
import argparse
import gzip
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HIDDEN, BLOCKS, DROP = 100, 3, 0.1            # HW2's MLPResNet defaults
EPOCHS, BATCH, LR, WD = 5, 100, 1e-3, 1e-3    # HW2's train_mnist defaults, but 5 epochs


def import_needle(hw3: Path):
    """Import needle from a DLSys HW3 checkout, forcing the NDArray backend."""
    os.environ["NEEDLE_BACKEND"] = "nd"   # must be set before the first `import needle`
    p = str(Path(hw3).expanduser().resolve() / "python")
    if p not in sys.path:
        sys.path.insert(0, p)
    import needle as ndl
    import needle.nn as nn
    from needle import backend_ndarray as nd
    return ndl, nn, nd


def read_mnist(images: Path, labels: Path):
    with gzip.open(images) as f:
        _, n, r, c = struct.unpack(">IIII", f.read(16))
        X = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, r * c).astype(np.float32) / np.float32(255)
    with gzip.open(labels) as f:
        struct.unpack(">II", f.read(8))
        y = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)
    return X, y


# ---------------------------------------------------------------------------
# TODO 1: the model, with every parameter on `device`
# ---------------------------------------------------------------------------
def build_model(ndl, nn, device):
    """HW2's MLPResNet(784, hidden_dim=100, num_blocks=3, num_classes=10, BatchNorm1d, drop_prob=0.1).

    Linear(784, 100) -> ReLU -> 3 x ResidualBlock(100, 50) -> Linear(100, 10), where
    ResidualBlock(dim, h) = Sequential(Residual(Sequential(Linear(dim, h), BatchNorm1d(h), ReLU(),
    Dropout(p), Linear(h, dim), BatchNorm1d(dim))), ReLU()).
    Pass device=device to every Linear and BatchNorm1d: HW2's apps/mlp_resnet.py does not,
    and its parameters would land on the default device instead.
    """
    def residual_block(dim, h):
        body = nn.Sequential(
            nn.Linear(dim, h, device=device), nn.BatchNorm1d(h, device=device), nn.ReLU(),
            nn.Dropout(DROP), nn.Linear(h, dim, device=device), nn.BatchNorm1d(dim, device=device),
        )
        return nn.Sequential(nn.Residual(body), nn.ReLU())

    return nn.Sequential(
        nn.Linear(784, HIDDEN, device=device), nn.ReLU(),
        *[residual_block(HIDDEN, HIDDEN // 2) for _ in range(BLOCKS)],
        nn.Linear(HIDDEN, 10, device=device),
    )


# ---------------------------------------------------------------------------
# TODO 2: one training epoch
# ---------------------------------------------------------------------------
def train_epoch(ndl, nn, model, opt, X, y, device, rng, batch=BATCH):
    """One pass over (X, y) in a fresh random order; returns (mean loss, error rate).

    Every minibatch: wrap it as ndl.Tensor(..., device=device, requires_grad=False)
    (never a bare ndl.Tensor(numpy_array): under NEEDLE_BACKEND=nd that falls back to a
    device the NDArray backend does not know), forward, nn.SoftmaxLoss, opt.reset_grad(),
    backward, opt.step(). Accumulate loss and errors as Python floats, from .numpy().
    """
    model.train()
    loss_fn = nn.SoftmaxLoss()
    order = rng.permutation(len(X))
    total_loss, errors = 0.0, 0
    for s in range(0, len(X), batch):
        idx = order[s:s + batch]
        xb = ndl.Tensor(X[idx], device=device, requires_grad=False)
        yb = ndl.Tensor(y[idx].astype(np.float32), device=device, requires_grad=False)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        opt.reset_grad()
        loss.backward()
        opt.step()
        total_loss += float(np.asarray(loss.numpy()).item()) * len(idx)
        errors += int((logits.numpy().argmax(axis=1) != y[idx]).sum())
    return total_loss / len(X), errors / len(X)


# ---------------------------------------------------------------------------
# TODO 3: predictions in eval mode
# ---------------------------------------------------------------------------
def predict(ndl, model, X, device, batch=1000):
    """(len(X),) int64 argmax predictions with the model in eval mode (BatchNorm uses running stats)."""
    model.eval()
    out = []
    for s in range(0, len(X), batch):
        logits = model(ndl.Tensor(X[s:s + batch], device=device, requires_grad=False))
        out.append(logits.numpy().argmax(axis=1))
    return np.concatenate(out).astype(np.int64)


# ---------------------------------------------------------------------------
# Provided: export, kernel benchmarks, the backend comparison and main()
# ---------------------------------------------------------------------------
def export_state(model) -> dict:
    """Every Linear (weight, bias) and BatchNorm1d (weight, bias, running_mean, running_var), in order."""
    arrays, k = {}, 0

    def walk(m):
        nonlocal k
        if hasattr(m, "running_mean"):
            for f in ("weight", "bias", "running_mean", "running_var"):
                arrays[f"{k:02d}_bn_{f}"] = np.asarray(getattr(m, f).numpy(), dtype=np.float32).reshape(-1)
            arrays[f"{k:02d}_bn_eps"] = np.float32(getattr(m, "eps", 1e-5))
            k += 1
        elif hasattr(m, "weight"):
            arrays[f"{k:02d}_linear_weight"] = np.asarray(m.weight.numpy(), dtype=np.float32)
            arrays[f"{k:02d}_linear_bias"] = np.asarray(m.bias.numpy(), dtype=np.float32).reshape(-1)
            k += 1
        for child in getattr(m, "modules", ()):
            walk(child)
        if hasattr(m, "fn"):
            walk(m.fn)

    walk(model)
    return arrays


def array_info(model) -> dict:
    p = model.parameters()[0]
    data = p.realize_cached_data()
    return {"param_array_type": f"{type(data).__module__}.{type(data).__name__}",
            "param_device": getattr(p.device, "name", str(p.device)),
            "num_parameters": int(sum(np.prod(q.shape) for q in model.parameters()))}


def bench_matmul(nd, device, reps: int = 3) -> dict:
    """GFLOP/s of your NDArray matmul: an aligned size (tiled path if you wrote it) and a ragged one."""
    rng = np.random.default_rng(0)
    out = {}
    for name, (m, n, p) in {"aligned_256": (256, 256, 256), "ragged_250": (250, 250, 250),
                            "mnist_100x784x100": (100, 784, 100)}.items():
        A = nd.array(rng.standard_normal((m, n)).astype(np.float32), device=device)
        B = nd.array(rng.standard_normal((n, p)).astype(np.float32), device=device)
        C = A @ B
        C.numpy()                                          # warm up, and sync a GPU
        best = float("inf")
        for _ in range(reps):
            t = time.perf_counter()
            (A @ B).numpy()
            best = min(best, time.perf_counter() - t)
        err = float(np.abs(C.numpy() - A.numpy() @ B.numpy()).max())
        out[name] = {"shape": [m, n, p], "seconds": best, "gflops": 2 * m * n * p / best / 1e9, "max_abs_err": err}
    return out


def time_one_epoch(ndl, nn, device, X, y, n: int = 10_000) -> float:
    """Seconds for one training epoch on the first n images, on any device (the backend comparison)."""
    model = build_model(ndl, nn, device)
    opt = ndl.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    t = time.perf_counter()
    train_epoch(ndl, nn, model, opt, X[:n], y[:n], device, np.random.default_rng(1))
    return time.perf_counter() - t


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hw3", type=Path, default=Path("~/ml-assignments/dlsys-hw3"))
    ap.add_argument("--data", type=Path, default=Path("~/ml-assignments/dlsys-hw2/data"),
                    help="folder with the four MNIST .gz files (HW2 ships them; HW3 does not)")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--skip-compare", action="store_true", help="skip the cpu_numpy timing comparison")
    args = ap.parse_args(argv)

    ndl, nn, nd = import_needle(args.hw3)
    device = ndl.cpu() if args.device == "cpu" else ndl.cuda()
    if not device.enabled():
        sys.exit(f"device {args.device} is not available: did `make` build ndarray_backend_{args.device}?")
    data = args.data.expanduser()
    X_tr, y_tr = read_mnist(data / "train-images-idx3-ubyte.gz", data / "train-labels-idx1-ubyte.gz")
    X_te, y_te = read_mnist(data / "t10k-images-idx3-ubyte.gz", data / "t10k-labels-idx1-ubyte.gz")
    args.out.mkdir(parents=True, exist_ok=True)

    np.random.seed(args.seed)                    # needle's init draws from NumPy's global RNG
    rng = np.random.default_rng(args.seed)
    model = build_model(ndl, nn, device)
    opt = ndl.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    log = {"backend": getattr(ndl.backend_selection, "BACKEND", os.environ.get("NEEDLE_BACKEND")),
           "device": args.device, **array_info(model),
           "config": {"hidden": HIDDEN, "blocks": BLOCKS, "drop": DROP, "epochs": args.epochs,
                      "batch": BATCH, "lr": LR, "weight_decay": WD, "seed": args.seed},
           "epochs": []}
    print(f"backend {log['backend']}, device {log['param_device']}, arrays {log['param_array_type']}, "
          f"{log['num_parameters']} parameters")

    for epoch in range(1, args.epochs + 1):
        t = time.perf_counter()
        loss, err = train_epoch(ndl, nn, model, opt, X_tr, y_tr, device, rng)
        sec = time.perf_counter() - t
        log["epochs"].append({"epoch": epoch, "seconds": sec, "train_loss": loss, "train_err": err})
        print(f"epoch {epoch}  {sec:6.1f} s  train loss {loss:.4f}  train err {err:.4f}", flush=True)

    pred = predict(ndl, model, X_te, device)
    log["test_err"] = float(np.mean(pred != y_te))
    print(f"test error {log['test_err']:.4f}  (accuracy {1 - log['test_err']:.4f})")
    log["bench_matmul"] = bench_matmul(nd, device)
    for k, v in log["bench_matmul"].items():
        print(f"matmul {k:18s} {v['gflops']:7.2f} GFLOP/s  (max abs err {v['max_abs_err']:.1e})")
    if not args.skip_compare:
        log["epoch_seconds_10k"] = {args.device: time_one_epoch(ndl, nn, device, X_tr, y_tr),
                                    "cpu_numpy": time_one_epoch(ndl, nn, nd.cpu_numpy(), X_tr, y_tr)}
        print("one epoch on 10,000 images:", {k: round(v, 1) for k, v in log["epoch_seconds_10k"].items()})

    np.save(args.out / "predictions.npy", pred)
    np.savez(args.out / "weights.npz", **export_state(model))
    (args.out / "log.json").write_text(json.dumps(log, indent=2))
    print(f"wrote {args.out}/predictions.npy, weights.npz, log.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
