"""Grade the Week H2 build: your needle trains MNIST and measures its own curvature.

    python weeks/h2/build/evaluate.py --hw1 ~/ml-assignments/dlsys-hw1
    python weeks/h2/build/evaluate.py --hw1 ~/ml-assignments/dlsys-hw1 --out DIR --starter weeks/h2/build/starter.py

It reads what starter.py writes (in --out, default weeks/h2/build/out/):
    predictions.npy   (10000,) test-set class predictions
    weights.npz       W1 (784, 400), W2 (400, 10) after the last epoch
    log.json          the run log (sharpness at init and at the end, graph sizes per epoch)
and checks them against independent references:
    1. test error, recomputed from weights.npz on the MNIST test set      <= 2.1%
    2. predictions.npy agrees with the weights                             >= 99.9%
    3. sharpness (top Hessian eigenvalue of the mean softmax loss on the first 1000
       training images, w.r.t. (W1, W2)) at init and at the end: within 5% of a
       float64 PyTorch + Lanczos (scipy eigsh) reference
    4. your jvp and hvp from starter.py, run on fixed small needle problems: relative
       error <= 1e-3 against torch.func references (needle computes in float32)
    5. count_graph_nodes gives 4 on x -> x*x -> x*x + x -> sum, and every epoch left
       W1 and W2 as leaves (1 node each)
Needs torch and scipy (use ~/ml-env/bin/python) and your HW1 checkout for needle and
the MNIST files in <hw1>/data. Exit code 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import struct
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ERR_TARGET = 0.021      # calibrated: 1.97% measured on an M3 Pro, 1.89% in the HW0 handout (Colab)
AGREE_TARGET = 0.999
SHARP_RTOL = 0.05
FUNC_RTOL = 1e-3
N_CURV, HIDDEN = 1000, 400
warnings.filterwarnings("ignore", category=FutureWarning)   # torch.jit deprecation noise on import


def read_mnist(images: Path, labels: Path):
    with gzip.open(images) as f:
        _, n, r, c = struct.unpack(">IIII", f.read(16))
        X = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, r * c).astype(np.float32) / np.float32(255)
    with gzip.open(labels) as f:
        struct.unpack(">II", f.read(8))
        y = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)
    return X, y


def init_weights():
    """HW0 train_nn's initialization: np.random.seed(0), randn / sqrt(fan_out)."""
    np.random.seed(0)
    W1 = np.random.randn(784, HIDDEN).astype(np.float32) / np.sqrt(HIDDEN)
    W2 = np.random.randn(HIDDEN, 10).astype(np.float32) / np.sqrt(10)
    return W1, W2


def reference_sharpness(X: np.ndarray, y: np.ndarray, W1: np.ndarray, W2: np.ndarray) -> float:
    """Largest eigenvalue of the Hessian of mean CE(relu(X W1) W2, y), float64, by Lanczos."""
    import torch
    from scipy.sparse.linalg import LinearOperator, eigsh

    torch.set_num_threads(2)
    Xt = torch.tensor(X, dtype=torch.float64)
    yt = torch.tensor(y)
    w = torch.tensor(np.concatenate([W1.ravel(), W2.ravel()]).astype(np.float64), requires_grad=True)
    n1 = W1.size

    def loss(wv):
        A = wv[:n1].reshape(W1.shape)
        B = wv[n1:].reshape(W2.shape)
        return torch.nn.functional.cross_entropy(torch.relu(Xt @ A) @ B, yt)

    (g,) = torch.autograd.grad(loss(w), w, create_graph=True)

    def matvec(v):
        (hv,) = torch.autograd.grad(g, w, grad_outputs=torch.tensor(np.ravel(v), dtype=torch.float64),
                                    retain_graph=True)
        return hv.detach().numpy()

    op = LinearOperator((w.numel(), w.numel()), matvec=matvec, dtype=np.float64)
    v0 = np.random.default_rng(0).standard_normal(w.numel())
    return float(eigsh(op, k=1, which="LA", v0=v0, tol=1e-8, maxiter=2000, return_eigenvectors=False)[0])


def load_learner(starter: Path, hw1: Path):
    spec = importlib.util.spec_from_file_location("h2_starter_under_test", starter)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ndl, simple_ml = mod.import_needle(hw1)
    return mod, ndl, simple_ml


def function_checks(mod, ndl, simple_ml) -> dict:
    """Run the learner's jvp, hvp and count_graph_nodes on fixed problems; return errors."""
    import torch

    rng = np.random.default_rng(7)
    out = {}
    # jvp: a smooth map built from HW1 ops, (5, 6) -> (5,)
    M = (rng.standard_normal((6, 4)) / 2).astype(np.float32)
    x, v = rng.standard_normal((5, 6)), rng.standard_normal((5, 6))
    f = lambda t: ndl.log(ndl.summation(ndl.exp(t @ ndl.Tensor(M, requires_grad=False)), axes=(1,)))
    Mt = torch.tensor(M, dtype=torch.float64)
    ft = lambda t: torch.logsumexp(t @ Mt, dim=1)
    _, ref = torch.func.jvp(ft, (torch.tensor(x),), (torch.tensor(v),))
    got = np.asarray(mod.jvp(ndl, f, x, v), dtype=np.float64)
    out["jvp_rel_err"] = float(np.linalg.norm(got.reshape(-1) - ref.numpy().reshape(-1)) / np.linalg.norm(ref.numpy()))

    # hvp: the build's own loss on a tiny batch, w.r.t. (W1, W2)
    X = rng.random((30, 12)).astype(np.float32)
    y = rng.integers(0, 10, 30)
    W1, W2 = rng.standard_normal((12, 8)) / 3, rng.standard_normal((8, 10)) / 3
    V1, V2 = rng.standard_normal(W1.shape), rng.standard_normal(W2.shape)
    loss_fn = mod.make_loss_fn(ndl, simple_ml, X, y)
    got = mod.hvp(ndl, loss_fn, [W1, W2], [V1, V2])
    Xt, yt = torch.tensor(X, dtype=torch.float64), torch.tensor(y)
    lt = lambda a, b: torch.nn.functional.cross_entropy(torch.relu(Xt @ a) @ b, yt)
    _, ref = torch.func.jvp(torch.func.grad(lt, argnums=(0, 1)), (torch.tensor(W1), torch.tensor(W2)),
                            (torch.tensor(V1), torch.tensor(V2)))
    g = np.concatenate([np.ravel(a) for a in got]).astype(np.float64)
    r = np.concatenate([a.numpy().ravel() for a in ref])
    out["hvp_rel_err"] = float(np.linalg.norm(g - r) / np.linalg.norm(r))

    # count_graph_nodes on a graph whose size you can count by hand: x, x*x, x*x + x, sum
    t = ndl.Tensor(rng.standard_normal(3).astype(np.float32))
    out["nodes_small_graph"] = int(mod.count_graph_nodes(ndl.summation(t * t + t)))
    return out


def grade(out: Path, hw1: Path, starter: Path) -> bool:
    rows, ok = [], True

    def check(name, value, passed, note=""):
        nonlocal ok
        ok &= bool(passed)
        rows.append((name, value, "PASS" if passed else "FAIL", note))

    files = [out / "predictions.npy", out / "weights.npz", out / "log.json"]
    missing = [p.name for p in files if not p.exists()]
    if missing:
        print(f"FAIL: missing {', '.join(missing)} in {out}. Run starter.py first.")
        return False
    data = hw1 / "data"
    if not (data / "t10k-images-idx3-ubyte.gz").exists():
        print(f"FAIL: no MNIST files in {data}. Pass --hw1 pointing at your DLSys HW1 checkout.")
        return False

    W = np.load(out / "weights.npz")
    W1, W2 = np.asarray(W["W1"], dtype=np.float32), np.asarray(W["W2"], dtype=np.float32)
    if W1.shape != (784, HIDDEN) or W2.shape != (HIDDEN, 10) or not (np.isfinite(W1).all() and np.isfinite(W2).all()):
        print(f"FAIL: weights must be finite with W1 (784, {HIDDEN}) and W2 ({HIDDEN}, 10); got {W1.shape}, {W2.shape}")
        return False
    log = json.loads((out / "log.json").read_text())

    X_te, y_te = read_mnist(data / "t10k-images-idx3-ubyte.gz", data / "t10k-labels-idx1-ubyte.gz")
    pred_w = np.concatenate([(np.maximum(X_te[i:i + 5000] @ W1, 0) @ W2).argmax(1) for i in range(0, len(X_te), 5000)])
    err = float(np.mean(pred_w != y_te))
    check("test error from weights.npz", err, err <= ERR_TARGET, f"target <= {ERR_TARGET:.3f}")
    pred = np.load(out / "predictions.npy").reshape(-1)
    agree = float(np.mean(pred == pred_w)) if pred.shape == pred_w.shape else 0.0
    check("predictions.npy agrees with weights", agree, agree >= AGREE_TARGET, f"target >= {AGREE_TARGET}")

    X_tr, y_tr = read_mnist(data / "train-images-idx3-ubyte.gz", data / "train-labels-idx1-ubyte.gz")
    Xc, yc = X_tr[:N_CURV], y_tr[:N_CURV]
    del X_tr, y_tr
    sh = log.get("sharpness", {})
    epochs = log.get("config", {}).get("epochs", 20)
    for label, (A, B), key in (("init", init_weights(), "0"), ("final", (W1, W2), str(epochs))):
        ref = reference_sharpness(Xc, yc, A, B)
        mine = sh.get(key)
        rel = abs(mine - ref) / abs(ref) if isinstance(mine, (int, float)) else float("inf")
        check(f"sharpness at {label}: |yours - ref| / ref", rel, rel <= SHARP_RTOL,
              f"yours {mine if mine is None else f'{mine:.4f}'}, reference {ref:.4f}")

    try:
        mod, ndl, simple_ml = load_learner(starter, hw1)
        fc = function_checks(mod, ndl, simple_ml)
        check("your jvp vs torch.func.jvp", fc["jvp_rel_err"], fc["jvp_rel_err"] <= FUNC_RTOL, f"rel. error <= {FUNC_RTOL}")
        check("your hvp vs torch (forward-over-reverse)", fc["hvp_rel_err"], fc["hvp_rel_err"] <= FUNC_RTOL,
              f"rel. error <= {FUNC_RTOL}")
        check("count_graph_nodes(sum(x*x + x))", fc["nodes_small_graph"], fc["nodes_small_graph"] == 4, "expected 4")
    except NotImplementedError as e:
        check("starter.py functions", float("nan"), False, f"not implemented: {e}")
    leaves = [(r.get("w1_nodes"), r.get("w2_nodes")) for r in log.get("epochs", [])]
    leak = bool(leaves) and all(a == 1 and b == 1 for a, b in leaves)
    check("W1, W2 are leaves after every epoch", float(leak), leak, "1 node each (no graph carried across steps)")

    width = max(len(r[0]) for r in rows)
    for name, value, status, note in rows:
        print(f"{status}  {name:<{width}}  {value:.6g}  {note}")
    print("build target:", "PASS" if ok else "FAIL")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hw1", type=Path, default=Path("~/ml-assignments/dlsys-hw1"))
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--starter", type=Path, default=HERE / "starter.py")
    args = ap.parse_args(argv)
    return 0 if grade(args.out.expanduser(), args.hw1.expanduser().resolve(), args.starter.expanduser()) else 1


if __name__ == "__main__":
    sys.exit(main())
