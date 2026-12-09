"""Grade the Week 4 build: your autograd engine and the MNIST MLP it trained.

    python weeks/w04/build/evaluate.py                      # grades build/starter.py and build/out/
    python weeks/w04/build/evaluate.py --starter PATH --out DIR [--data DIR]

Checks (BUILD.md):
  1. engine   starter.py imports no torch/jax/tensorflow/autograd, and its Tensor gradients
              match PyTorch autograd (float64) on 7 graphs: broadcasting, a reused node,
              matmul, tanh, relu, sum over an axis, mean, the reflected operators and the fused
              cross-entropy. Target: max relative error <= 1e-6 on every graph.
  2. log      out/log.json has gradcheck_max_rel_error <= 1e-6, the training history and
              the four-way init ablation.
  3. model    out/mlp.npz holds W0, b0, W1, b1, ... with W_i of shape (n_in, n_out): a ReLU
              MLP from 784 to 10, all values finite.
  4. accuracy evaluate.py runs that MLP itself, in NumPy float64, on the 10,000 MNIST test
              images normalized as (pixel / 255 - 0.1307) / 0.3081. Target: >= 0.98.
Exit code 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import importlib.util
import json
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TARGET_ACC = 0.98
TOL = 1e-6
BANNED = {"torch", "jax", "jaxlib", "tensorflow", "autograd", "mlx"}
TEST_FILES = {
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def banned_imports(path: Path) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        found += [n for n in names if n.split(".")[0] in BANNED]
    return found


def load_starter(path: Path):
    spec = importlib.util.spec_from_file_location("w04_starter_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rel_error(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"gradient shape {a.shape}, expected {b.shape}")
    return float(np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b))))


def engine_cases(S, torch):
    """Yields (name, max relative error) for each graph, built twice: your Tensor and torch."""
    rng = np.random.default_rng(0)
    F = torch.nn.functional

    def run(name, arrays, ours, theirs, extra=None):
        mine = [S.Tensor(a.copy(), requires_grad=True) for a in arrays]
        ref = [torch.tensor(a, requires_grad=True) for a in arrays]
        out = ours(*mine) if extra is None else ours(*mine, extra)
        out.backward()
        (theirs(*ref) if extra is None else theirs(*ref, torch.tensor(extra))).backward()
        err = rel_error(np.asarray(out.data).reshape(()), theirs_value(theirs, ref, extra))
        for m, r in zip(mine, ref):
            if m.grad is None:
                raise ValueError("a leaf that the output depends on has grad None")
            err = max(err, rel_error(m.grad, r.grad.numpy()))
        return name, err

    def theirs_value(theirs, ref, extra):
        with torch.no_grad():
            v = theirs(*ref) if extra is None else theirs(*ref, torch.tensor(extra))
        return v.numpy()

    n = rng.normal
    yield run("broadcast: ((x + b) * c).sum(), b (3,), c (4, 1)",
              [n(size=(4, 3)), n(size=3), n(size=(4, 1))],
              lambda x, b, c: ((x + b) * c).sum(),
              lambda x, b, c: ((x + b) * c).sum())
    yield run("reuse: (x * x + x * 2.0 - x).sum()", [n(size=(3, 4))],
              lambda x: (x * x + x * 2.0 - x).sum(),
              lambda x: (x * x + x * 2.0 - x).sum())
    yield run("matmul + tanh + mean: (A @ W).tanh().mean()", [n(size=(5, 4)), n(size=(4, 3))],
              lambda A, W: (A @ W).tanh().mean(),
              lambda A, W: torch.tanh(A @ W).mean())
    yield run("relu + sum(axis=0): (x.relu().sum(axis=0) * w).sum()", [n(size=(6, 5)), n(size=5)],
              lambda x, w: (x.relu().sum(axis=0) * w).sum(),
              lambda x, w: (torch.relu(x).sum(dim=0) * w).sum())
    yield run("reflected ops: (1.0 - 3.0 * x + (-x) + 2.0).mean()", [n(size=(3, 3))],
              lambda x: (1.0 - 3.0 * x + (-x) + 2.0).mean(),
              lambda x: (1.0 - 3.0 * x + (-x) + 2.0).mean())
    yield run("shared subgraph: h = x @ W; (h * h.tanh() + h).sum()", [n(size=(4, 5)), n(size=(5, 3))],
              lambda x, W: ((lambda h: h * h.tanh() + h)(x @ W)).sum(),
              lambda x, W: ((lambda h: h * torch.tanh(h) + h)(x @ W)).sum())
    y = rng.integers(0, 4, size=8)
    yield run("MLP + cross_entropy: CE(relu(X W1 + b1) W2 + b2, y)",
              [n(size=(8, 6)), n(size=(6, 5)), n(size=5), n(size=(5, 4)), n(size=4)],
              lambda X, W1, b1, W2, b2, t: S.cross_entropy((X @ W1 + b1).relu() @ W2 + b2, t),
              lambda X, W1, b1, W2, b2, t: F.cross_entropy(torch.relu(X @ W1 + b1) @ W2 + b2, t),
              extra=y)


def read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    ndim = raw[3]
    dims = np.frombuffer(raw, dtype=">u4", count=ndim, offset=4)
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(tuple(int(d) for d in dims))


def grade(starter: Path, out: Path, data: Path) -> bool:
    rows, ok = [], True

    def check(name: str, passed: bool, note: str) -> None:
        nonlocal ok
        ok &= bool(passed)
        rows.append(("PASS" if passed else "FAIL", name, note))

    # 1. engine
    banned = banned_imports(starter)
    check("engine: NumPy only", not banned, f"imports {banned}" if banned else "no torch/jax/tensorflow/autograd")
    try:
        S = load_starter(starter)
        if any(m.split(".")[0] in BANNED for m in sys.modules):
            check("engine: NumPy only", False, "importing starter.py loaded a banned package")
        import torch
        torch.set_default_dtype(torch.float64)
        for name, err in engine_cases(S, torch):
            check(f"engine: {name}", err <= TOL, f"max rel error {err:.2e}")
    except Exception as err:                                  # a stub, a crash, a wrong shape
        last = traceback.extract_tb(err.__traceback__)[-1]
        check("engine: gradients vs PyTorch", False, f"{type(err).__name__}: {err} (line {last.lineno})")

    # 2. log
    log_path = out / "log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    gc = log.get("gradcheck_max_rel_error")
    check("log: gradcheck vs central differences", isinstance(gc, float) and gc <= TOL,
          f"{gc:.2e}" if isinstance(gc, float) else f"missing in {log_path}")
    hist = log.get("train", {}).get("history", [])
    check("log: training history", len(hist) >= 1,
          f"{len(hist)} epochs, final val acc {hist[-1]['val_acc']:.4f}" if hist else "missing: run `starter.py train`")
    abl = log.get("init_ablation", {})
    need = {"he", "pytorch_default", "std=0.01", "std=1.0"}
    check("log: init ablation", need <= set(abl), f"has {sorted(abl)}" if abl else "missing: run `starter.py ablate`")

    # 3. model
    ckpt, Ws, bs = out / "mlp.npz", [], []
    if not ckpt.exists():
        check("model: mlp.npz", False, f"missing {ckpt}: run `starter.py train`")
    else:
        with np.load(ckpt, allow_pickle=False) as z:
            k = 0
            while f"W{k}" in z and f"b{k}" in z:
                Ws.append(z[f"W{k}"].astype(np.float64))
                bs.append(z[f"b{k}"].astype(np.float64))
                k += 1
        dims_ok = (len(Ws) >= 1 and Ws[0].shape[0] == 784 and Ws[-1].shape[1] == 10
                   and all(W.ndim == 2 and b.shape == (W.shape[1],) for W, b in zip(Ws, bs))
                   and all(a.shape[1] == b.shape[0] for a, b in zip(Ws[:-1], Ws[1:])))
        finite = all(np.isfinite(a).all() for a in Ws + bs)
        n_params = sum(W.size + b.size for W, b in zip(Ws, bs))
        shape = " -> ".join([str(Ws[0].shape[0])] + [str(W.shape[1]) for W in Ws]) if Ws else "none"
        check("model: mlp.npz is a 784 -> 10 MLP", dims_ok and finite, f"{shape}, {n_params:,} parameters"
              + ("" if finite else ", NON-FINITE values"))
        if not (dims_ok and finite):
            Ws = []

    # 4. accuracy
    if Ws:
        files_ok = all((data / f).exists() and hashlib.md5((data / f).read_bytes()).hexdigest() == md5
                       for f, md5 in TEST_FILES.items())
        if not files_ok:
            check("accuracy: MNIST test set", False, f"test files missing or corrupt in {data}: run `starter.py download`")
        else:
            X = (read_idx(data / "t10k-images-idx3-ubyte.gz").reshape(-1, 784) / 255.0 - 0.1307) / 0.3081
            y = read_idx(data / "t10k-labels-idx1-ubyte.gz").astype(np.int64)
            h = X
            for i, (W, b) in enumerate(zip(Ws, bs)):
                h = h @ W + b
                if i < len(Ws) - 1:
                    h = np.maximum(h, 0.0)
            acc = float((h.argmax(axis=1) == y).mean())
            check("accuracy: MNIST test", acc >= TARGET_ACC, f"{acc:.4f} (target >= {TARGET_ACC})")

    width = max(len(r[1]) for r in rows)
    for status, name, note in rows:
        print(f"{status}  {name:<{width}}  {note}")
    print(f"\nbuild target: {'PASS' if ok else 'FAIL'}")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--starter", type=Path, default=HERE / "starter.py", help="your engine")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="folder written by starter.py")
    ap.add_argument("--data", type=Path, default=None, help="MNIST folder (default: OUT/mnist)")
    args = ap.parse_args(argv)
    return 0 if grade(args.starter, args.out, args.data or args.out / "mnist") else 1


if __name__ == "__main__":
    sys.exit(main())
