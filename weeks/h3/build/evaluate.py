"""Grade the Week H3 build: needle trains an MLP-ResNet on MNIST on its own NDArray backend.

    python weeks/h3/build/evaluate.py --hw3 ~/ml-assignments/dlsys-hw3
    python weeks/h3/build/evaluate.py --hw3 DIR --out DIR --data DIR

It reads what starter.py writes (in --out, default weeks/h3/build/out/):
    predictions.npy   (10000,) test-set class predictions
    weights.npz       every Linear and BatchNorm1d array, in model order
    log.json          the run log
and checks:
    1. test accuracy of the exported weights, recomputed here in NumPy with an
       eval-mode MLPResNet forward pass (BatchNorm on running statistics,
       dropout off)                                                       >= 96.7%
    2. predictions.npy agrees with that recomputation                      >= 99.9%
       (so the predictions come from these weights, made in eval mode)
    3. log.json: backend "nd", device cpu or cuda, parameters stored as needle
       NDArrays on that device, at most 5 epochs of HW2's recipe
    4. your backend, imported from <hw3>/python: the cpu device is a compiled
       extension, and matmul (ragged, tile-aligned, transposed input), sum and
       max over an axis, permute + compact, strided getitem, setitem,
       broadcast_to and element-wise ops on non-compact views match NumPy
Needs only NumPy (plus your HW3 checkout for check 4) and the MNIST files in
--data (HW2 ships them in <hw2>/data). Exit code 0 on PASS, 1 on FAIL.
"""
import argparse
import gzip
import json
import os
import struct
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ACC_TARGET = 0.967     # calibrated: 96.97-97.59% after 5 epochs over 9 seeds of a float32 PyTorch replica
AGREE_TARGET = 0.999
MAX_EPOCHS = 5
RECIPE = {"batch": 100, "lr": 1e-3, "weight_decay": 1e-3, "hidden": 100, "blocks": 3}
LAYOUT = ["linear"] + ["linear", "bn", "linear", "bn"] * 3 + ["linear"]   # HW2's MLPResNet, in order


def read_mnist(images: Path, labels: Path):
    with gzip.open(images) as f:
        _, n, r, c = struct.unpack(">IIII", f.read(16))
        X = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, r * c).astype(np.float32) / np.float32(255)
    with gzip.open(labels) as f:
        struct.unpack(">II", f.read(8))
        y = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)
    return X, y


def load_layers(path: Path):
    z = np.load(path)
    layers = {}
    for key in z.files:
        idx, kind, field = key.split("_", 2)
        layers.setdefault(int(idx), {"kind": kind})[field] = z[key]
    layers = [layers[i] for i in sorted(layers)]
    kinds = [L["kind"] for L in layers]
    if kinds != LAYOUT:
        raise ValueError(f"weights.npz layout {kinds} is not HW2's MLPResNet {LAYOUT}")
    return layers


def mlp_resnet_eval(layers, X: np.ndarray) -> np.ndarray:
    """Eval-mode MLPResNet logits in float32, from the exported arrays alone."""
    def linear(L, x):
        return x @ L["weight"] + L["bias"]

    def bn(L, x):
        return L["weight"] * (x - L["running_mean"]) / np.sqrt(L["running_var"] + L["eps"]) + L["bias"]

    relu = lambda x: np.maximum(x, np.float32(0))
    h = relu(linear(layers[0], X))
    for b in range(3):
        l1, n1, l2, n2 = layers[1 + 4 * b: 5 + 4 * b]
        z = bn(n2, linear(l2, relu(bn(n1, linear(l1, h)))))   # dropout is the identity in eval mode
        h = relu(z + h)
    return linear(layers[-1], h)


def check_log(log: dict):
    problems = []
    if log.get("backend") != "nd":
        problems.append(f"backend is {log.get('backend')!r}, not 'nd' (run starter.py, which sets NEEDLE_BACKEND=nd)")
    dev = log.get("device")
    if dev not in ("cpu", "cuda"):
        problems.append(f"device is {dev!r}: train on your C++ cpu or CUDA backend, not cpu_numpy")
    if log.get("param_device") != dev:
        problems.append(f"parameters live on {log.get('param_device')!r}, not on the training device {dev!r}")
    if log.get("param_array_type") != "needle.backend_ndarray.ndarray.NDArray":
        problems.append(f"parameters are {log.get('param_array_type')!r}, not needle NDArrays")
    n_ep = len(log.get("epochs", []))
    if not 1 <= n_ep <= MAX_EPOCHS:
        problems.append(f"{n_ep} epochs logged; the target is for at most {MAX_EPOCHS}")
    cfg = log.get("config", {})
    for k, v in RECIPE.items():
        if cfg.get(k) != v:
            problems.append(f"config {k} = {cfg.get(k)!r}, expected HW2's {v!r}")
    return problems


def check_backend(hw3: Path, device_name: str):
    """Spot-check the learner's NDArray backend against NumPy on shapes the HW3 tests don't use."""
    os.environ["NEEDLE_BACKEND"] = "nd"
    sys.path.insert(0, str(hw3 / "python"))
    try:
        from needle import backend_ndarray as nd
    except Exception as e:   # noqa: BLE001  (report whatever broke the import)
        return [f"cannot import needle.backend_ndarray from {hw3 / 'python'}: {e!r}"], []
    problems, notes = [], []
    devices = [("cpu", nd.cpu())]
    if device_name == "cuda":
        if nd.cuda().enabled():
            devices.append(("cuda", nd.cuda()))
        else:
            notes.append("trained on cuda, but there is no CUDA backend here: checked the cpu backend only")
    mod_file = str(getattr(nd.cpu().mod, "__file__", "") or "")
    if not mod_file.endswith((".so", ".pyd")):
        problems.append(f"nd.cpu() is backed by {mod_file or nd.cpu().mod!r}, not a compiled extension: run `make`")

    rng = np.random.default_rng(42)
    r = lambda *s: rng.standard_normal(s).astype(np.float32)
    A, B, Sq, Sq2 = r(37, 45), r(45, 29), r(64, 64), r(64, 64)
    X3, Y2, Z2, P = r(10, 6, 7), r(33, 47), r(33, 47), np.abs(r(5, 6, 7)) + 0.5
    cases = {
        "matmul ragged 37x45 @ 45x29": (lambda a: a(A) @ a(B), A @ B),
        "matmul tile-aligned 64x64 @ 64x64": (lambda a: a(Sq) @ a(Sq2), Sq @ Sq2),
        "matmul of a transposed view": (lambda a: a(Sq).permute((1, 0)) @ a(Sq2), Sq.T @ Sq2),
        "sum over axis 1": (lambda a: a(Y2).sum(axis=1), Y2.sum(axis=1)),
        "max over axis 0": (lambda a: a(Y2).max(axis=0), Y2.max(axis=0)),
        "permute (2, 0, 1) then compact": (lambda a: a(X3).permute((2, 0, 1)).compact(), X3.transpose(2, 0, 1)),
        "getitem [1:9:3, ::2, 2:5]": (lambda a: a(X3)[1:9:3, ::2, 2:5].compact(), X3[1:9:3, ::2, 2:5]),
        "broadcast_to (1, 47) -> (33, 47), then add": (
            lambda a: a(Y2[:1]).broadcast_to((33, 47)) + a(Z2), Y2[:1] + Z2),
        "ewise on permuted views: exp, tanh, maximum, divide": (
            lambda a: (a(P).permute((1, 2, 0)).exp() + a(X3[:5]).permute((1, 2, 0)).tanh()).maximum(
                a(P).permute((1, 2, 0)) / (a(P).permute((1, 2, 0)).log() + 2.0)),
            np.maximum(np.exp(P.transpose(1, 2, 0)) + np.tanh(X3[:5].transpose(1, 2, 0)),
                       P.transpose(1, 2, 0) / (np.log(P.transpose(1, 2, 0)) + 2.0))),
    }
    for dname, dev in devices:
        arr = lambda x, dev=dev: nd.array(x, device=dev)
        for name, (fn, ref) in cases.items():
            try:
                got = fn(arr).numpy().reshape(ref.shape)
                if not np.allclose(got, ref, rtol=1e-4, atol=1e-4):
                    problems.append(f"[{dname}] {name}: max abs error {np.abs(got - ref).max():.3g}")
            except Exception:   # noqa: BLE001
                problems.append(f"[{dname}] {name} raised:\n{traceback.format_exc(limit=2)}")
        try:
            c = arr(np.zeros((6, 8), np.float32))
            c[1:4, 1:8:2] = arr(Y2[:3, :4])
            ref = np.zeros((6, 8), np.float32)
            ref[1:4, 1:8:2] = Y2[:3, :4]
            if not np.allclose(c.numpy(), ref, atol=1e-6):
                problems.append(f"[{dname}] setitem into a strided slice wrote the wrong elements")
        except Exception:   # noqa: BLE001
            problems.append(f"[{dname}] setitem raised:\n{traceback.format_exc(limit=2)}")
    return problems, notes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--data", type=Path, default=Path("~/ml-assignments/dlsys-hw2/data"))
    ap.add_argument("--hw3", type=Path, default=Path("~/ml-assignments/dlsys-hw3"))
    args = ap.parse_args(argv)
    out, data, hw3 = args.out.expanduser(), args.data.expanduser(), args.hw3.expanduser()

    ok = True

    def report(passed: bool, msg: str):
        nonlocal ok
        ok &= passed
        print(f"{'PASS' if passed else 'FAIL'}  {msg}")

    if not (data / "t10k-images-idx3-ubyte.gz").exists():
        print(f"FAIL  no MNIST test set in {data}: pass --data <hw2>/data")
        print("build target: FAIL")
        return 1
    X_te, y_te = read_mnist(data / "t10k-images-idx3-ubyte.gz", data / "t10k-labels-idx1-ubyte.gz")
    try:
        layers = load_layers(out / "weights.npz")
        pred_ref = mlp_resnet_eval(layers, X_te).argmax(axis=1)
        acc = float(np.mean(pred_ref == y_te))
        report(acc >= ACC_TARGET, f"test accuracy from weights.npz (eval mode, NumPy): {acc:.4f}  (target >= {ACC_TARGET})")
    except Exception as e:   # noqa: BLE001
        pred_ref = None
        report(False, f"cannot evaluate {out / 'weights.npz'}: {e}")

    try:
        pred = np.load(out / "predictions.npy")
        if pred.shape != y_te.shape:
            raise ValueError(f"shape {pred.shape}, expected {y_te.shape}")
        if pred_ref is not None:
            agree = float(np.mean(pred == pred_ref))
            report(agree >= AGREE_TARGET, f"predictions.npy agrees with the eval-mode recomputation: {agree:.4f}  "
                   f"(target >= {AGREE_TARGET}; a low value means predict() ran in training mode or used other weights)")
        print(f"      (your predictions.npy alone scores {np.mean(pred == y_te):.4f})")
    except Exception as e:   # noqa: BLE001
        report(False, f"cannot read {out / 'predictions.npy'}: {e}")

    try:
        log = json.loads((out / "log.json").read_text())
        problems = check_log(log)
        report(not problems, "log.json: NDArray backend, device, recipe" + "".join(f"\n      - {p}" for p in problems))
        secs = [round(e["seconds"], 1) for e in log.get("epochs", [])]
        cmp10k = {k: round(v, 1) for k, v in (log.get("epoch_seconds_10k") or {}).items()}
        print(f"      epoch seconds {secs}; one epoch on 10k images: {cmp10k or 'not run'}")
        for k, v in log.get("bench_matmul", {}).items():
            print(f"      matmul {k}: {v['gflops']:.2f} GFLOP/s")
    except Exception as e:   # noqa: BLE001
        log = {}
        report(False, f"cannot read {out / 'log.json'}: {e}")

    problems, notes = check_backend(hw3, log.get("device", "cpu"))
    report(not problems, f"backend spot-checks against NumPy ({hw3})" + "".join(f"\n      - {p}" for p in problems))
    for n in notes:
        print(f"      note: {n}")

    print(f"build target: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
