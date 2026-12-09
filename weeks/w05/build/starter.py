"""Week 5 build: an airbench-style CIFAR-10 speed run.

    python weeks/w05/build/starter.py --data ~/data/cifar10 --download     # first time only
    python weeks/w05/build/starter.py --data ~/data/cifar10 --runs 5        # the target runs
    python weeks/w05/build/starter.py --data ~/data/cifar10 --runs 1 --no-whiten --tag no_whiten   # an ablation
    python weeks/w05/build/evaluate.py --data ~/data/cifar10                # PASS/FAIL

Runs on a CUDA GPU (fp16 + channels_last, as airbench does), on Apple MPS (fp32)
or on CPU (fp32, slow). Data loading, timing, logging and saving are done for
you; fill in every TODO (each raises NotImplementedError until you do). The
build imports your Exercise 2, 5 and 9 solutions from weeks/w05/exercises.py.
Don't change the output file names: evaluate.py relies on them.
Handout: weeks/w05/build/BUILD.md. Method: Jordan (2024), arXiv 2404.00498, §3.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pickle
import platform
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

# airbench94's hyperparameters (legacy/airbench94.py), in its decoupled form.
HYP = dict(
    epochs=9.9, batch_size=1024,
    lr=11.5,              # learning rate per 1024 examples
    momentum=0.85,        # Nesterov
    weight_decay=0.0153,  # per 1024 examples, decoupled from the learning rate
    bias_scaler=64.0,     # BatchNorm biases get 64x the learning rate (not the decay)
    label_smoothing=0.2,
    whiten_bias_epochs=3,
    translate=2,          # random translation by up to 2 pixels, reflect padding
    widths=(64, 256, 256),
    bn_momentum=0.6,      # airbench's convention: keep 60% of the old running stat
    scaling_factor=1 / 9,
    tta_level=2,          # 0 none, 1 mirror, 2 mirror + translate
)


# ---------------------------------------------------------------------------
# Given: data loading (no torchvision needed) and your exercises
# ---------------------------------------------------------------------------
def load_exercises():
    """Import exercises.py from weeks/w05/ (or from next to this file, e.g. on Colab)."""
    for path in (HERE.parent / "exercises.py", HERE / "exercises.py"):
        if path.exists():
            spec = importlib.util.spec_from_file_location("w05_exercises", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    sys.exit("exercises.py not found: put it in weeks/w05/ or next to starter.py")


class _ArraysOnly(pickle.Unpickler):
    """The CIFAR-10 python batches are pickles: allow only the NumPy array machinery."""
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")
        if module.startswith("numpy") and name == "_reconstruct":
            return np.ndarray.__reduce__(np.zeros(0))[0]       # numpy's _reconstruct, wherever it lives
        return getattr(np, name)


def _read_batch(path: Path):
    with open(path, "rb") as f:
        d = _ArraysOnly(f, encoding="bytes").load()
    x = np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
    return x, np.asarray(d[b"labels"], dtype=np.int64)


def find_batches(data_dir: Path) -> Path:
    for cand in (data_dir / "cifar-10-batches-py", data_dir):
        if (cand / "test_batch").exists():
            return cand
    raise FileNotFoundError(f"no cifar-10-batches-py/test_batch under {data_dir}; run with --download")


def load_cifar10(data_dir: Path, download: bool = False):
    """Returns uint8 images (N, 3, 32, 32) and int64 labels for train (50k) and test (10k)."""
    data_dir = Path(data_dir).expanduser()
    if download and not (data_dir / "cifar-10-batches-py" / "test_batch").exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        tgz = data_dir / "cifar-10-python.tar.gz"
        print(f"downloading {CIFAR_URL} (163 MB) ...")
        urllib.request.urlretrieve(CIFAR_URL, tgz)
        with tarfile.open(tgz) as tar:
            tar.extractall(data_dir, filter="data")
        tgz.unlink()
    root = find_batches(data_dir)
    parts = [_read_batch(root / f"data_batch_{i}") for i in range(1, 6)]
    x_tr, y_tr = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    x_te, y_te = _read_batch(root / "test_batch")
    return x_tr, y_tr, x_te, y_te


def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return f"Apple MPS ({platform.machine()})"
    return f"CPU ({platform.processor() or platform.machine()})"


# ---------------------------------------------------------------------------
# The network (paper §3.1, Appendix A)
# ---------------------------------------------------------------------------
class BatchNorm(nn.BatchNorm2d):
    """BN with the scale frozen at 1 and a learnable bias; airbench's momentum convention."""

    def __init__(self, num_features: int, momentum: float, eps: float = 1e-12):
        super().__init__(num_features, eps=eps, momentum=1 - momentum)   # PyTorch's momentum = weight of the NEW stat
        self.weight.requires_grad = False
        self.bias.requires_grad = True


class Conv(nn.Conv2d):
    """3x3 'same' conv without bias; optionally dirac (partial identity) initialized (paper §3.3)."""

    def __init__(self, c_in: int, c_out: int, dirac: bool = True):
        self.dirac = dirac
        super().__init__(c_in, c_out, kernel_size=3, padding="same", bias=False)

    def reset_parameters(self):
        super().reset_parameters()
        if getattr(self, "dirac", False):
            # TODO (paper §3.3): make the first c_in filters an identity map of the input
            # (torch.nn.init.dirac_ on a slice of self.weight.data), leaving the rest as they are.
            raise NotImplementedError("TODO: dirac initialization")


class ConvGroup(nn.Module):
    """conv -> 2x2 max-pool -> BN -> GELU -> conv -> BN -> GELU."""

    def __init__(self, c_in: int, c_out: int, bn_momentum: float, dirac: bool = True):
        super().__init__()
        self.conv1, self.pool = Conv(c_in, c_out, dirac), nn.MaxPool2d(2)
        self.norm1, self.conv2 = BatchNorm(c_out, bn_momentum), Conv(c_out, c_out, dirac)
        self.norm2, self.activ = BatchNorm(c_out, bn_momentum), nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: ConvGroup.forward (order: conv1, pool, norm1, activ, conv2, norm2, activ)")


class Mul(nn.Module):
    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return x * self.scale


def make_net(hyp: dict, dirac: bool = True) -> nn.Sequential:
    """2x2 whitening conv (24 channels, bias) -> GELU -> 3 ConvGroups -> 3x3 max-pool -> linear / 9."""
    # TODO (paper §3.1, Appendix A). Return an nn.Sequential, in this order (evaluate.py does not
    # care, but init_whitening and the training loop use model[0] for the whitening conv):
    #   0 nn.Conv2d(3, 24, kernel_size=2, padding=0, bias=True)    the whitening layer
    #   1 nn.GELU()
    #   2-4 ConvGroup(24, w1), ConvGroup(w1, w2), ConvGroup(w2, w3)  with hyp["bn_momentum"], dirac
    #   5 nn.MaxPool2d(3)   6 nn.Flatten()   7 nn.Linear(w3, 10, bias=False)   8 Mul(hyp["scaling_factor"])
    raise NotImplementedError("TODO: make_net")


def init_whitening(layer: nn.Conv2d, images: torch.Tensor, ex, whiten: bool = True) -> None:
    """Exercise 9: set the first conv's weights to whitening filters and freeze them (paper §3.2)."""
    # TODO: if whiten, copy ex.patch_whitening_filters(images, 2, eps=5e-4) into layer.weight
    # (run it on the GPU for CUDA; on the CPU for MPS, which has no float64). Then, in all cases,
    # freeze the weight (requires_grad = False) and zero the bias. The bias still trains for
    # hyp["whiten_bias_epochs"] epochs (the training loop switches it off).
    raise NotImplementedError("TODO: init_whitening")


# ---------------------------------------------------------------------------
# Optimization (paper §3.1, §3.4)
# ---------------------------------------------------------------------------
def make_optimizer(model: nn.Module, hyp: dict, scalebias: bool = True) -> torch.optim.SGD:
    """Nesterov SGD with airbench's decoupled hyperparameters and a 64x LR for BN biases."""
    # TODO. airbench expresses lr and weight decay "per 1024 examples" and independent of the
    # momentum. Convert them to PyTorch's coupled SGD (read legacy/airbench94.py, lines 352-379):
    #   kilostep_scale = 1024 * (1 + 1 / (1 - momentum))
    #   lr = hyp["lr"] / kilostep_scale ;  wd = hyp["weight_decay"] * batch_size / kilostep_scale
    #   BN biases (parameter names containing "norm"): lr * bias_scaler (or lr if not scalebias)
    #   each group's weight_decay = wd / its lr, so that lr * weight_decay = wd for both groups
    # Only parameters with requires_grad. torch.optim.SGD(groups, momentum=..., nesterov=True).
    # Finally store g["initial_lr"] = g["lr"] in every param group: the loop scales it each step.
    raise NotImplementedError("TODO: make_optimizer")


def lr_multiplier(step: int, total_steps: int) -> float:
    """Triangular schedule: 0.2 -> 1.0 over the first 23% of steps, then linearly down to 0.07."""
    raise NotImplementedError("TODO: lr_multiplier")


class Lookahead:
    """Lookahead (Zhang et al. 2019) as in airbench: every 5 steps pull the weights toward a slow EMA copy."""

    def __init__(self, model: nn.Module):
        self.slow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module, decay: float) -> None:
        # TODO: for every floating-point tensor in model.state_dict() (weights AND BN running
        # statistics), set slow <- decay * slow + (1 - decay) * fast, then copy slow into fast.
        raise NotImplementedError("TODO: Lookahead.update")


# ---------------------------------------------------------------------------
# Augmentation and test-time augmentation (paper §3.1, §3.5, §3.6)
# ---------------------------------------------------------------------------
def epoch_images(images: torch.Tensor, epoch: int, base_flips: torch.Tensor, hyp: dict, ex,
                 gen: torch.Generator, altflip: bool = True) -> torch.Tensor:
    """Exercise 5: one epoch of augmented training images (random translate + flip)."""
    # TODO (paper §3.1 and §3.6). Draw per-image shifts uniformly from [-translate, translate]
    # (use `gen`, then move them to images.device). Flips: with altflip, base_flips on even
    # epochs and the complement on odd epochs; without, a fresh coin flip per image. Then call
    # your ex.crop_flip. On CUDA, return the result in channels_last memory format.
    raise NotImplementedError("TODO: epoch_images")


@torch.no_grad()
def infer(model: nn.Module, images: torch.Tensor, tta_level: int, chunk: int = 2000) -> torch.Tensor:
    """Logits with test-time augmentation: 0 none, 1 mirror, 2 mirror + one-pixel translations."""
    # TODO (paper §3.5). Put the model in eval mode and, chunk by chunk, return float logits:
    #   level 0: model(x)
    #   level 1: average of model(x) and model(x.flip(-1))
    #   level 2: 0.5 * level1(x) + 0.25 * level1(up-left shift) + 0.25 * level1(down-right shift),
    #            the shifts being 1-pixel translations with reflect padding (F.pad then slicing)
    raise NotImplementedError("TODO: infer")


# ---------------------------------------------------------------------------
# One training run
# ---------------------------------------------------------------------------
def train_run(seed: int, data: dict, hyp: dict, args, ex, device, dtype, verbose: bool = True) -> dict:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    x_tr, y_tr, x_te, y_te = data["x_tr"], data["y_tr"], data["x_te"], data["y_te"]
    batch_size, epochs = hyp["batch_size"], args.epochs
    steps_per_epoch = len(x_tr) // batch_size                       # drop_last, like airbench
    total_steps = math.ceil(steps_per_epoch * epochs)

    model = make_net(hyp, dirac=not args.no_dirac).to(device)
    if device.type == "cuda":
        model = model.to(dtype=dtype, memory_format=torch.channels_last)
        for m in model.modules():
            if isinstance(m, BatchNorm):
                m.float()                                           # BN statistics stay in fp32
    loss_fn = lambda logits, y: ex.label_smoothing_cross_entropy(logits.float(), y, hyp["label_smoothing"]) * len(y)
    base_flips = (torch.rand(len(x_tr), generator=gen) < 0.5).to(device)

    sync(device)
    t0 = time.perf_counter()
    init_whitening(model[0], x_tr[:5000], ex, whiten=not args.no_whiten)
    opt = make_optimizer(model, hyp, scalebias=not args.no_scalebias)
    lookahead = None if args.no_lookahead else Lookahead(model)
    alpha = 0.95 ** 5 * (torch.arange(total_steps + 1) / total_steps) ** 3
    sync(device)
    seconds = time.perf_counter() - t0

    step, log = 0, []
    for epoch in range(math.ceil(epochs)):
        sync(device)
        t0 = time.perf_counter()
        model[0].bias.requires_grad = epoch < hyp["whiten_bias_epochs"]
        model.train()
        imgs = epoch_images(x_tr, epoch, base_flips, hyp, ex, gen, altflip=not args.no_altflip)
        order = torch.randperm(len(imgs), generator=gen).to(device)
        for i in range(steps_per_epoch):
            idx = order[i * batch_size:(i + 1) * batch_size]
            loss = loss_fn(model(imgs[idx]), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for g in opt.param_groups:
                g["lr"] = g["initial_lr"] * lr_multiplier(step, total_steps)
            opt.step()
            step += 1
            if lookahead is not None and step % 5 == 0:
                lookahead.update(model, decay=alpha[step].item())
            if step >= total_steps:
                break
        if lookahead is not None and step >= total_steps:
            lookahead.update(model, decay=1.0)                      # finish on the slow weights
        sync(device)
        seconds += time.perf_counter() - t0
        val = (infer(model, x_te, 0).argmax(1) == y_te).float().mean().item()   # not timed
        log.append(dict(epoch=epoch, train_loss=loss.item() / batch_size, val_acc=val, seconds=round(seconds, 3)))
        if verbose:
            print(f"  seed {seed}  epoch {epoch}  loss {loss.item() / batch_size:.4f}  val {val:.4f}  t {seconds:.1f}s")
        if step >= total_steps:
            break

    sync(device)
    t0 = time.perf_counter()
    logits = infer(model, x_te, args.tta)
    sync(device)
    seconds += time.perf_counter() - t0
    preds = logits.argmax(1)
    tta_acc = (preds == y_te).float().mean().item()
    return dict(seed=seed, epochs=epochs, steps=total_steps, seconds=seconds, tta_acc=tta_acc,
                log=log, preds=preds.cpu().numpy().astype(np.int64))


# ---------------------------------------------------------------------------
# Given: main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="folder that holds (or will hold) cifar-10-batches-py/")
    ap.add_argument("--download", action="store_true", help="download CIFAR-10 (163 MB) if it is missing")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=HYP["epochs"])
    ap.add_argument("--tta", type=int, default=HYP["tta_level"], choices=[0, 1, 2])
    ap.add_argument("--no-whiten", action="store_true")
    ap.add_argument("--no-dirac", action="store_true")
    ap.add_argument("--no-scalebias", action="store_true")
    ap.add_argument("--no-lookahead", action="store_true")
    ap.add_argument("--no-altflip", action="store_true")
    ap.add_argument("--no-warmup-run", action="store_true", help="skip the untimed warm-up run")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the best available)")
    ap.add_argument("--tag", default="main", help="name for this configuration in out/ (e.g. no_whiten)")
    ap.add_argument("--out", type=Path, default=HERE / "out")
    args = ap.parse_args(argv)

    ex = load_exercises()
    device = pick_device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    x_tr, y_tr, x_te, y_te = load_cifar10(args.data, args.download)
    mean = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)

    def prep(x):
        x = ((torch.from_numpy(x).float() / 255 - mean) / std).to(device=device, dtype=dtype)
        return x.contiguous(memory_format=torch.channels_last) if device.type == "cuda" else x

    data = dict(x_tr=prep(x_tr), y_tr=torch.from_numpy(y_tr).to(device),
                x_te=prep(x_te), y_te=torch.from_numpy(y_te).to(device))
    print(f"device: {device_name(device)}, dtype {dtype}, torch {torch.__version__}")

    if not args.no_warmup_run:                  # cuDNN autotuning and allocator warm-up, not timed or saved
        print("warm-up run (1 epoch, discarded)")
        warm = argparse.Namespace(**{**vars(args), "epochs": 1.0})
        train_run(10_000, data, HYP, warm, ex, device, dtype, verbose=False)

    args.out.mkdir(parents=True, exist_ok=True)
    config = {k: getattr(args, k) for k in ("epochs", "tta", "no_whiten", "no_dirac", "no_scalebias",
                                            "no_lookahead", "no_altflip")}
    results = []
    for seed in range(args.first_seed, args.first_seed + args.runs):
        r = train_run(seed, data, HYP, args, ex, device, dtype)
        np.save(args.out / f"preds_{args.tag}_seed{seed}.npy", r.pop("preds"))
        r.update(tag=args.tag, gpu=device_name(device), torch=torch.__version__, config=config)
        (args.out / f"run_{args.tag}_seed{seed}.json").write_text(json.dumps(r, indent=1))
        results.append(r)
        print(f"run seed {seed}: tta accuracy {r['tta_acc']:.4f} in {r['seconds']:.2f} s")
    accs = np.array([r["tta_acc"] for r in results])
    secs = np.array([r["seconds"] for r in results])
    print(f"[{args.tag}] {len(results)} runs: accuracy {accs.mean():.4f} +- {accs.std(ddof=1) if len(accs) > 1 else 0:.4f}, "
          f"time {secs.mean():.2f} s per run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
