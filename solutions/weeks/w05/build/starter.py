"""Week 5 build: an airbench-style CIFAR-10 speed run. REFERENCE SOLUTION.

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
            torch.nn.init.dirac_(self.weight.data[: self.weight.size(1)])   # first c_in filters copy the input


class ConvGroup(nn.Module):
    """conv -> 2x2 max-pool -> BN -> GELU -> conv -> BN -> GELU."""

    def __init__(self, c_in: int, c_out: int, bn_momentum: float, dirac: bool = True):
        super().__init__()
        self.conv1, self.pool = Conv(c_in, c_out, dirac), nn.MaxPool2d(2)
        self.norm1, self.conv2 = BatchNorm(c_out, bn_momentum), Conv(c_out, c_out, dirac)
        self.norm2, self.activ = BatchNorm(c_out, bn_momentum), nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.activ(self.norm1(self.pool(self.conv1(x))))
        return self.activ(self.norm2(self.conv2(x)))


class Mul(nn.Module):
    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return x * self.scale


def make_net(hyp: dict, dirac: bool = True) -> nn.Sequential:
    """2x2 whitening conv (24 channels, bias) -> GELU -> 3 ConvGroups -> 3x3 max-pool -> linear / 9."""
    w1, w2, w3 = hyp["widths"]
    whiten_width = 2 * 3 * 2 ** 2
    return nn.Sequential(
        nn.Conv2d(3, whiten_width, kernel_size=2, padding=0, bias=True),
        nn.GELU(),
        ConvGroup(whiten_width, w1, hyp["bn_momentum"], dirac),
        ConvGroup(w1, w2, hyp["bn_momentum"], dirac),
        ConvGroup(w2, w3, hyp["bn_momentum"], dirac),
        nn.MaxPool2d(3),
        nn.Flatten(),
        nn.Linear(w3, 10, bias=False),
        Mul(hyp["scaling_factor"]),
    )


def init_whitening(layer: nn.Conv2d, images: torch.Tensor, ex, whiten: bool = True) -> None:
    """Exercise 9: set the first conv's weights to whitening filters and freeze them (paper §3.2)."""
    if whiten:
        src = images.float() if images.device.type == "cuda" else images.float().cpu()   # MPS has no float64
        w = ex.patch_whitening_filters(src, kernel_size=2, eps=5e-4)
        layer.weight.data.copy_(w.to(layer.weight.dtype))
    layer.weight.requires_grad = False
    layer.bias.data.zero_()


# ---------------------------------------------------------------------------
# Optimization (paper §3.1, §3.4)
# ---------------------------------------------------------------------------
def make_optimizer(model: nn.Module, hyp: dict, scalebias: bool = True) -> torch.optim.SGD:
    """Nesterov SGD with airbench's decoupled hyperparameters and a 64x LR for BN biases."""
    kilostep_scale = 1024 * (1 + 1 / (1 - hyp["momentum"]))
    lr = hyp["lr"] / kilostep_scale                          # PyTorch's (coupled) learning rate
    wd = hyp["weight_decay"] * hyp["batch_size"] / kilostep_scale
    lr_biases = lr * (hyp["bias_scaler"] if scalebias else 1.0)
    norm_biases = [p for k, p in model.named_parameters() if "norm" in k and p.requires_grad]
    others = [p for k, p in model.named_parameters() if "norm" not in k and p.requires_grad]
    groups = [dict(params=norm_biases, lr=lr_biases, weight_decay=wd / lr_biases),   # lr * wd stays = wd
              dict(params=others, lr=lr, weight_decay=wd / lr)]
    opt = torch.optim.SGD(groups, momentum=hyp["momentum"], nesterov=True)
    for g in opt.param_groups:
        g["initial_lr"] = g["lr"]
    return opt


def lr_multiplier(step: int, total_steps: int) -> float:
    """Triangular schedule: 0.2 -> 1.0 over the first 23% of steps, then linearly down to 0.07."""
    warmup = int(total_steps * 0.23)
    if step < warmup:
        frac = step / warmup
        return 0.2 * (1 - frac) + 1.0 * frac
    frac = (step - warmup) / (total_steps - warmup)
    return 1.0 * (1 - frac) + 0.07 * frac


class Lookahead:
    """Lookahead (Zhang et al. 2019) as in airbench: every 5 steps pull the weights toward a slow EMA copy."""

    def __init__(self, model: nn.Module):
        self.slow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module, decay: float) -> None:
        for slow, fast in zip(self.slow.values(), model.state_dict().values()):
            if fast.dtype.is_floating_point:
                slow.lerp_(fast, 1 - decay)          # slow <- decay * slow + (1 - decay) * fast
                fast.copy_(slow)                     # and the fast weights restart from it


# ---------------------------------------------------------------------------
# Augmentation and test-time augmentation (paper §3.1, §3.5, §3.6)
# ---------------------------------------------------------------------------
def epoch_images(images: torch.Tensor, epoch: int, base_flips: torch.Tensor, hyp: dict, ex,
                 gen: torch.Generator, altflip: bool = True) -> torch.Tensor:
    """Exercise 5: one epoch of augmented training images (random translate + flip)."""
    n, pad = len(images), hyp["translate"]
    shifts = torch.randint(-pad, pad + 1, (n, 2), generator=gen).to(images.device)
    if altflip:
        flips = base_flips ^ bool(epoch % 2)     # alternating flip: odd epochs see the other half mirrored
    else:
        flips = (torch.rand(n, generator=gen) < 0.5).to(images.device)
    out = ex.crop_flip(images, shifts, flips, pad)
    return out.contiguous(memory_format=torch.channels_last) if images.device.type == "cuda" else out


@torch.no_grad()
def infer(model: nn.Module, images: torch.Tensor, tta_level: int, chunk: int = 2000) -> torch.Tensor:
    """Logits with test-time augmentation: 0 none, 1 mirror, 2 mirror + one-pixel translations."""
    def mirror(x):
        return 0.5 * model(x) + 0.5 * model(x.flip(-1))

    def mirror_translate(x):
        padded = F.pad(x, (1, 1, 1, 1), mode="reflect")
        shifted = 0.5 * mirror(padded[:, :, 0:32, 0:32]) + 0.5 * mirror(padded[:, :, 2:34, 2:34])
        return 0.5 * mirror(x) + 0.5 * shifted      # weights 0.25, 0.25 and 4 x 0.125, as in the paper

    fn = [model, mirror, mirror_translate][tta_level]
    model.eval()
    return torch.cat([fn(x).float() for x in images.split(chunk)])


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
