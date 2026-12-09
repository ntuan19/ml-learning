"""Week 18 build: flow matching on CIFAR-10 (solved reference).

Part A, the graded target: your sampler on the released TorchCFM I-CFM checkpoint.
    pip install torchcfm==1.0.7 clean-fid==0.1.35
    python weeks/w18/build/starter.py reproduce --ckpt cfm_cifar10_weights_step_400000.pt --out out
    python weeks/w18/build/evaluate.py --samples out/repro.npz --reproduce       # FID-50k, PASS/FAIL

Part B, your own model (report only):
    python weeks/w18/build/starter.py train  --out out                          # resumable
    python weeks/w18/build/starter.py sample --out out --n 10000 --steps 50     # writes out/samples.npz
    python weeks/w18/build/evaluate.py --samples out/samples.npz                # FID-10k REPORT

The data loading, the U-Net, the training loop, checkpointing, the TorchCFM loader and the
command line are done for you. Fill in every TODO (each raises NotImplementedError until
you do): `flow_matching_loss`, `ema_update`, `velocity_step` and `to_uint8`. Conventions
are those of Lipman et al. (2022) and TorchCFM: t = 0 is noise x0 ~ N(0, I), t = 1 is
data x1, and the model v(x, t) predicts the velocity of the straight path
x_t = (1 - t) x0 + t x1. Handout: weeks/w18/build/BUILD.md.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import pickle
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DATA_DIR = Path.home() / ".cache" / "ml-learning" / "cifar10"
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"


# ---------------------------------------------------------------------------
# Data (done for you)
# ---------------------------------------------------------------------------
def load_cifar10_train(data_dir: Path = DATA_DIR) -> np.ndarray:
    """The 50,000 CIFAR-10 training images as uint8, shape (50000, 32, 32, 3).

    Downloads the official 163 MB archive once, checks its MD5 before unpickling it,
    and caches the decoded array as cifar10_train_uint8.npy.
    """
    data_dir = Path(data_dir)
    cache = data_dir / "cifar10_train_uint8.npy"
    if cache.exists():
        return np.load(cache)
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "cifar-10-python.tar.gz"
    if not archive.exists():
        print(f"downloading {CIFAR_URL} -> {archive}")
        urllib.request.urlretrieve(CIFAR_URL, archive)
    md5 = hashlib.md5(archive.read_bytes()).hexdigest()
    if md5 != CIFAR_MD5:
        raise RuntimeError(f"{archive} has MD5 {md5}, expected {CIFAR_MD5}: delete it and retry")
    batches = []
    with tarfile.open(archive, "r:gz") as tar:
        for i in range(1, 6):
            f = tar.extractfile(f"cifar-10-batches-py/data_batch_{i}")
            batches.append(pickle.load(f, encoding="bytes")[b"data"])   # (10000, 3072) uint8
    x = np.concatenate(batches).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy()
    np.save(cache, x)
    return x


def to_model_space(images_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 (B, 32, 32, 3) in [0, 255] -> float (B, 3, 32, 32) in [-1, 1]."""
    return images_uint8.permute(0, 3, 1, 2).float().div(127.5).sub(1.0)


# ---------------------------------------------------------------------------
# The U-Net velocity field (done for you): a small DDPM-style U-Net
# ---------------------------------------------------------------------------
def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10_000.0) -> torch.Tensor:
    """Transformer sinusoidal embedding of t in [0, 1] (scaled by 1000, as in DDPM)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = 1000.0 * t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, t_dim: int, dropout: float):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(32, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.temb = nn.Linear(t_dim, c_out)
        self.norm2, self.conv2 = nn.GroupNorm(32, c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        nn.init.zeros_(self.conv2.weight)             # each block starts as the identity
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return self.skip(x) + h


class AttnBlock(nn.Module):
    def __init__(self, c: int, heads: int = 4):
        super().__init__()
        self.norm, self.qkv, self.proj, self.heads = nn.GroupNorm(32, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1), heads
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W).unbind(1)
        out = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.proj(out.transpose(-1, -2).reshape(B, C, H, W))


class UNet(nn.Module):
    """U-Net v(x, t): (B, 3, 32, 32) x (B,) -> (B, 3, 32, 32).

    Resolutions 32 -> 16 -> 8 with channels ch * mults, num_res ResBlocks per level on the
    way down and num_res + 1 on the way up (with skip connections), and self-attention in
    the 8x8 middle (add 16 to attn_res for attention at 16x16 too, as DDPM does; it costs
    about 40% more time per step). ch=64, mults=(1, 2, 2), num_res=2 has 6.1M parameters.
    Dropout defaults to 0: DDPM's 0.1 matters for 800k-step runs, not for this one.
    """

    def __init__(self, ch: int = 64, mults=(1, 2, 2), num_res: int = 2, attn_res=(), dropout: float = 0.0):
        super().__init__()
        self.ch, t_dim = ch, 4 * ch
        self.t_mlp = nn.Sequential(nn.Linear(ch, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.conv_in = nn.Conv2d(3, ch, 3, padding=1)
        self.down, chans, c, res = nn.ModuleList(), [ch], ch, 32
        for i, m in enumerate(mults):
            for _ in range(num_res):
                blocks = [ResBlock(c, ch * m, t_dim, dropout)]
                c = ch * m
                if res in attn_res:
                    blocks.append(AttnBlock(c))
                self.down.append(nn.ModuleList(blocks))
                chans.append(c)
            if i != len(mults) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, stride=2, padding=1)]))
                chans.append(c)
                res //= 2
        self.mid = nn.ModuleList([ResBlock(c, c, t_dim, dropout), AttnBlock(c), ResBlock(c, c, t_dim, dropout)])
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(num_res + 1):
                blocks = [ResBlock(c + chans.pop(), ch * m, t_dim, dropout)]
                c = ch * m
                if res in attn_res:
                    blocks.append(AttnBlock(c))
                self.up.append(nn.ModuleList(blocks))
            if i != 0:
                self.up.append(nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, c, 3, padding=1)]))
                res *= 2
        self.out = nn.Sequential(nn.GroupNorm(32, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))

    @staticmethod
    def _run(blocks, h, temb):
        for b in blocks:
            h = b(h, temb) if isinstance(b, ResBlock) else b(h)
        return h

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.t_mlp(timestep_embedding(t, self.ch))
        h = self.conv_in(x)
        hs = [h]
        for blocks in self.down:
            h = self._run(blocks, h, temb)
            hs.append(h)
        h = self._run(self.mid, h, temb)
        for blocks in self.up:
            if isinstance(blocks[0], ResBlock):
                h = torch.cat([h, hs.pop()], dim=1)
            h = self._run(blocks, h, temb)
        return self.out(h)


# ---------------------------------------------------------------------------
# TODO 1: the conditional flow matching loss (Lipman et al. 2022, eq. 23, sigma_min = 0)
# ---------------------------------------------------------------------------
def flow_matching_loss(model: nn.Module, x1: torch.Tensor, t_sampling: str = "uniform") -> torch.Tensor:
    """Conditional flow matching loss on a batch of data x1 (B, 3, 32, 32) in [-1, 1].

    Draw noise x0 ~ N(0, I) and one time per image, t ~ U[0, 1] ("uniform") or
    t = sigmoid(n) with n ~ N(0, 1) ("logit_normal", Esser et al. 2024). Build
    x_t = (1 - t) x0 + t x1 and regress model(x_t, t) on the target u = x1 - x0.
    Return the mean squared error over all elements (a scalar).
    """
    B = x1.shape[0]
    x0 = torch.randn_like(x1)
    if t_sampling == "uniform":
        t = torch.rand(B, device=x1.device)
    elif t_sampling == "logit_normal":
        t = torch.sigmoid(torch.randn(B, device=x1.device))
    else:
        raise ValueError(t_sampling)
    tb = t.view(B, 1, 1, 1)                          # broadcast one time per image
    xt = (1 - tb) * x0 + tb * x1                     # the straight path, eq. 22 with sigma_min = 0
    return F.mse_loss(model(xt, t), x1 - x0)         # eq. 23: the target is constant along the path


# ---------------------------------------------------------------------------
# TODO 2: exponential moving average of the weights
# ---------------------------------------------------------------------------
@torch.no_grad()
def ema_update(ema: nn.Module, model: nn.Module, decay: float) -> None:
    """In place: ema_p <- decay * ema_p + (1 - decay) * p for every parameter (copy buffers)."""
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.lerp_(p, 1.0 - decay)                     # pe + (1 - decay) * (p - pe)
    for be, b in zip(ema.buffers(), model.buffers()):
        be.copy_(b)


# ---------------------------------------------------------------------------
# TODO 3: one step of the ODE solver dx/dt = v(x, t)
# ---------------------------------------------------------------------------
@torch.no_grad()
def velocity_step(model: nn.Module, x: torch.Tensor, t: float, h: float, method: str = "euler") -> torch.Tensor:
    """Advance x from time t to t + h.

    "euler":    x + h v(x, t)                                      (1 evaluation)
    "midpoint": x + h v(x + h/2 v(x, t), t + h/2)                  (2 evaluations)
    "heun":     x + h/2 (k1 + k2), k1 = v(x, t), k2 = v(x + h k1, t + h)   (2 evaluations)
    The model takes t as a (B,) tensor.
    """
    tt = lambda s: torch.full((x.shape[0],), s, device=x.device)
    k1 = model(x, tt(t))
    if method == "euler":
        return x + h * k1
    if method == "midpoint":
        return x + h * model(x + 0.5 * h * k1, tt(t + 0.5 * h))
    if method == "heun":
        return x + 0.5 * h * (k1 + model(x + h * k1, tt(t + h)))
    raise ValueError(method)


# ---------------------------------------------------------------------------
# TODO 4: model space back to image bytes
# ---------------------------------------------------------------------------
def to_uint8(x: torch.Tensor) -> np.ndarray:
    """float (B, 3, 32, 32), nominally in [-1, 1] -> uint8 (B, 32, 32, 3).

    Clamp to [-1, 1] FIRST (ODE samples overshoot slightly), map to [0, 255], round.
    """
    x = ((x.clamp(-1, 1) + 1) * 127.5).round()
    return x.to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


# ---------------------------------------------------------------------------
# Sampling, training, command line (done for you)
# ---------------------------------------------------------------------------
@torch.no_grad()
def sample(model: nn.Module, n: int, steps: int, method: str, device, seed: int = 0, batch: int = 500,
           fp16: bool = False) -> np.ndarray:
    """n images as uint8 (n, 32, 32, 3): integrate from t = 0 (noise) to t = 1 (data)."""
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for i in range(0, n, batch):
        x = torch.randn(min(batch, n - i), 3, 32, 32, generator=g).to(device)
        h = 1.0 / steps
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=fp16 and device.type == "cuda"):
            for k in range(steps):
                x = velocity_step(model, x, k * h, h, method).float()   # keep the state x in fp32
        out.append(to_uint8(x))
    return np.concatenate(out)


class TimeFirst(nn.Module):
    """Adapter: TorchCFM's U-Net is called as net(t, x); our sampler calls model(x, t)."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(t, x)


def load_torchcfm_icfm(path: str, device) -> nn.Module:
    """The released I-CFM CIFAR-10 model (EMA weights, 400k steps), built exactly as the
    TorchCFM repo's examples/images/cifar10/compute_fid.py builds it."""
    try:
        from torchcfm.models.unet.unet import UNetModelWrapper
    except ImportError as e:
        raise SystemExit("torchcfm is not installed: pip install torchcfm==1.0.7") from e
    net = UNetModelWrapper(dim=(3, 32, 32), num_res_blocks=2, num_channels=128, channel_mult=[1, 2, 2, 2],
                           num_heads=4, num_head_channels=64, attention_resolutions="16", dropout=0.1).to(device)
    state = torch.load(path, map_location=device, weights_only=True)["ema_model"]
    try:
        net.load_state_dict(state)
    except RuntimeError:                                    # saved from DataParallel: strip "module."
        net.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return TimeFirst(net).eval()


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(args) -> None:
    device = pick_device()
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = torch.from_numpy(load_cifar10_train(args.data)).to(device)        # 150 MB of uint8 on the GPU
    model = UNet(ch=args.ch).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    use_amp = device.type == "cuda"                                            # fp16 autocast on a T4
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    step, log = 0, []
    ckpt = out / "ckpt.pt"
    if ckpt.exists():                                                          # resume after a disconnect
        s = torch.load(ckpt, map_location=device)
        model.load_state_dict(s["model"]), ema.load_state_dict(s["ema"]), opt.load_state_dict(s["opt"])
        step, log = s["step"], s["log"]
        print(f"resumed from step {step}")
    print(f"device {device}, {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
    model.train()
    t0, running = time.time(), []
    while step < args.steps:
        idx = torch.randint(0, data.shape[0], (args.batch,), device=device)
        x1 = to_model_space(data[idx])
        flip = torch.rand(args.batch, device=device) < 0.5                     # random horizontal flips
        x1 = torch.where(flip[:, None, None, None], x1.flip(3), x1)
        for g in opt.param_groups:                                             # linear warmup, then constant
            g["lr"] = args.lr * min(1.0, (step + 1) / args.warmup)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            loss = flow_matching_loss(model, x1, args.t_sampling)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ema_update(ema, model, args.ema)
        step += 1
        running.append(loss.item())
        if step % 100 == 0:
            rec = {"step": step, "loss": float(np.mean(running)), "grad_norm": float(gnorm),
                   "sec": round(time.time() - t0, 1)}
            log.append(rec)
            running = []
            if step % 1000 == 0:
                print(json.dumps(rec), flush=True)
        if step % args.ckpt_every == 0 or step == args.steps:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "step": step, "log": log, "args": vars(args) | {"out": str(args.out), "data": str(args.data)}}, ckpt)
    (out / "train_log.json").write_text(json.dumps(log))


def sample_cmd(args) -> None:
    device = pick_device()
    s = torch.load(Path(args.out) / "ckpt.pt", map_location=device)
    model = UNet(ch=s["args"]["ch"]).to(device)
    model.load_state_dict(s["model" if args.raw else "ema"])
    t0 = time.time()
    imgs = sample(model, args.n, args.steps, args.method, device, seed=args.seed, fp16=args.fp16)
    path = Path(args.samples or Path(args.out) / "samples.npz")
    np.savez_compressed(path, images=imgs, steps=args.steps, method=args.method,
                        nfe=args.steps * (1 if args.method == "euler" else 2), train_step=s["step"], ema=not args.raw)
    print(f"wrote {path}: {imgs.shape} {imgs.dtype}, {time.time() - t0:.0f} s, checkpoint step {s['step']}")


def reproduce_cmd(args) -> None:
    """Part A: n Euler samples from the TorchCFM checkpoint, in resumable chunks."""
    device = pick_device()
    model = load_torchcfm_icfm(args.ckpt, device)
    tag = f"euler{args.steps}_seed{args.seed}_{'fp16' if args.fp16 else 'fp32'}_chunk{args.chunk}"
    parts = Path(args.out) / f"repro_parts_{tag}"                  # other settings never reuse these chunks
    parts.mkdir(parents=True, exist_ok=True)
    t0, chunks = time.time(), []
    for i, start in enumerate(range(0, args.n, args.chunk)):
        f = parts / f"part_{i:03d}.npy"
        if not f.exists():                                 # a Colab disconnect loses at most one chunk
            imgs = sample(model, min(args.chunk, args.n - start), args.steps, "euler", device,
                          seed=args.seed + i, batch=args.batch, fp16=args.fp16)
            np.save(f, imgs)
            print(f"{f.name}: {len(imgs)} images, {time.time() - t0:.0f} s so far", flush=True)
        chunks.append(np.load(f))
    imgs = np.concatenate(chunks)
    path = Path(args.samples or Path(args.out) / "repro.npz")
    np.savez_compressed(path, images=imgs, steps=args.steps, method="euler", nfe=args.steps, fp16=args.fp16)
    print(f"wrote {path}: {imgs.shape} {imgs.dtype}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--out", default=str(HERE / "out"))
    tr.add_argument("--data", default=str(DATA_DIR))
    tr.add_argument("--steps", type=int, default=30_000)
    tr.add_argument("--batch", type=int, default=128)
    tr.add_argument("--lr", type=float, default=2e-4)
    tr.add_argument("--warmup", type=int, default=500)
    tr.add_argument("--ema", type=float, default=0.999)
    tr.add_argument("--ch", type=int, default=64)
    tr.add_argument("--t-sampling", default="uniform", choices=["uniform", "logit_normal"])
    tr.add_argument("--ckpt-every", type=int, default=1000)
    tr.add_argument("--seed", type=int, default=0)
    sa = sub.add_parser("sample")
    sa.add_argument("--out", default=str(HERE / "out"))
    sa.add_argument("--samples", default=None, help="output .npz (default OUT/samples.npz)")
    sa.add_argument("--n", type=int, default=10_000)
    sa.add_argument("--steps", type=int, default=50)
    sa.add_argument("--method", default="euler", choices=["euler", "midpoint", "heun"])
    sa.add_argument("--raw", action="store_true", help="use the raw weights instead of the EMA")
    sa.add_argument("--seed", type=int, default=0)
    sa.add_argument("--fp16", action="store_true", help="fp16 autocast on CUDA (faster; see BUILD.md)")
    rp = sub.add_parser("reproduce")
    rp.add_argument("--ckpt", required=True, help="cfm_cifar10_weights_step_400000.pt from the TorchCFM release")
    rp.add_argument("--out", default=str(HERE / "out"))
    rp.add_argument("--samples", default=None, help="output .npz (default OUT/repro.npz)")
    rp.add_argument("--n", type=int, default=50_000)
    rp.add_argument("--steps", type=int, default=100)
    rp.add_argument("--chunk", type=int, default=2_500)
    rp.add_argument("--batch", type=int, default=500)
    rp.add_argument("--fp16", action="store_true", help="fp16 autocast on CUDA (faster; see BUILD.md)")
    rp.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"train": train, "sample": sample_cmd, "reproduce": reproduce_cmd}[args.cmd](args)


if __name__ == "__main__":
    main()
