"""Week 7 build: a character-level GPT on Tiny Shakespeare, plus ablations.

    python weeks/w07/build/starter.py --run baseline              # the main model
    python weeks/w07/build/starter.py --run no_pos                # one ablation
    python weeks/w07/build/starter.py --run all                   # baseline + every ablation
    python weeks/w07/build/starter.py --run baseline --max_iters 200 --device cpu   # smoke test
    python weeks/w07/build/evaluate.py                            # PASS/FAIL against the target

Writes to weeks/w07/build/out/ (gitignored):
    ckpt_<run>.pt      {"config": dict, "model": state_dict, "vocab": str, "iter": int, "val_loss": float}
    log_<run>.csv      iter, train_loss, val_loss, lr, seconds
    sample_<run>.txt   500 sampled characters
    ablations.json     {run: {"val_loss", "best_iter", "iters", "params", "seconds", "diverged"}}

The data loading, the batching, the schedule, the training loop and the logging
are done for you. You write the model: every class or method that raises
NotImplementedError (CausalSelfAttention, MLP, Block, GPT.forward, GPT.generate).
Handout: weeks/w07/build/BUILD.md. Lecture notes: weeks/w07/notes.md.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import time
import urllib.request
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


# ---------------------------------------------------------------------------
# Data (done for you; evaluate.py uses the same split and vocabulary)
# ---------------------------------------------------------------------------
def load_text(out: Path = OUT) -> str:
    """Tiny Shakespeare (1,115,394 characters), downloaded once into out/input.txt."""
    path = out / "input.txt"
    if not path.exists():
        out.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(DATA_URL, timeout=60) as r:
            path.write_bytes(r.read())
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise RuntimeError(f"{path} is not the expected Tiny Shakespeare file; delete it and rerun")
    return raw.decode("utf-8")


def encode_splits(text: str) -> tuple[str, torch.Tensor, torch.Tensor]:
    """Sorted character vocabulary (65 chars) and the 90/10 train/val split of nanoGPT."""
    vocab = "".join(sorted(set(text)))
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(len(ids) * 0.9)
    return vocab, ids[:n], ids[n:]


def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: str, gen: torch.Generator):
    """Random windows: x = data[i:i+T], y = data[i+1:i+T+1] (targets are inputs shifted by one)."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=gen)
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


# ---------------------------------------------------------------------------
# Model (YOUR WORK in the starter; solved here)
# ---------------------------------------------------------------------------
@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2
    use_pos_emb: bool = True      # ablation no_pos sets False
    use_residual: bool = True     # ablation no_residual sets False
    use_layernorm: bool = True    # ablation no_layernorm sets False (every LayerNorm becomes Identity)


def _norm(cfg: GPTConfig) -> nn.Module:
    return nn.LayerNorm(cfg.n_embd) if cfg.use_layernorm else nn.Identity()


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with one fused QKV projection."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.resid_drop = nn.Dropout(cfg.dropout)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)                          # 3 x (B, T, C)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))  # (B, h, T, d)
        # Same math as softmax(q k^T / sqrt(d) + causal mask) v, as one fused kernel.
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)                 # concatenate the heads
        return self.resid_drop(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.c_proj(F.gelu(self.c_fc(x))))


class Block(nn.Module):
    """Pre-LN block: x + attn(ln(x)), then x + mlp(ln(x)). Without residuals: x = f(ln(x))."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1, self.ln_2 = _norm(cfg), _norm(cfg)
        self.attn, self.mlp = CausalSelfAttention(cfg), MLP(cfg)
        self.use_residual = cfg.use_residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_residual:
            x = x + self.attn(self.ln_1(x))
            return x + self.mlp(self.ln_2(x))
        x = self.attn(self.ln_1(x))
        return self.mlp(self.ln_2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.use_pos_emb else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = _norm(cfg)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight                              # weight tying
        self.apply(self._init_weights)
        for name, p in self.named_parameters():                            # GPT-2 scaled residual init
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx (B, T) int64 with T <= block_size -> logits (B, T, vocab_size)."""
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"sequence length {T} > block_size {self.cfg.block_size}"
        x = self.wte(idx)                                                  # (B, T, C)
        if self.wpe is not None:
            x = x + self.wpe(torch.arange(T, device=idx.device))           # broadcast (T, C)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))                                  # (B, T, V)

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 gen: torch.Generator | None = None) -> torch.Tensor:
        """Sample max_new_tokens characters, cropping the context to the last block_size."""
        for _ in range(max_new_tokens):
            logits = self(idx[:, -self.cfg.block_size :])[:, -1, :] / temperature
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=gen)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


# ---------------------------------------------------------------------------
# Training (done for you)
# ---------------------------------------------------------------------------
ABLATIONS = {
    "baseline": {},
    "no_pos": {"use_pos_emb": False},
    "no_residual": {"use_residual": False},
    "one_head": {"n_head": 1},
    "no_layernorm": {"use_layernorm": False},
}


@dataclass
class TrainConfig:
    batch_size: int = 64
    max_iters: int = 5000
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_iters: int = 100
    weight_decay: float = 0.1
    beta2: float = 0.99
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_iters: int = 200
    seed: int = 1337


def lr_at(it: int, tc: TrainConfig) -> float:
    """Linear warmup, then cosine decay from lr to min_lr at max_iters (nanoGPT's schedule)."""
    if it < tc.warmup_iters:
        return tc.lr * (it + 1) / (tc.warmup_iters + 1)
    ratio = min(1.0, (it - tc.warmup_iters) / max(1, tc.max_iters - tc.warmup_iters))
    return tc.min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (tc.lr - tc.min_lr)


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def estimate_loss(model, data, tc, cfg, device, gen, ctx) -> float:
    model.eval()
    losses = []
    for _ in range(tc.eval_iters):
        x, y = get_batch(data, tc.batch_size, cfg.block_size, device, gen)
        with ctx():
            logits = model(x)
        losses.append(F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1)).item())
    model.train()
    return sum(losses) / len(losses)


def train_one(run: str, tc: TrainConfig, device: str, out: Path = OUT) -> dict:
    text = load_text(out)
    vocab, train_ids, val_ids = encode_splits(text)
    cfg = replace(GPTConfig(vocab_size=len(vocab)), **ABLATIONS[run])
    torch.manual_seed(tc.seed)
    model = GPT(cfg).to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=tc.lr, betas=(0.9, tc.beta2))
    use_fp16 = device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False)  # T4: fp16 + loss scaling
    amp_dtype = torch.float16 if use_fp16 else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    # Mixed precision on CUDA only; MPS and CPU train in float32.
    ctx = (lambda: torch.autocast("cuda", dtype=amp_dtype)) if device == "cuda" else contextlib.nullcontext
    g_train = torch.Generator().manual_seed(tc.seed)
    g_eval = torch.Generator().manual_seed(tc.seed + 1)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / f"log_{run}.csv"
    best, best_iter, diverged, t0 = float("inf"), -1, False, time.time()
    print(f"[{run}] {model.num_params() / 1e6:.2f}M parameters on {device}")
    with open(log_path, "w", newline="") as fh:
        log = csv.writer(fh)
        log.writerow(["iter", "train_loss", "val_loss", "lr", "seconds"])
        for it in range(tc.max_iters + 1):
            lr = lr_at(it, tc)
            for group in opt.param_groups:
                group["lr"] = lr
            if it % tc.eval_interval == 0 or it == tc.max_iters:
                tr = estimate_loss(model, train_ids, tc, cfg, device, g_eval, ctx)
                va = estimate_loss(model, val_ids, tc, cfg, device, g_eval, ctx)
                log.writerow([it, f"{tr:.4f}", f"{va:.4f}", f"{lr:.2e}", f"{time.time() - t0:.1f}"])
                fh.flush()
                print(f"[{run}] iter {it:5d}  train {tr:.4f}  val {va:.4f}  ({time.time() - t0:.0f} s)")
                if not math.isfinite(va):
                    diverged = True
                    break
                if va < best:
                    best, best_iter = va, it
                    torch.save({"config": asdict(cfg), "model": model.state_dict(), "vocab": vocab,
                                "iter": it, "val_loss": va}, out / f"ckpt_{run}.pt")
            if it == tc.max_iters:
                break
            x, y = get_batch(train_ids, tc.batch_size, cfg.block_size, device, g_train)
            with ctx():
                logits = model(x)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            scaler.step(opt)
            scaler.update()
    seconds = time.time() - t0
    if best_iter >= 0:  # sample from the best checkpoint
        model.load_state_dict(torch.load(out / f"ckpt_{run}.pt", map_location=device)["model"])
        model.eval()
        start = torch.zeros((1, 1), dtype=torch.long, device=device)      # vocab[0] is "\n"
        torch.manual_seed(0)
        ids = model.generate(start, 500)
        (out / f"sample_{run}.txt").write_text("".join(vocab[i] for i in ids[0].tolist()))
    result = {"val_loss": None if best_iter < 0 else round(best, 4), "best_iter": best_iter,
              "iters": tc.max_iters, "params": model.num_params(), "seconds": round(seconds, 1),
              "diverged": diverged}
    table_path = out / "ablations.json"
    table = json.loads(table_path.read_text()) if table_path.exists() else {}
    table[run] = result
    table_path.write_text(json.dumps(table, indent=2))
    print(f"[{run}] best val {best:.4f} at iter {best_iter}, {seconds:.0f} s")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="baseline", choices=[*ABLATIONS, "all"])
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--max_iters", type=int, default=TrainConfig.max_iters)
    ap.add_argument("--eval_iters", type=int, default=TrainConfig.eval_iters)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    tc = TrainConfig(max_iters=args.max_iters, eval_iters=args.eval_iters)
    runs = list(ABLATIONS) if args.run == "all" else [args.run]
    for run in runs:
        train_one(run, tc, pick_device(args.device), args.out)


if __name__ == "__main__":
    main()
