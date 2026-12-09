"""Week 11 build (reference solution): modernize a small LM, then fit a compute-optimal scaling law.

    python weeks/w11/build/starter.py ladder  --train TRAIN.npy --valid VALID.npy
    python weeks/w11/build/starter.py sweep   --train TRAIN.npy --valid VALID.npy
    python weeks/w11/build/starter.py fit                      # writes out/prediction.json
    python weeks/w11/build/starter.py holdout --train TRAIN.npy --valid VALID.npy
    python weeks/w11/build/evaluate.py                         # PASS/FAIL against the targets

TRAIN.npy / VALID.npy are 1-D uint16 arrays of token ids: TinyStories encoded with your CS336 A1
BPE tokenizer (10,000 tokens, <|endoftext|> between stories). The defaults are the Week 8 build's
weeks/w08/build/out/ts_train.npy and ts_valid.npy. Every run appends one JSON line to
out/runs.jsonl; evaluate.py grades that log. Add --device cpu|mps|cuda and, if memory is short,
--micro-batch 8. Handout: weeks/w11/build/BUILD.md.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "check.py").exists())   # ~/ml-learning
W8_OUT = ROOT / "weeks" / "w08" / "build" / "out"                  # Week 8 build: your A1 tokens
CONTEXT = 256          # tokens per training sequence (the A1 TinyStories setting)
BATCH = 64             # sequences per step: 16,384 tokens per optimizer step
MICRO_BATCH = 16       # sequences per forward/backward; gradients accumulate to BATCH (--micro-batch)
EVAL_TOKENS = 2**19    # validation tokens scored at the end of every run (fixed prefix of VALID)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 10_000
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    n_kv_heads: int = 8            # GQA: n_heads must be a multiple of n_kv_heads
    d_ff: int = 704                # dense FFN width (SwiGLU: ~8/3 d, GELU: 4 d)
    norm: str = "rmsnorm"          # "layernorm" | "rmsnorm"
    pos: str = "rope"              # "learned" | "rope"
    ffn: str = "swiglu"            # "gelu" | "swiglu"
    qk_norm: bool = False
    n_experts: int = 0             # 0 = dense FFN; > 0 = MoE with that many routed experts
    top_k: int = 2
    d_expert: int = 352            # width of each expert's SwiGLU
    bias_update: float = 1e-3      # DeepSeek-V3 aux-loss-free bias step (gamma)
    rope_theta: float = 10_000.0
    context: int = CONTEXT

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


def swiglu_width(d_model: int) -> int:
    """~8/3 d_model rounded to a multiple of 64 (the A1 rule)."""
    return max(64, 64 * round(8 * d_model / 3 / 64))


def flop_params(cfg: ModelConfig) -> int:
    """Parameters that cost FLOPs per token: everything except the input and position embedding
    lookups. For MoE only the router and the top_k active experts count (Exercise 1)."""
    d, hd = cfg.d_model, cfg.head_dim
    attn = d * cfg.n_heads * hd * 2 + d * cfg.n_kv_heads * hd * 2       # Wq, Wo, Wk, Wv
    norms = (2 if cfg.norm == "rmsnorm" else 4) * d + (2 * hd if cfg.qk_norm else 0)
    if cfg.n_experts:
        ffn = d * cfg.n_experts + cfg.top_k * 3 * d * cfg.d_expert
    else:
        ffn = (3 if cfg.ffn == "swiglu" else 2) * d * cfg.d_ff
    final_norm = d if cfg.norm == "rmsnorm" else 2 * d
    return cfg.n_layers * (attn + ffn + norms) + final_norm + d * cfg.vocab_size


def train_flops_per_token(cfg: ModelConfig) -> float:
    """6 N_flop plus the attention-score term 12 * L * T * d_attn (Chinchilla App. F convention:
    QK^T and AV each 2 T d_attn FLOPs per token per layer forward, x3 for training)."""
    return 6.0 * flop_params(cfg) + 12.0 * cfg.n_layers * cfg.context * cfg.n_heads * cfg.head_dim


def kv_bytes_per_token(cfg: ModelConfig, bytes_per_elem: int = 2) -> int:
    return 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * bytes_per_elem


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)   # same math as your A1 RMSNorm


def make_norm(cfg: ModelConfig, d: int) -> nn.Module:
    return RMSNorm(d) if cfg.norm == "rmsnorm" else nn.LayerNorm(d)


def rope_tables(cfg: ModelConfig, device) -> tuple[torch.Tensor, torch.Tensor]:
    hd = cfg.head_dim
    inv = cfg.rope_theta ** (-torch.arange(0, hd, 2, dtype=torch.float32) / hd)      # (hd/2,)
    ang = torch.arange(cfg.context, dtype=torch.float32)[:, None] * inv[None, :]     # (T, hd/2)
    return ang.cos().to(device), ang.sin().to(device)


def apply_rope(x, cos, sin):
    """RoPE in the half-split layout: pair (x[i], x[i + hd/2]) is rotated by m * theta_i.
    It equals RoFormer eq. 34 (interleaved pairs) up to a fixed permutation of the head dims,
    which Wq and Wk absorb, and it avoids a strided copy (Exercise 4 implements both layouts).
    x: (B, H, T, hd); cos, sin: (T, hd/2)."""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        hd = cfg.head_dim
        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * hd, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * hd, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * hd, bias=False)
        self.wo = nn.Linear(cfg.n_heads * hd, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(hd) if cfg.qk_norm else None
        self.k_norm = RMSNorm(hd) if cfg.qk_norm else None

    def forward(self, x, rope):
        B, T, _ = x.shape
        c, hd = self.cfg, self.cfg.head_dim
        q = self.wq(x).view(B, T, c.n_heads, hd).transpose(1, 2)
        k = self.wk(x).view(B, T, c.n_kv_heads, hd).transpose(1, 2)
        v = self.wv(x).view(B, T, c.n_kv_heads, hd).transpose(1, 2)
        if self.q_norm is not None:                      # QK-norm before RoPE (OLMo 2 / Qwen3)
            q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            cos, sin = rope
            q, k = apply_rope(q, cos[:T], sin[:T]), apply_rope(k, cos[:T], sin[:T])
        if c.n_kv_heads != c.n_heads:                    # GQA: query head h reads KV head h // group
            g = c.n_heads // c.n_kv_heads
            k, v = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).reshape(B, T, c.n_heads * hd))


class SwiGLU(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.w1, self.w3 = nn.Linear(d, d_ff, bias=False), nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class GeluMLP(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.w1, self.w2 = nn.Linear(d, d_ff, bias=False), nn.Linear(d_ff, d, bias=False)

    def forward(self, x):
        return self.w2(F.gelu(self.w1(x)))


class MoE(nn.Module):
    """DeepSeek-V3-style routing: sigmoid affinities, top-k chosen on (affinity + bias), gates
    normalized over the chosen experts from the affinities alone (eqs. 13-16). The bias is not
    trained by gradients: after each step it moves by gamma * sign(mean load - load) (Exercise 7)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(cfg.d_model, cfg.d_expert) for _ in range(cfg.n_experts)])
        self.register_buffer("bias", torch.zeros(cfg.n_experts))
        self.register_buffer("load", torch.zeros(cfg.n_experts))

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        s = torch.sigmoid(self.router(x).float())                         # (N, E) affinities
        idx = torch.topk(s + self.bias, self.cfg.top_k, dim=-1).indices   # selection uses the bias
        g = s.gather(1, idx)
        g = (g / g.sum(-1, keepdim=True)).to(x.dtype)                     # gates do not
        out = torch.zeros_like(x)
        flat_e, flat_t = idx.reshape(-1), torch.arange(x.shape[0], device=x.device).repeat_interleave(self.cfg.top_k)
        flat_g = g.reshape(-1)
        for e in range(self.cfg.n_experts):
            m = flat_e == e
            if m.any():
                t = flat_t[m]
                out.index_add_(0, t, self.experts[e](x[t]) * flat_g[m, None])   # index_add_, not +=
        if self.training:
            self.load = torch.bincount(flat_e, minlength=self.cfg.n_experts).float()
        return out.view(shape)

    @torch.no_grad()
    def update_bias(self):
        self.bias += self.cfg.bias_update * torch.sign(self.load.mean() - self.load)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n1, self.n2 = make_norm(cfg, cfg.d_model), make_norm(cfg, cfg.d_model)
        self.attn = Attention(cfg)
        if cfg.n_experts:
            self.ffn = MoE(cfg)
        elif cfg.ffn == "swiglu":
            self.ffn = SwiGLU(cfg.d_model, cfg.d_ff)
        else:
            self.ffn = GeluMLP(cfg.d_model, cfg.d_ff)

    def forward(self, x, rope):
        x = x + self.attn(self.n1(x), rope)
        return x + self.ffn(self.n2(x))


class TransformerLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.context, cfg.d_model) if cfg.pos == "learned" else None
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = make_norm(cfg, cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.rope = None
        for name, p in self.named_parameters():               # A1-style init
            if p.dim() == 2:
                if name.startswith("tok"):
                    nn.init.trunc_normal_(p, std=1.0, a=-3, b=3)
                elif name.startswith("pos"):                  # small, as in GPT-2 (std 0.02): positions
                    nn.init.trunc_normal_(p, std=0.02, a=-0.06, b=0.06)   # start as a nudge to the tokens
                else:
                    std = math.sqrt(2.0 / (p.shape[0] + p.shape[1]))
                    nn.init.trunc_normal_(p, std=std, a=-3 * std, b=3 * std)

    def forward(self, ids):
        T = ids.shape[1]
        x = self.tok(ids)
        if self.pos is not None:
            x = x + self.pos.weight[:T]
        rope = None
        if self.cfg.pos == "rope":
            if self.rope is None or self.rope[0].device != ids.device:
                self.rope = rope_tables(self.cfg, ids.device)
            rope = self.rope
        for b in self.blocks:
            x = b(x, rope)
        return self.head(self.norm(x))

    def moe_layers(self):
        return [b.ffn for b in self.blocks if isinstance(b.ffn, MoE)]


# ---------------------------------------------------------------------------
# Data, schedule, training
# ---------------------------------------------------------------------------
def load_tokens(path: str) -> np.ndarray:
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p, mmap_mode="r")
    return np.memmap(p, dtype=np.uint16, mode="r")


def get_batch(data: np.ndarray, rng: np.random.Generator, device, batch=BATCH, T=CONTEXT):
    start = rng.integers(0, len(data) - T - 1, size=batch)
    x = np.stack([data[s:s + T + 1] for s in start]).astype(np.int64)
    x = torch.from_numpy(x).to(device)
    return x[:, :-1], x[:, 1:]


def lr_at(step: int, total: int, peak: float, warmup_frac=0.05, final_frac=0.1) -> float:
    """Linear warmup, then cosine decay to final_frac * peak exactly at the last step."""
    warm = max(1, int(warmup_frac * total))
    if step < warm:
        return peak * (step + 1) / warm
    t = (step - warm) / max(1, total - warm)
    return peak * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


def default_lr(cfg: ModelConfig) -> float:
    """Peak LR shrinking like 1/d beyond d = 128: a muP-flavoured heuristic, not a tuned value
    (BUILD.md, "Learning rates", says how to check it)."""
    return 3e-3 * min(1.0, 128 / cfg.d_model)


@torch.no_grad()
def evaluate_loss(model, valid, device, tokens=EVAL_TOKENS) -> float:
    model.eval()
    n_seq = min(tokens // CONTEXT, (len(valid) - 1) // CONTEXT)
    total, count = 0.0, 0
    for i in range(0, n_seq, MICRO_BATCH):
        rows = range(i, min(n_seq, i + MICRO_BATCH))
        x = np.stack([valid[r * CONTEXT: r * CONTEXT + CONTEXT + 1] for r in rows]).astype(np.int64)
        x = torch.from_numpy(x).to(device)
        logits = model(x[:, :-1])
        total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), x[:, 1:].reshape(-1), reduction="sum").item()
        count += x[:, 1:].numel()
    model.train()
    return total / count


def device_auto() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_run(cfg: ModelConfig, train, valid, tokens: int, *, lr: float | None = None, seed: int = 0,
              device: str | None = None, log_every: int = 0, micro_batch: int | None = None) -> dict:
    """Train one model on `tokens` tokens and return its log row. Each optimizer step sees BATCH
    sequences, run as BATCH / micro_batch forward/backward passes whose gradients add up to the
    full-batch gradient (the 10K-vocab logits of 64 x 256 tokens are 655 MB in float32, and the loss
    and its backward keep several tensors that size: unsplit, a run passed 3 GB)."""
    micro_batch = micro_batch or MICRO_BATCH
    device = device or device_auto()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TransformerLM(cfg).to(device)
    lr = lr or default_lr(cfg)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.95), eps=1e-8)
    steps = max(1, round(tokens / (BATCH * CONTEXT)))
    t0, started = time.time(), time.strftime("%Y-%m-%dT%H:%M:%S")
    loss_ema, max_load = None, 0.0
    for step in range(steps):
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step, steps, lr)
        x, y = get_batch(train, rng, device)
        opt.zero_grad(set_to_none=True)
        step_loss, loads = 0.0, [0.0] * len(model.moe_layers())
        for xs, ys in zip(x.split(micro_batch), y.split(micro_batch)):
            logits = model(xs)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ys.reshape(-1)) * (len(xs) / len(x))
            loss.backward()                                   # gradients add up across micro-batches
            step_loss += loss.item()
            loads = [acc + m.load for acc, m in zip(loads, model.moe_layers())]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        for m, load in zip(model.moe_layers(), loads):
            m.load = load                                     # this step's counts over the whole batch
            m.update_bias()
            if step >= steps - 100:
                max_load = max(max_load, float(m.load.max() / m.load.mean()))
        loss_ema = step_loss if loss_ema is None else 0.98 * loss_ema + 0.02 * step_loss
        if not math.isfinite(loss_ema):
            break
        if log_every and step % log_every == 0:
            print(f"  step {step}/{steps} loss {loss_ema:.4f} lr {opt.param_groups[0]['lr']:.2e}", flush=True)
    seconds = time.time() - t0
    val = evaluate_loss(model, valid, device) if math.isfinite(loss_ema) else float("nan")
    used = steps * BATCH * CONTEXT
    return {
        "config": asdict(cfg), "seed": seed, "lr": lr, "steps": steps, "tokens": used,
        "n_params_total": sum(p.numel() for p in model.parameters()),
        "n_params_flop": flop_params(cfg), "flops": train_flops_per_token(cfg) * used,
        "kv_bytes_per_token": kv_bytes_per_token(cfg), "max_expert_load": max_load or None,
        "train_loss_ema": loss_ema, "val_loss": val, "seconds": round(seconds, 1),
        "tokens_per_s": round(used / seconds), "device": device,
        "started_at": started, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def append_log(out: Path, row: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def done_names(out: Path) -> set[str]:
    p = out / "runs.jsonl"
    if not p.exists():
        return set()
    return {json.loads(line)["name"] for line in p.read_text().splitlines() if line.strip()}


# ---------------------------------------------------------------------------
# Part A: the architecture ladder (each rung adds one change to the one above)
# ---------------------------------------------------------------------------
LADDER_TOKENS = 3_276_800      # 200 steps of 16,384 tokens (BUILD.md, "Calibration")
GPT2 = ModelConfig(d_model=192, n_layers=4, n_heads=6, n_kv_heads=6, d_ff=768,
                   norm="layernorm", pos="learned", ffn="gelu")
MODERN = replace(GPT2, norm="rmsnorm", pos="rope", ffn="swiglu", d_ff=512)
LADDER = [
    ("R0_gpt2", GPT2),                                                      # LayerNorm, learned pos, GELU 4d
    ("R1_rmsnorm", replace(GPT2, norm="rmsnorm")),
    ("R2_rope", replace(GPT2, norm="rmsnorm", pos="rope")),
    ("R3_swiglu", MODERN),                                                  # = your A1 architecture
    ("R4_qknorm", replace(MODERN, qk_norm=True)),
    ("R5_gqa", replace(MODERN, qk_norm=True, n_kv_heads=2)),                # 3 query heads per KV head
    # gamma 1e-2, not DeepSeek-V3's 1e-3: a sign step of 1e-3 moves a bias by at most 0.2 in 200 steps,
    # too little to balance the experts in so short a run (BUILD.md, "Calibration")
    ("R6_moe", replace(MODERN, qk_norm=True, n_kv_heads=2, n_experts=8, top_k=2, d_expert=256, bias_update=1e-2)),
]
NOISE_SEEDS = (1, 2)   # extra seeds of R3 to measure run-to-run noise


def run_ladder(args) -> None:
    out, train, valid = Path(args.out), load_tokens(args.train), load_tokens(args.valid)
    jobs = [(n, c, 0) for n, c in LADDER] + [(f"R3_swiglu_seed{s}", dict(LADDER)["R3_swiglu"], s) for s in NOISE_SEEDS]
    for name, cfg, seed in jobs:
        if name in done_names(out):
            continue
        r = train_run(cfg, train, valid, LADDER_TOKENS, lr=2e-3, seed=seed, device=args.device,
                      micro_batch=args.micro_batch)
        r.update(kind="ladder", name=name)
        append_log(out, r)
        print(f"{name:20s} val {r['val_loss']:.4f}  {r['seconds']:.0f}s  {r['tokens_per_s']:,} tok/s", flush=True)


# ---------------------------------------------------------------------------
# Part B: the IsoFLOP sweep, the fit, and the held-out prediction
# ---------------------------------------------------------------------------
def sweep_config(d_model: int) -> ModelConfig:
    """Fixed aspect ratio: head_dim 32, n_layers = n_heads = d_model / 32, SwiGLU, QK-norm, MHA."""
    L = max(1, d_model // 32)
    return ModelConfig(d_model=d_model, n_layers=L, n_heads=L, n_kv_heads=L, d_ff=swiglu_width(d_model), qk_norm=True)


BUDGETS = {3e13: (32, 64, 96, 128, 160), 1e14: (32, 64, 96, 128, 160), 3e14: (64, 96, 128, 160, 192)}
HOLDOUT_BUDGET = 1e15
SIZE_GRID = (32, 64, 96, 128, 160, 192, 224, 256, 288, 320)


def tokens_for(cfg: ModelConfig, budget: float) -> int:
    steps = max(1, round(budget / train_flops_per_token(cfg) / (BATCH * CONTEXT)))
    return steps * BATCH * CONTEXT


def run_sweep(args) -> None:
    out, train, valid = Path(args.out), load_tokens(args.train), load_tokens(args.valid)
    for budget, widths in BUDGETS.items():
        for d in widths:
            name = f"C{budget:.0e}_d{d}"
            if name in done_names(out):
                continue
            cfg = sweep_config(d)
            r = train_run(cfg, train, valid, tokens_for(cfg, budget), seed=0, device=args.device,
                          micro_batch=args.micro_batch)
            r.update(kind="sweep", name=name, budget=budget)
            append_log(out, r)
            print(f"{name:14s} N={r['n_params_flop'] / 1e6:5.2f}M D={r['tokens'] / 1e6:6.1f}M "
                  f"val {r['val_loss']:.4f} {r['seconds']:.0f}s", flush=True)


def isoflop_minima(runs: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Approach 2: per budget, fit loss = a (log N)^2 + b log N + c; return (C, N*, L*)."""
    Cs, Ns, Ls = [], [], []
    for budget in sorted({r["budget"] for r in runs}):
        rs = [r for r in runs if r["budget"] == budget]
        x = np.log([r["n_params_flop"] for r in rs])
        y = np.array([r["val_loss"] for r in rs])
        a, b, c = np.polyfit(x, y, 2)
        if a <= 0:
            raise ValueError(f"budget {budget:g}: IsoFLOP profile is not convex; add sizes around the minimum")
        x0 = -b / (2 * a)
        if not x.min() <= x0 <= x.max():
            raise ValueError(f"budget {budget:g}: IsoFLOP vertex lies outside the sampled sizes; add a size on that side")
        Cs.append(budget); Ns.append(math.exp(x0)); Ls.append(c - b * b / (4 * a))
    return np.array(Cs), np.array(Ns), np.array(Ls)


def power_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """y = k x^p by least squares in log-log space; returns (k, p)."""
    p, logk = np.polyfit(np.log(x), np.log(y), 1)
    return float(math.exp(logk)), float(p)


def fit_parametric(runs: list[dict], delta: float = 1e-3) -> dict:
    """Approach 3: Huber fit of L(N, D) = E + A / N^alpha + B / D^beta in log space (Exercise 9)."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp, softmax

    u = np.log([r["n_params_flop"] for r in runs])
    v = np.log([r["tokens"] for r in runs])
    y = np.log([r["val_loss"] for r in runs])

    def obj(t):
        a, b, e, al, be = t
        terms = np.stack([a - al * u, b - be * v, np.full_like(u, e)])
        res = logsumexp(terms, axis=0) - y
        ab = np.abs(res)
        w = softmax(terms, axis=0) * np.clip(res, -delta, delta)
        grad = np.array([w[0].sum(), w[1].sum(), w[2].sum(), -(w[0] * u).sum(), -(w[1] * v).sum()])
        return np.where(ab <= delta, 0.5 * res * res, delta * (ab - 0.5 * delta)).sum(), grad

    best = None
    for x0 in np.array(np.meshgrid((0.0, 5.0, 10.0), (0.0, 5.0, 10.0), (-0.5, 0.5, 1.0),
                                   (0.2, 0.5, 1.0), (0.2, 0.5, 1.0))).reshape(5, -1).T:
        r = minimize(obj, x0, jac=True, method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    a, b, e, al, be = best.x
    return {"E": float(np.exp(e)), "A": float(np.exp(a)), "B": float(np.exp(b)), "alpha": float(al), "beta": float(be)}


def parametric_loss(fit: dict, N: float, D: float) -> float:
    return fit["E"] + fit["A"] / N ** fit["alpha"] + fit["B"] / D ** fit["beta"]


def run_fit(args) -> None:
    out = Path(args.out)
    runs = [json.loads(l) for l in (out / "runs.jsonl").read_text().splitlines() if l.strip()]
    sweep = [r for r in runs if r["kind"] == "sweep" and math.isfinite(r["val_loss"])]
    C, N, Lmin = isoflop_minima(sweep)                  # Approach 2: one minimum per budget
    kN, a = power_fit(C, N)                             # N_opt = kN * C^a
    n_pred = kN * HOLDOUT_BUDGET ** a
    # the grid width whose FLOP-params are closest to the predicted N_opt (in log space)
    d = min(SIZE_GRID, key=lambda w: abs(math.log(flop_params(sweep_config(w)) / n_pred)))
    cfg = sweep_config(d)
    n_chosen, d_tokens = flop_params(cfg), tokens_for(cfg, HOLDOUT_BUDGET)
    fit = fit_parametric(sweep)                         # Approach 3: the loss surface
    kL, pL = power_fit(C, Lmin)                         # cross-check: IsoFLOP minimum loss vs C
    pred = {
        "holdout_budget": HOLDOUT_BUDGET, "a": a, "kN": kN, "n_opt_pred": n_pred,
        "chosen_d_model": d, "chosen_n_params_flop": n_chosen, "chosen_tokens": d_tokens,
        "parametric_fit": fit,
        "predicted_loss": parametric_loss(fit, n_chosen, d_tokens),   # graded by evaluate.py
        "predicted_loss_isoflop_powerlaw": kL * HOLDOUT_BUDGET ** pL,
        "isoflop_points": [{"budget": float(c), "n_opt": float(n), "loss_opt": float(l)} for c, n, l in zip(C, N, Lmin)],
        "made_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "prediction.json").write_text(json.dumps(pred, indent=2))
    print(json.dumps(pred, indent=2))


def run_holdout(args) -> None:
    out, train, valid = Path(args.out), load_tokens(args.train), load_tokens(args.valid)
    pred = json.loads((out / "prediction.json").read_text())
    cfg = sweep_config(pred["chosen_d_model"])
    name = f"holdout_C{pred['holdout_budget']:.0e}_d{cfg.d_model}"
    if name in done_names(out):
        return
    r = train_run(cfg, train, valid, tokens_for(cfg, pred["holdout_budget"]), seed=0, device=args.device,
                  log_every=200, micro_batch=args.micro_batch)
    r.update(kind="holdout", name=name, budget=pred["holdout_budget"])
    append_log(out, r)
    err = (r["val_loss"] - pred["predicted_loss"]) / pred["predicted_loss"]
    print(f"{name}: val {r['val_loss']:.4f} vs predicted {pred['predicted_loss']:.4f} ({err:+.2%})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["ladder", "sweep", "fit", "holdout"])
    ap.add_argument("--train", default=str(W8_OUT / "ts_train.npy"))
    ap.add_argument("--valid", default=str(W8_OUT / "ts_valid.npy"))
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--micro-batch", type=int, default=MICRO_BATCH,
                    help="sequences per forward pass (lower it if you run out of memory)")
    args = ap.parse_args(argv)
    {"ladder": run_ladder, "sweep": run_sweep, "fit": run_fit, "holdout": run_holdout}[args.part](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
