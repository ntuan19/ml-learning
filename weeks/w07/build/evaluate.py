"""Grade the Week 7 build: a character-level GPT on Tiny Shakespeare, plus ablations.

    python weeks/w07/build/evaluate.py                       # reads weeks/w07/build/out/
    python weeks/w07/build/evaluate.py --out DIR --model weeks/w07/build/starter.py --device cpu

It loads YOUR model class (GPT and GPTConfig from --model, default starter.py) and
the checkpoints that starter.py writes:
    ckpt_<run>.pt     {"config": dict, "model": state_dict, "vocab": str, ...}
    ablations.json    {run: {"val_loss", "iters", "diverged", ...}}
and recomputes everything itself on the validation split (the last 10% of the
text, 111,540 characters), so a number you typed by hand can't pass.

Checks (BUILD.md):
  1. The baseline is causal: changing tokens after position t never changes the
     logits at positions <= t. A model that peeks ahead gets a near-zero loss that
     means nothing, so this check comes first.
  2. Baseline validation loss <= 1.5 nats per character, measured over every
     position of non-overlapping block_size windows that cover the whole split.
  3. Every ablation (no_pos, no_residual, one_head, no_layernorm) is logged, was
     trained for as many iterations as the baseline, really changes the config
     field it claims to change, and its logged loss is within 0.05 of the loss
     recomputed from its checkpoint.
Exit code 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
TARGET = 1.5
HONESTY_TOL = 0.05
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
ABLATION_FIELDS = {          # run -> (config field, value it must have)
    "no_pos": ("use_pos_emb", False),
    "no_residual": ("use_residual", False),
    "one_head": ("n_head", 1),
    "no_layernorm": ("use_layernorm", False),
}


def load_text(out: Path) -> str:
    path = out / "input.txt"
    if not path.exists():
        out.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(DATA_URL, timeout=60) as r:
            path.write_bytes(r.read())
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise SystemExit(f"FAIL: {path} is not the expected Tiny Shakespeare file; delete it and rerun")
    return raw.decode("utf-8")


def load_model_module(path: Path):
    spec = importlib.util.spec_from_file_location("w07_learner_model", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod            # dataclasses look their module up while the file runs
    spec.loader.exec_module(mod)
    return mod


def build(mod, ckpt: dict, device: str):
    cfg = mod.GPTConfig(**ckpt["config"])
    model = mod.GPT(cfg)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg


@torch.no_grad()
def val_loss(model, val: torch.Tensor, block: int, device: str, batch: int = 32) -> float:
    """Mean next-character cross-entropy over every position of non-overlapping windows."""
    n_win = (len(val) - 1) // block
    x = val[: n_win * block].view(n_win, block)
    y = val[1 : n_win * block + 1].view(n_win, block)
    total, count = 0.0, 0
    for i in range(0, n_win, batch):
        xb, yb = x[i : i + batch].to(device), y[i : i + batch].to(device)
        logits = model(xb).float()
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum").item()
        count += yb.numel()
    return total / count


@torch.no_grad()
def is_causal(model, val: torch.Tensor, block: int, vocab_size: int, device: str) -> tuple[bool, str]:
    g = torch.Generator().manual_seed(0)
    T = min(block, 64)
    x = torch.stack([val[i : i + T] for i in (0, 1000, 50000, 100000)]).to(device)
    base = model(x).float()
    for t in (0, T // 3, T // 2, T - 2):
        y = x.clone()
        y[:, t + 1 :] = torch.randint(vocab_size, (x.size(0), T - t - 1), generator=g).to(device)
        diff = (model(y).float()[:, : t + 1] - base[:, : t + 1]).abs().max().item()
        if diff > 1e-4:
            return False, f"changing tokens after position {t} moved the logits at positions <= {t} by {diff:.2e}"
    return True, "future tokens never change past logits"


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def grade(out: Path, model_path: Path, device: str) -> bool:
    rows, ok = [], True

    def check(name: str, passed: bool, note: str) -> None:
        nonlocal ok
        ok &= bool(passed)
        rows.append((name, "PASS" if passed else "FAIL", note))

    text = load_text(out)
    vocab = "".join(sorted(set(text)))
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    val = ids[int(len(ids) * 0.9) :]
    ckpt_path = out / "ckpt_baseline.pt"
    if not ckpt_path.exists():
        print(f"FAIL: {ckpt_path} not found. Run `python weeks/w07/build/starter.py --run baseline` first.")
        return False
    try:
        mod = load_model_module(model_path)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model, cfg = build(mod, ckpt, device)
    except NotImplementedError as e:
        print(f"FAIL: your model is not finished ({e}).")
        return False
    if ckpt.get("vocab") != vocab:
        print("FAIL: the checkpoint's vocabulary differs from sorted(set(text)); use encode_splits() as given.")
        return False

    causal, why = is_causal(model, val, cfg.block_size, len(vocab), device)
    check("baseline is causal", causal, why)
    base = val_loss(model, val, cfg.block_size, device) if causal else float("nan")
    n_params = sum(p.numel() for p in model.parameters())
    check(f"baseline val loss <= {TARGET}", causal and base <= TARGET,
          f"{base:.4f} nats/char over {len(val):,} val chars, {n_params / 1e6:.2f}M params")

    table_path = out / "ablations.json"
    table = json.loads(table_path.read_text()) if table_path.exists() else {}
    base_iters = table.get("baseline", {}).get("iters")
    summary = [("baseline", base, table.get("baseline", {}).get("val_loss"))]
    for run, (field, value) in ABLATION_FIELDS.items():
        entry, path = table.get(run), out / f"ckpt_{run}.pt"
        if entry is None or not path.exists():
            check(f"ablation {run}", False, "missing from ablations.json or no checkpoint: run starter.py --run " + run)
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["config"].get(field) != value:
            check(f"ablation {run}", False, f"its config has {field}={ck['config'].get(field)!r}, expected {value!r}")
            continue
        if base_iters is not None and entry.get("iters") != base_iters:
            check(f"ablation {run}", False, f"trained {entry.get('iters')} iters, baseline {base_iters}: compare equal budgets")
            continue
        m, c = build(mod, ck, device)
        got = val_loss(m, val, c.block_size, device)
        logged = entry.get("val_loss")
        honest = logged is not None and math.isfinite(got) and abs(got - logged) <= HONESTY_TOL
        note = f"recomputed {got:.4f}, logged {logged}" + (" (diverged)" if entry.get("diverged") else "")
        check(f"ablation {run}", honest, note)
        summary.append((run, got, logged))

    for name, status, note in rows:
        print(f"{status}  {name:32s} {note}")
    print("\nrun            val loss   vs baseline")
    for run, got, _ in summary:
        delta = "" if run == "baseline" or not math.isfinite(base) else f"{got - base:+.4f}"
        print(f"{run:14s} {got:8.4f}   {delta}")
    print(f"\nbuild target: {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--model", type=Path, default=HERE / "starter.py", help="file that defines GPT and GPTConfig")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    return 0 if grade(args.out, args.model, pick_device(args.device)) else 1


if __name__ == "__main__":
    sys.exit(main())
