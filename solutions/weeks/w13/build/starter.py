"""Week 13 build: LoRA SFT of Qwen2.5-0.5B into a chat model (reference solution).

    python weeks/w13/build/starter.py prepare        # sample + decontaminate the SFT data
    python weeks/w13/build/starter.py inspect        # print one example with its loss mask
    python weeks/w13/build/starter.py train          # LoRA SFT with your own loop
    python weeks/w13/build/starter.py chat "Write a haiku about rain. Use no commas."
    python weeks/w13/build/starter.py eval-commands  # the two lm-eval IFEval commands
    python weeks/w13/build/evaluate.py               # PASS/FAIL against the target

Everything lands in --out (default weeks/w13/build/out/). Handout: weeks/w13/build/BUILD.md.
Needs (on Colab or your GPU box, not in ~/ml-env):
    pip install "transformers>=5.27" "peft>=0.22" "datasets>=5" pyarrow huggingface_hub "lm-eval[hf,ifeval]==0.4.13"
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
BASE_MODEL = "Qwen/Qwen2.5-0.5B"
BASE_REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
SFT_DATA = "allenai/tulu-3-sft-mixture"
SFT_REVISION = "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"
IF_SOURCE = "ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980"
IFEVAL = "google/IFEval"
IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
IGNORE = -100
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# Plain ChatML. The base tokenizer ships Qwen's chat template, which inserts a default
# system prompt ("You are a helpful assistant.") whenever there is none. We want exactly
# what we train on, so we replace it.
CHATML = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)
END_OF_TURN = "<|im_end|>"
PAD = "<|endoftext|>"
MULTI_TURN_CHECK = [  # always part of mask_check.json, so part A sees a multi-turn record
    {"role": "system", "content": "You are a concise assistant."},
    {"role": "user", "content": "Name a prime number above 10."},
    {"role": "assistant", "content": "11."},
    {"role": "user", "content": "Now one above 100, in words."},
    {"role": "assistant", "content": "One hundred and one."},
]


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------
def load_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    tok.chat_template = CHATML
    tok.eos_token = END_OF_TURN  # lm-eval and generate() stop on eos: make it the end of a turn
    tok.pad_token = PAD  # NOT eos, so masking padding can never mask the stop token (drill D2)
    return tok


def load_mixture_sample(n_if: int, n_general: int, seed: int) -> list[dict]:
    """Sample conversations from the Tulu 3 SFT mixture without loading all 939k rows.

    Reads only the `source` column first, picks row indices, then reads just those rows.
    Downloads the six parquet shards (about 1.4 GB) once into the Hugging Face cache.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(SFT_DATA, repo_type="dataset", revision=SFT_REVISION,
                                  allow_patterns=["data/*.parquet"]))
    shards = sorted((root / "data").glob("*.parquet"))
    where = []  # (shard, row, is_if)
    for s, f in enumerate(shards):
        for r, src in enumerate(pq.read_table(f, columns=["source"]).column("source").to_pylist()):
            where.append((s, r, src == IF_SOURCE))
    rng = random.Random(seed)
    if_rows = [w for w in where if w[2]]
    other = [w for w in where if not w[2]]
    picked = rng.sample(if_rows, min(len(if_rows), n_if)) + rng.sample(other, n_general)
    rows = []
    for s, f in enumerate(shards):
        idx = sorted(r for (ps, r, _) in picked if ps == s)
        if idx:
            rows += pq.read_table(f, columns=["id", "messages", "source"]).take(idx).to_pylist()
    rng.shuffle(rows)
    return rows


def load_ifeval_prompts() -> list[str]:
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(IFEVAL, "ifeval_input_data.jsonl", repo_type="dataset", revision=IFEVAL_REVISION)
    return [json.loads(line)["prompt"] for line in open(p)]


def ngram_contaminated(train_tokens: list[list[int]], test_tokens: list[list[int]],
                       n: int = 8, threshold: float = 0.5) -> set[int]:
    """Indices of TRAIN items that overlap some test item (Tulu 3 §3.2; your Exercise 6)."""
    index: dict[tuple, set[int]] = {}
    for i, toks in enumerate(train_tokens):
        for k in range(len(toks) - n + 1):
            index.setdefault(tuple(toks[k:k + n]), set()).add(i)
    flagged: set[int] = set()
    for toks in test_tokens:
        if len(toks) < n:
            continue
        covered: dict[int, set[int]] = {}
        for k in range(len(toks) - n + 1):
            for i in index.get(tuple(toks[k:k + n]), ()):
                covered.setdefault(i, set()).update(range(k, k + n))
        flagged |= {i for i, pos in covered.items() if len(pos) > threshold * len(toks)}
    return flagged


def assistant_spans(text: str, messages: list[dict]) -> list[tuple[int, int]]:
    """Character spans of every assistant answer plus the <|im_end|> that closes it."""
    spans, cursor = [], 0
    for m in messages:
        header = f"<|im_start|>{m['role']}\n"
        start = text.index(header, cursor) + len(header)
        end = start + len(m["content"]) + len(END_OF_TURN)
        assert text[end - len(END_OF_TURN):end] == END_OF_TURN, "template is not plain ChatML"
        if m["role"] == "assistant":
            spans.append((start, end))
        cursor = end
    return spans


def tokenize_with_mask(tok, messages: list[dict]) -> dict:
    """Render with CHATML, tokenize the whole string once, and label by character spans.

    labels[t] = input_ids[t] for tokens inside an assistant answer or its <|im_end|>;
    IGNORE elsewhere (system/user turns, role headers, the newline after <|im_end|>).
    Tokenizing the full string (not segment by segment) gives exactly the ids the model
    sees at inference; the offsets tell us which characters each token covers.
    """
    text = tok.apply_chat_template(messages, tokenize=False)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    spans = assistant_spans(text, messages)
    labels = [tid if b > a and any(s <= a and b <= e for s, e in spans) else IGNORE
              for tid, (a, b) in zip(enc["input_ids"], enc["offset_mapping"])]
    return {"text": text, "input_ids": enc["input_ids"], "labels": labels,
            "offsets": [list(o) for o in enc["offset_mapping"]]}


def clean(messages: list[dict]) -> list[dict] | None:
    msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
    body = msgs[1:] if msgs and msgs[0]["role"] == "system" else msgs
    ok = body and body[-1]["role"] == "assistant" and all(
        m["role"] == ("user" if k % 2 == 0 else "assistant") for k, m in enumerate(body))
    ok = ok and not any("<|im_start|>" in m["content"] or END_OF_TURN in m["content"] for m in msgs)
    return msgs if ok else None


def prepare(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    rows = load_mixture_sample(2 * args.n_if, 2 * args.n_general, args.seed)  # 2x: room for filtering
    kept = {"if": [], "general": []}
    want = {"if": args.n_if, "general": args.n_general}
    dropped = {"malformed": 0, "too_long": 0}
    for r in rows:
        kind = "if" if r["source"] == IF_SOURCE else "general"
        if len(kept[kind]) >= want[kind]:
            continue
        msgs = clean(r["messages"])
        if msgs is None:
            dropped["malformed"] += 1
            continue
        if len(tokenize_with_mask(tok, msgs)["input_ids"]) > args.max_len:
            dropped["too_long"] += 1
            continue
        kept[kind].append({"id": r["id"], "source": r["source"], "messages": msgs})
    data = kept["if"] + kept["general"]
    random.Random(args.seed).shuffle(data)

    # Tulu 3 §3.2: 8-gram overlap between the user turns and the IFEval prompts.
    user_tokens = [tok("\n".join(m["content"] for m in d["messages"] if m["role"] == "user"),
                       add_special_tokens=False)["input_ids"] for d in data]
    test_tokens = [tok(p, add_special_tokens=False)["input_ids"] for p in load_ifeval_prompts()]
    bad = ngram_contaminated(user_tokens, test_tokens)
    data = [d for i, d in enumerate(data) if i not in bad]

    val, train = data[: args.n_val], data[args.n_val:]
    for name, part in (("train", train), ("val", val)):
        with open(out / f"{name}.jsonl", "w") as f:
            for d in part:
                f.write(json.dumps(d) + "\n")
    report = {"n_train": len(train), "n_val": len(val), "n_if": len(kept["if"]), "n_general": len(kept["general"]),
              "decontaminated": len(bad), **dropped, "max_len": args.max_len, "seed": args.seed,
              "data": f"{SFT_DATA}@{SFT_REVISION}"}
    (out / "data_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def load_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def inspect(args) -> None:
    """Print one conversation token by token with its mask; write mask_check.json."""
    out = Path(args.out)
    tok = load_tokenizer()
    data = load_jsonl(out / "train.jsonl")
    multi = [d["messages"] for d in data if sum(m["role"] == "assistant" for m in d["messages"]) > 1]
    sample = [MULTI_TURN_CHECK] + multi[:3] + [d["messages"] for d in data[:12]]
    records = []
    for msgs in sample:
        rec = tokenize_with_mask(tok, msgs)
        last = max(k for k, m in enumerate(msgs) if m["role"] == "assistant")
        prompt = tok.apply_chat_template(msgs[:last], tokenize=False, add_generation_prompt=True)
        rec["prompt_ids"] = tok(prompt, add_special_tokens=False)["input_ids"]
        records.append({"messages": msgs, **rec})
    first = records[0]
    for t, l in zip(first["input_ids"], first["labels"]):
        print(f"{'TRAIN' if l != IGNORE else '  -  '} {t:>7} {tok.decode([t])!r}")
    (out / "mask_check.json").write_text(json.dumps(
        {"base_model": f"{BASE_MODEL}@{BASE_REVISION}", "end_of_turn": END_OF_TURN, "records": records}))
    print(f"wrote {out / 'mask_check.json'} ({len(records)} conversations)")


# ----------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------
def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def batches(examples: list[dict], batch_size: int, rng: random.Random):
    """Shuffle, then cut into optimizer batches of `batch_size` conversations."""
    order = list(range(len(examples)))
    rng.shuffle(order)
    for i in range(0, len(order) - batch_size + 1, batch_size):  # drop the ragged last batch
        yield [examples[j] for j in order[i:i + batch_size]]


def microbatches(batch: list[dict], max_tokens: int):
    """Sort by length and split so each padded micro-batch holds <= max_tokens tokens."""
    cur: list = []
    for e in sorted(batch, key=lambda e: len(e["input_ids"])):
        if cur and len(e["input_ids"]) * (len(cur) + 1) > max_tokens:
            yield cur
            cur = []
        cur.append(e)
    if cur:
        yield cur


def collate(mb: list[dict], pad_id: int, device: str):
    """Right-pad. Padding gets attention_mask 0 and label IGNORE (never found by token id)."""
    L = max(len(e["input_ids"]) for e in mb)
    ids = torch.full((len(mb), L), pad_id, dtype=torch.long)
    lab = torch.full((len(mb), L), IGNORE, dtype=torch.long)
    att = torch.zeros((len(mb), L), dtype=torch.long)
    for i, e in enumerate(mb):
        n = len(e["input_ids"])
        ids[i, :n] = torch.tensor(e["input_ids"])
        lab[i, :n] = torch.tensor(e["labels"])
        att[i, :n] = 1
    return ids.to(device), lab.to(device), att.to(device)


def summed_token_loss(model, ids, lab, att) -> torch.Tensor:
    """SUM of next-token cross-entropy over trained positions, computed in float32."""
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1),
                           ignore_index=IGNORE, reduction="sum")


def n_trained(batch: list[dict]) -> int:
    return sum(sum(1 for l in e["labels"][1:] if l != IGNORE) for e in batch)


@torch.no_grad()
def val_loss(model, val, pad_id, device, max_tokens, autocast) -> float:
    model.eval()
    tot = 0.0
    for mb in microbatches(val, max_tokens):
        ids, lab, att = collate(mb, pad_id, device)
        with autocast():
            tot += summed_token_loss(model, ids, lab, att).item()
    model.train()
    return tot / n_trained(val)


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    """Linear warmup to `peak`, then cosine decay to 0."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


def optimizer_step(model, batch, opt, params, scaler, autocast, pad_id, device, max_tokens) -> tuple[float, float]:
    """One step on `batch`, split into micro-batches; returns (token-mean loss, grad norm).

    Tulu 3 §4.3.2 / drill D1: every trained token in the step gets the same weight, however
    the batch is split, so divide each micro-batch's SUM by the step's total token count.
    """
    n_tok = n_trained(batch)
    running = 0.0
    for mb in microbatches(batch, max_tokens):
        ids, lab, att = collate(mb, pad_id, device)
        with autocast():
            loss = summed_token_loss(model, ids, lab, att) / n_tok
        scaler.scale(loss).backward()
        running += loss.item()
    scaler.unscale_(opt)
    gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
    scaler.step(opt)  # skipped automatically if an fp16 gradient overflowed
    scaler.update()
    opt.zero_grad(set_to_none=True)
    return running, gnorm


def precision(device: str, fp16: bool):
    """bf16 autocast where supported; fp16 + GradScaler only on request; else fp32."""
    if device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        return (lambda: torch.autocast("cuda", dtype=torch.bfloat16)), torch.amp.GradScaler("cuda", enabled=False), "bf16"
    if device == "cuda" and fp16:
        return (lambda: torch.autocast("cuda", dtype=torch.float16)), torch.amp.GradScaler("cuda"), "fp16+scaler"
    return contextlib.nullcontext, torch.amp.GradScaler("cpu", enabled=False), "fp32"


def train(args) -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    out = Path(args.out)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device()
    tok = load_tokenizer()
    tr = [tokenize_with_mask(tok, d["messages"]) for d in load_jsonl(out / "train.jsonl")]
    va = [tokenize_with_mask(tok, d["messages"]) for d in load_jsonl(out / "val.jsonl")]
    autocast, scaler, mode = precision(device, args.fp16)

    # fp32 primary weights; autocast runs the matmuls in bf16/fp16.
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=torch.float32).to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none",
                     target_modules=TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    getattr(model, "print_healthcheck", model.print_trainable_parameters)()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"device {device}, precision {mode}, trainable {sum(p.numel() for p in params):,}")
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)

    total = (len(tr) // args.batch_size) * args.epochs
    warmup = max(1, int(0.03 * total))
    log = open(out / "train_log.jsonl", "w")
    v0 = val_loss(model, va, tok.pad_token_id, device, args.max_tokens, autocast)
    log.write(json.dumps({"step": 0, "val_loss": v0}) + "\n")
    print(f"step 0 val_loss {v0:.4f}")
    step, t0 = 0, time.time()
    for _ in range(args.epochs):
        for batch in batches(tr, args.batch_size, rng):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, args.lr, warmup)
            loss, gnorm = optimizer_step(model, batch, opt, params, scaler, autocast,
                                         tok.pad_token_id, device, args.max_tokens)
            step += 1
            rec = {"step": step, "train_loss": loss, "grad_norm": gnorm, "lr": opt.param_groups[0]["lr"],
                   "minutes": (time.time() - t0) / 60}
            if step % args.eval_every == 0 or step == total:
                rec["val_loss"] = val_loss(model, va, tok.pad_token_id, device, args.max_tokens, autocast)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 10 == 0 or "val_loss" in rec:
                print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
    adapter = out / "adapter"
    model.save_pretrained(adapter)
    tok.save_pretrained(adapter)  # carries the ChatML template and eos = <|im_end|> to lm-eval
    print(f"saved adapter and tokenizer to {adapter} ({(time.time() - t0) / 60:.1f} min)")


def chat(args) -> None:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter = Path(args.out) / "adapter"
    tok = AutoTokenizer.from_pretrained(adapter)
    device = pick_device()
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=torch.float32)
    model = PeftModel.from_pretrained(model, adapter).to(device).eval()
    prompt = tok.apply_chat_template([{"role": "user", "content": args.prompt}], tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    gen = model.generate(**ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                         eos_token_id=[tok.convert_tokens_to_ids(END_OF_TURN), tok.convert_tokens_to_ids(PAD)])
    new = gen[0, ids["input_ids"].shape[1]:]
    stopped = bool(len(new)) and new[-1].item() == tok.convert_tokens_to_ids(END_OF_TURN)
    print(tok.decode(new, skip_special_tokens=True))
    print(f"[{len(new)} tokens, {'stopped at <|im_end|>' if stopped else 'did NOT stop'}]")


def eval_commands(args) -> None:
    out = Path(args.out).resolve()
    dtype = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False) else "float16"
    model = f"pretrained={BASE_MODEL},revision={BASE_REVISION},dtype={dtype}"
    common = f"--tasks ifeval --batch_size {args.eval_batch_size} --log_samples"
    print("# 1) base model on raw prompts, as on the Open LLM Leaderboard")
    print(f"lm_eval --model hf --model_args {model} {common} --output_path {out}/ifeval_base")
    print("# 2) your adapter, with the ChatML template and eos = <|im_end|> saved next to it")
    print(f"lm_eval --model hf --model_args {model},peft={out}/adapter,tokenizer={out}/adapter "
          f"--apply_chat_template {common} --output_path {out}/ifeval_sft")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "inspect", "train", "chat", "eval-commands"])
    ap.add_argument("prompt", nargs="?", default="Write a haiku about rain. Use no commas.")
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-if", type=int, default=4000, help="instruction-following conversations")
    ap.add_argument("--n-general", type=int, default=6000, help="conversations from every other source")
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16, help="conversations per optimizer step")
    ap.add_argument("--max-tokens", type=int, default=2048, help="padded tokens per micro-batch")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--grad-ckpt", action="store_true", help="recommended on a 16 GB T4")
    ap.add_argument("--fp16", action="store_true", help="fp16 autocast + GradScaler on GPUs without bf16 (T4)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    args = ap.parse_args()
    {"prepare": prepare, "inspect": inspect, "train": train, "chat": chat, "eval-commands": eval_commands}[args.cmd](args)


if __name__ == "__main__":
    main()
