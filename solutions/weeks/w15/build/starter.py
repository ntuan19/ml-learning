"""Week 15 build (reference solution): a Bradley-Terry reward model, then DPO of your W13 model.

Run on a free Colab or Kaggle GPU (one T4, 16 GB), one part per session:

    pip install -U transformers datasets peft accelerate
    python solutions/weeks/w15/build/starter.py rm    --out OUT
    python solutions/weeks/w15/build/starter.py dpo   --out OUT --policy PATH_OR_HUB_ID
    python solutions/weeks/w15/build/starter.py judge --out OUT --policy PATH_OR_HUB_ID
    python weeks/w15/build/evaluate.py --out OUT

Handout: weeks/w15/build/BUILD.md. This file mirrors weeks/w15/build/starter.py
with every TODO filled in. Only main() and the three part_* functions touch
Hugging Face libraries; everything above them is plain PyTorch and is what the
TODOs are about.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

DATASET = "trl-lib/ultrafeedback_binarized"
DATASET_REVISION = "47124cb5778f5d50de1c7676a412828f3ea7c555"   # 62,135 train / 1,000 test pairs
RM_BASE = "Qwen/Qwen2-0.5B-Instruct"                           # the calibration run's base model
FALLBACK_POLICY = "Qwen/Qwen2-0.5B-Instruct"                   # only if you have no W13 checkpoint
JUDGE = "Skywork/Skywork-Reward-V2-Qwen3-1.7B"                 # the gold RM: never trained on here
SEED = 0
N_RM_TRAIN = 10_000          # training pairs for Part A
N_DPO_TRAIN = 10_000         # training pairs for Part B
N_JUDGE = 300                # held-out prompts for the judged win rate
TRAIN_MAX_TOKENS = 1024      # longer training pairs are skipped (about 1 in 10)
SCORE_MAX_TOKENS = 2048      # test pairs are all scored, truncated at this length
MAX_NEW_TOKENS = 512
BETA = 0.1


# ---------------------------------------------------------------------------
# Data: chat formatting and padding (given)
# ---------------------------------------------------------------------------
def split_conversation(example: dict) -> tuple[list[dict], str, str]:
    """(prompt messages, chosen reply, rejected reply) from one ultrafeedback_binarized row."""
    chosen, rejected = example["chosen"], example["rejected"]
    if chosen[:-1] != rejected[:-1] or chosen[-1]["role"] != "assistant" or rejected[-1]["role"] != "assistant":
        raise ValueError("expected two conversations that share the prompt and end in an assistant turn")
    return chosen[:-1], chosen[-1]["content"], rejected[-1]["content"]


def encode(tokenizer, prompt_msgs: list[dict], reply: str) -> tuple[list[int], int]:
    """Token ids of the chat-formatted prompt + reply, and the number of prompt tokens.

    The prompt (with the assistant header) and the reply suffix are tokenized
    separately and concatenated, so the response mask is exact for every template.
    """
    prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(
        prompt_msgs + [{"role": "assistant", "content": reply}], tokenize=False
    )
    if not full_text.startswith(prompt_text):
        raise ValueError("chat template output for the prompt is not a prefix of the full conversation")
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    reply_ids = tokenizer(full_text[len(prompt_text):], add_special_tokens=False)["input_ids"]
    return prompt_ids + reply_ids, len(prompt_ids)


def collate(examples: list[tuple[list[int], int]], pad_id: int, max_len: int | None = None):
    """Right-pad (ids, n_prompt) pairs into (input_ids, attention_mask, response_mask), each (B, T) long.

    Sequences longer than max_len are cut at the right (only used when scoring test pairs).
    """
    if max_len is not None:
        examples = [(ids[:max_len], min(n, max_len)) for ids, n in examples]
    T = max(len(ids) for ids, _ in examples)
    input_ids = torch.full((len(examples), T), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(examples), T), dtype=torch.long)
    response_mask = torch.zeros((len(examples), T), dtype=torch.long)
    for b, (ids, n_prompt) in enumerate(examples):
        input_ids[b, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention_mask[b, : len(ids)] = 1
        response_mask[b, n_prompt : len(ids)] = 1
    return input_ids, attention_mask, response_mask


# ---------------------------------------------------------------------------
# TODO 1-4: the four functions from this week's exercises
# ---------------------------------------------------------------------------
def last_token_scores(values: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """TODO 1: (B, T) per-position values -> (B,) value at each row's last real token.

    Batches are right-padded; attention_mask is 1 on real tokens. Debug drill D1.
    """
    last = attention_mask.long().sum(dim=1) - 1                        # debug drill D1
    return values[torch.arange(values.shape[0], device=values.device), last]


def bt_loss(r_chosen: torch.Tensor, r_rejected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """TODO 2: mean -log sigmoid(r_chosen - r_rejected) and accuracy (ties count 1/2). Exercise 1."""
    margin = r_chosen - r_rejected
    acc = ((margin > 0).float() + 0.5 * (margin == 0).float()).mean().detach()
    return -F.logsigmoid(margin).mean(), acc


def sequence_logps(logits: torch.Tensor, input_ids: torch.Tensor, response_mask: torch.Tensor) -> torch.Tensor:
    """TODO 3: (B,) summed log-probs of the response tokens (logits[:, t] predicts token t + 1). Exercise 2."""
    logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
    tok = logp.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    return (tok * response_mask[:, 1:].to(tok.dtype)).sum(dim=-1)


def dpo_loss(pc, pr, rc, rr, beta: float):
    """TODO 4: per-pair DPO losses (B,), and detached implicit rewards beta * (pi - ref) for chosen and rejected. Exercise 8."""
    h = (pc - pr) - (rc - rr)
    return -F.logsigmoid(beta * h), beta * (pc - rc).detach(), beta * (pr - rr).detach()


# ---------------------------------------------------------------------------
# Models and training steps
# ---------------------------------------------------------------------------
class RewardModel(torch.nn.Module):
    """A transformer backbone with a scalar value head, read at the last real token (N+ Detail 12)."""

    def __init__(self, backbone: torch.nn.Module, hidden_size: int):
        super().__init__()
        self.backbone = backbone
        self.head = torch.nn.Linear(hidden_size, 1)
        torch.nn.init.zeros_(self.head.bias)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        values = self.head(h.float()).squeeze(-1)                        # (B, T)
        return last_token_scores(values, attention_mask)


def pair_batch(pairs, pad_id: int, max_len: int | None = None):
    """Stack chosen rows then rejected rows into one padded batch of 2B sequences."""
    chosen = [p["chosen"] for p in pairs]
    rejected = [p["rejected"] for p in pairs]
    return collate(chosen + rejected, pad_id, max_len)


def rm_step(model: RewardModel, pairs, pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """TODO 5: BT loss and accuracy of one micro-batch of pairs (one forward pass for both sides)."""
    ids, attn, _ = (t.to(device) for t in pair_batch(pairs, pad_id))
    scores = model(ids, attn)
    B = len(pairs)
    return bt_loss(scores[:B], scores[B:])


def pair_logps(model, pairs, pad_id: int, device, max_len: int | None = None):
    """Summed response log-probs (chosen (B,), rejected (B,)) under a causal LM."""
    ids, attn, resp = (t.to(device) for t in pair_batch(pairs, pad_id, max_len))
    logits = model(input_ids=ids, attention_mask=attn).logits
    lp = sequence_logps(logits, ids, resp)
    B = len(pairs)
    return lp[:B], lp[B:]


def dpo_step(policy, reference_off, pairs, pad_id: int, device, beta: float = BETA):
    """TODO 6: DPO loss, implicit-reward accuracy and mean rewards for one micro-batch.

    reference_off() is a context manager inside which `policy` computes the frozen
    reference (for a LoRA policy: policy.disable_adapter). Reference log-probs carry no grad.
    """
    with torch.no_grad(), reference_off():
        rc, rr = pair_logps(policy, pairs, pad_id, device)
    pc, pr = pair_logps(policy, pairs, pad_id, device)
    losses, cr, rj = dpo_loss(pc, pr, rc, rr, beta)
    acc = ((cr > rj).float() + 0.5 * (cr == rj).float()).mean()
    return losses.mean(), acc, cr.mean(), rj.mean()


def batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def train(step_fn, params, data: list, optimizer, micro_batch: int, accum: int,
          amp=nullcontext, scaler=None, log_every: int = 10, max_grad_norm: float = 1.0) -> list[dict]:
    """One epoch of gradient-accumulated training. step_fn(pairs) -> (loss, acc, *extras).

    Logs the averages over each accumulation window. `amp` makes a fresh autocast
    context for each forward pass; `scaler` is a GradScaler for float16 autocast
    (T4 GPUs have no bfloat16), or None.
    """
    log, t0, window = [], time.time(), []
    optimizer.zero_grad(set_to_none=True)
    for i, mb in enumerate(batches(data, micro_batch)):
        with amp():
            out = step_fn(mb)
        loss = out[0] / accum
        (scaler.scale(loss) if scaler is not None else loss).backward()
        window.append([float(x.detach()) if torch.is_tensor(x) else float(x) for x in out])
        if (i + 1) % accum == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            mean = [sum(col) / len(col) for col in zip(*window)]
            window = []
            row = {"step": (i + 1) // accum, "loss": mean[0], "acc": mean[1], "minutes": (time.time() - t0) / 60}
            if len(mean) > 2:
                row.update(chosen_reward=mean[2], rejected_reward=mean[3])
            log.append(row)
            if row["step"] % log_every == 0:
                print(json.dumps(row))
    return log


def update_log(out: Path, **fields) -> None:
    path = out / "log.json"
    log = json.loads(path.read_text()) if path.exists() else {}
    log.update(fields)
    path.write_text(json.dumps(log, indent=2))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


# ---------------------------------------------------------------------------
# The three parts (Hugging Face glue, given)
# ---------------------------------------------------------------------------
def load_pairs(tokenizer, split: str, n: int | None, max_tokens: int | None):
    """Encoded pairs from the pinned dataset revision; training pairs over max_tokens are skipped."""
    from datasets import load_dataset

    ds = load_dataset(DATASET, split=split, revision=DATASET_REVISION)
    if split == "train":
        ds = ds.shuffle(seed=SEED)
    pairs = []
    for idx, ex in enumerate(ds):
        prompt, chosen, rejected = split_conversation(ex)
        c, r = encode(tokenizer, prompt, chosen), encode(tokenizer, prompt, rejected)
        if max_tokens is not None and max(len(c[0]), len(r[0])) > max_tokens:
            continue
        pairs.append({"idx": idx, "prompt": prompt, "chosen": c, "rejected": r})
        if n is not None and len(pairs) == n:
            break
    return pairs


def dtype_for(device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16 if device.type == "cuda" else torch.float32


def autocast_and_scaler(device):
    """Mixed precision on GPU: bfloat16 where supported, else float16 with a GradScaler.

    Returns (a factory of autocast contexts, a GradScaler or None).
    """
    if device.type != "cuda":
        return nullcontext, None
    dt = dtype_for(device)
    scaler = torch.amp.GradScaler("cuda") if dt == torch.float16 else None
    return (lambda: torch.autocast("cuda", dtype=dt)), scaler


def part_rm(args, device) -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(RM_BASE)
    backbone = AutoModel.from_pretrained(RM_BASE, torch_dtype=torch.float32)
    backbone.config.use_cache = False
    if args.gradient_checkpointing:
        backbone.gradient_checkpointing_enable()
    if args.lora:
        backbone = get_peft_model(backbone, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules="all-linear"))
    model = RewardModel(backbone, backbone.config.hidden_size).to(device)
    for m in model.modules():                                              # N+ Detail 7: no dropout
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    train_pairs = load_pairs(tok, "train", N_RM_TRAIN, TRAIN_MAX_TOKENS)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    amp, scaler = autocast_and_scaler(device)
    model.train()
    log = train(lambda mb: rm_step(model, mb, tok.pad_token_id, device), params, train_pairs, opt,
                args.micro_batch, args.accum, amp, scaler)
    model.eval()
    test_pairs = load_pairs(tok, "test", None, None)
    rows = []
    with torch.no_grad(), amp():
        for mb in batches(test_pairs, args.micro_batch):
            ids, attn, _ = (t.to(device) for t in pair_batch(mb, tok.pad_token_id, SCORE_MAX_TOKENS))
            s = model(ids, attn).float().cpu()
            for k, p in enumerate(mb):
                rows.append({"idx": p["idx"], "chosen": float(s[k]), "rejected": float(s[len(mb) + k])})
    write_jsonl(args.out / "rm_test_scores.jsonl", rows)
    (args.out / "rm_train_log.json").write_text(json.dumps(log))
    update_log(args.out, rm_base_model=RM_BASE, rm_lora=bool(args.lora), rm_lr=args.lr,
               n_rm_train_pairs=len(train_pairs), rm_effective_batch=args.micro_batch * args.accum, seed=SEED)
    print(f"wrote {len(rows)} test scores to {args.out / 'rm_test_scores.jsonl'}")


def load_policy(args, device):
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.policy)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.policy, torch_dtype=torch.float32)
    model.config.use_cache = False
    adapter = args.out / "dpo_adapter"
    if args.part == "judge":
        if not adapter.exists():
            raise SystemExit(f"{adapter} not found: run the dpo part first, with the same --out")
        model = PeftModel.from_pretrained(model, str(adapter))
    else:
        if args.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0,
                                                 target_modules="all-linear", task_type="CAUSAL_LM"))
    return tok, model.to(device)


def part_dpo(args, device) -> None:
    tok, policy = load_policy(args, device)
    train_pairs = load_pairs(tok, "train", N_DPO_TRAIN, TRAIN_MAX_TOKENS)
    test_pairs = load_pairs(tok, "test", None, None)
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.RMSprop(params, lr=args.lr)
    amp, scaler = autocast_and_scaler(device)
    policy.train()
    for m in policy.modules():                                             # N+ Detail 7: no dropout
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    log = train(lambda mb: dpo_step(policy, policy.disable_adapter, mb, tok.pad_token_id, device, args.beta),
                params, train_pairs, opt, args.micro_batch, args.accum, amp, scaler)
    policy.eval()
    rows = []
    with torch.no_grad(), amp():
        for mb in batches(test_pairs, args.micro_batch):
            with policy.disable_adapter():
                rc, rr = pair_logps(policy, mb, tok.pad_token_id, device, SCORE_MAX_TOKENS)
            pc, pr = pair_logps(policy, mb, tok.pad_token_id, device, SCORE_MAX_TOKENS)
            for k, p in enumerate(mb):
                rows.append({"idx": p["idx"], "policy_chosen": float(pc[k]), "policy_rejected": float(pr[k]),
                             "ref_chosen": float(rc[k]), "ref_rejected": float(rr[k])})
    write_jsonl(args.out / "dpo_heldout_logps.jsonl", rows)
    (args.out / "dpo_train_log.json").write_text(json.dumps(log))
    policy.save_pretrained(str(args.out / "dpo_adapter"))
    update_log(args.out, beta=args.beta, policy_init=args.policy, dpo_lr=args.lr, n_dpo_train_pairs=len(train_pairs),
               dpo_effective_batch=args.micro_batch * args.accum, seed=SEED)
    print(f"wrote {len(rows)} held-out pairs to {args.out / 'dpo_heldout_logps.jsonl'}")


def part_judge(args, device) -> None:
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok, policy = load_policy(args, device)
    policy.eval()
    tok.padding_side = "left"                                              # batched generation
    ds = load_dataset(DATASET, split="test", revision=DATASET_REVISION).select(range(N_JUDGE))
    prompts = [split_conversation(ex)[0] for ex in ds]
    texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
    outputs = {"sft": [], "dpo": []}
    for name in ("sft", "dpo"):
        ctx = policy.disable_adapter if name == "sft" else nullcontext
        for chunk in batches(texts, args.gen_batch):
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            with torch.no_grad(), ctx():
                gen = policy.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                      use_cache=True, pad_token_id=tok.pad_token_id)
            for row in gen[:, enc["input_ids"].shape[1]:]:
                ids = [t for t in row.tolist() if t != tok.pad_token_id]
                outputs[name].append((tok.decode(ids, skip_special_tokens=True), len(ids)))
    del policy
    if device.type == "cuda":
        torch.cuda.empty_cache()

    jtok = AutoTokenizer.from_pretrained(JUDGE)
    judge = AutoModelForSequenceClassification.from_pretrained(JUDGE, torch_dtype=dtype_for(device), num_labels=1).to(device)
    judge.eval()

    def judge_score(prompt_msgs, reply) -> float:
        text = jtok.apply_chat_template(prompt_msgs + [{"role": "assistant", "content": reply}], tokenize=False)
        if jtok.bos_token is not None and text.startswith(jtok.bos_token):
            text = text[len(jtok.bos_token):]
        enc = jtok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            return float(judge(**enc).logits[0][0])

    rows, gens = [], []
    for i, p in enumerate(prompts):
        (d_txt, d_len), (s_txt, s_len) = outputs["dpo"][i], outputs["sft"][i]
        rows.append({"idx": i, "dpo_score": judge_score(p, d_txt), "sft_score": judge_score(p, s_txt),
                     "dpo_len": d_len, "sft_len": s_len})
        gens.append({"idx": i, "prompt": p, "dpo": d_txt, "sft": s_txt})
    write_jsonl(args.out / "judged.jsonl", rows)
    write_jsonl(args.out / "generations.jsonl", gens)
    update_log(args.out, judge=JUDGE, n_judged=len(rows), max_new_tokens=MAX_NEW_TOKENS, decoding="greedy")
    print(f"wrote {len(rows)} judged prompts to {args.out / 'judged.jsonl'}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["rm", "dpo", "judge"])
    ap.add_argument("--out", type=Path, required=True, help="output folder (keep it on Drive between sessions)")
    ap.add_argument("--policy", default=FALLBACK_POLICY, help="your merged W13 SFT checkpoint (path or hub id)")
    ap.add_argument("--lr", type=float, default=None, help="default 1e-5 for rm, 5e-6 for dpo")
    ap.add_argument("--beta", type=float, default=BETA)
    ap.add_argument("--micro-batch", type=int, default=1, help="pairs per forward pass")
    ap.add_argument("--accum", type=int, default=64, help="effective batch = micro-batch x accum pairs")
    ap.add_argument("--gen-batch", type=int, default=16)
    ap.add_argument("--lora", action="store_true", help="LoRA for the RM (full fine-tuning by default)")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    args = ap.parse_args(argv)
    if args.lr is None:
        args.lr = 1e-5 if args.part == "rm" else 5e-6
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    {"rm": part_rm, "dpo": part_dpo, "judge": part_judge}[args.part](args, device)


if __name__ == "__main__":
    main()
