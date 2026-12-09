"""Grade the Week 13 build: LoRA SFT of Qwen2.5-0.5B, checked three ways.

    python weeks/w13/build/evaluate.py                    # reads weeks/w13/build/out/
    python weeks/w13/build/evaluate.py --out DIR          # reads DIR/
    python weeks/w13/build/evaluate.py --part mask        # only part A (no GPU needed)

It reads what starter.py and lm-evaluation-harness write:
    mask_check.json         part A, from `starter.py inspect`: rendered text, token ids,
                            labels and character offsets for sample conversations
    train_log.jsonl         part B, from `starter.py train`: one JSON object per log line
    ifeval_base/, ifeval_sft/   part C, from the two `lm_eval ... --log_samples` runs
                            (results_<time>.json and samples_ifeval_<time>.jsonl, in a
                            sub-folder named after the model)

Checks (BUILD.md):
    A. Every record renders to plain ChatML; tokens fully inside an assistant answer
       (content plus its <|im_end|>) are trained with label == token id; tokens fully
       outside are -100; at least one multi-turn record; the generation prompt
       tokenizes to a prefix of the full conversation for >= 90% of records.
    B. val_loss is logged at step 0 and at the end, every loss is finite, the final
       val_loss is below the first, and training ran >= 100 optimizer steps.
    C. Both IFEval runs cover all 541 prompts with the default generation settings,
       the base run has no chat template, the SFT run has one, both start from the
       same base weights in the same dtype and the SFT run loads a LoRA adapter
       (peft=...). Target:
       prompt-level strict accuracy (SFT, with template) - (base, raw prompts)
       >= 8.0 points, and the paired-bootstrap 95% interval of the gain is above 0.

Only the standard library and NumPy are needed. Exit code 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
END_OF_TURN = "<|im_end|>"
IGNORE = -100
N_IFEVAL = 541           # google/IFEval prompts
MAX_GEN_TOKS = 1280      # lm-eval's ifeval.yaml default
TARGET_GAIN = 0.080      # +8.0 points of prompt-level strict accuracy
PREFIX_MIN = 0.90
MIN_STEPS = 100
N_BOOT = 10_000


def render_chatml(messages: list[dict], add_generation_prompt: bool = False) -> str:
    s = "".join(f"<|im_start|>{m['role']}\n{m['content']}{END_OF_TURN}\n" for m in messages)
    return s + ("<|im_start|>assistant\n" if add_generation_prompt else "")


def assistant_spans(messages: list[dict]) -> list[tuple[int, int]]:
    """Character spans [start, end) of each assistant answer plus its <|im_end|>."""
    spans, pos = [], 0
    for m in messages:
        head = f"<|im_start|>{m['role']}\n"
        start = pos + len(head)
        end = start + len(m["content"]) + len(END_OF_TURN)
        if m["role"] == "assistant":
            spans.append((start, end))
        pos = end + 1  # the newline after <|im_end|>
    return spans


class Report:
    def __init__(self) -> None:
        self.ok = True

    def check(self, name: str, passed: bool, detail: str = "") -> bool:
        self.ok &= bool(passed)
        print(f"{'PASS' if passed else 'FAIL'}  {name}" + (f": {detail}" if detail else ""))
        return passed

    @staticmethod
    def info(text: str) -> None:
        print(f"INFO  {text}")


# --------------------------------------------------------------------------- part A
def check_mask(path: Path, rep: Report) -> None:
    if not rep.check("A. mask_check.json exists", path.exists(), str(path)):
        return
    data = json.loads(path.read_text())
    records = data.get("records", [])
    rep.check("A. at least 8 records", len(records) >= 8, f"{len(records)} records")
    multi = sum(1 for r in records if sum(m["role"] == "assistant" for m in r["messages"]) >= 2)
    rep.check("A. at least one multi-turn record (>= 2 assistant turns)", multi >= 1, f"{multi} found")
    bad_text, bad_shape, wrong, eot_missed, prefix_ok = [], [], [], [], 0
    n_inside = n_outside = n_straddle = 0
    for k, r in enumerate(records):
        text, ids, labels, offsets = r["text"], r["input_ids"], r["labels"], r["offsets"]
        if text != render_chatml(r["messages"]):
            bad_text.append(k)
            continue
        if not (len(ids) == len(labels) == len(offsets)) or any(
            not (0 <= s <= e <= len(text)) for s, e in offsets
        ) or any(offsets[i][0] > offsets[i + 1][0] for i in range(len(offsets) - 1)):
            bad_shape.append(k)
            continue
        spans = assistant_spans(r["messages"])
        for t, (s, e) in enumerate(offsets):
            if s == e:
                continue
            inside = any(a <= s and e <= b for a, b in spans)
            overlap = any(s < b and a < e for a, b in spans)
            if inside:
                n_inside += 1
                if labels[t] != ids[t]:
                    wrong.append((k, t, text[s:e], "should be trained"))
            elif not overlap:
                n_outside += 1
                if labels[t] != IGNORE:
                    wrong.append((k, t, text[s:e], "should be -100"))
            else:
                n_straddle += 1
        for a, b in spans:  # the stop token itself must be a trained token
            hit = [t for t, (s, e) in enumerate(offsets) if s == b - len(END_OF_TURN) and e == b]
            if not hit or labels[hit[0]] != ids[hit[0]]:
                eot_missed.append(k)
        prompt = r.get("prompt_ids")
        if prompt is not None and ids[: len(prompt)] == prompt:
            prefix_ok += 1
    rep.check("A. text is the plain ChatML render of the messages", not bad_text,
              f"records {bad_text[:5]} differ (default system prompt? wrong template?)" if bad_text else "")
    rep.check("A. ids, labels and offsets line up", not bad_shape, f"records {bad_shape[:5]}" if bad_shape else "")
    detail = f"{n_inside} inside, {n_outside} outside, {n_straddle} straddling tokens"
    if wrong:
        k, t, piece, why = wrong[0]
        detail += f"; {len(wrong)} wrong, first: record {k} token {t} {piece!r} {why}"
    rep.check("A. labels: answers trained, everything else -100", not wrong and n_inside > 0, detail)
    rep.check(f"A. every assistant turn's {END_OF_TURN} is trained", not eot_missed,
              f"missing in records {sorted(set(eot_missed))[:5]}" if eot_missed else "")
    frac = prefix_ok / max(len(records), 1)
    rep.check("A. generation prompt tokenizes to a prefix of the conversation", frac >= PREFIX_MIN,
              f"{prefix_ok}/{len(records)} records")


# --------------------------------------------------------------------------- part B
def check_train(path: Path, rep: Report) -> None:
    if not rep.check("B. train_log.jsonl exists", path.exists(), str(path)):
        return
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    losses = [v for r in rows for key, v in r.items() if key.endswith("loss")]
    rep.check("B. every logged loss is finite", bool(losses) and all(math.isfinite(v) for v in losses),
              f"{len(losses)} values")
    val = [(r["step"], r["val_loss"]) for r in rows if "val_loss" in r]
    steps = max((r.get("step", 0) for r in rows), default=0)
    rep.check(f"B. at least {MIN_STEPS} optimizer steps", steps >= MIN_STEPS, f"last step {steps}")
    if not rep.check("B. val_loss logged at step 0 and at the end", len(val) >= 2 and val[0][0] == 0 and val[-1][0] == steps,
                     f"val_loss at steps {[s for s, _ in val][:3]}...{[s for s, _ in val][-1:]}" if val else "none"):
        return
    rep.check("B. final val_loss below the initial one", val[-1][1] < val[0][1],
              f"{val[0][1]:.4f} -> {val[-1][1]:.4f}")


# --------------------------------------------------------------------------- part C
def latest_run(folder: Path) -> tuple[Path, Path] | None:
    results = sorted(folder.rglob("results_*.json"), key=lambda p: p.stat().st_mtime)
    for res in reversed(results):
        stamp = res.stem[len("results_"):]
        samples = res.parent / f"samples_ifeval_{stamp}.jsonl"
        if samples.exists():
            return res, samples
    return None


def model_args(results: dict) -> dict:
    args = results.get("config", {}).get("model_args", {})
    if isinstance(args, dict):
        return {k: str(v) for k, v in args.items()}
    return dict(kv.split("=", 1) for kv in str(args).split(",") if "=" in kv)


def load_run(folder: Path, label: str, rep: Report):
    found = latest_run(folder) if folder.exists() else None
    if not rep.check(f"C. {label}: results and samples found", found is not None,
                     f"{found[0].name}" if found else f"no results_*.json + samples_ifeval_*.jsonl under {folder}"):
        return None
    res_path, samples_path = found
    res = json.loads(res_path.read_text())
    samples = {}
    for line in samples_path.read_text().splitlines():
        if line.strip():
            s = json.loads(line)
            samples[s["doc_id"]] = s
    n = res.get("n-samples", {}).get("ifeval", {}).get("effective")
    rep.check(f"C. {label}: all {N_IFEVAL} prompts (no --limit)", n == N_IFEVAL and len(samples) == N_IFEVAL,
              f"n-samples {n}, {len(samples)} sample lines")
    gen = res.get("configs", {}).get("ifeval", {}).get("generation_kwargs", {})
    greedy = not gen.get("do_sample", False) and float(gen.get("temperature", 0.0)) == 0.0
    rep.check(f"C. {label}: default generation settings", gen.get("max_gen_toks") == MAX_GEN_TOKS and greedy,
              f"max_gen_toks {gen.get('max_gen_toks')}, do_sample {gen.get('do_sample')}, temperature {gen.get('temperature')}")
    acc = np.array([float(samples[d]["prompt_level_strict_acc"]) for d in sorted(samples)])
    reported = res.get("results", {}).get("ifeval", {}).get("prompt_level_strict_acc,none")
    rep.check(f"C. {label}: samples agree with the results file",
              reported is not None and abs(acc.mean() - reported) < 1e-6,
              f"{acc.mean():.4f} from samples vs {reported}")
    return res, samples


def paired_bootstrap(diff: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summary(label: str, res: dict, samples: dict) -> None:
    r = res["results"]["ifeval"]
    p, i = r["prompt_level_strict_acc,none"], r["inst_level_strict_acc,none"]
    lengths = [len(str(s["filtered_resps"][0] if isinstance(s["filtered_resps"], list) else s["filtered_resps"]))
               for s in samples.values()]
    Report.info(f"{label}: prompt strict {100 * p:.2f}, inst strict {100 * i:.2f}, "
                f"prompt loose {100 * r['prompt_level_loose_acc,none']:.2f}, "
                f"leaderboard-style score {50 * (p + i):.2f}, median answer {int(np.median(lengths))} chars")


def check_ifeval(base_dir: Path, sft_dir: Path, rep: Report) -> None:
    base = load_run(base_dir, "base", rep)
    sft = load_run(sft_dir, "sft", rep)
    if base is None or sft is None:
        rep.check("C. IFEval gain", False, "needs both runs")
        return
    (bres, bs), (sres, ss) = base, sft
    rep.check("C. base run: raw prompts (no --apply_chat_template)", not bres.get("chat_template"),
              "the base model is scored on raw prompts, as on the Open LLM Leaderboard")
    rep.check("C. sft run: chat template applied", bool(sres.get("chat_template")),
              "" if sres.get("chat_template") else "add --apply_chat_template")
    ba, sa = model_args(bres), model_args(sres)
    same = ba.get("pretrained") == sa.get("pretrained") and ba.get("revision") == sa.get("revision")
    rep.check("C. same base weights (pretrained and revision)", same,
              f"base {ba.get('pretrained')}@{ba.get('revision')}, sft {sa.get('pretrained')}@{sa.get('revision')}")
    rep.check("C. same dtype in both runs", ba.get("dtype") == sa.get("dtype"),
              f"base {ba.get('dtype')}, sft {sa.get('dtype')}")
    rep.check("C. sft run loads your LoRA adapter (peft=...)", bool(sa.get("peft")), f"peft={sa.get('peft')}")
    common = sorted(set(bs) & set(ss))
    aligned = len(common) == N_IFEVAL and all(
        bs[d].get("doc_hash") == ss[d].get("doc_hash") for d in common
    )
    if not rep.check("C. the two runs score the same prompts", aligned, f"{len(common)} shared doc ids"):
        return
    summary("base", bres, bs)
    summary("sft ", sres, ss)
    diff = np.array([float(ss[d]["prompt_level_strict_acc"]) - float(bs[d]["prompt_level_strict_acc"]) for d in common])
    lo, hi = paired_bootstrap(diff)
    gain = diff.mean()
    rep.check(f"C. IFEval prompt-level strict gain >= {100 * TARGET_GAIN:.1f} points", gain >= TARGET_GAIN - 1e-12,
              f"{100 * gain:+.2f} points")
    rep.check("C. paired-bootstrap 95% interval of the gain above 0", lo > 0,
              f"[{100 * lo:+.2f}, {100 * hi:+.2f}] points, {N_BOOT} resamples, seed 0")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--base", type=Path, help="lm_eval --output_path of the base run (default OUT/ifeval_base)")
    ap.add_argument("--sft", type=Path, help="lm_eval --output_path of the SFT run (default OUT/ifeval_sft)")
    ap.add_argument("--part", choices=["all", "mask", "train", "ifeval"], default="all")
    args = ap.parse_args(argv)
    rep = Report()
    if args.part in ("all", "mask"):
        check_mask(args.out / "mask_check.json", rep)
    if args.part in ("all", "train"):
        check_train(args.out / "train_log.jsonl", rep)
    if args.part in ("all", "ifeval"):
        check_ifeval(args.base or args.out / "ifeval_base", args.sft or args.out / "ifeval_sft", rep)
    label = "build target" if args.part == "all" else f"part {args.part}"
    print(f"{label}: {'PASS' if rep.ok else 'FAIL'}")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
