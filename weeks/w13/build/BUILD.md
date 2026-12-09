# Week 13 build: turn a base model into a chat model with LoRA SFT

**Time:** 12 h (Wed 1 h, Thu 1.5 h, Fri 1.7 h, Sat 4.8 h, Sun 3 h) · **Compute:** one 16 GB GPU, for example a free Colab T4 or Kaggle T4/P100 · **Cost:** $0

## Goal and why it matters

A base model only continues text. Ask Qwen2.5-0.5B "Write a haiku about rain. Use no commas." and it may write three more instructions, a forum thread, or a haiku with commas that never ends. Supervised fine-tuning (SFT) on conversations teaches it the *format* of a chat: where a turn starts, whose turn it is, and when to stop. Instruction-following data teaches it to respect constraints like "no commas" or "at least 300 words".

You will do the whole pipeline yourself, with your own training loop rather than a `Trainer`, so you can see every place it breaks. You will:
- sample about 10,000 conversations from the Tülu 3 SFT mixture
- remove any whose prompts overlap the evaluation set
- render them with a chat template, train only on the assistant tokens
- train LoRA adapters on every linear layer of Qwen2.5-0.5B
- measure the gain on IFEval with the standard harness

The skills transfer one to one to a 70B model, a different template or a different benchmark. Only the GPU count changes.

| | Pinned to |
|---|---|
| Base model | [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) at revision `060db6499f32faf8b98477b0a26969ef7d8b9987` (494,032,768 parameters, 24 layers, hidden size 896, GQA with 14 query and 2 key/value heads, tied embeddings) |
| SFT data | [allenai/tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) at `b14afda60f1bbebe55d5d2fa1e4df5042f97f8be` (939,343 conversations, six parquet shards, 1.41 GB) |
| Instruction-following share | source `ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980` inside the mixture (Tülu 3 §4.1, the Persona IF data) |
| Evaluation | IFEval, 541 prompts: [google/IFEval](https://huggingface.co/datasets/google/IFEval) at `966cd89545d6b6acfd7638bc708b98261ca58e84`, scored by [lm-evaluation-harness v0.4.13](https://github.com/EleutherAI/lm-evaluation-harness/releases/tag/v0.4.13) task `ifeval` |

## Setup

The course environment (`~/ml-env`) has no `transformers`, so you run the GPU parts on Colab (Runtime → Change runtime type → T4 GPU). Upload `starter.py` and `evaluate.py` from `weeks/w13/build/`, or clone your own copy of this repo. Then:

```bash
pip install "transformers>=5.27" "peft>=0.22" "datasets>=5" pyarrow huggingface_hub "lm-eval[hf,ifeval]==0.4.13"
python starter.py prepare --out out        # about 1.4 GB download, writes train/val.jsonl + data_report.json
python starter.py inspect --out out        # prints a masked example, writes mask_check.json
python evaluate.py --out out --part mask   # part A; also runs on your Mac with ~/ml-env
python starter.py train --out out --grad-ckpt --fp16     # T4: fp16 + GradScaler; on A100/L4/H100 drop --fp16 (bf16 is automatic)
python starter.py chat --out out "Write a haiku about rain. Use no commas."
python starter.py eval-commands --out out  # prints the two lm_eval commands below, with your paths
python evaluate.py --out out               # parts A, B and C: the build target
```

`starter.py` downloads and samples the data for you. It also has the template, the command-line interface, the logging and the lm-eval commands. Fill in every function that raises `NotImplementedError`, plus the `LoraConfig`:
- `ngram_contaminated` (your Exercise 6)
- `tokenize_with_mask` (Exercise 3, done on character offsets so it works with a real BPE tokenizer)
- `collate` (drill D2)
- `summed_token_loss` (Exercise 4)
- `lr_at`
- `optimizer_step` (drill D1)

The two evaluation commands (`eval-commands` prints them with absolute paths; use `dtype=bfloat16` instead of `float16` on a GPU with bf16):

```bash
lm_eval --model hf --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=float16 \
  --tasks ifeval --batch_size 16 --log_samples --output_path out/ifeval_base
lm_eval --model hf --model_args pretrained=Qwen/Qwen2.5-0.5B,revision=060db6499f32faf8b98477b0a26969ef7d8b9987,dtype=float16,peft=out/adapter,tokenizer=out/adapter \
  --apply_chat_template --tasks ifeval --batch_size 16 --log_samples --output_path out/ifeval_sft
```

The base model is scored on raw prompts, which is its natural interface and how the Open LLM Leaderboard scores base models. Your adapter is scored through its chat template. `tokenizer=out/adapter` matters: the saved tokenizer carries the ChatML template and `eos_token = <|im_end|>`, which is the stop string lm-eval adds to IFEval's empty `until` list. Use `--limit 20` only for a quick smoke test. `evaluate.py` rejects a run that doesn't cover all 541 prompts.

## Deliverables

1. `starter.py` with every TODO done, and the default configuration:
   - data: 4,000 instruction-following plus 6,000 general conversations of at most 1,024 tokens, 200 held out for validation
   - LoRA: r = 16, α = 32, dropout 0.05, on q, k, v, o, gate, up and down projections (8,798,208 trainable parameters, 1.78%)
   - optimizer: AdamW at 2e-4, 3% warmup then cosine decay, 16 conversations per optimizer step, one epoch
2. In `out/`: `data_report.json`, `mask_check.json`, `train_log.jsonl`, `adapter/`, `ifeval_base/` and `ifeval_sft/`. Don't commit the adapter or the data.
3. A one-page write-up in your journal: the results table (base vs SFT, all four IFEval metrics), the loss curve, the experiments below and five failure cases.

## Target and how it is measured

`python weeks/w13/build/evaluate.py --out out` checks three parts and prints `build target: PASS` only if all pass:

| Part | Check | Target |
|---|---|---|
| A. Loss mask (`mask_check.json`) | Every record renders to plain ChatML (no default system prompt). Tokens fully inside an assistant answer, or its closing `<|im_end|>`, are trained with label = token id. Tokens fully outside are -100. | every token right; ≥ 1 multi-turn record; the prompt tokenizes to a prefix of the conversation in ≥ 90% of records |
| B. Training (`train_log.jsonl`) | `val_loss` logged at step 0 and at the last step; every loss finite | final `val_loss` < initial; ≥ 100 optimizer steps |
| C. IFEval (`ifeval_base/`, `ifeval_sft/`) | Both runs cover all 541 prompts with greedy decoding and `max_gen_toks` 1280. The base run has no template and the SFT run has one. Same base weights and dtype, and the SFT run loads a `peft=` adapter. | **prompt-level strict accuracy (SFT) − (base) ≥ +8.0 points**, and the paired-bootstrap 95% interval of the gain is above 0 |

**How the target was set (from cited sources, not a local run).** No GPU was available for authoring, and the course rules forbid base-model downloads for calibration. So the target comes from published runs of the same lm-eval IFEval configuration on the [Open LLM Leaderboard](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard) (v2; detail files for [the base model](https://huggingface.co/datasets/open-llm-leaderboard/Qwen__Qwen2.5-0.5B-details) and [the Instruct model](https://huggingface.co/datasets/open-llm-leaderboard/Qwen__Qwen2.5-0.5B-Instruct-details), scores table in [contents](https://huggingface.co/datasets/open-llm-leaderboard/contents), checked 2026-12-08):
- **Qwen2.5-0.5B, raw prompts:** prompt-level strict 10.72%, instruction-level strict 21.82%.
- **Qwen2.5-0.5B-Instruct, with its template:** 26.25% and 36.81%, from the leaderboard's float16 run (its bfloat16 run averages 30.71 on the IFEval column instead of 31.53). This is Qwen's full recipe, with over a million SFT examples followed by preference learning and RL. The base-to-Instruct gap is **+15.5 points**.

Two more facts say a 10k-conversation LoRA run should close about half of that gap:
- Targeted data drives IFEval. Removing the Persona datasets, which include the instruction-following set you sample from, drops Tülu 3 8B SFT from 72.8 to 53.6 (Tülu 3 Table 10). Adding Smol-Constraints, Smol-Rewrite and Smol-Summarization to MagPie-Ultra lifts SmolLM2's base model from 35.5 to 48.2 after one epoch (SmolLM2 Table 10).
- The template is half the battle. The same SmolLM2-360M-Instruct weights score 38.4 on the leaderboard with the chat template and 8.3 without.

So the bar is **+8.0 points**, about half the Instruct gap, and the bootstrap check makes sure it isn't noise. Your base number will differ a little from 10.72 (the leaderboard ran the base model in bfloat16 on A100s; on a T4 you run float16). That's fine, because the gain is measured between your two runs.

**Near misses that fail.** These were checked on synthetic lm-eval outputs:
- a gain of +7.4 points
- a gain of +8.1 points whose interval includes 0 (nearly every prompt flips)
- a `--limit 100` run
- the SFT run without `--apply_chat_template`
- runs in different dtypes
- a mask with untrained `<|im_end|>` tokens
- a mask that trains the `assistant` header
- text rendered with Qwen's default system prompt
- a rising validation loss

## Compute and expected runtime

These are estimates from FLOP counts, not timings:
- **Data.** The default data is about 10,000 conversations. If the average is near 500 tokens, that's about 5M tokens. LoRA training costs about 4 × N × T FLOPs (forward 2NT, backward through activations 2NT, no weight gradients for the frozen base), plus 2NT for recomputation with gradient checkpointing. That's about 1.5 × 10¹⁶ FLOPs.
- **Training.** On a T4 with `--fp16` at a realistic 20 TFLOP/s, expect 15 to 30 minutes. In fp32 (no `--fp16`) it takes about an hour.
- **Evaluation.** The base IFEval run generates close to 1,280 tokens for most prompts because base models don't stop, so allow 20 to 40 minutes. The SFT run stops at `<|im_end|>` and is faster.
- **Memory.** The logits are the memory hog: 2,048 tokens × 151,936 vocabulary × 4 bytes is 1.2 GB per micro-batch in float32, before the gradient. If you run out of memory, lower `--max-tokens` before anything else.
- **Free tier.** A Colab free session lasts several hours, so do prepare, train and both evaluations in one session or save `out/` to Drive.

## Experiments (log them, answer in the write-up)

1. **Base vs SFT.** The results table, all four metrics. Which instruction types gained most? Use `instruction_id_list` in the samples files and group the strict per-instruction results by the prefix before the colon (`length_constraints`, `detectable_format`, `punctuation` and so on).
2. **Template ablation.** Run the SFT evaluation again without `--apply_chat_template`, with `--output_path out/ifeval_sft_raw`. How much is lost, and why? Look at five raw-prompt answers.
3. **The stop token.** Use `chat` on five prompts and record how many answers stop at `<|im_end|>`. Then train 100 steps from scratch with `labels` on `<|im_end|>` set to -100 (one line in `tokenize_with_mask`), chat again and compare. This is drill D2 in the wild.
4. **Loss aggregation.** In `train_log.jsonl`, compare the first 100 steps of your run with a run where `optimizer_step` averages per-micro-batch means instead (drill D1's bug), with `--max-tokens 1024` so batches split. Plot both. Do the curves differ? Explain with Tülu 3 eqs. (1) and (2).
5. **Failure analysis.** Pick five prompts the SFT model still fails (strict). For each, name the instruction, quote the relevant part of the answer and guess the cause: data, capacity, decoding or the checker itself (compare with the loose metric).

## Grading rubric (100 points)

| Area | Points | Full marks when |
|---|---|---|
| Correctness | 35 | the loss mask is right on multi-turn data; the loss is a token mean over the whole optimizer step; padding is never found by token id; decontamination is the Tülu 3 rule; the adapter saves with the template and the right eos |
| Target met | 25 | `evaluate.py` prints `build target: PASS` |
| Experiment log | 20 | all five experiments, with numbers |
| Write-up | 20 | explains each result with the week's ideas (masking, templates, the stop token, LoRA capacity, contamination), and is honest about what you couldn't explain |

## 🔥 Stretch goals

- **Data mix.** Train with 0%, 40% and 80% instruction-following data at the same total size. Plot the IFEval gain against the share. Is it linear?
- **LoRA rank and placement.** Try r = 1, 4, 16 and 64 on all layers, and r = 16 on attention only. Does attention-only underperform, as LoRA Without Regret reports?
- **Full fine-tuning vs LoRA.** Full fine-tuning of a 0.5B model fits on a T4 with 8-bit Adam or a small batch. Use a learning rate about 10× lower than LoRA's (LoRA Without Regret's rule of thumb) and compare IFEval and the validation loss.
- **QLoRA.** Load the base in 4-bit NF4 with bitsandbytes (`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)`). Compare memory, speed and IFEval. Your Exercise 7 is the data type.
- **Packing.** Replace padding with best-fit-decreasing packing and restarted `position_ids` (Exercise 8; TRL's `padding_free`). Measure the tokens per second and check the loss curve is unchanged.
- **Qwen3-0.6B-Base.** Repeat with `Qwen/Qwen3-0.6B-Base` (r = 16 on all layers is 10,092,544 parameters). Use the same plain ChatML, which part A checks. Qwen3's own template inserts an empty think block only into the assistant turn after the last user message, so the same turn renders differently once the conversation goes on (notes §2).
