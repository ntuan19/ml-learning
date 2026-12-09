# Week 23 build: serve Qwen3-8B four ways and map the throughput-latency frontier

> 💲 About $15 on one rented H100 · [← Week 23 README](../README.md) · Grade: `python weeks/w23/build/evaluate.py`

## 1. Goal and why it matters

A serving engineer's real question is never "how fast is the model?" but "at this traffic, what latency do users see, and how many GPUs does it take?". The answer is a curve, not a number: as the request rate grows, the batch grows (Little's law, notes §3.1), throughput rises and every token gets slower, until the server saturates and the queue explodes. Quantization and speculative decoding move that curve, in different directions at different loads.

You will serve **Qwen3-8B** with vLLM in four configurations, plus your own model, and sweep each one across six request rates:

| Config | What you serve | What it should change |
|---|---|---|
| `bf16` | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), the baseline | nothing |
| `fp8` | [RedHatAI/Qwen3-8B-FP8-dynamic](https://huggingface.co/RedHatAI/Qwen3-8B-FP8-dynamic): W8A8, FP8 weights and dynamic per-token FP8 activations | faster at every load, near-lossless |
| `int4` | [RedHatAI/Qwen3-8B-quantized.w4a16](https://huggingface.co/RedHatAI/Qwen3-8B-quantized.w4a16): INT4 weights in groups, BF16 activations | fastest at low load, no gain once compute-bound |
| `eagle3` | Qwen3-8B in BF16 plus the [EAGLE-3 draft head](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3), 3 drafted tokens per step | much lower TPOT at low load, shrinking gain under load |
| `yours` | your Week 13 SFT (or Week 15 DPO) model, merged into a plain Hugging Face checkpoint | your own operating point |

All four Qwen3-8B checkpoints are public and ungated.

## 2. Deliverables

1. `weeks/w23/build/out/` with the raw results laid out as in §3 (the folder is git-ignored; don't commit it), plus `summary.json` and `frontier.png` from `starter.py`.
2. `python weeks/w23/build/evaluate.py` printing `build target: PASS`.
3. An experiment log in your journal (§7).
4. A one-page write-up: your frontier figure, the operating point you would pick for a chat product with p99 TTFT ≤ 1 s and median TPOT ≤ 30 ms, and the answers to the write-up questions in §7.

## 3. Steps

### 3.1 Rehearse on your laptop first (free, 1 h)

Fill in the three TODOs in `starter.py` (`load_run`, `acceptance_from_metrics`, `plot_frontier`) after Exercise 1, then run the whole pipeline on synthetic files in vLLM's formats:

```bash
python weeks/w23/build/starter.py rehearse --out /tmp/w23-rehearsal
python weeks/w23/build/starter.py collect --out /tmp/w23-rehearsal
python weeks/w23/build/starter.py plot --out /tmp/w23-rehearsal
python weeks/w23/build/evaluate.py --out /tmp/w23-rehearsal   # every check runs; "real data" FAILs on purpose
```

Every GPU minute you save by debugging here is money. Don't rent the GPU until this runs.

### 3.2 Rent the GPU and set up (0.5 h)

On [RunPod](https://www.runpod.io/pricing), deploy a **1× H100 PCIe 80 GB** pod on Secure Cloud from the official PyTorch template, with a 150 GB volume at `/workspace`. vLLM 0.35.0 (released 2026-12-08) is built for CUDA 13 (its default build moved to CUDA 13.2), and vLLM's installation guide says CUDA 13 needs an NVIDIA driver of R580 or newer: check the `CUDA Version` that `nvidia-smi` prints (13.0 or higher), and if it is lower, terminate the pod at once and deploy on another host. Do the same if `vllm --version` or the first server start fails with a CUDA driver error, and look for a host that shows 13.2. Connect with the "SSH over exposed TCP" command from the pod's Connect menu and work inside `tmux`, so a dropped connection doesn't kill a sweep:

```bash
nvidia-smi                                    # one H100 80 GB, CUDA Version >= 13.0, nothing running
pip install uv && uv pip install --system "vllm==0.35.0" "lm-eval==0.4.13" --torch-backend=auto
vllm --version                                # 0.35.0
vllm download-kernels                         # FlashInfer's prebuilt kernels; without them every start compiles for minutes
export HF_HOME=/workspace/hf                  # model downloads go to the volume
mkdir -p /workspace/w23 && cd /workspace/w23
wget https://raw.githubusercontent.com/hemingkx/Spec-Bench/fd2c1cd7d2201ef71db4c5f4e455008f017967bf/data/spec_bench/question.jsonl
wget -O math_reasoning.jsonl https://huggingface.co/datasets/RedHatAI/speculator_benchmarks/resolve/2ae86af/math_reasoning.jsonl
# your own model: copy the merged checkpoint folder to /workspace/my-model (scp, or a private HF repo)
```

Spec-Bench's 480 questions span multi-turn chat, translation, summarization, QA, math and RAG: a realistic mix for speculative decoding. `math_reasoning.jsonl` is the 80-question GSM8K sample on which the EAGLE-3 model card reports its acceptance lengths.

### 3.3 The sweeps (about 1 h of runs)

Define two helpers once per shell:

```bash
serve_and_wait() {  # usage: [MAXLEN=4096] serve_and_wait <model> [extra vllm serve args...]
  vllm serve "$@" --max-model-len "${MAXLEN:-8192}" > server.log 2>&1 &
  until curl -sf localhost:8000/health > /dev/null; do sleep 5; done
  grep -i "kv cache" server.log | tail -2          # record this in your log
}
stop_server() { kill %1; wait; sleep 10; }        # let the GPU memory free before the next one
sweep() {  # usage: sweep <config> <model>
  for r in 1 2 4 8 16 inf; do
    vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --model "$2" \
      --dataset-name spec_bench --dataset-path question.jsonl --num-prompts 300 \
      --spec-bench-output-len 256 --temperature 0 \
      --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}' \
      --request-rate "$r" --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
      --save-result --save-detailed --result-dir "out/sweeps/$1" --result-filename "rate-$r.json"
  done
}
```

Then run one configuration at a time:

```bash
serve_and_wait Qwen/Qwen3-8B;                      sweep bf16 Qwen/Qwen3-8B;                      stop_server
serve_and_wait RedHatAI/Qwen3-8B-FP8-dynamic;      sweep fp8 RedHatAI/Qwen3-8B-FP8-dynamic;       stop_server
serve_and_wait RedHatAI/Qwen3-8B-quantized.w4a16;  sweep int4 RedHatAI/Qwen3-8B-quantized.w4a16;  stop_server
serve_and_wait Qwen/Qwen3-8B --speculative-config \
  '{"model": "RedHatAI/Qwen3-8B-speculator.eagle3", "num_speculative_tokens": 3, "method": "eagle3"}'
# ... run the acceptance measurement of §3.4 now, on this server, then:
sweep eagle3 Qwen/Qwen3-8B; stop_server
MAXLEN=4096 serve_and_wait /workspace/my-model;    sweep yours /workspace/my-model;               stop_server
```

For your own model four or more rates are enough (press Ctrl-C after rate 8 if time is short); lower `MAXLEN` if its context is shorter. Every run sends the same 300 prompts in the same order (the benchmark's default seed), greedy (`--temperature 0`), with Qwen3's thinking mode off: the EAGLE-3 head was trained without it, and thinking would change every output length.

### 3.4 Acceptance rate of the draft (5 min)

On the `eagle3` server, before its sweep:

```bash
mkdir -p out/spec && curl -s localhost:8000/metrics > out/spec/metrics_before.txt
vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --model Qwen/Qwen3-8B \
  --dataset-name custom --dataset-path math_reasoning.jsonl --num-prompts 80 --custom-output-len 256 \
  --temperature 0.6 --top-p 0.95 --top-k 20 \
  --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}' \
  --request-rate 1 --save-result --result-dir out/spec --result-filename acceptance.json
curl -s localhost:8000/metrics > out/spec/metrics_after.txt
```

The sampling settings are the model card's. vLLM's own scrape (inside the benchmark) lands in `acceptance.json` as `spec_decode_acceptance_length`; your `acceptance_from_metrics` must reproduce it from the two scrapes.

### 3.5 Quality: GSM8K (about 30 min)

With no server running (lm_eval starts its own vLLM engine):

```bash
for pair in bf16=Qwen/Qwen3-8B fp8=RedHatAI/Qwen3-8B-FP8-dynamic int4=RedHatAI/Qwen3-8B-quantized.w4a16; do
  lm_eval --model vllm \
    --model_args pretrained=${pair#*=},dtype=auto,gpu_memory_utilization=0.5,max_model_len=8192 \
    --tasks gsm8k --num_fewshot 5 --apply_chat_template --fewshot_as_multiturn --batch_size auto \
    --output_path out/quality/${pair%%=*}
done
```

These are the model cards' settings (they also pass an `enable_chunk_prefill` flag; chunked prefill is on by default in current vLLM, so it is left out). The metric is `exact_match,strict-match` on all 1,319 test questions.

### 3.6 Grade (on your laptop)

```bash
rsync -av -e "ssh -p <port>" root@<pod-ip>:/workspace/w23/out/ weeks/w23/build/out/
python weeks/w23/build/starter.py collect
python weeks/w23/build/starter.py plot
python weeks/w23/build/evaluate.py
```

Then follow the shutdown checklist (§6) before you start writing.

## 4. Targets and how they are measured

`evaluate.py` grades vLLM's own numbers from the raw files, and checks that your `summary.json` (made with your Exercise 1) agrees with them. **The course author had no GPU to calibrate on:** every threshold below comes from a cited source or from the memory-traffic model in notes §1, with a noise margin. Near-misses fail: a TPOT ratio of 0.96, an FP8 throughput gain of 1.04×, a GSM8K drop of 3.1 points, an acceptance length of 1.98 or a speedup of 1.18× each give FAIL (checked on synthetic data).

| Check | Target | Where the number comes from |
|---|---|---|
| Coverage | bf16, fp8, int4, eagle3 at rates 1, 2, 4, 8, 16, ∞; ≥ 200 completed and 0 failed per run; `yours` at ≥ 4 rates | — |
| Agreement | your recomputed metrics match vLLM's to a relative 1e-6 | Exercise 1 reimplements `vllm/benchmarks/serve.py` |
| Shape | per config, throughput at ∞ ≥ 0.95 × every finite rate's, and median TPOT at ∞ ≥ at rate 1 | Little's law (notes §3.1) |
| Low-load TPOT | rate-1 median TPOT: fp8 ≤ 0.95 × bf16 and int4 ≤ 0.95 × fp8 | bytes per decode step: 15.1 GB (bf16), 8.2 GB (fp8), 4.8 GB (int4), from Qwen3-8B's 6.95B non-embedding parameters plus its 0.62B-parameter `lm_head`; ratios 0.54 and 0.59 before fixed overheads |
| Saturated throughput | rate-∞ output tokens/s: fp8 ≥ 1.05 × bf16 | FP8 tensor cores have twice BF16's peak FLOPs, and FP8 weights leave more memory for KV cache |
| Quality | GSM8K strict-match: fp8 and int4 each ≥ bf16 − 3.0 points | model cards: 75.97 (BF16), 80.52 (FP8), 78.62 (W4A16); one 1,319-question run has a standard error of about 1.2 points |
| Acceptance | mean acceptance length ≥ 2.0 at 3 drafted tokens; yours within 2% of vLLM's | EAGLE-3 model card at k = 3: 2.48 (math), 2.39 (coding), 2.13 (summarization), measured with vLLM 0.11 on an A100. The 2% allows for the benchmark's one test prompt, which falls between your scrapes but before vLLM's |
| Speculation | rate-1 median TPOT speedup bf16 / eagle3 ≥ 1.2, and smaller at rate ∞ than at rate 1 | Theorem 3.8 with acceptance length ≈ 2.3 predicts about 1.7–2× if one draft step costs under 10% of a target step; EAGLE-3 Table 3 shows the gain falling with batch size |
| Figure | `frontier.png` exists; no file is rehearsal data | — |

`evaluate.py` also prints, ungraded, the int4/bf16 throughput ratio at ∞ and the share of greedy outputs that are identical between `bf16` and `eagle3`. Explain both in your write-up.

## 5. Compute, runtime and cost

| | |
|---|---|
| Provider | [RunPod](https://www.runpod.io/pricing), 1× H100 PCIe 80 GB, Secure Cloud: **$2.89/h** (checked 2026-12-08) |
| Runtime | about 2 h of runs (5 sweeps × ~11 min, 3 GSM8K runs, downloads of ~34 GB of weights, server start-ups), plus setup and mistakes: budget 5 h |
| Estimate | 5 h × $2.89 = **$14.45**, plus a few cents of volume storage while the pod exists |
| Cheaper | Community Cloud H100 PCIe at $1.99/h (about $10; hosts vary), or an L40S 48 GB at $1.09/h Secure (Ada supports FP8; BF16 Qwen3-8B fits with less KV room, and all ratios shift, so note it in your log) |
| Free fallback | partial credit only, and not tested by the course author: the rehearsal plus a `Qwen/Qwen3-1.7B` sweep in FP16 on a free Colab T4, using vLLM 0.32.0's CUDA 12.9 build (the last one; see the [GPU installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)), since Colab's driver may predate CUDA 13: `uv pip install --system "vllm==0.32.0" --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 --torch-backend=cu129`. The T4 has no FP8 tensor cores, and the Marlin INT4 kernels need an Ampere or newer GPU, so the quantization and speculation checks can't pass there |

## 6. Shutdown checklist

- [ ] `out/` is copied to your laptop and `evaluate.py` ran there.
- [ ] RunPod console → Pods: **Terminate** the pod (stopping alone keeps billing the volume).
- [ ] RunPod console → Storage: no network volume left behind, if you created one.
- [ ] Billing page: the hourly spend is back to $0.00, and the total matches your estimate.
- [ ] No Hugging Face token or SSH key is left in a template or a public notebook.

## 7. Experiment log (your journal)

Record, per configuration: the KV-cache size vLLM printed at start-up (tokens), the model's load time and GPU memory, and for each rate the output throughput, median and p99 TPOT, and p99 TTFT. Then answer:

1. Predict the rate-1 TPOT of `bf16` from 15.1 GB per step and the H100 PCIe's 2 TB/s. How far off is the measurement, and what is the fixed overhead per step?
2. Fit $t(B) = t_0 + t_1 B$ to your `bf16` points (TPOT against the mean batch, $B \approx$ throughput × TPOT, by Little's law) and compare $t_0$ with your prediction.
3. Why does `int4` win at rate 1 and not at rate ∞? Use the ungraded int4/bf16 ratio.
4. Convert the acceptance length to α with Eq. (1) of the speculative-decoding paper, then infer the draft cost $c$ from your rate-1 speedup with Theorem 3.8: $c = (E/\text{speedup} - 1)/\gamma$.
5. Greedy outputs of `eagle3` and `bf16` should be identical in exact arithmetic. What fraction were, and why aren't they all (vLLM's docs, "Lossless guarantees")?
6. Which configuration would you deploy for the chat SLOs in §2, at what request rate per GPU, and how many GPUs would 33 requests/s need?

## 8. Grading rubric

| Part | Points |
|---|---|
| Correctness: `starter.py` TODOs, `summary.json` agrees with vLLM, figure readable | 25 |
| Target met: `evaluate.py` prints `build target: PASS` | 35 |
| Experiment log: every number in §7 recorded, questions 1–5 answered with numbers | 20 |
| Write-up: the operating-point decision (question 6) argued from your curve, with the cost per million output tokens | 20 |

## 9. 🔥 Stretch

- Sweep `num_speculative_tokens` from 1 to 5 at rate 1 and compare the speedups with Theorem 3.8 at your measured α and c.
- Rerun `bf16` with `--kv-cache-dtype fp8`: how much does the KV-cache size grow, and does throughput at ∞ follow?
- Serve the same configs with SGLang v1.0 and compare the frontiers.
- Measure prefix caching: a workload whose prompts share a 1,000-token system prompt, with and without prefix caching (check `vllm serve --help` for the flag), and compare TTFT.
