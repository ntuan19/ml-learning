# Week 17 build · The nanochat speedrun, audited

> 💲 **Paid build (about $92).** Free alternative: the CPU rehearsal (`runs/runcpu.sh`) graded with `--free`, plus the same contamination scan and write-up. Exam 3 takes 3 h of this week's build time (Sunday).

## Goal and why it matters

Train a GPT-2-grade chat model from scratch in about two hours for under $100, then audit it the way a lab would before publishing a number. You will:

1. run nanochat's reference pipeline (tokenizer → pretraining → base eval → SFT → chat eval) on one 8×H100 node, at a pinned commit;
2. account for every FLOP and dollar;
3. find out *why* GSM8K is the weak task at this commit, by reading samples;
4. scan the five chat eval sets for 8-gram contamination against the SFT mixture and a slice of the pretraining corpus.

That last step is what separates a demo from a result. A model "beating GPT-2" means little until you know the test questions weren't in its training data.

## Deliverables

Put these in one folder, for example `~/ml-assignments/w17-run/`:

| File | What | How |
|---|---|---|
| `speedrun.log` | The full console log of the run | `screen -L -Logfile runs/speedrun.log ...` (below), copied off the node |
| `analysis.json` | Cost record and chat probes | You write it; schema below |
| `contamination.json` | The 8-gram scan | `build/starter.py`, after you fill in its 4 TODOs |
| `writeup.md` | Your analysis, ≥ 600 words | Questions below |

## Targets and how they're measured

```bash
python weeks/w17/build/evaluate.py --run ~/ml-assignments/w17-run           # GPU speedrun
python weeks/w17/build/evaluate.py --run ~/ml-assignments/w17-run --free    # CPU rehearsal
```

| # | Target | Where the number comes from |
|---|---|---|
| T1 | The speedrun config (`n_layer` 24) and **base CORE ≥ 0.250** | GPT-2's CORE is 0.256525. The README leaderboard's ClimbMix-era runs scored 0.2571–0.2690 (Runs 4–6, March 2026). Run-to-run noise is documented in [dev/LEADERBOARD.md](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/dev/LEADERBOARD.md): seven identical Run 4 trainings ranged from 0.2512 to 0.2677, and Run 6 (data ratio 8, as in this speedrun) averaged 0.2626 over five. A healthy run should clear 0.250; one below it is more likely broken than unlucky. Beating 0.256525 is reported, not required. |
| T2 | All five `chat_eval` tasks reported and **ChatCORE ≥ 0.20** | Issue [#860](https://github.com/karpathy/nanochat/issues/860) measured ChatCORE **0.2303** on this commit with this exact speedrun config (ARC-E 62.92, ARC-C 49.74, MMLU 37.32, GSM8K 2.35, HumanEval 12.80). 0.20 leaves room for seed noise: HumanEval alone moves ChatCORE by ±0.01 at 95%. |
| T3 | **Spend ≤ $100**, equal to node_hours × price (within max($2, 5%)), and node_hours ≥ the training time in the log | The course budget (spec §3) |
| T4 | `contamination.json` with n = 8, all 5 eval sets × {sft, pretrain}, every value in [0, 1] | Llama 3 §5.1.4 |
| T5 | ≥ 5 chat probes in `analysis.json`, and `writeup.md` ≥ 600 words | Rubric |

**Calibration.** The author did not rent GPUs to calibrate this build. T1 and T2 come from the public sources cited above, at the same commit and configuration. `evaluate.py` was tested on synthetic logs written in the exact print formats of `scripts/base_train.py`, `base_eval.py`, `chat_sft.py` and `chat_eval.py` at commit 92d63d4. A run reproducing #860's numbers passes. Each of these plausible near-misses fails:

- CORE 0.2449;
- ChatCORE 0.1900;
- $103.92 spent;
- HumanEval missing;
- a cost that doesn't match hours × price;
- 1.5 node-hours for 1.81 h of logged training;
- a missing eval-set/corpus pair;
- n = 13;
- a d20 model;
- 4 probes;
- 599 words.

`evaluate.py` also prints, without a target: val bpb, training minutes, FLOPs, the median MFU over the last 50 logged steps, and every task accuracy. Put those in your write-up.

## Compute, runtime and cost

- **Hardware:** one 8×H100 SXM 80 GB node.
  - The script header says the run "takes approximately 1.5 hours".
  - The README's current record is 1.65 h of pretraining to reach GPT-2 (Run 6).
  - Budget **2.5 h of node time** for setup, data download, tokenizer, pretraining, both evals, SFT and the probes.
- **Provider (checked 2026-12-08):** [Lambda on-demand](https://lambda.com/pricing), 8× NVIDIA H100 SXM at **$4.59 per GPU-hour = $36.72 per hour**.
  - **Estimate: 2.5 h × $36.72 = $91.80.**
  - Cheaper: [RunPod](https://www.runpod.io/pricing) Community Cloud H100 SXM at $2.69 per GPU-hour, billed per second: 2.5 h × 8 × $2.69 = **$53.80**. Community hosts are less reliable, so check that you actually get 8 GPUs with NVLink.
- **Free alternative:** `bash runs/runcpu.sh` on a laptop.
  - It trains a 6-layer model; the script says about 30 min of pretraining plus about 10 min of SFT on an M3 Max.
  - It skips `chat_eval`.
  - Grade it with `--free`: the stages must finish, and there is no score target.
- **Disk:** about 170 ClimbMix shards at about 92 MB each (about 16 GB), plus checkpoints. Pick an instance with at least 200 GB of local disk.

## Step by step

**0. Before you rent (on your laptop, done Monday).**

- Run the CPU rehearsal and read `runs/speedrun.sh` top to bottom.
- Write your 5+ probe prompts. Include 3 GSM8K-style word problems that you write yourself (GSM8K *train* is in the SFT mixture, so don't copy from it), one spelling question ("How many r's in strawberry?") and one identity question ("Who made you?").
- Create `analysis.json` with the provider, instance and price filled in.

**1. Launch and start the run.**

```bash
nvidia-smi                                           # expect 8x H100 80GB
git clone https://github.com/karpathy/nanochat ~/nanochat && cd ~/nanochat
git checkout 92d63d4e8bb4df75c3b71618f31ddde2378b2bcd
screen -L -Logfile runs/speedrun.log -S speedrun bash runs/speedrun.sh
# detach with Ctrl-a d; reattach with: screen -r speedrun
```

Write down the launch time. That is when node_hours starts, if your provider bills from boot.

**2. While it trains.**

- Watch the `bf16_mfu` and `dt` fields, and estimate the finish time from `step k/N`.
- Compute the expected total FLOPs from the "Estimated FLOPs per token" and "Total number of training tokens" lines, and compare with "Total training FLOPs estimate".
- Don't start anything else on the GPUs.

**3. After `chat_eval` prints "ChatCORE metric".**

```bash
source .venv/bin/activate
python -m scripts.chat_cli -p "A baker makes 24 muffins and sells 3/4 of them before noon. She then bakes 10 more. How many muffins does she have now?"   # answer: 16
# ...repeat for every probe; paste prompt and response into analysis.json
```

For each GSM8K-style probe, note two things: does the answer end in `#### <number>`, and does the model use `<|python_start|>` correctly? This is your evidence for the format-failure hypothesis (notes §4.2).

**4. Copy everything off the node.**

```bash
scp NODE:~/nanochat/runs/speedrun.log ~/ml-assignments/w17-run/
scp 'NODE:~/.cache/nanochat/base_eval/*.csv' ~/ml-assignments/w17-run/      # per-task CORE results
```

**5. Shutdown checklist (do all of it, then screenshot the billing page).**

- [ ] Stop **and terminate** the instance. On Lambda, "terminate" ends billing; on RunPod, stop and then **delete the pod**.
- [ ] Delete any attached persistent volume or network storage, and any snapshots you made.
- [ ] Remove the SSH key or API token you created for this run, if it was temporary.
- [ ] Open the billing page: confirm there are no running instances and that the charge matches hours × price. Record `node_hours` and `total_cost_usd` in `analysis.json` from the bill, not from memory. Lambda's prices exclude sales tax/VAT, so record the pre-tax amount (the T3 check compares it with hours × price) and note any tax separately.

**6. Contamination scan (laptop, in the nanochat venv from the rehearsal).**

```bash
cd ~/ml-assignments/nanochat && source .venv/bin/activate
python -m nanochat.dataset -n 8                      # 8 train shards + the val shard, ~92 MB each (already done if you ran runcpu.sh)
python ~/ml-learning/weeks/w17/build/starter.py --self-test
python ~/ml-learning/weeks/w17/build/starter.py --out ~/ml-assignments/w17-run/contamination.json --pretrain-shards 8
```

- **Downloads.** The SFT corpus downloads about 1 GB (SmolTalk train, MMLU auxiliary_train, GSM8K train) into `~/.cache/nanochat/task_data`.
- **Speed and memory.** The scan runs at about 2.5 million words per second; that was measured on synthetic text with a 1.2-million-entry index, at a peak of about 270 MB. Eight shards take a few minutes. Loading SmolTalk needs a few GB of RAM. Use `--smoltalk-limit 100000` on a small machine, and say so in the write-up.
- **A lower bound.** Eight shards are about 5% of the roughly 150 the d24 run reads, so the pretraining ratios are lower bounds.

**7. `analysis.json` schema.**

```json
{
  "provider": "Lambda",
  "instance": "8x H100 SXM 80GB, on-demand",
  "price_per_hour_usd": 36.72,
  "node_hours": 2.4,
  "total_cost_usd": 88.13,
  "launched_utc": "2026-12-12T14:05Z",
  "terminated_utc": "2026-12-12T16:29Z",
  "chat_probes": [
    {"prompt": "...", "response": "...", "comment": "ends with #### 72? uses the calculator?"}
  ]
}
```

## Write-up (`writeup.md`, at least 600 words)

1. **Compute accounting.**
   - Your FLOPs per token, total FLOPs and median MFU, against the January leaderboard run (4.95 × 10⁹ FLOPs per token, MFU about 50%).
   - Explain any gap: FP8, a different GPU SKU, a slower interconnect.
   - Show the dollars per percentage point of CORE above chance.
2. **Base model.** Your CORE against GPT-2's 0.256525, and the three CORE tasks furthest from the leaderboard runs (use the CSV).
3. **Chat model.**
   - Your five accuracies with 95% intervals, $\pm1.96\sqrt{p(1-p)/n}$, using n = 2,376, 1,172, 14,042, 1,319 and 164.
   - Which differences from #860's numbers are real?
4. **GSM8K.**
   - Is the low score a knowledge failure or a format failure? Use your probes and at least 10 GSM8K-style samples. Quote two.
   - What change to the SFT mixture would you try first, and why?
5. **Contamination.** Write a table of `mean_ratio` and `frac_ge_0.5` for each eval set and corpus. Answer three questions:
   - Is ARC contaminated through MMLU auxiliary_train?
   - Is GSM8K test contaminated through GSM8K train or SmolTalk?
   - How much of HumanEval's ratio is boilerplate rather than leaked solutions? Print 20 HumanEval 8-grams that matched (they are in the `found` set that `scan` returns; after normalization they look like `for i in range len numbers`) and judge them.
   - Then say what you can and can't conclude without per-example correctness. See 🔥 for EPG.
6. **What you'd do with another $100.**

## Grading rubric (100 points)

| Area | Points | Full marks when |
|---|---|---|
| Correctness | 30 | The pinned commit is used, the unmodified speedrun config ran end to end, `starter.py` TODOs are implemented and `--self-test` passes, and `evaluate.py` runs without errors |
| Targets met | 30 | T1–T5 PASS (6 points each). In free mode, T1–T3 are replaced by the three pipeline checks |
| Experiment log | 15 | `analysis.json` is complete and matches the bill, with launch and terminate times, the shutdown checklist done and the billing screenshot kept |
| Write-up | 25 | Every question answered with numbers from *your* run, intervals on every accuracy, quoted samples for GSM8K, and an honest contamination interpretation |

## 🔥 Stretch goals

- **The #860 ablation.** In the same session, while the base checkpoint is still on the node:
  - Restore `tasks/customjson.py` and `tasks/spellingbee.py` and their SFT mixture entries, as issue #860 describes.
  - Rerun only `chat_sft` and `chat_eval -i sft`.
  - Does GSM8K recover toward 10.31%? Budget roughly 20–30 extra node minutes; time it yourself.
- **RL on GSM8K:** `torchrun --standalone --nproc_per_node=8 -m scripts.chat_rl -- --run=dummy`, then `chat_eval -i rl -a GSM8K`. The run time isn't documented; watch the clock and the budget.
- **EPG for real.** Modify `run_generative_eval` or `run_categorical_eval` in `scripts/chat_eval.py` to dump per-example correctness. Join it with `contamination.json`'s per-example ratios (add them to `starter.py`), and compute the estimated performance gain with Exercise 6.
- **The mask matters.** Rerun SFT with `targets[mask_targets == 0] = -1` deleted, and compare ChatCORE (pull request [#582](https://github.com/karpathy/nanochat/pull/582) saw about 0.355 → 0.315 on d23).
