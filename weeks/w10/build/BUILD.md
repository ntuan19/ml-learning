# Week 10 Build · DDP and ZeRO-1 on real GPUs: measure, model, explain

> **Time:** about 4.75 h of your own work, of which about 1.5 h is on a rented multi-GPU machine. **Cost:** 💲 about $12–14 on Lambda, or 🆓 within Modal's $30/month Starter credits. **Grade:** `python weeks/w10/build/evaluate.py results.json`.

## Goal and why it matters

In CS336 A2 §5–6 you implement naive DDP, DDP that overlaps communication with the backward pass, and optimizer-state sharding, and you test them on CPU with gloo. This build runs them on real GPUs over NCCL and holds the measurements to account against a model. You'll check that your benchmark harness is honest (your all-reduce must match NVIDIA's own benchmark), that your overlap actually hides communication, and that sharding frees the memory the ZeRO arithmetic says it should. Being able to predict a step time from the $\alpha$–$\beta$ model of the notes (§4–5), and explain where it's wrong, is the skill a distributed-training engineer is hired for.

These benchmark problems from the A2 handout are the deliverables: `distributed_communication_single_node`, `naive_ddp_benchmarking`, `minimal_ddp_flat_benchmarking`, `ddp_overlap_individual_parameters_benchmarking` (including the Nsight screenshots) and `optimizer_state_sharding_accounting`. Correctness is gated by A2's own tests, not by this build.

## Hardware, model size and cost

The A2 handout specifies 1 node × 2 GPUs and the **xl** model for the DDP and sharding problems, sized for its B200 GPUs (180 GB). xl needs 54.5 GB for float32 AdamW model state alone (notes §2), which doesn't fit a 40 GB or 24 GB GPU. Use the largest model that fits and **record which one you used**:

| Option | Instance | Price (checked 2026-12-08) | Model | Estimate |
|---|---|---|---|---|
| 💲 default | [Lambda](https://lambda.com/pricing) 4× A100 PCIe 40 GB (on-demand, "4x" tab) | $1.99 per GPU-hour = $7.96/h | **large** (969M params, 15.5 GB state) | 1.5 h × $7.96 = **$11.94**; budget 1.75 h = $13.93 |
| 🆓 alternative | [Modal](https://modal.com/pricing) Starter plan, `gpu="L4:4"` ([multi-GPU guide](https://modal.com/docs/guide/gpu)) | L4 $0.000206/s = $0.74/h per GPU, $2.97/h for 4; $30/month free credits | **medium** (423M params, 6.8 GB state) | 1.5 h × $2.97 = $4.45 of credits |

Lambda's on-demand instances come with Lambda Stack (CUDA, cuDNN, NCCL, PyTorch, build tools), so nccl-tests builds in place. On Modal you run your scripts with `torchrun --nproc_per_node=4` inside one function; building nccl-tests there needs a CUDA development image, so if that's too much, record T1 as not run and say so in the write-up (the build then can't PASS T1, but T2 and T3 still grade).

The single-GPU parts of A2 (§2–4: benchmarking, Nsight, memory profiling, FlashAttention in Triton) need a CUDA GPU with compute capability 8.0 or newer for Triton: a Modal L4 or A10 on free credits, or 💲 Lambda 1× A10 at $1.29/h. Do those first; they don't need this build's 4-GPU machine.

## Before you rent anything (free, on your laptop)

1. A2 §5–6 tests pass on CPU: `uv run pytest tests/test_ddp.py tests/test_sharded_optimizer.py` (run them a few times, as the handout suggests).
2. Write the benchmark scripts and dry-run them with `backend="gloo"` on CPU with a tiny model config, so the rented hours go to measuring, not debugging.
3. Every script must: warm up 5 iterations (the handout's recommendation for NCCL), `torch.cuda.synchronize()` before reading a timer (even `async_op=False` collectives return when queued), time several iterations, and report the **maximum over ranks** of each rank's mean (gather with `dist.all_gather_object`).

## Steps on the GPU machine

1. **Set up (10 min).** `git clone https://github.com/stanford-cs336/assignment2-systems ~/a2 && cd ~/a2`, install `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`), `uv sync`, then `uv run python -c "import torch; print(torch.cuda.device_count())"` shows 4. Copy your code over (`scp` or `git`).
2. **nccl-tests baseline (10 min).** `git clone https://github.com/NVIDIA/nccl-tests ~/nccl-tests && cd ~/nccl-tests && git checkout 826b3e67e00e479cba37196806a5e310bf1adb20 && make -j` (add `NCCL_HOME=...` if it can't find NCCL). Then `./build/all_reduce_perf -b 1M -e 1G -f 2 -g 2` and `-g 4`. Record the out-of-place `busbw` at the 1 GiB row (1073741824 bytes) for each GPU count. The definition of busbw is in its [PERFORMANCE.md](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/doc/PERFORMANCE.md).
3. **`distributed_communication_single_node` (20 min).** Your torch all-reduce over NCCL for float32 tensors of 1 MB, 10 MB, 100 MB and 1 GB, with 2 and 4 processes (`torchrun --nproc_per_node=N`). Record bytes and mean seconds.
4. **DDP benchmarks (30 min).** On 2 GPUs (the handout's setup) with your model size: per-step time for naive (one all-reduce per parameter after backward), flat (one all-reduce of the concatenated gradients) and overlapped (per-parameter async all-reduce from hooks). For naive and flat, also time the communication alone. Time forward and backward without communication too (sync around each). Capture one Nsight trace each of naive and overlapped (`nsys profile -o naive torchrun ...`) for the screenshots.
5. **`optimizer_state_sharding_accounting` (20 min).** Same setup, AdamW with and without your sharded optimizer. Record `torch.cuda.max_memory_allocated()` at the three points the handout asks for, and also `torch.cuda.memory_allocated()` right after `optimizer.step()` (after a sync) for `after_step_bytes`. Record how many parameter elements each rank owns.
6. **Shut down** (checklist below), then evaluate and write up on your laptop.

## Results file and target

Run `python weeks/w10/build/evaluate.py --template > results.json` for the format; every number in the template is a placeholder. Fields:

| Field | Meaning |
|---|---|
| `allreduce.torch[]` | `{world_size, nbytes, seconds}` from step 3 |
| `allreduce.nccl_tests[]` | `{world_size, nbytes, busbw_gbps}` from step 2 |
| `ddp` | `world_size`, `forward_s`, `backward_s`, `step_s.{naive, flat, overlap}`, `comm_s.{naive, flat}` from step 4 |
| `zero1` | `world_size`, `num_params`, `state_bytes_per_param` (8 for float32 AdamW: two moments), `owned_numel[]` per rank, `after_step_bytes.{baseline, sharded}[]` per rank, from step 5 |

**Targets** (all three must PASS; T2 may SKIP):

- **T1:** your all-reduce bus bandwidth, $\frac{S}{t}\cdot\frac{2(n-1)}{n}$, is between 0.9× and 1.25× the nccl-tests busbw at the same world size and size. Below means your harness is slow (no warm-up, extra copies); above means it's lying (a missing sync).
- **T2:** overlap efficiency $h = (T_{\text{naive}} - T_{\text{overlap}}) / \min(T_{\text{comm,naive}}, T_{\text{backward}}) \ge 0.5$ (notes §5.1). SKIP when communication is under 5% of the naive step, which can happen on NVLink machines.
- **T3:** on every rank, `after_step(baseline) − after_step(sharded)` ≥ 0.95 × 8 × (num_params − owned_numel): at least 95% of the Adam state you no longer own is actually freed.
- **Reported, not graded:** an $\alpha$–$\beta$ fit of your all-reduce timings, and its prediction of the flat-DDP communication time next to your measurement. Expect agreement within about ±25%; explain any larger gap.

**Where the thresholds come from.** These are grading tolerances on ratios that the models in the notes predict to be 1.0 (T1, T3) or up to 1.0 (T2). They aren't measured results: I couldn't run multi-GPU hardware while writing this build, so no reference numbers are given. `evaluate.py` was tested on synthetic results files, including near misses (a busbw ratio of 0.86, $h = 0.46$, 93% of the state freed), which all FAIL.

## Write-up (1–2 pages)

1. A table and a plot of all-reduce time against size for 2 and 4 GPUs, with the $\alpha$–$\beta$ fit drawn through it. Which regime is 1 MB in, and which is 1 GB in?
2. Naive vs. flat vs. overlapped step times. Use the fit to explain the naive–flat gap (latency: how many parameter tensors does your model have?) and the flat–overlapped gap (overlap). Include the two Nsight screenshots.
3. The memory breakdown from step 5 (parameters, gradients, optimizer state, other) for both optimizers, and how your sharded optimizer differs from ZeRO $P_{os}$ in memory and communication volume ([papers/zero.md](../../../papers/zero.md)).
4. One paragraph: what you would change for 64 GPUs over a slower network (bucket size, ZeRO stage, overlap).

## Rubric

| Part | Weight | Full marks |
|---|---|---|
| Correctness | 30% | A2 `test_ddp.py` and `test_sharded_optimizer.py` pass, reliably |
| Targets | 30% | T1, T2 (or a justified SKIP) and T3 PASS in `evaluate.py` |
| Experiment log | 15% | Hardware, model size, software versions, commands, and raw numbers per rank in your journal |
| Write-up | 25% | Every number is explained by the model or its failure is diagnosed |

Honor code: CS336 is a Stanford course under the [Stanford Honor Code](https://ed.stanford.edu/academics/masters-handbook/honor-code). Keep your A2 solutions and benchmark code out of public repositories.

## Shutdown checklist (💲)

- [ ] Copy `results.json`, traces and logs off the machine (`scp`), then **terminate** the instance in the Lambda Cloud dashboard. It bills until you terminate it, whether or not it's doing anything.
- [ ] Delete any persistent filesystem you created for this build.
- [ ] Refresh the Instances page and confirm nothing is running; check the Billing page the next day.
- [ ] On Modal: confirm no app is still running (`modal app list`) and check the usage page.

## 🔥 Stretch

- Run Exercise 9's `BucketedDDP` on the GPUs: sweep bucket sizes of 1, 10, 100 and 1,000 MB and plot step time against bucket size. Where does the $\alpha$–$\beta$ model put the optimum, and where did you measure it?
- Repeat step 4 on 4 GPUs. Does the per-step communication time change the way $2\frac{n-1}{n}$ predicts?
- A2 §7 (FSDP) and its accounting problem, then compare its memory with T3's.
- Replace your sharded optimizer with Exercise 10's flat ZeRO-1 and compare the communication time (one reduce-scatter and one all-gather against an all-reduce plus per-parameter broadcasts).
