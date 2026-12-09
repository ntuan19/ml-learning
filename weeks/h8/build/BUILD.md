# Week H8 build: a ring all-reduce you can measure, and a serving design you can defend

## Goal and why it matters

Every multi-chip system this week rests on one primitive, the all-reduce, and on one model of its cost, α + nβ per step. You will write the bandwidth-optimal ring from point-to-point messages, run it on four processes, and check the α–β model against your own stopwatch. You will see where the naive ring wins, where it loses, and why fusing small tensors is worth 50×. Then you will use the same cost model to make a real engineering decision: how to split Llama-3-70B for decode on H100 and on Trainium2. That decision is written up the way a design review expects it.

Everything runs on your laptop's CPU with PyTorch's gloo backend. The processes meet through a file in a private temporary directory, and gloo is pinned to the loopback interface (`GLOO_SOCKET_IFNAME=lo0` on macOS, `lo` on Linux). Its sockets bind to 127.0.0.1, so nothing is reachable from another machine. Don't change that.

## Deliverables

Fill in the TODOs in [`starter.py`](starter.py). Your Exercises 2 and 6 from `weeks/h8/exercises.py` are reused, so finish them first.

**Part A: the ring (about 3 h, including the PyTorch tutorial).** Read the [*Writing Distributed Applications with PyTorch*](https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html) tutorial through "Our Own Ring-Allreduce" (0.5 h). Its `allreduce` passes whole buffers around the ring; that is your `naive_ring_allreduce`. Then write `ring_allreduce`: split the flattened tensor with `torch.tensor_split` into p chunks, run p−1 reduce-scatter steps and p−1 all-gather steps, and in every step post `dist.isend` to the right neighbor and `dist.irecv` from the left, then wait on both. Your Exercise 7 simulator is the blueprint. In place, any shape, any dtype, chunks that differ in size by one. No collectives.

**Part B: fusion and the fit (about 1.5 h).**
- `fused_allreduce(tensors, buffer_bytes)`: Horovod §7. Bucket the tensors with your `fusion_buckets` (by bytes and dtype), copy each bucket into one flat buffer, reduce it with your ring, and copy back.
- `fit_alpha_beta(nbytes, seconds, p)`: fit $T = c_0 + c_1 n$ by least squares on the relative error, minimizing $\sum_i \big((c_0 + c_1 n_i - T_i)/T_i\big)^2$, then convert with α = c₀/(2(p−1)) and β = c₁ p/(2(p−1)).

Run `python weeks/h8/build/starter.py bench`. It checks your functions against gloo's all-reduce, times ring, naive and gloo at 1 KB to 16 MB, times 256 tensors of 4 KB with and without fusion, fits α and β, and writes `build/out/results.json`.

**Part C: the serving design (about 3.5 h).** Llama-3-70B in bf16, 4,096 tokens of context per sequence, at most **30 ms per output token**.
1. Fill in `CHIPS` from the vendor pages. Use dense bf16, not the "with sparsity" figure:
   - [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/) (SXM column).
   - [AWS Neuron: Trainium2](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium2.html).
2. Fill in `ASSUMPTIONS`: per-direction link bandwidth for one all-reduce, small-message all-reduce latency, and a `source` string saying where each number comes from. For H100, [Scaling Book ch. 12](https://jax-ml.github.io/scaling-book/gpus/) gives the NVLink figure, and the SiFAR paper ([arXiv:2607.08973](https://arxiv.org/abs/2607.08973)) measures small all-reduces on Hopper. For Trn2, the [trn2 architecture page](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trn2-arch.html) gives the NeuronLink totals but no per-link or latency figures. State your assumption and mark it as one.
3. Write `plan` (the largest batch that fits and meets the SLO, by binary search on your `tp_decode_step`) and `choose` (the most tokens/s per chip). Run `python weeks/h8/build/starter.py design` to write `build/out/design.json`.
4. Write `build/out/design.md` (at least 600 words) with these sections, as `##` headings:
   - **Requirements**
   - **Facts and assumptions**
   - **Options**: the table your run printed.
   - **Choice**: including a per-dollar comparison using the on-demand prices from the [P5](https://aws.amazon.com/ec2/instance-types/p5/) and [Trn2](https://aws.amazon.com/ec2/instance-types/trn2/) pages.
   - **Scaling out**: replicas for 50,000 tokens/s.
   - **Risks**

Also keep an **experiment log** and write a one-page **write-up** in your journal (see the rubric).

## Target and how it is measured

`python weeks/h8/build/evaluate.py` prints `build target: PASS` only if every check passes:

| Check | Threshold |
|---|---|
| `ring_allreduce` sums on all 4 ranks: float32 with 1,000,003 elements, float64, int64, a 2-D tensor | exact for int64, 1e-5 otherwise |
| Bytes sent per rank for 2²⁰ float32 | exactly 2(p−1)/p · n · 4 = 6,291,456 (naive: exactly (p−1) · n · 4) |
| Peers | send to one ring neighbor only, receive from the other only |
| Collectives inside your functions | blocked: point-to-point only |
| `fused_allreduce` on 256 tensors, fp32 and fp64 mixed | sums right, dtypes kept |
| Time of ring / naive at 16 MB | ≤ 0.8 |
| Time of ring / gloo's `all_reduce` at 16 MB | ≤ 2.0 |
| Fusion speedup, 256 × 4 KB | ≥ 5× |
| Your α, β vs the relative least-squares fit of your own `results.json` | within 2% |
| Median relative error of your α–β model on your timings | ≤ 35% |
| Chip specs | within 2% of the vendor pages |
| Assumptions | H100 link ≤ 450 GB/s per direction; Trn2 ≤ 1.28 TB/s; latency 1 µs to 1 ms; sources given |
| `pytest weeks/h8 -k tp_decode` | passes |
| Every design row | reproduces your `tp_decode_step` to 1e-9; batch is the largest feasible |
| Choice | the row with the most tokens/s per chip |
| `design.md` | all six sections, at least 600 words |

The evaluator re-runs your Part A and B functions itself, on four fresh processes, with a recorder around `dist.isend`, `dist.irecv`, `dist.send` and `dist.recv`. Timing claims come from its own measurements, not from your JSON. If a send has no matching receive, the run fails after 3 minutes with that hint instead of hanging.

**Calibration** (run on the reference M-series Mac, 4 processes, 2026-12-08, three runs of the reference solution):

| Quantity | Measured |
|---|---|
| Ring, 16 MB | 55–58 ms (bus bandwidth about 0.44 GB/s on loopback) |
| Naive ring, 16 MB | 156–168 ms, so ring/naive is 0.34–0.35 |
| gloo `all_reduce`, 16 MB | 60–64 ms, so ring/gloo is 0.89–0.92 |
| 256 × 4 KB, one ring per tensor vs fused | 309–367 ms vs 6.2–6.6 ms, a 47–56× speedup |
| Fit | α = 344 µs per step, 1/β = 0.44 GB/s, median relative error 0.06 |
| Small messages (1–64 KB) | the naive ring is *faster*, 0.9–1.4 ms against 1.9–2.5 ms. Explain why in your log |

All runs took about 10 s to evaluate and about 40 s to bench. The thresholds sit well inside those margins, and the near misses below were each confirmed to fail:

| Near miss | Fails because |
|---|---|
| A "ring" that passes whole buffers | sends 12,582,912 bytes instead of 6,291,456; ring/naive 1.09 |
| Calling `dist.all_reduce` inside `ring_allreduce` | blocked, so no sums |
| No all-gather phase | wrong sums, half the bytes |
| Receiving from the wrong neighbor | deadlock; the evaluator times out with a hint |
| Fusion that still reduces one tensor at a time | speedup 0.99× |
| Fit without the 2(p−1) conversion | 5× off and a median error of 3.9 |
| H100 flops 1,979e12 (the sparse figure) | spec check |
| NVLink at 900 GB/s (both directions) | assumption check |
| `plan` ignoring the SLO | batch check |

Two variants pass on purpose:
- Plain unweighted least squares agreed with the relative fit within 2% on clean timings, so it isn't treated as a near miss. The relative fit is specified because it is the right one for sizes spanning four orders of magnitude.
- A *serialized* ring, with blocking `send`/`recv` and rank 0 sending first, is correct and bandwidth-optimal but 1.5× slower (0.52 × naive, 1.28 × gloo). Try it as an experiment and explain the slowdown.

Reference outputs live outside the repo; your outputs go to `weeks/h8/build/out/` (or `--out DIR` for both scripts).

## Compute and cost

CPU only. Four processes of about 260 MB each, about 1 GB in total. `bench` takes under a minute, `design` a second, `evaluate.py` about 10 s. Cost: $0.

## Grading rubric (100)

- **Correctness (35):** the Part A and B checks pass; the code is clear about which chunk moves in which step.
- **Target met (25):** `evaluate.py` prints `build target: PASS`.
- **Experiment log (20):**
  1. Predict the naive-versus-ring crossover size from your α and β, then find it in your table (the model says (p−1)α = (p−1)(1 − 2/p)nβ).
  2. Plot bus bandwidth against message size, and say where the α term stops mattering.
  3. Sweep the fusion buffer from 4 KB to 64 MB on the 256-tensor case and plot time against buffer size.
  4. Run the serialized variant and explain its cost.
  5. Change `WORLD` to 2 and re-run `bench`: which terms change as the α–β model predicts?
- **Write-up (20):** a one-page summary in your journal, plus `design.md`. A reviewer should be able to check every number in it against `design.json`, and the risks should name the assumption that most changes the answer.

## 🔥 Stretch

- Replace your ring with recursive halving-doubling for p = 4 and compare it at 1 KB and 16 MB with Exercise 1's predictions.
- Overlap: start the all-reduce of bucket j while copying bucket j+1 into its buffer (`isend` returns immediately), and measure what that hides.
- A two-level all-reduce on 4 processes split into 2 "nodes" of 2, with an artificial delay on the cross-"node" messages. Check it against `hierarchical_allreduce_time`.
- Extend `tp_decode_step` with an `overlap` flag that hides communication behind the next layer's weight reads. Re-run Part C and say which choices change.
