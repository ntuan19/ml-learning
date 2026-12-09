# Week H7 build: a pipelined systolic array, and a fused NKI kernel

**Part A** builds a cycle-exact simulator of a 128 × 128 weight-stationary systolic array with double-buffered weights, the machine inside TPU v1's Matrix Multiply Unit and Trainium's Tensor Engine. **Part B** writes the same layer, dense + bias + ReLU, as an NKI kernel and checks it on the NKI CPU simulator. Part A runs on any laptop; Part B needs Linux x86_64, which a free Colab notebook provides. Cost: $0.

## Why this matters

Exercises 2 and 3 simulate one tile on an array as big as the matrix. Real arrays are fixed (128 × 128) and the matrices are not, so the hardware tiles them and overlaps three things: loading the next tile's weights, streaming the current tile's activations, and draining the last tile's partial sums. That overlap is why TPU v1 holds "one 64 KiB tile of weights plus one for double-buffering" (paper §2) and why Trainium has background LoadStationary (notes §8). When you can predict a matmul's cycle count to the cycle from its shape, you can read a profiler trace, choose tile shapes, and tell a memory-bound kernel from a badly scheduled one. Part B is the same computation written the way Trainium programmers write it.

## The machine (Part A)

A `SystolicArray(rows=R, cols=C, acc_dtype)` computes `Y = X @ W` for `X` of shape (M, K) and `W` of shape (K, N):

1. **Tiling.** `W` is zero-padded to multiples of R and C and cut into T = ⌈K/R⌉ · ⌈N/C⌉ tiles, ordered with the K tiles innermost (all K tiles of the first column block, then the next column block). Each tile streams all M rows of `X` (padded to the tile's K range).
2. **Weights.** Each PE has **two weight slots**. Tile i uses slot i mod 2. Loading a tile takes R cycles (one row per cycle) on a **single weight bus**, and a tile may only start loading into its slot when the tile that used that slot before it (tile i − 2) has completely left the array.
3. **Streaming.** One row of activations enters per cycle. Tile i starts streaming when its weights are loaded and the previous tile's last row has entered. Array row k sees stream row t − k at cycle t (the skew of Exercise 1), activations move right one PE per cycle, partial sums move down one PE per cycle, and every activation carries a **tile tag** so each PE multiplies it by the weight slot of its own tile. A row streamed at cycle s leaves column n of the bottom row at cycle s + (R − 1) + n.
4. **Accumulation.** Outputs of the K tiles of a column block add into the same accumulators, in `acc_dtype`.

These rules give the schedule you implement in `schedule()`. With $d_j = s_j + M + R + C - 2$ the cycle by which tile j has drained (missing terms are 0):

$$\ell_i = \max(\ell_{i-1},\ d_{i-2}) + R, \qquad s_i = \max(s_{i-1} + M,\ \ell_i), \qquad \text{cycles} = s_{T-1} + M + R + C - 2.$$

**Worked example** (M = 512, K = N = 256, R = C = 128, T = 4 tiles): load_done = [128, 256, 1022, 1534] and start = [128, 640, 1152, 1664]. Tile 2 must wait for tile 0 to drain at cycle 894 before loading into slot 0, but it is still loaded (1022) before tile 1 has finished streaming (1152), so the wait is hidden. Total: 1664 + 512 + 254 = **2430 cycles**, utilization $512 \cdot 256 \cdot 256 / (128^2 \cdot 2430) = 84.3\%$.

## Deliverables

1. `weeks/h7/build/starter.py`, with the three TODO blocks filled:
   - `SystolicArray.schedule` (the recurrence above);
   - the per-cycle loop in `SystolicArray.matmul`, **vectorized over all R × C PEs** (no Python loop over PEs: the speed target below rules it out);
   - `dense_relu_kernel` (Part B).
2. `python weeks/h7/build/starter.py --out /tmp/h7_build/results.json` run on your machine: the utilization sweep and the padding experiment it prints.
3. `log.md` in your journal: the sweep as a table, a plot or table of utilization against M with the closed form $U \approx MT/\text{cycles}$ next to it, the near-miss you hit first and how you found it, and the answers to the questions at the end of this handout.

## Part B: fused dense + bias + ReLU in NKI

`dense_relu_kernel(xT, w, b)` computes `yT = relu(w.T @ xT + b)` with `xT` of shape (K, M), `w` of shape (K, N) and `b` of shape (N, 1). It is TPU v1's `MatrixMultiply` followed by `Activate`, on Trainium:

- **Weights are stationary** (N tiles of `gemm_stationary_fmax` = 128), **activations move** (M tiles of `gemm_moving_fmax` = 512), and K is tiled by `pmax` = 128 partitions. Output features land on the partition axis, so the bias is a (128, 1) per-partition vector.
- Accumulate the K tiles with `nisa.nc_matmul(dst=psum_tile, stationary=w_tile, moving=x_tile)` into one fp32 PSUM tile of (128, 512): one PSUM bank.
- Apply bias and ReLU in the copy-out with a single `nisa.activation(dst=sbuf_tile, op=nl.relu, data=psum_tile, bias=b_tile)` (the Scalar Engine reads PSUM and writes SBUF), then `nisa.dma_copy` the tile to `yT` in HBM.

The kernel and `run_nki_dense_relu()` are written against the NKI 0.8.0 API (`import nki`, `nki.jit`, `nki.simulate`). **Setup (Colab or any Linux x86_64 machine; the `nki` 0.8.0 wheel requires Python ≥ 3.11, so check `python --version` first):**

```bash
pip install neuronx-cc==2.* nki --extra-index-url=https://pip.repos.neuron.amazonaws.com   # about 700 MB
export NEURON_PLATFORM_TARGET_OVERRIDE=trn2      # simulate a Trainium2 NeuronCore (NeuronCore-v3)
python weeks/h7/build/evaluate.py --nki          # Part A, then Part B on the CPU simulator
pytest weeks/h7 -m neuron -q                     # the three neuron-marked tests
```

The install command is the one in the Neuron [setup guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/get-started/setup-env.html); the target variable is from the [simulator guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/nki_simulator.html). The course's `conftest.py` runs neuron-marked tests only when `neuronxcc` imports, which is why the command installs `neuronx-cc` as well as `nki`. On a Mac both are unavailable, the three tests are skipped and the gate shows 🟡; that is expected (see the README's ✅).

## Targets and how they are measured

```bash
python weeks/h7/build/evaluate.py                          # Part A
python weeks/h7/build/evaluate.py --nki                    # Part A and Part B (Linux x86_64)
```

`evaluate.py` imports your `SystolicArray` and recomputes the timeline independently. It prints `build target: PASS` only if:

| Check | Target |
|---|---|
| Exact results | integer inputs in [−128, 127] with int32 accumulators match `X @ W` exactly on 6 shapes, from (5, 3, 4) on 4 × 4 to (64, 200, 300) and (2, 300, 130) on 128 × 128 (partial tiles in K and N) |
| Cycle count | `stats["cycles"]` equals the timeline above on every shape; `len(stats["active"]) == cycles` and `sum(stats["active"]) == M·K·N` |
| Float accuracy | float32 (512, 256, 256) on 128 × 128 within relative error 1e-5 of a float64 reference (relative to the largest output) |
| Utilization | `stats["utilization"] == M·K·N / (R·C·cycles)` |
| Speed | that float32 run simulated in ≤ 5 s |
| Part B (`--nki`) | for (K, M, N) = (256, 512, 256) and (128, 1024, 128): `np.allclose(out, ref, atol=1e-4, rtol=1e-2)`, the tolerance of the NKI matmul tutorial |

**Calibration (measured, not invented).** The reference solution on the authoring Mac (Apple M-series, `OMP_NUM_THREADS=2`): every shape exact, cycles equal to the timeline, float32 relative error 3.1e-7, 2430 cycles, utilization 0.8428, simulated in 0.55 s. Each of these plausible near-misses was written and run, and **fails**:

| Near-miss | What `evaluate.py` sees |
|---|---|
| No pipelining: each tile waits for the previous one to drain before loading | 3192 cycles (expected 2430), utilization 0.64 |
| A single weight slot per PE | 3576 cycles, utilization 0.57 |
| Cycle count off by one (counting the last output's cycle, not cycle + 1) | 2431 cycles |
| fp16 accumulators | relative error 3.7e-3 against the 1e-5 limit |
| A Python loop over the 16,384 PEs each cycle | correct, but about 8.5 s against the 5 s limit |

The 5 s limit leaves about 9× headroom over the vectorized reference, so a slower laptop still passes. The 1e-5 tolerance sits between float32 rounding (3e-7) and fp16 accumulation (4e-3). Part B was **not** run during authoring (the `nki` package installs only on Linux x86_64), so its tolerance comes from the tutorial, not from a measurement. If your kernel fails it by a small margin, compare against a float64 reference before changing the kernel.

**Reference sweep** (`starter.py`, K = N = 256 on 128 × 128, float32; your cycle counts must match exactly, your times will differ):

| M | cycles | utilization |
|---|---|---|
| 8 | 908 | 0.035 |
| 32 | 956 | 0.134 |
| 128 | 1148 | 0.446 |
| 256 | 1532 | 0.668 |
| 512 | 2430 | 0.843 |
| 1024 | 4478 | 0.915 |

The padding experiment prints that a 600 × 600 weight matrix needs 25 tiles with 87.9% real weights on a 128 × 128 array, and 9 tiles with 61.0% on 256 × 256: the reason TPU v1's §7 found a bigger array slower.

## Compute, runtime and cost

- Part A: CPU only, under a minute for the whole sweep.
- Part B: a free Colab CPU runtime; the install takes a few minutes and the simulator runs each case in seconds.
- Cost: **$0**. No Trainium instance is needed for the target.

## Grading rubric (100 points)

| Area | Points | Full marks |
|---|---|---|
| Correctness | 40 | `evaluate.py` Part A PASS (30); Part B PASS on the simulator, or the neuron-marked tests pass (10) |
| Target met honestly | 20 | the vectorized loop is yours; the hazard assert is kept; no reading of `X @ W` inside `matmul` |
| Experiment log | 20 | the sweep table, utilization against M with the closed form, the padding result, and one bug you hit and how you found it |
| Write-up | 20 | short answers to the four questions below, with numbers from your runs |

**Write-up questions.**
1. At M = 8 the array is 3.5% busy. Using the recurrence, explain which term dominates and what TPU v1's Table 3 calls the same effect.
2. Below which M does tile 2 wait for its weights ($s_2 = \ell_2 > s_1 + M$) on a 128 × 128 array? Derive the threshold from the recurrence in terms of R and C, then check it with `schedule()`.
3. Your NKI kernel puts the weights stationary and streams activations. When would you swap them? Use the Tensor Engine cost model (notes §8, Exercise 10).
4. Why does the bias come in for free in Part B, and what would it cost to add it with a separate Vector Engine instruction after the copy-out?

## 🔥 Stretch

- **Output-stationary at array scale.** Add an `os` mode to `SystolicArray` with a cycle model, and compare cycles and SRAM traffic with weight-stationary on (M, K, N) = (512, 1024, 256).
- **bf16 inputs.** Round `X` and `W` with your Exercise 7 `round_to_bf16` before streaming, keep fp32 accumulators, and check the error is one bf16 rounding of the inputs, not of the sum. `ml_dtypes` (if installed) gives a bf16 NumPy dtype to compare with.
- **Validate against SCALE-Sim.** The 2026 SCALE-Sim TPU paper ([arXiv:2603.22535](https://arxiv.org/abs/2603.22535)) validates the SCALE-Sim systolic-array simulator against real TPUs. Compare its weight-stationary cycle counts on your sweep shapes with yours and explain any difference in fill and drain.
- **Run Part B on a real Trainium2.** Only in a personal **dev or sandbox AWS account, never a production one**. Launch one `trn2.3xlarge` (1 Trainium2 chip, see the [Trn2 instance page](https://aws.amazon.com/ec2/instance-types/trn2/)) with the Neuron Deep Learning AMI, run the kernel with `nki.execute()` (new in NKI 0.8.0), and profile it with Neuron Explorer. The instance page lists no prices; check the current on-demand or [Capacity Blocks](https://aws.amazon.com/ec2/capacityblocks/pricing/) price for your region before you start, and set a billing alarm. **Shutdown checklist:** terminate the instance (not just stop it); delete its EBS volumes and any snapshots or AMIs you made; release any Elastic IP; cancel any unused Capacity Block reservation; check the EC2 console in every region you used shows nothing running; check the Billing console the next day.
