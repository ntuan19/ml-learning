# Week H3 build: needle trains an MLP-ResNet on its own backend

**Time:** 4 h (Sat 2 h port, Sun 2 h run, experiments and write-up) · **Compute:** your laptop's CPU (the C++ backend); optionally a free Colab T4 for the CUDA run · **Cost:** $0

## Goal and why it matters

HW2 gives you a neural-network library that runs on NumPy. HW3 gives you an NDArray backend with your own C++ and CUDA kernels, tested in isolation. Neither homework connects them: HW3 says outright that its tests touch only the backend, and HW4 is where the course brings the rest forward. This build closes that gap one week early. You port your HW2 library onto your HW3 backend, train HW2's MLP-ResNet on MNIST with `NEEDLE_BACKEND=nd`, and measure what your kernels cost. Every matmul, every `compact()`, every reduction in the run is code you wrote.

Why bother? Because the port is where the abstractions get real. You will find out which of your ops quietly relied on NumPy's implicit broadcasting, multi-axis reductions or free reshapes, why the tiled matmul you were proud of never runs on this model, and how many copies `compact()` makes per training step. Those are the questions a framework engineer answers every day.

## Setup

You need: HW2 passing its local tests, and HW3 with its CPU tests passing and `make` run (Parts 1–5; the CUDA parts are optional for this build).

```bash
cd ~/ml-learning
python weeks/h3/build/starter.py --hw3 ~/ml-assignments/dlsys-hw3        # writes weeks/h3/build/out/ (gitignored)
python weeks/h3/build/evaluate.py --hw3 ~/ml-assignments/dlsys-hw3       # PASS/FAIL against the target
```

`starter.py` imports *your* needle from `<hw3>/python` with `NEEDLE_BACKEND=nd`. It reads MNIST from `~/ml-assignments/dlsys-hw2/data` (HW2 ships the four `.gz` files; HW3 does not), so pass `--data DIR` if yours live elsewhere. Fill in the three TODOs (`build_model`, `train_epoch`, `predict`); the export, the kernel benchmarks and the backend comparison are provided. Don't change the export format or the file names: `evaluate.py` relies on them.

### Port HW2 onto HW3

HW3's `autograd.py` and `__init__.py` contain backend-selection code that HW2's versions lack, so **don't copy those two files**. Copy everything else you wrote, then fix what breaks:

1. **Copy** your HW2 `python/needle/ops/ops_mathematic.py`, `ops/ops_logarithmic.py`, `nn/nn_basic.py`, `optim.py`, `init/init_initializers.py` and `data/` files over HW3's stubs. Paste your `compute_gradient_of_variables` and `find_topo_sort` (and their helpers) into HW3's `autograd.py`.
2. **Switch the array API.** HW3's `ops_mathematic.py` still says `import numpy as array_api`. Replace it with `from ..backend_selection import array_api, BACKEND` in both op files, so `compute()` gets NDArrays.
3. **Fix the NumPy-isms**, one failing op at a time (notes §3, §4):
   - NDArray reductions take a **single axis**: loop over the axes of `Summation` and `LogSumExp`. A reduction over all axes returns shape `(1,)`, not `()`.
   - There is **no implicit broadcasting**: `broadcast_to` explicitly (the Linear bias, BatchNorm's statistics) and sum gradients back over the broadcast axes.
   - **Transpose** is `permute`; **reshape** needs a compact array, so call `.compact()` first.
   - Everything is **float32**. `init.randb` defaults to `dtype="bool"`, which `nd.array` rejects, so call it with `dtype="float32"` in Dropout.
   - **Devices:** pass `device=` to every `init` call, to every `Tensor` you build from NumPy, and to `init.one_hot` in `SoftmaxLoss` (use `logits.device`). A bare `Tensor(numpy_array)` under `NEEDLE_BACKEND=nd` picks up `backend_numpy`'s CPU device, which the NDArray backend cannot use.
   - Never call `.numpy()` inside an op's `compute()` to fall back to NumPy. It would work, and it would mean your kernels were not training the model.
4. **Smoke-test** before the full run: `python weeks/h3/build/starter.py --hw3 ... --epochs 1 --skip-compare`.

## Deliverables

1. `starter.py` with the three TODOs done, and your ported HW3 tree.
2. The outputs in `weeks/h3/build/out/`: `predictions.npy`, `weights.npz` and `log.json`.
3. A write-up in your journal, about one page: the results, the experiment table, and your answers to the questions under "Experiments".

## Target and how it is measured

**Target: test accuracy ≥ 96.7% after at most 5 epochs of HW2's recipe** (MLPResNet with hidden size 100 and 3 blocks, BatchNorm1d, dropout 0.1; Adam, learning rate 1e-3, weight decay 1e-3, batch 100), trained on your NDArray backend (`cpu`, or `cuda` on Colab). `python weeks/h3/build/evaluate.py --hw3 ~/ml-assignments/dlsys-hw3` checks:

| Check | Target |
|---|---|
| Test accuracy of `weights.npz`, recomputed in NumPy with an eval-mode forward pass (running statistics, no dropout) | ≥ 96.7% |
| `predictions.npy` agrees with that recomputation | ≥ 99.9% of the 10,000 test images |
| `log.json`: backend `nd`, device `cpu` or `cuda`, parameters stored as needle NDArrays on that device, 1–5 epochs, HW2's recipe | all true |
| Your backend, imported from `<hw3>/python`: `nd.cpu()` is a compiled extension, and matmul (ragged 37×45 @ 45×29, tile-aligned 64×64, a transposed input), sum and max over one axis, permute + compact, strided getitem, setitem into a strided slice, broadcast_to and element-wise ops on permuted views all match NumPy to 1e-4 | all pass |

It prints one PASS/FAIL line per check, then `build target: PASS` or `FAIL`, and exits with 0 or 1. Use `--out DIR`, `--data DIR` and `--hw3 DIR` if your paths differ. If you trained on CUDA and run `evaluate.py` on a machine without a GPU, it checks the CPU backend and says so.

**How the target was set.** No public number exists for this exact run (HW2 trains MLPResNet for 10 epochs on the NumPy backend, and its tests use other settings), so I calibrated it myself on an M3 Pro (CPU, 2 threads). A float32 PyTorch replica of HW2's recipe (weights of shape (in, out) with Kaiming-uniform init, a bias initialized with `fan_in = out_features`, BatchNorm with a biased running variance and momentum 0.1, inverted dropout, Adam with L2 weight decay added to the gradient) reached **96.97–97.59% after 5 epochs over 9 seeds (median 97.28%)**; with seeds 0–2, 1 epoch gave 95.2–95.5%, 3 epochs 96.5–97.2% and 10 epochs 97.0–97.6%. The solved `starter.py`, run against a PyTorch-backed stand-in for needle with seed 0, reached 97.47%. So 96.7% sits 0.27 points below the worst seed. An independent re-implementation of the replica, written for review (2026-12-08), gave 97.50%, 97.18% and 97.06% after 5 epochs (seeds 0–2) and 95.22% after 1 epoch. `evaluate.py`'s NumPy eval-mode forward agreed with its predictions on 100% of the test images. Near-misses I ran through `evaluate.py`, all of which fail:

| Near-miss | What `evaluate.py` sees |
|---|---|
| 1 epoch instead of 5 | 95.37% accuracy: FAIL |
| BatchNorm running statistics never updated | 85.36% (stand-in) and 88.42% (replica): FAIL |
| `predict` left the model in training mode | `predictions.npy` alone scores 97.03%, but agrees with the eval-mode recomputation on only 98.70%: FAIL |
| Parameters created on `cpu_numpy` (NumPy kernels, not yours) | the log check: FAIL |
| `nd.cpu()` backed by a Python module instead of the compiled `.so` | the backend check: FAIL |
| A `__getitem__` that ignores steps, or a matmul wrong on ragged shapes | the backend check: FAIL |

What it can't see: whether an op secretly calls `.numpy()` inside `compute()`. The rubric checks that by reading your code. I could not time your C++ backend here (it is your HW3 code), so the expected run time is an estimate: one epoch is about 40 GFLOP of matmul (notes §4.3), which a naive kernel at 1–2 GFLOP/s does in 20–40 s, plus Python overhead for about 600 steps of a few hundred ops each. Expect a few minutes per epoch on a laptop, and log what you get.

## Experiments (log them in `log.json` or your journal, and answer in the write-up)

1. **Your kernels against NumPy's.** `starter.py` times one epoch on 10,000 images on your `cpu` device and on `cpu_numpy` (the same NDArray Python code, with NumPy doing the raw work). Report both. Then profile one epoch (`python -m cProfile -s cumtime weeks/h3/build/starter.py ... --epochs 1 --skip-compare`) and give the five most expensive functions. Is the time in your kernels, in `compact()`, or in Python?
2. **Matmul.** Report the logged GFLOP/s for `aligned_256`, `ragged_250` and `mnist_100x784x100`. Explain the gap between the first two with notes §4.1–4.3, and explain why the tiled kernel never runs during training. Put your three numbers on the H1 roofline of your machine.
3. **Copies.** Count `compact()` calls that actually copy, and the bytes they copy, in one training step: wrap `NDArray.compact` with a counter before you train. Which ops cause most of them (look at matmul's backward and at broadcasts)? How many bytes would a strided-input kernel (PyTorch's design, notes §1) save?
4. **Optional, Colab T4:** train with `--device cuda` and compare the epoch time with your CPU run. At batch 100 the matrices are tiny. Use notes §6 to explain how much of each step goes to launching kernels and to `cudaMalloc`/`cudaFree` calls, which HW3's backend makes for every array.

## Grading rubric (100 points)

| Area | Points | Full marks when |
|---|---|---|
| Correctness | 35 | The port uses only NDArray operations inside `compute()` (no `.numpy()` round trips); HW3's CPU tests pass; the backend spot-checks pass |
| Target met | 25 | `evaluate.py` prints `build target: PASS` |
| Experiment log | 20 | Experiments 1–3 with numbers: epoch times, the profile's top five, GFLOP/s, copy counts and bytes |
| Write-up | 20 | Every question answered with a measurement or a derivation from the notes; the port's pitfalls you hit are listed with their fixes |

## 🔥 Stretch goals

- **A fast CUDA matmul.** Replace the one-thread-per-output kernel with shared-memory tiling (each block loads $T\times T$ tiles of A and B, then each thread accumulates a small register tile). Measure GFLOP/s on a T4 at 1024³, and compare with `torch.matmul` on the same GPU.
- **Replay your allocations through Exercise 8.** Record the size of every new NDArray in one training step (wrap `NDArray.make`), and its free (a `weakref.finalize` on the handle). Replay the trace through your `CachingAllocator`. How many device mallocs does a warm step need, and how large is reserved minus allocated?
- **A faster CPU matmul.** Register-block your `Matmul` (for example 4×8 outputs per inner loop) so that ragged shapes also run fast, and rerun experiment 1.
- **Convolutions.** Implement `Conv` with im2col on your backend (Exercise 7, then HW4's Part 4) and train a small CNN.
