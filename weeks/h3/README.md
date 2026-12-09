# Week H3 · DL Systems II: NN library and CPU/CUDA backends

> **Hardware track** · ~40 h · [← Week H2](../h2/README.md) · [Week H4 →](../h4/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/h3`

> 💡 **Big idea:** A framework has two halves. The top half is the neural-network library: modules that form a tree, initializers, normalization layers and optimizers, all written in terms of tensor ops. The bottom half is the array backend that actually runs those ops: a flat buffer of numbers plus a small "catalog card" (shape, strides, offset) that says how to read it, and kernels that walk the card on a CPU or a GPU. Most array operations (transpose, broadcast, slicing) only write a new card, which is why they are free; the cost lives in the kernels and in the memory they move. This week you build both halves of CMU's *needle*, join them, and read how PyTorch manages GPU memory underneath it all.

🎯 **By Sunday you can:**
1. Pass all of DLSys HW2 (initializers, `nn` modules, SGD and Adam, data loading, the MLP-ResNet) and HW3 Parts 1–5 (the strided NDArray and its C++ CPU backend) with the course's local tests, and Parts 6–9 (the CUDA backend) on a free Colab T4.
2. Implement NumPy and PyTorch view semantics as pure metadata: storage offsets, basic indexing with negative steps, and the view-or-copy rule for reshape, matching NumPy and `torch.Tensor.view` on every case in the tests.
3. Count the memory traffic of a tiled matmul and the 32-byte transactions of a GPU access pattern exactly, and use those counts to explain the GFLOP/s of your own kernels.
4. Implement a model of PyTorch's CUDA caching allocator (512-byte rounding, small and large pools, best fit with splitting, merging, release-and-retry on OOM) that makes zero device mallocs in a warm training loop.
5. Train HW2's MLP-ResNet on **your own** NDArray backend to **≥ 96.7%** MNIST test accuracy in at most 5 epochs.

## ⏱ Hour budget

Assignment-heavy week (spec §4).

| Block | Hours |
|---|---|
| 📺 Lectures | 6 |
| 📖 Reading + 📄 papers + 📝 notes (includes the 🏢 time-box or its free alternative) | 4 |
| 🎓 Assignment + 🛠 Build (HW2 8.5 h, HW3 9.5 h, build 4 h) | 22 |
| 🧪 Exercises + debug drills | 4 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

CMU 10-414/714 *Deep Learning Systems* (Dettmers and Chen, Fall 2026). The [lectures page](https://dlsyscourse.org/lectures/) links the slides, the notebooks and the public videos, which are the 2022 recordings. The 2022 lecture numbers differ from the Fall 2026 page, so both are given. Watch at 1.25× if you are short on time.

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [Lecture 7 - Neural Network Abstractions](https://www.youtube.com/watch?v=fzKNkS_5E6U) 🆓 (60 min; Fall 2026 page: lecture 7, [slides](https://dlsyscourse.org/slides/7-nn-framework.pdf)) | Modules, losses, optimizers, initialization and data loaders as composable pieces: the design of HW2 | 1 h |
| ⭐ | [Lecture 8 - Neural Network Library Implementation](https://www.youtube.com/watch?v=uB81vGRrH0c) 🆓 (56 min; Fall 2026 page: lecture 9, [notebook](https://github.com/dlsyscourse/lecture8/blob/ca9cfd9d7d9d185f3062db079c74a4fe990b0a95/8_nn_library_implementation.ipynb)) | Updating a tensor's `data` without growing the graph, numerical stability, then `Module`, a loss, an optimizer and initialization, live-coded on needle | 1 h |
| | [Lecture 9 - Normalization and Regularization](https://www.youtube.com/watch?v=ky7qiKyZmnE) 🆓 (80 min; Fall 2026 page: lecture 8, [Fall 2026 slides](https://dlsyscourse.org/slides/norm_reg.pdf)) | LayerNorm and BatchNorm, dropout and other regularization, and how they interact with optimization and initialization: HW2 Q2 | 1.35 h |
| ⭐ | [Lecture 11 - Hardware Acceleration](https://www.youtube.com/watch?v=es6s6T1bTtI) 🆓 (45 min; Fall 2026 page: lecture 10, [slides](https://dlsyscourse.org/slides/11-hardware-acceleration.pdf)) | Vectorization, data layout and strides, parallelization, cache-aware tiled matmul: notes §3–4 | 0.75 h |
| ⭐ | [Lecture 12 - GPU Acceleration](https://www.youtube.com/watch?v=jYCxVirq4d0) 🆓 (44 min; Fall 2026 page: lecture 12, [slides](https://dlsyscourse.org/slides/12-gpu-acceleration.pdf)) | The SIMT programming model, threads, blocks and shared memory, and the GPU matmul case study: HW3 Parts 6–9 | 0.75 h |
| ⭐ | [Lecture 13 - Hardware Acceleration Implementation](https://www.youtube.com/watch?v=XdhUZRXA7fg) 🆓 (50 min; Fall 2026 page: lecture 13) | The NDArray data structure, transformations as strided computation, the CUDA backend and how to add an operator: the skeleton of HW3 | 0.85 h |
| | Lecture 13 [notebook](https://github.com/dlsyscourse/lecture13/blob/4dc3485524b9997ab671b4c1f5fe1902c76b558b/14_hardware_acceleration_architecture_overview.ipynb) 🆓 | Read it alongside the video, from "Codebase walkthrough" to "Connect back to needle Tensor" (running it needs a Colab GPU runtime) | 0.3 h |

Lecture 6 belongs to H2's stretch list, and Lecture 14 (convolutions) is in 🔥 below.

## 🎓 University assignment

**DLSys HW2 (Questions 0–5) and HW3 (Parts 1–9), CMU 10-414/714, Fall 2026.** [Assignments page](https://dlsyscourse.org/assignments/) · [HW2 repo](https://github.com/dlsyscourse/hw2/tree/efd456b97e22fd3ce49d338bad1249a104147816) · [HW3 repo](https://github.com/dlsyscourse/hw3/tree/b8e8825b983e7f0ef494d978a1e272406b482b72)

I checked both repos on 2026-12-08: they are public, and they are the ones the Fall 2026 assignments page links (HW2 released 9/22/26 and due 10/08/26; HW3 released 10/08/26 and due 10/29/26). Their last commits (24 September and 9 October 2026) are the pins below. The handouts are the notebooks `hw2.ipynb` and `hw3.ipynb` in each repo, written for Colab: read them in full, because they hold the instructions. Run the tests on your laptop in the homework virtualenv from H2, not in `~/ml-env`.

```bash
source ~/ml-assignments/dlsys-venv/bin/activate          # made in H2; otherwise python3 -m venv it first
pip install numpy pytest pybind11 requests               # mugrade needs requests, and --no-deps below skips it
pip install --upgrade --no-deps git+https://github.com/dlsys10714/mugrade.git   # the tests import mugrade
brew install cmake                                       # HW3's Makefile runs CMake (or get it from cmake.org)

git clone https://github.com/dlsyscourse/hw2 ~/ml-assignments/dlsys-hw2
cd ~/ml-assignments/dlsys-hw2 && git checkout efd456b97e22fd3ce49d338bad1249a104147816
cp ~/ml-assignments/dlsys-hw1/python/needle/autograd.py python/needle/autograd.py                    # Question 0
cp ~/ml-assignments/dlsys-hw1/python/needle/ops/ops_mathematic.py python/needle/ops/ops_mathematic.py
python3 -m pytest -v -k "test_init"   # Q1; then -k test_nn_linear, test_nn_relu, ..., test_optim_adam, test_mlp (the notebook lists each)
python3 -m pytest tests/hw2           # gate: every HW2 test passes (run from the repo root: the tests add ./python and ./apps to sys.path)

git clone https://github.com/dlsyscourse/hw3 ~/ml-assignments/dlsys-hw3
cd ~/ml-assignments/dlsys-hw3 && git checkout b8e8825b983e7f0ef494d978a1e272406b482b72
make                                  # first, even for Part 1: ndarray.py imports the compiled CPU module (the stubs compile)
python3 -m pytest -v -k "(permute or reshape or broadcast or getitem) and cpu and not compact"   # Part 1 (Python only)
make                                  # Parts 2-5: rerun after every .cc change
python3 -m pytest -v -k "(compact or setitem) and cpu"                                           # Part 2
python3 -m pytest -v -k "(ewise_fn or ewise_max or log or exp or tanh or (scalar and not setitem)) and cpu"   # Part 3
python3 -m pytest -v -k "reduce and cpu"                                                         # Part 4
python3 -m pytest -v -k "matmul and (cpu or tiled)"                                              # Part 5
python3 -m pytest -v -k "not cuda"    # gate on a laptop: Parts 1-5 (the CUDA tests skip themselves without a GPU)
```

**Parts 6–9 need a GPU.** Open the HW3 notebook in Colab as the handout describes, use a CPU runtime for Parts 1–5, then switch to **Runtime → Change runtime type → T4 GPU**. That gives you a fresh machine, so rerun the setup cells and `make clean && make`, and check that the output says `Found cuda, building cuda backend`. The same test filters with `cuda` instead of `cpu` check each part; `python3 -m pytest -v -k cuda` is the GPU gate. The free T4 costs $0, but Colab does not guarantee one at every hour.

What to do, part by part:
- **HW2 (8.5 h).** Q0 copy your HW1 `autograd.py` and `ops_mathematic.py` (with Q1, 1 h). Q1 the four Xavier and Kaiming initializers. Q2 the `nn` modules: `Linear`, `ReLU` and `Sequential` (1 h), then `LogSumExp`, `LogSoftmax`, `SoftmaxLoss`, `LayerNorm1d`, `Flatten`, `BatchNorm1d`, `Dropout` and `Residual` (2.4 h). Q3 `SGD` and `Adam` with weight decay (1.25 h). Q4 `RandomFlipHorizontal`, `RandomCrop`, `MNISTDataset` and `DataLoader` (1 h). Q5 `ResidualBlock`, `MLPResNet`, `epoch` and `train_mnist` (1.35 h). Keep 0.5 h for fixing what the full test run finds. Note that `Linear` stores its weight as (in, out) and must create the weight before the bias (the expected test values assume that order), and that `BatchNorm1d` keeps the *biased* batch variance in its running estimate.
- **HW3 (9.5 h).** Part 1 the Python NDArray ops `reshape`, `permute`, `broadcast_to` and `__getitem__`, as metadata only (1.5 h). Part 2 the C++ `Compact`, `EwiseSetitem` and `ScalarSetitem` kernels (1.5 h). Part 3 the element-wise and scalar ops (1 h). Part 4 the reductions (1 h). Part 5 the naive and tiled matmul, with `AlignedDot` (1.5 h). Parts 6–9 the same four on CUDA, on Colab (3 h). The naive one-thread-per-output CUDA matmul passes the tests; the shared-memory tiled version is a 🔥 stretch. Uncomment each `m.def(...)` binding at the bottom of the `.cc` and `.cu` files once its function is written, or the tests fail with `AttributeError`.
- The HW3 tests check only the backend, so your HW2 library is not needed there (the handout says so). The build joins them.

**Autograder.** The course grades through [mugrade](https://github.com/locuslab/mugrade) (`python3 -m mugrade submit "$MY_API_KEY" hw3 -k ...` sends outputs of hidden test cases to the server). Accounts are set up automatically only for students enrolled or waitlisted at CMU, so unless you are one you cannot submit or see the hidden-case results. You don't need an account to run the local `pytest` suites, which are this week's gate; they only need the `mugrade` package installed.

**Honor code.** The course requires homework to be done individually and asks students not to share solutions. Keep your clones private (no public forks or gists), and don't post solutions anywhere.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 1.5 h |
| ⭐ | Paszke et al. 2019, with the [paper guide](../../papers/pytorch.md) | see 📄 | 1.25 h |
| | TVM, the skim card below | §1–2 and Figures 4–5 | 0.25 h |
| | 🏢 [*Introduction to the internals of ML frameworks (with the example of PyTorch)*](https://broadcast.amazon.com/videos/1379661) (see [🏢 Internal](#-internal)). **Free alternative:** Edward Yang, ["PyTorch internals"](http://blog.ezyang.com/2019/05/pytorch-internals/) 🆓, the whole post (tensors, strides and storage, the dispatcher, writing kernels) | one or the other, time-boxed | 0.75 h |
| | NVIDIA, [*CUDA C++ Best Practices Guide*](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory) 🆓 | §10.2.1 Coalesced Access to Global Memory, with its figures (Exercise 6 uses its examples) | 0.25 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Paszke et al., *PyTorch: An Imperative Style, High-Performance Deep Learning Library* (NeurIPS 2019) | deep | [papers/pytorch.md](../../papers/pytorch.md) | `exercises.py` #8 |
| Chen et al., *TVM: An Automated End-to-End Optimizing Compiler for Deep Learning* (OSDI 2018) | skim | card below | — |

**Skim card: TVM (2018).**
- **What:** a compiler that takes a model graph from a framework and generates fast kernels for CPUs, GPUs and accelerators itself, instead of calling a hand-written library for every operator on every device.
- **Why:** this week you write each kernel by hand for two devices; TVM's answer to "every op × every device" is to separate *what* to compute (a tensor expression) from *how* (a schedule: tiling, loop order, caching, binding to threads), borrowing Halide's idea, and to search the schedule space with an ML-based cost model.
- **Key result:** speedups of 1.2× to 3.8× over frameworks backed by hand-optimized libraries, on a server GPU, an embedded GPU, an embedded CPU and an FPGA accelerator.
- **Look at:** Figure 4 (operator fusion gives 1.2× to 2× by cutting memory traffic) and Figure 5 (a schedule rewriting a matmul step by step: the tiling of notes §4, as code).
- **Link:** [arXiv:1802.04799](https://arxiv.org/abs/1802.04799) · [OSDI '18 page](https://www.usenix.org/conference/osdi18/presentation/chen)
- Q1: Your HW3 matmul has the tile size and loop order fixed in C++. Which of TVM's schedule primitives would express your tiled kernel, and what would it search over that you chose by hand?
- Q2: Why does fusing an element-wise op into the matmul before it save time, in terms of the bytes your NDArray backend moves for `relu(A @ B)`?

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [Broadcast: *Introduction to the internals of ML frameworks (with the example of PyTorch)*](https://broadcast.amazon.com/videos/1379661) 🏢 | A GPU-focused tour of what sits under a framework like PyTorch: the CUDA execution model (grids, blocks, streaming multiprocessors), operators with forward and backward passes and the layers and modules built from them, memory-bound versus compute-bound operators, and the trip from global memory to registers that every kernel makes. It is this week's stack, seen from inside PyTorch. Broadcast shows no length; about 55 min, estimated from the transcript, so watch at 1.25× to fit the time-box | 0.75 h time-box, counted in 📖 |
| [Broadcast: *HPC07: Going Native- PyTorch on Trainium with Neuron*](https://broadcast.amazon.com/videos/1893545) 🏢 | 🔥 How the Neuron SDK moved from an XLA bridge to native PyTorch: a device registered through the dispatcher's `PrivateUse1` hook, eager mode with a per-op compile cache, `torch.compile` as the graph path, and custom kernels registered like Triton ones. The first part pairs with the paper guide and with this week's system-design prompt; the later parts (parallelism, a vLLM demo) are H8 material. About 45–50 min, estimated from the transcript | stretch |
| [Broadcast: *Advanced PyTorch*](https://broadcast.amazon.com/videos/672181) 🏢 | 🔥 A long live session on the PyTorch ecosystem: eager versus graph mode, FX graphs, the dispatcher, contiguity, why `nvidia-smi` shows more memory than you allocated, and PyTorch 2's compiler stack and accelerator backends. About 90 min, estimated from the transcript | stretch |

## 🔍 Code reading

**[pytorch/c10/cuda/CUDACachingAllocator.cpp](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp)** (the v2.15.0 tag, commit `31a77fc`). It is the real version of Exercise 8 and of the paper's §5.3: every CUDA tensor in PyTorch gets its memory here. It is over 4,000 lines; read only the parts below. Answer before checking [notes.md](notes.md#code-reading-answers):
1. The [header comment (lines 106–134)](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L106-L134) lists the allocator's rules. Which of them does Exercise 8 implement, which does it leave out, and why can it leave them out under the default configuration?
2. In [`round_size` (lines 3207–3219)](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3207-L3219), what does a 1,100-byte request become by default, and what does a 5,000,000-byte request become with `roundup_power2_divisions` set to 4? Why would you configure that?
3. Read [`should_split` (lines 3837–3855)](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3837-L3855) and [`get_allocation_size` (lines 3857–3865)](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3857-L3865). Why do requests between 1 and 10 MiB get a 20 MiB segment, and why does the large pool split a block only when the remainder is over 1 MiB, while the small pool splits down to 512 bytes?
4. In [`get_free_block` (lines 3867–3928)](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3867-L3928), with the block comparator at [lines 1225–1238](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L1225-L1238), how does one `lower_bound` call give best fit in $O(\log n)$, and how does the code know nothing fits?
5. Follow the miss path in [`malloc` (lines 1825–2114)](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L1825-L2114). List, in order, what it tries before raising out-of-memory. Why does `release_cached_blocks` synchronize events before it calls `cudaFree`?

## 🧪 Exercises

Run: `pytest weeks/h3 -q` (tests) · `python check.py weeks/h3` (gate). They cover what HW2 and HW3 leave out: full NumPy and PyTorch view semantics, memory traffic you can count, statistics you can merge, coalescing, im2col and the allocator under every PyTorch tensor. NumPy only; PyTorch appears in the tests as the reference.

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `strided_offsets` | `exercises.py` | The storage index of every element of a strided view, vectorized; zero and negative strides (notes §3.1) |
| 2 | `index_view` | `exercises.py` | NumPy basic indexing (integers, slices with negative steps, `None`; no `...`) as metadata only (§3.2) |
| 3 | `view_strides` | `exercises.py` | When a reshape can stay a view: PyTorch's `computeStride`, checked against `torch.Tensor.view` (§3.4) |
| 4 | `tiled_matmul`, `matmul_traffic` | `exercises.py` | Tiled matmul with exact load counts and arithmetic intensity (§4.2–4.3) |
| 5 | `merge_moments`, `blocked_mean_var` | `exercises.py` | Mergeable mean and variance (Chan, Golub and LeVeque), stable in float32 (§4.4) |
| 6 | `warp_transactions`, `compact_kernel_transactions` | `exercises.py` | Coalescing: 32-byte transactions per warp, and the cost of HW3's `Compact` kernel on a transpose (§5.2; Best Practices §10.2.1) |
| 7 | `im2col_view`, `conv2d_im2col` | `exercises.py` | Convolution as one matmul over a zero-copy window view, checked against PyTorch (§7, a preview of HW4) |
| 8 | `CachingAllocator` | `exercises.py` | PyTorch's CUDA caching allocator: rounding, pools, best fit, splitting, merging, OOM retry (§6; PyTorch paper §5.3) |
| D1 | 🐛 Adding two row slices gives the values of the first rows, and `x[3].sum()` sums row 0, but printing the slices looks right | `debug_strided_view.py` | find and fix the silent bug |
| D2 | 🐛 After `model.eval()`, predictions depend on the batch: batch size 1 predicts one class for everything, and two eval passes disagree | `debug_module_eval.py` | find and fix the silent bug |

## 🛠 Build: needle trains an MLP-ResNet on its own backend

HW2 gives you a neural-network library that runs on NumPy, and HW3 gives you an NDArray backend with your own C++ and CUDA kernels, but neither connects them. You port your HW2 library onto your HW3 tree, fill in three TODOs in `build/starter.py` (the model on a device, a training epoch, eval-mode prediction), train HW2's MLP-ResNet recipe on MNIST with `NEEDLE_BACKEND=nd`, and run three experiments: your kernels against NumPy's, your matmul's GFLOP/s on aligned and ragged shapes, and the copies `compact()` makes in one training step. **Target:** test accuracy **≥ 96.7%** after at most 5 epochs, with predictions that agree with an eval-mode recomputation from your exported weights on ≥ 99.9% of test images, parameters stored as needle NDArrays on `cpu` or `cuda`, and your backend passing spot-checks against NumPy, all measured by `python weeks/h3/build/evaluate.py --hw3 ~/ml-assignments/dlsys-hw3` (calibrated with a float32 PyTorch replica of the recipe: 96.97–97.59% over 9 seeds; near-misses such as 1 epoch, 95.37%, or predicting in training mode fail). **Compute:** your laptop's CPU, an estimated few minutes per epoch; optionally a free Colab T4. $0. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (30 min):** the caching allocator. Delete your `CachingAllocator` methods, rewrite them from the docstring's rules, then run `pytest weeks/h3 -k allocator`.
- **Timed coding (20 min):** view or copy. Same drill with `view_strides`: `pytest weeks/h3 -k view_strides`.
- **System design (45 min):** your company has a new training accelerator (32 GiB per chip, a C++ runtime with allocate, copy, launch, streams and events). A customer wants to fine-tune a 1B-parameter decoder with standard PyTorch, changing only the device string. Design the integration: eager mode, memory management, kernels and fallbacks, `torch.compile`, testing. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline).
- Spend the last 25 min out loud, no notes: derive the loads of a tiled matmul and its arithmetic intensity, then count the 32-byte transactions for compacting a 64×64 float32 transpose, and check yourself against notes §4.2 and §5.2.

## 🆕 State of the art (December 2026)

- **PyTorch 2.15 cuBLAS workspaces**: cuBLAS and cuBLASLt workspaces are now allocated for each operation and freed after it, instead of being cached per handle and stream, because graphs captured separately on one stream could share a cached workspace and crash on replay. As a result `torch.cuda.memory_allocated()` no longer counts them, and `TORCH_CUBLAS_WORKSPACE_CACHE=1` restores the old caching. The allocator's bookkeeping (Exercise 8) is still changing. Source: https://github.com/pytorch/pytorch/releases/tag/v2.15.0 (verified 2026-12-08)
- **Peak-memory schedules you can trust**: Fomin, Koryabkin and Sheludko show that handing a better operator order back to TorchInductor is unreliable (the regenerated program misses its predicted peak in 22 of 54 CPU configurations), give an exact method that needs allocation independent of history, and explain why the GPU caching allocator breaks that condition. They save 10.0% on DeepLabV3 and up to 7.6% in compiled training. Source: https://arxiv.org/abs/2610.23328 (verified 2026-12-08)
- **BluTrain**: a training framework written from scratch in C++ and CUDA, with a typed tensor module and reverse-mode autograd, a caching allocator and an MLIR-based compiler; it reports 407K tokens/s against PyTorch's 395K for GPT-2 124M in FP32 on 8 RTX 6000 Ada GPUs, and up to 22% less memory. This week's needle, at production scale. Source: https://arxiv.org/abs/2606.24780 (verified 2026-12-08)
- **MLX 0.32 contiguity and stride fixes**: Apple's array framework now computes contiguity from the data a view actually occupies (0.32.0, July 2026), and 0.32.4 (October 2026) fixes single-element slices and column reductions on negative-stride views. The questions of notes §3, in a production library. Sources: https://github.com/ml-explore/mlx/releases/tag/v0.32.0 and https://github.com/ml-explore/mlx/releases/tag/v0.32.4 (verified 2026-12-08)
- **Apache TVM v0.27.0**: the compiler from this week's skim card is still released every few months; v0.27.0 (25 September 2026) adds a table-driven PTX dialect to its tensor-level IR for CUDA and shared-KV attention with configurable sliding windows to its graph level. Source: https://github.com/apache/tvm/releases/tag/v0.27.0 (verified 2026-12-08)

## 🔥 Stretch

These did not fit the 40 h, so they moved here:
- DLSys [Lecture 14 - Implementing Convolutions](https://www.youtube.com/watch?v=7kclgMIcMq0) (80 min) and its [notebook](https://github.com/dlsyscourse/public_notebooks/blob/5bdfa992c25189e2188042b85f9013748831ded2/convolution_implementation.ipynb): im2col on needle, after Exercise 7.
- **The fast CUDA matmul** for HW3 Part 9: shared-memory tiles of A and B loaded cooperatively, then a register tile per thread. Measure GFLOP/s at 1024³ on the T4 against your naive kernel and `torch.matmul`. H4 and H5 go much further.
- **DLSys HW4** (released 10/29/26; [repo](https://github.com/dlsyscourse/hw4)): convolutions, CNNs and sequence models on your backend. It is listed as 🔥 in H8 too.
- The full TVM paper: §4 (tensor expressions and schedule primitives) and §5 (automated optimization with the cost model).
- The two 🔥 internal talks above, and whichever of the 🏢 time-box and Edward Yang's post you skipped.
- The build's 🔥 list: a fast CUDA matmul, replaying your training step's allocations through Exercise 8, a register-blocked CPU matmul, and `Conv` on your backend.

## 🗓 Day by day

- **Mon (4.5 h):** Lecture 7 (1) · Lecture 8 (1) · notes §0–2 (0.5) · HW2 Q0–Q1 (1) · HW2 Q2 `Linear`, `ReLU`, `Sequential` (1)
- **Tue (4.5 h):** Lecture 9 (1.35) · HW2 Q2, the other eight modules (2.4) · Exercise 1 (0.3) · Exercise 5 (0.45)
- **Wed (4.5 h):** HW2 Q3 (1.25) · HW2 Q4 (1) · HW2 Q5 (1.35) · HW2 fixes and the full `pytest tests/hw2` (0.5) · notes §3 (0.25) · debug drill D2 (0.15)
- **Thu (4.5 h):** Lecture 11 (0.75) · Lecture 13 (0.85) and its notebook (0.3) · HW3 Part 1 (1.5) · Exercise 2 (0.45) · debug drill D1 (0.15) · notes §4 (0.25) · Best Practices §10.2.1 (0.25)
- **Fri (4.5 h):** HW3 Part 2 (1.5) · HW3 Part 3 (1) · Exercise 3 (0.6) · PyTorch paper with the guide (1.25) · notes §5 (0.15)
- **Sat (9 h):** HW3 Part 4 (1) · HW3 Part 5 (1.5) · Lecture 12 (0.75) · HW3 Parts 6–9 on Colab (3) · Exercise 4 (0.4) · Exercise 6 (0.35) · build: port HW2 onto HW3 and the TODOs (2)
- **Sun (8.5 h):** build run and `evaluate.py` (1) · build experiments and write-up (1) · notes §6–9 (0.35) · 🏢 time-box or Edward Yang's post (0.75) · TVM skim card (0.25) · Exercise 7 (0.4) · Exercise 8 (0.75) · code reading (2) · interview drills (2)

Total: 40 h.

## ✅ Gate (all required before Week H4)

- [ ] `python check.py weeks/h3` shows ✅
- [ ] DLSys HW2: `python3 -m pytest tests/hw2` passes in `~/ml-assignments/dlsys-hw2`. HW3: `python3 -m pytest -v -k "not cuda"` passes in `~/ml-assignments/dlsys-hw3`, and `python3 -m pytest -v -k cuda` passes on a Colab T4 (mugrade submission needs a CMU account; see 🎓)
- [ ] `python weeks/h3/build/evaluate.py --hw3 ~/ml-assignments/dlsys-hw3` prints `build target: PASS`, and your experiment log and write-up are in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. What are shape, strides and offset? Which operations are free views, and when can a reshape stay a view?
  2. A row slice `x[2:4]` has exactly the compact strides of its shape. Why does HW3's `is_compact` still say no, and what goes wrong if it says yes?
  3. How many elements does a tiled matmul load, what is its arithmetic intensity, and why does training the MNIST MLP never use HW3's tiled path?
  4. Why does Adam divide its moments by $1-\beta^t$, and why must BatchNorm use running statistics in eval mode?
  5. What is coalescing, and how many 32-byte transactions do the reads and the writes take when you compact the transpose of a 64×64 float32 matrix?
  6. Why does PyTorch need a caching allocator, what is the difference between `memory_allocated` and `memory_reserved`, and how can you run out of memory while memory is free?

## 🆘 Stuck?

- **`ModuleNotFoundError: mugrade` or `requests`:** install both into the homework venv (see 🎓). The test files import `mugrade` at the top, and installing it with `--no-deps` does not bring `requests`.
- **`ImportError: cannot import name 'ndarray_backend_cpu'` ("partially initialized module") as soon as any HW3 test starts, even Part 1:** `ndarray.py` imports the compiled CPU module at the top, so nothing in needle imports before the first `make`. Run `make` once right after cloning (the stub `.cc` compiles), then test.
- **`make` fails with "Could not find pybind11", or CMake does not know `pybind11_extension`:** activate the venv, `pip install pybind11`, and check that `python3 -m pybind11 --cmakedir` prints a path. `cmake: command not found` means CMake is missing (`brew install cmake`).
- **`import needle` fails with `Symbol not found` or a Python version mismatch after `make`:** CMake built the extension for another Python (it asks `python3-config`, which a venv doesn't have). Run `make` once, then `cd build && cmake -DPython_EXECUTABLE="$(which python3)" .. && cd .. && make`. CMake remembers the setting for later `make` calls.
- **`AttributeError: module 'needle.backend_ndarray.ndarray_backend_cpu' has no attribute ...`:** uncomment that function's `m.def(...)` line at the bottom of the `.cc` (or `.cu`) file and rerun `make`.
- **Your C++ fix doesn't change the test result:** you didn't rerun `make`. Changes to `ndarray.py` need no rebuild; changes to `.cc` and `.cu` files do.
- **Element-wise results are right on whole arrays but wrong on slices:** a kernel ignores `offset`, or something treats a slice as compact. That is debug drill D1; compare your `is_compact` with notes §3.3.
- **No CUDA tests run on Colab:** the runtime is still CPU, or `build/` came from the CPU machine. Switch to a T4, then `make clean && make`, and look for `Found cuda, building cuda backend`.
- **Build: a device error, or `evaluate.py` says parameters live on `cpu_numpy`:** pass `device=` to every `init` call, to every `Tensor` you build from NumPy and to `init.one_hot` in `SoftmaxLoss` (BUILD.md, "Port HW2 onto HW3").
- **Build: `predictions.npy` agrees with the recomputation on only about 98.7%:** `predict` ran in training mode. Call `model.eval()`, and check that it reaches every nested module (debug drill D2).
