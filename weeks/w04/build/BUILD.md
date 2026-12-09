# Week 4 build: your own autograd engine trains an MNIST MLP

**Time:** 9 h (Sat 4.5 h, Sun 4.5 h) · **Compute:** CPU only, about 20 s for a full run on a laptop · **Cost:** $0

## Goal and why it matters

PyTorch's `loss.backward()` is the line of code you will run more than any other this year, and this build takes the magic out of it. You write a small tensor autograd engine in NumPy: a `Tensor` that records every operation, a topological sort that runs the chain rule in the right order, vector-Jacobian products for matmul, broadcasting, reductions and the activations, and a fused softmax cross-entropy. Then you put a 784 → 512 → 256 → 10 MLP, He initialization and SGD with momentum on top, and train it on MNIST to at least 98% test accuracy. Nothing in the training path comes from a deep-learning library.

The engine is micrograd with arrays in place of scalars, which is why it is fast. On an M3 Pro, the reference engine takes 2.2 to 2.3 ms per training step. The same model in PyTorch on the same CPU, both limited to two threads, takes 3.5 ms: the two are in the same range, because both spend nearly all their time in matrix products from the same BLAS (Apple Accelerate in this environment), and the ranking can flip with the thread count. The experiments then make the initialization theory from the notes (§7) and the papers (Glorot 2010, He 2015) something you have measured layer by layer, rather than a formula you remember.

## Setup

```bash
cd ~/ml-learning
python weeks/w04/build/starter.py download     # MNIST, about 11 MB, into weeks/w04/build/out/mnist (gitignored)
python weeks/w04/build/starter.py gradcheck    # your engine against central differences
python weeks/w04/build/starter.py all          # gradcheck, train, ablate: writes out/mlp.npz and out/log.json
python weeks/w04/build/evaluate.py             # PASS/FAIL against the target
```

`download` fetches the four MNIST files from the PyTorch team's S3 mirror (or Google's CVDF mirror if that fails) and checks each file's MD5. The data loading, the normalization (`(pixel / 255 − 0.1307) / 0.3081`), the 55,000 / 5,000 train/validation split, the training loop with its cosine schedule, the gradient check, the ablation and the saving code are all done for you. You write the engine and the optimizer. Every function you must write raises `NotImplementedError` until you do. Rules: NumPy and the standard library only. `evaluate.py` rejects a `starter.py` that imports torch, JAX, TensorFlow or `autograd`.

## Deliverables

1. **`starter.py` with every TODO done** (about 120 lines of your code):
   - `unbroadcast(grad, shape)`: sum a gradient back down to an input's shape (notes §4.2)
   - `Tensor.__mul__`, `Tensor.__matmul__`, `Tensor.relu`, `Tensor.tanh`, `Tensor.sum`: each builds its output and a `_backward` closure that adds its vector-Jacobian product into the parents' `.grad`. `__add__` is written for you as the pattern to copy. `__neg__`, `__sub__`, `mean` and the reflected operators are built from these.
   - `Tensor.backward`: an iterative topological sort (no recursion), then the reverse sweep (notes §3)
   - `cross_entropy(logits, targets)`: one fused node, stable for any logits, gradient (softmax − onehot) / N (notes §5.2; Exercise 3 without the options)
   - `init_weight`: `he`, `pytorch_default` and `std=<s>` in the (n_in, n_out) layout (Exercise 6)
   - `SGD.step`: momentum 0.9 and L2 weight decay on the weight matrices, updating the arrays in place
2. **The outputs in `weeks/w04/build/out/`:** `mlp.npz` (the arrays `W0, b0, W1, b1, W2, b2`, with each `W` of shape (n_in, n_out)) and `log.json` (written by `starter.py all`).
3. **A write-up** in your journal, about one page: the results, the ablation table with your predictions next to the measurements, and your answers to the questions under "Experiments".

## Target and how it is measured

`python weeks/w04/build/evaluate.py` checks four things and prints one PASS/FAIL line for each:

| Check | Target |
|---|---|
| **Engine:** your `Tensor` against PyTorch autograd in float64 on 7 graphs (broadcast add and multiply, a reused node, matmul + tanh + mean, relu + sum over an axis, the reflected operators, a shared subgraph, an MLP with your `cross_entropy`) | max relative error ≤ 1e-6 on every graph; no deep-learning imports |
| **Log:** `log.json` | gradient check against central differences ≤ 1e-6; the training history; the four-way init ablation |
| **Model:** `mlp.npz` | a 784 → … → 10 MLP in the (n_in, n_out) layout, all values finite |
| **Accuracy:** `evaluate.py` runs your weights itself, in NumPy float64, on the 10,000 MNIST test images | **≥ 0.98** |

The relative error is the CS231n one, |a − b| / max(1e-8, |a| + |b|), taken elementwise. The script ends with `build target: PASS` or `FAIL` and exits with 0 or 1. Use `--out DIR`, `--data DIR` or `--starter PATH` if you keep things elsewhere.

**How the target was set.** The spec for this week asks for at least 97% on MNIST. One epoch of the reference already reaches 97.1% on the test set, so 97% would not tell a working training run from a broken one, and the target is raised to 98%. The number comes from running the reference solution on an M3 Pro laptop (Python 3.12, NumPy 2.5.5): 12 epochs at batch 128 and peak learning rate 0.05 with a cosine schedule and weight decay 5e-4 took 12 s and reached 98.84% validation and **98.48% test** accuracy. The engine's 7 graphs agree with PyTorch to between 0 and 8.5e-9, and the central-difference check gives 5.7e-8, so 1e-6 leaves room for honest float64 rounding. Near misses fail: the same model after 1 epoch scores 97.11%; an `unbroadcast` that forgets the size-1 axes fails the broadcast graph on shape; and a `_accumulate` that overwrites instead of adding fails the reuse, reflected-operator and shared-subgraph graphs with relative errors of 0.6 to 1.0.

## Experiments (in `log.json`; answer in the write-up)

1. **Gradient check.** `gradcheck()` perturbs every weight of a small float64 MLP by ±1e-6 and compares central differences with your engine on a loss that reuses a node (`CE(h, y) + mean(tanh(h) * h)`). Why must this run in float64? Repeat it in float32 (change the dtype) and report what happens to the error and why (notes §9).
2. **Init ablation.** `starter.py ablate` builds a 10-layer ReLU MLP (784 → 256 × 9 → 10) four ways and logs the standard deviation of every layer's pre-activation on 512 training images at initialization, then trains each for one epoch (learning rate 0.02). **Before you run it**, predict with notes §7 the ratio between consecutive layers' standard deviations for each init, and the first layer's value. (The normalized inputs have E[x²] ≈ 1.) Then compare with the measurement. The reference run gave:

   | Init | Layer 1 std | Layer 10 (logit) std | Val accuracy after 1 epoch |
   |---|---|---|---|
   | `he`: N(0, 2/n_in) | 1.38 | 2.39 | 0.968 |
   | `pytorch_default`: U(±1/√n_in) | 0.549 | 2.05e-4 | 0.106 |
   | `std=0.01` | 0.273 | 1.44e-9 | 0.106 |
   | `std=1.0` | 27.3 | 1.44e11 | 0.098 (the loss is nan) |

   Explain each row with Var[y_l] = n_l Var[w_l] E[x_l²]: the ratios should come out near 1, 1/√6, √(256 × 10⁻⁴ / 2) and √128. Why does `pytorch_default`, which trains PyTorch's own `nn.Linear` models every day, fail here? (Notes §7.5, and the code reading.)
3. **Speed.** `log.json` records milliseconds per step and the achieved GFLOP/s, counting about 6 FLOPs per parameter per example (2 for the forward pass, 4 for the backward; notes §6.3). Write the same model in 15 lines of PyTorch in a separate file, not in `starter.py`, and time one epoch. Which is faster, by how much, and why is the gap so small at this size? Then switch your engine to float64: what does that cost, and why?
4. **Learning curve.** Plot or tabulate validation accuracy per epoch from `log.json`. At what epoch does it pass 98%? What does the cosine schedule do in the last epochs?

## Grading rubric (100 points)

| Area | Points | Full marks when |
|---|---|---|
| Correctness | 40 | all 7 engine graphs and the central-difference check pass; `backward` is iterative; `unbroadcast` handles both prepended and stretched axes; `cross_entropy` is stable |
| Target met | 20 | `evaluate.py` prints `build target: PASS` |
| Experiment log | 20 | all four experiments, with numbers rather than adjectives, and the ablation predictions written down **before** the measurements |
| Write-up | 20 | every question in "Experiments" answered with a derivation or a measurement |

## 🔥 Stretch goals

- **Adam.** Add an `Adam` class (Kingma & Ba 2015, Algorithm 1, with bias correction; CS231n A1 Q5 asks for the same update) and compare its learning curve with SGD plus momentum.
- **Checkpointing in the engine.** Use your Exercise 8 idea: a `checkpoint(fn, x)` that runs `fn` without recording the graph and re-runs it during backward. Measure the peak memory of a 32-layer MLP with `tracemalloc`, with and without it.
- **Fashion-MNIST.** Point `download_mnist` at the [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) files (same format, new MD5s) and compare your test accuracy with the benchmarks that repo's README links to.
- **More ops.** Add `exp`, `log`, `__truediv__`, `reshape` and indexing with their VJPs, and extend `evaluate.py`'s graphs in a copy to test them.
