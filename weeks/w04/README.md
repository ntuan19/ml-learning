# Week 4 · Backprop from scratch

> **Phase 1: Foundations** · ~40 h · [← Week 3](../w03/README.md) · [Week 5 →](../w05/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w04`

> 💡 **Big idea:** Backpropagation is the chain rule run backwards over a recorded graph. Each operation knows only its own local derivative, and the engine passes "how much does the loss care about you?" from the output back to every weight, adding up the messages wherever a value was used twice. The second half of the story is scale: a deep network multiplies its signal by the same factor at every layer, so the weights must start at exactly the size that keeps that factor at 1. Think of a line of people whispering a message: the rule for passing it on matters less than making sure nobody halves the volume.

🎯 **By Sunday you can:**
1. Write a scalar autograd engine from a blank file in 30 minutes, with an iterative topological sort and gradient accumulation, that matches PyTorch on any expression and survives a 10,000-deep graph (`pytest weeks/w04 -k value`).
2. Derive the backward pass of softmax, of cross-entropy with label smoothing and padding, of an embedding lookup and of broadcasting on a blank page, and confirm each against PyTorch to 1e-12.
3. Derive Glorot's $2/(n_{in}+n_{out})$ and He's $2/n$ from the variance of one layer, and predict, before measuring, the per-layer shrink factor of any initialization: for example $1/\sqrt6$ in std for PyTorch's `nn.Linear` default under ReLU.
4. Train a 784 → 512 → 256 → 10 MLP to **≥ 98% MNIST test accuracy** with your own NumPy tensor engine, verified by `evaluate.py`.
5. Complete CS231n Assignment 1 (2026), all five parts, passing every in-notebook gradient check and accuracy threshold.
6. Cut a 32-layer network's peak backprop memory by more than half with activation checkpointing, and explain why the best segment length is about $\sqrt{L/2}$.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the optional 🏢 time-box or its free alternative) | 6 |
| 📖 Reading + 📄 papers + 📝 notes | 4 |
| 🎓 Assignment + 🛠 Build (CS231n A1 13 h, build 9 h) | 22 |
| 🧪 Exercises + debug drills | 4 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

This is an assignment-heavy week: CS231n A1 is the full assignment, and the build is a real engine. To fit 40 h, CS231n Lectures 1–2, the first half of *makemore* Part 1 and 3Blue1Brown's neural-network videos are in 🔥 Stretch. You covered kNN and linear classifiers in Weeks 2–3, and CS231n's [linear classification notes](https://cs231n.github.io/linear-classify/) stand in for Lecture 2 if you need a refresher.

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [Karpathy, *The spelled-out intro to neural networks and backpropagation: building micrograd*](https://www.youtube.com/watch?v=VMj-3S1tku0) 🆓 ([Zero to Hero](https://karpathy.ai/zero-to-hero.html)) | The whole video (2 h 26 min), coding along in a scratch file. Stop after the topological sort and write it again without recursion (notes §3) | 2.5 h |
| ⭐ | [Stanford CS231n, Spring 2025](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16) 🆓: [Lecture 4, *Neural Networks and Backpropagation*](https://www.youtube.com/watch?v=25zD5qJHYsk) | The backprop lecture that A1 Q3–Q5 build on (1 h 17 min). The 2026 recordings are on Canvas for enrolled students only; the public 2025 lecture covers the same topic | 1.25 h |
| | CS231n Spring 2025 [Lecture 3, *Regularization and Optimization*](https://www.youtube.com/watch?v=dyNGd06MWn4) 🆓 | Regularization and the optimizers (1 h 9 min): A1 Q5 asks you to implement SGD with momentum, RMSProp and Adam | 1.25 h |
| | Karpathy, [*makemore* Part 1, from 1:02:57 to the end](https://www.youtube.com/watch?v=PaCmpygFfXo&t=3777s) 🆓 | "PART 2: the neural network approach" (about 55 min of the 1 h 57 min video): a bigram model trained by gradient descent, and at 1:47:49 why a one-hot input times a weight matrix just selects a row. That is Exercise 4's embedding backward | 1 h |

## 🎓 University assignment

**Stanford CS231n Assignment 1 (Spring 2026), all five questions** this week. [Handout](https://cs231n.github.io/assignments2026/assignment1/) · [Starter code (zip)](https://cs231n.github.io/assignments/2026/assignment1.zip)

```bash
mkdir -p ~/ml-assignments && cd ~/ml-assignments
curl -LO https://cs231n.github.io/assignments/2026/assignment1.zip
unzip assignment1.zip && mv assignment1 cs231n-a1 && rm assignment1.zip
# The course's route is Colab: upload cs231n-a1 to Google Drive as cs231n/assignments/assignment1/,
# open knn.ipynb, and run the first cell. It mounts Drive and downloads CIFAR-10 (about 170 MB).
# Local alternative, in a separate environment (then skip each notebook's first cell,
# which imports google.colab and mounts Drive):
cd cs231n-a1 && python3 -m venv .venv && .venv/bin/pip install numpy scipy matplotlib imageio future six jupyterlab
(cd cs231n/datasets && curl -LO https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz && tar -xzf cifar-10-python.tar.gz \
  && rm cifar-10-python.tar.gz && curl -LO http://cs231n.stanford.edu/imagenet_val_25.npz)
.venv/bin/jupyter lab      # gate: every notebook's checks below pass, run top to bottom
```

A1 has no pytest suite. Its gates are the checks inside each notebook: relative errors between your analytic gradients and numerical ones (each cell says what to expect, typically 1e-7 or smaller) and these accuracy thresholds.

| Part | Notebook | You write | Gate | Time |
|---|---|---|---|---|
| Q1 | `knn.ipynb` | k-nearest neighbors with 2, 1 and 0 loops, cross-validation for k | test accuracy above 28% | 2 h (setup included) |
| Q2 | `softmax.ipynb` | softmax loss and gradient, naive and vectorized; SGD; a learning-rate and regularization sweep | about 0.365 validation accuracy (> 0.36) | 2.5 h |
| Q3 | `two_layer_net.ipynb` | affine and ReLU forward and backward, `softmax_loss`, `TwoLayerNet`, and training with `Solver` | above 48% on validation and test | 3.5 h |
| Q4 | `features.ipynb` | your classifiers on color-histogram and HOG features | above 0.42 validation for softmax; over 55% test for the two-layer net (the staff's best is about 60%) | 1.5 h |
| Q5 | `FullyConnectedNets.ipynb` | a fully connected net of any depth; SGD with momentum, RMSProp and Adam | at least 50% on validation and test | 3.5 h |

Q3–Q5 are this week's notes in CS231n's code layout: `affine_backward` is notes §6.1, `softmax_loss` is §5.2 without the options, and the multi-layer net's `weight_scale` sweep is §7. If you take the course for credit, Gradescope submission (`collectSubmission.sh`) is for enrolled students only. **Honor code:** the course's policy notes that solutions from past offerings circulate online and expects all submitted work to be your own, and it calls using generative AI to substantially complete sections of an assignment an honor-code violation. Write the code yourself, and keep your repository private so it doesn't become one of those posted solutions.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 1.25 h |
| ⭐ | [*Understanding Deep Learning*](https://github.com/udlbook/udlbook/releases/download/v5.0.3/UnderstandingDeepLearning_02_09_26_C.pdf) (Prince, v5.0.3) 🆓 | Ch. 7 *Gradients and initialization*: §7.1 Problem definitions, §7.2 Computing derivatives, §7.3 Toy example, §7.4 Backpropagation algorithm, §7.5 Parameter initialization (pp. 96–111). The [Chap07 notebooks](https://github.com/udlbook/udlbook/tree/main/Notebooks/Chap07) are 🔥 | 0.75 h |
| | CS231n notes, [*Backpropagation, Intuitions*](https://cs231n.github.io/optimization-2/) 🆓 | All: gates as circuits, "gradients add up at forks", staged computation. Keep the [derivatives](https://cs231n.stanford.edu/handouts/derivatives.pdf) and [linear backprop](https://cs231n.stanford.edu/handouts/linear-backprop.pdf) handouts open for A1 | 0.25 h |
| ⭐ | Glorot & Bengio 2010 with the [paper guide](../../papers/glorot-init.md) | see 📄 | 0.75 h |
| ⭐ | He et al. 2015 §2.2 with the [paper guide](../../papers/he-init.md) | see 📄 | 0.75 h |
| | Rumelhart, Hinton & Williams 1986 | the skim card below | 0.25 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Glorot and Bengio, *Understanding the difficulty of training deep feedforward neural networks* (AISTATS 2010) | deep | [papers/glorot-init.md](../../papers/glorot-init.md) | `exercises.py` #6, #7 |
| He, Zhang, Ren and Sun, *Delving Deep into Rectifiers* (ICCV 2015) | deep | [papers/he-init.md](../../papers/he-init.md) | `exercises.py` #6, #7 |

**Skim card: Rumelhart, Hinton and Williams, *Learning representations by back-propagating errors* (Nature 323:533–536, 1986).** **What:** the four-page letter that made backpropagation the standard way to train networks with hidden units. **Why:** every line of notes §6 is here, written for sigmoid units and squared error, 40 years before your engine. **Key result:** hidden units learn useful features nobody designed, such as the two-unit mirror-symmetry detector of Fig. 1 and the family-tree "receptive fields" of Fig. 4. **Look at:** eqs. (4)–(7), the backward pass in four lines, and eq. (9), momentum. Also the sentence "To break symmetry we start with small random weights." [Nature](https://www.nature.com/articles/323533a0) · [free scan](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf)
- Q1: Eq. (7) is $\partial E/\partial y_i = \sum_j \partial E/\partial x_j \cdot w_{ji}$. Which fact from notes §1 is that sum, and what would an engine that writes `=` instead of `+=` compute here?
- Q2: Eq. (9) is $\Delta w(t) = -\varepsilon\,\partial E/\partial w(t) + \alpha\,\Delta w(t-1)$. Map it onto A1's `sgd_momentum` (`v = mu * v - lr * dw; w += v`). Why can't the weights start equal?

<details><summary>Skim-card answers</summary>

1. It is eq. (1.1): unit $i$ feeds every unit $j$ in the next layer, so its adjoint is the sum of one message per consumer. With `=`, $\partial E/\partial y_i$ would hold only the last consumer's term, the first layer's gradients would be wrong, and the last layer's would still be right: debug drill D1.
2. $\Delta w$ is the velocity $v$, $\varepsilon$ is the learning rate and $\alpha$ is $\mu$; then $w \leftarrow w + v$. If all weights start equal, every hidden unit computes the same output and receives the same gradient (the error reaches each one in proportion to its outgoing weights), so they stay identical forever. Random initial weights break the symmetry.

</details>

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [Broadcast: *Artificial Neural Networks*](https://broadcast.amazon.com/videos/682948) 🏢 | An introductory lecture: perceptrons, deep networks, the chain rule and the backward pass, a $2/n$ weight variance and vanishing gradients. It is below this week's level, so take it only as a first pass if backprop is new to you. The page shows no length; its transcript suggests about 2 h | optional 1 h time-box, in place of the *makemore* row (the free alternative of the same length) |

No Amazon-internal reading-group recording of Glorot or He could be verified (searched 2026-12-08). The MLU catalog has no deep-learning-fundamentals course beyond the Week 1 MATH material.

## 🔍 Code reading

**[pytorch/torch/nn/init.py](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/nn/init.py#L173-L245)** at v2.15.0 (commit `31a77fc`, the version you have installed): `calculate_gain` (L173–245), [`_calculate_fan_in_and_fan_out`](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/nn/init.py#L458-L476), [`xavier_uniform_`](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/nn/init.py#L479-L509), [`kaiming_uniform_`](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/nn/init.py#L554-L616), and [`nn.Linear.reset_parameters`](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/nn/modules/linear.py#L117-L128). This is where the two papers became the defaults that train most networks, and where one famous default quietly isn't He's. Answer before checking [notes.md](notes.md#code-reading-answers):
1. `calculate_gain("tanh")` returns `5.0 / 3`. Compute what variance a deep tanh network initialized with this gain settles to, and what it does to gradients. (Iterate $q \leftarrow g^2\,\mathbb{E}[\tanh(\sqrt q\,z)^2]$ numerically.)
2. Why does `kaiming_uniform_` compute a std and then multiply it by $\sqrt3$ (L614)?
3. What does `_calculate_fan_in_and_fan_out` return for a conv weight of shape `(64, 32, 3, 3)`, and which He symbols are those?
4. Show that `kaiming_uniform_(self.weight, a=math.sqrt(5))` in `nn.Linear` is $U(\pm1/\sqrt{n_{in}})$. What is its variance relative to He's, and where does the linked issue say the rule comes from?
5. The Note at L589–595 warns about layouts. What goes wrong if you call `kaiming_normal_` on a 784 × 256 array that you use as `x @ w`, by how much, and what is the fix?

## 🧪 Exercises

Run: `pytest weeks/w04 -q` (tests) · `python check.py weeks/w04` (gate). 52 tests, a few seconds on a laptop. CS231n A1 covers the affine, ReLU and softmax layers, so these exercises cover what it doesn't: modern activations and losses, paper equations, and the failure modes.

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `gelu` | `exercises.py` | GELU and its derivative, exact and tanh forms, finite at ±1e4; matches `F.gelu` (notes §4.1) |
| 2 | `softmax_backward` | `exercises.py` | The softmax VJP $s\odot(\bar s - \langle\bar s, s\rangle)$ without the Jacobian; a memory test rejects the $k\times k$ matrix (§5.1) |
| 3 | `cross_entropy` | `exercises.py` | Cross-entropy with `ignore_index` and label smoothing over (batch, seq, vocab), forward and backward; matches `F.cross_entropy` (§5.2) |
| 4 | `embedding_backward` | `exercises.py` | Scatter-add for repeated ids and `padding_idx`; the `dW[ids] += g` trap (§4.4) |
| 5 | `Value` | `exercises.py` | A micrograd engine made robust: iterative topological sort, a 10,000-deep graph, shared nodes, reflected operators, accumulation across calls (§1, §3) |
| 6 | `fan_in_fan_out`, `init_weights` | `exercises.py` | Fans for linear and conv weights; Glorot eqs. 12 and 16, He eqs. 10, 14 and 15, LeCun, and PyTorch's default (§7) |
| 7 | `signal_propagation` | `exercises.py` | Forward and backward variance through a deep MLP: He keeps it flat, LeCun halves it per ReLU layer (§6, §7) |
| 8 | `checkpointed_backward` | `exercises.py` | Activation checkpointing; a `tracemalloc` test requires under half the peak memory of plain backprop (Chen et al. 2016, §8) |
| D1 | 🐛 Last two layers' gradients match PyTorch, the first layer's don't, and the loss falls too slowly | `debug_autograd.py` | find and fix the silent bug |
| D2 | 🐛 A deep ReLU MLP sits at loss ln 4 at any learning rate, while the gradient check passes | `debug_deep_init.py` | find and fix the silent bug |

## 🛠 Build: your own autograd engine trains an MNIST MLP

Write a NumPy `Tensor` with VJPs for add, multiply, matmul, ReLU, tanh, sum and mean, a correct `unbroadcast`, an iterative `backward()` and a fused cross-entropy. Then put He initialization, SGD with momentum and a 784 → 512 → 256 → 10 MLP on top. Log a gradient check, a four-way initialization ablation on a 10-layer net (with your predictions written down first), and a speed comparison with PyTorch. **Target:** your engine matches PyTorch autograd to ≤ 1e-6 relative error on 7 graphs, and the trained MLP reaches **≥ 98% MNIST test accuracy**, measured by `python weeks/w04/build/evaluate.py`. **Compute:** CPU only, about 20 s per full run, $0. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (30 min):** autograd from a blank class. Delete your `Value`, rewrite it with `+ - * / **`, `exp`, `log`, `tanh`, `relu` and an iterative `backward()`, then run `pytest weeks/w04 -k value`.
- **Timed coding (15 min):** cross-entropy forward and backward with `ignore_index` and label smoothing. Same drill: `pytest weeks/w04 -k cross_entropy`.
- **Whiteboard (45 min, out loud, no notes):** derive $\partial\ell/\partial z = p - q$ with label smoothing; derive He's $2/n$ from $\text{Var}[y] = n\text{Var}[w]\mathbb{E}[x^2]$ and say what PyTorch's `nn.Linear` default does to a 10-layer ReLU net; derive the $\sqrt{L}$ checkpointing rule and its compute cost. Then explain to an imaginary interviewer why your D1 fix is one character, and how you found it from the symptom. Spend the last 15 min checking yourself against [notes.md](notes.md).
- System design starts in Week 6.

## 🆕 State of the art (December 2026)

- **PyTorch 2.14–2.15 autograd changes**: 2.14 redefined subgradients at `clamp`, `min` and `max` boundaries (gradient 0 at a fixed scalar bound, split 0.5/0.5 at a tie with a tensor bound). 2.15 adds `ctx.input_grad_buffers`, so a custom `autograd.Function` can accumulate an input's gradient in place in the engine's own buffer, and `torch.autograd.graph.queue_callback`; its `torch.utils.checkpoint` docs now point to the `torch_remat` package. These are exactly this week's mechanics: subgradient conventions, accumulation and rematerialization. Source: https://github.com/pytorch/pytorch/releases/tag/v2.15.0 and https://github.com/pytorch/pytorch/releases/tag/v2.14.0 (verified 2026-12-08)
- **`torch.nn.functional.linear_cross_entropy`**: the LM head and the loss in one call. Its chunked path never materializes the tokens × vocabulary logits and computes the gradient inside the forward pass, which is Exercise 3's $(p - q)/N$ one chunk at a time. It arrived in 2.13 (with `nn.LinearCrossEntropyLoss` and bias support); 2.14 added probability targets on the chunked path, and 2.15 soft labels with `reduction="none"`. Source: https://github.com/pytorch/pytorch/releases/tag/v2.13.0, https://github.com/pytorch/pytorch/releases/tag/v2.14.0 and https://github.com/pytorch/pytorch/releases/tag/v2.15.0 (verified 2026-12-08)
- **Approximate activation checkpointing**: Ahmed and Oyallon recompute only part of each layer's activations with an unbiased estimator. On Llama-488M, recomputing two thirds of the components costs 1.2–2.5% in perplexity in exchange for the memory saved: a third point on Exercise 8's memory-compute curve. Source: https://arxiv.org/abs/2611.09614 (verified 2026-12-08)
- **BitSparse**: lossless compression of the activations that ReLU and ReLU² layers save for backward, exploiting their sparsity. It cuts per-token activation memory by 31% on Modded-NanoGPT and 30% on Nemotron-H at ≤ 1% overhead. Source: https://arxiv.org/abs/2610.22256 (verified 2026-12-08)
- **Complete Scion**: extends depth-wise hyperparameter transfer (CompleteP's $1/L$ residual scaling) to constrained spectral optimizers, so one learning rate works across depths. This is the modern form of He's question, which factor per layer and how it compounds with depth. Source: https://arxiv.org/abs/2611.15291 (verified 2026-12-08)

## 🔥 Stretch

- CS231n Spring 2025 [Lecture 1](https://www.youtube.com/watch?v=2fq9wYslV0A) (1 h 3 min) and [Lecture 2](https://www.youtube.com/watch?v=pdqofxJeBN8) (1 h 7 min), and the first half of [*makemore* Part 1](https://www.youtube.com/watch?v=PaCmpygFfXo) (the counting bigram model, to 1:02:57).
- 3Blue1Brown, [*Neural networks*](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi), chapters 1–4 (about 1 h 2 min): the visual version of notes §1 and §6.
- UDL's [Chap07 notebooks](https://github.com/udlbook/udlbook/tree/main/Notebooks/Chap07): 7.1 *Backpropagation in Toy Model*, 7.2 *Backpropagation*, 7.3 *Initialization*.
- [MLU-Explain: *Neural Networks*](https://mlu-explain.github.io/neural-networks/) 🆓, an interactive article from Amazon's Machine Learning University.
- Baydin, Pearlmutter, Radul and Siskind, [*Automatic differentiation in machine learning: a survey*](https://arxiv.org/abs/1502.05767) (JMLR 2018): forward mode, reverse mode and dual numbers, with the history.
- Add forward mode to your `Value` with dual numbers, and check that one forward pass per input reproduces the reverse-mode gradient.
- Extend the build: Adam, Fashion-MNIST, or checkpointing inside the engine (see BUILD.md).

## 🗓 Day by day

- **Mon (4.5 h):** micrograd video, first half, to about 1:15:00 (1.25) · notes §0–3 (0.5) · Exercise 5 `Value` (0.75) · A1 setup and Q1 kNN (2)
- **Tue (4.5 h):** micrograd video, second half (1.25) · CS231n Lecture 4 (1.25) · notes §4–5 (0.25) · Exercises 1–4 (1.25) · CS231n backprop notes (0.25) · Rumelhart skim card (0.25)
- **Wed (4.5 h):** A1 Q2 softmax (2.5) · *makemore* Part 1 from 1:02:57, or the 🏢 time-box (1) · UDL §7.1–7.5 (0.75) · notes §6–7 (0.25)
- **Thu (4.5 h):** Glorot paper with the guide (0.75) · He §2.2 with the guide (0.75) · Exercises 6–7 (1) · A1 Q3, part 1: layers and `TwoLayerNet` (2)
- **Fri (4.5 h):** CS231n Lecture 3 (1.25) · A1 Q3, part 2: `Solver` and tuning (1.5) · notes §8–11 (0.25) · Exercise 8 (0.5) · debug drills D1 and D2 (0.5) · A1 Q4, start (0.5)
- **Sat (9 h):** A1 Q4, finish (1) · A1 Q5 (3.5) · Build part 1: `unbroadcast`, the `Tensor` ops, `backward`, `cross_entropy`, passing the engine checks (3.5) · Build part 2: `init_weight`, `SGD.step`, the first training run (1)
- **Sun (8.5 h):** Build part 2, finish (1) · Build part 3: the experiments (2) · Build part 4: `evaluate.py` PASS and the write-up (1.5) · code reading (2) · interview drills (2)

Total: 40 h.

## ✅ Gate (all required before Week 5)

- [ ] `python check.py weeks/w04` shows ✅
- [ ] CS231n A1: every gradient check in the five notebooks shows the expected small relative error, and every accuracy threshold in the 🎓 table is met
- [ ] `python weeks/w04/build/evaluate.py` prints `build target: PASS`, and your experiment log and write-up are in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Derive the gradient of mean cross-entropy with label smoothing $\varepsilon$ with respect to the logits. What changes with `ignore_index`?
  2. Why must a reverse-mode engine visit nodes in reverse topological order, and why `+=`? Use $L = a\cdot a$.
  3. Derive He's $\text{Var}[w] = 2/n$ for ReLU. What does debug drill D2's `std = 2 / fan_in` do to the signal in its 32 → 128 × 6 → 4 network?
  4. What is the variance of PyTorch's default `nn.Linear` initialization relative to He's, and what does that do to a 10-layer plain ReLU MLP?
  5. What do $\sqrt L$ activation checkpointing's memory and compute cost, and why that segment length?
  6. Why is the gradient of a scalar loss about as cheap as one or two forward passes in reverse mode, when forward mode would need one pass per parameter?

## 🆘 Stuck?

- **`RecursionError` in `backward()`:** your topological sort recurses. Use an explicit stack of `(node, parents_done)` pairs (notes §3).
- **Gradients right on small tests, wrong on bigger ones:** a value used twice is losing a contribution. Grep your VJPs for `.grad =`; every one should be `+=` (or `_accumulate`). Then check the visiting order on the shared-node test (`pytest weeks/w04 -k topological`).
- **Shape error in a bias gradient:** you forgot to unbroadcast. Sum over the prepended axes, then over the stretched size-1 axes with `keepdims=True` (notes §4.2).
- **Loss stuck at ln 10 (2.3026) on MNIST, or ln 4 in D2:** the logits are near zero, so the signal died on the way up. Print each layer's pre-activation std at initialization: it should stay near 1. Check std against variance in your init, and the fan's axis.
- **Loss `nan`:** an unshifted softmax (subtract the row max) or a too-large init. `np.errstate(over="raise")` finds the first overflow.
- **`embedding_backward` fails only on repeated ids:** `dW[ids] += g` is buffered. Use `np.add.at`.
- **Exercise 8's memory test fails but the gradients are right:** something keeps every recomputed segment alive (a list you append to, or the forward pass storing every activation). Only the checkpoints and one segment may exist at a time.
- **The gradient check is off by about 1e-3:** you are in float32, or the step size is too small or too large. Use float64 and $h \approx 10^{-5}$ to $10^{-6}$ (notes §9).
- **A1 locally can't find the data:** run the dataset download from inside `cs231n/datasets`, or use Colab as the course does.
- **`evaluate.py` says your engine imports torch:** keep any PyTorch comparison in a separate file. `starter.py` must be NumPy only.
