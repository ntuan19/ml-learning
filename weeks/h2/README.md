# Week H2 · DL Systems I: the needle autograd framework

> **Hardware track** · ~40 h · [← Week H1](../h1/README.md) · [Week H3 →](../h3/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/h2`

> 💡 **Big idea:** A deep learning framework is a machine for applying the chain rule to programs. Every op knows its own small derivative, the framework records how ops were wired together, and one backward sweep turns those local slopes into the gradient of the whole program, at a cost of a few forward passes. This week you build that machine (CMU's *needle*) and then push it further: if the backward pass is itself built from differentiable ops, the same machine computes Hessian-vector products, JVPs and curvature. Think of a river map where each junction knows how its inflows split: walk upstream once from the sea and you know how much every spring contributes.

🎯 **By Sunday you can:**
1. Pass all of DLSys HW0 (softmax regression and a two-layer net, in NumPy and C++) and HW1 (needle's ops, VJPs, topological sort, reverse-mode AD and the MNIST network) with the courses' own local tests.
2. Reproduce Tables 2 and 3 of Baydin et al. by hand, and implement forward mode twice: dual numbers, and JVP rules for 16 needle ops checked against `torch.func.jvp`.
3. Pick forward or reverse mode, or a better bracketing, from the shapes of a Jacobian chain, with exact multiply-add counts.
4. Derive and implement the adjoints of a linear solve and of a fixed point, a Gauss–Newton product and Taylor-mode higher derivatives, each matching PyTorch to 1e-8 or better.
5. Use **your own needle** to train MNIST to **≤ 2.1% test error** and to measure the loss's sharpness within **5%** of a float64 Lanczos reference.

## ⏱ Hour budget

Assignment-heavy week (spec §4).

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 time-box or its free alternative) | 6 |
| 📖 Reading + 📄 papers + 📝 notes | 4 |
| 🎓 Assignment + 🛠 Build (HW0 5 h, HW1 10 h, build 7 h) | 22 |
| 🧪 Exercises + debug drills | 4 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

CMU 10-414/714 *Deep Learning Systems* (Dettmers and Chen, Fall 2026). The [lectures page](https://dlsyscourse.org/lectures/) links slides and the public videos, which are the 2022 recordings. YouTube didn't expose video lengths to my checks, so the times below are time-boxes: watch at 1.25× if you need to.

| | Resource | What exactly | Time |
|---|---|---|---|
| | [Lecture 1 - Introduction and Logistics](https://www.youtube.com/watch?v=ftP5HeOvsI0) 🆓 ([slides](https://dlsyscourse.org/slides/intro.pdf)) | Why build a framework from scratch; skip the logistics | 0.5 h |
| | [Lecture 2 - ML Refresher / Softmax Regression](https://www.youtube.com/watch?v=MlivXhZFbNA) 🆓 ([slides](https://dlsyscourse.org/slides/2-softmax_regression.pdf)) | The softmax loss and its gradient: HW0 Q3–Q4 | 1 h |
| | [Lecture 3 (Part I)](https://www.youtube.com/watch?v=OyrqSYJs7NQ) and [Lecture 3 (Part II) - "Manual" Neural Networks](https://www.youtube.com/watch?v=JLg1HkzDsKI) 🆓 ([slides](https://dlsyscourse.org/slides/manual_neural_nets.pdf)) | Backprop for the two-layer net, by hand: HW0 Q5 | 1.5 h |
| ⭐ | [Lecture 4 - Automatic Differentiation](https://www.youtube.com/watch?v=56WUlMEeAuA) 🆓 ([slides](https://dlsyscourse.org/slides/4-automatic-differentiation.pdf)) | Forward and reverse mode, the computational graph, reverse AD by extending the graph (the idea behind this week's build) | 1 h |
| ⭐ | [Lecture 5 - Automatic Differentiation Implementation](https://www.youtube.com/watch?v=cNADlHfHQHg) 🆓 ([notebook](https://github.com/dlsyscourse/lecture5/blob/4b0984500eda94ed79b73c399a5bf87f0d9b0c01/5_automatic_differentiation_implementation.ipynb)) | needle's `Value`, `Op`, `Tensor`, `realize_cached_data` and lazy mode, live-coded: the skeleton of HW1 | 1 h |
| | 🏢 [*Graph-level auto differentiation*](https://broadcast.amazon.com/videos/302931) (see [🏢 Internal](#-internal)). **Free alternative:** the [JAX autodiff cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html) 🆓 through "Hessian-vector products using both forward- and reverse-mode", running the cells | one or the other | 1 h |

## 🎓 University assignment

**DLSys HW0 (all six questions) and HW1 (all six questions), CMU 10-414/714, Fall 2026.** [Assignments page](https://dlsyscourse.org/assignments/) · [HW0 repo](https://github.com/dlsyscourse/hw0/tree/64862053e2d82ca465307a76b25ef0bd30dd08fb) · [HW1 repo](https://github.com/dlsyscourse/hw1/tree/aef53fc0a64652fb280a392d9194ee70d14d093a)

Both repos are public and are the ones the Fall 2026 assignments page links (HW0 released 8/27/26, HW1 9/08/26); their last commits are the "F25 update" (August and September 2025), so the pins below are current. The handouts are the notebooks `hw0.ipynb` and `hw1.ipynb` in each repo: read them in full, because they carry the instructions. Use a separate virtualenv for the homework, not `~/ml-env`.

```bash
python3 -m venv ~/ml-assignments/dlsys-venv && source ~/ml-assignments/dlsys-venv/bin/activate
pip install numpy pytest numdifftools pybind11
pip install --upgrade --no-deps git+https://github.com/dlsyscourse/mugrade.git   # the tests import it

git clone https://github.com/dlsyscourse/hw0 ~/ml-assignments/dlsys-hw0
cd ~/ml-assignments/dlsys-hw0 && git checkout 64862053e2d82ca465307a76b25ef0bd30dd08fb
python3 -m pytest -k "add"         # then -k parse_mnist, softmax_loss, "softmax_regression_epoch and not cpp", nn_epoch
make                               # Q6 (C++). On macOS add `-undefined dynamic_lookup` to the c++ line first (the Makefile says so)
python3 -m pytest                  # gate: all 6 HW0 tests pass

git clone https://github.com/dlsyscourse/hw1 ~/ml-assignments/dlsys-hw1
cd ~/ml-assignments/dlsys-hw1 && git checkout aef53fc0a64652fb280a392d9194ee70d14d093a
python3 -m pytest -v -k "forward"  # Q1; then -k backward, topo_sort, compute_gradient, softmax_loss_ndl, nn_epoch_ndl
python3 -m pytest tests/hw1        # gate: every HW1 test passes
```

What to do, part by part:
- **HW0 (5 h):** Q1 `add` and the testing workflow, Q2 `parse_mnist`, Q3 `softmax_loss`, Q4 SGD for softmax regression, Q5 SGD for the two-layer ReLU net, Q6 softmax regression in C++ through pybind11. The handout's `train_nn` run (400 hidden units, 20 epochs, learning rate 0.2) reaches 1.89% test error; your build reruns it on your needle.
- **HW1 (10 h):** Q1 the forward `compute` of the needle ops, Q2 their `gradient` (VJP) methods, checked numerically, Q3 `find_topo_sort`, Q4 `compute_gradient_of_variables` (reverse-mode AD), Q5 `softmax_loss` with needle ops, Q6 `nn_epoch` for the two-layer net. Write every `gradient()` with needle ops, never NumPy: the build differentiates your backward pass, and NumPy inside `gradient()` silently breaks that.

**Autograder.** The course grades through [mugrade](https://github.com/dlsyscourse/mugrade): `python3 -m mugrade submit <key> hw1 -k …` sends outputs of hidden test cases to the server. Accounts are set up only for students enrolled or waitlisted at CMU, so unless you are one, you can't submit and you won't see the hidden-case scores. The local `pytest` suites are this week's gate; they don't run the server-side `submit_*` checks.

**Honor code.** The course requires homework to be done individually and asks students not to share code solutions. Keep your clones private (no public forks or gists), and don't post solutions to the course forum or elsewhere.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 1.25 h |
| ⭐ | Baydin et al. 2018, with the [paper guide](../../papers/autodiff-survey.md) | see 📄 | 2 h |
| | Blondel and Roulet, [*The Elements of Differentiable Programming*](https://arxiv.org/abs/2403.14606) (v4, 2026) 🆓 | §8.1 Computation chains (Exercise 3), §9.1 Hessian-vector products and §9.2 Gauss-Newton matrix (Exercises 5–6), §11.3 Implicit function theorem (Exercise 9) | 0.75 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Baydin, Pearlmutter, Radul and Siskind, *Automatic Differentiation in Machine Learning: a Survey* (JMLR 2018; arXiv 2015) | deep | [papers/autodiff-survey.md](../../papers/autodiff-survey.md) | `exercises.py` #1 |

No skim cards this week.

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [Broadcast: *Graph-level auto differentiation*](https://broadcast.amazon.com/videos/302931) 🏢 | A reading-group talk on how frameworks implement reverse mode: operator overloading with a tape recorded at runtime (PyTorch's approach) versus source-code transformation (TensorFlow 1), and what control flow does to each. Watch it after Lecture 5; it puts needle's design in context. Broadcast shows no length; about 50 min, estimated from the transcript | 1 h time-box, counted in 📺 |
| [Broadcast: *Automatic Differentiation on Low-level Statements*](https://broadcast.amazon.com/videos/473901) 🏢 | 🔥 A follow-up talk: runtime taping versus ahead-of-time AD on an IR (TensorFlow, JAX, TVM's Relay), forward versus reverse mode, and differentiating tensor-level loop programs, as in TVM. About 40 min, estimated from the transcript | stretch |

## 🔍 Code reading

**[pytorch/tools/autograd/derivatives.yaml](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/tools/autograd/derivatives.yaml)** (the v2.15.0 tag, commit `31a77fc`). It is PyTorch's version of every `gradient()` you write in HW1, plus the forward-mode rule for each op (the `result:` lines), from which code generation builds the C++ autograd. Read the header comments (lines 1–220), then the entries for [`exp`](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/tools/autograd/derivatives.yaml#L653), [`expand`](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/tools/autograd/derivatives.yaml#L666), [`mm`](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/tools/autograd/derivatives.yaml#L1238), [`_linalg_solve_ex`](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/tools/autograd/derivatives.yaml#L1617), [`sqrt`](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/tools/autograd/derivatives.yaml#L1652), [`sum.dim_IntList`](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/tools/autograd/derivatives.yaml#L1727), [`tanh`](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/tools/autograd/derivatives.yaml#L1790), [`where.self`](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/tools/autograd/derivatives.yaml#L1970) and [`relu`](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/tools/autograd/derivatives.yaml#L2134). Answer before checking [notes.md](notes.md#code-reading-answers):
1. `exp`, `sqrt`, `tanh` and `relu` all write their backward in terms of `result`, the output. Why the output and not the input, and what does `result: auto_element_wise` mean?
2. `expand`'s backward is `at::sum_to(grad, self.sym_sizes())` and its forward formula is `auto_linear`. Connect both to HW1's `BroadcastTo.gradient` and to Exercise 4.
3. Show that `mm`'s forward formula and its two backward formulas are transposes of each other, in the sense of the dot-product test (Exercise 2).
4. Using only the `where.self` and `sqrt` entries, explain debug drill D2's NaN gradients.
5. `_linalg_solve_ex` returns `LU` and `pivots` as non-differentiable outputs. Why, and how does its backward match Exercise 7? (Follow `linalg_solve_backward` into `torch/csrc/autograd/FunctionsManual.cpp` at the same commit.)

## 🧪 Exercises

Run: `pytest weeks/h2 -q` (tests) · `python check.py weeks/h2` (gate). They cover what HW1 doesn't: forward mode, checking, costs, second order, solver adjoints and Taylor mode.

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `Dual`, `derivative` | `exercises.py` | Forward mode by operator overloading: survey eq. (5), Tables 2–3, the logistic map of Figure 2, control flow (notes §2) |
| 2 | `fast_gradcheck` | `exercises.py` | The dot-product test: $u^\top Jv$ two ways, two calls of $f$ per probe (§3) |
| 3 | `jacobian_accumulation_cost` | `exercises.py` | Forward vs reverse vs the optimal matrix-chain bracketing (§4) |
| 4 | `needle_jvp` | `exercises.py` | JVP rules for 16 needle ops; linear ops and needle's `transpose` (§5) |
| 5 | `hvp`, `top_hessian_eigenvalue` | `exercises.py` | Reverse-over-reverse HVP; power iteration that keeps the sign (§6.1–6.2) |
| 6 | `ggn_vp` | `exercises.py` | Gauss–Newton products, forward then reverse; PSD where the Hessian isn't (§6.3) |
| 7 | `solve_vjp` | `exercises.py` | The adjoint of `solve`, batched, without an inverse (§7.1) |
| 8 | `Jet`, `taylor_derivatives` | `exercises.py` | Taylor mode: all derivatives up to order K in one pass (§8) |
| 9 | `implicit_fixed_point_grad` | `exercises.py` | Gradients through a fixed point by the implicit function theorem (§7.2) |
| D1 | 🐛 The loss curve is right, but every SGD step is slower than the last and memory climbs | `debug_sgd_graph.py` | find and fix the silent bug |
| D2 | 🐛 The loss jumps to exactly 1.0 after one step and the embeddings turn NaN | `debug_pairwise_nan.py` | find and fix the silent bug |

## 🛠 Build: your needle trains MNIST, then measures its own curvature

Fill in four TODOs in `build/starter.py` (graph-node counting, a Hessian-vector product by double backward through your engine, a JVP from two reverse passes, and power iteration for the sharpness), then run HW0's `train_nn` recipe (400 hidden units, 20 epochs, learning rate 0.2) on your needle, logging timings, graph sizes and the sharpness at epochs 0, 1, 5, 10 and 20 against 2/η. Five experiments go in your journal: autograd overhead, the graph leak, JVP accuracy, sharpness vs 2/η, and float32 finite differences of your gradient. **Target:** test error **≤ 2.1%**, sharpness at init and at the end within **5%** of a float64 PyTorch + Lanczos reference, your `jvp`/`hvp` within 1e-3 of `torch.func`, and no graph carried across steps, all measured by `python weeks/h2/build/evaluate.py --hw1 ~/ml-assignments/dlsys-hw1` (calibrated: 1.97% and sharpness agreement to 1e-7 on an M3 Pro; near-misses such as 10 epochs, 2.18%, fail). **Compute:** CPU only, about 1 minute, $0. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (20 min):** Hessian-vector products and the top eigenvalue. Delete your `hvp` and `top_hessian_eigenvalue`, rewrite them from the blank functions, then run `pytest weeks/h2 -k "hvp or top_eigenvalue"`.
- **Timed coding (25 min):** forward mode from scratch. Same drill with `Dual` and `derivative`: `pytest weeks/h2 -k dual`.
- **System design (45 min):** design a curvature and training-health monitor for a 7B-parameter pretraining run on 256 GPUs (sharpness, gradient and update norms, alerts and mitigations), with under 2% overhead. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline).
- Spend the last 30 min out loud, no notes: derive the adjoint of `solve` and the implicit-function-theorem gradient, then check yourself against notes §7.

## 🆕 State of the art (December 2026)

- **PyTorch 2.15 autograd fixes**: fast-mode `gradcheck`, the dot-product test of Exercise 2, could check the wrong output or raise `IndexError`; fixed. In the same release, eager-mode selective activation checkpointing overrides a `PREFER_RECOMPUTE` policy for operators with ordered side effects and saves their outputs, so the side effect isn't replayed during backward. Even the gradient checker needs tests. Source: https://github.com/pytorch/pytorch/releases/tag/v2.15.0 (verified 2026-12-08)
- **JAX 0.12.1 autodiff changes**: a custom JVP rule for `jax.nn.softmax` is now on by default (less memory, better stability when differentiating), a fix stops `softmax` with `where` from leaking NaN into gradients (the D2 failure mode, inside a library), and `jax.grad` gains a `with_logs` option that returns backward-pass logs. Source: https://github.com/jax-ml/jax/releases/tag/jax-v0.12.1 (verified 2026-12-08)
- **Split forward gradients**: Qin and Huang compute the head's gradient exactly and estimate only the trunk's with a JVP, cutting the variance of forward-mode gradient estimates without a backward pass through the trunk, and report where naive forward gradients fail on WikiText-103. Forward mode as a training method, not only a tool. Source: https://arxiv.org/abs/2607.16612 (verified 2026-12-08)
- **Curvature behind Muon's update**: Sengupta, Wang and Brunswic use held-out gradients and Hessian-vector products to split Muon's step by singular-value band and neuron group in a 124M-parameter decoder and compute each group's second-order optimal step multiplier. This is the build's sharpness measurement, done per subspace. Source: https://arxiv.org/abs/2611.24644 (verified 2026-12-08)
- **Exact Hessians in O(N) by coloring**: Thiede, Burger and Aspuru-Guzik derive the sparsity pattern of local interatomic potentials' Hessians in closed form and use sparse AD (graph coloring) to get exact Hessians with a constant number of HVPs instead of O(N). The survey's §6 listed matrix coloring as a tool ML should adopt. Source: https://arxiv.org/abs/2609.24720 (verified 2026-12-08)
- **Influence functions from implicit differentiation**: Geertsema and Geertsema show that sample-weight influence and a new target-response Jacobian follow from the same implicit-differentiation argument and differ by a per-example multiplier (the residual, for canonical-link losses), computable matrix-free. Exercise 9's theorem, applied to training-data attribution. Source: https://arxiv.org/abs/2610.27689 (verified 2026-12-08)

## 🔥 Stretch

- DLSys [Lecture 6 - Fully connected networks, optimization, initialization](https://www.youtube.com/watch?v=CukpVt-1PA4) and [Lecture 7 - Neural Network Abstractions](https://www.youtube.com/watch?v=fzKNkS_5E6U), the run-up to HW2 (next week).
- The second 🏢 talk, *Automatic Differentiation on Low-level Statements*.
- Make `Dual` safe for nesting: tag each perturbation and keep tags apart (survey §5, "perturbation confusion"). Test it on $\tfrac{d}{dx}\big[x\cdot\tfrac{d}{dy}(x + y)\big] = 1$.
- Blondel and Roulet §8.5 Checkpointing and §8.7 Randomized forward-mode gradient estimator, then try a forward gradient on the build's network.
- The build's 🔥 list: Lanczos in needle, minibatch sharpness, edge of stability with full-batch GD, forward mode inside needle.

## 🗓 Day by day

- **Mon (4.5 h):** Lecture 1 (0.5) · Lecture 2 (1) · notes §0–3 (0.5) · HW0 setup and Q1–Q3 (2) · Exercises 2 and 3 (0.5)
- **Tue (4.5 h):** Lecture 3 parts I and II (1.5) · HW0 Q4–Q5 (2) · HW0 Q6, C++ and `make` (1)
- **Wed (4.5 h):** Lecture 4 (1) · survey §1–3 with the guide (1) · notes §4–6 (0.5) · Exercise 1 (0.5) · HW1 setup and Q1 (1.5)
- **Thu (4.5 h):** Lecture 5 and its notebook (1) · HW1 Q2, every `gradient()` (3) · notes §7–11 (0.25) · Exercise 7 (0.25)
- **Fri (4.5 h):** 🏢 *Graph-level auto differentiation*, or the JAX autodiff cookbook (1) · HW1 Q3 (1) · HW1 Q4 (2) · Exercise 4 (0.5)
- **Sat (9 h):** survey §4–6 (1) · Blondel and Roulet sections (0.75) · HW1 Q5–Q6 and the full `pytest tests/hw1` (2.5) · Exercises 5 and 6 (1) · Exercises 8 and 9 (1) · debug drills D1 and D2 (0.25) · Build TODOs 1–3 (2.5)
- **Sun (8.5 h):** Build TODO 4, the run and `evaluate.py` (1.5) · build experiments E1–E5 and write-up (3) · code reading (2) · interview drills (2)

Total: 40 h.

## ✅ Gate (all required before Week H3)

- [ ] `python check.py weeks/h2` shows ✅
- [ ] DLSys HW0: `python3 -m pytest` passes all 6 tests in `~/ml-assignments/dlsys-hw0`; HW1: `python3 -m pytest tests/hw1` passes in `~/ml-assignments/dlsys-hw1` (mugrade submission needs a CMU account; see 🎓)
- [ ] `python weeks/h2/build/evaluate.py --hw1 ~/ml-assignments/dlsys-hw1` prints `build target: PASS`, and your experiment log and write-up are in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Why is AD neither numerical nor symbolic differentiation?
  2. For $f:\mathbb{R}^n\to\mathbb{R}^m$, what does one forward pass give, what does one reverse pass give, and which do you use for a training loss?
  3. How do you get $Hv$ without forming $H$, and why must every HW1 `gradient()` use needle ops for it to work?
  4. What are the gradients of $x = A^{-1}b$ with respect to $A$ and $b$?
  5. How do you backpropagate through a fixed point $z^\star = f(z^\star, \theta)$ without unrolling the solver, and when does it converge?
  6. Your build's sharpness started far above $2/\eta$ and SGD didn't diverge. What exactly did you measure, and why is that not a contradiction?

## 🆘 Stuck?

- **`make` fails on macOS (HW0 Q6):** add `-undefined dynamic_lookup` to the `c++` line, as the Makefile's comment says, and check that `python3 -m pybind11 --includes` works in the active venv.
- **`ModuleNotFoundError: mugrade` or `numdifftools`:** install them into the homework venv (see 🎓); the tests import both even when you only run `pytest`.
- **HW1 `find_topo_sort` hits the recursion limit:** write the post-order DFS with an explicit stack, as the build's `count_graph_nodes` does.
- **HW1 gradients pass but the build's `hvp` returns zeros or garbage:** some `gradient()` computes with NumPy (`.numpy()`, `realize_cached_data()`) and wraps the result in a new Tensor, which cuts the graph. ReLU's mask is the one allowed exception.
- **`nn_epoch_ndl` test fails, or training slows down every step:** you updated the weights with needle ops (`W1 - lr * W1.grad`). Compute the update in NumPy and wrap it in a new `ndl.Tensor` (debug drill D1).
- **Sharpness is off by 10–30% in `evaluate.py`:** run 50 iterations, normalize all parameters jointly (one norm over W1 and W2), measure on the first 1,000 training images, and return the Rayleigh quotient.
- **Memory climbs during `sharpness`:** every HVP leaves a reference cycle (`w.grad` points at a graph that points at `w`); call `gc.collect()` after each one.
- **`evaluate.py` says "no MNIST files":** pass `--hw1` pointing at your HW1 checkout; the MNIST files are in its `data/` directory.
