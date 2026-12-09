# Week H2 build: your needle trains MNIST, then measures its own curvature

## Goal

HW1 ends with your *needle* engine training HW0's two-layer MNIST network. This
build takes that engine one step further and uses it as a **research instrument**:

1. Train the network exactly as HW0's `train_nn` does (400 hidden units, 20 epochs,
   learning rate 0.2, batch 100), with every gradient coming from your
   `compute_gradient_of_variables`.
2. Differentiate **through your own backward pass**: a Hessian-vector product by
   reverse-over-reverse (Pearlmutter's trick), and a Jacobian-vector product built
   from two reverse passes (the transpose trick).
3. Use the HVP to measure the **sharpness** (the top eigenvalue of the loss Hessian)
   during training, and compare it with the stability threshold 2/η of gradient
   descent.
4. Audit the **graph**: count the nodes behind the loss and behind the weights, and
   show what happens when an update forgets to start a fresh leaf.

Why it matters: second-order AD only works if every `gradient()` you wrote in HW1
uses needle ops (so the backward pass is itself a differentiable graph). A `gradient()`
that computes on NumPy arrays and wraps the result in a new Tensor still passes HW1's
value checks, but it breaks here. Sharpness is how papers such as Cohen et al., *Gradient Descent on Neural
Networks Typically Occurs at the Edge of Stability* (ICLR 2021,
[arXiv 2103.00065](https://arxiv.org/abs/2103.00065)), explain training
instabilities, and it's computed exactly this way, with HVPs and an eigen-solver.

You need a finished HW1: all of `python3 -m pytest tests/hw1` passing in
`~/ml-assignments/dlsys-hw1` (see the README for setup).

## Deliverables

1. `weeks/h2/build/starter.py` with the four TODOs done:
   - **TODO 1 `count_graph_nodes(t)`**: the number of distinct Values reachable from `t`
     through `.inputs`, iteratively (a leaked graph can be very deep).
   - **TODO 2 `hvp(ndl, loss_fn, params, vecs)`**: `backward()` once, form
     s(w) = Σ_p ⟨g_p(w), v_p⟩ from the gradient Tensors, `backward()` again, and read
     H v from the `.grad` fields.
   - **TODO 3 `jvp(ndl, f, x, v)`**: with a dummy cotangent u, `backward()` through
     ⟨f(x), u⟩ gives Jᵀu as a graph that is linear in u; `backward()` through
     ⟨Jᵀu, v⟩ gives J v in `u.grad`.
   - **TODO 4 `sharpness(ndl, loss_fn, params, iters=50, seed=0)`**: power iteration on
     `hvp` over all parameters jointly, returning the Rayleigh quotient.
2. The outputs of
   `python weeks/h2/build/starter.py --hw1 ~/ml-assignments/dlsys-hw1`, in
   `weeks/h2/build/out/` (git-ignored): `predictions.npy`, `weights.npz`, `log.json`.
3. An experiment log in your journal with the five experiments below, each with the
   numbers you got and two or three sentences of interpretation.
4. A half-page write-up: what your engine had to get right for second-order AD to
   work, and what the sharpness curve says about this training run.

Don't commit your HW1 code or these TODO solutions anywhere public: the course
asks that homework code stay private (see the README).

## Experiments

| # | Experiment | How | What to record |
|---|---|---|---|
| E1 | Autograd overhead | Time one epoch of HW0's NumPy `nn_epoch` and one epoch of your needle `nn_epoch` on the same data. | Seconds per epoch, ratio, and where the time goes (graph building, `realize_cached_data`, topological sort). |
| E2 | Graph hygiene and the leak | `log.json` has `nodes_per_minibatch_loss` and `w1_nodes`/`w2_nodes` per epoch. Then, in a scratch copy, update with `W1 = W1 - lr * W1.grad` (needle ops) for 60 minibatches and print `count_graph_nodes(W1)` and the step time. | Nodes per minibatch loss; the growth per step and the time of step 1 vs step 60. |
| E3 | JVP from two VJPs | `log.json["checks"]["jvp_rel_err_vs_fd"]`, then the same check on a function of your choice. Time `jvp` against one `backward()` of the same function. | Relative error vs central differences; the time ratio, and why it's a small constant (the second pass runs through the graph of the first). |
| E4 | Sharpness vs 2/η | `log.json["sharpness"]` at epochs 0, 1, 5, 10, 20. | A table or plot against 2/η = 10. When is the loss above the threshold, and why doesn't SGD diverge there? |
| E5 | HVP vs finite differences | `log.json["checks"]["hvp_rel_err_vs_fd"]` compares with float64 differences on a tiny net. Now difference **your own float32 gradient** of the 1,000-image loss at init instead: (g(w + εv) − g(w − εv)) / 2ε for a random unit v and ε = 1e-1 … 1e-5, against your `hvp`. Keep every array float32 (needle keeps the dtype you give it). | The error at each ε and the best ε. Explain both ends: large steps cross ReLU kinks, where the gradient jumps; tiny steps drown in float32 rounding (about 6e-8 relative, divided by ε). |

## Target and how it's measured

```bash
python weeks/h2/build/starter.py  --hw1 ~/ml-assignments/dlsys-hw1    # about 1 minute
python weeks/h2/build/evaluate.py --hw1 ~/ml-assignments/dlsys-hw1    # about 5 seconds, prints PASS/FAIL
```

Run both with `~/ml-env/bin/python` (evaluate.py needs PyTorch and SciPy; starter.py only
needs NumPy and your needle). `evaluate.py` recomputes everything from your files and
from independent references. All of these must pass:

| Check | Target | Reference |
|---|---|---|
| Test error, recomputed from `weights.npz` | **≤ 2.1%** | MNIST test set (10,000 images) |
| `predictions.npy` agrees with the weights | ≥ 99.9% | argmax of relu(X W1) W2 |
| Sharpness at init and after the last epoch | within **5%** | float64 PyTorch HVPs + Lanczos (`scipy.sparse.linalg.eigsh`) on the first 1,000 training images |
| Your `jvp` and `hvp`, run live on fixed small problems | relative error ≤ 1e-3 | `torch.func.jvp`, forward-over-reverse HVP in float64 |
| `count_graph_nodes(sum(x * x + x))` | 4 | counted by hand: x, x·x, x·x + x, sum |
| W1 and W2 after every epoch | 1 node each | no graph carried across steps |

**Calibration (measured, not invented).** I ran a reference solution of HW1 with this
starter on an M3 Pro (CPU, `OMP_NUM_THREADS=2`, float32), 2026-12-08:

- Epoch 1: train loss 0.15324, test error 4.92%, identical to the HW0 handout's
  `train_nn` output. After 20 epochs: train loss 0.00922, **test error 1.97%** (the
  handout reports 1.89% on Colab; the small gap is floating-point summation order).
- Sharpness: 107.12 at init, 2.61 after epoch 1, 1.64 after 5, 1.19 after 10,
  **1.03 after 20**. The Lanczos reference agrees to 5e-8 (init) and 6e-7 (final).
- Self-checks: JVP error 1.1e-7 and HVP error 1.3e-7 against central differences; the live
  checks in `evaluate.py` gave 7.9e-8 and 1.0e-7.
- Graph: 16 nodes per minibatch loss; W1 and W2 are leaves after every epoch.
- E5 (float32, at init, random unit v): relative errors 1.8, 5.9, 14.3, 0.012 and 0.085 for
  ε = 1e-1, 1e-2, 1e-3, 1e-4 and 1e-5. Only ε ≈ 1e-4 lands within about 1%. Expect your
  small-ε numbers to differ: a review rerun with a different float32 engine (another
  summation order) gave 0.073 and 0.405 at 1e-4 and 1e-5 for the same v, and a second random
  v crossed a ReLU kink even at ε = 1e-4 (error 26). Report several directions, not one.
- E1: 0.70 s per epoch for NumPy manual backprop and 1.43 s for needle. E2: with the
  leaking update, step 1 took 1.4 ms and step 60 took 279 ms, and the graph behind W1
  grew by 29 nodes per step (1,737 after 60 steps).
- Runtime: about 45 s for the whole script, with a peak of about 0.85 GB of memory.

**Near-misses fail** (each checked with `evaluate.py`):

| Near-miss | What evaluate.py reports |
|---|---|
| Stop after 10 epochs | test error 2.18% > 2.1% |
| 100 hidden units instead of 400 | test error 2.44% |
| Power iteration with 5 steps instead of 50 | final sharpness 0.774 vs 1.034 (25% off) |
| Normalize W1's and W2's blocks separately | sharpness 77.0 vs 107.1 at init (28% off) |
| Sharpness on a 100-image minibatch | 113.3 vs 107.1 at init, 2.68 vs 1.03 at the end |
| Leaking update (W1 keeps a graph) | `w1_nodes` > 1 |
| `jvp` that drops v (sums Jᵀu instead) | relative error 2.7 |
| `hvp` that returns the gradient | relative error 0.98 |
| `count_graph_nodes` that counts a DAG as a tree | 6 instead of 4 |
| Predictions shifted by one position | 8.5% agreement |

A learning rate of 0.1 (the default in `nn_epoch`'s signature) gives 1.87%, which also
passes: the target checks that your engine trains correctly, not one exact recipe.
The calibrated recipe is HW0's `train_nn` call, and that is what starter.py runs.

## Compute and cost

CPU only, about 1 minute on an M-series Mac, under 1 GB of memory. Cost: $0.
If your needle is slower than 5 s per epoch, look for repeated `realize_cached_data`
calls, Python loops over elements, or a graph that isn't freed (E2).

## Rubric (100 points)

| Points | Criterion |
|---|---|
| 40 | **Correctness**: `evaluate.py` prints PASS; the four TODOs are written with your engine only (no PyTorch, no hand-derived Hessians). |
| 20 | **Target met** on a clean run from a fresh `out/` directory. |
| 25 | **Experiment log**: E1–E5 with numbers, each with a short, correct interpretation (E4 must say what the sharpness was measured on and why it can exceed 2/η at init). |
| 15 | **Write-up**: which HW1 design choices make double backward possible (gradients as Tensors, `requires_grad` propagation, ReLU's mask as a constant), and one thing you'd change in needle. |

## 🔥 Stretch goals

- Replace power iteration with a 20-step Lanczos iteration on your `hvp`, and compare
  how many HVPs each needs for 1e-6 agreement with `evaluate.py`'s reference.
- Track the sharpness of the **minibatch** loss (batch 100) next to the 1,000-image one.
  Which is larger, and why?
- Edge of stability: full-batch gradient descent on a 5,000-image subset with η = 0.05
  and η = 0.2. Plot sharpness against 2/η over 200 steps and compare with Figure 1 of
  Cohen et al. (2021).
- Add forward mode to needle: give each op a `jvp` method (Exercise 4 of this week has the
  rules) and compare its cost with the transpose trick on a 10-op chain.
- Preview HW2 (`nn.Module`, initializers, optimizers) from the course's
  [assignments page](https://dlsyscourse.org/assignments/).
