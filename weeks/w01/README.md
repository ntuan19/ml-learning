# Week 1 · Linear algebra, matrix calculus, NumPy

> **Phase 1: Foundations** · ~40 h · Start of the course · [Week 2 →](../w02/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w01`

> 💡 **Big idea:** A matrix is a machine that moves space, and almost every model you will train is a stack of those machines. Training means computing derivatives through the stack, and doing it in floating point, where a badly conditioned problem quietly eats your digits. This week you learn to see the geometry, derive the gradients, and solve problems in the stable way, the way a carpenter learns the grain of the wood before cutting it.

🎯 **By Sunday you can:**
1. Derive the normal equations, the least-squares gradient and Hessian, the softmax Jacobian and the backward pass of `A @ B` on a blank page, and confirm each one with a numerical gradient check.
2. Fit linear regression on California Housing three ways (factorization, gradient descent, Newton) with test predictions within 1e-6 of scikit-learn's.
3. Predict from the condition number how many gradient-descent steps a problem needs, and show by experiment why standardizing features turns "never" into about 850 steps.
4. Implement PCA with one SVD, matching `sklearn.decomposition.PCA` to 1e-10, and explain why the principal directions are the top right singular vectors.
5. Write loop-free NumPy with broadcasting, and find a silent broadcasting bug from its symptom alone.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 MLU MATH time-box or its free alternative) | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build (Tensor Puzzles 4 h, build 11 h) | 15 |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [3Blue1Brown, *Essence of Linear Algebra*](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) 🆓 | Chapters 1–9 (vectors through dot products) and 13–15 (change of basis, eigenvectors, the eigenvalue trick): 130 min of video. Skip 10–12 (cross products, Cramer's rule); 16 is 🔥 | 2.5 h |
| ⭐ | [3Blue1Brown, *Essence of Calculus*](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr) 🆓 | Chapters 1–4 (derivatives, chain and product rules), 10 (higher-order derivatives) and 11 (Taylor series): 95 min | 1.5 h |
| | [MIT 18.065, *Matrix Methods in Data Analysis, Signal Processing, and Machine Learning* (Strang, Spring 2018)](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/) 🆓 | [Lecture 6: SVD](https://www.youtube.com/watch?v=rYz83XPxiZo) (54 min), [Lecture 7: Eckart–Young, the closest rank-k matrix](https://www.youtube.com/watch?v=Y4f7K9XF04k) (47 min), [Lecture 9: Four ways to solve least squares](https://www.youtube.com/watch?v=ZUU57Q3CFOU) (50 min) | 2.75 h |
| | 🏢 MLU MATH: Lecture 1 plus the least-squares, PCA and gradient-descent material (see [🏢 Internal](#-internal)). **Free alternative:** 18.065 [Lecture 8: Norms](https://www.youtube.com/watch?v=NcPUI7aPFhA) (49 min) and [Lecture 22: Gradient descent](https://www.youtube.com/watch?v=AeRwohPuUHQ) (53 min) | one or the other | 2.25 h |

## 🎓 University assignment

**Tensor Puzzles (Sasha Rush), all 21 puzzles** this week. [Repo](https://github.com/srush/Tensor-Puzzles) · [Open in Colab](https://colab.research.google.com/github/srush/Tensor-Puzzles/blob/main/Tensor%20Puzzlers.ipynb)

This week's university anchor is the CS229 pair of review notes (linear algebra, probability; see 📖). They come with no public autograded assignment: the current offering is Summer 2026, and its problem sets, including the PS0 warm-up, go to enrolled students through Ed. So the graded assignment is Tensor Puzzles. You implement 21 NumPy-style functions (`outer`, `diag`, `cumsum`, `bucketize` …) in one line each, using only broadcasting, arithmetic, comparisons and indexing. It is the best broadcasting drill there is.

```bash
git clone https://github.com/srush/Tensor-Puzzles ~/ml-assignments/tensor-puzzles
cd ~/ml-assignments/tensor-puzzles && git checkout ad5069f7ef48523f733d445a7f94e93427d64f2d
# Run it in Colab (link above, File > Save a copy in Drive): requirements.txt pins torch==1.10,
# which won't install on a current Python. The notebook's first cell installs what it needs.
# Each puzzle ends with `run_test(test_<name>)`; uncomment it. Puzzles 20 and 21 have no
# run_test line, so add `run_test(test_repeat)` and `run_test(test_bucketize)` yourself.
```

Do puzzles 1–4 on Monday (0.25 h), 5–12 on Tuesday (1.25 h) and 13–21 on Saturday (2.5 h). Obey the rules at the top of the notebook (one line under 80 characters, no `sum`, `view` or loops), or the drill is pointless. The puzzles are MIT-licensed practice with no honor code, but keep your solutions private so they stay useful to the next learner. If you later take CS229 for credit, its problem sets fall under the Stanford Honor Code: never publish solutions.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 2 h |
| ⭐ | [CS229 *Linear Algebra Review and Reference*](https://cs229.stanford.edu/section/cs229-linalg.pdf) (Kolter, updated by Do) 🆓 | Skim §1–3 as a checklist; slow down at §3.5 Norms, §3.6 Linear Independence and Rank, §3.7 The Inverse, §3.9 Range and Nullspace, §3.11 Quadratic Forms and Positive Semidefinite Matrices, §3.12–3.13 Eigenvalues. Read all of §4 Matrix Calculus (4.1–4.6) | 1 h |
| | [CS229 *Review of Probability Theory*](https://cs229.stanford.edu/section/cs229-prob.pdf) (Maleki and Do) 🆓 | §2.4 Expectation, §2.5 Variance, §3.7 Expectation and covariance, §4.2 Random vectors, §4.3 The multivariate Gaussian distribution: the covariance matrix that PCA diagonalizes. The rest is Week 2 | 0.5 h |
| | [*Mathematics for Machine Learning*](https://mml-book.github.io/book/mml-book.pdf) (Deisenroth, Faisal, Ong) 🆓 | Skim §2.3 Solving Systems of Linear Equations and §2.6 Basis and Rank. Read §4.5 Singular Value Decomposition, §4.6 Matrix Approximation, §5.2–5.4 (gradients and Jacobians, in the same layout as Parr & Howard) and §10.2 Maximum Variance Perspective | 1.25 h |
| ⭐ | Parr & Howard 2018, with the [paper guide](../../papers/matrix-calculus.md) | see 📄 | 1.25 h |
| | [Géron, *handson-ml3* math notebooks](https://github.com/ageron/handson-ml3) 🆓: [tools_numpy](https://github.com/ageron/handson-ml3/blob/main/tools_numpy.ipynb), [math_linear_algebra](https://github.com/ageron/handson-ml3/blob/main/math_linear_algebra.ipynb), [math_differential_calculus](https://github.com/ageron/handson-ml3/blob/main/math_differential_calculus.ipynb) | Optional swap: if NumPy is new to you, work through `tools_numpy` on Monday instead of the MML row. The other two are reference | (swap) |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Parr and Howard, *The Matrix Calculus You Need For Deep Learning* (2018) | deep | [papers/matrix-calculus.md](../../papers/matrix-calculus.md) | `exercises.py` #6 |

No skim cards this week.

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [MLU: *Mathematical Fundamentals for Machine Learning* (MATH)](https://portal.mlu.aws.dev/courses/technique-math/) 🏢 | Self-paced, about 20 h in total; the portal lists the topics (linear algebra, differential calculus, probability and statistics) and learning outcomes, but no lecture list or per-lecture lengths. Take Lecture 1 (matrix operations, then Lab 1.2 in NumPy), then the material on linear regression, principal component analysis and regression, and gradients with gradient descent in PyTorch and NumPy. Leave probability, statistics, logistic regression and the recommender project for Week 2. It is worth it for the labs, which apply this week's math in code | 2.25 h time-box, counted in 📺 |
| [Broadcast: MLU MATH Lecture 1, *Operations with matrices*](https://broadcast.amazon.com/videos/1343825) 🏢 | A recorded segment of Lecture 1 (transpose, trace, Hadamard product, matrix multiplication, matrices as linear transformations, inverses), leading into Lab 1.2. It presents solving $Ax = b$ with $A^{-1}$; notes §3 explains why you use `solve` instead in floating point | inside the time-box |

## 🔍 Code reading

**[scikit-learn/sklearn/decomposition/_pca.py](https://github.com/scikit-learn/scikit-learn/blob/866c0f51e7560ef0303cbcc5f159df5382ea9e3f/sklearn/decomposition/_pca.py#L481-L694)** (release 1.9.1, commit `866c0f5`, the version you have installed). Read `_fit` and `_fit_full` (lines 481–694), the `svd_solver` docstring (lines 175–211) and [`svd_flip`](https://github.com/scikit-learn/scikit-learn/blob/866c0f51e7560ef0303cbcc5f159df5382ea9e3f/sklearn/utils/extmath.py#L924). It is the production version of your Exercise 8, and it makes a deliberate speed-for-accuracy trade that this week teaches you to judge. Answer before checking [notes.md](notes.md#code-reading-answers):
1. Which solver does `PCA()` pick for your 16,512 × 8 training matrix, and why is it cheaper?
2. The docstring says `covariance_eigh` "effectively doubles the condition number" (lines 196–199). Make that statement precise.
3. Lines 604–610 build the covariance without centering `X`. Show that $X^\top X - n\bar x\bar x^\top = X_c^\top X_c$. When does this formula lose digits?
4. Why divide by `n_samples - 1` (line 584)? Does it change the components or the explained-variance ratios?
5. What does `svd_flip(U, Vt, u_based_decision=False)` (line 640) guarantee, and why do you need it to compare two PCA implementations?

## 🧪 Exercises

Run: `pytest weeks/w01 -q` (tests) · `python check.py weeks/w01` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `project` | `exercises.py` | Projection onto a column space with QR, accurate when $A^\top A$ is ill conditioned (notes §2) |
| 2 | `numerical_jacobian` | `exercises.py` | Central differences, $O(\epsilon^2)$ error; your gradient checker for the year (§5) |
| 3 | `rank_and_nullspace` | `exercises.py` | Numerical rank and an orthonormal null-space basis from the SVD; rank–nullity (§3–4) |
| 4 | `lstsq_qr` | `exercises.py` | Least squares by QR and back substitution, never forming $X^\top X$ (§6.1) |
| 5 | `softmax_jacobian` | `exercises.py` | $\mathrm{diag}(s) - ss^\top$, batched and stable at logits of ±1000 (§5.2) |
| 6 | `relu_neuron_grad` | `exercises.py` | The gradient of a ReLU neuron's MSE loss: Parr & Howard §5–6 |
| 7 | `power_iteration` | `exercises.py` | The dominant eigenpair, including a negative dominant eigenvalue (§4) |
| 8 | `pca_svd` | `exercises.py` | PCA = top right singular vectors of the centered data; matches sklearn (§7) |
| 9 | `ridge_path_svd` | `exercises.py` | Every ridge solution from one SVD; the pseudo-inverse at λ = 0 (§6.4) |
| 10 | `matmul_backward` | `exercises.py` | The backward pass of batched, broadcast `A @ B`, checked against PyTorch (§5.3) |
| D1 | 🐛 Retrieval recall@1 is about 0.4 where a brute-force loop gets 1.0 | `debug_retrieval.py` | find and fix the silent bug |
| D2 | 🐛 Gradient descent flattens out far above the closed-form loss | `debug_linreg_gd.py` | find and fix the silent bug |

## 🛠 Build: least squares three ways, plus PCA, on California Housing

Fit linear regression to the 20,640 California districts with a factorization (`lstsq`), with gradient descent at step 1/L, and with Newton's method; then run PCA by SVD and plot the explained variance and the first two components. Log the experiments that explain *why* the methods behave as they do: condition numbers, gradient descent on raw features, and a learning-rate sweep across the 2/L stability edge. **Target:** for each of the three methods, max |prediction − scikit-learn's prediction| ≤ 1e-6 on the 4,128 test districts, principal directions with 1 − |cos| ≤ 1e-6 against sklearn's, and explained-variance ratios within 1e-6, measured by `python weeks/w01/build/evaluate.py`. **Compute:** CPU only, about 25 s per run, $0. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (20 min):** PCA via SVD. Delete your `pca_svd`, rewrite it from the blank function, then run `pytest weeks/w01 -k pca_svd`.
- **Timed coding (25 min):** the backward pass of a broadcast matmul. Same drill with `matmul_backward`: `pytest weeks/w01 -k matmul_backward`.
- **Whiteboard (45 min, out loud, no notes):** derive the normal equations, the softmax Jacobian and the one-step Newton argument. Then explain to an imaginary interviewer why `np.linalg.inv(X.T @ X) @ X.T @ y` is a red flag, with numbers from your build log. Spend the last 30 min checking yourself against [notes.md](notes.md).
- System design starts in Week 6.

## 🆕 State of the art (December 2026)

- **NumPy 2.6.0rc1 (release candidate)**: deprecates `np.dot` when `a.ndim >= 2` and `b.ndim > 2`, which never meant a batched matmul (use `@`); removes the long-deprecated `'full'` and `'economic'` modes of `np.linalg.qr`; adds `np.top_k`, handy for D1-style retrieval. Your installed NumPy 2.5 is unaffected, but write code that already runs on 2.6. Source: https://github.com/numpy/numpy/releases/tag/v2.6.0rc1 (verified 2026-12-08)
- **PyTorch 2.15 linear-algebra fixes**: fixes crashes and wrong results in MPS `linalg.svd`, `linalg.lstsq` and `linalg.solve`, and silently wrong second-order forward-mode AD for `linalg.det`, `slogdet` and `solve`; the MPS backend now requires macOS 15. Library linear algebra and autodiff can be wrong, so keep testing against a second implementation and a numerical gradient, as this week's tests do. Source: https://github.com/pytorch/pytorch/releases/tag/v2.15.0 (verified 2026-12-08)
- **FP64 from low-precision tensor cores**: Mazumder, Calotoiu and Hoefler build FP64 matrix products out of INT8, FP8 or FP4 GEMMs (Ozaki scheme II), up to 83× faster than native FP64 on a B300; PyTorch 2.15 similarly adds `torch.backends.cuda.matmul.fp32_precision = "bfx9"` (FP32 in and out, BF16x9 inside cuBLAS on compute capability 10.0 and 10.3). The precision of a matmul is now a setting you choose, and the condition number tells you how many digits you need. Source: https://arxiv.org/abs/2609.37693 (verified 2026-12-08)
- **Muon's polar update on quadratics**: Shulgin, Laing, Orvieto and Richtárik show that the orthogonalized update $UV^\top$ at Muon's core reaches the minimizer of a matrix quadratic in one step when the error's rows are orthogonal with equal norms, acts like gradient descent preconditioned by the current iterate, and slows down when the iterate has tiny singular values, where a few Newton–Schulz steps can beat exact orthogonalization. Li and Tan add that Muon without input stabilization can cycle even on a smooth convex quadratic. This week's toolkit (quadratics, SVD, conditioning) is exactly how optimizer research is done. Source: https://arxiv.org/abs/2610.30280 and https://arxiv.org/abs/2610.34158 (verified 2026-12-08)

## 🔥 Stretch

- 3Blue1Brown *Essence of Linear Algebra*, chapters 10–12 and 16 (abstract vector spaces).
- Write Householder QR from scratch. On the degree-12 Vandermonde matrix from the tests, compare $\lVert Q^\top Q - I\rVert$ for classical Gram–Schmidt, modified Gram–Schmidt, your Householder and `np.linalg.qr`.
- Add conjugate gradient to the build. In exact arithmetic it solves the 9-parameter problem in at most 9 steps: how close does it get in float64, against gradient descent's 848?
- Implement the randomized SVD of Halko, Martinsson and Tropp, [*Finding structure with randomness*](https://arxiv.org/abs/0909.4061) (2009), and compare it with `PCA(svd_solver="randomized")` on a 10,000 × 1,000 matrix with a decaying spectrum.
- Bright, Edelman and Johnson, [*Matrix Calculus (for Machine Learning and Beyond)*](https://arxiv.org/abs/2501.14787) (MIT course notes, 2025): derivatives as linear operators, the view behind notes §5.3, carried to matrix inverses, factorizations and reverse-mode AD.

## 🗓 Day by day

- **Mon (4.5 h):** 3B1B linear algebra ch. 1–9 (1.5) · notes §0–3 (0.5) · CS229 linear algebra §1–3, skim (0.5) · MML §2.3 and §2.6, skim (0.25) · Exercises 1, 3, 4 (1.5) · Tensor Puzzles setup and 1–4 (0.25)
- **Tue (4.5 h):** 3B1B linear algebra ch. 13–15 (1) · 18.065 Lecture 6 (1) · notes §4 (0.25) · MML §4.5–4.6 (0.5) · Exercise 7 (0.5) · Tensor Puzzles 5–12 (1.25)
- **Wed (4.5 h):** 3B1B calculus ch. 1–4, 10, 11 (1.5) · notes §5 (0.5) · Parr & Howard with the guide (1.25) · MML §5.2–5.4 (0.25) · Exercises 2 and 6 (1)
- **Thu (4.5 h):** 18.065 Lecture 9 (1) · notes §6 (0.5) · CS229 linear algebra §4 (0.5) · Exercises 5 and 9 (1) · Build part 1: standardize, gradient, Hessian, closed form, gradient descent (1.5)
- **Fri (4.5 h):** 18.065 Lecture 7 (0.75) · 🏢 MLU MATH, or the free 18.065 Lectures 8 and 22 (2.25) · notes §7–10 (0.25) · CS229 probability sections (0.5) · Exercise 8 (0.75)
- **Sat (9 h):** Tensor Puzzles 13–21 (2.5) · MML §10.2 (0.25) · Build part 2: Newton, PCA, the figure, the experiments (5) · Exercise 10 (0.75) · debug drills D1 and D2 (0.5)
- **Sun (8.5 h):** Build part 3: `evaluate.py` PASS, experiment log, write-up (4.5) · code reading (2) · interview drills (2)

Total: 40 h.

## ✅ Gate (all required before Week 2)

- [ ] `python check.py weeks/w01` shows ✅
- [ ] Tensor Puzzles: `run_test(test_<name>)` passes for all 21 puzzles (CS229 has no public autograded assignment; see 🎓)
- [ ] `python weeks/w01/build/evaluate.py` prints `build target: PASS`, and your experiment log and write-up are in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. What does multiplying a vector by a matrix do geometrically, and what does the SVD add to that picture?
  2. What does a dot product tell you? How do you project $b$ onto the columns of $A$, and why not with $(A^\top A)^{-1}$?
  3. For $X$ of shape `(n, d)`, give the shapes of $w$, $Xw$, $X^\top X$, the gradient of $\lVert Xw - y\rVert^2$ and its Hessian.
  4. Why does gradient descent need standardized features? Answer with the condition number.
  5. Why does one Newton step solve least squares exactly, and why don't we train a 7B model with Newton's method?
  6. What is the softmax Jacobian, and why does it have a zero eigenvalue?

## 🆘 Stuck?

- **Shapes don't line up:** print `.shape` after every line, and write the shape you expect in a comment before you write the line.
- **The loss explodes or becomes `nan`:** your step size is above 2/L. Lower the learning rate, and check that you standardized every column: `Z.std(axis=0)` must be all ones.
- **`@` or `*`?** `@` is matrix multiplication; `*` is elementwise and broadcasts. A wrong `*` often runs without error and returns an array of the wrong shape.
- **Gradient descent misses the target by about 1e-5:** you stopped too early. Stopping at ‖gradient‖ ≤ 1e-6 leaves a 5e-5 prediction error; the handout's 1e-10 takes about 850 steps at 1/L on standardized features.
- **`evaluate.py` says your `y_test` differs:** you changed the split or transformed `y`. Use `load_split()` exactly as given.
- **PCA matches sklearn up to sign only:** apply the sign rule, so that the largest-magnitude entry of each component is positive.
- **The first `fetch_california_housing()` call fails:** it downloads the data once (set `SCIKIT_LEARN_DATA` to choose the cache folder). The exercise tests never download anything.
- **Tensor Puzzles won't install locally:** its `requirements.txt` pins `torch==1.10`. Use the Colab link.
- **`check.py` is below 100%:** run `pytest weeks/w01 -k <name> -q`. Each assertion message names the likely mistake.
