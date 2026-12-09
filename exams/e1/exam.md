# 📝 Exam 1 · Foundations (Weeks 1–5)

> **Phase 1: Foundations** · 3 hours · closed notes · Part A written (100 points) + Part B coding (100 points) · pass mark **80% on each part** · taken on the Sunday of [Week 5](../../weeks/w05/README.md)

This exam checks that the foundations hold before you build sequence models on them: linear algebra and matrix calculus (Week 1), probability and maximum likelihood (Week 2), classical ML (Week 3), backpropagation (Week 4) and training deep nets (Week 5). It is meant to be as hard as a midterm in a top graduate program, and fair: every question uses only ideas from the five weeks' notes and exercises, and every coding problem states its full specification in its docstring.

## Instructions

- **Time.** 3 hours in one sitting, with a timer running. The guide is Part A **95 minutes** and Part B **85 minutes**. You may do the parts in either order and move time between them, but stop at 3:00.
- **Closed notes.** No notes, books, web, course files (other than this file and `exams/e1/exam.py`), your own weekly code, or AI assistants. For Part A you need pen, paper and a basic scientific calculator (no programmable or graphing calculator, no computer). For Part B you need an editor, a terminal and Python; Python's `help()` on library functions is allowed.
- **Show your work in Part A.** Each question gives its points and a time guide. A bare final number earns at most half the points: the rubric rewards the derivation, the setup and the reasoning, and gives partial credit for each step.
- **Part B is graded by tests.** Run `python exams/e1/test_exam.py` as often as you like; it prints your weighted score. Don't open `test_exam.py` (it contains reference implementations) or anything under `solutions/`.
- **Passing.** You pass when you score **at least 80/100 on Part A and at least 80/100 on Part B**. The parts are graded separately: a strong Part A doesn't make up for a weak Part B, or the other way round.
- **Grading.** After the timer stops, grade Part A with the rubric in [`solutions/exams/e1/answers.md`](../../solutions/exams/e1/answers.md) (strictly; better, swap with a study partner), and Part B with `python exams/e1/test_exam.py`. Then read [After the exam](#after-the-exam-grading-and-the-review-week).

---

## Part A · Written (100 points, 95 minutes)

| Question | Topic | Weeks | Points | Minutes |
|---|---|---|---|---|
| A1 | Least squares and gradient descent | 1 | 9 | 9 |
| A2 | Two backward passes | 1, 4 | 8 | 7 |
| A3 | Waiting times: MLE, Fisher information, MAP | 2 | 9 | 8 |
| A4 | Logistic regression by Newton's method | 2 | 9 | 9 |
| A5 | Running experiments | 2 | 8 | 7 |
| A6 | A support vector machine by hand | 3 | 9 | 9 |
| A7 | Boosting by hand | 3 | 9 | 8 |
| A8 | Backprop, initialization and memory | 4 | 9 | 9 |
| A9 | CNN arithmetic and batch norm | 5 | 8 | 9 |
| A10 | Optimizers and normalization | 5 | 8 | 7 |
| A11 | Debugging by reading | 3, 4, 5 | 8 | 7 |
| A12 | Design trade-offs | 1, 3, 4, 5 | 6 | 6 |
| | **Total** | | **100** | **95** |

### A1 · Least squares and gradient descent (9 points, 9 min)

You fit $y \approx w_0 + w_1x$ to the four points $x = (0, 1, 2, 3)$, $y = (1, 1, 2, 4)$, with design matrix $X = [\mathbf 1, x]$ and loss $f(w) = \frac1n\lVert Xw - y\rVert^2$, $n = 4$.

**(a)** (3 points) Solve the normal equations by hand. Give $\hat w$ and the residual $r = y - X\hat w$. Check the two orthogonality conditions that $r$ must satisfy, and say in one sentence what they mean geometrically.

**(b)** (3 points) Gradient descent on $f$ with a fixed step $\eta$. Give the Hessian $H$, its eigenvalues and its condition number $\kappa$, and the largest step for which gradient descent converges from every starting point. With $\eta = 1/L$, where $L = \lambda_{\max}(H)$, how many steps $k$ does it take to shrink the error component along the slowest eigenvector by a factor of $10^6$?

**(c)** (2 points) Center the feature ($x \to x - \bar x$) and repeat (b): the new $H$, $\kappa$ and $k$. Why does centering help so much here?

**(d)** (1 point) A colleague computes `np.linalg.inv(X.T @ X) @ X.T @ y` on a design with $\kappa(X) = 10^8$. How many correct digits can the coefficients have in the worst case in float64, and what should they call instead?

### A2 · Two backward passes (8 points, 7 min)

**(a)** (4 points) Let $u = x/\lVert x\rVert$ for $x \in \mathbb R^n$, $x \ne 0$: the L2 normalization in front of every cosine-similarity search. Using differentials, derive the Jacobian $\partial u/\partial x$ and the vector–Jacobian product $\bar x$ for an incoming gradient $\bar u$. Show that $x^\top\bar x = 0$, and explain in one sentence why that had to be so. Evaluate $\bar x$ for $x = (3, 4)$ and $\bar u = (1, 0)$.

**(b)** (4 points) `C = A @ B` with `A.shape == (8, 1, 5, 3)` and `B.shape == (4, 3, 2)`. Give `C.shape`. Given `G` $= \partial L/\partial C$, write NumPy expressions for `dA` and `dB` that have exactly the shapes of `A` and `B`, and say which part of the chain rule the sums in them come from.

### A3 · Waiting times: MLE, Fisher information, MAP (9 points, 8 min)

The times between requests to a server are i.i.d. exponential with rate $\lambda$: $p(x) = \lambda e^{-\lambda x}$ for $x > 0$. You observe $n = 20$ gaps with $\sum_i x_i = 50$ seconds.

**(a)** (2 points) Derive the MLE $\hat\lambda$ and the observed Fisher information. Give the Wald standard error and the 95% Wald interval ($z_{0.975} = 1.96$).

**(b)** (2 points) Use the delta method to get the standard error of the MLE of the mean gap $1/\lambda$.

**(c)** (2 points) Is $\hat\lambda$ unbiased? You may use that $S = \sum_i x_i$ follows a $\mathrm{Gamma}(n, \text{rate } \lambda)$ distribution with $\mathbb E[1/S] = \lambda/(n-1)$. If it is biased, give an unbiased estimator.

**(d)** (3 points) Put a $\mathrm{Gamma}(a, b)$ prior on $\lambda$ (shape $a$, rate $b$, density $\propto \lambda^{a-1}e^{-b\lambda}$). Derive the posterior. For $a = 2$ and $b = 10$, give the MAP estimate and the posterior mean. For the MAP, the prior is worth how many imaginary gaps, with what total length?

### A4 · Logistic regression by Newton's method (9 points, 9 min)

Data $x = (-1, 0, 0, 1)$, $y = (0, 1, 0, 1)$, design $X = [\mathbf 1, x]$, and the unpenalized summed negative log-likelihood $L(w) = \sum_i [\log(1 + e^{z_i}) - y_iz_i]$ with $z = Xw$.

**(a)** (3 points) Show that one Newton step from $w = 0$ equals the least-squares regression of $4(y - \tfrac12)$ on $X$. Compute it.

**(b)** (3 points) Prove that this data set has no finite MLE. What do Newton's iterates, and the Wald standard errors computed from them, do as you keep iterating? Name two fixes.

**(c)** (3 points) A different fit, with two standardized features, returns at its MLE the Hessian of the summed NLL $H = \begin{pmatrix}40 & 36\\ 36 & 40\end{pmatrix}$. Compute the correct Wald standard error of $w_1$, and the value `1 / np.sqrt(H[0, 0])` that a buggy script reports. Explain their ratio with the correlation between the two features.

### A5 · Running experiments (8 points, 7 min)

**(a)** (3 points) The baseline conversion rate is 20%. Write the per-arm sample size for a two-sided two-proportion z-test, with one line of justification for each of its two square-root terms. Then compute how many users per arm you need to detect 22% at $\alpha = 0.05$ with 80% power ($z_{0.975} = 1.960$, $z_{0.80} = 0.8416$). About how many would you need to detect 21%, and why?

**(b)** (2 points) A product manager runs an A/A test, computes the z-statistic after each of 10 days, and stops the first time $|z| > 1.96$. With $S_k$ the running sum of standardized daily increments, explain why the statistic on day $k$ is $Z_k = S_k/\sqrt k$, and give $\mathrm{corr}(Z_j, Z_k)$ for $j < k$. Is the false-positive rate 5%, about 20%, or $1 - 0.95^{10} = 40\%$? Why not 40%? Name one valid fix.

**(c)** (3 points) An experiment reports ten metrics with p-values 0.003, 0.012, 0.021, 0.041, 0.047, 0.12, 0.34, 0.51, 0.62, 0.89. Which hypotheses does Benjamini–Hochberg reject at $q = 0.10$? Which does Bonferroni reject at a family-wise error rate of 0.10? Give the BH-adjusted p-value of the 0.041 metric. When would you insist on Bonferroni?

### A6 · A support vector machine by hand (9 points, 9 min)

Linear kernel. Positive points $x_1 = (2, 0)$ and $x_2 = (2, 2)$; negative point $x_3 = (0, 1)$.

**(a)** (3 points) Find the hard-margin SVM $(w, b)$ and all three dual multipliers $\alpha_i$ from the KKT conditions. Check that the primal and dual objectives are equal.

**(b)** (2 points) Add a fourth, positive point $x_4 = (3, -4)$. Does the solution change? Answer with the KKT conditions, not a picture.

**(c)** (3 points) Back to the three original points, now with the soft margin and $C = 0.3$. Show that the hard-margin solution is no longer optimal. Find the new $(w, b, \alpha)$: guess that $x_1$ and $x_2$ stay exactly on the margin while $x_3$ sits at its bound $\alpha_3 = C$, solve, and verify every KKT condition. What happened to the margin's width and to $x_3$?

**(d)** (1 point) Is $k(x, z) = (x^\top z)^2 - 1$ a valid kernel? Prove your answer.

### A7 · Boosting by hand (9 points, 8 min)

Binary labels $y = (1, 1, 0, 1)$ at $x = (1, 2, 3, 4)$. The model is a margin $F$ with $p = \sigma(F)$, trained with the logistic loss and XGBoost's second-order trees.

**(a)** (2 points) The base margin $F_0$ is the constant that minimizes the training log loss. Derive it, and give every $g_i$ and $h_i$ at $F_0$. Why must $\sum_i g_i = 0$ here?

**(b)** (4 points) With $\lambda = 1$ and $\gamma = 0$, compute the gain of each candidate threshold (1.5, 2.5 and 3.5). Which split wins, and what are its two leaf weights?

**(c)** (2 points) Which split does XGBoost make with `min_child_weight = 0.4` (and $\gamma = 0$)? With $\gamma = 0.2$ (and `min_child_weight = 0`)?

**(d)** (1 point) With $\lambda = 0$, the winning split's leaf weights would be $\pm 4/3$. Why does $\lambda = 1$ shrink them this much here, and why is that what you want?

### A8 · Backprop, initialization and memory (9 points, 9 min)

**(a)** (4 points) $L(x, y) = y\ln(e^{xy} + x)$ at $x = y = 1$. Draw the computation graph with nodes $a = xy$, $b = e^a$, $c = b + x$, $d = \ln c$ and $L = d\,y$. Run the forward pass and the reverse pass by hand, and give $\partial L/\partial x$ and $\partial L/\partial y$. Point to every place where the chain rule's sum over consumers is used.

**(b)** (2 points) How many forward-mode passes, and how many reverse-mode passes, give the full derivative of (i) a loss $\mathbb R^{10^6} \to \mathbb R$, and (ii) a simulator $\mathbb R^3 \to \mathbb R^{1000}$? Which mode needs more memory, and why?

**(c)** (2 points) A bias-free MLP of width $n$ uses leaky ReLU with negative slope $a = 0.1$ and i.i.d. zero-mean weights. Derive the factor by which each layer multiplies the pre-activation variance, and the weight standard deviation that makes it 1. With PyTorch's `nn.Linear` default, $\mathrm{Var}[w] = 1/(3n)$, what happens to the variance over 20 layers?

**(d)** (1 point) A 50-layer network stores 2 arrays per layer for its backward pass. With activation checkpointing in segments of $k$ layers, which $k$ minimizes the peak memory? What is that peak, in arrays, against plain backprop, and what does it cost in compute?

### A9 · CNN arithmetic and batch norm (8 points, 9 min)

A $3 \times 64 \times 64$ input goes through these layers (PyTorch conventions, no biases):

| Layer | Operation |
|---|---|
| L1 | conv 5 × 5, stride 2, padding 2, 3 → 32 channels |
| L2 | depthwise conv 3 × 3, stride 1, padding 2, dilation 2, 32 channels (`groups=32`) |
| L3 | pointwise conv 1 × 1, 32 → 64 channels |
| L4 | max-pool 2 × 2, stride 2 |
| L5 | conv 3 × 3, stride 2, padding 1, 64 → 128 channels |

**(a)** (3 points) Give the spatial size after each layer, and the receptive field and jump of one L5 output unit (in input pixels).

**(b)** (2 points) Count the weights and the multiply–accumulates (MACs) per image of L2 and L3 together. Compare with one ordinary dilated 3 × 3 conv from 32 to 64 channels with the same output size.

**(c)** (3 points) Batch norm in training mode, over the $m$ values $x_1..x_m$ of one feature: $\hat x_i = (x_i - \mu)/\sqrt{\sigma^2 + \epsilon}$ and $y_i = \gamma\hat x_i + \beta$, with the batch mean $\mu$ and the biased batch variance $\sigma^2$. Given $g_i = \partial L/\partial y_i$, derive $\partial L/\partial x_i$ in closed form. Show that $\sum_i \partial L/\partial x_i = 0$ and, for $\epsilon = 0$, that $\sum_i \hat x_i\,\partial L/\partial x_i = 0$. Give a one-sentence reason for each.

### A10 · Optimizers and normalization (8 points, 7 min)

**(a)** (3 points) Run Adam with $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 0$ and the same gradient $g \neq 0$ at every step. Show that with bias correction every step is exactly $-\alpha\,\mathrm{sign}(g)$. Without bias correction the step is $-\alpha\,r_t\,\mathrm{sign}(g)$ with $r_t = (1 - \beta_1^t)/\sqrt{1 - \beta_2^t}$. Compute $r_1$, $r_{10}$ and $r_{100}$. What does that mean for the first few hundred steps of a run without bias correction?

**(b)** (3 points) A weight matrix $W$ feeds straight into a batch norm, so $L(aW) = L(W)$ for every $a > 0$. Prove that $\langle\nabla L(W), W\rangle = 0$ and that $\nabla L(aW) = \nabla L(W)/a$. Show that plain SGD makes $\lVert W\rVert$ grow at every step, and explain why weight decay on $W$ then acts as a learning-rate schedule.

**(c)** (2 points) A paper uses decoupled weight decay in Loshchilov and Hutter's form, $\theta_t = \theta_{t-1} - \eta_t\big(\alpha\,\hat m_t/(\sqrt{\hat v_t} + \epsilon) + \lambda\,\theta_{t-1}\big)$, with $\alpha = 10^{-3}$, $\lambda = 10^{-4}$ and $\eta_t$ the schedule multiplier. Which `weight_decay` do you pass to `torch.optim.AdamW(params, lr=1e-3, ...)`? And why does `torch.optim.Adam(params, weight_decay=...)`, which adds L2 regularization to the gradient, regularize differently?

### A11 · Debugging by reading (8 points, 7 min)

This script trains a binary classifier on 5,000 features, with `EPOCHS = 30` and correct imports. It runs without an error. It has exactly **four bugs** that change the numbers it prints. For each one, give the line(s), the symptom you would see, and a one-line fix. (2 points each.)

```
 1  X, y = np.load("X.npy"), np.load("y.npy")      # (n, 5000) float64; (n,) int64 labels in {0, 1}
 2  Xc, yc = X - X.mean(0), y - y.mean()
 3  corr = np.abs(Xc.T @ yc) / (np.linalg.norm(Xc, axis=0) * np.linalg.norm(yc))
 4  X = X[:, np.argsort(-corr)[:100]]                # keep the 100 features most correlated with y
 5  idx = np.random.default_rng(0).permutation(len(X))
 6  tr, va = idx[: int(0.8 * len(X))], idx[int(0.8 * len(X)) :]
 7  mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
 8  Xtr, ytr = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32), torch.tensor(y[tr])
 9  Xva, yva = torch.tensor((X[va] - mu) / sd, dtype=torch.float32), torch.tensor(y[va])
10  model = nn.Sequential(nn.Linear(100, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 2))
11  opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
12  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
13  for epoch in range(EPOCHS):
14      model.train()
15      perm = torch.randperm(len(Xtr))
16      for i in range(0, len(Xtr), 128):
17          b = perm[i : i + 128]
18          loss = F.cross_entropy(model(Xtr[b]), ytr[b])
19          loss.backward()
20          opt.step()
21          sched.step()
22      with torch.no_grad():
23          acc = (model(Xva).argmax(1) == yva).float().mean().item()
24      print(f"epoch {epoch}: last batch loss {loss.item():.3f}, val acc {acc:.3f}")
```

### A12 · Design trade-offs (6 points, 6 min)

Answer each in two or three sentences, with numbers where they decide the question.

**(a)** (2 points) Linear regression with $d = 2{,}000$ standardized features ($\kappa(X) \approx 30$) on $n = 5\times10^8$ rows that stream from disk once a day. Choose between `np.linalg.lstsq` on the full matrix, accumulating $X^\top X$ and $X^\top y$ in one pass and solving with Cholesky, and SGD.

**(b)** (2 points) Regression on $n = 10^6$ tabular rows with 40 mixed numeric and categorical features, 15% of the values missing. Kernel ridge regression with an RBF kernel, or histogram gradient-boosted trees?

**(c)** (2 points) A 60-layer CNN with batch norm runs out of GPU memory at batch size 256. Compare activation checkpointing with gradient accumulation over two micro-batches of 128. Which one leaves the training computation exactly unchanged? What does each cost, and what changes for batch norm?

---

## Part B · Coding (100 points, 85 minutes)

Open [`exams/e1/exam.py`](exam.py). It has five stubs that raise `NotImplementedError`. Each docstring is the complete specification: shapes, dtypes, equations, edge cases and constraints. Write your code in that file; private helper functions are fine.

| Problem | Function | Weeks | Points | Minutes (guide) |
|---|---|---|---|---|
| B1 | `gp_posterior`: Gaussian-process regression with a stable Cholesky solve | 1, 2, 3 | 16 | 12 |
| B2 | `hessian_top_eigenpair`: the sharpness of a loss, by power iteration on Hessian-vector products | 1, 4, 5 | 18 | 14 |
| B3 | `bernoulli_mixture_em`: MAP-EM for a mixture of Bernoullis, in log space | 2, 3 | 20 | 16 |
| B4 | `fit_temperature`: temperature scaling by safeguarded Newton | 2, 4, 5 | 22 | 20 |
| B5 | `linear_cross_entropy`: a fused LM head + cross-entropy, forward and backward, in bounded memory | 1, 4, 5 | 24 | 23 |
| | **Total** | | **100** | **85** |

- **Grade yourself** with `python exams/e1/test_exam.py`. A problem scores its points times the share of its tests that pass, and the script prints the total. `python -m pytest exams/e1 -q -k b4` runs one problem's tests.
- **Allowed:** NumPy, SciPy and PyTorch, as imported at the top of `exam.py`, and Python's `help()`. **Not allowed:** notes, your weekly code, the web, AI assistants, and opening `test_exam.py` or `solutions/`.
- **Constraints count.** A few docstring constraints can't be measured by a test (for example "never call `inv`" in B1, or "never form the Hessian" in B2). When you grade yourself, read your code against them: [the answer key](../../solutions/exams/e1/answers.md#part-b-constraint-checks) lists them, and each broken one costs half that problem's points.
- **Strategy:** read all five docstrings first (5 minutes), and do them in order of confidence. A clean, correct solution to four problems beats five half-done ones. Test edge cases yourself in a scratch cell before you rerun the grader.

---

## After the exam: grading and the review week

1. **Grade.** Part A against the rubric, strictly. Part B with `python exams/e1/test_exam.py`, then the constraint checks. Write both scores in your journal.
2. **Pass (≥ 80 on both parts):** go on to [Week 6](../../weeks/w06/README.md). Still redo every question where you lost more than a third of its points, without notes, the following evening.
3. **Fail (< 80 on either part):** take a **review week** before Week 6, built from the questions you missed. Repeat it until you pass:
   - **List the misses:** every Part A question where you scored under 70% of its points, and every Part B problem under 80%.
   - **Map them to the weeks** with the table below. That gives the notes sections to re-read and the exercises to redo.
   - **Budget the week like any other (about 40 h):** about 50% re-learning (read the sections with a pen and rerun every code block), 30% redoing the listed exercises from blank stubs (`git stash` your old solutions first) and the debug drills, and 20% for that week's ✅ gate questions out loud, a one-page derivation sheet per missed topic, and the retake.
   - **Retake at the end of the week, under exam conditions.** Part A: the failed questions with the **retake variants** in [`answers.md`](../../solutions/exams/e1/answers.md#retake-variants) (new numbers; don't read the worked answers first), plus the questions you missed. Part B: save your attempt elsewhere, restore the blank file with `git checkout -- exams/e1/exam.py`, and redo the failed problems from scratch in their time guide.

| Item | Week | Notes sections to re-read | Exercises and drills to redo |
|---|---|---|---|
| A1 | 1 | §3, §6.1, §6.2, §6.3 | Ex 4 `lstsq_qr`; D2 `debug_linreg_gd` |
| A2 | 1, 4 | W1 §5, §5.3, §8; W4 §4.2 | W1 Ex 10 `matmul_backward`; W4 Ex 2 `softmax_backward` |
| A3 | 2 | §3.1, §3.3, §4 | Ex 9 `fit_logistic_newton` (Wald SEs) |
| A4 | 2 | §3.2, §3.3, §5.2, §5.3 | Ex 8–9; D2 `debug_logreg_stderr` |
| A5 | 2 | §7.1–§7.6 | Ex 3 `benjamini_hochberg`, Ex 4 `sample_size_per_arm`; D1 `debug_ab_peeking` |
| A6 | 3 | §3.1, §4.1–§4.4 | Ex 10 `svm_smo` |
| A7 | 3 | §5.1, §9.1, §9.2 | Ex 9 `xgb_best_split`, `TinyXGB`; D2 `debug_boosting` |
| A8 | 4 | §1, §2, §7.1–§7.5, §8 | Ex 5 `Value`, Ex 6–8; D2 `debug_deep_init` |
| A9 | 5 | §1–§3, §5.1–§5.2 | Ex 1 `receptive_field`, Ex 7 `conv2d_im2col`; CS231n A2 Q1 (batch-norm backward) |
| A10 | 5 | §5.4, §7.2, §7.3 | Ex 6 `AdamW` |
| A11 | 3, 4, 5 | W3 §8.2; W4 §3, §10; W5 §5.5, §8 | W3 D1 `debug_cv_leakage`; W5 D1 `debug_eval_mode`, D2 `debug_lr_schedule` |
| A12 | 1, 3, 4, 5 | W1 §6.4; W3 §3.2, §9.3; W4 §8; W5 §5.1 | W4 Ex 8 `checkpointed_backward` |
| B1 | 1, 2, 3 | W1 §3; W2 §2; W3 §3.2–§3.3 | W2 Ex 5 `mvn_logpdf`; W3 Ex 6 `kernel_ridge_loo` |
| B2 | 1, 4, 5 | W1 §4, §6.2; W4 §2; W5 §5.4 | W1 Ex 7 `power_iteration`; W4 Ex 5 `Value` |
| B3 | 2, 3 | W2 §4.2, §6.3; W3 §7 | W2 Ex 1 `log_sum_exp`, Ex 7 `MultinomialNB`; W3 Ex 7 `gmm_em` |
| B4 | 2, 4, 5 | W1 §6.3; W2 §5, §9.1; W4 §5.2 | W2 Ex 8–9; W4 Ex 3 `cross_entropy` |
| B5 | 1, 4, 5 | W1 §5.3; W4 §5.2, §6.4, §8; W5 §9.1 | W4 Ex 3 `cross_entropy`, Ex 4 `embedding_backward`; W5 Ex 2 |
