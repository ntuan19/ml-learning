# 📝 Exam 4 (final) · Beyond text, applied and production (Weeks 18–24, cumulative)

> **Phase 6: Applied and production** · 3 hours · closed notes · Part A written (100 points) + Part B coding (100 points) · pass mark **80% on each part** · taken on the Sunday of [Week 24](../../weeks/w24/README.md)

This is the final exam of the 24-week core. It checks the last seven weeks: diffusion and flow matching (Week 18), ViT, CLIP and VLMs (Week 19), prompting, embeddings and RAG (Week 20), agents and context engineering (Week 21), evals (Week 22), inference and serving (Week 23) and MLOps (Week 24). It also reaches back across the whole course: four questions and three coding problems lean on Weeks 1–17 (linear algebra, statistics, attention, FlashAttention, scaling laws, reward models and DPO). It is meant to be as hard as a final in a top graduate program, and fair: every question uses only ideas from the weeks' notes and exercises, and every coding problem states its full specification in its docstring.

## Instructions

- **Time.** 3 hours in one sitting, with a timer running. The guide is Part A **95 minutes** and Part B **85 minutes**. You may do the parts in either order and move time between them, but stop at 3:00.
- **Closed notes.** No notes, books, web, course files (other than this file and `exams/e4/exam.py`), your own weekly code, or AI assistants. For Part A you need pen, paper and a basic scientific calculator (no programmable or graphing calculator, no computer). For Part B you need an editor, a terminal and Python; Python's `help()` on library functions is allowed.
- **Show your work in Part A.** Each question gives its points and a time guide. A bare final number earns at most half the points: the rubric rewards the derivation, the setup and the reasoning, and gives partial credit for each step.
- **Part B is graded by tests.** Run `python exams/e4/test_exam.py` as often as you like; it prints your weighted score. Don't open `test_exam.py` (it contains reference implementations) or anything under `solutions/`.
- **Passing.** You pass when you score **at least 80/100 on Part A and at least 80/100 on Part B**. The parts are graded separately: a strong Part A doesn't make up for a weak Part B, or the other way round.
- **Grading.** After the timer stops, grade Part A with the rubric in [`solutions/exams/e4/answers.md`](../../solutions/exams/e4/answers.md) (strictly; better, swap with a study partner), and Part B with `python exams/e4/test_exam.py` plus the constraint checks. Then read [After the exam](#after-the-exam-grading-and-the-review-week).

**Useful values** (you may need some of them): $\ln 2 = 0.6931$, $\ln 10 = 2.3026$, $\log_2 3 = 1.5850$, $\log_2 5 = 2.3219$, $\log_2 6 = 2.5850$, $z_{0.95} = 1.6449$, $z_{0.975} = 1.9600$, $z_{0.80} = 0.8416$, $e^{-10} = 4.54\times10^{-5}$.

---

## Part A · Written (100 points, 95 minutes)

| Question | Topic | Weeks | Points | Minutes |
|---|---|---|---|---|
| A1 | DDPM by hand | 18 | 8 | 8 |
| A2 | Flow matching by hand, and FID | 18 | 9 | 9 |
| A3 | ViT cost, CLIP and SigLIP | 19 (4, 7) | 8 | 8 |
| A4 | Retrieval and RAG | 20 | 9 | 9 |
| A5 | What an agent loop costs | 21 | 7 | 6 |
| A6 | Eval statistics | 22 (2) | 9 | 9 |
| A7 | Serving and speculative decoding | 23 (10, 11) | 10 | 10 |
| A8 | Drift, CUSUM and the release gate | 24 (2) | 9 | 8 |
| A9 | *Cumulative:* from pretraining FLOPs to the serving bill | 7, 9, 11, 23 | 7 | 7 |
| A10 | *Cumulative:* Bradley–Terry from reward models to leaderboards | 2, 15, 22 | 7 | 7 |
| A11 | *Cumulative:* debugging by reading | 5, 9, 18, 24 | 8 | 7 |
| A12 | *Cumulative:* design trade-offs | 10, 13, 20, 23, 24 | 9 | 7 |
| | **Total** | | **100** | **95** |

### A1 · DDPM by hand (8 points, 8 min)

A DDPM with $T = 3$ steps has $\beta = (0.1, 0.2, 0.5)$, $\alpha_t = 1 - \beta_t$, $\bar\alpha_t = \prod_{s \le t}\alpha_s$, and $q(x_t \mid x_{t-1}) = \mathcal N(\sqrt{\alpha_t}\,x_{t-1}, \beta_t I)$.

**(a)** (2 points) Show by induction that $q(x_t \mid x_0) = \mathcal N(\sqrt{\bar\alpha_t}\,x_0, (1 - \bar\alpha_t)I)$. Give $\bar\alpha_1, \bar\alpha_2, \bar\alpha_3$ and the signal-to-noise ratio $\bar\alpha_3/(1 - \bar\alpha_3)$.

**(b)** (3 points) Derive the posterior $q(x_{t-1} \mid x_t, x_0) = \mathcal N(\tilde\mu_t, \tilde\beta_t I)$ by completing the square: give $\tilde\mu_t$ as a combination of $x_0$ and $x_t$, and $\tilde\beta_t$. Evaluate the two coefficients and $\tilde\beta_2$ at $t = 2$.

**(c)** (2 points) Substitute $x_0 = (x_t - \sqrt{1 - \bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$ to write $\tilde\mu_t$ in terms of $x_t$ and $\epsilon$. If the model's mean has the same form with $\epsilon_\theta$ and its variance is $\sigma_t^2$, the KL term of the bound is $w_t\lVert\epsilon - \epsilon_\theta\rVert^2$ plus a constant. Give $w_t$, evaluate it at $t = 2$ with $\sigma_2^2 = \tilde\beta_2$, and say what Ho et al.'s $L_\text{simple}$ does with it.

**(d)** (1 point) At $t = 3$ the network sees $x_t = 1.0$ (one coordinate) and predicts $\hat\epsilon = 0.5$. Give the implied $\hat x_0$ and the implied score $\nabla_x \log q(x_t)$.

### A2 · Flow matching by hand, and FID (9 points, 9 min)

Noise $x_0 \sim \mathcal N(0, I)$ at $t = 0$, data $x_1$ at $t = 1$, the straight conditional path $x_t = (1 - t)x_0 + t x_1$ with target $u = x_1 - x_0$.

**(a)** (2 points) With $L_\text{FM}(\theta) = \mathbb E_{t, x_t}\lVert v_\theta(x_t, t) - u_t(x_t)\rVert^2$, where $u_t(x) = \mathbb E[x_1 - x_0 \mid x_t = x]$, and $L_\text{CFM}(\theta) = \mathbb E_{t, x_0, x_1}\lVert v_\theta(x_t, t) - (x_1 - x_0)\rVert^2$, prove that $\nabla_\theta L_\text{CFM} = \nabla_\theta L_\text{FM}$.

**(b)** (3 points) One-dimensional data $x_1 \sim \mathcal N(m, s^2)$, independent of $x_0$. Derive the marginal velocity $u_t(x)$. Show that $u_0(x) = m - x$, and conclude what a single Euler step from $t = 0$ to $t = 1$ returns for *every* starting noise.

**(c)** (2 points) Take $m = 2$, $s = 0.5$ and start at $x_0 = 1$. Integrate with **two** Euler steps ($h = 0.5$) and compare with the exact ODE endpoint (use that the exact flow maps the noise quantile to the same data quantile). Where does the error come from?

**(d)** (2 points) Compute the Fréchet distance $d^2$ between $\mathcal N\big((0,0), \mathrm{diag}(1, 4)\big)$ and $\mathcal N\big((1,0), \mathrm{diag}(4, 1)\big)$. Then explain in two sentences why FID computed from 5,000 generated images is biased *upward* relative to 50,000, and why two papers' FIDs are comparable only with the same sample size and reference set.

### A3 · ViT cost, CLIP and SigLIP (8 points, 8 min)

**(a)** (2 points) ViT-B/16 has $L = 12$ layers, width $d = 768$ and MLP width $4d$. How many tokens does it process at $224 \times 224$ and at $384 \times 384$ (with a class token)? Counting per layer $24Nd^2$ FLOPs for the matmuls with weights and $4N^2d$ for the attention scores and the weighted sum, by what factor does a layer's forward cost grow from 224 to 384? What must you do to the learned position embeddings to fine-tune at 384?

**(b)** (3 points) A CLIP batch of $N = 2$ with already-normalized embeddings: images $u_1 = (1, 0)$, $u_2 = (0.6, 0.8)$; texts $v_1 = (0.6, 0.8)$, $v_2 = (0, 1)$ (pair $i$ is $u_i, v_i$); logit scale 10. Write the logit matrix, compute the image→text and text→image losses (each averaged over the batch) and the symmetric CLIP loss. Why are the two directions so different here?

**(c)** (2 points) Derive $\partial L / \partial \ell_{ij}$ for the symmetric loss in terms of the row-softmax $P$ and the column-softmax $P'$ of the logits $\ell$. Show that each row of $P - I$ sums to zero, and say which Week 4 result this is.

**(d)** (1 point) SigLIP initializes $t = 10$ and $b = -10$ and uses $-\frac1N\sum_{i,j}\log\sigma(z_{ij}(t\,x_i\cdot y_j + b))$. With random embeddings ($x_i\cdot y_j \approx 0$) and $N = 32{,}768$, compare the initial loss with $b = -10$ and with $b = 0$, and say why the bias matters.

### A4 · Retrieval and RAG (9 points, 9 min)

**(a)** (2 points) BM25's term factor is $\phi(f) = \dfrac{f(k_1 + 1)}{f + k_1(1 - b + b\,|d|/\text{avgdl})}$. Show that $\phi$ increases in $f$ and saturates, and give its limit. With $k_1 = 1.2$ and $b = 0.75$, compute the BM25 weight of a term with $f = 3$ in a document twice the average length, in a corpus of $N = 1000$ documents of which $\mathrm{df} = 10$ contain it (Lucene's $\mathrm{idf} = \ln(1 + \frac{N - \mathrm{df} + 0.5}{\mathrm{df} + 0.5})$).

**(b)** (3 points) A system returns $(d_3, d_7, d_1, d_9, d_2)$ for a query with graded judgments $d_1{:}\,2$, $d_2{:}\,1$, $d_5{:}\,1$. Compute recall@5 (relevant = grade > 0), MRR@5 and nDCG@5 with linear gain (BEIR's convention).

**(c)** (1 point) BM25 ranks $(a, b, c)$ and the dense retriever ranks $(c, a, d)$. Fuse them with reciprocal rank fusion, $k = 60$, and give the order. Why can RRF fuse raw scores from two retrievers that a convex combination $\lambda s_\text{BM25} + (1 - \lambda)s_\text{dense}$ could not without per-query normalization?

**(d)** (3 points) RAG with $K = 2$ retrieved documents, $p_\eta(z \mid x) = (0.5, 0.5)$, and a two-token answer with $p_\theta(y_1 \mid z), p_\theta(y_2 \mid z) = (0.9, 0.1)$ for $z_1$ and $(0.2, 0.8)$ for $z_2$. Compute the NLL under RAG-Sequence and under RAG-Token. Show that neither is always larger (give a second example), and derive the gradient of the RAG-Sequence NLL with respect to the retriever logits, $\partial(-\log p(y\mid x))/\partial s_z = p_\eta(z\mid x) - p(z \mid x, y)$. Evaluate it here and interpret the sign.

### A5 · What an agent loop costs (7 points, 6 min)

**(a)** (2 points) An agent re-sends its transcript on every step. The prefix (system prompt, tools, question) is $P = 4{,}000$ tokens; each of $N = 10$ steps generates $a = 200$ tokens and gets back an observation of $o = 800$ tokens. Derive the total input tokens $\sum_t I_t$. With prompt caching at write $1.25\times$ and read $0.1\times$ the input price (each request caches its whole input), show the billed input equals $1.25\,I_N + 0.1\sum_{t<N} I_t$ and compute it. Give the run's cost both ways at \$3 / M input and \$15 / M output tokens.

**(b)** (2 points) Clearing old tool results invalidates the cache after the first cleared message. With transcript $I$, stable prefix $p$, $C$ tokens cleared and $A = I - p - C$ tokens after the prefix kept, derive the break-even number of steps $S^*$ after which clearing is cheaper. Evaluate it for $I = 60{,}000$, $p = 4{,}000$ and $C = 40{,}000$, and for $C = 5{,}000$.

**(c)** (2 points) A task was run $n = 5$ times and succeeded $c = 3$ times. Give the unbiased estimate of pass^2 and the plug-in $(c/n)^2$. Prove the first is unbiased for $p^k$, and show the second is biased (in which direction?).

**(d)** (1 point) An email assistant reads the user's inbox, can fetch web pages, and can send email. Name the three legs of the lethal trifecta here and one design that breaks it.

### A6 · Eval statistics (9 points, 9 min)

**(a)** (2 points) An LLM judge and a human label 100 traces pass/fail: both pass 60, both fail 20, only the human passes 10, only the judge passes 10. Compute Cohen's $\kappa$. Then show with a second table (both pass 92, one each way 4 and 4, both fail 0) why percent agreement misleads.

**(b)** (2 points) On a labeled test set the judge has TPR = 0.9 and TNR = 0.8; on 1,000 unlabeled traces it passes 75%. Derive the Rogan–Gladen estimate of the true pass rate and compute it. Name the two sources of noise its interval must include.

**(c)** (3 points) Models A and B answer the same $n = 400$ questions: accuracies 70% and 74%; A right and B wrong on 20, A wrong and B right on 36. Compute the mean difference, the paired standard error, and $z$. Compare with the unpaired standard error (use $\hat p(1 - \hat p)/n$ for each model). Which conclusion is right, and why?

**(d)** (2 points) How many questions do you need to detect a 2-point difference with $\mathrm{Var}(d) = 0.14$ at two-sided $\alpha = 0.05$ and 80% power? If the questions come in clusters of 5 that share a passage, with intra-cluster correlation 0.3 for $d$, how many?

### A7 · Serving and speculative decoding (10 points, 10 min)

An 8.0 B-parameter model in bf16: 32 layers, 32 query heads, 8 KV heads, head dimension 128. One GPU with 80 GB ($80\times10^9$ bytes) of HBM at 3.35 TB/s and 989 TFLOP/s dense bf16; the server may use 90% of the memory.

**(a)** (2 points) Compute the KV-cache bytes per token and how many 4,096-token sequences fit next to the weights. How many would fit with full multi-head attention (32 KV heads)?

**(b)** (2 points) Estimate the arithmetic intensity of one decode step at batch $B$ (weights only) and the batch at which decode stops being memory-bound. Give the lower bound on time per step at $B = 1$. At $B = 64$ with 2,048 tokens of context each, how many bytes of KV cache does a step read, and what does that do to your bound?

**(c)** (3 points) A continuous-batching server spends $t(B) = t_0 + t_1B$ per decode step with $t_0 = 10$ ms and $t_1 = 0.1$ ms. Requests arrive at $\lambda = 20$ per second and each generates $n = 200$ tokens. Use Little's law to derive the steady-state batch $B$, then give TPOT and the time a request spends decoding. With at most 128 running requests, what is the largest sustainable arrival rate?

**(d)** (3 points) Prove that speculative sampling (accept $x \sim q$ with probability $\min(1, p(x)/q(x))$, otherwise resample from $\mathrm{norm}(\max(0, p - q))$) outputs exactly $p$. With acceptance rate $\alpha = 0.8$, $\gamma = 4$ drafted tokens and a draft costing $c = 0.1$ of a target pass, compute the expected tokens per target pass and the walltime speedup. Why does the speedup shrink at large batch sizes?

### A8 · Drift, CUSUM and the release gate (9 points, 8 min)

**(a)** (2 points) Show that $\mathrm{PSI} = \sum_b (q_b - p_b)\ln(q_b/p_b) = \mathrm{KL}(Q\Vert P) + \mathrm{KL}(P\Vert Q)$, and that a Gaussian mean shift of $\delta$ standard deviations gives $\mathrm{PSI} \approx \delta^2$. With 10 bins and $n = N = 2{,}000$ rows a side, the noise floor is $(B - 1)(1/n + 1/N)$: compute it, and say whether a 0.1 sd shift is detectable.

**(b)** (2 points) You run a KS test on each of 300 features every day at $\alpha = 0.01$. What is the probability of at least one false alarm on a day with no drift (tests independent), and the expected number? Apply Holm at family-wise level 0.05 to the five smallest p-values of another day, treating them as the whole family: $(0.0001, 0.004, 0.012, 0.03, 0.4)$. How many does Holm reject, and how many Bonferroni?

**(c)** (3 points) Derive the CUSUM allowance $k = \delta/2$ from the log-likelihood ratio of $\mathcal N(\delta, 1)$ against $\mathcal N(0, 1)$. Run the upper CUSUM $S^+_t = \max(0, S^+_{t-1} + x_t - k)$ with target 0, $k = 0.5$ and $h = 2$ on $x = (0.2, 1.0, 1.4, -0.3, 1.6, 0.9)$, and give the first alarm index (0-based, $S^+_t > h$).

**(d)** (2 points) A release gate compares challenger and champion on the same examples. Why paired, and why a one-sided bound? How many examples are needed to detect a 3-point gain with $\mathrm{Var}(d) = 0.10$ at one-sided $\alpha = 0.05$ and 80% power?

### A9 · *Cumulative:* from pretraining FLOPs to the serving bill (7 points, 7 min)

A dense decoder with $L = 24$ layers, width $d = 2048$, MLP width $4d$, full multi-head attention (16 heads of 128), and a tied 50,000-token embedding.

**(a)** (2 points) Count the parameters: the $12Ld^2$ blocks, the embedding, and the total $N$ (you may ignore biases and norms).

**(b)** (2 points) Train it compute-optimally (Chinchilla: $D \approx 20N$ tokens, with $N$ the total). Give $D$, the training FLOPs $C \approx 6ND$, and the wall-clock time on 64 GPUs at 989 TFLOP/s peak and 40% MFU. In one sentence: why do labs train such a model on far more than $20N$ tokens?

**(c)** (2 points) Give its KV-cache bytes per token in bf16, and the same with GQA using 4 KV heads. What did Week 11 say GQA costs in quality, and why is it usually worth it?

**(d)** (1 point) Give the memory-bound lower bound on the time per decoded token at batch 1 on the GPU of A7.

### A10 · *Cumulative:* Bradley–Terry from reward models to leaderboards (7 points, 7 min)

**(a)** (2 points) A reward model is trained with $-\log\sigma(r(x, y_w) - r(x, y_l))$. Give the gradient with respect to the margin $\Delta = r_w - r_l$, and explain why the rewards are identified only up to a per-prompt constant. Which matrix in a Bradley–Terry leaderboard fit is singular for the same reason, and along which direction?

**(b)** (2 points) A leaderboard has three models. A beat B in 6 of 10 battles, B beat C in 6 of 10, and A and C never met. Fit Bradley–Terry by maximum likelihood ($P(i \succ j) = \sigma(\theta_i - \theta_j)$): give $\theta_A - \theta_B$, $\theta_B - \theta_C$, the predicted $P(A \succ C)$, and the A–C gap in Elo points (scale 400, base 10).

**(c)** (3 points) Starting from the optimum of the KL-regularized objective, $\pi^*(y\mid x) \propto \pi_\text{ref}(y\mid x)e^{r(x, y)/\beta}$, derive the DPO loss and say why the partition function $Z(x)$ cancels. For $\beta = 0.1$, $\log\frac{\pi_\theta(y_w)}{\pi_\text{ref}(y_w)} = 2.0$ and $\log\frac{\pi_\theta(y_l)}{\pi_\text{ref}(y_l)} = -1.0$, compute the implicit reward margin, the loss and the weight $\sigma(-\text{margin})$ that scales this pair's gradient.

### A11 · *Cumulative:* debugging by reading (8 points, 7 min)

This script trains a DDPM noise predictor on standardized 2-D data and samples from it. `EpsNet` is an MLP with dropout that takes the time as a float in $[0, 1]$; imports are correct and it runs without an error. It has exactly **four bugs** that change the numbers it produces. For each one, give the line(s), the symptom you would see, and a one-line fix. (2 points each.)

```
 1  T = 1000
 2  betas = torch.linspace(1e-4, 0.02, T)
 3  abar = torch.cumprod(1 - betas, dim=0)
 4  model = EpsNet(dim=2, hidden=256, p_drop=0.1)            # model(x, t_float) -> eps, t_float in [0, 1]
 5  opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
 6  for step in range(20_000):
 7      x0 = data[torch.randint(0, len(data), (512,))]       # (512, 2), standardized
 8      t = torch.randint(0, T, (512,))
 9      eps = torch.randn_like(x0)
10      a = abar[t][:, None]
11      xt = a * x0 + (1 - a).sqrt() * eps
12      loss = F.mse_loss(model(xt, t / T), eps)
13      loss.backward()
14      opt.step()
15
16  @torch.no_grad()
17  def sample(n):
18      x = torch.randn(n, 2)
19      for t in reversed(range(T)):
20          tt = torch.full((n,), t)
21          eps_hat = model(x, tt)
22          mean = (x - betas[t] / (1 - abar[t]).sqrt() * eps_hat) / (1 - betas[t]).sqrt()
23          x = mean + (betas[t].sqrt() * torch.randn_like(x) if t > 0 else 0)
24      return x
```

### A12 · *Cumulative:* design trade-offs (9 points, 7 min)

Answer each in two to four sentences, with numbers where they decide the question.

**(a)** (3 points) You serve the model of A7. Choose between W4A16 (4-bit weights, bf16 activations) and W8A8 (INT8 weights and activations) for an interactive chatbot at batch 1–4, and for an offline batch job at batch 256. Argue from bytes moved per step, the roofline of Week 10, and which tensor cores each format uses.

**(b)** (2 points) A support assistant must answer from a product catalog of 2 million documents that changes daily. RAG with hybrid retrieval, or LoRA fine-tuning on the catalog? Give two reasons, and say what you would still fine-tune for.

**(c)** (2 points) A drift monitor on $10^6$ rows a day pages the on-call whenever a KS p-value is below 0.01. It pages every day, and the model's accuracy is unchanged. Explain why, and redesign the alert.

**(d)** (2 points) You build the evaluation set for a recommender whose rows are (user, item, time) events. Compare a random row split, a hash split on user id, and a time split. Which leak, which one answers "how will this do next month", and why not Python's `hash()`?

---

## Part B · Coding (100 points, 85 minutes)

Open [`exams/e4/exam.py`](exam.py). It has five stubs that raise `NotImplementedError`. Each docstring is the complete specification: shapes, dtypes, equations, edge cases and constraints. Write your code in that file; private helper functions are fine.

| Problem | Function | Weeks | Points | Minutes (guide) |
|---|---|---|---|---|
| B1 | `crossmodal_recall`: image↔text recall@K with several captions per image and pessimistic ties | 19, 20 | 14 | 12 |
| B2 | `ddim_sample`: the generalized DDIM sampler, from the ODE ($\eta = 0$) to DDPM ($\eta = 1$) | 2, 18 | 18 | 15 |
| B3 | `retrieval_release_gate`: nDCG@k per query, a paired bootstrap and a one-sided release decision | 20, 22, 24 | 20 | 17 |
| B4 | `gptq_quantize`: GPTQ's column-by-column rounding with Cholesky error feedback | 1, 23 | 22 | 19 |
| B5 | `paged_prefill_attention`: chunked-prefill GQA attention through a block table, with an online softmax | 7, 10, 11, 23 | 26 | 22 |
| | **Total** | | **100** | **85** |

- **Grade yourself** with `python exams/e4/test_exam.py`. A problem scores its points times the share of its tests that pass, and the script prints the total. `python -m pytest exams/e4 -q -k b4` runs one problem's tests.
- **Allowed:** NumPy, SciPy and PyTorch, as imported at the top of `exam.py`, the standard library, and Python's `help()`. **Not allowed:** notes, your weekly code, the web, AI assistants, and opening `test_exam.py` or `solutions/`.
- **Constraints count.** A few docstring constraints can't be measured by a test (for example "one pass over the blocks with an online softmax" in B5, or "no loop over output rows" in B4). When you grade yourself, read your code against them: [the answer key](../../solutions/exams/e4/answers.md#part-b-constraint-checks) lists them, and each broken one costs half that problem's points.
- **Strategy:** read all five docstrings first (5 minutes), and do them in order of confidence. B1 and B2 are the warm-up; B5 is the longest. A clean, correct solution to four problems beats five half-done ones. Test edge cases yourself in a scratch cell before you rerun the grader.

---

## After the exam: grading and the review week

1. **Grade.** Part A against the rubric, strictly. Part B with `python exams/e4/test_exam.py`, then the constraint checks. Write both scores in your journal.
2. **Pass (≥ 80 on both parts):** you have finished the 24-week core. Go on to [Week H1](../../weeks/h1/README.md). Still redo every question where you lost more than a third of its points, without notes, the following evening.
3. **Fail (< 80 on either part):** take a **review week** before Week H1, built from the questions you missed. Repeat it until you pass:
   - **List the misses:** every Part A question where you scored under 70% of its points, and every Part B problem under 80%.
   - **Map them to the weeks** with the table below. That gives the notes sections to re-read and the exercises to redo. A miss on a cumulative item (A9–A12, B2, B4, B5) sends you back to the early week too, not only to Weeks 18–24.
   - **Budget the week like any other (about 40 h):** about 50% re-learning (read the sections with a pen and rerun every code block), 30% redoing the listed exercises from blank stubs (`git stash` your old solutions first) and the debug drills, and 20% for those weeks' ✅ gate questions out loud, a one-page derivation sheet per missed topic, and the retake.
   - **Retake at the end of the week, under exam conditions.** Part A: the failed questions with the **retake variants** in [`answers.md`](../../solutions/exams/e4/answers.md#retake-variants) (new numbers; don't read the worked answers first). Part B: save your attempt elsewhere, restore the blank file with `git checkout -- exams/e4/exam.py`, and redo the failed problems from scratch in their time guide.

| Item | Weeks | Notes sections to re-read | Exercises and drills to redo |
|---|---|---|---|
| A1 | 18 | §2.1–§2.3, §3 | `ddpm_schedule`, `q_sample`, `q_posterior`, `convert_prediction`; D `debug_ddpm_sampler` |
| A2 | 18 | §4.1–§4.5, §6, §7 | `cfm_path`, `ode_solve`, `marginal_velocity`, `frechet_distance`; D `debug_cfm_batch` |
| A3 | 19, 4, 7 | W19 exercises' docstrings and papers (ViT, CLIP, SigLIP); W4 §5 (softmax VJP); W7 §4 | W19 `vit_forward_flops`, `interpolate_pos_embed`, `clip_loss`, `clip_loss_backward`, `siglip_loss` |
| A4 | 20 | §3.1–§3.2, §5, §6.1, §7.1–§7.3 | `bm25_weights`, `recall_at_k`, `mrr_at_k`, `ndcg_at_k`, `rrf_fuse`, `rag_nll`; D `debug_hybrid_fusion` |
| A5 | 21 | §5, §7, §8 | `loop_cost`, `clear_tool_results`, `pass_hat_k`; D `debug_prompt_cache` |
| A6 | 22, 2 | W22 §4.1–§4.4, §5.1–§5.3; W2 §7.3–§7.4 | `clustered_se`, `paired_diff`, `cohens_kappa`, `corrected_pass_rate`; D `debug_paired_bootstrap` |
| A7 | 23, 10, 11 | W23 §1, §3.1, §6.1–§6.2; W10 §1.1; W11 §6.1 | `operating_point`, `acceptance_rate`, `expected_tokens`, `speculative_speedup`, `speculative_verify` |
| A8 | 24, 2 | W24 §5.1–§5.4, §6, §8; W2 §7.5 | `psi`, `ks_2samp`, `cusum`, `promotion_gate` |
| A9 | 7, 9, 11, 23 | W7 §6; W9 §5.1; W11 §1.1–§1.3, §2.3, §2.8, §6.1; W23 §1 | W11 `param_counts`, `kv_cache_bytes`, `forward_flops`, `chinchilla_optimal`; W23 `serving_metrics` |
| A10 | 2, 15, 22 | W2 §5.1–§5.3; W15 §2, §6.1–§6.2; W22 §6.2 | W15 `bradley_terry_loss`, `kl_optimal_policy`, `dpo_loss`; W22 `bradley_terry` |
| A11 | 5, 9, 18, 24 | W5 §9.2, §11; W9 §1; W18 §2.1, §9; W24 §3.1 | W18 D `debug_ddpm_sampler`; W24 D `debug_serving_skew`; W5 D `debug_eval_mode` |
| A12 | 10, 13, 20, 23, 24 | W10 §1.1; W13 §5–§6; W20 §9; W23 §5, §8; W24 §2, §5.2, §9 | W23 `quantize_groupwise`, `fp8_e4m3_quantize`; W24 `stable_split`, `ks_2samp` |
| B1 | 19, 20 | W19 zero-shot and CLIP docstrings; W20 §6.1 | W19 `zero_shot_predict`; W20 `recall_at_k` |
| B2 | 18, 2 | W18 §2.2–§2.3, §3, §5–§6; W2 §2 | W18 `q_posterior`, `convert_prediction`, `ode_solve`, `sde_sample`; D `debug_ddpm_sampler` |
| B3 | 20, 22, 24 | W20 §6; W22 §4.3; W24 §8 | W20 `ndcg_at_k`; W22 `paired_diff`, D `debug_paired_bootstrap`; W24 `promotion_gate` |
| B4 | 1, 23 | W1 Cholesky and least squares sections; W23 §5.1 | W23 `quantize_groupwise`, `dequantize_groupwise`; D `debug_int8_linear` |
| B5 | 7, 10, 11, 23 | W7 §3, §8; W10 §3.2–§3.4; W11 §6.1; W23 §4.2 | W10 `online_logsumexp`, `merge_attention_states`, `flash_attention_forward`; W11 `gqa_attention`; W23 `PagedBlockManager`, `paged_attention_decode` |
