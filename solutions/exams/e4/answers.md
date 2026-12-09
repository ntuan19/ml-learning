# Exam 4 (final) · Answer key and grading rubric

Worked answers for [Part A](../../../exams/e4/exam.md#part-a--written-100-points-95-minutes), a rubric for each question, the constraint checks for Part B, and retake variants. Every number below was computed and checked in Python (NumPy, SciPy, PyTorch).

**How to grade Part A.** Grade each part against its rubric line. Give the points for a step when it is present and correct, even if a later step goes wrong; deduct once for an arithmetic slip and carry the wrong value forward (no double penalty). A bare final answer without the derivation it asks for earns at most half the points. Numeric answers within rounding of the key are correct. Pass: at least 80/100.

| Q | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 | A11 | A12 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Points | 8 | 9 | 8 | 9 | 7 | 9 | 10 | 9 | 7 | 7 | 8 | 9 | 100 |

---

## A1 · DDPM by hand (8)

**(a)** Assume $x_{t-1} = \sqrt{\bar\alpha_{t-1}}\,x_0 + \sqrt{1 - \bar\alpha_{t-1}}\,\epsilon'$. Then $x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon_t$ has mean $\sqrt{\alpha_t\bar\alpha_{t-1}}\,x_0 = \sqrt{\bar\alpha_t}\,x_0$ and, the two noises being independent, variance $\alpha_t(1 - \bar\alpha_{t-1}) + \beta_t = \alpha_t - \bar\alpha_t + 1 - \alpha_t = 1 - \bar\alpha_t$. The base case $t = 1$ is the definition. $\bar\alpha = (0.9, 0.72, 0.36)$ and $\mathrm{SNR}(3) = 0.36/0.64 = 0.5625$.

*Rubric (2):* 1 for the induction with the variance algebra; 1 for the three values and the SNR.

**(b)** As a function of $x_{t-1}$, $\log q(x_{t-1}\mid x_t, x_0) = -\frac{(x_t - \sqrt{\alpha_t}x_{t-1})^2}{2\beta_t} - \frac{(x_{t-1} - \sqrt{\bar\alpha_{t-1}}x_0)^2}{2(1 - \bar\alpha_{t-1})} + \text{const}$. The precision is $\frac{\alpha_t}{\beta_t} + \frac{1}{1 - \bar\alpha_{t-1}} = \frac{1 - \bar\alpha_t}{\beta_t(1 - \bar\alpha_{t-1})}$, so

$$\tilde\beta_t = \frac{1 - \bar\alpha_{t-1}}{1 - \bar\alpha_t}\beta_t,\qquad \tilde\mu_t = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1 - \bar\alpha_t}x_0 + \frac{\sqrt{\alpha_t}(1 - \bar\alpha_{t-1})}{1 - \bar\alpha_t}x_t.$$

At $t = 2$: $\sqrt{0.9}\cdot0.2/0.28 = 0.6776$ on $x_0$, $\sqrt{0.8}\cdot0.1/0.28 = 0.3194$ on $x_t$, and $\tilde\beta_2 = 0.1\cdot0.2/0.28 = 0.0714$.

*Rubric (3):* 1 for setting up the two Gaussian factors; 1 for $\tilde\beta_t$ and $\tilde\mu_t$; 1 for the three numbers.

**(c)** $\tilde\mu_t = \frac{1}{\sqrt{\alpha_t}}\big(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\epsilon\big)$. Two Gaussians with the same variance $\sigma_t^2$ have $\mathrm{KL} = \lVert\tilde\mu_t - \mu_\theta\rVert^2/(2\sigma_t^2)$, so

$$w_t = \frac{\beta_t^2}{2\sigma_t^2\,\alpha_t(1 - \bar\alpha_t)},\qquad w_2 = \frac{0.04}{2\cdot0.0714\cdot0.8\cdot0.28} = 1.25.$$

$L_\text{simple}$ drops $w_t$ (sets it to 1, with $t$ uniform). Relative to the bound this down-weights the small-$t$ terms (where $w_t$ is large and denoising is easy) and spends capacity on the harder, noisier steps; Ho et al. found it gives better samples.

*Rubric (2):* 1 for the $\epsilon$ form of the mean; 0.5 for $w_t$ and 1.25; 0.5 for what $L_\text{simple}$ does and why it helps.

**(d)** $\sqrt{\bar\alpha_3} = 0.6$, $\sqrt{1 - \bar\alpha_3} = 0.8$: $\hat x_0 = (1 - 0.8\cdot0.5)/0.6 = 1.0$ and the score is $-\hat\epsilon/\sigma = -0.625$.

*Rubric (1):* 0.5 each.

## A2 · Flow matching by hand, and FID (9)

**(a)** Expand both squares. The $\lVert v_\theta\rVert^2$ terms are identical, and the squared targets don't depend on $\theta$. The cross terms agree by the tower property: $\mathbb E[\langle v_\theta(x_t, t), x_1 - x_0\rangle] = \mathbb E\big[\langle v_\theta(x_t, t), \mathbb E[x_1 - x_0\mid x_t]\rangle\big] = \mathbb E[\langle v_\theta, u_t(x_t)\rangle]$. So $L_\text{CFM} - L_\text{FM}$ is a constant in $\theta$ (the conditional variance of the target), and the gradients are equal.

*Rubric (2):* 1 for the expansion; 1 for the conditional-expectation step and the conclusion.

**(b)** $x_t$ and $x_1 - x_0$ are jointly Gaussian: $\mathbb E[x_t] = tm$, $\mathrm{Var}(x_t) = (1 - t)^2 + t^2s^2$, $\mathbb E[x_1 - x_0] = m$, $\mathrm{Cov}(x_1 - x_0, x_t) = ts^2 - (1 - t)$. Gaussian conditioning gives

$$u_t(x) = m + \frac{ts^2 - (1 - t)}{(1 - t)^2 + t^2s^2}(x - tm).$$

At $t = 0$: $u_0(x) = m - x$. One Euler step with $h = 1$ gives $x + (m - x) = m$: every sample lands on the data mean. The velocity at $t = 0$ is a regression (an average over all the data the noise could go to), so one step can only return the average.

*Rubric (3):* 1 for the moments; 1 for $u_t$; 1 for $u_0$ and the collapse to the mean, with the reason.

**(c)** $x_{0.5} = 1 + 0.5(2 - 1) = 1.5$. At $t = 0.5$: variance $0.25 + 0.0625 = 0.3125$, covariance $0.125 - 0.5 = -0.375$, so $u = 2 - 1.2(1.5 - 1) = 1.4$ and $x_1 = 1.5 + 0.7 = 2.2$. The exact flow is $x_t = tm + \sqrt{(1 - t)^2 + t^2s^2}\,z$ with $z = x_0$, so $x_1 = m + sx_0 = 2.5$: an error of 0.3. The trajectory is curved (its spread isn't linear in $t$), and Euler follows the tangent, with $O(h)$ error. More steps, a higher-order solver (Heun) or straighter couplings (minibatch OT, rectification) reduce it.

*Rubric (2):* 1 for 2.2; 0.5 for 2.5; 0.5 for curvature and one remedy.

**(d)** The covariances commute, so $\mathrm{tr}\big((\Sigma_1^{1/2}\Sigma_2\Sigma_1^{1/2})^{1/2}\big) = \mathrm{tr}\,\mathrm{diag}(2, 2) = 4$ and $d^2 = 1 + 5 + 5 - 8 = 3$. Bias: with $n$ samples, $\lVert\hat\mu_1 - \mu_2\rVert^2$ is too large by about $\mathrm{tr}\,\Sigma/n$, and the trace-square-root term is concave in the covariance, so by Jensen its noisy estimate is too small on average. Both push $d^2$ up, by $O(1/n)$ with a large constant in 2048 dimensions. The reference statistics (which real images, how many, how they were resized) change what is measured, so FIDs are comparable only with the same $n$ and reference set.

*Rubric (2):* 1 for $d^2 = 3$; 1 for the bias argument (either term) and the comparability point.

## A3 · ViT cost, CLIP and SigLIP (8)

**(a)** $224/16 = 14$, so $196 + 1 = 197$ tokens; $384/16 = 24$, so $576 + 1 = 577$. Per layer: $24\cdot197\cdot768^2 + 4\cdot197^2\cdot768 = 2.91\times10^9$ and $24\cdot577\cdot768^2 + 4\cdot577^2\cdot768 = 9.19\times10^9$, a factor of **3.16** (against 2.93 for the token count; the attention share grows from 4% to 11%). The learned embeddings are a $14\times14$ grid: interpolate them in 2-D (bicubic) to $24\times24$ and keep the class token's embedding unchanged.

*Rubric (2):* 0.5 for the token counts; 1 for the factor; 0.5 for 2-D interpolation.

**(b)** $\ell = 10\,UV^\top = \begin{pmatrix}6 & 0\\ 10 & 8\end{pmatrix}$. Image→text, by rows: $\log(1 + e^{-6}) = 0.0025$ and $\log(1 + e^{2}) = 2.1269$, mean **1.0647**. Text→image, by columns: column 1 is $(6, 10)$ with target 1, $\log(1 + e^{4}) = 4.0181$; column 2 is $(0, 8)$, $\log(1 + e^{-8}) = 0.0003$; mean **2.0092**. CLIP loss $= (1.0647 + 2.0092)/2 = $ **1.5370**. Image 2 is closer to text 1 (cosine 1.0) than to its own caption (0.8). Seen from image 2 the gap is 2; seen from text 1, its own image scores 6 against image 2's 10, a gap of 4. The softmax is over different sets in the two directions, so the same hard negative costs differently.

*Rubric (3):* 1 for the logits; 1 for the two directional losses; 0.5 for 1.537; 0.5 for the explanation.

**(c)** $L = \frac12\big[\frac1N\sum_i \mathrm{CE}(\ell_{i,:}, i) + \frac1N\sum_j \mathrm{CE}(\ell_{:,j}, j)\big]$, so

$$\frac{\partial L}{\partial \ell_{ij}} = \frac{1}{2N}\big[(P_{ij} - \delta_{ij}) + (P'_{ij} - \delta_{ij})\big].$$

Each row of $P$ sums to 1 and each row of $I$ to 1, so the rows of $P - I$ sum to 0 (the columns of $P' - I$ too). It is Week 4's cross-entropy gradient $p - e_y$, applied twice. Here it is $\begin{pmatrix}-0.246 & 0.001\\ 0.466 & -0.220\end{pmatrix}$.

*Rubric (2):* 1 for the gradient; 0.5 for the zero sums; 0.5 for naming $p - e_y$.

**(d)** With $b = -10$: each positive costs $-\log\sigma(-10) \approx 10.0000$ and each negative $\log(1 + e^{-10}) \approx 4.54\times10^{-5}$, so the loss is $10 + 32{,}767\cdot4.54\times10^{-5} \approx$ **11.5**. With $b = 0$ every one of the $N^2$ pairs costs $\ln 2$, so the loss is $N\ln 2 = $ **22,713**, dominated by the negatives. The bias starts the model at the right prior (almost every pair is a negative), so the first steps aren't wasted pushing all $N^2$ logits down.

*Rubric (1):* 0.5 for both numbers; 0.5 for the reason.

## A4 · Retrieval and RAG (9)

**(a)** With $\Lambda = k_1(1 - b + b|d|/\text{avgdl})$, $\phi'(f) = \frac{(k_1 + 1)\Lambda}{(f + \Lambda)^2} > 0$, and $\phi \to k_1 + 1 = 2.2$ as $f \to \infty$: the 10th occurrence adds little. Here $1 - 0.75 + 1.5 = 1.75$, $\phi(3) = 3\cdot2.2/(3 + 2.1) = 1.2941$, $\mathrm{idf} = \ln(1 + 990.5/10.5) = \ln 95.33 = 4.5574$, weight **5.898**.

*Rubric (2):* 1 for monotone, saturating at $k_1 + 1$; 1 for 5.898.

**(b)** Recall@5 $= 2/3$ ($d_1, d_2$ found, $d_5$ missed). MRR@5 $= 1/3$ (first relevant at rank 3). $\mathrm{DCG} = 2/\log_2 4 + 1/\log_2 6 = 1 + 0.3869 = 1.3869$; $\mathrm{IDCG} = 2/1 + 1/\log_2 3 + 1/\log_2 4 = 3.1309$; nDCG@5 $=$ **0.4430**.

*Rubric (3):* 0.5 recall; 0.5 MRR; 1 for DCG; 1 for IDCG and nDCG.

**(c)** $a$: $1/61 + 1/62 = 0.03252$; $c$: $1/63 + 1/61 = 0.03227$; $b$: $1/62 = 0.01613$; $d$: $1/63 = 0.01587$. Order $a, c, b, d$. RRF uses only ranks, so it doesn't care that BM25 scores are unbounded and query-dependent while cosines live in $[-1, 1]$; a convex combination needs both on one scale, so you z-score (or min-max) each retriever's scores per query first.

*Rubric (1):* 0.5 for the order; 0.5 for the reason.

**(d)** RAG-Sequence: $p = 0.5\cdot0.09 + 0.5\cdot0.16 = 0.125$, NLL $= 2.079$. RAG-Token: $p = (0.55)(0.45) = 0.2475$, NLL $= 1.396$. With $(0.9, 0.9)$ and $(0.1, 0.1)$ instead, Sequence gives $0.41$ and Token $0.25$, so the order flips: neither dominates. With $L_z = p_\theta(y\mid x, z)$ and $p_z = \mathrm{softmax}(s)_z$,

$$\frac{\partial}{\partial s_z}\Big(-\log\sum_{z'}p_{z'}L_{z'}\Big) = -\frac{\sum_{z'}L_{z'}p_{z'}(\delta_{zz'} - p_z)}{p(y\mid x)} = p_z - \underbrace{\frac{p_zL_z}{p(y\mid x)}}_{p(z\mid x, y)}.$$

The posterior is $(0.045, 0.08)/0.125 = (0.36, 0.64)$, so the gradient is $(0.14, -0.14)$. Gradient descent raises the score of document 2, which explains the answer better, and lowers document 1: the retriever learns from the generator without retrieval labels.

*Rubric (3):* 1 for both NLLs; 0.5 for the counterexample; 1 for the derivation; 0.5 for the numbers and the interpretation.

## A5 · What an agent loop costs (7)

**(a)** $I_t = P + (t - 1)(a + o)$, so $\sum_t I_t = NP + (a + o)\frac{N(N - 1)}{2} = 40{,}000 + 45{,}000 = $ **85,000**. With caching, step 1 writes $I_1$ at $w$, and step $t$ reads the $I_{t-1}$ cached tokens at $r$ and writes $I_t - I_{t-1}$ at $w$; the writes telescope: $B = wI_N + r\sum_{t<N}I_t = 1.25\cdot13{,}000 + 0.1\cdot72{,}000 = $ **23,450**. Cost: uncached $85{,}000\cdot\$3/\text{M} + 2{,}000\cdot\$15/\text{M} = \$0.285$; cached $\$0.070 + \$0.030 = \$0.100$.

*Rubric (2):* 1 for the quadratic sum; 0.5 for the telescoping; 0.5 for both costs.

**(b)** Over the next $S$ steps, not clearing costs $SrI$. Clearing costs one rewrite of the changed suffix, $rp + wA$, then $(S - 1)r(I - C)$. The difference is $SrC - (w - r)A$, so clearing pays after $S^* = \frac{(w - r)A}{rC}$. For $C = 40{,}000$: $A = 16{,}000$, $S^* = 4.6$ (pays from the 5th step). For $C = 5{,}000$: $A = 51{,}000$, $S^* = 117$, so it practically never pays: clear rarely, and in large batches.

*Rubric (2):* 1 for the derivation; 1 for both numbers.

**(c)** $\binom32/\binom52 = 3/10 = 0.30$; plug-in $0.36$. Unbiased: $\binom ck/\binom nk = \binom nk^{-1}\sum_{|S| = k}\prod_{i\in S}X_i$ (the share of $k$-subsets that are all successes), and for $k$ distinct independent trials $\mathbb E\prod X_i = p^k$. The plug-in is biased **up**: $\mathbb E[(c/n)^2] = p^2 + p(1 - p)/n$ (and $x^k$ is convex, so Jensen gives the same direction for every $k$).

*Rubric (2):* 0.5 for both numbers; 1 for the proof; 0.5 for the direction of the bias.

**(d)** Private data (the inbox), untrusted content (web pages and incoming emails, which can carry prompt injections), and an exfiltration channel (sending email, or fetching a URL with data in it). Break one leg per session: for example, no web fetch, and sending only to the user or only after a human confirms; or a quarantined reader model that sees untrusted text but has no tools and returns only structured fields.

*Rubric (1):* 0.5 for the three legs; 0.5 for a design that removes one.

## A6 · Eval statistics (9)

**(a)** $p_o = 0.80$. Both raters pass 70%, so $p_e = 0.7^2 + 0.3^2 = 0.58$ and $\kappa = 0.22/0.42 = $ **0.524**. In the second table $p_o = 0.92$, but $p_e = 0.96^2 + 0.04^2 = 0.9232$, so $\kappa = -0.042$. The 92% comes from prevalence alone, and the two never agree on a single failure, which is the only thing the judge is for.

*Rubric (2):* 1 for 0.524; 1 for the second κ and the explanation.

**(b)** $p_\text{obs} = \mathrm{TPR}\,\theta + (1 - \mathrm{TNR})(1 - \theta)$, so $\hat\theta = \frac{p_\text{obs} + \mathrm{TNR} - 1}{\mathrm{TPR} + \mathrm{TNR} - 1} = 0.55/0.7 = $ **0.786**. Its interval must include the noise in TPR and TNR (a finite labeled set) and in $p_\text{obs}$ (a finite unlabeled sample): bootstrap both.

*Rubric (2):* 1 for the derivation; 0.5 for 0.786; 0.5 for both noise sources.

**(c)** $d \in \{+1: 36, -1: 20, 0: 344\}$, so $\bar d = 16/400 = 0.04$. $\mathrm{Var}(d) = (56 - 400\cdot0.04^2)/399 = 0.1387$, paired SE $= \sqrt{0.1387/400} = 0.0186$, $z = 2.15$ ($p \approx 0.03$). Unpaired: $\sqrt{(0.21 + 0.1924)/400} = 0.0317$, $z = 1.26$. The paired test is right: both models answer the same questions, so their scores are positively correlated, and $\mathrm{Var}(b - a) = \mathrm{Var}\,a + \mathrm{Var}\,b - 2\,\mathrm{Cov}$; the unpaired SE ignores the covariance and overstates the noise.

*Rubric (3):* 1 for the paired SE and $z$ (ddof 0 gives 0.0186 too); 1 for the unpaired SE and $z$; 1 for the reason.

**(d)** $n = (1.96 + 0.8416)^2\cdot0.14/0.02^2 = 7.849\cdot350 = 2{,}747.1$, rounded up to **2,748** questions. The design effect is $1 + (m - 1)\rho = 1 + 4\cdot0.3 = 2.2$, so $2{,}747.1\cdot2.2 = 6{,}043.7$, that is **6,044** questions (about 1,209 passages).

*Rubric (2):* 1 each. Accept 2,747 or 2,748, and 6,044 to 6,046 (rounding up before or after multiplying by the design effect).

## A7 · Serving and speculative decoding (10)

**(a)** $2\,(K, V)\times32\text{ layers}\times8\times128\times2\text{ bytes} = $ **131,072 B** (128 KiB) per token. Usable memory $0.9\cdot80 - 16 = 56$ GB; a 4,096-token sequence needs $536.9$ MB, so **104** sequences fit. With 32 KV heads, four times fewer: **26**.

*Rubric (2):* 1 for the bytes per token; 1 for 104 and 26.

**(b)** A step at batch $B$ does $\approx 2NB = 1.6\times10^{10}B$ FLOPs and reads the $1.6\times10^{10}$ bytes of weights once: an intensity of about $B$ FLOP/byte. The ridge is $989/3.35 = 295$, so decode is memory-bound up to $B \approx 295$. At $B = 1$ a step takes at least $16/3.35 = 4.8$ ms (at most 209 tokens/s). At $B = 64$ with 2,048 tokens each, the step also reads $64\cdot2048\cdot131{,}072 = 17.2$ GB of KV cache, more than the weights, so the bound becomes $33.2/3.35 = 9.9$ ms. KV reads grow with the batch, so batching doesn't raise their intensity, and at long context the ridge is never reached.

*Rubric (2):* 1 for the intensity and the ridge; 0.5 for 4.8 ms; 0.5 for 17.2 GB and its effect.

**(c)** Little's law: $B = \lambda\times(\text{time running}) = \lambda n\,t(B) = \lambda n(t_0 + t_1B)$, so $B = \frac{\lambda nt_0}{1 - \lambda nt_1} = \frac{40}{0.6} = $ **66.7**. TPOT $= 10 + 6.67 = $ **16.7 ms**, and each request decodes for $200\cdot16.7\text{ ms} = $ **3.33 s**. At most 128 running: $\lambda_\text{max} = 128/(200\cdot(10 + 12.8)\text{ ms}) = 128/4.56 = $ **28.1** requests per second. Beyond that the queue grows without bound.

*Rubric (3):* 1 for the derivation; 1 for $B$, TPOT and the latency; 1 for the maximum rate.

**(d)** Let $\beta = \sum_x\min(p, q)$. Then $P(\text{out} = x) = q(x)\min\big(1, \frac{p(x)}{q(x)}\big) + (1 - \beta)\frac{\max(0, p(x) - q(x))}{\sum_y\max(0, p(y) - q(y))}$. Because $\sum_y\max(0, p - q) = 1 - \beta$, this is $\min(p, q) + \max(0, p - q) = p(x)$. Expected tokens per pass: $\frac{1 - \alpha^{\gamma+1}}{1 - \alpha} = \frac{1 - 0.8^5}{0.2} = $ **3.36**; speedup $3.36/(\gamma c + 1) = 3.36/1.4 = $ **2.40**. At large batch the target is already compute-bound: verifying $\gamma + 1$ tokens per sequence costs about $\gamma + 1$ times the FLOPs, no longer free, and rejected drafts waste that compute.

*Rubric (3):* 1.5 for the proof; 1 for both numbers; 0.5 for the large-batch reason.

## A8 · Drift, CUSUM and the release gate (9)

**(a)** $\sum(q - p)\ln\frac qp = \sum q\ln\frac qp + \sum p\ln\frac pq = \mathrm{KL}(Q\Vert P) + \mathrm{KL}(P\Vert Q)$. For $\mathcal N(\delta, 1)$ against $\mathcal N(0, 1)$, $\ln\frac{q}{p} = \delta x - \delta^2/2$, whose mean under $Q$ is $\delta^2/2$; by symmetry both KLs are $\delta^2/2$, so PSI $\approx \delta^2$ (fine bins). Noise floor $9\cdot(1/2000 + 1/2000) = $ **0.009**. A 0.1 sd shift gives PSI $\approx 0.01$ (a little less with 10 bins): about the noise floor, so it isn't reliably detectable at this $n$.

*Rubric (2):* 1 for the identity and $\delta^2$; 1 for the floor and the conclusion.

**(b)** $1 - 0.99^{300} = $ **0.951**, and 3 false alarms a day on average. Holm compares the sorted p-values with $0.05/5, 0.05/4, 0.05/3, 0.05/2, 0.05 = 0.01, 0.0125, 0.0167, 0.025, 0.05$: $0.0001$, $0.004$ and $0.012$ pass, then $0.03 > 0.025$ stops it. **3** rejections. Bonferroni ($0.01$) rejects **2**.

*Rubric (2):* 1 for 0.951 and 3; 1 for Holm 3 and Bonferroni 2.

**(c)** $\ell(x) = \ln\frac{\varphi(x - \delta)}{\varphi(x)} = \delta x - \delta^2/2 = \delta(x - \delta/2)$. Page's rule accumulates the LLR, restarts at 0 when it goes negative, and alarms at a threshold. Dividing by $\delta$ gives $S_t = \max(0, S_{t-1} + x_t - \delta/2)$, so $k = \delta/2$ and $h = (\text{LLR threshold})/\delta$. The run: $S^+ = (0, 0.5, 1.4, 0.6, 1.7, 2.1)$, first alarm at index **5**.

*Rubric (3):* 1.5 for the derivation; 1 for the trajectory; 0.5 for index 5.

**(d)** Paired, because the same examples are hard for both models: $\mathrm{Var}(d)$ removes that shared variance and is far smaller than $\mathrm{Var}(a) + \mathrm{Var}(b)$. One-sided, because only "the challenger is worse" should block a release; a two-sided bound spends half of $\alpha$ on the wrong tail. $n = (1.6449 + 0.8416)^2\cdot0.10/0.03^2 = $ **687**.

*Rubric (2):* 0.5 paired; 0.5 one-sided; 1 for 687.

## A9 · *Cumulative:* from pretraining FLOPs to the serving bill (7)

**(a)** $12\cdot24\cdot2048^2 = 1.208\times10^9$; embedding $50{,}000\cdot2048 = 1.02\times10^8$; total $N = 1.31\times10^9$.

*Rubric (2):* 1 for the blocks; 1 for the embedding and the total.

**(b)** $D = 20N = 2.62\times10^{10}$ tokens; $C = 6ND = 2.06\times10^{20}$ FLOPs; time $= 2.06\times10^{20}/(64\cdot989\times10^{12}\cdot0.4) = 8{,}140$ s $\approx$ **2.3 h**. Chinchilla minimizes *training* compute; inference cost grows with $N$ and is paid for every token served, so a smaller model trained on far more tokens reaches the same loss and is cheaper over its lifetime.

*Rubric (2):* 1 for $D$ and $C$; 0.5 for the time; 0.5 for the over-training reason.

**(c)** $2\cdot L\cdot d\cdot2 = 2\cdot24\cdot2048\cdot2 = $ **196,608 B** per token; with 4 KV heads (of 16) it is **49,152 B**. Week 11: GQA costs little quality (close to MHA, much better than MQA), and decode is memory-bound, with KV reads and capacity dominating at long context and large batch, so a 4× smaller cache buys about 4× more sequences and less time per step.

*Rubric (2):* 1 for both numbers; 1 for the quality and memory-bound argument.

**(d)** $2.62\times10^9\text{ B}/3.35\times10^{12}\text{ B/s} = $ **0.78 ms** per token (at most about 1,280 tokens/s).

*Rubric (1).*

## A10 · *Cumulative:* Bradley–Terry from reward models to leaderboards (7)

**(a)** $\frac{\partial}{\partial\Delta}[-\log\sigma(\Delta)] = -(1 - \sigma(\Delta)) = -\sigma(-\Delta)$: pairs that are already ranked right get almost no gradient. The loss depends only on differences, so $r(x, y) + c(x)$ gives the same loss for any $c$; the per-prompt offset isn't identified. In a leaderboard fit, the Hessian $X^\top WX$ of the BT log-likelihood is singular along the all-ones direction (shift every rating together); you pin the mean, or take a minimum-norm Newton step.

*Rubric (2):* 1 for the gradient; 1 for the identification argument and the all-ones direction.

**(b)** The comparison graph is a path, so each edge is fitted on its own: $\theta_A - \theta_B = \mathrm{logit}(0.6) = \ln 1.5 = 0.4055$, and the same for $\theta_B - \theta_C$. $P(A \succ C) = \sigma(0.811) = $ **0.692**, a gap of $0.811\cdot400/\ln 10 = $ **141** Elo points. Transitivity is the model's assumption, not evidence: no battle supports it.

*Rubric (2):* 1 for the two differences; 0.5 for 0.692; 0.5 for 141.

**(c)** Taking logs of the optimum gives $r(x, y) = \beta\log\frac{\pi^*(y\mid x)}{\pi_\text{ref}(y\mid x)} + \beta\log Z(x)$. Plug it into Bradley–Terry: $P(y_w \succ y_l) = \sigma\big(\beta\log\frac{\pi(y_w)}{\pi_\text{ref}(y_w)} - \beta\log\frac{\pi(y_l)}{\pi_\text{ref}(y_l)}\big)$. $Z(x)$ cancels because both responses answer the same $x$. So $L_\text{DPO} = -\log\sigma(\beta(\Delta_w - \Delta_l))$. Margin $= 0.1\cdot(2 - (-1)) = $ **0.3**; loss $= -\log\sigma(0.3) = $ **0.554**; the gradient is $-\beta\,\sigma(-0.3)(\nabla\log\pi(y_w) - \nabla\log\pi(y_l))$ with $\sigma(-0.3) = $ **0.426**.

*Rubric (3):* 1 for the reward in terms of the policy; 1 for the loss and why $Z$ cancels; 1 for the three numbers.

## A11 · *Cumulative:* debugging by reading (8)

Two points per bug: 1 for the line and the fix, 1 for a plausible symptom.

1. **Line 11, missing square root.** `a * x0` must be `a.sqrt() * x0`. The training inputs then don't follow $q(x_t\mid x_0)$, which the sampler (line 22) assumes. Intermediate steps carry too little signal ($\bar\alpha < \sqrt{\bar\alpha}$), so the model learns the wrong denoiser and samples come out shrunk toward 0, with the wrong spread. *Fix:* `xt = a.sqrt() * x0 + (1 - a).sqrt() * eps`.
2. **Lines 13–14, no `opt.zero_grad()`.** Gradients accumulate across steps, so the effective step grows without bound: the loss stalls or blows up after a promising start. *Fix:* `opt.zero_grad(set_to_none=True)` before `loss.backward()`.
3. **Line 21, training/serving skew.** The model was trained on `t / T` in $[0, 1]$ but is sampled with integer `t` up to 999. Its time input is far out of range, so it denoises as if every step were extreme: garbage or blob-like samples, although the training loss looked fine. *Fix:* `eps_hat = model(x, tt / T)`.
4. **Lines 16–18, no `model.eval()`.** Dropout stays on during sampling: 1,000 noisy $\hat\epsilon$ evaluations add noise every step, and samples are worse and less reproducible than the validation loss suggests (`no_grad` does not switch dropout off). *Fix:* `model.eval()` at the start of `sample`, then `model.train()` afterwards.

Not bugs: line 22 is the correct $\epsilon$-form of $\tilde\mu_t$; line 23 uses $\sigma_t^2 = \beta_t$, one of DDPM's two valid choices; `t` in $0..T-1$ indexes `abar` consistently in both loops.

## A12 · *Cumulative:* design trade-offs (9)

**(a)** *Batch 1–4:* decode is memory-bound (intensity $\approx B \ll 295$), so the time per step follows weight bytes: W4A16 reads about 4 GB (plus scales) against 8 GB for W8A8, so it is about 2× faster. *Batch 256:* the step moves toward compute-bound (4-bit weights raise the intensity a further 4×). W8A8 runs INT8 tensor cores at about 2× the bf16 rate, while W4A16 dequantizes to bf16 and gets no compute speedup (plus dequantization overhead), so W8A8 (or FP8) wins. At long context the KV cache dominates either way; quantize it too.
*Rubric (3):* 1 for low load with bytes; 1 for high load with tensor cores; 1 for numbers or the roofline argument.

**(b)** RAG: a daily change is a nightly re-index, not a retraining run. Answers can cite the document, so they are checkable and fresh, and fine-tuning injects facts unreliably (it encourages confident, stale answers). Fine-tune (LoRA) for what doesn't change daily: format, tone, tool use and refusal behavior, or the embedding model and reranker on in-domain query–document pairs.
*Rubric (2):* 1 for two reasons; 1 for what to fine-tune.

**(c)** The KS p-value depends on $\sqrt{n_\text{eff}}\,D$. With $n_\text{eff} = 5\times10^5$, $p < 0.01$ needs only $D \approx 1.63/\sqrt{5\times10^5} = 0.0023$, a harmless shift; and with many features, $1 - 0.99^F$ false alarms come on top. Redesign: threshold an effect size (PSI > 0.25 or KS $D$ > 0.05) above the noise floor; require persistence (CUSUM over days); correct across features (Holm); weight by feature importance; page only on performance (labels when they arrive, CBPE meanwhile) and send the rest to a dashboard or ticket.
*Rubric (2):* 1 for why it fires; 1 for an effect-size and persistence redesign.

**(d)** A random row split puts the same user's events (and future events) in both train and test: optimistic and leaky. A hash on user id keeps users disjoint and is stable and nested, but answers "how will this do on new users". A time split (train before a cutoff, test after) answers "next month" and removes future leakage; you can combine it with user grouping. Python's `hash()` of a string is salted per process (`PYTHONHASHSEED`), so the split would change on every run: use `sha256(salt:key)`.
*Rubric (2):* 1 for the three splits; 1 for the time-split answer and `hash()`.

---

## Part B constraint checks

The tests measure correctness, edge cases, stability and dtypes. When you grade yourself, also read your code against these constraints, which the tests can't see. Each broken one costs **half that problem's points**, applied after the test score.

| Problem | Check by reading |
|---|---|
| B1 | No Python loop over images or captions. |
| B2 | The loop is over timesteps only (one model call and at most one noise draw per step are also tested). |
| B3 | The bootstrap is one `integers(0, n, size=(n_boot, n))` draw and a vectorized mean, with no loop over draws; it resamples query indices into the *paired* differences. |
| B4 | A loop over input columns only, never over output rows. |
| B5 | One pass over the KV blocks with a running max, normalizer and accumulator; no gather of the whole context into one tensor; no loop over queries or heads. |

The reference solutions are in [`exam.py`](exam.py), each key line commented.

---

## Retake variants

For the review-week retake: same questions, new numbers. Work them under the time guide, then check the final values below and grade with the rubric above.

- **A1'.** $\beta = (0.2, 0.3, 0.4)$; at $t = 3$, $x_t = 1.0$, $\hat\epsilon = 0.5$. → $\bar\alpha = (0.8, 0.56, 0.336)$, SNR 0.506; at $t = 2$ coefficients 0.6098 ($x_0$) and 0.3803 ($x_t$), $\tilde\beta_2 = 0.1364$, $w_2 = 1.071$; $\hat x_0 = 1.022$, score $-0.614$.
- **A2'.** $m = 1$, $s = 2$, $x_0 = 0.5$. → $u_0(x) = 1 - x$; two Euler steps give 0.75, then 1.40, against the exact 2.0. Fréchet distance between $\mathcal N((0,0), \mathrm{diag}(1, 9))$ and $\mathcal N((0,2), \mathrm{diag}(9, 1))$: $4 + 10 + 10 - 12 = 12$.
- **A3'.** ViT-B/14 at 224 and 336 → 257 and 577 tokens, per-layer cost ratio 2.39. CLIP with $u = ((1,0), (0,1))$, $v = ((0,1), (0.6,0.8))$, scale 5 → logits $\begin{pmatrix}0 & 3\\ 5 & 4\end{pmatrix}$, image→text 2.181, text→image 2.660, CLIP 2.420. SigLIP at $N = 4096$: $b = 0$ gives 2,839; $b = -10$ gives 10.19.
- **A4'.** $f = 2$ in a document half the average length, $N = 10{,}000$, $\mathrm{df} = 100$ → $\phi = 1.600$, idf 4.600, weight 7.361. Ranking $(d_2, d_4, d_1, d_8, d_5)$ with $d_1{:}\,3$, $d_5{:}\,1$, $d_6{:}\,2$ → recall 2/3, MRR 1/3, nDCG 0.396. RRF of $(a, b, c, d)$ and $(d, c, a)$ → $a, d, c, b$. RAG with prior $(0.7, 0.3)$ and token probabilities $(0.5, 0.6)$, $(0.9, 0.2)$ → Sequence NLL 1.332, Token NLL 1.212, retriever gradient $(-0.0955, +0.0955)$.
- **A5'.** $P = 6{,}000$, $a = 100$, $o = 400$, $N = 12$ → 105,000 input tokens, 23,725 billed with caching, \$0.333 against \$0.089. $I = 50{,}000$, $p = 5{,}000$: $C = 30{,}000$ → $S^* = 5.75$; $C = 3{,}000$ → 161. $n = 8$, $c = 6$, $k = 3$ → 0.357 against the plug-in 0.422.
- **A6'.** Both pass 50, both fail 30, human-only 12, judge-only 8 → κ = 0.584. TPR 0.85, TNR 0.9, raw 0.60 → 0.667. $n = 500$, accuracies 60% and 65%, discordant 30 and 55 → diff 0.05, paired SE 0.0183 ($z = 2.73$), unpaired 0.0306 ($z = 1.63$). MDE 3 points with $\mathrm{Var}(d) = 0.2$ → 1,745; clusters of 4 with $\rho = 0.2$ → 2,791.
- **A7'.** 3.0 B params, 28 layers, 8 KV heads of 128, 8,192-token sequences, same GPU → 114,688 B per token, 70 sequences (23 with 24 KV heads); 1.79 ms per step at $B = 1$, and at $B = 64$ with 2,048 tokens the KV read is 15.0 GB (bound 6.28 ms). $t_0 = 8$ ms, $t_1 = 0.05$ ms, $\lambda = 30$, $n = 300$, max 256 → $B = 130.9$, TPOT 14.5 ms, latency 4.36 s, max rate 41.0/s. $\alpha = 0.7$, $\gamma = 3$, $c = 0.05$ → 2.53 tokens per pass, speedup 2.20.
- **A8'.** 20 bins, $n = N = 1{,}000$ → floor 0.038. 500 features at $\alpha = 0.005$ → 0.918, 2.5 a day. Holm on $(0.001, 0.009, 0.011, 0.02, 0.3)$ at 0.05 → 4 rejections, Bonferroni 2. CUSUM with $k = 0.5$, $h = 1.5$ on $(0.6, 0.9, -0.2, 1.3, 0.8, 1.1)$ → $(0.1, 0.5, 0, 0.8, 1.1, 1.7)$, alarm at index 5. Gate for 2 points with $\mathrm{Var}(d) = 0.08$ → 1,237.
- **A9'.** $L = 32$, $d = 4096$, tied 128,000 vocabulary, 128 GPUs, GQA with 8 KV heads → $6.44\times10^9 + 5.24\times10^8 = 6.97\times10^9$ parameters, $D = 1.39\times10^{11}$, $C = 5.82\times10^{21}$, 32.0 h; KV 524,288 B (MHA) and 131,072 B (GQA); 4.16 ms per token.
- **A10'.** A beat B 7 of 10, B beat C 3 of 10 → differences $+0.847$ and $-0.847$, $P(A \succ C) = 0.5$, gap 0 Elo. DPO with $\beta = 0.2$ and log-ratios $1.0$ and $-1.5$ → margin 0.5, loss 0.474, weight 0.378.
- **A11 and A12** have no variants: redo the debug drills Week 18 `debug_ddpm_sampler`, Week 24 `debug_serving_skew` and `debug_repro_features`, and Week 5 `debug_eval_mode` from their buggy files, and write the four trade-offs again from memory with your own numbers.
