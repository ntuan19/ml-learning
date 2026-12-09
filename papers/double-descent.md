# Reconciling modern machine learning practice and the bias-variance trade-off

**Mikhail Belkin, Daniel Hsu, Siyuan Ma and Soumik Mandal, PNAS 2019** · [arXiv:1812.11118](https://arxiv.org/abs/1812.11118) (v2, September 2019; published version: [doi:10.1073/pnas.1903070116](https://doi.org/10.1073/pnas.1903070116)) · Week [w03](../weeks/w03/README.md) · Exercise: `weeks/w03/exercises.py` #8

> **Why it matters:** The textbook U-curve says a model that fits its training data perfectly must overfit. Modern networks fit their training data perfectly and generalize well. This paper shows both are true: past the point where a model can first interpolate, test error comes down again, and it names the curve *double descent*.

## Reading map (~1 h)

Section numbers and titles are copied from the paper (arXiv v2, 23 pages with appendices). The paper numbers its figures (1–12) and one theorem, but **no equations**, so this guide tags formulas by section, as in `\tag{§2}`.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Read | The U-curve, the interpolation threshold and Fig. 1, the whole argument in one picture |
| §2 Neural networks: the "Random Fourier features" paragraph | Read carefully | The model, the minimum-norm rule and Fig. 2. Exercise 8 reproduces this with ReLU features |
| Fig. 3 | Study | Ten points fitted with 40 versus 4,000 random ReLU features: more features give a smoother interpolant with a smaller norm |
| §2: "Neural networks and backpropagation" | Read | Fig. 4: the same curve for a trained two-layer network, with the threshold at $n \cdot K$ parameters for $K$ outputs, and why SGD makes it harder to see |
| §3 Decision trees and ensemble methods | Read | Fig. 5: random forests, with capacity indexed first by leaves per tree, then by the number of trees |
| §4 Concluding thoughts: Historical absence, Inductive bias, Optimization and practical considerations, Outlook | Read the first two, skim the rest | Why nobody saw it before (regularization and early stopping hide the peak), and why "smallest norm" is the right inductive bias |
| Appendix A Approximation theorem | Skim | Theorem 1: for noiseless data, an interpolant's error is bounded by its RKHS norm, so the minimum-norm interpolant gets the best bound |
| Appendix B Experimental setup | Skim | Squared loss throughout, one-vs-rest targets, single runs for the random-feature models |
| Appendix C Additional experimental results for neural networks (C.1 Random Fourier Feature models, C.2 Random ReLU Feature models, C.3 Fully connected neural networks, C.4 Synthetic model) | Skim C.1–C.2 | The feature distributions you need for Exercise 8; Fig. 8 is the ReLU version of Fig. 2 |
| Appendix D Additional results with Random Forests, Appendix E Results with L2-boosting | Skim | Fig. 12: the curve for boosting too, when trees are averaged into forests |

## The key idea in plain English

Below the threshold, adding parameters trades bias for variance, as the textbook says. At the threshold ($N \approx n$ for one output), the model has exactly enough freedom to pass through every training point, and there is essentially one way to do it: a wildly oscillating function with huge coefficients that amplifies every bit of label noise. Past the threshold there are infinitely many interpolants, and the learning procedure (the pseudo-inverse, or gradient descent started at zero) picks the one with the smallest norm. More features means more interpolants to choose from, so the smallest one gets smaller and smoother, and test error falls again. **Analogy:** threading a rope through $n$ fixed rings. With exactly enough rope it must snap taut through every ring in a jagged zigzag. Give it a lot more rope and you can choose the gentlest path that still goes through all of them.

## Key equations

**The random Fourier feature model** (§2). With $N$ random directions $v_k$ drawn once and then fixed,

$$h(x) = \sum_{k=1}^N a_k\,\phi(x; v_k), \qquad \phi(x; v) = e^{\sqrt{-1}\langle v, x\rangle}. \tag{§2}$$

§2 draws $v_k$ from the standard normal; Appendix C.1 draws them from $\mathcal N(0, \sigma^{-2} I)$ with bandwidth $\sigma = 5$ for MNIST. Only the coefficients $a_k$ are learned. As $N \to \infty$ the class approaches the RKHS of the Gaussian kernel, $\mathcal H_\infty$.

**Random ReLU features** (Appendix C.2), the version in Exercise 8:

$$\phi(x; v) = \max(\langle v, x\rangle, 0), \qquad v \text{ uniform on the unit sphere in } \mathbb R^d. \tag{§C.2}$$

**The learning rule** (§2). Minimize the empirical squared loss $\frac1n\sum_i (h(x_i) - y_i)^2$. When the minimizer isn't unique, which is always the case for $N > n$, take the one with the smallest $\lVert a\rVert_2$:

$$a = \Phi^{+} y, \qquad \Phi_{ik} = \phi(x_i; v_k), \tag{§2}$$

where $\Phi^+$ is the Moore–Penrose pseudo-inverse. For $N \le n$ (full column rank) that is ordinary least squares; for $N > n$ it is the minimum-norm interpolant, the limit of ridge regression as $\lambda \to 0$, and the point gradient descent from $a = 0$ converges to.

**Why the peak** (not in the paper; notes §10.2). Write $\Phi = U S V^\top$. Then $a = \sum_j (u_j^\top y / s_j)\, v_j$, and at $N = n$ the smallest singular value $s_{\min}$ of a random square $\Phi$ is close to zero, so $\lVert a\rVert$ blows up along that direction. In Exercise 8's setup ($n = 100$), $\lVert a\rVert$ is 9 at $N = 60$, 62 at $N = 100$ and 1.9 at $N = 3{,}000$, and the test MSE is 0.35, 4.8 and 0.29.

## What to notice in the results

- **Fig. 2 (RFF on MNIST, $n = 10^4$, 10 classes):** two columns (zero-one loss and squared loss) of three panels each (test risk, coefficient norm, training risk), all against $N$. Test risk peaks sharply at $N = 10^4$; the coefficient norm (log scale) peaks at the same place; training risk hits zero there and stays there. Far to the right, test risk drops below the bottom of the classical U, and the kernel machine $h_{n,\infty}$ beats every finite $N$.
- **Fig. 3:** the norms quoted in the caption, about 695 for 40 features (scaled by $\sqrt N$) and about 159 for 4,000. Both curves interpolate; the bigger model is the smoother one.
- **Fig. 4 (two-layer network, $n = 4\cdot 10^3$, $K = 10$):** the threshold sits at $n\cdot K = 4\cdot 10^4$ parameters, not $n$, because each of the $K$ outputs must interpolate. The curve is noisier than Fig. 2 because SGD doesn't find the exact minimizer.
- **Fig. 5 (random forests):** capacity is measured in a hybrid way, leaves per tree up to $n$ and then the number of averaged interpolating trees, and the second descent comes from averaging. It is a reminder that "number of parameters" is a convention, not a law.

## 🏢 Internal pairing

None found (searched Broadcast for a double-descent reading group, 2026-12-08). For the classical half of the story, pair it with the bias–variance sections of notes §2.

## Since then (as of December 2026)

- **Deep double descent** (Nakkiran et al., [arXiv:1912.02292](https://arxiv.org/abs/1912.02292)): the peak also appears for ResNets and transformers trained with SGD, as a function of width, of training epochs, and even of the amount of data, where more samples can hurt.
- **The theory caught up.** Hastie, Montanari, Rosset and Tibshirani ([arXiv:1903.08560](https://arxiv.org/abs/1903.08560)) derived the asymptotic risk of minimum-norm ("ridgeless") least squares, for linear features and for random one-layer-network features, peak included. Nakkiran, Venkat, Kakade and Ma ([arXiv:2003.01897](https://arxiv.org/abs/2003.01897)) proved that optimally tuned ridge makes the test risk monotone for isotropic linear regression, and showed empirically that it mitigates the peak for more general models. Bartlett, Long, Lugosi and Tsigler ([arXiv:1906.11300](https://arxiv.org/abs/1906.11300)) characterized when interpolating noisy data is still consistent ("benign overfitting").
- **Boosted trees, in 2026.** Kanoh ([arXiv:2608.03111](https://arxiv.org/abs/2608.03111), August 2026) found double descent in XGBoost, LightGBM and CatBoost as the number of split candidates per feature grows, while random forests improve monotonically. It ties this paper to the approximate split finding of the XGBoost paper (§3.2–3.3).

## Questions

1. In Fig. 2, why does the coefficient norm peak at the same $N$ as the test risk? Explain with the singular values of $\Phi$.
2. Why is the minimum-norm solution the natural choice past the threshold, and what does gradient descent started at $a = 0$ converge to? (Hint: in which subspace does every gradient step lie?)
3. Fig. 4 puts the threshold at $n \cdot K$ parameters. Why $K$, and what does that imply for a 1,000-class problem with $10^6$ images?
4. You add a ridge penalty $\lambda\lVert a\rVert^2$ with $\lambda$ chosen by cross-validation. What happens to the peak, and why did the authors argue that this helps explain why the curve was "historically absent"?
5. Exercise 8's test asserts that the error at $N = 3{,}000$ beats the best under-parameterized model. Is that guaranteed in general? What in the paper's results says it is typical rather than universal?

<details><summary>Answers</summary>

1. With $\Phi = USV^\top$, $a = \sum_j (u_j^\top y/s_j)v_j$, so $\lVert a\rVert^2 = \sum_j (u_j^\top y)^2/s_j^2$. At $N = n$ the square random matrix has a smallest singular value near zero, so one term explodes. Those huge coefficients produce a function that swings between training points, and the label noise along $u_{\min}$ is multiplied by $1/s_{\min}$: that is the test-risk peak. Past the threshold, $\Phi$ is wide, its smallest nonzero singular value grows with $N$, and both the norm and the risk fall.
2. Many interpolants exist, and the paper's Theorem 1 bounds an interpolant's error by its norm, so the smallest one has the best guarantee (and the norm approximates the RKHS norm of the limiting kernel machine). Gradient descent on the squared loss from $a = 0$ moves along $\Phi^\top(\Phi a - y)$, which always lies in the row space of $\Phi$. It converges to the interpolant in that row space, and the only interpolant there is the minimum-norm one, $\Phi^+ y$.
3. A model with $K$ outputs has to interpolate $nK$ numbers ($n$ one-hot targets of length $K$ under squared loss), so it needs about $nK$ parameters. For ImageNet scale ($n \approx 10^6$, $K = 10^3$) that is about $10^9$ parameters, as §2 notes, so many ImageNet models of 2019 were still on the classical side of the threshold.
4. With a well-chosen $\lambda$ the peak disappears: ridge shrinks the small-singular-value directions, $s_j/(s_j^2 + \lambda)$ instead of $1/s_j$, so the noise is never amplified (Nakkiran et al. 2020 prove that the curve becomes monotone for isotropic linear regression). In practice people used regularization, early stopping, or simply didn't train to zero error, and they rarely scanned capacity across the threshold, so the peak was never visible (§4, "Historical absence").
5. No. Whether the far right beats the bottom of the U depends on the data, the noise level and the features. The paper finds it for its datasets (MNIST, CIFAR-10, SVHN, TIMIT, 20-Newsgroups, Figs. 2 and 6–8) and for its synthetic model, and Theorem 1 covers only noiseless data. With high noise or features that fit the target poorly, the second descent can level off above the classical optimum. The test asserts it for one fixed, seeded problem where it happens to hold.

</details>
