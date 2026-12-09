# Training Compute-Optimal Large Language Models (Chinchilla)

**Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch et al. (DeepMind), NeurIPS 2022** · [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) · Week [w11](../weeks/w11/README.md) · Exercises: `weeks/w11/exercises.py` #3 (eq. 4), #6 (Approach 2) and #9 (Approach 3)

> **Why it matters:** It changed how every lab sizes a model. For a fixed compute budget, parameters and training tokens should grow at about the same rate, about 20 tokens per parameter at the optimum, so the 2020–2021 giants were undertrained. A 70B model trained on 1.4T tokens beat the 280B Gopher trained with the same compute.

## Reading map (~1 h for §1, §3.2–3.4 and App. D.2; ~2 h for every Read row)

Section numbers and titles are copied from the paper (arXiv v1).

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction, Fig. 1, Table 1 | Read | The claim, and the three approaches overlaid on Kaplan's line |
| §2 Related Work | Skim | Kaplan et al. (2020) is the foil |
| §3 Estimating the optimal parameter/training tokens allocation | Read | Eq. 1: the problem as an argmin under a FLOP constraint |
| §3.1 Approach 1: Fix model sizes and vary number of training tokens (Fig. 2) | Read | The training-curve envelope; why every run needs its own cosine length |
| §3.2 Approach 2: IsoFLOP profiles (Fig. 3) | Read carefully | This is your build. Exercise 6 |
| §3.3 Approach 3: Fitting a parametric loss function (eqs. 2–4, Fig. 4) | Read carefully | The loss model, the Huber fit and the closed form. Exercises 3 and 9 |
| §3.4 Optimal model scaling (Tables 2–3) | Read | The exponents from all three approaches, and the projections |
| §4 Chinchilla, §4.1 Model and training details (Table 4) | Skim | What they trained: same compute as Gopher, 4× smaller, 4× more data |
| §4.2 Results (§4.2.1–4.2.7) | Skim | Language modelling, MMLU, reading comprehension, BIG-bench and more: Chinchilla wins broadly |
| §5 Discussion & Conclusion | Read | Their own limitations: few large-scale runs, one epoch, curvature of the frontier |
| App. B Optimal cosine cycle length (Fig. A1) | Read | Why a schedule longer than the run makes you underestimate small models |
| App. D.2 Approach 3: Parametric fitting of the loss (eqs. 5–11) | Read | The risk decomposition behind eq. 2, the fitted values (eq. 10) and the initialization grid |
| App. D.3 Predicted compute optimal frontier (Table A3), D.4 Small-scale comparison to Kaplan | Skim | Approach 3 predicts smaller models than Approaches 1–2 |
| App. E Curvature of the FLOP-loss frontier | Skim | Why extrapolations from small budgets overestimate $N_{opt}$ |
| App. F FLOPs computation (Table A4) | Read | How they count FLOPs; compare with `forward_flops` in Exercise 2 |
| App. A, C, G, H–J | Skip | Data, other datasets, optimizer differences, model card, evaluation details |

## The key idea in plain English

Write the final loss as three parts: what no model can learn (the entropy of text), what a model of size $N$ is too small to learn, and what $D$ tokens are too few to teach. Each of the last two shrinks like a power law. With a fixed budget $C \approx 6ND$, making the model bigger means fewer tokens, so the best split is where the marginal gain from one more log-unit of parameters equals the marginal gain from one more log-unit of data. Think of a fixed number of study hours split between building a bigger notebook and reading more practice problems. The authors measured that split three independent ways and all three say: when compute grows 10×, grow both the model and the data about 3×. Kaplan et al. had said 5.4× and 1.9×.

## Key equations

$$N_{opt}(C),\, D_{opt}(C) = \operatorname*{argmin}_{N, D\ \text{s.t.}\ \text{FLOPs}(N,D) = C} L(N, D) \tag{1}$$

$$\hat L(N, D) \triangleq E + \frac{A}{N^\alpha} + \frac{B}{D^\beta} \tag{2}$$

where $N$ is the parameter count (all parameters, embeddings included), $D$ the number of training tokens, $E$ the irreducible loss, and $A, B, \alpha, \beta > 0$ fitted constants.

$$\min_{A, B, E, \alpha, \beta}\ \sum_{\text{runs } i} \operatorname{Huber}_\delta\big(\log \hat L(N_i, D_i) - \log L_i\big) \tag{3}$$

with $\delta = 10^{-3}$ and L-BFGS; in practice the log of eq. 2 is written as $\operatorname{LSE}(a - \alpha\log N, b - \beta\log D, e)$ with $A = e^a$, $B = e^b$, $E = e^e$ (App. D.2, eq. 11).

$$N_{opt}(C) = G\left(\frac{C}{6}\right)^{a},\quad D_{opt}(C) = G^{-1}\left(\frac{C}{6}\right)^{b},\quad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha+\beta}},\ a = \frac{\beta}{\alpha+\beta},\ b = \frac{\alpha}{\alpha+\beta} \tag{4}$$

The fitted law (App. D.2):

$$L(N, D) = 1.69 + \frac{406.4}{N^{0.34}} + \frac{410.7}{D^{0.28}} \tag{10}$$

**Walk-through.** With eq. 10, $a = 0.28/0.62 = 0.452$ and $G = 1.345$. At Gopher's budget $C = 5.76\times10^{23}$, eq. 4 gives $N_{opt} = 32$B and $D_{opt} = 3.0$T. That is about 93 tokens per parameter, not 20. The paper's Approach 3 column in Table A3 shows the same lean (67B wants 4.1T tokens), while Approaches 1 and 2 put the 67B optimum at 1.5–1.7T. The derivation of eq. 4 (substitute $D = C/6N$, differentiate, solve) is in `weeks/w11/notes.md` §2.2.

## What to notice in the results

- **Table 2** is the paper in one table: $a = 0.50$, $0.49$, $0.46$ for the three approaches, against Kaplan's $0.73$. The bootstrap intervals for Approach 3 are suspiciously tight (0.454–0.455); see "Since then".
- **Fig. 3 (left)**: the IsoFLOP curves are clean U-shapes, and the minima move right as compute grows. Your build reproduces this figure at $3\times10^{13}$–$3\times10^{14}$ FLOPs.
- **Fig. A1 (App. B)**: setting the cosine cycle longer than the run (Kaplan's setup) makes intermediate losses worse. The paper offers this as one reason the two papers disagree. Porian et al. (2024) later found careful decay is not essential to the exponent; the parameter and FLOP counting, warmup and per-scale tuning explain the gap (see "Since then").
- **Fig. 1 and Table 3**: Gopher, GPT-3 and MT-NLG sit far above the compute-optimal line.

## 🏢 Internal pairing

- [MLU Tech Talk: *Beyond Bigger*, the evolution of scaling laws and LLMs](https://broadcast.amazon.com/videos/1461777) 🏢: a walk from Kaplan through Chinchilla to inference-aware and over-trained models, with practical advice for pretraining runs. About 1.5 h (estimated from its transcript; Broadcast shows no duration).
- [Data Constrained Scaling Law, Super-collapse (reading group, Aug 12 2025)](https://broadcast.amazon.com/videos/1646778) 🏢: what happens to the Chinchilla law when you must repeat data. About 50 min (estimated from its transcript).

## Since then (as of December 2026)

- **Besiroglu et al., *Chinchilla Scaling: A replication attempt* (2024)** ([arXiv:2404.10102](https://arxiv.org/abs/2404.10102)): refitting eq. 2 on data reconstructed from Fig. 4 gives $E = 1.8172$, $A = 482.01$, $B = 2085.43$, $\alpha = 0.3478$, $\beta = 0.3658$. That fit agrees with Approaches 1–2 (about 20 tokens per parameter). The original fit's optimizer stopped before converging, the coefficients printed in the paper are rounded in a biasing way, and the reported intervals are implausibly narrow.
- **Pearce and Song, *Reconciling Kaplan and Chinchilla Scaling Laws* (2024)** ([arXiv:2406.12907](https://arxiv.org/abs/2406.12907)) and **Porian et al., *Resolving Discrepancies in Compute-Optimal Scaling of Language Models* (2024)** ([arXiv:2406.19146](https://arxiv.org/abs/2406.19146)) explain Kaplan's 0.73: non-embedding parameter counts at small scale, last-layer FLOPs, warmup length, and untuned AdamW $\beta_2$. Porian et al. also find, against this paper's hypothesis, that careful learning-rate decay is not essential.
- **Sardana et al., *Beyond Chinchilla-Optimal* (2023)** ([arXiv:2401.00448](https://arxiv.org/abs/2401.00448)): add inference cost and the optimum moves to smaller models trained longer. Llama 3 trained its 8B model on about 15T tokens while still using IsoFLOP fits (§3.2.1 of [arXiv:2407.21783](https://arxiv.org/abs/2407.21783)) to size the 405B flagship.
- **Czech et al., *Problems with Chinchilla Approach 2* (2026)** ([arXiv:2603.22339](https://arxiv.org/abs/2603.22339)): the IsoFLOP parabola is biased even on noise-free data when the grid is wide, off-center or the surface is asymmetric; Approach 3 solved by variable projection fixes it.
- **Sarkar et al., *Compute-Optimal Is Not Cluster-Optimal* (2026)** ([arXiv:2608.10605](https://arxiv.org/abs/2608.10605)): for sparse MoE, minimizing model FLOPs pushes sparsity to the edge of the data; an interior optimum appears only once the cluster's MFU, memory and communication are modeled.

## Questions

1. Why does Approach 2 fit the parabola in $\log N$ rather than in $N$?
2. Derive the ratio of the two penalty terms, $(A/N^\alpha)/(B/D^\beta)$, at the compute-optimal point.
3. Kaplan used a single cosine schedule length for all runs. Which way does that bias the estimate of $N_{opt}$, and why?
4. Why does the Approach 3 objective work with $\log L$ and the Huber loss instead of squared error on $L$?
5. Eq. 10's constants give 93 tokens per parameter at Gopher's budget. Name two reasons the paper's practical advice is still about 20.

<details><summary>Answers</summary>

1. The IsoFLOP curves are U-shaped over decades of $N$, and near the minimum the loss is close to a quadratic in $\log N$ (eq. 2 at fixed $C$ is a sum of exponentials in $\log N$). In linear $N$ the curve is strongly skewed and a parabola misplaces the vertex toward large $N$.
2. From the Lagrange conditions $\alpha A N^{-\alpha} = 6\lambda ND = \beta B D^{-\beta}$, so $(A/N^\alpha)/(B/D^\beta) = \beta/\alpha$, independent of $C$.
3. A run stopped early on a long schedule hasn't decayed its learning rate, so its loss is higher than a properly scheduled run of the same length would reach. Short (small-$D$) runs are penalized most, so data looks less valuable and bigger models look better: the estimated $N_{opt}$ grows too fast with $C$. That is the paper's argument (App. B). Porian et al. (2024) found that once the LM-head FLOPs, warmup and per-scale optimizer tuning are fixed, careful decay isn't needed to recover the 0.5 exponent, so this bias is real but not the main cause.
4. Log space makes the residual a relative error, so runs with large and small losses count equally, and the LSE form keeps $A, B, E$ positive. Huber limits the pull of outliers such as diverged or noisy small-compute runs; the paper notes that larger $\delta$ overfits the small-compute regime.
5. Approaches 1 and 2 independently give about 20–25 (Table 3, Table A3), and Chinchilla itself (70B, 1.4T) was trained at 20. Besiroglu et al. showed the published Approach 3 fit is inconsistent with the data (an optimizer stopped early, and rounded printed coefficients); their refit gives about 20.

</details>
