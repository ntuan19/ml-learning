# XGBoost: A Scalable Tree Boosting System

**Tianqi Chen and Carlos Guestrin, KDD 2016** · [arXiv:1603.02754](https://arxiv.org/abs/1603.02754) (v3, June 2016; published version: [doi:10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)) · Week [w03](../weeks/w03/README.md) · Exercise: `weeks/w03/exercises.py` #9

> **Why it matters:** It turned gradient boosting into a regularized, second-order method with a closed-form split score, and then into a system fast enough to win most Kaggle competitions of its era. The same equations sit inside LightGBM, CatBoost and scikit-learn's `HistGradientBoosting*`, and boosted trees are still the default model for tables in 2026.

## Reading map (~1.25 h)

Section numbers and titles are copied from the paper (arXiv v3, 13 pages). It numbers equations (1)–(9), Algorithms 1–4, Figures 1–13 and Tables 1–4.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Skim | The claims: a scalable end-to-end system, a weighted quantile sketch, sparsity-aware learning, out-of-core computation |
| §2 Tree Boosting in a Nutshell: §2.1 Regularized Learning Objective | Read | Eq. 1 (the additive model) and eq. 2 (loss plus $\Omega(f) = \gamma T + \tfrac12\lambda\lVert w\rVert^2$) |
| §2.2 Gradient Tree Boosting | Read with a pen | Eqs. 3–7: the second-order expansion, the optimal leaf weight, the structure score and the split gain. Derive each one before reading the next (notes §9.2 does it with you) |
| §2.3 Shrinkage and Column Subsampling | Read | Two more regularizers: scale each tree by $\eta$, and sample features as random forests do |
| §3 Split Finding Algorithms: §3.1 Basic Exact Greedy Algorithm | Read | Algorithm 1 is Exercise 9's `xgb_best_split` |
| §3.2 Approximate Algorithm | Read | Algorithm 2: candidate thresholds from percentiles, proposed once per tree (*global*) or at every split (*local*). Fig. 3 compares them |
| §3.3 Weighted Quantile Sketch | Skim | Why candidates are weighted by $h_i$ (eq. 8); the sketch itself is Appendix A. Note the sign in the weighted-squared-loss rewrite (question 4) |
| §3.4 Sparsity-aware Split Finding | Read | Algorithm 3 and Fig. 4: learn a default direction for missing values. Exercise 9 implements it |
| §4 System Design: §4.1 Column Block for Parallel Learning, §4.2 Cache-aware Access, §4.3 Blocks for Out-of-core Computation | Skim | Pre-sorted column blocks, prefetching, block compression and sharding. Read Fig. 6 and Fig. 7, and skip the rest unless you build systems |
| §5 Related Works | Skim | Table 1: the feature checklist against R gbm, scikit-learn, pGBRT, Spark MLLib, H2O |
| §6 End to End Evaluations: §6.1 System Implementation, §6.2 Dataset and Setup | Skim | Table 2 lists the four datasets; all runs use depth 8, shrinkage 0.1 |
| §6.3 Classification | Read | Table 3, the one apples-to-apples comparison (question 5) |
| §6.4 Learning to Rank, §6.5 Out-of-core Experiment, §6.6 Distributed Experiment | Skim | Table 4, Figs. 11–13 |
| §7 Conclusion | Skip | |
| Appendix A Weighted Quantile Sketch | Skip | Proofs for the sketch's error bound |

## The key idea in plain English

Gradient boosting adds one small tree at a time, each fitted to what the current model still gets wrong. XGBoost makes two changes. First, it approximates the loss around the current prediction with a parabola, using both the gradient $g_i$ and the curvature $h_i$ of every point. Second, it adds a penalty on the tree itself: a price $\gamma$ per leaf and an L2 penalty $\lambda$ on the leaf values. With a parabola plus a quadratic penalty, the best value for every leaf has a closed form, and so does the quality of any proposed split, from just two running sums, $G$ and $H$, on each side. Split finding becomes "sort, cumulative-sum, take the max". **Analogy:** a hiker who knows both the slope and the curvature of the ground under her feet can jump straight to the bottom of each little valley (Newton's method) instead of shuffling downhill step by step. The penalty is a leash that keeps her jumps short where the ground is flat and the footing uncertain.

## Key equations

The model is a sum of $K$ regression trees, $\hat y_i = \sum_{k=1}^K f_k(x_i)$ (eq. 1). Each tree maps $x$ to a leaf $q(x) \in \{1, \dots, T\}$ with value $w_{q(x)}$. The objective is

$$\mathcal L(\phi) = \sum_i l(\hat y_i, y_i) + \sum_k \Omega(f_k), \qquad \Omega(f) = \gamma T + \tfrac12\lambda\lVert w\rVert^2. \tag{2}$$

At round $t$, with $g_i = \partial_{\hat y^{(t-1)}} l(y_i, \hat y^{(t-1)})$ and $h_i = \partial^2_{\hat y^{(t-1)}} l(y_i, \hat y^{(t-1)})$, the second-order objective without its constant is

$$\tilde{\mathcal L}^{(t)} = \sum_{i=1}^n \big[g_i f_t(x_i) + \tfrac12 h_i f_t^2(x_i)\big] + \Omega(f_t). \tag{3}$$

Group the points by leaf, $I_j = \{i : q(x_i) = j\}$, with $G_j = \sum_{i\in I_j} g_i$ and $H_j = \sum_{i\in I_j} h_i$; eq. 4 is the same objective written as $\sum_j [G_jw_j + \tfrac12(H_j + \lambda)w_j^2] + \gamma T$. Minimizing each leaf's parabola gives

$$w_j^* = -\frac{G_j}{H_j + \lambda}, \tag{5}$$

$$\tilde{\mathcal L}^{(t)}(q) = -\frac12\sum_{j=1}^T \frac{G_j^2}{H_j + \lambda} + \gamma T, \tag{6}$$

and the improvement from splitting the instances $I = I_L \cup I_R$ of one leaf is

$$\mathcal L_{\text{split}} = \frac12\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma. \tag{7}$$

For the approximate algorithm, feature $k$'s candidate splits $\{s_{k1}, \dots, s_{kl}\}$ are chosen so that the $h$-weighted rank

$$r_k(z) = \frac{1}{\sum_{(x, h)\in\mathcal D_k} h}\sum_{(x, h)\in\mathcal D_k,\ x < z} h \tag{8}$$

moves by less than $\epsilon$ between neighbors, $|r_k(s_{k,j}) - r_k(s_{k,j+1})| < \epsilon$ (eq. 9), which gives about $1/\epsilon$ candidates.

**Worked example.** Squared loss $l = \tfrac12(y - \hat y)^2$ gives $g_i = \hat y_i - y_i$ and $h_i = 1$. A leaf holding three points with residuals $y - \hat y = (1, 2, 3)$ has $G = -6$ and $H = 3$, so with $\lambda = 1$ its weight is $6/4 = 1.5$, the mean residual 2 shrunk toward zero. With $\lambda = 0$ it is exactly 2, and the gain in eq. 7 is half the drop in squared error, so XGBoost with squared loss and $\lambda = \gamma = 0$ is Friedman's gradient boosting. Exercise 9's test checks that against scikit-learn's `GradientBoostingRegressor`.

## What to notice in the results

- **Table 3 (Higgs-1M, 500 trees, exact greedy):** XGBoost takes 0.68 s per tree for a test AUC of 0.8304, against 28.51 s and 0.8302 for scikit-learn's (2016) `GradientBoostingClassifier`. Same algorithm, same accuracy, 40× faster: the gain is the system (pre-sorted column blocks, §4.1), not a better model. R's gbm is fast but reaches only 0.6224 AUC, because it expands only one branch of each tree.
- **Fig. 3 (Higgs-10M):** a *global* proposal with $\epsilon = 0.05$ (about 20 candidates per feature) matches exact greedy, while *local* proposals need far fewer buckets ($\epsilon = 0.3$). This is the accuracy-for-speed trade that histogram boosting (LightGBM, scikit-learn's HGB with 255 bins) now makes by default.
- **Fig. 5 (Allstate-10K):** the sparsity-aware algorithm is more than 50× faster than the naive one, because Algorithm 3 visits only the non-missing entries. Speed is the headline, but the learned default direction is also a modeling choice: missingness becomes a feature.
- **Table 4 (Yahoo! LTRC):** column subsampling (0.5) makes trees faster *and* slightly more accurate (NDCG@10 0.7913 vs 0.7892), the same decorrelation effect as in random forests.

## 🏢 Internal pairing

- [Broadcast: *[a9mlrg] Greedy Function Approximation: A Gradient Boosting Machine*](https://broadcast.amazon.com/videos/297973) 🏢: a reading-group session on Friedman (2001), the paper XGBoost builds on: boosting as gradient descent in function space, line search per leaf, shrinkage. Watch it before §2.2 if the functional-gradient view is new to you. The page shows no duration; the transcript suggests about 40 minutes.
- [Broadcast: *Decision Trees and Ensemble Models - Lecture 5*](https://broadcast.amazon.com/videos/611476) 🏢: an internal course lecture on boosting that walks from weak learners and gradient boosting to XGBoost, LightGBM and CatBoost. It is long (the course runs 3-hour lectures; no duration shown), so use it as reference for the parts you find hard, not as a watch-through.

## Since then (as of December 2026)

- **LightGBM** (Ke et al., [NeurIPS 2017](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree)) made histogram split finding the default and added leaf-wise growth, gradient-based one-side sampling and exclusive feature bundling. scikit-learn's `HistGradientBoosting*` is modeled on it (this week's code reading).
- **CatBoost** (Prokhorenkova et al., [arXiv:1706.09516](https://arxiv.org/abs/1706.09516)) showed that standard boosting leaks the target through its own residuals and through target statistics, and fixed both with *ordered* boosting and ordered target encoding: the same out-of-fold idea as Exercise 2.
- **Trees still beat deep nets on typical tables.** Grinsztajn, Oyallon and Varoquaux ([arXiv:2207.08815](https://arxiv.org/abs/2207.08815), NeurIPS 2022) traced it to irregular target functions, uninformative features and the lack of rotation invariance in tabular data.
- **Tabular foundation models are the new challenger.** On the living [TabArena](https://arxiv.org/abs/2506.16791) benchmark, models pretrained on synthetic tables report state-of-the-art results on small and medium datasets in 2026: [TabPFN-3.5](https://arxiv.org/abs/2609.17895) (Prior Labs, September 2026) and Amazon's [Mitra-v2](https://arxiv.org/abs/2609.04540) (September 2026, 77M parameters). Tuned boosted trees remain the strong, cheap baseline they are measured against.
- **XGBoost itself keeps moving.** [3.3.0](https://xgboost.readthedocs.io/en/latest/changes/v3.3.0.html) (June 2026) turned categorical support on by default and improved the weighted quantile sketch of §3.3; [3.4.0](https://xgboost.readthedocs.io/en/latest/changes/v3.4.0.html) (August 2026) finished vector-leaf trees for the `hist` method (experimental) and replaced the line search for quantile and absolute-error leaves with a smooth approximation.

## Questions

1. Derive eq. 5 and eq. 6 from eq. 3. Where does the $\tfrac12$ in eq. 6 come from?
2. For logistic loss with labels in $\{0, 1\}$ and $p = \sigma(\hat y)$, compute $g_i$ and $h_i$. A leaf contains only points the model already predicts with $p \approx 1$ and $y = 1$. What happens to $H$ and to $w^*$, and what does $\lambda$ do here?
3. Why must the gain in eq. 7 subtract $\gamma$ once, not twice, even though the split creates two new leaves?
4. §3.3 rewrites eq. 3 as $\sum_i \tfrac12 h_i(f_t(x_i) - g_i/h_i)^2 + \Omega(f_t) + \text{const}$, "weighted squared loss with labels $g_i/h_i$ and weights $h_i$". Complete the square yourself. Is the sign right, and does it matter for the sketch?
5. Table 3 shows XGBoost and scikit-learn reaching the same AUC at very different speeds, and R.gbm far behind. What does each comparison tell you, and what *doesn't* Table 3 show about model quality?

<details><summary>Answers</summary>

1. On a fixed tree structure, $f_t(x_i) = w_{q(x_i)}$, so eq. 3 becomes $\sum_j[G_jw_j + \tfrac12(H_j + \lambda)w_j^2] + \gamma T$: one independent parabola per leaf. Setting its derivative $G_j + (H_j + \lambda)w_j$ to zero gives eq. 5. Plugging back in, each leaf contributes $-G_j^2/(H_j + \lambda) + \tfrac12 G_j^2/(H_j + \lambda) = -\tfrac12 G_j^2/(H_j + \lambda)$: the $\tfrac12$ is the minimum of a parabola $aw + \tfrac12 bw^2$, which is $-a^2/(2b)$.
2. $g_i = p_i - y_i$ and $h_i = p_i(1 - p_i)$. For confident, correct points both are near zero, so $H \approx 0$ and $G \approx 0$. Without $\lambda$, $w^* = -G/H$ is a ratio of two tiny numbers and can be huge and unstable: a few points push the log-odds far out. $\lambda$ in the denominator caps the weight at about $-G/\lambda$, which is small. That is why $\lambda$ (and `min_child_weight`, which forbids leaves with tiny $H$) matter most for classification.
3. $\Omega$ charges $\gamma$ per leaf. Before the split the node is one leaf (cost $\gamma$); after it there are two (cost $2\gamma$). The change is $+\gamma$, so the gain subtracts $\gamma$ once.
4. $\tfrac12 h(f + g/h)^2 = \tfrac12 hf^2 + gf + g^2/(2h)$, so $gf + \tfrac12 hf^2 = \tfrac12 h(f + g/h)^2 - g^2/(2h)$. The labels should be $-g_i/h_i$: the paper's sign is a typo (notes §9.2 checks it numerically). It doesn't matter for the sketch, which only uses the weights $h_i$ to place candidate thresholds (eq. 8).
5. XGBoost versus scikit-learn: the same exact greedy algorithm reaches the same AUC, so the 40× speedup comes from the system design of §4 (column blocks, cache-aware access, parallelism). R.gbm's 0.6224 shows that a different tree-growing strategy (one branch per tree) can cost accuracy. The table doesn't show regularization effects ($\lambda$, $\gamma$), tuning, or generalization across datasets: it is one dataset, one setting (depth 8, shrinkage 0.1), and no error bars.

</details>
