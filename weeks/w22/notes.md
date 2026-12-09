# Week 22 lecture notes · Evals

These notes are the lesson. Read them with a pen, and run every code block top to bottom in one session: each `assert` checks a claim from the text.

**Notation.** An eval has $n$ questions with per-question scores $s_i$ (0/1 for right/wrong, or a fraction). $\bar s$ is their mean, $\mathrm{SE}$ a standard error, and $z_p$ the standard-normal quantile with $P(Z > z_p) = p$, so $z_{0.025} = 1.96$ and $z_{0.20} = 0.84$. In judge sections, a *verdict* is a judge's label for one item and a *vote* is one human's label.

## 0. Learning objectives

By the end you can:
1. Implement SQuAD exact match and token F1, the unbiased pass@k estimator and lm-eval-harness's four multiple-choice rules, and say which bias each one fixes.
2. Put an honest error bar on an eval score: the CLT standard error, the clustered one for grouped questions, and the paired one for comparing two models on the same questions. Size an eval with the power formula.
3. Measure a judge against human labels with Cohen's κ (and weighted κ), and correct a judge's pass rate for its known error rates, with an interval that counts both sources of noise.
4. Run a pairwise judge in both orders, measure its position bias, apply the conservative rule, and turn pairwise verdicts into Bradley–Terry ratings.
5. Explain how the sharded likelihood test proves contamination with nothing but log-probabilities, and what it can never detect.

## 1. An eval is a measurement, so it needs an error bar

**Intuition.** An eval is a poll. A pollster can't ask every voter, so she asks 1,000 and reports "52%, plus or minus 3". Your 500 benchmark questions are likewise a sample from the huge space of questions you care about, and the score you report is an estimate. Without the "plus or minus", nobody can tell a real improvement from the luck of which questions were drawn. Miller (2024) makes this framing precise: questions are draws from a *super-population*, and the quantity you want is the mean score over that population.

**The pipeline.** Every eval, from MMLU to your product's judge, has the same five parts:

```
questions ──► system under test ──► outputs ──► scorer ──► per-item scores s_i ──► mean ± SE
 (sample)     (model + prompt)                  (EM, F1, pass@k,                      (§4)
                                                 log-likelihood, judge)
```

The scorer is where most of the work and most of the bugs live. There are three kinds: **reference-based** (compare with a gold answer: §2–3), **human** (people label outputs), and **model-based** (an LLM judges: §5–6). Hamel Husain's rule for product evals is to start from the data, not from the metric: read a few hundred traces, write down what goes wrong (*open coding*), group the notes into failure modes (*axial coding*), and only then build a scorer for each failure mode that matters. This week's HW2 drills that; HW3 and the build drill the judge.

## 2. Reference-based metrics: exact match, F1 and pass@k

### 2.1 SQuAD exact match and token F1

**Definition.** Both metrics first *normalize* each string, in this order: lowercase, delete punctuation, delete the whole words *a*, *an*, *the*, collapse whitespace. **Exact match** (EM) is 1 if the normalized prediction equals a normalized gold answer. **Token F1** splits both on whitespace and counts the overlap as a *multiset*: a token that appears twice in both counts twice. With overlap $o$, precision $P = o/|\text{pred}|$ and recall $R = o/|\text{gold}|$, $F_1 = 2PR/(P+R)$. With several gold answers, each metric takes its own maximum over them.

Order matters. Delete punctuation first, and "9 a.m." becomes "9 am", which survives the article rule. Delete articles first, and the "a" of "a.m." is a whole word (punctuation is a word boundary), so you get "9 m".

**Worked example.** Prediction "The cat sat on the mat." against gold "a cat on a mat": the normalized forms are "cat sat on mat" and "cat on mat". The overlap is 3 tokens, so $P = 3/4$, $R = 1$, $F_1 = 2 \cdot 0.75 / 1.75 = 0.857$, and EM is 0.

```python
import re, string, math, itertools
from collections import Counter
import numpy as np

def norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    o = sum((Counter(p) & Counter(g)).values())          # multiset overlap
    return 0.0 if o == 0 else 2 * (o / len(p)) * (o / len(g)) / (o / len(p) + o / len(g))

assert norm("9 a.m.") == "9 am"
assert math.isclose(f1("The cat sat on the mat.", "a cat on a mat"), 6 / 7)
```

### 2.2 pass@k for code, and why the obvious estimator is biased

**Intuition.** For code you can run the tests, so "correct" is objective. pass@k asks: if the model may try $k$ times, what is the chance that at least one try passes? It is the right metric when a user (or an agent) can run several candidates and keep a working one.

**Definition.** If one sample is correct with probability $p$, then $\text{pass@}k = 1 - (1-p)^k$. Chen et al. (2021, §2.1) estimate it by generating $n \ge k$ samples, counting $c$ correct ones, and computing

$$\widehat{\text{pass@}k} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}.$$

**Derivation: it is unbiased.** $\binom{n-c}{k}/\binom{n}{k}$ is the probability that a $k$-subset, chosen uniformly at random from the $n$ samples, contains no correct sample. Now average over the $n$ samples themselves. The samples are i.i.d., so a uniformly random $k$-subset of them is just $k$ i.i.d. samples, and the chance that $k$ i.i.d. samples are all wrong is $(1-p)^k$. So $\mathbb{E}\big[\binom{n-c}{k}/\binom{n}{k}\big] = (1-p)^k$, and the estimator's mean is exactly $1-(1-p)^k$.

**The biased shortcut.** Plugging $\hat p = c/n$ into the formula gives $1 - (1-\hat p)^k$. The function $x \mapsto (1-x)^k$ is convex, so by Jensen's inequality $\mathbb{E}[(1-\hat p)^k] \ge (1-p)^k$: the shortcut *underestimates* pass@k. Take $n = 5$, $c = 1$, $k = 2$. The unbiased value is $1 - \binom{4}{2}/\binom{5}{2} = 1 - 6/10 = 0.4$, while the shortcut gives $1 - 0.8^2 = 0.36$.

**Numerics.** For $n = 2000$, $\binom{2000}{500} \approx 10^{487}$ overflows a float. Work in logs (`scipy.special.gammaln`, as Exercise 3 asks), or use the product form from Chen et al.'s Fig. 3, $\binom{n-c}{k}/\binom{n}{k} = \prod_{i=n-c+1}^{n}(1 - k/i)$.

```python
n, c, k = 5, 1, 2
subsets = list(itertools.combinations(range(n), k))      # sample 0 is the correct one
assert math.isclose(sum(0 in s for s in subsets) / len(subsets), 1 - math.comb(n - c, k) / math.comb(n, k))
assert math.isclose(1 - math.comb(4, 2) / math.comb(5, 2), 0.4) and math.isclose(1 - 0.8**2, 0.36)
prod = np.prod(1 - k / np.arange(n - c + 1, n + 1))
assert math.isclose(1 - prod, 0.4)
# Monte Carlo: average the estimator over many draws of n samples
rng = np.random.default_rng(0); p_true, n, k = 0.3, 10, 3
cs = (rng.random((200_000, n)) < p_true).sum(1)
unbiased = 1 - np.array([math.comb(n - c, k) for c in cs]) / math.comb(n, k)
assert abs(unbiased.mean() - (1 - (1 - p_true)**k)) < 3e-3          # 0.657
assert (1 - (1 - cs / n)**k).mean() < 1 - (1 - p_true)**k - 0.02    # the shortcut is low
```

## 3. Multiple choice from log-likelihoods

**Intuition.** You can grade a base model on a multiple-choice question without letting it generate anything: ask how likely it finds each answer as a continuation of the question, and pick the most likely one. It is like asking a student to read each option aloud and watching which one they say most fluently.

**Definition** (lm-eval-harness, `construct_requests` and `process_results` in `lm_eval/api/task.py`). For choice $y_i$ the harness scores the continuation `target_delimiter + y_i` (usually a leading space) and gets $\ell_i = \log p(y_i \mid x)$, the sum of the token log-probabilities. Then:
- `acc`: $\arg\max_i \ell_i$. A sum of negative numbers shrinks with every extra token, so this favors short answers.
- `acc_norm`: $\arg\max_i \ell_i / \text{len}(y_i)$, the length in **characters**, without the delimiter.
- `acc_bytes`: $\arg\max_i \ell_i / \text{bytes}(y_i)$, the UTF-8 length. Characters and bytes differ for non-Latin scripts: "東京" is 2 characters and 6 bytes.
- `acc_mutual_info`: $\arg\max_i [\ell_i - \log p(y_i \mid \text{empty context})]$, the pointwise mutual information. It removes the prior that some answers are likely whatever the question. It costs $2k$ requests per question instead of $k$.

**Worked example.** Choices "yes" ($\ell = -3$) and "absolutely not" ($\ell = -6$). `acc` picks "yes", because $-3 > -6$. Per character, $-3/3 = -1$ against $-6/14 = -0.43$, so `acc_norm` picks "absolutely not". Second example: "東京" with $\ell = -2.4$ and "Tokyo" with $\ell = -3.0$. Per character that is $-1.2$ against $-0.6$ (Tokyo wins); per byte it is $-0.4$ against $-0.6$ (東京 wins). The metric you choose changes the answer. Papers that report "accuracy" without saying which rule they used can't be compared.

```python
def mc(lls, choices):
    lls = np.asarray(lls, float)
    return (int(np.argmax(lls)), int(np.argmax(lls / [len(c) for c in choices])),
            int(np.argmax(lls / [len(c.encode()) for c in choices])))
assert mc([-3, -6], ["yes", "absolutely not"])[:2] == (0, 1)
assert mc([-2.4, -3.0], ["東京", "Tokyo"]) == (0, 1, 0)
```

## 4. Error bars: independent, clustered and paired

### 4.1 The CLT standard error

**Definition** (Miller 2024, eq. 1).
$$\mathrm{SE}_{\text{CLT}} = \sqrt{\frac{1}{n}\cdot\frac{1}{n-1}\sum_{i=1}^{n}(s_i - \bar s)^2}.$$
A 95% interval is $\bar s \pm 1.96\,\mathrm{SE}$ (eq. 5).

**Worked example.** 400 questions at 80% accuracy: the sample variance is $\tfrac{400}{399}\cdot 0.8 \cdot 0.2 = 0.1604$, so $\mathrm{SE} = \sqrt{0.1604/400} = 0.020$, and the interval is ±3.9 points. A 400-question eval can't tell 80% from 83% on its own.

### 4.2 Clustered questions

**Intuition.** SQuAD asks several questions about each passage, and DROP, RACE and MGSM have the same structure. If a model misunderstands a passage, it tends to miss all of its questions. Five questions on one passage are worth fewer than five independent questions, like five opinions from members of one family.

**Derivation** (Miller eq. 4). $\mathrm{Var}(\bar s) = \frac{1}{n^2}\mathrm{Var}\big(\sum_i s_i\big) = \frac{1}{n^2}\big[\sum_i \mathrm{Var}(s_i) + \sum_{i \ne j}\mathrm{Cov}(s_i, s_j)\big]$. Clusters are drawn independently, so covariances across clusters vanish, and only pairs inside one cluster remain. Plug in the residuals $d_i = s_i - \bar s$:
$$\mathrm{SE}^2_{\text{clustered}} = \mathrm{SE}^2_{\text{CLT}} + \frac{1}{n^2}\sum_c \sum_{i \in c}\sum_{j \in c,\, j \ne i} d_i d_j.$$
The triple sum needs no loop. Within cluster $c$, $\big(\sum_{i\in c} d_i\big)^2 = \sum_{i\in c} d_i^2 + \sum_{i \ne j} d_i d_j$, so the triple sum equals $\sum_c S_c^2 - \sum_i d_i^2$ with $S_c = \sum_{i \in c} d_i$. That is one `np.bincount`, as Exercise 4 asks.

**How much it matters.** With clusters of equal size $m$ and intra-cluster correlation $\rho$, the variance grows by the *design effect* $1 + (m-1)\rho$. Five questions per passage with $\rho = 0.3$ give $1 + 4 \cdot 0.3 = 2.2$, so the honest SE is $\sqrt{2.2} = 1.48$ times the naive one.

```python
s = np.array([1, 1, 1, 0, 0, 1, 1, 0], float); cl = np.array([0, 0, 0, 1, 1, 2, 2, 2])
d = s - s.mean(); n = len(s)
triple = sum(d[i] * d[j] for i in range(n) for j in range(n) if i != j and cl[i] == cl[j])
S = np.bincount(cl, weights=d)
assert math.isclose(triple, S @ S - d @ d)
se_clt = math.sqrt(d @ d / (n - 1) / n)
se_cl = math.sqrt(se_clt**2 + (S @ S - d @ d) / n**2)
assert se_cl > se_clt                                   # these clusters are internally alike
assert math.isclose(math.sqrt(1 + 4 * 0.3), 1.4832, rel_tol=1e-4)
```

### 4.3 Comparing two models: pair the questions

**Intuition.** To test whether a new running shoe is faster, you don't compare a random group of runners in shoe A with a different group in shoe B. You have the *same* runners try both, because runner-to-runner differences dwarf shoe-to-shoe ones. Two models answering the same questions is the same design: question difficulty is shared, so it cancels in the difference.

**Derivation** (Miller §4.2, eq. 7). Let $\delta_i = s_{B,i} - s_{A,i}$. Then
$$\mathrm{SE}_{\text{paired}} = \sqrt{\mathrm{Var}(\delta)/n},\qquad \mathrm{Var}(\delta) = \mathrm{Var}(s_A) + \mathrm{Var}(s_B) - 2\,\mathrm{Cov}(s_A, s_B),$$
while the unpaired SE leaves out the covariance term. When the two models find the same questions hard, the covariance is positive and the paired interval is narrower, for free. The clustered version (eq. 8) applies §4.2 to the differences: $\mathrm{SE} = \frac{1}{n}\sqrt{\sum_c \big(\sum_{i\in c}(\delta_i - \bar\delta)\big)^2}$. Note the $1/n$, not $1/(n-1)$.

**Worked example.** Miller's illustration has continuous scores, uniform on $[0, 1]$ for both models, with correlation 0.5. Then $\mathrm{Var}(s_A) = \mathrm{Var}(s_B) = 1/12$ and $\mathrm{Cov} = 0.5 \cdot 1/12 = 1/24$. Unpaired, the per-question variance of the difference is $1/12 + 1/12 = 1/6$. Paired, it is $1/6 - 2/24 = 1/12$, half as large. The paper's text says the variance drops "from 1/6 to 1/9". With its own numbers the arithmetic gives 1/12; 1/9 corresponds to a correlation of 1/3. Checking a paper's arithmetic is how you find this kind of slip.

### 4.4 How many questions do you need?

**The power formula** (Miller eqs. 9 and 10). To detect a true difference $\delta$ with a two-sided test at level $\alpha$ and power $1-\beta$, with one answer per question, you need
$$n = \frac{(z_{\alpha/2} + z_\beta)^2\, \omega^2}{\delta^2}, \qquad\text{equivalently}\qquad \delta_{\min} = (z_{\alpha/2} + z_\beta)\sqrt{\omega^2/n},$$
where $\omega^2$ is the per-question variance of the paired difference (the paper adds terms for resampling each answer $K$ times, which vanish for deterministic scores). Miller's example: $\omega^2 = 1/9$ and $\delta = 0.03$ at $\alpha = 0.05$ and 80% power give $n = (1.96 + 0.84)^2 \cdot (1/9)/0.0009 \approx 969$ questions. That is the source of the rule of thumb "an eval should have at least 1,000 questions". Turned around, an eval of 413 items with the same $\omega^2$ can only detect differences above about 4.6 points.

**For any statistic, including κ.** You often have a measured SE instead of $\omega^2$, for example from a bootstrap. Because $\mathrm{SE} \propto 1/\sqrt{n}$, the $n$ that brings the minimum detectable effect down to $\delta$ is $n_{\text{now}} \cdot \big((z_{\alpha/2}+z_\beta)\,\mathrm{SE}_{\text{now}}/\delta\big)^2$. Use it on the build's `--compare` output.

```python
from scipy import stats
z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
assert round(z**2 * (1 / 9) / 0.03**2) == 969
assert abs(z * math.sqrt((1 / 9) / 413) - 0.046) < 1e-3
assert math.isclose(1/12 + 1/12 - 2 * 0.5 * (1/12), 1/12)       # paired variance at correlation 0.5
assert math.isclose(2 * (1/12) * (1 - 1/3), 1/9)                # 1/9 needs correlation 1/3
# paired vs unpaired SE on correlated 0/1 scores
rng = np.random.default_rng(1); x = rng.random(2000)
a = (rng.random(2000) < x).astype(float); b = (rng.random(2000) < np.minimum(x + 0.05, 1)).astype(float)
se_unp = math.sqrt(a.var(ddof=1) / 2000 + b.var(ddof=1) / 2000)
se_pair = (b - a).std(ddof=1) / math.sqrt(2000)
assert se_pair < 0.85 * se_unp
```

**The bootstrap, done right.** A bootstrap is a fine alternative when there is no formula (κ is not a mean). It must copy the design: resample *questions*, keep both models' scores on a resampled question together (paired), and draw whole clusters when there are clusters. Debug drill D2 resamples the two models independently and gets an interval twice too wide. The build's `evaluate.py` resamples the 40 questions, and uses the same draws for your judge and for the baseline.

## 5. Agreement: Cohen's κ and correcting an imperfect judge

### 5.1 Why not percent agreement

**Intuition.** If 90% of your traces pass, a judge that always says "pass" agrees with you 90% of the time and knows nothing. Cohen's κ asks how much better than chance the agreement is, where "chance" means two raters who label independently, each with their own label frequencies.

**Definition.** $\kappa = (p_o - p_e)/(1 - p_e)$, where $p_o$ is the observed agreement and $p_e = \sum_k p_{1k}\,p_{2k}$ is the agreement expected from the two raters' marginal frequencies. $\kappa = 1$ is perfect, $0$ is chance, and negative is worse than chance. The always-pass judge has $p_o = p_e = 0.9$ and $\kappa = 0$.

**Worked example.** 50 items; rater 1 says yes on 25. Rater 2 says yes on 20 of those 25 and on 10 of the other 25. Then $p_o = (20 + 15)/50 = 0.7$, $p_e = 0.5 \cdot 0.6 + 0.5 \cdot 0.4 = 0.5$, and $\kappa = 0.2/0.5 = 0.4$.

**Weighted κ.** For ordinal labels (a 1–5 scale) a 4-versus-5 disagreement is milder than 1-versus-5. Write $O$ for the confusion counts, $E = (\text{row sums})(\text{column sums})^\top/N$ for the counts expected by chance, and $w_{ij}$ for a disagreement weight: $|i-j|$ (linear) or $(i-j)^2$ (quadratic). Then $\kappa_w = 1 - \sum w_{ij}O_{ij} / \sum w_{ij}E_{ij}$. With $w_{ij} = 1$ for every $i \ne j$ it reduces to the unweighted κ. Hamel's advice for product judges is to prefer binary pass/fail labels over Likert scales: they are easier to label consistently and to act on.

```python
def kappa(a, b, labels, w=None):
    idx = {l: i for i, l in enumerate(labels)}; K = len(labels)
    O = np.zeros((K, K)); np.add.at(O, ([idx[x] for x in a], [idx[y] for y in b]), 1)
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    g = np.arange(K); W = (1 - np.eye(K)) if w is None else np.abs(g[:, None] - g[None, :]) ** (1 if w == "linear" else 2)
    return 1 - (W * O).sum() / (W * E).sum()
r1 = ["y"] * 25 + ["n"] * 25; r2 = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
assert math.isclose(kappa(r1, r2, ["y", "n"]), 0.4)
from sklearn.metrics import cohen_kappa_score
u = rng.integers(0, 5, 300); v = np.clip(u + rng.integers(-1, 2, 300), 0, 4)
assert math.isclose(kappa(u, v, range(5), "quadratic"), cohen_kappa_score(u, v, weights="quadratic"))
```

### 5.2 Agreement in the MT-Bench paper, and why the build uses κ

Zheng et al. (§4.1) report two agreement rates: **S1** counts every vote, ties included, and **S2** keeps only the pairs where neither side said tie. GPT-4 reaches 66% on S1 and 85% on S2 against experts on turn 1 (Table 5), while two experts agree 63% and 81% of the time. Those raw rates flatter weak judges: on the build's test split, "the longer answer wins" already scores S2 = 0.717 against GPT-4's 0.827. The κ values are 0.260 and 0.445, a much clearer gap. The build therefore uses κ over the three labels, with a cluster-bootstrap interval, and reports S1 and S2 only for comparison with the paper.

### 5.3 Correcting a judge's pass rate (Rogan–Gladen)

**Intuition.** A thermometer that reads two degrees high is still useful once you know it reads two degrees high. A judge with known error rates is the same: measure how it errs on labeled data, then undo that error on the unlabeled data.

**Derivation.** Let $\theta$ be the true pass rate of your system, $\text{TPR} = P(\text{judge says pass} \mid \text{pass})$ and $\text{TNR} = P(\text{judge says fail} \mid \text{fail})$, both measured on a human-labeled test set. On new traces the judge's observed pass rate is
$$p_{\text{obs}} = \text{TPR}\cdot\theta + (1 - \text{TNR})(1 - \theta).$$
Solve for $\theta$:
$$\hat\theta = \frac{p_{\text{obs}} + \text{TNR} - 1}{\text{TPR} + \text{TNR} - 1},$$
clipped to $[0, 1]$. It needs $\text{TPR} + \text{TNR} > 1$, a judge better than a coin. This is the Rogan–Gladen estimator from epidemiology (a medical test with known sensitivity and specificity), and it is what the `judgy` library in HW3 computes.

**Worked example.** TPR = 0.85, TNR = 0.75, $\theta = 0.7$: $p_{\text{obs}} = 0.595 + 0.075 = 0.67$. The raw judge says 67%; the correction recovers $(0.67 + 0.75 - 1)/0.6 = 0.7$.

**The interval needs both kinds of noise.** $\hat\theta$ inherits noise from the $m$ unlabeled verdicts (through $p_{\text{obs}}$) and from the $n$ labeled pairs (through TPR and TNR). The delta method gives, with $J = \text{TPR} + \text{TNR} - 1$,
$$\mathrm{Var}(\hat\theta) \approx \frac{p_{\text{obs}}(1-p_{\text{obs}})}{m\,J^2} + \Big(\frac{\theta}{J}\Big)^2\mathrm{Var}(\widehat{\text{TPR}}) + \Big(\frac{1-\theta}{J}\Big)^2\mathrm{Var}(\widehat{\text{TNR}}).$$
`judgy` (at commit `e6cd4fe`) bootstraps only the labeled set and holds $p_{\text{obs}}$ fixed, so it drops the first term. That is harmless when $m$ is large, but take 1,000 labels and only 100 new traces (TPR 0.9, TNR 0.85, $\theta = 0.7$): the unlabeled term alone has SE 0.062, the labeled terms 0.014. A labeled-only interval is then about 4.5 times too narrow and covers the truth about a third of the time. Exercise 8 resamples both, and its test measures the coverage.

```python
tpr, tnr, th = 0.85, 0.75, 0.7
p_obs = tpr * th + (1 - tnr) * (1 - th)
assert math.isclose(p_obs, 0.67) and math.isclose((p_obs + tnr - 1) / (tpr + tnr - 1), 0.7)
tpr, tnr, th, n_pos, n_neg, m = 0.9, 0.85, 0.7, 500, 500, 100
J = tpr + tnr - 1; p_obs = tpr * th + (1 - tnr) * (1 - th)
var_u = p_obs * (1 - p_obs) / m / J**2
var_l = (th / J)**2 * tpr * (1 - tpr) / n_pos + ((1 - th) / J)**2 * tnr * (1 - tnr) / n_neg
assert abs(math.sqrt(var_u) - 0.062) < 1e-3 and abs(math.sqrt(var_l) - 0.014) < 1e-3
coverage = 2 * stats.norm.cdf(1.96 * math.sqrt(var_l) / math.sqrt(var_u + var_l)) - 1
assert 0.28 < coverage < 0.36                                  # "about a third"
```

## 6. Pairwise judges and leaderboards

### 6.1 How an LLM judge goes wrong, and the conservative rule

Zheng et al. (§3.1) define three judge types: **pairwise comparison** (which of two answers is better), **single-answer grading** (score one answer from 1 to 10), and **reference-guided grading** (either, with a reference solution in the prompt). They name four failure modes (§3.3): **position bias** (preferring the first answer shown), **verbosity bias** (preferring longer answers), **self-enhancement bias** (preferring answers in your own style), and **limited reasoning** (grading a math answer you can't solve yourself). Table 2 measures position bias on a deliberately hard case, two similar GPT-3.5 answers to each first-turn question, judged twice with the answers swapped. With the default prompt, GPT-4 gave the same verdict both ways on 65.0% of pairs and leaned to the first position on 30.0%; Claude-v1 was consistent on only 23.8%.

**The conservative rule** (§3.4): a model wins only if it wins in both orders; every other valid pair is a tie. In the grid below, `verdict_ab` is the raw verdict when model_a's answer is shown first ("A" means the first-shown answer is better), and `verdict_ba` the raw verdict when model_b's is.

```
                         verdict_ba  (model_b shown first)
                         A            B            C
verdict_ab     A         tie (1st)    model_a      tie
(model_a       B         model_b      tie (2nd)    tie
 shown first)  C         tie          tie          tie
```

"(1st)" marks a judge that picked whichever answer came first both times, "(2nd)" the opposite. Never compare raw `verdict_ba` labels with `verdict_ab` labels without un-swapping them: "A" means a different model in each.

### 6.2 Bradley–Terry: from pairwise verdicts to ratings

**Intuition.** Chess players don't all play each other, yet we can still rank them, because each game is evidence about the difference between two strengths. Bradley–Terry (BT) is the statistical model behind that ranking, and it is what Chatbot Arena fits to millions of human votes.

**Definition.** Each model $i$ has a strength $\theta_i$, and $P(i \text{ beats } j) = \sigma(\theta_i - \theta_j)$ with $\sigma$ the logistic function. On the Elo scale a rating is $r_i = 1000 + \frac{400}{\ln 10}\theta_i$, so a 400-point gap means 10-to-1 odds. For battle $t$ between $a_t$ and $b_t$, with $y_t = 1$ if $a_t$ won, $0$ if $b_t$ won and $\tfrac12$ for a tie, the log-likelihood is
$$L(\theta) = \sum_t y_t \log\sigma(x_t^\top\theta) + (1-y_t)\log\big(1 - \sigma(x_t^\top\theta)\big),$$
where $x_t$ has $+1$ at $a_t$, $-1$ at $b_t$ and zeros elsewhere. It is logistic regression without an intercept.

**Derivation: the score equations and Newton's method.** Since $\frac{d}{dz}\log\sigma(z) = 1 - \sigma(z)$, the gradient is $\nabla L = \sum_t x_t\,(y_t - p_t) = X^\top(y - p)$ with $p_t = \sigma(x_t^\top\theta)$. Setting it to zero says that, for each model, **observed wins equal expected wins** (ties count half). The Hessian is $-X^\top W X$ with $W = \mathrm{diag}(p_t(1-p_t))$. Adding the same constant to every $\theta_i$ changes no probability, so $X\mathbf 1 = 0$ and the Hessian is singular along $\mathbf 1$. The Newton step $\Delta = (X^\top W X)^{+} X^\top(y-p)$ uses the pseudo-inverse (the minimum-norm solution, `np.linalg.lstsq`), and you pin the scale by centering $\theta$. Two models, 3 wins in 4: $\sigma(\theta_0 - \theta_1) = 3/4$, so $\theta_0 - \theta_1 = \ln 3$, and the Elo gap is $400\log_{10}3 = 190.8$.

```python
from scipy.special import expit
def bt(ia, ib, y, K):
    X = np.zeros((len(y), K)); X[np.arange(len(y)), ia] += 1; X[np.arange(len(y)), ib] -= 1
    th = np.zeros(K)
    for _ in range(50):
        p = expit(X @ th)
        step = np.linalg.lstsq((X * (p * (1 - p))[:, None]).T @ X, X.T @ (y - p), rcond=None)[0]
        th = th + step; th -= th.mean()
    return th, X
th, X = bt(np.zeros(4, int), np.ones(4, int), np.array([1, 1, 1, 0.]), 2)
assert math.isclose(400 / math.log(10) * (th[0] - th[1]), 400 * math.log10(3))
ia = np.array([0, 0, 0, 1, 1, 1, 0, 2]); ib = np.array([1, 1, 2, 2, 2, 0, 2, 1]); y = np.array([1, 0.5, 1, 1, 0, 1, 1, 0])
th, X = bt(ia, ib, y, 3)
assert np.allclose(X.T @ (y - expit(X @ th)), 0, atol=1e-9)     # observed wins = expected wins
```

**Limits.** BT assumes one number per model explains every matchup. A recent analysis of 1.8 million Arena votes finds that votes between two versions of the same model are 1.37 times as decisive as BT predicts (see 🆕). BT ratings are also only as good as the votes: with a judge as the voter, its biases go straight into the leaderboard.

## 7. Contamination: proving a model saw the test set

**Intuition.** Shuffle a deck that a friend has never seen, and any order looks as natural to them as any other. If they have memorized the factory order, the factory order looks special. A benchmark is published in a fixed order. A model that never saw it should find the published order no more likely than a shuffled one. A model that trained on it, in that order, will find the published order more likely, and you can measure that with nothing but log-probabilities.

**Definition** (Oren et al. 2023, §2–3). Under the null hypothesis that the model never saw the test set, the examples are *exchangeable* with respect to the model: the log-probability of the canonical concatenation $\log p(x_{1}, \dots, x_{n})$ has the same distribution as that of any permutation. So its rank among $m$ random permutations is uniform, and the **permutation test** p-value $\hat p = (1 + \#\{\text{perms} \ge \text{canonical}\})/(m+1)$ is exact. To reach $p = 0.001$ you need about 1,000 permutations, each a forward pass over the whole benchmark, and a whole benchmark doesn't fit in one context window anyway.

**The sharded test** (Algorithm 1) fixes both problems. Split the canonical sequence into $r$ contiguous shards that each fit in the context window. In shard $k$, compute the canonical log-probability and the mean over $m$ within-shard shuffles, and take the difference $s_k$. Under the null each $s_k$ has mean 0. Under contamination each is positive, so a one-sided $t$-test of $\mathbb E[s_k] > 0$ across the $r$ shards gives the p-value. Theorem 2 shows the test is asymptotically valid. The paper uses 50 shards with 51 shuffles each for its canary experiments (§4.1) and 250 shuffles for public models (§4.3).

```python
def sharded(examples, logp, r, m, seed=0):
    rng = np.random.default_rng(seed); s = []
    for shard in np.array_split(np.asarray(examples), r):
        canon = logp(shard)
        s.append(canon - np.mean([logp(shard[rng.permutation(len(shard))]) for _ in range(m)]))
    s = np.asarray(s)
    return stats.t.sf(s.mean() / (s.std(ddof=1) / math.sqrt(r)), df=r - 1), s
rng = np.random.default_rng(2); N = 300
base, aff = rng.normal(-50, 5, N), rng.normal(0, 1, (N, N))
clean = lambda q: base[q].sum() + aff[q[:-1], q[1:]].sum()             # likes some pairs, not the canonical order
memorized = lambda q: clean(q) + 0.5 * np.sum(q[1:] == q[:-1] + 1)     # rewards each canonical successor
p_mem, _ = sharded(np.arange(N), memorized, 20, 10); p_clean, _ = sharded(np.arange(N), clean, 20, 10)
assert p_mem < 1e-4 and p_clean > 0.05                              # about 1e-6 and 0.67
```

**What it can't see.** The test only detects contamination that kept the canonical order. A test set that was shuffled, paraphrased, translated or reformatted before training is invisible to it, and a model that saw only a few copies may not show a signal. A large p-value is therefore not evidence of cleanliness. The test also assumes the published order is arbitrary. A benchmark sorted by topic or carrying sequential ids is not exchangeable, and even a clean model may prefer its natural order; that is why the authors filtered such subsets out of MMLU, and why they ask dataset creators to shuffle before release (§6). Run on public models (§4.3, Table 2), the test found little evidence of widespread contamination; the strongest result was Mistral-7B on ARC-Easy ($p = 0.001$). Other tools fill the gaps: $n$-gram overlap between training and test data (when you have the training data, as the GPT-3 and Llama 2 authors did; HELM's Appendix G collects such reports for the models it evaluates), fresh post-cutoff test sets, and canary strings that let a model's trainers filter a benchmark out.

## 8. Common mistakes, and how to spot them

- **Results zipped to the wrong items** (debug drill D1). `as_completed` yields futures in *finish* order. Collecting results from it and then zipping with the inputs silently scrambles them. Symptom: κ near 0.1–0.3 that changes from run to run, while every trace you open looks right. Use `pool.map` or iterate the futures in submission order, and carry the item id through every step.
- **An unpaired bootstrap for a paired comparison** (D2). Resampling the two models' questions independently throws away the shared difficulty, and the interval comes out about twice too wide. Resample one set of question indices for both.
- **Treating clustered questions as independent**: SEs too small by the square root of the design effect.
- **Comparing a dev score with a test score**, or tuning on the test split. In the build, GPT-4 scores κ = 0.515 on dev and 0.445 on test: the splits differ by more than most prompt changes.
- **Raw-verdict confusion in swapped orders**: "A" in the swapped call means the other model.
- **Taking the first `[[A]]` in a reply**: explanations often quote the format before deciding. Take the last one, and strip any `<think>` block.
- **Reporting percent agreement** instead of κ, and **reporting κ without naming the panel** it was measured against (see 🆕: the same judge can score 0.6 against experts and 0.05 against crowdworkers).
- **Plug-in pass@k**, $1-(1-c/n)^k$: biased low.
- **Mixing up multiple-choice rules**: `acc`, `acc_norm` and `acc_bytes` can pick different answers on the same log-probabilities.

## 9. How this is used in practice in 2026

Production teams follow the loop from §1. They log traces, do error analysis, write binary pass/fail judges for the failure modes that matter, and validate each judge's TPR and TNR on a held-out labeled set before trusting it (Hamel Husain's *LLM-as-a-Judge* guide). They then report corrected pass rates with intervals (HW3). Anthropic's *Demystifying evals for AI agents* adds the agent view: graders that check outcomes in the environment rather than the transcript, separate capability and regression suites, and many trials per task because agents are nondeterministic. Frameworks such as Inspect and lm-evaluation-harness standardize the plumbing. lm-evaluation-harness v0.4.13 (August 2026) is a reminder that the plumbing itself has bugs: it fixed few-shot prompts that leaked the question under test, a multiple-choice filter that scored correct answers as wrong, and group error bars up to about 3 times too narrow. Recent work questions what a single agreement number means. Agreement depends on which human panel you measured against, and a judge can be self-consistent without agreeing with people. Small local judges in particular need checking before you rely on them. On contamination, base models are now caught reciting test sets verbatim, and the cheap partial-prompt test raises false alarms on problems that postdate the model. Both are reasons to keep held-out, post-cutoff and private test sets. Sources and dates are in the README's 🆕 section.

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **Model B scores 83% and model A 80% on the same 400 questions. Is B better?** Not from those two numbers. Each score has $\mathrm{SE} \approx \sqrt{0.8 \cdot 0.2/400} = 0.02$, so the unpaired SE of the difference is about 0.027 and $z \approx 1.1$. The paired SE (eq. 7) is smaller when the models find the same questions hard, so compute it from the per-question differences. If there are clusters, use eq. 8. Then report the difference with its 95% interval.
2. **When is the paired SE smaller, and by how much?** Whenever the two models' per-question scores are positively correlated. The variance of the difference drops by $2\,\mathrm{Cov}(s_A, s_B)$; with equal variances and correlation $\rho$, by a fraction $\rho$ (half, at $\rho = 0.5$).
3. **Why κ rather than percent agreement, and what is κ for an always-pass judge?** Percent agreement rewards guessing the majority label. κ subtracts the agreement expected from the two raters' label frequencies alone. An always-pass judge has $p_o = p_e$, so $\kappa = 0$, however high its raw agreement.
4. **The corrected pass rate.** $p_{\text{obs}} = \text{TPR}\,\theta + (1-\text{TNR})(1-\theta)$, so $\hat\theta = (p_{\text{obs}} + \text{TNR} - 1)/(\text{TPR} + \text{TNR} - 1)$, clipped to $[0, 1]$ and valid only if $\text{TPR} + \text{TNR} > 1$. Its interval must include the sampling noise of the unlabeled verdicts and of the labeled set used to estimate TPR and TNR. A bootstrap resamples both.
5. **Position bias.** The tendency to prefer an answer because of where it appears. You measure it by judging every pair in both orders and counting how often the two verdicts agree after un-swapping, and how the disagreements lean (paper Table 2). The conservative rule declares a winner only if it wins in both orders, so an inconsistent pair becomes a tie.
6. **The contamination test.** If the model never saw the benchmark, the published order is exchangeable with any shuffle of it, so the canonical log-probability should not stand out. The sharded test compares canonical and shuffled log-probabilities inside many shards and runs a one-sided $t$-test on the differences. It never needs the training data, only log-probabilities. It can't detect contamination that didn't preserve the order, such as shuffled, paraphrased or reformatted copies, so a large p-value doesn't prove the model is clean.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (EleutherAI lm-evaluation-harness at <code>ddd6722</code>, v0.4.13)</summary>

1. **Requests per question.** For a 4-choice question, line 1390 builds 4 requests `(ctx, " " + choice)` (with `target_delimiter = " "`). With `acc_mutual_info` among the metrics, lines 1401–1405 append 4 more unconditional requests `("", " " + choice)`: 8 in total, hence the "~2x runtime" comment. The scored continuation for "Paris" is `" Paris"`, delimiter included.
2. **What `acc_norm` divides by.** Line 1494 uses `len(i) for i in choices`: characters of the choice *without* the delimiter, although the log-probability includes the delimiter's tokens. It is not a per-token average. Line 1495's byte length differs from it only for non-ASCII text, where one character takes several bytes (CJK characters take 3), so `acc_norm` and `acc_bytes` can disagree on such tasks. Your Exercise 2 uses the same convention.
3. **`exact_match` versus `acc`.** `is_greedy` (line 1549) is true when greedy decoding, token by token, would have produced exactly that continuation. `acc` only compares the choices' log-probabilities with each other. A model can rank the gold choice highest (acc = 1) while its greedy continuation is something else entirely, such as " The", so exact_match = 0.
4. **`mean_stderr` (metrics.py line 342).** It is Miller's eq. 1: the sample standard deviation with $n-1$, divided by $\sqrt n$. It assumes independent questions. For tasks with several questions per passage (DROP, RACE, SQuAD) it is too small. You would group the per-question scores by passage id and use eq. 4, as in Exercise 4.
5. **The v0.4.13 group stderr fix** (group.py lines 277–289, metrics.py lines 625–651). With `weight_by_size: false` the group score is the plain mean of $k$ subtask means, whose variance is $\frac{1}{k^2}\sum_i \mathrm{SE}_i^2$ (`unweighted_mean_stderr`). Before the fix the harness reported the pooled, size-weighted SE, which is dominated by the large subtasks. Two subtasks of 100 and 1,000 items, both with per-item SD 0.5: the correct SE is $\sqrt{0.05^2 + 0.0158^2}/2 = 0.026$, and the pooled formula gives $\sqrt{0.25/1100} = 0.015$, 1.7 times too narrow. The gap grows with the size imbalance.

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design outline: an evaluation system for a support assistant that ships weekly</summary>

**Prompt.** A customer-support assistant answers questions from a help-center corpus (retrieval plus an LLM). The team changes the prompt or the model every week. Design the system that decides whether each change ships, and that watches quality in production.

- **Requirements.** Catch regressions before release: a drop of 3 points in resolution quality, detected with 80% power. Results within an hour of a change. A cost ceiling per run. Every decision traceable to examples. Privacy: customer conversations are sensitive, so they stay inside the company's accounts and never go to a public tool.
- **Data.** Three sets. (1) A *regression* set of about 1,000 real, de-identified questions (from §4.4: 969 for $\omega^2 = 1/9$ and a 3-point effect), stratified by intent, refreshed quarterly, with a frozen core for comparability. (2) A *capability* set of hard cases harvested from production failures. (3) A 200-trace human-labeled *meta-eval* set per judge, split dev/test. Questions that share an article are clusters.
- **Scorers.** Code checks first, because they are cheap and exact: does the cited article exist, are URLs valid, is the answer in the right language, did a refusal happen when it shouldn't. Then one binary LLM judge per failure mode from error analysis (wrong policy stated, missing step, hallucinated feature), each with a written pass/fail definition and few-shot examples from the dev labels.
- **Judge training and validation.** Iterate each judge's prompt on dev, then report TPR and TNR on test, with intervals. Ship a judge only if TPR + TNR clears a set bar (for example 1.6). Re-validate it whenever the judge model changes. Pin the judge's model version, and run the judge at temperature 0.
- **Evaluation of a change.** Run old and new systems on the same questions. Report per-judge corrected pass rates (Rogan–Gladen) and the *paired* difference with a clustered interval. Block the release when the interval's lower bound is below −3 points on any critical judge. For pairwise "which answer is better" checks, judge in both orders and use the conservative rule.
- **Serving and monitoring.** Sample 1–2% of production traffic into the same judges asynchronously. Track the corrected rates per intent on a dashboard with intervals, and alert on drift. Route low-confidence and disagreeing cases to a human review queue, and feed new failures back into the capability set.
- **Cost.** Judge calls ≈ (questions × judges × 2 orders, for pairwise) per run. Cache by request hash, so unchanged items are free. Use a small judge for the cheap checks and a stronger one only where the small one measured poorly. Example: 1,000 questions × 4 judges × 1 call × 1,500 tokens ≈ 6M tokens per run.
- **Risks.** Judge drift when the provider updates a model (pin versions, keep the meta-eval to re-check). Position, length and self-preference bias (both orders, length-controlled analysis, a judge from a different model family). Overfitting the prompt to the regression set (keep a hidden holdout). Contamination of public benchmarks (prefer private, fresh sets). Goodhart's law: a judge score that becomes the target stops measuring quality, so keep reading traces.

</details>
