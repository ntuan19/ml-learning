# Week 24 lecture notes · MLOps and capstone

These notes are the lesson. Run every code block top to bottom in one session: each `assert` checks a claim in the text.

**Notation.** $P$ is the reference distribution, $Q$ production. A drift test compares $N$ reference rows with a batch of $n$ production rows. With bins, $p_i$ and $q_i$ are the reference and production fractions in bin $i$. In a release, the champion's per-example scores are $a_i$ and the challenger's are $b_i$, both in $[0, 1]$, on the same $n$ examples; $d_i = b_i - a_i$. $z_q$ is the standard normal $q$-quantile ($z_{0.95} = 1.645$).

## 0. Learning objectives

By the end you can:
1. Name the ways an ML system piles up hidden debt (Sculley et al. 2015), and score a system with the ML Test Score.
2. Make training reproducible (hash splits, pinned code, config and data, fingerprints), and find the reason two runs disagree.
3. Prevent training/serving skew and label leakage with data contracts, fit-time statistics and point-in-time joins.
4. Detect drift with PSI, KS, MMD and CUSUM, derive how each behaves when nothing changed, and design a monitor with a stated false-alarm budget.
5. Estimate accuracy without labels (CBPE, BBSE), and say when the estimate lies.
6. Gate a release with a paired one-sided bound plus slice checks, and work out how many eval examples you need.

## 1. An ML system is mostly not ML

**Intuition.** The model is the engine; the product is the whole car. Sculley et al.'s Figure 1 draws the ML code as a small box inside a ring of data collection, feature extraction, configuration, serving and monitoring. Most failures happen in the ring, silently: nothing throws when a feature's units change.

```
 raw data ─► contract checks ─► features (point-in-time) ─► train ─► eval + gate ─► registry ─► serve
     ▲                                                                                        │
     └──── labels (late) ◄──── monitor: inputs, drift, predictions, latency, quality ◄────────┘
```

**Debt** is the cost you pay later for speed now. The ML-specific kinds: *entanglement* (CACE, Changing Anything Changes Everything), *data dependencies* no compiler can see, *feedback loops*, glue code and *configuration* nobody tests ([paper guide](../../papers/ml-tech-debt.md)).

**A measuring stick.** Breck et al.'s *ML Test Score* has 28 tests, 7 each for data, model, infrastructure and monitoring: half a point for a manual test, a full point for an automated one. The final score is the **minimum** of the four section sums, so extra model tests can't make up for missing monitoring. Sections of 3, 3.5, 3.5 and 2.5 score 2.5, "reasonably tested" in their Table V.

Each exercise this week is one of those tests, made executable:

| Stage | This week | ML Test Score test |
|---|---|---|
| Split | Ex 1 `stable_split`, D2 | Infra 1: training is reproducible |
| Contract | Ex 2 `validate_batch` | Data 1: feature expectations are captured in a schema; Monitor 2: data invariants hold in training and serving inputs |
| Features | Ex 7 `point_in_time_join`, D1 | Monitor 3: training and serving features compute the same values |
| Drift | Ex 3 `psi`, 4 `ks_2samp`, 8 MMD | Monitor 2 |
| Metric streams | Ex 5 `cusum` | Monitor 6–7: no regression in latency, throughput or RAM, or in prediction quality on served data |
| No labels yet | Ex 6 `cbpe_accuracy`, 9 `bbse` | Monitor 7 |
| Release | Ex 10 `promotion_gate` | Model 6: quality is sufficient on important slices; Infra 4: model quality is validated before attempting to serve it |

## 2. Reproducibility: the same inputs give the same model

**Intuition.** A run is a recipe: if you can't list every ingredient, you can't bake the same cake twice, or tell whether the new cake is better because of the flour or the oven. A run depends on code, config, data, environment and randomness, so pin each one. Record the commit and refuse a dirty tree, hash the config as canonical JSON, hash the data's content (not its path), lock library versions, and fix seeds. Some GPU kernels are nondeterministic, so state a run-to-run tolerance.

**Hash splits.** A random split reshuffles when the data grows, so last month's test rows land in this month's training set. A hash split decides each key alone:

$$u(k) = \frac{\text{first 8 bytes of } \mathrm{sha256}(\texttt{salt:}k)}{2^{64}} \in [0, 1), \qquad k \in \text{test} \iff u(k) < f.$$

It is (1) the same in every process, unlike Python's `hash()` of a string, which is salted per process (`PYTHONHASHSEED`); (2) stable as data grows; (3) group-aware if you hash the *user id*, so a user's rows never straddle train and test; (4) nested, since $u < 0.1 \Rightarrow u < 0.2$; and (5) reshuffled by a new salt: a key lands on the same side under two salts with probability $f^2 + (1-f)^2 = 0.68$ at $f = 0.2$ (Exercise 1).

```python
import hashlib, os, subprocess, sys
import numpy as np, pandas as pd
from statistics import NormalDist
from scipy import stats

def u(key, salt="v1"):
    return int.from_bytes(hashlib.sha256(f"{salt}:{key}".encode()).digest()[:8], "big") / 2**64

keys = [f"user-{i}" for i in range(20_000)]
uu = np.array([u(k) for k in keys])
assert abs((uu < 0.2).mean() - 0.2) < 0.01                       # the fraction is right
assert np.all((uu < 0.1) <= (uu < 0.2))                          # nested
u2 = np.array([u(k, salt="v2") for k in keys])
assert abs(((uu < 0.2) == (u2 < 0.2)).mean() - (0.2**2 + 0.8**2)) < 0.01   # a new salt: 0.68 agree
```

**Why D2 happens.** A `set` of strings iterates in an order set by the per-process hash salt. Build features from `set(columns)` and a scoring job in another process may stack them differently, multiplying tenure by the weight learned for spend, with no error. Save an explicit, ordered feature list in the artifact.

```python
code = "print(list({'tenure', 'monthly_spend', 'support_calls', 'plan_price', 'region_code', 'age'}))"
orders = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONHASHSEED": str(s)}).stdout for s in range(8)}
assert len(orders) > 1                                           # same code, different column order
```

## 3. Data contracts, skew and leakage

**Intuition.** A data contract is a type signature for a table. Code has a compiler; data has nothing unless you write the checks (Sculley et al. §3; ML Test Score Data 1 and Monitor 2).

**Definition.** Per column: presence, dtype, the largest null fraction, uniqueness, a range, an allowed set. Check every batch before training and before serving, and report *every* violation as a `(column, check)` pair. In Exercise 2 a boolean is not a valid numeric feature (although `True + True == 2`), a null counts once (under "nulls", not again under range), and an unknown check kind raises. For example, with `age` in 18–100 and at most 1% nulls, and `plan` in {basic, pro}, a batch with 3% null ages, one age of 140 and a plan spelled "Pro" violates `(age, max)`, `(age, nulls)` and `(plan, allowed)`.

### 3.1 Training/serving skew

Skew means the model sees different feature values online than in training for the same entity: two code paths, different statistics, stale values, different missing-value defaults. D1 is the statistics case: `_standardize` uses the mean and standard deviation of *whatever batch it gets*, like grading on a curve. On the full test set that is close to the training statistics, so offline evaluation looks fine; a single row gives $0/0$, and a batch of high spenders is re-centered to look average.

```python
mu, sd = np.array([24.0, 60.0]), np.array([17.0, 30.0])         # training statistics, saved at fit time
row = np.array([[3.0, 140.0]])                                   # one new, high-spend customer
with np.errstate(invalid="ignore"):
    own = (row - row.mean(axis=0)) / row.std(axis=0)
assert np.isnan(own).all()                                       # 0 / 0
assert np.allclose((row - mu) / sd, [[-21 / 17, 80 / 30]])       # what the model was trained to read
```

The fix: fitted statistics live in the artifact, and one code path computes features for training and serving. The test: a row's score must not depend on its batch-mates.

### 3.2 Point-in-time correctness

**Intuition.** Training should replay history as it happened. For an event at time $t$, use feature values *known before* $t$. Joining the latest value leaks the future: "support calls in the last 30 days", computed today, includes the angry calls made after the customer decided to leave. Two rules make the join honest (Exercise 7):
1. **Strictly earlier** (`feature_ts < t`): a row stamped at the same instant may have been computed *from* the event, as when the purchase you predict updates "total purchases".
2. **A time-to-live (TTL):** the online store expires old values, so training must too. A value exactly TTL old is still valid, as in `merge_asof(tolerance=...)`.

**Worked example.** Events at 01-03 and 01-10; feature values at 01-01 (1.0), 01-03 (2.0) and 01-08 (3.0); TTL 2 days. The first event gets 1.0 (01-03 is the same instant), the second 3.0 (exactly 2 days old).

```python
ev = pd.DataFrame({"user": ["a", "a"], "ts": pd.to_datetime(["2026-01-03", "2026-01-10"])})
ft = pd.DataFrame({"user": ["a"] * 3, "feature_ts": pd.to_datetime(["2026-01-01", "2026-01-03", "2026-01-08"]),
                   "f": [1.0, 2.0, 3.0]})
j = pd.merge_asof(ev, ft, left_on="ts", right_on="feature_ts", by="user", direction="backward",
                  allow_exact_matches=False, tolerance=pd.Timedelta(days=2))
assert j["f"].tolist() == [1.0, 3.0]
```

## 4. Tracking, versioning and the registry

This is the CMU lab's subject, so only the ideas. **DVC** versions data and pipelines (content hashes, a DAG, `dvc repro` reruns stale stages). **MLflow tracking** logs each run's parameters, metrics, tags (commit, data hash) and artifacts. The **registry** gives models versions and *aliases*: serving loads `models:/name@champion`, promotion moves the alias, rollback moves it back, atomically and audited. A running server loaded its model at startup, so it sees an alias move only after a reload. **Lineage** (version → run → commit + data + config) is real only if you can rebuild the version and get the same metrics: Lab 9's Task 4 and your capstone's two-run check.

Tracking and serving processes start with authentication off by default. Bind them to `127.0.0.1` (`mlflow ui --host 127.0.0.1`, `mlflow models serve -h 127.0.0.1`) and reach a remote one through an SSH tunnel (`ssh -L 5001:127.0.0.1:5001 you@host`), never `--host 0.0.0.0`.

## 5. Detecting drift

**Covariate shift** changes $P(x)$, **label shift** changes $P(y)$ with $P(x \mid y)$ fixed, **concept drift** changes $P(y \mid x)$, and **data-quality breaks** (new nulls, a new category, changed units) are the most common of all. Input drift isn't harm: a shift in an ignored feature is harmless, and concept drift can leave every input unchanged. So watch inputs, outputs (Sculley et al.'s *prediction bias*) and quality once labels arrive.

### 5.1 PSI is the symmetrized KL divergence

Bin each feature at the reference deciles, with $p_i$ and $q_i$ the reference and production fractions:

$$\mathrm{PSI} = \sum_i (q_i - p_i)\ln\frac{q_i}{p_i}.$$

**Derivation.** Split the sum: $\sum_i q_i \ln\frac{q_i}{p_i} - \sum_i p_i\ln\frac{q_i}{p_i} = \mathrm{KL}(Q\Vert P) + \mathrm{KL}(P\Vert Q)$. That is Jeffreys' J-divergence. Every bin contributes $\ge 0$, because $q_i - p_i$ and $\ln(q_i/p_i)$ always have the same sign.

**A Gaussian mean shift.** For $Q = \mathcal N(\delta, 1)$ and $P = \mathcal N(0, 1)$, $\ln\frac{q(x)}{p(x)} = \delta x - \frac{\delta^2}{2}$, whose mean under $Q$ is $\delta^2/2$; by symmetry both KLs are $\delta^2/2$, so $\mathrm{PSI} \approx \delta^2$. A 0.35 sd shift gives 0.1225; ten decile bins keep 0.117.

**The noise floor.** For small differences $\ln(q_i/p_i) \approx (q_i - p_i)/p_i$, so $\mathrm{PSI} \approx \sum_i (q_i - p_i)^2/p_i$, a scaled chi-square. With $\mathrm{Var}(q_i - p_i) \approx p_i(1-p_i)(\frac1n + \frac1N)$, when nothing changed

$$\mathbb E[\mathrm{PSI}\mid\text{no change}] \approx (B-1)\Big(\frac1n + \frac1N\Big) = 9\Big(\frac{1}{500} + \frac{1}{5000}\Big) = 0.0198$$

for $B = 10$. The rule of thumb (0.1 to watch, 0.25 to act) ignores $n$: with batches of 500, a 0.35 sd shift crosses 0.1 only about 88% of the time, a 0.25 sd shift about 20%. Floor empty bins at $\varepsilon$ ($10^{-4}$ in Exercise 3); out-of-range values fall in the open-ended end bins.

**Worked example.** Reference 0…9, 2 bins split at 4.5: $p = (0.5, 0.5)$. Current: six 0s and four 9s, $q = (0.6, 0.4)$. $\mathrm{PSI} = 0.1\ln 1.2 + 0.1\ln 1.25 = 0.0405$.

```python
p, q = np.array([0.5, 0.5]), np.array([0.6, 0.4])
kl = lambda a, b: np.sum(a * np.log(a / b))
assert np.isclose(np.sum((q - p) * np.log(q / p)), kl(q, p) + kl(p, q)) and np.isclose(kl(q, p) + kl(p, q), 0.0405465)
rng = np.random.default_rng(0)
def psi_q(r, c, B=10):
    e = np.quantile(r, np.arange(1, B) / B)
    pr = np.maximum(np.bincount(np.searchsorted(e, r, side="right"), minlength=B) / len(r), 1e-4)
    pc = np.maximum(np.bincount(np.searchsorted(e, c, side="right"), minlength=B) / len(c), 1e-4)
    return np.sum((pc - pr) * np.log(pc / pr))
null = [psi_q(rng.normal(size=5000), rng.normal(size=500)) for _ in range(400)]
assert abs(np.mean(null) - 9 * (1 / 500 + 1 / 5000)) < 0.003    # the noise floor, 0.0198
alt = np.array([psi_q(rng.normal(size=5000), rng.normal(0.35, 1, size=500)) for _ in range(400)])
assert 0.8 < (alt > 0.1).mean() < 0.95                           # a real 0.35 sd shift misses "PSI > 0.1" ~12% of the time
```

### 5.2 KS, and the large-n problem

The two-sample Kolmogorov–Smirnov statistic is the largest gap between the two empirical CDFs, $D = \sup_x |F_{\text{ref}}(x) - F_{\text{cur}}(x)|$. When nothing changed, and the data are continuous, $\sqrt{n_{\text{eff}}}\,D$ converges to the Kolmogorov distribution, with

$$n_{\text{eff}} = \frac{mn}{m+n}, \qquad P\big(\sqrt{n_{\text{eff}}}\,D > \lambda\big) \to Q(\lambda) = 2\sum_{k\ge1}(-1)^{k-1}e^{-2k^2\lambda^2}.$$

$n_{\text{eff}}$ appears because $\mathrm{Var}\big(F_m(x) - G_n(x)\big) = F(1-F)(\frac1m + \frac1n) = F(1-F)/n_{\text{eff}}$. The 5% critical value is $\lambda = 1.358$. For normals $\delta$ apart the gap peaks halfway, $D = 2\Phi(\delta/2) - 1$: 0.139 at 0.35 sd, so with $m = 5000$, $n = 500$ ($n_{\text{eff}} = 454.5$), $\lambda = 2.96$ and $p = 5\times10^{-8}$.

**The large-n problem.** A 0.02 sd shift (PSI 0.0004, harmless) with 200,000 rows a side gives $D = 0.008$, $\lambda = 2.52$, $p = 6\times10^{-6}$: "highly significant". A p-value answers "is it real?", not "does it matter?". At large $n$, threshold an effect size ($D$, PSI, a Wasserstein distance in sd units); at small $n$, the p-value keeps you from chasing noise. Evidently switches from KS to a normalized Wasserstein distance above 1,000 reference rows for this reason (code reading).

```python
D = lambda delta: 2 * NormalDist().cdf(delta / 2) - 1
assert np.isclose(D(0.35), 0.1389, atol=1e-4) and np.isclose(stats.kstwobign.isf(0.05), 1.3581, atol=1e-4)
assert stats.kstwobign.sf(np.sqrt(500 * 5000 / 5500) * D(0.35)) < 1e-7
assert stats.kstwobign.sf(np.sqrt(200_000 / 2) * D(0.02)) < 1e-5      # 'significant', and irrelevant
```

### 5.3 MMD: drift in more than one dimension at once

Per-column tests can't see a change in the *joint* distribution: if $x_4$ and $x_5$ stay $\mathcal N(0, 1)$ but their correlation goes from 0 to 0.3, every marginal test passes. Picture each sample as a landscape of Gaussian bumps, one per point; the maximum mean discrepancy is the distance between the two averaged landscapes (*kernel mean embeddings*). With $x, x' \sim P$, $y, y' \sim Q$ and $k(x, y) = \exp(-\lVert x - y\rVert^2 / 2\sigma^2)$,

$$\mathrm{MMD}^2(P, Q) = \mathbb E\,k(x, x') + \mathbb E\,k(y, y') - 2\,\mathbb E\,k(x, y).$$

For a *characteristic* kernel such as the Gaussian, it is zero only when $P = Q$. The unbiased estimator (Gretton et al. 2012, Lemma 6, eq. 3) leaves out the $i = j$ terms:

$$\widehat{\mathrm{MMD}}^2_u = \frac{1}{m(m-1)}\sum_{i\ne j}k(x_i, x_j) + \frac{1}{n(n-1)}\sum_{i\ne j}k(y_i, y_j) - \frac{2}{mn}\sum_{i,j}k(x_i, y_j).$$

The diagonal goes because $k(x, x) = 1$ always: keeping it (the biased V-statistic) adds $\big(1 - \mathbb E\,k(x, x')\big)/m + \big(1 - \mathbb E\,k(y, y')\big)/n$, up to $1/m + 1/n$ (0.022 for the 60-point, unit-bandwidth example below, where $\mathbb E\,k(x, x') = 1/3$). Without it the estimate is centered at 0 under no change, so often *negative*. Set $\sigma$ by the *median heuristic* (the median pooled pairwise distance).

**The permutation test.** With no change, the labels "reference" and "current" are exchangeable. Shuffle them $B$ times and count the shuffles that reach the observed statistic:

$$p = \frac{1 + \#\{b : \text{stat}_b \ge \text{stat}_{\text{obs}}\}}{1 + B}.$$

The $+1$ counts the observed labeling as one permutation, so $p \ge 1/(B+1)$ and $P(p \le \alpha) \le \alpha$ exactly. Without it you can report $p = 0$, which no finite number of shuffles supports. The cost is $O((m+n)^2)$, so subsample the reference.

```python
def mmd2u(X, Y, bw):
    k = lambda A, B: np.exp(-((A[:, None, :] - B[None, :, :]) ** 2).sum(-1) / (2 * bw**2))
    Kxx, Kyy, Kxy = k(X, X), k(Y, Y), k(X, Y)
    m, n = len(X), len(Y)
    return (Kxx.sum() - np.trace(Kxx)) / (m * (m - 1)) + (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1)) - 2 * Kxy.mean()
rng = np.random.default_rng(1)
vals = [mmd2u(rng.normal(size=(60, 2)), rng.normal(size=(60, 2)), 1.0) for _ in range(300)]
assert abs(np.mean(vals)) < 3 * np.std(vals) / np.sqrt(300) and min(vals) < 0   # unbiased, so sometimes negative
kb = lambda A, B: np.exp(-((A[:, None, :] - B[None, :, :]) ** 2).sum(-1) / 2)    # bandwidth 1
r2 = np.random.default_rng(2)
gap = [kb(A, A).mean() + kb(B, B).mean() - 2 * kb(A, B).mean() - mmd2u(A, B, 1.0)
       for A, B in (r2.normal(size=(2, 60, 2)) for _ in range(300))]
assert abs(np.mean(gap) - (1 - 1 / 3) * (2 / 60)) < 0.001                       # the V-statistic's bias, 0.022
X, Y = rng.normal(size=(200, 2)), rng.multivariate_normal([0, 0], [[1, .6], [.6, 1]], size=200)
assert min(stats.ks_2samp(X[:, j], Y[:, j]).pvalue for j in range(2)) > 0.01     # the marginals look fine
obs, Z = mmd2u(X, Y, 1.0), np.vstack([X, Y])
hits = sum(mmd2u(*np.split(Z[rng.permutation(400)], 2), 1.0) >= obs for _ in range(200))
assert (1 + hits) / (1 + 200) < 0.02                                             # the joint does not
```

### 5.4 Many tests: the false-alarm budget

With $m$ independent tests at level $\alpha$, $P(\text{at least one false alarm}) = 1 - (1-\alpha)^m$: twenty tests at 0.05 give 0.64, and soon nobody reads the pages. **Bonferroni** runs each test at $\alpha/m$; by the union bound $P(\bigcup_j A_j) \le \sum_j P(A_j) = \alpha$, no independence needed. The capstone's reference monitor runs $m = 31$ tests (6 KS, 2 chi-square, 8 null-rate, 15 correlation) at family $\alpha = 0.005$, each at $1.6\times10^{-4}$. On `evaluate.py`'s 600 clean batches (2% budget) it measured 0.0% false alarms; family 0.01 gave 0.5%, family 0.05 gave 2.3% (fails), and no correction 76%.

Holm's step-down method keeps Bonferroni's guarantee with more power; Benjamini–Hochberg controls the false *discovery* rate, for listing which features moved; one multivariate test (MMD) is a third route. Evidently flags dataset drift only when half the columns drift, which suppresses false alarms and misses one broken column (code reading, question 4).

```python
assert np.isclose(1 - 0.95**20, 0.6415, atol=1e-4)
assert np.isclose(0.005 / 31, 1.6e-4, atol=2e-6)
```

## 6. CUSUM: catching a small shift that persists

**Intuition.** A fixed threshold catches spikes but misses a small shift that lasts. CUSUM is a debt counter: bad days add to it, good days pay it down, never below zero.

**Derivation.** Standardize so that $z \sim \mathcal N(0, 1)$ in control and $\mathcal N(\delta, 1)$ after a change. One observation's log-likelihood ratio is

$$\ell(z) = \ln\frac{\varphi(z-\delta)}{\varphi(z)} = \delta z - \frac{\delta^2}{2} = \delta\Big(z - \frac{\delta}{2}\Big).$$

The change time is unknown, so take the largest sum of $\ell$ over all start points; Page's recursion $S_t = \max(0, S_{t-1} + \ell(z_t))$ computes it in one pass. Divide by $\delta$:

$$S^+_t = \max(0,\ S^+_{t-1} + z_t - k), \qquad k = \frac{\delta}{2}, \qquad \text{alarm when } S^+_t > h.$$

The two-sided chart adds $S^-_t = \max(0, S^-_{t-1} - z_t - k)$ (Exercise 5). $k$ is half the shift you care about; $h$ trades false alarms against delay; the clamp at zero means good news isn't banked.

**Average run length.** The NIST e-Handbook gives, for $k = 0.5$ and $h = 4$, a one-sided ARL₀ (mean time to a false alarm) of 336 and an ARL₁ of 8.38 for a 1σ shift. Two one-sided charts false-alarm at $1/336 + 1/336$, so the two-sided ARL₀ is about 168. Siegmund's approximation $\big(e^{-2\Delta b} + 2\Delta b - 1\big)/(2\Delta^2)$, with $\Delta = \mu - k$ and $b = h + 1.166$, gives 338 and 8.34. A 3σ threshold on single points has a similar ARL₀ (370) but needs about 44 points to see a 1σ shift.

```python
def run_lengths(shift, k=0.5, h=4.0, chains=4000, max_t=5000, seed=0):
    rng = np.random.default_rng(seed)
    hi, lo, rl, alive = np.zeros(chains), np.zeros(chains), np.full(chains, max_t), np.ones(chains, bool)
    for t in range(1, max_t + 1):
        x = rng.normal(shift, 1.0, chains)
        hi, lo = np.maximum(0, hi + x - k), np.maximum(0, lo - x - k)
        fired = alive & ((hi > h) | (lo > h)); rl[fired] = t; alive &= ~fired
        if not alive.any(): break
    return rl
arl = lambda mu, k=0.5, h=4.0: (np.exp(-2 * (mu - k) * (h + 1.166)) + 2 * (mu - k) * (h + 1.166) - 1) / (2 * (mu - k) ** 2)
assert abs(arl(0.0) - 336) < 5 and abs(arl(1.0) - 8.38) < 0.1
assert abs(run_lengths(0.0).mean() - arl(0.0) / 2) / (arl(0.0) / 2) < 0.1        # two-sided: about 168
assert abs(run_lengths(1.0).mean() - 8.38) < 0.4
assert abs(1 / (2 * NormalDist().cdf(-3)) - 370.4) < 0.1 and abs(1 / NormalDist().cdf(-2) - 44) < 0.1   # the 3-sigma chart (ARL1 one tail only)
```

Feed CUSUM a standardized daily metric (mean prediction, a drift statistic, the error rate once labels arrive); remove weekly seasonality first.

## 7. Performance without labels

Labels arrive late (chargebacks after 30–90 days) or never (a blocked transaction).

### 7.1 Confidence-based performance estimation (CBPE)

If the model is calibrated on production data, row $i$ is correct with probability $c_i = \max_k \hat p_k(x_i)$, independently given the inputs, so the number correct is Poisson-binomial with mean $\sum_i c_i$ and variance $\sum_i c_i(1-c_i)$:

$$\widehat{\mathrm{acc}} = \frac1n\sum_i c_i, \qquad \mathrm{sd} = \frac{\sqrt{\sum_i c_i(1-c_i)}}{n}.$$

**Worked example.** Confidences $(0.9, 0.6, 0.8, 0.7)$ give $0.75 \pm \sqrt{0.70}/4 = 0.75 \pm 0.209$. CBPE holds under covariate shift with calibration intact: the mix of easy and hard rows changes, and the model still knows how sure to be. Under concept drift it keeps reporting the old accuracy, so pair it with the labels that do arrive. NannyML, which popularized it, recalibrates on reference data first.

```python
c = np.array([0.9, 0.6, 0.8, 0.7])
est, sd = c.mean(), np.sqrt(np.sum(c * (1 - c))) / len(c)
acc = (np.random.default_rng(3).uniform(size=(100_000, 4)) < c).mean(axis=1)   # a calibrated model's real accuracy
assert np.isclose(est, 0.75) and abs(acc.mean() - est) < 0.003 and abs(acc.std() - sd) < 0.003
```

### 7.2 Black-box shift estimation (BBSE)

**Label shift**: $q(y) \ne p(y)$ but $q(x \mid y) = p(x \mid y)$ (in flu season flu is commoner, but a flu case looks the same). Then $q(\hat y = i \mid y = j) = p(\hat y = i \mid y = j)$, so

$$q(\hat y = i) = \sum_j p(\hat y = i \mid y = j)\,q(y = j) = \sum_j \underbrace{P_{\text{src}}(\hat y = i, y = j)}_{C_{ij}}\ w_j, \qquad w_j = \frac{q(y = j)}{p(y = j)}.$$

Measure $\hat\mu$ (predicted-class frequencies on unlabeled production data) and $\hat C$ (the joint confusion matrix on labeled source data), solve $\hat C w = \hat\mu$, clip, and read off $q(y) = w \odot p(y)$ (Exercise 9). Lipton, Wang and Smola (ICML 2018) prove consistency when $C$ is invertible, with error growing like $1/\sigma_{\min}(C)$: a weak classifier is a poor shift estimator. The weights reset thresholds or reweight retraining, and a large $\lVert w - 1\rVert$ is itself an alarm.

**Worked example.** $C = \begin{bmatrix}0.4 & 0.1\\ 0.1 & 0.4\end{bmatrix}$ (rows $\hat y$), so $p(y) = (0.5, 0.5)$. A true prior of $(0.8, 0.2)$ gives $w = (1.6, 0.4)$ and $\mu = Cw = (0.68, 0.32)$. Counting predictions says 68%; BBSE recovers 80%.

```python
C = np.array([[0.40, 0.10], [0.10, 0.40]])
p_src = C.sum(axis=0)
mu = C @ (np.array([0.8, 0.2]) / p_src)
assert np.allclose(mu, [0.68, 0.32]) and np.allclose(np.linalg.solve(C, mu) * p_src, [0.8, 0.2])
```

## 8. The release gate

The champion $a$ and the challenger $b$ are scored on the same $n$ examples. Is $b$ at least as good (non-inferiority), or better (superiority)?

**Paired differences.** Work with $d_i = b_i - a_i$. Then

$$\mathrm{Var}(d) = \mathrm{Var}(a) + \mathrm{Var}(b) - 2\,\mathrm{Cov}(a, b).$$

Hard questions are hard for both, so the covariance is positive and the paired standard error is much smaller. For 0/1 scores only discordant examples matter: with $p_{10} = P(a \text{ right}, b \text{ wrong})$ and $p_{01}$ the reverse, $\bar d = p_{01} - p_{10}$ and $\mathrm{Var}(d) = p_{01} + p_{10} - (p_{01} - p_{10})^2$.

**Worked example.** $n = 500$, accuracies 0.70 and 0.75, $p_{10} = 0.05$, $p_{01} = 0.10$. Then $\mathrm{Var}(d) = 0.1475$, so the paired standard error is $0.0172$, against $0.0282$ unpaired; the implied covariance is $0.125$. The lower bound is $0.05 - 1.645 \times 0.0172 = 0.022$ paired, against $0.004$ unpaired.

**One-sided.** Only "the challenger is worse" blocks a release, so use a one-sided 95% lower bound, $\mathrm{lcb} = \bar d - 1.645\,\mathrm{se}$, not a two-sided 1.96. **Non-inferiority** ($\mathrm{lcb} > -\text{margin}$) fits a change that buys latency or cost (capstone Track C); **superiority** ($\mathrm{lcb} > 0$) fits a change meant to improve quality (Tracks A, B, D).

**Slices.** An average gain can hide a slice regression (ML Test Score Model 6). Exercise 10 fails any slice of at least `min_slice_size` rows with mean $d$ below $-$`slice_margin`. Small slices are noisy: at $\mathrm{Var}(d) = 0.2$, a 30-row slice mean has sd 0.082, so an unchanged model fails a $-0.05$ check 27% of the time (2.6% at $\mathrm{Var}(d) = 0.02$). Make important slices big or widen their margin; never drop them silently.

**How big must $n$ be?** To detect a true gain $\delta$ with power $1-\beta$ using a one-sided level-$\alpha$ test,

$$n = \frac{(z_{1-\alpha} + z_{1-\beta})^2\,\mathrm{Var}(d)}{\delta^2}.$$

A 5-point gain with 20% discordant examples ($\mathrm{Var}(d) = 0.1975$) needs $n = 489$ at 80% power. Non-inferiority within 1 point for an equal model that flips 2% of answers ($\mathrm{Var}(d) = 0.02$) needs $n = 1{,}237$. Round up.

```python
z = NormalDist().inv_cdf
var_d = 0.10 + 0.05 - 0.05**2
assert np.isclose(var_d, 0.1475) and np.isclose((0.70 * 0.30 + 0.75 * 0.25 - var_d) / 2, 0.125)
assert np.isclose(0.05 - z(0.95) * np.sqrt(var_d / 500), 0.0217, atol=1e-4)
need = lambda var, delta: (z(0.95) + z(0.80)) ** 2 * var / delta**2
assert int(np.ceil(need(0.1975, 0.05))) == 489 and int(np.ceil(need(0.02, 0.01))) == 1237
rng = np.random.default_rng(4)
def power(n, p01, p10, margin, trials=4000):
    uu = rng.uniform(size=(trials, n))
    d = np.where(uu < p01, 1.0, np.where(uu < p01 + p10, -1.0, 0.0))
    return (d.mean(1) - z(0.95) * d.std(1, ddof=1) / np.sqrt(n) > -margin).mean()
assert abs(power(489, 0.125, 0.075, 0.0) - 0.8) < 0.03 and abs(power(1237, 0.01, 0.01, 0.01) - 0.8) < 0.03
assert abs(NormalDist().cdf(-0.05 / np.sqrt(0.2 / 30)) - 0.27) < 0.005
```

The offline gate is necessary, not sufficient: then canary a small share of live traffic, and keep rollback one alias move away (ML Test Score Infra 6 and 7).

## 9. Monitoring design: what to watch, and who gets paged

| Layer | What to watch | How |
|---|---|---|
| System | latency p50/p95/p99, error rate, throughput | Prometheus histograms and counters, Grafana (CMU Lab 8) |
| Data | contract violations, null rates, new categories, drift per column and jointly | §3, §5 |
| Model | prediction distribution against the label distribution (prediction bias), CBPE, BBSE weights | §7 |
| Quality | accuracy on labels as they arrive, sliced; a CUSUM on the daily error rate | §6, §8 |
| Business | the outcome the model exists for (conversion, losses, complaints) | product analytics |

Sculley et al. add *action limits* (hard daily caps on what the system may do, with an alarm when hit) and SLOs for *upstream producers*.

An alarm is a product: a budget (pages per week), a statistic with known null behavior, a corrected level, a minimum effect worth acting on, a runbook, an owner, and a test that it fires (inject a synthetic shift, as `evaluate.py` does). Mind feedback loops: a fraud model never learns whether a blocked transaction was fraud, so keep a small random holdout (Sculley et al. §4). The capstone's reference monitor (one test per column per failure mode, one per numeric pair, Bonferroni at 0.005) raised no false alarm on 600 clean batches and caught every shift on at least 99.5% of batches.

## 10. Common mistakes, and how to spot them

- **Batch statistics at serving time** (D1): a row's score must be the same alone and in any batch.
- **Feature order from a `set`** (D2): train under two `PYTHONHASHSEED` values and compare fingerprints.
- **A random row split, not a hash split by group**: the same users in train and test.
- **Joining the latest feature value**: an offline AUC too good to be true.
- **Many uncorrected drift tests**: measure the false-alarm rate on replayed clean data before shipping.
- **Tests that drop NaN, or a chi-square over the reference's categories only**: blind to the two most common data breaks.
- **p-values at huge $n$**: everything "drifts". Threshold effect sizes instead.
- **A PSI threshold that ignores $n$**: the noise floor is $(B-1)(\frac1n + \frac1N)$.
- **An unpaired standard error or a two-sided $z$ in a gate**: too conservative, so good models get blocked.
- **Averaging the ML Test Score sections**: the score is the minimum.
- **A tracking server on `0.0.0.0`**: anyone on the network can overwrite your models. Bind to `127.0.0.1`; use an SSH tunnel.

## 11. How this is used in practice in 2026

- **Tooling.** MLflow 3.x for tracking, registry aliases and GenAI tracing and evaluation (3.18 added online evaluation and statistical comparison of runs; 🆕); DVC for data; W&B as the hosted alternative; Evidently, NannyML and alibi-detect for drift and CBPE; Prometheus and Grafana for system metrics; Feast for point-in-time joins.
- **LLMOps.** The unit of monitoring is a *trace* (prompt, retrieved documents, tool calls, output, latency, cost). Online evaluation runs code checks and calibrated judges (Week 22) on sampled traffic, golden sets run in CI, prompts are versioned like models, and canaries roll back automatically (the "andon cord" in MLU's LLMOP). Unstructured drift is tested on embeddings with MMD or sequential tests such as monitoring-by-betting (🆕).
- **Research.** Which shifts are *harmful*? CALD alarms only when a tabular foundation model is likely to fail; Vaquet and Hinder show that better drift detection doesn't always mean better models under mild drift (🆕).

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **A model that did well offline fails online although "nothing changed". Three mechanisms, and the test that catches each.** (a) Training/serving skew, for example serving-time statistics computed from the request batch (D1): assert that a row's score doesn't depend on its batch. (b) Label leakage from joining features recorded after the event: rebuild the training set with a point-in-time join, strictly earlier, with a TTL (Exercise 7), and see the offline score fall to the online one. (c) Drift between training and production data: per-column and joint drift tests on live batches with a corrected level (§5), plus quality on late labels.
2. **What is PSI, how does it relate to KL, and why can a KS test call a harmless shift "highly significant"?** $\sum(q_i - p_i)\ln(q_i/p_i) = \mathrm{KL}(Q\Vert P) + \mathrm{KL}(P\Vert Q)$, about $\delta^2$ for a Gaussian mean shift of $\delta$ sd, with a noise floor of $(B-1)(1/n + 1/N)$. KS's p-value depends on $\sqrt{n_{\text{eff}}}D$: at 200,000 rows a side, a 0.02 sd shift gives $D = 0.008$, $\lambda = 2.52$ and $p = 6\times10^{-6}$, although its PSI is 0.0004. Significance grows with $n$; importance doesn't.
3. **Twenty drift tests per batch at 0.05 each: how often does a clean batch alarm, and how do you fix it?** $1 - 0.95^{20} = 64\%$ if independent. Run each at $\alpha/m$ (Bonferroni: $P(\text{any}) \le \alpha$ by the union bound), or use Holm, or Benjamini–Hochberg when you want the list of drifted features, or one multivariate test. Then measure the false-alarm rate on replayed clean data.
4. **Derive the CUSUM update. What do $k$ and $h$ control?** The log-likelihood ratio of $\mathcal N(\delta, 1)$ against $\mathcal N(0, 1)$ is $\delta(z - \delta/2)$. Maximizing its running sum over the unknown change time gives $S_t = \max(0, S_{t-1} + z_t - k)$ with $k = \delta/2$, after dividing by $\delta$. $k$ is half the shift you want to detect; $h$ sets the trade between the false-alarm interval (ARL₀ ≈ 168 two-sided at $k = 0.5$, $h = 4$) and the delay (ARL₁ ≈ 8.4 for 1σ).
5. **Labels arrive 60 days late. How do you estimate accuracy now, and when does the estimate lie?** CBPE: the mean of the max predicted probability, with sd $\sqrt{\sum c_i(1-c_i)}/n$, valid while the model stays calibrated, which covariate shift can allow. It lies under concept drift, when $P(y\mid x)$ changes and the confidences don't. Under pure label shift, use BBSE: solve $Cw = \mu$ for the class weights and reweight.
6. **Why does a release gate use paired differences and a one-sided bound? How many examples do you need to detect a 5-point gain?** Pairing removes the shared per-example difficulty: $\mathrm{Var}(d) = \mathrm{Var}(a) + \mathrm{Var}(b) - 2\mathrm{Cov}$, with a large positive covariance. One-sided because only "the challenger is worse" blocks a release. $n = (z_{0.95} + z_{0.80})^2\,\mathrm{Var}(d)/\delta^2 = 489$ for $\delta = 0.05$ with 20% of examples discordant.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (Evidently `src/evidently/legacy/calculations/` at `34771fe`)</summary>

1. **Default test for a numeric column with 5,000 reference rows and many distinct values (`registry.py` lines 137–160).** `wasserstein_stat_test`: the first Wasserstein distance divided by the reference standard deviation, flagged at $\ge 0.1$ (its `default_threshold`). For a pure location shift that normalized distance is the shift in standard deviations, so "drift" means a shift of 0.1 sd or more. With 1,000 reference rows or fewer, numeric columns get a KS p-value at 0.05 (or chi-square / z-tests when there are 5 values or fewer). The switch exists because of §5.2: above about 1,000 rows, p-value tests flag shifts too small to matter, while a distance threshold doesn't move with $n$. Note that `n_values` counts reference *and* current values, so the current batch can change which test runs.
2. **What PSI's binning really does (`psi.py` lines 37–56, `utils.py` lines 16–42).** The docstring says "based on reference quantiles". For a numeric column with more than 20 distinct reference values, the code calls `np.histogram_bin_edges` on the *pooled* reference and current data with `bins="sturges"`: equal-width bins, $\lceil\log_2 5500\rceil + 1 = 14$ of them for 5,000 + 500 rows. `n_bins=30` reaches `get_binned_data` as `n` and is never used on that branch. So the bins move with every batch (one outlier in the current batch widens them all), PSI values from different batches aren't comparable, and on skewed data most rows fall in one or two equal-width bins, which costs sensitivity. Exercise 3 bins at fixed reference deciles.
3. **A new category in 2% of current rows (`utils.py` lines 44–58).** Its reference fraction 0 is replaced by 0.0001 (the smallest nonzero reference fraction is far above 0.0001), so it contributes $(0.0001 - 0.02)\ln(0.0001/0.02) = 0.105$, and PSI is about 0.106: just over the 0.1 threshold. At 1% the term is 0.046 and nothing is flagged. Whether a real data break alarms depends on the arbitrary fill value. Your Exercise 3 has the same sensitivity to $\varepsilon$, which is why the capstone monitor tests categories with a chi-square over the union of categories instead.
4. **`get_dataset_drift` with `drift_share=0.5` (`data_drift.py` lines 402–410).** Dataset drift needs at least half the columns flagged: 4 of the build's 8. Each of the six build shifts touches one column (mean, scale, category mix, new category, nulls) or no single column at all (the correlation shift), so the dataset-level flag fires for none of them. With 20 independent columns each flagged 5% of the time on clean data, $P(\text{any column}) = 0.64$ but $P(\ge 10 \text{ columns}) = 1.1\times10^{-8}$: the rule controls false alarms by giving up on localized drift, which is the common kind.
5. **`p_value <= threshold` (`ks_stattest.py` lines 36–50) against `value >= threshold` (`wasserstein_distance_norm.py` lines 37–52).** On clean data a KS p-value is uniform at every $n$, so each column is flagged 5% of the time forever; under any fixed shift, however small, $p \to 0$ as $n$ grows. A distance behaves the other way. On clean data it shrinks toward 0 like $1/\sqrt n$, so false flags vanish as $n$ grows: with 5,000 reference rows, the normed $W_1$ averages 0.060 at 500 current rows, where about 5% of clean batches still reach 0.1, and 0.026 at 5,000 current rows, where essentially none do. A 0.1 sd shift sits on the threshold and is flagged only about half the time (about 55% at $n = 500$), and a 0.3 sd shift every time. The p-value measures *detectability*, the distance measures *size*; a production monitor needs to know which one it is thresholding.

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design model answer: a card-fraud model at 2,000 transactions per second, with labels 30–90 days late</summary>

- **Requirements.** p99 scoring latency within the authorization budget (say 50 ms); a target precision at a fixed alert rate the review team can handle; a cap on false declines (customer friction); an audit trail for every decision; no single model version blocking more than an action limit per hour.
- **Data.** Transaction stream, account and merchant history, device signals; labels from chargebacks (30–90 days late) and analyst reviews (days). Point-in-time joins for every aggregate feature ("spend in the last hour", computed from events strictly earlier than the transaction), with TTLs matching the online store. Data contracts on the stream; hash splits by *account*, plus an out-of-time test month, because fraud patterns move.
- **Model.** Gradient-boosted trees on aggregates as the champion (fast, calibratable), with a sequence model over recent transactions as a challenger. Calibrate the scores, since thresholds and CBPE both depend on calibration.
- **Training.** Weekly retraining on matured labels (older than 90 days) plus analyst labels. Reweight for label shift with BBSE, since the fraud rate moves seasonally. A fixed random holdout (for example 0.5% of low-risk traffic approved without blocking, under a loss cap) gives unbiased labels for traffic the model would have blocked: it breaks the feedback loop.
- **Evaluation.** A paired gate on the same out-of-time month: superiority on precision at the operating alert rate, non-inferiority on false declines, slices by merchant category, region and card type with minimum sizes; $n$ from the power formula. Then a shadow run on live traffic, then a 5% canary.
- **Serving.** A feature service with online aggregates, the model loaded by registry alias, fall back to rules if the model or features time out. Log every score, feature vector hash and model version for replay.
- **Monitoring.** System: latency, timeouts, fallback rate. Data: contracts, per-feature drift and joint drift with a Bonferroni-corrected budget, null rates. Model: score distribution and alert rate (prediction bias), CBPE for current precision, CUSUM on the daily alert rate. Quality: precision and recall on analyst labels within days, and on chargebacks as they mature, sliced. Action limits on blocks per hour.
- **Cost.** CPU inference for trees; the expensive parts are the online feature store and analyst time, so the alert budget is a cost constraint, not just a metric.
- **Risks.** Feedback loops (blocked transactions have no labels), adversarial adaptation (fraudsters probe the threshold), label delay hiding a regression for weeks (hence CBPE, CUSUM and fast analyst labels), fairness across regions and card types, and training/serving skew between the batch and streaming aggregates (test both paths on the same events).

</details>
