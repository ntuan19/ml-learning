# Week 16 lecture notes · RL for reasoning: GRPO and verifiable rewards

These notes are the lesson. Read them with a Python prompt open: every code block runs on its own (`~/ml-env/bin/python`) and checks its claims with `assert`. Exercise numbers refer to [exercises.py](exercises.py).

## 0. Learning objectives

By Sunday you can:

1. Write the GRPO objective (DeepSeekMath eq. 3) and its group-normalized advantage from memory, and prove that the group-mean baseline scales the expected gradient by $(G-1)/G$ while the leave-one-out baseline doesn't (Exercises 3 and 4).
2. Define the three KL estimators $k_1, k_2, k_3$, say which are unbiased, and derive which gradient each one gives when you put it in the loss (Exercise 5).
3. Explain the length bias of per-response averaging, and what DAPO's token-level loss and Dr. GRPO's constant normalizer do about it; implement clip-higher, dynamic sampling and overlong shaping (Exercises 6 and 7).
4. Derive the unbiased pass@k estimator and compute it stably (Exercise 2).
5. Run CS336 A5 (Spring 2026) end to end on GSM8K with OLMo-2-0425-1B (zero-shot baselines, on-policy GRPO, the Dr. GRPO / RFT / MaxRL variants, off-policy GRPO and GSPO) and hit the handout's GRPO target of **≥ 25% final validation accuracy averaged over 4 seeds** (BUILD.md).

## 1. The setting: reinforcement learning with verifiable rewards

Last week the reward came from a learned model of human taste. That model is a soft target: push hard enough and the policy finds answers the reward model likes and people don't. For math and code there is a better option. You can *check* the answer. A math problem has a known final number; a program has unit tests. A reward computed by a checker is called a **verifiable reward**, and RL against it is **RLVR** (reinforcement learning with verifiable rewards).

**Analogy.** Last week the policy was cooking for a food critic. This week it sits an exam with an answer key. The answer key can't be flattered, but it only tells you *whether* you got the answer, never *where* your working went wrong.

**Precise setup.** A prompt $q$ comes from a dataset of problems with ground-truth answers. The policy $\pi_\theta$ samples a response $o = (o_1, \dots, o_{|o|})$, token by token. A verifier returns a scalar $r(q, o)$, usually in $\{0, 1\}$, only at the end. There is no per-token reward and no discount: the episode is one response.

DeepSeek-R1-Zero used exactly this: a prompt that asks the model to think inside `<think> … </think>` and answer inside `<answer> … </answer>`, an accuracy reward (is the final answer right?) and a format reward (did it use the tags?), and no learned reward model at all, because the paper found neural reward models open to reward hacking at scale. CS336 A5 ships the same `r1_zero` prompt and a grader, `r1_zero_reward_fn`, that returns a format reward and an answer reward and gives credit only when both hold.

**What makes a verifier good.** It must be strict about format (or the policy learns to stuff several answers into one tag), tolerant about notation ("0.5", "1/2" and "\frac{1}{2}" are the same number) and fast and total: it must never hang on adversarial output like `5^{5^{5^5}}`, because the policy *will* produce it. Exercise 1 asks you to write such a grader for GSM8K-style integer and fraction answers. Its tests include answer stuffing, trailing text and a pathological power tower.

```python
from fractions import Fraction
# "0.5", "1/2" and "\frac{1}{2}" must compare equal; compare exact fractions, never floats
assert Fraction("0.5") == Fraction(1, 2) == Fraction("1/2")
assert Fraction("18.00") == 18
# floats get this wrong for decimals that look equal on paper:
assert 0.1 + 0.2 != 0.3 and Fraction("0.1") + Fraction("0.2") == Fraction("0.3")
```

## 2. Policy gradients with a group baseline

### 2.1 The estimator

We want to maximize $J(\theta) = \mathbb{E}_{q}\,\mathbb{E}_{o\sim\pi_\theta(\cdot\mid q)}[r(q,o)]$. The log-derivative trick from Week 14 gives

$$\nabla_\theta J = \mathbb{E}_{o\sim\pi_\theta}\big[r(q,o)\,\nabla_\theta\log\pi_\theta(o\mid q)\big],\qquad \log\pi_\theta(o\mid q) = \sum_{t=1}^{|o|}\log\pi_\theta(o_t\mid q, o_{<t}).$$

Subtracting any baseline $b$ that does not depend on the sampled $o$ keeps it unbiased, because $\mathbb{E}_{o}[b\,\nabla\log\pi_\theta(o)] = b\sum_o\nabla\pi_\theta(o) = b\,\nabla 1 = 0$. The baseline exists to cut variance: without it, every correct answer pushes its own log-probability up, and every wrong answer contributes nothing, so the signal is noisy and slow.

PPO gets its baseline from a learned value function. For an LLM that is a second network the size of the policy, trained on a reward that only arrives at the last token. **GRPO** (Group Relative Policy Optimization, DeepSeekMath §4.1) drops the value model. For each prompt it samples a **group** of $G$ responses $o_1,\dots,o_G$ and uses the group's own statistics as the baseline:

$$\hat A_{i,t} = \tilde r_i = \frac{r_i - \operatorname{mean}(r_1,\dots,r_G)}{\operatorname{std}(r_1,\dots,r_G)}\qquad\text{for every token } t \text{ of } o_i.$$

**Analogy.** A teacher who grades on a curve: you are scored against the other students who sat the same exam, not against an absolute standard. If everyone aces it, nobody learns anything from the grade.

**Worked example.** $G = 4$, rewards $(1, 0, 0, 1)$. The mean is $0.5$. The unbiased (Bessel-corrected) standard deviation is $\sqrt{4 \cdot 0.25 / 3} = 0.5774$. So $\hat A = (+0.866, -0.866, -0.866, +0.866)$. Two consequences follow straight from the formula:

- If all $G$ rewards are equal, every advantage is $0$ (CS336 adds a small $\epsilon$ to the std, so you get $0/\epsilon = 0$, not a NaN). The prompt contributes **no gradient**. Too-easy and too-hard prompts are wasted compute. Section 5.2 returns to this.
- The layout matters. Your batch has $P \cdot G$ rows, and the group statistics must be taken over the $G$ responses *to the same prompt*. Debug drill D1 builds the batch as `prompts * G`, which interleaves the prompts, so every "group" mixes different prompts. The advantages still have mean 0 and std 1 per block, so nothing looks wrong, but the curve is now taken over the wrong students.

```python
import torch
r = torch.tensor([1., 0, 0, 1])
A = (r - r.mean()) / (r.std() + 1e-6)                     # torch.std is unbiased by default
assert torch.allclose(A, torch.tensor([0.866, -0.866, -0.866, 0.866]), atol=1e-3)
same = torch.ones(8)
assert torch.all((same - same.mean()) / (same.std() + 1e-6) == 0)   # no signal from a solved prompt

# the D1 layout bug: P=2 prompts, G=3. prompts * G interleaves; repeat_interleave keeps groups together
prompts = ["a", "b"]
assert prompts * 3 == ["a", "b", "a", "b", "a", "b"]                  # wrong: a group of 3 mixes prompts
assert [p for p in prompts for _ in range(3)] == ["a", "a", "a", "b", "b", "b"]
```

### 2.2 The group mean is a biased baseline, and leave-one-out fixes it

The group mean includes $r_i$ itself, so the baseline for $o_i$ *does* depend on $o_i$, and the argument above no longer applies. How much bias is there? Take the simplest model that shows it (Exercise 4): one prompt, a policy that is right with probability $p = \sigma(\theta)$, reward $y \in\{0,1\}$, so $\frac{d}{d\theta}\log\pi(y) = y - p$ and the true gradient is $\frac{dJ}{d\theta} = p(1-p)$. Draw $y_1,\dots,y_G$ independently and form $g = \frac1G\sum_i A_i (y_i - p)$.

With $A_i = y_i - \bar y$:

$$\mathbb{E}[(y_i - \bar y)(y_i - p)] = \mathbb{E}[y_i(y_i-p)] - \frac1G\sum_j\mathbb{E}[y_j(y_i-p)] = p(1-p) - \frac1G p(1-p),$$

because for $j \neq i$ the factors are independent and $\mathbb{E}[y_i - p] = 0$, so only $j = i$ survives. Hence

$$\mathbb{E}[g] = \frac{G-1}{G}\,p(1-p).$$

The bias is a shrink, not a wrong direction, so it slows learning rather than misleading it: $G = 2$ halves the step, $G = 16$ costs about 6%. The **leave-one-out** baseline (RLOO, Ahmadian et al. 2024) excludes the response itself:

$$A_j = r_j - \frac{1}{G-1}\sum_{i\neq j} r_i = \frac{G}{G-1}\,(r_j - \bar r).$$

Now each baseline is independent of its own sample, so $\mathbb{E}[g] = p(1-p)$ exactly. The second form shows RLOO is the group-mean advantage rescaled by $G/(G-1)$, which exactly undoes the shrink. With rewards $(1,0,0,1)$: $A = 1 - 1/3 = 0.667$ for the correct answers and $0 - 2/3 = -0.667$ for the wrong ones, which is $\frac43 \times 0.5$.

```python
import itertools, numpy as np

def moments(p, G, adv):
    """Exact E[g] and Var[g] by enumerating all 2**G outcomes (Exercise 4's method)."""
    m = m2 = 0.0
    for ys in itertools.product([0.0, 1.0], repeat=G):
        y = np.array(ys); k = y.sum()
        prob = p**k * (1 - p)**(G - k)
        g = np.mean(adv(y) * (y - p))
        m += prob * g; m2 += prob * g * g
    return m, m2 - m * m

p, G = 0.3, 4
mean_b = moments(p, G, lambda y: y - y.mean())[0]
rloo = moments(p, G, lambda y: y - (y.sum() - y) / (G - 1))[0]
assert abs(mean_b - (G - 1) / G * p * (1 - p)) < 1e-12          # shrunk by (G-1)/G
assert abs(rloo - p * (1 - p)) < 1e-12                          # unbiased
assert moments(p, G, lambda y: y - (y.sum() - y) / (G - 1))[1] < moments(p, G, lambda y: y)[1]
```

### 2.3 What dividing by the std does

Dividing by the group std is not a variance trick with no side effects. With binary rewards and $k$ correct out of $G$, the unbiased std is $s = \sqrt{k(G-k)/(G(G-1))}$, which is smallest when $k$ is near $0$ or $G$. Dividing by it **up-weights prompts that are almost always solved or almost never solved**. For $G = 8$: with $k = 1$, $s = 0.354$ and the single correct answer gets $\hat A = 0.875/0.354 = 2.47$; with $k = 4$, $s = 0.535$ and each correct answer gets $0.935$. Relative to the unnormalized advantage, the $k=1$ prompt is boosted by $1/s = 2.83$ and the $k=4$ prompt by $1.87$, so the nearly-unsolved prompt counts 1.5 times more. Liu et al. (Dr. GRPO) call this the *question-level difficulty bias* and remove the division. Whether that is a bias or a useful curriculum is an empirical question; CS336 A5 makes it an argument (`advantage_normalizer`: `"std"`, `"mean"` or `"none"`) and has you compare the variants in §5.

```python
import math
G = 8
s1, s4 = math.sqrt(1 * 7 / (G * (G - 1))), math.sqrt(4 * 4 / (G * (G - 1)))
assert abs((1 - 1 / G) / s1 - 2.475) < 1e-3 and abs((1 - 4 / G) / s4 - 0.935) < 1e-3
assert abs((1 / s1) / (1 / s4) - 1.512) < 1e-3                  # the k=1 prompt counts ~1.5x more
```

## 3. The full GRPO objective

DeepSeekMath writes GRPO as a PPO-style clipped surrogate with the group advantage and a KL penalty *inside the loss* rather than inside the reward (DeepSeekMath eq. 3):

$$\mathcal J_{\text{GRPO}}(\theta) = \mathbb E_{q,\{o_i\}\sim\pi_{\theta_{\text{old}}}}\;\frac1G\sum_{i=1}^G\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\big[\rho_{i,t}\hat A_{i,t},\ \operatorname{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\hat A_{i,t}\big] - \beta\,\mathbb D_{\text{KL}}\big[\pi_\theta\,\|\,\pi_{\text{ref}}\big]\Big\}$$

where $\rho_{i,t} = \pi_\theta(o_{i,t}\mid q, o_{i,<t}) / \pi_{\theta_{\text{old}}}(o_{i,t}\mid q, o_{i,<t})$ is the per-token importance ratio against the policy that sampled the group, $\varepsilon$ is the clip range (0.2 is usual), $\beta$ is the KL coefficient (DeepSeekMath used 0.04) and $\pi_{\text{ref}}$ is the frozen starting model.

Four things to notice:

1. **On-policy, one step per batch, the clip disappears.** If you take one gradient step per rollout batch, $\pi_\theta = \pi_{\theta_{\text{old}}}$ at the moment you differentiate, so $\rho = 1$, the clip is inactive, and $\nabla\rho_{i,t} = \nabla\log\pi_\theta(o_{i,t})$. The objective's gradient is then plain REINFORCE with the group baseline. This is Exercise 9, and A5's `grpo_experiments_standard_on_policy`. Off-policy (several minibatches per rollout batch) is where the clip earns its keep; A5 §6 runs 32 optimizer steps per rollout batch and compares no reweighting, unclipped, clipped and GSPO-style reweighting.
2. **The KL is in the loss, not the reward.** InstructGPT (Week 15) subtracted $\beta\log(\pi/\pi_{\text{ref}})$ from the per-token reward, so it flowed through the advantage. GRPO adds a KL estimate per token directly to the objective, so it never touches the advantage. Section 4 shows that this changes which estimator you should use.
3. **The averaging is per response, then per group.** The $1/|o_i|$ inside the sum is a choice with consequences (section 5.1).
4. **Many recipes set $\beta = 0$.** DAPO, Dr. GRPO and A5's GRPO all have no KL term for verifiable-reward training: with an answer key, drifting away from the reference model is the point, and there is no reward model to hack.

## 4. Estimating the KL, and why the estimator matters

You can't compute $\mathbb D_{\text{KL}}[\pi_\theta\|\pi_{\text{ref}}] = \sum_v \pi_\theta(v)\log\frac{\pi_\theta(v)}{\pi_{\text{ref}}(v)}$ over the whole vocabulary at every position cheaply enough, and over whole sequences not at all. You have one sampled token $o_t\sim\pi_\theta$ and its two log-probabilities. Let $r = \pi_{\text{ref}}(o_t)/\pi_\theta(o_t)$, so $\log r = \log\pi_{\text{ref}} - \log\pi_\theta$. John Schulman's note ["Approximating KL Divergence"](http://joschu.net/blog/kl-approx.html) gives three single-sample estimators:

| | Formula | Unbiased for $\mathbb D_{\text{KL}}[\pi_\theta\|\pi_{\text{ref}}]$? | Sign |
|---|---|---|---|
| $k_1$ | $-\log r$ | yes | can be negative |
| $k_2$ | $\tfrac12(\log r)^2$ | no (biased, small when the policies are close) | $\ge 0$ |
| $k_3$ | $r - 1 - \log r$ | yes (DeepSeekMath eq. 4) | $\ge 0$ |

**Why $k_3$ is unbiased and non-negative.** $\mathbb E_{\pi_\theta}[r] = \sum_v \pi_\theta(v)\,\pi_{\text{ref}}(v)/\pi_\theta(v) = 1$, so $\mathbb E[r - 1] = 0$ and $\mathbb E[k_3] = \mathbb E[k_1]$. And $x - 1 - \log x \ge 0$ for all $x>0$ (the tangent line of the concave $\log$ at $x=1$), so $k_3\ge 0$. It is $k_1$ plus a zero-mean control variate that cancels most of its noise when the policies are close.

**Analogy.** Three thermometers that all read the same average temperature over many days ($k_1$, $k_3$) or almost the same ($k_2$), but one of them sometimes reads below absolute zero on a single day ($k_1$).

### 4.1 As a number: values and their noise

When you *log* the KL, or put it in the *reward* (detached, InstructGPT-style), what matters is the estimator's value: you want low bias and low variance. $k_3$ wins: unbiased, never negative, and its noise is much smaller than $k_1$'s when the policies are close.

### 4.2 As a loss: the gradient is what counts

GRPO puts the estimator in the loss and backpropagates through $\log\pi_\theta$. Now the question is not "is the *value* unbiased" but "does the *gradient* point the right way". Hold the sampling distribution fixed (as it is within a minibatch; tokens were sampled from $\pi_\theta$ but the sampling itself is not differentiated), write $p_v = \pi_\theta(v)$ and $q_v = \pi_{\text{ref}}(v)$, and take $\mathbb E_{v\sim p}[\nabla_\theta k(v)]$:

- $k_1 = \log p_v - \log q_v$: $\;\sum_v p_v\nabla\log p_v = \sum_v\nabla p_v = 0$. **In expectation the $k_1$ loss has zero gradient.** It regularizes nothing; it only adds noise.
- $k_2 = \tfrac12(\log p_v - \log q_v)^2$: $\;\sum_v p_v(\log p_v - \log q_v)\nabla\log p_v = \sum_v(\log p_v - \log q_v)\nabla p_v = \nabla\mathbb D_{\text{KL}}[p\|q]$, using $\nabla\mathbb D_{\text{KL}}[p\|q] = \sum_v\nabla p_v(\log p_v-\log q_v) + \sum_v\nabla p_v$ and $\sum_v\nabla p_v = 0$. **The biased estimator gives exactly the gradient of the KL you wanted.**
- $k_3 = q_v/p_v - 1 - \log q_v + \log p_v$: $\;\frac{\partial k_3}{\partial\log p_v} = 1 - q_v/p_v$, so $\sum_v p_v(1 - q_v/p_v)\nabla\log p_v = \sum_v(p_v - q_v)\nabla\log p_v = -\sum_v q_v\nabla\log p_v = \nabla\mathbb D_{\text{KL}}[q\|p]$. **The unbiased estimator gives the gradient of the KL in the other direction**, $\mathbb D_{\text{KL}}[\pi_{\text{ref}}\|\pi_\theta]$.

So the "obvious" choice for a value is not the right choice for a loss. In practice $k_3$ in the loss still works as a leash (both KL directions are zero only at $\pi_\theta = \pi_{\text{ref}}$ and agree to second order nearby), and its per-token gradient coefficient $1 - \pi_{\text{ref}}/\pi_\theta$ is the term DeepSeekMath's unified-paradigm appendix lists for GRPO. But it is a leash with a different shape: $\mathbb D_{\text{KL}}[\pi_{\text{ref}}\|\pi_\theta]$ is mass-covering, so it punishes the policy hardest for putting near-zero probability on tokens the reference likes ($q_v/p_v$ large), and it is not what you report when you log "KL". Several 2025 analyses and frameworks reached the same conclusion; Exercise 5's tests check all three gradient claims numerically.

```python
import torch
torch.manual_seed(0)
th = torch.randn(6, dtype=torch.float64, requires_grad=True)
ref = torch.log_softmax(torch.randn(6, dtype=torch.float64), 0)

def grad(f):
    th.grad = None
    f(torch.log_softmax(th, 0)).backward()
    return th.grad.clone()

w = lambda lp: lp.detach().exp()                                # sampling weights, not differentiated
g_k1 = grad(lambda lp: (w(lp) * (lp - ref)).sum())
g_k2 = grad(lambda lp: (w(lp) * 0.5 * (lp - ref) ** 2).sum())
g_k3 = grad(lambda lp: (w(lp) * (torch.exp(ref - lp) - 1 - (ref - lp))).sum())
g_fwd = grad(lambda lp: (lp.exp() * (lp - ref)).sum())          # grad KL(pi || ref)
g_rev = grad(lambda lp: (ref.exp() * (ref - lp)).sum())         # grad KL(ref || pi)
assert torch.allclose(g_k1, torch.zeros(6, dtype=torch.float64), atol=1e-12)
assert torch.allclose(g_k2, g_fwd, atol=1e-12) and torch.allclose(g_k3, g_rev, atol=1e-12)
```

### 4.3 Two numerical traps

**Precision near $r = 1$.** Early in training $\log r\approx 10^{-4}$ and $k_3\approx(\log r)^2/2 = 5\times10^{-9}$. In float32, `exp(x) - 1 - x` returns $1.66\times10^{-8}$, more than three times too large, because `exp(x)` rounds to the nearest float32 near 1 (spacing $1.2\times10^{-7}$) before the subtraction. `torch.expm1(x) - x` is accurate.

**The inverted ratio.** Debug drill D2 computes $k_3$ with $r = \pi_\theta/\pi_{\text{ref}}$. That is still non-negative and still zero at step 0, so nothing looks wrong. But its expectation under $\pi_\theta$ is $\mathbb E[\pi_\theta/\pi_{\text{ref}}] - 1 - \mathbb D_{\text{KL}} = \chi^2(\pi_\theta\|\pi_{\text{ref}}) - \mathbb D_{\text{KL}}[\pi_\theta\|\pi_{\text{ref}}]$, which grows much faster than the KL, and it explodes exactly on tokens the policy likes and the reference doesn't. The logged KL climbs too fast and the penalty pushes hardest on the policy's favourite tokens.

```python
import torch
x = torch.tensor(1e-4, dtype=torch.float32)
naive, good = (torch.exp(x) - 1 - x).item(), (torch.expm1(x) - x).item()
assert abs(good - 5e-9) < 1e-10 and naive > 3 * 5e-9            # expm1 keeps the digits; exp - 1 doesn't

p = torch.tensor([0.97, 0.02, 0.01], dtype=torch.float64)       # a sharpened policy
q = torch.tensor([0.10, 0.45, 0.45], dtype=torch.float64)       # a reference that finds token 0 unlikely
kl = (p * (p / q).log()).sum()
k3_right = (p * (q / p - 1 - (q / p).log())).sum()              # ratio = ref / pi
k3_wrong = (p * (p / q - 1 - (p / q).log())).sum()              # D2's bug: ratio = pi / ref
chi2 = (p * p / q).sum() - 1
assert torch.isclose(k3_right, kl) and torch.isclose(k3_wrong, chi2 - kl)
assert k3_wrong > 2.9 * kl                                      # 6.31 vs 2.10: about three times the true KL
```

## 5. DAPO: four fixes for long chain-of-thought RL

DAPO (Yu et al. 2025) reports that a naive GRPO run on Qwen2.5-32B reaches only 30 points on AIME 2024, and lists the changes that take it to 50. Three of them are changes to the loss and one is a change to the batch.

### 5.1 Token-level loss and the length bias

Look again at GRPO's $\frac1G\sum_i\frac{1}{|o_i|}\sum_t$. Each token of response $i$ gets weight $\hat A_i/(G\,|o_i|)$. A short response's tokens weigh more than a long one's. For a **correct** answer ($\hat A>0$) that favours short responses, fine. For a **wrong** answer ($\hat A < 0$) it means a 1,000-token wrong answer is penalized a tenth as much per token as a 100-token wrong answer. The policy is pushed less hard away from long wrong answers, so wrong answers can get longer and longer. Liu et al. (Dr. GRPO) call this the *response-level length bias* and show that the growing response lengths of R1-Zero-style runs are partly an artifact of it.

**Worked example.** Two wrong answers, $\hat A = -1$, lengths 100 and 1,000. Per-response averaging: per-token weights $-0.01$ and $-0.001$, total push on each response $-1$ and $-1$: the same total, spread thin over the long one. DAPO's **token-level** average (eq. 12) divides by the total number of tokens in the group, $\sum_i|o_i| = 1{,}100$: every token gets weight $-1/1100$, so the long response receives ten times the total push of the short one. Long, rambling, repetitive answers are now penalized in proportion to how much of them there is.

Dr. GRPO goes one step further and divides by a **constant** (the generation budget) rather than by any length that depends on the batch, which makes the sum an unbiased REINFORCE estimate. CS336 A5's `aggregate_loss_across_microbatch_constant` (`loss_normalization="constant"`) is exactly this. Exercise 6 implements DAPO's version: one $1/N$ for all valid tokens in the batch.

```python
import torch
A = torch.tensor([-1.0, -1.0]); L = torch.tensor([100.0, 1000.0])
per_response = A / L                                # GRPO: per-token weight inside each response
token_level = A / L.sum()                           # DAPO eq. 12: one normalizer for the whole group
assert torch.allclose(per_response * L, torch.tensor([-1.0, -1.0]))       # equal total push
assert torch.allclose((token_level * L)[1] / (token_level * L)[0], torch.tensor(10.0))  # 10x on the long one
```

### 5.2 Clip-higher

PPO's clip keeps $\rho\in[1-\varepsilon, 1+\varepsilon]$ for the tokens it lets through. For a positive advantage the cap is multiplicative, so it binds very differently for likely and unlikely tokens. With $\varepsilon = 0.2$, a token at $\pi_{\text{old}} = 0.9$ can rise to $1.08$, so the cap never binds, while a token at $\pi_{\text{old}} = 0.01$ can rise only to $0.012$. Low-probability "exploration" tokens, exactly the ones that might start a new line of reasoning, are the ones the clip holds back, and the policy's entropy collapses. DAPO decouples the two sides (eq. 10): $\operatorname{clip}(\rho, 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}})$ with $\varepsilon_{\text{low}} = 0.2$, $\varepsilon_{\text{high}} = 0.28$, so the unlikely token can now reach $0.0128$. The lower side stays at 0.2: raising it would let the policy push tokens all the way to zero probability.

**Which tokens lose their gradient.** The min of the clipped and unclipped terms switches a token's gradient off only when the ratio has already moved *in the direction the advantage wants*: $\rho > 1+\varepsilon_{\text{high}}$ with $\hat A>0$, or $\rho < 1-\varepsilon_{\text{low}}$ with $\hat A<0$. Moves in the wrong direction are never clipped, so the loss can always undo a mistake. Exercise 6's `clip_frac` counts exactly these tokens.

```python
import torch
def loss_and_grad(ratio, A, lo=0.2, hi=0.28):
    lp = torch.tensor(ratio).log().requires_grad_(True)
    rho = lp.exp()
    l = -torch.minimum(rho * A, rho.clamp(1 - lo, 1 + hi) * A)
    l.backward()
    return l.item(), lp.grad.item()
l, g = loss_and_grad(1.5, 1.0)
assert abs(l + 1.28) < 1e-6 and g == 0.0                        # moved up past 1.28 with A>0: clipped
assert loss_and_grad(0.5, 1.0)[1] != 0.0                        # wrong direction: gradient kept
assert abs(loss_and_grad(0.75, -1.0)[0] - 0.8) < 1e-6 and loss_and_grad(0.75, -1.0)[1] == 0.0
assert abs(0.01 * 1.2 - 0.012) < 1e-12 and abs(0.01 * 1.28 - 0.0128) < 1e-12
```

### 5.3 Dynamic sampling

Section 2.1 showed that a group with all rewards equal gives zero advantage. As training succeeds, more prompts are solved by all $G$ samples, and the effective batch shrinks. With binary rewards and per-prompt accuracy $p$, a group is useless with probability $p^G + (1-p)^G$. At $p = 0.95$ and $G = 8$ that is $0.663$: two thirds of the batch carry no gradient. DAPO's **dynamic sampling** (eq. 11) keeps sampling and discards groups until the batch is full of groups with $0 < \#\text{correct} < G$. It filters on correctness, not on the shaped reward, because the length penalty of section 5.4 can make rewards differ within an all-correct group without making any answer better. Exercise 7 builds the keep mask.

```python
p, G = 0.95, 8
assert abs(p**G + (1 - p)**G - 0.6634) < 1e-4
assert abs(0.5**G * 2 - 0.0078) < 1e-4                          # at p = 0.5 almost every group is useful
```

### 5.4 Overlong reward shaping

Responses that hit the generation limit are cut off and graded wrong, even if the reasoning was fine. That is reward noise. DAPO first masks truncated samples out of the loss (*overlong filtering*), then adds a soft length penalty (eq. 13): zero up to $L_{\max} - L_{\text{cache}}$, a linear ramp from $0$ to $-1$ over the last $L_{\text{cache}}$ tokens, and $-1$ beyond $L_{\max}$. With DAPO's $L_{\max} = 20{,}480$ and $L_{\text{cache}} = 4{,}096$, an 18,000-token answer gets $(16{,}384 - 18{,}000)/4{,}096 = -0.395$ added to its $\pm1$ correctness reward.

```python
def r_len(y, L_max=20480, L_cache=4096):
    if y <= L_max - L_cache: return 0.0
    if y <= L_max: return ((L_max - L_cache) - y) / L_cache
    return -1.0
assert r_len(16384) == 0.0 and abs(r_len(18000) + 0.39453) < 1e-5 and r_len(20480) == -1.0 and r_len(30000) == -1.0
```

## 6. Measuring reasoning: pass@k, done right

**Definition.** pass@k is the probability that at least one of $k$ samples is correct. Estimating it with exactly $k$ samples is noisy, so Chen et al. (2021, Codex §2.1) draw $n\ge k$ samples per problem, count $c$ correct, and average over problems

$$\widehat{\text{pass@}k} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}.$$

**Derivation.** Choose $k$ of the $n$ samples uniformly without replacement. All of them are wrong with probability $\binom{n-c}{k}/\binom{n}{k}$ (ways to choose $k$ from the $n-c$ wrong ones, over all ways). The complement is the chance that a random $k$-subset contains a correct sample. Averaged over the randomness of the $n$ draws, a random $k$-subset of i.i.d. samples is itself $k$ i.i.d. samples, so the expectation equals the true pass@k: the estimator is **unbiased**. The plug-in $1 - (1 - c/n)^k$ is not: it is a concave function of $c/n$, so by Jensen's inequality its expectation is at most the true pass@k, and it underestimates.

**Stable form.** $\binom{2000}{1000}$ overflows float64. Cancel factorials instead:

$$\frac{\binom{n-c}{k}}{\binom{n}{k}} = \prod_{i=n-c+1}^{n}\Big(1 - \frac{k}{i}\Big),$$

and if $n - c < k$ every $k$-subset contains a correct answer, so pass@k $= 1$ exactly.

**Worked example.** $n = 10$, $c = 3$, $k = 2$: $1 - \binom72/\binom{10}2 = 1 - 21/45 = 0.5333$. The product form gives $1 - 0.75\times0.7778\times0.8 = 0.5333$. The plug-in gives $1 - 0.7^2 = 0.51$, too low.

**Why this matters this week.** Yue et al. (2025, *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*) compare RLVR-trained models with their base models across $k$. RL wins at $k=1$; the base model catches up and overtakes at large $k$. Their reading: RLVR mostly sharpens the distribution toward answers the base model could already sample, rather than teaching new ones. DeepSeekMath made the same observation in its own §5.2.2 (Maj@K improves, Pass@K doesn't). Report pass@1 *and* pass@k for large $k$ when you evaluate an RL run.

```python
from math import comb
import numpy as np
n, c, k = 10, 3, 2
exact = 1 - comb(n - c, k) / comb(n, k)
prod = 1 - np.prod(1 - k / np.arange(n - c + 1, n + 1))
assert abs(exact - 8 / 15) < 1e-12 and abs(prod - exact) < 1e-12
assert 1 - (1 - c / n) ** k < exact                            # the plug-in underestimates
big = 1 - np.prod(1 - 1000 / np.arange(2000 - 3 + 1, 2001))     # n=2000, c=3, k=1000: no overflow
assert 0.87 < big < 0.88
```

## 7. Entropy and the tokens that matter

A policy's per-position entropy $H_t = -\sum_v p_v\log p_v$ falls during RL as it becomes sure of its answers. Too fast a fall (entropy collapse) means no more exploration: every group gets the same answer and the advantages vanish. Two 2025 lines of work look at *where* the entropy is. Wang et al. (*Beyond the 80/20 Rule*) find that only a minority of tokens have high entropy, the "forks" where the reasoning can go either way (a "wait", a "however", the choice of method), and that restricting the policy gradient to the top 20% highest-entropy tokens matches or beats full-token updates on Qwen3 models. Exercise 8 implements that mask with a batch-wide quantile.

**Stable entropy.** Compute $\log p = $ `log_softmax(logits)` and $H = -\sum_v p_v\log p_v$. A token masked to $-\infty$ has $p = 0$ and $\log p = -\infty$, and $0\cdot(-\infty)$ is NaN in floating point, so zero those terms explicitly. Logits of size $10^4$ are fine through `log_softmax`, never through `exp` then `log`.

```python
import torch
p = torch.softmax(torch.tensor([2.0, 1.0, 0.0]), 0)
H = -(p * p.log()).sum()
assert abs(H.item() - 0.8324) < 1e-4 and H < torch.log(torch.tensor(3.0))      # below the uniform max, log 3
logits = torch.tensor([1e4, 1e4, -float("inf")])
lp = torch.log_softmax(logits, 0)
H2 = -torch.where(torch.isinf(lp), torch.zeros_like(lp), lp.exp() * lp).sum()
assert abs(H2.item() - torch.log(torch.tensor(2.0)).item()) < 1e-6              # two equal tokens: log 2
```

## 8. Common mistakes (what the drills train)

- **Groups that aren't groups.** Advantages normalized over blocks that mix prompts (D1). The per-block statistics look perfect. Check: log advantages per prompt id; an always-solved prompt must get exactly 0.
- **The KL ratio upside down** (D2). Check: compare the logged mean KL with the exact KL on a few prompts; with the right ratio they agree in expectation.
- **Per-response mean where you meant token-level** (or the reverse). Check which normalizer your framework uses (`loss_agg_mode` in verl, `loss_type` in TRL, `loss_normalization` in A5).
- **Padding in the loss.** A padded position with `logp = -inf` times a zero mask is NaN, not zero. Use `torch.where` on the mask before multiplying.
- **Stale rollouts.** If you take several optimizer steps per batch, `old_logp` must be computed once, before the first step, not recomputed each step (Week 15's D2).
- **Train and inference engines disagree.** vLLM's sampler and your training forward pass can give different log-probs for the same tokens (different kernels, precision). On-policy then isn't quite on-policy. A5 runs vLLM on a second GPU and syncs the policy weights into it over NCCL; production stacks add importance-sampling corrections for the mismatch.
- **A grader that can be gamed.** If "18 or 20" scores, your policy will learn to hedge. Test the grader adversarially before you train against it (Exercise 1).

## 9. How this is used in practice in 2026

The R1 recipe (a base model, rule-based rewards, a GRPO-family algorithm, no value model) became the default way to train reasoning models in 2025, and its refinements are now standard switches in open frameworks: verl's `loss_agg_mode` (token-mean, seq-mean-token-mean, seq-mean-token-sum-norm for Dr. GRPO), its `clip_ratio_low`/`clip_ratio_high` for clip-higher, and its KL-estimator choice (`k1`, `k2`/`mse`, `k3`/`low_var_kl`, plus a `+` straight-through variant); TRL's `GRPOTrainer` with `loss_type` options and `top_entropy_quantile`. Production systems run generation and training on separate GPU pools, asynchronously, so rollouts come from slightly stale policies and correcting for that is an active topic (the 🏢 Nova 2.0 talk describes exactly this trade-off). The 🆕 section of the README lists what changed in the last months; read it after these notes.

## 10. Answers

<details><summary><a id="gate-answers"></a>✅ Gate answers</summary>

1. **GRPO objective and advantage.** See §3: per group of $G$ responses, $\hat A_i = (r_i - \text{mean})/\text{std}$ for every token of $o_i$; clipped surrogate with ratio against $\pi_{\text{old}}$; $\frac1G\sum_i\frac1{|o_i|}\sum_t$; minus $\beta\,k_3$ per token. No value model: the group mean is the baseline, which saves a policy-sized network and avoids fitting a value to a last-token reward. Equal rewards in a group give $\hat A = 0$ for all its tokens: no gradient from that prompt (hence dynamic sampling).
2. **Bias of the group-mean baseline.** §2.2: $\mathbb E[(y_i-\bar y)(y_i-p)] = p(1-p) - \frac1G p(1-p)$, because only the $j=i$ term of $\bar y$ correlates with $y_i - p$. Leave-one-out uses $\frac1{G-1}\sum_{j\ne i}r_j$, which is independent of $o_i$, so it is unbiased; it equals $\frac{G}{G-1}(r_i - \bar r)$.
3. **KL estimators.** $k_1 = -\log r$ (unbiased, can be negative), $k_2 = \frac12\log^2 r$ (biased, $\ge0$), $k_3 = r - 1 - \log r$ (unbiased, $\ge0$), with $r = \pi_{\text{ref}}/\pi_\theta$ at a token sampled from $\pi_\theta$. As losses: $k_1$ has zero expected gradient, $k_2$ gives $\nabla\mathbb D_{\text{KL}}[\pi_\theta\|\pi_{\text{ref}}]$, $k_3$ gives $\nabla\mathbb D_{\text{KL}}[\pi_{\text{ref}}\|\pi_\theta]$ (§4.2). With the ratio inverted, $k_3$'s expectation is $\chi^2 - \mathbb D_{\text{KL}}$, which grows far faster and explodes on tokens the policy likes and the reference doesn't.
4. **Normalizers.** Per-response $1/|o_i|$: each token of a long response weighs less, so long wrong answers are under-penalized and length drifts up. Token-level $1/\sum_i|o_i|$ (DAPO): every token weighs the same within the batch; long wrong answers get proportionally more total penalty, but the normalizer still depends on the batch. Constant $1/L_{\max}$ (Dr. GRPO): unbiased REINFORCE, no length-dependent weighting at all.
5. **DAPO's batch and clip changes.** Clip-higher: the upper clip is multiplicative, so a token at 0.01 can only reach 0.012 at $\varepsilon = 0.2$; raising only $\varepsilon_{\text{high}}$ to 0.28 lets rare tokens grow and keeps entropy up, while $\varepsilon_{\text{low}} = 0.2$ stops tokens being driven to zero. Dynamic sampling refills the batch with groups that have $0 < \#\text{correct} < G$, since the others carry zero advantage. Overlong shaping replaces "truncated = wrong" noise with a soft ramp over the last $L_{\text{cache}}$ tokens.
6. **pass@k.** §6: $1 - \binom{n-c}k/\binom nk$, unbiased because a uniformly random $k$-subset of i.i.d. samples is $k$ i.i.d. samples; the plug-in $1-(1-c/n)^k$ underestimates by Jensen. Yue et al.: RLVR models beat their base at small $k$, base models catch up and overtake at large $k$, so RL mostly re-weights what the base could already sample.

</details>

<details><summary><a id="code-reading-answers"></a>🔍 Code-reading answers</summary>

1. **The advantage (`compute_grpo_outcome_advantage`, lines 267–331).** It sums token rewards to one score per response, groups responses by prompt id, and returns $(s - \text{mean})/(\text{std} + 10^{-6})$ with `torch.std` (unbiased, as in Exercise 9), broadcast over the response mask. `norm_adv_by_std_in_grpo=False` skips the division: the Dr. GRPO advantage. A group of size 1 is given mean 0 and std 1, so its advantage is the **raw score**, not 0: a group-of-one batch silently becomes REINFORCE without a baseline. `compute_rloo_outcome_advantage` (587–636) computes $\frac{n}{n-1}(r - \bar r)$, the identity from notes §2.2.
2. **`agg_loss` (1140–1206).** `seq-mean-token-mean` is DeepSeekMath's $\frac1G\sum_i\frac1{|o_i|}\sum_t$ (per-response mean, then mean over responses). `token-mean` is DAPO's eq. 12 over the whole batch. `seq-mean-token-sum-norm` divides by a constant (`loss_scale_factor`, defaulting to the padded response length): Dr. GRPO's constant normalizer. `token-mean` multiplies by the data-parallel size and divides by the *global* token count because each rank sees a different number of tokens; dividing by the local count would weight ranks with short responses more, and gradient averaging across ranks would no longer equal the single-machine loss.
3. **`compute_policy_loss_vanilla` (1285–1382).** It clamps the log-ratio to $[-20, 20]$ before `exp` (no overflow from a stale or mismatched log-prob), then clips with separate `clip_ratio_low` and `clip_ratio_high`, which is clip-higher. Dual-clip (`clip_ratio_c`, default 3, must be > 1) only acts when $A<0$: there the PPO min picks the *unclipped* $\rho A$ once $\rho > 1+\varepsilon$, so the loss $-\rho A$ is unbounded as $\rho$ grows; dual-clip caps it at $-cA$. `pg_clipfrac_lower` counts tokens where that cap is active.
4. **`kl_penalty` / `kl_penalty_forward` (2194–2257).** `kl`/`k1` is $\log\pi - \log\pi_{ref}$, `mse`/`k2` is $\frac12(\log\pi - \log\pi_{ref})^2$, `low_var_kl`/`k3` is $e^{x} - x - 1$ with $x = \log\pi_{ref} - \log\pi$ clamped to $[-20, 20]$ and the result clamped to $[-10, 10]$: one token where the reference is far more confident than the policy would otherwise dominate the loss (and $k_3 \approx r$ grows exponentially in $x$). The `+` variants (e.g. `k3+`) return the base estimator's value but $k_2$'s gradient, via $k_2 - \text{sg}(k_2) + \text{sg}(k_3)$: by notes §4.2 that makes the gradient $\nabla\mathbb D_{KL}[\pi_\theta\|\pi_{ref}]$ while the logged value stays unbiased.
5. **`compute_policy_loss_gspo` (1551–1625).** The sequence log-ratio is the masked *mean* of token log-ratios (GSPO eq. 7, the geometric mean). The per-token ratio is built as $\log\pi_t - \text{sg}(\log\pi_t) + \text{sg}(\text{seq log-ratio})$: its value is the sequence ratio $s_i$ at every token, and its gradient is $s_i\nabla\log\pi_t$ (GSPO-token, eq. 14). The clip range must be tiny (A5 uses 3e-4; GSPO 3e-4/4e-4) because a length-normalized sequence ratio moves far less per update than a single token's ratio; with $\varepsilon = 0.2$ it would almost never clip. The log-ratio is clamped only from above (at 10), and there is no dual-clip, so `pg_clipfrac_lower` is always 0.

</details>

<details><summary><a id="system-design-outline"></a>🎤 System-design outline</summary>

**Prompt:** "Your team has a 7B instruction-tuned model that writes SQL for an internal analytics warehouse. You have 40,000 questions with reference queries and a sandboxed read-only replica. Design an RL pipeline that improves execution accuracy, and say how you'll know it worked."

- **Requirements.** Metric: execution accuracy (result-set match) on a held-out split, plus pass@k at $k = 1, 8, 64$; latency budget at serving (reasoning length cap); no regressions on general instruction following. Safety: generated SQL never runs with write permission.
- **Data.** Deduplicate questions; split by table and by template so test schemas aren't seen in training; compute the SFT model's pass@8 per question and keep the questions with $0 < $ pass rate $< 1$ (dynamic-sampling logic, done offline); hold out a contamination-checked test set.
- **Reward (the verifier).** Execute the candidate on the replica with a timeout and row limit; reward 1 if the result set matches the reference's (order-insensitive unless ORDER BY), else 0; format reward for a single fenced query. Red-team the verifier first: queries that return everything, `SELECT` of the reference's constants, timeouts.
- **Model and algorithm.** Start from the SFT checkpoint; GRPO-family with $G = 8$–16, token-level or constant normalization, clip-higher, $\beta = 0$ or small, an entropy watch. Separate rollout (vLLM) and trainer pools; weight sync each step, or bounded staleness with importance-sampling correction.
- **Training.** Curriculum by difficulty; max response length that grows; log reward, response length, entropy, clip fraction, zero-advantage fraction, and train/inference log-prob mismatch.
- **Evaluation.** Held-out execution accuracy with bootstrap intervals; pass@k curve against the SFT model (does RL only sharpen?); per-schema breakdown; human review of 100 samples for reward hacking; general-capability regression suite.
- **Serving.** Same prompt format as training; cap reasoning tokens; execute in a read-only sandbox with timeouts; fall back to the SFT model on parse failures.
- **Cost.** Rollouts dominate: questions × $G$ × tokens per answer; estimate GPU-hours from vLLM throughput; the verifier's DB load (cache results of reference queries).
- **Risks.** Reward hacking through the verifier; overfitting to schemas; entropy collapse; length blow-up; replica drift (reference results change); leaking production data in prompts or logs.

</details>
