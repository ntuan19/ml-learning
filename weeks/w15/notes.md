# Week 15 lecture notes · Reward models, PPO for LLMs, DPO

These notes are the lesson. Read them with a pen, and run every code block top to bottom in one session (only `torch` is needed): each `assert` checks a claim from the text.

**Notation.** $x$ is a prompt and $y$ a response, a sequence of tokens $y_1 \dots y_T$. $\pi_\theta$ is the policy you train, $\pi_{\text{ref}}$ the frozen reference (in practice your SFT model, called $\pi^{\text{SFT}}$ in InstructGPT). $r(x, y)$ is a scalar reward. $y_w \succ y_l$ means "$y_w$ (the winner) is preferred to $y_l$ (the loser)". $\sigma(z) = 1/(1+e^{-z})$ is the logistic sigmoid, and $\beta > 0$ is the strength of the KL penalty. All logs are natural, so log-probabilities are in nats.

## 0. Learning objectives

By the end you can:
1. Derive the Bradley–Terry reward-model loss and its gradient, and train a reward model to a stated pairwise accuracy.
2. Turn "maximize reward, stay close to the reference" into per-token PPO rewards, compute GAE advantages over tokens, and write PPO's clipped policy and value losses with correct masking.
3. Derive the closed-form optimum of the KL-regularized objective and, from it, the DPO loss in four lines, including why the partition function disappears.
4. Explain what DPO's implicit reward is, check numerically that DPO recovers the KL-optimal policy, and say when it does not.
5. Measure a preference-tuned model honestly: pairwise accuracy with a confidence interval, a judged win rate with ties, and a length check.

## 1. The pipeline in one picture

**Intuition.** You can't write down a loss for "a helpful answer", but people can tell you which of two answers is better. RLHF turns those comparisons into a training signal in two moves: first learn a *reward model* that predicts the comparisons, then optimize the language model against it while keeping it close to where it started. It's like training a food critic first and then letting the chef cook for the critic, with a rule that the chef may not change the menu beyond recognition, because the critic has only ever tasted dishes from the old menu.

InstructGPT (Ouyang et al. 2022, §3.1) has three steps: supervised fine-tuning (SFT) on demonstrations, a reward model (RM) trained on rankings of SFT outputs, and PPO against the RM. Its datasets had about 13k SFT prompts, 33k RM prompts and 31k PPO prompts (§3.2). DPO (Rafailov et al. 2023) collapses steps 2 and 3 into one supervised loss on the same comparisons.

```
            demonstrations                       comparisons (x, y_w, y_l)
                  |                                         |
 base LM --SFT--> pi_SFT ---------------------------------->+---- train RM: -log sigma(r(y_w) - r(y_l))
                  |  \                                      |                     |
                  |   \  sample y ~ pi, score r(x, y)       |                     v
                  |    +---- PPO: maximize r - beta KL(pi || pi_SFT) <---------- r_theta
                  |
                  +--------- DPO: one loss on (x, y_w, y_l), pi_SFT frozen as pi_ref (no RM, no sampling)
```

PPO needs four networks in memory (policy, reference, reward model, value model) and sampling inside the training loop. DPO needs two (policy and reference) and no sampling. That difference is a big part of why DPO became the default open recipe in 2024, and why the RL methods that returned in 2025 for reasoning, such as GRPO (Week 16), drop the value model.

## 2. Reward models and the Bradley–Terry model

**Intuition.** Chess players have an Elo rating, and the gap between two ratings predicts who wins. A reward model gives every response a rating, and the gap predicts which one a person prefers.

**Definition.** The Bradley–Terry (BT) model says

$$P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big).$$

Given a dataset of comparisons, maximum likelihood minimizes the negative log-likelihood, which is InstructGPT's eq. 1 (with $K$ responses ranked per prompt, all $\binom{K}{2}$ pairs averaged):

$$\mathcal{L}(\theta) = -\frac{1}{\binom{K}{2}}\,\mathbb{E}_{(x, y_w, y_l)}\Big[\log \sigma\big(r_\theta(x, y_w) - r_\theta(x, y_l)\big)\Big].$$

**Derivation of the gradient.** Write $\Delta = r_w - r_l$. Since $\frac{d}{d\Delta}\log\sigma(\Delta) = 1 - \sigma(\Delta) = \sigma(-\Delta)$,

$$\frac{\partial \mathcal{L}}{\partial r_w} = -\sigma(-\Delta), \qquad \frac{\partial \mathcal{L}}{\partial r_l} = +\sigma(-\Delta).$$

So each pair pushes the winner up and the loser down with weight $\sigma(-\Delta)$, the model's probability of getting that pair *wrong*. Pairs it already ranks confidently barely move it, and pairs it ranks backwards move it most. Two consequences matter in practice:

- **Only differences are identified.** Adding a constant $c$ to every reward leaves the loss unchanged. InstructGPT therefore adds a bias "so that the labeler demonstrations achieve a mean score of 0 before doing RL" (§3.5), and N+ Detail 15 does the same with the SFT reference responses. The scale is pinned down only by the data: rewards are in units of log-odds.
- **Accuracy has a ceiling set by people.** InstructGPT's training labelers agreed with each other 72.6 ± 1.5% of the time (§3.4), and its RMs predicted the preferences of held-out labeler groups at 69.6 ± 0.9% (App. E.2). An RM at 0.95 on human data is a red flag for leakage, not a triumph.

**Worked example.** With $r_w = 1.2$ and $r_l = 0.4$, $\Delta = 0.8$ and $\sigma(0.8) = 0.690$, so the model gives the right answer 69% probability. The loss is $-\log 0.690 = 0.371$ and $\partial\mathcal{L}/\partial r_w = -0.310$.

```python
import math, torch, torch.nn.functional as F
d = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
loss = -F.logsigmoid(d)
loss.backward()
assert abs(torch.sigmoid(d).item() - 0.6900) < 1e-4 and abs(loss.item() - 0.3711) < 1e-4
assert abs(d.grad.item() + 0.3100) < 1e-4            # -sigma(-0.8)
assert abs(-F.logsigmoid(torch.tensor(-1000.0)).item() - 1000.0) < 1e-3   # stable, unlike log(sigmoid(.))
```

Why does InstructGPT put all $\binom{K}{2}$ comparisons from one prompt in a single batch element? With $K = 9$ there are 36 pairs and each response appears in $K - 1 = 8$ of them. Shuffled as independent examples, the same response is seen eight times per epoch, and the RM overfit within one pass over the data (§3.5, footnote 3).

**Architecture.** A reward model is the SFT network with its vocabulary head replaced by a linear layer that outputs one number per position. The reward is the number at the final token: N+ Detail 12 extracts it "only on the EOS token". With right padding the final *column* of the batch is padding for every row shorter than the longest, so reading `values[:, -1]` silently scores padding. That is debug drill D1, and Exercise 1 is the loss.

## 3. Log-probabilities of a response

Everything after the reward model needs $\log \pi(y \mid x)$, which factorizes over tokens:

$$\log \pi(y \mid x) = \sum_{t=1}^{T} \log \pi(y_t \mid x, y_{<t}).$$

A causal LM run on the concatenation `prompt + response` returns logits at every position, and the logits at position $t$ predict the token at $t + 1$. So you compare `logits[:, :-1]` with `input_ids[:, 1:]`, and shift the response mask together with the labels:

```
position      0    1    2    3    4    5    6    7
input_ids    p1   p2   p3   y1   y2   EOS  pad  pad
resp mask     0    0    0    1    1    1    0    0
logits[t] predicts input_ids[t+1]:  logits[2] -> y1, logits[3] -> y2, logits[4] -> EOS
```

**Worked example.** If the model gives $y_1, y_2, \text{EOS}$ probabilities 0.5, 0.25 and 0.8, the sequence log-probability is $\log 0.5 + \log 0.25 + \log 0.8 = -2.303$ nats, and the prompt contributes nothing.

```python
V = 4
ids = torch.tensor([[0, 1, 2, 3, 3]])                 # 2 prompt tokens, 3 response tokens
mask = torch.tensor([[0, 0, 1, 1, 1]])
logits = torch.full((1, 5, V), -30.0, dtype=torch.float64)
probs = {1: (2, 0.5), 2: (3, 0.25), 3: (3, 0.8)}      # logits[t] puts p on the next token
for t, (tok, p) in probs.items():
    logits[0, t] = torch.log(torch.full((V,), (1 - p) / (V - 1), dtype=torch.float64))
    logits[0, t, tok] = math.log(p)
lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
seq = (lp * mask[:, 1:]).sum()
assert abs(seq.item() - (math.log(0.5) + math.log(0.25) + math.log(0.8))) < 1e-9
assert abs(seq.item() + 2.303) < 1e-3
```

Use `log_softmax`, never `log(softmax(.))`: at logits of a few hundred the softmax of a non-maximal token underflows to 0 and its log is $-\infty$. Sum, don't average: DPO and PPO are defined on $\log \pi(y \mid x)$, and averaging per token silently changes the objective (SimPO does that on purpose; it is a different method). When you take a difference of log-probabilities of two responses *under the same model and prompt*, the prompt terms cancel, which is why the CS336 supplement can score the concatenated strings directly. That cancellation needs both sequences to tokenize the prompt identically, so build them from the same prompt token ids. Exercise 2 is this function.

## 4. The KL-regularized objective

**The objective.** RLHF does not maximize the reward alone. It maximizes (DPO eq. 3)

$$\max_{\pi}\; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi(\cdot \mid x)}\big[r(x, y)\big] \;-\; \beta\, \mathbb{D}_{\text{KL}}\big[\pi(\cdot \mid x)\,\big\|\, \pi_{\text{ref}}(\cdot \mid x)\big].$$

**Why the KL term.** The reward model was trained on responses from the SFT model, so it is only trustworthy near that distribution. Push the policy far away and it finds responses that score high for the wrong reasons: reward hacking. Gao et al. (2022) measured this with a fixed "gold" reward model playing the human: as optimization against a proxy RM trained on the gold model's labels continues, the gold score first rises and then falls. Stiennon et al. (2020, §3.4) also note that the penalty acts like an entropy bonus that keeps the policy from collapsing to a single mode. InstructGPT found the best coefficient around 0.01–0.02 (App. E.7). Analogy: the KL term is a leash. A short leash (large $\beta$) keeps the dog safe but it can't explore; no leash and it runs into traffic.

**From a sequence penalty to per-token rewards.** The KL of the sequence distribution is the expectation of the sequence log-ratio, and that splits over tokens:

$$\log\frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} = \sum_{t=1}^T \log\frac{\pi(y_t \mid x, y_{<t})}{\pi_{\text{ref}}(y_t \mid x, y_{<t})}.$$

So PPO implementations hand out a reward at every token,

$$r_t = -\beta\big(\log\pi(y_t \mid \cdot) - \log\pi_{\text{ref}}(y_t \mid \cdot)\big) + \mathbb{1}[t = T]\; r_\phi(x, y),$$

with the RM score added only at the last (EOS) token. Summed over $t$ this is exactly InstructGPT's objective (eq. 2) without the pretraining term $\gamma\,\mathbb{E}_{x\sim D_{\text{pretrain}}}[\log\pi(x)]$, which mixes in language-modeling gradients to reduce the "alignment tax" on public benchmarks. Exercise 4 builds these rewards.

**Estimating KL from samples.** You never have the full distributions, only sampled tokens with their two log-probabilities. With $\rho = \pi_{\text{ref}}(x)/\pi(x)$ and $x \sim \pi$, Schulman's note on approximating KL gives three per-sample estimators:

$$k_1 = -\log\rho, \qquad k_2 = \tfrac12(\log\rho)^2, \qquad k_3 = (\rho - 1) - \log\rho.$$

$k_1$ is unbiased because $\mathbb{E}_\pi[-\log\rho] = \mathbb{E}_\pi[\log(\pi/\pi_{\text{ref}})] = \mathrm{KL}(\pi\|\pi_{\text{ref}})$, but single samples can be negative. $k_3$ adds $\rho - 1$, which has mean zero because $\mathbb{E}_\pi[\rho] = \sum_x \pi(x)\,\pi_{\text{ref}}(x)/\pi(x) = 1$. So $k_3$ is still unbiased, and since $\log z \le z - 1$ every sample is $\ge 0$. $k_2$ is biased but low-variance and close to the KL when the two distributions are close.

**Worked example.** If $\pi(x) = 0.5$ and $\pi_{\text{ref}}(x) = 0.25$, then $\rho = 0.5$, $k_1 = \log 2 = 0.693$, $k_2 = 0.240$ and $k_3 = -0.5 + 0.693 = 0.193$.

```python
p = torch.tensor([0.4, 0.3, 0.15, 0.1, 0.05], dtype=torch.float64)   # policy
q = torch.tensor([0.1, 0.2, 0.3, 0.2, 0.2], dtype=torch.float64)     # reference
kl = (p * (p / q).log()).sum().item()
x = torch.multinomial(p, 200_000, replacement=True, generator=torch.Generator().manual_seed(0))
log_rho = q.log()[x] - p.log()[x]
k1, k2, k3 = -log_rho, 0.5 * log_rho**2, torch.expm1(log_rho) - log_rho
for k in (k1, k3):
    assert abs(k.mean().item() - kl) < 4 * k.std().item() / math.sqrt(len(x))   # unbiased
assert (k3 >= 0).all() and (k1 < 0).any() and k3.std() < k1.std()
assert abs(kl - 0.4336) < 1e-4
```

In float32, compute $\rho - 1$ with `torch.expm1(log_rho)`. A policy near its reference has log-ratios around $10^{-3}$, where `exp(x) - 1` loses most of its digits. Exercise 3 checks this.

## 5. PPO for language models

### 5.1 The token MDP and GAE

Generation is a Markov decision process: the state is the prompt plus the tokens so far, the action is the next token, the reward is $r_t$ from §4, and the episode ends at EOS. A value head $V(s_t)$ (initialized from the reward model in InstructGPT, §3.5) predicts the remaining return. Generalized advantage estimation (Schulman et al. 2015) blends one-step and Monte Carlo estimates:

$$\delta_t = r_t + \gamma V_{t+1} - V_t, \qquad \hat A_t = \sum_{l \ge 0} (\gamma\lambda)^l\,\delta_{t+l} = \delta_t + \gamma\lambda\,\hat A_{t+1},$$

with $V_{T+1} = \hat A_{T+1} = 0$ after the last token. The value target is $R_t = \hat A_t + V_t$.

**Derivation of the two limits.** At $\lambda = 0$, $\hat A_t = \delta_t$, the one-step temporal-difference (TD) error: low variance, but biased by any error in $V$. At $\lambda = 1$ (and $\gamma = 1$) the sum telescopes: $\sum_{l}(r_{t+l} + V_{t+l+1} - V_{t+l}) = \sum_{l} r_{t+l} - V_t$, the reward-to-go minus a baseline: unbiased, high variance. LLM recipes use $\gamma = 1$ (no discount: a response is short and only its end is scored) and $\lambda = 0.95$ (N+ Table 7); InstructGPT says "no discount" for GAE (App. C.4).

**Worked example.** Three tokens, rewards $(0, 0, 1)$, values $(0.5, 0.2, 0.4)$, $\gamma = 1$, $\lambda = 0.5$. The TD errors are $\delta = (0 + 0.2 - 0.5,\; 0 + 0.4 - 0.2,\; 1 + 0 - 0.4) = (-0.3, 0.2, 0.6)$. Right to left: $\hat A_3 = 0.6$, $\hat A_2 = 0.2 + 0.5 \cdot 0.6 = 0.5$, $\hat A_1 = -0.3 + 0.5 \cdot 0.5 = -0.05$. The value targets are $(0.45, 0.7, 1.0)$.

```python
r, v, lam = [0.0, 0.0, 1.0], [0.5, 0.2, 0.4], 0.5
A, a_next = [0.0] * 3, 0.0
for t in reversed(range(3)):
    v_next = v[t + 1] if t + 1 < 3 else 0.0        # nothing after EOS: never bootstrap from padding
    a_next = r[t] + v_next - v[t] + lam * a_next
    A[t] = a_next
assert all(abs(a - b) < 1e-12 for a, b in zip(A, [-0.05, 0.5, 0.6]))
assert all(abs(a + b - c) < 1e-12 for a, b, c in zip(A, v, [0.45, 0.7, 1.0]))
```

In a right-padded batch the recursion must stop at each row's own last token: the value at a padding position is whatever the network outputs there, and bootstrapping from it leaks garbage into the last real advantage. Exercise 6 tests exactly that.

### 5.2 Whitening

Before the update, PPO normalizes advantages over all valid tokens in the batch to mean 0 and variance 1 (N+ Detail 25). Some recipes also whiten the rewards, but *without* removing the mean, so that "on average this batch was good" survives (Detail 24, `shift_mean=False`). The reference `whiten` uses the population variance (divide by $n$) and, crucially, only valid tokens: padding tokens would drag the mean toward 0. Exercise 5.

### 5.3 The clipped surrogate

With the probability ratio $\rho_t(\theta) = \pi_\theta(y_t \mid s_t)/\pi_{\text{old}}(y_t \mid s_t)$, where $\pi_{\text{old}}$ is the policy that *sampled* the batch, PPO maximizes (Schulman et al. 2017, eq. 7)

$$L^{\text{CLIP}} = \mathbb{E}_t\Big[\min\big(\rho_t \hat A_t,\; \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,\hat A_t\big)\Big].$$

**Intuition.** Importance sampling lets you reuse a batch for several gradient steps, but it is only accurate while $\pi_\theta$ stays near $\pi_{\text{old}}$. The clip is a trust region: once a token's probability has moved by more than $\epsilon$ in the direction the advantage wants, that token stops pulling. The $\min$ makes the objective a pessimistic lower bound, so moves in the *harmful* direction are never clipped away:

| advantage | ratio | term the min picks | gradient |
|---|---|---|---|
| $A > 0$ | $\rho > 1+\epsilon$ | clipped, $(1+\epsilon)A$ | 0: already increased enough |
| $A > 0$ | $\rho < 1-\epsilon$ | unclipped, $\rho A$ | flows: undo the mistake |
| $A < 0$ | $\rho > 1+\epsilon$ | unclipped, $\rho A$ | flows: undo the mistake |
| $A < 0$ | $\rho < 1-\epsilon$ | clipped, $(1-\epsilon)A$ | 0: already decreased enough |

The value head gets the same treatment: $V^{\text{clip}} = V_{\text{old}} + \mathrm{clip}(V - V_{\text{old}}, -\epsilon_v, \epsilon_v)$, and the loss is $\tfrac12\max\big((V - R)^2, (V^{\text{clip}} - R)^2\big)$, again pessimistic. Two diagnostics tell you whether the update is healthy: *clipfrac*, the fraction of tokens where the clipped branch is active, and *approx_kl*, an estimate of $\mathrm{KL}(\pi_{\text{old}}\|\pi_\theta)$ (here $k_3$ with $\rho$ the PPO ratio). At the first minibatch of an iteration both are exactly 0. If they are still 0 on every later minibatch, your "old" log-probs are not old: debug drill D2.

```python
ratio = torch.tensor([1.5, 0.5, 1.5, 0.5], dtype=torch.float64)
adv = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
logr = ratio.log().requires_grad_(True)
rho = logr.exp()
loss = -torch.min(rho * adv, rho.clamp(0.8, 1.2) * adv).mean()
loss.backward()
assert logr.grad[0] == 0 and logr.grad[3] == 0 and logr.grad[1] != 0 and logr.grad[2] != 0
```

**Averaging.** Losses are averaged over tokens. Token-level averaging (sum over all valid tokens in the batch, divide by their count) gives a long response more total weight than a short one; averaging each sequence first gives each response equal weight. The two differ whenever lengths differ, and the choice changes what the model learns about length (RLHF Book ch. 6, "Loss Aggregation Tradeoffs"; OpenRLHF's `aggregate_loss` implements both). Exercise 7 uses the token-level mean.

### 5.4 One PPO iteration, and the details that bite

1. Sample a response for each prompt in the batch from $\pi_{\text{old}}$; record its token log-probs and values.
2. Score each with the RM; compute reference log-probs; build $r_t$ (§4), then $\hat A_t$ and $R_t$ (§5.1); whiten $\hat A$.
3. For $K$ epochs (N+ uses 4) over minibatches: recompute $\log\pi_\theta$ and $V$, take a step on the policy loss plus a weighted value loss.

Huang et al.'s *N+ Implementation Details* reproduces OpenAI's summarization results with Pythia models and lists what silently breaks the recipe. Disable dropout (Detail 7): with dropout on, two forward passes give different log-probs, so the PPO ratio isn't 1 at the first step and the KL penalty is noise. Extract the reward at EOS (Detail 12). Normalize the RM so that reference responses score 0 (Detail 15). Sample a fixed number of tokens and give a penalty score to responses with no EOS, the "EOS trick" (Detail 23).

## 6. From the KL-optimal policy to DPO

### 6.1 Derivation: the optimum of the KL-regularized objective

Fix a prompt $x$ and drop it from the notation. For any policy $\pi$,

$$J(\pi) = \sum_y \pi(y)\,r(y) - \beta\sum_y \pi(y)\log\frac{\pi(y)}{\pi_{\text{ref}}(y)} = -\beta\sum_y \pi(y)\log\frac{\pi(y)}{\pi_{\text{ref}}(y)\,e^{r(y)/\beta}}.$$

Define $Z = \sum_y \pi_{\text{ref}}(y)\,e^{r(y)/\beta}$ and $\pi^*(y) = \pi_{\text{ref}}(y)\,e^{r(y)/\beta}/Z$, a valid distribution. Substituting $\pi_{\text{ref}}\,e^{r/\beta} = Z\pi^*$:

$$J(\pi) = -\beta\sum_y \pi(y)\log\frac{\pi(y)}{\pi^*(y)} + \beta\log Z = -\beta\,\mathrm{KL}(\pi\,\|\,\pi^*) + \beta\log Z.$$

KL is non-negative and zero only when the distributions match, so the unique maximizer is $\pi^*$ (DPO eq. 4), with optimal value $\beta\log Z$. This is the derivation in DPO App. A.1. Intuitively, $\pi^*$ is the reference reweighted by $e^{r/\beta}$: $\beta$ is a temperature. As $\beta \to 0$ all mass goes to the best response; as $\beta \to \infty$, $\pi^* \to \pi_{\text{ref}}$.

**Worked example.** Two responses, $\pi_{\text{ref}} = (0.5, 0.5)$, $r = (1, 0)$, $\beta = 1$. Then $\pi^* \propto (e, 1)$, so $\pi^* = (0.731, 0.269)$, and $\log Z = \log\frac{e + 1}{2} = 0.620$. Check: $\mathbb{E}_{\pi^*}[r] = 0.731$ and $\mathrm{KL}(\pi^*\|\pi_{\text{ref}}) = 0.111$, so $J(\pi^*) = 0.620 = \beta\log Z$.

```python
ref = torch.log(torch.tensor([0.5, 0.5], dtype=torch.float64)); rw = torch.tensor([1.0, 0.0], dtype=torch.float64)
beta = 1.0
logZ = torch.logsumexp(ref + rw / beta, 0)
logpi = ref + rw / beta - logZ
pi = logpi.exp()
J = (pi * rw).sum() - beta * (pi * (logpi - ref)).sum()
assert abs(pi[0].item() - 0.7311) < 1e-4 and abs(logZ.item() - 0.6201) < 1e-4 and abs(J.item() - logZ.item()) < 1e-12
assert abs((pi * rw).sum().item() - 0.731) < 1e-3 and abs((pi * (logpi - ref)).sum().item() - 0.111) < 1e-3
assert torch.allclose(beta * (logpi - ref), rw - beta * logZ)        # eq. 5, the reparameterization
```

### 6.2 Derivation: the DPO loss

Take logs of $\pi^*$ and solve for the reward (DPO eq. 5):

$$r(x, y) = \beta\log\frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta\log Z(x).$$

Every reward function corresponds to an optimal policy, and this equation goes back from the policy to the reward. Plug it into Bradley–Terry. The term $\beta\log Z(x)$ depends only on the prompt, so it cancels in the difference $r(x, y_w) - r(x, y_l)$, and the intractable partition function is gone (eq. 6):

$$P(y_w \succ y_l \mid x) = \sigma\!\Big(\beta\log\frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta\log\frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\Big).$$

Now *parameterize* the reward through the policy you train, $\hat r_\theta(x, y) = \beta\log\frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$, and fit it by maximum likelihood exactly as in §2. That is the DPO loss (eq. 7):

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)}\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta\log\frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\Big)\Big].$$

The reward model is gone, but it is still there implicitly: the policy *is* the reward model, which is the title of the paper and the content of its §5.1. Analogy: instead of training the critic and then the chef, you train the chef directly on the critic's scorecards, and you can read the critic's opinion off the chef at any time.

**The gradient** (DPO §4; App. A.4 derives it). With $\hat r_w = \hat r_\theta(x, y_w)$ and $\hat r_l = \hat r_\theta(x, y_l)$:

$$\nabla_\theta\mathcal{L}_{\text{DPO}} = -\beta\,\mathbb{E}\Big[\sigma(\hat r_l - \hat r_w)\big(\nabla_\theta\log\pi_\theta(y_w \mid x) - \nabla_\theta\log\pi_\theta(y_l \mid x)\big)\Big].$$

It raises the winner's likelihood and lowers the loser's, weighted by how wrongly the implicit reward currently orders the pair. The paper reports that dropping the weight (plain "unlikelihood") makes the model degenerate.

**Worked example.** At initialization $\pi_\theta = \pi_{\text{ref}}$, so every implicit reward is 0, the loss is $\log 2 = 0.693$ for every pair, and the weight is $\sigma(0) = 1/2$. If training later makes the log-ratio margin $h = 20$ nats with $\beta = 0.1$, the loss is $\log(1 + e^{-2}) = 0.127$.

```python
def dpo(pc, pr, rc, rr, beta):
    return -F.logsigmoid(beta * ((pc - pr) - (rc - rr)))
z = torch.tensor([-42.0], dtype=torch.float64)
assert abs(dpo(z, z - 3, z, z - 3, 0.1).item() - math.log(2)) < 1e-12        # policy == reference
assert abs(dpo(z + 10, z - 10, z, z, 0.1).item() - math.log1p(math.exp(-2))) < 1e-12
assert abs(math.log1p(math.exp(-2)) - 0.1269) < 1e-4
```

Exercise 8 is this loss with two variants from OpenRLHF's `DPOLoss`, and Exercise 9 is $\pi^*$ and the reparameterization identity.

### 6.3 Check: DPO recovers $\pi^*$ (and where it does not)

Exercise 10 makes the theory concrete. One prompt, $K$ responses, a softmax policy over them, and soft labels $p_{ij} = \sigma(r_i - r_j)$ from a true BT reward. Minimizing the soft-label DPO loss drives $\beta[\log\frac{\pi(i)}{\pi_{\text{ref}}(i)} - \log\frac{\pi(j)}{\pi_{\text{ref}}(j)}]$ to $r_i - r_j$ for every compared pair, so $\log\pi = \log\pi_{\text{ref}} + r/\beta + \text{const}$, which is $\pi^*$. It works from a mere chain of comparisons too, as long as the pairs connect all responses. Three caveats follow, and each one shows up in real training:

- **Unseen responses are unconstrained.** A response that appears in no pair gets no gradient. Its logit stays put, but its probability still changes through the normalizer. In a real LM, mass can flow to responses nobody labeled, which is one reason offline DPO can raise the likelihood of odd outputs.
- **Hard labels have no finite optimum.** With a deterministic preference ($p = 1$) the BT likelihood keeps improving as $\hat r_w - \hat r_l \to \infty$, so $\pi(y_l) \to 0$ whatever $\beta$ is. Azar et al. (2023) use this to motivate IPO, which regresses the margin $h$ onto $1/(2\beta)$ with a squared loss, and conservative DPO (cDPO) assumes a label-flip rate $\varepsilon$, which puts the optimum at the finite margin $\beta h = \log\frac{1-\varepsilon}{\varepsilon}$.
- **The data is off-policy.** The pairs come from other models, not from $\pi_\theta$. On-policy or iterative DPO regenerates pairs from the current policy; PPO is on-policy by construction.

### 6.4 DPO in practice

The DPO paper used $\beta = 0.1$ (0.5 for TL;DR), batch 64 and RMSprop at learning rate $10^{-6}$ (App. B); the CS336 supplement uses the same settings. Smaller $\beta$ lets the policy move further from the reference. Log three things every few steps: the loss (it starts at 0.693), the implicit-reward accuracy (the fraction of held-out pairs with $\hat r_w > \hat r_l$; it starts at 0.5), and the mean implicit rewards of chosen and rejected responses. A common and surprising pattern is that *both* chosen and rejected log-probabilities go down while their gap grows, which the RLHF Book (ch. 8) calls preference displacement. N+ Detail 19 found that DPO's implicit reward reached lower validation accuracy than an explicitly trained RM on the same data, across 3 model sizes and 4 seeds, so don't assume the two are interchangeable.

A loss stuck near 0.693 means DPO hasn't moved. Check that gradients reach the policy, that the reference isn't the policy itself, and that the learning rate isn't tiny (§8).

## 7. Measuring a preference-tuned model

**Pairwise accuracy.** For a reward model, accuracy on held-out pairs, counting exact ties as 1/2. Always report an interval: with $n = 1000$ pairs and accuracy near 0.7 the standard error is $\sqrt{0.7 \cdot 0.3/1000} = 0.0145$, so the 95% interval is about ±0.028. Always compare with trivial baselines. On the 1,000 test pairs of `trl-lib/ultrafeedback_binarized`, "the longer response wins" already scores 0.5735 (measured for this week's build).

**Judged win rate.** To compare two policies, generate one response from each per held-out prompt and let a judge pick. Count ties as half a win, and bootstrap over prompts for an interval. The judge must not be the reward model you optimized against, or you are grading the student with the answer key it trained on (Goodhart). This week's build uses a much stronger public RM as the judge, the "gold RM" setup of Gao et al. With 300 prompts, a win rate of 0.55 is *not* significant: the normal-approximation interval is $0.55 \pm 0.056$.

```python
def ci_low(p, n): return p - 1.96 * math.sqrt(p * (1 - p) / n)
assert abs(math.sqrt(0.7 * 0.3 / 1000) - 0.0145) < 1e-4
assert ci_low(0.55, 300) < 0.5 < ci_low(0.57, 300)       # you need about 0.56 or better at n = 300
```

**Length.** Preference data and judges both reward length, and DPO happily learns it. Report the mean length ratio of the two systems, and a length-controlled win rate: fit a logistic regression of "DPO won" on the length difference and read off the predicted win rate at zero difference, the simplest version of the generalized linear model behind length-controlled AlpacaEval (Dubois et al. 2024).

## 8. Common mistakes, and how to spot them

- **Scoring the padding** (D1). Symptom: a response's reward changes with the batch it is in. Fix: gather the value head at `attention_mask.sum(1) - 1`, or at the EOS position.
- **"Old" log-probs recomputed inside the PPO loop** (D2). Symptom: clipfrac and approx_kl are exactly 0 on every minibatch, and the policy moves much further per iteration than $\epsilon$ allows. Fix: compute them once, under `no_grad`, before the first update.
- **Mask not shifted with the labels.** Symptom: the log-probability includes the prediction of the first prompt token, or misses the first response token. Fix: `mask[:, 1:]` with `input_ids[:, 1:]` and `logits[:, :-1]`.
- **`log(sigmoid(.))` or `log(softmax(.))`.** Symptom: `inf` loss once margins grow. Fix: `F.logsigmoid`, `log_softmax`.
- **Dropout on during RL** (N+ Detail 7). Symptom: approx_kl > 0 at the first minibatch. Fix: `model.eval()`-style dropout settings for policy, reference and value model during rollouts and updates.
- **Wrong KL sign or direction.** Symptom: the policy runs away from the reference while "KL" shrinks. The penalty is $-\beta(\log\pi - \log\pi_{\text{ref}})$, on samples from $\pi$.
- **Bootstrapping from padding in GAE, or whitening over padding.** Symptom: advantages of the last real token look random, and the advantage mean drifts with the padding fraction.
- **Masking by multiplication.** `(x * mask).sum()` is fine until one padding entry is `inf` or `nan` (a `-inf` log-prob, a value head that overflowed): `nan * 0` is `nan`, and the loss is `nan`. Masking the *result* with `torch.where` fixes the forward pass but not the backward one, because the gradient through the discarded branch is $0 \times \infty = $ `nan`, and it reaches the model's weights. Fix: select the *inputs* with `torch.where(mask, x, 0)` before computing anything. Exercises 4–7 test this.
- **The reference model drifts.** It must be frozen and in eval mode. With LoRA you can get it for free by disabling the adapter for the reference pass; with full fine-tuning you need a second copy.
- **Template mismatch.** The RM and the judge must see conversations in the chat format they were trained on, and the DPO policy must be scored with the same template it generates with.

## 9. How this is used in practice in 2026

The SFT → preference tuning → RL-with-verifiable-rewards stack is now the standard open recipe; Tülu 3 (Lambert et al. 2024) describes SFT, DPO and RLVR in one paper, and Week 16 covers the RL part. Hugging Face TRL removed `PPOTrainer` and its value-head models in v1.13.0 (September 2026); its current RL trainers (GRPO, RLOO) have no value model. TRL v1.15.0 fused the LM head with the loss in its DPO trainer, cutting peak memory at 8,192 tokens from about 49 GiB to 12 GiB on a 1B model: DPO needs log-probs from two models over two responses, and the logits are the expensive part. PPO with a critic lives on in frameworks such as OpenRLHF, whose loss file is this week's code reading.

Reward models are evaluated as products in their own right. Strong public ones such as Skywork-Reward-V2 (this build's judge) are still Bradley–Terry models, trained on 26 million curated pairs, and a November 2026 study finds that 4-bit quantization flips many individual pairwise decisions while barely moving headline accuracy. A December 2026 ablation reports small DPO runs that end with the loss still near $\log 2$: "the loss went down a bit" is not evidence that preference tuning did anything. Both are in the README's 🆕 section with sources.

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **BT and the RM loss.** $P(y_w \succ y_l) = \sigma(r_w - r_l)$; the negative log-likelihood is $-\log\sigma(r_w - r_l)$ with gradient $-\sigma(r_l - r_w)$ on $r_w$ (and the opposite on $r_l$). Only reward differences enter, so a constant shift is unidentified; InstructGPT adds a bias so that the labeler demonstrations score 0 on average before RL. Accuracy is bounded by how often people agree with each other (about 73% in InstructGPT).
2. **Why KL, and per-token rewards.** The RM is accurate only near the data it was trained on; without the penalty the policy finds responses the RM overrates (reward hacking, Gao et al.). The sequence log-ratio is a sum of per-token log-ratios, so each token gets $-\beta(\log\pi - \log\pi_{\text{ref}})$ and the RM score is added at the final (EOS) token.
3. **GAE.** $\delta_t = r_t + \gamma V_{t+1} - V_t$ and $\hat A_t = \delta_t + \gamma\lambda\hat A_{t+1}$, computed right to left and reset after the last token. $\lambda = 0$ gives the TD error; $\lambda = 1$ gives the reward-to-go minus $V_t$. LLMs use $\gamma = 1$ because episodes are short, the reward arrives at the end, and there is no reason to prefer early tokens.
4. **PPO clip.** $\min(\rho A, \mathrm{clip}(\rho, 1\pm\epsilon)A)$. The gradient is zero when $A > 0$ and $\rho > 1 + \epsilon$, or $A < 0$ and $\rho < 1 - \epsilon$: the token has already moved enough in the helpful direction. The min makes the objective a lower bound, so harmful moves are never clipped away.
5. **DPO in four lines.** (i) The optimum of $\mathbb{E}[r] - \beta\mathrm{KL}$ is $\pi^* = \pi_{\text{ref}}e^{r/\beta}/Z$, because $J(\pi) = -\beta\mathrm{KL}(\pi\|\pi^*) + \beta\log Z$. (ii) Invert: $r = \beta\log(\pi^*/\pi_{\text{ref}}) + \beta\log Z$. (iii) Plug into BT: $Z(x)$ depends only on $x$ and cancels in $r_w - r_l$. (iv) Replace $\pi^*$ by $\pi_\theta$ and minimize the negative log-likelihood: $-\log\sigma(\beta\log\frac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)} - \beta\log\frac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)})$.
6. **Debugging DPO.** *Loss stuck at 0.693, accuracy 0.5:* the policy isn't changing relative to the reference. Look for no gradient (frozen or detached policy log-probs), the reference being the same live model, a learning rate that is far too small, or chosen and rejected swapped in half the data. *Win rate up but responses twice as long:* compute the length ratio and a length-controlled win rate, look at examples, and consider a larger $\beta$, length-balanced pairs or a length-normalized variant.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (OpenRLHF `openrlhf/models/loss.py` at `83b31ec`)</summary>

1. **`PairWiseLoss` vs `LogExpLoss` (lines 301–326).** They are the same function: $\log(1 + e^{-(r_w - r_l)}) = -\log\sigma(r_w - r_l)$. `PairWiseLoss` uses `F.logsigmoid`, which is computed stably; `LogExpLoss` evaluates `torch.log(1 + torch.exp(reject - chosen))` literally, so it overflows to `inf` in float32 once the rejected response leads by more than about 88, and it returns exactly 0 for large positive margins, where `1 + exp(-big)` rounds to 1. The optional `margin` in `PairWiseLoss` subtracts a required gap, as in Llama 2's margin loss.
2. **`PolicyLoss` (lines 174–259).** The log-ratio is clamped to ±20 before `exp` (line 187), so one token whose log-prob jumped cannot overflow the ratio to `inf`; beyond ±20 the clamp passes no gradient, so such a token simply stops contributing, like a clipped one. `surr1`/`surr2` (lines 200–201) are the unclipped and clipped terms with separate `clip_eps_low` and `clip_eps_high` (the asymmetric "clip-higher" of DAPO, Week 16), and `loss = -torch.min(surr1, surr2)` (line 205) is the pessimistic bound from notes §5.3.
3. **`clip_ratio` (line 257)** is `masked_mean(torch.lt(surr2, surr1))`: the fraction of valid tokens where the clipped term is strictly smaller, that is, where the min selects the clipped branch and the gradient is cut. A ratio outside $[1-\epsilon, 1+\epsilon]$ whose clipped term is the larger one (the harmful direction) does *not* count. `ppo_kl` (line 258) is the masked mean of $-\log\rho$, the $k_1$ estimate of $\mathrm{KL}(\pi_{\text{old}}\|\pi_\theta)$.
4. **`ValueLoss` (lines 262–298)** clips the new value to within `clip_eps` of the rollout value, takes the elementwise **max** of the clipped and unclipped squared errors (line 286), so clipping can only make the loss larger, never hide an error, and returns `0.5 * loss`, so its gradient is $V - R$.
5. **`aggregate_loss` (lines 11–39)** has two modes: token-level (masked sum over all tokens divided by the global token count) and sequence-level (each sequence's token mean, then the mean over sequences). With token-level averaging a 500-token response carries 10× the weight of a 50-token one. In `DPOLoss` (lines 329–364), `ipo=True` gives $(h - 1/(2\beta))^2$ with no $\beta$ inside, and `label_smoothing` gives cDPO's $-(1-\varepsilon)\log\sigma(\beta h) - \varepsilon\log\sigma(-\beta h)$; the implicit rewards are `.detach()`ed because they are only logged.

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design outline: preference-tune a customer-support assistant</summary>

**Prompt.** "You have an SFT'd 8B support assistant and budget for 50k human comparisons. Design how you turn them into a better model, and how you'll know it's better."

- **Requirements.** Helpful, correct about policy, polite, safe; latency and cost unchanged (same model size); no regression on tool use or factual QA. Define "better" up front: a judged win rate against the current model with an interval, plus guardrail metrics.
- **Data.** Prompts sampled from real (de-identified) traffic, stratified by intent. Two to four responses per prompt from the current policy (on-policy pairs), labeled with a rubric; measure inter-annotator agreement on a 5% overlap set, since it caps RM accuracy. Hold out prompts by conversation, not by pair. Look for length and style shortcuts ("longer wins" baseline).
- **Model.** Option A: an RM (BT loss, initialized from the SFT model, reward read at EOS) plus PPO or GRPO with a KL penalty. Option B: DPO directly from the pairs. Pick DPO first: two models in memory, no sampling loop, easy to debug. Keep the RM anyway: it is your offline evaluator and reranker, and it enables iterative DPO (regenerate pairs, label with the RM, repeat).
- **Training.** DPO with $\beta \approx 0.1$, a small learning rate, one or two epochs; log loss, implicit-reward accuracy, chosen and rejected log-probs, and KL to the reference. LoRA if memory-bound; reference by disabling the adapter.
- **Evaluation.** Pairwise RM accuracy (with CI) on held-out pairs; win rate of new vs old judged by humans on a few hundred prompts and by a stronger model or RM on thousands; length-controlled win rate; regression suites (policy QA, tool calls, refusals and over-refusals). Watch for reward hacking: high RM score with worse human judgments.
- **Serving.** Same architecture, so a drop-in swap; ship behind an A/B test with business metrics (resolution rate, escalations, CSAT) and a quick rollback.
- **Cost.** Human labels dominate (50k comparisons); DPO training is a few GPU-hours to a GPU-day at 8B; evaluation with a judge is cheap next to labels.
- **Risks.** Label noise and rubric drift; the policy learning verbosity or sycophancy; over-refusal; off-policy pairs that teach the wrong distribution; overfitting the judge. Mitigations: agreement audits, length controls, on-policy refresh, human spot checks, and keeping the judge separate from anything you train on.

</details>
