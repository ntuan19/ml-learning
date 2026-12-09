# Week 17 notes · The full pipeline: nanochat

These notes walk one small chat model from raw text to a graded chatbot, the way [nanochat](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd) does it. Then they cover the two ideas you need to judge any post-trained model: how its scores can be inflated by **contamination**, and how small models inherit skill from big ones through **distillation**. Every number below was recomputed in Python; every code block runs as is (run them in order in one session).

## 0. Learning objectives

By Sunday you can:

1. Run the nanochat pipeline (tokenizer, pretraining, base evaluation, SFT, chat evaluation) and account for its compute: FLOPs, MFU, hours and dollars.
2. Derive bits per byte from per-token loss, and score a multiple-choice question the way CORE does.
3. Implement the chat-format loss mask and the calculator tool loop, and explain every 0 and 1 in the mask.
4. Derive the unbiased pass@k estimator, and put a standard error on any accuracy you report.
5. Measure 8-gram contamination of an eval set against a corpus and estimate how much it inflates the score.
6. Derive the gradients of Hinton distillation and of on-policy (reverse-KL) distillation, and implement the Llama 3 DPO loss.

## 1. The pipeline end to end

**Intuition.** Think of a bakery line. Flour (raw web text) goes through a mill (the tokenizer), then a long, expensive bake (pretraining) makes a plain loaf (the base model). A short finishing step (supervised fine-tuning, SFT) shapes it into something you can serve: a model that waits for a question, answers, and stops. Quality control (evaluation) samples loaves at each step. nanochat runs the whole line on one 8-GPU node in a couple of hours.

```
 ClimbMix shards ──► tok_train (BPE, 32,768 tokens) ──► tok_eval (compression)
        │
        ▼
 base_train  d24, --target-param-data-ratio=8, FP8 ──► base_eval: CORE, val bpb, samples
        │
        ▼
 chat_sft  (SmolTalk + MMLU aux x3 + GSM8K x4, masked loss) ──► chat_eval -i sft: ChatCORE
        │
        ▼ (optional, not in the speedrun)
 chat_rl   (REINFORCE-style on GSM8K) ──► chat_eval -i rl
```

Two things changed in 2026 that the course spec doesn't show. **Midtraining was deleted** on 31 January 2026 (commit [`1ddaad1`](https://github.com/karpathy/nanochat/commit/1ddaad1c1c37f3553a59f556bc757c4aea585bef), explained in discussion [#481](https://github.com/karpathy/nanochat/discussions/481)): once every training row starts at a document boundary with `<|bos|>` (the BOS-aligned loader), the separate stage wasn't needed, and its conversation and tool-use data now sit inside SFT, so the pipeline is tokenizer → pretraining → SFT. And **RL is optional**: `scripts/chat_rl.py` still exists, but `runs/speedrun.sh` stops after SFT.

**Compute accounting.** The standard estimate is that training costs about $6N$ FLOPs per token for $N$ parameters (2 for the forward pass, 4 for the backward), plus attention. nanochat prints its own estimate per token and in total. The first leaderboard run (January 2026) logged 16,704 steps of 524,288 tokens, $4.330784\times10^{19}$ FLOPs, and 10,949 s of training on 8 H100s. From those numbers:

$$D = 16{,}704 \times 524{,}288 = 8.758\times10^{9}\ \text{tokens},\qquad \frac{C}{D} = 4.95\times10^{9}\ \text{FLOPs/token}.$$

**Model FLOPs utilization (MFU)** is the share of the hardware's peak that did useful model math:

$$\text{MFU} = \frac{C}{t \cdot G \cdot F_{\text{peak}}} = \frac{4.330784\times10^{19}}{10{,}949 \cdot 8 \cdot 9.89\times10^{14}} = 0.500,$$

where $t$ is wall-clock seconds, $G$ the number of GPUs and $F_{\text{peak}}$ the dense BF16 peak of one H100 SXM (989 TFLOP/s). Half of peak is very good for a small model. The current record (1.65 h) comes from a better data mix (ClimbMix, March 2026), FP8 matmuls and other changes logged in `dev/LEADERBOARD.md`, which together reach the GPT-2 line in about half the time.

```python
D = 16_704 * 524_288
C, t, G, peak = 4.330784e19, 10_949, 8, 989e12
assert abs(D - 8.758e9) / 8.758e9 < 1e-3
assert abs(C / D - 4.95e9) / 4.95e9 < 1e-2
mfu = C / (t * G * peak)
assert abs(mfu - 0.500) < 1e-3
```

**Dollars.** At Lambda's on-demand price for an 8×H100 node, $4.59 per GPU-hour or $36.72 per hour (checked 2026-12-08), 2.5 hours of node time costs $91.80. That covers setup, the data download, tokenizer training, about 1.7 h of pretraining, both evaluations and SFT, with a little slack. RunPod's Community Cloud at $2.69 per GPU-hour would cost about $54 for the same 2.5 h.

## 2. Measuring a base model

### 2.1 Bits per byte

**Intuition.** Mean loss per token depends on the tokenizer. A tokenizer with bigger tokens makes fewer, harder predictions, so you can't compare two models' losses if their vocabularies differ. Bits per byte asks a fairer question: how many bits does the model need, on average, to encode one byte of the text? It's like comparing two cars by fuel per kilometre instead of fuel per trip.

**Definition.** Let position $i$ have target token $y_i$ with loss $\ell_i = -\ln p(y_i\mid y_{<i})$ in nats, and let $b(y)$ be the UTF-8 byte length of token $y$ (0 for special tokens). Over the counted positions $S$ (target not ignored, $b(y_i)>0$):

$$\text{bpb} = \frac{\sum_{i\in S}\ell_i}{\ln 2\cdot\sum_{i\in S} b(y_i)}.$$

**Derivation.** The model assigns the whole text the probability $\prod_i p(y_i\mid y_{<i})$. Its code length in bits is $-\log_2\prod_i p = \sum_i \ell_i/\ln 2$. Divide by the number of bytes the text contains and you get bits per byte. The ratio is independent of how the bytes were cut into tokens, because a better tokenization only redistributes the same total code length over fewer tokens. If a model averages $\bar b$ bytes per token, then mean loss per token $= \text{bpb}\cdot\ln 2\cdot\bar b$. With a hypothetical 4.5 bytes per token, nanochat's val bpb of 0.7177 is 2.24 nats per token.

**Worked example.** Three targets with losses 1, 1 and 4 nats and byte lengths 1, 2 and 3 give $6/(6\ln 2) = 1.443$ bits per byte. Averaging the per-token ratios instead would give 1.362, which is wrong.

```python
import math
nll, nbytes = [1.0, 1.0, 4.0], [1, 2, 3]
bpb = sum(nll) / (math.log(2) * sum(nbytes))
assert abs(bpb - 1.4427) < 1e-4
wrong = sum(l / b for l, b in zip(nll, nbytes)) / 3 / math.log(2)
assert abs(wrong - 1.3625) < 1e-4
assert abs(0.7177 * math.log(2) * 4.5 - 2.24) < 0.01
```

A subtle bug lives here: targets of $-1$ mean "ignore", and `token_bytes[-1]` silently returns the length of the *last* vocabulary entry. nanochat replaces ignored ids with 0 before indexing (Exercise 2).

### 2.2 CORE: scoring a base model without generation

A base model can't follow instructions, so you can't ask it "A, B, C or D?". CORE (from the DCLM benchmark suite) asks it to *continue* text instead, across 22 tasks such as HellaSwag, ARC and PIQA. For a multiple-choice task, you build one sequence per choice, "context + choice $c$". You then score each choice by the **mean** cross-entropy of its continuation tokens and pick the lowest:

$$\hat c = \arg\min_c \frac{1}{e_c - s_c}\sum_{t=s_c}^{e_c-1} -\ln p(x_t\mid x_{<t}).$$

The logits at position $t-1$ predict token $t$, so the loss for continuation tokens $[s_c, e_c)$ comes from logit positions $[s_c-1, e_c-1)$. nanochat writes this as `losses[i, si-1:ei-1].mean()`. Use the mean, not the sum: a sum penalizes long answers just for being long. Some tasks are "schema" tasks, where the choices are different *contexts* followed by a shared continuation. Those find the common suffix instead of the common prefix, and score the shared part.

Raw accuracies aren't comparable across tasks, because chance is 25% on a 4-way task and 50% on a 2-way one. CORE therefore **centers** each task, with $b$ its random-guess accuracy:

$$\text{centered} = \frac{\text{acc} - b}{1 - b},\qquad \text{CORE} = \text{mean over tasks}.$$

So 0 means chance and 1 means perfect. GPT-2 (2019) scores 0.256525. That is the line nanochat's speedrun is timed against: the leaderboard records the wall-clock time to beat it.

```python
acc, b = 0.6292, 0.25
assert abs((acc - b) / (1 - b) - 0.5056) < 1e-4
```

## 3. The chat format, the loss mask, and SFT

**Intuition.** SFT is pretraining on a script. The script marks whose line is whose, and the model is graded only on its own lines: an actor rehearses their part, not the other actors'.

nanochat renders a conversation with nine special tokens: `<|bos|>`, `<|user_start|>`, `<|user_end|>`, `<|assistant_start|>`, `<|assistant_end|>`, `<|python_start|>`, `<|python_end|>`, `<|output_start|>` and `<|output_end|>`. Every token also gets a mask bit: 1 if the model is trained to produce it.

```
<|bos|> <|user_start|> What is 3*4? <|user_end|> <|assistant_start|> It is <|python_start|> 3*4 <|python_end|> <|output_start|> 12 <|output_end|> . <|assistant_end|>
   0          0             0             0              0             1          1           1        1            0          0        0       1         1
```

Each bit has a reason:

- **User text is 0.** You don't want the model to learn to write the user's messages.
- **`<|assistant_start|>` is 0.** At inference the engine appends it to the prompt, so it's never predicted.
- **The tool call (`<|python_start|>` … `<|python_end|>`) is 1.** Deciding to call the calculator, and what to type into it, is the skill being taught.
- **The tool output is 0.** At test time Python writes those tokens. Training on them would teach the model to invent results.
- **`<|assistant_end|>` is 1.** The model must learn to stop.

A system message is merged into the first user message, joined by a blank line, and the whole sequence is truncated to 2,048 tokens.

**From masks to targets.** Training pairs are `inputs = ids[:-1]` and `targets = ids[1:]`. Target $t$ is token $t+1$, so its mask is `mask[1:]`. That one-position shift is the whole of debug drill D1. If you use `mask[:-1]` instead, two things go wrong. The first answer token is never trained, because the position holding `<|assistant_start|>` gets ignored. And the token *after* `<|assistant_end|>` becomes a target, which in a multi-turn chat is `<|user_start|>`, so the model is trained to open the user's next turn, a token it should never be asked to write. nanochat's own history has a version of this: pull request [#582](https://github.com/karpathy/nanochat/pull/582) reports that a refactor accidentally dropped the SFT mask. Restoring it raised a d23 model's ChatCORE from about 0.315 to about 0.355.

```python
ids  = ["bos", "us", "q", "ue", "as", "a1", "a2", "ae", "us2"]
mask = [0,     0,    0,   0,    0,    1,    1,    1,    0]
right = [t for t, m in zip(ids[1:], mask[1:]) if m]
wrong = [t for t, m in zip(ids[1:], mask[:-1]) if m]
assert right == ["a1", "a2", "ae"]
assert wrong == ["a2", "ae", "us2"]
```

**What nanochat's SFT does.** It warm-starts from the base checkpoint, optimizer momentum included, but resets the learning rates. It starts at 0.8 of the pretraining learning rate, stays flat, and decays to zero over the last half. The training mixture is 789,759 rows: SmolTalk (460K general conversations), three copies of MMLU auxiliary_train (100K multiple-choice questions each) and four copies of GSM8K train (about 8K grade-school math problems each, with calculator calls). Rows are packed by **best fit**: each row takes the longest buffered conversation that still fits. When none fits, the rest of the row is padded with `<|bos|>` and mask 0, so no conversation is ever cut in half.

## 4. Evaluating a chat model

### 4.1 ChatCORE and its noise

`chat_eval` runs five tasks:

- **Categorical:** ARC-Easy, ARC-Challenge and MMLU. The model's answer letter is read from its logits, restricted to the valid letters.
- **Generative:** GSM8K and HumanEval. The model samples a full answer, which is checked by extracting the number after `####` or by running the unit tests.

ChatCORE is the centered mean over the five, with baselines 0.25, 0.25, 0.25, 0 and 0.

Every accuracy is an average of Bernoulli outcomes, so give it a standard error, $\text{SE} = \sqrt{p(1-p)/n}$. At the pinned commit, issue [#860](https://github.com/karpathy/nanochat/issues/860) measured GSM8K at 2.35% on 1,319 problems, which is ±0.82 points at 95%. HumanEval has only 164 problems, so its 12.80% carries ±5.1 points. Two runs that differ by 3 points on HumanEval are not distinguishable. Two that differ by 8 points on GSM8K are.

```python
def se(p, n):
    return math.sqrt(p * (1 - p) / n)
assert abs(1.96 * se(0.0235, 1319) - 0.0082) < 2e-4
assert abs(1.96 * se(0.128, 164) - 0.0511) < 2e-4
assert abs(se(0.05, 24) - 0.0445) < 1e-4      # the 24-sample ChatCORE estimate during SFT
```

### 4.2 The GSM8K collapse: a format failure

Issue #860 is this week's best case study. A July 2026 commit removed two small synthetic SFT tasks, identity conversations and spelling drills, cutting the mixture from 1,071,759 to 789,759 rows. On the same base model, GSM8K fell from 10.31% to 2.35%, while ARC and MMLU barely moved and HumanEval went *up*. A drop that narrow, on the one task that needs a long free-form answer and calculator calls, points to **format**, not knowledge. The model stops producing the `#### <number>` ending, or garbles the tool syntax. To check, read 20 failed samples before you trust the number. This week's build makes you do exactly that.

### 4.3 pass@k and the unbiased estimator

For code, you often sample $k$ programs and ask whether *any* passes. Call that pass@k. The naive estimate takes one batch of $k$ samples per problem, which is noisy. Chen et al. (2021) instead draw $n \ge k$ samples, count the $c$ that are correct, and use:

$$\widehat{\text{pass@}k} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}.$$

**Why it's unbiased.** Fix a problem whose samples are each correct with probability $p$, so $c\sim\text{Binomial}(n,p)$. Given $c$, the ratio $\binom{n-c}{k}/\binom{n}{k}$ is the probability that a uniformly random $k$-subset of the $n$ samples contains no correct one. Averaging over $c$ as well, it is the probability that $k$ particular samples, chosen without looking, are all wrong. The samples are i.i.d., so that probability is $(1-p)^k$:

$$\mathbb{E}_c\!\left[\frac{\binom{n-c}{k}}{\binom{n}{k}}\right] = (1-p)^k \quad\Longrightarrow\quad \mathbb{E}\big[\widehat{\text{pass@}k}\big] = 1-(1-p)^k = \text{pass@}k.$$

The plug-in $1-(1-c/n)^k$ is biased low: $(1-x)^k$ is convex, so by Jensen $\mathbb{E}[(1-\hat p)^k] \ge (1-p)^k$. For example, with $n=10$, $c=2$ and $k=5$ the unbiased estimate is $1-56/252 = 0.778$, while the plug-in gives 0.672. (nanochat's `chat_rl` reports "any of the first $k$ samples is correct", which is also unbiased but noisier: the estimator above averages it over every subset.)

Computing $\binom{n}{k}$ overflows float64 near $n=1030$. Use the product $\prod_{i=n-c+1}^{n}(1-k/i)$ in log space, as Exercise 4 asks.

```python
from math import comb
import numpy as np
from scipy.stats import binom
assert abs(1 - comb(8, 5) / comb(10, 5) - 0.7778) < 1e-4 and abs(1 - 0.8**5 - 0.6723) < 1e-4
n, k, p = 20, 5, 0.1
cs = np.arange(n + 1)
unbiased = sum(binom.pmf(c, n, p) * (1 - comb(n - c, k) / comb(n, k)) for c in cs)
assert abs(unbiased - (1 - (1 - p) ** k)) < 1e-12
```

## 5. Tool use: the calculator loop

At inference, nanochat's `Engine` runs a small state machine for each row:

```
sample token ──► python_start?  ──► start collecting
             ──► python_end?    ──► evaluate collected text; if OK, queue [output_start, result..., output_end]
             ──► assistant_end or bos? ──► row done
next step: if the queue is non-empty, emit from it (mask 0) instead of sampling
```

The calculator accepts only digits, `+ - * / . ( )` and spaces, after stripping commas, and refuses `**` so that nobody can ask for $9^{9^9}$. It also allows `.count(` on strings, for spelling questions. The forced tokens get mask 0, the same as the rendered `python_output` parts at training time. Training and inference agree on who writes what, and that agreement is the point. Exercise 10 builds this loop with a safe AST evaluator in place of `eval`.

## 6. Contamination

**Intuition.** If the exam questions leaked into the textbook, a high score proves less. Contamination analysis asks two questions. Which test examples appear in the training data? And does the model do better on exactly those?

**Definition (Llama 3, §5.1.4).** Take the example's tokens and slide a window of 8. Call a token *covered* if some 8-gram containing it occurs anywhere in the corpus. The contamination ratio is the share of covered tokens. An example is "contaminated" if its ratio reaches a threshold $\mathcal T_D$ chosen per dataset.

**How to choose $\mathcal T_D$: the estimated performance gain (EPG).** Split the eval set by the threshold, and compare accuracy on everything with accuracy on the clean part:

$$\text{EPG}(\mathcal T) = \text{acc}(\text{all}) - \text{acc}(\{x : r(x) < \mathcal T\}).$$

Singh et al. (2024) choose the detector, and its threshold, that maximizes this gap. That makes it an empirical definition: contamination is whatever the model demonstrably benefits from. Llama 3 picks $\mathcal T_D$ per dataset to maximize a significant EPG across its three model sizes.

**Worked example.** Take 40 examples: 20 with ratio 0 (half right), 10 with ratio 0.5 (6 right) and 10 with ratio 0.9 (all right). Overall accuracy is 0.65. At $\mathcal T = 0.5$ the clean set is the first 20, with accuracy 0.50, so EPG is 0.15. At $\mathcal T = 0.9$ the clean set has 30 examples at 0.533, so EPG is 0.117. You'd choose 0.5.

```python
r = [0.0] * 20 + [0.5] * 10 + [0.9] * 10
y = [1] * 10 + [0] * 10 + [1] * 6 + [0] * 4 + [1] * 10
acc_all = sum(y) / 40
def clean_acc(T):
    kept = [yi for yi, ri in zip(y, r) if ri < T]
    return sum(kept) / len(kept)
assert abs(acc_all - clean_acc(0.5) - 0.15) < 1e-12
assert abs(acc_all - clean_acc(0.9) - 0.11667) < 1e-4
```

**Reading Llama 3's Table 15.** A high contamination percentage doesn't always mean a high gain:

- **High percentage, high gain.** HellaSwag is 85% "contaminated", with gains of about 14–15 points at every size. PiQA is 55% with about 8, and BBH is 95% with 26–41.
- **High percentage, small gain.** Natural Questions is 52% with at most 1.6 points, BoolQ is 96% with about 4, and GSM8K is 41% with at most 1.3.
- **The percentage depends on the threshold.** Each row is reported at the $\mathcal T_D$ that maximizes the gain. For SQuAD and MATH the paper notes that low thresholds flag a lot of contamination but show no gain, so the table lists 0% and 1%. Read that as "no measurable benefit", not "clean". Estimates can also be noisy across sizes: QuaC (99%) gains 2.4, 11.0 and 6.4 points, and WorldSense runs from −3.1 to +3.9.
- **Not measured at all.** For HumanEval, MBPP, MMLU and MMLU-Pro, 8-gram overlap flags so much, even at high thresholds, that no useful gain estimate is possible. The paper says those need other methods.

**Pitfalls.**

- **Templates.** Never scan the *rendered* prompt. Boilerplate such as "Respond only with the letter of the correct answer" matches every training example that used the same template.
- **Partial corpus scans.** Scanning a sample of the corpus gives only a lower bound on the ratio.
- **Which corpus.** SFT data is a likelier leak than pretraining data. In nanochat, the MMLU auxiliary_train split that SFT repeats three times is built from other benchmarks' training questions (ARC, MCTest, OBQA, RACE), so measure ARC against it.
- **Normalization.** Lowercasing and stripping punctuation catches more near-copies, but it also catches more coincidences.
- **Unions of short matches.** Singh et al. found that the *longest* contaminated substring is a better signal than the union of all matched spans, which is what the Llama 3 ratio uses.

## 7. Distillation

### 7.1 Hinton's soft targets

**Intuition.** A teacher's wrong answers carry information. A big image model that says "2" with 0.9 and "7" with 0.09 is telling the student that this 2 looks a bit like a 7. One-hot labels throw that away. Distillation trains the student on the teacher's full distribution. Raising the temperature turns those faint hints up so the student can hear them. It's like a teacher who shows their working, not just the final answer.

**Definitions (Hinton, Vinyals and Dean 2015).** With logits $z$ (student) and $v$ (teacher) and temperature $T$:

$$q_i = \frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}\ \ (\text{eq. 1}),\qquad p_i = \frac{\exp(v_i/T)}{\sum_j \exp(v_j/T)}.$$

The soft loss is the cross-entropy $C = -\sum_i p_i\log q_i$. It equals $\mathrm{KL}(p\,\|\,q)$ plus the teacher's entropy, which is a constant, so the two have the same gradient.

**Derivation of eq. 2.** Using $\partial \log q_j/\partial z_i = (\delta_{ij} - q_i)/T$:

$$\frac{\partial C}{\partial z_i} = -\sum_j p_j\,\frac{\delta_{ij}-q_i}{T} = \frac{1}{T}\Big(q_i\sum_j p_j - p_i\Big) = \frac{1}{T}(q_i - p_i).$$

**The high-temperature limit (eqs. 3–4).** For large $T$, $e^{x/T}\approx 1 + x/T$, so $q_i \approx (1+z_i/T)/(N+\sum_j z_j/T)$, where $N$ is the number of classes. If both sets of logits have zero mean, the sums vanish and

$$\frac{\partial C}{\partial z_i} \approx \frac{1}{T}\left(\frac{1+z_i/T}{N} - \frac{1+v_i/T}{N}\right) = \frac{1}{NT^2}(z_i - v_i)\quad(\text{eq. 4}).$$

That is the gradient of $\frac{1}{2NT^2}\sum_i (z_i - v_i)^2$: at high temperature, distillation *is* matching logits, the older trick of Caruana and colleagues. It also shows why the soft term is multiplied by $T^2$. Its gradients shrink like $1/T^2$, and without the factor, changing $T$ would silently re-weight the soft term against the hard-label term. The full loss is

$$L = \alpha\,T^2\,\mathrm{KL}(p_T\,\|\,q_T) + (1-\alpha)\,\mathrm{CE}(z, y).$$

**Worked example.** Teacher $v=(4,1,0)$, student $z=(2,1,0)$:

- **At $T=1$:** $p=(0.936,0.047,0.017)$, $q=(0.665,0.245,0.090)$, KL $=0.214$.
- **At $T=4$:** $p=(0.543,0.257,0.200)$, $q=(0.419,0.326,0.254)$. KL is only 0.031, but $T^2\cdot$KL $=0.498$, and the gradient $T(q-p)=(-0.497, 0.279, 0.217)$ is close to the eq. 4 prediction for centered logits, $(z-v)/N = (-0.444, 0.222, 0.222)$.

```python
import torch, torch.nn.functional as F
v, z = torch.tensor([4.0, 1.0, 0.0]), torch.tensor([2.0, 1.0, 0.0])
T = 4.0
p, q = F.softmax(v / T, -1), F.softmax(z / T, -1)
kl = (p * (p.log() - q.log())).sum()
assert abs(float(T * T * kl) - 0.498) < 1e-3
zz = z.clone().requires_grad_()
(T * T * (p * (p.log() - F.log_softmax(zz / T, -1))).sum()).backward()
assert torch.allclose(zz.grad, T * (q - p), atol=1e-6)          # eq. 2 times T^2
approx = ((z - z.mean()) - (v - v.mean())) / 3                   # eq. 4 times T^2
assert torch.allclose(T * (q - p), approx, atol=0.06)
```

Hinton's paper reports two headline results:

- **MNIST.** Distilling at $T=20$ took a small net from 146 test errors to 74, against the big net's 67.
- **Speech.** One distilled model kept most of a 10-model ensemble's gain, with 60.8% frame accuracy against the ensemble's 61.1% and the baseline's 58.9%.

### 7.2 Distilling language models

For an LLM, the "classes" are the vocabulary at each position. Three versions matter in 2026:

1. **Token-level, off-policy:** run Hinton's loss on every position of text written by people or by the teacher. When you have only the teacher's samples and not its logits, this reduces to SFT on teacher outputs (sequence-level distillation). Most "distilled" open models are made this way.
2. **On-policy:** the student writes, the teacher grades each token. With student policy $\pi_s$ and teacher $\pi_t$, minimize the per-token reverse KL on the student's own samples:
   $$\mathrm{KL}(\pi_s\,\|\,\pi_t) = \mathbb{E}_{x\sim\pi_s}\big[\log\pi_s(x) - \log\pi_t(x)\big].$$
   **Derivation of the gradient.** Write $f = \log\pi_s - \log\pi_t$. Then $\nabla\,\mathbb{E}_{\pi_s}[f] = \mathbb{E}_{\pi_s}[\nabla f] + \mathbb{E}_{\pi_s}[f\,\nabla\log\pi_s]$. The first term is $\mathbb{E}_{\pi_s}[\nabla\log\pi_s] = \sum_x \nabla\pi_s(x) = \nabla 1 = 0$. So
   $$\nabla\,\mathrm{KL}(\pi_s\,\|\,\pi_t) = \mathbb{E}_{x\sim\pi_s}\big[(\log\pi_s(x)-\log\pi_t(x))\,\nabla\log\pi_s(x)\big].$$
   That is a policy gradient with per-token advantage $A = -(\log\pi_s - \log\pi_t)$, held constant. The Thinking Machines post (October 2025) uses exactly this, with discount 0, on top of a standard RL loop. Exercise 8 checks it by Monte Carlo against the exact gradient.
3. **Forward or reverse?** Forward KL, $\mathrm{KL}(p\,\|\,q)$ as in Hinton, is **mean-seeking**: the student must put mass everywhere the teacher does. Reverse KL is **mode-seeking**: the student is punished for putting mass where the teacher has none, so it may pick one mode and do it well. A small student that can't cover a two-mode teacher does better under reverse KL:

```python
def kl(a, b):
    return float((a * (a / b).log()).sum())
p_t = torch.tensor([0.4985, 0.001, 0.001, 0.001, 0.4985])
q_mode = torch.tensor([0.96, 0.01, 0.01, 0.01, 0.01])
q_flat = torch.full((5,), 0.2)
assert kl(p_t, q_flat) < kl(p_t, q_mode)        # forward KL prefers spreading out
assert kl(q_mode, p_t) < kl(q_flat, p_t)        # reverse KL prefers one mode
```

**Why on-policy wins.** Off-policy distillation trains on states the teacher visits. At test time the student visits *its own* states, including its mistakes, and has never been taught how to recover from them. This is exposure bias, the same issue that motivates DAgger in imitation learning. On-policy distillation trains exactly where the student goes, and it gives dense per-token feedback, unlike RL's one reward per episode. The Thinking Machines post cites the Qwen3 report. Starting from the same off-policy-distilled 8B checkpoint (55.0% on AIME'24), RL reached 67.6% for 17,920 GPU-hours, while on-policy distillation reached 74.4% for 1,800.

**The capacity gap.** A teacher that's too far ahead can be a worse teacher. The December 2026 paper *Not All Teachers Are Reachable* shows a Qwen3-1.7B student matching its own RL-trained version almost perfectly. Against 4B and 8B RL teachers, its top-16 token overlap plateaus near 0.75.

## 8. The Llama 3 post-training recipe

Llama 3 (2024) ran six rounds of the same loop:

1. **Reward model.** Train a reward model on human preference pairs. The margin term was dropped, and when an annotator also edited the chosen answer, the ranking became edited > chosen > rejected.
2. **Rejection sampling.** Sample several answers per prompt and keep the best by reward.
3. **SFT.** Train on the kept answers plus synthetic data, with the prompt tokens masked from the loss, at learning rate $10^{-5}$ for 8.5K–9K steps.
4. **DPO.** Run DPO on the newest preference batches, at learning rate $10^{-5}$ with $\beta = 0.1$.
5. **Model averaging.** At each stage, average the models from runs with different data or hyperparameters.

Two DPO changes matter for this week.

**Masking formatting tokens.** For a preference pair with chosen $y_w$, rejected $y_l$ and reference model $\pi_{\text{ref}}$, DPO uses

$$m = \beta\Big[\big(\log\pi(y_w) - \log\pi_{\text{ref}}(y_w)\big) - \big(\log\pi(y_l) - \log\pi_{\text{ref}}(y_l)\big)\Big],\qquad L_{\text{DPO}} = -\log\sigma(m),$$

where $\log\pi(y) = \sum_t \log\pi(y_t\mid y_{<t})$. Differentiate with respect to one token's log-prob. A chosen token gets $\partial L/\partial \ell^w_t = -\beta\,\sigma(-m)$, pushed up. A rejected token gets $+\beta\,\sigma(-m)$, pushed down by the same amount. Header and end-of-turn tokens appear in *both* responses, in near-identical contexts. So the model is told to raise and lower the same prediction at once. Llama 3 reports this caused tail repetition and abrupt endings. Masking those tokens out of both sums removes the conflict. At initialization ($\pi = \pi_{\text{ref}}$), $m=0$ and $L = \ln 2 = 0.693$.

**An NLL anchor.** DPO only constrains the *difference* of log-probs, and both can fall together, a known failure in which the chosen answer becomes less likely. Llama 3 adds $0.2\times$ the length-normalized NLL of the chosen response, following Pang et al. (2024). Exercise 9 implements both changes.

## 9. Common mistakes and how to spot them

- **Mask shifted the wrong way (D1).** The symptom is an odd first word, and a model that predicts `<|user_start|>` right after `<|assistant_end|>`. Check that `targets[t]` uses `mask[t+1]`.
- **Temperature on one side only (D2).** The student comes out under-confident, and the loss isn't zero even when the student equals the teacher. Both softmaxes must use the same $T$. Test that student = teacher gives zero loss and zero gradient.
- **Missing $T^2$.** Changing $T$ silently changes the soft/hard balance. Check the gradient against $T(q-p)$.
- **Negative indices in bpb.** `token_bytes[-1]` is the last token's length. Mask before indexing.
- **Summing continuation losses in CORE.** This biases the model toward short choices.
- **Reporting pass@k with $1-(1-c/n)^k$.** It's biased low.
- **Scanning rendered prompts for contamination.** The template matches everywhere.
- **Trusting one number.** A HumanEval swing of 3 points is noise (±5 points at 95%). Read samples whenever a single generative task moves.
- **Forgetting to stop the node.** The bill keeps running after `speedrun.sh` exits. Use the shutdown checklist in BUILD.md.

## 10. How this is used in practice in 2026

The four-stage recipe (pretrain, SFT, preference optimization, RL) is still the backbone, but distillation now carries much of the load:

- **Distilling from RL experts.** MiniMax-M4 (December 2026) trains several RL-specialized experts, then merges them into one model with multi-teacher on-policy distillation.
- **Cheaper on-policy distillation.** Work such as *Distillation Without Completion* restricts the forward KL to a few student-sampled candidates to cut cost.
- **Contamination checks.** *Benchleaking Is Accelerating* (November 2026) proposes scoring leaked examples as wrong. It finds one 2026 base model (ERNIE-5.5-Flash-Base) reproducing 96% of HumanEval problems with their reference solutions. *How Much Is Left Matters* shows that "complete this prompt" leakage tests raise false alarms when little text is left to complete.
- **Open speedruns.** Projects like nanochat keep a public leaderboard of time-to-GPT-2. That turns pipeline engineering (data mix, FP8, optimizer) into something you can measure in dollars.

See the README's 🆕 section for links.

## Code-reading answers

<a id="code-reading-answers"></a>
<details><summary>Answers for scripts/chat_sft.py at 92d63d4</summary>

1. **Packing.** For each row, it scans a buffer of 100 rendered conversations and pops the *longest* one that still fits in the remaining space (best fit). When nothing fits, the rest of the row is padded with `<|bos|>` and mask 0, and the row ends. No conversation is ever cropped: render_conversation already caps each one at 2,048 tokens, and a row holds 2,049.
2. **Why `mask[:, 1:]`.** `targets = batch[:, 1:]`, so target column $t$ is token $t+1$, and its "should I learn this?" bit is `mask[t+1]`. Using `mask[:, :-1]` is debug drill D1.
3. **Why line 296 is redundant.** Padding positions already have mask 0, so `mask_targets == 0` has set their targets to −1. The extra loop sets the same positions again. It's a safety net in case the padding mask ever changes.
4. **Loss normalization.** `model(x, y)` returns the mean over *non-ignored* targets in that micro-batch, divided by `grad_accum_steps`. A micro-batch with few supervised tokens therefore gets the same weight as one with many, so tokens are not weighted equally across micro-batches or across GPUs. A true token mean would sum the losses and divide by the global count of supervised tokens.
5. **ChatCORE during SFT.** It uses only 24 problems per generative task, so its standard error at $p = 0.05$ is $\sqrt{0.05\cdot0.95/24} = 0.044$, as large as the signal. Treat it as a smoke test, and trust the full `chat_eval` at the end.

</details>

## Gate answers

<a id="gate-answers"></a>
<details><summary>Answers to the ✅ gate questions</summary>

1. **bpb vs. mean loss.** Mean loss per token depends on the tokenizer; bits per byte doesn't, because it divides the total code length by the bytes of text. To convert, loss per token $=$ bpb $\cdot\ln 2\cdot$ bytes per token $= 0.7177\times0.693\times4.5 = 2.24$ nats.
2. **The mask.** Mask 1 goes on assistant text, the tool call tokens (python_start, expression, python_end) and assistant_end. Mask 0 goes on bos, every user token, assistant_start and the tool output (output_start, result, output_end). The model chooses to call the tool and must learn to stop, but Python writes the output at test time.
3. **pass@k.** Given $c$, the ratio $\binom{n-c}{k}/\binom{n}{k}$ is the chance that a random $k$-subset has no correct sample. Averaged over $c\sim\text{Bin}(n,p)$, it's the chance that $k$ fixed i.i.d. samples all fail, $(1-p)^k$, so the estimator's mean is $1-(1-p)^k$. The plug-in is biased low because $(1-x)^k$ is convex (Jensen).
4. **$T^2$ and high $T$.** The soft-target gradient is $(q-p)/T$, and $q-p$ itself shrinks like $1/T$, so the gradient scales as $1/T^2$. Multiplying by $T^2$ keeps the soft/hard balance fixed as you change $T$. At high $T$ the gradient tends to $(z-v)/(NT^2)$, so distillation becomes logit matching.
5. **Contamination.** An example counts as contaminated if at least $\mathcal T_D$ of its tokens lie inside 8-grams that occur in the pretraining corpus. $\mathcal T_D$ is chosen per dataset to maximize the estimated performance gain, acc(all) − acc(clean). For HumanEval, MBPP and MMLU, 8-gram overlap marks almost everything, so no clean split is left to compare against.
6. **Formatting tokens in DPO.** They appear in both responses. DPO pushes the chosen token up and the rejected token down with equal force ($\mp\beta\sigma(-m)$), so the same prediction gets contradictory updates, which shows up as tail repetition and abrupt termination. Masking them from both sums removes the conflict, and the NLL term keeps the format learned.

</details>

## System design outline

<a id="system-design-outline"></a>
<details><summary>Model answer: a distilled domain chat assistant</summary>

**Prompt.** Turn an open 1B base model into a support-chat assistant for one product, distilled from a large teacher model, on a $5,000 compute budget. Show it's better than the base model and not just memorizing the test set.

- **Requirements.** Answer product questions correctly, refuse out-of-scope requests, cite the docs, stay under 300 ms to the first token on one GPU, and support tool use (an order-lookup API).
- **Data.**
  - Gather product docs and past tickets, with PII scrubbed.
  - Have the teacher write about 50K synthetic Q&A pairs, then dedup them (MinHash) and filter by a quality score.
  - Hold out a test set written by people *before* any synthetic generation, and run the 8-gram contamination scan of the test set against all training data.
- **Model.** Use the 1B base, with a chat template and special tokens like nanochat's. Mask the loss to assistant tokens only, and mask the tool output.
- **Training.**
  - SFT on the teacher's answers (sequence-level distillation), keeping a little general chat data so general skills don't collapse.
  - Then on-policy distillation with the teacher's per-token log-probs, using the reverse-KL advantage.
  - Optionally DPO on preference pairs, with the formatting tokens masked and an NLL anchor.
  - Average the checkpoints.
- **Evaluation.**
  - Run task accuracy on the held-out set with standard errors, and a judge-model win rate against the base model and the teacher (with position swapping).
  - Check tool-call validity, refusal precision and recall, the contamination ratio with EPG, and a regression suite of known failures. Read 50 samples by hand.
- **Serving.** Quantize to 8 bits and use a KV cache. Run tool calls through an engine state machine with forced outputs. Add a safety filter and logging.
- **Cost.** Teacher generation dominates, about 50K samples × 1K tokens. One SFT epoch at 1B costs well under 1% of the budget. Plan for about 20% of the budget on evaluation.
- **Risks.**
  - The teacher hallucinates, and distillation copies it. Mitigate by grounding the teacher in the docs.
  - Test leakage through synthetic data. Mitigate with the contamination scan.
  - A capacity gap between teacher and student. Mitigate with an intermediate teacher.
  - Overfitting to the template, and PII.

</details>
