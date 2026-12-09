# 📝 Exam 3 · Post-training (Weeks 13–17)

> **Phase 4: Post-training** · 3 hours · closed notes · Part A written (100 points) + Part B coding (100 points) · pass mark **80% on each part** · taken on the Sunday of [Week 17](../../weeks/w17/README.md)

This exam checks that you can take a pretrained model all the way to a useful assistant, and reason about every step. It covers supervised fine-tuning, chat data and LoRA (Week 13), the foundations of RL (Week 14), reward models, PPO for language models and DPO (Week 15), RL with verifiable rewards and the GRPO family (Week 16), and the full pipeline with its evaluation and distillation (Week 17). It is meant to be as hard as a final in a top graduate program, and fair. Every question uses only ideas from the five weeks' notes and exercises, and every coding problem gives its full specification in its docstring.

## Instructions

- **Time.** 3 hours in one sitting, with a timer running. The guide is **95 minutes** for Part A and **85 minutes** for Part B. You may do the parts in either order and move time between them, but stop at 3:00.
- **Closed notes.** You may not use notes, books, the web, course files, your own weekly code or AI assistants. The only course files allowed are this file and `exams/e3/exam.py`.
  - Part A: pen, paper and a basic scientific calculator (not programmable or graphing, and no computer).
  - Part B: an editor, a terminal and Python. You may use Python's `help()` on library functions.
- **Show your work in Part A.** Each question gives its points and a time guide. A bare final number earns at most half the points. The rubric rewards the derivation, the setup and the reasoning, and gives partial credit for each step.
- **Part B is graded by tests.** Run `python exams/e3/test_exam.py` as often as you like; it prints your weighted score. Don't open `test_exam.py` (it contains reference implementations) or anything under `solutions/`.
- **Passing.** You pass when you score **at least 80/100 on Part A and at least 80/100 on Part B**. The parts are graded separately: a strong Part A doesn't make up for a weak Part B, or the other way round.
- **Grading.** After the timer stops, grade Part A strictly with the rubric in [`solutions/exams/e3/answers.md`](../../solutions/exams/e3/answers.md). Better still, swap with a study partner. Grade Part B with `python exams/e3/test_exam.py`. Then read [After the exam](#after-the-exam-grading-and-the-review-week).

---

## Part A · Written (100 points, 95 minutes)

| Question | Topic | Weeks | Points | Minutes |
|---|---|---|---|---|
| A1 | Chat data and the SFT loss | 13, 17 | 8 | 7 |
| A2 | LoRA and QLoRA | 13 | 9 | 8 |
| A3 | Policy gradients and baselines | 14 | 8 | 7 |
| A4 | Credit assignment over tokens | 14, 15, 16 | 8 | 8 |
| A5 | Reward models and Bradley–Terry | 15 | 7 | 6 |
| A6 | The KL-optimal policy and DPO | 15, 17 | 10 | 9 |
| A7 | KL penalties: estimators and their gradients | 14, 15, 16 | 8 | 8 |
| A8 | GRPO and its fixes | 16 | 10 | 9 |
| A9 | Evaluating post-trained models | 13, 16, 17 | 8 | 8 |
| A10 | Distillation and imitation | 14, 17 | 9 | 8 |
| A11 | Debugging by reading | 15, 16, 17 | 8 | 8 |
| A12 | Design trade-offs | 13–17 | 7 | 9 |
| | **Total** | | **100** | **95** |

### A1 · Chat data and the SFT loss (8 points, 7 min)

**(a)** (3 points) nanochat renders a conversation with one calculator call as these 22 tokens. Here `u`, `a`, `c` and `o` are ordinary text tokens.

```
 0 <|bos|>        1 <|user_start|>   2 u1               3 u2              4 <|user_end|>     5 <|assistant_start|>
 6 a1             7 <|python_start|> 8 c1               9 c2             10 <|python_end|>  11 <|output_start|>
12 o1            13 <|output_end|>  14 a2              15 <|assistant_end|>
16 <|user_start|> 17 u3            18 <|user_end|>     19 <|assistant_start|> 20 a3         21 <|assistant_end|>
```

Give the loss-mask bit of every token, with a one-line reason for each kind of token. Training uses `inputs = ids[:-1]` and `targets = ids[1:]`. List the targets that are trained with the correct target mask `mask[1:]`, and the targets that are trained when a bug uses `mask[:-1]`. Name the two behaviors the bug teaches.

**(b)** (3 points) One optimizer step sees 4 micro-batches with trained-token counts $n = (5, 40, 120, 35)$. The script averages the loss over the trained tokens of each micro-batch, then averages the 4 results (Tülu 3 eq. 2).
- (i) Compared with the token mean over the whole step (eq. 1), how much weight does one trained token get in micro-batch 1? In micro-batch 3?
- (ii) Give the fix as one line of code.
- (iii) Under DDP with 8 ranks, each accumulating 4 micro-batches, what else must the fix do?

**(c)** (2 points) Two conversations of 3 and 4 tokens are packed into one row of 7, with position ids $(0, 1, 2, 0, 1, 2, 3)$.
- (i) How many (query, key) pairs may attend under the correct mask? How many under a plain causal mask over the row?
- (ii) Beyond the usual assistant-only mask, which label must be set to $-100$? What would the model learn without it?
- (iii) True or false, with a reason: for a RoPE model with a correct block-diagonal mask, failing to restart the position ids changes the attention outputs.

### A2 · LoRA and QLoRA (9 points, 8 min)

**(a)** (3 points) A LoRA layer computes $Y = XW_0^\top + s\,XA^\top B^\top$, where:
- $s = \alpha/r$, $X \in \mathbb R^{N\times k}$, $A \in \mathbb R^{r\times k}$ and $B \in \mathbb R^{d\times r}$;
- $G = \partial L/\partial Y$.

Derive $\partial L/\partial A$ and $\partial L/\partial B$. With the standard initialization ($B = 0$, $A$ random), show that the first SGD step (learning rate $\eta$) changes only $B$, and that the weight changes by $\Delta W_1 = -\eta s^2 (G^\top X)(A^\top A)$. Would starting instead from $A = 0$ and $B$ random also be valid? Give the first weight change in that case, and say how the two differ geometrically.

**(b)** (4 points) Take a Llama-3-8B-style model with 8.03B parameters in total:
- hidden size 4,096 and 32 layers;
- grouped-query attention with 32 query heads and 8 key/value heads, each of size 128;
- a SwiGLU MLP of width 14,336;
- a vocabulary of 128,256, with untied input embedding and LM head.

Answer three questions:
- (i) Count the LoRA parameters at $r = 16$ on all seven projections (q, k, v, o, gate, up, down). Give the count per layer, the total, and the share of the model.
- (ii) Estimate the GPU memory for weights, gradients and AdamW state in mixed precision. Do it for full fine-tuning, and for LoRA on a bf16 frozen base. Ignore activations.
- (iii) Repeat (ii) for QLoRA. The linear layers of the 32 blocks are stored in NF4 at 4.127 bits per weight, and everything else stays in bf16. The adapter is as in (ii).

**(c)** (2 points) The NF4 setup uses block size 64, with the absmax constants double-quantized to 8 bits in blocks of 256, plus one fp32 constant per second-level block.
- Show that this costs 4.127 bits per parameter.
- What is the cost at block size 128 with the same double quantization? And at block size 128 without double quantization?
- Why are the 16 levels quantiles of a normal distribution rather than evenly spaced? Why must one level be exactly 0?

### A3 · Policy gradients and baselines (8 points, 7 min)

**(a)** (3 points) Prove that $\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}[\nabla_\theta\log\pi_\theta(a\mid s)\,b(s)] = 0$ for any function $b(s)$. Then show that an action-dependent "baseline" $b(s, a)$ biases the reward-to-go estimator in general. Write the bias term. What is the expected estimate if you use $b(s, a) = Q^\pi(s, a)$?

**(b)** (4 points) A two-armed bandit has logits $(\theta_0, \theta_1)$ and $\pi = \mathrm{softmax}(\theta)$. Currently $\pi = (0.8, 0.2)$, and the rewards are $R = (1, 3)$. You draw one sample $a \sim \pi$ and estimate the gradient for $\theta_0$ with $\hat g = \frac{\partial\log\pi(a)}{\partial\theta_0}\,(R(a) - b)$.
- (i) Compute $\partial J/\partial\theta_0$ exactly.
- (ii) Compute $\mathrm{Var}[\hat g]$ for $b = 0$ and for $b = \mathbb E_\pi[R]$.
- (iii) The variance-optimal constant is $b^* = \mathbb E[g^2R]/\mathbb E[g^2]$. Show that for every two-armed softmax bandit $b^* = \pi_1R_0 + \pi_0R_1$, and that $\mathrm{Var}[\hat g] = 0$ at $b^*$. Compute $b^*$ here.

**(c)** (1 point) With three arms, can a constant baseline make $\mathrm{Var}[\hat g] = 0$ for $\theta_0$? When?

### A4 · Credit assignment over tokens (8 points, 8 min)

**(a)** (4 points) RLHF-PPO on a 4-token response uses:
- $\beta = 0.05$, and per-token log-ratios $\log\pi_\theta - \log\pi_{\text{ref}} = (0.4, -0.2, 0.1, 0.6)$;
- a reward-model score of 2.0 on the last token (EOS);
- values $V = (1.2, 1.5, 1.4, 1.8)$, $\gamma = 1$ and $\lambda = 0.9$.

Compute the per-token rewards, the TD errors, the GAE advantages and the value targets. Which token gets the most credit? Why don't all tokens get the same credit, when the score arrives only at the end?

**(b)** (2 points) A response hits the 20,480-token generation cap with no EOS. In Week 14's sense, is that a termination or a truncation? Should GAE bootstrap at its last token? DAPO's soft overlong punishment uses $L_{\max} = 20{,}480$ and $L_{\text{cache}} = 4{,}096$. Compute $R_{\text{length}}$ for $|y| = 18{,}000$ and for $|y| = 16{,}000$.

**(c)** (2 points) Take a 2,000-token response with $\gamma = 1$.
- With a fixed $\lambda = 0.95$, what weight does the terminal score get in the first token's advantage?
- With BPCO's length-adaptive $\lambda(L) = 1 - 1/(\alpha L)$ and $\alpha = 1$, what is that weight, approximately?
- What does GRPO do instead, and what does it give up?

### A5 · Reward models and Bradley–Terry (7 points, 6 min)

**(a)** (2 points) Take one comparison with $r_w = 0.3$ and $r_l = 1.1$. Compute the Bradley–Terry loss and $\partial\mathcal L/\partial r_w$. Prove that adding a constant $c(x)$ to every reward for a prompt leaves the loss unchanged. What does InstructGPT do about this before RL?

**(b)** (3 points) A prompt has three responses A, B and C. Labelers compared A with B four times, and A won 3. They compared B with C four times, and B won 3. Nobody compared A with C.
- Find the maximum-likelihood rewards, with $r_C = 0$, and the predicted $P(A \succ C)$.
- Why can you solve each pair separately here?
- What happens to the MLE if A had won all four comparisons with B? Name two fixes.

**(c)** (2 points) InstructGPT ranks $K = 9$ responses per prompt.
- How many comparisons does one ranking give, and how many of them include a given response?
- Why does InstructGPT put all of a prompt's comparisons into a single batch element instead of shuffling the pairs?
- How many reward-model forward passes does one prompt need that way, and how many with shuffled pairs?

### A6 · The KL-optimal policy and DPO (10 points, 9 min)

**(a)** (3 points) For a fixed prompt, show that

$$J(\pi) = \mathbb E_{y\sim\pi}[r(y)] - \beta\,\mathrm{KL}(\pi\,\|\,\pi_{\text{ref}}) = -\beta\,\mathrm{KL}(\pi\,\|\,\pi^*) + \beta\log Z, \qquad \pi^*(y) = \frac{\pi_{\text{ref}}(y)\,e^{r(y)/\beta}}{Z}.$$

Conclude what the maximizer is and what value $J$ takes there.

**(b)** (2 points) Take three responses with $\pi_{\text{ref}} = (0.5, 0.3, 0.2)$, $r = (0, 1, 2)$ and $\beta = 0.5$. Compute $\pi^*$, $\beta\log Z$, $\mathbb E_{\pi^*}[r]$ and $\mathrm{KL}(\pi^*\|\pi_{\text{ref}})$, and check (a).

**(c)** (3 points) Derive the DPO loss from (a) and the Bradley–Terry model, showing where $Z(x)$ cancels.
- Why would the cancellation fail if $y_w$ and $y_l$ answered different prompts?
- Write the DPO gradient and interpret its weight.
- Use the gradient to explain why Llama 3 masks formatting tokens (role headers, end-of-turn) out of both responses' log-probabilities.

**(d)** (2 points) With hard labels, DPO drives the margin $h = \log\frac{\pi(y_w)}{\pi_{\text{ref}}(y_w)} - \log\frac{\pi(y_l)}{\pi_{\text{ref}}(y_l)}$ to infinity. Derive the finite optimum of conservative DPO (each label flipped with probability $\varepsilon$), and of IPO (loss $(h - \frac{1}{2\beta})^2$). Evaluate both for $\varepsilon = 0.1$ and $\beta = 0.1$.

### A7 · KL penalties: estimators and their gradients (8 points, 8 min)

Tokens are sampled from $\pi_\theta$, and $\rho = \pi_{\text{ref}}(x)/\pi_\theta(x)$. The three estimators are $k_1 = -\log\rho$, $k_2 = \frac12(\log\rho)^2$ and $k_3 = \rho - 1 - \log\rho$.

**(a)** (2 points) A sampled token has $\pi_\theta(x) = 0.2$ and $\pi_{\text{ref}}(x) = 0.5$. Compute $k_1$, $k_2$ and $k_3$. Prove that $k_3$ is unbiased for $\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})$, and that every sample of it is $\ge 0$.

**(b)** (4 points) GRPO puts $-\beta k_3$ into the objective and differentiates it with respect to $\theta$. The sampled tokens are held fixed within the minibatch. Show that:
- $\mathbb E_{x\sim\pi_\theta}[\nabla_\theta k_1] = 0$;
- $\mathbb E[\nabla_\theta k_2] = \nabla_\theta\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})$;
- $\mathbb E[\nabla_\theta k_3] = \nabla_\theta\mathrm{KL}(\pi_{\text{ref}}\|\pi_\theta)$.

Which divergence does GRPO's penalty actually push down, and which one does its logged value estimate? Give $\partial k_3/\partial\log\pi_\theta(x)$.

**(c)** (2 points) InstructGPT instead puts $-\beta k_1$ into the per-token *reward*. There it is a constant, multiplied by the score function. For a single token (a one-step problem, no baseline), show that the expected update direction is $-\beta\nabla_\theta\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})$. Name the Week 17 method whose gradient has exactly this form.

### A8 · GRPO and its fixes (10 points, 9 min)

**(a)** (2 points) A group of $G = 8$ responses gets rewards $(1, 0, 0, 1, 0, 0, 0, 0)$. Compute three sets of advantages:
- GRPO's $(r - \text{mean})/\text{std}$, with torch's default (unbiased) std;
- RLOO's leave-one-out advantages;
- Dr. GRPO's $r - \text{mean}$.

**(b)** (3 points) Take one prompt and a one-parameter policy that is correct with probability $p = \sigma(\theta)$. The reward is $r = y \in \{0, 1\}$. Draw $G$ i.i.d. answers, and estimate the gradient with $\hat g = \frac1G\sum_i A_i\,(y_i - p)$.
- Show that $A_i = r_i - \bar r$ (the group mean, with no std) gives $\mathbb E[\hat g] = \frac{G-1}{G}\,p(1 - p)$, while the true gradient is $p(1 - p)$.
- Show that RLOO is unbiased.
- Is a bias that is the same factor for every prompt harmful?

**(c)** (2 points) For binary rewards, the population std of a group is $\sqrt{\hat p(1 - \hat p)}$. Compute the total absolute advantage $\sum_i|A_i|$ for a group with 4 of 8 correct and a group with 1 of 8 correct, with and without the std division. Which prompts does std normalization favor?

**(d)** (3 points)
- (i) GRPO averages each response's token losses over its own length $|o_i|$, then over the group. Take two wrong responses with $A = -1$, of 100 and 1,000 tokens. Give the gradient weight on each token's log-probability, and explain the length drift Dr. GRPO describes. What do DAPO and Dr. GRPO do instead?
- (ii) DAPO drops groups whose responses are all right or all wrong. For a prompt solved with probability $p = 0.9$ and $G = 8$, what fraction of its groups is dropped? Why does dropping them cause no bias, yet still cost something?
- (iii) With $\varepsilon = 0.2$, how high can a token with $\pi_{\text{old}} = 0.01$ rise in one update before the clip stops it? A token with $\pi_{\text{old}} = 0.9$? What changes with DAPO's $\varepsilon_{\text{high}} = 0.28$, and what does the asymmetry do to entropy?

### A9 · Evaluating post-trained models (8 points, 8 min)

**(a)** (2 points) Model A's tokenizer averages 4.2 bytes per token, and its validation loss is 2.10 nats per token. Model B's averages 3.6 bytes per token, with a loss of 1.85 nats per token. Derive the conversion to bits per byte, and decide which model is better.

**(b)** (3 points) You draw $n = 10$ samples for a problem, and $c = 3$ are correct.
- Compute the unbiased estimate of pass@4, and the plug-in $1 - (1 - c/n)^4$.
- Prove that the plug-in is biased low.

**(c)** (1 point) A base model solves two problems with probabilities $(0.5, 0.01)$ per sample. After RL, the probabilities are $(0.95, 0)$. Compute the mean pass@1 and the mean pass@64 for both models, and interpret the result.

**(d)** (2 points) On IFEval's 541 prompts, the base model passes 162. After SFT, 48 prompts flip to pass and 20 flip to fail.
- Give the gain and its paired 95% interval (normal approximation).
- Give the interval you would get if you wrongly treated the two accuracies as independent.
- Is the gain significant?

### A10 · Distillation and imitation (9 points, 8 min)

**(a)** (3 points) The student has logits $z$, the teacher $v$, the temperature is $T$, $q = \mathrm{softmax}(z/T)$, $p = \mathrm{softmax}(v/T)$ and $C = -\sum_i p_i\log q_i$. Derive Hinton's eq. 2, $\partial C/\partial z_i = (q_i - p_i)/T$. Then derive its high-temperature limit for zero-mean logits (eq. 4). Why is the soft loss multiplied by $T^2$?

**(b)** (2 points) The teacher's logits are $v = (2, 0)$ and the student's $z = (0, 0)$. At $T = 1$ and at $T = 4$, compute $p$, $q$ and the gradient of $T^2C$ with respect to $z$. Compare the $T = 4$ gradient with the eq. 4 prediction.

**(c)** (2 points) A teacher puts $p = (0.49, 0.02, 0.49)$ on three tokens. Compare two candidate students, $q_A = (0.90, 0.05, 0.05)$ and $q_B = (\frac13, \frac13, \frac13)$. Compute $\mathrm{KL}(p\|q)$ and $\mathrm{KL}(q\|p)$ for both. Which student does forward KL prefer, and which does reverse KL prefer? Why?

**(d)** (2 points) A learner makes a mistake with probability $\varepsilon = 0.001$ per step on the expert's states, over a horizon of $T = 200$.
- Give behavior cloning's worst-case bound from the notes, $\varepsilon T + \varepsilon T(T + 1)$, and DAgger's leading term $u T\varepsilon$ with $u = 1$.
- Map off-policy (token-level) distillation, sequence-level distillation (SFT on teacher samples) and on-policy distillation onto BC and DAgger.
- Why did on-policy distillation reach a higher score than RL for about a tenth of the compute in the Qwen3 comparison?

### A11 · Debugging by reading (8 points, 8 min)

This GRPO training step runs without an error. Both `policy` and `ref` are copies of an SFT model, and the policy has dropout 0.1. `answer[p]` is the ground-truth number for prompt `p`, as a string. The step has exactly **four bugs** that change what it learns. For each one, give the line(s), the symptom you would see and a one-line fix. (2 points each.)

```
 1  policy.train(); ref.eval()
 2  for step in range(STEPS):
 3      prompts = sample_prompts(P)                                        # P math problems
 4      batch = [p for p in prompts for _ in range(G)]                      # each prompt G times, consecutive
 5      with torch.no_grad():
 6          out = policy.generate(batch, do_sample=True, max_new_tokens=1024)
 7      ids, attn, resp = out.ids, out.attention_mask, out.response_mask    # (B, T); resp is 1 on generated tokens, EOS included
 8      r = torch.tensor([float(answer[p] in text) for p, text in zip(batch, out.texts)])
 9      rg = r.view(P, G)
10      adv = ((rg - rg.mean(1, keepdim=True)) / (rg.std(1, keepdim=True) + 1e-6)).view(-1, 1)
11      def token_logp(model):
12          logits = model(ids, attention_mask=attn).logits[:, :-1].float()
13          return torch.log_softmax(logits, -1).gather(-1, ids[:, 1:, None]).squeeze(-1)
14      with torch.no_grad():
15          old_logp, ref_logp = token_logp(policy), token_logp(ref)
16      m = resp[:, :-1].float()
17      for epoch in range(2):
18          logp = token_logp(policy)
19          ratio = torch.exp(logp - old_logp)
20          surr = torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
21          kl = torch.exp(ref_logp - logp) - (ref_logp - logp) - 1
22          loss = -((surr + 0.04 * kl) * m).sum() / m.sum()
23          opt.zero_grad(); loss.backward(); opt.step()
```

### A12 · Design trade-offs (7 points, 9 min)

Answer each part in a few sentences, with numbers where they decide the question.

**(a)** (3 points) You pretrain a 560M-parameter model on 11.2B tokens (20 tokens per parameter) on one 8×H100 node, rented at \$36.72 per node-hour. Each GPU peaks at 989 TFLOP/s dense BF16, and the run reaches 45% MFU.
- Estimate the training FLOPs ($6ND$), the wall-clock hours and the cost.
- What does the run cost at 30% MFU?
- What does $6ND$ leave out, and when does that matter?

**(b)** (2 points) You score 200 GSM8K-style test examples. You group them by their 8-gram contamination ratio against your SFT mix:

| Ratio | Examples | Correct |
|---|---|---|
| < 0.2 | 120 | 72 |
| 0.2 to < 0.6 | 50 | 32 |
| ≥ 0.6 | 30 | 27 |

Compute the estimated performance gain at thresholds 0.2 and 0.6. Which threshold does Llama 3's procedure pick, and what would you report?

**(c)** (2 points) You have a 7B SFT model, 60k human preference pairs on chat, and 20k math problems with checkable answers. You want better math without losing chat quality. For each data source, choose between PPO with a learned reward model, DPO and GRPO. Justify the choice by memory (the models held), on- or off-policy data, and the reward signal. Give one sentence on the main risk of each choice.

---

## Part B · Coding (100 points, 85 minutes)

Open [`exams/e3/exam.py`](exam.py). It has five stubs that raise `NotImplementedError`. Each docstring is the complete specification: shapes, dtypes, equations, edge cases and constraints. Write your code in that file; private helper functions are fine.

| Problem | Function | Weeks | Points | Minutes (guide) |
|---|---|---|---|---|
| B1 | `agentic_gae`: GAE over the policy's own tokens in tool-using rollouts | 14, 15, 17 | 16 | 12 |
| B2 | `soft_optimal_policy`: the KL-optimal policy token by token, by soft Bellman backups | 14, 15 | 18 | 14 |
| B3 | `best_of_n_policy`: the exact best-of-n distribution, its reward and its KL | 15, 16, 17 | 20 | 17 |
| B4 | `lora_dpo_grads`: DPO (and Llama 3's NLL term) through a LoRA adapter, with the gradient by hand | 13, 15, 17 | 22 | 19 |
| B5 | `passk_advantages`: unbiased policy-gradient weights for pass@k, with a leave-one-out baseline | 14, 16, 17 | 24 | 23 |
| | **Total** | | **100** | **85** |

- **Grade yourself** with `python exams/e3/test_exam.py`. A problem scores its points times the share of its tests that pass, and the script prints the total. `python -m pytest exams/e3 -q -k b4` runs one problem's tests.
- **Allowed:** NumPy, SciPy and PyTorch, as imported at the top of `exam.py`, and Python's `help()`.
- **Not allowed:** notes, your weekly code, the web, AI assistants, and opening `test_exam.py` or `solutions/`.
- **Constraints count.** Tests can't measure some docstring constraints, for example "no torch.autograd" in B4 or "never enumerate subsets" in B5. When you grade yourself, read your code against them. [The answer key](../../solutions/exams/e3/answers.md#part-b-constraint-checks) lists them, and each broken one costs half that problem's points.
- **Strategy:** read all five docstrings first (5 minutes), then do the problems in order of confidence. A clean, correct solution to four problems beats five half-done ones. Test edge cases yourself in a scratch cell before you rerun the grader.

---

## After the exam: grading and the review week

1. **Grade.** Grade Part A strictly against the rubric. Grade Part B with `python exams/e3/test_exam.py`, then apply the constraint checks. Write both scores in your journal.
2. **Pass (≥ 80 on both parts):** go on to [Week 18](../../weeks/w18/README.md). The following evening, still redo without notes every question where you lost more than a third of its points.
3. **Fail (< 80 on either part):** take a **review week** before Week 18, built from the questions you missed. Repeat it until you pass:
   - **List the misses:** every Part A question where you scored under 70% of its points, and every Part B problem under 80%.
   - **Map them to the weeks** with the table below. That gives you the notes sections to re-read and the exercises to redo.
   - **Budget the week like any other (about 40 h):**
     - about 50% re-learning: read the sections with a pen and rerun every code block;
     - 30% redoing the listed exercises and debug drills from blank stubs (`git stash` your old solutions first);
     - 20% for that week's ✅ gate questions out loud, a one-page derivation sheet per missed topic, and the retake.
   - **Retake at the end of the week, under exam conditions.**
     - Part A: answer the failed questions using the **retake variants** in [`answers.md`](../../solutions/exams/e3/answers.md#retake-variants). They have new numbers; don't read the worked answers first.
     - Part B: save your attempt elsewhere, then restore the blank file with `git checkout -- exams/e3/exam.py`. Redo the failed problems from scratch, each within its time guide.

| Item | Weeks | Notes sections to re-read | Exercises and drills to redo |
|---|---|---|---|
| A1 | 13, 17 | W13 §3, §4, §8; W17 §3 | W13 Ex 3 `tokenize_chat`, Ex 4 `sft_loss`, Ex 8 packing, D1 `debug_grad_accum`; W17 Ex 1 `render_chat`, D1 `debug_sft_mask` |
| A2 | 13 | W13 §5, §6 | W13 Ex 2 `lora_param_count`, Ex 5 `LoRALinear`, Ex 7 NF4 |
| A3 | 14 | W14 §3, §5 | W14 Ex 2, Ex 9 `exact_policy_gradient`; D1 `debug_gaussian_pg` |
| A4 | 14, 15, 16 | W14 §6, §9; W15 §4, §5.1; W16 §5.4 | W14 Ex 5 `gae`, Ex 10; W15 Ex 4 `shaped_rewards`, Ex 6 `token_gae`; W16 Ex 7 `dapo_shape_batch` |
| A5 | 15 | W15 §2, §7 | W15 Ex 1 `bradley_terry_loss`; D1 `debug_reward_model` |
| A6 | 15, 17 | W15 §6.1–§6.4; W17 §8 | W15 Ex 8 `dpo_loss`, Ex 9, Ex 10 `dpo_fit_bandit`; W17 Ex 9 `llama3_dpo_loss` |
| A7 | 14, 15, 16 | W14 §7 (KL estimators); W15 §4; W16 §4; W17 §7.2 | W14 Ex 3, W15 Ex 3, W16 Ex 5 `kl_estimators`; W16 D2 `debug_kl_penalty`; W17 Ex 8 |
| A8 | 16 | W14 §9 (critic-free methods); W16 §2, §3, §5 | W16 Ex 3 `rloo_advantages`, Ex 4 `estimator_moments`, Ex 6 `dapo_token_loss`, Ex 7; D1 `debug_group_order` |
| A9 | 13, 16, 17 | W13 §9; W16 §6; W17 §2.1, §4.1, §4.3 | W13 build `evaluate.py` (paired bootstrap); W16 Ex 2, W17 Ex 4 `pass_at_k`; W17 Ex 2 `bits_per_byte` |
| A10 | 14, 17 | W14 §1; W17 §7.1, §7.2 | W14 Ex 8 `dagger`; W17 Ex 7 `kd_loss`, Ex 8 `on_policy_distill_loss`, D2 `debug_distill` |
| A11 | 15, 16, 17 | W15 §5.4, §8; W16 §1, §8; W17 §3, §9 | W15 D2 `debug_ppo_update`; W16 Ex 1 `gsm8k_reward`, D2; W17 D1 |
| A12 | 13–17 | W17 §1, §6; W15 §1; W16 §9 | W17 Ex 5–6 (contamination and EPG); W13 Ex 6 `ngram_overlap` |
| B1 | 14, 15, 17 | W14 §6; W15 §5.1, §8 (masking); W17 §3, §5 | W14 Ex 5, W15 Ex 6 `token_gae`; W17 Ex 10 `generate_with_calculator` |
| B2 | 14, 15 | W14 §4; W15 §6.1–§6.3 | W14 Ex 4 `policy_evaluation`; W15 Ex 9 `kl_optimal_policy`, Ex 10 |
| B3 | 15, 16, 17 | W15 §4, §7; W16 §6; W17 §4.3, §8 | W15 Ex 9; W16 Ex 2, W17 Ex 4 `pass_at_k` |
| B4 | 13, 15, 17 | W13 §5; W15 §6.2; W17 §8 | W13 Ex 5 `LoRALinear`; W15 Ex 8 `dpo_loss`; W17 Ex 9 `llama3_dpo_loss` |
| B5 | 14, 16, 17 | W14 §5; W16 §2.2, §6; W17 §4.3 | W16 Ex 2–4 (`pass_at_k`, `rloo_advantages`, `estimator_moments`); W17 Ex 4 |
