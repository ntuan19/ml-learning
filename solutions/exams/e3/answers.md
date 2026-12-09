# Exam 3 · Answer key and grading rubric

This file has worked answers for [Part A](../../../exams/e3/exam.md#part-a--written-100-points-95-minutes), a rubric for each question, the constraint checks for Part B, and retake variants. Every number below was computed and checked in Python (NumPy, SciPy and PyTorch).

**How to grade Part A.**
- Grade each part against its rubric line.
- Give the points for a step when it is present and correct, even if a later step goes wrong.
- Deduct once for an arithmetic slip and carry the wrong value forward; don't penalize it twice.
- A bare final answer without the derivation it asks for earns at most half the points.
- Numeric answers that match the key within rounding are correct.
- Pass: at least 80/100.

| Q | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 | A11 | A12 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Points | 8 | 9 | 8 | 8 | 7 | 10 | 8 | 10 | 8 | 9 | 8 | 7 | 100 |

---

## A1 · Chat data and the SFT loss (8)

**(a)** The mask bits, by kind of token:

| Tokens | Bit | Reason |
|---|---|---|
| 0 `<|bos|>`; 1–4 and 16–18, the user turns | 0 | You don't want the model to write the user's messages. |
| 5 and 19, `<|assistant_start|>` | 0 | The engine appends it at inference, so it is never predicted. |
| 6 `a1`, 14 `a2`, 20 `a3` | 1 | The assistant's content. |
| 7–10, `<|python_start|> c1 c2 <|python_end|>` | 1 | Deciding to call the tool, and what to type, is the skill. |
| 11–13, `<|output_start|> o1 <|output_end|>` | 0 | Python writes these at test time. Training on them teaches the model to invent results. |
| 15 and 21, `<|assistant_end|>` | 1 | The model must learn to stop. |

Target $t$ is token $t + 1$, so its bit is `mask[t + 1]`, which is `mask[1:]`.
- **Correct (9 targets):** `a1`, `<|python_start|>`, `c1`, `c2`, `<|python_end|>`, `a2`, `<|assistant_end|>`, `a3`, `<|assistant_end|>`.
- **With `mask[:-1]` (8 targets):** `<|python_start|>`, `c1`, `c2`, `<|python_end|>`, `<|output_start|>`, `<|assistant_end|>`, `<|user_start|>`, `<|assistant_end|>`.

The bug loses `a1`, `a2` and `a3`: the first token after `<|assistant_start|>` or after a tool output. It gains `<|output_start|>` (token 11) and `<|user_start|>` (token 16). It teaches two behaviors:
1. The model is never trained on the first word of an answer, so it opens with an odd first word.
2. The model learns to open the user's next turn right after `<|assistant_end|>`. If you sample past the end, it writes `<|user_start|>`. It also learns to emit `<|output_start|>` itself, a token only the engine should write.

*Rubric (3):* 1 for the mask bits with reasons (−0.5 per wrong kind of token); 1 for both target lists; 1 for the two behaviors (0.5 each; accept any two of: the untrained first answer word, opening `<|user_start|>` after `<|assistant_end|>`, emitting `<|output_start|>` itself).

**(b)**
- (i) $N = 5 + 40 + 120 + 35 = 200$, so under eq. 1 every trained token has weight $1/200$. Under eq. 2 a token in micro-batch $b$ has weight $1/(Kn_b)$:
  - micro-batch 1: $1/(4\cdot5) = 1/20$, which is **10×** too much;
  - micro-batch 3: $1/(4\cdot120) = 1/480$, which is **5/12 ≈ 0.42×**.
- (ii) Count the step's trained tokens before the first backward. Then each micro-batch backpropagates `(per_token_loss * mask).sum() / n_step_tokens`. A sum loss with a rescaled learning rate is also accepted.
- (iii) DDP averages gradients over the ranks, so the denominator must be the **global** count. All-reduce the token count over the 8 ranks, divide each rank's summed loss by it, and multiply by the world size (8) to undo DDP's averaging. This is TRL's `average_tokens_across_devices`.

*Rubric (3):* 1 for the two weights (0.5 each); 1 for the fix; 1 for DDP (0.5 for the all-reduce, 0.5 for the world-size factor).

**(c)**
- (i) Under the correct block-diagonal causal mask: $3\cdot4/2 + 4\cdot5/2 = 6 + 10 = 16$ pairs. Under a plain causal mask over the row: $7\cdot8/2 = 28$.
- (ii) The label at index 3, the start of the second conversation, where `position_ids == 0`. Without it, the last token of the first conversation is trained to predict the first token of the second. That is a cross-document prediction with no counterpart in unpacked training.
- (iii) **False.** With RoPE, the score $q_m^\top k_n$ depends only on $m - n$. Inside one conversation the offsets are the same whether its positions start at 0 or at 3, and the mask removes every pair across conversations. So the outputs are identical up to rounding: the difference is $10^{-15}$ in float64. You still restart the ids for two reasons:
  - Libraries derive the document boundaries from `position_ids == 0`: both the label mask and FlashAttention's `cu_seq_lens`.
  - Models with absolute position embeddings would change.

*Rubric (2):* 0.5 for (i); 0.75 for (ii); 0.75 for (iii) (0.5 for "false" with the relative-position reason, 0.25 for why you still restart).

## A2 · LoRA and QLoRA (9)

**(a)** Write $W = W_0 + sBA$, so that $Y = XW^\top$ and $\partial L/\partial W = G^\top X$, a $d\times k$ matrix. By the chain rule through the product $BA$:

$$\frac{\partial L}{\partial B} = s\,G^\top X A^\top \in \mathbb R^{d\times r}, \qquad \frac{\partial L}{\partial A} = s\,B^\top G^\top X \in \mathbb R^{r\times k}.$$

**Standard initialization.** With $B = 0$, $\partial L/\partial A = 0$, so only $B$ moves: $B_1 = -\eta s\,G^\top XA^\top$. Then

$$\Delta W_1 = sB_1A = -\eta s^2\,(G^\top X)(A^\top A).$$

**$A = 0$ and $B$ random.** Now $\partial L/\partial B = 0$ and $A_1 = -\eta s\,B^\top G^\top X$, so $\Delta W_1 = sBA_1 = -\eta s^2\,(BB^\top)(G^\top X)$. This start is just as valid:
- $BA = 0$, so the model starts exactly at the base model.
- One factor has a nonzero gradient, unlike the saddle point you get when both factors are 0.

The two differ in which side of the full gradient $G^\top X$ gets projected:
- The standard start multiplies it on the right by $A^\top A$. The rows of $\Delta W$ lie in the row space of $A$: an $r$-dimensional subspace of *input* directions.
- The alternative multiplies it on the left by $BB^\top$. The columns of $\Delta W$ lie in the column space of $B$: an $r$-dimensional subspace of *output* directions.

*Rubric (3):* 1 for the two gradients; 1 for the standard first step; 1 for the alternative (0.5 for "valid" with the formula, 0.5 for the geometry).

**(b)** (i) One adapter on a $k \to d$ layer has $r(d + k)$ parameters. With $r = 16$:
- q and o, 4,096 ↔ 4,096: $16\cdot8{,}192 = 131{,}072$ each;
- k and v, 4,096 → 1,024: $16\cdot5{,}120 = 81{,}920$ each;
- gate, up and down, 4,096 ↔ 14,336: $16\cdot18{,}432 = 294{,}912$ each.

That gives **1,310,720 per layer** and **41,943,040 in total (41.9M)**, which is **0.52%** of the 8.03B parameters.

(ii) Full fine-tuning keeps 16 bytes per parameter: bf16 weights (2), bf16 gradients (2), an fp32 primary copy (4) and two fp32 Adam moments (8). That is $8.03\times10^9 \times 16 = $ **128.5 GB**.

LoRA needs much less:
- The frozen bf16 base takes $2 \times 8.03\times10^9 = 16.06$ GB.
- The adapter takes $41.9\text{M} \times 16 = 0.67$ GB.

In total that is about **16.7 GB**, 7.7× less, before activations.

(iii) The linear weights of one block are:
- q and o: $16.78$M each;
- k and v: $4.19$M each;
- the MLP: $3 \times 58.72$M.

That is 218.1M per block, or $6.98$B over 32 blocks. In NF4 they take $6.98\times10^9 \times 4.127/8 = 3.60$ GB. The embedding and LM head ($2 \times 525.3$M) and the norms stay in bf16, at $2.10$ GB. With the adapter, QLoRA needs about **6.37 GB**. A third of the frozen memory is the embedding and head, which QLoRA doesn't quantize.

*Rubric (4):* 1.5 for (i) (1 for the per-projection counts, 0.5 for the total and share); 1.5 for (ii) (1 for 16 B per parameter with its breakdown, 0.5 for LoRA); 1 for (iii). Accept 18 B per parameter (fp32 gradients, 144.5 GB) if the breakdown is stated, and carry it through the adapter terms.

**(c)** The bits per parameter:
- Block size 64: $4 + 8/64 + 32/(64\cdot256) = 4 + 0.125 + 0.00195 = 4.127$.
- Block size 128 with double quantization: $4 + 8/128 + 32/(128\cdot256) = 4.0635$.
- Block size 128 without it: $4 + 32/128 = 4.25$.

**Quantiles.** Trained weights are roughly normal. Levels that each cover an equal share of the probability mass use all 16 codes equally often, which is information-theoretically optimal for normal data. They are dense near zero, where most weights are. Evenly spaced levels would spend codes on the rare tails.

**Exact zero.** Zeros, such as padding or zero-initialized entries, must come back as exactly 0. Requiring 16 levels, an exact 0 and both ±1 is what forces the 8-positive, 7-negative asymmetry.

*Rubric (2):* 1 for the numbers (0.5 for deriving 4.127, 0.25 for each of the others); 1 for the two reasons.

## A3 · Policy gradients and baselines (8)

**(a)** For a baseline $b(s)$:

$$\mathbb E_a[\nabla\log\pi(a\mid s)\,b(s)] = b(s)\sum_a\pi\nabla\log\pi = b(s)\sum_a\nabla\pi(a\mid s) = b(s)\,\nabla\sum_a\pi(a\mid s) = b(s)\nabla1 = 0.$$

With $b(s, a)$, the estimator's mean shifts by $-\mathbb E_s\big[\sum_a\nabla\pi(a\mid s)\,b(s, a)\big]$, which is nonzero in general. The extreme case is $b(s, a) = Q^\pi(s, a)$. Since $\mathbb E[G_t\mid s_t, a_t] = Q^\pi(s_t, a_t)$, every term of $\sum_t\nabla\log\pi(a_t\mid s_t)\,(G_t - Q^\pi(s_t, a_t))$ has expectation 0. The estimate is pure noise with mean 0 at every $\theta$, while $\nabla J \neq 0$.

*Rubric (3):* 1.5 for the proof; 1 for the bias term; 0.5 for the $Q$ baseline.

**(b)** The score for $\theta_0$ is $g(0) = 1 - \pi_0 = 0.2$ and $g(1) = -\pi_0 = -0.8$, and $J = 0.8 + 0.6 = 1.4$.
- (i) $\partial J/\partial\theta_0 = \pi_0(R_0 - J) = 0.8\cdot(1 - 1.4) = $ **−0.32**. As a check, $\mathbb E[gR] = 0.8\cdot0.2\cdot1 + 0.2\cdot(-0.8)\cdot3 = -0.32$.
- (ii) $\mathrm{Var}[\hat g] = \mathbb E[g^2(R - b)^2] - 0.32^2$:
  - $b = 0$: $0.8\cdot0.04\cdot1 + 0.2\cdot0.64\cdot9 = 1.184$, so the variance is **1.0816**;
  - $b = \mathbb E[R] = 1.4$: $0.8\cdot0.04\cdot0.16 + 0.2\cdot0.64\cdot2.56 = 0.3328$, so the variance is **0.2304**.
- (iii) With two arms, $g(0) = \pi_1$ and $g(1) = -\pi_0$. Then

  $$b^* = \frac{\mathbb E[g^2R]}{\mathbb E[g^2]} = \frac{\pi_0\pi_1^2R_0 + \pi_1\pi_0^2R_1}{\pi_0\pi_1^2 + \pi_1\pi_0^2} = \frac{\pi_0\pi_1(\pi_1R_0 + \pi_0R_1)}{\pi_0\pi_1(\pi_0 + \pi_1)} = \pi_1R_0 + \pi_0R_1.$$

  With this $b$, $g(0)(R_0 - b) = \pi_1\pi_0(R_0 - R_1)$ and $g(1)(R_1 - b) = -\pi_0\pi_1(R_1 - R_0)$, which are equal. So $\hat g$ is the same constant for both actions and its variance is 0. Here $b^* = 0.2\cdot1 + 0.8\cdot3 = $ **2.6**, and both actions give $\hat g = -0.32$ exactly. The optimal baseline weights each arm's reward by the *other* arm's probability.

*Rubric (4):* 1 for (i); 1.5 for (ii) (0.75 each); 1.5 for (iii) (0.75 for the formula, 0.5 for zero variance, 0.25 for the value).

**(c)** With three arms, $g(0) = 1 - \pi_0$ and $g(1) = g(2) = -\pi_0$. Zero variance needs $-\pi_0(R_1 - b) = -\pi_0(R_2 - b)$, that is, $R_1 = R_2$. That is only possible when the other arms pay the same, which makes it effectively a two-armed bandit. Otherwise one scalar can't cancel two different deviations.

*Rubric (1):* 0.5 for the condition; 0.5 for the reason.

## A4 · Credit assignment over tokens (8)

**(a)** The steps:
- **Rewards.** $r_t = -0.05\,(0.4, -0.2, 0.1, 0.6)$, plus the score 2.0 on the last token, gives $r = (-0.02, 0.01, -0.005, 1.97)$.
- **TD errors.** $\delta_t = r_t + V_{t+1} - V_t$, with $V_4 = 0$ after EOS, gives $\delta = (0.28, -0.09, 0.395, 0.17)$.
- **GAE.** Right to left, with $\gamma\lambda = 0.9$:
  - $\hat A_3 = 0.17$;
  - $\hat A_2 = 0.395 + 0.9\cdot0.17 = 0.548$;
  - $\hat A_1 = -0.09 + 0.9\cdot0.548 = 0.4032$;
  - $\hat A_0 = 0.28 + 0.9\cdot0.4032 = 0.64288$.
- **Value targets.** $\hat A + V = (1.843, 1.903, 1.948, 1.97)$.

Token 0 gets the most credit (0.643). Every token shares the same end score, but each advantage subtracts the critic's estimate before that token:
- The critic valued the prompt at 1.2 and expected more after token 0 ($V_1 = 1.5$), so token 0 gets a positive TD error.
- Token 1 lowered the expected value ($\delta_1 < 0$).
- Token 2 raised it to 1.8.

With $\lambda < 1$, credit also decays from the end. Credit assignment is the critic's job.

*Rubric (4):* 1 for the rewards; 1 for $\delta$; 1 for $\hat A$; 1 for the targets and the interpretation.

**(b)** It is a **truncation**. Week 14 §9 says it directly: the episode terminates at EOS and is *truncated* if it hits the length limit. The cut-off prefix still has value, because the model would have kept writing. So by Week 14's rule GAE **bootstraps** at the last token, $\delta_{L-1} = r_{L-1} + \gamma V(s_L) - V(s_{L-1})$, and then stops the recursion. Treating the cap as a termination ($V = 0$ after it), while the verifier grades the cut-off answer as wrong, is the "truncated = wrong" reward noise of Week 16 §5.4. DAPO's answer is to mask truncated samples out of the loss (overlong filtering) and to replace the cliff with a soft ramp.

Full credit also goes to "truncation, but many LLM pipelines score the cut-off text as final and so treat it as terminal; the cleaner fix is to mask or shape it", as long as the bootstrap rule is stated. "Termination" with an argument (the cap is part of the deployed task, so nothing will ever be appended) earns at most half of the first point.

For DAPO, $L_{\max} - L_{\text{cache}} = 16{,}384$:
- $|y| = 18{,}000$ lies in $(16{,}384, 20{,}480]$, so $R_{\text{length}} = (16{,}384 - 18{,}000)/4{,}096 = $ **−0.395**.
- $|y| = 16{,}000 \le 16{,}384$, so $R_{\text{length}} = 0$.

*Rubric (2):* 1 for "truncation" with the bootstrap rule (0.5 each); 1 for the two values.

**(c)** The weight of the terminal score in the first token's advantage is $(\gamma\lambda)^{L-1}$:
- **Fixed $\lambda = 0.95$:** $0.95^{1999} = e^{1999\ln0.95} = e^{-102.5} \approx 3\times10^{-45}$. That is zero: the early tokens learn only from the critic's local TD errors, so with a poor critic they get no signal at all.
- **Length-adaptive $\lambda$:** $(1 - 1/2000)^{1999} \approx e^{-1} = $ **0.37**. In general it is $e^{-1/\alpha}$, and it no longer vanishes as $L$ grows.
- **GRPO** drops the critic and gives every token of response $i$ the same $\hat A_i = (R_i - \bar R)/\mathrm{std}$. That is Monte Carlo credit with $\gamma = \lambda = 1$ and the group mean as the baseline. It gives up per-token credit assignment (every token of a response is credited or blamed equally), and it needs $G$ samples per prompt.

*Rubric (2):* 0.75 for the fixed $\lambda$; 0.5 for the adaptive one; 0.75 for GRPO.

## A5 · Reward models and Bradley–Terry (7)

**(a)** $\Delta = 0.3 - 1.1 = -0.8$, so $\mathcal L = -\log\sigma(-0.8) = \log(1 + e^{0.8}) = $ **1.171**, and $\partial\mathcal L/\partial r_w = -\sigma(-\Delta) = -\sigma(0.8) = $ **−0.690**. The model ranks this pair wrongly with probability 0.69, so the pair pulls hard. Adding $c(x)$ to both rewards leaves $\Delta$, and therefore the loss, unchanged. InstructGPT adds a bias to the reward model so that the labeler demonstrations score 0 on average before RL (§3.5). That pins down the arbitrary offset.

*Rubric (2):* 1 for the numbers; 0.5 for the proof; 0.5 for the normalization.

**(b)** The comparison graph A–B–C is a tree. With $r_C = 0$, the free parameters are $\Delta_{AB}$ and $\Delta_{BC}$, and each appears in only one edge's log-likelihood. So the maximization splits into two separate problems.

For the edge AB, maximize $3\log\sigma(\Delta) + \log\sigma(-\Delta)$. The derivative is $3\sigma(-\Delta) - \sigma(\Delta) = 0$, so $\sigma(\Delta) = 3/4$ and $\Delta = \log3 = 1.099$. The edge BC is the same. So:
- $r_B = \log 3 = $ **1.099**;
- $r_A = 2\log3 = $ **2.197**;
- $P(A \succ C) = \sigma(2\log3) = 9/10 = $ **0.9**.

The 0.9 is Bradley–Terry's transitive extrapolation. It is an assumption, not data.

If A had won all four, the AB term $4\log\sigma(\Delta)$ would increase forever, and there would be no finite MLE: the data is separated. Fixes include an L2 penalty or Gaussian prior on the rewards, label smoothing (an assumed flip rate), early stopping, or more comparisons.

*Rubric (3):* 0.5 for why the pairs separate; 1 for the MLE; 0.5 for $P(A \succ C)$; 1 for the divergence and two fixes.

**(c)** One ranking gives $\binom92 = 36$ comparisons, and each response is in $K - 1 = 8$ of them. Shuffled as independent examples, each response is seen 8 times per epoch, and InstructGPT's reward model overfit within one epoch (§3.5). As a single batch element:
- each response gets one forward pass, shared by its 8 pairs;
- that is **9 forward passes instead of 72** ($2 \times 36$), 8× cheaper;
- each comparison is still used once per epoch.

*Rubric (2):* 0.5 for the counts; 1 for the reason; 0.5 for the forward passes.

## A6 · The KL-optimal policy and DPO (10)

**(a)** Start from the definition:

$$J(\pi) = \sum_y\pi r - \beta\sum_y\pi\log\frac{\pi}{\pi_{\text{ref}}} = -\beta\sum_y\pi\log\frac{\pi}{\pi_{\text{ref}}e^{r/\beta}} = -\beta\sum_y\pi\log\frac{\pi}{Z\pi^*} = -\beta\,\mathrm{KL}(\pi\|\pi^*) + \beta\log Z.$$

KL is $\ge 0$, with equality only at $\pi = \pi^*$. So $\pi^*$ is the unique maximizer, and $J(\pi^*) = \beta\log Z$.

*Rubric (3):* 2 for the algebra; 1 for the conclusion.

**(b)** The steps:
- The weights $\pi_{\text{ref}}e^{r/\beta}$ are $(0.5,\ 0.3e^2,\ 0.2e^4) = (0.5, 2.2167, 10.9196)$, so $Z = 13.636$.
- $\pi^* = $ **(0.0367, 0.1626, 0.8008)**.
- $\beta\log Z = 0.5\ln13.636 = $ **1.3064**.
- $\mathbb E_{\pi^*}[r] = 0.1626 + 2\cdot0.8008 = $ **1.7641**.
- $\mathrm{KL}(\pi^*\|\pi_{\text{ref}}) = 0.0367\ln0.0733 + 0.1626\ln0.5419 + 0.8008\ln4.0039 = $ **0.9155**.

Check: $1.7641 - 0.5\cdot0.9155 = 1.3064 = \beta\log Z$.

*Rubric (2):* 1 for $\pi^*$; 0.5 for $\beta\log Z$; 0.5 for $\mathbb E[r]$, KL and the check.

**(c)** **The loss.** Take logs of $\pi^*$ to get $r(x, y) = \beta\log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta\log Z(x)$. In Bradley–Terry, $P(y_w \succ y_l) = \sigma(r(x, y_w) - r(x, y_l))$. Both rewards carry the same $\beta\log Z(x)$, which cancels. Now parameterize $\pi^*$ by $\pi_\theta$ and maximize the likelihood:

$$\mathcal L_{\text{DPO}} = -\mathbb E\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\Big)\Big].$$

**Different prompts.** If $y_w$ answers $x$ and $y_l$ answers $x'$, the difference keeps $\beta\log Z(x) - \beta\log Z(x')$. That term depends on the unknown reward and doesn't vanish. Dropping it fits the wrong model, and such a pair isn't a Bradley–Terry comparison anyway.

**The gradient.** With implicit rewards $\hat r = \beta\log(\pi_\theta/\pi_{\text{ref}})$:

$$\nabla\mathcal L = -\beta\,\mathbb E\big[\sigma(\hat r_l - \hat r_w)\,(\nabla\log\pi_\theta(y_w) - \nabla\log\pi_\theta(y_l))\big].$$

The weight $\sigma(\hat r_l - \hat r_w)$ is the implicit reward model's probability of ranking the pair the wrong way. Pairs it already ranks correctly stop pulling.

**Llama 3's masking.** A formatting token appears in both $y_w$ and $y_l$, in nearly the same context. Its log-probability gets $-\beta\sigma(-m)$ from the chosen side and $+\beta\sigma(-m)$ from the rejected side. So the same prediction is pushed up and down at once. These conflicting gradients are noise, and Llama 3 reports that they caused tail repetition and abrupt endings. Masking the shared formatting tokens out of both sums removes the conflict, and the margin then comes from content tokens.

*Rubric (3):* 1.5 for the derivation (0.5 of it for the cancellation of $Z$); 0.5 for different prompts; 0.5 for the gradient and its weight; 0.5 for Llama 3.

**(d)** **Conservative DPO.** With $m = \beta h$, the loss is $-(1 - \varepsilon)\log\sigma(m) - \varepsilon\log\sigma(-m)$. Its derivative is $-(1 - \varepsilon)(1 - \sigma(m)) + \varepsilon\sigma(m) = \sigma(m) - (1 - \varepsilon)$. Setting it to 0 gives $\sigma(m^*) = 1 - \varepsilon$, so $m^* = \log\frac{1-\varepsilon}{\varepsilon}$. For $\varepsilon = 0.1$: $m^* = \log9 = 2.197$, and $h^* = m^*/\beta = $ **21.97 nats**.

**IPO.** The squared loss is minimized at $h^* = 1/(2\beta) = $ **5 nats**.

*Rubric (2):* 1 for cDPO (0.5 for the derivation, 0.5 for the value); 1 for IPO (0.5 for the optimum, 0.5 for the value).

## A7 · KL penalties: estimators and their gradients (8)

**(a)** $\log\rho = \ln2.5 = 0.9163$, so:
- $k_1 = $ **−0.916**. A single sample of $k_1$ can be negative.
- $k_2 = $ **0.420**.
- $k_3 = 1.5 - 0.9163 = $ **0.584**.

**Unbiased.** $\mathbb E_\pi[\rho] = \sum_x\pi(x)\,\pi_{\text{ref}}(x)/\pi(x) = 1$ (when $\pi$ covers $\pi_{\text{ref}}$'s support). So $\mathbb E[k_3] = \mathbb E[\rho - 1] + \mathbb E[-\log\rho] = 0 + \mathrm{KL}(\pi\|\pi_{\text{ref}})$.

**Non-negative.** $\log z \le z - 1$ for $z > 0$, so $\rho - 1 - \log\rho \ge 0$, with equality only at $\rho = 1$.

*Rubric (2):* 1 for the numbers; 1 for the two proofs.

**(b)** $\pi_{\text{ref}}$ is fixed, so $\nabla\log\rho = -\nabla\log\pi$. Use $\sum_x\pi\nabla\log\pi = \sum_x\nabla\pi = 0$ for each estimator:
- **$k_1$.** $\nabla k_1 = \nabla\log\pi$, and $\mathbb E_\pi[\nabla\log\pi] = 0$. So $k_1$ in the loss regularizes nothing.
- **$k_2$.** $\nabla k_2 = \log\rho\,\nabla\log\rho = (\log\pi - \log\pi_{\text{ref}})\nabla\log\pi$, and $\mathbb E_\pi$ of that is $\sum_x\nabla\pi(\log\pi - \log\pi_{\text{ref}})$. This equals $\nabla\mathrm{KL}(\pi\|\pi_{\text{ref}}) = \sum\nabla\pi(\log\pi - \log\pi_{\text{ref}}) + \sum\pi\nabla\log\pi$, because the second sum is 0.
- **$k_3$.** $\nabla k_3 = \nabla\rho - \nabla\log\rho = (1 - \rho)\nabla\log\pi$. So $\mathbb E_\pi = \sum\pi\nabla\log\pi - \sum_x\pi_{\text{ref}}\nabla\log\pi = -\sum_x\pi_{\text{ref}}\nabla\log\pi = \nabla\mathrm{KL}(\pi_{\text{ref}}\|\pi)$. The reference's entropy is a constant.

So GRPO's penalty pushes down the **forward** $\mathrm{KL}(\pi_{\text{ref}}\|\pi)$, which is mass-covering: it punishes the policy for dropping tokens the reference likes. Its logged mean estimates the **reverse** $\mathrm{KL}(\pi\|\pi_{\text{ref}})$. And $\partial k_3/\partial\log\pi = 1 - \pi_{\text{ref}}/\pi$, so $-\beta k_3$ adds $\beta(\pi_{\text{ref}}/\pi - 1)$ to the gradient coefficient (DeepSeekMath eq. 21).

*Rubric (4):* 0.5 for $k_1$; 1 for $k_2$; 1.5 for $k_3$; 1 for the interpretation and the derivative.

**(c)** In the reward, $c = -\beta(\log\pi(x) - \log\pi_{\text{ref}}(x))$ is data, and it multiplies the score:

$$\mathbb E_\pi[c\,\nabla\log\pi] = -\beta\sum_x\nabla\pi\,(\log\pi - \log\pi_{\text{ref}}) = -\beta\,\nabla\mathrm{KL}(\pi\|\pi_{\text{ref}}).$$

So "$k_1$ in the reward" gives the same expected gradient as "$k_2$ in the loss". It is exactly **on-policy distillation** (Week 17 §7.2, Exercise 8), with the per-token advantage $-(\log\pi_s - \log\pi_t)$ and the reference in the teacher's place.

*Rubric (2):* 1.5 for the derivation; 0.5 for naming the method.

## A8 · GRPO and its fixes (10)

**(a)** The mean is 0.25. The unbiased std is $\sqrt{(2\cdot0.75^2 + 6\cdot0.25^2)/7} = \sqrt{1.5/7} = 0.4629$.

| Method | Correct | Wrong |
|---|---|---|
| GRPO | $0.75/0.4629 = $ **1.620** | **−0.540** |
| RLOO | $1 - 1/7 = $ **0.857** | $0 - 2/7 = $ **−0.286** |
| Dr. GRPO | **0.75** | **−0.25** |

RLOO's advantages are $8/7$ times Dr. GRPO's.

*Rubric (2):* 0.75 for GRPO; 0.75 for RLOO; 0.5 for Dr. GRPO.

**(b)** Expand $\mathbb E[(r_i - \bar r)(y_i - p)] = \mathbb E[y_i(y_i - p)] - \frac1G\sum_j\mathbb E[y_j(y_i - p)]$:
- The first term is $p - p^2 = p(1 - p)$.
- For $j \neq i$, $y_j$ is independent of $y_i$ and $\mathbb E[y_i - p] = 0$, so those terms vanish. The term $j = i$ is $p(1 - p)$.

So $\mathbb E[(r_i - \bar r)(y_i - p)] = p(1 - p)(1 - 1/G)$, and $\mathbb E[\hat g] = \frac{G-1}{G}p(1 - p)$.

**RLOO.** Its baseline $\frac1{G-1}\sum_{j\ne i}r_j$ doesn't depend on $y_i$, so it contributes 0, and $\mathbb E[A_i(y_i - p)] = p(1 - p)$: unbiased. Equivalently, $A^{\text{RLOO}} = \frac{G}{G-1}(r - \bar r)$ undoes the factor exactly.

**Is the bias harmful?** A factor that is the same for every prompt rescales the whole gradient, like a slightly smaller learning rate. It doesn't change the direction. What changes the direction is the per-prompt std division in (c).

*Rubric (3):* 1.5 for the derivation; 0.75 for RLOO; 0.75 for the discussion.

**(c)** Without the std, $\sum_i|r_i - \bar r| = G\cdot2\hat p(1 - \hat p)$. With the population std, divide that by $\sqrt{\hat p(1 - \hat p)}$:

| Group | $\hat p$ | Without std | With std |
|---|---|---|---|
| 4 of 8 correct | 1/2 | 4 | 8 |
| 1 of 8 correct | 1/8 | 1.75 | 5.29 |

Without the std, the balanced group carries 2.29× the weight. With it, only 1.51×. Std normalization multiplies a prompt's weight by $1/\sqrt{\hat p(1 - \hat p)}$. That favors prompts that are almost always or almost never solved: the single success in a group of 8 gets an advantage of $\sqrt7 = 2.65$. Dr. GRPO calls this a question-level difficulty bias and drops the std.

*Rubric (2):* 1 for the four numbers; 1 for the interpretation.

**(d)**
- (i) The weight on each token's log-probability is $A/(G|o_i|)$: $-1/(100G)$ against $-1/(1000G)$. Each token of the long wrong answer is pushed down 10× less, so making a wrong answer longer dilutes its penalty, and wrong answers drift longer. For correct answers ($A > 0$), short responses get more push per token. Two fixes:
  - DAPO averages over all valid tokens in the batch: every token has weight $1/N$, and a long response gets proportionally more total weight.
  - Dr. GRPO divides the token sum by a constant, such as the maximum length, and drops the std. Then the per-token weight doesn't depend on $|o_i|$.
- (ii) The fraction dropped is $p^8 + (1 - p)^8 = 0.430 + 10^{-8} = $ **0.43**. In those groups every advantage is 0, so their gradient is exactly 0. Dropping them changes nothing in expectation, apart from the scale: under a token mean, their tokens would only dilute $N$. The cost is wasted generation: 43% of the samples for such a prompt. Also, the number of informative prompts per batch shrinks and varies. DAPO keeps sampling until the batch is full of informative groups, which means more generation per step.
- (iii) The clip stops a token at ratio $1 + \varepsilon$:
  - $\pi_{\text{old}} = 0.01$: it can rise to $1.2\cdot0.01 = 0.012$.
  - $\pi_{\text{old}} = 0.9$: the cap $1.08$ is above 1, so the clip never binds.
  - With $\varepsilon_{\text{high}} = 0.28$, the rare token can rise to $0.0128$.

  So likely tokens can always gain mass, while rare exploratory tokens gain at most +0.002 per update. Probability piles onto already-likely tokens and entropy collapses. Clip-higher loosens only the upper bound, which applies to tokens with $A > 0$.

*Rubric (3):* 1 for each of (i), (ii) and (iii).

## A9 · Evaluating post-trained models (8)

**(a)** The text's code length is $\sum_i\ell_i/\ln2$ bits. Divide by its bytes, $\sum_ib(y_i)$, to get bpb $= \bar\ell/(\ln2\cdot\bar b)$, where $\bar b$ is the mean bytes per token.
- A: $2.10/(0.6931\cdot4.2) = $ **0.721**.
- B: $1.85/(0.6931\cdot3.6) = $ **0.741**.

**A is better**, despite its higher loss per token: its tokens are bigger, so each prediction covers more text.

*Rubric (2):* 1 for the derivation; 1 for the numbers and the verdict.

**(b)** The two estimates:
- Unbiased: $1 - \binom74/\binom{10}4 = 1 - 35/210 = $ **0.833**.
- Plug-in: $1 - 0.7^4 = $ **0.760**.

**The plug-in is biased low.** Let $\hat p = c/n$, so $\mathbb E\hat p = p$. The map $x \mapsto (1 - x)^k$ is convex on $[0, 1]$, strictly for $k \ge 2$. By Jensen, $\mathbb E[(1 - \hat p)^k] \ge (1 - p)^k$, so $\mathbb E[1 - (1 - \hat p)^k] \le 1 - (1 - p)^k = $ pass@$k$. The inequality is strict when $0 < p < 1$.

*Rubric (3):* 1 for the numbers (0.5 each); 2 for the proof (1 for convexity, 1 for the direction of Jensen's inequality).

**(c)** The two models:
- Base: pass@1 $= (0.5 + 0.01)/2 = 0.255$. pass@64 $= [(1 - 0.5^{64}) + (1 - 0.99^{64})]/2 = (1 + 0.474)/2 = $ **0.737**.
- RL: pass@1 $= $ **0.475**. pass@64 $= (1 + 0)/2 = $ **0.5**.

RL nearly doubles pass@1 but lowers pass@64. It sharpened the distribution onto what the model could already solve, and lost the rare successes on the hard problem. That is Yue et al.'s finding: at large $k$, RL improves sampling efficiency, not coverage.

*Rubric (1):* 0.5 for the numbers; 0.5 for the interpretation.

**(d)** Accuracy goes from 162/541 = 29.9% to 190/541 = 35.1%. Let $d_i \in \{-1, 0, +1\}$ per prompt:
- **Paired.** The gain is $\bar d = 28/541 = $ **5.18 points**. $\mathrm{Var}(d) = 68/541 - 0.0518^2 = 0.1230$, so $\mathrm{SE} = \sqrt{0.1230/541} = 0.0151$. The 95% interval is **[2.22, 8.13] points**, which excludes 0: significant. A paired bootstrap gives the same interval.
- **Independent (wrong).** $\mathrm{SE} = \sqrt{0.299\cdot0.701/541 + 0.351\cdot0.649/541} = 0.0284$, so the interval is $[-0.40, 10.75]$: not significant.

Pairing removes the per-prompt difficulty that both models share, so only the 68 flips carry information.

*Rubric (2):* 1.25 for the paired interval (0.5 for the mean, 0.75 for the interval); 0.5 for the independent one; 0.25 for the verdict.

## A10 · Distillation and imitation (9)

**(a)** **Eq. 2.** $\log q_j = z_j/T - \log\sum_ke^{z_k/T}$, so $\partial\log q_j/\partial z_i = (\delta_{ij} - q_i)/T$. Then

$$\frac{\partial C}{\partial z_i} = -\sum_jp_j\frac{\delta_{ij} - q_i}{T} = \frac{q_i\sum_jp_j - p_i}{T} = \frac{q_i - p_i}{T}.$$

**High temperature.** For large $T$, $e^{x/T} \approx 1 + x/T$. With zero-mean logits, $q_i \approx (1 + z_i/T)/N$ and $p_i \approx (1 + v_i/T)/N$, so $\partial C/\partial z_i \approx (z_i - v_i)/(NT^2)$. That is the gradient of $\sum_i(z_i - v_i)^2/(2NT^2)$: at high temperature, distillation is logit matching.

**Why $T^2$.** The soft gradients shrink like $1/T^2$. Multiplying the soft loss by $T^2$ keeps its scale roughly constant as you change $T$, so the balance against the hard-label term doesn't silently shift.

*Rubric (3):* 1.5 for eq. 2; 1 for the high-temperature limit; 0.5 for $T^2$.

**(b)** The gradient of $T^2C$ is $T(q - p)$, and $q = (0.5, 0.5)$ at every $T$:
- $T = 1$: $p = (0.881, 0.119)$, so the gradient is $(q - p) = $ **(−0.381, 0.381)**.
- $T = 4$: $p = (\sigma(0.5), \sigma(-0.5)) = (0.622, 0.378)$, so the gradient is $4(q - p) = $ **(−0.490, 0.490)**.

Eq. 4 times $T^2$ predicts $(\tilde z - \tilde v)/N$ for the centered logits $\tilde z = (0, 0)$ and $\tilde v = (1, -1)$. That is $(-0.5, 0.5)$, within 2% of the $T = 4$ value. Times $T^2$, the gradient stays of order 1 as $T$ grows.

*Rubric (2):* 1 for $T = 1$; 0.5 for $T = 4$; 0.5 for the comparison.

**(c)** The four divergences:

| | $\mathrm{KL}(p\|q)$, forward | $\mathrm{KL}(q\|p)$, reverse |
|---|---|---|
| $q_A$ | 0.802 | **0.479** |
| $q_B$ | **0.321** | 0.681 |

- **Forward KL prefers $q_B$.** Forward KL is mass-covering: $q_A$'s 0.05 on the third token, where $p$ has 0.49, costs $0.49\log9.8 = 1.12$.
- **Reverse KL prefers $q_A$.** Reverse KL is mode-seeking: $q_B$ puts $1/3$ on the middle token, where $p$ has only 0.02, which costs $\frac13\log16.7 = 0.94$.

*Rubric (2):* 1 for the four numbers; 1 for the two preferences with reasons.

**(d)** The bounds:
- BC: $\varepsilon T + \varepsilon T(T + 1) = 0.2 + 40.2 = $ **40.4** expected mistakes out of 200 steps.
- DAgger: $uT\varepsilon = $ **0.2**, plus $O(1)$.

The mapping:
- **Off-policy token-level distillation** (the teacher's logits on text written by people or by the teacher) is BC with soft labels. It trains on the teacher's state distribution.
- **Sequence-level distillation** (SFT on teacher samples) is BC with hard labels sampled from the expert.
- **On-policy distillation** (the student writes, the teacher grades every token) is DAgger. The expert labels the learner's own states, with a per-token reverse KL as the loss.

**Qwen3.** From the same checkpoint (55.0% on AIME'24), RL reached 67.6% for 17,920 GPU-hours, and on-policy distillation reached 74.4% for 1,800. Distillation gives dense supervision, a full teacher distribution at every token, instead of one scalar reward per episode. And because it is on-policy, it teaches the student to recover from its own mistakes.

*Rubric (2):* 0.5 for the bounds; 1 for the mapping; 0.5 for the Qwen3 reason.

## A11 · Debugging by reading (8)

1. **Line 1 (with lines 15 and 18): dropout is on.** `policy.train()` keeps dropout active, so `old_logp` (line 15) and `logp` (line 18) come from different dropout masks.
   - *Symptom:* the ratio isn't 1 at the start of the first epoch; `clipfrac` and `approx_kl` are above 0 on the first minibatch; the KL to the reference is noisy, and the update is partly noise.
   - *Fix:* `policy.eval()` for every forward pass, or set dropout to 0 (N+ Detail 7).
2. **Line 8: substring reward.** `answer[p] in text` finds "18" inside "180", "118", "18 or 20", or a list of every number.
   - *Symptom:* reward hacking. The training reward climbs while strict accuracy stays flat, and responses fill up with numbers and grow long.
   - *Fix:* a strict verifier: check the format, extract the final answer, normalize it and compare it as a number (Week 16 Exercise 1).
3. **Line 16: the mask isn't shifted with the labels.** `logp[:, t]` scores `ids[:, t + 1]`, so its mask is `resp[:, t + 1]`.
   - *Symptom:* with `resp[:, :-1]`, the first response token is never trained, and the prediction made at EOS of the following token (padding) is trained instead. You see odd first words, and the loss includes junk after EOS.
   - *Fix:* `m = resp[:, 1:].float()`.
4. **Line 22: the KL sign.** Maximizing `surr + 0.04 * kl` rewards divergence from the reference.
   - *Symptom:* the logged KL climbs steadily and the policy drifts away from the SFT model, toward reward hacking and gibberish. The leash pulls the wrong way.
   - *Fix:* `loss = -((surr - 0.04 * kl) * m).sum() / m.sum()`.

Several lines are correct, and "fixing" them earns nothing:
- lines 4 and 9 group each prompt's samples consecutively, and consistently;
- line 10 normalizes within each group, and groups whose rewards all agree get 0;
- line 12 upcasts the logits to float32;
- line 15 computes the old and reference log-probs once, under `no_grad`;
- line 21 is the $k_3$ estimator with $\rho = \pi_{\text{ref}}/\pi$;
- line 22's masked token mean.

*Rubric (8):* 2 per bug: 0.5 for the location, 1 for the symptom, 0.5 for the fix. Subtract 1 for each correct line wrongly called a bug (minimum 0).

## A12 · Design trade-offs (7)

**(a)** The estimate:
- $C = 6\cdot5.6\times10^8\cdot1.12\times10^{10} = $ **3.76 × 10¹⁹ FLOPs**.
- The node delivers $8\cdot989\times10^{12}\cdot0.45 = 3.56\times10^{15}$ FLOP/s, so the run takes 10,570 s = **2.94 h**, which costs **\$107.81**.
- At 30% MFU it takes **4.40 h** and costs **\$161.71**, 50% more.

**What $6ND$ leaves out.** It counts the dense matmuls: 2 FLOPs per parameter per token for the forward pass and 4 for the backward pass.
- It leaves out attention's $QK^\top$ and $AV$ matmuls. They add $12\,n_{\text{layer}}\,d_{\text{model}}\,T$ FLOPs per token (PaLM's count, $6N + 12LHQT$ with $HQ = d_{\text{model}}$). Against the $12\,n_{\text{layer}}d_{\text{model}}^2$ block parameters, that is $T/(6d_{\text{model}})$ on top: about +27% at $T = 2{,}048$ and $d_{\text{model}} = 1{,}280$, or about +13% if you credit the causal mask, as Kaplan et al. do. Either count is accepted. The term grows with the context length, so it matters for long contexts and narrow models.
- It also leaves out recomputation under activation checkpointing, which costs hardware time but isn't counted as model FLOPs.
- The bill also covers evaluation, data loading and setup, which take node time but no training FLOPs.

*Rubric (3):* 1 for the FLOPs and hours; 0.5 for the cost; 0.5 for 30% MFU; 1 for what's missing.

**(b)** Overall accuracy is $131/200 = 0.655$.
- $\mathcal T = 0.2$: the clean set is $72/120 = 0.600$, so EPG $= $ **0.055**.
- $\mathcal T = 0.6$: the clean set is $104/170 = 0.612$, so EPG $= $ **0.043**.

Llama 3's procedure picks the threshold that maximizes a significant EPG, so **0.2**. That flags 40% of the set as contaminated. Report both accuracies: 65.5% overall and 60.0% on the clean subset. Give the clean subset's interval too: ±8.8 points at $n = 120$. That is larger than the gain, so treat the EPG as a warning, not a measurement. Then fix the cause: decontaminate the SFT mix against the evaluation (Tülu 3's 8-gram rule) before the next run, and scan raw prompts, not rendered ones.

*Rubric (2):* 1 for the two EPGs; 0.5 for the choice; 0.5 for what to report.

**(c)** Take the data sources one at a time:
- **Chat preferences (60k offline pairs): DPO.**
  - It holds two models (the policy and a frozen reference; with LoRA, the reference is free by disabling the adapter).
  - It needs no sampling and trains with a supervised loss.
  - *Risk:* the pairs are off-policy, and DPO learns length bias and preference displacement (both log-probabilities fall). Use an independent judge, length control and an NLL anchor.
- **Math (20k checkable problems): GRPO with a verifiable reward.**
  - It holds no critic and no reward model: just the policy, the reference and the rollouts.
  - It trains on-policy, and its reward can only be hacked through the checker, so make the checker strict.
  - *Risk:* entropy collapse, length drift and a loss of chat quality. Keep a KL to the SFT model or mix in chat prompts, and rerun the chat evaluations after the stage.
- **PPO with a learned reward model** would hold four models (policy, reference, reward model and critic), sample on-policy, and optimize a learned reward that can be hacked. It costs the most. It is worth it only when you need on-policy optimization against a reward you trust.

A sensible order is SFT → DPO → GRPO, as in Tülu 3, evaluating chat and math after each stage.

*Rubric (2):* 1 for the right choice for each data source with its justification (0.5 each); 0.5 for PPO's costs; 0.5 for the risks.

---

## Part B constraint checks

The tests can't measure these docstring constraints. Read your code against them after you run `python exams/e3/test_exam.py`. Each one you broke costs **half of that problem's points**, even if its tests pass.

| Problem | Constraint |
|---|---|
| B1 `agentic_gae` | No Python loop over the batch; one loop over T is fine. Garbage at non-action positions must not reach any arithmetic that survives into the output (the nan test checks one way this goes wrong). |
| B2 `soft_optimal_policy` | No Python loops over tokens or prefixes; one loop over t is fine. Use `logsumexp`, not `exp` followed by `log`. |
| B3 `best_of_n_policy` | No loop and no sampling over the n draws: the distribution is computed in closed form from the reward levels. |
| B4 `lora_dpo_grads` | The gradient is computed in closed form with NumPy: no `torch.autograd` and no finite differences. No (N, d, k) array. |
| B5 `passk_advantages` | No enumeration of subsets: sort, then count. No Python loop over groups. |

---

## Retake variants

Use these in the review week, under exam conditions, for the questions you missed. They reuse the questions' wording with new numbers. The final values are given so you can check yourself; the method is the same as above.

- **A1′.** (a) Re-render with the assistant turn starting with the tool call, as 13 tokens:
  `0 <|bos|> 1 <|user_start|> 2 u1 3 <|user_end|> 4 <|assistant_start|> 5 <|python_start|> 6 c1 7 <|python_end|> 8 <|output_start|> 9 o1 10 <|output_end|> 11 a1 12 <|assistant_end|>`.
  - The correct targets are `<|python_start|>`, `c1`, `<|python_end|>`, `a1` and `<|assistant_end|>`.
  - With `mask[:-1]` they are `c1`, `<|python_end|>`, `<|output_start|>` and `<|assistant_end|>`. The bug loses the decision to call the tool and the first word after its output.

  (b) With $n = (8, 64, 24, 104)$: a token in micro-batch 1 has 6.25× the right weight, and one in micro-batch 4 has 0.48×.
  (c) With lengths 5 and 2: $15 + 3 = 18$ pairs, against 28.
- **A2′.** A 7.6B model (7,615,487,488 parameters): hidden 3,584, 28 layers, 28 query and 4 key/value heads of 128, MLP 18,944, an untied vocabulary of 152,064, and $r = 8$ on all seven projections.
  - LoRA: 720,896 per layer and 20,185,088 in total, 0.27% of the model.
  - Memory: full fine-tuning 121.8 GB; LoRA 15.6 GB; QLoRA 5.55 GB frozen plus 0.32 GB of adapter, 5.87 GB.
  - NF4 at block size 256 with double quantization: 4.0317 bits; without it, 4.125.
- **A3′.** $\pi = (0.7, 0.3)$ and $R = (2, -1)$. $\partial J/\partial\theta_0 = 0.63$. The variance is 0.0021 with $b = 0$ and 0.3024 with $b = \mathbb E[R] = 1.1$: here the mean baseline is *worse* than none. $b^* = -0.1$, with variance 0.
- **A4′.** $\beta = 0.1$, log-ratios $(0.2, 0.3, -0.1)$, score 1.0, $V = (0.5, 0.7, 0.9)$, $\gamma = 1$ and $\lambda = 0.8$.
  - Rewards $(-0.02, -0.03, 1.01)$; $\delta = (0.18, 0.17, 0.11)$; $\hat A = (0.3864, 0.258, 0.11)$; targets $(0.8864, 0.958, 1.01)$.
  - $R_{\text{length}}(19{,}000) = -0.639$.
  - $0.97^{999} = 6.1\times10^{-14}$; with $\alpha = 2$ the adaptive weight is $e^{-1/2} = 0.607$.
- **A5′.**
  - $r_w = -0.5$ and $r_l = 0.7$: the loss is 1.463 and $\partial\mathcal L/\partial r_w = -0.769$.
  - A beat B 4 of 5 times and B beat C 2 of 3: $r_B = \log2 = 0.693$, $r_A = \log8 = 2.079$, and $P(A \succ C) = 8/9 = 0.889$.
  - With $K = 7$: 21 comparisons, each response in 6, and 7 forward passes against 42.
- **A6′.** $\pi_{\text{ref}} = (0.6, 0.3, 0.1)$, $r = (0, 0.5, 1)$ and $\beta = 0.25$.
  - $\pi^* = (0.0725, 0.2678, 0.6597)$, $\beta\log Z = 0.5284$, $\mathbb E[r] = 0.7936$ and KL $= 1.0609$.
  - cDPO with $\varepsilon = 0.2$ and $\beta = 0.05$: $m^* = \log4 = 1.386$, so $h^* = 27.73$. IPO: $h^* = 10$.
- **A7′.** $\pi_\theta(x) = 0.6$ and $\pi_{\text{ref}}(x) = 0.3$: $k_1 = 0.693$, $k_2 = 0.240$ and $k_3 = 0.193$.
- **A8′.**
  - Rewards $(1, 1, 1, 0, 1, 1, 0, 1)$. GRPO: $+0.540$ for correct, $-1.620$ for wrong. RLOO: $+0.286$ and $-0.857$. Dr. GRPO: $+0.25$ and $-0.75$.
  - (c) A group with 7 of 8 correct gives 1.75 and 5.29, the same as 1 of 8.
  - (d) With $p = 0.7$ and $G = 16$, 0.33% of groups are dropped. A token with $\pi_{\text{old}} = 0.05$ can rise to 0.06, or to 0.064 with clip-higher.
- **A9′.**
  - A: 3.9 bytes per token and 1.95 nats, so 0.721 bpb. B: 4.6 and 2.25, so 0.706 bpb. **B** is better.
  - pass@5 with $n = 20$ and $c = 4$: $1 - 4368/15504 = 0.718$; the plug-in gives 0.672.
  - IFEval with 40 prompts flipping up and 25 down: a gain of 2.77 points, with paired interval $[-0.14, 5.68]$: not significant.
- **A10′.** $v = (3, 0)$ and $z = (1, 0)$.
  - $T = 1$: $p = (0.953, 0.047)$, $q = (0.731, 0.269)$, gradient $(-0.222, 0.222)$.
  - $T = 2$: $p = (0.818, 0.182)$, $q = (0.622, 0.378)$, gradient $(-0.390, 0.390)$. Eq. 4 predicts $(-0.5, 0.5)$, so $T = 2$ is not yet "high".
  - BC with $\varepsilon = 0.002$ and $T = 100$: 20.4, against DAgger's 0.2.
- **A11′.** No variant. Redo W15 D2, W16 D1 and D2, and W17 D1 from blank files. Then reread A11 cold and write down the four symptoms before you check them.
- **A12′.**
  - (a) 1.2B parameters on 24B tokens at 40% MFU: $1.73\times10^{20}$ FLOPs, 15.2 h and \$556.93.
  - (b) Contamination buckets: below 0.3, 100 examples with 50 correct; 0.3 to 0.7, 60 with 45; 0.7 and above, 40 with 38. Overall accuracy is 0.665, EPG(0.3) = 0.165 and EPG(0.7) = 0.071, so pick 0.3.
