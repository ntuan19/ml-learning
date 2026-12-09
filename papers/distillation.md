# Distilling the Knowledge in a Neural Network

**Geoffrey Hinton, Oriol Vinyals and Jeff Dean, NIPS 2014 Deep Learning Workshop (arXiv 2015)** · [arXiv:1503.02531](https://arxiv.org/abs/1503.02531) (v1, 9 March 2015) · Week [w17](../weeks/w17/README.md) · Exercises: `weeks/w17/exercises.py` #7 (eqs. 1–4, the T²-scaled loss) and #8 (the on-policy variant used for LLMs in 2025–2026); debug drill `debug_distill.py`

> **Why it matters:** Every "distilled" small model, from DistilBERT to today's reasoning students trained on a frontier teacher's outputs, rests on this paper's one idea: train the small model on the big model's *soft* probabilities, not just the labels. Its four equations explain why the temperature matters and why the loss is multiplied by T².

## Reading map (~0.75 h)

Section numbers and titles are copied from the paper (9 pages). Equations (1)–(4) are numbered in the paper.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Read | The "cumbersome model" vs. the deployed model, and why the relative probabilities of wrong answers are knowledge |
| §2 Distillation | Read carefully | Eq. 1 (temperature softmax), the weighted two-term loss and the T² factor |
| §2.1 Matching logits is a special case of distillation | Read with a pen | Eqs. 2–4. Derive them yourself (notes §7.1); Exercise 7 tests them |
| §3 Preliminary experiments on MNIST | Read | 146 → 74 errors, temperatures for tiny students, the "mythical digit 3" |
| §4 Experiments on speech recognition, §4.1 Results | Read Table 1 | One distilled model keeps most of a 10-model ensemble's gain |
| §5 Training ensembles of specialists on very big datasets (§5.1–5.5) | Skim | Specialists on JFT. This is the paper's mixture-of-experts-like part, not distillation proper |
| §6 Soft Targets as Regularizers, §6.1 | Read Table 5 | Soft targets on 3% of the data almost match hard targets on 100% |
| §7 Relationship to Mixtures of Experts | Skip | |
| §8 Discussion | Skim | |

## The key idea in plain English

A trained classifier's output says more than its top answer. A digit model that gives "2" a probability of 0.9 and "7" a probability of 0.09 is saying the 2 looks a little like a 7, and almost nothing like a 4. Hinton calls these relative probabilities "dark knowledge". A student trained only on one-hot labels never sees them. Dividing the logits by a temperature $T>1$ flattens the distribution, so the small probabilities become large enough to learn from. The student matches the teacher at the same high temperature, and then runs at $T=1$. Think of a teacher who grades not just "right or wrong" but "close, you confused it with a 7": the student learns the shape of the mistakes.

## Key equations

$$q_i = \frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}\tag{1}$$

where $z_i$ is the student's logit for class $i$, $T$ is the temperature and $q_i$ the softened probability. The teacher's soft targets $p_i$ use the same formula with its logits $v_i$. Training uses a weighted sum of the cross-entropy with the soft targets at temperature $T$, and the cross-entropy with the true labels at $T=1$. The paper found a "considerably lower weight" on the hard term worked best.

$$\frac{\partial C}{\partial z_i} = \frac{1}{T}(q_i - p_i)\tag{2}$$

The gradient of the soft cross-entropy $C = -\sum_i p_i\log q_i$ with respect to one student logit.

$$\frac{\partial C}{\partial z_i} \approx \frac{1}{T}\left(\frac{1+z_i/T}{N+\sum_j z_j/T} - \frac{1+v_i/T}{N+\sum_j v_j/T}\right)\tag{3}$$

The first-order expansion $e^{x}\approx 1+x$ for $T$ large compared with the logits, with $N$ the number of classes.

$$\frac{\partial C}{\partial z_i} \approx \frac{1}{NT^2}(z_i - v_i)\tag{4}$$

Eq. 3 when both sets of logits are zero-mean per example. This is the gradient of $\frac{1}{2NT^2}\sum_i(z_i-v_i)^2$: in the high-temperature limit, distillation is logit matching. Because the gradients scale as $1/T^2$, the paper multiplies the soft term by $T^2$, so the hard/soft balance doesn't change when you change $T$. Exercise 7's loss is $\alpha T^2\,\mathrm{KL}(p_T\|q_T) + (1-\alpha)\,\mathrm{CE}$. The KL and the soft cross-entropy differ only by the teacher's entropy, which is a constant, so their gradients are equal.

**Worked example.** Teacher logits $(4,1,0)$ and student logits $(2,1,0)$. At $T=4$, $p = (0.543, 0.257, 0.200)$ and $q = (0.419, 0.326, 0.254)$. The $T^2$-scaled gradient $T(q-p) = (-0.497, 0.279, 0.217)$ is close to eq. 4's $(z-v)/N$ on centered logits, $(-0.444, 0.222, 0.222)$. At $T=1$ the same student gets $q-p = (-0.271, 0.198, 0.073)$: almost all of the signal sits on the top class.

## What to notice in the results

- **§3, MNIST.** The big regularized net makes 67 errors, the small net trained on labels 146, and the small net distilled at $T=20$ 74. With only 30 hidden units per layer, $T$ between 2.5 and 4 worked best. Too small a student can't use the teacher's very negative logits, so a moderate $T$ that ignores them helps. With every 3 removed from the transfer set, the student still made only 206 errors, 133 of them on 3s. Raising the 3-class bias by 3.5 cut that to 109 errors, 14 of them on 3s.
- **Table 1 (§4.1).** The speech baseline has 58.9% frame accuracy and 10.9% WER. The 10-model ensemble has 61.1% and 10.7%. The single distilled model has 60.8% and 10.7%. They tried temperatures $[1, 2, 5, 10]$ (2 was used) with a relative weight of 0.5 on the hard targets.
- **Table 5 (§6).** Trained on 3% of the speech data, the hard-target model overfits (44.5% test, with early stopping). The soft-target model reaches 57.0% without early stopping, against 58.9% for the full-data baseline.

## 🏢 Internal pairing

*Knowledge Distillation from Closed-Source LLMs* (LMAI Reading Group, February 2024) ([Broadcast](https://broadcast.amazon.com/videos/1063150), about 1 h estimated from its transcript, needs VPN). An internal reading group on imitation-style distillation of LLMs: *The False Promise of Imitating Proprietary LLMs*, Orca and Orca 2. Pair it with question 5. (Verified 2026-12-08.)

## Since then (as of December 2026)

- **Language-model distillation went on-policy.** GKD (Agarwal et al., [arXiv 2306.13649](https://arxiv.org/abs/2306.13649)) and MiniLLM (Gu et al., [arXiv 2306.08543](https://arxiv.org/abs/2306.08543)) train the student on its own samples, and MiniLLM uses reverse KL. Thinking Machines' [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) post (October 2025) made the per-token reverse KL the advantage in an ordinary RL loop. It reports large compute savings over RL for reasoning students. Exercise 8 implements it.
- **2026 refinements.** MiniMax-M4 ([arXiv 2612.11484](https://arxiv.org/abs/2612.11484)) merges RL-trained expert models with multi-teacher on-policy distillation. *Not All Teachers Are Reachable* ([arXiv 2612.11322](https://arxiv.org/abs/2612.11322)) measures the capacity gap: students track their own RL teacher almost exactly, but plateau against larger teachers. *Distillation Without Completion* ([arXiv 2612.07748](https://arxiv.org/abs/2612.07748)) restricts the forward KL to student-sampled candidates to save compute.
- **The original still holds.** Temperature-scaled, $T^2$-weighted KL remains the default when you have teacher logits, for example when distilling classifiers or rerankers in production.

## Questions

1. Derive eq. 2 from eq. 1, and show that using $\mathrm{KL}(p\|q)$ instead of $-\sum p\log q$ leaves the gradient unchanged.
2. Why must the soft term be multiplied by $T^2$? What goes wrong in a hyperparameter sweep over $T$ if you forget it?
3. For a very small student, the paper finds intermediate temperatures best. Using eq. 4 and the discussion after it, explain why a high $T$ can hurt a student that is "much too small".
4. In debug drill D2, the teacher is softened by $T$ but the student is not. What distribution does the student converge to, and why does it end up under-confident at test time?
5. Language-model "distillation" by SFT on teacher outputs (the Orca line) uses only sampled tokens, not probabilities. What does it lose relative to Hinton's method, and what does on-policy distillation add back?

<details><summary>Answers</summary>

1. $\log q_j = z_j/T - \log\sum_k e^{z_k/T}$, so $\partial\log q_j/\partial z_i = (\delta_{ij} - q_i)/T$. Then $\partial C/\partial z_i = -\sum_j p_j(\delta_{ij}-q_i)/T = (q_i\sum_j p_j - p_i)/T = (q_i-p_i)/T$. $\mathrm{KL}(p\|q) = \sum p\log p - \sum p\log q$, and the first sum doesn't depend on $z$, so the gradients are identical.
2. $q-p$ shrinks like $1/T$ for large $T$ (eq. 3), so the soft gradient shrinks like $1/T^2$ (eq. 4). Without the factor, raising $T$ from 2 to 10 cuts the soft term's influence 25-fold relative to the hard term. The sweep then confounds "the temperature" with "the weight on the teacher", and you can't tell which one helped.
3. High $T$ makes the student match *all* logits, including the very negative ones. The teacher's training barely constrains those, so they're mostly noise. A tiny student has no spare capacity for that noise, and spends it badly. At moderate $T$, the softmax down-weights the very negative logits, so the student copies the informative near-misses and ignores the rest.
4. The loss is minimized when $\mathrm{softmax}(z) = \mathrm{softmax}(v/T)$, that is $z \approx v/T$ plus a constant. At test time the student runs at $T=1$ with logits $T$ times smaller than the teacher's, so its distribution is the teacher's *softened* one. Its top-token probability is much lower, and it samples rambling text. Even a student initialized as an exact copy of the teacher has nonzero loss and is pushed away.
5. It loses the full distribution: one sampled token carries $\log V$ bits at most, while the teacher's probabilities carry the near-miss structure. Many samples are needed to recover it. It is also off-policy: the student learns from teacher-visited states and never practices recovering from its own errors (exposure bias). The False Promise paper ([arXiv 2305.15717](https://arxiv.org/abs/2305.15717)) found that imitation models copy ChatGPT's style but not its factuality, and close little of the gap on tasks the imitation data doesn't cover. On-policy distillation samples from the student and scores every token with the teacher's log-probability. That gives dense, per-token feedback on the student's own mistakes, which recovers much of what RL gives at a fraction of the cost.

</details>
