# Fast Inference from Transformers via Speculative Decoding

**Yaniv Leviathan et al. (Leviathan, Kalman, Matias), ICML 2023** · [arXiv 2211.17192](https://arxiv.org/abs/2211.17192) · Week [w23](../weeks/w23/README.md) · Exercises: `weeks/w23/exercises.py` #3 (`acceptance_rate`, `expected_tokens`, `speculative_speedup`, `operations_factor`, `optimal_gamma`) and #8 (`speculative_verify`)

> **Why it matters:** decoding one token at a time leaves a GPU's arithmetic idle. A cheap draft model guesses several tokens, and the big model checks all of them in one pass. A modified rejection step keeps the output distribution *exactly* the big model's. This is the basis of every lossless speculative method in vLLM and SGLang today, EAGLE-3 included.

## Reading map (~1.25 h)

Section numbers and titles are copied from the paper (arXiv v2). It numbers only Eq. (1); the other results are Definitions, Lemmas, Theorems and Corollaries 3.1–3.11, numbered in one sequence through §3, and the guide uses those labels.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Read | The two observations: some tokens are easy, and decode is limited by memory bandwidth, so spare compute is available |
| §2 Speculative Decoding: 2.1 Overview; 2.2 Standardized Sampling | Skim | Argmax, top-k and temperature are all "sample from an adjusted $p$", so one algorithm covers them |
| 2.3 Speculative Sampling and Algorithm 1 (SpeculativeDecodingStep) | Read closely | The accept rule, the residual distribution and the bonus token. This is Exercise 8 |
| §3 Analysis: 3.1 Number of Generated Tokens; 3.2 Calculating α | Read | Def. 3.1 (β), Eq. (1), Fig. 2; Def. 3.2 ($D_{LK}$), Lemma 3.3, Cor. 3.4, Thm. 3.5, Cor. 3.6 |
| 3.3 Walltime Improvement; 3.4 Number of Arithmetic Operations | Read | Def. 3.7 (c), Thm. 3.8, Cor. 3.9; Def. 3.10 (ĉ), Thm. 3.11. This is Exercise 3 |
| 3.5 Choosing γ; 3.6 Approximation Models | Read | Fig. 3 (optimal γ against α), Table 1; why drafts about 100× smaller worked best |
| §4 Experiments: 4.1 Empirical Walltime Improvement; 4.2 Empirical α Values | Read the tables, skim the setup | Table 2 (T5-XXL speedups), Table 3 (α across models, from unigram drafts to LaMDA) |
| §5 Related work; §6 Discussion | Skim | The limitation in §6: the speedup is paid for with extra arithmetic |
| A.1 Correctness of Speculative Sampling | Read | The five-line proof that the output is distributed as $p$ |
| A.2 Speculative Sampling vs. Rejection Sampling; A.3 Theoretical Predictions vs. Empirical Runtimes | Skim A.2, read A.3 | Table 4 checks Thm. 3.8 against measured runtimes |
| A.4 Application to Beam Search; A.5 Lenience | Skim | A.5 is a lossy variant, the ancestor of relaxed verifiers such as vLLM's FLy |

## The key idea in plain English

A junior engineer drafts the next few lines of a report and a senior editor reads them all at once, keeping the draft up to the first line they disagree with and writing that line themselves. Reading a draft is much cheaper for the editor than writing from scratch, and a good junior gets most lines right. In a transformer, "reading the draft" is one forward pass of the big model over $\gamma$ drafted tokens: during decode the pass is limited by loading the weights, so scoring $\gamma + 1$ positions costs about the same as scoring one. Each drafted token $x$ is kept with probability $\min(1, p(x)/q(x))$. At the first rejection, a replacement is drawn from the leftover mass $\max(0, p - q)$, renormalized, which puts back exactly the probability the draft under-proposed. If every draft is accepted, the big model's last distribution gives one bonus token for free. So every pass yields between 1 and $\gamma + 1$ tokens, and their distribution is exactly the big model's.

## Key equations

**Acceptance.** With target distribution $p$ and draft distribution $q$ for the next token (both already adjusted for temperature, top-k and so on), the acceptance rate (Def. 3.1, Thm. 3.5, Lemma 3.3) is
$$\beta = \mathbb E_{x\sim q}\Big[\min\Big(1, \tfrac{p(x)}{q(x)}\Big)\Big] = \sum_x \min(p(x), q(x)) = 1 - D_{LK}(p, q),\qquad D_{LK}(p,q) = \sum_x \Big|p(x) - \tfrac{p(x)+q(x)}{2}\Big| \tag{Thm. 3.5}$$
$D_{LK}$ is half the $L_1$ distance, i.e. the total variation distance. Its average over prefixes gives $\alpha = \mathbb E(\beta) = \mathbb E(\min(p, q))$ (Cor. 3.6).

**Correctness (A.1).** $P(\text{output} = x) = q(x)\min\big(1, \tfrac{p(x)}{q(x)}\big) + (1-\beta)\,\frac{\max(0, p(x) - q(x))}{1-\beta} = \min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x)$, where the residual's normalizer is $\sum_x \max(0, p - q) = 1 - \beta$.

**Tokens per target pass.** If the βs are i.i.d. with mean α, the number of tokens one run of Algorithm 1 produces is a capped geometric variable:
$$\mathbb E(\#\text{ generated tokens}) = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha} = 1 + \alpha + \cdots + \alpha^\gamma \tag{1}$$
where $\gamma$ is the number of drafted tokens per step.

**Walltime and arithmetic.** With $c$ = (time of one draft run) / (time of one target run) (Def. 3.7) and $\hat c$ = (draft arithmetic per token) / (target arithmetic per token) (Def. 3.10), and assuming the target can score $\gamma + 1$ positions in the time of one:
$$\text{speedup} = \frac{1 - \alpha^{\gamma+1}}{(1-\alpha)(\gamma c + 1)} \tag{Thm. 3.8}$$
$$\text{arithmetic factor} = \frac{(1-\alpha)(\gamma \hat c + \gamma + 1)}{1 - \alpha^{\gamma+1}} \tag{Thm. 3.11}$$
Setting $\gamma = 1$ shows that any $\alpha > c$ gives a speedup of at least $\frac{1+\alpha}{1+c}$ (Cor. 3.9).

**Worked example.** $\alpha = 0.8$, $c = 0.05$. With $\gamma = 3$: $\mathbb E = 1 + 0.8 + 0.64 + 0.512 = 2.952$ tokens per pass, speedup $2.952 / 1.15 = 2.57\times$, and (with $\hat c = 0$) $4 / 2.952 = 1.36\times$ the arithmetic. Searching γ (§3.5): the speedup peaks at $\gamma = 8$ with $3.09\times$, but by then the arithmetic is $2.08\times$ the baseline. Table 4 checks the theorem the same way: EnDe with T5-small at temperature 0 has $\gamma = 7$, $\alpha = 0.75$, $c = 0.02$, so Thm. 3.8 gives $3.2\times$ against $3.4\times$ measured.

## What to notice in the results

- **Table 2** (T5-XXL 11B on one TPU-v4, batch size 1): the best speedups come from the *smallest* draft, T5-small (77M): 3.4× on EnDe at temperature 0 with $\gamma = 7$ and $\alpha = 0.75$, and 2.6× at temperature 1. T5-large has a higher α (0.82) but only 1.7×, because its $c$ is large. α alone is not the goal; α against $c$ is.
- **Table 3:** α spans 0.03 (a unigram draft for a 97M GPT-like model) to 0.89 (a 6M draft for the same model). T5-XXL with T5-small reaches 0.75 on EnDe at T=0, and LaMDA 137B with an 8B draft 0.75. Even a bigram draft gets α ≈ 0.2 for T5-XXL (0.16–0.23 on EnDe and CNNDM; only 0.05 for the small GPT-like model), and since it costs almost nothing ($c \approx 0$), by Cor. 3.9 it still helps.
- **Table 4 (A.3):** Thm. 3.8's predictions are within 0.5× of the measurements in 9 of the 12 rows. The three bigger gaps go both ways: EnDe with T5-large at T=0 (2.5× predicted, 1.7× measured) and at T=1 (2.0× vs 1.4×), and CNNDM with T5-small at T=0 (2.4× vs 3.1×). The paper attributes the larger differences to optimization differences between its implementation and the baseline, and to the i.i.d. assumption being only approximate.
- **The assumption to watch:** "we can run γ + 1 concurrent evaluations of $M_p$ in parallel without increasing the walltime" (§3.3) is true at batch size 1 on memory-bound hardware and false for a large, compute-bound batch. This is why your build's speculative speedup shrinks at high request rates, and why §6 names the extra arithmetic as a limitation: the method "is not helpful for configurations where additional computation resources are not available".

## 🏢 Internal pairing

[*2024 AMLC Tutorial: Practical Guide to Accelerating LLM Inference with Speculative Decoding*](https://broadcast.amazon.com/videos/1313373) (Broadcast) 🏢. The first part surveys SageMaker's large-model-inference containers, which build on vLLM, and the usual serving optimizations: continuous batching, quantization, chunked prefill. The second part rebuilds the case for speculation from GPU arithmetic intensity (why decode is memory-bound), walks through draft-and-verify, and covers engineering details such as capturing the draft model in CUDA graphs and using greedy drafts. The recording's transcript ends before the live demo announced at the start. Broadcast shows no duration; the transcript is about 9,700 words, so expect about an hour. Watch it after §3.

## Since then (as of December 2026)

- **Chen et al.**, [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318) (DeepMind, February 2023), found the same accept-and-resample rule independently and got a 2–2.5× decoding speedup on Chinchilla 70B. vLLM's docs cite it for the guarantee that speculative sampling is lossless up to the precision of hardware numerics.
- **Drafts stopped being separate models.** [EAGLE](https://arxiv.org/abs/2401.15077) (Li et al., 2024) drafts from the target's own second-to-top-layer features with a one-layer head (2.7–3.5× on LLaMA2-Chat 70B). [EAGLE-3](https://arxiv.org/abs/2503.01840) (2025) drops the feature-prediction loss, fuses low, middle and high-level features, and trains on its own predictions; this week's build serves its Qwen3-8B head.
- **vLLM.** The standard rejection sampler is Algorithm 1, batched; vLLM's docs list a rejection-sampler convergence test and a greedy-equality test as their losslessness checks. Its default `draft_sample_method` is `greedy`, accepting with the target's probability alone, which is still exact (question 4). The opt-in FLy verifier, by contrast, deliberately relaxes verification and is not distribution-preserving: the descendant of A.5's lenience. See the [speculative decoding docs](https://docs.vllm.ai/en/latest/features/speculative_decoding/), checked 2026-12-08.
- **Speculation under load** is the open problem in December 2026. [Cadence](https://arxiv.org/abs/2612.04294) (Gandhi and Kozyrakis, 2 Dec 2026) observes that every request in a batch waits through the same, longer verify step, while only the requests whose drafts are accepted gain from it. In one 112-request step it measured SGLang's default speculation raising throughput 13% while 26% of requests ran slower than without it, and it caps each request's delay per step. [CurveK](https://arxiv.org/abs/2612.05252) (3 Dec 2026) picks the draft length per batch by estimating the throughput curve over γ from accepted-token depths, in vLLM: §3.5 made dynamic and batched.

## Questions

1. Prove that one accept-or-resample step outputs a token distributed exactly as $p$, for any $q$. What breaks if you resample from $p$ instead of $\max(0, p - q)$ after a rejection?
2. Show that $\beta = 1 - \tfrac12\sum_x |p(x) - q(x)|$. If $q = p$, what are β and the expected tokens per pass with $\gamma = 4$?
3. The EAGLE-3 Qwen3-8B model card reports a mean acceptance length of 2.48 at 3 drafted tokens on math. Under Eq. (1)'s i.i.d. assumption, what α is that, and what speedup does Thm. 3.8 predict if $c = 0.05$?
4. vLLM drafts greedily by default, so $q$ is one-hot on the draft's argmax $\hat x$. What are the accept probability and the residual distribution, and is the output still exactly $p$?
5. With $\alpha = 0.6$ and $c = 0.1$, what does Cor. 3.9 guarantee, and what is the best γ? Why would the same draft give less at batch size 64 than at batch size 1?

<details><summary>Answers</summary>

1. Accepting $x$ happens with probability $q(x)\min(1, p(x)/q(x)) = \min(p(x), q(x))$. A rejection happens with total probability $1 - \beta$, where $\beta = \sum_x\min(p, q)$, and then $x$ is drawn from $\max(0, p - q)/(1 - \beta)$, since $\sum_x \max(0, p - q) = \sum_x (p - \min(p, q)) = 1 - \beta$. Adding the two: $\min(p, q) + \max(0, p - q) = p$. If you resampled from $p$, tokens where $q > p$ would get $\min(p, q) + (1 - \beta)p = p + (1 - \beta)p$, more than their share; the residual puts mass back only where the draft under-proposed.
2. $\min(a, b) = \tfrac{a + b - |a - b|}{2}$, so $\sum_x \min(p, q) = \tfrac{1 + 1 - \sum|p - q|}{2} = 1 - \tfrac12\sum|p - q|$ (this is Lemma 3.3). If $q = p$, then β = 1: every draft is accepted, and each pass produces $\gamma + 1 = 5$ tokens (Eq. (1) at α → 1).
3. $1 + \alpha + \alpha^2 + \alpha^3 = 2.48$ gives $\alpha \approx 0.686$. Thm. 3.8: $2.48 / (1 + 3 \times 0.05) = 2.16\times$. In practice acceptance falls with draft position, so the i.i.d. α is only a summary; the per-position counters you scrape in the build show the decline.
4. Accept with probability $\min(1, p(\hat x)/1) = p(\hat x)$. On rejection the residual is $\max(0, p - \mathbb 1_{\hat x})$: $p$ with $\hat x$ zeroed, renormalized by $1 - p(\hat x)$. Then $P(\hat x) = p(\hat x)$, and for $x \ne \hat x$, $P(x) = (1 - p(\hat x))\cdot p(x)/(1 - p(\hat x)) = p(x)$. Yes, it is exact. Any deterministic draft is a valid $q$; only α changes.
5. $(1 + 0.6)/(1 + 0.1) = 1.45\times$ at $\gamma = 1$. Searching γ gives $\gamma = 3$ at $1.67\times$ (1.63× at γ = 2, 1.65× at γ = 4). At batch size 64 a decode step is closer to compute-bound, so scoring $\gamma + 1$ positions per sequence no longer costs the same as one, which breaks Thm. 3.8's assumption. The extra arithmetic of Thm. 3.11 (here $4/2.18 = 1.84\times$ at γ = 3) then costs real time. EAGLE-3's speedup in SGLang falls from 1.81× at batch 2 to 1.38× at batch 64 (its Table 3).

</details>
