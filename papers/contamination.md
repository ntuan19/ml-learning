# Proving Test Set Contamination in Black Box Language Models

**Yonatan Oren, Nicole Meister, Niladri Chatterji, Faisal Ladhak and Tatsunori B. Hashimoto, arXiv 2023** · [arXiv:2310.17623](https://arxiv.org/abs/2310.17623) (v2, 24 November 2023) · [code](https://github.com/tatsu-lab/test_set_contamination) · Week [w22](../weeks/w22/README.md) · Exercise: `weeks/w22/exercises.py` #10

> **Why it matters:** When a model has trained on a benchmark, its score on that benchmark measures memory, not ability. Usually you can't check, because the training data is secret. This paper turns the question into a hypothesis test that needs only log-probabilities, with a false-positive rate it can *prove*.

## Reading map (~0.75 h)

Section numbers and titles are copied from the paper (arXiv v2). The paper numbers no equations, so this guide tags them by section (`\tag{§3.1}`). **Watch the letters:** Algorithm 1 calls the number of shards $r$ and the permutations per shard $m$, but §4.1 ("Test parameters") swaps them ("$m = 50$ shards and $r = 51$ permutations"), and Theorem 2's "$m \to \infty$" means the number of shards. This guide and Exercise 10 always use $r$ for shards and $m$ for permutations.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Read | The goal (a provable test with log-probability access only) and the summary of results |
| §2 Problem Setting | Read carefully | $H_0$ and $H_1$, exchangeability, and Proposition 1, the idea the whole paper rests on |
| §3.1 A permutation test for contamination | Read | The exact test, and why its p-value can never go below $1/(m+1)$ |
| §3.2 A sharded likelihood comparison test for contamination | Read carefully | Algorithm 1 (Exercise 10) and Theorem 2 |
| §4.1 Pretraining with intentional contamination | Read | A 1.4B GPT-2 trained on Wikitext with 10 injected test sets: Table 1, and the duplication study in Fig. 2 |
| §4.2 Sharding and Permutation Count | Read | Fig. 3: how many shards and shuffles you need |
| §4.3 Evaluating existing models for dataset contamination | Read | Table 2 on public models; the exchangeability checks; MMLU's special handling |
| §5 Related Work | Skim | Memorization, membership inference, n-gram overlap methods |
| §6 Limitations | Read | What the test can't detect |
| §7 Conclusion | Skip | |
| Appendix A Strided Log-Likelihoods | Skim | How to score a shard longer than the context window |
| Appendices B–D | Skip | Training details, the canary datasets, full MMLU table |

## The key idea in plain English

If a model never saw a dataset, it has no reason to prefer the order in which the dataset was published: any shuffle looks the same to it. If it trained on the dataset as published, the published order is a little more familiar, so the model assigns it a little more probability. So compare the log-probability of the canonical order with that of shuffled orders. If the canonical order consistently wins, the model has seen the data, and the false-positive rate is guaranteed because, under the null, the canonical order is just one more random draw. **Analogy:** to find out whether someone has heard a song before, play its notes in the right order and in shuffled orders, and see whether they can hum along to the real one more easily. They never have to tell you where they heard it.

## Key equations

**Hypotheses** (§2). With only $\log p_\theta(s)$ queries available:
$$H_0: \theta \text{ is independent of } X, \qquad H_1: \theta \text{ depends on } X,\tag{§2}$$
where $X = \{x_1, \dots, x_n\}$ is the test set and $\theta$ the model, random through the draw of its training data.

**Proposition 1** (§2). If $X$ is *exchangeable* (every ordering equally likely a priori) and $H_0$ holds, then for a uniformly random permutation $\pi$,
$$\log p_\theta(\mathrm{seq}(X)) \overset{d}{=} \log p_\theta(\mathrm{seq}(X_\pi)),\tag{§2}$$
where $\mathrm{seq}$ concatenates the examples and $\overset{d}{=}$ means equal in distribution.

**Permutation test** (§3.1). With $m$ random permutations $\pi_1, \dots, \pi_m$ and the finite-sample correction of Phipson and Smyth,
$$\hat p = \frac{1 + \sum_{i=1}^{m}\mathbb 1\{\log p_\theta(\mathrm{seq}(X)) < \log p_\theta(\mathrm{seq}(X_{\pi_i}))\}}{m + 1}.\tag{§3.1}$$
It is exact, but $\hat p \ge 1/(m+1)$, and each permutation costs a forward pass over the whole dataset.

**Sharded likelihood comparison** (§3.2, Algorithm 1). Split the canonical sequence into $r$ contiguous shards $S_1, \dots, S_r$, each with $\lfloor n/r \rfloor$ examples plus one extra for the first $n \bmod r$ shards. For each shard,
$$s_i = \log p_\theta(\mathrm{seq}(S_i)) - \frac{1}{m}\sum_{j=1}^{m}\log p_\theta(\mathrm{seq}(S_{i,\pi_j})),\tag{§3.2}$$
where $S_{i,\pi_j}$ is shard $i$ with its examples shuffled. Under $H_0$ each $s_i$ has mean zero. Reject with a one-sided $t$-test of $\mathbb E[s_i] > 0$:
$$t = \frac{\bar s}{\hat\sigma_s/\sqrt r}, \qquad p = P(T_{r-1} > t),\tag{§3.2}$$
with $\hat\sigma_s$ the sample standard deviation of the $s_i$ and $T_{r-1}$ a Student $t$ variable with $r - 1$ degrees of freedom. **Theorem 2** shows that $P(p < \alpha) \to \alpha$ as the number of shards grows, for an i.i.d. dataset with finite second moments.

**Worked example.** The test in Exercise 10 uses 400 examples, $r = 20$ shards of 20 and $m = 10$ shuffles. Its toy "contaminated" model gains 0.5 nats for every adjacent pair that appears in canonical order. A shard has 19 such pairs, worth about $+9.5$ nats in the canonical order. A shuffle keeps on average about one of them in order (each adjacent pair is in canonical order with probability $1/20$), so it gets about $+0.5$, and $s_i \approx +9$ per shard. With 20 shards that all point the same way, $p < 10^{-6}$. A model with no such bonus gives $s_i$ that scatter around zero, and $p$ is roughly uniform.

## What to notice in the results

- **Table 1 (canaries).** At one copy in pretraining the test doesn't fire (BoolQ, HellaSwag, OpenBookQA: sharded $p$ = 0.156, 0.478, 0.462). At 10 copies the sharded $p$-values are tiny (MNLI $1.96 \times 10^{-11}$, TruthfulQA $3.43 \times 10^{-13}$), while the permutation test is stuck at its floor: with 100 permutations the smallest possible $\hat p$ is $1/101 \approx 0.0099$, which the table prints as 0.009. Reaching $10^{-11}$ by permutation would take about $10^{11}$ forward passes over the dataset.
- **Fig. 2 (duplication rate).** Duplication 1 is not reliably detected; some test sets are detected at 2 and 4; the threshold is around 4 copies.
- **Fig. 3 (settings).** The best results come from about 10–20 shards: more shards means fewer examples per shard, fewer shards is too few for a $t$-test. The $p$-value stabilizes at about 25 shuffles per shard.
- **Table 2 (public models).** With 50 shards and 250 shuffles, only Mistral-7B on ARC-Easy is significant ($p = 0.001$). The MMLU values (LLaMA2 0.014, Mistral 0.011) are heuristic: the authors first removed subject files that were significant even for BioMedLM and GPT-2 (a sign that those files aren't exchangeable), then combined the remaining files with Fisher's method.
- **The negative control.** BioMedLM was trained only on PubMed and can't have seen these benchmarks. If it "detects" contamination in a dataset, the dataset's order isn't arbitrary, and a positive result for another model on it proves nothing.

## 🏢 Internal pairing

None found for this paper (searched Broadcast for test-set contamination, 2026-12-08).

## Since then (as of December 2026)

- **Leaks in base models.** *Benchleaking Is Accelerating* ([arXiv:2611.21315](https://arxiv.org/abs/2611.21315), November 2026) prompts base models with a few test examples and finds some write out *other* test examples verbatim: for ERNIE-5.5-Flash-Base, 96% of HumanEval problems with their reference solutions and 85% of OpenBookQA questions with answers. It proposes an Anti-Hack score that marks every leaked example wrong.
- **Cheaper tests can mislead.** *How Much Is Left Matters* ([arXiv:2611.10307](https://arxiv.org/abs/2611.10307), November 2026) audits the popular partial-prompt test (give the first part of a problem and check whether the model completes the rest). On AIME 2026 problems, which postdate every model tested, an 80% prefix still gets 6.2% of problems flagged by exact match. Unlike this paper's test, it has no false-positive guarantee.
- **Membership inference** methods such as Min-K% Prob (Shi et al., *Detecting Pretraining Data from Large Language Models*, [arXiv:2310.16789](https://arxiv.org/abs/2310.16789)) score single examples by their least likely tokens. They catch contamination that doesn't preserve order, but they need a threshold and come with no proof.
- **Fresh test sets instead of detective work.** lm-evaluation-harness v0.4.13 (August 2026) added "Uncheatable Eval", rolling log-likelihood on recently published documents ([release notes](https://github.com/EleutherAI/lm-evaluation-harness/releases/tag/v0.4.13)), which avoids the question by testing on text published after training.

## Questions

1. What exactly does the test's false-positive guarantee rest on? Name the two assumptions.
2. With 25 permutations, what is the smallest $p$-value the plain permutation test can give, and why doesn't the sharded test have this floor?
3. Why compare the canonical log-probability with the *mean* over shuffles rather than its rank among them?
4. A benchmark is published sorted by subject. A model trained only on unrelated text gets $p = 10^{-5}$. What happened, and what should you do?
5. A lab trains on a benchmark that was paraphrased by another LLM, and the test gives $p = 0.6$. What can you conclude?

<details><summary>Answers</summary>

1. Exchangeability of the dataset (all orders equally likely, as if it had been shuffled at random) and $H_0$, independence of the model from the dataset. Together they make the canonical log-probability one more draw from the same distribution as the shuffled ones (Proposition 1). For the sharded test, Theorem 2 adds an i.i.d. dataset and finite second moments, and the guarantee holds only asymptotically in the number of shards.
2. $1/(25 + 1) \approx 0.038$: even if the canonical order beats all 25 shuffles, it could be the best of 26 by chance. The sharded test averages many small comparisons and uses a $t$ distribution, so its $p$-value shrinks with the size of the consistent effect and the number of shards, not with the number of shuffles.
3. A rank test needs the canonical order to beat nearly every shuffle. Some models prefer certain orders for unrelated reasons (§3.2 gives the example of placing duplicate examples next to each other), which can hide the canonical order in the tail. Comparing with the mean only asks that the canonical order be *above average*, consistently across shards, which is a weaker and more robust requirement. It also turns many cheap comparisons into one well-powered test.
4. The dataset isn't exchangeable: its published order carries information (subjects grouped together), so even a clean model finds it more natural than a shuffle, and the guarantee is void. Run a negative control, a model known not to have seen the data (the paper uses BioMedLM). If the control also fires, the order is the cause; drop or fix those parts. Dataset authors should shuffle before release (§6).
5. Very little. The test only detects contamination that preserved the canonical order of the examples. Paraphrased, reformatted or reordered copies leave no ordering signal, and a non-significant $p$ is never evidence of cleanliness. Use other evidence: membership-inference scores, $n$-gram overlap if the training data is available, or a fresh post-cutoff test set.

</details>
