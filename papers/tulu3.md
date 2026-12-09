# Tülu 3: Pushing Frontiers in Open Language Model Post-Training

**Nathan Lambert, Jacob Morrison, Valentina Pyatkin, Shengyi Huang, Hamish Ivison et al. (Allen Institute for AI, University of Washington), 2024** · [arXiv:2411.15124](https://arxiv.org/abs/2411.15124) (v5, April 2025) · Week [w13](../weeks/w13/README.md) · Exercise: `weeks/w13/exercises.py` #6 (also drill D1)

> **Why it matters:** Tülu 3 is the most complete open post-training recipe. It releases the data, code, evaluation suite and every ablation behind models that beat the instruct versions of Llama 3.1 and Qwen 2.5. Read it as a manual: how to choose and clean SFT data, set up the loss, and evaluate honestly. Its SFT stage is what you reproduce at small scale in this week's build.

## Reading map (~1.5 h)

Section numbers and titles are copied from the paper (arXiv v5). It is 70+ pages, so this week covers the SFT parts and leaves preference tuning for Week 15 and RLVR for Week 16.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Read | The pipeline in Figure 1: data curation, SFT, preference tuning (DPO), RL with verifiable rewards |
| §2 Tülu 3 Overview: §2.1 Tülu 3 Data, §2.2 Tülu 3 Evaluation, §2.3 Tülu 3 Recipe, §2.4 Evaluation and Results | Skim | The skills targeted, the development vs unseen evaluation split, and the headline tables |
| §3 Tülu 3 Data: §3.1 Prompt Curation (§3.1.1 Sourcing from Public Datasets, §3.1.2 Synthesizing for Target Skills) | Read | Persona-driven synthesis. The precise instruction-following data covers the 25 IFEval constraint types, which you sample from in the build |
| §3.2 Prompt Decontamination | Read with a pen | The 8-gram rule that Exercise 6 implements |
| §4 Supervised Finetuning: §4.1 SFT Data (§4.1.1 From Prompts to SFT Data, §4.1.2 The Tülu 3 SFT Mix) | Read | How prompts become responses, and the final mix (Table 7: 939,344 prompts used for SFT) |
| §4.2 Key Data Experiments | Read | Table 10: what removing WildChat, safety, Persona or math data does |
| §4.3 SFT Recipe and Analyses: §4.3.1 Key Training Experiments | Read | Table 11 (hyperparameters), Table 12 (base model), Table 13 (chat templates), Table 14 (seeds and soups) |
| §4.3.2 Batch Aggregation | Read with a pen | Eqs. (1) and (2), sum vs mean loss, Figures 5–6 (drill D1) |
| §5 Preference Finetuning | Skip for now | Eqs. (3)–(6): reward modeling, RLHF, DPO and length-normalized DPO. Week 15 |
| §6 Reinforcement Learning with Verifiable Rewards | Skim | Eqs. (7)–(8) and Figure 18: reward = verifier output, no reward model. Week 16 |
| §7 Tülu 3 Evaluation Framework: §7.1 Open Language Model Evaluation System (OLMES), §7.2 Tülu 3 Evaluation Suite - Development, §7.3 Tülu 3 Evaluation Suite - Unseen (§7.3.1 New Evaluation: IFEval-OOD) | Read §7.3.1, skim the rest | Why IFEval gains can be over-fit to its 25 constraint types |
| §8 Discussions (§8.1 Scaling Tülu 3 Recipe to Llama 3.1 405B, §8.2 Insights from the Unfruitful, §8.3 Future Work) | Skim §8.2 | What didn't work, which is rare in a paper |
| App. B.2 Contamination in Public Datasets; App. B.3 Chat Template Implementation | Skim | Table 37 (contaminated public datasets) and the actual template (Figure 27) |

## The key idea in plain English

A good post-training recipe is mostly careful data work plus a few training details that are easy to get wrong:
- Decide which skills you want.
- Collect or synthesize prompts for each skill, and remove anything that overlaps your evaluations.
- Generate or collect good answers.
- Fine-tune, and test every design decision with an ablation.
- Keep a set of evaluations you never tuned on to check that you didn't fool yourself.

Two of those details matter at any scale: which template, and how the loss is averaged across a batch. **Analogy:** Tülu 3 is a cookbook written by a restaurant that also publishes its failed dishes. The ingredients (data) matter most, but the oven setting (loss aggregation, learning rate) can ruin a good dish.

## Key equations

**Loss aggregation (§4.3.2).** Two samples have $n_1$ and $n_2$ non-padding (trained) tokens, with summed token losses $l_{n_1}$ and $l_{n_2}$. Processed in one batch, the mean loss is

$$L = \frac{l_{n_1} + l_{n_2}}{n_1 + n_2} \tag{1}$$

With gradient accumulation and a per-micro-batch mean, it becomes

$$L = \frac{\frac{l_{n_1}}{n_1} + \frac{l_{n_2}}{n_2}}{2} \tag{2}$$

Eq. (1) weights every token equally, and eq. (2) every example equally. So changing the accumulation steps changes the effective weighting. A similar issue arises with cross-device averaging in distributed training. Tülu 3 uses a **sum loss** (drop the denominator and adjust the learning rate), which weights all tokens equally. A sum loss at a learning rate of 5e-6 worked best for Llama 3.0 on the Tülu 2 mix (Figure 5).

**Decontamination (§3.2; the paper doesn't number it).** A test token is matched by training instance $i$ if they share an 8-gram that contains it. The test instance overlaps $i$ if

$$\frac{|\{\text{test tokens matched by } i\}|}{|\text{test instance}|} > 0.5 \tag{§3.2}$$

with all the matches coming from the *same* $i$. A training set is considered contaminated if more than 2% of an evaluation's instances overlap it. In that case, Tülu 3 removed the dataset or the matching instances. Matching uses only the prompts (user turns) for chat data.

**Worked example.** With $n = 3$, test prompt `abcdefghij` (10 tokens) and training prompt `xxabcdefyy`, the shared 3-grams `abc` … `def` cover `a`–`f`: 6/10 = 0.6 > 0.5, so it is flagged. A second training prompt `qqqqqghijq` covers `g`–`j` (0.4) and is not flagged. Their union would cover 100%, but the rule counts each training instance separately.

## What to notice in the results

- **Table 9:** Tülu 3 8B SFT scores 72.8 on IFEval vs 42.3 for Tülu 2 8B SFT, before any preference tuning or RL.
- **Table 10:** without the Persona data, IFEval falls from 72.8 to 53.6. HumanEval drops 1.7 points, HumanEval+ 2.4 and MATH 1.4, while GSM8K rises from 76.2 to 76.8 (the text says it drops too; the table doesn't). Without safety data, the safety average falls from 93.1 to 74.7 while the rest barely moves. Targeted data moves targeted skills.
- **Table 11:** the SFT recipe is a learning rate of 5e-6 (8B) or 2e-6 (70B), a linear schedule with 3% warmup, effective batch size 128, maximum length 4,096 and 2 epochs. Full fine-tuning, not LoRA.
- **Table 13:** five chat templates land within 1.4 points of each other on average, so consistency matters more than the choice.
- **Table 14:** SFT varies noticeably across seeds, and the best model soup doesn't reliably beat the best single seed. Run more than one seed.
- **Figures 5–6:** sum loss beats mean loss at most learning rates, and more than 2 epochs didn't help.

## 🏢 Internal pairing

No Amazon reading-group recording of Tülu 3 was found (searched Broadcast and the wiki on 2026-12-08). The closest internal talk on the same subject, a production post-training recipe built around data quality, feedback and evaluation, is [PoA Talk: Transforming Knowledge into Wisdom: Rufus and The Art of LLM Post-Training](https://broadcast.amazon.com/videos/1499366) 🏢 (about 45–50 minutes). Watch it after §3–4 and compare its priorities with Tülu 3's.

## Since then (as of December 2026)

- **OLMo 2** ([arXiv:2501.00656](https://arxiv.org/abs/2501.00656)) and **Olmo 3** ([arXiv:2512.13961](https://arxiv.org/abs/2512.13961), December 2025) reuse and extend the Tülu 3 recipe on fully open base models. RLHF Book ch. 4 reports that Olmo 3's SFT runs at 5–8 × 10⁻⁵ with sequence packing, against OLMo 2's 1 × 10⁻⁵.
- **The RLHF Book** by Nathan Lambert, Tülu 3's first author ([rlhfbook.com](https://rlhfbook.com/), in print from Manning since July 2026) turns this pipeline into a textbook. Chapter 4 is instruction fine-tuning.
- **Loss normalization in the libraries:** Hugging Face `Trainer` and TRL now normalize by the global number of trained tokens in an accumulated batch (`num_items_in_batch`), which is eq. (1) under accumulation. TRL 1.19 also adds the template's end-of-turn token to `generation_config.eos_token_id`.
- **Post-Training Science for Supervised Fine-Tuning** ([arXiv:2609.01244](https://arxiv.org/abs/2609.01244), September 2026) sweeps one SFT lever at a time across Qwen3 and Llama models: learning rate, batch size, LoRA vs full, rank and α, and epochs.

## Questions

1. Write eqs. (1) and (2) for a batch split into $K$ micro-batches. What weight does one token get in each, and when are they equal?
2. Why does Tülu 3 use a sum loss, and what must change when you switch from mean to sum?
3. State the decontamination rule precisely. Why does "the same training instance" matter, and why match on prompts only?
4. Table 10 removes the Persona data and IFEval falls by 19 points. What does that tell you about where IFEval gains come from, and what does §7.3.1 do about it?
5. Table 13 compares chat templates. Why can't you change the template between SFT and inference, even though the choice of template barely matters?

<details><summary>Answers</summary>

1. With $n_b$ trained tokens and summed loss $l_b$ in micro-batch $b$, and $N = \sum_b n_b$: eq. (1) is $\sum_b l_b / N$, a weight of $1/N$ per token. Eq. (2) is $\frac1K\sum_b l_b/n_b$, a weight of $1/(K n_b)$ for a token in micro-batch $b$. They agree only when every $n_b = N/K$. With variable-length answers they never do, and tokens in micro-batches with few trained tokens are over-weighted.
2. A sum loss weights every token equally whatever the batching, accumulation or number of devices, because there is no denominator to get wrong. The gradient's scale then grows with the number of trained tokens per step, so the learning rate must be retuned. Tülu 3 found 5e-6 best with a sum loss, and keeping a fixed tokens-per-step budget keeps it stable. The alternative is a mean over the step's global token count, as in the build and in TRL.
3. A test token is matched by training instance $i$ if they share an 8-gram containing that token. The test instance overlaps $i$ if more than 50% of its tokens are matched by that same $i$. A training dataset is contaminated if more than 2% of an evaluation's instances overlap it. "The same instance" stops many partial, unrelated matches (shared boilerplate like "Answer the following question") from adding up to a false positive. Prompts only, because training completions are often regenerated by language models (the paper's reason), so they rarely match an evaluation's text even when the prompt was copied. The prompt is what carries over, and a model that trained on a test prompt has effectively seen the test.
4. Most of the IFEval gain comes from data that targets IFEval's 25 constraint types. That is real skill but also fit to the benchmark's taxonomy. §7.3.1 builds IFEval-OOD, with constraints outside those 25, to measure how much of the skill generalizes. Report both kinds of evaluation when you train on targeted synthetic data.
5. The template defines what the model sees at every position. At inference the model must see exactly the token patterns it trained on (the same role headers, newlines and end-of-turn token), or it is out of distribution and may not stop. The choice among sensible templates barely matters (51.6–53.0 in Table 13), but a mismatch between training and inference does. The build measures this by evaluating the adapter without its template.

</details>
