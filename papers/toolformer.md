# Toolformer: Language Models Can Teach Themselves to Use Tools

**Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, Roberta Raileanu, Maria Lomeli, Luke Zettlemoyer, Nicola Cancedda and Thomas Scialom, NeurIPS 2023** · [arXiv:2302.04761](https://arxiv.org/abs/2302.04761) · Week [w21](../weeks/w21/README.md) · Exercise: `weeks/w21/exercises.py` #7 (`toolformer_weights`, `toolformer_loss`, `toolformer_keep`)

> **Why it matters:** Toolformer is the first clean answer to "where does tool-use training data come from?": let the model propose API calls, run them, and keep only the calls that make the following text easier to predict. That self-supervised filter is the ancestor of every "keep the trajectories that helped" recipe used to train 2026 tool-using models.

## Reading map (~1.25 h)

Section numbers and titles are copied from the paper (arXiv v1). The paper numbers none of its equations, so this guide tags them by section (`§2`, `§4.1`).

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Fig. 1, Fig. 2 | Study | Fig. 2 is the whole method: sample calls, execute them, filter them by loss |
| §1 Introduction | Skim | The five goals: self-supervised, general, the model decides when and how |
| §2 Approach (Sampling API Calls, Executing API Calls, Filtering API Calls, Model Finetuning, Inference) | Read carefully | Every equation below. Exercise 7 implements the filter |
| §3 Tools | Read | Question answering, calculator, Wikipedia search (BM25 over KILT Wikipedia: the retriever of this week's build), machine translation, calendar |
| §4.1 Experimental Setup | Read | GPT-J on a CCNet subset, the weights $w_t$, the thresholds; finetuning with batch size 128 and learning rate 1e-5 |
| §4.2 Downstream Tasks (§4.2.1 LAMA to §4.2.5 Temporal Datasets) | Read 4.2.1–4.2.2, skim the rest | Table 3 (LAMA) and Table 4 (math) are the wins; §4.2.3–4.2.5 show where tools help less |
| §4.3 Language Modeling | Skim | Table 8: API-call finetuning does not hurt perplexity when calls are off |
| §4.4 Scaling Laws | Read | Fig. 4: tool use only pays off from about 775M parameters |
| §5 Analysis (Decoding Strategy, Data Quality) | Read | Table 9: the top-k trick at inference; Table 10: examples sorted by $L^- - L^+$ |
| §6 Related Work | Skip | |
| §7 Limitations | Read | No chained calls, no interactive use, prompt sensitivity, sample inefficiency, cost-blind |
| Appendix A API Details (its preamble), A.1 Implementation, A.2 Prompts | Skim | The default and per-tool thresholds (in Appendix A's opening paragraph), then the annotation prompts |

## The key idea in plain English

You want a model that inserts `[Calculator(400/1400)→0.29]` into its own text exactly where a calculation helps, but nobody has labeled where that is. So you ask the model itself: use a few-shot prompt to propose candidate calls at the positions where the model already thinks a call might start, run them, and then *measure* whether the result helps. "Helps" has a precise meaning: given the call and its result, the next few tokens of the real text become more likely, by a margin, than with no call or with the call but no result. Keep only those, finetune on the text with the surviving calls spliced in, and the model learns when and how to call tools from its own feedback. **Analogy:** a student allowed to bring a calculator to an exam marks which steps of last year's worked solutions the calculator would have made easier, *checks* each mark by redoing the step, and studies only from the marks that checked out.

## Key equations

**Linearized calls** (§2). For a call $c = (a_c, i_c)$ with API name $a_c$ and input $i_c$, and a result $r$:

$$e(c) = \texttt{<API>}\, a_c(i_c)\, \texttt{</API>},\qquad e(c, r) = \texttt{<API>}\, a_c(i_c) \rightarrow r\, \texttt{</API>}\tag{§2}$$

where in practice `<API>`, `</API>` and `→` are the existing tokens "[", "]" and "->", so no vocabulary change is needed.

**Sampling positions** (§2). For text $x = x_1, \dots, x_n$ and the annotation prompt $P(x)$:

$$p_i = p_M(\texttt{<API>} \mid P(x), x_{1:i-1}),\qquad I = \{\, i \mid p_i > \tau_s \,\}\ \text{(top } k \text{ only)}\tag{§2}$$

where $p_M$ is the model's next-token probability and $\tau_s$ the sampling threshold. At each $i \in I$ the model samples up to $m$ calls.

**The weighted loss** (§2):

$$L_i(z) = -\sum_{j=i}^{n} w_{j-i} \cdot \log p_M(x_j \mid z, x_{1:j-1})\tag{§2}$$

where $z$ is a prefix put *in front of the whole text* (footnote 3: inserting it mid-text would disrupt a model that has never seen calls inside text), and $w$ weights the tokens right after position $i$ most.

**The filter** (§2):

$$L_i^+ = L_i(e(c_i, r_i)),\qquad L_i^- = \min\big(L_i(\varepsilon),\ L_i(e(c_i, \varepsilon))\big),\qquad \text{keep iff } L_i^- - L_i^+ \ge \tau_f\tag{§2}$$

where $\varepsilon$ is the empty sequence. The second term of the min matters: the call *without* its result must not already explain the text. A call that merely restates the question ("What is the capital of France?") lowers the loss of "Paris" by itself; only the *result* should earn the credit.

**The weights** (§4.1):

$$w_t = \frac{\tilde w_t}{\sum_{s \in \mathbb{N}} \tilde w_s},\qquad \tilde w_t = \max(0,\ 1 - 0.2\, t)\tag{§4.1}$$

so with $t = 0, 1, 2, \dots$ the raw weights are $1, 0.8, 0.6, 0.4, 0.2, 0, \dots$, their sum is 3, and $w = (1/3, 4/15, 1/5, 2/15, 1/15, 0, \dots)$: only the next five tokens count. Defaults: $\tau_s = 0.05$, $\tau_f = 1.0$, $k = 5$ positions, $m = 5$ calls per position; for the calculator and translation tools $\tau_s = 0$, $k = 20$, $m = 10$ and $\tau_f = 0.5$, because useful calls are rare (Appendix A, before A.1).

**Worked example.** Three tokens remain after position $i$, so $w = (1/3, 4/15, 1/5)$. Their log-probabilities are $(-4.0, -2.0, -1.0)$ with no call, $(-3.8, -2.0, -1.0)$ with the call but no result, and $(-0.5, -1.5, -1.0)$ with call and result. Then $L(\varepsilon) = 4/3 + 8/15 + 1/5 = 2.067$, $L(e(c,\varepsilon)) = 3.8/3 + 8/15 + 1/5 = 2.000$, $L^+ = 0.5/3 + 6/15 + 1/5 = 0.767$, so $L^- = 2.000$ and $L^- - L^+ = 1.233 \ge 1.0$: keep the call.

## What to notice in the results

- **Table 4** (math, accuracy): GPT-J 7.5 / 5.2 / 9.9 on ASDiv / SVAMP / MAWPS; Toolformer **40.4 / 29.4 / 44.0**; GPT-3 (175B) 14.0 / 10.0 / 19.8. A 6B model (GPT-J; the paper's text says 6.7B parameters) with a calculator beats a 175B model without one, and it calls the calculator on 97.9% of the examples. Note "Toolformer (disabled)" at 14.8 / 6.3 / 15.0: training on calls and their results also improved the model's own arithmetic.
- **Table 2** counts the surviving calls per tool at $\tau_f \in \{0.5, 1.0, 2.0\}$: at $\tau_f = 1.0$, 60,974 Wikipedia-search calls but only 994 calculator calls. The filter is strict, which is why the rare tools get looser thresholds.
- **Fig. 4** (§4.4): with GPT-2-sized models (124M to 1.6B) the gap between tools and no tools opens only at about 775M parameters. Small models cannot use what the tool returns.
- **Table 9** (§5): at inference the model calls a tool if `<API>` is among its top $k$ tokens, not only when it is the top token. With $k = 1$ (greedy) it calls an API on 40.3% of T-REx and 8.5% of WebQS examples; with $k = 10$, on 98.1% and 100%. Tool use is a decoding decision too.
- **§7 Limitations**: one call per position and no chaining (the output of one tool cannot feed another), no interaction (no follow-up search), sensitivity to the exact wording of the input, many documents needed per useful calculator call, and no notion of a tool's cost. ReAct-style agents and RL training address exactly these.

## 🏢 Internal pairing

[Broadcast: *Augmented Language Modelling*](https://broadcast.amazon.com/videos/908504) 🏢, an LMAI Reading Group session (October 2023) on REALM and Toolformer; Toolformer, including the sampling and loss-based filtering, takes roughly the second half. Broadcast shows no duration; the transcript is about 11,000 words, roughly 80 minutes (searched and opened 2026-12-08).

## Since then (as of December 2026)

- **Native function calling.** Commercial models are now trained (with supervised data and RL) to emit structured tool calls against JSON Schemas supplied at request time, so tools no longer need to be baked in at training time. MCP (notes §4) standardizes how those tools are described and served.
- **Interactive tool use.** ReAct ([papers/react.md](react.md)) and its descendants interleave many calls with reasoning, fixing §7's "no chaining, no interaction". [Search-R1](https://arxiv.org/abs/2503.09516) (2025) learns when to search with outcome-based RL instead of Toolformer's per-call loss filter.
- **Code instead of calls.** [The Bitter Lesson of Tool Calling](https://arxiv.org/abs/2608.06370) (Patel et al., Aug 2026) finds programmatic tool calling (the model writes code that calls tools) at least as good as JSON tool calls for 11 of 14 models on BFCL v4. Toolformer's calculator becomes a sandboxed Python call.
- **Benchmarks of tool use.** [τ-bench](https://arxiv.org/abs/2406.12045) (2024) tests tool use in conversations with policies and reports reliability as pass^k (Exercise 1), a far harder bar than Toolformer's single-call tasks.

## Questions

1. Why is $L_i^-$ a minimum over two losses? Construct a call that would pass the filter if $L_i^- = L_i(\varepsilon)$ but should not.
2. Why prepend $e(c, r)$ to the whole text instead of inserting it at position $i$? What changes after finetuning?
3. Compute $w_0, \dots, w_6$. Why does the normalizer not change when fewer than five tokens remain?
4. Why do the calculator and translation tools use $\tau_s = 0$, larger $k$ and $m$, and a lower $\tau_f$?
5. Toolformer (disabled) beats GPT-J on math (Table 4) although it makes no calls. Give a plausible reason, and say what this means for evaluating tool use.

<details><summary>Answers</summary>

1. The call without its result must not already explain the continuation. With text "The capital of France is Paris", the call `QA("What is the capital of France?")` puts "France" and "capital" in the prefix and may raise the probability of "Paris" a little even with an empty result. With $L^- = L(\varepsilon)$ that gain would count; with the min, only the extra gain from the *result* "Paris" counts. The min credits information the tool returned, not the act of writing a call.
2. The model has never seen API calls in the middle of text, so a call inserted mid-sentence would hurt its predictions for reasons that have nothing to do with the call's usefulness (footnote 3). A prefix looks like ordinary context. After finetuning on $C^*$, the calls do appear at position $i$, spliced in as $x_{1:i-1}, e(c_i, r_i), x_{i:n}$, and the model learns to produce them there.
3. $\tilde w = (1, 0.8, 0.6, 0.4, 0.2, 0, 0)$, so $w = (1/3, 4/15, 1/5, 2/15, 1/15, 0, 0)$. The sum in the normalizer runs over all of $\mathbb{N}$, not over the tokens present, so it is always 3. Near the end of the text the weights simply sum to less than 1, which makes calls there harder to keep: reasonable, since there is less text for them to help.
4. Useful calls are rare for these tools: few web documents contain arithmetic or foreign phrases where a call helps. With the defaults almost nothing survives (Table 2: 994 calculator calls at $\tau_f = 1.0$), so the paper samples at every position with more candidates and accepts a smaller loss reduction to get enough training examples.
5. Finetuning on calls *and their results* ("400/1400 → 0.29") is training data for arithmetic itself, so the model's internal arithmetic improved. For evaluation it means you must separate "the model uses the tool well" from "training on tool traces changed the model": compare with calls disabled, and report how often the tool is called (97.9% here) and how accurate the answers are when it is and is not called (the AC and NC columns of Table 9).

</details>
