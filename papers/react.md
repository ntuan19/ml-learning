# ReAct: Synergizing Reasoning and Acting in Language Models

**Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan and Yuan Cao, ICLR 2023** · [arXiv:2210.03629](https://arxiv.org/abs/2210.03629) · Week [w21](../weeks/w21/README.md) · Exercise: `weeks/w21/exercises.py` #2 (`parse_react_step`); the build's agent loop is ReAct with native tool calls

> **Why it matters:** ReAct is the agent loop. Let the model write a thought, then an action, then read the observation, and repeat. Almost every 2026 agent harness, from mini-swe-agent to Claude Code, is this loop with better tools, structured tool calls instead of text parsing, and context management around it.

## Reading map (~1.5 h)

Section numbers and titles are copied from the paper (arXiv v3). The paper numbers none of its equations, so this guide tags its formalism by section (`§2`).

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Fig. 1 | Study | Four ways to answer one HotpotQA question (Standard, CoT, Act-only, ReAct) and two ALFWorld runs: the whole paper in one figure |
| §1 Introduction | Skim | The claim: reasoning helps acting (plans, exceptions) and acting helps reasoning (facts instead of hallucinations) |
| §2 ReAct: Synergizing Reasoning + Acting | Read carefully | The formalism below: an action space augmented with language. Half a page |
| §3 Knowledge-Intensive Reasoning Tasks: §3.1 Setup, §3.2 Methods | Read | The Wikipedia API with three actions (search, lookup, finish), the prompts, and the CoT-SC backoff rules |
| §3.3 Results and Observations | Read | Table 1 (EM and accuracy), Table 2 (failure modes), Fig. 2 (scaling with CoT-SC samples), Fig. 3 (finetuning) |
| §4 Decision Making Tasks | Skim | ALFWorld and WebShop: sparse thoughts in long action sequences; Table 3, Table 4 |
| §5 Related Work | Skim | |
| §6 Conclusion | Skim | Includes the limits: input length, few-shot prompting, the need for finetuning |
| Appendix A.1 GPT-3 Experiments | Read | Table 5: the method transfers to another model family |
| Appendix C.1 HotpotQA (prompts) | Read | The exact text format Exercise 2 parses |
| Appendix E.1 Success and Failure Modes Analysis | Skim | Examples behind Table 2 |

## The key idea in plain English

Chain-of-thought lets a model reason, but only from what it remembers, so it confidently reasons from false facts. An action-only agent can look facts up, but it has nowhere to plan, so it forgets what it was doing. ReAct lets the model do both in one stream: a thought ("I need the birth year of the director, so search the director next"), an action (`Search[Scott Derrickson]`), and the observation the environment returns. The thought changes nothing in the world; it only updates the model's own context, so the next action is better chosen. **Analogy:** a detective's notebook. The detective writes "the alibi depends on the train schedule" (a thought), then calls the station (an action), then writes down what the station said (the observation). Without the notebook the detective repeats calls; without the phone the detective invents the schedule.

## Key equations

**The agent and its context.** At step $t$ the agent sees an observation $o_t \in \mathcal{O}$ and takes an action $a_t \in \mathcal{A}$ from a policy conditioned on the whole history:

$$a_t \sim \pi(a_t \mid c_t),\qquad c_t = (o_1, a_1, \dots, o_{t-1}, a_{t-1}, o_t)\tag{§2}$$

where $\mathcal{O}$ is the set of possible observations (search results, page text), $\mathcal{A}$ the environment's actions (`search[entity]`, `lookup[string]`, `finish[answer]`) and $c_t$ the context: everything seen and done so far.

**The augmented action space.** ReAct lets the policy also emit language:

$$\hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L},\qquad \hat a_t \in \mathcal{L}\ \Rightarrow\ c_{t+1} = (c_t, \hat a_t)\ \text{and no observation}\tag{§2}$$

where $\mathcal{L}$ is the space of all strings. A thought $\hat a_t$ costs nothing in the environment; it only extends the context. With a frozen LLM, $\pi$ is the model's next-token distribution, prompted with a few human-written trajectories (6 for HotpotQA, 3 for FEVER).

**Worked trajectory** (format of Appendix C.1, shortened):

```
Question: Were Scott Derrickson and Ed Wood of the same nationality?
Thought 1: I need to search Scott Derrickson and Ed Wood, find their nationalities.
Action 1: Search[Scott Derrickson]
Observation 1: Scott Derrickson (born July 16, 1966) is an American director, ...
Thought 2: Scott Derrickson is American. I need to search Ed Wood next.
Action 2: Search[Ed Wood]
Observation 2: Edward Davis Wood Jr. (October 10, 1924 - December 10, 1978) was an American filmmaker...
Thought 3: Both are American, so the answer is yes.
Action 3: Finish[yes]
```

The harness generates until it sees `Observation`, parses the action (Exercise 2), runs it, appends the real observation, and prompts again. A model that keeps writing invents its own observation; the parser must throw that away.

**The backoff rules (§3.2).** ReAct → CoT-SC: if ReAct does not finish within 7 steps (HotpotQA) or 5 (FEVER), fall back to self-consistency (21 CoT samples at temperature 0.7, majority vote). CoT-SC → ReAct: if the majority answer gets fewer than $n/2$ of the $n$ votes, the model's memory is unsure, so ask the tools.

## What to notice in the results

- **Table 1** (PaLM-540B prompting, HotpotQA exact match / FEVER accuracy): Standard 28.7 / 57.1, CoT 29.4 / 56.3, CoT-SC 33.4 / 60.4, Act 25.7 / 58.9, ReAct 27.4 / 60.9, CoT-SC → ReAct 34.2 / 64.6, ReAct → CoT-SC **35.1** / 62.0; the supervised state of the art was 67.5 / 89.5. Read it honestly: on HotpotQA, ReAct alone is *below* CoT. The win is the combination, and the grounded, inspectable trajectories.
- **Table 2** is the reason to read the paper. Of ReAct's failures, 47% are reasoning errors (including repeating the same thought and action in a loop) and 23% are uninformative searches; hallucination causes 0% of them, against 56% of CoT's failures. False positives (a correct-looking answer with a wrong trajectory) are 6% for ReAct and 14% for CoT. Tools fix knowledge; they do not fix reasoning or search skill.
- **Fig. 3**: finetuned on 3,000 ReAct trajectories, PaLM-8B ReAct beats every PaLM-62B prompting method, and PaLM-62B finetuned beats every 540B prompting method. Learning *how* to search transfers; finetuning on Standard or CoT outputs only teaches the model to memorize (possibly hallucinated) facts.
- **§4**: on ALFWorld the best ReAct trial reaches 71% success against 45% for Act and 37% for BUTLER; on WebShop ReAct improves the success rate by 10 points absolute over the previous best. Sparse thoughts in a long action sequence help planning and tracking.
- Footnote 4 notes that the repetitive loops may partly come from greedy decoding. Your build agent at temperature 0 will loop the same way: a step limit is not optional.

## 🏢 Internal pairing

[Broadcast: *ReAct: Synergizing Reasoning and Acting in Language Models*](https://broadcast.amazon.com/videos/1738592) 🏢, a paper-reading presentation that walks through the §2 formalism, the HotpotQA and FEVER setup and the ALFWorld prompts. Broadcast shows no duration; the transcript is about 4,000 words, roughly 30 minutes (searched and opened 2026-12-08).

## Since then (as of December 2026)

- **Native tool calling replaced text parsing.** Providers now return structured `tool_calls` with JSON arguments that a schema constrains, so "Action 3: Search[...]" became a typed function call and the "Thought" moved into the model's own reasoning tokens. The loop itself is unchanged: Anthropic's [*Building effective agents*](https://www.anthropic.com/research/building-effective-agents) (Dec 2024) defines an agent as an LLM "using tools based on environmental feedback in a loop".
- **Agent-computer interfaces.** [SWE-agent](https://arxiv.org/abs/2405.15793) (Yang et al., NeurIPS 2024, same group) showed that the *tools* matter as much as the prompt: a search/edit interface built for the model raised SWE-bench resolution far above a raw shell. [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent), this week's code reading, then showed that a short ReAct loop (the agent class is under 200 lines) with bash as its only tool is competitive once models are strong.
- **Learning to search with RL.** [Search-R1](https://arxiv.org/abs/2503.09516) (Jin et al., 2025) trains the model to interleave reasoning and search with outcome rewards: on HotpotQA with Qwen2.5-7B its exact match reaches 0.433 (base) against 0.299 for one-shot RAG and 0.133 for IRCoT (Table 2). The paper's Fig. 3 finding (finetuned trajectories beat prompting) taken to its conclusion.
- **Reliability.** [τ-bench](https://arxiv.org/abs/2406.12045) (Yao et al., 2024) measures what Table 2 hinted at: agents that succeed once often fail on a retry, so it reports pass^k (Exercise 1).
- **Context is the bottleneck.** ReAct appends every observation forever. 2026 harnesses clear old tool results, compact transcripts and keep notes (notes §5); [Cache Engineering for Agents](https://arxiv.org/abs/2610.28577) (Fu et al., Oct 2026) measures these choices against prompt-cache cost.

## Questions

1. Write the ReAct policy in the §2 notation. What does a thought change, and what does it not change?
2. Why does the harness stop generation at "Observation"? What happens if it doesn't?
3. Table 1 shows ReAct at 27.4 EM and CoT at 29.4 on HotpotQA. Give two reasons from Table 2 for ReAct losing, and explain why the paper still recommends it.
4. State both backoff rules of §3.2. Why is "the majority answer has fewer than n/2 votes" a reasonable signal for calling tools?
5. Appendix A.1 reports 30.8 EM on HotpotQA for ReAct with GPT-3 (text-davinci-002) against 29.4 for PaLM-540B. What should make you careful when comparing this with Table 1's 27.4?

<details><summary>Answers</summary>

1. $a_t \sim \pi(a_t \mid c_t)$ with $c_t = (o_1, a_1, \dots, o_t)$ and $a_t \in \hat{\mathcal{A}} = \mathcal{A} \cup \mathcal{L}$. A thought $\hat a_t \in \mathcal{L}$ extends the context, $c_{t+1} = (c_t, \hat a_t)$, so it changes what the model conditions on next. It does not change the environment and produces no observation.
2. Because the model would continue the pattern and *write its own observation*, a hallucinated search result, and then reason from it. That is exactly the failure ReAct was built to remove. Exercise 2 truncates at the first Observation label for the same reason.
3. Reasoning errors (47% of failures, including loops that repeat the same thought and action) and uninformative searches (23%): a bad query returns nothing useful, and the model loses the thread. The structural constraint of interleaving also makes it harder to reason flexibly. The paper still recommends it because its failures are not hallucinations (0% against CoT's 56%), its trajectories are inspectable and correctable by a human (Appendix A.3), and combined with CoT-SC it gives the best result (35.1).
4. ReAct → CoT-SC when ReAct gives no answer within 7 (HotpotQA) or 5 (FEVER) steps; CoT-SC → ReAct when the majority answer among $n$ CoT-SC samples gets fewer than $n/2$ votes. Disagreement among samples means the model's internal knowledge is uncertain, which is exactly when external facts help; agreement means memory probably suffices and tools would only add search errors.
5. The two numbers are not on the same questions: A.1 says it uses 500 randomly sampled validation questions, and its PaLM-540B number (29.4) differs from Table 1's 27.4, so the comparison only holds within Table 5. Different samples, different decoding (GPT-3 greedy) and a few hundred questions mean a gap of 1–3 points is within noise: a binomial standard error at p ≈ 0.3 and n = 500 is $\sqrt{0.3 \cdot 0.7/500} \approx 2$ points.

</details>
