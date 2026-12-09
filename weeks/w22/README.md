# Week 22 · Evals

> **Phase 6: Applied and production** · ~40 h · [← Week 21](../w21/README.md) · [Week 23 →](../w23/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w22`

> 💡 **Big idea:** An eval is a measurement, and a measurement without an error bar is a rumor. This week you learn to build the scorer (exact match, pass@k, log-likelihood, an LLM judge), to check the scorer against people before you trust it, and to say how sure you are of the result. Think of a new thermometer: you don't believe the number on the box, you read it next to a reference thermometer, write down how far apart they are, and keep that note taped to it.

🎯 **By Sunday you can:**
1. Implement SQuAD EM and F1, unbiased pass@k and lm-eval-harness's four multiple-choice rules, and pass all 54 tests in `weeks/w22`.
2. Put a CLT, clustered or paired 95% interval on any eval score, and use the power formula to say how many questions an eval needs to detect a 3-point gain (969 at Miller's variance).
3. Measure an LLM judge against human labels with Cohen's κ, and correct its pass rate with Rogan–Gladen, with an interval that includes both sources of noise (HW3).
4. Build a pairwise judge that runs both orders and applies the conservative rule, and reach **κ ≥ 0.40 against MT-Bench expert votes** on the held-out test split, beating the "longer answer wins" baseline with a paired interval above 0.
5. Explain, and implement, a contamination test that needs only log-probabilities, and name what it can't detect.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 MLU LEVAL time-box or its free alternative) | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build (recipe-chatbot HW2 3 h, HW3 5 h; build 7 h) | 15 |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [Stanford CS336, Spring 2025 (YouTube playlist)](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT%5F) 🆓 | [Lecture 12: Evaluation](https://www.youtube.com/watch?v=x-R5l2HsXqM) (1 h 19 min), with its executable lecture file [`lecture_12.py`](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_12.py) open alongside: how to think about evaluation, perplexity, knowledge, instruction-following, agent, reasoning and safety benchmarks, then realism and validity (train–test overlap) | 2 |
| ⭐ | Hailey Schoelkopf (EleutherAI), [*A Deep Dive on LLM Evaluation*](https://www.youtube.com/watch?v=IsZVCnViwhk) ([talk page](https://parlance-labs.com/education/evals/schoelkopf.html)) 🆓 | The whole talk and Q&A (about 49 min): scoring challenges, log-likelihood and multiple-choice evaluation, perplexity, generative evaluation, and why reproducibility needs shared code such as lm-evaluation-harness, which the speaker maintains. It sets up the 🔍 code reading | 1 |
| ⭐ | Hamel Husain: [*AI Eval Concepts Explained in 15 Minutes*](https://www.youtube.com/watch?v=3rlYBCDK0K4) (14 min), [*7 Most Common AI Eval Mistakes*](https://www.youtube.com/watch?v=Ime2rOZTVAw) (13 min), [*I Ranked Every AI Eval Concept From Worst to Best*](https://www.youtube.com/watch?v=Bc15F1xlbTA) (13 min) 🆓 | All three: short overviews by the AI Evals course's co-instructor; watch them before HW2 | 0.75 |
| | JJ Allaire, [*Inspect, an OSS framework for LLM evals*](https://www.youtube.com/watch?v=kNaZU9bz-UM) 🆓 | The whole talk and Q&A (about 47 min): an eval built from a dataset, solvers and scorers, logging, and agent scenarios, in the framework built with the UK AISI ([docs](https://inspect.aisi.org.uk/)) | 0.75 |
| | Hamel Husain: [*How To Test AI Agents With Simulations*](https://www.youtube.com/watch?v=eLkESCLvvAs) (40 min) and [*How to Evaluate Coding Agents*](https://www.youtube.com/watch?v=1yAQxMACq0k) (24 min) 🆓 | Both: evals when the system takes many steps and the user is simulated | 1.25 |
| | Hamel Husain: [*LLM Eval Tools Compared: Braintrust*](https://www.youtube.com/watch?v=97iykOemOn4) 🆓 | The whole walkthrough (42 min): what a commercial eval platform does with traces, datasets and scorers | 0.75 |
| | 🏢 MLU LEVAL plus two Broadcast talks (see [🏢 Internal](#-internal)). **Free alternative:** Hamel Husain with Florian Brand, [*How to Use AI Benchmarks to Choose a Model*](https://www.youtube.com/watch?v=U_lvjXwg19g) (1 h 29 min), and [*LLM Eval Tools Compared: LangSmith*](https://www.youtube.com/watch?v=y0vm_fjkejo) (46 min), plus 15 min of notes | one or the other | 2.5 |

## 🎓 University assignment

**AI Evals course (Hamel Husain and Shreya Shankar), recipe-chatbot Homework 2 (error analysis) and Homework 3 (LLM-as-judge)** this week. [Repo](https://github.com/ai-evals-course/recipe-chatbot) · [HW2 handout](https://github.com/ai-evals-course/recipe-chatbot/blob/e08dec083c32e4e300dd87d9439661cf815039c4/homeworks/hw2/README.md) · [HW3 handout](https://github.com/ai-evals-course/recipe-chatbot/blob/e08dec083c32e4e300dd87d9439661cf815039c4/homeworks/hw3/README.md)

The university anchors for evaluation are CS336's Lecture 12 and its executable lecture file, which come with no assignment of their own. The best public, practical eval homework is the recipe-chatbot repository of Husain and Shankar's AI Evals course (GPL-3.0, last commit 24 March 2026). The course itself is a paid Maven course, and the "course reader" sections its handouts cite (§3.2–3.4 in HW2) go to enrolled students only; Hamel's public blog posts in 📖 cover the same ground. The homeworks have no autograder: you check yourself against each handout's deliverables, and against the reference numbers HW3 publishes.

```bash
git clone https://github.com/ai-evals-course/recipe-chatbot ~/ml-assignments/recipe-chatbot
cd ~/ml-assignments/recipe-chatbot && git checkout e08dec083c32e4e300dd87d9439661cf815039c4
uv sync                       # needs Python >= 3.13; uv downloads it if you don't have it
cp env.example .env           # set MODEL_NAME_JUDGE to a LiteLLM model string for your judge
# No test suite: the gate is HW2's taxonomy and HW3's TPR/TNR and corrected pass rate (below).
```

Use the same judge model as the build (`MODEL_NAME_JUDGE` takes a [LiteLLM provider string](https://docs.litellm.ai/docs/providers); a local Ollama model or the Gemini free tier both work). You don't need to run the chatbot itself. If you do, its `uvicorn` server stays on its default `127.0.0.1`.

- **HW2, error analysis (3 h; Mon 1, Tue 0.5, Wed 1.5).** Part 1: pick 3–4 query dimensions with at least 3 values each, have an LLM generate 15–20 combinations, and turn 5–7 of them into natural queries; or skip to the provided `reference_files/query_response.jsonl` (250 query and response pairs). Part 2: read the traces and write one open-code note per trace without categories (the handout sets no number; this course asks for at least 40 traces), then group the notes into failure modes (axial coding) in `failure_mode_taxonomy.md`, each with a title, a one-sentence definition and real examples. The handout marks Step 4, a spreadsheet with one 0/1 column per failure mode, as optional; do it anyway, because the ✅ gate asks for a count per failure mode.
- **HW3, LLM-as-judge (5 h; Fri 0.25, Sat 2.75, Sun 2).** Take "Option 3": `reference_files/labeled_traces.jsonl` (101 labeled traces for the dietary-adherence criterion). Split it into train (10–20%), dev (40%) and test (40–50%). Write a judge prompt with a pass/fail definition and 2–3 few-shot examples from train, iterate on dev, then report TPR and TNR on test once. Run the judge on 500–1,000 of the unlabeled `raw_traces.jsonl` (time it on 20 first if your judge is local) and use `judgy` for the raw rate, the corrected rate and its interval. Compare your interval with Exercise 8's: `judgy` resamples only the labeled set (notes §5.3). The handout's own run reports a raw rate of 85.7%, a corrected 92.6% and an interval of [81.7%, 100%].

**Honor note.** Each homework folder ships a walkthrough notebook and a video with the full solution. Do the work first and open them only to compare afterwards. Keep your labels, taxonomy and judge prompts in your private journal, not in a public repository, so that the homework stays useful to the next learner.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 2 |
| ⭐ | Zheng et al. 2023 with the [paper guide](../../papers/llm-as-judge.md) | see 📄 | 1.25 |
| ⭐ | Oren et al. 2023 with the [paper guide](../../papers/contamination.md) | see 📄 | 0.75 |
| | Evan Miller, [*Adding Error Bars to Evals*](https://arxiv.org/abs/2411.00640) (2024) 🆓 | §2 Analysis framework (2.1 independent questions, eq. 1; 2.2 clustered questions, eq. 4), §4 Comparing models (eqs. 5–8), §5 Power analysis (eqs. 9–10); skim §3 Variance reduction. The short version is Anthropic's post [*A statistical approach to model evaluations*](https://www.anthropic.com/research/statistical-approach-to-model-evals). Check §4.2's variance arithmetic against notes §4.3 | 0.5 |
| | Hamel Husain, [*Your AI Product Needs Evals*](https://hamel.dev/blog/posts/evals/) and [*Using LLM-as-a-Judge For Evaluation: A Complete Guide*](https://hamel.dev/blog/posts/llm-judge/) 🆓 | The first: the three levels (unit tests, human and model evaluation, A/B tests). The second: all seven steps, from finding the principal domain expert, through building the judge and iterating until it agrees with the expert's labels (step 5), to error analysis and more specialized judges | 0.75 |
| | Anthropic, [*Demystifying evals for AI agents*](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) (January 2026) 🆓 | "The structure of an evaluation", "How to evaluate AI agents" (code, model and human graders; capability versus regression suites; pass@k and pass^k) and "Going from zero to one" | 0.5 |
| | HELM skim card (📄 below) | | 0.25 |
| | Optional swaps: Hamel Husain, [*AI Evals: Everything You Need to Know*](https://hamel.dev/blog/posts/evals-faq/) (FAQ; read "binary versus Likert" and "How do I know if I can trust my automated eval?") · Eugene Yan, [*Evaluating the Effectiveness of LLM-Evaluators*](https://eugeneyan.com/writing/llm-evaluators/) · Hugging Face, [*Evaluation Guidebook*](https://huggingface.co/spaces/OpenEvals/evaluation-guidebook) (its "Model as a judge" chapters; the [GitHub version](https://github.com/huggingface/evaluation-guidebook) is no longer maintained) · 💲 Chip Huyen, *AI Engineering* (O'Reilly 2025), ch. 3 "Evaluation Methodology" and ch. 4 "Evaluate AI Systems" ([book repo](https://github.com/chiphuyen/aie-book)); the free alternative is the Hugging Face guidebook | swap for the Hamel row if you prefer | (swap) |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (2023) | deep | [papers/llm-as-judge.md](../../papers/llm-as-judge.md) | `exercises.py` #7 (and #6, #9) |
| Oren et al., *Proving Test Set Contamination in Black Box Language Models* (2023) | deep | [papers/contamination.md](../../papers/contamination.md) | `exercises.py` #10 |
| Liang et al., *Holistic Evaluation of Language Models* (2022) | skim | card below | none |

**Skim card: HELM (Liang et al. 2022).** What: Stanford CRFM's benchmark of 30 language models on 42 scenarios, with 7 metrics (accuracy, calibration, robustness, fairness, bias, toxicity, efficiency) measured on 16 core scenarios. Why: before HELM, the models were evaluated on only 17.9% of its core scenarios on average, often under different prompts, so their papers' numbers couldn't be compared; HELM raised that to 96.0% under one standard protocol. Key result: 25 findings, among them that the link between accuracy and calibration depends on the scenario (on HellaSwag better accuracy came with worse calibration, on OpenBookQA with better), and that every model is sensitive to prompt format. Look at finding 23 in §1.2 (OPT-175B on HellaSwag scores 79.1% when each choice is scored in its own prompt and 30.2% when the choices are listed together: notes §3's lesson, at scale), §8.2 on prompting, and Appendix G "Contamination", a table of known contamination with its sources. [arXiv:2211.09110](https://arxiv.org/abs/2211.09110) · [live leaderboards](https://crfm.stanford.edu/helm/)
- Q1: Why does HELM report 7 metrics per scenario instead of a single score, and which pair of metrics would you check first before deploying a model that will show confidence scores to users?
- Q2: HELM couldn't inspect most models' training data. How does Appendix G handle contamination, and what would Oren et al.'s test add?

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [MLU: *Large Language Models Evaluation* (LEVAL)](https://portal.mlu.aws.dev/courses/leval/) 🏢 | A self-paced course of about 5 h with three labs; the portal gives no module list or per-module times. Take the first 2 h, including at least one lab, and compare its evaluation methods with this week's: which metrics does it use, and does it put error bars on them? | 2 h of the 2.5 h time-box, counted in 📺 |
| [Broadcast: *What Do LLM-Judge Scores Mean? Three Principles from Production Evaluators*](https://broadcast.amazon.com/videos/2226958) 🏢 | AAIS 2026 oral (9 min). Decide what a judge score is for before you build it, derive its pass line from labeled data instead of picking a round number, and keep re-checking it as the system changes. It is the production version of the build's calibration step | inside the time-box |
| [Broadcast: *From Decomposition to Disagreement: Research Insights on LLM as a Judge*](https://broadcast.amazon.com/videos/2160988) 🏢 | Two research results. Splitting a criterion into sub-criteria did not beat a fairly tuned direct judge, and judges predict the majority human label far better than the spread of human labels. The page shows no length; the transcript suggests about 20 min | inside the time-box |

## 🔍 Code reading

**[EleutherAI/lm-evaluation-harness `lm_eval/api/task.py`](https://github.com/EleutherAI/lm-evaluation-harness/blob/ddd67220430a2470529f25fd5c05a576ca1057a0/lm_eval/api/task.py#L1362-L1580)** (release v0.4.13, commit `ddd6722`): `construct_requests` (lines 1362–1440) and `process_results` (lines 1455–1580), plus [`metrics.py` lines 337–345 and 625–651](https://github.com/EleutherAI/lm-evaluation-harness/blob/ddd67220430a2470529f25fd5c05a576ca1057a0/lm_eval/api/metrics.py#L337-L345) and [`group.py` lines 271–289](https://github.com/EleutherAI/lm-evaluation-harness/blob/ddd67220430a2470529f25fd5c05a576ca1057a0/lm_eval/api/group.py#L271-L289). This is where most of the open-source world's multiple-choice numbers are computed, and it is the production version of your Exercises 2 and 4. Answer before checking [notes.md](notes.md#code-reading-answers):
1. For a 4-choice question whose task lists `acc`, `acc_norm` and `acc_mutual_info`, how many log-likelihood requests does `construct_requests` send, and what exact string is scored for the choice "Paris" when `target_delimiter` is a space?
2. Line 1494 computes `completion_len`. Does `acc_norm` divide by tokens, characters or bytes, and does the count include the delimiter? On what kind of task can `acc_norm` and `acc_bytes` (line 1495) disagree?
3. Line 1549 sets `exact_match = int(is_greedy[gold])`. What is `is_greedy`, and how can a model score `acc = 1` but `exact_match = 0` on the same question?
4. `mean_stderr` (`metrics.py` line 342) is which equation of Miller (2024)? What does it assume, and what would you change for a task with several questions per passage?
5. v0.4.13 fixed the group standard error for `weight_by_size: false` (`group.py` lines 277–289). Derive the correct SE of an unweighted mean of $k$ subtask means, and compute it and the old pooled value for two subtasks of 100 and 1,000 items with per-item SD 0.5.

## 🧪 Exercises

Run: `pytest weeks/w22 -q` (tests) · `python check.py weeks/w22` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `normalize_answer`, `em_f1` | `exercises.py` | SQuAD normalization order and multiset token F1, max over gold answers (notes §2.1) |
| 2 | `mc_predict` | `exercises.py` | lm-eval-harness `acc`, `acc_norm` (characters), `acc_bytes` and `acc_mutual_info` (§3) |
| 3 | `pass_at_k` | `exercises.py` | The unbiased estimator of Chen et al. (2021, §2.1), exact for n = 2000 without overflow (§2.2) |
| 4 | `clustered_se` | `exercises.py` | Miller eqs. 1 and 4, the cluster triple sum without loops (§4.2) |
| 5 | `paired_diff` | `exercises.py` | Unpaired and paired SEs, eq. 8, the CI, z and the minimum detectable effect (eqs. 5–10) (§4.3–4.4) |
| 6 | `cohens_kappa` | `exercises.py` | Unweighted, linear and quadratic κ, matching scikit-learn (§5.1) |
| 7 | `swap_aggregate` | `exercises.py` | The conservative rule and the position-bias table (Zheng et al. §3.4, Table 2) (§6.1) |
| 8 | `corrected_pass_rate` | `exercises.py` | Rogan–Gladen with a bootstrap over both the labeled and the unlabeled sets (§5.3) |
| 9 | `bradley_terry` | `exercises.py` | Bradley–Terry ratings by Newton's method on the Elo scale, ties as half wins (§6.2) |
| 10 | `sharded_contamination_test` | `exercises.py` | Oren et al.'s Algorithm 1 with a one-sided t-test (§7) |
| D1 | 🐛 A parallel judge harness: κ comes out around 0.1–0.3 and changes from run to run, yet every trace you read looks right | `debug_judge_harness.py` | find and fix the silent bug |
| D2 | 🐛 A bootstrap CI for "B beats A" is twice as wide as the paired SE predicts and calls a clear win "not significant" | `debug_paired_bootstrap.py` | find and fix the silent bug |

## 🛠 Build: an eval harness and an LLM judge checked against human experts

Finish a small but real eval harness (prompting, parsing, retries with backoff, a cache, both presentation orders, traces) and use it to build a pairwise judge for MT-Bench. Tune it on the dev questions, then run it once on the held-out test questions and compare it with the votes of the paper's 58 expert labelers. **Target:** Cohen's κ ≥ 0.40 against 673 expert votes on the 408 turn-1 test items, a paired cluster-bootstrap interval of κ(judge) − κ(longer answer wins) above 0, coverage ≥ 98%, parse errors ≤ 2% and the conservative rule on every row, measured by `python weeks/w22/build/evaluate.py --verdicts …`. For calibration, GPT-4's 2023 verdicts score κ = 0.445 [0.349, 0.526] and two experts agree at κ = 0.431. **Compute:** CPU; the judge is a local Ollama model or the Gemini API free tier, $0 (💲 about $3 on the paid tier). Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (20 min):** Cohen's κ with linear and quadratic weights. Delete your `cohens_kappa`, rewrite it from the blank function, then run `pytest weeks/w22 -k kappa`.
- **Timed coding (25 min):** the paired comparison with the clustered SE and the minimum detectable effect. Same drill with `paired_diff`: `pytest weeks/w22 -k "paired_diff or paired_se"`.
- **System design (45 min):** "A customer-support assistant answers questions from a help-center corpus, and the team changes its prompt or model every week. Design the system that decides whether each change ships and that watches quality in production." Rubric: requirements · data · model (the judges) · training (calibrating them) · evaluation · serving and monitoring · cost · risks. Model answer: [notes.md](notes.md#system-design-outline).
- **Warm-up (30 min):** Hamel Husain, [*How to Ace AI Eval Interview Questions (for Engineers & PMs)*](https://www.youtube.com/watch?v=6RTgIr08LMs) (21 min), then answer two of its questions out loud.

## 🆕 State of the art (December 2026)

- **lm-evaluation-harness v0.4.13**: a fix-focused release. Few-shot prompts could contain the very question under test, a multiple-choice regex filter scored correct answers as wrong when one choice was a prefix of another, and groups with `weight_by_size: false` reported error bars up to about 3 times too narrow. It also adds "Uncheatable Eval", log-likelihood on recently published text, as a contamination-resistant task. Pin your harness version and re-run old numbers. Source: https://github.com/EleutherAI/lm-evaluation-harness/releases/tag/v0.4.13 (verified 2026-12-08)
- **Agreement With Humans Is Not a Property of the Judge**: on SummEval, one judge's scores correlate 0.43–0.61 with the three expert annotators and only 0.03–0.07 with the five crowdworkers, and scaling the judge 64 times doesn't close the gap. Always say which human panel your κ was measured against (the build's is MT-Bench's experts). Source: https://arxiv.org/abs/2611.39969 (verified 2026-12-08)
- **When Consistency Does Not Mean Reliability**: two local judges, LLaMA-3-8B and Qwen2.5-7B, correlate only 0.275 and 0.340 with human ratings, while repeating their own scores 97.3% and 92.3% of the time. Self-consistency is not agreement, which is why the build measures your local judge against experts. Source: https://arxiv.org/abs/2609.13824 (verified 2026-12-08)
- **Benchleaking Is Accelerating**: prompted with a few benchmark examples, some 2026 base models write out *other* test examples verbatim. ERNIE-5.5-Flash-Base reproduces 96% of HumanEval problems with their reference solutions; the authors propose an "Anti-Hack" score that marks every leaked example wrong. Source: https://arxiv.org/abs/2611.21315 (verified 2026-12-08)
- **How Much Is Left Matters**: the common partial-prompt contamination test (does the model complete the rest of a problem?) flags 6.2% of AIME 2026 problems by exact match at an 80% prefix, although those problems postdate every model tested. Unlike Oren et al.'s test, it has no false-positive guarantee. Source: https://arxiv.org/abs/2611.10307 (verified 2026-12-08)
- **Similar Models, Broken Odds**: on 1.8 million Chatbot Arena votes, votes between two versions of the same model are 1.37 times as decisive as Bradley–Terry predicts, so one rating per model misstates exactly the comparison a lab cares about (new version against old). Source: https://arxiv.org/abs/2610.19095 (verified 2026-12-08)

## 🔥 Stretch

- The build's stretch goals: turn 2, reference-guided math judging, two judges compared with `--compare`, deliberate contamination of your Week 9 model, and single-answer grading ([BUILD.md](build/BUILD.md#-stretch-goals)).
- recipe-chatbot [HW4](https://github.com/ai-evals-course/recipe-chatbot/blob/e08dec083c32e4e300dd87d9439661cf815039c4/homeworks/hw4/README.md) (retrieval evaluation) and [HW5](https://github.com/ai-evals-course/recipe-chatbot/blob/e08dec083c32e4e300dd87d9439661cf815039c4/homeworks/hw5/README.md) (a failure-transition heat map for multi-step traces).
- Port your build's judge to [Inspect](https://inspect.aisi.org.uk/) as a dataset, a solver and a scorer, and check that it reproduces your κ.
- Run lm-evaluation-harness on a small model for ARC-Easy and report `acc` and `acc_norm` with their standard errors; then recompute the SE yourself and say whether clustering matters for that task.
- Evan Miller's §3.1 Resampling and §3.2 Next-token probabilities: how much would sampling each answer 5 times shrink an eval's interval? (Hint: eq. 10's $\sigma^2/K$ terms.)

## 🗓 Day by day

- **Mon (4.5 h):** CS336 Lecture 12 with `lecture_12.py` (2) · notes §0–2 (0.5) · Exercises 1 and 3 (1) · recipe-chatbot setup and HW2 Part 1 (1)
- **Tue (4.5 h):** Schoelkopf talk (1) · notes §3–4 (0.75) · Miller §2–5 (0.5) · Exercises 2, 4 and 5 (1.5) · debug drill D2 (0.25) · HW2 Part 2: start reading traces (0.5)
- **Wed (4.5 h):** Hamel's three short videos (0.75) · Hamel's two blog posts (0.75) · notes §5 (0.25) · Exercises 6 and 8 (1.25) · HW2: open and axial coding, taxonomy (1.5)
- **Thu (4.5 h):** Zheng et al. with the guide (1.25) · notes §6 (0.25) · Exercises 7 and 9 (1.25) · debug drill D1 (0.25) · Build part 1: `evaluate.py --reference`, TODOs 2 and 4 and the `base` prompt of TODO 1, the mock run (1.5)
- **Fri (4.5 h):** 🏢 LEVAL and the two Broadcast talks, or the free alternative (2.5) · Oren et al. with the guide (0.75) · notes §7–9 (0.25) · Exercise 10 (0.5) · HELM skim card (0.25) · HW3: read the handout and split the labeled traces (0.25)
- **Sat (9 h):** Inspect talk (0.75) · agent-eval videos (1.25) · Braintrust walkthrough (0.75) · Anthropic's agent-evals post (0.5) · HW3: judge prompt, dev iterations, TPR and TNR (2.75) · Build part 2: TODO 3 (the HTTP client), two more prompt variants, three variants on dev, `--compare` (3)
- **Sun (8.5 h):** HW3: test TPR and TNR, the run on new traces, `judgy`, write-up (2) · Build part 3: the one test run, `evaluate.py` PASS, bias and error analysis, write-up (2.5) · code reading (2) · interview drills (2)

Total: 40 h.

## ✅ Gate (all required before Week 23)

- [ ] `python check.py weeks/w22` shows ✅
- [ ] recipe-chatbot HW2: a failure-mode taxonomy with at least 4 failure modes, each with a definition, real examples and a count; HW3: test-set TPR and TNR, and the raw and corrected pass rates with an interval (there is no autograder; see 🎓)
- [ ] `python weeks/w22/build/evaluate.py --verdicts weeks/w22/build/out/verdicts_test_<variant>.jsonl` prints `build target: PASS`, and the experiment log and write-up are in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Model B scores 83% and model A 80% on the same 400 questions. Is B better? What would you compute to find out?
  2. When is the paired standard error smaller than the unpaired one, and by how much?
  3. Why report Cohen's κ rather than percent agreement for a judge? What is κ for a judge that always says "pass"?
  4. Derive the corrected pass rate from a judge's TPR and TNR. Which two sources of noise must its interval include?
  5. What is position bias, how do you measure it, and what does the conservative rule do with an inconsistent pair?
  6. How can you prove a model trained on a test set without seeing its training data, and what kind of contamination can that test never detect?

## 🆘 Stuck?

- **`evaluate.py` stalls or fails on the first run:** the Hugging Face datasets-server rate-limits bursts with HTTP 429. The script backs off and retries; if it still fails, wait a minute and rerun. It caches the data in `build/out/data/` and never downloads it again.
- **κ is around 0.1–0.3 and changes between runs:** results are paired with the wrong items. Debug drill D1 is exactly this bug; keep `pool.map` (or iterate the futures in submission order).
- **Many parse errors:** reasoning models spend tokens thinking before they answer. Raise `--max-tokens`, make sure your prompt asks for `[[A]]`, `[[B]]` or `[[C]]` at the very end, and take the *last* match.
- **A local model gives strange verdicts on long answers:** Ollama's default context is 4,096 tokens and it cuts longer prompts. Start the server with `OLLAMA_CONTEXT_LENGTH=8192 ollama serve`. Leave it bound to 127.0.0.1.
- **Coverage fails although every row is there:** `model_a` must sort before `model_b` alphabetically, and `turn` must be 1. Take the keys from `load_items()`, as `starter.py` does.
- **Your dev κ is 0.5 and your test κ is 0.42:** that's normal. GPT-4 drops from 0.515 to 0.445 between the same splits. Compare test with test only.
- **The HW3 handout says `uv pip install -r requirements.txt`:** the repository has no `requirements.txt` at that commit. Use `uv sync` from the repository root, as its top-level README says.
- **`pass_at_k` returns `inf` or `nan` for n = 2000:** you built a binomial coefficient as a float. Work in log space with `scipy.special.gammaln`.
- **`check.py` is below 100%:** run `pytest weeks/w22 -k <name> -q`. Each assertion message names the likely mistake.
