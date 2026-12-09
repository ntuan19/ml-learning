# Week 22 build: an eval harness and an LLM judge checked against human experts

**Time:** 7 h (Thu 1.5 h, Sat 3 h, Sun 2.5 h) · **Compute:** your laptop's CPU for the harness; the judge model runs locally (Ollama) or on a free API tier · **Cost:** $0 (💲 optional: about $3 on a paid API tier)

## Goal and why it matters

Every team that ships an LLM feature ends up grading it with another LLM, because people are too slow and too expensive to read every output. That only works if the judge agrees with the people whose opinion you actually care about, and if you can say *how much* it agrees, with an error bar. This build gives you both halves. First, a small but real eval harness: it caches every call, runs requests in parallel without losing track of which result belongs to which item, retries rate limits, asks the judge in both presentation orders, and keeps a trace of every call for error analysis. Second, a pairwise judge that you tune on a dev split and then check, once, on a held-out test split against 673 votes from human experts.

Think of it as calibrating a new thermometer. You don't trust it because the box says "accurate". You put it next to a reference thermometer, read both at many temperatures, and write down how far apart they are. Here the reference is the expert labelers of the MT-Bench paper, and the number you write down is Cohen's κ with its confidence interval.

## The data

**MT-Bench human judgments** (Zheng et al. 2023; the paper guide is [papers/llm-as-judge.md](../../../papers/llm-as-judge.md)), released under CC-BY-4.0 as [`lmsys/mt_bench_human_judgments`](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments) (revision `f7d2896`, 2023-07-20). Six models (GPT-4, GPT-3.5-turbo, Claude-v1, Vicuna-13B, Alpaca-13B, LLaMA-13B) answered the 80 MT-Bench questions, 10 in each of 8 categories (writing, roleplay, reasoning, math, coding, extraction, STEM, humanities). People then compared pairs of answers: 3,355 votes in all, 2,668 of them by 58 expert labelers and the rest by the authors. The release also has the 2,400 verdicts of the paper's GPT-4 pairwise judge, which is how the target below was calibrated.

`evaluate.py` downloads both splits once (about 27 MB, through the Hugging Face datasets-server JSON API, with retries on its rate limits) into `weeks/w22/build/out/data/`, which git ignores. It takes about 2 minutes.

**Protocol** (fixed; don't change it, or your numbers stop being comparable):
- An **item** is (question, model pair, turn), with the two models in alphabetical order. Only **expert** votes count, as in the paper's Table 5. Each expert vote is one comparison: a 3-way label (`model_a`, `model_b` or `tie`).
- **dev** = odd question ids, **test** = even question ids: 5 questions per category in each. Tune everything on dev. Run test **once**, at the end.
- The graded run is **turn 1 of the test split: 408 items, 673 expert votes, 40 questions.** Dev turn 1 has 413 items and 670 votes.

## Setup

```bash
cd ~/ml-learning
python weeks/w22/build/evaluate.py --reference              # downloads the data; prints the calibration numbers below
python weeks/w22/build/starter.py --mock --split dev --limit 40   # after TODO 1, 2 and 4: tests the plumbing offline
```

`starter.py` loads the data, caches every LLM call in `out/cache.jsonl`, runs the items through a thread pool in order, and writes `out/verdicts_<split>_<variant>.jsonl` (what `evaluate.py` grades) and `out/traces_<split>_<variant>.jsonl` (everything you need for error analysis). You fill in four TODOs:

1. **`build_prompt`**: the judge prompt. Start from the paper's default pairwise prompt (Fig. 4 in Appendix A; FastChat calls it `pair-v2`), written in your own words. Then add at least two more variants to `VARIANTS` for the experiments.
2. **`parse_verdict`**: the last `[[A]]`, `[[B]]` or `[[C]]` in the reply, ignoring any `<think>…</think>` block; `None` if there is none.
3. **`call_llm`**: an OpenAI-compatible `POST /chat/completions` with temperature 0, exponential backoff with jitter on 408/429/5xx and network errors, `Retry-After` honored, no retry on other 4xx.
4. **`judge_item`**: ask in both orders, record the two raw verdicts, combine them with the conservative rule (§3.4 of the paper; your Exercise 7), and never let one failed call crash a 400-item run.

### The judge model: pick one

| Option | Setup | Cost | Notes |
|---|---|---|---|
| **A. Local, 🆓** | Install [Ollama](https://ollama.com/download), then `OLLAMA_CONTEXT_LENGTH=8192 ollama serve` and `ollama pull qwen3:8b` (a [5.2 GB download](https://ollama.com/library/qwen3); `qwen3:4b` is 2.5 GB). No environment variables needed: the default `JUDGE_BASE_URL` is Ollama's OpenAI-compatible endpoint on this machine (port 11434, path `/v1`). | $0 | Ollama binds to 127.0.0.1 by default; leave it that way and never set `OLLAMA_HOST=0.0.0.0`. Its default context is 4,096 tokens ([FAQ](https://docs.ollama.com/faq)) and the longest dev prompt is about 8,700 characters, which is why you raise it. Use `--workers 1` or `2`. |
| **B. Gemini API free tier, 🆓** | Get a key in [Google AI Studio](https://aistudio.google.com/). `export JUDGE_BASE_URL=<base URL> JUDGE_MODEL=gemini-3.1-flash-lite JUDGE_API_KEY=<your key> JUDGE_EXTRA='{"reasoning_effort": "minimal"}'`, where `<base URL>` is the `base_url` in the first example of Google's [OpenAI-compatibility docs](https://aistudio.google.com/docs/openai) (it ends in `/v1beta/openai/`) | $0 | On the free tier Google uses your prompts to improve its products ([pricing page](https://aistudio.google.com/docs/pricing)). MT-Bench is public, so that is acceptable here; it never is for internal or customer data. Free-tier limits are low ([rate limits](https://aistudio.google.com/docs/rate-limits)): use `--workers 1` and let your retry logic absorb the 429s. |
| **C. 💲 Same API, paid tier** | As B, with billing enabled on the key's project | about $3 (below) | Faster and higher limits. Thinking can't be switched off on Gemini 3 models; `"reasoning_effort": "minimal"` keeps it short. `gemini-2.5-flash-lite` accepts `"none"` and is cheaper still. |

Whatever you pick, put the model's name and version in your write-up. A judge you can't name is a judge nobody can reproduce.

**Time.** Each item costs 2 calls, so dev is 826 calls per prompt variant and test is 816. Time 10 items first (`--limit 10`) and multiply. As a rough guide only: a local 8B model at, say, 25 output tokens per second spends about 10 s on a 250-token explanation, so a full dev run of a "reason first" prompt would take over 2 hours. Iterate on `--limit 100` (about 50 questions' worth of pairs) and on the terse variant, and run the full splits overnight. Reruns of identical requests are free: they come from the cache.

**💲 Cost estimate for option C** (Gemini 3.1 Flash-Lite at $0.25 per million input tokens and $1.50 per million output tokens, thinking tokens billed as output, [checked 2026-12-08](https://aistudio.google.com/docs/pricing)). The plan below makes about 3,300 calls (3 variants × 826 dev calls, plus 816 test calls). A prompt is about 2,000 characters of question and answers (dev averages 2,268, test 1,819) plus the instructions: call it 800 input tokens. Assume 500 output tokens with a short explanation and minimal thinking. Then input is 3,300 × 800 = 2.6M tokens × $0.25/M ≈ $0.66, and output is 3,300 × 500 = 1.65M tokens × $1.50/M ≈ $2.48: **about $3**. `starter.py` prints the tokens each run actually used; recompute after your first 100 items and stop if it's heading past $5.

**Shutdown checklist (option C):** set a budget alert on the billing account before the first run · after the week, delete the API key (or restrict it) in AI Studio · check the billing report the next day: the charge should match your token counts × the prices above · disable billing on the project if you won't use it again.

## Deliverables

1. `starter.py` with the four TODOs done, and at least three prompt variants.
2. `out/verdicts_test_<variant>.jsonl` for your chosen variant, with `evaluate.py` printing `build target: PASS`.
3. An experiment log (in your journal): every dev run with its κ, its 95% interval and its position table, and the `--compare` output between variants.
4. A write-up, about one page: the results table, the comparisons with GPT-4 (2023) and with expert-expert agreement, the bias and error analyses, the cost, and what you would change next.

## Target and how it is measured

```bash
python weeks/w22/build/evaluate.py --verdicts weeks/w22/build/out/verdicts_test_<variant>.jsonl
```

| Check | Target |
|---|---|
| Coverage: rows for the split's 408 items, canonical model order, no duplicates | ≥ 98% |
| Parse errors (rows whose winner is `error`) | ≤ 2% |
| Every `winner` follows the conservative rule applied to (`verdict_ab`, `verdict_ba`) | all rows |
| Cohen's κ of your judge's winner against each expert vote (3 classes) | **≥ 0.40** |
| Beats "the longer answer wins": the 95% cluster-bootstrap interval of κ(judge) − κ(length) lies above 0 | lower bound > 0 |

The bootstrap resamples **questions** (40 clusters), not votes, because the 10 to 23 votes on one test question share that question's difficulty (notes §4). It uses 2,000 draws with a fixed seed, and the same draws for your judge and the length baseline, so the difference is a paired comparison (Exercise 5, debug drill D2). The script also prints, ungraded, the paper's agreement numbers (S1 with ties, S2 without; notes §5), the position-bias table (paper Table 2) and agreement by category. It exits 0 on PASS and 1 on FAIL.

**How the target was set.** I calibrated it by running `evaluate.py` on the GPT-4 verdicts released with the paper, rebuilt into this file format, and on simple baselines. These are measured numbers, not estimates:

| Judge on test, turn 1 | κ | 95% CI | S1 | S2 | `evaluate.py` |
|---|---|---|---|---|---|
| GPT-4 pairwise judge (2023, the paper's verdicts) | 0.445 | [0.349, 0.526] | 0.636 | 0.827 | PASS (gap over length +0.185, CI [+0.047, +0.319]) |
| One expert against another (all ordered pairs) | 0.431 | | | | (reference) |
| GPT-4 with each verdict replaced, with probability 10%, by a label drawn uniformly from the three (`random.Random(seed)`, seeds 0–4) | 0.370–0.416 | | | | PASS on 2 seeds of 5 |
| The same with probability 20% | 0.328–0.360 | | | | FAIL on all 5 |
| Longer answer wins (tie if within 10%) | 0.260 | [0.165, 0.348] | 0.530 | 0.717 | FAIL |
| `starter.py --mock` (ignores the answers, leans to the first) | −0.001 | | | | FAIL |
| Always "tie" | 0 | | | | FAIL |

So **0.40 means "about as good as GPT-4 was in 2023, and as good as one expert is at predicting another"**. GPT-4 clears it by 0.045, while a judge that throws away one verdict in ten sits right on the line, and one that throws away one in five fails. The plumbing checks were tested the same way: dropping 5% of the rows fails coverage, writing the first-order verdict as the winner (no swap) fails the rule check, 3% unparseable verdicts fails the error check, and 50 rows with the model names swapped fail coverage. On dev the same judges score higher (GPT-4 0.515, length 0.313, experts 0.420), which is why you must never compare a dev number with a test number.

I did **not** run a 2026 model through the full protocol while writing this (the shared authoring machine has no judge model and no API budget), so I can't tell you which small model clears 0.40. Expect it to be close. If your judge falls short, that is a legitimate result to write up, with numbers. Don't tune on the test split to rescue it.

Two sanity checks hide in the data. Five dev items and four test items compare two **identical** answers (for example question 132, `alpaca-13b` against `gpt-3.5-turbo`). A consistent judge must call every one a tie. On one of them (question 118, `alpaca-13b` against `llama-13b`), an expert voted for one side anyway: the human labels are noisy too. Also, experts prefer the longer answer in 69% of their non-tie dev votes, and GPT-4 did so in 75%. Some length preference is legitimate, because longer answers are often more complete.

## Experiments (log them, then answer in the write-up)

All on **dev** unless stated. Use `evaluate.py --split dev --verdicts …` to score and `evaluate.py --split dev --compare A.jsonl B.jsonl` to compare two variants on the same items.

1. **Plumbing first.** Run `--mock` on dev. Confirm `evaluate.py` FAILs it with κ ≈ 0 and shows its first-position lean in the position table. Kill a real run halfway and restart it: the cache should make the restart cost nothing for the finished items.
2. **Baseline prompt.** Run `base`. Record κ, the CI, S1 and S2, and the position table. Compare your consistency rate with two references. On the real test-split pairs, GPT-4's released verdicts are consistent on 82.6% (the other 17.4% are marked inconsistent). On the paper's deliberately hard Table 2 pairs (two similar GPT-3.5 answers), GPT-4 with the default prompt was consistent on 65.0%, GPT-3.5 on 46.2% and Claude-v1 on 23.8%.
3. **At least two more variants.** Pick from: reference-guided (the GPT-4 reference answers are on 39 of the 80 questions; `fetch_questions()` loads them), terse (verdict only), "answer it yourself first" (the paper's chain-of-thought judge), a rubric listing what matters per category, or few-shot with two worked judgments taken from the **dev** half. Run `--compare` between each variant and `base`. **Most of these differences won't be significant at n = 413**: write down the paired interval anyway, and use notes §4 to work out how many items you would need to detect a 0.03 gain in κ.
4. **Choose, then test once.** Pick the variant with the best dev κ (or the cheapest one that is statistically tied with the best) and run it on test. Report the test κ with its interval next to the GPT-4 and expert-expert rows above.
5. **Bias analysis.** (a) Position: from your traces, the fraction of inconsistent pairs that favor the first position and the second. (b) Length: among your judge's non-tie verdicts on dev, how often it picks the longer answer, against the experts' 69% and GPT-4's 75%. (c) The identical-answer items: does your judge call all of them ties, in both orders?
6. **Error analysis**, the way this week's HW2 teaches it. Sample 30 dev items where your judge's winner contradicts the majority of the expert votes. Read both traces of each. Write one open-code note per item, then group the notes into at most 6 failure modes (for example: rewards confident but wrong math, misses an instruction like "in 50 words", flips with position, calls a tie where experts saw a clear winner). Count each failure mode and give agreement by category. Say which failure mode your best variant fixed and which it didn't.

## Grading rubric (100 points)

| Area | Points | Full marks when |
|---|---|---|
| Correctness | 30 | the parser takes the last verdict and ignores `<think>` blocks; retries back off with jitter and stop on non-retryable errors; both orders are judged, and the raw verdicts and the combined winner are stored separately; a failed call becomes `error` and doesn't crash the run; nothing is tuned on test |
| Target met | 25 | `evaluate.py` prints `build target: PASS` on test (or, if your judge falls short, an honest write-up of by how much, with its interval: 10 of the 25 points) |
| Experiment log | 25 | at least 3 variants on dev, each with κ, CI and position table; paired `--compare` intervals; the bias and error analyses with counts |
| Write-up | 20 | one page; every claim has a number and an interval; names the judge model and version, the cost and the time; says what the judge is and isn't good enough for |

## 🔥 Stretch goals

- **Turn 2.** `evaluate.py --turn 2` grades the follow-up questions (the paper judges them with the whole conversation in the prompt, §3.5). Extend `build_prompt` to show both turns and compare your κ on turn 2 with turn 1.
- **Reference-guided math.** On the 10 math questions only, replicate the spirit of the paper's Table 4: how often does your judge prefer a wrong answer with the default prompt, and with the reference-guided one?
- **Two judges.** Run a local model and an API model with the same prompt and `--compare` them. Is the more expensive judge significantly better at this n?
- **Contamination, deliberately.** Take your Week 9 TinyStories model, fine-tune it for a few hundred steps on a small public benchmark file in its published order (for example 500 lines of a QA dataset), and run your Exercise 10 test on it before and after, with the model's summed log-probabilities as `logprob_fn`. How many epochs of exposure does the test need before p < 0.05? (With a 1.4B model, Oren et al. sometimes detected a test set that appeared only twice in pretraining, and got vanishingly small p-values at 10 or more copies; see [papers/contamination.md](../../../papers/contamination.md).)
- **Single-answer grading.** Add a 1–10 scoring prompt (the paper's other judge type), turn each pair of scores into a verdict, and compare its κ and position-consistency with your pairwise judge.
