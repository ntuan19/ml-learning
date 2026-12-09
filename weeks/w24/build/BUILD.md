# Week 24 build: the capstone, shipping one model change the way a production team does

**Time:** 9.5 h (Mon 1 h, Tue 1 h, Sat 6 h, Sun 1.5 h) · **Compute:** CPU or free Colab for tracks A, B and D; the grader runs on CPU in about 40 s · **Cost:** $0 for tracks A, B and D. Track C is 💲 at about $3–6 (see "Compute and cost")

## Goal and why it matters

You've built a lot of models in this course. This week you *ship* one change to one of them, and you prove four things a production team must prove before anyone lets the change near users. The change is better, or no worse, by a pre-registered test on enough examples. The numbers in your report are the numbers in your data. Anyone can rerun your training and get the same result. And once the change is live, you'll know when the world stops looking like your training data.

Think of a pharmacy, not a lab. A lab is happy when a compound works once. A pharmacy needs the batch record, the release test, the label and the pharmacovigilance line. Most of this week's grade is the batch record and the release test. The model is the part you already know how to make.

Your capstone is one **champion vs. challenger** decision. The champion is your current model (the baseline). The challenger is one change: a reranker, a fine-tune, a quantized server or a better learner. `evaluate.py` re-derives your release decision from your per-example scores, checks your provenance, and attacks your drift monitor with traffic it generates itself.

## Pick a track

Each track reuses a model you built earlier. The MLOps spine (gate, provenance, monitor, report) is the same for all four. Pick the track whose earlier build you finished.

| Track | Champion → challenger | Eval set and per-example score in [0, 1] | Release rule | Compute |
|---|---|---|---|---|
| **A** Retrieval / judge | W20: BM25 or your hybrid → hybrid + reranker (or a new encoder). *Or* W22: your judge prompt → an improved judge | SciFact's 300 test claims, recall@5 per claim. *Or* W22's 673 expert votes (test, turn 1), 1 if the judge's verdict matches the expert's | superiority: `lcb > 0` | CPU; the judge variant runs where W22 ran it (Ollama locally or a free API tier) |
| **B** Post-training | W13 LoRA SFT or W15 DPO: the base model → your tuned model | IFEval's 541 prompts (prompt-level strict accuracy, 0/1) or GSM8K's 1,319 test questions (0/1), from `lm_eval --log_samples` | superiority: `lcb > 0` | free Colab T4 for a small model |
| **C** Serving | W23: BF16 → FP8, INT4 or speculative decoding | GSM8K's 1,319 test questions (0/1), plus each request's latency in ms for both servers | **non-inferiority** `lcb > −0.01` **and** p95 latency ratio ≤ 0.8 | 💲 one short GPU session (below) |
| **D** Tabular | logistic regression → gradient boosting (for example `HistGradientBoostingClassifier`) on [OpenML *adult*](https://www.openml.org/d/1590) or your own tabular data | a hash-split test set, 1 if the prediction is right | superiority: `lcb > 0` | CPU, seconds |

Track D is the safe choice if your earlier builds aren't finished. It is also the one the grader was calibrated on. Whatever you pick, the eval set must have **≥ 300 examples**, **≥ 2 slices of ≥ 30 examples** that matter for your use case, and a **margin of at most 0.01**. Choose the slices before you see the results (Part 1).

## Setup

```bash
mkdir -p ~/capstone && cd ~/capstone && git init
cp ~/ml-learning/weeks/w24/build/starter.py mlops_kit.py
printf 'mlflow.db\nmlruns/\nmlartifacts/\n.env\n__pycache__/\n' > .gitignore
python -m pip install mlflow            # in your own environment, if it isn't there yet
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5050   # then open 127.0.0.1:5050 in your browser
```

`mlops_kit.py` gives you `sha256_paths`, `config_hash`, `code_version`, `write_run_manifest`, `ml_test_score` and `write_eval`, all done. It has two TODOs: `release_gate` (port your Exercise 10) and `Monitor` (Part 4). Keep the rest as it is: `evaluate.py` reads exactly the files these functions write. When you work on a remote machine, reach the MLflow UI through an SSH tunnel (`ssh -L 5050:127.0.0.1:5050 you@host`). Port 5050 avoids macOS's AirPlay Receiver on 5000 and Lab 9's UI on 5001. Never start it with `--host 0.0.0.0`: by default the tracking server has no authentication, and anyone who can reach the port can read and overwrite your runs.

## Deliverables

```
~/capstone/                      a git repository: commit before the final runs
  PLAN.md                        Part 1, committed before any challenger result exists
  mlops_kit.py                   both TODOs done
  <your pipeline>.py             data loading, training, evaluation (any layout)
  eval/per_example.csv           id, slice, baseline, candidate [, baseline_latency_ms, candidate_latency_ms]
  report.json                    written by write_eval: scores, gate numbers, eval-file hash, ML Test Score
  runs/run_a.json, run_b.json    two runs of the challenger from the same commit, config and data
  MODEL_CARD.md                  intended use · training data · evaluation · limitations · monitoring
  REPORT.md                      ≥ 1,000 words (code blocks don't count): problem · system · evaluation ·
                                 release decision · monitoring · ML Test Score · failure analysis · next steps
  mlflow.db                      gitignored; ≥ 4 runs (champion, challenger, the two reproducibility runs)
```

## Part 1 (Mon, 1 h): pre-register the decision

Write `PLAN.md` and commit it before you train the challenger. It's the pharmacy's release specification: written before the batch exists, so nobody can move the goalposts afterwards.

1. **The hypothesis**, in one sentence: "Adding the reranker raises recall@5 on SciFact test", or "FP8 is no worse than BF16 on GSM8K, within 1 point, and at least 20% faster at p95".
2. **The metric and the eval set**, with its size and how it was split. Use a hash split by the right key (Exercise 1) if you make the split yourself, and say which key and salt.
3. **The rule**: superiority or non-inferiority, the margin (≤ 0.01), α = 0.05 one-sided, and the slice rule (any slice of ≥ 30 examples whose mean difference is below −0.05 blocks the release).
4. **The power calculation** (notes §8): $n = (z_{0.95} + z_{0.80})^2\,\mathrm{Var}(d)/\delta^2$. Guess $\mathrm{Var}(d)$ from the discordance you expect, and say whether your eval set is big enough. If it isn't, say what you'll do: a bigger set, a bigger change, or an honest "inconclusive".
5. **The slices** (at least 2, each ≥ 30 examples) and why they matter: claim length, instruction type, question length, a demographic column, a merchant category.
6. **The ML Test Score you expect to reach**, section by section, and the cheapest test that would raise your minimum section.

## Part 2 (Tue, 1 h): the gate and the provenance

1. Port your Exercise 10 into `release_gate` (TODO 1). Same contract, same numbers: `evaluate.py` recomputes the gate and fails you if `report.json` disagrees in the ninth decimal place.
2. Make your pipeline deterministic. Fix the seeds. Hash the data files (`sha256_paths`), not their paths. Pass hyperparameters as one config dict, hashed by `config_hash`. Pin the library versions in `requirements.txt`.
3. Log each run to MLflow: parameters, the headline metric, and tags for `code_version()`, `config_hash(config)` and `sha256_paths(data_paths)`. Write `runs/run_a.json` with `write_run_manifest` at the same time.

`code_version()` appends `-dirty` when tracked files have uncommitted changes. Commit, then run. The outputs (`runs/`, `eval/`, `report.json`) are untracked until you commit them, and untracked files don't count as dirty. So commit them once, after both runs, or a rerun that rewrites a committed output will mark the next run `-dirty`.

## Part 3 (Sat, 3.5 h): run the decision

1. Evaluate the champion and the challenger on the **same** examples. Keep one score per example per model. Run the test set once, after all tuning is done on a separate split.
2. Call `write_eval(".", track=..., ids=..., slices=..., baseline=..., candidate=..., ml_test_points=..., margin=...)`. Track C also passes `baseline_latency_ms` and `candidate_latency_ms`. It writes `eval/per_example.csv`, re-reads it, computes the gate **from the file as written**, and writes `report.json`. Don't edit either file by hand afterwards: the grader compares the CSV's sha256 with the report.
3. Run the challenger's training a second time from the same commit, config and data, and write `runs/run_b.json`. `run_a.json`'s `metric` must be the challenger's eval score (the mean of the `candidate` column). Set `tolerance` to the run-to-run gap you can defend, at most 0.005; on CPU with fixed seeds it should be 0. If the two runs differ, find out why before you go on (D2 is the classic cause).
4. `ml_test_points` is your self-assessment: for each of the four sections, the seven tests of Breck et al.'s Tables I–IV, scored 0, 0.5 (done by hand) or 1 (automated). Justify each nonzero score in REPORT.md with a file or command. The final score is the minimum section.

## Part 4 (Sat, 2.5 h): the drift monitor

Implement `Monitor` (TODO 2) so that `make_monitor(reference)` returns an object whose `check(batch)` returns `True` (alarm) or `False`, and leaves what moved in `last_report`. Then grade it on its own while you iterate:

```bash
python ~/ml-learning/weeks/w24/build/evaluate.py --dir ~/capstone --monitor-only --seeds 3   # about 12 s
python ~/ml-learning/weeks/w24/build/evaluate.py --dir ~/capstone --monitor-only             # the graded 10 seeds
```

The grader builds a clean 5,000-row reference with 6 numeric and 2 categorical columns (one numeric column has a normal 2% null rate). It then sends batches of 500 rows: 60 clean batches per seed, and 20 batches per seed for each of six shifts:

| Shift | What changes |
|---|---|
| mean shift | `x0` moves by 0.35 standard deviations |
| scale change | `x3` (a gamma variable) is multiplied by 1.3 |
| category mix | in `c0`, category a falls from 40% to 30% and d rises from 10% to 20% |
| new category | `c1` takes the unseen value `'w'` in 2% of rows |
| correlation | `x4` and `x5` go from independent to correlation 0.3, with the same N(0, 1) marginals |
| missing values | `x1` is null in 2% of rows (it never was) |

**Target:** at most 2% of clean batches alarm, and **every** shift alarms on at least 90% of its batches, over 10 seeds (600 clean batches, 200 per shift). Your monitor must be general: the grader's columns aren't your capstone's, and a monitor that knows the names `x0` or `c1` defeats the point. Write it so that you'd run the same class on your capstone's own features, and say in REPORT.md how you would.

## Part 5 (Sun, 1.5 h): the card, the report and the grade

Write `MODEL_CARD.md` (a page) and `REPORT.md` (at least 1,000 words, with the eight headings above). Then run the full grade:

```bash
python ~/ml-learning/weeks/w24/build/evaluate.py --dir ~/capstone      # prints one PASS/FAIL row per check
```

Paste its output into REPORT.md under "Evaluation". REPORT.md answers:

- **Release decision:** promote or not, with the difference, its standard error, the one-sided bound and the slice results, and what you would tell a product manager in two sentences.
- **Monitoring:** your monitor's design, its measured false-alarm and detection rates, which shift is its weakest and why, and what it would watch on your capstone in production (inputs, predictions, latency, quality on late labels), with the alarm budget and the runbook's first step for each alarm.
- **Failure analysis:** at least 10 examples where the champion and the challenger disagree, read one by one and grouped into causes.
- **Next steps:** what would raise your ML Test Score's minimum section, and what a canary would look like.

## Target and how it is measured

`python weeks/w24/build/evaluate.py --dir ~/capstone` checks, in order:

| # | Check | Target |
|---|---|---|
| 1 | Required files; the eval file's sha256 equals `report.json`'s; columns `id, slice, baseline, candidate` | all present, hash equal |
| 1 | Eval size, unique ids, scores finite and in [0, 1], large slices | n ≥ 300; ≥ 2 slices with ≥ 30 rows |
| 2 | The report's baseline and candidate scores, `diff`, `se`, `lcb`, failing slices and `promote`, recomputed from the CSV | equal to within 1e-9 |
| 2 | Margin | ≤ 0.01 |
| 3 | Track A, B, D: the release | `promote` and `lcb > 0` |
| 3 | Track C: the release | `promote` (`lcb > −margin`, no failing slice) and p95(candidate latency) / p95(baseline latency) ≤ 0.8 |
| 4 | Reproducibility: `run_a` and `run_b` | same `code_version`, `config_sha256` and `data_sha256`; \|metric_a − metric_b\| ≤ tolerance ≤ 0.005; `run_a`'s metric = the candidate score |
| 5 | MODEL_CARD.md and REPORT.md | all headings present; REPORT.md ≥ 1,000 words |
| 5 | ML Test Score | `final` = min of the four sections, and ≥ 2.0 |
| 6 | Drift monitor (Part 4) | false-alarm rate ≤ 0.02 and every detection rate ≥ 0.90 |

It prints one PASS/FAIL row per check, then `build target: PASS` or `FAIL`, and exits with 0 or 1. It doesn't use the network or a GPU. An ML Test Score of 2 is, in the paper's Table V, "first pass at basic productionization". Reaching it in a weekend means automating a few tests, not writing them all.

### How the targets were set

The grader was calibrated by running reference capstones against it on a laptop CPU (2 threads), with the solved kit (`solutions/weeks/w24/build/starter.py`):

- **The monitor.** The reference monitor measured a false-alarm rate of 0.000 on the 600 clean batches. Its detection rates were 0.995 for the mean shift and 1.000 for each of the other five. The full 10-seed check takes about 40 s. The 2% budget and the 90% floor leave room for honest designs and still fail every near-miss below.
- **Track D, reference run** (sklearn's 1,797 digits, a hash split with salt `v1` and 35% test, slices "digits 0–4" and "digits 5–9"): logistic regression scored 0.9696 and an RBF SVM (C = 10) 0.9872 on n = 624. That's diff +0.0176, se 0.0070 and lcb +0.0062: PASS, with ML Test Score sections 3, 3.5, 3.5 and 2.5 (final 2.5). The full grade took 40 s.
- **Track D on *adult*** (48,842 rows, hash split by row number with salt `v1`, 30% test): logistic regression scored 0.8542 and `HistGradientBoostingClassifier` 0.8731 on n = 14,428. That's diff +0.0189, se 0.0020 and lcb +0.0156, with 5.8% of examples discordant. Every `sex` and `race` slice improved, by +0.004 to +0.023. So the suggested Track D passes the release check with a wide margin; your work is in the rest of the spine.
- **Track C** was checked on simulated data, because the course author had no GPU for it: a challenger that flips 2% of answers with no true change, and a latency ratio of 0.75. At n = 1,500 that gives diff −0.0020, lcb −0.0079: PASS (latency ratio 0.755). The same data with a latency ratio of 0.85 fails on latency (0.856). At n = 300 the same kind of challenger happened to pass (lcb −0.0043). By the normal approximation, though, an equal model passes at n = 300 only 34% of the time. That's why Track C uses all 1,319 GSM8K questions (82%).

**Near-misses that fail**, each a plausible mistake, each checked against `evaluate.py` (the monitor near-misses at 3 seeds unless marked):

| Near-miss | Fails on |
|---|---|
| A challenger that is no better (logistic regression with C = 0.5 against C = 1) | release: lcb +0.0000 is not > 0 |
| An average gain hiding a regression: the challenger loses 12% of the "digits 5–9" slice | release: lcb −0.0644, failing slice `digits 5-9` |
| `run_b` trained with a different config (C doubled) | reproducibility: config hashes differ |
| One row of `per_example.csv` edited after `report.json` was written | the eval hash, the recomputed numbers and `run_a`'s metric (three checks) |
| The ML Test Score reported as the mean of the sections (3.125) instead of the minimum (2.5) | ML Test Score |
| A non-inferiority margin widened to 0.03 | margin |
| Monitor: every test at 0.05 with no correction | 76% of clean batches alarm |
| Monitor: per-column tests only | correlation detection 0.000 |
| Monitor: distribution tests that drop NaN, with no null-rate test | missing-values detection 0.017 |
| Monitor: chi-square over the reference's categories only | new-category detection 0.000 |
| Monitor: "PSI > 0.1" on every column | mean 0.917, scale 0.967, category mix 0.550, new category 0.633, correlation 0, missing values 0 |
| Monitor: Bonferroni at family α = 0.05 (10 seeds) | false alarms 0.023 > 0.02; it passed at 3 seeds by luck, so the default is 10 |
| The kit as shipped (TODOs not done) | the monitor raises `NotImplementedError` |

### How many eval examples you need

Use notes §8: $n = 6.18\,\mathrm{Var}(d)/\delta^2$ at one-sided α = 0.05 and 80% power, where $\delta$ is the true difference (superiority) or the margin (non-inferiority, true difference 0), and, for 0/1 scores, $\mathrm{Var}(d) = p_{01} + p_{10} - (p_{01} - p_{10})^2$.

| Case | Var(d) | n needed |
|---|---|---|
| a 5-point gain, 20% of examples discordant | 0.1975 | 489 |
| non-inferiority within 1 point, an equal model flipping 2% of answers (track C) | 0.02 | 1,237 |
| track A, W20's reranker over its hybrid (paired bootstrap +0.021, 95% interval [−0.001, +0.044] on 300 claims) | about 0.040 | the smallest gain detectable at 80% power is about 0.029, so +0.021 is under-powered. Its one-sided bound is about +0.002 by the normal approximation: a pass by a hair. Compare against BM25, or make a bigger change |
| track B on IFEval (541 prompts), 20% discordant | 0.1975 | the smallest detectable gain is about 4.8 points |

## Compute and cost

- **Tracks A, B and D:** $0. Track D runs in seconds on a laptop. Track A reuses W20's cached embeddings and runs on the CPU. For a W22 judge challenger, re-run the judge where you ran it in W22. Track B needs generation on 541 or 1,319 prompts for two models: use a free Colab T4 with the same small model as your W13 or W15 build, and record the runtime in REPORT.md.
- **Track C (💲):** one session on the same machine as Week 23: [RunPod](https://www.runpod.io/pricing), 1× H100 PCIe 80 GB on Secure Cloud at **$2.89/h** (checked 2026-12-08). Budget 1–2 h (two `lm_eval` GSM8K runs with `--log_samples`, plus one latency pass over the same 1,319 prompts at concurrency 1 for each server). That's **about $3–6**. Follow Week 23's shutdown checklist ([BUILD.md §6](../../w23/build/BUILD.md)) as soon as the files are copied off the pod. Track C is the only paid track, and the course's rented-GPU budget has no line for Week 24, so it is extra spend on top of that budget: choose it only if you accept that, otherwise pick A, B or D, which cost nothing.
- **The grade:** about 40 s on a laptop CPU.

## Security: what you start, and where it listens

Every tool this week opens a port, and almost none of them turn authentication on by default.

- **MLflow:** `mlflow ui --host 127.0.0.1` (or `mlflow server --host 127.0.0.1`), and `mlflow models serve -m models:/<name>@champion -h 127.0.0.1 -p 5002` if you serve a model. Never `0.0.0.0`.
- **vLLM on the pod (track C):** `vllm serve ... --host 127.0.0.1 --port 8000`, and reach it from your laptop with `ssh -L 8000:127.0.0.1:8000 <the pod's SSH command>`. Don't expose an HTTP port in the pod's settings.
- **Ollama (track A judge):** it listens on `127.0.0.1:11434` by default. Leave `OLLAMA_HOST` unset.
- **Prometheus and Grafana (stretch):** in Docker Compose, publish on loopback only (`ports: ["127.0.0.1:3000:3000"]`), and set Grafana's admin password from an environment variable before the first start, not to the default.
- **Keys:** API keys live in environment variables or a `.env` file that `.gitignore` excludes. Never in `PLAN.md`, configs, MLflow parameters or `report.json`, all of which you might share.

Check before you hand in: `lsof -nP -iTCP -sTCP:LISTEN` should show `127.0.0.1` for everything you started.

## Grading rubric (100 points)

| Area | Points | Full marks when |
|---|---|---|
| Correctness of the gate and the kit | 25 | `release_gate` is your Exercise 10 (paired, one-sided, slices); the report's numbers are recomputed exactly; `PLAN.md` was committed before the challenger's results and the decision follows its rule; the monitor is general (no column names hard-coded) and its `last_report` says what moved |
| Target met | 20 | `evaluate.py` prints `build target: PASS` |
| Experiment log and reproducibility | 20 | ≥ 4 MLflow runs tagged with commit, config hash and data hash; `run_a` and `run_b` agree within a tolerance you justify; `requirements.txt` pins versions; one command rebuilds the eval files |
| Write-up | 20 | REPORT.md answers every question in Part 5 with numbers; the failure analysis reads real examples; the model card states limitations and who shouldn't use the model |
| ML Test Score | 15 | all 28 tests scored with evidence (a file, test or command for each nonzero score); the scores are honest (a manual check is 0.5, not 1); the plan to raise the weakest section is concrete |

## 🔥 Stretch goals

- **A canary in miniature.** Serve both models locally behind one function that sends 5% of requests to the challenger, log both models' outputs on every request (shadow mode for the other 95%), and run your gate on the logged requests after 1,000 of them.
- **CUSUM on a live metric.** Replay your eval set in time order (or in a random order with a planted 3-point drop after example 600) and run your Exercise 5 on a standardized rolling error rate. Report the detection delay against the ARL table in notes §6.
- **A dashboard.** Export the monitor's p-values and your latency as Prometheus metrics and chart them in Grafana, on loopback only (see "Security"). Add an alert rule with a stated budget.
- **Label shift.** For a classification capstone, resample the test set to a different class prior, estimate the new prior with your Exercise 9 (BBSE), and show how much accuracy the reweighting recovers.
- **Make it a CI job.** A GitHub Actions workflow that runs your data contract, your unit tests and `evaluate.py` on every push. That's ML Test Score Infra 2–4 automated.
