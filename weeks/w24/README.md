# Week 24 · MLOps and capstone

> **Phase 6: Applied and production** · ~40 h · [← Week 23](../w23/README.md) · [Week H1 →](../h1/README.md) · 📝 **Exam week: Exam 4 (final) on Sunday**
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w24`

> 💡 **Big idea:** A model in production is a bet that tomorrow looks like your training data. MLOps is the bookkeeping that tells you when the bet is going wrong: every model traceable to its code and data, every release decided by a test fixed in advance, and every input watched by alarms with a known false-alarm rate. Think of a pharmacy rather than a lab. The lab is happy when the compound works once. The pharmacy needs the batch record, the release test and the line that rings when patients report side effects. This week you build all three around a model you already have, and you finish the core path.

🎯 **By Sunday you can:**
1. Derive PSI as the symmetrized KL divergence with its noise floor $(B-1)(\frac1n + \frac1N)$, CUSUM from the log-likelihood ratio, the CBPE variance and the paired release-gate sample size, and check each numerically (notes §5–8).
2. Implement hash splits, data contracts, PSI, KS, CUSUM, CBPE, point-in-time joins, MMD with a permutation test, BBSE and a paired one-sided release gate, and pass all 52 tests in `weeks/w24`.
3. Build a drift monitor that alarms on at most 2% of 600 clean batches and catches each of six shifts (mean, scale, category mix, new category, correlation, missing values) on at least 90% of batches.
4. Ship a capstone that `evaluate.py` passes: the release decision recomputed from per-example scores, two runs that match, a model card, and an ML Test Score of at least 2.
5. Find a training/serving-skew bug and a reproducibility bug from their symptoms alone.
6. Take Exam 4 in 3 hours, closed notes, and pass each part with at least 80%.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 MLU LLMOP time-box or its free alternative) | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build + 📝 Exam (CMU Lab 9 2.5 h, capstone 9.5 h, Exam 4 3 h) | 15 |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

This is a standard week. The 3-hour exam comes out of the build time.

## 📺 Watch

All CMU lectures are from [*ML in Production* (CMU 17-645/11-695, Spring 2026)](https://www.youtube.com/playlist?list=PLDS2JMJnJzdmubSKnanmIwzr08cionWm_&hl=en) 🆓, taught by Claire Le Goues and Christian Kästner.

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [CMU MLiP Lecture 17: Process and Technical Debt](https://www.youtube.com/watch?v=puBKuS34ykA) 🆓 | The whole lecture (55 min): the companion to Sculley et al. | 1 h |
| ⭐ | [CMU MLiP Lecture 11: Data Quality](https://www.youtube.com/watch?v=Mr1mh-maTWg) 🆓 | The whole lecture (1 h 13 min): schemas, data linting, drift. Exercises 2–4 | 1.25 h |
| ⭐ | [CMU MLiP Lecture 13: Planning for Operations](https://www.youtube.com/watch?v=OkD75fHsn5Y) 🆓 | The whole lecture (1 h 13 min): service-level objectives, observability, incident response | 1.25 h |
| | [CMU MLiP Lecture 10: Testing in Production](https://www.youtube.com/watch?v=7Fquc4nLjDI) 🆓 | The whole lecture (59 min): telemetry, A/B tests, canaries | 1 h |
| | [CMU MLiP Lecture 8: Automating and Testing ML Pipelines](https://www.youtube.com/watch?v=P1qjoyjF4vQ) 🆓 | The whole lecture (56 min): testing the code around the model, from unit tests to whole pipelines | 1 h |
| | [CMU MLiP Lecture 18: Versioning and Provenance](https://www.youtube.com/watch?v=yDLVD1wJdPo) 🆓 | The whole lecture (21 min): the background for Lab 9 | 0.5 h |
| ⭐ | [FSDL 2022 Lecture 06: Continual Learning](https://www.youtube.com/watch?v=nra0Tt3a-Oc) 🆓 ([playlist](https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur)) | The whole lecture (1 h 5 min): retraining triggers, what to monitor, the data flywheel | 1 h |
| | 🏢 MLU LLMOP, the two hours of LLMOps theory (see [🏢 Internal](#-internal)). **Free alternative:** CMU MLiP [Lecture 9: Deploying a Model](https://www.youtube.com/watch?v=kS-7QQY3mYk) (1 h 1 min) and [Lecture 4: Planning for Mistakes](https://www.youtube.com/watch?v=Bn0TaiJhhcA) (1 h 5 min) | one or the other | 2 h |

## 🎓 University assignment

**CMU 17-445/645/745 *Machine Learning in Production* (Fall 2026), Lab 9: Data, Pipeline & Model Versioning with DVC and MLflow.** [Handout](https://github.com/mlip-cmu/f2026/blob/ee632b6f5018e2b3f97b0d8ea82057b27a0b1ef9/labs/lab09.md) · [Starter repo](https://github.com/aku134/mlip-lab-9/tree/556900e81b6983d53eaee58c878f23baee8c17dc)

You version a Random Forest pipeline on the Breast Cancer Wisconsin data with DVC, track it with MLflow, serve a champion and a challenger side by side, and rebuild a registered model from its lineage. It's the hands-on version of notes §4, and the provenance half of your capstone.

```bash
git clone https://github.com/aku134/mlip-lab-9 ~/ml-assignments/cmu-mlip-lab09
cd ~/ml-assignments/cmu-mlip-lab09 && git checkout 556900e81b6983d53eaee58c878f23baee8c17dc
python3 --version      # the handout needs Python 3.10+; the macOS system Python is too old
python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt
# In a second terminal (venv active). Loopback only: by default the tracking server has no authentication.
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001
# Task 3 serving, also on loopback:
#   mlflow models serve -m models:/breast-cancer-classifier@champion   -h 127.0.0.1 -p 5002 --env-manager local
#   mlflow models serve -m models:/breast-cancer-classifier@challenger -h 127.0.0.1 -p 5003 --env-manager local
```

The lab has no autograder: each deliverable is a check-off with a TA. You grade yourself against the handout's three deliverables:
- **Wednesday (1.5 h):** Task 1 (DVC data versions, `dvc repro`, the DAG, `dvc exp` with `max_depth` 1, 2 and 5) and Task 2 (the six TODOs in `scripts/train.py` and `scripts/evaluate.py`; at least 4 complete MLflow runs, each from a commit). Deliverable 1: fill in the comparison table.
- **Thursday (1 h):** Task 3 (register, alias, serve both on ports 5002 and 5003, run `scripts/compare_serving.py`, decide whether to promote, and find out what a running server needs before it sees an alias move). Task 4 (rebuild version 1 from the registry alone, and match its metrics exactly). Deliverables 2 and 3, and the six reflection questions.

If you work on a remote machine, open the UI through an SSH tunnel (`ssh -L 5001:127.0.0.1:5001 you@host`) rather than binding to `0.0.0.0`. The course shares its materials under a Creative Commons license, but its collaboration policy restricts posting solutions, even after the course: don't publish your filled-in TODOs or the comparison table.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 2.5 h |
| ⭐ | Sculley et al. 2015, with the [paper guide](../../papers/ml-tech-debt.md) | see 📄 | 1.25 h |
| ⭐ | Breck et al. 2017, *The ML Test Score* | skim card below; Tables I–V | 0.5 h |
| | [Kästner, *Machine Learning in Production* (the CMU book), ch. 16: Data Quality](https://mlip-cmu.github.io/book/16-data-quality.html) 🆓 | "Drift and Data-Quality Monitoring" and "Data Integrity with Data Schemas" | 0.25 h |
| | [CMU book, ch. 19: Testing and Experimenting in Production](https://mlip-cmu.github.io/book/19-testing-and-experimenting-in-production.html) 🆓 | "Measuring Model Quality in Production" and "Canary Releases" | 0.25 h |
| | [CMU book, ch. 22: Technical Debt](https://mlip-cmu.github.io/book/22-technical-debt.html) 🆓 | "Technical Debt in Machine-Learning Projects" and "Managing Technical Debt" | 0.25 h |
| | [CMU book, ch. 24: Versioning, Provenance, and Reproducibility](https://mlip-cmu.github.io/book/24-versioning-provenance-and-reproducibility.html) 🆓 | "Versioning Models and Experiment Tracking", "Data Provenance and Lineage", "Reproducibility" | 0.5 h |
| ⭐ | [Chip Huyen, *Data Distribution Shifts and Monitoring*](https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html) 🆓 | all: the taxonomy of shifts, and why label-free monitoring is hard (notes §5 and §7) | 0.5 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Sculley et al., *Hidden Technical Debt in Machine Learning Systems* (NeurIPS 2015) | deep | [papers/ml-tech-debt.md](../../papers/ml-tech-debt.md) | `exercises.py` #2 |
| Breck et al., *The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction* (IEEE Big Data 2017) | skim | card below | capstone, Part 3 |

**Skim card: *The ML Test Score* (Breck, Cai, Nielsen, Salib and Sculley, 2017).** What: 28 concrete tests, 7 each for data, model, infrastructure and monitoring, that turn Sculley et al.'s debts into a checklist. Why: you can't pay down debt you don't measure. Key result: half a point for a test done by hand, a full point for an automated one, and the final score is the *minimum* of the four section sums. In interviews with 36 teams at Google, the authors call the training/serving-skew test (Monitor 3) "perhaps the most important and least implemented", and integration testing (Infra 3) had much lower adoption than most tests. Look at Tables I–IV (the 28 tests) and Table V (what each score band, from 0 up to above 5, means). [PDF](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/46555.pdf)
- Q1: Why is the score the minimum over the sections and not the sum? What behavior would a sum reward?
- Q2: Which three tests would you automate first on your capstone, and which section does each raise?

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [MLU: *Operationalizing Generative AI with LLMOps* (LLMOP)](https://portal.mlu.aws.dev/courses/operationalizing-gen-ai-llmops/) 🏢 | About 6 h in total, by the portal: 1 h of lab setup, 2 h of LLMOps theory and 3 h of labs. The theory covers how a RAG-based generative-AI service is run in production: CI/CD for prompts and components, evaluation, dashboards, canary testing and an andon-cord kill switch. It's the LLM version of notes §8–9. The portal gives no per-lecture lengths. The labs need an Amazon developer environment (Brazil, GitFarm), so they're 🔥 | 2 h time-box (the theory), counted in 📺 |
| [Broadcast: *AIML216: Data Science; Building a Unified, AWS‑Native Monitoring Architecture for GenAI and Predictive ML on SageMakerAI*](https://broadcast.amazon.com/videos/1906165) 🏢 | A talk on one monitoring architecture for both predictive models and generative-AI apps on SageMaker AI: drift and data-quality reports computed with Evidently (this week's code reading), model-quality checks against late ground truth, and LLM requests logged and scored as MLflow traces. Compare its design with your capstone monitor | 🔥, about 45 min (estimated from the transcript; no length shown) |

## 🔍 Code reading

**[evidentlyai/evidently, `src/evidently/legacy/calculations/stattests/`](https://github.com/evidentlyai/evidently/tree/34771fe41c08ca074d96a52aaf4a45cd640cbaf5/src/evidently/legacy/calculations/stattests)** (commit `34771fe`, 2026-09-11). This is the drift-detection core of a widely used open-source drift library, and it makes a different set of trade-offs from your capstone monitor. Read [`registry.py` lines 137–160](https://github.com/evidentlyai/evidently/blob/34771fe41c08ca074d96a52aaf4a45cd640cbaf5/src/evidently/legacy/calculations/stattests/registry.py#L137-L160) (how a test is chosen), [`psi.py` lines 37–56](https://github.com/evidentlyai/evidently/blob/34771fe41c08ca074d96a52aaf4a45cd640cbaf5/src/evidently/legacy/calculations/stattests/psi.py#L37-L56) with [`utils.py` lines 16–60](https://github.com/evidentlyai/evidently/blob/34771fe41c08ca074d96a52aaf4a45cd640cbaf5/src/evidently/legacy/calculations/stattests/utils.py#L16-L60), [`ks_stattest.py` lines 36–50](https://github.com/evidentlyai/evidently/blob/34771fe41c08ca074d96a52aaf4a45cd640cbaf5/src/evidently/legacy/calculations/stattests/ks_stattest.py#L36-L50), [`wasserstein_distance_norm.py` lines 37–52](https://github.com/evidentlyai/evidently/blob/34771fe41c08ca074d96a52aaf4a45cd640cbaf5/src/evidently/legacy/calculations/stattests/wasserstein_distance_norm.py#L37-L52), and `get_dataset_drift` in [`data_drift.py` lines 402–410](https://github.com/evidentlyai/evidently/blob/34771fe41c08ca074d96a52aaf4a45cd640cbaf5/src/evidently/legacy/calculations/data_drift.py#L402-L410). Answer before checking [notes.md](notes.md#code-reading-answers):
1. Which test does `_get_default_stattest` choose for a numeric column with 5,000 reference rows and many distinct values, at what default threshold, and what does that threshold mean in standard deviations? Why switch tests at 1,000 rows?
2. The docstring of `get_binned_data` says "based on reference quantiles". What does the code actually do for a numeric column, and what does that do to PSI values from different batches?
3. A category never seen in the reference appears in 2% of the current rows. What does the zero-fill rule (lines 44–58) make it contribute to PSI, and is it flagged at the 0.1 threshold? What if it's 1%?
4. With `drift_share=0.5`, which of the capstone grader's six shifts would `get_dataset_drift` report on its 8 columns? What does that rule buy, and what does it cost?
5. KS flags `p_value <= threshold`; the normalized Wasserstein test flags `value >= threshold`. How does each behave as $n$ grows, on clean data and under a small fixed shift?

## 🧪 Exercises

Run: `pytest weeks/w24 -q` (tests) · `python check.py weeks/w24` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `stable_split` | `exercises.py` | A salted sha256 hash split: the same in every process, stable as data grows, nested, group-aware (notes §2) |
| 2 | `validate_batch` | `exercises.py` | A data contract that reports every violation: Sculley et al. §3 and §8; ML Test Score Data 1 (§3) |
| 3 | `psi` | `exercises.py` | PSI at reference deciles, with open-ended end bins and an ε floor (§5.1) |
| 4 | `ks_2samp` | `exercises.py` | The two-sample KS statistic and its asymptotic p-value from the Kolmogorov series, checked against SciPy (§5.2) |
| 5 | `cusum` | `exercises.py` | Two-sided CUSUM from the log-likelihood ratio; the alarm time and both paths (§6) |
| 6 | `cbpe_accuracy` | `exercises.py` | Accuracy and its standard deviation without labels, from calibrated confidences (§7.1) |
| 7 | `point_in_time_join` | `exercises.py` | A leakage-free as-of join: strictly earlier, with an inclusive TTL, matching `merge_asof` (§3.2) |
| 8 | `mmd2_unbiased`, `mmd_permutation_test` | `exercises.py` | The unbiased MMD² with the median heuristic, and a valid permutation p-value: Gretton et al. 2012 (§5.3) |
| 9 | `bbse` | `exercises.py` | Black-box shift estimation: solve $Cw = \mu$ for the label-shift weights (Lipton et al. 2018; §7.2) |
| 10 | `promotion_gate` | `exercises.py` | A paired, one-sided release gate with superiority or non-inferiority and slice checks (§8) |
| D1 | 🐛 The churn model scores AUC 0.81 on the test set, but online a customer's score depends on who shares the request, and single-customer requests return `nan` | `debug_serving_skew.py` | find and fix the silent bug |
| D2 | 🐛 Two training runs from the same commit, data and seed write different fingerprints, and the scoring job sometimes disagrees with training | `debug_repro_features.py` | find and fix the silent bug |

## 🛠 Build: the capstone, one model change shipped like a production team

Pick a track: A (W20 retrieval or the W22 judge), B (your W13 or W15 model on IFEval or GSM8K), C (W23 serving, non-inferiority plus latency) or D (tabular). Pre-register a champion-vs-challenger decision, run it on at least 300 paired examples with at least 2 slices, make training reproducible, write a model card and a 1,000-word report, score yourself on the 28-test ML Test Score, and build a drift monitor with a stated alarm budget. **Target:** `python weeks/w24/build/evaluate.py --dir ~/capstone` prints `build target: PASS`. It recomputes your release gate from the per-example file (lcb > 0, or non-inferiority within 0.01 and p95 latency ≤ 0.8× for track C), checks that two runs agree, checks that the ML Test Score is at least 2, and attacks your monitor with synthetic traffic: at most 2% false alarms on 600 clean batches, and at least 90% detection for each of six shifts. **Compute:** CPU or free Colab, $0 (track C is 💲 at about $3–6 on one H100 hour or two). Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (25 min):** MMD with a permutation test. Delete your `mmd2_unbiased` and `mmd_permutation_test`, rewrite them from the blank functions, then run `pytest weeks/w24 -k mmd`.
- **Timed coding (15 min):** the release gate. Same drill with `promotion_gate`: `pytest weeks/w24 -k promotion_gate`.
- **System design (45 min):** design the ML system for card-fraud scoring at 2,000 transactions per second, with chargeback labels arriving 30–90 days late. Cover how you'd know, within a day, that the model has gone wrong. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline). Spend the last 35 min checking yourself against it.

## 🆕 State of the art (December 2026)

- **MLflow 3.18.0**: adds experimental online evaluation (code-based checks that run on new traces and multi-turn conversations as they arrive), a revamped evaluation and trace comparison for finding regressions, and an experimental Python API for statistical comparison of evaluation runs, to tell real improvements from noise: notes §8's gate, built into the tracker. It also fixes a FileStore path-traversal vulnerability (CVE-2026-53995), another reason to keep the server on loopback and up to date. Source: https://github.com/mlflow/mlflow/releases/tag/v3.18.0 (verified 2026-12-08)
- **Monitoring-by-betting for unstructured data**: Zhou et al. (with Saria and Feng) turn sequential change detection into a betting game. The bettor keeps updating its guess of the shift direction (from embeddings, or from LLM-proposed concepts), and their "asymptotic e-detectors" still control the average run length to a false alarm with calibration sets as small as 30. This is the LLM-era version of notes §5.3 and §6, and it was tested on a clinical AI-scribe deployment. Source: https://arxiv.org/abs/2610.17399 (verified 2026-12-08)
- **CALD, detecting *harmful* shift in tabular foundation models**: Nguyen, Bergström, Rabanser and Krishnan fine-tune a TabPFN or TabICL decoder to disagree with its test predictions while staying accurate on an in-distribution anchor set. The resulting anchor loss gives a one-sided, label-free test that alarms when the model is likely to fail, with fewer false alarms on benign shifts. It answers notes §5's "input drift is not harm". Source: https://arxiv.org/abs/2611.34767 (verified 2026-12-08)
- **Better drift detection doesn't always mean better models**: Vaquet and Hinder find, on synthetic data streams with real drift, that detection-triggered retraining helps under severe drift, but under mild drift false alarms and too many updates hurt, and passive adaptation does as well. Budget your alarms (notes §5.4), and don't wire every alarm to a retrain. Source: https://arxiv.org/abs/2611.37631 (verified 2026-12-08)

## 🔥 Stretch

- **CMU MLiP Fall 2026 Lab 8: Monitoring with Prometheus and Grafana** ([handout](https://github.com/mlip-cmu/f2026/blob/ee632b6f5018e2b3f97b0d8ea82057b27a0b1ef9/labs/lab08.md), [starter at `818d82e`](https://github.com/VedikaAgarwal2003/mlip-lab8-monitoring/tree/818d82e65e813372313b1ffaf264dd92462fd22c)). Use its `--demo` mode (synthetic events, no Kafka tunnel). **Fix its exposures before the first `docker compose up`:**
  - In `docker-compose.yaml`, change Prometheus's `ports: ['9090:9090']` to `ports: ['127.0.0.1:9090:9090']` and Grafana's `ports: ['3000:3000']` to `ports: ['127.0.0.1:3000:3000']`.
  - Delete node-exporter's `ports: ['9100:9100']` line. Prometheus scrapes it over the Compose network as `node-exporter:9100`, so nothing needs to be published.
  - Add `environment: ['GF_SECURITY_ADMIN_PASSWORD=${GRAFANA_ADMIN_PASSWORD:?set in .env}']` to the Grafana service, and put the password in a gitignored `.env`, so Grafana never starts with its default admin password.
  - `kafka-monitoring.py` line 86, `start_http_server(8765, addr='0.0.0.0')`, publishes the exporter on every interface. On Docker Desktop (macOS, Windows), change it to `addr='127.0.0.1'`: `host.docker.internal` reaches the host's loopback there. On Linux, bind it to the Docker bridge gateway instead (for example `addr='172.17.0.1'`, the address of `docker0`), never `0.0.0.0`.
  - Then check with `lsof -nP -iTCP -sTCP:LISTEN`: only `127.0.0.1` (or the bridge gateway on Linux) should appear.
- **[Made With ML](https://github.com/GokuMohandas/Made-With-ML/tree/3361aeb8ddfc2affdba9f545c978c38c85cee764)** (Goku Mohandas, at `3361aeb`): an end-to-end MLOps course repo (Ray, MLflow, testing, CI/CD). Run its local path only, with two fixes. README line 245, `mlflow server -h 0.0.0.0 -p 8080 ...`, becomes `mlflow server -h 127.0.0.1 -p 8080 ...`. For serving, start Ray with `ray start --head --node-ip-address=127.0.0.1 --dashboard-host=127.0.0.1`, because by default a Ray cluster accepts jobs from anyone who can reach it. Skip the Anyscale sections, which open a public port URL. The course site madewithml.com refused automated checks, so the repo is the source here.
- 🏢 The LLMOP labs (3 h plus 1 h of setup, in an Amazon developer environment) and the AIML216 talk above.
- [FSDL 2022 Lab 08: Monitoring](https://www.youtube.com/watch?v=-mKzxSC0r7w) (31 min) and CMU MLiP [Lecture 12: Scaling the System](https://www.youtube.com/watch?v=t0ujo3NoPZo) (1 h 12 min).
- Replace Bonferroni in your capstone monitor with Holm, and measure the detection gain at the same false-alarm rate. Then add an MMD test on all numeric columns and see whether it can replace the 15 pairwise correlation tests.

## 🗓 Day by day

- **Mon (4.5 h):** notes §0–2 and the start of §3 (0.5) · CMU Lecture 17 (1) · Sculley et al. with the guide (1.25) · Exercises 1–2 (0.75) · capstone Part 1: pick a track, pre-register in `PLAN.md` (1)
- **Tue (4.5 h):** CMU Lecture 11 (1.25) · notes §5.1–5.2 (0.5) · CMU book ch. 16 (0.25) · Huyen (0.5) · Exercises 3–4 (1) · capstone Part 2: the gate and the provenance (1)
- **Wed (4.5 h):** FSDL Lecture 06 (1) · notes §5.3, §6 and §7.1 (0.5) · Exercises 5–6 (0.75) · Exercise 8 (0.75) · Lab 9 Tasks 1–2 (1.5)
- **Thu (4.5 h):** CMU Lecture 13 (1.25) · notes §3.1–3.2, §4, §5.4 and §7.2 (0.5) · Exercises 7 and 9 (1.25) · Lab 9 Tasks 3–4 (1) · ML Test Score skim (0.5)
- **Fri (4.5 h):** 🏢 MLU LLMOP theory, or CMU Lectures 9 and 4 (2) · CMU Lecture 10 (1) · notes §8–11 (0.5) · Exercise 10 (0.5) · CMU book ch. 19 (0.25) and ch. 22 (0.25)
- **Sat (9 h):** CMU Lecture 8 (1) · CMU Lecture 18 (0.5) · CMU book ch. 24 (0.5) · debug drills D1 and D2 (1) · capstone Parts 3–4: run the decision, build the monitor (6)
- **Sun (8.5 h):** capstone Part 5: card, report, `evaluate.py` PASS (1.5) · code reading (2) · interview drills (2) · 📝 [Exam 4](../../exams/e4/exam.md), 3 h, closed notes (3)

Total: 40 h.

## 📝 Exam 4

[Exam 4](../../exams/e4/exam.md) is the final exam of the core path. Its scope is stated at the top of the exam. Take it on Sunday in one sitting: 3 hours, closed notes, no AI assistants, a timer running. Part A is written. Part B is coding from blank files, graded by its tests. Passing means at least 80% on each part. Grade it with its rubric afterwards, and redo every question you lost points on. A failed exam means a review week built from the topics you missed, before you start the hardware track.

## ✅ Gate (all required before Week H1)

- [ ] `python check.py weeks/w24` shows ✅
- [ ] CMU Lab 9: all three deliverables done and checked against the handout (DAG and `dvc exp` comparison, at least 4 MLflow runs, two models served side by side with a promotion decision, a rebuilt run whose metrics exactly match version 1), and the six reflection questions answered in your journal
- [ ] `python weeks/w24/build/evaluate.py --dir ~/capstone` prints `build target: PASS`, and `REPORT.md` and `MODEL_CARD.md` are in your journal
- [ ] Exam 4 taken under exam conditions and graded, with at least 80% on each part
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. A model that did well offline fails online although "nothing changed". Name three mechanisms, and the test that catches each.
  2. What is PSI, how does it relate to KL, and why can a KS test call a harmless shift "highly significant"?
  3. You run twenty drift tests per batch at 0.05 each. How often does a clean batch alarm, and how do you fix it?
  4. Derive the CUSUM update. What do $k$ and $h$ control?
  5. Labels arrive 60 days late. How do you estimate accuracy now, and when does the estimate lie?
  6. Why does a release gate use paired differences and a one-sided bound? How many examples do you need to detect a 5-point gain?

## 🆘 Stuck?

- **`code_version()` ends in `-dirty`:** you have uncommitted changes to tracked files. Commit, then rerun both runs; `evaluate.py` compares the commit strings exactly.
- **"report numbers match the recomputed gate" fails:** you edited `per_example.csv` or `report.json` after `write_eval`, or your `release_gate` differs from Exercise 10 (a two-sided z, an unpaired standard error, `ddof=0`). Rerun `write_eval`, never edit its outputs.
- **The two runs differ:** look for unseeded randomness, a `set` or `dict` order (D2), multithreaded reductions, or data read from a moving source. Hash the inputs of each stage and find the first one that differs.
- **The monitor's false-alarm rate is too high:** count your tests per batch. With $m$ tests at level $\alpha$ each, expect about $m\alpha$ false alarms per batch. Correct the level (notes §5.4) and remeasure with `--monitor-only`.
- **One shift is never detected:** ask which test *could* see it. A test that drops NaN can't see new nulls; a chi-square over the reference's categories can't see a new one; per-column tests can't see a correlation change.
- **`--monitor-only` is slow:** use `--seeds 3` while you iterate (about 12 s for the reference), and the default 10 seeds for the graded run. A permutation test inside `check()` is the usual culprit.
- **Track A or B: the gate says inconclusive (lcb ≤ 0) although the challenger looks better:** your eval set is under-powered for the gain you have. Use the power table in [BUILD.md](build/BUILD.md), and report "inconclusive" honestly, or compare against a weaker champion. Never shrink the margin or drop a slice after seeing the results.
- **The MLflow UI isn't reachable from your laptop:** you're on a remote machine. Use `ssh -L 5001:127.0.0.1:5001 you@host` and keep the server on `127.0.0.1`.
- **`check.py` is below 100%:** run `pytest weeks/w24 -k <name> -q`. Each assertion message names the likely mistake.
