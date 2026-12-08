# ML Guide Expansion: Implementation Plan

> **For agentic workers:** this plan is executed by a Workflow fan-out (the user asked for full-speed parallel agents). Every content agent follows `docs/AUTHORING.md`, which is the contract. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Build the 32-week, ~40 h/week, auto-graded course specified in `docs/specs/2026-12-08-ml-guide-expansion-design.md`.

**Architecture:** A small Python grading framework (`mlgrade.py`, `conftest.py`, `check.py`, `tools/linkcheck.py`) plus a strict authoring contract. One agent builds each week inside its own folders, so agents never touch the same files. A second, adversarial agent reviews and fixes that week. A phase's exam is written once all of that phase's weeks are done. Two integration agents then generate the shared files (`README.md`, `plan.md`, `resources.md`, `glossary.md`, `interview.md`) from the per-week `manifest.json` files. Only the orchestrator commits.

**Tech stack:** Python 3.12 venv at `~/ml-env` (numpy 2.5.5, torch 2.15.0, scipy 1.18.1, scikit-learn 1.9.1, pandas 3.1.2, pytest 9.2.0), Markdown, and the Workflow tool.

---

## File structure

| Path | Responsibility | Written by |
|---|---|---|
| `mlgrade.py` | Loads your file or, with `ML_SOLUTIONS=1`, the mirrored solution | Task 1 ✅ |
| `conftest.py`, `pytest.ini` | Fixed seeds; skip `gpu`/`neuron` tests when the hardware is missing; importlib mode | Task 1 ✅ |
| `check.py` | Progress table, gate status, `--verify` (solutions pass, stubs fail, solution files exist) | Task 1 ✅ |
| `tools/linkcheck.py` | Fetches external links and lists internal ones | Task 1 ✅ |
| `tools/tests/test_framework.py` | 23 tests for the above | Task 1 ✅ |
| `docs/AUTHORING.md`, `templates/*`, `docs/papers-allocation.md` | The contract, the templates, and which paper belongs to which week | Task 2 ✅ |
| `weeks/<id>/…`, `solutions/weeks/<id>/…`, `papers/<slug>.md` | One week's content | Task 3 (W1), Task 5 (the rest) |
| `exams/<eid>/…`, `solutions/exams/<eid>/…` | Phase exams | Task 5 |
| `README.md`, `plan.md`, `resources.md`, `glossary.md`, `interview.md` | Shared overview files, built from the manifests | Task 6 |

## Task 1: Grading framework ✅ (commit ce643f8)

- [x] Write `tools/tests/test_framework.py`: loader switching, missing solution, ordering, junit parsing, gate labels, `verify` catching weak tests, wrong solutions and missing solution files, target discovery, URL extraction, internal-host detection.
- [x] Run it: it failed (`ModuleNotFoundError: check`).
- [x] Implement `mlgrade.py`, `conftest.py`, `pytest.ini`, `check.py`, `tools/linkcheck.py`, `requirements.txt` (pinned to the installed versions).
- [x] Run it: `~/ml-env/bin/python -m pytest tools/tests -q` gives **23 passed**.
- [x] Smoke-test linkcheck on the old `resources.md` and `plan.md`: 132 external links, 1 dead (`gfxcourses.stanford.edu/cs149`, fixed in Task 6).
- [x] Commit.

## Task 2: Authoring contract ✅ (commit ce643f8)

- [x] `docs/AUTHORING.md`: ownership, README rules, lecture notes, exercise and test rules, university assignments, builds, papers, freshness research, internal material, manifest schema, the final checks.
- [x] `templates/week_README.md`, `templates/paper_guide.md`.
- [x] `docs/papers-allocation.md`: ~58 deep papers, each owned by exactly one week.
- [x] Spec updated with `notes.md`, `build/` and `manifest.json` (from the user's "real classroom" request).

## Task 3: The W1 pilot (reference week)

- [ ] One agent builds `weeks/w01` to AUTHORING.md, and reports "lessons for the other authors".
- [ ] The orchestrator reviews it:
  ```bash
  cd ~/ml-learning
  ~/ml-env/bin/python check.py --verify weeks/w01          # expect: verify: OK
  ~/ml-env/bin/python tools/linkcheck.py weeks/w01 papers/matrix-calculus.md   # expect: 0 failed
  ```
  Then read the README, the notes, the tests and the build handout for quality.
- [ ] Fold the pilot's lessons into `docs/AUTHORING.md`.
- [ ] Commit: `git commit -m "Add Week 1 (reference week)"`.

## Task 4: Week roster for the fan-out

| id | Title | Budget | Original guide section to migrate |
|---|---|---|---|
| w02 | Probability, statistics, MLE | standard | Week 2 |
| w03 | Classical ML | standard | Weeks 2–3 |
| w04 | Backprop from scratch | heavy (CS231n A1) | Week 4 |
| w05 | Training nets well, CNNs | heavy (CS231n A2) | Week 6 |
| w06 | Word vectors, RNN language models | heavy (CS224n A1–A2) | Week 5 |
| w07 | Attention and Transformers | heavy (CS224n A3–A4, CS231n A3) | Week 7 |
| w08 | Tokenizer and Transformer LM | heavy (CS336 A1 part 1) | Week 8 |
| w09 | Training loop and speed run | heavy (CS336 A1 part 2) | Week 8 |
| w10 | Systems: profiling, Triton FlashAttention, DDP | heavy (CS336 A2) | S4 (partly) |
| w11 | Scaling laws and modern architectures | heavy (CS336 A3) | Week 12 (Chinchilla) |
| w12 | Data: filtering and dedup | heavy (CS336 A4) | — |
| w13 | SFT, LoRA, chat data | standard | Week 9 |
| w14 | RL foundations | heavy (CS285 HW1–2) | — |
| w15 | Reward models, PPO for LLMs, DPO | standard | Week 9 |
| w16 | RL for reasoning: GRPO | heavy (CS336 A5) | Week 12 (DeepSeek-R1) |
| w17 | The full pipeline: nanochat | standard | — |
| w18 | Diffusion and flow matching | standard | — |
| w19 | ViT, CLIP, VLMs | standard | Week 6 (vision parts) |
| w20 | Prompting, embeddings, RAG | standard | Week 10 |
| w21 | Agents, tool use, MCP | standard | Week 11 |
| w22 | Evals | standard | Week 11 |
| w23 | Inference and serving | standard | Week 12, S6 |
| w24 | MLOps and capstone | standard | Week 12 |
| h1 | Rooflines and architecture | standard | S1 |
| h2 | DL Systems I: the *needle* autograd framework | heavy (DLSys HW0–1) | — |
| h3 | DL Systems II: NN library and backends | heavy (DLSys HW2–3) | — |
| h4 | CUDA basics | standard | S2 |
| h5 | Fast matmul and Tensor Cores | standard | S3 |
| h6 | Triton and FlashAttention, in depth | standard | S4 |
| h7 | TPU and Trainium | standard | S5 |
| h8 | Multi-chip and efficient ML | standard | S6 |

**Exam groups:**

| Exam | Covers | Written once these weeks are reviewed |
|---|---|---|
| e1 | w01–w05 | w02–w05 |
| e2 | w06–w12 | w06–w12 |
| e3 | w13–w17 | w13–w17 |
| e4 (final) | w18–w24, cumulative | w18–w24 |
| hw | h1–h8 | h1–h8 |

## Task 5: Fan-out workflow (Build → Review → Exam)

The five exam groups run in parallel. Within each group, every week goes through `pipeline(build, review)` with no barrier between stages. Each group's exam waits for that group's weeks only.

**Build brief (per week):**
- Read AUTHORING.md, the spec, the templates, your allocation row, and the reference week `weeks/w01`.
- Migrate the listed section of the original guide (`git show a6199ca:plan.md`).
- Fit the week to 40 h, and move overflow to 🔥 with a note.
- Run the AUTHORING §11 checks.
- Return the report.

**Review brief (per week, adversarial, edits in place):**
1. Rerun the §11 checks.
2. Hunt for tests that would accept a plausible wrong implementation, and add tests that catch it.
3. Check every derivation numerically.
4. Check each paper's section numbers and one equation against the paper.
5. Spot-check 5 🆕 and *Since then* claims.
6. Check assignment links point to the newest offering.
7. Check hours, template completeness and the manifest.
8. Raise rigor where it's weak.

The review returns structured output: `{id, verify_ok, linkcheck_failed, issues: [{severity, what, fixed}], unverified: []}`.

**Exam brief:**
- Files: `exams/<eid>/exam.md` (Part A, 100 points, 8–12 questions), `exam.py` and `test_exam.py` (Part B, 4–6 coding problems), plus `solutions/exams/<eid>/exam.py` and `answers.md` (worked answers and rubric).
- The questions must be new, and at least two must combine material from several weeks.
- `check.py --verify exams/<eid>` must print `verify: OK`.

- [ ] Launch the workflow, with W1 done and AUTHORING.md updated.
- [ ] On completion, read the structured reviews and list any week with `verify_ok=false` or linkcheck failures.
- [ ] Commit: `git commit -m "Add weeks w02–w24, h1–h8 and exams"`.

## Task 6: Integration (two agents, in parallel, after Task 5)

- [ ] **Overview agent:** rewrite `README.md` (start here: 32 × 40 h, the weekly package, gates, grading commands, setup, compute and the GPU budget summed from the manifests, safety, the rules that make it stick, adjust-to-goal) and `plan.md` (a roadmap table of all 32 weeks and the exams, linking to `weeks/<id>/README.md`, with one paragraph per week).
- [ ] **Library agent:** regenerate `resources.md` from the manifests (deduplicated; sections for university courses and assignments, books, online courses, 🏢 internal, repos, practice platforms, datasets, a papers index linking the guides, and compute). Replace the 4 retired MLU courses and the dead CS149 link. Merge the manifest glossary terms into `glossary.md`, keeping the existing entries. Write `interview.md` (every drill by week, with commands).
- [ ] Both run `tools/linkcheck.py` on their files: 0 failed.
- [ ] Commit.

## Task 7: Final verification (orchestrator)

- [ ] `~/ml-env/bin/python -m pytest tools/tests -q`: all pass.
- [ ] `~/ml-env/bin/python check.py --verify $(ls -d weeks/* exams/*)`: `verify: OK`. List the GPU tests not verified on this Mac.
- [ ] `~/ml-env/bin/python check.py`: every target ⛔ (stubs), with nothing "not built".
- [ ] `~/ml-env/bin/python tools/linkcheck.py weeks papers exams README.md plan.md resources.md glossary.md interview.md`: 0 failed.
- [ ] Relative-link check: every `](../…)` and `](…md)` target exists.
- [ ] Manifest totals: each week's hours are 40 ± 2, and the GPU cost sum is ≤ $200.
- [ ] `grep -rn "amazon\|a2z\|aws.dev" weeks/*/*.py solutions exams --include=*.py` finds nothing (no internal content in code).
- [ ] Commit, then report to the user, including anything unverified.
