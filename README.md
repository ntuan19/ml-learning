# 🚀 START HERE: Your ML → LLM → AI Hardware Course

This is an intense, hands-on, auto-graded course that takes you from "I can code" to "I can pretrain, post-train, evaluate and serve LLMs, and I can write the kernels they run on."

- **Length:** 32 weeks: 24 core weeks (foundations → sequence models → pretraining → post-training → beyond text → applied and production), then an 8-week hardware track (rooflines, DL systems, CUDA, Triton, TPU and Trainium, multi-chip).
- **Time:** about **40 hours a week**. Every week's hours add up to 40 ± 2. 🔥 stretch items are extra.
- **Level:** a demanding graduate program (Stanford, MIT, CMU, Berkeley). The university assignments are done **in full**: Stanford CS336 A1–A5, CS231n A1–A3, CS224n A1–A3, Berkeley CS285 HW1–HW2, CMU 10-414 DLSys HW0–HW3, MIT 6.S184 and 6.5940 labs, plus CS149, MIT 6.S894 and others where they fit.
- **Grading:** every week has auto-graded exercises and debug drills (`pytest`), the assignment's own tests, a build with a numeric target checked by a script, and no-notes gate questions. Five 3-hour exams check that it stuck.
- **Cost:** everything required is free except 6 rented-GPU builds, about **$185 in total** (see [💻 Compute](#-compute-and-the-gpu-budget)). Paid books are marked 💲 and always have a free alternative.
- **Dates:** Week 1 starts **Monday 2026-12-14**; the course ends **Sunday 2027-07-25**. The full calendar is in [plan.md](plan.md).

---

## 📁 What's in this folder

| Path | What it's for | When to open it |
|---|---|---|
| **README.md** | This page: how the course works, grading, setup, compute, safety, the rules | Day 1, and whenever you feel lost |
| **[plan.md](plan.md)** | **The schedule.** Roadmap, dated calendar, one paragraph per week, phase checkpoints | Every Monday |
| `weeks/<id>/` (`w01`…`w24`, `h1`…`h8`) | One folder per week. Start at its `README.md`, for example [weeks/w01/README.md](weeks/w01/README.md) | Every day |
| ↳ `README.md` | The week guide: big idea, hour budget, what to watch, read and do each day, the gate | Every day of that week |
| ↳ `notes.md` | Our own lecture notes: concepts, full derivations, worked examples, gate answers (collapsed) | Before and after each lecture block |
| ↳ `exercises.py`, `debug_*.py` | Stubs you fill in, and code with one planted silent bug each | 🧪 exercise days |
| ↳ `test_exercises.py` | The tests that grade them. Read them only after you've tried | When a test fails and you're stuck |
| ↳ `build/BUILD.md`, `starter.py`, `evaluate.py` | The project handout, a skeleton, and the script that checks the numeric target | 🛠 build days |
| ↳ `manifest.json` | Machine-readable summary of the week (hours, resources, cost). This page and plan.md are built from them | Rarely |
| `exams/<eid>/` (`e1`…`e4`, `hw`) | The five timed exams: `exam.md` (Part A, written), `exam.py` and `test_exam.py` (Part B, coding) | Exam Sundays only |
| `solutions/` | Reference solutions for the weeks and exam answer keys. **Open only after you've finished and graded yourself** | After grading |
| `papers/<slug>.md` | Deep reading guides for about 60 papers, linked from each week's 📄 section | When a week assigns one |
| [resources.md](resources.md) | The full library: books, courses, Amazon courses, datasets, papers | When you want an alternative or more depth |
| [glossary.md](glossary.md) | Key terms in plain English with an analogy | When you hit a word you don't know |
| [drills.md](drills.md), [roofline_bench.py](roofline_bench.py) | Hardware self-test with answers, and a ready-to-run GPU benchmark | Hardware track |
| [check.py](check.py), `conftest.py`, `mlgrade.py` | The grading framework | Every Sunday |
| [requirements.txt](requirements.txt) | Pinned packages for the auto-graded tests | Setup |
| `docs/` | The [design spec](docs/specs/2026-12-08-ml-guide-expansion-design.md) and the [authoring guide](docs/AUTHORING.md) | If you want to know why the course is built this way |
| `~/ml-assignments/` (outside this folder) | Your clones of the university assignments | Every 🎓 block |

---

## 🧭 How a week works

Each Monday, open that week's `weeks/<id>/README.md` (the [roadmap](plan.md#1-roadmap) links them all). Read the 💡 *Big idea* and the 🎯 *By Sunday* outcomes first, then follow the 🗓 *Day by day* plan.

### The package

Every week has the same layout:

```
## Week N · Topic
💡 Big idea            ← the intuition in 2–3 plain sentences. Read this first.
🎯 By Sunday           ← 4–6 measurable outcomes
⏱ Hour budget          ← where the 40 hours go
📺 Watch               ← lectures, with a ⭐ pick
🎓 University          ← the assignment (or part) for this week, how to clone it and run its tests
📖 Read                ← book chapters and articles
📄 Papers              ← ~2 deep guides (papers/<slug>.md) and a skim card
🏢 Internal            ← MLU courses, Broadcast talks, reading-group recordings (each with a free alternative)
🔍 Code reading        ← one real source file pinned to a commit, with 5 questions
🧪 Exercises           ← 6–12 auto-graded exercises, including 2 debug drills
🛠 Build               ← the project: a numeric target, compute and cost
🎤 Interview           ← a timed coding drill; from Week 6, an ML system-design prompt
🆕 State of the art    ← 3–6 current techniques, each with a source and a verified date
🔥 Stretch             ← optional extras beyond the 40 h
🗓 Day by day          ← Mon → Sun schedule
✅ Gate                ← what must be true before you start the next week
🆘 Stuck?              ← common pitfalls and fixes
```

Plus `notes.md` (📝 the lecture notes) and `build/BUILD.md` (the full build handout).

**Label key:** 🆓 free · 💲 paid (a free alternative is always listed) · 🏢 Amazon-internal (needs VPN or Midway) · ⭐ the one to do if you're short on time · 🔥 stretch (beyond the 40 h)

### The hour budget (40 h)

| Block | Standard week | Assignment-heavy week (CS336, DLSys, full CS231n/CS224n) |
|---|---|---|
| 📺 Lectures | 9 | 6 |
| 📖 Reading + 📄 papers + 📝 notes | 6 | 4 |
| 🎓 Assignment + 🛠 Build | 15 | 22 |
| 🧪 Exercises + debug drills | 6 | 4 |
| 🔍 Code reading | 2 | 2 |
| 🎤 Interview | 2 | 2 |
| **Total** | **40** | **40** |

The rhythm is about **4.5 h each weekday, 9 h on Saturday and 8.5 h on Sunday**. In exam weeks, the 3-hour exam comes out of the build time. Each week's README has its own budget table, so check it there.

### The gate (required before you start the next week)

1. `python check.py weeks/<id>` shows that week at ✅ (100%).
2. The university assignment's own tests pass (where it has tests).
3. The build target is met: `python weeks/<id>/build/evaluate.py …` prints `PASS` (or the documented external command does). Record the number in your journal.
4. You can answer the ✅ questions **without notes**. The answers are collapsed at the bottom of `notes.md`.

Falling behind is fine. Skipping a gate isn't.

---

## 🧪 Grading yourself

All commands run from `~/ml-learning` with the course environment active (`source ~/ml-env/bin/activate`).

```bash
pytest weeks/w07                  # grade your exercises.py and debug_*.py for one week
pytest weeks/w07 -k rope          # one exercise (the 🎤 timed drills use this)
python check.py                   # the progress table for every week and exam
python check.py weeks/w07         # just one week
python weeks/w07/build/evaluate.py   # the build target (each BUILD.md gives the exact arguments)
```

`check.py` prints `week | passed/total | gate`. The legend:

| Gate | Meaning |
|---|---|
| ✅ | every test ran and passed |
| 🟡 run GPU tests | every test that ran passed, but some were skipped because they need a GPU (or Neuron). Run them on Colab or your rented machine before you call the week done |
| ⛔ | something failed |
| not built | no tests yet |

A skipped GPU test is never counted as a pass. Tests are CPU-only, use tiny inputs, need no network, and each week runs in under 30 seconds on an M-series Mac. `python check.py --solutions` runs the same table against the reference solutions, which is how the tests themselves were checked.

---

## 🛠 Setup (Week 0: one evening)

1. **Local Python** with [uv](https://docs.astral.sh/uv/):
   ```bash
   uv venv ~/ml-env --python 3.12
   source ~/ml-env/bin/activate
   cd ~/ml-learning
   uv pip install -r requirements.txt
   python check.py                 # every week should show ⛔: the stubs aren't written yet
   ```
   `requirements.txt` pins only what the auto-graded tests need (NumPy, SciPy, scikit-learn, pandas, Matplotlib, PyTorch, pytest). Builds need more (transformers, datasets, TRL, vLLM, Triton …). Each week's README and BUILD.md give the extras and the install command, usually inside the assignment's own `uv` project.
2. **The Colab path for GPU weeks:** open [colab.research.google.com](https://colab.research.google.com), choose Runtime → Change runtime type → **T4 GPU**, and run `import torch; print(torch.cuda.is_available())`; it should print `True`. Five weeks have GPU-only tests (W10, W23, H1, H4, H6; H7 has Neuron-only ones). To run them on Colab or a rented GPU, copy only the code, keeping the folder layout: `conftest.py`, `mlgrade.py`, `pytest.ini` and that week's `.py` files. Never copy the `README.md`, `notes.md` or paper files, which hold internal links. Then `pip install pytest` and run `pytest weeks/<id> -m gpu`. Assignments such as CS231n A2 are opened from Google Drive with Colab; their README gives the exact steps. **Kaggle** ([kaggle.com](https://www.kaggle.com), verify your phone number) is the free backup with a weekly T4/P100 quota.
3. **Accounts:** [GitHub](https://github.com) for your public `ml-journey` repo and journal (one folder per week, plus `journal.md`), and [Hugging Face](https://huggingface.co) for models and datasets.
4. 🏢 **MLU portal:** sign in at [portal.mlu.aws.dev](https://portal.mlu.aws.dev). Several weeks have an MLU time-box, always with a free alternative of the same length.
5. Bookmark [glossary.md](glossary.md) and [plan.md](plan.md).

### Where the university assignments live

Clone every assignment into **`~/ml-assignments/<course>-<assignment>`**, outside this folder, so its license and git history stay separate. For example `~/ml-assignments/cs336-a2`, `~/ml-assignments/cs231n-a2`, `~/ml-assignments/dlsys-hw1`. Each week's 🎓 section gives the exact `git clone` (or download) command, the setup command (often `uv sync`), the test command and which parts are due that week. Several builds read your assignment code from there (for example `evaluate.py --hw1 ~/ml-assignments/dlsys-hw1`).

---

## 📝 Exams

Five self-graded exams, each **3 hours in one sitting, closed notes**, taken on the Sunday of an exam week:

| Exam | Covers | Taken on | Date (default calendar) |
|---|---|---|---|
| [E1 · Foundations](exams/e1/exam.md) | Weeks 1–5 | Sunday of [Week 5](weeks/w05/README.md) | Sun 2027-01-17 |
| [E2 · Sequence models and pretraining](exams/e2/exam.md) | Weeks 6–12 | Sunday of [Week 12](weeks/w12/README.md) | Sun 2027-03-07 |
| [E3 · Post-training](exams/e3/exam.md) | Weeks 13–17 | Sunday of [Week 17](weeks/w17/README.md) | Sun 2027-04-11 |
| [E4 · Final](exams/e4/exam.md) | Weeks 18–24, cumulative over the core | Sunday of [Week 24](weeks/w24/README.md) | Sun 2027-05-30 |
| [HW · Hardware](exams/hw/exam.md) | Weeks H1–H8 | Sunday of [Week H8](weeks/h8/README.md) | Sun 2027-07-25 |

**What's in each one:**
- **Part A, written (100 points, about 95 minutes):** 12 questions of derivations, calculations by hand, debugging by reading and design trade-offs. Pen, paper and a basic scientific calculator. A bare final number earns at most half the points.
- **Part B, coding (100 points, about 85 minutes):** five stubs in `exams/<eid>/exam.py`, written from a blank file. Each docstring is the full specification.
- **Pass mark:** at least **80/100 on each part**, graded separately.

**How to grade:**
1. Part A: grade against the rubric in `solutions/exams/<eid>/answers.md`, strictly (better: swap with a study partner).
2. Part B: `python exams/<eid>/test_exam.py` prints your weighted score (`python -m pytest exams/<eid> -q -k b4` runs one problem). Then read your code against the docstring constraints the answer key lists; each broken one costs half that problem's points.
3. Don't open `test_exam.py` or anything under `solutions/` before you've finished.
4. **Failed either part?** Take a **review week** (about 40 h) built from the missed questions, using the table at the bottom of each exam, then retake with the retake variants in the answer key. That week shifts the calendar by one week (see [plan.md](plan.md#how-to-shift-the-dates)).

---

## 💻 Compute and the GPU budget

**Default: free.** Your Mac (CPU, sometimes MPS) runs every auto-graded test and most builds. Free **Colab** or **Kaggle** T4s run the GPU-light builds. Six builds need rented GPUs; the course budget is **≤ $200**.

| Week | Build | Hardware (from the week's BUILD.md) | Provider | Estimate |
|---|---|---|---|---|
| [W9](weeks/w09/build/BUILD.md) | CS336 A1 TinyStories + OWT runs, then the *modded-nanogpt* speed run | 1×H100 SXM ~2 h, then 8×H100 SXM ~25 min | Runpod | $15.00 |
| [W10](weeks/w10/build/BUILD.md) | DDP and ZeRO-1 benchmarks (CS336 A2) | 4×A100 PCIe 40 GB ~1.5 h (or 🆓 Modal 4×L4 on free credits) | Lambda | $14.00 |
| [W16](weeks/w16/build/BUILD.md) | GRPO on GSM8K with OLMo-2-1B (CS336 A5) | 2×B200, 2.5 h | Lambda | $39.45 |
| [W17](weeks/w17/build/BUILD.md) | *nanochat* speedrun, audited | 8×H100 SXM, 2.5 h (RunPod Community ≈ $54) | Lambda | $92.00 |
| [W23](weeks/w23/build/BUILD.md) | Serve Qwen3-8B four ways (bf16, FP8, INT4, EAGLE-3) | 1×H100 PCIe 80 GB ~5 h | RunPod | $15.00 |
| [H5](weeks/h5/build/BUILD.md) | BF16 GEMM at ≥ 70% of cuBLAS | 1×H100 SXM ~3.5 h (or 🆓 within Modal's monthly credit) | RunPod | $9.42 |
| | **Total** (sum of `gpu_cost_usd` over all 32 manifests) | | | **$184.87** ✅ ≤ $200 |

Prices were checked by each week's author on 2026-12-08 and change often; recheck the provider's pricing page before you launch. **Optional paid extras, not in the total:** H6 on a Lambda A6000 (about $3.30; the default is a free Modal L4), W24 capstone track C (about $3–6), W22 judge on a paid API tier (about $3), W20 Part E (a few cents). 🔥 stretch runs are never counted.

**Providers.** [Runpod](https://www.runpod.io/pricing) and [Lambda](https://lambda.com/pricing) for rented GPUs, [Modal](https://modal.com/pricing) free credits where a week says so, free [Colab](https://colab.research.google.com) and [Kaggle](https://www.kaggle.com) T4s. Every build runs on any Linux CUDA machine, so you can swap providers.

**Shutdown discipline (every 💲 build).** Each paid BUILD.md has a shutdown checklist. Do all of it, every time:
1. Write the launch time in your journal and set a phone timer for the estimated hours.
2. Copy results and logs off the machine *before* you stop it.
3. **Terminate** the instance (stopping still bills for storage on most providers).
4. Delete volumes, network disks and snapshots.
5. Open the billing page, confirm nothing is running, and screenshot it. Check that the bill matches hours × price.

**Alternative: an Isengard personal account.** You can run any build on EC2 GPU instances in an Isengard account instead. It needs **your manager's approval, as the account's financial owner**, before you create it. Treat it as non-production: no team or customer data, the least-privilege role for each task (not Admin), a budget alarm, and every instance and volume terminated after each run.

---

## 🔒 Safety

- **Keep this folder local.** Week READMEs, notes, paper guides and resources.md contain Amazon-internal links and talk titles. Never push `~/ml-learning` to GitHub or any public remote. The `.py` files (exercises, tests, your solutions) contain no internal content, so those you may copy into your public `ml-journey` repo.
- ⚠️ **Never put Amazon-internal code, documents or data into public tools:** Colab, Kaggle, Hugging Face, public LLM chat apps, rented GPUs (Runpod, Lambda, Modal) or public repos. Every dataset in this course is public; use only those.
- **Honor codes.** Follow each course's policy on solutions. Stanford, CMU, Berkeley and MIT ask that you don't publish assignment solutions, so keep `~/ml-assignments` private, and say so in your journal when you write about them.
- **AWS accounts:** never use a production account for coursework.

---

## 📏 Five rules that make it stick

1. **Type every line yourself.** Never just watch. Pause the video and code along.
2. **Rebuild from a blank file.** After each build, delete it and write it again from memory. The parts you can't rewrite are the parts you don't understand yet. (The 🎤 timed drills do exactly this.)
3. **Explain it simply.** Every day, write one paragraph explaining the concept to a friend who doesn't code. If you can't, re-watch.
4. **Use the 30-minute stuck rule.** Stuck for more than 30 minutes? Check 🆘, then [glossary.md](glossary.md), then ask an LLM to explain (not to write the code), then move on and come back tomorrow.
5. **Prefer depth to coverage.** One resource done fully beats five half-watched. When short on time, do only the ⭐ items, the 🧪 exercises and the 🛠 Build.

---

## 🎚 Adjust to your goal

| Your goal or situation | Change this |
|---|---|
| **About 20 h a week** | Do every week over 2 calendar weeks. The calendar doubles to 64 weeks: starting 2026-12-14, you finish on **Sunday 2028-03-05**. Gates and exams stay the same. |
| **Less time still** | Do only the ⭐ items, the 🧪 exercises, the gate and the 🛠 Build: about **half the hours** (roughly 20 h a week). Do the 🎓 assignment at least in the assignment-heavy weeks (CS336, DLSys); that's where most of the skill is. |
| **AI hardware or performance** | Do the hardware track **right after Week 12** (H1–H8 on 2027-03-08 → 2027-05-02, the HW exam on Sun 2027-05-02), then come back for Weeks 13–24. The hardware weeks only build on Weeks 1–12 (H6 extends your Week 10 FlashAttention). |
| **Build LLM features at work** (most SDEs) | Keep Weeks 1–12 (the gates make Weeks 13–24 make sense), and put extra time into Weeks 20–24 (RAG, agents, evals, serving, MLOps). Treat H1–H8 as optional. |
| **ML research or science** | Do every 🔥 stretch item in Weeks 11–19 and the deep paper guides in full. Write up one ablation per build as a short report. |
| **No budget for rented GPUs** | Use each 💲 build's free alternative (CPU rehearsal, a Colab T4 or Modal credits). The 💲 targets then can't fully PASS; record what you measured. |

---

*Course data (hours, costs, assignments, dates) is generated from `weeks/*/manifest.json`. Last integrated 2026-12-08.*
