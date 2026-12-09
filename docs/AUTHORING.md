# Authoring Guide: how to build one week of the course

This is the contract for every agent (and human) who writes course content. Read it fully before you write anything. The design is in `docs/specs/2026-12-08-ml-guide-expansion-design.md`. Your week's row in its §3 says *what* to teach. This file says *how*. `weeks/w01/` is the reference week: when in doubt, match it.

The bar is a **demanding graduate program** (Stanford, MIT, CMU, Berkeley), taught by someone who also ships. Every week must teach, drill, test and make the learner build something real. No filler, no hype, nothing you haven't checked.

---

## 0. Coordination between parallel runs (read this first)

Two orchestration runs are building this course at the same time. **Run B owns weeks w18–w24 and h1–h8, and exams e4 and hw.**

- **Build, review or exam tasks for those items:** if your prompt does **not** contain the token `RUN-B`, stop at once. Don't create, edit or delete any file. Return exactly `SKIPPED <id>: owned by run B`. If you must return a structured result, set `verify_ok` to false and put that text in `issues` (or in `notes`).
- **Integration agents** (README, plan, resources, glossary, interview): proceed only if all 32 weeks have `weeks/<id>/manifest.json` and all 5 exams (e1, e2, e3, e4, hw) have `exams/<eid>/exam.md`. Otherwise return `SKIPPED integration: course incomplete` without editing anything.

**Interrupted drafts.** If your paths already hold files from an earlier, interrupted attempt, treat them as a draft. Read them, keep what's correct, finish the rest, and run every check. Never assume a draft is right.

**Shared-machine limits (binding).** 20 agents share one Mac with 36 GB of RAM and limited disk. A watchdog (`tools/watchdog.py`) kills any agent Python process over 3 GB, and the largest one when the system passes 30 GB.
- Keep every Python process **under 2 GB**. Set `OMP_NUM_THREADS=2` and `torch.set_num_threads(2)` in calibration scripts. Use the CPU; don't use MPS for calibration.
- Calibration and reference runs: **at most 10 minutes**, on small subsets (for example 5,000 examples, tiny models). If it would take longer, take the target from a cited source instead.
- Before any heavy run, check `memory_pressure | tail -1`. If the free percentage is under 30%, wait a minute or skip the run and cite a source.
- **Disk:**
  - Put all scratch (clones, downloads, outputs) in `/tmp/ml-scratch/<id>/`, at most **2 GB** per agent, and delete it before you finish.
  - Use `git clone --depth 1`.
  - No single download over **500 MB**, and no model downloads over 500 MB.
  - Never download full datasets (OpenWebText, Common Crawl, FineWeb, ImageNet, The Pile); use tiny samples or synthetic data.
  - Check `df -h ~` before downloading.
- **No package installs or new virtualenvs**, in `~/ml-env` or anywhere else (no vllm, triton, transformers and so on). Document build installs in the README instead. If a quick check needs a package that isn't installed, skip that check and say so.

## 1. What you own

You write **only** these paths for your week `<id>` (`w01`…`w24`, `h1`…`h8`):

```
weeks/<id>/README.md            the week guide (template: templates/week_README.md)
weeks/<id>/notes.md             your lecture notes (§3)
weeks/<id>/exercises.py         stubs (§4)
weeks/<id>/debug_<name>.py      planted-bug files, 2 per week (§4)
weeks/<id>/test_exercises.py    the tests for all of the above
weeks/<id>/build/BUILD.md       the build handout (§6)
weeks/<id>/build/starter.py     optional skeleton with TODOs
weeks/<id>/build/evaluate.py    computes the build's target metric (when it can be computed locally)
weeks/<id>/manifest.json        machine-readable summary (§10)
solutions/weeks/<id>/…          mirror of every non-test .py above, fully solved
papers/<slug>.md                only the slugs allocated to your week in docs/papers-allocation.md
```

**Never** edit anything else: not `README.md`, `plan.md`, `resources.md`, `glossary.md`, other weeks, the framework or `docs/`. The integration step builds those from your manifest. **Never run `git commit`.** The orchestrator commits.

## 2. The week README

Follow `templates/week_README.md` section by section, in that order, with those emoji headings. Rules:

- **Voice:** plain English, short sentences, active voice, second person ("you"). Explain jargon the first time it appears. One analogy per big idea. Match the tone of the original guide (`git show a6199ca:plan.md`).
- **Labels:** 🆓 free · 💲 paid (always give a free alternative) · 🏢 Amazon-internal (needs VPN/Midway) · ⭐ the one to do if short on time · 🔥 stretch (beyond the 40 h).
- **Every resource row** names exactly what to do: lecture numbers, chapter and section numbers, assignment parts, and the hours it takes.
- **Hours:** the 🗓 day-by-day and the budget table must add up to **40 ± 2 h**, using the spec's §4 budget (standard or assignment-heavy). State the total.
- **🎯 By Sunday:** 4–6 outcomes, each measurable ("derive…", "implement…", "hit validation loss ≤ …").
- **✅ Gate:** `python check.py weeks/<id>` at 100%, the university assignment's own tests pass, the build target is met, and 4–6 no-notes questions. Put the answers to those questions at the bottom of `notes.md`, under a collapsed `<details>` block.
- **🆕 State of the art:** 3–6 items current as of December 2026, each written as `**Name**: one-line what and why. Source: <link> (verified 2026-12-DD)`. Research what changed from June to December 2026 (§8). If you can't verify an item, leave it out.
- **🔍 Code reading:** one real open-source file, linked at a **pinned commit SHA** (open the repo and copy the SHA), with 5 questions and answers in `notes.md`.
- **🎤 Interview:** one timed coding drill that reuses your tests (`pytest weeks/<id> -k <name>`, with a time limit). From W6 on, add one ML system-design prompt with a rubric (requirements, data, model, training, evaluation, serving, cost, risks) and a model-answer outline in `notes.md`.

## 3. Lecture notes (`notes.md`)

These are the lessons: what a great TA hands out after lecture. About **2,500–4,000 words of prose**, counting neither code blocks nor the collapsed answers (Week 1 is about 3,700 words of prose and 4,200 by `wc -w`):

1. **Learning objectives** (mirror 🎯).
2. **Core concepts**, built up step by step. For each one: the intuition (with an analogy), the precise definition, the math with every symbol defined, a **worked numeric example** small enough to check by hand, and a short code snippet.
3. **Derivations** the week depends on, done in full: for example backprop through softmax and cross-entropy, the closed form of linear regression, the DPO loss from the KL-constrained objective, the FlashAttention online softmax, or GAE.
4. **Diagrams** as ASCII or Mermaid where they help (tensor shapes, data flow, the parallelism layout).
5. **Common mistakes** and how to spot them (what the debug drills train).
6. **How this is used in practice in 2026:** what real systems do, linked to the 🆕 section.
7. **Answers**, collapsed: ✅ gate questions, code-reading questions, and the system-design outline.

Every formula must be correct. Check each derivation, ideally numerically: write a few lines of NumPy or PyTorch that confirm it, and run them.

## 4. Exercises and debug drills

**Count:** 6–12 exercises per week, including **2 debug drills**. In assignment-heavy weeks, cover what the university assignment *doesn't*: modern variants, paper equations and failure modes. Don't duplicate its tests.

**`exercises.py`:** self-contained (imports only stdlib, `numpy`, `scipy`, `torch`, `sklearn`, `pandas`). Each exercise is a function or small class:

```python
def rope(x: torch.Tensor, positions: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Apply rotary position embeddings (RoPE, Su et al. 2021, eq. 34).

    Args:
        x: (batch, seq, heads, head_dim) with head_dim even.
        positions: (seq,) integer positions.
    Returns:
        Tensor of the same shape and dtype as x.
    Paper: papers/roformer-rope.md
    """
    raise NotImplementedError("Exercise 3: rope")
```

The docstring states shapes, dtypes, the source equation, and any constraints (for example "no Python loops over the sequence"). Number the exercises in order of difficulty, ending with at least one hard one. Each stub must **raise `NotImplementedError`**.

**`debug_<name>.py`:** realistic, runnable code (20–80 lines) with **one silent bug** that a practitioner would actually make: a missing causal mask, an off-by-one in label shifting, the softmax over the wrong dim, `zero_grad` missing, a padding token in the loss, dropout left on at eval, wrong broadcasting, an unstable log-sum-exp, the KL sign flipped. The top docstring describes the symptom, not the bug ("loss falls to 0.0 suspiciously fast"). Its solution file is the fixed version.

**`test_exercises.py`:**

```python
import numpy as np, torch, pytest
from mlgrade import load
ex = load(__file__)
dbg_mask = load(__file__, "debug_mask")

def test_rope_matches_complex_rotation():
    ...
```

- **Test against trusted references:** NumPy, PyTorch built-ins (`F.scaled_dot_product_attention`, `torch.nn.functional.cross_entropy`, `torch.autograd.gradcheck`), closed-form values, and hand-computed small cases.
- **Test properties too:** invariants, shapes and dtypes, numerical stability on extreme inputs, gradient checks, masking and padding behavior. Use several tests per exercise when they catch different mistakes.
- **Every test must fail against the stubs or buggy files.** A test that passes on a stub tests nothing, and `check.py --verify` rejects it. Debug-drill tests must target the bug.
- CPU only, tiny inputs, deterministic (seeds are fixed by `conftest.py`, but seed explicitly where it matters). A whole week runs in **< 30 s** on an M-series Mac.
- **No network and no downloads.** Build tiny models from random configs.
- Mark GPU-only tests (CUDA, Triton) with `@pytest.mark.gpu` and Neuron-only ones with `@pytest.mark.neuron`. Still give the week CPU tests (for example, check the math with a PyTorch reference implementation).
- Failure messages should help: `assert torch.allclose(out, ref, atol=1e-5), "rotation must preserve vector norms"`.

**Solutions** (`solutions/weeks/<id>/exercises.py` and `debug_*.py`): correct, idiomatic, vectorized, with the key lines commented. They are the answer key, so make them exemplary.

**Verify (required, paste the output into your final report):**

```bash
cd ~/ml-learning
~/ml-env/bin/python check.py --verify weeks/<id>     # must print "verify: OK"
~/ml-env/bin/python -m pytest weeks/<id> -q          # stubs: all fail (or GPU-skip)
ML_SOLUTIONS=1 ~/ml-env/bin/python -m pytest weeks/<id> -q   # solutions: all pass
```

## 5. University assignments

- Find the **newest public offering** (for example CS336 Spring 2026 if published, otherwise Spring 2025). Open the course page and the assignment repo or handout, and confirm they're public and current.
- In the README, give the exact steps: `git clone <url> ~/ml-assignments/<course>-<assignment>`, the setup command (for example `uv sync`), how to run its tests, and which parts are due this week.
- Respect the honor code: tell the learner not to publish solutions where the course asks for that.
- If an assignment depends on something non-public (for example a Stanford-only cluster or API), say so and give the fallback the spec lists, or an equivalent you can verify.

## 6. Build (`build/`)

`BUILD.md` is the project handout, written like a course project spec:
- the goal and why it matters
- the exact deliverables
- the **numeric target**, plus how it's measured (`python weeks/<id>/build/evaluate.py …`)
- compute and expected runtime
- cost (💲 builds only)
- a grading rubric (correctness, target met, experiment log, write-up)
- 🔥 stretch goals

**Targets.** "Calibrate" in the spec means: run a small reference yourself on CPU or MPS if it takes under about 15 minutes, or take the number from a cited source (the assignment handout, the paper, a public leaderboard or a repo README). State which in the handout. **Never invent a number.**

**💲 builds:** name a provider and instance type, link the pricing page you checked, and give hours × price = estimate. Include a **shutdown checklist** (stop or terminate the instance, delete volumes and snapshots, confirm billing). Keep to the spec's §3 budget line.

**`evaluate.py`:** reads the learner's outputs (predictions file, checkpoint or log) and prints the metric and PASS/FAIL against the target. It must run (test it on a dummy output you make). If the metric can only come from an external tool (Kaggle, the assignment's own script, a benchmark harness), document that command instead.

`starter.py` is optional: a skeleton with clear TODOs, data loading done, and no solution.

## 7. Papers

Your week's allocation is in `docs/papers-allocation.md`. For each **deep** paper, write `papers/<slug>.md` from `templates/paper_guide.md`:

- **Verify first.** Open the paper (the arXiv abs page, then HTML `https://arxiv.org/html/<id>` or the PDF). Confirm the title, authors, year and link. Copy the **section numbers and titles from the paper itself**. The reading map must match the real section numbers.
- Key idea in plain English with an analogy, then the key equations, numbered as in the paper, with every symbol defined.
- 5 questions with answers at the bottom.
- The linked exercise (one exercise in your `exercises.py` implements this paper's core equation).
- An 🏢 internal pairing, if a reading-group recording exists (§9).
- **Since then:** what changed or replaced it, as of December 2026.

**Skim** papers get a card inside the README's 📄 section: 5 lines (what, why, key result, one equation or figure to look at, link) and 2 questions.

## 8. Freshness research (June–December 2026)

My built-in knowledge ends around mid-2026. Before writing 🆕 and the "Since then" notes:

- Search arXiv: `curl -s "http://export.arxiv.org/api/query?search_query=all:%22<topic>%22&sortBy=submittedDate&sortOrder=descending&max_results=20"`.
- Check lab blogs and tech reports (Hugging Face, PyTorch, the vLLM and SGLang releases, the TRL releases, DeepSeek, Qwen, Meta, Google, AI2, Moonshot, Mistral, NVIDIA, AWS Neuron) and the course pages for newer offerings.
- Use WebFetch for pages (load it with ToolSearch).
- Only include what you actually read, with its link and the date you checked it.

## 9. Amazon-internal material

- Load the tools with ToolSearch (`select:mcp__builder-mcp__InternalSearch,mcp__builder-mcp__ReadInternalWebsites`). Search Broadcast, the MLU portal (`https://portal.mlu.aws.dev/course-catalog/`) and the wiki for your week's topic.
- Include an item only after you've opened it and confirmed its title, its length and that it's relevant.
- The internal anchors listed in the spec's §3 are leads, not facts. Verify each one.
- Internal links and titles go **only** in `README.md`, `notes.md` and the paper guides. **Never** in `.py` files, `manifest.json` strings that tests use, or code comments.
- Don't paste internal content verbatim. Link to it and summarize in your own words.
- Never put internal data into public tools.

## 10. `manifest.json`

```json
{
  "id": "w11",
  "title": "Scaling laws and modern architectures",
  "phase": "Phase 3: Pretraining",
  "hours": {"lectures": 6, "reading_papers": 4, "assignment_build": 22, "exercises": 4, "code_reading": 2, "interview": 2, "total": 40},
  "university": [{"course": "CS336", "offering": "Spring 2025", "assignment": "A3", "url": "https://...", "test_cmd": "uv run pytest"}],
  "papers": [{"slug": "chinchilla", "title": "Training Compute-Optimal Large Language Models", "url": "https://arxiv.org/abs/2203.15556", "kind": "deep"}],
  "resources": [{"title": "CS336 Lecture 9: Scaling laws", "url": "https://...", "kind": "video", "cost": "free", "internal": false}],
  "glossary": [{"term": "Compute-optimal", "definition": "One plain-English sentence.", "analogy": "Optional."}],
  "interview": [{"kind": "coding", "title": "RoPE from a blank file", "minutes": 20, "cmd": "pytest weeks/w11 -k rope"}],
  "exam_topics": ["Derive the Chinchilla compute-optimal ratio", "Count FLOPs and memory for a GQA layer"],
  "gpu_cost_usd": 0,
  "unverified": ["Anything you could not verify and therefore left out"]
}
```

`kind` for resources is one of: `video`, `course`, `book`, `article`, `assignment`, `repo`, `dataset`, `tool`, `internal-course`, `internal-talk`. `cost` is one of: `free`, `paid`, `internal`.

## 11. Before you finish

Run all of these and fix everything they flag:

1. `~/ml-env/bin/python check.py --verify weeks/<id>` prints `verify: OK`.
2. `~/ml-env/bin/python tools/linkcheck.py weeks/<id> papers/<your slugs>.md` shows 0 failures. Fix or replace dead links. `WARN` means a site blocks bots: open it with WebFetch to confirm it works.
3. `python -c "import json; json.load(open('weeks/<id>/manifest.json'))"` succeeds.
4. The hours add up to 40 ± 2.
5. Self-review against this guide: no placeholders, nothing invented, no internal content in `.py` files, every 🆕 item dated.

**Final report.** Return a short report:
- files written
- exercise count and debug-drill count
- the verify output
- the linkcheck summary
- anything you couldn't verify and what you did about it

## 12. Lessons from the Week 1 pilot (binding)

1. **Mutation-test your tests.** Failing on stubs isn't enough. Write realistic wrong versions and confirm a test catches each one: inverse-based instead of solve, forward instead of central differences, normal equations instead of QR, an unshifted softmax, a missing mask, n instead of n−1, no centering, no unbroadcast. Pick tolerances and inputs that separate the right method from the wrong one; ill-conditioned inputs often do this.
2. **Run every number in the notes.** Pull out the Python blocks and run them with asserts. Week 1 caught two plausible but wrong claims this way.
3. **Calibrate the build target, and show near-misses fail.** Run the reference, report the measured values in BUILD.md, and check that a plausible near-miss fails `evaluate.py`.
4. **Build files:** mirror the solved `starter.py` at `solutions/weeks/<id>/build/starter.py`. `evaluate.py` isn't a stub and has no mirror. Write reference outputs to `/tmp`, not the repo.
5. **No public autograded assignment this week?** Use a public graded alternative (for example Tensor Puzzles, pinned to a commit) as the 🎓 piece, and put `"test_cmd": "N/A"` on reading-only entries. Say what isn't public (for example "CS229 problem sets are distributed on Ed to enrolled students only").
6. **Papers without numbered equations:** tag them by section (`\tag{§4.2}`) and say so in the reading map.
7. **Internal time** sits inside the 📺 or 📖 block as a stated time-box, with a free alternative of the same length. When MLU gives no per-lecture times, put that in `unverified`.
8. **Interview before Week 6** (no system design yet): give two timed coding drills plus out-loud whiteboard derivations, to fill the 2 h.
9. **Link checking:** `tools/linkcheck.py` now also scans `manifest.json`. YouTube returns 200 for any `watch?v=` ID, so take video IDs from the real playlist page, never from memory.
10. **Research tips:**
    - 3b1b.com pages render with JavaScript; use the YouTube playlist instead.
    - If the arXiv export API returns nothing, the abs page's `citation_*` meta tags are a reliable fallback.
    - The GitHub releases API gives exact release notes.
    - Quote URLs containing `?` in zsh.
11. **Housekeeping:**
    - Delete `__pycache__` under `weeks/<id>` and `solutions/weeks/<id>` before you finish.
    - `ML_SOLUTIONS=1 python check.py` shows 0/N on purpose; check solutions with `--verify` or pytest instead.
