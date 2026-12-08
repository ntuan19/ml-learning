# ML Guide Expansion: Design Spec

- **Date:** 2026-12-08
- **Status:** Approved 2026-12-08 (added: lecture notes, build handouts, manifests; authoring contract in docs/AUTHORING.md)
- **Folder:** `~/ml-learning` (local git only, never pushed. See §10.)

## 1. Goal

Turn `~/ml-learning` from a 12-week reading list into an intense, practical, auto-graded course of **32 weeks at about 40 h/week**:
- 24 core weeks
- 8 hardware weeks

The course is built around **university assignments done in full**:
- Stanford CS336 A1–A5
- Stanford CS231n A1–A3
- Stanford CS224n assignments
- Berkeley CS285 HW1–2
- CMU 10-414 DLSys
- MIT 6.S184 and 6.5940 labs

It adds paper guides, auto-graded exercises, debug drills, code reading, interview drills and timed exams. It uses both external material and Amazon-internal material (MLU courses, Broadcast talks, reading-group recordings), and is current as of December 2026.

### Success criteria

1. Every one of the 32 weeks has the full weekly package described in §4.
2. There are 5 timed exams, at W5, W12, W17, W24 and H8.
3. Every one of our tests passes against the reference solutions and fails against the blank stubs.
4. Every link resolves. Internal links are checked through Midway.
5. Each week's core hours add up to 40 ± 2.
6. Rented-GPU spend is listed per build and totals ≤ $200.
7. Every 🆕 *State of the art* claim cites a source with the date it was verified.

## 2. Decisions from brainstorming

| Topic | Decision |
|---|---|
| Length | **32 weeks**: 24 core and 8 hardware, at about 40 h/week. 🔥 stretch items are optional extras. |
| University depth | Assignments done **in full**: CS336 A1–A5, CS231n A1–A3, CS224n (A1–A4, depending on what's published), CS285 HW1–2, DLSys HW0–3, MIT 6.S184 and 6.5940 labs. CS229 is limited to selected problem sets because it's theory-heavy. |
| Assessments | Our own auto-graded pytest exercises and debug drills, plus each university assignment's own tests |
| Papers | Deep papers get a reading guide and a coding exercise on the paper's core equation. Some papers get a skim card instead. |
| Intensity | Hard gates, numeric build targets, timed exams, debug drills, code reading, interview drills |
| Compute | Free Colab or Kaggle by default. About 7 rented-GPU runs, ≤ $200 total. Builds run on any Linux CUDA machine, so an Isengard personal account also works if the manager approves. |
| Materials | External and Amazon-internal. Every week has a 🏢 Internal row. |
| Layout | Each week's guide lives next to its exercises in `weeks/<id>/`. `plan.md` becomes the overview. |

## 3. Curriculum map

Every resource is opened and checked during implementation: it exists, it's publicly available, and the right sections and assignments are picked. If an anchor fails the check, it's replaced with an equivalent, and the swap is noted in the week README.

Targets marked "calibrate" are set by running the reference solution, then setting the target slightly above a working baseline.

### Phase 1: Foundations (W1–W5)

| Wk | Topic | External anchors | 🏢 Internal | 🛠 Build |
|---|---|---|---|---|
| 1 | Linear algebra, calculus, NumPy | 3B1B *Essence of Linear Algebra* and *Essence of Calculus*; MML ch. 2 and 5; CS229 linear algebra review; Tensor Puzzles | MLU **MATH** (first half) | Regression three ways (closed form, gradient descent, Newton). Matches sklearn within 1e-6. |
| 2 | Probability, statistics, MLE | CS229 lectures (probability review, GLMs, generative learning, GDA, Naive Bayes); MML ch. 6 | MLU **MATH** (second half, including the recommender project) | MLE and MAP from scratch; an A/B-test simulator; logistic regression from scratch with calibrated error bars |
| 3 | Classical ML | CS229 lectures (kernels and SVM, bias–variance, trees and boosting, k-means, EM, PCA); **CS229 PS1–PS2, selected**; Géron ch. 2–9 | — | House Prices end-to-end with cross-validation and boosting. Kaggle RMSLE target to calibrate. |
| 4 | Backprop from scratch | Karpathy *micrograd* and *makemore* 1; CS231n lectures 1–4; **CS231n A1 (full)** | — | An autograd engine and MLP. ≥ 97% on MNIST. |
| 5 | Training nets well, CNNs | CS231n lectures (CNNs, training, optimizers, normalization); **CS231n A2 (full)**; *makemore* 3–5 | — | A CIFAR-10 speed run in the style of *airbench* on a free T4, with the accuracy and time targets to calibrate. **📝 Exam 1.** |

### Phase 2: Sequence models (W6–W7)

| Wk | Topic | External anchors | 🏢 Internal | 🛠 Build |
|---|---|---|---|---|
| 6 | Word vectors, RNN language models | CS224n lectures (word vectors, RNN LMs, seq2seq); **CS224n A1–A2**; *makemore* 2; Bengio 2003 | — | Skip-gram word2vec from scratch, with an analogy-accuracy target to calibrate; a character-level RNN language model |
| 7 | Attention and Transformers | CS224n lectures (attention, Transformers, pretraining); **CS224n A3–A4**; **CS231n A3** (Transformer captioning, self-supervised); *Let's build GPT*; *Attention Is All You Need* | — | A Shakespeare GPT with ablations. Validation loss ≤ 1.5. |

### Phase 3: Pretraining (W8–W12), built on CS336 A1–A4

| Wk | Topic | External anchors | 🏢 Internal | 🛠 Build |
|---|---|---|---|---|
| 8 | Tokenizer and Transformer LM | CS336 lectures 1–3; **CS336 A1, part 1** (BPE training, tokenizer, Transformer modules); Karpathy tokenizer lecture; GPT-2 paper | PoA talk *Demystifying Modern LLM Pretraining* | Your BPE tokenizer, with compression and throughput targets |
| 9 | Training loop and speed run | CS336 lectures 4–5; **CS336 A1, part 2** (AdamW, schedules, checkpointing, TinyStories and OWT training, ablations); *build-nanogpt* | — | A1 TinyStories target from the handout. 💲 OWT run on 1×H100 (~$5). 💲 Reproduce the *modded-nanogpt* speed run to GPT-2 124M validation loss (~$10). |
| 10 | Systems | CS336 lectures (GPUs, kernels, Triton, parallelism); **CS336 A2 (full)**: profiling, FlashAttention-2 in Triton, DDP, optimizer-state sharding; HF *Ultra-Scale Playbook* | Search for AGI-org distributed-training talks; add if verified | 💲 DDP and sharding benchmarks on 2–4 GPUs (~$15) |
| 11 | Scaling laws and modern architectures | CS336 lectures (scaling laws, MoE, architectures); **CS336 A3** (verify the training API is publicly reachable; fallback: your own sweep); papers: Kaplan, Chinchilla, DeepSeek-V2 (MLA), DeepSeek-V3, Muon at scale, Llama 3 | — | Add RoPE, RMSNorm, SwiGLU, GQA, QK-norm and MoE to your model, measuring the change from each. Fit a compute-optimal scaling sweep. |
| 12 | Data | CS336 lectures (data); **CS336 A4 (full)**: Common Crawl extraction, language ID, quality and toxicity filters, MinHash dedup; FineWeb, DCLM; HF *Smol Training Playbook* | — | Your filtered data beats unfiltered data at equal tokens (validation loss). **📝 Exam 2.** |

### Phase 4: Post-training (W13–W17)

| Wk | Topic | External anchors | 🏢 Internal | 🛠 Build |
|---|---|---|---|---|
| 13 | SFT, LoRA, chat data | HF LLM course and *smol-course*; Lambert *RLHF Book* (instruction tuning); papers: Tülu 3, LoRA, QLoRA, LIMA | PoA talk *Rufus and the Art of LLM Post-Training*; MLU talk *Fine-tuning LLMs on Bedrock* | LoRA SFT of a 0.5–1.5B open base model. Verify loss masking and the chat template. IFEval gain to calibrate. |
| 14 | RL foundations | CS285 lectures (imitation, policy gradients, actor-critic); **CS285 HW1–HW2**; Spinning Up; Sutton and Barto (selected chapters) | — | PPO from scratch reaching a return target on LunarLander |
| 15 | Reward models, PPO for LLMs, DPO | Lambert *RLHF Book*; papers: InstructGPT, DPO; *The N Implementation Details of RLHF with PPO* | Reading-group recordings (verify) | A Bradley–Terry reward model on a public preference set. DPO your W13 model, with a judged win-rate target. |
| 16 | RL for reasoning | CS336 RL/alignment lectures; **CS336 A5 (full)**: MATH baseline, SFT, expert iteration, GRPO; papers: DeepSeekMath (GRPO), DeepSeek-R1, DAPO, Dr. GRPO; skim card: GSPO | Talk *Developing and Optimizing Nova 2.0 with RL*; reading groups (DeepSeek-R1, *Does RL Really Incentivize Reasoning?*, high-entropy tokens/DAPO, one-example RLVR); MLU **REASN** | 💲 GRPO accuracy gain over SFT, per the handout or calibrated (~$40) |
| 17 | The full pipeline | *nanochat* (tokenizer → pretraining → midtraining → SFT → RL); distillation; evaluating post-trained models, including contamination | MLU talk on distilling small language models (the recording) | 💲 *nanochat* speed run (~$100) with a written analysis. **📝 Exam 3.** |

### Phase 5: Beyond text (W18–W19)

| Wk | Topic | External anchors | 🏢 Internal | 🛠 Build |
|---|---|---|---|---|
| 18 | Diffusion and flow matching | **MIT 6.S184 lectures and labs**; CS231n generative lectures; papers: DDPM, Flow Matching, DiT | Search for Nova multimodal talks; add if verified | Flow matching on CIFAR-10, with an FID target to calibrate |
| 19 | ViT, CLIP, VLMs | CS231n (ViT, self-supervised); papers: ViT, CLIP, SigLIP, LLaVA; skim card: a current open VLM report | — | CLIP zero-shot evaluation, plus a LLaVA-style projector trained on a small LM (T4) |

### Phase 6: Applied and production (W20–W24)

| Wk | Topic | External anchors | 🏢 Internal | 🛠 Build |
|---|---|---|---|---|
| 20 | Prompting, embeddings, RAG | Chip Huyen *AI Engineering*; papers: RAG, ColBERT; contextual retrieval | MLU **AGRAG**, **BUILD** | Hybrid RAG (BM25 + dense + reranker) on SciFact, with a recall@5 target to calibrate |
| 21 | Agents, tool use, MCP, context engineering | Anthropic *Building Effective Agents* and context-engineering posts; HF Agents course; papers: ReAct, Toolformer; the MCP spec | MLU **AGAPP**, **AGCON**, **AGMAC** | A HotpotQA research agent with tools and your own MCP server |
| 22 | Evals | Hamel Husain on evals; LLM-as-judge (Zheng et al.); contamination | MLU **LEVAL** | An eval harness, plus a judge checked against human labels (Cohen's κ target) |
| 23 | Inference and serving | CS336 inference lecture; **MIT 6.5940 lectures and labs** (quantization, LLM deployment); vLLM and SGLang; papers: PagedAttention, speculative decoding, EAGLE-3, DistServe | MLU **OPTIM** | 💲 Serve your model with vLLM and plot throughput against latency. Compare INT4 and FP8, and add speculative decoding (~$15). |
| 24 | MLOps and capstone | *Made With ML*; W&B or MLflow; monitoring and drift | MLU **LLMOP** | Capstone with an eval report. **📝 Exam 4 (final).** |

### Hardware track (H1–H8)

| Wk | Topic | External anchors | 🏢 Internal | 🛠 Build |
|---|---|---|---|---|
| H1 | Rooflines and architecture | *Scaling Book* ch. 1 and 12; Horace He, *Making Deep Learning Go Brrrr* | Search for Annapurna/Trainium talks | A roofline plot (`roofline_bench.py`), plus `drills.md` |
| H2 | DL Systems I | CMU 10-414 lectures; **DLSys HW0–HW1** (the *needle* autograd framework) | — | *needle* autograd passing the homework tests |
| H3 | DL Systems II | **DLSys HW2–HW3** (neural-net library, NDArray CPU and CUDA backends) | — | *needle* trains an MLP on its own backend |
| H4 | CUDA basics | PMPP ch. 1–6; GPU MODE lectures; GPU Puzzles; LeetGPU | — | Four CUDA kernels |
| H5 | Fast matmul and Tensor Cores | Simon Boehm's matmul post; CUTLASS/CuTe; Hopper and Blackwell whitepapers; ThunderKittens | — | 💲 ≥ 70% of cuBLAS on H100 (~$10) |
| H6 | Triton and FlashAttention, in depth | Triton tutorials; Triton Puzzles; FlashAttention 1–3 papers; KernelBench | — | FlashAttention forward and backward in Triton, extending W10 |
| H7 | TPU and Trainium | *Scaling Book* ch. 2; TPU paper; Neuron and NKI docs | Internal NKI samples, if verified | A systolic-array simulator, plus an NKI kernel on the CPU simulator |
| H8 | Multi-chip and efficient ML | *Ultra-Scale Playbook*; *Scaling Book* ch. 3, 5 and 7; MIT 6.5940 (pruning, distillation) | — | A ring all-reduce, plus a serving design doc. **📝 Hardware exam.** 🔥 DLSys HW4 |

### Rented-GPU budget (estimates, to be confirmed during implementation)

| Build | Estimate |
|---|---|
| W9, OWT run | ~$5 |
| W9, *modded-nanogpt* | ~$10 |
| W10, A2 multi-GPU | ~$15 |
| W16, A5 GRPO | ~$40 |
| W17, *nanochat* | ~$100 |
| W23, serving | ~$15 |
| H5, matmul | ~$10 |
| **Total** | **~$195** |

Each build lists the provider, the instance type, the expected runtime and a shutdown checklist. Extra runs are marked 🔥 and aren't counted in the total.

## 4. The weekly package

Each `weeks/<id>/README.md` follows this template:

```
## Week N · Topic
💡 Big idea            the intuition in 2–3 sentences
🎯 By Sunday           measurable outcomes
📺 Watch               lectures, with a ⭐ pick
🎓 University          the assignment (or part) for this week, handout link, how to run its tests
📝 Lecture notes       notes.md: our own written lesson (2,500–4,000 words, derivations, worked examples)
📖 Read                book chapters and articles
📄 Papers              ~2 deep (links to papers/<slug>.md) + 1 skim card (inline)
🏢 Internal            MLU courses, Broadcast talks, reading-group recordings
🔍 Code reading        one real source file pinned to a commit, with 5 questions
🧪 Exercises           6–12 auto-graded, including 2 debug drills
🛠 Build               numeric target, compute and cost, what to publish
🎤 Interview           1 timed coding problem; from W6 on, 1 ML system-design prompt
🆕 State of the art    3–6 current techniques, each with a source and a verified date
🔥 Stretch             optional extras beyond the 40 h
🗓 Day by day          Mon–Sun schedule
✅ Gate                what must be true before you start the next week
🆘 Stuck?              common pitfalls
```

### Hour budgets (40 h)

| Block | Standard week | Assignment-heavy week (CS336, DLSys, full CS231n/CS224n) |
|---|---|---|
| 📺 Lectures | 9 | 6 |
| 📖 Reading + 📄 papers | 6 | 4 |
| 🎓 Assignment + 🛠 Build | 15 | 22 |
| 🧪 Exercises + debug drills | 6 | 4 |
| 🔍 Code reading | 2 | 2 |
| 🎤 Interview | 2 | 2 |

The rhythm is about 4.5 h each weekday, 9 h on Saturday and 8.5 h on Sunday. In exam weeks, the 3-hour exam comes out of the build time.

Where a university assignment ships its own tests (CS336, DLSys, CS231n), our exercises don't duplicate them. They cover what the assignment leaves out: modern variants, debug drills and the paper equations.

### ✅ Gate, required before moving on

1. `python check.py` shows that week at 100%.
2. The university assignment's own tests pass (where it has tests).
3. The build target is met. You check this yourself and record it in your journal.
4. You can answer the ✅ questions without notes.

Falling behind is fine. Skipping a gate isn't.

## 5. Files and folders

```
~/ml-learning/
  README.md               rewritten: 32 weeks × 40 h, gates, how to run tests, compute, safety
  plan.md                 overview: roadmap table + one paragraph and links per week
  weeks/
    w01/ … w24/, h1/ … h8/
      README.md           the week guide (§4)
      notes.md            our own lecture notes: concepts, full derivations, worked examples, answers
      build/              BUILD.md project handout, optional starter.py, evaluate.py that checks the target
      manifest.json       machine-readable summary used to build plan.md, resources.md, glossary.md and the exams
      exercises.py        stubs that raise NotImplementedError, with docstrings giving shapes and dtypes
      debug_*.py          code with a planted bug for you to find and fix
      test_exercises.py   tests for exercises.py and debug_*.py
  solutions/weeks/<id>/   reference solutions, mirroring the tree (solutions/exams/<id>/ for exams)
  exams/e1/ … e4/, hw/
    exam.md               timed written questions; answers are in solutions/exams/
    exam.py, test_exam.py coding part of the exam, written from a blank file
  papers/<slug>.md        deep paper guides (§7)
  interview.md            index of drills; the coding drills reuse exercise tests or have their own in interview/
  check.py                progress table and gate status
  conftest.py             switches between solutions and stubs; markers for GPU- and Neuron-only tests
  requirements.txt        pinned versions: numpy, torch, pytest, plus extras for later weeks
  resources.md            expanded: university courses and assignments, internal section, papers index; the 4 retired MLU courses fixed
  glossary.md             expanded with new terms (GRPO, FSDP, MLA, flow matching and others)
  drills.md, roofline_bench.py   kept
  docs/specs/             this spec
```

University assignment repos are cloned outside `~/ml-learning` (into `~/ml-assignments/<course>/`), so their licenses and git history stay separate. Each week README gives the exact clone and test commands.

## 6. Auto-grading

- Run **`pytest weeks/w11`** to grade your work in `weeks/w11/exercises.py` and its debug files.
- Run **`ML_SOLUTIONS=1 pytest weeks/w11`**. `conftest.py` then loads `solutions/w11/` in place of your files. This is how the tests themselves are verified.
- **Markers:**
  - `@pytest.mark.gpu` skips the test unless `torch.cuda.is_available()`.
  - `@pytest.mark.neuron` skips the test unless the Neuron compiler can be imported.
  - Unmarked tests are CPU-only and use tiny inputs. Each week runs in under 30 s on an M-series Mac.
- **What the tests check:** they compare against trusted references (NumPy or PyTorch built-ins such as `F.scaled_dot_product_attention`), closed-form values, properties (for example, softmax sums to 1, LoRA with `B = 0` is the identity, GRPO advantages have zero mean within a group), shapes and dtypes, and edge cases such as numerical stability and masking.
- **Debug drills:** a test reproduces a silent bug, such as a missing causal mask, an off-by-one in label shifting, a missing `zero_grad`, a padding token counted in the loss, or dropout left on at eval. Fixing the bug makes the test pass.
- **No downloads in tests:** models come from tiny random configs.
- **`check.py`** prints `week | passed/total | gate ✅/⛔`. It lists skipped GPU tests separately, so a skipped test is never mistaken for a pass.

### Planned exercises (illustrative, finalized during implementation)

- **W11:** RoPE, RMSNorm, SwiGLU, GQA head broadcasting, an MLA latent projection, a top-k MoE router with load-balancing loss, Muon's Newton–Schulz step, a Chinchilla fit, FLOPs and memory accounting.
- **W12:** MinHash signatures and LSH buckets, exact and near-duplicate detection, a fastText-style quality score threshold, the data-mixture sampler.
- **W15:** the Bradley–Terry loss, the PPO clipped objective with KL penalty, GAE, the DPO loss, and a check that the implicit reward matches DPO.
- **W16:** GRPO group-normalized advantages, the DAPO clip-higher change and token-level averaging, the Dr. GRPO length-bias fix, a verifiable math reward.
- **W23:** a KV-cache decode loop, a paged block table, speculative-decoding acceptance (with a check that the output distribution is exact), INT8 and INT4 group quantization with error bounds, a continuous-batching scheduler step.

## 7. Papers

- **Deep guides** (`papers/<slug>.md`), about 55–60 total. Each has:
  - the citation and link
  - why it matters (2 lines)
  - a reading map, saying which numbered sections to read, skim or skip (checked against the real paper)
  - the key idea in plain English with one analogy
  - the key equations with every symbol defined
  - 5 questions with answers at the bottom
  - the linked exercise
  - an 🏢 internal pairing (a reading-group recording, if one exists)
  - a **Since then** note on what changed or replaced it, as of December 2026
- **Skim cards** sit inline in the week README: 5 lines plus 2 questions.
- The papers table in `resources.md` becomes the full index, with columns for week, deep or skim, and guide link.

## 8. Interview, code reading, exams

- **🎤 Interview drills** come in two kinds:
  - *Timed coding:* for example, masked multi-head attention in 20 minutes, from a blank file. The tests are reused.
  - *ML system design (from W6):* each prompt has a rubric (requirements, data, model, training, evaluation, serving, cost, risks) and a model-answer outline.
- **🔍 Code reading:** one file per week, pinned to a commit SHA. Examples: nanoGPT `model.py`, HF `modeling_llama.py`, TRL `GRPOTrainer`, the vLLM scheduler, the FlashAttention Triton tutorial, *needle* internals. Each comes with 5 questions and answers.
- **📝 Exams:** E1 (W5), E2 (W12), E3 (W17), E4 (W24) and HW (H8). Each is 3 hours, closed notes.
  - Part A is written, with answers in `solutions/exams/`.
  - Part B is coding from blank files, graded by `test_exam.py`.
  - Passing means ≥ 80% on each part. A failed exam means a review week built from the missed topics.

## 9. Freshness

- My built-in knowledge goes to mid-2026. Before writing each week, research what changed from June to December 2026: arXiv, major lab reports and blogs, newer offerings of CS336, CS224n, CS231n, CS285 and DLSys, and the release notes of TRL, vLLM, SGLang and PyTorch.
- Where a course has a newer offering, use the newest public assignments.
- Anything that can't be verified from a source is left out.
- 🆕 sections cite their sources with dates. The README carries a "last verified" date.

## 10. Safety and compute

- Internal links and internal talk titles appear in `weeks/*/README.md` and `resources.md`. So `~/ml-learning` stays local and is never pushed to a public remote.
- `exercises.py`, the test files and the solutions contain no internal content, so you can copy them into your personal `ml-journey` repo.
- University assignment solutions: follow each course's honor-code note. Don't publish solutions where the course asks you not to.
- Never put Amazon-internal code, documents or data into Colab, Kaggle, rented GPUs or public repos. All datasets are public.
- **Rented GPUs:** every 💲 build lists its cost estimate and includes a shutdown checklist (stop the instance, delete its volumes).
- **Isengard personal account (alternative):** needs the manager's approval as financial owner. It's non-production. Use the least-privilege role, and turn everything off after each run.

## 11. Migration of existing content

1. The original guide is committed (`a6199ca`).
2. Existing week content moves into `weeks/<id>/README.md` and is rewritten to the new map (§3) and template (§4). Useful builds, ✅ questions and 🆘 tips are kept.
3. `plan.md` becomes the overview. `README.md` is updated with the new rhythm, gates, grading and compute.
4. `resources.md`:
   - Add the university-course and internal sections.
   - Replace the 4 MLU courses that are no longer in the catalog (*Accelerated Tabular Data*, *Accelerated Computer Vision*, *Accelerated NLP*, *Fine Tuning LLMs*) with current equivalents or their public versions.
   - Expand the papers index.

## 12. Build order and verification

1. **Framework:** `conftest.py`, `check.py`, `requirements.txt`, the templates.
2. **W1 as the pilot:** build it fully, verify it, and **show it to the user** before mass-producing the other weeks.
3. **Remaining weeks in phase batches:** 1 → 2 → 3 → 4 → 5 → 6 → hardware, then the exams, papers index and interview material. Each phase batch is verified before the next starts.
4. **Verification gate before calling it done:**
   - `ML_SOLUTIONS=1 pytest` is all green (GPU tests are run on a GPU or explicitly listed as unverified).
   - Plain `pytest` against the stubs is all red.
   - Every link is fetched.
   - Paper section numbers are checked against the PDFs.
   - The hour totals are checked.
   - The 🆕 sources are dated.
   - Every university assignment link points to a public, current handout.

## 13. Out of scope

- Speech and audio, recommender systems (beyond the MLU MATH project), time series, detection and segmentation, graph neural networks.
- Automatic grading of builds or of university assignments beyond their own tests.
- Any web UI or progress syncing.
