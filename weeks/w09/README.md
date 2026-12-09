# Week 9 · Training loop, optimizers and the speed run

> **Phase 3: Pretraining** · ~40 h · [← Week 8](../w08/README.md) · [Week 10 →](../w10/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w09`

> 💡 **Big idea:** A model is only as good as the loop that trains it. The loop is a factory line (batch, forward, loss, backward, clip, optimizer step, schedule, checkpoint), and a defect at any station ships silently: the loss still falls, just not as far. This week you build every station for your CS336 model, train it for real on a rented GPU, learn the optimizer that now sets speed records (Muon), and then run the fastest public GPT-2-small training script to see how far a well-built loop can go.

🎯 **By Sunday you can:**
1. Implement CS336 A1's training half (cross-entropy, AdamW, cosine schedule, clipping, `get_batch`, checkpointing) so its tests pass, and train the A1 TinyStories model to validation loss ≤ 1.45 after 327.68M tokens on one H100 (≤ 2.00 after 40M tokens on your laptop).
2. Derive Adam's bias correction, why decoupled weight decay isn't L2, the momentum stability limit ($\eta h < 38$ at $\beta = 0.9$), token-weighted gradient accumulation and the gradient-noise-scale estimators, and check each one numerically.
3. Implement Muon from scratch (Newton–Schulz, Nesterov momentum, RMS matching, decoupled decay), matching a float64 reference to $10^{-9}$ and `torch.optim.Muon` to within 3%, and explain which parameters must stay on AdamW.
4. Count training FLOPs per token ($6N + 12LdT$), compute MFU, budget a run in GPU-hours and dollars, and run modded-nanogpt on 8×H100 to a mean FineWeb validation loss ≤ 3.28 for about $9.
5. Find two silent training-loop bugs (a scheduler stepped per microbatch, bf16 weights without fp32 masters) from their symptoms alone.

## ⏱ Hour budget

Assignment-heavy week (spec §4).

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 time-box or its free alternative) | 6 |
| 📖 Reading + 📄 papers + 📝 notes | 4 |
| 🎓 Assignment + 🛠 Build (CS336 A1 §4–6 code 8.5 h, build 13.5 h) | 22 |
| 🧪 Exercises + debug drills | 4 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [Karpathy, *Let's reproduce GPT-2 (124M)*](https://www.youtube.com/watch?v=l8pRSuU81PU) 🆓 · code: [build-nanogpt](https://github.com/karpathy/build-nanogpt/tree/6104ab1b53920f6e2159749676073ff7d815c1fa) | The whole video (4 h 1 min). It builds the loop step by step, one commit per idea: the GPT-2 init, TF32 and bf16 autocast, `torch.compile`, FlashAttention, "nice" vocabulary sizes, AdamW betas and clipping, the warmup + cosine schedule, weight decay on 2-D parameters only, fused AdamW, gradient accumulation, DDP, FineWeb-Edu, validation and HellaSwag. Keep notes §1–5 open; don't code along (A1 is your implementation) | 4 |
| ⭐ | [CS336 Spring 2026, Lecture 5: GPUs and TPUs](https://www.youtube.com/watch?v=izZba4UA7iY) 🆓 ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV), [slides](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_05.pdf)) | All 78 min, slowest on part 2 (slides 20–36: the roofline, low precision, fusion, recomputation). It explains why your MFU will be low and why bf16 is fast. Week 10 builds on it with kernels | 1.25 |
| | 🏢 *Reducing Communication Overhead in Muon* (see [🏢 Internal](#-internal)). **Free alternative:** Bernstein, [*Deriving Muon*](https://jeremybernste.in/writing/deriving-muon), worked through with pen and paper | one or the other | 0.75 |

The spec lists CS336 lectures 4–5 for this week. In the Spring 2026 offering Lecture 4 is attention alternatives and mixture-of-experts, which is Week 11's topic, so this week uses Lecture 5 plus the training-loop parts of Lectures 2–3 (📖) that Week 8 introduced.

## 🎓 University assignment

**CS336 Spring 2026, Assignment 1 (Basics), second half: handout §4 Training a Transformer LM, §5 Training loop, §6 Generating text and §7 Experiments.** [Handout PDF](https://github.com/stanford-cs336/assignment1-basics/blob/a158843b20107949f1a8d7df1b05cd33b9166712/cs336_assignment1_basics.pdf) (version 26.0.3) · [Repo at `a158843`](https://github.com/stanford-cs336/assignment1-basics/tree/a158843b20107949f1a8d7df1b05cd33b9166712) · [Course page](https://cs336.stanford.edu/)

```bash
git clone https://github.com/stanford-cs336/assignment1-basics ~/ml-assignments/cs336-assignment1-basics   # skip if you cloned it in Week 8
cd ~/ml-assignments/cs336-assignment1-basics && git log -1 --format=%h                                # a158843 or newer
uv run pytest -k "test_cross_entropy or test_adamw or test_get_lr_cosine_schedule or test_gradient_clipping or test_get_batch or test_checkpointing"   # gate: all pass
```

The repo's README still says "Spring 2025", but the handout is version 26 (see `CHANGELOG.md`); the setup is the same `uv` workflow as Week 8. Connect each function through `tests/adapters.py`. Data downloads are in the README (`wget` from Hugging Face: TinyStories V2 and the CS336 OpenWebText sample).

This week, part by part:
- **§4 (5 h):** `cross_entropy` (4.1); the SGD toy and `learning_rate_tuning` (4.2); `adamw` and the written `adamw_accounting` (4.3; do the memory and FLOP count yourself, notes §2.3 and §5 give you the method); `learning_rate_schedule` (4.4); `gradient_clipping` (4.5).
- **§5–6 (3.5 h):** `data_loading` with `np.memmap` (5.1), `checkpointing` (5.2), `training_together` (5.3), and `decoding` with temperature and top-p (§6).
- **§7 (in the build):** `experiment_log`, a shortened `learning_rate` sweep with a divergent run, `generate`, `layer_norm_ablation` and `pre_norm_ablation` at low-resource scale, and `main_experiment` on OWT. The handout budgets these in B200-hours; [build/BUILD.md](build/BUILD.md) maps them onto your laptop plus about two H100-hours. `batch_size_experiment`, `no_pos_emb`, `swiglu_ablation` and the leaderboard are 🔥.

**Honor code.** The handout's statement on AI tools allows them for conceptual questions and API documentation, but not for implementing any part of the assignment, coding agents and autocomplete included. Follow that here too: writing it yourself is the point, and this week's exercises cover different ground on purpose. Keep your solutions in a private repository, never a public one.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 1.5 h |
| ⭐ | Liu et al., *Muon is Scalable for LLM Training*, with Jordan's post, using the [paper guide](../../papers/muon.md) | see 📄 | 1 h |
| ⭐ | Hägele et al., WSD schedules, with the [paper guide](../../papers/wsd-schedule.md) | see 📄 | 0.75 h |
| | GPT-3 (Brown et al. 2020), skim card below | §2.1–2.3, App. B | 0.25 h |
| | [CS336 Lecture 3 slides](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_03.pdf) 🆓 | Slides 48–56: dropout and weight decay in practice, why weight decay helps LLMs, stability tricks, z-loss (54), QK-norm (55), logit soft-capping (56) | 0.25 h |
| | [CS336 Lecture 2 trace](https://cs336.stanford.edu/lectures/?trace=lecture_02) 🆓 ([source at `de53a9f`](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_02.py#L502-L790)) | The `gradients_flops`, `optimizer`, `train_loop`, `gradient_accumulation` and `activation_checkpointing` sections: Lecture 2's FLOP and memory accounting for exactly the loop you are writing | 0.25 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Liu et al., *Muon is Scalable for LLM Training* (2025), with Jordan, *Muon: An optimizer for hidden layers in neural networks* (2024) | deep | [papers/muon.md](../../papers/muon.md) | `exercises.py` #7, #8 (and #3) |
| Hägele et al., *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations* (NeurIPS 2024) | deep | [papers/wsd-schedule.md](../../papers/wsd-schedule.md) | `exercises.py` #1 |

**Skim card: Brown et al., *Language Models are Few-Shot Learners* (GPT-3, 2020).** What: eight GPT models from 125M to 175B parameters, all trained on 300B tokens (§2.1, Table 2.1). Why this week: App. B is a complete, published pretraining recipe: Adam with $\beta = (0.9, 0.95)$ and $\epsilon = 10^{-8}$, global-norm clipping at 1.0, weight decay 0.1, a 375M-token warmup, cosine decay to 10% over 260B tokens, documents packed into 2,048-token contexts, and a batch ramp from 32k tokens to full size over the first 4–12B tokens. Key result for us: §2.3 says the batch size was guided by the gradient noise scale (notes §9), with larger models using larger batches and smaller learning rates. Look at Table 2.1: the learning rate falls from $6.0\times10^{-4}$ (125M) to $0.6\times10^{-4}$ (175B) while the batch grows from 0.5M to 3.2M tokens. [arXiv:2005.14165](https://arxiv.org/abs/2005.14165)
- Q1: Why does the learning rate go *down* as the models get bigger, while the batch goes up? (§2.3: larger models need a smaller rate to train stably, and can use a larger batch efficiently; the authors measured the gradient noise scale during training to choose it.)
- Q2: Convert GPT-3's warmup into steps for the 125M model. (375M tokens / 0.5M tokens per batch = 750 steps, ignoring the batch ramp.)

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [*Reducing Communication Overhead in Muon*](https://broadcast.amazon.com/videos/1734440) 🏢 (Broadcast, an intern's final presentation) | Why a lab would switch from AdamW to Muon, a recap of Newton–Schulz and the RMS-matching trick from the Muon paper, then the real cost at scale: Newton–Schulz needs each whole matrix on one device, which fights with sharded optimizer state, and ways to reduce that communication. The page shows no duration; from the transcript length the recording is about an hour, with the talk taking roughly the first 35–40 minutes. Watch the talk and skip the Q&A | 0.75 h time-box, counted in 📺 |
| [*Demystifying Modern LLM Pretraining*](https://broadcast.amazon.com/videos/2034787) 🏢 (internal PoA talk) | A pretraining lead's view of the recipe: why the team moved from an Adam baseline to a Muon-style optimizer, which stability signals they watch (layer-wise gradient norms, low-precision underflows, weight spectral norms) and how to rewarm and re-decay the learning rate for continued pretraining. Revisit those parts with this week's notes in hand | optional, not counted |

## 🔍 Code reading

**[pytorch/torch/optim/_muon.py](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/optim/_muon.py)** (release 2.15.0, commit `31a77fc`, the version you have installed). Read `_zeropower_via_newtonschulz` (lines 32–71), `_adjust_lr` (74–87), the class and its docstring (90–316) and `_single_tensor_muon` (319–352). It is the production version of your Exercises 7 and 8, and it differs from the paper in small ways that matter. Answer before checking [notes.md](notes.md#code-reading-answers):
1. Line 344 is `buf.lerp_(grad, 1 - momentum)`, an EMA, while the docstring writes $B_t = \mu B_{t-1} + g_t$. Do the two give the same update? What does differ?
2. Line 56 casts to bf16 before Newton–Schulz. Why is that fine here, when debug drill D2 shows bf16 weights are not?
3. Lines 57–58 and 69–70 transpose when `rows > cols`. How many FLOPs per step does that save for a 4096 × 1024 weight?
4. `_adjust_lr` offers "original", "match_rms_adamw" and "spectral_unclamped". What update RMS does each give for 1024 × 4096 and 4096 × 1024 weights, and which is the default?
5. The docstring example (lines 289–296) sends every `p.ndim == 2` parameter to Muon, and line 351 decays with the unadjusted `lr`. What's wrong or surprising about each?

## 🧪 Exercises

Run: `pytest weeks/w09 -q` (tests) · `python check.py weeks/w09` (gate). They cover what A1's tests don't: modern variants, paper equations and failure modes.

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `wsd_lr` | `exercises.py` | Warmup-stable-decay with linear, 1-sqrt and cosine cooldowns (Hägele et al. eq. 1; notes §3.3) |
| 2 | `train_flops_per_token`, `mfu` | `exercises.py` | $6N + 12LdT$ and MFU (PaLM App. B), checked on the A1 and GPT-2 configs (§5) |
| 3 | `muon_param_groups` | `exercises.py` | Which parameters go to Muon and which to AdamW, tied weights and frozen ones included (§8.3) |
| 4 | `cross_entropy_z_loss` | `exercises.py` | PaLM's z-loss with padding masked, stable at logits of $10^4$, gradient checked (§6) |
| 5 | `stochastic_round_bf16` | `exercises.py` | Unbiased fp32 → bf16 rounding with a bit trick; shows why round-to-nearest stalls (§7) |
| 6 | `accumulate_gradients` | `exercises.py` | Token-weighted accumulation that equals one big batch with uneven padding (§4.2) |
| 7 | `newton_schulz` | `exercises.py` | The quintic iteration acts on singular values; batched, scale-invariant (Liu et al. eq. 2; §8.2) |
| 8 | `Muon` | `exercises.py` | Nesterov momentum, RMS matching (eq. 4), decoupled decay; agrees with `torch.optim.Muon` (§8) |
| 9 | `gradient_noise_scale` | `exercises.py` | Unbiased $\lvert G\rvert^2$ and $\operatorname{tr}\Sigma$ from two batch sizes (McCandlish et al. eq. A.2; §9) |
| 10 | `save_training_state`, `load_training_state` | `exercises.py` | Bit-exact resume with dropout and random batches, loadable with `weights_only=True` (§10) |
| D1 | 🐛 With gradient accumulation the loss stops improving early, and the logged learning rate reaches its floor a quarter of the way through | `debug_accum_schedule.py` | find and fix the silent bug |
| D2 | 🐛 A bf16 run flattens at twice the fp32 loss exactly as the learning rate decays, and its weights stop moving | `debug_bf16_master.py` | find and fix the silent bug |

## 🛠 Build: train the A1 model for real, then run the speed run

Practice runs on your laptop (a low-resource TinyStories run, a learning-rate sweep with a divergent run, two ablations), then one H100 for about two hours for the full TinyStories run and the OWT `main_experiment`, then the modded-nanogpt speed run at commit `4ea6b93` on 8×H100. **Target:** TinyStories validation loss ≤ 1.45 after 327.68M tokens and OWT ≤ 5.00 (both from the A1 handout), and a mean final FineWeb validation loss ≤ 3.28 over three speed-run logs (the repository's target), measured by `python weeks/w09/build/evaluate.py all …`; the laptop run must reach ≤ 2.00 at 40M tokens (`evaluate.py tinystories … --low-resource`). **Compute:** 💲 Runpod, 1×H100 SXM for about 2 h at $2.69/h (about $5.40) and 8×H100 SXM for about 25 min at $21.52/h (about $9), so about $15 in total, Community Cloud prices checked 2026-12-08; your laptop for the rest. The run times are estimates; the handout gives them only for B200s. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (30 min):** Muon from a blank file. Delete your `newton_schulz` and `Muon`, rewrite both, then run `pytest weeks/w09 -k "test_ns or (muon and not groups)"`.
- **Timed coding (15 min):** token-weighted accumulation and z-loss. Same drill: `pytest weeks/w09 -k "test_accumulate or ce_z"`.
- **System design (45 min):** "You have $2,000 of H100 time and two weeks. Plan the pretraining run for the best English base model you can hand to a fine-tuning team." Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline). Spend the last 30 min checking yourself against it, out loud.

## 🆕 State of the art (December 2026)

- **modded-nanogpt record #92, 0.665 minutes**: on 30 August 2026 the speed run reached 3.28 FineWeb validation loss on 8×H100 in under 40 seconds, with full FP8 MLPs, a sampled softmax early in training, an 84.6M-row hashed n-gram table, the ANVIL optimizer stack, mixed-width attention and full CUDA-graph capture. Muon entered in record #3 (24.9 min, October 2024); the almost 70× speed-up since llm.c's 45 minutes is this week's syllabus in compressed form. Source: https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71 (verified 2026-12-08)
- **PyTorch 2.15 optimizer changes**: fixes `torch.optim.Muon` overwriting its momentum with bf16 gradients, adds a public `torch.optim.functional` module (`adam`, `adamw`, `sgd`, `muon` and more), deprecates passing a bare `set` of parameters to an optimizer (its order can change, so optimizer state could silently mismatch on reload), and makes distributed checkpoints unreadable by 2.14. Each one touches this week's loop. Source: https://github.com/pytorch/pytorch/releases/tag/v2.15.0 (verified 2026-12-08)
- **Stale momentum at data switches**: Muon's momentum keeps steering updates long after a staged-pretraining data switch, because finite Newton–Schulz saturates on strong stale directions; clearing Muon's matrix momentum at the known switch lowers the final loss on the removed data by about 0.13 nats per token without hurting the new data. A reason to treat optimizer state as part of the data recipe. Source: https://arxiv.org/abs/2612.10927 (verified 2026-12-08)
- **Temporary weight decay in Muon**: a decay window can raise the loss when it ends yet lower the final loss, and early decay leaves a lasting weight-norm deficit, from 162M to 3.4B parameters; judge schedules at the final budget, not mid-run. Source: https://arxiv.org/abs/2611.17876 (verified 2026-12-08)
- **WSqD, a horizon-free schedule**: replaces WSD's constant phase with a shifted inverse-square-root base and keeps the linear cooldown, so extending a run doesn't leave the peak rate mistuned; minimax-optimal in the stochastic convex setting. The next step after this week's WSD paper. Source: https://arxiv.org/abs/2607.10959 (verified 2026-12-08)
- **Batch size as a schedule**: a closed-form optimal batch-size schedule for any learning-rate schedule, and joint scaling laws that beat a static batch; a theoretical lens on GPT-3's batch ramp and the speed run's 8 → 16 → 24 schedule. Source: https://arxiv.org/abs/2607.27731 (verified 2026-12-08)

## 🔥 Stretch

- The rest of A1 §7: the full `learning_rate` sweep and `batch_size_experiment` at the 327.68M-token budget, `no_pos_emb` (NoPE), `swiglu_ablation`, and the [A1 leaderboard](https://github.com/stanford-cs336/assignment1-basics-leaderboard) rules on OWT.
- Train your A1 model with Muon on the hidden matrices (your Exercise 8, or `torch.optim.Muon(..., adjust_lr_fn="match_rms_adamw")`) and AdamW for the rest, at AdamW's learning rate. Does eq. 4's promise hold?
- WSD with a 1-sqrt cooldown instead of cosine, and two cooldowns branched from one stable-phase checkpoint.
- Measure the gradient noise scale (Exercise 9) during training from microbatch gradients, and compare it with your batch-size results.
- The research reading-group session [*Logarithmic-time Schedules for Scaling Language Models with Momentum*](https://broadcast.amazon.com/videos/1870930) 🏢 (about 30 min): how optimizer researchers pick apart a schedule paper.
- Read the modded-nanogpt records table from #3 to #92 and pick three records to reproduce on 1×H100 at reduced scale (the README says `--nproc_per_node` can be lowered without changing behaviour).

## 🗓 Day by day

- **Mon (4.5 h):** Karpathy GPT-2, first 1.5 h (1.5) · notes §0–2 (0.25) · Lecture 2 trace sections (0.25) · GPT-3 skim (0.25) · A1 setup, §4.1–4.2 (1.75) · Exercises 1–2 (0.5)
- **Tue (4.5 h):** Karpathy, next 1.25 h (1.25) · notes §3–4 (0.25) · WSD paper with the guide (0.75) · A1 §4.3 AdamW and its accounting (1.75) · Exercises 3–4 (0.5)
- **Wed (4.5 h):** Karpathy, last 1.25 h (1.25) · Lecture 3 slides 48–56 (0.25) · A1 §4.4–4.5 (1.5) · A1 §5.1–5.2 (1) · Exercises 5–6 (0.5)
- **Thu (4.5 h):** CS336 Lecture 5 (1.25) · notes §5–7 (0.5) · A1 §5.3 training loop and §6 decoding (2.5) · Exercise 9 (0.25)
- **Fri (4.5 h):** 🏢 Muon talk or *Deriving Muon* (0.75) · Muon paper and Jordan's post with the guide (1) · notes §8–13 (0.5) · Exercises 7–8 (1.25) · Build Part A: overfit a batch, start the low-resource run, the sweep and the ablations in the background (1)
- **Sat (9 h):** Build Part A: check the runs, plot the sweep (1) · Build Part B: the H100 session and its analysis (5) · Exercise 10 (0.5) · debug drills D1 and D2 (0.5) · code reading (2)
- **Sun (8.5 h):** Build Part C: read before you run, then the 8×H100 session (2.5) · Build Part D: experiment log, `evaluate.py` PASS, write-up and cost table (4) · interview drills (2)

Total: 40 h.

## ✅ Gate (all required before Week 10)

- [ ] `python check.py weeks/w09` shows ✅
- [ ] CS336 A1: `uv run pytest -k "test_cross_entropy or test_adamw or test_get_lr_cosine_schedule or test_gradient_clipping or test_get_batch or test_checkpointing"` passes
- [ ] `python weeks/w09/build/evaluate.py all …` prints `build target: PASS` (and the low-resource run passed), and your experiment log, write-up and cost table are in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Derive Adam's bias correction. What goes wrong at step 1 without it?
  2. Why is AdamW's weight decay not the same as adding an L2 penalty in Adam?
  3. What do warmup and gradient clipping protect against, and when would you choose WSD over cosine?
  4. How many training FLOPs per token does a decoder Transformer need? Compute MFU for 150k tokens/s on the A1 model on an H100.
  5. What does a Muon step do to the momentum's singular values, why Newton–Schulz instead of an SVD, and which parameters stay on AdamW?
  6. What must a checkpoint hold to resume bit-exactly?

## 🆘 Stuck?

- **`test_adamw` fails by a small amount:** steps start at $t = 1$, the moments update before the step, and the handout's Algorithm 1 fixes where weight decay and $\epsilon$ go. Follow it exactly, not PyTorch.
- **The loss is `nan` within the first hundred steps:** the peak learning rate is past the stability edge or warmup is missing (notes §3.1). Log the pre-clip gradient norm; compute the loss in fp32.
- **Training is far slower than the handout's 20–30 B200-minutes:** profile before you pay. Usual causes: evaluating or checkpointing too often, a Python loop over tokens, copying the whole dataset to the GPU, or no `torch.compile`. `get_batch` should index a memmap and move one batch with `non_blocking=True`.
- **Indexing with your `uint16` tokens fails or gives garbage:** convert the sampled windows with `.astype(np.int64)` before `torch.from_numpy`.
- **MPS training is unstable:** don't enable TF32 there (the handout reports silently broken kernels), and use `torch.compile(model, backend="aot_eager")`.
- **D1 prints a PyTorch warning about `lr_scheduler.step()`:** it is a clue, not the whole story. Log the learning rate per optimizer step and compare it with `lr_schedule`.
- **modded-nanogpt can't load its attention kernel (`libcudart.so.13`):** the host or image lacks a CUDA 13 runtime. Terminate, then redeploy with the CUDA-version filter and a CUDA 13 image (BUILD.md, Part C). Don't debug on an 8-GPU clock.
- **You forgot to shut a pod down:** terminate it now and check the billing page; a stopped pod still bills for its volume.
- **`check.py` is below 100%:** run `pytest weeks/w09 -k <name> -q`. Each assertion message names the likely mistake.
