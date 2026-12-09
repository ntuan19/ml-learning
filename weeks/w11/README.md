# Week 11 · Scaling laws and modern architectures

> **Phase 3: Pretraining** · ~40 h · [← Week 10](../w10/README.md) · [Week 12 →](../w12/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w11`

> 💡 **Big idea:** before you spend a million GPU-hours, you spend a few thousand to learn the shape of the loss. Train small models at several budgets, find the best size at each, and fit a power law. Chinchilla's answer: grow the model and the data together, about 20 tokens per parameter. The same week asks *what* to scale. A 2026 block is GPT-2's block with six changes (RMSNorm, rotary positions, a gated FFN, QK-norm, shared or compressed KV heads, sparse experts), each of which buys quality per FLOP or memory per token. It's like test-driving a scale model in a wind tunnel before building the plane, after first deciding which wing shape is worth testing.

🎯 **By Sunday you can:**
1. Count parameters, training FLOPs ($6N$ plus $12LTd$ for attention) and KV-cache bytes for a dense, GQA, MoE or MLA transformer, matching real modules and `FlopCounterMode` exactly (Exercises 1–2).
2. Derive Chinchilla's compute-optimal allocation (eq. 4) on a blank page and explain why Kaplan's exponent was 0.73.
3. Run an IsoFLOP sweep on TinyStories at three budgets, fit Approaches 2 and 3, and predict a held-out run 3× past your largest budget to within 5% of its validation loss (build, Part B).
4. Implement RoPE (both layouts, with a KV cache), GQA with QK-norm, DeepSeek-V3 routing with bias-only balancing, a sparse MoE layer and MLA in its absorbed form, passing every test in `weeks/w11`.
5. Measure what each of RMSNorm, RoPE, SwiGLU, QK-norm, GQA and MoE changes at fixed compute, against run-to-run noise (build, Part A).

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 time-box or its free alternative) | 6 |
| 📖 Reading + 📄 papers + 📝 notes | 4 |
| 🎓 Assignment + 🛠 Build (A3 IsoFLOP problem 2 h, build 20 h) | 22 |
| 🧪 Exercises + debug drills | 4 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

All four lectures are from **Stanford CS336, Spring 2026** ([course page](https://cs336.stanford.edu/), [YouTube playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)).

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [CS336 Lecture 9: Scaling Laws](https://www.youtube.com/watch?v=Q15rhEWZPQ4) 🆓 ([slides](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_09.pdf)) | Kaplan, Chinchilla's three approaches, IsoFLOPs, data and model scaling | 1.3 h (77 min) |
| ⭐ | [CS336 Lecture 3: Architectures](https://www.youtube.com/watch?v=lVynu4bo1rY) 🆓 ([slides](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_03.pdf)) | What modern LMs share: pre-norm, RMSNorm, SwiGLU, RoPE, GQA/MQA, QK-norm, aspect ratios and hyperparameters | 1.5 h (89 min) |
| ⭐ | [CS336 Lecture 4: Attention Alternatives](https://www.youtube.com/watch?v=cKSwj_qZ8Jg) 🆓 ([slides](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_04.pdf)) | Linear attention and state-space models (Mamba), sparse attention, MLA; mixture of experts: routing, balancing, DeepSeek's designs | 1.4 h (86 min) |
| | [CS336 Lecture 11: Scaling Laws](https://www.youtube.com/watch?v=vTfEyOyzV9E) 🆓 ([slides](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_11.pdf)) | Case studies (does Chinchilla's recipe hold?), μP and hyperparameter transfer, WSD schedules | 1.3 h (77 min) |
| | 🏢 time-box (0.5 h): [MLU Tech Talk: *Beyond Bigger*, the evolution of scaling laws](https://broadcast.amazon.com/videos/1461777) | Watch 30 minutes from the log-log power-law plots and Kaplan et al. (about 35 minutes in) through Chinchilla's compute-optimal allocation (about 65 minutes in). The first half hour is motivation and how to compare architectures with small runs. The offsets are estimates: the transcript has no timestamps. **Free alternative, same length:** Besiroglu et al., [*Chinchilla Scaling: A replication attempt*](https://arxiv.org/abs/2404.10102), §1–4 | 0.5 h |

## 🎓 University assignment

**CS336 Assignment 3 (scaling), Spring 2026 (v26.0.5)**, problem `chinchilla_isoflops` this week. [Handout (PDF)](https://github.com/stanford-cs336/assignment3-scaling/blob/03e9372992e913061b9e78b5cfcb62ad8a87de35/cs336_assignment3_scaling.pdf) · [Repo at `03e9372`](https://github.com/stanford-cs336/assignment3-scaling/tree/03e9372992e913061b9e78b5cfcb62ad8a87de35)

```bash
git clone https://github.com/stanford-cs336/assignment3-scaling ~/ml-assignments/cs336-a3
git -C ~/ml-assignments/cs336-a3 checkout 03e9372   # the v26.0.5 handout this week was written against
cd ~/ml-assignments/cs336-a3 && uv sync     # the API client (pydantic, requests, rich) and the dev tools; not the JAX/Modal `server` extra
uv run python -c "import json; print(len(json.load(open('data/isoflops_curves.json'))), 'runs')"   # 72 runs
uv run --with numpy --with scipy --with matplotlib python isoflops.py   # your script for the problem below
```

What's public and what isn't:

- **`chinchilla_isoflops` (5 points, 2 h): do it.** Using `data/isoflops_curves.json` (synthetic runs with `parameters`, `compute_budget`, `final_loss`), take the lowest-loss run per budget as in the handout, fit $N_{opt}\propto C^a$ and $D_{opt}\propto C^b$, plot the points with the extrapolation up to $10^{24}$ FLOPs, and report your predictions for $10^{23}$ and $10^{24}$ FLOPs. Then refit with the parabola vertex from Exercise 6 and compare. Write the results in your journal.
- **`scaling_laws` (50 points): not available to you.** It runs experiments through a training API at `hyperturing.stanford.edu:8000` that needs an 8-digit Stanford student ID as `A3_API_KEY` and the Stanford network or VPN (checked 2026-12-08: not reachable from outside). The repo's "for non-students" path needs Modal and DCLM data, which is beyond this week's $0 budget. **The fallback is this week's build:** the same problem at laptop scale (sweep small budgets, choose the model size for a budget 3× past them, predict its loss, then train it and check) with your own A1-style model on TinyStories, on your Mac.
- A3 has no autograded tests for your work: its `tests/` folder tests the course's API server and scheduler, and `make_submission.sh` only packages your code. So the gate uses your `chinchilla_isoflops` deliverables plus the build's `evaluate.py`.

**Honor code.** The handout's "Statement on AI tools" forbids AI tools, coding agents and AI autocomplete included, for implementing any part of the assignment. The repo's `AGENTS.md` tells AI assistants to explain, not write code. So write `chinchilla_isoflops` yourself, before you open `solutions/weeks/w11/`. The course runs every spring, so keep your A3 code, plots and $10^{23}$/$10^{24}$ predictions private.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all; run the code blocks | 1.5 h |
| ⭐ | [papers/chinchilla.md](../../papers/chinchilla.md) with the paper | §1, §3.2–3.4, App. D.2 | 1 h |
| ⭐ | [papers/deepseek-v3.md](../../papers/deepseek-v3.md) with the report | §2.1.1–2.1.2, §4.2, §4.5.2–4.5.3 | 0.75 h |
| | [papers/roformer-rope.md](../../papers/roformer-rope.md) with the paper | §3.1–3.2, §3.4.2 | 0.5 h |
| | Skim cards below (Kaplan, GQA) | | 0.25 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Training Compute-Optimal Large Language Models (Hoffmann et al., 2022) | deep | [papers/chinchilla.md](../../papers/chinchilla.md) | `exercises.py` #3, #6, #9 |
| RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al., 2021) | deep | [papers/roformer-rope.md](../../papers/roformer-rope.md) | `exercises.py` #4 |
| DeepSeek-V3 Technical Report (DeepSeek-AI, 2024) | deep | [papers/deepseek-v3.md](../../papers/deepseek-v3.md) | `exercises.py` #7, #8, #10 |
| Scaling Laws for Neural Language Models (Kaplan et al., 2020) | skim | card below | #1–2 (FLOP counting) |
| GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (Ainslie et al., 2023) | skim | card below | #5 |

**Skim card: Scaling Laws for Neural Language Models (Kaplan et al., 2020).** What: hundreds of runs showing test loss as power laws in non-embedding parameters, data and compute. Why: the first systematic scaling study, and the one Chinchilla corrected. Key result: $L(N) = (N_c/N)^{0.076}$ (eq. 1.1) and $N_{opt}\propto C^{0.73}$ (eq. 6.1). Look at Table 1 (the per-operation parameter and FLOP counts; attention's "Mask" row is $2n_{layer}n_{ctx}d_{attn}$, and eq. 2.2 sums it all as $C_{forward}\approx 2N + 2n_{layer}n_{ctx}d_{model}$) and Fig. 1. [arXiv:2001.08361](https://arxiv.org/abs/2001.08361)
- Q1: Kaplan's attention term is $2n_{layer}n_{ctx}d_{attn}$ per token; this course uses twice that. Where does the factor come from?
- Q2: Name the two experimental choices that most explain why $0.73$ differs from Chinchilla's $\approx 0.5$.

**Skim card: GQA (Ainslie et al., 2023).** What: share each key-value head across a group of query heads, interpolating between multi-head ($G = H$) and multi-query ($G = 1$) attention. Why: the KV cache, not FLOPs, limits decoding. Key result: a T5-XXL checkpoint uptrained with 5% of its original steps to GQA-8 nearly matches multi-head quality at nearly multi-query speed (Table 1). Look at Fig. 2 (the three layouts) and §2.1 (mean-pooling heads to convert a checkpoint). [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
- Q1: Why does MQA's quality loss matter more for large models, and how does GQA keep "the same proportional decrease in bandwidth" as models grow?
- Q2: How do you initialize the K and V heads of a GQA model from a multi-head checkpoint?

<details><summary>Skim-card answers</summary>

- Kaplan Q1: $QK^\top$ and $AV$ each cost $2Td_{attn}$ per token per layer over the full $T\times T$ square; Kaplan's count corresponds to one of them (or both with the causal half saved). Kernels and FLOP counters compute the full square (notes §1.2).
- Kaplan Q2: counting non-embedding parameters (and so leaving out the LM head's FLOPs) at small scale (Pearce and Song, 2024), and warmup and optimizer settings not tuned per scale, AdamW $\beta_2$ at small batch in particular (Porian et al., 2024). Chinchilla blamed Kaplan's single learning-rate schedule length, but Porian et al. found careful decay is not needed to recover Chinchilla's exponent.
- GQA Q1: Larger models have more heads, so MQA cuts KV heads from, say, 64 to 1, a far more aggressive cut than for small models. GQA with a fixed number of groups (for example 8) keeps the cache a fixed fraction of multi-head as the head count grows.
- GQA Q2: Mean-pool the original K and V heads within each group, then continue pretraining for a small fraction (5%) of the original steps.

</details>

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [*DeepSeek-V3 – A Breakthrough in Efficient LLM Training and Inference*](https://broadcast.amazon.com/videos/1442660) 🏢 | Reading-group walk-through of MLA, MoE with shared experts and aux-loss-free balancing; watch after Exercise 7 | about 75 min (estimated from the transcript's length; optional, outside the 40 h) |
| [Reading group Session 21 (09/11/2023): *RoFormer*](https://broadcast.amazon.com/videos/867468) 🏢 | The 2D complex-number view of RoPE, eqs. 12–16 | about 45 min (estimated; optional) |
| [*Data Constrained Scaling Law, Super-collapse* (Aug 12 2025)](https://broadcast.amazon.com/videos/1646778) 🏢 | What happens to the Chinchilla law when data must repeat; pairs with the 🔥 stretch | about 50 min (estimated; optional) |
| [MLU Tech Talk: *Beyond Bigger*](https://broadcast.amazon.com/videos/1461777) 🏢 | The rest of the talk beyond the 📺 time-box: the opening on comparing architectures with small proxy runs, and the end on inference-aware and over-trained models and how Llama 3 checked its law | about 1 h more (estimated; the whole talk is about 1.5 h; optional) |

## 🔍 Code reading

**[deepseek-ai/DeepSeek-V3/inference/model.py](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py)** (pinned at `9b4e978`): the official inference code of the 671B model, about 800 lines, with MLA in both its naive and absorbed forms and the sigmoid router with the balancing bias. Read `apply_rotary_emb`, `MLA`, `Gate`, `MoE` and `Transformer.forward`, then answer before checking [notes.md](notes.md#code-reading-answers):
1. What does the absorbed path cache per token and layer, and how many numbers is that with `config_671B.json`'s values?
2. Which lines absorb $W^{UK}$ into the query and $W^{UV}$ into the output, and how do they slice `wkv_b`?
3. Which RoPE layout does `apply_rotary_emb` use, in what precision, and how do new tokens in a decode step get their positions?
4. In `Gate.forward`, what does the bias change and what does it not change? For which model configuration does the bias exist?
5. `MoE.forward` writes `y[idx] += expert(x[idx]) * weights[idx, top, None]`. Why is that safe here when the same pattern is the bug in `debug_moe_combine.py`?

## 🧪 Exercises

Run: `pytest weeks/w11 -q` (tests) · `python check.py weeks/w11` (gate) · one exercise: `pytest weeks/w11 -q -k <name>`

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `param_counts`, `kv_cache_bytes` | `exercises.py` | Total vs active parameters; KV cache for GQA and MLA (Llama 3 8B, Mixtral, DeepSeek-V3 checks) |
| 2 | `forward_flops` | `exercises.py` | Matmul FLOPs per component, checked against `FlopCounterMode`; the $2N$ rule |
| 3 | `chinchilla_optimal` | `exercises.py` | Chinchilla eq. 4 |
| 4 | `rope`, `rope_permutation` | `exercises.py` | RoFormer eqs. 34–35, both layouts, absolute positions, float32 angles |
| 5 | `gqa_attention` | `exercises.py` | GQA with a KV cache and QK-norm, against SDPA |
| 6 | `isoflop_minimum`, `power_law_fit` | `exercises.py` | Chinchilla Approach 2 |
| 7 | `deepseek_route`, `update_router_bias`, `sequence_balance_loss` | `exercises.py` | DeepSeek-V3 eqs. 13–20 and the bias update |
| 8 | `moe_forward` | `exercises.py` | A sparse MoE layer with `index_add_` |
| 9 | `fit_parametric_loss` | `exercises.py` | Chinchilla Approach 3: Huber + LSE + L-BFGS from a grid |
| 10 | `mla_attention` | `exercises.py` | MLA, naive and absorbed (DeepSeek-V3 eqs. 1–11) |
| D1 | 🐛 Cached generation drifts after the first token | `debug_kv_rope.py` | find and fix the silent bug |
| D2 | 🐛 top-2 MoE behaves like top-1 | `debug_moe_combine.py` | find and fix the silent bug |

## 🛠 Build: modernize your model, then predict a run you haven't trained

Part A is an **architecture ladder**: seven 4-layer models at width 192, each adding one change to the one before (GPT-2 → RMSNorm → RoPE → SwiGLU → QK-norm → GQA → MoE), each trained for 200 steps (3.28M TinyStories tokens), plus two extra seeds to measure noise. Part B is a **compute-optimal sweep**: five sizes at each of $3\times10^{13}$, $10^{14}$ and $3\times10^{14}$ FLOPs, IsoFLOP minima, a power law, and a prediction, written to disk before you train it, of the validation loss of the predicted-optimal model at $10^{15}$ FLOPs. **Target:** held-out loss within 5% of your prediction, the modern dense model beating GPT-2 by at least 0.20 nats, the MoE no worse than the dense model at equal FLOPs, and expert load max/mean ≤ 1.5, all measured by `python weeks/w11/build/evaluate.py` (the reference: 3.2% on a scaled copy of Part B, 0.34 nats, 0.036 nats, 1.18). **Compute:** your Mac (MPS) or CPU, about 3.9 PFLOP in all, about 7 h of unattended runs on 2 CPU threads (MPS or more threads should be faster: time yours in the smoke test); $0. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (30 min): RoPE and GQA from a blank file.** Delete your `rope`, `rope_permutation` and `gqa_attention`, rewrite them from the docstrings, then run `pytest weeks/w11 -k "rope or gqa"`. Pass in 30 minutes.
- **Timed coding (20 min): a DeepSeek-style MoE layer.** Rewrite `deepseek_route` and `moe_forward`, then `pytest weeks/w11 -k "route or moe_"`.
- **System design (45 min):** *You have 4,096 H100-class GPUs for 60 days and must ship an open-weight model that serves cheaply at 128K context. Choose dense or MoE, size, tokens and attention, with numbers.* Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline).

## 🆕 State of the art (December 2026)

- **DeepSeek-V4.1-Flash**: a 552B-backbone multimodal MoE (16B active in decode, 8B in prefill) that cuts the global KV cache to 890 bytes per token with cross-layer KV reuse and FP4 KV storage, about 1/4 of DeepSeek-V4-Flash's; the KV-cache arms race of §6 continues. Source: https://arxiv.org/abs/2609.19969 (verified 2026-12-08)
- **Kimi K3**: a 2.8T-parameter MoE with 104B active that routes each token to 16 of 896 experts ("Stable LatentMoE") and reports about 2.5× better scaling efficiency than Kimi K2; fine-grained sparsity pushed further. Source: https://arxiv.org/abs/2607.24653 (verified 2026-12-08)
- **QK-Normed MLA**: shows QK RMSNorm is compatible with MLA's latent cache (absorb the static key weight into the query, keep one inverse-RMS scalar per token), beating QK clipping at 400M scale with under 2% decode overhead. Source: https://arxiv.org/abs/2606.16310 (verified 2026-12-08)
- **Rethinking MoE load balancing as feedback control**: the auxiliary loss acts like a proportional controller and DeepSeek-V3's bias update like an integral one; a pure-integral "PID (I)" balancer restores balance better after data-mixture shifts. Source: https://arxiv.org/abs/2611.09252 (verified 2026-12-08)
- **Compute-Optimal Is Not Cluster-Optimal (MOSAIC)**: a scaling law for sparse MoE coupled with a model of MFU, memory and communication; with FLOPs alone there is no interior optimal sparsity, but one appears once the cluster is in the loop. Source: https://arxiv.org/abs/2608.10605 (verified 2026-12-08)
- **Supercharging Olmo-core for MoE training**: an open MoE training stack (expert and pipeline parallelism, MXFP8) reaching 858 useful TFLOP/s per GPU at 1.2T parameters, and a warning: routers can learn to game the load-balancing loss ("token gerrymandering"). Source: https://arxiv.org/abs/2611.18956 (verified 2026-12-08)

## 🔥 Stretch

- **MLA's origin:** DeepSeek-V2 ([arXiv:2405.04434](https://arxiv.org/abs/2405.04434)), §2.1 "Multi-Head Latent Attention: Boosting Inference Efficiency", including the low-rank key-value joint compression and decoupled RoPE derivations (1 h).
- **Scaling laws at frontier scale:** Llama 3 ([arXiv:2407.21783](https://arxiv.org/abs/2407.21783)) §3.2.1 "Scaling Laws": their two-stage method that predicts downstream accuracy, not just loss (45 min).
- **Why Kaplan and Chinchilla disagree:** Pearce and Song ([arXiv:2406.12907](https://arxiv.org/abs/2406.12907)) and Porian et al. ([arXiv:2406.19146](https://arxiv.org/abs/2406.19146)); reproduce Pearce and Song's argument with your sweep by refitting with non-embedding parameters (2 h).
- **Approach 3 done right:** Czech et al. ([arXiv:2603.22339](https://arxiv.org/abs/2603.22339)) and their [vpnls](https://github.com/Open-Athena/vpnls) code: variable projection reduces the fit to two nonlinear parameters; refit your build with it (2 h).
- **Muon at scale:** [papers/muon.md](../../papers/muon.md) (W9). Rerun two IsoFLOP budgets with Muon and see whether $N_{opt}$ moves (3 h).
- **Inference-aware sizing:** Sardana et al. ([arXiv:2401.00448](https://arxiv.org/abs/2401.00448)); compute how far past Chinchilla-optimal you'd train your holdout model if it served 10× its training tokens (1 h).
- **Build extensions:** a fourth sweep budget ($10^{15}$) and a second held-out run at $3\times10^{15}$; a $d = 384$ ladder to see which rungs' gains grow with scale.

## 🗓 Day by day

- **Mon (4.5 h):** Lecture 9 (1.3 h); notes §1–2 with the code blocks (0.7 h); Chinchilla guide and paper (1 h); Exercises 1–3 (1 h); build: read BUILD.md and check your Week 8 token arrays (`weeks/w08/build/out/ts_*.npy`) (0.5 h).
- **Tue (4.5 h):** Lecture 3 (1.5 h); the 🏢 time-box or its free alternative (0.5 h); A3 `chinchilla_isoflops` (2 h); notes §3–5 (0.5 h).
- **Wed (4.5 h):** Lecture 4 (1.4 h); notes §6–8 (0.3 h); DeepSeek-V3 and RoFormer guides (1.25 h); skim cards (0.25 h); Exercises 4–5 (1 h); build: copy your A1 modules into `starter.py` (0.3 h).
- **Thu (4.5 h):** Exercises 6–7 (0.8 h); build Part A: RMSNorm, RoPE, SwiGLU, QK-norm, GQA and MoE in `starter.py`, smoke test, start the ladder (3.7 h).
- **Fri (4.5 h):** Lecture 11 (1.3 h); Exercises 8–10 (0.8 h); both debug drills (0.4 h); build Part B: FLOP count and fits, start the sweep (2 h).
- **Sat (9 h):** Build: analyze the ladder, noise and expert load (2 h); when the sweep finishes, fit, write `prediction.json`, start the held-out run (2 h); plots and write-up draft (3 h); code reading (2 h).
- **Sun (8.5 h):** Build: `evaluate.py`, fix anything that fails, compare your parabola fit with your A3 answer, final write-up (6.5 h); 🎤 interview drills, system design and the gate questions without notes (2 h).

## ✅ Gate (all required before Week 12)

- [ ] `python check.py weeks/w11` shows ✅
- [ ] CS336 A3 `chinchilla_isoflops`: both plots and your $10^{23}$/$10^{24}$ predictions in your journal (no public tests exist; see above)
- [ ] `python weeks/w11/build/evaluate.py` prints PASS, logged in your journal with the write-up
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Derive $C\approx 6ND$, and say when the attention term matters.
  2. Derive Chinchilla's eq. 4 and the ratio of the two loss penalties at the optimum.
  3. Why did Kaplan et al. find $N_{opt}\propto C^{0.73}$?
  4. Compute the KV cache of Llama 3 8B at 8K context in bf16, with and without GQA.
  5. Why does MLA need a separate RoPE key?
  6. What does DeepSeek-V3's routing bias change, and what doesn't it change?

## 🆘 Stuck?

- **The IsoFLOP fit raises "not convex" or "outside the sampled sizes":** your grid doesn't bracket the minimum. Add a size on the side where the loss is still falling.
- **Cached decoding disagrees with the full forward:** check the RoPE positions of the new tokens (`debug_kv_rope.py`) and the causal-mask offset in `gqa_attention`.
- **MoE loss no better than dense, or `max_expert_load` above 1.5:** check the gates sum to 1 over the chosen experts, that the bias moves in the right direction, and that you combine with `index_add_`.
- **Held-out loss far from the prediction:** recount FLOPs (`evaluate.py` recomputes them), check every run's schedule decays over its own steps, and compare the Approach 2 and Approach 3 numbers in `prediction.json`.
- **MPS is slow or errors:** run with `--device cpu` for a smoke test; close other GPU apps; the sweep is resumable (finished runs are skipped).
- **Out of memory:** the 10K-vocabulary logits of a full 64 × 256 batch are 655 MB in float32, and the backward pass keeps several such tensors (unsplit, the reference process passed 3 GB). The default `--micro-batch 16` peaked at 1.4 GB on CPU; pass `--micro-batch 8` if that is still too much (the gradient is the same, accumulated over more passes).
