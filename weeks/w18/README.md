# Week 18 · Diffusion and flow matching

> **Phase 5: Beyond text** · ~40 h · [← Week 17](../w17/README.md) · [Week 19 →](../w19/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w18`

> 💡 **Big idea:** To generate an image, start from pure noise and follow a learned velocity field for one unit of time. You train that field without ever running it: pick a noise sample, a data sample and a time, mix them, and regress the network on the direction from one to the other. Least squares averages those directions into the field that carries the whole noise cloud onto the data, like a traffic map fitted from individual commuters' straight-line trips.

🎯 **By Sunday you can:**
1. Derive DDPM's forward marginal $q(x_t\mid x_0)$ and posterior $q(x_{t-1}\mid x_t, x_0)$ from Bayes' rule, and pass their tests (`pytest weeks/w18 -k "ddpm_schedule or q_sample or q_posterior"`).
2. Convert a network's output between noise, clean-data, velocity and score predictions for any Gaussian path, and explain why a noise predictor is a score model.
3. Prove that the conditional flow-matching loss has the same gradient as the flow-matching loss, and compute the exact marginal velocity of a finite dataset (Exercise 9).
4. Sample with Euler, Heun, RK4 and an SDE that keeps the same marginals, and predict how sample spread and FID change with NFE.
5. Reproduce a published CIFAR-10 result with your own sampler: **FID-50k ≤ 4.8** on the TorchCFM I-CFM checkpoint with 100 Euler steps (the paper reports 4.461).

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (MIT 6.S184 L1–L4 6.25 h, CS231n L14 1.25 h, 🏢 time-box or MIT L5 1.5 h) | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build (MIT labs 6 h, CS231n A3 Q3 2.5 h, build 6.5 h) | 15 |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [MIT 6.S184 *Generative AI with Stochastic Differential Equations* (IAP 2026), Lecture 1](https://www.youtube.com/watch?v=9eJQQVrUUoI) 🆓 ([playlist](https://www.youtube.com/playlist?list=PL57nT7tSGAAXwjhDYcxEycx5W7YoSrZyt), 1 h 18 min) | *Flow and Diffusion Models*: generation as transporting a distribution, vector fields, ODEs, SDEs and their simulation | 1.5 h |
| ⭐ | [MIT 6.S184 Lecture 2](https://www.youtube.com/watch?v=PNkMKWW8Khw) 🆓 (1 h 23 min) | *Flow Matching*: conditional and marginal probability paths, the marginalization trick, the CFM loss. The core of the week: pause and derive | 1.75 h |
| ⭐ | [MIT 6.S184 Lecture 3A](https://www.youtube.com/watch?v=ngC3QnYSVNM) and [Lecture 3B](https://www.youtube.com/watch?v=8oWZ1bHwyRI) 🆓 (45 + 39 min) | *Score Functions* (score matching, the SDE extension trick, how DDPM fits) and *Classifier-free Guidance* | 1.5 h |
| | [MIT 6.S184 Lecture 4](https://www.youtube.com/watch?v=g0MB1CCBmsI) 🆓 (1 h 20 min) | *Latent Spaces, Neural networks*: the architectures (U-Nets, DiTs) and autoencoders behind latent diffusion; read with chapter 6 of the MIT notes | 1.5 h |
| | [CS231n Spring 2025, Lecture 14, *Generative Models 2*](https://www.youtube.com/watch?v=Edr4uZFh4EE) 🆓 ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16), 1 h 12 min) | Diffusion models from the vision side, the lecture that pairs with CS231n A3 Q3 | 1.25 h |
| | 🏢 time-box: two internal talks (see [🏢 Internal](#-internal)), **or** free alternative: [MIT 6.S184 Lecture 5, *Discrete Diffusion Models*](https://www.youtube.com/watch?v=d0kmyEJN2hI) 🆓 (1 h 21 min) | One or the other: DiT explained and FLUX on Trainium, or diffusion for discrete data (text) | 1.5 h |
| 🔥 | [CS231n Spring 2025, Lecture 13, *Generative Models 1*](https://www.youtube.com/watch?v=zbHXQRUNlH0) 🆓 (1 h 12 min) | VAEs, GANs and autoregressive models, if you want the history before diffusion | (1.25 h) |

Total: 9 h.

## 🎓 University assignment

**MIT 6.S184 Labs 1–3 (IAP 2026), 6 h**, plus **CS231n Assignment 3, Q3 *Denoising Diffusion Probabilistic Models* (Spring 2026), 2.5 h.** [MIT course page](https://diffusion.csail.mit.edu/2026/index.html) · [Labs repo (MIT license), pinned](https://github.com/eje24/iap-diffusion-labs/tree/0a9f2e35fae086510d9d507f024abdcf4511ec74) · [CS231n A3 handout](https://cs231n.github.io/assignments2026/assignment3/)

```bash
git clone --branch 2026 https://github.com/eje24/iap-diffusion-labs ~/ml-assignments/mit6s184-labs
cd ~/ml-assignments/mit6s184-labs && git checkout 0a9f2e35fae086510d9d507f024abdcf4511ec74
# Labs 1-2 run on a laptop CPU: pip install torch numpy matplotlib seaborn scikit-learn tqdm celluloid
# Lab 3 needs a GPU: upload labs/lab_three.ipynb to Colab (Runtime > Change runtime type > T4)
jupyter notebook labs/lab_one.ipynb        # gate: every lab runs top to bottom and its plots look as described
```

The labs are the MIT class's own problem sets. MIT students submit them as PDFs through Gradescope, which is closed to outsiders, so the plots the notebooks ask for are your grader. The notebooks have no grading asserts: the only checks are the boundary conditions that the `Alpha` and `Beta` classes test when you build your schedules (α₀ = β₁ = 0, α₁ = β₀ = 1; Lab 2 Problem 2.1, reused in Lab 3) and a few argument checks. The repo also contains `solutions/`: don't open it until you have a working answer, and don't publish yours.

- **Lab 1, *Simulating ODEs and SDEs* (1 h):** Question 1.1 (Euler and Euler–Maruyama simulators), 2.1 (Brownian motion), 2.2 (Ornstein–Uhlenbeck), 3.1 (Langevin dynamics) and 3.2 (OU as Langevin). There are no asserts: check that your OU trajectories settle to the stationary Gaussian the notebook describes.
- **Lab 2, *Flow Matching and Score Matching* (2.5 h):** Problems 2.1–2.4 (α_t and β_t, the Gaussian conditional path, its vector field and score), 3.1 (flow matching), 3.2 (score matching), 3.3 (the marginal score from the marginal flow, the same identity as notes §5) and 4.1–4.3 (linear paths between arbitrary distributions). The training cells run 1,000 to 20,000 steps on 2-D toys; on CPU they take minutes.
- **Lab 3, *A Conditional Generative Model for Images* (2.5 h), Parts 2–3:** classifier-free guidance on MNIST (Questions 2.2, 2.3 and sanity check 2.4), then a Diffusion Transformer (3.1 Fourier time encoder, 3.2 patchifier, 3.3 the DiT, 3.4 depatchifier, 3.5 assembling it) and its training run. Parts 4–5 (a VAE and latent diffusion) are 🔥.

**CS231n A3 Q3** is the assignment folder you set up in Week 7 (`cs231n/assignments/assignment3/` on Drive). Open `DDPM.ipynb` in Colab with a GPU. You implement the forward process `q_sample` and the conversions `predict_start_from_noise` and `predict_noise_from_start` in `cs231n/gaussian_diffusion.py`, the U-Net in `cs231n/unet.py`, the loss `p_losses`, the reverse step `p_sample` and `cfg_forward` for classifier-free guidance, on 32 × 32 emoji conditioned on CLIP text embeddings. Training takes more than 12 h on a T4, so the notebook samples from a provided pretrained checkpoint. The notebook installs OpenAI's CLIP with `pip install git+https://github.com/openai/CLIP.git`. Gate: every `rel_error` check prints a value under the threshold stated above it, and the guided samples match their prompts. CS231n's honor code forbids using generative AI to substantially complete the assignment and publishing solutions: write it yourself and keep it private. Q2 (self-supervised learning) and Q4 (CLIP and DINO) are Week 19.

Exercises 2–3 below test the same equations as `q_sample` and `p_sample` from a different angle (Bayes' rule, per-example times, the posterior at t = 1), so do them first and the notebook goes quickly.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, with every code block run | 2 h |
| ⭐ | [DDPM](https://arxiv.org/abs/2006.11239) with [the guide](../../papers/ddpm.md) | the guide's reading map: §2, §3.2, §3.4, §4.1–4.2 | 1.25 h |
| ⭐ | [Flow Matching](https://arxiv.org/abs/2210.02747) with [the guide](../../papers/flow-matching.md) | §2–§4.1, §6, App. A (Theorem 2) | 1.25 h |
| | [MIT 6.S184 lecture notes](https://diffusion.csail.mit.edu/2026/docs/lecture_notes.pdf) (Holderrieth and Erives, also [arXiv:2506.02070](https://arxiv.org/abs/2506.02070)) | §3.1–3.3 *Flow Matching*, §4.2 *Sampling with SDEs* (the SDE extension trick, Theorem 17), §5.2 *Classifier-Free Guidance*, §6.3 *Case Study: Stable Diffusion 3 and Meta Movie Gen* | 1 h |
| | The two skim cards below | DiT, Latent Diffusion | 0.5 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Denoising Diffusion Probabilistic Models (Ho, Jain and Abbeel, 2020) | deep | [papers/ddpm.md](../../papers/ddpm.md) | `exercises.py` #2, #3 |
| Flow Matching for Generative Modeling (Lipman et al., 2022) | deep | [papers/flow-matching.md](../../papers/flow-matching.md) | `exercises.py` #5, #9 |
| Scalable Diffusion Models with Transformers (Peebles and Xie, 2022) | skim | card below | |
| High-Resolution Image Synthesis with Latent Diffusion Models (Rombach et al., 2021) | skim | card below | |

**Skim card: Scalable Diffusion Models with Transformers (DiT, 2022).** **What:** replace the diffusion U-Net with a plain Vision Transformer over patches of a latent-diffusion latent (§3.2), with the time and class injected by adaptive layer norm whose residual gates start at zero ("adaLN-Zero", so each block starts as the identity). **Why:** transformers scale predictably, and the paper shows that FID tracks forward-pass Gflops across model size and patch size (Fig. 8). **Key result:** DiT-XL/2 reaches FID-50K 2.27 on class-conditional ImageNet 256×256 (§5.1), and 3.04 at 512×512. **Look at** Fig. 5, which compares in-context tokens, cross-attention, adaLN and adaLN-Zero, and Fig. 10, where more sampling steps can't make up for a smaller model. [arXiv:2212.09748](https://arxiv.org/abs/2212.09748)
- Q1: Why does initializing the residual gates to zero help a deep diffusion transformer train?
- Q2: Halving the patch size from 4 to 2 changes the parameter count very little. Why does it raise Gflops about four times, and what does Fig. 8 say that buys?

**Skim card: High-Resolution Image Synthesis with Latent Diffusion Models (LDM, 2021).** **What:** train an autoencoder once (§3.1), then run diffusion in its latent space (§3.2, eq. 2) and condition it with cross-attention on text or other inputs (§3.3, eq. 3). **Why:** most of an image's bits are imperceptible detail (the DDPM rate–distortion result), so spend the expensive model on the semantic part. **Key result:** downsampling factors f = 4 to 16 balance cost and quality, with an FID gap of 38 between pixel-space diffusion (LDM-1) and LDM-8 after 2M training steps on ImageNet (§4.1); a 1.45B-parameter text-to-image model trained on LAION-400M (§4.3) was the precursor of Stable Diffusion. **Look at** eq. (2) next to DDPM's eq. (14): the same loss on $z = \mathcal E(x)$. [arXiv:2112.10752](https://arxiv.org/abs/2112.10752)
- Q1: Why does too little compression (f = 1, 2) train slowly and too much (f = 32) cap quality?
- Q2: Where does the text enter the U-Net, and why cross-attention rather than adding a vector to the time embedding?

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [*British Science Time Prarit on Scalable Diffusion Models with Transformers*, on Broadcast](https://broadcast.amazon.com/videos/1157425) 🏢 | A walkthrough of the DiT paper; watch it with the DiT skim card below. No length is shown; about 40 min by its transcript | 0.75 h, in the 📺 time-box |
| [*AIM123: Diffusion Transformers on Trainium and Inferentia*, on Broadcast](https://broadcast.amazon.com/videos/1519787) 🏢 | An Annapurna Labs solutions architect on running diffusion transformers (FLUX) on AWS accelerators with the Neuron SDK: what has to change in the model and the sampler. No length is shown; about 50 min by its transcript | 0.75 h, in the 📺 time-box |
| [*PoA Talk: Generative AI Using Diffusion Models: Why so much excitement?*, on Broadcast](https://broadcast.amazon.com/videos/824040) 🏢 | A university researcher's view of diffusion through stochastic calculus and control; pairs with the [DDPM guide](../../papers/ddpm.md). About 50 min by its transcript | 🔥 |
| [*Weekly Research Reading Group* on RL for diffusion and flow models, on Broadcast](https://broadcast.amazon.com/videos/1864245) 🏢 | The recording's title credits Kanazawa, Yi and Aittala; a researcher who works with them presents two projects on reinforcement-learning fine-tuning of flow and diffusion models (robot policies and text-to-image). Pairs with the [flow-matching guide](../../papers/flow-matching.md). About 55 min by its transcript | 🔥 |
| [*Amazon Nova Canvas and Reel 101 Workshop*, on Broadcast](https://broadcast.amazon.com/videos/1461468) 🏢 | How to use Amazon's image and video generation models, from the user's side. About 30 min of talk before the hands-on part | 🔥 |
| [*Image and Video Generation with Large Language Model for Amazon AGI*, on Broadcast](https://broadcast.amazon.com/videos/1321979) 🏢 | A short talk from an AGI pretraining team on pairing a language model with a diffusion decoder for images and video. About 13 min | 🔥 |

MLU's [course catalog](https://portal.mlu.aws.dev/course-catalog/) has no diffusion or flow-matching course as of 2026-12-08. The free alternative to the time-box is MIT Lecture 5 (📺 above).

## 🔍 Code reading

**[huggingface/diffusers `src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py`](https://github.com/huggingface/diffusers/blob/423ab90580b2847998591669b8326f47b6d14d8b/src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py)** (v0.43.0, 662 lines): the sampler that runs SD3, FLUX and most 2026 flow-matching pipelines in diffusers. It is your Exercise 6 Euler step plus the production details: a reversed time convention, timestep shifting, a stochastic variant and precision handling. Read `__init__` (line 92), `scale_noise` (line 188), `set_timesteps` (line 283) and `step` (line 432). Answer before checking [notes.md](notes.md#code-reading-answers):
1. `scale_noise` (line 234) builds the noisy sample. What is diffusers' σ in terms of Lipman's t, and what quantity is the model trained to output?
2. In `step`, why is `dt = sigma_next - sigma` (line 513) negative, and why is `sample + dt * model_output` (line 520) the same update as your `velocity_step` with Euler?
3. Lines 133 and 357 apply `shift * sigmas / (1 + (shift - 1) * sigmas)`. What does a shift above 1 do to the steps, what does it do to the signal-to-noise ratio, and how does `_time_shift_exponential` (line 655) relate to it?
4. What does the `stochastic_sampling` branch (lines 515–518) do, and why does it give blurrier samples than the ODE with a regular (undistilled) flow model?
5. Why does `step` upcast to float32 (line 493) and cast back (line 526), and why does `set_timesteps` append a terminal σ of 0 (line 386)?

## 🧪 Exercises

Run: `pytest weeks/w18 -q` (61 tests, under 10 s) · `python check.py weeks/w18` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `ddpm_schedule` | `exercises.py` | Linear β, $\bar\alpha_t$, posterior variance $\tilde\beta_t$ (DDPM §2, §4) |
| 2 | `q_sample` | `exercises.py` | Jump to step t in closed form, one t per example (DDPM eq. 4) |
| 3 | `q_posterior` | `exercises.py` | $q(x_{t-1}\mid x_t, x_0)$ (DDPM eqs. 6–7), tested against Bayes' rule |
| 4 | `convert_prediction` | `exercises.py` | Noise, clean data, velocity, score for any Gaussian path (notes §3) |
| 5 | `cfm_path` | `exercises.py` | The OT conditional path and target (Lipman eqs. 20–23), checked with autograd |
| 6 | `ode_solve` | `exercises.py` | Euler, midpoint, Heun, RK4: NFE and convergence order |
| 7 | `sde_sample` | `exercises.py` | Euler–Maruyama with the SDE extension trick (MIT notes, Theorem 17) |
| 8 | `minibatch_ot_pairs` | `exercises.py` | Exact minibatch OT pairing (OT-CFM, Tong et al. 2023) |
| 9 | `marginal_velocity` | `exercises.py` | The exact marginal field of a dataset (Lipman eq. 8), stable near t = 1: hard |
| 10 | `frechet_distance` | `exercises.py` | FID's Fréchet distance with symmetric square roots (Heusel et al. 2017) |
| D1 | 🐛 A DDPM sampler with a perfect noise predictor returns samples with the right mean and almost no spread | `debug_ddpm_sampler.py` | find and fix the silent bug |
| D2 | 🐛 A flow-matching run whose loss looks fine, even slightly low, but whose samples miss the two modes | `debug_cfm_batch.py` | find and fix the silent bug |

## 🛠 Build: flow matching on CIFAR-10, from a published checkpoint to your own model

Part A loads the released TorchCFM I-CFM checkpoint and samples 50,000 CIFAR-10 images with **your** Euler step and pixel conversion, then scores them with the paper's FID protocol (clean-fid, legacy TensorFlow Inception, CIFAR-10 training statistics). Part B trains the starter's 6.1M-parameter U-Net with your flow-matching loss and measures FID-10k against the number of steps, the solver and EMA, next to the big model. **Target:** Part A FID-50k ≤ 4.8 with Euler, 100 steps (Tong et al. 2023 report 4.461), measured by `python weeks/w18/build/evaluate.py --samples repro.npz --reproduce`; Part B is graded on the experiment log, with no pass/fail. **Compute:** a free Colab or Kaggle T4; a few GPU hours for Part A sampling and one or two for Part B training (estimates from FLOP counts: time the first chunk). Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (25 min):** the exact marginal velocity of a dataset, stable at t = 1 − 1e-6. Delete your `marginal_velocity`, rewrite it from a blank function, then run `pytest weeks/w18 -k marginal_velocity`.
- **Timed coding (20 min):** the DDPM posterior. Rewrite `q_posterior` from a blank function and run `pytest weeks/w18 -k q_posterior`. Then derive $\tilde\beta_t$ out loud by completing the square, in under 5 minutes.
- **System design (45 min):** design a service that generates 1024 × 1024 lifestyle images of catalog products from a text prompt and the product's photo: 1M images a day, p95 latency under 5 s, brand-safe. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Model answer: [notes.md](notes.md#system-design-outline). Spend the last 30 minutes grading yourself against it.

## 🆕 State of the art (December 2026)

- **FLUX.3 Image Klein in diffusers**: Black Forest Labs' image model shipped with both a base and a step-distilled checkpoint, so the same weights family serves full-quality and few-step sampling (the trade-off of your build's NFE sweep). Source: [diffusers v0.42.0 release notes](https://github.com/huggingface/diffusers/releases/tag/v0.42.0) (verified 2026-12-08)
- **MiniMax-H3**: one transformer denoises a single packed sequence of text, conditioning media, video and audio latents; the follow-up MiniMax-H3-Image uses a fixed six-step schedule with distilled guidance. Sources: [diffusers v0.40.0](https://github.com/huggingface/diffusers/releases/tag/v0.40.0) and [v0.43.0](https://github.com/huggingface/diffusers/releases/tag/v0.43.0) release notes (verified 2026-12-08)
- **Stable Audio 3**: a rectified-flow DiT that generates 44.1 kHz audio, the same recipe as this week applied to sound. Source: [diffusers v0.40.0 release notes](https://github.com/huggingface/diffusers/releases/tag/v0.40.0) (verified 2026-12-08)
- **Pixel-space diffusion is back**: Ning et al. study what makes diffusion transformers work directly on pixels, with no autoencoder, and report better ImageNet 256 and 512 results than the JiT baseline; a July survey maps the area. Sources: [arXiv:2611.34093](https://arxiv.org/abs/2611.34093), [arXiv:2607.17585](https://arxiv.org/abs/2607.17585) (verified 2026-12-08)
- **One-step generation, simplified**: Park et al. argue that one-step generators can be trained without the elaborate distillation pipelines used so far. Source: [arXiv:2610.20331](https://arxiv.org/abs/2610.20331) (verified 2026-12-08)
- **Diffusion language models**: Kuleshov et al. lay out how to build a modern discrete diffusion language model, the text-side counterpart of this week (MIT Lecture 5). Source: [arXiv:2610.33391](https://arxiv.org/abs/2610.33391) (verified 2026-12-08)

## 🔥 Stretch

- MIT Lab 3 Parts 4–5: train a VAE on MNIST, then a latent diffusion model in its latent space.
- The build's stretch goals: OT-CFM pairing in training, logit-normal times, dopri5, class-conditional guidance, the FID floor of real images.
- Implement the timestep shift of the code reading in your sampler and redo the Part B NFE sweep with shift 1, 2 and 3.
- The four optional 🏢 talks above.

## 🗓 Day by day

- **Mon (4.5 h):** MIT Lecture 1 (1.5) · notes §0–2 (0.5) · DDPM with the guide (1.25) · Exercises 1–3 (1) · LDM skim card (0.25)
- **Tue (4.5 h):** MIT Lecture 2 (1.75) · notes §3–4 (0.5) · Flow Matching with the guide (1.25) · Exercises 4–5 (1)
- **Wed (4.5 h):** MIT Lectures 3A and 3B (1.5) · MIT Lab 1 (1) · MIT Lab 2, Parts 1–2 (1.25) · notes §5–6 (0.5) · DiT skim card (0.25)
- **Thu (4.5 h):** MIT Lecture 4 (1.5) · MIT Lab 2, Parts 3–4 (1.25) · MIT notes §3 and §4.2 (0.5) · Build Part A: TODOs, set up Colab, start sampling (1.25)
- **Fri (4.5 h):** CS231n Lecture 14 (1.25) · Exercises 6–7 (1.5) · MIT notes §5.2 and §6.3 (0.5) · notes §7–9 (0.5) · Build Part B: start training (0.75)
- **Sat (9 h):** CS231n A3 Q3 (2.5) · MIT Lab 3 Parts 2–3 (2.5) · Exercises 8–10 (1.5) · debug drills (1) · Build: Part A evaluation, Part B sampling runs (1.5)
- **Sun (8.5 h):** 🏢 time-box or MIT Lecture 5 (1.5) · code reading (2) · interview drills and system design (2) · Build: Part B experiments, figure and write-up (3)

## ✅ Gate (all required before Week 19)

- [ ] `python check.py weeks/w18` shows ✅
- [ ] MIT Labs 1–3 (Parts 2–3) run top to bottom: Lab 1's OU trajectories settle to the stationary Gaussian of variance σ²/(2θ), Lab 2's flow- and score-matching samples cover the five-mode Gaussian mixture and the checkerboard, Lab 3's Sanity Check 2.4 puts each guided class on its own mode; CS231n A3 Q3's `rel_error` checks are under their thresholds
- [ ] Build target met (`evaluate.py --reproduce` prints PASS) and the Part B table logged in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Derive $q(x_t\mid x_0)$ for DDPM. What is $\bar\alpha_T$ for the linear schedule, and why does it matter for sampling?
  2. Prove that the conditional flow-matching loss and the flow-matching loss have the same gradient.
  3. A network predicts the velocity on the straight path at time t. Write its estimates of the clean image, the noise and the score.
  4. Why would a flow model that fit eq. (8) perfectly on a finite dataset only reproduce training images? Where does generalization come from?
  5. Why can't you compare an FID-10k with an FID-50k, or an FID against CIFAR-10 train with one against test?
  6. Why does adding $\frac{\sigma_t^2}{2}\nabla\log p_t$ to the drift of a noisy sampler keep the marginals of the ODE?

## 🆘 Stuck?

- **The posterior test fails only at t = 1:** you forgot $\bar\alpha_0 = 1$. Prepend a 1 to the cumulative products, then index with t − 1.
- **`test_sde_sample_keeps_marginals` fails with a standard deviation near 0.36 or 1.03:** you dropped the ½ in $\sigma^2/2$, or the score term entirely (notes §5.1). Near 0.11: the Brownian increment needs $\sqrt h$, not $h$.
- **`marginal_velocity` returns nan near t = 1:** you exponentiated distances before normalizing. Build logits and use `torch.softmax`, which subtracts the maximum.
- **Frechet distance is complex or nan, or `test_frechet_distance_singular_exact_without_sqrtm` fails:** you took `sqrtm` of the non-symmetric product $\Sigma_1\Sigma_2$ (the test refuses `scipy.linalg.sqrtm`), or didn't clip tiny negative eigenvalues. Use $\Sigma_1^{1/2}\Sigma_2\Sigma_1^{1/2}$ with `eigh` and `eigvalsh`.
- **Colab disconnects during Part A:** rerun the same `reproduce` command; finished chunks are skipped.
- **clean-fid fails with a `disp` TypeError:** that is clean-fid's own `frechet_distance` under a new SciPy. `evaluate.py` doesn't call it; make sure you run `evaluate.py`, not `fid.compute_fid`.
- **Your Part A FID is far above 4.8:** check, in order, that the file has 50,000 images from 100 Euler steps, that `to_uint8` clamps before casting, that `velocity_step` evaluates at the left end of the step, and that you loaded the `ema_model` weights. If you used `--fp16`, rerun one chunk in fp32 and compare.
