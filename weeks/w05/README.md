# Week 5 · Training nets well, CNNs

> **Phase 1: Foundations** · ~40 h · [← Week 4](../w04/README.md) · [Week 6 →](../w06/README.md) · 📝 **Exam week: Exam 1 on Sunday**
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w05`

> 💡 **Big idea:** A network that *can* fit the data still has to be *trained* to fit it. The airbench network needs 45 epochs to reach 94% on CIFAR-10 with a plain recipe and under 10 with a careful one: same architecture, better training craft. Convolutions share one small filter across the image. Batch normalization keeps every layer's inputs on a fixed scale, residual connections give gradients a straight road back, and a good optimizer and schedule decide how fast you travel that road. It is like tuning a race car: the engine (the architecture) matters, but the tires, the gearing and the driver's line (normalization, the optimizer, the schedule, augmentation) decide the lap time. This week you build each part, then put them together into a 94% CIFAR-10 model that trains in under 10 epochs.

🎯 **By Sunday you can:**
1. Compute a conv layer's output size and a stack's receptive field by hand, implement `conv2d` (stride, padding, dilation, groups) as im2col plus one matmul, and implement its input gradient as a transposed convolution, both matching PyTorch to 1e-10.
2. Derive the batch-norm backward pass in closed form, fold an inference-mode BN into the conv before it, and find a missing `model.eval()` from its symptom alone.
3. Build ResNet-20 with option-A shortcuts (exactly 269,722 parameters) and explain, with the product of block Jacobians, why residual connections let deep networks train.
4. Implement AdamW and Adam + L2 matching `torch.optim` to 1e-10 in float64, and explain bias correction and why L2 regularization is not weight decay for Adam.
5. Train an airbench-style network on a free T4 to a mean CIFAR-10 test accuracy ≥ 93.90% over 5 seeds, in ≤ 10 epochs and within 1.5× the time of airbench94 on the same GPU, with an ablation log that shows what each trick buys.
6. Pass the checks of CS231n Assignment 2, Q1–Q4, and sit Exam 1 (Weeks 1–5) in 3 hours, closed notes.

## ⏱ Hour budget

This is an assignment-heavy week (the full CS231n A2), so it uses the spec's assignment-heavy budget. The 3-hour exam comes out of the build time.

| Block | Hours |
|---|---|
| 📺 Lectures | 6 |
| 📖 Reading + 📄 papers + 📝 notes (notes §0–9; §10–12 go with the code reading) | 4 |
| 🎓 Assignment + 🛠 Build + 📝 Exam (A2 Q1–Q4 11.25 h, build 7.75 h including Exercises 2, 5 and 9, Exam 1 3 h) | 22 |
| 🧪 Exercises + debug drills (Exercises 1, 3, 4, 6, 7, 8, 10, D1, D2, the gate) | 4 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

**What moved to 🔥 Stretch to fit 40 h:** A2 Q5 (image captioning with vanilla RNNs: you build RNNs in Week 6 anyway) and *Backprop Ninja* exercises 1, 2 and 4 (only exercise 3, the batch-norm backward pass, is in the core path, because A2 Q1 needs it).

## 📺 Watch

The Spring 2026 CS231n lecture videos are for enrolled students only (on Canvas). The Spring 2025 lectures are public on YouTube, and the 2026 schedule gives Lectures 5 and 6 the same titles and topics; the [2026 slides](https://cs231n.stanford.edu/schedule.html) are public too.

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [CS231n Spring 2025, Lecture 5: Image Classification with CNNs](https://www.youtube.com/watch?v=f3g1zGdxptI) 🆓 ([playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16)) | From hand-made image features to learned convolution and pooling layers, and their shapes (68 min) | 1.25 h |
| ⭐ | [CS231n Spring 2025, Lecture 6: CNN Architectures](https://www.youtube.com/watch?v=aVJy4O5TOk8) 🆓 | Batch normalization, transfer learning, AlexNet, VGG, ResNet (71 min) | 1.25 h |
| ⭐ | [Karpathy, *Building makemore Part 3: Activations & Gradients, BatchNorm*](https://www.youtube.com/watch?v=P6sfmUTpUmc) 🆓 | All of it (116 min): activation and gradient statistics, initialization, BN from scratch, the diagnostic plots | 2 h |
| ⭐ | [Karpathy, *Building makemore Part 4: Becoming a Backprop Ninja*](https://www.youtube.com/watch?v=q8SA3rM6ckI&t=5797s) 🆓 | Exercise 3 only, 01:36:37–01:50:02: the batch-norm backward pass by hand. Do it alongside, then A2 Q1's "alternative backward pass" is a transcription. The rest of the video is 🔥 | 0.5 h |
| | [Karpathy, *Building makemore Part 5: Building a WaveNet*](https://www.youtube.com/watch?v=t3YJ5hKiMQ0) 🆓 | All of it (56 min): a hierarchical, convolution-like model, and how `torch.nn` containers and BN behave with 3-D inputs | 1 h |
| | 🏢 Optional swap for CS231n Lecture 6: MLU *Deep Learning 2*, Lecture 2 (see [🏢 Internal](#-internal)). Free alternative: CS231n Lecture 6 above | one or the other | (1.25 h) |

## 🎓 University assignment

**CS231n Assignment 2 (Stanford, Spring 2026), Q1–Q4** this week. [Handout](https://cs231n.github.io/assignments2026/assignment2/) · [Starter code (zip)](https://cs231n.github.io/assignments/2026/assignment2.zip) · [Course site](https://cs231n.stanford.edu/)

```bash
mkdir -p ~/ml-assignments/cs231n-a2 && cd ~/ml-assignments/cs231n-a2
curl -L -O https://cs231n.github.io/assignments/2026/assignment2.zip
unzip assignment2.zip -d assignment2      # the zip is flat: notebooks plus cs231n/
# Upload the assignment2/ folder to Google Drive as My Drive/cs231n/assignments/assignment2/,
# then open each notebook from Drive with Colab. Its first cell mounts Drive (FOLDERNAME is
# already 'cs231n/assignments/assignment2/') and runs cs231n/datasets/get_datasets.sh,
# which downloads CIFAR-10 into your Drive once.
# Gate: every check prints an error in the range its comment states, and
# PyTorch.ipynb Part V reaches >= 70% validation accuracy within 10 epochs.
```

The assignment's "tests" are the checks inside each notebook: relative errors against reference outputs and numerical gradients, each with the range it expects in a comment (for example "between 1e-13 and 1e-8" for the batch-norm backward pass, "around e-8 or less" for the conv layers). Gradescope submission (`collect_submission.ipynb`) is for enrolled students; you grade yourself by those checks.

- **Q3 `ConvolutionalNetworks.ipynb` (4.25 h, Mon, Wed, Thu).** Naive conv and max-pool forward and backward, the fast layers, a three-layer convnet (sanity-check the loss, gradient check, overfit 100 training images), then spatial batch norm and spatial group norm. Before the fast layers, run the cell with `!python setup.py build_ext --inplace` and restart the runtime, as the notebook says. Exercises 7 and 10 then ask you to go further than the naive loops: vectorize the forward pass and prove the backward pass is a transposed conv.
- **Q1 `BatchNormalization.ipynb` (3 h, Tue–Wed).** BN forward, backward, the simplified "alternative" backward, BN in deep fully connected nets (initialization and batch-size experiments, inline questions 1–2), then layer normalization (inline questions 3–4). Do *Backprop Ninja* exercise 3 first.
- **Q2 `Dropout.ipynb` (1 h, Wed).** Inverted dropout forward and backward, and the regularization experiment.
- **Q4 `PyTorch.ipynb` (3 h, Fri–Sat).** Barebones PyTorch, the Module API, the Sequential API, then Part V: your own CIFAR-10 net with at least 70% validation accuracy within 10 epochs. Use a GPU runtime (Runtime → Change runtime type → T4 GPU). This is a warm-up for the build: try BN, a residual block and a one-cycle schedule here.
- **Q5 (RNN captioning)** is 🔥 Stretch this week.

**Honor code.** The course follows the [Stanford Honor Code](https://communitystandards.stanford.edu/policies-and-guidance/honor-code), and its policy says that using generative AI to substantially complete sections of an assignment violates it. Keep the same standard: write every line yourself, and never publish your solutions, on GitHub or anywhere else.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | §0–9, running every code block (§10–12 go with the code reading on Saturday) | 1.25 h |
| ⭐ | Ioffe and Szegedy 2015, with the [paper guide](../../papers/batchnorm.md) | see 📄 | 0.75 h |
| ⭐ | He et al. 2016, with the [paper guide](../../papers/resnet.md) | see 📄 | 0.75 h |
| ⭐ | Kingma and Ba 2015 and Loshchilov and Hutter 2019, with the [paper guide](../../papers/adam-adamw.md) | see 📄 | 0.75 h |
| | Srivastava et al. 2014, *Dropout* | the skim card below | 0.25 h |
| ⭐ | [Karpathy, *A Recipe for Training Neural Networks*](https://karpathy.github.io/2019/04/25/recipe/) (2019) 🆓 | All of it: the step-by-step process (become one with the data, overfit one batch, then regularize, tune, squeeze) that your build follows | 0.25 h |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Ioffe and Szegedy, *Batch Normalization* (2015) | deep | [papers/batchnorm.md](../../papers/batchnorm.md) | `exercises.py` #4, debug drill D1 |
| He, Zhang, Ren and Sun, *Deep Residual Learning for Image Recognition* (2016) | deep | [papers/resnet.md](../../papers/resnet.md) | `exercises.py` #8 |
| Kingma and Ba, *Adam* (2015); Loshchilov and Hutter, *Decoupled Weight Decay Regularization* (2019) | deep | [papers/adam-adamw.md](../../papers/adam-adamw.md) | `exercises.py` #6 |

**Skim card: Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov, *Dropout: A Simple Way to Prevent Neural Networks from Overfitting* (JMLR 15, 2014).** **What:** during training, drop each unit at random, so the network can't rely on any one unit, and at test time use all units with the weights scaled down. **Why:** it trains an exponential number of thinned networks that share weights and averages them almost for free. **Key result:** on permutation-invariant MNIST (§6.1.1) the test error falls from 1.60% to 1.35% with dropout, 1.25% with ReLUs, 1.06% adding max-norm regularization and 0.95% with a larger net. **Look at:** Fig. 2 (a unit kept with probability $p$ in training; at test time its outgoing weights are multiplied by $p$) and §7.5, Fig. 11 (averaging $k$ sampled networks matches the weight-scaling rule at about $k = 50$). [PDF](https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf)
- Q1: In the paper, $p$ is the probability of *keeping* a unit; in `nn.Dropout(p)` it is the probability of *dropping* one. PyTorch also scales at training time instead of test time. Write both conventions and show they give the same expected activation.
- Q2: Why does BN reduce the need for dropout (BN paper §3.4), and why does dropout placed right before a BN layer make the BN running variance wrong at test time?

## 🏢 Internal

MLU's portal catalog has no current computer-vision or deep-learning course (checked 2026-12-08): *Accelerated Computer Vision*, listed in the original guide, is no longer in it, and its public notebooks repository is archived. The useful internal material is two recordings.

| Resource | What | Time |
|---|---|---|
| [MLU *Deep Learning 2*, Lecture 2, on Broadcast](https://broadcast.amazon.com/videos/610162) 🏢 | A recorded class on modern CNN architectures: AlexNet, VGG, Inception, then batch normalization (where it goes, and the PyTorch layer versus a hand-written one) and ResNet, with notebook demos. The recording is long (over 2 h by its transcript) and has no timestamps, so time-box it: start at the batch-normalization segment, a little past halfway, and watch through ResNet. Optional swap for CS231n Lecture 6; free alternative: CS231n Lecture 6 | 1.25 h time-box, in 📺 if you swap |
| [AGI M* Reading Group, *Nov 6 2025 - Cautious Weight Decay*, on Broadcast](https://broadcast.amazon.com/videos/1744023) 🏢 | A reading-group discussion of Chen et al. 2025, a one-line change to AdamW's decay (decay a coordinate only when the update and the weight have the same sign). Watch it after the [Adam/AdamW guide](../../papers/adam-adamw.md). No length is shown; about 30 min by its transcript | 🔥 0.5 h |

## 🔍 Code reading

**[KellerJordan/cifar10-airbench/legacy/airbench94.py](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/legacy/airbench94.py)** (commit `4c1b6d1`, the version Step 0 of the build times). Read it with notes §10–12 open: it is the 483-line reference your build reimplements, and almost every line encodes a decision from this week. Answer before checking [notes.md](notes.md#code-reading-answers):
1. **Whitening, lines 242–257.** Is `est_patch_covariance` a covariance? With $W = (\Lambda+\epsilon)^{-1/2}V^\top$, what is $\mathbb{E}[zz^\top]$, and what does $\epsilon = 5\cdot 10^{-4}$ do? Why `.flip(0)`, and why concatenate the negated filters? Which line freezes the weights, and what still trains?
2. **`BatchNorm`, lines 171–177.** Why `momentum=1-momentum`? What weight does a new batch statistic get, and why so much more than PyTorch's default of 0.1? Why is the scale frozen?
3. **`kilostep_scale`, lines 359–361, and the parameter groups, lines 375–379.** For a constant gradient, what does PyTorch's Nesterov SGD step converge to, and does the comment's $1 + 1/(1-\mu)$ match? Show that the BN biases (64× learning rate) and the other weights get the same weight decay per step.
4. **`LookaheadState`, lines 263–271.** Which tensors does it average (BN buffers too?), what do `lerp_` and `copy_` do, how often does it run (line 430), with what decay schedule, and what does the final call with `decay=1.0` do?
5. **Multi-crop TTA, lines 307–334, and the alternating flip, lines 128–147.** What weight does each of the six views get? How do reflect padding and the slices `0:32` and `2:34` make one-pixel shifts? How does the alternating flip guarantee that any two consecutive epochs contain all $2N$ distinct inputs?

## 🧪 Exercises

Run: `pytest weeks/w05 -q` (tests) · `python check.py weeks/w05` (gate). The exercises cover what A2 doesn't: vectorized and grouped convs, the transposed conv, BN folding, ResNet, AdamW, schedules, label smoothing and airbench's tricks. Exercises 2, 5 and 9 are part of the build (the starter imports them), so do them on Saturday.

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `receptive_field` | `exercises.py` | Output sizes, receptive field and jump through a stack of convs and pools (notes §2) |
| 2 | `label_smoothing_cross_entropy` | `exercises.py` | Stable cross-entropy against smoothed targets; gradient $p - q$, minimum $H(q)$ (§9.1). 🛠 build |
| 3 | `warmup_cosine_lr` | `exercises.py` | Linear warmup and cosine decay, step by step (§8) |
| 4 | `fold_batchnorm` | `exercises.py` | Fold an inference BN into the conv or linear layer before it: BN paper Alg. 2 (§5.3) |
| 5 | `crop_flip` | `exercises.py` | Batched random translation with reflect padding and flips, no loop over images (§9.3). 🛠 build |
| 6 | `AdamW` | `exercises.py` | AdamW and Adam + L2 from scratch, matching `torch.optim`: Kingma and Ba, Loshchilov and Hutter (§7) |
| 7 | `conv2d_im2col` | `exercises.py` | Conv as im2col plus one matmul, with stride, padding, dilation and groups (§3) |
| 8 | `BasicBlock`, `ResNetCIFAR` | `exercises.py` | The CIFAR ResNet of He et al. §4.2 with option-A shortcuts, 269,722 parameters (§6) |
| 9 | `patch_whitening_filters` | `exercises.py` | airbench's frozen first layer: whitening filters and their negations (§10). 🛠 build |
| 10 | `conv_transpose2d` | `exercises.py` | The transposed conv, which is the conv's input gradient, with `output_padding` (§4) |
| D1 | 🐛 Validation accuracy changes with the evaluation batch size | `debug_eval_mode.py` | find and fix the silent bug |
| D2 | 🐛 The loss falls, then jumps back up, more than once | `debug_lr_schedule.py` | find and fix the silent bug |

## 🛠 Build: an airbench-style CIFAR-10 speed run on a free T4

Reimplement Keller Jordan's airbench94 (Jordan 2024, [arXiv:2404.00498](https://arxiv.org/abs/2404.00498)) from the paper and your exercises: a whitened, frozen 2 × 2 first layer, three conv groups with BN and GELU, Nesterov SGD with decoupled hyperparameters, label smoothing, Lookahead, multi-crop test-time augmentation and alternating flips. You time airbench's own script first (Step 0), then train yours for 5 seeds and ablate each trick. **Target:** mean test accuracy (with TTA) ≥ 93.90% over ≥ 5 seeds, ≤ 10 epochs per run, and mean time per run ≤ 1.5× airbench94.py's on the same GPU, measured by `python evaluate.py --data /content/data` on Colab (`weeks/w05/build/evaluate.py` in the repo). Why 93.90% and not 94.00% is in the handout. **Compute:** a free Colab T4, $0 (a Mac with MPS can practice with `--accuracy-only`, but can't PASS). Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (25 min):** `conv2d` as im2col with stride, padding, dilation and groups. Delete your `conv2d_im2col`, rewrite it from the blank function, then run `pytest weeks/w05 -k im2col`.
- **Timed coding (20 min):** AdamW and Adam + L2. Same drill with the `AdamW` class: `pytest weeks/w05 -k adam`.
- **Whiteboard (45 min, out loud, no notes):** derive the BN backward pass in closed form and show that it sums to zero over the batch; show on a 1-D example that the conv's input gradient is a transposed conv; derive Adam's bias correction; then explain to an imaginary interviewer how you'd debug "accuracy depends on the batch size" and "the loss keeps jumping back up", with numbers from your D1 and D2 runs. Spend the last 30 min checking yourself against [notes.md](notes.md).
- System design starts in Week 6.

## 🆕 State of the art (December 2026)

- **`torch.optim.functional` in PyTorch 2.15**: a public module of functional optimizers (`adam`, `adamw`, `sgd`, `muon` and others) that run the same code as the optimizer classes while you hold the parameters, gradients and state yourself. It makes the update rule you write in Exercise 6 a first-class API, and gives you a second reference to test against. Source: https://github.com/pytorch/pytorch/releases/tag/v2.15.0 (verified 2026-12-08)
- **Normalization plus weight decay explains loss spikes**: Li, Zhou and Xu show that weight decay keeps shrinking the norm of scale-invariant (normalized) weights until the loss gets sharp and spikes; Amin, Chang and Khanna derive an exact law for how the schedule and the decay set the effective step through the weight norm. This is notes §5.4's "hidden learning-rate schedule", made quantitative. Source: https://arxiv.org/abs/2607.21005 and https://arxiv.org/abs/2609.09116 (verified 2026-12-08)
- **AdamW need not converge**: Su, Chen and Liu show that AdamW's fixed points are the stationary points of a constrained, regularized problem, that some of them are unstable even in one dimension (the iterates oscillate forever), and propose a modification that converges. Source: https://arxiv.org/abs/2611.11526 (verified 2026-12-08)
- **Tune the baseline first**: Xin re-runs "Muon with scaled weight decay beats constant decoupled weight decay" with the learning rate and decay tuned jointly through their product for both methods; about 90% of the reported gain disappears, and the small real advantage grows with model size. The whole study runs on one T4. Your ablation ladder must give every variant the same tuning effort. Source: https://arxiv.org/abs/2611.02529 (verified 2026-12-08)
- **What Muon's orthogonalization actually does, tested on the CIFAR-10 speed run**: Goyal and Ramkumar orthogonalize only the singular values above or below a threshold. Leaving the few largest alone nearly matches Muon, and AdamW differs mainly in how slowly it builds structure, which is why warmup helps AdamW but hurts Muon. Source: https://arxiv.org/abs/2610.10965 (verified 2026-12-08)

## 🔥 Stretch

- **A2 Q5, `RNN_Captioning_pytorch.ipynb`:** vanilla RNNs for image captioning on COCO. Week 6 builds RNN language models, so this is a head start, not a gap.
- **The rest of *Backprop Ninja*** (exercises 1, 2 and 4): backpropagate through the whole MLP by hand, then train it without `loss.backward()`.
- **Beat 94.00% with confidence:** run 25 seeds of your build. The standard error of the mean is then about 0.026%; report a 95% confidence interval and whether it clears 94.00%.
- **airbench94_muon:** add Muon (Week 9) to your build's conv filters, as in the repo's `airbench94_muon.py`, and compare epochs to 94%.
- **Transfer learning (from the original guide):** fine-tune an ImageNet-pretrained ResNet on [Oxford-IIIT Pets](https://www.robots.ox.ac.uk/~vgg/data/pets/) to over 90% accuracy on the 37 breeds, following chapter 5 of [fastbook](https://github.com/fastai/fastbook/blob/master/05_pet_breeds.ipynb), the book behind [fast.ai *Practical Deep Learning*](https://course.fast.ai/); plot the loss curves and the confusion matrix. Keep the demo on your own machine or in Colab; publishing a public app is outside this course.
- **[*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) (Prince, 2023), chapters 9–11** (regularization, convolutional networks, residual networks): a second, textbook account of this week.
- **Watch the Cautious Weight Decay reading group** (🏢 above) and add cautious decay to your Exercise 6 optimizer.

## 🗓 Day by day

- **Mon (4.5 h):** CS231n Lecture 5 (1.25) · notes §0–4 (0.5) · Exercises 1 and 7 (1) · A2 setup, then Q3 naive conv and max-pool forward and backward (1.75)
- **Tue (4.5 h):** makemore Part 3 (2) · notes §5 (0.25) · BN paper with the guide (0.75) · A2 Q1: BN forward, backward, alternative backward (1.5)
- **Wed (4.5 h):** *Backprop Ninja* exercise 3 (0.5) · A2 Q1: deep nets, batch size, layer norm (1.5) · A2 Q2 dropout (1) · A2 Q3 fast layers and sandwich layers (0.75) · Exercise 4 and debug drill D1 (0.5) · dropout skim card (0.25)
- **Thu (4.5 h):** CS231n Lecture 6, or the 🏢 swap (1.25) · notes §6 (0.25) · ResNet paper with the guide (0.75) · Exercise 8 (0.5) · A2 Q3: three-layer convnet, spatial BN, spatial group norm (1.75)
- **Fri (4.5 h):** makemore Part 5 (1) · notes §7–9 (0.25) · Adam and AdamW with the guide (0.75) · Karpathy's *Recipe* (0.25) · Exercises 3, 6 and 10, debug drill D2 (1.5) · A2 Q4 Parts I–IV (0.75)
- **Sat (9 h):** A2 Q4 Part V, the CIFAR-10 challenge (2.25) · code reading of `airbench94.py` with notes §10–12 (2) · Build: Exercises 2, 5 and 9 (1), Step 0 reference timing on a Colab T4 (0.5), the starter's TODOs and a first full run (3.25)
- **Sun (8.5 h):** Build: 5 target runs, the ablation ladder, `evaluate.py` PASS, the write-up (3) · 📝 [Exam 1](../../exams/e1/exam.md), 3 h, closed notes (3) · interview drills (2) · gate: `check.py` and fixes (0.5)

Total: 40 h.

## 📝 Exam 1

[Exam 1](../../exams/e1/exam.md) covers Weeks 1–5. Take it on Sunday in one sitting: 3 hours, closed notes, no AI assistants, a timer running. Grade it with its rubric afterwards, and redo every question you lost points on.

## ✅ Gate (all required before Week 6)

- [ ] `python check.py weeks/w05` shows ✅
- [ ] CS231n A2 Q1–Q4: every relative-error and gradient check prints a value in the range its comment states, and `PyTorch.ipynb` Part V reaches ≥ 70% validation accuracy within 10 epochs
- [ ] `python evaluate.py --data /content/data`, run in `/content/w05` on the Colab T4 as in [BUILD.md](build/BUILD.md), prints `build target: PASS`, and your ablation log and write-up are in your journal
- [ ] Exam 1 taken under exam conditions and graded
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Give the output-size formula of a conv layer and the receptive-field recurrence. Apply both to the ResNet ImageNet stem (7 × 7 conv, stride 2, padding 3, then 3 × 3 max-pool, stride 2, padding 1) on a 224 × 224 image.
  2. Why is the backward pass of a convolution with respect to its input a transposed convolution? What is `output_padding` for?
  3. What does BN compute in training and at inference? What goes wrong if you forget `model.eval()`, and how would you notice? How do you fold BN into the conv before it? Write the closed-form backward pass.
  4. Why do residual connections help a 56-layer network train, and what is an option-A shortcut?
  5. Why does Adam need bias correction, and how do Adam + L2 and AdamW differ?
  6. Which airbench trick saves the most epochs, and why can't the training loss go below 0.867 nats?

## 🆘 Stuck?

- **Colab can't find `cs231n`:** `FOLDERNAME` must match where the folder sits in My Drive, with a trailing slash. Save the notebook often: a disconnected runtime loses everything not on Drive.
- **`ImportError` for `im2col_cython` in A2 Q3:** run the `!python setup.py build_ext --inplace` cell, then restart the runtime (Runtime → Restart session) before importing the fast layers.
- **The BN backward error is around 1e-1 or 1e-2:** you treated $\mu$ and $\sigma^2$ as constants. They depend on every $x_i$; the closed form has the two extra sums for exactly that reason.
- **A conv gradient check passes for $w$ but fails for $x$:** your padding is applied on the forward pass but not removed from $dx$, or the stride offsets in the backward loop are off by one.
- **D1 or D2 looks fine:** run the file and read its printout. D1 prints the accuracy at three evaluation batch sizes; D2 prints how many times the learning rate peaks.
- **`evaluate.py` says "reference on the same GPU model" FAIL:** the `gpu` string in `reference.json` must equal the one in your run files (on Colab, `torch.cuda.get_device_name()` returns `Tesla T4`). Time the reference and your runs in the same session.
- **Your mean is about 93.4%:** test-time augmentation is off (`--tta 2` is the default; check your `infer`) or the model isn't in eval mode. About 92.9%: the whitening layer isn't initialized (check `init_whitening` and that its weights stay frozen).
- **The loss is `nan` on the T4:** BN must stay in fp32 (the starter converts it back), and compute the loss on `logits.float()`.
- **Your time is far above 1.5×:** don't time the warm-up run, don't copy data between CPU and GPU inside the step loop, and make sure `torch.backends.cudnn.benchmark = True` is set (the starter does it).
- **`check.py` is below 100%:** run `pytest weeks/w05 -k <name> -q`. Each assertion message names the likely mistake.
