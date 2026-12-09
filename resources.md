# 📚 Resource Library

Everything the course uses, grouped by type, with the week each item belongs to. It is built from the 32 week manifests (`weeks/<id>/manifest.json`) and deduplicated by URL, plus a few extras kept from the original guide (marked *extra*). **You don't need all of it.** Each week's README tells you exactly what to do and when; [plan.md](plan.md) gives the order.

Label key: 🆓 free · 💲 paid (a free alternative is always given) · 🏢 Amazon-internal (VPN or Midway) · ⭐ top pick · 📓 runnable notebooks or code · *stretch* = beyond the 40 h

> **Book and course access at Amazon:** O'Reilly seats are bought per org (O'Reilly carries Géron, Huyen and Alammar), and Udemy Business is available company-wide. For course or book reimbursement, ask your manager. Every paid book below has a free alternative in the same row or week.

**Contents:** [1. University courses](#s1) · [2. Books](#s2) · [3. Online courses and videos](#s3) · [4. Amazon-internal](#s4) · [5. Notebooks, repos and tools](#s5) · [6. Practice platforms](#s6) · [7. Datasets](#s7) · [8. Papers](#s8) · [9. Compute](#s9)

---

<a id="s1"></a>

## 1. 🎓 University courses and assignments

The graded core of each week. Every assignment is public; the week README says which parts to do, how many hours they take, and how to run the course's own tests. Offerings are the versions the weeks were verified against (December 2026), often pinned to a commit.

| Course | Offering | Assignments (week: what to do) | Weeks | Links |
|---|---|---|---|---|
| **Stanford CS229: Machine Learning** | Summer 2026 (public review notes); public main notes (Ng, Ma); public review notes; main notes (public PDF) | [w01](weeks/w01/README.md): [Linear Algebra Review and Reference: skim sections 1-3, read section 4](https://cs229.stanford.edu/section/cs229-linalg.pdf)<br>[w01](weeks/w01/README.md): [Review of Probability Theory: sections 2.4-2.5, 3.7, 4.2-4.3](https://cs229.stanford.edu/section/cs229-prob.pdf)<br>[w02](weeks/w02/README.md): [Main notes sections 1.3, 2.1, 2.3, 2.4, 3.1-3.2, 4.1-4.2, 9.4](https://cs229.stanford.edu/main_notes.pdf)<br>[w02](weeks/w02/README.md): [Review of Probability Theory: sections 1, 2.1-2.3, 2.6, 3.1-3.6](https://cs229.stanford.edu/section/cs229-prob.pdf)<br>[w03](weeks/w03/README.md): [Main notes: section 6.8 (SMO) and section 8.2 (double descent)](https://cs229.stanford.edu/main_notes.pdf) | [w01](weeks/w01/README.md), [w02](weeks/w02/README.md), [w03](weeks/w03/README.md) | – |
| **MIT 18.065: Matrix Methods in Data Analysis, Signal Processing, and Machine Learning** | see links | Lectures and readings only (see the week) | [w01](weeks/w01/README.md) | [MIT 18.065 Matrix Methods (Strang, Spring 2018), lectures 6, 7 and 9](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/) |
| **MIT 18.05: Introduction to Probability and Statistics** | Spring 2022 (OCW, with the Open Learning Library problem checker) | [w02](weeks/w02/README.md): [PS6 problems 1 and 3; PS7 problem 6; PS8 problem 3; PS10 problem 5](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/pages/problem-sets/) | [w02](weeks/w02/README.md) | – |
| **UW CSE 446/546: Machine Learning** | Autumn 2026 | [w03](weeks/w03/README.md): [Homework 3: A2 (RBF feature map), A3 (kernel ridge regression with leave-one-out CV), B1 (Perceptron as SGD)](https://courses.cs.washington.edu/courses/cse446/26au/assignments/hw3/hw3.pdf)<br>[w03](weeks/w03/README.md): [Homework 4: A6 (Lloyd's algorithm for k-means on MNIST)](https://courses.cs.washington.edu/courses/cse446/26au/assignments/hw4/hw4.pdf) | [w03](weeks/w03/README.md) | [UW CSE 446/546 Autumn 2026 assignments page](https://courses.cs.washington.edu/courses/cse446/26au/assignments/) · [UW CSE 446/546 Homework 3 starter code](https://courses.cs.washington.edu/courses/cse446/26au/assignments/hw3/hw3-A.zip) · [UW CSE 446/546 Homework 4 starter code](https://courses.cs.washington.edu/courses/cse446/26au/assignments/hw4/hw4-A.zip) |
| **Stanford CS231n: Deep Learning for Computer Vision** | Spring 2026; Spring 2025 (public lecture videos) | [w04](weeks/w04/README.md): [Assignment 1, all five questions: kNN, softmax, two-layer net, image features, fully connected nets with SGD+momentum, RMSProp and Adam](https://cs231n.github.io/assignments2026/assignment1/)<br>[w05](weeks/w05/README.md): [A2 Q1 Batch Normalization (with Layer Normalization), Q2 Dropout, Q3 Convolutional Neural Networks (with spatial batch and group normalization), Q4 PyTorch on CIFAR-10. Q5 (RNN captioning) is stretch](https://cs231n.github.io/assignments2026/assignment2/)<br>[w05](weeks/w05/README.md): [Lecture 5: Image Classification with CNNs; Lecture 6: CNN Architectures](https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16)<br>[w07](weeks/w07/README.md): [A3 Q1 Image Captioning with Transformers, including the ViT on CIFAR-10; Q2-Q4 are stretch](https://cs231n.github.io/assignments2026/assignment3/)<br>[w18](weeks/w18/README.md): [A3 Q3 Denoising Diffusion Probabilistic Models (DDPM.ipynb: q_sample, noise/start conversions, U-Net, p_losses, p_sample, classifier-free guidance)](https://cs231n.github.io/assignments2026/assignment3/)<br>[w19](weeks/w19/README.md): [A3 Q2 Self-Supervised Learning for Image Classification (Self_Supervised_Learning.ipynb: SimCLR augmentation and CIFAR10Pair, contrastive loss naive and vectorized, train loop, linear probe with and without pretraining)](https://cs231n.github.io/assignments2026/assignment3/)<br>[w19](weeks/w19/README.md): [A3 Q4 CLIP and Dino (CLIP_DINO.ipynb: get_similarity_no_loop, clip_zero_shot_classifier, CLIPImageRetriever, DINO attention maps, DINOSegmentation)](https://cs231n.github.io/assignments2026/assignment3/) | [w04](weeks/w04/README.md), [w05](weeks/w05/README.md), [w07](weeks/w07/README.md), [w18](weeks/w18/README.md), [w19](weeks/w19/README.md) | [CS231n Assignment 1 (Spring 2026) starter code](https://cs231n.github.io/assignments/2026/assignment1.zip) · [CS231n Spring 2026 schedule and slides](https://cs231n.stanford.edu/schedule.html) · [CS231n Assignment 2 (Spring 2026) starter code](https://cs231n.github.io/assignments/2026/assignment2.zip) · [CS231n Spring 2026 A3 starter code](https://cs231n.github.io/assignments/2026/assignment3.zip) |
| **Stanford CS224n: Natural Language Processing with Deep Learning** | Winter 2026 | [w06](weeks/w06/README.md): [A1 Exploring Word Vectors: Part 1 count-based vectors (Q1.1-1.5) and Part 2 prediction-based vectors (Q2.1-2.9)](https://web.stanford.edu/class/cs224n/assignments_w26/a1.zip)<br>[w06](weeks/w06/README.md): [A2 Word2Vec and Dependency Parsing: Part 1 word2vec gradients (written), Part 2 Adam and dropout (written), Part 3 neural transition-based dependency parser](https://web.stanford.edu/class/cs224n/assignments_w26/a2.zip)<br>[w07](weeks/w07/README.md): [A3 Self-Attention and Transformers: Q1, Q2 (written), Q3a GPT-2 style decoder, Q3b training; Q3c bonus is stretch](https://web.stanford.edu/class/cs224n/assignments_w26/a3.pdf) | [w06](weeks/w06/README.md), [w07](weeks/w07/README.md) | [Stanford CS224n course page](https://web.stanford.edu/class/cs224n/) · [CS224n Winter 2026 Assignment 2 handout](https://web.stanford.edu/class/cs224n/assignments_w26/a2.pdf) · [CS224n Winter 2026 A3 starter code](https://web.stanford.edu/class/cs224n/assignments_w26/a3.zip) · [CS224n Winter 2026 A4: LLM Evals (stretch, needs a Google Cloud project)](https://web.stanford.edu/class/cs224n/assignments_w26/a4.pdf) · [CS224n Winter 2025 A4: Self-Attention, Transformers, and Pretraining (stretch)](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1254/assignments_w25/a4.pdf) · [CS224n Winter 2025 A3: Neural Machine Translation (stretch)](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1254/assignments_w25/a3.pdf) |
| **Stanford CS336: Language Modeling from Scratch** | Spring 2026 (handout v26.0.3, repo commit a158843b20107949f1a8d7df1b05cd33b9166712); Spring 2026 (repo commit ca8bc81a59b70516f7ebb2da4808daade877c736); Spring 2026 (handout v26.0.5); Spring 2026 (handout v26.0.1); Spring 2026 (repo commit c2734a26308710949fe13226960a1e8cece94b7e); Spring 2026 (A5 supplement v26.0.0, commit c2734a26308710949fe13226960a1e8cece94b7e); Spring 2026 (handout v26.0.0, commit c2734a26308710949fe13226960a1e8cece94b7e); Spring 2025; Spring 2026 | [w08](weeks/w08/README.md): [A1 Basics, first half: section 2 (unicode1, unicode2, train_bpe, train_bpe_tinystories, train_bpe_expts_owt, tokenizer, tokenizer_experiments) and section 3 (linear, embedding, rmsnorm, positionwise_feedforward, rope, softmax, scaled_dot_product_attention, multihead_self_attention, transformer_block, transformer_lm, transformer_accounting)](https://github.com/stanford-cs336/assignment1-basics)<br>[w09](weeks/w09/README.md): [A1 Basics, second half: section 4 (cross_entropy, learning_rate_tuning, adamw, adamw_accounting, learning_rate_schedule, gradient_clipping), section 5 (data_loading, checkpointing, training_together), section 6 (decoding), section 7 (experiment_log, learning_rate, generate, layer_norm_ablation, pre_norm_ablation, main_experiment)](https://github.com/stanford-cs336/assignment1-basics)<br>[w10](weeks/w10/README.md): [A2 Systems: section 2 (benchmarking_script, nsys_profile, mixed_precision_accumulation, benchmarking_mixed_precision, memory_profiling a-e), section 3 (gradient_checkpointing), section 4 (pytorch_attention, torch_compile, flash_forward, flash_backward, flash_benchmarking), section 5 (naive_ddp, ddp_overlap_individual_parameters and their benchmarks), section 6 (optimizer_state_sharding and its accounting), sections 8.1-8.2 (alternate_ring_all_reduce, data_parallel_calcs); section 7 FSDP, sections 8.3-8.4 and the section 9 leaderboard are stretch](https://github.com/stanford-cs336/assignment2-systems)<br>[w11](weeks/w11/README.md): [A3 Scaling: problem chinchilla_isoflops (5 points) with the public data/isoflops_curves.json. Problem scaling_laws (50 points) needs the Stanford-only training API, so the week's build replaces it. A3 ships no autograded tests](https://github.com/stanford-cs336/assignment3-scaling)<br>[w12](weeks/w12/README.md): [A4 Data: every problem except train_model (the 8xB200 Modal run), which the build's Track R replaces. Exam 2 (3 h) is taken on Sunday inside this block](https://github.com/stanford-cs336/assignment4-data/tree/0555bea66369872d912652debf10b115ca0688c8)<br>[w13](weeks/w13/README.md): [A5 Supplement (Safety, Instruction Tuning, RLHF): section 3 answer parsing, section 4.1 look_at_sft, section 4.2.1 data_loading](https://github.com/stanford-cs336/assignment5-alignment)<br>[w15](weeks/w15/README.md): [A5 supplement: Safety, Instruction Tuning, and RLHF, section 6.2 Problem look_at_hh (load and inspect Anthropic HH)](https://github.com/stanford-cs336/assignment5-alignment)<br>[w15](weeks/w15/README.md): [A5 supplement, section 6.3 Problem dpo_loss (per-instance DPO loss)](https://github.com/stanford-cs336/assignment5-alignment)<br>[w16](weeks/w16/README.md): [A5 Alignment and Reasoning RL, in full: code and tests (sections 4.2, 5, 6) and all written problems](https://github.com/stanford-cs336/assignment5-alignment)<br>[w16](weeks/w16/README.md): [A5 section 3.4 prompting_baselines and section 4.3 grpo_experiments_standard_on_policy (the build), with a reduced section 5.4 variants study](https://github.com/stanford-cs336/assignment5-alignment)<br>[w22](weeks/w22/README.md): [Lecture 12: Evaluation, with the executable lecture file lecture_12.py (no assignment)](https://github.com/stanford-cs336/spring2025-lectures/blob/b98b08a98d9d47a69bbdcb4e96a58aa48ee4d13b/lecture_12.py)<br>[w23](weeks/w23/README.md): [Lecture 10: Inference, with the executable lecture file lecture_10.py (no assignment)](https://cs336.stanford.edu/lectures/?trace=lecture_10)<br>[h6](weeks/h6/README.md): [A2 Systems section 4.2.3, the optional FlashAttention-2 backward pass in Triton (this week's build), with the section 4.2.2 forward from Week 10](https://github.com/stanford-cs336/assignment2-systems) | [w08](weeks/w08/README.md), [w09](weeks/w09/README.md), [w10](weeks/w10/README.md), [w11](weeks/w11/README.md), [w12](weeks/w12/README.md), [w13](weeks/w13/README.md), [w15](weeks/w15/README.md), [w16](weeks/w16/README.md), [w22](weeks/w22/README.md), [w23](weeks/w23/README.md), [h6](weeks/h6/README.md) | [CS336 Language Modeling from Scratch, course page](https://cs336.stanford.edu/) · [CS336 Assignment 1 (Basics) handout, version 26.0.3](https://github.com/stanford-cs336/assignment1-basics/blob/a158843b20107949f1a8d7df1b05cd33b9166712/cs336_assignment1_basics.pdf) · [CS336 Assignment 1 repository at a158843](https://github.com/stanford-cs336/assignment1-basics/tree/a158843b20107949f1a8d7df1b05cd33b9166712) · [CS336 Lecture 2 trace: gradients_flops, optimizer, train_loop, gradient_accumulation, activation_checkpointing](https://cs336.stanford.edu/lectures/?trace=lecture_02) · [CS336 Lecture 6 executable trace (free alternative to the internal time-box)](https://cs336.stanford.edu/lectures/?trace=lecture_06) · [CS336 Assignment 2 handout (Systems)](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/cs336_assignment2_systems.pdf) · [CS336 Assignment 3 handout (Scaling)](https://github.com/stanford-cs336/assignment3-scaling/blob/main/cs336_assignment3_scaling.pdf) · [CS336 lecture viewer: lecture 14 trace](https://cs336.stanford.edu/lectures/?trace=lecture_14) · [CS336 Assignment 4 handout (Data), v26.0.1](https://github.com/stanford-cs336/assignment4-data/blob/0555bea66369872d912652debf10b115ca0688c8/cs336_assignment4_data.pdf) · [CS336 Spring 2026 A5 Supplement handout (Safety, Instruction Tuning, RLHF)](https://github.com/stanford-cs336/assignment5-alignment/blob/c2734a26308710949fe13226960a1e8cece94b7e/cs336_spring2026_assignment5_supplement_safety_rlhf.pdf) · [CS336 A5 handout (Spring 2026, pinned)](https://github.com/stanford-cs336/assignment5-alignment/blob/c2734a26308710949fe13226960a1e8cece94b7e/cs336_spring2026_assignment5_alignment.pdf) · [Stanford CS336 Spring 2025 lecture playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT%5F) |
| **Berkeley CS285: Deep Reinforcement Learning** | Spring 2026 (repo commit 59e40fc035374fd9b29195a4c3bef02690b515b5) | [w14](weeks/w14/README.md): [HW1 Imitation Learning: section 2 (MSE action-chunking policy, reward >= 0.5) and section 3 (flow-matching policy, reward >= 0.7) on Push-T](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw1.pdf)<br>[w14](weeks/w14/README.md): [HW2 Policy Gradients: Experiment 1 (CartPole, reach 200), Experiment 2 (HalfCheetah with baseline, > 300), Experiment 3 (LunarLander GAE lambda sweep, > 150); Experiment 4 (InvertedPendulum) is stretch](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw2.pdf) | [w14](weeks/w14/README.md) | [CS285 Fall 2023 lecture playlist](https://www.youtube.com/playlist?list=PL_iWQOsE6TfVYGEGiAOMaOzzv41Jfm_Ps) · [CS285 Spring 2026 course page](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/) · [CS285 Spring 2026 homework repo](https://github.com/berkeleydeeprlcourse/homework_spring2026) |
| **MIT 6.5940: TinyML and Efficient AI Computing (EfficientML.ai)** | Fall 2026; Fall 2026 (public lecture videos) | [w23](weeks/w23/README.md): [Lab 4: Quantization (Part A: linear quantization, Q1-4; Part B: AWQ on OPT-1.3B, Q5-6)](https://colab.research.google.com/drive/1r26Togpim59OcHDCD2UInWYQZKz6_wSO)<br>[h8](weeks/h8/README.md): [Lab 2: Pruning (Q1-Q11, Gemma-3-270M-it on WikiText-2, Colab T4)](https://colab.research.google.com/drive/1-HEcO8qxlbOgccAg6TyuDTOqWt1Jx45W)<br>[h8](weeks/h8/README.md): [Lectures 3, 4, 9, 19 and 22](https://hanlab.mit.edu/courses/2026-fall-65940) | [w17](weeks/w17/README.md), [w23](weeks/w23/README.md), [h8](weeks/h8/README.md) | [MIT 6.5940 Fall 2026 lecture playlist](https://www.youtube.com/playlist?list=PLH7PIPKvCm38) · [MIT 6.5940 Fall 2026 Lab 5: LLM deployment on a laptop (stretch)](https://drive.google.com/drive/folders/1ZA9ZpLFHnEXr8sJ-e4lkJyMGvtoQ55A0) |
| **nanochat (Karpathy): public graded alternative** | commit 92d63d4e8bb4df75c3b71618f31ddde2378b2bcd (July 2026, main-branch head on 2026-12-08) | [w17](weeks/w17/README.md): [Set up, run the test suite, the CPU rehearsal (runs/runcpu.sh) and the 8xH100 speedrun (runs/speedrun.sh)](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd) | [w17](weeks/w17/README.md) | – |
| **MIT 6.S184: Generative AI with Stochastic Differential Equations** | IAP 2026 | [w18](weeks/w18/README.md): [Lab 1 Simulating ODEs and SDEs; Lab 2 Flow Matching and Score Matching; Lab 3 Parts 2-3 classifier-free guidance and a Diffusion Transformer on MNIST (Parts 4-5 VAE and latent diffusion are stretch)](https://github.com/eje24/iap-diffusion-labs/tree/0a9f2e35fae086510d9d507f024abdcf4511ec74) | [w18](weeks/w18/README.md) | [MIT 6.S184 IAP 2026 course page](https://diffusion.csail.mit.edu/2026/index.html) |
| **Stanford CS329Z: Engineering AI Agents** | Fall 2026, commit 95f4cb7bfe28a27a7cf5bcb1eccb1aaaf1385eb3; Fall 2026 | [w20](weeks/w20/README.md): [A1 Building an Agent Harness, Part 1: Problems 1-4 (priority, daily_digest, bm25, email_qa)](https://github.com/cs329z/assignment1-harness)<br>[w20](weeks/w20/README.md): [Lectures 2 (context engineering) and 3 (RAG)](https://cs329z.stanford.edu/) | [w20](weeks/w20/README.md) | [CS329Z A1 handout (PDF, pinned commit)](https://github.com/cs329z/assignment1-harness/blob/95f4cb7bfe28a27a7cf5bcb1eccb1aaaf1385eb3/cs329z_assignment1_harness.pdf) |
| **CMU 11-768: AI Agents** | Fall 2026 | [w21](weeks/w21/README.md): [Assignment 1: Build an Agent Harness, Parts 1-2 (Part 3 is stretch)](https://github.com/cmu-agents/assignment-1) | [w21](weeks/w21/README.md) | [CMU 11-768 AI Agents (Fall 2026), course site](https://www.cmu-agents.com/) |
| **Hugging Face Agents Course** | self-paced | [w21](weeks/w21/README.md): [Unit 1 as an optional swap; Unit 4 (GAIA final assignment) is stretch](https://huggingface.co/learn/agents-course/unit1/introduction) | [w21](weeks/w21/README.md) | – |
| **AI Evals (Hamel Husain and Shreya Shankar): recipe-chatbot homework** | commit e08dec083c32e4e300dd87d9439661cf815039c4 (2026-03-24) | [w22](weeks/w22/README.md): [Homework 2: error analysis (open and axial coding, failure-mode taxonomy)](https://github.com/ai-evals-course/recipe-chatbot/blob/e08dec083c32e4e300dd87d9439661cf815039c4/homeworks/hw2/README.md)<br>[w22](weeks/w22/README.md): [Homework 3: LLM-as-judge for dietary adherence (Option 3: labeled traces), TPR/TNR on test, judgy corrected pass rate with interval](https://github.com/ai-evals-course/recipe-chatbot/blob/e08dec083c32e4e300dd87d9439661cf815039c4/homeworks/hw3/README.md) | [w22](weeks/w22/README.md) | [recipe-chatbot (AI Evals course homework repository)](https://github.com/ai-evals-course/recipe-chatbot) |
| **CMU 17-445/645/745: Machine Learning in Production** | Fall 2026 (handout at mlip-cmu/f2026 commit ee632b6f5018e2b3f97b0d8ea82057b27a0b1ef9; starter at aku134/mlip-lab-9 commit 556900e81b6983d53eaee58c878f23baee8c17dc) | [w24](weeks/w24/README.md): [Lab 9: Data, Pipeline & Model Versioning with DVC and MLflow, Tasks 1-4 and Deliverables 1-3](https://github.com/mlip-cmu/f2026/blob/ee632b6f5018e2b3f97b0d8ea82057b27a0b1ef9/labs/lab09.md) | [w24](weeks/w24/README.md) | [CMU MLiP Fall 2026 Lab 8 handout: Prometheus and Grafana (stretch)](https://github.com/mlip-cmu/f2026/blob/ee632b6f5018e2b3f97b0d8ea82057b27a0b1ef9/labs/lab08.md) |
| **Stanford CS149: Parallel Computing** | Fall 2025 (commit 05e602d3445123eab76ae1d0f81c370c34441e13); Fall 2023 (public lecture videos); Fall 2025, commit 43bf47221f471ecd9e947ad26c6c658ecd2a2130 (stretch only); Fall 2025 (repo commit 67a1f8bf24db0f12e8b95aaf13758b512d5e4b7d) | [h1](weeks/h1/README.md): [Assignment 1: Performance Analysis on a Quad-Core CPU, Programs 1-5 (Program 6 needs a Stanford-only dataset)](https://github.com/stanford-cs149/asst1/tree/05e602d3445123eab76ae1d0f81c370c34441e13)<br>[h1](weeks/h1/README.md): [Lectures 2, 3, 7, 10 and 18](https://www.youtube.com/playlist?list=PLoROMvodv4rMp7MTFr4hQsDEcX7Bx6Odp)<br>[h4](weeks/h4/README.md): [Assignment 3 Parts 1-2: SAXPY and exclusive scan / find repeats (stretch)](https://github.com/stanford-cs149/asst3/tree/43bf47221f471ecd9e947ad26c6c658ecd2a2130)<br>[h7](weeks/h7/README.md): [Assignment 4, Programming a Machine Learning Accelerator: Part 1 matrix transpose and Part 2 fused conv + max-pool, correctness on the NKI CPU simulator (performance parts are stretch)](https://github.com/stanford-cs149/asst4-trainium2/tree/67a1f8bf24db0f12e8b95aaf13758b512d5e4b7d) | [h1](weeks/h1/README.md), [h4](weeks/h4/README.md), [h7](weeks/h7/README.md) | – |
| **CMU 10-414/714: Deep Learning Systems** | Fall 2026; public homework repo (commit f12d0b734e3663c8ceb63c4ade615bfd9e9f87af), stretch only | [h2](weeks/h2/README.md): [HW0: Q1 add, Q2 parse_mnist, Q3 softmax_loss, Q4 softmax regression SGD, Q5 two-layer net SGD, Q6 softmax regression in C++ (repo pinned at 64862053)](https://github.com/dlsyscourse/hw0)<br>[h2](weeks/h2/README.md): [HW1: Q1 forward ops, Q2 backward (VJPs), Q3 topological sort, Q4 reverse-mode AD, Q5 softmax loss, Q6 nn_epoch on needle (repo pinned at aef53fc0)](https://github.com/dlsyscourse/hw1)<br>[h3](weeks/h3/README.md): [HW2: Q0 port HW1, Q1 initializers, Q2 nn modules (Linear, ReLU, Sequential, LogSumExp, LogSoftmax, SoftmaxLoss, LayerNorm1d, Flatten, BatchNorm1d, Dropout, Residual), Q3 SGD and Adam, Q4 transforms, MNISTDataset and DataLoader, Q5 MLPResNet and train_mnist (repo pinned at efd456b9)](https://github.com/dlsyscourse/hw2)<br>[h3](weeks/h3/README.md): [HW3 Parts 1-5: NDArray Python ops, then the C++ CPU backend (compact and setitem, element-wise and scalar ops, reductions, naive and tiled matmul) (repo pinned at b8e8825b)](https://github.com/dlsyscourse/hw3)<br>[h3](weeks/h3/README.md): [HW3 Parts 6-9: the CUDA backend (compact and setitem, element-wise and scalar ops, reductions, matmul), on a Colab T4 GPU runtime](https://github.com/dlsyscourse/hw3)<br>[h8](weeks/h8/README.md): [HW4 (stretch)](https://github.com/dlsyscourse/hw4/tree/f12d0b734e3663c8ceb63c4ade615bfd9e9f87af) | [h2](weeks/h2/README.md), [h3](weeks/h3/README.md), [h8](weeks/h8/README.md) | [CMU 10-414/714 Deep Learning Systems, Fall 2026: lectures page](https://dlsyscourse.org/lectures/) · [DLSys assignments page (HW0 and HW1, Fall 2026)](https://dlsyscourse.org/assignments/) · [DLSys HW4 repository (stretch)](https://github.com/dlsyscourse/hw4) |
| **MIT 6.S894: Accelerated Computing** | Fall 2025, lab9 at fd927b3ffcf97554db660b2b0e3440bfb6c66bc8; Fall 2025, lab10 at d278c7e08843dcd9f8ddc41300b7b17ff7be0df7 | [h5](weeks/h5/README.md): [Lab 9 Parts 0, 1 and 5 (TMA load, TMA store, 64-byte swizzle); Parts 2-4 are stretch](https://accelerated-computing.academy/fall25/labs/lab9)<br>[h5](weeks/h5/README.md): [Lab 10 Part 0 (m64n8k16 wgmma, then two 64-byte-swizzled wgmma for K = 32); Part 1 (h100-matmul) is the week's build](https://accelerated-computing.academy/fall25/labs/lab10) | [h5](weeks/h5/README.md) | [MIT 6.S894 Telerun compiler flags](https://accelerated-computing.academy/fall25/labs/telerun-compiler-info) |
| **How to Scale Your Model (Google DeepMind): worked problems** | online book, ch. 2 | [h7](weeks/h7/README.md): [Worked Problems, Questions 1-6, on paper](https://jax-ml.github.io/scaling-book/tpus/#worked-problems) | [h7](weeks/h7/README.md) | – |

Free graded practice that some weeks use as their assignment (Tensor, GPU and Triton Puzzles, LeetGPU, KernelBench) is in [section 6](#s6).

---

<a id="s2"></a>

## 2. 📖 Books

Read the exact chapters and sections named; the week README gives the hours.

| Book (what to read) | Cost | Notes | Weeks |
|---|---|---|---|
| [Mathematics for Machine Learning (Deisenroth, Faisal, Ong), sections 2.3, 2.6, 4.5-4.6, 5.2-5.4, 10.2](https://mml-book.github.io/book/mml-book.pdf) | 🆓 | Linear algebra, calculus, probability | [w01](weeks/w01/README.md), [w02](weeks/w02/README.md) |
| [The Elements of Statistical Learning (Hastie, Tibshirani, Friedman): section 7.10.2](https://hastie.su.domains/ElemStatLearn/) | 🆓 |  | [w03](weeks/w03/README.md) |
| [An Introduction to Statistical Learning, with Applications in Python (ISLP): section 8.2](https://www.statlearning.com/) | 🆓 | ⭐ Intuitive statistics and classical ML; 📓 labs in [ISLP_labs](https://github.com/intro-stat-learning/ISLP_labs) | [w03](weeks/w03/README.md) |
| [Geron, Hands-On Machine Learning, 3rd ed., chapters 6 and 7 (swap for ISLP section 8.2)](https://github.com/ageron/handson-ml3) | 💲 | ⭐ Practical classical ML workflow (O'Reilly); 📓 the notebooks are free | [w03](weeks/w03/README.md) |
| [Understanding Deep Learning (Prince), v5.0.3, chapter 7 sections 7.1-7.5](https://github.com/udlbook/udlbook/releases/download/v5.0.3/UnderstandingDeepLearning_02_09_26_C.pdf) | 🆓 |  | [w04](weeks/w04/README.md) |
| [*Dive into Deep Learning* (Zhang et al.)](https://github.com/d2l-ai/d2l-en) | 🆓 | An alternative reference with runnable code (*extra*) | [w04](weeks/w04/README.md), [w05](weeks/w05/README.md), [w06](weeks/w06/README.md), [w07](weeks/w07/README.md) |
| [Prince, Understanding Deep Learning, chapters 9-11 (stretch)](https://udlbook.github.io/udlbook/) | 🆓 | ⭐ The clearest modern deep-learning textbook; 📓 [UDL notebooks](https://github.com/udlbook/udlbook/tree/main/Notebooks) | [w05](weeks/w05/README.md) |
| [fastbook chapter 5: pet breeds (stretch: transfer learning)](https://github.com/fastai/fastbook/blob/master/05_pet_breeds.ipynb) | 🆓 | The whole book is notebooks: [fastai/fastbook](https://github.com/fastai/fastbook) | [w05](weeks/w05/README.md) |
| [*Build a Large Language Model (From Scratch)* (Raschka), code at [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch) | 💲 | Building a GPT, then fine-tuning it, step by step (the code repo is free) (*extra*) | [w07](weeks/w07/README.md), [w08](weeks/w08/README.md), [w13](weeks/w13/README.md) |
| [HF Ultra-Scale Playbook (Tazi et al., 2025): Data Parallelism, Appendix A0 and A3](https://huggingface.co/spaces/nanotron/ultrascale-playbook) | 🆓 | Multi-GPU training: data, tensor, pipeline parallelism and ZeRO | [w10](weeks/w10/README.md), [h8](weeks/h8/README.md) |
| [Mining of Massive Datasets, chapter 3 (sections 3.3-3.4: MinHash and LSH)](http://www.mmds.org/) | 🆓 |  | [w12](weeks/w12/README.md) |
| [Lambert, RLHF Book, chapter 4: Instruction Fine-Tuning](https://rlhfbook.com/c/04-instruction-tuning) | 🆓 |  | [w13](weeks/w13/README.md) |
| [Sutton and Barto, Reinforcement Learning: An Introduction, 2nd ed. (stretch: 3.5, 12.1, 13.1-13.5)](http://incompleteideas.net/book/the-book-2nd.html) | 🆓 |  | [w14](weeks/w14/README.md) |
| [RLHF book: Reinforcement Learning chapter (stretch)](https://rlhfbook.com/c/06-policy-gradients) | 🆓 |  | [w14](weeks/w14/README.md), [w15](weeks/w15/README.md), [w16](weeks/w16/README.md) |
| [Lambert, RLHF Book (online edition)](https://rlhfbook.com/) | 🆓 | The post-training textbook; chapters are linked one by one below | [w15](weeks/w15/README.md) |
| [RLHF Book ch. 5 Reward Modeling](https://rlhfbook.com/c/05-reward-models) | 🆓 |  | [w15](weeks/w15/README.md) |
| [RLHF Book ch. 8 Direct-Alignment Algorithms](https://rlhfbook.com/c/08-direct-alignment) | 🆓 |  | [w15](weeks/w15/README.md) |
| [RLHF Book ch. 14 Over-Optimization (stretch)](https://rlhfbook.com/c/14-over-optimization) | 🆓 |  | [w15](weeks/w15/README.md) |
| [RLHF Book ch. 15 Regularization (stretch)](https://rlhfbook.com/c/15-regularization) | 🆓 |  | [w15](weeks/w15/README.md) |
| [RLHF Book on arXiv](https://arxiv.org/abs/2504.12501) | 🆓 |  | [w15](weeks/w15/README.md) |
| [RLHF Book ch. 7 Reasoning and Inference-Time Scaling](https://rlhfbook.com/c/07-reasoning) | 🆓 |  | [w16](weeks/w16/README.md) |
| [*ML Engineering Open Book* (Stas Bekman)](https://github.com/stas00/ml-engineering) | 🆓 | Practical reference for large-scale training (*extra*) | [w17](weeks/w17/README.md), [h8](weeks/h8/README.md) |
| [An Introduction to Flow Matching and Diffusion Models (MIT 6.S184 lecture notes, Holderrieth and Erives)](https://diffusion.csail.mit.edu/2026/docs/lecture_notes.pdf) | 🆓 |  | [w18](weeks/w18/README.md) |
| [Chip Huyen, AI Engineering (O'Reilly 2025), ch. 5 and the RAG half of ch. 6](https://github.com/chiphuyen/aie-book) | 💲 | ⭐ Building real LLM products: evals, RAG, agents, inference (O'Reilly) | [w20](weeks/w20/README.md), [w22](weeks/w22/README.md) |
| [Jurafsky and Martin, SLP3 draft (Aug 2026), ch. 11 Information Retrieval and RAG, sections 11.1-11.4](https://web.stanford.edu/~jurafsky/slp3/11.pdf) | 🆓 |  | [w20](weeks/w20/README.md) |
| [*Hands-On Large Language Models* (Alammar & Grootendorst), code at [HandsOnLLM](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models)](https://www.oreilly.com/library/view/hands-on-large-language/9781098150952/) | 💲 | Visual intuition: embeddings, RAG, fine-tuning (the notebooks are free) (*extra*) | [w20](weeks/w20/README.md) |
| [Hugging Face, Evaluation Guidebook](https://huggingface.co/spaces/OpenEvals/evaluation-guidebook) | 🆓 |  | [w22](weeks/w22/README.md) |
| [Kastner, Machine Learning in Production, ch. 16: Data Quality](https://mlip-cmu.github.io/book/16-data-quality.html) | 🆓 |  | [w24](weeks/w24/README.md) |
| [Kastner, Machine Learning in Production, ch. 19: Testing and Experimenting in Production](https://mlip-cmu.github.io/book/19-testing-and-experimenting-in-production.html) | 🆓 |  | [w24](weeks/w24/README.md) |
| [Kastner, Machine Learning in Production, ch. 22: Technical Debt](https://mlip-cmu.github.io/book/22-technical-debt.html) | 🆓 |  | [w24](weeks/w24/README.md) |
| [Kastner, Machine Learning in Production, ch. 24: Versioning, Provenance, and Reproducibility](https://mlip-cmu.github.io/book/24-versioning-provenance-and-reproducibility.html) | 🆓 |  | [w24](weeks/w24/README.md) |
| [How to Scale Your Model, ch. 1: All About Rooflines](https://jax-ml.github.io/scaling-book/roofline/) | 🆓 |  | [h1](weeks/h1/README.md) |
| [How to Scale Your Model, ch. 12: How to Think About GPUs (What Is a GPU? and Quiz 1)](https://jax-ml.github.io/scaling-book/gpus/) | 🆓 |  | [h1](weeks/h1/README.md), [h8](weeks/h8/README.md) |
| *Computer Architecture: A Quantitative Approach*, 6th ed. (Hennessy & Patterson) | 💲 | Chip design principles; ch. 7 covers AI accelerators (*extra*) | [h1](weeks/h1/README.md), [h7](weeks/h7/README.md) |
| [Blondel and Roulet, The Elements of Differentiable Programming (sections 8.1, 9.1, 9.2, 11.3)](https://arxiv.org/abs/2403.14606) | 🆓 |  | [h2](weeks/h2/README.md) |
| [NVIDIA CUDA C++ Best Practices Guide, 10.2.1 Coalesced Access to Global Memory](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory) | 🆓 |  | [h3](weeks/h3/README.md) |
| [Programming Massively Parallel Processors, 4th ed. (Hwu, Kirk, El Hajj), chapters 1-6](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-323-91231-0) | 💲 | The CUDA textbook | [h4](weeks/h4/README.md) |
| [CUDA Programming Guide v13.5 (free alternative to PMPP)](https://docs.nvidia.com/cuda/cuda-programming-guide/) | 🆓 |  | [h4](weeks/h4/README.md) |
| [How to Scale Your Model, ch. 2: How to Think About TPUs](https://jax-ml.github.io/scaling-book/tpus/) | 🆓 |  | [h7](weeks/h7/README.md) |
| *Efficient Processing of Deep Neural Networks* (Sze, Chen, Yang, Emer) | 💲 | How AI accelerator chips are designed (extra) (*extra*) | [h7](weeks/h7/README.md) |
| [How to Scale Your Model (Austin et al., Google DeepMind, 2025)](https://jax-ml.github.io/scaling-book/) | 🆓 | ⭐ Rooflines, TPUs, GPUs, sharding, inference | [h8](weeks/h8/README.md) |
| [How to Scale Your Model, ch. 5: How to Parallelize a Transformer for Training](https://jax-ml.github.io/scaling-book/training/) | 🆓 |  | [h8](weeks/h8/README.md) |
| [How to Scale Your Model, ch. 3: Sharded Matrices and How to Multiply Them](https://jax-ml.github.io/scaling-book/sharding/) | 🆓 |  | [h8](weeks/h8/README.md) |
| [How to Scale Your Model, ch. 7: All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/) | 🆓 |  | [h8](weeks/h8/README.md) |

---

<a id="s3"></a>

## 3. 🎓 Online courses and videos

### 3.1 Online courses (public)

| Course | Cost | What you get | Weeks |
|---|---|---|---|
| 3Blue1Brown: [Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra), [Calculus](https://www.3blue1brown.com/topics/calculus), [Neural Networks](https://www.3blue1brown.com/topics/neural-networks) | 🆓 | The best visual intuition anywhere (*extra*) | [w01](weeks/w01/README.md), [w04](weeks/w04/README.md), [w07](weeks/w07/README.md) |
| [Kaggle Learn](https://www.kaggle.com/learn) | 🆓 | Short hands-on micro-courses: Python, Pandas, ML, feature engineering (*extra*) | [w01](weeks/w01/README.md), [w03](weeks/w03/README.md) |
| [Andrew Ng, *Machine Learning Specialization*](https://www.coursera.org/specializations/machine-learning-introduction) | 🆓 | Free to audit. Gentle, complete ML foundations with labs (optional, easier than CS229) (*extra*) | [w02](weeks/w02/README.md), [w03](weeks/w03/README.md) |
| [MLU-Explain](https://mlu-explain.github.io/) (public Machine Learning University articles) | 🆓 | Interactive visual articles: regression, trees, random forests, bias-variance, cross-validation, ROC (*extra*) | [w02](weeks/w02/README.md), [w03](weeks/w03/README.md) |
| [Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) | 🆓 | ⭐ 8 lectures (~14.5 h): micrograd → makemore → GPT → tokenizer | [w04](weeks/w04/README.md) |
| [Andrew Ng, *Deep Learning Specialization*](https://www.coursera.org/specializations/deep-learning) | 🆓 | Free to audit. Optional extra depth on deep-learning basics (*extra*) | [w04](weeks/w04/README.md), [w05](weeks/w05/README.md) |
| [fast.ai Practical Deep Learning for Coders (stretch)](https://course.fast.ai/) | 🆓 | ⭐ Top-down: train and deploy real models fast | [w05](weeks/w05/README.md) |
| [Hugging Face smol-course, Unit 1: Instruction Tuning with SmolLM3 (pages 1-4)](https://huggingface.co/learn/smol-course/unit1/1) | 🆓 |  | [w13](weeks/w13/README.md) |
| [Hugging Face LLM Course, chapter 11: Supervised Fine-Tuning](https://huggingface.co/learn/llm-course/chapter11/1) | 🆓 |  | [w13](weeks/w13/README.md) |
| [Hugging Face *LLM Course*](https://huggingface.co/learn/llm-course) | 🆓 | Transformers, datasets, fine-tuning with HF libraries (reference) (*extra*) | [w13](weeks/w13/README.md), [w20](weeks/w20/README.md) |
| [Hugging Face *a smol course*](https://huggingface.co/learn/smol-course) | 🆓 | Compact post-training course: SFT, LoRA, preference alignment (*extra*) | [w13](weeks/w13/README.md), [w15](weeks/w15/README.md) |
| [Hugging Face Deep RL Course, Unit 1 hands-on (PPO on LunarLander)](https://huggingface.co/learn/deep-rl-course/unit1/hands-on) | 🆓 |  | [w14](weeks/w14/README.md) |
| [RLHF Book course (Nathan Lambert)](https://rlhfbook.com/course) | 🆓 |  | [w15](weeks/w15/README.md) |
| [Anthropic courses](https://github.com/anthropics/courses) · [prompt-eng-interactive-tutorial](https://github.com/anthropics/prompt-eng-interactive-tutorial) | 🆓 | API basics, prompting, prompt evals, tool use (API usage costs extra) (*extra*) | [w20](weeks/w20/README.md), [w21](weeks/w21/README.md), [w22](weeks/w22/README.md) |

University courses (CS229, CS231n, CS224n, CS336, CS285, CS149, DLSys, MIT 6.5940 and the rest) are in [section 1](#s1); their lecture videos are below.

### 3.2 Lecture videos and public talks, by week

Individual lectures and talks the weeks assign. YouTube IDs were taken from the real playlist pages.

| Video | Weeks |
|---|---|
| [3Blue1Brown, Essence of Linear Algebra, chapters 1-9 and 13-15](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) | [w01](weeks/w01/README.md) |
| [3Blue1Brown, Essence of Calculus, chapters 1-4, 10 and 11](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr) | [w01](weeks/w01/README.md) |
| [MIT 18.065 Lecture 6: Singular Value Decomposition](https://www.youtube.com/watch?v=rYz83XPxiZo) | [w01](weeks/w01/README.md) |
| [MIT 18.065 Lecture 7: Eckart-Young, the closest rank-k matrix](https://www.youtube.com/watch?v=Y4f7K9XF04k) | [w01](weeks/w01/README.md) |
| [MIT 18.065 Lecture 9: Four ways to solve least squares problems](https://www.youtube.com/watch?v=ZUU57Q3CFOU) | [w01](weeks/w01/README.md) |
| [MIT 18.065 Lecture 8: Norms (free alternative to the internal time-box)](https://www.youtube.com/watch?v=NcPUI7aPFhA) | [w01](weeks/w01/README.md) |
| [MIT 18.065 Lecture 22: Gradient descent (free alternative to the internal time-box)](https://www.youtube.com/watch?v=AeRwohPuUHQ) | [w01](weeks/w01/README.md) |
| [Stanford CS229 Autumn 2018 lectures (playlist)](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU) | [w02](weeks/w02/README.md), [w03](weeks/w03/README.md) |
| [CS229 Autumn 2018 Lecture 3: Locally weighted and logistic regression](https://www.youtube.com/watch?v=het9HFqo1TQ) | [w02](weeks/w02/README.md) |
| [CS229 Autumn 2018 Lecture 4: Perceptron and generalized linear models](https://www.youtube.com/watch?v=iZTeva0WSTQ) | [w02](weeks/w02/README.md) |
| [CS229 Autumn 2018 Lecture 5: GDA and naive Bayes](https://www.youtube.com/watch?v=nt63k3bfXS0) | [w02](weeks/w02/README.md) |
| [CS229 Summer 2019 Lecture 3: Probability and statistics](https://www.youtube.com/watch?v=Mi8wnYc1m04) | [w02](weeks/w02/README.md) |
| [CS229 Spring 2026 Lecture 4: Exponential family, GLMs, classification (alternative)](https://www.youtube.com/watch?v=8gVi4Rk21Eg) | [w02](weeks/w02/README.md) |
| [CS229 Spring 2026 Lecture 5: Gaussian discriminant analysis (alternative)](https://www.youtube.com/watch?v=zRdE8A4UZes) | [w02](weeks/w02/README.md) |
| [3Blue1Brown: Bayes theorem, the geometry of changing beliefs](https://www.youtube.com/watch?v=HZGCoVF3YvM) | [w02](weeks/w02/README.md) |
| [3Blue1Brown: The medical test paradox, and redesigning Bayes' rule](https://www.youtube.com/watch?v=lG4VkPoG3ko) | [w02](weeks/w02/README.md) |
| [3Blue1Brown: Binomial distributions (Probabilities of probabilities, part 1)](https://www.youtube.com/watch?v=8idr1WZ1A7Q) | [w02](weeks/w02/README.md) |
| [3Blue1Brown: But what is the Central Limit Theorem?](https://www.youtube.com/watch?v=zeJD6dqJ5lo) | [w02](weeks/w02/README.md) |
| [3Blue1Brown: A pretty reason why Gaussian + Gaussian = Gaussian](https://www.youtube.com/watch?v=d_qvLDhkg00) | [w02](weeks/w02/README.md) |
| [3Blue1Brown: Why pi is in the normal distribution (stretch)](https://www.youtube.com/watch?v=cy8r7WSuT1I) | [w02](weeks/w02/README.md) |
| [3Blue1Brown: Why probability of 0 does not mean impossible (stretch)](https://www.youtube.com/watch?v=ZA4JkHKZM50) | [w02](weeks/w02/README.md) |
| [CS229 Lecture 6: Support Vector Machines](https://www.youtube.com/watch?v=lDwow4aOrtg) | [w03](weeks/w03/README.md) |
| [CS229 Lecture 7: Kernels](https://www.youtube.com/watch?v=8NYoQiRANpg) | [w03](weeks/w03/README.md) |
| [CS229 Lecture 8: Data Splits, Models & Cross-Validation](https://www.youtube.com/watch?v=rjbkWSTjHzM) | [w03](weeks/w03/README.md) |
| [CS229 Lecture 9: Decision Trees and Ensemble Methods](https://www.youtube.com/watch?v=wr9gUr-eWdA) | [w03](weeks/w03/README.md) |
| [CS229 Lecture 12: Debugging ML Models and Error Analysis](https://www.youtube.com/watch?v=ORrStCArmP4) | [w03](weeks/w03/README.md) |
| [CS229 Lecture 13: Expectation-Maximization Algorithms](https://www.youtube.com/watch?v=rVfZHWTwXSA) | [w03](weeks/w03/README.md) |
| [CS229 Lecture 14: EM Algorithm & Factor Analysis (stretch)](https://www.youtube.com/watch?v=tw6cmL5STuY) | [w03](weeks/w03/README.md) |
| [CS229 Lecture 15: PCA and ICA (stretch)](https://www.youtube.com/watch?v=dyb_cFywuik) | [w03](weeks/w03/README.md) |
| [CS229 Learning Theory discussion section (stretch)](https://www.youtube.com/watch?v=iVOxMcumR4A) | [w03](weeks/w03/README.md) |
| [StatQuest: Gradient Boost Part 1, Regression Main Ideas](https://www.youtube.com/watch?v=3CC4N4z3GJc) | [w03](weeks/w03/README.md) |
| [StatQuest: XGBoost Part 1, Regression](https://www.youtube.com/watch?v=OtD8wVaFm6E) | [w03](weeks/w03/README.md) |
| [StatQuest: XGBoost Part 2, Classification (stretch)](https://www.youtube.com/watch?v=8b1JEDvenQU) | [w03](weeks/w03/README.md) |
| [StatQuest: XGBoost Part 3, Mathematical Details](https://www.youtube.com/watch?v=ZVFeW798-2I) | [w03](weeks/w03/README.md) |
| [StatQuest: XGBoost Part 4, Crazy Cool Optimizations (stretch)](https://www.youtube.com/watch?v=oRrKeUCEbq8) | [w03](weeks/w03/README.md) |
| [Karpathy, The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0) | [w04](weeks/w04/README.md) |
| [CS231n Spring 2025 Lecture 4: Neural Networks and Backpropagation](https://www.youtube.com/watch?v=25zD5qJHYsk) | [w04](weeks/w04/README.md) |
| [CS231n Spring 2025 Lecture 3: Regularization and Optimization](https://www.youtube.com/watch?v=dyNGd06MWn4) | [w04](weeks/w04/README.md) |
| [Karpathy, makemore Part 1, from 1:02:57 (the neural network approach)](https://www.youtube.com/watch?v=PaCmpygFfXo&t=3777s) | [w04](weeks/w04/README.md) |
| [CS231n Spring 2025 Lecture 1: Introduction (stretch)](https://www.youtube.com/watch?v=2fq9wYslV0A) | [w04](weeks/w04/README.md) |
| [CS231n Spring 2025 Lecture 2: Image Classification with Linear Classifiers (stretch)](https://www.youtube.com/watch?v=pdqofxJeBN8) | [w04](weeks/w04/README.md) |
| [3Blue1Brown, Neural networks, chapters 1-4 (stretch)](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) | [w04](weeks/w04/README.md) |
| [CS231n Spring 2025, Lecture 5: Image Classification with CNNs](https://www.youtube.com/watch?v=f3g1zGdxptI) | [w05](weeks/w05/README.md) |
| [CS231n Spring 2025, Lecture 6: CNN Architectures](https://www.youtube.com/watch?v=aVJy4O5TOk8) | [w05](weeks/w05/README.md) |
| [Karpathy, Building makemore Part 3: Activations & Gradients, BatchNorm](https://www.youtube.com/watch?v=P6sfmUTpUmc) | [w05](weeks/w05/README.md) |
| [Karpathy, Building makemore Part 4: Becoming a Backprop Ninja, exercise 3 (01:36:37-01:50:02)](https://www.youtube.com/watch?v=q8SA3rM6ckI&t=5797s) | [w05](weeks/w05/README.md) |
| [Karpathy, Building makemore Part 5: Building a WaveNet](https://www.youtube.com/watch?v=t3YJ5hKiMQ0) | [w05](weeks/w05/README.md) |
| [CS224n Spring 2024 YouTube playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOaMFbaqxPDoLWjDaRAdP9D) | [w06](weeks/w06/README.md), [w07](weeks/w07/README.md) |
| [CS224n Spring 2024 Lecture 1: Intro and Word Vectors](https://www.youtube.com/watch?v=DzpHeXVSC5I) | [w06](weeks/w06/README.md) |
| [CS224n Spring 2024 Lecture 2: Word Vectors and Language Models (first 60 min)](https://www.youtube.com/watch?v=nBor4jfWetQ) | [w06](weeks/w06/README.md) |
| [CS224n Spring 2024 Lecture 4: Dependency Parsing (for CS224n A2 Part 3; counted in the assignment hours)](https://www.youtube.com/watch?v=KVKvde-_MYc) | [w06](weeks/w06/README.md) |
| [CS224n Spring 2024 Lecture 5: Recurrent Neural Networks (from 10:00)](https://www.youtube.com/watch?v=fyc0Jzr74y4) | [w06](weeks/w06/README.md) |
| [CS224n Spring 2024 Lecture 6: Sequence to Sequence Models](https://www.youtube.com/watch?v=Ba6Fn1-Jsfw) | [w06](weeks/w06/README.md) |
| [Karpathy, Building makemore Part 2: MLP](https://www.youtube.com/watch?v=TCH_1BHY58I) | [w06](weeks/w06/README.md) |
| [CS224n Lecture 8: Self-Attention and Transformers (2023 recording in the Spring 2024 playlist)](https://www.youtube.com/watch?v=LWMzyfvuehA) | [w07](weeks/w07/README.md) |
| [CS224n Spring 2024 Lecture 7: Attention, Final Projects and LLM Intro](https://www.youtube.com/watch?v=J7ruSOIzhrE) | [w07](weeks/w07/README.md) |
| [CS224n Lecture 9: Pretraining (2023 recording in the Spring 2024 playlist)](https://www.youtube.com/watch?v=DGfCRXuNA2w) | [w07](weeks/w07/README.md) |
| [Karpathy, Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY) | [w07](weeks/w07/README.md) |
| [Karpathy, Neural Networks: Zero to Hero playlist](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) | [w07](weeks/w07/README.md) |
| [CS231n Spring 2025 Lecture 8: Attention and Transformers (optional swap)](https://www.youtube.com/watch?v=RQowiOF_FvQ) | [w07](weeks/w07/README.md), [w19](weeks/w19/README.md) |
| [CS336 Spring 2026, Lecture 1: Overview, Tokenization](https://www.youtube.com/watch?v=JuoVZkPBiKk) | [w08](weeks/w08/README.md) |
| [CS336 Spring 2026, Lecture 2: PyTorch (einops)](https://www.youtube.com/watch?v=kuYAsz7zspQ) | [w08](weeks/w08/README.md) |
| [CS336 Spring 2026, Lecture 3: Architectures](https://www.youtube.com/watch?v=lVynu4bo1rY) | [w08](weeks/w08/README.md), [w11](weeks/w11/README.md) |
| [CS336 Spring 2026 lecture playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) | [w08](weeks/w08/README.md), [w09](weeks/w09/README.md), [w10](weeks/w10/README.md), [w11](weeks/w11/README.md), [w12](weeks/w12/README.md), [w13](weeks/w13/README.md), [w15](weeks/w15/README.md), [w16](weeks/w16/README.md), [w17](weeks/w17/README.md), [w23](weeks/w23/README.md) |
| [Karpathy, Let's build the GPT Tokenizer (57:36-1:25:28, 1:28:42-1:48:11, 1:51:41-2:10:20)](https://www.youtube.com/watch?v=zduSFxRajkE) | [w08](weeks/w08/README.md) |
| [Karpathy, Deep Dive into LLMs like ChatGPT, 0:00-59:23 (free alternative to the internal time-box)](https://www.youtube.com/watch?v=7xTGNNLPyMI) | [w08](weeks/w08/README.md), [w13](weeks/w13/README.md), [w17](weeks/w17/README.md) |
| [Karpathy, Let's reproduce GPT-2 (124M) (4 h 1 min)](https://www.youtube.com/watch?v=l8pRSuU81PU) | [w09](weeks/w09/README.md) |
| [CS336 Spring 2026 Lecture 5: GPUs and TPUs (78 min)](https://www.youtube.com/watch?v=izZba4UA7iY) | [w09](weeks/w09/README.md), [w10](weeks/w10/README.md) |
| [CS336 Spring 2026 Lecture 6: Kernels, Triton, XLA](https://www.youtube.com/watch?v=xnDHaNUvHBg) | [w10](weeks/w10/README.md) |
| [CS336 Spring 2026 Lecture 7: Parallelism (executable lecture)](https://www.youtube.com/watch?v=SzpOcwdIL0Y) | [w10](weeks/w10/README.md) |
| [CS336 Spring 2026 Lecture 8: Parallelism (slides)](https://www.youtube.com/watch?v=6-cXp-aOmdg) | [w10](weeks/w10/README.md) |
| [CS336 Spring 2026 Lecture 9: Scaling Laws](https://www.youtube.com/watch?v=Q15rhEWZPQ4) | [w11](weeks/w11/README.md) |
| [CS336 Spring 2026 Lecture 4: Attention Alternatives](https://www.youtube.com/watch?v=cKSwj_qZ8Jg) | [w11](weeks/w11/README.md) |
| [CS336 Spring 2026 Lecture 11: Scaling Laws](https://www.youtube.com/watch?v=vTfEyOyzV9E) | [w11](weeks/w11/README.md) |
| [CS336 Spring 2026 Lecture 13: Data (Sources, Datasets)](https://www.youtube.com/watch?v=-qm0ln33G24) | [w12](weeks/w12/README.md) |
| [CS336 Spring 2026 Lecture 14: Data (filtering, dedup, mixing)](https://www.youtube.com/watch?v=5sxHosTLPF8) | [w12](weeks/w12/README.md) |
| [CS336 Spring 2026 Lecture 12: Evaluation](https://www.youtube.com/watch?v=JpAxdTWQJxM) | [w12](weeks/w12/README.md), [w17](weeks/w17/README.md) |
| [CS336 Spring 2026, Lecture 15: Mid/Post-Training](https://www.youtube.com/watch?v=2oH6PWPrYFo) | [w13](weeks/w13/README.md), [w15](weeks/w15/README.md), [w17](weeks/w17/README.md) |
| [CS336 Spring 2025, Lecture 15: Alignment - SFT/RLHF (alternative)](https://www.youtube.com/watch?v=Dfu7vC9jo4w) | [w13](weeks/w13/README.md) |
| [Lambert, Post-Training Book Course, Lecture 1](https://www.youtube.com/watch?v=o6l6tJQgUg4) | [w13](weeks/w13/README.md), [w15](weeks/w15/README.md) |
| [Lambert, Post-Training Course Lecture 2: RLHF Foundations, IFT, Reward Modeling, Rejection Sampling](https://www.youtube.com/watch?v=4gIwiSPmQkU) | [w13](weeks/w13/README.md), [w15](weeks/w15/README.md) |
| [Lambert, Tulu 3 talk at Princeton PLI](https://www.youtube.com/watch?v=ltSzUIJ9m6s) | [w13](weeks/w13/README.md) |
| [Umar Jamil, LoRA explained and implemented from scratch](https://www.youtube.com/watch?v=PXWYUTMt-AU) | [w13](weeks/w13/README.md) |
| [Tim Dettmers, QLoRA talk at AMLD](https://www.youtube.com/watch?v=fQirE9N5q_Y) | [w13](weeks/w13/README.md) |
| [Edward Hu, LoRA explained by its inventor (stretch)](https://www.youtube.com/watch?v=DhRoTONcyZE) | [w13](weeks/w13/README.md) |
| [Lambert, Today's Most Impactful Post-Training Research Directions (free alternative to the internal time-box)](https://www.youtube.com/watch?v=Ud4sQz-5TOk) | [w13](weeks/w13/README.md) |
| [Lambert, The State of Frontier Post-Training Recipes (free alternative to the internal time-box)](https://www.youtube.com/watch?v=sbXEPxIazqY) | [w13](weeks/w13/README.md), [w16](weeks/w16/README.md) |
| [CS285 Fall 2023 Lecture 2: Imitation Learning, Parts 1, 2 and 4 (56 min)](https://www.youtube.com/watch?v=tbLaFtYpWWU) | [w14](weeks/w14/README.md) |
| [CS285 Fall 2023 Lecture 4: Introduction to RL, Parts 1-6 (61 min)](https://www.youtube.com/watch?v=jds0Wh9jTvE) | [w14](weeks/w14/README.md) |
| [CS285 Fall 2023 Lecture 5: Policy Gradients, Parts 1-6 (79 min)](https://www.youtube.com/watch?v=GKoKNYaBvM0) | [w14](weeks/w14/README.md) |
| [CS285 Fall 2023 Lecture 6: Actor-Critic, Parts 1-5 (81 min)](https://www.youtube.com/watch?v=wr00ef_TY6Q) | [w14](weeks/w14/README.md) |
| [CS285 Fall 2023 Lecture 9: Advanced Policy Gradients, Parts 1-4 (67 min)](https://www.youtube.com/watch?v=ySenCHPsKJU) | [w14](weeks/w14/README.md) |
| [CS185/285 Spring 2026 Lecture 14: RL with Sequences & LLMs (1:40; first 45 min as the free alternative to the internal talk)](https://www.youtube.com/watch?v=dlpeF1--e0E) | [w14](weeks/w14/README.md) |
| [RLHF Book course playlist](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y) | [w15](weeks/w15/README.md), [w16](weeks/w16/README.md) |
| [RLHF Book course Lecture 3: Understanding Policy Gradient Algorithms for RL on LLMs](https://www.youtube.com/watch?v=K_Sj_-1BUMM) | [w15](weeks/w15/README.md), [w16](weeks/w16/README.md) |
| [RLHF Book course Lecture 4: Implementing RL Algorithms for LLMs](https://www.youtube.com/watch?v=i-AIMpZHgeg) | [w15](weeks/w15/README.md) |
| [RLHF Book course Q&A 1: Teacher Models, PPO Implementation Questions & More](https://www.youtube.com/watch?v=x-MqKBzoxkI) | [w15](weeks/w15/README.md) |
| [RLHF Book course Lecture 6: Direct Preference Optimization (DPO) and Friends](https://www.youtube.com/watch?v=6g6b4gvO-y0) | [w15](weeks/w15/README.md) |
| [RLHF Book course Lecture 9: Over-Optimization and RLHF's Bad Reputation](https://www.youtube.com/watch?v=y04JhXpiI4s) | [w15](weeks/w15/README.md) |
| [RLHF Book course Lecture 10: Regularization in RL, Why RL Generalizes, and Why SFT Forgets](https://www.youtube.com/watch?v=IwpYxANrpUs) | [w15](weeks/w15/README.md) |
| [RLHF Book course Conversation 2: From Academic Research to a Frontier LLM, A Case Study in DPO (free alternative to the internal time-box)](https://www.youtube.com/watch?v=rhA7pLVt4E0) | [w15](weeks/w15/README.md) |
| [RLHF Book course Lecture 0: ML Foundations (prerequisites) for Post-Training (free alternative to the internal time-box)](https://www.youtube.com/watch?v=MMDNaeIFVy8) | [w15](weeks/w15/README.md) |
| [CS336 Lecture 16: Post-Training - RLVR](https://www.youtube.com/watch?v=dIFAi87Ws4E) | [w16](weeks/w16/README.md) |
| [RLHF Book course Lecture 5: The Rise of Reasoning Models](https://www.youtube.com/watch?v=o4AB5xHIDdM) | [w16](weeks/w16/README.md) |
| [RLHF Book course Lecture 7: On-Policy Distillation & Using Synthetic Data in Post-Training](https://www.youtube.com/watch?v=6nyJ8y8ghsE) | [w16](weeks/w16/README.md) |
| [RLHF Book course Lecture 12: How Evaluation Has Evolved with Frontier Model Progress](https://www.youtube.com/watch?v=dFafQmClYq4) | [w16](weeks/w16/README.md) |
| [RLHF Book course Q&A 2: Mastering the Derivations](https://www.youtube.com/watch?v=gB-bYUECpzE) | [w16](weeks/w16/README.md) |
| [RLHF Book course Q&A 3: Post-Training Recipe Questions Answered](https://www.youtube.com/watch?v=6StK9ttLNbQ) | [w16](weeks/w16/README.md) |
| [MIT 6.5940 Fall 2026, Lecture 9: Knowledge Distillation](https://www.youtube.com/watch?v=JIPaWplqj_A) | [w17](weeks/w17/README.md), [h8](weeks/h8/README.md) |
| [MIT 6.5940 Fall 2026, Lecture 14: LLM Post Training (free alternative to the internal time-box)](https://www.youtube.com/watch?v=hd2vvVN4EO8) | [w17](weeks/w17/README.md) |
| [MIT 6.S184 IAP 2026 lecture playlist](https://www.youtube.com/playlist?list=PL57nT7tSGAAXwjhDYcxEycx5W7YoSrZyt) | [w18](weeks/w18/README.md) |
| [MIT 6.S184 Lecture 1: Flow and Diffusion Models](https://www.youtube.com/watch?v=9eJQQVrUUoI) | [w18](weeks/w18/README.md) |
| [MIT 6.S184 Lecture 2: Flow Matching](https://www.youtube.com/watch?v=PNkMKWW8Khw) | [w18](weeks/w18/README.md) |
| [MIT 6.S184 Lecture 3A: Score Functions](https://www.youtube.com/watch?v=ngC3QnYSVNM) | [w18](weeks/w18/README.md) |
| [MIT 6.S184 Lecture 3B: Classifier-free Guidance](https://www.youtube.com/watch?v=8oWZ1bHwyRI) | [w18](weeks/w18/README.md) |
| [MIT 6.S184 Lecture 4: Latent Spaces, Neural networks](https://www.youtube.com/watch?v=g0MB1CCBmsI) | [w18](weeks/w18/README.md) |
| [MIT 6.S184 Lecture 5: Discrete Diffusion Models (free alternative to the internal time-box)](https://www.youtube.com/watch?v=d0kmyEJN2hI) | [w18](weeks/w18/README.md) |
| [CS231n Spring 2025 Lecture 14: Generative Models 2](https://www.youtube.com/watch?v=Edr4uZFh4EE) | [w18](weeks/w18/README.md) |
| [CS231n Spring 2025 Lecture 13: Generative Models 1 (stretch)](https://www.youtube.com/watch?v=zbHXQRUNlH0) | [w18](weeks/w18/README.md) |
| [CS231n Spring 2025 Lecture 12: Self-Supervised Learning](https://www.youtube.com/watch?v=4howBU7THbM) | [w19](weeks/w19/README.md) |
| [CS231n Spring 2025 Lecture 16: Vision and Language](https://www.youtube.com/watch?v=mQOK0Mfyrkk) | [w19](weeks/w19/README.md) |
| [Yannic Kilcher: An Image is Worth 16x16 Words (Paper Explained)](https://www.youtube.com/watch?v=TrdevFK_am4) | [w19](weeks/w19/README.md) |
| [Yannic Kilcher: OpenAI CLIP: ConnectingText and Images (Paper Explained)](https://www.youtube.com/watch?v=T9XSU0pKX2E) | [w19](weeks/w19/README.md) |
| [Umar Jamil: Coding a Multimodal (Vision) Language Model from scratch in PyTorch (selected chapters)](https://www.youtube.com/watch?v=vAmKB7iPkWw) | [w19](weeks/w19/README.md) |
| [Alec Radford, OpenAI: CLIP (free alternative to the internal time-box)](https://www.youtube.com/watch?v=3X3EY2Fgp3g) | [w19](weeks/w19/README.md) |
| [CS329Z Lecture 3: RAG Explained, From BM25 to Agentic RAG (Diyi Yang)](https://www.youtube.com/watch?v=psLc-46GqY0) | [w20](weeks/w20/README.md) |
| [CS329Z Lecture 2: LLMs for Agent Builders, Context Engineering (Michael Ryan)](https://www.youtube.com/watch?v=Vr1NzH8bT44) | [w20](weeks/w20/README.md) |
| [CS224N (2023) Lecture 10: Prompting, RLHF (prompting part)](https://www.youtube.com/watch?v=SXpJ9EmG3s4) | [w20](weeks/w20/README.md) |
| [XCS224U (Spring 2023) Information Retrieval, Part 1: Guiding Ideas](https://www.youtube.com/watch?v=enRb6fp5_hw) | [w20](weeks/w20/README.md) |
| [XCS224U (Spring 2023) Information Retrieval, Part 2: Classical IR](https://www.youtube.com/watch?v=D3yL63aYNMQ) | [w20](weeks/w20/README.md) |
| [XCS224U (Spring 2023) Information Retrieval, Part 3: IR metrics](https://www.youtube.com/watch?v=9YCb-IxtbFQ) | [w20](weeks/w20/README.md) |
| [XCS224U (Spring 2023) Information Retrieval, Part 4: Neural IR](https://www.youtube.com/watch?v=EDVqG86AT0Q) | [w20](weeks/w20/README.md) |
| [XCS224U (Spring 2023) Information Retrieval, Part 5: Datasets and Conclusion](https://www.youtube.com/watch?v=Bqps-t-U9jw) | [w20](weeks/w20/README.md) |
| [Back to Basics for RAG w/ Jo Bergum (Hamel Husain channel)](https://www.youtube.com/watch?v=nc0BupOkrhI) | [w20](weeks/w20/README.md) |
| [Beyond the Basics of Retrieval for Augmenting Generation (w/ Ben Clavie)](https://www.youtube.com/watch?v=0nA5QG3087g) | [w20](weeks/w20/README.md) |
| [CS230 (Autumn 2025) Lecture 8: Agents, Prompts, and RAG (free alternative to the internal time-box)](https://www.youtube.com/watch?v=k1njvbBmfsw) | [w20](weeks/w20/README.md) |
| [CMU 11-768 Lecture 1: What are Agents and How Do They Work?](https://www.youtube.com/watch?v=UwfjzyLnvMg) | [w21](weeks/w21/README.md) |
| [CMU 11-768 Lecture 2: Tool Use for Language Model Agents](https://www.youtube.com/watch?v=jXChFB4JSyw) | [w21](weeks/w21/README.md) |
| [CMU 11-768 Lecture 3: Long Context Modeling for Agents](https://www.youtube.com/watch?v=AiwCCvFW1uE) | [w21](weeks/w21/README.md) |
| [CMU 11-768 Lecture 4: Memory and Skills for Agents](https://www.youtube.com/watch?v=6zigF2a-2Pw) | [w21](weeks/w21/README.md) |
| [Berkeley CS294-196 LLM Agents (Fall 2024): Shunyu Yao, LLM Agents History and Overview](https://www.youtube.com/watch?v=RM6ZArd2nVc) | [w21](weeks/w21/README.md) |
| [Berkeley CS294-196 Agentic AI (Fall 2025): Dawn Song, Agentic AI Safety and Security](https://www.youtube.com/watch?v=CvZDJxd4LKM) | [w21](weeks/w21/README.md) |
| [Berkeley CS294-196 Agentic AI (Fall 2025): Clay Bavor, Practical Lessons from Deploying Real-World AI Agents](https://www.youtube.com/watch?v=sfJM4LaiYsM) | [w21](weeks/w21/README.md) |
| [Stanford CS336 Spring 2025, Lecture 12: Evaluation](https://www.youtube.com/watch?v=x-R5l2HsXqM) | [w22](weeks/w22/README.md) |
| [Hailey Schoelkopf, A Deep Dive on LLM Evaluation](https://www.youtube.com/watch?v=IsZVCnViwhk) | [w22](weeks/w22/README.md) |
| [Hamel Husain, AI Eval Concepts Explained in 15 Minutes](https://www.youtube.com/watch?v=3rlYBCDK0K4) | [w22](weeks/w22/README.md) |
| [Hamel Husain, 7 Most Common AI Eval Mistakes](https://www.youtube.com/watch?v=Ime2rOZTVAw) | [w22](weeks/w22/README.md) |
| [Hamel Husain, I Ranked Every AI Eval Concept From Worst to Best](https://www.youtube.com/watch?v=Bc15F1xlbTA) | [w22](weeks/w22/README.md) |
| [JJ Allaire, Inspect: an OSS framework for LLM evals](https://www.youtube.com/watch?v=kNaZU9bz-UM) | [w22](weeks/w22/README.md) |
| [Hamel Husain, How To Test AI Agents With Simulations](https://www.youtube.com/watch?v=eLkESCLvvAs) | [w22](weeks/w22/README.md) |
| [Hamel Husain, How to Evaluate Coding Agents](https://www.youtube.com/watch?v=1yAQxMACq0k) | [w22](weeks/w22/README.md) |
| [Hamel Husain, LLM Eval Tools Compared: Braintrust](https://www.youtube.com/watch?v=97iykOemOn4) | [w22](weeks/w22/README.md) |
| [Hamel Husain with Florian Brand, How to Use AI Benchmarks to Choose a Model (free alternative to the internal time-box)](https://www.youtube.com/watch?v=U_lvjXwg19g) | [w22](weeks/w22/README.md) |
| [Hamel Husain, LLM Eval Tools Compared: LangSmith (free alternative to the internal time-box)](https://www.youtube.com/watch?v=y0vm_fjkejo) | [w22](weeks/w22/README.md) |
| [Hamel Husain, How to Ace AI Eval Interview Questions (for Engineers and PMs)](https://www.youtube.com/watch?v=6RTgIr08LMs) | [w22](weeks/w22/README.md) |
| [Stanford CS336 Spring 2026, Lecture 10: Inference](https://www.youtube.com/watch?v=EfM546A79aM) | [w23](weeks/w23/README.md) |
| [MIT 6.5940 Fall 2026, Lecture 5: Quantization (Part I)](https://www.youtube.com/watch?v=Qg_3N8pdK9s) | [w23](weeks/w23/README.md) |
| [MIT 6.5940 Fall 2026, Lecture 6: Quantization (Part II)](https://www.youtube.com/watch?v=_sHTMuOQY5A) | [w23](weeks/w23/README.md) |
| [MIT 6.5940 Fall 2026, Lecture 13: LLM Deployment Techniques](https://www.youtube.com/watch?v=8TbTEyeQd8I) | [w23](weeks/w23/README.md) |
| [MIT 6.5940 Fall 2026, Lecture 15: Long-Context LLM (stretch)](https://www.youtube.com/watch?v=q0WQyW1inqk) | [w23](weeks/w23/README.md) |
| [GPU MODE Lecture 22: Hacker's Guide to Speculative Decoding in VLLM](https://www.youtube.com/watch?v=9wNAgpX6z_4) | [w23](weeks/w23/README.md) |
| [GPU MODE Lecture 58: Disaggregated LLM Inference](https://www.youtube.com/watch?v=tIPDwUepXcA) | [w23](weeks/w23/README.md) |
| [GPU MODE Lecture 35: SGLang (free alternative to the internal time-box)](https://www.youtube.com/watch?v=XQylGyG7yp8) | [w23](weeks/w23/README.md) |
| [GPU MODE Lecture 100: InferenceX Continuous OSS Inference Benchmarking, first 45 minutes (free alternative to the internal time-box)](https://www.youtube.com/watch?v=kPBTBl7xvEY) | [w23](weeks/w23/README.md) |
| [CMU ML in Production (Spring 2026) lecture playlist](https://www.youtube.com/playlist?list=PLDS2JMJnJzdmubSKnanmIwzr08cionWm_&hl=en) | [w24](weeks/w24/README.md) |
| [CMU MLiP Lecture 17: Process and Technical Debt](https://www.youtube.com/watch?v=puBKuS34ykA) | [w24](weeks/w24/README.md) |
| [CMU MLiP Lecture 11: Data Quality](https://www.youtube.com/watch?v=Mr1mh-maTWg) | [w24](weeks/w24/README.md) |
| [CMU MLiP Lecture 13: Planning for Operations](https://www.youtube.com/watch?v=OkD75fHsn5Y) | [w24](weeks/w24/README.md) |
| [CMU MLiP Lecture 10: Testing in Production](https://www.youtube.com/watch?v=7Fquc4nLjDI) | [w24](weeks/w24/README.md) |
| [CMU MLiP Lecture 8: Automating and Testing ML Pipelines](https://www.youtube.com/watch?v=P1qjoyjF4vQ) | [w24](weeks/w24/README.md) |
| [CMU MLiP Lecture 18: Versioning and Provenance](https://www.youtube.com/watch?v=yDLVD1wJdPo) | [w24](weeks/w24/README.md) |
| [CMU MLiP Lecture 9: Deploying a Model (free alternative to the internal time-box)](https://www.youtube.com/watch?v=kS-7QQY3mYk) | [w24](weeks/w24/README.md) |
| [CMU MLiP Lecture 4: Planning for Mistakes (free alternative to the internal time-box)](https://www.youtube.com/watch?v=Bn0TaiJhhcA) | [w24](weeks/w24/README.md) |
| [CMU MLiP Lecture 12: Scaling the System (stretch)](https://www.youtube.com/watch?v=t0ujo3NoPZo) | [w24](weeks/w24/README.md) |
| [FSDL 2022 Lecture 06: Continual Learning](https://www.youtube.com/watch?v=nra0Tt3a-Oc) | [w24](weeks/w24/README.md) |
| [FSDL 2022 Lab 08: Monitoring (stretch)](https://www.youtube.com/watch?v=-mKzxSC0r7w) | [w24](weeks/w24/README.md) |
| [CS149 Lecture 2: A Modern Multi-Core Processor](https://www.youtube.com/watch?v=CKmNpAO5rS4) | [h1](weeks/h1/README.md) |
| [CS149 Lecture 3: Multi-core Arch Part II + ISPC Programming Abstractions](https://www.youtube.com/watch?v=F4bVSyz_jxo) | [h1](weeks/h1/README.md) |
| [CS149 Lecture 7: GPU architecture and CUDA Programming](https://www.youtube.com/watch?v=qQTDF0CBoxE) | [h1](weeks/h1/README.md) |
| [CS149 Lecture 10: Efficiently Evaluating DNNs on GPUs](https://www.youtube.com/watch?v=qbKtU0X6-WU) | [h1](weeks/h1/README.md) |
| [CS149 Lecture 18: Hardware Specialization](https://www.youtube.com/watch?v=2tAb3EgyjNw) | [h1](weeks/h1/README.md), [h7](weeks/h7/README.md) |
| [CS149 Lecture 19: Accessing Memory + Course Wrap Up (stretch)](https://www.youtube.com/watch?v=J7v_ubArrno) | [h1](weeks/h1/README.md) |
| [GPU MODE Lecture 8: CUDA Performance Checklist](https://www.youtube.com/watch?v=SGhfUhlowB4) | [h1](weeks/h1/README.md), [h4](weeks/h4/README.md) |
| [AWS re:Invent 2025 AIM3335: AWS Trn3 UltraServers (free alternative to the internal time-box)](https://www.youtube.com/watch?v=c_1FhdXNUSE) | [h1](weeks/h1/README.md), [h7](weeks/h7/README.md) |
| [NVIDIA GTC 2021 S31151: How GPU Computing Works (free alternative to the internal time-box)](https://www.nvidia.com/en-us/on-demand/session/gtcspring21-s31151/) | [h1](weeks/h1/README.md) |
| [AWS re:Invent 2024 CMP333: AWS Trainium2 for breakthrough AI training and inference performance (stretch)](https://www.youtube.com/watch?v=Bteba8KLeGc) | [h1](weeks/h1/README.md) |
| [DLSys Lecture 1 - Introduction and Logistics (2022 recording)](https://www.youtube.com/watch?v=ftP5HeOvsI0) | [h2](weeks/h2/README.md) |
| [DLSys Lecture 2 - ML Refresher / Softmax Regression (2022 recording)](https://www.youtube.com/watch?v=MlivXhZFbNA) | [h2](weeks/h2/README.md) |
| [DLSys Lecture 3 (Part I) - Manual Neural Networks (2022 recording)](https://www.youtube.com/watch?v=OyrqSYJs7NQ) | [h2](weeks/h2/README.md) |
| [DLSys Lecture 3 (Part II) - Manual Neural Networks (2022 recording)](https://www.youtube.com/watch?v=JLg1HkzDsKI) | [h2](weeks/h2/README.md) |
| [DLSys Lecture 4 - Automatic Differentiation (2022 recording)](https://www.youtube.com/watch?v=56WUlMEeAuA) | [h2](weeks/h2/README.md) |
| [DLSys Lecture 5 - Automatic Differentiation Implementation (2022 recording)](https://www.youtube.com/watch?v=cNADlHfHQHg) | [h2](weeks/h2/README.md) |
| [DLSys Lecture 7 - Neural Network Abstractions (2022 recording)](https://www.youtube.com/watch?v=fzKNkS_5E6U) | [h3](weeks/h3/README.md) |
| [DLSys Lecture 8 - Neural Network Library Implementation (2022 recording)](https://www.youtube.com/watch?v=uB81vGRrH0c) | [h3](weeks/h3/README.md) |
| [DLSys Lecture 9 - Normalization and Regularization (2022 recording)](https://www.youtube.com/watch?v=ky7qiKyZmnE) | [h3](weeks/h3/README.md) |
| [DLSys Lecture 11 - Hardware Acceleration (2022 recording)](https://www.youtube.com/watch?v=es6s6T1bTtI) | [h3](weeks/h3/README.md) |
| [DLSys Lecture 12 - GPU Acceleration (2022 recording)](https://www.youtube.com/watch?v=jYCxVirq4d0) | [h3](weeks/h3/README.md) |
| [DLSys Lecture 13 - Hardware Acceleration Implementation (2022 recording)](https://www.youtube.com/watch?v=XdhUZRXA7fg) | [h3](weeks/h3/README.md) |
| [DLSys Lecture 14 - Implementing Convolutions (2022 recording, stretch)](https://www.youtube.com/watch?v=7kclgMIcMq0) | [h3](weeks/h3/README.md) |
| [GPU MODE Lecture 1: How to profile CUDA kernels in PyTorch](https://www.youtube.com/watch?v=LuhJEEJQgUM) | [h4](weeks/h4/README.md) |
| [GPU MODE Lecture 2: Ch 1-3 PMPP book](https://www.youtube.com/watch?v=NQ-0D5Ti2dc) | [h4](weeks/h4/README.md) |
| [GPU MODE Lecture 3: Getting Started With CUDA for Python Programmers](https://www.youtube.com/watch?v=4sgKnKbR-WE) | [h4](weeks/h4/README.md) |
| [GPU MODE Lecture 4: Compute and Memory Basics](https://www.youtube.com/watch?v=lTmYrKwjSOU) | [h4](weeks/h4/README.md) |
| [GPU MODE Lecture 5: Going Further with CUDA for Python Programmers](https://www.youtube.com/watch?v=wVsR-YhaHlM) | [h4](weeks/h4/README.md) |
| [GPU MODE Lecture 9: Reductions](https://www.youtube.com/watch?v=09wntC6BT5o) | [h4](weeks/h4/README.md) |
| [GPU MODE Lecture 16: On Hands Profiling (free alternative to the internal time-box)](https://www.youtube.com/watch?v=SKV6kDk1s94) | [h4](weeks/h4/README.md) |
| [GPU MODE Lecture 37: Introduction to SASS and GPU Microarchitecture (stretch)](https://www.youtube.com/watch?v=we3i5VuoPWk) | [h4](weeks/h4/README.md), [h5](weeks/h5/README.md) |
| [GPU MODE Lecture 45: Outperforming cuBLAS on H100 (Pranjal Shankhdhar)](https://www.youtube.com/watch?v=ErTmTCRP1_U) | [h5](weeks/h5/README.md) |
| [GPU MODE Lecture 23: Tensor Cores (Vijay Thakkar, Pradeep Ramani)](https://www.youtube.com/watch?v=hQ9GPnV0-50) | [h5](weeks/h5/README.md) |
| [GPU MODE Lecture 57: CuTe (Cris Cecka)](https://www.youtube.com/watch?v=vzUhbDO_0qk) | [h5](weeks/h5/README.md) |
| [GPU MODE Lecture 75: GPU Programming Fundamentals + ThunderKittens](https://www.youtube.com/watch?v=Cl2B_hmg4gA) | [h5](weeks/h5/README.md) |
| [GPU MODE: Learning CUTLASS the hard way (Kapil Sharma, 2026)](https://www.youtube.com/watch?v=_ZOK0WmGm7o) | [h5](weeks/h5/README.md) |
| [GPU MODE Lecture 36: CUTLASS and Flash Attention 3 (stretch)](https://www.youtube.com/watch?v=JwUcZwPOCpA) | [h5](weeks/h5/README.md), [h6](weeks/h6/README.md) |
| [GPU MODE Lecture 103: Fundamentals of CuTe Layout Algebra (stretch)](https://www.youtube.com/watch?v=MVh_guNbWMA) | [h5](weeks/h5/README.md) |
| [GPU MODE Lecture 14: Practitioners Guide to Triton](https://www.youtube.com/watch?v=DdTsX6DQk24) | [h6](weeks/h6/README.md) |
| [GPU MODE Lecture 29: Triton Internals](https://www.youtube.com/watch?v=njgow_zaJMw) | [h6](weeks/h6/README.md) |
| [GPU MODE Lecture 12: Flash Attention](https://www.youtube.com/watch?v=zEuwuCTEf_0) | [h6](weeks/h6/README.md) |
| [Optimizing attention for modern hardware - Tri Dao](https://www.youtube.com/watch?v=cPwt1Y10gjI) | [h6](weeks/h6/README.md) |
| [FlashAttention-4 by Ted Zadouri x GPU MODE](https://www.youtube.com/watch?v=kPKKvBqQoFI) | [h6](weeks/h6/README.md) |
| [Phil Tillet and Thomas Raoux: Triton Today and Beyond](https://www.youtube.com/watch?v=FgesnWaMoZ4) | [h6](weeks/h6/README.md) |
| [GPU MODE Lecture 80: How FlashAttention 4 Works (free alternative to the internal time-box)](https://www.youtube.com/watch?v=VPslgC9piIw) | [h6](weeks/h6/README.md) |
| [GPU MODE Lecture 18: Fusing Kernels (stretch)](https://www.youtube.com/watch?v=m6BSREnQ84U) | [h6](weeks/h6/README.md) |
| [GPU MODE Lecture 124: Helion High-Level Kernel Programming Meets Agents and Megakernels (stretch)](https://www.youtube.com/watch?v=5WoxAhvhJuU) | [h6](weeks/h6/README.md) |
| [Dave Patterson, Evaluation of the Tensor Processing Unit (UC Berkeley EECS Colloquium, 2017)](https://www.youtube.com/watch?v=fhHAArxwzvQ) | [h7](weeks/h7/README.md) |
| [Onur Mutlu, Computer Architecture Lecture 28: Systolic Array Architectures (ETH Zurich, Fall 2025)](https://www.youtube.com/watch?v=jll-Xc9Gpnw) | [h7](weeks/h7/README.md) |
| [Yu-Hsin Chen, Design for Highly Flexible and Energy-Efficient Deep Neural Network Accelerators](https://www.youtube.com/watch?v=brhOo-_7NS4) | [h7](weeks/h7/README.md) |
| [AWS, How to Build High-Performance Kernels on AWS Trainium](https://www.youtube.com/watch?v=rtOYVvP1H74) | [h7](weeks/h7/README.md) |
| [AWS re:Invent 2025 AIM414, Performance engineering on Neuron: How to optimize your LLM with NKI](https://www.youtube.com/watch?v=e09mW8e8G-s) | [h7](weeks/h7/README.md) |
| [Hot Chips 2025, Session 8: Machine Learning 2 (Ironwood talk)](https://www.youtube.com/watch?v=Zy3LfsAxc64) | [h7](weeks/h7/README.md) |
| [neuralkian, How to Scale Your Model Series Part 2](https://www.youtube.com/watch?v=8efmLH1jVPA) | [h7](weeks/h7/README.md) |
| [AWS re:Invent 2026, Technical Innovations Keynote (00:29:22-00:48:11)](https://www.youtube.com/watch?v=0wajYQ2eZGA) | [h7](weeks/h7/README.md) |
| [MIT 6.5940 Lecture 19: Distributed Training (Part I)](https://www.youtube.com/watch?v=pU6l6sDQ_SA) | [h8](weeks/h8/README.md) |
| [MIT 6.5940 Lecture 22: Distributed Training (Part II)](https://www.youtube.com/watch?v=W0acduQHHjY) | [h8](weeks/h8/README.md) |
| [MIT 6.5940 Lecture 3: Pruning and Sparsity (Part I)](https://www.youtube.com/watch?v=47nNIPj3B98) | [h8](weeks/h8/README.md) |
| [MIT 6.5940 Lecture 4: Pruning and Sparsity (Part II)](https://www.youtube.com/watch?v=y-WU7PVj0cg) | [h8](weeks/h8/README.md) |
| [GPU MODE Lecture 17: GPU Collective Communication (NCCL)](https://www.youtube.com/watch?v=T22e3fgit-A) | [h8](weeks/h8/README.md) |
| [GPU MODE Lecture 11: Sparsity](https://www.youtube.com/watch?v=mGDnOLcfE8g) | [h8](weeks/h8/README.md) |
| [GPU MODE Lecture 113: Every Microsecond Matters](https://www.youtube.com/watch?v=J7-uvBSG7ho) | [h8](weeks/h8/README.md) |
| [GPU MODE Lecture 48: The Ultra Scale Playbook (free alternative to the internal time-box, 1:32:11-2:33:23)](https://www.youtube.com/watch?v=1E8GDR8QXKw) | [h8](weeks/h8/README.md) |

---

<a id="s4"></a>

## 4. 🏢 Amazon-internal

Everything here needs the Amazon VPN or Midway, and every item is one a week assigns. Each internal item has a free public alternative in its week's README. Internal links never appear in code, tests or manifests that tests read.

### 4.1 Machine Learning University (MLU) courses

Self-paced courses on the MLU portal. Only the courses the weeks assign are listed; the MLU catalog changes, so search the portal for the code.

| Code | Course (what to do) | Weeks |
|---|---|---|
| 🏢 MATH | [MLU Mathematical Fundamentals for Machine Learning (MATH): lecture 1, plus the least-squares, PCA and gradient-descent material](https://portal.mlu.aws.dev/courses/technique-math/) | [w01](weeks/w01/README.md), [w02](weeks/w02/README.md) |
| 🏢 AGRAG | [MLU Agentic AI: Retrieval-Augmented Generation (AGRAG)](https://portal.mlu.aws.dev/courses/agrag/) | [w20](weeks/w20/README.md) |
| 🏢 BUILD | [MLU Building Generative AI Applications on Amazon Bedrock (BUILD)](https://portal.mlu.aws.dev/courses/build/) | [w20](weeks/w20/README.md) |
| 🏢 AGAPP | [MLU: Agentic AI Applications: From Concept to Code (AGAPP)](https://portal.mlu.aws.dev/courses/agapp/) | [w21](weeks/w21/README.md) |
| 🏢 AGCON | [MLU: Agentic AI: Context Management (AGCON)](https://portal.mlu.aws.dev/courses/agcon/) | [w21](weeks/w21/README.md) |
| 🏢 AGMAC | [MLU: Agentic AI: Multi-Agent Collaboration (AGMAC)](https://portal.mlu.aws.dev/courses/agmac/) | [w21](weeks/w21/README.md) |
| 🏢 LEVAL | [MLU Large Language Models Evaluation (LEVAL)](https://portal.mlu.aws.dev/courses/leval/) | [w22](weeks/w22/README.md) |
| 🏢 OPTIM | [MLU Optimizing Generative AI Applications on Amazon Bedrock (OPTIM): prompt caching and model routing](https://portal.mlu.aws.dev/courses/optim/) | [w23](weeks/w23/README.md) |
| 🏢 LLMOP | [MLU Operationalizing Generative AI with LLMOps (LLMOP): 2 h theory time-box; labs are stretch](https://portal.mlu.aws.dev/courses/operationalizing-gen-ai-llmops/) | [w24](weeks/w24/README.md) |

The MLU *Accelerated* Tabular, Computer Vision and NLP courses and the *Fine Tuning LLMs* workshop that the original guide listed have been retired. The current equivalents the weeks use are the MLU lecture recordings and tech talks below (decision trees and ensembles, deep learning, NLP, fine-tuning on Bedrock, distillation, scaling laws).

### 4.2 MLU lecture recordings and tech talks (Broadcast)

| Recording | Weeks |
|---|---|
| 🏢 [MLU MATH Lecture 1: Operations with matrices (recorded segment)](https://broadcast.amazon.com/videos/1343825) | [w01](weeks/w01/README.md) |
| 🏢 [MLU Deep Learning 2, Lecture 2: modern CNN architectures (recording)](https://broadcast.amazon.com/videos/610162) | [w05](weeks/w05/README.md) |
| 🏢 [Broadcast: MLU NLP1 - Lecture 3 (recurrent neural networks for text)](https://broadcast.amazon.com/videos/609902) | [w06](weeks/w06/README.md) |
| 🏢 [MLU Tech Talk: Beyond Bigger, the evolution of scaling laws and LLMs (time-box: about minutes 35-65, Kaplan through Chinchilla)](https://broadcast.amazon.com/videos/1461777) | [w11](weeks/w11/README.md) |
| 🏢 [MLU Tech Talk: Fine-tuning LLMs on Amazon Bedrock](https://broadcast.amazon.com/videos/995450) | [w13](weeks/w13/README.md) |
| 🏢 [MLU: Reinforcement Learning (RL) - Lecture 4](https://broadcast.amazon.com/videos/606835) | [w14](weeks/w14/README.md) |
| 🏢 [MLU Tech Talk: Look Ma, I shrunk BERT (Knowledge Distillation), 1.5 h time-box](https://broadcast.amazon.com/videos/1003400) | [w17](weeks/w17/README.md) |

### 4.3 Broadcast talks

| Talk | Weeks |
|---|---|
| 🏢 [Broadcast: Statistics for BIEs - A/B Testing (stretch)](https://broadcast.amazon.com/videos/283924) | [w02](weeks/w02/README.md) |
| 🏢 [Broadcast: [Session-2] Weblab: Statistics, In-flight experiments, APT vocabulary (stretch)](https://broadcast.amazon.com/videos/2143547) | [w02](weeks/w02/README.md) |
| 🏢 [Broadcast: Decision Trees and Ensemble Models - Lecture 5 (boosting, 1 h time-box)](https://broadcast.amazon.com/videos/611476) | [w03](weeks/w03/README.md) |
| 🏢 [Broadcast: Decision Trees and Ensemble Models - Lecture 3, bagging and random forests (stretch)](https://broadcast.amazon.com/videos/611467) | [w03](weeks/w03/README.md) |
| 🏢 [Broadcast: Decision Trees and Ensemble Models - Lecture 4, forest proximities and feature importance (stretch)](https://broadcast.amazon.com/videos/611472) | [w03](weeks/w03/README.md) |
| 🏢 [Broadcast: Foundation Models for Tabular and Time Series Data with AutoGluon](https://broadcast.amazon.com/videos/2175933) | [w03](weeks/w03/README.md) |
| 🏢 [Broadcast: Artificial Neural Networks (introductory lecture)](https://broadcast.amazon.com/videos/682948) | [w04](weeks/w04/README.md) |
| 🏢 [Broadcast: Vizier Biweely Knowledge Sharing - Traditional NLP Embeddings CBOW/Word2Vec](https://broadcast.amazon.com/videos/1715737) | [w06](weeks/w06/README.md) |
| 🏢 [Broadcast: [Friday Learning] Embeddings and a quick tour from word2vec to Transformer and BERT](https://broadcast.amazon.com/videos/745134) | [w06](weeks/w06/README.md) |
| 🏢 [Broadcast: Transformer Architecture Fundamentals Explained (optional, stretch)](https://broadcast.amazon.com/videos/1869834) | [w07](weeks/w07/README.md) |
| 🏢 [Broadcast: Demystifying Modern LLM Pretraining (PoA talk, 1 h time-box)](https://broadcast.amazon.com/videos/2034787) | [w08](weeks/w08/README.md), [w09](weeks/w09/README.md) |
| 🏢 [Broadcast: DEX AI LLM Knowledge Sharing, Learnings on Tokenization and Embedding (optional)](https://broadcast.amazon.com/videos/1472688) | [w08](weeks/w08/README.md) |
| 🏢 [Reducing Communication Overhead in Muon (intern final presentation)](https://broadcast.amazon.com/videos/1734440) | [w09](weeks/w09/README.md) |
| 🏢 [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (author talk)](https://broadcast.amazon.com/videos/670513) | [w10](weeks/w10/README.md) |
| 🏢 [[AGI] Surviving large-scale model training: Tips n Tricks (stretch)](https://broadcast.amazon.com/videos/1480805) | [w10](weeks/w10/README.md) |
| 🏢 [Tutorial: Large Language Model Training (parallelism segment, stretch)](https://broadcast.amazon.com/videos/414654) | [w10](weeks/w10/README.md), [h8](weeks/h8/README.md) |
| 🏢 [PoA Talk: LLM Pre-Training Data Curation: A Symphony of Science, Engineering and Art! (first hour is the time-box)](https://broadcast.amazon.com/videos/1411011) | [w12](weeks/w12/README.md) |
| 🏢 [PoA Talk: Transforming Knowledge into Wisdom: Rufus and The Art of LLM Post-Training](https://broadcast.amazon.com/videos/1499366) | [w13](weeks/w13/README.md) |
| 🏢 [Reinforcement Learning by Xiang He](https://broadcast.amazon.com/videos/1706977) | [w14](weeks/w14/README.md) |
| 🏢 [PPO and GRPO Overview](https://broadcast.amazon.com/videos/1443507) | [w14](weeks/w14/README.md) |
| 🏢 [Broadcast: LLM Informational Series - Reward Model & Learning from Human Feedback](https://broadcast.amazon.com/videos/944584) | [w15](weeks/w15/README.md) |
| 🏢 [Broadcast: Direct Preference Optimization](https://broadcast.amazon.com/videos/955261) | [w15](weeks/w15/README.md) |
| 🏢 [Developing and Optimizing the Nova 2.0 Foundation Models with Reinforcement Learning](https://broadcast.amazon.com/videos/1805263) | [w16](weeks/w16/README.md) |
| 🏢 [AIM119: Under the Hood: The Advanced Science of Model Distillation in Amazon Bedrock](https://broadcast.amazon.com/videos/1519778) | [w17](weeks/w17/README.md) |
| 🏢 [British Science Time: Scalable Diffusion Models with Transformers (recording)](https://broadcast.amazon.com/videos/1157425) | [w18](weeks/w18/README.md) |
| 🏢 [AIM123: Diffusion Transformers on Trainium and Inferentia (recording)](https://broadcast.amazon.com/videos/1519787) | [w18](weeks/w18/README.md) |
| 🏢 [PoA Talk: Generative AI Using Diffusion Models (recording, stretch)](https://broadcast.amazon.com/videos/824040) | [w18](weeks/w18/README.md) |
| 🏢 [Amazon Nova Canvas and Reel 101 Workshop (recording, stretch)](https://broadcast.amazon.com/videos/1461468) | [w18](weeks/w18/README.md) |
| 🏢 [Image and Video Generation with Large Language Model for Amazon AGI (recording, stretch)](https://broadcast.amazon.com/videos/1321979) | [w18](weeks/w18/README.md) |
| 🏢 [Broadcast: PoA Talk, From RAGs to Riches: Retrieval Augmented Generation for Everyone](https://broadcast.amazon.com/videos/1042782) | [w20](weeks/w20/README.md) |
| 🏢 [Broadcast: Week 4 - Retrieval-Augmented Generation](https://broadcast.amazon.com/videos/1968275) | [w20](weeks/w20/README.md) |
| 🏢 [Broadcast: Tool Design & MCP Integration](https://broadcast.amazon.com/videos/2155963) | [w21](weeks/w21/README.md) |
| 🏢 [Broadcast: ReAct: Synergizing Reasoning and Acting in Language Models](https://broadcast.amazon.com/videos/1738592) | [w21](weeks/w21/README.md) |
| 🏢 [Broadcast: Augmented Language Modelling (REALM and Toolformer)](https://broadcast.amazon.com/videos/908504) | [w21](weeks/w21/README.md) |
| 🏢 [What Do LLM-Judge Scores Mean? Three Principles from Production Evaluators (AAIS 2026 oral)](https://broadcast.amazon.com/videos/2226958) | [w22](weeks/w22/README.md) |
| 🏢 [From Decomposition to Disagreement: Research Insights on LLM as a Judge](https://broadcast.amazon.com/videos/2160988) | [w22](weeks/w22/README.md) |
| 🏢 [2024 AMLC Tutorial: Practical Guide to Accelerating LLM Inference with Speculative Decoding](https://broadcast.amazon.com/videos/1313373) | [w23](weeks/w23/README.md) |
| 🏢 [Knowledge Sharing: Paged Tensor (stretch)](https://broadcast.amazon.com/videos/1228270) | [w23](weeks/w23/README.md) |
| 🏢 [Broadcast AIML216: Building a Unified, AWS-Native Monitoring Architecture for GenAI and Predictive ML on SageMakerAI (stretch)](https://broadcast.amazon.com/videos/1906165) | [w24](weeks/w24/README.md) |
| 🏢 [Ron Diamant, Understand peak performance of Trn1 (Part 1)](https://broadcast.amazon.com/videos/610942) | [h1](weeks/h1/README.md) |
| 🏢 [Ron Diamant, Understand peak performance of Trn1 (Part 2) (stretch)](https://broadcast.amazon.com/videos/632205) | [h1](weeks/h1/README.md) |
| 🏢 [Rethinking Machine-Learning acceleration with Inferentia & Trainium (stretch)](https://broadcast.amazon.com/videos/345486) | [h1](weeks/h1/README.md) |
| 🏢 [Session 2: Trainium Architecture Overview and Deep Dive w/ Ron Diamant (stretch)](https://broadcast.amazon.com/videos/535026) | [h1](weeks/h1/README.md), [h7](weeks/h7/README.md) |
| 🏢 [Broadcast: Graph-level auto differentiation](https://broadcast.amazon.com/videos/302931) | [h2](weeks/h2/README.md) |
| 🏢 [Broadcast: Automatic Differentiation on Low-level Statements](https://broadcast.amazon.com/videos/473901) | [h2](weeks/h2/README.md) |
| 🏢 [Broadcast: Introduction to the internals of ML frameworks (with the example of PyTorch)](https://broadcast.amazon.com/videos/1379661) | [h3](weeks/h3/README.md) |
| 🏢 [Broadcast: HPC07: Going Native- PyTorch on Trainium with Neuron](https://broadcast.amazon.com/videos/1893545) | [h3](weeks/h3/README.md) |
| 🏢 [Broadcast: Advanced PyTorch](https://broadcast.amazon.com/videos/672181) | [h3](weeks/h3/README.md) |
| 🏢 [TFC NVIDIA Nsight Systems GPU Profiling, All Hands Meeting, 2023-05-09 (time-box)](https://broadcast.amazon.com/videos/773285) | [h4](weeks/h4/README.md) |
| 🏢 [Broadcast: Nvidia Hopper Architecture](https://broadcast.amazon.com/videos/694005) | [h5](weeks/h5/README.md), [h6](weeks/h6/README.md) |
| 🏢 [Flash attention and its application in lmi_dist, vllm, lightLLM (internal time-box)](https://broadcast.amazon.com/videos/916049) | [h6](weeks/h6/README.md) |
| 🏢 [OpenAI Triton Compiler (stretch)](https://broadcast.amazon.com/videos/726661) | [h6](weeks/h6/README.md) |
| 🏢 [Broadcast: NKI Bootcamp, May 2026: TRN2/3 Hardware Deep Dive](https://broadcast.amazon.com/videos/1940147) | [h7](weeks/h7/README.md) |
| 🏢 [Broadcast: NKI Bootcamp, May 2026: Writing your first functional Kernel](https://broadcast.amazon.com/videos/1940091) | [h7](weeks/h7/README.md) |
| 🏢 [Broadcast: Programming with Neuron Kernel Interface (NKI)](https://broadcast.amazon.com/videos/1323744) | [h7](weeks/h7/README.md) |
| 🏢 [Broadcast: Introduction to Neuron Distributed (1 h time-box)](https://broadcast.amazon.com/videos/821295) | [h8](weeks/h8/README.md) |
| 🏢 [Broadcast: Distributed Training for Large Scale Language Model (Megatron pairing)](https://broadcast.amazon.com/videos/490484) | [h8](weeks/h8/README.md) |
| 🏢 [Broadcast: Distributed Training with Apache MXNet using Horovod (Horovod pairing)](https://broadcast.amazon.com/videos/124022) | [h8](weeks/h8/README.md) |
| 🏢 [Broadcast: Distributed Training Optimizations in Practice (stretch)](https://broadcast.amazon.com/videos/765831) | [h8](weeks/h8/README.md) |
| 🏢 [Broadcast: [EOI Talk] Collective Communication using SBUF RAW (stretch)](https://broadcast.amazon.com/videos/2031715) | [h8](weeks/h8/README.md) |

### 4.4 Reading-group recordings

Paper walkthroughs from internal reading groups. Most pair with a deep paper in [section 8](#s8).

| Recording | Weeks |
|---|---|
| 🏢 [Broadcast: [a9mlrg] Greedy Function Approximation: A Gradient Boosting Machine](https://broadcast.amazon.com/videos/297973) | [w03](weeks/w03/README.md) |
| 🏢 [AGI M* Reading Group: Cautious Weight Decay (recording)](https://broadcast.amazon.com/videos/1744023) | [w05](weeks/w05/README.md) |
| 🏢 [Broadcast: Attention is all you need, a paper walkthrough (paper-guide pairing)](https://broadcast.amazon.com/videos/1998793) | [w07](weeks/w07/README.md) |
| 🏢 [Broadcast: Alex presents Byte Latent Transformer (reading group, optional)](https://broadcast.amazon.com/videos/1418267) | [w08](weeks/w08/README.md) |
| 🏢 [Broadcast: Language Models are Unsupervised Multitask Learners (reading group, optional)](https://broadcast.amazon.com/videos/870493) | [w08](weeks/w08/README.md) |
| 🏢 [Reading group: Logarithmic-time Schedules for Scaling Language Models with Momentum (stretch)](https://broadcast.amazon.com/videos/1870930) | [w09](weeks/w09/README.md) |
| 🏢 [DeepSeek-V3: A Breakthrough in Efficient LLM Training and Inference (reading group)](https://broadcast.amazon.com/videos/1442660) | [w11](weeks/w11/README.md) |
| 🏢 [Reading group Session 21: RoFormer](https://broadcast.amazon.com/videos/867468) | [w11](weeks/w11/README.md) |
| 🏢 [Data Constrained Scaling Law, Super-collapse (reading group)](https://broadcast.amazon.com/videos/1646778) | [w11](weeks/w11/README.md) |
| 🏢 [DataComp-LM: In search of the next generation of training sets for language models (paper presentation, optional)](https://broadcast.amazon.com/videos/1215763) | [w12](weeks/w12/README.md) |
| 🏢 [Paper Reading: Parameter-efficient fine-tuning with a spotlight on LoRA (stretch)](https://broadcast.amazon.com/videos/717860) | [w13](weeks/w13/README.md) |
| 🏢 [Broadcast: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (reading group)](https://broadcast.amazon.com/videos/1066631) | [w15](weeks/w15/README.md) |
| 🏢 [Broadcast: RAM reading group: InstructGPT and RL for NLP](https://broadcast.amazon.com/videos/753238) | [w15](weeks/w15/README.md) |
| 🏢 [Broadcast: Instruct GPT paper reading](https://broadcast.amazon.com/videos/724414) | [w15](weeks/w15/README.md) |
| 🏢 [SageMaker Reading Group Feb 21, 2025: DeepSeek V3/R1 (post-training)](https://broadcast.amazon.com/videos/1443629) | [w16](weeks/w16/README.md) |
| 🏢 [Distributed Training Reading Group Aug 8 - Llama 3.1](https://broadcast.amazon.com/videos/1246526) | [w17](weeks/w17/README.md) |
| 🏢 [Knowledge Distillation from Closed-Source LLMs (LMAI Reading Group, February 2024)](https://broadcast.amazon.com/videos/1063150) | [w17](weeks/w17/README.md) |
| 🏢 [Weekly Research Reading Group: RL for diffusion and flow models (recording, stretch)](https://broadcast.amazon.com/videos/1864245) | [w18](weeks/w18/README.md) |
| 🏢 [Generative AI Reading Group Session 39: Qwen-VL, Qwen2-VL (recording)](https://broadcast.amazon.com/videos/2254554) | [w19](weeks/w19/README.md) |
| 🏢 [PARS ML Reading Group: Learning Transferable Visual Models From Natural Language Supervision (recording)](https://broadcast.amazon.com/videos/285999) | [w19](weeks/w19/README.md) |
| 🏢 [Reading group: An Image is Worth 16x16 Words (recording, stretch)](https://broadcast.amazon.com/videos/302339) | [w19](weeks/w19/README.md) |
| 🏢 [Neuron Data Science book club, Part 1 - Introduction and the roofline model](https://broadcast.amazon.com/videos/1490601) | [h1](weeks/h1/README.md) |
| 🏢 [Broadcast channel: Distributed Training Reading Group (stretch)](https://broadcast.amazon.com/channels/61636) | [h8](weeks/h8/README.md) |

### 4.5 Internal wikis

| Wiki | Weeks |
|---|---|
| 🏢 [Wiki: LLM Inference Engine KnowledgeSharing (CUDA reading list)](https://w.amazon.com/bin/view/Alexa/MLX/LLMInferenceEngine/KnowledgeSharing) | [h5](weeks/h5/README.md) |
| 🏢 [Wiki: Neuron Kernel Interface (NKI)](https://w.amazon.com/bin/view/AWS/Neuron/NKI) | [h7](weeks/h7/README.md) |

---

<a id="s5"></a>

## 5. 📓 Notebooks, repos and tools

**Tip:** open any GitHub notebook in Colab by replacing `github.com/` with `colab.research.google.com/github/` in its URL. Code-reading files are pinned to a commit so line numbers in the notes stay right.

### 5.1 Repos, notebooks and code-reading files (all 🆓)

| Repo or file | Weeks |
|---|---|
| [Geron, handson-ml3: tools_numpy notebook](https://github.com/ageron/handson-ml3/blob/main/tools_numpy.ipynb) | [w01](weeks/w01/README.md) |
| [Geron, handson-ml3: math_linear_algebra notebook](https://github.com/ageron/handson-ml3/blob/main/math_linear_algebra.ipynb) | [w01](weeks/w01/README.md) |
| [Geron, handson-ml3: math_differential_calculus notebook](https://github.com/ageron/handson-ml3/blob/main/math_differential_calculus.ipynb) | [w01](weeks/w01/README.md) |
| [scikit-learn 1.9.1 sklearn/decomposition/_pca.py (code reading)](https://github.com/scikit-learn/scikit-learn/blob/866c0f51e7560ef0303cbcc5f159df5382ea9e3f/sklearn/decomposition/_pca.py#L481-L694) | [w01](weeks/w01/README.md) |
| [scikit-learn 1.9.1 sklearn/naive_bayes.py (code reading)](https://github.com/scikit-learn/scikit-learn/blob/866c0f51e7560ef0303cbcc5f159df5382ea9e3f/sklearn/naive_bayes.py#L811-L937) | [w02](weeks/w02/README.md) |
| [handson-ml3: 02_end_to_end_machine_learning_project notebook](https://github.com/ageron/handson-ml3/blob/main/02_end_to_end_machine_learning_project.ipynb) | [w03](weeks/w03/README.md) |
| [handson-ml3: 05_support_vector_machines notebook](https://github.com/ageron/handson-ml3/blob/main/05_support_vector_machines.ipynb) | [w03](weeks/w03/README.md) |
| [handson-ml3: 06_decision_trees notebook](https://github.com/ageron/handson-ml3/blob/main/06_decision_trees.ipynb) | [w03](weeks/w03/README.md) |
| [handson-ml3: 07_ensemble_learning_and_random_forests notebook](https://github.com/ageron/handson-ml3/blob/main/07_ensemble_learning_and_random_forests.ipynb) | [w03](weeks/w03/README.md) |
| [handson-ml3: 09_unsupervised_learning notebook](https://github.com/ageron/handson-ml3/blob/main/09_unsupervised_learning.ipynb) | [w03](weeks/w03/README.md) |
| [scikit-learn 1.9.1 splitting.pyx: find_node_split and the left-to-right scan (code reading)](https://github.com/scikit-learn/scikit-learn/blob/866c0f51e7560ef0303cbcc5f159df5382ea9e3f/sklearn/ensemble/_hist_gradient_boosting/splitting.pyx#L426-L737) | [w03](weeks/w03/README.md) |
| [scikit-learn 1.9.1 splitting.pyx: _split_gain, _loss_from_value and compute_node_value (code reading)](https://github.com/scikit-learn/scikit-learn/blob/866c0f51e7560ef0303cbcc5f159df5382ea9e3f/sklearn/ensemble/_hist_gradient_boosting/splitting.pyx#L1089-L1198) | [w03](weeks/w03/README.md) |
| [AutoGluon 1.6.0 release notes](https://github.com/autogluon/autogluon/releases/tag/v1.6.0) | [w03](weeks/w03/README.md) |
| [karpathy/micrograd](https://github.com/karpathy/micrograd) | [w04](weeks/w04/README.md) |
| [Karpathy, microgpt (gist)](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95) | [w04](weeks/w04/README.md) |
| [PyTorch v2.15.0 torch/nn/init.py (code reading)](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/nn/init.py#L173-L245) | [w04](weeks/w04/README.md) |
| [PyTorch v2.15.0 torch/nn/modules/linear.py reset_parameters (code reading)](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/nn/modules/linear.py#L117-L128) | [w04](weeks/w04/README.md) |
| [UDL chapter 7 notebooks](https://github.com/udlbook/udlbook/tree/main/Notebooks/Chap07) | [w04](weeks/w04/README.md) |
| [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero): Notebooks for each Zero to Hero lecture (*extra*) | [w04](weeks/w04/README.md), [w05](weeks/w05/README.md), [w06](weeks/w06/README.md), [w07](weeks/w07/README.md) |
| [cifar10-airbench legacy/airbench94.py at commit 4c1b6d1 (code reading and build reference)](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/legacy/airbench94.py) | [w05](weeks/w05/README.md) |
| [karpathy/makemore](https://github.com/karpathy/makemore) · [nanoGPT](https://github.com/karpathy/nanoGPT): Reference code for the makemore and GPT lectures (*extra*) | [w05](weeks/w05/README.md), [w06](weeks/w06/README.md), [w07](weeks/w07/README.md) |
| [tmikolov/word2vec word2vec.c at commit 20c129a (code reading)](https://github.com/tmikolov/word2vec/blob/20c129af10659f7c50e86e3be406df663beff438/word2vec.c) | [w06](weeks/w06/README.md) |
| [nanoGPT model.py at commit 3adf61e (code reading)](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py) | [w07](weeks/w07/README.md) |
| [tiktoken 0.14.0 src/lib.rs (code reading)](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/src/lib.rs) | [w08](weeks/w08/README.md) |
| [tiktoken 0.14.0 tiktoken/core.py, encode (code reading)](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/tiktoken/core.py#L82-L136) | [w08](weeks/w08/README.md) |
| [OpenAI gpt-2 repository (released code and weights)](https://github.com/openai/gpt-2/tree/9b63575ef42771a015060c964af2c3da4cf7c8ab) | [w08](weeks/w08/README.md) |
| [nanoGPT model.py, GPT-2 scaled residual initialization](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py#L142-L145) | [w08](weeks/w08/README.md) |
| [Karpathy, minbpe exercise](https://github.com/karpathy/minbpe/blob/1acefe89412b20245db5a22d2a02001e547dc602/exercise.md) | [w08](weeks/w08/README.md) |
| [Byte Latent Transformer code (facebookresearch/blt)](https://github.com/facebookresearch/blt) | [w08](weeks/w08/README.md) |
| [karpathy/build-nanogpt at 6104ab1 (the video's code, one commit per step)](https://github.com/karpathy/build-nanogpt/tree/6104ab1b53920f6e2159749676073ff7d815c1fa) | [w09](weeks/w09/README.md) |
| [CS336 Assignment 1 leaderboard (stretch)](https://github.com/stanford-cs336/assignment1-basics-leaderboard) | [w09](weeks/w09/README.md) |
| [PyTorch 2.15.0 torch/optim/_muon.py (code reading)](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/optim/_muon.py) | [w09](weeks/w09/README.md) |
| [KellerJordan/modded-nanogpt at 4ea6b93 (the speed run)](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71) | [w09](weeks/w09/README.md) |
| [karpathy/llm.c](https://github.com/karpathy/llm.c): GPT-2 in raw C/CUDA (stretch) (*extra*) | [w09](weeks/w09/README.md), [h4](weeks/h4/README.md) |
| [CS336 lecture code](https://github.com/stanford-cs336/lectures) | [w10](weeks/w10/README.md) |
| [PyTorch 2.15.0 torch/distributed/optim/zero_redundancy_optimizer.py (code reading)](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/distributed/optim/zero_redundancy_optimizer.py) | [w10](weeks/w10/README.md) |
| [CS336 lecture slides (lectures 3, 4, 9, 11 at de53a9f)](https://github.com/stanford-cs336/lectures/tree/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e) | [w11](weeks/w11/README.md) |
| [DeepSeek-V3 inference/model.py at 9b4e978 (code reading)](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py) | [w11](weeks/w11/README.md) |
| [CS336 executable lecture 13 (lecture_13.py at de53a9f)](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_13.py) | [w12](weeks/w12/README.md) |
| [CS336 executable lecture 14 (lecture_14.py at de53a9f)](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_14.py) | [w12](weeks/w12/README.md) |
| [datatrove minhash.py at 1977fbb, v0.10.1 (code reading)](https://github.com/huggingface/datatrove/blob/1977fbb0f3c163d43cace334b073dda17fa3ef26/src/datatrove/pipeline/dedup/minhash.py) | [w12](weeks/w12/README.md) |
| [datatrove examples/fineweb.py at 1977fbb](https://github.com/huggingface/datatrove/blob/1977fbb0f3c163d43cace334b073dda17fa3ef26/examples/fineweb.py) | [w12](weeks/w12/README.md) |
| [datatrove releases (xxhash<4 pin in v0.10.0)](https://github.com/huggingface/datatrove/releases) | [w12](weeks/w12/README.md) |
| [google-research/deduplicate-text-datasets (ExactSubstr)](https://github.com/google-research/deduplicate-text-datasets) | [w12](weeks/w12/README.md) |
| [mlfoundations/dclm (DCLM code)](https://github.com/mlfoundations/dclm) | [w12](weeks/w12/README.md) |
| [TRL v1.19.0 trl/trainer/sft_trainer.py (code reading)](https://github.com/huggingface/trl/blob/39c749ed9ce139c594b4e8540fecd0b3cbcf19c9/trl/trainer/sft_trainer.py) | [w13](weeks/w13/README.md) |
| [PEFT v0.22.0 src/peft/tuners/lora/layer.py (stretch code reading)](https://github.com/huggingface/peft/blob/0ea6d9656692aacf3f2e996cb156bcdfeaa63963/src/peft/tuners/lora/layer.py) | [w13](weeks/w13/README.md) |
| [Qwen/Qwen2.5-0.5B (build base model)](https://huggingface.co/Qwen/Qwen2.5-0.5B) | [w13](weeks/w13/README.md) |
| [huggingface/smol-course](https://github.com/huggingface/smol-course) · [agents-course](https://github.com/huggingface/agents-course) · [notebooks](https://github.com/huggingface/notebooks): HF course notebooks (*extra*) | [w13](weeks/w13/README.md), [w21](weeks/w21/README.md) |
| [CleanRL cleanrl/ppo.py at fe8d8a0 (code reading)](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo.py) | [w14](weeks/w14/README.md) |
| [rl-baselines3-zoo PPO hyperparameters (LunarLander-v3) at d802099](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/hyperparams/ppo.yml) | [w14](weeks/w14/README.md) |
| [OpenRLHF openrlhf/models/loss.py at v0.12.0 (code reading)](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/models/loss.py) | [w15](weeks/w15/README.md) |
| [N+ implementation details code (summarize_from_feedback_details)](https://github.com/vwxyzjn/summarize_from_feedback_details) | [w15](weeks/w15/README.md) |
| [TRL v0.12.0 examples/scripts/reward_modeling.py (calibration settings)](https://github.com/huggingface/trl/blob/v0.12.0/examples/scripts/reward_modeling.py) | [w15](weeks/w15/README.md) |
| [verl core_algos.py at v0.10.0](https://github.com/verl-project/verl/blob/769b3e600203af5257caad7b7cdb4588b75e4e2e/verl/trainer/ppo/core_algos.py) | [w16](weeks/w16/README.md) |
| [CS336 Spring 2026, Lecture 12 code (lecture_12.py)](https://github.com/stanford-cs336/lectures/blob/main/lecture_12.py) | [w17](weeks/w17/README.md) |
| [nanochat README and speedrun leaderboard at commit 92d63d4](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/README.md) | [w17](weeks/w17/README.md) |
| [nanochat dev/LEADERBOARD.md at commit 92d63d4](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/dev/LEADERBOARD.md) | [w17](weeks/w17/README.md) |
| [nanochat scripts/chat_sft.py at commit 92d63d4 (code reading)](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/chat_sft.py) | [w17](weeks/w17/README.md) |
| [TorchCFM (conditional-flow-matching) CIFAR-10 example, pinned](https://github.com/atong01/conditional-flow-matching/tree/df912a8417e345a1aa2a141644963919e37c9a3a/examples/images/cifar10) | [w18](weeks/w18/README.md) |
| [diffusers scheduling_flow_match_euler_discrete.py at v0.43.0 (code reading)](https://github.com/huggingface/diffusers/blob/423ab90580b2847998591669b8326f47b6d14d8b/src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py) | [w18](weeks/w18/README.md) |
| [open_clip src/open_clip/loss.py at 24e9429 (code reading)](https://github.com/mlfoundations/open_clip/blob/24e9429471da1ceb45352c6ffd1596d8deb23dd7/src/open_clip/loss.py) | [w19](weeks/w19/README.md) |
| [stanford-futuredata/ColBERT colbert/modeling/colbert.py at cc4f3dc (code reading)](https://github.com/stanford-futuredata/ColBERT/blob/cc4f3dc91c0b45d2d08c251d9d95178285c65f1c/colbert/modeling/colbert.py) | [w20](weeks/w20/README.md) |
| [mini-swe-agent default agent loop at commit 04d809c](https://github.com/SWE-agent/mini-swe-agent/blob/04d809ceab9df28f9adaed044884180159172930/src/minisweagent/agents/default.py) | [w21](weeks/w21/README.md) |
| [EleutherAI lm-evaluation-harness v0.4.13 lm_eval/api/task.py (code reading)](https://github.com/EleutherAI/lm-evaluation-harness/blob/ddd67220430a2470529f25fd5c05a576ca1057a0/lm_eval/api/task.py#L1362-L1580) | [w22](weeks/w22/README.md) |
| [vLLM v0.35.0 scheduler.py, Scheduler.schedule (code reading)](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L735-L1073) | [w23](weeks/w23/README.md) |
| [vLLM v0.35.0 kv_cache_utils.py, hash_block_tokens (code reading)](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/kv_cache_utils.py#L747-L777) | [w23](weeks/w23/README.md) |
| [Qwen/Qwen3-8B (build baseline, BF16)](https://huggingface.co/Qwen/Qwen3-8B) | [w23](weeks/w23/README.md) |
| [RedHatAI/Qwen3-8B-FP8-dynamic (build, W8A8 FP8)](https://huggingface.co/RedHatAI/Qwen3-8B-FP8-dynamic) | [w23](weeks/w23/README.md) |
| [RedHatAI/Qwen3-8B-quantized.w4a16 (build, INT4 weights)](https://huggingface.co/RedHatAI/Qwen3-8B-quantized.w4a16) | [w23](weeks/w23/README.md) |
| [RedHatAI/Qwen3-8B-speculator.eagle3 (build, EAGLE-3 draft head)](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3) | [w23](weeks/w23/README.md) |
| [CMU MLiP Lab 9 starter repository (pinned)](https://github.com/aku134/mlip-lab-9/tree/556900e81b6983d53eaee58c878f23baee8c17dc) | [w24](weeks/w24/README.md) |
| [CMU MLiP Lab 8 starter repository (pinned, stretch)](https://github.com/VedikaAgarwal2003/mlip-lab8-monitoring/tree/818d82e65e813372313b1ffaf264dd92462fd22c) | [w24](weeks/w24/README.md) |
| [Evidently stattests at commit 34771fe (code reading)](https://github.com/evidentlyai/evidently/tree/34771fe41c08ca074d96a52aaf4a45cd640cbaf5/src/evidently/legacy/calculations/stattests) | [w24](weeks/w24/README.md) |
| [Made With ML at commit 3361aeb (stretch, loopback-only fixes in the README)](https://github.com/GokuMohandas/Made-With-ML/tree/3361aeb8ddfc2affdba9f545c978c38c85cee764) | [w24](weeks/w24/README.md) |
| [Triton python/triton/testing.py at 64ccfff (code reading)](https://github.com/triton-lang/triton/blob/64ccfff9e9bd39c5d7136d904e4671855cbe0438/python/triton/testing.py#L288-L358) | [h1](weeks/h1/README.md) |
| [Triton third_party/nvidia/backend/driver.py at 64ccfff (L2 flush)](https://github.com/triton-lang/triton/blob/64ccfff9e9bd39c5d7136d904e4671855cbe0438/third_party/nvidia/backend/driver.py#L400-L410) | [h1](weeks/h1/README.md) |
| [DLSys Lecture 5 notebook: automatic differentiation implementation](https://github.com/dlsyscourse/lecture5/blob/4b0984500eda94ed79b73c399a5bf87f0d9b0c01/5_automatic_differentiation_implementation.ipynb) | [h2](weeks/h2/README.md) |
| [PyTorch tools/autograd/derivatives.yaml at v2.15.0](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/tools/autograd/derivatives.yaml) | [h2](weeks/h2/README.md) |
| [DLSys Lecture 8 notebook: NN library implementation](https://github.com/dlsyscourse/lecture8/blob/ca9cfd9d7d9d185f3062db079c74a4fe990b0a95/8_nn_library_implementation.ipynb) | [h3](weeks/h3/README.md) |
| [DLSys Lecture 13 notebook: hardware acceleration implementation](https://github.com/dlsyscourse/lecture13/blob/4dc3485524b9997ab671b4c1f5fe1902c76b558b/14_hardware_acceleration_architecture_overview.ipynb) | [h3](weeks/h3/README.md) |
| [DLSys convolution implementation notebook (stretch)](https://github.com/dlsyscourse/public_notebooks/blob/5bdfa992c25189e2188042b85f9013748831ded2/convolution_implementation.ipynb) | [h3](weeks/h3/README.md) |
| [PyTorch c10/cuda/CUDACachingAllocator.cpp at v2.15.0](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp) | [h3](weeks/h3/README.md) |
| [GPU MODE lectures repository (slides and notebooks)](https://github.com/gpu-mode/lectures/tree/09a09b68a691f979e1add2d5b0c6955b245bef42) | [h4](weeks/h4/README.md), [h6](weeks/h6/README.md) |
| [NVIDIA cuda-samples reduction_kernel.cu (code reading)](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu) | [h4](weeks/h4/README.md) |
| [gpu-mode/reference-kernels](https://github.com/gpu-mode/reference-kernels): Kernel competition problems (*extra*) | [h4](weeks/h4/README.md), [h5](weeks/h5/README.md), [h6](weeks/h6/README.md) |
| [SGEMM_CUDA kernels at 5a7dcc5](https://github.com/siboehm/SGEMM_CUDA/tree/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels) | [h5](weeks/h5/README.md) |
| [fast.cu H100 matmul kernels at 2dfe5e2](https://github.com/pranjalssh/fast.cu/tree/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul) | [h5](weeks/h5/README.md) |
| [ThunderKittens bf16_h100_gemm.cu at 67845f5 (code reading)](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/bf16_h100/bf16_h100_gemm.cu) | [h5](weeks/h5/README.md) |
| [ThunderKittens prototype/lcf/lcf.cuh at 67845f5](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/prototype/lcf/lcf.cuh#L40-L65) | [h5](weeks/h5/README.md) |
| [ThunderKittens educational_h100 GEMM levels at 67845f5](https://github.com/HazyResearch/ThunderKittens/tree/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_h100) | [h5](weeks/h5/README.md) |
| [Triton python/tutorials/06-fused-attention.py at v3.9.0 (code reading)](https://github.com/triton-lang/triton/blob/b7ddcf86c095de79527ba3098503e73158bb94bd/python/tutorials/06-fused-attention.py) | [h6](weeks/h6/README.md) |
| [flash-attn tests/test_flash_attn.py: the 2x / 3x error rule (build target T1)](https://github.com/Dao-AILab/flash-attention/blob/d4b584161c398b2c7076829bb8753505b274f9f9/tests/test_flash_attn.py#L1120-L1133) | [h6](weeks/h6/README.md) |
| [Helion (PyTorch kernel DSL), release 1.6.1](https://github.com/pytorch/helion) | [h6](weeks/h6/README.md) |
| [aws-neuron/nki-samples, matrix_multiplication_nki_kernels.py at ef43bf3 (code reading)](https://github.com/aws-neuron/nki-samples/blob/ef43bf3c681f0ded474775dd28e3550b5a50b522/src/nki_samples/tutorials/matrix_multiplication/matrix_multiplication_nki_kernels.py#L347-L502) | [h7](weeks/h7/README.md) |
| [aws-neuron/nki-samples](https://github.com/aws-neuron/nki-samples): NKI kernel examples for Trainium (the week pins one file, listed above) (*extra*) | [h7](weeks/h7/README.md) |
| [adam-maj/tiny-gpu](https://github.com/adam-maj/tiny-gpu): A minimal GPU written in Verilog, for learning chip design (extra) (*extra*) | [h7](weeks/h7/README.md) |
| [Megatron-LM mappings.py at f7aa73b (code reading)](https://github.com/NVIDIA/Megatron-LM/blob/f7aa73b2d9cdda75421be7067d221a5cb90e0f43/megatron/core/tensor_parallel/mappings.py) | [h8](weeks/h8/README.md) |
| [Megatron-LM cross_entropy.py at f7aa73b (code reading)](https://github.com/NVIDIA/Megatron-LM/blob/f7aa73b2d9cdda75421be7067d221a5cb90e0f43/megatron/core/tensor_parallel/cross_entropy.py) | [h8](weeks/h8/README.md) |

### 5.2 Tools, libraries and model checkpoints

| Tool | Cost | Weeks |
|---|---|---|
| [NVIDIA nccl-tests at 826b3e6 (Build baseline)](https://github.com/NVIDIA/nccl-tests/tree/826b3e67e00e479cba37196806a5e310bf1adb20) | 🆓 | [w10](weeks/w10/README.md) |
| [Modal GPU guide (multi-GPU functions)](https://modal.com/docs/guide/gpu) | 🆓 | [w10](weeks/w10/README.md) |
| [lm-evaluation-harness v0.4.13](https://github.com/EleutherAI/lm-evaluation-harness/releases/tag/v0.4.13) | 🆓 | [w13](weeks/w13/README.md) |
| [Open LLM Leaderboard (source of the build calibration numbers)](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard) | 🆓 | [w13](weeks/w13/README.md) |
| [Gymnasium LunarLander environment page](https://gymnasium.farama.org/environments/box2d/lunar_lander/) | 🆓 | [w14](weeks/w14/README.md) |
| [Qwen/Qwen2-0.5B-Instruct (build reward-model base and fallback policy)](https://huggingface.co/Qwen/Qwen2-0.5B-Instruct) | 🆓 | [w15](weeks/w15/README.md) |
| [trl-lib/Qwen2-0.5B-Reward model card (build calibration)](https://huggingface.co/trl-lib/Qwen2-0.5B-Reward) | 🆓 | [w15](weeks/w15/README.md) |
| [Skywork/Skywork-Reward-V2-Qwen3-1.7B (build gold judge)](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-1.7B) | 🆓 | [w15](weeks/w15/README.md) |
| [clean-fid, pinned](https://github.com/GaParmar/clean-fid/tree/e88c4d6269a4bbf04c04deeb578475b57719acee) | 🆓 | [w18](weeks/w18/README.md) |
| [CLIP ViT-B/32 checkpoint (openai/clip-vit-base-patch32)](https://huggingface.co/openai/clip-vit-base-patch32) | 🆓 | [w19](weeks/w19/README.md) |
| [SmolLM2-135M checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | 🆓 | [w19](weeks/w19/README.md) |
| [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | 🆓 | [w20](weeks/w20/README.md) |
| [answerdotai/answerai-colbert-small-v1](https://huggingface.co/answerdotai/answerai-colbert-small-v1) | 🆓 | [w20](weeks/w20/README.md) |
| [Ollama qwen3 models](https://ollama.com/library/qwen3) | 🆓 | [w21](weeks/w21/README.md) |
| [judgy: corrected pass rates for LLM judges](https://github.com/ai-evals-course/judgy) | 🆓 | [w22](weeks/w22/README.md) |
| [HELM: Holistic Evaluation of Language Models (leaderboards)](https://crfm.stanford.edu/helm/) | 🆓 | [w22](weeks/w22/README.md) |
| [Inspect (UK AISI eval framework)](https://inspect.aisi.org.uk/) | 🆓 | [w22](weeks/w22/README.md) |
| [Ollama (local judge models)](https://ollama.com/download) | 🆓 | [w22](weeks/w22/README.md) |
| [Gemini API OpenAI compatibility](https://aistudio.google.com/docs/openai) | 🆓 | [w22](weeks/w22/README.md) |
| [ISPC v1.28.1 compiler, Apple-silicon build (for CS149 Assignment 1)](https://github.com/ispc/ispc/releases/download/v1.28.1/ispc-v1.28.1-macOS.arm64.tar.gz) | 🆓 | [h1](weeks/h1/README.md) |
| [NVIDIA Nsight Compute documentation (roofline charts)](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html) | 🆓 | [h1](weeks/h1/README.md) |
| [mugrade autograder client](https://github.com/dlsyscourse/mugrade) | 🆓 | [h2](weeks/h2/README.md) |
| [mugrade autograder client](https://github.com/locuslab/mugrade) | 🆓 | [h3](weeks/h3/README.md) |
| [flash-attn-4 on PyPI (4.0.0b42, 2026-12-02)](https://pypi.org/project/flash-attn-4/) | 🆓 | [h6](weeks/h6/README.md) |
| [Modal guide: images (pip_install, add_local_dir)](https://modal.com/docs/guide/images) | 🆓 | [h6](weeks/h6/README.md) |

---

<a id="s6"></a>

## 6. 🏋️ Practice platforms

| Platform | What you practice | Cost | Weeks |
|---|---|---|---|
| ⭐ [Tensor Puzzles (Sasha Rush)](https://github.com/srush/Tensor-Puzzles) | [w01](weeks/w01/README.md): All 21 puzzles | 🆓 | [w01](weeks/w01/README.md) |
| [Deep-ML](https://www.deep-ml.com/) | LeetCode-style ML, linear algebra and deep-learning coding problems | free tier | [w01](weeks/w01/README.md), [w02](weeks/w02/README.md), [w03](weeks/w03/README.md), [w04](weeks/w04/README.md), [w05](weeks/w05/README.md), [w06](weeks/w06/README.md), [w07](weeks/w07/README.md), [w08](weeks/w08/README.md) |
| [interview.md](interview.md) (this folder) | Every timed coding drill and system-design prompt, by week | 🆓 | [w01](weeks/w01/README.md), [h8](weeks/h8/README.md) |
| [Kaggle competitions](https://www.kaggle.com/competitions) | Real datasets with leaderboards | 🆓 | [w02](weeks/w02/README.md), [w03](weeks/w03/README.md) |
| [drills.md](drills.md) (this folder) | Hardware and kernels self-test, with answers | 🆓 | [h1](weeks/h1/README.md), [h2](weeks/h2/README.md), [h3](weeks/h3/README.md), [h4](weeks/h4/README.md), [h5](weeks/h5/README.md), [h6](weeks/h6/README.md), [h7](weeks/h7/README.md), [h8](weeks/h8/README.md) |
| ⭐ [GPU Puzzles (Sasha Rush)](https://github.com/srush/GPU-Puzzles/tree/b3c4b237d7f0dc6d82055b753c8ea6e0cbb845eb) | [h4](weeks/h4/README.md): All 14 puzzles (Map to Matrix Multiply) | 🆓 | [h4](weeks/h4/README.md) |
| ⭐ [LeetGPU](https://leetgpu.com/challenges) | [h4](weeks/h4/README.md): Vector Addition, Matrix Multiplication, Matrix Transpose, Reduction, Softmax | 🆓 | [h4](weeks/h4/README.md) |
| ⭐ [Triton Puzzles (Sasha Rush, Tejas Ramesh, Keren Zhou)](https://github.com/srush/Triton-Puzzles/tree/4d794abed02292081500ebf4b1e35cd5fc5fb019) | [h6](weeks/h6/README.md): All 12 puzzles (Constant Add to Quantized Matrix Mult) | 🆓 | [h6](weeks/h6/README.md) |
| ⭐ [KernelBench (Ouyang et al., 2025)](https://github.com/ScalingIntelligence/KernelBench/tree/423217d9fda91e0c2d67e4a43bf62f96f6d104f1) | [h6](weeks/h6/README.md): Level 1 problems 23 (Softmax) and 40 (LayerNorm) with backend=triton; level 1 problem 97 and level 3 problem 43 are stretch | 🆓 | [h6](weeks/h6/README.md) |
| ⭐ [Triton Puzzles in Colab at 4d794ab](https://colab.research.google.com/github/srush/Triton-Puzzles/blob/4d794abed02292081500ebf4b1e35cd5fc5fb019/Triton-Puzzles.ipynb) | See the week README | 🆓 | [h6](weeks/h6/README.md) |

---

<a id="s7"></a>

## 7. 🗂 Datasets

Load Hugging Face datasets with `from datasets import load_dataset`. Never download full web-scale corpora (Common Crawl, FineWeb, The Pile): stream or sample a few thousand documents.

| Dataset | Notes and how to load | Weeks |
|---|---|---|
| [California Housing dataset (sklearn.datasets.fetch_california_housing)](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html) | 20K rows: `sklearn.datasets.fetch_california_housing()` | [w01](weeks/w01/README.md) |
| [Titanic dataset on OpenML (sklearn.datasets.fetch_openml('titanic', version=1))](https://www.openml.org/d/40945) | `sklearn.datasets.fetch_openml("titanic", version=1)` | [w02](weeks/w02/README.md) |
| [Kaggle Titanic competition (stretch)](https://www.kaggle.com/c/titanic) | 891 rows; Kaggle download | [w02](weeks/w02/README.md) |
| [House Prices: Advanced Regression Techniques (Kaggle competition, optional submission)](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) |  | [w03](weeks/w03/README.md) |
| [House Prices training data on OpenML (dataset 42165)](https://www.openml.org/d/42165) |  | [w03](weeks/w03/README.md) |
| [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic) | A modern Titanic-style classification task (extra practice) (*extra*) | [w03](weeks/w03/README.md) |
| [MNIST (PyTorch team's S3 mirror, MD5-checked by the build)](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz) |  | [w04](weeks/w04/README.md) |
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) | 28×28 clothing images, a harder drop-in for MNIST (extra) (*extra*) | [w04](weeks/w04/README.md) |
| [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html) | 60K 32×32 images: `torchvision.datasets.CIFAR10` | [w05](weeks/w05/README.md), [w18](weeks/w18/README.md) |
| [Oxford-IIIT Pet dataset (stretch)](https://www.robots.ox.ac.uk/~vgg/data/pets/) | 37 cat and dog breeds, 7.4K images | [w05](weeks/w05/README.md) |
| [names.txt](https://raw.githubusercontent.com/karpathy/makemore/master/names.txt) | 32K first names for makemore; `wget` (*extra*) | [w05](weeks/w05/README.md) |
| [text8 (first 10^8 bytes of a 2006 English Wikipedia dump, SHA-256-checked by the build)](https://mattmahoney.net/dc/text8.zip) |  | [w06](weeks/w06/README.md) |
| [Google analogy questions, questions-words.txt at word2vec commit 20c129a](https://raw.githubusercontent.com/tmikolov/word2vec/20c129af10659f7c50e86e3be406df663beff438/questions-words.txt) |  | [w06](weeks/w06/README.md) |
| [Tiny Shakespeare, karpathy/char-rnn at commit 6f9487a](https://raw.githubusercontent.com/karpathy/char-rnn/6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt) |  | [w06](weeks/w06/README.md) |
| [Tiny Shakespeare (char-rnn data)](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) | 1 MB of Shakespeare: `wget` | [w07](weeks/w07/README.md) |
| [TinyStories V2 (GPT-4) train and valid text files](https://huggingface.co/datasets/roneneldan/TinyStories) | ⭐ Simple synthetic children's stories: `load_dataset("roneneldan/TinyStories")` | [w08](weeks/w08/README.md), [w09](weeks/w09/README.md), [w11](weeks/w11/README.md), [w12](weeks/w12/README.md) |
| [CS336 OpenWebText sample](https://huggingface.co/datasets/stanford-cs336/owt-sample) |  | [w08](weeks/w08/README.md), [w09](weeks/w09/README.md) |
| [FineWeb dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb) | Card only. Never download it; stream a few documents | [w12](weeks/w12/README.md) |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | Educational web text. Stream a sample only: `load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", streaming=True)` (*extra*) | [w12](weeks/w12/README.md) |
| [HuggingFaceH4/ultrachat_200k (public source of the A5 SFT data)](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) |  | [w13](weeks/w13/README.md) |
| [allenai/tulu-3-sft-mixture (build SFT data)](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) |  | [w13](weeks/w13/README.md) |
| [google/IFEval (build evaluation prompts)](https://huggingface.co/datasets/google/IFEval) |  | [w13](weeks/w13/README.md) |
| [Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) · [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | Human-written / synthetic instruction pairs (extra SFT data) (*extra*) | [w13](weeks/w13/README.md) |
| [trl-lib/ultrafeedback_binarized dataset (build data)](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized) |  | [w15](weeks/w15/README.md) |
| [UltraFeedback binarized (HuggingFaceH4)](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) | The original H4 packaging of the DPO pairs: `split="train_prefs"` (*extra*) | [w15](weeks/w15/README.md) |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | Grade-school math word problems: `load_dataset("openai/gsm8k", "main")` (*extra*) | [w16](weeks/w16/README.md) |
| [ClimbMix 400B shuffled pretraining shards](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle) |  | [w17](weeks/w17/README.md) |
| [smol-smoltalk (nanochat's SFT conversations)](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) |  | [w17](weeks/w17/README.md) |
| [MMLU (cais/mmlu), including auxiliary_train](https://huggingface.co/datasets/cais/mmlu) | Multiple-choice questions across 57 subjects: `load_dataset("cais/mmlu", "all")` | [w17](weeks/w17/README.md) |
| [Oxford-IIIT Pet dataset (timm parquet mirror with the official splits)](https://huggingface.co/datasets/timm/oxford-iiit-pet) |  | [w19](weeks/w19/README.md) |
| [COCO 2017 dataset (val2017 images and captions)](https://cocodataset.org/#download) |  | [w19](weeks/w19/README.md) |
| [SciFact (BEIR packaging)](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) |  | [w20](weeks/w20/README.md) |
| [SQuAD v2](https://huggingface.co/datasets/rajpurkar/squad_v2) | Reading-comprehension Q&A, including unanswerable questions (extra) (*extra*) | [w20](weeks/w20/README.md) |
| [HotpotQA (hotpotqa/hotpot_qa on Hugging Face, distractor dev split)](https://huggingface.co/datasets/hotpotqa/hotpot_qa) | ⭐ Multi-hop questions: `load_dataset("hotpotqa/hotpot_qa", "distractor")` | [w21](weeks/w21/README.md) |
| [GAIA](https://huggingface.co/datasets/gaia-benchmark/GAIA) · [τ-bench](https://github.com/sierra-research/tau-bench) | Hard general-assistant tasks (gated) · tool-using customer-service agent tasks (*extra*) | [w21](weeks/w21/README.md) |
| [MT-Bench human judgments (lmsys/mt_bench_human_judgments, CC-BY-4.0)](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments) |  | [w22](weeks/w22/README.md) |
| [Spec-Bench question.jsonl (build sweep prompts, pinned commit)](https://raw.githubusercontent.com/hemingkx/Spec-Bench/fd2c1cd7d2201ef71db4c5f4e455008f017967bf/data/spec_bench/question.jsonl) |  | [w23](weeks/w23/README.md) |
| [RedHatAI speculator_benchmarks math_reasoning.jsonl (build acceptance run)](https://huggingface.co/datasets/RedHatAI/speculator_benchmarks/resolve/2ae86af/math_reasoning.jsonl) |  | [w23](weeks/w23/README.md) |
| [OpenML adult dataset (capstone track D)](https://www.openml.org/d/1590) |  | [w24](weeks/w24/README.md) |

---

<a id="s8"></a>

## 8. 📄 Papers index

Every **deep** paper has a reading guide in [papers/](papers/) and belongs to one week ([allocation](docs/papers-allocation.md)); **skim** papers get a short card in the week README. Tip: read the abstract, look at the figures, read the introduction and conclusion, and only then the method. Don't get stuck on the math the first time through.

### 8.1 Deep and skim papers

| Paper | Week | Depth | Guide |
|---|---|---|---|
| [The Matrix Calculus You Need For Deep Learning](https://arxiv.org/abs/1802.01528) | [w01](weeks/w01/README.md) | deep | [papers/matrix-calculus.md](papers/matrix-calculus.md) |
| [A Few Useful Things to Know About Machine Learning](https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf) | [w02](weeks/w02/README.md) | deep | [papers/domingos-useful-things.md](papers/domingos-useful-things.md) |
| [Bootstrap Methods: Another Look at the Jackknife](https://doi.org/10.1214/aos/1176344552) | [w02](weeks/w02/README.md) | skim | – |
| [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754) | [w03](weeks/w03/README.md) | deep | [papers/xgboost.md](papers/xgboost.md) |
| [Reconciling modern machine learning practice and the bias-variance trade-off](https://arxiv.org/abs/1812.11118) | [w03](weeks/w03/README.md) | deep | [papers/double-descent.md](papers/double-descent.md) |
| [Statistical Modeling: The Two Cultures](https://doi.org/10.1214/ss/1009213726) | [w03](weeks/w03/README.md) | skim | – |
| [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html) | [w04](weeks/w04/README.md) | deep | [papers/glorot-init.md](papers/glorot-init.md) |
| [Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification](https://arxiv.org/abs/1502.01852) | [w04](weeks/w04/README.md) | deep | [papers/he-init.md](papers/he-init.md) |
| [Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0) | [w04](weeks/w04/README.md) | skim | – |
| [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](https://arxiv.org/abs/1502.03167) | [w05](weeks/w05/README.md) | deep | [papers/batchnorm.md](papers/batchnorm.md) |
| [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) | [w05](weeks/w05/README.md) | deep | [papers/resnet.md](papers/resnet.md) |
| [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) | [w05](weeks/w05/README.md) | deep | [papers/adam-adamw.md](papers/adam-adamw.md) |
| [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) | [w05](weeks/w05/README.md) | deep | [papers/adam-adamw.md](papers/adam-adamw.md) |
| [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf) | [w05](weeks/w05/README.md) | skim | – |
| [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546) | [w06](weeks/w06/README.md) | deep | [papers/word2vec.md](papers/word2vec.md) |
| [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf) | [w06](weeks/w06/README.md) | deep | [papers/bengio-nplm.md](papers/bengio-nplm.md) |
| [GloVe: Global Vectors for Word Representation](https://aclanthology.org/D14-1162/) | [w06](weeks/w06/README.md) | skim | – |
| [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215) | [w06](weeks/w06/README.md) | skim | – |
| [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) | [w07](weeks/w07/README.md) | deep | [papers/bahdanau-attention.md](papers/bahdanau-attention.md) |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | [w07](weeks/w07/README.md) | deep | [papers/transformer.md](papers/transformer.md) |
| [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) | [w07](weeks/w07/README.md) | skim | – |
| [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) | [w08](weeks/w08/README.md) | deep | [papers/bpe-sennrich.md](papers/bpe-sennrich.md) |
| [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) | [w08](weeks/w08/README.md) | deep | [papers/gpt2.md](papers/gpt2.md) |
| [Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871) | [w08](weeks/w08/README.md) | skim | – |
| [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) | [w09](weeks/w09/README.md) | deep | [papers/muon.md](papers/muon.md) |
| [Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations](https://arxiv.org/abs/2405.18392) | [w09](weeks/w09/README.md) | deep | [papers/wsd-schedule.md](papers/wsd-schedule.md) |
| [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) | [w09](weeks/w09/README.md) | skim | – |
| [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) | [w10](weeks/w10/README.md) (also cited in [w07](weeks/w07/README.md)) | deep | [papers/flashattention.md](papers/flashattention.md) |
| [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) | [w10](weeks/w10/README.md) | deep | [papers/zero.md](papers/zero.md) |
| [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965) | [w10](weeks/w10/README.md) | skim | – |
| [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) | [w11](weeks/w11/README.md) | deep | [papers/chinchilla.md](papers/chinchilla.md) |
| [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) | [w11](weeks/w11/README.md) | deep | [papers/roformer-rope.md](papers/roformer-rope.md) |
| [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) | [w11](weeks/w11/README.md) | deep | [papers/deepseek-v3.md](papers/deepseek-v3.md) |
| [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) | [w11](weeks/w11/README.md) | skim | – |
| [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) | [w11](weeks/w11/README.md) | skim | – |
| [The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557) | [w12](weeks/w12/README.md) | deep | [papers/fineweb.md](papers/fineweb.md) |
| [DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794) | [w12](weeks/w12/README.md) | deep | [papers/dclm.md](papers/dclm.md) |
| [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499) | [w12](weeks/w12/README.md) | skim | – |
| [Tülu 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/abs/2411.15124) | [w13](weeks/w13/README.md) | deep | [papers/tulu3.md](papers/tulu3.md) |
| [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) | [w13](weeks/w13/README.md) | deep | [papers/lora.md](papers/lora.md) |
| [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) | [w13](weeks/w13/README.md) | skim | – |
| [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206) | [w13](weeks/w13/README.md) | skim | – |
| [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) | [w14](weeks/w14/README.md) | deep | [papers/ppo.md](papers/ppo.md) |
| [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) | [w14](weeks/w14/README.md) | deep | [papers/gae.md](papers/gae.md) |
| [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://arxiv.org/abs/1011.0686) | [w14](weeks/w14/README.md) | skim | – |
| [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) | [w15](weeks/w15/README.md) | deep | [papers/instructgpt.md](papers/instructgpt.md) |
| [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) | [w15](weeks/w15/README.md) | deep | [papers/dpo.md](papers/dpo.md) |
| [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325) | [w15](weeks/w15/README.md) | skim | – |
| [The N+ Implementation Details of RLHF with PPO: A Case Study on TL;DR Summarization](https://arxiv.org/abs/2403.17031) | [w15](weeks/w15/README.md) | skim | – |
| [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) | [w16](weeks/w16/README.md) | deep | [papers/deepseekmath-grpo.md](papers/deepseekmath-grpo.md) |
| [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) | [w16](weeks/w16/README.md) | deep | [papers/deepseek-r1.md](papers/deepseek-r1.md) |
| [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476) | [w16](weeks/w16/README.md) | deep | [papers/dapo.md](papers/dapo.md) |
| [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783) | [w16](weeks/w16/README.md) | skim | – |
| [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071) | [w16](weeks/w16/README.md) | skim | – |
| [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) | [w17](weeks/w17/README.md) (also cited in [w11](weeks/w11/README.md)) | deep | [papers/llama3.md](papers/llama3.md) |
| [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) | [w17](weeks/w17/README.md) (also cited in [h8](weeks/h8/README.md)) | deep | [papers/distillation.md](papers/distillation.md) |
| [2 OLMo 2 Furious](https://arxiv.org/abs/2501.00656) | [w17](weeks/w17/README.md) | skim | – |
| [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) | [w18](weeks/w18/README.md) | deep | [papers/ddpm.md](papers/ddpm.md) |
| [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) | [w18](weeks/w18/README.md) | deep | [papers/flow-matching.md](papers/flow-matching.md) |
| [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748) | [w18](weeks/w18/README.md) | skim | – |
| [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) | [w18](weeks/w18/README.md) | skim | – |
| [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) | [w19](weeks/w19/README.md) | deep | [papers/vit.md](papers/vit.md) |
| [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) | [w19](weeks/w19/README.md) | deep | [papers/clip.md](papers/clip.md) |
| [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343) | [w19](weeks/w19/README.md) | skim | – |
| [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485) | [w19](weeks/w19/README.md) | skim | – |
| [LFM3 Technical Report](https://arxiv.org/abs/2612.00514) | [w19](weeks/w19/README.md) | skim | – |
| [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) | [w20](weeks/w20/README.md) | deep | [papers/rag.md](papers/rag.md) |
| [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://arxiv.org/abs/2004.12832) | [w20](weeks/w20/README.md) | deep | [papers/colbert.md](papers/colbert.md) |
| [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906) | [w20](weeks/w20/README.md) | skim | – |
| [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) | [w21](weeks/w21/README.md) | deep | [papers/react.md](papers/react.md) |
| [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761) | [w21](weeks/w21/README.md) | deep | [papers/toolformer.md](papers/toolformer.md) |
| [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793) | [w21](weeks/w21/README.md) | skim | – |
| [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) | [w22](weeks/w22/README.md) | deep | [papers/llm-as-judge.md](papers/llm-as-judge.md) |
| [Proving Test Set Contamination in Black Box Language Models](https://arxiv.org/abs/2310.17623) | [w22](weeks/w22/README.md) | deep | [papers/contamination.md](papers/contamination.md) |
| [Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110) | [w22](weeks/w22/README.md) | skim | – |
| [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) | [w23](weeks/w23/README.md) | deep | [papers/pagedattention.md](papers/pagedattention.md) |
| [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) | [w23](weeks/w23/README.md) | deep | [papers/speculative-decoding.md](papers/speculative-decoding.md) |
| [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840) | [w23](weeks/w23/README.md) | skim | – |
| [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978) | [w23](weeks/w23/README.md) | skim | – |
| [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670) | [w23](weeks/w23/README.md) | skim | – |
| [Hidden Technical Debt in Machine Learning Systems](https://papers.nips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) | [w24](weeks/w24/README.md) | deep | [papers/ml-tech-debt.md](papers/ml-tech-debt.md) |
| [The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction](https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/46555.pdf) | [w24](weeks/w24/README.md) | skim | – |
| [Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://doi.org/10.1145/1498765.1498785) | [h1](weeks/h1/README.md) | deep | [papers/roofline.md](papers/roofline.md) |
| [Automatic Differentiation in Machine Learning: a Survey](https://arxiv.org/abs/1502.05767) | [h2](weeks/h2/README.md) (also cited in [w04](weeks/w04/README.md)) | deep | [papers/autodiff-survey.md](papers/autodiff-survey.md) |
| [PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703) | [h3](weeks/h3/README.md) | deep | [papers/pytorch.md](papers/pytorch.md) |
| [TVM: An Automated End-to-End Optimizing Compiler for Deep Learning](https://arxiv.org/abs/1802.04799) | [h3](weeks/h3/README.md) | skim | – |
| [Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking](https://arxiv.org/abs/1804.06826) | [h4](weeks/h4/README.md) | deep | [papers/volta-microbench.md](papers/volta-microbench.md) |
| [ThunderKittens: Simple, Fast, and Adorable AI Kernels](https://arxiv.org/abs/2410.20399) | [h5](weeks/h5/README.md) | deep | [papers/thunderkittens.md](papers/thunderkittens.md) |
| [Benchmarking and Dissecting the Nvidia Hopper GPU Architecture](https://arxiv.org/abs/2402.13499) | [h5](weeks/h5/README.md) (also cited in [h1](weeks/h1/README.md)) | skim | – |
| [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691) | [h6](weeks/h6/README.md) (also cited in [w10](weeks/w10/README.md)) | deep | [papers/flashattention-2.md](papers/flashattention-2.md) |
| [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608) | [h6](weeks/h6/README.md) | deep | [papers/flashattention-3.md](papers/flashattention-3.md) |
| [Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf) | [h6](weeks/h6/README.md) | skim | – |
| [In-Datacenter Performance Analysis of a Tensor Processing Unit](https://arxiv.org/abs/1704.04760) | [h7](weeks/h7/README.md) | deep | [papers/tpu-v1.md](papers/tpu-v1.md) |
| [TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings](https://arxiv.org/abs/2304.01433) | [h7](weeks/h7/README.md) | skim | – |
| [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) | [h8](weeks/h8/README.md) | deep | [papers/megatron-lm.md](papers/megatron-lm.md) |
| [Horovod: fast and easy distributed deep learning in TensorFlow](https://arxiv.org/abs/1802.05799) | [h8](weeks/h8/README.md) | deep | [papers/horovod.md](papers/horovod.md) |
| [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473) | [h8](weeks/h8/README.md) | skim | – |

### 8.2 Further reading: articles, blog posts, docs and other papers

Shorter readings the weeks assign or cite: lecture notes, blog posts, documentation, release notes and recent papers behind the 🆕 sections.

| Reading | Cost | Weeks |
|---|---|---|
| [CMU 36-705 Lecture 23 notes: Multiple testing (free alternative to the internal time-box)](https://www.stat.cmu.edu/~siva/teaching/705/lec23.pdf) | 🆓 | [w02](weeks/w02/README.md) |
| [CMU 36-705 Lecture 26 notes: Confidence intervals and the bootstrap (free alternative to the internal time-box)](https://www.stat.cmu.edu/~siva/teaching/705/lec26.pdf) | 🆓 | [w02](weeks/w02/README.md) |
| [CMU 36-705 Lecture 19 notes: Asymptotic normality of the MLE (stretch)](https://www.stat.cmu.edu/~siva/teaching/705/lec19.pdf) | 🆓 | [w02](weeks/w02/README.md) |
| [CMU 36-705 Lecture 27 notes: More on the bootstrap (stretch)](https://www.stat.cmu.edu/~siva/teaching/705/lec27.pdf) | 🆓 | [w02](weeks/w02/README.md) |
| [Johari, Pekelis, Walsh: Always Valid Inference (stretch)](https://arxiv.org/abs/1512.04922) | 🆓 | [w02](weeks/w02/README.md) |
| [Guo et al.: On Calibration of Modern Neural Networks (stretch)](https://arxiv.org/abs/1706.04599) | 🆓 | [w02](weeks/w02/README.md) |
| [De Cock 2011, Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project](https://jse.amstat.org/v19n3/decock.pdf) | 🆓 | [w03](weeks/w03/README.md) |
| [TabPFN-3.5 technical report](https://arxiv.org/abs/2609.17895) | 🆓 | [w03](weeks/w03/README.md) |
| [Mitra-v2 technical report](https://arxiv.org/abs/2609.04540) | 🆓 | [w03](weeks/w03/README.md) |
| [XGBoost 3.3.0 release notes](https://xgboost.readthedocs.io/en/latest/changes/v3.3.0.html) | 🆓 | [w03](weeks/w03/README.md) |
| [XGBoost 3.4.0 release notes](https://xgboost.readthedocs.io/en/latest/changes/v3.4.0.html) | 🆓 | [w03](weeks/w03/README.md) |
| [scikit-learn 1.9 release highlights](https://scikit-learn.org/stable/auto_examples/release_highlights/plot_release_highlights_1_9_0.html) | 🆓 | [w03](weeks/w03/README.md) |
| [Kanoh 2026, double descent in gradient-boosted trees](https://arxiv.org/abs/2608.03111) | 🆓 | [w03](weeks/w03/README.md) |
| [CS231n notes: Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/) | 🆓 | [w04](weeks/w04/README.md) |
| [CS231n notes: Neural Networks Part 3 (gradient checks)](https://cs231n.github.io/neural-networks-3/) | 🆓 | [w04](weeks/w04/README.md) |
| [CS231n handout: Derivatives, backpropagation, and vectorization](https://cs231n.stanford.edu/handouts/derivatives.pdf) | 🆓 | [w04](weeks/w04/README.md) |
| [CS231n handout: Backpropagation for a linear layer](https://cs231n.stanford.edu/handouts/linear-backprop.pdf) | 🆓 | [w04](weeks/w04/README.md) |
| [Rumelhart, Hinton and Williams 1986 (free scan)](https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf) | 🆓 | [w04](weeks/w04/README.md) |
| [MLU-Explain: Neural Networks](https://mlu-explain.github.io/neural-networks/) | 🆓 | [w04](weeks/w04/README.md) |
| [CS231n notes: Linear classification (refresher for Lecture 2)](https://cs231n.github.io/linear-classify/) | 🆓 | [w04](weeks/w04/README.md) |
| [Karpathy, A Recipe for Training Neural Networks (2019)](https://karpathy.github.io/2019/04/25/recipe/) | 🆓 | [w05](weeks/w05/README.md) |
| [Jordan, 94% on CIFAR-10 in 3.29 Seconds on a Single GPU (airbench paper)](https://arxiv.org/abs/2404.00498) | 🆓 | [w05](weeks/w05/README.md) |
| [PyTorch 2.15.0 release notes (torch.optim.functional)](https://github.com/pytorch/pytorch/releases/tag/v2.15.0) | 🆓 | [w05](weeks/w05/README.md), [w10](weeks/w10/README.md), [h3](weeks/h3/README.md), [h8](weeks/h8/README.md) |
| [CS224n notes: Word Vectors II: GloVe, Evaluation and Training](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes02-wordvecs2.pdf) | 🆓 | [w06](weeks/w06/README.md) |
| [CS224n notes: Language Models, RNN, GRU and LSTM](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes05-LM_RNN.pdf) | 🆓 | [w06](weeks/w06/README.md) |
| [Karpathy, The Unreasonable Effectiveness of Recurrent Neural Networks (2015)](https://karpathy.github.io/2015/05/21/rnn-effectiveness/) | 🆓 | [w06](weeks/w06/README.md) |
| [Levy and Goldberg, Neural Word Embedding as Implicit Matrix Factorization (NIPS 2014)](https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization) | 🆓 | [w06](weeks/w06/README.md) |
| [Levy, Goldberg and Dagan, Improving Distributional Similarity with Lessons Learned from Word Embeddings (TACL 2015)](https://aclanthology.org/Q15-1016/) | 🆓 | [w06](weeks/w06/README.md) |
| [Bojanowski et al., Enriching Word Vectors with Subword Information (fastText)](https://arxiv.org/abs/1607.04606) | 🆓 | [w06](weeks/w06/README.md) |
| [Press and Wolf, Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859) | 🆓 | [w06](weeks/w06/README.md) |
| [Hard et al., Federated Learning for Mobile Keyboard Prediction (system-design reference)](https://arxiv.org/abs/1811.03604) | 🆓 | [w06](weeks/w06/README.md) |
| [Qwen4-35B-A3B model card (Gated DeltaNet hybrid, December 2026)](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 🆓 | [w06](weeks/w06/README.md) |
| [Qwen Team, On the Design of Qwen3.8-Next Architecture (Qwen3.8-Flash-Next, 51B of n-gram embeddings, August 2026)](https://arxiv.org/abs/2608.30320) | 🆓 | [w06](weeks/w06/README.md) |
| [Cheng et al. (DeepSeek-AI and Peking University), Conditional Memory via Scalable Lookup (Engram, January 2026)](https://arxiv.org/abs/2601.07372) | 🆓 | [w06](weeks/w06/README.md) |
| [Google, EmbeddingGemma 2: Unified and Efficient Multimodal Representations (October 2026)](https://arxiv.org/abs/2610.37364) | 🆓 | [w06](weeks/w06/README.md) |
| [Liu et al., near-zero input-embedding rows in gated and hybrid LLMs (November 2026)](https://arxiv.org/abs/2611.04449) | 🆓 | [w06](weeks/w06/README.md) |
| [Park and Yang, what finite recurrent states remember (November 2026)](https://arxiv.org/abs/2611.40596) | 🆓 | [w06](weeks/w06/README.md) |
| [CS224n Winter 2026 slides: Transformers](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture05-transformers.pdf) | 🆓 | [w07](weeks/w07/README.md) |
| [CS224n Winter 2026 slides: Pretraining (Scaling, Systems, Data)](https://web.stanford.edu/class/cs224n/slides_w26/cs224n-2026-lecture07-pretraining.pdf) | 🆓 | [w07](weeks/w07/README.md) |
| [CS224n Note 10: Self-Attention and Transformers (Hewitt, Winter 2023 draft), sections 2.1-2.5 and 3.1-3.4](https://web.stanford.edu/class/cs224n/readings/cs224n-self-attention-transformers-2023_draft.pdf) | 🆓 | [w07](weeks/w07/README.md) |
| [Kudo, Subword Regularization (unigram LM tokenizer), 2018](https://arxiv.org/abs/1804.10959) | 🆓 | [w08](weeks/w08/README.md) |
| [Provilkov, Emelianenko and Voita, BPE-Dropout, 2020](https://arxiv.org/abs/1910.13267) | 🆓 | [w08](weeks/w08/README.md) |
| [CS336 Lecture 5 slides, part 2 (slides 20-36)](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_05.pdf) | 🆓 | [w09](weeks/w09/README.md) |
| [CS336 Lecture 3 slides 48-56 (weight decay, stability tricks, z-loss, QK-norm, soft-capping)](https://github.com/stanford-cs336/lectures/blob/de53a9f979a6ee35f7d13a5e1aadee5ea1afc58e/lecture_03.pdf) | 🆓 | [w09](weeks/w09/README.md) |
| [Keller Jordan, Muon: An optimizer for hidden layers in neural networks (2024)](https://kellerjordan.github.io/posts/muon/) | 🆓 | [w09](weeks/w09/README.md) |
| [Jeremy Bernstein, Deriving Muon (free alternative to the internal time-box)](https://jeremybernste.in/writing/deriving-muon) | 🆓 | [w09](weeks/w09/README.md) |
| [nccl-tests PERFORMANCE.md: algorithm and bus bandwidth](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/doc/PERFORMANCE.md) | 🆓 | [w10](weeks/w10/README.md) |
| [Flash-Decoding for long-context inference (Stanford CRFM blog, 2023)](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) | 🆓 | [w10](weeks/w10/README.md) |
| [Triton v3.9.0 release notes](https://github.com/triton-lang/triton/releases/tag/v3.9.0) | 🆓 | [w10](weeks/w10/README.md), [h6](weeks/h6/README.md) |
| [Broken Symmetry in BF16 Attention (2026)](https://arxiv.org/abs/2609.34272) | 🆓 | [w10](weeks/w10/README.md) |
| [Lightning Context Parallel (2026)](https://arxiv.org/abs/2612.04363) | 🆓 | [w10](weeks/w10/README.md) |
| [The Endgame of FSDP Communication (2026)](https://arxiv.org/abs/2610.38228) | 🆓 | [w10](weeks/w10/README.md) |
| [Chinchilla Scaling: A replication attempt (Besiroglu et al., 2024), sections 1-4 (free alternative to the internal time-box)](https://arxiv.org/abs/2404.10102) | 🆓 | [w11](weeks/w11/README.md) |
| [DeepSeek-V2, section 2.1 Multi-Head Latent Attention (stretch)](https://arxiv.org/abs/2405.04434) | 🆓 | [w11](weeks/w11/README.md) |
| [Reconciling Kaplan and Chinchilla Scaling Laws (Pearce and Song, 2024)](https://arxiv.org/abs/2406.12907) | 🆓 | [w11](weeks/w11/README.md) |
| [Resolving Discrepancies in Compute-Optimal Scaling of Language Models (Porian et al., 2024)](https://arxiv.org/abs/2406.19146) | 🆓 | [w11](weeks/w11/README.md) |
| [Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws (Sardana et al., 2023)](https://arxiv.org/abs/2401.00448) | 🆓 | [w11](weeks/w11/README.md) |
| [Problems with Chinchilla Approach 2 (Czech et al., 2026)](https://arxiv.org/abs/2603.22339) | 🆓 | [w11](weeks/w11/README.md) |
| [Switch Transformers (Fedus et al., 2021), section 2.2 load-balancing loss](https://arxiv.org/abs/2101.03961) | 🆓 | [w11](weeks/w11/README.md) |
| [DeepSeek-V4.1-Flash (2026)](https://arxiv.org/abs/2609.19969) | 🆓 | [w11](weeks/w11/README.md) |
| [Kimi K3 (2026)](https://arxiv.org/abs/2607.24653) | 🆓 | [w11](weeks/w11/README.md) |
| [QK-Normed MLA (2026)](https://arxiv.org/abs/2606.16310) | 🆓 | [w11](weeks/w11/README.md) |
| [Rethinking MoE load balancing as feedback control (2026)](https://arxiv.org/abs/2611.09252) | 🆓 | [w11](weeks/w11/README.md) |
| [Compute-Optimal Is Not Cluster-Optimal (2026)](https://arxiv.org/abs/2608.10605) | 🆓 | [w11](weeks/w11/README.md) |
| [Supercharging Olmo-core for MoE training (2026)](https://arxiv.org/abs/2611.18956) | 🆓 | [w11](weeks/w11/README.md) |
| [FineWeb blog post (free alternative to the internal time-box, first hour)](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1) | 🆓 | [w12](weeks/w12/README.md) |
| [Hugging Face Smol Training Playbook: The Art of Data Curation](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) | 🆓 | [w12](weeks/w12/README.md) |
| [Gopher: Scaling Language Models (Rae et al., 2021), Appendix A.1.1 quality and repetition filters](https://arxiv.org/abs/2112.11446) | 🆓 | [w12](weeks/w12/README.md) |
| [FineWeb2: One Pipeline to Scale Them All (2025)](https://arxiv.org/abs/2506.20920) | 🆓 | [w12](weeks/w12/README.md) |
| [Nemotron-CC (2024)](https://arxiv.org/abs/2412.02595) | 🆓 | [w12](weeks/w12/README.md) |
| [Dolma (2024) (stretch)](https://arxiv.org/abs/2402.00159) | 🆓 | [w12](weeks/w12/README.md) |
| [DSIR: Data Selection for Language Models via Importance Resampling (2023) (stretch)](https://arxiv.org/abs/2302.03169) | 🆓 | [w12](weeks/w12/README.md) |
| [UniMax (Chung et al., 2023) (stretch)](https://arxiv.org/abs/2304.09151) | 🆓 | [w12](weeks/w12/README.md) |
| [GC-LLM and GC-Cascade (2026)](https://arxiv.org/abs/2612.02061) | 🆓 | [w12](weeks/w12/README.md) |
| [ReScraper (2026)](https://arxiv.org/abs/2609.34287) | 🆓 | [w12](weeks/w12/README.md) |
| [How Much Is an AI Token Worth? (2026)](https://arxiv.org/abs/2609.40295) | 🆓 | [w12](weeks/w12/README.md) |
| [Host-Aware Web Crawling (2026)](https://arxiv.org/abs/2610.13321) | 🆓 | [w12](weeks/w12/README.md) |
| [WebGraphMix: Hubs or Fringes (2026)](https://arxiv.org/abs/2606.11499) | 🆓 | [w12](weeks/w12/README.md) |
| [FOLD: online fuzzy deduplication (2026)](https://arxiv.org/abs/2606.03001) | 🆓 | [w12](weeks/w12/README.md) |
| [CS336 Lecture 15 slides](https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf) | 🆓 | [w13](weeks/w13/README.md), [w17](weeks/w17/README.md) |
| [Schulman et al., LoRA Without Regret (Thinking Machines)](https://thinkingmachines.ai/blog/lora/) | 🆓 | [w13](weeks/w13/README.md) |
| [TRL v1.19.0 release notes](https://github.com/huggingface/trl/releases/tag/v1.19.0) | 🆓 | [w13](weeks/w13/README.md) |
| [PEFT v0.22.0 release notes](https://github.com/huggingface/peft/releases/tag/v0.22.0) | 🆓 | [w13](weeks/w13/README.md) |
| [rl-baselines3-zoo benchmark table at d802099 (PPO LunarLander-v2 242.1 +- 31.8 at 1M steps)](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/benchmark.md) | 🆓 | [w14](weeks/w14/README.md) |
| [Gymnasium: Deep Dive into Vector Autoreset Modes](https://farama.org/Vector-Autoreset-Mode) | 🆓 | [w14](weeks/w14/README.md) |
| [Spinning Up Part 3: Intro to Policy Optimization (stretch)](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) | 🆓 | [w14](weeks/w14/README.md) |
| [Spinning Up: Proximal Policy Optimization (stretch)](https://spinningup.openai.com/en/latest/algorithms/ppo.html) | 🆓 | [w14](weeks/w14/README.md) |
| [The 37 Implementation Details of PPO (stretch)](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) | 🆓 | [w14](weeks/w14/README.md) |
| [Schulman, Approximating KL Divergence (k1, k2, k3)](http://joschu.net/blog/kl-approx.html) | 🆓 | [w15](weeks/w15/README.md), [w16](weeks/w16/README.md) |
| [TRL v1.13.0 release notes (PPOTrainer removed)](https://github.com/huggingface/trl/releases/tag/v1.13.0) | 🆓 | [w15](weeks/w15/README.md) |
| [TRL v1.15.0 release notes (fused LM head in DPO)](https://github.com/huggingface/trl/releases/tag/v1.15.0) | 🆓 | [w15](weeks/w15/README.md) |
| [Yue et al. 2025, Does RL Really Incentivize Reasoning Capacity Beyond the Base Model?](https://arxiv.org/abs/2504.13837) | 🆓 | [w16](weeks/w16/README.md) |
| [Wang et al. 2025, Beyond the 80/20 Rule: High-Entropy Minority Tokens](https://arxiv.org/abs/2506.01939) | 🆓 | [w16](weeks/w16/README.md) |
| [Ahmadian et al. 2024, Back to Basics: Revisiting REINFORCE (RLOO)](https://arxiv.org/abs/2402.14740) | 🆓 | [w16](weeks/w16/README.md) |
| [Chen et al. 2021, Evaluating LLMs Trained on Code (pass@k)](https://arxiv.org/abs/2107.03374) | 🆓 | [w16](weeks/w16/README.md), [w17](weeks/w17/README.md) |
| [verl v0.10.0 release notes](https://github.com/verl-project/verl/releases/tag/v0.10.0) | 🆓 | [w16](weeks/w16/README.md) |
| [MiniMax Forge V2.0 blog](https://huggingface.co/blog/MiniMaxAI/forge-v2) | 🆓 | [w16](weeks/w16/README.md) |
| [What Standard Evaluation Misses in Small-Model RLVR](https://arxiv.org/abs/2612.04560) | 🆓 | [w16](weeks/w16/README.md) |
| [CARAT: Contrast-Aware Token-Normalized Rollout Allocation for GRPO](https://arxiv.org/abs/2612.05757) | 🆓 | [w16](weeks/w16/README.md) |
| [Beyond Routing Flips: MoE RL train-inference mismatch](https://arxiv.org/abs/2612.02954) | 🆓 | [w16](weeks/w16/README.md) |
| [nanochat discussion #481: midtraining folded into SFT](https://github.com/karpathy/nanochat/discussions/481) | 🆓 | [w17](weeks/w17/README.md) |
| [nanochat issue #860: the GSM8K drop after removing identity and spelling SFT tasks](https://github.com/karpathy/nanochat/issues/860) | 🆓 | [w17](weeks/w17/README.md) |
| [nanochat pull request #582: restoring the dropped SFT loss mask](https://github.com/karpathy/nanochat/pull/582) | 🆓 | [w17](weeks/w17/README.md) |
| [Thinking Machines, On-Policy Distillation (October 2025)](https://thinkingmachines.ai/blog/on-policy-distillation/) | 🆓 | [w17](weeks/w17/README.md) |
| [Singh et al. 2024, Evaluation data contamination in LLMs (estimated performance gain)](https://arxiv.org/abs/2411.03923) | 🆓 | [w17](weeks/w17/README.md) |
| [Agarwal et al. 2023, On-Policy Distillation of Language Models (GKD)](https://arxiv.org/abs/2306.13649) | 🆓 | [w17](weeks/w17/README.md) |
| [Gu et al. 2023, MiniLLM: On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2306.08543) | 🆓 | [w17](weeks/w17/README.md) |
| [MiniMax-M4 technical report (multi-teacher on-policy distillation)](https://arxiv.org/abs/2612.11484) | 🆓 | [w17](weeks/w17/README.md) |
| [Not All Teachers Are Reachable (capacity gap in on-policy distillation)](https://arxiv.org/abs/2612.11322) | 🆓 | [w17](weeks/w17/README.md) |
| [Distillation Without Completion](https://arxiv.org/abs/2612.07748) | 🆓 | [w17](weeks/w17/README.md) |
| [Benchleaking Is Accelerating](https://arxiv.org/abs/2611.21315) | 🆓 | [w17](weeks/w17/README.md) |
| [How Much Is Left Matters (partial-prompt leakage tests)](https://arxiv.org/abs/2611.10307) | 🆓 | [w17](weeks/w17/README.md) |
| [Improving and generalizing flow-based generative models with minibatch optimal transport (Tong et al., source of the build target)](https://arxiv.org/abs/2302.00482) | 🆓 | [w18](weeks/w18/README.md) |
| [Improved Baselines with Visual Instruction Tuning (LLaVA-1.5)](https://arxiv.org/abs/2310.03744) | 🆓 | [w19](weeks/w19/README.md) |
| [Clipstral: Image, Video, and Multilingual Text Embedder](https://arxiv.org/abs/2611.40240) | 🆓 | [w19](weeks/w19/README.md) |
| [What Does the Visual Encoder Buy? Visual Information Gain in Encoder-Free Multimodal Pretraining](https://arxiv.org/abs/2611.26917) | 🆓 | [w19](weeks/w19/README.md) |
| [SigMI: Sigmoid Contrastive Models Estimate Pointwise Mutual Information](https://arxiv.org/abs/2612.00292) | 🆓 | [w19](weeks/w19/README.md) |
| [Token Pruning Needs a Protected Sink Token: Coherent Spatial Aggregation in Vision Transformers](https://arxiv.org/abs/2611.31025) | 🆓 | [w19](weeks/w19/README.md) |
| [CS329Z Lecture 3 slides](https://web.stanford.edu/class/cs329z/slides/lecture03.pdf) | 🆓 | [w20](weeks/w20/README.md) |
| [CS329Z Lecture 2 slides](https://web.stanford.edu/class/cs329z/slides/lecture02.pdf) | 🆓 | [w20](weeks/w20/README.md) |
| [Lilian Weng, Prompt Engineering (2023)](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/) | 🆓 | [w20](weeks/w20/README.md) |
| [Anthropic, Introducing Contextual Retrieval (2024)](https://www.anthropic.com/news/contextual-retrieval) | 🆓 | [w20](weeks/w20/README.md) |
| [sentence-transformers v6 MultiVectorEncoder (release blog)](https://huggingface.co/blog/multi-vector-encoder) | 🆓 | [w20](weeks/w20/README.md) |
| [Anthropic: Building effective agents](https://www.anthropic.com/research/building-effective-agents) | 🆓 | [w21](weeks/w21/README.md) |
| [Anthropic: Effective context engineering for AI agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents) | 🆓 | [w21](weeks/w21/README.md) |
| [Model Context Protocol specification, revision 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28) | 🆓 | [w21](weeks/w21/README.md) |
| [Claude API docs: Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) | 🆓 | [w21](weeks/w21/README.md) |
| [Claude API docs: Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing) | 🆓 | [w21](weeks/w21/README.md) |
| [Simon Willison: The lethal trifecta for AI agents](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) | 🆓 | [w21](weeks/w21/README.md) |
| [Evan Miller, Adding Error Bars to Evals (2024), sections 2, 4 and 5](https://arxiv.org/abs/2411.00640) | 🆓 | [w22](weeks/w22/README.md) |
| [Anthropic, A statistical approach to model evaluations](https://www.anthropic.com/research/statistical-approach-to-model-evals) | 🆓 | [w22](weeks/w22/README.md) |
| [Hamel Husain, Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/) | 🆓 | [w22](weeks/w22/README.md) |
| [Hamel Husain, Using LLM-as-a-Judge For Evaluation: A Complete Guide](https://hamel.dev/blog/posts/llm-judge/) | 🆓 | [w22](weeks/w22/README.md) |
| [Hamel Husain and Shreya Shankar, AI Evals: Everything You Need to Know (FAQ)](https://hamel.dev/blog/posts/evals-faq/) | 🆓 | [w22](weeks/w22/README.md) |
| [Anthropic, Demystifying evals for AI agents (January 2026)](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) | 🆓 | [w22](weeks/w22/README.md) |
| [Eugene Yan, Evaluating the Effectiveness of LLM-Evaluators](https://eugeneyan.com/writing/llm-evaluators/) | 🆓 | [w22](weeks/w22/README.md) |
| [vLLM docs: Speculative Decoding (lossless guarantees, speculative config)](https://docs.vllm.ai/en/latest/features/speculative_decoding/) | 🆓 | [w23](weeks/w23/README.md) |
| [vLLM docs: Optimization and Tuning (preemption, chunked prefill)](https://docs.vllm.ai/en/latest/configuration/optimization/) | 🆓 | [w23](weeks/w23/README.md) |
| [vLLM docs: Quantization (hardware support)](https://docs.vllm.ai/en/latest/features/quantization/) | 🆓 | [w23](weeks/w23/README.md) |
| [vLLM docs: Automatic Prefix Caching design](https://docs.vllm.ai/en/latest/design/prefix_caching/) | 🆓 | [w23](weeks/w23/README.md) |
| [vLLM docs: GPU installation (CUDA 13 driver requirement, CUDA 12.9 fallback)](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) | 🆓 | [w23](weeks/w23/README.md) |
| [vLLM v0.35.0 release notes](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) | 🆓 | [w23](weeks/w23/README.md) |
| [vLLM v0.34.0 release notes](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) | 🆓 | [w23](weeks/w23/README.md) |
| [SGLang v1.0.0 release notes](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) | 🆓 | [w23](weeks/w23/README.md) |
| [Chen et al., Accelerating Large Language Model Decoding with Speculative Sampling (2023)](https://arxiv.org/abs/2302.01318) | 🆓 | [w23](weeks/w23/README.md) |
| [Li et al., EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty (2024)](https://arxiv.org/abs/2401.15077) | 🆓 | [w23](weeks/w23/README.md) |
| [Prabhu et al., vAttention (2024, stretch)](https://arxiv.org/abs/2405.04437) | 🆓 | [w23](weeks/w23/README.md) |
| [Zheng et al., SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention)](https://arxiv.org/abs/2312.07104) | 🆓 | [w23](weeks/w23/README.md) |
| [Kurtic et al., "Give Me BF16 or Give Me Death"? Accuracy-Performance Trade-Offs in LLM Quantization](https://arxiv.org/abs/2411.02355) | 🆓 | [w23](weeks/w23/README.md) |
| [Gandhi and Kozyrakis, Cadence: Regulating the Speculation Externality in LLM Serving (December 2026)](https://arxiv.org/abs/2612.04294) | 🆓 | [w23](weeks/w23/README.md) |
| [Wang et al., CurveK: Throughput-Curve Estimation for Batched Speculative Decoding (December 2026)](https://arxiv.org/abs/2612.05252) | 🆓 | [w23](weeks/w23/README.md) |
| [Wang et al., SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors (December 2026)](https://arxiv.org/abs/2612.11575) | 🆓 | [w23](weeks/w23/README.md) |
| [Chip Huyen, Data Distribution Shifts and Monitoring](https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html) | 🆓 | [w24](weeks/w24/README.md) |
| [Sculley et al. 2015, Hidden Technical Debt in Machine Learning Systems (PDF)](https://papers.nips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf) | 🆓 | [w24](weeks/w24/README.md) |
| [MLflow 3.18.0 release notes](https://github.com/mlflow/mlflow/releases/tag/v3.18.0) | 🆓 | [w24](weeks/w24/README.md) |
| [Horace He, Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) | 🆓 | [h1](weeks/h1/README.md) |
| [Modal GPU Glossary: Device Hardware](https://modal.com/gpu-glossary) | 🆓 | [h1](weeks/h1/README.md) |
| [Roofline technical report UCB/EECS-2008-134 (free full text)](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf) | 🆓 | [h1](weeks/h1/README.md) |
| [NVIDIA Matrix Multiplication Background User's Guide (tile and wave quantization)](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html) | 🆓 | [h1](weeks/h1/README.md) |
| [CUDA C++ Best Practices Guide, 11.1.1 Calculating Occupancy](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) | 🆓 | [h1](weeks/h1/README.md) |
| [AWS Neuron documentation: Trainium3 architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium3.html) | 🆓 | [h1](weeks/h1/README.md) |
| [AWS Trainium product page (Trainium2, Trainium3, Trainium4)](https://aws.amazon.com/ai/machine-learning/trainium/) | 🆓 | [h1](weeks/h1/README.md) |
| [Amazon EC2 Trn2 instances](https://aws.amazon.com/ec2/instance-types/trn2/) | 🆓 | [h1](weeks/h1/README.md), [h8](weeks/h8/README.md) |
| [Amazon EC2 P7 instances](https://aws.amazon.com/ec2/instance-types/p7/) | 🆓 | [h1](weeks/h1/README.md) |
| [AWS News Blog: AWS builds for more ambitious agents (Trainium3SR, Trn3SR)](https://aws.amazon.com/blogs/aws/aws-builds-for-more-ambitious-agents/) | 🆓 | [h1](weeks/h1/README.md) |
| [When FLOP-based Latency Rankings Reverse Across Accelerator Generations (arXiv 2612.08656)](https://arxiv.org/abs/2612.08656) | 🆓 | [h1](weeks/h1/README.md) |
| [The KV Cache Is the New Memory Wall (arXiv 2609.30854)](https://arxiv.org/abs/2609.30854) | 🆓 | [h1](weeks/h1/README.md) |
| [SLIM: Saturation-Aware Lightweight Performance Modeling for LLM Serving (arXiv 2607.29575)](https://arxiv.org/abs/2607.29575) | 🆓 | [h1](weeks/h1/README.md) |
| [A predictive, per-engine energy roofline of the Apple Neural Engine (arXiv 2611.19101)](https://arxiv.org/abs/2611.19101) | 🆓 | [h1](weeks/h1/README.md) |
| [Estimating GPU Roofline Arithmetic Intensity with Off-the-Shelf LLMs and Compiler Artifacts (arXiv 2611.32975, stretch)](https://arxiv.org/abs/2611.32975) | 🆓 | [h1](weeks/h1/README.md) |
| [JAX autodiff cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html) | 🆓 | [h2](weeks/h2/README.md) |
| [PyTorch gradcheck mechanics (fast mode)](https://docs.pytorch.org/docs/stable/notes/gradcheck.html) | 🆓 | [h2](weeks/h2/README.md) |
| [JAX FAQ: gradients contain NaN where using where](https://docs.jax.dev/en/latest/faq.html#gradients-contain-nan-where-using-where) | 🆓 | [h2](weeks/h2/README.md) |
| [jax.experimental.jet (Taylor-mode AD)](https://docs.jax.dev/en/latest/jax.experimental.jet.html) | 🆓 | [h2](weeks/h2/README.md) |
| [DLSys Lecture 7 slides: neural network library abstractions (Fall 2026)](https://dlsyscourse.org/slides/7-nn-framework.pdf) | 🆓 | [h3](weeks/h3/README.md) |
| [DLSys normalization and regularization slides (Fall 2026)](https://dlsyscourse.org/slides/norm_reg.pdf) | 🆓 | [h3](weeks/h3/README.md) |
| [DLSys hardware acceleration slides (Fall 2026)](https://dlsyscourse.org/slides/11-hardware-acceleration.pdf) | 🆓 | [h3](weeks/h3/README.md) |
| [DLSys GPU acceleration slides (Fall 2026)](https://dlsyscourse.org/slides/12-gpu-acceleration.pdf) | 🆓 | [h3](weeks/h3/README.md) |
| [Edward Yang, PyTorch internals (free alternative to the internal time-box)](http://blog.ezyang.com/2019/05/pytorch-internals/) | 🆓 | [h3](weeks/h3/README.md) |
| [PyTorch CUDA semantics: memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) | 🆓 | [h3](weeks/h3/README.md) |
| [PyTorch: Understanding CUDA memory usage (memory snapshots)](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html) | 🆓 | [h3](weeks/h3/README.md) |
| [PyTorch tutorial: Facilitating New Backend Integration by PrivateUse1](https://docs.pytorch.org/tutorials/advanced/privateuseone.html) | 🆓 | [h3](weeks/h3/README.md) |
| [PyTorch 2 paper (Ansel et al., ASPLOS 2024)](https://docs.pytorch.org/assets/pytorch2-2.pdf) | 🆓 | [h3](weeks/h3/README.md) |
| [TVM at OSDI 2018 (conference page)](https://www.usenix.org/conference/osdi18/presentation/chen) | 🆓 | [h3](weeks/h3/README.md) |
| [Peak-Memory Schedules You Can Trust (Fomin, Koryabkin and Sheludko, 2026)](https://arxiv.org/abs/2610.23328) | 🆓 | [h3](weeks/h3/README.md) |
| [BluTrain: A C++/CUDA Framework for AI Systems (2026)](https://arxiv.org/abs/2606.24780) | 🆓 | [h3](weeks/h3/README.md) |
| [MLX v0.32.0 release notes](https://github.com/ml-explore/mlx/releases/tag/v0.32.0) | 🆓 | [h3](weeks/h3/README.md) |
| [MLX v0.32.4 release notes](https://github.com/ml-explore/mlx/releases/tag/v0.32.4) | 🆓 | [h3](weeks/h3/README.md) |
| [Apache TVM v0.27.0 release notes](https://github.com/apache/tvm/releases/tag/v0.27.0) | 🆓 | [h3](weeks/h3/README.md) |
| [CUDA Programming Guide 2.3: Writing SIMT Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html) | 🆓 | [h4](weeks/h4/README.md), [h5](weeks/h5/README.md) |
| [CUDA Programming Guide 3.2: Advanced Kernel Programming (independent thread scheduling)](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html) | 🆓 | [h4](weeks/h4/README.md) |
| [CUDA Programming Guide 5.4: C/C++ Language Extensions (warp shuffle functions)](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html) | 🆓 | [h4](weeks/h4/README.md) |
| [CUDA Programming Guide 2.4: Writing Tile Kernels](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-tile-kernels.html) | 🆓 | [h4](weeks/h4/README.md) |
| [Harris, Optimizing Parallel Reduction in CUDA (slides)](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf) | 🆓 | [h4](weeks/h4/README.md) |
| [Boehm, How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance](https://siboehm.com/articles/22/CUDA-MMM) | 🆓 | [h4](weeks/h4/README.md), [h5](weeks/h5/README.md) |
| [Jia et al., Dissecting the NVidia Turing T4 GPU via Microbenchmarking](https://arxiv.org/abs/1903.07486) | 🆓 | [h4](weeks/h4/README.md) |
| [maxas SGEMM write-up (register banks and operand reuse on Maxwell)](https://github.com/NervanaSystems/maxas/wiki/SGEMM) | 🆓 | [h4](weeks/h4/README.md) |
| [CUDA Toolkit 13.5 Update 1 release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) | 🆓 | [h4](weeks/h4/README.md) |
| [Kapil Sharma, Learn CUTLASS the hard way! (blog post)](https://www.kapilsharma.dev/posts/learn-cutlass-the-hard-way/) | 🆓 | [h5](weeks/h5/README.md) |
| [NVIDIA Hopper Architecture In-Depth (blog)](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) | 🆓 | [h5](weeks/h5/README.md) |
| [Pranjal Shankhdhar, Outperforming cuBLAS on H100: a Worklog](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog) | 🆓 | [h5](weeks/h5/README.md) |
| [CuTe docs: 01_layout (CUTLASS 53cf432)](https://github.com/NVIDIA/cutlass/blob/53cf432ba9159479f80a175964ba06265c1e41a7/media/docs/cpp/cute/01_layout.md) | 🆓 | [h5](weeks/h5/README.md) |
| [CuTe docs: 02_layout_algebra (CUTLASS 53cf432)](https://github.com/NVIDIA/cutlass/blob/53cf432ba9159479f80a175964ba06265c1e41a7/media/docs/cpp/cute/02_layout_algebra.md) | 🆓 | [h5](weeks/h5/README.md) |
| [PTX ISA (m16n8k16 fragments, wgmma, tcgen05)](https://docs.nvidia.com/cuda/parallel-thread-execution/) | 🆓 | [h5](weeks/h5/README.md) |
| [CUDA Programming Guide 4.13: Asynchronous Data Copies (TMA, swizzle modes)](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html) | 🆓 | [h5](weeks/h5/README.md) |
| [Stream-K (Osama et al. 2023)](https://arxiv.org/abs/2301.03598) | 🆓 | [h5](weeks/h5/README.md) |
| [OCP Microscaling Formats (MX) v1.0 specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) | 🆓 | [h5](weeks/h5/README.md) |
| [KernelBench: Can LLMs Write Efficient GPU Kernels? (Ouyang et al., 2025)](https://arxiv.org/abs/2502.10517) | 🆓 | [h6](weeks/h6/README.md) |
| [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (sections 3.1.1, 3.1.3, 3.1.4, 3.2.4, 3.3)](https://arxiv.org/abs/2603.05451) | 🆓 | [h6](weeks/h6/README.md) |
| [Triton tutorial: Fused Softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) | 🆓 | [h6](weeks/h6/README.md) |
| [Triton tutorial: Matrix Multiplication (L2 Cache Optimizations)](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) | 🆓 | [h6](weeks/h6/README.md) |
| [Efficient FlashAttention on Blackwell via Fixed-Shift Softmax and Persistent Scheduling (2026)](https://arxiv.org/abs/2610.02229) | 🆓 | [h6](weeks/h6/README.md) |
| [ZYFA: FP8 FlashAttention on AMD MI355X (2026)](https://arxiv.org/abs/2611.07496) | 🆓 | [h6](weeks/h6/README.md) |
| [Hardware-Aware FP4 FlashAttention-4 (2026)](https://arxiv.org/abs/2609.04105) | 🆓 | [h6](weeks/h6/README.md) |
| [NKI Trainium/Inferentia2 Architecture Guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html) | 🆓 | [h7](weeks/h7/README.md) |
| [NKI Trainium2 Architecture Guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html) | 🆓 | [h7](weeks/h7/README.md) |
| [NKI Trainium3 Architecture Guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium3_arch.html) | 🆓 | [h7](weeks/h7/README.md) |
| [NKI Matrix multiplication tutorial](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/tutorials/matrix_multiplication.html) | 🆓 | [h7](weeks/h7/README.md) |
| [NKI performance guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/nki_perf_guide.html) | 🆓 | [h7](weeks/h7/README.md) |
| [Neuron NeuronCore-v3 architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/neuron-core-v3.html) | 🆓 | [h7](weeks/h7/README.md) |
| [Neuron Trainium2 architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium2.html) | 🆓 | [h7](weeks/h7/README.md), [h8](weeks/h8/README.md) |
| [PyTorch tutorial: Writing Distributed Applications with PyTorch](https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html) | 🆓 | [h8](weeks/h8/README.md) |
| [Korthikanti et al. 2022, Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198) | 🆓 | [h8](weeks/h8/README.md) |
| [Mishra et al. 2021, Accelerating Sparse Deep Neural Networks](https://arxiv.org/abs/2104.08378) | 🆓 | [h8](weeks/h8/README.md) |
| [NVIDIA H100 product page](https://www.nvidia.com/en-us/data-center/h100/) | 🆓 | [h8](weeks/h8/README.md) |
| [AWS Neuron documentation: Trn2 architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trn2-arch.html) | 🆓 | [h8](weeks/h8/README.md) |
| [Amazon EC2 P5 instances](https://aws.amazon.com/ec2/instance-types/p5/) | 🆓 | [h8](weeks/h8/README.md) |
| [Megatron Core 0.20.0 release notes](https://github.com/NVIDIA/Megatron-LM/releases/tag/core_v0.20.0) | 🆓 | [h8](weeks/h8/README.md) |
| [Generalized Tensor Parallelism (arXiv 2611.32057)](https://arxiv.org/abs/2611.32057) | 🆓 | [h8](weeks/h8/README.md) |
| [NCCL 2.32.3-1 release notes](https://github.com/NVIDIA/nccl/releases/tag/v2.32.3-1) | 🆓 | [h8](weeks/h8/README.md) |
| [Every Microsecond Matters: near speed-of-light GPU collectives (arXiv 2607.16100)](https://arxiv.org/abs/2607.16100) | 🆓 | [h8](weeks/h8/README.md) |
| [SiFAR: small-message all-reduce in tensor-parallel decode (arXiv 2607.08973)](https://arxiv.org/abs/2607.08973) | 🆓 | [h8](weeks/h8/README.md) |
| [Is 2:4 Sparsity Still Worth It? (arXiv 2610.28947)](https://arxiv.org/abs/2610.28947) | 🆓 | [h8](weeks/h8/README.md) |
| [PyTorch Distributed: Experiences on Accelerating Data Parallel Training (arXiv 2006.15704)](https://arxiv.org/abs/2006.15704) | 🆓 | [h8](weeks/h8/README.md) |

---

<a id="s9"></a>

## 9. 💻 Compute

Most weeks run on a laptop CPU or a free Colab T4. Each week's `gpu_cost_usd` and README say when you need a rented GPU and for how long. Prices below were checked on 2026-12-08 and change often: open the pricing page before you rent.

### 9.1 Free tiers

| Option | What you get | Good for | Weeks |
|---|---|---|---|
| ⭐ [Google Colab](https://colab.research.google.com/) | 🆓 T4 GPU, with session limits | Most GPU exercises and builds up to small LMs | [w05](weeks/w05/README.md), [w15](weeks/w15/README.md) |
| [Kaggle Notebooks](https://www.kaggle.com/code) | 🆓 GPU with a weekly quota (verify your phone) | Longer training runs than Colab allows | [w15](weeks/w15/README.md) |
| [SageMaker Studio Lab](https://studiolab.sagemaker.aws/) | 🆓 limited GPU, no AWS account needed | An alternative to Colab (*extra*) | any |
| [Modal](https://modal.com/pricing) | 🆓 Starter plan includes $30/month of compute; billed per second after that (L4 $0.000206/s, L40S $0.000553/s) | Short multi-GPU and H100 jobs without managing a machine; per-second billing after the credit | [w10](weeks/w10/README.md), [h5](weeks/h5/README.md), [h6](weeks/h6/README.md) |
| [NKI CPU simulator](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/nki_simulator.html) | 🆓 | Trainium kernels without hardware | [h7](weeks/h7/README.md) |
| Your Mac (CPU, Apple MPS) | 🆓 | Phase 1 and 2 weeks, calibration-size runs, `roofline_bench.py --quick` | any |

### 9.2 Paid GPU providers (pricing pages)

| Provider | Example prices (checked 2026-12-08) | Used for | Weeks |
|---|---|---|---|
| [RunPod](https://www.runpod.io/pricing) | 💲 H100 SXM $2.69/h Community, $4.39/h Secure | Speed runs, RL and serving builds, H100 kernel weeks | [w09](weeks/w09/README.md), [w16](weeks/w16/README.md), [w17](weeks/w17/README.md), [w23](weeks/w23/README.md), [w24](weeks/w24/README.md), [h5](weeks/h5/README.md) |
| [Lambda](https://lambda.com/pricing) | 💲 4×A100 PCIe 40 GB $1.99 per GPU-hour; 1×A6000 $1.09/h; 1×A10 $1.29/h; 8×H100 SXM nodes | DDP, the nanochat speedrun, Triton weeks | [w09](weeks/w09/README.md), [w10](weeks/w10/README.md), [w16](weeks/w16/README.md), [w17](weeks/w17/README.md), [h6](weeks/h6/README.md) |
| [AWS EC2 on-demand pricing](https://aws.amazon.com/ec2/pricing/on-demand/) | 💲 G, P and Trn instance families | GPU or Trainium instances on your own account | any |
| [Gemini API pricing](https://aistudio.google.com/docs/pricing) | 💲 per token, with a free tier | LLM judges and agent runs when a local Ollama model is too weak | [w22](weeks/w22/README.md) |

### 9.3 The Isengard alternative (Amazon)

Instead of a credit card, you can run GPU or Trainium instances in a **personal Isengard account**. This **needs your manager's approval** before you create the account or launch anything, and you are responsible for its cost: set a budget alarm, tag every instance, use the smallest instance that works, and stop or terminate it the moment a run ends. Never open instances to the internet; reach notebooks through an SSH tunnel or SSM. Trn2 and P-family instance details are linked from [h1](weeks/h1/README.md) and [h7](weeks/h7/README.md).

