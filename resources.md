# 📚 Resource Library

Everything the guide uses, grouped by type, with the week each one belongs to. **You don't need all of it.** [plan.md](plan.md) tells you which item to use when.

Label key: 🆓 free · 💲 paid · 🏢 Amazon-internal (VPN or Midway) · ⭐ top pick · 📓 has runnable notebooks or code

> **Book access at Amazon:** O'Reilly licenses are bought per org. Check [w.amazon.com/bin/view/OReilly/](https://w.amazon.com/bin/view/OReilly/) to see whether yours has seats (O'Reilly carries Géron, Huyen and Alammar). Udemy is at [amazon.udemy.com](https://amazon.udemy.com). For course or book reimbursement, ask your manager.

---

## 1. 📖 Books

| Book | Cost | Notebooks | Best for | Weeks |
|---|---|---|---|---|
| [*Mathematics for Machine Learning*](https://mml-book.github.io/) (Deisenroth, Faisal, Ong) | 🆓 PDF | – | Linear algebra, calculus, probability | 1–2 |
| ⭐ [*An Introduction to Statistical Learning with Python* (ISLP)](https://www.statlearning.com/) (James et al.) | 🆓 PDF | 📓 [ISLP_labs](https://github.com/intro-stat-learning/ISLP_labs) | Intuitive statistics and classical ML | 2–3 |
| ⭐ *Hands-On Machine Learning*, 3rd ed. (Géron) | 💲 (O'Reilly) | 📓 [handson-ml3](https://github.com/ageron/handson-ml3) 🆓 | Practical classical ML workflow | 1–3 |
| ⭐ [*Understanding Deep Learning*](https://udlbook.github.io/udlbook/) (Prince) | 🆓 PDF | 📓 [UDL notebooks](https://github.com/udlbook/udlbook/tree/main/Notebooks) | The clearest modern deep-learning textbook | 4–7 |
| [*Deep Learning for Coders* (fastbook)](https://github.com/fastai/fastbook) (Howard & Gugger) | 🆓 notebooks | 📓 the book *is* notebooks | Top-down, practical deep learning | 6 |
| [*Dive into Deep Learning*](https://github.com/d2l-ai/d2l-en) (Zhang et al.) | 🆓 | 📓 | An alternative reference with runnable code | 4–8 |
| ⭐ *Build a Large Language Model (From Scratch)* (Raschka) | 💲 (Manning) | 📓 [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) 🆓 | Building a GPT, then fine-tuning it, step by step | 7–9 |
| *Hands-On Large Language Models* (Alammar & Grootendorst) | 💲 (O'Reilly) | 📓 [repo](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models) 🆓 | Visual intuition: embeddings, RAG, fine-tuning | 9–10 |
| ⭐ *AI Engineering* (Chip Huyen) | 💲 (O'Reilly) | [resources repo](https://github.com/chiphuyen/aie-book) | Building real LLM products: evals, RAG, agents, inference | 9–12 |
| *Programming Massively Parallel Processors*, 4th ed. (Hwu, Kirk, El Hajj) | 💲 | – | The CUDA textbook | S2–S3 |
| *Computer Architecture: A Quantitative Approach*, 6th ed. (Hennessy & Patterson) | 💲 | – | Chip design principles; ch. 7 covers AI accelerators | S1 |
| *Efficient Processing of Deep Neural Networks* (Sze, Chen, Yang, Emer) | 💲 | – | How AI accelerator chips are designed | S5 (extra) |
| ⭐ [*How to Scale Your Model* (Scaling Book)](https://jax-ml.github.io/scaling-book/) (Google DeepMind) | 🆓 web | – | Rooflines, TPUs, GPUs, sharding, inference | S1, S5, S6 |
| [*The Ultra-Scale Playbook*](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (Hugging Face) | 🆓 web | – | Multi-GPU training: data, tensor, pipeline parallelism and ZeRO | S6 |
| [*ML Engineering Open Book*](https://github.com/stas00/ml-engineering) (Stas Bekman) | 🆓 | – | Practical reference for large-scale training | S6 |

---

## 2. 🎓 Online courses (public)

| Course | Cost | What you get | Weeks |
|---|---|---|---|
| ⭐ [Karpathy, *Neural Networks: Zero to Hero*](https://karpathy.ai/zero-to-hero.html) | 🆓 | 8 lectures (~14.5 h): micrograd → makemore → GPT → tokenizer | 4–8 |
| [3Blue1Brown: Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra), [Calculus](https://www.3blue1brown.com/topics/calculus), [Neural Networks](https://www.3blue1brown.com/topics/neural-networks) | 🆓 | The best visual intuition anywhere | 1, 2, 4, 7 |
| ⭐ [Andrew Ng, *Machine Learning Specialization*](https://www.coursera.org/specializations/machine-learning-introduction) | Free to audit | Gentle, complete ML foundations with labs | 2–3 |
| [Andrew Ng, *Deep Learning Specialization*](https://www.coursera.org/specializations/deep-learning) | Free to audit | Optional extra depth on deep-learning basics | extra |
| ⭐ [fast.ai, *Practical Deep Learning for Coders*](https://course.fast.ai/) | 🆓 | Top-down: train and deploy real models fast | 6 |
| [Kaggle Learn](https://www.kaggle.com/learn) | 🆓 | Short hands-on micro-courses: Python, Pandas, ML, feature engineering | 1, 3 |
| [Hugging Face *LLM Course*](https://huggingface.co/learn/llm-course) | 🆓 | Transformers, datasets, fine-tuning with HF libraries | 9 (reference) |
| [Hugging Face *a smol course*](https://huggingface.co/learn/smol-course) | 🆓 | Compact post-training course: SFT, LoRA, preference alignment | 9 |
| ⭐ [Hugging Face *Agents Course*](https://huggingface.co/learn/agents-course) | 🆓 | Build and deploy agents | 11 |
| ⭐ [Anthropic courses](https://github.com/anthropics/courses) | 🆓 (API usage costs extra) | API basics, prompting, real-world prompting, prompt evals, tool use | 10–11 |
| ⭐ [Stanford CS336: *Language Modeling from Scratch*](https://cs336.stanford.edu/) | 🆓 videos and assignments | Build, scale and align LMs from scratch (hard) | 12, capstone |
| [Stanford CS149: *Parallel Computing*](https://gfxcourses.stanford.edu/cs149) | 🆓 assignments ([GitHub](https://github.com/stanford-cs149)) | CPU, SIMD and CUDA, plus a Trainium2 assignment | S2–S5 |
| [CMU 10-414/714: *Deep Learning Systems*](https://dlsyscourse.org/) | 🆓 | Build a PyTorch-like framework with a CUDA backend | extra |
| [MIT 6.5940: *TinyML and Efficient AI*](https://efficientml.ai/) | 🆓 | Quantization, pruning, efficient LLM deployment | extra |
| ⭐ [GPU MODE lectures](https://github.com/gpu-mode/lectures) | 🆓 | 60 lectures on CUDA, Triton, CUTLASS, FlashAttention, NCCL | S2–S6 |

---

## 3. 🏢 Amazon-internal resources

### Machine Learning University (MLU)
Portal: [portal.mlu.aws.dev](https://portal.mlu.aws.dev). Catalog and pathways: [MLU Course Catalog wiki](https://w.amazon.com/bin/view/MachineLearningUniversity/Products/Classes). For SDEs, MLU suggests the **"SDE Upskilling"** pathway on that page.

| Code | Course | Type | Week |
|---|---|---|---|
| [AIFUN](https://portal.mlu.aws.dev/courses/aifun) | AI Fundamentals: GenAI and agentic AI overview, no code | ~4 h | 0 |
| [WJUPY](https://portal.mlu.aws.dev/courses/jupyter-notebooks-mlu-self-paced/) | Jupyter Notebooks for MLU Students | ~3 h | 0 |
| [technique-math](https://portal.mlu.aws.dev/courses/technique-math/) | Mathematical Fundamentals for ML | self-paced | 1 |
| *(search: AutoGluon)* | Automate ML tasks with AutoGluon | ~8 h | 3 |
| *(search: Fine Tuning)* | Fine Tuning LLMs workshop | ~4 h | 9 |
| [BUILD](https://portal.mlu.aws.dev/courses/build/) | Building Generative AI Applications on Amazon Bedrock | course | 10 |
| [OPTIM](https://portal.mlu.aws.dev/courses/optim/) | Optimizing Generative AI Applications on Amazon Bedrock | course | 10 |
| [AGRAG](https://portal.mlu.aws.dev/courses/agrag/) | Agentic AI: Retrieval Augmented Generation | course | 10 |
| *(search: Advanced Prompt Engineering)* | Advanced Prompt Engineering for LLMs workshop | ~4 h | 10 |
| [AGESS](https://portal.mlu.aws.dev/courses/agess/) | Agentic AI: Essential Concepts for Builders, no code | course | 11 |
| [AGAPP](https://portal.mlu.aws.dev/courses/agapp/) | Agentic AI Applications: From Concept to Code | course | 11 |
| [AGCON](https://portal.mlu.aws.dev/courses/agcon/) | Agentic AI: Context Management | course | 11 |
| [AGMAC](https://portal.mlu.aws.dev/courses/agmac/) | Agentic AI: Multi-Agent Collaboration | course | 11 |
| [LEVAL](https://portal.mlu.aws.dev/courses/leval/) | LLM Evaluation | course | 11 |
| [ACORE](https://portal.mlu.aws.dev/courses/acore/) | Agentic AI: From Prototype toward Production with AgentCore | course | 11 |
| [REASN](https://portal.mlu.aws.dev/courses/reasn/) | Advancing Reasoning in AI Systems | course | 12 |
| [LLMOP](https://portal.mlu.aws.dev/courses/operationalizing-gen-ai-llmops/) | Operationalizing Generative AI with LLMOps | course | 12 |
| [RAIFU](https://portal.mlu.aws.dev/courses/rai-foundations/) · [RAISP](https://portal.mlu.aws.dev/courses/responsible-ai-security-privacy/) | Responsible AI: Foundations · Security and Privacy | course | any |
| [AGCOD](https://portal.mlu.aws.dev/courses/agcod/) | Agentic AI: Coding with Agents | course | any |

**Public MLU material (🆓, works outside VPN):**
- [MLU-Explain](https://mlu-explain.github.io/): interactive visual articles (linear and logistic regression, decision trees, random forests, bias-variance, cross-validation, ROC, neural networks).
- MLU Accelerated courses with YouTube lectures and 📓 notebooks:
  - Tabular: [videos](https://www.youtube.com/playlist?list=PL8P_Z6C4GcuVQZCYf_ZnMoIWLLKGx9Mi2), [notebooks](https://github.com/aws-samples/aws-machine-learning-university-accelerated-tab)
  - NLP: [videos](https://www.youtube.com/playlist?list=PL8P_Z6C4GcuWfAq8Pt6PBYlck4OprHXsw), [notebooks](https://github.com/aws-samples/aws-machine-learning-university-accelerated-nlp)
  - Computer vision: [videos](https://www.youtube.com/playlist?list=PL8P_Z6C4GcuU4knhhCouJujFZ2tTqU-Ta), [notebooks](https://github.com/aws-samples/aws-machine-learning-university-accelerated-cv)

### AI hardware, Trainium and NKI (hardware track)
| Resource | What | Week |
|---|---|---|
| [TFC "1P AI Hardware and Neuron": Advanced path](https://w.amazon.com/bin/view/AWS/Teams/Technical_Feedback_Communities/AIML/FocusAreas/1PAIHardwareAndNeuron/Advanced) (and the Expert path) | Structured Neuron curriculum: NeuronCore engines, SBUF/PSUM, numerics, collectives, NKI | S5–S6 |
| [NKI Bootcamp (May 2026)](https://broadcast.amazon.com/channels/80392/playlists/78814) | Broadcast playlist: writing and optimizing NKI kernels | S5 |
| [Programming with NKI](https://broadcast.amazon.com/videos/1323744) | Broadcast talk | S5 |
| [NKI wiki](https://w.amazon.com/bin/view/AWS/Neuron/NKI) | Internal hub for NKI docs and talks | S5 |

### Building GenAI at Amazon
- [BuilderHub: Generative AI for Builders](https://docs.hub.amazon.dev/gen-ai): approved patterns, internal Bedrock guidance, and a starter RAG app (Week 10 onward).

---

## 4. 📓 Notebooks and code repos (all 🆓)

**Tip:** open any of these in Colab by replacing `github.com/` with `colab.research.google.com/github/` in the notebook URL.

| Repo | What's inside | Weeks |
|---|---|---|
| [ageron/handson-ml3](https://github.com/ageron/handson-ml3) | Notebooks for every Géron chapter, plus NumPy, Pandas, linear algebra and calculus primers | 1–3 |
| [intro-stat-learning/ISLP_labs](https://github.com/intro-stat-learning/ISLP_labs) | Python labs for every ISLP chapter | 2–3 |
| [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) | Notebooks for each Zero to Hero lecture | 4–7 |
| [karpathy/micrograd](https://github.com/karpathy/micrograd) · [makemore](https://github.com/karpathy/makemore) · [nanoGPT](https://github.com/karpathy/nanoGPT) | Reference code for Weeks 4, 5 and 7 | 4–7 |
| [karpathy/minbpe](https://github.com/karpathy/minbpe) | BPE tokenizer, with a step-by-step [exercise](https://github.com/karpathy/minbpe/blob/master/exercise.md) | 8 |
| [karpathy/build-nanogpt](https://github.com/karpathy/build-nanogpt) | GPT-2 reproduction, commit by commit | 8 |
| [karpathy/llm.c](https://github.com/karpathy/llm.c) · [nanochat](https://github.com/karpathy/nanochat) | GPT-2 in raw C/CUDA · a full-stack ChatGPT clone | stretch |
| [udlbook/udlbook Notebooks](https://github.com/udlbook/udlbook/tree/main/Notebooks) | One notebook per UDL chapter | 4–7 |
| [fastai/fastbook](https://github.com/fastai/fastbook) | The full fast.ai book as notebooks | 6 |
| [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | Code and exercises for every Raschka chapter | 7–9 |
| [HandsOnLLM/Hands-On-Large-Language-Models](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models) | Colab notebooks for each chapter | 9–10 |
| [huggingface/smol-course](https://github.com/huggingface/smol-course) · [agents-course](https://github.com/huggingface/agents-course) · [notebooks](https://github.com/huggingface/notebooks) | HF course notebooks | 9–11 |
| [anthropics/courses](https://github.com/anthropics/courses) · [prompt-eng-interactive-tutorial](https://github.com/anthropics/prompt-eng-interactive-tutorial) | Prompting, evals, tool use | 10–11 |
| [EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | Standard LLM benchmarking tool | 12 |
| [siboehm/SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA) | Step-by-step CUDA matmul optimization | S3 |
| [gpu-mode/lectures](https://github.com/gpu-mode/lectures) · [reference-kernels](https://github.com/gpu-mode/reference-kernels) | Lecture code · kernel competition problems | S2–S6 |
| [aws-neuron/nki-samples](https://github.com/aws-neuron/nki-samples) | NKI kernel examples for Trainium | S5 |
| [stanford-cs149](https://github.com/stanford-cs149) · [stanford-cs336](https://github.com/stanford-cs336) | Course assignments | S2–S5, 12 |
| [adam-maj/tiny-gpu](https://github.com/adam-maj/tiny-gpu) | A minimal GPU written in Verilog, for learning chip design | extra |

---

## 5. 🏋️ Practice platforms and workbooks

| Platform | What you practice | Cost | Weeks |
|---|---|---|---|
| [Kaggle competitions](https://www.kaggle.com/competitions) | Real datasets with leaderboards | 🆓 | 2–3 |
| [Deep-ML](https://www.deep-ml.com/) | LeetCode-style ML, linear algebra and deep-learning coding problems | free tier | 1–8 |
| ⭐ [Tensor Puzzles](https://github.com/srush/Tensor-Puzzles) (Sasha Rush) | 21 puzzles on broadcasting and tensor thinking | 🆓 | 4 |
| ⭐ [GPU Puzzles](https://github.com/srush/GPU-Puzzles) | 14 CUDA puzzles in Colab | 🆓 | S2 |
| ⭐ [Triton Puzzles](https://github.com/srush/Triton-Puzzles) | Triton kernel puzzles | 🆓 | S4 |
| [LeetGPU](https://leetgpu.com/) | GPU programming problems that run in the browser | free tier | S2–S4 |
| [KernelBench](https://github.com/ScalingIntelligence/KernelBench) | Benchmark of real PyTorch ops to rewrite as fast kernels | 🆓 | S4 |
| [drills.md](drills.md) (this folder) | Hardware and kernels self-test, with answers | 🆓 | S1–S6 |

---

## 6. 🗂 Datasets

Load Hugging Face datasets with `from datasets import load_dataset` (run `pip install datasets` first).

| Dataset | What it is | Size | Week | How to load |
|---|---|---|---|---|
| California Housing | House prices with 8 numeric features | 20K rows | 1 | `sklearn.datasets.fetch_california_housing()` |
| [Titanic](https://www.kaggle.com/c/titanic) | Predict passenger survival | 891 rows | 2 | Kaggle download |
| [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult) | Predict whether income is over $50K | 48K rows | 2–3 | UCI download |
| [House Prices (Ames)](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) | 79 features, regression | 1.5K rows | 3 | Kaggle download |
| [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic) | A modern Titanic-style classification task | 8.7K rows | 3 | Kaggle download |
| MNIST / [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) | 28×28 digits / clothing images | 70K images | 4 | `torchvision.datasets.MNIST(root, download=True)` |
| [names.txt](https://raw.githubusercontent.com/karpathy/makemore/master/names.txt) | First names | 32K names | 5 | `wget` |
| [Oxford-IIIT Pets](https://www.robots.ox.ac.uk/~vgg/data/pets/) | 37 cat and dog breeds | 7.4K images | 6 | fast.ai `untar_data(URLs.PETS)` |
| [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | 10-class small images | 60K images | 6 | `torchvision.datasets.CIFAR10` |
| [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) | Shakespeare plays | 1 MB | 7 | `wget` |
| ⭐ [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | Simple synthetic children's stories | ~2M stories | 8 | `load_dataset("roneneldan/TinyStories")` |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | High-quality educational web text | `sample-10BT` = 10B tokens | 8 | `load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", streaming=True)` |
| [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | Spam vs. not spam | 5.6K messages | 9 | UCI download (Raschka ch. 6 downloads it for you) |
| [Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | Human-written instruction/response pairs | 15K | 9 | `load_dataset("databricks/databricks-dolly-15k")` |
| [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | Synthetic instruction/response pairs | 52K | 9 | `load_dataset("tatsu-lab/alpaca")` |
| [UltraFeedback (binarized)](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) | Chosen vs. rejected answer pairs, for DPO | ~60K pairs | 9 | `load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")` |
| ⭐ [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact) + [qrels](https://huggingface.co/datasets/BeIR/scifact-qrels) | Scientific abstracts, queries and relevance labels | 5K docs, 300 test queries | 10 | `load_dataset("BeIR/scifact", "corpus")`, `"queries"`, and `load_dataset("BeIR/scifact-qrels")` |
| [SQuAD v2](https://huggingface.co/datasets/rajpurkar/squad_v2) | Reading-comprehension Q&A, including unanswerable questions | 150K | 10 | `load_dataset("rajpurkar/squad_v2")` |
| ⭐ [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) | Multi-hop questions | 113K | 11 | `load_dataset("hotpotqa/hotpot_qa", "distractor")` |
| [GAIA](https://huggingface.co/datasets/gaia-benchmark/GAIA) | Hard general-assistant tasks (gated; request access) | ~450 | 11 | HF, after approval |
| [τ-bench](https://github.com/sierra-research/tau-bench) | Tool-using customer-service agent tasks | – | 11 | GitHub |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | Grade-school math word problems | 8.5K | 12 | `load_dataset("openai/gsm8k", "main")` |
| [MMLU](https://huggingface.co/datasets/cais/mmlu) | Multiple-choice questions across 57 subjects | ~16K | 12 | `load_dataset("cais/mmlu", "all")` |

---

## 7. 📄 Papers (in reading order)

Tip: read the abstract, look at the figures, read the introduction and conclusion, and only then the method. Don't get stuck on the math the first time through.

| # | Paper | Why it matters | Week |
|---|---|---|---|
| 1 | [Bengio et al. 2003, *A Neural Probabilistic Language Model*](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf) | The first neural language model (Karpathy L3) | 5 |
| 2 | [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017) | The Transformer | 7 |
| 3 | [GPT-2: *Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (2019) | The GPT recipe | 8 |
| 4 | [GPT-3: *Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165) (2020) | Scale leads to in-context learning | 8 |
| 5 | [InstructGPT](https://arxiv.org/abs/2203.02155) (2022) | SFT plus RLHF turns a base model into an assistant | 9 |
| 6 | [LoRA](https://arxiv.org/abs/2106.09685) (2021) | Cheap fine-tuning | 9 |
| 7 | [DPO](https://arxiv.org/abs/2305.18290) (2023) | Preference tuning without RL | 9 |
| 8 | [RAG](https://arxiv.org/abs/2005.11401) (2020) | Retrieval plus generation | 10 |
| 9 | [ReAct](https://arxiv.org/abs/2210.03629) (2022) | Reasoning plus acting, the agent pattern | 11 |
| 10 | [Chinchilla](https://arxiv.org/abs/2203.15556) (2022) | Compute-optimal scaling | 12 |
| 11 | [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025) | Reasoning through reinforcement learning | 12 |
| 12 | [TPU: *In-Datacenter Performance Analysis of a TPU*](https://arxiv.org/abs/1704.04760) (2017) | Why systolic accelerators exist | S5 |
| 13 | [FlashAttention](https://arxiv.org/abs/2205.14135) (2022) | Attention designed around memory traffic | S4 |
| 14 | [FlashAttention-2](https://arxiv.org/abs/2307.08691) (2023) | Better GPU work partitioning | S4 |
| 15 | [vLLM / PagedAttention](https://arxiv.org/abs/2309.06180) (2023) | Memory-efficient LLM serving | S6 |

---

## 8. 💻 Compute (where to run things)

| Option | Cost | Good for |
|---|---|---|
| ⭐ [Google Colab](https://colab.research.google.com) | 🆓 T4 GPU (session limits apply) | Everything in Weeks 1–9 and S1–S4 |
| [Kaggle Notebooks](https://www.kaggle.com/code) | 🆓 GPU with a weekly quota (verify your phone) | Longer training runs |
| [SageMaker Studio Lab](https://studiolab.sagemaker.aws/) | 🆓 with limited GPU | An alternative to Colab |
| Your Mac (Apple MPS) | 🆓 | Weeks 1–5, small models, `roofline_bench.py --quick` |
| [LeetGPU](https://leetgpu.com/) | 🆓 tier | CUDA practice without a GPU |
| NKI CPU simulator | 🆓 | Trainium kernels without hardware (S5) |
| Rented GPUs (Lambda, RunPod, Modal and others) | 💲 per hour | GPT-2 reproduction, H100 experiments (optional) |
