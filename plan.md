# 📅 The Weekly Guide

Every week uses the same layout, explained in [README.md](README.md). **Read 💡 Big idea first, then follow 🗓 Day by day.**

Label key: 🆓 free · 💲 paid (a free alternative is always listed) · 🏢 Amazon-internal · ⭐ do this one if you're short on time

> **Open any GitHub notebook in Colab:** replace `https://github.com/` with `https://colab.research.google.com/github/` in the URL.
> Example: `https://colab.research.google.com/github/ageron/handson-ml3/blob/main/tools_numpy.ipynb`

**Jump to:** [Week 0](#week-0--setup) · [Phase 1](#phase-1--foundations-weeks-14) · [Phase 2](#phase-2--deep-learning--llms-weeks-58) · [Phase 3](#phase-3--applied-llms-weeks-912) · [Hardware track](#hardware-track--chips-cores-and-kernels-s1s6)

---

## Week 0 · Setup

> 💡 **Big idea:** Set up your tools once, properly, so that from Week 1 onward you spend all your time learning and none of it fighting setup.

🎯 **By the end you have:** a free cloud GPU that works, a GitHub learning journal, and access to Amazon's internal courses.

**Checklist (about 3–5 hours):**
- [ ] **Google Colab:** open [colab.research.google.com](https://colab.research.google.com), choose Runtime → Change runtime type → **T4 GPU**, then run `import torch; print(torch.cuda.is_available())`. It should print `True`.
- [ ] **Kaggle account** ([kaggle.com](https://www.kaggle.com)): verify your phone number to unlock the free GPU notebooks.
- [ ] **Hugging Face account** ([huggingface.co](https://huggingface.co)), for models, datasets and Spaces.
- [ ] **GitHub repo `ml-journey`:** one folder per week, plus a `journal.md` where you write a daily paragraph.
- [ ] **Local Python** (optional):
  ```bash
  python3 -m venv ~/ml-env && source ~/ml-env/bin/activate
  pip install numpy pandas matplotlib scikit-learn torch jupyterlab
  ```
- [ ] 🏢 **MLU portal:** sign in at [portal.mlu.aws.dev](https://portal.mlu.aws.dev). Enroll in **AI Fundamentals (AIFUN)**, about 4 hours with no code, as your big-picture warm-up. If Jupyter is new to you, also take **Jupyter Notebooks for MLU Students (WJUPY)**.
- [ ] 🏢 **Book access:** check whether your org has O'Reilly seats ([w.amazon.com/bin/view/OReilly/](https://w.amazon.com/bin/view/OReilly/)). O'Reilly carries Géron, Huyen and Alammar. Udemy is available at [amazon.udemy.com](https://amazon.udemy.com).
- [ ] Bookmark [glossary.md](glossary.md).

> ⚠️ **Safety rule for the whole course:** never upload Amazon-internal code, documents or customer data to Colab, Kaggle, Hugging Face or any personal account. Use the public datasets listed in each week.

---

# Phase 1 · Foundations (Weeks 1–4)

## Week 1 · Python, NumPy and linear algebra

> 💡 **Big idea:** In ML, all data becomes **tables of numbers** (vectors and matrices), and a model is mostly **matrix multiplications**. A vector is an arrow or point. A matrix is a machine that transforms space. A dot product measures how similar two vectors are. Embeddings, attention and GPUs, everything later, is built on these three ideas.

🎯 **By Sunday you can:** use NumPy fluently, explain matrix multiplication in pictures, and fit a linear regression two different ways.

| | Resource | Time |
|---|---|---|
| 📺 Watch | ⭐ [3Blue1Brown, *Essence of Linear Algebra*](https://www.3blue1brown.com/topics/linear-algebra) 🆓 (the whole series) | 3 h |
| 📖 Read | [*Mathematics for Machine Learning*](https://mml-book.github.io/), ch. 2 (Linear Algebra) 🆓 | 3 h |
| 🏢 Amazon | MLU **Mathematical Fundamentals for ML** ([portal.mlu.aws.dev/courses/technique-math/](https://portal.mlu.aws.dev/courses/technique-math/)) | 2–3 h |
| 📓 Notebooks | ⭐ Géron's [`tools_numpy.ipynb`](https://github.com/ageron/handson-ml3/blob/main/tools_numpy.ipynb) and [`math_linear_algebra.ipynb`](https://github.com/ageron/handson-ml3/blob/main/math_linear_algebra.ipynb) 🆓. If your Python is rusty, also do [Kaggle Learn](https://www.kaggle.com/learn) *Python* and *Pandas* 🆓 | 4 h |
| 🗂 Data | **California Housing**, built into scikit-learn: [`fetch_california_housing()`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html) | – |
| 🛠 Build | Linear regression two ways (below) | 8 h |

🗓 **Day by day**
- **Mon:** 3B1B videos 1–4 (vectors, linear transformations, matrix multiplication)
- **Tue:** 3B1B videos 5–9, plus `tools_numpy.ipynb`
- **Wed:** MML ch. 2.1–2.4, plus `math_linear_algebra.ipynb`
- **Thu:** MML ch. 2.5–2.7, plus the rest of the 3B1B series (dot products, eigenvectors)
- **Fri:** MLU Math Fundamentals, or catch up
- **Sat–Sun:** 🛠 Build

🛠 **Build: `week01/linreg.py`**
1. Load California Housing and standardize each feature (subtract the mean, divide by the standard deviation).
2. **Closed form:** solve `w = (XᵀX)⁻¹Xᵀy` with `np.linalg.solve`.
3. **Gradient descent:** loop on `w -= lr * (2/n) * Xᵀ(Xw − y)` and plot the loss falling.
4. Check that both answers match `sklearn.linear_model.LinearRegression`.
5. In the README, explain when gradient descent beats the closed form (hint: think about huge datasets).

✅ **Done when you can answer without notes:**
1. What does multiplying a vector by a matrix do, geometrically?
2. What does a dot product tell you about two vectors?
3. If `X` has shape `(n, d)`, what are the shapes of `w`, `Xw` and `XᵀX`?
4. Why does gradient descent need standardized features?

🆘 **Stuck?** Shape errors: print `.shape` after every line. Loss exploding: lower the learning rate or check that you standardized. `@` is matrix multiplication; `*` is element-wise.

---

## Week 2 · Calculus, probability and your first ML models

> 💡 **Big idea:** **Learning = minimizing a loss.** The loss measures how wrong the model is. The derivative tells you which direction is downhill, and gradient descent takes small steps that way. Logistic regression is a straight line plus a "squash" function (sigmoid) that turns any number into a probability between 0 and 1.

🎯 **By Sunday you can:** derive a gradient, explain loss, overfitting and bias vs. variance, and submit to your first Kaggle competition.

| | Resource | Time |
|---|---|---|
| 📺 Watch | ⭐ [Andrew Ng, *ML Specialization*](https://www.coursera.org/specializations/machine-learning-introduction), Course 1, weeks 1–3 (free to audit) | 7 h |
| 📺 Watch | [3Blue1Brown, *Essence of Calculus*](https://www.3blue1brown.com/topics/calculus), videos 1–4 🆓, plus StatQuest on YouTube: *Logistic Regression*, *Maximum Likelihood*, *Bias and Variance* 🆓 | 2 h |
| 📖 Read | [*An Introduction to Statistical Learning with Python* (ISLP)](https://www.statlearning.com/), ch. 2 and 4.1–4.3 🆓. The most readable stats book there is | 3 h |
| 🏢 Amazon | [MLU-Explain](https://mlu-explain.github.io/) 🆓 (public interactive articles by Amazon MLU): *Linear Regression*, *Logistic Regression*, *Bias-Variance Tradeoff* | 1 h |
| 📓 Notebooks | Ng's in-browser labs. Géron's [`math_differential_calculus.ipynb`](https://github.com/ageron/handson-ml3/blob/main/math_differential_calculus.ipynb). [ISLP labs](https://github.com/intro-stat-learning/ISLP_labs), ch. 4 🆓 | 3 h |
| 🗂 Data | ⭐ [Kaggle Titanic](https://www.kaggle.com/c/titanic). Extra: [UCI Adult Income](https://archive.ics.uci.edu/dataset/2/adult) | – |
| 🛠 Build | Logistic regression from scratch, plus a Kaggle submission | 7 h |

🗓 **Day by day**
- **Mon:** 3B1B Calculus videos 1–4, plus the StatQuest videos
- **Tue:** Ng Course 1, week 1 (linear regression, gradient descent)
- **Wed:** Ng week 2 (multiple features, feature scaling), plus the calculus notebook
- **Thu:** Ng week 3 (logistic regression, overfitting), plus MLU-Explain
- **Fri:** ISLP ch. 2 and 4, plus the ISLP ch. 4 lab
- **Sat–Sun:** 🛠 Build

🛠 **Build: `week02/logreg.py`**
1. Prepare Titanic features: `Pclass`, `Sex` (as 0/1), `Age` (fill missing values with the median), `Fare`, `SibSp`, `Parch`.
2. Implement `sigmoid`, the binary cross-entropy loss and its gradient `Xᵀ(σ(Xw) − y)/n` in NumPy.
3. Train with gradient descent and report accuracy on an 80/20 split.
4. Compare with `sklearn.linear_model.LogisticRegression`, then submit to Kaggle. A score of about 0.75–0.78 is normal.

✅ **Done when you can answer without notes:**
1. What is a loss function, and what does gradient descent do with it?
2. Why use cross-entropy rather than squared error for classification?
3. What are overfitting and underfitting? What do bias and variance mean?
4. What does the sigmoid output mean?

🆘 **Stuck?** Loss is `NaN`: clip probabilities with `np.clip(p, 1e-7, 1-1e-7)`. Low accuracy: check you standardized features and encoded `Sex`.

---

## Week 3 · Classical ML for tables

> 💡 **Big idea:** For spreadsheet-style data, **decision trees and gradient boosting usually beat neural networks**. The real skill is the *workflow*: split the data honestly, start with a simple baseline, engineer features, validate with cross-validation, and study your errors. Professionals spend 80% of their time here.

🎯 **By Sunday you can:** run a complete, honest ML project and explain precision, recall, cross-validation and data leakage.

| | Resource | Time |
|---|---|---|
| 📺 Watch | ⭐ MLU **Accelerated Tabular Data** ([YouTube playlist](https://www.youtube.com/playlist?list=PL8P_Z6C4GcuVQZCYf_ZnMoIWLLKGx9Mi2), [notebooks](https://github.com/aws-samples/aws-machine-learning-university-accelerated-tab)) 🆓. Ng Course 2, week 4 (decision trees) | 5 h |
| 📖 Read | ⭐ Géron, *Hands-On Machine Learning* 💲 ch. 2 (end-to-end project), 3 (classification), 6–7 (trees, ensembles). Free alternative: ISLP ch. 5 and 8 🆓 | 4 h |
| 🏢 Amazon | [MLU-Explain](https://mlu-explain.github.io/): *Decision Trees*, *Random Forest*, *Train/Test/Validation*, *Cross-Validation*, *Precision & Recall*, *ROC & AUC* 🆓. Optional: search the MLU catalog for **AutoGluon** | 2 h |
| 📓 Notebooks | Géron notebooks [`02`](https://github.com/ageron/handson-ml3/blob/main/02_end_to_end_machine_learning_project.ipynb), `03`, `06`, `07` from the [handson-ml3 repo](https://github.com/ageron/handson-ml3). ⭐ [Kaggle Learn](https://www.kaggle.com/learn) *Intro to ML* and *Intermediate ML* (pipelines, XGBoost, leakage) 🆓 | 4 h |
| 🗂 Data | ⭐ [Kaggle House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques). Extra: [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic) | – |
| 🛠 Build | An end-to-end House Prices project | 8 h |

🗓 **Day by day**
- **Mon:** Géron ch. 2, plus notebook 02
- **Tue:** Kaggle Learn *Intro to ML* and *Intermediate ML*
- **Wed:** Géron ch. 3, plus MLU-Explain on precision/recall and ROC
- **Thu:** Géron ch. 6–7, plus Ng's decision-trees week
- **Fri:** MLU Accelerated Tabular videos
- **Sat–Sun:** 🛠 Build

🛠 **Build: `week03/house_prices/`**
1. **Baseline:** predict the median price for every house and record the score. Every later model must beat this.
2. Build a scikit-learn `Pipeline` with a `ColumnTransformer` (impute, scale, one-hot encode).
3. Compare linear → random forest → XGBoost or LightGBM using 5-fold cross-validation.
4. Engineer 3 features (for example total square footage, house age, total bathrooms) and measure whether each helped.
5. **Error analysis:** look at the 20 worst predictions. What do they have in common?
6. Submit to Kaggle. In the README, put a results table (model → CV score) and your lessons.

✅ **Done when you can answer without notes:**
1. What is data leakage? Give one example.
2. Why use cross-validation instead of a single train/test split?
3. In a spam filter, what do precision and recall each mean?
4. Why don't tree models need feature scaling?

🆘 **Stuck?** Skewed prices: predict `log(SalePrice)`, which is what the competition scores. Errors on text columns: one-hot encode them inside the `ColumnTransformer`.

---

## Week 4 · Neural networks from scratch

> 💡 **Big idea:** A neural network is just **stacked layers of "multiply by weights, add, then bend"** (the bend is a nonlinearity such as ReLU). **Backpropagation** is the chain rule from calculus, applied automatically from the output back to every weight, so each weight learns which direction to move to reduce the loss.

🎯 **By Sunday you can:** build your own tiny autograd engine and train a PyTorch network to over 97% on MNIST.

| | Resource | Time |
|---|---|---|
| 📺 Watch | ⭐ [Karpathy, *Zero to Hero* L1: micrograd](https://karpathy.ai/zero-to-hero.html) (2h25m) 🆓. [3Blue1Brown, *Neural Networks*](https://www.3blue1brown.com/topics/neural-networks), ch. 1–4 🆓 | 4 h |
| 📖 Read | [*Understanding Deep Learning* (UDL)](https://udlbook.github.io/udlbook/), ch. 3–4 🆓. [PyTorch "Learn the Basics"](https://pytorch.org/tutorials/beginner/basics/intro.html) 🆓 | 4 h |
| 🏢 Amazon | [MLU-Explain](https://mlu-explain.github.io/): *Neural Networks* 🆓 | 0.5 h |
| 📓 Notebooks | [karpathy/micrograd](https://github.com/karpathy/micrograd) and [nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) notebooks. [UDL notebooks](https://github.com/udlbook/udlbook/tree/main/Notebooks), ch. 3–4. ⭐ [Tensor Puzzles](https://github.com/srush/Tensor-Puzzles) 🆓 (21 puzzles that build tensor intuition) | 4 h |
| 🗂 Data | **MNIST** and [**Fashion-MNIST**](https://github.com/zalandoresearch/fashion-mnist), via `torchvision.datasets` | – |
| 🛠 Build | micrograd from memory, plus an MNIST MLP | 8 h |

🗓 **Day by day**
- **Mon:** 3B1B Neural Networks ch. 1–4
- **Tue:** Karpathy micrograd, first half (code along)
- **Wed:** micrograd, second half
- **Thu:** UDL ch. 3–4, plus Tensor Puzzles 1–10
- **Fri:** PyTorch "Learn the Basics", plus Tensor Puzzles 11–21
- **Sat–Sun:** 🛠 Build

🛠 **Build: `week04/`**
1. **`micrograd.py`, from a blank file:** a `Value` class with `+`, `*`, `tanh` and `backward()` (using a topological sort). Train a tiny MLP on 4 toy points. Check your gradients against PyTorch on the same expression.
2. **`mnist.py`:** a PyTorch MLP (784 → 256 → 256 → 10, ReLU, Adam) trained for about 5 epochs. Reach **over 97% test accuracy**.

✅ **Done when you can answer without notes:**
1. Explain backprop as "the chain rule, applied backwards".
2. Why does a network need nonlinearities? What happens without them?
3. What are the 5 steps of a training loop? (forward, loss, zero grad, backward, step)
4. What happens if the learning rate is too high? Too low?

🆘 **Stuck?** Gradients keep growing between steps: you forgot `optimizer.zero_grad()`. micrograd gradients are wrong: build the same expression in PyTorch and compare node by node.

### 🏁 Phase 1 checkpoint
Before Week 5, explain these to a friend in 5 minutes: gradient descent, train/validation/test splits, overfitting, and backprop. Review any weak spot for one day.

---

# Phase 2 · Deep learning → LLMs (Weeks 5–8)

## Week 5 · How a model learns language

> 💡 **Big idea:** A language model does one thing: **predict the next character or token**. Start by simply *counting* which letter follows which (a bigram model), then replace the counts with a neural network that can generalize. Along the way you'll see why deep networks become unstable, and how smart initialization and normalization fix that.

🎯 **By Sunday you can:** build a character-level language model and run disciplined experiments.

| | Resource | Time |
|---|---|---|
| 📺 Watch | ⭐ [Karpathy L2 (makemore: bigram), L3 (MLP), L4 (activations and BatchNorm)](https://karpathy.ai/zero-to-hero.html) 🆓 | 5 h |
| 📖 Read | [UDL](https://udlbook.github.io/udlbook/) ch. 5–7 (loss functions, fitting models, initialization) 🆓. The paper behind L3: [Bengio et al. 2003, *A Neural Probabilistic Language Model*](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf) | 4 h |
| 📓 Notebooks | [nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) makemore notebooks. [makemore repo](https://github.com/karpathy/makemore). [UDL notebooks](https://github.com/udlbook/udlbook/tree/main/Notebooks), ch. 5–7 | 4 h |
| 🗂 Data | ⭐ [`names.txt`](https://raw.githubusercontent.com/karpathy/makemore/master/names.txt) (32K names) | – |
| 🛠 Build | A name generator, plus an experiment log | 8 h |

🗓 **Day by day**
- **Mon:** L2, first half (counting bigrams)
- **Tue:** L2, second half (the neural bigram)
- **Wed:** L3, plus the Bengio paper (sections 1–3)
- **Thu:** L4
- **Fri:** UDL ch. 5–7
- **Sat–Sun:** 🛠 Build

🛠 **Build: `week05/makemore/`**
1. Counting bigram → neural bigram → MLP (Bengio-style), with train/val/test splits.
2. **Experiment log** in a table: change one setting at a time (embedding size, hidden size, context length, learning rate) and record the validation loss. **Aim for a validation loss below about 2.2.**
3. Plot histograms of the tanh activations before and after fixing the initialization and adding BatchNorm.

✅ **Done when you can answer without notes:**
1. What is negative log-likelihood, and why do we minimize it?
2. What goes wrong with bad initialization? (saturated tanh, dead neurons)
3. What does BatchNorm do, in one sentence?
4. Why do we need a validation set *and* a test set?

🆘 **Stuck?** Initial loss is far above `−log(1/27) ≈ 3.3`: the initial output weights are too large, so scale them down.

---

## Week 6 · Training deep nets well (with images)

> 💡 **Big idea:** Most deep-learning success comes from **careful training**: good initialization, normalization, the right learning rate, data augmentation and, above all, **transfer learning**. Transfer learning means starting from a model that already learned from millions of images and tweaking it, instead of starting from zero.

🎯 **By Sunday you can:** fine-tune a pretrained model and deploy it as a public web app.

| | Resource | Time |
|---|---|---|
| 📺 Watch | ⭐ [fast.ai *Practical Deep Learning*](https://course.fast.ai/), lessons 1–3 🆓 (lesson 2 covers deployment). [Karpathy L5 (*Backprop Ninja*) and L6 (*WaveNet*)](https://karpathy.ai/zero-to-hero.html) 🆓 | 8 h |
| 📖 Read | [fastbook](https://github.com/fastai/fastbook) ch. 1, 2 and 4 🆓 (the free book behind the course). [Karpathy, *A Recipe for Training Neural Networks*](https://karpathy.github.io/2019/04/25/recipe/) 🆓. UDL ch. 9–11 (regularization, CNNs, ResNets) 🆓 | 4 h |
| 🏢 Amazon | MLU **Accelerated Computer Vision** ([YouTube playlist](https://www.youtube.com/playlist?list=PL8P_Z6C4GcuU4knhhCouJujFZ2tTqU-Ta), [notebooks](https://github.com/aws-samples/aws-machine-learning-university-accelerated-cv)) 🆓 | optional |
| 📓 Notebooks | [fastbook](https://github.com/fastai/fastbook) notebooks (Colab or Kaggle). The *Backprop Ninja* notebook in [nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) | – |
| 🗂 Data | ⭐ [Oxford-IIIT Pets](https://www.robots.ox.ac.uk/~vgg/data/pets/) (fast.ai loads it with `untar_data(URLs.PETS)`). Extra: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | – |
| 🛠 Build | A pet-breed classifier deployed to a Hugging Face Space | 7 h |

🗓 **Day by day**
- **Mon:** fast.ai lesson 1, plus fastbook ch. 1
- **Tue:** fast.ai lesson 2 (deployment), plus fastbook ch. 2
- **Wed:** fast.ai lesson 3, plus fastbook ch. 4
- **Thu:** Karpathy L5 (*Backprop Ninja*), plus the "Recipe" blog post
- **Fri:** Karpathy L6, plus UDL ch. 11 (ResNets)
- **Sat–Sun:** 🛠 Build

🛠 **Build: `week06/pets/`**
1. Fine-tune a pretrained CNN on the 37 pet breeds. **Aim for over 90% accuracy.**
2. Plot the training and validation loss curves, and look at the confusion matrix. Which breeds get mixed up?
3. Export the model, wrap it in a small Gradio app, and deploy it to a **Hugging Face Space** so you have a public link.
4. Finish all the *Backprop Ninja* exercises.

✅ **Done when you can answer without notes:**
1. What is transfer learning, and why does it work?
2. Looking at loss curves, how do you spot overfitting versus underfitting?
3. What does a residual (skip) connection solve?
4. Why does data augmentation help?

🆘 **Stuck?** The Space build fails: pin versions in `requirements.txt`. Colab disconnects: save checkpoints to Google Drive.

---

## Week 7 · Attention and Transformers ⭐ the most important week

> 💡 **Big idea:** **Attention** lets every token "look at" the other tokens and pull in what's relevant. Each token emits a **Query** ("what am I looking for?"), a **Key** ("what do I contain?") and a **Value** ("what I'll share"). Query·Key scores decide how much of each Value to mix in. Stack *attention + MLP + residual connections + LayerNorm* many times and you get the **Transformer**, the architecture inside every modern LLM.

🎯 **By Sunday you can:** write a GPT from a blank file and explain every line.

| | Resource | Time |
|---|---|---|
| 📺 Watch | ⭐ [Karpathy L7, *Let's build GPT*](https://karpathy.ai/zero-to-hero.html) (1h56m, watch it twice) 🆓. [3Blue1Brown, *Neural Networks*](https://www.3blue1brown.com/topics/neural-networks), ch. 5–7 (GPT, attention, MLPs) 🆓 | 6 h |
| 📖 Read | ⭐ [Jay Alammar, *The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/) 🆓. Raschka, *Build a Large Language Model (From Scratch)* 💲 ch. 3–4 ([code is free](https://github.com/rasbt/LLMs-from-scratch)). UDL ch. 12 🆓. Paper: [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (read section 3 first) | 5 h |
| 🏢 Amazon | MLU **Accelerated NLP** ([YouTube playlist](https://www.youtube.com/playlist?list=PL8P_Z6C4GcuWfAq8Pt6PBYlck4OprHXsw), [notebooks](https://github.com/aws-samples/aws-machine-learning-university-accelerated-nlp)) 🆓 | optional |
| 📓 Notebooks | [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) (`shakespeare_char` config). [Raschka ch03 and ch04 notebooks](https://github.com/rasbt/LLMs-from-scratch) | – |
| 🗂 Data | ⭐ [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) (1 MB) | – |
| 🛠 Build | A Shakespeare GPT, plus an ablation table | 8 h |

🗓 **Day by day**
- **Mon:** 3B1B ch. 5–7, plus *The Illustrated Transformer*
- **Tue:** Karpathy L7, first half (code along)
- **Wed:** Karpathy L7, second half
- **Thu:** Raschka ch. 3 (attention, step by step)
- **Fri:** Raschka ch. 4, plus section 3 of the paper
- **Sat–Sun:** 🛠 Build

🛠 **Build: `week07/gpt/`**
1. Write a character-level GPT **from a blank file** and train it on Tiny Shakespeare.
2. **Ablation table:** retrain with one piece removed each time and record the validation loss and a text sample. The runs are (a) baseline, (b) no positional embeddings, (c) no residual connections, (d) 1 head instead of 6, (e) no LayerNorm.
3. In the README, explain *why* each removal hurt.

✅ **Done when you can answer without notes:**
1. Explain Q, K and V in your own words.
2. Why divide attention scores by √dₖ?
3. What does the causal mask do, and why does a GPT need it?
4. What do residual connections and LayerNorm each contribute?

🆘 **Stuck?** Write tensor shapes as comments on every line, for example `# (B, T, C)`. The model sees the future: masked positions must be set to `-inf` *before* the softmax.

---

## Week 8 · Tokenizers and pretraining a GPT

> 💡 **Big idea:** LLMs read **tokens** (chunks of text), not letters. **BPE** builds its vocabulary by repeatedly merging the most frequent pair of symbols. **Pretraining** is next-token prediction on a huge amount of text. The same simple objective, applied at scale to good data, is where LLM capabilities come from.

🎯 **By Sunday you can:** build a tokenizer, and pretrain a small GPT that writes simple stories.

| | Resource | Time |
|---|---|---|
| 📺 Watch | ⭐ [Karpathy L8, *Let's build the GPT Tokenizer*](https://karpathy.ai/zero-to-hero.html) (2h13m) 🆓. Karpathy, *Let's reproduce GPT-2 (124M)* on YouTube 🆓 (watch at least the first 2 hours) | 5 h |
| 📖 Read | ⭐ Raschka 💲 ch. 2 (text, BPE, embeddings) and ch. 5 (pretraining). [GPT-2 paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). [GPT-3 paper](https://arxiv.org/abs/2005.14165), sections 1–2 | 4 h |
| 📓 Notebooks | ⭐ [karpathy/minbpe](https://github.com/karpathy/minbpe) and its step-by-step [`exercise.md`](https://github.com/karpathy/minbpe/blob/master/exercise.md). [Raschka ch02 and ch05](https://github.com/rasbt/LLMs-from-scratch). [build-nanogpt](https://github.com/karpathy/build-nanogpt) | 4 h |
| 🗂 Data | ⭐ [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (small enough to train on a free GPU). Extra: [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) `sample-10BT` (used for the GPT-2 reproduction) | – |
| 🛠 Build | A BPE tokenizer, plus a GPT pretrained on TinyStories | 8 h |

🗓 **Day by day**
- **Mon:** Karpathy L8, first half
- **Tue:** L8, second half, plus `minbpe/exercise.md` steps 1–2
- **Wed:** Raschka ch. 2, plus the GPT-2 paper
- **Thu:** Raschka ch. 5
- **Fri:** the GPT-2 reproduction video, first 2 hours
- **Sat–Sun:** 🛠 Build

🛠 **Build: `week08/`**
1. **Tokenizer:** follow `exercise.md` to build a BPE tokenizer. Train it on TinyStories with a vocabulary of 4,096. Compare token counts against GPT-2's tokenizer (`pip install tiktoken`).
2. **Pretrain:** train a GPT of about 10–30M parameters on TinyStories for 1–2 hours on a Colab or Kaggle GPU. Plot the training and validation loss and generate 5 stories.
3. Use AdamW, learning-rate warmup with cosine decay, and gradient clipping. Explain each one in the README.

✅ **Done when you can answer without notes:**
1. How does BPE build its vocabulary?
2. Why do LLMs struggle to count the letters in a word?
3. What do learning-rate warmup and gradient clipping protect against?
4. Why does validation loss matter more than training loss?

🆘 **Stuck?** Out of memory: reduce the batch size or context length, or use mixed precision (`torch.autocast`; FP16 on a T4). Training is slow: tokenize once and save the token IDs as a `.npy` file.

### 🏁 Phase 2 checkpoint
Draw a Transformer block on paper from memory, with tensor shapes, then explain what happens to one token from input to output. Use [glossary.md](glossary.md) to check your vocabulary.

---

# Phase 3 · Applied LLMs (Weeks 9–12)

## Week 9 · From base model to assistant: fine-tuning

> 💡 **Big idea:** A pretrained model only *continues text*. **Supervised fine-tuning (SFT)** on instruction → response examples teaches it to follow instructions. **Preference tuning** (RLHF or DPO) teaches it which of two answers people prefer. **LoRA** trains small add-on matrices instead of the whole model, so a laptop-sized budget is enough.

🎯 **By Sunday you can:** fine-tune an open model with LoRA and show measured before/after differences.

| | Resource | Time |
|---|---|---|
| 📺 Watch | ⭐ Karpathy, *Deep Dive into LLMs like ChatGPT* on YouTube (~3.5 h) 🆓, the best big-picture video. [Hugging Face *a smol course*](https://huggingface.co/learn/smol-course) 🆓, the post-training units (SFT, LoRA, preference alignment) | 6 h |
| 📖 Read | ⭐ Raschka 💲 ch. 6 (classification fine-tuning), ch. 7 (instruction fine-tuning) and Appendix E (LoRA). Chip Huyen, *AI Engineering* 💲 ch. 7–8. Papers: [InstructGPT](https://arxiv.org/abs/2203.02155), [LoRA](https://arxiv.org/abs/2106.09685), [DPO](https://arxiv.org/abs/2305.18290) | 5 h |
| 🏢 Amazon | MLU **Fine Tuning LLMs** workshop (search "fine tuning" in the [MLU catalog](https://portal.mlu.aws.dev/)) | 4 h |
| 📓 Notebooks | [Raschka ch06, ch07 and appendix-E](https://github.com/rasbt/LLMs-from-scratch). [smol-course notebooks](https://github.com/huggingface/smol-course). [*Hands-On LLMs* ch. 12](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models) (Colab) | – |
| 🗂 Data | [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (ch. 6). ⭐ [Dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) or [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) for SFT. [UltraFeedback (binarized)](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) for DPO | – |
| 🛠 Build | A spam classifier, a LoRA SFT run and a DPO run, with evals | 8 h |

🗓 **Day by day**
- **Mon:** Karpathy, *Deep Dive*, first half
- **Tue:** *Deep Dive*, second half, plus the InstructGPT paper (sections 1–3)
- **Wed:** Raschka ch. 6 and its notebook
- **Thu:** Raschka ch. 7 and Appendix E, plus the LoRA paper (sections 1–4)
- **Fri:** the smol-course units on SFT and DPO, plus the DPO paper (section 1)
- **Sat–Sun:** 🛠 Build

🛠 **Build: `week09/`**
1. **Spam classifier** (Raschka ch. 6): fine-tune GPT-2 to over 95% accuracy.
2. **LoRA SFT:** pick a current small open instruct model on Hugging Face (about 0.5–2B parameters, for example from the SmolLM or Qwen families) and fine-tune it on Dolly-15k with TRL's `SFTTrainer` and PEFT.
3. **DPO:** run TRL's `DPOTrainer` on 2–5K UltraFeedback pairs.
4. **Evaluate:** run 50 held-out prompts through the base, SFT and DPO models. Score every answer 1–5 yourself and put the averages in a table.

✅ **Done when you can answer without notes:**
1. What's the difference between pretraining, SFT and preference tuning?
2. What does LoRA train, and what does "rank" mean?
3. What does DPO optimize, roughly, and why is it simpler than RLHF?
4. Why can fine-tuning make a model worse at other tasks?

🆘 **Stuck?** Out of memory: use QLoRA (load the model in 4-bit with `bitsandbytes`), a shorter sequence length and gradient accumulation. Strange outputs: format your data with `tokenizer.apply_chat_template`.

---

## Week 10 · Using LLMs well: prompting, embeddings and RAG

> 💡 **Big idea:** Most real products *don't train models*. They give a strong model **the right context**. An **embedding** turns text into a vector so that similar meanings end up close together. **RAG** (retrieval-augmented generation) searches your documents for the most relevant chunks and puts them into the prompt, so the answer is grounded in real sources.

🎯 **By Sunday you can:** build a RAG system and *measure* its retrieval quality with real numbers.

| | Resource | Time |
|---|---|---|
| 📺 Watch | ⭐ [Anthropic courses](https://github.com/anthropics/courses) 🆓, in order: *API fundamentals* → *Prompt engineering interactive tutorial* → *Real world prompting*. These need an API key: use a personal account, or approved internal access (see 🏢) | 6 h |
| 📖 Read | ⭐ Chip Huyen, *AI Engineering* 💲 ch. 1, 2, 5 and 6 ([book resources repo](https://github.com/chiphuyen/aie-book)). Alammar & Grootendorst, *Hands-On LLMs* 💲 ch. 2 (embeddings) and 8 (semantic search and RAG). [RAG paper](https://arxiv.org/abs/2005.11401) | 5 h |
| 🏢 Amazon | MLU **BUILD** (Building GenAI Apps on Amazon Bedrock), **AGRAG** (Agentic AI: RAG), **OPTIM**, and the **Advanced Prompt Engineering** workshop. BuilderHub's [Generative AI for Builders](https://docs.hub.amazon.dev/gen-ai) for approved internal patterns | 4 h |
| 📓 Notebooks | [*Hands-On LLMs* ch. 2 and 8](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models) (Colab). Anthropic course notebooks | – |
| 🗂 Data | ⭐ [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact): 5K abstracts with test queries, plus [relevance labels](https://huggingface.co/datasets/BeIR/scifact-qrels), so you can measure retrieval exactly. Extra: [SQuAD v2](https://huggingface.co/datasets/rajpurkar/squad_v2) | – |
| 🛠 Build | RAG over SciFact with measured recall@5 | 8 h |

🗓 **Day by day**
- **Mon:** Anthropic *API fundamentals*
- **Tue:** Anthropic prompt-engineering tutorial
- **Wed:** *AI Engineering* ch. 1, 2 and 5
- **Thu:** *Hands-On LLMs* ch. 2 and 8, plus *AI Engineering* ch. 6
- **Fri:** MLU AGRAG or BUILD
- **Sat–Sun:** 🛠 Build

🛠 **Build: `week10/rag/`**
1. **v1:** chunk the abstracts, embed them with `sentence-transformers`, retrieve the top-k by cosine similarity (NumPy or FAISS), then have an LLM answer with citations.
2. **Measure:** compute recall@5 and nDCG@10 over the SciFact test queries using the relevance labels.
3. **v2:** add BM25 hybrid search *or* a reranker. Put v1 vs. v2 in a results table.
4. Generate answers for 20 queries and grade each one by hand for whether it is grounded in the retrieved text.

✅ **Done when you can answer without notes:**
1. What is an embedding, and why does "close together" mean "similar"?
2. Why does chunk size matter?
3. How do you tell a retrieval failure from a generation failure?
4. When should you use RAG, and when fine-tuning?

🆘 **Stuck?** Recall is low: normalize the embeddings, try a different embedding model, or add BM25. Answers ignore the context: put the documents *before* the question and tell the model to cite them.

---

## Week 11 · Agents and evaluation

> 💡 **Big idea:** An **agent** is an LLM in a loop: *think → call a tool → read the result → repeat until done*. Building one is easy. Knowing whether it works is hard. **Evals** (a test set plus a grader) are the unit tests of AI engineering.

🎯 **By Sunday you can:** build a tool-using agent and prove how well it works with an eval harness.

| | Resource | Time |
|---|---|---|
| 📺 Watch | ⭐ [Hugging Face *Agents Course*](https://huggingface.co/learn/agents-course) 🆓, units 1–3 | 6 h |
| 📖 Read | ⭐ [Anthropic, *Building Effective Agents*](https://www.anthropic.com/engineering/building-effective-agents) 🆓. ⭐ [Hamel Husain, *Your AI Product Needs Evals*](https://hamel.dev/blog/posts/evals/) 🆓. *AI Engineering* 💲 ch. 3–4 (evaluation). [ReAct paper](https://arxiv.org/abs/2210.03629) | 4 h |
| 🏢 Amazon | MLU agentic series. Pick 2–3: **AGESS** (concepts, no code) → **AGAPP** (concept to code) → **AGCON** (context management) → **AGMAC** (multi-agent) → **LEVAL** (LLM evaluation) → **ACORE** (AgentCore to production) | 4–8 h |
| 📓 Notebooks | Anthropic courses: [*Tool use* and *Prompt evaluations*](https://github.com/anthropics/courses). [Agents-course notebooks](https://github.com/huggingface/agents-course) | – |
| 🗂 Data | ⭐ [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) (questions that need 2+ lookups). Stretch: [GAIA](https://huggingface.co/datasets/gaia-benchmark/GAIA) (gated; request access), [τ-bench](https://github.com/sierra-research/tau-bench), the [BFCL leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) | – |
| 🛠 Build | A research agent plus an eval harness | 8 h |

🗓 **Day by day**
- **Mon:** *Building Effective Agents*, plus Agents Course unit 1
- **Tue:** Agents Course unit 2, plus the ReAct paper
- **Wed:** *Your AI Product Needs Evals*, plus *AI Engineering* ch. 3
- **Thu:** *AI Engineering* ch. 4, plus the Anthropic *Tool use* notebook
- **Fri:** MLU AGESS or LEVAL
- **Sat–Sun:** 🛠 Build

🛠 **Build: `week11/agent/`**
1. Write the agent loop yourself first, with no framework. Give it three tools: search over your Week-10 index (or Wikipedia), a calculator, and a Python sandbox (no network access, temporary directory only).
2. **Eval harness:** run 50 HotpotQA questions and score them with exact match / F1 *and* an LLM-as-judge.
3. **Check the judge:** label 30 answers yourself and compute how often the judge agrees with you.
4. Read 10 failure traces, group them into error types, fix the most common one, and re-run.

✅ **Done when you can answer without notes:**
1. Draw the agent loop.
2. How do you know whether an LLM judge can be trusted?
3. Name 3 common ways agents fail.
4. What's the difference between offline and online evaluation?

🆘 **Stuck?** The agent loops forever: add a maximum step count and a clear stop condition. Tool crashes: return the error message to the model as text so it can recover.

---

## Week 12 · Serving, scaling and your capstone

> 💡 **Big idea:** **Scaling laws** say that bigger models trained on more data with more compute get predictably better. **Serving** is mostly about *memory*: the weights plus the KV cache. Quantization and batching are what make serving cheap. This week you put it all together in one project you can show people.

🎯 **By Sunday you have:** a polished capstone with an eval report, and you can estimate what it costs to serve any model.

| | Resource | Time |
|---|---|---|
| 📺 Watch | ⭐ [Stanford CS336](https://cs336.stanford.edu/) 🆓 (lecture videos are on YouTube). Pick the lectures on scaling laws, inference and data | 5 h |
| 📖 Read | *AI Engineering* 💲 ch. 9 (inference optimization) and ch. 10. [Chinchilla](https://arxiv.org/abs/2203.15556). [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (reasoning via reinforcement learning) | 4 h |
| 🏢 Amazon | MLU **REASN** (advancing reasoning in AI systems). **LLMOP** (LLMOps), if you use Builder Tools | 4 h |
| 📓 Notebooks | [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), to benchmark your Week-9 model | – |
| 🗂 Data | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (math reasoning), [MMLU](https://huggingface.co/datasets/cais/mmlu) (knowledge) | – |
| 🛠 Build | The capstone | 10 h |

🛠 **Capstone (pick one):**
- **A. Docs QA agent:** RAG plus an agent over *public* AWS or Smithy docs, with a 100-question eval suite and a judge you've checked against your own labels.
- **B. Small domain model:** a LoRA-tuned small model benchmarked with lm-eval-harness on GSM8K, base vs. tuned.
- **C. Serving study:** measure tokens/second against batch size and quantization (FP16, INT8, INT4) for a small model using vLLM, and explain the curve.

Write a one-page report: problem → approach → eval numbers → what failed → next steps.

✅ **Done when you can answer without notes:**
1. How much memory does it take to serve an 8B model in BF16 with 8K context? (About 16 GB for weights, plus about 1 GiB of KV cache per sequence.)
2. What is the Chinchilla rule of thumb? (About 20 training tokens per parameter.)
3. Why is prefill fast and decode slow?
4. What does quantization trade away?

### 🏁 Phase 3 checkpoint: you've finished the core path 🎉
Publish your capstone write-up. Next, take the hardware track below or a CS336 assignment.

---

# Hardware Track · Chips, Cores and Kernels (S1–S6)

**Prerequisite:** Week 8. Run this track as Weeks 13–18, or right after Week 8 if hardware is your main interest. **Do [drills.md](drills.md) every Sunday.**

## S1 · How chips think: rooflines

> 💡 **Big idea:** Every chip has **two speed limits**: how fast it can do math (FLOP/s) and how fast it can move data (bytes/s). Most ML operations are limited by *moving data*, not by math. **Arithmetic intensity** (math per byte moved) tells you which limit you'll hit. Once you understand that, the rest of AI hardware makes sense.

🎯 **By Sunday you can:** predict whether an operation is compute-bound or memory-bound before you run it.

| | Resource | Time |
|---|---|---|
| 📖 Read | ⭐ [*Scaling Book*](https://jax-ml.github.io/scaling-book/), ch. 1 (Rooflines) and ch. 12 (GPUs) 🆓. [Horace He, *Making Deep Learning Go Brrrr*](https://horace.io/brrr_intro.html) 🆓. [*Modern Microprocessors: A 90-Minute Guide*](https://www.lighterra.com/papers/modernmicroprocessors/) 🆓 | 6 h |
| 📖 Reference | ⭐ [Modal GPU Glossary](https://modal.com/gpu-glossary) 🆓 (the Device Hardware and Performance sections). Hennessy & Patterson, *Computer Architecture: A Quantitative Approach* 💲 ch. 7 (domain-specific architectures, including the TPU) | 3 h |
| 📓 Notebooks | [`roofline_bench.py`](roofline_bench.py) in this folder. Upload it to Colab and run `!python roofline_bench.py` | – |
| 🗂 Data | Synthetic tensors (the script makes them) | – |
| 🛠 Build | An annotated roofline plot, plus one op you add yourself | 8 h |

🛠 **Build:** run the benchmark on a T4 and write one sentence explaining each point on the plot. Then add `softmax` and `LayerNorm` to the script. *Predict* their arithmetic intensity first, then measure and compare.

✅ **Done when:** you can solve [drills](drills.md) 1–4 without notes.

---

## S2 · CUDA basics: thousands of tiny workers

> 💡 **Big idea:** A GPU runs **thousands of simple threads**, grouped into **warps** of 32 that all execute the same instruction at the same time. You write *one* function (a **kernel**) from a single thread's point of view, and the hardware runs it everywhere at once. Speed comes from keeping every worker busy and fed with data.

🎯 **By Sunday you can:** write, launch and profile your own CUDA kernels.

| | Resource | Time |
|---|---|---|
| 📺 Watch | ⭐ [GPU MODE lectures](https://github.com/gpu-mode/lectures) 1–5 and 8 🆓 (videos on the GPU MODE YouTube channel; code in the repo) | 7 h |
| 📖 Read | ⭐ *Programming Massively Parallel Processors* (PMPP, 4th ed.) 💲 ch. 1–6 and ch. 10 (reduction). [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/) 🆓 (programming model and memory hierarchy) | 6 h |
| 📓 Practice | ⭐ [GPU Puzzles](https://github.com/srush/GPU-Puzzles) 🆓 (14 CUDA puzzles that run in Colab). [LeetGPU](https://leetgpu.com/) 🆓 (CUDA in the browser): vector add, transpose, reduction, softmax | 4 h |
| 🛠 Build | 4 kernels, benchmarked | 6 h |

🛠 **Build:** in Colab, using `nvcc` or `torch.utils.cpp_extension.load_inline` (shown in GPU MODE lecture 1), write: vector add → naive matmul → tiled shared-memory matmul → reduction. Benchmark each one against PyTorch.

✅ **Done when:** you can explain thread, block, grid and shared memory, and solve [drills](drills.md) 5, 6 and 12.

---

## S3 · Fast matmul and Tensor Cores

> 💡 **Big idea:** Matrix multiplication is *the* kernel of AI. Making it fast comes down to two things. **Tiling** loads a block of data into fast on-chip memory once and reuses it many times. **Tensor Cores** are special hardware units that multiply small matrices in a single step.

🎯 **By Sunday you can:** take a naive matmul to at least 70% of NVIDIA's cuBLAS, one optimization at a time.

| | Resource | Time |
|---|---|---|
| 📺 Watch | GPU MODE 9 (reductions), 15 (CUTLASS), 23 (Tensor Cores), 37 (SASS and GPU microarchitecture) 🆓 | 6 h |
| 📖 Read | ⭐ [Simon Boehm, *How to Optimize a CUDA Matmul Kernel*](https://siboehm.com/articles/22/CUDA-MMM) 🆓. NVIDIA H100 (Hopper) architecture whitepaper 🆓 | 5 h |
| 📓 Code | [siboehm/SGEMM_CUDA](https://github.com/siboehm/SGEMM_CUDA): reference code for every step 🆓 | – |
| 🛠 Build | Your own matmul ladder, charted | 10 h |

🛠 **Build:** implement Boehm's kernels in order (naive → coalesced → shared-memory tiles → 1D register tiling → 2D register tiling → vectorized loads). Chart GFLOPS against cuBLAS after each step.

✅ **Done when you can answer:** Why does coalescing give the first big jump? Why does register tiling raise arithmetic intensity? How does a Tensor Core differ from a CUDA core?

---

## S4 · Triton, fusion and FlashAttention

> 💡 **Big idea:** **Triton** lets you write fast GPU kernels in Python by thinking in *blocks of data* rather than individual threads. **Fusion** means doing several steps while the data is still in fast memory, instead of writing it back to slow memory between steps. **FlashAttention** computes attention tile by tile so the huge N×N score matrix never reaches slow memory. It does the same math with far fewer bytes moved.

🎯 **By Sunday you can:** write FlashAttention in Triton and run it inside your own GPT.

| | Resource | Time |
|---|---|---|
| 📺 Watch | GPU MODE 12 (FlashAttention), 14 (Triton practitioner's guide), 18 (fused kernels), 29 (Triton internals) 🆓 | 6 h |
| 📖 Read | ⭐ [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html) 🆓, in order: vector add → fused softmax → matmul → fused attention. Papers: [FlashAttention](https://arxiv.org/abs/2205.14135), [FlashAttention-2](https://arxiv.org/abs/2307.08691) | 6 h |
| 📓 Practice | ⭐ [Triton Puzzles](https://github.com/srush/Triton-Puzzles) 🆓. [KernelBench](https://github.com/ScalingIntelligence/KernelBench) 🆓 level 1–2 problems | 3 h |
| 🛠 Build | FlashAttention in your Week-7 GPT | 8 h |

🛠 **Build:** write fused softmax and LayerNorm in Triton, then a FlashAttention forward pass. Check it with `torch.testing.assert_close` against `F.scaled_dot_product_attention`, benchmark it at different sequence lengths, and swap it into your Week-7 GPT. Bonus: run your training script with `TORCH_LOGS=output_code` to read the Triton code that `torch.compile` writes.

✅ **Done when you can answer:** What problem does "online softmax" solve? Why is FlashAttention faster even though it does the same FLOPs? Also do [drill](drills.md) 4.

---

## S5 · Beyond GPUs: TPU and Trainium (systolic arrays)

> 💡 **Big idea:** TPUs and AWS Trainium bet on a huge **grid of multiply-add units** where data flows through in waves, like a heartbeat pulse, which is where "systolic" comes from. That puts more math on each chip than a GPU, at the cost of flexibility. Software (the compiler, or you through **NKI**) decides exactly what sits in on-chip memory and when. A GPU's hardware caches would handle that for you.

🎯 **By Sunday you can:** simulate a systolic array, and write and test an NKI kernel without any Trainium hardware.

| | Resource | Time |
|---|---|---|
| 📺 Watch | 🏢 **NKI Bootcamp (May 2026)** [Broadcast playlist](https://broadcast.amazon.com/channels/80392/playlists/78814). 🏢 [*Programming with NKI*](https://broadcast.amazon.com/videos/1323744). The [Trainium2/3 overview video](https://www.youtube.com/watch?v=c_1FhdXNUSE) recommended by the internal Neuron learning path | 5 h |
| 📖 Read | ⭐ [*Scaling Book*](https://jax-ml.github.io/scaling-book/) ch. 2 (TPUs) 🆓. [The original TPU paper](https://arxiv.org/abs/1704.04760). Neuron docs: [Trainium2 architecture](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/arch/neuron-hardware/trainium2.html) and [NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html) (get started → tutorials → performance guide) 🆓 | 6 h |
| 🏢 Amazon | TFC **"1P AI Hardware and Neuron"** [Advanced learning path](https://w.amazon.com/bin/view/AWS/Teams/Technical_Feedback_Communities/AIML/FocusAreas/1PAIHardwareAndNeuron/Advanced) and the Expert path. [NKI wiki](https://w.amazon.com/bin/view/AWS/Neuron/NKI) | – |
| 📓 Code | ⭐ [aws-neuron/nki-samples](https://github.com/aws-neuron/nki-samples) 🆓. [Stanford CS149](https://github.com/stanford-cs149) Assignment 4: *Fused Conv+MaxPool on Trainium2* 🆓 | – |
| 🛠 Build | A systolic simulator, plus an NKI kernel | 8 h |

🛠 **Build:**
1. **`systolic.py`:** a cycle-by-cycle simulation of a 4×4 weight-stationary systolic array in NumPy. Check its output against `A @ B`, and count the cycles for M = 4, 64 and 1024.
2. **An NKI kernel** (RMSNorm or softmax), run in the **NKI CPU simulator** and compared against NumPy.
3. Optional: CS149 Assignment 4.

> ⚠️ If you use real Trainium instances, use a dev or sandbox AWS account, never production, and stop the instances when you're done.

✅ **Done when you can answer:** scratchpad vs. cache, which one each chip family uses, and why. Why does the compiler matter more on systolic chips? Also do [drills](drills.md) 7, 10 and 11.

---

## S6 · Many chips: parallelism and serving

> 💡 **Big idea:** Big models don't fit on one chip, so you split the work. **Data parallel** puts a copy of the model on each chip, each with different data. **Tensor parallel** splits every layer across chips. **Pipeline parallel** puts different layers on different chips. The price is *communication* between chips, which shows up as collectives such as all-reduce. For serving, **PagedAttention** manages KV-cache memory the way an operating system manages RAM.

🎯 **By Sunday you can:** implement all-reduce yourself and write a realistic serving plan for a 70B model.

| | Resource | Time |
|---|---|---|
| 📺 Watch | GPU MODE 17 (NCCL), 22 (speculative decoding in vLLM), 40 (FlashInfer), 84 (*Numerics and AI*) 🆓 | 5 h |
| 📖 Read | ⭐ [HF *Ultra-Scale Playbook*](https://huggingface.co/spaces/nanotron/ultrascale-playbook) 🆓. [*Scaling Book*](https://jax-ml.github.io/scaling-book/) ch. 3, 5 and 7 🆓. [vLLM PagedAttention paper](https://arxiv.org/abs/2309.06180). Reference: [Stas Bekman, *ML Engineering Open Book*](https://github.com/stas00/ml-engineering) 🆓 | 7 h |
| 📓 Tutorial | ⭐ [PyTorch, *Writing Distributed Applications*](https://pytorch.org/tutorials/intermediate/dist_tuto.html) 🆓 (it builds a ring all-reduce) | 2 h |
| 🛠 Build | A ring all-reduce, plus a serving design doc | 8 h |

🛠 **Build:**
1. A ring all-reduce with `torch.distributed` (gloo backend, 4 CPU processes). Check it against `dist.all_reduce` and time it at different tensor sizes.
2. A **one-page serving design doc** for Llama-3-70B on H100 vs. Trn2: weight memory, KV cache per sequence, maximum batch size, tokens/second upper bound, and how many chips to split each layer across.

✅ **Done when you can answer:** the difference between data, tensor and pipeline parallelism, and why PagedAttention helps decode. Also do [drills](drills.md) 3, 8 and 9.

---

## 🏆 Hardware capstone (pick one)
- [Stanford CS149](https://github.com/stanford-cs149) Assignment 5, *Make the World's Fastest CUDA Kernels*
- [Stanford CS336](https://github.com/stanford-cs336) Assignment 2 (FlashAttention2 in Triton, plus distributed training)
- A [GPU MODE](https://github.com/gpu-mode/reference-kernels) kernel competition problem
- Read [Karpathy's llm.c](https://github.com/karpathy/llm.c) (GPT-2 in raw C/CUDA) and rewrite one kernel faster
