# 🚀 START HERE: Your ML → LLM → AI Hardware Study Guide

This is an intensive, hands-on path that takes you from "I can code" to "I can build, fine-tune and evaluate LLMs, and I understand the chips they run on."

- **Length:** 12 core weeks, then an optional 6-week hardware track (chips, cores, kernels)
- **Time:** about 20–25 hours a week
- **Cost:** everything required is free. Paid books are marked 💲 and always have a free alternative.

---

## 📁 What's in this folder

| File | What it's for | When to open it |
|---|---|---|
| **README.md** | This page: how the guide works, the roadmap, the rules | Day 1, and whenever you feel lost |
| **[plan.md](plan.md)** | **The weekly guide.** Every week has the same layout, with links | Every day |
| **[resources.md](resources.md)** | The full library: books, courses, Amazon courses, notebooks, datasets, papers | When you want an alternative or more depth |
| **[glossary.md](glossary.md)** | Every key term in plain English with an analogy | When you hit a word you don't know |
| **[drills.md](drills.md)** | Hardware and kernels self-test, with answers | Weekly during the hardware track |
| **[roofline_bench.py](roofline_bench.py)** | A ready-to-run GPU benchmark | Hardware track, week S1 |

---

## 🧭 How to use this guide (5 steps)

1. **Do Week 0 (setup) first.** It takes 1–2 evenings. Don't skip it.
2. **Each Monday, open `plan.md` at the current week.** Read the 💡 *Big idea* and the 🎯 *goal* before anything else.
3. **Follow the 🗓 day-by-day plan.** It tells you exactly what to watch, read and code each day.
4. **Each weekend, do the 🛠 Build.** This is where the learning actually happens.
5. **On Sunday night, answer the ✅ *Done when* questions without notes.** If you can't answer one, review that topic before moving on. Falling a week behind is fine; skipping understanding isn't.

### What every week looks like

```
## Week N · Topic
💡 Big idea       ← the intuition in 2–3 plain sentences. Read this first.
🎯 By Sunday      ← exactly what you'll be able to do.
📺 Watch          ← videos and online courses
📖 Read           ← book chapters, articles, papers
🏢 Amazon         ← internal courses (MLU, Broadcast, wiki). Optional but useful.
📓 Notebooks      ← runnable notebooks and exercises
🗂 Data           ← the dataset you'll practice on, with a link
🛠 Build          ← the weekend project, the most important part
🗓 Day by day     ← Mon → Sun schedule
✅ Done when      ← 3–4 questions you must answer without notes
🆘 Stuck?         ← common pitfalls and fixes
```

**Label key:** 🆓 free · 💲 paid · 🏢 Amazon-internal (needs VPN or Midway) · ⭐ the one resource to use if you're short on time

---

## 🗺 Roadmap at a glance

| Week | Topic | ⭐ Main resource | 🛠 You build |
|---|---|---|---|
| **0** | Setup | This README | A working Colab GPU and a GitHub learning journal |
| **Phase 1: Foundations** | | | |
| 1 | Python, NumPy, linear algebra | 3Blue1Brown *Essence of Linear Algebra* | Linear regression two ways |
| 2 | Calculus, probability, first models | Andrew Ng *ML Specialization*, Course 1 | Logistic regression from scratch, plus a Kaggle submission |
| 3 | Classical ML on tables | Géron *Hands-On ML* ch. 2 | An end-to-end House Prices project |
| 4 | Neural networks from scratch | Karpathy *micrograd* | Your own autograd engine, plus an MNIST classifier |
| **Phase 2: Deep learning → LLMs** | | | |
| 5 | Language modeling basics | Karpathy *makemore* 1–3 | A name generator with an experiment log |
| 6 | Training well, images | fast.ai lessons 1–4 | A pet classifier deployed on the web |
| 7 | Attention and Transformers | Karpathy *Let's build GPT* | A Shakespeare GPT with ablations |
| 8 | Tokenizers and pretraining | Raschka *Build an LLM From Scratch* ch. 2–5 | A BPE tokenizer, plus a GPT trained on TinyStories |
| **Phase 3: Applied LLMs** | | | |
| 9 | Fine-tuning (SFT, LoRA, DPO) | Raschka ch. 6–7 | A LoRA-tuned chat model with before/after evals |
| 10 | Prompting, embeddings, RAG | Chip Huyen *AI Engineering* | RAG over SciFact with a measured recall@5 |
| 11 | Agents and evals | HF Agents Course | A research agent scored on HotpotQA |
| 12 | Serving, scaling, capstone | Stanford CS336 lectures | A capstone with an eval report |
| **Hardware track (optional)** | | | |
| S1 | Rooflines and architecture | *Scaling Book* ch. 1 | A roofline plot of a real GPU |
| S2 | CUDA basics | PMPP book and GPU MODE | Your first 4 CUDA kernels |
| S3 | Fast matmul, Tensor Cores | Simon Boehm's blog | A matmul kernel at ≥70% of cuBLAS |
| S4 | Triton and FlashAttention | Triton tutorials | FlashAttention in Triton, running inside your GPT |
| S5 | TPU and Trainium (systolic arrays) | Neuron NKI docs | A systolic simulator, plus an NKI kernel |
| S6 | Multi-chip and serving | HF Ultra-Scale Playbook | A ring all-reduce, plus a serving design doc |

---

## ⏰ The weekly rhythm (about 22 hours)

| Day | Time | What |
|---|---|---|
| Mon–Fri | 2.5 h a day | **30 min** reviewing yesterday's notes, **90 min** learning (pause videos and type the code yourself), **30 min** writing a short explanation of what you learned in your journal |
| Sat | 5 h | Build |
| Sun | 4 h | Finish the build, push to GitHub, answer the ✅ questions |

---

## 📏 Five rules that make it stick

1. **Type every line yourself.** Never just watch. Pause the video and code along.
2. **Rebuild from a blank file.** After each build, delete it and write it again from memory. The parts you can't rewrite are the parts you don't understand yet.
3. **Explain it simply.** Every day, write one paragraph explaining the concept to a friend who doesn't code. If you can't, re-watch.
4. **Use the 30-minute stuck rule.** Stuck for more than 30 minutes? Check 🆘, then [glossary.md](glossary.md), then ask an LLM to explain (not to write the code), then move on and come back tomorrow.
5. **Prefer depth to coverage.** One resource done fully beats five half-watched. When short on time, do only the ⭐ items and the 🛠 Build.

---

## 🎚 Adjust to your goal

| Your goal | Change this |
|---|---|
| **Build LLM features at work** (most SDEs) | Compress Weeks 2–3 into one week. Spend the extra week on Weeks 10–11. |
| **ML research or science** | After Week 8, do the Stanford CS336 assignments (each takes about 2 weeks). |
| **AI hardware or performance** | After Week 8, go straight to the hardware track (S1–S6), then come back for Weeks 9–12. |
| **Less time (about 10 h a week)** | Do every week over 2 calendar weeks. Do the ⭐ items and the 🛠 Build only. |
