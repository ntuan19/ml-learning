# Week 6 build: word2vec on text8, and a character-level LSTM on Tiny Shakespeare

**Time:** 10 h (Thu 1 h, Sat 4.5 h, Sun 4.5 h) · **Compute:** CPU is enough: about 7 min for Part A and 8.5 min for Part B with 2 threads (a free Colab T4 or an Apple-silicon GPU is faster for Part B) · **Cost:** $0

## Goal and why it matters

This week you learn the two ideas that every language model is still built from: a lookup table of learned vectors, and a model that carries information forward through a sequence. You build one of each from scratch and measure them.

- **Part A** trains skip-gram with negative sampling (SGNS) on text8 and scores the vectors on Mikolov's analogy questions. It is the word2vec paper with your Exercises 2–4 inside it: subsampling, the 3/4-power noise distribution, the dynamic window and the stable loss. You will see where its famous "king − man + woman" behaviour comes from, and how much of it is real.
- **Part B** trains a 2-layer character-level LSTM on Tiny Shakespeare with stateful truncated backpropagation through time (your Exercise 8), gradient clipping in the right place (debug drill D2), and temperature sampling. It is the baseline that next week's Transformer must beat, on exactly the same validation text.

**The data.**
- *text8* is the first $10^8$ bytes of an English Wikipedia dump from 2006, lowercased, with only letters and spaces: 17,005,207 tokens. With word2vec's `min_count = 5` the vocabulary is 71,290 words and 16,718,844 tokens remain.
- *questions-words.txt* holds the 19,544 analogy questions of Mikolov et al. (8,869 semantic in 5 sections, 10,675 syntactic in 9). With the standard text8 protocol (the 30,000 most frequent words) 12,268 of them count.
- *Tiny Shakespeare* is 1,115,394 characters with 65 distinct characters. The first 90% (1,003,854 characters) is the training set and the last 10% (111,540) the validation set: nanoGPT's split, which Week 7 also uses.

## Setup

```bash
cd ~/ml-learning
python weeks/w06/build/starter.py w2v        # Part A: out/vectors.txt, out/w2v_log.json
python weeks/w06/build/starter.py charlm     # Part B: out/charlm.pt, out/charlm_log.json, out/samples.txt
python weeks/w06/build/evaluate.py           # PASS/FAIL for both parts
```

The first run downloads three files into `~/ml-data/w06/` (31 MB for text8.zip, which unpacks to 100 MB, plus 0.6 MB and 1.1 MB) and checks their SHA-256. `--data DIR` puts them elsewhere, and `--out DIR` changes the output folder (pass the same flags to `evaluate.py`). Part B picks the device automatically (CUDA, then MPS, then CPU); `--device cpu` reproduces the calibration exactly. Peak memory is about 1.3 GB for Part A and 0.7 GB for Part B.

`starter.py` has the downloads, the vocabulary, the text8 loader, the split, saving and `main()` done for you. Part A imports your `word2vec_tables`, `skipgram_pairs` and `sgns_loss`, and Part B your `tbptt_batches`, from `weeks/w06/exercises.py`, so finish Exercises 2–4 and 8 first. Fill in every function that raises `NotImplementedError`. Don't change the data, the split, the checkpoint format, the `CharLSTM` constructor and `forward` signature, or the output file names: `evaluate.py` relies on them.

## Deliverables

1. `starter.py` with every TODO done:
   - **Part A:** `subsample` (one vectorized coin flip per token, eq. 5), `NoiseSampler` (word2vec.c's table trick), `SkipGram` (two sparse embedding tables, initialized as word2vec.c does), `w2v_epoch` (blocks of pairs from your Exercise 3, shuffled, SGD on the *sum* of per-pair losses, linear learning-rate decay).
   - **Part B:** `CharLSTM`, `charlm_epoch` (carry and detach the state, clip after `backward()`), `sample` (temperature sampling with the state carried).
2. The outputs in `weeks/w06/build/out/`: `vectors.txt`, `w2v_log.json`, `charlm.pt`, `charlm_log.json`, `samples.txt`.
3. An experiment log (the experiments below, with numbers) and a one-page write-up in your journal.

## Target and how it is measured

`python weeks/w06/build/evaluate.py` checks both parts and prints one PASS/FAIL line each, then `build target: PASS` or `FAIL` (exit code 0 or 1). `--part w2v` or `--part charlm` grades one part.

| Part | Metric, as `evaluate.py` computes it | Target |
|---|---|---|
| A | Analogy accuracy with 3CosAdd over the 12,268 questions whose words are all among text8's 30,000 most frequent words; the search runs over those 30,000 words with the three question words excluded (the protocol of word2vec's `compute-accuracy`); a word missing from your file counts as wrong | ≥ 0.33 |
| B | Mean cross-entropy, in nats per character, on the 111,540 validation characters, streamed once with batch 1 and the LSTM state carried from chunk to chunk. The model must first pass a causality check: changing later characters must not change earlier logits (a bidirectional LSTM fails it) | ≤ 1.60 |

**How the targets were set.** Both were calibrated by running the reference solution with the default settings on the CPU of an M3 Pro laptop (2 threads, `--device cpu`, seed 0), while other jobs were running:

- **Part A**, 3 epochs, dimension 100, window 5, 5 negatives, $t = 10^{-4}$, learning rate 0.05 decaying linearly, batch 4,096: 407 s, analogy accuracy **0.354** (semantic 0.331, syntactic 0.366). With seed 1 it scored 0.350 (363 s), so seeds move it by about 0.005. The target of 0.33 leaves a margin for other seeds and honest implementation choices. A near-miss fails: the same recipe with `--epochs 1` scores 0.153 (semantic 0.095, syntactic 0.182): it makes a third of the updates, with the learning rate decaying to zero within one epoch.
- **Part B**, 2 layers of 256 units, embedding 64, dropout 0.2, batch 64 × 128 characters, AdamW with a one-cycle schedule peaking at 3e-3, clipping at 1.0, 8 epochs: 511 s, 0.88M parameters, validation loss **1.585** nats per character (2.29 bits, perplexity 4.88). The validation curve by epoch was 2.073, 1.821, 1.709, 1.648, 1.618, 1.599, 1.586, 1.585, so the target of 1.60 fails a run that is stopped, or under-trained, by a few epochs. A near-miss fails: the same recipe with `--epochs 4`, so the one-cycle schedule runs to the end in half the steps, scores 1.730 (191 s).

For scale: uniform guessing over 65 characters costs $\ln 65 = 4.17$ nats, a unigram model (character frequencies only) 3.35 on this validation text, and nanoGPT's 10.7M-parameter character Transformer 1.4697 (its README, commit [`3adf61e`](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/README.md)): next week's build.

## Experiments (log them in `w2v_log.json`, `charlm_log.json` or your journal, and answer in the write-up)

**Part A**

1. **Neighbours.** With your Exercise 5's normalized vectors, list the 8 nearest neighbours of *france*, *three*, *king*, *computer* and *running*. Which relations does each list capture (same category, same syntactic role, a topic)? Which neighbours surprise you?
2. **What the score is made of.** Report semantic and syntactic accuracy separately, then score the same vectors with 3CosMul (your Exercise 5, `method="mul"`) under the same protocol. Which sections are near zero, and why might *currency* and *capital-world* be hard for a 17M-token corpus? (Count how often their words occur.)
3. **Subsampling.** Train one epoch with $t = 10^{-4}$ and one with subsampling off (`--sample 1`, which keeps every token, because $\min(1, \sqrt{1/f}) = 1$). Compare tokens kept, wall-clock time and accuracy, and connect what you see to Table 1 of the paper.
4. **Input against output vectors.** Save `model.out.weight` too, and score $v$, $v'$ and $v + v'$. Which is best here, and why might the sum help?
5. **Learning-rate decay.** One epoch with the linear decay against one at a constant 0.05. What does the decay buy at the end of training?

**Part B**

6. **Units and the learning curve.** Plot training and validation loss by epoch. Give your final validation loss in nats, bits per character and perplexity, next to the uniform and unigram baselines above.
7. **What the carried state is worth.** Evaluate your checkpoint twice on the validation text: with the state carried (as `evaluate.py` does) and with the state reset to `None` every 100 characters. How much worse is the reset version, and what does that say about how far back the LSTM actually remembers?
8. **Truncation length.** Train 3 epochs with `--seq 32` and 3 epochs with `--seq 128` (same total characters). Which is better, and how do the time per epoch and the gradient path length explain it?
9. **Clipping.** Log the pre-clipping global gradient norm every step (it is what `clip_grad_norm_` returns). How often does it exceed the threshold of 1.0, and when in training? Then set `--clip 1e9` (no clipping) for 3 epochs and compare.
10. **Temperature.** Sample 400 characters at $\tau$ = 0.5, 0.8 and 1.2 from the same prompt. Describe the trade-off you see between repetition and nonsense.

## Grading rubric (100 points)

| Area | Points | Full marks when |
|---|---|---|
| Correctness | 35 | Exercises 2–4 and 8 are reused, not re-implemented; subsampling and negative sampling follow eq. 5 and the 3/4 power; each step uses the sum of per-pair losses; the LSTM state is carried *and* detached; clipping comes after `backward()`; `model.eval()` is used for validation and sampling |
| Target met | 25 | `evaluate.py` prints `build target: PASS` |
| Experiment log | 20 | all ten experiments, with numbers rather than adjectives |
| Write-up | 20 | answers every question above with a measurement or an argument from the notes; includes a sample and the learning-curve plot |

## 🔥 Stretch goals

- **A bigger LSTM on a GPU.** 2 layers of 512 units (`--hidden 512`, 3.3M parameters) for 15–20 epochs on a free Colab T4 or an Apple-silicon GPU. How close to 1.50 can you get, and when does it start to overfit (validation rising while training falls)? Not calibrated: on the reference CPU one epoch of this model took 80–180 s, too long for the calibration budget.
- **Hierarchical softmax.** Replace negative sampling with your Exercise 6 in Part A and compare accuracy and time, as in Table 1 of the paper.
- **Count against predict.** Build the text8 co-occurrence matrix (window 5, top 30,000 words), apply your Exercise 1 `sppmi` with $k = 5$ and $\alpha = 0.75$, take a rank-100 truncated SVD (`scipy.sparse.linalg.svds`) and score it with `evaluate.py`. Levy, Goldberg and Dagan (2015) say it should be competitive.
- **GRU and weight tying** in Part B, at the same parameter count (Press and Wolf 2016 for tying).
- **Find an interpretable cell.** As in Karpathy's *The Unreasonable Effectiveness of Recurrent Neural Networks*, look for an LSTM unit in your Part B model that tracks line length, quotes or speaker names, and plot its activation under the text.
