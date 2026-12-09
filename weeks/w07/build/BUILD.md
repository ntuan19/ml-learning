# Week 7 build: a Shakespeare GPT, with ablations

**Time:** 10 h (Thu 0.75 h, Fri 1.75 h, Sat 3 h, Sun 4.5 h), plus unattended training time · **Compute:** a free Colab T4, or an Apple-silicon Mac with `--device mps` · **Cost:** $0

## Goal and why it matters

You build a GPT from its parts (causal multi-head self-attention, a feed-forward network, a Pre-LN residual block, tied embeddings, sampling) and train it on 1.1 million characters of Shakespeare until it writes passable pseudo-Shakespeare. Then you take it apart. Four ablations remove one ingredient each, at the same training budget, and measure what that ingredient was worth. Training a model is one skill; knowing why each line of it is there is the one interviews and research test. The configuration is nanoGPT's `shakespeare_char` (6 layers, 6 heads, width 384, context 256, dropout 0.2), the same model Karpathy builds in *Let's build GPT*, so you can compare your numbers with a public reference.

The data is Tiny Shakespeare: 1,115,394 characters and a 65-character vocabulary. `starter.py` downloads it once, checks its SHA-256, and splits it 90/10 into 1,003,854 training and 111,540 validation characters, as nanoGPT does.

## Setup

```bash
cd ~/ml-learning
python weeks/w07/build/starter.py --run baseline --max_iters 200 --device cpu   # smoke test, a few minutes
python weeks/w07/build/starter.py --run all                                     # baseline + 4 ablations
python weeks/w07/build/evaluate.py                                              # PASS/FAIL against the target
```

`--device` defaults to `auto` (CUDA, then MPS, then CPU). Everything is written to `weeks/w07/build/out/` (gitignored). **On Colab:** choose a T4 runtime, upload `starter.py` and `evaluate.py` (or clone your copy of this repo), run `!python starter.py --run all --out out`, then `!python evaluate.py --out out --model starter.py`, and download `out/ablations.json`, the `log_*.csv` files and the `sample_*.txt` files for your journal. On CUDA without BF16 support, which includes the T4, the training loop uses FP16 autocast with loss scaling; elsewhere it uses BF16 on CUDA and FP32 on MPS and CPU.

`starter.py` gives you the data, the batching, the optimizer (AdamW, weight decay 0.1 on matrices only, $\beta_2 = 0.99$, gradient clipping at 1.0), the schedule (100 warmup steps, then cosine decay from $10^{-3}$ to $10^{-4}$), evaluation, checkpointing and logging. You write the model: every method that raises `NotImplementedError`. Don't rename `c_attn`, `c_proj`, `wte` or `wpe`, and keep the config fields, because `evaluate.py` loads your checkpoints into your own classes.

## Deliverables

1. `starter.py` with every TODO done:
   - `CausalSelfAttention`: one fused `Linear(C, 3C)`, heads split with `view` and `transpose`, the causal mask, softmax, attention dropout, the heads merged and projected. **Write the attention by hand first** (notes §2–4). Once `evaluate.py`'s causality check passes, you may switch to `F.scaled_dot_product_attention(..., is_causal=True)` for speed; keep the hand version in your journal.
   - `MLP`: `Linear(C, 4C)`, GELU, `Linear(4C, C)` named `c_proj`, dropout.
   - `Block.forward`: Pre-LN, $x + \mathrm{attn}(\mathrm{LN}(x))$ then $x + \mathrm{mlp}(\mathrm{LN}(x))$; without residuals, the same sublayers with no skip.
   - `GPT.forward` and `GPT.generate` (crop the context to the last `block_size` characters).
2. Five runs in `out/`, all with the same `--max_iters`: `baseline`, `no_pos` (no position embeddings), `no_residual`, `one_head` and `no_layernorm` (every LayerNorm replaced by the identity). `--run all` trains them in that order. Each writes `ckpt_<run>.pt` (the best validation checkpoint), `log_<run>.csv`, `sample_<run>.txt`, and its row of `ablations.json`.
3. A write-up in your journal, about one page:
   - the results table that `evaluate.py` prints, and a plot of the five validation curves from the `log_*.csv` files
   - 10 lines of the baseline's sample, and of the worst ablation's
   - for each ablation, the change in validation loss and an explanation that cites the notes: what did the model lose, and why does that cost what it costs?
   - your answers to the questions under "Experiments"

## Target and how it is measured

`python weeks/w07/build/evaluate.py` (options: `--out DIR`, `--model FILE`, `--device`) loads **your** `GPT` and `GPTConfig` from `starter.py` and the checkpoints from `out/`, and recomputes everything itself:

| Check | Target |
|---|---|
| The baseline is causal: replacing the tokens after position $t$ never moves the logits at positions $\le t$ (four values of $t$, four windows) | max change ≤ 1e-4 |
| Baseline validation loss: mean next-character cross-entropy over every position of non-overlapping 256-character windows covering the whole validation split | **≤ 1.5 nats per character** |
| Each ablation: present in `ablations.json` with a checkpoint, trained for as many iterations as the baseline, its config really changes the field it names, and its logged validation loss is within 0.05 of the loss recomputed from its checkpoint | all four |

It prints one PASS/FAIL line per check, a table of every run's recomputed loss and its difference from the baseline, then `build target: PASS` or `FAIL`, and exits with 0 or 1. The causality check comes first because a model that can see the next character reaches a near-zero loss that means nothing (debug drill D1).

**How the target was set.** From two sources:
- **Cited:** nanoGPT's README reports a best validation loss of 1.4697 for exactly this configuration after 5,000 iterations, about 3 minutes on one A100.
- **Measured:** the reference solution on an M3 Pro laptop (`--device mps`, the default 5,000-iteration schedule, other jobs sharing the GPU) logged 1.5139 at iteration 1,000 and 1.4754 at iteration 1,250. `evaluate.py` recomputed **1.4706** over the full validation split from the iteration-1,500 checkpoint, about 24 minutes in, and the run was stopped there. The first 1,000 iterations ran at 0.67 s each; later ones were slower because of the shared GPU.

So ≤ 1.5 is reachable, with margin, by a correct model on a laptop, and it fails the near misses:
- a bigram model, which is what you get when attention isn't working: 2.48 on this split (add-one smoothed counts);
- the reference model after only 20 iterations: 2.72, which fails;
- the reference model trained with `--max_iters 700`: **1.6280**, which fails (measured by `evaluate.py`; its log said 1.6275 from 50 sampled batches).

**Compute and time.** The T4 time is not measured here, so time your own run: the log's `seconds` column tells you after the first evaluation. On a Mac the five 5,000-iteration runs take about an hour each at the measured 0.67 s per iteration, so start `--run all` on Friday night. If you are short on time, train all five with `--max_iters 1500`: the reference run had passed the target by iteration 1,500, although under the longer schedule, so check that your own baseline passes.

## Experiments (log them and answer in the write-up)

1. **Ablations.** For each one, what changes in the validation loss, and in the samples? Explain with the notes:
   - `no_pos`: what can a model without positions still learn (notes §5)? Why is its loss far from the uniform $\ln 65 = 4.17$?
   - `no_residual`: where do the gradients go (§6)? Does it train at all at this depth?
   - `one_head`: compare with the Transformer paper's Table 3 (A).
   - `no_layernorm`: does it diverge, train slowly or train fine? Relate it to Xiong et al. (the 📄 skim card).
2. **Overfitting.** The validation loss bottoms out and rises while the training loss keeps falling: at which iteration for your baseline? Which of the given settings fight it?
3. **Counting.** Check that your model prints 10,770,816 parameters and derive the number (notes §6). Estimate FLOPs per iteration with $6N + 12LTd$ per token and your measured seconds per iteration: what fraction of your GPU's peak is that?
4. **Temperature.** Sample 300 characters at temperatures 0.5, 1.0 and 1.5 from the best checkpoint. Describe the trade-off.
5. **Causality, on purpose.** In a copy of `starter.py`, drop the causal mask, train it with `--run baseline --max_iters 200 --out /tmp/leak`, then run `evaluate.py --out /tmp/leak --model <your copy>`. What do the logged loss and the causality check say?

## Grading rubric (100 points)

| Area | Points | Full marks when |
|---|---|---|
| Correctness | 30 | Attention written by hand first, with the mask, $1/\sqrt{d}$ and the softmax over the last dimension; heads split and merged without mixing; Pre-LN blocks; `generate` crops to `block_size`; the causality check passes |
| Target met | 25 | `evaluate.py` prints `build target: PASS` |
| Experiment log | 20 | five runs at the same budget, curves plotted from the logs, every number taken from `evaluate.py` or the logs rather than typed in |
| Write-up | 25 | every ablation explained with a mechanism from the notes, not just "worse"; the five experiments answered with measurements |

## 🔥 Stretch goals

- **Sinusoidal positions** (your Exercise 2) instead of `wpe`: same loss? Then train with context 128 and evaluate on 256-character windows. Which position scheme degrades more gracefully, and does that match the July 2026 paper in the README's 🆕?
- **Post-LN with and without warmup.** Switch the block to $\mathrm{LN}(x + F(x))$ and train with `warmup_iters` 100 and 0. Reproduce, or fail to reproduce, Xiong et al.'s claim.
- **Heads at fixed width.** 1, 2, 3, 6 and 12 heads at width 384, as in the Transformer paper's Table 3 (A).
- **A KV cache in `generate`** (your Exercise 7, with positions offset as in D2): check that it samples the same characters with the same seed, and measure the speedup for 1,000 characters.
- **Scale up**: 8 layers and width 512, with `--max_iters` unchanged. Is the loss limited by the model or by the 1 MB of data?
