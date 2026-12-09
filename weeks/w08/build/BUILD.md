# Week 8 build: your BPE tokenizer, measured

**Time:** 3.5 h of harness work and runs (Wed 1.5 h, Sat 2 h), on top of the A1 §2 code it measures · **Compute:** CPU only; TinyStories training takes minutes, OpenWebText runs overnight · **Disk:** about 15 GB of data plus about 7 GB of token arrays (OpenWebText train alone is about 5 GB) · **Cost:** $0

## Goal and why it matters

A tokenizer is the one part of an LLM that is fixed before training starts and can never be changed afterwards without retraining. It decides how much text fits in a context, how many steps an epoch takes, and what every user pays per request. A mistake in it is silent: the model still trains, on slightly wrong data, forever. This build turns your Assignment 1 tokenizer into a measured artifact: trained deterministically, serialized, checked against a reference run merge for merge, fast enough to encode the corpora, and used to write the uint16 token arrays that [Week 9](../../w09/README.md) trains on.

You don't write a second tokenizer here. `starter.py` imports *your* A1 code through the assignment's own `tests/adapters.py` (`run_train_bpe` and `get_tokenizer`), so whatever passes A1's tests is what gets measured.

## Setup

Finish A1's `train_bpe` and `Tokenizer` first (README 🎓), with the data downloaded into `~/ml-assignments/cs336-assignment1-basics/data`. Then, from `~/ml-learning`:

```bash
A1=~/ml-assignments/cs336-assignment1-basics
uv run --project $A1 python weeks/w08/build/starter.py train-ts      # TinyStories, 10K vocab (minutes)
uv run --project $A1 python weeks/w08/build/starter.py train-owt     # OpenWebText, 32K (start it at night)
uv run --project $A1 python weeks/w08/build/starter.py encode        # uint16 arrays for both tokenizers
uv run --project $A1 python weeks/w08/build/starter.py experiments   # compression table and throughput
uv run --project $A1 python weeks/w08/build/evaluate.py              # PASS/FAIL
```

`uv run --project $A1` runs the scripts in A1's environment (its torch, `regex` and `tiktoken`) while you stay in this repo. Everything goes to `weeks/w08/build/out/` (gitignored); every step adds its numbers to `out/log.json`. Options: `--a1 DIR` if your checkout is elsewhere, `--data DIR` if the data is not in `<a1>/data`, `--out DIR`.

`starter.py` does the plumbing: importing the adapters, timing, peak memory, document sampling and logging. You fill in the four functions that raise `NotImplementedError`:

1. `save_tokenizer`: the vocabulary and merges as JSON, with every token in hex (many tokens are not valid UTF-8 on their own). The format is in the docstring; `evaluate.py` reads exactly that.
2. `load_tokenizer`: its inverse.
3. `encode_to_uint16`: stream a text file through your `encode_iterable` into a uint16 `.npy`, without ever reading the whole file (OpenWebText train is 11.9 GB). The ids must equal `encode()` of the whole file.
4. `compression_ratio`: UTF-8 bytes per token over a list of documents (total over total, not a mean of ratios).

## Deliverables

1. Your A1 code with `test_train_bpe.py`, `test_tokenizer.py`, `test_model.py` and `test_nn_utils.py::test_softmax_matches_pytorch` passing.
2. `starter.py` with TODO 1–4 done.
3. In `out/`: `ts10k.json`, `owt32k.json`, `log.json`, `ts_valid.npy`, `ts_train.npy`, `owt_valid.npy`, `owt_train.npy`. At 3–4 MB/s, encoding all of OpenWebText train takes about an hour and holds its ids (about 5 GB) in memory; Week 9 needs only its first ~330M tokens, so if that is too much, encode a 2 GB prefix of the file (cut at `<|endoftext|>`) instead and say so in the write-up.
4. A write-up in your journal, about two pages: your one-to-two sentence answers to A1's §2 deliverables (`unicode1`, `unicode2`, `train_bpe_tinystories`, `train_bpe_expts_owt`, `tokenizer_experiments`) and to the experiments below, with the numbers from `log.json`.

## Target and how it is measured

`uv run --project $A1 python weeks/w08/build/evaluate.py` checks:

| Check | Target |
|---|---|
| A1 tests: BPE training, tokenizer, model modules, softmax | all pass (`--no-tests` skips this while you iterate) |
| `ts10k.json` | exactly ids 0–9,999: the 256 bytes, `<|endoftext|>` and 9,743 merges whose parts and results are in the vocabulary |
| First 1,000 merges | equal the reference run's (SHA-256 of the list) |
| TinyStories training, from `log.json` | ≤ 30 min and ≤ 30 GB peak memory (A1's limits) |
| Bytes per token on all of TinyStories valid (22.5 MB) | 4.1169 ± 0.01 |
| Encoding throughput, one process, fresh tokenizer (no warm cache) | ≥ 2 MB/s |
| `decode(encode(valid))` | equals the text exactly |
| `ts_valid.npy` | uint16, equal to `encode()` of the whole valid file |
| `ts_train.npy` | uint16, starts like `encode()` of the train file's first 2 MB (cut at a document boundary), and its length is within 1% of 541,229,347 tokens |
| `owt32k.json`, if present | well formed, trained in ≤ 12 h; otherwise SKIP (it is in the rubric, not the target) |

It prints one PASS/FAIL line per check, an INFO line with your longest token, then `build target: PASS` or `FAIL`, and exits with 0 or 1.

**Why a merge check and not just a compression check.** A1's rules (GPT-2 pre-tokenization, no merges across `<|endoftext|>`, ties to the lexicographically greater byte pair) make BPE training deterministic: two correct trainers on the same data produce the same merge list. That is why A1's own tests can compare yours with a reference merge for merge, and why `evaluate.py` can do it on the full corpus. Compression alone is too forgiving: a tokenizer trained on the wrong file can land within 0.01 bytes per token (see below).

**How the target was set.** It was calibrated by running a reference trainer and tokenizer through this exact harness (a stand-in for A1's adapters) on an M3 Pro (12 cores, macOS). The reference is pure Python with multiprocessing pre-tokenization and incremental pair counts, and its merges match A1's reference merges in `test_train_bpe`. Measured:

| Quantity | Reference run |
|---|---|
| TinyStories training, 10K vocabulary | 160 s wall clock; peak RSS 0.55 GB by `ru_maxrss`, 0.45 GB by `/usr/bin/time -l` |
| TinyStories valid | 22,502,601 bytes → 5,465,883 tokens = **4.1169** bytes/token |
| TinyStories train | 2,227,753,162 bytes → 541,229,347 tokens (4.1161 bytes/token), largest id 9,999 |
| Cold single-process `encode()` of all of valid | 4.3–8.2 MB/s across runs (lower when the machine was busy) |
| Streaming `encode_iterable` to `.npy` | 2.96 MB/s on valid, 3.95 MB/s on train (564 s) |

Near misses, each built from the reference by one plausible mistake, all print `build target: FAIL`:

| Near miss | What it gets | Check that fails |
|---|---|---|
| `encode_iterable` that encodes line by line | 5,461,210 tokens on valid (−0.0855%): a space before a newline becomes one " \n" token at each line end (7,825 times), and "\n\n\n" becomes three "\n" tokens instead of "\n\n" + "\n" (2,628 times) | `ts_valid.npy` |
| No per-pre-token cache | 0.7–1.3 MB/s | throughput |
| Tokenizer trained on the valid file instead of train | 4.1200 bytes/token, which *passes* the compression check, but a different merge list | first 1,000 merges |
| `<|endoftext|>` not treated as special | 3.9762 bytes/token | well formed, bytes/token |

**Re-checked on 2026-12-08** with a second, independent reference (pure Python, one process, merges equal to A1's `train-bpe-reference-merges.txt`) under a stricter disk budget, so on TinyStories valid only: the file has 22,502,601 bytes and the train file 2,227,753,162 (from the server's size header); a 10K tokenizer trained on valid gives exactly 4.1200 bytes/token on it (the near miss above) and its merge hash fails the merge check; line-by-line encoding is again exactly 4,673 tokens short; a cache-less tokenizer encodes at 0.94 MB/s and fails, a cached one at 3.2–4.1 MB/s passes; and an int32 `ts_valid.npy` fails. The train-file numbers (160 s, the merge hash, 541,229,347 tokens) come from the first calibration run and were not repeated.

The OpenWebText tokenizer was **not** calibrated (the 11.9 GB run would take hours here), so it is checked only for structure and A1's 12 h limit. A1 allows up to 100 GB of memory for it; on a laptop, pre-tokenize chunk by chunk with a worker pool and merge the counters, and never hold the whole file.

## Experiments (log them in `log.json` and answer in the write-up)

1. **Where training time goes** (A1 `train_bpe_tinystories` (b)). Profile your TinyStories run with `python -m cProfile -o train.prof` or [py-spy](https://github.com/benfred/py-spy) and report the top three functions by cumulative time. Then change one thing (worker count, the pair-count update, how you find the best pair) and measure again.
2. **Throughput** (A1 `tokenizer_experiments` (c)). `starter.py experiments` times 5 MB of TinyStories with a fresh tokenizer. Time it again with a warm cache, then without your cache. Report the three numbers and the time your tokenizer would need for the Pile (825 GB), and explain the gap with the number of *distinct* pre-tokens.
3. **Compression table** (A1 `tokenizer_experiments` (a), (b)). The 2 × 2 table of both tokenizers on 10 sampled documents from both corpora (`compression` in `log.json`). What happens to OpenWebText under the TinyStories tokenizer, and why?
4. **Vocabulary size.** Train TinyStories tokenizers with vocabularies of 1,000, 2,000, 5,000, 10,000 and 20,000 on the first 200 MB of the train file (call your `run_train_bpe` on a truncated copy). Plot bytes per token on TinyStories valid and training time against vocabulary size. Where do the returns flatten, and what does each step cost in embedding parameters at `d_model` = 512?
5. **The pre-token boundary bug, measured.** Encode valid line by line on purpose and count how many tokens differ from `encode()` of the whole file. Which pre-tokens change, and why does `encode_iterable` have to carry text across chunk boundaries?
6. **uint16** (A1 `tokenizer_experiments` (d)). Check the largest id in each array, and answer A1's question in your own words.
7. **Accounting, checked.** Build your A1 `TransformerLM` with A1's GPT-2 small shape (12 layers, `d_model` 768, 12 heads, A1's `d_ff` rule, vocabulary 50,257, context 1,024) and compare `sum(p.numel() for p in model.parameters())` with your `transformer_accounting` answer. Then run a small config under `torch.utils.flop_counter.FlopCounterMode` and compare with your matrix-multiply FLOP formula (notes §10 shows the method on a different architecture).

## Grading rubric (100 points)

| Area | Points | Full marks when |
|---|---|---|
| Correctness | 35 | A1's §2–3 tests pass; `encode_to_uint16` streams the file and fails loudly on an id ≥ 65,536; `compression_ratio` is total bytes over total tokens; nothing reads OpenWebText into memory at once |
| Target met | 25 | `evaluate.py` prints `build target: PASS`, and `owt32k.json` exists and is well formed |
| Experiment log | 20 | all seven experiments in `log.json` or your journal, with numbers rather than adjectives |
| Write-up | 20 | every A1 §2 deliverable answered in one or two sentences, backed by a measurement; the vocabulary-size plot is labeled and honest about what was trained on what |

## 🔥 Stretch

- **Rust merge loop.** Move your merge loop (or the whole encoder) into Rust with [PyO3](https://pyo3.rs/) and `maturin`, keep A1's tests passing, and report the speedup on both training and encoding.
- **Parallel encoding.** Split the file at `<|endoftext|>` boundaries, encode the pieces in a process pool, and concatenate. The result must still equal single-process `encode()`. What speedup do you get on 12 cores, and what limits it?
- **TinyStories under 2 minutes**, the handout's hint, with peak memory logged.
- **A heap** for the best pair, with lazy invalidation of stale counts and A1's tie rule, against your linear scan.
- **BPE-dropout or token healing inside your own tokenizer**, reusing Exercise 4 or 5, with a test that p = 0 changes nothing.
- **A unigram tokenizer**: start from all substrings up to length 8 of the TinyStories pre-tokens, alternate your `unigram_em_step` (Exercise 10) with pruning the 20% of pieces whose removal costs the least likelihood (Kudo 2018, §3.2), and compare its bytes per token at 10K pieces with your BPE.
