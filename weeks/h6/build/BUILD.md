# Week H6 Build · FlashAttention-2 forward and backward in Triton

> **Time:** 9 h of your own work, about 3 h of it on a GPU. **Cost:** 🆓 about $2.20 of Modal's $30/month Starter credits (an L4), or 💲 about $3.30 on a Lambda 1× A6000. **Grade:** `python weeks/h6/build/evaluate.py results.json`.

## Goal and why it matters

In Week 10 you wrote the FlashAttention-2 forward in Triton and the backward in PyTorch (CS336 A2 §4.2.2). This build finishes the job: the whole kernel in Triton, forward and backward, with what a production kernel has:

- tile skipping for causal masks, with the mask applied only on the diagonal blocks
- grouped-query attention (GQA)
- sequence lengths that aren't a multiple of the block size
- a single saved logsumexp
- a **deterministic** backward with no atomics

That last item is A2's optional §4.2.3. It is also the design of Triton's own fused-attention tutorial, which you read in 🔍 this week.

Why it matters: the attention variants you'll meet at work all change the same few loops, like a mask here or a block schedule there. FlexAttention, sliding windows, document masks, FP8 and decode kernels are all examples. If you can write these loops, test them against an exact reference and measure them honestly, you can change any of them. Exercises 9 and 10 are the same loops in NumPy, so do them first: they are your exact reference and your design document.

## What you start from

[`starter.py`](starter.py) is complete except for seven TODOs inside the kernels. The Python wrapper, the launch grids, the block-size choices and the harness (`check`, `bench`, `main`) are written; don't change the harness.

| TODO | Where | What | Exercise with the same math |
|---|---|---|---|
| 1 | `_attn_fwd_inner` | the score tile in log2 units, $S \cdot \log_2 e/\sqrt d$ | 9 |
| 2 | `_attn_fwd_inner` | the padding mask and, on the diagonal block, the causal mask | 9 |
| 3 | `_attn_fwd_inner` | the online-softmax update with `exp2` | 9 |
| 4 | `_attn_fwd` | the epilogue: divide by $\ell$ once, store $O$ and the natural-log $L$ | 9 |
| 5 | `_bwd_preprocess` | $D = \mathrm{rowsum}(O \circ dO)$ | 10 |
| 6 | `_bwd_dkdv` | the key-block-outer loop: $dV$, $dK$, summed over the query heads of the group | 10 |
| 7 | `_bwd_dq` | the query-block-outer loop: $dQ$ | 10 |

The interface is `FlashAttentionTriton.apply(q, k, v, is_causal)`. It accepts A2's 3-D `(batch, n, d)` tensors or 4-D `(batch, heads, n, d)` tensors with `heads` a multiple of the key/value heads. It saves exactly one logsumexp tensor of shape `q.shape[:-1]`, which A2's test looks for. Head sizes 16, 32, 64 and 128 are supported, and any $N$ works.

## Deliverables

1. `starter.py` with TODOs 1–7 filled in and `TODO_DONE = True`.
2. **A2 §4.2.3.** Copy your file into your A2 package, for example as `cs336_systems/flash_triton.py`. Make `get_flashattention_autograd_function_triton()` in `tests/adapters.py` return `FlashAttentionTriton`. Then `uv run pytest -k test_flash` must pass all six tests on the GPU: the forward and backward for PyTorch and for Triton, causal and non-causal.
3. **This week's GPU tests.** `pytest weeks/h6 -m gpu` must pass all 7 tests (4 accuracy configurations, the CS336 interface twice, determinism).
4. `results.json` from `python weeks/h6/build/starter.py --check --bench --out results.json`, with `evaluate.py` printing `BUILD: PASS`.
5. `log.md`, your experiment log and a write-up of one page at most (see below).

## Targets and how they are measured

`python weeks/h6/build/evaluate.py results.json` prints PASS or FAIL for each target and exits 0 only if all four pass. No number below was measured by the author, because the authoring machine has no NVIDIA GPU. Each one is cited, derived from a cited source, or exact, and the table says which.

| | Target | Measured by (`starter.py`) | Where the number comes from |
|---|---|---|---|
| T1 | For each of 6 configurations (GQA, causal and non-causal, $N$ = 333 to 2048 including 777 and 1000, $d$ = 32, 64 and 128), your bf16 error against an fp32 reference is **≤ 2×** plain PyTorch's own bf16 error for the output, and **≤ 3×** for dQ, dK and dV (max absolute error) | `check()` | **Cited:** this is the acceptance rule in flash-attn's own test suite ([`tests/test_flash_attn.py`, lines 1120–1133 at `d4b5841`](https://github.com/Dao-AILab/flash-attention/blob/d4b584161c398b2c7076829bb8753505b274f9f9/tests/test_flash_attn.py#L1120-L1133)) |
| T2 | Causal bf16 at $B = 4$, $H = 16$, $N = 4096$, $d = 64$, against SDPA's flash backend on the same GPU: forward **≥ 0.5×** SDPA's speed, forward + backward **≥ 0.4×** | `bench()`: CUDA-event timing, 10 warm-up and 50 timed calls | **Derived:** FA2 §4.1 reports FA2 1.3–1.5× faster than the Triton implementation of the time in the forward and about 2× in the backward. At the slow end that Triton kernel ran at $1/1.5 = 0.67\times$ FA2's forward speed, and, with the backward doing 2.5× the forward's work, at $3.5/(1.5 + 2.5 \cdot 2) = 0.54\times$ FA2's forward + backward speed. The targets are 75% of those, rounded to 0.5 and 0.4. The 25% margin is the author's choice, for a first kernel with fixed block sizes on a GPU that isn't an A100 |
| T3 | Extra peak memory for a causal forward + backward at $N = 16384$ ($B = 1$, $H = 16$, $d = 64$) **≤ 6×** the bytes of $q$ | `bench()`: `torch.cuda.max_memory_allocated` after `reset_peak_memory_stats`, minus what was allocated before | **Exact count:** $O$, $dQ$, $dK$, $dV$ are 4× bytes($q$), and fp32 $L$ and $D$ add $2 \cdot 4/(64 \cdot 2) = 1/16$, so 4.06×. 6× leaves room for the allocator's rounding. Storing even one $N \times N$ bf16 matrix costs $N/d = 256\times$ |
| T4 | Two backward passes on the same inputs give **bitwise-equal** dQ, dK and dV | `bench()`: `torch.equal` | **Exact:** every output tile has one writer, so the order of additions is fixed |

**What 1× means in T2.** PyTorch's SDPA flash backend is a FlashAttention-2 kernel, the one FA2 was measured as. On Hopper or Blackwell, newer PyTorch versions may route to a different kernel, and the derivation would no longer apply. Make the graded run on an Ampere or Ada GPU (A10, A6000, L4, A100), inside A2's environment (PyTorch 2.11), and record the GPU and the versions in your log.

**To convert times to TFLOPs/s** (Exercise 1's convention): the bench shape is $137.4$ GFLOP for the causal forward and $481.0$ GFLOP for forward + backward. Divide by your time in seconds, then compare with the dense bf16 tensor-core peak on your GPU's datasheet.

**Checked near-misses.** On dummy result files, `evaluate.py` gives PASS for a passing file. It gives FAIL, on the right target, for each of these near-misses:

- an output error 2.01× PyTorch's
- a dQ error 3.03× PyTorch's
- a forward at 0.49× SDPA's speed
- a forward + backward at 0.39×
- a non-causal benchmark
- a benchmark at $N = 2048$
- an fp32 benchmark
- memory at 6.1×
- memory measured at $N = 8192$
- a nondeterministic backward
- a missing benchmark section
- an empty check section

## Compute and cost

**Develop on the CPU first; it's free.**

1. Get Exercises 9 and 10 passing. Their loops are the kernels' loops.
2. Run the kernels in Triton's interpreter with `TRITON_INTERPRET=1`. It runs `@triton.jit` functions on the CPU with NumPy, so `print` works inside a kernel. It is slow, so keep $N \le 256$. Triton publishes no macOS wheels, so use a Linux machine or a Colab CPU runtime, where `torch` and `triton` come preinstalled:

```python
import os
os.environ["TRITON_INTERPRET"] = "1"   # must be set before triton is imported
import torch, starter                  # run from weeks/h6/build
torch.manual_seed(0)
q, do = torch.randn(1, 2, 100, 32), torch.randn(1, 2, 100, 32)   # H = 2 query heads, N = 100
k, v = torch.randn(1, 1, 100, 32), torch.randn(1, 1, 100, 32)     # 1 KV head (GQA)
for causal in (False, True):
    ref = starter._grads(starter.reference, q, k, v, do, causal)        # (out, dq, dk, dv)
    ours = starter._grads(starter.flash_attention, q, k, v, do, causal)
    print(causal, [f"{(a - b).abs().max().item():.1e}" for a, b in zip(ours, ref)])
```

In fp32 every error should be small (around 1e-6). One that's near 1 means a whole tile is wrong. Check the masks first.

**Then a GPU, about 3 h of GPU time.** Triton needs compute capability 8.0 or newer for bf16 (Ampere, Ada, Hopper, Blackwell), so a Colab T4 won't do. Prices were checked on 2026-12-08:

| Option | GPU | Price | 3 h |
|---|---|---|---|
| 🆓 default | [Modal](https://modal.com/pricing) Starter plan, `gpu="L4"` (Ada, 24 GB) | $0.000206/s = $0.74/h; the plan includes $30 of compute per month | $2.22 of credits |
| 💲 alternative | [Lambda](https://lambda.com/pricing) 1× A6000 (Ampere, 48 GB), on-demand | $1.09/h | $3.27 |
| 💲 alternative | Lambda 1× A10 (Ampere, 24 GB) | $1.29/h | $3.87 |

If Week H5's H100 runs already used most of this month's Modal credit, take the Lambda A6000.

**On Modal**, run `pip install modal` and `modal token new` once. Save this as `h6_modal.py` anywhere outside the course repo, and run `modal run h6_modal.py`. It prints the versions, runs both test suites and the harness on one L4, and writes `results.json` where you ran it.

```python
import subprocess
from pathlib import Path
import modal

REPO = Path.home() / "ml-learning"
A2 = Path.home() / "ml-assignments" / "cs336-a2"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.11.0", "numpy", "scipy", "einops", "pytest")   # add what your A2 code imports
    .add_local_dir(REPO, remote_path="/root/ml-learning", ignore=[".git", "**/__pycache__"])
    .add_local_dir(A2, remote_path="/root/a2", ignore=[".git", ".venv"])
)
app = modal.App("h6-flash", image=image)

def sh(cmd, cwd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, cwd=cwd)

@app.function(gpu="L4", timeout=3600)
def run() -> str:
    sh("python -c 'import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_name())'", "/root")
    sh("python -m pytest weeks/h6 -m gpu -q", "/root/ml-learning")
    sh("python -m pytest tests/test_attention.py -k test_flash -q", "/root/a2")
    sh("python weeks/h6/build/starter.py --check --bench --out /tmp/results.json", "/root/ml-learning")
    return Path("/tmp/results.json").read_text()

@app.local_entrypoint()
def main():
    Path("results.json").write_text(run.remote())
```

**On Lambda**, the steps are:

1. Launch the instance and `ssh` in.
2. Clone the course repo and A2 at the commit from the README's 🎓 section, then run `uv sync` in A2.
3. Run everything inside A2's environment:
   - `uv run --project ~/ml-assignments/cs336-a2 --with scipy python -m pytest weeks/h6 -m gpu -q`
   - `uv run --project ~/ml-assignments/cs336-a2 python weeks/h6/build/starter.py --check --bench`

   Run both from `~/ml-learning`. In `~/ml-assignments/cs336-a2`, also run `uv run pytest -k test_flash`.

**Spend the GPU hours on measuring, not on debugging.** Arrive with code that passes in the interpreter. The first run on a GPU will still surface problems the interpreter can't, like shared-memory limits, register spills and compile errors on `tl.dot` shapes. Then:

- tune block sizes, `num_warps` and `num_stages` (forward first, then the two backward kernels)
- profile the four kernels separately (`torch.profiler`, or `triton.testing.do_bench` on each launch)
- make the graded run last

### Shutdown checklist

- [ ] Copy `results.json`, your `log.md` notes and any profiles to your laptop.
- [ ] **Modal:** a `modal run` container stops when the function returns. Check `modal app list` for anything still running, and check the usage page.
- [ ] **Lambda:** **terminate** the instance in the dashboard. It bills until terminated, busy or not. Delete any persistent filesystem you made, and check the billing page the next day.

## Experiment log and write-up (`log.md`)

Log one row per GPU run with these columns:

- date
- GPU
- `torch.__version__` and `triton.__version__`
- the change you made
- block sizes, warps and stages for each kernel
- forward ms and forward + backward ms, for yours and SDPA's
- the two T2 ratios
- T1 pass/fail, and the T3 factor

The write-up should be one page at most, with numbers:

1. Your forward and forward + backward TFLOPs/s at the bench shape, as a fraction of your GPU's datasheet bf16 peak, beside SDPA's.
2. A table of at least four forward configurations (`BLOCK_M`, `BLOCK_N`, `num_warps`, `num_stages`) with their times. Explain the best one: occupancy, shared memory per stage, register pressure.
3. Where the backward time goes: the preprocess, dK/dV and dQ kernels separately. Predict the dK/dV : dQ split from the matmul count (4 against 3 per tile, Exercise 10), then explain the difference from what you measured.
4. The price of determinism. The dQ kernel recomputes $S$ and $dP$; what fraction of the backward is that? Compare with Exercise 10's 1.4× FLOP count.
5. T3: your measured factor against the 4.06× prediction, and what accounts for the gap.

## Grading rubric

| Part | Weight | Full marks |
|---|---|---|
| Correctness | 35% | A2's six `test_flash` tests and the 7 tests in `pytest weeks/h6 -m gpu` pass; T1 PASS |
| Targets | 30% | T2, T3 and T4 PASS in `evaluate.py` on an Ampere or Ada GPU |
| Experiment log | 15% | Every GPU run logged with the GPU, the versions, the configuration and the raw times |
| Write-up | 20% | The five questions answered with measured numbers; every gap to a prediction is explained or diagnosed |

**Honor code:** your kernel is a solution to CS336 A2 §4.2.3, and CS336 follows the [Stanford Honor Code](https://ed.stanford.edu/academics/masters-handbook/honor-code). Keep `starter.py`, your A2 code and your results out of public repositories.

## 🔥 Stretch

- **Autotune.** Wrap the three main kernels in `@triton.autotune` over 6–10 configurations, keyed on `N` and `HEAD_DIM`. How much of T2's gap closes? Note that autotuning makes the first call slow.
- **Lazy rescaling (FA4)** in the forward. Rescale only when the running max grows by more than $\tau = 8$, as in Exercise 9's `rescale_threshold`. Count rescales with a debug counter and time it. On Ampere the exponentials aren't the bottleneck, so predict the result first.
- **Sliding-window attention.** Add Exercise 9's `window_left` with tile skipping on both sides of the band. The cost should become linear in $N$; plot time against $N$ to show it.
- **Variable-length batches.** Use `cu_seqlens` offsets (packed documents) instead of a batch dimension, like flash-attn's varlen interface.
- **FP8 forward.** On a GPU with FP8 tensor cores (an L4 or L40S, or Hopper), and if your Triton version supports FP8 `tl.dot` there: rotate $Q$ and $K$ with Exercise 6, quantize with Exercise 7's per-block scales, and measure Exercise 8's error ordering (per-tensor, per-block, plus rotation) on the GPU against an fp32 reference.
- **A persistent causal kernel.** Launch one program per SM that takes tiles from a list ordered longest first. Compare its makespan with Exercise 4's LPT prediction.
- **Compare with others.** Time `flash-attn` 2.8.3 and the Triton tutorial (`python/tutorials/06-fused-attention.py`) on the same GPU and shape, and explain the ranking.
