# Week 10 lecture notes · Systems: profiling, FlashAttention, DDP and ZeRO

These notes are the lesson. Read them with a pen, and run every code block top to bottom in one Python session (CPU is fine): each `assert` checks a claim from the text.

**Notation.** $N$ is the sequence length, $d$ the head dimension, $B_r \times B_c$ a tile of queries by keys, $\Psi$ the parameter count, $n$ (or $N_d$ in ZeRO) the number of data-parallel ranks, $S$ a message size in bytes, $\alpha$ the per-message latency and $\beta = 1/B$ the seconds per byte of one link. "HBM" is the GPU's main memory (tens of GB, a few TB/s); "SRAM" is the small on-chip memory next to the compute units (hundreds of KB per streaming multiprocessor, an order of magnitude faster).

```python
import math, statistics, torch
torch.manual_seed(0)
```

## 0. Learning objectives

By the end you can:
1. Time GPU code correctly (warm-up, synchronization, sample statistics) and read a profile to say whether a kernel is compute-bound or memory-bound.
2. Derive the online softmax, the merge rule for partial attention results, and the FlashAttention backward pass with the $D = \mathrm{rowsum}(dO \circ O)$ identity, and implement them tiled.
3. Write a Triton kernel with pointers, masks and an online reduction.
4. Model ring collectives with the $\alpha$–$\beta$ model, convert between algorithm and bus bandwidth, and predict the step time of naive, bucketed and overlapped DDP.
5. Compute per-GPU memory and per-step communication for ZeRO stages 0–3, and implement ZeRO-1 with one reduce-scatter and one all-gather.

## 1. Measuring GPU code: asynchrony, warm-up, profiles

**Intuition.** Calling a CUDA operation from Python is like dropping a letter in a mailbox: the call returns as soon as the letter is in the box, not when it's delivered. The CPU races ahead queueing kernels on a *stream*, and the GPU works through the queue in order. If you read a wall clock right after the call, you time the posting of the letter, not its delivery.

**The rule.** Bracket every timed region with a device synchronization on both sides:

```text
sync(); t0 = timer(); fn(); sync(); t1 = timer()
```

The first `sync()` drains work queued earlier (the warm-up, or the previous iteration), so it isn't billed to this call. The second waits until this call's kernels finish. `torch.cuda.synchronize()` is the sync on NVIDIA GPUs; CUDA events (`torch.cuda.Event(enable_timing=True)`) are the lower-overhead alternative because they record timestamps on the GPU itself.

**Why warm up.** The first calls are slow for reasons unrelated to steady-state speed: CUDA context creation, cuBLAS choosing an algorithm, the caching allocator growing its pool, `torch.compile` and Triton compiling and autotuning kernels. CS336 A2 (§2.1.3) asks you to rerun your benchmark with no warm-up and with 1 or 2 warm-up steps; you will see the first step take much longer than the rest. Report the mean and the sample standard deviation (divide by $n-1$) of several timed iterations, and look at the median when there are outliers.

Exercise 1 builds this harness against a fake device whose kernels only finish on `sync()`. That fake is exactly how the bug shows up in practice: no sync after `fn()` measures the launch overhead (microseconds), and no sync before `t0` bills leftover warm-up work to the first timed step.

```python
class FakeDevice:  # launches cost 1e-4 s on the host; kernels finish only when you sync
    def __init__(self, dur): self.dur, self.now, self.busy = dur, 0.0, 0.0
    def fn(self): self.now += 1e-4; self.busy = max(self.busy, self.now) + self.dur
    def sync(self): self.now = max(self.now, self.busy)
dev = FakeDevice(0.01)
t0 = dev.now; dev.fn(); no_sync = dev.now - t0          # forgot the second sync
dev.sync(); t0 = dev.now; dev.fn(); dev.sync(); good = dev.now - t0
assert abs(no_sync - 1e-4) < 1e-12 and abs(good - 0.0101) < 1e-12
```

**Profiles.** A timer tells you *how long*; a profiler tells you *where*. Nsight Systems (`nsys profile -o out python bench.py`) records a timeline of CPU calls, kernel launches and kernels on each stream. Wrap regions with NVTX ranges (`torch.cuda.nvtx.range("attention")`) so you can find them in the timeline. A2 §2.1.4 asks which kernels dominate the forward and backward pass, how much time goes to matmuls versus softmax and other elementwise work, and how that changes with model size. For memory, `torch.cuda.memory._record_memory_history()` followed by `torch.cuda.memory._dump_snapshot("snap.pickle")` gives a file you drop into pytorch.org/memory_viz to see every allocation over time (A2 §2.1.6).

### 1.1 Compute-bound or memory-bound: arithmetic intensity

**Definition.** The arithmetic intensity of a kernel is $I = \text{FLOPs} / \text{bytes moved to and from HBM}$. A GPU with peak throughput $\pi$ FLOP/s and memory bandwidth $\mathrm{BW}$ bytes/s can't run faster than $\min(\pi, I \cdot \mathrm{BW})$. The crossover $I^* = \pi / \mathrm{BW}$ is the *ridge point*: below it you're memory-bound, above it compute-bound.

**Worked example.** A row softmax over $n$ float32 values reads $4n$ bytes, writes $4n$ bytes, and does about five operations per element (max, subtract, exp, sum, divide): $I \approx 5n / 8n \approx 0.6$ FLOP/byte. A square matmul of size $n$ in bfloat16 does $2n^3$ FLOPs and moves at least $3 \cdot 2n^2$ bytes: $I \approx n/3$, about 1,365 for $n = 4096$. An A100 has a ridge point around 200 FLOP/byte (312 TFLOP/s of dense bf16 over about 1.5 TB/s). So softmax is deeply memory-bound and big matmuls are compute-bound. This is the entire reason FlashAttention exists: standard attention does its matmuls fast, then spends most of its time writing and reading the $N \times N$ score matrix for the memory-bound softmax in between.

```python
n = 4096
assert abs(5 * n / (8 * n) - 0.625) < 1e-12
assert round(2 * n**3 / (3 * 2 * n**2)) == 1365
assert 190 < 312e12 / 1.555e12 < 210
```

### 1.2 Mixed precision: why accumulation must be float32

**Intuition.** Low-precision formats have few mantissa bits, so adding a small number to a big running total rounds the small number away. float16 has 10 explicit mantissa bits and bfloat16 has 7. Near 4, the spacing between bfloat16 numbers is $2^{-5} = 0.03125$, so adding $0.01$ rounds back to 4: the sum stops growing.

A2 §2.1.5 has you add 0.01 a thousand times in different precisions. Run it:

```python
import torch
def accumulate(acc_dtype, val_dtype, n=1000):
    s = torch.tensor(0.0, dtype=acc_dtype)
    for _ in range(n):
        s += torch.tensor(0.01, dtype=val_dtype)
    return s.item()
assert abs(accumulate(torch.float32, torch.float32) - 10.0) < 1e-3
assert abs(accumulate(torch.float16, torch.float16) - 9.953125) < 1e-9  # loses 0.05
assert accumulate(torch.bfloat16, torch.bfloat16) == 4.0               # stalls at 4
assert abs(accumulate(torch.float32, torch.float16) - 10.0021) < 1e-3  # fp16 inputs, fp32 sum: fine
```

That's why autocast keeps reductions (softmax sums, layer-norm statistics, matmul accumulators) in float32 while running matmul inputs in bf16, and why every kernel in this week's exercises accumulates in float32. bfloat16 keeps float32's 8 exponent bits, so it rarely overflows and needs no loss scaling; float16 has only 5 and does.

## 2. Where training memory goes

**Model states.** Training with AdamW in float32 stores, per parameter, the weight (4 bytes), its gradient (4), and Adam's first and second moments (4 + 4): **16 bytes per parameter**. ZeRO's mixed-precision accounting reaches the same 16 by a different route: 2 bytes of bf16/fp16 weight, 2 of gradient, and $K = 12$ of float32 optimizer state (a float32 copy of the weights, momentum and variance).

**Parameter count of the A2 models.** The CS336 staff model has untied input embedding and output head, attention projections $W_Q, W_K, W_V, W_O \in \mathbb{R}^{d \times d}$, a SwiGLU feed-forward network with three $d \times d_{ff}$ matrices, two RMSNorm weight vectors per layer and no biases:

$$\Psi = L\,(4d^2 + 3 d\,d_{ff} + 2d) + 2Vd + d.$$

With $V = 10{,}000$: small ($d=768, d_{ff}=3072, L=12$) has 128.6M parameters and large ($d=1280, d_{ff}=5120, L=36$) has 969.4M, so the large model needs 15.5 GB of model state before a single activation.

```python
def a2_params(d, dff, L, V=10_000):
    return L * (4 * d * d + 3 * d * dff + 2 * d) + 2 * V * d + d
sizes = {"small": (768, 3072, 12), "medium": (1024, 4096, 24), "large": (1280, 5120, 36), "xl": (2560, 10240, 32)}
counts = {k: a2_params(*v) for k, v in sizes.items()}
assert counts == {"small": 128_625_408, "medium": 423_183_360, "large": 969_411_840, "xl": 3_406_809_600}
assert abs(16 * counts["large"] / 1e9 - 15.51) < 0.01
```

**Activations.** Backward needs the inputs of every matmul and nonlinearity from the forward pass. Per layer that's on the order of $b \cdot N \cdot d$ values times a constant of a few dozen, plus the attention matrices $b \cdot h \cdot N^2$ if attention is computed naively. At $N = 16{,}384$ one head's score matrix alone is 1.07 GB in float32. Activations grow with batch and sequence length; model states don't.

### 2.1 Derivation: activation checkpointing and the $\sqrt{L}$ rule

**Intuition.** Instead of keeping every layer's activations, keep only a few bookmarks and recompute the rest from the nearest bookmark when backward needs them, like saving a long document every few pages instead of after every keystroke.

Split $L$ layers into segments of $k$ layers and store only each segment's input. During backward you recompute one segment at a time, so peak activation memory is about

$$M(k) \propto \underbrace{L/k}_{\text{bookmarks}} + \underbrace{k}_{\text{one segment, live}}.$$

Setting $dM/dk = -L/k^2 + 1 = 0$ gives $k = \sqrt{L}$ and $M = 2\sqrt{L}$, instead of $L$ (Chen et al. 2016, *Training Deep Nets with Sublinear Memory Cost*). The price is one extra forward pass: with backward costing about twice the forward, a step goes from $1 + 2 = 3$ forward-units to 4, about 33% more compute. For the large model ($L = 36$), $k = 6$ gives 12 units instead of 36. A2 §3 goes further: it asks what the optimum is when checkpoints may nest, and has you measure peak memory for a one-level strategy on the xl model, where the per-block residuals, not this idealized count, decide the answer.

```python
L = 36
best = min(range(1, L + 1), key=lambda k: L / k + k)
assert best == 6 and L / best + best == 12
```

## 3. FlashAttention

### 3.1 The problem: attention is IO-bound

Standard attention computes $S = \tau QK^\top$ (with $\tau = 1/\sqrt{d}$), $P = \mathrm{softmax}(S)$ row by row, and $O = PV$, writing $S$ and $P$ to HBM in between. The FlashAttention paper (§2.2, Algorithm 0) counts $\Theta(Nd + N^2)$ HBM accesses, dominated by the $N^2$ matrices, while the FLOPs are $\Theta(N^2 d)$. For $d = 64$ that's about one byte moved per few FLOPs: memory-bound, as in §1.1. The paper's Fig. 2 shows it on GPT-2 medium on an A100: FlashAttention does slightly *more* FLOPs (75.2 vs 66.6 GFLOPs, because it recomputes in the backward pass), but moves 4.4 GB of HBM traffic instead of 40.3 and runs in 7.3 ms instead of 41.7.

**The idea.** Never write $S$ or $P$ to HBM. Load a tile of queries into SRAM, stream tiles of keys and values past it, and keep only a running summary for each query row. The obstacle is the softmax: its denominator needs the whole row. The online softmax removes that obstacle.

### 3.2 Derivation: the online softmax

**Intuition.** Keep a running total in a currency you can re-denominate. You add up $e^{x_i}$ measured relative to the largest $x$ seen so far; when a bigger value arrives, you convert the old total to the new reference by multiplying it by one exchange rate, $e^{m_{\text{old}} - m_{\text{new}}} \le 1$.

**Definitions.** For a row $x_1, \dots, x_n$ read in blocks, after seeing the first $j$ entries keep

$$m_j = \max_{i \le j} x_i, \qquad \ell_j = \sum_{i \le j} e^{x_i - m_j}.$$

**Update.** When a block $X$ arrives, let $m_{\text{new}} = \max(m_j, \max X)$. Then

$$\ell_{\text{new}} = \sum_{i \le j} e^{x_i - m_{\text{new}}} + \sum_{x \in X} e^{x - m_{\text{new}}} = e^{m_j - m_{\text{new}}}\,\ell_j + \sum_{x\in X} e^{x - m_{\text{new}}},$$

because $e^{x_i - m_{\text{new}}} = e^{x_i - m_j}\,e^{m_j - m_{\text{new}}}$. Every exponent is $\le 0$, so nothing overflows. At the end, $\mathrm{logsumexp}(x) = m + \log \ell$ and $\mathrm{softmax}(x)_i = e^{x_i - m}/\ell$. This is Milakov and Gimelshein's online normalizer (2018), and FlashAttention §3.1 uses the same decomposition.

**Worked example.** Blocks $[1, 3]$ then $[2, 5]$. After block 1: $m = 3$, $\ell = e^{-2} + 1 = 1.1353$. Block 2: $m_{\text{new}} = 5$, $\ell = 1.1353\,e^{-2} + e^{-3} + e^{0} = 1.2034$, so the log-sum-exp is $5 + \ln 1.2034 = 5.1852$, which matches $\ln(e^1 + e^3 + e^2 + e^5)$ directly.

```python
import math
m, l = 3.0, math.exp(-2) + 1
m_new = 5.0
l = l * math.exp(m - m_new) + math.exp(2 - m_new) + math.exp(5 - m_new)
assert abs(l - 1.2034) < 1e-4 and abs(m_new + math.log(l) - 5.1852) < 1e-4
assert abs(m_new + math.log(l) - math.log(sum(math.exp(v) for v in (1, 3, 2, 5)))) < 1e-12
```

**The $-\infty$ trap.** With masking, a row can see only $-\infty$ so far. Then $m_{\text{new}} = -\infty$ and $e^{m - m_{\text{new}}} = e^{-\infty + \infty} = \mathrm{NaN}$. The fix (Exercise 4) is to shift by 0 instead of $-\infty$ for such rows: their $\ell$ stays 0, and the final $\log 0 = -\infty$ is the right answer for an empty row.

### 3.3 The tiled forward pass

The same trick works for the output. Keep an unnormalized accumulator $\tilde o$ alongside $(m, \ell)$; for each key tile $j$ with scores $S_{ij} = \tau Q_i K_j^\top$:

$$m' = \max(m, \mathrm{rowmax}\, S_{ij}),\quad \tilde P = e^{S_{ij} - m'},\quad \ell' = e^{m - m'}\ell + \mathrm{rowsum}\,\tilde P,\quad \tilde o' = e^{m - m'}\tilde o + \tilde P V_j.$$

After the last tile, $O_i = \tilde o / \ell$ and the log-sum-exp $L_i = m + \log \ell$ is saved for the backward pass. That's one vector per row, so the extra memory is $O(N)$ instead of $O(N^2)$ (Theorem 1).

FlashAttention-2 (Dao 2023), which A2 follows, loops over query tiles on the outside, so each $(m, \ell, \tilde o)$ stays in registers for the whole inner loop, and divides by $\ell$ only once at the end. In Triton, one program owns one query tile (and one batch-head); the inner loop streams key tiles.

```text
           K, V tiles  j = 0 .. Tc-1  (streamed through SRAM)
         ┌────┬────┬────┬────┐
Q tile i │ ✓  │ ✓  │ ✓  │ ✓  │  keep m, l, õ for this tile's rows in SRAM/registers
         └────┴────┴────┴────┘
                         └─> O_i = õ / l,  L_i = m + log l   (written once to HBM)
```

**Causal masking and tile skipping.** With $T$ tiles per side and $B_r = B_c$, tiles strictly above the diagonal are entirely masked and never computed. You visit $T(T+1)/2$ of $T^2$ tiles, a bit over half the FLOPs. Only diagonal tiles need an elementwise mask, and that mask must compare **global** positions, $q_s + i$ versus $k_s + j$. Comparing tile-local indices is right on diagonal tiles only, which is exactly debug drill D1.

**Bottom-right alignment.** When $N_q < N_k$ (decoding with a KV cache, or chunked prefill), query $i$ is the last $N_q$ tokens: it sits at absolute position $i + N_k - N_q$ and may see keys up to there. flash-attn 2.1 and later align the causal mask this way; PyTorch's `is_causal=True` aligns it top-left. Exercise 7 uses bottom-right, and the test for $N_q = 5, N_k = 40$ catches the top-left version.

```python
def tiles_visited(nq, nk, bq, bk, causal):
    off, count = nk - nq, 0
    for qs in range(0, nq, bq):
        qe = min(qs + bq, nq)
        count += sum(1 for ks in range(0, nk, bk) if not (causal and ks > qe - 1 + off))
    return count
T = 4
assert tiles_visited(64, 64, 16, 16, True) == T * (T + 1) // 2 == 10
assert tiles_visited(16, 64, 16, 16, True) == 4  # one query tile at the end needs every key tile
```

### 3.4 Derivation: merging partial results

**Intuition.** Two teams each summarize half of a long list of keys, giving an answer plus "how much total weight I saw" (the log-sum-exp). You can combine the two summaries without rereading a single key.

Let $A$ and $B$ be disjoint key sets with $o_A = \sum_{i \in A} e^{s_i} v_i / e^{\ell_A}$ and $\ell_A = \log \sum_{i\in A} e^{s_i}$ (the same for $B$). Over $A \cup B$:

$$\ell = \log\left(e^{\ell_A} + e^{\ell_B}\right), \qquad o = \frac{e^{\ell_A} o_A + e^{\ell_B} o_B}{e^{\ell}} = e^{\ell_A - \ell}\, o_A + e^{\ell_B - \ell}\, o_B.$$

Both weights are in $[0, 1]$ and sum to 1, so it's a convex combination and stable when $\ell$ is huge (compute $\ell$ with `logaddexp`). The operation is associative and commutative, with $(\text{anything}, -\infty)$ as the identity element, so partial results can be combined in any order or tree. That one rule runs:

- the FlashAttention inner loop (a left fold over key tiles),
- **Flash-Decoding** and split-KV kernels, which split a long KV cache across thread blocks for one query and merge with the log-sum-exp in a final reduction,
- **ring attention** and context parallelism, where KV blocks rotate around GPUs and each GPU folds in one block at a time.

Exercise 5 implements it, including the case where a split is empty ($\ell = -\infty$) and its $o$ is NaN. Multiplying a NaN by a zero weight still gives NaN, so you must select with `where`, not multiply.

```python
import math, torch
q, k, v = torch.randn(3, 8, dtype=torch.float64), torch.randn(20, 8, dtype=torch.float64), torch.randn(20, 4, dtype=torch.float64)
def part(kk, vv):
    s = q @ kk.T / math.sqrt(8)
    return torch.softmax(s, -1) @ vv, torch.logsumexp(s, -1)
(o_a, l_a), (o_b, l_b), (o_full, l_full) = part(k[:7], v[:7]), part(k[7:], v[7:]), part(k, v)
lse = torch.logaddexp(l_a, l_b)
o = torch.exp(l_a - lse)[:, None] * o_a + torch.exp(l_b - lse)[:, None] * o_b
assert torch.allclose(o, o_full) and torch.allclose(lse, l_full)
```

### 3.5 Derivation: the backward pass and the $D$ trick

Forward: $S = \tau QK^\top$, $P = \mathrm{softmax}(S)$ per row, $O = PV$. Given $dO = \partial \mathcal{L}/\partial O$:

1. $O = PV$ gives $dV = P^\top dO$ and $dP = dO\,V^\top$ (the matmul backward from Week 1).
2. The softmax Jacobian per row is $\partial P_{ij}/\partial S_{ik} = P_{ij}(\delta_{jk} - P_{ik})$, so
$$dS_{ij} = \sum_k dP_{ik}\, P_{ik}(\delta_{kj} - P_{ij}) = P_{ij}\left(dP_{ij} - D_i\right), \qquad D_i = \sum_k P_{ik}\, dP_{ik}.$$
3. $S = \tau QK^\top$ gives $dQ = \tau\, dS\,K$ and $dK = \tau\, dS^\top Q$.

$D_i$ looks like it needs a whole row of $P$, which we never stored. But

$$D_i = \sum_k P_{ik}\,(dO_i \cdot v_k) = dO_i \cdot \sum_k P_{ik} v_k = dO_i \cdot O_i,$$

a dot product of two length-$d$ vectors we do have (FlashAttention App. B.2, eq. 4). Compute $D = \mathrm{rowsum}(dO \circ O)$ once, before the tile loops. Then each tile of $P$ is recomputed from $Q$, $K$ and the saved $L$: $P_{ij} = e^{S_{ij} - L_i}$, exact, with no running max needed because $L$ is already the final normalizer.

```python
import math, torch
N, d = 6, 4
Q, K, V = (torch.randn(N, d, dtype=torch.float64, requires_grad=True) for _ in range(3))
P = torch.softmax(Q @ K.T / math.sqrt(d), -1)
O = P @ V
dO = torch.randn(N, d, dtype=torch.float64)
O.backward(dO)
dP = dO @ V.detach().T
D = (dO * O.detach()).sum(-1)
assert torch.allclose(D, (P.detach() * dP).sum(-1)), "D = rowsum(dO * O) = rowsum(P * dP)"
dS = P.detach() * (dP - D[:, None])
assert torch.allclose(dS @ K.detach() / math.sqrt(d), Q.grad) and torch.allclose(dS.T @ Q.detach() / math.sqrt(d), K.grad)
assert torch.allclose(P.detach().T @ dO, V.grad)
assert torch.allclose(dS.sum(-1), torch.zeros(N, dtype=torch.float64)), "each row of dS sums to 0"
```

The last line is worth remembering: $\sum_j dS_{ij} = \sum_j P_{ij} dP_{ij} - D_i \sum_j P_{ij} = D_i - D_i = 0$. Every row of $dS$ sums to zero in exact arithmetic, because adding a constant to a row of scores doesn't change the softmax. Low-precision rounding of $dS$ can break that, which is the subject of one of the 🆕 papers.

**FLOPs.** The forward does two $N \times N \times d$ matmuls, $4N^2 d$ FLOPs per head. The backward recomputes $S$ and does four more ($dV$, $dP$, $dQ$, $dK$): $10 N^2 d$, 2.5 times the forward. Recomputation is worth it because it's cheaper to redo FLOPs on-chip than to read an $N^2$ matrix back from HBM.

**Loop order.** The backward is easiest with key tiles on the *outside*: $dK_j$ and $dV_j$ accumulate locally over all query tiles and are written once, while $dQ_i$ receives a contribution from every key tile. In a parallel kernel that $dQ$ update needs atomic adds or a second pass; A2 lets you write the backward with `torch.compile` instead of Triton, and the Triton backward is 🔥 stretch.

### 3.6 IO complexity, in one paragraph

With SRAM of size $M$, tiles can hold about $B_c \approx M/(4d)$ keys. The FlashAttention-1 loop order makes $T_c = N/B_c$ passes over $Q$ and $O$, each moving $\Theta(Nd)$, for $\Theta(N^2 d^2 / M)$ HBM accesses in total (Theorem 2), against $\Theta(Nd + N^2)$ for standard attention. For typical $d$ (64–128) and $M$ (about 100 KB of SRAM, tens of thousands of elements), $d^2/M$ is below 1, so FlashAttention moves several times fewer bytes, and the gap grows with $N$ because nothing of size $N^2$ is ever written. Proposition 3 shows no exact attention algorithm can do asymptotically better for all $M$ in the range $[d, Nd]$.

### 3.7 Triton in five ideas

Triton (Tillet et al. 2019) lets you write GPU kernels in Python at the level of *blocks*, not threads:

1. **Programs.** You launch a grid of programs; `tl.program_id(0)` says which one you are. For row softmax, one program per row; for FlashAttention, one per (query tile, batch × head).
2. **Blocks of pointers.** `offs = tl.arange(0, BLOCK)` is a vector of offsets; `x_ptr + row * stride + offs` is a vector of addresses. `BLOCK` must be a `tl.constexpr` power of two.
3. **Masks.** `tl.load(ptrs, mask=offs < n, other=-inf)` guards the ragged tail. Pick `other` so padding can't change the result: $-\infty$ for a max or softmax, 0 for a sum.
4. **Reductions and loops.** `tl.max(x, axis=0)`, `tl.sum`, and a `for start in range(0, n, BLOCK)` loop give you the online softmax of §3.2 inside one program (Exercise 6).
5. **The compiler does the rest:** coalescing, shared-memory staging, tensor-core use for `tl.dot`, and vectorization. `@triton.autotune` searches block sizes and warp counts.

**Version warning (December 2026).** Triton 3.9.0 (October 2026) removed block pointers (`tl.make_block_ptr`, `tl.advance`) in favor of tensor descriptors. PyTorch 2.15 ships Triton 3.9. The A2 handout's starter code uses block pointers and A2 pins `torch~=2.11`, which predates 3.9, so do A2 inside its own `uv` environment. Exercise 6 uses plain pointers and masks, which work in every version.

## 4. Collectives and the $\alpha$–$\beta$ model

**The four collectives you need.** With $n$ ranks each holding a tensor of $S$ bytes:

| Collective | Before | After |
|---|---|---|
| all-reduce | rank $r$ has $x_r$ | every rank has $\sum_r x_r$ |
| reduce-scatter | rank $r$ has $x_r$ (n chunks) | rank $r$ has chunk $r$ of $\sum x$ |
| all-gather | rank $r$ has chunk $c_r$ | every rank has $[c_0, \dots, c_{n-1}]$ |
| broadcast | rank $s$ has $x$ | every rank has $x$ |

### 4.1 Derivation: the ring all-reduce

**Intuition.** Seat $n$ people at a round table, each with a stack of $n$ index cards. In each round, everyone passes one card to the right and adds the card they receive to their own copy of it. After $n - 1$ rounds, each person holds one card that has visited everyone, so it's fully summed (reduce-scatter). Then $n - 1$ more rounds pass the finished cards around so that everyone gets all of them (all-gather).

Each step sends one chunk of $S/n$ bytes per rank, at cost $\alpha + (S/n)\beta$. So

$$T_{\text{RS}} = T_{\text{AG}} = (n-1)\left(\alpha + \frac{S}{n}\beta\right), \qquad T_{\text{AR}} = 2(n-1)\left(\alpha + \frac{S}{n}\beta\right).$$

The bandwidth term $2\frac{n-1}{n}S\beta$ barely grows with $n$: a ring all-reduce over 64 GPUs costs about the same bandwidth time as over 4. The latency term $2(n-1)\alpha$ grows linearly, which is why NCCL switches to tree algorithms for small messages and large $n$.

**Algorithm bandwidth vs. bus bandwidth.** nccl-tests reports `algbw = S / t` and a *bus bandwidth* that undoes the algorithm's factor, so it can be compared with the link speed: $\mathrm{busbw} = \mathrm{algbw} \cdot 2(n-1)/n$ for all-reduce and $\mathrm{algbw}\cdot(n-1)/n$ for reduce-scatter and all-gather. Plug in $T_{\text{AR}}$ with $\alpha = 0$ and you get $\mathrm{busbw} = 1/\beta = B$ exactly, for any $n$. That's the property Exercise 3 tests, and the reason the Build compares *your* `torch.distributed` all-reduce against nccl-tests in busbw.

**Worked example.** A 4 GB all-reduce over 4 GPUs at 100 GB/s per link: $2 \cdot 3 \cdot (1\text{ GB} / 100\text{ GB/s}) = 60$ ms. The large A2 model's float32 gradients are $4 \times 969.4\text{M} = 3.88$ GB; at an illustrative 20 GB/s bus bandwidth (an assumption, not a measurement; PCIe machines are often in this range, NVLink machines are 10× faster), one all-reduce takes about 0.29 s.

```python
def t_ring(op, S, n, B, alpha=0.0):
    steps = (2 if op == "all_reduce" else 1) * (n - 1)
    return steps * (alpha + S / n / B)
assert abs(t_ring("all_reduce", 4e9, 4, 1e11) - 0.06) < 1e-12
t = t_ring("all_reduce", 4 * 969_411_840, 4, 20e9)
assert abs(t - 0.2908) < 1e-3
assert abs(4 * 969_411_840 / t * 2 * 3 / 4 - 20e9) < 1  # busbw recovers the link bandwidth
```

### 4.2 Why buckets: latency amortization

Sending $P$ tensors one by one costs $P \cdot 2(n-1)\alpha$ in latency plus the same bandwidth term. With buckets of $b$ bytes, the latency overhead relative to the bandwidth time of a bucket is

$$\frac{2(n-1)\alpha}{2\frac{n-1}{n}\,b\,\beta} = \frac{n\,\alpha\,B}{b}.$$

With illustrative values $\alpha = 10\,\mu$s, $B = 20$ GB/s and $n = 4$, $n\alpha B = 800$ KB, so a 25 MB bucket (PyTorch DDP's default `bucket_cap_mb`) adds about 3% while a 100 KB parameter sent alone pays 8× its bandwidth time in latency. The A2 small model has $12 \times 9 + 3 = 111$ parameter tensors, so per-parameter all-reduces pay 111 latencies per step.

```python
alpha, B, n = 10e-6, 20e9, 4
assert abs(n * alpha * B - 800e3) < 1e-6
assert abs(n * alpha * B / 25e6 - 0.032) < 1e-12 and abs(n * alpha * B / 100e3 - 8) < 1e-12
assert 12 * 9 + 3 == 111  # per layer: 7 matrices + 2 norms; plus embedding, final norm, lm_head
```

## 5. Data parallelism: naive, flat, overlapped, bucketed

**Data parallelism (DP)** puts a full replica on every GPU, gives each a different slice of the batch, and averages gradients before the optimizer step. If each rank's loss is the mean over its equal slice, the average of the rank gradients is exactly the full-batch gradient, so DP with $n$ ranks and micro-batch $b$ matches one process with batch $nb$. Two invariants make this true: all replicas start equal (broadcast from rank 0), and gradients are **averaged**, not summed. Debug drill D2 breaks the second: `all_reduce` defaults to SUM, so every rank sees $n$ times the gradient.

**Variants (A2 §5).**
- *Naive:* after `backward()`, all-reduce each parameter's gradient. Many small messages, all after backward.
- *Flat:* concatenate all gradients into one buffer and all-reduce once. One latency, but still after backward.
- *Overlapped, per parameter:* register `register_post_accumulate_grad_hook` on every parameter; the hook launches `dist.all_reduce(p.grad, async_op=True)` the moment that gradient exists, so communication runs while backward is still computing earlier layers. Wait on all handles before `optimizer.step()`.
- *Bucketed (Exercise 9, and what PyTorch DDP does):* group parameters in reverse order (backward produces the last layer's gradients first) into buckets of about 25 MB; launch a bucket's flat all-reduce when its last gradient arrives. This combines the overlap with latency amortization.

### 5.1 Derivation: how much can overlap save?

Let $T_f$, $T_b$ and $T_c$ be the forward, backward and gradient-communication times. Without overlap, $T_{\text{naive}} = T_f + T_b + T_c$. With perfect overlap, communication runs under backward, but the gradients of the first layers arrive at the very end of backward and their bucket can't start earlier:

$$T_{\text{overlap}} \approx T_f + \max(T_b, T_c) + t_{\text{tail}},$$

where $t_{\text{tail}}$ is the time to reduce the last bucket. The saving $T_{\text{naive}} - T_{\text{overlap}}$ is at most $\min(T_b, T_c)$. The Build measures the *overlap efficiency*

$$h = \frac{T_{\text{naive}} - T_{\text{overlap}}}{\min(T_c, T_b)},$$

which is 1 for perfect overlap and 0 for none. Small buckets make $t_{\text{tail}}$ small but pay latency; large buckets amortize latency but start late. A single bucket is the flat variant: no overlap at all.

**Worked example.** Suppose $T_f = 0.10$ s, $T_b = 0.20$ s and $T_c = 0.15$ s. Then $T_{\text{naive}} = 0.45$ s and the best case is about $0.30$ s, a 33% speedup. If you measure 0.36 s, then $h = 0.09/0.15 = 0.6$.

```python
Tf, Tb, Tc = 0.10, 0.20, 0.15
naive, ideal = Tf + Tb + Tc, Tf + max(Tb, Tc)
assert abs(naive - 0.45) < 1e-12 and abs(ideal - 0.30) < 1e-12
assert abs((naive - 0.36) / min(Tc, Tb) - 0.6) < 1e-12
```

## 6. ZeRO: removing the redundancy in data parallelism

**Intuition.** Data parallelism is a library where every branch keeps a full copy of every book, including the huge reference volumes (the optimizer state) that are consulted once a day. ZeRO keeps one copy of each volume, spread across branches, and ships pages over when they're needed.

### 6.1 Derivation: memory per GPU

Mixed-precision Adam (ZeRO §3.1): $2\Psi$ bytes of fp16 parameters, $2\Psi$ of fp16 gradients, $K\Psi$ of float32 optimizer state with $K = 12$. Partitioning each across $N_d$ ranks (ZeRO §5):

| Stage | What is sharded | Bytes per GPU |
|---|---|---|
| 0 (DP) | nothing | $(2 + 2 + K)\Psi$ |
| 1 ($P_{os}$) | optimizer state | $4\Psi + K\Psi/N_d$ |
| 2 ($P_{os+g}$) | + gradients | $2\Psi + (2 + K)\Psi/N_d$ |
| 3 ($P_{os+g+p}$) | + parameters | $(2 + 2 + K)\Psi/N_d$ |

For $\Psi = 7.5$B and $N_d = 64$ this gives 120, 31.4, 16.6 and 1.9 GB: the paper's Fig. 1. Stage 1 alone cuts memory almost 4× because the optimizer state is 12 of the 16 bytes.

```python
def zero_gb(psi, nd, stage, k=12):
    p = 2 * psi / (nd if stage >= 3 else 1)
    g = 2 * psi / (nd if stage >= 2 else 1)
    o = k * psi / (nd if stage >= 1 else 1)
    return (p + g + o) / 1e9
assert [round(zero_gb(7.5e9, 64, s), 2) for s in range(4)] == [120.0, 31.41, 16.64, 1.88]
assert round(zero_gb(7.5e9, 4, 1), 1) == 52.5 and round(zero_gb(7.5e9, 1024, 3), 2) == 0.12  # Table 1
```

### 6.2 Derivation: communication per step

Count elements one rank sends with ring collectives (ZeRO §7):

- **DP:** one all-reduce of the gradients = reduce-scatter + all-gather = $2\Psi$ (exactly $2\frac{N_d-1}{N_d}\Psi$).
- **$P_{os}$ and $P_{os+g}$:** reduce-scatter the gradients (each rank needs only the averaged gradient of its own shard), update the shard, all-gather the parameters: $\Psi + \Psi = 2\Psi$. **The same volume as DP**, for 4–8× less memory.
- **$P_{os+g+p}$:** parameters must be all-gathered before the forward *and* again before the backward of each layer (they're discarded in between), plus the gradient reduce-scatter: $3\Psi$, 1.5× DP.

So ZeRO-1 and ZeRO-2 are nearly free improvements over DP; ZeRO-3 (FSDP) buys the last factor of memory with 50% more communication and the engineering of prefetching each layer's parameters in time.

### 6.3 ZeRO-1 in code: flat shards versus whole parameters

ZeRO-1 as the paper describes it (Exercise 10): lay all parameters end to end in one flat vector padded to a multiple of $N_d$; rank $r$ owns slice $r$. Each step is `reduce_scatter_tensor` (sum the gradients and give each rank its slice), divide by $N_d$, AdamW on the slice, then `all_gather_into_tensor` to rebuild the full parameters everywhere. Every rank holds $2\lceil\Psi/N_d\rceil$ Adam moments.

A2 §6 and PyTorch's `ZeroRedundancyOptimizer` shard by **whole parameters** instead: each parameter is assigned to one rank, the owner updates it, then broadcasts it. That avoids flattening and keeps each parameter's state intact, but has two costs. First, imbalance: the greedy partition sorts parameters by size and gives each to the least-loaded rank, so the most loaded rank can exceed the average by up to the largest parameter. For the A2 large model the largest tensor (the 12.8M-element embedding) is small next to the average shard on 4 ranks (1.0005× imbalance) but not on 256 ranks (3.4×). GPT-2 small with its tied 38.6M-element embedding is 2.5× imbalanced on 8 ranks. Second, it issues one broadcast per parameter instead of one all-gather.

```python
def lpt(sizes, n):  # sorted-greedy: largest first, onto the least-loaded rank
    load = [0] * n
    for p in sorted(sizes, reverse=True):
        load[load.index(min(load))] += p
    return max(load) / (sum(sizes) / n)
d, dff, L, V = 1280, 5120, 36, 10_000
large = [V * d, V * d, d] + [d * d] * 4 * L + [d * dff] * 3 * L + [d] * 2 * L
assert sum(large) == 969_411_840
assert lpt(large, 4) < 1.001 and 3.3 < lpt(large, 256) < 3.4
P = 969_411_840  # float32 AdamW on 4 ranks: 16 B/param -> 4 + 4 + 8/4 = 10 B/param
assert abs((16 * P - 10 * P) / 1e9 - 5.82) < 0.01  # each rank saves 8 * (3/4) * Psi bytes
```

### 6.4 ZeRO-R and the rest of the family

ZeRO §6 also attacks *residual* memory: partitioned activation checkpoints across model-parallel ranks ($P_a$), constant-size fused buffers (CB), and memory defragmentation (MD). PyTorch's FSDP2 (`fully_shard`) is ZeRO-3 per module with prefetching; DeepSpeed implements all stages plus CPU/NVMe offload.

## 7. Pipeline parallelism and the bubble (GPipe)

Split the $L$ layers into $K$ stages on $K$ GPUs and pass activations forward and gradients back. With one batch only one stage is busy at a time. GPipe (Huang et al. 2019, §2.3) splits the mini-batch into $M$ micro-batches so stages work on different micro-batches at once; the idle fraction, the *bubble*, is

$$\frac{K-1}{M+K-1}.$$

With $K = 4$: one micro-batch idles 75% of the time, $M = 4$ idles 43%, and $M = 16$ idles 16%. GPipe reports the bubble is negligible when $M \ge 4K$. Later schedules (1F1B, interleaved stages, zero-bubble, DualPipe) shrink it further and cut activation memory; the Ultra-Scale Playbook's pipeline chapter walks through them.

```python
bubble = lambda K, M: (K - 1) / (M + K - 1)
assert bubble(4, 1) == 0.75 and abs(bubble(4, 4) - 3 / 7) < 1e-12 and abs(bubble(4, 16) - 3 / 19) < 1e-12
```

## 8. Choosing a parallelism layout

Work through memory first, then communication:

1. **Does $16\Psi$ plus activations fit on one GPU?** Use plain DP (with activation checkpointing if activations are the problem). That's the A2 regime.
2. **Model states don't fit?** ZeRO-1, then ZeRO-2: same communication as DP. Then FSDP/ZeRO-3 at 1.5× communication.
3. **Single layers too big, or FSDP's all-gathers too slow across nodes?** Tensor parallelism inside a node (NVLink), where its per-layer all-reduces are cheap.
4. **Too many nodes for one FSDP group, or slow inter-node links?** Pipeline parallelism across nodes, with $M \ge 4K$ micro-batches.
5. **Sequences too long for one GPU's activations?** Context parallelism (ring attention, §3.4).

Then check that communication hides under compute: compare $T_c$ from §4 with the backward time from FLOPs/MFU (Week 9).

## 9. Common mistakes, and how to spot them

- **Timing without synchronization.** Symptom: absurdly fast kernels whose time doesn't grow with size. Fix: sync before and after (Exercise 1).
- **Including the warm-up.** Symptom: the first iteration is 10–100× slower and inflates the mean and std.
- **Accumulating in low precision.** Symptom: sums or losses that stall, or softmax rows that don't sum to 1. Keep accumulators in float32.
- **Tile-local causal masks.** Symptom: matches the reference for one tile and fails beyond (D1).
- **Top-left causal alignment when $N_q < N_k$.** Symptom: correct prefill, wrong decode; the first new token attends only to key 0.
- **$-\infty - (-\infty)$ in the online softmax.** Symptom: NaN rows for fully masked queries or empty splits.
- **Summing instead of averaging gradients.** Symptom: the logged gradient norm scales with the number of GPUs (D2). Adam hides it, SGD and gradient clipping don't.
- **Forgetting the initial broadcast.** Symptom: replicas drift apart from step 0; the loss differs by rank.
- **Not waiting on async handles.** Symptom: nondeterministic gradients, occasionally correct.
- **Collectives in different orders on different ranks.** Symptom: a hang (NCCL) or a shape-mismatch error. Every rank must issue the same collectives in the same order.
- **ZeRO without padding.** Symptom: crashes or wrong shards when $\Psi$ isn't divisible by $N_d$.

## 10. How this is used in practice in 2026

FlashAttention is the default everywhere: PyTorch's `scaled_dot_product_attention` dispatches to flash kernels, and the FlashAttention-4 line targets Blackwell GPUs (the PyTorch 2.15 release lets SDPA use FA4 even with different query/key and value head sizes). The merge rule of §3.4 now does work *inside* kernels: Lightning Context Parallel (December 2026) fuses context-parallel communication into the FA4 kernel and merges partial outputs there. Numerics remain an active topic: a September 2026 paper traces late-training gradient blow-ups in BF16 FlashAttention to rounding that breaks the identity $\sum_j dS_{ij} = 0$, the same row-sum structure as $D$ in §3.5.

On the distributed side, PyTorch 2.15 (October 2026) made a rewritten NCCL backend the default and added manual backward finalization to DDP and FSDP2, so the last bucket's all-reduce can overlap with work after `backward()`, attacking the $t_{\text{tail}}$ of §5.1. DeepSpeed and torchtitan keep ZeRO/FSDP as the backbone of data parallelism, and new work on FSDP collectives (October 2026) shows that the layout conversions around reduce-scatter and the interference of communication kernels with GEMMs are now a measurable share of step time. See the 🆕 section of the README for the sources.

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **Why does timing a CUDA function without `torch.cuda.synchronize()` give times that are too small, and why warm up?** Kernel launches are asynchronous, so the call returns once work is queued and the timer measures launch overhead. A sync after the call waits for completion; a sync before the timer starts drains earlier queued work. Warm-up absorbs one-time costs (context creation, cuBLAS heuristics, allocator growth, compilation and autotuning) that don't reflect steady state.
2. **Derive the online softmax update and the backward identity $D_i = \mathrm{rowsum}(dO \circ O)_i$.** With $m = $ running max and $\ell = \sum e^{x - m}$, a new block gives $m' = \max(m, \max X)$ and $\ell' = e^{m - m'}\ell + \sum_X e^{x - m'}$, since $e^{x - m'} = e^{x - m}e^{m - m'}$. For the backward, $dS_{ij} = P_{ij}(dP_{ij} - D_i)$ with $D_i = \sum_k P_{ik} dP_{ik}$; since $dP_{ik} = dO_i \cdot v_k$, $D_i = dO_i \cdot \sum_k P_{ik}v_k = dO_i \cdot O_i$.
3. **ZeRO memory and communication for $\Psi = 7.5$B on 64 GPUs.** Stage 0: 120 GB; stage 1: $30 + 90/64 = 31.4$ GB; stage 2: $15 + 105/64 = 16.6$ GB; stage 3: $120/64 = 1.9$ GB. Communication: $2\Psi$ for stages 0–2 (reduce-scatter + all-gather), $3\Psi$ for stage 3 (an extra parameter all-gather in the backward).
4. **Ring all-reduce time and bus bandwidth.** $T = 2(n-1)(\alpha + S\beta/n)$. busbw $= (S/T)\cdot 2(n-1)/n$, which equals the link bandwidth $1/\beta$ when $\alpha = 0$ for any $n$, because the ring's per-rank traffic $2\frac{n-1}{n}S$ is what the factor undoes. It's the number to compare against hardware link speed.
5. **Why bucket DDP gradients, and what limits overlap?** Per-parameter messages each pay latency $2(n-1)\alpha$; buckets amortize it (relative overhead $n\alpha B/b$). Overlap is limited to $\min(T_b, T_c)$ and by the tail: the first layers' gradients appear at the end of backward, so their bucket can't overlap with anything.
6. **Causal FlashAttention: how many tiles, and why bottom-right alignment?** $T(T+1)/2$ of $T^2$ for $T$ tiles per side, since tiles above the diagonal are fully masked. With $N_q < N_k$ the queries are the last $N_q$ positions (decoding with a cache), so query $i$ sits at $i + N_k - N_q$; top-left alignment would let the first new token see only key 0.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (PyTorch `torch/distributed/optim/zero_redundancy_optimizer.py` at `31a77fc`, v2.15.0)</summary>

1. **How does `_partition_parameters` (L651–723) split the work, and how does it differ from the paper's partition?** It sorts each parameter group by `numel` (largest first) and gives each parameter whole to the rank with the smallest total so far. Parameters are never split, so a rank can exceed the average by up to the largest parameter: a tied 38.6M-element embedding makes GPT-2 small 2.5× imbalanced on 8 ranks. ZeRO's $P_{os}$ (and Exercise 10) cuts a flat vector into equal slices, so loads match to within one element of padding.
2. **What does `_sync_params` (L813–827) send, and how?** For every rank it calls `_broadcast_params_from_rank`, which issues one async `broadcast` per parameter owned by that rank (or one per bucket with `parameters_as_bucket_view=True`), then waits on all handles. Each rank receives everyone else's updated parameters, the same data as an all-gather, but as many separate calls, each paying latency.
3. **What does `parameters_as_bucket_view` change (`_build_param_buckets`, L1317–1376)?** For each device and rank it allocates one flat tensor, copies that rank's trainable parameters into it, and sets `param.data` to a view at the right offset. Then a rank's shard is broadcast in one call. The cost: `param.data` now points into shared storage (anything holding the old storage is stale), all parameters in a bucket must share a dtype, and the bucket is rebuilt whenever trainability changes.
4. **Why do the first iterations skip updates with `overlap_with_ddp=True`?** The overlap hook needs DDP's bucket assignment, which DDP finalizes only after the second forward pass (third with `static_graph=True`). Until then the optimizer doesn't know which bucket a parameter is in, so the first two or three steps don't update (the class docstring's warning suggests dummy inputs).
5. **Total communication of DDP + `ZeroRedundancyOptimizer` versus ZeRO $P_{os}$?** DDP all-reduces every gradient ($2\Psi$ in ring terms) and the optimizer then broadcasts every parameter shard (about $\Psi$ more): about $3\Psi$, versus $2\Psi$ for reduce-scatter + all-gather. Every rank also ends up holding the full averaged gradient though it updates only its own shard, so gradient memory isn't reduced either; that's what ZeRO-2 fixes.

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design outline: pretrain a 7B dense model on 64 GPUs (8 nodes × 8 × 80 GB)</summary>

- **Requirements.** Tokens and deadline (for example 1T tokens in four weeks), sequence length (4K, later 32K), a target MFU, and restartability.
- **Data.** Pre-tokenized shards, deterministic per-rank sampling (rank $r$ takes every $n$-th sequence), checkpointed data-loader state so restarts don't repeat or skip data.
- **Model.** Decoder-only with RoPE, RMSNorm, SwiGLU, GQA; FlashAttention through SDPA; bf16 compute with float32 primary weights and reductions.
- **Training and parallelism.** Memory first: $16\Psi = 112$ GB per GPU rules out plain DP. ZeRO-1 over 64 ranks: $4\Psi + 12\Psi/64 \approx 29.3$ GB plus activations, with the same communication as DP. FSDP (ZeRO-3): 1.75 GB of state, at 1.5× communication but leaving room for longer sequences. A reasonable answer is FSDP (or HSDP: shard within a node, replicate across nodes) with activation checkpointing, adding tensor parallelism of 2–8 inside a node only if per-GPU activations at 32K don't fit, and context parallelism for long-context phases. Check that gradient reduce-scatter and parameter all-gathers hide under compute using the $\alpha$–$\beta$ model with measured busbw.
- **Evaluation.** Validation loss on held-out shards every N steps; a small downstream suite; throughput, MFU and per-rank step-time spread logged to catch stragglers.
- **Serving.** Out of scope for pretraining, but export to a format the inference stack reads, and keep the tokenizer and config versioned with the checkpoint.
- **Cost.** GPU-hours ≈ $6\Psi D / (\text{MFU} \cdot \text{peak FLOP/s} \cdot 3600)$; compare candidate layouts by measured MFU on a short run, not on paper.
- **Risks.** Loss spikes (keep checkpoints, monitor grad norm), hangs (timeouts and a stack-dump tool such as py-spy), silent data-parallel bugs (check that the grad norm doesn't change with world size), stragglers, numerics in low precision, and checkpoint corruption.

</details>
