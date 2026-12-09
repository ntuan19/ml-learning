# Week H6 lecture notes · Triton and FlashAttention in depth

These notes are the lesson. They pick up where Week 10 stopped: there you derived the online softmax, wrote a tiled forward and backward in PyTorch and a Triton forward for CS336 A2. This week you take the algorithm apart the way the kernel authors did, through three generations of hardware: FlashAttention-2 on the A100, FlashAttention-3 on the H100, FlashAttention-4 on the B200. Run every code block top to bottom in one Python session on the CPU; each `assert` checks a claim from the text.

**Notation.** $N$ is the sequence length ($N_q$, $N_k$ when queries and keys differ), $d$ the head dimension, $B_r \times B_c$ a tile of query rows by key columns, $T_r = \lceil N_q/B_r \rceil$ and $T_c = \lceil N_k / B_c \rceil$ the tile counts. $S = QK^\top/\sqrt d$, $P = \mathrm{softmax}(S)$ row-wise, $O = PV$. $m_i$ is a running row max, $\ell_i$ a running row sum, $L_i = m_i + \log \ell_i$ the logsumexp. $H_q$ and $H_{kv}$ are query and key/value head counts, $g = H_q / H_{kv}$ the group size.

```python
import math, numpy as np, scipy.linalg, torch
rng = np.random.default_rng(0)
```

## 0. Learning objectives

By the end you can:
1. Count the FLOPs and the HBM traffic of attention, forward and backward, and turn a kernel time into TFLOPs/s and a fraction of peak.
2. Write Triton kernels with program ids, masked loads, an L2-friendly launch order and int64 offsets, and say what the compiler does with them.
3. Derive FlashAttention-2's forward (deferred normalization, a single saved statistic, exp2 arithmetic, tile skipping for causal, sliding-window and GQA attention) and implement it.
4. Derive the backward pass from the logsumexp alone and implement it without atomics, with GQA, knowing the exact FLOP price of determinism.
5. Explain what FlashAttention-3 (asynchrony, FP8 with block quantization and Hadamard rotations) and FlashAttention-4 (software exp2, lazy rescaling, LPT scheduling) change, and reproduce two of their accuracy tables on the CPU.

## 1. Accounting: FLOPs, bytes, and where the time goes

**Intuition.** A GPU is a factory with one enormous assembly line (the tensor cores, which only multiply matrices) and a small hand-finishing bench (exponentials, maxes, sums, masks). The bench becomes the bottleneck unless it gets very little work. Every FlashAttention version answers "how do we keep the line busy?"

**The FLOP convention.** All the papers count only the two matmuls of the forward: $QK^\top$ and $PV$ each cost $2 N_q N_k d$ FLOPs per head (one multiply and one add per term). So the forward is $4 N_q N_k d$ per head, times batch and heads. Causal attention counts half. The backward has five matmuls (recompute $S$, then $dV$, $dP$, $dQ$, $dK$), so it counts $2.5\times$ the forward. Exercise 1 implements this; the Triton tutorial's benchmark uses the same rule (`total_flops *= 2.5  # 2.0(bwd) + 0.5(recompute)`).

**Worked example.** FA2 §4.1 benchmarks a hidden size of 2048 with head dimension 64, so 32 heads, at 16k tokens per batch. At sequence length 2048 that is batch 8, and the forward is $4 \cdot 8 \cdot 32 \cdot 2048^2 \cdot 64 \approx 2.75 \times 10^{11}$ FLOPs. At FA2's best A100 forward speed (about 230 TFLOPs/s, 73% of the 312 peak) that is 1.2 ms.

```python
flops = 4 * 8 * 32 * 2048**2 * 64
assert flops == 274_877_906_944
assert abs(flops / 230e12 * 1e3 - 1.195) < 0.01      # milliseconds
assert abs(230 / 312 - 0.737) < 0.001                  # the "73% of peak" claim
```

**Why non-matmul work matters.** On the A100, FP16 matmul peaks at 312 TFLOPs/s but non-matmul FP32 at 19.5 TFLOPs/s, so one non-matmul FLOP costs as much time as 16 matmul FLOPs (FA2 §3.1). Per score element the forward does $4d$ matmul FLOPs (256 at $d = 64$) and a handful of non-matmul ones: a scale, a max, a subtraction, an exponential, a sum, and the rescaling of the output row. If those were 16 FLOPs, they would cost as much time as all 256 matmul FLOPs. That is why FA2 hunts non-matmul FLOPs, and why FA3 and FA4 hunt the exponential in particular (§5–6).

```python
assert 312 / 19.5 == 16.0
d = 64; assert 4 * d == 256 and 16 * 16 == 256      # 16 non-matmul FLOPs ~ all 256 matmul FLOPs
```

**Bytes.** Standard attention writes $S$ and $P$ to HBM, $\Theta(N^2)$ per head; FlashAttention never does, so its HBM traffic is $\Theta(N^2 d^2 / M)$ for on-chip memory $M$ (FA1 Theorem 2, Week 10) and its extra memory is the output plus one float per row. The build measures it: forward plus backward at $N = 16384$ should allocate about $4\times$ the bytes of $Q$ (for $O$ and the three gradients), not the $256\times$ that one bf16 copy of $P$ needs at 16 heads and $d = 64$.

```python
n, h, d, bf16 = 16384, 16, 64, 2
q_bytes = h * n * d * bf16
assert h * n * n * bf16 / q_bytes == 256               # one bf16 copy of P, in units of bytes(q)
assert abs((4 * q_bytes + 2 * h * n * 4) / q_bytes - 4.0625) < 1e-12   # O, dQ, dK, dV + fp32 L and D
```

## 2. Triton's model: programs, blocks and masks

**Intuition.** CUDA asks you to program one thread; Triton asks you to program one *tile*. You write what a single program instance does to a block of, say, $128 \times 64$ elements, and the compiler decides how the threads of the block split that work, how data moves through shared memory, and which tensor-core instructions to use. It is like giving a crew a floor plan instead of telling each worker where to stand.

**The pieces.** A kernel is a Python function under `@triton.jit`. `tl.program_id(axis)` says which tile this instance owns; `tl.arange(0, BLOCK)` builds a block of offsets (`BLOCK` a power-of-two `tl.constexpr`, a compile-time constant); `tl.load(ptrs, mask=..., other=...)` reads a block, filling masked-off lanes with `other`; `tl.dot` is a tile matmul on the tensor cores with an fp32 accumulator. The compiler lowers this through Triton IR (TTIR), Triton GPU IR (TTGIR, where layouts and shared-memory buffers appear), LLVM IR and PTX to a cubin (Lecture 29). `TRITON_INTERPRET=1` skips all of that and runs the kernel in NumPy, which is how Triton Puzzles works without a GPU.

**Masks are values, not absences.** `other=0.0` puts a real zero into padded lanes. For a sum that is harmless. For attention scores it is a bug: a padded key with $k = 0$ gets score $q \cdot 0 = 0$, which is a perfectly good logit, so it takes softmax weight $e^{0 - m}$ and dilutes every row. You must also set padded scores to $-\infty$. Debug drill D1 is this bug; it hides under causal masking because a padded key's index is past every real query's index.

```python
s = np.array([2.0, 1.0, 0.0])                        # last key is padding, loaded as k = 0
p_bad = np.exp(s - s.max()) / np.exp(s - s.max()).sum()
p_ok = np.exp(s[:2] - 2.0) / np.exp(s[:2] - 2.0).sum()
assert p_bad[2] > 0.09 and abs(p_ok.sum() - 1) < 1e-12   # padding steals 9% of the weight
```

**The L2 swizzle.** A matmul kernel launches one program per output tile. If programs run in row-major order, the first wave of programs shares one tile-row of $A$ but needs every tile-column of $B$. The Triton matmul tutorial's example is a $9 \times 9$ tile grid with 9 programs in flight and 9 blocks along $K$: row-major order loads $1 \cdot 9 + 9 \cdot 9 = 90$ blocks, while grouping 3 tile-rows at a time loads $3 \cdot 9 + 3 \cdot 9 = 54$. In general, $W$ concurrent programs arranged as $G$ rows by $W/G$ columns touch $G + W/G$ tile-lines, which is smallest at $G = \sqrt W$. The tutorial reports this is worth more than 10% on an A100 (220 to 245 TFLOPs/s). Exercise 3 implements the mapping, including the short last group that the `min(...)` handles.

```python
lines = lambda W, G: G + W / G
assert 9 * lines(9, 1) == 90 and 9 * lines(9, 3) == 54
assert min(range(1, 10), key=lambda G: lines(9, G)) == 3
```

**int64 offsets.** Pointer arithmetic in Triton is int32 unless you say otherwise. With $B = 8$, $H = 32$, $N = 65536$ and $d = 128$, the last element's offset is $2^{31}$, one past the int32 range. The tutorial casts `(bhid * N_CTX).to(tl.int64)` for exactly this reason; your build does it on the batch offset.

```python
assert 8 * 32 * 65536 * 128 == 2**31
```

## 3. FlashAttention-2: the forward pass

**Intuition.** Reading a long list of exam scores one page at a time, you can keep the running maximum and a running sum of $e^{x - \max}$; whenever a new page raises the maximum, you shrink what you have so far by $e^{m_\text{old} - m_\text{new}}$. That is the online softmax from Week 10. FA2 adds three economies: never divide until the end, remember one number per row, and never do work for tiles the mask hides.

**Derivation: deferred normalization.** For one query row, process key blocks $j = 1, 2, \dots$ and keep
$$
m^{(j)} = \max\!\big(m^{(j-1)}, \operatorname{rowmax} S^{(j)}\big),\quad
\ell^{(j)} = e^{m^{(j-1)} - m^{(j)}} \ell^{(j-1)} + \operatorname{rowsum} e^{S^{(j)} - m^{(j)}},\quad
\tilde O^{(j)} = e^{m^{(j-1)} - m^{(j)}} \tilde O^{(j-1)} + e^{S^{(j)} - m^{(j)}} V^{(j)} .
$$
By induction, $\tilde O^{(j)} = \sum_{k \le j} e^{S^{(k)} - m^{(j)}} V^{(k)}$ and $\ell^{(j)} = \sum_{k\le j} \operatorname{rowsum} e^{S^{(k)} - m^{(j)}}$: each step multiplies the old terms by $e^{m^{(j-1)} - m^{(j)}}$, which changes their reference point from $m^{(j-1)}$ to $m^{(j)}$. So after the last block, $\tilde O / \ell = \sum_k e^{S^{(k)}} V^{(k)} / \sum_k \operatorname{rowsum} e^{S^{(k)}} = O$. FlashAttention-1 instead kept $O$ normalized after every block, which costs a division of the whole $B_r \times d$ accumulator per block; FA2 does one division per row at the end (FA2 §3.1.1, tweak 1).

**One statistic.** The backward needs to rebuild $P_{ij} = e^{S_{ij}}/\sum_k e^{S_{ik}}$. FA1 saved both $m$ and $\ell$. But $P_{ij} = e^{S_{ij} - m_i}/\ell_i = e^{S_{ij} - (m_i + \log \ell_i)} = e^{S_{ij} - L_i}$, so the logsumexp $L$ alone suffices (tweak 2). Debug drill D2 saves $m$ instead: $e^{S - m}$ is the unnormalized softmax, too large by the factor $\ell_i \ge 1$, and every gradient comes out scaled row by row.

**exp2 arithmetic.** GPUs compute $2^x$ natively; $e^x$ costs an extra multiply by $\log_2 e$. Fold that constant into the score scale once: $S_2 = QK^\top \cdot \log_2 e / \sqrt d$, then use `exp2` everywhere, and convert back at the end with $L = (m_2 + \log_2 \ell) \ln 2$. The Triton tutorial does exactly this (`qk_scale = sm_scale * 1.44269504`). Its backward also pre-scales $K$ by `sm_scale * RCP_LN2`, and then must de-scale $dQ$ by `LN2` and $dK$ by `sm_scale` at the end (code-reading question 1).

```python
x = rng.normal(size=1000)
assert np.allclose(np.exp(x), np.exp2(x * 1.4426950408889634), rtol=1e-14)
s = rng.normal(size=(4, 7)); m = s.max(1); l = np.exp(s - m[:, None]).sum(1)
L = m + np.log(l)
assert np.allclose(np.exp(s - L[:, None]), np.exp(s) / np.exp(s).sum(1, keepdims=True))
assert np.all(l >= 1)                                   # so exp(S - m) overshoots P by l >= 1
```

**Masks as tile classes.** With a causal mask, a tile is one of three kinds: fully hidden (skip it: no loads, no matmuls), fully visible (no mask needed) or cut by the diagonal (apply the mask). For a square causal attention with $B_r = B_c$, block row $i$ has $i$ fully visible tiles and one diagonal tile, so $T(T+1)/2$ of the $T^2$ tiles are visited and only $T$ are masked: "we only need to apply the causal mask to one block per row" (FA2 §3.1.1, *Causal masking*). FA2 reports a 1.7–1.8× speedup from skipping. With $N = 128$ and blocks of 32, that is 10 tiles visited and 4 masked.

```python
def tiles(n, b, keep):                  # keep(i, j) is the mask
    mask = np.fromfunction(keep, (n, n), dtype=int)
    t = [mask[r:r+b, c:c+b] for r in range(0, n, b) for c in range(0, n, b)]
    return sum(x.any() for x in t), sum(x.any() and not x.all() for x in t)
assert tiles(128, 32, lambda i, j: j <= i) == (10, 4)
T = 64; assert T * (T + 1) // 2 / T**2 == 0.5078125     # just over half the work at T = 64
```

**Rectangles, windows and groups.** When $N_q \ne N_k$ (decoding with a KV cache, or chunked prefill), flash-attn aligns the causal mask to the bottom-right corner: query $i$ sees key $j$ when $j \le i + N_k - N_q$, so the last query sees every key. A sliding window of $w$ keys to the left adds $j \ge i + N_k - N_q - w$. Both are bands, so the tile classification above still works with the band's edges; with a window, the work per row is $O(w)$ instead of $O(N)$, and the tile count drops accordingly. If $N_q > N_k$, the first $N_q - N_k$ queries see nothing: the convention is output 0 and $L = -\infty$ (Exercise 9 tests it). Grouped-query attention (GQA) lets $g$ query heads share one K/V head: query head $h$ reads K/V head $\lfloor h/g \rfloor$, which saves KV-cache memory and loads but changes nothing in the forward math.

**Parallelism and warps (FA2 §3.2–3.3).** FA1 launched one thread block per (batch, head), which fills an A100's 108 SMs only when batch × heads is large (say ≥ 80). FA2 also splits the query sequence across thread blocks, a loop order Phil Tillet's Triton kernel used first. Inside a block, FA1 split $K$ and $V$ across the 4 warps ("split-K"), so the warps had to combine partial results through shared memory; FA2 splits $Q$, so each warp owns its rows and needs no exchange.

## 4. The backward pass: rebuilt from $L$, and deterministic

**Derivation.** With $S$, $P$, $O$ as above and upstream gradient $dO$, the chain rule gives $dV = P^\top dO$ and $dP = dO\,V^\top$. The softmax Jacobian for row $i$ is $\partial P_{ij}/\partial S_{ik} = P_{ij}(\delta_{jk} - P_{ik})$, so
$$
dS_{ik} = \sum_j dP_{ij} P_{ij}(\delta_{jk} - P_{ik}) = P_{ik}\Big(dP_{ik} - \sum_j P_{ij} dP_{ij}\Big) = P_{ik}(dP_{ik} - D_i).
$$
The row term is $D_i = \sum_j P_{ij} dP_{ij} = \sum_j P_{ij}\, dO_i \cdot V_j = dO_i \cdot \big(\sum_j P_{ij} V_j\big) = dO_i \cdot O_i$. That last step is why the backward can compute $D$ from two $N \times d$ arrays in a cheap preprocessing pass instead of an $N \times N$ reduction. Finally $dQ = dS\,K/\sqrt d$ and $dK = dS^\top Q/\sqrt d$ (the $1/\sqrt d$ comes from $S = QK^\top/\sqrt d$).

```python
q, k, v, do = (torch.randn(6, 4, dtype=torch.float64, requires_grad=True) for _ in range(4))
o = torch.softmax(q @ k.T / 2, -1) @ v; o.backward(do.detach())
with torch.no_grad():
    p = torch.softmax(q @ k.T / 2, -1); dp = do @ v.T
    D = (do * o).sum(1)
    assert torch.allclose(D, (p * dp).sum(1))                    # D = rowsum(dO * O)
    ds = p * (dp - D[:, None])
    assert torch.allclose(q.grad, ds @ k / 2) and torch.allclose(k.grad, ds.T @ q / 2)
    assert torch.allclose(v.grad, p.T @ do)
```

**Two loop orders, one conflict.** $dK_j$ and $dV_j$ are sums over query blocks $i$; $dQ_i$ is a sum over key blocks $j$. Whichever loop is outside, one of them is a sum across programs. FA2's Algorithm 2 puts key blocks outside (each program owns $dK_j, dV_j$) and adds into $dQ_i$ in HBM with atomic adds. Atomics have two costs: contention, and nondeterminism, because floating-point addition is not associative and the order in which programs arrive changes from run to run.

```python
a, b, c = np.float32(1e8), np.float32(-1e8), np.float32(1.0)
assert (a + b) + c == 1.0 and a + (b + c) == 0.0       # the order of additions changes the answer
```

**The deterministic design.** The alternative (CS336 A2 §4.2.3's Triton backward, and the Triton tutorial's `_attn_bwd`) recomputes instead of communicating: one pass with key blocks outside owns $dK$ and $dV$ (4 matmuls per tile: $S$, $dV$, $dP$, $dK$), and a second pass with query blocks outside owns $dQ$ (3 matmuls: $S$, $dP$, $dQ$). No output is written by two programs, so the result is bitwise reproducible. The price is exact: 7 matmuls instead of 5, or $1.4\times$ the conventional backward FLOPs, which Exercise 10 counts through its `matmul` hook. FA4's deterministic mode keeps one pass but serializes the $dQ$ reductions with semaphores in a fixed order, and reports up to 75% of the nondeterministic speed (FA4 §3.2.4); reinforcement-learning pipelines that need reproducible gradients are its customers.

**GQA in the backward.** If $g$ query heads read K/V head $h_{kv}$, then by the chain rule $dK_{h_{kv}} = \sum_{h \in \text{group}} dK^{(h)}$, and the same for $dV$ (FA2 §3.1.2, *Multi-query attention and grouped-query attention*). In the deterministic design, the program that owns key block $j$ of head $h_{kv}$ simply loops over the $g$ query heads of its group; no extra reduction kernel is needed.

```python
assert 7 / 5 == 1.4
```

## 5. FlashAttention-3: asynchrony and FP8 on Hopper

**Intuition.** On the H100 the exponentials alone become a second assembly line that must run alongside the matmuls. FA3 turns the kernel into a pipeline with dedicated workers: producer warps that only load, consumer warpgroups that only compute, and a schedule in which one group's softmax overlaps the other's matmuls.

**The exp bottleneck, in numbers.** The H100 SXM5 does 989 TFLOPs/s of FP16 matmul but only 3.9 TFLOPs/s of special functions like exp (16 operations per SM per clock, 132 SMs, 1830 MHz). At $d = 128$ there are $4d = 512$ matmul FLOPs per exponential, yet the exponential unit is about 256 times slower, so the exps need about half as much time as the matmuls (FA3 §3). If the two ran one after the other, the matmuls could never exceed about two-thirds of their peak.

```python
mufu = 16 * 132 * 1.83e9
assert abs(mufu / 1e12 - 3.865) < 0.001                  # the 3.9 TFLOPs/s figure
ratio = 989e12 / mufu; assert 250 < ratio < 260           # "256x lower throughput"
assert abs(512 / ratio - 2.0) < 0.05                       # exp time is ~50% of the matmul time
assert abs(1 / (1 + 0.5) - 2 / 3) < 1e-12                  # if serialized
```

**Warp specialization and ping-pong (FA3 §3.1–3.2).** A producer warp issues TMA (Tensor Memory Accelerator) copies of $K$ and $V$ tiles into a circular shared-memory buffer and gives back most of its registers; consumer warpgroups wait on barriers and issue asynchronous WGMMA matmuls. Barriers make warpgroup 1 do its softmax while warpgroup 2 does its GEMMs, then swap; within a warpgroup, the next tile's $QK^\top$ is issued before the current softmax finishes. FA3 reports that ping-pong scheduling alone moved the FP16 forward at $d = 128$, $N = 8192$ from about 570 to 620–640 TFLOPs/s, and its Table 2 ablation shows 661 TFLOPs/s with everything on, 582 without the intra-warpgroup pipelining and 570 without warp specialization.

**FP8 and its layouts.** FP8 WGMMA doubles matmul throughput but requires both operands "k-major" in shared memory, which $V$ is not for the second GEMM, so FA3 transposes $V$ tiles in the kernel; and the fp32 accumulator of the first GEMM comes out in a different register layout from the one the second GEMM expects for $P$, which FA3 fixes with a byte permutation (§3.3).

**E4M3 numbers.** An E4M3 float has 1 sign, 4 exponent (bias 7) and 3 mantissa bits: 8 evenly spaced values per power of two, normals down to $2^{-6}$, subnormals spaced $2^{-9}$ below that, and a largest finite value of $1.75 \cdot 2^8 = 448$ (the `fn` variant reserves only all-ones for NaN). Rounding to nearest makes the relative error at most half a spacing: $2^{e-4}/2^e = 2^{-4} = 6.25\%$ for normal numbers. Exercise 7 builds this rounding and checks it bit-for-bit against `torch.float8_e4m3fn`.

```python
assert 1.75 * 2**8 == 448 and 2.0**-6 / 8 == 2.0**-9
y = torch.tensor([1.0625, 1.1875, 2**-10, 470.0]).to(torch.float8_e4m3fn).float().tolist()
assert y == [1.0, 1.25, 0.0, 448.0]                       # ties to even, flush below 2^-10, saturate
```

**Block quantization.** One scale per tensor is set by the tensor's largest value, so a block of small values lands in the subnormals and loses its precision. FA3 keeps one scale per $B_r \times d$ (or $B_c \times d$) tile instead, which costs nothing because the kernel already works tile by tile: the scales multiply each tile of $S$ on the way out.

**Incoherent processing.** Outliers are the other enemy: one entry of size 100 in a row of $N(0,1)$ entries sets the scale for everything else, and its own rounding error lands in a single huge product. FA3 multiplies $Q$ and $K$ by a random orthogonal matrix $M = D H/\sqrt d$, where $D$ is a diagonal of random signs and $H$ a Hadamard matrix. Because $MM^\top = I$, $(QM)(KM)^\top = QK^\top$: attention is unchanged. But a spike $c\,e_i$ becomes $c\,(D H/\sqrt d)_{i,:}$, whose entries all have magnitude $c/\sqrt d$; the ratio of max to RMS drops from $\sqrt d$ to 1. The fast Walsh–Hadamard transform applies $H$ in $d \log_2 d$ additions with no matrix at all (Exercise 6), and FA3 notes that it can be fused with the rotary embedding.

```python
dd = 64; M = np.diag(rng.choice([-1.0, 1.0], dd)) @ scipy.linalg.hadamard(dd) / 8
assert np.allclose(M @ M.T, np.eye(dd))
spike = np.zeros(dd); spike[3] = 100.0
r = spike @ M
assert np.allclose(np.abs(r), 100 / 8)                    # max / rms: from 8 = sqrt(64) down to 1
```

**Reproducing Table 3, on the CPU.** FA3 §4.3 draws $Q, K, V$ from $N(0,1)$ plus $N(0,100)$ on 0.1% of the entries, and reports RMSE against an FP64 reference: 2.4e-2 for per-tensor FP8 and 9.1e-3 for FA3's FP8 with both techniques, 2.6× better; without incoherent processing FA3 is back at 2.4e-2. Exercise 8 simulates only the input quantization (the kernel's FP8 $P$ and its fp32 softmax aren't modeled), and gets the same ordering with a smaller gap. On the four draws in the tests ($N = 512$, $d = 128$, blocks of 64 rows), the RMSE averages 1.05e-2 per-tensor, 9.8e-3 with block quantization and 7.6e-3 with block quantization plus the rotation; most of the gain comes from the rotation, as in the paper. The ZYFA paper (🆕) attacks the part this simulation leaves out, rounding $P$ itself.

## 6. FlashAttention-4: Blackwell's new bottlenecks

**Intuition.** On the B200 the matmul line doubled again but the exponential bench did not. FA4 does some exponentials by hand on the ordinary multiply-add units, skips work that turns out not to matter, and schedules the uneven causal work like a good project manager.

**Feeds and speeds (FA4 §3.1.1).** Per SM per clock, the B200 does 8192 dense BF16 matmul FLOPs but only 16 exponentials. For a $128 \times 128$ tile with $d = 128$, the two GEMMs take $2 \cdot 2 \cdot 128^3 / 8192 = 1024$ cycles and the $128^2$ exponentials take $16384/16 = 1024$ cycles: the exponentials are as slow as the matmuls (FA4 Table 1).

```python
assert 2 * 2 * 128**3 // 8192 == 1024 and 128 * 128 // 16 == 1024
```

**Derivation: exp2 by polynomial (FA4 §3.1.3).** Write $x = \lfloor x \rfloor + f$ with $f \in [0,1)$ (Cody–Waite range reduction). Then $2^x = 2^{\lfloor x \rfloor} \cdot 2^f$ (eq. 4). The integer part is free: a float32 is $2^{e-127}(1 + \text{mantissa})$, so adding $\lfloor x\rfloor$ to the 8-bit exponent field, as an integer add of $\lfloor x\rfloor \ll 23$ on the bit pattern, multiplies by $2^{\lfloor x\rfloor}$. The fractional part is a polynomial $p(f) = \sum_{i=0}^{n} p_i f^i \approx 2^f$ with $p_0 = 1$ (eq. 5), evaluated with $n$ fused multiply-adds by Horner's rule. FA4 clamps $x \ge -127$ first, so a masked score of $-\infty$ becomes exactly zero bits. The best polynomial minimizes the *maximum* relative error, not the mean square; Lawson's algorithm finds it by re-weighting a least-squares fit toward the points where the error is largest. Running it reproduces FA4's Table 2 (FP32 column) to two significant figures:

```python
def lawson(deg, iters=200):
    f = np.linspace(0, 1, 4097); t = np.exp2(f)
    A = f[:, None] ** np.arange(1, deg + 1) / t[:, None]; b = 1 - 1 / t; w = np.full(f.size, 1 / f.size)
    for _ in range(iters):
        c, *_ = np.linalg.lstsq(A * np.sqrt(w)[:, None], b * np.sqrt(w), rcond=None)
        w = w * np.abs(A @ c - b); w /= w.sum()
    return np.concatenate([[1.0], c])
def rel_err(c):
    x = np.linspace(-30, 0, 1_000_001).astype(np.float32); xi = np.floor(x); f = x - xi
    p = np.full_like(f, np.float32(c[-1]))
    for ci in np.float32(c[-2::-1]): p = p * f + ci
    y = (p.view(np.int32) + (xi.astype(np.int32) << 23)).view(np.float32)
    e = np.abs(y / np.exp2(x.astype(np.float64)) - 1); return e.max(), e.mean()
mx3, mean3 = rel_err(lawson(3)); mx4, mean4 = rel_err(lawson(4))
assert 8.4e-5 < mx3 < 8.8e-5 and 5.3e-5 < mean3 < 5.6e-5    # paper: 8.77e-5 and 5.43e-5
assert 2.8e-6 < mx4 < 3.1e-6 and 1.8e-6 < mean4 < 1.9e-6    # paper: 3.05e-6 and 1.84e-6
assert mx3 < 2.0**-8 / 2                                      # far below half a BF16 ulp (2^-9)
```

The degree-3 error, about $9 \times 10^{-5}$, is invisible once $P$ is rounded to BF16 (relative spacing $2^{-8}$), which is why FA4 uses it, and only on 10–25% of each row so the FMA units and the exponential unit share the work.

**Derivation: lazy rescaling (FA4 §3.1.4).** The online softmax rescales the accumulator whenever the running max grows. But nothing in §3's induction needs $m$ to be the true max: for *any* reference value $c_i$, $\sum_k e^{S_{ik} - c_i} V_k / \sum_k e^{S_{ik} - c_i} = O_i$, because the factor $e^{-c_i}$ cancels. The max only matters for overflow. So FA4 keeps the old max unless the new block's max exceeds it by more than a threshold $\tau$, and pays for rescaling only then. With a stale max, every exponent is at most $\tau$, so $p \le 2^\tau$ in base-2 units; FA4 uses $\tau = \log_2 256 = 8$, a factor that fp32 accumulators absorb easily. After the first few blocks the max rarely jumps by that much. In the Exercise 9 test (two heads, causal $256 \times 256$, blocks of 16 by 32), the threshold cuts the rescale events from 484 to 2 with a result identical to $10^{-12}$. On the GPU the decision is made per warp (rescale if any lane needs it), because a warp executes one instruction stream.

**Scheduling: longest job first (FA4 §3.3).** In causal attention, query block $i$ visits $i + 1$ key blocks, so work tiles have very different lengths. A persistent kernel hands tiles to SMs as they free up; if the longest tiles come last, the GPU idles at the end while one SM finishes. Graham's longest-processing-time-first rule (LPT) sorts tiles by decreasing cost and has a makespan within $\tfrac43 - \tfrac1{3m}$ of optimal on $m$ workers. FA4 traverses query blocks in reverse within L2-sized head sections and reports 4–8% more FLOPs/s for MHA and 7–14% for MQA on an H200. Exercise 4 simulates 64 query blocks × 16 heads on 132 SMs: in-order greedy scheduling finishes at 292 block-units, LPT at 253, against a lower bound of 252.1.

```python
costs = np.tile(np.arange(1, 65), 16); lower = max(costs.sum() / 132, costs.max())
assert abs(lower - 252.12) < 0.01 and 253 / lower < 1.004 and abs(292 / 253 - 1.154) < 0.001
```

## 7. Common mistakes, and how to spot them

- **Padded keys scored as 0 (drill D1).** Masked loads return `other`, a real value. Symptom: results depend on whether $N$ is a multiple of the block size, while causal attention looks fine. Mask padded *scores* to $-\infty$.
- **Saving the max instead of the logsumexp (drill D2).** The forward is perfect; every gradient is off by a per-row factor $\ell_i \ge 1$. Save $L = m + \log \ell$.
- **Top-left versus bottom-right causal alignment.** They agree only when $N_q = N_k$: PyTorch's `is_causal=True` is top-left, flash-attn (since 2.1) bottom-right. Test with $N_q \ne N_k$.
- **A folded scale left in a gradient.** If $K$ is pre-scaled to save multiplies, $dQ$ carries the factor and must be de-scaled (the tutorial's final `* LN2`).
- **Empty rows.** With $m = -\infty$, $-\infty - (-\infty)$ is NaN. Define $o = 0$, $L = -\infty$, and in the backward treat $L = -\infty$ as $+\infty$ so $P = 0$.
- **int32 offsets** overflow at $2^{31}$ elements (§2): garbage or illegal addresses only at long context.
- **Untested determinism.** Two backward passes on the same inputs should agree bit for bit; the build's target T4 checks it.
- **Triton 3.9 changes.** Block pointers (`tl.make_block_ptr`, `tl.advance`) are gone in favor of tensor descriptors; `x.exp()` on fp16 no longer compiles (cast first); Python scalars no longer widen results; `cache_modifier` and `eviction_policy` are keyword-only.

## 8. How this is used in practice in 2026

PyTorch's `scaled_dot_product_attention` dispatches to a FlashAttention-2 backend (among others), and FlexAttention compiles custom masks into Triton kernels that skip hidden tiles exactly as in §3. The `flash-attn` package (2.8.3) remains the FA2 workhorse on Ampere and Ada and carries FA3 for Hopper; FA4 ships separately as `flash-attn-4` (weekly 4.0 betas through December 2026), written in CuTe-DSL, which cut its compile times from about a minute to seconds (FA4 Table 4). Triton is at 3.9, and new kernels increasingly appear first in Triton dialects: a Triton TLX version of the FA4 pipeline reports beating FA4 on B200. FP8 attention has reached AMD (ZYFA) and FP4 attention Blackwell (Direct-P); the README's 🆕 section links each. All of them rely on the habits this week drills: an exact CPU reference, error measured against a low-precision PyTorch baseline, the shared FLOP convention, and determinism as a tested property.

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **What problem does the online softmax solve, and what does FA2 change about it?** Softmax needs a whole row's max and sum before any output, but a row of $S$ doesn't fit on chip. The online form keeps a running max and sum and rescales past work when the max grows, so the row is consumed one tile at a time. FA2 keeps the output unnormalized until the end (one division per row instead of per tile), saves only $L = m + \log\ell$ for the backward, and works in exp2.
2. **Why is FlashAttention faster than standard attention at the same FLOPs?** Standard attention is memory-bound: it writes and rereads the $N \times N$ matrices $S$ and $P$ in HBM. FlashAttention keeps them on chip, so HBM traffic falls from $\Theta(Nd + N^2)$ to $\Theta(N^2 d^2/M)$, and the kernel becomes limited by the tensor cores and the exponentials instead.
3. **Derive $D_i$ and say why it matters.** $dS_{ik} = P_{ik}(dP_{ik} - D_i)$ with $D_i = \sum_j P_{ij} dP_{ij} = dO_i \cdot O_i$. It turns an $N \times N$ row reduction into an $N \times d$ dot product computed once before the main loop.
4. **What does a deterministic backward cost, and why would you pay it?** Two passes, 7 matmuls instead of 5: $1.4\times$ the backward FLOPs. In exchange no output is written by two programs, so gradients are bitwise reproducible across runs, which RL and debugging workflows need. (FA4's semaphore version is up to 75% of the nondeterministic speed.)
5. **Why does FA3 rotate $Q$ and $K$ by a Hadamard matrix before FP8, and why is it free mathematically?** Outliers set the quantization scale and waste the 3 mantissa bits of everything else; the rotation spreads each outlier evenly across all $d$ coordinates. Because $M$ is orthogonal, $(QM)(KM)^\top = QK^\top$, so attention is unchanged; the fast transform costs $O(d\log d)$ and can be fused with RoPE.
6. **Why can FA4 skip rescaling, and what bounds the risk?** Any reference value in place of the max cancels between numerator and denominator, so a stale max is exact; the max only prevents overflow. Rescaling only when the max grows by more than $\tau = 8$ (base 2) keeps every $p \le 2^8 = 256$.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (Triton `python/tutorials/06-fused-attention.py` at `b7ddcf8`, v3.9.0)</summary>

1. **Units of `M` and the de-scaling.** The forward folds $\log_2 e$ into `qk_scale = sm_scale * 1.44269504`, so `m_i` is a base-2 max and the epilogue stores `m_i + log2(l_i)`, a base-2 logsumexp. The backward pre-multiplies $K$ by `sm_scale * RCP_LN2` (with `RCP_LN2` = $1/\ln 2 = \log_2 e$), so its recomputed scores are base-2 too and `exp2(qk - m)` is exactly $P$. The cost: $dQ = dS\,K_\text{scaled}$ carries the extra factor `sm_scale / ln 2`, and the program needs only `sm_scale`, so it multiplies by `LN2` at the end; $dK = dS^\top Q$ never saw the scale, so it is multiplied by `sm_scale`.
2. **Why `l_i` starts at 1.0.** For this kernel the initial value never matters. `m_i` starts at $-\infty$ and every row sees at least key 0, so the first update's `alpha = exp2(m_i - m_ij)` is exactly 0 and `l_i * alpha` throws the initial value away; 0 would give the same result. It would matter only for a row that sees no key at all, and then `alpha = exp2(-inf - (-inf))` is NaN whatever `l_i` started at. That is why your NumPy reference (Exercise 9), which must handle empty rows, guards them explicitly instead.
3. **The `STAGE` split.** For causal attention the forward calls the inner loop twice: stage 1 over key blocks left of the diagonal block, $[0, \text{start\_m} \cdot \text{BLOCK\_M})$, with no mask, and stage 2 over the diagonal block with `offs_m[:, None] >= start_n + offs_n[None, :]`. Stage 3 is the non-causal single pass. That is FA2's "mask only one block per row", with the hidden tiles to the right never visited.
4. **`BLOCK_N1 % BLOCK_M1 == 0` and `BLK_SLICE_FACTOR`.** The dK/dV loops run a fixed number of steps with no bounds masks: for a causal key block starting at `start_n`, the masked part is the square strip of query rows `[start_n, start_n + BLOCK_N1)`, done in `BLOCK_N1 // MASK_BLOCK_M1` steps, and the unmasked part continues from there in steps of `BLOCK_M1`. Both step counts are exact only if the strip height `BLOCK_N1` is a whole number of query blocks (and the wrapper asserts `N_CTX % 128 == 0`), so the kernel enforces it with `tl.static_assert`; the comment says "otherwise the code wouldn't work". On the diagonal strip it steps by `MASK_BLOCK_M1 = BLOCK_M1 // BLK_SLICE_FACTOR`, a smaller tile. The tutorial gives no reason; the strip's FLOPs are the same either way, so read it as a tuning choice for the masked path (smaller tiles, fewer live registers), not an algorithmic need.
5. **How it avoids atomics.** One program per key block does both jobs: it computes $dK$ and $dV$ for its key block by looping over query blocks, and separately computes $dQ$ for the query block with the same index by looping over key blocks (`_attn_bwd_dq`), recomputing $S$ and $dP$. Every output tile has exactly one writer, so no atomics are needed and the result is deterministic, at the price of the extra recomputation. (Offsets are computed as `(bhid * N_CTX).to(tl.int64)` so that large batch × heads × length don't overflow int32.)

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design outline: an attention kernel strategy for long-context training and serving</summary>

**Prompt.** Your team trains and serves a 30B-parameter GQA model (64 query heads, 8 KV heads, $d = 128$) with 128k-token context, on a mixed fleet of H100s and B200s, and the RL team needs reproducible gradients. Pick the attention kernels, numerics and scheduling, and say how you will know they're right.

- **Requirements.** Training: forward and backward at 8k–128k with causal and document masks; reproducible gradients for RL runs. Serving: prefill (long, compute-bound) and decode (one query per step, memory-bound) with a paged KV cache; latency targets per token.
- **Data.** Sequence-length distribution decides everything: packed documents mean block-sparse masks; most decode batches are short queries against long caches, which needs bottom-right causal alignment and split-KV parallelism.
- **Model.** GQA (group 8) cuts KV-cache and load traffic 8×; the backward must sum dK/dV over the group. Sliding-window layers, if any, make per-row work $O(w)$.
- **Training kernels.** H100: FA3 (warp specialization, ping-pong) in BF16; B200: FA4. Use the deterministic backward mode for RL runs and accept the slowdown (FA4 reports up to 75% of the nondeterministic speed); keep the nondeterministic one for pretraining. Document masks via FlexAttention or the kernel's varlen interface, so hidden tiles are skipped. Context parallelism (ring attention) beyond what one GPU holds.
- **Evaluation.** Correctness: the flash-attn rule (error vs an fp32 reference at most 2× PyTorch's own BF16 error for outputs, 3× for gradients) on every mask type and on $N$ not divisible by the block size; bitwise determinism tests; NaN checks on fully masked rows. Performance: TFLOPs/s by the standard FLOP convention, and end-to-end MFU.
- **Serving.** Prefill with the same kernels; decode with split-KV (flash-decoding style) so a single query still fills the GPU; FP8 KV cache and FP8 attention only with block quantization and Hadamard rotation of Q and K, validated on real activations with outliers, not Gaussian benchmarks.
- **Cost.** At 128k, attention dominates FLOPs: $4N^2 d$ per head grows quadratically while the MLP grows linearly; a 1.3–2× kernel speedup is a direct cost cut. Persistent kernels with LPT ordering for causal tiles are a few percent for free.
- **Risks.** Kernel and hardware churn (three kernel generations in three years; Triton 3.9 removed block pointers); FP8 accuracy on outlier-heavy layers; silent mask-alignment bugs between training and serving; nondeterminism breaking RL reproducibility. Mitigate with a CPU reference implementation and a shared test suite run on every kernel upgrade.

</details>
