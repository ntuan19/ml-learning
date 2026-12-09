# 📝 Hardware exam (HW) · ML systems and hardware (Weeks H1–H8)

> **Hardware track** · 3 hours · closed notes · Part A written (100 points) + Part B coding (100 points) · pass mark **80% on each part** · taken on the Sunday of [Week H8](../../weeks/h8/README.md)

This exam checks that you can reason about ML hardware the way a performance engineer does: with numbers, on paper, before touching a profiler. It covers rooflines and GPU architecture (Week H1), autodiff machinery (H2), strided arrays, CPU and GPU kernels and the caching allocator (H3), CUDA basics (H4), fast matmul and tensor cores (H5), Triton and FlashAttention (H6), systolic arrays, TPUs and Trainium (H7), and multi-chip parallelism and efficient ML (H8). It is meant to be as hard as a final in a top graduate systems course (CMU 10-414/714, Stanford CS149, MIT 6.5940), and fair: every question uses only ideas from the eight weeks' notes and exercises, and every coding problem states its full specification in its docstring.

## Instructions

- **Time.** 3 hours in one sitting, with a timer running. The guide is Part A **95 minutes** and Part B **85 minutes**. You may do the parts in either order and move time between them, but stop at 3:00.
- **Closed notes.** No notes, books, web, course files (other than this file and `exams/hw/exam.py`), your own weekly code, or AI assistants. For Part A you need pen, paper and a basic scientific calculator (no programmable or graphing calculator, no computer). For Part B you need an editor, a terminal and Python; Python's `help()` on library functions is allowed.
- **Constants.** Use these unless a question says otherwise. **H100 SXM:** 989 TFLOP/s dense BF16, 3.35 TB/s HBM3, 80 GB HBM, 132 SMs, 50 MB L2, per SM 64 resident warps, 65,536 32-bit registers (four sub-partitions of 16,384), 228 KB shared memory (at most 227 KB per block, plus 1 KB reserved by CUDA per block), at most 32 resident blocks, 128 FP32 FMA lanes and 128 bytes per clock of shared-memory bandwidth; registers are allocated per warp in units of 256. NVLink 450 GB/s per direction per GPU. **TPU v5e:** 197 TFLOP/s BF16, 819 GB/s. **TPU v1:** a 256 × 256 int8 array at 700 MHz, weights from DDR3 at 34 GB/s. 1 GB = 10⁹ bytes; 1 KB = 1,024 bytes when it describes on-chip memory.
- **Show your work in Part A.** Each question gives its points and a time guide. A bare final number earns at most half the points: the rubric rewards the setup, the derivation and the reasoning, and gives partial credit for each step. Three significant figures are enough.
- **Part B is graded by tests.** Run `python exams/hw/test_exam.py` as often as you like; it prints your weighted score. Don't open `test_exam.py` (it contains reference implementations) or anything under `solutions/`.
- **Passing.** You pass when you score **at least 80/100 on Part A and at least 80/100 on Part B**. The parts are graded separately: a strong Part A doesn't make up for a weak Part B, or the other way round.
- **Grading.** After the timer stops, grade Part A with the rubric in [`solutions/exams/hw/answers.md`](../../solutions/exams/hw/answers.md) (strictly; better, swap with a study partner), and Part B with `python exams/hw/test_exam.py` plus the constraint checks. Then read [After the exam](#after-the-exam-grading-and-the-review-week).

---

## Part A · Written (100 points, 95 minutes)

| Question | Topic | Weeks | Points | Minutes |
|---|---|---|---|---|
| A1 | Rooflines, the critical batch and fusion | H1 | 9 | 9 |
| A2 | Decoding an LLM on one and two chips | H1, H8 | 9 | 9 |
| A3 | Latency hiding, occupancy and waves | H1, H4 | 9 | 9 |
| A4 | Strided views, sectors and banks | H3, H4 | 9 | 8 |
| A5 | Reading a CUDA kernel | H4 | 8 | 7 |
| A6 | Tiling and pipelining a GEMM | H3, H4, H5 | 9 | 9 |
| A7 | Systolic arrays, number formats and the Tensor Engine | H7 | 10 | 10 |
| A8 | FlashAttention accounting | H6 | 9 | 8 |
| A9 | Autodiff machinery | H2 | 8 | 7 |
| A10 | Collectives in the α–β model | H8 | 8 | 7 |
| A11 | A parallelism plan for training | H8 | 8 | 8 |
| A12 | Memory systems, briefly | H3 | 4 | 4 |
| | **Total** | | **100** | **95** |

### A1 · Rooflines, the critical batch and fusion (9 points, 9 min)

An MLP up-projection computes $Y = XW$ with $X \in \mathbb R^{B \times 8192}$, $W \in \mathbb R^{8192 \times 28672}$ and $Y \in \mathbb R^{B \times 28672}$, all in BF16, on one H100.

**(a)** (3 points) Write the FLOPs and the compulsory HBM bytes (read $X$ and $W$ once, write $Y$ once) as functions of $B$, and the arithmetic intensity $I(B)$. Give the ridge point of the H100. Evaluate $I$ at $B = 1$, 64 and 1024, say which roof binds for each, and give the roofline lower bound on the time at $B = 64$.

**(b)** (3 points) Derive the critical batch $B^*$, the smallest integer $B$ at which the matmul is compute-bound, *with* the activation term, as a closed form in the ridge $R$, $d_\text{in}$ and $d_\text{out}$. Evaluate it for the H100 and for a TPU v5e. By how much does the activation term move $B^*$ away from the folk answer $B^* \approx R$?

**(c)** (3 points) After the matmul comes `y = gelu(t * s + c) + r`, where $t$ and $r$ are $8192 \times 8192$ BF16 tensors and $s$, $c$ are length-8192 BF16 vectors broadcast over rows. Run op by op (multiply, add, GELU, residual add), each op reads its inputs from HBM and writes its output to HBM. Count the bytes per element op by op and fused (ignore the vectors), give the fused kernel's time bound and the largest speedup fusion can deliver, and explain in one sentence why no amount of FLOP optimization inside the fused kernel helps.

### A2 · Decoding an LLM on one and two chips (9 points, 9 min)

A dense model with 8.0 × 10⁹ parameters: 32 layers, $d_\text{model} = 4096$, 32 query heads, 8 KV heads (grouped-query attention), head dimension 128, BF16 weights and KV cache. Use the decode model of Week H1: per step, the weights are read once, every sequence reads its whole KV cache once, FLOPs are $2 \times$ params per token (ignore attention FLOPs unless asked), and the step time is the larger of compute and memory time.

**(a)** (2 points) KV-cache bytes per token. How much would multi-head attention (32 KV heads) need? How many sequences of 8,192 tokens fit next to the weights in 80 GB?

**(b)** (4 points) At batch 32 and context 8,192 on one H100, give the step time, the bound, and the aggregate tokens per second. At what batch does the KV traffic equal the weight traffic? Now count attention FLOPs too ($4 \cdot L \cdot \text{context} \cdot n_\text{heads} \cdot d_\text{head}$ per token) and show that the step's arithmetic intensity stays below about 19 FLOP/byte *however large the batch*. What does that mean for long-context decode on any chip in the course?

**(c)** (3 points) You have two H100s. Option 1: two independent replicas (TP = 1), batch 32 each. Option 2: one TP = 2 replica with batch 32, which halves each chip's weights and KV heads and adds two all-reduces per layer of $32 \times 4096$ BF16 activations, each costing $5\ \mu s + 2\frac{p-1}{p}\cdot\frac{\text{bytes}}{450\text{ GB/s}}$ (not overlapped). Compute the step time and total tokens per second of both options. Which would you pick for a chat product with a 10 ms per-token latency target, and which for offline batch scoring?

### A3 · Latency hiding, occupancy and waves (9 points, 9 min)

**(a)** (3 points) Under load, an HBM access takes about 600 ns. Use Little's law to find the bytes that must be in flight on the whole H100, and per SM, to sustain 3.35 TB/s. If each warp has one 16-byte-per-lane load in flight at a time, how many resident warps per SM does that take? And with four independent loads in flight per warp (an unrolled loop)? What does this say about "occupancy is the goal"?

**(b)** (4 points) A kernel uses 256 threads per block, 72 registers per thread and 40 KB of shared memory per block. Find the blocks per SM, the occupancy and the limiting resource, showing each of the four caps. The compiler can cut register use to 66 with `__launch_bounds__`, or to 64 with spills. What occupancy does each give, and why does 66 change nothing? At 64 registers, what is the largest shared-memory allocation per block that keeps the same occupancy?

**(c)** (2 points) A $3072 \times 3072$ GEMM output is tiled with one tile per block and one block per SM at a time. Compute the number of tiles, waves and the wave efficiency for $128 \times 128$ and for $128 \times 256$ tiles. Name one scheduling technique from Week H5 that recovers the lost efficiency without changing the tile, and its cost.

### A4 · Strided views, sectors and banks (9 points, 8 min)

**(a)** (3 points) `x` is a compact float32 array of shape (4, 6, 8) at offset 0. For `y = x.permute(2, 0, 1)[::2, 1:, ::3]`, give the shape, strides (in elements) and offset of `y`, and the storage index of `y[1, 2, 1]`. Check that index against the element of `x` it must be. Is `y` compact?

**(b)** (2 points) Can `y.reshape(4, 6)` be a view of the same storage? Can `y.reshape(12, 2)`? Give the new strides where it can, and state the rule you used.

**(c)** (2 points) A warp's 32 lanes each load from global memory (base 128-byte aligned): (i) the float32 at index $6i$; (ii) a 16-byte `float4` at byte $16i$; (iii) the float32 at index $32i$. Give the number of 32-byte sectors and the efficiency of each.

**(d)** (2 points) Shared memory has 32 four-byte banks. Give the conflict degree when lane $i$ reads (i) word $32i + c$ of `float tile[32][32]` (a column), (ii) the same column of `float tile[32][33]`, (iii) word $6i$. Derive the general rule for stride $s$ in one line.

### A5 · Reading a CUDA kernel (8 points, 7 min)

This code compiles and runs without an error, and it passes a test on $256 \times 256$ matrices most of the time. It has exactly **four bugs** that give wrong results for some inputs or some runs. For each one, give the line(s), the symptom you would see and when, and a one-line fix. (2 points each.)

```
 1  #define T 16
 2  __global__ void matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
 3      __shared__ float As[T][T], Bs[T][T];
 4      int row = blockIdx.x * T + threadIdx.y;
 5      int col = blockIdx.y * T + threadIdx.x;
 6      float acc = 0.f;
 7      for (int t = 0; t < K / T; ++t) {
 8          As[threadIdx.y][threadIdx.x] = A[row * K + t * T + threadIdx.x];
 9          Bs[threadIdx.y][threadIdx.x] = B[(t * T + threadIdx.y) * N + col];
10          __syncthreads();
11          for (int k = 0; k < T; ++k)
12              acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
13      }
14      if (row < M && col < N) C[row * N + col] = acc;
15  }
16  // host: dim3 block(T, T); dim3 grid(cdiv(N, T), cdiv(M, T));
17  //       matmul_tiled<<<grid, block>>>(A, B, C, M, N, K);
18
19  // sum of the 32 floats s[0..31] of one warp, kept in shared memory
20  __device__ float warp_sum(volatile float* s, int lane) {
21      for (int off = 16; off > 0; off >>= 1)
22          if (lane < off) s[lane] += s[lane + off];
23      return s[0];
24  }
```

### A6 · Tiling and pipelining a GEMM (9 points, 9 min)

**(a)** (3 points) A block-tiled FP32 GEMM computes $C = AB$ with $M = N = K = 4096$, one $BM \times BN = 128 \times 128$ output tile per block, stepping through $K$ in slabs of $BK$. How many elements does the whole grid load from global memory, and how many bytes is that compared with the compulsory traffic? Derive the tile's arithmetic intensity and show that it does not depend on $BK$. What, then, does $BK$ trade off?

**(b)** (3 points) Inside the block, each thread computes a $TM \times TN$ register tile and, per $k$ step, loads $TM + TN$ values from shared memory. From the H100's per-SM FMA rate and shared-memory bandwidth, derive the condition on $TM, TN$ that keeps the FMA units fed, and the smallest square tile that meets it. How many FP32 accumulator registers per thread does it need?

**(c)** (3 points) A warp-specialized BF16 GEMM uses $128 \times 256$ tiles with $BK = 64$. A producer issues TMA loads with latency $L = 2.5\,C$, where $C$ is the compute time per $k$-tile, into an $S$-stage ring buffer. Give the steady-state period for $S = 1, \ldots, 5$ and the smallest $S$ that hides the latency, deriving the formula. How much shared memory does one stage take? Does $S = 4$ fit together with a $128 \times 256$ BF16 output staging buffer for the epilogue? If not, what do you do?

### A7 · Systolic arrays, number formats and the Tensor Engine (10 points, 10 min)

**(a)** (3 points) A weight-stationary array with $K = 4$ rows and $N = 3$ columns of PEs computes $Y = XW$ for $M = 5$ rows of $X$, with skewed inputs, so that PE $(k, n)$ holds $X[m, k]$ in cycle $t(m, k, n)$ and cycle 0 is when $X[0,0]$ enters PE $(0,0)$. Derive $t(m, k, n)$. In which cycle does PE $(2, 1)$ multiply $X[3, 2]$? In which cycle does $Y[4, 2]$ leave the array? How many cycles does the tile take, what is its utilization, and how many of the 12 PEs are busy in cycle 6?

**(b)** (3 points) TPU v1 runs a fully connected layer with $K = N = 2048$, int8 weights and batch 64, cut into $256 \times 256$ weight tiles. Use the double-buffered timeline of Week H7: load time per tile $L_w = 256^2/34\text{ GB/s}$, stream time per tile $S = \text{batch}/700\text{ MHz}$, one drain of $(2 \cdot 256 - 2)$ cycles, and total $= L_w + (T-1)\max(L_w, S) + S + D$. Give the time and the utilization. At what batch does streaming hide the weight loads, and where have you seen that number before?

**(c)** (1.5 points) The int8 products are summed in a signed accumulator. Derive the largest $K$ a $b$-bit accumulator can sum without any chance of overflow. How many bits does a $K = 4096$ contraction need? Why did TPU v1's designers not simply use 16-bit accumulators?

**(d)** (1.5 points) A kernel accumulates 4,096 copies of 0.01 in a BF16 running sum, rounding to nearest even after every add. Show that the sum stops growing, and say where and why (BF16 has 8 significant bits; $0.01$ rounds to about $0.01001$). What should it have been, and what does a matrix engine do instead?

**(e)** (1 point) What does Trainium's `nc_matmul(dst, stationary, moving)` compute, and what are its three tile limits (with the reason for the 512)? A decode step multiplies one token's activation $x$ (length 4,096) by a $4096 \times 4096$ BF16 weight matrix. With the Week H7 cost model (an MM of moving free size $f$ costs $\max(f, 64)$ cycles, an LS of stationary free size $f$ costs $\lceil f/4\rceil$ cycles, background LS overlaps the next LS with the current MMs), estimate the cycles with $x$ stationary and with $W$ stationary, and say which you would choose.

### A8 · FlashAttention accounting (9 points, 8 min)

**(a)** (3 points) Using the FlashAttention-2 convention, count the FLOPs of causal attention with batch 4, 32 heads, sequence length 8,192 and head dimension 128: forward, and forward plus backward. A forward kernel takes 3.2 ms on an H100. What throughput and what fraction of peak does it reach?

**(b)** (3 points) Split one query row's scores into two blocks with running states $(m_1, \ell_1, o_1)$ and $(m_2, \ell_2, o_2)$, where $o_i$ is the *unnormalized* output. Derive the merge rule, and its identity element. Then show that storing only $L = m + \log \ell$ per row lets the backward rebuild $P = \exp(S - L)$, and derive $dS = P \circ (dP - D)$ with $D = \operatorname{rowsum}(dO \circ O)$.

**(c)** (2 points) With $128 \times 128$ tiles and square causal attention at $N = 8192$, how many query–key tiles does the forward visit, and how many of them need a mask? For $N_q < N_k$ (a prompt continued after a cached prefix), which key indices may query $i$ attend to under bottom-right alignment?

**(d)** (1 point) An H100 does 989 TFLOP/s of matmul but only 3.9 TFLOP/s of exponentials (the MUFU). Per score element, compare matmul time and exponential time at $d = 128$ and at $d = 64$. What does FlashAttention-3 do about it?

### A9 · Autodiff machinery (8 points, 7 min)

**(a)** (3 points) A function $f = f_4 \circ f_3 \circ f_2 \circ f_1$ maps $\mathbb R^{100} \to \mathbb R^{10} \to \mathbb R^{1000} \to \mathbb R^{10} \to \mathbb R^{50}$. Counting a $p \times q$ by $q \times r$ product as $pqr$ multiply-adds, give the cost of forming the full Jacobian by forward accumulation (start from $J_1$), by reverse accumulation (start from $J_4$), and by the optimal bracketing. Which bracketing is optimal, and why do autodiff frameworks still not use it?

**(b)** (3 points) $x = \texttt{solve}(A, b)$. Derive the VJP: $\bar b$ and $\bar A$ in terms of $\bar x = \partial L/\partial x$, using differentials. Evaluate them for $A = \begin{pmatrix}2 & 1\\0 & 1\end{pmatrix}$, $b = (3, 1)$, $\bar x = (1, 0)$. What does the backward reuse from the forward?

**(c)** (2 points) `y = torch.where(x > 0, torch.sqrt(x), 0.0)` gives `nan` gradients at `x = 0` and for negative `x`, although the forward output is fine. Explain exactly where the `nan` comes from in the VJP, and give the double-`where` fix.

### A10 · Collectives in the α–β model (8 points, 7 min)

**(a)** (3 points) Derive the ring all-reduce time $T_\text{ring}(n, p)$ in the α–β model from its two phases, and argue that its bandwidth term is optimal. Evaluate it for 1 GB on 8 GPUs over NVLink with $\alpha = 5\ \mu s$, and give the bus bandwidth NCCL would report.

**(b)** (3 points) On a cluster with $p = 32$, $\alpha = 10\ \mu s$ and 25 GB/s per link, find the message size below which recursive doubling, $\log_2 p\,(\alpha + n\beta)$, beats the ring. Recursive halving-doubling costs $2\log_2 p\,\alpha + 2\frac{p-1}{p}n\beta$: compare it with both. Why do rings stay common anyway?

**(c)** (2 points) A model produces 200 gradient tensors of 16 KB each per step on that cluster. Compare 200 separate ring all-reduces with one fused all-reduce (ring, then the best algorithm from (b)). What is the speedup, and where does it come from?

### A11 · A parallelism plan for training (8 points, 8 min)

You train a 70B dense transformer (80 layers, $h = 8192$, 64 heads, sequence length 4,096, BF16) on 1,024 H100s: 128 nodes of 8 GPUs, NVLink inside a node, 50 GB/s per GPU between nodes. The global batch is 1,024 sequences. You use TP = 8, PP = 8 and DP = 16, with microbatches of one sequence.

**(a)** (2 points) Tensor parallelism costs four all-reduces of $s \cdot b \cdot h$ BF16 elements per layer per microbatch (two forward, two backward). Compare the communication time per layer inside a node and across nodes with the layer's compute time ($72\,b\,s\,h^2$ FLOPs forward plus backward, split over $t = 8$ GPUs, at peak). What does this say about where TP may go?

**(b)** (2 points) Give the pipeline bubble fraction for this layout with 1F1B, and with two interleaved chunks per GPU. How many microbatches' activations does stage 0 hold under GPipe and under 1F1B?

**(c)** (2 points) Estimate per-GPU memory: parameters, gradients and Adam state at 16 bytes per parameter (and with ZeRO-1 sharding the 12 bytes of FP32 state over DP), plus activations with TP, sequence parallelism and selective recomputation ($34\,s\,b\,h/t$ bytes per layer per microbatch, from Korthikanti et al.). Does it fit in 80 GB?

**(d)** (2 points) Data parallelism all-reduces each GPU's BF16 gradient shard across the 16 DP ranks over the 50 GB/s network. Compute the ring time and compare it with the step's compute time at 50% MFU. Is DP the bottleneck?

### A12 · Memory systems, briefly (4 points, 4 min)

**(a)** (2 points) Training fails with `CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0; 79.1 GiB total; 41.3 GiB allocated; 36.0 GiB reserved but unallocated)`. Explain, with the caching allocator's rules, how 36 GiB can be free and a 2 GiB request still fail. Name two fixes. Why can a block freed on one stream be reused on the same stream with no synchronization, and when do you need `record_stream`?

**(b)** (2 points) Group A has $n = 3$, mean 2 and sum of squared deviations $M_2 = 2$; group B has $n = 1$, mean 6, $M_2 = 0$. Merge them exactly with Chan's formula and give the population variance $M_2/n$. Then explain why `mean(x*x) - mean(x)**2` in float32 can return a *negative* variance for values near $10^4$ with unit spread.

---

## Part B · Coding (100 points, 85 minutes)

Open [`exams/hw/exam.py`](exam.py). It has six stubs, for five problems, that raise `NotImplementedError`. Each docstring is the complete specification: shapes, dtypes, the rules, edge cases and constraints. Everything is a CPU simulation in NumPy; no GPU, CUDA, Triton or NKI is needed. Write your code in that file; private helper functions are fine.

| Problem | Function | Weeks | Points | Minutes (guide) |
|---|---|---|---|---|
| B1 | `view_load_sectors`: the global-memory sectors a warp needs to read a strided view | H3, H4 | 16 | 13 |
| B2 | `lru_tile_misses`: a tiled GEMM's block reads under row-major or grouped launch order and an LRU cache | H1, H5, H6 | 18 | 15 |
| B3 | `split_kv_decode` and `decode_attention_backward`: flash-decoding with the online-softmax merge, and its backward from $L$ alone | H2, H4, H6 | 24 | 22 |
| B4 | `hierarchical_allreduce`: a two-level ring all-reduce simulated message by message, with byte counts and α–β time | H8 | 22 | 20 |
| B5 | `best_decode_plan`: the TP degree and batch that maximize decode throughput under a latency SLO | H1, H8 | 20 | 15 |
| | **Total** | | **100** | **85** |

- **Grade yourself** with `python exams/hw/test_exam.py`. A problem scores its points times the mean, over its test functions, of the share of each function's cases that pass (a parametrized test such as B1's stride sweep counts as one test, with partial credit for its cases), and the script prints the total. `python -m pytest exams/hw -q -k b4` runs one problem's tests.
- **Allowed:** NumPy and the Python standard library, as imported at the top of `exam.py`, and Python's `help()`. **Not allowed:** notes, your weekly code, the web, AI assistants, and opening `test_exam.py` or `solutions/`.
- **Constraints count.** A few docstring constraints can't be measured by a test (for example "simulate the messages, no `np.sum` over the stack" in B4, or "P comes from lse" in B3). When you grade yourself, read your code against them: [the answer key](../../solutions/exams/hw/answers.md#part-b-constraint-checks) lists them, and each broken one costs half that problem's points.
- **Strategy:** read all five docstrings first (5 minutes), and do them in order of confidence. B1, B2 and B5 are mostly careful bookkeeping; B3 and B4 reward getting the algorithm right on paper before you type. Test edge cases (empty chunks, a single rank, a fully masked row) yourself in a scratch cell before you rerun the grader.

---

## After the exam: grading and the review week

1. **Grade.** Part A against the rubric, strictly. Part B with `python exams/hw/test_exam.py`, then the constraint checks. Write both scores in your journal.
2. **Pass (≥ 80 on both parts):** the hardware track is done. Still redo every question where you lost more than a third of its points, without notes, the following evening.
3. **Fail (< 80 on either part):** take a **review week** built from the questions you missed, before you move on. Repeat it until you pass:
   - **List the misses:** every Part A question where you scored under 70% of its points, and every Part B problem under 80%.
   - **Map them to the weeks** with the table below. That gives the notes sections to re-read and the exercises to redo.
   - **Budget the week like any other (about 40 h):** about 50% re-learning (read the sections with a pen and rerun every code block), 30% redoing the listed exercises from blank stubs (`git stash` your old solutions first) and the debug drills, and 20% for that week's ✅ gate questions out loud, a one-page derivation sheet per missed topic (the roofline, Little's law, the sector and bank formulas, the pipeline period, the systolic timing, the α–β costs), and the retake.
   - **Retake at the end of the week, under exam conditions.** Part A: the failed questions with the **retake variants** in [`answers.md`](../../solutions/exams/hw/answers.md#retake-variants) (new numbers; don't read the worked answers first). Part B: save your attempt elsewhere, restore the blank file with `git checkout -- exams/hw/exam.py`, and redo the failed problems from scratch in their time guide.

| Item | Week | Notes sections to re-read | Exercises and drills to redo |
|---|---|---|---|
| A1 | H1 | §1, §2, §3, §4 | Ex 1 `matmul_cost`, Ex 2 `roofline_time`, Ex 4 `critical_batch`, Ex 8 `fused_traffic` |
| A2 | H1, H8 | H1 §5; H8 §8 | H1 Ex 5 `kv_bytes_per_token`, `decode_step`; `debug_decode_planner`; H8 Ex 6 `tp_decode_step` |
| A3 | H1, H4 | H1 §6.1, §6.2, §7; H5 §8 | H1 Ex 3 `bytes_in_flight`, `warps_to_saturate`, Ex 6 `wave_quantization`, Ex 7 `occupancy` |
| A4 | H3, H4 | H3 §3.1–§3.4, §5.2; H4 §2, §3 | H3 Ex 1–3 `strided_offsets`, `index_view`, `view_strides`; `debug_strided_view`; H4 Ex 2 `bank_conflicts` |
| A5 | H4 | §1, §5, §6, §9 | Ex 1 `thread_map`, Ex 4 `warp_reduce_sum`, Ex 6 `tiled_matmul_sim`; `debug_launch_2d`, `debug_warp_sync_reduce` |
| A6 | H3, H4, H5 | H3 §4.2; H4 §6; H5 §1, §2, §7 | H3 `matmul_traffic`; H5 Ex 1 `blocktile_traffic`, `pipeline_schedule`, `steady_state_period`; `debug_ktail` |
| A7 | H7 | §2, §4, §5, §6, §7, §8 | Ex 1–4 `skew`, `ws_systolic_matmul`, `os_systolic_matmul`, `mxu_layer_time`; Ex 6 `max_safe_k`; Ex 10 `tensor_engine_cycles`; `debug_systolic_shift`, `debug_bf16_accum` |
| A8 | H6 | §1, §3, §4, §5 | Ex 1 `attention_flops`, `causal_tile_costs`, `flash_forward`, `flash_backward`; `debug_lse_backward` |
| A9 | H2 | §4, §7.1, §10 | Ex 3 `jacobian_accumulation_cost`, Ex 7 `solve_vjp`; `debug_pairwise_nan` |
| A10 | H8 | §2, §3 | Ex 1 `allreduce_time`, `hierarchical_allreduce_time`, `fusion_buckets`, `ring_allreduce_sim` |
| A11 | H8 | §4–§7 | `activation_memory_per_layer`, `pipeline_schedule`, `simulate_pipeline`; the system-design answer |
| A12 | H3 | §4.4, §6 | `merge_moments`, `blocked_mean_var`, `CachingAllocator` |
| B1 | H3, H4 | H3 §3, §5.2; H4 §2 | H3 `strided_offsets`, `warp_transactions`; H5 `warp_sectors` |
| B2 | H1, H5, H6 | H1 §8; H5 §1, §8; H6 §2 | H6 `grouped_pid_to_tile`, `blocks_loaded`; H5 `debug_raster` |
| B3 | H2, H4, H6 | H4 §7; H6 §3, §4 | H4 `softmax_merge`; H6 `flash_forward`, `flash_backward`; H2 `fast_gradcheck` |
| B4 | H8 | §2, §3 | `ring_allreduce_sim`, `hierarchical_allreduce_time` |
| B5 | H1, H8 | H1 §5; H8 §8 | H1 `decode_step`; H8 `tp_decode_step`; H1 `debug_decode_planner` |
