# Week H4 lecture notes: CUDA basics

> Companion to [README.md](README.md). Every number below was checked by running the code blocks, which are self-contained NumPy, so paste them into a REPL and change the inputs. Exercise numbers refer to `exercises.py`.

## 0. Learning objectives

By the end of the week you can:

1. Write the index math for any 1-D or 2-D launch, with guards and `cdiv`. You can predict which elements each warp touches and how many 32-byte sectors it fetches.
2. Predict the bank-conflict degree of any shared-memory access pattern, and fix a conflict by padding.
3. Explain the reduction ladder from interleaved addressing to warp shuffles, counting idle warps, divergence and conflicts at each step.
4. Implement and debug the four basic kernels (vector add, naive matmul, tiled matmul, two-pass reduction) and measure them against PyTorch on the same GPU.
5. Derive the online-softmax merge rule, and explain why warp-synchronous code broke on Volta.

## 1. Launch geometry: grids, blocks, threads and warps

**Intuition.** Think of a stadium card stunt. Every spectator gets the same instruction sheet: "find your section, row and seat, and hold up the card at that position." Nobody receives a personal order. Each person computes their own job from their coordinates. A CUDA kernel works the same way. You write one function, launch it on thousands of threads, and each thread works out which data it owns from its coordinates.

**Definition.** `kernel<<<grid, block>>>(args)` starts `grid.x * grid.y * grid.z` blocks of `block.x * block.y * block.z` threads, up to 1024 threads per block. Inside the kernel, `blockIdx`, `threadIdx`, `blockDim` and `gridDim` give a thread its coordinates. For a row-major `(rows, cols)` matrix, the standard mapping is

$$\text{col} = \text{blockIdx.x}\cdot\text{blockDim.x} + \text{threadIdx.x},\qquad \text{row} = \text{blockIdx.y}\cdot\text{blockDim.y} + \text{threadIdx.y},$$

with $\text{grid} = (\lceil \text{cols}/b_x\rceil, \lceil \text{rows}/b_y\rceil)$. Compute the ceiling in integer arithmetic, as $\lfloor(a + b - 1)/b\rfloor$, which is `cdiv`. Edge blocks hang over the matrix, so every kernel guards its accesses with `if (row < rows && col < cols)`.

Threads are not independent workers in hardware. The SM groups them into **warps** of 32 that issue one instruction together. Inside a block the threads are numbered with x fastest, $\text{tid} = t_x + b_x(t_y + b_y t_z)$, and warp $w$ holds tids $32w$ to $32w + 31$. That is why x should map to the column: in a block with `blockDim.x = 32`, one warp is one row segment of 32 consecutive columns, which is 128 contiguous bytes.

```
grid (gx=3, gy=2) of blocks; block (bx=32, by=8): warp w of a block = threadIdx.y == w
          col 0 ........ 31 | 32 ........ 63 | 64 ........ 95
row  0-7   block (0,0)      | block (1,0)    | block (2,0)       <- 8 warps each
row 8-15   block (0,1)      | block (1,1)    | block (2,1)
```

**Worked example.** A (100, 300) matrix with 16 × 16 blocks needs grid (19, 7). That is 133 blocks × 256 threads = 34,048 threads for 30,000 elements, so 4,048 threads (11.9%) fail the guard and do nothing. With 32 × 8 blocks you get grid (10, 13), 33,280 threads and 3,280 idle. With 16 × 16 blocks a warp covers two rows of 16 columns, which still makes two full 64-byte segments.

```python
import numpy as np
cdiv = lambda a, b: (a + b - 1) // b
rows, cols = 100, 300
for bx, by in [(16, 16), (32, 8)]:
    gx, gy = cdiv(cols, bx), cdiv(rows, by)
    idle = gx * gy * bx * by - rows * cols
    print((bx, by), (gx, gy), idle)
assert (cdiv(300, 16), cdiv(100, 16)) == (19, 7) and 19 * 7 * 256 - 30000 == 4048
assert (cdiv(300, 32), cdiv(100, 8)) == (10, 13) and 130 * 256 - 30000 == 3280
assert cdiv(10**17 + 1, 1) == 10**17 + 1 and int(np.ceil((10**17 + 1) / 1)) != 10**17 + 1  # floats lie
```

Exercise 1 (`thread_map`) builds the full table of who owns what. Debug drill D1 is the classic launch bug: the grid is computed with x and y swapped while the kernel maps x to columns. Square inputs come out right, and non-square ones silently leave a band of zeros.

## 2. Global memory: coalescing in 32-byte sectors

**Intuition.** DRAM delivers data in crates, never in single items. If 32 people each order one item and all the items sit in the same 4 crates, the van makes one trip with 4 crates. If every item is in a different crate, the van hauls 32 crates and throws most of each away.

**Definition.** The memory system serves a warp's load in aligned 32-byte **sectors**. The CUDA Programming Guide (§2.3.4.1) calls them 32-byte memory transactions, and Nsight Compute counts them as sectors. The cost of an access is the number of distinct sectors the active lanes touch. The efficiency is the useful bytes divided by 32 times the number of sectors.

**Derivation: sectors for a strided access.** Let lane $i$ read the 4-byte word at index $s i$, so byte address $4si$ and sector $\lfloor 4si/32\rfloor = \lfloor si/8\rfloor$. For $1 \le s \le 8$ the values $\lfloor si/8\rfloor$, $i = 0..31$, step by at most 1, so every integer from 0 to $\lfloor 31s/8\rfloor$ appears. Since $31s/8 = 4s - s/8$ with $0 < s/8 \le 1$, the floor is $4s - 1$, and the count is $4s$. For $s \ge 8$ every lane has its own sector, so the count is 32. Therefore

$$\text{sectors}(s) = \min(4s, 32),\qquad \text{efficiency}(s) = \frac{128}{32\min(4s, 32)} = \frac{1}{\min(s, 8)}.$$

A stride of 2 wastes half the bandwidth, and a stride of 8 or more wastes 87.5%, the guide's worst case of 12.5%.

```python
import numpy as np
def sectors(word_index):                       # one warp, 4-byte words, aligned base
    return len(np.unique(word_index * 4 // 32))
for s in [1, 2, 3, 4, 7, 8, 33]:
    assert sectors(np.arange(32) * s) == min(4 * s, 32)
assert 128 / (32 * sectors(np.arange(32) * 8)) == 0.125
```

**Worked example: transpose.** In a naive transpose `Y[c, r] = X[r, c]`, each warp reads a row segment (coalesced: 4 sectors) and writes a column segment (32 sectors). For a 64 × 64 float32 matrix with 32 × 32 blocks there are 128 warps, so the loads cost 512 sectors and the stores 4,096. Exercise 7 counts these, and the fix in §3 brings the stores down to 512 too.

## 3. Shared memory and bank conflicts

**Intuition.** Shared memory is a supermarket with 32 checkout lanes. Each lane serves one item per cycle. Shoppers who want the same item are served together (a broadcast). Two shoppers who want different items in the same lane have to queue.

**Definition.** Shared memory is split into 32 banks of 4-byte words, and word $w$ lives in bank $w \bmod 32$. A warp's access takes as many cycles ("wavefronts") as the largest number of **distinct** words any single bank must serve. That number is the conflict degree: 1 means conflict-free, and 32 means fully serialized (CUDA guide §2.3.4.2). Jia et al. measured the cost on a V100: 19 cycles with no conflict, rising with every extra lane that hits one bank (Figure 3.9 of the [paper guide](../../papers/volta-microbench.md)).

**Derivation: stride $s$ gives degree $\gcd(s, 32)$.** Lane $i$ hits bank $si \bmod 32$. Two lanes $i \ne i'$ collide when $s(i - i') \equiv 0 \pmod{32}$. Writing $g = \gcd(s, 32)$, that happens exactly when $i - i' \equiv 0 \pmod{32/g}$. So the 32 lanes fall into $32/g$ banks with $g$ distinct words each, and the degree is $g$. Stride 1 gives 1, stride 2 gives 2, stride 32 gives 32, and odd strides such as 3 or 33 give 1.

**Padding.** To read column $c$ of `__shared__ float tile[32][32]`, lane $i$ reads word $32i + c$, so all 32 lanes hit bank $c$: degree 32. Declare `tile[32][33]` instead. Then lane $i$ reads word $33i + c$, in bank $(i + c) \bmod 32$, and those are 32 different banks. Padding costs 32 words and turns a 32-way conflict into none. It only works when a warp is one tile row. With a 16-wide tile and one element per thread, a warp spans two rows $t_y$ and $t_y + 1$. With pad 1 it reads words $17t_x + t_y$ and $17t_x + t_y + 1$. Lane $t_x = 15$ of the second row reads word $256 + t_y$, which is in the same bank as lane 0 of the first row: a 2-way conflict that padding alone doesn't remove.

```python
import numpy as np
def degree(words):                      # distinct words per bank, max over banks
    w = np.unique(words)
    return np.bincount(w % 32, minlength=32).max()
assert [degree(np.arange(32) * s) for s in (1, 2, 4, 32, 3, 33)] == [1, 2, 4, 32, 1, 1]
assert degree(np.full(32, 5)) == 1                                   # broadcast
assert degree(np.arange(32) * 32 + 7) == 32 and degree(np.arange(32) * 33 + 7) == 1
tx, ty = np.arange(16), 3
assert degree(np.concatenate([17 * tx + ty, 17 * tx + ty + 1])) == 2  # 16-wide tile, pad 1
```

With shared memory, the transpose becomes: load a tile with coalesced reads, `__syncthreads()`, then write it out with coalesced writes after swapping the block indices, reading the tile transposed. Exercise 7 reports 512 load and 512 store sectors for 64 × 64, and a load conflict of 32 without padding and 1 with it.

## 4. Divergence and the reduction ladder

**Intuition.** A tour guide with one megaphone leads 32 visitors. If half want the paintings and half the sculptures, the guide walks to the paintings first while the sculpture fans wait, then the other way round. The tour takes as long as both visits combined.

**Definition.** A warp issues one instruction for all its lanes. When lanes disagree on a branch, the warp runs each taken path in turn and masks off the lanes that didn't take it. A branch costs nothing extra when whole warps agree (for example, branching on `threadIdx.x / 32`). It costs both paths when lanes inside a warp disagree. Exercise 3's `warp_divergence` counts the warps that do work and the warps that diverge.

**The ladder.** A tree reduction over $B$ values does exactly $B - 1$ additions, because each addition removes one value, in $\log_2 B$ steps. The three classic schedules (Harris; cuda-samples reduce0, reduce1 and reduce2) do the same additions and differ only in **which threads** do them and **which words** they touch:

| Scheme | Active at step $s$ | Address | Active warp-steps ($B = 256$) | Divergent | Conflict degree per step |
|---|---|---|---|---|---|
| interleaved (reduce0) | `tid % (2s) == 0` | `tid` | 47 | 47 | 1 at every step |
| strided index (reduce1) | `2*s*tid < B` | `2*s*tid` | 12 | 5 | 2, 4, 8, 8, 8, 4, 2, 1 |
| sequential (reduce2) | `tid < s`, $s = B/2 \ldots 1$ | `tid` | 12 | 5 | 1 at every step |

Interleaved addressing keeps all 8 warps busy for five steps while most of their lanes idle. Strided indexing packs the work into the low warps but makes stride-$2s$ accesses, so its conflict-weighted cost is $4\cdot2 + 2\cdot4 + 8 + 8 + 8 + 4 + 2 + 1 = 47$ wavefronts, exactly the warp-step count of the scheme it replaced. Sequential addressing fixes both problems. On Harris's G80, these three kernels took 8.054, 3.456 and 1.722 ms for 4M integers.

```python
import numpy as np
B, tid = 256, np.arange(256)
def warps(active):  # (active warps, divergent warps)
    a = active.reshape(-1, 32)
    return a.any(1).sum(), (a.any(1) & ~a.all(1)).sum()
inter = [warps(tid % (2 * s) == 0) for s in 2 ** np.arange(8)]
seq = [warps(tid < s) for s in 2 ** np.arange(8)[::-1]]
assert sum(a for a, _ in inter) == 47 and sum(d for _, d in inter) == 47
assert sum(a for a, _ in seq) == 12 and sum(d for _, d in seq) == 5
assert sum(int((tid % (2 * s) == 0).sum()) for s in 2 ** np.arange(8)) == B - 1
```

The rest of the ladder is about doing more useful work per thread. **reduce3** adds two inputs during the load, so it needs half the blocks and no thread sits idle in the first step. **reduce4** stops the shared-memory tree at 64 partial sums and finishes with warp shuffles (§5). **reduce6** applies Brent's theorem: each thread first sums many elements sequentially in a grid-stride loop, and only then does a tree. The work stays $O(n)$, and the tree's $O(\log B)$ depth is paid once per thread, not once per pair of elements. Harris's kernel 7 (the same idea, fully unrolled) reaches 73 GB/s of the G80's 86.4 GB/s peak on 32M elements. Exercise 5 simulates reduce4 bit for bit, including how many launches a large input needs: $10^6$ floats with 256-thread blocks take 3 launches (1,954, then 4, then 1 partial sums).

## 5. Warp shuffles and independent thread scheduling

**Intuition.** Shuffles are notes passed along a row of desks. Every student hands their note to the student $\delta$ seats to the left, all at the same time, without anyone getting up to use the shared whiteboard (shared memory).

**Definition.** `__shfl_down_sync(mask, v, delta, width)` returns, in lane $i$, the value of `v` held by lane $i + \delta$ of the same `width`-lane segment. There is no wrap-around: "the upper delta lanes will effectively remain unchanged" (CUDA guide §5.4.6.5). `__shfl_xor_sync(mask, v, m)` returns lane $i \oplus m$'s value. The `mask` names the lanes that take part, and all of them must execute the call.

**Tree sum.** After `v += shfl_down(v, o)` for $o = 16, 8, 4, 2, 1$, lane 0 holds the sum. At offset $o$ lane $i < o$ adds lane $i + o$, so after the step with offset $o$, lane $i$ holds the sum of lanes $i, i + o, i + 2o, \ldots$ over a span of $32$. The upper lanes hold junk that is never read. **Butterfly.** With `shfl_xor` and masks $16, \ldots, 1$, every lane ends with the full sum. All lanes are *bitwise* identical: lane $i$ computes $a + b$ and lane $i \oplus m$ computes $b + a$, and IEEE addition is commutative.

**Order changes the answer.** Floating-point addition is not associative, so a reduction's result depends on its tree. For the float32 input $[10^8, 1, -10^8, 1]$:

```python
import numpy as np
f = np.float32
x = np.array([1e8, 1, -1e8, 1], f)
seq = f(f(f(x[0] + x[1]) + x[2]) + x[3])           # left to right
pair = f(f(x[0] + x[1]) + f(x[2] + x[3]))          # (a+b) + (c+d)
lane = np.zeros(32, f); lane[:4] = x               # 32 lanes, shfl_down tree
for o in (16, 8, 4, 2, 1):
    lane[:o] = lane[:o] + lane[o:2 * o]
assert (seq, pair, lane[0]) == (1.0, 0.0, 2.0)     # the exact sum is 2
```

The shuffle tree pairs $10^8$ with $-10^8$ (offset 2) and happens to be exact here. Exercise 5's tests require your simulation to match the kernel's order bit for bit, and Exercise 4's require the same of `warp_reduce_sum`.

**Independent thread scheduling.** Before Volta (compute capability 7.0), the 32 lanes of a warp shared one program counter, so code could assume they ran in lockstep. The old reduction tails did `sdata[tid] += sdata[tid + 16]; sdata[tid] += sdata[tid + 8]; ...` with no barrier and a `volatile` pointer. Since Volta every thread has its own program counter and the scheduler may interleave the lanes of a warp in any order. The guide says it directly: warp-synchronous code "such as synchronization-free intra-warp reductions" should be revisited and synchronized with `__syncwarp()` (§3.2.2.1.1). The safe pattern separates every read from the write that depends on it:

```cuda
v = sdata[tid] + sdata[tid + 16];  __syncwarp();  sdata[tid] = v;  __syncwarp();
```

The better fix is to keep the values in registers and use shuffles, which synchronize the named lanes themselves. That is what reduce4 does. Debug drill D2 runs the old tail on a scheduler that runs the lanes one after another. Lane order gives about 7 of 64 partial sums, and reverse order gives a number millions of times too large.

## 6. Tiled matrix multiplication

**Intuition.** A study group shares one photocopy of each chapter instead of each student walking to the library for every page. The tiled kernel makes one trip per tile and lets every thread in the block read the copy.

**Naive kernel.** Thread $(\text{row}, \text{col})$ computes $C_{rc} = \sum_k A_{rk}B_{kc}$. It issues $2K$ loads for $2K$ FLOPs, so across the matrix there are $2MNK$ load requests. That is an arithmetic intensity of $2K/(4 \cdot 2K) = 0.25$ FLOP per byte requested. Within a warp of 32 consecutive columns, the $A_{rk}$ load is one word broadcast to all lanes and the $B_{kc}$ loads are 128 contiguous bytes, so the naive kernel is at least coalesced. Mapping x to rows instead would make the $A$ loads strided by $K$, one sector per lane.

**Tiled kernel (PMPP ch. 5).** A block of $T \times T$ threads owns a $T \times T$ tile of $C$. For each phase it loads a $T \times T$ tile of $A$ and one of $B$ into shared memory, one element per thread, then each thread does $T$ multiply-adds from shared memory. Each phase issues $2$ loads per thread for $2T$ FLOPs, so the total load count falls by a factor of $T$:

$$\text{loads}_{\text{tiled}} = \frac{2MNK}{T},\qquad I_{\text{tiled}} = \frac{2T}{4 \cdot 2} = \frac{T}{4}\ \text{FLOP/byte}.$$

For $T = 32$ that is 8 FLOP per byte. For a 2048³ product, the requests fall from $2 \cdot 2048^3 \cdot 4$ B = 68.7 GB to 2.1 GB, for 17.2 GFLOP of work. That is still below a T4's ridge point: about 7.2 TFLOP/s measured fp32 (cuBLAS, Jia et al. 2019, Table 4.3) over 220 GiB/s is about 30 FLOP/byte. So one output per thread stays bound by load traffic, and register tiling (Week H5) is what raises the intensity further. On an A6000, Boehm measured the coalesced naive kernel at 1,986.5 GFLOP/s and the 32 × 32 shared-memory version at 2,980.3, which is 1.50× and 12.8% of cuBLAS. The build's 1.30× target comes from this.

**Two barriers per phase.** The first `__syncthreads()` (after the loads) prevents a **read-after-write** race: no thread may read `As[ty][k]` before the thread that loads it has done so. The second (after the multiply loop) prevents a **write-after-read** race: no thread may overwrite the tile for phase $p + 1$ while a slower thread still reads phase $p$. Drop the second barrier and the kernel usually still passes small tests, which is what makes the bug dangerous.

**Guards.** When $M$, $N$ or $K$ isn't a multiple of $T$, threads load 0.0 outside the matrix. A zero contributes nothing to the dot product, so the inner loop needs no guard of its own, and only the final store checks `row < M && col < N`.

**Same arithmetic, different traffic.** Every thread still adds its $K$ products in the order $k = 0, \ldots, K - 1$. So the tiled result is bit-for-bit identical for every tile size, and identical to a plain sequential loop. Exercise 6 tests exactly that. (On the GPU, nvcc fuses `acc += a * b` into one FFMA by default, which rounds once instead of twice. GPU and CPU results therefore differ in the last bits, but the GPU result is still independent of $T$.)

```python
import numpy as np
r = np.random.default_rng(0)
A, B = r.normal(size=(5, 7)).astype(np.float32), r.normal(size=(7, 3)).astype(np.float32)
def tiled(A, B, T):
    M, K = A.shape; N = B.shape[1]; P = -(-K // T)
    Ap = np.zeros((M, P * T), np.float32); Ap[:, :K] = A      # guarded loads: 0 outside
    Bp = np.zeros((P * T, N), np.float32); Bp[:K] = B
    acc = np.zeros((M, N), np.float32)
    for k in range(P * T):                                    # phases, then k inside the tile
        acc = acc + Ap[:, k:k + 1] * Bp[k:k + 1, :]
    return acc
assert all(np.array_equal(tiled(A, B, 1), tiled(A, B, T)) for T in (2, 3, 4, 8))
assert np.allclose(tiled(A, B, 4), A.astype(np.float64) @ B, atol=1e-5)
assert 2 * 2048**3 * 4 / 1e9 > 68.7 and 2 * 2048**3 * 4 / 32 / 1e9 < 2.2
```

## 7. Derivation: the online softmax

**Intuition.** You tally a pile of coins in several currencies by keeping a running total in your best currency so far. When a stronger currency shows up, you convert the whole total at the new exchange rate and carry on. You never need to go back over the pile.

**State.** Summarize a set $S$ of logits by $(m_S, d_S)$ with $m_S = \max_{j\in S} x_j$ and $d_S = \sum_{j\in S} e^{x_j - m_S}$. The softmax of element $j$ is $e^{x_j - m}/d$, and subtracting $m$ keeps every exponent $\le 0$, so nothing overflows even for logits of $\pm1000$.

**Merge rule.** For disjoint $S_1, S_2$, let $m = \max(m_1, m_2)$. Then

$$d_{S_1\cup S_2} = \sum_{j\in S_1} e^{x_j - m} + \sum_{j\in S_2} e^{x_j - m} = e^{m_1 - m}\sum_{j\in S_1} e^{x_j - m_1} + e^{m_2 - m}\sum_{j\in S_2} e^{x_j - m_2} = d_1 e^{m_1 - m} + d_2 e^{m_2 - m}.$$

That is the whole algorithm (Milakov and Gimelshein 2018). Folding in one element is a merge with the state $(x_j, 1)$.

**Properties the kernel relies on.**

- *Associative and commutative:* both sides equal the state of $S_1 \cup S_2 \cup S_3$, which doesn't depend on grouping. So threads may merge in any tree, and a block-stride loop, a warp shuffle tree and a shared-memory tree all give the same answer up to rounding.
- *Identity:* the empty set's state is $(-\infty, 0)$, since $\max(\varnothing) = -\infty$ and an empty sum is 0. Merging it with $(m_1, d_1)$ gives $m = m_1$ and $d = d_1 e^0 + 0 \cdot e^{-\infty} = d_1$. Threads that own no element (row length < block size) start empty and drop out of the merge.
- *The one trap:* merging two empty states computes $e^{-\infty - (-\infty)} = e^{\text{NaN}}$. Special-case it and return $(-\infty, 0)$. Initializing a thread with $m = 0$ instead of $-\infty$ is also wrong: for a row of logits near $-1000$, every $e^{x - 0}$ underflows to 0 and the row becomes $0/0$.

**Worked example.** $x = (2, 1, 3)$. Fold in 2: $(2, 1)$. Fold in 1: $(2, 1 + e^{-1}) = (2, 1.3679)$. Fold in 3: $m = 3$, $d = 1.3679\,e^{-1} + 1 = 1.5032$. Directly, $e^{-1} + e^{-2} + e^{0} = 1.5032$. ✓

```python
import numpy as np
def merge(m1, d1, m2, d2):
    m = max(m1, m2)
    return (m, 0.0) if m == -np.inf else (m, d1 * np.exp(m1 - m) + d2 * np.exp(m2 - m))
s = (-np.inf, 0.0)
for x in (2.0, 1.0, 3.0):
    s = merge(*s, x, 1.0)
assert s[0] == 3 and np.isclose(s[1], np.exp(-1) + np.exp(-2) + 1) and np.isclose(s[1], 1.5032, atol=1e-4)
assert merge(1.5, 2.25, -np.inf, 0.0) == (1.5, 2.25) and merge(-np.inf, 0.0, -np.inf, 0.0) == (-np.inf, 0.0)
```

The kernel (Exercises 9 and 10) reads each row twice. The first pass builds the statistics with block-stride loads, a shuffle merge inside each warp and a shared-memory merge across warps. The second pass writes $e^{x_j - m}/d$. The textbook "safe softmax" reads the row three times: once for the max, once for the sum and once to write. FlashAttention (Week H6) applies the same merge to blocks of attention scores, carrying the output vector along with $(m, d)$.

## 8. One level down: register banks (Exercise 8)

The source operands of an instruction come from the register file, which is banked too. Jia et al. (2018, §3.5) measured that Volta has 2 banks of 64 bits, so register $R_n$ is in bank $n \bmod 2$ and each bank delivers two registers per cycle. Pascal and Maxwell have 4 banks of 32 bits, one register per cycle each. An `FFMA` with three sources therefore stalls on Volta only when all three are in one bank, while on Pascal any two in one bank stall. A `.reuse` flag keeps an operand in a small per-slot cache, so the next instruction reading the same register in the same slot skips the bank.

Exercise 8 turns this into a cost model and runs it on the paper's Table 1.1. NVCC's 64-instruction inner loop of an 8 × 8 register tile loses 8 cycles to conflicts (32 if you delete its reuse flags), and the authors' renamed version loses none. That rename took a real kernel from 132.05 to 152.43 GFLOP/s per SM (+15.4%). You will rarely patch SASS, but this is the level where "a kernel 15% slower than cuBLAS" lives. To see your own kernel's SASS, run `cuobjdump -sass` on the compiled extension.

## 9. Common mistakes, and how to spot them

- **x and y swapped in the launch (D1).** Square tests pass, and non-square inputs leave a band of untouched output. Always test a non-square shape such as (100, 300) and its transpose.
- **Missing guard.** On the GPU you get silent out-of-range writes into a neighbouring allocation, or an illegal-address error several launches later. Run with `CUDA_LAUNCH_BLOCKING=1` and `compute-sanitizer` to find the real launch.
- **Missing second `__syncthreads()` in the tiled loop.** The results are right on small or lucky runs and wrong under load. Make it a habit to put a barrier after every phase that reads a tile.
- **`__syncthreads()` inside a branch that not all threads take.** This is undefined behaviour and in practice a hang. Hoist the barrier out of the `if`.
- **Warp-synchronous code (D2).** Any code that assumes lanes run in lockstep, with no `__syncwarp()` or shuffle. It worked on Pascal, but on Volta and later it races.
- **Column access to an unpadded tile.** This is a 32-way bank conflict: Nsight Compute shows shared-memory "wavefronts" far above "requests". Pad the tile to 33 words per row.
- **32-bit index overflow.** `row * cols` with `int` operands overflows past $2^{31}$ elements (a 46,341 × 46,341 matrix). Cast to `size_t` before multiplying, as the build's kernels do.
- **Timing without synchronizing.** A launch returns immediately, so timing it with `time.time()` measures the launch, not the kernel. Use CUDA events or `torch.cuda.synchronize()`, warm up first, and report the median (`evaluate.py` does all three).
- **Comparing floats bit for bit with a CPU result.** The order of additions and FMA contraction differ. Compare with a tolerance unless you control the order, as the CPU simulations in this week's exercises do.

## 10. How this is used in practice in 2026

Few people write a raw matmul for production. cuBLAS, CUTLASS and the kernels PyTorch generates through `torch.compile` and Triton cover the dense math. What engineers do write are the **memory-bound glue kernels**: fused elementwise operations, reductions, softmax, normalization and sampling. Those are this week's patterns: coalesced, grid-stride, shuffle-reduced and guarded. Three things have changed recently:

- **Tiles as a programming model.** CUDA Toolkit 13.5 is current. The Programming Guide now has a chapter on CUDA Tile (§2.4), in which a kernel is written over whole tiles and the compiler maps them to threads, the tensor memory accelerator and tensor cores. CUDA Tile C++ ships from Toolkit 13.3, alongside the `cuda.tile` Python package. The SIMT model you learned this week is still the layer underneath, and it is how you debug what a tile compiler emits.
- **LLM-written kernels.** KernelBench-style studies from late 2026 agree that correctness, not speed, is the hard part. Tsou and Wu (arXiv 2611.12079) find that a local 7B model's *correct* kernels average only 0.97–0.99× of PyTorch eager, and that best-of-n sampling under a real execution oracle lifted their agent from 3% to 33% correct (n = 1 to 8). That is why this week's tests check odd shapes, guards and bit-exact orders before they check anything else.
- **Microbenchmarking keeps paying.** New dissections measure divergence from Pascal to Blackwell (Dale, arXiv 2607.23402) and the load/store unit's bank-conflict timing, which turns out to be a side channel under MPS (Han and Talbot, arXiv 2611.23022). Jia et al.'s method from this week's paper still finds things NVIDIA doesn't document.

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **Index math for a 2-D launch, and why x maps to the column.** `col = blockIdx.x*blockDim.x + threadIdx.x`, `row = blockIdx.y*blockDim.y + threadIdx.y`, grid `(cdiv(cols, bx), cdiv(rows, by))`, and the guard `row < rows && col < cols`. Threads are linearized with x fastest and grouped into warps of 32 consecutive tids. Mapping x to the column makes a warp read 32 consecutive words (4 sectors), while mapping it to the row makes each lane read a different row (32 sectors, 12.5% efficiency).
2. **Why a column read of `tile[32][32]` is 32-way, and what padding does.** Lane $i$ reads word $32i + c$, so every lane is in bank $c$, and 32 distinct words are served one per cycle. With `[32][33]` the word is $33i + c$, in bank $(i + c) \bmod 32$: all different, degree 1. With a 16-wide tile a warp spans two rows, and pad 1 leaves a 2-way conflict (§3).
3. **reduce0, reduce1 and reduce2 at $B = 256$.** All do 255 additions in 8 steps. reduce0 keeps all 8 warps busy in 5 steps: 47 warp-steps, all divergent, conflict-free, and it uses a slow modulo. reduce1 needs 12 warp-steps (5 divergent) but has conflicts of 2, 4, 8, 8, 8, 4, 2 and 1, for 47 wavefronts. reduce2 needs 12 warp-steps with no conflicts.
4. **What `__shfl_down_sync(0xffffffff, v, 16)` returns in lane 20, and the steps for a 32-lane sum.** Lane 20 + 16 = 36 is outside the warp, so lane 20 keeps its own `v` (no wrap-around). A 32-lane sum takes 5 shuffle steps (offsets 16, 8, 4, 2, 1), and lane 0 holds the result.
5. **The two barriers in the tiled matmul, and its intensity.** The barrier after the loads prevents read-after-write (reading a tile before it is loaded). The barrier after the multiply loop prevents write-after-read (overwriting a tile someone still reads). Intensity over global loads is $T/4$ FLOP per byte (8 for $T = 32$) against $0.25$ for the naive kernel.
6. **The online-softmax merge and its identity.** $m = \max(m_1, m_2)$ and $d = d_1e^{m_1 - m} + d_2e^{m_2 - m}$, derived by rescaling each partial sum to the common max (§7). The empty state $(-\infty, 0)$ is the identity because $e^{0} = 1$ keeps $d_1$, and $0 \cdot e^{-\infty} = 0$ adds nothing. Merging two empty states needs a special case to avoid $-\infty - (-\infty)$.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (NVIDIA/cuda-samples <code>cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu</code> at <code>0ec046d</code>)</summary>

1. **reduce0 (lines 104–131) and reduce1 (lines 136–164) do the same additions. Why is reduce1 faster, and why is it still slow?** reduce0 picks active threads with `tid % (2 * s) == 0`. The modulo is slow, and the active threads are spread across every warp, so all 8 warps of a 256-thread block issue the add for 5 steps, each mostly idle and divergent (47 warp-steps). reduce1 uses `index = 2 * s * tid`, which packs the active threads into the lowest warps (12 warp-steps). But consecutive lanes now touch words $2s$ apart, which gives 2- to 8-way bank conflicts. Harris measured 8.054 ms against 3.456 ms on 4M integers.
2. **What does reduce3 (lines 201–232) change, and why does it help?** Each block reads `2 * blockDim.x` inputs and adds two of them during the load (`mySum = g_idata[i]`, then `+= g_idata[i + blockDim.x]` behind a bounds check). That halves the number of blocks, and no thread is idle in the first step. In reduce2, half the threads did nothing after their load. Harris: 1.722 ms down to 0.965 ms.
3. **Why does reduce4's loop (lines 248–291) stop at `s > 32`, and why is there no barrier in the final warp?** The barrier loop handles every step that spans more than one warp. When 64 partial sums remain, warp 0 adds `sdata[tid + 32]` (only if `blockSize >= 64`, since smaller blocks have no second warp) and finishes in registers with `tile32.shfl_down`. A shuffle exchanges registers among the named lanes and synchronizes them itself, so there's no shared-memory race to guard. Older samples finished with an unrolled `volatile` shared-memory tail and no synchronization, which Volta's independent thread scheduling broke. That is debug drill D2.
4. **What do reduce6's grid-stride loop and `nIsPow2` (lines 369–445) buy?** Each thread first sums many elements sequentially, with `i += gridSize` and `gridSize = 2 * blockSize * gridDim.x` when `nIsPow2`. So the grid can be sized to the GPU, not to $n$, and the tree's cost is paid once per thread (Brent's theorem: $O(n)$ work, $O(\log n)$ steps). `nIsPow2` is a template parameter, so each instantiation compiles only one of the two loops. The power-of-two loop reads two elements per iteration (`i` and `i + blockSize`, with `gridSize` doubled), the first add during the load from reduce3. The general loop reads one. The source comment adds that the inner `(i + blockSize) < n` check "is optimized away for powerOf2 sized arrays".
5. **What are reduce7's `mask` and `__ballot_sync` for (lines 447–512)?** A block size that isn't a multiple of 32 leaves the last warp partially empty, and a shuffle's mask must name exactly the lanes that call it. `maskLength` and `mask` drop the missing lanes. After the per-warp sums go to shared memory, `__ballot_sync(mask, tid < shmem_extent)` builds the mask of lanes that hold a partial sum, and the final `warpReduceSum` uses that mask. For `int` on sm_80 and later, `warpReduceSum` is specialized to one `__reduce_add_sync` instruction (lines 86–91).

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design outline: serving embedding search with custom kernels</summary>

**Prompt.** Serve semantic search over 20M product embeddings (768-d, fp16) at 2,000 queries per second with a p99 latency of 50 ms, on T4-class GPUs. Decide what runs in libraries, what you would write as custom CUDA kernels, and how you would know they are right.

- **Requirements.** Top-k = 100 by cosine similarity, at 2k QPS and p99 ≤ 50 ms. The index is refreshed nightly, and recall@100 ≥ 0.95 against exact search.
- **Data.** 20M × 768 × 2 B = 30.7 GB of fp16, which doesn't fit one 16 GB T4. Shard across 3 GPUs (about 10.2 GB each), or compress with product quantization (PQ): 96-byte codes are 16× smaller than 1,536-byte vectors. Normalize once offline so cosine becomes a dot product.
- **Model.** Use the existing text encoder, served separately and batched. The search itself is the kernel question.
- **Compute plan.** Exact search per query batch is a GEMM of (batch × 768) by (768 × 6.7M) per shard, followed by a top-k. With batch 64 the GEMM does 128 FLOP per 2-byte embedding element read, 64 FLOP per byte, which is below a T4's fp16 ridge, so it is memory-bound. Each batch reads the shard once: 10.2 GB at about 220 GiB/s is about 43 ms, too slow for a 50 ms p99 at 2k QPS. Options: larger batches (which cost latency), PQ codes, or an IVF index (inverted file lists) that scans about 1% of vectors.
- **Custom kernels.** Use cuBLAS (or a library such as FAISS) for the GEMM. Write the parts libraries fuse poorly: (a) a fused "dequantize PQ codes + dot product" scan, coalesced over codes with lookup tables in shared memory; and (b) a block-level top-k (per-thread heaps, then a warp-shuffle merge, then a shared-memory merge), the reduction pattern from this week with (value, index) pairs. Avoid writing the similarity matrix to DRAM at all: a 64 × 6.7M fp16 matrix is about 850 MB per batch.
- **Evaluation.** Bit-exact or tolerance tests against a NumPy or FAISS reference on odd sizes (k > row length, ties, NaN embeddings). Measure recall@100 against exact search on a held-out query set, and run a latency benchmark with CUDA events at production batch sizes.
- **Serving.** Dynamic batching with a 5 ms window, one CUDA stream per shard, and a scatter-gather that merges shard top-k lists on the host. Pre-allocate memory, use CUDA graphs to cut launch overhead, and warm up at start.
- **Cost.** Count GPUs as shards × replicas for the QPS. Compare 3 GPUs × N replicas for exact search with 1 GPU per replica for PQ or IVF, and price the recall loss against the savings.
- **Risks.** Silent kernel bugs (mitigation: shadow traffic compared with the exact path); fp16 overflow in unnormalized dot products; tail latency from batching; index refreshes doubling memory during the swap; the custom kernels' maintenance burden compared with the library (keep the library path as a fallback behind a flag).

</details>
