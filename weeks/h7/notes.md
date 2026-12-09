# Week H7 lecture notes: TPU and Trainium

Run every code block: each one asserts the numbers in the text, and they need only NumPy.

## 0. Learning objectives

By Sunday you can:

1. Derive, cycle by cycle, when each processing element (PE) of a weight-stationary systolic array works on which input, and from that the latency $M + K + N - 2$ and the utilization of one tile.
2. Simulate weight-stationary and output-stationary arrays in NumPy, and a pipelined 128 × 128 array with double-buffered weights that matches an exact cycle model.
3. Explain the TPU v1 design from its numbers: 65,536 MACs, a 1,350 MAC-per-byte ridge, 4,096 accumulators of 32 bits, and why a bigger array made one LSTM slower.
4. Implement bfloat16 rounding bit by bit, and show why a matrix unit must accumulate in fp32 (a bf16 sum of 4,096 ones is 256).
5. Write a fused dense + bias + ReLU kernel in NKI and check it on the CPU simulator, and estimate its Tensor Engine cycles with the NKI cost model.

## 1. Why build a matrix engine at all

**The problem.** In 2013 Google projected that if people used voice search for three minutes a day, speech recognition would double the compute its datacenters needed (TPU paper §2). CPUs could not absorb that cheaply. The team set out to build an inference chip with ten times the cost-performance of a GPU, and shipped it in 15 months.

**The physics.** Two facts decide the design. First, narrow integer arithmetic is cheap: an 8-bit integer multiply costs about 6× less energy and area than an IEEE fp16 multiply, and an 8-bit add 13× less energy and 38× less area than an fp16 add (paper §1, citing Dally). Second, moving data costs more than computing on it: "reading a large SRAM uses much more power than arithmetic" (paper §2). So you want very many small multipliers, and you want each operand read from SRAM once and then reused many times.

**The idea.** A matrix product has exactly the structure that makes this possible. $Y = XW$ with $X$ of shape $(M, K)$ and $W$ of shape $(K, N)$ does $MKN$ multiply-adds on only $MK + KN$ inputs. Each weight is used $M$ times and each activation $N$ times. A *systolic array* is the circuit that turns that reuse into wiring: a grid of multiply-accumulate cells in which data enter at the edge and are passed from neighbour to neighbour, so most operands come from the next cell over instead of from SRAM.

**Analogy.** Think of a bucket brigade. Nobody walks to the well. Each person takes a bucket from the left, does one small thing, and hands it on. The well (SRAM) is visited once per bucket, however long the line. H. T. Kung named the idea after the heart's systole: data are pumped through the array in rhythm, one step per clock.

## 2. The weight-stationary array, cycle by cycle

**Definition.** A weight-stationary (WS) array for $Y = XW$ has $K$ rows and $N$ columns of PEs. PE $(k, n)$ holds $W[k, n]$ for the whole computation. Activations enter at the left edge and move one PE right per cycle. Partial sums move one PE down per cycle. PE $(k, n)$ multiplies the activation it holds by its weight, adds the partial sum from the PE above, and passes the result down. This is the TPU v1 Matrix Multiply Unit ("data flows in from the left, and the weights are loaded from the top", paper Figure 4) and the Trainium Tensor Engine, where "the MultiplyMoving instruction streams the moving tensor horizontally across the loaded stationary tensor" (NKI Trainium2 architecture guide).

**The timing, derived.** We want PE $(k, n)$ to receive the partial sum $\sum_{j<k} X[m, j]\,W[j, n]$ in the same cycle as it holds $X[m, k]$. Let $t(m, k, n)$ be the cycle in which PE $(k, n)$ holds $X[m, k]$.

1. Activations move right one PE per cycle, so $t(m, k, n) = t(m, k, 0) + n$.
2. The partial sum for row $m$ leaves PE $(k-1, n)$ at cycle $t(m, k-1, n)$ and arrives at PE $(k, n)$ one cycle later. Meeting $X[m, k]$ there requires $t(m, k, n) = t(m, k-1, n) + 1$, so $t(m, k, 0) = t(m, 0, 0) + k$.
3. Feed one row of $X$ per cycle: $t(m, 0, 0) = m$.

Together, $t(m, k, n) = m + k + n$. Row $k$ of the array must therefore see its input $k$ cycles late: that is the *skew* of Exercise 1, the staircase you see in the paper's Figure 4. The output $Y[m, n]$ leaves the bottom PE $(K-1, n)$ at cycle $m + K - 1 + n$, so it comes out skewed too, one cycle later per column.

**Latency and utilization.** The last output, $Y[M-1, N-1]$, leaves at cycle $(M-1) + (K-1) + (N-1)$. Counting from cycle 0, the tile takes

$$\text{cycles} = M + K + N - 2 = \underbrace{(K-1)}_{\text{fill}} + \underbrace{M}_{\text{stream}} + \underbrace{(N-1)}_{\text{drain}}.$$

The array has $KN$ PEs, so over that time it could do $KN(M + K + N - 2)$ MACs. It does $MKN$. The utilization of one tile is

$$U = \frac{M}{M + K + N - 2}.$$

On a 128 × 128 array this is 0.4% at $M = 1$, 33.5% at $M = 128$ and 89% at $M = 2{,}048$. Week H1 used the rounder $M/(M + 2n)$; the exact form differs only by the 2. The activity is a diagonal wavefront: at cycle $t$ the busy PEs are those with $m + k + n = t$ for some row $m$ (Exercise 2's `active` array checks exactly this).

**Worked example.** Take $M = K = N = 2$. Then cycles $= 4$, and the schedule of who multiplies what is:

| cycle | PE (0,0) | PE (0,1) | PE (1,0) | PE (1,1) | outputs leaving |
|---|---|---|---|---|---|
| 0 | $x_{00}w_{00}$ | | | | |
| 1 | $x_{10}w_{00}$ | $x_{00}w_{01}$ | $x_{01}w_{10}$ | | $Y_{00}$ (column 0) |
| 2 | | $x_{10}w_{01}$ | $x_{11}w_{10}$ | $x_{01}w_{11}$ | $Y_{10}$, $Y_{01}$ |
| 3 | | | | $x_{11}w_{11}$ | $Y_{11}$ |

At cycle 1, PE (1,0) adds $x_{01}w_{10}$ to the $x_{00}w_{00}$ that PE (0,0) computed in cycle 0, and $Y_{00}$ is done. Check the busy counts: 1, 3, 3, 1, which sum to $MKN = 8$.

```python
import numpy as np
M = K = N = 2
counts = np.zeros(M + K + N - 2, dtype=int)
for m in range(M):
    for k in range(K):
        for n in range(N):
            counts[m + k + n] += 1
assert counts.tolist() == [1, 3, 3, 1] and counts.sum() == M * K * N
util = lambda M, n=128: M / (M + 2 * n - 2)
assert [round(util(M), 3) for M in (1, 128, 2048)] == [0.004, 0.335, 0.89]
```

**In code.** The heart of Exercise 2 is two shifts per cycle. The order matters: every PE must read its neighbour's value *from the previous cycle*.

```python
import numpy as np
K, N = 3, 4
a = np.zeros((K, N)); p = np.zeros((K, N))
# one cycle, given the skewed input column s (length K) and the weights W:
#   a[:, 1:] = a[:, :-1].copy(); a[:, 0] = s       # activations move right
#   prod = a * W
#   p[1:] = p[:-1] + prod[1:]; p[0] = prod[0]      # partial sums move down
```

Write the shift as a loop that goes left to right, in place, and a new value races across the whole row in one cycle. That is debug drill D1, and it is the software twin of the classic Verilog mistake of using blocking assignments (`=`) where a register needs non-blocking ones (`<=`).

## 3. Three ways to keep data still

Every systolic design picks one operand to keep in the PEs and moves the other two. The choice sets what each SRAM read is reused for.

- **Weight-stationary (WS):** weights stay; activations move right; partial sums move down. Each weight is read once per tile and used $M$ times. TPU v1 to TPU7x and every Trainium Tensor Engine work this way. It wins when the same weights meet many rows: big batches, long prefills, convolutions.
- **Output-stationary (OS):** each PE owns one output accumulator; $A$ moves right and $B$ moves down (Exercise 3). PE $(i, j)$ meets $A[i, k]$ and $B[k, j]$ at cycle $i + j + k$ and finishes at $i + j + K - 1$. Partial sums never leave the PE, so it wins when $K$ is long and writing partial sums is expensive. Results must be read out at the end.
- **Input-stationary (IS):** activations stay and weights stream. It suits a small batch with large weights, but the partial sums must still travel.

MIT's Eyeriss added a fourth, *row-stationary*: one PE keeps a row of filter weights, a row of inputs and a row of partial sums, to cut energy across the whole memory hierarchy. The Yu-Hsin Chen talk in 📺 explains it and reports 1.4× to 2.5× better energy efficiency than the other dataflows. The lesson for this week: the dataflow is a choice about which reuse to make free.

**Worked example (reuse).** For one $128 \times 128$ WS tile streaming $M = 512$ rows, the array reads $128^2 = 16{,}384$ weights and $512 \times 128 = 65{,}536$ activations, and writes $512 \times 128$ outputs, for $128^2 \times 512 = 8.4$ million MACs. That is 102 MACs per operand read, or 57 per operand read or written. A machine with no reuse would read two operands per MAC.

```python
macs = 128 * 128 * 512
moved = 128 * 128 + 512 * 128 + 512 * 128
assert round(macs / moved, 1) == 56.9          # counting the output writes
assert macs // (128 * 128 + 512 * 128) == 102  # counting only the reads
```

Notice the 102: it comes back in §7.

## 4. TPU v1 in numbers

```
            PCIe Gen3 x16 (host sends CISC instructions)
                         │
   ┌─────────────────────┼───────────────────────────────┐
   │  Unified Buffer     │        Weight FIFO (4 tiles)  │◄── DDR3 weight memory
   │  24 MiB activations ▼        │                      │    8 GiB, 34 GB/s
   │        ──────────► Matrix Multiply Unit 256 x 256   │
   │                     8-bit MACs, weight-stationary    │
   │                              │                       │
   │                     Accumulators: 4096 x 256 x 32 bit (4 MiB)
   │                              │                       │
   │        ◄────────── Activation unit (ReLU, sigmoid, pooling)
   └──────────────────────────────────────────────────────┘
```

**The core.** $256 \times 256 = 65{,}536$ MACs at 700 MHz give $4.59 \times 10^{13}$ MACs/s, which the paper reports as 92 TOPS (a MAC is two operations). The 28 MiB of on-chip memory is the 24 MiB Unified Buffer plus the 4 MiB of accumulators. The unit "holds one 64 KiB tile of weights plus one for double-buffering (to hide the 256 cycles it takes to shift a tile in)" (paper §2). The host sends CISC instructions of 10 to 20 cycles each on average; `MatrixMultiply` takes a $B \times 256$ input and a $256 \times 256$ weight tile and runs for $B$ pipelined cycles.

**Its roofline.** The paper changes the roofline's x-axis to operations per byte of *weights* read, because activations live on chip and weights do not. For a fully connected layer at batch $B$, each weight byte is used once per example, so the intensity is $B$ MACs per weight byte. Here is the trap: the y-axis counts a MAC as 2 operations (92 TOPS), but the paper's ridge of 1,350 counts it as 1.

$$\text{ridge} = \frac{4.59 \times 10^{13}\ \text{MAC/s}}{34 \times 10^{9}\ \text{B/s}} \approx 1{,}350\ \text{MACs per weight byte}.$$

Below a batch of 1,350, a layer is bound by weight bandwidth. Check the paper's own measurements against this (Table 1 gives the intensities, Table 3 the measured TOPS):

| app | MACs/weight byte | roofline bound | measured (Table 3) |
|---|---|---|---|
| MLP0 | 200 | $2 \times 200 \times 34\text{e}9 = 13.6$ TOPS | 12.3 |
| MLP1 | 168 | 11.4 TOPS | 9.7 |
| LSTM0 | 64 | 4.4 TOPS | 3.7 |
| CNN0 | 2,888 | compute-bound: 92 TOPS | 86.0 |

Four of six apps were memory-bound, and the paper's Section 7 model says that GDDR5 instead of DDR3 would have tripled performance (geometric mean 2.6×, weighted 3.9×, before host overhead).

**Why 4,096 accumulators.** To run at peak, the unit must reuse each weight tile across about 1,350 rows, so it needs that many 256-wide accumulators. The designers rounded up to 2,048 and doubled it so the compiler could double-buffer: $4{,}096 \times 256 \times 4$ bytes $= 4$ MiB.

```python
macs_per_s = 256 * 256 * 700e6
assert round(2 * macs_per_s / 1e12) == 92
assert round(macs_per_s / 34e9) == 1349                   # the ridge, in MACs per weight byte
assert 4096 * 256 * 4 == 4 * 2**20                         # 4 MiB of 32-bit accumulators
for B, measured in ((200, 12.3), (168, 9.7), (64, 3.7)):
    assert 2 * B * 34e9 / 1e12 > measured                  # the roofline bounds every memory-bound app
```

**Why a bigger array was slower.** Section 7 models a $512 \times 512$ unit. On LSTM1's $600 \times 600$ weight matrix, the $256 \times 256$ unit needs $\lceil 600/256\rceil^2 = 9$ tiles, "for a total of 18 µs"; the $512 \times 512$ unit needs 4 tiles, but "each step takes four times longer, for 32 µs" (paper §7). The time is in loading weights: a $256 \times 256$ int8 tile is 64 KiB, which takes 1.9 µs at 34 GB/s, while streaming LSTM1's batch of 96 rows takes 0.14 µs. Padding makes it worse: only 61% of the weights loaded into the 256-wide unit are real, and 34% into the 512-wide one. Exercise 4 turns this into a formula and reproduces both numbers.

```python
import math
for side, tiles, real in ((256, 9, 0.610), (512, 4, 0.343)):
    assert math.ceil(600 / side) ** 2 == tiles
    assert round(600 * 600 / (tiles * side * side), 3) == real
assert round(65536 / 34e9 * 1e6, 2) == 1.93 and round(96 / 700e6 * 1e6, 2) == 0.14
```

**Latency, not throughput.** The applications had a 7 ms 99th-percentile response-time limit. At that limit the CPU could run MLP0 at batch 16 and only 42% of its best throughput, the GPU at 37%, and the TPU at batch 200 and 80% (Table 4). A deterministic machine with no caches, no out-of-order execution and no multithreading has a tail latency close to its mean. "Minimalism is a virtue of domain-specific processors" (paper §4).

## 5. Integers: quantization and accumulator width

**Quantization.** TPU v1 runs int8 inference. Symmetric quantization maps a real tensor to integers with one scale: $s = \max|x| / 127$, $q = \mathrm{round}(x/s)$ clipped to $[-127, 127]$, and $x \approx s\,q$. The rounding error is at most $s/2$. A whole tensor can share one scale (per-tensor), or each output channel of a weight matrix can have its own (per-channel, Exercise 5). With one outlier channel 100× larger than the rest, a per-tensor scale spends almost all 255 levels on that channel and crushes the others to a handful of values; per-channel scales fix it. The symmetric range leaves out −128, so $-q$ never overflows.

A quantized matmul is an integer matmul plus one rescale: with $X \approx s_x Q_x$ and $W \approx Q_W \operatorname{diag}(s_w)$, we get $XW \approx s_x\,(Q_x Q_W)\operatorname{diag}(s_w)$. All the work is in the integer product $Q_x Q_W$, which is what the matrix unit does.

**How wide must the accumulator be?** An int8 product lies in $[-127 \cdot 128, 128 \cdot 128]$, and the largest magnitude is $(-128)(-128) = 2^{14}$. A sum of $K$ such products fits in a signed $b$-bit accumulator for sure if $K \cdot 2^{14} \le 2^{b-1} - 1$:

$$K_{\max}(b) = \left\lfloor \frac{2^{b-1} - 1}{2^{14}} \right\rfloor, \qquad K_{\max}(16) = 1, \quad K_{\max}(24) = 511, \quad K_{\max}(32) = 131{,}071.$$

A 16-bit accumulator holds one product. That is why TPU v1 collects its "16-bit products ... in the 4 MiB of 32-bit Accumulators". When an accumulator does overflow it wraps modulo $2^{b}$, and because modular addition is associative, wrapping at the end gives the same answer as wrapping after every add (Exercise 6). Real models rarely hit the worst case, but the 2026 paper MIAO (🆕) shows you can save area with narrower accumulators in the early rows of a systolic array, where partial sums are still small, and wider ones at the bottom.

```python
kmax = lambda b: (2**(b - 1) - 1) // 2**14
assert (kmax(16), kmax(24), kmax(32)) == (1, 511, 131071)
assert ((131072 * 2**14 + 2**31) % 2**32) - 2**31 == -2**31     # one more term wraps to the minimum
```

## 6. bfloat16, and where the sum must live

**The format.** bfloat16 (bf16) keeps float32's sign and its 8 exponent bits, and only the top 7 of its 23 mantissa bits. It has float32's range and about 2.4 decimal digits. With the hidden leading bit, a bf16 number has $p = 8$ significant bits, so the unit roundoff is $u = 2^{-8} \approx 0.39\%$: rounding to bf16 changes a number by at most 0.39% of its size. TPUs since v2 and every Trainium multiply bf16 inputs, and both accumulate in fp32.

**Rounding to nearest even, in bits.** Keeping the top 16 bits of a float32's bit pattern $u$ truncates. Adding `0x8000` (half the dropped range) first rounds halfway cases up. Adding `0x7FFF` plus the lowest kept bit, `(u >> 16) & 1`, rounds them to even instead: an exact half (`0x8000` in the low bits) carries only when that bit is 1. Then clear the low 16 bits. Infinity survives this, and a large finite number correctly rounds up to infinity, but a NaN whose payload sits only in the low 16 bits would become infinity, so NaNs are passed through separately (Exercise 7).

**Worked example.** $1 + 2^{-8}$ lies exactly halfway between the bf16 neighbours 1 and $1 + 2^{-7}$. Its low 16 bits are `0x8000` and the lowest kept bit is 0, so `0x8000 + 0x7FFF + 0` = `0xFFFF` does not carry: the result is 1.0, the even neighbour. For $1 + 3 \cdot 2^{-8}$, halfway between $1 + 2^{-7}$ (odd) and $1 + 2^{-6}$ (even), the lowest kept bit is 1, the add carries, and the result is $1 + 2^{-6}$.

```python
import numpy as np
def rne(x):
    u = np.array([x], dtype=np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return float(r.view(np.float32)[0])
assert rne(1 + 2**-8) == 1.0 and rne(1 + 3 * 2**-8) == 1 + 2**-6
assert rne(1 + 2**-8 + 2**-20) == 1 + 2**-7          # above halfway: rounds up
```

**Why the accumulator must be fp32.** Add 1 to a bf16 running sum, 4,096 times. At 256 the spacing between bf16 numbers is 2, so $256 + 1$ is a tie between 256 and 258, and it rounds to the even one, 256. The sum stops at 256 and stays there: a 94% error (Exercise 8). In general, a running sum of $K$ terms rounded at every step can lose up to about $K u$ of its size, so an 8-bit-precision sum is useless past a few hundred terms. The products themselves are exact: two 8-bit significands multiply into at most 16 bits, which fit in float32's 24. So the matrix unit multiplies in bf16, accumulates in fp32, and rounds once at the end. Trainium's PSUM is fp32 for that reason ("TensorE performs mixed-precision calculations, with accumulations at FP32 precision", NeuronCore-v2 architecture guide), and the NKI tutorial's blocked kernel keeps its cross-block sums in fp32 SBUF tiles too. Debug drill D2 is what happens when someone uses the output dtype instead.

```python
s = 0.0
for _ in range(4096):
    s = rne(s + 1.0)
assert s == 256.0
assert 2**8 * 2**8 <= 2**24            # bf16 x bf16 significands fit in fp32's 24 bits
```

Trainium2 also lets the programmer choose stochastic rounding (Neuron docs, Trainium2 page): rounding up or down at random, with probability set by the distance, makes the error zero on average, which helps when training updates are smaller than the bf16 spacing of the weights.

## 7. Inside a Trainium NeuronCore

**Analogy.** A NeuronCore is a restaurant kitchen. SBUF is the counter, PSUM the pan where partial sums simmer, and the engines are stations: a grill that only makes matmuls (Tensor Engine), two prep stations (Vector and Scalar Engines) and a slow cook who can make anything (GpSimd). The kernel author writes every ticket by hand, including each tray's trip between stations (DMA).

```
          HBM (Trn2: 96 GiB per chip at 2.9 TB/s, shared by 8 cores)
           │  DMA engines
           ▼
   SBUF: 128 partitions x 224 KiB = 28 MiB (NeuronCore-v3)
     │ stationary + moving tiles          ▲  results
     ▼                                    │
   Tensor Engine 128 x 128 PEs ──► PSUM: 128 partitions x 16 KiB = 2 MiB (fp32)
                                          │
              Vector Engine / Scalar Engine / GpSimd  (read PSUM or SBUF, write SBUF)
```

**Memory.** Both on-chip memories are two-dimensional: the first axis of every tile is the *partition* axis, at most 128, and each partition feeds one row of the array or one lane of an engine. SBUF is 24 MiB on NeuronCore-v2 (Trainium1), 28 MiB on v3 (Trainium2) and 32 MiB on v4 (Trainium3). PSUM stays at 2 MiB: 16 KiB per partition, in banks of 2 KiB, which is 512 fp32 values. That is where the 512 limit on a matmul's moving free size comes from: "each nc_matmul can only write to a single PSUM bank".

**The matmul instruction.** `nisa.nc_matmul(dst, stationary, moving)` computes `dst = stationary.T @ moving`. The stationary tile is (K ≤ 128 partitions, ≤ 128 columns) and the moving tile is (K, ≤ 512). The transposes are the point: the contraction dimension must lie on the partitions for both operands, so the left operand arrives as `lhsT` with shape (K, M). The Tensor Engine reads only from SBUF and writes only to PSUM; to get the result anywhere else, the Vector or Scalar Engine copies it out (Exercise 9 models this; the build uses the Scalar Engine's copy-out to apply bias and ReLU for free).

**Peak, from the clock.** Trainium2's Tensor Engine runs at 2.4 GHz (NKI Trainium2 architecture guide, Table 4), and the guide confirms that the array "is still organized as a grid of 128x128 processing elements". One bf16 MAC per PE per cycle gives

$$128 \times 128 \times 2 \times 2.4 \times 10^{9} = 78.6\ \text{TFLOP/s},$$

which matches the 79 BF16 TFLOPS on the NeuronCore-v3 page. The same formula at NeuronCore-v2's 2.8 GHz gives 91.8, the "92 TFLOPS" of the Trainium1 guide. Eight cores at 79 give 632. The Trainium2 chip page says 667. The public docs do not reconcile the two, so use the per-core number for kernel work and treat chip totals as marketing-grade until you measure. With the chip numbers, Trainium2's bf16 ridge is $667 / 2.9 = 230$ FLOP/byte, and Trainium3's is $671 / 4.9 = 137$.

**The tile is the intensity.** Week H1 §8 derived that an output tile of $t_m \times t_n$ that streams its operands over $K$ has intensity $2 t_m t_n / (e(t_m + t_n))$ FLOP/byte for $e$-byte elements. The NKI tutorial's basic tiled kernel uses $t_m = 128$, $t_n = 512$ in bf16: $128 \cdot 512 / 640 = 102.4$ FLOP/byte (the same 102 as in §3), below the ridge of 230, so it is memory-bound. Its fully optimized kernel blocks $16 \times 128 = 2048$ rows by $2 \times 512 = 1024$ columns, reaching $2048 \cdot 1024 / 3072 = 683$, safely above. That is the whole reason for the blocking you read in 🔍.

```python
assert round(128 * 128 * 2 * 2.4e9 / 1e12, 1) == 78.6 and 8 * 79 == 632
assert round(128 * 128 * 2 * 2.8e9 / 1e12, 1) == 91.8
assert (round(667 / 2.9), round(671 / 4.9)) == (230, 137)
ai = lambda tm, tn: tm * tn / (tm + tn)          # bf16: 2 FLOPs per MAC, 2 bytes per element
assert round(ai(128, 512), 1) == 102.4 < 230 < round(ai(2048, 1024), 1) == 682.7
assert 2 * 1024 // 4 == 512                      # a 2 KiB PSUM bank holds 512 fp32 values
```

**Programming model.** A kernel is a Python function under `@nki.jit` that allocates tiles (`nl.sbuf`, `nl.psum`, `nl.shared_hbm`), moves them with `nisa.dma_copy` and issues one engine instruction per line. `nl.affine_range` declares loop iterations independent, so the compiler may overlap them; `nl.sequential_range` forbids that. The CPU simulator, `nki.simulate(kernel)(*numpy_arrays)`, checks numerics only: it "does not model instruction latency, engine parallelism, or hardware scheduling", does not check SBUF or PSUM capacity, and even disagrees on some integer math (NKI 0.8.0 notes: an int32 divide of 7 by 2 gives 4 in the simulator and 3 on the device).

## 8. The Tensor Engine's cost model

On the hardware, each `nc_matmul` is two instructions: LoadStationary (LS) pushes the stationary tile into the array, and MultiplyMoving (MM) streams the moving tile through it. The NKI architecture guide for NeuronCore-v2 (Trainium1 and Inferentia2) gives a cost model in Tensor Engine cycles, and Exercise 10 uses it as a model of every generation:

- Back-to-back MMs with moving free size $N$ start about every $\max(N, 64)$ cycles: one column per cycle, but never faster than the 64-cycle `MM_INIT_LATENCY`. FP32 inputs cost 4×.
- LS is pure data movement and runs up to 4× faster than an MM of the same free size ("fast LoadStationary").
- With "background LoadStationary", the next LS runs while the current MMs compute, so a stationary tile reused by enough MMs costs nothing extra.

**Worked example: one decode step.** Multiply one token's activation $x$ (length 4,096) by a $4{,}096 \times 4{,}096$ weight matrix. There are two ways to map it.

1. *Vector stationary.* Make $x$ the stationary tile (free size 1) and stream $W$ as the moving tensor. Each of the 32 K tiles of $x$ is cheap to load, but then $W$ streams through 8 moving tiles of 512 columns each: $32 \times 8 \times 512 = 131{,}072$ cycles of MM.
2. *Weights stationary.* Make $128 \times 128$ blocks of $W$ stationary and stream $x$ (free size 1). There are $32 \times 32 = 1{,}024$ LS of $128/4 = 32$ cycles, each followed by one MM that costs the 64-cycle floor. With background LS the loads hide behind the MMs: $32 + 1{,}024 \times 64 = 65{,}568$ cycles, half of option 1.

Both use under 2% of the array, because a GEMV has one row to stream: §2's $U = M/(M + K + N - 2)$ at $M = 1$, now in cycles. This is TPU v1's Table 3 again. Its MLPs and LSTMs spent 44–62% of cycles stalled waiting for weights and another 13–17% shifting them in. Small-batch inference on a weight-stationary array is weight movement with a little arithmetic attached, which is why inference systems are now sold on memory bandwidth and SRAM. Google pitches TPU 8i Max with "memory bandwidth is everything", and AWS's Trainium3SR (1 December 2026) hands decode to a separate SRAM-based chip while Trainium3 does prefill (🆕).

```python
lhs = 1 + 32 * 8 * 512
rhs = 32 + 1024 * max(64, 1)
assert (lhs, rhs) == (131073, 65568) and rhs < lhs / 1.9
assert round(1 * 4096 * 4096 / (128 * 128 * rhs), 4) == 0.0156
```

## 9. From TPU v1 to TPU 8, and Trainium1 to Trainium3

The datacenter matrix engine has stayed weight-stationary for ten years. What changed is everything around it:

- **Training and bf16 (TPU v2, v3).** Floating-point MXUs of 128 × 128, HBM instead of DDR3, and a chip-to-chip interconnect (ICI) to build pods.
- **TPU v4 (2020, skim card in 📄).** Two TensorCores per chip, each with four 128 × 128 MXUs: 275 bf16 TFLOP/s and 1.2 TB/s of HBM, a ridge of 229. SparseCores for embeddings, and optical circuit switches that rewire 4,096-chip pods.
- **TPU v6e and TPU7x.** The MXU grows to 256 × 256. The Scaling Book (ch. 2) says a TPU7x MXU does one bf16[8,256] @ bf16[256,256] product every 4 cycles: $8 \cdot 256 \cdot 256 / 4 = 131{,}072$ MACs per cycle, two per PE, or 5.8e14 FLOP/s at 2.2 GHz. Four MXUs per chip (2 TensorCores × 2) give 2.31e15 bf16 FLOP/s, which matches the 2,307 TFLOPs on Google Cloud's TPU7x page, against 7,380 GB/s of HBM: a ridge of 313. For comparison, TPU v5e's ridge is 197 / 0.819 = 241 and v6e's 918 / 1.638 = 560 (Cloud TPU docs, checked 2026-12-08). A bigger array means more padding: "weight matrices need to be padded to size divisible by 256 (128 on generations prior to TPU v6e)" (Scaling Book ch. 2). The 2026 *Systolic Linear Attention* paper is a direct consequence: on 256-wide MXUs, 128-dimension keys leave half of each tile padded, so it widens them to 256.
- **TPU 8 (2026).** A training chip (8t) and an inference chip (8i), and in November 2026 two system variants built from the same silicon (🆕).
- **Trainium.** Trainium1 has two NeuronCore-v2 per chip; Trainium2 eight NeuronCore-v3 (79 bf16 TFLOP/s each, 28 MiB SBUF); Trainium3 eight NeuronCore-v4 with twice Trainium2's FP8 rate (plus MXFP4) and 144 GiB of HBM at 4.9 TB/s. The array stayed a grid of 128 × 128 PEs throughout. The gains came from packing two (FP8) or four (MX) multiplies into each PE, more cores per chip, and memory; the Tensor Engine clock actually fell, from 2.8 GHz on NeuronCore-v2 to 2.4 GHz.

```python
assert round(275 / 1.2) == 229 and round(2.307e15 / 7.38e12) == 313
assert 8 * 256 * 256 // 4 == 128 * 1024 == 2 * 256 * 256      # 128K MACs per cycle = 2 per PE
assert round(2 * 131072 * 2.2e9 / 1e14, 1) == 5.8 and round(4 * 5.77e14 / 1e15, 2) == 2.31
assert round(1.97e14 / 8.19e11) == 241 and round(9.18e14 / 1.638e12) == 560   # TPU v5e and v6e ridges
```

## 10. Common mistakes, and how to spot them

- **Registers updated in place in the wrong order** (D1). Symptom: the first one or two output columns are right and the rest are wrong, the cycle count is right. Fix: shift from the far end, or compute the new state from a copy.
- **Accumulating in the output dtype** (D2). Symptom: error that grows with $K$ while each block is exact. Fix: accumulate in fp32 (PSUM, or an fp32 SBUF tile) and cast once.
- **Mixing MACs and FLOPs.** TPU v1's ridge is 1,350 MACs per byte, or 2,700 operations per byte. Write the unit next to every intensity.
- **Forgetting padding.** A $600 \times 600$ matrix costs 9 tiles on a 256-wide array, not 5.5. Count tiles with ceilings.
- **Passing `lhs` where NKI wants `lhsT`.** `nc_matmul` computes `stationary.T @ moving`. On square test matrices a missing transpose can look right; test with $M \ne K$.
- **A moving tile wider than 512 or a stationary tile wider than 128.** The tile must fit one PSUM bank and the array. Exercise 9 raises; the hardware compiler rejects it.
- **Per-tensor int8 scales with outlier channels.** Use per-channel scales for weights.
- **Trusting the simulator for performance.** It models numerics only.

## 11. How this is used in practice in 2026

Kernel work on accelerators is now ordinary engineering. NKI 0.8.0 (Neuron 2.34, 30 November 2026) removes the custom NKI language, so every kernel is traced plain Python, adds dynamic control flow, and lets NKI allocate memory and schedule instructions itself (experimental). Google split TPU 8 into a training chip (8t) and an inference chip (8i), and in November 2026 added systems built from that silicon: TPU 8i Max puts two 8i chips in one package, doubling compute, SRAM and HBM bandwidth together, so the ridge stays where it was. Papers from November and December 2026 reshape linear attention around the 256-wide MXU, tune accumulator widths stage by stage down the array, and use coding agents with formal verifiers to write Trainium kernels. AWS now splits inference across chips: Trainium3SR pairs Trainium3 for prefill with an SRAM decode chip, and Amazon reports Ergo going from over 400 to up to 2,200 output tokens per second. Stanford's CS149 teaches NKI on Trainium2, which is this week's 🎓. Sources are in the README's 🆕.

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **When does PE (k, n) of a K × N weight-stationary array work on input row m, and what is one tile's utilization?** At cycle $m + k + n$: activations move right one PE per cycle, partial sums move down one per cycle, and row $k$ is fed $k$ cycles late (the skew) so the two meet. The last output leaves after $M + K + N - 2$ cycles, so $U = M/(M + K + N - 2)$: 0.4% at $M = 1$ on 128 × 128, 89% at $M = 2{,}048$.

2. **Why is TPU v1's ridge 1,350, and what does that say about MLP0 at batch 200?** 65,536 MACs at 700 MHz is $4.59 \times 10^{13}$ MACs/s; divided by 34 GB/s of weight bandwidth that is 1,350 MACs per weight byte. A fully connected layer at batch $B$ does $B$ MACs per weight byte, so MLP0 at 200 is memory-bound, with a bound of $2 \times 200 \times 34\text{e}9 = 13.6$ TOPS against 12.3 measured.

3. **Why 32-bit accumulators for int8?** The largest int8 product is $(-128)^2 = 2^{14}$, so a signed $b$-bit accumulator is safe for $K \le (2^{b-1} - 1)/2^{14}$: one term for 16 bits, 131,071 for 32 bits.

4. **What goes wrong if a matrix unit accumulates in bf16?** bf16 has 8 significant bits, so once the running sum is large compared with each term, the terms round away: a bf16 sum of 4,096 ones stops at 256. Products of bf16 numbers are exact in fp32, so the fix is an fp32 accumulator (PSUM) and one rounding at the end.

5. **What does `nc_matmul` compute, and what limits its tile sizes?** `dst = stationary.T @ moving`, contracting over the partition axis. The partition axis is at most 128 (SBUF partitions, array rows), the stationary free size at most 128 (array columns), and the moving free size at most 512 (one 2 KiB PSUM bank of fp32 per partition).

6. **For a decode GEMV, which operand should be stationary on Trainium, and why?** The weights. An MM costs at least 64 cycles and an LS a quarter of an MM, so streaming the 1-wide vector through stationary weight tiles costs $32 + 1024 \times 64 = 65{,}568$ cycles for a 4,096² matrix, half of streaming the 4,096-wide weights through a stationary vector (131,073).

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (nki-samples `matrix_multiplication_nki_kernels.py` at `ef43bf3`, lines 347–502)</summary>

1. **What do `TILES_IN_BLOCK_M=16, TILES_IN_BLOCK_N=2, TILES_IN_BLOCK_K=8` buy, in intensity?** A block of $2048 \times 1024$ outputs, so each loaded byte feeds $2048 \cdot 1024/3072 \approx 683$ FLOPs in bf16 (notes §7), against 102 for the single-tile kernel and Trainium2's ridge of 230. The price is SBUF. Per K step the kernel holds a $1024 \times 1024$ `rhs` block (2 MiB in bf16) and a $1024 \times 2048$ `lhsT` block (4 MiB), and for the whole kernel it holds fp32 accumulators for an entire $M \times 1024$ column strip (`result_tmps` has one tile per M block). At $M = 4096$ that strip is 16 MiB, so the total is 22 MiB: 176 KiB of each partition, close to NeuronCore-v2's 192 KiB. Larger $M$ needs a smaller `TILES_IN_BLOCK_N` or an outer loop over M.

   ```python
   strip, rhs_blk, lhs_blk = 4096 * 1024 * 4, 1024 * 1024 * 2, 1024 * 2048 * 2
   assert (strip + rhs_blk + lhs_blk) // 2**20 == 22 and (strip + rhs_blk + lhs_blk) // 128 // 1024 == 176
   ```

2. **Why is `result_tmps` float32 and allocated in SBUF, not PSUM?** A PSUM tile is only 2 KiB per partition per bank and 16 KiB in all, too small to hold a $2048 \times 1024$ block of partial sums across the K blocks. So each K block's PSUM result is added into an fp32 SBUF tile with `tensor_tensor`. It must be fp32 for the reason in notes §6 (and debug drill D2): adding 8 K-block results into a bf16 tile would round after every add.

3. **Why is the K loop a `sequential_range` while the others are `affine_range`?** Each K block adds into the same `result_tmps` tiles, a loop-carried dependency. `affine_range` tells the compiler iterations are independent and may be reordered or overlapped; using it on K would be a race. The comment says the same: "we do not want the compiler to change this loop".

4. **Why are `rhs` tiles loaded once per K block outside the M loop, while `lhsT` tiles are reloaded inside it?** The `rhs` block ($1024 \times 1024$) is reused by every M block for this (n, k), so it is loaded once and kept. The `lhsT` block for each M block is used only for this n, so it streams. Over the whole kernel, `rhs` is read from HBM once and `lhsT` is read $N / 1024$ times.

5. **What does the final loop do with `result_packed`, and why?** It copies the `TILES_IN_BLOCK_N` fp32 tiles of one row of tiles into one $128 \times 1024$ SBUF tile, then writes it to HBM with a single `dma_copy`. Fewer, larger DMAs amortize the per-transfer setup cost (the same lesson as CS149 A4 Part 1 Step 2a). Note that `result_packed` is fp32 while `result` has the input dtype: the DMA does the final cast.

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design outline: a decode-heavy LLM endpoint on Trainium2</summary>

**Prompt.** Serve an 8B-parameter decoder at bf16 with p99 time per output token of 40 ms and 20,000 output tokens/s in aggregate, 2K-token contexts. Pick the batch size, the kernel strategy and the fleet, on Trainium2.

- **Requirements.** Tokens/s, p99 per-token latency, context length, quality floor (allowed quantization), cost target in dollars per million tokens.
- **Data.** Traffic mix: prompt and output lengths, burstiness (p99 depends on queueing, TPU paper §4 and Table 4), the share of long contexts.
- **Model.** Weights: 16 GB in bf16. KV cache per token: $2 \times$ layers $\times$ KV heads $\times$ head dim $\times 2$ bytes (say 128 KiB for a GQA 8B model, so 256 MiB per 2K-token sequence). Per step, every weight is read once per batch: decode is a batch of GEMVs (notes §8).
- **Training.** None, but the checkpoint's layout (feature-major weights for weight-stationary tiles, per-channel scales if quantized) decides kernel work.
- **Evaluation.** Quality at int8 or FP8 weights against bf16 on the target tasks; measured p99 under a replayed trace, not mean latency.
- **Serving.** Shard weights over the 8 NeuronCores of a chip (tensor parallelism, H8) so each core streams 2 GB per step. Per step, bandwidth sets the floor: $16\ \text{GB} / 2.9\ \text{TB/s} \approx 5.5$ ms per chip for weights alone, plus KV reads. The batch that fits 40 ms after KV and collectives sets tokens/s per chip; continuous batching keeps it full. Kernels keep weights stationary (notes §8), fuse bias and activation into the PSUM copy-out (the build), and keep accumulators fp32.
- **Cost.** Chips needed = 20,000 / (tokens/s per chip); price per chip-hour from the current EC2 page, then dollars per million tokens. Compare with a GPU at the same p99.
- **Risks.** Tail latency from batching and host overhead (TPU v1 Table 5), simulator-only validation (the simulator does not model performance), precision loss from quantization, and long-context requests that blow the KV budget.

</details>
