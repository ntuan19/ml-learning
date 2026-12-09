# Week H1 lecture notes · Rooflines and architecture

These notes are the lesson. Read them with a pen, and run every code block top to bottom in one session: each `assert` checks a claim from the text.

**Notation.**

| Symbol | Meaning | Unit |
|---|---|---|
| $W$ | the work a kernel does | FLOPs |
| $Q$ | the bytes it moves to and from main memory | bytes |
| $I = W/Q$ | its arithmetic intensity (Williams et al. call it *operational intensity*) | FLOP/byte |
| $\pi$ | a machine's peak throughput | FLOP/s |
| $\beta$ | its memory bandwidth | bytes/s |
| $e$ | the size of one element | bytes |

Everything is in SI units: 3.35 TB/s is $3.35\times10^{12}$ bytes/s, and 1 GB is $10^9$ bytes. KiB and GiB, when they appear, are powers of two. "FLOPs" counts operations, and "FLOP/s" is a rate. Don't mix them up.

## 0. Learning objectives

By the end you can:
1. Derive the roofline bound $\min(\pi, \beta I)$ and the ridge point, place any kernel on it, and say which roof binds and what to optimize first.
2. Count the FLOPs and compulsory bytes of a matmul, a decode step and an elementwise chain, and derive the critical batch size (about 240 tokens on a TPU v5e and 295 on an H100 in bf16).
3. Explain how a GPU hides memory latency, and size it with Little's law, occupancy (with register granularity) and wave quantization.
4. Plan LLM decode capacity from the roofline: weights read once per step, the KV cache per sequence, and the batch that pays for the weights.
5. Measure your own machine's roofline, fit three parameters, predict kernels the fit never saw, and name the ceiling behind each miss.

## 1. The roofline model

**Intuition.** A kitchen has a chef and a delivery van. The chef chops at most $\pi$ onions a second. The van brings at most $\beta$ kilograms a second. A soup that needs a lot of chopping per kilogram is limited by the chef. A salad that needs almost none is limited by the van. Arithmetic intensity is "chopping per kilogram", and the roofline tells you which of the two you are waiting for.

**Definition.** A kernel that does $W$ FLOPs and moves $Q$ bytes can't finish faster than either resource allows:

$$t_\text{compute} = \frac{W}{\pi},\qquad t_\text{memory} = \frac{Q}{\beta},\qquad \max(t_\text{compute}, t_\text{memory}) \;\le\; T \;\le\; t_\text{compute} + t_\text{memory}.$$

The lower bound assumes perfect overlap: data for the next step arrives while the current one computes. The upper bound assumes none. They differ by at most 2×, so the max is the right first model. Divide $W$ by the lower bound and you get Williams, Waterman and Patterson's formula (Roofline paper §3):

$$P_\text{attainable} = \min(\pi,\; \beta \cdot I).$$

On a log-log plot of $P$ against $I$, that is a slanted roof (slope 1, height $\beta I$) meeting a flat roof (height $\pi$) at the **ridge point** $I^\star = \pi/\beta$:
- A kernel left of the ridge is **memory-bound**: only more bandwidth or higher intensity will speed it up.
- A kernel right of the ridge is **compute-bound**: only faster math will.

```
 log P (FLOP/s)
      |                 ridge I* = pi/beta
   pi |- - - - - - - - -*=========================  compute roof
      |               / :
      |             /   :        x  compute-bound kernel (right of the ridge)
      |           /     :
      |  x      /       :
      |       /  slope 1: P = beta * I
      |     /           :
      +-------------------------------------------> log I (FLOP/byte)
         memory-bound   :   compute-bound
```

**Worked example.** An H100 SXM in bf16 has $\pi = 989$ TFLOP/s and $\beta = 3.35$ TB/s, so its ridge is at $I^\star = 295$ FLOP/byte.
- **Elementwise add in bf16.** It does 1 FLOP per 6 bytes (read two 2-byte inputs, write one output), so $I = 1/6$. It can reach at most $3.35\times10^{12}/6 = 0.56$ TFLOP/s, which is 0.06% of peak. No amount of clever code changes that. Only fusion, which raises $I$, does.
- **The paper's own example.** The Opteron X4 in Table 1 has 74 GFLOP/s and 16.6 GB/s, so its ridge is 4.4. The paper's point was that the ridge moved right from the X2's 1.0: kernels now needed more intensity to benefit from the new chip. Today's accelerators have ridges in the hundreds, which is why so much of ML systems work is about raising intensity.

```python
import math
import numpy as np

def roofline(W, Q, pi, beta):
    tc, tm = W / pi, Q / beta
    return {"t_lower": max(tc, tm), "t_upper": tc + tm, "ridge": pi / beta,
            "attainable": min(pi, beta * W / Q), "bound": "compute" if tc >= tm else "memory"}

H100_PI, H100_BW = 989e12, 3.35e12
r = roofline(W=2**20, Q=6 * 2**20, pi=H100_PI, beta=H100_BW)        # bf16 add of 1M elements
assert round(r["ridge"]) == 295 and r["bound"] == "memory"
assert math.isclose(r["attainable"], 3.35e12 / 6) and r["attainable"] / H100_PI < 0.001
assert round(74e9 / 16.6e9, 1) == 4.5 and r["t_upper"] <= 2 * r["t_lower"]      # paper rounds 4.46 to 4.4
```

**Which bytes count.** Williams et al. count traffic *after* the caches have filtered it, measured between the last cache and DRAM. The cleanest number you can compute by hand is the **compulsory** traffic: every input read once, every output written once. Real kernels move at least that much, so the true intensity is at most the compulsory one.

Two kinds of hidden traffic catch people:
- **Re-reads**, when a working set doesn't fit in cache.
- **Write-allocate**, when a cache must read a line before it can write it. The paper's 7-point stencil does 8 FLOPs per 24 bytes "on write-allocate architectures" (§6.3.3), so $I = 0.33$.

**Ceilings.** A roofline is the best case. Section 4 of the paper adds **ceilings** below it, one per optimization you haven't done yet. On the Opteron X2:
- *Compute ceilings*: imbalanced multiplies and adds cap it at 8.8 GFLOP/s, and no ILP or SIMD either caps it at 2.2.
- *Bandwidth ceilings*: no software prefetch caps it at 11 GB/s, and no memory affinity either caps it at 4.8.

You can't break through a ceiling without doing its optimization. The gap to the next ceiling is the reward. The same idea gives **hierarchical rooflines**: one slanted roof per memory level (L1, L2, HBM), each with its own intensity. The paper's last fallacy ("The Roofline model must use DRAM bandwidth") says exactly this. Your build draws an extra ceiling for `exp`.

## 2. Counting a matmul

For $C = AB$ with $A \in \mathbb{R}^{M\times K}$ and $B\in\mathbb{R}^{K\times N}$, each of the $MN$ outputs is a length-$K$ dot product: $K$ multiplies and $K$ adds. So

$$W = 2MKN,\qquad Q = e_A MK + e_B KN + e_C MN.$$

For a square bf16 matmul, $I = 2N^3/(3N^2\cdot 2) = N/3$. In float32 it is $N/6$, because each element costs twice the bytes.

**Worked example** (`drills.md` problem 1). $N = 4096$ in bf16 gives $I = 1365$, far right of the H100's 295, so it is compute-bound. $N = 512$ gives 171, so it is memory-bound. Even a "big" matmul can be bandwidth-limited on a chip with a ridge this high.

The **decode shape** is the one that matters for LLM inference. A batch of $B$ token vectors $X \in \mathbb{R}^{B\times D}$ times a weight $W\in\mathbb{R}^{D\times F}$ has

$$I = \frac{2BDF}{e(DF + BD + BF)} \approx \frac{2B}{e}\quad (B \ll D, F),$$

so in bf16 the intensity is about the batch size. The weight matrix dominates the bytes, and every extra token in the batch reuses it for free.

```python
def matmul_cost(M, K, N, e=2):
    W, Q = 2 * M * K * N, e * (M * K + K * N + M * N)
    return W, Q, W / Q

assert round(matmul_cost(4096, 4096, 4096)[2]) == 1365          # drill 1
assert matmul_cost(512, 512, 512)[2] < 295 < matmul_cost(1024, 1024, 1024)[2]
for B in (1, 16, 64):
    assert abs(matmul_cost(B, 4096, 4096)[2] / B - 1) < 0.04    # decode: intensity ~ batch in bf16
```

## 3. The critical batch size

**Question.** At what batch $B$ does $XW$ become compute-bound?

**Derivation.** Let the weights take $w$ bytes per element and the activations $a$. Compute-bound means $t_\text{compute} \ge t_\text{memory}$:

$$\frac{2BDF}{\pi} \;\ge\; \frac{wDF + aB(D+F)}{\beta}
\iff B\left(\frac{2DF}{\pi} - \frac{a(D+F)}{\beta}\right) \ge \frac{wDF}{\beta}.$$

There are two cases:
- **Bracket $\le 0$:** no batch is ever compute-bound. The activation traffic alone outruns the math. That happens when $\frac{DF}{D+F} \le \frac{a\pi}{2\beta}$: square bf16 layers with $D \le 590$ on an H100.
- **Bracket $> 0$:** divide by it. When $D, F \to\infty$ the activation term vanishes, and

$$B^\star \to \frac{w\,\pi}{2\beta},\qquad \text{bf16 weights } (w = 2):\; B^\star = \frac{\pi}{\beta} = \text{the ridge}.$$

That is the Scaling Book's rule (ch. 1).
- A TPU v5e has $1.97\times10^{14}$ FLOP/s and $8.2\times10^{11}$ B/s, so a bf16 matmul is compute-bound for $B > 240$.
- With int8 weights ($w = 1$), $B > 120$.
- An H100 needs about 295.
- For finite layers the activation term pushes $B^\star$ up. A 4096 × 4096 layer on an H100 needs 345, not 296. Exercise 4 solves this exactly.

**Other chips.**
- Trainium2 lists 667 TFLOP/s (FP16) and 2.9 TB/s per chip, a ridge of 230.
- Trainium3 lists 671 TFLOP/s in BF16 but 4.9 TB/s, a ridge of 137. Its 2,517 TFLOP/s in FP8 sits at 514.
- AWS says Trainium4 will have 9× Trainium3's BF16 compute and 5× its bandwidth, which moves the BF16 ridge up 1.8×.

Ridges are a design choice. They move with every generation and every number format.

**Your build's CPU.** In float32, $w = a = 4$, so $B^\star \approx 2\times$ the ridge. With a fitted ridge of 12 FLOP/byte, a 4096 × 4096 layer turns compute-bound at about $B = 25$.

```python
def critical_batch(pi, beta, D, F, w=2, a=2):
    denom = 2 * D * F / pi - a * (D + F) / beta
    if denom <= 0:
        return math.inf
    B = max(1, math.ceil(w * D * F / beta / denom))
    ok = lambda b: 2 * b * D * F / pi >= (w * D * F + a * b * (D + F)) / beta
    while not ok(B): B += 1
    while B > 1 and ok(B - 1): B -= 1
    return B

assert critical_batch(1.97e14, 8.2e11, 2**20, 2**20) == 241             # Scaling Book: B > 240
assert critical_batch(1.97e14, 8.2e11, 2**20, 2**20, w=1) == 121        # int8 weights: B > 120
assert critical_batch(H100_PI, H100_BW, 4096, 4096) == 345
assert critical_batch(H100_PI, H100_BW, 256, 256) == math.inf
assert round(667 / 2.9) == 230 and round(671 / 4.9) == 137
assert critical_batch(12 * 60e9, 60e9, 4096, 4096, w=4, a=4) == 25     # float32, ridge 12
```

## 4. Kernel fusion

**Intuition.** Running an elementwise chain op by op is like a cook who fetches one ingredient from the cellar, takes it back, then fetches the next. Fusion keeps everything on the counter. The FLOPs don't change. The trips to memory do.

Horace He's example is `x.cos().cos()`:
- **Unfused**, it reads `x`, writes `a`, reads `a` and writes the result: 4 memory passes.
- **Fused**, it reads `x` and writes the result: 2 passes.

Both are deep in the memory-bound region, so the fused kernel is about 2× faster.

**The rule** (Exercise 8). Unfused, every op reads each of its distinct inputs once and writes its output (`x * x` reads `x` once: both operands are the same bytes). Fused, the kernel reads each graph input once and writes only the tensors that must survive, while the intermediates stay in registers. For a memory-bound graph, the speedup is bounded by the ratio of the two.

**Worked example.** Take $y = \text{gelu}(x + b) + r$ with $x$, $r$ and $y$ all of size $S$, and a tiny bias $b$:
- **Unfused:** $(S + S) + (S + S) + (S + S + S) = 7S$.
- **Fused:** $x + r + y = 3S$, for a 2.3× bound.

This is also `drills.md` problem 4. A GELU fused into the matmul epilogue costs no extra memory pass at all. On its own it is a full read and write of the activation at $I \approx 0.25$ in bf16, counting one FLOP per element as `drills.md` does (even its real ~10 FLOPs per element leave it far left of the ridge).

```python
def fused_vs_unfused(ops, sizes, outputs):
    produced, inputs, unfused = set(), [], 0.0
    for out, ins in ops:
        for t in dict.fromkeys(ins):                      # x * x reads x once
            if t not in produced and t not in inputs:
                inputs.append(t)
            unfused += sizes[t]
        unfused += sizes[out]
        produced.add(out)
    fused = sum(sizes[t] for t in inputs) + sum(sizes[t] for t in outputs)
    return unfused, fused

u, f = fused_vs_unfused([("a", ["x"]), ("y", ["a"])], {"x": 1, "a": 1, "y": 1}, ["y"])
assert (u, f) == (4, 2)                                   # Horace He's cos().cos()
S = {"x": 1, "b": 0, "t1": 1, "t2": 1, "r": 1, "y": 1}
u, f = fused_vs_unfused([("t1", ["x", "b"]), ("t2", ["t1"]), ("y", ["t2", "r"])], S, ["y"])
assert (u, f) == (7, 3)
```

## 5. The decode roofline

Generating one token per sequence for a batch of $B$ sequences runs every weight matrix once. The weights are read from HBM **once per step**, shared by the whole batch. Each sequence also reads its own KV cache, the keys and values of every earlier token. With $N_p$ parameters of $w$ bytes, context length $L$ and $k$ bytes of KV cache per token:

$$W = 2N_pB,\qquad Q = wN_p + B\,L\,k,\qquad t_\text{step} = \max\!\left(\frac{W}{\pi}, \frac{Q}{\beta}\right),\qquad \text{tokens/s} = \frac{B}{t_\text{step}}.$$

The KV cache per token is $k = 2 \cdot n_\text{layers}\cdot n_\text{kv heads}\cdot d_\text{head}\cdot e$. The 2 is for keys and values, and the head count is the number of *key-value* heads, not the query heads: grouped-query attention shares each KV head between several query heads.

**Worked examples.**
- *Batch-1 decode* (`drills.md` problem 2). An 8B model has 16 GB of bf16 weights. At 3.35 TB/s that is 4.78 ms per token, about 209 tokens/s, whatever the FLOPs. Int4 weights move 4 GB, so 837 tokens/s. That is why quantization speeds up decode.
- *The KV cache* (problem 3). Llama-3-8B has 32 layers, 8 KV heads and head dimension 128, so $k = 2\cdot32\cdot8\cdot128\cdot2 = 131{,}072$ bytes, which is 128 KiB per token and 1 GiB per 8K-token sequence.
- *Capacity binds before compute.* An 80 GB H100 holding 16 GB of weights has room for 59 sequences at 8K context. A step then moves 79 GB, takes 23.7 ms, and yields about 2,490 tokens/s. That batch of 59 is far below the critical batch of 295: at long context, decode is bound by KV bandwidth and capacity. This is why GQA, KV quantization and paged attention matter (Week 23).

```python
kv = 2 * 32 * 8 * 128 * 2
assert kv == 131072 and kv * 8192 == 2**30
assert math.isclose(H100_BW / 16e9, 209.375) and math.isclose(H100_BW / 4e9, 837.5)
weights = 8.03e9 * 2
B = int((80e9 - weights) // (8192 * kv))
t = (weights + B * 8192 * kv) / H100_BW
assert B == 59 and abs(t - 0.0237) < 2e-4 and 2480 < B / t < 2500
assert 2 * 8.03e9 * B / H100_PI < t / 10          # compute is under a tenth of the memory time
```

Debug drill D2 is a capacity planner that charges the weights once *per sequence*. With that bug, batching stops paying, so the planner picks a batch of 10 and asks for 488 chips. The fixed version picks 238 (memory-capacity-bound at 2K context) and needs 11.

## 6. Inside a GPU: latency, Little's law and occupancy

**The machine** (CS149 lectures 2, 3 and 7; Scaling Book ch. 12, "What Is a GPU?"). A CPU core is a latency machine: big caches, branch prediction and out-of-order execution make one thread fast. A GPU is a throughput machine. It spends its transistors on many simple lanes and hides latency by switching between threads instead of avoiding it.

An H100 has 132 **streaming multiprocessors (SMs)**. Each SM has:
- **Four sub-partitions.** Each has a warp scheduler, a quarter of the 64K-entry register file, and a tensor core.
- **256 KB of L1/shared memory**, up to 228 KB of it usable as shared memory.

All the SMs share a 50 MB L2 and 80 GB of HBM.

Threads run in **warps** of 32 that execute one instruction together (SIMT). When a warp waits on memory, the scheduler issues from another ready warp the next cycle. TPUs and Trainium take the other road: a large systolic array, a big software-managed on-chip memory, and DMA queues that the compiler schedules ahead of time, so latency is hidden by pipelining rather than by thread switching (§10).

```
 HBM 80 GB, 3.35 TB/s  <->  L2 50 MB  <->  132 x SM
                                           +-------------------------------------------+
                                           | 4 x sub-partition:                        |
                                           |   warp scheduler | 16K regs | tensor core |
                                           | 256 KB L1 / shared memory                 |
                                           +-------------------------------------------+
```

### 6.1 Little's law

To keep a pipe full, the amount in the pipe must equal throughput × latency. That is Little's law, $L = \lambda W$. For memory:

$$\text{bytes in flight} = \beta \times \text{latency}.$$

Analogy: a highway that delivers 3.35 TB/s over a 600 ns road needs 2 MB of trucks on the road at every moment. Fewer trucks, and the warehouse idles.

**Worked example** (Exercise 3).
- Luo et al. (2024) measured 478.8 cycles of global-memory latency on an H800, about 273 ns at its 1,755 MHz clock. Under load it is longer, so assume 600 ns.
- Then $3.35\times10^{12}\times 600\times10^{-9} = 2.0$ MB must be in flight, or 15.2 KB per SM.
- A warp issuing one 16-byte load per thread has 512 bytes outstanding. That needs 30 warps per SM, nearly half of the 64 an SM can hold.
- With four independent loads per thread (instruction-level parallelism), 8 warps do it.

The Roofline paper's fallacy "The model has nothing to do with multicore" is this argument. So is CS149's "more threads hide latency".

```python
in_flight = H100_BW * 600e-9
per_sm = in_flight / 132
assert math.isclose(in_flight, 2.01e6) and round(per_sm) == 15227
assert math.ceil(per_sm / 512) == 30 and math.ceil(per_sm / 2048) == 8
assert round(478.8 / 1755e6 * 1e9) == 273
```

### 6.2 Occupancy

**Occupancy** is resident warps ÷ the maximum (64 on an H100). Four resources cap how many blocks fit on one SM, and the smallest cap wins:
- **Warps:** $\lfloor 64/\text{warps per block}\rfloor$.
- **Registers:** a warp's registers are rounded up to a multiple of 256 (CUDA Best Practices Guide §11.1.1) and must come from one sub-partition's quarter of the file. That is $\lfloor 16384 / \text{regs per warp} \rfloor$ warps per quarter, times 4.
- **Shared memory:** $\lfloor 228\text{ KB} / (\text{bytes per block} + 1\text{ KB})\rfloor$, because CUDA reserves 1 KB per block.
- **Blocks:** at most 32.

**Worked examples.**
- *Drill 12.* 128 registers per thread is 4,096 per warp, so 4 warps per quarter and 16 per SM: **25%**. Granularity doesn't change it, because 4,096 is already a multiple of 256.
- *NVIDIA's own example* (compute capability 7.0, same register file). 37 registers × 32 is 1,184, rounded up to 1,280. That gives 12 warps per quarter and 48 per SM.
  - 128-thread blocks (4 warps) fit 12 blocks: 75%.
  - 320-thread blocks (10 warps) fit only 4: 40 warps, 63%.
  - Pool the registers instead of splitting them by quarter, and you'd wrongly get 5 blocks. Exercise 7's tests catch exactly that mistake.

Occupancy is a means, not a goal. A matmul with large register tiles runs fine at low occupancy, because each warp keeps many independent loads and FMAs in flight (§6.1).

```python
def occupancy(threads, regs, smem, max_warps=64, regfile=65536, parts=4, max_blocks=32,
              smem_sm=228 * 1024, reserve=1024):
    wpb = math.ceil(threads / 32)
    rpw = math.ceil(regs * 32 / 256) * 256
    by_regs = parts * (regfile // parts // rpw)
    blocks = min(max_warps // wpb, by_regs // wpb, smem_sm // (smem + reserve), max_blocks)
    return blocks, blocks * wpb / max_warps

assert occupancy(256, 128, 0) == (2, 0.25)                                    # drill 12
assert occupancy(128, 37, 0, smem_sm=96 * 1024) == (12, 0.75)                 # NVIDIA, cc 7.0
assert occupancy(320, 37, 0, smem_sm=96 * 1024) == (4, 0.625)
assert (65536 // 1280) // 10 == 5                                             # the pooled-register mistake
```

## 7. Tile and wave quantization

A GPU matmul cuts the output into tiles, one thread block per tile. Two kinds of waste follow:
- **Tile quantization:** a dimension that isn't a multiple of the tile wastes part of the edge tiles.
- **Wave quantization:** the blocks run in **waves** of (SMs × blocks per SM), and a last wave with only a few tiles leaves most of the chip idle.

**Worked example** (NVIDIA's *Matrix Multiplication Background* guide). An A100 has 108 SMs. With 256 × 128 tiles and $M = 2304$:
- $N = 1536$ gives 9 × 12 = 108 tiles: exactly one wave.
- $N = 1544$ gives 9 × 13 = 117 tiles: two waves, the second with 9 tiles. The wave efficiency is $117/216 = 54\%$, and the guide's measured throughput roughly halves for 0.5% more work.
- On an H100, a 1024 × 1024 output in 128 × 128 tiles is 64 blocks on 132 SMs, so half the chip idles.

This is `drills.md` problem 7's answer too. Shapes like 4095 pad up to the tile size on every accelerator, which is why model dimensions are multiples of 64 or 128.

```python
def waves(M, N, tm, tn, sms):
    tiles = math.ceil(M / tm) * math.ceil(N / tn)
    w = math.ceil(tiles / sms)
    return tiles, w, tiles / (w * sms), M * N / (tiles * tm * tn)

assert waves(2304, 1536, 256, 128, 108)[:2] == (108, 1)
tiles, w, wave_eff, tile_eff = waves(2304, 1544, 256, 128, 108)
assert (tiles, w) == (117, 2) and round(wave_eff, 2) == 0.54 and round(tile_eff, 3) == 0.928
```

## 8. Tiling: the tile size is the intensity

**Intuition.** To multiply two big matrices with a small fast memory, bring a tile of $A$ and a tile of $B$ close, use each element many times, and only then fetch more. The more each fetched byte is reused, the higher the intensity.

**Derivation** (Exercise 9's output-stationary schedule). Each $t_m \times t_n$ output tile streams a $t_m \times K$ strip of $A$ and a $K \times t_n$ strip of $B$. That is $2t_mt_nK$ FLOPs for $(t_m + t_n)Ke$ bytes, so

$$I_\text{tile} = \frac{2\,t_m t_n}{e\,(t_m + t_n)}.$$

For square tiles of size $T$, $I = T/e$. Counting the one write of $C$ on an $N\times N$ problem gives $I = \frac{T/e}{1 + T/2N}$ (the test for Exercise 9 checks this).

The catch is that the tiles must fit. Three $T\times T$ bf16 tiles take $6T^2$ bytes:
- $T = 128$ needs 96 KB, and $T = 192$ needs 216 KB. Both fit in an H100's 228 KB of shared memory.
- $T = 256$ needs 384 KB, which doesn't.

So shared-memory tiling alone gives an intensity of about 64–96 FLOP/byte. A 128 × 256 tile gives 85. That is below the HBM ridge of 295. A fast H100 matmul only works because most tile loads hit the 50 MB L2, which sits between shared memory and HBM and catches the re-reads from neighboring blocks. This is the hierarchical roofline again: a kernel must clear the ridge of *every* level it reads from.

```python
for T, ai in ((128, 63.0), (192, 93.8)):
    assert abs(T / 2 / (1 + T / (2 * 4096)) - ai) < 0.05
assert 6 * 192**2 <= 228 * 1024 < 6 * 256**2
assert round(2 * 128 * 256 / (2 * (128 + 256)), 1) == 85.3 < 295
```

## 9. Fitting a roofline to your own measurements

Horace He's *Making Deep Learning Go Brrrr* splits time into three regimes:
- **compute**
- **memory bandwidth**
- **overhead**, the fixed cost of launching anything: Python, the framework, the kernel launch

The model your build fits has one parameter per regime:

$$T(W, Q) = t_0 + \max\!\left(\frac{W}{\pi}, \frac{Q}{\beta}\right).$$

**Why least squares on $\log T$.** Measured times span five orders of magnitude, from microseconds to tens of milliseconds. Squared error in seconds would let the slowest kernel decide everything. Squared error in $\log T$ counts relative error, so a 10 µs kernel that is 20% off counts as much as a 10 ms one.

**Why not just take the best point.** The "envelope" fit, $\pi = \max W/T$ and $\beta = \max Q/T$, ignores $t_0$. When overhead is a sizeable part of every measurement, it underestimates both roofs. Exercise 10's test plants a 300 µs overhead to show this. The fit is non-convex because of the max, so start from the envelope and try a few overhead guesses.

**Reading the residuals is the point.** Fit on two families that sit on the roofs (big square matmuls, big adds), then predict the rest. A held-out point well *below* its prediction means the model is missing a ceiling. Examples:
- an exp unit slower than the FMA units
- a skinny matmul that doesn't vectorize
- an extra pass over memory

A point *above* the spec roof means your counts or your timer are wrong (debug drill D1). On the M3 Pro CPU used to calibrate the build (float32, 2 threads), the fit gave 0.47–1.06 TFLOP/s and 48–99 GB/s across runs. Softmax still ran 4–11× slower than its memory roof, an in-core ceiling the experiments ask you to find.

```python
from scipy.optimize import least_squares

def fit(W, Q, T):
    logT = np.log(T)
    res = lambda th: np.log(np.exp(th[2]) + np.maximum(W / np.exp(th[0]), Q / np.exp(th[1]))) - logT
    best = min((least_squares(res, np.log([np.max(W / T), np.max(Q / T), f * T.min()])) for f in (1e-3, 0.5)),
               key=lambda r: r.cost)
    return np.exp(best.x)

n_mm, n_add = np.array([64, 128, 256, 512]), 2.0 ** np.arange(10, 23, 2)
W = np.r_[2.0 * n_mm**3, n_add]
Q = np.r_[12.0 * n_mm**2, 12.0 * n_add]                       # float32
T = 300e-6 + np.maximum(W / 1e12, Q / 100e9)                  # 1 TFLOP/s, 100 GB/s, 300 us overhead
pi, beta, t0 = fit(W, Q, T)
assert abs(pi / 1e12 - 1) < 0.01 and abs(beta / 100e9 - 1) < 0.01 and abs(t0 / 300e-6 - 1) < 0.02
assert np.max(W / T) < 0.6e12                                  # the envelope peak is off by about 2x
```

## 10. Same model, other machines: CPUs, TPUs and Trainium

**CPUs.** The roofline was invented on CPUs, and your build runs on one. A laptop CPU core has wide SIMD FMA units and deep caches, and its ridge is low: the calibration CPU's fitted ridge was 8–18 FLOP/byte, against an H100's 295. A low ridge makes peak easy to reach for dense math. The paper's §6.3.5 says the machine with the lowest ridge (the Sun T2+) was the easiest to program.

**Systolic arrays** (TPU, Trainium; `drills.md` problem 11). An $n\times n$ grid of multiply-accumulate cells holds a weight tile while activations flow through, so each weight fetched from memory is used $M$ times for $M$ streamed rows. Streaming $M$ rows takes about $M + O(n)$ cycles: the $O(n)$ is pipeline fill and drain. Utilization is roughly $M/(M + 2n)$:
- 0.4% at batch 1 on a 128 × 128 array
- 33% at $M = 128$
- 80% at $M = 1024$

Small batches waste a systolic array the same way they waste HBM bandwidth.

**Trainium's NeuronCore** splits work across engines (`drills.md` problem 10):
- the Tensor Engine, for matmuls
- the Vector Engine, for reductions such as LayerNorm
- the Scalar Engine, for elementwise functions such as exp and GELU
- GpSimd, for custom code

A softmax runs on different hardware than the matmul next to it, with its own ceiling. That is your build's exp-ceiling experiment, in silicon. Week H7 goes deeper.

```python
assert [round(M / (M + 2 * 128), 3) for M in (1, 128, 1024)] == [0.004, 0.333, 0.8]
```

## 11. Common mistakes, and how to spot them

- **Timing without synchronizing** (D1). GPU calls return as soon as the work is queued. Timing them without a synchronize measures the launch. Symptoms: time that doesn't grow with $n$, and FLOP/s above the spec sheet. Fix: synchronize before reading the clock (`roofline_bench.time_op` does), or use CUDA events (Triton's `do_bench`).
- **Charging the weights per sequence** (D2). In batched decode the weights are read once per step. If your throughput doesn't grow with batch, check this first.
- **Counting query heads in the KV cache.** With GQA, Llama-3-8B has 32 query heads but 8 KV heads, so the wrong count is 4× too big.
- **Comparing against the wrong peak.** The spec sheet lists dense and 2:4-sparse numbers (2×), and tensor-core and SIMD numbers for different dtypes. A float32 kernel on CUDA cores won't reach the bf16 tensor-core roof.
- **Measuring the cache, not memory.** A buffer that fits in L2 or the system-level cache reports bandwidth above DRAM's. Triton zeroes a 256 MB buffer before every timed run for this reason, and build experiment 1 makes you see it.
- **Forgetting overhead.** A kernel of a few microseconds is overhead-bound. Neither roof predicts it, and the three-parameter fit is what separates the regimes.
- **Chasing occupancy.** 100% occupancy isn't the goal: enough bytes in flight is (§6.1).
- **Unit slips.** TB/s versus TiB/s, and GB versus GiB. 1 GiB per 8K tokens is $2^{30}$ bytes, not $10^9$.

## 12. How this is used in practice in 2026

**Serving splits into two regimes.** Prefill (the prompt) is a big matmul over many tokens, so it is compute-bound. Decode is matrix-vector work over a KV cache, so it is bandwidth-bound. On 1 December 2026 AWS described the Trn3SR system, built on a new inference chip, Trainium3SR: Trainium3 processes the input, and Trn3SR accelerates generating the response. AWS's Trainium page says it does so with large on-chip SRAM, for the memory bandwidth decode depends on: a chip built for the slanted roof. That is prefill/decode disaggregation (DistServe, Week 23) chosen at the chip level.

**The KV cache binds at long context.** A September 2026 survey calls it "the new memory wall". For Llama-3-70B in bf16, one 128K-token sequence adds 42 GB of KV cache, which matches §5's 320 KiB per token. SLIM (July 2026) traces the serving-throughput plateau to decode attention kernels, whose intensity stays nearly constant as contexts grow.

**FLOPs alone rank models wrongly.** A December 2026 paper predicts, and then measures, a reversal. A two-stage projection with fewer FLOPs but more bytes beats a dense one on TPU v5p and loses on TPU v6e, with the crossover at machine balance $I_c^\star = F_b/Q_a$.

**Ridges move every generation.**
- AWS's P7 instances have 8 NVIDIA Rubin GPUs, each with 252 GB of HBM4 at up to 16 TB/s, and 270 PFLOP/s of dense FP4 per instance. That is a ridge of about 2,100 FLOP/byte per GPU in FP4.
- Trainium3's BF16 ridge fell to 137, and Trainium4's announced multipliers raise it again (§3).

**One roof is rarely enough.** A November 2026 study of the Apple Neural Engine found two effective bandwidths, a slow activation path and a fast weight stream, so it has two ridges. Nsight Compute ships hierarchical roofline charts for the same reason.

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **A kernel does 2 GFLOP and moves 4 GB on an H100. Lower bound, and which roof?**
   - $I = 0.5$, far left of the ridge (295).
   - $t_\text{memory} = 4\times10^9/3.35\times10^{12} = 1.19$ ms, and $t_\text{compute} = 2$ µs.
   - It is memory-bound, and at least 1.19 ms (at most 1.20 ms with no overlap).
   - To go faster, raise the intensity or move fewer bytes.
2. **Critical batch.**
   - Setting $2BDF/\pi \ge (wDF + aB(D+F))/\beta$ and letting $D, F\to\infty$ gives $B^\star = w\pi/(2\beta)$, which is $\pi/\beta$ for bf16 weights.
   - TPU v5e: $1.97\times10^{14}/8.2\times10^{11} \approx 240$. H100: about 295.
   - Finite layers need more: 345 for 4096 × 4096 on an H100.
3. **Batch-1 decode of an 8B bf16 model on an H100 is about 209 tokens/s. Why, and how do you go faster?**
   - Each token must stream all 16 GB of weights through 3.35 TB/s (4.78 ms), and the 16 GFLOP of math takes 16 µs, about 0.3% of that time.
   - Batching shares the weight read across sequences, so throughput grows almost linearly until the KV cache or the critical batch binds.
   - Lower-precision weights move fewer bytes: int4 gives 4×.
   - Speculative decoding verifies several draft tokens per weight pass.
   - Splitting the model across chips adds their bandwidths.
4. **Little's law on an H100.**
   - $3.35\text{ TB/s} \times 600\text{ ns} \approx 2$ MB in flight, about 15 KB per SM.
   - At 512 bytes per warp (one 16-byte load per thread), that is 30 warps per SM.
   - Four independent loads per thread cut it to 8 warps. ILP substitutes for occupancy.
5. **64 registers per thread and 256-thread blocks, no shared memory, on an H100.**
   - Each warp takes 2,048 registers. A 16K-register quarter holds 8 warps, so the SM holds 32 warps.
   - Each block is 8 warps, so 4 blocks fit: 32 warps, **50%**, limited by registers.
6. **Why not fit peak = max(FLOP/s) and bandwidth = max(GB/s)?**
   - That envelope ignores the fixed overhead. When $t_0$ is a sizeable fraction of every measurement, both roofs come out too low, about 2× in §9's example, and small kernels are mispredicted.
   - The three-parameter fit on $\log T$ separates overhead from the two roofs and weights every point by relative error.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (Triton `python/triton/testing.py` at `64ccfff`)</summary>

1. **How does `do_bench` choose the number of timed runs, and is the estimate biased?**
   - It runs `fn` 5 times between two events to get `estimate_ms`, then sets `n_warmup = max(1, int(warmup / estimate_ms))` and `n_repeat = max(1, int(rep / estimate_ms))`, with `warmup = 25` ms and `rep = 100` ms by default.
   - The estimate loop calls `clear_cache` before each of the 5 runs, inside the timed region. For a tiny kernel, the estimate is dominated by zeroing 256 MB, so `n_repeat` comes out far smaller than 100 ms ÷ the kernel time.
2. **Why zero a 256 MB buffer before each run, and why isn't that in the result?**
   - `get_empty_cache_for_benchmark` (in `third_party/nvidia/backend/driver.py`) allocates 256 MB, about five times an H100's 50 MB L2, and `clear_cache` calls `cache.zero_()`. That evicts the kernel's inputs, so every run reads from HBM, which is what a kernel inside a real model sees.
   - In the timed loop, `clear_cache` is enqueued *before* `start_event[i].record()`, so the zeroing isn't inside the measured interval. The stream runs in order, so the kernel can't start until the zeroing ends.
3. **What does it return, and when would you change that?**
   - The mean of the per-run event times in milliseconds (`return_mode="mean"`).
   - `quantiles=[0.5, 0.2, 0.8]` gives the median and a spread, which is robust to a few slow runs.
   - `"min"` gives the best case, which is what a roofline comparison wants on a noisy machine. Your build's best-of-3 is the same idea.
   - Nothing is synchronized per run: events are recorded on the stream, and one `synchronize()` at the end waits for all of them. That avoids D1's bug without paying a host sync per run.
4. **`get_dram_gbps`: derive it and check it.**
   - Bandwidth = memory clock × bus width × transfers per clock. The 2 is double data rate: data moves on both clock edges.
   - In code: `mem_clock_khz * bus_width * 2 / 1e6 / 8`. kHz × bits gives kbit/s, ÷1e6 gives Gbit/s, and ÷8 gives GB/s.
   - For an A100 40 GB: 1,215 MHz × 5,120 bits × 2 / 8 = 1,555 GB/s, the spec.
   - `set_gpu_clock` hard-codes the same A100 numbers: `640 * 2 * ref_mem_clock` (640 bytes = 5,120 bits) and `2 * 108 * 4 * 256 * ref_sm_clock` (108 SMs, 4 sub-cores, 256 FMAs). Those are wrong on any other GPU.
5. **`get_max_tensorcore_tflops` on an H100.**
   - It computes SMs × 4 × clock × ops per sub-core, with 512 FLOPs per sub-core per clock for fp16/bf16 on compute capability ≥ 8.
   - That is Ampere's rate: an A100 with 108 SMs at 1,410 MHz gives 312 TFLOP/s, exactly its spec.
   - Hopper's tensor cores do twice Ampere's dense math per SM per clock, so on an H100 the formula returns roughly half the 989 TFLOP/s spec.
   - Lesson: a "peak" computed by a library is a model too. Check it against the spec sheet before you divide by it.

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design outline: decode capacity for Llama-3-70B</summary>

**Prompt.** Serve Llama-3-70B in bf16 at 4K context, with at most 50 ms per output token per user and 50,000 output tokens/s in aggregate. Compare 8 × H100 nodes with Trn2 instances (16 Trainium2 chips). Size the fleet, then say what changes at 32K context.

**Requirements.**
- Per-token latency (the SLO) and aggregate throughput.
- Context-length mix.
- Availability: spread across at least two nodes per region.
- Quality: bf16 baseline. Any quantization must be evaluated.

**Model facts.**
- 70.6B parameters, so 141 GB of weights.
- 80 layers, 8 KV heads, head dimension 128. KV per token is $2\cdot80\cdot8\cdot128\cdot2 = 327{,}680$ B (320 KiB), so 1.34 GB per 4K sequence.

**Roofline per replica** (one model copy across the node's chips with tensor parallelism; bandwidths add):

| | 8 × H100 (640 GB, 26.8 TB/s) | Trn2 instance (1.5 TB, 46 TB/s) |
|---|---|---|
| KV room after weights | 499 GB, so 371 sequences | 1.36 TB, so 1,012 sequences |
| Step bytes at that batch | 141 + 371 × 1.34 = 639 GB | 141 + 1,012 × 1.34 = 1,499 GB |
| Step time (memory) | 23.8 ms | 32.6 ms |
| Step time (compute) | 6.6 ms | 13.4 ms |
| Tokens/s (ideal) | about 15,600 | about 31,000 |
| Replicas for 50K tokens/s (ideal) | 3.2 | 1.6 |

Both are memory-bound and capacity-bound, well under the 50 ms SLO. Real kernels reach perhaps 50–70% of the bandwidth roof, and tensor-parallel all-reduces add time per layer. So plan about 2× the ideal count, then measure.

**Serving.**
- Continuous batching, and a paged KV cache to avoid fragmentation.
- Prefill on separate capacity, or chunked, so long prompts don't stall decode.
- Admission control keyed on KV memory, not request count.

**Cost.** Replicas × hours × the on-demand price from each pricing page. Compare dollars per million output tokens, not dollars per hour.

**At 32K context.**
- KV per sequence grows to 10.7 GB. Batches shrink 8×, and step time is dominated by KV reads, so tokens/s per replica falls several-fold.
- Remedies: KV quantization (fp8 halves it), more chips per replica, prefix caching, and the KV-compression techniques surveyed in the 2026 "memory wall" paper.

**Risks.**
- Long-tail prompts that blow the KV budget.
- Uneven tensor-parallel communication.
- A latency SLO that a batch-capacity plan silently violates when the context grows.
- Quantization regressions that only show on long contexts.

```python
kv70 = 2 * 80 * 8 * 128 * 2
assert kv70 == 327680 and round(4096 * kv70 / 1e9, 2) == 1.34
for mem, bw, chips_pi, want_B in ((640e9, 8 * 3.35e12, 8 * 989e12, 371), (1.5e12, 46e12, 16 * 667e12, 1012)):
    Bmax = int((mem - 141.2e9) // (4096 * kv70))
    step = (141.2e9 + Bmax * 4096 * kv70) / bw
    assert Bmax == want_B and step < 0.050 and 2 * 70.6e9 * Bmax / chips_pi < step
```

</details>
