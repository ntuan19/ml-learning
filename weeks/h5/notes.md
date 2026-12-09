# Week H5 lecture notes: fast matmul and Tensor Cores

> Read these with a terminal open. Every Python block runs as is (NumPy and PyTorch on the CPU) and checks its own numbers. Exercises live in `exercises.py`; the paper guide is [papers/thunderkittens.md](../../papers/thunderkittens.md).

## 0. Learning objectives

By Sunday you can:

1. Compute, for any block and thread tiling, the global- and shared-memory traffic per output and the arithmetic intensity, and predict from them which of Boehm's kernels is memory bound (Exercise 1, Build Part A).
2. Explain bank conflicts for 4-, 8- and 16-byte accesses, derive the 128-byte swizzle, and show that it turns an 8-way `ldmatrix` conflict into none (Exercises 3–4).
3. Read a CuTe layout and an `mma.sync.m16n8k16` fragment table, and emulate a warp-level MMA lane by lane (Exercises 5–6).
4. Derive the steady-state period of an S-stage TMA pipeline, max(C, (L + C)/S), and use it to choose the number of stages (Exercise 8).
5. Write an H100 BF16 GEMM with TMA, `wgmma`, mbarriers and warp specialization that reaches at least 70% of cuBLAS at 4096 and 8192, measured honestly (Build Part B).
6. Explain the numerics of a modern GEMM: bf16 rounding, FP32 accumulation, FP8 and MX block scaling (Exercises 7 and 9).

## 1. The roofline of a GEMM, and why tiles decide everything

A matrix multiply C = AB with A of shape (M, K) and B of shape (K, N) does one multiply and one add for every triple (m, n, k): **2MNK FLOPs**. If every operand crossed the memory bus exactly once, it would move (MK + KN + MN) elements. For a square BF16 problem with N = 4096, that is

$$I_{\text{ideal}} = \frac{2N^3}{2 \cdot 3N^2} = \frac{N}{3} \approx 1365 \text{ FLOP/byte}.$$

The H100 SXM's ridge point (Week H1) is its dense BF16 peak divided by HBM bandwidth: 989.5 TFLOP/s / 3.35 TB/s ≈ 295 FLOP/byte. At 1365 FLOP/byte a GEMM is deeply compute bound. So why is writing a fast one hard?

Because no kernel reads each operand once. A thread block computes one BM × BN tile of C. For each step along K it reads a BM × BK slab of A and a BK × BN slab of B, and does 2·BM·BN·BK FLOPs with them. Its intensity, against whatever memory serves those slabs, is

$$I_{\text{tile}} = \frac{2\,BM\,BN\,BK}{(BM + BN)\,BK \cdot \text{bytes}} = \frac{2\,BM\,BN}{(BM+BN)\cdot\text{bytes}}. \tag{1}$$

The tile, not the problem, sets the intensity. For the 128 × 256 BF16 tile that this week's build uses, $I_{\text{tile}}$ = 85.3 FLOP/byte. That is far below the HBM ridge of 295. It works only because the slabs mostly come from L2, not HBM. ThunderKittens (§2.1) quotes 12 TB/s for the H100's L2, which puts the L2 ridge at 989.5 / 12 ≈ 82 FLOP/byte. A 128 × 256 tile is *just* compute bound against L2. A 128 × 128 tile (64 FLOP/byte) is not, which helps explain why the worklog's 128 × 128 kernel stalls at 69.6% of cuBLAS.

Think of a restaurant kitchen. The tensor cores are the chef, HBM is the warehouse across town, L2 is the pantry, shared memory is the counter and registers are the cutting board. The chef is so fast that the only question is whether ingredients arrive in time. Tiling is the art of putting on the counter exactly what the next few dishes need, and making each trip to the pantry feed as many dishes as possible.

Whether HBM keeps up then depends on L2 hits, that is on the **order** in which blocks run. ThunderKittens Table 3 measures a 16384³ GEMM. With a grouped block order it moves 982 GB/s of HBM traffic at 805 TFLOP/s. With plain row-major order it moves 3,070 GB/s and manages only 392 TFLOP/s. The effective HBM intensity drops from 820 to 128 FLOP/byte, below the ridge, and the GEMM becomes memory bound (§8 and drill D2).

```python
bm, bn, bf16 = 128, 256, 2
tile = 2 * bm * bn / ((bm + bn) * bf16)
assert abs(tile - 85.33) < 0.01
assert abs(989.5 / 3.35 - 295.4) < 0.1                    # HBM ridge, FLOP/byte
assert abs(989.5 / 12 - 82.5) < 0.1                       # L2 ridge (TK: 12 TB/s)
assert abs(2 * 128 * 128 / (256 * bf16) - 64) < 1e-9      # 128 x 128 tile
assert round(805e12 / 982e9) == 820 and round(392e12 / 3070e9) == 128   # TK Table 3
assert round(4096 / 3) == 1365                            # whole-problem intensity
```

## 2. The SIMT ladder: Boehm's kernels 1–6

Simon Boehm's worklog (Dec 2022, RTX A6000, 4092² FP32) climbs from 1.3% to 93.7% of cuBLAS without tensor cores. Each rung removes one bottleneck, and you can predict each gain from traffic counts (Exercise 1).

| Kernel | Idea | GFLOP/s | % cuBLAS | GMEM loads / result | SMEM loads / result |
|---|---|---|---|---|---|
| 1 | one thread per output, uncoalesced | 309 | 1.3 | 2K | 0 |
| 2 | coalesced: lanes walk a row of C | 1,987 | 8.5 | 2K (but in full sectors) | 0 |
| 3 | 32 × 32 shared-memory tiles | 2,980 | 12.8 | K/16 | 2K |
| 4 | 1-D thread tile, TM = 8 | 8,475 | 36.5 | K/32 | 9K/8 |
| 5 | 2-D thread tile, 8 × 8 | 15,972 | 68.7 | K/64 | K/4 |
| 6 | `float4` loads, transposed A slab | 18,237 | 78.4 | K/64 | K/4 |
| 10 | warp tiling (autotuned) | 21,779 | 93.7 | | |

The two count columns follow from one argument, applied twice. A block's A slab is reused by the BN outputs in its row and its B slab by the BM outputs in its column, so each output costs $K(1/BM + 1/BN)$ global loads. One level down, a thread that computes TM × TN outputs reuses each shared-memory value TN or TM times: $K(1/TM + 1/TN)$ shared loads per output.

Kernel 3 cuts global traffic 32×, yet only gains 1.5×, because now *shared memory* is the bottleneck: 2K shared loads per output means two loads per FMA. **Derivation of the 8 × 8 thread tile.** An H100 SM has 128 FP32 lanes, so it can retire 128 FMAs per clock. Its shared memory delivers 128 bytes, that is 32 floats, per clock (Luo et al. 2024, Table V). Per k-step, a thread with a TM × TN tile loads TM + TN values and does TM·TN FMAs. To keep the FMA units fed,

$$\frac{TM \cdot TN}{TM + TN} \ge \frac{128}{32} = 4 \quad\Longrightarrow\quad TM = TN = 8 \text{ is the smallest square tile that works.}$$

That is why kernel 5 uses 8 × 8. It also costs 64 accumulator registers per thread: register blocking trades registers for bandwidth. The 128 lanes are also where the 67 TFLOP/s FP32 peak comes from: 132 SMs × 128 lanes × 2 FLOPs at about 1.98 GHz.

```python
def per_result(K, BM, BN, TM=1, TN=1):
    return K * (1 / BM + 1 / BN), K * (1 / TM + 1 / TN)
K = 4096
assert per_result(K, 32, 32) == (K / 16, 2 * K)                 # kernel 3
assert per_result(K, 64, 64, 8, 1) == (K / 32, 9 * K / 8)        # kernel 4
assert per_result(K, 128, 128, 8, 8) == (K / 64, K / 4)          # kernel 5
tm = tn = 8
assert tm * tn / (tm + tn) == 128 / 32                           # FMA demand = SMEM supply
assert abs(132 * 128 * 2 * 1.98e9 / 1e12 - 66.9) < 0.1           # H100 SXM FP32 peak
```

Kernel 6 is about *instructions*, not bytes. A `float4` load moves 16 bytes in one instruction, four times fewer load instructions for the same traffic. Transposing the A slab as you store it makes the inner loop's A reads contiguous too.

## 3. Coalescing, counted in sectors

Global memory moves 32-byte **sectors**. A warp-wide load costs one sector for every distinct 32-byte chunk that any active lane touches (Exercise 2). In kernel 1, `threadIdx.x` walks the *rows* of C, so the 32 lanes read one float each from 32 different rows of A: 32 sectors for 128 useful bytes, an efficiency of 12.5%. Kernel 2 only swaps which index is `threadIdx.x`. Then the lanes read 32 consecutive floats of B, 4 sectors at 100%, while all lanes share a single A element (a broadcast). That one change is a 6.4× speedup. You met this in Week H4; this week it is the reason TMA exists (§7).

## 4. Shared memory: banks, phases and swizzles

Shared memory has 32 **banks**. Successive 4-byte words go to successive banks, so word w lives in bank w mod 32, and each bank serves one distinct word per cycle. Lanes reading the *same* word share it (broadcast). Lanes reading different words in the same bank are serialized. A request that needs n passes is an **n-way conflict** and costs n *wavefronts* (CUDA Programming Guide §2.3.4.2).

The guide states the rule for 32-bit accesses. For wider ones, the working model, which TK's Figure 4 and the `ldmatrix` instruction both follow, is that the warp is split into **phases**. 64-bit accesses go in two phases of 16 lanes and 128-bit accesses in four phases of 8 lanes. Each phase moves at most 128 bytes, one word per bank (Exercise 4).

**The worked example (TK Fig. 4).** A 16 × 64 BF16 tile stored row-major has 128-byte rows. `ldmatrix` loads the tensor-core layout as 8 × 8 matrices. Each phase reads one 16-byte chunk from each of 8 consecutive rows: byte offsets $128r + 16c$ for r = 0…7. Every row starts at bank 0, so all 8 chunks land in banks 4c…4c+3: an **8-way conflict**, 8 wavefronts where 1 would do.

Two fixes exist. **Padding** each row by 16 bytes shifts row r by 4r banks and removes the conflict. But TMA and `wgmma` can't describe padded layouts, which is what TK means by "poor hardware support". **Swizzling** keeps the tile dense and permutes the 16-byte chunks within each row instead:

$$\text{addr}' = \text{addr} \oplus \Big(\big((\text{addr} \bmod 8S) \gg 7\big) \ll 4\Big), \qquad S \in \{32, 64, 128\} \text{ bytes.} \tag{TK App. C}$$

In words: take the 128-byte row index, modulo the pattern period of 8S bytes, and XOR it into the 16-byte chunk index. With S = 128, row r's chunk c moves to chunk $c \oplus (r \bmod 8)$. The 8 rows of a phase then hit 8 different chunks, and so 8 different bank groups: **no conflict**. The 64-byte swizzle XORs with r mod 4, so rows r and r + 4 still collide (2-way). The 32-byte swizzle XORs with r mod 2 (4-way). Bits 0–3 never change, so every 16-byte vector stays contiguous. And because XOR undoes itself, the same function maps logical to physical and back.

This is exactly CuTe's `Swizzle<B, M, S>` applied to byte offsets. It keeps the low M = 4 bits, and XORs the B bits starting at bit M + S = 7 into the B bits starting at bit 4: `Swizzle<3,4,3>` for 128 bytes, `<2,4,3>` for 64 and `<1,4,3>` for 32. The TMA documentation draws the same map as `smem[y][((y + offset) % 8) ^ x]` for 16-byte chunk x of 128-byte line y. The pattern repeats every 1024, 512 or 256 bytes. Align each tile to that period, or the TMA and your `wgmma` descriptor will disagree about which row is row 0. ThunderKittens picks the largest swizzle the tile width allows: 128 bytes when rows are at least 64 BF16 wide, 64 bytes at 32, and 32 bytes at 16.

```python
import numpy as np
def swz(a, S): return a ^ (((a % (8 * S)) >> 7) << 4)
def phase_wavefronts(byte_addrs):            # one phase of 16-byte accesses
    words = np.unique((np.asarray(byte_addrs)[:, None] // 4 + np.arange(4)).ravel())
    return np.bincount(words % 32, minlength=32).max()
r = np.arange(8)
for c in range(8):                           # every 16-byte column chunk of the tile
    a = 128 * r + 16 * c
    assert phase_wavefronts(a) == 8                          # row-major: 8-way
    assert phase_wavefronts(swz(a, 128)) == 1                # 128B swizzle: none
    assert phase_wavefronts(swz(a, 64)) == 2                 # 64B: 2-way
    assert phase_wavefronts(swz(a, 32)) == 4                 # 32B: 4-way
    assert phase_wavefronts(128 * r + 16 * r + 16 * c) == 1  # padding by 16 B also works
off = np.arange(1024)
assert (np.sort(swz(off, 128)) == off).all() and (swz(swz(off, 128), 128) == off).all()
```

## 5. Layouts: CuTe in one page

Every structure in this week (a swizzled tile, a fragment, a block's share of C) is a map from logical coordinates to offsets. CuTe, the layout library under CUTLASS 3 and 4, makes these maps first-class. A **layout** is a shape with a congruent stride, written `shape:stride`; it may be nested. The offset of a coordinate is its inner product with the stride. A 1-D index is turned into a coordinate **colexicographically**: the leftmost mode varies fastest, like column-major order.

Take CuTe's own example, `(3,(2,3)):(3,(12,1))`. Index 16 is the coordinate (1, (1, 2)), because 16 = 1 + 3·(1 + 2·2). Its offset is 1·3 + 1·12 + 2·1 = 17. `(2,4):(1,2)` is a column-major 2 × 4 matrix and `(2,4):(4,1)` a row-major one. Both have 8 elements, but as functions of the 1-D index only the first equals `8:1`.

**Coalesce** simplifies a layout without changing it as a function of the 1-D index. Flatten it, drop size-1 modes, and merge neighbours `s0:d0` and `s1:d1` whenever d1 = s0·d0. So `(2,(1,6)):(1,(6,2))` becomes `12:1`, while `(2,4):(4,1)` can't be merged. Exercise 5 implements both, and its tests check that coalescing never changes a layout's offsets. The payoff comes later: in CuTe a swizzled shared-memory tile is a layout composed with a `Swizzle`, and a tensor-core fragment is a "thread-value" layout. So the bugs of §4 and §6 become type errors instead of silent corruption.

```python
import numpy as np
def offsets(shape, stride):
    flat = lambda t: sum((flat(x) for x in t), []) if isinstance(t, tuple) else [t]
    s, d = flat(shape), flat(stride)
    i, out = np.arange(int(np.prod(s))), 0
    for si, di in zip(s, d):
        out, i = out + (i % si) * di, i // si
    return out
assert offsets((3, (2, 3)), (3, (12, 1)))[16] == 17
assert (offsets((2, (1, 6)), (1, (6, 2))) == np.arange(12)).all()      # = 12:1
assert (offsets((2, 4), (4, 1)) == [0, 4, 1, 5, 2, 6, 3, 7]).all()      # not 8:1
```

## 6. Tensor cores, generation by generation

A tensor core computes a small matrix product D = A·B + C in one instruction. What changes from generation to generation is the *shape*, *who issues it*, and *where the operands live*.

| GPU | Instruction | Issued by | A, B from | Accumulator in |
|---|---|---|---|---|
| Volta, Turing, Ampere, Ada | `mma.sync` (Ampere: m16n8k16 for BF16) | one warp, synchronously | registers (from Turing on, loaded with `ldmatrix`) | registers |
| Hopper (H100) | `wgmma.mma_async` (m64nNk16, N up to 256) | one **warpgroup** (4 contiguous warps, 128 threads), asynchronously | shared memory via descriptors (A may be in registers) | registers |
| Blackwell (B200) | `tcgen05.mma` | **one thread**, asynchronously; can span 2 CTAs (`cta_group::2`) | shared memory | **Tensor Memory**: 128 rows × 512 columns of 32-bit cells per CTA |

Use the instruction that matches the chip. On an H800 PCIe, Luo et al. measure `mma.sync` at an average of 62.9% of the dense FP16 peak (Table VII). `wgmma.m64n256k16` (FP16 in, FP32 accumulate) reaches 728.5 TFLOP/s of 756.5 with zero-filled inputs, but only 665.4 with random inputs (Table VIII). The difference is power: random bits toggle more transistors, and the 350 W card lowers its clock. Benchmark with random data.

**Fragments.** With `mma.sync` you must know which lane holds which element. For m16n8k16 with BF16 inputs, let groupID = lane >> 2 and t = lane mod 4. Register $a_i$ of a lane holds A[row, col] with row = groupID (+8 for i ∈ {2, 3, 6, 7}) and col = 2t + (i & 1) (+8 for i ≥ 4) (PTX ISA §9.7.16.5.8). Lane 0 holds A[0,0], A[0,1], A[8,0], A[8,1], A[0,8], A[0,9], A[8,8], A[8,9]. Each lane owns two 2-element pieces of rows g and g + 8, so a warp covers the 16 × 16 tile exactly once. `wgmma` hides this behind shared-memory descriptors for A and B, but its accumulator fragment, which you must write back to C, follows the same pattern, repeated over the warpgroup and N. Exercise 6 emulates a warp MMA from these tables.

**Numerics.** BF16 keeps FP32's 8 exponent bits and 7 fraction bits. Rounding to nearest even is "add 0x7FFF plus the last kept bit, then truncate" (Exercise 7). Tensor cores multiply BF16 inputs exactly and accumulate in FP32. Rounding the FP32 result to BF16 is then the only real error, about 1.7e-3 in relative Frobenius norm. If you accumulate in BF16 instead, the error grows by 10× or more:

```python
import torch
torch.manual_seed(0)
def rel(a, b): return (torch.linalg.norm(a.double() - b.double()) / torch.linalg.norm(b.double())).item()
A, B = torch.randn(128, 4096).bfloat16(), torch.randn(128, 4096).bfloat16()
ref = A.double() @ B.double().T
good = (A.float() @ B.float().T).bfloat16()               # FP32 accumulate, round once
acc = torch.zeros(128, 128, dtype=torch.bfloat16)
for k0 in range(0, 4096, 16):                              # BF16 accumulator, one k16 step at a time
    acc = (acc.float() + A[:, k0:k0 + 16].float() @ B[:, k0:k0 + 16].float().T).bfloat16()
assert 1.4e-3 < rel(good, ref) < 2.0e-3
assert rel(acc, ref) > 10 * rel(good, ref)
```

## 7. Feeding the tensor cores: TMA, mbarriers and the pipeline

One k-step of a 128 × 256 tile with BK = 64 is 4.2 MFLOP, about 0.56 µs of one SM's tensor cores at peak (989.5 TFLOP/s over 132 SMs). In that time the SM must also receive the next 48 KB of A and B, from a memory system whose latency on an idle chip is already 263 cycles for L2 and 479 for HBM (Luo et al., Table IV), and much longer under load. The tensor cores idle unless the next tiles are already in flight.

**TMA** (the Tensor Memory Accelerator) is a copy engine in each SM. One thread hands it a *tensor map*, which describes the global tensor's shape, strides, box size, swizzle mode and out-of-bounds behaviour, plus box coordinates. The TMA then moves the whole box into shared memory, swizzled, while the threads do other work. Out-of-bounds elements are filled with zeros, which is why TMA kernels don't have the K-tail bug of drill D1. Completion is tracked by an **mbarrier** in shared memory. The consumer waits until the barrier has seen the expected number of bytes (`expect_tx`). Within a cluster of blocks, one TMA load can be **multicast** into several SMs' shared memory, which halves L2 traffic for a shared operand.

**The pipeline.** Give the block S shared-memory stages. A **producer** warpgroup issues TMA loads into free stages. **Consumer** warpgroups wait on each stage's "full" barrier, run their `wgmma`s, and arrive on its "empty" barrier, which hands the stage back to the producer. Let L be the load latency and C the compute time per k-tile. Tile i can't start loading until tile i − S has been consumed:

$$s_i = f_{i-S}, \qquad c_i = \max(s_i + L,\ f_{i-1}), \qquad f_i = c_i + C.$$

**Derivation of the period.** In steady state either the consumer never waits, and tiles finish every C, or it always waits for data. In the second case $c_i = s_i + L = f_{i-S} + L$, so $f_i = f_{i-S} + L + C$: every S tiles take L + C, a period of (L + C)/S. The consumer can never go faster than C, so

$$T_{\text{period}} = \max\Big(C,\ \frac{L + C}{S}\Big), \qquad \text{and } S \ge 1 + L/C \text{ stages hide the latency.} \tag{2}$$

ThunderKittens Table 1 measures a 4096 GEMM with 1, 2, 3 and 4 stages at 260, 484, 683 and 760 TFLOP/s. That is speedups of 1.86, 2.63 and 2.92 over one stage, close to the 2, 3, 3 that (2) predicts for L ≈ 2C. So you need at least three stages, and a fourth buys slack for jitter. Exercise 8 simulates the schedule.

```python
def period(L, C, S): return max(C, (L + C) / S)
tk = {1: 260, 2: 484, 3: 683, 4: 760}
speedup = {s: tk[s] / tk[1] for s in tk}
model = {s: period(2, 1, 1) / period(2, 1, s) for s in tk}
assert model == {1: 1.0, 2: 2.0, 3: 3.0, 4: 3.0}
assert all(abs(speedup[s] - model[s]) / model[s] < 0.13 for s in tk)
```

**Warp specialization and registers.** The producer needs almost no registers and the consumers need many: a 64 × 256 FP32 accumulator per warpgroup is 16,384 floats over 128 threads, 128 registers per thread before addresses and loop counters. Hopper's `setmaxnreg` moves registers between warpgroups at run time. ThunderKittens' H100 GEMM gives its producer 40 and its two consumers 232 each: 128 × 40 + 256 × 232 = 64,512 of the SM's 65,536 registers. One block of 384 threads fills the SM, and the parallelism comes from asynchrony, not from many resident warps.

## 8. Scheduling the grid: waves, persistence, rasterization, Stream-K

An H100 SXM has 132 SMs, and a big GEMM kernel fits one block per SM. Launch 133 tiles and the 133rd runs alone in a second **wave**: 133/(2·132) = 50.4% utilization (TK §3.3). At 4096 with 128 × 256 tiles there are 32 · 16 = 512 tiles, 3.88 waves, so the last wave is 88% full and the kernel loses about 3%.

A **persistent kernel** launches exactly one block per SM and loops over tiles. That removes launch and prologue costs, and lets a block overlap one tile's epilogue (storing C) with the next tile's loads. TK Table 2 shows the gain is largest when K is small, where fixed costs matter: at M = N = 4096, persistent launches win by 16% at K = 64 and by 6% at K = 1024.

**Rasterization** decides which tiles run at the same time, and so how much of A and B is in L2. Row-major order sweeps one row of tiles across all of B before reusing it. **Grouped** order walks GROUP_M row-blocks down before moving right, so a wave touches a compact square of tiles (TK's {8, N, M/8}, Triton's `GROUP_SIZE_M`). Drill D2 is the classic bug in that formula: the last group is shorter than GROUP_M when the row-block count isn't a multiple of it.

**Stream-K** (Osama et al. 2023) fixes wave quantization differently. It lays all tiles' K-iterations end to end and gives every SM an equal contiguous share. Tiles cut between SMs are finished by a **fixup**: partial accumulators are written to a workspace and summed. Split-K is the coarse version, which cuts every tile into the same number of K pieces. Exercise 10 builds the partition. 133 tiles of 64 iterations on 132 SMs give every SM 64 or 65 iterations and need 63 fixups.

```python
import math
assert round(133 / (2 * 132), 3) == 0.504
tiles = (4096 // 128) * (4096 // 256)
assert tiles == 512 and round(tiles / 132, 2) == 3.88 and round(tiles / (4 * 132), 2) == 0.97
total, sms = 133 * 64, 132
base, extra = divmod(total, sms)
assert (base, extra) == (64, 64)
cuts = [sum(base + (w < extra) for w in range(j)) for j in range(1, sms)]
assert sum(1 for c in cuts if c % 64) == 63                 # cuts inside a tile = fixups
assert abs((108 - 93) / 93 - 0.16) < 0.01 and abs((600 - 565) / 565 - 0.06) < 0.01   # TK Table 2
```

## 9. Low precision: FP8 and MX block scaling

FP8 E4M3 has 3 fraction bits, a largest value of 448 and a smallest subnormal of 2⁻⁹. Hopper's FP8 tensor cores run at twice the BF16 rate. Luo et al. measure about 1,448 TFLOP/s for FP8 `wgmma` on the H800. Every FP8 tensor needs a **scale** to bring its values into range, and the question is how many values share one scale.

With **per-tensor** scaling, a single outlier pushes the scale up, and ordinary values fall into E4M3's coarse subnormal range. Its wide range (from 2⁻⁹ to 448, about 2^17.8) hides this for moderate outliers, but not for large ones. **MX block scaling** (the OCP Microscaling spec v1.0, 2023) gives every block of 32 values its own power-of-two scale, stored as an 8-bit exponent (E8M0). For each block, the shared exponent is ⌊log₂ max|Vᵢ|⌋ − 8, where 8 is the exponent of E4M3's largest power of two (256). Each value is divided by 2^exp and rounded to E4M3, and anything beyond ±448 is clamped (§6.3). A block dot product multiplies the two blocks' scales once and sums the E4M3 products inside (§6.1). Blackwell's tensor cores apply these scales in hardware (`tcgen05.mma` with block-scaled kinds), so the format is now a hardware feature, not a software trick.

```python
import numpy as np, torch
rng = np.random.default_rng(6)
A = rng.standard_normal((64, 256)).astype(np.float32)
def per_tensor(x):
    s = np.abs(x).max() / 448
    return torch.from_numpy(x / s).to(torch.float8_e4m3fn).float().numpy() * s
def mx(x):
    xb = x.reshape(x.shape[0], -1, 32)
    e = np.floor(np.log2(np.abs(xb).max(-1, keepdims=True))) - 8
    p = torch.from_numpy((xb / 2.0 ** e).astype(np.float32)).to(torch.float8_e4m3fn).float().numpy()
    return (p * 2.0 ** e).reshape(x.shape)
def err(q, x, cols): return np.linalg.norm((q - x)[:, cols]) / np.linalg.norm(x[:, cols])
clean = slice(32, 256)                         # the blocks without the outlier channel
for factor, pt_lo, pt_hi in ((2e3, 0.02, 0.035), (1e5, 0.2, 0.3)):
    X = A.copy(); X[:, 7] *= factor
    assert err(mx(X), X, clean) < 0.03               # MX: unaffected
    assert pt_lo < err(per_tensor(X), X, clean) < pt_hi
```

With a 2000× outlier channel, per-tensor FP8 is as accurate as MX (2.6% against 2.9%). With a 10⁵× outlier, per-tensor error on the ordinary values jumps to 25% while MX stays at 2.9%. Accumulation matters as much as scaling. DeepSeek-V3 (§3.3.2) found that the H800's FP8 tensor cores accumulate with only about 14 bits of precision. Its fix copies partial sums to FP32 registers every N_C = 128 elements of K, which is a pipeline design problem of exactly the kind in §7.

## 10. Measuring honestly

A GEMM benchmark is easy to get wrong in ways that flatter you. Here are the traps, and what the build harness does about each:

- **Warm caches.** At 2048² BF16, A, B and C total 24 MB and fit in the 50 MB L2, so back-to-back calls never touch HBM. Zero a buffer of at least 2 × L2 before each timed call (ThunderKittens' benchmark rotates among copies of the inputs instead).
- **Host timers and launch overhead.** Time on the GPU with CUDA events around the call only, and synchronize once at the end. The educational ThunderKittens launcher times one call with a host clock, which is fine for a smoke test but not for a number.
- **Setup inside the timer.** MIT's Lab 10 harness calls `cublasCreate` inside each timed cuBLAS call, which charges cuBLAS for handle creation. Our harness calls `torch.matmul`, which reuses a cached handle.
- **The wrong FLOP count.** 2MNK, not MNK. `evaluate.py` recomputes TFLOP/s from your median time.
- **TF32.** On Ampere and later, an FP32 matmul may silently use TF32 tensor cores, with about 3e-4 relative error instead of 1e-6. Set `torch.backends.cuda.matmul.fp32_precision = "ieee"` (or `allow_tf32 = False`). The harness also checks the error, because flags can lie.
- **Power and clocks.** Zero inputs run 9% faster than random ones (Luo et al.), the worklog's final kernel becomes power-bound at large N, and clocks drift as the card heats. Use random inputs, take the median of many runs, and time cuBLAS in the same session.
- **A broken baseline.** A cuBLAS number far below published values (716 at 4096 on the worklog's H100) means your baseline is wrong, not that your kernel is good. `evaluate.py` rejects a cuBLAS outside [0.5, 1.0] × peak.

```python
import torch
torch.manual_seed(0)
A, B = torch.randn(64, 4096), torch.randn(4096, 64)
ref = A.double() @ B.double()
def tf32(x):                                           # round to 10 fraction bits, nearest even
    i = x.view(torch.int32)
    return ((i + 0xFFF + ((i >> 13) & 1)) & ~0x1FFF).view(torch.float32)
rel = lambda c: (torch.linalg.norm(c.double() - ref) / torch.linalg.norm(ref)).item()
assert rel(A @ B) < 1e-5 and 2e-4 < rel(tf32(A).double() @ tf32(B).double()) < 4e-4
assert 2 * 2048 ** 2 * 3 / 2 ** 20 == 24.0                  # MB: 2048^2 bf16 A, B, C
```

## 11. Common mistakes, and how to spot them

- **Unguarded tails** (drill D1). A kernel that is exact at 4096 and wrong at K = 1000 has stale data in the last k-slab. Zero-fill out-of-bounds loads (TMA does this for you), and test sizes that are not multiples of any tile.
- **The short last group** (drill D2). Zero blocks in a corner of C, only for some M, point at the tile scheduler. Check that the tile order is a permutation before you check any math.
- **Swizzle mismatch.** The TMA tensor map, the `wgmma` descriptor and your epilogue must all agree on the swizzle mode and the 1024-byte alignment. Symptom: errors in a regular pattern of 16-byte columns.
- **mbarrier phase bugs.** Each stage's barrier flips phase every time it is reused. Waiting on the wrong parity either deadlocks or reads a stage before it lands. Make the error deterministic by testing with one stage, then two.
- **Register spills.** A consumer that spills its accumulator to local memory loses half its speed. `-Xptxas -v` prints the spill bytes: they must be 0.
- **Too few stages, or too small a tile.** Eq. (1) and (2) give the minimums. The worklog's two regressions are instructive. A 128 × 256 tile with one consumer warpgroup fell to 123 TFLOP/s because it ran out of registers. Its first persistent kernel fell to 400 because its schedule had the SMs working on tiles far apart in C at the same time, so they shared nothing in L2.

## 12. How this is used in practice in 2026

You will rarely write a GEMM from scratch at work, but everything above is how the libraries you call are built, and how you choose among them. cuBLAS and cuBLASLt pick a kernel per shape with heuristics. CUTLASS 4 exposes the same building blocks (CuTe layouts, TMA, `wgmma` and `tcgen05` atoms) in C++ and in the Python CuTe DSL. ThunderKittens 2.0 added Blackwell support, with MXFP8 and NVFP4, and dropped active Ampere support. CUTLASS 4.8 and 4.9 added the first Rubin kernels. Research has moved to what the next chip changes. Power, not FLOPs, now bounds a GEMM, and a power-aware cost model beats cuBLAS by 5–7% on B200 and H100 NVL. TMA isn't always the right copy engine. And warp-specialized kernels are now formally verified for races. See the README's 🆕 section for sources.

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **Why does a 128 × 256 BF16 tile reach near peak when the HBM ridge is 295 FLOP/byte and the tile's intensity is only 85?** Eq. (1) measures intensity against whatever serves the slabs. With a good block order most slabs come from L2, whose ridge is about 82 FLOP/byte (12 TB/s), so the tile is just compute bound. HBM then sees each operand only a few times. TK Table 3 measures an effective 820 FLOP/byte against HBM with grouped order, against 128 with row-major.
2. **What is a bank conflict, and how does the 128-byte swizzle remove the 8-way conflict of `ldmatrix` on 128-byte rows?** Lanes in one phase that read different words of the same bank are serialized. On 128-byte rows, 8 rows' copies of the same 16-byte chunk all start in the same banks. The swizzle XORs the row index (mod 8) into the chunk index, so the 8 rows of a phase read 8 different chunks, which cover all 32 banks once.
3. **Why is `wgmma` faster than `mma.sync` on H100?** It is issued by a whole warpgroup and works on m64nNk16 tiles (N up to 256), reads A and B straight from shared memory, and runs asynchronously. So the tensor cores are fed without register-file traffic, and the warps can overlap other work. Luo et al. measure `mma.sync` at 62.9% of peak and `wgmma` at up to 96% (zero inputs).
4. **How many pipeline stages do you need if a load takes twice as long as a k-tile's compute?** S ≥ 1 + L/C = 3 (Eq. 2). TK Table 1 agrees: one stage gives 260 TFLOP/s, three give 683 and four 760, the fourth buying slack.
5. **Why does 133 tiles on 132 SMs run at half speed, and name two fixes.** The 133rd tile runs alone in a second wave: 133/264 = 50.4% utilization. Fixes: a tile shape that gives a multiple of 132 tiles (or many waves), Stream-K or split-K, which divide the K-iterations evenly across SMs, or a persistent kernel with a smarter tile schedule.
6. **What error should a correct BF16 GEMM with FP32 accumulation have against an FP32 reference, and what does an error of 2e-2 tell you?** About 1.7e-3 relative Frobenius error, which is the cost of rounding the output to BF16. An error near 2e-2 means the accumulation happened in BF16, or a precision step was lost. An error near 1 means a layout bug.
</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (ThunderKittens `bf16_h100_gemm.cu` at `67845f5`)</summary>

1. **Tile order.** With M = N = 4096, M_BLOCK = 2 and N_BLOCK = 4 (128 × 256 tiles) and SUPER_M = 8: Rblocks = 32, Cblocks = 16, super_rows = 32, final_rows = 0, super_repeat = 128. task_id 0 → row-block 0, column-block 0; task 1 → (1, 0); task 8 → (0, 1). The `else if` branch handles a short last group with `final_rows` as its height, which is exactly the fix for drill D2. Task ids past the end set `num_iters = -1`, so the persistent loop stops.
2. **Registers.** The block has one producer warpgroup and two consumer warpgroups, 384 threads. The producer drops to 40 registers and each consumer rises to 232: 128 × 40 + 256 × 232 = 64,512 ≤ 65,536. Each consumer warp holds `rt_fl<16, 256>`, so each consumer warpgroup holds 64 × 256 FP32 values, 128 registers per thread. The remaining ~100 registers hold addresses, loop state and the epilogue's conversions. Without the producer's donation the consumers would be capped at 65,536 / 384 = 170 registers, and they would spill.
3. **Shared memory.** One input stage is 2 + 4 tiles of 64 × 64 BF16 = 48 KB, so 4 stages take 192 KB. The finish block (2 × 4 tiles) takes 64 KB, 256 KB in total, more than the 227 KB available. `lcf.cuh` places the finish block over the tail of the input ring (`FINISH_BLOCK_OFFSET`). During the epilogue the producer may only prefetch the next tile into the stages that don't overlap (`SAFE_STAGES_BETWEEN_BLOCKS`, which works out to 3).
4. **The hard-coded 132.** On a 114-SM part (the H800 PCIe in Luo et al.), 132 persistent blocks can't all be resident with one block per SM. 18 of them start only after others finish their whole tile lists, which roughly doubles the run time. Query `cudaDevAttrMultiProcessorCount` and launch that many blocks.
5. **Benchmark method.** `run_benchmark` sleeps 500 ms between configurations so the clocks recover. It rotates among enough copies of A, B and C to touch more than 3 × L2, so each call starts cold. It runs 5 warm-ups, then times 10 back-to-back calls between one pair of events and reports the mean. The educational `launch.cu` times a single call with a host clock and checks with an absolute tolerance of 0.2. Back-to-back timing hides launch gaps (good for a throughput number), but a mean hides outliers that a per-call median exposes.
</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design outline: a GEMM backend for LLM inference on H100 and B200</summary>

- **Requirements.** Serve a dense or MoE LLM: prefill GEMMs (M = tokens in the batch, thousands) and decode GEMMs (M = batch size, 1–256), at P99 latency targets, on H100 now and B200 next. Accuracy within a fixed tolerance of a BF16 reference on an evaluation set.
- **Data (the shapes).** Log the real (M, N, K, dtype, layout) distribution from production traces: per layer, per phase, per batch size. A few dozen shapes cover most FLOPs. Decode GEMMs are memory bound (intensity ≈ 2M/bytes for small M), so they need bandwidth, not tensor-core tricks.
- **Model (the kernels).** Large-M prefill: warp-specialized persistent kernels with 128 × 256 tiles, grouped rasterization and 2-CTA clusters. Small-M decode: split-K or Stream-K, narrow tiles and fused dequantization of FP8 or FP4 weights. Expert GEMMs: grouped GEMM. Sources: cuBLASLt, CUTLASS 4 or CuTe DSL kernels, and in-house ThunderKittens or Triton kernels.
- **Training (tuning and selection).** Autotune offline per (shape bucket, GPU SKU, driver), store a selection table, and fall back to cuBLASLt heuristics for unseen shapes. Learned selectors (for example, hardware-aware features for CUTLASS kernel selection) cut regret further. Re-tune when the driver or CUDA version changes.
- **Evaluation.** Numerics: relative error against an FP32 reference per shape, plus model-level accuracy for FP8 and MX paths (outlier channels!). Performance: cold-L2 medians, random inputs, under realistic power (the full model running, not one kernel). Regression tests in CI on each GPU type.
- **Serving.** Kernel choice must be deterministic per shape. Use CUDA graphs to remove launch overhead in decode, pre-pad shapes to buckets, and fuse epilogues (bias, activation, quantization) into the GEMM.
- **Cost.** Throughput per dollar: FP8 doubles tensor throughput on H100 and block-scaled FP4 again on B200, while the power cap, not peak FLOPs, often sets the real clock. Time spent tuning trades against a few percent of fleet cost.
- **Risks.** Silent numerical regressions (TF32 or reduced-precision split-K reductions), races in warp-specialized kernels (formal tools such as SentryWard, plus `compute-sanitizer`), SKU differences (114- versus 132-SM parts, hard-coded grid sizes), and vendor-library updates that change kernel choice.
</details>
