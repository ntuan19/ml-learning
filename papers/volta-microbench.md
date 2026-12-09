# Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking

**Zhe Jia, Marco Maggioni, Benjamin Staiger, Daniele P. Scarpazza (Citadel), technical report, 2018** · [arXiv:1804.06826](https://arxiv.org/abs/1804.06826) · Week [h4](../weeks/h4/README.md) · Exercise: `weeks/h4/exercises.py` #8 (`register_bank_conflicts`)

> **Why it matters:** NVIDIA documents the programming model but not the machine underneath it. This report measures the machine: cache sizes and latencies, shared-memory banks, the register file's banks, the instruction encoding, and how many threads you need to keep an SM busy. Every number you will use to reason about a kernel this week has a source like this one behind it.

## Reading map (~1.5 h)

Section numbers and titles are copied from the report (66 PDF pages; page numbers are from its table of contents). The report has no numbered equations, so the equations below are tagged by section, figure or table, as the course does for papers like this.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Summary | Read | What was measured and on which boards (V100 against P100, P4, M60 and K80). |
| §1 Why these details matter (p. 5) | **Read closely** | The motivating example: an 8×8 register-tiled matmul inner loop, its register bank conflicts, and a rewrite that gains 15.4%. Exercise 8 re-derives it. |
| §2.1 Control information | Read | The reuse flags, wait and read/write barriers, yield and stall fields that ride with every Volta instruction. You need the reuse flags for Exercise 8. |
| §2.2 Scheduler | Read | scheduler id = warp id % 4, and why a block needs at least 128 threads (Table 2.1). |
| §2.3 Instruction encoding | Skim | 128-bit instructions with the control bits inside, and the opcode in the low bits. |
| §3 intro and Table 3.1 | **Study** | One table with the geometry and latency of every level, for five GPUs. Keep it open all week. |
| §3.1 L1 data cache (3.1.1, 3.1.2) | Read | Figure 3.2: 28-cycle L1 hit, about 193 for an L2 hit, 375 for an L2 miss with a TLB hit, 1029 with a TLB miss; how a pointer chase measures it. |
| §3.2 L2 cache, §3.3 Instruction caches, §3.4 Constant memory and cache | Skim | Useful later; not needed for this week's exercises. |
| §3.5 Register banks (p. 30) | **Read closely** | Two 64-bit banks, bank = index mod 2, and Figure 3.8's sweep of `FFMA R6, R97, R99, RX`. |
| §3.6 Shared memory | Read | Figure 3.9: latency grows with the number of lanes hitting one bank; Figure 3.10: theoretical vs measured bandwidth. |
| §3.7 Global memory | Read | Figure 3.11 and Table 3.1: 750 of 900 GiB/s on V100 (83.3%). |
| §3.8 TLBs | Skim | Coverage per level; matters for huge, sparse access patterns. |
| §4.1 Native instructions | Read Table 4.1 | FFMA latency: 4 cycles on Volta, 6 on Pascal. |
| §4.2 Atomic operations | Skim | |
| §4.3 Tensor cores | Skim | Preview for Week H5. |
| §4.4 Floating-point performance | Skim | |
| §5 Volta boards with NVIDIA NVLink support (5.1–5.3) | Skip | Multi-GPU links: Week H7 territory. |
| §6 Conclusions | Read | One page. |

## The key idea in plain English

A GPU is a machine with many small, undocumented rules, and each rule costs cycles when you break it. The authors write tiny programs (microbenchmarks), each of which breaks exactly one rule on purpose, and time them. A pointer chase, where every load's address comes from the previous load, exposes one level's latency at a time. A sweep of one register index exposes the register banks. Two warps placed on chosen schedulers expose the SM's four processing blocks. It is like learning a building's plumbing by opening one tap at a time and timing how long the water takes. The payoff is in §1: once you know that Volta's register file has two 64-bit banks and that an FFMA stalls only when all three sources sit in one bank, you can rename registers in the machine code and get 15.4% more out of the same matmul loop.

## Key equations

The bank of a register on Volta, and on Pascal and Maxwell (4 banks of 32 bits):

$$\mathrm{bank}(R_n) = n \bmod 2 \quad\text{(Volta)},\qquad \mathrm{bank}(R_n) = n \bmod 4 \quad\text{(Pascal, Maxwell)}\tag{§3.5}$$

The report states the Volta rule. The Maxwell rule ("the register number modulo 4") is from the maxas SGEMM write-up the report builds on ([maxas wiki](https://github.com/NervanaSystems/maxas/wiki/SGEMM)).

The cost model the course uses for Exercise 8, which turns §1's and §3.5's sentences into arithmetic:

$$\text{extra cycles} = \max_{b}\left\lceil \frac{r_b}{c} \right\rceil - 1,\qquad c = 2 \text{ (Volta)},\; c = 1 \text{ (Pascal)}\tag{§1, §3.5}$$

where $r_b$ is the number of distinct source registers that must be read from bank $b$ (registers served by a reuse cache don't count) and $c$ is how many 32-bit registers one bank delivers per cycle. A 64-bit Volta bank delivers two, so an FFMA with three sources conflicts only when all three share a bank: $\lceil 3/2\rceil - 1 = 1$. The reuse rule, from §2.1 and the maxas write-up: a `.reuse` flag on operand slot $j$ saves that register, and the **next** instruction that reads the same register in the same slot skips the bank.

The scheduler mapping and the minimum block size:

$$\text{scheduler id} = \text{warp id} \bmod 4 \quad\Rightarrow\quad \text{at least } 4 \times 32 = 128 \text{ threads to use all four processing blocks}\tag{§2.2, Table 2.1}$$

The theoretical shared-memory bandwidth, from the caption of Figure 3.10:

$$BW_{\text{smem}} = P \cdot B_s \cdot w_s \cdot f_g\tag{Fig. 3.10}$$

with $P$ SMs, $B_s = 32$ banks, $w_s = 4$ bytes per bank and $f_g$ the graphics clock. With Table 3.1's V100 values ($P = 80$, $f_g = 1{,}380$ MHz) this gives $80 \cdot 32 \cdot 4 \cdot 1.38\times10^9 = 1.41\times10^{13}$ B/s, about 13,160 GiB/s. The table lists 13,800 GiB/s, and the report doesn't explain the gap. The measured 12,080 GiB/s is 87.5% of the listed peak.

**Worked example (Exercise 8).** `FFMA R16, R12, R80, R16`: the sources are R12, R80 and R16, all even, so all three sit in bank 0 and the instruction pays 1 extra cycle. In NVCC's code, the next instruction is `FFMA R17, R80.reuse, R13, R17`: R80 moves to slot 0, R13 is odd and R17 is odd, so bank 1 serves two registers in one cycle and nothing conflicts. Under this model, NVCC's 64-instruction listing in Table 1.1 loses 8 cycles to conflicts (32 if you delete every `.reuse` flag), and the authors' rewrite loses 0, even with its reuse flags deleted. That last result is the report's point: on Volta, choosing registers well is enough.

## What to notice in the results

- **Table 1.1 and the 132.05 → 152.43 GFLOP/s per SM gain (§1).** Same instructions, different register names. The paper's comments list four conflicting instructions by bank membership. In context, one of them (`FFMA R25, R13, R81, R25`) gets R81 from the reuse cache, because the instruction before it flagged `R81.reuse` in the same slot. Read listings with the reuse cache in mind.
- **Figure 3.8.** In `FFMA R6, R97, R99, RX`, R97 and R99 sit in bank 1, so the time alternates as RX moves between even and odd registers.
- **Table 2.1.** Two warps on the same processing block (warp ids 0 and 4) reach about 42 GFLOPS, while two warps on different blocks reach about 66. Thread blocks smaller than 128 threads leave schedulers idle.
- **Table 3.1, shared memory.** 32 banks of 4 bytes and a 19-cycle no-conflict latency on V100. Figure 3.9 shows the latency rising with every extra lane that hits the same bank: this is Exercise 2 measured.
- **Figure 3.2 and Table 3.1, latency ladder.** 28 cycles (L1 hit), about 193 (L2 hit), 375 (L2 miss), 1029 (L2 and TLB miss). This is why a GPU needs thousands of threads in flight (Week H1's Little's law).
- **Global memory: 750 of 900 GiB/s (83.3%).** A copy kernel never reaches the brochure number. That is why the week's build compares your kernels with PyTorch on the same GPU, not with the datasheet.

## 🏢 Internal pairing

None found (searched Broadcast and the wiki 2026-12-08). Use the week's internal profiling talk in the README's 📺 block instead.

## Since then (as of December 2026)

- **Turing (2019).** The same group dissected the T4, the GPU in free Colab: [arXiv:1903.07486](https://arxiv.org/abs/1903.07486). Its Table 3.1 lists 220 of 320 GiB/s measured global bandwidth (68.8%), which sets expectations for this week's build.
- **Hopper (2024).** [Luo et al., arXiv:2402.13499](https://arxiv.org/abs/2402.13499) benchmark the H100's memory hierarchy and tensor cores (including FP8), its DPX instructions and its distributed shared memory, against Ada and Ampere.
- **Blackwell (2025–2026).** [Jarmusch, Graddon and Chandrasekaran, arXiv:2507.10789](https://arxiv.org/abs/2507.10789), and [Jarmusch and Chandrasekaran, arXiv:2512.02189](https://arxiv.org/abs/2512.02189) (v3, March 2026), apply the same method to Blackwell.
- **From measurements to models (May 2026).** [Jarmusch and Chandrasekaran, arXiv:2605.04178](https://arxiv.org/abs/2605.04178) turn microbenchmarks into analytical performance models for NVIDIA Blackwell (B200) and AMD CDNA3 (MI300A), then reuse them for H200 and MI250X.
- **Divergence, measured (July 2026).** [Dale, arXiv:2607.23402](https://arxiv.org/abs/2607.23402) measures warp divergence on Ampere, Hopper and Blackwell, with Pascal as the baseline, using this report's style of microbenchmark: the cost grows linearly in the number of distinct paths, and predication removes it.
- **The load/store unit (November 2026).** [Han and Talbot, arXiv:2611.23022](https://arxiv.org/abs/2611.23022) build a cycle-level latency formula for shared-memory bank conflicts and L1 tag lookups, then show it is a security risk: under MPS, a co-located warp can slow cuBLAS by up to 750× on A100.

## Questions

1. Why can the authors remove every register bank conflict on Volta by renaming registers, when they say the same is impossible on Pascal and Maxwell?
2. `FFMA R6, R97, R99, R110` and `FFMA R6, R97, R99, R111`: which one conflicts on Volta, and why?
3. A kernel launches blocks of 64 threads. Using §2.2, what fraction of an SM's FFMA issue capacity can a single such block use, and what's the fix?
4. Table 3.1 gives V100 an L1 hit latency of 28 cycles and an L2 hit of about 193. With FFMA latency 4 (Table 4.1), how many independent FFMAs per warp would cover one L2 hit, and what does that say about why GPUs keep many warps resident?
5. The measured global bandwidth is 83.3% of theoretical on V100 and 68.8% on T4. What does that mean for how you set a bandwidth target for your own kernels?

<details><summary>Answers</summary>

1. On Volta a bank is 64 bits wide and serves two 32-bit registers per cycle, so an FFMA's three sources conflict only if all three sit in one bank. Whatever the A and B registers are, you can pick the accumulator from the other bank. On Pascal and Maxwell a bank serves one register per cycle, so any two sources in the same bank conflict. If a row register and a column register share a bank, no choice of accumulator helps, and only the reuse cache can hide the conflict (§1, last paragraphs).
2. `R111`. R97 and R99 are odd, so they sit in bank 1. R110 is even (bank 0), so two reads go to bank 1 and one to bank 0, which fits in one cycle. R111 puts all three reads in bank 1, and $\lceil 3/2\rceil - 1 = 1$ extra cycle (Figure 3.8).
3. Two warps, so at most two of the four processing blocks (scheduler = warp id mod 4), which is half the issue capacity if no other block shares the SM. Use at least 128 threads per block, or make sure several blocks are resident per SM. Table 2.1 shows the cost directly: two warps on one processing block get about 42 GFLOPS against about 66 on two different blocks.
4. With a 4-cycle dependent FFMA latency, the warp scheduler needs about $193/4 \approx 48$ cycles' worth of independent work to cover one L2 hit, and far more for DRAM (375 to 1029 cycles). No single warp has that much independent work, so the SM switches between many resident warps. That is why occupancy and instruction-level parallelism matter (Week H1).
5. "Peak" is never reachable. A good memory-bound kernel reaches what a tuned copy reaches on that GPU (about 220 GiB/s on a T4), not the 320 GiB/s on the datasheet. So the build grades your kernels against PyTorch's kernels on the same GPU, a measured ceiling, rather than against a datasheet number.

</details>
