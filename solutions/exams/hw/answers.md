# Hardware exam (HW) · Answer key and grading rubric

Worked answers for [Part A](../../../exams/hw/exam.md#part-a--written-100-points-95-minutes), a rubric for each question, the constraint checks for Part B, and retake variants. Every number below was computed and checked in Python (NumPy, plus a bit-exact BF16 rounding for A7(d)).

**How to grade Part A.** Grade each part against its rubric line. Give the points for a step when it is present and correct, even if a later step goes wrong; deduct once for an arithmetic slip and carry the wrong value forward (no double penalty). A bare final answer without the derivation it asks for earns at most half the points. Numeric answers within rounding of the key (about 2%) are correct. Pass: at least 80/100.

| Q | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 | A11 | A12 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Points | 9 | 9 | 9 | 9 | 8 | 9 | 10 | 9 | 8 | 8 | 8 | 4 | 100 |

---

## A1 · Rooflines, the critical batch and fusion (9)

**(a)** With $W = d_\text{in}d_\text{out} = 8192 \cdot 28672 = 2.349\times10^8$:
FLOPs $= 2B\,d_\text{in}d_\text{out} = 4.70\times10^8\,B$. Bytes $= 2\,(B d_\text{in} + d_\text{in}d_\text{out} + B d_\text{out}) = 2\,(36{,}864\,B + 2.349\times10^8)$. So
$$I(B) = \frac{B\,W}{(d_\text{in} + d_\text{out})B + W}.$$
Ridge $R = 989/3.35 = 295$ FLOP/byte. $I(1) = 1.00$ (memory), $I(64) = 63.4$ (memory), $I(1024) = 882$ (compute). At $B = 64$: bytes $= 4.745\times10^8$ → $141.6\ \mu s$; FLOPs $3.01\times10^{10}$ → $30.4\ \mu s$; the bound is **142 µs** (memory).

*Rubric:* FLOPs and bytes 1; $I(B)$, ridge and three classifications 1; the $B = 64$ bound with both times 1.

**(b)** Compute-bound when $I(B) \ge R$: $BW \ge R(d_\text{in} + d_\text{out})B + RW$, so
$$B^* = \left\lceil \frac{R}{1 - R\,(d_\text{in} + d_\text{out})/(d_\text{in}d_\text{out})} \right\rceil = \left\lceil\frac{R}{1 - R(1/d_\text{in} + 1/d_\text{out})}\right\rceil.$$
H100: $R(1/8192 + 1/28672) = 0.0463$, $B^* = \lceil 309.6\rceil = $ **310**. TPU v5e: $R = 197/0.819 = 240.5$, $B^* = $ **250**. The activation term raises $B^*$ by about 5% (310 vs 296; 250 vs 241). It matters when $d$ is small, and $B^*$ is infinite once $R(1/d_\text{in} + 1/d_\text{out}) \ge 1$.

*Rubric:* derivation and closed form 1.5; both numbers 1; the comparison 0.5.

**(c)** Op by op, bytes per element: multiply reads $t$ and writes (4 B), add 4 B, GELU 4 B, residual add reads two and writes one (6 B): **18 B**. Fused: read $t$ and $r$, write $y$: **6 B**. Fused time $\ge 8192^2 \cdot 6 / 3.35\text{ TB/s} = $ **120 µs** (op by op 361 µs), so fusion can give at most **3×**. The fused kernel does about 20 FLOPs per element for 6 bytes, $I \approx 3$ FLOP/byte, two orders of magnitude below the ridge: it stays memory-bound, so only bytes matter. (Better still, fuse it into the matmul's epilogue, which removes the 4 B of writing and re-reading $t$.)

*Rubric:* the 18 vs 6 count 1; time and 3× 1; the intensity argument 1.

## A2 · Decoding an LLM on one and two chips (9)

**(a)** $2 \cdot L \cdot n_\text{kv} \cdot d_\text{head} \cdot 2\text{ B} = 2 \cdot 32 \cdot 8 \cdot 128 \cdot 2 = $ **131,072 B = 128 KiB** per token; MHA would need 4× that, 512 KiB. Weights 16 GB; one 8K sequence is $8192 \cdot 131072 = 1.074$ GB; $\lfloor 64/1.074\rfloor = $ **59 sequences**.

*Rubric:* KV per token and MHA 1; 59 sequences 1.

**(b)** Bytes $= 16\times10^9 + 32 \cdot 1.074\times10^9 = 50.4$ GB → **15.0 ms**; FLOPs $2 \cdot 8\times10^9 \cdot 32 = 5.12\times10^{11}$ → 0.52 ms. Memory-bound; **2,129 tokens/s**. KV traffic equals weight traffic at $b = 16\text{ GB}/1.074\text{ GB} = $ **14.9**. Per sequence the step adds $2P + 4L\cdot\text{ctx}\cdot n_h d_h = 1.6\times10^{10} + 4.29\times10^9$ FLOPs and $1.074\times10^9$ bytes; the weights add bytes but no FLOPs, so
$$I(b) = \frac{b\,(2P + 4L\,\text{ctx}\,n_hd_h)}{2P + b\cdot\text{ctx}\cdot\text{kv}} < \frac{2P + 4L\,\text{ctx}\,n_hd_h}{\text{ctx}\cdot\text{kv}} = 14.9 + 4.0 = 18.9 \text{ FLOP/byte}.$$
Long-context decode is memory-bound on every chip in the course (all their ridges are in the hundreds of FLOP/byte or more), whatever the batch: buy bandwidth, shrink the KV cache (GQA, quantized KV, paging out), or split prefill and decode.

*Rubric:* step time, bound, tokens/s 1.5; the 14.9 crossover 0.5; the intensity bound with the "weights add no FLOPs" argument 1.5; the consequence 0.5.

**(c)** Option 1: each replica 15.03 ms, total **4,257 tokens/s**. Option 2 (TP = 2): per chip 8 GB of weights and 4 KV heads, so $8\times10^9 + 32 \cdot 8192 \cdot 65{,}536 = 25.2$ GB → 7.52 ms. All-reduces: $2 \cdot 32 \cdot (5\ \mu s + 2\cdot\tfrac12 \cdot 262{,}144\text{ B}/450\text{ GB/s}) = 64 \cdot 5.58\ \mu s = 0.357$ ms. Step **7.87 ms**, **4,064 tokens/s**. TP = 2 halves the latency for about 5% less throughput. Chat with a 10 ms target: TP = 2 (option 1 misses it at 15 ms). Offline scoring: two replicas.

*Rubric:* option 1 0.5; option 2 memory and communication terms 1.5; the decision with reasons 1.

## A3 · Latency hiding, occupancy and waves (9)

**(a)** Bytes in flight $= 3.35\text{ TB/s} \cdot 600\text{ ns} = $ **2.01 MB**, per SM $= 15{,}227$ B. One warp-load of 16 B per lane is 512 B, so **30 warps** per SM (47% occupancy); with four independent loads per warp, **8 warps** (12.5%). Latency is hidden by bytes in flight, which come from warps *or* from instruction-level parallelism per warp; occupancy is one means, not the goal.

*Rubric:* Little's law and both totals 1; 30 warps 1; 8 warps and the lesson 1.

**(b)** 8 warps per block. Caps: warps $\lfloor 64/8\rfloor = 8$; registers: $72 \cdot 32 = 2304$ per warp (already a multiple of 256), $\lfloor 16384/2304\rfloor = 7$ warps per sub-partition, 28 warps, $\lfloor 28/8\rfloor = 3$ blocks; shared memory $\lfloor 233{,}472/(40{,}960 + 1{,}024)\rfloor = 5$; blocks 32. **3 blocks, 24 warps, 37.5%, register-limited.** At 66 registers: $66 \cdot 32 = 2112$ rounds up to 2304, the same allocation, so still 37.5%. At 64: 2048 per warp, 8 per sub-partition, 32 warps, 4 blocks, **50%**. Four blocks need $4(s + 1024) \le 233{,}472$, so $s \le 57{,}344$ B = **56 KB**.

*Rubric:* the four caps 1.5; 37.5% and limiter 0.5; 66 vs 64 with the granularity reason 1.5; 56 KB 0.5.

**(c)** $128 \times 128$: $24^2 = 576$ tiles, $\lceil 576/132\rceil = 5$ waves, efficiency $576/660 = $ **87.3%**. $128 \times 256$: 288 tiles, 3 waves, $288/396 = $ **72.7%**. Stream-K (or a persistent kernel with split-K for the tail) divides the MAC-loop iterations evenly over the 132 SMs; the cost is the fix-up: partial tiles must be written to a workspace and reduced, with extra traffic and synchronization.

*Rubric:* both efficiencies 1.5; technique and cost 0.5.

## A4 · Strided views, sectors and banks (9)

**(a)** `x` has strides (48, 8, 1). `permute(2, 0, 1)`: shape (8, 4, 6), strides (1, 48, 8). `[::2, 1:, ::3]`: shape **(4, 3, 2)**, strides **(2, 48, 24)**, and offset **48**, because the `1:` acts on permuted dimension 1, which is `x`'s dimension 0 with stride 48. `y[1, 2, 1]` $= 48 + 2 + 96 + 24 = $ **170**. Check: it is `x[1 + 2, 3 \cdot 1, 2 \cdot 1] = x[3, 3, 2]`, at $144 + 24 + 2 = 170$. Not compact (compact strides would be (6, 2, 1)).

*Rubric:* shape and strides 1; offset 48 1; index 170 with the check, and "not compact" 1. (Offset 8 is the classic slip: −1.)

**(b)** Merging adjacent dimensions $i, i+1$ into one is a view only if $\text{stride}_i = \text{shape}_{i+1}\cdot\text{stride}_{i+1}$. (4, 6) merges the last two: $48 = 2 \cdot 24$, yes, strides **(2, 24)**. (12, 2) merges the first two: $2 \ne 3 \cdot 48$, **no** (a copy).

*Rubric:* rule 1; both cases 1.

**(c)** (i) Stride 6: $\min(4s, 32) = $ **24 sectors**, efficiency $1/6$ = 16.7%. (ii) 512 contiguous bytes: **16 sectors**, 100%. (iii) Stride 32: **32 sectors**, 12.5%.

*Rubric:* 2/3 correct 1; all three with efficiencies 2.

**(d)** (i) All lanes hit bank $c$: **32-way**. (ii) Word $33i + c$ is in bank $(i + c) \bmod 32$: **conflict-free**. (iii) **2-way**. Rule: lanes $i \ne i'$ collide iff $s(i - i') \equiv 0 \pmod{32}$, iff $i \equiv i' \pmod{32/g}$ with $g = \gcd(s, 32)$, so the degree is $\gcd(s, 32)$.

*Rubric:* three degrees 1; the gcd derivation 1.

## A5 · Reading a CUDA kernel (8)

| Lines | Bug | Symptom | Fix |
|---|---|---|---|
| 11–13 | No `__syncthreads()` after the inner loop | Fast warps overwrite `As`/`Bs` with the next tile while slow warps still read the old one: wrong, run-to-run nondeterministic results, more often on big $K$ | Add `__syncthreads();` after line 12 |
| 7–9 | `K / T` truncates, and loads are unguarded | When $K \bmod 16 \ne 0$ the last $K \bmod 16$ terms are dropped (results too small); for $M$ or $N$ not a multiple of 16 the loads read out of bounds (garbage or an illegal-address fault) | Loop to `cdiv(K, T)` and load `(row < M && k < K) ? A[...] : 0.f` (same for B) |
| 4–5 vs 16 | The kernel puts rows on `blockIdx.x`, but the grid is `(cdiv(N, T), cdiv(M, T))` | Correct for square matrices; for $M \ne N$ some output tiles are never computed (zeros) and others are skipped by the guard | `dim3 grid(cdiv(M, T), cdiv(N, T))`, or better swap lines 4–5 so `blockIdx.x` walks columns |
| 20–23 | Warp-synchronous reduction without synchronization (`volatile` stops register caching but does not order lanes) | Since Volta, independent thread scheduling lets lanes of one warp drift, so a lane can read `s[lane + off]` before its partner wrote it: occasional wrong sums, worse with other code in the warp | per step: `float v = (lane < off) ? s[lane + off] : 0.f; __syncwarp(); if (lane < off) s[lane] += v; __syncwarp();` (the barriers outside the `if`, so all 32 lanes reach them), or use `v += __shfl_down_sync(0xffffffff, v, off)` |

Not bugs: `threadIdx.x` on columns makes the loads of B and the store of C coalesced; `As[threadIdx.y][k]` is a broadcast and `Bs[k][threadIdx.x]` is conflict-free.

*Rubric:* per bug 2 points: line 0.5, symptom with when it shows 0.75, fix 0.75. A claimed bug that is not one: −1 (floor 0).

## A6 · Tiling and pipelining a GEMM (9)

**(a)** Each of the $32 \times 32 = 1024$ blocks loads $(BM + BN)K = 256 \cdot 4096$ elements: **$1.07\times10^9$ elements = 4.29 GB**, against compulsory $3 \cdot 4096^2 \cdot 4 = 201$ MB (21×). Per $k$-slab the block does $2\,BM\,BN\,BK$ FLOPs for $(BM + BN)BK \cdot 4$ bytes, so $I = \frac{2\,BM\,BN}{4\,(BM + BN)} = $ **32 FLOP/byte**; $BK$ cancels. $BK$ trades shared memory per stage and the number of barriers and loop trips (larger $BK$: fewer syncs, more latency amortized) against shared memory and occupancy.

*Rubric:* the load count and comparison 1; intensity derivation and BK cancelling 1.5; the trade-off 0.5.

**(b)** Per clock an SM retires 128 FMAs and reads 32 four-byte words of shared memory. A thread does $TM\cdot TN$ FMAs per $TM + TN$ loads, so we need $\frac{TM\cdot TN}{TM + TN} \ge \frac{128}{32} = 4$. A square tile $T \times T$ gives $T/2 \ge 4$, so **$8 \times 8$**, with **64 accumulator registers** per thread.

*Rubric:* the supply/demand inequality 1.5; 8 × 8 1; 64 registers 0.5.

**(c)** Tile $i$ can only start loading when tile $i - S$ is consumed: $s_i = f_{i-S}$, $c_i = \max(s_i + L, f_{i-1})$, $f_i = c_i + C$. If the consumer always waits, $f_i = f_{i-S} + L + C$, a period $(L + C)/S$; it can never beat $C$. So $T = \max(C, (L + C)/S)$: **3.5C, 1.75C, 1.17C, C, C** for $S = 1..5$, and $S \ge 1 + L/C = 3.5$, so **S = 4**. One stage holds $(128 + 256)\cdot 64 \cdot 2 = $ **48 KB**; four take 192 KB. A full $128 \times 256$ BF16 staging buffer is 64 KB: 256 KB > 227 KB, **no**. Fixes: alias the epilogue buffer onto the drained stages, store the output in $64 \times 256$ halves (32 KB, total 224 KB), or drop to $S = 3$ at a 17% slower period.

*Rubric:* recurrence and period formula 1; the five periods and S = 4 1; 48 KB and the fit check with a fix 1.

## A7 · Systolic arrays, number formats and the Tensor Engine (10)

**(a)** Activations move right one PE per cycle: $t(m, k, n) = t(m, k, 0) + n$. The partial sum from PE $(k-1, n)$ arrives one cycle later, so $t(m, k, 0) = t(m, 0, 0) + k$; one row enters per cycle, $t(m, 0, 0) = m$. So **$t = m + k + n$**. PE (2, 1) multiplies $X[3, 2]$ in cycle **6**. $Y[4, 2]$ leaves from PE $(3, 2)$ in cycle $4 + 3 + 2 = $ **9**. The tile takes $M + K + N - 2 = $ **10 cycles**; utilization $MKN/(KN \cdot 10) = 5/10 = $ **50%**. Busy in cycle 6: triples with $m + k + n = 6$: $n = 0$: 2, $n = 1$: 3, $n = 2$: 4, so **9 of 12**.

*Rubric:* derivation of $t$ 1; the three cycles 1; utilization and the busy count 1.

**(b)** $T = 8 \cdot 8 = 64$ tiles. $L_w = 65{,}536/34\times10^9 = 1.93\ \mu s$, $S = 64/700\text{ MHz} = 91\text{ ns}$, $D = 510/700\text{ MHz} = 0.73\ \mu s$. Total $= 1.93 + 63 \cdot 1.93 + 0.09 + 0.73 = $ **124 µs**. Utilization $= 64 \cdot 2048^2/(65{,}536 \cdot 7\times10^8 \cdot 124.2\ \mu s) = $ **4.7%**. Streaming hides loads when $S \ge L_w$: batch $\ge 1.93\ \mu s \cdot 700$ MHz $= $ **1,350**, TPU v1's ridge of 1,350 MACs per weight byte ($65{,}536 \cdot 700\text{ MHz}/34\text{ GB/s}$).

*Rubric:* tile count and three times 1; total and utilization 1; 1,350 and the ridge link 1.

**(c)** The largest product magnitude is $(-128)^2 = 2^{14}$; $K$ products are safe if $K \cdot 2^{14} \le 2^{b-1} - 1$, so $K_\max = \lfloor (2^{b-1} - 1)/2^{14}\rfloor$. For $K = 4096 = 2^{12}$: $2^{26} \le 2^{b-1} - 1$ needs $b - 1 \ge 27$, **28 bits** (27 bits gives 4,095). A 16-bit accumulator holds a single product ($K_\max(16) = 1$), so TPU v1 accumulates in 32 bits.

*Rubric:* derivation 0.75; 28 bits 0.5; the 16-bit point 0.25.

**(d)** In $[4, 8)$ BF16 spacing is $2^{2-7} = 1/32 = 0.03125$. $4 + 0.01$ is closer to 4 than to $4.03125$ (0.01 < half a spacing, 0.0156), so it rounds back to 4: the sum **stops at exactly 4.0** (below 4 it climbs by rounding, from $[2, 4)$ by a whole $1/64$ per add). The true sum is $4096 \cdot 0.01001 = 41.0$: a 90% error. Matrix engines multiply in BF16 but accumulate in FP32 (PSUM, the MXU's accumulators) and round once at the end.

*Rubric:* the spacing argument and the stall point 1; fix 0.5.

**(e)** `nc_matmul` computes `dst = stationary.T @ moving`, contracting over the partition axis: the contraction dimension $K \le 128$ (SBUF partitions, array rows), the stationary free size $\le 128$ (array columns) and the moving free size $\le 512$, because the result must fit one 2 KiB PSUM bank per partition (512 fp32 values). *$x$ stationary:* 32 K-tiles of $x$ (LS of free size 1: 1 cycle), each streaming $W$ as 8 moving tiles of 512 columns: $1 + 32 \cdot 8 \cdot 512 = $ **131,073 cycles**. *$W$ stationary:* $32 \times 32 = 1{,}024$ blocks of $128 \times 128$, each an LS of 32 cycles hidden behind one MM of the 64-cycle floor (moving free size 1): $32 + 1{,}024 \cdot 64 = $ **65,568 cycles**. Choose the weights stationary: about 2× faster, though both use under 2% of the array (a GEMV has one row to stream).

*Rubric:* semantics and the three limits with the PSUM reason 0.5; both cycle counts and the choice 0.5 (either count within 1% is fine).

## A8 · FlashAttention accounting (9)

**(a)** Forward $= 4 B H N^2 d / 2$ (causal) $= 4 \cdot 4 \cdot 32 \cdot 8192^2 \cdot 128/2 = $ **$2.20\times10^{12}$ FLOPs**; backward is 2.5× the forward (five matmuls to the forward's two), so forward plus backward $= 3.5\times = $ **$7.70\times10^{12}$**. $2.20\times10^{12}/3.2\text{ ms} = $ **687 TFLOP/s**, **69%** of peak.

*Rubric:* forward count with the causal half 1; ×3.5 with the five-matmul reason 1; throughput 1.

**(b)** With $m = \max(m_1, m_2)$: $\ell = e^{m_1 - m}\ell_1 + e^{m_2 - m}\ell_2$, $o = e^{m_1 - m}o_1 + e^{m_2 - m}o_2$, and the final output $o/\ell$. Identity: $(-\infty, 0, 0)$ (guard $e^{-\infty - (-\infty)}$). Since $\ell = \sum_j e^{s_j - m}$, $L = m + \log\ell = \log\sum_j e^{s_j}$ and $P_{ij} = e^{S_{ij} - L_i}$ exactly, so one float per row replaces $m$ and $\ell$. Backward: $O = PV$ gives $dP = dO\,V^\top$; for a softmax row $p$, $ds_j = p_j(dp_j - \sum_k p_k dp_k)$, and $\sum_k P_{ik}dP_{ik} = \sum_k P_{ik}\,dO_i \cdot V_k = dO_i \cdot O_i = D_i$. So $dS = P \circ (dP - D)$ with $D = \operatorname{rowsum}(dO \circ O)$, computed from $O$ without the $N \times N$ matrix.

*Rubric:* merge and identity 1; $L$ suffices 1; the $D$ derivation 1.

**(c)** $T = 8192/128 = 64$ blocks per side: **2,080** visited tiles ($T(T+1)/2$) of 4,096, of which the **64** diagonal ones need a mask. Bottom-right: query $i$ attends keys $j \le i + (N_k - N_q)$.

*Rubric:* counts 1; alignment rule 1.

**(d)** Per score: matmul $4d$ FLOPs, exp 1. $d = 128$: $512/989\text{T} = 0.52$ ps vs $1/3.9\text{T} = 0.26$ ps, exp is **half** the matmul time; at $d = 64$ they are **equal**. FA3 overlaps them: ping-pong scheduling between two warpgroups (one does softmax while the other's GEMMs run) and intra-warpgroup pipelining of softmax with the next GEMM.

*Rubric:* both ratios and the overlap idea 1 (0.5 without the ratios).

## A9 · Autodiff machinery (8)

**(a)** Shapes $J_1: 10 \times 100$, $J_2: 1000 \times 10$, $J_3: 10 \times 1000$, $J_4: 50 \times 10$. Forward, $J_4(J_3(J_2J_1))$: $10^6 + 10^6 + 5\times10^4 = $ **2,050,000**. Reverse, $((J_4J_3)J_2)J_1$: $5\times10^5 + 5\times10^5 + 5\times10^4 = $ **1,050,000**. Optimal: $(J_4(J_3J_2))J_1$: $10^5 + 5{,}000 + 5\times10^4 = $ **155,000**, because $J_3J_2$ collapses the width-1000 bottleneck first. Frameworks only ever multiply a Jacobian by a vector or a seed (VJP/JVP); forming and multiplying Jacobian matrices costs memory, and the optimal order (matrix-chain DP, NP-hard for general graphs) needs all shapes ahead of time.

*Rubric:* forward and reverse 1; the optimal bracketing and its cost 1.5; why not used 0.5.

**(b)** $Ax = b$ gives $dA\,x + A\,dx = db$, so $dx = A^{-1}(db - dA\,x)$. Then $dL = \bar x^\top dx = (A^{-\top}\bar x)^\top(db - dA\,x)$, so $\bar b = A^{-\top}\bar x$ and $\bar A = -\bar b\,x^\top$. Numbers: $x = (1, 1)$; $A^\top\bar b = (1, 0)$ gives $\bar b = (0.5, -0.5)$; $\bar A = \begin{pmatrix}-0.5 & -0.5\\ 0.5 & 0.5\end{pmatrix}$. The backward reuses the LU factorization of $A$ (a transposed solve) and $x$.

*Rubric:* derivation 1.5; numbers 1; reuse 0.5.

**(c)** `where` routes the gradient: the unselected branch receives an upstream gradient of 0, then multiplies it by its own local derivative. At $x = 0$, $\tfrac{d}{dx}\sqrt x = 1/(2\sqrt 0) = \infty$ and $0 \cdot \infty = \text{nan}$; for $x < 0$ the forward of the unselected branch is already nan, and $0 \cdot \text{nan} = \text{nan}$. Fix: make the unused branch safe *before* the op: `safe = torch.where(x > 0, x, 1.0); y = torch.where(x > 0, torch.sqrt(safe), 0.0)`.

*Rubric:* the $0 \cdot \infty$ mechanism 1; the fix 1.

## A10 · Collectives in the α–β model (8)

**(a)** Reduce-scatter: $p - 1$ steps, each rank sends one chunk of $n/p$ and adds the one it receives; all-gather: $p - 1$ steps forwarding finished chunks. $T = 2(p-1)\alpha + 2\frac{p-1}{p}n\beta$. Optimal bandwidth: in each half every rank must receive at least $(p-1)n/p$ (contributions to its chunk from everyone else; then the $p - 1$ chunks it doesn't own). 1 GB, $p = 8$: $70\ \mu s + 3.889$ ms $= $ **3.96 ms**; bus bandwidth $= (n/T)\cdot 2(p-1)/p = $ **442 GB/s**.

*Rubric:* derivation 1; optimality argument 1; numbers 1.

**(b)** Doubling beats the ring when $\log_2 p(\alpha + n\beta) < 2(p-1)\alpha + 2\frac{p-1}{p}n\beta$, i.e. $n < \frac{(2(p-1) - \log_2 p)\alpha}{\beta(\log_2 p - 2(p-1)/p)} = \frac{57 \cdot 10\ \mu s \cdot 25\text{ GB/s}}{3.0625} = $ **4.65 MB**. Halving-doubling has the ring's bandwidth term and only 10 latencies, so it beats the ring at every size; it beats doubling above $\frac{\log_2 p\,\alpha}{\beta(\log_2 p - 2(p-1)/p)} = $ **408 KB**. Rings stay common because they need only neighbour links (they map onto NVLink rings and tori without link contention), work for any $p$, and pipeline well in chunks; halving-doubling needs $p$ a power of two and its partners are far apart.

*Rubric:* crossover derivation and number 1.5; HD comparison 1; why rings 0.5.

**(c)** Unfused: $200 \cdot (620\ \mu s + 1.27\ \mu s) = $ **124 ms**. Fused (3.28 MB): ring $620 + 254 = $ **874 µs** (142×); halving-doubling **354 µs** (351×); doubling 705 µs. The bytes are the same; fusion removes $199 \times 62$ message latencies.

*Rubric:* both totals 1; the best algorithm and the reason 1.

## A11 · A parallelism plan for training (8)

**(a)** Per layer per microbatch: $72 b s h^2 = 1.98\times10^{13}$ FLOPs, $/8$ at 989 TFLOP/s $= $ **2.5 ms**. Communication: $4 \times 2\cdot\tfrac78 \cdot s b h \cdot 2\text{ B} = 470$ MB per GPU: **1.04 ms** at 450 GB/s, **9.4 ms** at 50 GB/s. Inside a node TP costs 40% of compute (partly overlappable); across nodes it would take almost 4× the compute. TP stays inside the NVLink domain.

*Rubric:* compute 0.5; both communication times 1; conclusion 0.5.

**(b)** Each DP replica gets $1024/16 = 64$ sequences, so $m = 64$: bubble $(p-1)/m = 7/64 = $ **10.9%**; interleaved with $v = 2$: **5.5%**. (Week H8 defines the bubble as idle over useful time; the idle share of the total, $(p-1)/(m+p-1) = 9.9\%$ and $7/135 = 5.2\%$, is also correct if the student says which it is.) Stage 0 holds activations of all **64** microbatches under GPipe and **8** ($= p$) under 1F1B.

*Rubric:* bubble with m = 64 1; interleaving and memory counts 1.

**(c)** Parameters per GPU: $70\times10^9/(8 \cdot 8) = 1.09\times10^9$; at 16 B: **17.5 GB**; with ZeRO-1, $4 + 12/16 = 4.75$ B: **5.2 GB**. Activations: $34 \cdot 4096 \cdot 8192/8 = 142.6$ MB per layer per microbatch; stage 0 holds 10 layers × 8 microbatches (that is $L = 80$ layers' worth) $= $ **11.4 GB**. Total about 29 GB (17 GB with ZeRO-1) plus buffers and fragmentation: it fits in 80 GB.

*Rubric:* states 1; activations with the 1F1B count 1.

**(d)** Gradient shard $1.09\times10^9 \cdot 2 = 2.19$ GB; ring over 16 at 50 GB/s: $2 \cdot \tfrac{15}{16}\cdot 2.19/50 = $ **82 ms**. Compute: $6 \cdot 70\times10^9 \cdot (1024 \cdot 4096)/1024$ FLOPs per GPU at $0.5 \cdot 989$ TFLOP/s $= $ **3.5 s**. DP is about 2% of the step and overlaps with the backward pass: not the bottleneck.

*Rubric:* both numbers 1.5; conclusion 0.5.

## A12 · Memory systems, briefly (4)

**(a)** The 36 GiB is cached in blocks carved out of segments that also hold live tensors. A request needs one contiguous block; free blocks only merge with free neighbours in the same segment, so many free pieces, each under 2 GiB, can't serve it. The allocator then releases fully free segments and retries `cudaMalloc`; if the driver still has no 2 GiB, it raises OOM. Fixes: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (segments grow in place), `max_split_size_mb` (stop splitting big blocks), allocating the large buffers first and reusing them, or lowering the peak. Same stream: kernels on one stream run in order, so anything that uses the reused block runs after every kernel that used the old tensor. `record_stream` is needed when a tensor allocated on one stream is used on another, so the allocator waits for that stream's work before reusing the block.

*Rubric:* fragmentation mechanism 0.5; two fixes 0.5; stream ordering and `record_stream` 1.

**(b)** $n = 4$, $\delta = 6 - 2 = 4$, mean $= 2 + 4 \cdot \tfrac14 = $ **3**, $M_2 = 2 + 0 + \delta^2 \cdot \tfrac{3 \cdot 1}{4} = $ **14**, population variance $14/4 = $ **3.5** (check: {1, 2, 3, 6}; the sample variance $14/3 = 4.67$ also earns full marks if labelled). In float32 $E[x^2] \approx 10^8$, where the spacing between floats is 8: the rounding error of the two large terms is several units, larger than the true variance of 1, so the difference can be negative. Chan's merge (or Welford) only ever subtracts the mean.

*Rubric:* merge 1; cancellation argument 1.

---

## Part B constraint checks

The tests measure correctness, edge cases, stability and (for B5) speed. When you grade yourself, also read your code against these constraints, which the tests can't see. Each broken one costs **half that problem's points**, applied after the test score.

| Problem | Check by reading |
|---|---|
| B1 | No Python loop over elements or warps (a loop over the dimensions to build the index grid is fine); sectors from integer address arithmetic, distinct per warp via `np.unique` on combined keys. |
| B2 | An exact LRU (an `OrderedDict` or equivalent): a hit refreshes recency, eviction removes the least recently used; no closed-form shortcut. |
| B3 | Float64 inside; the running max subtracted before every `exp`; chunks merged with the stated rule (no full softmax over all keys at once); the backward builds `P` from `lse` and never recomputes a max or a normalizer. |
| B4 | Messages simulated step by step from a snapshot of the previous step's values; no `np.sum` over the stack of buffers; inputs untouched. |
| B5 | Bisection or a closed form for the batch, not a scan over every batch; the candidate list and the tie rule as specified. |

The reference solutions are in [`exam.py`](exam.py), each key line commented.

---

## Retake variants

For the review-week retake: same questions, new numbers. Work them under the time guide, then check the final values below and grade with the rubric above.

- **A1'.** $W$ is $4096 \times 14336$, H100. → $I(32) = 31.7$, $I(512) = 441$; at $B = 32$ the bound is 35.4 µs (memory; compute 3.8 µs); $B^* = 326$ on the H100, 261 on a TPU v5e. Fusion question unchanged in structure: a chain `relu(t + c) * r` → op by op 4 + 4 + 6 = 14 B, fused 6 B, at most 2.33×.
- **A2'.** 14 × 10⁹ parameters, 48 layers, 40 query heads, 8 KV heads, $d_h = 128$, context 16,384, batch 16. → KV 196,608 B per token (192 KiB); 16 sequences fit next to 28 GB of weights; step 23.7 ms (memory; compute 0.45 ms), 674 tokens/s; intensity bound 13.7 FLOP/byte.
- **A3'.** Latency 800 ns → 20,303 B per SM, 40 warps (one load each), 10 (four each). Kernel: 128 threads, 90 registers, 24 KB → 2,880 rounds to 3,072, 5 warps per sub-partition, 20 warps, 5 blocks, 31.25%, register-limited; at 80 registers (2,560) 6 per sub-partition, 6 blocks, 37.5%. GEMM $5120^2$: $128^2$ tiles 1,600 tiles, 13 waves, 93.2%; $256 \times 128$: 800 tiles, 7 waves, 86.6%.
- **A4'.** `x` compact (3, 5, 4); `y = x.permute(1, 2, 0)[1::2, ::2, :]` → shape (2, 2, 3), strides (8, 2, 20), offset 4; `y[1, 1, 2]` = 54 (= `x[2, 3, 2]`); neither `y.reshape(4, 3)` (merging dims 0 and 1 needs $8 = 2 \cdot 2$) nor `y.reshape(2, 6)` (needs $2 = 3 \cdot 20$) can be a view. Sectors for stride 3: 12, efficiency 1/3; bank degree for word $12i$: 4.
- **A6'.** $L = 4C$ → periods 5C, 2.5C, 1.67C, 1.25C, C for S = 1..5; S = 5. Tiles $128 \times 128$ BF16, $BK = 64$: 32 KB per stage, 5 stages 160 KB, plus a 32 KB staging buffer = 192 KB: fits.
- **A7'.** $K = 3$, $N = 4$, $M = 6$ → 11 cycles, utilization 54.5%, $Y[5, 3]$ leaves in cycle 10, all 12 PEs busy in cycle 5. TPU v1, $K = N = 4096$, batch 256 → 256 tiles, 495 µs, 18.9%. 0.01 summed in BF16 still stalls at 4.0. Tensor Engine GEMV with $W$ of $8192 \times 8192$: $x$ stationary 524,289 cycles, $W$ stationary 262,176.
- **A8'.** Batch 2, 16 heads, $N = 16384$, $d = 64$, non-causal, forward in 4.0 ms → $2.20\times10^{12}$ FLOPs, 550 TFLOP/s (56%), forward plus backward $7.70\times10^{12}$. Causal with $128 \times 128$ tiles: 8,256 visited tiles, 128 masked.
- **A9'.** Dims $\mathbb R^{50} \to \mathbb R^{500} \to \mathbb R^{5} \to \mathbb R^{500} \to \mathbb R^{20}$ → forward 750,000, reverse 600,000, optimal $(J_4 J_3)(J_2 J_1)$ at $50{,}000 + 125{,}000 + 5{,}000 = 180{,}000$ (it collapses both width-500 dimensions through the width-5 bottleneck first). Solve VJP with $A = \begin{pmatrix}1 & 2\\ 0 & 2\end{pmatrix}$, $b = (4, 2)$, $\bar x = (0, 1)$ → $x = (2, 1)$, $\bar b = (0, 0.5)$, $\bar A = \begin{pmatrix}0 & 0\\ -1 & -0.5\end{pmatrix}$.
- **A10'.** $p = 16$, $\alpha = 8\ \mu s$, 100 GB/s → ring for 256 MB: 5.04 ms; doubling-vs-ring crossover 9.79 MB. 500 tensors of 8 KB: unfused 120 ms; fused ring 317 µs, doubling 196 µs, halving-doubling 141 µs.
- **A11'.** Same model and layout, global batch 2,048 sequences → $m = 128$, bubble 5.5% (2.7% interleaved), 1F1B still holds 8 microbatches on stage 0. Alternative layout TP = 4, PP = 16, DP = 16: parameters $1.09\times10^9$ per GPU again, but TP communication per GPU falls to $4 \cdot 2 \cdot \tfrac34 \cdot sbh \cdot 2$ = 403 MB per layer for twice the compute per GPU.
- **A5', A12'.** Redo from the notes' drills: H4 `debug_launch_2d` and `debug_warp_sync_reduce` (explain each bug in writing before running), and H3's `CachingAllocator` tests.
