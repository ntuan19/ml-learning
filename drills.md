# Hardware & Kernels Drill Sheet

Work each problem on paper before checking the answers at the bottom. Repeat the sheet weekly during the systems track until you can do every problem from memory.

## Reference numbers

| Chip | Dense BF16 | Memory BW | Ridge (peak ÷ BW) |
|---|---|---|---|
| NVIDIA H100 SXM | ~989 TFLOPS | 3.35 TB/s (80 GB HBM3) | ~295 FLOP/byte |
| AWS Trainium2 | 667 TFLOPS (1,299 FP8) | 2.9 TB/s (96 GiB HBM) | ~230 FLOP/byte |
| NVIDIA T4 | 65 TFLOPS (FP16) | 320 GB/s | ~200 FLOP/byte |

H100 SM: 4 warp schedulers, 128 FP32 cores, 4 Tensor Cores, 64K 32-bit registers (256 KB), 256 KB L1/shared, max 64 warps (2,048 threads). The chip has 132 SMs and 50 MB of L2.

Trainium2 NeuronCore-v3 (8 per chip):
- **Tensor Engine:** a systolic array, 79 TFLOPS BF16 / 158 TFLOPS FP8.
- **Vector Engine:** ops where each output depends on several inputs.
- **Scalar Engine:** elementwise ops.
- **GpSimd:** 8 programmable 512-bit cores.
- **Memory:** 28 MB of software-managed SRAM, split into SBUF and PSUM.

## Formulas

- Arithmetic intensity: **AI = FLOPs ÷ bytes moved**
- Attainable throughput = **min(peak FLOP/s, AI × bandwidth)**
- Matmul (M×K)·(K×N): **FLOPs = 2MNK**, **bytes = elem × (MK + KN + MN)**
- Ring all-reduce time ≈ **2 × (n−1)/n × bytes ÷ per-link bandwidth**
- KV cache per token = **2 × layers × kv_heads × head_dim × bytes_per_elem**

---

## Problems

Problems 1–8 use H100 numbers.

1. Is a 4096 × 4096 × 4096 BF16 matmul compute-bound or memory-bound?
2. What is the maximum batch-1 decode speed for an 8B-parameter model in BF16? What is it with INT4 weights? Ignore the KV cache and overheads.
3. What is the KV cache size per token for Llama-3-8B (32 layers, 8 KV heads, head dim 128, BF16)? What is it per 8K-token sequence?
4. Why fuse GELU into the matmul epilogue instead of running it as a separate kernel?
5. Why should the threads in a warp read `a[tid]` rather than `a[tid * 32]`?
6. Half of a warp takes branch A and half takes branch B. What happens to throughput?
7. Why do dimensions like 4095 hurt on TPU or Trainium?
8. How long does a ring all-reduce of 1 GB of gradients take across 8 chips, assuming 450 GB/s per link per direction?
9. Why does BF16 training rarely need loss scaling when FP16 does?
10. On a Trainium NeuronCore, which engine runs each of these: (a) a matmul, (b) LayerNorm, (c) elementwise exp/GELU, (d) a custom C operator?
11. A weight-stationary n × n systolic array streams M rows through it. Roughly how many cycles does that take, and when is utilization poor?
12. A CUDA kernel uses 128 registers per thread. What is the maximum occupancy on an H100 SM?

---

## Answers

1. AI = 2N³ ÷ (3N² × 2 bytes) = N/3 ≈ **1,365**. That is well above the ridge of 295, so it is **compute-bound**.
2. 16 GB ÷ 3.35 TB/s ≈ 4.8 ms per token, so about **210 tok/s**. INT4 weights are 4 GB, giving about 1.2 ms per token, or **~840 tok/s**. This is why quantization speeds up decode.
3. 2 × 32 × 8 × 128 × 2 bytes = **131,072 bytes = 128 KiB per token**. For 8,192 tokens that is **1 GiB per sequence**.
4. On its own, GELU has AI ≈ 0.25 (1 FLOP per 2 bytes read + 2 bytes written), so its speed is set by HBM bandwidth. Fusing it removes one full write and one full read of the activation tensor.
5. Adjacent threads reading adjacent addresses get combined (coalesced) into a few wide memory transactions. A stride of 32 elements splits the same reads into up to 32 separate transactions.
6. The two paths run one after the other, with the inactive threads masked off. That section runs at **half throughput**.
7. Shapes are padded up to the hardware tile size: 128 rows in the matrix unit, and NKI's 128-partition limit on Trainium. The padded rows and columns are wasted compute.
8. 2 × (7/8) × 1 GB ÷ 450 GB/s ≈ **3.9 ms**.
9. BF16 has 8 exponent bits, the same range as FP32, so small gradients don't underflow. FP16 has only 5 exponent bits, so gradients need scaling to stay representable.
10. (a) Tensor Engine, (b) Vector Engine, (c) Scalar Engine, (d) GpSimd.
11. About **M + O(n)** cycles once the weights are loaded, where the O(n) is pipeline fill and drain. Utilization is roughly M ÷ (M + 2n), so it is poor when M is small relative to n. Batch-1 decode on a 128×128 array is the classic example.
12. 65,536 registers ÷ 128 per thread = 512 threads = **16 warps out of 64, which is 25% occupancy**. This ignores allocation granularity.
