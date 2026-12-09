# In-Datacenter Performance Analysis of a Tensor Processing Unit

**Norman P. Jouppi, Cliff Young, Nishant Patil, David Patterson et al. (75 authors, Google), ISCA 2017** · [arXiv:1704.04760](https://arxiv.org/abs/1704.04760) (v1, 16 Apr 2017; "To appear at the 44th International Symposium on Computer Architecture (ISCA), Toronto, Canada, June 26, 2017") · Week [h7](../weeks/h7/README.md) · Exercise: `weeks/h7/exercises.py` #4 (`mxu_layer_time`, the §7 tiling example), with #2 (the Figure 4 dataflow) and #5–6 (int8 and 32-bit accumulators)

> **Why it matters:** This is the paper that made the matrix engine the center of AI hardware. It shows a 256 × 256 weight-stationary systolic array of 8-bit MACs that beat a contemporary GPU and CPU by 15–30× on production inference, and it explains every design choice with a roofline, hardware counters and a latency limit. Every TPU since, and every Trainium Tensor Engine, keeps its core idea.

## Reading map (~1.5 h)

Section numbers and titles are copied from the paper (arXiv v1). The paper numbers its figures and tables but **not its equations**, so this guide tags equations by section, for example `\tag{§4}`.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Abstract | Read | The claims to check: 92 TOPS, 28 MiB, 15–30× faster, 30–80× TOPS/Watt |
| §1 Introduction to Neural Networks | Read | Why 8-bit integers (the 6× and 13× energy figures) and the six production apps. Study **Table 1**: the "TPU Ops / Weight Byte" column equals the batch size |
| §2 TPU Origin, Architecture, and Implementation | Read closely | The block diagram (**Fig. 1**), the floor plan (**Fig. 2**), the five key CISC instructions, the 4,096 accumulators and why, the weight FIFO, and the systolic dataflow (**Fig. 4**) |
| §3 CPU, GPU, and TPU Platforms | Skim | **Table 2**: the three chips' peak TOPS, bandwidth and power |
| §4 Performance: Rooflines, Response-Time, and Throughput | Read | **Fig. 5** (the TPU roofline, ridge at 1,350), **Table 3** (where the cycles go), **Table 4** (the 7 ms limit), **Table 5** (host overhead) |
| §5 Cost-Performance, TCO, and Performance/Watt | Skim | **Fig. 9**: the 30–80× performance/Watt claim |
| §6 Energy Proportionality | Skim | **Fig. 10**: the TPU wastes power when idle |
| §7 Evaluation of Alternative TPU Designs | Read | **Fig. 11**: memory bandwidth is the lever, a 512 × 512 array is not. The 600 × 600 example is Exercise 4 |
| §8 Discussion | Read | Eight fallacies and pitfalls; the first (throughput versus response time) and the last (software tuning) are the useful ones |
| §9 Related Work | Skip | Except the systolic-array lineage (Kung) if you want history |
| §10 Conclusion | Skim | |

## The key idea in plain English

Inference on a fully connected or recurrent layer is a matrix multiply, and a matrix multiply reuses each weight once per example in the batch. So build the biggest grid of cheap 8-bit multipliers that fits, keep one tile of weights still in it, and pump activations through from the side so each PE passes its data to its neighbour instead of going back to memory. Then remove everything that makes latency unpredictable (caches, out-of-order execution, multithreading) and let the host send coarse instructions. Think of a printing press: the plate (the weights) is fixed, the paper (activations) streams through, and the press is only worth having if you print many copies per plate. The paper's honesty is its lasting value: four of its six apps could not print enough copies per plate, because the weights came from slow DDR3, and the authors say so and show what faster memory would have done.

## Key equations

**The roofline with a weight-byte axis.** The paper puts operations per byte of *weights* fetched on the x-axis, because activations stay on chip:

$$P(I) = \min\big(P_{\text{peak}},\; 2\, I\, B_w\big), \qquad I^{*} = \frac{P_{\text{peak}}/2}{B_w} = \frac{65{,}536 \times 700\times 10^{6}}{34 \times 10^{9}} \approx 1{,}350 \tag{§4}$$

where $P$ is attainable performance in TOPS (the paper counts a MAC as 2 operations, so $P_{\text{peak}} = 92$ TOPS), $I$ is the intensity in MACs per weight byte (the paper labels its axis "operations per byte", but its ridge of 1,350 and Table 1's intensities count MACs), $B_w = 34$ GB/s is the weight memory bandwidth and $I^*$ is the ridge point. For a fully connected layer at batch $B$ with int8 weights, $I = B$. Example: MLP0 at batch 200 has a bound of $2 \times 200 \times 34\text{e}9 = 13.6$ TOPS and measures 12.3 (Table 3).

**Accumulator sizing.**

$$N_{\text{acc}} = 2 \times 2^{\lceil \log_2 1350 \rceil} = 2 \times 2048 = 4096, \qquad 4096 \times 256 \times 4\ \text{bytes} = 4\ \text{MiB} \tag{§2}$$

To run at peak, the array must reuse one weight tile across about 1,350 rows of activations, so it needs that many 256-wide accumulators; the designers rounded up to a power of two and doubled it for double buffering.

**Time per weight tile, and the 600 × 600 example.** With an $n \times n$ array, a $K \times N$ int8 weight matrix needs $T = \lceil K/n \rceil \lceil N/n \rceil$ tiles. Loading one tile takes $n^2 / B_w$ seconds and streaming a batch of $B$ rows takes $B/f$ at clock $f$; with double buffering the slower one sets the pace:

$$t \approx T \cdot \max\!\Big(\frac{n^2}{B_w}, \frac{B}{f}\Big) \tag{§7}$$

For LSTM1's $600 \times 600$ matrix at batch 96: $n = 256$ gives $9 \times 1.93\ \mu\text{s} \approx 17\ \mu\text{s}$ (the paper: "a total of 18 µs"); $n = 512$ gives $4 \times 7.7\ \mu\text{s} \approx 31\ \mu\text{s}$ (the paper: 32 µs), while streaming takes only 0.14 µs per tile. Exercise 4 adds the fill and drain and reproduces 18.2 µs and 32.4 µs.

## What to notice in the results

- **Fig. 5 and Table 3 together.** The MLPs and LSTMs sit on the slanted part of the roofline. Table 3's counters say why: their matrix unit is active only 8–13% of cycles, and 44–62% of cycles are weight stalls, plus 13–17% weight shifts. The CNNs are compute-bound (CNN0: 78% active, 86 TOPS).
- **Table 4.** Under the 7 ms 99th-percentile limit, the CPU and GPU must drop to batch 16 and reach 42% and 37% of their best throughput; the TPU runs batch 200 at 80%. Latency, not peak, decides the batch, and the batch decides where you sit on the roofline.
- **Fig. 11.** Scaling memory bandwidth 4× improves the weighted mean about 3×; scaling the clock barely helps; the 512 × 512 array is slightly *worse*. Replacing DDR3 with the K80's GDDR5 raises the geometric mean 2.6× and the weighted mean 3.9× (before host time).
- **Table 8.** Only 14 MiB of the 24 MiB Unified Buffer were ever used: the designers over-provisioned the wrong memory.

## 🏢 Internal pairing

No reading-group recording of this paper was found (Broadcast searched 2026-12-08). The closest pairing is the design of its competitor: *Session 2: Trainium Architecture Overview and Deep Dive w/ Ron Diamant* (https://broadcast.amazon.com/videos/535026; about 85 minutes, estimated from the transcript because Broadcast shows no length), which covers the Trainium1 design choices (FP8, stochastic rounding, software-managed memory) that answer the same questions as §2 and §8.

## Since then (as of December 2026)

- **TPU v2 and v3** moved to training: bf16 multiplies with fp32 accumulation, HBM instead of DDR3 (the §7 lesson), and 128 × 128 MXUs linked into pods.
- **TPU v4** (Jouppi et al., ISCA 2023, [arXiv:2304.01433](https://arxiv.org/abs/2304.01433)): 4,096-chip pods rewired by optical circuit switches, SparseCores for embeddings, 275 bf16 TFLOP/s and 1.2 TB/s per chip. It is this week's skim card.
- **TPU v6e and TPU7x (Ironwood)** went back to a 256 × 256 MXU, and the TPU7x MXU does two bf16 MACs per PE per cycle ([Scaling Book, ch. 2](https://jax-ml.github.io/scaling-book/tpus/)). Norm Jouppi presented Ironwood at Hot Chips 2025 ([session video](https://www.youtube.com/watch?v=Zy3LfsAxc64)).
- **TPU 8** split into a training chip (8t) and an inference chip (8i); in November 2026 Google added TPU 8i Max, two 8i chips in one package with double the compute, SRAM and HBM bandwidth ([Google Cloud video](https://www.youtube.com/watch?v=1lIrk27_I54)). The §7 conclusion, that bandwidth is the lever for inference, is now the product line.
- **AWS Trainium** uses the same weight-stationary design at 128 × 128 (the NKI architecture guides), and AWS's [Trainium3SR](https://www.aboutamazon.com/news/aws/aws-trainium3sr-ai-inference-chip) (1 December 2026) hands decode to a separate SRAM-based chip because decode is weight movement, the Table 3 problem.
- **Research on the array itself:** *Systolic Linear Attention* ([arXiv:2611.06828](https://arxiv.org/abs/2611.06828)) reshapes linear attention for 256-wide MXUs, and MIAO ([arXiv:2611.19722](https://arxiv.org/abs/2611.19722)) gives each stage of a systolic array its own accumulator width, revisiting the §2 accumulator choice.

## Questions

1. Why does the paper's roofline use bytes of *weights* on the x-axis, and why is the intensity of a fully connected layer equal to its batch size?
2. The ridge is "1,350 operations per byte", yet 92 TOPS / 34 GB/s is 2,706. Reconcile the two numbers.
3. Derive the 4,096 accumulators. What would go wrong with 1,350 of them?
4. Why was a 512 × 512 array slower than 256 × 256 on LSTM1, even though it has 4× the MACs? Give both reasons.
5. Table 4 shows the TPU at batch 200 within 7 ms while the GPU must use batch 16. Explain how a deterministic design changes the batch you can use, and how that moves the app on the roofline.

<details><summary>Answers</summary>

1. Activations and partial sums live in the 24 MiB Unified Buffer and 4 MiB of accumulators on chip; only the weights stream from the 8 GiB DDR3 at 34 GB/s, so they set the memory roof. A fully connected layer with an int8 weight matrix does one MAC per weight per example, so each weight byte fetched supports $B$ MACs at batch $B$ (Table 1: MLP0's intensity is 200 at batch 200).
2. The ridge counts MACs: 65,536 MACs × 700 MHz = 4.59e13 MACs/s, divided by 34e9 B/s is 1,350 MACs per weight byte. The 92 TOPS counts each MAC as two operations. On the roofline, the slanted roof is $2 \times I \times 34$ GB/s in TOPS when $I$ counts MACs.
3. Running at peak means reusing each weight tile over about 1,350 activation rows, and each row needs its own 256-wide accumulator, so about 1,350 accumulators. Rounding up to 2,048 gives headroom and a power of two, and doubling to 4,096 lets the compiler fill one half while the other drains (double buffering), so the array never waits. With exactly 1,350 the array would stall each time results were read out.
4. Padding and weight loading. 600 × 600 needs 9 tiles of 256² but 4 tiles of 512², and each 512² tile is 4× the bytes, so 4 × 4 = 16 tile-loads of 64 KiB against 9: about 31 µs against 17 µs at 34 GB/s. Only 34% of the loaded 512² weights are real (61% for 256²). And at batch 96 the array is weight-bound anyway, so more MACs cannot help: streaming takes 0.14 µs per tile against 1.9 µs to load it.
5. Without caches, out-of-order execution or multithreading, the TPU's time per batch is nearly fixed, so its 99th-percentile latency is close to its mean and it can run large batches right up to the limit. The CPU and GPU have long tails, so they must use small batches to keep the 99th percentile under 7 ms. A larger batch means more MACs per weight byte, which moves the app right along the slanted roof: from 16 to 200 MACs per byte for MLP0.

</details>
