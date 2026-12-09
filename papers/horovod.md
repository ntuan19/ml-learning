# Horovod: fast and easy distributed deep learning in TensorFlow

**Alexander Sergeev and Mike Del Balso (Uber), arXiv preprint 2018** · [arXiv:1802.05799](https://arxiv.org/abs/1802.05799) (v3, February 2018) · Week [h8](../weeks/h8/README.md) · Exercise: `weeks/h8/exercises.py` #2 (`fusion_buckets`, `fused_allreduce_time`) and #7 (`ring_allreduce_sim`); build Parts A and B

> **Why it matters:** This short paper is where ring all-reduce went mainstream for deep learning. It replaced parameter servers in data-parallel training, and it introduced *tensor fusion*, the batching of small gradients that every framework now does (PyTorch DDP calls them buckets). Your build re-implements both and measures why they matter.

## Reading map (~0.5 h)

Section numbers and titles are copied from the paper (arXiv v3, 10 pages). The paper numbers no equations, so this guide tags its formulas by section, for example \tag{§3}.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Skim | Uber's motivation: training jobs that ran for a week or longer |
| §2 Going distributed | Read | Fig. 1: standard distributed TensorFlow wasted about half of 128 GPUs |
| §3 Leveraging a different type of algorithm | **Read** | Fig. 2 (data parallelism), Fig. 3 (parameter servers and their bottleneck), Fig. 4 and the ring-allreduce paragraph: 2(N−1) exchanges per node, add then replace |
| §4 Introducing Horovod | Read | Built from Baidu's draft ring-allreduce, then swapped onto NCCL 2 for multi-machine rings |
| §5 Distributing your training job with Horovod | Skim | Listing 1: four changes to a single-GPU program, launched with `mpirun` |
| §6 Horovod Timeline | Skim | Fig. 5: a trace of every rank's phases; the ancestor of today's profiler timelines |
| §7 Tensor Fusion | **Read with a pen** | The six-step algorithm and the 64 MB default buffer; Exercise 2 implements step 1 |
| §8 Horovod Benchmarks | Read | Fig. 6 (88% scaling efficiency on TCP) and Fig. 7 (what RDMA buys, and for which model) |
| §9 Next steps | Skip | 2018 roadmap |

## The key idea in plain English

With a parameter server, every worker sends its gradients to a few central machines and waits for the average, so those machines' network links become the bottleneck as workers are added. Ring all-reduce has no center. Each worker talks only to its two neighbors, passing chunks around the ring twice: once adding, once copying. Every link carries the same small share, so adding workers barely adds time per byte. The catch is that each of the 2(N−1) steps costs a fixed overhead. Models with hundreds of small gradient tensors would pay that overhead hundreds of times. Tensor fusion therefore packs ready tensors into one buffer and reduces it in one go, like a courier who waits a moment to fill the van instead of driving each envelope separately.

## Key equations

The paper gives the ring's structure in words (§3); written as a cost in the α–β model of the notes (§2), for N workers and n bytes:

$$T_\text{ring} = 2(N-1)\,\alpha + 2\,\frac{N-1}{N}\, n\,\beta \tag{§3}$$

where α is the per-message cost, β the time per byte on one link, and 2(N−1) the number of exchanges each node makes ("each of N nodes communicates with two of its peers 2 ∗ (N − 1) times"). The paper cites Patarasuk and Yuan for the bandwidth-optimality of this algorithm.

Tensor fusion (§7) reduces B buckets instead of k tensors:

$$T_\text{fused} = \sum_{\text{buckets } j} \Big[2(N-1)\,\alpha + 2\,\frac{N-1}{N}\, n_j\,\beta\Big] = 2(N-1)\,B\,\alpha + 2\,\frac{N-1}{N}\Big(\sum_j n_j\Big)\beta \tag{§7}$$

The bandwidth term is unchanged; the latency term shrinks from k to B messages.

**Worked example** (notes §3): 100 gradients of 4 KB on 8 workers with α = 10 µs and 10 GB/s take 14.07 ms one by one and 0.21 ms fused into one bucket. Your build measures a 50× gap for 256 tensors on four local processes.

## What to notice in the results

- **Fig. 1 against Fig. 6.** The same two models (Inception V3, ResNet-101) on the same 25GbE TCP network. Standard distributed TensorFlow left about half of 128 GPUs idle; Horovod reached 88% scaling efficiency, about twice as fast. The algorithm, not the hardware, changed.
- **§7's 65%.** Tensor fusion gave up to 65% improvement for models with many layers on unoptimized TCP, exactly where the α term hurts most.
- **Fig. 7.** RDMA helped Inception V3 and ResNet-101 by only 3–4% (they were already compute-bound) but VGG-16 by 30%. VGG-16 has many parameters in its fully connected layers and few layers, so its critical path is communication. The lesson generalizes: estimate the bytes per FLOP of your model before buying network.

## 🏢 Internal pairing

[Broadcast: *Distributed Training with Apache MXNet using Horovod*](https://broadcast.amazon.com/videos/124022) 🏢 (needs VPN/Midway). It contrasts parameter servers with ring all-reduce, then demonstrates Horovod with MXNet. The page shows no running time; the transcript suggests about 65 minutes (estimated, checked 2026-12-08). Optional: watch the parameter-server-versus-ring part (about the first third) after §3.

## Since then (as of December 2026)

- **PyTorch DDP** (Li et al. 2020, [arXiv:2006.15704](https://arxiv.org/abs/2006.15704)) built gradient bucketing into the framework and overlaps each bucket's all-reduce with the rest of the backward pass (Week 10). Fusion became the default, not an add-on.
- **Beyond rings.** NCCL chooses between ring and tree algorithms by message size, and its 2026 releases keep attacking α: [NCCL 2.32](https://github.com/NVIDIA/nccl/releases/tag/v2.32.3-1) (September 2026) adds hierarchical copy-engine all-gathers. *Every Microsecond Matters* ([arXiv:2607.16100](https://arxiv.org/abs/2607.16100), July 2026) brings collectives within 7% of the hardware's speed of light.
- **Sharded data parallelism** (ZeRO, FSDP) replaced the plain all-reduce with reduce-scatter plus all-gather, the two halves of Horovod's ring, so that each worker stores only a shard of the optimizer state.
- **Horovod itself** is no longer maintained: its [GitHub repository](https://github.com/horovod/horovod) is archived, and its last release is v0.28.1 from June 2023 (checked 2026-12-08). Its ideas live on in every framework.

## Questions

1. Why does a single parameter server become a bottleneck as workers are added, while ring all-reduce does not? Answer with the bytes each link carries.
2. In the ring, what happens in the first N−1 steps and in the second N−1 steps, and why are both needed?
3. Horovod fuses tensors only when they have the same data type. Why?
4. Why did RDMA speed up VGG-16 by 30% but ResNet-101 by only 3–4%?
5. With α = 50 µs, 10 GB/s and 16 workers, how many 4 KB tensors fused into one bucket make the bandwidth term equal the latency term?

<details><summary>Answers</summary>

1. With W workers and one server, the server's link receives W·n bytes of gradients and sends W·n bytes of averaged parameters per step, so its time grows linearly in W. In the ring every link carries 2(N−1)/N · n ≈ 2n per step, whatever N is. (Several servers split the load, but then the traffic becomes all-to-all, as §3 notes.)
2. The first N−1 steps are a reduce-scatter: each node adds the chunk it receives, and afterwards owns one fully reduced chunk. The second N−1 steps are an all-gather: each node replaces its copy with the finished chunk it receives, so all nodes end with every reduced chunk. Without the second half, each node would hold only 1/N of the result.
3. The fused buffer is one contiguous array handed to a single all-reduce call, which has one element type. Mixing types would need conversions, which cost time and could lose precision (fp16 gradients summed in a buffer of another type).
4. VGG-16 has about 138M parameters, most in its fully connected layers, and few layers to overlap communication with, so its step time was dominated by sending gradients and a faster network helped directly. ResNet-101 and Inception V3 have fewer parameters for their compute and were already mostly compute-bound, so the network was not on the critical path.
5. Latency term: 2 · 15 · 50 µs = 1.5 ms. Bandwidth term for k tensors: 2 · 15/16 · 4096k / 10e9 = 0.768 µs · k. They are equal at k ≈ 1,950 tensors, about 8 MB. A 64 MB buffer is therefore bandwidth-dominated, which is the point of its size.

</details>
