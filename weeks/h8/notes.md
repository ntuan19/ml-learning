# Week H8 · Lecture notes: multi-chip and efficient ML

> Companion to [README.md](README.md). Every number here comes from a code block you can run with `~/ml-env/bin/python` (they need only the standard library and NumPy); run them in order, in one session. Answers to the gate, code-reading and system-design questions are collapsed at the bottom.

## 0. Learning objectives

By Sunday you can:

1. Derive the α–β cost of ring, halving-doubling and two-level all-reduce, and pick the right one for a message size (Exercises 1, 7; build Part A).
2. Explain tensor fusion with numbers, and fit α and β to your own measured all-reduce (Exercise 2; build Part B).
3. Derive Megatron's tensor-parallel MLP forward and backward, the f and g operators, and vocabulary-parallel cross-entropy that sends 3 numbers per token (Exercises 9, 10).
4. Compute activation memory under tensor, sequence and pipeline parallelism, and the pipeline bubble of GPipe and 1F1B (Exercises 3, 8).
5. Size a tensor-parallel decode replica, including KV replication and the all-reduce latency floor, and choose between H100 and Trn2 configurations (Exercise 6; build Part C).
6. Prune to 2:4 and keep the mask through fine-tuning, and distill with the right temperature scaling (Exercises 4, 5; D2).

## 1. Why one chip is not enough

Two walls push a model onto many chips. The first is memory. Mixed-precision training with Adam keeps about 16 bytes per parameter: bf16 weights (2) and gradients (2), plus an fp32 primary copy of the weights and the first and second moments (4 + 4 + 4). For a 70.6B-parameter model that is 1.13 TB before any activations, and an H100 holds 80 GB. The second wall is time. Training costs about $6ND$ FLOPs for $N$ parameters and $D$ tokens. At 15 trillion tokens and an assumed 40% of peak, one H100 would need about 500 years.

```python
N, D = 70.6e9, 15e12
assert round(16 * N / 1e12, 2) == 1.13                  # TB of weights + grads + Adam state
years_one_gpu = 6 * N * D / (0.4 * 989e12) / 3.15e7
assert 480 < years_one_gpu < 520
```

So we split the work. **Data parallelism** (DP, Week 10) copies the model and splits the batch. **Tensor parallelism** (TP) splits each matrix multiply. **Pipeline parallelism** (PP) splits the layers. All three need chips to exchange data, and the exchange is almost always a *collective*: an operation that every chip in a group calls together. This week is about what those exchanges cost and how to hide or shrink them.

## 2. Collectives and the α–β model

**Intuition.** Picture p people around a table, each holding a sheet with n numbers, who all need the column sums. Shouting everything at everyone is slow. Passing slices to your right neighbor, adding, and passing on is fast, because everybody talks at once and nobody repeats anything.

**Definitions.** With p ranks each holding a vector of n elements:

- **Reduce-scatter**: rank r ends with the sum, over all ranks, of chunk r (n/p elements).
- **All-gather**: every rank contributes its chunk and ends with all p chunks.
- **All-reduce**: every rank ends with the full sum. All-reduce = reduce-scatter followed by all-gather.

**The α–β model.** Sending one message of k bytes costs $\alpha + k\beta$: α is the fixed cost of a message (software, synchronization, link latency) and β is seconds per byte, one over the link bandwidth. In each step every rank sends one message, all in parallel, so a step costs α plus β times the largest message.

**Ring all-reduce, derived.** Split the vector into p chunks. In reduce-scatter step s (s = 0 … p−2), rank r sends chunk $(r-s) \bmod p$ to rank r+1, which adds it to its own copy. After p−1 steps rank r holds the full sum of chunk $(r+1) \bmod p$. In all-gather step s, rank r sends chunk $(r+1-s) \bmod p$, and the receiver overwrites its copy. Each of the 2(p−1) steps moves n/p elements per rank:

$$T_\text{ring} = 2(p-1)\,\alpha + 2\,\frac{p-1}{p}\,n\beta.$$

The bandwidth term barely grows with p: each byte leaves each rank about twice, however many ranks there are. That is the best possible. In the reduce-scatter half, rank r must receive something derived from every other rank's share of its chunk; in the all-gather half, it must receive the p−1 finished chunks it does not own. Each half needs at least (p−1)/p · n per rank, and the ring meets both bounds. Its weakness is the latency term, which grows linearly in p.

```
step 0 (reduce-scatter)           after p-1 steps          after 2(p-1) steps
r0 --c0--> r1 --c1--> r2           r0 owns sum(c1)           everyone has
 ^                     |           r1 owns sum(c2)           sum(c0..c3)
 +---c3--- r3 <--c2----+           r2 owns sum(c3), r3: c0
```

**Two alternatives.** *Recursive halving then doubling* (for p a power of two) pairs rank r with r XOR 2^k. It exchanges half the data in the first step, a quarter in the next, and so on, then reverses: $2\log_2 p\,\alpha + 2\frac{p-1}{p}n\beta$. It has the same bandwidth term as the ring and logarithmic latency. *Recursive doubling* sends the whole buffer log₂ p times: $\log_2 p\,(\alpha + n\beta)$. It is the fewest steps but moves log₂ p times the data, so it wins only for small messages. NCCL picks between ring and tree algorithms by message size for the same reason.

**Two levels.** A cluster has fast links inside a node (NVLink, NeuronLink) and slower links between nodes. A *hierarchical* all-reduce does a reduce-scatter inside each node, then g parallel all-reduces across nodes (one per GPU "rail", each on n/g bytes), then an all-gather inside the node:

$$T = 2\Big[(g-1)\alpha_1 + \tfrac{g-1}{g} n\beta_1\Big] + 2(N-1)\alpha_2 + 2\tfrac{N-1}{N}\tfrac{n}{g}\beta_2 .$$

The slow network sees only 1/g of the bytes per GPU.

**Worked example.** 1 GB on 8 H100s at 450 GB/s per direction takes 3.89 ms of pure bandwidth time, problem 8 of [drills.md](../../drills.md). On 16 such nodes, with 50 GB/s per GPU between nodes, the two-level version costs 3.89 ms inside the nodes plus 4.69 ms across them.

```python
import math

def ring(n, p, a, b):
    return 0.0 if p == 1 else 2 * (p - 1) * a + 2 * (p - 1) / p * n * b

def doubling(n, p, a, b):
    return math.log2(p) * (a + n * b)

assert round(ring(1e9, 8, 0, 1 / 450e9) * 1e3, 2) == 3.89
inside = 2 * (7 / 8 * 1e9 / 450e9)
across = ring(1e9 / 8, 16, 0, 1 / 50e9)
assert round(inside * 1e3, 2) == 3.89 and round(across * 1e3, 2) == 4.69
# crossover between doubling and ring at p = 64, alpha = 5 us, 50 GB/s
a, b, p = 5e-6, 1 / 50e9, 64
n_star = (2 * (p - 1) - math.log2(p)) * a / (b * (math.log2(p) - 2 * (p - 1) / p))
assert 7.4e6 < n_star < 7.5e6                      # about 7.4 MB
assert doubling(1e6, p, a, b) < ring(1e6, p, a, b) and ring(1e8, p, a, b) < doubling(1e8, p, a, b)
```

Below about 7.4 MB, recursive doubling wins on this cluster; above it, the ring does. The crossover is surprisingly large because a 64-rank ring pays 126 latencies, 0.63 ms, before it moves a byte. NCCL's tuner makes the same kind of choice between its ring and tree algorithms.

**Bus bandwidth.** NCCL's benchmarks report *algorithm bandwidth* n/T and *bus bandwidth* n/T × 2(p−1)/p, the rate each link actually carries. Bus bandwidth is comparable across p. Your build prints it.

## 3. Tensor fusion

The ring is bandwidth-optimal only when n is large enough to bury the 2(p−1)α term. Horovod's authors saw models such as ResNet-101 issue many tiny all-reduces, one per gradient tensor (Sergeev & Del Balso 2018, §7). Their fix, **tensor fusion**, copies the ready tensors of one dtype into a 64 MB buffer, all-reduces the buffer once, and copies the results back. They report up to 65% faster training on models with many layers over plain TCP. PyTorch DDP's gradient buckets (Week 10) are the same idea.

**Worked example.** 100 gradients of 4 KB each on 8 ranks, with α = 10 µs and 10 GB/s:

```python
a, b, p = 10e-6, 1 / 10e9, 8
unfused = 100 * ring(4096, p, a, b)
fused = ring(100 * 4096, p, a, b)
assert round(unfused * 1e3, 2) == 14.07 and round(fused * 1e3, 3) == 0.212
assert unfused / fused > 60
```

The bytes are identical; fusion removes 99 × 14 message latencies. Your build measures the same effect on four processes: 256 tensors of 4 KB take about 360 ms one by one and about 6 ms fused on the reference Mac.

## 4. Megatron tensor parallelism

**Intuition.** Two cooks share one recipe. Split the work so that each cooks a complete part of the dish alone and they combine only at the end, instead of handing every ingredient back and forth.

**The MLP.** The transformer MLP is $Y = \mathrm{GeLU}(XA)$, then $Z = YB$ (Shoeybi et al. 2019, eq. 1). There are two ways to split A across 2 GPUs:

- **By rows** (eq. 2): $X = [X_1, X_2]$, $A = [A_1; A_2]$, so $XA = X_1A_1 + X_2A_2$. GeLU is nonlinear, so $\mathrm{GeLU}(X_1A_1 + X_2A_2) \ne \mathrm{GeLU}(X_1A_1) + \mathrm{GeLU}(X_2A_2)$. You must sum (synchronize) before the GeLU.
- **By columns** (eq. 3): $A = [A_1, A_2]$ gives $[Y_1, Y_2] = [\mathrm{GeLU}(XA_1), \mathrm{GeLU}(XA_2)]$. Each GPU applies GeLU to its own columns, with no communication.

Then split B by rows: $Z = Y_1B_1 + Y_2B_2$, one all-reduce, and add the bias once after it. The whole MLP costs one all-reduce in forward.

```
          X (replicated)
          |  f: identity fwd / all-reduce bwd
   +------+------+
 X A_1          X A_2        A split by columns
 GeLU           GeLU         elementwise: no talk
 Y_1 B_1        Y_2 B_2      B split by rows
   +------+------+
          |  g: all-reduce fwd / identity bwd
          Z  (+ bias once)
```

**Backward, derived.** Let $Z_i = XA_i$, $Y_i = \mathrm{GeLU}(Z_i)$, $\text{out} = \sum_i Y_iB_i$. Given $dO$ (replicated, because g's backward is the identity):

$$dB_i = Y_i^\top dO,\qquad dZ_i = (dO\,B_i^\top)\odot \mathrm{GeLU}'(Z_i),\qquad dA_i = X^\top dZ_i,\qquad dX = \sum_i dZ_i A_i^\top .$$

Every term is local except dX, which sums over ranks: that is the all-reduce in f's backward. f and g are *conjugates*. "Copy to all ranks" and "sum over ranks" are adjoints of each other, so the backward of one is the forward of the other. Exercise 9 asks you to write exactly this, with the exact GeLU derivative $\Phi(z) + z\varphi(z)$.

**Self-attention** is split by heads (§3, Fig. 3b): each rank owns whole heads, so its Q, K, V projections are column slices and the output projection is a row slice, again with one all-reduce. The pitfall: fused QKV weights store Q, K and V side by side. Cutting the fused matrix into tp contiguous blocks hands rank 0 all of Q and half of K. That trains fine from scratch (it is only a relabeling) but breaks every checkpoint conversion. That is debug drill D1.

**Communication per layer.** Two all-reduces in forward and two in backward, each of b·s·h elements. With a ring each sends 2(t−1)/t of that, so Narayanan et al. (2021, §3.2) count $8bsh\frac{t-1}{t}$ elements per layer per device per microbatch. For GPT-3 shapes at t = 8 that is 352 MB of bf16 per layer, per microbatch. This is why TP stays inside a node, where NVLink is about 9× faster than the network.

```python
b, s, h, t = 1, 2048, 12288, 8
elems = 8 * b * s * h * (t - 1) / t
assert round(elems * 2 / 1e6) == 352          # MB per layer per microbatch, bf16
assert 450 / 50 == 9                           # NVLink per direction vs one 400 Gb/s NIC
```

**The vocabulary.** The output layer multiplies by the embedding matrix E (h × v). Megatron splits E by columns, so each rank holds the logits of v/t vocabulary ids. Gathering the logits would move b·s·v numbers. Instead, fuse the GEMM with the loss. Each rank computes its local max, and all-reduce MAX gives the global max m. Each rank computes $\sum \exp(x - m)$ over its ids, and all-reduce SUM gives the partition function. The rank that owns the target id contributes $x_\text{target} - m$, and the others contribute 0, then an all-reduce SUM. The loss is $\log\sum\exp - (x_\text{target} - m)$. That is 3 numbers per token instead of v. The paper describes it as reducing communication from b×s×v to b×s (§3). The gradient is local: softmax minus one-hot, on the rank's own columns (Exercise 10).

```python
import numpy as np
rng = np.random.default_rng(0)
x, tgt = rng.normal(size=(4, 12)) * 5, np.array([0, 5, 6, 11])
full = np.log(np.exp(x - x.max(1, keepdims=True)).sum(1)) + x.max(1) - x[np.arange(4), tgt]
shards = np.split(x, 3, axis=1)                                  # 3 ranks, 4 ids each
m = np.max([s.max(1) for s in shards], axis=0)                   # all-reduce MAX
z = np.sum([np.exp(s - m[:, None]).sum(1) for s in shards], 0)   # all-reduce SUM
xt = np.sum([np.where((tgt >= 4 * r) & (tgt < 4 * r + 4),
                      s[np.arange(4), np.clip(tgt - 4 * r, 0, 3)] - m, 0.0)
             for r, s in enumerate(shards)], axis=0)            # all-reduce SUM
assert np.allclose(np.log(z) - xt, full)
```

**Results.** With 8-way TP inside a DGX-2H server and data parallelism across 64 servers, Megatron trained an 8.3B GPT-2 on 512 V100s at 15.1 PFLOP/s, 76% scaling efficiency against a single GPU at 39 TFLOP/s (30% of peak). It also padded the vocabulary to 51,200, divisible by 128 × 8, so the split stays even.

## 5. Sequence parallelism and activation memory

**What is stored.** Korthikanti et al. (2022, §4.1) count the bytes one layer keeps for backward, with 16-bit activations and 1-byte dropout masks. Attention keeps 11sbh + 5as²b: the QKV input (2sbh), Q and K (4sbh), the softmax output (2as²b), its dropout mask (as²b), the dropped-out scores (2as²b), V (2sbh), the projection input (2sbh) and its dropout mask (sbh). The MLP keeps 19sbh, and the two layer norms keep 4sbh. In total:

$$\text{per layer} = sbh\Big(34 + \frac{5as}{h}\Big). \tag{1}$$

**With TP.** Splitting heads and FFN columns divides the attention and MLP internals by t, but the layer norms, dropouts and block inputs stay replicated: $sbh(10 + \frac{24}{t} + \frac{5as}{ht})$. **Sequence parallelism** (SP) splits those replicated regions along the sequence dimension. It replaces each all-reduce with a reduce-scatter (into the sequence-split region) and an all-gather (out of it), the same bytes as before, and every term is now divided by t: $\frac{sbh}{t}(34 + \frac{5as}{h})$. **Selective recomputation** stores everything except the $5as^2b$ attention-score terms and recomputes those in backward, which is cheap because they cost few FLOPs per byte. **Full recomputation** stores only the layer input, 2sbh.

**Worked example: GPT-3 175B** (s = 2048, b = 1, h = 12288, a = 96, 96 layers, t = 8):

```python
s, b, h, a, t, L = 2048, 1, 12288, 96, 8, 96
sbh = s * b * h
none = sbh * (34 + 5 * a * s / h)
tp = sbh * (10 + 24 / t + 5 * a * s / (h * t))
tp_sp = sbh / t * (34 + 5 * a * s / h)
sel_sp = sbh * 34 / t
assert 5 * a * s / h == 80                          # attention scores dominate at s = 2048
assert [round(x / 2**20) for x in (none, tp, tp_sp, sel_sp)] == [2736, 552, 342, 102]   # MiB per layer
assert round(L * tp_sp / 2**30, 1) == 32.1          # eq. (5): first pipeline stage holds L layers
assert round(L * sel_sp / 2**30, 1) == 9.6
```

Two lessons. At long sequence lengths the 5as/h term (80 here, against 34) is most of the memory, which is why selective recomputation targets it. And the first pipeline stage holds activations for p microbatches of L/p layers, that is L layers' worth whatever p is (eq. 5). PP does not shrink activation memory on stage 0.

## 6. Pipeline parallelism

**Intuition.** An assembly line. Stage s works on microbatch j while stage s+1 works on j−1. The cost is the time the line takes to fill and drain.

**The bubble, derived.** With p stages and m microbatches, each taking $t_f$ forward and $t_b$ backward per stage, the last stage cannot start until p−1 forwards have passed, and the first stage idles for p−1 backwards at the end. The idle time per stage is $t_{pb} = (p-1)(t_f + t_b)$, the useful time is $t_{id} = m(t_f+t_b)$, and

$$\text{bubble fraction} = \frac{t_{pb}}{t_{id}} = \frac{p-1}{m}$$

(Narayanan et al. 2021, §2.2.1). Shrink it with more microbatches (m ≫ p).

**Memory: GPipe vs 1F1B.** GPipe runs every forward, then every backward, so each stage stashes the activations of all m microbatches. PipeDream-Flush (1F1B) runs p − s − 1 warm-up forwards on stage s, then alternates one forward with one backward. Stage s holds at most p − s microbatches, and the bubble is unchanged. Your Exercise 8 simulator shows peak in-flight counts of [m, m, …] for GPipe and [p, p−1, …, 1] for 1F1B.

**Interleaving.** Give each device v non-adjacent chunks of layers. The bubble shrinks to $\frac{1}{v}\cdot\frac{p-1}{m}$, but point-to-point traffic grows v-fold, and m must be a multiple of p in Megatron's implementation (§2.2.2).

```python
p, m = 8, 32
assert (p - 1) / m == 0.21875 and (p - 1) / m / 2 == 0.109375          # v = 2 halves it
# makespan for uniform stages: (m + p - 1)(t_f + t_b)
tf, tb = 1.0, 2.0
assert (m + p - 1) * (tf + tb) / (m * (tf + tb)) - 1 == (p - 1) / m
```

**What PP sends.** Only the activation at a stage boundary, b·s·h elements per microbatch, point to point. With TP inside each stage the t ranks would send identical copies, so Megatron sends 1/t of it from each rank and all-gathers on the far side over NVLink (the scatter/gather optimization, §4.1, up to 11% faster). PP's traffic is tiny compared with TP's, which is why PP crosses nodes and TP does not.

## 7. Putting it together

Narayanan et al. distill three takeaways (§3):

1. Use TP up to the GPUs in one server (8), and pipeline across servers.
2. Use a model-parallel size M = t · p just large enough for the model to fit, and data parallelism to scale out.
3. The best microbatch size depends on the model; measure it.

With these rules, PTD-P trained a 1-trillion-parameter GPT on 3,072 A100s at 502 PFLOP/s, 52% of peak.

**When is DP cheap enough?** DP all-reduces 2N bytes of bf16 gradients each step, which overlaps with the backward pass, about 4N FLOPs per token. Compute hides the ring when $4NB_\text{local}/C \ge 4N/W$, that is when each GPU processes at least C/W tokens per step. With a two-level all-reduce, only 1/8 of the bytes cross the 50 GB/s NIC.

```python
C, W, g = 989e12, 50e9, 8
assert round(C / W) == 19780           # tokens per GPU if every byte crossed the NIC
assert round(C / (g * W)) == 2472      # two-level all-reduce: about 2,500 tokens per GPU
```

The second number matches the Scaling Book's rule of thumb for H100 clusters (ch. 12): data parallelism needs a couple of thousand tokens per GPU per step to stay compute-bound. The system-design answer at the bottom applies all of this to a 70B model on 1,024 H100s.

## 8. Multi-chip inference

Decode reads every weight and every sequence's KV cache once per step, so it is memory-bound (Week H1). Tensor parallelism splits the weights t ways, so each chip reads 1/t of them. That is the main reason to use TP for serving. Three details change the arithmetic:

- **KV heads.** Llama-3-70B has 64 query heads but only 8 KV heads (grouped-query attention). Up to t = 8, each chip stores 8/t KV heads. Beyond 8, each chip still needs one whole KV head, so the cache is *replicated* t/8 times, and TP=16 holds barely more sequences than TP=8.
- **Two all-reduces per layer** (after attention and after the MLP), each of batch × d_model activations. At decode batch sizes these messages are kilobytes, so their cost is the latency floor, not bandwidth.
- **The floor is real.** Taneja et al. (2026) measure a vLLM two-shot all-reduce of 8 KB at TP=8 on Hopper at about 5 µs. At TP=8, all-reduce is about 30% of a Llama-3.1-8B decode step, and TP=8 only cuts time per output token from 2.73 ms to 1.43 ms.

**Worked example.** Llama-3-70B, 8 × H100, TP=8, one sequence of 4K tokens:

```python
P, L, d = 70.6e9, 80, 8192
w = P * 2 / 8                                   # bytes of weights per GPU
kv_tok = 2 * L * 1 * 128 * 2                    # one KV head per GPU: 40,960 B per token
t_mem = (w + 4096 * kv_tok) / 3.35e12
t_ar = 5e-6 + 2 * 7 / 8 * (1 * d * 2) / 450e9   # latency + bandwidth for 16 KB
t_comm = 2 * L * t_ar
assert round(t_mem * 1e3, 2) == 5.32 and round(t_comm * 1e3, 2) == 0.81
assert 0.13 < t_comm / (t_mem + t_comm) < 0.14
assert int((80e9 - w) // (4096 * kv_tok)) == 371  # max sequences at 4K: Week H1's number
```

At batch 1 communication is already 13% of the step, and it grows with batch through the bandwidth term. Your Exercise 6 planner and build Part C turn this into a design choice. Week H1's 1,012-sequence figure for a 16-chip Trn2 instance assumed perfect KV sharding. With replication, one TP=16 replica holds 561 sequences, while two TP=8 replicas on the same instance hold 1,018.

```python
kv16 = 2 * L * 1 * 128 * 2                      # TP=16 still stores one KV head per chip
hbm = 96 * 2**30
assert int((hbm - P * 2 / 16) // (4096 * kv16)) == 561
assert 2 * int((hbm - P * 2 / 8) // (4096 * kv16)) == 1018
```

## 9. Pruning and 2:4 sparsity

**Intuition.** Pruning is editing a draft: cut the words that carry least meaning, then reread and smooth the text (fine-tune) so it still flows.

**Magnitude pruning.** Remove the weights with the smallest |w|. *Granularity* decides whether the hardware can use the result. Fine-grained (any weight) keeps accuracy best but needs sparse kernels that rarely beat dense ones on GPUs. Channel pruning removes whole rows or columns, so the matrices simply shrink, but it costs more accuracy per FLOP saved. **N:M semi-structured** sparsity sits between them. In every group of M consecutive weights along the input dimension, keep N. NVIDIA's sparse tensor cores (since Ampere) run 2:4 at twice the dense math rate (Mishra et al. 2021). The MIT 6.5940 lectures cover *sensitivity analysis* (prune each layer alone and watch accuracy) and *iterative* prune-and-fine-tune. The lab adds **Wanda**, which scores each weight by |w| times the norm of its input activation.

**The 2:4 format.** Store the 2 kept values per group, so the matrix has half the columns, plus 2-bit indices giving each value's position in its group (Mishra et al. §3.1). For the row [1, 0, 0, 2, 0, 3, 4, 0] the values are [1, 2, 3, 4] and the indices are [0, 3, 1, 2]. A group with extra zeros still stores 2 values, so every group is the same size. Storage per 4 dense values:

```python
fp16 = (2 * 16 + 2 * 2) / (4 * 16)     # 36 of 64 bits
int8 = (2 * 8 + 2 * 2) / (4 * 8)       # 20 of 32 bits
assert fp16 == 0.5625 and int8 == 0.625  # saves about 44% and 38%, as the paper says
```

**Keeping the mask.** After pruning you fine-tune. Masking the gradient is not enough if the optimizer has state. A momentum buffer (or Adam's moments) from dense training keeps pushing pruned weights away from zero, and they regrow. Re-apply the mask to the weights after every optimizer step. That is debug drill D2, and it is why the lab's pruner keeps its masks.

**2026 view.** Qin (2026) finds that on current GPUs lowering precision usually beats adding 2:4 sparsity. At the lowest precision, 2:4 still gives 1.3–1.7× speedups on linear layers, and Blackwell's sparse FP4 uses a 4:8 pattern. Your `nm_prune_mask(W, n=4, m=8)` handles that.

## 10. Knowledge distillation

**Intuition.** A student learns more from a teacher who says "probably a cat, maybe a fox, certainly not a truck" than from an answer key that says only "cat".

**The loss** (Hinton, Vinyals & Dean 2015, §2). Soften both distributions with a temperature T, $p^T = \mathrm{softmax}(z/T)$, and train the student on

$$\mathcal{L} = \alpha\,T^2\,\mathrm{KL}\big(p_\text{teacher}^T \,\|\, p_\text{student}^T\big) + (1-\alpha)\,\mathrm{CE}(z_\text{student}, y).$$

**Why T².** The gradient of the soft term with respect to student logit $z_i$ is $\frac{1}{T}(p_i^T - q_i^T)$, where q is the teacher. For large T, $p_i^T \approx \frac{1}{K}\big(1 + \frac{z_i - \bar z}{T}\big)$, so the difference is O(1/T) and the gradient is O(1/T²). Multiplying by T² keeps the soft term's gradient the same size as you tune T, so α keeps its meaning. In the same limit the gradient becomes $(z_i - v_i)/K$ for zero-mean logits: distillation at high temperature is matching logits (Hinton §2.1).

```python
import numpy as np
rng = np.random.default_rng(1)
zs, zt = rng.normal(size=20), rng.normal(size=20)
zs, zt = zs - zs.mean(), zt - zt.mean()
sm = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
grad = lambda T: T**2 * (sm(zs / T) - sm(zt / T)) / T          # d(T^2 KL)/dz_s
g10, g20, g1000 = (np.linalg.norm(grad(T)) for T in (10, 20, 1000))
assert abs(g10 / g20 - 1) < 0.05                                 # T^2 keeps the scale
assert np.allclose(grad(1000), (zs - zt) / 20, atol=1e-3)        # logit matching
```

The KL must be teacher-first (forward KL), the hard-label term uses T = 1, and the teacher's logits must be detached. Exercise 4 tests all three.

## 11. Common mistakes

- **Counting NVLink both ways.** H100 NVLink is 900 GB/s *bidirectional*, about 450 GB/s each way. An all-reduce model needs the per-direction figure.
- **Quoting sparse peak FLOPs.** The H100 page lists 1,979 bf16 TFLOP/s "with sparsity"; dense is 989.
- **Forgetting the 2(p−1)/p.** A ring moves about 2n per rank, not n, and not (p−1)n.
- **Tiny all-reduces.** One collective per gradient tensor pays α hundreds of times. Fuse or bucket.
- **Splitting a fused QKV weight contiguously** (D1).
- **Masking only gradients** under a stateful optimizer (D2).
- **Adding the row-parallel bias on every rank** before the all-reduce: it gets counted t times.
- **TP across nodes.** 8bsh(t−1)/t per layer per microbatch over a 50 GB/s NIC stalls everything.
- **TP beyond the KV heads for serving.** KV replication eats the memory you split the weights for.
- **The wrong temperature in the hard-label loss**, or KL(student ‖ teacher).

## 12. How this is used in practice in 2026

- Training stacks combine all of these: TP and SP inside the NVLink domain, context parallelism for long sequences, PP across nodes, and FSDP- or ZeRO-style data parallelism across everything. Megatron Core 0.20 (October 2026) ships Megatron-FSDP v2 and a *Generalized Tensor Parallelism* layer. Its paper (Fan, Narayanan et al., November 2026) treats DP, TP, SP, CP and FSDP as special cases of one sharding scheme.
- PyTorch 2.15 (October 2026) makes a rewritten NCCL backend the default and adds one-sided transfers through NIXL, the kind of transport that disaggregated serving uses to move KV caches.
- NCCL 2.32 adds hierarchical copy-engine all-gathers and Blackwell-specific cost models. The *Every Microsecond Matters* work (GPU MODE Lecture 113, paper July 2026) gets NCCL collectives close to the speed of light: the α of your model is still where the engineering goes.
- Serving engines use TP within a node and replicas across nodes. Small-message all-reduce latency is an active research target (SiFAR, July 2026).
- Sparsity in production is mostly 2:4 for weights at moderate precision, while the 2026 evidence favors lower precision first. Distillation is the standard way to make small models, from logit distillation as in this week to distilling the reasoning traces of large models.

See the README's 🆕 section for the sources.

---

<details>
<summary>✅ Gate answers</summary>

1. **Ring all-reduce cost and its bound.** $2(p-1)\alpha + 2\frac{p-1}{p}n\beta$. Each rank must receive (p−1)/p · n for its reduce-scatter chunk and (p−1)/p · n of finished chunks, so the bandwidth term is optimal. The latency term is linear in p, which is why small messages prefer tree or doubling algorithms.
2. **Why Megatron splits A by columns and B by rows.** Column-splitting A lets each rank apply the nonlinear GeLU to its own columns without communication. Row-splitting B turns the second matmul into a sum of local products, one all-reduce (g) in forward, with the bias added once. f is identity forward and all-reduce backward (dX sums each rank's share), and g is the reverse: they are adjoints.
3. **Bubble and memory.** The bubble fraction is (p−1)/m for both GPipe and 1F1B. GPipe stashes m microbatches per stage, while 1F1B stashes at most p − s on stage s. Interleaving with v chunks divides the bubble by v and multiplies point-to-point traffic by v.
4. **Why TP stops at the node boundary.** It sends 8bsh(t−1)/t elements per layer per microbatch, on the critical path. NVLink is about 9× faster per GPU than a 400 Gb/s NIC, so crossing nodes would make every layer wait. PP sends only bsh per microbatch at a stage boundary, point to point, and DP's all-reduce overlaps with backward.
5. **TP=16 vs two TP=8 replicas of Llama-3-70B on 16 Trn2 chips.** With 8 KV heads, TP=16 must replicate the KV cache, so it fits 561 sequences at 4K against 1,018 for two TP=8 replicas. It also runs 16-way all-reduces. Unless a single sequence needs the lower latency, two TP=8 replicas win.
6. **2:4 sparsity and distillation.** 2:4 keeps 2 of every 4 weights along the input dimension and stores 2-bit positions, so the fp16 weight takes 56% of its dense size and sparse tensor cores run it at twice the dense math rate. Distillation's soft-target gradient scales as 1/T², so the loss multiplies the KL by T² to keep it comparable with the hard-label term as T changes.

</details>

<details>
<summary>🔍 Code-reading answers (Megatron Core <code>tensor_parallel/mappings.py</code> and <code>cross_entropy.py</code> at <code>f7aa73b</code>)</summary>

1. **f and g.** `_CopyToModelParallelRegion` (lines 205–222) is f: forward returns the input unchanged, and backward calls `_reduce`, an all-reduce. `_ReduceFromModelParallelRegion` (225–241) is g: forward all-reduces, and backward passes the gradient through. The input to a tensor-parallel region is replicated, so its true gradient is the sum of the gradients each rank computes. The output of a region is the sum of partial results, so each partial result receives the full output gradient.
2. **`_reduce` (26–41)** calls `input_.contiguous()` before `torch.distributed.all_reduce`, because the collective works on one contiguous buffer. If the input was not contiguous, that line makes a copy, the all-reduce writes into the copy, and the caller's original tensor stays un-reduced. The comment says callers must use the returned value. Ignoring it gives a model that is correct at TP=1 and silently wrong at TP>1.
3. **`_gather_along_last_dim` (88–104)** all-gathers into the *first* dimension, then chunks and concatenates along the last. `all_gather_into_tensor` writes each rank's block contiguously, one after another, which is concatenation along dim 0. Gathering along the last dim needs the extra rearranging copy.
4. **`_GatherFromSequenceParallelRegion.backward` (304–356)** reduce-scatters when `tensor_parallel_output_grad` is true. The computation after the gather is tensor-parallel (for example a column-parallel linear), so each rank's gradient for the gathered input is a partial sum that must be added and handed back as sequence shards. When the computation after the gather is duplicated, every rank already has the full gradient, so it just splits. This is Korthikanti's g: all-gather forward, reduce-scatter backward.
5. **`cross_entropy.py`** makes exactly the three all-reduces of your Exercise 10: MAX of the local maxima (line 130), SUM of the predicted logits (146–148) and SUM of the exp-sums (150–152). Note line 42, `vocab_parallel_logits -= logits_max`, and line 62, `torch.exp(..., out=exp_logits)`. They work in place on the output of `.float()` (line 25), which *is* the caller's tensor when the logits are already fp32. Megatron accepts that because the (b·s, v/t) fp32 logits are the largest activation in the model and are dead after the loss, and the same buffer is saved as the softmax for backward. Your exercise forbids it so that the tests can compare inputs.

</details>

<details>
<summary>🎤 System-design outline: a training-parallelism plan for a 70B dense model on 1,024 H100s</summary>

**Prompt.** Train a 70.6B-parameter Llama-style model (80 layers, d_model 8192, 64 heads, 8 KV heads, FFN 28,672) on 15T tokens at sequence length 4,096, using 128 nodes of 8 H100s (NVLink inside a node, 8 × 400 Gb/s NICs per node). Give the parallelism layout, the memory per GPU, the expected time, and the risks.

**Requirements.** Fit in 80 GB per GPU with headroom. Keep the global batch near 4M tokens (1,024 sequences). Aim for at least 35–40% of peak. Survive node failures.

**Memory model.**
- Weights, gradients and Adam state take 16 bytes per parameter, 1.13 TB in total.
- With TP=8 and PP=4 (M = 32 GPUs per model copy), each GPU holds 1/32: 35 GB without sharding.
- Add ZeRO-1 (optimizer state sharded over DP = 32): (2 + 2) · N/32 + 12 · N/(32 · 32) = 8.8 + 0.8 ≈ 9.7 GB.
- Activations with TP + SP + selective recompute: sbh · 34/t per layer = 143 MB at b = 1. Stage 0 under 1F1B holds L = 80 layers' worth: 11.4 GB. That is an approximation: the formula assumes standard multi-head attention, and grouped-query attention stores less.

**Layout.**
- TP = 8 inside each node (takeaway 1). Its 8bsh(t−1)/t per layer stays on NVLink.
- PP = 4 across nodes with interleaved 1F1B, v = 2. With b = 1 and 32 sequences per DP replica, m = 32, so the bubble is 3/32 = 9.4% without interleaving and 4.7% with it.
- DP = 32 across pipelines, with a two-level all-reduce overlapped with backward. Each GPU sees 32 × 4,096 / 32 = 4,096 tokens per step at the TP group level, above the ~2,500-token DP threshold of §7.
- Alternative: FSDP + TP without PP. That avoids the bubble but all-gathers weights every layer across nodes. Compare both with a measured step, not a formula.

**Time.** 6 · 70.6e9 · 15e12 = 6.35e24 FLOPs. At an assumed 40% MFU on 1,024 × 989 TFLOP/s, that is about 1.6e7 s ≈ 182 days. Either accept it, add GPUs (DP scales until the per-GPU batch falls below the threshold), or cut tokens.

**Evaluation.** Track MFU, step-time breakdown (compute, exposed communication, bubble) and loss curves against a small-scale reference, and run a scaling test at 64, 256 and 1,024 GPUs before the full run.

**Risks.**
- Stragglers and failures. At this scale, plan checkpointing every hour or so and automatic restarts.
- Stage-0 memory spikes from embeddings and the loss.
- Uneven pipeline stages: the first and last hold the embedding and output layers.
- Network congestion from DP all-reduces colliding with PP traffic.
- Numerical divergence that appears only at large batch.

**Cost.** GPU-hours = 1,024 × 24 × 182 ≈ 4.5M. Multiply by the provider's hourly price per GPU from its pricing page.

```python
N = 70.6e9
assert round((4 * N / 32 + 12 * N / 1024) / 1e9, 1) == 9.7
assert round(4096 * 8192 * 34 / 8 / 1e6) == 143 and round(80 * 4096 * 8192 * 34 / 8 / 1e9, 1) == 11.4
assert round(6 * N * 15e12 / (1024 * 989e12 * 0.4) / 86400) == 182
assert round(1024 * 24 * 182 / 1e6, 1) == 4.5
```

</details>
