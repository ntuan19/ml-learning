# Week 23 lecture notes · Inference and serving

These notes are the lesson. Read them with a pen, and run every code block top to bottom in one session: each `assert` checks a claim from the text. The running example is Qwen3-8B, the model you serve in the build.

**Notation.** $L$ layers, $H$ query heads, $H_{kv}$ key/value heads, head size $d_h$. A *step* is one forward pass of the engine. $B$ is the number of sequences in a decode step, $n$ the output length of a request, $\lambda$ the arrival rate in requests per second. Times are in seconds unless a key ends in `_ms`.

## 0. Learning objectives

By the end you can:
1. Compute the weight and KV-cache memory of a model, and explain why decode is memory-bound while prefill is compute-bound.
2. Define TTFT, TPOT, ITL, end-to-end latency, throughput and goodput exactly as `vllm bench serve` does, and predict a server's batch and TPOT from its arrival rate with Little's law.
3. Implement a paged KV-cache block manager with copy-on-write, attention through block tables, and a continuous-batching scheduler step with chunked prefill and preemption.
4. Quantize weights to INT8, INT4 and FP8, bound the error, and say what each format trades away.
5. Prove that speculative sampling outputs exactly the target distribution, and derive its expected speedup.

## 1. Prefill, decode and the memory wall

**Intuition.** Generating text has two phases. *Prefill* reads the whole prompt in one forward pass: thousands of tokens share each weight read, so the GPU's math units stay busy. *Decode* then produces one token per step per sequence, and every step has to stream all the weights from memory again. Think of a chef who must walk to the basement pantry for every dish. Cooking one dish per trip wastes the walk; cooking 64 dishes per trip is what batching buys.

**The arithmetic.** A decode step for $B$ sequences multiplies a $(B, d)$ activation by each weight matrix. With $N$ weight parameters stored in $w$ bytes each, the step does about $2NB$ FLOPs and reads at least $Nw$ bytes. Its *arithmetic intensity* is $2NB/(Nw) = 2B/w$ FLOPs per byte: 1 FLOP/byte at $B = 1$ in BF16. An H100 SXM can do about 300 BF16 FLOPs in the time it reads one byte (989 TFLOP/s against 3.35 TB/s) (Week H1 builds this roofline). So small-batch decode leaves the math units idle more than 99% of the time. Prefill of a $T$-token prompt has intensity about $T$, so it is compute-bound at once.

**The KV cache.** Attention at step $t$ needs the keys and values of every earlier token. Recomputing them would cost a full prefill per step, so you store them. Per token the cache holds
$$\text{bytes/token} = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot \text{bytes per element},$$
where the 2 counts K and V. Grouped-query attention (GQA) shrinks it by $H/H_{kv}$.

**Worked example (Qwen3-8B, BF16).** $L = 36$, $H_{kv} = 8$, $d_h = 128$: $2 \cdot 36 \cdot 8 \cdot 128 \cdot 2 = 147{,}456$ bytes = 144 KiB per token, so an 8,192-token context holds 1.125 GiB. The weights are 16.4 GB. On an 80 GB H100 with 90% given to vLLM (the long-time default of `gpu_memory_utilization`; since v0.34 vLLM sizes the cache from the memory actually free after warm-up, so expect somewhat more), about $72 - 16.4 = 55.6$ GB remain for the cache: roughly 377K tokens, or 46 full 8K conversations. Each decode step reads the 13.9 GB of non-embedding weights plus the 1.24 GB `lm_head` (the embedding table is only gathered, one row per token), about 15.1 GB in total. At a sustained 2 TB/s that is about 7.6 ms, a floor of roughly 130 tokens per second for one sequence.

```python
L, Hkv, dh = 36, 8, 128
kv = 2 * L * Hkv * dh * 2
assert kv == 147_456 and kv * 8192 / 2**30 == 1.125
free = 0.9 * 80e9 - 16.38e9
assert 370_000 < free / kv < 380_000          # tokens of KV cache
step_bytes = 6.95e9 * 2 + 151_936 * 4096 * 2  # non-embedding weights + lm_head, BF16
assert abs(step_bytes / 2e12 * 1e3 - 7.57) < 0.01   # ms per step at 2 TB/s
```

Every serving technique this week attacks one of two costs: the bytes read per generated token (batching, quantization, speculative decoding) or the memory a sequence occupies (paging, prefix sharing, KV quantization).

## 2. Measuring a server

A serving benchmark sends requests at some arrival rate and records, per request, when each streamed chunk arrived. From that you get:

- **TTFT** (time to first token): request sent to first token received. It contains queueing plus prefill.
- **TPOT** (time per output token) of one request: $(\text{latency} - \text{TTFT})/(n - 1)$. The first token belongs to TTFT, so the other $n - 1$ share the rest. It is undefined for $n = 1$.
- **ITL** (inter-token latency): every gap between consecutive streamed chunks, pooled over all requests. Long replies contribute more gaps than short ones.
- **E2EL**: end-to-end latency of the request.
- **Throughput:** completed requests, or output tokens, per second of wall-clock time.
- **Goodput** (DistServe): requests per second that meet *every* latency target, for example TTFT ≤ 500 ms and TPOT ≤ 50 ms.

Means hide tails. A chat product lives or dies by p99 TTFT, so report medians and high percentiles.

**ITL is not TPOT.** With speculative decoding, one chunk can carry several tokens. vLLM's documentation gives the example: a request with TTFT 100 ms that ends at 180 ms with 5 tokens, streamed in chunks at 140 and 180 ms. ITL sees two 40 ms gaps; TPOT is $80/4 = 20$ ms. The user saw 4 tokens in 80 ms, so TPOT is the honest number.

```python
ttft, latency, n, itl = 0.100, 0.180, 5, [0.040, 0.040]
assert abs((latency - ttft) / (n - 1) - 0.020) < 1e-12 and sum(itl) / len(itl) == 0.040
```

Exercise 1 reimplements `calculate_metrics` from `vllm/benchmarks/serve.py`, including its edge cases: failed requests are dropped, a one-token reply is left out of TPOT statistics but counts as TPOT = 0 for goodput, SLOs are inclusive, the standard deviation is the population one, and empty lists report 0. The build then checks that your function reproduces vLLM's numbers on real runs.

## 3. Continuous batching: the operating point and the scheduler

**Static vs continuous batching.** A static batch is a bus that waits until it is full and lets nobody off until the last passenger arrives: short replies sit idle while the longest one finishes. Continuous (iteration-level) batching, introduced by Orca, is a tram: at every step finished sequences leave and waiting ones board. Decode steps now always run at whatever batch the traffic supports.

### 3.1 Derivation: the operating point from Little's law

Model a decode-only server. A step with $B$ running sequences takes $t(B) = t_0 + t_1 B$: $t_0$ is reading the weights once, $t_1$ the extra cost per sequence (mostly its KV cache). Requests arrive at rate $\lambda$, and each needs $n$ steps.

Little's law says that in steady state the average number of items in a system equals arrival rate times time in the system, $L = \lambda W$. Apply it to the running batch: $L = B$, and each request spends $W = n\,t(B)$ running. So
$$B = \lambda n (t_0 + t_1 B) \quad\Longrightarrow\quad B = \frac{\lambda n t_0}{1 - \lambda n t_1}.$$
The feedback is the whole story: more load makes the batch bigger, which makes each step slower, which keeps each request in the batch longer. TPOT is $t(B)$, latency is $n\,t(B)$ and token throughput is $\lambda n = B / t(B)$.

The batch can't exceed $B_{\max}$ (`max_num_seqs`, or the KV memory). Setting $B = B_{\max}$ gives the largest sustainable rate
$$\lambda_{\max} = \frac{B_{\max}}{n\,t(B_{\max})}.$$
Past it the queue grows without bound: throughput is pinned at $B_{\max}/t(B_{\max})$ and latency is infinite.

**Worked example.** $n = 200$, $t_0 = 10$ ms, $t_1 = 0.2$ ms, $B_{\max} = 256$, $\lambda = 8$ requests/s. Then $\lambda n = 1600$ tokens/s, $B = 1600 \cdot 0.01 / (1 - 1600 \cdot 0.0002) = 16/0.68 = 23.5$, TPOT $= 14.7$ ms and latency $= 2.94$ s. The server tops out at $\lambda_{\max} = 256/(200 \cdot 0.0612) = 20.9$ requests/s. A step-by-step simulation of exactly this server (in the tests) agrees to within 0.3%.

```python
n, t0, t1, bmax, lam = 200, 0.010, 0.0002, 256, 8.0
B = lam * n * t0 / (1 - lam * n * t1)
tpot = t0 + t1 * B
assert abs(B - 23.529) < 1e-3 and abs(tpot * 1e3 - 14.706) < 1e-3
assert abs(B - lam * n * tpot) < 1e-9                     # Little's law holds
assert abs(bmax / (n * (t0 + t1 * bmax)) - 20.915) < 1e-3   # max sustainable rate
```

This is the curve you plot in the build: each request rate gives one point (TPOT, tokens/s). Low rates sit at the left with TPOT near $t_0$; as $\lambda$ grows, the point slides right and up and bends towards the ceiling $1/t_1$. Quantization lowers $t_0$; speculative decoding lowers the effective $t_0$ per token but raises $t_1$, which is why it helps most at low load.

### 3.2 The scheduler step

Real requests also need prefill, and a long prompt prefilled in one step would stall every running decode. vLLM v1 drops the idea of phases altogether. Each request has `num_tokens` (prompt plus output) and `num_computed_tokens` (tokens whose KV is cached). A step hands out a token budget (`max_num_batched_tokens`) so that each request's computed count catches up: a decoding request needs 1 token, and a prefilling request takes a chunk of its prompt (*chunked prefill*). Exercise 10 implements these rules:

1. Schedule running requests first, in priority order. If one needs more KV blocks than are free, preempt the *last* running request: free its blocks, reset `num_computed_tokens` to 0 (its prompt and outputs will be recomputed) and put it at the *front* of the waiting queue. If the request preempts itself, stop.
2. Admit waiting requests in FCFS order, but only if nothing was preempted this step: memory is tight, so new arrivals would only cause more thrashing. A request that doesn't fit blocks everyone behind it.

A trace from the tests, with 4 blocks of 2 slots and two requests of prompt length 3:

```
step  scheduled      free blocks  event
1     A:3  B:3       0            both prefill and emit token 1
2     A:1  B:1       0            both decode inside their 2nd block
3     A:1            1            A needs a 3rd block: preempt B (recompute later)
4     A:1            4            B needs 3 blocks for 5 tokens, only 1 free; A finishes
5     B:5            1            B recomputes prompt + its 2 outputs in one chunk
```

Recomputation throws work away, but a prefill chunk is cheap compared with keeping memory idle. The alternative is swapping the blocks to CPU memory and back. The PagedAttention paper's §7.3 (Fig. 19) measures both: with small blocks, swapping means many small PCIe transfers and loses to recomputation; it wins only with large blocks, and for blocks of 16–64 the two perform about the same end to end.

**Disaggregation.** Chunked prefill still makes prefill and decode share a step. DistServe puts them on different GPUs so each can be batched and parallelized for its own SLO, and ships the KV cache from the prefill GPU to the decode GPU. Its target is goodput: it serves 7.4× more requests, or meets a 12.6× tighter SLO, than colocated systems.

## 4. The KV cache: static caches, paging and prefix sharing

### 4.1 A static cache for batched decode

The simplest cache is a preallocated tensor of shape `(L, B, S, H_kv, d_h)` for K and another for V, where $S$ covers the longest prompt plus the new tokens. Prompts have different lengths, so you right-pad them. Exercise 9 makes you get three details right, each of which a test catches:

- each sequence keeps its own positions $0..\ell_b - 1$, so position embeddings match the unbatched model;
- the first generated token comes from the logits at position $\ell_b - 1$, the last *real* token, not the padded end;
- at decode, sequence $b$ writes its new K/V at its own position and attends only to keys $\le$ that position, so stale padding never leaks in.

```
k_cache[layer]      positions 0 1 2 3 4 5 6 7
seq 0 (len 3)                 P P P g . . . .     P prompt, g generated, . unused
seq 1 (len 6)                 P P P P P P g .
decode step: seq 0 writes at 4 and attends to 0..4; seq 1 writes at 7 and attends to 0..7
```

### 4.2 Fragmentation and paging

A static cache reserves the maximum length for every request. If requests may reach 2,048 tokens but average 600, only $600/2048 = 29\%$ of the reserved memory ever holds a token. Kwon et al. measured that existing systems used only 20.4–38.2% of their KV memory for token states, against 96.3% for vLLM (Fig. 2).

PagedAttention borrows virtual memory from operating systems. The cache is a pool of fixed-size *blocks* of $b$ token slots (pages). Each sequence has a *block table* (its page table) listing the physical blocks that hold its logical blocks in order. Token position $p$ of a sequence with table $T$ lives at
$$\text{slot}(p) = T[\lfloor p/b \rfloor] \cdot b + (p \bmod b).$$
Blocks are allocated on demand, so the only waste is the unfilled tail of each sequence's last block, at most $b - 1$ slots. With $b = 16$ the 600-token average wastes at most 15 slots: 97.6% utilization or better.

```python
T, bs = [7, 2, 9], 4
slot = lambda p: T[p // bs] * bs + p % bs
assert [slot(p) for p in (0, 3, 4, 9)] == [28, 31, 8, 37]
assert 600 / (600 + 15) > 0.975
```

Attention must now read keys block by block. The paper writes it blockwise (Eq. 4): with $K_j$ and $V_j$ the keys and values of block $j$,
$$A_{ij} = \frac{\exp(q_i^\top K_j/\sqrt d)}{\sum_{t=1}^{\lceil i/b\rceil}\exp(q_i^\top K_t \mathbf 1/\sqrt d)},\qquad o_i = \sum_{j=1}^{\lceil i/b\rceil} V_j A_{ij}^\top,$$
where $A_{ij}$ is the row of attention weights on block $j$ and $\mathbf 1$ sums within a block. It is ordinary softmax attention with the keys gathered through the table. Exercise 7 does the gather for a whole decode batch and masks the slots past each context length.

The block size is a trade-off (§7.2): small blocks waste less memory, while large blocks let the kernel read longer contiguous runs. The paper chose 16; vLLM v0.34 moved the default to 64.

### 4.3 Sharing: copy-on-write and prefix caching

Paging makes sharing cheap. For parallel sampling (several replies to one prompt) or beam search, `fork` copies the block table, not the blocks, and increments each block's reference count. When a sequence writes into a block whose count is above 1, it first gets a private copy (*copy-on-write*); full blocks are never copied. The paper reports 6.1–9.8% memory saved on parallel sampling and 37.6–55.2% on beam search (Alpaca traces). Exercise 6 implements the bookkeeping, and its tests replay random forks and appends against a model of real storage.

*Automatic prefix caching* extends sharing across requests: keep finished blocks in a hash table and let a new request reuse the longest cached run at the start of its prompt, such as a long system prompt. The key of a block must name its whole prefix, because above layer 0 a block's keys and values depend on every earlier token. vLLM chains the hashes, $h_i = \text{hash}(h_{i-1}, \text{tokens}_i, \text{extra keys})$, where the extra keys cover anything else that changes the KV (LoRA adapter, images, a per-tenant salt). Debug drill D2 is what happens when you forget $h_{i-1}$.

## 5. Quantization

**Why it speeds up decode.** Decode reads every weight once per step, so halving the bytes per weight nearly halves the step time at small batch, and it frees memory for more KV cache.

### 5.1 Integer quantization and its error bound

Uniform *affine* quantization with $b$ bits maps a real range $[lo, hi]$ onto the integers $0..2^b - 1$:
$$s = \frac{hi - lo}{2^b - 1},\qquad z = \operatorname{round}(-lo/s),\qquad q = \operatorname{clamp}(\operatorname{round}(w/s) + z,\ 0,\ 2^b - 1),\qquad \hat w = s\,(q - z).$$
Here $s$ is the scale (the step between grid points) and $z$ the zero point, the integer that represents 0. *Symmetric* quantization fixes $z = 0$ and uses the signed grid $-q_{\max}..q_{\max}$ with $q_{\max} = 2^{b-1} - 1$ and $s = \max|w|/q_{\max}$.

**Derivation of the bound.** Rounding moves $w/s$ to the nearest integer, so $|w/s - \operatorname{round}(w/s)| \le 1/2$, and multiplying by $s$ gives $|w - \hat w| \le s/2$. The clamp never makes it worse for $w$ inside $[lo, hi]$. Exercise 4's choice $lo = \min(w_{\min}, 0)$, $hi = \max(w_{\max}, 0)$ keeps 0 exactly representable, so zeros (padding, pruned weights) stay exact.

**Signal-to-noise.** If rounding errors are uniform on $[-s/2, s/2]$, their mean square is $s^2/12$. For weights uniform on $[-a, a]$ the signal power is $a^2/3$ and $s = 2a/(2^b - 1)$, so
$$\text{SQNR} = \frac{a^2/3}{s^2/12} = (2^b - 1)^2,\qquad 20\log_{10}(2^b - 1) \approx 6.02\,b \text{ dB}.$$
Each bit buys about 6 dB: 23.5 dB at 4 bits, 48.1 dB at 8.

```python
import torch, math
w = torch.rand(64, 1024, generator=torch.Generator().manual_seed(0)) * 2 - 1
def sqnr(bits):
    lo, hi = w.amin(1, keepdim=True), w.amax(1, keepdim=True)   # one group per row
    s = (hi - lo) / (2**bits - 1); z = torch.round(-lo / s)
    w_hat = s * (torch.clamp(torch.round(w / s) + z, 0, 2**bits - 1) - z)
    assert ((w - w_hat).abs() <= s / 2 + 1e-7).all()            # the s/2 bound
    return 10 * math.log10((w**2).mean() / ((w - w_hat)**2).mean())
assert abs(sqnr(4) - 20 * math.log10(15)) < 0.2 and abs(sqnr(8) - 20 * math.log10(255)) < 0.2
```

**Why groups.** One outlier sets the scale for everything that shares it. Take a row of 8 weights near ±0.02 with one weight of 1.6. A single 4-bit scale is $s = 1.625/15 = 0.108$, so every small weight rounds to 0: 100% relative error. With groups of 4, the group without the outlier gets $s \approx 0.0034$ and errors below 0.0017. LLM weights and activations do have such outlier channels, which is why production INT4 uses groups of 128 input columns, one scale and zero point each (Exercise 4). The cost is the metadata: a 16-bit scale (and a zero point) per 128 weights.

```python
row = torch.tensor([0.012, -0.020, 0.031, -0.007, 0.018, 1.60, -0.025, 0.009])
def q4(g):  # asymmetric 4-bit, 0 kept on the grid
    lo, hi = min(g.min(), 0), max(g.max(), 0); s = (hi - lo) / 15; z = torch.round(-lo / s)
    return s * (torch.clamp(torch.round(g / s) + z, 0, 15) - z)
whole = q4(row)
assert (whole[[0, 1, 2, 3]] == 0).all()                                 # small weights wiped out
grouped = torch.cat([q4(row[:4]), q4(row[4:])])
assert (grouped[:4] - row[:4]).abs().max() < 0.0018
```

Two 4-bit codes fit in a byte. Exercise 4 packs them low nibble first, as GPTQ- and AWQ-style kernels do, so the weight tensor really is a quarter of BF16.

**AWQ.** Activation-aware weight quantization (Lin et al.) observes that about 1% of weight channels matter far more than the rest: those that multiply large activations. Rather than keep them in FP16, it scales input channel $i$ of the weight up by $s_i$ and the activation down by $s_i$, which leaves the product unchanged but shrinks the relative rounding error of the salient channels. It searches $s = s_X^\alpha$, with $s_X$ the average activation magnitude per channel and $\alpha \in [0, 1]$ found by grid search on a small calibration set. MIT Lab 4 Part B has you implement exactly this on OPT-1.3B.

### 5.2 FP8

FP8 E4M3 (sign, 4 exponent bits with bias 7, 3 mantissa bits; the "fn" variant has no infinities) represents
$$2^e\left(1 + \tfrac{m}{8}\right),\ e \in [-6, 8],\ m \in 0..7,\qquad \text{subnormals } k \cdot 2^{-9},\ k \in 1..7,$$
with the largest value $2^8 \cdot 1.75 = 448$ (the pattern with $e = 8, m = 7$ is NaN). Spacing doubles every binade, so the *relative* error of a normal number is at most half a mantissa step, $2^{-4} = 6.25\%$. Integer grids have constant absolute spacing; floating grids have constant relative spacing, which suits values spread over orders of magnitude, like activations. Per-tensor FP8 picks $s = \max|x|/448$ and stores $\operatorname{round}_{E4M3}(x/s)$. For example, $3.3$ lies in $[2, 4)$, where the spacing is $2^{1-3} = 0.25$, so it rounds to 3.25.

```python
grid = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
pos = torch.unique(grid[torch.isfinite(grid)].abs())
assert pos.numel() == 127 and pos.max() == 448 and pos[1] == 2**-9
assert torch.tensor(3.3).to(torch.float8_e4m3fn).float() == 3.25
```

**What each format trades.** *Weight-only* INT4 (W4A16) keeps activations in BF16 and dequantizes weights inside the matmul kernel. It cuts the bytes per step by about 3× for Qwen3-8B, so it wins at small batch, but the math still runs in BF16 with extra dequantization work, so it gains nothing once the batch is compute-bound, and 4 bits cost some accuracy. *W8A8 FP8* quantizes both weights and activations and runs on FP8 tensor cores with twice the BF16 FLOPs, so it helps at large batch too, at a smaller memory saving. The model card you serve uses static per-channel weight scales and dynamic per-token activation scales. A large 2024 study of quantized Llama 3.1 models ("Give Me BF16 or Give Me Death") found FP8 W8A8 essentially lossless, INT8 W8A8 within 1–3%, W4A16 competitive, W4A16 the most cost-effective for synchronous (small-batch) serving and W8A8 for continuous batching. The build tests both halves of that claim.

## 6. Speculative decoding

**Intuition.** A junior writer drafts the next few words quickly; the senior editor reads the whole draft in one pass and keeps the longest acceptable prefix. Because decode is memory-bound, checking $\gamma + 1$ positions in one target forward pass costs about the same as generating one token. If the drafts are often right, you get several tokens per pass.

### 6.1 Derivation: speculative sampling is exact

Let $p$ be the target's next-token distribution and $q$ the draft's. Draw $x \sim q$. Accept it with probability $\min(1, p(x)/q(x))$. On rejection, draw from the residual $p'(x) = \max(0, p(x) - q(x))/Z$ (Leviathan et al., Algorithm 1). Then the output has distribution exactly $p$.

*Proof.* Let $\beta = \sum_x \min(p(x), q(x))$, the acceptance probability. The rejection probability is
$$1 - \beta = \sum_x \big(q(x) - \min(p(x), q(x))\big) = \sum_x \max(0, q(x) - p(x)) = \sum_x \max(0, p(x) - q(x)) = Z,$$
where the third equality uses $\sum p = \sum q = 1$. So
$$P(\text{out} = x) = \underbrace{q(x)\min\!\Big(1, \tfrac{p(x)}{q(x)}\Big)}_{\text{draft accepted}} + \underbrace{(1 - \beta)\,\frac{\max(0, p(x) - q(x))}{Z}}_{\text{rejected, resampled}} = \min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x). \qquad\blacksquare$$

Applied left to right over $\gamma$ drafts, each position is corrected with the target's distribution *given the accepted prefix*, so the whole sequence is distributed as the target's. If all $\gamma$ are accepted, the target pass already computed $p_{\gamma+1}$, so you sample one bonus token for free. The paper's Theorem 3.5 writes $\beta = 1 - D_{LK}(p, q)$, where $D_{LK} = \sum_x |p(x) - M(x)|$ with $M = (p + q)/2$ is the total variation distance. In the greedy case $p$ is one-hot, the acceptance rule becomes "keep drafts while they equal the target's argmax", and outputs are identical to plain greedy decoding. vLLM's default draft sampling is greedy: $q$ is one-hot on the draft's argmax, so a draft $x$ is accepted with probability $p(x)$ and the rule above still holds exactly.

```python
p = torch.tensor([0.5, 0.3, 0.2]); q = torch.tensor([0.2, 0.2, 0.6])
beta = torch.minimum(p, q).sum()
residual = (p - q).clamp(min=0) / (1 - beta)
out = q * torch.minimum(torch.ones(3), p / q) + (1 - beta) * residual
assert torch.allclose(out, p) and torch.isclose(1 - beta, 0.5 * (p - q).abs().sum())
```

Exercise 8 implements the batched version, and its test draws 200,000 samples to check that every output position follows the target.

### 6.2 Derivation: expected tokens and speedup

Assume, as the paper does, that each draft is accepted independently with probability $\alpha = E[\beta]$. Each iteration (γ draft calls plus one target call) emits $1 + K$ tokens, where $K$, the number of accepted drafts, is a geometric count capped at $\gamma$: $P(K \ge k) = \alpha^k$. Then
$$E[\text{tokens}] = \sum_{k=0}^{\gamma} P(K \ge k) = \sum_{k=0}^{\gamma}\alpha^k = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}. \tag{1}$$
vLLM reports this quantity as the *mean acceptance length*, $1 + \text{accepted}/\text{drafts}$.

If one draft call costs $c$ times a target call (Definition 3.7), an iteration costs $\gamma c + 1$ target-call times, so the walltime improvement is (Theorem 3.8)
$$\text{speedup} = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma c + 1)}.$$
With $\gamma = 1$ this is $(1 + \alpha)/(1 + c)$, which exceeds 1 exactly when $\alpha > c$ (Corollary 3.9). The price is arithmetic: the target processes $\gamma + 1$ positions per pass and some are thrown away, so total work grows by $(\gamma\hat c + \gamma + 1)/E[\text{tokens}]$ (Theorem 3.11), where $\hat c$ is the draft's arithmetic per token relative to the target's.

**Worked example.** With $\alpha = 0.8$ and $c = 0.05$, $\gamma = 1$ gives $1.8/1.05 = 1.71\times$, and the best integer $\gamma$ is 8, at $3.09\times$. The EAGLE-3 draft you serve reports a mean acceptance length of 2.48 on math at $\gamma = 3$, which by Eq. (1) means $\alpha \approx 0.69$.

```python
E = lambda a, g: (1 - a ** (g + 1)) / (1 - a)
speed = lambda a, g, c: E(a, g) / (g * c + 1)
assert abs(speed(0.8, 1, 0.05) - 1.8 / 1.05) < 1e-12
best = max(range(1, 33), key=lambda g: speed(0.8, g, 0.05))
assert best == 8 and abs(speed(0.8, 8, 0.05) - 3.092) < 1e-3
alpha = min((a / 1000 for a in range(1000)), key=lambda a: abs(E(a, 3) - 2.48))
assert abs(alpha - 0.686) < 0.002
```

**Why the gain shrinks under load.** The speedup assumes the target pass is memory-bound, so verifying $\gamma + 1$ tokens costs the same as one. At large batch the step is compute-bound, the extra positions cost real FLOPs, and rejected drafts are wasted work. In the build, the TPOT speedup of EAGLE-3 is largest at 1 request/s and smallest at rate ∞. Production systems adapt $\gamma$ to the batch (🆕).

**Better drafts.** A separate small model is the classic draft. EAGLE drafts from the target's own hidden features with a one-layer head; EAGLE-3 fuses low, middle and high-layer features and trains the head on its own multi-step outputs ("training-time test"), reaching up to 6.5× speedup and 1.4× over EAGLE-2. You serve a public EAGLE-3 head for Qwen3-8B.

## 7. Common mistakes, and how to spot them

- **Truncating instead of rounding** (D1): `(w / s).to(torch.int8)` rounds toward zero. The worst error doubles to a full step and every weight shrinks, so sums are biased. Spot it: the max error over scale is 1.0, not 0.5.
- **Prefix-cache keys without the parent hash** (D2): equal blocks after different openings collide, and a request silently reuses another context's KV. Spot it: compare cache hits with a brute-force prefix match.
- **TPOT over $n$ instead of $n - 1$**, ITL averaged per request, or ITL reported as TPOT under speculative decoding.
- **GQA head mapping:** query head $h$ uses KV head $h / (H/H_{kv})$ (`repeat_interleave`), not $h \bmod H_{kv}$ (`repeat`).
- **Padding:** taking the first token from the padded last position, giving padded prompts shifted positions, or letting decode attend to stale padded slots.
- **Speculative verification:** sampling the correction from $p$ instead of $\max(0, p - q)$, counting all accepted drafts instead of the accepted prefix, or forgetting the bonus token.
- **Copy-on-write:** forking without reference counts, so a child's write corrupts the parent's KV, or freeing a block another sequence still uses.
- **Benchmarking:** Qwen3 thinks before answering unless you pass `enable_thinking: false`, which changes output lengths and acceptance rates; comparing configs at different request rates; and reading means instead of p99 tails.

## 8. How this is used in practice in 2026

- vLLM and SGLang are the two open engines. Both use paged KV caches, continuous batching with chunked prefill, prefix caching (SGLang's RadixAttention keeps cached prefixes in a radix tree), FP8 and INT4 kernels, and EAGLE-style speculative decoding. vLLM v0.34 made 64-token blocks the default and grew the KV cache into all free memory; v0.35 added new speculative methods (🆕).
- Quantization in production: FP8 W8A8 for throughput-bound serving on Hopper and Blackwell, W4A16 for latency-bound or memory-starved serving, FP8 or NVFP4 KV caches for long contexts.
- Large deployments split prefill and decode across GPU pools (DistServe's idea) and route requests to the replica that already caches their prefix. SGLang v1.0 replaced its gateway with one router, sgl-router, that spreads requests across workers, including prefill/decode-disaggregated ones (🆕).
- Speculative decoding is tuned per batch: recent work picks the draft length from the batch's throughput curve or per request, because a fixed γ slows some requests down in large batches (🆕).
- Determinism is becoming a product requirement: batch-size-dependent numerics are why speculative and plain greedy outputs can differ in practice (vLLM's docs say so), and new kernels make outputs bit-identical across batch sizes and even vendors at some throughput cost (🆕).

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **Why is decode memory-bound and prefill compute-bound?** A decode step of batch $B$ does about $2NB$ FLOPs while reading at least the $Nw$ bytes of weights, an intensity of $2B/w$ FLOPs/byte: 1 at $B = 1$ in BF16, against a ridge point near 300 on an H100. Prefill of $T$ tokens reuses each weight $T$ times, an intensity of about $T$, so it is compute-bound for any real prompt.
2. **How much memory does Qwen3-8B need in BF16 with an 8K context, and how many such sequences fit on an 80 GB GPU?** 16.4 GB of weights plus $2 \cdot 36 \cdot 8 \cdot 128 \cdot 2 = 144$ KiB per token, 1.125 GiB per 8K sequence. With 90% of 80 GB for vLLM, about 55.6 GB remain: roughly 377K tokens, or 46 full 8K sequences (somewhat fewer after activations). FP8 weights free another 7 GB.
3. **Prove that speculative sampling outputs exactly $p$.** $P(x) = q(x)\min(1, p(x)/q(x)) + (1 - \beta)\max(0, p(x) - q(x))/(1 - \beta) = \min(p, q)(x) + \max(0, p - q)(x) = p(x)$, using $1 - \beta = \sum\max(0, p - q)$ (§6.1).
4. **What do INT4 weight-only and FP8 W8A8 trade away, and when is each faster?** W4A16 reads about 3× fewer bytes per step than BF16, so it is fastest at small batch, but the matmul still runs in BF16 with extra dequantization, so it gains nothing (or loses) once the batch is compute-bound, and 4 bits cost some accuracy. FP8 W8A8 halves the bytes and doubles tensor-core FLOPs, so it helps at every load, with near-lossless accuracy but less memory saving.
5. **What does PagedAttention fix, and how does copy-on-write make parallel sampling cheap?** Reserving the maximum length per request wastes most KV memory (20–38% utilization measured); fixed-size blocks allocated on demand waste at most one partial block per sequence (96% utilization), so more sequences fit and the batch grows. A fork copies the block table and bumps reference counts; a block is copied only when a sequence writes into a shared one, so the prompt's blocks are stored once.
6. **Why does TPOT rise with load, and what sets the maximum request rate?** Little's law gives $B = \lambda n\,t(B)$: more arrivals mean a bigger batch, and each step takes $t_0 + t_1 B$. The rate is capped at $\lambda_{\max} = B_{\max}/(n\,t(B_{\max}))$, where $B_{\max}$ comes from `max_num_seqs` or the KV memory; past it the queue, and TTFT, grow without bound.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (vLLM `vllm/v1/core/sched/scheduler.py` at `4cc0dd4`)</summary>

1. **Why is there no prefill phase (lines 737–746)?** Every request is just `num_computed_tokens` catching up to `num_tokens_with_spec`. A new prompt has a large gap, a decoding request a gap of 1, a request with drafts a gap of 1 + its draft count. One rule, `num_new_tokens = num_tokens_with_spec + placeholders - num_computed_tokens` capped by the budget (lines 845–854), covers chunked prefill, prefix-cache hits (they raise `num_computed_tokens`) and speculative decoding.
2. **Which request is preempted, and what happens to it (lines 944, 991, 1877–1923)?** Under FCFS the last running request, `self.running[-1]`, popped at line 991; under the priority policy the one with the worst `(priority, arrival_time)`. `_preempt_request` frees its blocks, sets `num_computed_tokens = 0` (line 1900) so its prompt and outputs are recomputed, and puts it at the front of the waiting queue with `prepend_request` (line 1922). Exercise 10 implements the FCFS branch.
3. **Why are no waiting requests admitted in a step that preempted (line 1073)?** A preemption means the KV cache is full. Admitting a new request would take blocks the preempted request needs and would likely force another preemption next step: thrashing. The preempted request, now at the head of the queue, is admitted first once memory frees up.
4. **How are speculative tokens budgeted (lines 763 and 1032–1037)?** `num_tokens_with_spec` includes the drafted tokens, so verifying them consumes token budget like any other token, and `draft_slots` reserves input slots for the next round of drafting. After scheduling, `num_scheduled_spec_tokens` is how many of the scheduled tokens are drafts (truncated if the budget cut them short); the rejection sampler checks those.
5. **Why does the prefix-cache key include the parent hash (`hash_block_tokens`, `kv_cache_utils.py` lines 747–777)?** A block's KV depends on every earlier token, not just its own. Chaining `(parent_block_hash, block_tokens, extra_keys)` makes the key identify the whole prefix, so two prompts that share a later block after different openings never collide (D2). The first block uses a fixed `NONE_HASH` as its parent, and `extra_keys` carries LoRA, multimodal and cache-salt inputs.

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design outline: serve an 8B chat assistant</summary>

**Prompt.** Serve an 8B chat model to 2,000 requests per minute at peak, with prompts of about 1,500 tokens (a 1,000-token shared system prompt) and replies of about 300 tokens. SLOs: p99 TTFT ≤ 1 s and median TPOT ≤ 30 ms. Minimize cost.

- **Requirements.** 33.3 requests/s, so 10,000 output tokens/s and 50,000 prompt tokens/s at peak. Latency SLOs on TTFT and TPOT; quality must match BF16 on the product's evals; availability and a plan for 2× bursts.
- **Data.** Measure the real traffic before sizing: arrival process (bursty, diurnal), prompt and reply length distributions, the share of the shared prefix, multi-turn reuse. Build a replay set for load tests.
- **Model.** Start with FP8 W8A8 weights (near-lossless, faster at every load); consider INT4 only if latency at low load dominates. FP8 KV cache if memory binds. Add an EAGLE-3 draft for low-traffic hours.
- **Training.** None for the target; train or fine-tune the EAGLE-3 head on your own chat logs (with the thinking mode you serve), since acceptance depends on the traffic.
- **Evaluation.** Quality gates per config (task evals, GSM8K-style regressions, a judged win rate against BF16); greedy-equality tests for speculative decoding; load tests that sweep request rate and report goodput, not just throughput.
- **Serving.** vLLM or SGLang with continuous batching, chunked prefill and prefix caching (the 1,000-token system prompt is computed once per replica, cutting prefill by two thirds). Size with Little's law: with latency ≈ 0.5 s + 300 × 25 ms = 8 s, about 33.3 × 8 ≈ 270 sequences are in flight, each holding about 1,800 × 144 KiB ≈ 250 MiB of KV in BF16 (less with the shared prefix), about 66 GiB in total, so plan 2–4 H100s plus headroom and measure TPOT at that batch. Route by prefix to keep cache hits high; consider prefill/decode disaggregation if prefill spikes break the TPOT SLO.
- **Cost.** GPU-hours per million tokens at the measured operating point; autoscale replicas on queue depth and TTFT; use cheaper GPUs (L40S with FP8) if the SLOs allow.
- **Risks.** Quantization regressions on rare tasks, tail latency from long prompts (cap prompt length, chunk prefill), preemption storms when KV runs out, nondeterminism confusing users and tests, a prefix-cache key bug leaking one tenant's context into another's (salt the hashes per tenant).

</details>
