# Week H3 lecture notes: an NN library and its array backends

These notes go with DLSys HW2 (the `needle.nn` library) and HW3 (the NDArray backend). The homework tells you *what* to build. These notes explain *why* each piece looks the way it does, and they cover what the homework leaves out: NumPy and PyTorch view rules, memory traffic, coalescing, mergeable statistics and the caching allocator under every PyTorch tensor. Every code block runs (`~/ml-env/bin/python`), and its asserts check the claims in the text.

## 0. Learning objectives

By Sunday you can:
1. Build a module library (initializers, Linear, BatchNorm, Dropout, residual blocks, SGD and Adam) and derive its key formulas: the Kaiming bound, inverted dropout, the stable log-sum-exp and Adam's bias correction.
2. Treat an array as metadata over flat storage: compute any element's offset, express transpose, broadcast and slicing as stride changes, and decide when a reshape can stay a view.
3. Derive the memory traffic of a tiled matmul and its arithmetic intensity, and explain the speeds you measure on your own C++ kernels.
4. Count the memory transactions of a CUDA kernel from its access pattern, and say why compacting a transposed view is slow.
5. Explain, rule by rule, how PyTorch's caching allocator turns `cudaMalloc` calls into cache hits, and why `nvidia-smi` disagrees with `torch.cuda.memory_allocated()`.

## 1. The stack you are building

Think of a library. The books sit on shelves in one long row; that row is the **storage**, a flat buffer of floats. The catalog card for a book tells you where to start reading and how far to jump between pages; that card is the **view**: `shape`, `strides` and `offset`. Reshelving books is expensive, but writing a new card is free. Most of HW3 is learning which operations need only a new card.

```
your training loop     model(x); loss.backward(); opt.step()
needle.nn, optim       Module, Parameter, Linear, BatchNorm1d, Dropout, Adam     HW2
needle autograd        Tensor, Op.compute / Op.gradient, topological sort         HW1 (H2)
NDArray (Python)       shape, strides, offset, device; permute, broadcast_to,      HW3 Part 1
                       __getitem__, compact(); every op calls the device module
device module          Compact, EwiseSetitem, EwiseAdd ..., ReduceSum/Max,         HW3 Parts 2-5 (C++)
                       Matmul, MatmulTiled                                         HW3 Parts 6-9 (CUDA)
memory                 one Array per tensor: aligned malloc (CPU), cudaMalloc (GPU)
```

HW3's design rule: *all* layout logic lives in Python, and the C++ or CUDA code sees only compact buffers, plus the one kernel (`Compact`) that turns a strided view into a compact copy. Every kernel stays short, at the price of extra copies. PyTorch makes the opposite trade: its kernels take strided inputs directly (through `TensorIterator`), which saves the copy but makes each kernel harder to write.

## 2. The NN library (HW2)

### 2.1 Modules are trees, and the tree must be walked

A `Module` owns `Parameter`s and child modules as ordinary attributes. Three operations walk the tree: `parameters()` for the optimizer, and `train()` and `eval()` for layers that behave differently at test time. HW2's `_child_modules` and `_unpack_params` recurse through Modules, dicts, lists and tuples; a walker that misses one container type silently skips everything inside it. That is debug drill D2: `eval()` skips a tuple, so evaluation quietly runs BatchNorm and Dropout in training mode.

### 2.2 Initialization: where $\sqrt{6/\text{fan\_in}}$ comes from

For a layer $y = xW$ with independent zero-mean inputs and weights, $\mathrm{Var}(y_j) = \text{fan\_in}\cdot\mathrm{Var}(w)\,\mathbb{E}[x^2]$. Kaiming He's argument for ReLU networks: half of a ReLU's input is zeroed, so $\mathbb{E}[x^2]$ is half the pre-activation variance, and keeping the variance constant layer to layer needs $\mathrm{Var}(w) = \text{gain}^2/\text{fan\_in}$ with $\text{gain} = \sqrt{2}$. A uniform distribution on $[-a, a]$ has variance $a^2/3$, so

$$a = \text{gain}\sqrt{\frac{3}{\text{fan\_in}}} = \sqrt{\frac{6}{\text{fan\_in}}} \quad\text{for ReLU.}$$

Xavier (Glorot) init uses $\mathrm{Var}(w) = 2/(\text{fan\_in}+\text{fan\_out})$, the compromise between keeping forward activations and backward gradients steady. HW2 asks for weights of shape `(in, out)` (so $y = xW$, not PyTorch's $xW^\top$) and, unusually, initializes the bias with Kaiming uniform using `fan_in = out_features`.

```python
import numpy as np
rng = np.random.default_rng(0)
fan_in = 784
a = np.sqrt(6 / fan_in)                      # Kaiming uniform bound, ReLU gain
w = rng.uniform(-a, a, size=(fan_in, 4000))
assert abs(w.var() - 2 / fan_in) / (2 / fan_in) < 0.01, "Var(U(-a, a)) = a^2 / 3 = 2 / fan_in"
x = np.maximum(rng.standard_normal((2000, fan_in)), 0)   # ReLU outputs, E[x^2] = 1/2
y = x @ w
assert abs(y.var() - 1.0) < 0.05, "the pre-activation variance is preserved: fan_in * (2/fan_in) * 1/2 = 1"
```

### 2.3 Normalization and dropout

**BatchNorm1d** normalizes each feature over the batch, $\hat x = (x - \mu_B)/\sqrt{\sigma_B^2 + \epsilon}$, then applies a learned scale and shift. At test time there is no batch to average over (or the batch is one image), so it uses running estimates updated during training as $\hat\mu \leftarrow (1-m)\hat\mu + m\,\mu_B$ with momentum $m = 0.1$. needle keeps the *biased* batch variance in the running estimate; PyTorch keeps the unbiased one ($n/(n-1)$ times larger). Both are fine, but a port from one to the other changes eval numbers slightly. **LayerNorm1d** normalizes each example over its features instead, so it has no batch dependence and no running statistics. That is why transformers use it.

**Dropout** zeroes each activation with probability $p$ during training. The *inverted* form scales the survivors by $1/(1-p)$, so $\mathbb{E}[\text{mask}_i\,x_i/(1-p)] = x_i$ and eval mode is simply the identity. Without the scale, eval activations would be $1/(1-p)$ times larger than anything the next layer saw in training.

### 2.4 The stable log-sum-exp

The softmax loss needs $\log\sum_j e^{z_j}$. With logits near 1000, $e^{z}$ overflows float32 (whose maximum is about $3.4\times10^{38}$, or $e^{88.7}$). Subtract the maximum first:

$$\mathrm{LSE}(z) = m + \log\sum_j e^{z_j - m},\qquad m = \max_j z_j .$$

Every exponent is now $\le 0$ and at least one equals 0, so the sum lies in $[1, n]$. The gradient is the softmax, $\partial\,\mathrm{LSE}/\partial z_j = e^{z_j - \mathrm{LSE}(z)}$. In the backward pass, treat $m$ as a constant: it shifts the value but the derivative through it cancels.

```python
import numpy as np
z = np.array([1000.0, 999.0, 990.0], dtype=np.float32)
with np.errstate(over="ignore"):
    naive = np.log(np.exp(z).sum())
m = z.max()
stable = m + np.log(np.exp(z - m).sum())
assert np.isinf(naive) and np.isfinite(stable)
assert abs(stable - (1000 + np.log(1 + np.exp(-1) + np.exp(-10)))) < 1e-3
```

### 2.5 Optimizers: momentum, weight decay and Adam's bias correction

HW2's SGD uses the exponential-moving-average form of momentum, $u_{t} = \beta u_{t-1} + (1-\beta)\,g_t$, then $w \leftarrow w - \eta\,u_t$. PyTorch's `torch.optim.SGD` uses $u_t = \beta u_{t-1} + g_t$. For a constant gradient the first converges to $g$ and the second to $g/(1-\beta)$, so the same learning rate means a 10× larger step in PyTorch at $\beta = 0.9$. Weight decay in HW2 adds $\lambda w$ to the gradient (L2 regularization). AdamW instead decays the weights directly, outside the adaptive scaling, which is not the same thing once the update is divided by $\sqrt{\hat v}$.

Adam keeps $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$ and $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$, both starting at 0. Unroll the first one:

$$m_t = (1-\beta_1)\sum_{i=1}^{t}\beta_1^{t-i} g_i \quad\Rightarrow\quad \mathbb{E}[m_t] = (1-\beta_1)\frac{1-\beta_1^t}{1-\beta_1}\,\mathbb{E}[g] = (1-\beta_1^t)\,\mathbb{E}[g]$$

when the gradient distribution is stationary. The zero start biases $m_t$ toward 0 by exactly the factor $1-\beta_1^t$, so Adam divides it out: $\hat m_t = m_t/(1-\beta_1^t)$ and $\hat v_t = v_t/(1-\beta_2^t)$. Without the correction, the first step with $\beta_2 = 0.999$ would divide by $\sqrt{0.001}\,|g|$ and be about 3× too large.

```python
import numpy as np
b1, b2, g = 0.9, 0.999, 0.37
m = v = 0.0
for t in range(1, 6):
    m = b1 * m + (1 - b1) * g
    v = b2 * v + (1 - b2) * g * g
    assert abs(m / (1 - b1**t) - g) < 1e-12, "bias correction recovers a constant gradient exactly"
    assert abs(np.sqrt(v / (1 - b2**t)) - abs(g)) < 1e-12
first_step_uncorrected = (1 - b1) * g / np.sqrt((1 - b2) * g * g)
assert 3.1 < first_step_uncorrected < 3.2, "without correction the first step is ~3.16x the learning rate"
u_needle = u_torch = 0.0
for _ in range(200):
    u_needle = 0.9 * u_needle + 0.1 * g     # HW2's SGD momentum
    u_torch = 0.9 * u_torch + g             # torch.optim.SGD
assert abs(u_needle - g) < 1e-6 and abs(u_torch - 10 * g) < 1e-5
```

One more HW2 rule: the optimizer must update `p.data` (or a detached tensor). Writing `p = p - lr * grad` with tracked tensors makes every step's weights a node in a graph that keeps the previous step's graph alive, so memory grows without bound. HW2's `memory_check` tests count live tensors to catch this, and H2's debug drill showed the symptom.

## 3. Strided arrays (HW3 Part 1)

### 3.1 Shape, strides, offset

An NDArray is a view $(\text{shape}, \text{strides}, \text{offset})$ over a flat `handle`. Element $(i_0,\dots,i_{k-1})$ lives at

$$\text{index} = \text{offset} + \sum_{d} i_d \cdot \text{strides}_d .$$

For a compact row-major array of shape $(d_0,\dots,d_{k-1})$ the strides are suffix products: $\text{strides}_d = \prod_{e>d} d_e$, so shape $(2,3,4)$ has strides $(12,4,1)$. needle counts strides in elements; NumPy counts bytes. Exercise 1 computes the index of every element at once, which is exactly what the `Compact` kernel does: `out[j] = in[index(j)]` for each $j$ in row-major order.

**Worked example.** Take `x = arange(12).reshape(3, 4)`, strides $(4,1)$. Its transpose has shape $(4,3)$ and strides $(1,4)$: element $(2,1)$ is at $2\cdot1 + 1\cdot4 = 6$, and indeed $x^\top[2,1] = x[1,2] = 6$. The slice `x[1:, ::2]` has offset $1\cdot 4 = 4$, shape $(2,2)$, strides $(4, 2)$, so its elements sit at 4, 6, 8, 10.

```python
import numpy as np
from numpy.lib.stride_tricks import as_strided
x = np.arange(12)
def view(shape, strides, offset):          # strides and offset in elements, as in needle
    return as_strided(x[offset:], shape, [s * x.itemsize for s in strides])
assert view((4, 3), (1, 4), 0)[2, 1] == 6
assert view((2, 2), (4, 2), 4).ravel().tolist() == [4, 6, 8, 10]
assert view((3, 4), (0, 1), 0).tolist() == [[0, 1, 2, 3]] * 3, "stride 0 = broadcast"
```

### 3.2 Views are free

Three operations only write a new catalog card:
- **permute** reorders shape and strides together;
- **broadcast_to** sets the stride of every broadcast axis to 0, so all indices along it read the same element;
- **slicing** with `start:stop:step` adds `start * stride` to the offset and multiplies the stride by `step`.

HW3's `__getitem__` keeps every axis (an integer `i` becomes the slice `i:i+1`) and allows only positive steps. NumPy and PyTorch drop an axis indexed by an integer, and NumPy allows negative steps; PyTorch does not, because a negative stride complicates every kernel. Exercise 2 implements NumPy's full rules. One subtle point: NumPy does not move the data pointer for an empty slice, so the offset of a zero-size view means nothing.

### 3.3 Compact is not just about strides

`is_compact()` in HW3 checks two things: the strides equal the compact strides of the shape, **and** `prod(shape) == handle.size`. The second check is not pedantry. The row slice `x[2:4]` of a $5\times4$ array has shape $(2,4)$ and strides $(4,1)$, exactly the compact strides of its shape, but it starts at offset 8 inside a 20-element buffer. A kernel that assumes compact input reads `handle[0:8]`, which is rows 0 and 1. That is debug drill D1, and it is silent: printing the view goes through the strided path and looks right.

```python
import numpy as np
def compact_strides(shape):
    out, acc = [], 1
    for n in reversed(shape):
        out.append(acc)
        acc *= n
    return tuple(reversed(out))
shape, strides, offset, handle_size = (2, 4), (4, 1), 8, 20       # x[2:4] of a 5x4 array
assert strides == compact_strides(shape), "the strides alone say 'compact'"
assert not (offset == 0 and np.prod(shape) == handle_size), "but the view does not own the buffer"
```

### 3.4 When can a reshape stay a view?

A contiguous array can take any shape for free. A non-contiguous one can be reshaped without a copy only if the new dimensions line up with "chunks" of the old ones. A chunk is a maximal run of adjacent dimensions in which each one's stride equals the next-inner stride times the next-inner size; inside a chunk, the elements are evenly spaced, so the run behaves like one long dimension. Size-1 dimensions never break a chunk, since their stride is never used.

**Worked example.** The transpose of a $3\times4$ array has shape $(4,3)$ and strides $(1,4)$. Is dimension 0 continued by dimension 1? That would need $\text{stride}_0 = \text{stride}_1\cdot\text{size}_1 = 4\cdot 3 = 12$, but $\text{stride}_0 = 1$. So there are two chunks, $\{0\}$ and $\{1\}$. Flattening to $(12,)$ needs one new dimension that spans both chunks, which is impossible, so it needs a copy. Splitting to $(2,2,3)$ is fine: $(2,2)$ covers chunk $\{0\}$ with strides $(2,1)$ and $3$ covers chunk $\{1\}$ with stride 4. PyTorch's `computeStride` (in `aten/src/ATen/TensorUtils.cpp`) is this algorithm, and Exercise 3 reimplements it. This is the whole difference between `.view` (raises an error when a copy is needed) and `.reshape` (copies silently). needle's `reshape` simply requires a compact array, which is why your port must call `.compact()` first.

```python
import torch
t = torch.arange(12).reshape(3, 4).t()                 # shape (4, 3), strides (1, 4)
assert t.stride() == (1, 4)
assert t.view(2, 2, 3).stride() == (2, 1, 4), "splitting a chunk is a view"
try:
    t.view(12)
    raise AssertionError("flattening a transpose cannot be a view")
except RuntimeError:
    pass
assert t.reshape(12).data_ptr() != t.data_ptr(), "reshape falls back to a copy"
```

### 3.5 Writing through a view

`__setitem__` cannot call `compact()`, because the point is to modify existing memory. HW3's `EwiseSetitem` and `ScalarSetitem` kernels walk the *output* view's strides: `out[index(j)] = in[j]`. Compact and setitem are the gather and scatter halves of the same index computation.

## 4. CPU kernels (HW3 Parts 2-5)

### 4.1 Loop order decides the speed

The naive i-j-k matmul reads `b[k * p + j]` with `k` in the inner loop, a stride of `p` floats: every load touches a new cache line, and the compiler cannot vectorize it. Swapping to i-k-j makes the inner loop run along a row of `b` and a row of `out` with stride 1, and the compiler vectorizes it. I measured HW3-style kernels (clang `-O2 -march=native`, one thread, float32) on an M3 Pro:

| n = m = p | naive i-j-k | naive i-k-j | tiled 8×8, i-k-j inside with `__restrict__` | tiled 8×8, i-j-k dot inside | NumPy (Accelerate) |
|---|---|---|---|---|---|
| 256 | 2.0 GFLOP/s | 21.3 | 21.4 | 7.4 | 888 |
| 512 | 1.6 | 20.9 | 19.8 | 5.5 | 291 |
| 1024 | 0.8 | 19.7 | 18.3 | 4.3 | 398 |

Three lessons. Loop order alone is worth 10–25×. Tiling *by itself* buys nothing over a well-ordered loop at these sizes (the M3's caches hold the working set), and a tiled kernel with a badly ordered inner loop is slower than plain i-k-j. The vendor library is 15–40× faster again (threads, register blocking, the matrix unit). The build logs your numbers but does not grade them: a speed ratio would grade loop order, not tiling.

### 4.2 The traffic of a tiled matmul

Count memory traffic instead of time. Take output-stationary tiling: each $t_m\times t_n$ tile of $C$ stays in fast memory (registers) while we stream the matching strips of $A$ and $B$ through it. A tile needs the $t_m\times K$ strip of $A$ and the $K\times t_n$ strip of $B$. There are $\lceil M/t_m\rceil\lceil N/t_n\rceil$ tiles, so

$$\text{loads} = \underbrace{M K \left\lceil \tfrac{N}{t_n}\right\rceil}_{A\text{, once per column of tiles}} + \underbrace{K N \left\lceil \tfrac{M}{t_m}\right\rceil}_{B\text{, once per row of tiles}},\qquad \text{stores} = MN .$$

The $k$-tile size $t_k$ does not appear: it decides how the strips are chunked, not how often they are read. With square tiles $t$ and $M = N = K = n$, loads $\approx 2n^3/t$ elements against $2n^3$ FLOPs, so the arithmetic intensity is about $t/\text{itemsize}$ FLOP per byte. Tiling turns a memory-bound $0.25$ FLOP/B (every multiply-add loads two floats) into something that grows with the tile. That is the whole reason tiles exist on GPUs, where a shared-memory tile can be 64 or 128 wide.

```python
import math
def traffic(M, N, K, tm, tn, itemsize=4):
    loads = itemsize * (M * K * math.ceil(N / tn) + K * N * math.ceil(M / tm))
    return 2 * M * N * K / (loads + itemsize * M * N)
assert abs(traffic(1024, 1024, 1024, 64, 64) - 15.51) < 0.01, "64x64 float32 tiles: ~15.5 FLOP/B"
assert traffic(1024, 1024, 1024, 1, 1) < 0.25
t4_balance = 8.1e12 / 320e9            # a T4: ~8.1 TFLOP/s fp32, ~320 GB/s
assert 25 < t4_balance < 26, "a T4 needs ~25 FLOP/B, so 64-wide tiles are not enough"
assert 30 < traffic(1024, 1024, 1024, 128, 128) < 31, "128-wide tiles (~30 FLOP/B) clear the T4 balance point"
```

### 4.3 What HW3's tiled path actually does

HW3's `MatmulTiled` takes inputs that Python has already rearranged into tiles: `as_strided` with shape $(m/T, n/T, T, T)$ followed by `compact()`, so each $T\times T$ tile is contiguous and 32-byte aligned (CPU $T = 8$; arrays are allocated with 256-byte alignment). The inner `AlignedDot` multiplies two $8\times 8$ tiles with aliasing and alignment hints, which is what lets the compiler emit vector code. Python uses this path only when $m$, $n$ and $p$ are **all** multiples of the tile size, and calls the plain `Matmul` otherwise. Look at the build's MNIST model: every matmul has the batch size 100 or a width of 50, 10 or 100 on one side, and none of those is a multiple of 8, so your tiled kernel never runs during training. The build logs an aligned and a ragged benchmark so you can see both paths.

```python
shapes = [(100, 784, 100), (100, 100, 50), (100, 50, 100), (100, 100, 10)]   # (m, n, p) in one MNIST step
assert not any(all(d % 8 == 0 for d in s) for s in shapes), "no MNIST matmul takes the tiled path"
fwd_macs = 784 * 100 + 3 * (100 * 50 + 50 * 100) + 100 * 10
epoch_flops = 3 * 2 * fwd_macs * 60_000                   # backward ~ 2x forward
assert abs(epoch_flops - 3.94e10) / 3.94e10 < 0.01, "about 40 GFLOP of matmul per training epoch"
```

At the 1–2 GFLOP/s of a naive kernel, that is 20–40 s of matmul per epoch before Python overhead, so the build is a 5-epoch run, not HW2's 10.

### 4.4 Reductions, and statistics you can merge

HW3 reduces over one axis by permuting that axis to the end, compacting, and summing contiguous groups of `reduce_size` elements. The output keeps or drops the axis, and a reduction over all axes returns shape `(1,)`, not `()`, which your ported `Summation` op must handle.

BatchNorm's statistics raise a numerical point. The one-pass formula $\mathrm{Var} = \mathbb{E}[x^2] - \mathbb{E}[x]^2$ subtracts two nearly equal large numbers. For data near $10^4$ with unit variance, $\mathbb{E}[x^2]\approx 10^8$, where float32's spacing is 8, so the variance of 1 is lost entirely. The fix that parallel hardware uses is to compute each block's own mean and $M_2 = \sum (x - \bar x)^2$, then merge blocks pairwise (Chan, Golub and LeVeque, 1979). For groups $a$ and $b$ with $\delta = \bar x_b - \bar x_a$ and $n = n_a + n_b$:

$$\bar x = \bar x_a + \delta\frac{n_b}{n},\qquad M_2 = M_{2,a} + M_{2,b} + \delta^2\frac{n_a n_b}{n}.$$

**Derivation.** Write $\sum_{a}(x-\bar x)^2 = \sum_a (x - \bar x_a + \bar x_a - \bar x)^2 = M_{2,a} + n_a(\bar x_a - \bar x)^2$, because the cross term $\sum_a (x - \bar x_a)$ is zero. Likewise for $b$. Since $\bar x_a - \bar x = -\delta n_b/n$ and $\bar x_b - \bar x = \delta n_a/n$, the extra terms add to $\delta^2 (n_a n_b^2 + n_b n_a^2)/n^2 = \delta^2 n_a n_b/n$. The merge is exact and associative, so it works as a tree: across CUDA thread blocks, or across GPUs in `SyncBatchNorm`. Exercise 5 implements it.

```python
import numpy as np
rng = np.random.default_rng(0)
x = (1e4 + rng.standard_normal(100_000)).astype(np.float32)
naive = float((x * x).mean() - x.mean() ** 2)
def stats(v):
    v = v.astype(np.float64)
    return len(v), v.mean(), ((v - v.mean()) ** 2).sum()
def merge(a, b):
    (na, ma, Ma), (nb, mb, Mb) = a, b
    n, d = na + nb, mb - ma
    return n, ma + d * nb / n, Ma + Mb + d * d * na * nb / n
parts = [stats(x[i:i + 1000]) for i in range(0, len(x), 1000)]
while len(parts) > 1:
    parts = [merge(parts[i], parts[i + 1]) if i + 1 < len(parts) else parts[i] for i in range(0, len(parts), 2)]
n, mean, M2 = parts[0]
ref = x.astype(np.float64).var()
assert abs(M2 / n - ref) < 1e-9 * ref and abs(naive - ref) > 0.1, "the merge is exact; E[x^2]-E[x]^2 is not"
```

## 5. GPU kernels (HW3 Parts 6-9)

### 5.1 The execution model in one paragraph

A CUDA kernel launch runs a **grid** of **blocks**, each of up to 1,024 **threads**. The hardware schedules threads in **warps** of 32 that execute the same instruction together. HW3's element-wise kernels use one thread per output element, with 256 threads per block (`BASE_THREAD_NUM`), and pass shapes and strides by value in a small fixed-size struct (`CudaVec`, at most 8 dimensions). Each thread computes its global index `gid = blockIdx.x * blockDim.x + threadIdx.x`, returns if `gid >= size`, and does its one element. That is enough for every part except a fast matmul.

### 5.2 Coalescing: the warp, not the thread, talks to memory

When the 32 threads of a warp load, the hardware combines their addresses into as few memory transactions as possible. On compute capability 6.0 and later (a T4 is 7.5), NVIDIA's *CUDA C++ Best Practices Guide* (§10.2.1, "Coalesced Access to Global Memory") puts it simply: a warp's access needs as many 32-byte transactions as there are 32-byte segments touched. Thirty-two adjacent floats are 128 bytes, so 4 transactions. Shift them by one float and they straddle 5 segments. Stride them 32 floats apart and every thread needs its own transaction, 32 in all, each moving 32 bytes to deliver 4: 1/8 of the bandwidth is useful.

**Worked example: compacting a transpose.** Let `x` be a contiguous $64\times64$ float32 matrix, and compact `x.T` (shape $(64,64)$, strides $(1,64)$). Output thread `gid` writes `out[gid]`: consecutive threads write consecutive floats, so the $4096/32 = 128$ warps need 4 write transactions each, 512 in all. But thread `gid` = $(i, j)$ reads `x[j * 64 + i]`, and consecutive threads differ in $j$, so their reads are 256 bytes apart: 32 transactions per warp, 4,096 in all, 8× the writes. The cure is to stage a tile in shared memory: read it coalesced along rows, then write it coalesced along columns. Exercise 6 computes these counts for any view.

```python
import numpy as np
def warp_tx(addr, seg=32):
    addr = np.asarray(addr)
    return sum(len(np.unique(addr[w:w + 32] // seg)) for w in range(0, len(addr), 32))
i, j = np.divmod(np.arange(64 * 64), 64)          # thread gid -> output element (i, j)
reads = warp_tx(4 * (j * 64 + i))                 # x.T[i, j] = x[j, i] lives at j*64 + i
writes = warp_tx(4 * np.arange(64 * 64))
assert (reads, writes) == (4096, 512)
assert warp_tx(4 * np.arange(32) + 4) == 5, "misaligned by one float: five segments"
```

### 5.3 Matmul on the GPU

HW3's tests pass with one thread per output element computing a full dot product. Each thread then reads a row of $A$ and a column of $B$ from global memory: the same 0.25 FLOP/B as the untiled CPU loop, far below the T4's balance point of about 25 FLOP/B (§4.2). The fast version loads $T\times T$ tiles of $A$ and $B$ into shared memory cooperatively (coalesced), synchronizes, and lets each thread accumulate a small block of outputs in registers. That is H4 and H5 material, so it is a stretch goal here.

## 6. Memory: the caching allocator

### 6.1 Why a framework cannot just call cudaMalloc

HW3's CUDA backend calls `cudaMalloc` for every new array and `cudaFree` when it dies, and a training step creates and destroys hundreds of intermediates. The PyTorch paper (§5.3) names the problem: `cudaFree` may block its caller until all previously queued work on all GPUs completes, which destroys the CPU's lead over the GPU (the paper's §5.2: Python runs ahead and queues kernels asynchronously). Its Figure 2 shows the first ResNet-50 iteration stalled on `cudaMalloc` and `cudaFree`, and later ones free of them once the cache is warm.

### 6.2 The rules

PyTorch's `CUDACachingAllocator` keeps freed blocks and hands them out again without calling CUDA. Its rules (from `c10/cuda/CUDACachingAllocator.cpp`, pinned in the code reading) are the ones Exercise 8 implements:

1. **Round** every request up to a multiple of 512 bytes, with a minimum of 512.
2. **Two pools**: requests up to 1 MiB are "small", larger ones "large". Pools are **per stream**: a block freed on stream $s$ is reused only on stream $s$, because on the same stream the GPU will execute the old use before the new one in queue order. Using memory on another stream needs `record_stream`.
3. **Best fit**: take the smallest cached block that fits (a `lower_bound` in a set ordered by stream, size and address).
4. **On a miss, allocate a segment**: 2 MiB for small requests, which are packed many to a segment; 20 MiB for requests between 1 and 10 MiB, which also pack (in 2.15 this size is `large_segment_size()`, 20 MiB unless you set `large_segment_size_mb`); otherwise the request rounded up to 2 MiB.
5. **Split** the block if the remainder is at least 512 bytes (small pool) or more than 1 MiB (large pool). A large-pool remainder of 1 MiB or less could never serve a large request, so it stays attached to the allocation.
6. **Merge** a freed block with free neighbours in the same segment.
7. **On out-of-memory**, free cached segments that are entirely free and retry before giving up.

**Worked trace.** Start empty. `malloc(3 MiB)` misses, so the allocator creates a 20 MiB segment and splits it into an allocated 3 MiB block and a free 17 MiB block. `malloc(5 MiB)` reuses the 17 MiB block, splitting off 5 MiB. Free both: they merge with the 12 MiB remainder back into one free 20 MiB block, and `reserved` is still 20 MiB. `malloc(11 MiB)` on a fresh allocator gets a 12 MiB segment; the 1 MiB remainder is not more than 1 MiB, so it is not split, and `allocated` reports 12 MiB.

```python
MiB = 1 << 20
def round_size(n):
    return max(512, 512 * -(-n // 512))
def segment_size(n):
    return 2 * MiB if n <= MiB else 20 * MiB if n < 10 * MiB else 2 * MiB * -(-n // (2 * MiB))
assert round_size(1) == 512 and round_size(1100) == 1536
assert segment_size(round_size(3 * MiB)) == 20 * MiB and segment_size(11 * MiB) == 12 * MiB
assert not (12 * MiB - 11 * MiB > MiB), "large-pool split needs remainder > 1 MiB: no split"
```

### 6.3 Three numbers that disagree

`torch.cuda.memory_allocated()` counts the bytes in live blocks. `torch.cuda.memory_reserved()` counts all the segments the allocator holds, live or cached. `nvidia-smi` shows reserved memory plus the CUDA context (several hundred MiB). The PyTorch docs say it directly: cached memory "will still show as if used in `nvidia-smi`", and `empty_cache()` returns only unused cached segments. **Fragmentation** is the gap between reserved and allocated that cannot serve the next request: free 17 MiB inside a segment pinned by a 3 MiB live block cannot serve an 18 MiB request, so an OOM can happen with plenty of "free" memory (Exercise 8's last test). `PYTORCH_ALLOC_CONF=expandable_segments:True` attacks this by mapping segments that can grow with the CUDA virtual memory API instead of fixed-size ones.

## 7. Convolution by im2col (a preview of HW4)

A 2-D convolution with a $k_h\times k_w$ kernel, stride $s$ and padding $p$ produces $H_o = \lfloor (H + 2p - k_h)/s\rfloor + 1$ rows (and $W_o$ likewise). The im2col trick writes it as one matmul: for an NHWC input, `as_strided` gives a 6-D view of shape $(N, H_o, W_o, k_h, k_w, C)$ with strides $(s_N, s\cdot s_H, s\cdot s_W, s_H, s_W, s_C)$, and no data moves. Reshaping that view to $(N H_o W_o,\ k_h k_w C)$ cannot stay a view (the windows overlap), so it copies, and the copy is $k_h k_w$ times larger than the input. Then multiply by the weights reshaped to $(k_h k_w C, C_{out})$. Lecture 14 and HW4 build `Conv` this way; Exercise 7 does it in NumPy.

```python
N, H, W, C, k = 32, 56, 56, 64, 3                       # a ResNet stage-1 activation, 3x3 conv, padding 1
x_bytes = N * H * W * C * 4
cols_bytes = N * H * W * (k * k * C) * 4                # Ho = Wo = 56 with padding 1
assert cols_bytes == 9 * x_bytes and abs(cols_bytes / 2**20 - 220.5) < 0.1, "a 25 MiB input becomes 220 MiB"
```

cuDNN avoids the blow-up with implicit GEMM (computing the im2col indices inside the kernel), FFT or Winograd, chosen per shape.

## 8. Common mistakes, and how to spot them

- **A slice with compact strides treated as compact** (D1). Symptom: element-wise results on row slices come from the first rows, while printing the slice looks right. Check: compact means compact strides *and* offset 0 *and* the view covers the buffer.
- **A container the module walker skips** (D2). Symptom: eval predictions depend on batch composition; batch size 1 collapses to one class. Check: after `model.eval()`, assert every submodule's `training` flag is False.
- **Reshape of a non-compact array.** needle asserts; NumPy and PyTorch's `reshape` copy silently, which is a performance bug rather than a wrong answer. Profile with `.is_contiguous()` checks.
- **Implicit broadcasting in a port.** needle has none; a bias of shape `(1, out)` must be `broadcast_to` the batch shape explicitly, and its gradient must be summed back over the broadcast axes.
- **Device mismatches.** A bare `Tensor(numpy_array)` in HW3 lands on the default device; pass `device=` everywhere, including in `init.one_hot` inside the softmax loss.
- **Variance by $\mathbb{E}[x^2]-\mathbb{E}[x]^2$ in float32.** Symptom: negative or zero variances for large-mean features. Use two-pass or merged statistics.

## 9. How this is used in practice in 2026

PyTorch 2.15 (October 2026) still runs on this week's ideas: strided tensors, a dispatcher that routes each op to a device's kernel, and the caching allocator. One 2.15 change shows how visible the allocator is: cuBLAS workspaces are now allocated and freed per op, so they no longer stay in `memory_allocated()` (see 🆕). `torch.compile` (Ansel et al., ASPLOS 2024) adds a graph compiler on top of eager mode, and new hardware joins through the `PrivateUse1` backend hook, the route AWS Neuron's native PyTorch support takes (🏢 in the paper guide). Memory planning is still an open problem: the October 2026 peak-memory paper in 🆕 shows that an allocator with history-dependent caching can miss a compiler's predicted peak. Apple's MLX 0.32 changed how it decides contiguity and fixed negative-stride view bugs in 2026: §3, in production. TVM, this week's skim paper, is the compiler answer to "write every kernel for every device".

---

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **Shape, strides and offset; free views and copies.** Element $i$ lives at $\text{offset} + \sum_d i_d\,\text{stride}_d$ in a flat buffer. Permute reorders shape and strides; broadcast sets strides to 0; a slice adds `start * stride` to the offset and multiplies the stride by `step`. None of them moves data. A reshape stays a view only if each new dimension falls inside one chunk of old dimensions whose strides are mutually contiguous (§3.4); flattening a transpose crosses two chunks, so it copies (PyTorch `.reshape`) or fails (`.view`, needle's compact-only `reshape`).
2. **Why HW3's `is_compact` also checks the size.** A row slice like `x[2:4]` has exactly the compact strides of its shape but starts at a nonzero offset inside a larger buffer. Kernels that assume a compact input read from index 0, so they would read the wrong rows. Requiring `prod(shape) == handle.size` (which forces offset 0) makes `compact()` copy such views first (§3.3, D1).
3. **Tiled matmul traffic.** Loads are $MK\lceil N/t_n\rceil + KN\lceil M/t_m\rceil$ elements and stores $MN$, independent of $t_k$; with square tiles the intensity is about $t/\text{itemsize}$ FLOP/B, for example 15.5 for 64×64 float32 tiles at $n = 1024$. HW3 calls `MatmulTiled` only when $m$, $n$ and $p$ are all multiples of the tile size, and every MNIST matmul has 100, 50 or 10 in it, so training uses the plain kernel (§4.2–4.3).
4. **Adam's bias correction and eval mode.** $m_t = (1-\beta_1)\sum_i\beta_1^{t-i}g_i$ has expectation $(1-\beta_1^t)\mathbb{E}[g]$ because it starts at 0, so divide by $1-\beta_1^t$ (and likewise $v_t$). BatchNorm at eval time normalizes with running statistics, because a test batch may be one image (whose batch variance is 0) and its output must not depend on the other images. `eval()` reaches nested layers only if the module walker recurses into every container type, including tuples (D2).
5. **Coalescing.** A warp's 32 loads are served by one 32-byte transaction per distinct segment they touch. Compacting the transpose of a 64×64 float32 matrix writes coalesced (4 per warp, 512 total), but each warp's reads are 256 bytes apart (32 per warp, 4,096 total), 8× the write count (§5.2).
6. **The caching allocator.** `cudaFree` can block until all queued GPU work finishes, so freeing and reallocating per tensor would stall the asynchronous pipeline; the cache reuses freed blocks without CUDA calls. `memory_allocated` counts live blocks; `memory_reserved` counts all cached segments, which is what `nvidia-smi` sees, plus the CUDA context. Fragmentation causes an OOM when free bytes exist only in pieces too small for the request, or inside segments pinned by live blocks, so they cannot be released (§6).

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (CUDACachingAllocator.cpp at 31a77fc)</summary>

1. **The header comment (lines 106–134)** lists: per-stream reuse; best fit with splitting; `cudaMalloc` on a miss; on a failed `cudaMalloc`, free one sufficient unsplit cached block, then all unsplit cached blocks, and retry; separate pools for allocations of at most 1 MB and larger ones; small requests packed into 2 MB buffers; 1–10 MB requests carved from 20 MB blocks; and blocks of at least `max_split_size` never split. Exercise 8 implements all of these except the `max_split_size` rule and the single-block release step, which matter only when `max_split_size` is configured (by default it is the maximum `size_t`, and `release_available_cached_blocks` returns false at once, lines 4164–4166). It also leaves out cross-stream safety through events (`record_stream`), expandable segments, CUDA-graph private pools, garbage collection and statistics.
2. **`round_size` (lines 3207–3219).** By default `roundup_power2_divisions` is 0, so sizes round up to a multiple of 512: 1,100 bytes becomes 1,536. With divisions configured (say 4), a size above `512 * divisions` rounds up to the next quarter between powers of two instead: 5,000,000 bytes lies between 4 MiB and 8 MiB, whose quarters are 1 MiB apart, so it becomes 5 MiB (5,242,880). Fewer distinct sizes means more reuse when shapes vary from step to step, at the cost of up to 25% padding.
3. **`get_allocation_size` and `should_split` (lines 3857–3865, 3837–3855).** At this commit the middle branch returns `AcceleratorAllocatorConfig::large_segment_size()`, which is 20 MiB by default (`large_segment_size_mb` in `PYTORCH_ALLOC_CONF` changes it). A 20 MiB segment can hold several 1–10 MiB tensors, so a model that keeps allocating such tensors makes few `cudaMalloc` calls and the pieces can merge back. The large pool splits only when the remainder exceeds 1 MiB (`kSmallSize`), because a large-pool remainder of 1 MiB or less could never serve a large request (they are all above 1 MiB) and would just be fragmentation; the small pool splits down to 512 bytes because small requests can use such pieces.
4. **`get_free_block` (lines 3867–3928) with the comparator (lines 1225–1238).** The free set is ordered by (stream, size, registration counter, address). `lower_bound` with a key of (this stream, requested size) lands on the first block of this stream whose size is at least the request: the smallest fit, so best fit costs $O(\log n)$. If that iterator is past the end or on another stream, nothing fits. The two `max_split_size` checks refuse to hand an oversize block to a smaller request, and allow an oversize request to take an oversize block only if the waste is under `max_non_split_rounding_size`.
5. **The miss path in `malloc` (lines 1825–2114)** tries, in order: a cached block; the registered free-memory callbacks, then a cached block again; garbage collection of cached blocks if a threshold is set; `alloc_block` (a `cudaMalloc`); `release_available_cached_blocks` then `alloc_block`; `release_cached_blocks` then `alloc_block`; and finally the out-of-memory error, whose message reports allocated, reserved and free memory. `release_cached_blocks` first calls `synchronize_and_free_events`, because a cached block can still be in use by work queued on another stream (recorded with events), and only then returns memory with `cudaFree`.

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design model answer: PyTorch support for a new accelerator</summary>

**Prompt.** Your company has a new training accelerator with 32 GiB of device memory per chip and a C++ runtime (allocate, copy, launch, streams, events). A customer wants to fine-tune a 1B-parameter decoder with standard PyTorch code, changing only the device string. Design the integration.

- **Requirements.** Eager mode first (debuggable, every op), then `torch.compile` for speed. Correctness within float tolerance of a CPU or GPU reference; the same loss curve within noise. Op coverage for the fine-tuning path: embedding, matmul, attention, norms, AdamW, the distributed collectives. A clear story for unsupported ops. Ship as a pip package that tracks PyTorch releases.
- **Data.** Trace the target models on a reference device to collect the exact ops, shapes, dtypes and strides they hit; that list sets the coverage plan. Use PyTorch's OpInfo-based tests as the correctness corpus.
- **Model (architecture).** Register the device through `PrivateUse1` (rename it, add a device guard and generator, register kernels with the dispatcher). Implement a caching allocator on the runtime's allocate and free, with the rules from §6: rounding, small and large pools, per-stream reuse with events for cross-stream use, a release-and-retry OOM path and statistics so `memory_allocated` and `memory_reserved` mean what users expect. Kernels: native kernels for the hot ops, accepting strided inputs or compacting first (§3); a logged CPU fallback for the long tail; compile-and-cache for each op signature if the hardware needs compiled kernels (the first step is slow, later ones hit the cache). For `torch.compile`, a Dynamo backend that lowers FX graphs to the vendor compiler, with fusion.
- **Training.** Memory budget for 1B parameters with AdamW and bf16 mixed precision: bf16 weights and gradients (2 + 2 bytes), an fp32 copy of the weights and two fp32 moments (4 + 4 + 4): 16 bytes per parameter, about 16 GB, leaving roughly 16 GiB for activations, so use activation checkpointing for long sequences, or shard optimizer state across chips (ZeRO/FSDP) for bigger models.
- **Evaluation.** Per-op tests against CPU (tolerances by dtype); gradient checks; model-level parity on the loss curve; microbenchmarks (achieved FLOP/s and bandwidth against the roofline, H1); end-to-end tokens per second and MFU; allocator metrics (reserved over allocated, cudaMalloc-equivalent calls per step after warm-up should be 0, as in Exercise 8's last test).
- **Serving / delivery.** Versioned wheels pinned to PyTorch minor versions; CI on every PyTorch nightly to catch dispatcher and API changes; a compile cache that survives restarts.
- **Cost.** Engineering time is the main cost: prioritize ops by their share of the traced time. On the customer side, report first-step compile time and steady-state step time separately.
- **Risks.** Silent CPU fallbacks that wreck speed (log and count them); numerics that differ from the reference (accumulation order, bf16 rounding); allocator fragmentation with dynamic shapes (expandable segments or size rounding); stream and event bugs that corrupt reused memory (reuse only on the same stream unless recorded); PyTorch API churn.

</details>
