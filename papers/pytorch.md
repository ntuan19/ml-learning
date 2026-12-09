# PyTorch: An Imperative Style, High-Performance Deep Learning Library

**Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan et al. (21 authors), NeurIPS 2019** · [arXiv:1912.01703](https://arxiv.org/abs/1912.01703) (v1, 3 December 2019) · Week [h3](../weeks/h3/README.md) · Exercise: `weeks/h3/exercises.py` #8 (the caching allocator of §5.3), with #2–#3 for the tensor views behind §4.2

> **Why it matters:** this is the design document of the framework you use every day, written by the people who built it. It argues that eager, "just Python" execution can be fast if the runtime is engineered carefully, and it names the four pieces that make it so: a C++ core, asynchronous GPU execution, a caching allocator and reference counting. You are building small versions of all four in needle this week.

## Reading map (~1.25 h)

Section numbers and titles are copied from the paper (arXiv v1, 12 pages including references; the Appendix that §6.3 mentions is not in the arXiv version). The paper has no numbered equations, so this guide tags the two models it states in prose by section (`§5.2`, `§5.3`).

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Abstract, §1 Introduction | Skim | The claim: usability and speed are compatible |
| §2 Background | Skim | Four trends: array languages, automatic differentiation, open-source Python, GPUs |
| §3 Design principles | Read | "Be Pythonic", "Put researchers first", "Provide pragmatic performance" (trading 10% speed for simplicity is fine, 100% is not), "Worse is better" |
| §4 Usability centric design: §4.1 Deep learning models are just Python programs | Read | Listing 1 (a custom layer) and Listing 2 (a GAN step): exactly needle's `Module` design. Listing 1's `LinearLayer` even stores its weight as (in, out), as HW2's `Linear` does; and spot the typo in `FullBasicModel.forward` (`t3 = self.fc(t1)` skips the ReLU) |
| §4.2 Interoperability and extensibility | Read | Zero-copy exchange with NumPy and DLPack: two views of one memory region, the idea behind HW3's NDArray |
| §4.3 Automatic differentiation | Read | Operator overloading, reverse mode, and the tensor *versioning* system that makes in-place mutation safe |
| §5 Performance focused implementation (intro), §5.1 An efficient C++ core | Read | libtorch, gradients computed without the GIL, bindings generated from YAML |
| §5.2 Separate control and data flow | Read carefully | Python decides; the GPU executes a FIFO of kernels on a CUDA stream, asynchronously |
| §5.3 Custom caching tensor allocator | Read carefully | Exercise 8. Why `cudaFree` is the bottleneck, 512-byte rounding, one pool per stream and why that is safe |
| §5.4 Multiprocessing | Skim | Tensors moved to shared memory instead of pickled |
| §5.5 Reference counting | Read | Why not a garbage collector: GPU memory is scarce, so free at the exact moment the count hits zero |
| §6 Evaluation: §6.1 Asynchronous dataflow, Fig. 1 | Study | The CPU queues work about three times faster than the GPU executes it |
| §6.2 Memory management, Fig. 2 | Study | The first iteration stalls on `cudaMalloc`/`cudaFree`; later ones don't |
| §6.3 Benchmarks, Table 1 | Read | Within 17% of the fastest framework on six models |
| §6.4 Adoption, Fig. 3 | Skim | arXiv mentions |
| §7 Conclusion and future work | Skim | The plans for the PyTorch JIT and for distributed training, both since replaced or grown (see "Since then") |
| §8 Acknowledgements, References | Skip | |

## The key idea in plain English

A static-graph framework (TensorFlow 1, Caffe) asks you to describe the whole computation first, then runs it. That is fast but painful: you cannot use a debugger, a `print`, or a Python `if`. PyTorch runs each operation the moment Python reaches it, and wins back the speed through engineering: the heavy code is C++, the GPU work is queued so Python never waits for it, memory comes from a cache instead of the driver, and tensors die exactly when the last reference goes. **Analogy:** a restaurant where the waiter (Python) takes each order and pins it to the kitchen's ticket rail (the CUDA stream) without waiting for the dish. As long as the waiter writes tickets faster than the kitchen cooks, the kitchen never idles, and the waiter's slowness does not matter. The caching allocator is the stack of clean plates by the pass: grabbing one is instant, while asking the dishwasher (`cudaFree`) means waiting for everything ahead of you.

## Key equations

**Asynchronous execution (§5.2, §6.1).** With kernels queued on one stream, a training step costs roughly

$$T_{\text{step}} \approx \max\bigl(T_{\text{CPU}},\ T_{\text{GPU}}\bigr) \quad\text{instead of}\quad T_{\text{CPU}} + T_{\text{GPU}},\tag{§5.2}$$

where $T_{\text{CPU}}$ is the time Python and the C++ dispatcher take to decide and enqueue the step's operators, and $T_{\text{GPU}}$ is the time the device spends executing them. The GPU stays busy only while the queue never empties, that is while $T_{\text{CPU}} < T_{\text{GPU}}$; in the paper's ResNet-50 trace (Fig. 1) GPU execution takes about three times longer than CPU scheduling. Any call that waits for the GPU (`.item()`, `.numpy()`, a `cudaFree`) empties the queue, and the host work that follows it, until the next kernel is queued, adds to the step instead of hiding under GPU work.

**Why one pool per stream is safe (§5.3).** Let a block be freed on the CPU at time $t_f$ and reallocated at $t_a > t_f$. Its last GPU use $u$ was enqueued before $t_f$, and the new use $u'$ after $t_a$. If both are on the same stream $s$, the stream executes in enqueue order, so

$$\text{enqueue}(u) < t_f < t_a < \text{enqueue}(u') \ \Rightarrow\ \text{finish}(u) \le \text{start}(u') \quad\text{on stream } s,\tag{§5.3}$$

and the memory can be reused at once, with no synchronization. Across streams that order is not guaranteed, which is why a block is reused only on its own stream, and why using a tensor on a second stream needs `record_stream` (an event the allocator waits on). The same section rounds every allocation up to a multiple of 512 bytes, which Exercise 8 implements together with the rest of today's allocator rules (pools, segment sizes, splitting, merging).

**A worked example.** Suppose Python takes 30 µs to enqueue each of 300 kernels in a step (9 ms), the host also spends 8 ms per step loading the next batch and logging ($T_{\text{CPU}} = 17$ ms), and the GPU averages 90 µs per kernel ($T_{\text{GPU}} = 27$ ms). Asynchronous execution gives $\max(17, 27) = 27$ ms per step: the data loading hides under the previous step's kernels. Now log the loss with `.item()` at the end of every step. The CPU waits for the GPU to finish, then loads the batch while the GPU sits idle: about $27 + 8 = 35$ ms, 30% slower, from one innocent-looking call. Shrink the model instead so the GPU averages 20 µs per kernel ($T_{\text{GPU}} = 6$ ms), and the step becomes CPU-bound at 17 ms, which is why small models gain from `torch.compile` and CUDA graphs (less CPU work per step) and large ones barely notice Python.

## What to notice in the results

- **Fig. 1** (§6.1): the arrows pair each operator's launch on the CPU row with its execution on the GPU row. They lean further right as the trace goes on, because the CPU pulls ahead: that lead is the whole design working.
- **Fig. 2** (§6.2): the first iteration is full of `cudaMalloc` and `cudaFree` and leaves the GPU idle; later iterations barely call them, because the cache is warm. This is Exercise 8's steady-state test (no device malloc after warm-up) on a real model.
- **Table 1** (§6.3): PyTorch is within 17% of the fastest framework on every model, and the authors attribute the parity to everyone calling the same cuDNN and cuBLAS. The lesson cuts both ways: the framework's job is to not get in the kernels' way, and the kernels are where the speed is (H4 and H5).

## 🏢 Internal pairing

[*HPC07: Going Native: PyTorch on Trainium with Neuron*](https://broadcast.amazon.com/videos/1893545) 🏢 (Broadcast; the page shows no length, about 45–50 min estimated from the transcript, and the first part is the relevant one). It describes the Neuron SDK's move from the XLA bridge to native PyTorch, which is the 2026 version of this paper's thesis: register a device through the dispatcher's `PrivateUse1` hook, run eager mode op by op (with a per-op compile cache), offer `torch.compile` as the graph path, and register custom kernels the way Triton kernels are registered on GPUs. Watch it after §5.1–5.2 and compare it with the system-design prompt in the week's README. The rest of the talk covers parallelism (H8 material).

## Since then (as of December 2026)

- **PyTorch 2 and `torch.compile`.** The JIT promised in §7 arrived in a different form: TorchDynamo captures graphs from Python bytecode and TorchInductor compiles them, keeping eager semantics. Ansel et al., [*PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*](https://docs.pytorch.org/assets/pytorch2-2.pdf) (ASPLOS 2024).
- **The allocator grew up.** Configuration through `PYTORCH_ALLOC_CONF` (`max_split_size_mb`, `roundup_power2_divisions`, `garbage_collection_threshold`, `expandable_segments`), private memory pools for CUDA graphs, and memory snapshots for debugging. See the [CUDA semantics notes, "Memory management"](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) and [Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html). The week's code reading pins the current source.
- **New hardware joins through the dispatcher.** The `PrivateUse1` mechanism ([tutorial](https://docs.pytorch.org/tutorials/advanced/privateuseone.html)) lets an out-of-tree backend register a device, kernels and an allocator, the route the internal talk above describes for Trainium.
- **PyTorch 2.15 (28 October 2026)** changed how cuBLAS and cuBLASLt workspaces are allocated: per operation instead of cached per handle and stream, so `torch.cuda.memory_allocated()` no longer includes them ([release notes](https://github.com/pytorch/pytorch/releases/tag/v2.15.0)).
- **Memory planning against a caching allocator is still hard.** Fomin, Koryabkin and Sheludko ([arXiv:2610.23328](https://arxiv.org/abs/2610.23328), October 2026) reorder operators to lower peak memory and find that handing a better order back to TorchInductor is unreliable: the regenerated program misses its predicted peak in 22 of 54 CPU configurations. Their exact method needs allocation that does not depend on history, and they show why the GPU caching allocator breaks that condition.
- **Frameworks from scratch keep the same skeleton.** BluTrain ([arXiv:2606.24780](https://arxiv.org/abs/2606.24780), June 2026) is a C++/CUDA training framework with a typed tensor module and reverse-mode autograd, a caching allocator and an MLIR-based compiler. It reports 407K tokens/s against PyTorch's 395K for GPT-2 124M in FP32 on 8 RTX 6000 Ada GPUs: the paper's four pieces, rebuilt.

## Questions

1. §3 says trading 10% of speed for a much simpler model is acceptable but 100% is not. Name one PyTorch design choice in §5 that follows from the first half of that sentence, and one that follows from the second.
2. Why does the paper choose reference counting over garbage collection (§5.5), and what would happen to peak GPU memory in a training loop under a collector that runs every few seconds?
3. Using the §5.3 argument, explain exactly when the allocator can hand a just-freed block to a new allocation without any synchronization, and what goes wrong if a tensor is also used on a second stream without `record_stream`.
4. §6.1 says GPU execution takes about three times longer than CPU scheduling for ResNet-50. What happens to throughput as the ratio approaches 1, and what are two ways to push it back up?
5. §4.2 says `torch.from_numpy()` takes constant time no matter how large the array is. Explain why in terms of shape, strides and storage, and give one operation on the result that would break the sharing.

<details><summary>Answers</summary>

1. **Accepting a small cost for simplicity:** eager execution itself, one operator at a time with no whole-program optimizer; one memory pool per stream, which fragments memory across streams and has corner cases the paper accepts because they "almost never" matter (§5.3); and raising an error on hard in-place mutations instead of adding copy-on-write (§4.3). **Refusing a large cost:** the C++ core that computes gradients without holding the GIL (§5.1), asynchronous execution on CUDA streams (§5.2), the caching allocator (§5.3) and reference counting (§5.5), each extra machinery added because the simple version would be several times slower or need far more memory.
2. A collector frees memory only when it runs, so dead tensors pile up between runs and the program needs more memory overall (§5.5); Torch7 users sprinkled manual collector calls to dodge OOMs. In a training loop, every step's activations and temporaries would stay allocated until the next collection, so peak memory would be several steps' worth of temporaries instead of one, forcing a smaller batch. Reference counting frees each tensor the moment its last reference goes, so the caching allocator can hand that block to the next operator in the same step.
3. Reuse is safe when the free and the reallocation happen on the CPU in that order and both uses are on the same stream: the stream runs kernels in enqueue order, so the old kernel finishes before the new one starts, even though the CPU freed the block while the GPU was still using it. If the tensor was also used on stream $s_2$ and the allocator does not know, it may hand the block to a new allocation on $s_1$ while the $s_2$ kernel is still reading or writing it, which corrupts data silently. `record_stream` makes the allocator record an event on $s_2$ and wait for it before reusing the block.
4. As $T_{\text{CPU}}/T_{\text{GPU}}$ approaches 1, the queue no longer stays full, so any jitter or synchronizing call leaves the GPU idle; past 1 the GPU waits for every launch and the step time becomes $T_{\text{CPU}}$, bound by Python and dispatch overhead. Push it back with more work per kernel (larger batches, fused operators through `torch.compile`) or with less CPU work per step (CUDA graphs replay a whole step with one launch; avoid synchronizing calls such as `.item()`).
5. The tensor is a new view (shape, strides, offset, dtype) over the NumPy array's existing buffer: nothing is copied, so the cost does not depend on the size (§4.2 and notes §3). The sharing breaks when the data must move or be rearranged: `.to("cuda")` copies to device memory, `.contiguous()` on a non-contiguous view copies, and so does `.clone()`; a type conversion such as `.float()` on a float64 array copies too.

</details>
