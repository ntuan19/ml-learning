"""Week 10 exercises: systems, profiling, FlashAttention, DDP, ZeRO.

Implement each function, then grade yourself:

    pytest weeks/w10 -q                  # all tests (exercises + debug drills)
    pytest weeks/w10 -k online_logsumexp # one exercise
    python check.py weeks/w10            # the gate

Rules: stdlib and PyTorch only. Everything runs on CPU except Exercise 6
(Triton, needs a CUDA GPU; its tests are marked `gpu` and skip elsewhere).
Exercises 9 and 10 call the module-level `dist` (torch.distributed). The
tests swap it for an in-process stand-in that runs one thread per rank, and
one test runs Exercise 10 on two real gloo processes.
The exercises get harder as the numbers go up.
Lecture notes: weeks/w10/notes.md. Paper guides: papers/flashattention.md, papers/zero.md.
"""
from __future__ import annotations

import math
import statistics
import time
from typing import Callable, Iterable

import torch
import torch.distributed as dist
import torch.nn as nn

try:  # Exercise 6 only. Triton ships with CUDA builds of PyTorch on Linux.
    import triton
    import triton.language as tl
except ImportError:  # macOS, CPU-only installs
    triton = None
    tl = None


# ---------------------------------------------------------------------------
# Exercise 1: a benchmark harness that respects asynchronous execution
# ---------------------------------------------------------------------------
def benchmark(
    fn: Callable[[], object],
    *,
    warmup: int = 5,
    iters: int = 10,
    sync: Callable[[], None] | None = None,
    timer: Callable[[], float] = time.perf_counter,
) -> dict:
    """Time `fn()` the way CS336 A2 section 2.1.3 asks for, with warm-up and syncs.

    GPU work is asynchronous: `fn()` returns as soon as its kernels are queued.
    So every timed call is bracketed by `sync()` on both sides:

        sync(); t0 = timer(); fn(); sync(); t1 = timer()

    The first sync drains work still queued from earlier calls (for example the
    warm-up), so it is not billed to this call. The second waits for this call's
    own work to finish.

    Args:
        fn: the work to time, called with no arguments.
        warmup: untimed calls made first (compilation, caches, allocator). >= 0.
        iters: timed calls. >= 1.
        sync: blocks until the device is idle. None means
            torch.cuda.synchronize when CUDA is available, otherwise a no-op.
        timer: wall-clock in seconds.
    Returns:
        {"mean", "std", "median": float seconds, "times": list of iters floats}.
        std is the sample standard deviation (divide by n - 1), 0.0 when iters == 1.
    Raises:
        ValueError if warmup < 0 or iters < 1.
    """
    raise NotImplementedError("Exercise 1: benchmark")


# ---------------------------------------------------------------------------
# Exercise 2: ZeRO memory and communication accounting
# ---------------------------------------------------------------------------
def zero_accounting(num_params: int, n_gpus: int, stage: int, k: int = 12) -> dict:
    """Per-GPU model-state memory and per-step communication for ZeRO stages 0-3.

    Mixed-precision Adam as in ZeRO (Rajbhandari et al. 2019, section 3.1):
    fp16 parameters (2 bytes each), fp16 gradients (2 bytes) and K bytes of
    optimizer state per parameter (fp32 primary copy of the weights, momentum and variance: K = 12).

        stage 0 (plain DP):        2Psi + 2Psi + K Psi
        stage 1 (P_os):            2Psi + 2Psi + K Psi / N
        stage 2 (P_os+g):          2Psi + (2Psi + K Psi) / N
        stage 3 (P_os+g+p):        (2Psi + 2Psi + K Psi) / N

    Communication (section 7) counts the elements each GPU sends per step with a
    ring collective: a reduce-scatter or an all-gather of Psi elements sends
    (N - 1)/N * Psi. Stages 0-2 need one reduce-scatter and one all-gather
    (an all-reduce is exactly that pair): 2 (N-1)/N Psi. Stage 3 all-gathers the
    parameters twice (forward and backward) and reduce-scatters the gradients
    once: 3 (N-1)/N Psi.

    Args:
        num_params: Psi, the parameter count. n_gpus: N >= 1. stage: 0, 1, 2 or 3.
        k: optimizer-state bytes per parameter.
    Returns:
        {"params", "grads", "optimizer", "total": float bytes per GPU,
         "comm_elements": float elements sent per GPU per step}.
    Raises:
        ValueError for an unknown stage or n_gpus < 1.
    Paper: papers/zero.md (Fig. 1, Table 1, section 7.2).
    """
    raise NotImplementedError("Exercise 2: zero_accounting")


# ---------------------------------------------------------------------------
# Exercise 3: the alpha-beta cost model of ring collectives
# ---------------------------------------------------------------------------
def ring_collective_time(op: str, nbytes: float, world_size: int, bus_bw: float, latency: float = 0.0) -> float:
    """Seconds for a ring collective under the alpha-beta model.

    A ring splits the full buffer of S = nbytes into n chunks of S/n. Each step,
    every rank sends one chunk to its neighbour, costing latency + (S/n) / bus_bw.

        reduce_scatter, all_gather:  (n - 1) steps
        all_reduce:                  2 (n - 1) steps  (reduce-scatter, then all-gather)

    nbytes is the size of the FULL (unsharded) tensor: the input of a
    reduce-scatter, the output of an all-gather. With latency = 0 the nccl-tests
    "bus bandwidth" of the result, busbw = (S / T) * factor with factor
    2(n-1)/n for all_reduce and (n-1)/n for the others, equals bus_bw exactly.

    Args:
        op: "all_reduce", "reduce_scatter" or "all_gather".
        nbytes: S in bytes. world_size: n >= 1.
        bus_bw: bytes per second over one link. latency: alpha, seconds per step.
    Returns:
        T in seconds (0.0 when world_size == 1).
    Raises:
        ValueError for an unknown op.
    """
    raise NotImplementedError("Exercise 3: ring_collective_time")


# ---------------------------------------------------------------------------
# Exercise 4: one-pass (online) log-sum-exp
# ---------------------------------------------------------------------------
def online_logsumexp(blocks: Iterable[torch.Tensor]) -> torch.Tensor:
    """log sum_j exp(x_j) over the last dim of a stream of blocks, in ONE pass.

    This is the running (max, sum) pair at the heart of FlashAttention
    (Milakov and Gimelshein 2018; FlashAttention section 3.1). For each block:

        m_new = max(m, rowmax(x))
        l     = l * exp(m - m_new) + rowsum(exp(x - m_new))

    and the answer is m + log l.

    Args:
        blocks: an iterable of tensors of shape (..., b_j). The leading dims match
            across blocks; b_j may differ. Values are finite or -inf. The source
            may REUSE ONE BUFFER for every block, so never keep a reference to an
            earlier block: fold it into (m, l) before you ask for the next.
    Returns:
        (...,) tensor, same dtype as the blocks, equal to torch.logsumexp of the
        concatenation along the last dim. Stable for |x| ~ 1e4 in float32.
        A row that is all -inf gives -inf (never NaN).
    Raises:
        ValueError if `blocks` is empty.
    Constraints: no torch.cat of the blocks, no second pass.
    """
    raise NotImplementedError("Exercise 4: online_logsumexp")


# ---------------------------------------------------------------------------
# Exercise 5: merge two partial attention results (split-KV / ring attention)
# ---------------------------------------------------------------------------
def merge_attention_states(
    o_a: torch.Tensor, lse_a: torch.Tensor, o_b: torch.Tensor, lse_b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine attention computed over two disjoint key sets A and B.

    If o_a = softmax(S_A) V_A with lse_a = logsumexp(S_A) (and the same for B),
    attention over A and B together is

        lse = log(exp(lse_a) + exp(lse_b))
        o   = exp(lse_a - lse) * o_a + exp(lse_b - lse) * o_b

    This is how Flash-Decoding, split-KV kernels and ring / context parallelism
    stitch partial results together.

    Args:
        o_a, o_b: (..., d) partial outputs. lse_a, lse_b: (...,) their log-sum-exps.
            lse = -inf marks an EMPTY key set (for example a fully masked split);
            its o may hold anything, even NaN, and must be ignored.
    Returns:
        (o, lse) with the shapes and dtypes of (o_a, lse_a). If both are empty,
        o = 0 and lse = -inf. Stable when |lse| ~ 1e4 in float32.
    """
    raise NotImplementedError("Exercise 5: merge_attention_states")


# ---------------------------------------------------------------------------
# Exercise 6: row softmax in Triton with an online normalizer (GPU)
# ---------------------------------------------------------------------------
# Write your kernel here, inside `if triton is not None:`, decorated with
# @triton.jit, so this file still imports on machines without Triton.


def softmax_triton(x: torch.Tensor) -> torch.Tensor:
    """Softmax over the last dim with a Triton kernel, any row length.

    One program per row. The row is read in chunks of BLOCK columns
    (BLOCK = a power of two, at most 1024), so rows longer than one block work.
    Pass 1 computes the max and the normalizer online (Exercise 4's update, one
    running pair per lane); pass 2 writes exp(x - max) / sum. Accumulate in
    float32 whatever the input dtype. Use plain pointers with masks
    (`tl.make_block_ptr` was removed in Triton 3.9).

    Args:
        x: (..., n) CUDA tensor, float32, float16 or bfloat16. Entries may be -inf
            (masked); a row must have at least one finite entry.
    Returns:
        Tensor of the same shape and dtype, matching torch.softmax(x, -1).
    Raises:
        ValueError if x is not on a CUDA device. ImportError if Triton is missing.
    """
    raise NotImplementedError("Exercise 6: softmax_triton")


# ---------------------------------------------------------------------------
# Exercise 7: tiled FlashAttention forward with causal tile skipping
# ---------------------------------------------------------------------------
def flash_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    block_q: int = 16,
    block_k: int = 16,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """FlashAttention-2 forward pass, tiled, in PyTorch (Dao 2023, Algorithm 1).

    For each query tile, loop over key tiles keeping a running row max m, row
    sum l and unnormalized output acc:

        S = Q_i K_j^T * scale
        m_new = max(m, rowmax(S));  P = exp(S - m_new)
        l   = exp(m - m_new) * l   + rowsum(P)
        acc = exp(m - m_new) * acc + P V_j
        ...  O_i = acc / l,  lse_i = m + log l

    Causal masking is BOTTOM-RIGHT aligned, as in FlashAttention 2+ and decoding
    with a KV cache: query row i sits at absolute position i + (Nk - Nq), and it
    may attend to keys at positions <= its own. Skip a key tile entirely when
    every (query, key) pair in it is masked; never compute it.

    Args:
        q: (..., Nq, d). k: (..., Nk, d). v: (..., Nk, dv). Same leading dims and dtype.
            Nq and Nk need not be multiples of the block sizes.
        causal: apply the bottom-right causal mask (requires Nq <= Nk).
        block_q, block_k: tile sizes. scale: defaults to 1 / sqrt(d).
    Returns:
        (o, lse, tiles_visited): o (..., Nq, dv) in q's dtype; lse (..., Nq) in
        float32 (float64 for float64 inputs); tiles_visited = the number of
        (query tile, key tile) pairs computed. Leading dims are processed together,
        so they don't multiply the count.
    Constraints: never materialize an Nq x Nk tensor (scores, probabilities or
        masks). Accumulate in float32 (float64 for float64 inputs), so bfloat16
        and float16 inputs work. Compute the tile products with matmuls (@):
        a test counts FLOPs (torch.utils.flop_counter) to check that skipped
        tiles are really never computed.
    Raises:
        ValueError if causal and Nq > Nk.
    Paper: papers/flashattention.md (section 3.1, Algorithm 1; App. B.3).
    """
    raise NotImplementedError("Exercise 7: flash_attention_forward")


# ---------------------------------------------------------------------------
# Exercise 8: tiled FlashAttention backward (recompute P, the D trick)
# ---------------------------------------------------------------------------
def flash_attention_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    causal: bool = False,
    block_q: int = 16,
    block_k: int = 16,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FlashAttention backward, tiled (FlashAttention App. B.4, FA2 Algorithm 2).

    Nothing of size Nq x Nk is stored from the forward pass. Recompute each tile
    of P from Q, K and the saved lse, and use D = rowsum(dO * O), which equals
    rowsum(P * dP) (FlashAttention eq. 4), so the softmax backward needs no
    full row of P:

        D_i  = rowsum(dO_i * O_i)
        P    = exp(Q_i K_j^T * scale - lse_i)        (masked entries -> 0)
        dV_j += P^T dO_i
        dP   = dO_i V_j^T
        dS   = P * (dP - D_i)
        dQ_i += dS K_j * scale
        dK_j += dS^T Q_i * scale

    Args:
        q, k, v, causal, block_q, block_k, scale: as in flash_attention_forward.
        o: (..., Nq, dv) and lse: (..., Nq), its outputs. do: (..., Nq, dv), dL/dO.
    Returns:
        (dq, dk, dv) with the shapes and dtypes of (q, k, v).
    Constraints: never materialize an Nq x Nk tensor; skip fully masked tiles
        (a test counts the matmul FLOPs). Accumulate in float32 (float64 for
        float64 inputs), so bfloat16 and float16 inputs work.
    Raises:
        ValueError if causal and Nq > Nk.
    Paper: papers/flashattention.md (App. B.2 and B.4, eq. 3-6).
    """
    raise NotImplementedError("Exercise 8: flash_attention_backward")


# ---------------------------------------------------------------------------
# Exercise 9: DDP with gradient buckets that overlap communication with backward
# ---------------------------------------------------------------------------
class BucketedDDP(nn.Module):
    """Data-parallel wrapper that all-reduces gradients in buckets during backward.

    CS336 A2 has you overlap one all-reduce per parameter. Real DDP (Li et al.
    2020, PyTorch Distributed) groups parameters into ~25 MB buckets: fewer,
    larger messages amortize the per-call latency, and each bucket still starts
    as soon as all its gradients exist.

    __init__(module, bucket_size_mb):
        1. Broadcast every parameter from rank 0 so all replicas start equal.
        2. Build buckets from the parameters with requires_grad, taken from
           module.named_parameters() in REVERSE order (backward produces the last
           layer's gradients first). Fill greedily: start a new bucket when adding
           the next parameter would push the current one past
           bucket_size_mb * 2**20 bytes. A parameter bigger than the cap gets a
           bucket to itself.
        3. Register a hook on each parameter (register_post_accumulate_grad_hook).
           When the last gradient of a bucket arrives, flatten the bucket's
           gradients into one 1-D tensor and launch
           dist.all_reduce(flat, op=dist.ReduceOp.SUM, async_op=True).

    Attributes:
        module: the wrapped model. forward() calls it.
        buckets: list[list[str]], the parameter names (as in
            module.named_parameters()) of each bucket, in launch order.

    finish_gradient_synchronization():
        Wait for every launched bucket, divide by the world size, copy the
        averaged values back into each parameter's .grad, and reset so the next
        step works. Call it after loss.backward() and before optimizer.step().

    Every parameter with requires_grad must get a gradient each step. Parameters
    with requires_grad=False are not in any bucket and are never communicated.
    """

    def __init__(self, module: nn.Module, bucket_size_mb: float):
        super().__init__()
        raise NotImplementedError("Exercise 9: BucketedDDP")

    def forward(self, *args, **kwargs):
        raise NotImplementedError("Exercise 9: BucketedDDP")

    def finish_gradient_synchronization(self) -> None:
        raise NotImplementedError("Exercise 9: BucketedDDP")


# ---------------------------------------------------------------------------
# Exercise 10: ZeRO stage 1 AdamW with a flat, padded shard
# ---------------------------------------------------------------------------
class ZeroOneAdamW:
    """AdamW whose state is sharded across ranks (ZeRO P_os, section 5.1).

    It also does the gradient averaging, so use it WITHOUT DDP: every rank runs
    forward and backward on its own micro-batch, then calls step().

    __init__(params, lr, betas, eps, weight_decay):
        Keep the parameters with requires_grad, in order. Let Psi be their total
        element count, world = dist.get_world_size(), S = ceil(Psi / world).
        Lay all parameters end to end in one flat vector, zero-padded to
        world * S elements. This rank owns the slice [rank * S, (rank + 1) * S).
        Hold that slice as an nn.Parameter and give it to a local
        torch.optim.AdamW with the same hyperparameters. (AdamW is elementwise,
        so stepping a slice equals stepping the whole tensor.)

    step():
        1. Flatten the gradients the same way (padded to world * S).
        2. dist.reduce_scatter_tensor(shard_grad, flat_grad, op=SUM), then divide
           by world: this rank now holds the averaged gradient of its slice.
        3. One AdamW step on the slice.
        4. dist.all_gather_into_tensor(full, shard) and copy the result back into
           every parameter. All ranks end bitwise equal.
        Exactly one reduce-scatter and one all-gather per step: the same bytes as
        DDP's all-reduce, with 1/world of the optimizer state.

    zero_grad(): set every parameter's .grad to None.
    state_numel(): after the first step, the optimizer-state elements this rank
        holds (exp_avg + exp_avg_sq = 2 * S; ignore the step counter).

    Paper: papers/zero.md (sections 5.1 and 7.2.1).
    """

    def __init__(self, params: Iterable[nn.Parameter], lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.01):
        raise NotImplementedError("Exercise 10: ZeroOneAdamW")

    def zero_grad(self, set_to_none: bool = True) -> None:
        raise NotImplementedError("Exercise 10: ZeroOneAdamW")

    def step(self) -> None:
        raise NotImplementedError("Exercise 10: ZeroOneAdamW")

    def state_numel(self) -> int:
        raise NotImplementedError("Exercise 10: ZeroOneAdamW")
