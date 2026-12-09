"""Week H8 exercises: multi-chip training and serving, pruning, distillation.

Implement each function, then grade yourself:

    pytest weeks/h8 -q                     # all tests (exercises + debug drills)
    pytest weeks/h8 -k ring_allreduce_sim  # one exercise
    python check.py weeks/h8               # the gate

Rules: stdlib, NumPy and PyTorch only, CPU only. Nothing here opens a socket:
Exercises 9 and 10 are per-rank (SPMD) code that receives its collective as a
function argument, and the tests run one thread per rank with an in-process
all-reduce. The exercises get harder as the numbers go up.
Lecture notes: weeks/h8/notes.md. Paper guides: papers/megatron-lm.md,
papers/horovod.md.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import torch
import torch.nn.functional as F

AllReduce = Callable[..., torch.Tensor]


# ---------------------------------------------------------------------------
# Exercise 1: the alpha-beta cost of an all-reduce
# ---------------------------------------------------------------------------
def allreduce_time(nbytes: float, p: int, alpha: float, beta: float, algo: str = "ring") -> float:
    """Time of one all-reduce of `nbytes` bytes over p ranks in the alpha-beta model.

    alpha is the cost of one message (s), beta the cost of one byte (s/B, the
    inverse of the link bandwidth). Every step sends one message per rank,
    all ranks in parallel, so a step that moves k bytes costs alpha + k * beta.

        "ring"      reduce-scatter + all-gather around a ring:
                    2(p-1) alpha + 2(p-1)/p * n beta          (any p)
        "rhd"       recursive halving (reduce-scatter) then doubling (all-gather):
                    2 log2(p) alpha + 2(p-1)/p * n beta       (p a power of two)
        "doubling"  recursive doubling, the whole buffer every step:
                    log2(p) (alpha + n beta)                  (p a power of two)

    Returns 0.0 for p == 1. Raises ValueError for p < 1, an unknown algo, or
    p not a power of two for "rhd" and "doubling". Notes section 2.
    """
    raise NotImplementedError("Exercise 1: allreduce_time")


def hierarchical_allreduce_time(
    nbytes: float,
    nodes: int,
    gpus_per_node: int,
    intra: tuple[float, float],
    inter: tuple[float, float],
) -> float:
    """Two-level all-reduce: ring reduce-scatter inside each node, ring all-reduce
    across nodes on each GPU's 1/g shard (the g rails run in parallel), ring
    all-gather inside each node.

        T = 2 * [(g-1) a1 + (g-1)/g * n b1] + ring(n/g bytes, nodes, a2, b2)

    Args:
        nbytes: bytes per GPU to reduce.
        intra, inter: (alpha, beta) inside a node and between nodes (beta per
            GPU's own network link).
    """
    raise NotImplementedError("Exercise 1: hierarchical_allreduce_time")


# ---------------------------------------------------------------------------
# Exercise 2: Horovod tensor fusion
# ---------------------------------------------------------------------------
def fusion_buckets(
    sizes: Sequence[int], buffer_bytes: int, dtypes: Sequence[str] | None = None
) -> list[list[int]]:
    """Group gradient tensors into fusion buckets (Horovod, Sergeev & Del Balso 2018, section 7).

    Tensors arrive in ready order (sizes[i] bytes, optionally dtypes[i]). Walk them
    in that order and greedily fill a bucket: start a new bucket when the next
    tensor would push the bucket past `buffer_bytes`, or when its dtype differs
    from the bucket's. A tensor larger than the buffer goes in a bucket of its own.
    Never reorder or split tensors.

    Returns a list of buckets, each a list of tensor indices, in order.
    Example: sizes [3, 3, 3, 5, 1], buffer 6 -> [[0, 1], [2], [3, 4]].
    Paper: papers/horovod.md
    """
    raise NotImplementedError("Exercise 2: fusion_buckets")


def fused_allreduce_time(
    sizes: Sequence[int], buffer_bytes: int, p: int, alpha: float, beta: float
) -> float:
    """Total ring all-reduce time when the tensors are fused into buckets:
    one ring all-reduce (Exercise 1) per bucket, buckets one after another."""
    raise NotImplementedError("Exercise 2: fused_allreduce_time")


# ---------------------------------------------------------------------------
# Exercise 3: activation memory with tensor and sequence parallelism
# ---------------------------------------------------------------------------
def activation_memory_per_layer(
    s: int, b: int, h: int, a: int, t: int = 1, sp: bool = False, recompute: str = "none"
) -> float:
    """Bytes of activations one transformer layer stores for backward, per device
    (Korthikanti et al. 2022, Table 2: 16-bit activations, 1-byte dropout masks).

    s sequence length, b microbatch size, h hidden size, a attention heads,
    t tensor-parallel size, sp sequence parallelism on/off, recompute one of
    "none", "selective" (recompute the attention core: drops the 5as/h term), "full".

        none,      no SP:  sbh (10 + 24/t + 5as/(ht))
        none,      SP:     sbh/t (34 + 5as/h)
        selective, no SP:  sbh (10 + 24/t)
        selective, SP:     sbh * 34/t
        full (any t, sp):  2 sbh   (only the layer input is kept)

    With t = 1 the first line is eq. (1), sbh(34 + 5as/h). Raises ValueError for an
    unknown `recompute`.
    """
    raise NotImplementedError("Exercise 3: activation_memory_per_layer")


# ---------------------------------------------------------------------------
# Exercise 4: knowledge distillation
# ---------------------------------------------------------------------------
def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    T: float = 2.0,
    alpha: float = 0.5,
) -> torch.Tensor:
    """Hinton, Vinyals & Dean (2015) distillation loss, averaged over the batch.

        L = alpha * T^2 * KL(p_teacher^T || p_student^T) + (1 - alpha) * CE(student, labels)

    p^T = softmax(logits / T). KL is the forward KL (teacher first), summed over
    classes and averaged over the batch. The cross-entropy uses T = 1. The T^2
    keeps the soft term's gradient the same size as T changes (Hinton et al. section 2).
    The teacher is a fixed target: no gradient flows into teacher_logits.

    Args:
        student_logits, teacher_logits: (N, K) floats.
        labels: (N,) int64 class ids.
    Returns:
        Scalar tensor. Must stay finite for logits of size 1e4.
    """
    raise NotImplementedError("Exercise 4: distillation_loss")


# ---------------------------------------------------------------------------
# Exercise 5: N:M (2:4) semi-structured sparsity
# ---------------------------------------------------------------------------
def nm_prune_mask(
    W: torch.Tensor, n: int = 2, m: int = 4, scores: torch.Tensor | None = None
) -> torch.Tensor:
    """Boolean N:M mask: in every group of m consecutive entries along the last
    dimension (the input dimension of a (out, in) weight), keep the n entries with
    the largest score; scores default to |W|.

    Raises ValueError if W.shape[-1] is not a multiple of m.
    Returns a bool tensor of W's shape with exactly n True per group.
    """
    raise NotImplementedError("Exercise 5: nm_prune_mask")


def compress_nm(W: torch.Tensor, n: int = 2, m: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Prune a (rows, cols) weight to N:M by magnitude and store it compressed,
    the way sparse tensor cores read it (Mishra et al. 2021, section 3.1):

        values  (rows, cols * n / m)  the kept entries, group by group
        indices (rows, cols * n / m)  int8 position of each kept entry inside its
                                      group, 0..m-1, ascending within a group

    A group with more than m - n zeros still stores n values (some of them 0),
    so every group has the same size. Example (n=2, m=4): the row
    [1, 0, 0, 2, 0, 3, 4, 0] -> values [1, 2, 3, 4], indices [0, 3, 1, 2].
    """
    raise NotImplementedError("Exercise 5: compress_nm")


def nm_sparse_linear(
    x: torch.Tensor, values: torch.Tensor, indices: torch.Tensor, n: int = 2, m: int = 4
) -> torch.Tensor:
    """y = x @ W^T for a compressed N:M weight W of shape (out, in), without ever
    building the dense W.

    Args:
        x: (batch, in).
        values, indices: (out, in * n / m) from compress_nm.
    Returns:
        (batch, out). Stored entry k of a row belongs to group k // n, so its
        input column is (k // n) * m + indices[:, k].
    """
    raise NotImplementedError("Exercise 5: nm_sparse_linear")


# ---------------------------------------------------------------------------
# Exercise 6: tensor-parallel decode step for serving
# ---------------------------------------------------------------------------
def tp_decode_step(
    cfg: dict,
    chip: dict,
    tp: int,
    batch: int,
    context: int,
    ar_latency: float,
    weight_bytes: int = 2,
    kv_bytes: int = 2,
    act_bytes: int = 2,
) -> dict:
    """Roofline model of one decode step of a dense transformer split over tp chips
    with Megatron tensor parallelism (heads and FFN columns split, weights read once
    per step, every sequence's KV cache read once per step).

    cfg keys:  n_layers, d_model, n_heads, n_kv_heads, head_dim, params.
    chip keys: hbm_bytes (usable HBM per chip), hbm_bw (B/s), flops (FLOP/s),
               link_bw (B/s per direction available to the all-reduce).

    Rules:
      * tp must divide n_heads, and either tp divides n_kv_heads or n_kv_heads
        divides tp; otherwise ValueError.
      * KV heads are sharded while tp <= n_kv_heads; beyond that each chip keeps
        one KV head (KV replicated tp / n_kv_heads times).
      * FLOPs per token: 2 * params + 4 * n_layers * context * n_heads * head_dim
        (QK^T and AV), split evenly over the chips.
      * Two all-reduces per layer (after attention and after the MLP), each of
        batch * d_model * act_bytes bytes, costing
        ar_latency + 2(tp-1)/tp * bytes / link_bw; none when tp == 1.
      * step_time = max(t_mem, t_comp) + t_comm (communication is not overlapped).

    Returns a dict with: weight_bytes_per_chip, kv_bytes_per_token_per_chip,
    kv_bytes_per_chip, fits (weights + KV <= hbm_bytes), max_batch (largest batch
    that fits at this context, 0 if the weights alone do not fit), t_mem, t_comp,
    t_comm, step_time, tokens_per_s, tokens_per_s_per_chip.
    """
    raise NotImplementedError("Exercise 6: tp_decode_step")


# ---------------------------------------------------------------------------
# Exercise 7: simulate ring all-reduce, message by message
# ---------------------------------------------------------------------------
def ring_allreduce_sim(bufs: Sequence[torch.Tensor]) -> tuple[list[torch.Tensor], list[list[tuple]]]:
    """Simulate the bandwidth-optimal ring all-reduce on p in-memory buffers.

    Split every buffer into p chunks with torch.tensor_split (sizes may differ by
    one). Then run 2(p-1) steps: p-1 of reduce-scatter, then p-1 of all-gather.
    In every step each rank r sends exactly one chunk to its right neighbor
    (r + 1) % p, and all sends of a step happen at once (use the values from
    before the step).

    Returns (outputs, log):
        outputs: p new tensors, each the elementwise sum of all inputs, with the
            inputs' shape and dtype. Do not modify the inputs.
        log: one list per step of p messages (src, dst, chunk_index, op), where op
            is "reduce" (dst adds the chunk into its own) or "copy" (dst
            overwrites its chunk). Replaying the log on the inputs must give the
            outputs.
    p == 1 returns a copy and an empty log.
    """
    raise NotImplementedError("Exercise 7: ring_allreduce_sim")


# ---------------------------------------------------------------------------
# Exercise 8: pipeline schedules (GPipe and 1F1B) and their bubble
# ---------------------------------------------------------------------------
def pipeline_schedule(p: int, m: int, kind: str = "1f1b") -> list[list[tuple[str, int]]]:
    """Per-stage op order for m microbatches on p pipeline stages.

    Returns p lists of ("F", j) / ("B", j) ops, each stage running its list in order.
      "gpipe": every forward, then every backward: F0..F(m-1), B0..B(m-1).
      "1f1b":  PipeDream-Flush (Narayanan et al. 2021, section 2.2.1): stage s runs
               w = min(p - s - 1, m) warm-up forwards, then alternates one forward
               and one backward, then drains the remaining backwards.
    Raises ValueError for an unknown kind.
    """
    raise NotImplementedError("Exercise 8: pipeline_schedule")


def simulate_pipeline(
    schedule: list[list[tuple[str, int]]],
    t_f: float | Sequence[float],
    t_b: float | Sequence[float],
) -> dict:
    """Run a per-stage schedule as early as dependencies allow (no communication time).

    Dependencies: F(s, j) needs F(s-1, j) done; B(s, j) needs B(s+1, j) done, and on
    the last stage it needs F(s, j). A stage runs its ops in list order, one at a
    time. t_f and t_b are per-op times, a number or one per stage.

    Returns a dict:
        makespan: end time of the last op.
        bubble: (makespan - ideal) / ideal, ideal = the busiest stage's total op time;
            (p - 1) / m for uniform stages.
        peak_in_flight: per stage, the most microbatches whose forward has run and
            whose backward has not (activations held at once).
        timeline: per stage, a list of (kind, j, start, end).
    Raises ValueError if the schedule deadlocks or a stage's list is not exactly one
    F and one B for each microbatch.
    """
    raise NotImplementedError("Exercise 8: simulate_pipeline")


# ---------------------------------------------------------------------------
# Exercise 9: Megatron tensor-parallel MLP, forward and backward (per rank)
# ---------------------------------------------------------------------------
def shard_mlp(
    A: torch.Tensor, a: torch.Tensor, B: torch.Tensor, rank: int, tp: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """This rank's shard of the MLP Y = GeLU(X A + a) B + b (Shoeybi et al. 2019, section 3).

    A (h, f) is split by columns and B (f, h) by rows, so rank r gets
    A[:, r*f/tp:(r+1)*f/tp], a[same], B[same rows, :]. Raises ValueError if tp does
    not divide f. Returns copies.
    """
    raise NotImplementedError("Exercise 9: shard_mlp")


def tp_mlp_forward(
    x: torch.Tensor, A_i: torch.Tensor, a_i: torch.Tensor, B_i: torch.Tensor,
    b: torch.Tensor, all_reduce: AllReduce,
) -> torch.Tensor:
    """One rank's forward of the tensor-parallel MLP (exact GeLU, F.gelu default).

    x: (..., h), replicated on every rank. all_reduce(t) returns the sum of t over
    the tensor-parallel group. Exactly one all-reduce (the g operator); the output
    bias b is added once, after it. Returns (..., h), identical on every rank.
    Paper: papers/megatron-lm.md
    """
    raise NotImplementedError("Exercise 9: tp_mlp_forward")


def tp_mlp_backward(
    dy: torch.Tensor, x: torch.Tensor, A_i: torch.Tensor, a_i: torch.Tensor,
    B_i: torch.Tensor, all_reduce: AllReduce,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One rank's backward of tp_mlp_forward, by hand (no autograd).

    dy: (..., h), the gradient of the loss with respect to the output, replicated.
    Returns (dx, dA_i, da_i, dB_i, db): dx is the full gradient for x (identical on
    every rank), the others are this rank's parameter gradients (db is the same on
    every rank). Exactly one all-reduce (the backward of f).
    """
    raise NotImplementedError("Exercise 9: tp_mlp_backward")


# ---------------------------------------------------------------------------
# Exercise 10: vocabulary-parallel cross-entropy (per rank)
# ---------------------------------------------------------------------------
def vocab_parallel_cross_entropy(
    local_logits: torch.Tensor, targets: torch.Tensor, vocab_start: int, all_reduce: AllReduce,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-entropy when the vocabulary is split across ranks (Shoeybi et al. 2019,
    section 3: fuse the output GEMM with the loss so only b*s numbers travel).

    Rank r holds the logits of vocabulary ids [vocab_start, vocab_start + V_local).
    all_reduce(t, op) with op "sum" or "max" returns t reduced over the group.

    Args:
        local_logits: (N, V_local), any float dtype. Do not modify it.
        targets: (N,) global vocabulary ids.
    Returns:
        loss: (N,) float32, -log softmax(full logits)[target], same on every rank.
        grad: (N, V_local) float32, d(sum of loss) / d(local_logits) = softmax - onehot,
            restricted to this rank's columns.
    Communicate only O(N) numbers in total: one max, one sum of the target logit,
    one sum of exponentials. Stable for logits of size 1e4.
    """
    raise NotImplementedError("Exercise 10: vocab_parallel_cross_entropy")
