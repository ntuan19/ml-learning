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
    if p < 1:
        raise ValueError("p must be >= 1")
    if algo not in ("ring", "rhd", "doubling"):
        raise ValueError(f"unknown algo {algo!r}")
    if p == 1:
        return 0.0
    bw_term = 2 * (p - 1) / p * nbytes * beta  # bandwidth-optimal: each byte leaves each rank ~twice
    if algo == "ring":
        return 2 * (p - 1) * alpha + bw_term
    if p & (p - 1):
        raise ValueError(f"{algo} needs p to be a power of two, got {p}")
    lg = math.log2(p)
    if algo == "rhd":
        return 2 * lg * alpha + bw_term
    return lg * (alpha + nbytes * beta)  # doubling: log p steps, full buffer each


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
    g = gpus_per_node
    a1, b1 = intra
    a2, b2 = inter
    stage = (g - 1) * a1 + (g - 1) / g * nbytes * b1 if g > 1 else 0.0  # RS (and AG) in the node
    return 2 * stage + allreduce_time(nbytes / g, nodes, a2, b2, "ring")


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
    buckets: list[list[int]] = []
    cur: list[int] = []
    cur_bytes, cur_dtype = 0, None
    for i, size in enumerate(sizes):
        dt = None if dtypes is None else dtypes[i]
        if cur and (cur_bytes + size > buffer_bytes or dt != cur_dtype):
            buckets.append(cur)
            cur, cur_bytes = [], 0
        if not cur:
            cur_dtype = dt
        cur.append(i)
        cur_bytes += size
    if cur:
        buckets.append(cur)
    return buckets


def fused_allreduce_time(
    sizes: Sequence[int], buffer_bytes: int, p: int, alpha: float, beta: float
) -> float:
    """Total ring all-reduce time when the tensors are fused into buckets:
    one ring all-reduce (Exercise 1) per bucket, buckets one after another."""
    return sum(
        allreduce_time(sum(sizes[i] for i in b), p, alpha, beta, "ring")
        for b in fusion_buckets(sizes, buffer_bytes)
    )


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
    sbh = s * b * h
    if recompute == "full":
        return 2.0 * sbh
    if recompute == "none":
        attn = 5 * a * s / (h * t)  # softmax output + dropout mask, split over heads
        return sbh * (34 / t + attn) if sp else sbh * (10 + 24 / t + attn)
    if recompute == "selective":
        return sbh * 34 / t if sp else sbh * (10 + 24 / t)
    raise ValueError(f"unknown recompute {recompute!r}")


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
    log_ps = F.log_softmax(student_logits / T, dim=-1)        # stable: log-sum-exp inside
    log_pt = F.log_softmax(teacher_logits.detach() / T, dim=-1)
    kl = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1).mean()  # KL(teacher || student)
    ce = F.cross_entropy(student_logits, labels)                # hard labels at T = 1
    return alpha * T * T * kl + (1 - alpha) * ce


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
    if W.shape[-1] % m:
        raise ValueError(f"last dim {W.shape[-1]} is not a multiple of m={m}")
    s = W.abs() if scores is None else scores
    groups = s.reshape(*W.shape[:-1], W.shape[-1] // m, m)
    keep = groups.topk(n, dim=-1).indices
    mask = torch.zeros_like(groups, dtype=torch.bool).scatter_(-1, keep, True)
    return mask.reshape(W.shape)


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
    rows, cols = W.shape
    if cols % m:
        raise ValueError(f"cols {cols} is not a multiple of m={m}")
    groups = W.reshape(rows, cols // m, m)
    idx = groups.abs().topk(n, dim=-1).indices.sort(dim=-1).values  # ascending positions
    vals = groups.gather(-1, idx)
    k = cols // m * n
    return vals.reshape(rows, k), idx.reshape(rows, k).to(torch.int8)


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
    k = values.shape[1]
    cols = (torch.arange(k, device=values.device) // n) * m + indices.long()  # (out, k)
    gathered = x[:, cols]                     # (batch, out, k): only the inputs each row needs
    return (gathered * values).sum(dim=-1)    # n/m of the dense multiply-adds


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
    L, d = cfg["n_layers"], cfg["d_model"]
    nh, nkv, hd, P = cfg["n_heads"], cfg["n_kv_heads"], cfg["head_dim"], cfg["params"]
    if tp < 1 or nh % tp or not (nkv % tp == 0 or tp % nkv == 0):
        raise ValueError(f"tp={tp} does not split {nh} heads / {nkv} KV heads evenly")
    kv_heads_chip = max(nkv // tp, 1)                      # replicated beyond n_kv_heads
    w = P * weight_bytes / tp
    kv_tok = 2 * L * kv_heads_chip * hd * kv_bytes         # K and V, every layer
    kv = kv_tok * batch * context
    hbm = chip["hbm_bytes"]
    max_batch = int((hbm - w) // (kv_tok * context)) if w < hbm else 0
    t_mem = (w + kv) / chip["hbm_bw"]
    flops = batch * (2 * P + 4 * L * context * nh * hd) / tp
    t_comp = flops / chip["flops"]
    if tp == 1:
        t_comm = 0.0
    else:
        msg = batch * d * act_bytes
        t_comm = 2 * L * (ar_latency + 2 * (tp - 1) / tp * msg / chip["link_bw"])
    step = max(t_mem, t_comp) + t_comm
    return {
        "weight_bytes_per_chip": w,
        "kv_bytes_per_token_per_chip": kv_tok,
        "kv_bytes_per_chip": kv,
        "fits": w + kv <= hbm,
        "max_batch": max_batch,
        "t_mem": t_mem,
        "t_comp": t_comp,
        "t_comm": t_comm,
        "step_time": step,
        "tokens_per_s": batch / step,
        "tokens_per_s_per_chip": batch / step / tp,
    }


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
    p = len(bufs)
    data = [b.detach().clone().reshape(-1) for b in bufs]
    chunks = [list(torch.tensor_split(d, p)) for d in data]  # views into data
    log: list[list[tuple]] = []
    for s in range(p - 1):  # reduce-scatter: after p-1 steps rank r owns chunk (r+1) % p
        msgs = [(r, (r + 1) % p, (r - s) % p, "reduce") for r in range(p)]
        payload = [chunks[src][c].clone() for src, _, c, _ in msgs]  # simultaneous sends
        for (_, dst, c, _), x in zip(msgs, payload):
            chunks[dst][c] += x
        log.append(msgs)
    for s in range(p - 1):  # all-gather: pass the finished chunks around once
        msgs = [(r, (r + 1) % p, (r + 1 - s) % p, "copy") for r in range(p)]
        payload = [chunks[src][c].clone() for src, _, c, _ in msgs]
        for (_, dst, c, _), x in zip(msgs, payload):
            chunks[dst][c].copy_(x)
        log.append(msgs)
    return [d.reshape(b.shape) for d, b in zip(data, bufs)], log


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
    if kind == "gpipe":
        return [[("F", j) for j in range(m)] + [("B", j) for j in range(m)] for _ in range(p)]
    if kind != "1f1b":
        raise ValueError(f"unknown kind {kind!r}")
    sched = []
    for s in range(p):
        w = min(p - s - 1, m)
        ops = [("F", j) for j in range(w)]
        for i in range(m - w):          # steady state: one forward, one backward
            ops += [("F", w + i), ("B", i)]
        ops += [("B", j) for j in range(m - w, m)]  # cool-down
        sched.append(ops)
    return sched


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
    p = len(schedule)
    tf = [float(t_f)] * p if isinstance(t_f, (int, float)) else [float(x) for x in t_f]
    tb = [float(t_b)] * p if isinstance(t_b, (int, float)) else [float(x) for x in t_b]
    m = len(schedule[0]) // 2
    want = sorted([("F", j) for j in range(m)] + [("B", j) for j in range(m)])
    if any(sorted(ops) != want for ops in schedule):
        raise ValueError("every stage needs exactly one F and one B per microbatch")
    done: dict[tuple[str, int, int], float] = {}
    pos, free = [0] * p, [0.0] * p
    timeline: list[list[tuple]] = [[] for _ in range(p)]
    remaining = p * 2 * m
    while remaining:
        progressed = False
        for s in range(p):
            if pos[s] == len(schedule[s]):
                continue
            kind, j = schedule[s][pos[s]]
            if kind == "F":
                dep = ("F", s - 1, j) if s > 0 else None
            else:
                dep = ("B", s + 1, j) if s < p - 1 else ("F", s, j)
            if dep is not None and dep not in done:
                continue
            start = max(free[s], done[dep] if dep else 0.0)
            end = start + (tf[s] if kind == "F" else tb[s])
            done[(kind, s, j)] = end
            free[s] = end
            timeline[s].append((kind, j, start, end))
            pos[s] += 1
            remaining -= 1
            progressed = True
        if not progressed:
            raise ValueError("schedule deadlocks")
    makespan = max(free)
    ideal = max(m * (tf[s] + tb[s]) for s in range(p))
    peak = []
    for s in range(p):
        live = best = 0
        for kind, *_ in timeline[s]:
            live += 1 if kind == "F" else -1
            best = max(best, live)
        peak.append(best)
    return {"makespan": makespan, "bubble": (makespan - ideal) / ideal,
            "peak_in_flight": peak, "timeline": timeline}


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
    f = A.shape[1]
    if f % tp:
        raise ValueError(f"tp={tp} does not divide the FFN width {f}")
    k = f // tp
    sl = slice(rank * k, (rank + 1) * k)
    return A[:, sl].clone(), a[sl].clone(), B[sl, :].clone()


def _gelu_grad(z: torch.Tensor) -> torch.Tensor:
    """d/dz of exact GeLU, z * Phi(z): Phi(z) + z * phi(z)."""
    cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    pdf = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return cdf + z * pdf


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
    z = x @ A_i + a_i              # f is the identity in forward: x is already everywhere
    y_partial = F.gelu(z) @ B_i    # GeLU is elementwise, so it needs no communication
    return all_reduce(y_partial) + b  # g: sum the partial products, then the bias once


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
    h = x.shape[-1]
    x2, dy2 = x.reshape(-1, h), dy.reshape(-1, dy.shape[-1])
    z = x2 @ A_i + a_i                 # recompute the local pre-activation
    gz = F.gelu(z)
    dB_i = gz.T @ dy2                  # g's backward is the identity: dy is already everywhere
    db = dy2.sum(0)
    dz = (dy2 @ B_i.T) * _gelu_grad(z)
    dA_i = x2.T @ dz
    da_i = dz.sum(0)
    dx = all_reduce(dz @ A_i.T)        # f's backward: sum each rank's share of dx
    return dx.reshape(x.shape), dA_i, da_i, dB_i, db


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
    x = local_logits.float()
    gmax = all_reduce(x.max(dim=-1).values, "max")          # 1: global max per token
    x = x - gmax[:, None]                                   # new tensor: input untouched
    v_local = x.shape[-1]
    local_t = targets - vocab_start
    mine = (local_t >= 0) & (local_t < v_local)             # is this token's target here?
    idx = local_t.clamp(0, v_local - 1)
    tgt = torch.where(mine, x.gather(1, idx[:, None]).squeeze(1), torch.zeros_like(gmax))
    tgt = all_reduce(tgt, "sum")                            # 2: the target logit
    e = x.exp()
    sum_e = all_reduce(e.sum(dim=-1), "sum")                # 3: the partition function
    loss = torch.log(sum_e) - tgt
    grad = e / sum_e[:, None]                               # softmax, local columns only
    rows = torch.nonzero(mine).squeeze(1)
    grad[rows, idx[rows]] -= 1.0
    return loss, grad
