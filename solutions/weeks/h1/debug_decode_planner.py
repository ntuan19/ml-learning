"""Debug drill D2: an LLM decode capacity planner. (FIXED VERSION)

Setting: the planner applies the decode roofline (notes.md §5) to one model on
one chip. For a given context length it finds the largest batch that fits in
HBM and still meets a per-token latency target (the SLO), then works out how
many chips a target load needs.

Symptom: for Llama-3-8B on an H100 at 2,048 tokens of context, the planner says
that aggregate decode throughput hardly depends on the batch size (batch 64
gives about the same total tokens per second as batch 1), so it picks a batch
of about 10 and asks for roughly 40 times more chips than the roofline in
drills.md suggests. Nothing crashes. Find the one silent bug and fix it.
Run `python weeks/h1/debug_decode_planner.py` to see it.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    n_params: float
    layers: int
    kv_heads: int
    head_dim: int
    weight_bytes: float = 2.0    # bf16 weights
    kv_elem_bytes: float = 2.0   # bf16 KV cache


@dataclass(frozen=True)
class Chip:
    name: str
    peak_flops: float            # dense bf16 FLOP/s
    bandwidth: float             # HBM bytes/s
    hbm_bytes: float


LLAMA3_8B = Model(n_params=8.03e9, layers=32, kv_heads=8, head_dim=128)
H100 = Chip("H100 SXM", peak_flops=989e12, bandwidth=3.35e12, hbm_bytes=80e9)


def kv_bytes_per_token(m: Model) -> float:
    return 2 * m.layers * m.kv_heads * m.head_dim * m.kv_elem_bytes


def step_time(m: Model, chip: Chip, batch: int, context: int) -> float:
    """Seconds for one decode step in which each of `batch` sequences emits one token."""
    weight_bytes = m.n_params * m.weight_bytes
    kv_bytes = batch * context * kv_bytes_per_token(m)
    bytes_moved = weight_bytes + kv_bytes   # FIX: the weights are read once per step and shared by the batch
    flops = 2 * m.n_params * batch
    return max(flops / chip.peak_flops, bytes_moved / chip.bandwidth)


def max_batch_by_memory(m: Model, chip: Chip, context: int) -> int:
    free = chip.hbm_bytes - m.n_params * m.weight_bytes
    return int(free // (context * kv_bytes_per_token(m)))


def plan(m: Model, chip: Chip, context: int, slo_s_per_token: float, target_tokens_per_s: float) -> dict:
    best = 0
    for b in range(1, max_batch_by_memory(m, chip, context) + 1):
        if step_time(m, chip, b, context) <= slo_s_per_token:
            best = b
    if best == 0:
        raise ValueError("no batch meets the latency target")
    per_chip = best / step_time(m, chip, best, context)
    return {"batch": best, "tokens_per_s_per_chip": per_chip, "chips": math.ceil(target_tokens_per_s / per_chip)}


if __name__ == "__main__":
    for b in (1, 8, 64):
        t = step_time(LLAMA3_8B, H100, b, 2048)
        print(f"batch {b:3d}: step {t * 1e3:7.2f} ms, aggregate {b / t:8.0f} tokens/s")
    print(plan(LLAMA3_8B, H100, context=2048, slo_s_per_token=0.050, target_tokens_per_s=100_000))
