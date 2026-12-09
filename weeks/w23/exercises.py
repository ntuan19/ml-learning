"""Week 23 exercises: inference and serving.

Implement each function, then grade yourself:

    pytest weeks/w23 -q                      # all tests (exercises + debug drills)
    pytest weeks/w23 -k speculative_verify   # one exercise
    python check.py weeks/w23                # the gate

Rules: the standard library, NumPy and PyTorch only; a CPU is enough. Read the
docstring first: it states shapes, dtypes, the source equation and the
constraints. The exercises get harder as the numbers go up. TinyLM (Exercise 9)
and Req (Exercise 10) are given: don't change them.
Lecture notes: weeks/w23/notes.md. Paper guides: papers/pagedattention.md and
papers/speculative-decoding.md.
"""
import heapq  # noqa: F401  (handy for Exercise 6)
import math  # noqa: F401
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Exercise 1: serving metrics, as `vllm bench serve` computes them
# ---------------------------------------------------------------------------
def serving_metrics(
    requests: list[dict],
    duration_s: float,
    percentiles: tuple[float, ...] = (99,),
    goodput: dict[str, float] | None = None,
) -> dict:
    """Latency and throughput metrics for one benchmark run (notes.md §2).

    Args:
        requests: one dict per request with keys
            "success" (bool), "ttft" (s, time to first token), "latency" (s, end to end),
            "itl" (list of s, the gaps between consecutive output tokens) and
            "output_len" (int, number of output tokens).
        duration_s: wall-clock length of the whole run in seconds.
        percentiles: which percentiles to report (np.percentile, linear interpolation).
        goodput: optional SLOs in milliseconds, any of {"ttft", "tpot", "e2el"}.
    Returns:
        A dict with
          "completed", "failed", "total_output_tokens",
          "request_throughput" (completed / s), "output_throughput" (output tokens / s),
          "request_goodput" (requests meeting every SLO / s, or None without SLOs),
        and for each metric m in ("ttft", "tpot", "itl", "e2el"):
          f"mean_{m}_ms", f"median_{m}_ms", f"std_{m}_ms" and f"p{p}_{m}_ms" for each p
          (p printed as an int when it is whole: "p99", "p99.9").
    Definitions (match vllm/benchmarks/serve.py):
        Only successful requests count. TPOT of one request is
        (latency - ttft) / (output_len - 1), defined only when output_len > 1;
        requests with one token are left out of the TPOT statistics but count as
        TPOT = 0 for goodput. ITL statistics pool every gap of every request.
        A request is "good" if every given SLO is >= its metric (inclusive).
        Empty metric lists report 0.
    """
    raise NotImplementedError("Exercise 1: serving_metrics")


# ---------------------------------------------------------------------------
# Exercise 2: the operating point of a continuous-batching server
# ---------------------------------------------------------------------------
def operating_point(rate: float, n_out: int, t0: float, t1: float, max_batch: int) -> dict:
    """Steady state of a decode-only continuous-batching server (notes.md §3).

    Model: each engine step generates one token for every running request and takes
    t(B) = t0 + t1 * B seconds with B requests in the batch (t0: reading the weights
    once per step; t1: the extra cost of each sequence, mostly reading its KV cache).
    Requests arrive at `rate` per second and each generates `n_out` tokens. At most
    `max_batch` run at once; the rest wait in a queue. Ignore prefill and treat B as a
    continuous quantity (a fluid model).

    In steady state, Little's law says B = rate * (time a request spends running)
    = rate * n_out * t(B). Solve that for B.
    Returns:
        dict with
          "batch": B (float), "tpot": t(B) in s, "latency": n_out * t(B) in s,
          "throughput": output tokens per second (rate * n_out),
          "saturated": False, and
          "max_rate": the largest sustainable arrival rate, max_batch / (n_out * t(max_batch)).
        If rate >= max_rate the server is saturated: "saturated" is True, the batch is
        pinned at max_batch, "tpot" is t(max_batch), "throughput" is max_batch / t(max_batch)
        and "latency" is float("inf"), because the queue grows without bound.
    """
    raise NotImplementedError("Exercise 2: operating_point")


# ---------------------------------------------------------------------------
# Exercise 3: speculative decoding by the numbers (Leviathan et al. §3)
# ---------------------------------------------------------------------------
def acceptance_rate(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """beta = sum_x min(p(x), q(x)), the chance one drafted token is accepted.

    Args:
        p: (..., V) target distribution, q: (..., V) draft distribution (rows sum to 1).
    Returns:
        (...) tensor. Leviathan et al. Thm 3.5: beta = 1 - D_LK(p, q), where
        D_LK = sum_x |p(x) - M(x)| with M = (p + q) / 2, i.e. total variation distance.
    Paper: papers/speculative-decoding.md
    """
    raise NotImplementedError("Exercise 3: acceptance_rate")


def expected_tokens(alpha: float, gamma: int) -> float:
    """Expected tokens per target-model call, (1 - alpha^(gamma+1)) / (1 - alpha) (Eq. 1).

    alpha in [0, 1] is the mean acceptance rate and gamma >= 1 the draft length.
    Handle alpha == 1 (every draft accepted: gamma + 1 tokens).
    """
    raise NotImplementedError("Exercise 3: expected_tokens")


def speculative_speedup(alpha: float, gamma: int, c: float) -> float:
    """Expected walltime improvement (Thm 3.8): E[tokens] / (gamma * c + 1).

    c is the cost of one draft call divided by the cost of one target call (Def 3.7).
    """
    raise NotImplementedError("Exercise 3: speculative_speedup")


def operations_factor(alpha: float, gamma: int, c_hat: float) -> float:
    """Expected increase in total arithmetic (Thm 3.11):
    (1 - alpha) (gamma * c_hat + gamma + 1) / (1 - alpha^(gamma+1)).

    c_hat is the draft's arithmetic per token divided by the target's (Def 3.10).
    """
    raise NotImplementedError("Exercise 3: operations_factor")


def optimal_gamma(alpha: float, c: float, max_gamma: int = 64) -> int:
    """The integer gamma in [1, max_gamma] that maximizes speculative_speedup (§3.5).

    Break ties toward the smaller gamma.
    """
    raise NotImplementedError("Exercise 3: optimal_gamma")


# ---------------------------------------------------------------------------
# Exercise 4: group-wise integer weight quantization (W8 / W4)
# ---------------------------------------------------------------------------
def quantize_groupwise(
    w: torch.Tensor, n_bits: int = 4, group_size: int = 128, symmetric: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a weight matrix with one scale (and zero point) per group (notes.md §5).

    Args:
        w: (out_features, in_features) float tensor; in_features % group_size == 0.
           Groups are runs of `group_size` consecutive input columns in one row.
        n_bits: 2..8.
        symmetric: True -> signed grid {-qmax..qmax}, qmax = 2^(b-1) - 1,
                   scale = absmax / qmax, zero = 0, q dtype torch.int8.
                   False -> unsigned grid {0..2^b - 1}, range [lo, hi] with
                   lo = min(group min, 0) and hi = max(group max, 0) so that 0 is
                   always on the grid, scale = (hi - lo) / (2^b - 1),
                   zero = round(-lo / scale), q dtype torch.uint8.
        Round to nearest (torch.round) and clamp to the grid. Guard all-zero groups:
        clamp the range (absmax or hi - lo) to at least 1e-8 before dividing.
    Returns:
        q: (out, in) integer codes, scale: (out, in // group_size) float32,
        zero: (out, in // group_size) int32 (all zeros when symmetric).
    Guarantee to test: |w - dequantize(q)| <= scale / 2 elementwise, and w == 0 maps
    back to exactly 0.
    """
    raise NotImplementedError("Exercise 4: quantize_groupwise")


def dequantize_groupwise(
    q: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, group_size: int
) -> torch.Tensor:
    """Inverse of quantize_groupwise: w_hat = (q - zero) * scale, float32 (out, in)."""
    raise NotImplementedError("Exercise 4: dequantize_groupwise")


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """Pack pairs of 4-bit codes into bytes, low nibble first.

    q: (..., n) torch.uint8 with values 0..15 and n even.
    Returns (..., n // 2) torch.uint8 with byte j = q[2j] | (q[2j + 1] << 4).
    """
    raise NotImplementedError("Exercise 4: pack_int4")


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of pack_int4: (..., m) uint8 -> (..., 2m) uint8 codes."""
    raise NotImplementedError("Exercise 4: unpack_int4")


# ---------------------------------------------------------------------------
# Exercise 5: FP8 E4M3 quantization by hand
# ---------------------------------------------------------------------------
FP8_E4M3_MAX = 448.0


def fp8_e4m3_quantize(
    x: torch.Tensor, scale: float | torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor FP8 (E4M3, the "fn" variant) quantization (notes.md §5).

    Args:
        x: float tensor of any shape.
        scale: if None, use scale = absmax(x) / 448 so the largest |x| lands on 448.
    Returns:
        (y, scale) where y = round_e4m3(x / scale) as a float32 tensor holding values
        on the E4M3 grid, and scale as a 0-dim float32 tensor. Dequantize with y * scale.
    The grid (1 sign, 4 exponent bits with bias 7, 3 mantissa bits, no infinities):
        normals 2^e * (1 + m/8) for e in [-6, 8], m in 0..7, max 448 = 2^8 * 1.75;
        subnormals k * 2^-9 for k in 1..7; and 0.
    Round to nearest, ties to even (torch.round does ties-to-even). Saturate:
    |y| > 448 becomes 448. Don't use torch.float8_e4m3fn: the tests use it as the
    reference. Hint: torch.frexp gives the exponent exactly.
    """
    raise NotImplementedError("Exercise 5: fp8_e4m3_quantize")


# ---------------------------------------------------------------------------
# Exercise 6: a paged KV-cache block manager (PagedAttention §4.2-4.4)
# ---------------------------------------------------------------------------
class PagedBlockManager:
    """Maps each sequence's logical KV blocks to physical blocks in a shared pool.

    The pool has `num_blocks` physical blocks of `block_size` token slots. Slot s of
    the pool lives in block s // block_size at offset s % block_size. Token position
    `pos` of a sequence with block table T is stored at
        slot = T[pos // block_size] * block_size + pos % block_size.
    Rules:
      * Always hand out the lowest-numbered free block (use a heap), so results are
        deterministic.
      * A physical block can be shared by several sequences after `fork`; keep a
        reference count per block and return a block to the free pool only when its
        count reaches 0.
      * Copy-on-write: before a sequence writes into a shared block (ref count > 1),
        give it a fresh block and report (src, dst) so the caller copies the KV.
      * If there are not enough free blocks, raise MemoryError and change nothing.
    Paper: papers/pagedattention.md
    """

    def __init__(self, num_blocks: int, block_size: int):
        """An empty pool: every block is free and no sequence exists yet."""
        raise NotImplementedError("Exercise 6: PagedBlockManager")

    def num_free_blocks(self) -> int:
        """Number of physical blocks not referenced by any sequence."""
        raise NotImplementedError("Exercise 6: PagedBlockManager")

    def allocate(self, seq_id, num_tokens: int) -> None:
        """Create `seq_id` holding a prompt of `num_tokens` tokens:
        ceil(num_tokens / block_size) blocks."""
        raise NotImplementedError("Exercise 6: PagedBlockManager")

    def append_slot(self, seq_id) -> tuple[int, tuple[int, int] | None]:
        """Reserve the slot for one new token at position len(seq).

        Returns (slot, cow): cow is (src_block, dst_block) when copy-on-write moved the
        sequence's last block, else None. A new block is needed when the last block is
        full; copy-on-write is needed when the token lands in a shared block.
        """
        raise NotImplementedError("Exercise 6: PagedBlockManager")

    def fork(self, parent_id, child_id) -> None:
        """Make `child_id` share every block of `parent_id` (parallel sampling, beam search)."""
        raise NotImplementedError("Exercise 6: PagedBlockManager")

    def free(self, seq_id) -> None:
        """Drop `seq_id`; blocks whose reference count reaches 0 become free."""
        raise NotImplementedError("Exercise 6: PagedBlockManager")

    def block_table(self, seq_id) -> list[int]:
        """A copy of the sequence's block table (physical block ids, in logical order)."""
        raise NotImplementedError("Exercise 6: PagedBlockManager")

    def slot_mapping(self, seq_id) -> list[int]:
        """The pool slot of every token position 0..len-1 of the sequence."""
        raise NotImplementedError("Exercise 6: PagedBlockManager")


# ---------------------------------------------------------------------------
# Exercise 7: decode attention over a paged KV cache
# ---------------------------------------------------------------------------
def paged_attention_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """One decode step of attention reading K/V through block tables (PagedAttention Eq. 4).

    Args:
        q: (B, H, D) the new token's query for each sequence.
        k_cache, v_cache: (num_blocks, block_size, H_kv, D) the shared pool.
        block_tables: (B, max_blocks) int64. Row b lists sequence b's physical blocks;
            entries past ceil(context_lens[b] / block_size) are padding (any valid id).
        context_lens: (B,) int64, number of cached tokens per sequence (>= 1).
        scale: softmax scale, default 1 / sqrt(D).
    Returns:
        (B, H, D) attention output. Query head h reads KV head h // (H // H_kv) (GQA).
    Constraints: vectorized, no Python loop over the batch. Slots at or past
    context_lens[b] hold garbage and must get zero weight.
    Paper: papers/pagedattention.md
    """
    raise NotImplementedError("Exercise 7: paged_attention_decode")


# ---------------------------------------------------------------------------
# Exercise 8: speculative sampling verification (Leviathan Alg. 1)
# ---------------------------------------------------------------------------
def speculative_verify(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accept or reject drafted tokens so the output is distributed exactly as the target.

    Args:
        draft_tokens: (B, gamma) int64, x_1..x_gamma sampled from the draft.
        draft_probs: (B, gamma, V), q_i: the distribution x_i was sampled from.
        target_probs: (B, gamma + 1, V), p_i: the target's distribution for position i
            given the prefix and x_1..x_{i-1}; row gamma (0-based) is for the bonus token.
        generator: torch.Generator for every random draw.
    Algorithm (per row): accept x_i with probability min(1, p_i(x_i) / q_i(x_i)), in order.
    At the first rejection i, sample one token from norm(max(0, p_i - q_i)) and stop.
    If all gamma are accepted, sample a bonus token from p_{gamma+1}.
    (If max(0, p_i - q_i) is all zero, rejection was impossible; fall back to p_i so you
    never divide by zero.)
    Returns:
        out_tokens: (B, gamma + 1) int64, the accepted drafts, then the corrected or bonus
            token, then -1 padding.
        num_accepted: (B,) int64 in [0, gamma].
    Constraints: vectorized over B (a loop over gamma is fine).
    Paper: papers/speculative-decoding.md
    """
    raise NotImplementedError("Exercise 8: speculative_verify")


# ---------------------------------------------------------------------------
# Exercise 9: batched greedy generation with a static KV cache
# ---------------------------------------------------------------------------
class TinyLM:
    """A tiny pre-norm decoder used by Exercise 9. It is given: don't change it.

    Learned absolute positions, grouped-query attention, a GELU MLP and float64
    weights (so greedy decoding with and without a cache agree token for token).
    The pieces of forward() are exposed so you can run them with your own cache:
        h = model.embed(tokens, positions)                 # (B, T) ints -> (B, T, d)
        q, k, v = model.qkv(layer, h)                       # (B,T,H,Dh), (B,T,Hkv,Dh) x2
        a = model.attend(q, k_all, v_all, mask)             # mask broadcasts to (B,H,T,S)
        h = model.mix(layer, h, a)                          # attention out + MLP, residuals
        logits = model.logits(h)                            # (B, T, vocab)
    """

    def __init__(self, vocab_size=48, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                 max_len=64, seed=0):
        g = torch.Generator().manual_seed(seed)

        def rnd(*shape, std):
            return torch.randn(*shape, generator=g, dtype=torch.float64) * std

        self.vocab_size, self.n_layers, self.max_len = vocab_size, n_layers, max_len
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        hd, s = self.head_dim, d_model**-0.5
        self.tok, self.pos = rnd(vocab_size, d_model, std=1.0), rnd(max_len, d_model, std=0.5)
        self.layers = [
            {"wq": rnd(d_model, n_heads * hd, std=s), "wk": rnd(d_model, n_kv_heads * hd, std=s),
             "wv": rnd(d_model, n_kv_heads * hd, std=s), "wo": rnd(n_heads * hd, d_model, std=s),
             "w1": rnd(d_model, 4 * d_model, std=s), "w2": rnd(4 * d_model, d_model, std=s / 2)}
            for _ in range(n_layers)
        ]
        self.head = rnd(d_model, vocab_size, std=s)

    @staticmethod
    def _norm(h):
        return torch.nn.functional.layer_norm(h, h.shape[-1:])

    def embed(self, tokens, positions):
        return self.tok[tokens] + self.pos[positions]

    def qkv(self, layer, h):
        B, T, _ = h.shape
        w, x = self.layers[layer], self._norm(h)
        q = (x @ w["wq"]).view(B, T, self.n_heads, self.head_dim)
        k = (x @ w["wk"]).view(B, T, self.n_kv_heads, self.head_dim)
        v = (x @ w["wv"]).view(B, T, self.n_kv_heads, self.head_dim)
        return q, k, v

    def attend(self, q, k, v, mask):
        """q (B,T,H,Dh), k/v (B,S,Hkv,Dh), mask bool broadcastable to (B,H,T,S), True = attend."""
        rep = self.n_heads // self.n_kv_heads
        k, v = k.repeat_interleave(rep, dim=2), v.repeat_interleave(rep, dim=2)
        s = torch.einsum("bthd,bshd->bhts", q, k) / self.head_dim**0.5
        s = s.masked_fill(~mask, float("-inf"))
        return torch.einsum("bhts,bshd->bthd", torch.softmax(s, dim=-1), v)

    def mix(self, layer, h, a):
        w = self.layers[layer]
        h = h + a.flatten(-2) @ w["wo"]
        return h + torch.nn.functional.gelu(self._norm(h) @ w["w1"]) @ w["w2"]

    def logits(self, h):
        return self._norm(h) @ self.head

    def forward(self, tokens):
        """Full causal forward pass with no cache (the reference). tokens: (B, T)."""
        B, T = tokens.shape
        h = self.embed(tokens, torch.arange(T).expand(B, T))
        causal = torch.ones(T, T, dtype=torch.bool).tril()
        for layer in range(self.n_layers):
            q, k, v = self.qkv(layer, h)
            h = self.mix(layer, h, self.attend(q, k, v, causal))
        return self.logits(h)


def generate_batched(
    model: TinyLM, prompts: list[list[int]], max_new_tokens: int, eos_id: int | None = None
) -> list[list[int]]:
    """Greedy decoding for a batch of prompts of different lengths, with a KV cache.

    Args:
        model: a TinyLM.
        prompts: B non-empty lists of token ids (lengths may differ).
        max_new_tokens: generate up to this many tokens per prompt.
        eos_id: if given, a sequence stops right after it emits eos_id (eos included);
            the others keep going.
    Returns:
        B lists of generated token ids (prompt not included).
    Requirements:
      * Preallocate K and V caches of shape (n_layers, B, max_len_needed, H_kv, Dh).
      * Prefill: one batched pass over the right-padded prompts. Sequence b keeps its own
        positions 0..len_b-1 (no left padding), and keys past len_b are masked.
      * Decode: one batched pass per step with T = 1. Sequence b writes its new K/V at its
        own position cur_len[b] and attends to keys 0..cur_len[b].
      * Output must equal greedy decoding with model.forward on each prompt alone.
    Notes: notes.md §4.
    """
    raise NotImplementedError("Exercise 9: generate_batched")


# ---------------------------------------------------------------------------
# Exercise 10: a continuous-batching scheduler (vLLM v1 style)
# ---------------------------------------------------------------------------
@dataclass
class Req:
    """Bookkeeping for one request. Given: the scheduler updates these fields."""

    req_id: str
    prompt_len: int
    max_new_tokens: int
    num_computed: int = 0  # tokens whose KV is in the cache
    num_output: int = 0  # tokens generated so far
    num_blocks: int = 0  # KV blocks held

    @property
    def num_tokens(self) -> int:
        """Prompt plus generated tokens: everything that needs KV eventually."""
        return self.prompt_len + self.num_output


class ContinuousBatcher:
    """Iteration-level scheduling with chunked prefill and preemption by recompute (notes.md §3).

    State: `requests` (req_id -> Req), `waiting` (deque of ids, FCFS), `running` (list
    of ids in priority order: earlier = higher), `finished` (ids in finishing order),
    `preempted` (ids preempted during the last step), `num_free_blocks`.

    step() schedules one engine iteration and then simulates running it:
      1. Running requests first, in order. Each gets n = min(num_tokens - num_computed,
         remaining budget) tokens. It needs ceil((num_computed + n) / block_size) blocks
         in total. While there aren't enough free blocks, preempt the *last* running
         request: free its blocks, set num_computed = 0 (its prompt and outputs will be
         recomputed), and put it at the *front* of `waiting`. If the request preempts
         itself, stop scheduling running requests.
      2. Only if nothing was preempted this step: admit waiting requests in FCFS order
         while budget > 0 and len(running) < max_num_seqs. A request that doesn't fit in
         the free blocks blocks everyone behind it (no skipping). Chunked prefill:
         n = min(num_tokens - num_computed, remaining budget).
      3. Simulate the step: num_computed += n for every scheduled request; a request
         whose num_computed reaches num_tokens emits one token (num_output += 1). A
         request with num_output == max_new_tokens finishes: free its blocks, remove it
         from `running`, append it to `finished`.
    Returns {req_id: n} in scheduling order (running first, then admitted).
    Assume every request fits in the pool on its own.
    """

    def __init__(self, num_blocks: int, block_size: int, max_num_batched_tokens: int,
                 max_num_seqs: int):
        self.block_size = block_size
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_num_seqs = max_num_seqs
        self.num_free_blocks = num_blocks
        self.requests: dict[str, Req] = {}
        self.waiting: deque[str] = deque()
        self.running: list[str] = []
        self.finished: list[str] = []
        self.preempted: list[str] = []

    def add_request(self, req_id: str, prompt_len: int, max_new_tokens: int) -> None:
        """Queue a new request at the back of `waiting`."""
        self.requests[req_id] = Req(req_id, prompt_len, max_new_tokens)
        self.waiting.append(req_id)

    def step(self) -> dict[str, int]:
        """Schedule and simulate one iteration; return {req_id: tokens scheduled}."""
        raise NotImplementedError("Exercise 10: ContinuousBatcher.step")
