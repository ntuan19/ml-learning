"""Week 13 exercises: SFT, LoRA, chat data. REFERENCE SOLUTIONS.

Implement each function, then grade yourself:

    pytest weeks/w13 -q                 # all tests (exercises + debug drills)
    pytest weeks/w13 -k tokenize_chat   # one exercise
    python check.py weeks/w13           # the gate

Rules: stdlib, NumPy, SciPy and PyTorch only (no transformers, no peft). Read the
docstring first: it states shapes, dtypes, the source equation and the
constraints. The exercises get harder as the numbers go up.
Lecture notes: weeks/w13/notes.md. Paper guides: papers/lora.md, papers/tulu3.md.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm

IGNORE_INDEX = -100
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
ROLES = ("system", "user", "assistant")


# ---------------------------------------------------------------------------
# Exercise 1: render a conversation with the ChatML template
# ---------------------------------------------------------------------------
def render_chatml(messages: list[dict], add_generation_prompt: bool = False) -> str:
    """Render messages in ChatML, the template Qwen and many others use.

    Each message becomes  "<|im_start|>{role}\\n{content}<|im_end|>\\n".
    With add_generation_prompt=True, append "<|im_start|>assistant\\n" so the model
    writes the next assistant turn. No default system prompt is added.

    Args:
        messages: list of {"role": str, "content": str}, at least one.
    Returns:
        The rendered string.
    Raises:
        ValueError if a role is not system/user/assistant; if a system message
        appears anywhere but first; if the other turns don't alternate
        user, assistant, user, ... starting with user; or if any content
        contains "<|im_start|>" or "<|im_end|>" (a user could inject a fake turn).
    Notes: notes.md §2 (chat templates). RLHF Book ch. 4.
    """
    if not messages:
        raise ValueError("need at least one message")
    body = messages[1:] if messages[0]["role"] == "system" else messages
    for k, m in enumerate(body):
        if m["role"] not in ROLES:
            raise ValueError(f"unknown role {m['role']!r}")
        expected = "user" if k % 2 == 0 else "assistant"  # also rejects a second system turn
        if m["role"] != expected:
            raise ValueError(f"turn {k} should be {expected}, got {m['role']}")
    out = []
    for m in messages:
        if IM_START in m["content"] or IM_END in m["content"]:
            raise ValueError("special tokens inside content")  # template injection
        out.append(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n")
    if add_generation_prompt:
        out.append(f"{IM_START}assistant\n")
    return "".join(out)


# ---------------------------------------------------------------------------
# Exercise 2: count what LoRA trains and what 4-bit storage costs
# ---------------------------------------------------------------------------
def lora_param_count(cfg: dict, r: int, targets: list[str]) -> int:
    """Number of trainable LoRA parameters in a decoder-only transformer.

    A LoRA adapter on a d_in -> d_out linear layer adds A (r, d_in) and B (d_out, r),
    so r * (d_in + d_out) parameters (LoRA eq. 3).

    Args:
        cfg: {"hidden_size", "intermediate_size", "num_hidden_layers",
              "num_attention_heads", "num_key_value_heads"} and optionally
              "head_dim" (default hidden_size // num_attention_heads).
        r: LoRA rank.
        targets: subset of q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj,
            down_proj. q/o use num_attention_heads * head_dim; k/v use
            num_key_value_heads * head_dim (grouped-query attention).
    Returns:
        Total trainable parameters over all layers (int).
    Raises:
        ValueError for an unknown target name.
    Paper: papers/lora.md (Table 4 counts for GPT-3 are a test).
    """
    h, ff = cfg["hidden_size"], cfg["intermediate_size"]
    hd = cfg.get("head_dim", h // cfg["num_attention_heads"])
    q_dim = cfg["num_attention_heads"] * hd
    kv_dim = cfg["num_key_value_heads"] * hd
    shapes = {  # name -> (d_in, d_out)
        "q_proj": (h, q_dim), "k_proj": (h, kv_dim), "v_proj": (h, kv_dim), "o_proj": (q_dim, h),
        "gate_proj": (h, ff), "up_proj": (h, ff), "down_proj": (ff, h),
    }
    per_layer = 0
    for t in targets:
        if t not in shapes:
            raise ValueError(f"unknown target {t!r}")
        d_in, d_out = shapes[t]
        per_layer += r * (d_in + d_out)
    return per_layer * cfg["num_hidden_layers"]


def quant_bits_per_param(
    bits: int = 4, block_size: int = 64, double_quant: bool = False, block_size2: int = 256
) -> float:
    """Average storage bits per weight for blockwise absmax quantization (QLoRA §3).

    Every block of `block_size` weights stores one fp32 absmax constant. With
    double quantization those constants are themselves quantized to 8 bits in
    blocks of `block_size2`, each block keeping one fp32 constant.

    Returns:
        bits + overhead. QLoRA: 4 + 32/64 = 4.5 without double quantization and
        4 + 8/64 + 32/(64*256) = 4.127 with it.
    """
    if not double_quant:
        return bits + 32 / block_size
    return bits + 8 / block_size + 32 / (block_size * block_size2)


# ---------------------------------------------------------------------------
# Exercise 3: tokenize a conversation with assistant-only labels
# ---------------------------------------------------------------------------
def tokenize_chat(
    messages: list[dict],
    encode: Callable[[str], list[int]],
    special_ids: dict[str, int],
    train_on: str = "all",
) -> tuple[list[int], list[int]]:
    """Token ids and SFT labels for one ChatML conversation.

    Build the ids segment by segment, in this order for every message:
        [id of <|im_start|>] + encode(role + "\\n") + encode(content)
        + [id of <|im_end|>] + encode("\\n")
    so that decoding the ids gives render_chatml(messages) exactly.

    Labels equal the ids on the tokens the model must learn to produce and
    IGNORE_INDEX (-100) everywhere else. Trained: the content tokens of an
    assistant turn AND the <|im_end|> that closes it (otherwise the model never
    learns to stop). Not trained: system and user turns, every header
    (<|im_start|> + role + newline) and the newline after <|im_end|>.

    Args:
        messages: as in Exercise 1 (you may assume they are valid).
        encode: maps plain text (never containing special tokens) to token ids.
        special_ids: {"<|im_start|>": int, "<|im_end|>": int}.
        train_on: "all" trains every assistant turn; "last" only the final one
            (RLHF Book ch. 4 discusses both for multi-turn data).
    Returns:
        (ids, labels): two lists of ints of the same length. Labels are NOT
        shifted: the loss does the shift (Exercise 4).
    Raises:
        ValueError if no token would be trained, or train_on is unknown.
    Notes: notes.md §3 (loss masking).
    """
    if train_on not in ("all", "last"):
        raise ValueError(f"train_on must be 'all' or 'last', got {train_on!r}")
    last_asst = max((k for k, m in enumerate(messages) if m["role"] == "assistant"), default=-1)
    start, end = special_ids[IM_START], special_ids[IM_END]
    ids: list[int] = []
    labels: list[int] = []

    def add(tokens: list[int], train: bool) -> None:
        ids.extend(tokens)
        labels.extend(tokens if train else [IGNORE_INDEX] * len(tokens))

    for k, m in enumerate(messages):
        train = m["role"] == "assistant" and (train_on == "all" or k == last_asst)
        add([start] + encode(m["role"] + "\n"), False)  # the header is given, never learned
        add(encode(m["content"]) + [end], train)  # content + the stop token
        add(encode("\n"), False)
    if all(l == IGNORE_INDEX for l in labels):
        raise ValueError("no assistant tokens to train on")  # TRL raises here too
    return ids, labels


# ---------------------------------------------------------------------------
# Exercise 4: the SFT loss (shifted, masked, float32)
# ---------------------------------------------------------------------------
def sft_loss(logits: torch.Tensor, labels: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """Next-token cross-entropy on the trained tokens only.

    The logit at position t predicts the token at t + 1, so compare
    logits[:, :-1] with labels[:, 1:]. Positions whose label is -100 are ignored.

    Args:
        logits: (batch, seq, vocab), any float dtype (often bf16).
        labels: (batch, seq) int64, aligned with input_ids (unshifted), -100 = ignore.
        reduction: "mean" = sum over trained tokens / number of trained tokens;
            "sum" = the plain sum (for gradient accumulation, Tülu 3 §4.3.2).
    Returns:
        0-dim float32 tensor. Compute the log-softmax in float32. If no token is
        trained, return a zero that still has a grad_fn when logits require grad
        (so loss.backward() works on an all-masked batch).
    Notes: notes.md §3. Reference: torch.nn.functional.cross_entropy.
    """
    if reduction not in ("mean", "sum"):
        raise ValueError(reduction)
    shift_logits = logits[:, :-1].float()  # position t predicts token t + 1
    shift_labels = labels[:, 1:]
    mask = shift_labels != IGNORE_INDEX
    if not mask.any():
        return logits.float().sum() * 0.0  # keeps the graph alive
    total = F.cross_entropy(shift_logits[mask], shift_labels[mask], reduction="sum")
    return total if reduction == "sum" else total / mask.sum()


# ---------------------------------------------------------------------------
# Exercise 5: a LoRA linear layer
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """Wrap a frozen nn.Linear with a low-rank update (LoRA eq. 3).

        h = W0 x + b0 + scaling * B A dropout(x),   scaling = alpha / r
        (rsLoRA: scaling = alpha / sqrt(r))

    Attributes you must create:
        base: the wrapped nn.Linear, with every parameter frozen (requires_grad False).
        lora_A: nn.Parameter (r, in_features), Kaiming-uniform init like
            nn.Linear's default (nn.init.kaiming_uniform_(A, a=math.sqrt(5))).
        lora_B: nn.Parameter (out_features, r), initialized to zero, so the layer
            equals the base layer at step 0.
        scaling: float.
        dropout: nn.Dropout(p) applied only to the input of the LoRA branch.
    Both LoRA parameters use the base weight's dtype and device.

    Methods:
        forward(x): x (..., in_features) -> (..., out_features).
        delta_weight(): scaling * B @ A, shape (out, in).
        merged(): a NEW nn.Linear with weight W0 + delta_weight() and the base bias.
            It gives the same outputs as this module in eval mode, with no extra
            inference cost. Do not modify self.
    Paper: papers/lora.md (eq. 3, §4.1, §4.2).
    """

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0, use_rslora: bool = False):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        w = base.weight
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=w.dtype, device=w.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=w.dtype, device=w.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # A random, B zero: delta W = 0 at init
        self.scaling = alpha / math.sqrt(r) if use_rslora else alpha / r
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Never form B @ A here: two thin matmuls cost r * (in + out) per token.
        return self.base(x) + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    def merged(self) -> nn.Linear:
        out = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None,
                        dtype=self.base.weight.dtype, device=self.base.weight.device)
        with torch.no_grad():
            out.weight.copy_(self.base.weight + self.delta_weight())
            if self.base.bias is not None:
                out.bias.copy_(self.base.bias)
        return out


# ---------------------------------------------------------------------------
# Exercise 6: n-gram decontamination (Tülu 3 §3.2)
# ---------------------------------------------------------------------------
def ngram_overlap(
    train: list[list[int]], test: list[list[int]], n: int = 8, threshold: float = 0.5
) -> tuple[list[int], np.ndarray]:
    """Find training prompts that overlap evaluation prompts.

    Tülu 3 §3.2: a test token is matched by train instance i if some n-gram of the
    test instance that contains that token also occurs in train instance i. The
    pair overlaps if MORE than `threshold` of the test tokens are matched by the
    SAME train instance (matches from different train instances don't add up).

    Args:
        train, test: lists of token-id lists (or word lists). A test instance with
            fewer than n tokens has no n-grams and coverage 0.
        n: n-gram length (Tülu 3 uses 8).
        threshold: strict lower bound on the matched fraction.
    Returns:
        (flagged, coverage):
        flagged: sorted list of train indices that overlap at least one test instance.
        coverage: float64 array (len(test),), for each test instance the largest
            matched fraction over all train instances.
    Constraints: index the train n-grams in a dict once; don't compare every
        pair of instances token by token.
    Paper: papers/tulu3.md (§3.2).
    """
    index: dict[tuple, set[int]] = {}
    for i, toks in enumerate(train):
        for p in range(len(toks) - n + 1):
            index.setdefault(tuple(toks[p:p + n]), set()).add(i)
    flagged: set[int] = set()
    coverage = np.zeros(len(test), dtype=np.float64)
    for j, toks in enumerate(test):
        if len(toks) < n:
            continue
        covered: dict[int, np.ndarray] = {}  # train id -> which test tokens it matches
        for p in range(len(toks) - n + 1):
            for i in index.get(tuple(toks[p:p + n]), ()):
                mask = covered.setdefault(i, np.zeros(len(toks), dtype=bool))
                mask[p:p + n] = True  # every token inside a shared n-gram is matched
        for i, mask in covered.items():
            frac = mask.mean()  # counted per train instance, never as a union
            coverage[j] = max(coverage[j], frac)
            if frac > threshold:
                flagged.add(i)
    return sorted(flagged), coverage


# ---------------------------------------------------------------------------
# Exercise 7: NF4 quantization (QLoRA §3, eq. 4, App. E)
# ---------------------------------------------------------------------------
NF4_OFFSET = 0.5 * (1 / 30 + 1 / 32)  # QLoRA App. E: offset = 1 - 0.9677083


def nf4_codebook() -> torch.Tensor:
    """The 16 NormalFloat4 values, sorted, as float32 in [-1, 1].

    Build them from normal quantiles (QLoRA eq. 4 and App. E): 8 positive
    quantiles of N(0, 1) taken at torch.linspace(1 - offset, 0.5, 9)[:-1], 7
    negative ones at -ppf(torch.linspace(1 - offset, 0.5, 8)[:-1]), plus an exact
    zero; then divide by the largest value. offset = (1/30 + 1/32) / 2. Use
    scipy.stats.norm.ppf. The result matches the table in QLoRA App. E.
    """
    hi = 1 - NF4_OFFSET
    pos = norm.ppf(torch.linspace(hi, 0.5, 9)[:-1].numpy())  # 8 values > 0
    neg = -norm.ppf(torch.linspace(hi, 0.5, 8)[:-1].numpy())  # 7 values < 0
    v = torch.tensor(np.concatenate([neg, [0.0], pos]), dtype=torch.float32).sort().values
    return v / v.max()


def quantize_nf4(w: torch.Tensor, block_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Blockwise absmax NF4 quantization (QLoRA eqs. 1 and 4).

    Flatten w, split it into blocks of `block_size`, divide each block by its
    largest absolute value (absmax) and store, for every weight, the index of
    the NEAREST codebook value.

    Args:
        w: any shape, float; w.numel() must be a multiple of block_size.
    Returns:
        (codes, absmax): codes uint8 (w.numel(),) with values in 0..15;
        absmax float32 (w.numel() // block_size,). An all-zero block has
        absmax 0, codes that point at the codebook's exact zero (index 7) and
        decodes to zeros (no NaN).
    Raises:
        ValueError if w.numel() is not a multiple of block_size.
    """
    if w.numel() % block_size:
        raise ValueError("numel must be a multiple of block_size")
    blocks = w.detach().float().reshape(-1, block_size)
    absmax = blocks.abs().amax(dim=1)
    normed = blocks / torch.where(absmax > 0, absmax, torch.ones_like(absmax))[:, None]
    cb = nf4_codebook()
    codes = (normed[..., None] - cb).abs().argmin(dim=-1)  # nearest value, not floor
    return codes.reshape(-1).to(torch.uint8), absmax


def dequantize_nf4(codes: torch.Tensor, absmax: torch.Tensor, shape: tuple, block_size: int = 64) -> torch.Tensor:
    """Inverse of quantize_nf4: codebook[codes] * absmax of the block, float32, in `shape`."""
    vals = nf4_codebook()[codes.long()].reshape(-1, block_size)
    return (vals * absmax[:, None]).reshape(shape)


# ---------------------------------------------------------------------------
# Exercise 8: packing several conversations into one row
# ---------------------------------------------------------------------------
def pack_bfd(lengths: list[int], capacity: int) -> list[list[int]]:
    """Best-fit-decreasing bin packing of sequences into rows of `capacity` tokens.

    Visit sequences from longest to shortest (ties: smaller index first). Put
    each one in the open row with the LEAST remaining space that still fits it
    (ties: the earlier row); open a new row if none fits.

    Returns:
        Rows in the order they were opened; each row lists sequence indices in
        the order they were added. Every index appears exactly once.
    Raises:
        ValueError if a length exceeds capacity.
    Notes: notes.md §6. TRL's packing_strategy="bfd".
    """
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    rows: list[list[int]] = []
    free: list[int] = []
    for i in order:
        n = lengths[i]
        if n > capacity:
            raise ValueError(f"sequence {i} has {n} tokens > capacity {capacity}")
        best = -1
        for b, room in enumerate(free):
            if n <= room and (best < 0 or room < free[best]):  # tightest fit wins
                best = b
        if best < 0:
            rows.append([]); free.append(capacity); best = len(rows) - 1
        rows[best].append(i)
        free[best] -= n
    return rows


def packed_row(seqs: list[list[int]], labels: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenate sequences into one row for packed training.

    Returns:
        (input_ids, labels, position_ids), each int64 (total_len,).
        position_ids restart at 0 at the start of every sequence. The label of the
        FIRST token of every sequence is set to -100: after the shift it would be
        predicted from the previous, unrelated sequence (TRL does the same).
    """
    ids = torch.tensor([t for s in seqs for t in s], dtype=torch.long)
    lab = torch.tensor([t for s in labels for t in s], dtype=torch.long)
    pos = torch.cat([torch.arange(len(s)) for s in seqs])
    lab[pos == 0] = IGNORE_INDEX  # no loss across a document boundary
    return ids, lab, pos


def block_causal_mask(position_ids: torch.Tensor) -> torch.Tensor:
    """(T, T) bool mask, True where query i may attend to key j.

    Allowed iff j <= i and i, j belong to the same packed sequence (a new
    sequence starts wherever position_ids == 0). Vectorized: no Python loops.
    Use it as attn_mask in F.scaled_dot_product_attention.
    """
    seg = torch.cumsum(position_ids == 0, dim=0)  # sequence number of every token
    T = position_ids.shape[0]
    causal = torch.ones(T, T, dtype=torch.bool, device=position_ids.device).tril()
    return causal & (seg[:, None] == seg[None, :])


# ---------------------------------------------------------------------------
# Exercise 9: what the LoRA update learns (LoRA §7.2 eq. 4, §7.3)
# ---------------------------------------------------------------------------
def subspace_similarity(A1: torch.Tensor, A2: torch.Tensor, i: int, j: int) -> float:
    """Normalized subspace similarity phi (LoRA eq. 4).

        phi(A1, A2, i, j) = || U1[:, :i]^T U2[:, :j] ||_F^2 / min(i, j)

    where U1, U2 hold the right singular vectors (as columns) of the LoRA A
    matrices A1 (r1, d) and A2 (r2, d), ordered by decreasing singular value.
    1 means one subspace contains the other; 0 means they are orthogonal.

    Returns: a Python float in [0, 1]. Compute in float64.
    """
    V1 = torch.linalg.svd(A1.double(), full_matrices=False).Vh[:i].T  # (d, i)
    V2 = torch.linalg.svd(A2.double(), full_matrices=False).Vh[:j].T  # (d, j)
    return float((V1.T @ V2).pow(2).sum() / min(i, j))


def amplification_factor(delta_w: torch.Tensor, w: torch.Tensor, r: int) -> float:
    """How much LoRA amplifies directions of W (LoRA §7.3, Table 7).

        factor = ||delta_w||_F / ||U^T W V||_F

    with U (d_out, r) and V (d_in, r) the top-r left and right singular vectors
    of delta_w. The paper reports 6.91 / 0.32, about 21.5, for r = 4 on GPT-3.

    Returns: a Python float. Compute in float64.
    """
    U, _, Vh = torch.linalg.svd(delta_w.double(), full_matrices=False)
    U, V = U[:, :r], Vh[:r].T
    return float(torch.linalg.norm(delta_w.double()) / torch.linalg.norm(U.T @ w.double() @ V))


# ---------------------------------------------------------------------------
# Exercise 10 (hard): many adapters in one batch (multi-LoRA serving)
# ---------------------------------------------------------------------------
def multi_lora_linear(
    x: torch.Tensor,
    W0: torch.Tensor,
    b0: torch.Tensor | None,
    A: torch.Tensor,
    B: torch.Tensor,
    scaling: torch.Tensor,
    adapter_ids: torch.Tensor,
) -> torch.Tensor:
    """One linear layer serving a batch where every request uses its own adapter.

        y[b] = x[b] W0^T + b0 + scaling[k] * x[b] A[k]^T B[k]^T,  k = adapter_ids[b]
        and adapter id -1 means "base model only" (no LoRA term).

    Args:
        x: (batch, seq, d_in).
        W0: (d_out, d_in); b0: (d_out,) or None.
        A: (n_adapters, r, d_in); B: (n_adapters, d_out, r) (smaller ranks are
            zero-padded to r, which doesn't change the result).
        scaling: (n_adapters,) float.
        adapter_ids: (batch,) int64 in [-1, n_adapters).
    Returns:
        (batch, seq, d_out), dtype of x.
    Constraints: no Python loop over the batch or the adapters: gather the
        adapters with indexing and use batched matmuls (this is what Punica's
        SGMV and S-LoRA's kernels do on a GPU). Never merge an adapter into W0:
        the batch shares one base weight.
    Notes: notes.md §8 (serving many adapters).
    """
    y = x @ W0.T
    if b0 is not None:
        y = y + b0
    use = adapter_ids >= 0
    k = adapter_ids.clamp(min=0)  # -1 would silently index the LAST adapter
    Ak, Bk = A[k], B[k]  # (batch, r, d_in), (batch, d_out, r)
    s = (scaling[k] * use.to(scaling.dtype)).to(x.dtype)  # zero for base-only rows
    delta = torch.bmm(torch.bmm(x, Ak.transpose(1, 2)), Bk.transpose(1, 2))  # (batch, seq, d_out)
    return y + s[:, None, None] * delta
