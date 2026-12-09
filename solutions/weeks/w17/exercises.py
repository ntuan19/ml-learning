"""Week 17 exercises (solutions): the full nanochat pipeline, evaluation, contamination, distillation.

Run the tests against this file with:  ML_SOLUTIONS=1 pytest weeks/w17 -q

Sources (all public):
  nanochat at commit 92d63d4e8bb4df75c3b71618f31ddde2378b2bcd
      https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd
      tokenizer.py render_conversation, loss_eval.py evaluate_bpb, core_eval.py,
      scripts/chat_eval.py (ChatCORE), engine.py (calculator tool use)
  Chen et al. 2021, Evaluating Large Language Models Trained on Code, eq. 1 (pass@k)
  Llama 3 (Grattafiori et al. 2024), sections 4.1.4 (DPO) and 5.1.4 (contamination)
  Hinton, Vinyals, Dean 2015, Distilling the Knowledge in a Neural Network, eqs. 1-4
  Thinking Machines, On-Policy Distillation (2025): per-token reverse KL as an advantage
"""
from __future__ import annotations

import ast
import math
import operator
from collections import deque
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

# The nine special tokens of the nanochat chat format. `special` maps each name to its id.
SPECIAL_NAMES = (
    "bos", "user_start", "user_end", "assistant_start", "assistant_end",
    "python_start", "python_end", "output_start", "output_end",
)


# ---------------------------------------------------------------------------
# Helpers (given, not graded)
# ---------------------------------------------------------------------------
def ngrams(tokens: Sequence, n: int) -> list[tuple]:
    """All contiguous n-grams of `tokens` as tuples, in order. Empty if len(tokens) < n."""
    toks = tuple(tokens)
    return [toks[i:i + n] for i in range(len(toks) - n + 1)]


_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def safe_calculate(expr: str) -> str | None:
    """Evaluate +, -, *, /, parentheses and numbers; return str(result), or None if not allowed.

    Mirrors nanochat's use_calculator for pure arithmetic: commas are stripped, `**` is
    refused, and anything that fails returns None. It walks the AST instead of calling eval.
    """
    expr = expr.replace(",", "")
    if "**" in expr or not expr.strip() or any(ch not in "0123456789*+-/.() " for ch in expr):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        raise ValueError("unsupported expression")

    try:
        return str(ev(tree))
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


# ---------------------------------------------------------------------------
# Exercise 1: render a conversation into token ids and a loss mask
# ---------------------------------------------------------------------------
def render_chat(
    conversation: Mapping,
    special: Mapping[str, int],
    encode: Callable[[str], list[int]],
    max_tokens: int = 2048,
) -> tuple[list[int], list[int]]:
    """Tokenize one chat conversation the way nanochat's render_conversation does.

    Args:
        conversation: {"messages": [{"role": ..., "content": ...}, ...]}. Roles alternate
            user, assistant, user, ... An optional first "system" message is merged into the
            first user message as system + "\\n\\n" + user. User content is a str. Assistant
            content is a str or a list of parts {"type": "text"|"python"|"python_output",
            "text": str}.
        special: id of each name in SPECIAL_NAMES.
        encode: str -> list[int] for ordinary text.
        max_tokens: truncate ids and mask to this length.
    Returns:
        (ids, mask), two lists of equal length. mask[i] = 1 if the model is trained to
        predict ids[i]. Rules:
            bos                                         0
            user_start, user text, user_end             0
            assistant_start                             0
            assistant text                              1
            python_start, expression, python_end        1  (the model writes the tool call)
            output_start, tool output, output_end       0  (Python writes the output)
            assistant_end                               1  (the model must learn to stop)
    Raises:
        ValueError on roles out of order, a system message not followed by a user message,
        non-string user content, or an unknown part type. Never mutate `conversation`.
    Source: nanochat/tokenizer.py, render_conversation (commit 92d63d4).
    """
    messages = list(conversation["messages"])
    if not messages:
        raise ValueError("conversation has no messages")
    if messages[0]["role"] == "system":
        if len(messages) < 2 or messages[1]["role"] != "user":
            raise ValueError("a system message must be followed by a user message")
        # Build a new dict instead of editing messages[1] in place.
        merged = {"role": "user", "content": messages[0]["content"] + "\n\n" + messages[1]["content"]}
        messages = [merged] + messages[2:]

    ids: list[int] = []
    mask: list[int] = []

    def add(tokens: Sequence[int], m: int) -> None:
        ids.extend(tokens)
        mask.extend([m] * len(tokens))

    add([special["bos"]], 0)
    for i, msg in enumerate(messages):
        expected = "user" if i % 2 == 0 else "assistant"
        if msg["role"] != expected:
            raise ValueError(f"message {i} is from {msg['role']!r}, expected {expected!r}")
        content = msg["content"]
        if expected == "user":
            if not isinstance(content, str):
                raise ValueError("user content must be a string")
            add([special["user_start"]], 0)
            add(encode(content), 0)
            add([special["user_end"]], 0)
            continue
        add([special["assistant_start"]], 0)  # given at inference time, so never a target
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        for part in parts:
            toks = encode(part["text"])
            if part["type"] == "text":
                add(toks, 1)
            elif part["type"] == "python":
                add([special["python_start"]], 1)
                add(toks, 1)
                add([special["python_end"]], 1)
            elif part["type"] == "python_output":
                # The engine injects these tokens at test time, so training on them would
                # teach the model to hallucinate tool results.
                add([special["output_start"]], 0)
                add(toks, 0)
                add([special["output_end"]], 0)
            else:
                raise ValueError(f"unknown part type {part['type']!r}")
        add([special["assistant_end"]], 1)
    return ids[:max_tokens], mask[:max_tokens]


# ---------------------------------------------------------------------------
# Exercise 2: bits per byte
# ---------------------------------------------------------------------------
def bits_per_byte(token_nll: torch.Tensor, targets: torch.Tensor, token_bytes: torch.Tensor) -> float:
    """Validation bits per byte, tokenizer-independent, as in nanochat's evaluate_bpb.

    bpb = (sum of nll over counted positions) / (ln 2 * sum of their UTF-8 bytes)

    Args:
        token_nll: (B, T) float, the loss in nats at each target position. Values at
            ignored positions are arbitrary and may be NaN.
        targets: (B, T) int64 target ids; -1 means "ignore this position".
        token_bytes: (V,) int64, the UTF-8 length of each token id; 0 for special tokens.
    Returns:
        A Python float. A position counts only if its target is >= 0 and has > 0 bytes.
    Raises:
        ValueError if no position counts.
    Constraints: never index token_bytes with a negative id (index -1 silently reads the
    last token's length). No Python loops.
    Source: nanochat/loss_eval.py, evaluate_bpb (commit 92d63d4).
    """
    nll = token_nll.reshape(-1).to(torch.float64)
    y = targets.reshape(-1)
    valid = y >= 0
    y_safe = torch.where(valid, y, torch.zeros_like(y))          # safe to index now
    nbytes = torch.where(valid, token_bytes[y_safe], torch.zeros_like(y_safe))
    counted = nbytes > 0                                          # drops ignored and special tokens
    total_bytes = int(nbytes.sum())
    if total_bytes == 0:
        raise ValueError("no counted positions")
    total_nats = nll[counted].sum()                               # boolean indexing: NaNs elsewhere never enter
    return float(total_nats / (math.log(2.0) * total_bytes))


# ---------------------------------------------------------------------------
# Exercise 3: multiple-choice scoring and the centered CORE / ChatCORE mean
# ---------------------------------------------------------------------------
def mc_choice(
    logits: torch.Tensor, input_ids: torch.Tensor, starts: Sequence[int], ends: Sequence[int]
) -> tuple[int, torch.Tensor]:
    """Pick the answer of a multiple-choice question by mean continuation loss (CORE style).

    Row c of the batch is "context + choice c", right-padded. Its continuation occupies
    input positions [starts[c], ends[c]). The logits at position t predict input_ids[t + 1],
    so the continuation's tokens are scored by logits[c, starts[c]-1 : ends[c]-1].

    Args:
        logits: (C, T, V) model outputs for C choices.
        input_ids: (C, T) int64.
        starts, ends: length-C sequences with 1 <= starts[c] < ends[c] <= T.
    Returns:
        (pred, mean_nll): pred is the int index of the choice with the smallest mean
        cross-entropy over its continuation tokens (ties go to the lower index);
        mean_nll is a (C,) float64 tensor of those means.
    Raises:
        ValueError on an invalid span.
    A Python loop over the C choices is fine; don't loop over tokens.
    Source: nanochat/core_eval.py, evaluate_example (losses[i, si-1:ei-1].mean()).
    """
    C, T, _ = logits.shape
    logp = F.log_softmax(logits.to(torch.float64), dim=-1)
    means = []
    for c in range(C):
        s, e = int(starts[c]), int(ends[c])
        if not 1 <= s < e <= T:
            raise ValueError(f"bad span [{s}, {e}) for T={T}")
        pos = torch.arange(s - 1, e - 1)                 # the positions whose next token is the choice
        tgt = input_ids[c, s:e]
        means.append(-logp[c, pos, tgt].mean())          # mean, not sum: long choices are not penalized
    mean_nll = torch.stack(means)
    return int(torch.argmin(mean_nll)), mean_nll         # argmin returns the first minimum


def centered_score(accuracies: Mapping[str, float], baselines: Mapping[str, float]) -> tuple[float, dict]:
    """Centered accuracy per task and its mean: the CORE and ChatCORE metric.

    centered = (acc - b) / (1 - b), with b the random-guess accuracy as a fraction
    (0.25 for 4-way multiple choice, 0 for open-ended tasks). A task missing from
    `baselines` has b = 0. CORE's CSV stores b in percent: divide by 100 first.
    Returns:
        (mean over all tasks in `accuracies`, {task: centered accuracy}).
    Raises:
        ValueError if `accuracies` is empty or a baseline is not in [0, 1).
    Source: scripts/base_eval.py and scripts/chat_eval.py (commit 92d63d4).
    """
    if not accuracies:
        raise ValueError("no tasks")
    centered = {}
    for task, acc in accuracies.items():
        b = float(baselines.get(task, 0.0))
        if not 0.0 <= b < 1.0:
            raise ValueError(f"baseline for {task} must be a fraction in [0, 1)")
        centered[task] = (float(acc) - b) / (1.0 - b)
    return sum(centered.values()) / len(centered), centered


# ---------------------------------------------------------------------------
# Exercise 4: the unbiased pass@k estimator
# ---------------------------------------------------------------------------
def pass_at_k(n, c, k):
    """Unbiased estimate of pass@k from n samples of which c are correct (Chen et al. 2021, eq. 1).

    pass@k = 1 - C(n - c, k) / C(n, k), and exactly 1.0 when n - c < k.

    Args:
        n, c, k: ints or integer arrays that broadcast together, with 0 <= c <= n and 1 <= k <= n.
    Returns:
        A float for scalar inputs, else a float64 array of the broadcast shape.
    Raises:
        ValueError on out-of-range inputs.
    Constraints: never form the binomial coefficients (C(n, k) overflows float64 near
    n = 1030, k = 515) and never enumerate subsets. Stay accurate to 1e-9 relative when the
    answer is tiny (n = 100000, c = 1, k = 1): differences of log-gamma values lose about
    five digits there. A loop over the elements of array inputs is fine.
    """
    n, c, k = np.broadcast_arrays(np.asarray(n), np.asarray(c), np.asarray(k))
    if np.any(c < 0) or np.any(c > n) or np.any(k < 1) or np.any(k > n):
        raise ValueError("need 0 <= c <= n and 1 <= k <= n")

    def one(n_: int, c_: int, k_: int) -> float:
        if n_ - c_ < k_:
            return 1.0                                   # every k-subset contains a correct sample
        if c_ == 0:
            return 0.0
        # C(n-c, k) / C(n, k) = prod_{i = n-c+1}^{n} (1 - k / i): c factors, each in (0, 1]
        log_ratio = np.log1p(-k_ / np.arange(n_ - c_ + 1, n_ + 1, dtype=np.float64)).sum()
        return float(-np.expm1(log_ratio))               # 1 - e^x without cancellation when e^x ~ 1

    out = np.vectorize(one, otypes=[np.float64])(n, c, k)
    return float(out) if out.ndim == 0 else out


# ---------------------------------------------------------------------------
# Exercise 5: n-gram contamination of one example (Llama 3, section 5.1.4)
# ---------------------------------------------------------------------------
def ngram_contamination(example_tokens: Sequence, corpus_ngrams: set, n: int = 8) -> float:
    """Fraction of an example's tokens that lie inside at least one n-gram seen in the corpus.

    Llama 3 marks an example contaminated when this ratio reaches a per-dataset threshold T_D.

    Args:
        example_tokens: the example's tokens (ints or normalized words).
        corpus_ngrams: a set of n-tuples that occur in the training corpus.
        n: the n-gram length (8 in Llama 3).
    Returns:
        A float in [0, 1]: (# token positions covered by a matched n-gram) / len(example).
        Overlapping matches cover a position once. Examples shorter than n return 0.0.
    Note this is token coverage, not the fraction of n-grams that match.
    """
    L = len(example_tokens)
    if L < n:
        return 0.0
    covered = np.zeros(L, dtype=bool)
    for i, g in enumerate(ngrams(example_tokens, n)):
        if g in corpus_ngrams:
            covered[i:i + n] = True                      # union of spans, not a count
    return float(covered.mean())


# ---------------------------------------------------------------------------
# Exercise 6: estimated performance gain (EPG) and the threshold T_D
# ---------------------------------------------------------------------------
def contamination_gain(correct, ratios, thresholds, min_count: int = 10) -> dict:
    """Choose the contamination threshold that maximizes the estimated performance gain.

    For a threshold t, an example is contaminated if ratio >= t, and clean otherwise.
    EPG(t) = accuracy on all examples - accuracy on the clean examples (Singh et al. 2024,
    as used in Llama 3, section 5.1.4). A positive gain means contamination is inflating
    the headline score.

    Args:
        correct: (N,) 0/1 or bool, whether the model got each example right.
        ratios: (N,) contamination ratios from Exercise 5.
        thresholds: candidate values of t, tried in the given order.
        min_count: skip a t that leaves fewer than min_count clean OR fewer than min_count
            contaminated examples (too few to estimate anything).
    Returns:
        {"threshold": best t (first one wins ties) or None, "gain": EPG at that t (nan if None),
         "frac_contaminated": fraction with ratio >= t (nan if None),
         "acc_all": accuracy on all N, "acc_clean": accuracy on the clean set (nan if None)}
    """
    correct = np.asarray(correct, dtype=np.float64)
    ratios = np.asarray(ratios, dtype=np.float64)
    acc_all = float(correct.mean())
    best = {"threshold": None, "gain": float("nan"), "frac_contaminated": float("nan"),
            "acc_all": acc_all, "acc_clean": float("nan")}
    for t in thresholds:
        dirty = ratios >= t                              # >=, so ratio == t counts as contaminated
        n_dirty = int(dirty.sum())
        if n_dirty < min_count or len(ratios) - n_dirty < min_count:
            continue
        acc_clean = float(correct[~dirty].mean())
        gain = acc_all - acc_clean
        if best["threshold"] is None or gain > best["gain"]:
            best = {"threshold": t, "gain": gain, "frac_contaminated": n_dirty / len(ratios),
                    "acc_all": acc_all, "acc_clean": acc_clean}
    return best


# ---------------------------------------------------------------------------
# Exercise 7: Hinton knowledge distillation loss
# ---------------------------------------------------------------------------
def kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    T: float = 2.0,
    alpha: float = 0.5,
    ignore_index: int = -100,
) -> torch.Tensor:
    """alpha * T^2 * KL(p_T || q_T) + (1 - alpha) * CE(student, labels).

    p_T = softmax(teacher_logits / T), q_T = softmax(student_logits / T) (Hinton et al. 2015,
    eq. 1). The T^2 factor keeps the soft-target gradient on the same scale as the hard one
    (section 2: the soft gradients scale as 1/T^2, eq. 4).

    Args:
        student_logits: (N, V); teacher_logits: (N, V); labels: (N,) int64.
        T: temperature > 0. alpha: weight in [0, 1] on the soft term.
        ignore_index: rows whose label equals it are left out of BOTH terms.
    Returns:
        A scalar tensor: both terms are means over the kept rows. No gradient may flow into
        teacher_logits.
    """
    keep = labels != ignore_index
    s = student_logits[keep]
    t = teacher_logits[keep].detach()                    # the teacher is fixed
    log_q = F.log_softmax(s / T, dim=-1)                 # BOTH sides use the same temperature
    log_p = F.log_softmax(t / T, dim=-1)
    kl = (log_p.exp() * (log_p - log_q)).sum(-1).mean() # forward KL(p || q), zero when q == p
    ce = F.cross_entropy(s, labels[keep])                # hard labels at T = 1
    return alpha * T * T * kl + (1.0 - alpha) * ce


# ---------------------------------------------------------------------------
# Exercise 8: on-policy distillation (per-token reverse KL as a policy-gradient advantage)
# ---------------------------------------------------------------------------
def on_policy_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    tokens: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Surrogate loss whose gradient is an unbiased estimate of grad KL(pi_s || pi_t).

    The student sampled `tokens`. At each position the advantage is
        A = -(log pi_s(token) - log pi_t(token)),  treated as a constant (detached),
    and the surrogate is  loss = -sum(mask * A * log pi_s(token)) / sum(mask).
    Its expected gradient is  E_{x ~ pi_s}[(log pi_s - log pi_t) grad log pi_s] = grad KL(pi_s || pi_t),
    the score-function identity (because E[grad log pi_s] = 0). This is the discount-0
    version in the Thinking Machines on-policy distillation post.

    Args:
        student_logits: (B, L, V), the student's logits at the positions that predict tokens.
        teacher_logits: (B, L, V), the teacher's logits on the same prefixes.
        tokens: (B, L) int64, tokens the student sampled.
        mask: (B, L) 0/1, 1 on completion tokens that count.
    Returns:
        (loss, reverse_kl): loss is a scalar with a gradient for the student only;
        reverse_kl is a detached scalar, the masked mean of log pi_s - log pi_t (a sample
        estimate of the per-token reverse KL, useful as a metric).
    """
    m = mask.to(student_logits.dtype)
    logp_s = F.log_softmax(student_logits, dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        logp_t = F.log_softmax(teacher_logits, dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        gap = logp_s.detach() - logp_t                   # > 0 where the student is more confident than the teacher
    advantage = -gap                                     # constant: no gradient through the reward
    denom = m.sum().clamp_min(1.0)
    loss = -(m * advantage * logp_s).sum() / denom
    reverse_kl = (m * gap).sum() / denom
    return loss, reverse_kl


# ---------------------------------------------------------------------------
# Exercise 9: the Llama 3 DPO loss (masked formatting tokens + NLL on chosen)
# ---------------------------------------------------------------------------
def llama3_dpo_loss(
    *,
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    chosen_mask: torch.Tensor,
    rejected_mask: torch.Tensor,
    chosen_format: torch.Tensor,
    rejected_format: torch.Tensor,
    beta: float = 0.1,
    nll_coef: float = 0.2,
) -> tuple[torch.Tensor, dict]:
    """DPO as modified in Llama 3, section 4.1.4.

    All inputs are (B, L) per-token log-probabilities or masks of the response tokens.
      chosen_mask / rejected_mask: 1 on response tokens (0 on prompt and padding).
      chosen_format / rejected_format: 1 on formatting tokens (headers, termination tokens).
    1) Sequence log-probs for DPO sum over tokens with mask = 1 AND format = 0 (Llama 3 masks
       formatting tokens out of both responses).
    2) margin = beta * [(pi_c - ref_c) - (pi_r - ref_r)];  L_DPO = mean_b -log sigmoid(margin)
       (Rafailov et al. 2023, eq. 7).
    3) L_NLL = mean_b [ -sum(chosen_mask * policy_chosen) / sum(chosen_mask) ], the
       length-normalized NLL of the chosen response over ALL its response tokens, formatting
       tokens included (the paper does not mask them here; they cause no conflict in a
       likelihood term).
    4) loss = L_DPO + nll_coef * L_NLL  (Llama 3 uses beta = 0.1 and nll_coef = 0.2).
    Returns:
        (loss, {"dpo": L_DPO, "nll": L_NLL, "reward_acc": fraction of pairs with margin > 0}),
        the dict values detached Python floats.
    """
    keep_c = chosen_mask * (1 - chosen_format)
    keep_r = rejected_mask * (1 - rejected_format)
    pc = (policy_chosen * keep_c).sum(-1)
    pr = (policy_rejected * keep_r).sum(-1)
    rc = (ref_chosen * keep_c).sum(-1)
    rr = (ref_rejected * keep_r).sum(-1)
    margin = beta * ((pc - rc) - (pr - rr))              # implicit reward difference
    dpo = -F.logsigmoid(margin).mean()                   # logsigmoid is stable for large |margin|
    nll = (-(policy_chosen * chosen_mask).sum(-1) / chosen_mask.sum(-1).clamp_min(1)).mean()
    loss = dpo + nll_coef * nll
    stats = {"dpo": dpo.item(), "nll": nll.item(), "reward_acc": float((margin > 0).sum()) / margin.numel()}
    return loss, stats


# ---------------------------------------------------------------------------
# Exercise 10: generation with a calculator tool (forced tokens)
# ---------------------------------------------------------------------------
def generate_with_calculator(
    next_token: Callable[[list[int]], int],
    prompt: Sequence[int],
    special: Mapping[str, int],
    encode: Callable[[str], list[int]],
    decode: Callable[[list[int]], str],
    max_new_tokens: int = 256,
) -> tuple[list[int], list[int]]:
    """Greedy generation with nanochat's calculator state machine, for one sequence.

    Each step: if forced tokens are queued, emit the next one (mask 0) WITHOUT calling the
    model; otherwise emit next_token(current_sequence) (mask 1). Then:
      - assistant_end or bos: stop (that token is included in the output).
      - python_start: start collecting an expression.
      - python_end while collecting: if the expression is non-empty and
        safe_calculate(decode(expr_tokens)) is not None, queue
        [output_start] + encode(result) + [output_end]. Reset the expression either way.
      - any other token while collecting: append it to the expression.
    Forced tokens count toward max_new_tokens.

    Args:
        next_token: the model, list of ids so far (prompt + generated) -> next id.
        prompt: the prompt ids (for example from render_chat, ending in assistant_start).
        special, encode, decode: as in Exercise 1.
    Returns:
        (generated ids without the prompt, mask with 1 = sampled and 0 = forced).
    Source: nanochat/engine.py, Engine.generate (commit 92d63d4).
    """
    seq = list(prompt)
    out: list[int] = []
    mask: list[int] = []
    forced: deque[int] = deque()
    collecting, expr = False, []
    stop = {special["assistant_end"], special["bos"]}
    for _ in range(max_new_tokens):
        if forced:
            tok, m = forced.popleft(), 0                 # Python wrote it, so it is not a training target
        else:
            tok, m = int(next_token(seq)), 1
        seq.append(tok)
        out.append(tok)
        mask.append(m)
        if tok in stop:
            break
        if tok == special["python_start"]:
            collecting, expr = True, []
        elif tok == special["python_end"] and collecting:
            collecting = False
            if expr:
                result = safe_calculate(decode(expr))
                if result is not None:
                    forced.append(special["output_start"])
                    forced.extend(encode(result))
                    forced.append(special["output_end"])
            expr = []                                    # a second call must start from scratch
        elif collecting:
            expr.append(tok)
    return out, mask
