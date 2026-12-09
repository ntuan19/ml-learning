"""Tests for Week 9: run `pytest weeks/w09 -q`, or one exercise with `-k <name>`.

References used: closed-form values you can check by hand, torch.nn.functional.cross_entropy,
an SVD-based reference for Newton-Schulz, torch.optim.Muon (PyTorch 2.15), Monte Carlo
estimates, and uninterrupted training runs for checkpoint resumption. Every test fails
against the blank stubs and the buggy debug files; see `python check.py --verify weeks/w09`.
"""
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mlgrade import load

ex = load(__file__)
dbg_acc = load(__file__, "debug_accum_schedule")
dbg_bf16 = load(__file__, "debug_bf16_master")


# ---------------------------------------------------------------------------
# Exercise 1: wsd_lr
# ---------------------------------------------------------------------------
def test_wsd_warmup_is_linear_from_zero():
    assert ex.wsd_lr(0, 1.0, 1000, 100) == 0.0, "warmup starts at lr = 0"
    assert math.isclose(ex.wsd_lr(50, 1.0, 1000, 100), 0.5), "halfway through warmup is max_lr / 2"
    assert math.isclose(ex.wsd_lr(100, 1.0, 1000, 100), 1.0), "warmup ends at max_lr"
    assert ex.wsd_lr(0, 1.0, 1000, 100, min_lr=0.1) == 0.0 and \
        math.isclose(ex.wsd_lr(50, 1.0, 1000, 100, min_lr=0.1), 0.5), \
        "warmup rises from 0 (eq. 1), not from min_lr: min_lr is only the cooldown's floor"


def test_wsd_stable_phase_holds_until_cooldown():
    lrs = [ex.wsd_lr(s, 3e-3, 1000, 100, decay_frac=0.2) for s in range(100, 801)]
    assert all(lr == 3e-3 for lr in lrs), "the rate is exactly max_lr from N_w through N - N_d"
    assert ex.wsd_lr(801, 3e-3, 1000, 100, decay_frac=0.2) < 3e-3, "cooldown starts right after N - N_d"


@pytest.mark.parametrize("shape", ["linear", "1-sqrt", "cosine"])
def test_wsd_ends_at_min_lr_and_stays_there(shape):
    kw = dict(decay_frac=0.2, shape=shape, min_lr=1e-4)
    assert math.isclose(ex.wsd_lr(1000, 1e-2, 1000, 100, **kw), 1e-4, rel_tol=1e-9), "lr(N) = min_lr"
    assert math.isclose(ex.wsd_lr(1300, 1e-2, 1000, 100, **kw), 1e-4, rel_tol=1e-9), "x is clipped to 1 after N"


@pytest.mark.parametrize(
    "shape, f_quarter, f_half",
    [("linear", 0.75, 0.5), ("1-sqrt", 0.5, 1 - math.sqrt(0.5)), ("cosine", (1 + math.cos(math.pi / 4)) / 2, 0.5)],
)
def test_wsd_cooldown_shapes(shape, f_quarter, f_half):
    # N = 1000, N_d = 200: cooldown runs from step 800 to 1000; x = 0.25 at 850, 0.5 at 900.
    kw = dict(decay_frac=0.2, shape=shape, min_lr=0.1)
    assert math.isclose(ex.wsd_lr(850, 1.0, 1000, 100, **kw), 0.1 + 0.9 * f_quarter, rel_tol=1e-9)
    assert math.isclose(ex.wsd_lr(900, 1.0, 1000, 100, **kw), 0.1 + 0.9 * f_half, rel_tol=1e-9), \
        "cooldown is min_lr + (max_lr - min_lr) * f(x)"


@pytest.mark.parametrize("shape", ["linear", "1-sqrt", "cosine"])
def test_wsd_cooldown_is_monotone(shape):
    lrs = [ex.wsd_lr(s, 1.0, 500, 50, decay_frac=0.3, shape=shape) for s in range(50, 501)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:])), "after warmup the rate never increases"


def test_wsd_rounds_the_decay_length():
    # N_d = round(0.1 * 1009) = 101, so the cooldown starts after step 908 (int() would give 909).
    assert ex.wsd_lr(908, 1.0, 1009, 10, decay_frac=0.1) == 1.0
    assert ex.wsd_lr(909, 1.0, 1009, 10, decay_frac=0.1) < 1.0, "use round(decay_frac * N), not int()"


def test_wsd_rejects_unknown_shape():
    with pytest.raises(ValueError):
        ex.wsd_lr(900, 1.0, 1000, 100, shape="exponential")


# ---------------------------------------------------------------------------
# Exercise 2: train_flops_per_token, mfu
# ---------------------------------------------------------------------------
def test_flops_cs336_tinystories_config_by_hand():
    # CS336 A1 TinyStories model: V=10000, L=4, d=512, d_ff=1344 (SwiGLU), context 256.
    n, flops = ex.train_flops_per_token(10_000, 4, 512, 1344, 256, glu=True)
    assert n == 17_571_840, "n_matmul = L (4 d^2 + 3 d d_ff) + V d"
    assert flops == 111_722_496, "flops = 6 n_matmul + 12 L d n_ctx"


def test_flops_gpt2_small_by_hand():
    n, flops = ex.train_flops_per_token(50_257, 12, 768, 3072, 1024, glu=False)
    assert n == 123_532_032, "GPT-2 small: two MLP matrices when glu=False"
    assert flops == 854_438_400


def test_flops_count_matches_a_real_model():
    V, L, d, dff = 37, 3, 16, 40

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))
            self.gate, self.up = nn.Linear(d, dff, bias=False), nn.Linear(d, dff, bias=False)
            self.down = nn.Linear(dff, d, bias=False)

    model = nn.ModuleDict({"emb": nn.Embedding(V, d), "blocks": nn.ModuleList(Block() for _ in range(L)),
                           "head": nn.Linear(d, V, bias=False)})
    linear_params = sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear))
    n, _ = ex.train_flops_per_token(V, L, d, dff, 64, glu=True)
    assert n == linear_params, "count every matmul weight once and leave out the embedding lookup"


def test_flops_attention_term_is_linear_in_context():
    n1, f1 = ex.train_flops_per_token(1000, 6, 256, 1024, 512, glu=False)
    n2, f2 = ex.train_flops_per_token(1000, 6, 256, 1024, 1024, glu=False)
    assert n1 == n2, "the matmul parameter count does not depend on context length"
    assert f2 - f1 == 12 * 6 * 256 * 512, "attention adds 12 L d n_ctx FLOPs per token"


def test_mfu_example():
    assert math.isclose(ex.mfu(1e6, 1e8, 1e15), 0.1)
    assert math.isclose(ex.mfu(2.5e5, 111_722_496, 989e12), 2.5e5 * 111_722_496 / 989e12)


# ---------------------------------------------------------------------------
# Exercise 3: muon_param_groups
# ---------------------------------------------------------------------------
class _Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.fc_out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)


class _TinyGPT(nn.Module):
    def __init__(self, V=50, d=16, L=2, tie=False):
        super().__init__()
        self.wte, self.wpe = nn.Embedding(V, d), nn.Embedding(32, d)
        self.blocks = nn.ModuleList(_Block(d) for _ in range(L))
        self.ln_f = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, V, bias=False)
        if tie:
            self.lm_head.weight = self.wte.weight


def _hidden_matrices(L=2):
    return [f"blocks.{i}.{m}.weight" for i in range(L) for m in ("qkv", "proj", "fc", "fc_out")]


def test_muon_groups_untied_gpt():
    model = _TinyGPT()
    muon, adamw = ex.muon_param_groups(model)
    assert muon == _hidden_matrices(), "Muon gets exactly the hidden 2-D matrices, in named_parameters order"
    assert {"wte.weight", "wpe.weight", "lm_head.weight"} <= set(adamw), "embeddings and the head go to AdamW"
    assert all(model.get_parameter(n).ndim != 2 for n in adamw if n not in {"wte.weight", "wpe.weight", "lm_head.weight"})
    names = [n for n, _ in model.named_parameters()]
    assert sorted(muon + adamw) == sorted(names) and len(muon) + len(adamw) == len(names), \
        "every trainable parameter appears exactly once"


def test_muon_groups_tied_head_listed_once():
    model = _TinyGPT(tie=True)
    muon, adamw = ex.muon_param_groups(model)
    assert muon == _hidden_matrices()
    assert adamw.count("wte.weight") == 1 and "lm_head.weight" not in adamw + muon, \
        "a tied weight is one parameter: list it once, under named_parameters' name"


def test_muon_groups_skip_frozen_and_route_odd_shapes():
    model = _TinyGPT()
    model.wpe.weight.requires_grad_(False)
    model.gain = nn.Parameter(torch.ones(()))          # a scalar
    model.bank = nn.Parameter(torch.zeros(2, 4, 4))   # a stacked 3-D bank
    muon, adamw = ex.muon_param_groups(model)
    assert "wpe.weight" not in muon + adamw, "frozen parameters belong to no optimizer"
    assert "gain" in adamw and "bank" in adamw, "only ndim == 2 goes to Muon"


def test_muon_groups_custom_head_name_and_torch_muon_accepts_them():
    model = nn.Sequential(nn.Embedding(20, 8), nn.Linear(8, 8), nn.Linear(8, 20, bias=False))
    muon, adamw = ex.muon_param_groups(model, head_names=("2.weight",))
    assert muon == ["1.weight"] and adamw == ["0.weight", "1.bias", "2.weight"]
    params = dict(model.named_parameters())
    torch.optim.Muon([params[n] for n in muon], lr=0.02)   # raises if any parameter is not 2-D


# ---------------------------------------------------------------------------
# Exercise 4: cross_entropy_z_loss
# ---------------------------------------------------------------------------
def _ce_z_reference(logits, targets, c, ignore_index=-100):
    o = logits.double().reshape(-1, logits.shape[-1])
    y = targets.reshape(-1)
    keep = y != ignore_index
    o, y = o[keep], y[keep]
    lse = torch.logsumexp(o, -1)
    return (lse - o[torch.arange(len(y)), y] + c * lse ** 2).mean()


def test_ce_z_zero_coef_matches_torch_cross_entropy():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 7, 11, generator=g)
    targets = torch.randint(0, 11, (3, 7), generator=g)
    targets[0, :3] = -100
    out = ex.cross_entropy_z_loss(logits, targets, z_loss_coef=0.0)
    ref = F.cross_entropy(logits.reshape(-1, 11), targets.reshape(-1), ignore_index=-100)
    assert out.shape == () and torch.allclose(out, ref, atol=1e-6), "with coef 0 this is plain cross-entropy"


def test_ce_z_hand_value_uniform_logits():
    logits, targets = torch.zeros(2, 4), torch.tensor([0, 3])
    for c in (1e-4, 0.5):
        out = ex.cross_entropy_z_loss(logits, targets, z_loss_coef=c)
        expected = math.log(4) + c * math.log(4) ** 2
        assert math.isclose(out.item(), expected, rel_tol=1e-6), "log Z = log V for zero logits; z-loss is c (log Z)^2"


def test_ce_z_ignored_tokens_count_nowhere():
    g = torch.Generator().manual_seed(1)
    logits = 3 * torch.randn(4, 6, 9, generator=g)
    targets = torch.randint(0, 9, (4, 6), generator=g)
    targets[torch.rand(4, 6, generator=g) < 0.5] = -100
    out = ex.cross_entropy_z_loss(logits, targets, z_loss_coef=0.1)
    ref = _ce_z_reference(logits, targets, 0.1)
    assert torch.allclose(out.double(), ref, atol=1e-5), \
        "padding counts in neither the CE term, nor the z term, nor the denominator"


def test_ce_z_stable_for_huge_logits():
    g = torch.Generator().manual_seed(2)
    logits = 1e4 * torch.randn(5, 13, generator=g)
    targets = torch.randint(0, 13, (5,), generator=g)
    out = ex.cross_entropy_z_loss(logits, targets, z_loss_coef=1e-4)
    ref = _ce_z_reference(logits, targets, 1e-4)
    assert torch.isfinite(out), "use logsumexp: exp(1e4) overflows"
    assert torch.allclose(out.double(), ref, rtol=1e-5), "stable value must match a float64 reference"


def test_ce_z_gradient_matches_closed_form():
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(6, 5, generator=g, requires_grad=True)
    targets = torch.tensor([0, 1, -100, 3, 4, -100])
    c = 0.2
    ex.cross_entropy_z_loss(logits, targets, z_loss_coef=c).backward()
    with torch.no_grad():
        p = logits.softmax(-1)
        lse = logits.logsumexp(-1, keepdim=True)
        keep = (targets != -100).float()[:, None]
        onehot = F.one_hot(targets.clamp(min=0), 5).float()
        expected = keep * (p - onehot + 2 * c * lse * p) / keep.sum()
    assert torch.allclose(logits.grad, expected, atol=1e-6), \
        "d/do of c (log Z)^2 is 2 c log Z softmax(o): the z term must stay in the graph"


def test_ce_z_bf16_input_and_no_valid_tokens():
    g = torch.Generator().manual_seed(4)
    logits = torch.randn(8, 10, generator=g).bfloat16()
    targets = torch.randint(0, 10, (8,), generator=g)
    out = ex.cross_entropy_z_loss(logits, targets)
    assert out.dtype == torch.float32, "compute in float32 even when the logits are bfloat16"
    assert torch.allclose(out.double(), _ce_z_reference(logits.float(), targets, 1e-4), atol=1e-5)
    empty = ex.cross_entropy_z_loss(logits, torch.full((8,), -100))
    assert empty.item() == 0.0, "no valid tokens gives 0, not nan"


def test_ce_z_respects_a_custom_ignore_index():
    # Many tokenizers pad with id 0 and pass ignore_index=0; -100 is then an ordinary (invalid) id.
    g = torch.Generator().manual_seed(5)
    logits = torch.randn(4, 9, 7, generator=g)
    targets = torch.randint(1, 7, (4, 9), generator=g)
    targets[:, 5:] = 0
    out = ex.cross_entropy_z_loss(logits, targets, z_loss_coef=0.1, ignore_index=0)
    ref = _ce_z_reference(logits, targets, 0.1, ignore_index=0)
    assert torch.allclose(out.double(), ref, atol=1e-5), "use the ignore_index argument, not a hard-coded -100"


# ---------------------------------------------------------------------------
# Exercise 5: stochastic_round_bf16
# ---------------------------------------------------------------------------
def _bf16_neighbours(x):
    """Truncated magnitude (toward zero) and the next bf16 magnitude away from zero, as float32."""
    lo = (x.view(torch.int32) & -65536).view(torch.float32)
    hi = ((x.view(torch.int32) & -65536) + 65536).view(torch.float32)
    return lo, hi


def test_sr_shape_dtype_and_representable_values_unchanged():
    g = torch.Generator().manual_seed(0)
    exact = torch.randn(4, 33, generator=g).bfloat16().float()
    exact[0, :3] = torch.tensor([0.0, -2.0, 1e-30]).bfloat16().float()
    out = ex.stochastic_round_bf16(exact, generator=torch.Generator().manual_seed(1))
    assert out.dtype == torch.bfloat16 and out.shape == exact.shape
    assert torch.equal(out.float(), exact), "values already in bfloat16 must come back unchanged"


def test_sr_returns_one_of_the_two_neighbours():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(5000, generator=g) * 10.0 ** torch.randint(-8, 8, (5000,), generator=g).float()
    out = ex.stochastic_round_bf16(x, generator=torch.Generator().manual_seed(3)).float()
    lo, hi = _bf16_neighbours(x)
    assert torch.all((out == lo) | (out == hi)), "the result is x's bfloat16 neighbour below or above in magnitude"


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_sr_is_unbiased(sign):
    ulp = 2.0 ** -7                                    # bfloat16 spacing on [1, 2)
    x = torch.full((200_000,), sign * (1.0 + 0.25 * ulp))
    out = ex.stochastic_round_bf16(x, generator=torch.Generator().manual_seed(4)).float()
    p_away = (out.abs() > 1.0).float().mean().item()
    assert 0.24 < p_away < 0.26, f"x sits 1/4 ulp above 1, so it must round up 25% of the time (got {p_away:.3f})"
    assert abs(out.double().mean().item() - sign * (1.0 + 0.25 * ulp)) < 3.5e-5, "E[round(x)] = x"


def test_sr_carry_probability_is_exact_at_the_extremes():
    # The noise must take exactly the 2**16 values 0 .. 2**16 - 1. Low bits 0 (already a bfloat16)
    # must never carry; low bits 1 must carry with probability 2**-16. An inclusive upper bound
    # (2**16 + 1 values) moves representable weights; one value short (2**16 - 1) never carries here.
    n = 1 << 22
    gen = torch.Generator().manual_seed(9)
    exact = torch.full((n,), 1.5)
    out = ex.stochastic_round_bf16(exact, generator=gen).float()
    assert torch.equal(out, exact), \
        f"{int((out != exact).sum())} of {n:,} representable values moved: draw the noise from [0, 2**16), high bound exclusive"
    one_up = (exact.view(torch.int32) + 1).view(torch.float32)   # 1.5 plus one float32 step: low bits = 1
    ups = int((ex.stochastic_round_bf16(one_up, generator=gen).float() > 1.5).sum())
    assert 20 <= ups <= 120, f"low bits 1 must round up with probability 2**-16 (about 64 of {n:,}), got {ups}"


def test_sr_reproducible_with_a_seeded_generator():
    x = torch.randn(1000, generator=torch.Generator().manual_seed(5))
    a = ex.stochastic_round_bf16(x, generator=torch.Generator().manual_seed(7))
    b = ex.stochastic_round_bf16(x, generator=torch.Generator().manual_seed(7))
    c = ex.stochastic_round_bf16(x, generator=torch.Generator().manual_seed(8))
    assert torch.equal(a, b), "the generator must drive all randomness"
    assert not torch.equal(a, c)


def test_sr_accumulates_small_updates_that_round_to_nearest_loses():
    g = torch.Generator().manual_seed(6)
    w_sr = torch.ones(10_000, dtype=torch.bfloat16)
    w_rne = torch.ones(10_000, dtype=torch.bfloat16)
    for _ in range(1000):                              # 1000 updates of +1e-4, far below half an ulp (0.0039)
        w_sr = ex.stochastic_round_bf16(w_sr.float() + 1e-4, generator=g)
        w_rne = (w_rne.float() + 1e-4).bfloat16()
    assert w_rne.float().mean().item() == 1.0, "sanity: round-to-nearest stalls"
    assert abs(w_sr.float().mean().item() - 1.1) < 0.01, "stochastic rounding keeps the expected sum, 1 + 1000 * 1e-4"


# ---------------------------------------------------------------------------
# Exercise 6: accumulate_gradients
# ---------------------------------------------------------------------------
class _TinyLM(nn.Module):
    def __init__(self, V=13, d=8):
        super().__init__()
        self.emb, self.out = nn.Embedding(V, d), nn.Linear(d, V)
        self.shapes = []

    def forward(self, x):
        self.shapes.append(tuple(x.shape))
        return self.out(torch.tanh(self.emb(x)))


def _microbatches(valid_counts, B=2, T=6, V=13, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for k in valid_counts:
        x = torch.randint(0, V, (B, T), generator=g)
        y = torch.randint(0, V, (B, T), generator=g)
        flat = y.view(-1)
        flat[k:] = -100                                # keep the first k targets, pad the rest
        out.append((x, y))
    return out


def _reference_grads(model, mbs):
    model.zero_grad(set_to_none=True)
    x = torch.cat([m[0] for m in mbs])
    y = torch.cat([m[1] for m in mbs])
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
    loss.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    model.shapes.clear()
    return loss.item(), grads


def test_accumulate_equals_one_big_batch():
    torch.manual_seed(0)
    model = _TinyLM()
    mbs = _microbatches([12, 12, 12])
    ref_loss, ref = _reference_grads(model, mbs)
    loss = ex.accumulate_gradients(model, mbs)
    assert math.isclose(loss, ref_loss, rel_tol=1e-5), "return the global token-mean loss"
    for p, r in zip(model.parameters(), ref):
        assert torch.allclose(p.grad, r, atol=1e-6), "summed microbatch gradients must equal the big-batch gradient"


def test_accumulate_weights_by_tokens_not_by_microbatch():
    torch.manual_seed(1)
    model = _TinyLM()
    mbs = _microbatches([12, 2, 7])
    ref_loss, ref = _reference_grads(model, mbs)
    # The common mistake: average the per-microbatch means. Make sure it differs here.
    means = [F.cross_entropy(model(x).reshape(-1, 13), y.reshape(-1), ignore_index=-100) for x, y in mbs]
    assert abs(sum(means).item() / 3 - ref_loss) > 1e-2
    model.shapes.clear()
    loss = ex.accumulate_gradients(model, mbs)
    assert math.isclose(loss, ref_loss, rel_tol=1e-5), "weight each token equally, not each microbatch"
    for p, r in zip(model.parameters(), ref):
        assert torch.allclose(p.grad, r, atol=1e-6)


def test_accumulate_zeroes_old_grads_and_survives_all_padding_microbatch():
    torch.manual_seed(2)
    model = _TinyLM()
    mbs = _microbatches([5, 0, 9])
    ref_loss, ref = _reference_grads(model, mbs)
    for p in model.parameters():
        p.grad = torch.full_like(p, 7.0)               # stale gradients from a previous step
    loss = ex.accumulate_gradients(model, mbs)
    assert math.isfinite(loss) and math.isclose(loss, ref_loss, rel_tol=1e-5)
    for p, r in zip(model.parameters(), ref):
        assert torch.isfinite(p.grad).all(), "a microbatch with no valid tokens must not produce nan"
        assert torch.allclose(p.grad, r, atol=1e-6), "zero the old gradients first"


def test_accumulate_one_forward_and_backward_per_microbatch():
    torch.manual_seed(3)
    model = _TinyLM()
    mbs = _microbatches([12, 4, 8, 10])
    calls = []
    model.out.weight.register_hook(lambda grad: calls.append(1))
    ex.accumulate_gradients(model, mbs)
    assert model.shapes == [(2, 6)] * 4, "one forward per microbatch, never on a concatenated batch"
    assert len(calls) == 4, "one backward per microbatch, so each graph is freed before the next forward"


def test_accumulate_respects_a_custom_ignore_index():
    torch.manual_seed(4)
    model = _TinyLM()
    mbs = [(x, torch.where(y == -100, torch.zeros_like(y), y)) for x, y in _microbatches([12, 3, 8], seed=4)]
    model.zero_grad(set_to_none=True)
    x, y = torch.cat([m[0] for m in mbs]), torch.cat([m[1] for m in mbs])
    ref_loss = F.cross_entropy(model(x).reshape(-1, 13), y.reshape(-1), ignore_index=0)
    ref_loss.backward()
    ref = [p.grad.clone() for p in model.parameters()]
    loss = ex.accumulate_gradients(model, mbs, ignore_index=0)
    assert math.isclose(loss, ref_loss.item(), rel_tol=1e-5), "pad id 0: use the ignore_index argument everywhere"
    for p, r in zip(model.parameters(), ref):
        assert torch.allclose(p.grad, r, atol=1e-6), "count and mask tokens with ignore_index, not a hard-coded -100"


# ---------------------------------------------------------------------------
# Exercise 7: newton_schulz
# ---------------------------------------------------------------------------
def _phi_iter(s, coeffs, steps):
    a, b, c = coeffs
    for _ in range(steps):
        s = a * s + b * s ** 3 + c * s ** 5
    return s


def _ns_reference(G, steps=5, coeffs=ex.NS_COEFFS, eps=1e-7):
    """U phi^steps(S / (||G||_F + eps)) V^T in float64, from the SVD."""
    G64 = G.double()
    U, S, Vh = torch.linalg.svd(G64, full_matrices=False)
    fro = torch.linalg.matrix_norm(G64, keepdim=True).squeeze(-1)
    s = _phi_iter(S / (fro + eps), coeffs, steps)
    return (U * s.unsqueeze(-2)) @ Vh


@pytest.mark.parametrize("shape", [(8, 24), (24, 8), (3, 6, 10), (2, 10, 6)])
def test_ns_matches_svd_reference(shape):
    G = torch.randn(*shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    G0 = G.clone()
    out = ex.newton_schulz(G)
    assert out.shape == G.shape and out.dtype == G.dtype
    assert torch.allclose(out, _ns_reference(G), atol=1e-8), \
        "each step maps singular values s -> a s + b s^3 + c s^5 after Frobenius normalization"
    assert torch.equal(G, G0), "do not modify the input in place"


def test_ns_singular_values_land_in_the_band():
    G = torch.randn(64, 128, generator=torch.Generator().manual_seed(1))
    s = torch.linalg.svdvals(ex.newton_schulz(G).double())
    assert s.min() > 0.6 and s.max() < 1.2, f"Jordan's coefficients put every singular value in ~[0.7, 1.2], got [{s.min():.3f}, {s.max():.3f}]"


def test_ns_is_scale_invariant_and_normalizes_per_matrix():
    g = torch.Generator().manual_seed(2)
    G = torch.randn(3, 12, 20, generator=g, dtype=torch.float64)
    G[1] *= 1000.0
    G[2] *= 0.1
    out = ex.newton_schulz(G)
    for i in range(3):
        assert torch.allclose(out[i], ex.newton_schulz(G[i] / G[i].norm()), atol=1e-6), \
            "normalize each matrix by its own Frobenius norm, not the whole batch"


def test_ns_classic_coefficients_converge_to_polar_factor():
    G = torch.randn(16, 40, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    U, _, Vh = torch.linalg.svd(G, full_matrices=False)
    out = ex.newton_schulz(G, steps=40, coeffs=(2.0, -1.5, 0.5))
    assert torch.allclose(out, U @ Vh, atol=1e-8), "with a convergent quintic, NS converges to U V^T"


def test_ns_zero_matrix_is_safe():
    out = ex.newton_schulz(torch.zeros(4, 6))
    assert torch.equal(out, torch.zeros(4, 6)), "eps in the denominator keeps a zero gradient at zero (no nan)"


@pytest.mark.parametrize("shape", [(128, 8), (8, 128), (3, 128, 8)])
def test_ns_works_on_the_smaller_gram_side(shape):
    # The output is the same either way; the cost is not. With k = min(m, n), each step should
    # cost 4 k^2 max(m, n) + 2 k^3 matmul FLOPs (two k x max products and one k x k square).
    from torch.utils.flop_counter import FlopCounterMode
    G = torch.randn(*shape, generator=torch.Generator().manual_seed(4))
    k, big = min(shape[-2:]), max(shape[-2:])
    batch = math.prod(shape[:-2])
    cheap = 5 * batch * (4 * k * k * big + 2 * k ** 3)
    with FlopCounterMode(display=False) as counter:
        ex.newton_schulz(G)
    flops = counter.get_total_flops()
    assert flops <= 1.5 * cheap, \
        f"{flops:,} matmul FLOPs, expected about {cheap:,}: form the min(m, n)-sized Gram matrix (transpose tall inputs)"


# ---------------------------------------------------------------------------
# Exercise 8: Muon
# ---------------------------------------------------------------------------
def _muon_reference(W0, grads, lr, mu, nesterov, wd, scale, steps=5, coeffs=ex.NS_COEFFS):
    """lr is a float, or one learning rate per step (what a scheduler would set)."""
    lrs = list(lr) if isinstance(lr, (list, tuple)) else [lr] * len(grads)
    W, M = W0.clone(), torch.zeros_like(W0)
    for g, lr_t in zip(grads, lrs):
        M = mu * M + g
        U = g + mu * M if nesterov else M
        W = W * (1 - lr_t * wd) - lr_t * scale * _ns_reference(U, steps, coeffs)
    return W, M


def _run_muon(W0, grads, **kw):
    p = nn.Parameter(W0.clone())
    opt = ex.Muon([p], **kw)
    for g in grads:
        p.grad = g.clone()
        opt.step()
    return p.detach(), opt


def test_muon_rejects_non_matrices_and_bad_adjust():
    with pytest.raises(ValueError):
        ex.Muon([nn.Parameter(torch.zeros(5))])
    with pytest.raises(ValueError):
        ex.Muon([nn.Parameter(torch.zeros(2, 3, 4))])
    with pytest.raises(ValueError):
        ex.Muon([nn.Parameter(torch.zeros(3, 4))], adjust="spectral")


@pytest.mark.parametrize("nesterov", [True, False])
@pytest.mark.parametrize("adjust, shape, scale", [
    ("match_rms_adamw", (8, 32), 0.2 * math.sqrt(32)),
    ("original", (32, 8), 2.0),
    ("original", (8, 32), 1.0),
    (None, (12, 12), 1.0),
])
def test_muon_matches_reference_over_several_steps(nesterov, adjust, shape, scale):
    g = torch.Generator().manual_seed(0)
    W0 = torch.randn(*shape, generator=g, dtype=torch.float64)
    grads = [torch.randn(*shape, generator=g, dtype=torch.float64) for _ in range(4)]
    W, opt = _run_muon(W0, grads, lr=0.05, momentum=0.9, nesterov=nesterov, weight_decay=0.1, adjust=adjust)
    W_ref, M_ref = _muon_reference(W0, grads, 0.05, 0.9, nesterov, 0.1, scale)
    assert torch.allclose(W, W_ref, atol=1e-9), \
        "W <- W (1 - lr wd) - lr scale NS(U); check momentum, Nesterov, scale and where weight decay goes"
    assert torch.allclose(next(iter(opt.state.values()))["momentum_buffer"], M_ref, atol=1e-12), \
        "state['momentum_buffer'] holds M = mu M + g"


@pytest.mark.parametrize("shape", [(8, 32), (32, 8)])
def test_muon_update_rms_is_0p2(shape):
    # With an exact orthogonalization (classic quintic, 40 steps) Lemma 1 says RMS(U V^T) = 1/sqrt(max(A, B)).
    g = torch.randn(*shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    W, _ = _run_muon(torch.zeros(*shape, dtype=torch.float64), [g], lr=1.0, ns_steps=40, ns_coeffs=(2.0, -1.5, 0.5))
    rms = W.square().mean().sqrt().item()
    assert math.isclose(rms, 0.2, rel_tol=1e-6), f"match_rms_adamw scales the update to RMS 0.2, got {rms:.4f}"


def test_muon_zero_gradient_only_decays_and_none_gradient_is_skipped():
    W0 = torch.randn(6, 10, generator=torch.Generator().manual_seed(2))
    p, q = nn.Parameter(W0.clone()), nn.Parameter(W0.clone())
    opt = ex.Muon([p, q], lr=0.1, weight_decay=0.5)
    p.grad = torch.zeros_like(p)
    opt.step()
    assert torch.allclose(p.detach(), W0 * (1 - 0.1 * 0.5), atol=1e-7), "zero gradient: the weight only decays"
    assert torch.equal(q.detach(), W0) and q not in opt.state, "a parameter without .grad is left alone"


def test_muon_agrees_with_torch_optim_muon():
    g = torch.Generator().manual_seed(3)
    W0 = torch.randn(64, 128, generator=g) * 0.02
    grads = [torch.randn(64, 128, generator=g) for _ in range(3)]
    mine, _ = _run_muon(W0, grads, lr=0.02, momentum=0.95, nesterov=True, weight_decay=0.1)
    p = nn.Parameter(W0.clone())
    ref = torch.optim.Muon([p], lr=0.02, momentum=0.95, nesterov=True, weight_decay=0.1,
                           adjust_lr_fn="match_rms_adamw")
    for gr in grads:
        p.grad = gr.clone()
        ref.step()
    d_mine, d_ref = (mine - W0).flatten(), (p.detach() - W0).flatten()
    rel = ((d_mine - d_ref).norm() / d_ref.norm()).item()
    cos = F.cosine_similarity(d_mine, d_ref, dim=0).item()
    assert rel < 3e-2 and cos > 0.999, f"PyTorch's Muon runs NS in bf16, so allow ~1%: rel {rel:.4f}, cos {cos:.5f}"


def test_muon_reads_lr_and_decay_from_each_group_at_every_step():
    # A scheduler writes group["lr"] between steps, and groups can override lr and weight_decay.
    g = torch.Generator().manual_seed(4)
    W0, V0 = (torch.randn(*s, generator=g, dtype=torch.float64) for s in [(8, 16), (16, 8)])
    gw = [torch.randn(8, 16, generator=g, dtype=torch.float64) for _ in range(3)]
    gv = [torch.randn(16, 8, generator=g, dtype=torch.float64) for _ in range(3)]
    p, q = nn.Parameter(W0.clone()), nn.Parameter(V0.clone())
    opt = ex.Muon([{"params": [p]}, {"params": [q], "lr": 0.01, "weight_decay": 0.5}],
                  lr=0.05, momentum=0.9, weight_decay=0.1, adjust="original")
    lrs = [0.05, 0.02, 0.005]
    for t in range(3):
        opt.param_groups[0]["lr"] = lrs[t]
        p.grad, q.grad = gw[t].clone(), gv[t].clone()
        opt.step()
    W_ref, _ = _muon_reference(W0, gw, lrs, 0.9, True, 0.1, 1.0)
    V_ref, _ = _muon_reference(V0, gv, 0.01, 0.9, True, 0.5, math.sqrt(2.0))   # original: sqrt(max(1, 16/8))
    assert torch.allclose(p.detach(), W_ref, atol=1e-9), "read lr from the param group at every step, not from defaults"
    assert torch.allclose(q.detach(), V_ref, atol=1e-9), "each param group's own lr and weight_decay apply"


# ---------------------------------------------------------------------------
# Exercise 9: gradient_noise_scale
# ---------------------------------------------------------------------------
def test_gns_hand_example():
    grads = torch.tensor([[1.0], [3.0], [5.0], [7.0]])
    # workers [1, 3] and [5, 7]: |G_small|^2 = (2^2 + 6^2) / 2 = 20, |G_big|^2 = 4^2 = 16
    G2, S, B = ex.gradient_noise_scale(grads, b_small=2)
    assert math.isclose(G2, 12.0) and math.isclose(S, 16.0) and math.isclose(B, 16.0 / 12.0), \
        "eq. A.2 on consecutive workers of b_small rows"
    assert all(isinstance(v, float) for v in (G2, S, B))


def test_gns_b_small_one_is_the_sample_variance():
    x = torch.randn(40, 7, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    G2, S, _ = ex.gradient_noise_scale(x, b_small=1)
    assert math.isclose(S, x.var(dim=0, unbiased=True).sum().item(), rel_tol=1e-10), \
        "with b_small = 1, S is the trace of the (n - 1)-normalized covariance"
    assert math.isclose(G2, x.mean(0).square().sum().item() - S / 40, rel_tol=1e-10), \
        "and |G|^2 is ||mean||^2 minus the variance of the mean"


def test_gns_estimates_are_unbiased():
    g = torch.Generator().manual_seed(1)
    d, n, b, sigma2 = 10, 64, 8, 5.0
    G = torch.zeros(d, dtype=torch.float64)
    G[0] = 1.0                                           # |G|^2 = 1, tr(Sigma) = d * sigma2 = 50
    est = []
    for _ in range(3000):
        x = G + math.sqrt(sigma2) * torch.randn(n, d, generator=g, dtype=torch.float64)
        est.append(ex.gradient_noise_scale(x, b_small=b)[:2])
    G2_mean = sum(e[0] for e in est) / len(est)
    S_mean = sum(e[1] for e in est) / len(est)
    assert abs(G2_mean - 1.0) < 0.08, f"E[|G|^2 estimate] must be |G|^2 = 1, got {G2_mean:.3f}"
    assert abs(S_mean - 50.0) < 1.0, f"E[S estimate] must be tr(Sigma) = 50, got {S_mean:.2f}"


def test_gns_validates_b_small():
    x = torch.randn(12, 3)
    for bad in (0, 5, 12, 13):
        with pytest.raises(ValueError):
            ex.gradient_noise_scale(x, b_small=bad)


# ---------------------------------------------------------------------------
# Exercise 10: save_training_state, load_training_state
# ---------------------------------------------------------------------------
_X = torch.randn(256, 10, generator=torch.Generator().manual_seed(0))
_Y = torch.randn(256, 1, generator=torch.Generator().manual_seed(1))


def _fresh(seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    return model, opt, torch.Generator().manual_seed(seed + 1000)


def _train(model, opt, gen, steps):
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, 256, (16,), generator=gen)   # batch sampling uses the data generator
        loss = F.mse_loss(model(_X[idx]), _Y[idx])          # dropout uses the global RNG
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def test_checkpoint_resume_is_bit_exact(tmp_path):
    model, opt, gen = _fresh(0)
    _train(model, opt, gen, 12)
    straight = [p.detach().clone() for p in model.parameters()]

    model, opt, gen = _fresh(0)
    _train(model, opt, gen, 5)
    ex.save_training_state(tmp_path / "ckpt.pt", model, opt, 5, gen)
    model, opt, gen = _fresh(99)                          # a new process: different init, RNGs and optimizer
    torch.manual_seed(12345)
    step = ex.load_training_state(tmp_path / "ckpt.pt", model, opt, gen)
    assert step == 5, "load returns the saved step"
    _train(model, opt, gen, 7)
    for p, q in zip(model.parameters(), straight):
        assert torch.equal(p.detach(), q), "restore model, optimizer, the data generator AND the global RNG (dropout)"


def test_checkpoint_loads_with_weights_only(tmp_path):
    model, opt, gen = _fresh(1)
    _train(model, opt, gen, 2)
    ex.save_training_state(tmp_path / "c.pt", model, opt, 2, gen)
    ckpt = torch.load(tmp_path / "c.pt", weights_only=True)   # raises on pickled objects
    assert isinstance(ckpt, dict), "store plain containers of tensors and numbers"


def test_checkpoint_save_does_not_consume_randomness(tmp_path):
    model, opt, gen = _fresh(2)
    _train(model, opt, gen, 3)
    rng_before, gen_before = torch.get_rng_state(), gen.get_state()
    ex.save_training_state(tmp_path / "c.pt", model, opt, 3, gen)
    assert torch.equal(torch.get_rng_state(), rng_before) and torch.equal(gen.get_state(), gen_before), \
        "saving must not draw random numbers"


# ---------------------------------------------------------------------------
# Debug drill D1: debug_accum_schedule
# ---------------------------------------------------------------------------
def test_debug_accum_lr_follows_the_schedule_per_optimizer_step():
    X, y = dbg_acc.make_data(n=512)
    _, lrs, _ = dbg_acc.train(X, y, n_steps=60, accum=4)
    assert len(lrs) == 60
    expected = [dbg_acc.lr_schedule(t, 60) for t in range(60)]
    assert all(math.isclose(a, b, rel_tol=1e-9) for a, b in zip(lrs, expected)), \
        "optimizer step t must use lr_schedule(t): advance the scheduler once per optimizer step"


def test_debug_accum_schedule_does_not_depend_on_accum():
    X, y = dbg_acc.make_data(n=512)
    _, lrs1, _ = dbg_acc.train(X, y, n_steps=40, accum=1)
    _, lrs4, _ = dbg_acc.train(X, y, n_steps=40, accum=4)
    assert lrs1 == lrs4, "the same number of optimizer steps must see the same learning rates"


def test_debug_accum_optimizer_steps_with_the_scheduled_lr(monkeypatch):
    # The logged lr is not enough: record the lr in effect at the moment each opt.step() runs.
    used = []

    class RecordingAdamW(torch.optim.AdamW):
        def step(self, closure=None):
            used.append(self.param_groups[0]["lr"])
            return super().step(closure)

    monkeypatch.setattr(torch.optim, "AdamW", RecordingAdamW)
    X, y = dbg_acc.make_data(n=512)
    dbg_acc.train(X, y, n_steps=40, accum=4)
    expected = [dbg_acc.lr_schedule(t, 40) for t in range(40)]
    assert len(used) == 40, "one optimizer step per accum microbatches"
    assert all(math.isclose(a, b, rel_tol=1e-9) for a, b in zip(used, expected)), \
        "optimizer step t must run with lr_schedule(t): call sched.step() after opt.step(), once per optimizer step"


def test_debug_accum_bigger_batch_trains_better():
    X, y = dbg_acc.make_data()
    _, _, losses = dbg_acc.train(X, y, accum=4)
    assert losses[-1] < 0.059, f"accum=4 should reach loss < 0.059 (the fixed run gets ~0.053), got {losses[-1]:.4f}"


# ---------------------------------------------------------------------------
# Debug drill D2: debug_bf16_master
# ---------------------------------------------------------------------------
def _fp32_reference(X, y, n_steps=400, seed=0):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(X.shape[1], 64), nn.GELU(), nn.Linear(64, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    for step in range(n_steps):
        for group in opt.param_groups:
            group["lr"] = dbg_bf16.lr_at(step, n_steps)
        loss = torch.mean((model(X) - y) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return loss.item()


def test_debug_bf16_final_loss_matches_float32():
    X, y = dbg_bf16.make_data()
    _, losses = dbg_bf16.train(X, y)
    ref = _fp32_reference(X, y)
    assert losses[-1] < 1.3 * ref, \
        f"mixed precision should land within 30% of float32 ({ref:.5f}), got {losses[-1]:.5f}"


def test_debug_bf16_small_updates_are_not_lost():
    X, y = dbg_bf16.make_data()
    m0, _ = dbg_bf16.train(X, y, n_steps=0)
    w0 = torch.cat([p.detach().float().flatten() for p in m0.parameters()])
    m1, _ = dbg_bf16.train(X, y, n_steps=50, lr_scale=0.01)   # peak lr 1e-4
    w1 = torch.cat([p.detach().float().flatten() for p in m1.parameters()])
    changed = (w1 != w0).float().mean().item()
    assert changed > 0.9, f"with lr 1e-4 every weight should move, but only {changed:.0%} did: where do updates land?"
