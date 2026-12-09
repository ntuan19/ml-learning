"""Tests for Week 5: run `pytest weeks/w05 -q`, or one exercise with `-k <name>`.

References used: PyTorch built-ins (F.conv2d, F.conv_transpose2d, F.cross_entropy,
torch.optim.AdamW / Adam, nn.BatchNorm2d, autograd), the airbench whitening code,
the parameter counts of He et al. (2016) Table 6, and small cases you can check by
hand. Every test fails against the blank stubs and the buggy debug files; see
`python check.py --verify weeks/w05`.
"""
import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from mlgrade import load

ex = load(__file__)
dbg_eval = load(__file__, "debug_eval_mode")
dbg_lr = load(__file__, "debug_lr_schedule")


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _t(a) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a), dtype=torch.float64)


# ---------------------------------------------------------------------------
# Exercise 1: receptive_field
# ---------------------------------------------------------------------------
def test_receptive_field_three_3x3_convs_see_7x7():
    out, rf, jump = ex.receptive_field([(3, 1, 1, 1)] * 3, 32)
    assert (out, rf, jump) == (32, 7, 1), "three stacked 3x3 convs (padding 1) keep 32x32 and see 7x7"


def test_receptive_field_resnet_stem():
    # 7x7 stride-2 conv (padding 3), then 3x3 stride-2 max-pool (padding 1), on 224x224
    out, rf, jump = ex.receptive_field([(7, 2, 3, 1), (3, 2, 1, 1)], 224)
    assert (out, rf, jump) == (56, 11, 4), "ResNet stem: 224 -> 112 -> 56, rf 7 + 2*2 = 11, jump 2*2 = 4"


def test_receptive_field_airbench_feature_map_sizes():
    whiten, conv, pool2 = (2, 1, 0, 1), (3, 1, 1, 1), (2, 2, 0, 1)
    sizes, layers = [], [whiten]
    sizes.append(ex.receptive_field(layers, 32)[0])
    for _ in range(3):                      # ConvGroup = conv, pool, conv
        layers += [conv, pool2, conv]
        sizes.append(ex.receptive_field(layers, 32)[0])
    final = ex.receptive_field(layers + [(3, 3, 0, 1)], 32)
    assert sizes == [31, 15, 7, 3], "airbench maps are 31 -> 15 -> 7 -> 3 (paper §3.1)"
    assert final == (1, 67, 24), "the final 3x3 max-pool sees a 67-pixel window (wider than the 32-pixel image)"


@pytest.mark.parametrize("layers,in_size", [
    ([(3, 1, 1, 1), (3, 2, 1, 1), (5, 1, 2, 1)], 17),
    ([(3, 1, 2, 2), (3, 2, 0, 3), (1, 1, 0, 1)], 33),
    ([(4, 3, 1, 1), (2, 2, 0, 1), (3, 1, 3, 2)], 40),
], ids=["pad-stride", "dilation", "odd-strides"])
def test_receptive_field_output_size_matches_torch(layers, in_size):
    net = nn.Sequential(*[nn.Conv2d(1, 1, k, stride=s, padding=p, dilation=d) for k, s, p, d in layers])
    with torch.no_grad():
        expected = net(torch.zeros(1, 1, in_size, in_size)).shape[-1]
    assert ex.receptive_field(layers, in_size)[0] == expected, "out = floor((n + 2p - d(k-1) - 1)/s) + 1"


def test_receptive_field_matches_the_gradient_footprint():
    layers = [(3, 1, 0, 1), (3, 2, 0, 1), (3, 1, 0, 2), (2, 2, 0, 1), (3, 1, 0, 1)]
    mods = []
    for k, s, _, d in layers:
        c = nn.Conv2d(1, 1, k, stride=s, dilation=d, bias=False)
        nn.init.ones_(c.weight)                       # positive weights: no cancellation in the gradient
        mods.append(c)
    net = nn.Sequential(*mods).double()
    x = torch.zeros(1, 1, 96, 96, dtype=torch.float64, requires_grad=True)
    out = net(x)
    n_out, rf, jump = ex.receptive_field(layers, 96)
    assert out.shape[-1] == n_out
    cols = []
    for j in (n_out // 2, n_out // 2 + 1):
        g, = torch.autograd.grad(out[0, 0, n_out // 2, j], x, retain_graph=True)
        nz = torch.nonzero(g[0, 0].abs().sum(0)).flatten()
        cols.append((int(nz.min()), int(nz.max())))
    assert cols[0][1] - cols[0][0] + 1 == rf, "rf = width of the input region one output unit depends on"
    assert cols[1][0] - cols[0][0] == jump, "jump = shift of that region between neighbouring output units"


def test_receptive_field_rejects_inputs_that_are_too_small():
    with pytest.raises(ValueError):
        ex.receptive_field([(3, 1, 0, 1), (3, 1, 0, 1)], 4)    # 4 -> 2 -> 0


# ---------------------------------------------------------------------------
# Exercise 2: label_smoothing_cross_entropy
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("smoothing", [0.0, 0.1, 0.2])
def test_label_smoothing_matches_torch(smoothing):
    g = torch.Generator().manual_seed(1)
    z, y = torch.randn(16, 10, generator=g, dtype=torch.float64), torch.randint(0, 10, (16,), generator=g)
    ref = F.cross_entropy(z, y, label_smoothing=smoothing)
    out = ex.label_smoothing_cross_entropy(z, y, smoothing)
    assert out.dim() == 0 and torch.allclose(out, ref, atol=1e-12), (
        "q = (1 - s) onehot + s / K over ALL K classes (PyTorch's convention)")


def test_label_smoothing_gradient_is_softmax_minus_target():
    g = torch.Generator().manual_seed(2)
    z = torch.randn(8, 5, generator=g, dtype=torch.float64, requires_grad=True)
    y = torch.randint(0, 5, (8,), generator=g)
    ex.label_smoothing_cross_entropy(z, y, 0.2).backward()
    q = torch.full((8, 5), 0.2 / 5, dtype=torch.float64)
    q[torch.arange(8), y] += 0.8
    assert torch.allclose(z.grad, (torch.softmax(z.detach(), 1) - q) / 8, atol=1e-12)


def test_label_smoothing_is_stable_for_huge_logits():
    z = torch.tensor([[1e4, 0.0, -1e4], [-1e4, 1e4, 1e4]], dtype=torch.float64)
    y = torch.tensor([2, 0])
    out = ex.label_smoothing_cross_entropy(z, y, 0.1)
    assert torch.isfinite(out), "use logsumexp: exp(1e4) overflows"
    assert torch.allclose(out, F.cross_entropy(z, y, label_smoothing=0.1), rtol=1e-12)


def test_label_smoothing_minimum_is_the_entropy_of_the_target():
    s, k = 0.2, 4
    q = torch.full((1, k), s / k, dtype=torch.float64)
    q[0, 1] += 1 - s
    z = torch.log(q).requires_grad_(True)              # softmax(log q) = q
    loss = ex.label_smoothing_cross_entropy(z, torch.tensor([1]), s)
    loss.backward()
    entropy = -(q * q.log()).sum()
    assert torch.allclose(loss, entropy, atol=1e-12), "min over logits of CE(q, softmax) is H(q), at softmax = q"
    assert z.grad.abs().max() < 1e-12, "the gradient vanishes at the optimum: smoothing caps the logit gap"
    sharper = torch.tensor([[0.0, 50.0, 0.0, 0.0]], dtype=torch.float64)
    assert ex.label_smoothing_cross_entropy(sharper, torch.tensor([1]), s) > entropy + 1, (
        "an over-confident prediction is penalized under smoothing")


def test_label_smoothing_keeps_dtype_and_is_shift_invariant():
    g = torch.Generator().manual_seed(3)
    z, y = torch.randn(6, 3, generator=g), torch.randint(0, 3, (6,), generator=g)
    a = ex.label_smoothing_cross_entropy(z, y, 0.1)
    b = ex.label_smoothing_cross_entropy(z + 100.0, y, 0.1)
    assert a.dtype == torch.float32
    assert torch.allclose(a, b, atol=1e-4), "adding a constant to every logit of a row changes nothing"


# ---------------------------------------------------------------------------
# Exercise 3: warmup_cosine_lr
# ---------------------------------------------------------------------------
def test_warmup_cosine_hand_values():
    lr = ex.warmup_cosine_lr(np.arange(10), 10, 1.0, 3, 0.1)
    c = lambda p: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))
    expected = [1 / 3, 2 / 3, 1.0] + [c(i / 6) for i in range(7)]
    assert isinstance(lr, np.ndarray) and lr.shape == (10,)
    assert np.allclose(lr, expected, atol=1e-12)


def test_warmup_cosine_endpoints_and_midpoint():
    f = lambda s: ex.warmup_cosine_lr(s, 1001, 3e-3, 100, 3e-5)
    assert isinstance(f(0), float), "an int step returns a Python float"
    assert math.isclose(f(0), 3e-5) and math.isclose(f(99), 3e-3), "warmup: peak * (step + 1) / warmup_steps"
    assert math.isclose(f(100), 3e-3), "the first decay step runs at the peak"
    assert math.isclose(f(1000), 3e-5), "the last step runs at exactly final_lr"
    assert math.isclose(f(550), (3e-3 + 3e-5) / 2), "halfway through the decay: the mean of peak and final"


def test_warmup_cosine_is_monotone_in_each_phase():
    lr = ex.warmup_cosine_lr(np.arange(500), 500, 1.0, 50, 0.0)
    assert np.all(np.diff(lr[:51]) >= 0) and np.all(np.diff(lr[50:]) <= 1e-15), "up during warmup, then down"
    assert lr.max() == pytest.approx(1.0) and lr.min() >= 0.0


def test_warmup_cosine_without_warmup_starts_at_peak():
    lr = ex.warmup_cosine_lr(np.array([0, 5, 9]), 10, 2.0, 0, 0.0)
    assert np.allclose(lr, [2.0, 2.0 * 0.5 * (1 + math.cos(math.pi * 5 / 9)), 0.0])


def test_warmup_cosine_rejects_steps_outside_the_run():
    with pytest.raises(ValueError):
        ex.warmup_cosine_lr(10, 10, 1.0, 2)
    with pytest.raises(ValueError):
        ex.warmup_cosine_lr(np.array([0, -1]), 10, 1.0, 2)


# ---------------------------------------------------------------------------
# Exercise 4: fold_batchnorm
# ---------------------------------------------------------------------------
def _random_bn(bn: nn.Module, seed: int) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        bn.running_mean.copy_(torch.randn(bn.num_features, generator=g))
        bn.running_var.copy_(torch.rand(bn.num_features, generator=g) * 2 + 0.1)
        if bn.affine:
            bn.weight.copy_(torch.randn(bn.num_features, generator=g))
            bn.bias.copy_(torch.randn(bn.num_features, generator=g))
    return bn


def test_fold_batchnorm_conv_matches_eval_mode():
    torch.manual_seed(4)
    conv = nn.Conv2d(3, 8, 3, padding=1).double()
    bn = _random_bn(nn.BatchNorm2d(8, eps=1e-3).double(), 5)
    model = nn.Sequential(conv, bn).eval()
    x = torch.randn(4, 3, 9, 9, dtype=torch.float64)
    w, b = ex.fold_batchnorm(conv.weight, conv.bias, bn.weight, bn.bias, bn.running_mean, bn.running_var, bn.eps)
    assert w.shape == conv.weight.shape and b.shape == (8,)
    with torch.no_grad():
        assert torch.allclose(F.conv2d(x, w, b, padding=1), model(x), atol=1e-12), (
            "W' = W * gamma/sqrt(var + eps) per output channel; b' = (b - mean) * that + beta")


def test_fold_batchnorm_linear_layer():
    torch.manual_seed(6)
    lin = nn.Linear(5, 7).double()
    bn = _random_bn(nn.BatchNorm1d(7).double(), 7)
    x = torch.randn(10, 5, dtype=torch.float64)
    w, b = ex.fold_batchnorm(lin.weight, lin.bias, bn.weight, bn.bias, bn.running_mean, bn.running_var, bn.eps)
    with torch.no_grad():
        assert torch.allclose(F.linear(x, w, b), nn.Sequential(lin, bn).eval()(x), atol=1e-12)


def test_fold_batchnorm_without_conv_bias_or_affine():
    torch.manual_seed(8)
    conv = nn.Conv2d(2, 4, 1, bias=False).double()
    bn = _random_bn(nn.BatchNorm2d(4, affine=False).double(), 9)
    x = torch.randn(2, 2, 3, 3, dtype=torch.float64)
    w, b = ex.fold_batchnorm(conv.weight, None, None, None, bn.running_mean, bn.running_var, bn.eps)
    with torch.no_grad():
        assert torch.allclose(F.conv2d(x, w, b), nn.Sequential(conv, bn).eval()(x), atol=1e-12), (
            "bias None means zeros; gamma/beta None means ones/zeros")


def test_fold_batchnorm_does_not_modify_its_inputs():
    torch.manual_seed(10)
    conv, bn = nn.Conv2d(3, 4, 3), _random_bn(nn.BatchNorm2d(4), 11)
    before = [t.detach().clone() for t in (conv.weight, conv.bias, bn.weight, bn.bias, bn.running_mean, bn.running_var)]
    w, b = ex.fold_batchnorm(conv.weight.detach(), conv.bias.detach(), bn.weight.detach(), bn.bias.detach(),
                             bn.running_mean, bn.running_var, bn.eps)
    after = (conv.weight, conv.bias, bn.weight, bn.bias, bn.running_mean, bn.running_var)
    assert all(torch.equal(a, c) for a, c in zip(before, after)), "never fold in place"
    assert w.dtype == torch.float32 and b.dtype == torch.float32


# ---------------------------------------------------------------------------
# Exercise 5: crop_flip
# ---------------------------------------------------------------------------
def _crop_flip_ref(images, shifts, flips, pad):
    h, w = images.shape[-2:]
    out = []
    for img, (dy, dx), f in zip(images, shifts.tolist(), flips.tolist()):
        p = F.pad(img[None].double(), (pad,) * 4, mode="reflect")[0]
        crop = p[:, pad + dy:pad + dy + h, pad + dx:pad + dx + w]
        out.append(crop.flip(-1) if f else crop)
    return torch.stack(out).to(images.dtype)


def test_crop_flip_matches_per_image_reference():
    g = torch.Generator().manual_seed(12)
    images = torch.randn(32, 3, 8, 10, generator=g)
    shifts = torch.randint(-2, 3, (32, 2), generator=g)
    flips = torch.rand(32, generator=g) < 0.5
    out = ex.crop_flip(images, shifts, flips, 2)
    assert out.shape == images.shape and out.dtype == images.dtype
    assert torch.equal(out, _crop_flip_ref(images, shifts, flips, 2)), "reflect padding (no edge repeat), crop, then flip"


def test_crop_flip_zero_shift_is_identity_or_pure_flip():
    images = torch.randn(4, 2, 5, 5)
    zero = torch.zeros(4, 2, dtype=torch.long)
    assert torch.equal(ex.crop_flip(images, zero, torch.zeros(4, dtype=torch.bool), 3), images)
    flips = torch.tensor([True, False, True, False])
    out = ex.crop_flip(images, zero, flips, 0)
    assert torch.equal(out, torch.where(flips.view(-1, 1, 1, 1), images.flip(-1), images))


def test_crop_flip_mirrors_left_right_not_up_down():
    img = torch.arange(12.0).reshape(1, 1, 3, 4)
    out = ex.crop_flip(img, torch.zeros(1, 2, dtype=torch.long), torch.tensor([True]), 1)
    assert torch.equal(out[0, 0, 0], torch.tensor([3.0, 2.0, 1.0, 0.0])), "horizontal flip = reverse the last axis"


def test_crop_flip_extreme_shift_uses_reflection():
    img = torch.arange(5.0).reshape(1, 1, 1, 5).expand(1, 1, 5, 5).contiguous()
    out = ex.crop_flip(img, torch.tensor([[0, 2]]), torch.tensor([False]), 2)
    assert torch.equal(out[0, 0, 0], torch.tensor([2.0, 3.0, 4.0, 3.0, 2.0])), (
        "shift right by 2 with reflect padding: ... 3 4 | 3 2 (the edge pixel is not repeated)")


def test_crop_flip_works_on_uint8_and_checks_shifts():
    g = torch.Generator().manual_seed(13)
    images = torch.randint(0, 256, (6, 3, 7, 7), generator=g, dtype=torch.uint8)
    shifts = torch.randint(-3, 4, (6, 2), generator=g)
    flips = torch.rand(6, generator=g) < 0.5
    out = ex.crop_flip(images, shifts, flips, 3)
    assert out.dtype == torch.uint8 and torch.equal(out, _crop_flip_ref(images, shifts, flips, 3))
    with pytest.raises(ValueError):
        ex.crop_flip(images, shifts.clamp(-3, 3) * 2, flips, 3)


# ---------------------------------------------------------------------------
# Exercise 6: AdamW
# ---------------------------------------------------------------------------
def _toy_problem(seed=14):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 3)).double()
    x = torch.randn(64, 4, dtype=torch.float64)
    y = torch.randint(0, 3, (64,))
    return net, x, y


def _trajectory(make_opt, steps=25, loss_scale=1.0, lr_change=None):
    net, x, y = _toy_problem()
    opt = make_opt(net.parameters())
    for t in range(steps):
        if lr_change and t == lr_change[0]:
            if hasattr(opt, "param_groups"):
                for grp in opt.param_groups:
                    grp["lr"] = lr_change[1]
            else:
                opt.lr = lr_change[1]
        opt.zero_grad()
        (loss_scale * F.cross_entropy(net(x), y)).backward()
        opt.step()
    return torch.cat([p.detach().flatten() for p in net.parameters()])


def test_adamw_matches_torch_adamw():
    mine = _trajectory(lambda p: ex.AdamW(p, lr=1e-2, betas=(0.9, 0.99), weight_decay=0.1))
    ref = _trajectory(lambda p: torch.optim.AdamW(p, lr=1e-2, betas=(0.9, 0.99), weight_decay=0.1))
    assert torch.allclose(mine, ref, atol=1e-10), "decay p by (1 - lr * wd), then the bias-corrected Adam step"


def test_adam_with_l2_matches_torch_adam():
    mine = _trajectory(lambda p: ex.AdamW(p, lr=1e-2, weight_decay=0.1, decoupled=False))
    ref = _trajectory(lambda p: torch.optim.Adam(p, lr=1e-2, weight_decay=0.1))
    assert torch.allclose(mine, ref, atol=1e-10), "L2: add wd * p to the gradient before the moments"
    decoupled = _trajectory(lambda p: ex.AdamW(p, lr=1e-2, weight_decay=0.1))
    assert (mine - decoupled).abs().max() > 1e-3, "L2 and decoupled decay must give different trajectories"


def test_adamw_first_step_moves_every_coordinate_by_lr():
    p = torch.tensor([1.0, -2.0, 3.0, 1e-3], dtype=torch.float64, requires_grad=True)
    opt = ex.AdamW([p], lr=0.01, weight_decay=0.0, eps=1e-12)
    p.grad = torch.tensor([1e-4, 5.0, -300.0, 2.0], dtype=torch.float64)
    opt.step()
    step = p.detach() - torch.tensor([1.0, -2.0, 3.0, 1e-3], dtype=torch.float64)
    assert torch.allclose(step, -0.01 * torch.sign(p.grad), atol=1e-9), (
        "with bias correction the first step is lr * g / |g|; without it, it is ~3.2x larger")


def test_adamw_decays_weights_exactly_when_the_gradient_is_zero():
    p = torch.tensor([2.0, -4.0], dtype=torch.float64, requires_grad=True)
    opt = ex.AdamW([p], lr=0.1, weight_decay=0.5)
    for _ in range(10):
        p.grad = torch.zeros_like(p)
        opt.step()
    assert torch.allclose(p.detach(), torch.tensor([2.0, -4.0], dtype=torch.float64) * 0.95 ** 10, atol=1e-12), (
        "decoupled decay shrinks p by (1 - lr * wd) per step, independent of the (zero) gradient")


def test_adamw_is_invariant_to_the_loss_scale():
    a = _trajectory(lambda p: ex.AdamW(p, lr=1e-2, weight_decay=0.0, eps=1e-14))
    b = _trajectory(lambda p: ex.AdamW(p, lr=1e-2, weight_decay=0.0, eps=1e-14), loss_scale=1e4)
    assert torch.allclose(a, b, atol=1e-8), "m / sqrt(v) cancels any constant factor on the gradient"


def test_adamw_lr_changes_skips_missing_grads_and_zero_grad():
    mine = _trajectory(lambda p: ex.AdamW(p, lr=1e-2, weight_decay=0.05), lr_change=(10, 3e-3))
    ref = _trajectory(lambda p: torch.optim.AdamW(p, lr=1e-2, weight_decay=0.05), lr_change=(10, 3e-3))
    assert torch.allclose(mine, ref, atol=1e-10), "opt.lr set between steps must take effect"
    a = torch.ones(3, requires_grad=True)
    b = torch.ones(3, requires_grad=True)
    opt = ex.AdamW([a, b], lr=0.1, weight_decay=0.1)
    a.grad = torch.ones(3)
    opt.step()
    assert torch.equal(b.detach(), torch.ones(3)), "a parameter with grad None is skipped (no decay either)"
    opt.zero_grad()
    assert a.grad is None and b.grad is None


def test_adamw_bias_correction_counts_each_parameters_own_steps():
    def run(make_opt):
        torch.manual_seed(25)
        a = torch.randn(4, dtype=torch.float64, requires_grad=True)
        b = torch.randn(3, dtype=torch.float64, requires_grad=True)
        opt = make_opt([a, b])
        for t in range(8):
            opt.zero_grad()
            loss = (a ** 2).sum() + ((b ** 3).sum() if t >= 3 else 0.0)   # b gets no grad for 3 steps
            loss.backward()
            opt.step()
        return torch.cat([a.detach(), b.detach()])
    mine = run(lambda p: ex.AdamW(p, lr=0.05, weight_decay=0.1))
    ref = run(lambda p: torch.optim.AdamW(p, lr=0.05, weight_decay=0.1))
    assert torch.allclose(mine, ref, atol=1e-10), (
        "t in 1 - beta^t is per parameter: it counts the steps that parameter actually took")


# ---------------------------------------------------------------------------
# Exercise 7: conv2d_im2col
# ---------------------------------------------------------------------------
CONV_CASES = [
    dict(x=(2, 3, 7, 7), w=(4, 3, 3, 3), kw=dict()),
    dict(x=(2, 3, 9, 8), w=(5, 3, 3, 3), kw=dict(stride=2, padding=1)),
    dict(x=(1, 2, 10, 11), w=(3, 2, 3, 5), kw=dict(stride=(2, 1), padding=(1, 2))),
    dict(x=(2, 2, 12, 12), w=(3, 2, 3, 3), kw=dict(dilation=2, padding=2)),
    dict(x=(2, 4, 6, 6), w=(6, 2, 3, 3), kw=dict(groups=2, padding=1)),
    dict(x=(3, 5, 8, 8), w=(5, 1, 3, 3), kw=dict(groups=5, stride=2, padding=1)),
]


@pytest.mark.parametrize("case", CONV_CASES, ids=["basic", "stride-pad", "rect-kernel", "dilation", "groups", "depthwise"])
def test_conv2d_im2col_matches_torch(case):
    rng = _rng(15)
    x, w, b = rng.normal(size=case["x"]), rng.normal(size=case["w"]), rng.normal(size=case["w"][0])
    out = ex.conv2d_im2col(x, w, b, **case["kw"])
    ref = F.conv2d(_t(x), _t(w), _t(b), **case["kw"]).numpy()
    assert out.shape == ref.shape, f"output shape {out.shape} != {ref.shape}"
    assert np.allclose(out, ref, atol=1e-10)


def test_conv2d_im2col_1x1_is_a_channel_matmul_and_bias_is_optional():
    rng = _rng(16)
    x, w = rng.normal(size=(2, 6, 4, 5)), rng.normal(size=(3, 6, 1, 1))
    out = ex.conv2d_im2col(x, w)
    assert np.allclose(out, np.einsum("oc,nchw->nohw", w[:, :, 0, 0], x), atol=1e-12), (
        "a 1x1 conv mixes channels at every pixel independently")


def test_conv2d_im2col_detects_a_flipped_kernel():
    x = np.zeros((1, 1, 3, 3))
    x[0, 0, 0, 0] = 1.0                                     # an impulse in the corner
    w = np.arange(9.0).reshape(1, 1, 3, 3)
    out = ex.conv2d_im2col(x, w, padding=1)
    # cross-correlation: output (i, j) sees x[i-1+u, j-1+v] * w[u, v]; the impulse at (0,0) meets w[1-i, 1-j]
    assert np.allclose(out[0, 0], [[4.0, 3.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), (
        "deep-learning 'convolution' is cross-correlation: do not flip the kernel")


# ---------------------------------------------------------------------------
# Exercise 8: BasicBlock and ResNetCIFAR
# ---------------------------------------------------------------------------
def _n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def test_resnet20_parameter_count():
    n = _n_params(ex.ResNetCIFAR(3))
    assert round(n / 1e6, 2) == 0.27, f"paper Table 6: ResNet-20 has 0.27M parameters, got {n}"
    assert n == 269_722, f"exact count with option-A shortcuts, conv bias off, fc bias on: 269,722, got {n}"


def test_resnet_parameter_counts_follow_table_6():
    for n, paper in [(5, 0.46), (7, 0.66), (9, 0.85)]:
        assert round(_n_params(ex.ResNetCIFAR(n)) / 1e6, 2) == paper, f"ResNet-{6 * n + 2} should have {paper}M"
    assert round(_n_params(ex.ResNetCIFAR(18)) / 1e6, 1) == 1.7, "ResNet-110 has 1.7M parameters"


def test_resnet_has_6n_plus_2_weighted_layers_and_no_conv_bias():
    model = ex.ResNetCIFAR(5)
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert len(convs) == 6 * 5 + 1 and len(linears) == 1, "6n+2 = 32 weighted layers for n = 5"
    assert all(c.bias is None for c in convs), "BN follows every conv, so conv biases are redundant"


def test_resnet_stage_shapes():
    torch.manual_seed(17)
    model = ex.ResNetCIFAR(2)
    shapes = []
    hooks = [m.register_forward_hook(lambda mod, i, o: shapes.append(tuple(o.shape[1:])))
             for m in model.modules() if isinstance(m, ex.BasicBlock)]
    out = model(torch.randn(3, 3, 32, 32))
    for h in hooks:
        h.remove()
    assert out.shape == (3, 10)
    assert shapes == [(16, 32, 32)] * 2 + [(32, 16, 16)] * 2 + [(64, 8, 8)] * 2, (
        "maps {32, 16, 8} with {16, 32, 64} filters; downsample in the first block of stages 2 and 3")
    assert model(torch.randn(2, 3, 40, 40)).shape == (2, 10), "global average pooling makes the head size-agnostic"


def test_basic_block_with_zeroed_residual_is_relu_of_the_shortcut():
    torch.manual_seed(18)
    x = torch.randn(2, 16, 8, 8)
    same = ex.BasicBlock(16, 16, 1)
    down = ex.BasicBlock(16, 32, 2)
    for blk in (same, down):
        nn.init.zeros_(blk.bn2.weight)              # 'zero-init residual': the block starts as the identity path
    expected_down = F.relu(torch.cat([x[:, :, ::2, ::2], torch.zeros(2, 16, 4, 4)], dim=1))
    assert torch.allclose(same(x), F.relu(x), atol=1e-6), "out = relu(F(x) + x) with F(x) = 0"
    assert torch.allclose(down(x), expected_down, atol=1e-6), (
        "option A: subsample by the stride and append zero channels after the existing ones")


def test_basic_block_option_a_shortcut_has_no_parameters():
    blk = ex.BasicBlock(16, 32, 2)
    assert _n_params(blk) == 16 * 32 * 9 + 32 * 32 * 9 + 2 * (2 * 32), "two bias-free convs + two BNs only"
    assert isinstance(blk.conv1, nn.Conv2d) and blk.conv1.stride == (2, 2), "the first conv carries the stride"


def _reference_block(blk, x):
    """relu(bn2(conv2(relu(bn1(conv1(x))))) + option-A shortcut(x)), from the block's own layers."""
    c_in, c_out, s = blk.conv1.in_channels, blk.conv2.out_channels, blk.conv1.stride[0]
    out = blk.bn2(blk.conv2(F.relu(blk.bn1(blk.conv1(x)))))
    short = x if (s == 1 and c_in == c_out) else F.pad(x[:, :, ::s, ::s], (0, 0, 0, 0, 0, c_out - c_in))
    return F.relu(out + short)


def _randomize_bns(model, seed):
    for i, m in enumerate(model.modules()):
        if isinstance(m, nn.BatchNorm2d):
            _random_bn(m, seed + i)
    return model.eval()


@pytest.mark.parametrize("c_in,c_out,stride", [(16, 16, 1), (16, 32, 2)], ids=["identity", "downsample"])
def test_basic_block_forward_matches_its_definition(c_in, c_out, stride):
    torch.manual_seed(26)
    blk = _randomize_bns(ex.BasicBlock(c_in, c_out, stride), 27)
    x = torch.randn(2, c_in, 8, 8)
    with torch.no_grad():
        assert torch.allclose(blk(x), _reference_block(blk, x), atol=1e-5), (
            "out = relu(bn2(conv2(relu(bn1(conv1(x))))) + shortcut(x)): one ReLU inside, one after the add")


def test_resnet_forward_matches_a_functional_reference():
    torch.manual_seed(28)
    model = _randomize_bns(ex.ResNetCIFAR(2), 29)
    blocks = [m for m in model.modules() if isinstance(m, ex.BasicBlock)]
    inside = {id(m) for b in blocks for m in b.modules()}
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d) and id(m) not in inside]
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d) and id(m) not in inside]
    fc = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert len(convs) == len(bns) == len(fc) == 1, "outside the blocks: one stem conv, one stem BN, one linear head"
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        ref = F.relu(bns[0](convs[0](x)))                    # stem: conv, BN, ReLU
        for blk in blocks:
            ref = _reference_block(blk, ref)
        ref = fc[0](ref.mean(dim=(2, 3)))                    # global AVERAGE pooling, then the linear layer
        assert torch.allclose(model(x), ref, atol=1e-4), (
            "stem conv-BN-ReLU, the blocks in order, global average pooling, linear")


# ---------------------------------------------------------------------------
# Exercise 9: patch_whitening_filters
# ---------------------------------------------------------------------------
def _whiten_data(seed=19, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(40, 3, 10, 10, generator=g, dtype=torch.float64)
    mix = torch.tensor([[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.3, 0.5, 0.2]], dtype=torch.float64)
    x = torch.einsum("dc,nchw->ndhw", mix, base) + torch.tensor([0.5, -0.2, 0.1], dtype=torch.float64).view(1, 3, 1, 1)
    x = x + 0.5 * x.roll(1, dims=-1)                 # neighbouring pixels correlate, like real images
    return x.to(dtype)


def _airbench_reference(x, k, eps):
    """airbench94.py get_patches / get_whitening_parameters / init_whitening_conv, in float64."""
    c = x.shape[1]
    patches = x.unfold(2, k, 1).unfold(3, k, 1).transpose(1, 3).reshape(-1, c, k, k).double()
    flat = patches.reshape(len(patches), -1)
    lam, vec = torch.linalg.eigh(flat.T @ flat / len(flat))
    lam, vec = lam.flip(0).view(-1, 1, 1, 1), vec.T.reshape(c * k * k, c, k, k).flip(0)
    return vec / torch.sqrt(lam + eps)


def test_patch_whitening_shape_and_negated_half():
    W = ex.patch_whitening_filters(_whiten_data(), 2)
    assert W.shape == (24, 3, 2, 2), "2 * C * k * k filters for k = 2: 24, as in airbench"
    assert torch.allclose(W[12:], -W[:12]), "the second half is the negation of the first"


def test_patch_whitening_outputs_have_identity_second_moment():
    x = _whiten_data()
    W = ex.patch_whitening_filters(x, 3, eps=1e-12)
    out = F.conv2d(x, W[:27]).permute(0, 2, 3, 1).reshape(-1, 27)
    second = out.T @ out / len(out)
    assert torch.allclose(second, torch.eye(27, dtype=torch.float64), atol=1e-6), (
        "conv outputs must be white: E[o o^T] = I (uncentered, like airbench)")


def test_patch_whitening_matches_airbench_up_to_sign():
    x = _whiten_data(seed=20)
    W = ex.patch_whitening_filters(x, 2, eps=5e-4)[:12].double().reshape(12, -1)
    ref = _airbench_reference(x, 2, 5e-4).reshape(12, -1)
    cos = (W * ref).sum(1) / (W.norm(dim=1) * ref.norm(dim=1))
    assert torch.allclose(cos.abs(), torch.ones(12, dtype=torch.float64), atol=1e-8), (
        "same directions as airbench; uncentered second moment, eigenvalues in decreasing order")
    assert torch.allclose(W.norm(dim=1), ref.norm(dim=1), rtol=1e-8), "scale each filter by 1/sqrt(lam + eps)"


def test_patch_whitening_order_sign_and_dtype():
    W = ex.patch_whitening_filters(_whiten_data(dtype=torch.float32), 2)
    assert W.dtype == torch.float32
    first = W[:12].reshape(12, -1).double()
    norms = first.norm(dim=1)
    assert torch.all(norms[1:] >= norms[:-1] * (1 - 1e-5)), "decreasing eigenvalue = increasing filter norm"
    idx = first.abs().argmax(dim=1)
    assert torch.all(first[torch.arange(12), idx] > 0), "sign rule: the largest-|.| entry of each filter is positive"


def test_patch_whitening_eigendecomposition_runs_in_float64():
    # Smooth, nearly gray images, like real photos: the patch second moment has a condition
    # number of about 2.5e4, and its small eigenvectors are lost in float32.
    g = torch.Generator().manual_seed(30)
    base = torch.randn(40, 3, 10, 10, generator=g, dtype=torch.float64)
    x = base + 0.9 * base.roll(1, -1) + 0.9 * base.roll(1, -2) + 0.8 * base.roll((1, 1), (-2, -1))
    mix = torch.tensor([[1.0, 0.0, 0.0], [0.95, 0.05, 0.0], [0.9, 0.0, 0.05]], dtype=torch.float64)
    x32 = (3 * torch.einsum("dc,nchw->ndhw", mix, x)).float()
    out = ex.patch_whitening_filters(x32, 2, eps=5e-4)[:12].double().reshape(12, -1)
    ref = _airbench_reference(x32.double(), 2, 5e-4).reshape(12, -1)       # the same pixel values, in float64
    ref = ref * torch.sign((out * ref).sum(1, keepdim=True))                # eigenvector signs are arbitrary
    err = ((out - ref).norm(dim=1) / ref.norm(dim=1)).max()
    assert err < 1e-5, f"relative filter error {err:.1e} for float32 input: cast to float64 before eigh"


# ---------------------------------------------------------------------------
# Exercise 10: conv_transpose2d
# ---------------------------------------------------------------------------
CONVT_CASES = [
    dict(y=(2, 4, 5, 5), w=(4, 3, 3, 3), kw=dict()),
    dict(y=(2, 4, 5, 6), w=(4, 2, 3, 3), kw=dict(stride=2, padding=1)),
    dict(y=(1, 3, 4, 4), w=(3, 2, 4, 4), kw=dict(stride=2, padding=1, output_padding=1)),
    dict(y=(2, 2, 3, 5), w=(2, 3, 2, 3), kw=dict(stride=(3, 2), padding=(0, 1))),
]


@pytest.mark.parametrize("case", CONVT_CASES, ids=["basic", "stride-pad", "output-padding", "rect"])
def test_conv_transpose2d_matches_torch(case):
    rng = _rng(21)
    y, w = rng.normal(size=case["y"]), rng.normal(size=case["w"])
    out = ex.conv_transpose2d(y, w, **case["kw"])
    ref = F.conv_transpose2d(_t(y), _t(w), **case["kw"]).numpy()
    assert out.shape == ref.shape, f"H = (Ho - 1) s - 2p + k + output_padding; got {out.shape}, want {ref.shape}"
    assert np.allclose(out, ref, atol=1e-10)


def test_conv_transpose2d_is_the_adjoint_of_conv2d():
    rng = _rng(22)
    x, w = rng.normal(size=(2, 3, 9, 9)), rng.normal(size=(5, 3, 3, 3))
    cx = F.conv2d(_t(x), _t(w), stride=2, padding=1).numpy()
    y = rng.normal(size=cx.shape)
    lhs = float(np.sum(cx * y))
    rhs = float(np.sum(x * ex.conv_transpose2d(y, w, stride=2, padding=1)))
    assert math.isclose(lhs, rhs, rel_tol=1e-10), "<conv(x), y> = <x, conv_transpose(y)> for every x, y"


def test_conv_transpose2d_is_the_input_gradient_of_conv2d():
    rng = _rng(23)
    x = _t(rng.normal(size=(2, 2, 8, 8))).requires_grad_(True)
    w = rng.normal(size=(4, 2, 3, 3))
    out = F.conv2d(x, _t(w), stride=2, padding=1, bias=None)
    g = rng.normal(size=out.shape)
    out.backward(_t(g))
    mine = ex.conv_transpose2d(g, w, stride=2, padding=1, output_padding=1)
    assert np.allclose(mine, x.grad.numpy(), atol=1e-10), "dL/dx of a conv is a transposed conv of dL/dy"


def test_conv_transpose2d_output_padding_restores_the_input_size():
    rng = _rng(24)
    w = rng.normal(size=(8, 3, 3, 3))
    y = rng.normal(size=(1, 8, 16, 16))                      # what a stride-2, padding-1 conv makes of 32x32
    assert ex.conv_transpose2d(y, w, stride=2, padding=1).shape[-2:] == (31, 31)
    assert ex.conv_transpose2d(y, w, stride=2, padding=1, output_padding=1).shape[-2:] == (32, 32), (
        "stride 2 maps both 31 and 32 to 16: output_padding picks 32")


# ---------------------------------------------------------------------------
# Debug drill D1: debug_eval_mode.py
# ---------------------------------------------------------------------------
def _eval_reference(model, x):
    was = model.training
    model.eval()
    with torch.no_grad():
        out = model(x)
    model.train(was)
    return out


def test_debug_eval_mode_logits_do_not_depend_on_batch_size():
    model = dbg_eval.make_model()
    x, _ = dbg_eval.make_data(64, seed=2)
    a = dbg_eval.predict(model, x, batch_size=64)
    b = dbg_eval.predict(model, x, batch_size=1)
    c = dbg_eval.predict(model, x, batch_size=7)
    assert torch.allclose(a, b, atol=1e-5) and torch.allclose(a, c, atol=1e-5), (
        "an image's logits must not depend on which other images share its batch")


def test_debug_eval_mode_matches_eval_mode_reference():
    model = dbg_eval.make_model()
    x, _ = dbg_eval.make_data(32, seed=3)
    assert torch.allclose(dbg_eval.predict(model, x), _eval_reference(model, x), atol=1e-6)


def test_debug_eval_mode_does_not_touch_running_statistics():
    model = dbg_eval.make_model()
    x, _ = dbg_eval.make_data(64, seed=4)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    dbg_eval.predict(model, x)
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before), (
        "evaluation must not update BatchNorm's running mean/var (or anything else)")


def test_debug_eval_mode_restores_the_training_flag():
    model = dbg_eval.make_model()
    x, _ = dbg_eval.make_data(16, seed=5)
    model.train()
    out = dbg_eval.predict(model, x)
    assert model.training, "predict must put the model back in train mode if it found it there"
    assert torch.allclose(out, _eval_reference(model, x), atol=1e-6)
    model.eval()
    dbg_eval.predict(model, x)
    assert not model.training


def test_debug_eval_mode_accuracy_at_batch_size_one():
    x_tr, y_tr = dbg_eval.make_data(256, seed=0)
    x_va, y_va = dbg_eval.make_data(200, seed=1)
    model = dbg_eval.train(dbg_eval.make_model(), x_tr, y_tr, steps=40)
    acc = dbg_eval.accuracy(model, x_va, y_va, batch_size=1)
    assert acc >= 0.9, f"accuracy {acc:.3f} at batch size 1: a trained model should not depend on the batch"


# ---------------------------------------------------------------------------
# Debug drill D2: debug_lr_schedule.py
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def lr_run():
    torch.manual_seed(0)
    return dbg_lr.train()


def test_debug_lr_schedule_follows_warmup_cosine(lr_run):
    _, lrs, _ = lr_run
    total = 10 * math.ceil(512 / 32)
    warm = int(0.1 * total)
    expected = [0.4 * dbg_lr.lr_factor(s, total, warm, 0.01) for s in range(total)]
    assert len(lrs) == total
    assert np.allclose(lrs, expected, rtol=1e-9), "the schedule must be defined in optimizer steps"


def test_debug_lr_schedule_has_one_peak(lr_run):
    _, lrs, _ = lr_run
    top = int(np.argmax(lrs))
    assert np.all(np.diff(lrs[top:]) <= 1e-12), "after the warmup peak the LR may only go down"
    assert top < len(lrs) // 5, "the peak comes at the end of the warmup (10% of the run)"


def test_debug_lr_schedule_ends_at_the_final_lr(lr_run):
    _, lrs, _ = lr_run
    assert math.isclose(lrs[-1], 0.4 * 0.01, rel_tol=1e-6), f"last-step LR {lrs[-1]:.4f}, want 0.0040"


def test_debug_lr_schedule_final_epoch_loss(lr_run):
    _, _, losses = lr_run
    last = float(np.mean(losses[-16:]))
    assert last < 0.27, f"mean loss over the last epoch {last:.3f}: the LR never annealed"
