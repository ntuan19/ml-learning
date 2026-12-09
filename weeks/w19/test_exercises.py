"""Tests for Week 19: run `pytest weeks/w19 -q`, or one exercise with `-k <name>`.

References used: nn.Conv2d (patch embedding), a small reference ViT built from
torch modules (parameter count) with torch.utils.flop_counter (FLOPs),
F.interpolate, F.cross_entropy, F.binary_cross_entropy_with_logits, PyTorch
autograd in float64, slow reference loops, and small cases you can check by hand.
Every test fails against the blank stubs and the buggy debug files; see
`python check.py --verify weeks/w19`.
"""
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode

from mlgrade import load

ex = load(__file__)
dbg_zs = load(__file__, "debug_zero_shot")
dbg_cap = load(__file__, "debug_caption_labels")

D64 = torch.float64


def _g(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _randn(*shape, seed=0, dtype=torch.float32):
    return torch.randn(*shape, generator=_g(seed), dtype=dtype)


# ---------------------------------------------------------------------------
# Exercise 1: patchify / unpatchify
# ---------------------------------------------------------------------------
def test_patchify_shape_and_patch_count():
    x = _randn(2, 3, 32, 48)
    p = ex.patchify(x, 16)
    assert p.shape == (2, 6, 768), "N = (H/P)(W/P) = 2 * 3 patches, each C*P*P = 768 values"


def test_patchify_matches_strided_conv_patch_embedding():
    torch.manual_seed(1)
    x = _randn(2, 3, 8, 12, seed=1)
    conv = nn.Conv2d(3, 5, kernel_size=4, stride=4)
    ref = conv(x).flatten(2).transpose(1, 2)                         # (B, N, D)
    out = ex.patchify(x, 4) @ conv.weight.reshape(5, -1).T + conv.bias
    assert torch.allclose(out, ref, atol=1e-5), (
        "a ViT patch embedding is a conv with kernel = stride = P: flatten each patch in "
        "(C, P, P) order and order patches row-major"
    )


def test_patchify_row_major_patch_order_on_a_wide_image():
    x = torch.arange(1 * 1 * 4 * 6, dtype=torch.float32).reshape(1, 1, 4, 6)
    p = ex.patchify(x, 2)                                             # grid (2, 3)
    assert p.shape == (1, 6, 4)
    assert torch.equal(p[0, 1], x[0, 0, 0:2, 2:4].reshape(-1)), "patch 1 is grid row 0, column 1"
    assert torch.equal(p[0, 3], x[0, 0, 2:4, 0:2].reshape(-1)), "patch 3 starts grid row 1 (3 patches per row)"


def test_patchify_unpatchify_round_trip_and_bad_size():
    x = _randn(3, 3, 12, 20, seed=2)
    assert torch.equal(ex.unpatchify(ex.patchify(x, 4), 4, (12, 20), channels=3), x)
    with pytest.raises(ValueError):
        ex.patchify(_randn(1, 3, 10, 12), 4)


# ---------------------------------------------------------------------------
# Exercise 2: vit_num_params / vit_forward_flops
# ---------------------------------------------------------------------------
class _Block(nn.Module):
    def __init__(self, D, M, heads):
        super().__init__()
        self.h = heads
        self.ln1, self.qkv, self.proj = nn.LayerNorm(D), nn.Linear(D, 3 * D), nn.Linear(D, D)
        self.ln2, self.fc1, self.fc2 = nn.LayerNorm(D), nn.Linear(D, M), nn.Linear(M, D)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(D // self.h), dim=-1)
        x = x + self.proj((a @ v).transpose(1, 2).reshape(B, T, D))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class _RefViT(nn.Module):
    def __init__(self, img, P, D, L, M, K, C=3, heads=4):
        super().__init__()
        n = (img // P) ** 2
        self.patch = nn.Conv2d(C, D, P, stride=P)
        self.cls = nn.Parameter(torch.zeros(1, 1, D))
        self.pos = nn.Parameter(torch.zeros(1, n + 1, D))
        self.blocks = nn.ModuleList([_Block(D, M, heads) for _ in range(L)])
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, K) if K else nn.Identity()

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1) + self.pos
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x)[:, 0])


CONFIGS = [(32, 8, 64, 2, 128, 10, 3), (48, 16, 32, 3, 96, 0, 3), (28, 7, 48, 1, 192, 5, 1)]


@pytest.mark.parametrize("cfg", CONFIGS, ids=["small", "no-head", "grayscale"])
def test_vit_num_params_matches_a_reference_module(cfg):
    img, P, D, L, M, K, C = cfg
    ref = sum(p.numel() for p in _RefViT(img, P, D, L, M, K, C).parameters())
    got = ex.vit_num_params(img, P, D, L, M, K, channels=C)
    assert isinstance(got, int) and got == ref, f"got {got}, reference module has {ref}"


def test_vit_num_params_vit_base_16_is_86_million():
    n = ex.vit_num_params(224, 16, 768, 12, 3072, 1000)
    assert n == 86_567_656, f"ViT-B/16 (ViT Table 1: 86M) has 86,567,656 parameters with a 1000-way head; got {n:,}"


@pytest.mark.parametrize("cfg", CONFIGS[:2], ids=["small", "no-head"])
def test_vit_forward_flops_match_flop_counter(cfg):
    img, P, D, L, M, K, C = cfg
    model = _RefViT(img, P, D, L, M, K, C)
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        model(torch.zeros(1, C, img, img))
    got = ex.vit_forward_flops(img, P, D, L, M, K, channels=C)
    assert got == counter.get_total_flops(), (
        f"got {got}, torch's FlopCounterMode says {counter.get_total_flops()}: count QK^T and AV "
        "(they grow as T^2), and apply the head to the [class] token only"
    )


def test_vit_forward_flops_vit_base_16_at_224():
    f = ex.vit_forward_flops(224, 16, 768, 12, 3072, 1000)
    assert abs(f / 2 / 1e9 - 17.56) < 0.01, f"ViT-B/16 at 224 px is ~17.6 G multiply-accumulates; got {f / 2e9:.2f}"


# ---------------------------------------------------------------------------
# Exercise 3: interpolate_pos_embed
# ---------------------------------------------------------------------------
def _ref_interp(pos, old, new, n_prefix, mode):
    grid = pos[:, n_prefix:].reshape(1, old[0], old[1], -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=new, mode=mode, align_corners=False)
    return torch.cat([pos[:, :n_prefix], grid.permute(0, 2, 3, 1).reshape(1, new[0] * new[1], -1)], 1)


def test_interpolate_pos_embed_matches_reference_on_non_square_grid():
    pos = _randn(1, 1 + 2 * 3, 8, seed=3)
    out = ex.interpolate_pos_embed(pos, (2, 3), (4, 5))
    assert out.shape == (1, 1 + 20, 8)
    assert torch.allclose(out, _ref_interp(pos, (2, 3), (4, 5), 1, "bicubic"), atol=1e-6)


def test_interpolate_pos_embed_keeps_prefix_tokens_untouched():
    pos = _randn(1, 2 + 3 * 3, 6, seed=4)
    out = ex.interpolate_pos_embed(pos, (3, 3), (6, 6), num_prefix_tokens=2, mode="bilinear")
    assert out.shape == (1, 2 + 36, 6)
    assert torch.equal(out[:, :2], pos[:, :2]), "[class] and register tokens have no grid position"
    assert torch.allclose(out, _ref_interp(pos, (3, 3), (6, 6), 2, "bilinear"), atol=1e-6)


def test_interpolate_pos_embed_rows_stay_rows():
    gh, gw = 3, 4
    r = torch.arange(gh, dtype=torch.float32).repeat_interleave(gw)
    c = torch.arange(gw, dtype=torch.float32).repeat(gh)
    pos = torch.cat([torch.zeros(1, 1, 2), torch.stack([r, c], -1)[None]], dim=1)   # dim 0 = row, dim 1 = col
    out = ex.interpolate_pos_embed(pos, (gh, gw), (6, 8), mode="bilinear")[0, 1:].reshape(6, 8, 2)
    assert torch.allclose(out[..., 0], out[:, :1, 0].expand(6, 8), atol=1e-6), "row code must not vary along a row"
    assert torch.allclose(out[..., 1], out[:1, :, 1].expand(6, 8), atol=1e-6), "column code must not vary down a column"
    assert out[-1, 0, 0] > out[0, 0, 0] and out[0, -1, 1] > out[0, 0, 1]


def test_interpolate_pos_embed_same_grid_is_identity():
    pos = _randn(1, 1 + 4 * 4, 5, seed=5)
    assert torch.allclose(ex.interpolate_pos_embed(pos, (4, 4), (4, 4)), pos, atol=1e-6)


# ---------------------------------------------------------------------------
# Exercise 4: clip_loss
# ---------------------------------------------------------------------------
def _ref_clip(img, txt, t, max_scale=100.0):
    img, txt = F.normalize(img, dim=-1), F.normalize(txt, dim=-1)
    logits = torch.clamp(t, max=math.log(max_scale)).exp() * img @ txt.T
    y = torch.arange(len(img))
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


def test_clip_loss_matches_reference():
    img, txt = _randn(8, 16, seed=6) * 3, _randn(8, 16, seed=7) + 0.5 * _randn(8, 16, seed=6)
    t = torch.tensor(math.log(1 / 0.07))
    assert torch.allclose(ex.clip_loss(img, txt, t), _ref_clip(img, txt, t), atol=1e-5)


def test_clip_loss_is_log_n_at_zero_scale_and_symmetric():
    img, txt = _randn(16, 8, seed=8), _randn(16, 8, seed=9)
    zero = ex.clip_loss(img, txt, torch.tensor(-30.0))
    assert abs(float(zero) - math.log(16)) < 1e-4, "uniform logits: every cross-entropy is log N"
    t = torch.tensor(2.0)
    # Swapping the two towers transposes the logits; only the average of both directions is unchanged.
    assert torch.allclose(ex.clip_loss(img, txt, t), ex.clip_loss(txt, img, t), atol=1e-5), (
        "the loss is the AVERAGE of the image->text and text->image cross-entropies"
    )


def test_clip_loss_normalizes_each_row_not_each_column():
    img, txt = _randn(6, 4, seed=10), _randn(6, 4, seed=11)
    scales = torch.tensor([0.1, 1.0, 10.0, 3.0, 0.5, 2.0])[:, None]
    t = torch.tensor(2.5)
    assert torch.allclose(ex.clip_loss(img * scales, txt, t), ex.clip_loss(img, txt, t), atol=1e-5), (
        "cosine similarity: rescaling one embedding must not change anything (normalize along dim=-1)"
    )
    assert torch.allclose(ex.clip_loss(img, txt, t), _ref_clip(img, txt, t), atol=1e-5)


def test_clip_loss_gradients_and_scale_clip():
    img = _randn(5, 3, seed=12, dtype=D64).requires_grad_()
    txt = _randn(5, 3, seed=13, dtype=D64).requires_grad_()
    t = torch.tensor(1.3, dtype=D64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b, s: ex.clip_loss(a, b, s), (img, txt, t))
    big = torch.tensor(math.log(1000.0), requires_grad=True)
    loss = ex.clip_loss(img.detach().float(), txt.detach().float(), big)
    loss.backward()
    assert torch.allclose(loss, _ref_clip(img.detach().float(), txt.detach().float(), torch.tensor(math.log(100.0))), atol=1e-5), (
        "CLIP clips the logit scale at 100 (section 2.5)"
    )
    assert big.grad is not None and float(big.grad) == 0.0, "no gradient flows to a clipped temperature"


# ---------------------------------------------------------------------------
# Exercise 5: clip_loss_backward
# ---------------------------------------------------------------------------
def _autograd_clip(img, txt, t):
    img, txt, t = (x.detach().clone().requires_grad_() for x in (img, txt, t))
    loss = _ref_clip(img, txt, t)
    loss.backward()
    return loss.detach(), img.grad, txt.grad, t.grad


def test_clip_loss_backward_matches_autograd():
    img, txt = _randn(7, 5, seed=14, dtype=D64) * 2, _randn(7, 5, seed=15, dtype=D64)
    t = torch.tensor(2.2, dtype=D64)
    loss, gi, gt, gs = ex.clip_loss_backward(img, txt, t)
    rl, ri, rt, rs = _autograd_clip(img, txt, t)
    assert torch.allclose(loss, rl, atol=1e-12)
    assert gi.shape == img.shape and torch.allclose(gi, ri, atol=1e-10), "d_image is wrong"
    assert torch.allclose(gt, rt, atol=1e-10), "d_text is wrong"
    assert torch.allclose(gs, rs, atol=1e-10), "d_log_scale = sum(G * logits): dZ/dt = Z"


def test_clip_loss_backward_needs_no_autograd():
    img, txt = _randn(4, 6, seed=16, dtype=D64), _randn(4, 6, seed=17, dtype=D64)
    t = torch.tensor(1.0, dtype=D64)
    with torch.inference_mode():
        loss, gi, gt, gs = ex.clip_loss_backward(img, txt, t)
    rl, ri, rt, rs = _autograd_clip(img, txt, t)
    assert torch.allclose(gi, ri, atol=1e-10) and torch.allclose(gt, rt, atol=1e-10)


def test_clip_loss_backward_gradient_is_tangent_to_the_sphere():
    img, txt = _randn(6, 4, seed=18, dtype=D64) * 3, _randn(6, 4, seed=19, dtype=D64)
    _, gi, gt, _ = ex.clip_loss_backward(img, txt, torch.tensor(2.0, dtype=D64))
    assert torch.allclose((gi * img).sum(-1), torch.zeros(6, dtype=D64), atol=1e-12), (
        "the loss ignores |x|, so dL/dx must be orthogonal to x: project with (I - u u^T) / |x|"
    )
    assert torch.allclose((gt * txt).sum(-1), torch.zeros(6, dtype=D64), atol=1e-12)


def test_clip_loss_backward_clipped_scale_and_large_batch():
    img, txt = _randn(32, 8, seed=20, dtype=D64), _randn(32, 8, seed=21, dtype=D64)
    t = torch.tensor(math.log(500.0), dtype=D64)
    loss, gi, _, gs = ex.clip_loss_backward(img, txt, t)
    rl, ri, _, _ = _autograd_clip(img, txt, t)
    assert float(gs) == 0.0 and torch.allclose(loss, rl, atol=1e-10)
    assert torch.allclose(gi, ri, atol=1e-10), "with the scale clipped at 100, use s = 100 everywhere"


# ---------------------------------------------------------------------------
# Exercise 6: siglip_loss
# ---------------------------------------------------------------------------
def _ref_siglip(img, txt, t, b):
    logits = t.exp() * F.normalize(img, dim=-1) @ F.normalize(txt, dim=-1).T + b
    targets = torch.eye(len(img), dtype=logits.dtype)
    return F.binary_cross_entropy_with_logits(logits, targets, reduction="sum") / len(img)


def test_siglip_loss_matches_binary_cross_entropy():
    img, txt = _randn(9, 6, seed=22) * 2, _randn(9, 6, seed=23)
    t, b = torch.tensor(math.log(10.0)), torch.tensor(-10.0)
    assert torch.allclose(ex.siglip_loss(img, txt, t, b), _ref_siglip(img, txt, t, b), atol=1e-4)


def test_siglip_loss_hand_example():
    e = torch.eye(2)
    loss = ex.siglip_loss(e, e, torch.tensor(0.0), torch.tensor(0.0))
    # logits = I: two positives with logit 1, two negatives with logit 0; sum / N with N = 2.
    expected = (2 * math.log(1 + math.exp(-1)) + 2 * math.log(2)) / 2
    assert abs(float(loss) - expected) < 1e-6, "sum over all N^2 pairs, divided by N (not N^2)"


def test_siglip_loss_is_stable_for_huge_logits():
    img = _randn(4, 3, seed=24)
    loss = ex.siglip_loss(img, -img, torch.tensor(math.log(1e4)), torch.tensor(0.0))
    assert torch.isfinite(loss), "use F.logsigmoid: log(sigmoid(-1e4)) underflows to -inf"
    assert torch.allclose(loss, _ref_siglip(img, -img, torch.tensor(math.log(1e4)), torch.tensor(0.0)), rtol=1e-4)


def test_siglip_loss_gradcheck_including_bias():
    img = _randn(4, 3, seed=25, dtype=D64).requires_grad_()
    txt = _randn(4, 3, seed=26, dtype=D64).requires_grad_()
    t = torch.tensor(1.0, dtype=D64, requires_grad=True)
    b = torch.tensor(-2.0, dtype=D64, requires_grad=True)
    assert torch.autograd.gradcheck(ex.siglip_loss, (img, txt, t, b))
    loss = ex.siglip_loss(img, txt, t, b)
    loss.backward()
    assert abs(float(b.grad) - float(torch.autograd.grad(_ref_siglip(img, txt, t, b), b)[0])) < 1e-10


# ---------------------------------------------------------------------------
# Exercise 7: siglip_loss_chunked
# ---------------------------------------------------------------------------
class _MaxNumel(TorchDispatchMode):
    """Records the largest tensor any op produces."""

    def __init__(self):
        super().__init__()
        self.max = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for o in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(o, torch.Tensor):
                self.max = max(self.max, o.numel())
        return out


@pytest.mark.parametrize("devices", [1, 2, 4, 8])
def test_siglip_loss_chunked_equals_full_loss(devices):
    img, txt = _randn(16, 5, seed=27), _randn(16, 5, seed=28)
    t, b = torch.tensor(math.log(10.0)), torch.tensor(-10.0)
    out = ex.siglip_loss_chunked(img, txt, t, b, devices)
    assert torch.allclose(out, _ref_siglip(img, txt, t, b), atol=1e-4), (
        "positives sit only in the step where a device holds its OWN text chunk"
    )


def test_siglip_loss_chunked_gradients_equal_full():
    img = _randn(12, 4, seed=29, dtype=D64).requires_grad_()
    txt = _randn(12, 4, seed=30, dtype=D64).requires_grad_()
    t = torch.tensor(1.5, dtype=D64, requires_grad=True)
    b = torch.tensor(-3.0, dtype=D64, requires_grad=True)
    g_chunk = torch.autograd.grad(ex.siglip_loss_chunked(img, txt, t, b, 3), (img, txt, t, b))
    g_full = torch.autograd.grad(_ref_siglip(img, txt, t, b), (img, txt, t, b))
    for a, r in zip(g_chunk, g_full):
        assert torch.allclose(a, r, atol=1e-10)


def test_siglip_loss_chunked_never_builds_the_full_matrix():
    n, dim, devices = 64, 8, 8
    img, txt = _randn(n, dim, seed=31), _randn(n, dim, seed=32)
    t, b = torch.tensor(2.0), torch.tensor(-5.0)
    with _MaxNumel() as m:
        out = ex.siglip_loss_chunked(img, txt, t, b, devices)
    assert torch.allclose(out, _ref_siglip(img, txt, t, b), atol=1e-4)
    assert m.max < n * n, f"an op produced {m.max} elements: the largest block should be (N/devices)^2 = {(n // devices) ** 2}"
    with pytest.raises(ValueError):
        ex.siglip_loss_chunked(img[:10], txt[:10], t, b, 4)


# ---------------------------------------------------------------------------
# Exercise 8: zero_shot_classifier / zero_shot_predict
# ---------------------------------------------------------------------------
def test_zero_shot_classifier_is_the_normalized_mean_of_normalized_templates():
    emb = _randn(5, 3, 8, seed=33) * torch.tensor([1.0, 10.0, 0.1])[None, :, None]
    W = ex.zero_shot_classifier(emb)
    ref = F.normalize(F.normalize(emb, dim=-1).mean(1), dim=-1)
    assert W.shape == (5, 8) and torch.allclose(W, ref, atol=1e-6)
    assert torch.allclose(W.norm(dim=-1), torch.ones(5), atol=1e-6)


def test_zero_shot_classifier_template_norms_do_not_dominate():
    a, b = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    emb = torch.stack([torch.stack([a * 100, b]), torch.stack([a, b])])   # class 0: a loud template
    W = ex.zero_shot_classifier(emb)
    assert torch.allclose(W[0], W[1], atol=1e-6), "normalize each template BEFORE averaging"


def test_zero_shot_predict_renormalized_ensemble_flips_the_prediction():
    a = F.normalize(torch.tensor([1.0, 0.2, 0.0]), dim=0)
    b1, b2 = F.normalize(torch.tensor([0.0, 1.0, 3.0]), dim=0), F.normalize(torch.tensor([0.0, 1.0, -3.0]), dim=0)
    emb = torch.stack([torch.stack([a, a]), torch.stack([b1, b2])])      # class 1 templates disagree
    W = ex.zero_shot_classifier(emb)
    assert torch.allclose(W[1], torch.tensor([0.0, 1.0, 0.0]), atol=1e-6)
    img = torch.tensor([[0.3, 1.0, 0.0]])
    probs = ex.zero_shot_predict(img, W, scale=100.0)
    assert probs.shape == (1, 2) and torch.allclose(probs.sum(-1), torch.ones(1))
    assert int(probs.argmax()) == 1, "renormalize the averaged embedding, or classes with diverse prompts lose"


def test_zero_shot_predict_matches_softmax_of_cosines():
    img, W = _randn(4, 6, seed=34) * 5, F.normalize(_randn(3, 6, seed=35), dim=-1)
    ref = torch.softmax(50.0 * F.normalize(img, dim=-1) @ W.T, dim=-1)
    assert torch.allclose(ex.zero_shot_predict(img, W, scale=50.0), ref, atol=1e-6)


# ---------------------------------------------------------------------------
# Exercise 9: mean_attention_distance
# ---------------------------------------------------------------------------
def test_mean_attention_distance_identity_and_uniform():
    T = 1 + 4
    eye = torch.eye(T)[None, None]
    uni = torch.full((1, 1, T, T), 1.0 / T)
    att = torch.cat([eye, uni], dim=1)                                  # head 0 local, head 1 uniform
    d = ex.mean_attention_distance(att, (2, 2), 16)
    assert d.shape == (2,)
    assert abs(float(d[0])) < 1e-6, "attending to yourself is distance 0"
    assert abs(float(d[1]) - (0 + 16 + 16 + 16 * math.sqrt(2)) / 4) < 1e-4, "Euclidean distance between patch centres, in pixels"


def test_mean_attention_distance_uses_row_major_grid():
    gh, gw, P = 2, 3, 10
    T = 1 + gh * gw
    att = torch.zeros(1, 1, T, T)
    att[..., 1] = 1.0                                                   # every query looks at patch (0, 0)
    d = ex.mean_attention_distance(att, (gh, gw), P)
    expected = P * sum(math.hypot(r, c) for r in range(gh) for c in range(gw)) / (gh * gw)
    assert abs(float(d[0]) - expected) < 1e-4, "patch k sits at row k // gw, column k % gw"


def test_mean_attention_distance_renormalizes_away_the_class_token():
    T = 1 + 4
    att = torch.zeros(2, 1, T, T)
    att[0, 0, :, 0] = 0.5
    att[0, 0] += 0.5 * torch.eye(T)                                     # half on [class], half on self
    att[1, 0, :, 0] = 0.9
    att[1, 0, :, 1:] = 0.1 / 4                                          # mostly [class], rest uniform
    d = ex.mean_attention_distance(att, (2, 2), 16)
    uniform = (0 + 16 + 16 + 16 * math.sqrt(2)) / 4
    assert abs(float(d[0]) - uniform / 2) < 1e-4, (
        "image 0 has distance 0, image 1 the uniform distance once renormalized; the mean is their average"
    )


def test_mean_attention_distance_averages_images_and_queries():
    torch.manual_seed(0)
    att = torch.softmax(_randn(3, 2, 1 + 9, 1 + 9, seed=36), dim=-1)
    d = ex.mean_attention_distance(att, (3, 3), 8)
    coords = torch.tensor([[r, c] for r in range(3) for c in range(3)], dtype=torch.float32) * 8
    dist = torch.cdist(coords, coords)
    a = att[..., 1:, 1:]
    a = a / a.sum(-1, keepdim=True)
    ref = torch.stack([torch.stack([(a[i, h] * dist).sum(-1).mean() for i in range(3)]).mean() for h in range(2)])
    assert torch.allclose(d, ref, atol=1e-4)


# ---------------------------------------------------------------------------
# Exercise 10: build_vlm_inputs
# ---------------------------------------------------------------------------
IMG = 99


def _vlm_batch():
    #         prompt          <image>  caption ...     pad
    rows = [[5, 6, IMG, 7, 8, 9, 2],
            [5, IMG, 7, IMG, 8, 2],
            [5, 6, 7, 2]]
    loss = [[0, 0, 0, 1, 1, 1, 1],
            [0, 0, 0, 0, 1, 1],
            [0, 0, 1, 1]]
    L = max(map(len, rows))
    ids = torch.tensor([r + [0] * (L - len(r)) for r in rows])
    mask = torch.tensor([[1] * len(r) + [0] * (L - len(r)) for r in rows])
    lm = torch.tensor([m + [0] * (L - len(m)) for m in loss]).bool()
    return ids, mask, lm


def _ref_vlm(ids, mask, lm, feats, emb, ignore=-100):
    rows_e, rows_l, k = [], [], 0
    for b in range(len(ids)):
        e, l = [], []
        for t in range(int(mask[b].sum())):
            if int(ids[b, t]) == IMG:
                e += list(feats[k]); l += [ignore] * feats.shape[1]; k += 1
            else:
                e.append(emb.weight[ids[b, t]]); l.append(int(ids[b, t]) if lm[b, t] else ignore)
        rows_e.append(e); rows_l.append(l)
    L = max(map(len, rows_e))
    E = torch.zeros(len(ids), L, emb.embedding_dim)
    M = torch.zeros(len(ids), L, dtype=torch.long)
    Y = torch.full((len(ids), L), ignore, dtype=torch.long)
    for b, (e, l) in enumerate(zip(rows_e, rows_l)):
        E[b, :len(e)] = torch.stack(e); M[b, :len(e)] = 1; Y[b, :len(l)] = torch.tensor(l)
    return E, M, Y


def _vlm_setup(m=3, d=4):
    torch.manual_seed(37)
    emb = nn.Embedding(128, d)
    feats = _randn(3, m, d, seed=38)
    return (*_vlm_batch(), feats, emb)


def test_build_vlm_inputs_matches_reference_loop():
    ids, mask, lm, feats, emb = _vlm_setup()
    with torch.no_grad():
        E, M, Y = ex.build_vlm_inputs(ids, mask, lm, feats, emb, IMG)
        rE, rM, rY = _ref_vlm(ids, mask, lm, feats, emb)
    assert E.shape == rE.shape == (3, 10, 4), "row 1 grows most: 6 tokens + 2 images x (3 - 1)"
    assert torch.equal(M, rM) and torch.equal(Y, rY)
    assert torch.allclose(E, rE, atol=1e-6)


def test_build_vlm_inputs_image_slots_hold_features_in_reading_order():
    ids, mask, lm, feats, emb = _vlm_setup()
    with torch.no_grad():
        E, _, Y = ex.build_vlm_inputs(ids, mask, lm, feats, emb, IMG)
    assert torch.allclose(E[0, 2:5], feats[0]), "row 0's <image> at position 2 becomes 3 tokens"
    assert torch.allclose(E[1, 1:4], feats[1]) and torch.allclose(E[1, 5:8], feats[2]), "features are consumed left to right, row by row"
    assert (Y[0, 2:5] == -100).all() and (Y[1, 1:4] == -100).all(), "no loss on image positions"


def test_build_vlm_inputs_padding_and_label_count():
    ids, mask, lm, feats, emb = _vlm_setup()
    with torch.no_grad():
        E, M, Y = ex.build_vlm_inputs(ids, mask, lm, feats, emb, IMG)
    assert M.sum(1).tolist() == [9, 10, 4], "real length + n_images * (M - 1)"
    assert (E[M == 0] == 0).all(), "pad positions are zero vectors"
    assert int((Y != -100).sum()) == int(lm.sum()), "every loss_mask token keeps its label, nothing else"
    assert Y[2, 2:4].tolist() == [7, 2], "labels are NOT shifted: the model shifts them"


def test_build_vlm_inputs_rejects_a_feature_count_mismatch_and_keeps_grad():
    ids, mask, lm, feats, emb = _vlm_setup()
    with pytest.raises(ValueError):
        ex.build_vlm_inputs(ids, mask, lm, feats[:2], emb, IMG)
    feats = feats.clone().requires_grad_()
    E, _, _ = ex.build_vlm_inputs(ids, mask, lm, feats, emb, IMG)
    E.sum().backward()
    assert feats.grad is not None and torch.allclose(feats.grad, torch.ones_like(feats)), (
        "the projector is trained through these slots: keep them in the autograd graph"
    )


# ---------------------------------------------------------------------------
# Debug drill D1: debug_zero_shot.py
# ---------------------------------------------------------------------------
def test_debug_zero_shot_class_names_follow_the_official_ids():
    files, labels, _ = dbg_zs.make_dataset(per_class=2)
    names = dbg_zs.class_names_from_files(files)
    for f, y in zip(files, labels.tolist()):
        assert names[y] == f.rsplit("_", 1)[0].replace("_", " "), f"label {y} must name the breed of {f}"


def test_debug_zero_shot_accuracy_on_clean_embeddings():
    files, labels, embs = dbg_zs.make_dataset()
    acc = dbg_zs.accuracy(files, labels, embs)
    assert acc >= 0.95, f"accuracy {acc:.3f}: a correct pipeline gets 1.0 on this data"


def test_debug_zero_shot_boxer_is_a_dog_breed_not_an_athlete():
    files, labels, embs = dbg_zs.make_dataset()
    pred = dbg_zs.zero_shot_predict(embs, dbg_zs.class_names_from_files(files))
    boxer = torch.tensor(["boxer_" in f for f in files])
    assert (pred[boxer] == labels[boxer]).float().mean() >= 0.95


# ---------------------------------------------------------------------------
# Debug drill D2: debug_caption_labels.py
# ---------------------------------------------------------------------------
def _cap_batch():
    tok = dbg_cap.CharTokenizer()
    caps = [" a cat.", " two dogs on the grass.", " a red bus."]
    ids, mask, labels = dbg_cap.make_batch(["caption:"] * 3, caps, tok)
    return tok, caps, ids, mask, labels


def test_debug_caption_labels_train_on_every_real_eos():
    tok, caps, ids, mask, labels = _cap_batch()
    for i, c in enumerate(caps):
        eos_pos = len("caption:") + len(c)
        assert labels[i, eos_pos] == tok.eos_id, "the EOS after each caption must be in the loss, or the model never learns to stop"


def test_debug_caption_labels_supervised_token_count():
    tok, caps, ids, mask, labels = _cap_batch()
    assert (labels != -100).sum(1).tolist() == [len(c) + 1 for c in caps], "caption tokens + 1 EOS per row"


def test_debug_caption_labels_mask_padding_by_position():
    tok, caps, ids, mask, labels = _cap_batch()
    expected = torch.where(mask.bool(), ids, torch.full_like(ids, -100))
    expected[:, : len("caption:")] = -100
    assert torch.equal(labels, expected), "mask padding with attention_mask == 0, not with input_ids == pad_id (pad == eos!)"
