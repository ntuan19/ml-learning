"""Tests for Week 11: run `pytest weeks/w11 -q`, or one exercise with `-k <name>`.

References used: parameter counts of real nn.Modules, torch.utils.flop_counter.FlopCounterMode,
F.scaled_dot_product_attention, RoPE as complex multiplication, SciPy minimization, slow
per-token loops for MoE, and published model sizes (Llama 3 8B, Mixtral 8x7B, DeepSeek-V3).
Synthetic scaling-law data uses the Chinchilla fit (E, A, B, alpha, beta) = (1.69, 406.4,
410.7, 0.34, 0.28). Every test fails against the blank stubs and the buggy debug files; see
`python check.py --verify weeks/w11`.
"""
import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from torch.overrides import TorchFunctionMode
from torch.utils.flop_counter import FlopCounterMode

from mlgrade import load

ex = load(__file__)
dbg_rope = load(__file__, "debug_kv_rope")
dbg_moe = load(__file__, "debug_moe_combine")

CHIN = dict(E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28)


def chin_loss(N, D, E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28):
    return E + A / np.asarray(N, float) ** alpha + B / np.asarray(D, float) ** beta


def chin_opt(C, E=1.69, A=406.4, B=410.7, alpha=0.34, beta=0.28):
    """Closed form (Chinchilla eq. 4), used by the tests so they do not rely on Exercise 3."""
    G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    return G * (C / 6) ** (beta / (alpha + beta)), (C / 6) ** (alpha / (alpha + beta)) / G


# ---------------------------------------------------------------------------
# A reference transformer built from real modules (Exercises 1 and 2)
# ---------------------------------------------------------------------------
def _full(cfg):
    c = dict(n_kv_heads=cfg["n_heads"], head_dim=cfg["d_model"] // cfg["n_heads"], ffn="swiglu", norm="rmsnorm",
             qk_norm=False, tie_embeddings=False, n_experts=0, n_shared_experts=0, top_k=0)
    c.update(cfg)
    c.setdefault("d_expert", c.get("d_ff"))
    return c


def _ffn(d, width, kind):
    mats = 3 if kind == "swiglu" else 2
    return nn.ModuleList([nn.Linear(d, width, bias=False) if i != 1 else nn.Linear(width, d, bias=False)
                          for i in range(mats)])


def _norm(c, n):
    return nn.RMSNorm(n) if c["norm"] == "rmsnorm" else nn.LayerNorm(n)


def build_reference(cfg):
    c = _full(cfg)
    d, hd, H, Hkv = c["d_model"], c["head_dim"], c["n_heads"], c["n_kv_heads"]
    m = nn.Module()
    m.c = c
    m.emb = nn.Embedding(c["vocab_size"], d)
    m.layers = nn.ModuleList()
    for _ in range(c["n_layers"]):
        layer = nn.Module()
        layer.n1, layer.n2 = _norm(c, d), _norm(c, d)
        layer.wq, layer.wk = nn.Linear(d, H * hd, bias=False), nn.Linear(d, Hkv * hd, bias=False)
        layer.wv, layer.wo = nn.Linear(d, Hkv * hd, bias=False), nn.Linear(H * hd, d, bias=False)
        if c["qk_norm"]:
            layer.qn, layer.kn = nn.RMSNorm(hd), nn.RMSNorm(hd)
        if c["n_experts"]:
            layer.router = nn.Linear(d, c["n_experts"], bias=False)
            layer.experts = nn.ModuleList([_ffn(d, c["d_expert"], c["ffn"]) for _ in range(c["n_experts"])])
            layer.shared = nn.ModuleList([_ffn(d, c["d_expert"], c["ffn"]) for _ in range(c["n_shared_experts"])])
        else:
            layer.ffn = _ffn(d, c["d_ff"], c["ffn"])
        m.layers.append(layer)
    m.norm = _norm(c, d)
    m.head = nn.Linear(d, c["vocab_size"], bias=False)
    if c["tie_embeddings"]:
        m.head.weight = m.emb.weight
    return m


def _run_ffn(f, x, kind):
    if kind == "swiglu":
        return f[1](F.silu(f[0](x)) * f[2](x))
    return f[1](F.gelu(f[0](x)))


def reference_forward(m, ids):
    c = m.c
    B, T = ids.shape
    H, Hkv, hd = c["n_heads"], c["n_kv_heads"], c["head_dim"]
    x = m.emb(ids)
    for ly in m.layers:
        h = ly.n1(x)
        q = ly.wq(h).view(B, T, H, hd).transpose(1, 2)
        k = ly.wk(h).view(B, T, Hkv, hd).transpose(1, 2)
        v = ly.wv(h).view(B, T, Hkv, hd).transpose(1, 2)
        k, v = k.repeat_interleave(H // Hkv, 1), v.repeat_interleave(H // Hkv, 1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + ly.wo(y.transpose(1, 2).reshape(B, T, H * hd))
        h = ly.n2(x).reshape(B * T, -1)
        if c["n_experts"]:
            idx = ly.router(h).topk(c["top_k"], dim=-1).indices
            out = torch.zeros_like(h)
            for e, f in enumerate(ly.experts):
                rows = (idx == e).any(-1).nonzero(as_tuple=True)[0]
                if rows.numel():
                    out[rows] += _run_ffn(f, h[rows], c["ffn"])
            for f in ly.shared:
                out = out + _run_ffn(f, h, c["ffn"])
        else:
            out = _run_ffn(ly.ffn, h, c["ffn"])
        x = x + out.view(B, T, -1)
    return m.head(m.norm(x))


def _n_params(module):
    return sum(p.numel() for p in module.parameters())


CONFIGS = [
    dict(vocab_size=50, d_model=16, n_layers=2, n_heads=4, d_ff=48),
    dict(vocab_size=50, d_model=16, n_layers=3, n_heads=4, d_ff=64, ffn="gelu", norm="layernorm"),
    dict(vocab_size=50, d_model=24, n_layers=2, n_heads=6, n_kv_heads=2, d_ff=64, qk_norm=True),
    dict(vocab_size=50, d_model=16, n_layers=2, n_heads=2, head_dim=12, d_ff=40, tie_embeddings=True),
]
MOE_CFG = dict(vocab_size=50, d_model=16, n_layers=2, n_heads=4, n_kv_heads=2, n_experts=6, top_k=2,
               n_shared_experts=1, d_expert=20)


# ---------------------------------------------------------------------------
# Exercise 1: parameter and KV-cache accounting
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cfg", CONFIGS, ids=["swiglu", "gelu_layernorm", "gqa_qknorm", "tied_headdim"])
def test_param_counts_dense_match_module(cfg):
    total, active = ex.param_counts(cfg)
    ref = _n_params(build_reference(cfg))
    assert total == ref, f"total {total} != nn.Module count {ref}"
    assert active == total, "a dense model uses all of its parameters"


def test_param_counts_moe_total_and_active():
    m = build_reference(MOE_CFG)
    total, active = ex.param_counts(MOE_CFG)
    assert total == _n_params(m)
    one_expert = _n_params(m.layers[0].experts[0])
    unused = MOE_CFG["n_layers"] * (MOE_CFG["n_experts"] - MOE_CFG["top_k"]) * one_expert
    assert active == total - unused, "active = router + top_k routed + shared experts (+ everything else)"


def test_param_counts_llama3_8b():
    cfg = dict(vocab_size=128_256, d_model=4096, n_layers=32, n_heads=32, n_kv_heads=8, d_ff=14_336)
    assert ex.param_counts(cfg) == (8_030_261_248, 8_030_261_248), "Llama 3 8B has 8,030,261,248 parameters"


def test_param_counts_mixtral_total_and_active():
    cfg = dict(vocab_size=32_000, d_model=4096, n_layers=32, n_heads=32, n_kv_heads=8, d_ff=14_336,
               n_experts=8, top_k=2)
    total, active = ex.param_counts(cfg)
    assert abs(total / 46.7e9 - 1) < 2e-3, f"Mixtral 8x7B: 46.7B total, got {total / 1e9:.2f}B"
    assert abs(active / 12.9e9 - 1) < 5e-3, f"Mixtral 8x7B: 12.9B active per token, got {active / 1e9:.2f}B"


def test_kv_cache_llama3_8b_at_8k():
    b = ex.kv_cache_bytes(32, 8192, n_kv_heads=8, head_dim=128)
    assert b == 2**30, "Llama 3 8B: 2 * 32 layers * 8 KV heads * 128 * 2 bytes = 128 KiB/token -> 1 GiB at 8K"


def test_kv_cache_mla_deepseek_v3():
    mla = ex.kv_cache_bytes(61, 1, latent_dim=512, rope_dim=64)
    mha = ex.kv_cache_bytes(61, 1, n_kv_heads=128, head_dim=128)
    assert mla == 61 * 576 * 2, "MLA caches c_KV (512) + k_R (64) = 576 elements per layer per token"
    assert mha == 61 * 2 * 128 * 128 * 2
    assert 56 < mha / mla < 57


def test_kv_cache_scales_with_batch_seq_and_dtype():
    one = ex.kv_cache_bytes(4, 100, 1, n_kv_heads=2, head_dim=16)
    assert ex.kv_cache_bytes(4, 300, 5, n_kv_heads=2, head_dim=16) == 15 * one
    assert ex.kv_cache_bytes(4, 100, 1, n_kv_heads=2, head_dim=16, bytes_per_elem=4) == 2 * one


# ---------------------------------------------------------------------------
# Exercise 2: forward FLOPs
# ---------------------------------------------------------------------------
def _counted_flops(cfg, T, B=1):
    m = build_reference(cfg)
    ids = torch.randint(0, cfg["vocab_size"], (B, T))
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        reference_forward(m, ids)
    return fc.get_total_flops() // B


@pytest.mark.parametrize("cfg", CONFIGS, ids=["swiglu", "gelu_layernorm", "gqa_qknorm", "tied_headdim"])
def test_forward_flops_match_flop_counter(cfg):
    got = ex.forward_flops(cfg, 12)
    assert got["total"] == _counted_flops(cfg, 12), "count 2 FLOPs per multiply-accumulate in every matmul"


def test_forward_flops_attention_width_is_heads_times_head_dim():
    cfg = CONFIGS[3]                                      # 2 heads of size 12: d_attn = 24, d_model = 16
    T = 9
    got = ex.forward_flops(cfg, T)
    d_attn = cfg["n_heads"] * cfg["head_dim"]
    assert got["attn_scores"] == cfg["n_layers"] * 4 * T * T * d_attn, "QK^T and PV use d_attn = n_heads * head_dim, not d_model"
    assert got["attn_proj"] == cfg["n_layers"] * 2 * T * 4 * cfg["d_model"] * d_attn, "Wq, Wk, Wv, Wo are d_model x d_attn"


def test_forward_flops_moe_match_flop_counter():
    got = ex.forward_flops(MOE_CFG, 10)
    assert got["total"] == _counted_flops(MOE_CFG, 10), "MoE: router + top_k routed + shared experts per token"


def test_forward_flops_components_scale_with_seq_len():
    cfg = CONFIGS[2]
    a, b = ex.forward_flops(cfg, 16), ex.forward_flops(cfg, 32)
    assert set(a) >= {"attn_proj", "attn_scores", "ffn", "lm_head", "total"}
    assert b["attn_scores"] == 4 * a["attn_scores"], "QK^T and PV are quadratic in T"
    for key in ("attn_proj", "ffn", "lm_head"):
        assert b[key] == 2 * a[key], f"{key} is linear in T"
    assert a["total"] == a["attn_proj"] + a["attn_scores"] + a["ffn"] + a["lm_head"]


def test_forward_flops_two_n_rule():
    cfg = dict(vocab_size=1000, d_model=256, n_layers=4, n_heads=8, n_kv_heads=2, d_ff=704)
    _, active = ex.param_counts(cfg)
    matmul_params = active - cfg["vocab_size"] * cfg["d_model"] - (2 * cfg["n_layers"] + 1) * cfg["d_model"]
    f = ex.forward_flops(cfg, 1)
    assert f["total"] - f["attn_scores"] == 2 * matmul_params, "per token, the weights cost 2 FLOPs each"


# ---------------------------------------------------------------------------
# Exercise 3: Chinchilla closed form
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("C", [1e19, 5.76e23, 1e26])
def test_chinchilla_optimal_spends_the_budget(C):
    N, D = ex.chinchilla_optimal(C, **CHIN)
    assert math.isclose(6 * N * D, C, rel_tol=1e-9), "the constraint is C = 6 N D"


@pytest.mark.parametrize("C", [1e20, 5.76e23])
def test_chinchilla_optimal_matches_numeric_minimum(C):
    N, _ = ex.chinchilla_optimal(C, **CHIN)
    res = minimize_scalar(lambda u: chin_loss(math.exp(u), C / (6 * math.exp(u))), bounds=(math.log(1e6), math.log(1e13)),
                          method="bounded", options={"xatol": 1e-10})
    assert math.isclose(N, math.exp(res.x), rel_tol=1e-4), f"closed form {N:.4g} vs numeric {math.exp(res.x):.4g}"


def test_chinchilla_optimal_exponents():
    N1, D1 = ex.chinchilla_optimal(1e21, **CHIN)
    N2, D2 = ex.chinchilla_optimal(1e22, **CHIN)
    a = CHIN["beta"] / (CHIN["alpha"] + CHIN["beta"])
    assert math.isclose(math.log10(N2 / N1), a, rel_tol=1e-9), "N_opt grows like C^(beta / (alpha + beta))"
    assert math.isclose(math.log10(D2 / D1), 1 - a, rel_tol=1e-9)


def test_chinchilla_optimal_symmetric_case():
    N, D = ex.chinchilla_optimal(6e20, E=1.5, A=300.0, B=300.0, alpha=0.3, beta=0.3)
    assert math.isclose(N, 1e10, rel_tol=1e-9) and math.isclose(D, 1e10, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# Exercise 4: RoPE
# ---------------------------------------------------------------------------
def rope_complex(x, pos, base=10000.0):
    """Trusted reference: pairs (x[2i], x[2i+1]) as complex numbers times e^{i m theta_i}."""
    d = x.shape[-1]
    theta = base ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    rot = torch.polar(torch.ones(len(pos), d // 2, dtype=torch.float64), pos.double()[:, None] * theta[None])
    z = torch.view_as_complex(x.double().reshape(*x.shape[:-1], d // 2, 2).contiguous())
    return torch.view_as_real(z * rot).flatten(-2)


def test_rope_matches_complex_rotation():
    x = torch.randn(2, 3, 7, 16, dtype=torch.float64)
    pos = torch.arange(7) * 3 + 2
    assert torch.allclose(ex.rope(x, pos), rope_complex(x, pos), atol=1e-12), "eq. 34: rotate (x[2i], x[2i+1]) by m theta_i"


def test_rope_base_sets_the_frequencies():
    x = torch.randn(1, 1, 5, 8, dtype=torch.float64)
    pos = torch.arange(5)
    assert torch.allclose(ex.rope(x, pos, base=500.0), rope_complex(x, pos, base=500.0), atol=1e-12)


def test_rope_preserves_norm_and_position_zero():
    x = torch.randn(4, 9, 32, dtype=torch.float64)
    out = ex.rope(x, torch.arange(9) * 100)
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-10), "a rotation preserves vector norms"
    assert torch.allclose(ex.rope(x, torch.zeros(9, dtype=torch.long)), x), "position 0 is the identity"


@pytest.mark.parametrize("interleaved", [True, False])
def test_rope_scores_depend_only_on_offset(interleaved):
    q, k = torch.randn(64, dtype=torch.float64), torch.randn(64, dtype=torch.float64)

    def score(m, n):
        a = ex.rope(q[None], torch.tensor([m]), interleaved=interleaved)[0]
        b = ex.rope(k[None], torch.tensor([n]), interleaved=interleaved)[0]
        return float(a @ b)

    assert math.isclose(score(7, 3), score(107, 103), rel_tol=1e-9, abs_tol=1e-9), "<R_m q, R_n k> depends on m - n only"
    assert not math.isclose(score(7, 3), score(7, 5), rel_tol=1e-3)


def test_rope_half_layout_is_a_permutation():
    x = torch.randn(2, 4, 6, 16, dtype=torch.float64)
    pos = torch.arange(6) + 11
    p = ex.rope_permutation(16)
    assert sorted(p.tolist()) == list(range(16))
    half = ex.rope(x[..., p], pos, interleaved=False)
    assert torch.allclose(half, ex.rope(x, pos)[..., p], atol=1e-12), "half layout == interleaved after permuting dims"
    assert not torch.allclose(ex.rope(x, pos, interleaved=False), ex.rope(x, pos), atol=1e-3)


def test_rope_decode_step_uses_absolute_positions():
    x = torch.randn(1, 2, 10, 8, dtype=torch.float64)
    full = ex.rope(x, torch.arange(10))
    last = ex.rope(x[:, :, -1:], torch.tensor([9]))
    assert torch.allclose(last, full[:, :, -1:], atol=1e-12), "a cached decode step rotates by its absolute position"


def test_rope_bf16_input_rotated_in_fp32():
    x = torch.randn(1, 1, 4, 64).bfloat16()
    pos = torch.tensor([20000, 20001, 30000, 31999])
    out = ex.rope(x, pos)
    assert out.dtype == torch.bfloat16
    ref = rope_complex(x.float(), pos).to(torch.bfloat16)
    assert torch.allclose(out.float(), ref.float(), atol=0.05), "compute angles in float32: bf16 angles at m ~ 3e4 are off by radians"


# ---------------------------------------------------------------------------
# Exercise 5: GQA with a KV cache and QK-norm
# ---------------------------------------------------------------------------
def _sdpa_gqa(q, k, v, causal):
    g = q.shape[1] // k.shape[1]
    return F.scaled_dot_product_attention(q, k.repeat_interleave(g, 1), v.repeat_interleave(g, 1), is_causal=causal)


@pytest.mark.parametrize("hkv", [1, 2, 6])
def test_gqa_matches_sdpa_causal(hkv):
    q = torch.randn(2, 6, 9, 8, dtype=torch.float64)
    k, v = torch.randn(2, hkv, 9, 8, dtype=torch.float64), torch.randn(2, hkv, 9, 8, dtype=torch.float64)
    out = ex.gqa_attention(q, k, v)
    assert out.shape == q.shape
    assert torch.allclose(out, _sdpa_gqa(q, k, v, True), atol=1e-10), "query head h reads KV head h // (Hq // Hkv)"


class _NoKVCopies(TorchFunctionMode):
    """Fails any call that tiles a tensor along a dimension (how K and V get copied per query head)."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        name = getattr(func, "__name__", "")
        assert name not in {"repeat_interleave", "repeat", "tile"}, \
            f"gqa_attention called {name}: group the queries as (B, Hkv, g, T, hd) instead of copying K and V"
        return func(*args, **(kwargs or {}))


def test_gqa_groups_queries_without_copying_kv():
    q = torch.randn(1, 6, 5, 8, dtype=torch.float64)
    k, v = torch.randn(1, 2, 5, 8, dtype=torch.float64), torch.randn(1, 2, 5, 8, dtype=torch.float64)
    ref = _sdpa_gqa(q, k, v, True)
    with _NoKVCopies():
        out = ex.gqa_attention(q, k, v)
    assert torch.allclose(out, ref, atol=1e-10)


def test_gqa_noncausal_rectangular():
    q = torch.randn(1, 4, 3, 8, dtype=torch.float64)
    k, v = torch.randn(1, 2, 11, 8, dtype=torch.float64), torch.randn(1, 2, 11, 8, dtype=torch.float64)
    assert torch.allclose(ex.gqa_attention(q, k, v, causal=False), _sdpa_gqa(q, k, v, False), atol=1e-10)


def test_gqa_decode_with_cache_matches_full():
    q = torch.randn(2, 4, 10, 8, dtype=torch.float64)
    k, v = torch.randn(2, 2, 10, 8, dtype=torch.float64), torch.randn(2, 2, 10, 8, dtype=torch.float64)
    full = _sdpa_gqa(q, k, v, True)
    step = ex.gqa_attention(q[:, :, -3:], k, v)
    assert torch.allclose(step, full[:, :, -3:], atol=1e-10), "query i of Tq sits at position Tk - Tq + i"


def test_gqa_qk_norm_matches_reference_and_is_scale_invariant():
    q = torch.randn(1, 4, 7, 16, dtype=torch.float64)
    k, v = torch.randn(1, 2, 7, 16, dtype=torch.float64), torch.randn(1, 2, 7, 16, dtype=torch.float64)

    def rms(t):
        return t / t.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()

    ref = _sdpa_gqa(rms(q), rms(k), v, True)
    assert torch.allclose(ex.gqa_attention(q, k, v, qk_norm=True), ref, atol=1e-8), "normalize q and k over head_dim"
    big = ex.gqa_attention(q * 1e3, k * 50.0, v, qk_norm=True)
    assert torch.allclose(big, ref, atol=1e-6), "QK-norm makes logits independent of the scale of q and k"


# ---------------------------------------------------------------------------
# Exercise 6: Approach 2 (IsoFLOP profiles)
# ---------------------------------------------------------------------------
def test_isoflop_minimum_exact_parabola_in_log_n():
    N = np.geomspace(1e7, 1e9, 7)
    L = 0.3 * (np.log(N) - np.log(5e7)) ** 2 + 2.5
    n_opt, l_opt = ex.isoflop_minimum(N, L)
    assert math.isclose(n_opt, 5e7, rel_tol=1e-6), "fit the parabola in ln N, not in N"
    assert math.isclose(l_opt, 2.5, rel_tol=1e-9)


def test_isoflop_minimum_rejects_bad_profiles():
    N = np.geomspace(1e7, 1e9, 6)
    with pytest.raises(ValueError):
        ex.isoflop_minimum(N, -0.1 * (np.log(N) - 18) ** 2 + 3)           # concave
    with pytest.raises(ValueError):
        ex.isoflop_minimum(N, 0.05 * (np.log(N) - np.log(1e11)) ** 2 + 2)  # vertex far outside the range


def test_power_law_fit_exact():
    x = np.geomspace(1e18, 1e22, 5)
    k, p = ex.power_law_fit(x, 3e-2 * x ** 0.47)
    assert math.isclose(p, 0.47, rel_tol=1e-9) and math.isclose(k, 3e-2, rel_tol=1e-6)


def test_approach2_recovers_chinchilla_exponent():
    budgets = np.array([1e18, 1e19, 1e20, 1e21])
    n_opts = []
    for C in budgets:
        N = chin_opt(C)[0] * np.geomspace(0.25, 4, 9)
        n_opt, _ = ex.isoflop_minimum(N, chin_loss(N, C / (6 * N)))
        n_opts.append(n_opt)
    _, a = ex.power_law_fit(budgets, n_opts)
    assert abs(a - 0.28 / 0.62) < 0.01, f"IsoFLOP minima should scale like C^0.452, got {a:.3f}"


# ---------------------------------------------------------------------------
# Exercise 7: DeepSeek-V3 routing
# ---------------------------------------------------------------------------
def test_route_selects_with_bias_and_gates_without():
    logits, bias = torch.randn(32, 8), torch.randn(8)
    idx, gates = ex.deepseek_route(logits, bias, 3)
    s = torch.sigmoid(logits)
    want = torch.topk(s + bias, 3, dim=-1).indices
    assert torch.equal(idx.sort(-1).values, want.sort(-1).values), "choose the top-k of sigmoid(logits) + bias"
    g = s.gather(1, idx)
    assert torch.allclose(gates, g / g.sum(-1, keepdim=True), atol=1e-6), "gates come from s alone, normalized over top-k"


def test_route_large_bias_forces_expert_but_not_its_gate():
    logits = torch.randn(16, 4)
    bias = torch.tensor([0.0, 0.0, 0.0, 10.0])
    idx, gates = ex.deepseek_route(logits, bias, 2)
    assert (idx == 3).any(-1).all(), "a big bias puts expert 3 in every token's top-k"
    s = torch.sigmoid(logits)
    g3 = gates[idx == 3]
    other = s.gather(1, idx)[idx != 3]
    assert torch.allclose(g3, s[:, 3] / (s[:, 3] + other), atol=1e-6), "the bias must not inflate the gate"


def test_route_bias_gets_no_gradient():
    logits = torch.randn(20, 6, requires_grad=True)
    bias = torch.randn(6, requires_grad=True)
    _, gates = ex.deepseek_route(logits, bias, 2)
    (gates * torch.randn_like(gates)).sum().backward()
    assert bias.grad is None or torch.all(bias.grad == 0), "the bias is updated by the balancing rule, not by gradients"
    assert logits.grad is not None and logits.grad.abs().sum() > 0


def test_update_router_bias_direction():
    bias = torch.zeros(4)
    new = ex.update_router_bias(bias, torch.tensor([10, 2, 4, 4]), 0.1)
    assert torch.allclose(new, torch.tensor([-0.1, 0.1, 0.1, 0.1])), "overloaded down, underloaded up"
    assert torch.equal(bias, torch.zeros(4)), "return a new tensor"
    assert torch.allclose(ex.update_router_bias(bias, torch.tensor([3, 3, 3, 3]), 0.1), bias)


def test_bias_update_balances_a_skewed_router():
    torch.manual_seed(0)
    E, k = 8, 2
    skew = torch.linspace(2.0, -2.0, E)
    bias = torch.zeros(E)

    def load(b):
        idx, _ = ex.deepseek_route(torch.randn(1024, E) + skew, b, k)
        c = torch.bincount(idx.reshape(-1), minlength=E).float()
        return c, float(c.max() / c.mean())

    _, start = load(bias)
    for _ in range(300):
        c, _ = load(bias)
        bias = ex.update_router_bias(bias, c, 0.01)
    _, end = load(bias)
    assert start > 2.5 and end < 1.25, f"max/mean load should fall from {start:.2f} to < 1.25, got {end:.2f}"


def test_sequence_balance_loss_values():
    T, E, K = 16, 8, 2
    idx = torch.arange(T * K).reshape(T, K) % E                 # every expert chosen T K / E times
    assert math.isclose(float(ex.sequence_balance_loss(torch.zeros(T, E), idx, 0.01)), 0.01, rel_tol=1e-6)
    logits = torch.full((T, E), -30.0)
    logits[:, :2] = 30.0                                         # collapse onto experts 0 and 1
    idx = torch.tensor([[0, 1]] * T)
    assert math.isclose(float(ex.sequence_balance_loss(logits, idx, 0.01)), 0.01 * E / K, rel_tol=1e-4)
    logits = torch.randn(T, E)
    s = torch.sigmoid(logits)
    P = (s / s.sum(-1, keepdim=True)).mean(0)
    f = torch.bincount(idx.reshape(-1), minlength=E).float() * E / (K * T)
    assert torch.allclose(ex.sequence_balance_loss(logits, idx, 0.3), 0.3 * (f * P).sum(), atol=1e-6)


# ---------------------------------------------------------------------------
# Exercise 8: sparse MoE layer
# ---------------------------------------------------------------------------
def _moe_params(E=4, d=8, de=12, dtype=torch.float64):
    g = torch.Generator().manual_seed(1)
    r = lambda *s: torch.randn(*s, generator=g, dtype=dtype)
    return r(E, d) / d ** 0.5, r(E, de, d) / d ** 0.5, r(E, d, de) / de ** 0.5, r(E, de, d) / d ** 0.5


def moe_loop(x, router_w, w1, w2, w3, bias, k):
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        s = torch.sigmoid(x[t] @ router_w.T)
        idx = torch.topk(s + bias, k).indices
        g = s[idx] / s[idx].sum()
        for gi, e in zip(g, idx):
            out[t] += gi * (F.silu(x[t] @ w1[e].T) * (x[t] @ w3[e].T)) @ w2[e].T
    return out


def test_moe_matches_per_token_loop():
    router_w, w1, w2, w3 = _moe_params()
    x, bias = torch.randn(25, 8, dtype=torch.float64), torch.randn(4, dtype=torch.float64) * 0.1
    out = ex.moe_forward(x, router_w, w1, w2, w3, bias, 2)
    assert torch.allclose(out, moe_loop(x, router_w, w1, w2, w3, bias, 2), atol=1e-10), "sum every chosen expert's output"


def test_moe_all_experts_is_a_dense_mixture_and_shape_is_kept():
    router_w, w1, w2, w3 = _moe_params()
    x, bias = torch.randn(2, 5, 8, dtype=torch.float64), torch.zeros(4, dtype=torch.float64)
    out = ex.moe_forward(x, router_w, w1, w2, w3, bias, 4)
    assert out.shape == x.shape
    xf = x.reshape(-1, 8)
    s = torch.sigmoid(xf @ router_w.T)
    s = s / s.sum(-1, keepdim=True)
    dense = sum(s[:, e:e + 1] * (F.silu(xf @ w1[e].T) * (xf @ w3[e].T)) @ w2[e].T for e in range(4))
    assert torch.allclose(out.reshape(-1, 8), dense, atol=1e-10)


def test_moe_unused_expert_and_gradcheck():
    router_w, w1, w2, w3 = _moe_params(E=3, d=4, de=5)
    bias = torch.tensor([0.0, 0.0, -100.0], dtype=torch.float64)    # expert 2 never chosen
    x = torch.randn(6, 4, dtype=torch.float64, requires_grad=True)
    w2 = w2.clone().requires_grad_(True)
    out = ex.moe_forward(x, router_w, w1, w2, w3, bias, 2)
    assert torch.allclose(out, moe_loop(x.detach(), router_w, w1, w2.detach(), w3, bias, 2), atol=1e-10)
    assert torch.autograd.gradcheck(lambda a, b: ex.moe_forward(a, router_w, w1, b, w3, bias, 2), (x, w2))


# ---------------------------------------------------------------------------
# Exercise 9: Approach 3 (parametric fit)
# ---------------------------------------------------------------------------
def _isoflop_grid(budgets=(1e18, 1e19, 1e20, 1e21, 1e22), per=7):
    Ns, Ds = [], []
    for C in budgets:
        N = chin_opt(C)[0] * np.geomspace(0.2, 5, per)
        Ns.append(N), Ds.append(C / (6 * N))
    return np.concatenate(Ns), np.concatenate(Ds)


def test_fit_parametric_loss_recovers_noiseless_law():
    N, D = _isoflop_grid()
    fit = ex.fit_parametric_loss(N, D, chin_loss(N, D))
    assert set(fit) == {"E", "A", "B", "alpha", "beta"}
    assert abs(fit["alpha"] - 0.34) < 3e-3 and abs(fit["beta"] - 0.28) < 3e-3, f"noiseless data: recover the law, {fit}"
    assert abs(fit["E"] / 1.69 - 1) < 3e-3, fit


def test_fit_parametric_loss_is_robust_to_outliers():
    rng = np.random.default_rng(3)
    N, D = _isoflop_grid()
    L = chin_loss(N, D) * np.exp(rng.normal(0, 2e-3, N.size))
    bad = rng.choice(N.size, 4, replace=False)
    L[bad] *= 1.15                                               # four diverged or mis-logged runs
    fit = ex.fit_parametric_loss(N, D, L)
    assert abs(fit["alpha"] - 0.34) < 0.03 and abs(fit["beta"] - 0.28) < 0.03, f"Huber should ignore outliers: {fit}"
    C = 1e23
    pred = chin_loss(*chin_opt(C, **fit), **fit)
    true = chin_loss(*chin_opt(C))
    assert abs(pred / true - 1) < 0.01, "the fit should extrapolate the optimal loss 10x past the data"


# ---------------------------------------------------------------------------
# Exercise 10: MLA
# ---------------------------------------------------------------------------
def _mla_params(d=16, H=4, r=8, dn=6, dr=4, dv=5):
    g = torch.Generator().manual_seed(2)
    w = lambda o, i: torch.randn(o, i, generator=g, dtype=torch.float64) / i ** 0.5
    return dict(n_heads=H, w_dkv=w(r, d), w_uk=w(H * dn, r), w_uv=w(H * dv, r), w_kr=w(dr, d),
                w_qc=w(H * dn, d), w_qr=w(H * dr, d), w_o=w(d, H * dv))


def mla_reference(h, p):
    B, T, _ = h.shape
    H = p["n_heads"]
    dn, dv, dr = p["w_uk"].shape[0] // H, p["w_uv"].shape[0] // H, p["w_kr"].shape[0]
    pos = torch.arange(T)
    c = h @ p["w_dkv"].T
    k_c = (c @ p["w_uk"].T).view(B, T, H, dn).transpose(1, 2)
    v = (c @ p["w_uv"].T).view(B, T, H, dv).transpose(1, 2)
    k_r = rope_complex(h @ p["w_kr"].T, pos)[:, None].expand(B, H, T, dr)
    q_c = (h @ p["w_qc"].T).view(B, T, H, dn).transpose(1, 2)
    q_r = rope_complex((h @ p["w_qr"].T).view(B, T, H, dr).transpose(1, 2), pos)
    y = F.scaled_dot_product_attention(torch.cat([q_c, q_r], -1), torch.cat([k_c, k_r], -1), v, is_causal=True)
    return y.transpose(1, 2).reshape(B, T, H * dv) @ p["w_o"].T


def test_mla_naive_matches_reference():
    p, h = _mla_params(), torch.randn(2, 7, 16, dtype=torch.float64)
    assert torch.allclose(ex.mla_attention(h, p), mla_reference(h, p), atol=1e-10), "scores use [q_C; q_R] . [k_C; k_R]"


def test_mla_absorbed_equals_naive():
    p, h = _mla_params(), torch.randn(2, 9, 16, dtype=torch.float64)
    a, b = ex.mla_attention(h, p, absorb=True), ex.mla_attention(h, p, absorb=False)
    assert torch.allclose(a, b, atol=1e-10), "folding W_uk into q and W_uv into the output changes nothing"
    assert torch.allclose(a, mla_reference(h, p), atol=1e-10)


def test_mla_is_causal_in_both_forms():
    p, h = _mla_params(), torch.randn(1, 8, 16, dtype=torch.float64)
    h2 = h.clone()
    h2[:, 5:] = torch.randn(1, 3, 16, dtype=torch.float64)
    for absorb in (False, True):
        a, b = ex.mla_attention(h, p, absorb=absorb), ex.mla_attention(h2, p, absorb=absorb)
        assert torch.allclose(a[:, :5], b[:, :5], atol=1e-12), "future tokens must not change earlier outputs"


# ---------------------------------------------------------------------------
# Debug drill: KV cache + RoPE
# ---------------------------------------------------------------------------
def test_kv_rope_cached_logits_match_full_forward():
    torch.manual_seed(0)
    m = dbg_rope.TinyLM().eval()
    ids = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        full, _ = m(ids)
        logits, cache = m(ids[:, :5])
        steps = [logits]
        for t in range(5, 12):
            logits, cache = m(ids[:, t:t + 1], cache)
            steps.append(logits)
    assert torch.allclose(torch.cat(steps, 1), full, atol=1e-5), "token t in a decode step must be rotated by position t"


def test_kv_rope_generate_matches_no_cache():
    torch.manual_seed(1)
    m = dbg_rope.TinyLM().eval()
    prompt = torch.randint(0, 64, (3, 4))
    ids = prompt
    with torch.no_grad():
        for _ in range(8):
            ids = torch.cat([ids, m(ids)[0][:, -1].argmax(-1, keepdim=True)], 1)
    assert torch.equal(dbg_rope.generate(m, prompt, 8), ids), "cached and uncached greedy decoding must agree"


# ---------------------------------------------------------------------------
# Debug drill: MoE combine
# ---------------------------------------------------------------------------
def _moe_combine_loop(m, x):
    probs = m.router(x).softmax(-1)
    gate, idx = probs.topk(m.top_k, dim=-1)
    gate = gate / gate.sum(-1, keepdim=True)
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(m.top_k):
            e = idx[t, j]
            out[t] += gate[t, j] * (F.gelu(x[t] @ m.w_in[e]) @ m.w_out[e])
    return out


@pytest.mark.parametrize("k", [2, 3])
def test_moe_combine_matches_per_token_loop(k):
    torch.manual_seed(0)
    m = dbg_moe.TopKMoE(top_k=k)
    x = torch.randn(10, 16)
    with torch.no_grad():
        assert torch.allclose(m(x), _moe_combine_loop(m, x), atol=1e-5), "every chosen expert must contribute"


def test_moe_combine_uniform_router_averages_all_experts():
    torch.manual_seed(0)
    m = dbg_moe.TopKMoE(n_experts=4, top_k=4)
    with torch.no_grad():
        m.router.weight.zero_()                                    # uniform probabilities: gate 1/4 each
        x = torch.randn(5, 16)
        mean = torch.stack([F.gelu(x @ m.w_in[e]) @ m.w_out[e] for e in range(4)]).mean(0)
        assert torch.allclose(m(x), mean, atol=1e-5), "top_k = n_experts with a uniform router is the expert average"
