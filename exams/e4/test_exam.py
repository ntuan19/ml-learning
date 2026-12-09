"""Exam 4 (final), Part B grader: run `python exams/e4/test_exam.py` for your weighted score.

    python exams/e4/test_exam.py                 # score table, out of 100 (pass mark 80)
    python -m pytest exams/e4 -q                 # the raw test results
    python -m pytest exams/e4 -q -k b5           # one problem

Don't read this file during the exam: it contains reference implementations. Points per
problem (a problem's score is its points times the share of its tests that pass):

    B1 crossmodal_recall          14 points   (Weeks 19, 20)
    B2 ddim_sample                18 points   (Weeks 2, 18)
    B3 retrieval_release_gate     20 points   (Weeks 20, 22, 24)
    B4 gptq_quantize              22 points   (Weeks 1, 23)
    B5 paged_prefill_attention    26 points   (Weeks 7, 10, 11, 23)

References: loop-based reference implementations written independently of the vectorized
answer key, closed forms (point-mass and Gaussian data for DDIM, the DDPM ancestral sampler,
hand-computed nDCG), round-to-nearest quantization, a dense gather plus
F.scaled_dot_product_attention, and properties (tie handling, scale invariance, pairing,
antisymmetry, error feedback beating rounding, garbage isolation, dtype round trips). Every
test fails against the blank stubs; see `python check.py --verify exams/e4`.
CPU only; the whole file runs in a few seconds.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root, for `python exams/e4/test_exam.py`
from mlgrade import load  # noqa: E402

ex = load(__file__, "exam")

POINTS = {"b1": 14, "b2": 18, "b3": 20, "b4": 22, "b5": 26}


# ===========================================================================
# B1 crossmodal_recall (14 points)
# ===========================================================================
def _recall_ref(img, txt, g, ks):
    img = img.double() / img.double().norm(dim=1, keepdim=True).clamp_min(1e-12)
    txt = txt.double() / txt.double().norm(dim=1, keepdim=True).clamp_min(1e-12)
    S = img @ txt.T
    t2i = []
    for j in range(S.shape[1]):
        t2i.append(1 + sum(1 for i in range(S.shape[0]) if i != g[j] and S[i, j] >= S[g[j], j]))
    i2t = []
    for i in range(S.shape[0]):
        best = max(S[i, j] for j in range(S.shape[1]) if g[j] == i)
        i2t.append(1 + sum(1 for j in range(S.shape[1]) if g[j] != i and S[i, j] >= best))
    t2i, i2t = np.array(t2i), np.array(i2t)
    return i2t, t2i, {k: float(np.mean(i2t <= k)) for k in ks}, {k: float(np.mean(t2i <= k)) for k in ks}


def _pairs(n_img=7, n_txt=20, d=6, seed=0, noise=1.0):
    gen = torch.Generator().manual_seed(seed)
    img = torch.randn(n_img, d, generator=gen)
    g = torch.cat([torch.arange(n_img), torch.randint(0, n_img, (n_txt - n_img,), generator=gen)])
    g = g[torch.randperm(n_txt, generator=gen)]
    txt = img[g] + noise * torch.randn(n_txt, d, generator=gen)
    return img, txt, g


def test_b1_matches_reference():
    img, txt, g = _pairs(seed=1)
    out = ex.crossmodal_recall(img, txt, g, ks=(1, 3, 5))
    i2t, t2i, ri, rt = _recall_ref(img, txt, g.tolist(), (1, 3, 5))
    assert out["i2t_ranks"].dtype == torch.int64 and out["t2i_ranks"].dtype == torch.int64
    assert np.array_equal(out["t2i_ranks"].numpy(), t2i), "t2i rank = 1 + images scoring >= the right one"
    assert np.array_equal(out["i2t_ranks"].numpy(), i2t), "i2t: the image's BEST caption, against negatives only"
    for k in (1, 3, 5):
        assert math.isclose(out["i2t"][k], ri[k]) and math.isclose(out["t2i"][k], rt[k])


def test_b1_any_caption_counts_for_i2t():
    img = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    txt = torch.tensor([[-1.0, 0.2], [1.0, 0.0], [0.0, 1.0]])    # image 0's first caption is awful, its second perfect
    g = torch.tensor([0, 0, 1])
    out = ex.crossmodal_recall(img, txt, g, ks=(1,))
    assert out["i2t_ranks"].tolist() == [1, 1], "an image is found as soon as ANY of its captions is"
    assert out["t2i_ranks"].tolist() == [2, 1, 1] and math.isclose(out["t2i"][1], 2 / 3)


def test_b1_ties_are_pessimistic():
    img, txt = torch.ones(4, 3), torch.ones(9, 3)                # every similarity is exactly 1
    g = torch.tensor([0, 1, 2, 3, 0, 0, 1, 2, 3])
    out = ex.crossmodal_recall(img, txt, g, ks=(1, 4))
    assert out["t2i_ranks"].tolist() == [4] * 9, "a tie must count against the query"
    n_caps = torch.bincount(g).tolist()
    assert out["i2t_ranks"].tolist() == [1 + 9 - c for c in n_caps], "count negatives only, ties included"
    assert out["t2i"][1] == 0.0 and out["t2i"][4] == 1.0


def test_b1_cosine_not_dot_product():
    img, txt, g = _pairs(seed=2, noise=0.6)
    gen = torch.Generator().manual_seed(3)
    big_img = img * torch.exp(3 * torch.randn(img.shape[0], 1, generator=gen))  # wildly different norms
    big_txt = txt * torch.exp(3 * torch.randn(txt.shape[0], 1, generator=gen))
    a = ex.crossmodal_recall(img, txt, g)
    b = ex.crossmodal_recall(big_img, big_txt, g)
    assert torch.equal(a["t2i_ranks"], b["t2i_ranks"]) and torch.equal(a["i2t_ranks"], b["i2t_ranks"]), \
        "normalize the rows: recall must not depend on embedding norms"
    _, t2i, _, _ = _recall_ref(big_img, big_txt, g.tolist(), (1,))
    assert np.array_equal(b["t2i_ranks"].numpy(), t2i)


def test_b1_similarities_in_float64():
    img = torch.tensor([[1.0, 0.0], [1.0, 1e-4]])                # cosines with caption 0: 1 and 1 - 5e-9
    txt = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    out = ex.crossmodal_recall(img, txt, torch.tensor([0, 1]), ks=(1,))
    assert out["t2i_ranks"][0].item() == 1, "in float32 the two cosines tie at 1.0 (rank 2): compute S in float64"


def test_b1_errors():
    img, txt = torch.randn(3, 4), torch.randn(4, 4)
    with pytest.raises(ValueError):
        ex.crossmodal_recall(img, txt, torch.tensor([0, 0, 1, 1]))   # image 2 has no caption
    with pytest.raises(ValueError):
        ex.crossmodal_recall(img, txt, torch.tensor([0, 1, 2, 3]))   # index 3 is out of range
    with pytest.raises(ValueError):
        ex.crossmodal_recall(img, txt, torch.tensor([0, 1, 2, 2]), ks=(0, 1))


# ===========================================================================
# B2 ddim_sample (18 points)
# ===========================================================================
def _abar(T=1000):
    betas = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
    return torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(1 - betas, 0)]), betas


def _gauss_eps(ab, m, s):
    """The exact noise predictor when the data are N(m, s^2) in every coordinate."""
    def eps(x, t):
        a = ab[t].to(x.dtype).view(-1, *[1] * (x.dim() - 1))
        return (1 - a).sqrt() * (x - a.sqrt() * m) / (a * s**2 + 1 - a)
    return eps


def _ddim_ref(eps_model, x, ab, ts, eta, gen):
    ts = list(ts) + [0]
    for t, s in zip(ts[:-1], ts[1:]):
        a, a_s = ab[t].item(), ab[s].item()
        e = eps_model(x, torch.full((x.shape[0],), t, dtype=torch.long))
        x0 = (x - math.sqrt(1 - a) * e) / math.sqrt(a)
        var = eta**2 * (1 - a_s) / (1 - a) * (1 - a / a_s)
        x = math.sqrt(a_s) * x0 + math.sqrt(max(1 - a_s - var, 0.0)) * e
        if var > 0:
            x = x + math.sqrt(var) * torch.randn(x.shape, generator=gen, dtype=x.dtype)
    return x


def test_b2_point_mass_data_is_recovered():
    ab, _ = _abar()
    c = torch.tensor([0.3, -1.2, 2.0], dtype=torch.float64)
    eps = lambda x, t: (x - ab[t].sqrt()[:, None] * c) / (1 - ab[t]).sqrt()[:, None]   # exact for data = c
    x_T = torch.randn(5, 3, dtype=torch.float64)
    for ts, eta in [([1000], 0.0), ([1000, 700, 300, 50], 0.0), ([900, 500, 10], 0.8)]:
        out = ex.ddim_sample(eps, x_T, ab, ts, eta=eta, generator=torch.Generator().manual_seed(0))
        assert torch.allclose(out, c.expand(5, 3), atol=1e-9), f"data = c must come back exactly ({ts}, eta={eta})"


def test_b2_one_step_returns_posterior_mean():
    ab, _ = _abar()
    m, s = 1.5, 0.4
    x_T = torch.randn(64, 2, dtype=torch.float64)
    out = ex.ddim_sample(_gauss_eps(ab, m, s), x_T, ab, [1000])
    a = ab[1000]
    ref = m + a.sqrt() * s**2 * (x_T - a.sqrt() * m) / (a * s**2 + 1 - a)   # E[x0 | x_T]: almost the data mean
    assert torch.allclose(out, ref, atol=1e-12), "one step from T returns x0_hat = E[x0 | x_T]"


def test_b2_matches_reference_strided_with_noise():
    ab, _ = _abar()
    eps = _gauss_eps(ab, -0.5, 0.7)
    x_T = torch.randn(16, 4, dtype=torch.float64)
    ts = list(range(1000, 0, -111))
    out = ex.ddim_sample(eps, x_T, ab, ts, eta=0.6, generator=torch.Generator().manual_seed(7))
    ref = _ddim_ref(eps, x_T, ab, ts, 0.6, torch.Generator().manual_seed(7))
    assert torch.allclose(out, ref, atol=1e-10), "sigma from eta, the direction term, one draw per noisy step"


def test_b2_eta_one_is_ddpm_ancestral():
    T = 50
    betas = torch.linspace(1e-3, 0.2, T, dtype=torch.float64)
    ab = torch.cat([torch.ones(1, dtype=torch.float64), torch.cumprod(1 - betas, 0)])
    eps = _gauss_eps(ab, 0.8, 0.5)
    x_T = torch.randn(32, 3, dtype=torch.float64)
    out = ex.ddim_sample(eps, x_T, ab, list(range(T, 0, -1)), eta=1.0, generator=torch.Generator().manual_seed(3))
    gen, x = torch.Generator().manual_seed(3), x_T.clone()
    for t in range(T, 0, -1):                                      # DDPM eqs. 6-7 in the (x0, x_t) form
        b, a, a_prev = betas[t - 1].item(), ab[t].item(), ab[t - 1].item()
        x0 = (x - math.sqrt(1 - a) * eps(x, torch.full((32,), t))) / math.sqrt(a)
        mean = math.sqrt(a_prev) * b / (1 - a) * x0 + math.sqrt(1 - b) * (1 - a_prev) / (1 - a) * x
        var = (1 - a_prev) / (1 - a) * b
        x = mean + (math.sqrt(var) * torch.randn(x.shape, generator=gen, dtype=x.dtype) if var > 0 else 0)
    assert torch.allclose(out, x, atol=1e-9), "eta = 1 over every step is DDPM with beta-tilde"


def test_b2_deterministic_ode_reaches_the_quantile_map():
    ab, _ = _abar()
    m, s = 2.0, 0.5
    x_T = torch.randn(200, 1, dtype=torch.float64)
    gen = torch.Generator().manual_seed(11)
    state = gen.get_state().clone()
    out = ex.ddim_sample(_gauss_eps(ab, m, s), x_T, ab, list(range(1000, 0, -1)), eta=0.0, generator=gen)
    assert torch.equal(gen.get_state(), state), "eta = 0 must not draw any noise"
    a = ab[1000]
    exact = m + s * (x_T - a.sqrt() * m) / (a * s**2 + 1 - a).sqrt()    # the probability-flow ODE's map
    assert (out - exact).abs().max() < 5e-3, "1000 deterministic steps follow the ODE"
    one = ex.ddim_sample(_gauss_eps(ab, m, s), x_T, ab, [1000])
    assert (one - exact).abs().max() > 0.2, "sanity: one step does not"


def test_b2_model_gets_integer_timesteps_shape_dtype():
    ab, _ = _abar(100)
    calls = []

    def eps(x, t):
        assert t.dtype == torch.long and t.shape == (x.shape[0],), "t is a (B,) int64 tensor"
        calls.append(int(t[0]))
        return 0.1 * x

    x_T = torch.randn(3, 2, 4, 4)
    out = ex.ddim_sample(eps, x_T, ab, [100, 60, 20, 5], eta=0.3, generator=torch.Generator().manual_seed(0))
    assert calls == [100, 60, 20, 5], "one model call per timestep, in order"
    assert out.shape == x_T.shape and out.dtype == torch.float32


def test_b2_validation():
    ab, _ = _abar(100)
    eps = lambda x, t: x
    x = torch.randn(2, 2)
    for ts, eta in [([], 0.0), ([20, 50], 0.0), ([50, 50], 0.0), ([50, 0], 0.0), ([101], 0.0), ([50], 1.5)]:
        with pytest.raises(ValueError):
            ex.ddim_sample(eps, x, ab, ts, eta=eta, generator=torch.Generator())


# ===========================================================================
# B3 retrieval_release_gate (20 points)
# ===========================================================================
def _ndcg_ref(qrel, run, k):
    seen, top = set(), []
    for d in run:
        if d not in seen:
            seen.add(d)
            top.append(d)
    top = top[:k]
    dcg = sum(qrel.get(d, 0) / math.log2(r + 1) for r, d in enumerate(top, start=1))
    grades = sorted([g for g in qrel.values() if g > 0], reverse=True)[:k]
    idcg = sum(g / math.log2(r + 1) for r, g in enumerate(grades, start=1))
    return None if idcg == 0 else dcg / idcg


def _gate_ref(qrels, a, b, k, alpha, margin, n_boot, seed):
    from scipy.stats import norm
    rows = [(_ndcg_ref(q, x, k), _ndcg_ref(q, y, k)) for q, x, y in zip(qrels, a, b)]
    rows = [r for r in rows if r[0] is not None]
    champ, chal = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    d, n = chal - champ, len(rows)
    se = np.std(d, ddof=1) / math.sqrt(n)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    lcb = np.quantile(d[idx].mean(1), alpha)
    return dict(champ=champ, chal=chal, n=n, diff=d.mean(), se=se, lcb_boot=lcb,
                lcb_normal=d.mean() - norm.ppf(1 - alpha) * se, promote=lcb > -margin)


def _random_runs(m=30, n_docs=25, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    qrels, a, b = [], [], []
    for q in range(m):
        docs = [f"q{q}d{i}" for i in range(n_docs)]
        grades = rng.choice([0, 0, 0, 1, 2, 3], size=n_docs)
        qrels.append({d: int(g) for d, g in zip(docs, grades) if rng.random() < 0.8})
        noise_a, noise_b = rng.normal(size=n_docs), rng.normal(size=n_docs)
        a.append([docs[i] for i in np.argsort(-(grades + 1.5 * noise_a))][:15])
        b.append([docs[i] for i in np.argsort(-(grades + (1.5 - shift) * noise_b))][:15])
    return qrels, a, b


def test_b3_ndcg_by_hand():
    qrels = [{"d1": 2, "d2": 1, "d5": 1}, {"x": 1}]
    champ = [["d3", "d7", "d1", "d9", "d2"], ["x"]]
    chal = [["d1", "d2", "d5"], ["y", "x"]]
    out = ex.retrieval_release_gate(qrels, champ, chal, k=5, n_boot=50)
    assert np.allclose(out["ndcg_champ"], [0.44295238679582505, 1.0], atol=1e-12), "linear gain, log2(i + 1)"
    assert np.allclose(out["ndcg_chal"], [1.0, 1 / math.log2(3)], atol=1e-12)
    assert out["n"] == 2 and math.isclose(out["diff"], ((1 - 0.44295238679582505) + (1 / math.log2(3) - 1)) / 2)


def test_b3_matches_reference():
    qrels, a, b = _random_runs(seed=1, shift=0.5)
    out = ex.retrieval_release_gate(qrels, a, b, k=10, alpha=0.1, margin=0.01, n_boot=500, seed=4)
    ref = _gate_ref(qrels, a, b, 10, 0.1, 0.01, 500, 4)
    assert out["n"] == ref["n"]
    assert np.allclose(out["ndcg_champ"], ref["champ"], atol=1e-12) and np.allclose(out["ndcg_chal"], ref["chal"], atol=1e-12)
    for key in ("diff", "se", "lcb_normal", "lcb_boot"):
        assert math.isclose(out[key], ref[key], rel_tol=1e-9, abs_tol=1e-12), f"{key} differs from the reference"
    assert out["promote"] == ref["promote"]


def test_b3_dedupe_then_truncate():
    qrels = [{"a": 2, "b": 1}, {"a": 1}]
    out = ex.retrieval_release_gate(qrels, [["a", "a", "b"], ["z", "a"]], [["a", "b"], ["a"]], k=2, n_boot=10)
    assert np.allclose(out["ndcg_champ"], [1.0, 1 / math.log2(3)]), "a repeated doc counts once, then cut at k"
    assert np.all(out["ndcg_champ"] <= 1.0 + 1e-12)


def test_b3_drops_queries_without_relevant_docs():
    qrels = [{"a": 1}, {}, {"b": 0}, {"c": 2, "d": 1}]
    runs = [["a"], ["a"], ["b"], ["d", "c"]]
    out = ex.retrieval_release_gate(qrels, runs, [["x", "a"], ["a"], ["b"], ["c", "d"]], k=3, n_boot=10)
    assert out["n"] == 2 and out["ndcg_champ"].shape == (2,), "IDCG = 0 queries are dropped"
    with pytest.raises(ValueError):
        ex.retrieval_release_gate([{}, {"a": 0}, {"a": 1}], [["a"]] * 3, [["a"]] * 3)


def test_b3_pairing_detects_a_small_consistent_gain():
    rng = np.random.default_rng(5)
    qrels, champ, chal = [], [], []
    for q in range(60):                       # per-query difficulty varies a lot; the challenger is better by one rank
        docs = [f"{q}-{i}" for i in range(12)]
        pos = int(rng.integers(1, 10))
        qrels.append({docs[0]: 1})
        order = docs[1:pos + 1] + [docs[0]] + docs[pos + 1:]
        champ.append(order)
        chal.append(order[:pos - 1] + [docs[0]] + order[pos - 1:pos] + order[pos + 1:])
    out = ex.retrieval_release_gate(qrels, champ, chal, k=10, n_boot=2000, seed=0)
    ref = _gate_ref(qrels, champ, chal, 10, 0.05, 0.0, 2000, 0)
    assert out["diff"] > 0 and out["lcb_boot"] > 0 and out["promote"], "resample QUERIES, keep the pairs"
    assert math.isclose(out["lcb_boot"], ref["lcb_boot"], rel_tol=1e-12)
    assert math.isclose(out["se"], ref["se"], rel_tol=1e-12)


def test_b3_antisymmetry_identity_and_margin():
    qrels, a, b = _random_runs(seed=2, shift=0.3)
    ab = ex.retrieval_release_gate(qrels, a, b, n_boot=200)
    ba = ex.retrieval_release_gate(qrels, b, a, n_boot=200)
    assert math.isclose(ab["diff"], -ba["diff"], abs_tol=1e-15) and math.isclose(ab["se"], ba["se"])
    same = ex.retrieval_release_gate(qrels, a, a, n_boot=200)
    assert same["diff"] == 0 and same["se"] == 0 and same["lcb_boot"] == 0
    assert not same["promote"], "margin 0 asks for superiority: a tie must not ship"
    assert ex.retrieval_release_gate(qrels, a, a, margin=0.01, n_boot=200)["promote"], "non-inferior within the margin"
    z = (ab["diff"] - ab["lcb_normal"]) / ab["se"]
    assert math.isclose(z, 1.6448536269514722, rel_tol=1e-9), "one-sided: z_0.95, not z_0.975"


def test_b3_gate_uses_the_bootstrap_bound():
    qrels, a, b = _random_runs(seed=4)
    ref = _gate_ref(qrels, a, b, 10, 0.05, 0.0, 2000, 0)
    margin = -(ref["lcb_boot"] + ref["lcb_normal"]) / 2          # between the two bounds: they disagree here
    assert (ref["lcb_boot"] > -margin) != (ref["lcb_normal"] > -margin)
    out = ex.retrieval_release_gate(qrels, a, b, margin=margin, n_boot=2000, seed=0)
    assert out["promote"] == bool(ref["lcb_boot"] > -margin), "promote = lcb_boot > -margin (not the normal bound)"


def test_b3_validation():
    with pytest.raises(ValueError):
        ex.retrieval_release_gate([{"a": 1}, {"a": 1}], [["a"], ["a"]], [["a"]])
    with pytest.raises(ValueError):
        ex.retrieval_release_gate([{"a": 1}, {"a": 1}], [["a"], ["a"]], [["a"], ["a"]], k=0)


# ===========================================================================
# B4 gptq_quantize (22 points)
# ===========================================================================
def _gptq_ref(W, X, n_bits, damp):
    """Algorithm 1 written the long way: Hinv updated by Gaussian elimination (OBS), no Cholesky."""
    W = W.double().clone()
    X = X.double()
    qmax = 2 ** (n_bits - 1) - 1
    scale = W.abs().amax(1).clamp_min(1e-8) / qmax
    H = X.T @ X
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.diag(H).mean() * torch.eye(H.shape[0], dtype=H.dtype)
    Hinv = torch.linalg.inv(H)
    codes = torch.zeros_like(W)
    d = W.shape[1]
    for j in range(d):
        c = torch.clamp(torch.round(W[:, j] / scale), -qmax, qmax)
        codes[:, j] = c
        err = (W[:, j] - c * scale) / Hinv[j, j]
        W[:, j:] -= torch.outer(err, Hinv[j, j:])                 # OBS update of the remaining weights
        Hinv = Hinv - torch.outer(Hinv[:, j], Hinv[j, :]) / Hinv[j, j]   # remove column j from the problem
    return codes, scale


def _layer_data(out=16, inp=32, n=256, seed=0, corr=0.9):
    gen = torch.Generator().manual_seed(seed)
    W = torch.randn(out, inp, generator=gen, dtype=torch.float64)
    Z = torch.randn(n, inp, generator=gen, dtype=torch.float64)
    X = corr * Z[:, :1] + (1 - corr) * Z + 0.3 * Z.roll(1, dims=1)          # strongly correlated inputs
    return W, X


def _rtn(W, n_bits):
    qmax = 2 ** (n_bits - 1) - 1
    scale = W.double().abs().amax(1).clamp_min(1e-8) / qmax
    return torch.clamp(torch.round(W.double() / scale[:, None]), -qmax, qmax), scale


def _err(W, X, codes, scale):
    return torch.linalg.norm(X.double() @ (W.double() - codes.double() * scale.double()[:, None]).T).item()


def test_b4_matches_reference():
    for bits, damp, seed in [(4, 0.01, 1), (3, 0.05, 2)]:
        W, X = _layer_data(seed=seed)
        codes, scale = ex.gptq_quantize(W, X, n_bits=bits, damp=damp)
        rc, rs = _gptq_ref(W, X, bits, damp)
        assert codes.dtype == torch.int8 and scale.dtype == torch.float32 and scale.shape == (16,)
        assert (codes.double() == rc).double().mean() > 0.99, "upper Cholesky factor of H^-1, error / U[j, j]"
        assert math.isclose(_err(W, X, codes, scale), _err(W, X, rc, rs), rel_tol=1e-3)


def test_b4_beats_round_to_nearest():
    W, X = _layer_data(seed=3)
    codes, scale = ex.gptq_quantize(W, X, n_bits=4)
    rc, rs = _rtn(W, 4)
    assert _err(W, X, codes, scale) < 0.8 * _err(W, X, rc, rs), "error feedback must beat plain rounding"


def test_b4_identity_hessian_is_rtn():
    gen = torch.Generator().manual_seed(4)
    Q, _ = torch.linalg.qr(torch.randn(64, 16, generator=gen, dtype=torch.float64))
    X = 8.0 * Q                                                   # X^T X = 64 I: nothing to compensate
    W = torch.randn(8, 16, generator=gen, dtype=torch.float64)
    codes, scale = ex.gptq_quantize(W, X, n_bits=4, damp=0.01)
    rc, rs = _rtn(W, 4)
    assert torch.equal(codes.double(), rc), "with H proportional to I, GPTQ is round-to-nearest"
    assert torch.allclose(scale.double(), rs, rtol=1e-6)


def test_b4_grid_and_scale_from_original_weights():
    W, X = _layer_data(seed=5)
    for bits in (2, 4, 8):
        codes, scale = ex.gptq_quantize(W, X, n_bits=bits)
        qmax = 2 ** (bits - 1) - 1
        assert codes.abs().max() <= qmax, "clamp to [-qmax, qmax]"
        assert torch.allclose(scale.double(), W.abs().amax(1) / qmax, rtol=1e-6), "scale from the ORIGINAL rows"
    codes, scale = ex.gptq_quantize(W, X, n_bits=8)
    assert _err(W, X, codes, scale) < 0.02 * torch.linalg.norm(X @ W.T).item()


def test_b4_dead_inputs_and_inputs_untouched():
    W, X = _layer_data(seed=6)
    X[:, [3, 17]] = 0.0
    W0, X0 = W.clone(), X.clone()
    codes, scale = ex.gptq_quantize(W, X, n_bits=4)
    assert torch.equal(W, W0) and torch.equal(X, X0), "work on a copy"
    assert torch.isfinite(scale).all() and not codes[:, [3, 17]].any(), "a dead input's weights quantize to 0"
    rc, _ = _gptq_ref(W, X, 4, 0.01)
    assert (codes.double() == rc).double().mean() > 0.99


def test_b4_float32_inputs():
    W, X = _layer_data(seed=7)
    codes, scale = ex.gptq_quantize(W.float(), X.float(), n_bits=4)
    rc, rs = _gptq_ref(W.float(), X.float(), 4, 0.01)
    assert codes.dtype == torch.int8 and (codes.double() == rc).double().mean() > 0.98, "compute in float64"


def test_b4_ill_conditioned_needs_float64():
    gen = torch.Generator().manual_seed(9)
    W = torch.randn(16, 32, generator=gen, dtype=torch.float64)
    Z = torch.randn(256, 32, generator=gen, dtype=torch.float64)
    X = Z[:, :1] + 1e-3 * Z                                       # nearly rank 1: fine in float64, breaks float32
    codes, scale = ex.gptq_quantize(W, X, n_bits=4, damp=1e-6)
    rc, rs = _gptq_ref(W, X, 4, 1e-6)
    assert (codes.double() == rc).double().mean() > 0.99, "do the work in float64 (float32 Cholesky breaks down here)"


# ===========================================================================
# B5 paged_prefill_attention (26 points)
# ===========================================================================
def _paged_setup(ctx, C, H=4, Hkv=2, Dh=8, bs=4, num_blocks=12, seed=0, dtype=torch.float32, garbage=float("nan")):
    gen = torch.Generator().manual_seed(seed)
    K = torch.randn(ctx, Hkv, Dh, generator=gen, dtype=torch.float64)
    V = torch.randn(ctx, Hkv, Dh, generator=gen, dtype=torch.float64)
    q = torch.randn(C, H, Dh, generator=gen, dtype=torch.float64)
    n_blk = -(-ctx // bs)
    phys = torch.randperm(num_blocks, generator=gen)[:n_blk]                    # scattered physical blocks
    k_cache = torch.full((num_blocks, bs, Hkv, Dh), garbage, dtype=torch.float64)
    v_cache = torch.full((num_blocks, bs, Hkv, Dh), garbage, dtype=torch.float64)
    for p in range(ctx):
        k_cache[phys[p // bs], p % bs] = K[p]
        v_cache[phys[p // bs], p % bs] = V[p]
    table = torch.cat([phys, torch.full((3,), -1)])                             # padded block table
    return q.to(dtype), k_cache.to(dtype), v_cache.to(dtype), table, K, V, q


def _dense_ref(q, K, V, start_pos, scale=None):
    C, H, Dh = q.shape
    g = H // K.shape[1]
    k = K.repeat_interleave(g, dim=1).transpose(0, 1)                           # (H, ctx, Dh)
    v = V.repeat_interleave(g, dim=1).transpose(0, 1)
    mask = torch.arange(K.shape[0])[None, :] <= (start_pos + torch.arange(C))[:, None]
    out = F.scaled_dot_product_attention(q.double().transpose(0, 1), k.double(), v.double(),
                                         attn_mask=mask, scale=scale)
    return out.transpose(0, 1)


def test_b5_matches_dense_reference_with_scattered_blocks():
    q, kc, vc, table, K, V, q64 = _paged_setup(ctx=11, C=5, seed=1, dtype=torch.float64)
    out = ex.paged_prefill_attention(q, kc, vc, table, start_pos=6)
    assert out.shape == (5, 4, 8) and out.dtype == torch.float64
    assert torch.allclose(out, _dense_ref(q64, K, V, 6), atol=1e-12), "positions through the block table"


def test_b5_bottom_right_causal_mask():
    q, kc, vc, table, K, V, q64 = _paged_setup(ctx=9, C=4, seed=2, dtype=torch.float64, garbage=0.0)
    out = ex.paged_prefill_attention(q, kc, vc, table, start_pos=5)
    top_left = F.scaled_dot_product_attention(                                  # the wrong corner, for contrast
        q64.transpose(0, 1), K.repeat_interleave(2, 1).transpose(0, 1), V.repeat_interleave(2, 1).transpose(0, 1),
        attn_mask=torch.ones(4, 9, dtype=torch.bool).tril()).transpose(0, 1)
    assert torch.allclose(out, _dense_ref(q64, K, V, 5), atol=1e-12), "query i sees keys 0 .. start_pos + i"
    assert not torch.allclose(out, top_left, atol=1e-3)


def test_b5_garbage_never_reaches_the_output():
    for garbage in (float("nan"), float("inf"), 1e30):
        q, kc, vc, table, K, V, q64 = _paged_setup(ctx=10, C=3, seed=3, garbage=garbage)
        out = ex.paged_prefill_attention(q, kc, vc, table, start_pos=7)
        assert torch.isfinite(out).all(), "read only the slots that hold positions < ctx"
        assert torch.allclose(out.double(), _dense_ref(q64, K, V, 7), atol=1e-5)


def test_b5_pure_prefill_is_causal_attention():
    q, kc, vc, table, K, V, q64 = _paged_setup(ctx=13, C=13, H=6, Hkv=6, seed=4, dtype=torch.float64)
    out = ex.paged_prefill_attention(q, kc, vc, table, start_pos=0)
    ref = F.scaled_dot_product_attention(q64.transpose(0, 1), K.transpose(0, 1), V.transpose(0, 1),
                                         is_causal=True).transpose(0, 1)
    assert torch.allclose(out, ref, atol=1e-12), "start_pos = 0, MHA: plain causal attention"


def test_b5_single_token_decode_and_gqa():
    q, kc, vc, table, K, V, q64 = _paged_setup(ctx=17, C=1, H=8, Hkv=2, bs=5, seed=5, dtype=torch.float64)
    out = ex.paged_prefill_attention(q, kc, vc, table, start_pos=16)
    assert torch.allclose(out, _dense_ref(q64, K, V, 16), atol=1e-12), "head h reads KV head h // 4"
    wrong = _dense_ref(q64, K.repeat(1, 4, 1), V.repeat(1, 4, 1), 16)          # h % n_kv: the tiled layout
    assert not torch.allclose(out, wrong, atol=1e-6)


def test_b5_stable_for_large_logits():
    q, kc, vc, table, K, V, q64 = _paged_setup(ctx=12, C=4, seed=6)
    out = ex.paged_prefill_attention(q * 300.0, kc, vc, table, start_pos=8)
    assert torch.isfinite(out).all(), "subtract the running max"
    assert torch.allclose(out.double(), _dense_ref(q64 * 300.0, K, V, 8), atol=1e-3)


def test_b5_low_precision_round_trip_and_custom_scale():
    for dtype in (torch.float16, torch.bfloat16):
        q, kc, vc, table, K, V, q64 = _paged_setup(ctx=10, C=6, seed=7, dtype=dtype)
        out = ex.paged_prefill_attention(q, kc, vc, table, start_pos=4)
        assert out.dtype == dtype, "return q's dtype"
        ref = _dense_ref(q.double(), kc.double()[table[:3]].reshape(-1, 2, 8)[:10],
                         vc.double()[table[:3]].reshape(-1, 2, 8)[:10], 4)
        assert torch.allclose(out.double(), ref, atol=2e-2), "accumulate in float32"
    q, kc, vc, table, K, V, q64 = _paged_setup(ctx=10, C=6, seed=8, dtype=torch.float64)
    out = ex.paged_prefill_attention(q, kc, vc, table, start_pos=4, scale=0.05)
    assert torch.allclose(out, _dense_ref(q64, K, V, 4, scale=0.05), atol=1e-12)


def test_b5_fp16_accumulates_in_float32():
    q, kc, vc, table, K, V, q64 = _paged_setup(ctx=96, C=4, bs=8, num_blocks=16, seed=10, dtype=torch.float16)
    phys = table[:12]
    kc[phys] = 0.0                                                # equal scores: every visible key gets the same weight
    vc[phys] = (1000 + torch.randn(12, 8, 2, 8, generator=torch.Generator().manual_seed(0))).half()
    out = ex.paged_prefill_attention(q, kc, vc, table, start_pos=92)
    ref = _dense_ref(q.double(), kc.double()[phys].reshape(-1, 2, 8), vc.double()[phys].reshape(-1, 2, 8), 92)
    assert torch.isfinite(out).all(), "an fp16 accumulator overflows (96 x 1000 > 65504): accumulate in float32"
    assert torch.allclose(out.double(), ref, atol=1.0)


def test_b5_validation():
    q, kc, vc, table, K, V, q64 = _paged_setup(ctx=10, C=3, H=4, Hkv=2, seed=9)
    with pytest.raises(ValueError):
        ex.paged_prefill_attention(q[:, :3], kc, vc, table, start_pos=7)          # 3 heads, 2 KV heads
    with pytest.raises(ValueError):
        ex.paged_prefill_attention(q, kc, vc, table[:2], start_pos=7)             # needs 3 blocks
    with pytest.raises(ValueError):
        ex.paged_prefill_attention(q, kc, vc, table, start_pos=10)                # ctx 13: block 3 is padding (-1)


# ===========================================================================
# Weighted score: python exams/e4/test_exam.py
# ===========================================================================
if __name__ == "__main__":
    tally = {k: [0, 0] for k in POINTS}

    class _Tally:
        def pytest_runtest_logreport(self, report):
            key = report.nodeid.split("::")[-1].split("_")[1]           # test_b3_... -> b3
            if key in tally and (report.when == "call" or (report.when == "setup" and report.outcome != "passed")):
                tally[key][1] += 1                                     # one count per test
                tally[key][0] += report.outcome == "passed"

    pytest.main([__file__, "-q", "-p", "no:cacheprovider"], plugins=[_Tally()])
    total = 0.0
    print(f"\n{'problem':<8} {'tests':>7} {'points':>8}")
    for key, pts in POINTS.items():
        passed, ran = tally[key]
        score = pts * passed / ran if ran else 0.0
        total += score
        print(f"{key.upper():<8} {passed:>3}/{ran:<3} {score:>5.1f}/{pts}")
    print(f"Part B: {total:.1f}/100  {'PASS' if total >= 80 else 'FAIL'} (pass mark 80)")
