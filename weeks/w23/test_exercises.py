"""Tests for Week 23: run `pytest weeks/w23 -q`, or one exercise with `-k <name>`.

References used: NumPy statistics (Ex 1), a step-by-step server simulation
(Ex 2), closed forms and brute force (Ex 3), round-to-nearest bounds and SQNR
(Ex 4), PyTorch's own float8_e4m3fn cast (Ex 5), a token-level model of the KV
pool (Ex 6), dense F.scaled_dot_product_attention (Ex 7), Monte Carlo against
the target distribution (Ex 8), TinyLM.forward with no cache (Ex 9) and hand
traces of the vLLM v1 scheduling rules (Ex 10). Every test fails against the
blank stubs and the buggy debug files; see `python check.py --verify weeks/w23`.
GPU tests are marked `gpu` and skip on a laptop.
"""
import math
import random

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mlgrade import load

ex = load(__file__)
dbg_int8 = load(__file__, "debug_int8_linear")
dbg_prefix = load(__file__, "debug_prefix_cache")


# ---------------------------------------------------------------------------
# Exercise 1: serving_metrics
# ---------------------------------------------------------------------------
def _req(ttft, latency, itl, n, success=True):
    return {"success": success, "ttft": ttft, "latency": latency, "itl": list(itl), "output_len": n}


def _three_requests():
    # Binary-exact times so the SLO comparisons below are exact.
    return [
        _req(0.125, 0.625, [0.125] * 4, 5),  # TPOT = 0.5 / 4 = 0.125
        _req(0.25, 0.25, [], 1),  # one token: no TPOT
        _req(0.375, 1.125, [0.25, 0.5], 3),  # TPOT = 0.75 / 2 = 0.375
        _req(0.0, 0.0, [], 0, success=False),
    ]


def test_serving_metrics_hand_example():
    m = ex.serving_metrics(_three_requests(), duration_s=2.0, percentiles=(50, 99.9))
    assert (m["completed"], m["failed"], m["total_output_tokens"]) == (3, 1, 9)
    assert m["request_throughput"] == pytest.approx(1.5) and m["output_throughput"] == pytest.approx(4.5)
    assert m["mean_tpot_ms"] == pytest.approx(250.0), (
        "TPOT = (latency - ttft) / (output_len - 1), and one-token replies are left out")
    assert m["mean_itl_ms"] == pytest.approx(1000 * 1.25 / 6), (
        "ITL pools every gap of every request; it is not the mean of per-request means")
    assert m["mean_ttft_ms"] == pytest.approx(250.0) and m["median_e2el_ms"] == pytest.approx(625.0)
    assert "p99.9_ttft_ms" in m and "p50_itl_ms" in m, "percentile keys look like p50 and p99.9"
    assert m["request_goodput"] is None, "no SLOs given: goodput is None"


def test_serving_metrics_matches_numpy_reference():
    rng = np.random.default_rng(3)
    reqs = []
    for _ in range(60):
        n = int(rng.integers(1, 40))
        ttft = float(rng.uniform(0.05, 2.0))
        itl = rng.exponential(0.03, size=n - 1).tolist()
        reqs.append(_req(ttft, ttft + sum(itl), itl, n, success=bool(rng.random() > 0.1)))
    m = ex.serving_metrics(reqs, duration_s=17.0, percentiles=(90, 99))
    ok = [r for r in reqs if r["success"]]
    series = {
        "ttft": [r["ttft"] for r in ok],
        "tpot": [(r["latency"] - r["ttft"]) / (r["output_len"] - 1) for r in ok if r["output_len"] > 1],
        "itl": [g for r in ok for g in r["itl"]],
        "e2el": [r["latency"] for r in ok],
    }
    for name, v in series.items():
        v = np.array(v) * 1000
        assert m[f"mean_{name}_ms"] == pytest.approx(v.mean())
        assert m[f"median_{name}_ms"] == pytest.approx(np.median(v))
        assert m[f"std_{name}_ms"] == pytest.approx(v.std()), "std is the population std (ddof = 0)"
        assert m[f"p90_{name}_ms"] == pytest.approx(np.percentile(v, 90))
        assert m[f"p99_{name}_ms"] == pytest.approx(np.percentile(v, 99))
    assert m["output_throughput"] == pytest.approx(sum(r["output_len"] for r in ok) / 17.0)


def test_serving_metrics_goodput_is_inclusive_and_counts_one_token_replies():
    reqs = _three_requests()
    m = ex.serving_metrics(reqs, 2.0, goodput={"ttft": 250, "tpot": 125})
    assert m["request_goodput"] == pytest.approx(1.0), (
        "2 good requests in 2 s: an SLO equal to the metric passes, and a one-token reply "
        "counts as TPOT = 0")
    m = ex.serving_metrics(reqs, 2.0, goodput={"e2el": 700})
    assert m["request_goodput"] == pytest.approx(1.0), "SLOs are in milliseconds"


def test_serving_metrics_bundled_tokens_and_empty_run():
    # Speculative decoding streams several tokens per chunk: 5 tokens arrive in 3 chunks
    # at 100, 140 and 180 ms. ITL sees 2 gaps of 40 ms; TPOT spreads 80 ms over 4 tokens.
    m = ex.serving_metrics([_req(0.1, 0.18, [0.04, 0.04], 5)], 1.0)
    assert m["mean_itl_ms"] == pytest.approx(40.0) and m["mean_tpot_ms"] == pytest.approx(20.0), (
        "ITL and TPOT differ when chunks carry several tokens")
    m = ex.serving_metrics([_req(0.0, 0.0, [], 0, success=False)], 1.0)
    assert m["completed"] == 0 and m["failed"] == 1
    assert m["mean_ttft_ms"] == 0.0 and m["p99_itl_ms"] == 0.0, "empty metric lists report 0"


# ---------------------------------------------------------------------------
# Exercise 2: operating_point
# ---------------------------------------------------------------------------
def _simulate_server(rate, n_out, t0, t1, max_batch, horizon=60.0):
    """Step-by-step server: arrivals every 1/rate s; each step decodes one token for
    every running request and takes t0 + t1 * B. Returns the time-averaged batch, the
    mean TPOT (after a warm-up quarter) and the queue length at the end."""
    arrivals = np.arange(0.0, horizon, 1.0 / rate)
    t, i, waiting, warm = 0.0, 0, 0, horizon / 4
    left, start, area, span, tpots = [], [], 0.0, 0.0, []
    while t < horizon:
        while i < len(arrivals) and arrivals[i] <= t:
            waiting, i = waiting + 1, i + 1
        while waiting and len(left) < max_batch:
            waiting -= 1
            left.append(n_out)
            start.append(t)
        if not left:
            t = arrivals[i] if i < len(arrivals) else horizon
            continue
        dt = t0 + t1 * len(left)
        if t > warm:
            area, span = area + len(left) * dt, span + dt
        t += dt
        keep = [(r - 1, s) for r, s in zip(left, start) if r > 1]
        tpots += [(t - s) / n_out for r, s in zip(left, start) if r == 1 and s > warm]
        left, start = [r for r, _ in keep], [s for _, s in keep]
    return area / span, float(np.mean(tpots)), waiting


def test_operating_point_hand_example():
    op = ex.operating_point(8.0, 200, 0.010, 0.0002, 256)
    # B = rate * n * t0 / (1 - rate * n * t1) = 16 / 0.68
    assert op["batch"] == pytest.approx(16 / 0.68), "solve B = rate * n_out * (t0 + t1 * B) for B"
    assert op["tpot"] == pytest.approx(0.010 + 0.0002 * 16 / 0.68)
    assert op["latency"] == pytest.approx(200 * op["tpot"])
    assert op["throughput"] == pytest.approx(1600.0) and op["saturated"] is False
    assert op["max_rate"] == pytest.approx(256 / (200 * (0.010 + 0.0002 * 256)))


def test_operating_point_littles_law_and_monotone():
    n, t0, t1, bmax = 100, 0.008, 0.0003, 128
    prev = None
    for rate in np.linspace(0.5, 25.0, 12):
        op = ex.operating_point(float(rate), n, t0, t1, bmax)
        assert not op["saturated"]
        assert op["batch"] == pytest.approx(rate * op["latency"]), "Little's law: B = rate * latency"
        assert op["tpot"] == pytest.approx(t0 + t1 * op["batch"])
        assert op["throughput"] == pytest.approx(rate * n)
        if prev is not None:
            assert op["batch"] > prev["batch"] and op["tpot"] > prev["tpot"], "more load, bigger and slower batches"
        prev = op


def test_operating_point_saturation_threshold():
    n, t0, t1, bmax = 200, 0.010, 0.0002, 256
    t_max = t0 + t1 * bmax
    max_rate = bmax / (n * t_max)
    below = ex.operating_point(0.999 * max_rate, n, t0, t1, bmax)
    assert below["saturated"] is False and 250 < below["batch"] <= bmax
    above = ex.operating_point(1.001 * max_rate, n, t0, t1, bmax)
    assert above["saturated"] is True and above["batch"] == bmax
    assert math.isinf(above["latency"]), "past max_rate the queue grows without bound"
    assert above["throughput"] == pytest.approx(bmax / t_max) and above["tpot"] == pytest.approx(t_max)
    assert above["max_rate"] == pytest.approx(max_rate)


def test_operating_point_matches_simulation():
    n, t0, t1, bmax = 50, 0.010, 0.0005, 64
    for rate in (2.0, 10.0, 20.0, 28.0):
        op = ex.operating_point(rate, n, t0, t1, bmax)
        batch, tpot, queue = _simulate_server(rate, n, t0, t1, bmax)
        assert op["batch"] == pytest.approx(batch, rel=0.01), f"rate {rate}: batch vs simulation"
        assert op["tpot"] == pytest.approx(tpot, rel=0.01), f"rate {rate}: TPOT vs simulation"
        assert queue == 0
    op = ex.operating_point(32.0, n, t0, t1, bmax)
    batch, tpot, queue = _simulate_server(32.0, n, t0, t1, bmax)
    assert op["saturated"] and queue > 0 and op["batch"] == pytest.approx(batch)


# ---------------------------------------------------------------------------
# Exercise 3: speculative decoding by the numbers
# ---------------------------------------------------------------------------
def _dists(shape, seed, temp=1.0):
    g = torch.Generator().manual_seed(seed)
    return torch.softmax(torch.randn(*shape, generator=g, dtype=torch.float64) / temp, dim=-1)


def test_acceptance_rate_is_one_minus_total_variation():
    p, q = _dists((3, 5, 11), 0), _dists((3, 5, 11), 1)
    beta = ex.acceptance_rate(p, q)
    assert beta.shape == (3, 5)
    m = (p + q) / 2
    assert torch.allclose(beta, 1 - (p - m).abs().sum(-1)), "Thm 3.5: beta = 1 - D_LK(p, q)"
    assert torch.allclose(ex.acceptance_rate(p, p), torch.ones(3, 5, dtype=torch.float64))
    a, b = torch.tensor([0.5, 0.5, 0.0, 0.0]), torch.tensor([0.0, 0.0, 0.3, 0.7])
    assert float(ex.acceptance_rate(a, b)) == pytest.approx(0.0), "disjoint supports: nothing is accepted"


def test_expected_tokens_and_speedup_closed_forms():
    for alpha in (0.0, 0.3, 0.75, 0.9):
        for gamma in (1, 3, 7):
            series = sum(alpha**k for k in range(gamma + 1))  # 1 + a + ... + a^gamma
            assert ex.expected_tokens(alpha, gamma) == pytest.approx(series)
            for c in (0.0, 0.05, 0.5):
                assert ex.speculative_speedup(alpha, gamma, c) == pytest.approx(series / (gamma * c + 1))
    assert ex.expected_tokens(1.0, 4) == pytest.approx(5.0), "alpha = 1: all gamma drafts plus the bonus"
    assert ex.expected_tokens(0.75, 7) == pytest.approx(3.5996, abs=1e-4)


def test_corollary_3_9_and_operations_factor():
    for alpha, c in ((0.6, 0.1), (0.8, 0.5), (0.95, 0.02)):
        assert ex.speculative_speedup(alpha, 1, c) == pytest.approx((1 + alpha) / (1 + c)), "Cor 3.9 at gamma = 1"
        g = ex.optimal_gamma(alpha, c)
        assert ex.speculative_speedup(alpha, g, c) >= (1 + alpha) / (1 + c) - 1e-12
    for alpha, gamma, ch in ((0.0, 3, 0.1), (0.7, 5, 0.02), (0.9, 2, 0.5)):
        ref = (1 - alpha) * (gamma * ch + gamma + 1) / (1 - alpha ** (gamma + 1))
        assert ex.operations_factor(alpha, gamma, ch) == pytest.approx(ref), "Thm 3.11"
    assert ex.operations_factor(1.0, 3, 0.1) == pytest.approx(4.3 / 4)


def test_optimal_gamma_brute_force_and_ties():
    for alpha in (0.2, 0.5, 0.7, 0.8, 0.9, 0.97):
        for c in (0.01, 0.05, 0.2):
            s = [sum(alpha**k for k in range(g + 1)) / (g * c + 1) for g in range(1, 33)]
            assert ex.optimal_gamma(alpha, c, max_gamma=32) == 1 + int(np.argmax(s)), (alpha, c)
    assert ex.optimal_gamma(0.0, 0.0, max_gamma=10) == 1, "all gammas tie: take the smallest"
    assert ex.optimal_gamma(1.0, 0.0, max_gamma=10) == 10, "search gamma in [1, max_gamma] inclusive"


# ---------------------------------------------------------------------------
# Exercise 4: group-wise integer quantization and int4 packing
# ---------------------------------------------------------------------------
def _weights_with_outliers(out_f=8, in_f=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(out_f, in_f, generator=g) * 0.02
    w[0, 5], w[3, 200], w[5, 70] = 1.5, -2.0, 0.9  # a few outlier channels, as in real LLM weights
    w[1, :17] = 0.0  # exact zeros must survive
    w[6, 64:128] = 0.0  # an all-zero group
    return w


def test_quantize_groupwise_hand_example():
    w = torch.tensor([[-1.0, 0.0, 0.6, 2.0]])
    q, s, z = ex.quantize_groupwise(w, n_bits=2, group_size=4)
    assert float(s) == pytest.approx(1.0) and int(z) == 1, "range [-1, 2] on 4 levels: scale 1, zero 1"
    assert q.tolist() == [[0, 1, 2, 3]]
    assert torch.allclose(ex.dequantize_groupwise(q, s, z, 4), torch.tensor([[-1.0, 0.0, 1.0, 2.0]]))
    w = torch.tensor([[0.5, 1.0, 2.0, 4.0]])  # all positive: lo is clamped to 0
    q, s, z = ex.quantize_groupwise(w, n_bits=4, group_size=4)
    assert int(z) == 0 and float(s) == pytest.approx(4.0 / 15), "lo = min(group min, 0) keeps 0 on the grid"


@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("n_bits", [2, 3, 4, 8])
def test_quantize_groupwise_error_bound(n_bits, symmetric):
    w = _weights_with_outliers()
    q, s, z = ex.quantize_groupwise(w, n_bits=n_bits, group_size=64, symmetric=symmetric)
    assert q.shape == w.shape and s.shape == z.shape == (8, 4), "one scale per (row, group of 64 columns)"
    assert q.dtype == (torch.int8 if symmetric else torch.uint8) and s.dtype == torch.float32
    assert z.dtype == torch.int32
    lo, hi = (-(2 ** (n_bits - 1) - 1), 2 ** (n_bits - 1) - 1) if symmetric else (0, 2**n_bits - 1)
    assert int(q.min()) >= lo and int(q.max()) <= hi
    g = w.view(8, 4, 64)
    if symmetric:
        want = g.abs().amax(-1).clamp(min=1e-8) / hi
    else:
        want = (g.amax(-1).clamp(min=0) - g.amin(-1).clamp(max=0)).clamp(min=1e-8) / hi
    assert torch.allclose(s, want, rtol=1e-6), "each group gets its own scale from its own range"
    w_hat = ex.dequantize_groupwise(q, s, z, 64)
    bound = s.repeat_interleave(64, dim=1) / 2
    assert ((w - w_hat).abs() <= bound * (1 + 1e-5) + 1e-9).all(), "round to nearest: error <= scale / 2"
    assert (w_hat[w == 0] == 0).all(), "exact zeros must dequantize to exactly 0"
    assert torch.isfinite(w_hat).all()


def test_quantize_groupwise_sqnr_gains_6db_per_bit():
    w = torch.rand(64, 1024, generator=torch.Generator().manual_seed(1)) * 2 - 1

    def sqnr_db(bits):
        q, s, z = ex.quantize_groupwise(w, n_bits=bits, group_size=128)
        err = w - ex.dequantize_groupwise(q, s, z, 128)
        return 10 * math.log10(float((w**2).mean() / (err**2).mean()))

    gain = sqnr_db(8) - sqnr_db(4)
    assert 23.0 < gain < 25.5, f"4 extra bits should add about 4 x 6.02 dB, got {gain:.2f}"


def test_pack_int4_layout_and_roundtrip():
    q = torch.tensor([[1, 2, 3, 15]], dtype=torch.uint8)
    packed = ex.pack_int4(q)
    assert packed.dtype == torch.uint8 and packed.tolist() == [[0x21, 0xF3]], "low nibble first"
    g = torch.Generator().manual_seed(2)
    q = torch.randint(0, 16, (5, 3, 64), generator=g, dtype=torch.uint8)
    p = ex.pack_int4(q)
    assert p.shape == (5, 3, 32)
    assert torch.equal(ex.unpack_int4(p), q)
    w = _weights_with_outliers()
    q, s, z = ex.quantize_groupwise(w, n_bits=4, group_size=64)
    w1 = ex.dequantize_groupwise(ex.unpack_int4(ex.pack_int4(q)), s, z, 64)
    assert torch.equal(w1, ex.dequantize_groupwise(q, s, z, 64)), "packing is lossless"


# ---------------------------------------------------------------------------
# Exercise 5: FP8 E4M3
# ---------------------------------------------------------------------------
def _e4m3_grid():
    v = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    return torch.unique(v[torch.isfinite(v)].abs())


def test_fp8_matches_torch_cast_across_binades():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(100_000, generator=g) * torch.exp2(torch.randint(-14, 9, (100_000,), generator=g).float())
    x = x.clamp(-448.0, 448.0)
    y, s = ex.fp8_e4m3_quantize(x, scale=1.0)
    assert y.dtype == torch.float32 and float(s) == 1.0
    ref = x.to(torch.float8_e4m3fn).float()
    bad = (y != ref).sum().item()
    assert bad == 0, f"{bad} values differ from torch.float8_e4m3fn (normals, subnormals and 0)"


def test_fp8_ties_to_even_and_saturation():
    grid = _e4m3_grid()
    assert grid.numel() == 127, "E4M3fn has 127 non-negative finite values"
    mid = (grid[:-1] + grid[1:]) / 2  # exactly halfway: must round to the even mantissa
    y, _ = ex.fp8_e4m3_quantize(torch.cat([mid, -mid]), scale=1.0)
    assert torch.equal(y, torch.cat([mid, -mid]).to(torch.float8_e4m3fn).float()), "round half to even"
    y, _ = ex.fp8_e4m3_quantize(torch.tensor([449.0, 500.0, 1e4, -1e6, 448.0]), scale=1.0)
    assert y.tolist() == [448.0, 448.0, 448.0, -448.0, 448.0], "saturate to +-448, never inf or NaN"


def test_fp8_default_scale_and_relative_error():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(4096, generator=g) * 3.0
    y, s = ex.fp8_e4m3_quantize(x)
    assert s.dim() == 0 and float(s) == pytest.approx(float(x.abs().max()) / 448)
    assert float(y.abs().max()) == 448.0, "the largest |x| lands on 448"
    assert torch.isin(y.abs(), _e4m3_grid()).all(), "every output is on the E4M3 grid"
    normal = y.abs() >= 2**-6
    rel = ((y * s - x).abs() / x.abs())[normal]
    assert float(rel.max()) <= 2**-4 + 1e-6, "3 mantissa bits: relative error <= 2^-4"


# ---------------------------------------------------------------------------
# Exercise 6: PagedBlockManager
# ---------------------------------------------------------------------------
def test_block_manager_hand_trace():
    m = ex.PagedBlockManager(num_blocks=8, block_size=4)
    m.allocate("a", 6)
    m.allocate("b", 3)
    assert m.block_table("a") == [0, 1] and m.block_table("b") == [2] and m.num_free_blocks() == 5
    assert m.append_slot("a") == (6, None), "position 6 -> block 1, offset 2 -> slot 6"
    assert m.append_slot("a") == (7, None)
    assert m.append_slot("a") == (12, None), "block 1 is full: a fresh block 3 starts at slot 12"
    assert m.slot_mapping("a") == [0, 1, 2, 3, 4, 5, 6, 7, 12]
    m.block_table("a").append(99)  # e.g. a caller padding the table for a kernel
    assert m.block_table("a") == [0, 1, 3], "block_table must return a copy, not the internal list"
    m.free("a")
    assert m.num_free_blocks() == 7
    m.allocate("c", 9)
    assert m.block_table("c") == [0, 1, 3], "always hand out the lowest free block"


def test_block_manager_fork_and_copy_on_write():
    m = ex.PagedBlockManager(num_blocks=6, block_size=4)
    m.allocate("p", 6)
    m.fork("p", "c")
    assert m.block_table("c") == [0, 1] and m.num_free_blocks() == 4, "fork shares blocks, it doesn't copy"
    slot, cow = m.append_slot("c")
    assert cow == (1, 2) and slot == 10, "the shared last block is copied before the child writes"
    assert m.block_table("c") == [0, 2] and m.block_table("p") == [0, 1]
    assert m.append_slot("p") == (6, None), "after the copy, block 1 belongs to p alone: no second copy"
    m.free("p")
    assert m.num_free_blocks() == 4, "block 0 is still used by c"
    m.free("c")
    assert m.num_free_blocks() == 6
    m.allocate("q", 8)
    m.fork("q", "r")
    assert m.append_slot("r") == (8, None), "a full shared block needs a new block, not a copy"


def test_block_manager_out_of_memory_changes_nothing():
    m = ex.PagedBlockManager(num_blocks=2, block_size=4)
    m.allocate("a", 8)
    with pytest.raises(MemoryError):
        m.allocate("b", 1)
    with pytest.raises(MemoryError):
        m.append_slot("a")
    assert m.slot_mapping("a") == list(range(8)) and m.num_free_blocks() == 0
    m.free("a")
    m.allocate("p", 6)
    m.fork("p", "c")
    with pytest.raises(MemoryError):
        m.append_slot("c")  # copy-on-write needs a free block
    assert m.block_table("c") == [0, 1] and len(m.slot_mapping("c")) == 6
    m.free("p")
    m.free("c")
    assert m.num_free_blocks() == 2


def test_block_manager_random_ops_keep_every_sequence_readable():
    """Model the pool as real storage: write tokens at the returned slots, apply each
    copy-on-write, and check that every live sequence reads back its own tokens."""
    rng = random.Random(0)
    nb, bs = 24, 4
    m = ex.PagedBlockManager(nb, bs)
    pool = np.full(nb * bs, -1)
    seqs: dict[str, list[int]] = {}
    for step in range(600):
        op = rng.random()
        try:
            if op < 0.15 or not seqs:
                sid, toks = f"s{step}", [rng.randrange(1000) for _ in range(rng.randint(1, 9))]
                m.allocate(sid, len(toks))
                pool[m.slot_mapping(sid)] = toks
                seqs[sid] = toks
            elif op < 0.30:
                parent = rng.choice(sorted(seqs))
                m.fork(parent, f"s{step}")
                seqs[f"s{step}"] = list(seqs[parent])
            elif op < 0.42:
                sid = rng.choice(sorted(seqs))
                m.free(sid)
                del seqs[sid]
            else:
                sid, tok = rng.choice(sorted(seqs)), rng.randrange(1000)
                slot, cow = m.append_slot(sid)
                if cow is not None:
                    src, dst = cow
                    pool[dst * bs:(dst + 1) * bs] = pool[src * bs:(src + 1) * bs]
                pool[slot] = tok
                seqs[sid].append(tok)
        except MemoryError:
            pass
        for sid, toks in seqs.items():
            assert pool[m.slot_mapping(sid)].tolist() == toks, f"step {step}: {sid} reads another sequence's KV"
        used = {b for sid in seqs for b in m.block_table(sid)}
        assert m.num_free_blocks() == nb - len(used), f"step {step}: free count must match the blocks in use"


# ---------------------------------------------------------------------------
# Exercise 7: paged_attention_decode
# ---------------------------------------------------------------------------
def _paged_setup(seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    B, H, Hkv, D, bs, nb, max_blocks = 3, 4, 2, 8, 4, 16, 4
    lens = [5, 1, 13]
    q = torch.randn(B, H, D, generator=g, dtype=dtype)
    keys = [torch.randn(n, Hkv, D, generator=g, dtype=dtype) for n in lens]
    vals = [torch.randn(n, Hkv, D, generator=g, dtype=dtype) for n in lens]
    k_cache = 50 * torch.randn(nb, bs, Hkv, D, generator=g, dtype=dtype)  # garbage everywhere
    v_cache = 50 * torch.randn(nb, bs, Hkv, D, generator=g, dtype=dtype)
    perm = torch.randperm(nb, generator=g)
    tables = torch.empty(B, max_blocks, dtype=torch.long)
    used = 0
    for b, n in enumerate(lens):
        need = -(-n // bs)
        tables[b, :need] = perm[used:used + need]
        tables[b, need:] = perm[-1]  # padding: a valid id full of garbage
        used += need
        for pos in range(n):
            blk, off = tables[b, pos // bs], pos % bs
            k_cache[blk, off], v_cache[blk, off] = keys[b][pos], vals[b][pos]
    return q, k_cache, v_cache, tables, torch.tensor(lens), keys, vals


def _dense_reference(q, keys, vals, scale=None):
    rep = q.shape[1] // keys[0].shape[1]
    out = []
    for b in range(q.shape[0]):
        k = keys[b].repeat_interleave(rep, dim=1).transpose(0, 1)  # (H, n, D)
        v = vals[b].repeat_interleave(rep, dim=1).transpose(0, 1)
        out.append(F.scaled_dot_product_attention(q[b][:, None], k, v, scale=scale)[:, 0])
    return torch.stack(out)


def test_paged_attention_matches_dense_attention():
    q, kc, vc, tables, lens, keys, vals = _paged_setup()
    out = ex.paged_attention_decode(q, kc, vc, tables, lens)
    assert out.shape == q.shape
    assert torch.allclose(out, _dense_reference(q, keys, vals), atol=1e-10), (
        "read slot T[pos // bs] * bs + pos % bs, mask pos >= context_len, query head h uses kv head h // (H // H_kv)")
    out = ex.paged_attention_decode(q, kc, vc, tables, lens, scale=0.05)
    assert torch.allclose(out, _dense_reference(q, keys, vals, scale=0.05), atol=1e-10), "use the given scale"


def test_paged_attention_ignores_garbage_slots():
    q, kc, vc, tables, lens, *_ = _paged_setup(seed=1)
    out = ex.paged_attention_decode(q, kc, vc, tables, lens)
    kc2, vc2 = kc.clone(), vc.clone()
    bs = kc.shape[1]
    for b, n in enumerate(lens.tolist()):  # sequences own disjoint blocks, so these slots are nobody's data
        for pos in range(n, tables.shape[1] * bs):
            blk = int(tables[b, pos // bs])
            kc2[blk, pos % bs] += 1e3
            vc2[blk, pos % bs] -= 1e3
    out2 = ex.paged_attention_decode(q, kc2, vc2, tables, lens)
    assert torch.allclose(out, out2, atol=1e-10), "slots past context_len must get zero weight"


# ---------------------------------------------------------------------------
# Exercise 8: speculative_verify
# ---------------------------------------------------------------------------
def test_speculative_verify_greedy_target_is_deterministic():
    g = torch.Generator().manual_seed(0)
    B, gamma, V = 64, 4, 6
    target_tok = torch.randint(0, V, (B, gamma + 1), generator=g)
    p = F.one_hot(target_tok, V).double()  # a greedy (temperature 0) target
    q = _dists((B, gamma, V), 1)
    draft = torch.where(torch.rand(B, gamma, generator=g) < 0.7, target_tok[:, :gamma],
                        torch.randint(0, V, (B, gamma), generator=g))
    out, n_acc = ex.speculative_verify(draft, q, p, generator=torch.Generator().manual_seed(1))
    assert out.shape == (B, gamma + 1) and out.dtype == torch.long and n_acc.dtype == torch.long
    match = (draft == target_tok[:, :gamma]).long().cumprod(1).sum(1)
    assert torch.equal(n_acc, match), "with a one-hot target, accept exactly the drafts that equal its argmax"
    for b in range(B):
        k = int(match[b])
        assert out[b, :k].tolist() == draft[b, :k].tolist()
        assert int(out[b, k]) == int(target_tok[b, k]), "the corrected or bonus token is the target's choice"
        assert (out[b, k + 1:] == -1).all(), "pad with -1 after the extra token"


def test_speculative_verify_output_follows_target_distribution():
    B, gamma, V = 200_000, 2, 5
    p = torch.tensor([[0.40, 0.30, 0.15, 0.10, 0.05],
                      [0.05, 0.05, 0.20, 0.30, 0.40],
                      [0.20, 0.20, 0.20, 0.20, 0.20]], dtype=torch.float64)
    q = torch.tensor([[0.10, 0.10, 0.20, 0.30, 0.30],
                      [0.25, 0.25, 0.25, 0.15, 0.10]], dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    draft = torch.stack([torch.multinomial(q[i], B, replacement=True, generator=g) for i in range(gamma)], 1)
    out, n_acc = ex.speculative_verify(draft, q.expand(B, -1, -1), p.expand(B, -1, -1), generator=g)

    def freq(tokens):
        return torch.bincount(tokens, minlength=V).double() / len(tokens)

    assert torch.allclose(freq(out[:, 0]), p[0], atol=0.006), "first output token must be distributed as p_1"
    assert torch.allclose(freq(out[n_acc >= 1, 1]), p[1], atol=0.006), "second token must follow p_2"
    assert torch.allclose(freq(out[n_acc == 2, 2]), p[2], atol=0.01), "the bonus token comes from p_{gamma+1}"
    beta = float(torch.minimum(p[0], q[0]).sum())
    assert float((n_acc >= 1).double().mean()) == pytest.approx(beta, abs=0.005), "P(accept x_1) = sum min(p, q)"


def test_speculative_verify_mean_tokens_matches_eq_1():
    B, gamma, V = 100_000, 3, 8
    p, q = _dists((V,), 3, temp=0.7), _dists((V,), 4, temp=0.7)
    alpha = float(torch.minimum(p, q).sum())
    g = torch.Generator().manual_seed(5)
    draft = torch.multinomial(q, B * gamma, replacement=True, generator=g).view(B, gamma)
    _, n_acc = ex.speculative_verify(draft, q.expand(B, gamma, V), p.expand(B, gamma + 1, V), generator=g)
    expected = (1 - alpha ** (gamma + 1)) / (1 - alpha)
    assert float((n_acc + 1).double().mean()) == pytest.approx(expected, abs=0.02), "Eq. (1)"
    same, k = ex.speculative_verify(draft[:100], p.expand(100, gamma, V), p.expand(100, gamma + 1, V),
                                    generator=torch.Generator().manual_seed(0))
    assert (k == gamma).all(), "draft == target: every draft is accepted"


# ---------------------------------------------------------------------------
# Exercise 9: generate_batched
# ---------------------------------------------------------------------------
def _greedy_reference(model, prompt, n, eos_id=None):
    toks, out = list(prompt), []
    for _ in range(n):
        nxt = int(model.forward(torch.tensor([toks]))[0, -1].argmax())
        out.append(nxt)
        toks.append(nxt)
        if nxt == eos_id:
            break
    return out


def _prompts(seed=0, lengths=(3, 7, 1, 5), vocab=48):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (n,), generator=g).tolist() for n in lengths]


def test_generate_batched_matches_uncached_greedy():
    model = ex.TinyLM(seed=1)
    prompts = _prompts()
    got = ex.generate_batched(model, prompts, max_new_tokens=8)
    want = [_greedy_reference(model, p, 8) for p in prompts]
    assert got == want, "each sequence keeps positions 0..len-1 and attends only to its own real tokens"


def test_generate_batched_stops_each_sequence_at_eos():
    model = ex.TinyLM(seed=2)
    prompts = _prompts(seed=3)
    ref0 = _greedy_reference(model, prompts[0], 10)
    k = next(i for i in range(1, 10) if ref0[i] not in ref0[:i])
    eos = ref0[k]
    want = [_greedy_reference(model, p, 10, eos_id=eos) for p in prompts]
    assert len(want[0]) == k + 1 and any(len(w) == 10 for w in want), "test setup"
    assert ex.generate_batched(model, prompts, 10, eos_id=eos) == want, "stop after eos, keep the others going"


def test_generate_batched_uses_the_cache():
    model = ex.TinyLM(seed=4)
    prompts = _prompts(seed=5, lengths=(4, 2, 6))
    calls = []
    original = model.qkv

    def spy(layer, h):
        calls.append(tuple(h.shape[:2]))
        return original(layer, h)

    model.qkv = spy
    ex.generate_batched(model, prompts, max_new_tokens=5)
    L = model.n_layers
    assert calls[:L] == [(3, 6)] * L, "prefill: one batched pass over the right-padded prompts"
    assert calls[L:] == [(3, 1)] * (L * 4), (
        "decode: T = 1 and no recompute; the prefill gives token 1, so 5 tokens take 4 decode passes")


# ---------------------------------------------------------------------------
# Exercise 10: ContinuousBatcher
# ---------------------------------------------------------------------------
def _state(cb):
    return list(cb.preempted), list(cb.waiting), list(cb.running), list(cb.finished), cb.num_free_blocks


def test_continuous_batcher_chunked_prefill_trace():
    cb = ex.ContinuousBatcher(num_blocks=100, block_size=4, max_num_batched_tokens=8, max_num_seqs=4)
    cb.add_request("A", prompt_len=10, max_new_tokens=3)
    cb.add_request("B", prompt_len=5, max_new_tokens=2)
    assert cb.step() == {"A": 8}, "chunked prefill: A takes the whole 8-token budget"
    assert _state(cb) == ([], ["B"], ["A"], [], 98)
    assert cb.step() == {"A": 2, "B": 5}, "A finishes its prompt; the 6 tokens left go to B"
    assert cb.step() == {"A": 1, "B": 1}, "both decode one token"
    assert _state(cb) == ([], [], ["A"], ["B"], 97)
    assert cb.step() == {"A": 1}
    assert cb.finished == ["B", "A"] and cb.num_free_blocks == 100
    assert cb.requests["A"].num_output == 3


def test_continuous_batcher_preempts_the_last_request_and_recomputes():
    cb = ex.ContinuousBatcher(num_blocks=4, block_size=2, max_num_batched_tokens=16, max_num_seqs=8)
    cb.add_request("A", 3, 4)
    cb.add_request("B", 3, 4)
    assert cb.step() == {"A": 3, "B": 3}
    assert cb.step() == {"A": 1, "B": 1}
    assert cb.step() == {"A": 1}, "A needs a third block: preempt the last running request, B"
    assert _state(cb) == (["B"], ["B"], ["A"], [], 1)
    assert cb.requests["B"].num_computed == 0 and cb.requests["B"].num_output == 2
    assert cb.step() == {"A": 1}, "B needs 3 blocks to recompute 5 tokens; only 1 is free"
    assert cb.step() == {"B": 5}, "recompute: prompt plus the 2 tokens it had generated"
    assert cb.step() == {"B": 1}
    assert cb.finished == ["A", "B"] and cb.num_free_blocks == 4


def test_continuous_batcher_preempted_request_goes_to_the_front():
    cb = ex.ContinuousBatcher(num_blocks=4, block_size=2, max_num_batched_tokens=16, max_num_seqs=2)
    cb.add_request("A", 3, 4)
    cb.add_request("B", 3, 4)
    cb.add_request("C", 1, 1)  # waits: max_num_seqs = 2
    assert cb.step() == {"A": 3, "B": 3} and cb.step() == {"A": 1, "B": 1}
    assert cb.step() == {"A": 1}
    assert list(cb.waiting) == ["B", "C"], "a preempted request goes back to the front of the queue"
    assert cb.step() == {"A": 1}, "B (3 blocks to recompute) doesn't fit yet, and C may not jump ahead"
    assert cb.step() == {"B": 5, "C": 1}
    assert cb.step() == {"B": 1} and cb.finished == ["A", "C", "B"]


def test_continuous_batcher_preempts_from_the_end_with_three_running():
    # With only two running requests "the last one" and "the one after me" coincide;
    # three tell them apart.
    cb = ex.ContinuousBatcher(num_blocks=6, block_size=2, max_num_batched_tokens=16, max_num_seqs=8)
    cb.add_request("A", 4, 4)
    cb.add_request("B", 3, 4)
    cb.add_request("C", 3, 4)
    assert cb.step() == {"A": 4, "B": 3, "C": 3}
    assert cb.step() == {"A": 1, "B": 1}, "A needs a block: evict C, the lowest priority, not B"
    assert _state(cb) == (["C"], ["C"], ["A", "B"], [], 1)
    assert cb.step() == {"A": 1, "B": 1}, "B takes the last free block; C (2 blocks) must wait"
    assert cb.step() == {"A": 1}, "A needs a block again: now B is last"
    assert _state(cb) == (["B"], ["B", "C"], [], ["A"], 6), "B goes in front of C, which was preempted earlier"


def test_continuous_batcher_self_preemption_and_no_admission_after_preemption():
    cb = ex.ContinuousBatcher(num_blocks=4, block_size=2, max_num_batched_tokens=16, max_num_seqs=8)
    cb.add_request("A", 3, 4)
    cb.add_request("B", 4, 4)
    assert cb.step() == {"A": 3, "B": 4}
    assert cb.step() == {"A": 1}, "B is last and short of a block: it preempts itself"
    assert _state(cb) == (["B"], ["B"], ["A"], [], 2)

    cb = ex.ContinuousBatcher(num_blocks=3, block_size=2, max_num_batched_tokens=3, max_num_seqs=4)
    cb.add_request("R0", 2, 3)
    cb.add_request("R1", 2, 4)
    assert cb.step() == {"R0": 2, "R1": 1}
    assert cb.step() == {"R0": 1, "R1": 1}
    assert cb.step() == {"R0": 1}, "R1 was preempted this step, so no waiting request is admitted"
    assert cb.waiting[0] == "R1" and cb.preempted == ["R1"]
    assert cb.step() == {"R1": 3}
    assert cb.step() == {"R1": 1} and cb.step() == {"R1": 1}
    assert cb.finished == ["R0", "R1"]


def test_continuous_batcher_fcfs_no_skipping_and_seq_limit():
    cb = ex.ContinuousBatcher(num_blocks=4, block_size=4, max_num_batched_tokens=64, max_num_seqs=2)
    cb.add_request("A", 8, 2)
    cb.add_request("B", 12, 1)  # needs 3 blocks: only 2 left after A
    cb.add_request("C", 2, 1)  # would fit, but must not jump the queue
    assert cb.step() == {"A": 8}, "B doesn't fit and blocks C behind it"
    assert list(cb.waiting) == ["B", "C"]
    cb = ex.ContinuousBatcher(num_blocks=64, block_size=4, max_num_batched_tokens=64, max_num_seqs=2)
    for r in "XYZ":
        cb.add_request(r, 3, 2)
    assert cb.step() == {"X": 3, "Y": 3}, "max_num_seqs = 2"


def test_continuous_batcher_random_workload_invariants():
    rng = random.Random(1)
    for trial in range(30):
        nb, bs = rng.randint(4, 12), rng.choice([1, 2, 4])
        budget, max_seqs = rng.randint(2, 12), rng.randint(1, 5)
        cb = ex.ContinuousBatcher(nb, bs, budget, max_seqs)
        reqs = {}
        for i in range(rng.randint(1, 6)):
            plen, mnt = rng.randint(1, 8), rng.randint(1, 5)
            if -(-(plen + mnt) // bs) <= nb:
                reqs[f"r{i}"] = mnt
                cb.add_request(f"r{i}", plen, mnt)
        for _ in range(400):
            if not cb.waiting and not cb.running:
                break
            plan = cb.step()
            assert sum(plan.values()) <= budget and all(n > 0 for n in plan.values())
            assert len(cb.running) <= max_seqs
            held = sum(cb.requests[r].num_blocks for r in cb.running)
            assert cb.num_free_blocks + held == nb, "blocks must be conserved"
            for r in cb.running:
                req = cb.requests[r]
                assert req.num_blocks == -(-req.num_computed // bs), "hold exactly ceil(computed / bs) blocks"
        assert sorted(cb.finished) == sorted(reqs), f"trial {trial}: every request must finish"
        assert all(cb.requests[r].num_output == m for r, m in reqs.items())


# ---------------------------------------------------------------------------
# Debug drill D1: debug_int8_linear
# ---------------------------------------------------------------------------
def test_int8_linear_error_within_half_a_step():
    w = torch.randn(64, 256, generator=torch.Generator().manual_seed(0))
    layer = dbg_int8.Int8Linear(w)
    err = (layer.dequantized_weight() - w).abs()
    assert (err <= layer.scale / 2 * (1 + 1e-5)).all(), "INT8 round to nearest is off by at most scale / 2"


def test_int8_linear_is_unbiased():
    g = torch.Generator().manual_seed(1)
    w, x = torch.rand(64, 2048, generator=g), torch.rand(8, 2048, generator=g)
    ref = x @ w.T
    rel = ((dbg_int8.Int8Linear(w)(x) - ref) / ref).mean()
    assert abs(float(rel)) < 1e-3, f"quantization error should average out, got mean relative error {rel:+.2e}"


# ---------------------------------------------------------------------------
# Debug drill D2: debug_prefix_cache
# ---------------------------------------------------------------------------
A, B_, C, D, E = [1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [0, 0, 0, 0]


def test_prefix_cache_no_false_hits():
    cache = dbg_prefix.PrefixCache()
    p1, p2 = cache.insert(A + B_), cache.insert(C + D)
    assert cache.match(A + B_ + E) == p1, "a true shared prefix is reused"
    assert cache.match(C + B_) == p2[:1], "block B_ after C is not the block B_ cached after A"


def test_prefix_cache_insert_never_reuses_a_foreign_block():
    cache = dbg_prefix.PrefixCache()
    cache.insert(A + B_)
    table = cache.insert(C + B_)
    assert len(set(table)) == 2 and set(table).isdisjoint({0, 1}), "C + B_ shares no prefix with A + B_"


def test_prefix_cache_matches_brute_force():
    rng = random.Random(0)
    blocks = [A, B_, C]
    cache, cached = dbg_prefix.PrefixCache(), []
    for _ in range(200):
        prompt = [t for _ in range(rng.randint(1, 4)) for t in rng.choice(blocks)]
        best = max([0] + [k for c in cached for k in range(1, min(len(c), len(prompt)) // 4 + 1)
                          if c[:4 * k] == prompt[:4 * k]])
        assert len(cache.match(prompt)) == best, f"prompt {prompt}: reuse only a cached prefix"
        cache.insert(prompt)
        cached.append(prompt)


# ---------------------------------------------------------------------------
# GPU checks (run on the rented GPU from the build: pytest weeks/w23 -m gpu)
# ---------------------------------------------------------------------------
@pytest.mark.gpu
def test_paged_attention_decode_on_cuda_fp16():
    q, kc, vc, tables, lens, keys, vals = _paged_setup(seed=2, dtype=torch.float32)
    ref = _dense_reference(q.double(), [k.double() for k in keys], [v.double() for v in vals])
    out = ex.paged_attention_decode(q.cuda().half(), kc.cuda().half(), vc.cuda().half(),
                                    tables.cuda(), lens.cuda())
    assert torch.allclose(out.double().cpu(), ref, atol=2e-2), "fp16 on the GPU should match to ~1e-2"


@pytest.mark.gpu
def test_fp8_e4m3_quantize_on_cuda_matches_cast():
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(1 << 16, generator=g) * 50).clamp(-448, 448).cuda()
    y, _ = ex.fp8_e4m3_quantize(x, scale=1.0)
    assert torch.equal(y, x.to(torch.float8_e4m3fn).float())
