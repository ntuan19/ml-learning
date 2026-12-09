"""Week H8 build: a ring all-reduce on 4 CPU processes, measured, plus a serving design.

    python weeks/h8/build/starter.py bench    # parts A and B: writes build/out/results.json
    python weeks/h8/build/starter.py design   # part C: writes build/out/design.json
    python weeks/h8/build/evaluate.py         # grades all three parts

Part A: `ring_allreduce` (chunked reduce-scatter + all-gather with isend/irecv to
    your two ring neighbors only) and `naive_ring_allreduce` (the whole buffer
    passed around the ring, as in the PyTorch "Writing Distributed Applications"
    tutorial).
Part B: `fused_allreduce` (Horovod tensor fusion, using your Exercise 2
    `fusion_buckets`) and `fit_alpha_beta` (fit the alpha-beta model to your timings).
Part C: fill in the chip specs and assumptions, then `plan` and `choose`, using
    your Exercise 6 `tp_decode_step`. Write design.md yourself (BUILD.md lists its sections).

Networking: the processes meet through a file (FileStore) in a private temporary
directory, and gloo is pinned to the loopback interface (GLOO_SOCKET_IFNAME), so
its sockets bind to 127.0.0.1 and nothing is reachable from other machines.
Everything runs on the CPU: about 1 GB of RAM in total, under a minute.
"""
from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HERE = Path(__file__).resolve().parent
WORLD = 4
SIZES = [2**k for k in range(8, 23, 2)]  # float32 elements: 1 KB ... 16 MB
FUSION = {"n_tensors": 256, "numel": 1024, "buffer_bytes": 64 * 2**20}  # Horovod's default buffer


def load_exercises():
    """Your weeks/h8/exercises.py (Exercises 2 and 6 are reused here)."""
    spec = importlib.util.spec_from_file_location("h8_exercises", HERE.parent / "exercises.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Part A: ring all-reduce
# ---------------------------------------------------------------------------
def ring_allreduce(t: torch.Tensor) -> torch.Tensor:
    """Sum `t` over all ranks, in place, and return it.

    Bandwidth-optimal ring: split the flattened tensor into p chunks with
    torch.tensor_split, run p-1 reduce-scatter steps, then p-1 all-gather steps.
    In each step send one chunk to the right neighbor with dist.isend and receive
    one from the left neighbor with dist.irecv (post both, then wait on both).
    Each rank then sends 2(p-1)/p of the tensor. No collectives (dist.all_reduce
    and friends) allowed. t is contiguous; any shape and dtype.
    """
    p, r = dist.get_world_size(), dist.get_rank()
    if p == 1:
        return t
    flat = t.view(-1)                        # chunks below are views: results land in t
    chunks = list(torch.tensor_split(flat, p))
    right, left = (r + 1) % p, (r - 1) % p
    for s in range(p - 1):                   # reduce-scatter
        send_i, recv_i = (r - s) % p, (r - s - 1) % p
        buf = torch.empty_like(chunks[recv_i])
        reqs = [dist.isend(chunks[send_i], right), dist.irecv(buf, left)]
        for q in reqs:
            q.wait()
        chunks[recv_i] += buf                # now one more rank's share is in this chunk
    for s in range(p - 1):                   # all-gather: rank r starts with chunk (r+1) % p
        send_i, recv_i = (r + 1 - s) % p, (r - s) % p
        reqs = [dist.isend(chunks[send_i], right), dist.irecv(chunks[recv_i], left)]
        for q in reqs:
            q.wait()
    return t


def naive_ring_allreduce(t: torch.Tensor) -> torch.Tensor:
    """Sum `t` over all ranks, in place, by passing whole buffers around the ring:
    p-1 steps, each sending the full tensor to the right neighbor and adding the one
    received from the left. Each rank sends (p-1) * n elements, versus 2(p-1)/p * n.
    """
    p, r = dist.get_world_size(), dist.get_rank()
    right, left = (r + 1) % p, (r - 1) % p
    send, recv, acc = t.clone(), torch.empty_like(t), t.clone()
    for _ in range(p - 1):
        reqs = [dist.isend(send, right), dist.irecv(recv, left)]
        for q in reqs:
            q.wait()
        acc += recv
        send, recv = recv, send              # forward what we just received
    t.copy_(acc)
    return t


# ---------------------------------------------------------------------------
# Part B: tensor fusion and the alpha-beta fit
# ---------------------------------------------------------------------------
def fused_allreduce(tensors: list[torch.Tensor], buffer_bytes: int, ex=None) -> None:
    """Sum every tensor over all ranks, in place, with Horovod tensor fusion
    (section 7): group them with your Exercise 2 `fusion_buckets` (by bytes and
    dtype, in list order), copy each bucket into one flat buffer, run one
    ring_allreduce per bucket, and copy the results back.
    """
    ex = ex or load_exercises()
    sizes = [x.numel() * x.element_size() for x in tensors]
    dtypes = [str(x.dtype) for x in tensors]
    for bucket in ex.fusion_buckets(sizes, buffer_bytes, dtypes):
        flat = torch.cat([tensors[i].reshape(-1) for i in bucket])  # step 3: copy in
        ring_allreduce(flat)                                         # step 4: one all-reduce
        off = 0
        for i in bucket:                                             # step 5: copy out
            n = tensors[i].numel()
            tensors[i].copy_(flat[off:off + n].view_as(tensors[i]))
            off += n


def fit_alpha_beta(nbytes: list[float], seconds: list[float], p: int) -> tuple[float, float]:
    """Fit T(n) = 2(p-1) alpha + 2(p-1)/p * n * beta to measured ring times.

    Fit T = c0 + c1 * n by least squares on the *relative* error, that is minimize
    sum(((c0 + c1 n_i) - T_i) / T_i)^2 (your sizes span four orders of magnitude, so
    plain least squares would ignore the small ones). Then alpha = c0 / (2(p-1)) and
    beta = c1 * p / (2(p-1)). Returns (alpha in s, beta in s/byte).
    """
    n = np.asarray(nbytes, dtype=float)
    t = np.asarray(seconds, dtype=float)
    A = np.stack([np.ones_like(n), n], axis=1) / t[:, None]   # divide each row by T_i
    (c0, c1), *_ = np.linalg.lstsq(A, np.ones_like(t), rcond=None)
    return c0 / (2 * (p - 1)), c1 * p / (2 * (p - 1))


# ---------------------------------------------------------------------------
# The harness: given. Spawns WORLD processes, all on this machine.
# ---------------------------------------------------------------------------
def _init(rank: int, world: int, initfile: str) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{initfile}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=60))  # a deadlock raises after 60 s


def launch(worker, *args, world: int = WORLD) -> None:
    """Run worker(rank, world, initfile, *args) on `world` local processes."""
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    tmp = tempfile.mkdtemp(prefix="h8-store-")  # private (0700) rendezvous directory
    try:
        mp.spawn(worker, args=(world, os.path.join(tmp, "store"), *args), nprocs=world, join=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def time_op(fn, make, reps: int) -> float:
    """Median over reps of the slowest rank's time for fn(make()). Collective call."""
    times = []
    for i in range(reps + 1):
        x = make()
        dist.barrier()
        t0 = time.perf_counter()
        fn(x)
        el = torch.tensor([time.perf_counter() - t0], dtype=torch.float64)
        dist.all_reduce(el, op=dist.ReduceOp.MAX)  # outside the timed region
        if i:                                     # the first call is a warm-up
            times.append(el.item())
    return statistics.median(times)


def _bench_worker(rank, world, initfile, out_dir):
    _init(rank, world, initfile)
    ex = load_exercises()
    g = torch.Generator().manual_seed(rank)
    # smoke test against gloo's own all-reduce before timing anything
    x = torch.randn(1001, generator=g)
    ref = x.clone()
    dist.all_reduce(ref)
    assert torch.allclose(ring_allreduce(x.clone()), ref, atol=1e-5), "ring_allreduce is wrong"
    assert torch.allclose(naive_ring_allreduce(x.clone()), ref, atol=1e-5), "naive_ring_allreduce is wrong"
    res = {"world": world, "sizes_bytes": [4 * n for n in SIZES], "ring_s": [], "naive_s": [], "gloo_s": []}
    for n in SIZES:
        reps = 20 if n <= 2**16 else 7
        make = lambda: torch.randn(n, generator=g)  # noqa: E731
        res["ring_s"].append(time_op(ring_allreduce, make, reps))
        res["naive_s"].append(time_op(naive_ring_allreduce, make, reps))
        res["gloo_s"].append(time_op(dist.all_reduce, make, reps))
    k, numel = FUSION["n_tensors"], FUSION["numel"]
    make_list = lambda: [torch.randn(numel, generator=g) for _ in range(k)]  # noqa: E731
    unfused = time_op(lambda ts: [ring_allreduce(t) for t in ts], make_list, 5)
    fused = time_op(lambda ts: fused_allreduce(ts, FUSION["buffer_bytes"], ex), make_list, 5)
    res["fusion"] = dict(FUSION, unfused_s=unfused, fused_s=fused)
    alpha, beta = fit_alpha_beta(res["sizes_bytes"], res["ring_s"], world)
    res["alpha_beta"] = {"alpha_s": alpha, "beta_s_per_byte": beta}
    if rank == 0:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(res, indent=2))
        print(f"{'bytes':>10} {'ring ms':>9} {'naive ms':>9} {'gloo ms':>9} {'ring busbw GB/s':>16}")
        for nb, a, b_, c in zip(res["sizes_bytes"], res["ring_s"], res["naive_s"], res["gloo_s"]):
            busbw = nb / a * 2 * (world - 1) / world / 1e9  # NCCL-tests convention
            print(f"{nb:>10} {a * 1e3:9.3f} {b_ * 1e3:9.3f} {c * 1e3:9.3f} {busbw:16.3f}")
        print(f"fusion: {k} x {numel} floats: unfused {unfused * 1e3:.1f} ms, fused {fused * 1e3:.1f} ms")
        print(f"alpha = {alpha * 1e6:.1f} us per step, beta = {beta * 1e9:.3f} ns/byte "
              f"(= {1 / beta / 1e9:.2f} GB/s)")
        print(f"wrote {out / 'results.json'}")
    dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Part C: the serving design (Llama-3-70B decode, tensor parallel)
# ---------------------------------------------------------------------------
MODEL = {"name": "Llama-3-70B", "n_layers": 80, "d_model": 8192, "n_heads": 64,
         "n_kv_heads": 8, "head_dim": 128, "params": 70.6e9}
CONTEXT = 4096           # tokens of KV per sequence
SLO_S = 0.030            # time per output token (one decode step) must not exceed this
TP_OPTIONS = {"H100": [2, 4, 8], "Trn2": [2, 4, 8, 16]}

# Per-chip specs from the vendors' pages (BUILD.md links them). Dense bf16, not "with sparsity".
CHIPS = {
    "H100": {"hbm_bytes": 80e9, "hbm_bw": 3.35e12, "flops": 989e12},
    "Trn2": {"hbm_bytes": 96 * 2**30, "hbm_bw": 2.9e12, "flops": 667e12},
}
# Your assumptions for the all-reduce, each with its source or measurement.
ASSUMPTIONS = {
    "H100": {"link_bw": 450e9, "ar_latency": 5e-6,
             "source": "NVLink 4: about 450 GB/s per direction per GPU (Scaling Book ch. 12); "
                       "about 5 us for an 8 KB all-reduce at TP=8 on Hopper (SiFAR, arXiv 2607.08973)"},
    "Trn2": {"link_bw": 256e9, "ar_latency": 10e-6,
             "source": "assumption: a ring uses one neighbor link pair of the 4x4 torus, taken as a "
                       "quarter of the 1.28 TB/s NeuronLink-v3 per chip; latency assumed 2x Hopper's, "
                       "since no published small-message number was found. Measure before trusting."},
}


def plan(ex, system: str, tp: int) -> dict:
    """The largest batch that fits in HBM and meets SLO_S at CONTEXT for this
    (system, tp), with its tp_decode_step numbers. Returns a dict with system, tp,
    batch and every key tp_decode_step returns. batch = 0 if no batch is feasible.
    """
    chip = dict(CHIPS[system], link_bw=ASSUMPTIONS[system]["link_bw"])
    lat = ASSUMPTIONS[system]["ar_latency"]
    step = lambda b: ex.tp_decode_step(MODEL, chip, tp, b, CONTEXT, lat)  # noqa: E731
    lo, hi = 0, step(1)["max_batch"]           # step time grows with batch: binary search
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if step(mid)["step_time"] <= SLO_S:
            lo = mid
        else:
            hi = mid - 1
    return {"system": system, "tp": tp, "batch": lo, **step(max(lo, 1))}


def choose(rows: list[dict]) -> dict:
    """The feasible row (batch >= 1) with the most tokens/s per chip."""
    feasible = [r for r in rows if r["batch"] >= 1]
    best = max(feasible, key=lambda r: r["tokens_per_s_per_chip"])
    return {"system": best["system"], "tp": best["tp"]}


def design(out_dir: Path) -> None:
    ex = load_exercises()
    rows = [plan(ex, s, tp) for s, tps in TP_OPTIONS.items() for tp in tps]
    doc = {"model": MODEL, "context": CONTEXT, "slo_s": SLO_S, "chips": CHIPS,
           "assumptions": ASSUMPTIONS, "rows": rows, "choice": choose(rows)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "design.json").write_text(json.dumps(doc, indent=2))
    print(f"{'system':>6} {'tp':>3} {'batch':>6} {'step ms':>8} {'comm ms':>8} {'tok/s':>8} {'tok/s/chip':>10}")
    for r in rows:
        print(f"{r['system']:>6} {r['tp']:>3} {r['batch']:>6} {r['step_time'] * 1e3:8.2f} "
              f"{r['t_comm'] * 1e3:8.2f} {r['tokens_per_s']:8.0f} {r['tokens_per_s_per_chip']:10.0f}")
    print(f"choice: {doc['choice']}; wrote {out_dir / 'design.json'}. Now write design.md.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["bench", "design"])
    ap.add_argument("--out", type=Path, default=HERE / "out")
    args = ap.parse_args()
    if args.part == "bench":
        launch(_bench_worker, str(args.out))
    else:
        design(args.out)


if __name__ == "__main__":
    main()
