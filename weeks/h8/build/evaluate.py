"""Grade the Week H8 build: ring all-reduce, tensor fusion, alpha-beta fit, serving design.

    python weeks/h8/build/evaluate.py                  # your starter.py, reads weeks/h8/build/out/
    python weeks/h8/build/evaluate.py --out DIR        # reads DIR/
    python weeks/h8/build/evaluate.py --skip-design    # parts A and B only

Part A and B checks run YOUR functions again, on 4 local processes:
  * ring_allreduce is right for float32 (1,000,003 elements, uneven chunks), float64,
    int64 and a 2-D tensor, uses only isend/irecv/send/recv (collectives are
    blocked), talks only to its two ring neighbors, and sends exactly 2(p-1)/p of
    the tensor; naive_ring_allreduce sends exactly (p-1) whole tensors.
  * timing at 16 MB: ring <= 0.8 x naive and <= 2 x gloo's own all-reduce;
    fusion of 256 x 4 KB tensors at least 5x faster than one ring per tensor.
  * results.json (from `starter.py bench`) holds your alpha-beta fit; it must
    equal the relative-error least-squares fit of your own timings within 2%
    and describe them with a median relative error <= 35%.
Part C checks design.json (from `starter.py design`) and design.md:
  * chip specs within 2% of the vendor pages; link bandwidth and latency
    assumptions plausible and sourced; every row reproduces your tested
    Exercise 6 planner; each batch is the largest that fits and meets the SLO;
    the choice has the most tokens/s per chip; design.md has the required sections.

Networking: rendezvous through a file in a private temporary directory, gloo pinned
to loopback (GLOO_SOCKET_IFNAME), so nothing listens beyond 127.0.0.1.
Exit code 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORLD = 4
CASES = [("float32", (1_000_003,)), ("float64", (4096,)), ("int64", (10,)), ("float32", (3, 7))]
TRAFFIC_N = 2**20
TIMING_N = 2**22                    # 16 MB of float32
FUSION_K, FUSION_NUMEL = 256, 1024
RING_VS_NAIVE, RING_VS_GLOO, FUSION_SPEEDUP = 0.8, 2.0, 5.0
FIT_TOL, FIT_MEDIAN_ERR = 0.02, 0.35
DEADLINE_S = 180
# Vendor numbers per chip (BUILD.md links the pages): HBM bytes, HBM B/s, dense bf16 FLOP/s
SPECS = {"H100": {"hbm_bytes": 80e9, "hbm_bw": 3.35e12, "flops": 989e12},
         "Trn2": {"hbm_bytes": 96 * 2**30, "hbm_bw": 2.9e12, "flops": 667e12}}
LINK_MAX = {"H100": 450e9, "Trn2": 1.28e12}   # per-direction NVLink 4; NeuronLink-v3 per chip
MODEL = {"n_layers": 80, "d_model": 8192, "n_heads": 64, "n_kv_heads": 8, "head_dim": 128, "params": 70.6e9}
TP_OPTIONS = {"H100": [2, 4, 8], "Trn2": [2, 4, 8, 16]}
SECTIONS = ["requirements", "facts and assumptions", "options", "choice", "scaling out", "risks"]
COLLECTIVES = ["all_reduce", "reduce", "all_gather", "all_gather_into_tensor", "reduce_scatter",
               "reduce_scatter_tensor", "broadcast", "all_to_all", "all_to_all_single", "scatter", "gather"]


def default_starter() -> Path:
    if os.environ.get("ML_SOLUTIONS") == "1":
        return ROOT / "solutions" / HERE.relative_to(ROOT) / "starter.py"
    return HERE / "starter.py"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Workers: run the learner's code under a recorder that logs point-to-point traffic
# ---------------------------------------------------------------------------
class Recorder:
    def __init__(self):
        self.orig = {n: getattr(dist, n) for n in ["isend", "irecv", "send", "recv"] + COLLECTIVES}
        self.log = []

    def __enter__(self):
        self.log = []
        for kind, name, peer_arg in (("send", "isend", "dst"), ("recv", "irecv", "src"),
                                     ("send", "send", "dst"), ("recv", "recv", "src")):
            setattr(dist, name, self._wrap(kind, self.orig[name], peer_arg))
        for name in COLLECTIVES:
            setattr(dist, name, self._blocked(name))
        return self

    def __exit__(self, *exc):
        for name, fn in self.orig.items():
            setattr(dist, name, fn)

    def _wrap(self, kind, fn, peer_arg):
        def wrapped(tensor, *args, **kwargs):
            peer = args[0] if args else kwargs.get(peer_arg)
            self.log.append((kind, int(peer), tensor.numel() * tensor.element_size()))
            return fn(tensor, *args, **kwargs)
        return wrapped

    @staticmethod
    def _blocked(name):
        def blocked(*a, **k):
            raise RuntimeError(f"dist.{name} is not allowed: build the ring from point-to-point messages")
        return blocked


def _make(case_i, rank, dtype, shape):
    g = torch.Generator().manual_seed(1000 * case_i + rank)
    if dtype == "int64":
        return torch.randint(-1000, 1000, shape, generator=g, dtype=torch.int64)
    return torch.randn(shape, generator=g, dtype=getattr(torch, dtype))


def _timed(fn, make, reps, rec):
    times = []
    for i in range(reps + 1):
        x = make()
        rec.orig["all_reduce"](torch.zeros(1))  # cheap sync point
        t0 = time.perf_counter()
        with rec:
            fn(x)
        el = torch.tensor([time.perf_counter() - t0], dtype=torch.float64)
        rec.orig["all_reduce"](el, op=dist.ReduceOp.MAX)
        if i:
            times.append(el.item())
    return statistics.median(times)


def _worker(rank, world, initfile, starter, outdir):
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{initfile}", rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=60))  # a deadlocked recv raises, not hangs
    st = load_module(Path(starter), "h8_starter")
    rec = Recorder()
    res = {"rank": rank, "errors": []}

    def guard(label, fn):
        try:
            with rec:
                fn()
            return list(rec.log)
        except Exception as e:  # noqa: BLE001  report, don't crash the group
            res["errors"].append(f"{label}: {type(e).__name__}: {e}")
            return None

    # correctness
    res["correct"] = []
    for i, (dtype, shape) in enumerate(CASES):
        x = _make(i, rank, dtype, shape)
        want = sum(_make(i, r, dtype, shape) for r in range(world))
        guard(f"ring {dtype}{list(shape)}", lambda: st.ring_allreduce(x))
        same = torch.equal(x, want) if dtype == "int64" else torch.allclose(x, want, rtol=1e-5, atol=1e-5)
        res["correct"].append({"case": f"{dtype}{list(shape)}", "ok": bool(same)})
    # traffic
    for name in ("ring_allreduce", "naive_ring_allreduce"):
        x = torch.randn(TRAFFIC_N)
        log = guard(f"{name} traffic", lambda: getattr(st, name)(x))
        res[f"{name}_log"] = log
    # fusion correctness (mixed dtypes, in place)
    ts = [_make(50 + j, rank, "float64" if j % 64 == 7 else "float32", (FUSION_NUMEL,)) for j in range(FUSION_K)]
    want = [sum(_make(50 + j, r, str(t.dtype).split(".")[-1], (FUSION_NUMEL,)) for r in range(world))
            for j, t in enumerate(ts)]
    guard("fused_allreduce", lambda: st.fused_allreduce(ts, 64 * 2**20))
    res["fusion_ok"] = all(torch.allclose(t, w, rtol=1e-5, atol=1e-5) and t.dtype == w.dtype for t, w in zip(ts, want))
    # timing (only if everything above ran)
    if not res["errors"]:
        g = torch.Generator().manual_seed(rank)
        big = lambda: torch.randn(TIMING_N, generator=g)  # noqa: E731
        res["t_ring"] = _timed(st.ring_allreduce, big, 5, rec)
        res["t_naive"] = _timed(st.naive_ring_allreduce, big, 5, rec)
        res["t_gloo"] = _timed(rec.orig["all_reduce"], big, 5, rec)
        many = lambda: [torch.randn(FUSION_NUMEL, generator=g) for _ in range(FUSION_K)]  # noqa: E731
        res["t_unfused"] = _timed(lambda ts_: [st.ring_allreduce(t) for t in ts_], many, 3, rec)
        res["t_fused"] = _timed(lambda ts_: st.fused_allreduce(ts_, 64 * 2**20), many, 3, rec)
    Path(outdir, f"rank{rank}.json").write_text(json.dumps(res))
    dist.destroy_process_group()


def run_workers(starter: Path) -> list[dict]:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    tmp = tempfile.mkdtemp(prefix="h8-eval-")  # private (0700) rendezvous directory
    try:
        ctx = mp.spawn(_worker, args=(WORLD, os.path.join(tmp, "store"), str(starter), tmp),
                       nprocs=WORLD, join=False)
        deadline = time.monotonic() + DEADLINE_S
        while not ctx.join(timeout=1):
            if time.monotonic() > deadline:
                for proc in ctx.processes:
                    proc.terminate()
                raise TimeoutError(f"no result after {DEADLINE_S} s: does every send have a matching receive?")
        return [json.loads(Path(tmp, f"rank{r}.json").read_text()) for r in range(WORLD)]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Grading
# ---------------------------------------------------------------------------
def relative_fit(nbytes, seconds, p):
    n, t = np.asarray(nbytes, float), np.asarray(seconds, float)
    A = np.stack([np.ones_like(n), n], axis=1) / t[:, None]
    (c0, c1), *_ = np.linalg.lstsq(A, np.ones_like(t), rcond=None)
    return c0 / (2 * (p - 1)), c1 * p / (2 * (p - 1))


def grade(out: Path, starter: Path, skip_design: bool) -> bool:
    rows = []

    def check(name, value, passed, note=""):
        rows.append((name, value, "PASS" if passed else "FAIL", note))

    # ---- Parts A and B, re-run on 4 processes
    try:
        res = run_workers(starter)
    except Exception as e:  # noqa: BLE001
        print(f"FAIL: the workers crashed: {type(e).__name__}: {str(e)[-800:]}")
        return False
    errors = sorted({e for r in res for e in r["errors"]})
    for e in errors:
        print(f"error: {e}")
    for i, c in enumerate(res[0]["correct"]):
        ok = all(r["correct"][i]["ok"] for r in res)
        check(f"ring sum {c['case']}", float(ok), ok, "every rank must hold the sum, in place")
    p = WORLD
    for name, want_bytes in (("ring_allreduce", 2 * (p - 1) * TRAFFIC_N * 4 // p),
                             ("naive_ring_allreduce", (p - 1) * TRAFFIC_N * 4)):
        sent_ok, nbr_ok, sent = True, True, []
        for r in res:
            log = r.get(f"{name}_log")
            if log is None:
                sent_ok = nbr_ok = False
                continue
            rank = r["rank"]
            sends = [(peer, b) for k, peer, b in log if k == "send"]
            recvs = [(peer, b) for k, peer, b in log if k == "recv"]
            total = sum(b for _, b in sends)
            sent.append(total)
            sent_ok &= total == want_bytes and sum(b for _, b in recvs) == want_bytes
            dsts, srcs = {d for d, _ in sends}, {s for s, _ in recvs}
            fwd = ({(rank + 1) % p}, {(rank - 1) % p})
            nbr_ok &= (dsts, srcs) in (fwd, fwd[::-1])
        check(f"{name}: bytes sent per rank", max(sent) if sent else float("nan"), sent_ok,
              f"must be exactly {want_bytes} for {TRAFFIC_N} float32 ({'2(p-1)/p' if name[0] == 'r' else '(p-1)'} x n)")
        check(f"{name}: neighbors only", float(nbr_ok), nbr_ok, "send to one ring neighbor, receive from the other")
    ok = all(r["fusion_ok"] for r in res)
    check("fused_allreduce sums (fp32 + fp64)", float(ok), ok, "every tensor summed in place, dtype kept")
    if "t_ring" in res[0]:
        t = res[0]
        check("time ring / naive at 16 MB", t["t_ring"] / t["t_naive"], t["t_ring"] <= RING_VS_NAIVE * t["t_naive"],
              f"<= {RING_VS_NAIVE} ({t['t_ring'] * 1e3:.1f} vs {t['t_naive'] * 1e3:.1f} ms)")
        check("time ring / gloo all_reduce at 16 MB", t["t_ring"] / t["t_gloo"], t["t_ring"] <= RING_VS_GLOO * t["t_gloo"],
              f"<= {RING_VS_GLOO} ({t['t_gloo'] * 1e3:.1f} ms for gloo)")
        sp = t["t_unfused"] / t["t_fused"]
        check("fusion speedup, 256 x 4 KB", sp, sp >= FUSION_SPEEDUP,
              f">= {FUSION_SPEEDUP} ({t['t_unfused'] * 1e3:.0f} vs {t['t_fused'] * 1e3:.1f} ms)")
    else:
        check("timing", float("nan"), False, "skipped because of the errors above")
    # ---- results.json: the alpha-beta fit
    rpath = out / "results.json"
    if not rpath.exists():
        check("results.json", float("nan"), False, f"missing in {out}: run `starter.py bench`")
    else:
        rj = json.loads(rpath.read_text())
        a_ref, b_ref = relative_fit(rj["sizes_bytes"], rj["ring_s"], rj["world"])
        a, b = rj["alpha_beta"]["alpha_s"], rj["alpha_beta"]["beta_s_per_byte"]
        err = max(abs(a / a_ref - 1), abs(b / b_ref - 1)) if a_ref > 0 and b_ref > 0 else float("inf")
        check("alpha-beta = relative LS fit", err, err <= FIT_TOL and a > 0 and b > 0,
              f"<= {FIT_TOL}; alpha {a * 1e6:.1f} us, 1/beta {1 / b / 1e9 if b > 0 else float('nan'):.2f} GB/s")
        pw = rj["world"]
        model = [2 * (pw - 1) * a + 2 * (pw - 1) / pw * n * b for n in rj["sizes_bytes"]]
        med = statistics.median(abs(m / s - 1) for m, s in zip(model, rj["ring_s"]))
        check("alpha-beta median rel. error", med, med <= FIT_MEDIAN_ERR, f"<= {FIT_MEDIAN_ERR}")
    # ---- Part C
    if not skip_design:
        grade_design(out, starter, check)
    width = max(len(r[0]) for r in rows)
    ok = all(r[2] == "PASS" for r in rows)
    for name, value, status, note in rows:
        print(f"{status}  {name:<{width}}  {value:>10.4g}  {note}")
    print(f"\nbuild target: {'PASS' if ok else 'FAIL'}")
    return ok


def grade_design(out: Path, starter: Path, check) -> None:
    dpath = out / "design.json"
    if not dpath.exists():
        check("design.json", float("nan"), False, f"missing in {out}: run `starter.py design`")
        return
    d = json.loads(dpath.read_text())
    for system, spec in SPECS.items():
        for k, v in spec.items():
            got = float(d["chips"].get(system, {}).get(k) or float("nan"))
            hint = " (dense bf16, not the 'with sparsity' figure)" if k == "flops" else ""
            check(f"spec {system} {k}", got, abs(got / v - 1) <= 0.02, f"vendor page: {v:.4g}{hint}")
    for system in SPECS:
        a = d["assumptions"].get(system, {})
        lb, lat, src = float(a.get("link_bw") or 0), float(a.get("ar_latency") or 0), str(a.get("source") or "")
        check(f"assumption {system} link_bw", lb, 0 < lb <= LINK_MAX[system] * 1.02,
              f"<= {LINK_MAX[system]:.3g} B/s " + ("per direction (NVLink's 900 GB/s counts both)"
                                                    if system == "H100" else "(all NeuronLink-v3 links of a chip)"))
        check(f"assumption {system} ar_latency", lat, 1e-6 <= lat <= 1e-3, "between 1 us and 1 ms")
        check(f"assumption {system} source", float(len(src)), len(src) >= 20, "say where each number comes from")
    model_ok = all(d["model"].get(k) == v for k, v in MODEL.items())
    check("model config", float(model_ok), model_ok, "Llama-3-70B as given in the starter")
    ex_path = Path(starter).resolve().parent.parent / "exercises.py"
    ex = load_module(ex_path, "h8_exercises_eval")
    env = dict(os.environ)
    tests = subprocess.run([sys.executable, "-m", "pytest", str(HERE.parent.relative_to(ROOT)), "-q", "-k", "tp_decode"],
                           cwd=ROOT, env=env, capture_output=True, text=True)
    check("Exercise 6 tests (tp_decode)", float(tests.returncode == 0), tests.returncode == 0,
          "pytest weeks/h8 -k tp_decode must pass")
    seen, rows_ok, batch_ok = set(), True, True
    slo, ctx = d["slo_s"], d["context"]
    for r in d["rows"]:
        system, tp, b = r["system"], r["tp"], r["batch"]
        seen.add((system, tp))
        chip = dict(d["chips"][system], link_bw=d["assumptions"][system]["link_bw"])
        lat = d["assumptions"][system]["ar_latency"]
        step = lambda bb: ex.tp_decode_step(d["model"], chip, tp, bb, ctx, lat)  # noqa: E731
        ref = step(max(b, 1))
        rows_ok &= all(r.get(k) is not None and math.isclose(float(r[k]), float(v), rel_tol=1e-9)
                       for k, v in ref.items())
        good = lambda bb: bb >= 1 and step(bb)["fits"] and step(bb)["step_time"] <= slo  # noqa: E731
        batch_ok &= (b == 0 or good(b)) and not good(b + 1)
    want = {(s, tp) for s, tps in TP_OPTIONS.items() for tp in tps}
    check("all (system, tp) options", float(len(seen & want)), seen >= want, f"{sorted(want)}")
    check("rows match your planner", float(rows_ok), rows_ok, "every number from tp_decode_step")
    check("batch = largest feasible", float(batch_ok), batch_ok, f"fits in HBM and step <= {slo * 1e3:.0f} ms")
    feas = [r for r in d["rows"] if r["batch"] >= 1]
    best = max(feas, key=lambda r: r["tokens_per_s_per_chip"]) if feas else None
    ok = best is not None and d["choice"] == {"system": best["system"], "tp": best["tp"]}
    check("choice = most tokens/s per chip", float(ok), ok, f"{d.get('choice')}")
    md = out / "design.md"
    text = md.read_text().lower() if md.exists() else ""
    heads = [h.strip("# ").strip() for h in re.findall(r"^##\s+.+$", text, flags=re.M)]
    missing = [s for s in SECTIONS if not any(h.startswith(s) for h in heads)]
    words = len(re.findall(r"[a-z0-9]+", text))
    check("design.md sections", float(len(SECTIONS) - len(missing)), md.exists() and not missing,
          f"missing: {missing}" if missing else "all present")
    check("design.md length (words)", float(words), words >= 600, ">= 600 words")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "out")
    ap.add_argument("--starter", type=Path, default=None, help="grade this starter.py instead of yours")
    ap.add_argument("--skip-design", action="store_true")
    args = ap.parse_args(argv)
    starter = (args.starter or default_starter()).resolve()
    return 0 if grade(args.out, starter, args.skip_design) else 1


if __name__ == "__main__":
    sys.exit(main())
