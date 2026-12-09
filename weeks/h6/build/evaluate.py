"""Grade the H6 build from the results.json that starter.py writes.

    python weeks/h6/build/evaluate.py results.json

Targets (see BUILD.md for where each number comes from):
    T1 correctness  every config: error vs an fp32 reference <= 2x PyTorch's own
                    low-precision error for the output, <= 3x for dQ, dK, dV
                    (the rule in flash-attn's tests/test_flash_attn.py)
    T2 speed        causal bf16 (or fp16), B=4, H=16, N=4096, D=64, against SDPA's
                    flash backend on the same GPU: forward >= 0.5x, forward+backward >= 0.4x
    T3 memory       extra peak memory for forward+backward at N=16384 <= 6x the bytes of q
    T4 determinism  two backward passes give bitwise-equal gradients
Exit code 0 only if all four pass.
"""
import json
import sys

FWD_RATIO = 0.5
FWDBWD_RATIO = 0.4
MEM_FACTOR = 6.0
BENCH_SHAPE = [4, 16, 4096, 64]


def grade(res):
    rows = []
    chk = res.get("check", {}).get("rows", [])
    bad = []
    for r in chk:
        for name, factor in (("out", 2), ("dq", 3), ("dk", 3), ("dv", 3)):
            err, err_pt = r[name]
            if not err <= factor * err_pt:
                bad.append(f"{r['config']} {name}: {err:.2e} > {factor} x {err_pt:.2e}")
    ok1 = bool(chk) and not bad
    rows.append(("T1 correctness", ok1, f"{len(chk)} configs" + ("" if ok1 else "; " + ("; ".join(bad[:3]) or "no check results"))))

    b = res.get("bench", {})
    if b:
        shape_ok = b.get("shape") == BENCH_SHAPE and b.get("causal") is True and b.get("dtype") in ("bfloat16", "float16")
        r_f = b["sdpa_fwd_ms"] / b["fwd_ms"]
        r_fb = b["sdpa_fwdbwd_ms"] / b["fwdbwd_ms"]
        ok2 = shape_ok and r_f >= FWD_RATIO and r_fb >= FWDBWD_RATIO
        detail = f"fwd {r_f:.2f}x (need {FWD_RATIO}), fwd+bwd {r_fb:.2f}x (need {FWDBWD_RATIO}) of SDPA flash on {b.get('gpu', '?')}"
        if not shape_ok:
            detail += f"; benchmark must be causal bf16/fp16 at {BENCH_SHAPE}"
        rows.append(("T2 speed", ok2, detail))
        mem = b["memory"]
        factor = mem["peak_extra_bytes"] / mem["q_bytes"]
        rows.append(("T3 memory", factor <= MEM_FACTOR and mem.get("n", 0) >= 16384,
                     f"{factor:.2f}x bytes(q) at N={mem.get('n')} (need <= {MEM_FACTOR})"))
        rows.append(("T4 determinism", b.get("deterministic") is True, f"bitwise equal: {b.get('deterministic')}"))
    else:
        rows += [(t, False, "no bench results: run starter.py --bench") for t in ("T2 speed", "T3 memory", "T4 determinism")]
    return rows


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv else "results.json"
    with open(path) as f:
        res = json.load(f)
    rows = grade(res)
    for name, ok, detail in rows:
        print(f"{'PASS' if ok else 'FAIL'}  {name:15s} {detail}")
    all_ok = all(ok for _, ok, _ in rows)
    print("BUILD: PASS" if all_ok else "BUILD: FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
