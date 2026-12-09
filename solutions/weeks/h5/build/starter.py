"""Week H5 build harness: compile your GEMM kernels, check them, time them against cuBLAS.

Run on the GPU machine, from the folder that holds this file:

    python starter.py --templates          # write sgemm.cu and hgemm.cu skeletons (never overwrites)
    python starter.py --part a             # Part A: FP32 ladder in sgemm.cu (any NVIDIA GPU, free T4 is fine)
    python starter.py --part b             # Part B: BF16 tensor-core GEMM in hgemm.cu (H100 only)
    python starter.py --selftest           # CPU-only plumbing test of the harness itself

Each part writes out/results_<part>.json; grade it with `python evaluate.py`.
The CUDA is yours (see BUILD.md). The TODOs in this file are the benchmarking
itself: flushing L2, timing with CUDA events, counting FLOPs and measuring error.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

SGEMM_TEMPLATE = r"""// Part A: the FP32 GEMM ladder (Boehm's kernels 1-6). C = A @ B, all row-major.
// A is (M, K), B is (K, N), C is (M, N). Kernel 1 is given; add kernels 2-6 as
// new cases of the switch. Keep every kernel correct for any M, N, K (guard the edges).
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

// Kernel 1 (given): one thread per element of C. threadIdx.x walks the ROWS of C,
// so the 32 lanes of a warp read 32 different rows of A: uncoalesced on purpose.
__global__ void sgemm_naive(int M, int N, int K, const float* A, const float* B, float* C) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;   // row of C
  const int y = blockIdx.y * blockDim.y + threadIdx.y;   // column of C
  if (x < M && y < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[(size_t)x * K + k] * B[(size_t)k * N + y];
    C[(size_t)x * N + y] = acc;
  }
}

// Kernel 2: global-memory coalescing. Kernel 3: shared-memory blocking.
// Kernel 4: 1-D block tiling. Kernel 5: 2-D block tiling. Kernel 6: vectorized loads.
// (notes.md section 2; Boehm's post, kernels 2-6)

torch::Tensor sgemm(torch::Tensor A, torch::Tensor B, int64_t kernel) {
  TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be CUDA tensors");
  TORCH_CHECK(A.scalar_type() == at::kFloat && B.scalar_type() == at::kFloat, "A and B must be float32");
  TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "A and B must be contiguous (row-major)");
  const int M = A.size(0), K = A.size(1), N = B.size(1);
  TORCH_CHECK(B.size(0) == K, "inner dimensions must match");
  auto C = torch::empty({M, N}, A.options());
  const float* a = A.data_ptr<float>();
  const float* b = B.data_ptr<float>();
  float* c = C.data_ptr<float>();
  switch (kernel) {
    case 1: {
      dim3 block(32, 32), grid(CEIL_DIV(M, 32), CEIL_DIV(N, 32));
      sgemm_naive<<<grid, block>>>(M, N, K, a, b, c);
      break;
    }
    // case 2: ... break;
    default:
      TORCH_CHECK(false, "kernel ", kernel, " is not implemented yet");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return C;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("sgemm", &sgemm, "FP32 GEMM ladder"); }
"""

HGEMM_TEMPLATE = r"""// Part B: BF16 tensor-core GEMM for H100, with the interface of MIT 6.S894 Lab 10.
// A is (M, K) and B is (N, K), both K-major (row-major with K contiguous).
// C = A @ B^T is (M, N), stored M-major: C[m + n * M]. Accumulate in FP32.
// Replace the naive kernel below with yours. If you use the Lab 10 helper headers,
// copy tma-interface.cuh and wgmma-interface.cuh next to this file and include them.
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
// #include "tma-interface.cuh"
// #include "wgmma-interface.cuh"

typedef __nv_bfloat16 bf16;

// Naive placeholder: correct, and about 1% of cuBLAS. It exists so the harness runs.
__global__ void hgemm_naive(int M, int N, int K, const bf16* A, const bf16* B, bf16* C) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;   // consecutive lanes: consecutive m
  const int n = blockIdx.y * blockDim.y + threadIdx.y;
  if (m < M && n < N) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k)
      acc += __bfloat162float(A[(size_t)m * K + k]) * __bfloat162float(B[(size_t)n * K + k]);
    C[(size_t)n * M + m] = __float2bfloat16(acc);
  }
}

void launch_h100_matmul(int M, int N, int K, bf16* A, bf16* B, bf16* C) {
  dim3 block(32, 8), grid((M + 31) / 32, (N + 7) / 8);
  hgemm_naive<<<grid, block>>>(M, N, K, A, B, C);
}

torch::Tensor hgemm(torch::Tensor A, torch::Tensor B) {
  TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be CUDA tensors");
  TORCH_CHECK(A.scalar_type() == at::kBFloat16 && B.scalar_type() == at::kBFloat16, "A and B must be bf16");
  TORCH_CHECK(A.is_contiguous() && B.is_contiguous(), "A (M, K) and B (N, K) must be contiguous");
  const int M = A.size(0), K = A.size(1), N = B.size(0);
  TORCH_CHECK(B.size(1) == K, "B must be (N, K)");
  auto Ct = torch::empty({N, M}, A.options());            // M-major C, as in Lab 10
  launch_h100_matmul(M, N, K, reinterpret_cast<bf16*>(A.data_ptr()),
                     reinterpret_cast<bf16*>(B.data_ptr()), reinterpret_cast<bf16*>(Ct.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return Ct.t();                                           // (M, N) view of the M-major buffer
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("hgemm", &hgemm, "BF16 GEMM, C = A @ B^T"); }
"""


# ---------------------------------------------------------------------------
# The benchmarking pieces (the TODOs of the starter)
# ---------------------------------------------------------------------------
def make_flush_buffer(device: torch.device) -> torch.Tensor | None:
    """A buffer at least twice the GPU's L2 size (and at least 256 MiB). Zeroing it
    before each timed call evicts A, B and C, so every call starts with a cold L2.
    Returns None on the CPU (self-test)."""
    if device.type != "cuda":
        return None
    l2 = getattr(torch.cuda.get_device_properties(device), "L2_cache_size", 50 << 20)
    nbytes = max(2 * l2, 256 << 20)
    return torch.empty(nbytes // 4, dtype=torch.float32, device=device)


def time_ms(fn, warmup: int, reps: int, flush: torch.Tensor | None) -> list[float]:
    """Run fn `warmup` times untimed, then `reps` times, each timed on its own.

    GPU: flush L2 before each call (outside the timed region), record a CUDA event
    pair around the call only, synchronize once at the end, read elapsed_time.
    CPU (flush is None): time.perf_counter around each call.
    Returns the list of per-call times in milliseconds."""
    for _ in range(warmup):
        fn()
    if flush is None:
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e3)
        return times
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for s, e in zip(starts, ends):
        flush.zero_()                 # evict the operands; not part of the measurement
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()          # one sync: no host round trip inside the loop
    return [s.elapsed_time(e) for s, e in zip(starts, ends)]


def tflops(M: int, N: int, K: int, ms: float) -> float:
    """TFLOP/s of an M x N x K GEMM that took ms milliseconds: 2*M*N*K FLOPs
    (one multiply and one add per term)."""
    return 2.0 * M * N * K / (ms * 1e-3) / 1e12


def rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    """Relative Frobenius error ||out - ref|| / ||ref||, computed in float64."""
    out, ref = out.double(), ref.double()
    return float(torch.linalg.norm(out - ref) / torch.linalg.norm(ref))


# ---------------------------------------------------------------------------
# Harness (given)
# ---------------------------------------------------------------------------
def fp32_settings() -> dict:
    """Turn TF32 off so 'FP32' really means FP32, and record what the run used."""
    m = torch.backends.cuda.matmul
    m.allow_tf32 = False
    if hasattr(m, "fp32_precision"):
        m.fp32_precision = "ieee"
    torch.backends.cudnn.allow_tf32 = False
    return {"allow_tf32": bool(m.allow_tf32),
            "fp32_precision": getattr(m, "fp32_precision", "n/a"),
            "allow_bf16_reduced_precision_reduction": bool(m.allow_bf16_reduced_precision_reduction)}


def write_templates() -> None:
    for name, text in (("sgemm.cu", SGEMM_TEMPLATE), ("hgemm.cu", HGEMM_TEMPLATE)):
        path = HERE / name
        if path.exists():
            print(f"{name} exists: left untouched")
        else:
            path.write_text(text)
            print(f"wrote {name}")


def build(name: str, hopper: bool):
    from torch.utils.cpp_extension import load
    src = HERE / f"{name}.cu"
    if not src.exists():
        raise SystemExit(f"{src} not found: run `python starter.py --templates` first")
    flags = ["-O3", "-lineinfo"]
    if hopper:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"   # wgmma, TMA and setmaxnreg need sm_90a
        flags += ["-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                  "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__"]
    return load(name=f"h5_{name}", sources=[str(src)], extra_cuda_cflags=flags,
                extra_ldflags=["-lcuda"], extra_include_paths=[str(HERE)], verbose=False)


def _meta(device: torch.device, warmup: int, reps: int, flush) -> dict:
    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "timing": {"timer": "cuda_event" if flush is not None else "perf_counter", "warmup": warmup,
                   "reps": reps, "statistic": "median",
                   "l2_flush_bytes": int(flush.numel() * 4) if flush is not None else 0},
    }


def _entry(M, N, K, times, err) -> dict:
    ms = statistics.median(times)
    return {"ms": ms, "tflops": tflops(M, N, K, ms), "rel_err": err, "times_ms": times}


def run_part_a(size: int, device: torch.device, sgemm=None, kernels=range(1, 7),
               warmup: int = 2, reps: int = 10) -> dict:
    settings = fp32_settings()
    if sgemm is None:
        sgemm = build("sgemm", hopper=False).sgemm
    g = torch.Generator(device=device).manual_seed(0)
    M = N = K = size
    A = torch.randn(M, K, device=device, generator=g)
    B = torch.randn(K, N, device=device, generator=g)
    ref = A.double() @ B.double()
    flush = make_flush_buffer(device)
    res = {"part": "a", **_meta(device, warmup, reps, flush), "settings": settings,
           "M": M, "N": N, "K": K, "kernels": {}}
    for k in kernels:
        try:
            out = sgemm(A, B, k)
        except RuntimeError as e:
            print(f"kernel {k}: skipped ({str(e).splitlines()[0]})")
            continue
        err = rel_err(out, ref)
        res["kernels"][str(k)] = _entry(M, N, K, time_ms(lambda: sgemm(A, B, k), warmup, reps, flush), err)
        print(f"kernel {k}: {res['kernels'][str(k)]['tflops']:.3f} TFLOP/s, rel err {err:.1e}")
    err = rel_err(A @ B, ref)
    res["cublas"] = _entry(M, N, K, time_ms(lambda: A @ B, warmup, reps, flush), err)
    print(f"cuBLAS FP32: {res['cublas']['tflops']:.3f} TFLOP/s, rel err {err:.1e}")
    return res


def run_part_b(sizes, device: torch.device, hgemm=None, warmup: int = 10, reps: int = 30,
               ref_rows: int = 256) -> dict:
    settings = fp32_settings()
    if hgemm is None:
        hgemm = build("hgemm", hopper=True).hgemm
    flush = make_flush_buffer(device)
    res = {"part": "b", **_meta(device, warmup, reps, flush), "settings": settings, "runs": []}
    for S in sizes:
        M = N = K = S
        g = torch.Generator(device=device).manual_seed(S)
        A = torch.randn(M, K, device=device, generator=g).to(torch.bfloat16)
        B = torch.randn(N, K, device=device, generator=g).to(torch.bfloat16)   # (N, K): K-major
        out = hgemm(A, B)
        assert out.shape == (M, N) and out.dtype == torch.bfloat16, "hgemm must return (M, N) bf16"
        cub = torch.matmul(A, B.t())
        # FP32 reference on a sample of rows (always including the first and last).
        rows = torch.cat([torch.tensor([0, M - 1]),
                          torch.randperm(M, generator=torch.Generator().manual_seed(S))[: ref_rows - 2]]).to(device)
        ref = A[rows].float() @ B.float().t()
        run = {"M": M, "N": N, "K": K,
               "rel_err": rel_err(out[rows], ref),
               "rel_err_vs_cublas": rel_err(out, cub),
               "cublas_rel_err": rel_err(cub[rows], ref)}
        tc = time_ms(lambda: torch.matmul(A, B.t()), warmup, reps, flush)
        tk = time_ms(lambda: hgemm(A, B), warmup, reps, flush)
        run.update({"cublas_ms": statistics.median(tc), "kernel_ms": statistics.median(tk),
                    "cublas_times_ms": tc, "kernel_times_ms": tk})
        run["cublas_tflops"] = tflops(M, N, K, run["cublas_ms"])
        run["kernel_tflops"] = tflops(M, N, K, run["kernel_ms"])
        print(f"{S}: kernel {run['kernel_tflops']:.0f} TFLOP/s, cuBLAS {run['cublas_tflops']:.0f} "
              f"({run['kernel_tflops'] / run['cublas_tflops']:.1%}), rel err {run['rel_err']:.1e}")
        res["runs"].append(run)
        del A, B, out, cub, ref
    return res


def selftest(out_dir: Path) -> None:
    """CPU-only check of the harness: torch's own matmul stands in for the kernels."""
    cpu = torch.device("cpu")
    a = run_part_a(64, cpu, sgemm=lambda A, B, k: A @ B, warmup=1, reps=3)
    b = run_part_b([64, 128], cpu, hgemm=lambda A, B: (A.float() @ B.float().t()).to(torch.bfloat16),
                   warmup=1, reps=3, ref_rows=16)
    assert abs(tflops(4096, 4096, 4096, 1.0) - 137.438953472) < 1e-6, "count 2*M*N*K FLOPs"
    assert all(v["rel_err"] < 1e-6 for v in a["kernels"].values()), "FP32 stand-in must match FP64"
    assert all(r["rel_err"] < 4e-3 for r in b["runs"]), "bf16 output of an FP32-accumulated GEMM"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, res in (("results_a.json", a), ("results_b.json", b)):
        (out_dir / name).write_text(json.dumps(res, indent=1))
    print(f"selftest OK: wrote {out_dir}/results_a.json and results_b.json (CPU, not gradeable)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=["a", "b"])
    p.add_argument("--templates", action="store_true")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--size", type=int, default=4096, help="Part A problem size (M = N = K)")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    torch.manual_seed(0)
    if args.templates:
        write_templates()
    elif args.selftest:
        selftest(args.out)
    elif args.part:
        if not torch.cuda.is_available():
            raise SystemExit("no CUDA device: run this on the GPU machine (or use --selftest)")
        dev = torch.device("cuda")
        res = run_part_a(args.size, dev) if args.part == "a" else run_part_b([4096, 8192], dev)
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / f"results_{args.part}.json"
        path.write_text(json.dumps(res, indent=1))
        print(f"wrote {path}; grade it with `python evaluate.py`")
    else:
        p.print_help()


if __name__ == "__main__":
    main()
