"""Week H4 build: four CUDA kernels, checked and timed against PyTorch.

    python weeks/h4/build/starter.py       # compile and smoke-test your kernels (needs a CUDA GPU)
    python weeks/h4/build/evaluate.py      # full correctness checks, benchmark and grade

Fill in the four kernels in KERNELS below. The host code that allocates the outputs,
picks the launch configuration and binds everything to Python is written for you; read
it, because the launch configuration and the kernel's index math must agree.

Setup on Colab (Runtime > Change runtime type > T4 GPU), from a clone of the course:
    !pip install -q ninja
    !python weeks/h4/build/starter.py
The first compile takes about a minute; later runs reuse the cache in ~/.cache/torch_extensions.
Handout: weeks/h4/build/BUILD.md.
"""
from __future__ import annotations

import torch

KERNELS = r"""
#ifndef TILE
#define TILE 32          // tile width of the shared-memory matmul (try 16 as an experiment)
#endif
#define THREADS 256      // threads per block for the 1-D kernels
#define REDUCE_BLOCKS 1024

// 1. Vector add: c[i] = a[i] + b[i]. Launched with cdiv(n, THREADS) blocks of THREADS threads.
//    TODO: compute the global index i (as long long), guard i < n, write c[i].
__global__ void vector_add_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                  float* __restrict__ c, long long n) {
}

// 2. Naive matmul C = A @ B, row-major, A (M, K), B (K, N). Launched with block (32, 8) and
//    grid (cdiv(N, 32), cdiv(M, 8)). TODO: map threadIdx.x to the column so a warp's B loads
//    are coalesced, guard row < M and col < N, accumulate the K products in a float register.
__global__ void matmul_naive_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                    float* __restrict__ C, int M, int N, int K) {
}

// 3. Tiled matmul. Launched with block (TILE, TILE) and grid (cdiv(N, TILE), cdiv(M, TILE)).
//    TODO: declare __shared__ float As[TILE][TILE], Bs[TILE][TILE]. For each phase
//    ph < cdiv(K, TILE): load As[ty][tx] = A[row, ph*TILE + tx] and Bs[ty][tx] = B[ph*TILE + ty, col]
//    (0.0 when out of range), __syncthreads(), add the TILE products, __syncthreads() again.
//    Write C[row, col] at the end if it is in range. (Exercise 6 is this kernel in NumPy.)
__global__ void matmul_tiled_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                    float* __restrict__ C, int M, int N, int K) {
}

// 4. Reduction. Launched twice by the host: first with min(cdiv(n, THREADS), REDUCE_BLOCKS)
//    blocks writing one partial sum each to out[blockIdx.x], then with 1 block over the partials.
//    TODO: grid-stride loop (i += gridDim.x * blockDim.x) into a register, then a warp shuffle
//    sum (__shfl_down_sync, offsets 16..1), one __shared__ slot per warp, __syncthreads(),
//    and warp 0 sums the slots. Lane 0 of warp 0 writes out[blockIdx.x].
__global__ void reduce_sum_kernel(const float* __restrict__ x, float* __restrict__ out, long long n) {
}
"""

HOST = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
""" + KERNELS + r"""
#define CHECK_F32_CUDA(x) TORCH_CHECK((x).is_cuda() && (x).scalar_type() == torch::kFloat32, #x " must be a float32 CUDA tensor")

torch::Tensor vector_add(torch::Tensor a, torch::Tensor b) {
    CHECK_F32_CUDA(a); CHECK_F32_CUDA(b);
    TORCH_CHECK(a.sizes() == b.sizes(), "shapes differ");
    a = a.contiguous(); b = b.contiguous();
    auto c = torch::empty_like(a);
    long long n = a.numel();
    if (n == 0) return c;
    vector_add_kernel<<<(unsigned)((n + THREADS - 1) / THREADS), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

static torch::Tensor matmul_launch(torch::Tensor A, torch::Tensor B, bool tiled) {
    CHECK_F32_CUDA(A); CHECK_F32_CUDA(B);
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && A.size(1) == B.size(0), "need (M, K) @ (K, N)");
    A = A.contiguous(); B = B.contiguous();
    int M = A.size(0), K = A.size(1), N = B.size(1);
    auto C = torch::empty({M, N}, A.options());
    if (C.numel() == 0) return C;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (tiled) {
        dim3 block(TILE, TILE), grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
        matmul_tiled_kernel<<<grid, block, 0, stream>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    } else {
        dim3 block(32, 8), grid((N + 31) / 32, (M + 7) / 8);
        matmul_naive_kernel<<<grid, block, 0, stream>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

torch::Tensor matmul_naive(torch::Tensor A, torch::Tensor B) { return matmul_launch(A, B, false); }
torch::Tensor matmul_tiled(torch::Tensor A, torch::Tensor B) { return matmul_launch(A, B, true); }

torch::Tensor reduce_sum(torch::Tensor x) {
    CHECK_F32_CUDA(x);
    x = x.contiguous();
    long long n = x.numel();
    int blocks = (int)std::max<long long>(1, std::min<long long>((n + THREADS - 1) / THREADS, REDUCE_BLOCKS));
    auto partial = torch::empty({blocks}, x.options());
    auto out = torch::empty({1}, x.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    reduce_sum_kernel<<<blocks, THREADS, 0, stream>>>(x.data_ptr<float>(), partial.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    reduce_sum_kernel<<<1, THREADS, 0, stream>>>(partial.data_ptr<float>(), out.data_ptr<float>(), blocks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out.squeeze(0);
}
"""

CPP_DECLS = """
torch::Tensor vector_add(torch::Tensor a, torch::Tensor b);
torch::Tensor matmul_naive(torch::Tensor A, torch::Tensor B);
torch::Tensor matmul_tiled(torch::Tensor A, torch::Tensor B);
torch::Tensor reduce_sum(torch::Tensor x);
"""

FUNCTIONS = ["vector_add", "matmul_naive", "matmul_tiled", "reduce_sum"]


def load(verbose: bool = False, name: str = "h4_build_kernels"):
    """Compile KERNELS + HOST with torch.utils.cpp_extension.load_inline and return the module."""
    from torch.utils.cpp_extension import load_inline

    return load_inline(name=name, cpp_sources=CPP_DECLS, cuda_sources=HOST, functions=FUNCTIONS,
                       extra_cuda_cflags=["-O3", "-lineinfo"], verbose=verbose)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU here. Run this on Colab (T4) or any machine with an NVIDIA GPU.")
    mod = load(verbose=True)
    a, b = torch.randn(1000, device="cuda"), torch.randn(1000, device="cuda")
    A, B = torch.randn(37, 50, device="cuda"), torch.randn(50, 29, device="cuda")
    x = torch.randint(0, 4, (100_003,), device="cuda").float()
    print("vector_add   max err", (mod.vector_add(a, b) - (a + b)).abs().max().item())
    print("matmul_naive max err", (mod.matmul_naive(A, B) - A @ B).abs().max().item())
    print("matmul_tiled max err", (mod.matmul_tiled(A, B) - A @ B).abs().max().item())
    print("reduce_sum   got", mod.reduce_sum(x).item(), "expected", x.sum().item())
    print("Now run: python weeks/h4/build/evaluate.py")
