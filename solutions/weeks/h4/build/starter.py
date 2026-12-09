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

// 1. Vector add: one thread per element, guarded.
__global__ void vector_add_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                  float* __restrict__ c, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// 2. Naive matmul: one thread per C element. x -> col, so a warp reads 32 consecutive
//    B elements (coalesced) and one A element (broadcast) per k.
__global__ void matmul_naive_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                    float* __restrict__ C, int M, int N, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) acc += A[(size_t)row * K + k] * B[(size_t)k * N + col];
        C[(size_t)row * N + col] = acc;
    }
}

// 3. Tiled matmul: each block stages TILE x TILE tiles of A and B in shared memory, so
//    every global load feeds TILE multiply-adds instead of one.
__global__ void matmul_tiled_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                    float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int col = blockIdx.x * TILE + tx, row = blockIdx.y * TILE + ty;
    float acc = 0.f;
    for (int ph = 0; ph < (K + TILE - 1) / TILE; ++ph) {
        int ka = ph * TILE + tx, kb = ph * TILE + ty;
        As[ty][tx] = (row < M && ka < K) ? A[(size_t)row * K + ka] : 0.f;   // guards: 0 outside
        Bs[ty][tx] = (kb < K && col < N) ? B[(size_t)kb * N + col] : 0.f;
        __syncthreads();                       // tiles complete before anyone reads them
        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];   // As: broadcast, Bs: consecutive
        __syncthreads();                       // nobody overwrites a tile still being read
    }
    if (row < M && col < N) C[(size_t)row * N + col] = acc;
}

// 4. Reduction: grid-stride loop (coalesced, many elements per thread), warp shuffles,
//    one shared-memory slot per warp, one partial sum per block. Launched twice.
__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;                                  // lane 0 holds the warp's sum
}

__global__ void reduce_sum_kernel(const float* __restrict__ x, float* __restrict__ out, long long n) {
    float s = 0.f;
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) s += x[i];
    s = warp_sum(s);
    __shared__ float warp_part[32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_part[warp] = s;
    __syncthreads();                           // every warp's partial is in shared memory
    if (warp == 0) {
        s = lane < (int)(blockDim.x >> 5) ? warp_part[lane] : 0.f;
        s = warp_sum(s);
        if (lane == 0) out[blockIdx.x] = s;
    }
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
