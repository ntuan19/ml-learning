"""Debug drill D1: a 2-D kernel launch for bias + ReLU.

Setting: out[r, c] = max(x[r, c] + bias[c], 0) on a row-major (rows, cols) float32
matrix. The kernel is written the CUDA way, as one function per thread, and `launch` runs
it once for every thread of the grid, exactly like kernel<<<grid, block>>>(...). Blocks
are 32 x 8 threads, and threadIdx.x walks along a row so that a warp's loads are coalesced.

Symptom: on a 64 x 64 batch the output matches NumPy exactly. On a (100, 300) batch a
large part of the output stays exactly 0.0, even where x + bias is clearly positive; on a
(300, 100) batch it is a different part. Nothing crashes and no index goes out of range.
Find the one silent bug and fix it. Run `python weeks/h4/debug_launch_2d.py`.
"""
import numpy as np

BX, BY = 32, 8  # threads per block in x and y


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def launch(kernel, grid, block, *args):
    """Run kernel(block_idx, thread_idx, block_dim, *args) for every thread; grid and block are (x, y)."""
    for byi in range(grid[1]):
        for bxi in range(grid[0]):
            for ty in range(block[1]):
                for tx in range(block[0]):
                    kernel((bxi, byi), (tx, ty), block, *args)


def bias_relu_kernel(block_idx, thread_idx, block_dim, x, bias, out):
    col = block_idx[0] * block_dim[0] + thread_idx[0]  # x walks along a row: coalesced
    row = block_idx[1] * block_dim[1] + thread_idx[1]
    rows, cols = x.shape
    if row < rows and col < cols:  # edge blocks hang over the matrix
        out[row, col] = max(x[row, col] + bias[col], 0.0)


def launch_config(rows: int, cols: int):
    """Return (grid, block) that covers a (rows, cols) matrix."""
    block = (BX, BY)
    grid = (cdiv(cols, BX), cdiv(rows, BY))  # FIX: grid.x counts blocks along the columns, grid.y along the rows
    return grid, block


def bias_relu(x: np.ndarray, bias: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x)
    grid, block = launch_config(*x.shape)
    launch(bias_relu_kernel, grid, block, x, bias, out)
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for shape in [(64, 64), (100, 300), (300, 100)]:
        x = rng.normal(size=shape).astype(np.float32) + 1.0
        bias = rng.normal(size=shape[1]).astype(np.float32)
        ref = np.maximum(x + bias, 0.0)
        out = bias_relu(x, bias)
        print(shape, "max abs error", float(np.abs(out - ref).max()), "zeros", int((out == 0).sum()), "vs", int((ref == 0).sum()))
