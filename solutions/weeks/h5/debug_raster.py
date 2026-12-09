"""Debug drill D2, FIXED: an L2-friendly ("grouped") tile order.

The bug: the last group of row-blocks is short when num_pid_m % group_m != 0,
but the code still used group_m as its height. Its programs then walked rows
past the end of C (masked out, so silently dropped) and only about
group_size / group_m of its columns, so the bottom-right tiles were never
computed and stayed zero. The fix takes the real height of the last group,
min(num_pid_m - first_pid_m, group_m), exactly as Triton's tutorial does. The
order is still grouped, so consecutive programs keep sharing L2.

Symptom it caused: M = 1024 exact; M = 1280 (20 row-blocks, 20 % 8 = 4) had
zero blocks in the bottom right.
"""
import numpy as np


def tile_order(num_pid_m: int, num_pid_n: int, group_m: int) -> list[tuple[int, int]]:
    order = []
    num_pid_in_group = group_m * num_pid_n
    for pid in range(num_pid_m * num_pid_n):
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * group_m
        group_size_m = min(num_pid_m - first_pid_m, group_m)   # FIX: the last group can be short
        local = pid % num_pid_in_group
        pid_m = first_pid_m + local % group_size_m
        pid_n = local // group_size_m
        order.append((pid_m, pid_n))
    return order


def grouped_matmul(A: np.ndarray, B: np.ndarray, BM: int = 64, BN: int = 64, group_m: int = 8) -> np.ndarray:
    M, K = A.shape
    N = B.shape[1]
    nm, nn = -(-M // BM), -(-N // BN)
    C = np.zeros((M, N), dtype=np.result_type(A, B))
    for pid_m, pid_n in tile_order(nm, nn, group_m):
        if pid_m >= nm or pid_n >= nn:      # out-of-range program: return early
            continue
        r0, c0 = pid_m * BM, pid_n * BN
        C[r0:r0 + BM, c0:c0 + BN] = A[r0:r0 + BM] @ B[:, c0:c0 + BN]
    return C
