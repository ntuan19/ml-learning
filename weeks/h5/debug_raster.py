"""Debug drill D2: an L2-friendly ("grouped") tile order.

`tile_order` maps each linear program id to the output tile (pid_m, pid_n) it
computes. It launches GROUP_M row-blocks side by side, so consecutive programs
share A and B tiles while they are still in L2 (the order of Triton's matmul
tutorial, and the {8, N, M/8} order of ThunderKittens Table 3). `grouped_matmul`
computes C = A @ B one tile per program in that order; a program whose tile lies
outside C returns early, as a guarded kernel does.

Symptom: with 64 x 64 tiles and GROUP_M = 8, M = 1024 is exact, but M = 1280
leaves blocks of zeros in the bottom right of C. Counting the distinct tiles
the programs computed gives fewer than there are tiles.

Find the bug and fix it in place. Keep the grouped order: a plain row-major
loop is not a fix.
"""
import numpy as np


def tile_order(num_pid_m: int, num_pid_n: int, group_m: int) -> list[tuple[int, int]]:
    order = []
    num_pid_in_group = group_m * num_pid_n
    for pid in range(num_pid_m * num_pid_n):
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * group_m
        group_size_m = group_m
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
