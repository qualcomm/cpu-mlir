# ===- test_matmul_blocks.py --------------------------------------------------===
#
#  Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
#  SPDX-License-Identifier: BSD-3-Clause.
#  For more license information:
#    https://github.com/qualcomm/cpu-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===
#
# A blocked matmul with different block sizes. On SME each block of A is packed
# through a ZA tile, unless it is tiny. BLOCK_K values that are not a multiple
# of the tile cover the masked edges, and K is not a multiple of BLOCK_K.

import pytest

import torch
import triton
import triton.language as tl


@triton.jit
def matmul_blocks_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                         BLOCK_K: tl.constexpr):
    rm = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        rk = k * BLOCK_K + tl.arange(0, BLOCK_K)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :],
                    mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        b = tl.load(b_ptr + rk[:, None] * N + rn[None, :],
                    mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))


@pytest.mark.parametrize("BLOCK_M, BLOCK_N, BLOCK_K", [
    (32, 32, 4),     # 128 elements: scalar pack
    (32, 64, 8),     # half a tile at SVL 512
    (32, 64, 16),
    (64, 32, 64),
    (128, 64, 32),
])
def test_matmul_blocks(BLOCK_M, BLOCK_N, BLOCK_K, device):
    torch.manual_seed(0)
    M, N, K = 131, 70, 101
    # Small integers: the float32 result is exact.
    a = torch.randint(-8, 8, (M, K), device=device).float()
    b = torch.randint(-8, 8, (K, N), device=device).float()
    c = torch.empty((M, N), dtype=torch.float32, device=device)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    matmul_blocks_kernel[grid](a, b, c, M, N, K, BLOCK_M=BLOCK_M,
                               BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
    torch.testing.assert_close(c, a @ b, atol=0, rtol=0)
