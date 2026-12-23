# ===- test_batch_matmul_torch.py -------------------------------------------===
#
#  Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
#  SPDX-License-Identifier: BSD-3-Clause.
#  For more license information:
#    https://github.com/qualcomm/cpu-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===
#
# Usage: python test_batch_matmul_torch.py [neon|sve|sme]

import os
import torch
import utils

os.environ.setdefault("QEMU_CPU", "max,sme_fa64=off")


class BatchMatmul(torch.nn.Module):
    def __init__(self, k_shape):
        super(BatchMatmul, self).__init__()
        self.k = torch.nn.Parameter(torch.randn(k_shape))

    def forward(self, q):
        return torch.matmul(q, self.k)


# torch.matmul on 4-D tensors, as in attention: two batch dims (batch, heads).
VARIANTS = [
    ("attention_scores", (1, 12, 7, 64), (1, 12, 64, 7)),
    ("attention_values", (1, 12, 7, 7), (1, 12, 7, 64)),
    ("two_batches", (2, 4, 33, 40), (2, 4, 40, 17)),
]


def test_batch_matmul_torch(options={}):
    all_match = True
    for name, q_shape, k_shape in VARIANTS:
        print(f"\n==> Testing {name} q={q_shape} k={k_shape}")
        manager = utils.ModelManager(BatchMatmul(k_shape).eval(), torch.randn(q_shape))
        manager.create_linalg_module()
        manager.write_bytecode_to_file()
        all_match &= manager.execute_and_compare(rtol=1e-4, atol=1e-4, options=options)
    assert all_match


if __name__ == "__main__":
    test_batch_matmul_torch(utils.get_vector_ext_options_from_args())
