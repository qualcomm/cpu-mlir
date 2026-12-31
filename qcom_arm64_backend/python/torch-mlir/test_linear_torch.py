# ===- test_linear_torch.py ---------------------------------------------------===
#
#  Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
#  SPDX-License-Identifier: BSD-3-Clause.
#  For more license information:
#    https://github.com/qualcomm/cpu-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===
#
# Usage: python test_linear_torch.py [neon|sve|sme]

import os
import torch
import utils

# On qemu, emulate a CPU without FEAT_SME_FA64, like the phones we run on.
os.environ.setdefault("QEMU_CPU", "max,sme_fa64=off")

# (rows, in_features, out_features). The odd shapes are padded to the pack
# tiles and leave a masked edge in the ZA pack of the input.
SHAPES = [(1, 64, 32), (5, 6, 2), (32, 16, 64), (33, 100, 70), (129, 77, 131),
          (128, 768, 256)]


class Linear(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super(Linear, self).__init__()
        # Small integers: the float32 result is exact.
        self.weight = torch.nn.Parameter(
            torch.randint(-8, 8, (out_features, in_features)).float())
        self.bias = torch.nn.Parameter(
            torch.randint(-8, 8, (out_features,)).float())

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight, self.bias)


def test_linear_torch(options={}):
    torch.manual_seed(0)
    all_match = True
    for rows, in_features, out_features in SHAPES:
        print(f"\n==> Testing Linear {rows}x{in_features} -> {rows}x{out_features}")
        x = torch.randint(-8, 8, (rows, in_features)).float()
        manager = utils.ModelManager(Linear(in_features, out_features), x)
        manager.create_linalg_module()
        manager.write_bytecode_to_file()
        all_match &= manager.execute_and_compare(rtol=0, atol=0, options=options)
    assert all_match


if __name__ == "__main__":
    test_linear_torch(utils.get_vector_ext_options_from_args())
