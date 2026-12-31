# ===- test_conv1d_fp16_torch.py ----------------------------------------------===
#
#  Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
#  SPDX-License-Identifier: BSD-3-Clause.
#  For more license information:
#    https://github.com/qualcomm/cpu-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===
#
#
# Usage: python test_conv1d_fp16_torch.py [neon|sve|sme]

import os
import torch
import utils

# On qemu, emulate a CPU without FEAT_SME_FA64, like the phones we run on.
os.environ.setdefault("QEMU_CPU", "max,sme_fa64=off")


class Conv1D(torch.nn.Module):
    """The linear layer of the Hugging Face GPT-2, with fp16 weights.

    The f16 -> f32 extension of the weights is read once per row: with one or
    two rows it is fused into the matmul, with more it gets a temporary.
    """

    def __init__(self, in_features, out_features):
        super(Conv1D, self).__init__()
        # Small integers: the fp16 result is exact.
        self.weight = torch.nn.Parameter(
            torch.randint(-3, 4, (in_features, out_features)).half())
        self.bias = torch.nn.Parameter(
            torch.randint(-3, 4, (out_features,)).half())

    def forward(self, x):
        size_out = x.size()[:-1] + (self.weight.size(1),)
        x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        return x.view(size_out)


def test_conv1d_fp16_torch(options={}):
    torch.manual_seed(0)
    all_match = True
    for rows in (1, 2, 7):
        print(f"\n==> Testing Conv1D with {rows} rows")
        x = torch.randint(-3, 4, (1, rows, 65)).half()
        manager = utils.ModelManager(Conv1D(65, 130), x)
        manager.create_linalg_module()
        manager.write_bytecode_to_file()
        all_match &= manager.execute_and_compare(rtol=0, atol=0, options=options)
    assert all_match


if __name__ == "__main__":
    test_conv1d_fp16_torch(utils.get_vector_ext_options_from_args())
