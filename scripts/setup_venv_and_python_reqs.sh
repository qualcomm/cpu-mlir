# ===- setup_venv_and_python_reqs.sh ----------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/cpu-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

#!/bin/bash -x
# Fail fast: a failed pip install (e.g. torch) must fail the CI step instead of
# being masked by the exit status of the last command.
set -euo pipefail

SCRIPT_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
ROOT_DIR="$SCRIPT_DIR/.."

python3 -m venv .venv --prompt triton
source .venv/bin/activate

pip install --upgrade pip
pip install -r $ROOT_DIR/triton/python/requirements.txt
pip install pytest numpy
# Install PyTorch CPU packages from the PyTorch index only (avoids dependency confusion)
pip install --pre \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.8.0+cpu \
    torchvision==0.23.0+cpu \
    torchao==0.10.0+cpu

# torchtune and its dependencies (datasets, tiktoken, ...) are not on the PyTorch
# index, so install them from PyPI; the torch packages above already satisfy its pins
pip install torchtune==0.6.0

# Install torch-mlir from GitHub releases (find-links, not an index)
pip install --pre \
    -f https://github.com/llvm/torch-mlir-release/releases/expanded_assets/dev-wheels \
    torch-mlir

# Install remaining packages from PyPI
pip install transformers==4.52.4
