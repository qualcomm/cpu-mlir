//===- OptimizeTritonShared.h ---------------------------------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/cpu-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#ifndef TRITON_ARM64_OPTIMIZE_TRITON_SHARED_H
#define TRITON_ARM64_OPTIMIZE_TRITON_SHARED_H
#include "common.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionImplementation.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace mlir {
namespace triton {
#define GEN_PASS_DECL
#include "OptimizeTritonShared/Passes.h.inc"

std::unique_ptr<OperationPass<ModuleOp>> createTritonARM64LinalgTilingPass(
    const TritonARM64LinalgTilingOptions &options = TritonARM64LinalgTilingOptions()
);
std::unique_ptr<OperationPass<ModuleOp>> createTritonARM64LinalgVectorizationPass(
    const TritonARM64LinalgVectorizationOptions &options = TritonARM64LinalgVectorizationOptions()
);
std::unique_ptr<OperationPass<ModuleOp>> createTritonARM64VectorLoweringPass(
    const TritonARM64VectorLoweringOptions &options = TritonARM64VectorLoweringOptions()
);
std::unique_ptr<OperationPass<ModuleOp>> createTritonARM64MatmulToMmt4DPass();
std::unique_ptr<OperationPass<ModuleOp>> createTritonARM64SMEFuncOutlinePass();

// Whether `op` is a linalg.generic whose only reduction loop is the innermost
// one, as torch-mlir emits for the max and sum of a softmax. Tiling and
// vectorization treat it like linalg.reduce: scalable innermost dimension.
bool isInnermostReduction(Operation *op);

// Scalable vector size (per vscale) of the innermost dimension: two SVE
// registers' worth for reductions, which halves their loop trip count and
// horizontal reductions; one register otherwise.
inline int64_t getScalableVectorSize(Operation *op) {
  return isa<linalg::ReduceOp>(op) || isInnermostReduction(op) ? 8 : 4;
}

std::unique_ptr<OperationPass<func::FuncOp>> createTritonARM64RVOPass();

std::unique_ptr<OperationPass<func::FuncOp>> createTritonARM64PuntBufferPass();

std::unique_ptr<OperationPass<func::FuncOp>> createTritonARM64BubbleUpExtractSlicePass();

// Transposes with fewer elements than this keep the regular SVE path: below
// it the per-call cost of streaming mode outweighs the ZA tile transpose
// (measured on device: about even at 262K elements, 1.6x faster at 786K).
constexpr int64_t kSMETransposeMinElements = 1 << 19;

// Set by the mmt4d pass on the transpose of a lowered linalg.pack. The tiling
// pass applies a lower size limit to it than to other transposes: in a Triton
// kernel a pack is small and next to the matmul, which runs in streaming mode
// anyway.
constexpr llvm::StringLiteral kPackTransposeAttr = "arm64.pack_transpose";

// Packs with fewer elements than this stay scalar. Packing one f32 costs about
// 0.29 ns scalar and 0.04 ns through ZA (measured on device), so this covers a
// 28 ns streaming mode switch about twice.
constexpr int64_t kSMEPackTransposeMinElements = 256;

// Set by the tiling pass on each tile of a transpose it tiled for SME, holding
// the tile size per vscale. The vectorization pass, which only sees
// dynamically shaped tiles, vectorizes a marked tile as one ZA tile.
constexpr llvm::StringLiteral kSMETransposeTileAttr = "arm64.sme_transpose_tile";

// Set by the tiling pass on a tile whose innermost loop has extent one (e.g. the
// k0 loop of a pack with K0 = 1). The vectorization pass does not vectorize
// that loop: a scalable vector there is a masked strided read with one live lane.
constexpr llvm::StringLiteral kUnitInnermostLoopAttr = "arm64.unit_innermost_loop";

// Set by the tiling pass, next to kUnitInnermostLoopAttr, when an outer loop of
// such an op is contiguous in every operand (e.g. the n0 loop of the B pack).
// That loop got the scalable tile, and the vectorization pass puts the scalable
// vector on it. Without this attribute the marked tile is one element and is
// left to the scalar lowering.
constexpr llvm::StringLiteral kUnitInnermostVectorDimAttr =
    "arm64.unit_innermost_vector_dim";

} // namespace triton
} // namespace mlir

namespace mlir {
class ModuleOp;
} // namespace mlir

namespace mlir {
namespace triton {

ModuleOp arm64OptimizeTritonShared(ModuleOp module, arm64VectorExtension vec_ext,
    int verbose_level, int debug_mode);

void addOptimizeTritonSharedPasses(mlir::OpPassManager &pm,
    arm64VectorExtension vec_ext);

} // namespace triton
} // namespace mlir

#endif // TRITON_ARM64_OPTIMIZE_TRITON_SHARED_H
