//===- ARM64Vectorization.cpp - Implementation of Vectorization Pass  -----===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/cpu-mlir/LICENSE.txt
//
// This file implements lowering of inner loop to vector form so that vector
// to llvm pass can convert to vectorized llvm-ir.
//===----------------------------------------------------------------------===//

#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/Passes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/Support/Debug.h"

#include "OptimizeTritonShared/OptimizeTritonShared.h"

#define DEBUG_TYPE "triton-arm64-linalg-vectorize"

#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define DBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
using namespace triton;

#define GEN_PASS_DEF_TRITONARM64LINALGVECTORIZATION
#include "OptimizeTritonShared/Passes.h.inc"

namespace {

static LogicalResult vectorizeLinalgOp(linalg::LinalgOp op, arm64VectorExtension vectorExt) {
  auto fnName = op->getAttrOfType<StringAttr>("library_call");
  if (fnName) {
    DBG("-> skipping vectorization. Op will be replaced with a library call.");
    return failure();
  }
  IRRewriter rewriter(op.getContext());

  // A reduction tile with leading unit dims (torch-mlir's softmax max and sum,
  // e.g. tensor<1x1x?xf32> -> tensor<1x1xf32>) is first rewritten without
  // them. Vectorized as is, it becomes a masked vector.multi_reduction on
  // vector<1x1x[4]xf32>, whose flattening drops the scalable flag from the mask
  // (upstream FlattenMultiReduction). The 1-D form vectorizes like
  // linalg.reduce and needs no flattening.
  if (vectorExt != NEON && isInnermostReduction(op) &&
      op.hasPureTensorSemantics()) {
    rewriter.setInsertionPoint(op);
    // Rank-reducing slices, not reshapes: a collapse_shape of the strided tile
    // bufferizes to a memref with an unknown stride, which is then read one
    // element at a time.
    linalg::ControlDropUnitDims options;
    options.rankReductionStrategy =
        linalg::ControlDropUnitDims::RankReductionStrategy::ExtractInsertSlice;
    FailureOr<linalg::DropUnitDimsResult> dropped = linalg::dropUnitDims(
        rewriter, cast<linalg::GenericOp>(op), options);
    if (succeeded(dropped)) {
      rewriter.replaceOp(op, dropped->replacements);
      op = cast<linalg::LinalgOp>(dropped->resultOp.getOperation());
    }
  }

  auto numLoops = op.getNumLoops();
  if (numLoops < 1) {
    return failure();
  }
  DBG("numLoops: " << numLoops << '\n');

  auto innerLoopDim = op.getStaticLoopRanges()[numLoops - 1];
  DBG("innerLoopDim: " << innerLoopDim << '\n');

  // Set by the tiling pass on a tile whose innermost loop has extent one. That
  // loop is static, so useScalableVector is already false for such a tile.
  bool innermostUnit = op->hasAttr(kUnitInnermostLoopAttr);
  bool useScalableVector = ShapedType::isDynamic(innerLoopDim) &&
      (vectorExt != NEON) &&
      (linalg::isElementwise(op) || isa<linalg::ReduceOp>(op) ||
       isInnermostReduction(op) ||
       isa<linalg::MatvecOp>(op) || isa<linalg::MatmulOp>(op));

  // masked.load/store of i1 vectors is not legal on aarch64; skip
  // vectorization and let the op lower to scalar loops instead.
  auto hasI1Tensor = [](ValueRange vals) {
    return llvm::any_of(vals, [](Value v) {
      auto t = dyn_cast<RankedTensorType>(v.getType());
      return t && t.getElementType().isInteger(1);
    });
  };
  if (hasI1Tensor(op->getResults()) || hasI1Tensor(op->getOperands())) {
    DBG("-> skipping vectorization. i1 tensors cannot use masked.load/store "
        "on aarch64.");
    return failure();
  }

  if (useScalableVector) {
    // Scalable vector.gather is not selectable by the AArch64 backend
    // (masked_gather with signed nxv4i64 byte offsets has no SVE instruction).
    // If the body contains tensor.extract, vectorization would create a
    // scalable vector.gather; skip so createConvertLinalgToLoopsPass can lower
    // it to scalar loops instead.
    bool hasTensorExtract = false;
    op.getBlock()->walk([&hasTensorExtract](tensor::ExtractOp) {
      hasTensorExtract = true;
      return WalkResult::interrupt();
    });
    if (hasTensorExtract) {
      DBG("-> skipping scalable vectorization. tensor.extract would produce "
          "an unselectable scalable vector.gather on AArch64.");
      return failure();
    }
  }

  auto innermostDim = numLoops - 1;
  SmallVector<int64_t> vecSizes(numLoops, 1);
  SmallVector<bool> scalableDims(numLoops, false);
  bool assumeDynamicDimsMatchVecSizes = false;
  // Set by the tiling pass on each tile of a transpose it tiled for SME.
  auto smeTileSize = op->getAttrOfType<IntegerAttr>(kSMETransposeTileAttr);
  if (isa<linalg::Conv1DNcwFcwOp>(op)) {
    // The preceding Conv2D schedule decomposes one output/filter-height tile
    // to NCW/FCW. Vectorize F and OW as a 4x4 outer product while retaining
    // C and KW as scalar reduction tiles.
    if (numLoops != 5)
      return failure();
    vecSizes = {1, 4, 4, 1, 1};
  } else if (vectorExt == SME && smeTileSize) {
    // One [s]x[s] ZA tile per transpose; ArmSME lowers the transposing read
    // through ZA (rows in as vertical slices, out as horizontal slices).
    vecSizes[numLoops - 2] = vecSizes[numLoops - 1] = smeTileSize.getInt();
    scalableDims[numLoops - 2] = scalableDims[numLoops - 1] = true;
  } else if (isa<linalg::MatmulOp>(op) && vectorExt == SME) {
    scalableDims = {true, true, false};
    vecSizes = {8, 8, 2};
  } else if (isa<linalg::Mmt4DOp>(op) && vectorExt != NEON) {
    // The tiling pass tiles the mmt4d to {1, 1, 1, M0, N0, 1} with M0 = [8]
    // for SME (rows of a ZA tile) and M0 = 8 for SVE (8 accumulator rows of
    // [8] lanes each, i.e. 16 Z registers at 128 bits), N0 = [8] for both.
    // Without an SVE case here the default left the SVE mmt4d unvectorized.
    scalableDims = {false, false, false, vectorExt == SME, true, false};
    vecSizes = {1, 1, 1, 8, 8, 1};
    // linalg.mmt4d is used in conjunction with linalg.pack which has padding
    // semantics, so we can assume the dims will match vec sizes.
    assumeDynamicDimsMatchVecSizes = true;
  } else if (innermostUnit) {
    // The tiling pass put the scalable tile on a loop which is contiguous in
    // every operand (kUnitInnermostVectorDimAttr), e.g. the n0 loop of the B
    // pack: vectorize that loop with a scalable vector. Without the attribute
    // every loop of the tile has extent one and it is left to the scalar
    // lowering. A fixed-size vector is not used here: in a streaming function
    // it would lower to NEON, which is illegal there without FEAT_SME_FA64.
    auto vecDimAttr = op->getAttrOfType<IntegerAttr>(kUnitInnermostVectorDimAttr);
    if (!vecDimAttr || vectorExt == NEON) {
      DBG("-> skipping vectorization: innermost loop has extent one.");
      return failure();
    }
    unsigned vecDim = vecDimAttr.getInt();
    if (vecDim >= numLoops)
      return failure();
    vecSizes[vecDim] = getScalableVectorSize(op);
    scalableDims[vecDim] = true;
    DBG("Unit innermost loop; vectorizing loop " << vecDim << '\n');
  } else {
    vecSizes[innermostDim] =
        useScalableVector ? getScalableVectorSize(op) : innerLoopDim;
    scalableDims[innermostDim] = useScalableVector ? true : false;
    DBG("Vector size: " << vecSizes[innermostDim] << '\n');
    DBG("Scalable: " << scalableDims[innermostDim] << '\n');
  }

  auto vectorResults =
      linalg::vectorize(rewriter, op, vecSizes, scalableDims,
                        /*vectorizeNDExtract*/false,
                        /*flatten1DDepthwiseConv*/false,
                        assumeDynamicDimsMatchVecSizes);
  if (failed(vectorResults))
    return failure();
  rewriter.replaceOp(op, vectorResults->replacements);
  return success();
}

struct TritonARM64LinalgVectorizationPass
    : public ::impl::TritonARM64LinalgVectorizationBase<TritonARM64LinalgVectorizationPass> {
public:
  explicit TritonARM64LinalgVectorizationPass(const TritonARM64LinalgVectorizationOptions &options)
      : TritonARM64LinalgVectorizationBase(options) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                linalg::LinalgDialect, affine::AffineDialect, scf::SCFDialect,
                tensor::TensorDialect, bufferization::BufferizationDialect,
                vector::VectorDialect>();
  }

  void runOnOperation() override {
    auto moduleOp = getOperation();
    MLIRContext *context = moduleOp.getContext();
    moduleOp.walk([&](linalg::LinalgOp op) {
      DBG("vectorization candidate: " << op << "\n");
      if (succeeded(vectorizeLinalgOp(op, vectorExt)))
        DBG(" -> vectorization succeeded.\n");
      else
        DBG(" -> vectorization failed.\n");
      return WalkResult::advance();
    });
   DBG("Module after vectorizing:\n" << moduleOp << "\n");
  }
};
} // namespace
std::unique_ptr<OperationPass<ModuleOp>>
triton::createTritonARM64LinalgVectorizationPass(const TritonARM64LinalgVectorizationOptions &options) {
  return std::make_unique<TritonARM64LinalgVectorizationPass>(options);
}
