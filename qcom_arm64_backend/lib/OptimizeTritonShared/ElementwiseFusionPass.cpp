//===- ElementwiseFusionPass.cpp - Elementwise fusion with a cost model --===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/cpu-mlir/LICENSE.txt
//
// Upstream linalg-fuse-elementwise-ops, except for a producer that computes
// something and is read through a map that drops loops of the consumer (a
// broadcast, or an operand of a contraction). Fusing it computes each element
// once per iteration of the dropped loops, e.g. the per-row rsqrt of a norm
// once per element. Not fusing it writes the elements to a temporary and reads
// them back. The cheaper of the two is chosen, see fusionIsCheaper.
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"

#include "OptimizeTritonShared/OptimizeTritonShared.h"

#define DEBUG_TYPE "triton-arm64-elementwise-fusion"

#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define DBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
using namespace mlir::triton;

#define GEN_PASS_DEF_TRITONARM64ELEMENTWISEFUSION
#include "OptimizeTritonShared/Passes.h.inc"

namespace {

// Costs for four f32 values (one 128-bit vector), in units of 0.026 ns: the
// measured throughput on our device. An add takes 0.052 ns, a div 0.21 ns.
// Only the ratios matter.
constexpr int64_t kAddCost = 2;
constexpr int64_t kCastCost = 3;
constexpr int64_t kDivCost = 8;
constexpr int64_t kSqrtCost = 16;
// exp, log, tanh, ...: a polynomial or a libm call. Not measured, but more than
// any temporary.
constexpr int64_t kMathCost = 64;

// Writing four f32 values to a temporary and reading them back, for a
// temporary that fits the L2 cache, the last-level cache, or neither.
constexpr int64_t kTempCostL2 = 8;
constexpr int64_t kTempCostLLC = 11;
constexpr int64_t kTempCostDRAM = 27;
// The read alone. In the L2 cache a load costs the same for f16 and f32, beyond
// it the bytes count, and the cost is for 16 bytes.
constexpr int64_t kReadCostL2 = 3;
constexpr int64_t kReadCostLLC = 5;
constexpr int64_t kReadCostDRAM = 9;
// A read down a column loads one value at a time instead of four.
constexpr int64_t kStridedReadFactor = 4;
constexpr int64_t kTempBytesL2 = 128 << 10;
constexpr int64_t kTempBytesLLC = 16 << 20;

// The cost of one evaluation of the body of `op`, or std::nullopt if it must
// not be repeated (it reads memory, or has an op with a region).
static std::optional<int64_t> getBodyCost(linalg::LinalgOp op) {
  int64_t cost = 0;
  for (Operation &bodyOp : op.getBlock()->without_terminator()) {
    if (bodyOp.getNumRegions() != 0 || !isPure(&bodyOp) ||
        isa<tensor::TensorDialect>(bodyOp.getDialect()))
      return std::nullopt;
    if (isa<arith::ConstantOp, linalg::IndexOp>(bodyOp))
      continue;
    int64_t opCost =
        llvm::TypeSwitch<Operation *, int64_t>(&bodyOp)
            .Case<arith::DivFOp, arith::DivSIOp, arith::DivUIOp, arith::RemFOp,
                  arith::RemSIOp, arith::RemUIOp>(
                [](auto) { return kDivCost; })
            .Case<math::SqrtOp>([](auto) { return kSqrtCost; })
            .Case<math::RsqrtOp>([](auto) { return kSqrtCost + kDivCost; })
            .Case<math::AbsFOp, math::AbsIOp, math::FmaOp, math::CopySignOp>(
                [](auto) { return kAddCost; })
            .Case<CastOpInterface>([](auto) { return kCastCost; })
            .Default([](Operation *o) {
              return isa<math::MathDialect>(o->getDialect()) ? kMathCost
                                                             : kAddCost;
            });
    // Half as many f64 values fit a vector. Narrow types count like f32, they
    // are usually extended to it.
    for (Type type : llvm::concat<const Type>(bodyOp.getOperandTypes(),
                                              bodyOp.getResultTypes()))
      if (type.isIntOrFloat() && type.getIntOrFloatBitWidth() == 64) {
        opCost *= 2;
        break;
      }
    cost += opCost;
  }
  return cost;
}

// Whether fusing the producer of `fusedOperand` into its consumer is cheaper
// than a temporary for its result. With `copies` the iterations of the dropped
// loops, for each element of the producer:
//
//   fused:     copies x (read of the inputs + body)
//   not fused: read of the inputs + body + write + copies x read of the temporary
//
// so fusing is cheaper if
//
//   (copies - 1) x (body + read of the inputs - read of the temporary)
//     < write + read of the temporary
//
// e.g. RMSNorm's rsqrt(x), 128x1, read by a 128x768 generic through
// (d0, d1) -> (d0, 0): both reads cost the same, so 767 extra rsqrt per row
// against one store and load. The f16 -> f32 cast of a 768x3072 weight is the
// opposite: the temporary has twice the bytes of the f16 input and is read again
// for every row, so it never pays off.
static bool fusionIsCheaper(OpOperand *fusedOperand) {
  auto consumer = dyn_cast<linalg::LinalgOp>(fusedOperand->getOwner());
  auto producer = fusedOperand->get().getDefiningOp<linalg::LinalgOp>();
  if (!consumer || !producer)
    return true;
  AffineMap map = consumer.getMatchingIndexingMap(fusedOperand);
  // Nothing is repeated, or repeating it is free (broadcasts, fills).
  if (map.isPermutation() ||
      producer.getBlock()->without_terminator().empty())
    return true;

  llvm::SmallBitVector dropped(map.getNumDims(), true);
  for (AffineExpr expr : map.getResults()) {
    if (auto dim = dyn_cast<AffineDimExpr>(expr))
      dropped.reset(dim.getPosition());
    else if (!isa<AffineConstantExpr>(expr))
      return false;
  }
  SmallVector<int64_t> ranges = consumer.getStaticLoopRanges();
  int64_t copies = 1;
  for (unsigned dim : dropped.set_bits()) {
    // An unknown trip count is assumed to be large.
    if (ShapedType::isDynamic(ranges[dim]) ||
        llvm::MulOverflow(copies, ranges[dim], copies))
      return false;
  }
  if (copies <= 1)
    return true;

  std::optional<int64_t> bodyCost = getBodyCost(producer);
  if (!bodyCost)
    return false;

  auto type = cast<ShapedType>(fusedOperand->get().getType());
  if (!type.getElementType().isIntOrFloat())
    return false;
  int64_t bits = std::max(8u, type.getElementTypeBitWidth());
  int64_t tempCost = kTempCostL2;
  int64_t readCost = kReadCostL2;
  bool inL2 = true;
  // A dynamic size is assumed to fit the L2 cache: fusing needs a gain that is
  // certain.
  if (type.hasStaticShape()) {
    int64_t bytes = type.getNumElements() * (bits / 8);
    inL2 = bytes <= kTempBytesL2;
    if (bytes > kTempBytesLLC) {
      tempCost = kTempCostDRAM;
      readCost = kReadCostDRAM;
    } else if (!inL2) {
      tempCost = kTempCostLLC;
      readCost = kReadCostLLC;
    }
  }

  // The innermost loop walks a dimension of the producer that is not the last.
  AffineExpr innermost =
      getAffineDimExpr(map.getNumDims() - 1, map.getContext());
  bool strided = llvm::is_contained(map.getResults().drop_back(), innermost);
  // All costs from here on are for four values, times 32 to stay in integers.
  auto getReadCost = [&](int64_t elementBits) {
    return readCost * (inL2 ? 32 : elementBits) *
           (strided ? kStridedReadFactor : 1);
  };
  int64_t costPerCopy = *bodyCost * 32 - getReadCost(bits);
  for (OpOperand *input : producer.getDpsInputOperands()) {
    auto inputType = dyn_cast<ShapedType>(input->get().getType());
    // Scalars stay in a register.
    if (!inputType || inputType.getRank() == 0)
      continue;
    if (!inputType.getElementType().isIntOrFloat())
      return false;
    costPerCopy += getReadCost(inputType.getElementTypeBitWidth());
  }
  if (costPerCopy <= 0)
    return true;
  // Divide first so that `copies` cannot overflow.
  return copies - 1 < llvm::divideCeil(tempCost * bits, costPerCopy);
}

struct TritonARM64ElementwiseFusionPass
    : public ::impl::TritonARM64ElementwiseFusionBase<
          TritonARM64ElementwiseFusionPass> {
  void runOnOperation() override {
    Operation *op = getOperation();
    MLIRContext *context = op->getContext();
    RewritePatternSet patterns(context);

    // Same control as upstream, used for the reshape and constant folds.
    linalg::ControlFusionFn defaultControlFn = [](OpOperand *fusedOperand) {
      Operation *producer = fusedOperand->get().getDefiningOp();
      return producer && producer->hasOneUse();
    };
    linalg::ControlFusionFn elementwiseControlFn =
        [&](OpOperand *fusedOperand) {
          if (!defaultControlFn(fusedOperand))
            return false;
          if (!fusionIsCheaper(fusedOperand)) {
            DBG("not fusing, a temporary is cheaper than recomputing: "
                << *fusedOperand->getOwner());
            return false;
          }
          return true;
        };

    // Everything below mirrors upstream LinalgElementwiseOpFusionPass.
    linalg::populateElementwiseOpsFusionPatterns(patterns,
                                                 elementwiseControlFn);
    linalg::populateFoldReshapeOpsByExpansionPatterns(patterns,
                                                      defaultControlFn);
    tensor::populateBubbleUpExpandShapePatterns(patterns);

    affine::AffineApplyOp::getCanonicalizationPatterns(patterns, context);
    linalg::GenericOp::getCanonicalizationPatterns(patterns, context);
    tensor::ExpandShapeOp::getCanonicalizationPatterns(patterns, context);
    tensor::CollapseShapeOp::getCanonicalizationPatterns(patterns, context);
    context->getLoadedDialect<linalg::LinalgDialect>()
        ->getCanonicalizationPatterns(patterns);

    linalg::populateConstantFoldLinalgOperations(patterns, defaultControlFn);

    (void)applyPatternsGreedily(op, std::move(patterns),
                                GreedyRewriteConfig().setUseTopDownTraversal());
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
triton::createTritonARM64ElementwiseFusionPass() {
  return std::make_unique<TritonARM64ElementwiseFusionPass>();
}
