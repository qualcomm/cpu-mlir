//===- ARM64TailPeelReductionPass.cpp - Tail-peel vector reductions -------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
//===----------------------------------------------------------------------===//
//
// Splits a masked scalable-vector float sum loop into a full-vector main loop
// and a masked tail loop, so the main loop's reduction can lower to SVE faddv.
//
//   1. scf::peelForLoopAndSimplifyBounds splits the loop at
//      ub - (ub - lb) mod step and rewrites the main loop's
//      affine.min(ub - iv, step) to step. The split point is then clamped
//      to lb (see clampSplitBound) so empty loops stay empty.
//   2. Canonicalization folds the resulting create_mask(vscale * N) to an
//      all-true mask, which then folds away from vector.mask and
//      vector.transfer_read (in_bounds is left untouched).
//   3. Main-loop reductions that came out unmasked get `reassoc`, which is what
//      lets LLVM select faddv instead of the ordered fadda.
//
// Peeling preserves semantics for any scf.for, so the matcher below is only a
// profitability filter. If a fold does not fire, the result is a peeled loop
// that is still masked and ordered: slower, never wrong.
//
// NOTE: step 3 deliberately changes floating-point association for the main
// loop. This is the point of the pass; it is not gated on a fastmath option.
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "OptimizeTritonShared/OptimizeTritonShared.h"

using namespace mlir;
using namespace triton;

#define GEN_PASS_DEF_TRITONARM64TAILPEELREDUCTION
#include "OptimizeTritonShared/Passes.h.inc"

namespace {

// Marks main-loop reductions that were already unmasked before this pass ran,
// so they are not reassociated. (A tag on the masked targets themselves does
// not survive the vector.mask fold; these untouched ops keep theirs.)
constexpr StringLiteral kPreexistingAttr = "arm64.tail_peel_preexisting";

// A scalable, floating-point add reduction directly in `loop` (not in a
// nested loop).
static bool isScalableFloatSum(scf::ForOp loop, vector::ReductionOp reduction) {
  VectorType type = reduction.getSourceVectorType();
  return reduction.getKind() == vector::CombiningKind::ADD &&
         type.isScalable() && isa<FloatType>(type.getElementType()) &&
         reduction->getParentOfType<scf::ForOp>() == loop;
}

// A scalable float sum in `loop` masked by a create_mask fed by an affine.min
// in the same loop (the vectorizer's tail mask).
static bool isTailMaskedSum(scf::ForOp loop, vector::ReductionOp reduction) {
  if (!isScalableFloatSum(loop, reduction))
    return false;

  auto mask = dyn_cast<vector::MaskOp>(reduction->getParentOp());
  if (!mask)
    return false;
  auto createMask = mask.getMask().getDefiningOp<vector::CreateMaskOp>();
  return createMask &&
         llvm::any_of(createMask.getOperands(), [&](Value operand) {
           auto min = operand.getDefiningOp<affine::AffineMinOp>();
           return min && min->getParentOp() == loop;
         });
}

static SmallVector<vector::ReductionOp> findTailMaskedSums(scf::ForOp loop) {
  SmallVector<vector::ReductionOp> sums;
  loop.getBody()->walk([&](vector::ReductionOp reduction) {
    if (isTailMaskedSum(loop, reduction))
      sums.push_back(reduction);
  });
  return sums;
}

// Peeling only removes the mask if a main-loop step covers every lane, i.e.
// step == vscale * M with M >= the vector's base lane count. Otherwise the
// main-loop mask is still partial and peeling would be wasted work.
static bool stepCoversVector(scf::ForOp loop,
                             ArrayRef<vector::ReductionOp> sums) {
  std::optional<int64_t> multiplier =
      vector::getConstantVscaleMultiplier(loop.getStep());
  return multiplier &&
         llvm::all_of(sums, [&](vector::ReductionOp reduction) {
           VectorType type = reduction.getSourceVectorType();
           return type.getRank() == 1 && *multiplier >= type.getDimSize(0);
         });
}

// Older upstream peeling computes the split point as ub - (ub - lb) mod step
// without clamping. Affine mod is non-negative, so for an empty loop
// (lb >= ub) the split lands below lb and the tail loop runs an iteration the
// original never did. Clamp it to lb; for a non-empty loop this is a no-op
// because (ub - lb) mod step <= ub - lb. Newer upstream already emits this
// clamp as an affine.max, in which case the extra maxsi is redundant.
static void clampSplitBound(IRRewriter &rewriter, scf::ForOp mainLoop,
                            scf::ForOp tailLoop) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(mainLoop);
  Value split = arith::MaxSIOp::create(rewriter, mainLoop.getLoc(),
                                       mainLoop.getLowerBound(),
                                       mainLoop.getUpperBound());
  rewriter.modifyOpInPlace(
      mainLoop, [&] { mainLoop.getUpperBoundMutable().assign(split); });
  rewriter.modifyOpInPlace(
      tailLoop, [&] { tailLoop.getLowerBoundMutable().assign(split); });
}

static void addReassoc(vector::ReductionOp reduction) {
  reduction.setFastmath(reduction.getFastmath() |
                        arith::FastMathFlags::reassoc);
}

struct TritonARM64TailPeelReductionPass
    : public ::impl::TritonARM64TailPeelReductionBase<
          TritonARM64TailPeelReductionPass> {
  explicit TritonARM64TailPeelReductionPass(
      const TritonARM64TailPeelReductionOptions &options)
      : TritonARM64TailPeelReductionBase(options) {}

  void runOnOperation() override {
    if (vectorExt == NEON)
      return;
    MLIRContext *context = &getContext();

    SmallVector<scf::ForOp> candidates;
    getOperation()->walk<WalkOrder::PostOrder>([&](scf::ForOp loop) {
      // Upstream's split point is signed affine arithmetic; its own peeling
      // pattern refuses unsigned loops, so do the same.
      if (loop.getUnsignedCmp())
        return;
      SmallVector<vector::ReductionOp> sums = findTailMaskedSums(loop);
      if (!sums.empty() && stepCoversVector(loop, sums))
        candidates.push_back(loop);
    });

    // Peel. The original loop becomes the main loop.
    IRRewriter rewriter(context);
    SmallVector<scf::ForOp> mainLoops;
    for (scf::ForOp loop : candidates) {
      scf::ForOp tail;
      if (failed(scf::peelForLoopAndSimplifyBounds(rewriter, loop, tail)))
        continue;
      clampSplitBound(rewriter, loop, tail);
      loop.getBody()->walk([&](vector::ReductionOp reduction) {
        if (!isa<vector::MaskOp>(reduction->getParentOp()))
          reduction->setAttr(kPreexistingAttr, UnitAttr::get(context));
      });
      mainLoops.push_back(loop);
    }

    // Fold the now all-true masks out of the main loops. transfer_read,
    // vector.mask and affine.apply all-true/identity cases are folders, which
    // the greedy driver always applies; create_mask(vscale * N) -> all-true is
    // a canonicalization pattern.
    RewritePatternSet patterns(context);
    vector::CreateMaskOp::getCanonicalizationPatterns(patterns, context);
    vector::MaskOp::getCanonicalizationPatterns(patterns, context);
    affine::AffineApplyOp::getCanonicalizationPatterns(patterns, context);
    affine::AffineMinOp::getCanonicalizationPatterns(patterns, context);
    // scf.for is not IsolatedFromAbove, so the Region overload of the greedy
    // driver cannot be scoped to it. Instead, seed the op-list driver with
    // every op in the main-loop bodies and restrict it to those (and any ops
    // it creates), leaving the rest of the module untouched.
    SmallVector<Operation *> mainLoopOps;
    for (scf::ForOp loop : mainLoops)
      loop.getBody()->walk([&](Operation *op) { mainLoopOps.push_back(op); });
    (void)applyOpPatternsGreedily(
        mainLoopOps, FrozenRewritePatternSet(std::move(patterns)),
        GreedyRewriteConfig().setStrictness(
            GreedyRewriteStrictness::ExistingAndNewOps));

    // Reassociate only the reductions whose mask actually went away. One that
    // is still masked, or was unmasked before peeling, keeps its ordering.
    for (scf::ForOp loop : mainLoops) {
      loop.getBody()->walk([&](vector::ReductionOp reduction) {
        if (reduction->removeAttr(kPreexistingAttr))
          return;
        if (isScalableFloatSum(loop, reduction) &&
            !isa<vector::MaskOp>(reduction->getParentOp()))
          addReassoc(reduction);
      });
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
triton::createTritonARM64TailPeelReductionPass(
    const TritonARM64TailPeelReductionOptions &options) {
  return std::make_unique<TritonARM64TailPeelReductionPass>(options);
}
