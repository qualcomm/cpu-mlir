// RUN: arm64-mlir-opt %s -triton-arm64-tail-peel-reduction="vector-ext=sve" | FileCheck %s
// RUN: arm64-mlir-opt %s -triton-arm64-tail-peel-reduction="vector-ext=neon" | FileCheck %s --check-prefix=CHECK-NEON

// The main loop covers only full vectors: its affine.min folds to the step,
// the mask folds away, and the reduction is reassociated (-> faddv). The tail
// loop keeps the original masked, ordered form.
// CHECK-LABEL: func.func @masked_add_reduction
// CHECK:         %[[STEP:.*]] = arith.muli %vscale, %c4 : index
// CHECK:         %[[SPLIT:.*]] = arith.maxsi
// CHECK:         %[[MAIN:.*]] = scf.for %[[IV:[a-z0-9_]+]] = %c0 to %[[SPLIT]] step %[[STEP]] iter_args(%{{.*}} = %arg1) -> (vector<1xf32>) {
// CHECK-NOT:       vector.create_mask
// CHECK:           memref.subview %arg0[%[[IV]]] [%[[STEP]]] [1]
// CHECK-NOT:       vector.mask
// CHECK:           vector.transfer_read {{.*}}, %cst {in_bounds = [true]} : memref<?xf32, strided<[1], offset: ?>>, vector<[4]xf32>
// CHECK-NOT:       vector.mask
// CHECK:           vector.reduction <add>, %{{.*}}, %{{.*}} fastmath<reassoc> : vector<[4]xf32> into f32
// CHECK:         }
// CHECK:         %[[TAIL:.*]] = scf.for %{{.*}} = %[[SPLIT]] to %c127 step %[[STEP]] iter_args(%{{.*}} = %[[MAIN]]) -> (vector<1xf32>) {
// CHECK:           vector.create_mask
// CHECK:           vector.mask %{{.*}} { vector.reduction <add>, %{{[^ ]+}}, %{{[^ ]+}} : vector<[4]xf32> into f32 }
// CHECK:         }
// CHECK:         return %[[TAIL]] : vector<1xf32>
func.func @masked_add_reduction(%input: memref<?xf32>,
                                %initial: vector<1xf32>) -> vector<1xf32> {
  %c0 = arith.constant 0 : index
  %c127 = arith.constant 127 : index
  %cst = arith.constant 0.0 : f32
  %vscale = vector.vscale
  %c4 = arith.constant 4 : index
  %step = arith.muli %vscale, %c4 : index
  %result = scf.for %iv = %c0 to %c127 step %step iter_args(%acc = %initial) -> (vector<1xf32>) {
    %active = affine.min affine_map<(d0)[s0] -> (-d0 + 127, s0)>(%iv)[%step]
    %mask = vector.create_mask %active : vector<[4]xi1>
    %subview = memref.subview %input[%iv] [%active] [1] : memref<?xf32> to memref<?xf32, strided<[1], offset: ?>>
    %values = vector.transfer_read %subview[%c0], %cst, %mask {in_bounds = [true]} : memref<?xf32, strided<[1], offset: ?>>, vector<[4]xf32>
    %scalar_acc = vector.extract %acc[0] : f32 from vector<1xf32>
    %sum = vector.mask %mask {
      vector.reduction <add>, %values, %scalar_acc : vector<[4]xf32> into f32
    } : vector<[4]xi1> -> f32
    %next_acc = vector.broadcast %sum : f32 to vector<1xf32>
    scf.yield %next_acc : vector<1xf32>
  }
  return %result : vector<1xf32>
}

// Inner-dimension reductions of rank >= 2 tensors use a rank-reducing
// subview; its size operand is the affine.min, so it becomes the step.
// CHECK-LABEL: func.func @rank_reducing_subview_add_reduction
// CHECK:         %[[STEP:.*]] = arith.muli %vscale, %c4 : index
// CHECK:         scf.for %[[IV:[a-z0-9_]+]] = {{.*}} iter_args(%{{.*}} = %arg2) -> (vector<1xf32>) {
// CHECK-NOT:       vector.create_mask
// CHECK:           memref.subview %arg0[%arg1, %[[IV]]] [1, %[[STEP]]] [1, 1] : memref<32x?xf32> to memref<?xf32, strided<[1], offset: ?>>
// CHECK-NOT:       vector.mask
// CHECK:           vector.transfer_read {{.*}}, %cst {in_bounds = [true]}
// CHECK-NOT:       vector.mask
// CHECK:           vector.reduction <add>, {{.*}} fastmath<reassoc> : vector<[4]xf32> into f32
// CHECK:         }
// CHECK:         scf.for {{.*}} to %c127 step %[[STEP]] iter_args
// CHECK:           vector.mask
func.func @rank_reducing_subview_add_reduction(
    %input: memref<32x?xf32>, %row: index,
    %initial: vector<1xf32>) -> vector<1xf32> {
  %c0 = arith.constant 0 : index
  %c127 = arith.constant 127 : index
  %cst = arith.constant 0.0 : f32
  %vscale = vector.vscale
  %c4 = arith.constant 4 : index
  %step = arith.muli %vscale, %c4 : index
  %result = scf.for %iv = %c0 to %c127 step %step iter_args(%acc = %initial) -> (vector<1xf32>) {
    %active = affine.min affine_map<(d0)[s0] -> (-d0 + 127, s0)>(%iv)[%step]
    %mask = vector.create_mask %active : vector<[4]xi1>
    %subview = memref.subview %input[%row, %iv] [1, %active] [1, 1] : memref<32x?xf32> to memref<?xf32, strided<[1], offset: ?>>
    %values = vector.transfer_read %subview[%c0], %cst, %mask {in_bounds = [true]} : memref<?xf32, strided<[1], offset: ?>>, vector<[4]xf32>
    %scalar_acc = vector.extract %acc[0] : f32 from vector<1xf32>
    %sum = vector.mask %mask {
      vector.reduction <add>, %values, %scalar_acc : vector<[4]xf32> into f32
    } : vector<[4]xi1> -> f32
    %next_acc = vector.broadcast %sum : f32 to vector<1xf32>
    scf.yield %next_acc : vector<1xf32>
  }
  return %result : vector<1xf32>
}

// A read without in_bounds is still peeled; the attribute is left as-is, so
// out-of-bounds lanes keep their padding semantics.
// CHECK-LABEL: func.func @read_without_in_bounds_is_peeled
// CHECK:         scf.for %[[IV:[a-z0-9_]+]] = {{.*}} iter_args(%{{.*}} = %arg1) -> (vector<1xf32>) {
// CHECK:           vector.transfer_read %arg0[%[[IV]]], %cst : memref<?xf32>, vector<[4]xf32>
// CHECK:           vector.reduction <add>, {{.*}} fastmath<reassoc>
// CHECK:         }
// CHECK:         scf.for
// CHECK:           vector.mask
func.func @read_without_in_bounds_is_peeled(%input: memref<?xf32>,
                                            %initial: vector<1xf32>) -> vector<1xf32> {
  %c0 = arith.constant 0 : index
  %c127 = arith.constant 127 : index
  %cst = arith.constant 0.0 : f32
  %vscale = vector.vscale
  %c4 = arith.constant 4 : index
  %step = arith.muli %vscale, %c4 : index
  %result = scf.for %iv = %c0 to %c127 step %step iter_args(%acc = %initial) -> (vector<1xf32>) {
    %active = affine.min affine_map<(d0)[s0] -> (-d0 + 127, s0)>(%iv)[%step]
    %mask = vector.create_mask %active : vector<[4]xi1>
    %values = vector.transfer_read %input[%iv], %cst, %mask : memref<?xf32>, vector<[4]xf32>
    %scalar_acc = vector.extract %acc[0] : f32 from vector<1xf32>
    %sum = vector.mask %mask {
      vector.reduction <add>, %values, %scalar_acc : vector<[4]xf32> into f32
    } : vector<[4]xi1> -> f32
    %next_acc = vector.broadcast %sum : f32 to vector<1xf32>
    scf.yield %next_acc : vector<1xf32>
  }
  return %result : vector<1xf32>
}

// Dot-product shape: two reads share the tail mask. Both become unmasked.
// CHECK-LABEL: func.func @dot_product_is_peeled
// CHECK:         scf.for {{.*}} iter_args(%{{.*}} = %arg2) -> (vector<1xf32>) {
// CHECK-NOT:       vector.mask
// CHECK:           vector.transfer_read %arg0{{.*}}, %cst {in_bounds = [true]}
// CHECK:           vector.transfer_read %arg1{{.*}}, %cst {in_bounds = [true]}
// CHECK:           arith.mulf
// CHECK:           vector.reduction <add>, {{.*}} fastmath<reassoc>
// CHECK:         }
// CHECK:         scf.for
// CHECK:           vector.mask
func.func @dot_product_is_peeled(%lhs: memref<?xf32>, %rhs: memref<?xf32>,
                                 %initial: vector<1xf32>) -> vector<1xf32> {
  %c0 = arith.constant 0 : index
  %c127 = arith.constant 127 : index
  %cst = arith.constant 0.0 : f32
  %vscale = vector.vscale
  %c4 = arith.constant 4 : index
  %step = arith.muli %vscale, %c4 : index
  %result = scf.for %iv = %c0 to %c127 step %step iter_args(%acc = %initial) -> (vector<1xf32>) {
    %active = affine.min affine_map<(d0)[s0] -> (-d0 + 127, s0)>(%iv)[%step]
    %mask = vector.create_mask %active : vector<[4]xi1>
    %a = vector.transfer_read %lhs[%iv], %cst, %mask {in_bounds = [true]} : memref<?xf32>, vector<[4]xf32>
    %b = vector.transfer_read %rhs[%iv], %cst, %mask {in_bounds = [true]} : memref<?xf32>, vector<[4]xf32>
    %prod = arith.mulf %a, %b : vector<[4]xf32>
    %scalar_acc = vector.extract %acc[0] : f32 from vector<1xf32>
    %sum = vector.mask %mask {
      vector.reduction <add>, %prod, %scalar_acc : vector<[4]xf32> into f32
    } : vector<[4]xi1> -> f32
    %next_acc = vector.broadcast %sum : f32 to vector<1xf32>
    scf.yield %next_acc : vector<1xf32>
  }
  return %result : vector<1xf32>
}

// A dynamic lower bound is fine: upstream peeling computes the split point.
// CHECK-LABEL: func.func @dynamic_lower_is_peeled
// CHECK:         arith.maxsi
// CHECK:         scf.for {{.*}} = %arg1 to
// CHECK:           vector.reduction <add>, {{.*}} fastmath<reassoc>
// CHECK:         scf.for
// CHECK:           vector.mask
func.func @dynamic_lower_is_peeled(%input: memref<?xf32>, %lower: index,
                                   %initial: vector<1xf32>) -> vector<1xf32> {
  %c4 = arith.constant 4 : index
  %c127 = arith.constant 127 : index
  %cst = arith.constant 0.0 : f32
  %vscale = vector.vscale
  %step = arith.muli %vscale, %c4 : index
  %result = scf.for %iv = %lower to %c127 step %step iter_args(%acc = %initial) -> (vector<1xf32>) {
    %active = affine.min affine_map<(d0)[s0] -> (-d0 + 127, s0)>(%iv)[%step]
    %mask = vector.create_mask %active : vector<[4]xi1>
    %values = vector.transfer_read %input[%iv], %cst, %mask {in_bounds = [true]} : memref<?xf32>, vector<[4]xf32>
    %scalar_acc = vector.extract %acc[0] : f32 from vector<1xf32>
    %sum = vector.mask %mask { vector.reduction <add>, %values, %scalar_acc : vector<[4]xf32> into f32 } : vector<[4]xi1> -> f32
    %next_acc = vector.broadcast %sum : f32 to vector<1xf32>
    scf.yield %next_acc : vector<1xf32>
  }
  return %result : vector<1xf32>
}

// If the main-loop mask cannot be proven all-true (here the min uses 126, not
// the loop bound 127), the mask survives and the reduction must stay ordered.
// CHECK-LABEL: func.func @unprovable_mask_stays_ordered
// CHECK-NOT:     fastmath<reassoc>
// CHECK:         return
func.func @unprovable_mask_stays_ordered(
    %input: memref<?xf32>, %initial: vector<1xf32>) -> vector<1xf32> {
  %c0 = arith.constant 0 : index
  %c127 = arith.constant 127 : index
  %cst = arith.constant 0.0 : f32
  %vscale = vector.vscale
  %c4 = arith.constant 4 : index
  %step = arith.muli %vscale, %c4 : index
  %result = scf.for %iv = %c0 to %c127 step %step iter_args(%acc = %initial) -> (vector<1xf32>) {
    %active = affine.min affine_map<(d0)[s0] -> (-d0 + 126, s0)>(%iv)[%step]
    %mask = vector.create_mask %active : vector<[4]xi1>
    %values = vector.transfer_read %input[%iv], %cst, %mask {in_bounds = [true]} : memref<?xf32>, vector<[4]xf32>
    %scalar_acc = vector.extract %acc[0] : f32 from vector<1xf32>
    %sum = vector.mask %mask { vector.reduction <add>, %values, %scalar_acc : vector<[4]xf32> into f32 } : vector<[4]xi1> -> f32
    %next_acc = vector.broadcast %sum : f32 to vector<1xf32>
    scf.yield %next_acc : vector<1xf32>
  }
  return %result : vector<1xf32>
}

// Same for a dynamic upper bound that the min does not reference.
// CHECK-LABEL: func.func @mismatched_dynamic_upper_stays_ordered
// CHECK-NOT:     fastmath<reassoc>
// CHECK:         return
func.func @mismatched_dynamic_upper_stays_ordered(%input: memref<?xf32>, %upper: index,
                                                  %initial: vector<1xf32>) -> vector<1xf32> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %cst = arith.constant 0.0 : f32
  %vscale = vector.vscale
  %step = arith.muli %vscale, %c4 : index
  %result = scf.for %iv = %c0 to %upper step %step iter_args(%acc = %initial) -> (vector<1xf32>) {
    %active = affine.min affine_map<(d0)[s0] -> (-d0 + 127, s0)>(%iv)[%step]
    %mask = vector.create_mask %active : vector<[4]xi1>
    %values = vector.transfer_read %input[%iv], %cst, %mask {in_bounds = [true]} : memref<?xf32>, vector<[4]xf32>
    %scalar_acc = vector.extract %acc[0] : f32 from vector<1xf32>
    %sum = vector.mask %mask { vector.reduction <add>, %values, %scalar_acc : vector<[4]xf32> into f32 } : vector<[4]xi1> -> f32
    %next_acc = vector.broadcast %sum : f32 to vector<1xf32>
    scf.yield %next_acc : vector<1xf32>
  }
  return %result : vector<1xf32>
}

// Upstream peeling uses signed split arithmetic, so unsigned loops are skipped.
// CHECK-LABEL: func.func @unsigned_loop_is_not_peeled
// CHECK-NOT:     arith.maxsi
// CHECK:         scf.for unsigned {{.*}} = %c10 to %c3 step
// CHECK-NOT:     scf.for
// CHECK:         return
func.func @unsigned_loop_is_not_peeled(%input: memref<?xf32>,
                                       %initial: vector<1xf32>) -> vector<1xf32> {
  %c3 = arith.constant 3 : index
  %c4 = arith.constant 4 : index
  %c10 = arith.constant 10 : index
  %cst = arith.constant 0.0 : f32
  %vscale = vector.vscale
  %step = arith.muli %vscale, %c4 : index
  %result = scf.for unsigned %iv = %c10 to %c3 step %step iter_args(%acc = %initial) -> (vector<1xf32>) {
    %active = affine.min affine_map<(d0)[s0] -> (-d0 + 3, s0)>(%iv)[%step]
    %mask = vector.create_mask %active : vector<[4]xi1>
    %values = vector.transfer_read %input[%iv], %cst, %mask {in_bounds = [true]} : memref<?xf32>, vector<[4]xf32>
    %scalar_acc = vector.extract %acc[0] : f32 from vector<1xf32>
    %sum = vector.mask %mask {
      vector.reduction <add>, %values, %scalar_acc : vector<[4]xf32> into f32
    } : vector<[4]xi1> -> f32
    %next_acc = vector.broadcast %sum : f32 to vector<1xf32>
    scf.yield %next_acc : vector<1xf32>
  }
  return %result : vector<1xf32>
}

// A step shorter than the scalable vector can never give an all-true mask.
// CHECK-LABEL: func.func @short_step_is_not_peeled
// CHECK-NOT:     arith.maxsi
// CHECK:         scf.for {{.*}} step %c4
// CHECK-NOT:     scf.for
// CHECK:         return
func.func @short_step_is_not_peeled(%input: memref<?xf32>,
                                    %initial: vector<1xf32>) -> vector<1xf32> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c127 = arith.constant 127 : index
  %cst = arith.constant 0.0 : f32
  %result = scf.for %iv = %c0 to %c127 step %c4 iter_args(%acc = %initial) -> (vector<1xf32>) {
    %active = affine.min affine_map<(d0)[s0] -> (-d0 + 127, s0)>(%iv)[%c4]
    %mask = vector.create_mask %active : vector<[4]xi1>
    %values = vector.transfer_read %input[%iv], %cst, %mask {in_bounds = [true]} : memref<?xf32>, vector<[4]xf32>
    %scalar_acc = vector.extract %acc[0] : f32 from vector<1xf32>
    %sum = vector.mask %mask { vector.reduction <add>, %values, %scalar_acc : vector<[4]xf32> into f32 } : vector<[4]xi1> -> f32
    %next_acc = vector.broadcast %sum : f32 to vector<1xf32>
    scf.yield %next_acc : vector<1xf32>
  }
  return %result : vector<1xf32>
}

// Only add reductions are targeted.
// CHECK-LABEL: func.func @non_add_reduction_is_not_peeled
// CHECK-NOT:     arith.maxsi
// CHECK:         vector.reduction <maximumf>
func.func @non_add_reduction_is_not_peeled(%input: memref<?xf32>,
                                           %initial: vector<1xf32>) -> vector<1xf32> {
  %c0 = arith.constant 0 : index
  %c127 = arith.constant 127 : index
  %cst = arith.constant 0.0 : f32
  %vscale = vector.vscale
  %c4 = arith.constant 4 : index
  %step = arith.muli %vscale, %c4 : index
  %result = scf.for %iv = %c0 to %c127 step %step iter_args(%acc = %initial) -> (vector<1xf32>) {
    %active = affine.min affine_map<(d0)[s0] -> (-d0 + 127, s0)>(%iv)[%step]
    %mask = vector.create_mask %active : vector<[4]xi1>
    %values = vector.transfer_read %input[%iv], %cst, %mask {in_bounds = [true]} : memref<?xf32>, vector<[4]xf32>
    %scalar_acc = vector.extract %acc[0] : f32 from vector<1xf32>
    %sum = vector.mask %mask { vector.reduction <maximumf>, %values, %scalar_acc : vector<[4]xf32> into f32 } : vector<[4]xi1> -> f32
    %next_acc = vector.broadcast %sum : f32 to vector<1xf32>
    scf.yield %next_acc : vector<1xf32>
  }
  return %result : vector<1xf32>
}

// An inverted range stays empty: the split point is clamped to lb, so neither
// loop runs.
// CHECK-LABEL: func.func @inverted_signed_range
// CHECK:         %[[SPLIT:.*]] = arith.maxsi %c1, %{{.*}} : index
// CHECK:         scf.for {{.*}} = %c1 to %[[SPLIT]] step
// CHECK:         scf.for {{.*}} = %[[SPLIT]] to %c0 step
// CHECK:         return
func.func @inverted_signed_range(
    %input: memref<?xf32>, %initial: vector<1xf32>) -> vector<1xf32> {
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %cst = arith.constant 0.0 : f32
  %vscale = vector.vscale
  %step = arith.muli %vscale, %c4 : index
  %result = scf.for %iv = %c1 to %c0 step %step iter_args(%acc = %initial) -> (vector<1xf32>) {
    %active = affine.min affine_map<(d0)[s0] -> (-d0, s0)>(%iv)[%step]
    %mask = vector.create_mask %active : vector<[4]xi1>
    %values = vector.transfer_read %input[%iv], %cst, %mask {in_bounds = [true]} : memref<?xf32>, vector<[4]xf32>
    %scalar_acc = vector.extract %acc[0] : f32 from vector<1xf32>
    %sum = vector.mask %mask { vector.reduction <add>, %values, %scalar_acc : vector<[4]xf32> into f32 } : vector<[4]xi1> -> f32
    %next_acc = vector.broadcast %sum : f32 to vector<1xf32>
    scf.yield %next_acc : vector<1xf32>
  }
  return %result : vector<1xf32>
}

// NEON is left untouched.
// CHECK-NEON-LABEL: func.func @masked_add_reduction
// CHECK-NEON-NOT:   arith.maxsi
// CHECK-NEON:       scf.for {{.*}} iter_args(%{{.*}} = %arg1) -> (vector<1xf32>) {
// CHECK-NEON:         vector.mask {{.*}} { vector.reduction <add>, {{.*}}, {{.*}} : vector<[4]xf32> into f32 }
// CHECK-NEON:       }
// CHECK-NEON-NOT:   scf.for
// CHECK-NEON:       return
