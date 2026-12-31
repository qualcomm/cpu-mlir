// RUN: arm64-mlir-opt %s --vector-ext=sve -optimize-triton-shared | FileCheck %s --check-prefix=SVE
// RUN: arm64-mlir-opt %s --vector-ext=neon -optimize-triton-shared | FileCheck %s --check-prefix=NEON

// With SVE the column loop steps by 4 * vscale, so coalescing would need a udiv
// per iteration and the nest is kept. With NEON the trip count is constant and
// the loops are still coalesced.

// SVE-LABEL: func.func @row_scale
// SVE:         scf.for %{{.+}} = %c0 to %c128 step %c1
// SVE:           scf.for %{{.+}} = %c0 to %c768 step %c4_vscale
// SVE-NOT:     affine.delinearize_index
// SVE-NOT:     arith.divui

// NEON-LABEL: func.func @row_scale
// NEON:         scf.for %[[IV:.+]] = %c0 to %c12288 step %c1
// NEON-NEXT:      affine.delinearize_index %[[IV]] into (128, 96)

#map = affine_map<(d0, d1) -> (d0, d1)>
#bcast = affine_map<(d0, d1) -> (d0, 0)>
func.func @row_scale(%x: tensor<128x768xf32>, %s: tensor<128x1xf32>) -> tensor<128x768xf32> {
  %e = tensor.empty() : tensor<128x768xf32>
  %0 = linalg.generic {indexing_maps = [#map, #bcast, #map], iterator_types = ["parallel", "parallel"]}
      ins(%x, %s : tensor<128x768xf32>, tensor<128x1xf32>) outs(%e : tensor<128x768xf32>) {
  ^bb0(%a: f32, %b: f32, %o: f32):
    %m = arith.mulf %a, %b : f32
    linalg.yield %m : f32
  } -> tensor<128x768xf32>
  return %0 : tensor<128x768xf32>
}
