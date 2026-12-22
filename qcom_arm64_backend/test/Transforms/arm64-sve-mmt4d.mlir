// RUN: arm64-mlir-opt %s -triton-arm64-linalg-tiling="vector-ext=sve" -triton-arm64-linalg-vectorization="vector-ext=sve" | FileCheck %s
// RUN: arm64-mlir-opt %s -triton-arm64-linalg-tiling="vector-ext=neon" -triton-arm64-linalg-vectorization="vector-ext=neon" | FileCheck %s --check-prefix=CHECK-NEON

// With SVE the mmt4d is tiled to one k step of an 8 x [8] block and that block
// is vectorized, so the k loop multiplies into an 8 x [8] accumulator instead
// of being left to scalar loops.

// CHECK-LABEL: func.func @sve_mmt4d
// CHECK:         scf.for {{.+}} step %c8_vscale
// CHECK:           scf.for {{.+}} to %c16 step %{{.+}} iter_args
// CHECK:             vector.transfer_read {{.+}} : tensor<1x1x8x1xf32>, vector<1x1x1x8x[8]x1xf32>
// CHECK:             vector.transfer_read {{.+}} : tensor<1x1x?x1xf32>, vector<1x1x1x8x[8]x1xf32>
// CHECK:             vector.transfer_read {{.+}} : tensor<1x1x8x?xf32>, vector<1x1x8x[8]xf32>
// CHECK:             arith.mulf {{.+}} : vector<1x1x1x8x[8]x1xf32>
// CHECK:             vector.multi_reduction <add>, {{.+}} [2, 5] : vector<1x1x1x8x[8]x1xf32> to vector<1x1x8x[8]xf32>
// CHECK:             vector.transfer_write {{.+}} : vector<1x1x8x[8]xf32>, tensor<1x1x8x?xf32>
// CHECK-NOT:     linalg.mmt4d

// NEON keeps its current schedule.
// CHECK-NEON-LABEL: func.func @sve_mmt4d
// CHECK-NEON:         linalg.mmt4d

func.func @sve_mmt4d(%a: tensor<4x16x32x1xf32>, %b: tensor<3x16x32x1xf32>, %c: tensor<4x3x32x32xf32>) -> tensor<4x3x32x32xf32> {
  %0 = linalg.mmt4d ins(%a, %b : tensor<4x16x32x1xf32>, tensor<3x16x32x1xf32>) outs(%c : tensor<4x3x32x32xf32>) -> tensor<4x3x32x32xf32>
  return %0 : tensor<4x3x32x32xf32>
}
