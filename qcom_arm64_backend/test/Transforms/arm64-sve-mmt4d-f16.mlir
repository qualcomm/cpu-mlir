// RUN: arm64-mlir-opt %s -triton-arm64-linalg-tiling="vector-ext=sve" -triton-arm64-linalg-vectorization="vector-ext=sve" -triton-arm64-vector-lowering="vector-ext=sve" | FileCheck %s

// f16 inputs with an f32 accumulator (torch Linear in fp16). The vectorized
// mmt4d has an arith.extf between each read and the multiply. That extf is
// folded into the contraction, so it lowers to one widening of each operand
// and an outer product (8 fma rows of [8] lanes), the same as f32. Without
// the fold it left broadcasts and an [8]x8 -> 8x[8] transpose, which have a
// scalable dim that is not innermost and cannot be lowered to LLVM.

// CHECK-LABEL: func.func @sve_mmt4d_f16
// CHECK:         arith.extf {{.+}} : vector<8xf16> to vector<8xf32>
// CHECK:         arith.extf {{.+}} : vector<[8]xf16> to vector<[8]xf32>
// CHECK-COUNT-8: vector.fma {{.+}} : vector<[8]xf32>
// CHECK-NOT:     vector.transpose
// CHECK-NOT:     ub.poison : vector<{{.*}}[8]x

func.func @sve_mmt4d_f16(%a: tensor<1x16x32x1xf16>, %b: tensor<1x16x32x1xf16>, %c: tensor<1x1x32x32xf32>) -> tensor<1x1x32x32xf32> {
  %0 = linalg.mmt4d ins(%a, %b : tensor<1x16x32x1xf16>, tensor<1x16x32x1xf16>) outs(%c : tensor<1x1x32x32xf32>) -> tensor<1x1x32x32xf32>
  return %0 : tensor<1x1x32x32xf32>
}

// A masked dot product with the same extf operands (an fp16 reduction in
// GPT-2) is not folded: a masked contraction with f16 operands into f32 has no
// lowering and would be left as a vector.mask in the LLVM IR.

// CHECK-LABEL: func.func @masked_dot_f16
// CHECK:         arith.extf {{.+}} : vector<[8]xf16> to vector<[8]xf32>
// CHECK:         arith.extf {{.+}} : vector<[8]xf16> to vector<[8]xf32>
// CHECK:         arith.mulf {{.+}} : vector<[8]xf32>
// CHECK:         vector.mask %{{.+}} { vector.reduction <add>, {{.+}} : vector<[8]xf32> into f32 }
// CHECK-NOT:     vector.contract

func.func @masked_dot_f16(%a: vector<[8]xf16>, %b: vector<[8]xf16>, %m: vector<[8]xi1>, %acc: f32) -> f32 {
  %ea = arith.extf %a : vector<[8]xf16> to vector<[8]xf32>
  %eb = arith.extf %b : vector<[8]xf16> to vector<[8]xf32>
  %r = vector.mask %m { vector.contract {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> ()>], iterator_types = ["reduction"], kind = #vector.kind<add>} %ea, %eb, %acc : vector<[8]xf32>, vector<[8]xf32> into f32 } : vector<[8]xi1> -> f32
  return %r : f32
}

// Same for a dot product whose only parallel dim is a unit dim: that dim is
// dropped later, which would also leave an f16 contraction into f32.

// CHECK-LABEL: func.func @unit_parallel_dot_f16
// CHECK:         arith.extf {{.+}} : vector<8xf16> to vector<8xf32>
// CHECK:         arith.extf {{.+}} : vector<8xf16> to vector<8xf32>
// CHECK:         arith.mulf {{.+}} : vector<8xf32>
// CHECK:         vector.reduction <add>, {{.+}} : vector<8xf32> into f32
// CHECK-NOT:     vector.contract

func.func @unit_parallel_dot_f16(%a: vector<1x8xf16>, %b: vector<1x8xf16>, %acc: vector<1xf32>) -> vector<1xf32> {
  %ea = arith.extf %a : vector<1x8xf16> to vector<1x8xf32>
  %eb = arith.extf %b : vector<1x8xf16> to vector<1x8xf32>
  %r = vector.contract {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"], kind = #vector.kind<add>} %ea, %eb, %acc : vector<1x8xf32>, vector<1x8xf32> into vector<1xf32>
  return %r : vector<1xf32>
}
