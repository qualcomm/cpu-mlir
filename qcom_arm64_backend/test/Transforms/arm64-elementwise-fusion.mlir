// RUN: arm64-mlir-opt %s -split-input-file -triton-arm64-elementwise-fusion | FileCheck %s

// RMSNorm: the per-row scale rsqrt(sum / 768 + eps) on tensor<128x1xf32> is
// read through (d0, d1) -> (d0, 0). It is not fused into the 128x768 generic,
// which would recompute it per element.

// CHECK-DAG:   #[[ID:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG:   #[[ROW:.+]] = affine_map<(d0, d1) -> (d0, 0)>
// CHECK-LABEL: func.func @row_scale_not_fused
// CHECK:         %[[SCALE:.+]] = linalg.generic
// CHECK-SAME:      ins(%{{.+}} : tensor<128x1xf32>)
// CHECK:           arith.divf
// CHECK:           arith.addf
// CHECK:           math.rsqrt
// CHECK:         linalg.generic
// CHECK-SAME:      indexing_maps = [#[[ID]], #[[ROW]], #[[ID]]]
// CHECK-SAME:      ins(%{{.+}}, %[[SCALE]] : tensor<128x768xf32>, tensor<128x1xf32>)
// CHECK-NOT:       math.rsqrt
// CHECK:           arith.mulf
// CHECK-NOT:       math.rsqrt
// CHECK:           linalg.yield

#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d0, 0)>
func.func @row_scale_not_fused(%x: tensor<128x768xf32>, %sum: tensor<128x1xf32>) -> tensor<128x768xf32> {
  %n = arith.constant 7.680000e+02 : f32
  %eps = arith.constant 9.99999997E-7 : f32
  %e0 = tensor.empty() : tensor<128x1xf32>
  %e1 = tensor.empty() : tensor<128x768xf32>
  %mean = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%sum : tensor<128x1xf32>) outs(%e0 : tensor<128x1xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.divf %in, %n : f32
    linalg.yield %0 : f32
  } -> tensor<128x1xf32>
  %var = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%mean : tensor<128x1xf32>) outs(%e0 : tensor<128x1xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.addf %in, %eps : f32
    linalg.yield %0 : f32
  } -> tensor<128x1xf32>
  %scale = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]} ins(%var : tensor<128x1xf32>) outs(%e0 : tensor<128x1xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = math.rsqrt %in : f32
    linalg.yield %0 : f32
  } -> tensor<128x1xf32>
  %y = linalg.generic {indexing_maps = [#map, #map1, #map], iterator_types = ["parallel", "parallel"]} ins(%x, %scale : tensor<128x768xf32>, tensor<128x1xf32>) outs(%e1 : tensor<128x768xf32>) {
  ^bb0(%in: f32, %s: f32, %out: f32):
    %0 = arith.mulf %in, %s : f32
    linalg.yield %0 : f32
  } -> tensor<128x768xf32>
  return %y : tensor<128x768xf32>
}

// -----

// A pure broadcast has nothing to recompute, so it is still fused.

// CHECK-LABEL: func.func @pure_broadcast_fused
// CHECK:         linalg.generic
// CHECK-SAME:      ins(%{{.+}}, %{{.+}} : tensor<128x768xf32>, tensor<128xf32>)
// CHECK:           arith.subf
// CHECK-NOT:     linalg.generic

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d0)>
func.func @pure_broadcast_fused(%x: tensor<128x768xf32>, %max: tensor<128xf32>) -> tensor<128x768xf32> {
  %e = tensor.empty() : tensor<128x768xf32>
  %b = linalg.generic {indexing_maps = [#row, #id], iterator_types = ["parallel", "parallel"]} ins(%max : tensor<128xf32>) outs(%e : tensor<128x768xf32>) {
  ^bb0(%in: f32, %out: f32):
    linalg.yield %in : f32
  } -> tensor<128x768xf32>
  %y = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel", "parallel"]} ins(%x, %b : tensor<128x768xf32>, tensor<128x768xf32>) outs(%e : tensor<128x768xf32>) {
  ^bb0(%in: f32, %m: f32, %out: f32):
    %0 = arith.subf %in, %m : f32
    linalg.yield %0 : f32
  } -> tensor<128x768xf32>
  return %y : tensor<128x768xf32>
}

// -----

// Same-shape elementwise chains fuse as with upstream.

// CHECK-LABEL: func.func @same_shape_fused
// CHECK:         linalg.generic
// CHECK:           arith.mulf
// CHECK:           math.exp
// CHECK-NOT:     linalg.generic

#m = affine_map<(d0) -> (d0)>
func.func @same_shape_fused(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %e = tensor.empty() : tensor<1024xf32>
  %sq = linalg.generic {indexing_maps = [#m, #m], iterator_types = ["parallel"]} ins(%x : tensor<1024xf32>) outs(%e : tensor<1024xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.mulf %in, %in : f32
    linalg.yield %0 : f32
  } -> tensor<1024xf32>
  %y = linalg.generic {indexing_maps = [#m, #m], iterator_types = ["parallel"]} ins(%sq : tensor<1024xf32>) outs(%e : tensor<1024xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = math.exp %in : f32
    linalg.yield %0 : f32
  } -> tensor<1024xf32>
  return %y : tensor<1024xf32>
}
