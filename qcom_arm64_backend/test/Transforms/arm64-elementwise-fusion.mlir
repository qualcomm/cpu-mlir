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

// -----

// An add read by 4 rows: 3 extra adds (cost 3 x 2) are cheaper than writing and
// reading a temporary (cost 8).

// CHECK-LABEL: func.func @add_4_copies_fused
// CHECK:         linalg.generic
// CHECK-NOT:     linalg.generic
// CHECK:         return

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d1)>
#vec = affine_map<(d0) -> (d0)>
func.func @add_4_copies_fused(%x: tensor<4x256xf32>, %v: tensor<256xf32>, %e: tensor<4x256xf32>) -> tensor<4x256xf32> {
  %cst = arith.constant 3.0 : f32
  %e0 = tensor.empty() : tensor<256xf32>
  %p = linalg.generic {indexing_maps = [#vec, #vec], iterator_types = ["parallel"]} ins(%v : tensor<256xf32>) outs(%e0 : tensor<256xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.addf %in, %cst : f32
    linalg.yield %0 : f32
  } -> tensor<256xf32>
  %y = linalg.generic {indexing_maps = [#id, #row, #id], iterator_types = ["parallel", "parallel"]} ins(%x, %p : tensor<4x256xf32>, tensor<256xf32>) outs(%e : tensor<4x256xf32>) {
  ^bb0(%in: f32, %s: f32, %out: f32):
    %0 = arith.mulf %in, %s : f32
    linalg.yield %0 : f32
  } -> tensor<4x256xf32>
  return %y : tensor<4x256xf32>
}

// -----

// With 5 rows the 4 extra adds cost as much as the temporary.

// CHECK-LABEL: func.func @add_5_copies_not_fused
// CHECK-COUNT-2: linalg.generic
// CHECK:         return

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d1)>
#vec = affine_map<(d0) -> (d0)>
func.func @add_5_copies_not_fused(%x: tensor<5x256xf32>, %v: tensor<256xf32>, %e: tensor<5x256xf32>) -> tensor<5x256xf32> {
  %cst = arith.constant 3.0 : f32
  %e0 = tensor.empty() : tensor<256xf32>
  %p = linalg.generic {indexing_maps = [#vec, #vec], iterator_types = ["parallel"]} ins(%v : tensor<256xf32>) outs(%e0 : tensor<256xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.addf %in, %cst : f32
    linalg.yield %0 : f32
  } -> tensor<256xf32>
  %y = linalg.generic {indexing_maps = [#id, #row, #id], iterator_types = ["parallel", "parallel"]} ins(%x, %p : tensor<5x256xf32>, tensor<256xf32>) outs(%e : tensor<5x256xf32>) {
  ^bb0(%in: f32, %s: f32, %out: f32):
    %0 = arith.mulf %in, %s : f32
    linalg.yield %0 : f32
  } -> tensor<5x256xf32>
  return %y : tensor<5x256xf32>
}

// -----

// A temporary of 1 MiB does not fit the L2 cache and costs more (11).

// CHECK-LABEL: func.func @add_5_copies_large_fused
// CHECK:         linalg.generic
// CHECK-NOT:     linalg.generic
// CHECK:         return

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d1)>
#vec = affine_map<(d0) -> (d0)>
func.func @add_5_copies_large_fused(%x: tensor<5x262144xf32>, %v: tensor<262144xf32>, %e: tensor<5x262144xf32>) -> tensor<5x262144xf32> {
  %cst = arith.constant 3.0 : f32
  %e0 = tensor.empty() : tensor<262144xf32>
  %p = linalg.generic {indexing_maps = [#vec, #vec], iterator_types = ["parallel"]} ins(%v : tensor<262144xf32>) outs(%e0 : tensor<262144xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.addf %in, %cst : f32
    linalg.yield %0 : f32
  } -> tensor<262144xf32>
  %y = linalg.generic {indexing_maps = [#id, #row, #id], iterator_types = ["parallel", "parallel"]} ins(%x, %p : tensor<5x262144xf32>, tensor<262144xf32>) outs(%e : tensor<5x262144xf32>) {
  ^bb0(%in: f32, %s: f32, %out: f32):
    %0 = arith.mulf %in, %s : f32
    linalg.yield %0 : f32
  } -> tensor<5x262144xf32>
  return %y : tensor<5x262144xf32>
}

// -----

// One extra div already costs as much as the temporary.

// CHECK-LABEL: func.func @div_2_copies_not_fused
// CHECK-COUNT-2: linalg.generic
// CHECK:         return

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d1)>
#vec = affine_map<(d0) -> (d0)>
func.func @div_2_copies_not_fused(%x: tensor<2x256xf32>, %v: tensor<256xf32>, %e: tensor<2x256xf32>) -> tensor<2x256xf32> {
  %cst = arith.constant 3.0 : f32
  %e0 = tensor.empty() : tensor<256xf32>
  %p = linalg.generic {indexing_maps = [#vec, #vec], iterator_types = ["parallel"]} ins(%v : tensor<256xf32>) outs(%e0 : tensor<256xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.divf %in, %cst : f32
    linalg.yield %0 : f32
  } -> tensor<256xf32>
  %y = linalg.generic {indexing_maps = [#id, #row, #id], iterator_types = ["parallel", "parallel"]} ins(%x, %p : tensor<2x256xf32>, tensor<256xf32>) outs(%e : tensor<2x256xf32>) {
  ^bb0(%in: f32, %s: f32, %out: f32):
    %0 = arith.mulf %in, %s : f32
    linalg.yield %0 : f32
  } -> tensor<2x256xf32>
  return %y : tensor<2x256xf32>
}

// -----

// The dropped loop runs once, so nothing is computed twice.

// CHECK-LABEL: func.func @rsqrt_unit_dim_fused
// CHECK:         linalg.generic
// CHECK-NOT:     linalg.generic
// CHECK:         return

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d1)>
#vec = affine_map<(d0) -> (d0)>
func.func @rsqrt_unit_dim_fused(%x: tensor<1x256xf32>, %v: tensor<256xf32>, %e: tensor<1x256xf32>) -> tensor<1x256xf32> {
  %cst = arith.constant 3.0 : f32
  %e0 = tensor.empty() : tensor<256xf32>
  %p = linalg.generic {indexing_maps = [#vec, #vec], iterator_types = ["parallel"]} ins(%v : tensor<256xf32>) outs(%e0 : tensor<256xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = math.rsqrt %in : f32
    linalg.yield %0 : f32
  } -> tensor<256xf32>
  %y = linalg.generic {indexing_maps = [#id, #row, #id], iterator_types = ["parallel", "parallel"]} ins(%x, %p : tensor<1x256xf32>, tensor<256xf32>) outs(%e : tensor<1x256xf32>) {
  ^bb0(%in: f32, %s: f32, %out: f32):
    %0 = arith.mulf %in, %s : f32
    linalg.yield %0 : f32
  } -> tensor<1x256xf32>
  return %y : tensor<1x256xf32>
}

// -----

// An unknown number of copies is assumed to be large.

// CHECK-LABEL: func.func @add_dynamic_copies_not_fused
// CHECK-COUNT-2: linalg.generic
// CHECK:         return

#id = affine_map<(d0, d1) -> (d0, d1)>
#row = affine_map<(d0, d1) -> (d1)>
#vec = affine_map<(d0) -> (d0)>
func.func @add_dynamic_copies_not_fused(%x: tensor<?x256xf32>, %v: tensor<256xf32>, %e: tensor<?x256xf32>) -> tensor<?x256xf32> {
  %cst = arith.constant 3.0 : f32
  %e0 = tensor.empty() : tensor<256xf32>
  %p = linalg.generic {indexing_maps = [#vec, #vec], iterator_types = ["parallel"]} ins(%v : tensor<256xf32>) outs(%e0 : tensor<256xf32>) {
  ^bb0(%in: f32, %out: f32):
    %0 = arith.addf %in, %cst : f32
    linalg.yield %0 : f32
  } -> tensor<256xf32>
  %y = linalg.generic {indexing_maps = [#id, #row, #id], iterator_types = ["parallel", "parallel"]} ins(%x, %p : tensor<?x256xf32>, tensor<256xf32>) outs(%e : tensor<?x256xf32>) {
  ^bb0(%in: f32, %s: f32, %out: f32):
    %0 = arith.mulf %in, %s : f32
    linalg.yield %0 : f32
  } -> tensor<?x256xf32>
  return %y : tensor<?x256xf32>
}

// -----

// The f32 copy of a large f16 weight is read down a column for every row. It has
// twice the bytes of the f16 weight, so it costs more however many rows there are.

// CHECK-LABEL: func.func @weight_cast_strided_fused
// CHECK:         linalg.generic
// CHECK-NOT:     linalg.generic
// CHECK:         return

#a = affine_map<(d0, d1, d2) -> (d0, d2)>
#w = affine_map<(d0, d1, d2) -> (d2, d1)>
#c = affine_map<(d0, d1, d2) -> (d0, d1)>
#id = affine_map<(d0, d1) -> (d0, d1)>
func.func @weight_cast_strided_fused(%x: tensor<128x768xf32>, %w: tensor<768x3072xf16>, %acc: tensor<128x3072xf32>) -> tensor<128x3072xf32> {
  %e0 = tensor.empty() : tensor<768x3072xf32>
  %p = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%w : tensor<768x3072xf16>) outs(%e0 : tensor<768x3072xf32>) {
  ^bb0(%in: f16, %out: f32):
    %0 = arith.extf %in : f16 to f32
    linalg.yield %0 : f32
  } -> tensor<768x3072xf32>
  %y = linalg.generic {indexing_maps = [#a, #w, #c], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x, %p : tensor<128x768xf32>, tensor<768x3072xf32>) outs(%acc : tensor<128x3072xf32>) {
  ^bb0(%l: f32, %r: f32, %out: f32):
    %0 = arith.mulf %l, %r : f32
    %1 = arith.addf %out, %0 : f32
    linalg.yield %1 : f32
  } -> tensor<128x3072xf32>
  return %y : tensor<128x3072xf32>
}

// -----

// A copy that fits the L2 cache is as cheap to read as the f16 weight, and saves
// the casts.

// CHECK-LABEL: func.func @weight_cast_small_not_fused
// CHECK-COUNT-2: linalg.generic
// CHECK:         return

#a = affine_map<(d0, d1, d2) -> (d0, d2)>
#w = affine_map<(d0, d1, d2) -> (d2, d1)>
#c = affine_map<(d0, d1, d2) -> (d0, d1)>
#id = affine_map<(d0, d1) -> (d0, d1)>
func.func @weight_cast_small_not_fused(%x: tensor<128x64xf32>, %w: tensor<64x64xf16>, %acc: tensor<128x64xf32>) -> tensor<128x64xf32> {
  %e0 = tensor.empty() : tensor<64x64xf32>
  %p = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%w : tensor<64x64xf16>) outs(%e0 : tensor<64x64xf32>) {
  ^bb0(%in: f16, %out: f32):
    %0 = arith.extf %in : f16 to f32
    linalg.yield %0 : f32
  } -> tensor<64x64xf32>
  %y = linalg.generic {indexing_maps = [#a, #w, #c], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x, %p : tensor<128x64xf32>, tensor<64x64xf32>) outs(%acc : tensor<128x64xf32>) {
  ^bb0(%l: f32, %r: f32, %out: f32):
    %0 = arith.mulf %l, %r : f32
    %1 = arith.addf %out, %0 : f32
    linalg.yield %1 : f32
  } -> tensor<128x64xf32>
  return %y : tensor<128x64xf32>
}

// -----

// Read along a row, the memory is less of the cost: the casts of 128 rows are
// more than the copy.

// CHECK-LABEL: func.func @weight_cast_contiguous_not_fused
// CHECK-COUNT-2: linalg.generic
// CHECK:         return

#a = affine_map<(d0, d1, d2) -> (d0, d2)>
#w = affine_map<(d0, d1, d2) -> (d1, d2)>
#c = affine_map<(d0, d1, d2) -> (d0, d1)>
#id = affine_map<(d0, d1) -> (d0, d1)>
func.func @weight_cast_contiguous_not_fused(%x: tensor<128x768xf32>, %w: tensor<768x768xf16>, %acc: tensor<128x768xf32>) -> tensor<128x768xf32> {
  %e0 = tensor.empty() : tensor<768x768xf32>
  %p = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel", "parallel"]} ins(%w : tensor<768x768xf16>) outs(%e0 : tensor<768x768xf32>) {
  ^bb0(%in: f16, %out: f32):
    %0 = arith.extf %in : f16 to f32
    linalg.yield %0 : f32
  } -> tensor<768x768xf32>
  %y = linalg.generic {indexing_maps = [#a, #w, #c], iterator_types = ["parallel", "parallel", "reduction"]} ins(%x, %p : tensor<128x768xf32>, tensor<768x768xf32>) outs(%acc : tensor<128x768xf32>) {
  ^bb0(%l: f32, %r: f32, %out: f32):
    %0 = arith.mulf %l, %r : f32
    %1 = arith.addf %out, %0 : f32
    linalg.yield %1 : f32
  } -> tensor<128x768xf32>
  return %y : tensor<128x768xf32>
}
