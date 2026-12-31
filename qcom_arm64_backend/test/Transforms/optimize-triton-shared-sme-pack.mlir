// RUN: arm64-mlir-opt %s -triton-arm64-matmul-to-mmt4d | FileCheck %s --check-prefix=MMT4D
// RUN: arm64-mlir-opt %s --vector-ext=sme -optimize-triton-shared | FileCheck %s --check-prefix=SME
// RUN: arm64-mlir-opt %s --vector-ext=sve -optimize-triton-shared | FileCheck %s --check-prefix=SVE

// On SME, the pack of A of a matmul goes through one ZA tile, inside the same
// streaming function as the matmul kernel. The tile is free again when the
// kernel loads the accumulator into its four tiles.

// MMT4D-LABEL: func.func @matmul(
// MMT4D:         linalg.transpose {{.+}} permutation = [0, 2, 1, 3] {arm64.pack_transpose}
// MMT4D:         linalg.mmt4d

// SME-LABEL: func.func @matmul(
// SME-NOT:     arm_sme
// SME-LABEL: func.func private @matmul_sme_0(
// SME-SAME:    llvm.arm_new_za
// SME:         "arm_sme.intr.write.vert"({{.+}}) <{tile_id = 0 : i32}> : (i32, vector<[4]xi1>, vector<[4]xf32>) -> ()
// SME:         "arm_sme.intr.st1w.horiz"({{.+}}) <{tile_id = 0 : i32}>
// SME:         "arm_sme.intr.ld1w.horiz"({{.+}}) <{tile_id = 0 : i32}>
// SME:         "arm_sme.intr.ld1w.horiz"({{.+}}) <{tile_id = 3 : i32}>
// SME:         "arm_sme.intr.mopa"

// SVE-LABEL: func.func @matmul(
// SVE-NOT:     arm_sme
// SVE:         return
func.func @matmul(%a: memref<8x32x16xf32>, %b: memref<16x64xf32>, %c: memref<32x64xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %zero = arith.constant 0.0 : f32
  %at = bufferization.to_tensor %a restrict : memref<8x32x16xf32> to tensor<8x32x16xf32>
  %bt = bufferization.to_tensor %b restrict : memref<16x64xf32> to tensor<16x64xf32>
  %empty = tensor.empty() : tensor<32x64xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<32x64xf32>) -> tensor<32x64xf32>
  %r = scf.for %k = %c0 to %c8 step %c1 iter_args(%acc = %init) -> (tensor<32x64xf32>) {
    %ak = tensor.extract_slice %at[%k, 0, 0] [1, 32, 16] [1, 1, 1] : tensor<8x32x16xf32> to tensor<32x16xf32>
    %m = linalg.matmul ins(%ak, %bt : tensor<32x16xf32>, tensor<16x64xf32>) outs(%acc : tensor<32x64xf32>) -> tensor<32x64xf32>
    scf.yield %m : tensor<32x64xf32>
  }
  bufferization.materialize_in_destination %r in writable %c : (tensor<32x64xf32>, memref<32x64xf32>) -> ()
  return
}
