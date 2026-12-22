// RUN: arm64-mlir-opt %s --vector-ext=sve -triton-linalg-to-llvm | FileCheck %s

// A 2-D transfer inside a loop, like the 8 x [8] accumulator tile of the SVE
// mmt4d. It must be unrolled into row loads/stores. Lowering it through a
// temporary buffer put an alloca in the loop body that was never freed, so
// the stack grew on every iteration (Linear 1x768x50257 crashed with SIGSEGV).

// CHECK-LABEL: llvm.func @acc_tile
// CHECK-NOT:     llvm.alloca
// CHECK-COUNT-8: llvm.load {{.+}} -> vector<[8]xf32>
// CHECK-COUNT-8: llvm.store {{.+}} : vector<[8]xf32>, !llvm.ptr
// CHECK-NOT:     llvm.alloca

func.func @acc_tile(%m: memref<8x?xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %pad = arith.constant 0.0 : f32
  %one = arith.constant dense<1.0> : vector<8x[8]xf32>
  scf.for %i = %c0 to %n step %c1 {
    %v = vector.transfer_read %m[%c0, %c0], %pad {in_bounds = [true, true]} : memref<8x?xf32>, vector<8x[8]xf32>
    %w = arith.addf %v, %one : vector<8x[8]xf32>
    vector.transfer_write %w, %m[%c0, %c0] {in_bounds = [true, true]} : vector<8x[8]xf32>, memref<8x?xf32>
  }
  return
}
