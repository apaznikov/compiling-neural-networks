module {
  func.func @relu_mm(%arg0: memref<256x256xf32>, %arg1: memref<256x256xf32>, %arg2: memref<256xf32>, %arg3: memref<256x256xf32>) -> memref<256x256xf32> {
    %0 = ub.poison : f32
    %cst = arith.constant dense<0.000000e+00> : vector<8x32xf32>
    %c0 = arith.constant 0 : index
    %c256 = arith.constant 256 : index
    %c8 = arith.constant 8 : index
    %c32 = arith.constant 32 : index
    scf.for %arg4 = %c0 to %c256 step %c8 {
      scf.for %arg5 = %c0 to %c256 step %c32 {
        %subview = memref.subview %arg3[%arg4, %arg5] [8, 32] [1, 1] : memref<256x256xf32> to memref<8x32xf32, strided<[256, 1], offset: ?>>
        vector.transfer_write %cst, %subview[%c0, %c0] {in_bounds = [true, true]} : vector<8x32xf32>, memref<8x32xf32, strided<[256, 1], offset: ?>>
        %1 = vector.transfer_read %subview[%c0, %c0], %0 {in_bounds = [true, true]} : memref<8x32xf32, strided<[256, 1], offset: ?>>, vector<8x32xf32>
        %2 = scf.for %arg6 = %c0 to %c256 step %c8 iter_args(%arg7 = %1) -> (vector<8x32xf32>) {
          %8 = vector.transfer_read %arg0[%arg4, %arg6], %0 {in_bounds = [true, true]} : memref<256x256xf32>, vector<8x8xf32>
          %9 = vector.transfer_read %arg1[%arg6, %arg5], %0 {in_bounds = [true, true]} : memref<256x256xf32>, vector<8x32xf32>
          %10 = vector.transpose %8, [1, 0] : vector<8x8xf32> to vector<8x8xf32>
          %11 = vector.extract %10[0] : vector<8xf32> from vector<8x8xf32>
          %12 = vector.extract %9[0] : vector<32xf32> from vector<8x32xf32>
          %13 = vector.outerproduct %11, %12, %arg7 {kind = #vector.kind<add>} : vector<8xf32>, vector<32xf32>
          %14 = vector.extract %10[1] : vector<8xf32> from vector<8x8xf32>
          %15 = vector.extract %9[1] : vector<32xf32> from vector<8x32xf32>
          %16 = vector.outerproduct %14, %15, %13 {kind = #vector.kind<add>} : vector<8xf32>, vector<32xf32>
          %17 = vector.extract %10[2] : vector<8xf32> from vector<8x8xf32>
          %18 = vector.extract %9[2] : vector<32xf32> from vector<8x32xf32>
          %19 = vector.outerproduct %17, %18, %16 {kind = #vector.kind<add>} : vector<8xf32>, vector<32xf32>
          %20 = vector.extract %10[3] : vector<8xf32> from vector<8x8xf32>
          %21 = vector.extract %9[3] : vector<32xf32> from vector<8x32xf32>
          %22 = vector.outerproduct %20, %21, %19 {kind = #vector.kind<add>} : vector<8xf32>, vector<32xf32>
          %23 = vector.extract %10[4] : vector<8xf32> from vector<8x8xf32>
          %24 = vector.extract %9[4] : vector<32xf32> from vector<8x32xf32>
          %25 = vector.outerproduct %23, %24, %22 {kind = #vector.kind<add>} : vector<8xf32>, vector<32xf32>
          %26 = vector.extract %10[5] : vector<8xf32> from vector<8x8xf32>
          %27 = vector.extract %9[5] : vector<32xf32> from vector<8x32xf32>
          %28 = vector.outerproduct %26, %27, %25 {kind = #vector.kind<add>} : vector<8xf32>, vector<32xf32>
          %29 = vector.extract %10[6] : vector<8xf32> from vector<8x8xf32>
          %30 = vector.extract %9[6] : vector<32xf32> from vector<8x32xf32>
          %31 = vector.outerproduct %29, %30, %28 {kind = #vector.kind<add>} : vector<8xf32>, vector<32xf32>
          %32 = vector.extract %10[7] : vector<8xf32> from vector<8x8xf32>
          %33 = vector.extract %9[7] : vector<32xf32> from vector<8x32xf32>
          %34 = vector.outerproduct %32, %33, %31 {kind = #vector.kind<add>} : vector<8xf32>, vector<32xf32>
          scf.yield %34 : vector<8x32xf32>
        }
        vector.transfer_write %2, %subview[%c0, %c0] {in_bounds = [true, true]} : vector<8x32xf32>, memref<8x32xf32, strided<[256, 1], offset: ?>>
        %3 = vector.transfer_read %arg2[%arg5], %0 {in_bounds = [true]} : memref<256xf32>, vector<32xf32>
        %4 = vector.broadcast %3 : vector<32xf32> to vector<8x32xf32>
        %5 = vector.transfer_read %subview[%c0, %c0], %0 {in_bounds = [true, true]} : memref<8x32xf32, strided<[256, 1], offset: ?>>, vector<8x32xf32>
        %6 = arith.addf %5, %4 : vector<8x32xf32>
        %7 = arith.maximumf %6, %cst : vector<8x32xf32>
        vector.transfer_write %7, %arg3[%arg4, %arg5] {in_bounds = [true, true]} : vector<8x32xf32>, memref<256x256xf32>
      }
    }
    return %arg3 : memref<256x256xf32>
  }
}

