module {
  func.func @relu_mm(%arg0: memref<256x256xf32>, %arg1: memref<256x256xf32>, %arg2: memref<256xf32>, %arg3: memref<256x256xf32>) -> memref<256x256xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c256 = arith.constant 256 : index
    %c1 = arith.constant 1 : index
    scf.for %arg4 = %c0 to %c256 step %c1 {
      scf.for %arg5 = %c0 to %c256 step %c1 {
        memref.store %cst, %arg3[%arg4, %arg5] : memref<256x256xf32>
      }
    }
    scf.for %arg4 = %c0 to %c256 step %c1 {
      scf.for %arg5 = %c0 to %c256 step %c1 {
        scf.for %arg6 = %c0 to %c256 step %c1 {
          %0 = memref.load %arg0[%arg4, %arg6] : memref<256x256xf32>
          %1 = memref.load %arg1[%arg6, %arg5] : memref<256x256xf32>
          %2 = memref.load %arg3[%arg4, %arg5] : memref<256x256xf32>
          %3 = arith.mulf %0, %1 : f32
          %4 = arith.addf %2, %3 : f32
          memref.store %4, %arg3[%arg4, %arg5] : memref<256x256xf32>
        }
      }
    }
    scf.for %arg4 = %c0 to %c256 step %c1 {
      scf.for %arg5 = %c0 to %c256 step %c1 {
        %0 = memref.load %arg2[%arg5] : memref<256xf32>
        %1 = memref.load %arg3[%arg4, %arg5] : memref<256x256xf32>
        %2 = arith.addf %1, %0 : f32
        %3 = arith.maximumf %2, %cst : f32
        memref.store %3, %arg3[%arg4, %arg5] : memref<256x256xf32>
      }
    }
    return %arg3 : memref<256x256xf32>
  }
}

