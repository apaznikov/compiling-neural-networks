#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module {
  func.func @relu_mm(%arg0: tensor<256x256xf32>, %arg1: tensor<256x256xf32>, %arg2: tensor<256xf32>, %arg3: tensor<256x256xf32>) -> tensor<256x256xf32> {
    %0 = ub.poison : f32
    %cst = arith.constant dense<0.000000e+00> : vector<8x32xf32>
    %c0 = arith.constant 0 : index
    %c256 = arith.constant 256 : index
    %c8 = arith.constant 8 : index
    %c32 = arith.constant 32 : index
    %1 = scf.for %arg4 = %c0 to %c256 step %c8 iter_args(%arg5 = %arg3) -> (tensor<256x256xf32>) {
      %2 = scf.for %arg6 = %c0 to %c256 step %c32 iter_args(%arg7 = %arg5) -> (tensor<256x256xf32>) {
        %extracted_slice = tensor.extract_slice %arg7[%arg4, %arg6] [8, 32] [1, 1] : tensor<256x256xf32> to tensor<8x32xf32>
        %3 = vector.transfer_write %cst, %extracted_slice[%c0, %c0] {in_bounds = [true, true]} : vector<8x32xf32>, tensor<8x32xf32>
        %4 = scf.for %arg8 = %c0 to %c256 step %c8 iter_args(%arg9 = %3) -> (tensor<8x32xf32>) {
          %11 = vector.transfer_read %arg0[%arg4, %arg8], %0 {in_bounds = [true, true]} : tensor<256x256xf32>, vector<8x8xf32>
          %12 = vector.transfer_read %arg1[%arg8, %arg6], %0 {in_bounds = [true, true]} : tensor<256x256xf32>, vector<8x32xf32>
          %13 = vector.transfer_read %arg9[%c0, %c0], %0 {in_bounds = [true, true]} : tensor<8x32xf32>, vector<8x32xf32>
          %14 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"], kind = #vector.kind<add>} %11, %12, %13 : vector<8x8xf32>, vector<8x32xf32> into vector<8x32xf32>
          %15 = vector.transfer_write %14, %arg9[%c0, %c0] {in_bounds = [true, true]} : vector<8x32xf32>, tensor<8x32xf32>
          scf.yield %15 : tensor<8x32xf32>
        }
        %5 = vector.transfer_read %arg2[%arg6], %0 {in_bounds = [true]} : tensor<256xf32>, vector<32xf32>
        %6 = vector.broadcast %5 : vector<32xf32> to vector<8x32xf32>
        %7 = vector.transfer_read %4[%c0, %c0], %0 {in_bounds = [true, true]} : tensor<8x32xf32>, vector<8x32xf32>
        %8 = arith.addf %7, %6 : vector<8x32xf32>
        %9 = arith.maximumf %8, %cst : vector<8x32xf32>
        %10 = vector.transfer_write %9, %arg7[%arg4, %arg6] {in_bounds = [true, true]} : vector<8x32xf32>, tensor<256x256xf32>
        scf.yield %10 : tensor<256x256xf32>
      }
      scf.yield %2 : tensor<256x256xf32>
    }
    return %1 : tensor<256x256xf32>
  }
}

