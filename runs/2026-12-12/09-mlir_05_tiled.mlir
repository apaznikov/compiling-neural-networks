#map = affine_map<(d0, d1) -> (d1)>
#map1 = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @relu_mm(%arg0: tensor<256x256xf32>, %arg1: tensor<256x256xf32>, %arg2: tensor<256xf32>, %arg3: tensor<256x256xf32>) -> tensor<256x256xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c256 = arith.constant 256 : index
    %c8 = arith.constant 8 : index
    %c32 = arith.constant 32 : index
    %0 = scf.for %arg4 = %c0 to %c256 step %c8 iter_args(%arg5 = %arg3) -> (tensor<256x256xf32>) {
      %1 = scf.for %arg6 = %c0 to %c256 step %c32 iter_args(%arg7 = %arg5) -> (tensor<256x256xf32>) {
        %extracted_slice = tensor.extract_slice %arg2[%arg6] [32] [1] : tensor<256xf32> to tensor<32xf32>
        %extracted_slice_0 = tensor.extract_slice %arg0[%arg4, 0] [8, 256] [1, 1] : tensor<256x256xf32> to tensor<8x256xf32>
        %extracted_slice_1 = tensor.extract_slice %arg1[0, %arg6] [256, 32] [1, 1] : tensor<256x256xf32> to tensor<256x32xf32>
        %extracted_slice_2 = tensor.extract_slice %arg7[%arg4, %arg6] [8, 32] [1, 1] : tensor<256x256xf32> to tensor<8x32xf32>
        %2 = linalg.fill ins(%cst : f32) outs(%extracted_slice_2 : tensor<8x32xf32>) -> tensor<8x32xf32>
        %3 = scf.for %arg8 = %c0 to %c256 step %c8 iter_args(%arg9 = %2) -> (tensor<8x32xf32>) {
          %extracted_slice_3 = tensor.extract_slice %extracted_slice_0[0, %arg8] [8, 8] [1, 1] : tensor<8x256xf32> to tensor<8x8xf32>
          %extracted_slice_4 = tensor.extract_slice %extracted_slice_1[%arg8, 0] [8, 32] [1, 1] : tensor<256x32xf32> to tensor<8x32xf32>
          %5 = linalg.matmul ins(%extracted_slice_3, %extracted_slice_4 : tensor<8x8xf32>, tensor<8x32xf32>) outs(%arg9 : tensor<8x32xf32>) -> tensor<8x32xf32>
          scf.yield %5 : tensor<8x32xf32>
        }
        %4 = linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel"]} ins(%extracted_slice : tensor<32xf32>) outs(%3 : tensor<8x32xf32>) {
        ^bb0(%in: f32, %out: f32):
          %5 = arith.addf %out, %in : f32
          %6 = arith.maximumf %5, %cst : f32
          linalg.yield %6 : f32
        } -> tensor<8x32xf32>
        %inserted_slice = tensor.insert_slice %4 into %arg7[%arg4, %arg6] [8, 32] [1, 1] : tensor<8x32xf32> into tensor<256x256xf32>
        scf.yield %inserted_slice : tensor<256x256xf32>
      }
      scf.yield %1 : tensor<256x256xf32>
    }
    return %0 : tensor<256x256xf32>
  }
}

